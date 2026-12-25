// SPDX-License-Identifier: Apache-2.0
// Hash-partitioned memory-bounded GPU WINDOW execution (and QUALIFY filter-in-partition)
// driven via `AqeReason::LiveVramHeadroom` and explicit `partition_depth` (ZERO TLS / statics).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO SC-07/SC-08 hits.
#pragma once

#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "tenzza_sort_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

inline void CollectWinInputColsLocal(const DeviceTable &input, const Expression &expr, std::vector<uint8_t> &used) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        idx_t ci = 0; if (input.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci) && ci < used.size()) used[ci] = 1u;
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) { const idx_t ci = expr.Cast<BoundReferenceExpression>().index; if (ci < used.size()) used[ci] = 1u; return; }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { CollectWinInputColsLocal(input, ch, used); });
}

inline void CollectBoundWindowAllRefsLocal(const DeviceTable &input, const BoundWindowExpression &w, std::vector<uint8_t> &used) {
    for (size_t i = 0u; i < w.partitions.size(); ++i) if (w.partitions[i]) CollectWinInputColsLocal(input, *w.partitions[i], used);
    for (size_t i = 0u; i < w.orders.size(); ++i) if (w.orders[i].expression) CollectWinInputColsLocal(input, *w.orders[i].expression, used);
    for (size_t i = 0u; i < w.arg_orders.size(); ++i) if (w.arg_orders[i].expression) CollectWinInputColsLocal(input, *w.arg_orders[i].expression, used);
    for (size_t i = 0u; i < w.children.size(); ++i) if (w.children[i]) CollectWinInputColsLocal(input, *w.children[i], used);
    const Expression *opts[5] = {w.filter_expr.get(), w.offset_expr.get(), w.default_expr.get(), w.start_expr.get(), w.end_expr.get()};
    for (int i = 0; i < 5; ++i) if (opts[i]) CollectWinInputColsLocal(input, *opts[i], used);
}

inline bool ExtractSharedPartitionKeyExprs(const ExecNode &win_node, const std::vector<uint8_t> *win_needed_or_null,
                                           std::vector<const Expression *> &part_exprs_out) {
    part_exprs_out.clear();
    if (win_node.expressions.empty()) return false;
    bool found = false;
    for (size_t w = 0u; w < win_node.expressions.size(); ++w) {
        if (win_needed_or_null && w < win_needed_or_null->size() && !(*win_needed_or_null)[w]) continue;
        if (!win_node.expressions[w] || win_node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) return false;
        const auto &wexpr = win_node.expressions[w]->Cast<BoundWindowExpression>();
        if (wexpr.partitions.empty() || wexpr.partitions.size() > 32u) return false;
        for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
            if (!wexpr.partitions[p] || wexpr.partitions[p]->IsVolatile() || wexpr.partitions[p]->HasSubquery() ||
                ExprContainsErrorFunction(*wexpr.partitions[p])) return false;
            CheckNonBinaryCollationOrThrow(*wexpr.partitions[p]);
        }
        if (!found) {
            found = true; part_exprs_out.reserve(wexpr.partitions.size());
            for (size_t p = 0u; p < wexpr.partitions.size(); ++p) part_exprs_out.push_back(wexpr.partitions[p].get());
        } else {
            if (wexpr.partitions.size() != part_exprs_out.size()) return false;
            for (size_t p = 0u; p < wexpr.partitions.size(); ++p) if (!wexpr.partitions[p]->Equals(*part_exprs_out[p])) return false;
        }
    }
    return found && !part_exprs_out.empty();
}

inline bool ComputeChunkedPartitionIdsU8OnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                              const std::vector<const Expression *> &key_exprs,
                                              uint32_t num_parts, DeviceColumn &part_u8_out) {
    const auto &sapi = GetStringExprEngineApi(); const auto &papi = GetPrimitivesApi();
    if (!sapi.library_loaded || !sapi.string_concat || !papi.library_loaded || !papi.elementwise_where ||
        key_exprs.empty() || key_exprs.size() > 32u || num_parts < 2u || num_parts > 255u) return false;
    const uint64_t n = input.row_count;
    if (n == 0ULL || n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    std::vector<uint8_t> key_used(input.columns.size(), 0u);
    for (size_t k = 0u; k < key_exprs.size(); ++k) CollectWinInputColsLocal(input, *key_exprs[k], key_used);
    DeviceColumn out_u8 = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, n, 0ULL, false, state.device_id);
    out_u8.has_nulls = false;

    for (uint64_t pos = 0ULL; pos < n;) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t want = std::min<uint64_t>(2097152ULL, n - pos);
        DeviceTable slice; slice.row_count = want; slice.device_id = state.device_id; slice.bindings = input.bindings;
        slice.columns.reserve(input.columns.size());
        DeviceBuffer d_ar;
        if (!(pos == 0ULL && want == n)) d_ar = MakeArangeI32OnGpu(static_cast<int64_t>(pos), want, state.device_id);
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            if (!key_used[c]) slice.columns.push_back(AllocateDeviceColumn(input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, false, state.device_id));
            else if (pos == 0ULL && want == n) slice.columns.push_back(ShareColumn(input.columns[c]));
            else {
                DeviceColumn gc = GatherColumn(input.columns[c], d_ar.As<int32_t>(), want, false, state.device_id);
                if (gc.IsIndexedStoreRef()) EnsureFlatOnGpu(gc, state.device_id);
                slice.columns.push_back(std::move(gc));
            }
        }
        std::vector<DeviceColumn> eval_keys, flats; std::vector<TenzzaColumnView> views;
        eval_keys.reserve(key_exprs.size()); flats.reserve(key_exprs.size()); views.reserve(key_exprs.size());
        char tags[32];
        for (size_t k = 0u; k < key_exprs.size(); ++k) {
            eval_keys.push_back(EvaluateExprOnGpu(state, slice, *key_exprs[k], ExprLoweringSite::GROUP_BY_KEY));
            const DeviceColumn *c = &eval_keys.back(); const LogicalTypeId lid = c->logical_type.id(); uint8_t tag = 0u;
            if (lid == LogicalTypeId::VARCHAR || lid == LogicalTypeId::BLOB) tag = 1u;
            else if (lid == LogicalTypeId::UHUGEINT) tag = 2u;
            else if (lid == LogicalTypeId::INTERVAL) tag = 3u;
            else if (lid == LogicalTypeId::DECIMAL) { const uint8_t w = DecimalType::GetWidth(c->logical_type); tag = (w <= 4u) ? 5u : ((w <= 9u) ? 6u : 0u); }
            tags[k] = static_cast<char>(tag);
            if (c->IsStoreRef() || c->IsTransientDict()) { flats.push_back(MaterializeStoreRefToFlatOnGpu(*c, state.device_id)); c = &flats.back(); }
            views.push_back(c->MakeView());
        }
        TenzzaColumnView raw{};
        if (sapi.string_concat(views.data(), static_cast<uint32_t>(views.size()), static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI),
                               tags, static_cast<uint32_t>(key_exprs.size()), 0u, &raw, state.device_id) != TENZZA_STRING_OK || !raw.d_data) return false;
        DeviceColumn hcol; hcol.logical_type = LogicalType::UBIGINT; hcol.dtype = TENZZA_DTYPE_U64;
        hcol.row_count = raw.row_count; hcol.device_id = state.device_id; hcol.storage_kind = TENZZA_STORAGE_FLAT; hcol.has_nulls = false;
        hcol.data = DeviceBuffer::Adopt(raw.d_data, raw.row_count * sizeof(uint64_t), state.device_id);
        if (raw.d_offs) (void)papi.device_free(raw.d_offs, state.device_id);
        if (raw.d_lens) (void)papi.device_free(raw.d_lens, state.device_id);
        if (raw.d_valid_bits) (void)papi.device_free(raw.d_valid_bits, state.device_id);

        TenzzaExprProgramDesc prog{}; prog.num_instructions = 4u; prog.output_reg = 3u; prog.output_dtype = TENZZA_DTYPE_U8; prog.num_inputs = 1u; prog.max_live_regs = 4u;
        SetJoinInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U64);
        SetJoinInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U64, static_cast<int64_t>(num_parts));
        SetJoinInstr(prog.instructions[2], TENZZA_EOP_MOD, 2u, 0u, 1u, 0u, TENZZA_DTYPE_U64);
        SetJoinInstr(prog.instructions[3], TENZZA_EOP_CAST, 3u, 2u, 0u, 0u, TENZZA_DTYPE_U8);
        DeviceColumn pid_c = RunCompiledProgramOnGpu(state, prog, std::vector<const DeviceColumn *>(1u, &hcol), LogicalType::UTINYINT);
        CheckPrimStatus(DeviceMemcpyD2D(papi, out_u8.data.As<uint8_t>() + pos, pid_c.data.Data(), want, state.device_id),
                        "ComputeChunkedPartitionIdsU8OnGpu:memcpy_d2d");
        pos += want;
    }
    part_u8_out = std::move(out_u8); return true;
}

inline DeviceColumn EvalPartEqU8OnGpu(ExecRuntimeState &state, const DeviceColumn &part_u8, uint32_t part_id) {
    TenzzaExprProgramDesc prog{}; prog.num_instructions = 3u; prog.output_reg = 2u; prog.output_dtype = TENZZA_DTYPE_BOOL; prog.num_inputs = 1u; prog.max_live_regs = 3u;
    SetJoinInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U8);
    SetJoinInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U8, static_cast<int64_t>(part_id));
    SetJoinInstr(prog.instructions[2], TENZZA_EOP_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    return RunCompiledProgramOnGpu(state, prog, std::vector<const DeviceColumn *>(1u, &part_u8), LogicalType::BOOLEAN);
}

inline uint64_t SelectPartitionRowIdsOnGpu(ExecRuntimeState &state, const DeviceColumn &part_u8, uint32_t part_id,
                                           uint64_t n, DeviceBuffer &d_rids_out, const char *tag) {
    DeviceColumn pmask = EvalPartEqU8OnGpu(state, part_u8, part_id);
    d_rids_out.Allocate(n * sizeof(uint32_t), state.device_id); uint64_t cnt = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(pmask.data.As<uint8_t>(), nullptr, n, d_rids_out.As<uint32_t>(), &cnt, state.device_id), tag);
    state.RecordKernelLaunch(1ULL); return cnt;
}

inline uint32_t ComputeWindowPartitionCount(uint64_t est_scratch, uint64_t headroom) {
    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, (headroom * 2ULL) / 5ULL);
    return std::max<uint32_t>(4u, std::min<uint32_t>(8u, static_cast<uint32_t>((est_scratch + safe_slice - 1ULL) / safe_slice)));
}

inline void RecordPartitionedWinAqe(ExecRuntimeState &state, const ExecNode &node, const char *from_s, const char *to_s,
                                    uint64_t rows, uint32_t num_parts) {
    if (!state.profiler) return;
    AqeTriggerRecord rec; rec.stage_id = node.phys_plan.pipeline_stage_id; rec.trigger_kind = "LiveVramHeadroom";
    rec.from_strategy = from_s; rec.to_strategy = to_s; rec.estimated_rows = rows; rec.actual_rows = rows;
    rec.reason = "AqeReason::LiveVramHeadroom (parts=" + std::to_string(num_parts) + ")";
    state.profiler->RecordAqeTrigger(rec);
}

template <typename ExecWinSliceFn>
inline bool TryExecutePartitionedWindowOnPreparedInput(
    ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
    const std::vector<uint8_t> *win_needed_or_null, bool share_input_cols,
    ExecWinSliceFn exec_slice_fn, DeviceTable &out_table, int partition_depth = 0) {
    if (partition_depth > 0 || input.row_count < 4096ULL || input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<const Expression *> part_exprs;
    if (!ExtractSharedPartitionKeyExprs(node, win_needed_or_null, part_exprs)) return false;

    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id), est_scratch = input.row_count * 48ULL;
    const bool planner_part = (node.phys_plan.cost_selected && node.phys_plan.window_strategy == WindowStrategy::ScratchPartitioned);
    if (!planner_part && (headroom == std::numeric_limits<uint64_t>::max() || !plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(headroom, input.row_count, est_scratch))) return false;
    const uint32_t num_parts = ComputeWindowPartitionCount(est_scratch, (headroom == std::numeric_limits<uint64_t>::max()) ? (256ULL << 20) : headroom);

    const auto &papi = GetPrimitivesApi();
    if (!papi.library_loaded || !papi.select_nonzero) return false;
    DeviceColumn part_u8;
    if (!ComputeChunkedPartitionIdsU8OnGpu(state, input, part_exprs, num_parts, part_u8)) return false;
    RecordPartitionedWinAqe(state, node, "GeneralPartitioned", "ScratchPartitioned", input.row_count, num_parts);

    std::vector<uint8_t> win_used(input.columns.size(), 0u);
    for (size_t w = 0u; w < node.expressions.size(); ++w)
        if (!win_needed_or_null || w >= win_needed_or_null->size() || (*win_needed_or_null)[w])
            CollectBoundWindowAllRefsLocal(input, node.expressions[w]->Cast<BoundWindowExpression>(), win_used);

    const size_t n_win = node.expressions.size();
    std::vector<DeviceTable> rid_tables; rid_tables.reserve(num_parts);
    std::vector<std::vector<DeviceTable>> win_col_tables(n_win);
    for (size_t w = 0u; w < n_win; ++w) win_col_tables[w].reserve(num_parts);

    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceBuffer d_rids;
        const uint64_t part_n = SelectPartitionRowIdsOnGpu(state, part_u8, p, input.row_count, d_rids, "TryExecutePartitionedWindow:select_nonzero");
        if (part_n == 0ULL) continue;
        DeviceTable part_in; part_in.row_count = part_n; part_in.device_id = state.device_id; part_in.bindings = input.bindings;
        part_in.columns.reserve(input.columns.size());
        for (size_t c = 0u; c < input.columns.size(); ++c)
            part_in.columns.push_back(win_used[c] ? GatherColumn(input.columns[c], d_rids.As<int32_t>(), part_n, false, state.device_id)
                                                  : AllocateDeviceColumn(input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, false, state.device_id));
        DeviceTable part_win = exec_slice_fn(part_in, partition_depth + 1);
        part_in = DeviceTable();

        DeviceColumn rid_col; rid_col.logical_type = LogicalType::UINTEGER; rid_col.dtype = TENZZA_DTYPE_U32;
        rid_col.row_count = part_n; rid_col.device_id = state.device_id; rid_col.has_nulls = false;
        rid_col.data.Allocate(part_n * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(DeviceMemcpyD2D(papi, rid_col.data.Data(), d_rids.Data(), part_n * sizeof(uint32_t), state.device_id), "TryExecutePartitionedWindow:copy_rids");
        d_rids.Reset();
        DeviceTable rid_t; rid_t.row_count = part_n; rid_t.device_id = state.device_id; rid_t.bindings.push_back(ColumnBinding(0, 0)); rid_t.columns.push_back(std::move(rid_col));
        rid_tables.push_back(std::move(rid_t));
        for (size_t w = 0u; w < n_win; ++w) {
            if (win_needed_or_null && w < win_needed_or_null->size() && !(*win_needed_or_null)[w]) continue;
            DeviceTable wt; wt.row_count = part_n; wt.device_id = state.device_id; wt.bindings.push_back(ColumnBinding(0, 0)); wt.columns.push_back(std::move(part_win.columns[w]));
            win_col_tables[w].push_back(std::move(wt));
        }
    }
    part_u8 = DeviceColumn();

    DeviceTable all_rids = ConcatDeviceTablesOnGpu(state, rid_tables, vector<LogicalType>(1u, LogicalType::UINTEGER), vector<ColumnBinding>(1u, ColumnBinding(0, 0)));
    rid_tables.clear();
    TenzzaColumnView rview = all_rids.columns[0].MakeView();
    TenzzaTableDesc rtdesc{}; rtdesc.num_cols = 1u; rtdesc.row_count = all_rids.row_count; rtdesc.cols = &rview;
    TenzzaSortKeySpec rspec{}; rspec.col_idx = 0u; rspec.order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
    TenzzaSortPlanDesc rplan{}; rplan.num_keys = 1u; rplan.keys = &rspec;
    DeviceBuffer d_inv(all_rids.row_count * sizeof(uint32_t), state.device_id); uint64_t sorted_n = 0ULL;
    DispatchSortMultiKey(rtdesc, rplan, d_inv.As<uint32_t>(), &sorted_n, state.device_id); state.RecordKernelLaunch(1ULL);
    all_rids = DeviceTable();

    DeviceTable out; out.row_count = input.row_count; out.device_id = state.device_id;
    if (share_input_cols) { out.bindings = node.output_bindings; out.columns.reserve(input.columns.size() + n_win); for (size_t c = 0u; c < input.columns.size(); ++c) out.columns.push_back(ShareColumn(input.columns[c])); }
    else out.columns.reserve(n_win);
    for (size_t w = 0u; w < n_win; ++w) {
        if (win_needed_or_null && w < win_needed_or_null->size() && !(*win_needed_or_null)[w]) { out.columns.push_back(DeviceColumn()); continue; }
        DeviceTable cat_w = ConcatDeviceTablesOnGpu(state, win_col_tables[w], vector<LogicalType>(1u, win_col_tables[w][0].columns[0].logical_type), vector<ColumnBinding>(1u, ColumnBinding(0, 0)));
        win_col_tables[w].clear();
        out.columns.push_back(GatherColumn(cat_w.columns[0], d_inv.As<int32_t>(), sorted_n, false, state.device_id));
    }
    out_table = std::move(out); return true;
}

template <typename ExecWinSliceFn>
inline bool TryExecutePartitionedQualifyFilter(ExecRuntimeState &state, const ExecNode &filter_node,
                                               const std::vector<const ExecNode *> &peeled_projs,
                                               const ExecNode &win_node, ExecWinSliceFn exec_slice_fn,
                                               DeviceTable &out_table, int partition_depth = 0) {
    if (partition_depth > 0 || filter_node.expressions.empty() || win_node.children.size() != 1u || !win_node.children[0] || win_node.expressions.empty()) return false;
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi] || ExprContainsErrorFunction(*filter_node.expressions[fi])) return false;
        CheckNonBinaryCollationOrThrow(*filter_node.expressions[fi]);
    }
    std::vector<const Expression *> part_exprs;
    if (!ExtractSharedPartitionKeyExprs(win_node, nullptr, part_exprs) ||
        QueryLiveArbitratorHeadroomBytes(state.device_id) == std::numeric_limits<uint64_t>::max()) return false;

    const PhysicalNodePlan *saved_plan = state.active_node_plan;
    DeviceTable base_in;
    state.active_node_plan = nullptr;
    try { base_in = ExecuteExecNode(state, *win_node.children[0]); } catch (...) { state.active_node_plan = saved_plan; throw; }
    state.active_node_plan = saved_plan;
    EnsureHostTableUploadedToGpu(state, base_in); EnsureCompactedOnGpu(base_in, state.device_id);
    if (base_in.row_count == 0ULL) { out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }
    if (base_in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id), est_scratch = base_in.row_count * 48ULL;
    const uint32_t num_parts = plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(headroom, base_in.row_count, est_scratch)
                                   ? ComputeWindowPartitionCount(est_scratch, headroom) : 1u;
    const auto &papi = GetPrimitivesApi();
    if (!papi.library_loaded || !papi.select_nonzero) return false;
    DeviceColumn part_u8;
    if (num_parts > 1u) {
        bool part_ok = false;
        state.active_node_plan = nullptr;
        try { part_ok = ComputeChunkedPartitionIdsU8OnGpu(state, base_in, part_exprs, num_parts, part_u8); }
        catch (...) { state.active_node_plan = saved_plan; throw; }
        state.active_node_plan = saved_plan;
        if (!part_ok) return false;
    }
    if (num_parts > 1u) RecordPartitionedWinAqe(state, win_node, "QualifyTopK", "PartitionedQualify", base_in.row_count, num_parts);

    std::vector<DeviceTable> surv_parts; surv_parts.reserve(num_parts);
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceTable slice_in;
        if (num_parts == 1u) slice_in = std::move(base_in);
        else {
            DeviceBuffer d_rids;
            const uint64_t part_n = SelectPartitionRowIdsOnGpu(state, part_u8, p, base_in.row_count, d_rids, "TryExecutePartitionedQualifyFilter:part_select");
            if (part_n == 0ULL) continue;
            slice_in = GatherTable(base_in, d_rids.As<int32_t>(), part_n, false, state.device_id);
        }
        DeviceTable stage;
        state.active_node_plan = nullptr;
        try { stage = exec_slice_fn(slice_in, partition_depth + 1); }
        catch (...) { state.active_node_plan = saved_plan; throw; }
        state.active_node_plan = saved_plan;
        slice_in = DeviceTable();
        for (size_t pi = peeled_projs.size(); pi > 0u; --pi) {
            const ExecNode *pr = peeled_projs[pi - 1u];
            state.active_node_plan = pr->phys_plan.cost_selected ? &pr->phys_plan : nullptr;
            try { stage = ExecuteProjectionNodeWithInput(state, *pr, std::move(stage)); }
            catch (...) { state.active_node_plan = saved_plan; throw; }
            state.active_node_plan = saved_plan;
        }
        DeviceColumn pred = EvaluateConjunctionOnGpu(state, stage, filter_node.expressions, ExprLoweringSite::WHERE_FILTER);
        if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
        DeviceBuffer d_keep(stage.row_count * sizeof(uint32_t), state.device_id); uint64_t keep_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                            stage.row_count, d_keep.As<uint32_t>(), &keep_n, state.device_id),
                        "TryExecutePartitionedQualifyFilter:qualify_select");
        pred = DeviceColumn(); state.RecordKernelLaunch(1ULL);
        if (keep_n == 0ULL) continue;

        DeviceTable kept; kept.row_count = keep_n; kept.device_id = state.device_id; kept.bindings = filter_node.output_bindings;
        const size_t out_c = filter_node.projection_map.empty() ? stage.columns.size() : filter_node.projection_map.size();
        kept.columns.reserve(out_c);
        for (size_t i = 0u; i < out_c; ++i)
            kept.columns.push_back(GatherColumn(stage.columns[filter_node.projection_map.empty() ? static_cast<idx_t>(i) : filter_node.projection_map[i]],
                                                d_keep.As<int32_t>(), keep_n, false, state.device_id));
        surv_parts.push_back(std::move(kept));
    }
    if (surv_parts.empty()) out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id);
    else if (surv_parts.size() == 1u) out_table = std::move(surv_parts[0]);
    else out_table = ConcatDeviceTablesOnGpu(state, surv_parts, filter_node.output_types, filter_node.output_bindings);
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
