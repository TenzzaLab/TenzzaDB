// SPDX-License-Identifier: Apache-2.0
// Native GPU operators for:
//   - F11: Unsorted Scan + Filter + LIMIT [OFFSET] per-RG early-stop on multi-RG `.tzdb` tables
//   - F12: Filter + inline E3 expression sort key + Top-N / Order-By via
//          `tenzza_sort_multi_key_expr_filtered`
// Strict -std=c++11; ZERO optimizer/ includes; canonical IsTableFunctionName scan dispatch.

#include "executor/ops_scan_limit.hpp"

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

bool IsHostBackedTable(const DeviceTable &tbl);
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);
DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);

namespace {

bool ApplyFilterMaskAndCompact(ExecRuntimeState &state, DeviceTable &tbl, const vector<unique_ptr<Expression>> &preds) {
    if (tbl.row_count == 0ULL || preds.empty()) return true;
    DeviceColumn pred_col = EvaluateConjunctionOnGpu(state, tbl, preds, ExprLoweringSite::WHERE_FILTER);
    if (pred_col.dtype != TENZZA_DTYPE_BOOL) pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    tbl.has_filter_bitmask = true; tbl.filter_bitmask = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    tbl.has_filter_surviving_count = false; tbl.filter_surviving_count = 0ULL; tbl.filter_surviving_row_ids.Reset();
    EnsureCompactedOnGpu(tbl, state.device_id);
    return true;
}

bool IsWarmResidentOrNonTzdbScan(ExecRuntimeState &state, const ExecNode &scan_node) {
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data) return true;
    std::shared_ptr<TzdbTableHandle> tz = ast_analysis::ResolveTzdbHandleForScan(state.exec_ctx.client, scan_node);
    if (!tz) return true;
    const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (state.device_id != 0 || store == nullptr || store->has_col == nullptr) return false;
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
        if (use_proj_ids && i >= scan_node.projection_ids.size()) return false;
        const idx_t rel_col = use_proj_ids ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        if (rel_col >= scan_node.column_ids.size()) return false;
        const ColumnIndex &ci = scan_node.column_ids[rel_col];
        if (ci.IsRowIdColumn()) continue;
        if (ci.IsVirtualColumn()) return false;
        if (store->has_col(TenzzaColKey{tz->table_hash(), tz->total_rows(), static_cast<uint32_t>(ci.GetPrimaryIndex()), 0u}) == TENZZA_COL_ABSENT) return false;
    }
    return true;
}

bool TryExecuteLazyFilterForTopN(ExecRuntimeState &state, const ExecNode &flt_node, DeviceTable &out_table) {
    if (flt_node.kind != ExecNodeKind::FILTER || flt_node.children.size() != 1u || !flt_node.children[0] || flt_node.expressions.empty()) return false;
    for (size_t i = 0u; i < flt_node.expressions.size(); ++i)
        if (flt_node.expressions[i] && ExprContainsErrorFunction(*flt_node.expressions[i])) return false;
    const ExecNode &flt_child = *flt_node.children[0];
    if (flt_child.kind != ExecNodeKind::SEQ_SCAN || !IsWarmResidentOrNonTzdbScan(state, flt_child)) return false;

    DeviceTable scan_tbl = ExecuteExecNode(state, flt_child);
    if (IsHostBackedTable(scan_tbl)) EnsureHostTableUploadedToGpu(state, scan_tbl);
    if (scan_tbl.row_count == 0ULL) { out_table = ops_detail::MakeEmptyTableFromSchema(flt_node.output_types, flt_node.output_bindings, state.device_id); return true; }

    DeviceColumn pred_col;
    if (scan_tbl.has_filter_bitmask) {
        auto retry_compacted = [&]() -> bool {
            EnsureCompactedOnGpu(scan_tbl, state.device_id);
            if (scan_tbl.row_count == 0ULL) { out_table = ops_detail::MakeEmptyTableFromSchema(flt_node.output_types, flt_node.output_bindings, state.device_id); return true; }
            pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions, ExprLoweringSite::WHERE_FILTER);
            return false;
        };
        try { pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions, ExprLoweringSite::WHERE_FILTER); }
        catch (const OutOfRangeException &) { if (retry_compacted()) return true; }
        catch (const ConversionException &) { if (retry_compacted()) return true; }
    } else {
        pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions, ExprLoweringSite::WHERE_FILTER);
    }
    if (pred_col.IsStoreRef()) EnsureFlatOnGpu(pred_col, state.device_id);
    if (pred_col.dtype != TENZZA_DTYPE_BOOL) pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    DeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (scan_tbl.has_filter_bitmask) {
        fbits = IntersectBitmasksOnGpu(scan_tbl.filter_bitmask, fbits, scan_tbl.row_count, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }
    if (flt_node.projection_map.empty()) { out_table = std::move(scan_tbl); out_table.bindings = flt_node.output_bindings; }
    else {
        out_table = DeviceTable(); out_table.row_count = scan_tbl.row_count; out_table.device_id = state.device_id;
        out_table.bindings = flt_node.output_bindings; out_table.columns.reserve(flt_node.projection_map.size());
        for (size_t i = 0u; i < flt_node.projection_map.size(); ++i) out_table.columns.push_back(std::move(scan_tbl.columns[flt_node.projection_map[i]]));
    }
    uint64_t surv_cnt = 0ULL;
    const bool counted = (out_table.row_count >= 65536ULL) && ops_detail::TryCountBitmaskSetBitsOnGpu(state, fbits, out_table.row_count, surv_cnt);
    out_table.has_filter_bitmask = true; out_table.filter_bitmask = std::move(fbits);
    out_table.has_filter_surviving_count = counted; out_table.filter_surviving_count = counted ? surv_cnt : 0ULL;
    out_table.filter_surviving_row_ids.Reset();
    return true;
}

bool TryResolveDirectSlotInTable(const Expression &expr, const DeviceTable &tbl, idx_t &slot_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>();
        return cr.depth == 0 && tbl.FindColumnByBinding(cr.binding, slot_out);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const auto &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < tbl.columns.size()) { slot_out = br.index; return true; }
    }
    return false;
}

bool CanProbeLowerOrderExpr(const Expression &expr) {
    ExprLoweringOptions opts; opts.site = ExprLoweringSite::PROJECTION;
    const LoweredExprProgram p = ExprProgramLowerer::LowerExpression(expr, opts);
    return p.ok && !p.uses_int128 && !p.produces_varchar && p.string_ops.empty() && p.program.collation_is_non_binary == 0u &&
           p.program.output_dtype != TENZZA_DTYPE_I128 && p.program.output_dtype != TENZZA_DTYPE_VARCHAR;
}

bool ExecuteFusedExprSortCore(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &base_table,
                              const std::vector<const Expression *> &order_exprs, const ExecNode *peeled_proj_or_null,
                              DeviceTable &out_table, bool allow_all_plain_topn = false) {
    if (order_exprs.empty() || order_exprs.size() != node.orders.size() || order_exprs.size() > TENZZA_SORT_MAX_KEYS ||
        !GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered() || IsHostBackedTable(base_table)) return false;

    const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const bool use_topn_mode = is_topn && (state.forced_variant != "sort.v2_multi_key_gpu");
    auto record_sort_variant = [&]() {
        if (use_topn_mode) state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        else state.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
    };
    const uint64_t offset_m = (is_topn && node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t limit_k = (is_topn && node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : base_table.row_count;
    if (base_table.row_count == 0ULL || (is_topn && limit_k == 0ULL)) {
        record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true;
    }
    if (is_topn && offset_m >= base_table.row_count) return false;

    std::vector<TenzzaDType> base_dtypes(base_table.columns.size()); std::vector<uint8_t> base_nested(base_table.columns.size(), 0u);
    for (size_t c = 0u; c < base_table.columns.size(); ++c) { base_dtypes[c] = base_table.columns[c].dtype; base_nested[c] = base_table.columns[c].IsNativeNested() ? 1u : 0u; }

    std::vector<idx_t> compact_base_slots; std::unordered_map<idx_t, uint32_t> base_to_compact;
    std::vector<TenzzaSortKeySpec> key_specs(order_exprs.size()); std::vector<LoweredExprProgram> lowered_progs(order_exprs.size());
    std::vector<uint8_t> is_expr_key(order_exprs.size(), 0u); bool any_expr_key = false;

    for (size_t k = 0u; k < order_exprs.size(); ++k) {
        const Expression *oe = order_exprs[k]; if (!oe || ExprContainsErrorFunction(*oe)) return false;
        CheckNonBinaryCollationOrThrow(*oe);
        std::memset(&key_specs[k], 0, sizeof(TenzzaSortKeySpec));
        key_specs[k].order_flags = ((node.orders[k].type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
            ((node.orders[k].null_order == OrderByNullType::NULLS_LAST || node.orders[k].null_order == OrderByNullType::ORDER_DEFAULT) ? TENZZA_ORDER_NULLS_LAST : TENZZA_ORDER_NULLS_FIRST);
        idx_t direct_slot = 0;
        if (ast_analysis::IsBareColOrBoundRef(*oe) && TryResolveDirectSlotInTable(*oe, base_table, direct_slot)) {
            auto it = base_to_compact.find(direct_slot); uint32_t cidx = 0u;
            if (it != base_to_compact.end()) cidx = it->second;
            else { if (compact_base_slots.size() >= 255u) return false; cidx = static_cast<uint32_t>(compact_base_slots.size()); compact_base_slots.push_back(direct_slot); base_to_compact[direct_slot] = cidx; }
            key_specs[k].col_idx = cidx;
        } else {
            if (!ast_analysis::TryLowerOrderExprToCompactProgram(*oe, base_table.bindings, base_dtypes, base_nested, true, compact_base_slots, base_to_compact, nullptr, lowered_progs[k])) return false;
            is_expr_key[k] = 1u; any_expr_key = true;
        }
    }
    if ((!any_expr_key && !(allow_all_plain_topn && is_topn)) || (compact_base_slots.empty() && !any_expr_key)) return false;

    bool used_compacted_filter = false; DeviceBuffer d_surv_ids; uint64_t eff_rows = base_table.row_count;
    const uint64_t *d_filter = base_table.has_filter_bitmask ? base_table.filter_bitmask.As<uint64_t>() : nullptr;
    if (base_table.has_filter_bitmask && base_table.row_count > 0ULL) {
        bool has_surv_cnt = base_table.has_filter_surviving_count; uint64_t surv_cnt = base_table.filter_surviving_count;
        if (!has_surv_cnt && base_table.row_count >= 65536ULL) has_surv_cnt = ops_detail::TryCountBitmaskSetBitsOnGpu(state, base_table.filter_bitmask, base_table.row_count, surv_cnt);
        if (has_surv_cnt && surv_cnt == 0ULL) { record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        if (has_surv_cnt && surv_cnt * 8ULL < base_table.row_count) {
            uint64_t actual_surv = 0ULL;
            if (base_table.device_id == state.device_id && !base_table.filter_surviving_row_ids.Empty() && surv_cnt <= base_table.row_count && surv_cnt * sizeof(uint32_t) <= base_table.filter_surviving_row_ids.SizeBytes()) {
                d_surv_ids = base_table.filter_surviving_row_ids.Share(); actual_surv = surv_cnt;
            } else {
                d_surv_ids.Allocate(std::max<uint64_t>(1ULL, surv_cnt) * sizeof(uint32_t), state.device_id);
                CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, base_table.filter_bitmask.As<uint64_t>(), base_table.row_count, d_surv_ids.As<uint32_t>(), &actual_surv, state.device_id),
                                "ExecuteFusedExprSortCore:compact_selective_filter");
                state.RecordKernelLaunch(1ULL);
            }
            if (actual_surv == 0ULL) { record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
            eff_rows = actual_surv; d_filter = nullptr; used_compacted_filter = true;
        }
    }

    DeviceTable compact_table; compact_table.row_count = eff_rows; compact_table.device_id = state.device_id; compact_table.columns.reserve(compact_base_slots.size());
    for (size_t i = 0u; i < compact_base_slots.size(); ++i)
        compact_table.columns.push_back(used_compacted_filter ? GatherColumn(base_table.columns[compact_base_slots[i]], d_surv_ids.As<int32_t>(), eff_rows, false, state.device_id)
                                                              : ShareColumn(base_table.columns[compact_base_slots[i]]));

    std::vector<uint8_t> compact_used_by_expr(compact_table.columns.size(), 0u);
    std::vector<const TenzzaExprProgramDesc *> prog_ptrs(order_exprs.size(), nullptr);
    for (size_t k = 0u; k < order_exprs.size(); ++k) {
        if (is_expr_key[k] == 0u) continue;
        lowered_progs[k].program.num_inputs = static_cast<uint8_t>(compact_table.columns.size()); prog_ptrs[k] = &lowered_progs[k].program;
        for (uint16_t pc = 0u; pc < lowered_progs[k].program.num_instructions; ++pc) {
            const TenzzaExprInstr &ins = lowered_progs[k].program.instructions[pc];
            if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < compact_used_by_expr.size()) compact_used_by_expr[ins.src0_reg] = 1u;
        }
    }
    for (size_t c = 0u; c < compact_table.columns.size(); ++c) {
        DeviceColumn &col = compact_table.columns[c];
        if (col.IsNativeNested()) return false;
        if (col.IsTransientDict() || (col.IsIndexedStoreRef() && (compact_used_by_expr[c] != 0u || !col.CanUseIndexedFlexStr()))) EnsureFlatOnGpu(col, state.device_id);
    }

    std::vector<TenzzaColumnView> compact_views; compact_views.reserve(compact_table.columns.size());
    for (size_t c = 0u; c < compact_table.columns.size(); ++c) compact_views.push_back(compact_table.columns[c].MakeViewAllowIndexed());
    TenzzaTableDesc compact_desc{}; compact_desc.num_cols = static_cast<uint32_t>(compact_views.size()); compact_desc.row_count = compact_table.row_count;
    compact_desc.cols = compact_views.empty() ? nullptr : &compact_views[0];

    const uint64_t out_cap = use_topn_mode ? ((offset_m >= eff_rows) ? 0ULL : std::min<uint64_t>(limit_k, eff_rows - offset_m)) : eff_rows;
    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(key_specs.size()); plan.stable_tiebreak = 1u;
    plan.has_limit = use_topn_mode ? 1u : 0u; plan.limit_k = use_topn_mode ? out_cap : 0ULL; plan.offset_m = use_topn_mode ? offset_m : 0ULL; plan.keys = &key_specs[0];

    DeviceBuffer d_out_ids(std::max<uint64_t>(1ULL, out_cap) * sizeof(uint32_t), state.device_id); uint64_t out_count = 0ULL;
    const int32_t rc = TryDispatchSortMultiKeyExprFiltered(compact_desc, plan, &prog_ptrs[0], d_filter, d_out_ids.As<uint32_t>(), &out_count, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) return false;
    ThrowOnSortStatus(rc); record_sort_variant(); state.RecordKernelLaunch(1ULL);
    if (out_count == 0ULL) { out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }

    if (used_compacted_filter) {
        DeviceColumn sc; sc.logical_type = LogicalType::UINTEGER; sc.dtype = TENZZA_DTYPE_U32; sc.row_count = eff_rows; sc.device_id = state.device_id; sc.data = d_surv_ids.Share();
        DeviceColumn mapped_ids = GatherColumn(sc, d_out_ids.As<int32_t>(), out_count, false, state.device_id);
        state.RecordKernelLaunch(1ULL); d_out_ids = std::move(mapped_ids.data);
    }

    auto finish_slice = [&](DeviceTable &&tbl, bool ensure_gpu) {
        if (is_topn && !use_topn_mode) {
            if (offset_m >= tbl.row_count) out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            else {
                const uint64_t take = std::min<uint64_t>(limit_k, tbl.row_count - offset_m);
                if (ensure_gpu) EnsureHostTableUploadedToGpu(state, tbl);
                out_table = SliceTable(tbl, offset_m, take, state.device_id); out_table.bindings = node.output_bindings;
            }
        } else out_table = std::move(tbl);
    };

    if (peeled_proj_or_null != nullptr) {
        DeviceTable projected = ExecuteProjectionNodeWithInput(state, *peeled_proj_or_null, GatherTable(base_table, d_out_ids.As<int32_t>(), out_count, false, state.device_id));
        if (!node.projection_map.empty()) {
            DeviceTable mapped; mapped.row_count = projected.row_count; mapped.device_id = state.device_id; mapped.bindings = node.output_bindings;
            mapped.columns.reserve(node.projection_map.size());
            for (size_t i = 0u; i < node.projection_map.size(); ++i) mapped.columns.push_back(ShareColumn(projected.columns[node.projection_map[i]]));
            projected = std::move(mapped);
        } else projected.bindings = node.output_bindings;
        finish_slice(std::move(projected), true); return true;
    }

    DeviceTable sorted; sorted.row_count = out_count; sorted.device_id = state.device_id; sorted.bindings = node.output_bindings;
    const size_t n_out = node.projection_map.empty() ? base_table.columns.size() : node.projection_map.size();
    sorted.columns.reserve(n_out);
    for (size_t i = 0u; i < n_out; ++i) {
        const idx_t src_c = node.projection_map.empty() ? static_cast<idx_t>(i) : node.projection_map[i];
        sorted.columns.push_back(GatherColumn(base_table.columns[src_c], d_out_ids.As<int32_t>(), out_count, false, state.device_id));
    }
    finish_slice(std::move(sorted), false); return true;
}

} // namespace

// F11 Public Entrypoint: Unsorted Scan + Filter + LIMIT [OFFSET] Early-Stop
//   Path A (Unfiltered): O(1) tzdb_point_extract / zero-copy warm gather for exact [M..M+K-1]
//   Path B (Warm filter cols, even with cold payload cols): growing-window GPU early-stop
//           (4K -> 32K -> 256K -> 2M -> S1 full-table fallback for rare filters) + late-mat <= K
//   Path C (Cold filter cols): decode ONLY filter cols per RG, capped at 8 RGs (rare filters
//           bail cleanly to parallel GPU) + O(1) point-extract late-mat of <= K payload rows
bool TryExecuteEarlyStopScanLimit(ExecRuntimeState &state, const ExecNode &limit_node, DeviceTable &out_table) {
    if (limit_node.kind != ExecNodeKind::LIMIT || limit_node.children.size() != 1u || !limit_node.children[0] ||
        !limit_node.has_limit || limit_node.limit_val < 0LL) return false;
    if (!state.forced_variant.empty() && state.forced_variant != "scan.filtered" && state.forced_variant != "expr.e3_bytecode_vm" &&
        state.forced_variant != "expr.e4_microtile" && state.forced_variant != "str.s2_flat") return false;

    const uint64_t lim = static_cast<uint64_t>(limit_node.limit_val);
    const uint64_t off = (limit_node.has_offset && limit_node.offset_val > 0LL) ? static_cast<uint64_t>(limit_node.offset_val) : 0ULL;
    if (off > std::numeric_limits<uint64_t>::max() - lim) return false;
    const uint64_t target_rows = off + lim;

    std::vector<const ExecNode *> proj_chain, filter_chain; const ExecNode *cur = limit_node.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && proj_chain.size() < 4u && cur->children.size() == 1u && cur->children[0]) { proj_chain.push_back(cur); cur = cur->children[0].get(); }
    while (cur && cur->kind == ExecNodeKind::FILTER && filter_chain.size() < 4u && cur->children.size() == 1u && cur->children[0]) { filter_chain.push_back(cur); cur = cur->children[0].get(); }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->bind_data || !cur->table_function.projection_pushdown) return false;
    const ExecNode &scan_node = *cur;

    std::shared_ptr<TzdbTableHandle> tz = ast_analysis::ResolveTzdbHandleForScan(state.exec_ctx.client, scan_node);
    if (!tz || tz->rg_count() == 0u || tz->total_rows() == 0ULL) return false;

    auto has_err = [](const vector<unique_ptr<Expression>> &es) {
        for (size_t i = 0u; i < es.size(); ++i) if (es[i] && ExprContainsErrorFunction(*es[i])) return true;
        return false;
    };
    if (has_err(scan_node.expressions)) return false;
    for (size_t i = 0u; i < filter_chain.size(); ++i) if (has_err(filter_chain[i]->expressions)) return false;
    for (size_t i = 0u; i < proj_chain.size(); ++i) if (has_err(proj_chain[i]->expressions)) return false;

    for (size_t i = 0u; i < scan_node.output_types.size(); ++i) CheckNonBinaryCollationInTypeOrThrow(scan_node.output_types[i]);
    for (size_t i = 0u; i < limit_node.output_types.size(); ++i) CheckNonBinaryCollationInTypeOrThrow(limit_node.output_types[i]);
    for (size_t i = 0u; i < scan_node.expressions.size(); ++i) if (scan_node.expressions[i]) CheckNonBinaryCollationOrThrow(*scan_node.expressions[i]);
    for (size_t f = 0u; f < filter_chain.size(); ++f)
        for (size_t i = 0u; i < filter_chain[f]->expressions.size(); ++i)
            if (filter_chain[f]->expressions[i]) CheckNonBinaryCollationOrThrow(*filter_chain[f]->expressions[i]);
    for (size_t p = 0u; p < proj_chain.size(); ++p)
        for (size_t i = 0u; i < proj_chain[p]->expressions.size(); ++i)
            if (proj_chain[p]->expressions[i]) CheckNonBinaryCollationOrThrow(*proj_chain[p]->expressions[i]);

    if (lim == 0ULL) {
        SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
        state.RecordVariant("scan.filtered", "filtered_scan"); state.RecordKernelLaunch(1ULL);
        out_table = ops_detail::MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
        return true;
    }

    bool has_table_filters = false;
    if (scan_node.table_filters) {
        for (const auto &e : scan_node.table_filters->filters) {
            if (e.second) { has_table_filters = true; break; }
        }
    }
    bool has_chain_filters = false;
    for (size_t f = 0u; f < filter_chain.size(); ++f) {
        if (!filter_chain[f]->expressions.empty()) { has_chain_filters = true; break; }
    }
    const bool has_any_filter = has_table_filters || !scan_node.expressions.empty() || has_chain_filters;

    bool all_filters_non_throwing = true;
    for (size_t i = 0u; all_filters_non_throwing && i < scan_node.expressions.size(); ++i) {
        if (scan_node.expressions[i] &&
            !ast_analysis::IsNonThrowingExpr(*scan_node.expressions[i], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) {
            all_filters_non_throwing = false;
        }
    }
    for (size_t f = 0u; all_filters_non_throwing && f < filter_chain.size(); ++f) {
        for (size_t i = 0u; all_filters_non_throwing && i < filter_chain[f]->expressions.size(); ++i) {
            if (filter_chain[f]->expressions[i] &&
                !ast_analysis::IsNonThrowingExpr(*filter_chain[f]->expressions[i], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) {
                all_filters_non_throwing = false;
            }
        }
    }

    bool proj_all_non_throwing = true;
    for (size_t p = 0u; proj_all_non_throwing && p < proj_chain.size(); ++p) {
        for (size_t e = 0u; e < proj_chain[p]->expressions.size(); ++e) {
            if (!proj_chain[p]->expressions[e] ||
                !ast_analysis::IsNonThrowingExpr(*proj_chain[p]->expressions[e], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) {
                proj_all_non_throwing = false; break;
            }
        }
    }

    if (off >= tz->total_rows()) {
        if ((!has_any_filter || all_filters_non_throwing) && (proj_chain.empty() || proj_all_non_throwing)) {
            SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
            state.RecordVariant("scan.filtered", "filtered_scan"); state.RecordKernelLaunch(1ULL);
            out_table = ops_detail::MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
            return true;
        }
        return false;
    }

    const bool use_proj_ids = !scan_node.projection_ids.empty();
    const size_t n_scan_out = scan_node.output_bindings.size();
    std::vector<idx_t> scan_out_rel_cols; scan_out_rel_cols.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        if (use_proj_ids && i >= scan_node.projection_ids.size()) return false;
        const idx_t rel_col = use_proj_ids ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        if (rel_col >= scan_node.column_ids.size()) return false;
        scan_out_rel_cols.push_back(rel_col);
    }

    // Compose filter_chain projection_maps bottom-up so late materialization fetches ONLY
    // columns that survive filter_chain (preserving exact schema & bindings for proj_chain).
    std::vector<size_t> post_flt_scan_slots(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) post_flt_scan_slots[i] = i;
    for (size_t f = filter_chain.size(); f > 0u; --f) {
        const ExecNode &flt = *filter_chain[f - 1u];
        if (!flt.projection_map.empty()) {
            std::vector<size_t> next_slots; next_slots.reserve(flt.projection_map.size());
            for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                if (flt.projection_map[p] >= post_flt_scan_slots.size()) return false;
                next_slots.push_back(post_flt_scan_slots[flt.projection_map[p]]);
            }
            post_flt_scan_slots = std::move(next_slots);
        }
    }
    const vector<ColumnBinding> &post_flt_bindings =
        filter_chain.empty() ? scan_node.output_bindings : filter_chain.front()->output_bindings;
    const vector<LogicalType> &post_flt_types =
        filter_chain.empty() ? scan_node.output_types : filter_chain.front()->output_types;
    if (post_flt_scan_slots.size() != post_flt_bindings.size()) return false;

    const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    auto is_cidx_warm = [&](uint32_t cidx) -> bool {
        return state.device_id == 0 && store != nullptr && store->has_col != nullptr &&
               store->has_col(TenzzaColKey{tz->table_hash(), tz->total_rows(), cidx, 0u}) != TENZZA_COL_ABSENT;
    };

    // Helper: late-materialize exact winning global row IDs (either O(1) tzdb_point_extract
    // directly into host-backed ColumnDataCollection, or warm GPU gather + proj_chain).
    auto materialize_winning_rids = [&](const std::vector<uint64_t> &win_rids, bool offset_already_applied) -> bool {
        const uint64_t skip_off = offset_already_applied ? 0ULL : off;
        if (win_rids.size() <= static_cast<size_t>(skip_off)) {
            SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
            state.RecordVariant("scan.filtered", "filtered_scan"); state.RecordKernelLaunch(1ULL);
            out_table = ops_detail::MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
            return true;
        }
        const bool can_slice_rids_early = (!offset_already_applied && (proj_chain.empty() || proj_all_non_throwing));
        const size_t r_begin = can_slice_rids_early ? static_cast<size_t>(off) : 0u;
        const size_t r_count = can_slice_rids_early
                                   ? std::min<size_t>(static_cast<size_t>(lim), win_rids.size() - r_begin)
                                   : win_rids.size();
        const bool final_offset_needed = (!offset_already_applied && !can_slice_rids_early);

        // Zero-column scan (e.g. SELECT 1 FROM hits LIMIT 10)
        if (post_flt_scan_slots.empty()) {
            DeviceTable stage; stage.row_count = static_cast<uint64_t>(r_count); stage.device_id = state.device_id;
            stage.bindings = post_flt_bindings;
            for (size_t p = proj_chain.size(); p > 0u; --p) {
                stage = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(stage));
            }
            if (final_offset_needed) {
                EnsureHostTableUploadedToGpu(state, stage);
                stage = SliceTable(stage, off, std::min<uint64_t>(lim, stage.row_count - off), state.device_id);
            }
            stage.bindings = limit_node.output_bindings;
            SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
            state.RecordVariant("scan.filtered", "filtered_scan"); state.RecordKernelLaunch(1ULL);
            out_table = std::move(stage);
            return true;
        }

        // Check whether all output columns are warm resident GPU columns vs needing TZDB point extract.
        bool all_out_warm = (state.device_id == 0 && store != nullptr && store->has_col != nullptr);
        bool all_out_tzdb_ok = true;
        std::vector<uint32_t> tz_col_ids; tz_col_ids.reserve(post_flt_scan_slots.size());
        vector<LogicalType> tz_col_types; tz_col_types.reserve(post_flt_scan_slots.size());
        bool types_match_exact = true;
        for (size_t i = 0u; i < post_flt_scan_slots.size(); ++i) {
            const idx_t rel_col = scan_out_rel_cols[post_flt_scan_slots[i]];
            const ColumnIndex &ci = scan_node.column_ids[rel_col];
            if (ci.IsRowIdColumn()) {
                all_out_warm = false;
                tz_col_ids.push_back(TzdbTableHandle::kRowIdColSentinel);
                const LogicalType rt = (i < post_flt_types.size()) ? post_flt_types[i] : LogicalType::BIGINT;
                tz_col_types.push_back(rt);
                if (rt.id() != LogicalTypeId::BIGINT && rt.id() != LogicalTypeId::UBIGINT) all_out_tzdb_ok = false;
            } else if (ci.IsEmptyColumn()) {
                all_out_warm = false;
                tz_col_ids.push_back(TzdbTableHandle::kEmptyColSentinel);
                tz_col_types.push_back(i < post_flt_types.size() ? post_flt_types[i] : LogicalType::INTEGER);
            } else if (ci.IsVirtualColumn()) {
                return false;
            } else {
                const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
                if (cidx >= tz->num_cols()) return false;
                if (!is_cidx_warm(cidx)) all_out_warm = false;
                tz_col_ids.push_back(cidx);
                tz_col_types.push_back(tz->duckdb_types()[cidx]);
                if (i < post_flt_types.size() && tz->duckdb_types()[cidx] != post_flt_types[i]) types_match_exact = false;
            }
        }

        // Fast GPU gather path when ALL needed output columns are warm resident (< 8 cols or > 4096 rows).
        const bool prefer_warm_gpu_gather =
            all_out_warm && (!proj_chain.empty() || post_flt_scan_slots.size() < 8u || r_count > 4096u) &&
            tz->total_rows() <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
        if (prefer_warm_gpu_gather) {
#ifdef TENZZA_PACKED_VARCHAR_130
            ops_detail::StoreScanSource src;
            std::vector<ops_detail::StoreColSpec> scan_specs;
            if (ops_detail::TryResolveStoreScanSource(state, scan_node, src) &&
                ops_detail::ResolveScanOutputSpecs(src, scan_node, scan_specs)) {
                std::vector<ops_detail::StoreColSpec> out_specs; out_specs.reserve(post_flt_scan_slots.size());
                for (size_t i = 0u; i < post_flt_scan_slots.size(); ++i) out_specs.push_back(scan_specs[post_flt_scan_slots[i]]);
                std::vector<int32_t> rids32(r_count);
                for (size_t i = 0u; i < r_count; ++i) rids32[i] = static_cast<int32_t>(win_rids[r_begin + i]);
                DeviceBuffer d_rids(r_count * sizeof(int32_t), state.device_id);
                CheckPrimStatus(GetPrimitivesApi().memcpy_h2d(d_rids.Data(), &rids32[0], r_count * sizeof(int32_t), state.device_id),
                                "EarlyStopScanLimit:warm_rids_h2d");
                std::unordered_map<uint32_t, DeviceColumn> rrefs;
                std::vector<DeviceColumn> gcols;
                if (ops_detail::MaterializeSelectedStoreColsOnGpu(state, src, out_specs, d_rids.As<int32_t>(), static_cast<uint64_t>(r_count), rrefs, gcols, &d_rids)) {
                    DeviceTable stage; stage.row_count = static_cast<uint64_t>(r_count); stage.device_id = state.device_id;
                    stage.bindings = post_flt_bindings; stage.columns = std::move(gcols);
                    for (size_t i = 0u; i < stage.columns.size() && i < post_flt_types.size(); ++i) {
                        if (stage.columns[i].logical_type != post_flt_types[i]) stage.columns[i] = CastColumnOnGpu(state, stage.columns[i], post_flt_types[i]);
                    }
                    for (size_t p = proj_chain.size(); p > 0u; --p) {
                        stage = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(stage));
                    }
                    if (final_offset_needed) {
                        EnsureHostTableUploadedToGpu(state, stage);
                        stage = SliceTable(stage, off, std::min<uint64_t>(lim, stage.row_count - off), state.device_id);
                    }
                    stage.bindings = limit_node.output_bindings;
                    SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
                    state.RecordVariant("scan.filtered", "filtered_scan"); state.RecordKernelLaunch(1ULL);
                    out_table = std::move(stage);
                    return true;
                }
            }
#endif
        }

        // O(1) TZDB point-row extraction (handles SELECT * LIMIT 10 in < 0.5 ms and cold payload rows!)
        if (all_out_tzdb_ok && r_count <= 4096u) {
            std::vector<uint64_t> sub_rids(win_rids.begin() + r_begin, win_rids.begin() + r_begin + r_count);
            auto host_coll = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, tz_col_types);
            std::string rerr;
            if (tz->ReadRowsByRowIds(tz_col_ids, tz_col_types, sub_rids, *host_coll, rerr) &&
                static_cast<size_t>(host_coll->Count()) == r_count) {
                SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
                state.RecordVariant("scan.filtered", "filtered_scan"); state.RecordKernelLaunch(1ULL);
                if (proj_chain.empty() && types_match_exact && !final_offset_needed) {
                    out_table = MakeHostBackedTable(state, host_coll, limit_node.output_bindings);
                    return true;
                }
                DeviceTable stage = UploadCollectionToTable(*host_coll, post_flt_bindings, state.device_id);
                for (size_t i = 0u; i < stage.columns.size() && i < post_flt_types.size(); ++i) {
                    if (stage.columns[i].logical_type != post_flt_types[i]) stage.columns[i] = CastColumnOnGpu(state, stage.columns[i], post_flt_types[i]);
                }
                for (size_t p = proj_chain.size(); p > 0u; --p) {
                    stage = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(stage));
                }
                if (final_offset_needed) {
                    EnsureHostTableUploadedToGpu(state, stage);
                    stage = SliceTable(stage, off, std::min<uint64_t>(lim, stage.row_count - off), state.device_id);
                }
                stage.bindings = limit_node.output_bindings;
                out_table = std::move(stage);
                return true;
            }
        }
        return false;
    };

    // =========================================================================
    // PATH A: Unfiltered LIMIT K [OFFSET M] -> O(1) point extract / warm slice
    // =========================================================================
    if (!has_any_filter) {
        const uint64_t take = std::min<uint64_t>(lim, tz->total_rows() - off);
        if (take <= 65536ULL && (off == 0ULL || proj_chain.empty() || proj_all_non_throwing)) {
            if (take <= 4096ULL || (state.device_id == 0 && store != nullptr && store->has_col != nullptr)) {
                std::vector<uint64_t> exact_rids(static_cast<size_t>(take));
                for (uint64_t i = 0ULL; i < take; ++i) exact_rids[static_cast<size_t>(i)] = off + i;
                if (materialize_winning_rids(exact_rids, true)) return true;
            }
        }
        if (target_rows > 4096ULL || tz->total_rows() > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
        }
    }

    // =========================================================================
    // Collect ONLY filter-referenced columns (SEPARATING filter_cols from payload_cols!)
    // =========================================================================
    std::vector<TzdbGpuColSpec> filter_cols;
    std::unordered_map<idx_t, size_t> rel_to_fslot;
    auto register_filter_rel_col = [&](idx_t rel_col) -> bool {
        if (rel_to_fslot.count(rel_col)) return true;
        if (rel_col >= scan_node.column_ids.size()) return false;
        const ColumnIndex &ci = scan_node.column_ids[rel_col]; TzdbGpuColSpec sp;
        if (ci.IsRowIdColumn()) { sp = TzdbGpuColSpec(StorageIndex(0u), 0xFFFFFFFFu, LogicalType::BIGINT, TENZZA_DTYPE_I64, false, true); }
        else if (ci.IsVirtualColumn()) return false;
        else {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz->num_cols() || tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) return false;
            const LogicalType &lt = tz->duckdb_types()[cidx]; std::string coll; TenzzaDType dt = TENZZA_DTYPE_I64;
            if (HasNonBinaryVarcharCollationInType(lt, coll) || !TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TENZZA_DTYPE_I128) return false;
            sp = TzdbGpuColSpec(StorageIndex(cidx), cidx, lt, dt, (tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR || dt == TENZZA_DTYPE_VARCHAR), false);
        }
        rel_to_fslot[rel_col] = filter_cols.size();
        filter_cols.push_back(sp);
        return true;
    };

    if (scan_node.table_filters) {
        for (const auto &e : scan_node.table_filters->filters) {
            if (e.second && !register_filter_rel_col(e.first)) return false;
        }
    }
    // Map bindings/refs in scan_node.expressions and filter_chain to scan output slots.
    std::vector<uint8_t> scan_slot_used_by_filter(n_scan_out, 0u);
    {
        std::unordered_map<uint64_t, size_t> cur_bmap;
        std::vector<size_t> cur_slot_to_scan(n_scan_out);
        for (size_t i = 0u; i < n_scan_out; ++i) {
            cur_slot_to_scan[i] = i;
            cur_bmap[ops_detail::PackBindingKey(scan_node.output_bindings[i])] = i;
        }
        auto mark_expr_list = [&](const vector<unique_ptr<Expression>> &es) -> bool {
            std::unordered_set<uint64_t> bs; std::unordered_set<idx_t> rs; bool bad = false;
            for (size_t i = 0u; i < es.size(); ++i) {
                if (es[i] && (!ast_analysis::CollectExprRefsAst(*es[i], bs, rs, bad) || bad)) return false;
            }
            for (auto it = bs.begin(); it != bs.end(); ++it) {
                auto bi = cur_bmap.find(*it);
                if (bi == cur_bmap.end() || bi->second >= cur_slot_to_scan.size()) return false;
                scan_slot_used_by_filter[cur_slot_to_scan[bi->second]] = 1u;
            }
            for (auto it = rs.begin(); it != rs.end(); ++it) {
                if (*it >= cur_slot_to_scan.size()) return false;
                scan_slot_used_by_filter[cur_slot_to_scan[*it]] = 1u;
            }
            return true;
        };
        if (!scan_node.expressions.empty() && !mark_expr_list(scan_node.expressions)) return false;
        for (size_t f = filter_chain.size(); f > 0u; --f) {
            const ExecNode &flt = *filter_chain[f - 1u];
            if (!flt.expressions.empty() && !mark_expr_list(flt.expressions)) return false;
            if (!flt.projection_map.empty()) {
                std::vector<size_t> next_s; next_s.reserve(flt.projection_map.size());
                for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                    if (flt.projection_map[p] >= cur_slot_to_scan.size()) return false;
                    next_s.push_back(cur_slot_to_scan[flt.projection_map[p]]);
                }
                cur_slot_to_scan = std::move(next_s);
            }
            cur_bmap.clear();
            for (size_t i = 0u; i < flt.output_bindings.size() && i < cur_slot_to_scan.size(); ++i) {
                cur_bmap[ops_detail::PackBindingKey(flt.output_bindings[i])] = i;
            }
        }
    }
    for (size_t i = 0u; i < n_scan_out; ++i) {
        if (scan_slot_used_by_filter[i] && !register_filter_rel_col(scan_out_rel_cols[i])) return false;
    }

    // Prune RGs using TZDB ZoneMaps (works even for cold columns!).
    std::vector<TzdbGpuColSpec> scan_out_specs_zm(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        if (scan_slot_used_by_filter[i]) {
            scan_out_specs_zm[i] = filter_cols[rel_to_fslot[scan_out_rel_cols[i]]];
        } else {
            const ColumnIndex &ci = scan_node.column_ids[scan_out_rel_cols[i]];
            if (ci.IsRowIdColumn()) scan_out_specs_zm[i] = TzdbGpuColSpec(StorageIndex(0u), 0xFFFFFFFFu, LogicalType::BIGINT, TENZZA_DTYPE_I64, false, true);
            else if (!ci.IsVirtualColumn() && static_cast<uint32_t>(ci.GetPrimaryIndex()) < tz->num_cols()) {
                const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
                const LogicalType &lt = tz->duckdb_types()[cidx]; TenzzaDType dt = TENZZA_DTYPE_I64;
                (void)TryMapLogicalTypeToBridgeDType(lt, dt);
                scan_out_specs_zm[i] = TzdbGpuColSpec(StorageIndex(cidx), cidx, lt, dt, dt == TENZZA_DTYPE_VARCHAR, false);
            }
        }
    }
    std::vector<uint32_t> surviving_rgs; uint32_t pruned_rgs = 0u;
    ast_analysis::PruneTzdbRowGroupsForEarlyStop(*tz, scan_node, filter_chain.empty() ? nullptr : filter_chain.back(),
                                                 filter_cols, scan_out_specs_zm, rel_to_fslot, surviving_rgs, pruned_rgs);
    SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
    if (pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    if (surviving_rgs.empty()) {
        state.RecordVariant("scan.filtered", "filtered_scan"); state.RecordKernelLaunch(1ULL);
        out_table = ops_detail::MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
        return true;
    }

    vector<unique_ptr<Expression>> tf_exprs;
    if (scan_node.table_filters) {
        for (const auto &e : scan_node.table_filters->filters) {
            if (!e.second) continue;
            const size_t bslot = rel_to_fslot[e.first];
            unique_ptr<Expression> ref = make_uniq<BoundReferenceExpression>(filter_cols[bslot].logical_type, bslot);
            tf_exprs.push_back(e.second->ToExpression(*ref));
        }
    }

    // Helper: evaluate all filters (tf_exprs -> scan_node.expressions -> filter_chain) on a small
    // window table whose columns correspond to `filter_cols` and whose global row IDs are in `d_gids`.
    // Returns surviving global row count and updates `d_gids` in-place.
    auto eval_filters_on_window = [&](DeviceTable &win_fcols, DeviceBuffer &d_gids, uint64_t &win_n) -> bool {
        auto apply_step = [&](DeviceTable &tbl, const vector<unique_ptr<Expression>> &preds) -> bool {
            if (tbl.row_count == 0ULL || preds.empty()) return true;
            DeviceColumn pcol = EvaluateConjunctionOnGpu(state, tbl, preds, ExprLoweringSite::WHERE_FILTER);
            if (pcol.IsStoreRef()) EnsureFlatOnGpu(pcol, state.device_id);
            if (pcol.dtype != TENZZA_DTYPE_BOOL) pcol = CastColumnOnGpu(state, pcol, LogicalType::BOOLEAN);
            DeviceBuffer d_loc;
            const uint64_t surv = window_sort_setop_detail::SelectNonZeroRowIds(state, pcol, tbl.row_count, d_loc, "EarlyStopLimit:win_select");
            if (surv == 0ULL) { win_n = 0ULL; d_gids.Reset(); tbl.row_count = 0ULL; return true; }
            if (surv < tbl.row_count) {
                DeviceBuffer d_mapped;
                window_sort_setop_detail::MapLocalRowIdsThroughSelection(state, d_gids, tbl.row_count, d_loc, surv, d_mapped, "EarlyStopLimit:win_map_ids");
                d_gids = std::move(d_mapped);
                DeviceTable compacted; compacted.row_count = surv; compacted.device_id = state.device_id; compacted.bindings = tbl.bindings;
                compacted.columns.reserve(tbl.columns.size());
                for (size_t c = 0u; c < tbl.columns.size(); ++c) {
                    if (tbl.columns[c].row_count == tbl.row_count) compacted.columns.push_back(GatherColumn(tbl.columns[c], d_loc.As<int32_t>(), surv, false, state.device_id));
                    else { DeviceColumn ph; ph.logical_type = tbl.columns[c].logical_type; ph.dtype = tbl.columns[c].dtype; ph.device_id = state.device_id; compacted.columns.push_back(std::move(ph)); }
                }
                tbl = std::move(compacted);
                win_n = surv;
            }
            return true;
        };
        if (!tf_exprs.empty()) {
            apply_step(win_fcols, tf_exprs);
            if (win_n == 0ULL) return true;
        }
        if (!scan_node.expressions.empty() || !filter_chain.empty()) {
            DeviceTable stage; stage.row_count = win_n; stage.device_id = state.device_id; stage.bindings = scan_node.output_bindings;
            stage.columns.resize(n_scan_out);
            for (size_t i = 0u; i < n_scan_out; ++i) {
                if (scan_slot_used_by_filter[i]) {
                    DeviceColumn c = ShareColumn(win_fcols.columns[rel_to_fslot[scan_out_rel_cols[i]]]);
                    if (i < scan_node.output_types.size() && c.logical_type != scan_node.output_types[i]) c = CastColumnOnGpu(state, c, scan_node.output_types[i]);
                    stage.columns[i] = std::move(c);
                } else {
                    stage.columns[i].logical_type = (i < scan_node.output_types.size()) ? scan_node.output_types[i] : LogicalType::BIGINT;
                    stage.columns[i].dtype = TENZZA_DTYPE_I64; stage.columns[i].device_id = state.device_id;
                }
            }
            if (!scan_node.expressions.empty()) {
                apply_step(stage, scan_node.expressions);
                if (win_n == 0ULL) return true;
            }
            for (size_t f = filter_chain.size(); f > 0u; --f) {
                const ExecNode &flt = *filter_chain[f - 1u];
                apply_step(stage, flt.expressions);
                if (win_n == 0ULL) return true;
                if (!flt.projection_map.empty()) {
                    DeviceTable mapped; mapped.row_count = stage.row_count; mapped.device_id = state.device_id; mapped.bindings = flt.output_bindings;
                    mapped.columns.reserve(flt.projection_map.size());
                    for (size_t p = 0u; p < flt.projection_map.size(); ++p) mapped.columns.push_back(ShareColumn(stage.columns[flt.projection_map[p]]));
                    stage = std::move(mapped);
                } else {
                    stage.bindings = flt.output_bindings;
                }
            }
        }
        return true;
    };

    bool all_filter_cols_warm = !filter_cols.empty() && (state.device_id == 0 && store != nullptr && store->has_col != nullptr);
    for (size_t c = 0u; all_filter_cols_warm && c < filter_cols.size(); ++c) {
        if (filter_cols[c].is_row_id || !is_cidx_warm(filter_cols[c].cidx)) all_filter_cols_warm = false;
    }

    // =========================================================================
    // PATH B: Filtered LIMIT K with WARM filter columns (even if payload cols are COLD!)
    // =========================================================================
#ifdef TENZZA_PACKED_VARCHAR_130
    if (has_any_filter && all_filter_cols_warm && target_rows <= 65536ULL &&
        tz->total_rows() <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        ops_detail::StoreScanSource src;
        std::vector<ops_detail::StoreColSpec> scan_store_specs;
        if (ops_detail::TryResolveStoreScanSource(state, scan_node, src) &&
            ops_detail::ResolveScanOutputSpecs(src, scan_node, scan_store_specs)) {
            std::vector<ops_detail::StoreColSpec> flt_store_specs; flt_store_specs.reserve(filter_cols.size());
            for (size_t c = 0u; c < filter_cols.size(); ++c) {
                ops_detail::StoreColSpec sp;
                sp.cidx = filter_cols[c].cidx; sp.logical_type = filter_cols[c].logical_type;
                sp.dtype = filter_cols[c].dtype; sp.is_varchar = filter_cols[c].is_varchar; sp.is_row_id = filter_cols[c].is_row_id;
                flt_store_specs.push_back(sp);
            }
            std::unordered_map<uint32_t, DeviceColumn> rrefs;
            if (ops_detail::EnsureStoreBaseColumnRefs(state, src, flt_store_specs, rrefs)) {
                // Coalesce surviving RGs into contiguous spans.
                std::vector<std::pair<uint64_t, uint64_t>> spans;
                for (size_t i = 0u; i < surviving_rgs.size(); ++i) {
                    const uint64_t rs = tz->row_start(surviving_rgs[i]);
                    const uint64_t rc = static_cast<uint64_t>(tz->row_count(surviving_rgs[i]));
                    if (rc == 0ULL) continue;
                    if (!spans.empty() && spans.back().first + spans.back().second == rs) spans.back().second += rc;
                    else spans.push_back(std::make_pair(rs, rc));
                }
                bool any_flt_varchar = false;
                for (size_t c = 0u; c < flt_store_specs.size(); ++c) {
                    if (flt_store_specs[c].is_varchar) { any_flt_varchar = true; break; }
                }
                static const uint64_t kWinSchedule[4] = {4096ULL, 32768ULL, 262144ULL, 2097152ULL};
                const size_t max_wsteps = any_flt_varchar ? 3u : 4u;
                std::vector<uint64_t> accum_rids;
                accum_rids.reserve(static_cast<size_t>(std::min<uint64_t>(target_rows, 4096ULL)));
                size_t sp_idx = 0u; uint64_t sp_off = 0ULL;
                bool win_ok = true;
                for (size_t wstep = 0u; wstep < max_wsteps && sp_idx < spans.size() && accum_rids.size() < static_cast<size_t>(target_rows); ++wstep) {
                    CheckQueryCancelled(state.exec_ctx.client);
                    uint64_t want_w = kWinSchedule[wstep];
                    std::vector<std::pair<uint64_t, uint64_t>> sub_spans;
                    uint64_t w_rows = 0ULL;
                    while (sp_idx < spans.size() && w_rows < want_w) {
                        const uint64_t avail = spans[sp_idx].second - sp_off;
                        const uint64_t take_s = std::min<uint64_t>(avail, want_w - w_rows);
                        sub_spans.push_back(std::make_pair(spans[sp_idx].first + sp_off, take_s));
                        w_rows += take_s; sp_off += take_s;
                        if (sp_off >= spans[sp_idx].second) { ++sp_idx; sp_off = 0ULL; }
                    }
                    if (w_rows == 0ULL) break;
                    DeviceBuffer d_gids;
                    if (sub_spans.size() == 1u) {
                        d_gids = MakeArangeI32OnGpu(static_cast<int64_t>(sub_spans[0].first), sub_spans[0].second, state.device_id);
                        state.RecordKernelLaunch(1ULL);
                    } else if (GetPrimitivesApi().fill_spans_u32) {
                        std::vector<uint32_t> hs(sub_spans.size()), ho(sub_spans.size()), hl(sub_spans.size());
                        uint64_t run = 0ULL;
                        for (size_t s = 0u; s < sub_spans.size(); ++s) {
                            hs[s] = static_cast<uint32_t>(sub_spans[s].first);
                            ho[s] = static_cast<uint32_t>(run);
                            hl[s] = static_cast<uint32_t>(sub_spans[s].second);
                            run += sub_spans[s].second;
                        }
                        d_gids.Allocate(run * sizeof(uint32_t), state.device_id);
                        CheckPrimStatus(GetPrimitivesApi().fill_spans_u32(&hs[0], &ho[0], &hl[0], static_cast<uint32_t>(sub_spans.size()), run, d_gids.As<uint32_t>(), state.device_id),
                                        "EarlyStopLimit:fill_spans");
                        state.RecordKernelLaunch(1ULL);
                    } else { win_ok = false; break; }

                    std::vector<DeviceColumn> wcols;
                    if (!ops_detail::MaterializeSelectedStoreColsOnGpu(state, src, flt_store_specs, d_gids.As<int32_t>(), w_rows, rrefs, wcols, &d_gids)) {
                        win_ok = false; break;
                    }
                    DeviceTable win_tbl; win_tbl.row_count = w_rows; win_tbl.device_id = state.device_id; win_tbl.columns = std::move(wcols);
                    uint64_t surv_w = w_rows;
                    try {
                        eval_filters_on_window(win_tbl, d_gids, surv_w);
                    } catch (const OutOfRangeException &) { win_ok = false; break; }
                      catch (const ConversionException &) { win_ok = false; break; }
                      catch (const InvalidInputException &) { win_ok = false; break; }
                    if (surv_w > 0ULL) {
                        const uint64_t need = target_rows - static_cast<uint64_t>(accum_rids.size());
                        const uint64_t take = std::min<uint64_t>(surv_w, need);
                        std::vector<uint32_t> h_ids(static_cast<size_t>(take), 0u);
                        CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_ids[0], d_gids.Data(), take * sizeof(uint32_t), state.device_id),
                                        "EarlyStopLimit:win_rids_d2h");
                        for (size_t i = 0u; i < h_ids.size(); ++i) accum_rids.push_back(static_cast<uint64_t>(h_ids[i]));
                    }
                }
                if (win_ok && (accum_rids.size() >= static_cast<size_t>(target_rows) || sp_idx >= spans.size())) {
                    return materialize_winning_rids(accum_rids, false);
                }
                // Rare filter after testing prefix windows: switch to S1 compressed GPU full-table filter
                // (evaluates ONLY filter columns on GPU, then late-mat <= K payload rows!).
                if (win_ok && filter_chain.size() <= 1u) {
                    bool has_sel = false; DeviceBuffer d_surv; uint64_t surv = src.total_rows;
                    if (ops_detail::TryEvalStoreScanFiltersToSelection(
                            state, src, scan_node, filter_chain.empty() ? nullptr : filter_chain[0],
                            scan_store_specs, rrefs, has_sel, d_surv, surv, nullptr, false, false, false, nullptr)) {
                        if (has_sel && surv == 0ULL) {
                            state.RecordVariant("scan.filtered", "filtered_scan");
                            out_table = ops_detail::MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
                            return true;
                        }
                        if (has_sel && !d_surv.Empty()) {
                            const uint64_t take = std::min<uint64_t>(surv, target_rows);
                            std::vector<uint32_t> h_ids(static_cast<size_t>(take), 0u);
                            CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_ids[0], d_surv.Data(), take * sizeof(uint32_t), state.device_id),
                                            "EarlyStopLimit:rare_s1_rids_d2h");
                            std::vector<uint64_t> rids64(h_ids.begin(), h_ids.end());
                            if (materialize_winning_rids(rids64, false)) return true;
                        } else if (!has_sel) {
                            const bool can_skip_off = (off == 0ULL || proj_chain.empty() || proj_all_non_throwing);
                            const uint64_t take = can_skip_off
                                                      ? std::min<uint64_t>(lim, src.total_rows - off)
                                                      : std::min<uint64_t>(target_rows, src.total_rows);
                            std::vector<uint64_t> exact_rids(static_cast<size_t>(take));
                            for (uint64_t i = 0ULL; i < take; ++i) exact_rids[static_cast<size_t>(i)] = can_skip_off ? (off + i) : i;
                            if (materialize_winning_rids(exact_rids, can_skip_off)) return true;
                        }
                    }
                }
                return false;
            }
        }
    }
#endif

    // =========================================================================
    // PATH C: Cold filter columns -> decode ONLY filter cols per RG, capped at 8 RGs!
    // =========================================================================
    if (tz->total_rows() > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    static const size_t kMaxColdEarlyStopRgs = 8u;
    std::vector<uint64_t> accum_rids;
    accum_rids.reserve(static_cast<size_t>(std::min<uint64_t>(target_rows, 4096ULL)));
    size_t rg_cursor = 0u, batch_rgs = 1u, rgs_decoded = 0u;
    while (rg_cursor < surviving_rgs.size() && accum_rids.size() < static_cast<size_t>(target_rows)) {
        CheckQueryCancelled(state.exec_ctx.client);
        if (has_any_filter && rgs_decoded >= kMaxColdEarlyStopRgs) {
            // Rare filter over cold columns: bail cleanly to parallel GPU upload + S1 filter!
            return false;
        }
        const size_t max_step = has_any_filter ? std::min<size_t>(batch_rgs, kMaxColdEarlyStopRgs - rgs_decoded) : batch_rgs;
        const size_t batch_end = std::min<size_t>(rg_cursor + std::max<size_t>(1u, max_step), surviving_rgs.size());
        std::vector<uint32_t> cur_rgs(surviving_rgs.begin() + rg_cursor, surviving_rgs.begin() + batch_end);
        rg_cursor = batch_end;
        rgs_decoded += cur_rgs.size();

        uint64_t batch_rows = 0ULL;
        std::vector<RowGroupInfo> rg_infos; rg_infos.reserve(cur_rgs.size());
        for (size_t i = 0u; i < cur_rgs.size(); ++i) {
            const uint32_t rc = tz->row_count(cur_rgs[i]);
            if (rc == 0u) continue;
            RowGroupInfo info; info.rg_idx = cur_rgs[i]; info.row_start = tz->row_start(cur_rgs[i]); info.row_count = rc;
            rg_infos.push_back(info);
            batch_rows += static_cast<uint64_t>(rc);
        }
        if (batch_rows == 0ULL) continue;
        if (batch_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

        DeviceBuffer d_gids; uint64_t gid_cnt = 0ULL;
        if (!pruner_helpers::BuildRowIdsFromRowGroupsOnGpu(state, rg_infos, d_gids, gid_cnt) || gid_cnt != batch_rows) return false;

        DeviceTable batch_flt; batch_flt.row_count = batch_rows; batch_flt.device_id = state.device_id;
        batch_flt.columns.reserve(filter_cols.size());
        for (size_t c = 0u; c < filter_cols.size(); ++c) {
            DeviceColumn col;
            if (!LoadTzdbColumnRgsToGpu(*tz, filter_cols[c], cur_rgs, batch_rows, state.device_id, col)) return false;
            batch_flt.columns.push_back(std::move(col));
        }
        AddStorageRgLoaded(static_cast<int64_t>(cur_rgs.size()));
        state.RecordKernelLaunch(1ULL);

        uint64_t surv_b = batch_rows;
        eval_filters_on_window(batch_flt, d_gids, surv_b);
        if (surv_b == 0ULL) {
            if (batch_rgs < 4u) batch_rgs *= 2u;
            continue;
        }
        const uint64_t need = target_rows - static_cast<uint64_t>(accum_rids.size());
        const uint64_t take = std::min<uint64_t>(surv_b, need);
        std::vector<uint32_t> h_ids(static_cast<size_t>(take), 0u);
        CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_ids[0], d_gids.Data(), take * sizeof(uint32_t), state.device_id),
                        "EarlyStopLimit:cold_rids_d2h");
        for (size_t i = 0u; i < h_ids.size(); ++i) accum_rids.push_back(static_cast<uint64_t>(h_ids[i]));
        if (batch_rgs < 4u) batch_rgs *= 2u;
    }

    if (materialize_winning_rids(accum_rids, false)) return true;
    return false;
}

// F12 Public Entrypoints: Filter + Inline E3 Expr Sort Key + Top-N / Order-By
bool TryExecuteFusedExprSortTopN(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table,
                                 DeviceTable *fallback_child_table_out, bool *has_fallback_child_out) {
    if (has_fallback_child_out != nullptr) *has_fallback_child_out = false;
    if ((node.kind != ExecNodeKind::TOP_N && node.kind != ExecNodeKind::ORDER_BY) || node.orders.empty() ||
        node.orders.size() > TENZZA_SORT_MAX_KEYS || node.children.size() != 1u || !node.children[0] ||
        !GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered()) return false;

    const ExecNode &child = *node.children[0]; const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const bool sort_variant_ok = state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu" || state.forced_variant == "sort.v2_multi_key_gpu";

    if (child.kind == ExecNodeKind::FILTER && is_topn && sort_variant_ok) {
        std::vector<const Expression *> order_ptrs; order_ptrs.reserve(node.orders.size());
        for (size_t k = 0u; k < node.orders.size(); ++k) {
            if (!node.orders[k].expression || ExprContainsErrorFunction(*node.orders[k].expression)) return false;
            const Expression &oe = *node.orders[k].expression;
            if (!ast_analysis::IsBareColOrBoundRef(oe) && !CanProbeLowerOrderExpr(oe)) return false;
            order_ptrs.push_back(&oe);
        }
        DeviceTable lazy_filtered;
        if (!TryExecuteLazyFilterForTopN(state, child, lazy_filtered)) return false;
        if (ExecuteFusedExprSortCore(state, node, lazy_filtered, order_ptrs, nullptr, out_table, true)) return true;
        if (fallback_child_table_out && has_fallback_child_out) { *fallback_child_table_out = std::move(lazy_filtered); *has_fallback_child_out = true; }
        return false;
    }

    if (child.kind != ExecNodeKind::PROJECTION || child.children.size() != 1u || !child.children[0]) return false;
    std::vector<unique_ptr<Expression>> inlined_storage; std::vector<const Expression *> inlined_ptrs;
    inlined_storage.reserve(node.orders.size()); inlined_ptrs.reserve(node.orders.size());
    std::vector<uint8_t> proj_slot_is_order_key(child.expressions.size(), 0u); bool any_non_bare = false;
    for (size_t k = 0u; k < node.orders.size(); ++k) {
        if (!node.orders[k].expression) return false;
        const Expression &orig = *node.orders[k].expression; size_t ps = 0u;
        if (ast_analysis::ResolveExprColSlotAst(orig, child.output_bindings, proj_slot_is_order_key.size(), ps)) proj_slot_is_order_key[ps] = 1u;
        unique_ptr<Expression> cp = orig.Copy();
        if (!ast_analysis::InlineSingleProjLayer(cp, child) || ExprContainsErrorFunction(*cp)) return false;
        if (!ast_analysis::IsBareColOrBoundRef(*cp)) { if (!CanProbeLowerOrderExpr(*cp)) return false; any_non_bare = true; }
        inlined_ptrs.push_back(cp.get()); inlined_storage.push_back(std::move(cp));
    }

    bool any_computed_payload = false;
    for (size_t p = 0u; p < child.expressions.size(); ++p) {
        if (!child.expressions[p]) return false;
        CheckNonBinaryCollationOrThrow(*child.expressions[p]);
        if (proj_slot_is_order_key[p] != 0u) continue;
        if (!ast_analysis::IsNonThrowingExpr(*child.expressions[p], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) return false;
        if (!ast_analysis::IsBareColOrBoundRef(*child.expressions[p])) any_computed_payload = true;
    }
    const ExecNode &under_proj = *child.children[0];
    const bool allow_all_plain_topn = is_topn && sort_variant_ok && (any_computed_payload || under_proj.kind == ExecNodeKind::FILTER);
    if (!any_non_bare && !allow_all_plain_topn) return false;

    DeviceTable base_table;
    if (!(is_topn && TryExecuteLazyFilterForTopN(state, under_proj, base_table))) base_table = ExecuteExecNode(state, under_proj);
    if (!IsHostBackedTable(base_table) && ExecuteFusedExprSortCore(state, node, base_table, inlined_ptrs, &child, out_table, allow_all_plain_topn)) return true;
    if (fallback_child_table_out && has_fallback_child_out) {
        *fallback_child_table_out = ExecuteProjectionNodeWithInput(state, child, std::move(base_table)); *has_fallback_child_out = true;
    }
    return false;
}

bool TryExecuteFusedExprSortOnTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input, DeviceTable &out_table) {
    if ((node.kind != ExecNodeKind::TOP_N && node.kind != ExecNodeKind::ORDER_BY) || node.orders.empty() || node.orders.size() > TENZZA_SORT_MAX_KEYS) return false;
    std::vector<const Expression *> order_ptrs; order_ptrs.reserve(node.orders.size());
    for (size_t k = 0u; k < node.orders.size(); ++k) { if (!node.orders[k].expression) return false; order_ptrs.push_back(node.orders[k].expression.get()); }
    return ExecuteFusedExprSortCore(state, node, input, order_ptrs, nullptr, out_table);
}

} // namespace tenzza
} // namespace duckdb
