// SPDX-License-Identifier: Apache-2.0
// General early-stop streaming execution for unordered `SELECT DISTINCT ... LIMIT K [OFFSET M]`.
// Streams small row windows from the child GPU table, deduplicating incrementally and stopping as
// soon as `K + M` distinct rows are found (zero full-table decompression, works in Tier2Spec & Tier1Base).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tier-flag tokens.
#pragma once

#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_pruner_helpers.hpp"

#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

inline void CollectReferencedColsForDistinctStream(const Expression &expr, const DeviceTable &child_tbl,
                                                   std::vector<uint8_t> &used_cols) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        idx_t ci = 0;
        if (child_tbl.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci) && ci < used_cols.size()) used_cols[ci] = 1u;
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t ci = expr.Cast<BoundReferenceExpression>().index;
        if (ci < used_cols.size()) used_cols[ci] = 1u;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { CollectReferencedColsForDistinctStream(ch, child_tbl, used_cols); });
}

inline bool ExprContainsBoundRefLocal(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { if (!found && ExprContainsBoundRefLocal(ch)) found = true; });
    return found;
}

inline DeviceColumn AddScalarI32OffsetOnGpu(ExecRuntimeState &state, const DeviceBuffer &d_u32,
                                            uint64_t count, int32_t offset) {
    DeviceColumn in_col; in_col.logical_type = LogicalType::INTEGER; in_col.dtype = TENZZA_DTYPE_I32;
    in_col.row_count = count; in_col.device_id = state.device_id; in_col.has_nulls = false;
    in_col.data.Allocate(count * sizeof(int32_t), state.device_id);
    CheckPrimStatus(DeviceMemcpyD2D(GetPrimitivesApi(), in_col.data.Data(), d_u32.Data(), count * sizeof(int32_t), state.device_id),
                    "AddScalarI32OffsetOnGpu:copy_u32");
    TenzzaExprProgramDesc prog; std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u; prog.output_reg = 2u; prog.output_dtype = TENZZA_DTYPE_I32; prog.num_inputs = 1u; prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN; prog.instructions[0].dst_reg = 0u; prog.instructions[0].result_type = TENZZA_DTYPE_I32;
    prog.instructions[1].opcode = TENZZA_EOP_CONSTANT; prog.instructions[1].dst_reg = 1u; prog.instructions[1].result_type = TENZZA_DTYPE_I32; prog.instructions[1].imm_i64 = static_cast<int64_t>(offset);
    prog.instructions[2].opcode = TENZZA_EOP_ADD; prog.instructions[2].dst_reg = 2u; prog.instructions[2].src0_reg = 0u; prog.instructions[2].src1_reg = 1u; prog.instructions[2].result_type = TENZZA_DTYPE_I32;
    std::vector<const DeviceColumn *> ins(1u, &in_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::INTEGER);
}

inline DeviceTable DedupByKeyExprsOnGpu(ExecRuntimeState &state, const DeviceTable &src_tbl,
                                        const vector<unique_ptr<Expression>> &key_exprs,
                                        const vector<ColumnBinding> &out_bindings, bool allow_empty_out) {
    DeviceTable ktbl; ktbl.row_count = src_tbl.row_count; ktbl.device_id = state.device_id;
    std::vector<TenzzaAggKeySpec> key_specs;
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        ktbl.columns.push_back(EvaluateExprOnGpu(state, src_tbl, *key_exprs[k], ExprLoweringSite::GROUP_BY_KEY));
    }
    if (ktbl.columns.size() > TENZZA_AGG_MAX_KEYS) {
        DeviceColumn rank = AssignCompositeGroupIdsHash(state, ktbl.columns);
        ktbl.columns.clear(); ktbl.columns.push_back(std::move(rank));
        TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); key_specs.push_back(ks);
    } else {
        key_specs.reserve(ktbl.columns.size());
        for (size_t k = 0u; k < ktbl.columns.size(); ++k) {
            TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); ks.col_idx = static_cast<uint32_t>(k); key_specs.push_back(ks);
        }
    }
    std::vector<TenzzaAggSpec> agg_specs(1u); std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
    agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> agg_types(1u, LogicalType::BIGINT);
    std::vector<TenzzaDType> agg_dtypes(1u, TENZZA_DTYPE_I64);
    std::vector<uint64_t> agg_vcaps(1u, 0ULL);
    DeviceBuffer rep_ids; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rdesc; std::memset(&rdesc, 0, sizeof(rdesc));
    RunGroupedAggWithRetry(state, ktbl, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps,
                           TENZZA_AGG_VARIANT_AUTO, false, nullptr, rep_ids, ok, oa, rdesc);
    if (rdesc.out_num_groups == 0ULL && allow_empty_out) return DeviceTable();
    DeviceTable out = GatherTable(src_tbl, rep_ids.As<int32_t>(), rdesc.out_num_groups, false, state.device_id);
    out.bindings = out_bindings;
    return out;
}

inline DeviceTable DedupKeyColsOnlyOnGpu(ExecRuntimeState &state, DeviceTable &key_tbl,
                                         const vector<LogicalType> &out_types,
                                         const vector<ColumnBinding> &out_bindings) {
    const size_t nkeys = key_tbl.columns.size();
    std::vector<TenzzaAggKeySpec> key_specs;
    DeviceTable work; work.row_count = key_tbl.row_count; work.device_id = state.device_id;
    if (nkeys > TENZZA_AGG_MAX_KEYS) {
        work.columns.push_back(AssignCompositeGroupIdsHash(state, key_tbl.columns));
        TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); key_specs.push_back(ks);
    } else {
        key_specs.reserve(nkeys); work.columns.reserve(nkeys);
        for (size_t k = 0u; k < nkeys; ++k) {
            TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); ks.col_idx = static_cast<uint32_t>(k);
            key_specs.push_back(ks); work.columns.push_back(ShareColumn(key_tbl.columns[k]));
        }
    }
    std::vector<TenzzaAggSpec> agg_specs(1u); std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
    agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> agg_types(1u, LogicalType::BIGINT);
    std::vector<TenzzaDType> agg_dtypes(1u, TENZZA_DTYPE_I64);
    std::vector<uint64_t> agg_vcaps(1u, 0ULL);
    DeviceBuffer rep_ids; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rdesc; std::memset(&rdesc, 0, sizeof(rdesc));
    RunGroupedAggWithRetry(state, work, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps,
                           TENZZA_AGG_VARIANT_AUTO, false, nullptr, rep_ids, ok, oa, rdesc);
    if (rdesc.out_num_groups == 0ULL) return MakeEmptyTableFromSchema(out_types, out_bindings, state.device_id);
    DeviceTable out = GatherTable(key_tbl, rep_ids.As<int32_t>(), rdesc.out_num_groups, false, state.device_id);
    for (size_t c = 0u; c < out.columns.size() && c < out_types.size(); ++c) {
        if (out.columns[c].logical_type != out_types[c]) out.columns[c] = CastColumnOnGpu(state, out.columns[c], out_types[c]);
    }
    out.bindings = out_bindings;
    return out;
}

// Streaming early-stop execution for:
//   LIMIT K [OFFSET M] -> [0..4 non-throwing PROJECTION] -> (DISTINCT | 0-agg AGGREGATE)
// Works cleanly in both Tier2Spec and Tier1Base without materializing full-table VARCHAR columns.
inline bool TryExecuteEarlyStopDistinctLimit(ExecRuntimeState &state, const ExecNode &limit_node,
                                             DeviceTable &out_table) {
    if (!state.forced_variant.empty() || limit_node.kind != ExecNodeKind::LIMIT || !limit_node.has_limit ||
        limit_node.limit_val <= 0LL || (limit_node.has_offset && limit_node.offset_val < 0LL) ||
        limit_node.children.size() != 1u || !limit_node.children[0]) return false;
    const uint64_t lim = static_cast<uint64_t>(limit_node.limit_val);
    const uint64_t off = (limit_node.has_offset && limit_node.offset_val > 0LL) ? static_cast<uint64_t>(limit_node.offset_val) : 0ULL;
    if (lim > 65536ULL || off > 65536ULL || lim + off > 65536ULL) return false;
    const uint64_t target_rows = lim + off;

    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = limit_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && proj_chain.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) return false;
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (!pruner_helpers::IsNonThrowingPayloadExpr(*cur->expressions[i])) return false;
        }
        proj_chain.push_back(cur); cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->children.size() != 1u || !cur->children[0]) return false;

    const bool is_distinct_node = (cur->kind == ExecNodeKind::DISTINCT && cur->orders.empty());
    const bool is_zero_agg_node = (cur->kind == ExecNodeKind::AGGREGATE && cur->expressions.empty() && !cur->groups.empty() &&
                                   !cur->has_grouping_sets && !cur->has_extended_aggs);
    if (!is_distinct_node && !is_zero_agg_node) return false;

    const vector<unique_ptr<Expression>> &key_exprs = is_zero_agg_node ? cur->groups : cur->expressions;
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        if (!key_exprs[k]) return false;
        CheckNonBinaryCollationOrThrow(*key_exprs[k]);
        if (!pruner_helpers::IsNonThrowingPayloadExpr(*key_exprs[k])) return false;
    }
    for (size_t c = 0u; c < cur->output_types.size(); ++c) CheckNonBinaryCollationInTypeOrThrow(cur->output_types[c]);

    struct ScopedPlanResetLocal {
        ExecRuntimeState &st; const PhysicalNodePlan *saved;
        ScopedPlanResetLocal(ExecRuntimeState &s, const PhysicalNodePlan *p) : st(s), saved(s.active_node_plan) { st.active_node_plan = p; }
        ~ScopedPlanResetLocal() noexcept { st.active_node_plan = saved; }
    };
    ScopedPlanResetLocal reset_limit_plan(state, nullptr);
    DeviceTable child_tbl = ExecuteExecNode(state, *cur->children[0]);
    if (IsHostBackedTable(child_tbl)) EnsureHostTableUploadedToGpu(state, child_tbl);
    if (child_tbl.row_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
        return true;
    }
    if (child_tbl.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    std::vector<uint8_t> used_cols(child_tbl.columns.size(), is_zero_agg_node ? 0u : 1u);
    if (is_zero_agg_node) {
        bool has_pos_ref = false;
        for (size_t k = 0u; k < key_exprs.size(); ++k) {
            CollectReferencedColsForDistinctStream(*key_exprs[k], child_tbl, used_cols);
            if (ExprContainsBoundRefLocal(*key_exprs[k])) has_pos_ref = true;
        }
        if (has_pos_ref) used_cols.assign(child_tbl.columns.size(), 1u);
    }

    const bool use_cached_ids = child_tbl.has_filter_bitmask && child_tbl.has_filter_surviving_count &&
        !child_tbl.filter_surviving_row_ids.Empty() && child_tbl.filter_surviving_count <= child_tbl.row_count &&
        child_tbl.filter_surviving_count * sizeof(uint32_t) <= child_tbl.filter_surviving_row_ids.SizeBytes();
    const uint64_t total_scan_len = use_cached_ids ? child_tbl.filter_surviving_count : child_tbl.row_count;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (child_tbl.has_filter_bitmask && !use_cached_ids && (!papi.library_loaded || papi.select_nonzero == nullptr)) return false;

    uint64_t batch_rows = std::min<uint64_t>(65536ULL, std::max<uint64_t>(4096ULL, ((target_rows * 16ULL + 63ULL) & ~63ULL)));
    const uint64_t max_batch_rows = 2097152ULL;
    DeviceTable accum; bool have_accum = false;

    for (uint64_t cursor = 0ULL; cursor < total_scan_len;) {
        const uint64_t win_n = std::min<uint64_t>(batch_rows, total_scan_len - cursor);
        DeviceBuffer d_ids_buf; DeviceColumn added_ids_col; const int32_t *gather_ids = nullptr; uint64_t gather_n = 0ULL;
        if (use_cached_ids) {
            gather_ids = child_tbl.filter_surviving_row_ids.As<int32_t>() + cursor; gather_n = win_n;
        } else if (child_tbl.has_filter_bitmask) {
            d_ids_buf.Allocate(win_n * sizeof(uint32_t), state.device_id); uint64_t surv = 0ULL;
            CheckPrimStatus(papi.select_nonzero(nullptr, child_tbl.filter_bitmask.As<uint64_t>() + (cursor >> 6u), win_n,
                                                d_ids_buf.As<uint32_t>(), &surv, state.device_id),
                            "TryExecuteEarlyStopDistinctLimit:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            if (surv == 0ULL) {
                cursor += win_n;
                if (batch_rows < max_batch_rows) batch_rows = std::min<uint64_t>(batch_rows * 2ULL, max_batch_rows);
                continue;
            }
            if (cursor > 0ULL) { added_ids_col = AddScalarI32OffsetOnGpu(state, d_ids_buf, surv, static_cast<int32_t>(cursor)); gather_ids = added_ids_col.data.As<int32_t>(); }
            else gather_ids = d_ids_buf.As<int32_t>();
            gather_n = surv;
        } else {
            d_ids_buf = MakeArangeI32OnGpu(static_cast<int64_t>(cursor), win_n, state.device_id);
            gather_ids = d_ids_buf.As<int32_t>(); gather_n = win_n;
        }
        cursor += win_n;

        DeviceTable batch_in; batch_in.row_count = gather_n; batch_in.device_id = state.device_id;
        for (size_t c = 0u; c < child_tbl.columns.size(); ++c) {
            if (used_cols[c] == 0u) continue;
            batch_in.columns.push_back(GatherColumn(child_tbl.columns[c], gather_ids, gather_n, false, state.device_id));
            if (c < child_tbl.bindings.size()) batch_in.bindings.push_back(child_tbl.bindings[c]);
        }

        DeviceTable batch_dedup;
        if (is_zero_agg_node) {
            DeviceTable ktbl; ktbl.row_count = batch_in.row_count; ktbl.device_id = state.device_id; ktbl.columns.reserve(key_exprs.size());
            for (size_t k = 0u; k < key_exprs.size(); ++k) ktbl.columns.push_back(EvaluateExprOnGpu(state, batch_in, *key_exprs[k], ExprLoweringSite::GROUP_BY_KEY));
            batch_dedup = DedupKeyColsOnlyOnGpu(state, ktbl, cur->output_types, cur->output_bindings);
        } else if (key_exprs.empty()) {
            std::vector<idx_t> all_cols(batch_in.columns.size());
            for (idx_t c = 0u; c < batch_in.columns.size(); ++c) all_cols[c] = c;
            batch_dedup = DeduplicateTableOnGpu(state, batch_in, all_cols);
            batch_dedup.bindings = cur->output_bindings;
        } else {
            batch_dedup = DedupByKeyExprsOnGpu(state, batch_in, key_exprs, cur->output_bindings, true);
        }

        if (batch_dedup.row_count > 0ULL) {
            if (!have_accum) { accum = std::move(batch_dedup); have_accum = true; }
            else {
                std::vector<DeviceTable> pair_t; pair_t.push_back(std::move(accum)); pair_t.push_back(std::move(batch_dedup));
                DeviceTable cat = ConcatDeviceTablesOnGpu(state, pair_t, cur->output_types, cur->output_bindings);
                pair_t.clear();
                if (is_zero_agg_node) accum = DedupKeyColsOnlyOnGpu(state, cat, cur->output_types, cur->output_bindings);
                else if (key_exprs.empty()) {
                    std::vector<idx_t> all_cols(cat.columns.size());
                    for (idx_t c = 0u; c < cat.columns.size(); ++c) all_cols[c] = c;
                    accum = DeduplicateTableOnGpu(state, cat, all_cols); accum.bindings = cur->output_bindings;
                } else {
                    cat.bindings = child_tbl.bindings;
                    accum = DedupByKeyExprsOnGpu(state, cat, key_exprs, cur->output_bindings, false);
                }
            }
            if (accum.row_count >= target_rows) break;
        }
        if (batch_rows < max_batch_rows) batch_rows = std::min<uint64_t>(batch_rows * 2ULL, max_batch_rows);
    }

    if (!have_accum || accum.row_count <= off) {
        out_table = MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable stage = SliceTable(accum, off, lim, state.device_id);
    stage.bindings = cur->output_bindings;
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        ScopedPlanResetLocal pguard(state, proj_chain[p - 1u]->phys_plan.cost_selected ? &proj_chain[p - 1u]->phys_plan : nullptr);
        stage = ApplyProjectionOnTable(state, *proj_chain[p - 1u], stage);
    }
    stage.bindings = limit_node.output_bindings;
    if (state.EffectiveExecutionTier() != ExecutionTier::Tier1Base) {
        state.RecordVariant("agg.a8_unordered_limit", "grouped_agg_unordered_limit");
    }
    out_table = std::move(stage);
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
