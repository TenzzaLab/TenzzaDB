// SPDX-License-Identifier: Apache-2.0
// Hash-partitioned memory-bounded execution for grouped `COUNT(DISTINCT ...)` (and general
// custom DISTINCT aggregates) under tight live VRAM headroom (`AqeReason::LiveVramHeadroom`)
// and Tier1Base zero-eviction execution (Slice S-4D).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO per-thread mutable statics; ZERO SC-07 tokens.
#pragma once

#include "abi/primitives_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "plan/memory_bounded_policy.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

inline bool AggNodeHasDistinctExpr(const ExecNode &node) {
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (node.expressions[a] &&
            node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE &&
            node.expressions[a]->Cast<BoundAggregateExpression>().IsDistinct()) {
            return true;
        }
    }
    return false;
}

inline bool ExprTouchesVarcharLocal(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        if (!found && ExprTouchesVarcharLocal(ch)) found = true;
    });
    return found;
}

inline void CollectNeededProjOutputsLocal(const vector<ColumnBinding> &bindings,
                                          const Expression &expr, std::vector<uint8_t> &needed) {
    size_t slot = 0u;
    if (agg_sink_detail::ResolveExprColSlot(expr, bindings, needed.size(), slot)) {
        needed[slot] = 1u;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        CollectNeededProjOutputsLocal(bindings, ch, needed);
    });
}

inline void CollectAggExprUsedCols(const ExecNode &agg_node, const DeviceTable &tbl,
                                   bool include_aggs, std::vector<uint8_t> &used_cols) {
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        fused_stage_op::CollectExprColRefs(tbl, *agg_node.groups[k], used_cols);
    }
    if (include_aggs) {
        for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
            if (agg_node.expressions[a]) {
                fused_stage_op::CollectExprColRefs(tbl, *agg_node.expressions[a], used_cols);
            }
        }
    }
}

inline DeviceTable ExecuteKeyOnlyProjectionOnGpu(ExecRuntimeState &state, const ExecNode &proj_node,
                                                 const DeviceTable &input,
                                                 const std::vector<uint8_t> &needed_exprs) {
    DeviceTable out;
    out.row_count = input.row_count;
    out.device_id = state.device_id;
    out.bindings = proj_node.output_bindings;
    out.columns.reserve(proj_node.expressions.size());
    for (size_t i = 0u; i < proj_node.expressions.size(); ++i) {
        const bool need = (i >= needed_exprs.size() || needed_exprs[i] != 0u);
        const LogicalType &ot = (i < proj_node.output_types.size())
                                    ? proj_node.output_types[i]
                                    : proj_node.expressions[i]->return_type;
        if (need && proj_node.expressions[i]) {
            DeviceColumn col = EvaluateExprOnGpu(state, input, *proj_node.expressions[i],
                                                 ExprLoweringSite::PROJECTION);
            if (col.logical_type != ot) col = CastColumnOnGpu(state, col, ot);
            out.columns.push_back(std::move(col));
        } else {
            TenzzaDType dt = TENZZA_DTYPE_I64;
            TryMapLogicalTypeToBridgeDType(ot, dt);
            out.columns.push_back(AllocateDeviceColumn(ot, dt, 0ULL, 0ULL, false, state.device_id));
        }
    }
    return out;
}

inline uint64_t EstimateGroupedDistinctScratchBytes(const ExecNode &agg_node, uint64_t active_rows,
                                                    bool is_tier1_base) {
    bool any_varchar = false;
    for (size_t k = 0u; !any_varchar && k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] && ExprTouchesVarcharLocal(*agg_node.groups[k])) any_varchar = true;
    }
    for (size_t a = 0u; !any_varchar && a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] && ExprTouchesVarcharLocal(*agg_node.expressions[a])) any_varchar = true;
    }
    return active_rows * (any_varchar ? 192ULL : (is_tier1_base ? 48ULL : 20ULL));
}

// Rounds partition count up to a power-of-2 in [4, max_pow2] so nested partition slices are closed.
inline uint32_t SnapPartitionCountPow2(uint32_t want, uint32_t max_pow2) {
    uint32_t p = 4u;
    while (p < want && p < max_pow2) p <<= 1u;
    return std::min<uint32_t>(p, max_pow2);
}

inline bool CollectValidatedGroupKeyExprs(const ExecNode &agg_node,
                                          std::vector<const Expression *> &gexprs_out) {
    gexprs_out.clear();
    gexprs_out.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k] || agg_node.groups[k]->IsVolatile() ||
            agg_node.groups[k]->HasSubquery() || ExprContainsErrorFunction(*agg_node.groups[k])) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*agg_node.groups[k]);
        gexprs_out.push_back(agg_node.groups[k].get());
    }
    return true;
}

inline bool GatherDistinctPartitionSliceOnGpu(ExecRuntimeState &state, const DeviceTable &base_in,
                                              const DeviceColumn &part_u8, uint32_t p,
                                              uint64_t active_n, const int32_t *d_active_ptr,
                                              const DeviceBuffer &d_active_owned,
                                              const std::vector<uint8_t> &used_cols,
                                              DeviceTable &part_in_out, uint64_t &part_n_out) {
    DeviceColumn pmask = EvalPartEqU8OnGpu(state, part_u8, p);
    DeviceBuffer d_local_rids(active_n * sizeof(uint32_t), state.device_id);
    part_n_out = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(pmask.data.As<uint8_t>(), nullptr, active_n,
                                                      d_local_rids.As<uint32_t>(), &part_n_out,
                                                      state.device_id),
                    "GatherDistinctPartitionSlice:part_select");
    pmask = DeviceColumn();
    state.RecordKernelLaunch(1ULL);
    if (part_n_out == 0ULL) return true;

    DeviceColumn mapped_ids_col;
    const int32_t *gather_ptr = d_local_rids.As<int32_t>();
    if (d_active_ptr) {
        DeviceColumn act_col;
        act_col.logical_type = LogicalType::INTEGER;
        act_col.dtype = TENZZA_DTYPE_I32;
        act_col.row_count = active_n;
        act_col.device_id = state.device_id;
        act_col.data = !d_active_owned.Empty() ? d_active_owned.Share()
                                               : base_in.filter_surviving_row_ids.Share();
        mapped_ids_col = GatherColumn(act_col, d_local_rids.As<int32_t>(), part_n_out, false, state.device_id);
        gather_ptr = mapped_ids_col.data.As<int32_t>();
    }

    part_in_out = DeviceTable();
    part_in_out.row_count = part_n_out;
    part_in_out.device_id = state.device_id;
    part_in_out.bindings = base_in.bindings;
    part_in_out.columns.reserve(base_in.columns.size());
    for (size_t c = 0u; c < base_in.columns.size(); ++c) {
        part_in_out.columns.push_back(
            (used_cols[c] != 0u)
                ? GatherColumn(base_in.columns[c], gather_ptr, part_n_out, false, state.device_id)
                : AllocateDeviceColumn(base_in.columns[c].logical_type, base_in.columns[c].dtype,
                                       0ULL, 0ULL, false, state.device_id));
    }
    return true;
}

inline bool ResolveActiveFilterRowsForPartition(ExecRuntimeState &state, const DeviceTable &tbl,
                                                const char *tag, DeviceBuffer &d_active_owned,
                                                const int32_t *&d_active_ptr_out, uint64_t &active_n_out,
                                                bool &empty_out) {
    d_active_ptr_out = nullptr; active_n_out = tbl.row_count; empty_out = false;
    if (!tbl.has_filter_bitmask) return true;
    const uint32_t *u32_ptr = nullptr;
    if (!fused_stage_op::ResolveActiveFilterRowIdsOnGpu(state, tbl, d_active_owned, u32_ptr, active_n_out, tag)) {
        return false;
    }
    if (active_n_out == 0ULL) { empty_out = true; return true; }
    d_active_ptr_out = reinterpret_cast<const int32_t *>(u32_ptr);
    return true;
}

inline bool ComputeChunkedPartitionIdsFilteredOnGpu(
    ExecRuntimeState &state, const DeviceTable &base_in, const std::vector<const ExecNode *> &below_projs,
    const std::vector<std::vector<uint8_t>> &needed_below, const std::vector<uint8_t> &key_used,
    const std::vector<const Expression *> &gexprs, uint32_t num_parts, uint64_t active_n,
    const int32_t *d_active_ptr, const char *copy_tag, DeviceColumn &part_u8_out) {
    if (below_projs.empty() && !d_active_ptr) {
        return ComputeChunkedPartitionIdsU8OnGpu(state, base_in, gexprs, num_parts, part_u8_out);
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    part_u8_out = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, active_n, 0ULL, false, state.device_id);
    const uint64_t chunk_cap = 2097152ULL;
    for (uint64_t pos = 0ULL; pos < active_n; pos += chunk_cap) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t want = std::min<uint64_t>(chunk_cap, active_n - pos);
        DeviceTable slice;
        if (d_active_ptr) {
            slice = fused_stage_op::GatherCompactTableSubset(base_in, key_used, d_active_ptr + pos, want, false, state.device_id);
        } else {
            DeviceTable kv; kv.row_count = base_in.row_count; kv.device_id = state.device_id; kv.bindings = base_in.bindings;
            kv.columns.reserve(base_in.columns.size());
            for (size_t c = 0u; c < base_in.columns.size(); ++c) {
                kv.columns.push_back(key_used[c] ? ShareColumn(base_in.columns[c])
                                                 : AllocateDeviceColumn(base_in.columns[c].logical_type,
                                                                        base_in.columns[c].dtype, 0ULL, 0ULL, false, state.device_id));
            }
            slice = SliceTable(kv, pos, want, state.device_id);
        }
        for (size_t bp = below_projs.size(); bp > 0u; --bp) {
            slice = ExecuteKeyOnlyProjectionOnGpu(state, *below_projs[bp - 1u], slice, needed_below[bp - 1u]);
        }
        DeviceColumn pid_c;
        if (!ComputeChunkedPartitionIdsU8OnGpu(state, slice, gexprs, num_parts, pid_c)) return false;
        CheckPrimStatus(DeviceMemcpyD2D(papi, part_u8_out.data.As<uint8_t>() + pos, pid_c.data.Data(), want, state.device_id), copy_tag);
    }
    return true;
}

// Hash-partitioned grouped DISTINCT aggregate over an already-evaluated `input`:
// partitions by `hash(group_keys) % P` (`P in {4, 8}`) in bounded 2M-row hash chunks.
template <typename ExecAggSliceFn>
inline bool TryExecutePartitionedDistinctAggOnInput(
    ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &input,
    const GroupedAggExecOptions *override_opts, ExecAggSliceFn exec_slice_fn,
    DeviceTable &out_table, int partition_depth = 0) {
    if (partition_depth > 0 || !state.forced_variant.empty() || agg_node.groups.empty() ||
        agg_node.groups.size() > 32u || agg_node.has_grouping_sets || !AggNodeHasDistinctExpr(agg_node)) {
        return false;
    }
    const uint64_t eff_rows =
        (input.has_filter_bitmask && input.has_filter_surviving_count &&
         input.filter_surviving_count <= input.row_count)
            ? input.filter_surviving_count
            : input.row_count;
    if (eff_rows < 4096ULL ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan);
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_scratch = EstimateGroupedDistinctScratchBytes(agg_node, eff_rows, is_tier1);
    if (headroom == plan::MemoryBoundedPolicy::kHeadroomUnknown || est_scratch <= headroom) return false;

    std::vector<const Expression *> gexprs;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!CollectValidatedGroupKeyExprs(agg_node, gexprs) || !papi.library_loaded || !papi.select_nonzero) {
        return false;
    }

    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, headroom / 3ULL);
    const uint32_t num_parts =
        SnapPartitionCountPow2(static_cast<uint32_t>((est_scratch + safe_slice - 1ULL) / safe_slice), 8u);
    if (state.profiler != nullptr) {
        AqeTriggerRecord rec;
        rec.stage_id = agg_node.phys_plan.pipeline_stage_id;
        rec.trigger_kind = "LiveVramHeadroom";
        rec.from_strategy = "HashGroupedGlobal";
        rec.to_strategy = "PartitionedDistinct";
        rec.estimated_rows = eff_rows;
        rec.actual_rows = eff_rows;
        rec.reason = "AqeReason::LiveVramHeadroom (parts=" + std::to_string(num_parts) + ")";
        state.profiler->RecordAqeTrigger(rec);
    }

    DeviceBuffer d_active_owned;
    const int32_t *d_active_ptr = nullptr;
    uint64_t active_n = input.row_count;
    bool active_empty = false;
    if (!ResolveActiveFilterRowsForPartition(state, input, "TryExecutePartitionedDistinctAgg:active_select",
                                             d_active_owned, d_active_ptr, active_n, active_empty)) {
        return false;
    }
    if (active_empty) {
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
        return true;
    }

    std::vector<uint8_t> used_cols(input.columns.size(), 0u), key_used(input.columns.size(), 0u);
    CollectAggExprUsedCols(agg_node, input, true, used_cols);
    CollectAggExprUsedCols(agg_node, input, false, key_used);
    std::vector<const ExecNode *> no_projs;
    std::vector<std::vector<uint8_t>> no_needed;
    DeviceColumn part_u8;
    if (!ComputeChunkedPartitionIdsFilteredOnGpu(state, input, no_projs, no_needed, key_used, gexprs,
                                                 num_parts, active_n, d_active_ptr,
                                                 "TryExecutePartitionedDistinctAgg:copy_pid", part_u8)) {
        return false;
    }

    std::vector<DeviceTable> part_outs;
    part_outs.reserve(num_parts);
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceTable part_in;
        uint64_t part_n = 0ULL;
        GatherDistinctPartitionSliceOnGpu(state, input, part_u8, p, active_n, d_active_ptr,
                                          d_active_owned, used_cols, part_in, part_n);
        if (part_n == 0ULL) continue;
        if (part_n == active_n) return false; // Single-bucket skew guard.
        DeviceTable p_res = exec_slice_fn(part_in);
        if (p_res.row_count > 0ULL) part_outs.push_back(std::move(p_res));
    }

    if (part_outs.empty()) {
        RecordEmptyGroupedAggVariant(state, override_opts);
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, part_outs, agg_node.output_types,
                                                 agg_node.output_bindings);
    part_outs.clear();
    if (override_opts && override_opts->has_limit) {
        merged = ApplyDeferredDictTopKOnGpu(state, std::move(merged), agg_node, *override_opts,
                                            agg_node.groups.size(), agg_node.expressions.size());
    }
    out_table = std::move(merged);
    return true;
}

// Hash-partitioned `TOP_N -> [0..4 PROJECTION] -> AGGREGATE(GROUP BY ..., COUNT(DISTINCT ...))`:
// keeps ONLY top `(limit_k + offset_m)` groups per partition slice `p = 0..P-1` before final merge.
inline bool TryExecutePartitionedTopNOverDistinctAgg(ExecRuntimeState &state, const ExecNode &topn_node,
                                                     DeviceTable &out_table, int partition_depth = 0) {
    if (partition_depth > 0 || !state.forced_variant.empty() ||
        topn_node.kind != ExecNodeKind::TOP_N || !topn_node.has_limit || topn_node.limit_val < 0LL ||
        (topn_node.has_offset && topn_node.offset_val < 0LL) || topn_node.orders.empty() ||
        topn_node.children.size() != 1u || !topn_node.children[0]) {
        return false;
    }
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);

    std::vector<const ExecNode *> above_projs;
    const ExecNode *cur = nullptr;
    agg_sink_detail::PeelProjectionsBelow(topn_node, 4u, above_projs, cur);
    if (!cur || cur->kind != ExecNodeKind::AGGREGATE || cur->groups.empty() ||
        cur->groups.size() > 32u || cur->has_grouping_sets || !AggNodeHasDistinctExpr(*cur) ||
        cur->children.size() != 1u || !cur->children[0]) {
        return false;
    }
    const ExecNode &agg_node = *cur;
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan);

    std::vector<const ExecNode *> below_projs;
    const ExecNode *base_child = agg_node.children[0].get();
    bool below_projs_safe = true, has_below_varchar_xform = false;
    while (base_child && base_child->kind == ExecNodeKind::PROJECTION && below_projs.size() < 4u &&
           base_child->children.size() == 1u && base_child->children[0]) {
        for (size_t i = 0u; i < base_child->expressions.size(); ++i) {
            if (!base_child->expressions[i] || base_child->expressions[i]->IsVolatile() ||
                base_child->expressions[i]->HasSubquery() ||
                ExprContainsErrorFunction(*base_child->expressions[i])) {
                below_projs_safe = false;
                break;
            }
            if (ExprHasComputedVarcharTransform(*base_child->expressions[i], false, is_tier1)) {
                has_below_varchar_xform = true;
            }
        }
        if (!below_projs_safe) break;
        below_projs.push_back(base_child);
        base_child = base_child->children[0].get();
    }
    if (!below_projs_safe || !base_child) {
        below_projs.clear();
        base_child = agg_node.children[0].get();
        has_below_varchar_xform = false;
    }
    if (!has_below_varchar_xform &&
        !plan::MemoryBoundedPolicy::ShouldConsiderPartitionedTopNOverAgg(headroom, !is_tier1)) {
        return false;
    }
    const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t off = (topn_node.has_offset && topn_node.offset_val > 0LL)
                             ? static_cast<uint64_t>(topn_node.offset_val)
                             : 0ULL;
    if (lim == 0ULL) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    if (lim > (1ULL << 20) || off > (1ULL << 20)) return false;

    std::vector<const Expression *> gexprs;
    if (!CollectValidatedGroupKeyExprs(agg_node, gexprs)) return false;

    DeviceTable base_in = ExecuteExecNode(state, *base_child);
    EnsureHostTableUploadedToGpu(state, base_in);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t eff_rows = agg_sink_detail::ComputeEffectiveRowCount(state, base_in);
    const uint64_t post_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_scratch = EstimateGroupedDistinctScratchBytes(agg_node, eff_rows, is_tier1);
    const bool need_part_for_below =
        has_below_varchar_xform && eff_rows > 4000000ULL &&
        (is_tier1 || (post_hr != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
                      (post_hr < plan::MemoryBoundedPolicy::kTightHeadroom6GiB ||
                       eff_rows * 192ULL > post_hr)));

    auto run_projs = [&](const std::vector<const ExecNode *> &ps, DeviceTable st) -> DeviceTable {
        for (size_t i = ps.size(); i > 0u; --i) {
            st = ExecuteProjectionNodeWithInput(state, *ps[i - 1u], std::move(st));
        }
        return st;
    };

    if (eff_rows < 4096ULL || (!need_part_for_below && est_scratch <= post_hr) ||
        base_in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        DeviceTable stage = run_projs(below_projs, std::move(base_in));
        stage = agg_sink_detail::ExecuteAggregateNodeOnTableAtDepth(state, agg_node, std::move(stage),
                                                                    partition_depth + 1);
        stage = run_projs(above_projs, std::move(stage));
        out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(stage));
        return true;
    }
    if (!papi.library_loaded || !papi.select_nonzero) return false;

    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, post_hr / 3ULL);
    uint32_t raw_parts = std::max<uint32_t>(
        static_cast<uint32_t>((est_scratch + safe_slice - 1ULL) / safe_slice),
        plan::MemoryBoundedPolicy::ComputeTopNOverAggPartitions(post_hr, !is_tier1));
    if (need_part_for_below) {
        const uint64_t target_rows =
            (post_hr < plan::MemoryBoundedPolicy::kTightHeadroom6GiB) ? 2500000ULL : 4000000ULL;
        raw_parts = std::max<uint32_t>(
            raw_parts, static_cast<uint32_t>((eff_rows + target_rows - 1ULL) / target_rows));
    }
    const uint32_t num_parts = SnapPartitionCountPow2(raw_parts, 16u);
    if (state.profiler != nullptr) {
        AqeTriggerRecord rec;
        rec.stage_id = agg_node.phys_plan.pipeline_stage_id;
        rec.trigger_kind = "LiveVramHeadroom";
        rec.from_strategy = "TopNOverAgg";
        rec.to_strategy = "PartitionedTopNDistinct";
        rec.estimated_rows = eff_rows;
        rec.actual_rows = eff_rows;
        rec.reason = "AqeReason::LiveVramHeadroom (parts=" + std::to_string(num_parts) + ")";
        state.profiler->RecordAqeTrigger(rec);
    }

    DeviceBuffer d_active_owned;
    const int32_t *d_active_ptr = nullptr;
    uint64_t active_n = base_in.row_count;
    bool active_empty = false;
    if (!ResolveActiveFilterRowsForPartition(state, base_in, "TryExecutePartitionedTopNOverDistinctAgg:active_select",
                                             d_active_owned, d_active_ptr, active_n, active_empty)) {
        return false;
    }
    if (active_empty) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }

    std::vector<uint8_t> used_cols(base_in.columns.size(), 0u), key_used(base_in.columns.size(), 0u);
    if (below_projs.empty()) {
        CollectAggExprUsedCols(agg_node, base_in, true, used_cols);
        CollectAggExprUsedCols(agg_node, base_in, false, key_used);
    } else if (below_projs.size() == 1u) {
        for (size_t i = 0u; i < below_projs[0]->expressions.size(); ++i) {
            if (below_projs[0]->expressions[i]) fused_stage_op::CollectExprColRefs(base_in, *below_projs[0]->expressions[i], used_cols);
        }
    } else {
        std::fill(used_cols.begin(), used_cols.end(), 1u);
    }

    std::vector<std::vector<uint8_t>> needed_below(below_projs.size());
    if (!below_projs.empty()) {
        for (size_t bp = 0u; bp < below_projs.size(); ++bp) needed_below[bp].assign(below_projs[bp]->expressions.size(), 0u);
        for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
            CollectNeededProjOutputsLocal(below_projs[0]->output_bindings, *agg_node.groups[k], needed_below[0]);
        }
        for (size_t bp = 0u; bp + 1u < below_projs.size(); ++bp) {
            for (size_t i = 0u; i < below_projs[bp]->expressions.size(); ++i) {
                if (needed_below[bp][i] && below_projs[bp]->expressions[i]) {
                    CollectNeededProjOutputsLocal(below_projs[bp + 1u]->output_bindings,
                                                  *below_projs[bp]->expressions[i], needed_below[bp + 1u]);
                }
            }
        }
        const ExecNode &bot_p = *below_projs.back();
        for (size_t i = 0u; i < bot_p.expressions.size(); ++i) {
            if (needed_below.back()[i] && bot_p.expressions[i]) fused_stage_op::CollectExprColRefs(base_in, *bot_p.expressions[i], key_used);
        }
    }
    DeviceColumn part_u8;
    if (!ComputeChunkedPartitionIdsFilteredOnGpu(state, base_in, below_projs, needed_below, key_used, gexprs,
                                                 num_parts, active_n, d_active_ptr,
                                                 "TryExecutePartitionedTopNOverDistinctAgg:copy_pid", part_u8)) {
        return false;
    }

    ExecNode part_topn;
    part_topn.kind = ExecNodeKind::TOP_N;
    part_topn.has_limit = true;
    part_topn.limit_val = static_cast<int64_t>(lim + off);
    part_topn.output_types = topn_node.output_types;
    part_topn.output_bindings = topn_node.output_bindings;
    part_topn.orders.reserve(topn_node.orders.size());
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        ExecOrderSpec os;
        os.type = topn_node.orders[i].type;
        os.null_order = topn_node.orders[i].null_order;
        os.expression = topn_node.orders[i].expression ? topn_node.orders[i].expression->Copy() : nullptr;
        part_topn.orders.push_back(std::move(os));
    }

    std::vector<DeviceTable> part_topks;
    part_topks.reserve(num_parts);
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceTable part_in;
        uint64_t part_n = 0ULL;
        GatherDistinctPartitionSliceOnGpu(state, base_in, part_u8, p, active_n, d_active_ptr,
                                          d_active_owned, used_cols, part_in, part_n);
        if (part_n == 0ULL) continue;
        DeviceTable stage = run_projs(below_projs, std::move(part_in));
        stage = agg_sink_detail::ExecuteAggregateNodeOnTableAtDepth(state, agg_node, std::move(stage),
                                                                    partition_depth + 1);
        if (stage.row_count == 0ULL) continue;
        stage = run_projs(above_projs, std::move(stage));
        DeviceTable ptop = ExecuteSortOrTopNNodeOnTable(state, part_topn, std::move(stage));
        if (ptop.row_count > 0ULL) part_topks.push_back(std::move(ptop));
    }

    if (part_topks.empty()) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, part_topks, topn_node.output_types,
                                                 topn_node.output_bindings);
    part_topks.clear();
    out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(merged));
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
