// SPDX-License-Identifier: Apache-2.0
// Hash-partitioned memory-bounded execution for grouped `COUNT(DISTINCT ...)` (and general
// custom DISTINCT aggregates) under tight VRAM headroom / DS=1 zero-eviction execution.
// Strict -std=c++11.
#pragma once

#include "executor/ops_internal.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "abi/primitives_loader.hpp"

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

inline int &PartitionedDistinctAggDepthRef() {
    static thread_local int depth = 0;
    return depth;
}

struct ScopedPartitionedDistinctAggDepth {
    ScopedPartitionedDistinctAggDepth() { ++PartitionedDistinctAggDepthRef(); }
    ~ScopedPartitionedDistinctAggDepth() { --PartitionedDistinctAggDepthRef(); }
};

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

inline void CollectAggInputColsLocal(const DeviceTable &input, const Expression &expr,
                                     std::vector<uint8_t> &used) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        idx_t ci = 0;
        if (input.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci) &&
            ci < used.size()) {
            used[ci] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t ci = expr.Cast<BoundReferenceExpression>().index;
        if (ci < used.size()) used[ci] = 1u;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        CollectAggInputColsLocal(input, ch, used);
    });
}

inline void CollectNeededProjOutputsLocal(const vector<ColumnBinding> &bindings,
                                          const Expression &expr,
                                          std::vector<uint8_t> &needed) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const ColumnBinding b = expr.Cast<BoundColumnRefExpression>().binding;
        for (size_t i = 0u; i < bindings.size() && i < needed.size(); ++i) {
            if (bindings[i] == b) {
                needed[i] = 1u;
                return;
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t ci = expr.Cast<BoundReferenceExpression>().index;
        if (ci < needed.size()) needed[ci] = 1u;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        CollectNeededProjOutputsLocal(bindings, ch, needed);
    });
}

inline DeviceTable ExecuteKeyOnlyProjectionOnGpu(ExecRuntimeState &state,
                                                 const ExecNode &proj_node,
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
            if (col.logical_type != ot) {
                col = CastColumnOnGpu(state, col, ot);
            }
            out.columns.push_back(std::move(col));
        } else {
            TenzzaDType dt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(ot, dt)) dt = TENZZA_DTYPE_I64;
            out.columns.push_back(
                AllocateDeviceColumn(ot, dt, 0ULL, 0ULL, false, state.device_id));
        }
    }
    return out;
}

inline uint64_t EstimateGroupedDistinctScratchBytes(const ExecNode &agg_node, uint64_t active_rows,
                                                    bool disable_specializations) {
    bool any_varchar = false;
    for (size_t k = 0u; !any_varchar && k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] && ExprTouchesVarcharLocal(*agg_node.groups[k])) any_varchar = true;
    }
    for (size_t a = 0u; !any_varchar && a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] && ExprTouchesVarcharLocal(*agg_node.expressions[a])) {
            any_varchar = true;
        }
    }
    const uint64_t bytes_per_row = any_varchar ? 192ULL : (disable_specializations ? 48ULL : 20ULL);
    return active_rows * bytes_per_row;
}

// Hash-partitioned grouped DISTINCT aggregate over an already-evaluated `input`:
// partitions by `hash(group_keys) % P` (`P = 4..8`) in bounded 2M-row hash chunks,
// runs `exec_slice_fn(part_in)` on each disjoint partition slice, and concatenates groups.
template <typename ExecAggSliceFn>
inline bool TryExecutePartitionedDistinctAggOnInput(
    ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &input,
    const GroupedAggExecOptions *override_opts, ExecAggSliceFn exec_slice_fn,
    DeviceTable &out_table) {
    if (PartitionedDistinctAggDepthRef() > 0 || !state.forced_variant.empty() ||
        agg_node.groups.empty() || agg_node.groups.size() > 32u || agg_node.has_grouping_sets ||
        !AggNodeHasDistinctExpr(agg_node)) {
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
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_scratch =
        EstimateGroupedDistinctScratchBytes(agg_node, eff_rows, state.disable_specializations);
    if (headroom == std::numeric_limits<uint64_t>::max() || est_scratch <= headroom) {
        return false;
    }

    std::vector<const Expression *> gexprs;
    gexprs.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k] || agg_node.groups[k]->IsVolatile() ||
            agg_node.groups[k]->HasSubquery() || ExprContainsErrorFunction(*agg_node.groups[k])) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*agg_node.groups[k]);
        gexprs.push_back(agg_node.groups[k].get());
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.select_nonzero == nullptr) return false;

    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, headroom / 3ULL);
    uint32_t num_parts =
        static_cast<uint32_t>((est_scratch + safe_slice - 1ULL) / safe_slice);
    if (num_parts < 4u) num_parts = 4u;
    if (num_parts > 8u) num_parts = 8u;

    // If `input` has a lazy filter bitmask, materialize ONLY the compact active row-id vector
    // rather than compacting wide VARCHAR columns up front.
    DeviceBuffer d_active_owned;
    const int32_t *d_active_ptr = nullptr;
    uint64_t active_n = input.row_count;
    DeviceTable hash_src;
    if (input.has_filter_bitmask) {
        if (input.has_filter_surviving_count && input.filter_surviving_count == 0ULL) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                                 state.device_id);
            return true;
        }
        if (input.has_filter_surviving_count && !input.filter_surviving_row_ids.Empty() &&
            input.filter_surviving_count <= input.row_count &&
            input.filter_surviving_count * sizeof(uint32_t) <=
                input.filter_surviving_row_ids.SizeBytes()) {
            d_active_ptr = input.filter_surviving_row_ids.As<int32_t>();
            active_n = input.filter_surviving_count;
        } else {
            d_active_owned.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
            CheckPrimStatus(papi.select_nonzero(nullptr, input.filter_bitmask.As<uint64_t>(),
                                                input.row_count, d_active_owned.As<uint32_t>(),
                                                &active_n, state.device_id),
                            "TryExecutePartitionedDistinctAgg:active_select");
            state.RecordKernelLaunch(1ULL);
            d_active_ptr = d_active_owned.As<int32_t>();
        }
        if (active_n == 0ULL) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                                 state.device_id);
            return true;
        }
    }

    // Collect ONLY columns referenced by `agg_node.groups` and `agg_node.expressions`.
    std::vector<uint8_t> used_cols(input.columns.size(), 0u);
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        CollectAggInputColsLocal(input, *agg_node.groups[k], used_cols);
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a]) {
            CollectAggInputColsLocal(input, *agg_node.expressions[a], used_cols);
        }
    }

    DeviceColumn part_u8;
    if (!input.has_filter_bitmask) {
        if (!ComputeChunkedPartitionIdsU8OnGpu(state, input, gexprs, num_parts, part_u8)) {
            return false;
        }
    } else {
        // Compute partition IDs over `active_n` surviving rows in bounded 2M-row chunks.
        std::vector<uint8_t> key_used(input.columns.size(), 0u);
        for (size_t k = 0u; k < gexprs.size(); ++k) {
            CollectAggInputColsLocal(input, *gexprs[k], key_used);
        }
        part_u8 = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, active_n, 0ULL,
                                       false, state.device_id);
        part_u8.has_nulls = false;
        const uint64_t ccap = 2097152ULL;
        for (uint64_t pos = 0ULL; pos < active_n; pos += ccap) {
            const uint64_t want = std::min<uint64_t>(ccap, active_n - pos);
            DeviceTable slice;
            slice.row_count = want;
            slice.device_id = state.device_id;
            slice.bindings = input.bindings;
            slice.columns.reserve(input.columns.size());
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (key_used[c] != 0u) {
                    DeviceColumn gc = GatherColumn(input.columns[c], d_active_ptr + pos, want,
                                                   false, state.device_id);
                    if (gc.IsIndexedStoreRef()) EnsureFlatOnGpu(gc, state.device_id);
                    slice.columns.push_back(std::move(gc));
                } else {
                    slice.columns.push_back(AllocateDeviceColumn(
                        input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, false,
                        state.device_id));
                }
            }
            DeviceColumn pid_c;
            if (!ComputeChunkedPartitionIdsU8OnGpu(state, slice, gexprs, num_parts, pid_c)) {
                return false;
            }
            CheckPrimStatus(
                DeviceMemcpyD2D(papi, part_u8.data.As<uint8_t>() + pos, pid_c.data.Data(), want,
                                state.device_id),
                "TryExecutePartitionedDistinctAgg:copy_active_pid");
        }
    }

    const bool has_topn_opt =
        (override_opts != nullptr && override_opts->has_limit && override_opts->limit_k > 0ULL);
    ScopedPartitionedDistinctAggDepth depth_guard;
    std::vector<DeviceTable> part_results;
    part_results.reserve(num_parts);

    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceColumn pmask = EvalPartEqU8OnGpu(state, part_u8, p);
        DeviceBuffer d_local_rids(active_n * sizeof(uint32_t), state.device_id);
        uint64_t part_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(pmask.data.As<uint8_t>(), nullptr, active_n,
                                            d_local_rids.As<uint32_t>(), &part_n, state.device_id),
                        "TryExecutePartitionedDistinctAgg:part_select");
        pmask = DeviceColumn();
        state.RecordKernelLaunch(1ULL);
        if (part_n == 0ULL) continue;

        DeviceColumn mapped_ids_col;
        const int32_t *gather_ptr = d_local_rids.As<int32_t>();
        if (d_active_ptr != nullptr) {
            DeviceColumn act_col;
            act_col.logical_type = LogicalType::INTEGER;
            act_col.dtype = TENZZA_DTYPE_I32;
            act_col.row_count = active_n;
            act_col.has_nulls = false;
            act_col.device_id = state.device_id;
            act_col.data = !d_active_owned.Empty() ? d_active_owned.Share()
                                                   : input.filter_surviving_row_ids.Share();
            mapped_ids_col =
                GatherColumn(act_col, d_local_rids.As<int32_t>(), part_n, false, state.device_id);
            gather_ptr = mapped_ids_col.data.As<int32_t>();
        }

        DeviceTable part_in;
        part_in.row_count = part_n;
        part_in.device_id = state.device_id;
        part_in.bindings = input.bindings;
        part_in.columns.reserve(input.columns.size());
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            if (used_cols[c] != 0u) {
                part_in.columns.push_back(
                    GatherColumn(input.columns[c], gather_ptr, part_n, false, state.device_id));
            } else {
                part_in.columns.push_back(AllocateDeviceColumn(
                    input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, false,
                    state.device_id));
            }
        }
        d_local_rids.Reset();
        mapped_ids_col = DeviceColumn();

        DeviceTable part_out = exec_slice_fn(part_in);
        part_in = DeviceTable();
        if (part_out.row_count == 0ULL) continue;
        if (has_topn_opt &&
            part_out.row_count > override_opts->limit_k + override_opts->offset_m) {
            GroupedAggExecOptions p_opt = *override_opts;
            p_opt.limit_k = override_opts->limit_k + override_opts->offset_m;
            p_opt.offset_m = 0ULL;
            part_out = ApplyDeferredDictTopKOnGpu(state, std::move(part_out), agg_node, p_opt,
                                                  agg_node.groups.size(),
                                                  agg_node.expressions.size());
        }
        part_results.push_back(std::move(part_out));
    }

    if (part_results.empty()) {
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                             state.device_id);
        return true;
    }
    DeviceTable merged =
        (part_results.size() == 1u)
            ? std::move(part_results[0])
            : ConcatDeviceTablesOnGpu(state, part_results, agg_node.output_types,
                                      agg_node.output_bindings);
    part_results.clear();
    if (has_topn_opt && merged.row_count > 0ULL) {
        merged = ApplyDeferredDictTopKOnGpu(state, std::move(merged), agg_node, *override_opts,
                                            agg_node.groups.size(), agg_node.expressions.size());
    }
    out_table = std::move(merged);
    return true;
}

// Hash-partitioned `TOP_N -> [0..4 PROJECTION] -> AGGREGATE(GROUP BY ..., COUNT(DISTINCT ...))`:
// keeps ONLY top `(limit_k + offset_m)` groups per partition slice `p = 0..P-1` before final merge,
// avoiding multi-GiB concatenation of millions of wide VARCHAR groups under tight headroom / DS=1.
inline bool TryExecutePartitionedTopNOverDistinctAgg(ExecRuntimeState &state,
                                                     const ExecNode &topn_node,
                                                     DeviceTable &out_table) {
    if (PartitionedDistinctAggDepthRef() > 0 || !state.forced_variant.empty() ||
        topn_node.kind != ExecNodeKind::TOP_N || !topn_node.has_limit ||
        topn_node.limit_val < 0LL ||
        (topn_node.has_offset && topn_node.offset_val < 0LL) ||
        topn_node.orders.empty() || topn_node.children.size() != 1u || !topn_node.children[0]) {
        return false;
    }
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);

    std::vector<const ExecNode *> above_projs;
    const ExecNode *cur = topn_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && above_projs.size() < 4u &&
           cur->children.size() == 1u && cur->children[0]) {
        above_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::AGGREGATE || cur->groups.empty() ||
        cur->groups.size() > 32u || cur->has_grouping_sets || !AggNodeHasDistinctExpr(*cur) ||
        cur->children.size() != 1u || !cur->children[0]) {
        return false;
    }
    const ExecNode &agg_node = *cur;

    // Peel 0..4 safe PROJECTION layers below AGGREGATE so computed VARCHAR projections
    // (e.g. TRIM(Title) above a selective SEMI JOIN) run per bounded partition slice.
    std::vector<const ExecNode *> below_projs;
    const ExecNode *base_child = agg_node.children[0].get();
    bool below_projs_safe = true;
    bool has_below_varchar_xform = false;
    while (base_child != nullptr && base_child->kind == ExecNodeKind::PROJECTION &&
           below_projs.size() < 4u && base_child->children.size() == 1u &&
           base_child->children[0]) {
        bool proj_ok = true;
        for (size_t i = 0u; i < base_child->expressions.size(); ++i) {
            if (!base_child->expressions[i] || base_child->expressions[i]->IsVolatile() ||
                base_child->expressions[i]->HasSubquery() ||
                ExprContainsErrorFunction(*base_child->expressions[i])) {
                proj_ok = false;
                break;
            }
            if (ExprHasComputedVarcharTransform(*base_child->expressions[i], false,
                                                state.disable_specializations)) {
                has_below_varchar_xform = true;
            }
        }
        if (!proj_ok) {
            below_projs_safe = false;
            break;
        }
        below_projs.push_back(base_child);
        base_child = base_child->children[0].get();
    }
    if (!below_projs_safe || base_child == nullptr) {
        below_projs.clear();
        base_child = agg_node.children[0].get();
        has_below_varchar_xform = false;
    }
    if (!state.disable_specializations && !has_below_varchar_xform && headroom >= (7ULL << 30)) {
        return false;
    }
    const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t off = (topn_node.has_offset && topn_node.offset_val > 0LL)
                             ? static_cast<uint64_t>(topn_node.offset_val)
                             : 0ULL;
    if (lim == 0ULL) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
        return true;
    }
    if (lim > (1ULL << 20) || off > (1ULL << 20)) return false;

    std::vector<const Expression *> gexprs;
    gexprs.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k] || agg_node.groups[k]->IsVolatile() ||
            agg_node.groups[k]->HasSubquery() || ExprContainsErrorFunction(*agg_node.groups[k])) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*agg_node.groups[k]);
        gexprs.push_back(agg_node.groups[k].get());
    }

    DeviceTable base_in = ExecuteExecNode(state, *base_child);
    EnsureHostTableUploadedToGpu(state, base_in);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    uint64_t eff_rows = base_in.row_count;
    if (base_in.has_filter_bitmask) {
        if (base_in.has_filter_surviving_count && base_in.filter_surviving_count <= base_in.row_count) {
            eff_rows = base_in.filter_surviving_count;
        } else if (TryCountBitmaskSetBitsOnGpu(state, base_in.filter_bitmask, base_in.row_count,
                                               eff_rows)) {
            base_in.has_filter_surviving_count = true;
            base_in.filter_surviving_count = eff_rows;
        }
    }
    const uint64_t post_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_scratch =
        EstimateGroupedDistinctScratchBytes(agg_node, eff_rows, state.disable_specializations);
    const bool need_part_for_below =
        has_below_varchar_xform && eff_rows > 4000000ULL &&
        (state.disable_specializations ||
         (post_hr != std::numeric_limits<uint64_t>::max() &&
          (post_hr < (6144ULL << 20) || eff_rows * 192ULL > post_hr)));
    if (eff_rows < 4096ULL || (!need_part_for_below && est_scratch <= post_hr) ||
        base_in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        // Reuse already-evaluated `base_in` cleanly without re-scanning.
        DeviceTable stage = std::move(base_in);
        for (size_t bp = below_projs.size(); bp > 0u; --bp) {
            stage = ExecuteProjectionNodeWithInput(state, *below_projs[bp - 1u], std::move(stage));
        }
        stage = ExecuteAggregateNodeOnTable(state, agg_node, std::move(stage));
        for (size_t ap = above_projs.size(); ap > 0u; --ap) {
            stage = ExecuteProjectionNodeWithInput(state, *above_projs[ap - 1u], std::move(stage));
        }
        out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(stage));
        return true;
    }

    if (!papi.library_loaded || papi.select_nonzero == nullptr) return false;

    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, post_hr / 3ULL);
    uint32_t num_parts =
        static_cast<uint32_t>((est_scratch + safe_slice - 1ULL) / safe_slice);
    if (need_part_for_below) {
        const uint64_t target_rows = (post_hr < (6ULL << 30)) ? 2500000ULL : 4000000ULL;
        const uint32_t min_below_parts =
            static_cast<uint32_t>((eff_rows + target_rows - 1ULL) / target_rows);
        if (num_parts < min_below_parts) num_parts = min_below_parts;
    }
    if (num_parts < 4u) num_parts = 4u;
    if (num_parts > 16u) num_parts = 16u;

    DeviceBuffer d_active_owned;
    const int32_t *d_active_ptr = nullptr;
    uint64_t active_n = base_in.row_count;
    if (base_in.has_filter_bitmask) {
        if (base_in.has_filter_surviving_count && base_in.filter_surviving_count == 0ULL) {
            out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                                 state.device_id);
            return true;
        }
        if (base_in.has_filter_surviving_count && !base_in.filter_surviving_row_ids.Empty() &&
            base_in.filter_surviving_count <= base_in.row_count &&
            base_in.filter_surviving_count * sizeof(uint32_t) <=
                base_in.filter_surviving_row_ids.SizeBytes()) {
            d_active_ptr = base_in.filter_surviving_row_ids.As<int32_t>();
            active_n = base_in.filter_surviving_count;
        } else {
            d_active_owned.Allocate(base_in.row_count * sizeof(uint32_t), state.device_id);
            CheckPrimStatus(papi.select_nonzero(nullptr, base_in.filter_bitmask.As<uint64_t>(),
                                                base_in.row_count, d_active_owned.As<uint32_t>(),
                                                &active_n, state.device_id),
                            "TryExecutePartitionedTopNOverDistinctAgg:active_select");
            state.RecordKernelLaunch(1ULL);
            d_active_ptr = d_active_owned.As<int32_t>();
        }
        if (active_n == 0ULL) {
            out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                                 state.device_id);
            return true;
        }
    }

    std::vector<uint8_t> used_cols(base_in.columns.size(), 0u);
    if (below_projs.empty()) {
        for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
            CollectAggInputColsLocal(base_in, *agg_node.groups[k], used_cols);
        }
        for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
            if (agg_node.expressions[a]) {
                CollectAggInputColsLocal(base_in, *agg_node.expressions[a], used_cols);
            }
        }
    } else if (below_projs.size() == 1u) {
        const ExecNode &bp0 = *below_projs[0];
        for (size_t i = 0u; i < bp0.expressions.size(); ++i) {
            if (bp0.expressions[i]) {
                CollectAggInputColsLocal(base_in, *bp0.expressions[i], used_cols);
            }
        }
    } else {
        std::fill(used_cols.begin(), used_cols.end(), 1u);
    }

    DeviceColumn part_u8;
    if (!base_in.has_filter_bitmask && below_projs.empty()) {
        if (!ComputeChunkedPartitionIdsU8OnGpu(state, base_in, gexprs, num_parts, part_u8)) {
            return false;
        }
    } else {
        std::vector<uint8_t> key_used(base_in.columns.size(), 0u);
        std::vector<std::vector<uint8_t>> needed_below(below_projs.size());
        if (below_projs.empty()) {
            for (size_t k = 0u; k < gexprs.size(); ++k) {
                CollectAggInputColsLocal(base_in, *gexprs[k], key_used);
            }
        } else {
            // Walk below_projs top-down so partition-ID hashing evaluates ONLY expressions
            // feeding agg_node.groups (never non-key DISTINCT argument transforms).
            for (size_t b = 0u; b < below_projs.size(); ++b) {
                const ExecNode &bp = *below_projs[b];
                needed_below[b].assign(bp.expressions.size(), 0u);
                if (bp.output_bindings.size() != bp.expressions.size()) {
                    std::fill(needed_below[b].begin(), needed_below[b].end(), 1u);
                } else if (b == 0u) {
                    for (size_t k = 0u; k < gexprs.size(); ++k) {
                        CollectNeededProjOutputsLocal(bp.output_bindings, *gexprs[k],
                                                      needed_below[0]);
                    }
                } else {
                    const ExecNode &prev_bp = *below_projs[b - 1u];
                    for (size_t e = 0u; e < prev_bp.expressions.size(); ++e) {
                        if (needed_below[b - 1u][e] != 0u && prev_bp.expressions[e]) {
                            CollectNeededProjOutputsLocal(bp.output_bindings,
                                                          *prev_bp.expressions[e],
                                                          needed_below[b]);
                        }
                    }
                }
            }
            const ExecNode &bot_bp = *below_projs.back();
            for (size_t e = 0u; e < bot_bp.expressions.size(); ++e) {
                if (needed_below.back()[e] != 0u && bot_bp.expressions[e]) {
                    CollectAggInputColsLocal(base_in, *bot_bp.expressions[e], key_used);
                }
            }
        }
        part_u8 = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, active_n, 0ULL,
                                       false, state.device_id);
        part_u8.has_nulls = false;
        const uint64_t ccap = 2097152ULL;
        for (uint64_t pos = 0ULL; pos < active_n; pos += ccap) {
            const uint64_t want = std::min<uint64_t>(ccap, active_n - pos);
            DeviceBuffer d_pos_arange;
            const int32_t *slice_ids = d_active_ptr ? (d_active_ptr + pos) : nullptr;
            if (slice_ids == nullptr) {
                d_pos_arange = MakeArangeI32OnGpu(static_cast<int64_t>(pos), want, state.device_id);
                slice_ids = d_pos_arange.As<int32_t>();
            }
            DeviceTable slice;
            slice.row_count = want;
            slice.device_id = state.device_id;
            slice.bindings = base_in.bindings;
            slice.columns.reserve(base_in.columns.size());
            for (size_t c = 0u; c < base_in.columns.size(); ++c) {
                if (key_used[c] != 0u) {
                    DeviceColumn gc = GatherColumn(base_in.columns[c], slice_ids, want,
                                                   false, state.device_id);
                    if (gc.IsIndexedStoreRef()) EnsureFlatOnGpu(gc, state.device_id);
                    slice.columns.push_back(std::move(gc));
                } else {
                    slice.columns.push_back(AllocateDeviceColumn(
                        base_in.columns[c].logical_type, base_in.columns[c].dtype, 0ULL, 0ULL,
                        false, state.device_id));
                }
            }
            for (size_t bp = below_projs.size(); bp > 0u; --bp) {
                slice = ExecuteKeyOnlyProjectionOnGpu(state, *below_projs[bp - 1u], slice,
                                                      needed_below[bp - 1u]);
            }
            DeviceColumn pid_c;
            if (!ComputeChunkedPartitionIdsU8OnGpu(state, slice, gexprs, num_parts, pid_c)) {
                return false;
            }
            CheckPrimStatus(
                DeviceMemcpyD2D(papi, part_u8.data.As<uint8_t>() + pos, pid_c.data.Data(), want,
                                state.device_id),
                "TryExecutePartitionedTopNOverDistinctAgg:copy_pid");
        }
    }

    ExecNode part_topn;
    part_topn.kind = ExecNodeKind::TOP_N;
    part_topn.has_limit = true;
    part_topn.limit_val = static_cast<int64_t>(lim + off);
    part_topn.has_offset = false;
    part_topn.offset_val = 0LL;
    part_topn.output_types = topn_node.output_types;
    part_topn.output_bindings = topn_node.output_bindings;
    part_topn.orders.reserve(topn_node.orders.size());
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        ExecOrderSpec os;
        os.type = topn_node.orders[i].type;
        os.null_order = topn_node.orders[i].null_order;
        os.expression =
            topn_node.orders[i].expression ? topn_node.orders[i].expression->Copy() : nullptr;
        part_topn.orders.push_back(std::move(os));
    }

    ScopedPartitionedDistinctAggDepth depth_guard;
    std::vector<DeviceTable> part_topks;
    part_topks.reserve(num_parts);
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceColumn pmask = EvalPartEqU8OnGpu(state, part_u8, p);
        DeviceBuffer d_local_rids(active_n * sizeof(uint32_t), state.device_id);
        uint64_t part_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(pmask.data.As<uint8_t>(), nullptr, active_n,
                                            d_local_rids.As<uint32_t>(), &part_n, state.device_id),
                        "TryExecutePartitionedTopNOverDistinctAgg:part_select");
        pmask = DeviceColumn();
        state.RecordKernelLaunch(1ULL);
        if (part_n == 0ULL) continue;

        DeviceColumn mapped_ids_col;
        const int32_t *gather_ptr = d_local_rids.As<int32_t>();
        if (d_active_ptr != nullptr) {
            DeviceColumn act_col;
            act_col.logical_type = LogicalType::INTEGER;
            act_col.dtype = TENZZA_DTYPE_I32;
            act_col.row_count = active_n;
            act_col.has_nulls = false;
            act_col.device_id = state.device_id;
            act_col.data = !d_active_owned.Empty() ? d_active_owned.Share()
                                                   : base_in.filter_surviving_row_ids.Share();
            mapped_ids_col =
                GatherColumn(act_col, d_local_rids.As<int32_t>(), part_n, false, state.device_id);
            gather_ptr = mapped_ids_col.data.As<int32_t>();
        }

        DeviceTable part_in;
        part_in.row_count = part_n;
        part_in.device_id = state.device_id;
        part_in.bindings = base_in.bindings;
        part_in.columns.reserve(base_in.columns.size());
        for (size_t c = 0u; c < base_in.columns.size(); ++c) {
            if (used_cols[c] != 0u) {
                part_in.columns.push_back(
                    GatherColumn(base_in.columns[c], gather_ptr, part_n, false, state.device_id));
            } else {
                part_in.columns.push_back(AllocateDeviceColumn(
                    base_in.columns[c].logical_type, base_in.columns[c].dtype, 0ULL, 0ULL, false,
                    state.device_id));
            }
        }
        d_local_rids.Reset();
        mapped_ids_col = DeviceColumn();

        DeviceTable stage = std::move(part_in);
        for (size_t bp = below_projs.size(); bp > 0u; --bp) {
            stage = ExecuteProjectionNodeWithInput(state, *below_projs[bp - 1u], std::move(stage));
        }
        stage = ExecuteAggregateNodeOnTable(state, agg_node, std::move(stage));
        if (stage.row_count == 0ULL) continue;
        for (size_t ap = above_projs.size(); ap > 0u; --ap) {
            stage = ExecuteProjectionNodeWithInput(state, *above_projs[ap - 1u], std::move(stage));
        }
        DeviceTable ptop = ExecuteSortOrTopNNodeOnTable(state, part_topn, std::move(stage));
        if (ptop.row_count > 0ULL) part_topks.push_back(std::move(ptop));
    }

    if (part_topks.empty()) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                             state.device_id);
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
