// SPDX-License-Identifier: Apache-2.0
// Hash-partitioned memory-bounded execution for grouped `COUNT(DISTINCT ...)` (and general
// custom DISTINCT aggregates) under tight live VRAM headroom (`AqeReason::LiveVramHeadroom`)
// and Tier1Base zero-eviction execution (Slice S-4D).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO per-thread mutable statics; ZERO SC-07 tokens.
#pragma once

#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

bool AssignDenseGroupIdsOnGpu(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                              uint64_t num_rows, DeviceColumn &dense_gid_out,
                              std::vector<DeviceColumn> &unique_keys_out, uint64_t &num_groups_out);

namespace ops_detail {

inline bool AggNodeHasDistinctExpr(const ExecNode &node) {
    for (size_t a = 0u; a < node.expressions.size(); ++a)
        if (node.expressions[a] && node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE &&
            node.expressions[a]->Cast<BoundAggregateExpression>().IsDistinct()) return true;
    return false;
}

inline bool ExprTouchesVarcharLocal(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { if (!found && ExprTouchesVarcharLocal(ch)) found = true; });
    return found;
}

inline void CollectNeededProjOutputsLocal(const vector<ColumnBinding> &bindings, const Expression &expr, std::vector<uint8_t> &needed) {
    size_t slot = 0u;
    if (agg_sink_detail::ResolveExprColSlot(expr, bindings, needed.size(), slot)) { needed[slot] = 1u; return; }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { CollectNeededProjOutputsLocal(bindings, ch, needed); });
}

inline void CollectAggExprUsedCols(const ExecNode &agg_node, const DeviceTable &tbl, bool include_aggs, std::vector<uint8_t> &used_cols) {
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) fused_stage_op::CollectExprColRefs(tbl, *agg_node.groups[k], used_cols);
    if (include_aggs) for (size_t a = 0u; a < agg_node.expressions.size(); ++a) if (agg_node.expressions[a]) fused_stage_op::CollectExprColRefs(tbl, *agg_node.expressions[a], used_cols);
}

inline DeviceTable ExecuteKeyOnlyProjectionOnGpu(ExecRuntimeState &state, const ExecNode &proj_node,
                                                 const DeviceTable &input, const std::vector<uint8_t> &needed_exprs) {
    DeviceTable out; out.row_count = input.row_count; out.device_id = state.device_id; out.bindings = proj_node.output_bindings;
    out.columns.reserve(proj_node.expressions.size());
    for (size_t i = 0u; i < proj_node.expressions.size(); ++i) {
        const bool need = (i >= needed_exprs.size() || needed_exprs[i] != 0u);
        const LogicalType &ot = (i < proj_node.output_types.size()) ? proj_node.output_types[i] : proj_node.expressions[i]->return_type;
        if (need && proj_node.expressions[i]) {
            DeviceColumn col = EvaluateExprOnGpu(state, input, *proj_node.expressions[i], ExprLoweringSite::PROJECTION);
            if (col.logical_type != ot) col = CastColumnOnGpu(state, col, ot);
            out.columns.push_back(std::move(col));
        } else {
            TenzzaDType dt = TENZZA_DTYPE_I64; TryMapLogicalTypeToBridgeDType(ot, dt);
            out.columns.push_back(AllocateDeviceColumn(ot, dt, 0ULL, 0ULL, false, state.device_id));
        }
    }
    return out;
}

inline bool AggNodeHasHeavyCustomAgg(const ExecNode &agg_node) {
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const std::string fn = CanonicalFuncName(agg_node.expressions[a]->Cast<BoundAggregateExpression>());
        if (fn == "mad" || fn == "skewness" || fn == "kurtosis" || fn == "kurtosis_pop" || fn.compare(0u, 5u, "regr_") == 0) return true;
    }
    return false;
}

inline uint64_t EstimateGroupedDistinctScratchBytes(const ExecNode &agg_node, uint64_t active_rows,
                                                    bool is_tier1_base, ExecRuntimeState *state_opt = nullptr,
                                                    const DeviceTable *input_opt = nullptr,
                                                    const GroupedAggExecOptions *opts_opt = nullptr) {
    std::shared_ptr<TzdbTableHandle> tz;
    if (!is_tier1_base && state_opt && input_opt && !agg_node.children.empty()) {
        const ExecNode *sc = agg_node.children[0].get();
        for (size_t d = 0u; sc && d < 4u && (sc->kind == ExecNodeKind::PROJECTION || sc->kind == ExecNodeKind::FILTER); ++d)
            sc = (!sc->children.empty()) ? sc->children[0].get() : nullptr;
        if (sc && sc->kind == ExecNodeKind::SEQ_SCAN) tz = ast_analysis::ResolveTzdbHandleForScan(state_opt->exec_ctx.client, *sc);
    }
    auto is_comp_vref = [&](const Expression &e, bool low_only) -> bool {
        size_t sl = 0u;
        if (!input_opt || !ast_analysis::IsBareColOrBoundRef(e) || !fused_stage_op::ResolveBoundColSlot(*input_opt, e, sl)) return false;
        const auto &c = input_opt->columns[sl];
        if (c.dtype != TENZZA_DTYPE_VARCHAR || !c.IsDirectStoreRef()) return false;
        if (c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) return true;
        return c.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && (!low_only || (tz && ast_analysis::IsTzdbVarcharColLowCardLocalDict(*tz, c.ref_col_idx, true)));
    };
    const bool topn_sm = opts_opt && opts_opt->has_limit && opts_opt->limit_k <= 2048ULL &&
                         opts_opt->offset_m <= 2048ULL - opts_opt->limit_k && opts_opt->order_by_agg_idx < agg_node.expressions.size();
    bool any_v = false, need_fv = false;
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k] || !ExprTouchesVarcharLocal(*agg_node.groups[k])) continue;
        any_v = true; const Expression &g = *agg_node.groups[k];
        if (is_tier1_base || !input_opt || !((g.return_type.id() != LogicalTypeId::VARCHAR && !ExprHasComputedVarcharTransform(g, false, false)) || is_comp_vref(g, !topn_sm))) { need_fv = true; break; }
    }
    for (size_t a = 0u; !need_fv && a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || !ExprTouchesVarcharLocal(*agg_node.expressions[a])) continue;
        any_v = true;
        if (is_tier1_base || !input_opt || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) { need_fv = true; break; }
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (!ba.children.empty() && ba.children[0]) {
            bool extra_ok = true;
            for (size_t ci = 1u; ci < ba.children.size(); ++ci)
                if (ba.children[ci] && ba.children[ci]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT && ExprTouchesVarcharLocal(*ba.children[ci])) { extra_ok = false; break; }
            const Expression &ch = *ba.children[0]; const std::string fn = CanonicalFuncName(ba);
            if (extra_ok && ((ch.return_type.id() != LogicalTypeId::VARCHAR && !ExprHasComputedVarcharTransform(ch, false, false)) ||
                             is_comp_vref(ch, !(ba.IsDistinct() && (fn == "count" || fn == "count_distinct"))))) continue;
        }
        need_fv = true;
    }
    if (AggNodeHasHeavyCustomAgg(agg_node)) return active_rows * (need_fv ? 192ULL : 128ULL);
    if (any_v && !need_fv && !is_tier1_base && input_opt) return std::min<uint64_t>(512ULL << 20, active_rows * 24ULL);
    return active_rows * (need_fv ? 192ULL : (is_tier1_base ? 48ULL : 20ULL));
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

inline bool GatherDistinctPartitionSliceOnGpu(ExecRuntimeState &state, const DeviceTable &base_in, const DeviceColumn &part_u8, uint32_t p,
                                              uint64_t active_n, const int32_t *d_active_ptr, const DeviceBuffer &d_active_owned,
                                              const std::vector<uint8_t> &used_cols, DeviceTable &part_in_out, uint64_t &part_n_out) {
    DeviceColumn pmask = EvalPartEqU8OnGpu(state, part_u8, p);
    DeviceBuffer d_local_rids(active_n * sizeof(uint32_t), state.device_id); part_n_out = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(pmask.data.As<uint8_t>(), nullptr, active_n, d_local_rids.As<uint32_t>(), &part_n_out, state.device_id),
                    "GatherDistinctPartitionSlice:part_select");
    pmask = DeviceColumn(); state.RecordKernelLaunch(1ULL);
    if (!part_n_out) return true;
    DeviceColumn mapped_ids_col; const int32_t *gather_ptr = d_local_rids.As<int32_t>();
    if (d_active_ptr) {
        DeviceColumn act_col; act_col.logical_type = LogicalType::INTEGER; act_col.dtype = TENZZA_DTYPE_I32; act_col.row_count = active_n; act_col.device_id = state.device_id;
        act_col.data = !d_active_owned.Empty() ? d_active_owned.Share() : base_in.filter_surviving_row_ids.Share();
        mapped_ids_col = GatherColumn(act_col, d_local_rids.As<int32_t>(), part_n_out, false, state.device_id);
        gather_ptr = mapped_ids_col.data.As<int32_t>();
    }
    part_in_out = DeviceTable(); part_in_out.row_count = part_n_out; part_in_out.device_id = state.device_id; part_in_out.bindings = base_in.bindings;
    part_in_out.columns.reserve(base_in.columns.size());
    for (size_t c = 0u; c < base_in.columns.size(); ++c)
        part_in_out.columns.push_back(used_cols[c] ? GatherColumn(base_in.columns[c], gather_ptr, part_n_out, false, state.device_id)
                                                   : AllocateDeviceColumn(base_in.columns[c].logical_type, base_in.columns[c].dtype, 0ULL, 0ULL, false, state.device_id));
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
        DeviceBuffer d_ar;
        const int32_t *slice_ids = d_active_ptr ? (d_active_ptr + pos) : nullptr;
        if (!slice_ids) {
            d_ar = MakeArangeI32OnGpu(static_cast<int64_t>(pos), want, state.device_id);
            slice_ids = d_ar.As<int32_t>();
        }
        DeviceTable slice = fused_stage_op::GatherCompactTableSubset(
            base_in, key_used, slice_ids, want, false, state.device_id);
        for (size_t bp = below_projs.size(); bp > 0u; --bp) {
            slice = ExecuteKeyOnlyProjectionOnGpu(state, *below_projs[bp - 1u], slice, needed_below[bp - 1u]);
        }
        DeviceColumn pid_c;
        if (!ComputeChunkedPartitionIdsU8OnGpu(state, slice, gexprs, num_parts, pid_c)) return false;
        CheckPrimStatus(DeviceMemcpyD2D(papi, part_u8_out.data.As<uint8_t>() + pos, pid_c.data.Data(), want, state.device_id), copy_tag);
    }
    return true;
}

inline bool IsDecomposableAggForSkew(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
    const auto &agg = expr.Cast<BoundAggregateExpression>();
    if (agg.IsDistinct() || (agg.order_bys && !agg.order_bys->orders.empty())) return false;
    const std::string ln = CanonicalFuncName(agg);
    return ln == "count_star" || ln == "count" || ln == "sum" || ln == "sum_no_overflow" ||
           ln == "min" || ln == "max" || (ln == "avg" && agg.children.size() == 1u && agg.children[0]);
}

inline bool IsSingleArgCountDistinctForSkew(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
    const auto &agg = expr.Cast<BoundAggregateExpression>();
    if (!agg.IsDistinct() || (agg.order_bys && !agg.order_bys->orders.empty()) ||
        agg.children.size() != 1u || !agg.children[0] || CanonicalFuncName(agg) != "count") return false;
    const LogicalType &ct = agg.children[0]->return_type;
    return !ct.IsNested() && ct.id() != LogicalTypeId::INTERVAL && ct.id() != LogicalTypeId::TIME_TZ;
}

inline bool HashSingleValModU8Dist(ExecRuntimeState &state, const DeviceColumn &col, uint32_t np,
                                   DeviceColumn &mod_out) {
    const auto &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || !sapi.string_concat || np < 2u || np > 255u) return false;
    DeviceColumn fh; const DeviceColumn *c = &col;
    if (c->IsStoreRef() || c->IsTransientDict()) { fh = MaterializeStoreRefToFlatOnGpu(*c, state.device_id); c = &fh; }
    const LogicalTypeId lid = c->logical_type.id();
    const char tag = static_cast<char>(
        (lid == LogicalTypeId::VARCHAR || lid == LogicalTypeId::BLOB) ? 1u
        : (lid == LogicalTypeId::UHUGEINT ? 2u : (lid == LogicalTypeId::INTERVAL ? 3u
        : (lid == LogicalTypeId::DECIMAL ? (DecimalType::GetWidth(c->logical_type) <= 4u ? 5u : (DecimalType::GetWidth(c->logical_type) <= 9u ? 6u : 0u)) : 0u))));
    TenzzaColumnView v = c->MakeView();
    fused_stage_op::ScopedRawViewGuard rg(state.device_id);
    if (sapi.string_concat(&v, 1u, static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), &tag, 1u, 0u, &rg.view, state.device_id) != TENZZA_STRING_OK || !rg.view.d_data) return false;
    DeviceColumn hc = fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(rg, LogicalType::UBIGINT, TENZZA_DTYPE_U64, state.device_id);
    gpu_micro::GpuProg p; const uint8_t r0 = p.In(hc), rm = p.Bin(TENZZA_EOP_MOD, r0, p.U64(np), TENZZA_DTYPE_U64);
    mod_out = p.Run(state, p.Cast(rm, TENZZA_DTYPE_U8), TENZZA_DTYPE_U8, LogicalType::UTINYINT);
    return true;
}

inline DeviceTable SortTableByKeysAscDist(ExecRuntimeState &state, DeviceTable tbl, size_t nk) {
    if (nk == 0u || tbl.row_count <= 1ULL) return tbl;
    ExecNode o; o.kind = ExecNodeKind::ORDER_BY;
    o.output_bindings = tbl.bindings;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) o.output_types.push_back(tbl.columns[c].logical_type);
    for (size_t k = 0u; k < nk; ++k) {
        ExecOrderSpec os; os.type = OrderType::ASCENDING; os.null_order = OrderByNullType::NULLS_FIRST;
        os.expression = make_uniq<BoundReferenceExpression>(tbl.columns[k].logical_type, k);
        o.orders.push_back(std::move(os));
    }
    return ExecuteSortOrTopNNodeOnTable(state, o, std::move(tbl));
}

// Memory-bounded skewed-slice evaluator for grouped `COUNT(DISTINCT <expr>)` + decomposable aggs:
// handles slices with `part_n > 4M` (e.g. a skewed heavy group key) by sub-partitioning
// `(group_keys, distinct_val)` on `hash(distinct_val) % sub_parts` in <= 2M-row chunks.
inline bool TryExecuteSkewedDistinctSliceChunkedOnGpu(
    ExecRuntimeState &state, const ExecNode &agg_node,
    const std::vector<const ExecNode *> &below_projs,
    const DeviceTable &slice_in, DeviceTable &out_table) {
    const size_t nk = agg_node.groups.size(), na = agg_node.expressions.size();
    if (nk == 0u || nk + 1u > TENZZA_AGG_MAX_KEYS || na == 0u ||
        agg_node.has_grouping_sets || agg_node.has_extended_aggs || slice_in.row_count == 0ULL) return false;
    std::vector<size_t> di, cdi;
    for (size_t a = 0u; a < na; ++a) {
        if (!agg_node.expressions[a]) return false;
        if (IsDecomposableAggForSkew(*agg_node.expressions[a])) di.push_back(a);
        else if (IsSingleArgCountDistinctForSkew(*agg_node.expressions[a])) cdi.push_back(a);
        else return false;
    }
    if (cdi.empty()) return false;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || !papi.select_nonzero) return false;

    // Step 1: Compute exact base groups + all decomposable aggs in bounded chunks.
    ExecNode base_agg; base_agg.kind = ExecNodeKind::AGGREGATE;
    for (size_t k = 0u; k < nk; ++k) {
        base_agg.groups.push_back(agg_node.groups[k]->Copy());
        base_agg.output_types.push_back(agg_node.output_types[k]);
        base_agg.output_bindings.push_back(ColumnBinding(0, k));
    }
    for (size_t i = 0u; i < di.size(); ++i) {
        base_agg.expressions.push_back(agg_node.expressions[di[i]]->Copy());
        base_agg.output_types.push_back(agg_node.output_types[nk + di[i]]);
        base_agg.output_bindings.push_back(ColumnBinding(0, nk + i));
    }
    DeviceTable base_res;
    if (!TryExecuteChunkedVarcharAggregateOnBase(state, base_agg, below_projs, slice_in, base_res)) return false;
    if (base_res.row_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
        return true;
    }

    // Active row IDs on slice_in.
    DeviceBuffer d_act_owned; const int32_t *d_act_ptr = nullptr; uint64_t arows = slice_in.row_count; bool aemp = false;
    if (!ResolveActiveFilterRowsForPartition(state, slice_in, "SkewedDistinctSlice:active_sel",
                                             d_act_owned, d_act_ptr, arows, aemp)) return false;
    if (aemp || arows == 0ULL) {
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
        return true;
    }

    std::vector<uint8_t> used(slice_in.columns.size(), 0u);
    if (!below_projs.empty()) {
        for (size_t i = 0u; i < below_projs.back()->expressions.size(); ++i)
            if (below_projs.back()->expressions[i]) fused_stage_op::CollectExprColRefs(slice_in, *below_projs.back()->expressions[i], used);
    } else CollectAggExprUsedCols(agg_node, slice_in, true, used);
    ScopedStoreRefPinGuard pin_s(slice_in, used);

    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t chunk_cap = (hr < (2ULL << 30)) ? 524288ULL : ((hr < (3584ULL << 20)) ? 1048576ULL : 2097152ULL);
    const uint32_t sub_parts = (arows > 16000000ULL || hr < (3ULL << 30)) ? 16u : 8u;
    const uint64_t merge_cap = (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown)
                                   ? std::min<uint64_t>(256ULL << 20, std::max<uint64_t>(48ULL << 20, hr / 8ULL))
                                   : (256ULL << 20);

    // Step 2: For each COUNT(DISTINCT <expr>), sub-partition by hash(val) % sub_parts.
    std::vector<DeviceTable> cd_res(cdi.size());
    vector<LogicalType> gk_cnt_types; vector<ColumnBinding> gk_cnt_binds;
    for (size_t k = 0u; k < nk; ++k) { gk_cnt_types.push_back(agg_node.output_types[k]); gk_cnt_binds.push_back(ColumnBinding(0, k)); }
    gk_cnt_types.push_back(LogicalType::BIGINT); gk_cnt_binds.push_back(ColumnBinding(0, nk));

    auto dedup_kv_table = [&](DeviceTable &&kv) -> DeviceTable {
        const size_t tcols = kv.columns.size();
        std::vector<TenzzaAggKeySpec> ksp(tcols);
        for (size_t c = 0u; c < tcols; ++c) { ksp[c] = TenzzaAggKeySpec{}; ksp[c].col_idx = static_cast<uint32_t>(c); }
        std::vector<TenzzaAggSpec> asp(1u); std::memset(&asp[0], 0, sizeof(TenzzaAggSpec)); asp[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        std::vector<LogicalType> at(1u, LogicalType::BIGINT); std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64); std::vector<uint64_t> av(1u, 0ULL);
        DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rd{};
        RunGroupedAggWithRetry(state, kv, ksp, asp, at, ad, av, TENZZA_AGG_VARIANT_AUTO, true, nullptr, d_rep, ok, oa, rd);
        DeviceTable res; res.row_count = rd.out_num_groups; res.device_id = state.device_id; res.bindings = kv.bindings; res.columns = std::move(ok);
        return res;
    };
    auto count_groups_from_pairs = [&](DeviceTable &&pairs) -> DeviceTable {
        std::vector<TenzzaAggKeySpec> ksp(nk);
        for (size_t k = 0u; k < nk; ++k) { ksp[k] = TenzzaAggKeySpec{}; ksp[k].col_idx = static_cast<uint32_t>(k); }
        std::vector<TenzzaAggSpec> asp(1u); std::memset(&asp[0], 0, sizeof(TenzzaAggSpec)); asp[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        std::vector<LogicalType> at(1u, LogicalType::BIGINT); std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64); std::vector<uint64_t> av(1u, 0ULL);
        DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rd{};
        RunGroupedAggWithRetry(state, pairs, ksp, asp, at, ad, av, TENZZA_AGG_VARIANT_AUTO, true, nullptr, d_rep, ok, oa, rd);
        DeviceTable res; res.row_count = rd.out_num_groups; res.device_id = state.device_id; res.bindings = gk_cnt_binds;
        for (size_t k = 0u; k < nk; ++k) res.columns.push_back(std::move(ok[k]));
        res.columns.push_back(std::move(oa[0]));
        return res;
    };
    auto table_bytes = [](const DeviceTable &t) -> uint64_t {
        uint64_t b = 0ULL;
        for (size_t c = 0u; c < t.columns.size(); ++c) {
            const auto &col = t.columns[c];
            b += col.data.SizeBytes() + col.offsets.SizeBytes() + col.lengths.SizeBytes() + col.valid_bits.SizeBytes();
        }
        return b;
    };

    for (size_t ci = 0u; ci < cdi.size(); ++ci) {
        const auto &agg = agg_node.expressions[cdi[ci]]->Cast<BoundAggregateExpression>();
        CheckNonBinaryCollationOrThrow(*agg.children[0]);
        if (agg.filter) CheckNonBinaryCollationOrThrow(*agg.filter);

        // Seed zero counts for every group in base_res so all-NULL groups emit 0.
        std::vector<DeviceTable> sp_counts; sp_counts.reserve(sub_parts + 1u);
        {
            DeviceTable zt; zt.row_count = base_res.row_count; zt.device_id = state.device_id; zt.bindings = gk_cnt_binds;
            for (size_t k = 0u; k < nk; ++k) zt.columns.push_back(ShareColumn(base_res.columns[k]));
            zt.columns.push_back(MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, base_res.row_count, state.device_id));
            sp_counts.push_back(std::move(zt));
        }

        if (agg.children[0]->return_type.id() != LogicalTypeId::SQLNULL) {
            vector<LogicalType> kv_types; vector<ColumnBinding> kv_binds;
            for (size_t k = 0u; k < nk; ++k) { kv_types.push_back(agg_node.output_types[k]); kv_binds.push_back(ColumnBinding(0, k)); }
            kv_types.push_back(agg.children[0]->return_type); kv_binds.push_back(ColumnBinding(0, nk));

            // Compute sub-partition IDs ONCE across all active rows (0xFF = filtered/NULL), avoiding O(sub_parts * N) FSST decompression.
            DeviceColumn all_mod = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, arows, 0ULL, false, state.device_id);
            all_mod.has_nulls = false;
            for (uint64_t pos = 0ULL; pos < arows; pos += chunk_cap) {
                CheckQueryCancelled(state.exec_ctx.client);
                const uint64_t cn = std::min<uint64_t>(chunk_cap, arows - pos);
                DeviceBuffer ar; const int32_t *gids = d_act_ptr ? (d_act_ptr + pos) : nullptr;
                if (!gids) { ar = MakeArangeI32OnGpu(static_cast<int64_t>(pos), cn, state.device_id); gids = ar.As<int32_t>(); }
                DeviceTable ch = fused_stage_op::GatherCompactTableSubset(slice_in, used, gids, cn, true, state.device_id);
                for (size_t bp = below_projs.size(); bp > 0u; --bp) ch = ExecuteProjectionNodeWithInput(state, *below_projs[bp - 1u], std::move(ch));
                DeviceColumn fcol;
                if (agg.filter && ch.row_count > 0ULL) {
                    fcol = EvaluateExprOnGpu(state, ch, *agg.filter, ExprLoweringSite::AGG_FILTER);
                    if (fcol.IsStoreRef()) EnsureFlatOnGpu(fcol, state.device_id);
                    if (fcol.dtype != TENZZA_DTYPE_BOOL) fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
                }
                DeviceColumn vc = EvaluateExprOnGpu(state, ch, *agg.children[0], ExprLoweringSite::AGG_INPUT);
                ch = DeviceTable();
                if (vc.IsStoreRef() || vc.IsTransientDict()) EnsureFlatOnGpu(vc, state.device_id);
                DeviceColumn mod_u8;
                if (!HashSingleValModU8Dist(state, vc, sub_parts, mod_u8)) return false;
                if ((vc.has_nulls && !vc.valid_bits.Empty()) || agg.filter) {
                    gpu_micro::GpuProg mp; const uint8_t rm = mp.In(mod_u8), rff = mp.Const(TENZZA_DTYPE_U8, 255LL);
                    uint8_t keep = mp.Const(TENZZA_DTYPE_BOOL, 1LL);
                    if (vc.has_nulls && !vc.valid_bits.Empty()) { const uint8_t rv = mp.In(vc); keep = mp.Un(TENZZA_EOP_IS_NOT_NULL, rv, TENZZA_DTYPE_BOOL); }
                    if (agg.filter) {
                        const uint8_t rf = mp.In(fcol), rfn = mp.Bin(TENZZA_EOP_AND, mp.Un(TENZZA_EOP_IS_NOT_NULL, rf, TENZZA_DTYPE_BOOL), rf, TENZZA_DTYPE_BOOL);
                        keep = mp.Bin(TENZZA_EOP_AND, keep, rfn, TENZZA_DTYPE_BOOL);
                    }
                    mod_u8 = mp.Run(state, mp.Sel(keep, rm, rff, TENZZA_DTYPE_U8), TENZZA_DTYPE_U8, LogicalType::UTINYINT, true);
                }
                CheckPrimStatus(DeviceMemcpyD2D(papi, all_mod.data.As<uint8_t>() + pos, mod_u8.data.Data(), cn, state.device_id), "SkewedDistinctSlice:copy_mod");
            }

            DeviceBuffer d_sp_rids(arows * sizeof(uint32_t), state.device_id);
            for (uint32_t sp = 0u; sp < sub_parts; ++sp) {
                CheckQueryCancelled(state.exec_ctx.client);
                DeviceColumn pm = EvalPartEqU8OnGpu(state, all_mod, sp);
                uint64_t sp_cnt = 0ULL;
                CheckPrimStatus(papi.select_nonzero(pm.data.As<uint8_t>(), nullptr, arows, d_sp_rids.As<uint32_t>(), &sp_cnt, state.device_id), "SkewedDistinctSlice:sub_sel");
                pm = DeviceColumn(); state.RecordKernelLaunch(1ULL);
                if (!sp_cnt) continue;
                DeviceColumn mapped_sp; const int32_t *sp_ids = d_sp_rids.As<int32_t>();
                if (d_act_ptr) {
                    DeviceColumn ac; ac.logical_type = LogicalType::INTEGER; ac.dtype = TENZZA_DTYPE_I32; ac.row_count = arows; ac.device_id = state.device_id;
                    ac.data = !d_act_owned.Empty() ? d_act_owned.Share() : slice_in.filter_surviving_row_ids.Share();
                    mapped_sp = GatherColumn(ac, d_sp_rids.As<int32_t>(), sp_cnt, false, state.device_id);
                    sp_ids = mapped_sp.data.As<int32_t>();
                }
                struct KVTier { DeviceTable tbl; uint64_t ab; };
                std::vector<KVTier> tiers; uint64_t tab = 0ULL;
                auto push_kv = [&](DeviceTable &&t) { if (!t.row_count) return; const uint64_t b = table_bytes(t); tab += b; tiers.push_back(KVTier{std::move(t), b}); };
                auto merge_top2_kv = [&]() {
                    KVTier r = std::move(tiers.back()); tiers.pop_back();
                    KVTier l = std::move(tiers.back()); tiers.pop_back();
                    tab = (tab >= r.ab + l.ab) ? (tab - r.ab - l.ab) : 0ULL;
                    std::vector<DeviceTable> pv; pv.push_back(std::move(l.tbl)); pv.push_back(std::move(r.tbl));
                    DeviceTable cat = ConcatDeviceTablesOnGpu(state, pv, kv_types, kv_binds); pv.clear();
                    push_kv(dedup_kv_table(std::move(cat)));
                };
                for (uint64_t pos = 0ULL; pos < sp_cnt; pos += chunk_cap) {
                    CheckQueryCancelled(state.exec_ctx.client);
                    const uint64_t cn = std::min<uint64_t>(chunk_cap, sp_cnt - pos);
                    DeviceTable ch = fused_stage_op::GatherCompactTableSubset(slice_in, used, sp_ids + pos, cn, true, state.device_id);
                    for (size_t bp = below_projs.size(); bp > 0u; --bp) ch = ExecuteProjectionNodeWithInput(state, *below_projs[bp - 1u], std::move(ch));
                    DeviceColumn vc = EvaluateExprOnGpu(state, ch, *agg.children[0], ExprLoweringSite::AGG_INPUT);
                    if (vc.IsStoreRef() || vc.IsTransientDict()) EnsureFlatOnGpu(vc, state.device_id);
                    DeviceTable kv; kv.row_count = cn; kv.device_id = state.device_id; kv.bindings = kv_binds; kv.columns.reserve(nk + 1u);
                    for (size_t k = 0u; k < nk; ++k) {
                        DeviceColumn gk = EvaluateExprOnGpu(state, ch, *agg_node.groups[k], ExprLoweringSite::GROUP_BY_KEY);
                        if (gk.logical_type != agg_node.output_types[k]) gk = CastColumnOnGpu(state, gk, agg_node.output_types[k]);
                        kv.columns.push_back(std::move(gk));
                    }
                    kv.columns.push_back(std::move(vc)); ch = DeviceTable();
                    push_kv(dedup_kv_table(std::move(kv)));
                    while (tiers.size() >= 2u) {
                        const auto &pv = tiers[tiers.size() - 2u], &tp = tiers.back();
                        const bool bal = (tp.ab * 2ULL >= pv.ab) && (tp.ab >= (16ULL << 20) || tiers.size() >= 4u);
                        if (!bal && tab < merge_cap && tiers.size() < 8u) break;
                        merge_top2_kv();
                    }
                }
                while (tiers.size() >= 2u) merge_top2_kv();
                if (!tiers.empty() && tiers[0].tbl.row_count > 0ULL) sp_counts.push_back(count_groups_from_pairs(std::move(tiers[0].tbl)));
                tiers.clear();
            }
        }

        // Sum partial counts across all sub-partitions (plus zero-seeded base_res groups).
        DeviceTable cat_c = (sp_counts.size() == 1u) ? std::move(sp_counts[0])
                                                     : ConcatDeviceTablesOnGpu(state, sp_counts, gk_cnt_types, gk_cnt_binds);
        sp_counts.clear();
        std::vector<TenzzaAggKeySpec> sksp(nk);
        for (size_t k = 0u; k < nk; ++k) { sksp[k] = TenzzaAggKeySpec{}; sksp[k].col_idx = static_cast<uint32_t>(k); }
        std::vector<TenzzaAggSpec> sasp(1u); std::memset(&sasp[0], 0, sizeof(TenzzaAggSpec));
        sasp[0].agg_op = TENZZA_AGG_OP_SUM_I128; sasp[0].value_col_idx = static_cast<uint32_t>(nk);
        std::vector<LogicalType> sat(1u, LogicalType::HUGEINT); std::vector<TenzzaDType> sad(1u, TENZZA_DTYPE_I128); std::vector<uint64_t> sav(1u, 0ULL);
        DeviceBuffer srep; std::vector<DeviceColumn> sok, soa; TenzzaAggResultDesc srd{};
        RunGroupedAggWithRetry(state, cat_c, sksp, sasp, sat, sad, sav, TENZZA_AGG_VARIANT_AUTO, true, nullptr, srep, sok, soa, srd);
        DeviceTable cres; cres.row_count = srd.out_num_groups; cres.device_id = state.device_id; cres.bindings = gk_cnt_binds;
        for (size_t k = 0u; k < nk; ++k) cres.columns.push_back(std::move(sok[k]));
        cres.columns.push_back(CastColumnOnGpu(state, soa[0], agg_node.output_types[nk + cdi[ci]]));
        if (cres.row_count != base_res.row_count) throw InternalException("SkewedDistinctSlice group count mismatch");
        cd_res[ci] = SortTableByKeysAscDist(state, std::move(cres), nk);
    }

    base_res = SortTableByKeysAscDist(state, std::move(base_res), nk);
    std::vector<int8_t> akind(na, 0); std::vector<size_t> aslot(na, 0u);
    for (size_t i = 0u; i < di.size(); ++i) { akind[di[i]] = 1; aslot[di[i]] = nk + i; }
    for (size_t i = 0u; i < cdi.size(); ++i) { akind[cdi[i]] = 2; aslot[cdi[i]] = i; }
    DeviceTable ft; ft.row_count = base_res.row_count; ft.device_id = state.device_id;
    ft.bindings = agg_node.output_bindings; ft.columns.reserve(nk + na);
    for (size_t k = 0u; k < nk; ++k) ft.columns.push_back(std::move(base_res.columns[k]));
    for (size_t a = 0u; a < na; ++a) {
        if (akind[a] == 1) ft.columns.push_back(std::move(base_res.columns[aslot[a]]));
        else ft.columns.push_back(std::move(cd_res[aslot[a]].columns[nk]));
    }
    out_table = std::move(ft);
    return true;
}

inline DeviceTable ApplyHavingFilterDist(ExecRuntimeState &state, const ExecNode &hf, DeviceTable tbl) {
    if (!tbl.row_count) return MakeEmptyTableFromSchema(hf.output_types, hf.output_bindings, state.device_id);
    if (!hf.expressions.empty()) {
        DeviceColumn pred = EvaluateConjunctionOnGpu(state, tbl, hf.expressions, ExprLoweringSite::WHERE_FILTER);
        if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
        if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        DeviceBuffer d_ids(tbl.row_count * sizeof(uint32_t), state.device_id); uint64_t surv = 0ULL;
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                                          tbl.row_count, d_ids.As<uint32_t>(), &surv, state.device_id),
                        "TryExecutePartitionedTopNOverDistinctAgg:having_select");
        state.RecordKernelLaunch(1ULL);
        if (!surv) return MakeEmptyTableFromSchema(hf.output_types, hf.output_bindings, state.device_id);
        if (surv < tbl.row_count) tbl = GatherTable(tbl, d_ids.As<int32_t>(), surv, false, state.device_id);
    }
    if (hf.projection_map.empty()) { tbl.bindings = hf.output_bindings; return tbl; }
    DeviceTable mapped; mapped.row_count = tbl.row_count; mapped.device_id = state.device_id; mapped.bindings = hf.output_bindings;
    mapped.columns.reserve(hf.projection_map.size());
    for (size_t i = 0u; i < hf.projection_map.size(); ++i) mapped.columns.push_back(ShareColumn(tbl.columns[hf.projection_map[i]]));
    return mapped;
}

inline bool TryExecuteWeightedChunkedMadOnInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                                const DeviceTable &input, const GroupedAggExecOptions *override_opts,
                                                DeviceTable &out_table) {
    if (input.has_filter_bitmask || input.row_count < 4096ULL || agg_node.has_grouping_sets ||
        agg_node.groups.empty() || agg_node.groups.size() >= TENZZA_AGG_MAX_KEYS || agg_node.expressions.size() != 1u || !agg_node.expressions[0] ||
        agg_node.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
    const auto &ba = agg_node.expressions[0]->Cast<BoundAggregateExpression>();
    if (CanonicalFuncName(ba) != "mad" || ba.IsDistinct() || ba.filter || ba.children.size() != 1u || !ba.children[0] ||
        ba.return_type.id() != LogicalTypeId::DOUBLE || !ba.children[0]->return_type.IsNumeric() ||
        ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL) return false;
    const size_t K = agg_node.groups.size();
    ExecNode pagg, magg; pagg.kind = magg.kind = ExecNodeKind::AGGREGATE;
    for (size_t k = 0u; k < K; ++k) {
        const LogicalType &kt = (k < agg_node.output_types.size()) ? agg_node.output_types[k] : agg_node.groups[k]->return_type;
        pagg.groups.push_back(agg_node.groups[k]->Copy()); magg.groups.push_back(make_uniq<BoundReferenceExpression>(kt, k));
        pagg.output_types.push_back(kt); magg.output_types.push_back(kt);
        pagg.output_bindings.push_back(ColumnBinding(0, k)); magg.output_bindings.push_back(ColumnBinding(0, k));
    }
    const LogicalType vt = ba.children[0]->return_type;
    pagg.groups.push_back(ba.children[0]->Copy()); magg.groups.push_back(make_uniq<BoundReferenceExpression>(vt, K));
    pagg.output_types.push_back(vt); magg.output_types.push_back(vt);
    pagg.output_bindings.push_back(ColumnBinding(0, K)); magg.output_bindings.push_back(ColumnBinding(0, K));
    unique_ptr<Expression> pce = ba.Copy(); auto &pc = pce->Cast<BoundAggregateExpression>();
    pc.function.name = "count_star"; pc.children.clear(); pc.return_type = LogicalType::BIGINT; pc.filter.reset(); pc.order_bys.reset();
    pagg.expressions.push_back(std::move(pce)); pagg.output_types.push_back(LogicalType::BIGINT); pagg.output_bindings.push_back(ColumnBinding(0, K + 1u));
    unique_ptr<Expression> mse = pagg.expressions[0]->Copy(); auto &ms = mse->Cast<BoundAggregateExpression>();
    ms.function.name = "sum"; ms.children.push_back(make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, K + 1u)); ms.return_type = LogicalType::HUGEINT;
    magg.expressions.push_back(std::move(mse)); magg.output_types.push_back(LogicalType::HUGEINT); magg.output_bindings.push_back(ColumnBinding(0, K + 1u));
    std::vector<uint8_t> used_cols(input.columns.size(), 0u); CollectAggExprUsedCols(agg_node, input, true, used_cols);
    ScopedStoreRefPinGuard pin_g(input, used_cols); ScopedSuppressDagCseGuard no_cse_g(state);
    std::vector<DeviceTable> acc;
    auto compact_acc = [&]() -> bool {
        if (acc.size() < 2u) return true;
        DeviceTable cat = ConcatDeviceTablesOnGpu(state, acc, pagg.output_types, pagg.output_bindings); acc.clear();
        DeviceTable m = agg_sink_detail::ExecuteAggregateNodeOnTableAtDepth(state, magg, std::move(cat), 1);
        m.columns[K + 1u] = CastColumnOnGpu(state, m.columns[K + 1u], LogicalType::BIGINT); m.bindings = pagg.output_bindings;
        if (m.row_count > 262144ULL) return false;
        if (m.row_count > 0ULL) acc.push_back(std::move(m));
        return true;
    };
    for (uint64_t pos = 0ULL; pos < input.row_count; pos += 2097152ULL) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceTable ch = SliceTable(input, pos, std::min<uint64_t>(2097152ULL, input.row_count - pos), state.device_id);
        DeviceTable pt = agg_sink_detail::ExecuteAggregateNodeOnTableAtDepth(state, pagg, std::move(ch), 1);
        if (pt.row_count > 262144ULL) return false;
        if (pt.row_count > 0ULL) acc.push_back(std::move(pt));
        if (acc.size() >= 8u && !compact_acc()) return false;
    }
    if (!compact_acc()) return false;
    if (acc.empty()) { out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id); return true; }
    DeviceTable merged = std::move(acc[0]); const uint64_t M = merged.row_count;
    std::vector<DeviceColumn> mkeys; mkeys.reserve(K);
    for (size_t k = 0u; k < K; ++k) mkeys.push_back(ShareColumn(merged.columns[k]));
    DeviceColumn gid_col; std::vector<DeviceColumn> out_keys; uint64_t ng = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, mkeys, M, gid_col, out_keys, ng) || !ng) return false;
    DeviceColumn vf = (merged.columns[K].dtype == TENZZA_DTYPE_F64) ? ShareColumn(merged.columns[K]) : CastColumnOnGpu(state, merged.columns[K], LogicalType::DOUBLE);
    DeviceColumn cf = (merged.columns[K + 1u].dtype == TENZZA_DTYPE_I64) ? ShareColumn(merged.columns[K + 1u]) : CastColumnOnGpu(state, merged.columns[K + 1u], LogicalType::BIGINT);
    gpu_micro::EnsureFlatIfRef(gid_col, state.device_id); gpu_micro::EnsureFlatIfRef(vf, state.device_id); gpu_micro::EnsureFlatIfRef(cf, state.device_id);
    std::vector<int64_t> hgid(M), hcnt(M); std::vector<double> hval(M); std::vector<uint64_t> hv;
    gid_col.data.CopyToHost(hgid.data(), M * sizeof(int64_t)); vf.data.CopyToHost(hval.data(), M * sizeof(double)); cf.data.CopyToHost(hcnt.data(), M * sizeof(int64_t));
    const bool vn = vf.has_nulls && !vf.valid_bits.Empty();
    if (vn) { hv.resize(BitmaskWordCount(M), 0ULL); vf.valid_bits.CopyToHost(hv.data(), hv.size() * sizeof(uint64_t)); }
    std::vector<std::vector<std::pair<double, uint64_t>>> by_g(ng); std::vector<uint64_t> gtot(ng, 0ULL);
    for (uint64_t i = 0ULL; i < M; ++i) {
        if (vn && (((hv[i >> 6u] >> (i & 63u)) & 1ULL) == 0ULL)) continue;
        if (!std::isfinite(hval[i])) return false;
        const uint64_t g = static_cast<uint64_t>(hgid[i]); const uint64_t c = static_cast<uint64_t>(hcnt[i]);
        if (g < ng && c > 0ULL) { by_g[g].push_back(std::make_pair(hval[i], c)); gtot[g] += c; }
    }
    auto wmed = [](std::vector<std::pair<double, uint64_t>> &v, uint64_t tot) -> double {
        std::sort(v.begin(), v.end()); const uint64_t lo = (tot - 1ULL) >> 1u, hi = tot >> 1u;
        uint64_t acc_c = 0ULL; double vlo = 0.0, vhi = 0.0;
        for (size_t i = 0u; i < v.size(); ++i) {
            const uint64_t nxt = acc_c + v[i].second;
            if (lo >= acc_c && lo < nxt) vlo = v[i].first;
            if (hi >= acc_c && hi < nxt) { vhi = v[i].first; break; }
            acc_c = nxt;
        }
        return (lo == hi) ? vlo : (0.5 * vlo + 0.5 * vhi);
    };
    const uint64_t ow = BitmaskWordCount(ng); std::vector<double> hout(ng, 0.0); std::vector<uint64_t> ov(ow, 0ULL); bool any_null = false;
    for (uint64_t g = 0ULL; g < ng; ++g) {
        if (!gtot[g]) { any_null = true; continue; }
        const double m1 = wmed(by_g[g], gtot[g]);
        for (size_t i = 0u; i < by_g[g].size(); ++i) by_g[g][i].first = std::fabs(by_g[g][i].first - m1);
        hout[g] = wmed(by_g[g], gtot[g]); ov[g >> 6u] |= (1ULL << (g & 63u));
    }
    DeviceColumn mad_col = AllocateDeviceColumn(LogicalType::DOUBLE, TENZZA_DTYPE_F64, ng, 0ULL, any_null, state.device_id);
    mad_col.data.CopyFromHost(hout.data(), ng * sizeof(double));
    if (any_null) mad_col.valid_bits.CopyFromHost(ov.data(), ow * sizeof(uint64_t));
    mad_col.row_count = ng; mad_col.has_nulls = any_null;
    out_table = DeviceTable(); out_table.row_count = ng; out_table.device_id = state.device_id; out_table.bindings = agg_node.output_bindings;
    for (size_t k = 0u; k < K; ++k) out_table.columns.push_back((k < agg_node.output_types.size() && out_keys[k].logical_type != agg_node.output_types[k]) ? CastColumnOnGpu(state, out_keys[k], agg_node.output_types[k]) : std::move(out_keys[k]));
    out_table.columns.push_back(std::move(mad_col));
    if (override_opts && override_opts->has_limit) out_table = ApplyDeferredDictTopKOnGpu(state, std::move(out_table), agg_node, *override_opts, K, 1u);
    state.RecordVariant("agg.mad_gpu", "grouped_agg_ext"); return true;
}

// Hash-partitioned grouped DISTINCT aggregate over an already-evaluated `input`:
// partitions by `hash(group_keys) % P` (`P in {4, 8, 16, 32}`) in bounded 2M-row hash chunks.
template <typename ExecAggSliceFn>
inline bool TryExecutePartitionedDistinctAggOnInput(
    ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &input,
    const GroupedAggExecOptions *override_opts, ExecAggSliceFn exec_slice_fn,
    DeviceTable &out_table, int partition_depth = 0) {
    if (partition_depth > 0 || !state.forced_variant.empty() || agg_node.groups.size() > 32u ||
        agg_node.has_grouping_sets || (!AggNodeHasDistinctExpr(agg_node) && !AggNodeHasHeavyCustomAgg(agg_node))) {
        return false;
    }
    const uint64_t eff_rows =
        (input.has_filter_bitmask && input.has_filter_surviving_count &&
         input.filter_surviving_count <= input.row_count)
            ? input.filter_surviving_count
            : input.row_count;
    if (agg_node.groups.empty()) {
        if (eff_rows <= 4000000ULL) return false;
        const bool is_t1 = agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan);
        const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
        bool any_vx = false, any_v = false;
        for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
            if (!agg_node.expressions[a]) continue;
            if (ExprHasComputedVarcharTransform(*agg_node.expressions[a], false, is_t1)) any_vx = true;
            if (ExprTouchesVarcharLocal(*agg_node.expressions[a])) any_v = true;
        }
        const bool tight_for_rows =
            hr != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
            hr < plan::MemoryBoundedPolicy::kTightHeadroom7GiB &&
            (eff_rows > 16000000ULL ||
             (eff_rows <= (std::numeric_limits<uint64_t>::max() / 256ULL) && eff_rows * 256ULL > hr));
        if (!any_vx && !(any_v && tight_for_rows)) return false;
        std::vector<const ExecNode *> no_projs;
        return TryExecuteChunkedVarcharAggregateOnBase(state, agg_node, no_projs, input, out_table);
    }
    if (eff_rows < 4096ULL ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan);
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_scratch = EstimateGroupedDistinctScratchBytes(agg_node, eff_rows, is_tier1, &state, &input, override_opts);
    bool any_agg_vx = false;
    for (size_t k = 0u; !any_agg_vx && k < agg_node.groups.size(); ++k)
        if (agg_node.groups[k] && ExprHasComputedVarcharTransform(*agg_node.groups[k], false, is_tier1)) any_agg_vx = true;
    for (size_t a = 0u; !any_agg_vx && a < agg_node.expressions.size(); ++a)
        if (agg_node.expressions[a] && ExprHasComputedVarcharTransform(*agg_node.expressions[a], false, is_tier1)) any_agg_vx = true;
    if (!any_agg_vx && (headroom == plan::MemoryBoundedPolicy::kHeadroomUnknown || est_scratch <= headroom)) return false;
    if (AggNodeHasHeavyCustomAgg(agg_node) && TryExecuteWeightedChunkedMadOnInput(state, agg_node, input, override_opts, out_table)) return true;

    std::vector<const Expression *> gexprs;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!CollectValidatedGroupKeyExprs(agg_node, gexprs) || !papi.library_loaded || !papi.select_nonzero) {
        return false;
    }

    const uint64_t eff_hr = (headroom == plan::MemoryBoundedPolicy::kHeadroomUnknown) ? (4ULL << 30) : headroom;
    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, eff_hr / 3ULL);
    const uint32_t num_parts = SnapPartitionCountPow2(static_cast<uint32_t>((est_scratch + safe_slice - 1ULL) / safe_slice), (eff_hr < (3ULL << 30)) ? 32u : 16u);
    RecordPartitionedWinAqe(state, agg_node, "HashGroupedGlobal", "PartitionedDistinct", eff_rows, num_parts);

    DeviceBuffer d_active_owned; const int32_t *d_active_ptr = nullptr; uint64_t active_n = input.row_count; bool active_empty = false;
    if (!ResolveActiveFilterRowsForPartition(state, input, "TryExecutePartitionedDistinctAgg:active_select", d_active_owned, d_active_ptr, active_n, active_empty)) return false;
    if (active_empty) { out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id); return true; }

    std::vector<uint8_t> used_cols(input.columns.size(), 0u), key_used(input.columns.size(), 0u);
    CollectAggExprUsedCols(agg_node, input, true, used_cols); CollectAggExprUsedCols(agg_node, input, false, key_used);
    ScopedStoreRefPinGuard pin_g(input, used_cols); ScopedSuppressDagCseGuard no_cse_g(state);
    bool any_distinct_v = false;
    for (size_t a = 0u; !any_distinct_v && a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() && ExprTouchesVarcharLocal(ba)) any_distinct_v = true;
    }
    std::vector<const ExecNode *> no_projs; std::vector<std::vector<uint8_t>> no_needed; DeviceColumn part_u8;
    if (!ComputeChunkedPartitionIdsFilteredOnGpu(state, input, no_projs, no_needed, key_used, gexprs, num_parts, active_n, d_active_ptr, "TryExecutePartitionedDistinctAgg:copy_pid", part_u8)) return false;

    const bool push_part_topk = (override_opts && override_opts->has_limit && override_opts->min_group_count <= 1ULL);
    const bool is_ordered_topk = push_part_topk && override_opts->order_by_agg_idx < agg_node.expressions.size();
    GroupedAggExecOptions part_topk_opts;
    uint64_t lim_target = 0ULL, lim_accum = 0ULL;
    if (push_part_topk) {
        part_topk_opts = *override_opts;
        lim_target = override_opts->limit_k + override_opts->offset_m;
        part_topk_opts.limit_k = lim_target;
        part_topk_opts.offset_m = 0ULL;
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
        DeviceTable p_res;
        const bool try_skew = (part_n > 4000000ULL &&
                               (any_agg_vx ||
                                (any_distinct_v && eff_hr < plan::MemoryBoundedPolicy::kTightHeadroom5GiB) ||
                                part_n > 16000000ULL));
        if (try_skew && TryExecuteSkewedDistinctSliceChunkedOnGpu(state, agg_node, no_projs, part_in, p_res)) {
            part_in = DeviceTable();
        } else {
            if (part_n == active_n) return false;
            p_res = exec_slice_fn(part_in);
            part_in = DeviceTable();
        }
        if (p_res.row_count == 0ULL) continue;
        if (is_ordered_topk && p_res.row_count > lim_target) {
            p_res = ApplyDeferredDictTopKOnGpu(state, std::move(p_res), agg_node, part_topk_opts,
                                               agg_node.groups.size(), agg_node.expressions.size());
        } else if (push_part_topk && !is_ordered_topk) {
            const uint64_t rem = (lim_target > lim_accum) ? (lim_target - lim_accum) : 0ULL;
            if (p_res.row_count > rem) p_res = SliceTable(p_res, 0ULL, rem, state.device_id);
            lim_accum += p_res.row_count;
            part_outs.push_back(std::move(p_res));
            if (lim_accum >= lim_target) break;
            continue;
        }
        if (p_res.row_count > 0ULL) part_outs.push_back(std::move(p_res));
    }

    if (part_outs.empty()) {
        RecordEmptyGroupedAggVariant(state, override_opts);
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable merged = (part_outs.size() == 1u)
                             ? std::move(part_outs[0])
                             : ConcatDeviceTablesOnGpu(state, part_outs, agg_node.output_types, agg_node.output_bindings);
    part_outs.clear();
    if (override_opts && override_opts->has_limit) {
        merged = ApplyDeferredDictTopKOnGpu(state, std::move(merged), agg_node, *override_opts,
                                            agg_node.groups.size(), agg_node.expressions.size());
    }
    out_table = std::move(merged);
    return true;
}

// Hash-partitioned `(TOP_N|LIMIT) -> [0..4 PROJ] -> [FILTER(HAVING)] -> [0..4 PROJ] -> AGGREGATE(GROUP BY ..., COUNT(DISTINCT ...))`:
// applies HAVING + keeps ONLY top `(limit_k + offset_m)` groups per partition slice `p = 0..P-1` before final merge.
inline bool TryExecutePartitionedTopNOverDistinctAgg(ExecRuntimeState &state, const ExecNode &topn_node,
                                                     DeviceTable &out_table, int partition_depth = 0) {
    const bool is_topn = (topn_node.kind == ExecNodeKind::TOP_N);
    const bool is_limit = (topn_node.kind == ExecNodeKind::LIMIT);
    if (partition_depth > 0 || !state.forced_variant.empty() ||
        (!is_topn && !is_limit) || !topn_node.has_limit || topn_node.limit_val < 0LL ||
        (topn_node.has_offset && topn_node.offset_val < 0LL) || (is_topn && topn_node.orders.empty()) ||
        topn_node.children.size() != 1u || !topn_node.children[0]) {
        return false;
    }
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);

    std::vector<const ExecNode *> upper_projs, lower_projs;
    const ExecNode *cur = nullptr;
    agg_sink_detail::PeelProjectionsBelow(topn_node, 4u, upper_projs, cur);
    const ExecNode *having_filter = nullptr;
    if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0]) {
        for (size_t fi = 0u; fi < cur->expressions.size(); ++fi) {
            if (!cur->expressions[fi]) continue;
            if (cur->expressions[fi]->IsVolatile() || cur->expressions[fi]->HasSubquery() ||
                ExprContainsErrorFunction(*cur->expressions[fi])) return false;
            CheckNonBinaryCollationOrThrow(*cur->expressions[fi]);
        }
        having_filter = cur;
        agg_sink_detail::PeelProjectionsBelow(*cur, 4u, lower_projs, cur);
    }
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
    bool has_agg_varchar_xform = false;
    for (size_t k = 0u; !has_agg_varchar_xform && k < agg_node.groups.size(); ++k)
        if (agg_node.groups[k] && ExprHasComputedVarcharTransform(*agg_node.groups[k], false, is_tier1)) has_agg_varchar_xform = true;
    for (size_t a = 0u; !has_agg_varchar_xform && a < agg_node.expressions.size(); ++a)
        if (agg_node.expressions[a] && ExprHasComputedVarcharTransform(*agg_node.expressions[a], false, is_tier1)) has_agg_varchar_xform = true;
    const bool has_any_varchar_xform = has_below_varchar_xform || has_agg_varchar_xform;

    if (!has_any_varchar_xform &&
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
    const uint64_t est_scratch = EstimateGroupedDistinctScratchBytes(agg_node, eff_rows, is_tier1, &state, below_projs.empty() ? &base_in : nullptr, nullptr);
    const bool tight_for_rows =
        post_hr != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
        post_hr < plan::MemoryBoundedPolicy::kTightHeadroom7GiB &&
        (eff_rows > 16000000ULL ||
         (eff_rows <= (std::numeric_limits<uint64_t>::max() / 256ULL) && eff_rows * 256ULL > post_hr));
    const bool need_part_for_vx =
        has_any_varchar_xform && eff_rows > 4000000ULL &&
        (is_tier1 || tight_for_rows ||
         (post_hr != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
          eff_rows <= (std::numeric_limits<uint64_t>::max() / 192ULL) &&
          eff_rows * 192ULL > post_hr));

    auto run_projs = [&](const std::vector<const ExecNode *> &ps, DeviceTable st) -> DeviceTable {
        for (size_t i = ps.size(); i > 0u; --i) {
            st = ExecuteProjectionNodeWithInput(state, *ps[i - 1u], std::move(st));
        }
        return st;
    };

    if (eff_rows < 4096ULL || (!need_part_for_vx && est_scratch <= post_hr) ||
        base_in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        DeviceTable stage = run_projs(below_projs, std::move(base_in));
        stage = agg_sink_detail::ExecuteAggregateNodeOnTableAtDepth(state, agg_node, std::move(stage),
                                                                    partition_depth + 1);
        stage = run_projs(lower_projs, std::move(stage));
        if (having_filter) stage = ApplyHavingFilterDist(state, *having_filter, std::move(stage));
        stage = run_projs(upper_projs, std::move(stage));
        if (is_topn) out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(stage));
        else { out_table = SliceTable(stage, off, lim, state.device_id); out_table.bindings = topn_node.output_bindings; }
        return true;
    }
    if (!papi.library_loaded || !papi.select_nonzero) return false;

    const uint64_t eff_hr = (post_hr == plan::MemoryBoundedPolicy::kHeadroomUnknown) ? (4ULL << 30) : post_hr;
    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, eff_hr / 3ULL);
    uint32_t raw_parts = std::max<uint32_t>(
        static_cast<uint32_t>((est_scratch + safe_slice - 1ULL) / safe_slice),
        plan::MemoryBoundedPolicy::ComputeTopNOverAggPartitions(eff_hr, !is_tier1));
    if (need_part_for_vx) {
        const uint64_t target_rows =
            (eff_hr < plan::MemoryBoundedPolicy::kTightHeadroom6GiB) ? 2500000ULL : 4000000ULL;
        raw_parts = std::max<uint32_t>(
            raw_parts, static_cast<uint32_t>((eff_rows + target_rows - 1ULL) / target_rows));
    }
    const uint32_t num_parts = SnapPartitionCountPow2(raw_parts, (eff_hr < (3ULL << 30)) ? 32u : 16u);
    RecordPartitionedWinAqe(state, agg_node, "TopNOverAgg", "PartitionedTopNDistinct", eff_rows, num_parts);

    DeviceBuffer d_active_owned; const int32_t *d_active_ptr = nullptr; uint64_t active_n = base_in.row_count; bool active_empty = false;
    if (!ResolveActiveFilterRowsForPartition(state, base_in, "TryExecutePartitionedTopNOverDistinctAgg:active_select", d_active_owned, d_active_ptr, active_n, active_empty)) return false;
    if (active_empty) { out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id); return true; }

    std::vector<uint8_t> used_cols(base_in.columns.size(), 0u), key_used(base_in.columns.size(), 0u);
    if (below_projs.empty()) { CollectAggExprUsedCols(agg_node, base_in, true, used_cols); CollectAggExprUsedCols(agg_node, base_in, false, key_used); }
    else if (below_projs.size() == 1u) { for (size_t i = 0u; i < below_projs[0]->expressions.size(); ++i) if (below_projs[0]->expressions[i]) fused_stage_op::CollectExprColRefs(base_in, *below_projs[0]->expressions[i], used_cols); }
    else std::fill(used_cols.begin(), used_cols.end(), 1u);
    ScopedStoreRefPinGuard pin_g(base_in, used_cols); ScopedSuppressDagCseGuard no_cse_g(state);
    bool any_distinct_v = false;
    for (size_t a = 0u; !any_distinct_v && a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() && ExprTouchesVarcharLocal(ba)) any_distinct_v = true;
    }

    std::vector<std::vector<uint8_t>> needed_below(below_projs.size());
    if (!below_projs.empty()) {
        for (size_t bp = 0u; bp < below_projs.size(); ++bp) needed_below[bp].assign(below_projs[bp]->expressions.size(), 0u);
        for (size_t k = 0u; k < agg_node.groups.size(); ++k) CollectNeededProjOutputsLocal(below_projs[0]->output_bindings, *agg_node.groups[k], needed_below[0]);
        for (size_t bp = 0u; bp + 1u < below_projs.size(); ++bp)
            for (size_t i = 0u; i < below_projs[bp]->expressions.size(); ++i)
                if (needed_below[bp][i] && below_projs[bp]->expressions[i]) CollectNeededProjOutputsLocal(below_projs[bp + 1u]->output_bindings, *below_projs[bp]->expressions[i], needed_below[bp + 1u]);
        for (size_t i = 0u; i < below_projs.back()->expressions.size(); ++i)
            if (needed_below.back()[i] && below_projs.back()->expressions[i]) fused_stage_op::CollectExprColRefs(base_in, *below_projs.back()->expressions[i], key_used);
    }
    DeviceColumn part_u8;
    if (!ComputeChunkedPartitionIdsFilteredOnGpu(state, base_in, below_projs, needed_below, key_used, gexprs, num_parts, active_n, d_active_ptr, "TryExecutePartitionedTopNOverDistinctAgg:copy_pid", part_u8)) return false;

    const ExecNode &in_schema = *topn_node.children[0];
    ExecNode part_topn;
    if (is_topn) {
        part_topn.kind = ExecNodeKind::TOP_N; part_topn.has_limit = true; part_topn.limit_val = static_cast<int64_t>(lim + off);
        part_topn.output_types = in_schema.output_types; part_topn.output_bindings = in_schema.output_bindings;
        part_topn.orders.reserve(topn_node.orders.size());
        for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
            ExecOrderSpec os; os.type = topn_node.orders[i].type; os.null_order = topn_node.orders[i].null_order;
            os.expression = topn_node.orders[i].expression ? topn_node.orders[i].expression->Copy() : nullptr;
            part_topn.orders.push_back(std::move(os));
        }
    }

    std::vector<DeviceTable> part_topks;
    part_topks.reserve(num_parts);
    const uint64_t lim_target = lim + off;
    uint64_t lim_accum = 0ULL;
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceTable part_in;
        uint64_t part_n = 0ULL;
        GatherDistinctPartitionSliceOnGpu(state, base_in, part_u8, p, active_n, d_active_ptr,
                                          d_active_owned, used_cols, part_in, part_n);
        if (part_n == 0ULL) continue;
        DeviceTable stage;
        const bool try_skew = (part_n > 4000000ULL &&
                               (has_any_varchar_xform ||
                                (any_distinct_v && eff_hr < plan::MemoryBoundedPolicy::kTightHeadroom5GiB) ||
                                part_n > 16000000ULL));
        if (try_skew && TryExecuteSkewedDistinctSliceChunkedOnGpu(state, agg_node, below_projs, part_in, stage)) {
            part_in = DeviceTable();
        } else {
            stage = run_projs(below_projs, std::move(part_in));
            stage = agg_sink_detail::ExecuteAggregateNodeOnTableAtDepth(state, agg_node, std::move(stage),
                                                                        partition_depth + 1);
        }
        if (stage.row_count == 0ULL) continue;
        stage = run_projs(lower_projs, std::move(stage));
        if (having_filter) {
            stage = ApplyHavingFilterDist(state, *having_filter, std::move(stage));
            if (stage.row_count == 0ULL) continue;
        }
        stage = run_projs(upper_projs, std::move(stage));
        if (is_topn) {
            DeviceTable ptop = ExecuteSortOrTopNNodeOnTable(state, part_topn, std::move(stage));
            if (ptop.row_count > 0ULL) part_topks.push_back(std::move(ptop));
        } else {
            const uint64_t rem = (lim_target > lim_accum) ? (lim_target - lim_accum) : 0ULL;
            if (stage.row_count > rem) stage = SliceTable(stage, 0ULL, rem, state.device_id);
            lim_accum += stage.row_count;
            part_topks.push_back(std::move(stage));
            if (lim_accum >= lim_target) break;
        }
    }

    if (part_topks.empty()) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable merged = (part_topks.size() == 1u)
                             ? std::move(part_topks[0])
                             : ConcatDeviceTablesOnGpu(state, part_topks, in_schema.output_types, in_schema.output_bindings);
    part_topks.clear();
    if (is_topn) {
        out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(merged));
    } else {
        out_table = SliceTable(merged, off, lim, state.device_id);
        out_table.bindings = topn_node.output_bindings;
    }
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
