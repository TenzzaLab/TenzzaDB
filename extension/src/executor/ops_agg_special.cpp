// SPDX-License-Identifier: Apache-2.0
// Fused conditional CASE aggregate input preparation and composite COUNT(DISTINCT) aggregation.
// Pure AST matching/demand analysis live in `planner/fd_strip_and_rewriters.{hpp,cpp}`.
// Strict -std=c++11; ZERO SC-08 violations (canonical function naming via CanonicalFuncName).

#include "executor/ops_internal.hpp"
#include "executor/operators/agg_sink.hpp"
#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "storage/tzdb_store.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace gpu_micro;

namespace ops_detail {

#ifdef TENZZA_PACKED_VARCHAR_130

bool PrepareFusedCondCaseAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                     DeviceTable &input_out, std::vector<DeviceColumn> &pre_eval_keys_out,
                                     std::vector<uint8_t> &has_pre_eval_key_out, bool &empty_result_out) {
    empty_result_out = false; pre_eval_keys_out.clear(); has_pre_eval_key_out.clear();
    if (!state.forced_variant.empty() || agg_node.groups.empty() ||
        agg_node.children.size() != 1u || !agg_node.children[0]) return false;

    std::vector<const ExecNode *> proj_chain;
    const ExecNode *extra_filter = nullptr, *scan_node = nullptr;
    StoreScanSource src;
    std::vector<StoreColSpec> scan_out_specs, final_out_specs;
    if (!TryPeelCondCaseScanChain(agg_node, proj_chain, extra_filter, scan_node) ||
        !ResolveStoreScanSource(state, *scan_node, src) || src.total_rows == 0ULL ||
        src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        !ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) return false;

    const vector<ColumnBinding> &final_bindings = extra_filter ? extra_filter->output_bindings : scan_node->output_bindings;
    if (extra_filter && !extra_filter->projection_map.empty()) {
        final_out_specs.reserve(extra_filter->projection_map.size());
        for (idx_t si : extra_filter->projection_map) { if (si >= scan_out_specs.size()) return false; final_out_specs.push_back(scan_out_specs[si]); }
    } else final_out_specs = scan_out_specs;
    if (final_out_specs.size() != final_bindings.size()) return false;

    std::vector<LogicalType> final_types; std::vector<uint8_t> final_is_vs;
    final_types.reserve(final_out_specs.size()); final_is_vs.reserve(final_out_specs.size());
    for (const auto &sp : final_out_specs) { final_types.push_back(sp.logical_type); final_is_vs.push_back((sp.is_varchar && !sp.is_row_id) ? 1u : 0u); }
    FusedCondCaseAggPlan cplan;
    if (!TryAnalyzeFusedCondCaseAggPlan(agg_node, proj_chain, final_bindings, final_types, final_is_vs, cplan)) return false;

    auto apply_projs = [&](DeviceTable &&ct) -> DeviceTable {
        for (size_t p = proj_chain.size(); p > 0u; --p) ct = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(ct));
        return std::move(ct);
    };
    const size_t num_keys = agg_node.groups.size();
    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false; DeviceBuffer d_surv_ids, direct_bm; uint64_t surviving = src.total_rows;
    if (!EvalStoreScanFiltersToSelection(state, src, *scan_node, extra_filter, scan_out_specs, resident_refs,
                                         has_sel, d_surv_ids, surviving, nullptr, false, false, true, &direct_bm, nullptr)) return false;
    if (has_sel && surviving == 0ULL) { empty_result_out = true; return true; }
    if (has_sel && !direct_bm.Empty() && surviving > src.total_rows / 4ULL && surviving > kMaxDirectRowIdsCompactVarcharRows) {
        std::vector<DeviceColumn> fcols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, nullptr, src.total_rows, resident_refs, fcols)) return false;
        DeviceTable ct; ct.row_count = src.total_rows; ct.device_id = state.device_id; ct.bindings = final_bindings;
        ct.columns = std::move(fcols); ct.filter_bitmask = std::move(direct_bm);
        ct.has_filter_bitmask = ct.has_filter_surviving_count = true; ct.filter_surviving_count = surviving;
        input_out = apply_projs(std::move(ct)); return true;
    }
    if (has_sel && d_surv_ids.Empty() && surviving > 0ULL) {
        if (direct_bm.Empty()) return false;
        d_surv_ids.Allocate(std::min<uint64_t>(surviving, src.total_rows) * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, direct_bm.As<uint64_t>(), src.total_rows,
                                                          d_surv_ids.As<uint32_t>(), &surviving, state.device_id), "FusedCondCaseAgg:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surviving == 0ULL) { empty_result_out = true; return true; }
        has_sel = (surviving < src.total_rows);
    }

    const uint64_t out_rows = has_sel ? surviving : src.total_rows;
    auto mat_specs = [&](const std::vector<StoreColSpec> &specs, std::vector<DeviceColumn> &cols_out) -> bool {
        try { return MaterializeSelectedStoreColsOnGpu(state, src, specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr, out_rows, resident_refs, cols_out, has_sel ? &d_surv_ids : nullptr); }
        catch (const OutOfRangeException &) { return false; }
    };
    auto finish_standard = [&]() -> bool {
        std::vector<DeviceColumn> fcols;
        if (!mat_specs(final_out_specs, fcols)) return false;
        DeviceTable ct; ct.row_count = out_rows; ct.device_id = state.device_id; ct.bindings = final_bindings; ct.columns = std::move(fcols);
        pre_eval_keys_out.clear(); has_pre_eval_key_out.clear(); input_out = apply_projs(std::move(ct)); return true;
    };

    std::vector<StoreColSpec> ensure_specs; std::unordered_set<uint32_t> seen_cidx;
    const uint64_t budget = EstimateCoordinatedStoreBudgetBytes(), cur_res = GetStoreResidentBytesSafe(src);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!cplan.case_specs[k].active) continue;
        const StoreColSpec &sp = final_out_specs[cplan.case_specs[k].src_slot];
        if (!seen_cidx.insert(sp.cidx).second || resident_refs.count(sp.cidx)) continue;
        const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u}; TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(src.store->has_col(key), true, sk))
            resident_refs[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true, state.device_id);
        else {
            uint64_t est = 0ULL;
            if (has_sel && src.tz && ShouldSelectiveFetchColdTzdbCol(src, sp, out_rows, cur_res, budget, est)) return finish_standard();
            ensure_specs.push_back(sp);
        }
    }
    if (!ensure_specs.empty() && !EnsureStoreBaseColumnRefs(state, src, ensure_specs, resident_refs)) return finish_standard();
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!cplan.case_specs[k].active) continue;
        auto rit = resident_refs.find(final_out_specs[cplan.case_specs[k].src_slot].cidx);
        if (rit == resident_refs.end() || !rit->second.IsStoreRef() || rit->second.dtype != TENZZA_DTYPE_VARCHAR) return finish_standard();
    }

    std::vector<StoreColSpec> dspecs; std::vector<size_t> dslots; std::vector<DeviceColumn> dcols;
    for (size_t s = 0u; s < final_out_specs.size(); ++s) if (cplan.direct_needed[s]) { dspecs.push_back(final_out_specs[s]); dslots.push_back(s); }
    if (!mat_specs(dspecs, dcols)) return finish_standard();

    auto make_stub = [&](const LogicalType &lt, TenzzaDType dt, uint64_t rows) {
        DeviceColumn c; c.logical_type = lt; c.dtype = dt; c.row_count = rows; c.device_id = state.device_id; return c;
    };
    DeviceTable ct; ct.row_count = out_rows; ct.device_id = state.device_id; ct.bindings = final_bindings;
    ct.columns.reserve(final_out_specs.size());
    for (const auto &sp : final_out_specs) ct.columns.push_back(make_stub(sp.logical_type, sp.dtype, out_rows));
    for (size_t j = 0u; j < dslots.size(); ++j) ct.columns[dslots[j]] = std::move(dcols[j]);

    for (size_t p = proj_chain.size(); p > 0u; --p) {
        const ExecNode &pn = *proj_chain[p - 1u]; const auto &pneed = cplan.proj_needed[p - 1u];
        DeviceTable nt; nt.row_count = ct.row_count; nt.device_id = state.device_id; nt.bindings = pn.output_bindings;
        nt.columns.reserve(pn.expressions.size());
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse;
        for (size_t s = 0u; s < pn.expressions.size(); ++s) {
            const Expression &e = *pn.expressions[s];
            if (!pneed[s]) { TenzzaDType dt = TENZZA_DTYPE_I64; TryMapLogicalTypeToBridgeDType(e.return_type, dt); nt.columns.push_back(make_stub(e.return_type, dt, ct.row_count)); continue; }
            const bool cse_ok = IsExprEligibleForCse(e);
            if (cse_ok) { auto cit = cse.find(&e); if (cit != cse.end()) { nt.columns.push_back(ShareColumn(nt.columns[cit->second])); continue; } }
            idx_t ci = 0; bool shared = false;
            if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = e.Cast<BoundColumnRefExpression>();
                shared = ct.FindColumnByBinding(cr.binding, ci) && ci < ct.columns.size() && ct.columns[ci].logical_type == cr.return_type;
            } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                ci = e.Cast<BoundReferenceExpression>().index;
                shared = ci < ct.columns.size() && ct.columns[ci].logical_type == e.return_type;
            }
            const size_t oi = nt.columns.size();
            if (shared) { DeviceColumn sh = ShareColumn(ct.columns[ci]); sh.logical_type = e.return_type; nt.columns.push_back(std::move(sh)); }
            else nt.columns.push_back(EvaluateExprOnGpu(state, ct, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) cse[&e] = oi;
        }
        ct = std::move(nt);
    }

    DeviceColumn base_rids = has_sel ? WrapI32Buf(d_surv_ids.Share(), out_rows, state.device_id) : MakeArangeI32(state, out_rows);
    auto is_all_valid = [&](const StoreColSpec &sp, const DeviceColumn &ref_col) -> bool {
        if (!ref_col.has_nulls) return true;
        if (!src.tz || sp.cidx >= src.tz->num_cols()) return false;
        for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
            const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, rg);
            if (cd.row_count > 0u && (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.null_count != 0ULL)) return false;
        }
        return true;
    };

    pre_eval_keys_out.resize(num_keys); has_pre_eval_key_out.assign(num_keys, 0u);
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> key_cse;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!cplan.case_specs[k].active) continue;
        const Expression &ke = *agg_node.groups[k]; const bool cse_ok = IsExprEligibleForCse(ke);
        if (cse_ok) { auto cit = key_cse.find(&ke); if (cit != key_cse.end()) { pre_eval_keys_out[k] = ShareColumn(pre_eval_keys_out[cit->second]); has_pre_eval_key_out[k] = 1u; continue; } }
        const CondCaseKeyMatch &fc = cplan.case_specs[k];
        DeviceColumn cond = EvaluateExprOnGpu(state, ct, *fc.when_expr, ExprLoweringSite::GROUP_BY_KEY);
        if (cond.IsStoreRef()) EnsureFlatOnGpu(cond, state.device_id);
        if (cond.dtype != TENZZA_DTYPE_BOOL) cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);

        GpuProg idx_p; const uint8_t r_id = idx_p.In(base_rids), r_c = idx_p.In(cond), r_neg1 = idx_p.I32(-1);
        DeviceColumn gidx = idx_p.Run(state, idx_p.Sel(r_c, fc.col_on_then ? r_id : r_neg1, fc.col_on_then ? r_neg1 : r_id, TENZZA_DTYPE_I32),
                                      TENZZA_DTYPE_I32, LogicalType::INTEGER);
        const StoreColSpec &src_sp = final_out_specs[fc.src_slot]; const DeviceColumn &store_ref = resident_refs[src_sp.cidx];
        DeviceColumn res;
        try { res = GatherColumn(store_ref, gidx.data.As<int32_t>(), out_rows, true, state.device_id); }
        catch (const OutOfRangeException &) { return finish_standard(); }
        state.RecordKernelLaunch(1ULL); res.logical_type = ke.return_type;
        if (!fc.lit_is_null) {
            if (res.IsIndexedStoreRef()) EnsureFlatOnGpu(res, state.device_id);
            if (is_all_valid(src_sp, store_ref)) { res.has_nulls = false; res.valid_bits.Reset(); }
            else if (res.has_nulls && !res.valid_bits.Empty()) UnionValidBitmaskForCondEmptyStrOnGpu(state, res, cond, fc.col_on_then);
        }
        pre_eval_keys_out[k] = std::move(res); has_pre_eval_key_out[k] = 1u;
        if (cse_ok) key_cse[&ke] = k;
    }
    input_out = std::move(ct); return true;
}
#endif // TENZZA_PACKED_VARCHAR_130

namespace {
void BuildEmptyCompositeAggResult(const ExecNode &node, size_t num_keys, size_t num_aggs, int32_t dev, DeviceTable &out) {
    if (num_keys > 0u) { out = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, dev); return; }
    out = DeviceTable(); out.row_count = 1ULL; out.device_id = dev; out.bindings = node.output_bindings; out.columns.reserve(num_aggs);
    for (size_t a = 0u; a < num_aggs; ++a) {
        const std::string lname = CanonicalFuncName(node.expressions[a]->Cast<BoundAggregateExpression>());
        out.columns.push_back((lname == "count" || lname == "count_star")
                                  ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), node.output_types[a], 1ULL, dev)
                                  : MakeAllNullColumnOnGpu(node.output_types[a], 1ULL, dev));
    }
}
uint64_t ComputeCompositeDistinctNdv(ExecRuntimeState &state, const ExecNode *child, const std::vector<const Expression *> &fields, uint64_t rows, uint64_t floor_ndv) {
    uint64_t ndv = std::max<uint64_t>(EstimateKeyExprsNdv(state, child, fields, rows, 0ULL), floor_ndv);
    return (rows >= 1048576ULL && fields.size() >= 2u && (ndv == 0ULL || ndv > 1024ULL)) ? std::max<uint64_t>(ndv, rows / 4ULL) : ndv;
}
std::vector<TenzzaAggKeySpec> MakeSeqKeySpecs(size_t n) {
    std::vector<TenzzaAggKeySpec> ks(n);
    for (size_t i = 0u; i < n; ++i) { ks[i] = TenzzaAggKeySpec{}; ks[i].col_idx = static_cast<uint32_t>(i); }
    return ks;
}
uint64_t EffectiveSurvivingRows(const DeviceTable &t) {
    return (t.has_filter_bitmask && t.has_filter_surviving_count && t.filter_surviving_count <= t.row_count) ? t.filter_surviving_count : t.row_count;
}
} // namespace

bool ExecuteCompositeCountDistinctAgg(ExecRuntimeState &state, const ExecNode &node,
                                         const DeviceTable *precomputed_input_or_null,
                                         const GroupedAggExecOptions *override_opts, DeviceTable &out_table) {
    CompositeCountDistinctPlan cp;
    if (node.expressions.empty() || node.has_grouping_sets || override_opts || !state.forced_variant.empty() ||
        !TryMatchCompositeCountDistinctAggPlan(node, precomputed_input_or_null != nullptr, cp)) return false;

    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size(), M = cp.comp_fields.size();
    DeviceTable base_in, agg_in;
    if (cp.comp_via_proj && cp.peeled_proj) {
        base_in = ExecuteExecNode(state, *cp.peeled_proj->children[0]); EnsureHostTableUploadedToGpu(state, base_in);
        agg_in.row_count = base_in.row_count; agg_in.device_id = state.device_id; agg_in.bindings = cp.peeled_proj->output_bindings;
        ShareFilterBitmaskMeta(base_in, agg_in); agg_in.columns.resize(cp.peeled_proj->expressions.size());
        for (size_t s = 0u; s < cp.peeled_proj->expressions.size(); ++s)
            if (cp.peeled_proj->expressions[s] && cp.peeled_proj->expressions[s]->return_type.id() != LogicalTypeId::STRUCT)
                agg_in.columns[s] = EvaluateExprOnGpu(state, base_in, *cp.peeled_proj->expressions[s], ExprLoweringSite::PROJECTION);
    } else if (precomputed_input_or_null) { agg_in = ShareTable(*precomputed_input_or_null); base_in = ShareTable(agg_in); }
    else { agg_in = ExecuteExecNode(state, *node.children[0]); EnsureHostTableUploadedToGpu(state, agg_in); base_in = ShareTable(agg_in); }
    if (agg_in.row_count == 0ULL) { BuildEmptyCompositeAggResult(node, num_keys, num_aggs, state.device_id, out_table); return true; }

    const DeviceTable &fsrc = cp.comp_via_proj ? base_in : agg_in;
    const ExecNode *fchild = (cp.comp_via_proj && cp.peeled_proj) ? cp.peeled_proj->children[0].get()
                           : ((!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr);

    if (num_keys == 0u && num_aggs == 1u) {
        DeviceTable work; work.row_count = fsrc.row_count; work.device_id = state.device_id; ShareFilterBitmaskMeta(fsrc, work);
        if (cp.comp_filter) {
            DeviceColumn fb = EvaluateExprOnGpu(state, agg_in, *cp.comp_filter, ExprLoweringSite::AGG_INPUT);
            if (fb.dtype != TENZZA_DTYPE_BOOL) fb = CastColumnOnGpu(state, fb, LogicalType::BOOLEAN);
            DeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(fb, state.device_id);
            work.filter_bitmask = (work.has_filter_bitmask && !work.filter_bitmask.Empty())
                ? IntersectBitmasksOnGpu(work.filter_bitmask, fbits, work.row_count, state.device_id) : std::move(fbits);
            work.has_filter_bitmask = true; work.has_filter_surviving_count = false;
        }
        work.columns.reserve(M);
        for (size_t i = 0u; i < M; ++i)
            work.columns.push_back(MakeTemporalComparisonKey(state, EvaluateExprOnGpu(state, fsrc, *cp.comp_fields[i], ExprLoweringSite::GROUP_BY_KEY)));
        std::vector<TenzzaAggSpec> aspecs(1u); aspecs[0] = TenzzaAggSpec{}; aspecs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        GroupedAggExecOptions opts; opts.estimated_ndv = ComputeCompositeDistinctNdv(state, fchild, cp.comp_fields, EffectiveSurvivingRows(work), 0ULL);
        DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc res{};
        RunGroupedAggWithRetry(state, work, MakeSeqKeySpecs(M), aspecs, {LogicalType::BIGINT}, {TENZZA_DTYPE_I64}, {0ULL},
                               TENZZA_AGG_VARIANT_AUTO, false, &opts, d_rep, ok, oa, res);
        out_table = DeviceTable(); out_table.row_count = 1ULL; out_table.device_id = state.device_id; out_table.bindings = node.output_bindings;
        out_table.columns.push_back(MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(res.out_num_groups)), node.output_types[0], 1ULL, state.device_id));
        return true;
    }

    std::vector<DeviceColumn> efields; efields.reserve(M);
    for (size_t i = 0u; i < M; ++i)
        efields.push_back(MakeTemporalComparisonKey(state, EvaluateExprOnGpu(state, fsrc, *cp.comp_fields[i], ExprLoweringSite::GROUP_BY_KEY)));
    if (!cp.comp_via_proj && M == 2u) { DeviceColumn packed; if (PackTwoFieldStructToU64OnGpu(state, efields[0], efields[1], packed)) return false; }

    DeviceTable s1; s1.row_count = agg_in.row_count; s1.device_id = state.device_id; ShareFilterBitmaskMeta(agg_in, s1);
    s1.columns.reserve(num_keys + M + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) s1.columns.push_back(MakeTemporalComparisonKey(state, EvaluateExprOnGpu(state, agg_in, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY)));
    for (size_t i = 0u; i < M; ++i) s1.columns.push_back(std::move(efields[i]));

    std::vector<TenzzaAggSpec> s1_as; std::vector<LogicalType> s1_at; std::vector<TenzzaDType> s1_adt; std::vector<uint64_t> s1_vc;
    std::vector<size_t> sib_to_s1(num_aggs, 0u);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (a == cp.comp_idx) continue;
        const CompositeSiblingAggSpec &sp = cp.sibling_specs[a];
        TenzzaAggSpec as{}; as.agg_op = sp.s1_op; uint64_t vc = 0ULL;
        if (sp.has_value_child) {
            const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
            DeviceColumn vcol = EvaluateExprOnGpu(state, agg_in, *agg.children[0], ExprLoweringSite::AGG_INPUT);
            if (sp.cast_decimal_to_f64 && vcol.logical_type.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(vcol.logical_type) > 0u)
                vcol = CastColumnOnGpu(state, vcol, LogicalType::DOUBLE);
            if (sp.s1_dtype == TENZZA_DTYPE_VARCHAR) vc = vcol.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vcol.byte_count);
            as.value_col_idx = static_cast<uint32_t>(s1.columns.size()); s1.columns.push_back(std::move(vcol));
        }
        sib_to_s1[a] = s1_as.size(); s1_as.push_back(as); s1_at.push_back(sp.s1_type); s1_adt.push_back(sp.s1_dtype); s1_vc.push_back(vc);
    }
    if (s1_as.empty()) { TenzzaAggSpec d{}; d.agg_op = TENZZA_AGG_OP_COUNT_STAR; s1_as.push_back(d); s1_at.push_back(LogicalType::BIGINT); s1_adt.push_back(TENZZA_DTYPE_I64); s1_vc.push_back(0ULL); }

    const uint64_t s1_rows = EffectiveSurvivingRows(s1);
    GroupedAggExecOptions s1_opts; s1_opts.estimated_ndv = ComputeCompositeDistinctNdv(state, fchild, cp.comp_fields, s1_rows, (num_keys > 0u) ? EstimateGroupedAggNdv(state, node, s1_rows) : 1ULL);
    DeviceBuffer s1_rep, s2_rep; std::vector<DeviceColumn> s1_ok, s1_oa, s2_ok, s2_oa; TenzzaAggResultDesc s1_res{}, s2_res{};
    RunGroupedAggWithRetry(state, s1, MakeSeqKeySpecs(num_keys + M), s1_as, s1_at, s1_adt, s1_vc, TENZZA_AGG_VARIANT_AUTO, num_keys > 0u, &s1_opts, s1_rep, s1_ok, s1_oa, s1_res);
    const uint64_t s1_groups = s1_res.out_num_groups;
    if (s1_groups == 0ULL) { BuildEmptyCompositeAggResult(node, num_keys, num_aggs, state.device_id, out_table); return true; }

    DeviceTable s2; s2.row_count = s1_groups; s2.device_id = state.device_id;
    for (size_t k = 0u; k < num_keys; ++k) s2.columns.push_back(std::move(s1_ok[k]));
    const size_t s2_base = s2.columns.size();
    for (size_t i = 0u; i < s1_oa.size(); ++i) s2.columns.push_back(std::move(s1_oa[i]));
    std::vector<TenzzaAggSpec> s2_as(num_aggs); std::vector<LogicalType> s2_at(num_aggs);
    std::vector<TenzzaDType> s2_adt(num_aggs); std::vector<uint64_t> s2_vc(num_aggs, 0ULL);
    for (size_t a = 0u; a < num_aggs; ++a) {
        s2_as[a] = TenzzaAggSpec{};
        if (a == cp.comp_idx) { s2_as[a].agg_op = TENZZA_AGG_OP_COUNT_STAR; s2_at[a] = LogicalType::BIGINT; s2_adt[a] = TENZZA_DTYPE_I64; }
        else {
            const CompositeSiblingAggSpec &sp = cp.sibling_specs[a]; const size_t si = sib_to_s1[a];
            s2_as[a].agg_op = sp.s2_op; s2_as[a].value_col_idx = static_cast<uint32_t>(s2_base + si);
            s2_at[a] = sp.s2_type; s2_adt[a] = sp.s2_dtype;
            if (sp.s2_dtype == TENZZA_DTYPE_VARCHAR) s2_vc[a] = std::max<uint64_t>(16ULL, s2.columns[s2_base + si].byte_count);
        }
    }
    GroupedAggExecOptions s2_opts; s2_opts.estimated_ndv = std::min<uint64_t>(s1_groups, EstimateGroupedAggNdv(state, node, s1_groups));
    RunGroupedAggWithRetry(state, s2, MakeSeqKeySpecs(num_keys), s2_as, s2_at, s2_adt, s2_vc, TENZZA_AGG_VARIANT_AUTO, true, &s2_opts, s2_rep, s2_ok, s2_oa, s2_res);

    out_table = DeviceTable(); out_table.row_count = s2_res.out_num_groups; out_table.device_id = state.device_id;
    out_table.bindings = node.output_bindings; out_table.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        DeviceColumn kc = std::move(s2_ok[k]);
        if (k < node.output_types.size() && kc.logical_type != node.output_types[k]) kc = CastColumnOnGpu(state, kc, node.output_types[k]);
        out_table.columns.push_back(std::move(kc));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        DeviceColumn ac = std::move(s2_oa[a]); const LogicalType &tt = node.output_types[num_keys + a];
        TenzzaDType tdt = ac.dtype; TryMapLogicalTypeToBridgeDType(tt, tdt);
        out_table.columns.push_back(ac.dtype != tdt ? CastColumnOnGpu(state, ac, tt) : (ac.logical_type = tt, std::move(ac)));
    }
    return true;
}

// Thin GPU executor for Functional-Dependency & Constant Group-Key Stripping;
// consumes the plan-time pre-built `PrebuiltFdStrippedAggPlan` attached onto
// `PhysicalNodePlan` by `planner/gpu_post_optimizer.cpp` (zero runtime AST probing).
bool ExecuteAggregateWithStrippedGroupKeys(ExecRuntimeState &state, const ExecNode &node,
                                           const GroupedAggExecOptions *override_opts,
                                           CapturedAggWorkTable *captured_work_out,
                                           DeviceTable &out_table) {
    const bool pruned = (override_opts && (override_opts->has_limit || override_opts->min_group_count > 1ULL));
    const std::shared_ptr<const PrebuiltFdStrippedAggPlan> fd_bundle =
        GetPrebuiltFdStrippedAggPlan(node.phys_plan);
    const FdStrippedAggPlan *plan =
        fd_bundle ? (pruned ? fd_bundle->pruned.get() : fd_bundle->unpruned.get()) : nullptr;
    if (plan == nullptr) return false;

    DeviceTable reduced_out = ExecuteAggregateNodeImpl(state, plan->reduced_agg, override_opts, nullptr);
    if (captured_work_out) captured_work_out->valid = false;
    const uint64_t g_rows = reduced_out.row_count;
    if (g_rows == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        return true;
    }

    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();
    const idx_t kDummy = std::numeric_limits<idx_t>::max();
    DeviceTable eval_tbl;
    eval_tbl.row_count = g_rows;
    eval_tbl.device_id = state.device_id;
    std::unordered_map<idx_t, idx_t> ref_to_slot;
    for (size_t i = 0u; i < plan->kept_orig_indices.size(); ++i) {
        const size_t ok = plan->kept_orig_indices[i];
        if (!plan->is_canonical_bare[ok]) continue;
        const Expression &ek = *plan->resolved_keys[ok];
        if (ek.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            eval_tbl.bindings.push_back(ek.Cast<BoundColumnRefExpression>().binding);
            eval_tbl.columns.push_back(ShareColumn(reduced_out.columns[i]));
        } else if (ek.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t slot = static_cast<idx_t>(eval_tbl.columns.size());
            ref_to_slot[ek.Cast<BoundReferenceExpression>().index] = slot;
            eval_tbl.bindings.push_back(ColumnBinding(kDummy, slot));
            eval_tbl.columns.push_back(ShareColumn(reduced_out.columns[i]));
        }
    }
    if (eval_tbl.columns.empty() && !reduced_out.columns.empty()) {
        eval_tbl.bindings.push_back(ColumnBinding(kDummy, 0u));
        eval_tbl.columns.push_back(ShareColumn(reduced_out.columns[0]));
    }

    DeviceTable out;
    out.row_count = g_rows;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (plan->strip_kinds[k] == FdStripKeyKind::KEEP_KEY) {
            out.columns.push_back(std::move(reduced_out.columns[plan->orig_k_to_kept_pos[k]]));
            continue;
        }
        const Expression &ek = *plan->resolved_keys[k];
        DeviceColumn scol;
        if (ek.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            scol = MakeConstantColumnOnGpu(ek.Cast<BoundConstantExpression>().value,
                                           node.output_types[k], g_rows, state.device_id);
        } else if (ek.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            auto bit = plan->canonical_bare_bind_to_orig_k.find(
                PackBindingKey(ek.Cast<BoundColumnRefExpression>().binding));
            if (bit != plan->canonical_bare_bind_to_orig_k.end()) {
                const size_t bk = bit->second;
                scol = ShareColumn(bk < out.columns.size()
                                       ? out.columns[bk]
                                       : reduced_out.columns[plan->orig_k_to_kept_pos[bk]]);
            } else {
                unique_ptr<Expression> ev = ek.Copy();
                if (!ref_to_slot.empty()) (void)RemapBoundRefsAllowColRefInPlace(*ev, ref_to_slot);
                scol = EvaluateExprOnGpu(state, eval_tbl, *ev, ExprLoweringSite::GROUP_BY_KEY);
            }
        } else {
            unique_ptr<Expression> ev = ek.Copy();
            if (!ref_to_slot.empty()) (void)RemapBoundRefsAllowColRefInPlace(*ev, ref_to_slot);
            scol = EvaluateExprOnGpu(state, eval_tbl, *ev, ExprLoweringSite::GROUP_BY_KEY);
        }
        if (scol.logical_type != node.output_types[k]) {
            TenzzaDType dt = scol.dtype;
            TryMapLogicalTypeToBridgeDType(node.output_types[k], dt);
            if (scol.dtype != dt) scol = CastColumnOnGpu(state, scol, node.output_types[k]);
            else scol.logical_type = node.output_types[k];
        }
        out.columns.push_back(std::move(scol));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        out.columns.push_back(std::move(reduced_out.columns[plan->kept_orig_indices.size() + a]));
    }
    out_table = std::move(out);
    return true;
}

} // namespace ops_detail

namespace agg_sink_detail {

void RunMultiBatchAggSplit(ExecRuntimeState &state, const DeviceTable &work_table,
                           const std::vector<TenzzaAggKeySpec> &key_specs,
                           const std::vector<TenzzaAggSpec> &agg_specs,
                           const std::vector<LogicalType> &out_agg_types,
                           const std::vector<TenzzaDType> &out_agg_dtypes,
                           const std::vector<uint64_t> &out_agg_vcaps,
                           int32_t variant_hint, const GroupedAggExecOptions &eff_opts,
                           bool *vt_ptr, std::vector<DeviceColumn> &out_key_cols,
                           std::vector<DeviceColumn> &out_agg_cols, TenzzaAggResultDesc &res_desc) {
    const size_t num_keys = key_specs.size();
    GroupedAggExecOptions bopts = eff_opts;
    if (num_keys > 0u) ClearAggLimitOptions(bopts);
    std::vector<TenzzaSortKeySpec> aks;
    const TenzzaSortPlanDesc aplan = BuildAscAlignSortPlan(num_keys, aks);

    out_agg_cols.reserve(agg_specs.size());
    uint64_t expected_g = 0ULL;
    for (size_t off = 0u; off < agg_specs.size(); off += TENZZA_AGG_MAX_AGGS) {
        CheckQueryCancelled(state.exec_ctx.client);
        const size_t end = std::min(off + static_cast<size_t>(TENZZA_AGG_MAX_AGGS), agg_specs.size());
        std::vector<TenzzaAggSpec> ss(agg_specs.begin() + off, agg_specs.begin() + end);
        std::vector<LogicalType> st(out_agg_types.begin() + off, out_agg_types.begin() + end);
        std::vector<TenzzaDType> sd(out_agg_dtypes.begin() + off, out_agg_dtypes.begin() + end);
        std::vector<uint64_t> sv(out_agg_vcaps.begin() + off, out_agg_vcaps.begin() + end);
        DeviceBuffer srep;
        std::vector<DeviceColumn> skc, sac;
        TenzzaAggResultDesc sdesc;
        RunGroupedAggWithRetry(state, work_table, key_specs, ss, st, sd, sv, variant_hint, true,
                               &bopts, srep, skc, sac, sdesc, nullptr, nullptr, nullptr, vt_ptr);
        if (vt_ptr && *vt_ptr) return;
        if (num_keys == 0u) {
            res_desc = sdesc;
            for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(std::move(sac[i]));
            continue;
        }
        if (off == 0u) {
            expected_g = sdesc.out_num_groups;
            res_desc = sdesc;
            bopts.estimated_ndv = std::max<uint64_t>(1ULL, expected_g);
        } else if (sdesc.out_num_groups != expected_g) {
            throw InternalException("Multi-batch grouped agg group count mismatch");
        }
        if (expected_g <= 1ULL) {
            if (off == 0u) out_key_cols = std::move(skc);
            for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(std::move(sac[i]));
            continue;
        }
        DeviceTable skt;
        skt.row_count = expected_g;
        skt.device_id = state.device_id;
        for (size_t k = 0u; k < num_keys; ++k) skt.columns.push_back(ShareColumn(skc[k]));
        std::vector<TenzzaColumnView> skv;
        const TenzzaTableDesc skd = BuildSortOrKeyTableDescFlexSafe(skt, state.device_id, skv);
        DeviceBuffer doids(expected_g * sizeof(uint32_t), state.device_id);
        uint64_t scnt = 0ULL;
        DispatchSortMultiKey(skd, aplan, doids.As<uint32_t>(), &scnt, state.device_id);
        state.RecordKernelLaunch(1ULL);
        if (scnt != expected_g) throw InternalException("Multi-batch grouped agg key alignment failed");
        if (off == 0u) {
            for (size_t k = 0u; k < num_keys; ++k) {
                out_key_cols.push_back(GatherColumn(skc[k], doids.As<int32_t>(), expected_g, false, state.device_id));
            }
        }
        for (size_t i = 0u; i < sac.size(); ++i) {
            out_agg_cols.push_back(GatherColumn(sac[i], doids.As<int32_t>(), expected_g, false, state.device_id));
        }
    }
}

bool ParseStandardAggOp(const BoundAggregateExpression &agg, bool allow_distinct, bool allow_var,
                        PreparedAggItem &item_out, std::string *err_out, bool typed_avg) {
    const std::string c = CanonicalFuncName(agg);
    const bool dist = agg.IsDistinct();
    item_out = PreparedAggItem();
    item_out.return_type = agg.return_type;
    if (c == "count_star" || (c == "count" && agg.children.empty())) {
        if (dist) { if (err_out) *err_out = "COUNT(*) DISTINCT unsupported"; return false; }
        item_out.agg_op = TENZZA_AGG_OP_COUNT_STAR;
        item_out.kernel_out_dtype = TENZZA_DTYPE_I64;
        return true;
    }
    if (c == "count") {
        if (dist && !allow_distinct) { if (err_out) *err_out = "COUNT(DISTINCT) unsupported on this path"; return false; }
        item_out.agg_op = dist ? TENZZA_AGG_OP_COUNT_DISTINCT : TENZZA_AGG_OP_COUNT;
        item_out.has_value_col = true;
        item_out.kernel_out_dtype = TENZZA_DTYPE_I64;
        return true;
    }
    if (c == "sum" || c == "sum_no_overflow") {
        if (dist) { if (err_out) *err_out = "SUM(DISTINCT) is unsupported on GPU"; return false; }
        const bool flt = (agg.return_type.id() == LogicalTypeId::DOUBLE || agg.return_type.id() == LogicalTypeId::FLOAT);
        item_out.has_value_col = true;
        item_out.agg_op = flt ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128;
        item_out.kernel_out_dtype = flt ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
        return true;
    }
    if (c == "avg") {
        if (!typed_avg && !agg.children.empty() && NeedsTypedAvg(agg.children[0]->return_type)) return false;
        if (dist) { if (err_out) *err_out = "AVG(DISTINCT) is unsupported on GPU"; return false; }
        item_out.agg_op = TENZZA_AGG_OP_AVG;
        item_out.has_value_col = true;
        item_out.kernel_out_dtype = TENZZA_DTYPE_F64;
        return true;
    }
    if (c == "min" || c == "max") {
        item_out.agg_op = (c == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
        item_out.has_value_col = true;
        if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item_out.kernel_out_dtype)) {
            if (err_out) *err_out = "Unsupported MIN/MAX return type: " + agg.return_type.ToString();
            return false;
        }
        return true;
    }
    if (allow_var && (c == "var_samp" || c == "variance" || c == "var_pop" ||
                      c == "stddev_samp" || c == "stddev" || c == "stddev_pop")) {
        item_out.agg_op = (c == "var_samp" || c == "variance") ? TENZZA_AGG_OP_VAR_SAMP
                          : (c == "var_pop" ? TENZZA_AGG_OP_VAR_POP
                             : ((c == "stddev_samp" || c == "stddev") ? TENZZA_AGG_OP_STDDEV_SAMP : TENZZA_AGG_OP_STDDEV_POP));
        item_out.has_value_col = true;
        item_out.kernel_out_dtype = TENZZA_DTYPE_F64;
        return true;
    }
    if (err_out) *err_out = "Unsupported GPU aggregate function: " + agg.function.name;
    return false;
}

} // namespace agg_sink_detail
} // namespace tenzza
} // namespace duckdb
