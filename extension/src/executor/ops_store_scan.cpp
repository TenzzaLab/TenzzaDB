// SPDX-License-Identifier: Apache-2.0
// Thin cross-TU store-scan forwarders into `executor/operators/scan_source.{hpp,cpp}` plus
// fused conditional zero-literal VARCHAR store-scan projection.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO static estimates (SC-19b);
// ZERO non-alias Try* defs (SC-19a).

#include "executor/ops_internal.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "storage/tzdb_store.hpp"

#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace {

TenzzaColumnView MakeValidMaskView(uint64_t *bits, uint64_t n) {
    TenzzaColumnView v; std::memset(&v, 0, sizeof(v));
    v.d_valid_bits = bits; v.row_count = n; v.dtype = TENZZA_DTYPE_U8;
    v.storage_kind = TENZZA_STORAGE_FLAT; v.has_nulls = 1u;
    return v;
}

} // namespace

namespace ops_detail {

bool CollectStoreScanFilterSpecsAndPreds(const StoreScanSource &src, const ExecNode &scan_node, const ExecNode *extra_filter_or_null, const std::vector<StoreColSpec> &scan_out_specs, std::vector<StoreColSpec> &filter_specs, vector<ColumnBinding> &filter_bindings, vector<unique_ptr<Expression>> &all_preds, std::vector<uint8_t> &filter_slot_used) {
    return scan_source_detail::CollectStoreScanFilterSpecsAndPredsCore(src, scan_node, extra_filter_or_null, scan_out_specs, filter_specs, filter_bindings, all_preds, filter_slot_used);
}
bool EvalStoreScanFiltersToSelection(ExecRuntimeState &state, const StoreScanSource &src, const ExecNode &scan_node, const ExecNode *extra_filter_or_null, const std::vector<StoreColSpec> &scan_out_specs, std::unordered_map<uint32_t, DeviceColumn> &resident_refs, bool &has_selection_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out, DeviceColumn *pred_out_or_null, bool skip_select_nonzero, bool allow_varchar_lazy_mask, bool defer_select_nonzero_for_lazy_mask, DeviceBuffer *bitmask_out_or_null, const PhysicalNodePlan *plan_opt) {
    return scan_source_detail::EvalStoreScanFiltersToSelectionCore(state, src, scan_node, extra_filter_or_null, scan_out_specs, resident_refs, has_selection_out, d_surv_ids_out, surviving_out, pred_out_or_null, skip_select_nonzero, allow_varchar_lazy_mask, defer_select_nonzero_for_lazy_mask, bitmask_out_or_null, plan_opt);
}
bool TryEvalStoreScanFiltersToSelection(ExecRuntimeState &s, const StoreScanSource &src, const ExecNode &sn, const ExecNode *ef, const std::vector<StoreColSpec> &sos, std::unordered_map<uint32_t, DeviceColumn> &rr, bool &hs, DeviceBuffer &di, uint64_t &sv, DeviceColumn *po, bool sk, bool al, bool dl, DeviceBuffer *bm) { return EvalStoreScanFiltersToSelection(s, src, sn, ef, sos, rr, hs, di, sv, po, sk, al, dl, bm, nullptr); } // ZT-TEMP-ALIAS
bool ExecuteStoreScanOrFilter(ExecRuntimeState &state, const ExecNode &scan_node, const ExecNode *extra_filter_or_null, DeviceTable &out_table, bool allow_lazy_varchar_mask, const PhysicalNodePlan *plan_opt) {
    return scan_source_detail::ExecuteStoreScanOrFilterCore(state, scan_node, extra_filter_or_null, out_table, allow_lazy_varchar_mask, plan_opt);
}

void UnionValidBitmaskForCondEmptyStrOnGpu(ExecRuntimeState &state, DeviceColumn &gathered_col,
                                           const DeviceColumn &cond_col, bool col_on_then) {
    const uint64_t n = gathered_col.row_count;
    if (n == 0ULL || !gathered_col.has_nulls || gathered_col.valid_bits.Empty()) return;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t words = BitmaskWordCount(n);
    DeviceBuffer cond_bits = PackBoolColumnToBitmaskOnGpu(cond_col, state.device_id);
    state.RecordKernelLaunch(1ULL);
    DeviceBuffer lit_bits;
    if (col_on_then) {
        lit_bits.Allocate(fused_stage_op::SaturatingMulU64(words, sizeof(uint64_t)), state.device_id);
        TenzzaColumnView vi = MakeValidMaskView(cond_bits.As<uint64_t>(), n),
                         vn = MakeValidMaskView(lit_bits.As<uint64_t>(), n);
        CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_NOT, nullptr, &vi, nullptr, 0LL, 0LL, &vn, state.device_id),
                        "FusedCondVarcharProj:VALIDITY_NOT");
        state.RecordKernelLaunch(1ULL);
    } else {
        lit_bits = std::move(cond_bits);
    }
    DeviceBuffer out_valid(fused_stage_op::SaturatingMulU64(words, sizeof(uint64_t)), state.device_id);
    TenzzaColumnView vg = MakeValidMaskView(gathered_col.valid_bits.As<uint64_t>(), n),
                     vl = MakeValidMaskView(lit_bits.As<uint64_t>(), n),
                     vo = MakeValidMaskView(out_valid.As<uint64_t>(), n);
    CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_OR, nullptr, &vg, &vl, 0LL, 0LL, &vo, state.device_id),
                    "FusedCondVarcharProj:VALIDITY_OR");
    state.RecordKernelLaunch(1ULL);
    gathered_col.has_nulls = (vo.has_nulls != 0u);
    if (gathered_col.has_nulls) gathered_col.valid_bits = std::move(out_valid);
    else gathered_col.valid_bits.Reset();
}

bool ExecuteFusedStoreScanProjection(ExecRuntimeState &state, const ExecNode &node,
                                     DeviceTable &out_table, const PhysicalNodePlan *plan_opt) {
    const PhysicalNodePlan &plan = (plan_opt != nullptr) ? *plan_opt : node.phys_plan;
    struct ScopedProjPlan {
        ExecRuntimeState &st; const PhysicalNodePlan *prev;
        ScopedProjPlan(ExecRuntimeState &s, const PhysicalNodePlan *p) : st(s), prev(s.active_node_plan) { st.active_node_plan = p; }
        ~ScopedProjPlan() noexcept { st.active_node_plan = prev; }
    } proj_plan_guard(state, &plan);
    if (!state.forced_variant.empty() || node.children.size() != 1u || !node.children[0] ||
        node.expressions.empty() || node.expressions.size() != node.output_bindings.size()) return false;
    const ExecNode *ch = node.children[0].get();
    const ExecNode *scan_node = nullptr, *extra_filter = nullptr;
    if (ch->kind == ExecNodeKind::SEQ_SCAN && ch->table_function.function) scan_node = ch;
    else if (ch->kind == ExecNodeKind::FILTER && ch->children.size() == 1u && ch->children[0] &&
             ch->children[0]->kind == ExecNodeKind::SEQ_SCAN && ch->children[0]->table_function.function) {
        extra_filter = ch; scan_node = ch->children[0].get();
    } else return false;

    StoreScanSource src;
    if (!ResolveStoreScanSource(state, *scan_node, src) || src.total_rows == 0ULL ||
        src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<StoreColSpec> scan_out_specs, final_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) return false;
    const vector<ColumnBinding> &final_bindings =
        extra_filter ? extra_filter->output_bindings : scan_node->output_bindings;
    if (extra_filter && !extra_filter->projection_map.empty()) {
        for (size_t i = 0u; i < extra_filter->projection_map.size(); ++i) {
            const idx_t si = extra_filter->projection_map[i];
            if (si >= scan_out_specs.size()) return false;
            final_out_specs.push_back(scan_out_specs[si]);
        }
    } else final_out_specs = scan_out_specs;
    if (final_out_specs.size() != final_bindings.size()) return false;

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    for (size_t i = 0u; i < final_bindings.size(); ++i) bind_to_slot[PackBindingKey(final_bindings[i])] = i;
    auto match_zero_lit = [](const Expression *ex, bool &is_null) -> bool {
        if (!ex) { is_null = true; return true; }
        if (ex->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &v = ex->Cast<BoundConstantExpression>().value;
        if (v.IsNull()) { is_null = true; return true; }
        if (v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty()) { is_null = false; return true; }
        return false;
    };
    auto resolve_vslot = [&](const Expression *ex, const LogicalType &exp_t, size_t &slot) -> bool {
        if (!ex) return false;
        size_t idx = final_out_specs.size();
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = ex->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            auto it = bind_to_slot.find(PackBindingKey(cr.binding));
            if (it != bind_to_slot.end()) idx = it->second;
        } else if (ex->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            idx = ex->Cast<BoundReferenceExpression>().index;
        }
        if (idx >= final_out_specs.size() || !final_out_specs[idx].is_varchar ||
            final_out_specs[idx].is_row_id || final_out_specs[idx].logical_type != exp_t) return false;
        slot = idx; return true;
    };

    std::vector<CondZeroLitVarcharCaseSpec> cspecs(node.expressions.size());
    std::vector<uint8_t> direct_needed(final_out_specs.size(), 0u);
    bool any_cand = false;
    auto mark_slots = [&](const Expression &expr) -> bool {
        std::unordered_set<uint64_t> bs; std::unordered_set<idx_t> rs; bool bad = false;
        if (!CollectExprRefsRecursive(expr, bs, rs, bad) || bad) return false;
        for (auto it = bs.begin(); it != bs.end(); ++it) {
            auto sit = bind_to_slot.find(*it);
            if (sit == bind_to_slot.end() || sit->second >= direct_needed.size()) return false;
            direct_needed[sit->second] = 1u;
        }
        for (auto it = rs.begin(); it != rs.end(); ++it) {
            if (*it >= direct_needed.size()) return false;
            direct_needed[*it] = 1u;
        }
        return true;
    };
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) return false;
        const Expression &e = *node.expressions[i];
        CheckNonBinaryCollationOrThrow(e);
        if (ExprContainsErrorFunction(e)) return false;
        bool matched = false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_CASE && e.return_type.id() == LogicalTypeId::VARCHAR) {
            const auto &ce = e.Cast<BoundCaseExpression>();
            if (ce.case_checks.size() == 1u && ce.case_checks[0].when_expr && ce.case_checks[0].then_expr &&
                !ce.case_checks[0].when_expr->IsVolatile() && !ce.case_checks[0].when_expr->HasSubquery()) {
                size_t vs = 0u; bool ln = false;
                if (resolve_vslot(ce.case_checks[0].then_expr.get(), ce.return_type, vs) && match_zero_lit(ce.else_expr.get(), ln)) {
                    cspecs[i] = CondZeroLitVarcharCaseSpec(); cspecs[i].active = true; cspecs[i].when_expr = ce.case_checks[0].when_expr.get();
                    cspecs[i].src_slot = vs; cspecs[i].col_on_then = true; cspecs[i].lit_is_null = ln; matched = true;
                } else if (match_zero_lit(ce.case_checks[0].then_expr.get(), ln) && resolve_vslot(ce.else_expr.get(), ce.return_type, vs)) {
                    cspecs[i] = CondZeroLitVarcharCaseSpec(); cspecs[i].active = true; cspecs[i].when_expr = ce.case_checks[0].when_expr.get();
                    cspecs[i].src_slot = vs; cspecs[i].col_on_then = false; cspecs[i].lit_is_null = ln; matched = true;
                }
            }
        }
        if (matched) { if (!mark_slots(*cspecs[i].when_expr)) return false; any_cand = true; }
        else if (!mark_slots(e)) return false;
    }
    bool any_fused = false;
    for (size_t i = 0u; any_cand && i < cspecs.size(); ++i) {
        if (!cspecs[i].active) continue;
        if (direct_needed[cspecs[i].src_slot]) cspecs[i].active = false;
        else any_fused = true;
    }
    if (!any_fused) return false;

    std::unordered_map<uint32_t, DeviceColumn> refs;
    bool has_sel = false;
    DeviceBuffer d_ids, dbits;
    uint64_t surv = src.total_rows;
    bool flt_ok = false;
    {
        ScopedProjPlan fg(state, extra_filter ? &extra_filter->phys_plan : &scan_node->phys_plan);
        flt_ok = EvalStoreScanFiltersToSelection(state, src, *scan_node, extra_filter, scan_out_specs, refs,
                                                 has_sel, d_ids, surv, nullptr, false, false, true, &dbits,
                                                 &scan_node->phys_plan);
    }
    if (!flt_ok) return false;
    if (has_sel && surv == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        return true;
    }
    if (has_sel && d_ids.Empty() && surv > 0ULL) {
        if (dbits.Empty()) return false;
        d_ids.Allocate(fused_stage_op::SaturatingMulU64(std::min<uint64_t>(surv, src.total_rows), sizeof(uint32_t)), state.device_id);
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, dbits.As<uint64_t>(), src.total_rows,
                                                          d_ids.As<uint32_t>(), &surv, state.device_id),
                        "FusedCondVarcharProj:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surv == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        has_sel = (surv < src.total_rows);
    }

    const uint64_t out_rows = has_sel ? surv : src.total_rows;
    auto finish_std = [&]() -> bool {
        std::vector<DeviceColumn> fcols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, has_sel ? d_ids.As<int32_t>() : nullptr,
                                               out_rows, refs, fcols, has_sel ? &d_ids : nullptr)) return false;
        DeviceTable ft; ft.row_count = out_rows; ft.device_id = state.device_id;
        ft.bindings = final_bindings; ft.columns = std::move(fcols);
        out_table = ExecuteProjectionNodeWithInput(state, node, std::move(ft));
        return true;
    };

    std::vector<StoreColSpec> ensure_specs;
    std::unordered_set<uint32_t> fseen;
    const uint64_t budget = EstimateCoordinatedStoreBudgetBytes(), cur_res = GetStoreResidentBytesSafe(src);
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    for (size_t i = 0u; i < cspecs.size(); ++i) {
        if (!cspecs[i].active) continue;
        const StoreColSpec &sp = final_out_specs[cspecs[i].src_slot];
        if (!fseen.insert(sp.cidx).second || refs.count(sp.cidx)) continue;
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(src.store->has_col(TenzzaColKey{src.table_hash, src.total_rows, sp.cidx, 0u}), true, sk)) {
            refs[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true, state.device_id);
        } else {
            if (live_hr == 0ULL) return finish_std();
            uint64_t eb = 0ULL;
            if (has_sel && src.tz && ShouldSelectiveFetchColdTzdbCol(src, sp, out_rows, cur_res, budget, eb)) return finish_std();
            ensure_specs.push_back(sp);
        }
    }
    if (!ensure_specs.empty() && !EnsureStoreBaseColumnRefs(state, src, ensure_specs, refs)) return finish_std();
    for (size_t i = 0u; i < cspecs.size(); ++i) {
        if (!cspecs[i].active) continue;
        auto rit = refs.find(final_out_specs[cspecs[i].src_slot].cidx);
        if (rit == refs.end() || !rit->second.IsStoreRef() || rit->second.dtype != TENZZA_DTYPE_VARCHAR) return finish_std();
    }

    std::vector<StoreColSpec> dspecs;
    std::vector<size_t> dslots;
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        if (direct_needed[s]) { dspecs.push_back(final_out_specs[s]); dslots.push_back(s); }
    }
    std::vector<DeviceColumn> dcols;
    if (!MaterializeSelectedStoreColsOnGpu(state, src, dspecs, has_sel ? d_ids.As<int32_t>() : nullptr,
                                           out_rows, refs, dcols, has_sel ? &d_ids : nullptr)) return finish_std();

    DeviceTable mat; mat.row_count = out_rows; mat.device_id = state.device_id;
    mat.bindings = final_bindings; mat.columns.resize(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        mat.columns[s].logical_type = final_out_specs[s].logical_type;
        mat.columns[s].dtype = final_out_specs[s].dtype;
        mat.columns[s].row_count = out_rows; mat.columns[s].device_id = state.device_id;
    }
    for (size_t j = 0u; j < dslots.size(); ++j) mat.columns[dslots[j]] = std::move(dcols[j]);

    DeviceColumn base_rids;
    base_rids.logical_type = LogicalType::INTEGER; base_rids.dtype = TENZZA_DTYPE_I32;
    base_rids.row_count = out_rows; base_rids.device_id = state.device_id;
    if (has_sel) base_rids.data = d_ids.Share();
    else { base_rids.data = MakeArangeI32OnGpu(0LL, out_rows, state.device_id); state.RecordKernelLaunch(1ULL); }

    auto is_all_valid = [&](const StoreColSpec &sp, const DeviceColumn &ref_col) -> bool {
        if (!ref_col.has_nulls) return true;
        if (!src.tz || sp.cidx >= src.tz->num_cols()) return false;
        for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
            const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, rg);
            if (cd.row_count > 0u && (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.null_count != 0ULL)) return false;
        }
        return true;
    };

    DeviceTable out; out.row_count = out_rows; out.device_id = state.device_id;
    out.bindings = node.output_bindings; out.columns.reserve(node.expressions.size());
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        const Expression &e = *node.expressions[i];
        const bool cse_ok = IsExprEligibleForCse(e);
        if (cse_ok) {
            auto cit = cse.find(&e);
            if (cit != cse.end()) { out.columns.push_back(ShareColumn(out.columns[cit->second])); continue; }
        }
        const size_t oi = out.columns.size();
        if (cspecs[i].active) {
            const CondZeroLitVarcharCaseSpec &fc = cspecs[i];
            DeviceColumn cond = EvaluateExprOnGpu(state, mat, *fc.when_expr, ExprLoweringSite::PROJECTION);
            if (cond.IsStoreRef()) EnsureFlatOnGpu(cond, state.device_id);
            if (cond.dtype != TENZZA_DTYPE_BOOL) cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            fused_stage_op::ExprProgBuilder pb(2u, TENZZA_DTYPE_I32);
            pb.Emit(TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
            pb.Emit(TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
            pb.Emit(TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_I32, 0u, 0u, -1LL);
            pb.Emit(TENZZA_EOP_CASE_WHEN, 3u, 1u, fc.col_on_then ? 0u : 2u, fc.col_on_then ? 2u : 0u, TENZZA_DTYPE_I32);
            std::vector<const DeviceColumn *> ins = {&base_rids, &cond};
            DeviceColumn gidx = RunCompiledProgramOnGpu(state, pb.prog, ins, LogicalType::INTEGER);
            const StoreColSpec &ssp = final_out_specs[fc.src_slot];
            const DeviceColumn &sref = refs[ssp.cidx];
            DeviceColumn res = GatherColumn(sref, gidx.data.As<int32_t>(), out_rows, true, state.device_id);
            state.RecordKernelLaunch(1ULL);
            res.logical_type = e.return_type;
            if (!fc.lit_is_null) {
                if (res.IsIndexedStoreRef()) EnsureFlatOnGpu(res, state.device_id);
                if (is_all_valid(ssp, sref)) { res.has_nulls = false; res.valid_bits.Reset(); }
                else if (res.has_nulls && !res.valid_bits.Empty()) UnionValidBitmaskForCondEmptyStrOnGpu(state, res, cond, fc.col_on_then);
            }
            out.columns.push_back(std::move(res));
        } else {
            idx_t ci = 0; bool sh_ok = false;
            if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = e.Cast<BoundColumnRefExpression>();
                sh_ok = mat.FindColumnByBinding(cr.binding, ci) && ci < mat.columns.size() && mat.columns[ci].logical_type == cr.return_type;
            } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                ci = e.Cast<BoundReferenceExpression>().index;
                sh_ok = ci < mat.columns.size() && mat.columns[ci].logical_type == e.return_type;
            }
            if (sh_ok) { DeviceColumn sh = ShareColumn(mat.columns[ci]); sh.logical_type = e.return_type; out.columns.push_back(std::move(sh)); }
            else out.columns.push_back(EvaluateExprOnGpu(state, mat, e, ExprLoweringSite::PROJECTION));
        }
        if (cse_ok) cse[&e] = oi;
    }
    out_table = std::move(out);
    return true;
}

} // namespace ops_detail
#endif
} // namespace tenzza
} // namespace duckdb
