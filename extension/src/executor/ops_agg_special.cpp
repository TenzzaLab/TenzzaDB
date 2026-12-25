// SPDX-License-Identifier: Apache-2.0
// Fused conditional CASE aggregate input preparation and composite COUNT(DISTINCT) aggregation.
// Strict -std=c++11; ZERO SC-08 violations (canonical function naming via CanonicalFuncName).

#include "executor/ops_internal.hpp"
#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace gpu_micro;

#ifdef TENZZA_PACKED_VARCHAR_130

namespace ops_detail {

// Single-pass fused input preparation for `AGGREGATE -> [0..2 PROJECTION] -> [FILTER]? -> SEQ_SCAN`
// when at least one group key is a conditional zero-literal VARCHAR CASE expression
// (`CASE WHEN <cond> THEN <str_col> ELSE ''|NULL END` or symmetric) whose source VARCHAR column
// is not needed unmasked elsewhere.
bool TryPrepareFusedCondCaseAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                     DeviceTable &input_out, std::vector<DeviceColumn> &pre_eval_keys_out,
                                     std::vector<uint8_t> &has_pre_eval_key_out, bool &empty_result_out) {
    empty_result_out = false; pre_eval_keys_out.clear(); has_pre_eval_key_out.clear();
    if (!state.forced_variant.empty() || agg_node.groups.empty() ||
        agg_node.children.size() != 1u || !agg_node.children[0]) return false;

    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = agg_node.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && proj_chain.size() < 2u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (const auto &pe : cur->expressions) {
            if (!pe) return false;
            CheckNonBinaryCollationOrThrow(*pe);
            if (pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) return false;
        }
        proj_chain.push_back(cur); cur = cur->children[0].get();
    }
    const ExecNode *extra_filter = nullptr;
    if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0]) {
        extra_filter = cur; cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->table_function.function) return false;
    const ExecNode *scan_node = cur;

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src) || src.total_rows == 0ULL ||
        src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    std::vector<StoreColSpec> scan_out_specs, final_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) return false;
    const vector<ColumnBinding> &final_bindings = extra_filter ? extra_filter->output_bindings : scan_node->output_bindings;
    if (extra_filter && !extra_filter->projection_map.empty()) {
        final_out_specs.reserve(extra_filter->projection_map.size());
        for (idx_t si : extra_filter->projection_map) {
            if (si >= scan_out_specs.size()) return false;
            final_out_specs.push_back(scan_out_specs[si]);
        }
    } else final_out_specs = scan_out_specs;
    if (final_out_specs.size() != final_bindings.size()) return false;

    auto make_bmap = [](const vector<ColumnBinding> &b) {
        std::unordered_map<uint64_t, size_t> m; m.reserve(b.size());
        for (size_t i = 0u; i < b.size(); ++i) m[PackBindingKey(b[i])] = i;
        return m;
    };
    const auto scan_bmap = make_bmap(final_bindings);
    std::vector<std::unordered_map<uint64_t, size_t>> proj_bmaps; proj_bmaps.reserve(proj_chain.size());
    for (const ExecNode *pn : proj_chain) proj_bmaps.push_back(make_bmap(pn->output_bindings));

    auto try_zero_lit = [](const Expression *ex, bool &is_null) -> bool {
        if (!ex) { is_null = true; return true; }
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const Value &v = ex->Cast<BoundConstantExpression>().value;
            if (v.IsNull()) { is_null = true; return true; }
            if (v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty()) { is_null = false; return true; }
        }
        return false;
    };
    auto resolve_bare_slot = [](const Expression *ex, const std::unordered_map<uint64_t, size_t> &bm, size_t nc, size_t &out) -> bool {
        if (!ex) return false;
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = ex->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            auto it = bm.find(PackBindingKey(cr.binding));
            if (it == bm.end() || it->second >= nc) return false;
            out = it->second; return true;
        }
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = ex->Cast<BoundReferenceExpression>().index;
            if (idx >= nc) return false;
            out = static_cast<size_t>(idx); return true;
        }
        return false;
    };
    auto trace_varchar_store_slot = [&](const Expression *ex, const LogicalType &exp_t, size_t &sslot) -> bool {
        const Expression *ce = ex;
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            size_t slot = 0u;
            if (!resolve_bare_slot(ce, proj_bmaps[p], proj_chain[p]->expressions.size(), slot)) return false;
            const Expression *pe = proj_chain[p]->expressions[slot].get();
            if (!pe || pe->return_type != exp_t) return false;
            ce = pe;
        }
        if (!resolve_bare_slot(ce, scan_bmap, final_out_specs.size(), sslot)) return false;
        const StoreColSpec &sp = final_out_specs[sslot];
        return sp.is_varchar && !sp.is_row_id && sp.logical_type == exp_t;
    };
    auto mark_slots = [](const Expression &expr, const std::unordered_map<uint64_t, size_t> &bm, std::vector<uint8_t> &need) -> bool {
        std::unordered_set<uint64_t> binds; std::unordered_set<idx_t> refs; bool bad = false;
        if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) return false;
        for (uint64_t bk : binds) { auto it = bm.find(bk); if (it == bm.end() || it->second >= need.size()) return false; need[it->second] = 1u; }
        for (idx_t ri : refs) { if (ri >= need.size()) return false; need[ri] = 1u; }
        return true;
    };

    const size_t num_keys = agg_node.groups.size();
    std::vector<CondZeroLitVarcharCaseSpec> case_specs(num_keys);
    const auto &top_bmap = proj_chain.empty() ? scan_bmap : proj_bmaps[0];
    std::vector<uint8_t> top_needed(proj_chain.empty() ? final_out_specs.size() : proj_chain[0]->expressions.size(), 0u);
    bool any_cand = false;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k]) return false;
        const Expression &ke = *agg_node.groups[k];
        CheckNonBinaryCollationOrThrow(ke);
        if (ExprContainsErrorFunction(ke)) return false;
        bool matched = false;
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_CASE && ke.return_type.id() == LogicalTypeId::VARCHAR) {
            const auto &ce = ke.Cast<BoundCaseExpression>();
            if (ce.case_checks.size() == 1u && ce.case_checks[0].when_expr && ce.case_checks[0].then_expr &&
                !ce.case_checks[0].when_expr->IsVolatile() && !ce.case_checks[0].when_expr->HasSubquery()) {
                size_t vslot = 0u; bool lit_null = false;
                const bool on_then = trace_varchar_store_slot(ce.case_checks[0].then_expr.get(), ce.return_type, vslot) && try_zero_lit(ce.else_expr.get(), lit_null);
                const bool on_else = !on_then && try_zero_lit(ce.case_checks[0].then_expr.get(), lit_null) && trace_varchar_store_slot(ce.else_expr.get(), ce.return_type, vslot);
                if (on_then || on_else) {
                    case_specs[k].active = true; case_specs[k].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[k].src_slot = vslot; case_specs[k].col_on_then = on_then; case_specs[k].lit_is_null = lit_null;
                    matched = true;
                }
            }
        }
        if (matched) { if (!mark_slots(*case_specs[k].when_expr, top_bmap, top_needed)) return false; any_cand = true; }
        else if (!mark_slots(ke, top_bmap, top_needed)) return false;
    }
    if (!any_cand) return false;

    for (const auto &ae : agg_node.expressions) {
        if (!ae || ae->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = ae->Cast<BoundAggregateExpression>();
        for (const auto &ch : agg.children) if (ch && !mark_slots(*ch, top_bmap, top_needed)) return false;
        if (agg.filter && !mark_slots(*agg.filter, top_bmap, top_needed)) return false;
    }

    std::vector<std::vector<uint8_t>> proj_needed(proj_chain.size());
    std::vector<uint8_t> direct_needed(final_out_specs.size(), 0u);
    auto propagate_needed = [&]() -> bool {
        direct_needed.assign(final_out_specs.size(), 0u);
        if (proj_chain.empty()) { direct_needed = top_needed; return true; }
        proj_needed[0] = top_needed;
        for (size_t p = 1u; p < proj_chain.size(); ++p) proj_needed[p].assign(proj_chain[p]->expressions.size(), 0u);
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            const auto &nbm = (p + 1u < proj_chain.size()) ? proj_bmaps[p + 1u] : scan_bmap;
            auto &nneed = (p + 1u < proj_chain.size()) ? proj_needed[p + 1u] : direct_needed;
            for (size_t s = 0u; s < proj_chain[p]->expressions.size(); ++s) {
                if (proj_chain[p]->expressions[s]->CanThrow()) proj_needed[p][s] = 1u;
                if (proj_needed[p][s] && !mark_slots(*proj_chain[p]->expressions[s], nbm, nneed)) return false;
            }
        }
        return true;
    };
    if (!propagate_needed()) return false;

    bool any_fused = false, disabled_any = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) continue;
        if (direct_needed[case_specs[k].src_slot]) {
            case_specs[k].active = false;
            if (!mark_slots(*agg_node.groups[k], top_bmap, top_needed)) return false;
            disabled_any = true;
        } else any_fused = true;
    }
    if (!any_fused || (disabled_any && !propagate_needed())) return false;

    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false; DeviceBuffer d_surv_ids, direct_bm; uint64_t surviving = src.total_rows;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, extra_filter, scan_out_specs, resident_refs,
                                            has_sel, d_surv_ids, surviving, nullptr, false, false, true, &direct_bm)) return false;
    if (has_sel && surviving == 0ULL) { empty_result_out = true; return true; }
    if (has_sel && !direct_bm.Empty() && surviving > src.total_rows / 4ULL && surviving > kMaxDirectRowIdsCompactVarcharRows) {
        std::vector<DeviceColumn> fcols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, nullptr, src.total_rows, resident_refs, fcols)) return false;
        DeviceTable ct; ct.row_count = src.total_rows; ct.device_id = state.device_id; ct.bindings = final_bindings;
        ct.columns = std::move(fcols); ct.filter_bitmask = std::move(direct_bm); ct.has_filter_bitmask = true;
        ct.has_filter_surviving_count = true; ct.filter_surviving_count = surviving;
        for (size_t p = proj_chain.size(); p > 0u; --p) ct = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(ct));
        input_out = std::move(ct); return true;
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
    auto finish_standard = [&]() -> bool {
        std::vector<DeviceColumn> fcols;
        try {
            if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr,
                                                   out_rows, resident_refs, fcols, has_sel ? &d_surv_ids : nullptr)) return false;
        } catch (const OutOfRangeException &) { return false; }
        DeviceTable ct; ct.row_count = out_rows; ct.device_id = state.device_id; ct.bindings = final_bindings; ct.columns = std::move(fcols);
        for (size_t p = proj_chain.size(); p > 0u; --p) ct = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(ct));
        pre_eval_keys_out.clear(); has_pre_eval_key_out.clear(); input_out = std::move(ct); return true;
    };

    std::vector<StoreColSpec> ensure_specs; std::unordered_set<uint32_t> seen_cidx;
    const uint64_t budget = EstimateCoordinatedStoreBudgetBytes(), cur_res = GetStoreResidentBytesSafe(src);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) continue;
        const StoreColSpec &sp = final_out_specs[case_specs[k].src_slot];
        if (!seen_cidx.insert(sp.cidx).second || resident_refs.count(sp.cidx)) continue;
        const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u}; TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(src.store->has_col(key), true, sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true, state.device_id);
        } else {
            uint64_t est = 0ULL;
            if (has_sel && src.tz && ShouldSelectiveFetchColdTzdbCol(src, sp, out_rows, cur_res, budget, est)) return finish_standard();
            ensure_specs.push_back(sp);
        }
    }
    if (!ensure_specs.empty() && !EnsureStoreBaseColumnRefs(state, src, ensure_specs, resident_refs)) return finish_standard();
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) continue;
        auto rit = resident_refs.find(final_out_specs[case_specs[k].src_slot].cidx);
        if (rit == resident_refs.end() || !rit->second.IsStoreRef() || rit->second.dtype != TENZZA_DTYPE_VARCHAR) return finish_standard();
    }

    std::vector<StoreColSpec> dspecs; std::vector<size_t> dslots;
    for (size_t s = 0u; s < final_out_specs.size(); ++s) if (direct_needed[s]) { dspecs.push_back(final_out_specs[s]); dslots.push_back(s); }
    std::vector<DeviceColumn> dcols;
    try {
        if (!MaterializeSelectedStoreColsOnGpu(state, src, dspecs, has_sel ? d_surv_ids.As<int32_t>() : nullptr, out_rows,
                                               resident_refs, dcols, has_sel ? &d_surv_ids : nullptr)) return finish_standard();
    } catch (const OutOfRangeException &) { return finish_standard(); }

    DeviceTable ct; ct.row_count = out_rows; ct.device_id = state.device_id; ct.bindings = final_bindings; ct.columns.resize(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        ct.columns[s].logical_type = final_out_specs[s].logical_type; ct.columns[s].dtype = final_out_specs[s].dtype;
        ct.columns[s].row_count = out_rows; ct.columns[s].device_id = state.device_id;
    }
    for (size_t j = 0u; j < dslots.size(); ++j) ct.columns[dslots[j]] = std::move(dcols[j]);

    for (size_t p = proj_chain.size(); p > 0u; --p) {
        const ExecNode &pn = *proj_chain[p - 1u]; const auto &pneed = proj_needed[p - 1u];
        DeviceTable nt; nt.row_count = ct.row_count; nt.device_id = state.device_id; nt.bindings = pn.output_bindings;
        nt.columns.reserve(pn.expressions.size());
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse;
        for (size_t s = 0u; s < pn.expressions.size(); ++s) {
            const Expression &e = *pn.expressions[s];
            if (!pneed[s]) {
                DeviceColumn ph; ph.logical_type = e.return_type; TenzzaDType pdt = TENZZA_DTYPE_I64;
                TryMapLogicalTypeToBridgeDType(e.return_type, pdt); ph.dtype = pdt; ph.row_count = ct.row_count; ph.device_id = state.device_id;
                nt.columns.push_back(std::move(ph)); continue;
            }
            const bool cse_ok = IsExprEligibleForCse(e);
            if (cse_ok) { auto cit = cse.find(&e); if (cit != cse.end()) { nt.columns.push_back(ShareColumn(nt.columns[cit->second])); continue; } }
            idx_t col_idx = 0; bool shared_ref = false;
            if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = e.Cast<BoundColumnRefExpression>();
                shared_ref = ct.FindColumnByBinding(cr.binding, col_idx) && col_idx < ct.columns.size() && ct.columns[col_idx].logical_type == cr.return_type;
            } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                col_idx = e.Cast<BoundReferenceExpression>().index;
                shared_ref = col_idx < ct.columns.size() && ct.columns[col_idx].logical_type == e.return_type;
            }
            const size_t oi = nt.columns.size();
            if (shared_ref) { DeviceColumn sh = ShareColumn(ct.columns[col_idx]); sh.logical_type = e.return_type; nt.columns.push_back(std::move(sh)); }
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
        if (!case_specs[k].active) continue;
        const Expression &ke = *agg_node.groups[k]; const bool cse_ok = IsExprEligibleForCse(ke);
        if (cse_ok) { auto cit = key_cse.find(&ke); if (cit != key_cse.end()) { pre_eval_keys_out[k] = ShareColumn(pre_eval_keys_out[cit->second]); has_pre_eval_key_out[k] = 1u; continue; } }
        const CondZeroLitVarcharCaseSpec &fc = case_specs[k];
        DeviceColumn cond = EvaluateExprOnGpu(state, ct, *fc.when_expr, ExprLoweringSite::GROUP_BY_KEY);
        if (cond.IsStoreRef()) EnsureFlatOnGpu(cond, state.device_id);
        if (cond.dtype != TENZZA_DTYPE_BOOL) cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);

        GpuProg idx_p; const uint8_t r_id = idx_p.In(base_rids), r_c = idx_p.In(cond), r_neg1 = idx_p.I32(-1);
        DeviceColumn gather_idx = idx_p.Run(state, idx_p.Sel(r_c, fc.col_on_then ? r_id : r_neg1, fc.col_on_then ? r_neg1 : r_id, TENZZA_DTYPE_I32),
                                            TENZZA_DTYPE_I32, LogicalType::INTEGER);
        const StoreColSpec &src_sp = final_out_specs[fc.src_slot]; const DeviceColumn &store_ref = resident_refs[src_sp.cidx];
        DeviceColumn res;
        try { res = GatherColumn(store_ref, gather_idx.data.As<int32_t>(), out_rows, true, state.device_id); }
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
    input_out = std::move(ct);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

namespace ops_detail {

namespace {

void BuildEmptyCompositeAggResult(const ExecNode &node, size_t num_keys, size_t num_aggs, int32_t dev, DeviceTable &out) {
    if (num_keys > 0u) { out = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, dev); return; }
    out = DeviceTable(); out.row_count = 1ULL; out.device_id = dev; out.bindings = node.output_bindings;
    out.columns.reserve(num_aggs);
    for (size_t a = 0u; a < num_aggs; ++a) {
        const std::string lname = CanonicalFuncName(node.expressions[a]->Cast<BoundAggregateExpression>());
        out.columns.push_back((lname == "count" || lname == "count_star")
                                  ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), node.output_types[a], 1ULL, dev)
                                  : MakeAllNullColumnOnGpu(node.output_types[a], 1ULL, dev));
    }
}

uint64_t ComputeCompositeDistinctNdv(ExecRuntimeState &state, const ExecNode *child,
                                     const std::vector<const Expression *> &fields, uint64_t rows, uint64_t floor_ndv) {
    uint64_t ndv = std::max<uint64_t>(EstimateKeyExprsNdv(state, child, fields, rows, 0ULL), floor_ndv);
    if (rows >= 1048576ULL && fields.size() >= 2u && (ndv == 0ULL || ndv > 1024ULL))
        ndv = std::max<uint64_t>(ndv, rows / 4ULL);
    return ndv;
}

} // namespace

bool TryExecuteCompositeCountDistinctAgg(ExecRuntimeState &state, const ExecNode &node,
                                         const DeviceTable *precomputed_input_or_null,
                                         const GroupedAggExecOptions *override_opts, DeviceTable &out_table) {
    if (node.expressions.empty() || node.has_grouping_sets || override_opts || !state.forced_variant.empty()) return false;
    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();

    const ExecNode *peeled_proj = nullptr; std::unordered_map<uint64_t, size_t> proj_bmap;
    if (!precomputed_input_or_null && node.children.size() == 1u && node.children[0] &&
        node.children[0]->kind == ExecNodeKind::PROJECTION && node.children[0]->children.size() == 1u &&
        node.children[0]->children[0] && node.children[0]->expressions.size() == node.children[0]->output_bindings.size()) {
        peeled_proj = node.children[0].get(); proj_bmap.reserve(peeled_proj->output_bindings.size());
        for (size_t i = 0u; i < peeled_proj->output_bindings.size(); ++i) proj_bmap[PackBindingKey(peeled_proj->output_bindings[i])] = i;
    }

    auto resolve_struct = [&](const Expression &e, const Expression *&sexpr, bool &via_p) -> bool {
        sexpr = nullptr; via_p = false;
        if (e.return_type.id() != LogicalTypeId::STRUCT) return false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) { sexpr = &e; return true; }
        if (!peeled_proj) return false;
        size_t ps = 0u; bool found = false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) { auto it = proj_bmap.find(PackBindingKey(cr.binding)); if (it != proj_bmap.end()) { ps = it->second; found = true; } }
        } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = e.Cast<BoundReferenceExpression>().index;
            if (idx < peeled_proj->expressions.size()) { ps = idx; found = true; }
        }
        if (found && peeled_proj->expressions[ps] && peeled_proj->expressions[ps]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            sexpr = peeled_proj->expressions[ps].get(); via_p = true; return true;
        }
        return false;
    };

    size_t comp_idx = num_aggs, comp_cnt = 0u;
    std::vector<const Expression *> comp_fields; const Expression *comp_filter = nullptr;
    bool comp_via_proj = false, any_non_decomp = false;
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.order_bys && !agg.order_bys->orders.empty()) return false;
        const std::string lname = CanonicalFuncName(agg);
        if (lname == "count" && agg.IsDistinct() && agg.children.size() == 1u && agg.children[0]) {
            const Expression *sexpr = nullptr; bool vp = false; std::vector<const Expression *> flds;
            if (resolve_struct(*agg.children[0], sexpr, vp) && TryMatchRowStructPackExpr(*sexpr, flds)) {
                ++comp_cnt; comp_idx = a; comp_fields = flds; comp_filter = agg.filter.get(); comp_via_proj = vp; continue;
            }
        }
        if (agg.IsDistinct() || agg.filter || (lname != "count_star" && lname != "count" && lname != "sum" &&
                                               lname != "sum_no_overflow" && lname != "min" && lname != "max")) any_non_decomp = true;
    }
    const size_t M = comp_fields.size();
    if (comp_cnt != 1u || M < 2u || num_keys + M > TENZZA_AGG_MAX_KEYS ||
        (num_aggs > 1u && (any_non_decomp || comp_filter)) || (num_keys > 0u && comp_filter)) return false;

    DeviceTable base_in, agg_in;
    if (comp_via_proj && peeled_proj) {
        base_in = ExecuteExecNode(state, *peeled_proj->children[0]); EnsureHostTableUploadedToGpu(state, base_in);
        agg_in.row_count = base_in.row_count; agg_in.device_id = state.device_id; agg_in.bindings = peeled_proj->output_bindings;
        ShareFilterBitmaskMeta(base_in, agg_in); agg_in.columns.resize(peeled_proj->expressions.size());
        for (size_t s = 0u; s < peeled_proj->expressions.size(); ++s)
            if (peeled_proj->expressions[s] && peeled_proj->expressions[s]->return_type.id() != LogicalTypeId::STRUCT)
                agg_in.columns[s] = EvaluateExprOnGpu(state, base_in, *peeled_proj->expressions[s], ExprLoweringSite::PROJECTION);
    } else if (precomputed_input_or_null) { agg_in = ShareTable(*precomputed_input_or_null); base_in = ShareTable(agg_in); }
    else { agg_in = ExecuteExecNode(state, *node.children[0]); EnsureHostTableUploadedToGpu(state, agg_in); base_in = ShareTable(agg_in); }

    if (agg_in.row_count == 0ULL) { BuildEmptyCompositeAggResult(node, num_keys, num_aggs, state.device_id, out_table); return true; }

    const DeviceTable &fsrc = comp_via_proj ? base_in : agg_in;
    const ExecNode *fchild = (comp_via_proj && peeled_proj) ? peeled_proj->children[0].get()
                           : ((!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr);

    // Fast Path 1: Ungrouped single COUNT(DISTINCT row(a, b, ...)) -> 1 pass, materialize_keys=false.
    if (num_keys == 0u && num_aggs == 1u) {
        DeviceTable work; work.row_count = fsrc.row_count; work.device_id = state.device_id; ShareFilterBitmaskMeta(fsrc, work);
        if (comp_filter) {
            DeviceColumn fb = EvaluateExprOnGpu(state, agg_in, *comp_filter, ExprLoweringSite::AGG_INPUT);
            if (fb.dtype != TENZZA_DTYPE_BOOL) fb = CastColumnOnGpu(state, fb, LogicalType::BOOLEAN);
            DeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(fb, state.device_id);
            work.filter_bitmask = (work.has_filter_bitmask && !work.filter_bitmask.Empty())
                ? IntersectBitmasksOnGpu(work.filter_bitmask, fbits, work.row_count, state.device_id) : std::move(fbits);
            work.has_filter_bitmask = true; work.has_filter_surviving_count = false;
        }
        work.columns.reserve(M); std::vector<TenzzaAggKeySpec> kspecs(M);
        for (size_t i = 0u; i < M; ++i) {
            work.columns.push_back(MakeTemporalComparisonKey(state, EvaluateExprOnGpu(state, fsrc, *comp_fields[i], ExprLoweringSite::GROUP_BY_KEY)));
            kspecs[i] = TenzzaAggKeySpec{}; kspecs[i].col_idx = static_cast<uint32_t>(i);
        }
        std::vector<TenzzaAggSpec> aspecs(1u); aspecs[0] = TenzzaAggSpec{}; aspecs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        const uint64_t fp1_rows = (work.has_filter_bitmask && work.has_filter_surviving_count && work.filter_surviving_count <= work.row_count)
                                      ? work.filter_surviving_count : work.row_count;
        GroupedAggExecOptions opts; opts.estimated_ndv = ComputeCompositeDistinctNdv(state, fchild, comp_fields, fp1_rows, 0ULL);
        DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc res{};
        RunGroupedAggWithRetry(state, work, kspecs, aspecs, {LogicalType::BIGINT}, {TENZZA_DTYPE_I64}, {0ULL},
                               TENZZA_AGG_VARIANT_AUTO, false, &opts, d_rep, ok, oa, res);
        out_table = DeviceTable(); out_table.row_count = 1ULL; out_table.device_id = state.device_id; out_table.bindings = node.output_bindings;
        out_table.columns.push_back(MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(res.out_num_groups)), node.output_types[0], 1ULL, state.device_id));
        return true;
    }

    // Fast Path 2a: Defer 2-field packable fixed tuple to single-pass ExecuteAggregateNodeImpl.
    std::vector<DeviceColumn> efields; efields.reserve(M);
    for (size_t i = 0u; i < M; ++i)
        efields.push_back(MakeTemporalComparisonKey(state, EvaluateExprOnGpu(state, fsrc, *comp_fields[i], ExprLoweringSite::GROUP_BY_KEY)));
    if (!comp_via_proj && M == 2u) { DeviceColumn packed; if (TryPackTwoFieldStructToU64OnGpu(state, efields[0], efields[1], packed)) return false; }

    // Fast Path 2b: 2-stage grouped_agg_v2 on [g..., a, b, ...] -> [g...].
    DeviceTable s1; s1.row_count = agg_in.row_count; s1.device_id = state.device_id; ShareFilterBitmaskMeta(agg_in, s1);
    s1.columns.reserve(num_keys + M + num_aggs);
    std::vector<TenzzaAggKeySpec> s1_ks(num_keys + M);
    for (size_t k = 0u; k < num_keys; ++k) {
        s1.columns.push_back(MakeTemporalComparisonKey(state, EvaluateExprOnGpu(state, agg_in, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY)));
        s1_ks[k] = TenzzaAggKeySpec{}; s1_ks[k].col_idx = static_cast<uint32_t>(k);
    }
    for (size_t i = 0u; i < M; ++i) {
        s1.columns.push_back(std::move(efields[i]));
        s1_ks[num_keys + i] = TenzzaAggKeySpec{}; s1_ks[num_keys + i].col_idx = static_cast<uint32_t>(num_keys + i);
    }

    std::vector<TenzzaAggSpec> s1_as; std::vector<LogicalType> s1_at; std::vector<TenzzaDType> s1_adt; std::vector<uint64_t> s1_vc;
    std::vector<size_t> sib_to_s1(num_aggs, 0u); std::vector<int32_t> s2_ops(num_aggs, TENZZA_AGG_OP_COUNT_STAR);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (a == comp_idx) continue;
        const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string lname = CanonicalFuncName(agg);
        TenzzaAggSpec as{}; LogicalType at = agg.return_type; TenzzaDType adt = TENZZA_DTYPE_I64; uint64_t vc = 0ULL;
        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
            as.agg_op = TENZZA_AGG_OP_COUNT_STAR; at = LogicalType::BIGINT; s2_ops[a] = TENZZA_AGG_OP_SUM_I128;
        } else {
            DeviceColumn vcol = EvaluateExprOnGpu(state, agg_in, *agg.children[0], ExprLoweringSite::AGG_INPUT);
            if (lname == "count") { as.agg_op = TENZZA_AGG_OP_COUNT; at = LogicalType::BIGINT; s2_ops[a] = TENZZA_AGG_OP_SUM_I128; }
            else if (lname == "sum" || lname == "sum_no_overflow") {
                const bool is_f = (agg.return_type.id() == LogicalTypeId::DOUBLE || agg.return_type.id() == LogicalTypeId::FLOAT);
                if (is_f && vcol.logical_type.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(vcol.logical_type) > 0u)
                    vcol = CastColumnOnGpu(state, vcol, LogicalType::DOUBLE);
                as.agg_op = is_f ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128;
                at = is_f ? LogicalType::DOUBLE : LogicalType::HUGEINT; adt = is_f ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
                s2_ops[a] = as.agg_op;
            } else {
                as.agg_op = (lname == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, adt)) return false;
                if (adt == TENZZA_DTYPE_VARCHAR) vc = vcol.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vcol.byte_count);
                s2_ops[a] = as.agg_op;
            }
            as.value_col_idx = static_cast<uint32_t>(s1.columns.size()); s1.columns.push_back(std::move(vcol));
        }
        sib_to_s1[a] = s1_as.size(); s1_as.push_back(as); s1_at.push_back(at); s1_adt.push_back(adt); s1_vc.push_back(vc);
    }
    if (s1_as.empty()) { TenzzaAggSpec d{}; d.agg_op = TENZZA_AGG_OP_COUNT_STAR; s1_as.push_back(d); s1_at.push_back(LogicalType::BIGINT); s1_adt.push_back(TENZZA_DTYPE_I64); s1_vc.push_back(0ULL); }

    const uint64_t s1_rows = (s1.has_filter_bitmask && s1.has_filter_surviving_count && s1.filter_surviving_count <= s1.row_count) ? s1.filter_surviving_count : s1.row_count;
    GroupedAggExecOptions s1_opts;
    s1_opts.estimated_ndv = ComputeCompositeDistinctNdv(state, fchild, comp_fields, s1_rows, (num_keys > 0u) ? EstimateGroupedAggNdv(state, node, s1_rows) : 1ULL);
    DeviceBuffer s1_rep; std::vector<DeviceColumn> s1_ok, s1_oa; TenzzaAggResultDesc s1_res{};
    RunGroupedAggWithRetry(state, s1, s1_ks, s1_as, s1_at, s1_adt, s1_vc, TENZZA_AGG_VARIANT_AUTO, num_keys > 0u, &s1_opts, s1_rep, s1_ok, s1_oa, s1_res);
    const uint64_t s1_groups = s1_res.out_num_groups;
    if (s1_groups == 0ULL) { BuildEmptyCompositeAggResult(node, num_keys, num_aggs, state.device_id, out_table); return true; }

    DeviceTable s2; s2.row_count = s1_groups; s2.device_id = state.device_id;
    std::vector<TenzzaAggKeySpec> s2_ks(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) { s2.columns.push_back(std::move(s1_ok[k])); s2_ks[k] = TenzzaAggKeySpec{}; s2_ks[k].col_idx = static_cast<uint32_t>(k); }
    const size_t s2_base = s2.columns.size();
    for (size_t i = 0u; i < s1_oa.size(); ++i) s2.columns.push_back(std::move(s1_oa[i]));
    std::vector<TenzzaAggSpec> s2_as(num_aggs); std::vector<LogicalType> s2_at(num_aggs);
    std::vector<TenzzaDType> s2_adt(num_aggs); std::vector<uint64_t> s2_vc(num_aggs, 0ULL);
    for (size_t a = 0u; a < num_aggs; ++a) {
        s2_as[a] = TenzzaAggSpec{};
        if (a == comp_idx) { s2_as[a].agg_op = TENZZA_AGG_OP_COUNT_STAR; s2_at[a] = LogicalType::BIGINT; s2_adt[a] = TENZZA_DTYPE_I64; }
        else {
            const size_t si = sib_to_s1[a];
            s2_as[a].agg_op = s2_ops[a]; s2_as[a].value_col_idx = static_cast<uint32_t>(s2_base + si);
            s2_at[a] = (s2_ops[a] == TENZZA_AGG_OP_SUM_I128) ? LogicalType::HUGEINT : s1_at[si];
            s2_adt[a] = (s2_ops[a] == TENZZA_AGG_OP_SUM_I128) ? TENZZA_DTYPE_I128 : s1_adt[si];
            if (s2_adt[a] == TENZZA_DTYPE_VARCHAR) s2_vc[a] = std::max<uint64_t>(16ULL, s2.columns[s2_base + si].byte_count);
        }
    }
    GroupedAggExecOptions s2_opts; s2_opts.estimated_ndv = std::min<uint64_t>(s1_groups, EstimateGroupedAggNdv(state, node, s1_groups));
    DeviceBuffer s2_rep; std::vector<DeviceColumn> s2_ok, s2_oa; TenzzaAggResultDesc s2_res{};
    RunGroupedAggWithRetry(state, s2, s2_ks, s2_as, s2_at, s2_adt, s2_vc, TENZZA_AGG_VARIANT_AUTO, true, &s2_opts, s2_rep, s2_ok, s2_oa, s2_res);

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
        if (ac.dtype != tdt) ac = CastColumnOnGpu(state, ac, tt); else ac.logical_type = tt;
        out_table.columns.push_back(std::move(ac));
    }
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
