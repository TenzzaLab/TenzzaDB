// SPDX-License-Identifier: Apache-2.0
// Algebraic join rewrites for skewed residual SEMI/ANTI/MARK joins and
// disjunctive OR equi-joins (eliminating O(P * chain_len) and O(P * B) scans).
// Strict -std=c++11; ZERO TLS; ZERO optimizer/ includes; ZERO SC-07/SC-08 violations.

#include "executor/ops_join_residual_rewrite.hpp"
#include "executor/expr_eval.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_join_sip.hpp"

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/gpu_cost_model.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace join_sink_detail;

namespace {

enum ExprSideClass {
    SIDE_INVALID = 0, SIDE_CONST_ONLY = 1, SIDE_LEFT_ONLY = 2, SIDE_RIGHT_ONLY = 3, SIDE_BOTH = 4
};
ExprSideClass ClassifyExprSide(const Expression &expr, const std::unordered_set<uint64_t> &left_binds,
                               const std::unordered_set<uint64_t> &right_binds) {
    if (expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunction(expr)) return SIDE_INVALID;
    std::unordered_set<uint64_t> used;
    if (!CollectJoinColRefBindings(expr, used)) return SIDE_INVALID;
    bool has_left = false, has_right = false;
    for (auto it = used.begin(); it != used.end(); ++it) {
        const bool in_l = (left_binds.count(*it) != 0u), in_r = (right_binds.count(*it) != 0u);
        if (in_l && in_r) return SIDE_INVALID;
        if (in_l) has_left = true; else if (in_r) has_right = true; else return SIDE_INVALID;
    }
    if (has_left && has_right) return SIDE_BOTH;
    if (has_left) return SIDE_LEFT_ONLY;
    return has_right ? SIDE_RIGHT_ONLY : SIDE_CONST_ONLY;
}
bool BuildDisjointBindingSets(const DeviceTable &left_tbl, const DeviceTable &right_tbl,
                              std::unordered_set<uint64_t> &left_out, std::unordered_set<uint64_t> &right_out) {
    left_out.clear(); right_out.clear();
    for (size_t i = 0u; i < left_tbl.bindings.size(); ++i) left_out.insert(PackBindingKey(left_tbl.bindings[i]));
    for (size_t i = 0u; i < right_tbl.bindings.size(); ++i) {
        const uint64_t bk = PackBindingKey(right_tbl.bindings[i]);
        if (left_out.count(bk) != 0u) return false;
        right_out.insert(bk);
    }
    return true;
}
idx_t AllocateDisjointTableIndex(const DeviceTable &a, const DeviceTable &b) {
    idx_t max_ti = 0; bool any = false;
    for (size_t i = 0u; i < a.bindings.size(); ++i) {
        if (!any || a.bindings[i].table_index > max_ti) { max_ti = a.bindings[i].table_index; any = true; }
    }
    for (size_t i = 0u; i < b.bindings.size(); ++i) {
        if (!any || b.bindings[i].table_index > max_ti) { max_ti = b.bindings[i].table_index; any = true; }
    }
    return any ? (max_ti + 1) : static_cast<idx_t>(1);
}
bool IsExtremalGroupKeyType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    if (id == LogicalTypeId::SQLNULL || id == LogicalTypeId::INTERVAL || id == LogicalTypeId::LIST || id == LogicalTypeId::STRUCT ||
        id == LogicalTypeId::MAP || id == LogicalTypeId::ARRAY) { return false; }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    return TryMapLogicalTypeToBridgeDType(lt, dt);
}
bool IsExtremalValueType(const LogicalType &lt) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!IsExtremalGroupKeyType(lt) || !TryMapLogicalTypeToBridgeDType(lt, dt)) return false;
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL ||
           dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_I128 || dt == TENZZA_DTYPE_VARCHAR;
}
bool IsOrderOrNeqComparison(ExpressionType cmp) {
    return cmp == ExpressionType::COMPARE_LESSTHAN || cmp == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
           cmp == ExpressionType::COMPARE_GREATERTHAN || cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO ||
           cmp == ExpressionType::COMPARE_NOTEQUAL;
}
void FlattenConjunctionOrExprs(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_OR) {
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (conj.children[i]) FlattenConjunctionOrExprs(*conj.children[i], out);
            }
            return;
        }
    }
    out.push_back(&expr);
}
TenzzaColumnView MakeValidityView(const DeviceBuffer &bits, uint64_t row_count) {
    TenzzaColumnView v{};
    v.d_valid_bits = bits.As<uint64_t>(); v.row_count = row_count; v.dtype = TENZZA_DTYPE_U8;
    v.storage_kind = TENZZA_STORAGE_FLAT; v.has_nulls = 1u;
    return v;
}
DeviceBuffer BuildValidityBitmaskOpOnGpu(ExecRuntimeState &state, TenzzaElementwiseOp op, const DeviceBuffer &lhs_bits,
                                         const DeviceBuffer *rhs_bits_opt, uint64_t row_count, const char *label) {
    DeviceBuffer out_bits(BitmaskWordCount(row_count) * sizeof(uint64_t), state.device_id);
    if (row_count == 0ULL) return out_bits;
    const TenzzaColumnView v_lhs = MakeValidityView(lhs_bits, row_count);
    TenzzaColumnView v_rhs{};
    if (rhs_bits_opt != nullptr) v_rhs = MakeValidityView(*rhs_bits_opt, row_count);
    TenzzaColumnView v_out = MakeValidityView(out_bits, row_count);
    CheckPrimStatus(GetPrimitivesApi().elementwise_where(op, nullptr, &v_lhs, (rhs_bits_opt != nullptr) ? &v_rhs : nullptr, 0LL,
                        0LL, &v_out, state.device_id), label);
    state.RecordKernelLaunch(1ULL);
    return out_bits;
}
DeviceBuffer BuildNotNullMaskForColOnGpu(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceTable one; one.row_count = col.row_count; one.device_id = state.device_id; one.columns.push_back(ShareColumn(col));
    unique_ptr<BoundOperatorExpression> pred = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NOT_NULL, LogicalType::BOOLEAN);
    pred->children.push_back(make_uniq<BoundReferenceExpression>(col.logical_type, 0u));
    DeviceColumn bcol = EvaluateExprOnGpu(state, one, *pred, ExprLoweringSite::WHERE_FILTER);
    DeviceBuffer bits = PackBoolColumnToBitmaskOnGpu(bcol, state.device_id); state.RecordKernelLaunch(1ULL);
    return bits;
}
DeviceColumn BuildMarkNullOrFalseColOnGpu(ExecRuntimeState &state, const DeviceColumn &cnt_star, const DeviceColumn &cnt_bv) {
    TenzzaExprProgramDesc prog{};
    prog.num_instructions = 6u; prog.output_reg = 5u; prog.output_dtype = TENZZA_DTYPE_BOOL; prog.num_inputs = 2u; prog.max_live_regs = 6u;
    SetJoinInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
    SetJoinInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_I64);
    SetJoinInstr(prog.instructions[2], TENZZA_EOP_GREATER_THAN, 2, 0, 1, 0, TENZZA_DTYPE_BOOL);
    SetJoinInstr(prog.instructions[3], TENZZA_EOP_CONSTANT, 3, 0, 0, 0, TENZZA_DTYPE_BOOL, 0LL); prog.instructions[3].flags = 1u;
    SetJoinInstr(prog.instructions[4], TENZZA_EOP_CONSTANT, 4, 0, 0, 0, TENZZA_DTYPE_BOOL, 0LL);
    SetJoinInstr(prog.instructions[5], TENZZA_EOP_CASE_WHEN, 5, 2, 3, 4, TENZZA_DTYPE_BOOL); std::vector<const DeviceColumn *> inputs;
    inputs.push_back(&cnt_star); inputs.push_back(&cnt_bv);
    return RunCompiledProgramOnGpu(state, prog, inputs, LogicalType::BOOLEAN);
}
DeviceColumn CombineMarkBoolOrOnGpu(ExecRuntimeState &state, const DeviceColumn &a, const DeviceColumn &b) {
    TenzzaExprProgramDesc prog{};
    prog.num_instructions = 3u; prog.output_reg = 2u; prog.output_dtype = TENZZA_DTYPE_BOOL; prog.num_inputs = 2u; prog.max_live_regs = 3u;
    SetJoinInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_BOOL);
    SetJoinInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_BOOL);
    SetJoinInstr(prog.instructions[2], TENZZA_EOP_OR, 2, 0, 1, 0, TENZZA_DTYPE_BOOL); std::vector<const DeviceColumn *> inputs;
    inputs.push_back(&a); inputs.push_back(&b);
    return RunCompiledProgramOnGpu(state, prog, inputs, LogicalType::BOOLEAN);
}
struct DisjunctiveBranchPlan {
    std::vector<ExecJoinCondSpec> equi_conds; std::vector<const Expression *> extra_preds; std::vector<const Expression *> all_conjuncts;
    bool pure_equi;
    DisjunctiveBranchPlan() : pure_equi(true) {}
};
void CopyEquiConds(const std::vector<ExecJoinCondSpec> &src, std::vector<ExecJoinCondSpec> &dst) {
    dst.reserve(src.size());
    for (size_t k = 0u; k < src.size(); ++k) {
        ExecJoinCondSpec jc; jc.comparison = src[k].comparison; jc.left = src[k].left->Copy(); jc.right = src[k].right->Copy();
        dst.push_back(std::move(jc));
    }
}
bool EvalDisjunctiveSemiAntiOnGpu(ExecRuntimeState &state, const ExecNode &node,
                                  const DeviceTable &lhs_table, const DeviceTable &rhs_table, bool is_semi, bool flipped_sides,
                                  const std::vector<DisjunctiveBranchPlan> &branches, const std::vector<const Expression *> &shared_and,
                                  const LateProbePayloadOverride *late_override, int rewrite_depth, DeviceTable &out_table);

// ============================================================================
// Deliverable 1A: Algebraic Extremal / Distinct-2 Rewrite for Residual
// SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI / MARK Joins
// ============================================================================
struct ExtractedEquiKey {
    const Expression *probe_expr; const Expression *build_expr; bool is_ndf;
    ExtractedEquiKey() : probe_expr(nullptr), build_expr(nullptr), is_ndf(false) {}
};
bool TryExecuteSemiAntiMarkExtremalRewrite(ExecRuntimeState &state, const ExecNode &node,
                                           const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                           TenzzaJoinKind join_kind, bool flipped_sides, const LateProbePayloadOverride *late_override,
                                           int rewrite_depth, JoinLateMatContext *late_mat_opt, DeviceTable &out_table) {
    if (join_kind != TENZZA_JOIN_SEMI && join_kind != TENZZA_JOIN_ANTI && join_kind != TENZZA_JOIN_MARK) return false;
    const DeviceTable &probe_src = flipped_sides ? rhs_table : lhs_table; const DeviceTable &build_src = flipped_sides ? lhs_table : rhs_table;
    if (build_src.row_count < 2ULL || probe_src.row_count == 0ULL || build_src.has_filter_bitmask) return false;
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    if (!ShouldUseResidualJoinBuildGroupRewrite(hw, build_src.row_count, probe_src.row_count)) return false;
    std::unordered_set<uint64_t> probe_binds, build_binds;
    if (!BuildDisjointBindingSets(probe_src, build_src, probe_binds, build_binds)) return false;
    std::vector<ExtractedEquiKey> equi_keys; const Expression *res_probe_expr = nullptr, *res_build_expr = nullptr;
    ExpressionType res_cmp_op = ExpressionType::INVALID; size_t non_equi_count = 0u;
    auto classify_term = [&](const Expression *pe, const Expression *be, ExpressionType cmp) -> bool {
        if (cmp == ExpressionType::COMPARE_EQUAL || cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            ExtractedEquiKey ek; ek.probe_expr = pe; ek.build_expr = be;
            ek.is_ndf = (cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM); equi_keys.push_back(ek);
            return true;
        }
        if (IsOrderOrNeqComparison(cmp) && non_equi_count == 0u) {
            res_probe_expr = pe; res_build_expr = be; res_cmp_op = cmp; ++non_equi_count;
            return true;
        }
        return false;
    };
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        if (!cond.left || !cond.right) return false;
        const Expression *pe = flipped_sides ? cond.right.get() : cond.left.get();
        const Expression *be = flipped_sides ? cond.left.get() : cond.right.get();
        const ExprSideClass ps = ClassifyExprSide(*pe, probe_binds, build_binds);
        const ExprSideClass bs = ClassifyExprSide(*be, probe_binds, build_binds);
        if ((ps != SIDE_LEFT_ONLY && ps != SIDE_CONST_ONLY) || (bs != SIDE_RIGHT_ONLY && bs != SIDE_CONST_ONLY)) return false;
        const ExpressionType cmp = flipped_sides ? FlipGpuComparisonType(cond.comparison) : cond.comparison;
        if (!classify_term(pe, be, cmp)) return false;
    }
    if (node.join_predicate != nullptr) {
        std::vector<const Expression *> conjuncts; FlattenConjunctionAndExprs(*node.join_predicate, conjuncts);
        for (size_t i = 0u; i < conjuncts.size(); ++i) {
            const Expression *c = conjuncts[i];
            if (!c || c->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) return false;
            const BoundComparisonExpression &bc = c->Cast<BoundComparisonExpression>();
            if (!bc.left || !bc.right) return false;
            const ExprSideClass ls = ClassifyExprSide(*bc.left, probe_binds, build_binds);
            const ExprSideClass rs = ClassifyExprSide(*bc.right, probe_binds, build_binds); const Expression *pe = nullptr, *be = nullptr;
            ExpressionType cmp = bc.GetExpressionType();
            if ((ls == SIDE_LEFT_ONLY || ls == SIDE_CONST_ONLY) && rs == SIDE_RIGHT_ONLY) {
                pe = bc.left.get(); be = bc.right.get();
            } else if (ls == SIDE_RIGHT_ONLY && (rs == SIDE_LEFT_ONLY || rs == SIDE_CONST_ONLY)) {
                pe = bc.right.get(); be = bc.left.get(); cmp = FlipGpuComparisonType(cmp);
            } else { return false; }
            if (!classify_term(pe, be, cmp)) return false;
        }
    }
    if (equi_keys.empty() || equi_keys.size() > TENZZA_AGG_MAX_KEYS ||
        equi_keys.size() > TENZZA_JOIN_MAX_KEYS || non_equi_count != 1u || !res_probe_expr || !res_build_expr) { return false; }
    for (size_t k = 0u; k < equi_keys.size(); ++k) {
        CheckNonBinaryCollationOrThrow(*equi_keys[k].probe_expr); CheckNonBinaryCollationOrThrow(*equi_keys[k].build_expr);
        if (equi_keys[k].probe_expr->return_type != equi_keys[k].build_expr->return_type ||
            !IsExtremalGroupKeyType(equi_keys[k].probe_expr->return_type)) { return false; }
    }
    CheckNonBinaryCollationOrThrow(*res_probe_expr); CheckNonBinaryCollationOrThrow(*res_build_expr);
    const LogicalType val_type = res_probe_expr->return_type; TenzzaDType val_dtype = TENZZA_DTYPE_I64;
    if (val_type != res_build_expr->return_type || !IsExtremalValueType(val_type) || !TryMapLogicalTypeToBridgeDType(val_type, val_dtype)) {
        return false;
    }
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK);
    if (val_dtype == TENZZA_DTYPE_VARCHAR && is_mark && res_cmp_op == ExpressionType::COMPARE_NOTEQUAL) return false;
    if (probe_src.has_filter_bitmask && (is_mark || val_dtype == TENZZA_DTYPE_I128 || val_dtype == TENZZA_DTYPE_VARCHAR)) return false;
    const size_t nk = equi_keys.size(); DeviceTable agg_in; agg_in.row_count = build_src.row_count; agg_in.device_id = state.device_id;
    agg_in.columns.reserve(nk + 1u); std::vector<LogicalType> eff_key_types; eff_key_types.reserve(nk);
    for (size_t k = 0u; k < nk; ++k) {
        DeviceColumn bk = EvaluateExprOnGpu(state, build_src, *equi_keys[k].build_expr, ExprLoweringSite::GROUP_BY_KEY);
        if (bk.logical_type != equi_keys[k].probe_expr->return_type) bk = CastColumnOnGpu(state, bk, equi_keys[k].probe_expr->return_type);
        eff_key_types.push_back(bk.logical_type); agg_in.columns.push_back(std::move(bk));
    }
    DeviceColumn bv = EvaluateExprOnGpu(state, build_src, *res_build_expr, ExprLoweringSite::AGG_INPUT);
    if (bv.logical_type != val_type) bv = CastColumnOnGpu(state, bv, val_type);
    const bool bv_may_have_nulls = (!bv.IsFlat() || bv.has_nulls); agg_in.columns.push_back(std::move(bv)); bool empty_after_prefilter = false;
    if (!is_mark) {
        DeviceBuffer pre_mask; bool has_pre_mask = false;
        auto intersect_not_null = [&](const DeviceColumn &col) {
            if (col.IsFlat() && !col.has_nulls) return;
            DeviceBuffer m = BuildNotNullMaskForColOnGpu(state, col);
            pre_mask = has_pre_mask ? IntersectBitmasksOnGpu(pre_mask, m, agg_in.row_count, state.device_id) : std::move(m); has_pre_mask = true;
        };
        intersect_not_null(agg_in.columns[nk]);
        for (size_t k = 0u; k < nk; ++k) {
            if (!equi_keys[k].is_ndf) intersect_not_null(agg_in.columns[k]);
        }
        if (has_pre_mask) {
            uint64_t surv = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, pre_mask, agg_in.row_count, surv)) {
                if (surv == 0ULL) empty_after_prefilter = true;
                else if (surv < agg_in.row_count) {
                    agg_in.has_filter_bitmask = true; agg_in.filter_bitmask = std::move(pre_mask);
                    agg_in.has_filter_surviving_count = true; agg_in.filter_surviving_count = surv;
                }
            } else { agg_in.has_filter_bitmask = true; agg_in.filter_bitmask = std::move(pre_mask); }
        }
    }
    // Tier-2 probe-side Bloom prefilter when build >> probe (disabled under Tier1Base!).
    uint64_t post_bloom_ndv_hint = 0ULL; const uint64_t eff_build_rows = EffectiveObservedRows(agg_in);
    const NativeAnalyticalApiTable &japi = GetNativeAnalyticalApi();
    const bool allow_bloom = !IsJoinTier1Base(state, &node.phys_plan) &&
        (!node.phys_plan.cost_selected || node.phys_plan.aqe_fallback.allow_runtime_sip);
    if (!is_mark && !empty_after_prefilter && allow_bloom && !probe_src.has_filter_bitmask &&
        probe_src.row_count > 0ULL && eff_build_rows >= 262144ULL &&
        eff_build_rows >= probe_src.row_count * 4ULL && japi.join_bloom_build != nullptr && japi.join_bloom_probe_bitmask != nullptr &&
        EvaluateSipPushdownBenefit(hw, probe_src.row_count, eff_build_rows)) {
        bool all_scalar_eq = !equi_keys.empty();
        for (size_t k = 0u; k < nk && all_scalar_eq; ++k) {
            if (equi_keys[k].is_ndf || !IsScalarFixedSipKeyDType(agg_in.columns[k].dtype)) all_scalar_eq = false;
        }
        if (all_scalar_eq) {
            std::vector<DeviceColumn> pkeys; std::vector<TenzzaColumnView> pviews; std::vector<TenzzaJoinKeySpec> bkspecs; bool pkeys_ok = true;
            for (size_t k = 0u; k < nk; ++k) {
                DeviceColumn pk = EvaluateExprOnGpu(state, probe_src, *equi_keys[k].probe_expr, ExprLoweringSite::JOIN_RESIDUAL);
                if (pk.row_count != probe_src.row_count || pk.dtype != agg_in.columns[k].dtype) { pkeys_ok = false; break; }
                if (JoinNeedsFlatKey(pk, state.device_id, false)) EnsureFlatOnGpu(pk, state.device_id);
                pviews.push_back(pk.MakeViewAllowIndexed()); pkeys.push_back(std::move(pk));
                TenzzaJoinKeySpec ks{};
                ks.build_col_idx = static_cast<uint32_t>(k); ks.probe_col_idx = static_cast<uint32_t>(k); bkspecs.push_back(ks);
            }
            if (pkeys_ok) {
                TenzzaTableDesc pdesc{};
                pdesc.num_cols = static_cast<uint32_t>(pviews.size()); pdesc.row_count = probe_src.row_count; pdesc.cols = &pviews[0];
                ScopedSipBloomFilter pbloom;
                if (japi.join_bloom_build(&pdesc, &bkspecs[0], static_cast<uint32_t>(nk), &pbloom.handle, state.device_id) == TENZZA_JOIN_OK) {
                    pbloom.active = true; state.RecordKernelLaunch(1ULL);
                    if (pbloom.handle.bloom_fp_pct <= 50u) {
                        std::vector<DeviceColumn> bflat(nk); std::vector<TenzzaColumnView> bviews;
                        for (size_t k = 0u; k < nk; ++k) {
                            if (JoinNeedsFlatKey(agg_in.columns[k], state.device_id, false)) {
                                bflat[k] = MaterializeStoreRefToFlatOnGpu(agg_in.columns[k], state.device_id);
                                bviews.push_back(bflat[k].MakeViewAllowIndexed());
                            } else { bviews.push_back(agg_in.columns[k].MakeViewAllowIndexed()); }
                        }
                        TenzzaTableDesc bdesc{};
                        bdesc.num_cols = static_cast<uint32_t>(bviews.size()); bdesc.row_count = agg_in.row_count; bdesc.cols = &bviews[0];
                        DeviceBuffer d_bmask(BitmaskWordCount(agg_in.row_count) * sizeof(uint64_t), state.device_id); uint64_t bsurv = 0ULL;
                        const uint64_t *d_in_mask = agg_in.has_filter_bitmask ? agg_in.filter_bitmask.As<uint64_t>() : nullptr;
                        if (japi.join_bloom_probe_bitmask(&pbloom.handle, &bdesc, &bkspecs[0], static_cast<uint32_t>(nk), d_in_mask,
                                                          d_bmask.As<uint64_t>(), &bsurv, state.device_id) == TENZZA_JOIN_OK) {
                            state.RecordKernelLaunch(1ULL);
                            if (bsurv == 0ULL) empty_after_prefilter = true;
                            else if (bsurv < agg_in.row_count) {
                                agg_in.has_filter_bitmask = true; agg_in.filter_bitmask = std::move(d_bmask);
                                agg_in.has_filter_surviving_count = true; agg_in.filter_surviving_count = bsurv;
                                post_bloom_ndv_hint = std::min<uint64_t>(bsurv, probe_src.row_count * 2ULL);
                            }
                        }
                    }
                }
            }
        }
    }
    const bool is_neq = (res_cmp_op == ExpressionType::COMPARE_NOTEQUAL);
    const bool need_max_only = (res_cmp_op == ExpressionType::COMPARE_LESSTHAN || res_cmp_op == ExpressionType::COMPARE_LESSTHANOREQUALTO);
    const bool track_mark_nulls = is_mark && bv_may_have_nulls; std::vector<DeviceColumn> out_key_cols, out_agg_cols; uint64_t out_groups = 0ULL;
    if (!empty_after_prefilter) {
        std::vector<TenzzaAggKeySpec> key_specs(nk);
        for (size_t k = 0u; k < nk; ++k) {
            std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec)); key_specs[k].col_idx = static_cast<uint32_t>(k);
        }
        std::vector<TenzzaAggSpec> agg_specs; std::vector<LogicalType> agg_types; std::vector<TenzzaDType> agg_dtypes;
        std::vector<uint64_t> agg_vcaps;
        auto push_agg = [&](TenzzaAggOpKind op, uint32_t col_idx, const LogicalType &lt, TenzzaDType dt) {
            TenzzaAggSpec as{};
            as.agg_op = static_cast<int32_t>(op); as.value_col_idx = col_idx;
            agg_specs.push_back(as); agg_types.push_back(lt); agg_dtypes.push_back(dt);
            agg_vcaps.push_back((dt == TENZZA_DTYPE_VARCHAR) ? 4096ULL : 0ULL);
        };
        if (is_neq) {
            push_agg(TENZZA_AGG_OP_MIN, static_cast<uint32_t>(nk), val_type, val_dtype);
            push_agg(TENZZA_AGG_OP_MAX, static_cast<uint32_t>(nk), val_type, val_dtype);
        } else { push_agg(need_max_only ? TENZZA_AGG_OP_MAX : TENZZA_AGG_OP_MIN, static_cast<uint32_t>(nk), val_type, val_dtype); }
        if (track_mark_nulls) {
            push_agg(TENZZA_AGG_OP_COUNT_STAR, 0u, LogicalType::BIGINT, TENZZA_DTYPE_I64);
            push_agg(TENZZA_AGG_OP_COUNT, static_cast<uint32_t>(nk), LogicalType::BIGINT, TENZZA_DTYPE_I64);
        }
        DeviceBuffer d_rep_ids;
        TenzzaAggResultDesc res_desc{};
        GroupedAggExecOptions gopts; gopts.estimated_ndv = post_bloom_ndv_hint;
        RunGroupedAggWithRetry(state, agg_in, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps, TENZZA_AGG_VARIANT_AUTO, true,
                               post_bloom_ndv_hint > 0ULL ? &gopts : nullptr, d_rep_ids, out_key_cols, out_agg_cols, res_desc);
        out_groups = res_desc.out_num_groups;
    }
    const idx_t synth_build_ti = AllocateDisjointTableIndex(probe_src, build_src); DeviceTable red_build;
    red_build.row_count = out_groups; red_build.device_id = state.device_id; const size_t ext_cnt = is_neq ? 2u : 1u;
    if (out_groups == 0ULL) {
        for (size_t k = 0u; k < nk; ++k) {
            TenzzaDType kdt = TENZZA_DTYPE_I64; TryMapLogicalTypeToBridgeDType(eff_key_types[k], kdt);
            red_build.columns.push_back(AllocateDeviceColumn(eff_key_types[k], kdt, 0ULL, 0ULL, true, state.device_id));
            red_build.bindings.push_back(ColumnBinding(synth_build_ti, static_cast<idx_t>(k)));
        }
        for (size_t e = 0u; e < ext_cnt; ++e) {
            red_build.columns.push_back(AllocateDeviceColumn(val_type, val_dtype, 0ULL, 0ULL, true, state.device_id));
            red_build.bindings.push_back(ColumnBinding(synth_build_ti, static_cast<idx_t>(nk + e)));
        }
    } else {
        for (size_t k = 0u; k < nk; ++k) {
            red_build.columns.push_back(std::move(out_key_cols[k]));
            red_build.bindings.push_back(ColumnBinding(synth_build_ti, static_cast<idx_t>(k)));
        }
        for (size_t e = 0u; e < ext_cnt; ++e) {
            red_build.columns.push_back(std::move(out_agg_cols[e]));
            red_build.bindings.push_back(ColumnBinding(synth_build_ti, static_cast<idx_t>(nk + e)));
        }
    }
    bool has_mark_null_col = false; const ColumnBinding mark_null_bind(synth_build_ti, static_cast<idx_t>(nk + ext_cnt));
    if (track_mark_nulls && out_groups > 0ULL) {
        DeviceColumn null_or_false = BuildMarkNullOrFalseColOnGpu(state, out_agg_cols[ext_cnt], out_agg_cols[ext_cnt + 1u]);
        if (null_or_false.has_nulls) {
            red_build.columns.push_back(std::move(null_or_false)); red_build.bindings.push_back(mark_null_bind); has_mark_null_col = true;
        }
    }
    DeviceTable eff_probe = ShareTable(probe_src); unique_ptr<Expression> eff_probe_val_expr; bool added_probe_val_col = false;
    if (res_probe_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF || probe_src.has_filter_bitmask) {
        eff_probe_val_expr = res_probe_expr->Copy();
    } else {
        DeviceColumn pv_col = EvaluateExprOnGpu(state, probe_src, *res_probe_expr, ExprLoweringSite::JOIN_RESIDUAL);
        if (pv_col.logical_type != val_type) pv_col = CastColumnOnGpu(state, pv_col, val_type);
        const ColumnBinding pv_bind(synth_build_ti + 1, 0); eff_probe.columns.push_back(std::move(pv_col)); eff_probe.bindings.push_back(pv_bind);
        eff_probe_val_expr = make_uniq<BoundColumnRefExpression>(val_type, pv_bind); added_probe_val_col = true;
    }
    ExecNode synth_node; synth_node.kind = ExecNodeKind::COMPARISON_JOIN; synth_node.join_type = node.join_type;
    synth_node.output_bindings = node.output_bindings; synth_node.output_types = node.output_types;
    synth_node.left_projection_map = node.left_projection_map;
    synth_node.right_projection_map = node.right_projection_map; synth_node.mark_index = node.mark_index; synth_node.phys_plan = node.phys_plan;
    const bool has_probe_late_ov = (late_override != nullptr) &&
        (flipped_sides ? (late_override->orig_rhs != nullptr && late_override->d_rhs_orig_ids != nullptr)
                       : (late_override->orig_lhs != nullptr && late_override->d_lhs_orig_ids != nullptr));
    if (added_probe_val_col && !has_probe_late_ov) {
        vector<idx_t> &pmap = flipped_sides ? synth_node.right_projection_map : synth_node.left_projection_map;
        if (pmap.empty()) {
            for (size_t c = 0u; c < probe_src.columns.size(); ++c) pmap.push_back(static_cast<idx_t>(c));
        }
    }
    synth_node.join_conditions.reserve(nk + 1u);
    for (size_t k = 0u; k < nk; ++k) {
        ExecJoinCondSpec jc; jc.comparison = equi_keys[k].is_ndf ? ExpressionType::COMPARE_NOT_DISTINCT_FROM : ExpressionType::COMPARE_EQUAL;
        unique_ptr<Expression> b_ref = make_uniq<BoundColumnRefExpression>(eff_key_types[k], ColumnBinding(synth_build_ti, static_cast<idx_t>(k)));
        unique_ptr<Expression> p_cp = equi_keys[k].probe_expr->Copy();
        jc.left = flipped_sides ? std::move(b_ref) : std::move(p_cp); jc.right = flipped_sides ? std::move(p_cp) : std::move(b_ref);
        synth_node.join_conditions.push_back(std::move(jc));
    }
    const ColumnBinding ext0_bind(synth_build_ti, static_cast<idx_t>(nk));
    const ColumnBinding ext1_bind(synth_build_ti, static_cast<idx_t>(nk + 1u));
    if (val_dtype == TENZZA_DTYPE_VARCHAR) {
        if (has_mark_null_col) return false;
        if (is_neq && out_groups > 0ULL) {
            std::vector<DisjunctiveBranchPlan> vbranches(2u);
            for (size_t b = 0u; b < 2u; ++b) {
                vbranches[b].pure_equi = false; CopyEquiConds(synth_node.join_conditions, vbranches[b].equi_conds); ExecJoinCondSpec rc;
                rc.comparison = ExpressionType::COMPARE_NOTEQUAL;
                unique_ptr<Expression> b_ref = make_uniq<BoundColumnRefExpression>(val_type, (b == 0u) ? ext0_bind : ext1_bind);
                unique_ptr<Expression> p_cp = eff_probe_val_expr->Copy(); rc.left = flipped_sides ? std::move(b_ref) : std::move(p_cp);
                rc.right = flipped_sides ? std::move(p_cp) : std::move(b_ref); vbranches[b].equi_conds.push_back(std::move(rc));
            }
            std::vector<const Expression *> no_shared;
            return EvalDisjunctiveSemiAntiOnGpu(state, synth_node, flipped_sides ? red_build : eff_probe,
                flipped_sides ? eff_probe : red_build, (join_kind == TENZZA_JOIN_SEMI),
                flipped_sides, vbranches, no_shared, late_override, rewrite_depth + 1, out_table);
        }
        ExecJoinCondSpec rc; rc.comparison = flipped_sides ? FlipGpuComparisonType(res_cmp_op) : res_cmp_op;
        unique_ptr<Expression> b_ref = make_uniq<BoundColumnRefExpression>(val_type, ext0_bind);
        rc.left = flipped_sides ? std::move(b_ref) : std::move(eff_probe_val_expr);
        rc.right = flipped_sides ? std::move(eff_probe_val_expr) : std::move(b_ref); synth_node.join_conditions.push_back(std::move(rc));
    } else {
        unique_ptr<Expression> pred;
        if (is_neq) {
            unique_ptr<BoundConjunctionExpression> disj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
            disj->children.push_back(make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_NOTEQUAL, eff_probe_val_expr->Copy(),
                make_uniq<BoundColumnRefExpression>(val_type, ext0_bind)));
            disj->children.push_back(make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_NOTEQUAL, std::move(eff_probe_val_expr),
                make_uniq<BoundColumnRefExpression>(val_type, ext1_bind)));
            if (has_mark_null_col) disj->children.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, mark_null_bind));
            pred = std::move(disj);
        } else {
            unique_ptr<BoundComparisonExpression> cmp = make_uniq<BoundComparisonExpression>(res_cmp_op, std::move(eff_probe_val_expr),
                make_uniq<BoundColumnRefExpression>(val_type, ext0_bind));
            if (has_mark_null_col) {
                unique_ptr<BoundConjunctionExpression> disj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
                disj->children.push_back(std::move(cmp));
                disj->children.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, mark_null_bind)); pred = std::move(disj);
            } else { pred = std::move(cmp); }
        }
        synth_node.join_predicate = std::move(pred);
    }
    JoinExecOptions sub_opts; sub_opts.late_override = late_override; sub_opts.late_mat_opt = late_mat_opt;
    sub_opts.rewrite_depth = rewrite_depth + 1;
    out_table = flipped_sides ? GpuJoinProbeOp::ExecuteJoinOnTables(state, synth_node, red_build, eff_probe, sub_opts)
                    : GpuJoinProbeOp::ExecuteJoinOnTables(state, synth_node, eff_probe, red_build, sub_opts);
    return true;
}

// ============================================================================
// Deliverable 1B: Build-Tuple Deduplication for Multi-Term Residual SEMI/ANTI/MARK
// ============================================================================
bool TryExecuteSemiAntiBuildTupleDedup(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table,
                                       const DeviceTable &rhs_table, TenzzaJoinKind join_kind, bool flipped_sides,
                                       const LateProbePayloadOverride *late_override,
                                       int rewrite_depth, JoinLateMatContext *late_mat_opt, DeviceTable &out_table) {
    if (join_kind != TENZZA_JOIN_SEMI && join_kind != TENZZA_JOIN_ANTI && join_kind != TENZZA_JOIN_MARK) return false;
    const DeviceTable &probe_src = flipped_sides ? rhs_table : lhs_table; const DeviceTable &build_src = flipped_sides ? lhs_table : rhs_table;
    if (build_src.row_count < 32768ULL || probe_src.row_count == 0ULL || build_src.has_filter_bitmask) return false;
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    if (!ShouldUseResidualJoinBuildGroupRewrite(hw, build_src.row_count, probe_src.row_count)) return false;
    bool has_residual = (node.join_predicate != nullptr);
    for (size_t k = 0u; !has_residual && k < node.join_conditions.size(); ++k) {
        const ExpressionType cmp = node.join_conditions[k].comparison;
        if (cmp != ExpressionType::COMPARE_EQUAL && cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) has_residual = true;
    }
    if (!has_residual) return false;
    std::unordered_set<uint64_t> ref_binds;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const Expression *be = flipped_sides ? node.join_conditions[k].left.get() : node.join_conditions[k].right.get();
        if (!be || !CollectJoinColRefBindings(*be, ref_binds)) return false;
    }
    if (node.join_predicate != nullptr && !CollectJoinColRefBindings(*node.join_predicate, ref_binds)) return false;
    DeviceTable slim_build; slim_build.row_count = build_src.row_count; slim_build.device_id = build_src.device_id; std::vector<idx_t> key_indices;
    for (size_t c = 0u; c < build_src.bindings.size() && c < build_src.columns.size(); ++c) {
        if (ref_binds.count(PackBindingKey(build_src.bindings[c])) == 0u) continue;
        if (build_src.columns[c].logical_type.id() == LogicalTypeId::SQLNULL || build_src.columns[c].IsNativeNested()) return false;
        key_indices.push_back(static_cast<idx_t>(slim_build.columns.size())); slim_build.bindings.push_back(build_src.bindings[c]);
        slim_build.columns.push_back(ShareColumn(build_src.columns[c]));
    }
    if (slim_build.columns.empty()) return false;
    DeviceTable dedup_build = DeduplicateTableOnGpu(state, slim_build, key_indices); JoinExecOptions sub_opts;
    sub_opts.late_override = late_override; sub_opts.late_mat_opt = late_mat_opt; sub_opts.rewrite_depth = rewrite_depth + 1;
    out_table = flipped_sides ? GpuJoinProbeOp::ExecuteJoinOnTables(state, node, dedup_build, probe_src, sub_opts)
                    : GpuJoinProbeOp::ExecuteJoinOnTables(state, node, probe_src, dedup_build, sub_opts);
    return true;
}

// ============================================================================
// Deliverable 2: Disjunctive OR Equi-Join Decomposition (O(P + B) Hash Branches)
// ============================================================================
unique_ptr<Expression> TryMakeNotTrueExpr(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() != ExpressionType::CONJUNCTION_AND) return nullptr;
        unique_ptr<BoundConjunctionExpression> disj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i]) return nullptr;
            unique_ptr<Expression> sub = TryMakeNotTrueExpr(*conj.children[i]);
            if (!sub) return nullptr;
            disj->children.push_back(std::move(sub));
        }
        return std::move(disj);
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) return nullptr;
    const BoundComparisonExpression &bc = expr.Cast<BoundComparisonExpression>();
    if (!bc.left || !bc.right) return nullptr;
    const ExpressionType cmp = bc.GetExpressionType();
    if (cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
        return make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_DISTINCT_FROM, bc.left->Copy(), bc.right->Copy());
    }
    if (cmp == ExpressionType::COMPARE_DISTINCT_FROM) {
        return make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_NOT_DISTINCT_FROM, bc.left->Copy(), bc.right->Copy());
    }
    ExpressionType neg_cmp = ExpressionType::INVALID;
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL: neg_cmp = ExpressionType::COMPARE_NOTEQUAL; break;
    case ExpressionType::COMPARE_NOTEQUAL: neg_cmp = ExpressionType::COMPARE_EQUAL; break;
    case ExpressionType::COMPARE_LESSTHAN: neg_cmp = ExpressionType::COMPARE_GREATERTHANOREQUALTO; break;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: neg_cmp = ExpressionType::COMPARE_GREATERTHAN; break;
    case ExpressionType::COMPARE_GREATERTHAN: neg_cmp = ExpressionType::COMPARE_LESSTHANOREQUALTO; break;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: neg_cmp = ExpressionType::COMPARE_LESSTHAN; break;
    default: return nullptr;
    }
    unique_ptr<BoundOperatorExpression> l_null = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
    l_null->children.push_back(bc.left->Copy());
    unique_ptr<BoundOperatorExpression> r_null = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
    r_null->children.push_back(bc.right->Copy());
    unique_ptr<BoundConjunctionExpression> disj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
    disj->children.push_back(std::move(l_null)); disj->children.push_back(std::move(r_null));
    disj->children.push_back(make_uniq<BoundComparisonExpression>(neg_cmp, bc.left->Copy(), bc.right->Copy()));
    return std::move(disj);
}
unique_ptr<Expression> BuildConjunctionFromList(std::vector<unique_ptr<Expression> > &terms) {
    if (terms.empty()) return nullptr;
    if (terms.size() == 1u) return std::move(terms[0]);
    unique_ptr<BoundConjunctionExpression> conj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
    for (size_t i = 0u; i < terms.size(); ++i) conj->children.push_back(std::move(terms[i]));
    return std::move(conj);
}
bool ParseDisjunctiveEquiBranches(const Expression &predicate, const std::unordered_set<uint64_t> &lhs_binds,
                                  const std::unordered_set<uint64_t> &rhs_binds, bool allow_shared_and,
                                  std::vector<DisjunctiveBranchPlan> &branches_out, std::vector<const Expression *> &shared_and_out) {
    branches_out.clear(); shared_and_out.clear(); std::vector<const Expression *> top_and; FlattenConjunctionAndExprs(predicate, top_and);
    const Expression *or_expr = nullptr;
    for (size_t i = 0u; i < top_and.size(); ++i) {
        const Expression *e = top_and[i];
        if (!e) return false;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
            e->Cast<BoundConjunctionExpression>().GetExpressionType() == ExpressionType::CONJUNCTION_OR) {
            if (or_expr != nullptr) return false;
            or_expr = e;
        } else {
            if (!allow_shared_and) return false;
            shared_and_out.push_back(e);
        }
    }
    if (or_expr == nullptr) return false;
    std::vector<const Expression *> raw_branches; FlattenConjunctionOrExprs(*or_expr, raw_branches);
    if (raw_branches.size() < 2u || raw_branches.size() > 4u) return false;
    branches_out.resize(raw_branches.size());
    for (size_t b = 0u; b < raw_branches.size(); ++b) {
        if (!raw_branches[b]) return false;
        DisjunctiveBranchPlan &bp = branches_out[b]; std::vector<const Expression *> conjs; FlattenConjunctionAndExprs(*raw_branches[b], conjs);
        if (conjs.empty()) return false;
        for (size_t c = 0u; c < conjs.size(); ++c) {
            const Expression *ce = conjs[c];
            if (!ce || ce->IsVolatile() || ce->HasSubquery() || ExprContainsErrorFunction(*ce)) return false;
            CheckNonBinaryCollationOrThrow(*ce); bp.all_conjuncts.push_back(ce); bool added_equi = false;
            if (ce->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
                const BoundComparisonExpression &bc = ce->Cast<BoundComparisonExpression>(); const ExpressionType cmp = bc.GetExpressionType();
                if ((cmp == ExpressionType::COMPARE_EQUAL || cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) && bc.left && bc.right) {
                    const ExprSideClass ls = ClassifyExprSide(*bc.left, lhs_binds, rhs_binds);
                    const ExprSideClass rs = ClassifyExprSide(*bc.right, lhs_binds, rhs_binds);
                    if ((ls == SIDE_LEFT_ONLY || ls == SIDE_CONST_ONLY) && (rs == SIDE_RIGHT_ONLY || rs == SIDE_CONST_ONLY) &&
                        (ls == SIDE_LEFT_ONLY || rs == SIDE_RIGHT_ONLY)) {
                        ExecJoinCondSpec jc; jc.comparison = cmp; jc.left = bc.left->Copy(); jc.right = bc.right->Copy();
                        bp.equi_conds.push_back(std::move(jc)); added_equi = true;
                    } else if ((ls == SIDE_RIGHT_ONLY || ls == SIDE_CONST_ONLY) && (rs == SIDE_LEFT_ONLY || rs == SIDE_CONST_ONLY) &&
                               (ls == SIDE_RIGHT_ONLY || rs == SIDE_LEFT_ONLY)) {
                        ExecJoinCondSpec jc; jc.comparison = cmp; jc.left = bc.right->Copy(); jc.right = bc.left->Copy();
                        bp.equi_conds.push_back(std::move(jc)); added_equi = true;
                    }
                }
            }
            if (!added_equi) { bp.extra_preds.push_back(ce); bp.pure_equi = false; }
        }
        if (bp.equi_conds.empty() || bp.equi_conds.size() > TENZZA_JOIN_MAX_KEYS) return false;
    }
    return true;
}
bool EvalDisjunctiveSemiAntiOnGpu(ExecRuntimeState &state, const ExecNode &node,
                                  const DeviceTable &lhs_table, const DeviceTable &rhs_table, bool is_semi, bool flipped_sides,
                                  const std::vector<DisjunctiveBranchPlan> &branches, const std::vector<const Expression *> &shared_and,
                                  const LateProbePayloadOverride *late_override, int rewrite_depth, DeviceTable &out_table) {
    const DeviceTable &probe_src = flipped_sides ? rhs_table : lhs_table; const DeviceTable &build_src = flipped_sides ? lhs_table : rhs_table;
    const uint64_t probe_rows = probe_src.row_count;
    if (probe_rows == 0ULL || build_src.row_count == 0ULL) return false;
    const ColumnBinding rid_bind(AllocateDisjointTableIndex(lhs_table, rhs_table), 0); DeviceBuffer union_mask;
    bool has_union_mask = false, matched_all = false;
    for (size_t b = 0u; b < branches.size(); ++b) {
        const DisjunctiveBranchPlan &bp = branches[b]; ExecNode br_node;
        br_node.kind = ExecNodeKind::COMPARISON_JOIN; br_node.join_type = flipped_sides ? JoinType::RIGHT_SEMI : JoinType::SEMI;
        br_node.phys_plan = node.phys_plan; CopyEquiConds(bp.equi_conds, br_node.join_conditions); std::vector<unique_ptr<Expression> > pred_terms;
        for (size_t p = 0u; p < bp.extra_preds.size(); ++p) pred_terms.push_back(bp.extra_preds[p]->Copy());
        for (size_t p = 0u; p < shared_and.size(); ++p) pred_terms.push_back(shared_and[p]->Copy());
        br_node.join_predicate = BuildConjunctionFromList(pred_terms); DeviceTable probe_work = ShareTable(probe_src); DeviceColumn rid_col;
        rid_col.logical_type = LogicalType::INTEGER; rid_col.dtype = TENZZA_DTYPE_I32;
        rid_col.row_count = probe_rows; rid_col.device_id = state.device_id; rid_col.has_nulls = false;
        rid_col.data = MakeArangeI32OnGpu(0LL, probe_rows, state.device_id);
        const idx_t rid_col_idx = static_cast<idx_t>(probe_work.columns.size());
        probe_work.columns.push_back(std::move(rid_col)); probe_work.bindings.push_back(rid_bind);
        const bool compacted_branch_probe = probe_work.has_filter_bitmask && (!bp.pure_equi || !shared_and.empty() ||
             !CanDirectCoreProbeFilterMask(br_node, flipped_sides ? 1u : 0u, state.forced_variant));
        if (compacted_branch_probe) {
            EnsureCompactedOnGpu(probe_work, state.device_id);
            if (probe_work.row_count == 0ULL) continue;
        }
        if (flipped_sides) br_node.right_projection_map.push_back(rid_col_idx); else br_node.left_projection_map.push_back(rid_col_idx);
        br_node.output_bindings.push_back(rid_bind); br_node.output_types.push_back(LogicalType::INTEGER); JoinExecOptions sub_opts;
        sub_opts.rewrite_depth = rewrite_depth + 1;
        DeviceTable br_res = flipped_sides ? GpuJoinProbeOp::ExecuteJoinOnTables(state, br_node, build_src, probe_work, sub_opts)
                                 : GpuJoinProbeOp::ExecuteJoinOnTables(state, br_node, probe_work, build_src, sub_opts);
        if (br_res.row_count == 0ULL) continue;
        DeviceBuffer br_mask;
        if (!compacted_branch_probe && br_res.has_filter_bitmask) {
            br_mask = std::move(br_res.filter_bitmask);
        } else if (!compacted_branch_probe && br_res.row_count == probe_rows) {
            matched_all = true;
            break;
        } else {
            if (br_res.has_filter_bitmask) {
                EnsureCompactedOnGpu(br_res, state.device_id);
                if (br_res.row_count == 0ULL) continue;
            }
            EnsureFlatOnGpu(br_res.columns[0], state.device_id);
            DeviceColumn ones = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, br_res.row_count, state.device_id);
            DeviceColumn dense_bool;
            if (!TryScatterBoolMaskOnGpu(ones, br_res.columns[0].data.As<uint32_t>(), br_res.row_count, probe_rows, state.device_id, dense_bool)) {
                return false;
            }
            br_mask = PackBoolColumnToBitmaskOnGpu(dense_bool, state.device_id); state.RecordKernelLaunch(1ULL);
        }
        union_mask = has_union_mask ? BuildValidityBitmaskOpOnGpu(state, TENZZA_EW_VALIDITY_OR, union_mask,
                                                       &br_mask, probe_rows, "JoinAlgebraicRewrite:VALIDITY_OR")
                         : std::move(br_mask);
        has_union_mask = true;
    }
    const vector<idx_t> &probe_pmap = flipped_sides ? node.right_projection_map : node.left_projection_map;
    const bool has_probe_late_ov = (late_override != nullptr) &&
        (flipped_sides ? (late_override->orig_rhs != nullptr && late_override->d_rhs_orig_ids != nullptr)
                       : (late_override->orig_lhs != nullptr && late_override->d_lhs_orig_ids != nullptr));
    auto finish_all_probe = [&]() -> bool {
        DeviceTable out; out.row_count = probe_rows; out.device_id = state.device_id; out.bindings = node.output_bindings;
        if (has_probe_late_ov) {
            const DeviceTable &orig_p = flipped_sides ? *late_override->orig_rhs : *late_override->orig_lhs;
            const DeviceBuffer &orig_ids = flipped_sides ? *late_override->d_rhs_orig_ids : *late_override->d_lhs_orig_ids;
            AppendProjectedGatheredCols(orig_p, probe_pmap, orig_ids.As<int32_t>(), probe_rows, false, state.device_id, out);
        } else { AppendProjectedClonedCols(probe_src, probe_pmap, state.device_id, out); ShareFilterBitmaskMeta(probe_src, out); }
        out_table = std::move(out);
        return true;
    };
    if (matched_all) {
        if (!is_semi) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        return finish_all_probe();
    }
    if (!has_union_mask) {
        if (is_semi) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        return finish_all_probe();
    }
    DeviceBuffer base_mask = is_semi ? std::move(union_mask) : BuildValidityBitmaskOpOnGpu(state, TENZZA_EW_VALIDITY_NOT, union_mask, nullptr,
                                              probe_rows, "JoinAlgebraicRewrite:VALIDITY_NOT");
    DeviceBuffer final_mask = probe_src.has_filter_bitmask
            ? IntersectBitmasksOnGpu(base_mask, probe_src.filter_bitmask, probe_rows, state.device_id) : std::move(base_mask);
    uint64_t surv_n = 0ULL;
    if (!TryCountBitmaskSetBitsOnGpu(state, final_mask, probe_rows, surv_n)) {
        DeviceBuffer tmp_ids(probe_rows * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, final_mask.As<uint64_t>(), probe_rows,
                                                          tmp_ids.As<uint32_t>(), &surv_n, state.device_id),
                        "JoinAlgebraicRewrite:semi_anti_count");
        state.RecordKernelLaunch(1ULL);
    }
    if (surv_n == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    if (has_probe_late_ov) {
        DeviceBuffer d_sel_ids(probe_rows * sizeof(uint32_t), state.device_id); uint64_t sel_n = 0ULL;
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, final_mask.As<uint64_t>(), probe_rows,
                                                          d_sel_ids.As<uint32_t>(), &sel_n, state.device_id),
                        "JoinAlgebraicRewrite:semi_anti_select");
        state.RecordKernelLaunch(1ULL); const DeviceTable &orig_p = flipped_sides ? *late_override->orig_rhs : *late_override->orig_lhs;
        const DeviceBuffer &orig_ids = flipped_sides ? *late_override->d_rhs_orig_ids : *late_override->d_lhs_orig_ids;
        const uint64_t orig_rows = flipped_sides ? late_override->rhs_compacted_rows : late_override->lhs_compacted_rows;
        DeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(state, orig_ids, orig_rows, d_sel_ids.As<int32_t>(), sel_n, false); DeviceTable out;
        out.row_count = sel_n; out.device_id = state.device_id; out.bindings = node.output_bindings;
        AppendProjectedGatheredCols(orig_p, probe_pmap, d_mapped.As<int32_t>(), sel_n, false, state.device_id, out); out_table = std::move(out);
        return true;
    }
    DeviceTable out; out.row_count = probe_rows; out.device_id = state.device_id; out.bindings = node.output_bindings;
    AppendProjectedClonedCols(probe_src, probe_pmap, state.device_id, out);
    if (surv_n < probe_rows) {
        out.has_filter_bitmask = true; out.filter_bitmask = std::move(final_mask);
        out.has_filter_surviving_count = true; out.filter_surviving_count = surv_n;
    }
    out_table = std::move(out);
    return true;
}
bool TryExecuteDisjunctiveEquiJoinRewrite(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                         TenzzaJoinKind join_kind, bool flipped_sides, const LateProbePayloadOverride *late_override,
                                         int rewrite_depth, DeviceTable &out_table) {
    if (!node.join_conditions.empty() || !node.join_predicate || lhs_table.row_count == 0ULL || rhs_table.row_count == 0ULL) return false;
    const bool is_semi_anti = (join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI);
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK);
    const bool is_inner_or_outer = (node.join_type == JoinType::INNER || node.join_type == JoinType::LEFT || node.join_type == JoinType::RIGHT);
    if (!is_semi_anti && !is_mark && !is_inner_or_outer) return false;
    if (is_inner_or_outer && (lhs_table.has_filter_bitmask || rhs_table.has_filter_bitmask)) return false;
    if (is_mark && (lhs_table.has_filter_bitmask || rhs_table.has_filter_bitmask)) return false;
    std::unordered_set<uint64_t> lhs_binds, rhs_binds;
    if (!BuildDisjointBindingSets(lhs_table, rhs_table, lhs_binds, rhs_binds)) return false;
    std::vector<DisjunctiveBranchPlan> branches; std::vector<const Expression *> shared_and;
    if (!ParseDisjunctiveEquiBranches(*node.join_predicate, lhs_binds, rhs_binds, !is_mark, branches, shared_and)) return false;
    if (is_semi_anti) {
        return EvalDisjunctiveSemiAntiOnGpu(state, node, lhs_table, rhs_table, join_kind == TENZZA_JOIN_SEMI, flipped_sides,
                                            branches, shared_and, late_override, rewrite_depth, out_table);
    }
    if (is_mark) {
        DeviceColumn acc_mark; bool has_acc = false;
        for (size_t b = 0u; b < branches.size(); ++b) {
            ExecNode br_node; br_node.kind = ExecNodeKind::COMPARISON_JOIN; br_node.join_type = JoinType::MARK;
            br_node.mark_index = node.mark_index; br_node.output_bindings = node.output_bindings;
            br_node.output_types = node.output_types; br_node.left_projection_map = node.left_projection_map; br_node.phys_plan = node.phys_plan;
            CopyEquiConds(branches[b].equi_conds, br_node.join_conditions); std::vector<unique_ptr<Expression> > pred_terms;
            for (size_t p = 0u; p < branches[b].extra_preds.size(); ++p) pred_terms.push_back(branches[b].extra_preds[p]->Copy());
            br_node.join_predicate = BuildConjunctionFromList(pred_terms); JoinExecOptions sub_opts; sub_opts.rewrite_depth = rewrite_depth + 1;
            DeviceTable br_res = GpuJoinProbeOp::ExecuteJoinOnTables(state, br_node, lhs_table, rhs_table, sub_opts);
            if (br_res.columns.empty()) return false;
            acc_mark = has_acc ? CombineMarkBoolOrOnGpu(state, acc_mark, br_res.columns.back()) : std::move(br_res.columns.back()); has_acc = true;
        }
        DeviceTable out; out.row_count = lhs_table.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs_table, node.left_projection_map, state.device_id, out); ShareFilterBitmaskMeta(lhs_table, out);
        out.columns.push_back(std::move(acc_mark)); out_table = std::move(out);
        return true;
    }
    std::vector<unique_ptr<Expression> > not_true_prior(branches.size());
    for (size_t b = 0u; b + 1u < branches.size(); ++b) {
        const DisjunctiveBranchPlan &bp = branches[b];
        if (bp.all_conjuncts.size() == 1u) {
            not_true_prior[b] = TryMakeNotTrueExpr(*bp.all_conjuncts[0]);
        } else {
            unique_ptr<BoundConjunctionExpression> disj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
            for (size_t c = 0u; c < bp.all_conjuncts.size(); ++c) {
                unique_ptr<Expression> sub = TryMakeNotTrueExpr(*bp.all_conjuncts[c]);
                if (!sub) return false;
                disj->children.push_back(std::move(sub));
            }
            not_true_prior[b] = std::move(disj);
        }
        if (!not_true_prior[b]) return false;
    }
    std::vector<DeviceTable> parts; parts.reserve(branches.size() + 1u);
    for (size_t b = 0u; b < branches.size(); ++b) {
        const DisjunctiveBranchPlan &bp = branches[b]; ExecNode br_node;
        br_node.kind = ExecNodeKind::COMPARISON_JOIN; br_node.join_type = JoinType::INNER;
        br_node.output_bindings = node.output_bindings; br_node.output_types = node.output_types;
        br_node.left_projection_map = node.left_projection_map;
        br_node.right_projection_map = node.right_projection_map; br_node.phys_plan = node.phys_plan;
        CopyEquiConds(bp.equi_conds, br_node.join_conditions); std::vector<unique_ptr<Expression> > pred_terms;
        for (size_t p = 0u; p < bp.extra_preds.size(); ++p) pred_terms.push_back(bp.extra_preds[p]->Copy());
        for (size_t p = 0u; p < shared_and.size(); ++p) pred_terms.push_back(shared_and[p]->Copy());
        for (size_t prev = 0u; prev < b; ++prev) pred_terms.push_back(not_true_prior[prev]->Copy());
        br_node.join_predicate = BuildConjunctionFromList(pred_terms); JoinExecOptions sub_opts;
        sub_opts.late_override = late_override; sub_opts.rewrite_depth = rewrite_depth + 1;
        DeviceTable br_res = GpuJoinProbeOp::ExecuteJoinOnTables(state, br_node, lhs_table, rhs_table, sub_opts);
        EnsureCompactedOnGpu(br_res, state.device_id);
        if (br_res.row_count > 0ULL) parts.push_back(std::move(br_res));
    }
    if (node.join_type == JoinType::LEFT || node.join_type == JoinType::RIGHT) {
        const bool is_right = (node.join_type == JoinType::RIGHT);
        const DeviceTable &eff_outer_tbl = is_right ? ((late_override && late_override->orig_rhs) ? *late_override->orig_rhs : rhs_table)
                     : ((late_override && late_override->orig_lhs) ? *late_override->orig_lhs : lhs_table);
        const vector<idx_t> &outer_pmap = is_right ? node.right_projection_map : node.left_projection_map;
        const size_t outer_out_cnt = outer_pmap.empty() ? eff_outer_tbl.columns.size() : outer_pmap.size();
        if (outer_out_cnt > node.output_types.size()) return false;
        const size_t null_pad_cnt = node.output_types.size() - outer_out_cnt; ExecNode anti_node;
        anti_node.kind = ExecNodeKind::ANY_JOIN; anti_node.join_type = is_right ? JoinType::RIGHT_ANTI : JoinType::ANTI;
        anti_node.left_projection_map = node.left_projection_map;
        anti_node.right_projection_map = node.right_projection_map; anti_node.phys_plan = node.phys_plan;
        const size_t c_begin = is_right ? null_pad_cnt : 0u, c_end = is_right ? node.output_types.size() : outer_out_cnt;
        for (size_t c = c_begin; c < c_end; ++c) {
            anti_node.output_types.push_back(node.output_types[c]); anti_node.output_bindings.push_back(node.output_bindings[c]);
        }
        DeviceTable unm_outer;
        if (!EvalDisjunctiveSemiAntiOnGpu(state, anti_node, lhs_table, rhs_table, false, is_right,
                                          branches, shared_and, late_override, rewrite_depth, unm_outer)) { return false; }
        EnsureCompactedOnGpu(unm_outer, state.device_id);
        if (unm_outer.row_count > 0ULL) {
            DeviceTable padded; padded.row_count = unm_outer.row_count; padded.device_id = state.device_id; padded.bindings = node.output_bindings;
            if (is_right) {
                for (size_t c = 0u; c < null_pad_cnt; ++c) {
                    padded.columns.push_back(MakeAllNullColumnOnGpu(node.output_types[c], unm_outer.row_count, state.device_id));
                }
                for (size_t c = 0u; c < unm_outer.columns.size(); ++c) padded.columns.push_back(std::move(unm_outer.columns[c]));
            } else {
                for (size_t c = 0u; c < unm_outer.columns.size(); ++c) padded.columns.push_back(std::move(unm_outer.columns[c]));
                for (size_t c = outer_out_cnt; c < node.output_types.size(); ++c) {
                    padded.columns.push_back(MakeAllNullColumnOnGpu(node.output_types[c], unm_outer.row_count, state.device_id));
                }
            }
            parts.push_back(std::move(padded));
        }
    }
    if (parts.empty()) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    } else if (parts.size() == 1u) {
        parts[0].bindings = node.output_bindings; out_table = std::move(parts[0]);
    } else { out_table = ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings); }
    return true;
}
bool IsCountStarOnlyUngroupedAgg(const ExecNode &agg_node) {
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0] || !agg_node.groups.empty() || agg_node.has_extended_aggs ||
        agg_node.has_grouping_sets || agg_node.has_agg_filters || agg_node.expressions.empty()) { return false; }
    for (size_t i = 0u; i < agg_node.expressions.size(); ++i) {
        if (!agg_node.expressions[i] || agg_node.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const BoundAggregateExpression &ag = agg_node.expressions[i]->Cast<BoundAggregateExpression>();
        if (CanonicalFuncName(ag) != "count_star" || !ag.children.empty() || ag.IsDistinct() || ag.filter != nullptr || ag.order_bys != nullptr) {
            return false;
        }
    }
    return true;
}
DeviceTable BuildCountStarResultTable(ExecRuntimeState &state, const ExecNode &agg_node, int64_t count_val) {
    DeviceTable out; out.row_count = 1ULL; out.device_id = state.device_id; out.bindings = agg_node.output_bindings;
    for (size_t i = 0u; i < agg_node.expressions.size(); ++i) {
        DeviceColumn c = MakeConstantColumnOnGpu(Value::BIGINT(count_val), LogicalType::BIGINT, 1ULL, state.device_id);
        if (i < agg_node.output_types.size() && c.logical_type != agg_node.output_types[i]) c = CastColumnOnGpu(state, c, agg_node.output_types[i]);
        out.columns.push_back(std::move(c));
    }
    return out;
}
bool TryEvalEquiJoinCountStarZeroMat(ExecRuntimeState &state, const DeviceTable &build_tbl, const DeviceTable &probe_tbl, bool build_is_left,
                                     const std::vector<const ExecJoinCondSpec *> &conds, int64_t &count_out) {
    count_out = 0LL;
    if (conds.empty() || conds.size() > TENZZA_JOIN_MAX_KEYS || !GetNativeAnalyticalApi().HasHashJoin()) return false;
    DeviceTable b_work, p_work; b_work.row_count = build_tbl.row_count; b_work.device_id = state.device_id;
    p_work.row_count = probe_tbl.row_count; p_work.device_id = state.device_id; ShareFilterBitmaskMeta(probe_tbl, p_work);
    std::vector<TenzzaJoinKeySpec> key_specs(conds.size());
    auto prep_key = [&](DeviceColumn &col) {
        if (col.IsTransientDict() || (state.device_id != 0 && col.IsGpuColumnStoreRef()) ||
            (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr())) { EnsureFlatOnGpu(col, state.device_id); }
    };
    for (size_t k = 0u; k < conds.size(); ++k) {
        const ExecJoinCondSpec &jc = *conds[k];
        DeviceColumn b_col = EvaluateExprOnGpu(state, build_tbl, build_is_left ? *jc.left : *jc.right, ExprLoweringSite::JOIN_RESIDUAL);
        DeviceColumn p_col = EvaluateExprOnGpu(state, probe_tbl, build_is_left ? *jc.right : *jc.left, ExprLoweringSite::JOIN_RESIDUAL);
        if (b_col.logical_type != p_col.logical_type || b_col.dtype != p_col.dtype || b_col.IsNativeNested() || p_col.IsNativeNested()) {
            return false;
        }
        prep_key(b_col); prep_key(p_col); std::memset(&key_specs[k], 0, sizeof(TenzzaJoinKeySpec));
        key_specs[k].build_col_idx = static_cast<uint32_t>(k); key_specs[k].probe_col_idx = static_cast<uint32_t>(k);
        key_specs[k].is_not_distinct_from = (jc.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
        key_specs[k].cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ); b_work.columns.push_back(std::move(b_col));
        p_work.columns.push_back(std::move(p_col));
    }
    std::vector<TenzzaColumnView> b_views, p_views; const TenzzaTableDesc b_desc = BuildTableDescAllowIndexed(b_work, b_views);
    const TenzzaTableDesc p_desc = BuildTableDescAllowIndexed(p_work, p_views);
    TenzzaAggSpec agg_spec{};
    agg_spec.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_COUNT_STAR);
    TenzzaAggPlanDesc agg_plan{};
    agg_plan.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE; agg_plan.num_aggs = 1u;
    agg_plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max(); agg_plan.aggs = &agg_spec;
    agg_plan.d_global_filter_bitmask_or_null = p_work.has_filter_bitmask ? p_work.filter_bitmask.As<uint64_t>() : nullptr;
    DeviceColumn out_cnt_col = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 1ULL, 0ULL, true, state.device_id);
    TenzzaColumnView out_cnt_view = out_cnt_col.MakeMutableView();
    TenzzaAggResultDesc agg_res{};
    agg_res.capacity_groups = 1ULL; agg_res.out_agg_cols = &out_cnt_view;
    TenzzaJoinPlanDesc jplan{};
    jplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_INNER); jplan.variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    jplan.num_keys = static_cast<uint32_t>(key_specs.size()); jplan.keys = &key_specs[0];
    jplan.enable_zero_mat_agg_sink = 1u; jplan.chained_agg_plan_or_null = &agg_plan;
    TenzzaJoinResultDesc jres{};
    jres.chained_agg_result_or_null = &agg_res;
    const int32_t rc = GetNativeAnalyticalApi().join_core_eval(&b_desc, &p_desc, &jplan, &jres, state.device_id);
    if (rc == TENZZA_JOIN_ERR_UNSUPPORTED) return false;
    if (rc != TENZZA_JOIN_OK) ThrowOnJoinStatus(rc);
    state.RecordVariant("join.disjunctive_count_star_ie", "join_disjunctive_ie"); state.RecordKernelLaunch(1ULL);
    if (agg_res.out_num_groups == 0ULL) { count_out = 0LL; return true; }
    int64_t h_cnt = 0LL; out_cnt_col.data.CopyToHost(&h_cnt, sizeof(int64_t)); count_out = h_cnt;
    return true;
}
} // namespace

namespace join_sink_detail {

bool TryExecuteJoinAlgebraicRewriteWithDepth(ExecRuntimeState &state, const ExecNode &node,
                                             const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                             const LateProbePayloadOverride *late_override,
                                             int rewrite_depth, JoinLateMatContext *late_mat_opt, DeviceTable &out_table) {
    if (rewrite_depth > 0) return false;
    int32_t forced_hint = TENZZA_JOIN_VARIANT_AUTO;
    if (TryParseForcedJoinVariant(state.forced_variant, forced_hint)) return false;
    TenzzaJoinKind join_kind = TENZZA_JOIN_INNER; bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node.join_type, join_kind, flipped_sides)) return false;
    if (node.join_conditions.empty() && node.join_predicate != nullptr &&
        TryExecuteDisjunctiveEquiJoinRewrite(state, node, lhs_table, rhs_table, join_kind,
                                             flipped_sides, late_override, rewrite_depth, out_table)) { return true; }
    if (TryExecuteSemiAntiMarkExtremalRewrite(state, node, lhs_table, rhs_table, join_kind, flipped_sides, late_override, rewrite_depth,
                                              late_mat_opt, out_table)) { return true; }
    return TryExecuteSemiAntiBuildTupleDedup(state, node, lhs_table, rhs_table, join_kind,
                                             flipped_sides, late_override, rewrite_depth, late_mat_opt, out_table);
}
} // namespace join_sink_detail
bool TryExecuteJoinAlgebraicRewrite(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                    const LateProbePayloadOverride *late_override, DeviceTable &out_table) {
    return TryExecuteJoinAlgebraicRewriteWithDepth(state, node, lhs_table, rhs_table, late_override, 0, nullptr, out_table);
}
bool TryExecuteDisjunctiveInnerCountStarOnGpu(ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &out_table) {
    if (IsJoinTier1Base(state, &agg_node.phys_plan) || !state.forced_variant.empty() ||
        !IsCountStarOnlyUngroupedAgg(agg_node) || !GetNativeAnalyticalApi().HasHashJoin()) { return false; }
    const ExecNode *cur = agg_node.children[0].get();
    for (size_t peeled = 0u; cur != nullptr && peeled < 8u && cur->children.size() == 1u && cur->children[0] && IsTrivialProjNode(*cur); ++peeled) cur = cur->children[0].get();
    if (cur == nullptr || (cur->kind != ExecNodeKind::ANY_JOIN && cur->kind != ExecNodeKind::COMPARISON_JOIN) ||
        cur->join_type != JoinType::INNER || !cur->join_conditions.empty() ||
        cur->join_predicate == nullptr || cur->children.size() != 2u || !cur->children[0] || !cur->children[1]) { return false; }
    std::unordered_set<uint64_t> lhs_binds, rhs_binds;
    for (size_t i = 0u; i < cur->children[0]->output_bindings.size(); ++i) lhs_binds.insert(PackBindingKey(cur->children[0]->output_bindings[i]));
    for (size_t i = 0u; i < cur->children[1]->output_bindings.size(); ++i) rhs_binds.insert(PackBindingKey(cur->children[1]->output_bindings[i]));
    std::vector<DisjunctiveBranchPlan> branches; std::vector<const Expression *> shared_and;
    if (!ParseDisjunctiveEquiBranches(*cur->join_predicate, lhs_binds, rhs_binds, false, branches, shared_and) ||
        branches.size() < 2u || branches.size() > 4u || !shared_and.empty()) { return false; }
    size_t total_equi = 0u;
    for (size_t b = 0u; b < branches.size(); ++b) {
        if (!branches[b].pure_equi || branches[b].equi_conds.empty()) return false;
        total_equi += branches[b].equi_conds.size();
        for (size_t k = 0u; k < branches[b].equi_conds.size(); ++k) {
            const ExecJoinCondSpec &jc = branches[b].equi_conds[k]; TenzzaDType dt = TENZZA_DTYPE_I64;
            if (!jc.left || !jc.right || jc.left->return_type != jc.right->return_type ||
                !TryMapLogicalTypeToBridgeDType(jc.left->return_type, dt) || jc.left->return_type.IsNested()) { return false; }
        }
    }
    if (total_equi > TENZZA_JOIN_MAX_KEYS) return false;
    DeviceTable lhs_table = ExecuteJoinChildNode(state, *cur->children[0]); DeviceTable rhs_table = ExecuteJoinChildNode(state, *cur->children[1]);
    EnsureHostTableUploadedToGpu(state, lhs_table); EnsureHostTableUploadedToGpu(state, rhs_table);
    const uint64_t lhs_eff = EffectiveObservedRows(lhs_table), rhs_eff = EffectiveObservedRows(rhs_table);
    if (lhs_eff == 0ULL || rhs_eff == 0ULL) { out_table = BuildCountStarResultTable(state, agg_node, 0LL); return true; }
    const bool build_is_left = (lhs_eff <= rhs_eff); DeviceTable &build_tbl = build_is_left ? lhs_table : rhs_table;
    DeviceTable &probe_tbl = build_is_left ? rhs_table : lhs_table;
    if (build_tbl.has_filter_bitmask) {
        EnsureCompactedOnGpu(build_tbl, state.device_id);
        if (build_tbl.row_count == 0ULL) { out_table = BuildCountStarResultTable(state, agg_node, 0LL); return true; }
    }
    const uint32_t m = static_cast<uint32_t>(branches.size()), total_masks = (1u << m); __int128 grand_total = 0; bool all_subsets_ok = true;
    for (uint32_t mask = 1u; mask < total_masks; ++mask) {
        uint32_t bits = 0u; std::vector<const ExecJoinCondSpec *> sub_conds;
        for (uint32_t b = 0u; b < m; ++b) {
            if ((mask & (1u << b)) == 0u) continue;
            ++bits;
            for (size_t k = 0u; k < branches[b].equi_conds.size(); ++k) {
                const ExecJoinCondSpec *cand = &branches[b].equi_conds[k]; bool dup = false;
                for (size_t e = 0u; e < sub_conds.size(); ++e) {
                    if (sub_conds[e]->comparison == cand->comparison && sub_conds[e]->left->Equals(*cand->left) &&
                        sub_conds[e]->right->Equals(*cand->right)) { dup = true; break; }
                }
                if (!dup) sub_conds.push_back(cand);
            }
        }
        int64_t sub_cnt = 0LL; bool ok = false;
        for (int pass = 0; pass < 2; ++pass) {
            try {
                ok = TryEvalEquiJoinCountStarZeroMat(state, build_tbl, probe_tbl, build_is_left, sub_conds, sub_cnt);
                break;
            } catch (const OutOfRangeException &) {
                if (pass == 0 && probe_tbl.has_filter_bitmask) {
                    EnsureCompactedOnGpu(probe_tbl, state.device_id);
                    if (probe_tbl.row_count == 0ULL) { out_table = BuildCountStarResultTable(state, agg_node, 0LL); return true; }
                    continue;
                }
                throw;
            } catch (const ConversionException &) {
                if (pass == 0 && probe_tbl.has_filter_bitmask) {
                    EnsureCompactedOnGpu(probe_tbl, state.device_id);
                    if (probe_tbl.row_count == 0ULL) { out_table = BuildCountStarResultTable(state, agg_node, 0LL); return true; }
                    continue;
                }
                throw;
            }
        }
        if (!ok) { all_subsets_ok = false; break; }
        grand_total += ((bits & 1u) != 0u) ? static_cast<__int128>(sub_cnt) : -static_cast<__int128>(sub_cnt);
    }
    if (all_subsets_ok) {
        if (grand_total < 0 || grand_total > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
            throw OutOfRangeException("Disjunctive join COUNT(*) overflowed BIGINT range");
        }
        out_table = BuildCountStarResultTable(state, agg_node, static_cast<int64_t>(grand_total));
        return true;
    }
    if (probe_tbl.has_filter_bitmask) EnsureCompactedOnGpu(probe_tbl, state.device_id);
    JoinExecOptions fb_opts; fb_opts.rewrite_depth = 1;
    DeviceTable joined = GpuJoinProbeOp::ExecuteJoinOnTables(state, *cur, lhs_table, rhs_table, fb_opts);
    EnsureCompactedOnGpu(joined, state.device_id); out_table = BuildCountStarResultTable(state, agg_node, static_cast<int64_t>(joined.row_count));
    return true;
}
} // namespace tenzza
} // namespace duckdb
