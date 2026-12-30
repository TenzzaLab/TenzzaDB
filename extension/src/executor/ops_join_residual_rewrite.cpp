// SPDX-License-Identifier: Apache-2.0
// Algebraic join rewrites for skewed residual SEMI/ANTI/MARK joins and
// disjunctive OR equi-joins (eliminating O(P * chain_len) and O(P * B) scans).
// Strict -std=c++11; ZERO TLS; ZERO optimizer/ includes; ZERO Try* defs (SC-19a).

#include "executor/ops_join_residual_rewrite.hpp"
#include "abi/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_window_partitioned.hpp"

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/gpu_cost_model.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"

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

enum ExprSideClass { SIDE_INVALID = 0, SIDE_CONST_ONLY = 1, SIDE_LEFT_ONLY = 2, SIDE_RIGHT_ONLY = 3, SIDE_BOTH = 4 };

ExprSideClass ClassifyExprSide(const Expression &expr, const std::unordered_set<uint64_t> &lb, const std::unordered_set<uint64_t> &rb) {
    if (expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunction(expr)) return SIDE_INVALID;
    std::unordered_set<uint64_t> used;
    if (!CollectJoinColRefBindings(expr, used)) return SIDE_INVALID;
    bool hl = false, hr = false;
    for (auto it = used.begin(); it != used.end(); ++it) {
        const bool l = lb.count(*it) != 0u, r = rb.count(*it) != 0u;
        if ((l && r) || (!l && !r)) return SIDE_INVALID;
        hl = hl || l; hr = hr || r;
    }
    return (hl && hr) ? SIDE_BOTH : (hl ? SIDE_LEFT_ONLY : (hr ? SIDE_RIGHT_ONLY : SIDE_CONST_ONLY));
}

bool BuildDisjointBindingSets(const DeviceTable &lt, const DeviceTable &rt, std::unordered_set<uint64_t> &lo, std::unordered_set<uint64_t> &ro) {
    lo.clear(); ro.clear();
    for (size_t i = 0u; i < lt.bindings.size(); ++i) lo.insert(PackBindingKey(lt.bindings[i]));
    for (size_t i = 0u; i < rt.bindings.size(); ++i) { const uint64_t k = PackBindingKey(rt.bindings[i]); if (lo.count(k)) return false; ro.insert(k); }
    return true;
}

idx_t AllocateDisjointTableIndex(const DeviceTable &a, const DeviceTable &b) {
    idx_t m = 0; bool any = false;
    auto scan = [&](const DeviceTable &t) { for (size_t i = 0u; i < t.bindings.size(); ++i) if (!any || t.bindings[i].table_index > m) { m = t.bindings[i].table_index; any = true; } };
    scan(a); scan(b); return any ? (m + 1) : static_cast<idx_t>(1);
}

bool IsExtremalGroupKeyType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id(); TenzzaDType dt = TENZZA_DTYPE_I64;
    return id != LogicalTypeId::SQLNULL && id != LogicalTypeId::INTERVAL && !lt.IsNested() && TryMapLogicalTypeToBridgeDType(lt, dt);
}

bool IsExtremalValueType(const LogicalType &lt) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    return IsExtremalGroupKeyType(lt) && TryMapLogicalTypeToBridgeDType(lt, dt) &&
           ((dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_F32 ||
            dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_I128 || dt == TENZZA_DTYPE_VARCHAR);
}

bool IsOrderOrNeqComparison(ExpressionType c) {
    return c == ExpressionType::COMPARE_LESSTHAN || c == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
           c == ExpressionType::COMPARE_GREATERTHAN || c == ExpressionType::COMPARE_GREATERTHANOREQUALTO || c == ExpressionType::COMPARE_NOTEQUAL;
}

std::string CaptureLastExecutedJoinVariant(const ExecRuntimeState &state) {
    for (size_t i = state.stats.executed_variants.size(); i > 0u; --i) {
        const std::string &v = state.stats.executed_variants[i - 1u];
        if (v.compare(0u, 5u, "join.") == 0) return v;
    }
    return std::string();
}

void RestoreJoinProfileVariantIfPresent(ExecRuntimeState &state, const std::string &join_var) {
    if (state.profiler != nullptr && !join_var.empty()) {
        state.profiler->RecordVariantOnActiveNode(join_var);
    }
}

void FlattenConjunctionOrExprs(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION && expr.GetExpressionType() == ExpressionType::CONJUNCTION_OR) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) if (conj.children[i]) FlattenConjunctionOrExprs(*conj.children[i], out);
        return;
    }
    out.push_back(&expr);
}

DeviceBuffer BuildValidityBitmaskOpOnGpu(ExecRuntimeState &state, TenzzaElementwiseOp op, const DeviceBuffer &lb,
                                         const DeviceBuffer *rb_opt, uint64_t n, const char *label) {
    DeviceBuffer out(BitmaskWordCount(n) * sizeof(uint64_t), state.device_id); if (!n) return out;
    auto mk = [&](const DeviceBuffer &b) { TenzzaColumnView v{}; v.d_valid_bits = b.As<uint64_t>(); v.row_count = n; v.dtype = TENZZA_DTYPE_U8; v.storage_kind = TENZZA_STORAGE_FLAT; v.has_nulls = 1u; return v; };
    const TenzzaColumnView vl = mk(lb), vr = rb_opt ? mk(*rb_opt) : TenzzaColumnView{}; TenzzaColumnView vo = mk(out);
    CheckPrimStatus(GetPrimitivesApi().elementwise_where(op, nullptr, &vl, rb_opt ? &vr : nullptr, 0LL, 0LL, &vo, state.device_id), label);
    state.RecordKernelLaunch(1ULL); return out;
}

DeviceBuffer BuildNotNullMaskForColOnGpu(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceBuffer b = PackBoolColumnToBitmaskOnGpu(gpu_micro::EvalUnaryOp(state, col, TENZZA_EOP_IS_NOT_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN), state.device_id);
    state.RecordKernelLaunch(1ULL); return b;
}

DeviceColumn BuildMarkNullOrFalseColOnGpu(ExecRuntimeState &state, const DeviceColumn &cs, const DeviceColumn &cb) {
    gpu_micro::GpuProg p;
    const uint8_t r0 = p.In(cs), r1 = p.In(cb), gt = p.Bin(TENZZA_EOP_GREATER_THAN, r0, r1, TENZZA_DTYPE_BOOL);
    return p.Run(state, p.Sel(gt, p.ConstNull(TENZZA_DTYPE_BOOL), p.Const(TENZZA_DTYPE_BOOL, 0LL), TENZZA_DTYPE_BOOL), TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
}

struct DisjunctiveBranchPlan {
    std::vector<ExecJoinCondSpec> equi_conds; std::vector<const Expression *> extra_preds, all_conjuncts; bool pure_equi;
    DisjunctiveBranchPlan() : pure_equi(true) {}
};

void CopyEquiConds(const std::vector<ExecJoinCondSpec> &src, std::vector<ExecJoinCondSpec> &dst) {
    dst.reserve(src.size());
    for (size_t k = 0u; k < src.size(); ++k) { ExecJoinCondSpec jc; jc.comparison = src[k].comparison; jc.left = src[k].left->Copy(); jc.right = src[k].right->Copy(); dst.push_back(std::move(jc)); }
}

unique_ptr<Expression> BuildConjunctionFromList(std::vector<unique_ptr<Expression>> &terms) {
    if (terms.empty()) return nullptr;
    if (terms.size() == 1u) return std::move(terms[0]);
    auto conj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
    for (size_t i = 0u; i < terms.size(); ++i) conj->children.push_back(std::move(terms[i]));
    return unique_ptr<Expression>(std::move(conj));
}

ExecNode MakeSynthJoinNode(const ExecNode &tpl, JoinType jt, bool copy_maps = true) {
    ExecNode n; n.kind = ExecNodeKind::COMPARISON_JOIN; n.join_type = jt; n.phys_plan = tpl.phys_plan;
    n.phys_plan.join_dispatch = JoinDispatchKind::StandardHashJoin;
    if (copy_maps) { n.output_bindings = tpl.output_bindings; n.output_types = tpl.output_types; n.left_projection_map = tpl.left_projection_map; n.right_projection_map = tpl.right_projection_map; n.mark_index = tpl.mark_index; }
    return n;
}

bool EvalDisjunctiveSemiAntiOnGpu(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                  bool is_semi, bool flipped, const std::vector<DisjunctiveBranchPlan> &branches,
                                  const std::vector<const Expression *> &shared_and, const LateProbePayloadOverride *late_ov,
                                  int rdepth, DeviceTable &out_table);

bool RunSemiBranchBitmaskOnGpu(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &psrc, const DeviceTable &bsrc,
                               bool flipped, const std::vector<ExecJoinCondSpec> &conds, unique_ptr<Expression> pred,
                               bool pure_equi, const ColumnBinding &rbind, int rdepth,
                               std::string &last_join_var, DeviceBuffer &bm_out, bool &has_bm_out, bool &mall_out) {
    const uint64_t prows = psrc.row_count;
    ExecNode bn = MakeSynthJoinNode(node, flipped ? JoinType::RIGHT_SEMI : JoinType::SEMI, false);
    CopyEquiConds(conds, bn.join_conditions); bn.join_predicate = std::move(pred);
    DeviceTable pw = ShareTable(psrc); const idx_t rci = static_cast<idx_t>(pw.columns.size());
    pw.columns.push_back(gpu_micro::MakeArangeI32(state, prows)); pw.bindings.push_back(rbind);
    const bool comp = pw.has_filter_bitmask && (!pure_equi || !CanDirectCoreProbeFilterMask(bn, flipped ? 1u : 0u, state.forced_variant));
    if (comp) { EnsureCompactedOnGpu(pw, state.device_id); if (!pw.row_count) { has_bm_out = false; return true; } }
    (flipped ? bn.right_projection_map : bn.left_projection_map).push_back(rci);
    bn.output_bindings.push_back(rbind); bn.output_types.push_back(LogicalType::INTEGER);
    JoinExecOptions so; so.rewrite_depth = rdepth + 1;
    DeviceTable br = flipped ? GpuJoinProbeOp::ExecuteJoinOnTables(state, bn, bsrc, pw, so) : GpuJoinProbeOp::ExecuteJoinOnTables(state, bn, pw, bsrc, so);
    last_join_var = CaptureLastExecutedJoinVariant(state);
    if (!br.row_count) { has_bm_out = false; return true; }
    if (!comp && br.has_filter_bitmask) { bm_out = std::move(br.filter_bitmask); has_bm_out = true; return true; }
    if (!comp && br.row_count == prows) { mall_out = has_bm_out = true; return true; }
    if (br.has_filter_bitmask) { EnsureCompactedOnGpu(br, state.device_id); if (!br.row_count) { has_bm_out = false; return true; } }
    EnsureFlatOnGpu(br.columns[0], state.device_id);
    DeviceColumn ones = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, br.row_count, state.device_id), db;
    if (!TryScatterBoolMaskOnGpu(ones, br.columns[0].data.As<uint32_t>(), br.row_count, prows, state.device_id, db)) return false;
    bm_out = PackBoolColumnToBitmaskOnGpu(db, state.device_id); state.RecordKernelLaunch(1ULL); has_bm_out = true; return true;
}

bool FinalizeSemiAntiMaskTableOnGpu(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &psrc,
                                    bool is_semi, bool flipped, const LateProbePayloadOverride *late_ov,
                                    const std::string &last_join_var, DeviceBuffer &&umask, bool hum, bool mall, DeviceTable &out_table) {
    const uint64_t prows = psrc.row_count; const auto &pmap = flipped ? node.right_projection_map : node.left_projection_map;
    const bool hplo = late_ov && (flipped ? (late_ov->orig_rhs && late_ov->d_rhs_orig_ids) : (late_ov->orig_lhs && late_ov->d_lhs_orig_ids));
    auto finish_all = [&]() -> bool {
        DeviceTable out; out.row_count = prows; out.device_id = state.device_id; out.bindings = node.output_bindings;
        if (hplo) AppendProjectedGatheredCols(flipped ? *late_ov->orig_rhs : *late_ov->orig_lhs, pmap, (flipped ? *late_ov->d_rhs_orig_ids : *late_ov->d_lhs_orig_ids).As<int32_t>(), prows, false, state.device_id, out);
        else { AppendProjectedClonedCols(psrc, pmap, state.device_id, out); ShareFilterBitmaskMeta(psrc, out); }
        RestoreJoinProfileVariantIfPresent(state, last_join_var); out_table = std::move(out); return true;
    };
    if (mall) { RestoreJoinProfileVariantIfPresent(state, last_join_var); if (!is_semi) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; } return finish_all(); }
    if (!hum) { RestoreJoinProfileVariantIfPresent(state, last_join_var); if (is_semi) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; } return finish_all(); }
    DeviceBuffer bmask = is_semi ? std::move(umask) : BuildValidityBitmaskOpOnGpu(state, TENZZA_EW_VALIDITY_NOT, umask, nullptr, prows, "JoinAlgebraicRewrite:VALIDITY_NOT");
    DeviceBuffer fmask = psrc.has_filter_bitmask ? IntersectBitmasksOnGpu(bmask, psrc.filter_bitmask, prows, state.device_id) : std::move(bmask);
    uint64_t surv = 0ULL;
    if (!CountBitmaskSetBitsOnGpu(state, fmask, prows, surv)) {
        DeviceBuffer tmp(prows * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, fmask.As<uint64_t>(), prows, tmp.As<uint32_t>(), &surv, state.device_id), "JoinAlgebraicRewrite:semi_anti_count");
        state.RecordKernelLaunch(1ULL);
    }
    if (!surv) { RestoreJoinProfileVariantIfPresent(state, last_join_var); out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    if (hplo) {
        DeviceBuffer sids(prows * sizeof(uint32_t), state.device_id); uint64_t sn = 0ULL;
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, fmask.As<uint64_t>(), prows, sids.As<uint32_t>(), &sn, state.device_id), "JoinAlgebraicRewrite:semi_anti_select");
        state.RecordKernelLaunch(1ULL);
        DeviceBuffer mp = MapCompactedJoinRowIdsOnGpu(state, flipped ? *late_ov->d_rhs_orig_ids : *late_ov->d_lhs_orig_ids, flipped ? late_ov->rhs_compacted_rows : late_ov->lhs_compacted_rows, sids.As<int32_t>(), sn, false);
        DeviceTable out; out.row_count = sn; out.device_id = state.device_id; out.bindings = node.output_bindings;
        AppendProjectedGatheredCols(flipped ? *late_ov->orig_rhs : *late_ov->orig_lhs, pmap, mp.As<int32_t>(), sn, false, state.device_id, out);
        RestoreJoinProfileVariantIfPresent(state, last_join_var); out_table = std::move(out); return true;
    }
    DeviceTable out; out.row_count = prows; out.device_id = state.device_id; out.bindings = node.output_bindings;
    AppendProjectedClonedCols(psrc, pmap, state.device_id, out);
    if (surv < prows) { out.has_filter_bitmask = out.has_filter_surviving_count = true; out.filter_bitmask = std::move(fmask); out.filter_surviving_count = surv; }
    RestoreJoinProfileVariantIfPresent(state, last_join_var); out_table = std::move(out); return true;
}

// Deliverable 1A: Algebraic Extremal / Distinct-2 Rewrite for Residual SEMI/ANTI/MARK Joins
bool ExecuteSemiAntiMarkExtremalRewrite(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                        TenzzaJoinKind jkind, bool flipped, const LateProbePayloadOverride *late_ov,
                                        int rdepth, JoinLateMatContext *lmat_opt, DeviceTable &out_table) {
    if (jkind != TENZZA_JOIN_SEMI && jkind != TENZZA_JOIN_ANTI && jkind != TENZZA_JOIN_MARK) return false;
    const DeviceTable &psrc = flipped ? rhs : lhs, &bsrc = flipped ? lhs : rhs;
    if (bsrc.row_count < 2ULL || !psrc.row_count || bsrc.has_filter_bitmask) return false;
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    if (!ShouldUseResidualJoinBuildGroupRewrite(hw, bsrc.row_count, psrc.row_count)) return false;
    std::unordered_set<uint64_t> pbinds, bbinds;
    if (!BuildDisjointBindingSets(psrc, bsrc, pbinds, bbinds)) return false;

    struct EquiK { const Expression *pe, *be; bool ndf; };
    std::vector<EquiK> ekeys; const Expression *rpe = nullptr, *rbe = nullptr; ExpressionType rcmp = ExpressionType::INVALID; size_t neq_cnt = 0u;
    auto classify = [&](const Expression *pe, const Expression *be, ExpressionType cmp) -> bool {
        if (cmp == ExpressionType::COMPARE_EQUAL || cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) { ekeys.push_back(EquiK{pe, be, cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM}); return true; }
        if (IsOrderOrNeqComparison(cmp) && neq_cnt == 0u) { rpe = pe; rbe = be; rcmp = cmp; ++neq_cnt; return true; }
        return false;
    };
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const auto &c = node.join_conditions[k]; if (!c.left || !c.right) return false;
        const Expression *pe = flipped ? c.right.get() : c.left.get(), *be = flipped ? c.left.get() : c.right.get();
        const ExprSideClass ps = ClassifyExprSide(*pe, pbinds, bbinds), bs = ClassifyExprSide(*be, pbinds, bbinds);
        if ((ps != SIDE_LEFT_ONLY && ps != SIDE_CONST_ONLY) || (bs != SIDE_RIGHT_ONLY && bs != SIDE_CONST_ONLY) ||
            !classify(pe, be, flipped ? ast_analysis::FlipComparisonType(c.comparison) : c.comparison)) return false;
    }
    if (node.join_predicate) {
        std::vector<const Expression *> conjs; ast_analysis::FlattenConjunctionAnd(*node.join_predicate, conjs);
        for (size_t i = 0u; i < conjs.size(); ++i) {
            if (!conjs[i] || conjs[i]->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) return false;
            const auto &bc = conjs[i]->Cast<BoundComparisonExpression>(); if (!bc.left || !bc.right) return false;
            const ExprSideClass ls = ClassifyExprSide(*bc.left, pbinds, bbinds), rs = ClassifyExprSide(*bc.right, pbinds, bbinds);
            const Expression *pe = nullptr, *be = nullptr; ExpressionType cmp = bc.GetExpressionType();
            if ((ls == SIDE_LEFT_ONLY || ls == SIDE_CONST_ONLY) && rs == SIDE_RIGHT_ONLY) { pe = bc.left.get(); be = bc.right.get(); }
            else if (ls == SIDE_RIGHT_ONLY && (rs == SIDE_LEFT_ONLY || rs == SIDE_CONST_ONLY)) { pe = bc.right.get(); be = bc.left.get(); cmp = ast_analysis::FlipComparisonType(cmp); }
            else return false;
            if (!classify(pe, be, cmp)) return false;
        }
    }
    if (ekeys.empty() || ekeys.size() > TENZZA_AGG_MAX_KEYS || ekeys.size() > TENZZA_JOIN_MAX_KEYS || neq_cnt != 1u || !rpe || !rbe) return false;
    for (size_t k = 0u; k < ekeys.size(); ++k) {
        CheckNonBinaryCollationOrThrow(*ekeys[k].pe); CheckNonBinaryCollationOrThrow(*ekeys[k].be);
        if (ekeys[k].pe->return_type != ekeys[k].be->return_type || !IsExtremalGroupKeyType(ekeys[k].pe->return_type)) return false;
    }
    CheckNonBinaryCollationOrThrow(*rpe); CheckNonBinaryCollationOrThrow(*rbe);
    const LogicalType vt = rpe->return_type; TenzzaDType vdt = TENZZA_DTYPE_I64;
    const bool is_mark = (jkind == TENZZA_JOIN_MARK);
    if (vt != rbe->return_type || !IsExtremalValueType(vt) || !TryMapLogicalTypeToBridgeDType(vt, vdt) ||
        (vdt == TENZZA_DTYPE_VARCHAR && is_mark && rcmp == ExpressionType::COMPARE_NOTEQUAL) ||
        (psrc.has_filter_bitmask && (is_mark || vdt == TENZZA_DTYPE_I128 || vdt == TENZZA_DTYPE_VARCHAR))) return false;
    auto emit_extremal_trigger = [&]() {
        if (node.phys_plan.join_dispatch != JoinDispatchKind::SemiAntiExtremal &&
            node.phys_plan.join_dispatch != JoinDispatchKind::ResidualRewrite) {
            EmitJoinAqeTrigger(state.profiler, node.phys_plan.pipeline_stage_id, "join_skew_residual_rewrite",
                               "HashJoinMaterialized", "SemiAntiExtremal", bsrc.row_count,
                               "measured_build_skew_extremal_rewrite");
        }
    };

    const size_t nk = ekeys.size(); DeviceTable ain; ain.row_count = bsrc.row_count; ain.device_id = state.device_id; ain.columns.reserve(nk + 1u);
    std::vector<LogicalType> ekt; ekt.reserve(nk);
    for (size_t k = 0u; k < nk; ++k) {
        DeviceColumn bk = EvaluateExprOnGpu(state, bsrc, *ekeys[k].be, ExprLoweringSite::GROUP_BY_KEY);
        if (bk.logical_type != ekeys[k].pe->return_type) bk = CastColumnOnGpu(state, bk, ekeys[k].pe->return_type);
        ekt.push_back(bk.logical_type); ain.columns.push_back(std::move(bk));
    }
    DeviceColumn bv = EvaluateExprOnGpu(state, bsrc, *rbe, ExprLoweringSite::AGG_INPUT);
    if (bv.logical_type != vt) bv = CastColumnOnGpu(state, bv, vt);
    const bool bv_nulls = (!bv.IsFlat() || bv.has_nulls); ain.columns.push_back(std::move(bv)); bool emp_pre = false;
    if (!is_mark) {
        DeviceBuffer pm; bool hpm = false;
        auto add_nn = [&](const DeviceColumn &col) {
            if (col.IsFlat() && !col.has_nulls) return;
            DeviceBuffer m = BuildNotNullMaskForColOnGpu(state, col);
            pm = hpm ? IntersectBitmasksOnGpu(pm, m, ain.row_count, state.device_id) : std::move(m); hpm = true;
        };
        add_nn(ain.columns[nk]); for (size_t k = 0u; k < nk; ++k) if (!ekeys[k].ndf) add_nn(ain.columns[k]);
        if (hpm) {
            uint64_t surv = 0ULL;
            if (CountBitmaskSetBitsOnGpu(state, pm, ain.row_count, surv)) {
                if (!surv) emp_pre = true; else if (surv < ain.row_count) { ain.has_filter_bitmask = ain.has_filter_surviving_count = true; ain.filter_bitmask = std::move(pm); ain.filter_surviving_count = surv; }
            } else { ain.has_filter_bitmask = true; ain.filter_bitmask = std::move(pm); }
        }
    }
    uint64_t bloom_ndv = 0ULL; const uint64_t eb_rows = EffectiveObservedRows(ain); const auto &japi = GetNativeAnalyticalApi();
    const bool allow_bloom = !IsJoinTier1Base(state, &node.phys_plan) && (!node.phys_plan.cost_selected || node.phys_plan.aqe_fallback.allow_runtime_sip);
    if (!is_mark && !emp_pre && allow_bloom && !psrc.has_filter_bitmask && psrc.row_count > 0ULL && eb_rows >= 262144ULL &&
        eb_rows >= psrc.row_count * 4ULL && japi.join_bloom_build && japi.join_bloom_probe_bitmask && EvaluateSipPushdownBenefit(hw, psrc.row_count, eb_rows)) {
        bool all_sc = true; for (size_t k = 0u; k < nk && all_sc; ++k) if (ekeys[k].ndf || !IsScalarFixedSipKeyDType(ain.columns[k].dtype)) all_sc = false;
        if (all_sc) {
            std::vector<DeviceColumn> pks; std::vector<TenzzaColumnView> pvs; std::vector<TenzzaJoinKeySpec> bks; bool pok = true;
            for (size_t k = 0u; k < nk; ++k) {
                DeviceColumn pk = EvaluateExprOnGpu(state, psrc, *ekeys[k].pe, ExprLoweringSite::JOIN_RESIDUAL);
                if (pk.row_count != psrc.row_count || pk.dtype != ain.columns[k].dtype) { pok = false; break; }
                if (JoinNeedsFlatKey(pk, state.device_id, false)) EnsureFlatOnGpu(pk, state.device_id);
                pvs.push_back(pk.MakeViewAllowIndexed()); pks.push_back(std::move(pk));
                TenzzaJoinKeySpec ks{}; ks.build_col_idx = ks.probe_col_idx = static_cast<uint32_t>(k); bks.push_back(ks);
            }
            if (pok) {
                TenzzaTableDesc pd{}; pd.num_cols = static_cast<uint32_t>(pvs.size()); pd.row_count = psrc.row_count; pd.cols = &pvs[0]; ScopedSipBloomFilter pb;
                if (japi.join_bloom_build(&pd, &bks[0], static_cast<uint32_t>(nk), &pb.handle, state.device_id) == TENZZA_JOIN_OK) {
                    pb.active = true; state.RecordKernelLaunch(1ULL);
                    if (pb.handle.bloom_fp_pct <= 50u) {
                        std::vector<DeviceColumn> bf(nk); std::vector<TenzzaColumnView> bvs;
                        for (size_t k = 0u; k < nk; ++k) {
                            if (JoinNeedsFlatKey(ain.columns[k], state.device_id, false)) { bf[k] = MaterializeStoreRefToFlatOnGpu(ain.columns[k], state.device_id); bvs.push_back(bf[k].MakeViewAllowIndexed()); }
                            else bvs.push_back(ain.columns[k].MakeViewAllowIndexed());
                        }
                        TenzzaTableDesc bd{}; bd.num_cols = static_cast<uint32_t>(bvs.size()); bd.row_count = ain.row_count; bd.cols = &bvs[0];
                        DeviceBuffer bm(BitmaskWordCount(ain.row_count) * sizeof(uint64_t), state.device_id); uint64_t bs = 0ULL;
                        if (japi.join_bloom_probe_bitmask(&pb.handle, &bd, &bks[0], static_cast<uint32_t>(nk), ain.has_filter_bitmask ? ain.filter_bitmask.As<uint64_t>() : nullptr, bm.As<uint64_t>(), &bs, state.device_id) == TENZZA_JOIN_OK) {
                            state.RecordKernelLaunch(1ULL);
                            if (!bs) emp_pre = true;
                            else if (bs < ain.row_count) { ain.has_filter_bitmask = ain.has_filter_surviving_count = true; ain.filter_bitmask = std::move(bm); ain.filter_surviving_count = bs; bloom_ndv = std::min<uint64_t>(bs, psrc.row_count * 2ULL); }
                        }
                    }
                }
            }
        }
    }

    const bool is_neq = (rcmp == ExpressionType::COMPARE_NOTEQUAL), nmax = (rcmp == ExpressionType::COMPARE_LESSTHAN || rcmp == ExpressionType::COMPARE_LESSTHANOREQUALTO);
    const bool tmn = is_mark && bv_nulls; std::vector<DeviceColumn> okc, oac; uint64_t og = 0ULL;
    if (!emp_pre) {
        std::vector<TenzzaAggKeySpec> ksp(nk); for (size_t k = 0u; k < nk; ++k) { ksp[k] = TenzzaAggKeySpec{}; ksp[k].col_idx = static_cast<uint32_t>(k); }
        std::vector<TenzzaAggSpec> asp; std::vector<LogicalType> at; std::vector<TenzzaDType> ad; std::vector<uint64_t> av;
        auto pa = [&](TenzzaAggOpKind op, uint32_t ci, const LogicalType &lt, TenzzaDType dt) {
            TenzzaAggSpec s{}; s.agg_op = static_cast<int32_t>(op); s.value_col_idx = ci;
            asp.push_back(s); at.push_back(lt); ad.push_back(dt); av.push_back(dt == TENZZA_DTYPE_VARCHAR ? 4096ULL : 0ULL);
        };
        if (is_neq) { pa(TENZZA_AGG_OP_MIN, static_cast<uint32_t>(nk), vt, vdt); pa(TENZZA_AGG_OP_MAX, static_cast<uint32_t>(nk), vt, vdt); }
        else pa(nmax ? TENZZA_AGG_OP_MAX : TENZZA_AGG_OP_MIN, static_cast<uint32_t>(nk), vt, vdt);
        if (tmn) { pa(TENZZA_AGG_OP_COUNT_STAR, 0u, LogicalType::BIGINT, TENZZA_DTYPE_I64); pa(TENZZA_AGG_OP_COUNT, static_cast<uint32_t>(nk), LogicalType::BIGINT, TENZZA_DTYPE_I64); }
        DeviceBuffer dr; TenzzaAggResultDesc rd{}; GroupedAggExecOptions go; go.estimated_ndv = bloom_ndv;
        RunGroupedAggWithRetry(state, ain, ksp, asp, at, ad, av, TENZZA_AGG_VARIANT_AUTO, true, bloom_ndv ? &go : nullptr, dr, okc, oac, rd);
        og = rd.out_num_groups;
    }

    const idx_t sbti = AllocateDisjointTableIndex(psrc, bsrc); DeviceTable rb; rb.row_count = og; rb.device_id = state.device_id; const size_t ec = is_neq ? 2u : 1u;
    for (size_t k = 0u; k < nk; ++k) {
        TenzzaDType kdt = TENZZA_DTYPE_I64; TryMapLogicalTypeToBridgeDType(ekt[k], kdt);
        rb.columns.push_back(og ? std::move(okc[k]) : AllocateDeviceColumn(ekt[k], kdt, 0ULL, 0ULL, true, state.device_id));
        rb.bindings.push_back(ColumnBinding(sbti, static_cast<idx_t>(k)));
    }
    for (size_t e = 0u; e < ec; ++e) {
        rb.columns.push_back(og ? std::move(oac[e]) : AllocateDeviceColumn(vt, vdt, 0ULL, 0ULL, true, state.device_id));
        rb.bindings.push_back(ColumnBinding(sbti, static_cast<idx_t>(nk + e)));
    }
    bool hmn = false; const ColumnBinding mnb(sbti, static_cast<idx_t>(nk + ec));
    if (tmn && og > 0ULL) {
        DeviceColumn nf = BuildMarkNullOrFalseColOnGpu(state, oac[ec], oac[ec + 1u]);
        if (nf.has_nulls) { rb.columns.push_back(std::move(nf)); rb.bindings.push_back(mnb); hmn = true; }
    }

    DeviceTable ep = ShareTable(psrc); unique_ptr<Expression> epv; bool added_pv = false;
    if (rpe->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF || psrc.has_filter_bitmask) epv = rpe->Copy();
    else {
        DeviceColumn pvc = EvaluateExprOnGpu(state, psrc, *rpe, ExprLoweringSite::JOIN_RESIDUAL);
        if (pvc.logical_type != vt) pvc = CastColumnOnGpu(state, pvc, vt);
        const ColumnBinding pvb(sbti + 1, 0); ep.columns.push_back(std::move(pvc)); ep.bindings.push_back(pvb);
        epv = make_uniq<BoundColumnRefExpression>(vt, pvb); added_pv = true;
    }
    ExecNode sn = MakeSynthJoinNode(node, node.join_type);
    const bool hplo = late_ov && (flipped ? (late_ov->orig_rhs && late_ov->d_rhs_orig_ids) : (late_ov->orig_lhs && late_ov->d_lhs_orig_ids));
    if (added_pv && !hplo) { auto &pm = flipped ? sn.right_projection_map : sn.left_projection_map; if (pm.empty()) for (size_t c = 0u; c < psrc.columns.size(); ++c) pm.push_back(static_cast<idx_t>(c)); }
    for (size_t k = 0u; k < nk; ++k) {
        ExecJoinCondSpec jc; jc.comparison = ekeys[k].ndf ? ExpressionType::COMPARE_NOT_DISTINCT_FROM : ExpressionType::COMPARE_EQUAL;
        auto br = make_uniq<BoundColumnRefExpression>(ekt[k], ColumnBinding(sbti, static_cast<idx_t>(k))); auto pc = ekeys[k].pe->Copy();
        jc.left = flipped ? std::move(br) : std::move(pc); jc.right = flipped ? std::move(pc) : std::move(br); sn.join_conditions.push_back(std::move(jc));
    }
    const ColumnBinding e0b(sbti, static_cast<idx_t>(nk)), e1b(sbti, static_cast<idx_t>(nk + 1u));
    // Algebraic <> reduction for SEMI/ANTI: min_v != max_v -> unconditional for non-null probe.v (pure equi),
    // min_v == max_v -> single probe.v <> min_v (eliminates 2-branch OR VM).
    if (!is_mark && is_neq && og > 0ULL && (!psrc.has_filter_bitmask || rpe->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF)) {
        DeviceBuffer dmask = PackBoolColumnToBitmaskOnGpu(gpu_micro::EvalCmpOp(state, rb.columns[nk], rb.columns[nk + 1u], TENZZA_EOP_NOT_EQUAL), state.device_id);
        state.RecordKernelLaunch(1ULL); uint64_t n_multi = 0ULL;
        if (CountBitmaskSetBitsOnGpu(state, dmask, og, n_multi)) {
            const DeviceColumn *pv_col = added_pv ? &ep.columns.back() : nullptr;
            if (!pv_col && rpe->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const uint64_t pvk = PackBindingKey(rpe->Cast<BoundColumnRefExpression>().binding);
                for (size_t c = 0u; c < ep.bindings.size() && c < ep.columns.size(); ++c) if (PackBindingKey(ep.bindings[c]) == pvk) { pv_col = &ep.columns[c]; break; }
            }
            auto attach_neq = [&](std::vector<ExecJoinCondSpec> &cs, unique_ptr<Expression> &pr, unique_ptr<Expression> pve) {
                if (vdt == TENZZA_DTYPE_VARCHAR) { ExecJoinCondSpec rc; rc.comparison = ExpressionType::COMPARE_NOTEQUAL; auto br = make_uniq<BoundColumnRefExpression>(vt, e0b); rc.left = flipped ? std::move(br) : std::move(pve); rc.right = flipped ? std::move(pve) : std::move(br); cs.push_back(std::move(rc)); }
                else pr = make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_NOTEQUAL, std::move(pve), make_uniq<BoundColumnRefExpression>(vt, e0b));
            };
            if (n_multi == 0ULL) {
                attach_neq(sn.join_conditions, sn.join_predicate, std::move(epv));
                JoinExecOptions so; so.late_override = late_ov; so.late_mat_opt = lmat_opt; so.rewrite_depth = rdepth + 1;
                out_table = flipped ? GpuJoinProbeOp::ExecuteJoinOnTables(state, sn, rb, ep, so) : GpuJoinProbeOp::ExecuteJoinOnTables(state, sn, ep, rb, so);
                emit_extremal_trigger(); return true;
            }
            if (pv_col != nullptr) {
                const bool pv_has_nulls = (!pv_col->IsFlat() || pv_col->has_nulls);
                auto mask_pv_nn = [&](DeviceTable &t) -> bool {
                    if (!pv_has_nulls) return true;
                    DeviceBuffer nn = BuildNotNullMaskForColOnGpu(state, *pv_col);
                    DeviceBuffer fm = t.has_filter_bitmask ? IntersectBitmasksOnGpu(t.filter_bitmask, nn, t.row_count, state.device_id) : std::move(nn);
                    uint64_t sv = 0ULL;
                    if (CountBitmaskSetBitsOnGpu(state, fm, t.row_count, sv)) { if (!sv) return false; if (sv < t.row_count) { t.has_filter_bitmask = t.has_filter_surviving_count = true; t.filter_bitmask = std::move(fm); t.filter_surviving_count = sv; } }
                    else { t.has_filter_bitmask = true; t.filter_bitmask = std::move(fm); }
                    return true;
                };
                if (n_multi == og && (!pv_has_nulls || (jkind == TENZZA_JOIN_SEMI && !hplo))) {
                    if (!mask_pv_nn(ep)) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); emit_extremal_trigger(); return true; }
                    JoinExecOptions so; so.late_override = late_ov; so.late_mat_opt = lmat_opt; so.rewrite_depth = rdepth + 1;
                    out_table = flipped ? GpuJoinProbeOp::ExecuteJoinOnTables(state, sn, rb, ep, so) : GpuJoinProbeOp::ExecuteJoinOnTables(state, sn, ep, rb, so);
                    emit_extremal_trigger(); return true;
                }
                if (n_multi == og || vdt == TENZZA_DTYPE_VARCHAR) {
                    const ColumnBinding rbind(sbti + 2, 0); DeviceTable ep_m = ShareTable(ep); DeviceBuffer umask; bool hum = false, mall = false; std::string lvar;
                    if (mask_pv_nn(ep_m)) {
                        DeviceTable rb_m = ShareTable(rb);
                        if (n_multi < og) { rb_m.has_filter_bitmask = rb_m.has_filter_surviving_count = true; rb_m.filter_bitmask = dmask.Share(); rb_m.filter_surviving_count = n_multi; EnsureCompactedOnGpu(rb_m, state.device_id); }
                        if (!RunSemiBranchBitmaskOnGpu(state, sn, ep_m, rb_m, flipped, sn.join_conditions, nullptr, true, rbind, rdepth, lvar, umask, hum, mall)) return false;
                    }
                    if (n_multi < og && !mall) {
                        DeviceTable rb_s = ShareTable(rb); rb_s.has_filter_bitmask = rb_s.has_filter_surviving_count = true;
                        rb_s.filter_bitmask = BuildValidityBitmaskOpOnGpu(state, TENZZA_EW_VALIDITY_NOT, dmask, nullptr, og, "JoinAlgebraicRewrite:NEQ_SINGLE_MASK");
                        rb_s.filter_surviving_count = og - n_multi; EnsureCompactedOnGpu(rb_s, state.device_id);
                        std::vector<ExecJoinCondSpec> sc; CopyEquiConds(sn.join_conditions, sc); unique_ptr<Expression> sp; attach_neq(sc, sp, std::move(epv));
                        DeviceBuffer bm2; bool h2 = false;
                        if (!RunSemiBranchBitmaskOnGpu(state, sn, ep, rb_s, flipped, sc, std::move(sp), false, rbind, rdepth, lvar, bm2, h2, mall)) return false;
                        if (h2 && !mall) { umask = hum ? BuildValidityBitmaskOpOnGpu(state, TENZZA_EW_VALIDITY_OR, umask, &bm2, ep.row_count, "JoinAlgebraicRewrite:VALIDITY_OR") : std::move(bm2); hum = true; }
                    }
                    if (FinalizeSemiAntiMaskTableOnGpu(state, sn, psrc, jkind == TENZZA_JOIN_SEMI, flipped, late_ov, lvar, std::move(umask), hum, mall, out_table)) { emit_extremal_trigger(); return true; }
                    return false;
                }
            }
        }
    }
    if (vdt == TENZZA_DTYPE_VARCHAR) {
        if (hmn) return false;
        if (is_neq && og > 0ULL) {
            std::vector<DisjunctiveBranchPlan> vb(2u);
            for (size_t b = 0u; b < 2u; ++b) {
                vb[b].pure_equi = false; CopyEquiConds(sn.join_conditions, vb[b].equi_conds); ExecJoinCondSpec rc; rc.comparison = ExpressionType::COMPARE_NOTEQUAL;
                auto br = make_uniq<BoundColumnRefExpression>(vt, b == 0u ? e0b : e1b); auto pc = epv->Copy();
                rc.left = flipped ? std::move(br) : std::move(pc); rc.right = flipped ? std::move(pc) : std::move(br); vb[b].equi_conds.push_back(std::move(rc));
            }
            const bool ok = EvalDisjunctiveSemiAntiOnGpu(state, sn, flipped ? rb : ep, flipped ? ep : rb, jkind == TENZZA_JOIN_SEMI, flipped, vb, {}, late_ov, rdepth + 1, out_table);
            if (ok) emit_extremal_trigger();
            return ok;
        }
        ExecJoinCondSpec rc; rc.comparison = flipped ? ast_analysis::FlipComparisonType(rcmp) : rcmp;
        auto br = make_uniq<BoundColumnRefExpression>(vt, e0b);
        rc.left = flipped ? std::move(br) : std::move(epv); rc.right = flipped ? std::move(epv) : std::move(br); sn.join_conditions.push_back(std::move(rc));
    } else if (is_neq) {
        auto d = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
        d->children.push_back(make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_NOTEQUAL, epv->Copy(), make_uniq<BoundColumnRefExpression>(vt, e0b)));
        d->children.push_back(make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_NOTEQUAL, std::move(epv), make_uniq<BoundColumnRefExpression>(vt, e1b)));
        if (hmn) d->children.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, mnb));
        sn.join_predicate = std::move(d);
    } else {
        auto cmp = make_uniq<BoundComparisonExpression>(rcmp, std::move(epv), make_uniq<BoundColumnRefExpression>(vt, e0b));
        if (hmn) { auto d = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR); d->children.push_back(std::move(cmp)); d->children.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, mnb)); sn.join_predicate = std::move(d); }
        else sn.join_predicate = std::move(cmp);
    }
    JoinExecOptions so; so.late_override = late_ov; so.late_mat_opt = lmat_opt; so.rewrite_depth = rdepth + 1;
    out_table = flipped ? GpuJoinProbeOp::ExecuteJoinOnTables(state, sn, rb, ep, so) : GpuJoinProbeOp::ExecuteJoinOnTables(state, sn, ep, rb, so);
    emit_extremal_trigger();
    return true;
}

// Deliverable 1B: Build-Tuple Deduplication for Multi-Term Residual SEMI/ANTI/MARK
bool ExecuteSemiAntiBuildTupleDedup(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                    TenzzaJoinKind jkind, bool flipped, const LateProbePayloadOverride *late_ov,
                                    int rdepth, JoinLateMatContext *lmat_opt, DeviceTable &out_table) {
    if (jkind != TENZZA_JOIN_SEMI && jkind != TENZZA_JOIN_ANTI && jkind != TENZZA_JOIN_MARK) return false;
    const DeviceTable &psrc = flipped ? rhs : lhs, &bsrc = flipped ? lhs : rhs;
    if (bsrc.row_count < 32768ULL || !psrc.row_count || bsrc.has_filter_bitmask ||
        !ShouldUseResidualJoinBuildGroupRewrite(QueryGpuHardwareCostProfile(state.device_id), bsrc.row_count, psrc.row_count)) return false;
    bool has_res = (node.join_predicate != nullptr);
    for (size_t k = 0u; !has_res && k < node.join_conditions.size(); ++k)
        if (node.join_conditions[k].comparison != ExpressionType::COMPARE_EQUAL && node.join_conditions[k].comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) has_res = true;
    if (!has_res) return false;
    std::unordered_set<uint64_t> rb;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) { const Expression *be = flipped ? node.join_conditions[k].left.get() : node.join_conditions[k].right.get(); if (!be || !CollectJoinColRefBindings(*be, rb)) return false; }
    if (node.join_predicate && !CollectJoinColRefBindings(*node.join_predicate, rb)) return false;
    DeviceTable sb; sb.row_count = bsrc.row_count; sb.device_id = bsrc.device_id; std::vector<idx_t> ki;
    for (size_t c = 0u; c < bsrc.bindings.size() && c < bsrc.columns.size(); ++c) {
        if (!rb.count(PackBindingKey(bsrc.bindings[c]))) continue;
        if (bsrc.columns[c].logical_type.id() == LogicalTypeId::SQLNULL || bsrc.columns[c].IsNativeNested()) return false;
        ki.push_back(static_cast<idx_t>(sb.columns.size())); sb.bindings.push_back(bsrc.bindings[c]); sb.columns.push_back(ShareColumn(bsrc.columns[c]));
    }
    if (sb.columns.empty()) return false;
    if (node.phys_plan.join_dispatch != JoinDispatchKind::ResidualRewrite) {
        EmitJoinAqeTrigger(state.profiler, node.phys_plan.pipeline_stage_id, "join_skew_residual_rewrite",
                           "HashJoinMaterialized", "ResidualRewrite", bsrc.row_count,
                           "measured_build_skew_tuple_dedup");
    }
    DeviceTable dd = DeduplicateTableOnGpu(state, sb, ki); JoinExecOptions so; so.late_override = late_ov; so.late_mat_opt = lmat_opt; so.rewrite_depth = rdepth + 1;
    out_table = flipped ? GpuJoinProbeOp::ExecuteJoinOnTables(state, node, dd, psrc, so) : GpuJoinProbeOp::ExecuteJoinOnTables(state, node, psrc, dd, so);
    return true;
}

// Deliverable 2: Disjunctive OR Equi-Join Decomposition (O(P + B) Hash Branches)
unique_ptr<Expression> MakeNotTrueExpr(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>(); if (conj.GetExpressionType() != ExpressionType::CONJUNCTION_AND) return nullptr;
        auto d = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
        for (size_t i = 0u; i < conj.children.size(); ++i) { unique_ptr<Expression> s = conj.children[i] ? MakeNotTrueExpr(*conj.children[i]) : nullptr; if (!s) return nullptr; d->children.push_back(std::move(s)); }
        return unique_ptr<Expression>(std::move(d));
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) return nullptr;
    const auto &bc = expr.Cast<BoundComparisonExpression>(); if (!bc.left || !bc.right) return nullptr;
    const ExpressionType cmp = bc.GetExpressionType();
    if (cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM || cmp == ExpressionType::COMPARE_DISTINCT_FROM)
        return make_uniq<BoundComparisonExpression>(cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM ? ExpressionType::COMPARE_DISTINCT_FROM : ExpressionType::COMPARE_NOT_DISTINCT_FROM, bc.left->Copy(), bc.right->Copy());
    ExpressionType neg = ExpressionType::INVALID;
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL: neg = ExpressionType::COMPARE_NOTEQUAL; break;
    case ExpressionType::COMPARE_NOTEQUAL: neg = ExpressionType::COMPARE_EQUAL; break;
    case ExpressionType::COMPARE_LESSTHAN: neg = ExpressionType::COMPARE_GREATERTHANOREQUALTO; break;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: neg = ExpressionType::COMPARE_GREATERTHAN; break;
    case ExpressionType::COMPARE_GREATERTHAN: neg = ExpressionType::COMPARE_LESSTHANOREQUALTO; break;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: neg = ExpressionType::COMPARE_LESSTHAN; break;
    default: return nullptr;
    }
    auto mk_n = [](const Expression &x) { auto o = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN); o->children.push_back(x.Copy()); return o; };
    auto d = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
    d->children.push_back(mk_n(*bc.left)); d->children.push_back(mk_n(*bc.right));
    d->children.push_back(make_uniq<BoundComparisonExpression>(neg, bc.left->Copy(), bc.right->Copy()));
    return unique_ptr<Expression>(std::move(d));
}

bool ParseDisjunctiveEquiBranches(const Expression &pred, const std::unordered_set<uint64_t> &lb, const std::unordered_set<uint64_t> &rb,
                                  bool allow_shared, std::vector<DisjunctiveBranchPlan> &bo, std::vector<const Expression *> &so) {
    bo.clear(); so.clear(); std::vector<const Expression *> top; ast_analysis::FlattenConjunctionAnd(pred, top);
    const Expression *ore = nullptr;
    for (size_t i = 0u; i < top.size(); ++i) {
        if (!top[i]) return false;
        if (top[i]->GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION && top[i]->GetExpressionType() == ExpressionType::CONJUNCTION_OR) { if (ore) return false; ore = top[i]; }
        else { if (!allow_shared) return false; so.push_back(top[i]); }
    }
    if (!ore) return false;
    std::vector<const Expression *> raw; FlattenConjunctionOrExprs(*ore, raw);
    if (raw.size() < 2u || raw.size() > 4u) return false;
    bo.resize(raw.size());
    for (size_t b = 0u; b < raw.size(); ++b) {
        if (!raw[b]) return false;
        DisjunctiveBranchPlan &bp = bo[b]; std::vector<const Expression *> conjs; ast_analysis::FlattenConjunctionAnd(*raw[b], conjs);
        if (conjs.empty()) return false;
        for (size_t c = 0u; c < conjs.size(); ++c) {
            const Expression *ce = conjs[c]; if (!ce || ce->IsVolatile() || ce->HasSubquery() || ExprContainsErrorFunction(*ce)) return false;
            CheckNonBinaryCollationOrThrow(*ce); bp.all_conjuncts.push_back(ce); bool added = false;
            if (ce->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
                const auto &bc = ce->Cast<BoundComparisonExpression>(); const ExpressionType cmp = bc.GetExpressionType();
                if ((cmp == ExpressionType::COMPARE_EQUAL || cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) && bc.left && bc.right) {
                    const ExprSideClass ls = ClassifyExprSide(*bc.left, lb, rb), rs = ClassifyExprSide(*bc.right, lb, rb);
                    if ((ls == SIDE_LEFT_ONLY || ls == SIDE_CONST_ONLY) && (rs == SIDE_RIGHT_ONLY || rs == SIDE_CONST_ONLY) && (ls == SIDE_LEFT_ONLY || rs == SIDE_RIGHT_ONLY)) {
                        ExecJoinCondSpec jc; jc.comparison = cmp; jc.left = bc.left->Copy(); jc.right = bc.right->Copy(); bp.equi_conds.push_back(std::move(jc)); added = true;
                    } else if ((ls == SIDE_RIGHT_ONLY || ls == SIDE_CONST_ONLY) && (rs == SIDE_LEFT_ONLY || rs == SIDE_CONST_ONLY) && (ls == SIDE_RIGHT_ONLY || rs == SIDE_LEFT_ONLY)) {
                        ExecJoinCondSpec jc; jc.comparison = cmp; jc.left = bc.right->Copy(); jc.right = bc.left->Copy(); bp.equi_conds.push_back(std::move(jc)); added = true;
                    }
                }
            }
            if (!added) { bp.extra_preds.push_back(ce); bp.pure_equi = false; }
        }
        if (bp.equi_conds.empty() || bp.equi_conds.size() > TENZZA_JOIN_MAX_KEYS) return false;
    }
    return true;
}

bool EvalDisjunctiveSemiAntiOnGpu(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                  bool is_semi, bool flipped, const std::vector<DisjunctiveBranchPlan> &branches,
                                  const std::vector<const Expression *> &shared_and, const LateProbePayloadOverride *late_ov,
                                  int rdepth, DeviceTable &out_table) {
    const DeviceTable &psrc = flipped ? rhs : lhs, &bsrc = flipped ? lhs : rhs; const uint64_t prows = psrc.row_count;
    if (!prows || !bsrc.row_count) return false;
    const ColumnBinding rbind(AllocateDisjointTableIndex(lhs, rhs), 0); DeviceBuffer umask; bool hum = false, mall = false;
    std::string last_join_var;
    for (size_t b = 0u; b < branches.size(); ++b) {
        const auto &bp = branches[b]; std::vector<unique_ptr<Expression>> pt;
        for (size_t p = 0u; p < bp.extra_preds.size(); ++p) pt.push_back(bp.extra_preds[p]->Copy());
        for (size_t p = 0u; p < shared_and.size(); ++p) pt.push_back(shared_and[p]->Copy());
        DeviceBuffer bm; bool hbm = false;
        if (!RunSemiBranchBitmaskOnGpu(state, node, psrc, bsrc, flipped, bp.equi_conds, BuildConjunctionFromList(pt),
                                       bp.pure_equi && shared_and.empty(), rbind, rdepth, last_join_var, bm, hbm, mall)) return false;
        if (mall) break;
        if (!hbm) continue;
        umask = hum ? BuildValidityBitmaskOpOnGpu(state, TENZZA_EW_VALIDITY_OR, umask, &bm, prows, "JoinAlgebraicRewrite:VALIDITY_OR") : std::move(bm); hum = true;
    }
    return FinalizeSemiAntiMaskTableOnGpu(state, node, psrc, is_semi, flipped, late_ov, last_join_var, std::move(umask), hum, mall, out_table);
}

bool ExecuteDisjunctiveEquiJoinRewrite(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                      TenzzaJoinKind jkind, bool flipped, const LateProbePayloadOverride *late_ov, int rdepth, DeviceTable &out_table) {
    if (!node.join_conditions.empty() || !node.join_predicate || !lhs.row_count || !rhs.row_count) return false;
    const bool sa = (jkind == TENZZA_JOIN_SEMI || jkind == TENZZA_JOIN_ANTI), mk = (jkind == TENZZA_JOIN_MARK);
    const bool io = (node.join_type == JoinType::INNER || node.join_type == JoinType::LEFT || node.join_type == JoinType::RIGHT);
    if ((!sa && !mk && !io) || ((io || mk) && (lhs.has_filter_bitmask || rhs.has_filter_bitmask))) return false;
    std::unordered_set<uint64_t> lb, rb; std::vector<DisjunctiveBranchPlan> branches; std::vector<const Expression *> shared;
    if (!BuildDisjointBindingSets(lhs, rhs, lb, rb) || !ParseDisjunctiveEquiBranches(*node.join_predicate, lb, rb, !mk, branches, shared)) return false;
    if (sa) return EvalDisjunctiveSemiAntiOnGpu(state, node, lhs, rhs, jkind == TENZZA_JOIN_SEMI, flipped, branches, shared, late_ov, rdepth, out_table);
    if (mk) {
        DeviceColumn acc; bool ha = false; std::string last_join_var;
        for (size_t b = 0u; b < branches.size(); ++b) {
            ExecNode bn = MakeSynthJoinNode(node, JoinType::MARK); CopyEquiConds(branches[b].equi_conds, bn.join_conditions);
            std::vector<unique_ptr<Expression>> pt; for (size_t p = 0u; p < branches[b].extra_preds.size(); ++p) pt.push_back(branches[b].extra_preds[p]->Copy());
            bn.join_predicate = BuildConjunctionFromList(pt); JoinExecOptions so; so.rewrite_depth = rdepth + 1;
            DeviceTable br = GpuJoinProbeOp::ExecuteJoinOnTables(state, bn, lhs, rhs, so); if (br.columns.empty()) return false;
            last_join_var = CaptureLastExecutedJoinVariant(state);
            acc = ha ? gpu_micro::EvalBinaryOp(state, acc, br.columns.back(), TENZZA_EOP_OR, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN) : std::move(br.columns.back()); ha = true;
        }
        RestoreJoinProfileVariantIfPresent(state, last_join_var);
        DeviceTable out; out.row_count = lhs.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs, node.left_projection_map, state.device_id, out); ShareFilterBitmaskMeta(lhs, out);
        out.columns.push_back(std::move(acc)); out_table = std::move(out); return true;
    }
    std::vector<unique_ptr<Expression>> ntp(branches.size());
    for (size_t b = 0u; b + 1u < branches.size(); ++b) {
        const auto &bp = branches[b];
        if (bp.all_conjuncts.size() == 1u) ntp[b] = MakeNotTrueExpr(*bp.all_conjuncts[0]);
        else {
            auto d = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
            for (size_t c = 0u; c < bp.all_conjuncts.size(); ++c) { unique_ptr<Expression> s = MakeNotTrueExpr(*bp.all_conjuncts[c]); if (!s) return false; d->children.push_back(std::move(s)); }
            ntp[b] = std::move(d);
        }
        if (!ntp[b]) return false;
    }
    std::vector<DeviceTable> parts; parts.reserve(branches.size() + 1u);
    std::string last_join_var;
    for (size_t b = 0u; b < branches.size(); ++b) {
        ExecNode bn = MakeSynthJoinNode(node, JoinType::INNER); CopyEquiConds(branches[b].equi_conds, bn.join_conditions);
        std::vector<unique_ptr<Expression>> pt;
        for (size_t p = 0u; p < branches[b].extra_preds.size(); ++p) pt.push_back(branches[b].extra_preds[p]->Copy());
        for (size_t p = 0u; p < shared.size(); ++p) pt.push_back(shared[p]->Copy());
        for (size_t prev = 0u; prev < b; ++prev) pt.push_back(ntp[prev]->Copy());
        bn.join_predicate = BuildConjunctionFromList(pt); JoinExecOptions so; so.late_override = late_ov; so.rewrite_depth = rdepth + 1;
        DeviceTable br = GpuJoinProbeOp::ExecuteJoinOnTables(state, bn, lhs, rhs, so); EnsureCompactedOnGpu(br, state.device_id);
        last_join_var = CaptureLastExecutedJoinVariant(state);
        if (br.row_count > 0ULL) parts.push_back(std::move(br));
    }
    if (node.join_type == JoinType::LEFT || node.join_type == JoinType::RIGHT) {
        const bool is_r = (node.join_type == JoinType::RIGHT);
        const DeviceTable &eot = is_r ? ((late_ov && late_ov->orig_rhs) ? *late_ov->orig_rhs : rhs) : ((late_ov && late_ov->orig_lhs) ? *late_ov->orig_lhs : lhs);
        const auto &opm = is_r ? node.right_projection_map : node.left_projection_map;
        const size_t ooc = opm.empty() ? eot.columns.size() : opm.size(); if (ooc > node.output_types.size()) return false;
        const size_t npc = node.output_types.size() - ooc;
        ExecNode an = MakeSynthJoinNode(node, is_r ? JoinType::RIGHT_ANTI : JoinType::ANTI, false); an.kind = ExecNodeKind::ANY_JOIN;
        an.left_projection_map = node.left_projection_map; an.right_projection_map = node.right_projection_map;
        for (size_t c = is_r ? npc : 0u; c < (is_r ? node.output_types.size() : ooc); ++c) { an.output_types.push_back(node.output_types[c]); an.output_bindings.push_back(node.output_bindings[c]); }
        DeviceTable unm;
        if (!EvalDisjunctiveSemiAntiOnGpu(state, an, lhs, rhs, false, is_r, branches, shared, late_ov, rdepth, unm)) return false;
        EnsureCompactedOnGpu(unm, state.device_id);
        if (unm.row_count > 0ULL) {
            DeviceTable pad; pad.row_count = unm.row_count; pad.device_id = state.device_id; pad.bindings = node.output_bindings;
            if (is_r) { for (size_t c = 0u; c < npc; ++c) pad.columns.push_back(MakeAllNullColumnOnGpu(node.output_types[c], unm.row_count, state.device_id)); for (size_t c = 0u; c < unm.columns.size(); ++c) pad.columns.push_back(std::move(unm.columns[c])); }
            else { for (size_t c = 0u; c < unm.columns.size(); ++c) pad.columns.push_back(std::move(unm.columns[c])); for (size_t c = ooc; c < node.output_types.size(); ++c) pad.columns.push_back(MakeAllNullColumnOnGpu(node.output_types[c], unm.row_count, state.device_id)); }
            parts.push_back(std::move(pad));
        }
    }
    RestoreJoinProfileVariantIfPresent(state, last_join_var);
    if (parts.empty()) out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    else if (parts.size() == 1u) { parts[0].bindings = node.output_bindings; out_table = std::move(parts[0]); }
    else out_table = ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings);
    return true;
}

DeviceTable BuildCountStarResultTable(ExecRuntimeState &state, const ExecNode &agg, int64_t val) {
    DeviceTable out; out.row_count = 1ULL; out.device_id = state.device_id; out.bindings = agg.output_bindings;
    for (size_t i = 0u; i < agg.expressions.size(); ++i) {
        DeviceColumn c = MakeConstantColumnOnGpu(Value::BIGINT(val), LogicalType::BIGINT, 1ULL, state.device_id);
        if (i < agg.output_types.size() && c.logical_type != agg.output_types[i]) c = CastColumnOnGpu(state, c, agg.output_types[i]);
        out.columns.push_back(std::move(c));
    }
    return out;
}

bool EvalEquiJoinCountStarZeroMat(ExecRuntimeState &state, const DeviceTable &btbl, const DeviceTable &ptbl, bool bil,
                                  const std::vector<const ExecJoinCondSpec *> &conds, int64_t &cnt_out) {
    cnt_out = 0LL;
    if (conds.empty() || conds.size() > TENZZA_JOIN_MAX_KEYS || !GetNativeAnalyticalApi().HasHashJoin()) return false;
    DeviceTable bw, pw; bw.row_count = btbl.row_count; bw.device_id = pw.device_id = state.device_id; pw.row_count = ptbl.row_count; ShareFilterBitmaskMeta(ptbl, pw);
    std::vector<TenzzaJoinKeySpec> ksp(conds.size());
    auto pk = [&](DeviceColumn &c) { if (c.IsTransientDict() || (state.device_id != 0 && c.IsGpuColumnStoreRef()) || (c.IsIndexedStoreRef() && !c.CanUseIndexedFlexStr())) EnsureFlatOnGpu(c, state.device_id); };
    for (size_t k = 0u; k < conds.size(); ++k) {
        DeviceColumn bc = EvaluateExprOnGpu(state, btbl, bil ? *conds[k]->left : *conds[k]->right, ExprLoweringSite::JOIN_RESIDUAL);
        DeviceColumn pc = EvaluateExprOnGpu(state, ptbl, bil ? *conds[k]->right : *conds[k]->left, ExprLoweringSite::JOIN_RESIDUAL);
        if (bc.logical_type != pc.logical_type || bc.dtype != pc.dtype || bc.IsNativeNested() || pc.IsNativeNested()) return false;
        pk(bc); pk(pc); ksp[k] = TenzzaJoinKeySpec{}; ksp[k].build_col_idx = ksp[k].probe_col_idx = static_cast<uint32_t>(k);
        ksp[k].is_not_distinct_from = (conds[k]->comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u; ksp[k].cmp_op = TENZZA_JOIN_CMP_EQ;
        bw.columns.push_back(std::move(bc)); pw.columns.push_back(std::move(pc));
    }
    std::vector<TenzzaColumnView> bv, pv; const TenzzaTableDesc bd = BuildTableDescAllowIndexed(bw, bv), pd = BuildTableDescAllowIndexed(pw, pv);
    TenzzaAggSpec as{}; as.agg_op = TENZZA_AGG_OP_COUNT_STAR;
    TenzzaAggPlanDesc ap{}; ap.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE; ap.num_aggs = 1u; ap.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    ap.aggs = &as; ap.d_global_filter_bitmask_or_null = pw.has_filter_bitmask ? pw.filter_bitmask.As<uint64_t>() : nullptr;
    DeviceColumn oc = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 1ULL, 0ULL, true, state.device_id); TenzzaColumnView ov = oc.MakeMutableView();
    TenzzaAggResultDesc ar{}; ar.capacity_groups = 1ULL; ar.out_agg_cols = &ov;
    TenzzaJoinPlanDesc jp{}; jp.join_kind = TENZZA_JOIN_INNER; jp.variant_hint = TENZZA_JOIN_VARIANT_AUTO; jp.num_keys = static_cast<uint32_t>(ksp.size());
    jp.keys = &ksp[0]; jp.enable_zero_mat_agg_sink = 1u; jp.chained_agg_plan_or_null = &ap;
    TenzzaJoinResultDesc jr{}; jr.chained_agg_result_or_null = &ar;
    const int32_t rc = GetNativeAnalyticalApi().join_core_eval(&bd, &pd, &jp, &jr, state.device_id);
    if (rc == TENZZA_JOIN_ERR_UNSUPPORTED) return false;
    if (rc != TENZZA_JOIN_OK) ThrowOnJoinStatus(rc);
    state.RecordVariant("join.disjunctive_count_star_ie", "join_disjunctive_ie"); state.RecordKernelLaunch(1ULL);
    if (ar.out_num_groups > 0ULL) oc.data.CopyToHost(&cnt_out, sizeof(int64_t));
    return true;
}

} // namespace

namespace join_sink_detail {

bool ExecuteJoinAlgebraicRewriteWithDepth(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                          const LateProbePayloadOverride *late_ov, int rdepth, JoinLateMatContext *lmat_opt, DeviceTable &out_table) {
    int32_t fh = TENZZA_JOIN_VARIANT_AUTO; TenzzaJoinKind jk = TENZZA_JOIN_INNER; bool fl = false;
    if (rdepth > 0 || TryParseForcedJoinVariant(state.forced_variant, fh) || !TryMapDuckDbJoinType(node.join_type, jk, fl)) return false;
    switch (node.phys_plan.join_dispatch) {
    case JoinDispatchKind::DisjunctiveEqui:
        return ExecuteDisjunctiveEquiJoinRewrite(state, node, lhs, rhs, jk, fl, late_ov, rdepth, out_table);
    case JoinDispatchKind::SemiAntiExtremal:
        return ExecuteSemiAntiMarkExtremalRewrite(state, node, lhs, rhs, jk, fl, late_ov, rdepth, lmat_opt, out_table) ||
               ExecuteSemiAntiBuildTupleDedup(state, node, lhs, rhs, jk, fl, late_ov, rdepth, lmat_opt, out_table);
    default:
        break;
    }
    if (node.join_conditions.empty() && node.join_predicate && ExecuteDisjunctiveEquiJoinRewrite(state, node, lhs, rhs, jk, fl, late_ov, rdepth, out_table)) return true;
    if (ExecuteSemiAntiMarkExtremalRewrite(state, node, lhs, rhs, jk, fl, late_ov, rdepth, lmat_opt, out_table)) return true;
    return ExecuteSemiAntiBuildTupleDedup(state, node, lhs, rhs, jk, fl, late_ov, rdepth, lmat_opt, out_table);
}

} // namespace join_sink_detail

bool ExecuteDisjunctiveInnerCountStarOnGpu(ExecRuntimeState &state, const ExecNode &agg, DeviceTable &out_table) {
    if (IsJoinTier1Base(state, &agg.phys_plan) || !state.forced_variant.empty() || agg.kind != ExecNodeKind::AGGREGATE ||
        agg.has_extended_aggs || agg.has_grouping_sets || agg.has_agg_filters || !ast_analysis::IsAllCountStarAggNode(agg, false) ||
        !GetNativeAnalyticalApi().HasHashJoin()) return false;
    const ExecNode *cur = agg.children[0].get();
    for (size_t p = 0u; cur && p < 8u && cur->children.size() == 1u && cur->children[0] && ast_analysis::IsTrivialProjNodeAst(*cur); ++p) cur = cur->children[0].get();
    if (!cur || (cur->kind != ExecNodeKind::ANY_JOIN && cur->kind != ExecNodeKind::COMPARISON_JOIN) || cur->join_type != JoinType::INNER ||
        !cur->join_conditions.empty() || !cur->join_predicate || cur->children.size() != 2u || !cur->children[0] || !cur->children[1]) return false;
    std::unordered_set<uint64_t> lb, rb;
    for (size_t i = 0u; i < cur->children[0]->output_bindings.size(); ++i) lb.insert(PackBindingKey(cur->children[0]->output_bindings[i]));
    for (size_t i = 0u; i < cur->children[1]->output_bindings.size(); ++i) rb.insert(PackBindingKey(cur->children[1]->output_bindings[i]));
    std::vector<DisjunctiveBranchPlan> branches; std::vector<const Expression *> shared;
    if (!ParseDisjunctiveEquiBranches(*cur->join_predicate, lb, rb, false, branches, shared) || branches.size() < 2u || branches.size() > 4u || !shared.empty()) return false;
    size_t teq = 0u;
    for (size_t b = 0u; b < branches.size(); ++b) {
        if (!branches[b].pure_equi || branches[b].equi_conds.empty()) return false;
        teq += branches[b].equi_conds.size();
        for (size_t k = 0u; k < branches[b].equi_conds.size(); ++k) {
            const auto &jc = branches[b].equi_conds[k]; TenzzaDType dt = TENZZA_DTYPE_I64;
            if (!jc.left || !jc.right || jc.left->return_type != jc.right->return_type || !TryMapLogicalTypeToBridgeDType(jc.left->return_type, dt) || jc.left->return_type.IsNested()) return false;
        }
    }
    if (teq > TENZZA_JOIN_MAX_KEYS) return false;
    DeviceTable lhs = ExecuteJoinChildNode(state, *cur->children[0]); EnsureHostTableUploadedToGpu(state, lhs);
    ScopedStoreRefPinGuard lhs_pin(lhs, nullptr);
    DeviceTable rhs = ExecuteJoinChildNode(state, *cur->children[1]); EnsureHostTableUploadedToGpu(state, rhs);
    ScopedStoreRefPinGuard rhs_pin(rhs, nullptr);
    const uint64_t le = EffectiveObservedRows(lhs), re = EffectiveObservedRows(rhs);
    if (!le || !re) { out_table = BuildCountStarResultTable(state, agg, 0LL); return true; }
    const bool bil = (le <= re); DeviceTable &btbl = bil ? lhs : rhs, &ptbl = bil ? rhs : lhs;
    if (btbl.has_filter_bitmask) { EnsureCompactedOnGpu(btbl, state.device_id); if (!btbl.row_count) { out_table = BuildCountStarResultTable(state, agg, 0LL); return true; } }
    const uint32_t m = static_cast<uint32_t>(branches.size()), tmasks = (1u << m); __int128 total = 0; bool all_ok = true;
    for (uint32_t mask = 1u; mask < tmasks; ++mask) {
        uint32_t bits = 0u; std::vector<const ExecJoinCondSpec *> sc;
        for (uint32_t b = 0u; b < m; ++b) {
            if ((mask & (1u << b)) == 0u) continue;
            ++bits;
            for (size_t k = 0u; k < branches[b].equi_conds.size(); ++k) {
                const auto *cand = &branches[b].equi_conds[k]; bool dup = false;
                for (size_t e = 0u; e < sc.size(); ++e) if (sc[e]->comparison == cand->comparison && sc[e]->left->Equals(*cand->left) && sc[e]->right->Equals(*cand->right)) { dup = true; break; }
                if (!dup) sc.push_back(cand);
            }
        }
        int64_t sub = 0LL; bool ok = false;
        for (int pass = 0; pass < 2; ++pass) {
            try { ok = EvalEquiJoinCountStarZeroMat(state, btbl, ptbl, bil, sc, sub); break; }
            catch (const OutOfRangeException &) { if (pass == 0 && ptbl.has_filter_bitmask) { EnsureCompactedOnGpu(ptbl, state.device_id); if (!ptbl.row_count) { out_table = BuildCountStarResultTable(state, agg, 0LL); return true; } continue; } throw; }
            catch (const ConversionException &) { if (pass == 0 && ptbl.has_filter_bitmask) { EnsureCompactedOnGpu(ptbl, state.device_id); if (!ptbl.row_count) { out_table = BuildCountStarResultTable(state, agg, 0LL); return true; } continue; } throw; }
        }
        if (!ok) { all_ok = false; break; }
        total += (bits & 1u) ? static_cast<__int128>(sub) : -static_cast<__int128>(sub);
    }
    if (all_ok) {
        if (total < 0 || total > static_cast<__int128>(std::numeric_limits<int64_t>::max())) throw OutOfRangeException("Disjunctive join COUNT(*) overflowed BIGINT range");
        out_table = BuildCountStarResultTable(state, agg, static_cast<int64_t>(total)); return true;
    }
    if (ptbl.has_filter_bitmask) EnsureCompactedOnGpu(ptbl, state.device_id);
    JoinExecOptions fo; fo.rewrite_depth = 1; DeviceTable j = GpuJoinProbeOp::ExecuteJoinOnTables(state, *cur, lhs, rhs, fo);
    EnsureCompactedOnGpu(j, state.device_id); out_table = BuildCountStarResultTable(state, agg, static_cast<int64_t>(j.row_count));
    return true;
}

} // namespace tenzza
} // namespace duckdb
