// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Selection-mask changes: MITNAR-1.0, TenzzaLab 2026. Original terms retained.
// Selectivity-ordered conjunction evaluation (bool column & direct compacted row IDs)
// and shared filter/conjunction predicate classification helpers. Strict -std=c++11.

#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_internal.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace dyn_dispatch {

bool IsLowCardFlagTypeId(LogicalTypeId tid) {
    return tid == LogicalTypeId::BOOLEAN || tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::UTINYINT;
}

bool IsTrivialFlagScalarConst(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::BOOLEAN:   return true;
    case LogicalTypeId::TINYINT:   return TinyIntValue::Get(v) == 0 || TinyIntValue::Get(v) == 1;
    case LogicalTypeId::SMALLINT:  return SmallIntValue::Get(v) == 0 || SmallIntValue::Get(v) == 1;
    case LogicalTypeId::INTEGER:   return IntegerValue::Get(v) == 0 || IntegerValue::Get(v) == 1;
    case LogicalTypeId::BIGINT:    return BigIntValue::Get(v) == 0LL || BigIntValue::Get(v) == 1LL;
    case LogicalTypeId::UTINYINT:  return UTinyIntValue::Get(v) <= 1u;
    case LogicalTypeId::USMALLINT: return USmallIntValue::Get(v) <= 1u;
    case LogicalTypeId::UINTEGER:  return UIntegerValue::Get(v) <= 1u;
    case LogicalTypeId::UBIGINT:   return UBigIntValue::Get(v) <= 1ULL;
    default: return false;
    }
}

bool IsNonNullBoundConst(const Expression &expr) {
    return expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
           !expr.Cast<BoundConstantExpression>().value.IsNull();
}

bool IsLosslessWideningCast(const LogicalType &src, const LogicalType &dst, bool int_only) {
    if (src == dst) return true;
    const LogicalTypeId s = src.id(), d = dst.id();
    if (d == LogicalTypeId::BIGINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT || s == LogicalTypeId::INTEGER ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::INTEGER) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::SMALLINT) return s == LogicalTypeId::TINYINT || s == LogicalTypeId::UTINYINT;
    if (d == LogicalTypeId::UBIGINT) return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER;
    if (d == LogicalTypeId::UINTEGER) return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    if (d == LogicalTypeId::USMALLINT) return s == LogicalTypeId::UTINYINT;
    if (int_only) return false;
    if (d == LogicalTypeId::DOUBLE) {
        return s == LogicalTypeId::FLOAT || s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::INTEGER || s == LogicalTypeId::BIGINT || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER || s == LogicalTypeId::UBIGINT;
    }
    return d == LogicalTypeId::TIMESTAMP && s == LogicalTypeId::DATE;
}

bool ExtractSimpleFixedColType(const Expression &expr, LogicalType &col_type_out, bool require_safe_widening) {
    const Expression *cur = &expr;
    for (int depth = 0; cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++depth) {
        if (require_safe_widening && depth >= 4) return false;
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child || bc.child->return_type.id() == LogicalTypeId::VARCHAR ||
            (require_safe_widening && !IsLosslessWideningCast(bc.child->return_type, bc.return_type, true))) return false;
        cur = bc.child.get();
    }
    if (!cur || (cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
                 cur->GetExpressionClass() != ExpressionClass::BOUND_REF) ||
        cur->return_type.id() == LogicalTypeId::VARCHAR) return false;
    col_type_out = cur->return_type;
    return true;
}

bool ExprTouchesVarcharType(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { if (!found && ExprTouchesVarcharType(c)) found = true; });
    return found;
}

void ClassifyFixedPredTierAndRank(const Expression &expr, bool require_safe_widening, int &tier_out, int &sub_rank_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    tier_out = 2; sub_rank_out = 0;
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        LogicalType col_t; const Expression *const_side = nullptr; bool is_cc = false;
        if (cmp.left && cmp.right) {
            if (ExtractSimpleFixedColType(*cmp.left, col_t, require_safe_widening) && IsNonNullBoundConst(*cmp.right)) {
                is_cc = true; const_side = cmp.right.get();
            } else if (ExtractSimpleFixedColType(*cmp.right, col_t, require_safe_widening) && IsNonNullBoundConst(*cmp.left)) {
                is_cc = true; const_side = cmp.left.get();
            }
        }
        if (is_cc && et == ExpressionType::COMPARE_EQUAL) {
            const LogicalTypeId cid = col_t.id();
            if (!IsLowCardFlagTypeId(cid) && !(const_side && IsTrivialFlagScalarConst(*const_side))) {
                tier_out = 0;
                sub_rank_out = (cid == LogicalTypeId::BIGINT || cid == LogicalTypeId::UBIGINT ||
                                cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ || cid == LogicalTypeId::DOUBLE)
                                   ? 0 : ((cid == LogicalTypeId::INTEGER || cid == LogicalTypeId::UINTEGER ||
                                           cid == LogicalTypeId::DATE || cid == LogicalTypeId::FLOAT) ? 1 : 2);
            } else { tier_out = 1; sub_rank_out = 1; }
            return;
        }
        if (is_cc && (et == ExpressionType::COMPARE_LESSTHAN || et == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
                      et == ExpressionType::COMPARE_GREATERTHAN || et == ExpressionType::COMPARE_GREATERTHANOREQUALTO)) {
            tier_out = 1; return;
        }
        if (is_cc && et == ExpressionType::COMPARE_NOTEQUAL && !require_safe_widening) { tier_out = 1; sub_rank_out = 2; }
        return;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) { tier_out = 1; return; }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u && op.children.size() <= 9u && op.children[0]) {
            LogicalType col_t;
            if (ExtractSimpleFixedColType(*op.children[0], col_t, require_safe_widening) && !IsLowCardFlagTypeId(col_t.id())) {
                bool all_c = true, any_nf = false;
                for (size_t i = 1u; i < op.children.size(); ++i) {
                    if (!op.children[i] || !IsNonNullBoundConst(*op.children[i])) { all_c = false; break; }
                    if (!IsTrivialFlagScalarConst(*op.children[i])) any_nf = true;
                }
                if (all_c) { tier_out = any_nf ? 0 : 1; sub_rank_out = any_nf ? 3 : (require_safe_widening ? 1 : 2); return; }
            }
        }
        if (!require_safe_widening && (et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL ||
                                       et == ExpressionType::COMPARE_NOT_IN)) { tier_out = 1; sub_rank_out = 2; }
        return;
    }
    sub_rank_out = require_safe_widening ? 1 : 0;
}

DeviceTable MakeMaskedTableViewOnGpu(const DeviceTable &input, DeviceColumn &bool_mask, int32_t device_id) {
    if (bool_mask.IsStoreRef()) EnsureFlatOnGpu(bool_mask, device_id);
    DeviceBuffer bits = PackBoolColumnToBitmaskOnGpu(bool_mask, device_id);
    if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
        bits = IntersectBitmasksOnGpu(bits, input.filter_bitmask, input.row_count, device_id);
    }
    DeviceTable sub;
    sub.row_count = input.row_count; sub.device_id = input.device_id; sub.bindings = input.bindings;
    sub.columns.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) sub.columns.push_back(ShareColumn(input.columns[c]));
    sub.has_filter_bitmask = true; sub.filter_bitmask = std::move(bits);
    return sub;
}

void RemapRowIdsOnGpu(ExecRuntimeState &state, DeviceBuffer &cur_ids, uint64_t &cur_surv,
                      const DeviceBuffer &d_sub_ids, uint64_t next_surv, const char *err_ctx) {
    if (next_surv == 0ULL) { cur_ids.Reset(); cur_surv = 0ULL; return; }
    if (next_surv == cur_surv) return;
    DeviceBuffer d_mapped(next_surv * sizeof(uint32_t), state.device_id);
    TenzzaColumnView sv, dv; std::memset(&sv, 0, sizeof(sv)); std::memset(&dv, 0, sizeof(dv));
    sv.d_data = cur_ids.Data(); sv.row_count = cur_surv; sv.dtype = TENZZA_DTYPE_U32; sv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.d_data = d_mapped.Data(); dv.row_count = next_surv; dv.dtype = TENZZA_DTYPE_U32; dv.storage_kind = TENZZA_STORAGE_FLAT;
    CheckPrimStatus(GetPrimitivesApi().gather(&sv, d_sub_ids.As<int32_t>(), next_surv, 0u, &dv, state.device_id), err_ctx);
    state.RecordKernelLaunch(1ULL);
    cur_ids = std::move(d_mapped); cur_surv = next_surv;
}

void SelectNonzeroAndRemapRowIdsOnGpu(ExecRuntimeState &state, DeviceBuffer &cur_ids, uint64_t &cur_surv,
                                      const uint8_t *d_bool_or_null, const uint64_t *d_valid_or_null,
                                      const char *sel_ctx, const char *map_ctx) {
    DeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
    uint64_t next_surv = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(d_bool_or_null, d_valid_or_null, cur_surv,
                                                      d_sub_ids.As<uint32_t>(), &next_surv, state.device_id), sel_ctx);
    state.RecordKernelLaunch(1ULL);
    RemapRowIdsOnGpu(state, cur_ids, cur_surv, d_sub_ids, next_surv, map_ctx);
}

} // namespace dyn_dispatch

namespace {

using namespace expr_eval_detail;

bool ExprContainsBoundFunction(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { if (!found && ExprContainsBoundFunction(c)) found = true; });
    return found;
}

struct RankedConjunctionPred { int tier, sub_rank; size_t orig_idx; const Expression *expr; };

bool RankAndSortConjunctionPreds(const ExecRuntimeState &state, const DeviceTable &input,
                                 const std::vector<const Expression *> &flat_preds,
                                 ExprLoweringSite site, std::vector<RankedConjunctionPred> &ranked) {
    if (!state.active_node_plan || !state.active_node_plan->expr_plan ||
        !state.active_node_plan->expr_plan->compiled) return false;
    const auto &plan = *state.active_node_plan->expr_plan;
    ExprLoweringOptions opts; opts.site = site; opts.external_input_types.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) opts.external_input_types.push_back(input.columns[c].logical_type);
    ranked.clear(); ranked.reserve(flat_preds.size());
    for (size_t i = 0u; i < flat_preds.size(); ++i) {
        const Expression *p = flat_preds[i];
        const auto *cn = FindCompiledExpr(plan, p);
        if (!cn || !(cn->flags & expr_plan_flags::kPredicateReorderSafe)) return false;
        CheckNonBinaryCollationOrThrow(*p);
        RankedConjunctionPred r = {2, 0, i, p};
        const bool has_fn = ExprContainsBoundFunction(*p);
        if (dyn_dispatch::ExprTouchesVarcharType(*p)) {
            const ExpressionClass cls = p->GetExpressionClass();
            r.tier = 3;
            r.sub_rank = (!has_fn && (cls == ExpressionClass::BOUND_COMPARISON ||
                                      (cls == ExpressionClass::BOUND_OPERATOR &&
                                       (p->GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
                                        p->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL)))) ? 0 : 1;
        } else if (has_fn && (RequiresRecursiveGpuEval(*p) || !ExprProgramLowerer::LowerExpression(*p, opts).ok)) {
            r.tier = 3; r.sub_rank = 2;
        } else {
            dyn_dispatch::ClassifyFixedPredTierAndRank(*p, true, r.tier, r.sub_rank);
        }
        ranked.push_back(r);
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const RankedConjunctionPred &a, const RankedConjunctionPred &b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        return (a.sub_rank != b.sub_rank) ? (a.sub_rank < b.sub_rank) : (a.orig_idx < b.orig_idx);
    });
    return true;
}

void EnsureBoolFlat(ExecRuntimeState &state, DeviceColumn &col) {
    if (col.IsStoreRef()) EnsureFlatOnGpu(col, state.device_id);
    if (col.dtype != TENZZA_DTYPE_BOOL) col = CastColumnOnGpu(state, col, LogicalType::BOOLEAN);
}

DeviceColumn EvaluatePredListDirectOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const std::vector<const Expression *> &preds, ExprLoweringSite site) {
    if (preds.empty()) return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count, state.device_id);
    if (preds.size() == 1u) {
        DeviceColumn s = EvaluateExprOnGpu(state, input, *preds[0], site);
        return (s.dtype != TENZZA_DTYPE_BOOL) ? CastColumnOnGpu(state, s, LogicalType::BOOLEAN) : std::move(s);
    }
    bool all_fusable = true;
    for (size_t i = 0u; i < preds.size(); ++i) {
        if (!preds[i] || preds[i]->return_type.id() != LogicalTypeId::BOOLEAN || RequiresRecursiveGpuEval(*preds[i])) {
            all_fusable = false; break;
        }
    }
    if (all_fusable) {
        vector<unique_ptr<Expression>> copies; copies.reserve(preds.size());
        for (size_t i = 0u; i < preds.size(); ++i) copies.push_back(preds[i]->Copy());
        ExprLoweringOptions opts; opts.site = site;
        for (size_t c = 0u; c < input.columns.size(); ++c) opts.external_input_types.push_back(input.columns[c].logical_type);
        LoweredExprProgram lowered = ExprProgramLowerer::LowerConjunction(copies, opts);
        if (lowered.ok) {
            DeviceColumn fused_out;
            try { if (ExecuteLoweredProgramOnGpu(state, input, lowered, LogicalType::BOOLEAN, fused_out)) return fused_out; }
            catch (const FlatVarcharOverflowException &) {}
        } else if (lowered.fail_code == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        }
    }
    DeviceColumn acc = EvaluateExprOnGpu(state, input, *preds[0], site);
    if (acc.dtype != TENZZA_DTYPE_BOOL) acc = CastColumnOnGpu(state, acc, LogicalType::BOOLEAN);
    const bool mask_and = input.row_count > 0ULL && input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
                          (site == ExprLoweringSite::WHERE_FILTER || site == ExprLoweringSite::HAVING_FILTER);
    for (size_t i = 1u; i < preds.size(); ++i) {
        // Flattened predicates must observe the same Select semantics as
        // a nested AND. A table mask alone cannot guard a standalone VM.
        const auto *plan = state.active_node_plan ? state.active_node_plan->expr_plan.get() : nullptr;
        const auto *cn = plan && plan->compiled ? FindCompiledExpr(*plan, preds[i]) : nullptr;
        const bool select = mask_and && (!cn || !(cn->flags & expr_plan_flags::kPredicateReorderSafe));
        DeviceColumn rhs = select ? EvaluateSelectedBranch(state, input, *preds[i], acc, LogicalType::BOOLEAN, site, cn)
                                  : EvaluateExprOnGpu(state, input, *preds[i], site, cn);
        if (rhs.dtype != TENZZA_DTYPE_BOOL) rhs = CastColumnOnGpu(state, rhs, LogicalType::BOOLEAN);
        acc = EvalBinaryVmOp(state, TENZZA_EOP_AND, acc, rhs, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    return acc;
}

void SelectMaskRowIds(ExecRuntimeState &state, const DeviceTable &input, DeviceColumn &mask,
                      DeviceBuffer &d_ids_out, uint64_t &surv_out, const char *ctx) {
    EnsureBoolFlat(state, mask);
    d_ids_out.Allocate(input.row_count * sizeof(uint32_t), state.device_id); surv_out = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
        DeviceBuffer mb = IntersectBitmasksOnGpu(PackBoolColumnToBitmaskOnGpu(mask, state.device_id),
                                                 input.filter_bitmask, input.row_count, state.device_id);
        CheckPrimStatus(papi.select_nonzero(nullptr, mb.As<uint64_t>(), input.row_count, d_ids_out.As<uint32_t>(), &surv_out, state.device_id), ctx);
    } else {
        CheckPrimStatus(papi.select_nonzero(mask.data.As<uint8_t>(), mask.has_nulls ? mask.valid_bits.As<uint64_t>() : nullptr,
                                            input.row_count, d_ids_out.As<uint32_t>(), &surv_out, state.device_id), ctx);
    }
    state.RecordKernelLaunch(1ULL);
}

bool GatherAndEvalSubset(ExecRuntimeState &state, const DeviceTable &input, const std::vector<const Expression *> &sub_preds,
                         const DeviceBuffer &d_ids, uint64_t surv, ExprLoweringSite site, DeviceColumn &sub_mask_out) {
    std::vector<uint8_t> needed(input.columns.size(), 0u); bool ok = true;
    for (size_t i = 0u; i < sub_preds.size() && ok; ++i) CollectReferencedInputCols(*sub_preds[i], input, needed, ok);
    if (!ok) return false;
    DeviceTable sub;
    try { sub = fused_stage_op::GatherCompactTableSubset(input, needed, d_ids.As<int32_t>(), surv, false, state.device_id, &state); }
    catch (const OutOfRangeException &) { return false; }
    catch (const FlatVarcharOverflowException &) { return false; }
    sub_mask_out = EvaluatePredListDirectOnGpu(state, sub, sub_preds, site);
    EnsureBoolFlat(state, sub_mask_out);
    return true;
}

bool FilterSubsetInPlace(ExecRuntimeState &state, const DeviceTable &input, const std::vector<const Expression *> &sub_preds,
                         ExprLoweringSite site, DeviceBuffer &cur_ids, uint64_t &cur_count) {
    if (sub_preds.empty() || cur_count == 0ULL) return true;
    DeviceColumn sm;
    if (!GatherAndEvalSubset(state, input, sub_preds, cur_ids, cur_count, site, sm)) return false;
    dyn_dispatch::SelectNonzeroAndRemapRowIdsOnGpu(
        state, cur_ids, cur_count, sm.data.As<uint8_t>(), sm.has_nulls ? sm.valid_bits.As<uint64_t>() : nullptr,
        "EvalConjunctionToRowIdsOnGpu:select_nonzero", "EvalConjunctionToRowIdsOnGpu:map_ids");
    return true;
}

bool GatherEvalAndScatterMask(ExecRuntimeState &state, const DeviceTable &input, const std::vector<const Expression *> &sub_preds,
                                 const DeviceBuffer &d_ids, uint64_t surv, ExprLoweringSite site, DeviceColumn &out_mask) {
    DeviceColumn sm;
    if (!GatherAndEvalSubset(state, input, sub_preds, d_ids, surv, site, sm) ||
        !TryScatterBoolMaskOnGpu(sm, d_ids.As<uint32_t>(), surv, input.row_count, state.device_id, out_mask)) return false;
    state.RecordKernelLaunch(1ULL);
    return true;
}

DeviceColumn EvalVarcharAfterMask(ExecRuntimeState &state, const DeviceTable &input, DeviceColumn &base_mask,
                                  const DeviceBuffer &d_ids, uint64_t surv, const std::vector<const Expression *> &vc,
                                  ExprLoweringSite site) {
    if (surv == 0ULL) return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, input.row_count, state.device_id);
    DeviceColumn out_mask;
    if (surv < input.row_count / 4ULL && GatherEvalAndScatterMask(state, input, vc, d_ids, surv, site, out_mask)) return out_mask;
    DeviceTable mi = dyn_dispatch::MakeMaskedTableViewOnGpu(input, base_mask, state.device_id);
    return EvalBinaryVmOp(state, TENZZA_EOP_AND, base_mask, EvaluatePredListDirectOnGpu(state, mi, vc, site), LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
}

void EvalVarcharAfterMaskToIds(ExecRuntimeState &state, const DeviceTable &input, DeviceColumn &base_mask,
                               DeviceBuffer &d_ids, uint64_t surv, const std::vector<const Expression *> &vc,
                               ExprLoweringSite site, DeviceBuffer &d_surv_out, uint64_t &surv_out) {
    if (surv == 0ULL) { surv_out = 0ULL; return; }
    if (surv < input.row_count / 4ULL && FilterSubsetInPlace(state, input, vc, site, d_ids, surv)) {
        d_surv_out = std::move(d_ids); surv_out = surv; return;
    }
    DeviceTable mi = dyn_dispatch::MakeMaskedTableViewOnGpu(input, base_mask, state.device_id);
    DeviceColumn fm = EvalBinaryVmOp(state, TENZZA_EOP_AND, base_mask, EvaluatePredListDirectOnGpu(state, mi, vc, site),
                                     LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    SelectMaskRowIds(state, input, fm, d_surv_out, surv_out, "EvalConjunctionToRowIdsOnGpu:select_nonzero");
}

bool RestReadsExtraColOrVarchar(const DeviceTable &input, const std::vector<RankedConjunctionPred> &ranked) {
    std::vector<uint8_t> fc(input.columns.size(), 0u), rc(input.columns.size(), 0u); bool fr = true, rr = true;
    CollectReferencedInputCols(*ranked[0].expr, input, fc, fr);
    for (size_t i = 1u; i < ranked.size(); ++i) {
        if (ranked[i].tier == 3) return true;
        CollectReferencedInputCols(*ranked[i].expr, input, rc, rr);
    }
    if (fr && rr) for (size_t c = 0u; c < input.columns.size(); ++c) if (rc[c] && !fc[c]) return true;
    return false;
}

void SplitFixedAndVarchar(const std::vector<RankedConjunctionPred> &ranked, size_t start_idx,
                          std::vector<const Expression *> &fx, std::vector<const Expression *> &vc) {
    fx.clear(); vc.clear();
    for (size_t i = start_idx; i < ranked.size(); ++i) (ranked[i].tier == 3 ? vc : fx).push_back(ranked[i].expr);
}

} // namespace

DeviceColumn EvaluateConjunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const vector<unique_ptr<Expression>> &predicates, ExprLoweringSite site) {
    if (predicates.empty()) return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count, state.device_id);
    if (input.row_count == 0ULL) return AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true, state.device_id);
    std::vector<const Expression *> flat; flat.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) if (predicates[i]) ops_detail::FlattenConjunctionAndExprs(*predicates[i], flat);
    if (flat.empty()) return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count, state.device_id);
    if (flat.size() == 1u) {
        DeviceColumn s = EvaluateExprOnGpu(state, input, *flat[0], site);
        return (s.dtype != TENZZA_DTYPE_BOOL) ? CastColumnOnGpu(state, s, LogicalType::BOOLEAN) : std::move(s);
    }

    std::vector<RankedConjunctionPred> ranked;
    if (site == ExprLoweringSite::WHERE_FILTER && state.forced_variant.empty() && input.row_count >= 100000ULL &&
        input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
        RankAndSortConjunctionPreds(state, input, flat, site, ranked)) {
        if (input.row_count >= 262144ULL && ranked[0].tier == 0 && ranked.size() >= 2u && RestReadsExtraColOrVarchar(input, ranked)) {
            DeviceColumn fm = EvaluateExprOnGpu(state, input, *ranked[0].expr, site);
            DeviceBuffer dids; uint64_t surv = 0ULL;
            SelectMaskRowIds(state, input, fm, dids, surv, "EvaluateConjunctionOnGpu:prewhere_select");
            if (surv == 0ULL) return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, input.row_count, state.device_id);
            std::vector<const Expression *> rf, rv; SplitFixedAndVarchar(ranked, 1u, rf, rv);
            if (surv * 8ULL < input.row_count) {
                DeviceColumn om;
                if (rv.empty() || rf.empty()) {
                    if (GatherEvalAndScatterMask(state, input, rv.empty() ? rf : rv, dids, surv, site, om)) return om;
                } else {
                    DeviceColumn sfm;
                    if (GatherAndEvalSubset(state, input, rf, dids, surv, site, sfm)) {
                        DeviceBuffer d2 = dids.Share(); uint64_t s2 = surv;
                        dyn_dispatch::SelectNonzeroAndRemapRowIdsOnGpu(
                            state, d2, s2, sfm.data.As<uint8_t>(), sfm.has_nulls ? sfm.valid_bits.As<uint64_t>() : nullptr,
                            "EvaluateConjunctionOnGpu:prewhere_stage2_select", "EvaluateConjunctionOnGpu:prewhere_stage2_map_ids");
                        if (s2 == 0ULL) return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, input.row_count, state.device_id);
                        if (GatherEvalAndScatterMask(state, input, rv, d2, s2, site, om)) return om;
                        DeviceColumn ffm;
                        if (TryScatterBoolMaskOnGpu(sfm, dids.As<uint32_t>(), surv, input.row_count, state.device_id, ffm)) {
                            state.RecordKernelLaunch(1ULL);
                            DeviceTable mi = dyn_dispatch::MakeMaskedTableViewOnGpu(input, ffm, state.device_id);
                            return EvalBinaryVmOp(state, TENZZA_EOP_AND, ffm, EvaluatePredListDirectOnGpu(state, mi, rv, site),
                                                  LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                        }
                    }
                }
            }
            if (rf.empty()) return EvalVarcharAfterMask(state, input, fm, dids, surv, rv, site);
            DeviceColumn cm = EvalBinaryVmOp(state, TENZZA_EOP_AND, fm, EvaluatePredListDirectOnGpu(state, input, rf, site),
                                             LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            if (rv.empty()) return cm;
            DeviceBuffer cids; uint64_t csurv = 0ULL;
            SelectMaskRowIds(state, input, cm, cids, csurv, "EvaluateConjunctionOnGpu:prewhere_select");
            return EvalVarcharAfterMask(state, input, cm, cids, csurv, rv, site);
        }
        std::vector<const Expression *> cp, ep; SplitFixedAndVarchar(ranked, 0u, cp, ep);
        if (!cp.empty() && !ep.empty()) {
            DeviceColumn cm = EvaluatePredListDirectOnGpu(state, input, cp, site);
            DeviceBuffer dids; uint64_t surv = 0ULL;
            SelectMaskRowIds(state, input, cm, dids, surv, "EvaluateConjunctionOnGpu:prewhere_select");
            return EvalVarcharAfterMask(state, input, cm, dids, surv, ep, site);
        }
        std::vector<const Expression *> ord; ord.reserve(ranked.size());
        for (size_t i = 0u; i < ranked.size(); ++i) ord.push_back(ranked[i].expr);
        return EvaluatePredListDirectOnGpu(state, input, ord, site);
    }
    return EvaluatePredListDirectOnGpu(state, input, flat, site);
}

bool EvalConjunctionToRowIdsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates, ExprLoweringSite site,
                                         const DeviceBuffer *d_init_row_ids_or_null, uint64_t init_row_count,
                                         DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out) {
    surviving_out = 0ULL; d_surv_ids_out.Reset();
    if (site != ExprLoweringSite::WHERE_FILTER || !state.forced_variant.empty() || input.has_filter_bitmask ||
        input.row_count == 0ULL || input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        predicates.empty()) return false;
    std::vector<const Expression *> flat; flat.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) if (predicates[i]) ops_detail::FlattenConjunctionAndExprs(*predicates[i], flat);
    if (flat.empty()) return false;
    const bool has_init = (d_init_row_ids_or_null != nullptr);
    if (!has_init && (input.row_count < 100000ULL || flat.size() < 2u)) return false;
    if (has_init && init_row_count == 0ULL) return true;
    std::vector<RankedConjunctionPred> ranked;
    if (!RankAndSortConjunctionPreds(state, input, flat, site, ranked)) return false;

    if (has_init) {
        DeviceBuffer cids = d_init_row_ids_or_null->Share(); uint64_t ccnt = init_row_count;
        if (ranked.size() == 1u) {
            if (!FilterSubsetInPlace(state, input, {ranked[0].expr}, site, cids, ccnt)) return false;
            d_surv_ids_out = std::move(cids); surviving_out = ccnt; return true;
        }
        size_t sidx = 0u;
        if (ranked[0].tier == 0) {
            if (!FilterSubsetInPlace(state, input, {ranked[0].expr}, site, cids, ccnt)) return false;
            if (ccnt == 0ULL) return true;
            sidx = 1u;
        }
        std::vector<const Expression *> rf, rv; SplitFixedAndVarchar(ranked, sidx, rf, rv);
        if (!FilterSubsetInPlace(state, input, rf, site, cids, ccnt)) return false;
        if (ccnt == 0ULL) return true;
        if (!FilterSubsetInPlace(state, input, rv, site, cids, ccnt)) return false;
        d_surv_ids_out = std::move(cids); surviving_out = ccnt; return true;
    }

    if (input.row_count >= 262144ULL && ranked[0].tier == 0 && ranked.size() >= 2u && RestReadsExtraColOrVarchar(input, ranked)) {
        DeviceColumn fm = EvaluateExprOnGpu(state, input, *ranked[0].expr, site);
        DeviceBuffer cids; uint64_t csurv = 0ULL;
        SelectMaskRowIds(state, input, fm, cids, csurv, "EvalConjunctionToRowIdsOnGpu:select_nonzero");
        if (csurv == 0ULL) return true;
        std::vector<const Expression *> rf, rv; SplitFixedAndVarchar(ranked, 1u, rf, rv);
        if (csurv * 8ULL < input.row_count && FilterSubsetInPlace(state, input, rf, site, cids, csurv)) {
            if (csurv == 0ULL) return true;
            if (rv.empty() || FilterSubsetInPlace(state, input, rv, site, cids, csurv)) {
                d_surv_ids_out = std::move(cids); surviving_out = csurv; return true;
            }
        }
        if (rf.empty()) { EvalVarcharAfterMaskToIds(state, input, fm, cids, csurv, rv, site, d_surv_ids_out, surviving_out); return true; }
        DeviceColumn cm = EvalBinaryVmOp(state, TENZZA_EOP_AND, fm, EvaluatePredListDirectOnGpu(state, input, rf, site),
                                         LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        if (rv.empty()) { SelectMaskRowIds(state, input, cm, d_surv_ids_out, surviving_out, "EvalConjunctionToRowIdsOnGpu:select_nonzero"); return true; }
        DeviceBuffer chids; uint64_t chsurv = 0ULL;
        SelectMaskRowIds(state, input, cm, chids, chsurv, "EvalConjunctionToRowIdsOnGpu:select_nonzero");
        EvalVarcharAfterMaskToIds(state, input, cm, chids, chsurv, rv, site, d_surv_ids_out, surviving_out);
        return true;
    }
    std::vector<const Expression *> cp, ep; SplitFixedAndVarchar(ranked, 0u, cp, ep);
    if (!cp.empty() && !ep.empty()) {
        DeviceColumn cm = EvaluatePredListDirectOnGpu(state, input, cp, site);
        DeviceBuffer chids; uint64_t chsurv = 0ULL;
        SelectMaskRowIds(state, input, cm, chids, chsurv, "EvalConjunctionToRowIdsOnGpu:select_nonzero");
        EvalVarcharAfterMaskToIds(state, input, cm, chids, chsurv, ep, site, d_surv_ids_out, surviving_out);
        return true;
    }
    return false;
}

} // namespace tenzza
} // namespace duckdb
