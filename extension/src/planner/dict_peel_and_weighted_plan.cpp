// SPDX-License-Identifier: Apache-2.0
// Pure planner-side AST analysis and synthetic ExecNode builders for:
//   - Layer 1A: Generic Single-Column Dictionary Peeling (EvaluateExprOnGpu)
//   - Layer 1B: Compressed-Domain Weighted Pre-Reduction (GpuAggSink)
// Strict -std=c++11; SC-12 pure (ZERO executor/ or optimizer/ includes);
// ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "planner/dict_peel_and_weighted_plan.hpp"

#include "plan/column_type.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_compiler/condition_policy.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "tenzza_agg_api.h"

#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <unordered_set>
#include <utility>

namespace duckdb {
namespace tenzza {

namespace {

bool HasNonBinaryCollationInExprLocal(const Expression &expr, std::string &bad_coll) {
    if (plan::HasNonBinaryVarcharCollationInType(expr.return_type, bad_coll)) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && HasNonBinaryCollationInExprLocal(child, bad_coll)) {
            found = true;
        }
    });
    return found;
}

bool IsDeterministicBinaryExpr(const Expression &expr) {
    if (expr.IsVolatile() || expr.HasSubquery() || expr.HasParameter() ||
        ast_analysis::ExprContainsErrorFunc(expr)) {
        return false;
    }
    std::string bad_coll;
    if (HasNonBinaryCollationInExprLocal(expr, bad_coll)) {
        return false;
    }
    return true;
}

bool AllExprClassesScalarBoundAllowed(const Expression &expr) {
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF:
    case ExpressionClass::BOUND_CONSTANT:
    case ExpressionClass::BOUND_FUNCTION:
    case ExpressionClass::BOUND_CAST:
    case ExpressionClass::BOUND_CASE:
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_OPERATOR:
    case ExpressionClass::BOUND_BETWEEN:
        break;
    default:
        return false;
    }
    bool all_ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (all_ok && !AllExprClassesScalarBoundAllowed(child)) {
            all_ok = false;
        }
    });
    return all_ok;
}

bool IsSupportedBitwiseAggIntegralType(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        return true;
    default:
        return false;
    }
}

bool IsScalarGatherableType(const LogicalType &lt) {
    if (lt.IsNested() || lt.id() == LogicalTypeId::SQLNULL || lt.id() == LogicalTypeId::INVALID) {
        return false;
    }
    const ColumnTypeInfo info = ResolveColumnType(lt);
    return info.Supported() && !info.IsNativeNested();
}

// Strict overflow-free exact types for weighted SUM/AVG:
//   - TINYINT..UBIGINT (2^64 * 2^31 < 2^127) -> HUGEINT
//   - DECIMAL(p <= 28, s) (10^28 * 2^31 < 1.7e38 = INT128_MAX) -> DECIMAL(38, s)
// Explicitly declines HUGEINT, UHUGEINT, DECIMAL(p > 28, s), FLOAT, DOUBLE, etc.
bool IsExactOverflowFreeWeightedType(const LogicalType &lt, LogicalType &widened_out) {
    switch (lt.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        widened_out = LogicalType::HUGEINT;
        return true;
    case LogicalTypeId::DECIMAL: {
        const uint8_t width = DecimalType::GetWidth(lt);
        const uint8_t scale = DecimalType::GetScale(lt);
        if (width > 28u) {
            return false;
        }
        widened_out = LogicalType::DECIMAL(38, scale);
        return true;
    }
    default:
        return false;
    }
}

void RemapBoundRefsRecursive(Expression &expr, size_t from_slot, size_t to_slot) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        auto &br = expr.Cast<BoundReferenceExpression>();
        if (static_cast<size_t>(br.index) == from_slot) {
            br.index = static_cast<idx_t>(to_slot);
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
        RemapBoundRefsRecursive(child, from_slot, to_slot);
    });
}

bool CollectComposedBaseSlots(const Expression &expr,
                              const std::vector<const ExecNode *> &peeled_projs,
                              size_t start_proj_idx,
                              const ExecNode &base_child,
                              std::unordered_set<size_t> &all_slots,
                              std::unordered_set<size_t> *tracked_slots_opt,
                              unique_ptr<Expression> *composed_out_opt = nullptr) {
    if (!IsDeterministicBinaryExpr(expr)) {
        return false;
    }
    unique_ptr<Expression> comp;
    if (!ast_analysis::ComposeExprThroughProjections(expr, peeled_projs, start_proj_idx, comp) ||
        !comp || !IsDeterministicBinaryExpr(*comp)) {
        return false;
    }
    std::unordered_set<size_t> local_slots;
    if (!ast_analysis::CollectExprReferencedSlots(base_child.output_bindings,
                                                  base_child.output_types.size(), *comp, true,
                                                  local_slots)) {
        return false;
    }
    for (auto it = local_slots.begin(); it != local_slots.end(); ++it) {
        all_slots.insert(*it);
        if (tracked_slots_opt != nullptr) {
            tracked_slots_opt->insert(*it);
        }
    }
    if (composed_out_opt != nullptr) {
        *composed_out_opt = std::move(comp);
    }
    return true;
}

unique_ptr<Expression> CloneSyntheticWeightedAggExpr(const BoundAggregateExpression &orig,
                                                     const char *fn_override_or_null,
                                                     const LogicalType &ret_type,
                                                     size_t input_col_idx,
                                                     const LogicalType &input_col_type,
                                                     bool force_non_distinct) {
    unique_ptr<Expression> cp = orig.Copy();
    auto &ba = cp->Cast<BoundAggregateExpression>();
    if (fn_override_or_null != nullptr) {
        ba.function.name = fn_override_or_null;
    }
    ba.return_type = ret_type;
    ba.filter.reset();
    ba.order_bys.reset();
    if (force_non_distinct) {
        ba.aggr_type = AggregateType::NON_DISTINCT;
    }
    ba.children.clear();
    ba.children.push_back(
        make_uniq<BoundReferenceExpression>(input_col_type, static_cast<idx_t>(input_col_idx)));
    return cp;
}

} // namespace

bool IsExprEligibleForDictPeel(const Expression &expr,
                               const vector<ColumnBinding> &bindings,
                               size_t col_count,
                               size_t &single_slot_out) {
    single_slot_out = 0u;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    if (!AllExprClassesScalarBoundAllowed(expr) || !IsDeterministicBinaryExpr(expr) ||
        !IsScalarGatherableType(expr.return_type)) {
        return false;
    }
    return ast_analysis::ResolveSingleReferencedSlot(bindings, col_count, expr, single_slot_out);
}

unique_ptr<Expression> CloneExprWithBoundRefRemap(const Expression &expr,
                                                  size_t from_slot,
                                                  size_t to_slot) {
    unique_ptr<Expression> cp = expr.Copy();
    if (!cp) {
        return nullptr;
    }
    if (from_slot != to_slot) {
        RemapBoundRefsRecursive(*cp, from_slot, to_slot);
    }
    return cp;
}

bool AnalyzeWeightedDomainAggPlan(const ExecNode &agg_node,
                                  const std::vector<const ExecNode *> &peeled_projs,
                                  const ExecNode &base_child,
                                  WeightedDomainAggPlan &out) {
    out = WeightedDomainAggPlan();
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.has_grouping_sets ||
        agg_node.grouping_sets.size() > 1u || !agg_node.grouping_functions.empty()) {
        return false;
    }
    if (agg_node.grouping_sets.size() == 1u &&
        agg_node.grouping_sets[0].size() != agg_node.groups.size()) {
        return false;
    }
    if (NodeHasM4GeneralAggregates(agg_node)) {
        return false;
    }
    const size_t nk = agg_node.groups.size();
    const size_t na = agg_node.expressions.size();
    if ((nk == 0u && na == 0u) || nk > TENZZA_AGG_MAX_KEYS) {
        return false;
    }
    if (agg_node.output_types.size() != nk + na || agg_node.output_bindings.size() != nk + na) {
        return false;
    }
    if (base_child.output_types.empty() ||
        base_child.output_types.size() != base_child.output_bindings.size()) {
        return false;
    }

    std::unordered_set<size_t> all_base_slots;
    std::unordered_set<size_t> agg_base_slots;

    // 1. Verify all peeled PROJECTION expressions trace exclusively to the same base slot.
    for (size_t p = 0u; p < peeled_projs.size(); ++p) {
        const ExecNode *pn = peeled_projs[p];
        if (!pn || pn->kind != ExecNodeKind::PROJECTION || pn->is_scalar_subquery_error_guard ||
            pn->expressions.size() != pn->output_bindings.size() ||
            pn->output_types.size() != pn->expressions.size()) {
            return false;
        }
        for (size_t i = 0u; i < pn->expressions.size(); ++i) {
            if (!pn->expressions[i] ||
                !CollectComposedBaseSlots(*pn->expressions[i], peeled_projs, p + 1u, base_child,
                                          all_base_slots, nullptr)) {
                return false;
            }
        }
    }

    // 2. Verify all group key expressions.
    for (size_t k = 0u; k < nk; ++k) {
        std::string bad_coll;
        if (!agg_node.groups[k] ||
            plan::HasNonBinaryVarcharCollationInType(agg_node.output_types[k], bad_coll) ||
            !CollectComposedBaseSlots(*agg_node.groups[k], peeled_projs, 0u, base_child,
                                      all_base_slots, &agg_base_slots)) {
            return false;
        }
    }

    // 3. Validate strict weight-homomorphic aggregate whitelist and slot limits.
    bool all_decomp = true;
    bool has_ext = false;
    size_t synth_total = 0u;
    std::vector<WeightedAggItemPlan> items;
    items.reserve(na);

    for (size_t a = 0u; a < na; ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.order_bys && !ba.order_bys->orders.empty()) {
            return false;
        }
        if (ba.IsVolatile() || ba.HasSubquery() || ba.HasParameter() ||
            ast_analysis::ExprContainsErrorFunc(ba)) {
            return false;
        }
        std::string bad_coll;
        if (plan::HasNonBinaryVarcharCollationInType(ba.return_type, bad_coll) ||
            plan::HasNonBinaryVarcharCollationInType(agg_node.output_types[nk + a], bad_coll) ||
            HasNonBinaryCollationInExprLocal(ba, bad_coll)) {
            return false;
        }

        if (ba.filter) {
            if (!CollectComposedBaseSlots(*ba.filter, peeled_projs, 0u, base_child, all_base_slots,
                                          &agg_base_slots)) {
                return false;
            }
        }

        for (size_t c = 0u; c < ba.children.size(); ++c) {
            unique_ptr<Expression> comp_child;
            if (!ba.children[c] ||
                !CollectComposedBaseSlots(*ba.children[c], peeled_projs, 0u, base_child,
                                          all_base_slots, &agg_base_slots, &comp_child)) {
                return false;
            }
            // Fail-closed throw guard: when FILTER is present, decline if evaluating the
            // aggregate argument over filtered-out dictionary entries may throw at runtime.
            if (ba.filter && (condition_policy::NeedsActiveRows(*ba.children[c]) ||
                              (comp_child && condition_policy::NeedsActiveRows(*comp_child)))) {
                return false;
            }
        }

        const std::string cname = CanonicalFuncName(ba);
        WeightedAggItemPlan item;
        item.orig_agg_idx = a;
        item.orig_return_type = agg_node.output_types[nk + a];
        item.has_filter = (ba.filter != nullptr);

        if (cname == "count_star" || (cname == "count" && ba.children.empty())) {
            if (ba.IsDistinct()) {
                return false;
            }
            item.kind = WeightedAggKind::COUNT_STAR;
            item.synth_agg_idx0 = synth_total;
            item.synth_agg_idx1 = synth_total;
            synth_total += 1u;
        } else if (cname == "count") {
            if (ba.children.size() != 1u || !ba.children[0]) {
                return false;
            }
            item.orig_arg_type = ba.children[0]->return_type;
            if (ba.IsDistinct()) {
                if (!IsScalarGatherableType(item.orig_arg_type)) {
                    return false;
                }
                item.kind = WeightedAggKind::COUNT_DISTINCT_SINGLE_SHOT;
                all_decomp = false;
                if (item.orig_arg_type.id() == LogicalTypeId::INTERVAL) {
                    item.is_extended_op = true;
                    has_ext = true;
                }
            } else {
                item.kind = WeightedAggKind::COUNT_EXPR;
            }
            item.synth_agg_idx0 = synth_total;
            item.synth_agg_idx1 = synth_total;
            synth_total += 1u;
        } else if (cname == "sum" || cname == "sum_no_overflow") {
            if (ba.IsDistinct() || ba.children.size() != 1u || !ba.children[0]) {
                return false;
            }
            LogicalType widened;
            if (!IsExactOverflowFreeWeightedType(ba.children[0]->return_type, widened)) {
                return false;
            }
            item.kind = WeightedAggKind::SUM_EXACT;
            item.orig_arg_type = ba.children[0]->return_type;
            item.widened_sum_type = widened;
            item.synth_agg_idx0 = synth_total;
            item.synth_agg_idx1 = synth_total;
            synth_total += 1u;
        } else if (cname == "avg") {
            if (ba.IsDistinct() || ba.children.size() != 1u || !ba.children[0] ||
                ba.return_type.id() != LogicalTypeId::DOUBLE) {
                return false;
            }
            LogicalType widened;
            if (!IsExactOverflowFreeWeightedType(ba.children[0]->return_type, widened)) {
                return false;
            }
            item.kind = WeightedAggKind::AVG_EXACT;
            item.orig_arg_type = ba.children[0]->return_type;
            item.widened_sum_type = widened;
            item.synth_agg_idx0 = synth_total;
            item.synth_agg_idx1 = synth_total + 1u;
            synth_total += 2u;
        } else if (cname == "min" || cname == "max") {
            if (ba.IsDistinct() || ba.children.size() != 1u || !ba.children[0] ||
                !IsScalarGatherableType(ba.children[0]->return_type) ||
                !IsScalarGatherableType(ba.return_type)) {
                return false;
            }
            item.kind = WeightedAggKind::WEIGHT_INVARIANT;
            item.orig_arg_type = ba.children[0]->return_type;
            if (item.orig_arg_type.id() == LogicalTypeId::INTERVAL) {
                item.is_extended_op = true;
                all_decomp = false;
                has_ext = true;
            }
            item.synth_agg_idx0 = synth_total;
            item.synth_agg_idx1 = synth_total;
            synth_total += 1u;
        } else if (cname == "any_value") {
            if (ba.IsDistinct() || ba.children.size() != 1u || !ba.children[0] ||
                !IsScalarGatherableType(ba.children[0]->return_type) ||
                !IsScalarGatherableType(ba.return_type)) {
                return false;
            }
            item.kind = WeightedAggKind::WEIGHT_INVARIANT;
            item.orig_arg_type = ba.children[0]->return_type;
            item.is_extended_op = true;
            all_decomp = false;
            has_ext = true;
            item.synth_agg_idx0 = synth_total;
            item.synth_agg_idx1 = synth_total;
            synth_total += 1u;
        } else if (cname == "bit_and" || cname == "bit_or") {
            if (ba.IsDistinct() || ba.children.size() != 1u || !ba.children[0] ||
                !IsSupportedBitwiseAggIntegralType(ba.children[0]->return_type) ||
                !IsSupportedBitwiseAggIntegralType(ba.return_type)) {
                return false;
            }
            item.kind = WeightedAggKind::WEIGHT_INVARIANT;
            item.orig_arg_type = ba.children[0]->return_type;
            item.is_extended_op = true;
            all_decomp = false;
            has_ext = true;
            item.synth_agg_idx0 = synth_total;
            item.synth_agg_idx1 = synth_total;
            synth_total += 1u;
        } else {
            return false;
        }

        if (synth_total > TENZZA_AGG_MAX_AGGS) {
            return false;
        }
        items.push_back(std::move(item));
    }

    if (all_base_slots.size() != 1u || agg_base_slots.size() != 1u) {
        return false;
    }
    const size_t base_slot = *all_base_slots.begin();
    if (base_slot >= base_child.output_types.size() ||
        base_child.output_types[base_slot].id() != LogicalTypeId::VARCHAR ||
        !ast_analysis::HasBinaryVarcharCollation(base_child.output_types[base_slot])) {
        return false;
    }

    out.single_base_slot = base_slot;
    out.all_decomposable = all_decomp;
    out.total_synth_aggs = synth_total;
    out.has_extended_aggs = has_ext;
    out.items = std::move(items);
    out.aot_gate_class = AotGateClass::ShapeOrEncodingOnly;
    return true;
}

void BuildSyntheticWeightedAggNode(const ExecNode &orig_agg_node,
                                   WeightedDomainAggPlan &wplan,
                                   const vector<LogicalType> &agg_in_types,
                                   const vector<ColumnBinding> &agg_in_bindings,
                                   ExecNode &synth_out) {
    synth_out = ExecNode();
    synth_out.kind = ExecNodeKind::AGGREGATE;
    synth_out.original_type = orig_agg_node.original_type;
    synth_out.group_index = orig_agg_node.group_index;
    synth_out.aggregate_index = orig_agg_node.aggregate_index;
    synth_out.has_extended_aggs = wplan.has_extended_aggs;
    synth_out.has_agg_filters = false;
    synth_out.has_grouping_sets = false;
    synth_out.is_two_stage_gpu_agg = false;

    synth_out.phys_plan.execution_tier = orig_agg_node.phys_plan.execution_tier;
    synth_out.phys_plan.agg_dispatch = wplan.has_extended_aggs
                                           ? AggDispatchKind::ExtendedOrGroupingSets
                                           : AggDispatchKind::StandardAgg;
    synth_out.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
    synth_out.phys_plan.aqe_fallback = orig_agg_node.phys_plan.aqe_fallback;
    synth_out.phys_plan.initial_morsel_rows = orig_agg_node.phys_plan.initial_morsel_rows;

    const size_t nk = orig_agg_node.groups.size();
    synth_out.groups.reserve(nk);
    synth_out.output_types.reserve(nk + wplan.total_synth_aggs);
    synth_out.output_bindings.reserve(nk + wplan.total_synth_aggs);
    synth_out.expressions.reserve(wplan.total_synth_aggs);

    for (size_t k = 0u; k < nk; ++k) {
        synth_out.groups.push_back(orig_agg_node.groups[k]->Copy());
        synth_out.output_types.push_back(orig_agg_node.output_types[k]);
        synth_out.output_bindings.push_back(orig_agg_node.output_bindings[k]);
    }

    shared_ptr<ExecNode> synth_child = make_shared_ptr<ExecNode>();
    synth_child->kind = ExecNodeKind::PROJECTION;
    synth_child->output_types = agg_in_types;
    synth_child->output_bindings = agg_in_bindings;

    const idx_t synth_in_tbl = PickNextSyntheticTableIndex(agg_in_bindings, 900000u, 1u);
    const idx_t synth_agg_tbl =
        PickNextSyntheticTableIndex(orig_agg_node.output_bindings, synth_in_tbl + 1u, 1u);

    auto append_in_col = [&](const LogicalType &lt) -> size_t {
        const size_t col_idx = synth_child->output_types.size();
        const idx_t rel_idx = static_cast<idx_t>(col_idx - agg_in_types.size());
        synth_child->output_types.push_back(lt);
        synth_child->output_bindings.push_back(ColumnBinding(synth_in_tbl, rel_idx));
        return col_idx;
    };

    auto push_synth_agg = [&](unique_ptr<Expression> expr, const LogicalType &out_lt) {
        const idx_t out_rel = static_cast<idx_t>(synth_out.expressions.size());
        synth_out.expressions.push_back(std::move(expr));
        synth_out.output_types.push_back(out_lt);
        synth_out.output_bindings.push_back(ColumnBinding(synth_agg_tbl, out_rel));
    };

    for (size_t i = 0u; i < wplan.items.size(); ++i) {
        WeightedAggItemPlan &item = wplan.items[i];
        const auto &orig_ba =
            orig_agg_node.expressions[item.orig_agg_idx]->Cast<BoundAggregateExpression>();
        switch (item.kind) {
        case WeightedAggKind::COUNT_STAR:
        case WeightedAggKind::COUNT_EXPR: {
            item.synth_input_col0 = append_in_col(LogicalType::BIGINT);
            item.synth_input_col1 = item.synth_input_col0;
            push_synth_agg(
                CloneSyntheticWeightedAggExpr(orig_ba, "sum", LogicalType::HUGEINT,
                                              item.synth_input_col0, LogicalType::BIGINT, true),
                LogicalType::HUGEINT);
            break;
        }
        case WeightedAggKind::SUM_EXACT: {
            item.synth_input_col0 = append_in_col(item.widened_sum_type);
            item.synth_input_col1 = item.synth_input_col0;
            push_synth_agg(
                CloneSyntheticWeightedAggExpr(orig_ba, "sum", item.widened_sum_type,
                                              item.synth_input_col0, item.widened_sum_type, true),
                item.widened_sum_type);
            break;
        }
        case WeightedAggKind::AVG_EXACT: {
            item.synth_input_col0 = append_in_col(item.widened_sum_type);
            item.synth_input_col1 = append_in_col(LogicalType::BIGINT);
            push_synth_agg(
                CloneSyntheticWeightedAggExpr(orig_ba, "sum", item.widened_sum_type,
                                              item.synth_input_col0, item.widened_sum_type, true),
                item.widened_sum_type);
            push_synth_agg(
                CloneSyntheticWeightedAggExpr(orig_ba, "sum", LogicalType::HUGEINT,
                                              item.synth_input_col1, LogicalType::BIGINT, true),
                LogicalType::HUGEINT);
            break;
        }
        case WeightedAggKind::WEIGHT_INVARIANT:
        case WeightedAggKind::COUNT_DISTINCT_SINGLE_SHOT: {
            item.synth_input_col0 = append_in_col(item.orig_arg_type);
            item.synth_input_col1 = item.synth_input_col0;
            push_synth_agg(
                CloneSyntheticWeightedAggExpr(orig_ba, nullptr, item.orig_return_type,
                                              item.synth_input_col0, item.orig_arg_type, false),
                item.orig_return_type);
            break;
        }
        }
    }

    synth_out.children.push_back(std::move(synth_child));

    if (wplan.has_extended_aggs) {
        synth_out.extended_agg_specs.reserve(synth_out.expressions.size());
        for (size_t s = 0u; s < synth_out.expressions.size(); ++s) {
            synth_out.extended_agg_specs.push_back(
                BuildExecExtSpecFromAgg(synth_out.expressions[s]->Cast<BoundAggregateExpression>()));
        }
    }
}

} // namespace tenzza
} // namespace duckdb
