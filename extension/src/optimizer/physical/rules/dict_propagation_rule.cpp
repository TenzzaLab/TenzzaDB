// SPDX-License-Identifier: Apache-2.0
// Post-GPU Physical Rule 3: `DictPropagation`
// Top-down binary-collated VARCHAR dictionary-as-integer demand propagation
// (`opt_dict_output_mask` + `phys_plan.dict_meta`). Suppressed under Tier1Base.
// Strict -std=c++11; ZERO executor/ includes; SC-08 CanonicalFuncName compliant.

#include "optimizer/physical/physical_pass_manager.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxDictWalkDepth = 128;

uint64_t BinaryVarcharOutputMask(const ExecNode &node) {
    uint64_t mask = 0ULL;
    const size_t n = std::min<size_t>(64u, node.output_types.size());
    for (size_t i = 0u; i < n; ++i) {
        if (node.output_types[i].id() == LogicalTypeId::VARCHAR &&
            IsBinaryVarcharType(node.output_types[i])) {
            mask |= (1ULL << i);
        }
    }
    return mask;
}

bool ResolvePureChildColSlot(const Expression &expr, const ExecNode &child, size_t &slot_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    const BoundColumnRefExpression &ref = expr.Cast<BoundColumnRefExpression>();
    if (ref.depth != 0) {
        return false;
    }
    for (size_t i = 0u; i < child.output_bindings.size(); ++i) {
        if (child.output_bindings[i] == ref.binding) {
            slot_out = i;
            return true;
        }
    }
    return false;
}

void CollectChildRefMask(const Expression &expr,
                         const ExecNode &child,
                         uint64_t &mask_out,
                         int depth) {
    if (depth > 64) {
        return;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        size_t slot = 0u;
        if (ResolvePureChildColSlot(expr, child, slot) && slot < 64u) {
            mask_out |= (1ULL << slot);
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(
        const_cast<Expression &>(expr), [&](unique_ptr<Expression> &c) {
            if (c) {
                CollectChildRefMask(*c, child, mask_out, depth + 1);
            }
        });
}

bool TryUnwrapDictUnaryStringArg(const Expression &expr,
                                 const ExecNode &child,
                                 size_t &slot_out,
                                 int depth) {
    if (depth > 8) {
        return false;
    }
    if (ResolvePureChildColSlot(expr, child, slot_out)) {
        return slot_out < child.output_types.size() &&
               IsBinaryVarcharType(child.output_types[slot_out]);
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (fn.children.empty() || !fn.children[0]) {
        return false;
    }
    const std::string cname = CanonicalFuncName(fn);
    if ((cname == "lower" || cname == "upper" || cname == "trim" || cname == "ltrim" ||
         cname == "rtrim" || cname == "strlen" || cname == "length" ||
         cname == "octet_length") &&
        fn.children.size() == 1u) {
        return TryUnwrapDictUnaryStringArg(*fn.children[0], child, slot_out, depth + 1);
    }
    if ((cname == "substring" || cname == "left") &&
        (fn.children.size() == 2u || fn.children.size() == 3u)) {
        for (size_t i = 1u; i < fn.children.size(); ++i) {
            if (!fn.children[i] ||
                fn.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                return false;
            }
        }
        return TryUnwrapDictUnaryStringArg(*fn.children[0], child, slot_out, depth + 1);
    }
    return false;
}

void ClassifyFilterPredDictDemand(const Expression &expr,
                                  const ExecNode &child,
                                  uint64_t &dict_ok_out,
                                  uint64_t &non_dict_out,
                                  int depth) {
    if (depth > 64) {
        CollectChildRefMask(expr, child, non_dict_out, 0);
        return;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                ClassifyFilterPredDictDemand(*conj.children[i], child, dict_ok_out, non_dict_out,
                                             depth + 1);
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1u && op.children[0]) {
            ClassifyFilterPredDictDemand(*op.children[0], child, dict_ok_out, non_dict_out,
                                         depth + 1);
            return;
        }
        if ((et == ExpressionType::OPERATOR_IS_NULL ||
             et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1u && op.children[0]) {
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*op.children[0], child, slot)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
        }
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
            op.children.size() >= 2u && op.children[0]) {
            size_t slot = 0u;
            bool rhs_all_const = true;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    rhs_all_const = false;
                    break;
                }
            }
            if (rhs_all_const && TryUnwrapDictUnaryStringArg(*op.children[0], child, slot, 0)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
        }
        CollectChildRefMask(expr, child, non_dict_out, 0);
        return;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (cmp.left && cmp.right) {
            size_t slot = 0u;
            if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                TryUnwrapDictUnaryStringArg(*cmp.left, child, slot, 0)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
            if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                TryUnwrapDictUnaryStringArg(*cmp.right, child, slot, 0)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
        }
        CollectChildRefMask(expr, child, non_dict_out, 0);
        return;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string cname = CanonicalFuncName(fn);
        if ((cname == "~~" || cname == "!~~" || cname == "~~*" || cname == "!~~*" ||
             cname == "like" || cname == "ilike" || cname == "prefix" || cname == "suffix" ||
             cname == "contains") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            size_t slot = 0u;
            if (TryUnwrapDictUnaryStringArg(*fn.children[0], child, slot, 0)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
        }
    }
    CollectChildRefMask(expr, child, non_dict_out, 0);
}

void ClassifyProjExprDictDemand(const Expression &expr, const ExecNode &child, bool want_d,
                                uint64_t &dict_ok, uint64_t &non_dict, int depth) {
    if (depth > 16) { CollectChildRefMask(expr, child, non_dict, 0); return; }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) return;
    size_t slot = 0u;
    if (ResolvePureChildColSlot(expr, child, slot) && slot < child.output_types.size() && child.output_types[slot] == expr.return_type) {
        if (slot < 64u) (want_d ? dict_ok : non_dict) |= (1ULL << slot);
        return;
    }
    if ((want_d || expr.return_type.id() == LogicalTypeId::BIGINT) && TryUnwrapDictUnaryStringArg(expr, child, slot, 0)) {
        if (slot < 64u) dict_ok |= (1ULL << slot);
        return;
    }
    if (!want_d && expr.return_type.id() == LogicalTypeId::BOOLEAN) { ClassifyFilterPredDictDemand(expr, child, dict_ok, non_dict, 0); return; }
    if (want_d && cls == ExpressionClass::BOUND_OPERATOR && expr.GetExpressionType() == ExpressionType::OPERATOR_COALESCE) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        for (size_t i = 0u; i < op.children.size(); ++i) if (op.children[i]) ClassifyProjExprDictDemand(*op.children[i], child, true, dict_ok, non_dict, depth + 1);
        return;
    }
    if (want_d && cls == ExpressionClass::BOUND_CASE) {
        const auto &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (ce.case_checks[i].when_expr) ClassifyFilterPredDictDemand(*ce.case_checks[i].when_expr, child, dict_ok, non_dict, 0);
            if (ce.case_checks[i].then_expr) ClassifyProjExprDictDemand(*ce.case_checks[i].then_expr, child, true, dict_ok, non_dict, depth + 1);
        }
        if (ce.else_expr) ClassifyProjExprDictDemand(*ce.else_expr, child, true, dict_ok, non_dict, depth + 1);
        return;
    }
    CollectChildRefMask(expr, child, non_dict, 0);
}

void ClearDictMasksRecursive(ExecNode &node, int depth) {
    if (depth > kMaxDictWalkDepth) {
        return;
    }
    node.opt_dict_output_mask = 0ULL;
    node.phys_plan.dict_meta = DictPropagationMeta();
    if (node.phys_plan.string_strategy == StringStrategy::DictCodePropagated) {
        node.phys_plan.string_strategy = StringStrategy::FlatMaterialized;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            ClearDictMasksRecursive(*node.children[c], depth + 1);
        }
    }
}

uint32_t PropagateDictDemandRecursive(ExecNode &node, uint64_t demand_mask, int depth) {
    if (depth > kMaxDictWalkDepth) {
        return 0u;
    }
    uint32_t annotated = 0u;
    node.opt_dict_output_mask = demand_mask & BinaryVarcharOutputMask(node);
    node.phys_plan.dict_meta = DictPropagationMeta();
    node.phys_plan.dict_meta.dict_output_mask = node.opt_dict_output_mask;
    if (node.opt_dict_output_mask != 0ULL) {
        node.phys_plan.string_strategy = StringStrategy::DictCodePropagated;
        ++annotated;
    } else if (node.phys_plan.string_strategy == StringStrategy::DictCodePropagated) {
        node.phys_plan.string_strategy = StringStrategy::FlatMaterialized;
    }

    switch (node.kind) {
    case ExecNodeKind::FILTER: {
        if (node.children.size() != 1u || !node.children[0]) {
            return annotated;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = 0ULL;
        uint64_t non_dict = 0ULL;
        if (node.projection_map.empty()) {
            const size_t n = std::min<size_t>(64u, child.output_types.size());
            for (size_t i = 0u; i < n; ++i) {
                dict_ok |= (1ULL << i);
            }
        } else {
            for (size_t i = 0u; i < node.projection_map.size(); ++i) {
                if (node.projection_map[i] < 64u) {
                    dict_ok |= (1ULL << node.projection_map[i]);
                }
            }
        }
        for (size_t e = 0u; e < node.expressions.size(); ++e) {
            if (node.expressions[e]) {
                ClassifyFilterPredDictDemand(*node.expressions[e], child, dict_ok, non_dict, 0);
            }
        }
        const uint64_t child_mask = (dict_ok & (~non_dict)) & BinaryVarcharOutputMask(child);
        node.phys_plan.dict_meta.dict_input_mask = child_mask;
        node.phys_plan.dict_meta.can_lift_filter_on_codes = (child_mask != 0ULL);
        annotated += PropagateDictDemandRecursive(child, child_mask, depth + 1);
        return annotated;
    }

    case ExecNodeKind::PROJECTION: {
        if (node.children.size() != 1u || !node.children[0]) {
            return annotated;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = 0ULL;
        uint64_t non_dict = 0ULL;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) continue;
            const bool want_d = (i < 64u) && ((node.opt_dict_output_mask & (1ULL << i)) != 0ULL);
            ClassifyProjExprDictDemand(*node.expressions[i], child, want_d, dict_ok, non_dict, 0);
        }
        const uint64_t child_mask = (dict_ok & (~non_dict)) & BinaryVarcharOutputMask(child);
        node.phys_plan.dict_meta.dict_input_mask = child_mask;
        annotated += PropagateDictDemandRecursive(child, child_mask, depth + 1);
        return annotated;
    }

    case ExecNodeKind::COMPARISON_JOIN: {
        if (node.children.size() != 2u || !node.children[0] || !node.children[1]) {
            return annotated;
        }
        ExecNode &lhs = *node.children[0];
        ExecNode &rhs = *node.children[1];
        uint64_t l_ok = 0ULL;
        uint64_t l_bad = 0ULL;
        uint64_t r_ok = 0ULL;
        uint64_t r_bad = 0ULL;

        for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
            size_t slot = 0u;
            if (node.join_conditions[i].left) {
                if (ResolvePureChildColSlot(*node.join_conditions[i].left, lhs, slot)) {
                    if (slot < 64u) l_ok |= (1ULL << slot);
                } else {
                    CollectChildRefMask(*node.join_conditions[i].left, lhs, l_bad, 0);
                }
            }
            if (node.join_conditions[i].right) {
                if (ResolvePureChildColSlot(*node.join_conditions[i].right, rhs, slot)) {
                    if (slot < 64u) r_ok |= (1ULL << slot);
                } else {
                    CollectChildRefMask(*node.join_conditions[i].right, rhs, r_bad, 0);
                }
            }
        }
        if (node.join_predicate) {
            CollectChildRefMask(*node.join_predicate, lhs, l_bad, 0);
            CollectChildRefMask(*node.join_predicate, rhs, r_bad, 0);
        }

        const bool outputs_left = (node.join_type != JoinType::RIGHT_SEMI &&
                                   node.join_type != JoinType::RIGHT_ANTI);
        const bool outputs_right = (node.join_type != JoinType::SEMI &&
                                    node.join_type != JoinType::ANTI &&
                                    node.join_type != JoinType::MARK);
        if (outputs_left) {
            if (node.left_projection_map.empty()) {
                const size_t n = std::min<size_t>(64u, lhs.output_types.size());
                for (size_t i = 0u; i < n; ++i) l_ok |= (1ULL << i);
            } else {
                for (size_t i = 0u; i < node.left_projection_map.size(); ++i) {
                    if (node.left_projection_map[i] < 64u) {
                        l_ok |= (1ULL << node.left_projection_map[i]);
                    }
                }
            }
        }
        if (outputs_right) {
            if (node.right_projection_map.empty()) {
                const size_t n = std::min<size_t>(64u, rhs.output_types.size());
                for (size_t i = 0u; i < n; ++i) r_ok |= (1ULL << i);
            } else {
                for (size_t i = 0u; i < node.right_projection_map.size(); ++i) {
                    if (node.right_projection_map[i] < 64u) {
                        r_ok |= (1ULL << node.right_projection_map[i]);
                    }
                }
            }
        }
        const uint64_t l_mask = (l_ok & (~l_bad)) & BinaryVarcharOutputMask(lhs);
        const uint64_t r_mask = (r_ok & (~r_bad)) & BinaryVarcharOutputMask(rhs);
        node.phys_plan.dict_meta.dict_input_mask = l_mask | r_mask;
        node.phys_plan.dict_meta.can_lift_join_on_codes = (l_mask != 0ULL || r_mask != 0ULL);
        annotated += PropagateDictDemandRecursive(lhs, l_mask, depth + 1);
        annotated += PropagateDictDemandRecursive(rhs, r_mask, depth + 1);
        return annotated;
    }

    case ExecNodeKind::AGGREGATE: {
        if (node.children.size() != 1u || !node.children[0]) {
            return annotated;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = 0ULL;
        uint64_t non_dict = 0ULL;
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            if (!node.groups[g]) continue;
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*node.groups[g], child, slot)) {
                if (slot < 64u) dict_ok |= (1ULL << slot);
            } else {
                CollectChildRefMask(*node.groups[g], child, non_dict, 0);
            }
        }
        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            if (!node.expressions[a] ||
                node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                continue;
            }
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            const std::string cname = CanonicalFuncName(ba);
            if (!ba.IsDistinct() && cname == "count" && ba.children.size() == 1u &&
                ba.children[0]) {
                size_t slot = 0u;
                if (ResolvePureChildColSlot(*ba.children[0], child, slot)) {
                    if (slot < 64u) dict_ok |= (1ULL << slot);
                } else {
                    CollectChildRefMask(*ba.children[0], child, non_dict, 0);
                }
            } else if (!(cname == "count_star" || (cname == "count" && ba.children.empty()))) {
                for (size_t c = 0u; c < ba.children.size(); ++c) {
                    if (ba.children[c]) {
                        CollectChildRefMask(*ba.children[c], child, non_dict, 0);
                    }
                }
            }
            if (ba.filter) {
                ClassifyFilterPredDictDemand(*ba.filter, child, dict_ok, non_dict, 0);
            }
            if (ba.order_bys) {
                for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
                    if (ba.order_bys->orders[o].expression) {
                        CollectChildRefMask(*ba.order_bys->orders[o].expression, child, non_dict,
                                            0);
                    }
                }
            }
        }
        const uint64_t child_mask = (dict_ok & (~non_dict)) & BinaryVarcharOutputMask(child);
        node.phys_plan.dict_meta.dict_input_mask = child_mask;
        node.phys_plan.dict_meta.can_lift_agg_on_codes = (child_mask != 0ULL);
        annotated += PropagateDictDemandRecursive(child, child_mask, depth + 1);
        return annotated;
    }

    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N: {
        if (node.children.size() != 1u || !node.children[0]) {
            return annotated;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = 0ULL;
        uint64_t non_dict = 0ULL;
        if (node.projection_map.empty()) {
            const size_t n = std::min<size_t>(64u, child.output_types.size());
            for (size_t i = 0u; i < n; ++i) dict_ok |= (1ULL << i);
        } else {
            for (size_t i = 0u; i < node.projection_map.size(); ++i) {
                if (node.projection_map[i] < 64u) {
                    dict_ok |= (1ULL << node.projection_map[i]);
                }
            }
        }
        for (size_t o = 0u; o < node.orders.size(); ++o) {
            if (!node.orders[o].expression) continue;
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*node.orders[o].expression, child, slot)) {
                if (slot < 64u) dict_ok |= (1ULL << slot);
            } else {
                CollectChildRefMask(*node.orders[o].expression, child, non_dict, 0);
            }
        }
        const uint64_t child_mask = (dict_ok & (~non_dict)) & BinaryVarcharOutputMask(child);
        node.phys_plan.dict_meta.dict_input_mask = child_mask;
        annotated += PropagateDictDemandRecursive(child, child_mask, depth + 1);
        return annotated;
    }

    case ExecNodeKind::LIMIT: {
        if (node.children.size() != 1u || !node.children[0]) {
            return annotated;
        }
        ExecNode &child = *node.children[0];
        const uint64_t child_mask = BinaryVarcharOutputMask(child);
        node.phys_plan.dict_meta.dict_input_mask = child_mask;
        annotated += PropagateDictDemandRecursive(child, child_mask, depth + 1);
        return annotated;
    }

    case ExecNodeKind::DISTINCT: {
        if (node.children.size() != 1u || !node.children[0]) {
            return annotated;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = BinaryVarcharOutputMask(child);
        uint64_t non_dict = 0ULL;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) continue;
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*node.expressions[i], child, slot)) {
                if (slot < 64u) dict_ok |= (1ULL << slot);
            } else {
                CollectChildRefMask(*node.expressions[i], child, non_dict, 0);
            }
        }
        const uint64_t child_mask = (dict_ok & (~non_dict)) & BinaryVarcharOutputMask(child);
        node.phys_plan.dict_meta.dict_input_mask = child_mask;
        annotated += PropagateDictDemandRecursive(child, child_mask, depth + 1);
        return annotated;
    }

    case ExecNodeKind::SET_OP: {
        const uint64_t cmask = (node.setop_all && node.original_type == LogicalOperatorType::LOGICAL_UNION) ? node.opt_dict_output_mask : 0ULL;
        node.phys_plan.dict_meta.dict_input_mask = cmask;
        for (size_t c = 0u; c < node.children.size(); ++c) if (node.children[c]) annotated += PropagateDictDemandRecursive(*node.children[c], cmask, depth + 1);
        return annotated;
    }
    case ExecNodeKind::WINDOW: {
        if (node.children.size() != 1u || !node.children[0]) return annotated;
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = node.opt_dict_output_mask & BinaryVarcharOutputMask(child), non_dict = 0ULL;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i] || node.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) continue;
            const auto &we = node.expressions[i]->Cast<BoundWindowExpression>();
            for (size_t p = 0u; p < we.partitions.size(); ++p) {
                size_t sl = 0u;
                if (!we.partitions[p]) continue;
                if (ResolvePureChildColSlot(*we.partitions[p], child, sl)) { if (sl < 64u) dict_ok |= (1ULL << sl); }
                else CollectChildRefMask(*we.partitions[p], child, non_dict, 0);
            }
            for (size_t o = 0u; o < we.orders.size(); ++o) if (we.orders[o].expression) CollectChildRefMask(*we.orders[o].expression, child, non_dict, 0);
            for (size_t a = 0u; a < we.children.size(); ++a) if (we.children[a]) CollectChildRefMask(*we.children[a], child, non_dict, 0);
            const Expression *extra[5] = {we.filter_expr.get(), we.start_expr.get(), we.end_expr.get(), we.offset_expr.get(), we.default_expr.get()};
            for (int k = 0; k < 5; ++k) if (extra[k]) CollectChildRefMask(*extra[k], child, non_dict, 0);
        }
        const uint64_t cm = (dict_ok & (~non_dict)) & BinaryVarcharOutputMask(child);
        node.phys_plan.dict_meta.dict_input_mask = cm;
        return annotated + PropagateDictDemandRecursive(child, cm, depth + 1);
    }

    case ExecNodeKind::MATERIALIZED_CTE: {
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (!node.children[c]) continue;
            const uint64_t cmask = (c == 1u) ? node.opt_dict_output_mask : 0ULL;
            annotated += PropagateDictDemandRecursive(*node.children[c], cmask, depth + 1);
        }
        return annotated;
    }

    default: {
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (node.children[c]) {
                annotated += PropagateDictDemandRecursive(*node.children[c], 0ULL, depth + 1);
            }
        }
        return annotated;
    }
    }
}

class DictPropagationRule : public IPhysicalRule {
public:
    const char *Name() const override {
        return "DictPropagation";
    }

    bool Apply(ExecNode &root, PhysicalOptContext &ctx) override {
        if (ctx.execution_tier == ExecutionTier::Tier1Base) {
            ClearDictMasksRecursive(root, 0);
            return false;
        }
        const uint32_t annotated = PropagateDictDemandRecursive(root, 0ULL, 0);
        return annotated > 0u;
    }
};

} // namespace

unique_ptr<IPhysicalRule> MakeDictPropagationRule() {
    return unique_ptr<IPhysicalRule>(new DictPropagationRule());
}

} // namespace tenzza
} // namespace duckdb
