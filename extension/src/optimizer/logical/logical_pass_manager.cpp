// SPDX-License-Identifier: Apache-2.0
// Rule-Based Logical Optimizer PassManager & Release-Active Plan Invariant Verifier.
// Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "common/error_and_cancel.hpp"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

uint64_t PackBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

void AppendUniqueRuleName(std::vector<std::string> &dst, const std::string &name) {
    if (name.empty()) {
        return;
    }
    for (size_t i = 0u; i < dst.size(); ++i) {
        if (dst[i] == name) {
            return;
        }
    }
    dst.push_back(name);
}

bool IsRuleInDisabledList(const std::vector<std::string> &disabled_rules, const char *rule_name) {
    if (disabled_rules.empty() || rule_name == nullptr || rule_name[0] == '\0') {
        return false;
    }
    const std::string target(rule_name);
    if (std::binary_search(disabled_rules.begin(), disabled_rules.end(), target)) {
        return true;
    }
    for (size_t i = 0u; i < disabled_rules.size(); ++i) {
        if (StringUtil::CIEquals(disabled_rules[i], target)) {
            return true;
        }
    }
    return false;
}

void MergeDisabledRulesCsv(PlanningTelemetry &telemetry,
                           const std::vector<std::string> &active_disabled) {
    std::vector<std::string> combined = active_disabled;
    if (!telemetry.disabled_rules.empty()) {
        std::vector<std::string> existing;
        ParseAndValidateDisabledRules(telemetry.disabled_rules, existing);
        combined.insert(combined.end(), existing.begin(), existing.end());
    }
    telemetry.disabled_rules = FormatCanonicalDisabledRules(combined);
}

void VerifyExpressionTreeValid(const Expression &expr,
                               const std::string &rname,
                               const std::string &op_label,
                               bool &has_correlated_out) {
    if (expr.return_type.id() == LogicalTypeId::INVALID) {
        ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                    "expression in " + op_label +
                                        " has LogicalTypeId::INVALID return_type");
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_SUBQUERY) {
        has_correlated_out = true;
    } else if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        if (expr.Cast<BoundColumnRefExpression>().depth > 0) {
            has_correlated_out = true;
        }
    }
    ExpressionIterator::EnumerateChildren(
        const_cast<Expression &>(expr), [&](unique_ptr<Expression> &child) {
            if (!child) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "null child expression pointer inside " + op_label);
            }
            VerifyExpressionTreeValid(*child, rname, op_label, has_correlated_out);
        });
}

void VerifyNullsAndProjectionMaps(LogicalOperator &op,
                                  const std::string &rname,
                                  bool &has_correlated_out,
                                  int depth) {
    if (depth > 256) {
        ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                    "logical operator nesting depth exceeded 256");
    }
    const std::string op_label = LogicalOperatorToString(op.type);
    if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
        has_correlated_out = true;
    }

    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (!op.children[c]) {
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                        "null child pointer in " + op_label);
        }
        VerifyNullsAndProjectionMaps(*op.children[c], rname, has_correlated_out, depth + 1);
    }

    for (size_t i = 0u; i < op.expressions.size(); ++i) {
        if (!op.expressions[i]) {
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                        "null expression slot in " + op_label);
        }
        VerifyExpressionTreeValid(*op.expressions[i], rname, op_label, has_correlated_out);
    }

    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t g = 0u; g < agg.groups.size(); ++g) {
            if (!agg.groups[g]) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "null group expression in LOGICAL_AGGREGATE_AND_GROUP_BY");
            }
            VerifyExpressionTreeValid(*agg.groups[g], rname, op_label, has_correlated_out);
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        for (size_t i = 0u; i < ord.orders.size(); ++i) {
            if (!ord.orders[i].expression) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "null order expression in LOGICAL_ORDER_BY");
            }
            VerifyExpressionTreeValid(*ord.orders[i].expression, rname, op_label,
                                      has_correlated_out);
        }
        if (!ord.projection_map.empty()) {
            if (ord.children.size() != 1u || !ord.children[0]) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "LOGICAL_ORDER_BY with projection_map lacks child");
            }
            const idx_t child_cols =
                static_cast<idx_t>(ord.children[0]->GetColumnBindings().size());
            for (size_t p = 0u; p < ord.projection_map.size(); ++p) {
                if (ord.projection_map[p] >= child_cols) {
                    std::ostringstream oss;
                    oss << "LOGICAL_ORDER_BY projection_map[" << p << "]="
                        << ord.projection_map[p] << " out of bounds (child cols=" << child_cols
                        << ")";
                    ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, oss.str());
                }
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_TOP_N) {
        const LogicalTopN &tn = op.Cast<LogicalTopN>();
        for (size_t i = 0u; i < tn.orders.size(); ++i) {
            if (!tn.orders[i].expression) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "null order expression in LOGICAL_TOP_N");
            }
            VerifyExpressionTreeValid(*tn.orders[i].expression, rname, op_label,
                                      has_correlated_out);
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_DISTINCT) {
        const LogicalDistinct &dist = op.Cast<LogicalDistinct>();
        for (size_t i = 0u; i < dist.distinct_targets.size(); ++i) {
            if (!dist.distinct_targets[i]) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "null distinct_target in LOGICAL_DISTINCT");
            }
            VerifyExpressionTreeValid(*dist.distinct_targets[i], rname, op_label,
                                      has_correlated_out);
        }
        if (dist.order_by) {
            for (size_t i = 0u; i < dist.order_by->orders.size(); ++i) {
                if (!dist.order_by->orders[i].expression) {
                    ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                                "null order_by expression in LOGICAL_DISTINCT");
                }
                VerifyExpressionTreeValid(*dist.order_by->orders[i].expression, rname, op_label,
                                          has_correlated_out);
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
        const LogicalFilter &flt = op.Cast<LogicalFilter>();
        if (!flt.projection_map.empty()) {
            if (flt.children.size() != 1u || !flt.children[0]) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "LOGICAL_FILTER with projection_map lacks child");
            }
            const idx_t child_cols =
                static_cast<idx_t>(flt.children[0]->GetColumnBindings().size());
            for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                if (flt.projection_map[p] >= child_cols) {
                    std::ostringstream oss;
                    oss << "LOGICAL_FILTER projection_map[" << p << "]="
                        << flt.projection_map[p] << " out of bounds (child cols=" << child_cols
                        << ")";
                    ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, oss.str());
                }
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
               op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
               op.type == LogicalOperatorType::LOGICAL_ASOF_JOIN) {
        const LogicalComparisonJoin &join = op.Cast<LogicalComparisonJoin>();
        for (size_t k = 0u; k < join.conditions.size(); ++k) {
            if (!join.conditions[k].left || !join.conditions[k].right) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "null join condition side in " + op_label);
            }
            VerifyExpressionTreeValid(*join.conditions[k].left, rname, op_label,
                                      has_correlated_out);
            VerifyExpressionTreeValid(*join.conditions[k].right, rname, op_label,
                                      has_correlated_out);
        }
        if (join.predicate) {
            VerifyExpressionTreeValid(*join.predicate, rname, op_label, has_correlated_out);
        }
        for (size_t d = 0u; d < join.duplicate_eliminated_columns.size(); ++d) {
            if (!join.duplicate_eliminated_columns[d]) {
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                            "null duplicate_eliminated_column in " + op_label);
            }
            VerifyExpressionTreeValid(*join.duplicate_eliminated_columns[d], rname, op_label,
                                      has_correlated_out);
        }
        if (join.children.size() != 2u || !join.children[0] || !join.children[1]) {
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                        op_label + " does not have 2 non-null children");
        }
        const idx_t l_cols = static_cast<idx_t>(join.children[0]->GetColumnBindings().size());
        const idx_t r_cols = static_cast<idx_t>(join.children[1]->GetColumnBindings().size());
        for (size_t p = 0u; p < join.left_projection_map.size(); ++p) {
            if (join.left_projection_map[p] >= l_cols) {
                std::ostringstream oss;
                oss << op_label << " left_projection_map[" << p << "]="
                    << join.left_projection_map[p] << " out of bounds (left cols=" << l_cols << ")";
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, oss.str());
            }
        }
        for (size_t p = 0u; p < join.right_projection_map.size(); ++p) {
            if (join.right_projection_map[p] >= r_cols) {
                std::ostringstream oss;
                oss << op_label << " right_projection_map[" << p << "]="
                    << join.right_projection_map[p] << " out of bounds (right cols=" << r_cols
                    << ")";
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, oss.str());
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_ANY_JOIN) {
        const LogicalAnyJoin &aj = op.Cast<LogicalAnyJoin>();
        if (!aj.condition) {
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                        "null condition in LOGICAL_ANY_JOIN");
        }
        VerifyExpressionTreeValid(*aj.condition, rname, op_label, has_correlated_out);
        if (aj.children.size() == 2u && aj.children[0] && aj.children[1]) {
            const idx_t l_cols = static_cast<idx_t>(aj.children[0]->GetColumnBindings().size());
            const idx_t r_cols = static_cast<idx_t>(aj.children[1]->GetColumnBindings().size());
            for (size_t p = 0u; p < aj.left_projection_map.size(); ++p) {
                if (aj.left_projection_map[p] >= l_cols) {
                    ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                                "LOGICAL_ANY_JOIN left_projection_map OOB");
                }
            }
            for (size_t p = 0u; p < aj.right_projection_map.size(); ++p) {
                if (aj.right_projection_map[p] >= r_cols) {
                    ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                                "LOGICAL_ANY_JOIN right_projection_map OOB");
                }
            }
        }
    }
}

void VerifyTypesAndUniqueTableIndices(LogicalOperator &op,
                                      const std::string &rname,
                                      std::unordered_set<idx_t> &seen_table_indices) {
    for (size_t c = 0u; c < op.children.size(); ++c) {
        VerifyTypesAndUniqueTableIndices(*op.children[c], rname, seen_table_indices);
    }

    const std::string op_label = LogicalOperatorToString(op.type);
    const vector<ColumnBinding> bindings = op.GetColumnBindings();
    if (!bindings.empty() && op.types.size() != bindings.size()) {
        std::ostringstream oss;
        oss << op_label << " types.size()=" << op.types.size()
            << " != GetColumnBindings().size()=" << bindings.size();
        ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, oss.str());
    }
    for (size_t i = 0u; i < op.types.size(); ++i) {
        if (op.types[i].id() == LogicalTypeId::INVALID) {
            std::ostringstream oss;
            oss << op_label << " has LogicalTypeId::INVALID at output column " << i;
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, oss.str());
        }
    }

    const vector<idx_t> table_indices = op.GetTableIndex();
    for (size_t i = 0u; i < table_indices.size(); ++i) {
        const idx_t tidx = table_indices[i];
        if (tidx == DConstants::INVALID_INDEX) {
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                        op_label + " has INVALID_INDEX table_index");
        }
        if (!seen_table_indices.insert(tidx).second) {
            std::ostringstream oss;
            oss << "duplicate table_index " << tidx << " at " << op_label;
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, oss.str());
        }
    }
}

void CollectBindingsWithTypes(LogicalOperator &producer,
                              std::unordered_map<uint64_t, LogicalType> &out_map) {
    const vector<ColumnBinding> bindings = producer.GetColumnBindings();
    if (bindings.size() != producer.types.size()) {
        return;
    }
    for (size_t i = 0u; i < bindings.size(); ++i) {
        out_map[PackBindingKey(bindings[i])] = producer.types[i];
    }
}

void VerifyExprBindingTypes(const Expression &expr,
                            const std::unordered_map<uint64_t, LogicalType> &visible_types,
                            const std::string &rname,
                            const std::string &op_label) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            std::unordered_map<uint64_t, LogicalType>::const_iterator it =
                visible_types.find(PackBindingKey(cr.binding));
            if (it != visible_types.end() && cr.return_type != it->second) {
                std::ostringstream oss;
                oss << "BoundColumnRefExpression type mismatch in " << op_label << " for binding ["
                    << cr.binding.table_index << "." << cr.binding.column_index
                    << "]: ref=" << cr.return_type.ToString()
                    << " producer=" << it->second.ToString();
                ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, oss.str());
            }
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(
        const_cast<Expression &>(expr), [&](unique_ptr<Expression> &child) {
            if (child) {
                VerifyExprBindingTypes(*child, visible_types, rname, op_label);
            }
        });
}

void VerifyOperatorBindingTypes(LogicalOperator &op, const std::string &rname) {
    for (size_t c = 0u; c < op.children.size(); ++c) {
        VerifyOperatorBindingTypes(*op.children[c], rname);
    }

    const std::string op_label = LogicalOperatorToString(op.type);
    if (op.type == LogicalOperatorType::LOGICAL_INSERT ||
        op.type == LogicalOperatorType::LOGICAL_CREATE_INDEX ||
        op.type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE ||
        op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
        return;
    }

    if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
        op.type == LogicalOperatorType::LOGICAL_ASOF_JOIN) {
        LogicalComparisonJoin &join = op.Cast<LogicalComparisonJoin>();
        std::unordered_map<uint64_t, LogicalType> left_map;
        std::unordered_map<uint64_t, LogicalType> right_map;
        std::unordered_map<uint64_t, LogicalType> both_map;
        CollectBindingsWithTypes(*join.children[0], left_map);
        CollectBindingsWithTypes(*join.children[1], right_map);
        both_map = left_map;
        both_map.insert(right_map.begin(), right_map.end());

        for (size_t k = 0u; k < join.conditions.size(); ++k) {
            VerifyExprBindingTypes(*join.conditions[k].left, left_map, rname, op_label);
            VerifyExprBindingTypes(*join.conditions[k].right, right_map, rname, op_label);
        }
        if (join.predicate) {
            VerifyExprBindingTypes(*join.predicate, both_map, rname, op_label);
        }
        const std::unordered_map<uint64_t, LogicalType> &delim_map =
            join.delim_flipped ? right_map : left_map;
        for (size_t d = 0u; d < join.duplicate_eliminated_columns.size(); ++d) {
            VerifyExprBindingTypes(*join.duplicate_eliminated_columns[d], delim_map, rname,
                                   op_label);
        }
        return;
    }

    std::unordered_map<uint64_t, LogicalType> visible_map;
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        CollectBindingsWithTypes(op, visible_map);
    } else {
        for (size_t c = 0u; c < op.children.size(); ++c) {
            CollectBindingsWithTypes(*op.children[c], visible_map);
        }
    }
    if (visible_map.empty()) {
        return;
    }

    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (expr_ptr != nullptr && *expr_ptr) {
            VerifyExprBindingTypes(**expr_ptr, visible_map, rname, op_label);
        }
    });
}

} // namespace

void VerifyLogicalPlanInvariants(LogicalOperator &root, const char *rule_name) {
    const std::string rname =
        (rule_name != nullptr && rule_name[0] != '\0') ? std::string(rule_name) : std::string("unknown");

    LogicalOperator *target = &root;
    while (target->type == LogicalOperatorType::LOGICAL_PREPARE ||
           target->type == LogicalOperatorType::LOGICAL_EXPLAIN ||
           target->type == LogicalOperatorType::LOGICAL_EXECUTE) {
        if (target->children.empty()) {
            if (target->type == LogicalOperatorType::LOGICAL_EXECUTE) {
                return;
            }
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                        LogicalOperatorToString(target->type) +
                                            " has empty children");
        }
        if (target->children.size() != 1u || !target->children[0]) {
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname,
                                        LogicalOperatorToString(target->type) +
                                            " has null or non-singular child");
        }
        target = target->children[0].get();
    }

    if (target->type == LogicalOperatorType::LOGICAL_SET ||
        target->type == LogicalOperatorType::LOGICAL_RESET ||
        target->type == LogicalOperatorType::LOGICAL_PRAGMA ||
        target->type == LogicalOperatorType::LOGICAL_TRANSACTION) {
        return;
    }

    // 1. Recursive null guards, INVALID expression return_types, and projection_map bounds
    //    (checked BEFORE ResolveOperatorTypes so OOB projection_maps never crash MapTypes).
    bool has_correlated_or_dependent = false;
    VerifyNullsAndProjectionMaps(*target, rname, has_correlated_or_dependent, 0);

    // 2. Resolve types bottom-up and verify types.size() == GetColumnBindings().size(),
    //    no LogicalTypeId::INVALID, and global table_index uniqueness.
    try {
        target->ResolveOperatorTypes();
    } catch (const Exception &ex) {
        ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, ex.what());
    }
    std::unordered_set<idx_t> seen_table_indices;
    VerifyTypesAndUniqueTableIndices(*target, rname, seen_table_indices);

    // 3. Exact DuckDB ColumnBinding resolution when free of correlated/dependent refs.
    if (!has_correlated_or_dependent) {
        try {
            ColumnBindingResolver resolver(/*verify_only=*/true);
            resolver.VisitOperator(*target);
        } catch (const Exception &ex) {
            ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rname, ex.what());
        }
    }

    // 4. Verify every depth==0 BoundColumnRefExpression matches its producer LogicalType.
    VerifyOperatorBindingTypes(*target, rname);
}

void LogicalPassManager::AddOnceBatch(const std::string &batch_name,
                                      std::vector<unique_ptr<LogicalRule>> rules) {
    LogicalRuleBatch batch;
    batch.batch_name = batch_name;
    batch.mode = LogicalBatchMode::ONCE;
    batch.max_iters = 1u;
    batch.rules = std::move(rules);
    batches_.push_back(std::move(batch));
}

void LogicalPassManager::AddFixedPointBatch(const std::string &batch_name,
                                            std::vector<unique_ptr<LogicalRule>> rules,
                                            uint32_t max_iters) {
    LogicalRuleBatch batch;
    batch.batch_name = batch_name;
    batch.mode = LogicalBatchMode::FIXED_POINT;
    batch.max_iters = (max_iters > 0u) ? max_iters : 1u;
    batch.rules = std::move(rules);
    if (batch.batch_name == "LogicalRewrites") {
        auto has_rule = [&](const char *target) -> bool {
            for (size_t i = 0u; i < batch.rules.size(); ++i) {
                if (batch.rules[i] && batch.rules[i]->Name() != nullptr &&
                    std::string(batch.rules[i]->Name()) == target) {
                    return true;
                }
            }
            return false;
        };
        if (!has_rule("LeftJoinIsNullToAnti")) {
            batch.rules.push_back(MakeLeftJoinIsNullToAntiRule());
        }
        if (!has_rule("PushJoinBelowOuterJoin")) {
            batch.rules.push_back(MakePushJoinBelowOuterJoinRule());
        }
        if (!has_rule("FunctionalDependencyStrip")) {
            batch.rules.push_back(MakeFunctionalDependencyStripRule());
        }
    }
    batches_.push_back(std::move(batch));
}

bool LogicalPassManager::Run(ClientContext &context,
                             unique_ptr<LogicalOperator> &plan,
                             PlanningTelemetry *telemetry_out) const {
    if (!plan) {
        return false;
    }
    const std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();

    const std::vector<std::string> disabled_rules = GetCanonicalDisabledRules(context);
    const bool verify_invariants = IsVerifyPlanInvariantsEnabled(context);

    if (telemetry_out != nullptr) {
        MergeDisabledRulesCsv(*telemetry_out, disabled_rules);
    }

    bool any_changed = false;
    for (size_t bi = 0u; bi < batches_.size(); ++bi) {
        const LogicalRuleBatch &batch = batches_[bi];
        const uint32_t limit =
            (batch.mode == LogicalBatchMode::ONCE) ? 1u : std::max<uint32_t>(1u, batch.max_iters);

        for (uint32_t iter = 0u; iter < limit; ++iter) {
            bool batch_changed = false;
            for (size_t ri = 0u; ri < batch.rules.size(); ++ri) {
                const LogicalRule *rule = batch.rules[ri].get();
                if (rule == nullptr) {
                    continue;
                }
                const char *rname = rule->Name();
                if (rname != nullptr && IsRuleInDisabledList(disabled_rules, rname)) {
                    continue;
                }
                if (rule->Apply(context, plan)) {
                    batch_changed = true;
                    any_changed = true;
                    if (telemetry_out != nullptr && rname != nullptr) {
                        AppendUniqueRuleName(telemetry_out->fired_rules, std::string(rname));
                    }
                    if (verify_invariants && plan) {
                        VerifyLogicalPlanInvariants(*plan, rname);
                    }
                }
            }
            if (batch.mode == LogicalBatchMode::ONCE || !batch_changed) {
                break;
            }
        }
    }

    if (telemetry_out != nullptr) {
        const std::chrono::steady_clock::time_point t_end = std::chrono::steady_clock::now();
        const int64_t raw_us =
            std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
        const uint64_t elapsed_us = (raw_us > 0) ? static_cast<uint64_t>(raw_us) : 1ULL;
        telemetry_out->planning_us += elapsed_us;
    }

    return any_changed;
}

} // namespace tenzza
} // namespace duckdb
