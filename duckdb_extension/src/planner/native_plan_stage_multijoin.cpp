// SPDX-License-Identifier: Apache-2.0
// Stage-graph general multi-join grouped aggregate lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

bool operator==(const StageMultiJoinColumn &left,
                const StageMultiJoinColumn &right) {
    return left.leaf_index == right.leaf_index &&
           left.scan_index == right.scan_index;
}

namespace {

bool StageMultiJoinContains(const vector<StageMultiJoinColumn> &columns,
                            const StageMultiJoinColumn &column) {
    return std::find(columns.begin(), columns.end(), column) !=
           columns.end();
}

} // namespace

void StageMultiJoinAddUnique(vector<StageMultiJoinColumn> &columns,
                             const StageMultiJoinColumn &column) {
    if (!StageMultiJoinContains(columns, column)) {
        columns.push_back(column);
    }
}

bool CollectStageMultiJoinTree(
    const LogicalOperator *source, StageMultiJoinRevenueShape &shape,
    unique_ptr<StageMultiJoinRevenueShape::Node> &result, string &error) {
    const LogicalOperator *current = source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
           current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1) {
            error = "multi-join revenue unary wrapper is malformed";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type == LogicalOperatorType::LOGICAL_GET) {
        auto get = &current->Cast<LogicalGet>();
        if (get->function.name != "seq_scan" || !get->function.function ||
            !get->bind_data || get->extra_info.sample_options ||
            !get->extra_info.file_filters.empty()) {
            error = "multi-join revenue leaves must be bounded base scans";
            return false;
        }
        StageMultiJoinRevenueShape::Leaf leaf;
        leaf.source = source;
        leaf.get = get;
        shape.leaves.push_back(leaf);
        auto node = make_uniq<StageMultiJoinRevenueShape::Node>();
        node->leaf = true;
        node->leaf_index = shape.leaves.size() - 1;
        node->leaf_indices.push_back(node->leaf_index);
        result = std::move(node);
        return true;
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "multi-join revenue tree must contain only INNER joins and base scans";
        return false;
    }
    auto &join = current->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.predicate ||
        join.conditions.empty() || join.conditions.size() > 8) {
        error = "multi-join revenue requires predicate-free INNER equi-joins with one to eight keys";
        return false;
    }
    auto node = make_uniq<StageMultiJoinRevenueShape::Node>();
    node->join = &join;
    if (!CollectStageMultiJoinTree(join.children[0].get(), shape,
                                   node->left, error) ||
        !CollectStageMultiJoinTree(join.children[1].get(), shape,
                                   node->right, error)) {
        return false;
    }
    node->leaf_indices = node->left->leaf_indices;
    node->leaf_indices.insert(node->leaf_indices.end(),
                              node->right->leaf_indices.begin(),
                              node->right->leaf_indices.end());
    result = std::move(node);
    return true;
}

namespace {

bool TryParseStageMultiJoinRevenueShape(
    const LogicalOperator &root, StageMultiJoinRevenueShape &shape,
    string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "multi-join revenue outer projection must be unary";
            return false;
        }
        shape.outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        error = "multi-join revenue requires a unary ORDER BY";
        return false;
    }
    shape.order = &current->Cast<LogicalOrder>();
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "multi-join revenue grouped output wrapper must be unary";
            return false;
        }
        shape.post_aggregate_projections.push_back(
            &current->Cast<LogicalProjection>());
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "multi-join revenue requires one grouped aggregate";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
           current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1) {
            error = "multi-join revenue aggregate input wrapper must be unary";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            shape.post_join_filters.push_back(
                &current->Cast<LogicalFilter>());
        }
        current = current->children[0].get();
    }
    shape.join_source = current;
    if (!CollectStageMultiJoinTree(shape.aggregate_input, shape, shape.root,
                                   error) ||
        shape.leaves.size() < 2 || shape.leaves.size() > 8) {
        if (error.empty()) {
            error = "multi-join revenue requires two to eight scans";
        }
        return false;
    }
    return true;
}

} // namespace

bool TryResolveStageMultiJoinColumn(
    const BoundColumnRefExpression &reference,
    const StageMultiJoinRevenueShape &shape, StageMultiJoinColumn &column,
    string &error) {
    optional_idx resolved_leaf;
    idx_t resolved_scan = 0;
    for (idx_t leaf_index = 0; leaf_index < shape.leaves.size();
         ++leaf_index) {
        idx_t scan_index = 0;
        string ignored;
        if (!TryResolveGroupedScanBinding(
                *shape.leaves[leaf_index].source, reference,
                *shape.leaves[leaf_index].get, scan_index, ignored) &&
            !TryResolveGroupedScanBinding(
                *shape.leaves[leaf_index].get, reference,
                *shape.leaves[leaf_index].get, scan_index, ignored)) {
            continue;
        }
        if (resolved_leaf.IsValid()) {
            error = "multi-join revenue column resolves to multiple scans";
            return false;
        }
        resolved_leaf = leaf_index;
        resolved_scan = scan_index;
    }
    if (!resolved_leaf.IsValid()) {
        const BoundColumnRefExpression *mapped_reference = nullptr;
        std::function<bool(const LogicalOperator *)> find_projection;
        find_projection = [&](const LogicalOperator *source) {
            const LogicalOperator *current = source;
            while (current->type ==
                       LogicalOperatorType::LOGICAL_PROJECTION ||
                   current->type == LogicalOperatorType::LOGICAL_FILTER) {
                if (current->children.size() != 1) {
                    return false;
                }
                if (current->type ==
                    LogicalOperatorType::LOGICAL_PROJECTION) {
                    auto &projection = current->Cast<LogicalProjection>();
                    if (reference.binding.table_index ==
                            projection.table_index &&
                        reference.binding.column_index <
                            projection.expressions.size()) {
                        const auto *mapped =
                            StripInternalGroupedKeyWrappers(
                                projection
                                    .expressions[reference.binding.column_index]
                                    .get());
                        if (!mapped || mapped->GetExpressionClass() !=
                                           ExpressionClass::BOUND_COLUMN_REF) {
                            error = "multi-join projected join key is not a direct column";
                            return false;
                        }
                        auto &candidate =
                            mapped->Cast<BoundColumnRefExpression>();
                        if (candidate.depth != 0 || mapped_reference) {
                            error = "multi-join projected join key mapping is ambiguous";
                            return false;
                        }
                        mapped_reference = &candidate;
                    }
                }
                current = current->children[0].get();
            }
            for (auto &child : current->children) {
                if (!find_projection(child.get())) {
                    return false;
                }
            }
            return true;
        };
        if (!find_projection(shape.aggregate_input) ||
            !mapped_reference ||
            mapped_reference->binding == reference.binding) {
            if (error.empty()) {
                error = "multi-join revenue column is outside all scans";
            }
            return false;
        }
        return TryResolveStageMultiJoinColumn(
            *mapped_reference, shape, column, error);
    }
    column.leaf_index = resolved_leaf.GetIndex();
    column.scan_index = resolved_scan;
    return true;
}

const Expression *ResolveStageMultiJoinAggregateInput(
    const Expression &expression, const StageMultiJoinRevenueShape &shape,
    string &error) {
    const Expression *resolved = StripInternalGroupedKeyWrappers(&expression);
    const LogicalOperator *current = shape.aggregate_input;
    while (resolved && resolved->GetExpressionClass() ==
                           ExpressionClass::BOUND_COLUMN_REF &&
           current != shape.join_source) {
        if (current->children.size() != 1) {
            error = "multi-join revenue aggregate projection is not unary";
            return nullptr;
        }
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            current = current->children[0].get();
            continue;
        }
        if (current->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            error = "multi-join revenue aggregate input has an unsupported wrapper";
            return nullptr;
        }
        auto &reference = resolved->Cast<BoundColumnRefExpression>();
        auto &projection = current->Cast<LogicalProjection>();
        if (reference.depth != 0 ||
            reference.binding.table_index != projection.table_index ||
            reference.binding.column_index >= projection.expressions.size()) {
            error = "multi-join revenue aggregate input is outside its projection";
            return nullptr;
        }
        resolved = StripInternalGroupedKeyWrappers(
            projection.expressions[reference.binding.column_index].get());
        current = current->children[0].get();
    }
    return resolved;
}

bool TryResolveStageMultiJoinAggregateColumn(
    const Expression &expression, const StageMultiJoinRevenueShape &shape,
    StageMultiJoinColumn &column, string &error) {
    const auto *resolved = ResolveStageMultiJoinAggregateInput(
        expression, shape, error);
    if (!resolved || resolved->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "multi-join revenue grouped input must be a direct scan column";
        return false;
    }
    return TryResolveStageMultiJoinColumn(
        resolved->Cast<BoundColumnRefExpression>(), shape, column, error);
}

bool StageMultiNodeContainsLeaf(
    const StageMultiJoinRevenueShape::Node &node, idx_t leaf_index) {
    return std::find(node.leaf_indices.begin(), node.leaf_indices.end(),
                     leaf_index) != node.leaf_indices.end();
}

bool ParseStageMultiJoinConditions(
    StageMultiJoinRevenueShape::Node &node,
    const StageMultiJoinRevenueShape &shape, string &error) {
    if (node.leaf) {
        return true;
    }
    if (!ParseStageMultiJoinConditions(*node.left, shape, error) ||
        !ParseStageMultiJoinConditions(*node.right, shape, error)) {
        return false;
    }
    for (auto &condition : node.join->conditions) {
        if (condition.comparison != ExpressionType::COMPARE_EQUAL ||
            condition.left->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            condition.right->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "multi-join revenue join keys must be direct equality columns";
            return false;
        }
        StageMultiJoinColumn left;
        StageMultiJoinColumn right;
        if (!TryResolveStageMultiJoinColumn(
                condition.left->Cast<BoundColumnRefExpression>(), shape,
                left, error) ||
            !TryResolveStageMultiJoinColumn(
                condition.right->Cast<BoundColumnRefExpression>(), shape,
                right, error)) {
            return false;
        }
        const bool normal = StageMultiNodeContainsLeaf(*node.left,
                                                       left.leaf_index) &&
                            StageMultiNodeContainsLeaf(*node.right,
                                                       right.leaf_index);
        const bool reversed = StageMultiNodeContainsLeaf(*node.left,
                                                         right.leaf_index) &&
                              StageMultiNodeContainsLeaf(*node.right,
                                                         left.leaf_index);
        if (normal == reversed) {
            error = "multi-join revenue equality does not connect the two child subtrees";
            return false;
        }
        const auto probe = normal ? left : right;
        const auto build = normal ? right : left;
        const auto &probe_type = NativeScanColumnType(
            *shape.leaves[probe.leaf_index].get, probe.scan_index);
        const auto &build_type = NativeScanColumnType(
            *shape.leaves[build.leaf_index].get, build.scan_index);
        if (probe_type != build_type ||
            (probe_type.id() != LogicalTypeId::INTEGER &&
             probe_type.id() != LogicalTypeId::BIGINT)) {
            error = "multi-join revenue join key carriers must match as INTEGER or BIGINT";
            return false;
        }
        node.conditions.emplace_back(probe, build);
    }
    return true;
}

bool ParseStageMultiJoinLeafFilters(
    const StageMultiJoinRevenueShape &shape,
    StageMultiJoinRevenueRoles &roles, string &error) {
    roles.leaf_filters.resize(shape.leaves.size());
    for (idx_t leaf_index = 0; leaf_index < shape.leaves.size();
         ++leaf_index) {
        NativePlan lowered;
        int32_t filter_root = -1;
        auto &get = *shape.leaves[leaf_index].get;
        for (auto &entry : get.table_filters.filters) {
            auto scan_index = FindScanColumn(get, entry.first);
            if (!scan_index.IsValid()) {
                error = "multi-join revenue leaf filter column is unavailable";
                return false;
            }
            if (entry.second->filter_type ==
                TableFilterType::OPTIONAL_FILTER) {
                continue;
            }
            if (NativeScanColumnType(get, scan_index.GetIndex()).id() ==
                LogicalTypeId::VARCHAR) {
                if (!AppendNativeStringFilter(
                        *entry.second, scan_index.GetIndex(), lowered,
                        error)) {
                    return false;
                }
                continue;
            }
            const auto next = AppendNativeFilter(
                *entry.second, scan_index.GetIndex(),
                NativeScanColumnType(get, scan_index.GetIndex()), lowered,
                error);
            if (next == NATIVE_FILTER_ERROR ||
                !ConjoinNativeFilterRoot(lowered, next, filter_root,
                                         error)) {
                return false;
            }
        }
        if (lowered.string_filters.size() > 1) {
            error = "multi-join revenue MVP admits at most one VARCHAR predicate per scan";
            return false;
        }
        auto &target = roles.leaf_filters[leaf_index];
        target.filter_clauses = std::move(lowered.filter_clauses);
        target.filter_scan_indices =
            std::move(lowered.filter_input_indices);
        target.filter_scalar_types =
            std::move(lowered.filter_input_scalar_types);
        target.filter_root_index = filter_root;
        target.string_filters = std::move(lowered.string_filters);
    }
    return true;
}

namespace {

bool CompileStageMultiJoinResidualBoolean(
    const Expression &expression, const StageMultiJoinRevenueShape &shape,
    StageMultiJoinRevenueRoles &roles, string &error) {
    if (expression.GetExpressionClass() ==
        ExpressionClass::BOUND_CONJUNCTION) {
        auto &conjunction = expression.Cast<BoundConjunctionExpression>();
        const auto type = conjunction.GetExpressionType();
        if ((type != ExpressionType::CONJUNCTION_AND &&
             type != ExpressionType::CONJUNCTION_OR) ||
            conjunction.children.size() < 2) {
            error = "multi-join residual conjunction must be a non-empty AND/OR tree";
            return false;
        }
        if (!CompileStageMultiJoinResidualBoolean(
                *conjunction.children[0], shape, roles, error)) {
            return false;
        }
        for (idx_t index = 1; index < conjunction.children.size(); ++index) {
            if (!CompileStageMultiJoinResidualBoolean(
                    *conjunction.children[index], shape, roles, error)) {
                return false;
            }
            roles.residual_boolean_postfix.push_back(
                type == ExpressionType::CONJUNCTION_AND ? -1 : -2);
        }
        return true;
    }
    if (expression.GetExpressionClass() !=
        ExpressionClass::BOUND_COMPARISON) {
        error = "multi-join residual leaves must be direct VARCHAR equality predicates";
        return false;
    }
    auto &comparison = expression.Cast<BoundComparisonExpression>();
    if (comparison.GetExpressionType() != ExpressionType::COMPARE_EQUAL) {
        error = "multi-join residual comparisons must use equality";
        return false;
    }
    const Expression *column_expression = comparison.left.get();
    const Expression *literal_expression = comparison.right.get();
    if (column_expression->GetExpressionClass() ==
            ExpressionClass::BOUND_CONSTANT &&
        literal_expression->GetExpressionClass() ==
            ExpressionClass::BOUND_COLUMN_REF) {
        std::swap(column_expression, literal_expression);
    }
    string literal;
    if (column_expression->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        !TryStageStringConstant(*literal_expression, literal)) {
        error = "multi-join residual equality requires one direct VARCHAR column and one literal";
        return false;
    }
    StageMultiJoinColumn column;
    if (!TryResolveStageMultiJoinColumn(
            column_expression->Cast<BoundColumnRefExpression>(), shape,
            column, error) ||
        NativeScanColumnType(*shape.leaves[column.leaf_index].get,
                             column.scan_index).id() !=
            LogicalTypeId::VARCHAR) {
        error = "multi-join residual equality column must resolve to VARCHAR";
        return false;
    }
    if (roles.residual_string_predicates.size() >= 16) {
        error = "multi-join residual exceeds the 16-leaf safety cap";
        return false;
    }
    StageMultiJoinRevenueRoles::ResidualStringPredicate predicate;
    predicate.column = column;
    predicate.literal = std::move(literal);
    roles.residual_string_predicates.push_back(std::move(predicate));
    roles.residual_boolean_postfix.push_back(NumericCast<int32_t>(
        roles.residual_string_predicates.size() - 1));
    return true;
}

bool TryParseStageMultiJoinRevenueRoles(
    const LogicalOperator &root, StageMultiJoinRevenueShape &shape,
    StageMultiJoinRevenueRoles &roles, string &error) {
    if (!ParseStageMultiJoinConditions(*shape.root, shape, error) ||
        !ParseStageMultiJoinLeafFilters(shape, roles, error)) {
        return false;
    }
    bool saw_post_join_expression = false;
    for (const auto *filter : shape.post_join_filters) {
        if (!filter) {
            error = "multi-join post-join residual filter is missing";
            return false;
        }
        if (filter->expressions.empty()) {
            continue;
        }
        for (auto &expression : filter->expressions) {
            if (!CompileStageMultiJoinResidualBoolean(
                    *expression, shape, roles, error)) {
                return false;
            }
            if (saw_post_join_expression) {
                roles.residual_boolean_postfix.push_back(-1);
            }
            saw_post_join_expression = true;
        }
    }
    auto &aggregate = *shape.aggregate;
    if (aggregate.groups.empty() || aggregate.groups.size() > 3 ||
        aggregate.expressions.empty() || aggregate.expressions.size() > 2 ||
        !TryValidateCanonicalGroupingSet(aggregate, error)) {
        error = "multi-join revenue requires one to three groups and one or two aggregates";
        return false;
    }
    for (auto &group_expression : aggregate.groups) {
        const auto *resolved = ResolveStageMultiJoinAggregateInput(
            *group_expression, shape, error);
        if (!resolved) {
            return false;
        }
        StageMultiJoinColumn source;
        bool extract_year = false;
        LogicalType result_type;
        if (resolved->GetExpressionClass() ==
            ExpressionClass::BOUND_COLUMN_REF) {
            if (!TryResolveStageMultiJoinColumn(
                    resolved->Cast<BoundColumnRefExpression>(), shape,
                    source, error)) {
                return false;
            }
            result_type = NativeScanColumnType(
                *shape.leaves[source.leaf_index].get,
                source.scan_index);
            if (result_type.id() != LogicalTypeId::VARCHAR) {
                error = "multi-join direct group keys must be VARCHAR";
                return false;
            }
        } else if (resolved->GetExpressionClass() ==
                       ExpressionClass::BOUND_FUNCTION) {
            auto &function = resolved->Cast<BoundFunctionExpression>();
            if (!StringUtil::CIEquals(function.function.name, "year") ||
                function.children.size() != 1 ||
                function.return_type.id() != LogicalTypeId::BIGINT ||
                function.children[0]->GetExpressionClass() !=
                    ExpressionClass::BOUND_COLUMN_REF ||
                !TryResolveStageMultiJoinColumn(
                    function.children[0]->Cast<BoundColumnRefExpression>(),
                    shape, source, error) ||
                NativeScanColumnType(
                    *shape.leaves[source.leaf_index].get,
                    source.scan_index).id() != LogicalTypeId::DATE) {
                error = "multi-join derived group keys support EXTRACT_YEAR(direct DATE) only";
                return false;
            }
            extract_year = true;
            result_type = LogicalType::BIGINT;
        } else {
            error = "multi-join group key expression is unsupported";
            return false;
        }
        roles.groups.push_back(source);
        roles.group_extract_year.push_back(extract_year);
        roles.group_types.push_back(std::move(result_type));
    }
    roles.ratio_expression = aggregate.expressions.size() == 2;
    auto &aggregate_expression = *aggregate.expressions[
        roles.ratio_expression ? 1 : 0];
    if (aggregate_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "multi-join revenue aggregate is not bound";
        return false;
    }
    auto &sum = aggregate_expression.Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        !IsExactStageRevenueDecimal(sum.return_type, 38, 4,
                                    PhysicalType::INT128)) {
        error = "multi-join revenue aggregate must be one plain DECIMAL(38,4) SUM";
        return false;
    }
    const auto *sum_input = ResolveStageMultiJoinAggregateInput(
        *sum.children[0], shape, error);
    if (!sum_input || sum_input->GetExpressionClass() !=
                          ExpressionClass::BOUND_FUNCTION) {
        error = "multi-join revenue SUM input must be an exact DECIMAL expression";
        return false;
    }
    const auto resolve_direct_decimal = [&](const Expression &expression,
                                            StageMultiJoinColumn &column,
                                            const char *what) {
        const auto *stripped = StripInternalGroupedKeyWrappers(&expression);
        if (!stripped || stripped->GetExpressionClass() !=
                             ExpressionClass::BOUND_COLUMN_REF ||
            !TryResolveStageMultiJoinColumn(
                stripped->Cast<BoundColumnRefExpression>(), shape, column,
                error) ||
            !IsExactStageRevenueDecimal(
                NativeScanColumnType(
                    *shape.leaves[column.leaf_index].get,
                    column.scan_index),
                15, 2, PhysicalType::INT64)) {
            error = string("multi-join ") + what +
                    " must be a direct DECIMAL(15,2) column";
            return false;
        }
        return true;
    };
    const auto parse_revenue_product = [&](
        const Expression &expression, StageMultiJoinColumn &price,
        StageMultiJoinColumn &discount) {
        if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_FUNCTION) {
            error = "multi-join revenue term is not a DECIMAL product";
            return false;
        }
        auto &product = expression.Cast<BoundFunctionExpression>();
        if (product.function.name != "*" || product.children.size() != 2 ||
            !IsExactStageRevenueDecimal(product.return_type, 18, 4,
                                        PhysicalType::INT64) ||
            !resolve_direct_decimal(*product.children[0], price,
                                    "extended value") ||
            product.children[1]->GetExpressionClass() !=
                ExpressionClass::BOUND_FUNCTION) {
            error = "multi-join revenue term must be DECIMAL value times (1.00-discount)";
            return false;
        }
        auto &factor =
            product.children[1]->Cast<BoundFunctionExpression>();
        if (factor.function.name != "-" || factor.children.size() != 2 ||
            !IsExactStageRevenueDecimal(factor.return_type, 16, 2,
                                        PhysicalType::INT64) ||
            factor.children[0]->GetExpressionClass() !=
                ExpressionClass::BOUND_CONSTANT ||
            !resolve_direct_decimal(*factor.children[1], discount,
                                    "discount")) {
            error = "multi-join revenue factor must be exact 1.00 minus discount";
            return false;
        }
        auto &one = factor.children[0]
                        ->Cast<BoundConstantExpression>()
                        .value;
        if (one.IsNull() || one.type().id() != LogicalTypeId::DECIMAL ||
            one.GetValueUnsafe<int64_t>() != 100 ||
            price.leaf_index != discount.leaf_index ||
            price.scan_index == discount.scan_index) {
            error = "multi-join revenue factor must use distinct same-scan columns and exact 1.00";
            return false;
        }
        return true;
    };

    auto &root_expression = sum_input->Cast<BoundFunctionExpression>();
    if (root_expression.function.name == "-") {
        if (root_expression.children.size() != 2 ||
            !IsExactStageRevenueDecimal(root_expression.return_type, 18, 4,
                                        PhysicalType::INT64) ||
            !parse_revenue_product(*root_expression.children[0], roles.price,
                                   roles.discount) ||
            root_expression.children[1]->GetExpressionClass() !=
                ExpressionClass::BOUND_FUNCTION) {
            error = "multi-join profit must subtract one DECIMAL product from revenue";
            return false;
        }
        auto &cost_product =
            root_expression.children[1]->Cast<BoundFunctionExpression>();
        if (cost_product.function.name != "*" ||
            cost_product.children.size() != 2 ||
            !IsExactStageRevenueDecimal(cost_product.return_type, 18, 4,
                                        PhysicalType::INT64) ||
            !resolve_direct_decimal(*cost_product.children[0],
                                    roles.supply_cost, "supply cost") ||
            !resolve_direct_decimal(*cost_product.children[1], roles.quantity,
                                    "quantity")) {
            error = "multi-join profit cost term must be supplycost times quantity";
            return false;
        }
        roles.profit_expression = true;
    } else if (!parse_revenue_product(*sum_input, roles.price,
                                      roles.discount)) {
        return false;
    }

    if (roles.ratio_expression) {
        auto &conditional_expression = *aggregate.expressions[0];
        if (conditional_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
            error = "multi-join market-share numerator aggregate is not bound";
            return false;
        }
        auto &conditional_sum =
            conditional_expression.Cast<BoundAggregateExpression>();
        if ((!StringUtil::CIEquals(conditional_sum.function.name, "sum") &&
             !StringUtil::CIEquals(conditional_sum.function.name,
                                   "sum_no_overflow")) ||
            conditional_sum.IsDistinct() || conditional_sum.filter ||
            conditional_sum.order_bys ||
            conditional_sum.children.size() != 1 ||
            !IsExactStageRevenueDecimal(conditional_sum.return_type, 38, 4,
                                        PhysicalType::INT128)) {
            error = "multi-join market-share numerator must be one plain DECIMAL(38,4) SUM";
            return false;
        }
        const auto *conditional_input = ResolveStageMultiJoinAggregateInput(
            *conditional_sum.children[0], shape, error);
        if (!conditional_input || conditional_input->GetExpressionClass() !=
                                      ExpressionClass::BOUND_CASE) {
            error = "multi-join market-share numerator must SUM one CASE expression";
            return false;
        }
        auto &case_expression =
            conditional_input->Cast<BoundCaseExpression>();
        if (case_expression.case_checks.size() != 1 ||
            !case_expression.else_expr ||
            case_expression.case_checks[0].when_expr->GetExpressionClass() !=
                ExpressionClass::BOUND_COMPARISON) {
            error = "multi-join market-share CASE must have one equality branch and ELSE zero";
            return false;
        }
        auto &comparison = case_expression.case_checks[0]
                               .when_expr->Cast<BoundComparisonExpression>();
        if (comparison.GetExpressionType() !=
            ExpressionType::COMPARE_EQUAL) {
            error = "multi-join market-share CASE condition must use equality";
            return false;
        }
        const Expression *case_column = comparison.left.get();
        const Expression *case_literal = comparison.right.get();
        if (case_column->GetExpressionClass() ==
                ExpressionClass::BOUND_CONSTANT &&
            case_literal->GetExpressionClass() ==
                ExpressionClass::BOUND_COLUMN_REF) {
            std::swap(case_column, case_literal);
        }
        if (case_column->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            !TryStageStringConstant(*case_literal,
                                    roles.case_string_literal) ||
            !TryResolveStageMultiJoinColumn(
                case_column->Cast<BoundColumnRefExpression>(), shape,
                roles.case_string_column, error) ||
            NativeScanColumnType(
                *shape.leaves[roles.case_string_column.leaf_index].get,
                roles.case_string_column.scan_index).id() !=
                LogicalTypeId::VARCHAR) {
            error = "multi-join market-share CASE equality requires direct VARCHAR and literal";
            return false;
        }
        StageMultiJoinColumn case_price;
        StageMultiJoinColumn case_discount;
        const auto *case_then = ResolveStageMultiJoinAggregateInput(
            *case_expression.case_checks[0].then_expr, shape, error);
        const auto *case_else = StripNativeCasts(
            case_expression.else_expr.get());
        if (!case_then || !parse_revenue_product(
                *case_then, case_price,
                case_discount) ||
            !(case_price == roles.price) ||
            !(case_discount == roles.discount) ||
            !case_else || case_else->GetExpressionClass() !=
                ExpressionClass::BOUND_CONSTANT) {
            error = "multi-join market-share CASE THEN must reuse volume and ELSE must be zero";
            return false;
        }
        auto &zero = case_else->Cast<BoundConstantExpression>().value;
        if (zero.IsNull() || zero.type().id() != LogicalTypeId::DECIMAL ||
            zero.GetValueUnsafe<int64_t>() != 0) {
            error = "multi-join market-share CASE ELSE must be exact DECIMAL zero";
            return false;
        }
    }

    if (shape.order->orders.empty() || shape.order->orders.size() > 3) {
        error = "multi-join revenue requires one to three ORDER BY keys";
        return false;
    }
    for (auto &order : shape.order->orders) {
        idx_t source = 0;
        if ((order.type != OrderType::ASCENDING &&
             order.type != OrderType::DESCENDING) ||
            !TryResolveStageAggregateOutput(
                *order.expression, *shape.order->children[0], aggregate,
                source, error)) {
            error = "multi-join ORDER BY keys must be directional grouped outputs";
            return false;
        }
        roles.order_sources.push_back(source);
        roles.order_descending.push_back(order.type ==
                                         OrderType::DESCENDING);
        roles.order_nulls_first.push_back(
            order.null_order == OrderByNullType::NULLS_FIRST);
    }
    if (roles.ratio_expression) {
        if (roles.groups.size() != 1 || roles.order_sources.size() != 1 ||
            roles.order_sources[0] != 0 || roles.order_descending[0]) {
            error = "multi-join market-share requires ascending order by its YEAR group";
            return false;
        }
    } else if (!roles.profit_expression) {
        if (roles.groups.size() == 1) {
            if (roles.order_sources.size() != 1 ||
                roles.order_sources[0] != roles.groups.size() ||
                !roles.order_descending[0]) {
                error = "single-group multi-join revenue requires ORDER BY SUM DESC";
                return false;
            }
            roles.revenue_nulls_first = roles.order_nulls_first[0];
        } else {
            vector<idx_t> expected_order_sources;
            for (idx_t source = 0; source < roles.groups.size(); ++source) {
                expected_order_sources.push_back(source);
            }
            if (roles.groups.size() != 3 ||
                roles.order_sources != expected_order_sources ||
                std::find(roles.order_descending.begin(),
                          roles.order_descending.end(), true) !=
                    roles.order_descending.end()) {
                error = "three-group multi-join revenue requires ascending group-component order";
                return false;
            }
        }
    } else {
        if (roles.groups.size() != 2 ||
            roles.order_sources != vector<idx_t>({0, 1}) ||
            roles.order_descending != vector<bool>({false, true})) {
            error = "multi-join profit requires ORDER BY first group ASC, second group DESC";
            return false;
        }
    }
    roles.public_output_types.clear();
    if (roles.ratio_expression) {
        const LogicalProjection *ratio_projection = nullptr;
        idx_t ratio_projection_index = 0;
        for (const auto *projection : shape.post_aggregate_projections) {
            for (idx_t index = 0; index < projection->expressions.size();
                 ++index) {
                const auto *candidate = StripNativeCasts(
                    projection->expressions[index].get());
                if (!candidate || candidate->GetExpressionClass() !=
                                      ExpressionClass::BOUND_FUNCTION ||
                    candidate->Cast<BoundFunctionExpression>()
                            .function.name != "/") {
                    continue;
                }
                if (ratio_projection) {
                    error = "multi-join market-share contains multiple ratio projections";
                    return false;
                }
                ratio_projection = projection;
                ratio_projection_index = index;
            }
        }
        if (!ratio_projection) {
            error = "multi-join market-share requires one post-aggregate ratio projection";
            return false;
        }
        const auto *ratio_expression = StripNativeCasts(
            ratio_projection->expressions[ratio_projection_index].get());
        auto &divide = ratio_expression->Cast<BoundFunctionExpression>();
        idx_t numerator_source = 0;
        idx_t denominator_source = 0;
        const auto *numerator_expression =
            divide.children.empty()
                ? nullptr
                : StripNativeCasts(divide.children[0].get());
        const auto *denominator_expression =
            divide.children.size() < 2
                ? nullptr
                : StripNativeCasts(divide.children[1].get());
        if (divide.children.size() != 2 ||
            divide.return_type.id() != LogicalTypeId::DOUBLE ||
            !numerator_expression || !denominator_expression ||
            !TryResolveStageAggregateOutput(
                *numerator_expression, *ratio_projection->children[0],
                aggregate, numerator_source, error) ||
            !TryResolveStageAggregateOutput(
                *denominator_expression, *ratio_projection->children[0],
                aggregate, denominator_source, error) ||
            numerator_source != roles.groups.size() ||
            denominator_source != roles.groups.size() + 1) {
            error = "multi-join market-share ratio must divide its first SUM by its second SUM (numerator=" +
                    std::to_string(numerator_source) + ", denominator=" +
                    std::to_string(denominator_source) + ")";
            return false;
        }
        if (!shape.outer_projection ||
            shape.outer_projection->expressions.size() != 2) {
            error = "multi-join market-share public projection must expose YEAR and ratio";
            return false;
        }
        bool saw_group = false;
        bool saw_ratio = false;
        for (idx_t output = 0;
             output < shape.outer_projection->expressions.size(); ++output) {
            const auto &type =
                shape.outer_projection->expressions[output]->return_type;
            if (type.id() == LogicalTypeId::BIGINT && !saw_group) {
                roles.public_output_sources.push_back(0);
                saw_group = true;
            } else if (type.id() == LogicalTypeId::DOUBLE && !saw_ratio) {
                roles.public_output_sources.push_back(roles.groups.size());
                roles.ratio_public_output_index = output;
                saw_ratio = true;
            } else {
                error = "multi-join market-share public output types must be BIGINT and DOUBLE";
                return false;
            }
            roles.public_output_types.push_back(type);
        }
        if (!saw_group || !saw_ratio) {
            error = "multi-join market-share public projection is incomplete";
            return false;
        }
    } else if (shape.outer_projection) {
        for (auto &expression : shape.outer_projection->expressions) {
            idx_t source = 0;
            if (!TryResolveStageAggregateOutput(
                    *expression, *shape.outer_projection->children[0],
                    aggregate, source, error)) {
                return false;
            }
            roles.public_output_sources.push_back(source);
            roles.public_output_types.push_back(expression->return_type);
        }
    } else {
        for (idx_t source = 0; source <= roles.groups.size(); ++source) {
            roles.public_output_sources.push_back(source);
            roles.public_output_types.push_back(
                source < roles.group_types.size()
                    ? roles.group_types[source]
                    : LogicalType::DECIMAL(38, 4));
        }
    }
    auto sorted = roles.public_output_sources;
    std::sort(sorted.begin(), sorted.end());
    vector<idx_t> expected_sources;
    for (idx_t source = 0; source <= roles.groups.size(); ++source) {
        expected_sources.push_back(source);
    }
    if (sorted != expected_sources ||
        roles.public_output_types.size() != expected_sources.size()) {
        error = "multi-join revenue public output must contain every group and SUM exactly once (sources=";
        for (idx_t index = 0; index < roles.public_output_sources.size();
             ++index) {
            if (index > 0) {
                error += ",";
            }
            error += std::to_string(roles.public_output_sources[index]);
        }
        error += "; groups=" + std::to_string(roles.groups.size()) +
                 "; types=" +
                 std::to_string(roles.public_output_types.size()) + ")";
        return false;
    }
    for (idx_t output = 0; output < roles.public_output_sources.size();
         ++output) {
        const auto source = roles.public_output_sources[output];
        const auto expected = source < roles.groups.size()
                                  ? roles.group_types[source]
                                  : roles.ratio_expression
                                        ? LogicalType::DOUBLE
                                        : LogicalType::DECIMAL(38, 4);
        if (roles.public_output_types[output] != expected) {
            error = "multi-join revenue public output type differs from its source";
            return false;
        }
    }
    return true;
}

} // namespace

NativeStageSlotType StageMultiJoinSlotType(const LogicalType &type,
                                           bool nullable) {
    switch (type.id()) {
    case LogicalTypeId::INTEGER:
        return NativeStageSlotType(NativeStageLogicalType::INTEGER,
                                   NativeStagePhysicalType::INT32,
                                   nullable);
    case LogicalTypeId::BIGINT:
        return NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                   NativeStagePhysicalType::INT64,
                                   nullable);
    case LogicalTypeId::DATE:
        return NativeStageSlotType(NativeStageLogicalType::DATE,
                                   NativeStagePhysicalType::INT32,
                                   nullable);
    case LogicalTypeId::VARCHAR:
        return NativeStageSlotType(NativeStageLogicalType::VARCHAR,
                                   NativeStagePhysicalType::STRING,
                                   nullable);
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() == PhysicalType::INT64) {
            return NativeStageSlotType(
                NativeStageLogicalType::DECIMAL,
                NativeStagePhysicalType::INT64, nullable,
                DecimalType::GetWidth(type), DecimalType::GetScale(type));
        }
        break;
    default:
        break;
    }
    throw InvalidInputException(
        "multi-join revenue slot type is not resident-compatible: %s",
        type.ToString());
}

NativeSlotId RequireStageMultiJoinSlot(
    const StageMultiJoinPipeline &pipeline,
    const StageMultiJoinColumn &column) {
    for (const auto &binding : pipeline.bindings) {
        if (binding.column == column) {
            return binding.slot;
        }
    }
    throw InternalException(
        "multi-join revenue pipeline is missing a live column");
}

unique_ptr<NativePlan> BuildStageMultiJoinRevenuePlan(
    const StageMultiJoinRevenueShape &shape,
    const StageMultiJoinRevenueRoles &roles, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;
    plan->stage_requires_batch_bool_selection = true;

    vector<NativeTypedSlot> slots;
    vector<NativeStageNode> nodes;
    vector<NativeScanStageSpec> scan_specs;
    vector<NativeEvaluateStageSpec> evaluate_specs;
    vector<NativeHashBuildStageSpec> build_specs;
    vector<NativeHashProbeStageSpec> probe_specs;
    vector<NativeGroupEncodeStageSpec> group_specs;
    vector<NativeGroupUpdateStageSpec> update_specs;
    vector<NativeGlobalAggregateStageSpec> global_specs;
    vector<NativeFinalOrderStageSpec> order_specs;
    vector<NativeFinalProjectStageSpec> project_specs;
    NativeSlotId next_slot = 0;
    NativeStageId next_stage = 0;
    NativeStateId next_state = 0;

    auto add_slot = [&](const NativeStageSlotType &type) {
        const auto id = next_slot++;
        slots.emplace_back(id, type);
        return id;
    };
    const auto unique_slots = [](vector<NativeSlotId> values) {
        vector<NativeSlotId> result;
        for (auto value : values) {
            if (std::find(result.begin(), result.end(), value) ==
                result.end()) {
                result.push_back(value);
            }
        }
        return result;
    };

    std::function<StageMultiJoinPipeline(
        const StageMultiJoinRevenueShape::Node &,
        const vector<StageMultiJoinColumn> &)> build_pipeline;
    build_pipeline = [&](const StageMultiJoinRevenueShape::Node &node,
                         const vector<StageMultiJoinColumn> &needed_above) {
        if (node.leaf) {
            auto needed = needed_above;
            const auto &filters = roles.leaf_filters[node.leaf_index];
            for (auto scan_index : filters.filter_scan_indices) {
                StageMultiJoinAddUnique(
                    needed, StageMultiJoinColumn {node.leaf_index,
                                                  scan_index});
            }
            for (const auto &string_filter : filters.string_filters) {
                StageMultiJoinAddUnique(
                    needed,
                    StageMultiJoinColumn {node.leaf_index,
                                          string_filter.input_index});
            }
            StageMultiJoinPipeline pipeline;
            vector<NativeSlotId> scan_slots;
            vector<idx_t> scan_sources;
            for (const auto &column : needed) {
                const auto &type = NativeScanColumnType(
                    *shape.leaves[column.leaf_index].get,
                    column.scan_index);
                const auto slot = add_slot(
                    StageMultiJoinSlotType(type, true));
                pipeline.bindings.push_back({column, slot});
                scan_slots.push_back(slot);
                scan_sources.push_back(column.scan_index);
            }
            const auto scan_spec_index = scan_specs.size();
            scan_specs.emplace_back(
                NumericCast<uint32_t>(scan_spec_index), scan_slots,
                2ULL * 1024ULL * 1024ULL,
                64ULL * 1024ULL * 1024ULL);
            const auto scan_stage = next_stage++;
            nodes.emplace_back(
                scan_stage, NativeStageKind::SCAN,
                vector<NativeStageId> {}, vector<NativeStateId> {},
                vector<NativeSlotId> {}, scan_slots,
                NumericCast<uint32_t>(scan_spec_index));
            NativeStageScanRuntimeSpec scan_runtime;
            scan_runtime.stage_id = scan_stage;
            scan_runtime.scan =
                CopyStageGroupedScan(*shape.leaves[node.leaf_index].get);
            scan_runtime.output_slots = scan_slots;
            scan_runtime.output_sources = scan_sources;
            plan->stage_scan_runtime_specs.push_back(
                std::move(scan_runtime));
            pipeline.node = scan_stage;

            if (!filters.filter_clauses.empty() ||
                !filters.string_filters.empty()) {
                NativeStageEvaluateRuntimeSpec runtime;
                const auto evaluate_stage = next_stage++;
                runtime.stage_id = evaluate_stage;
                runtime.filter_clauses = filters.filter_clauses;
                runtime.filter_input_scalar_types =
                    filters.filter_scalar_types;
                runtime.filter_root_index = filters.filter_root_index;
                for (auto scan_index : filters.filter_scan_indices) {
                    runtime.filter_input_slots.push_back(
                        RequireStageMultiJoinSlot(
                            pipeline,
                            StageMultiJoinColumn {node.leaf_index,
                                                  scan_index}));
                }
                vector<NativeSlotId> evaluate_outputs;
                for (const auto &string_filter : filters.string_filters) {
                    NativeStageStringBoolRuntimeSpec string_bool;
                    string_bool.input_slot = RequireStageMultiJoinSlot(
                        pipeline,
                        StageMultiJoinColumn {node.leaf_index,
                                              string_filter.input_index});
                    string_bool.output_slot = add_slot(
                        NativeStageSlotType(
                            NativeStageLogicalType::BOOLEAN,
                            NativeStagePhysicalType::BOOL, true));
                    string_bool.predicate = string_filter;
                    string_bool.predicate.input_index =
                        string_bool.input_slot;
                    runtime.string_bools.push_back(string_bool);
                    evaluate_outputs.push_back(string_bool.output_slot);
                    runtime.intersect_selection = true;
                    runtime.predicate_slot = string_bool.output_slot;
                }
                vector<NativeSlotId> evaluate_inputs =
                    runtime.filter_input_slots;
                for (const auto &string_bool : runtime.string_bools) {
                    evaluate_inputs.push_back(string_bool.input_slot);
                }
                evaluate_inputs = unique_slots(std::move(evaluate_inputs));
                const auto evaluate_spec_index = evaluate_specs.size();
                evaluate_specs.emplace_back(
                    evaluate_inputs, evaluate_outputs,
                    runtime.intersect_selection
                        ? runtime.predicate_slot
                        : NATIVE_STAGE_INVALID_ID,
                    runtime.intersect_selection,
                    NumericCast<uint32_t>(
                        runtime.filter_clauses.size() +
                        runtime.string_bools.size()));
                nodes.emplace_back(
                    evaluate_stage, NativeStageKind::EVALUATE,
                    vector<NativeStageId> {scan_stage},
                    vector<NativeStateId> {}, evaluate_inputs,
                    evaluate_outputs,
                    NumericCast<uint32_t>(evaluate_spec_index));
                plan->stage_evaluate_runtime_specs.push_back(
                    std::move(runtime));
                pipeline.node = evaluate_stage;
            }
            return pipeline;
        }

        vector<StageMultiJoinColumn> left_needed;
        vector<StageMultiJoinColumn> right_needed;
        for (const auto &column : needed_above) {
            if (StageMultiNodeContainsLeaf(*node.left,
                                           column.leaf_index)) {
                StageMultiJoinAddUnique(left_needed, column);
            } else if (StageMultiNodeContainsLeaf(*node.right,
                                                  column.leaf_index)) {
                StageMultiJoinAddUnique(right_needed, column);
            } else {
                throw InternalException(
                    "multi-join revenue live column is outside a join subtree");
            }
        }
        for (const auto &condition : node.conditions) {
            StageMultiJoinAddUnique(left_needed, condition.first);
            StageMultiJoinAddUnique(right_needed, condition.second);
        }

        auto build = build_pipeline(*node.right, right_needed);
        vector<NativeSlotId> build_keys;
        for (const auto &condition : node.conditions) {
            build_keys.push_back(
                RequireStageMultiJoinSlot(build, condition.second));
        }
        vector<NativeSlotId> build_payload;
        vector<StageMultiJoinColumn> build_payload_columns;
        for (const auto &column : needed_above) {
            if (!StageMultiNodeContainsLeaf(*node.right,
                                            column.leaf_index)) {
                continue;
            }
            build_payload_columns.push_back(column);
            build_payload.push_back(
                RequireStageMultiJoinSlot(build, column));
        }
        if (build_payload.size() > 8) {
            throw InvalidInputException(
                "multi-join revenue build payload exceeds eight live columns");
        }
        const auto join_state = next_state++;
        const auto build_spec_index = build_specs.size();
        build_specs.emplace_back(
            join_state, NativeStageJoinKind::INNER, true, build_keys,
            build_payload, 1024, 32ULL * 1024ULL * 1024ULL);
        const auto build_stage = next_stage++;
        auto build_inputs = build_keys;
        build_inputs.insert(build_inputs.end(), build_payload.begin(),
                            build_payload.end());
        build_inputs = unique_slots(std::move(build_inputs));
        nodes.emplace_back(
            build_stage, NativeStageKind::HASH_BUILD,
            vector<NativeStageId> {build.node},
            vector<NativeStateId> {}, build_inputs,
            vector<NativeSlotId> {},
            NumericCast<uint32_t>(build_spec_index));

        auto probe = build_pipeline(*node.left, left_needed);
        vector<NativeSlotId> probe_keys;
        for (const auto &condition : node.conditions) {
            probe_keys.push_back(
                RequireStageMultiJoinSlot(probe, condition.first));
        }
        vector<NativeSlotId> probe_payload;
        vector<StageMultiJoinColumn> probe_payload_columns;
        for (const auto &column : needed_above) {
            if (!StageMultiNodeContainsLeaf(*node.left,
                                            column.leaf_index)) {
                continue;
            }
            probe_payload_columns.push_back(column);
            probe_payload.push_back(
                RequireStageMultiJoinSlot(probe, column));
        }
        if (probe_payload.size() > 8) {
            throw InvalidInputException(
                "multi-join revenue probe payload exceeds eight live columns");
        }
        StageMultiJoinPipeline result;
        vector<NativeSlotId> output_slots;
        for (const auto &column : probe_payload_columns) {
            const auto &type = NativeScanColumnType(
                *shape.leaves[column.leaf_index].get,
                column.scan_index);
            const auto slot = add_slot(StageMultiJoinSlotType(type, true));
            output_slots.push_back(slot);
            result.bindings.push_back({column, slot});
        }
        for (const auto &column : build_payload_columns) {
            const auto &type = NativeScanColumnType(
                *shape.leaves[column.leaf_index].get,
                column.scan_index);
            const auto slot = add_slot(StageMultiJoinSlotType(type, true));
            output_slots.push_back(slot);
            result.bindings.push_back({column, slot});
        }
        const auto probe_spec_index = probe_specs.size();
        probe_specs.emplace_back(
            join_state, probe_keys, probe_payload, build_payload,
            output_slots);
        const auto probe_stage = next_stage++;
        auto probe_inputs = probe_keys;
        probe_inputs.insert(probe_inputs.end(), probe_payload.begin(),
                            probe_payload.end());
        probe_inputs = unique_slots(std::move(probe_inputs));
        nodes.emplace_back(
            probe_stage, NativeStageKind::HASH_PROBE,
            vector<NativeStageId> {probe.node},
            vector<NativeStateId> {join_state}, probe_inputs,
            output_slots, NumericCast<uint32_t>(probe_spec_index));
        result.node = probe_stage;
        return result;
    };

    vector<StageMultiJoinColumn> final_columns;
    for (const auto &group : roles.groups) {
        StageMultiJoinAddUnique(final_columns, group);
    }
    for (const auto &predicate : roles.residual_string_predicates) {
        StageMultiJoinAddUnique(final_columns, predicate.column);
    }
    if (roles.ratio_expression) {
        StageMultiJoinAddUnique(final_columns, roles.case_string_column);
    }
    StageMultiJoinAddUnique(final_columns, roles.price);
    StageMultiJoinAddUnique(final_columns, roles.discount);
    if (roles.profit_expression) {
        StageMultiJoinAddUnique(final_columns, roles.supply_cost);
        StageMultiJoinAddUnique(final_columns, roles.quantity);
    }
    auto pipeline = build_pipeline(*shape.root, final_columns);
    const auto price_slot = RequireStageMultiJoinSlot(pipeline, roles.price);
    const auto discount_slot =
        RequireStageMultiJoinSlot(pipeline, roles.discount);

    NativeStageEvaluateRuntimeSpec value_runtime;
    const auto value_stage = next_stage++;
    value_runtime.stage_id = value_stage;
    vector<NativeSlotId> evaluate_node_inputs;
    vector<NativeSlotId> string_bool_outputs;
    for (const auto &predicate : roles.residual_string_predicates) {
        const auto input_slot = RequireStageMultiJoinSlot(
            pipeline, predicate.column);
        const auto output_slot = add_slot(
            NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                                NativeStagePhysicalType::BOOL, true));
        value_runtime.string_bools.push_back(MakeStageStringBool(
            input_slot, output_slot, TQEX_STRING_PREDICATE_EQ,
            predicate.literal));
        value_runtime.expression_input_slots.push_back(output_slot);
        evaluate_node_inputs.push_back(input_slot);
        string_bool_outputs.push_back(output_slot);
    }
    NativeSlotId case_bool_slot = NATIVE_STAGE_INVALID_ID;
    if (roles.ratio_expression) {
        const auto input_slot = RequireStageMultiJoinSlot(
            pipeline, roles.case_string_column);
        case_bool_slot = add_slot(
            NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                                NativeStagePhysicalType::BOOL, true));
        value_runtime.string_bools.push_back(MakeStageStringBool(
            input_slot, case_bool_slot, TQEX_STRING_PREDICATE_EQ,
            roles.case_string_literal));
        value_runtime.expression_input_slots.push_back(case_bool_slot);
        evaluate_node_inputs.push_back(input_slot);
        string_bool_outputs.push_back(case_bool_slot);
    }
    vector<NativeSlotId> group_slots(roles.groups.size());
    for (idx_t index = 0; index < roles.groups.size(); ++index) {
        const auto source_slot = RequireStageMultiJoinSlot(
            pipeline, roles.groups[index]);
        if (!roles.group_extract_year[index]) {
            group_slots[index] = source_slot;
            continue;
        }
        value_runtime.expression_input_slots.push_back(source_slot);
        evaluate_node_inputs.push_back(source_slot);
    }
    const auto input_position = [&](NativeSlotId slot) {
        auto found = std::find(value_runtime.expression_input_slots.begin(),
                               value_runtime.expression_input_slots.end(),
                               slot);
        if (found == value_runtime.expression_input_slots.end()) {
            value_runtime.expression_input_slots.push_back(slot);
            return NumericCast<int32_t>(
                value_runtime.expression_input_slots.size() - 1);
        }
        return NumericCast<int32_t>(
            found - value_runtime.expression_input_slots.begin());
    };
    const auto price_input = input_position(price_slot);
    const auto discount_input = input_position(discount_slot);
    evaluate_node_inputs.push_back(price_slot);
    evaluate_node_inputs.push_back(discount_slot);
    int32_t supply_input = -1;
    int32_t quantity_input = -1;
    if (roles.profit_expression) {
        const auto supply_slot = RequireStageMultiJoinSlot(
            pipeline, roles.supply_cost);
        const auto quantity_slot = RequireStageMultiJoinSlot(
            pipeline, roles.quantity);
        supply_input = input_position(supply_slot);
        quantity_input = input_position(quantity_slot);
        evaluate_node_inputs.push_back(supply_slot);
        evaluate_node_inputs.push_back(quantity_slot);
    }
    auto &instructions = value_runtime.expression_instructions;
    if (!roles.residual_boolean_postfix.empty()) {
        const auto predicate_offset = NumericCast<int64_t>(instructions.size());
        for (auto token : roles.residual_boolean_postfix) {
            if (token >= 0) {
                if (NumericCast<idx_t>(token) >=
                    string_bool_outputs.size()) {
                    throw InternalException(
                        "multi-join residual postfix leaf is out of range");
                }
                AddStageExpressionColumn(
                    instructions,
                    input_position(string_bool_outputs[
                        NumericCast<idx_t>(token)]),
                    TQEX_EXPRESSION_SCALAR_BOOL);
            } else {
                AddStageExpressionOp(
                    instructions,
                    token == -1 ? TQEX_EXPRESSION_OPCODE_AND
                                : TQEX_EXPRESSION_OPCODE_OR,
                    TQEX_EXPRESSION_SCALAR_BOOL);
            }
        }
        value_runtime.predicate_slot = add_slot(
            NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                                NativeStagePhysicalType::BOOL, true));
        AddStageExpressionOutput(value_runtime,
                                 value_runtime.predicate_slot,
                                 predicate_offset,
                                 TQEX_EXPRESSION_SCALAR_BOOL);
        value_runtime.intersect_selection = true;
    }
    for (idx_t index = 0; index < roles.groups.size(); ++index) {
        if (!roles.group_extract_year[index]) {
            continue;
        }
        const auto source_slot = RequireStageMultiJoinSlot(
            pipeline, roles.groups[index]);
        const auto offset = NumericCast<int64_t>(instructions.size());
        AddStageExpressionColumn(instructions, input_position(source_slot),
                                 TQEX_EXPRESSION_SCALAR_DATE);
        AddStageExpressionOp(instructions,
                             TQEX_EXPRESSION_OPCODE_EXTRACT_YEAR,
                             TQEX_EXPRESSION_SCALAR_INT64);
        group_slots[index] = add_slot(
            NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                NativeStagePhysicalType::INT64, true));
        AddStageExpressionOutput(value_runtime, group_slots[index], offset,
                                 TQEX_EXPRESSION_SCALAR_INT64);
    }
    const auto value_offset = NumericCast<int64_t>(instructions.size());
    AddStageExpressionColumn(instructions, price_input,
                             TQEX_EXPRESSION_SCALAR_INT64);
    if (!roles.direct_product_expression) {
        AddStageExpressionConstant(instructions,
                                   TQEX_EXPRESSION_SCALAR_INT64, 100);
    }
    const auto &direct_rhs_type = NativeScanColumnType(
        *shape.leaves[roles.discount.leaf_index].get,
        roles.discount.scan_index);
    AddStageExpressionColumn(
        instructions, discount_input,
        roles.direct_product_expression &&
                direct_rhs_type.id() == LogicalTypeId::INTEGER
            ? TQEX_EXPRESSION_SCALAR_INT32
            : TQEX_EXPRESSION_SCALAR_INT64);
    if (roles.direct_product_expression &&
        direct_rhs_type.id() == LogicalTypeId::INTEGER) {
        AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_CAST,
                             TQEX_EXPRESSION_SCALAR_INT64);
    }
    if (!roles.direct_product_expression) {
        tqex_expression_instruction subtract {};
        subtract.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT;
        subtract.result_type = TQEX_EXPRESSION_SCALAR_INT64;
        subtract.input_index = -1;
        subtract.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(16, 2);
        instructions.push_back(subtract);
    }
    tqex_expression_instruction multiply {};
    multiply.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY;
    multiply.result_type = TQEX_EXPRESSION_SCALAR_INT64;
    multiply.input_index = -1;
    multiply.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(
        roles.direct_product_expression ? roles.direct_product_width : 18,
        roles.direct_product_expression ? roles.direct_product_scale : 4);
    instructions.push_back(multiply);
    if (roles.profit_expression) {
        AddStageExpressionColumn(instructions, supply_input,
                                 TQEX_EXPRESSION_SCALAR_INT64);
        AddStageExpressionColumn(instructions, quantity_input,
                                 TQEX_EXPRESSION_SCALAR_INT64);
        tqex_expression_instruction cost_multiply {};
        cost_multiply.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY;
        cost_multiply.result_type = TQEX_EXPRESSION_SCALAR_INT64;
        cost_multiply.input_index = -1;
        cost_multiply.int64_value =
            TQEX_EXPRESSION_DECIMAL_METADATA(18, 4);
        instructions.push_back(cost_multiply);
        tqex_expression_instruction profit_subtract {};
        profit_subtract.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT;
        profit_subtract.result_type = TQEX_EXPRESSION_SCALAR_INT64;
        profit_subtract.input_index = -1;
        profit_subtract.int64_value =
            TQEX_EXPRESSION_DECIMAL_METADATA(18, 4);
        instructions.push_back(profit_subtract);
    }
    const auto value_slot = add_slot(
        NativeStageSlotType(
            NativeStageLogicalType::DECIMAL,
            NativeStagePhysicalType::INT64, true,
            roles.direct_product_expression ? roles.direct_product_width : 18,
            roles.direct_product_expression ? roles.direct_product_scale : 4));
    AddStageExpressionOutput(value_runtime, value_slot, value_offset,
                             TQEX_EXPRESSION_SCALAR_INT64);
    NativeSlotId conditional_value_slot = NATIVE_STAGE_INVALID_ID;
    if (roles.ratio_expression) {
        const auto case_offset = NumericCast<int64_t>(instructions.size());
        AddStageExpressionColumn(instructions,
                                 input_position(case_bool_slot),
                                 TQEX_EXPRESSION_SCALAR_BOOL);
        AddStageExpressionColumn(instructions, price_input,
                                 TQEX_EXPRESSION_SCALAR_INT64);
        AddStageExpressionConstant(instructions,
                                   TQEX_EXPRESSION_SCALAR_INT64, 100);
        AddStageExpressionColumn(instructions, discount_input,
                                 TQEX_EXPRESSION_SCALAR_INT64);
        tqex_expression_instruction case_subtract {};
        case_subtract.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT;
        case_subtract.result_type = TQEX_EXPRESSION_SCALAR_INT64;
        case_subtract.input_index = -1;
        case_subtract.int64_value =
            TQEX_EXPRESSION_DECIMAL_METADATA(16, 2);
        instructions.push_back(case_subtract);
        tqex_expression_instruction case_multiply {};
        case_multiply.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY;
        case_multiply.result_type = TQEX_EXPRESSION_SCALAR_INT64;
        case_multiply.input_index = -1;
        case_multiply.int64_value =
            TQEX_EXPRESSION_DECIMAL_METADATA(18, 4);
        instructions.push_back(case_multiply);
        AddStageExpressionConstant(instructions,
                                   TQEX_EXPRESSION_SCALAR_INT64, 0);
        AddStageExpressionOp(instructions,
                             TQEX_EXPRESSION_OPCODE_CASE_WHEN,
                             TQEX_EXPRESSION_SCALAR_INT64);
        conditional_value_slot = add_slot(
            NativeStageSlotType(NativeStageLogicalType::DECIMAL,
                                NativeStagePhysicalType::INT64, true, 18,
                                4));
        AddStageExpressionOutput(value_runtime, conditional_value_slot,
                                 case_offset,
                                 TQEX_EXPRESSION_SCALAR_INT64);
    }
    const auto value_evaluate_spec = evaluate_specs.size();
    vector<NativeSlotId> evaluate_outputs = string_bool_outputs;
    evaluate_outputs.insert(evaluate_outputs.end(),
                            value_runtime.expression_output_slots.begin(),
                            value_runtime.expression_output_slots.end());
    evaluate_node_inputs = unique_slots(std::move(evaluate_node_inputs));
    evaluate_specs.emplace_back(
        evaluate_node_inputs, evaluate_outputs,
        value_runtime.intersect_selection
            ? value_runtime.predicate_slot
            : NATIVE_STAGE_INVALID_ID,
        value_runtime.intersect_selection,
        NumericCast<uint32_t>(instructions.size() +
                              value_runtime.string_bools.size()));
    nodes.emplace_back(
        value_stage, NativeStageKind::EVALUATE,
        vector<NativeStageId> {pipeline.node},
        vector<NativeStateId> {},
        evaluate_node_inputs, evaluate_outputs,
        NumericCast<uint32_t>(value_evaluate_spec));
    plan->stage_evaluate_runtime_specs.push_back(std::move(value_runtime));

    const auto group_state = next_state++;
    const auto aggregate_state = next_state++;
    const auto global_state = roles.dynamic_sum_having
                                  ? next_state++
                                  : NATIVE_STAGE_INVALID_ID;
    const auto group_id_slot = add_slot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    group_specs.emplace_back(
        group_state, group_slots, group_id_slot,
        roles.dynamic_sum_having ? 10ULL * 1024ULL * 1024ULL : 2048);
    const auto group_stage = next_stage++;
    nodes.emplace_back(
        group_stage, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {value_stage},
        vector<NativeStateId> {}, group_slots,
        vector<NativeSlotId> {group_id_slot}, 0);

    const auto revenue_slot = add_slot(
        NativeStageSlotType(NativeStageLogicalType::DECIMAL,
                            NativeStagePhysicalType::INT128_RESULT, true,
                            38,
                            roles.direct_product_expression
                                ? roles.direct_product_scale
                                : 4));
    NativeSlotId numerator_slot = revenue_slot;
    vector<NativeStageAggregateSpec> grouped_aggregates;
    vector<NativeSlotId> grouped_aggregate_outputs;
    vector<NativeSlotId> grouped_update_inputs {group_id_slot};
    if (roles.ratio_expression) {
        numerator_slot = add_slot(
            NativeStageSlotType(NativeStageLogicalType::DECIMAL,
                                NativeStagePhysicalType::INT128_RESULT, true,
                                38, 4));
        grouped_aggregates.emplace_back(NativeStageAggregateKind::SUM,
                                        conditional_value_slot,
                                        numerator_slot);
        grouped_aggregate_outputs.push_back(numerator_slot);
        grouped_update_inputs.push_back(conditional_value_slot);
    }
    grouped_aggregates.emplace_back(NativeStageAggregateKind::SUM,
                                    value_slot, revenue_slot);
    grouped_aggregate_outputs.push_back(revenue_slot);
    grouped_update_inputs.push_back(value_slot);
    update_specs.emplace_back(aggregate_state, group_state, group_id_slot,
                              std::move(grouped_aggregates));
    const auto update_stage = next_stage++;
    nodes.emplace_back(
        update_stage, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {group_stage},
        vector<NativeStateId> {group_state},
        grouped_update_inputs, grouped_aggregate_outputs, 0);

    if (roles.dynamic_sum_having) {
        const auto global_output = add_slot(
            NativeStageSlotType(NativeStageLogicalType::HUGEINT,
                                NativeStagePhysicalType::INT128_RESULT,
                                true));
        const auto global_spec_index = global_specs.size();
        global_specs.emplace_back(NativeStageAggregateKind::SUM,
                                  value_slot, global_output, 1.0,
                                  global_state);
        const auto global_stage = next_stage++;
        nodes.emplace_back(
            global_stage, NativeStageKind::GLOBAL_AGGREGATE,
            vector<NativeStageId> {value_stage},
            vector<NativeStateId> {}, vector<NativeSlotId> {value_slot},
            vector<NativeSlotId> {global_output},
            NumericCast<uint32_t>(global_spec_index));
    }

    const auto selected_slot = add_slot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    vector<NativeStageOrderKeySpec> final_order_keys;
    vector<NativeSlotId> final_order_inputs;
    for (idx_t index = 0; index < roles.order_sources.size(); ++index) {
        const auto source = roles.order_sources[index];
        const auto slot = source < group_slots.size()
                              ? group_slots[source]
                              : revenue_slot;
        final_order_keys.emplace_back(
            slot, roles.order_descending[index],
            roles.order_nulls_first[index]);
        final_order_inputs.push_back(slot);
    }
    order_specs.emplace_back(
        final_order_keys, selected_slot, -1, 0, true,
        roles.dynamic_sum_having ? 0 : UINT32_MAX,
        roles.dynamic_sum_having ? global_state : NATIVE_STAGE_INVALID_ID,
        roles.dynamic_sum_having ? roles.having_numerator : 0,
        roles.dynamic_sum_having ? roles.having_denominator : 1);
    const auto order_stage = next_stage++;
    nodes.emplace_back(
        order_stage, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {update_stage},
        roles.dynamic_sum_having
            ? vector<NativeStateId> {group_state, aggregate_state,
                                     global_state}
            : vector<NativeStateId> {group_state, aggregate_state},
        final_order_inputs,
        vector<NativeSlotId> {selected_slot}, 0);

    vector<NativeSlotId> final_inputs;
    vector<NativeSlotId> public_slots;
    vector<NativeFinalProjectRatioSpec> final_ratios;
    for (idx_t output = 0; output < roles.public_output_sources.size();
         ++output) {
        const auto source = roles.public_output_sources[output];
        if (roles.ratio_expression &&
            output == roles.ratio_public_output_index) {
            final_inputs.push_back(numerator_slot);
            public_slots.push_back(add_slot(
                NativeStageSlotType(NativeStageLogicalType::DOUBLE,
                                    NativeStagePhysicalType::FLOAT64,
                                    true)));
            final_ratios.emplace_back(
                NumericCast<uint32_t>(output), numerator_slot,
                revenue_slot);
        } else {
            final_inputs.push_back(source < group_slots.size()
                                       ? group_slots[source]
                                       : revenue_slot);
            public_slots.push_back(add_slot(
                source < group_slots.size()
                    ? StageMultiJoinSlotType(roles.group_types[source], true)
                    : NativeStageSlotType(
                          NativeStageLogicalType::DECIMAL,
                          NativeStagePhysicalType::INT128_RESULT, true, 38,
                          roles.direct_product_expression
                              ? roles.direct_product_scale
                              : 4)));
        }
    }
    project_specs.emplace_back(selected_slot, final_inputs, public_slots,
                               final_ratios);
    const auto project_stage = next_stage++;
    vector<NativeSlotId> project_inputs {selected_slot};
    project_inputs.insert(project_inputs.end(), final_inputs.begin(),
                          final_inputs.end());
    for (const auto &ratio : final_ratios) {
        if (std::find(project_inputs.begin(), project_inputs.end(),
                      ratio.denominator_slot) == project_inputs.end()) {
            project_inputs.push_back(ratio.denominator_slot);
        }
    }
    nodes.emplace_back(
        project_stage, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {order_stage},
        vector<NativeStateId> {}, project_inputs, public_slots, 0);

    NativeStageGraphBudget budget(
        64, 256, 32, 16ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        32ULL * (1024ULL * 1024ULL),
        roles.dynamic_sum_having ? 16ULL * 1024ULL * 1024ULL : 2048,
        2048,
        16ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scan_specs),
        std::move(evaluate_specs), std::move(build_specs),
        std::move(probe_specs), std::move(group_specs),
        std::move(update_specs), vector<NativeGroupLookupStageSpec> {},
        std::move(global_specs), std::move(order_specs),
        std::move(project_specs), project_stage, std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "multi-join revenue stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " +
                     std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }
    plan->stage_graph = std::move(graph);
    return plan;
}

bool IsStageMultiJoinRevenueCandidate(const LogicalOperator &root) {
    StageMultiJoinRevenueShape shape;
    string error;
    if (!TryParseStageMultiJoinRevenueShape(root, shape, error)) {
        const LogicalOperator *current = &root;
        if (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
            current->children.size() == 1) {
            current = current->children[0].get();
        }
        if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
            current->children.size() != 1) {
            return false;
        }
        current = current->children[0].get();
        while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               current->children.size() == 1) {
            current = current->children[0].get();
        }
        return current->type ==
                   LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
               current->Cast<LogicalAggregate>().groups.size() == 3 &&
               current->Cast<LogicalAggregate>().expressions.size() == 1;
    }
    if (
        shape.aggregate->groups.empty() ||
        shape.aggregate->groups.size() > 3 ||
        shape.aggregate->expressions.empty() ||
        shape.aggregate->expressions.size() > 2) {
        return false;
    }
    if (shape.aggregate->groups.size() >= 2 ||
        shape.aggregate->expressions.size() == 2) {
        return true;
    }
    StageMultiJoinRevenueRoles roles;
    return TryParseStageMultiJoinRevenueRoles(root, shape, roles, error);
}

NativePlanCandidate LowerStageMultiJoinRevenue(
    const LogicalOperator &root) {
    StageMultiJoinRevenueShape shape;
    string error;
    if (!TryParseStageMultiJoinRevenueShape(root, shape, error)) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/JOIN/stage_graph");
    }
    StageMultiJoinRevenueRoles roles;
    if (!TryParseStageMultiJoinRevenueRoles(root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/JOIN/stage_graph");
    }
    auto plan = BuildStageMultiJoinRevenuePlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless multi-join revenue aggregation lowered to a validated native stage graph",
        "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/JOIN/stage_graph");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
