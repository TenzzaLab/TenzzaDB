// SPDX-License-Identifier: Apache-2.0
// Stage-graph grouped semi-join Top-N and nested count left-join lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

struct StageGroupedSemiTopNShape {
    StageMultiJoinRevenueShape outer;
    const LogicalTopN *top_n = nullptr;
    const LogicalProjection *public_projection = nullptr;
    const LogicalComparisonJoin *semi_join = nullptr;
    idx_t semi_leaf_index = 0;
    const LogicalOperator *semi_probe_source = nullptr;
    const LogicalGet *semi_probe_get = nullptr;
    const LogicalOperator *subquery_source = nullptr;
    const LogicalProjection *subquery_projection = nullptr;
    const LogicalFilter *subquery_filter = nullptr;
    const LogicalAggregate *subquery_aggregate = nullptr;
    const LogicalOperator *subquery_input = nullptr;
    const LogicalGet *subquery_get = nullptr;
};

struct StageGroupedSemiTopNRoles {
    vector<StageMultiJoinColumn> groups;
    vector<LogicalType> group_types;
    StageMultiJoinColumn value;
    LogicalType value_type;
    LogicalType result_type;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    vector<idx_t> order_sources;
    vector<bool> order_descending;
    vector<bool> order_nulls_first;
    int64_t limit = 0;
    uint64_t offset = 0;
    idx_t semi_probe_key = 0;
    idx_t subquery_key = 0;
    idx_t subquery_value = 0;
    uint64_t threshold_lower = 0;
    int64_t threshold_upper = 0;
};

bool StageGroupedSemiOnlyOptionalFilters(const LogicalGet &get,
                                         string &error) {
    for (const auto &entry : get.table_filters.filters) {
        if (entry.second->filter_type != TableFilterType::OPTIONAL_FILTER) {
            error = "grouped SEMI TOP_N base scans do not admit pushed semantic filters";
            return false;
        }
    }
    return true;
}

bool TryStageGroupedSemiScanColumn(const Expression &expression,
                                   const LogicalOperator &source,
                                   const LogicalGet &get,
                                   idx_t &scan_index, string &error) {
    const auto *stripped = StripInternalGroupedKeyWrappers(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "grouped SEMI TOP_N requires a direct scan column";
        return false;
    }
    auto &reference = stripped->Cast<BoundColumnRefExpression>();
    if (reference.depth != 0 ||
        (!TryResolveGroupedScanBinding(source, reference, get, scan_index,
                                       error) &&
         !TryResolveGroupedScanBinding(get, reference, get, scan_index,
                                       error))) {
        error = "grouped SEMI TOP_N column is outside its base scan";
        return false;
    }
    return true;
}

bool TryStageGroupedSemiThreshold(const Expression &expression,
                                  const LogicalType &input_type,
                                  uint64_t &lower, int64_t &upper,
                                  string &error) {
    const auto *stripped = StripNativeCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_CONSTANT) {
        error = "grouped SEMI TOP_N HAVING threshold must fold to a constant";
        return false;
    }
    auto &constant = stripped->Cast<BoundConstantExpression>().value;
    if (constant.IsNull()) {
        error = "grouped SEMI TOP_N HAVING threshold cannot be NULL";
        return false;
    }
    int64_t raw = 0;
    try {
        auto normalized = constant.DefaultCastAs(input_type);
        switch (input_type.id()) {
        case LogicalTypeId::INTEGER:
            raw = normalized.GetValue<int32_t>();
            break;
        case LogicalTypeId::BIGINT:
            raw = normalized.GetValue<int64_t>();
            break;
        case LogicalTypeId::DECIMAL:
            if (input_type.InternalType() != PhysicalType::INT64) {
                error = "grouped SEMI TOP_N DECIMAL threshold requires an INT64 carrier";
                return false;
            }
            raw = normalized.GetValueUnsafe<int64_t>();
            break;
        default:
            error = "grouped SEMI TOP_N threshold type is not resident-compatible";
            return false;
        }
    } catch (const std::exception &exception) {
        error = "grouped SEMI TOP_N threshold cannot be represented exactly: " +
                string(exception.what());
        return false;
    }
    lower = static_cast<uint64_t>(raw);
    upper = raw < 0 ? -1 : 0;
    return true;
}

bool TryResolveStageGroupedSemiAggregateOutput(
    const Expression &expression, const LogicalOperator &source,
    const LogicalAggregate &aggregate, idx_t &output_index,
    string &error) {
    const auto *stripped = StripInternalGroupedKeyWrappers(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "grouped SEMI TOP_N output must be a direct grouped reference";
        return false;
    }
    auto &reference = stripped->Cast<BoundColumnRefExpression>();
    if (reference.depth != 0) {
        error = "grouped SEMI TOP_N output contains a correlated reference";
        return false;
    }
    auto binding = reference.binding;
    const LogicalOperator *current = &source;
    while (current != &aggregate) {
        if (current->children.size() != 1) {
            error = "grouped SEMI TOP_N output wrapper is not unary";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_FILTER ||
            current->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            current = current->children[0].get();
            continue;
        }
        if (current->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            error = "grouped SEMI TOP_N output contains an unsupported wrapper";
            return false;
        }
        auto &projection = current->Cast<LogicalProjection>();
        if (binding.table_index != projection.table_index ||
            binding.column_index >= projection.expressions.size()) {
            // DuckDB filters retain their child's bindings. Internal
            // compression projections can therefore already expose a binding
            // owned below this wrapper.
            current = current->children[0].get();
            continue;
        }
        const auto *mapped = StripInternalGroupedKeyWrappers(
            projection.expressions[binding.column_index].get());
        if (!mapped || mapped->GetExpressionClass() !=
                           ExpressionClass::BOUND_COLUMN_REF) {
            error = "grouped SEMI TOP_N output projection is not direct";
            return false;
        }
        auto &mapped_reference = mapped->Cast<BoundColumnRefExpression>();
        if (mapped_reference.depth != 0) {
            error = "grouped SEMI TOP_N output projection is correlated";
            return false;
        }
        binding = mapped_reference.binding;
        current = current->children[0].get();
    }
    auto bindings = const_cast<LogicalAggregate &>(aggregate)
                        .GetColumnBindings();
    for (idx_t index = 0; index < bindings.size(); ++index) {
        if (bindings[index] == binding) {
            output_index = index;
            return true;
        }
    }
    error = "grouped SEMI TOP_N output does not resolve to its aggregate";
    return false;
}

bool TryParseStageGroupedSemiSubquery(
    const LogicalOperator &source, StageGroupedSemiTopNShape &shape,
    StageGroupedSemiTopNRoles &roles, string &error) {
    if (shape.semi_join) {
        error = "grouped SEMI TOP_N requires exactly one SEMI subtree";
        return false;
    }
    if (source.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        source.children.size() != 2) {
        error = "grouped SEMI TOP_N SEMI subtree is malformed";
        return false;
    }
    auto &semi = source.Cast<LogicalComparisonJoin>();
    if (semi.join_type != JoinType::SEMI || semi.predicate ||
        semi.conditions.size() != 1 ||
        semi.conditions[0].comparison != ExpressionType::COMPARE_EQUAL) {
        error = "grouped SEMI TOP_N requires one predicate-free SEMI equality";
        return false;
    }
    shape.semi_join = &semi;
    shape.semi_probe_source = source.children[0].get();
    shape.semi_probe_get =
        FindStageUnaryBaseGet(*shape.semi_probe_source, nullptr);
    if (!shape.semi_probe_get ||
        !ValidateStageGroupedScan(*shape.semi_probe_get, error) ||
        !StageGroupedSemiOnlyOptionalFilters(*shape.semi_probe_get, error)) {
        if (error.empty()) {
            error = "grouped SEMI TOP_N probe must be one base scan";
        }
        return false;
    }

    shape.subquery_source = source.children[1].get();
    const LogicalOperator *current = shape.subquery_source;
    if (current->type != LogicalOperatorType::LOGICAL_PROJECTION ||
        current->children.size() != 1) {
        error = "grouped SEMI TOP_N subquery requires a key projection";
        return false;
    }
    shape.subquery_projection = &current->Cast<LogicalProjection>();
    current = current->children[0].get();
    if (shape.subquery_projection->expressions.size() != 1 ||
        current->type != LogicalOperatorType::LOGICAL_FILTER ||
        current->children.size() != 1 || current->expressions.size() != 1) {
        error = "grouped SEMI TOP_N subquery requires one HAVING predicate";
        return false;
    }
    shape.subquery_filter = &current->Cast<LogicalFilter>();
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "grouped SEMI TOP_N HAVING projection is malformed";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "grouped SEMI TOP_N subquery requires one grouped aggregate; found " +
                LogicalOperatorToString(current->type) + " with " +
                std::to_string(current->children.size()) + " children";
        return false;
    }
    shape.subquery_aggregate = &current->Cast<LogicalAggregate>();
    shape.subquery_input = current->children[0].get();
    shape.subquery_get =
        FindStageUnaryBaseGet(*shape.subquery_input, nullptr);
    if (!shape.subquery_get ||
        !ValidateStageGroupedScan(*shape.subquery_get, error) ||
        !StageGroupedSemiOnlyOptionalFilters(*shape.subquery_get, error) ||
        shape.subquery_aggregate->groups.size() != 1 ||
        shape.subquery_aggregate->expressions.size() != 1) {
        if (error.empty()) {
            error = "grouped SEMI TOP_N grouped input must be one base scan";
        }
        return false;
    }

    if (!TryStageGroupedSemiScanColumn(
            *shape.subquery_aggregate->groups[0], *shape.subquery_input,
            *shape.subquery_get, roles.subquery_key, error)) {
        return false;
    }
    auto &aggregate_expression =
        *shape.subquery_aggregate->expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "grouped SEMI TOP_N subquery SUM is not bound";
        return false;
    }
    auto &sum = aggregate_expression.Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        !TryStageGroupedSemiScanColumn(
            *sum.children[0], *shape.subquery_input,
            *shape.subquery_get, roles.subquery_value, error)) {
        if (error.empty()) {
            error = "grouped SEMI TOP_N subquery requires one plain SUM";
        }
        return false;
    }
    const auto &subquery_value_type =
        NativeScanColumnType(*shape.subquery_get, roles.subquery_value);
    if ((subquery_value_type.id() != LogicalTypeId::INTEGER &&
         subquery_value_type.id() != LogicalTypeId::BIGINT &&
         subquery_value_type.id() != LogicalTypeId::DECIMAL) ||
        (subquery_value_type.id() == LogicalTypeId::DECIMAL &&
         subquery_value_type.InternalType() != PhysicalType::INT64)) {
        error = "grouped SEMI TOP_N subquery SUM input must use an integer or INT64 DECIMAL carrier";
        return false;
    }

    auto &having_expression = *shape.subquery_filter->expressions[0];
    if (having_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON) {
        error = "grouped SEMI TOP_N HAVING must be a comparison";
        return false;
    }
    auto &having = having_expression.Cast<BoundComparisonExpression>();
    const Expression *aggregate_side = having.left.get();
    const Expression *constant_side = having.right.get();
    auto comparison = having.GetExpressionType();
    if (comparison == ExpressionType::COMPARE_LESSTHAN) {
        std::swap(aggregate_side, constant_side);
        comparison = ExpressionType::COMPARE_GREATERTHAN;
    }
    idx_t having_source = 0;
    if (comparison != ExpressionType::COMPARE_GREATERTHAN ||
        !TryResolveStageGroupedSemiAggregateOutput(
            *aggregate_side, *shape.subquery_filter->children[0],
            *shape.subquery_aggregate, having_source, error) ||
        having_source != 1 ||
        !TryStageGroupedSemiThreshold(
            *constant_side, subquery_value_type,
            roles.threshold_lower, roles.threshold_upper, error)) {
        if (error.empty()) {
            error = "grouped SEMI TOP_N HAVING must be SUM(value) > constant";
        }
        return false;
    }

    idx_t projected_source = 0;
    if (!TryResolveStageGroupedSemiAggregateOutput(
            *shape.subquery_projection->expressions[0],
            *shape.subquery_projection->children[0],
            *shape.subquery_aggregate, projected_source, error) ||
        projected_source != 0) {
        error = "grouped SEMI TOP_N subquery must project its sole group key";
        return false;
    }

    auto &join_condition = semi.conditions[0];
    idx_t left_scan = 0;
    idx_t right_source = 0;
    bool normal =
        TryStageGroupedSemiScanColumn(
            *join_condition.left, *shape.semi_probe_source,
            *shape.semi_probe_get, left_scan, error) &&
        TryResolveStageGroupedSemiAggregateOutput(
            *join_condition.right, *shape.subquery_source,
            *shape.subquery_aggregate, right_source, error);
    if (!normal) {
        error.clear();
        normal =
            TryStageGroupedSemiScanColumn(
                *join_condition.right, *shape.semi_probe_source,
                *shape.semi_probe_get, left_scan, error) &&
            TryResolveStageGroupedSemiAggregateOutput(
                *join_condition.left, *shape.subquery_source,
                *shape.subquery_aggregate, right_source, error);
    }
    if (!normal || right_source != 0) {
        error = "grouped SEMI TOP_N equality must connect the probe and grouped keys";
        return false;
    }
    roles.semi_probe_key = left_scan;
    const auto &probe_type =
        NativeScanColumnType(*shape.semi_probe_get, roles.semi_probe_key);
    const auto &group_type =
        NativeScanColumnType(*shape.subquery_get, roles.subquery_key);
    if (probe_type != group_type ||
        (probe_type.id() != LogicalTypeId::INTEGER &&
         probe_type.id() != LogicalTypeId::BIGINT)) {
        error = "grouped SEMI TOP_N equality keys must be matching INTEGER or BIGINT columns";
        return false;
    }
    return true;
}

bool CollectStageGroupedSemiTopNTree(
    const LogicalOperator *source, StageGroupedSemiTopNShape &shape,
    StageGroupedSemiTopNRoles &roles,
    unique_ptr<StageMultiJoinRevenueShape::Node> &result, string &error) {
    const LogicalOperator *current = source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "grouped SEMI TOP_N join wrapper is malformed";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type == LogicalOperatorType::LOGICAL_GET) {
        auto get = &current->Cast<LogicalGet>();
        if (!ValidateStageGroupedScan(*get, error) ||
            !StageGroupedSemiOnlyOptionalFilters(*get, error)) {
            return false;
        }
        StageMultiJoinRevenueShape::Leaf leaf;
        leaf.source = source;
        leaf.get = get;
        shape.outer.leaves.push_back(leaf);
        auto node = make_uniq<StageMultiJoinRevenueShape::Node>();
        node->leaf = true;
        node->leaf_index = shape.outer.leaves.size() - 1;
        node->leaf_indices.push_back(node->leaf_index);
        result = std::move(node);
        return true;
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "grouped SEMI TOP_N tree must contain INNER joins, one SEMI, and base scans";
        return false;
    }
    auto &join = current->Cast<LogicalComparisonJoin>();
    if (join.join_type == JoinType::SEMI) {
        if (!TryParseStageGroupedSemiSubquery(*current, shape, roles,
                                              error)) {
            return false;
        }
        StageMultiJoinRevenueShape::Leaf leaf;
        leaf.source = source;
        leaf.get = shape.semi_probe_get;
        shape.outer.leaves.push_back(leaf);
        shape.semi_leaf_index = shape.outer.leaves.size() - 1;
        auto node = make_uniq<StageMultiJoinRevenueShape::Node>();
        node->leaf = true;
        node->leaf_index = shape.semi_leaf_index;
        node->leaf_indices.push_back(node->leaf_index);
        result = std::move(node);
        return true;
    }
    if (join.join_type != JoinType::INNER || join.predicate ||
        join.conditions.empty() || join.conditions.size() > 8) {
        error = "grouped SEMI TOP_N outer tree requires predicate-free INNER equi-joins";
        return false;
    }
    auto node = make_uniq<StageMultiJoinRevenueShape::Node>();
    node->join = &join;
    if (!CollectStageGroupedSemiTopNTree(
            join.children[0].get(), shape, roles, node->left, error) ||
        !CollectStageGroupedSemiTopNTree(
            join.children[1].get(), shape, roles, node->right, error)) {
        return false;
    }
    // Keep the selective SEMI-filtered subtree on the right (HASH_BUILD) side
    // so large probe scans stream against the compact filtered build table.
    if (StageMultiNodeContainsLeaf(*node->left,
                                   shape.semi_leaf_index)) {
        std::swap(node->left, node->right);
    }
    node->leaf_indices = node->left->leaf_indices;
    node->leaf_indices.insert(node->leaf_indices.end(),
                              node->right->leaf_indices.begin(),
                              node->right->leaf_indices.end());
    result = std::move(node);
    return true;
}

bool TryParseStageGroupedSemiTopN(
    const LogicalOperator &root, StageGroupedSemiTopNShape &shape,
    StageGroupedSemiTopNRoles &roles, string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_TOP_N ||
        root.children.size() != 1) {
        error = "grouped SEMI TOP_N requires a unary TOP_N root";
        return false;
    }
    shape.top_n = &root.Cast<LogicalTopN>();
    if (shape.top_n->orders.size() != 2 || shape.top_n->limit == 0 ||
        shape.top_n->limit > 2048 || shape.top_n->offset != 0) {
        error = "grouped SEMI TOP_N requires two keys, LIMIT 1..2048, and OFFSET 0";
        return false;
    }
    const LogicalOperator *current = root.children[0].get();
    if (current->type != LogicalOperatorType::LOGICAL_PROJECTION ||
        current->children.size() != 1) {
        error = "grouped SEMI TOP_N requires a public projection";
        return false;
    }
    shape.public_projection = &current->Cast<LogicalProjection>();
    shape.outer.post_aggregate_projections.push_back(
        shape.public_projection);
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "grouped SEMI TOP_N output projection is malformed";
            return false;
        }
        shape.outer.post_aggregate_projections.push_back(
            &current->Cast<LogicalProjection>());
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "grouped SEMI TOP_N requires one grouped aggregate";
        return false;
    }
    shape.outer.aggregate = &current->Cast<LogicalAggregate>();
    shape.outer.aggregate_input = current->children[0].get();
    shape.outer.join_source = shape.outer.aggregate_input;
    if (shape.outer.aggregate->groups.size() != 5 ||
        shape.outer.aggregate->expressions.size() != 1 ||
        !CollectStageGroupedSemiTopNTree(
            shape.outer.aggregate_input, shape, roles,
            shape.outer.root, error) ||
        shape.outer.leaves.size() < 2 || shape.outer.leaves.size() > 8 ||
        !shape.semi_join ||
        !ParseStageMultiJoinConditions(*shape.outer.root, shape.outer,
                                       error)) {
        if (error.empty()) {
            error = "grouped SEMI TOP_N requires five groups over a bounded multi-join tree";
        }
        return false;
    }

    for (auto &group_expression : shape.outer.aggregate->groups) {
        StageMultiJoinColumn group;
        if (!TryResolveStageMultiJoinAggregateColumn(
                *group_expression, shape.outer, group, error)) {
            return false;
        }
        const auto type = NativeScanColumnType(
            *shape.outer.leaves[group.leaf_index].get, group.scan_index);
        try {
            StageMultiJoinSlotType(type, true);
        } catch (const std::exception &) {
            error = "grouped SEMI TOP_N group key type is not resident-compatible: " +
                    type.ToString();
            return false;
        }
        roles.groups.push_back(group);
        roles.group_types.push_back(type);
    }
    auto &aggregate_expression =
        *shape.outer.aggregate->expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "grouped SEMI TOP_N final SUM is not bound";
        return false;
    }
    auto &sum = aggregate_expression.Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        !TryResolveStageMultiJoinAggregateColumn(
            *sum.children[0], shape.outer, roles.value, error)) {
        if (error.empty()) {
            error = "grouped SEMI TOP_N requires one plain direct-column SUM";
        }
        return false;
    }
    roles.value_type = NativeScanColumnType(
        *shape.outer.leaves[roles.value.leaf_index].get,
        roles.value.scan_index);
    roles.result_type = sum.return_type;
    const bool integer_sum =
        (roles.value_type.id() == LogicalTypeId::INTEGER ||
         roles.value_type.id() == LogicalTypeId::BIGINT) &&
        roles.result_type.id() == LogicalTypeId::HUGEINT;
    const bool decimal_sum =
        roles.value_type.id() == LogicalTypeId::DECIMAL &&
        roles.value_type.InternalType() == PhysicalType::INT64 &&
        roles.result_type.id() == LogicalTypeId::DECIMAL &&
        roles.result_type.InternalType() == PhysicalType::INT128 &&
        DecimalType::GetScale(roles.value_type) ==
            DecimalType::GetScale(roles.result_type);
    if (!integer_sum && !decimal_sum) {
        error = "grouped SEMI TOP_N final SUM requires integer or INT64 DECIMAL input and INT128 result";
        return false;
    }

    for (auto &expression : shape.public_projection->expressions) {
        idx_t source = 0;
        if (!TryResolveStageAggregateOutput(
                *expression, *shape.public_projection->children[0],
                *shape.outer.aggregate, source, error)) {
            return false;
        }
        roles.public_output_sources.push_back(source);
        roles.public_output_types.push_back(expression->return_type);
    }
    auto sorted_sources = roles.public_output_sources;
    std::sort(sorted_sources.begin(), sorted_sources.end());
    if (sorted_sources != vector<idx_t>({0, 1, 2, 3, 4, 5}) ||
        roles.public_output_types.size() != 6) {
        error = "grouped SEMI TOP_N public output must contain five keys and SUM exactly once";
        return false;
    }
    for (idx_t output = 0; output < roles.public_output_sources.size();
         ++output) {
        const auto source = roles.public_output_sources[output];
        const auto &expected =
            source < roles.group_types.size()
                ? roles.group_types[source]
                : roles.result_type;
        if (roles.public_output_types[output] != expected) {
            error = "grouped SEMI TOP_N public output type differs from its grouped source";
            return false;
        }
    }
    for (auto &order : shape.top_n->orders) {
        idx_t source = 0;
        if ((order.type != OrderType::ASCENDING &&
             order.type != OrderType::DESCENDING) ||
            !TryResolveStageAggregateOutput(
                *order.expression, *shape.top_n->children[0],
                *shape.outer.aggregate, source, error) ||
            source >= roles.groups.size()) {
            error = "grouped SEMI TOP_N ordering must use two direct group keys";
            return false;
        }
        roles.order_sources.push_back(source);
        roles.order_descending.push_back(order.type ==
                                         OrderType::DESCENDING);
        roles.order_nulls_first.push_back(
            order.null_order == OrderByNullType::NULLS_FIRST);
    }
    if (roles.order_sources[0] == roles.order_sources[1]) {
        error = "grouped SEMI TOP_N ordering keys must be distinct";
        return false;
    }
    roles.limit = NumericCast<int64_t>(shape.top_n->limit);
    roles.offset = shape.top_n->offset;
    return true;
}

} // namespace

NativeStageSlotType StageGroupedSemiResultSlotType(
    const LogicalType &type) {
    if (type.id() == LogicalTypeId::HUGEINT) {
        return NativeStageSlotType(NativeStageLogicalType::HUGEINT,
                                   NativeStagePhysicalType::INT128_RESULT,
                                   true);
    }
    if (type.id() == LogicalTypeId::DECIMAL &&
        type.InternalType() == PhysicalType::INT128) {
        return NativeStageSlotType(
            NativeStageLogicalType::DECIMAL,
            NativeStagePhysicalType::INT128_RESULT, true,
            DecimalType::GetWidth(type), DecimalType::GetScale(type));
    }
    throw InternalException(
        "grouped SEMI TOP_N result type was not validated");
}

namespace {

unique_ptr<NativePlan> BuildStageGroupedSemiTopNPlan(
    const StageGroupedSemiTopNShape &shape,
    const StageGroupedSemiTopNRoles &roles, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;
    plan->stage_requires_batch_bool_selection = true;

    vector<NativeTypedSlot> slots;
    vector<NativeStageNode> nodes;
    vector<NativeScanStageSpec> scans;
    vector<NativeHashBuildStageSpec> builds;
    vector<NativeHashProbeStageSpec> probes;
    vector<NativeGroupEncodeStageSpec> groups;
    vector<NativeGroupUpdateStageSpec> updates;
    vector<NativeGroupLookupStageSpec> lookups;
    vector<NativeFinalOrderStageSpec> orders;
    vector<NativeFinalProjectStageSpec> projects;
    NativeSlotId next_slot = 0;
    NativeStageId next_stage = 0;
    NativeStateId next_state = 0;

    const auto add_slot = [&](const NativeStageSlotType &type) {
        const auto slot = next_slot++;
        slots.emplace_back(slot, type);
        return slot;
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

    const auto lookup_group_state = next_state++;
    const auto lookup_aggregate_state = next_state++;
    const auto lookup_key_slot = add_slot(StageMultiJoinSlotType(
        NativeScanColumnType(*shape.subquery_get, roles.subquery_key), true));
    const auto lookup_value_slot = add_slot(StageMultiJoinSlotType(
        NativeScanColumnType(*shape.subquery_get, roles.subquery_value), true));
    const auto lookup_group_id_slot = add_slot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    const auto lookup_sum_slot = add_slot(StageGroupedSemiResultSlotType(
        shape.subquery_aggregate->expressions[0]->return_type));
    const auto lookup_scan_spec = scans.size();
    scans.emplace_back(NumericCast<uint32_t>(lookup_scan_spec),
                       vector<NativeSlotId> {lookup_key_slot,
                                             lookup_value_slot},
                       256ULL * 1024ULL,
                       64ULL * 1024ULL * 1024ULL);
    const auto lookup_scan_stage = next_stage++;
    nodes.emplace_back(
        lookup_scan_stage, NativeStageKind::SCAN,
        vector<NativeStageId> {}, vector<NativeStateId> {},
        vector<NativeSlotId> {},
        vector<NativeSlotId> {lookup_key_slot, lookup_value_slot},
        NumericCast<uint32_t>(lookup_scan_spec));
    NativeStageScanRuntimeSpec lookup_scan_runtime;
    lookup_scan_runtime.stage_id = lookup_scan_stage;
    lookup_scan_runtime.scan = CopyStageGroupedScan(*shape.subquery_get);
    lookup_scan_runtime.output_slots = {lookup_key_slot,
                                        lookup_value_slot};
    lookup_scan_runtime.output_sources = {roles.subquery_key,
                                          roles.subquery_value};
    plan->stage_scan_runtime_specs.push_back(
        std::move(lookup_scan_runtime));
    groups.emplace_back(lookup_group_state,
                        vector<NativeSlotId> {lookup_key_slot},
                        lookup_group_id_slot, 16ULL * 1024ULL * 1024ULL);
    const auto lookup_group_stage = next_stage++;
    nodes.emplace_back(
        lookup_group_stage, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {lookup_scan_stage},
        vector<NativeStateId> {},
        vector<NativeSlotId> {lookup_key_slot},
        vector<NativeSlotId> {lookup_group_id_slot},
        NumericCast<uint32_t>(groups.size() - 1));
    updates.emplace_back(
        lookup_aggregate_state, lookup_group_state,
        lookup_group_id_slot,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::SUM, lookup_value_slot,
            lookup_sum_slot)});
    const auto lookup_update_stage = next_stage++;
    nodes.emplace_back(
        lookup_update_stage, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {lookup_group_stage},
        vector<NativeStateId> {lookup_group_state},
        vector<NativeSlotId> {lookup_group_id_slot, lookup_value_slot},
        vector<NativeSlotId> {lookup_sum_slot},
        NumericCast<uint32_t>(updates.size() - 1));

    std::function<StageMultiJoinPipeline(
        const StageMultiJoinRevenueShape::Node &,
        const vector<StageMultiJoinColumn> &)> build_pipeline;
    build_pipeline = [&](const StageMultiJoinRevenueShape::Node &node,
                         const vector<StageMultiJoinColumn> &needed_above) {
        if (node.leaf) {
            auto needed = needed_above;
            if (node.leaf_index == shape.semi_leaf_index) {
                StageMultiJoinAddUnique(
                    needed, StageMultiJoinColumn {
                                node.leaf_index, roles.semi_probe_key});
            }
            StageMultiJoinPipeline pipeline;
            vector<NativeSlotId> scan_slots;
            vector<idx_t> scan_sources;
            for (const auto &column : needed) {
                const auto slot = add_slot(StageMultiJoinSlotType(
                    NativeScanColumnType(
                        *shape.outer.leaves[node.leaf_index].get,
                        column.scan_index),
                    true));
                pipeline.bindings.emplace_back(column, slot);
                scan_slots.push_back(slot);
                scan_sources.push_back(column.scan_index);
            }
            const auto scan_spec = scans.size();
            scans.emplace_back(NumericCast<uint32_t>(scan_spec),
                               scan_slots, 256ULL * 1024ULL,
                               64ULL * 1024ULL * 1024ULL);
            const auto scan_stage = next_stage++;
            nodes.emplace_back(
                scan_stage, NativeStageKind::SCAN,
                vector<NativeStageId> {}, vector<NativeStateId> {},
                vector<NativeSlotId> {}, scan_slots,
                NumericCast<uint32_t>(scan_spec));
            NativeStageScanRuntimeSpec runtime;
            runtime.stage_id = scan_stage;
            runtime.scan = CopyStageGroupedScan(
                *shape.outer.leaves[node.leaf_index].get);
            runtime.output_slots = scan_slots;
            runtime.output_sources = scan_sources;
            plan->stage_scan_runtime_specs.push_back(std::move(runtime));
            pipeline.node = scan_stage;

            if (node.leaf_index == shape.semi_leaf_index) {
                const auto dense_slot = add_slot(
                    NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                        NativeStagePhysicalType::INT64,
                                        true));
                const auto predicate_slot = add_slot(
                    NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                                        NativeStagePhysicalType::BOOL,
                                        true));
                const auto lookup_spec = lookups.size();
                lookups.emplace_back(
                    lookup_group_state, lookup_aggregate_state,
                    RequireStageMultiJoinSlot(
                        pipeline, StageMultiJoinColumn {
                                      node.leaf_index,
                                      roles.semi_probe_key}),
                    dense_slot, vector<uint32_t> {},
                    vector<NativeSlotId> {},
                    vector<NativeGroupLookupSumPredicateSpec> {
                        NativeGroupLookupSumPredicateSpec(
                            0, roles.threshold_lower,
                            roles.threshold_upper, predicate_slot)},
                    true);
                const auto lookup_stage = next_stage++;
                nodes.emplace_back(
                    lookup_stage, NativeStageKind::GROUP_LOOKUP,
                    vector<NativeStageId> {scan_stage},
                    vector<NativeStateId> {lookup_group_state,
                                           lookup_aggregate_state},
                    vector<NativeSlotId> {RequireStageMultiJoinSlot(
                        pipeline, StageMultiJoinColumn {
                                      node.leaf_index,
                                      roles.semi_probe_key})},
                    vector<NativeSlotId> {dense_slot, predicate_slot},
                    NumericCast<uint32_t>(lookup_spec));
                pipeline.node = lookup_stage;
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
                    "grouped SEMI TOP_N live column is outside its join subtree");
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
        vector<StageMultiJoinColumn> build_payload_columns;
        vector<NativeSlotId> build_payload;
        for (const auto &column : needed_above) {
            if (StageMultiNodeContainsLeaf(*node.right,
                                           column.leaf_index)) {
                build_payload_columns.push_back(column);
                build_payload.push_back(
                    RequireStageMultiJoinSlot(build, column));
            }
        }
        if (build_payload.size() > 8) {
            throw InvalidInputException(
                "grouped SEMI TOP_N build payload exceeds eight columns");
        }
        const auto join_state = next_state++;
        const auto build_spec = builds.size();
        builds.emplace_back(join_state, NativeStageJoinKind::INNER,
                            true, build_keys, build_payload, 1024,
                            32ULL * 1024ULL * 1024ULL);
        const auto build_stage = next_stage++;
        auto build_inputs = build_keys;
        build_inputs.insert(build_inputs.end(), build_payload.begin(),
                            build_payload.end());
        nodes.emplace_back(
            build_stage, NativeStageKind::HASH_BUILD,
            vector<NativeStageId> {build.node},
            vector<NativeStateId> {},
            unique_slots(std::move(build_inputs)),
            vector<NativeSlotId> {},
            NumericCast<uint32_t>(build_spec));

        auto probe = build_pipeline(*node.left, left_needed);
        vector<NativeSlotId> probe_keys;
        for (const auto &condition : node.conditions) {
            probe_keys.push_back(
                RequireStageMultiJoinSlot(probe, condition.first));
        }
        vector<StageMultiJoinColumn> probe_payload_columns;
        vector<NativeSlotId> probe_payload;
        for (const auto &column : needed_above) {
            if (StageMultiNodeContainsLeaf(*node.left,
                                           column.leaf_index)) {
                probe_payload_columns.push_back(column);
                probe_payload.push_back(
                    RequireStageMultiJoinSlot(probe, column));
            }
        }
        if (probe_payload.size() > 8) {
            throw InvalidInputException(
                "grouped SEMI TOP_N probe payload exceeds eight columns");
        }
        StageMultiJoinPipeline result;
        vector<NativeSlotId> output_slots;
        for (const auto &column : probe_payload_columns) {
            const auto slot = add_slot(StageMultiJoinSlotType(
                NativeScanColumnType(
                    *shape.outer.leaves[column.leaf_index].get,
                    column.scan_index),
                true));
            output_slots.push_back(slot);
            result.bindings.emplace_back(column, slot);
        }
        for (const auto &column : build_payload_columns) {
            const auto slot = add_slot(StageMultiJoinSlotType(
                NativeScanColumnType(
                    *shape.outer.leaves[column.leaf_index].get,
                    column.scan_index),
                true));
            output_slots.push_back(slot);
            result.bindings.emplace_back(column, slot);
        }
        const auto probe_spec = probes.size();
        probes.emplace_back(join_state, probe_keys, probe_payload,
                            build_payload, output_slots);
        const auto probe_stage = next_stage++;
        auto probe_inputs = probe_keys;
        probe_inputs.insert(probe_inputs.end(), probe_payload.begin(),
                            probe_payload.end());
        nodes.emplace_back(
            probe_stage, NativeStageKind::HASH_PROBE,
            vector<NativeStageId> {probe.node},
            vector<NativeStateId> {join_state},
            unique_slots(std::move(probe_inputs)), output_slots,
            NumericCast<uint32_t>(probe_spec));
        result.node = probe_stage;
        return result;
    };

    auto final_columns = roles.groups;
    StageMultiJoinAddUnique(final_columns, roles.value);
    auto pipeline = build_pipeline(*shape.outer.root, final_columns);
    vector<NativeSlotId> group_slots;
    for (const auto &group : roles.groups) {
        group_slots.push_back(RequireStageMultiJoinSlot(pipeline, group));
    }
    const auto value_slot = RequireStageMultiJoinSlot(pipeline, roles.value);
    const auto final_group_state = next_state++;
    const auto final_aggregate_state = next_state++;
    const auto final_group_id_slot = add_slot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    const auto final_group_spec = groups.size();
    groups.emplace_back(final_group_state, group_slots,
                        final_group_id_slot, 16ULL * 1024ULL * 1024ULL);
    const auto final_group_stage = next_stage++;
    nodes.emplace_back(
        final_group_stage, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {pipeline.node},
        vector<NativeStateId> {}, group_slots,
        vector<NativeSlotId> {final_group_id_slot},
        NumericCast<uint32_t>(final_group_spec));
    const auto final_sum_slot = add_slot(
        StageGroupedSemiResultSlotType(roles.result_type));
    vector<NativeStageAggregateSpec> final_aggregates;
    final_aggregates.emplace_back(NativeStageAggregateKind::SUM,
                                  value_slot, final_sum_slot);
    vector<NativeSlotId> final_update_inputs {final_group_id_slot,
                                              value_slot};
    vector<NativeSlotId> final_update_outputs {final_sum_slot};
    vector<NativeSlotId> hidden_order_slots;
    for (auto source : roles.order_sources) {
        const auto hidden_slot = add_slot(
            StageMultiJoinSlotType(roles.group_types[source], true));
        hidden_order_slots.push_back(hidden_slot);
        final_aggregates.emplace_back(NativeStageAggregateKind::MIN,
                                      group_slots[source], hidden_slot);
        final_update_inputs.push_back(group_slots[source]);
        final_update_outputs.push_back(hidden_slot);
    }
    const auto final_update_spec = updates.size();
    updates.emplace_back(
        final_aggregate_state, final_group_state,
        final_group_id_slot, std::move(final_aggregates));
    const auto final_update_stage = next_stage++;
    nodes.emplace_back(
        final_update_stage, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {final_group_stage},
        vector<NativeStateId> {final_group_state},
        final_update_inputs, final_update_outputs,
        NumericCast<uint32_t>(final_update_spec));

    const auto selected_slot = add_slot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    vector<NativeStageOrderKeySpec> order_keys;
    vector<NativeSlotId> order_inputs;
    for (idx_t index = 0; index < roles.order_sources.size(); ++index) {
        const auto slot = hidden_order_slots[index];
        order_keys.emplace_back(slot, roles.order_descending[index],
                                roles.order_nulls_first[index]);
        order_inputs.push_back(slot);
    }
    const auto order_spec = orders.size();
    orders.emplace_back(order_keys, selected_slot, roles.limit,
                        roles.offset, true);
    const auto order_stage = next_stage++;
    nodes.emplace_back(
        order_stage, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {final_update_stage},
        vector<NativeStateId> {final_group_state,
                               final_aggregate_state},
        order_inputs, vector<NativeSlotId> {selected_slot},
        NumericCast<uint32_t>(order_spec));

    vector<NativeSlotId> final_inputs;
    vector<NativeSlotId> public_slots;
    for (idx_t output = 0; output < roles.public_output_sources.size();
         ++output) {
        const auto source = roles.public_output_sources[output];
        final_inputs.push_back(source < group_slots.size()
                                   ? group_slots[source]
                                   : final_sum_slot);
        public_slots.push_back(add_slot(
            source < group_slots.size()
                ? StageMultiJoinSlotType(roles.group_types[source], true)
                : StageGroupedSemiResultSlotType(roles.result_type)));
    }
    const auto project_spec = projects.size();
    projects.emplace_back(selected_slot, final_inputs, public_slots);
    const auto project_stage = next_stage++;
    auto project_inputs = vector<NativeSlotId> {selected_slot};
    project_inputs.insert(project_inputs.end(), final_inputs.begin(),
                          final_inputs.end());
    nodes.emplace_back(
        project_stage, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {order_stage},
        vector<NativeStateId> {}, project_inputs, public_slots,
        NumericCast<uint32_t>(project_spec));

    NativeStageGraphBudget budget(
        64, 256, 32, 16ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL, 16ULL * 1024ULL * 1024ULL, 2048,
        16ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scans),
        vector<NativeEvaluateStageSpec> {}, std::move(builds),
        std::move(probes), std::move(groups), std::move(updates),
        std::move(lookups), vector<NativeGlobalAggregateStageSpec> {},
        std::move(orders), std::move(projects), project_stage,
        std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "grouped SEMI TOP_N stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " + std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }
    plan->stage_graph = std::move(graph);
    return plan;
}

} // namespace

bool IsStageGroupedSemiTopNCandidate(const LogicalOperator &root) {
    if (root.type != LogicalOperatorType::LOGICAL_TOP_N ||
        root.children.size() != 1 ||
        root.Cast<LogicalTopN>().orders.size() != 2) {
        return false;
    }
    const LogicalOperator *current = root.children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1 ||
        current->Cast<LogicalAggregate>().groups.size() != 5 ||
        current->Cast<LogicalAggregate>().expressions.size() != 1) {
        return false;
    }
    std::function<bool(const LogicalOperator &)> contains_semi;
    contains_semi = [&](const LogicalOperator &node) {
        if (node.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
            node.Cast<LogicalComparisonJoin>().join_type == JoinType::SEMI) {
            return true;
        }
        for (const auto &child : node.children) {
            if (contains_semi(*child)) {
                return true;
            }
        }
        return false;
    };
    return contains_semi(*current->children[0]);
}

NativePlanCandidate LowerStageGroupedSemiTopN(
    const LogicalOperator &root) {
    StageGroupedSemiTopNShape shape;
    StageGroupedSemiTopNRoles roles;
    string error;
    if (!TryParseStageGroupedSemiTopN(root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/AGGREGATE/INNER/SEMI/GROUP_LOOKUP");
    }
    auto plan = BuildStageGroupedSemiTopNPlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/AGGREGATE/INNER/SEMI/GROUP_LOOKUP/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless grouped SEMI SUM-predicate TOP_N lowered to a validated native stage graph",
        "TOP_N/PROJECTION/AGGREGATE/INNER/SEMI/GROUP_LOOKUP/stage_graph");
    return result;
}

namespace {

struct StageNestedCountLeftShape {
    const LogicalProjection *outer_projection = nullptr;
    const LogicalOrder *order = nullptr;
    const LogicalAggregate *outer_aggregate = nullptr;
    const LogicalOperator *outer_aggregate_input = nullptr;
    const LogicalAggregate *inner_aggregate = nullptr;
    const LogicalOperator *inner_aggregate_input = nullptr;
    const LogicalComparisonJoin *join = nullptr;
    const LogicalOperator *build_source = nullptr;
    const LogicalGet *build_get = nullptr;
    const LogicalOperator *probe_source = nullptr;
    const LogicalGet *probe_get = nullptr;
};

struct StageNestedCountLeftRoles {
    idx_t build_join_key = 0;
    idx_t build_count_value = 0;
    idx_t build_filter_string = 0;
    idx_t probe_join_key = 0;
    NativeStringFilterSpec build_string_filter;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    bool aggregate_order_nulls_first = false;
    bool key_order_nulls_first = false;
};

enum StageNestedCountLeftSlot : NativeSlotId {
    NESTED_BUILD_JOIN_KEY = 0,
    NESTED_BUILD_COUNT_VALUE = 1,
    NESTED_BUILD_FILTER_STRING = 2,
    NESTED_BUILD_PREDICATE = 3,
    NESTED_PROBE_JOIN_KEY = 4,
    NESTED_JOINED_PROBE_KEY = 5,
    NESTED_JOINED_COUNT_VALUE = 6,
    NESTED_INNER_GROUP_ID = 7,
    NESTED_INNER_COUNT = 8,
    NESTED_OUTER_GROUP_ID = 9,
    NESTED_OUTER_COUNT = 10,
    NESTED_OUTER_KEY_ORDER = 11,
    NESTED_SELECTED_GROUP_ID = 12,
    NESTED_PUBLIC_0 = 13,
    NESTED_PUBLIC_1 = 14,
};

enum StageNestedCountLeftStage : NativeStageId {
    NESTED_BUILD_SCAN = 0,
    NESTED_BUILD_EVALUATE = 1,
    NESTED_HASH_BUILD = 2,
    NESTED_PROBE_SCAN = 3,
    NESTED_HASH_PROBE = 4,
    NESTED_INNER_GROUP_ENCODE = 5,
    NESTED_INNER_GROUP_UPDATE = 6,
    NESTED_OUTER_GROUP_ENCODE = 7,
    NESTED_OUTER_GROUP_UPDATE = 8,
    NESTED_FINAL_ORDER = 9,
    NESTED_FINAL_PROJECT = 10,
};

constexpr NativeStateId NESTED_JOIN_STATE = 0;

constexpr NativeStateId NESTED_INNER_GROUP_STATE = 1;

constexpr NativeStateId NESTED_INNER_AGGREGATE_STATE = 2;

constexpr NativeStateId NESTED_OUTER_GROUP_STATE = 3;

constexpr NativeStateId NESTED_OUTER_AGGREGATE_STATE = 4;

bool TryParseStageNestedCountLeftShape(
    const LogicalOperator &root, StageNestedCountLeftShape &shape,
    string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "nested grouped outer projection must be unary";
            return false;
        }
        shape.outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        error = "nested grouped LEFT requires a unary ORDER BY";
        return false;
    }
    shape.order = &current->Cast<LogicalOrder>();
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "nested grouped outer aggregate projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "nested grouped LEFT requires an outer aggregate";
        return false;
    }
    shape.outer_aggregate = &current->Cast<LogicalAggregate>();
    shape.outer_aggregate_input = current->children[0].get();
    current = shape.outer_aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "nested grouped inner aggregate projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "nested grouped LEFT requires an inner aggregate";
        return false;
    }
    shape.inner_aggregate = &current->Cast<LogicalAggregate>();
    shape.inner_aggregate_input = current->children[0].get();
    current = shape.inner_aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "nested grouped join projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "nested grouped LEFT requires a binary comparison join";
        return false;
    }
    shape.join = &current->Cast<LogicalComparisonJoin>();
    if (shape.join->join_type != JoinType::RIGHT &&
        shape.join->join_type != JoinType::LEFT) {
        error = "nested grouped LEFT requires a LEFT/RIGHT outer equality join";
        return false;
    }
    if (shape.join->join_type == JoinType::RIGHT) {
        shape.build_source = current->children[0].get();
        shape.probe_source = current->children[1].get();
    } else {
        shape.probe_source = current->children[0].get();
        shape.build_source = current->children[1].get();
    }
    shape.build_get = FindStageUnaryBaseGet(*shape.build_source, nullptr);
    shape.probe_get = FindStageUnaryBaseGet(*shape.probe_source, nullptr);
    if (!shape.build_get || !shape.probe_get) {
        error = "nested grouped LEFT requires two unary base scans";
        return false;
    }
    return true;
}

bool ResolveStageNestedCountLeftColumn(
    const BoundColumnRefExpression &reference,
    const StageNestedCountLeftShape &shape, StageJoinSide &side,
    idx_t &scan_index, string &error) {
    idx_t probe_index = 0;
    string probe_error;
    bool probe = TryResolveGroupedScanBinding(
        *shape.probe_source, reference, *shape.probe_get, probe_index,
        probe_error);
    if (!probe) {
        probe = TryResolveGroupedScanBinding(
            *shape.probe_get, reference, *shape.probe_get, probe_index,
            probe_error);
    }
    idx_t build_index = 0;
    string build_error;
    bool build = TryResolveGroupedScanBinding(
        *shape.build_source, reference, *shape.build_get, build_index,
        build_error);
    if (!build) {
        build = TryResolveGroupedScanBinding(
            *shape.build_get, reference, *shape.build_get, build_index,
            build_error);
    }
    if (!probe && !build) {
        const LogicalOperator *current = shape.inner_aggregate_input;
        auto binding = reference.binding;
        while (current && current != shape.join &&
               current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               current->children.size() == 1) {
            auto &projection = current->Cast<LogicalProjection>();
            if (binding.table_index != projection.table_index ||
                binding.column_index >= projection.expressions.size()) {
                break;
            }
            const auto *mapped = StripInternalGroupedKeyWrappers(
                projection.expressions[binding.column_index].get());
            if (!mapped || mapped->GetExpressionClass() !=
                               ExpressionClass::BOUND_COLUMN_REF) {
                error = "nested grouped projection is not a direct join output";
                return false;
            }
            auto &mapped_reference =
                mapped->Cast<BoundColumnRefExpression>();
            if (mapped_reference.depth != 0) {
                error = "nested grouped projection is correlated";
                return false;
            }
            binding = mapped_reference.binding;
            current = current->children[0].get();
        }
        BoundColumnRefExpression mapped(reference.alias,
                                        reference.return_type, binding,
                                        reference.depth);
        return ResolveStageNestedCountLeftColumn(mapped, shape, side,
                                                 scan_index, error);
    }
    if (probe == build) {
        error = probe
                    ? "nested grouped column resolves to both join inputs"
                    : "nested grouped column is outside both join inputs";
        return false;
    }
    side = probe ? StageJoinSide::PROBE : StageJoinSide::BUILD;
    scan_index = probe ? probe_index : build_index;
    return true;
}

bool TryParseStageNestedCountLeftRoles(
    const LogicalOperator &root, const StageNestedCountLeftShape &shape,
    StageNestedCountLeftRoles &roles, string &error) {
    const auto &join = *shape.join;
    if (join.conditions.size() != 1 || join.predicate ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.conditions[0].left->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        join.conditions[0].right->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
        error = "nested grouped LEFT requires one predicate-free equality condition";
        return false;
    }
    auto &left =
        join.conditions[0].left->Cast<BoundColumnRefExpression>();
    auto &right =
        join.conditions[0].right->Cast<BoundColumnRefExpression>();
    StageJoinSide left_side;
    StageJoinSide right_side;
    idx_t left_index = 0;
    idx_t right_index = 0;
    if (!ResolveStageNestedCountLeftColumn(left, shape, left_side,
                                           left_index, error) ||
        !ResolveStageNestedCountLeftColumn(right, shape, right_side,
                                           right_index, error) ||
        left_side == right_side) {
        error = "nested grouped LEFT equality must connect the two scans";
        return false;
    }
    roles.build_join_key =
        left_side == StageJoinSide::BUILD ? left_index : right_index;
    roles.probe_join_key =
        left_side == StageJoinSide::PROBE ? left_index : right_index;
    if (NativeScanColumnType(*shape.build_get, roles.build_join_key).id() !=
            LogicalTypeId::BIGINT ||
        NativeScanColumnType(*shape.probe_get, roles.probe_join_key).id() !=
            LogicalTypeId::BIGINT) {
        error = "nested grouped LEFT join keys must be BIGINT";
        return false;
    }

    auto &inner = *shape.inner_aggregate;
    if (inner.groups.size() != 1 || inner.expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(inner, error)) {
        error = "nested grouped LEFT inner aggregate requires one key and one aggregate";
        return false;
    }
    const auto *inner_group = StripInternalGroupedKeyWrappers(
        inner.groups[0].get());
    if (!inner_group || inner_group->GetExpressionClass() !=
                            ExpressionClass::BOUND_COLUMN_REF) {
        error = "nested grouped LEFT inner key must be a direct column";
        return false;
    }
    StageJoinSide inner_group_side;
    idx_t inner_group_index = 0;
    if (!ResolveStageNestedCountLeftColumn(
            inner_group->Cast<BoundColumnRefExpression>(), shape,
            inner_group_side, inner_group_index, error) ||
        inner_group_side != StageJoinSide::PROBE ||
        inner_group_index != roles.probe_join_key) {
        error = "nested grouped LEFT inner key must be the preserved probe join key";
        return false;
    }
    auto &inner_expression = *inner.expressions[0];
    if (inner_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "nested grouped LEFT inner aggregate is not bound";
        return false;
    }
    auto &inner_count =
        inner_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(inner_count.function.name, "count") ||
        inner_count.IsDistinct() || inner_count.filter ||
        inner_count.order_bys || inner_count.children.size() != 1 ||
        inner_count.return_type.id() != LogicalTypeId::BIGINT) {
        error = "nested grouped LEFT inner aggregate must be COUNT(value)";
        return false;
    }
    const auto *count_input = StripInternalGroupedKeyWrappers(
        inner_count.children[0].get());
    if (!count_input || count_input->GetExpressionClass() !=
                            ExpressionClass::BOUND_COLUMN_REF) {
        error = "nested grouped LEFT COUNT input must be a direct column";
        return false;
    }
    StageJoinSide count_side;
    if (!ResolveStageNestedCountLeftColumn(
            count_input->Cast<BoundColumnRefExpression>(), shape, count_side,
            roles.build_count_value, error) ||
        count_side != StageJoinSide::BUILD ||
        NativeScanColumnType(*shape.build_get,
                             roles.build_count_value).id() !=
            LogicalTypeId::BIGINT) {
        error = "nested grouped LEFT COUNT input must be a BIGINT build column";
        return false;
    }

    auto &outer = *shape.outer_aggregate;
    if (outer.groups.size() != 1 || outer.expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(outer, error)) {
        error = "nested grouped LEFT outer aggregate requires one key and one aggregate";
        return false;
    }
    idx_t outer_group_source = 0;
    if (!TryResolveStageAggregateOutput(
            *outer.groups[0], *shape.outer_aggregate_input, inner,
            outer_group_source, error) ||
        outer_group_source != 1) {
        error = "nested grouped LEFT outer key must reference the inner COUNT result";
        return false;
    }
    auto &outer_expression = *outer.expressions[0];
    if (outer_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "nested grouped LEFT outer aggregate is not bound";
        return false;
    }
    auto &outer_count =
        outer_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(outer_count.function.name, "count_star") ||
        outer_count.IsDistinct() || outer_count.filter ||
        outer_count.order_bys || !outer_count.children.empty() ||
        outer_count.return_type.id() != LogicalTypeId::BIGINT) {
        error = "nested grouped LEFT outer aggregate must be COUNT(*)";
        return false;
    }

    if (shape.order->orders.size() != 2) {
        error = "nested grouped LEFT requires exactly two ORDER BY keys";
        return false;
    }
    vector<idx_t> order_sources;
    for (idx_t index = 0; index < shape.order->orders.size(); ++index) {
        const auto &order = shape.order->orders[index];
        idx_t source = 0;
        if (order.type != OrderType::DESCENDING ||
            !TryResolveStageAggregateOutput(
                *order.expression, *shape.order->children[0], outer, source,
                error)) {
            error = "nested grouped LEFT ordering must be descending direct grouped outputs";
            return false;
        }
        order_sources.push_back(source);
        if (index == 0) {
            roles.aggregate_order_nulls_first =
                order.null_order == OrderByNullType::NULLS_FIRST;
        } else {
            roles.key_order_nulls_first =
                order.null_order == OrderByNullType::NULLS_FIRST;
        }
    }
    if (order_sources != vector<idx_t>({1, 0})) {
        error = "nested grouped LEFT ordering must be COUNT(*) then group key";
        return false;
    }

    roles.public_output_types = root.types;
    if (shape.outer_projection) {
        for (auto &expression : shape.outer_projection->expressions) {
            idx_t source = 0;
            if (!TryResolveStageAggregateOutput(
                    *expression, root, outer, source, error)) {
                return false;
            }
            roles.public_output_sources.push_back(source);
        }
    } else {
        roles.public_output_sources = {0, 1};
    }
    auto sorted_public = roles.public_output_sources;
    std::sort(sorted_public.begin(), sorted_public.end());
    if (sorted_public != vector<idx_t>({0, 1}) ||
        roles.public_output_types.size() != 2 ||
        roles.public_output_types[0].id() != LogicalTypeId::BIGINT ||
        roles.public_output_types[1].id() != LogicalTypeId::BIGINT) {
        error = "nested grouped LEFT public output must be a BIGINT two-column permutation";
        return false;
    }

    NativePlan filter_plan;
    for (auto &entry : shape.build_get->table_filters.filters) {
        auto scan_index = FindScanColumn(*shape.build_get, entry.first);
        if (!scan_index.IsValid()) {
            error = "nested grouped LEFT build filter column is unavailable";
            return false;
        }
        if (entry.second->filter_type == TableFilterType::OPTIONAL_FILTER) {
            continue;
        }
        if (NativeScanColumnType(*shape.build_get,
                                 scan_index.GetIndex()).id() !=
            LogicalTypeId::VARCHAR) {
            error = "nested grouped LEFT only admits its semantic VARCHAR build filter";
            return false;
        }
        if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                      filter_plan, error)) {
            return false;
        }
    }
    if (filter_plan.string_filters.size() != 1 ||
        filter_plan.string_filters[0].kind != TQEX_STRING_PREDICATE_LIKE ||
        filter_plan.string_filters[0].negate != 1) {
        error = "nested grouped LEFT requires one negated LIKE build filter";
        return false;
    }
    roles.build_filter_string = filter_plan.string_filters[0].input_index;
    roles.build_string_filter = std::move(filter_plan.string_filters[0]);
    return true;
}

unique_ptr<NativePlan> BuildStageNestedCountLeftPlan(
    const StageNestedCountLeftShape &shape,
    const StageNestedCountLeftRoles &roles, string &error) {
    if (!ValidateStageGroupedScan(*shape.build_get, error) ||
        !ValidateStageGroupedScan(*shape.probe_get, error) ||
        !shape.probe_get->table_filters.filters.empty()) {
        error = "nested grouped LEFT probe must be unfiltered and both inputs must be bounded scans";
        return nullptr;
    }
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->stage_requires_batch_bool_selection = true;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;

    NativeStageEvaluateRuntimeSpec build_evaluate_runtime;
    build_evaluate_runtime.stage_id = NESTED_BUILD_EVALUATE;
    NativeStageStringBoolRuntimeSpec predicate;
    predicate.input_slot = NESTED_BUILD_FILTER_STRING;
    predicate.output_slot = NESTED_BUILD_PREDICATE;
    predicate.predicate = roles.build_string_filter;
    predicate.predicate.input_index = NESTED_BUILD_FILTER_STRING;
    build_evaluate_runtime.string_bools.push_back(std::move(predicate));
    build_evaluate_runtime.intersect_selection = true;
    build_evaluate_runtime.predicate_slot = NESTED_BUILD_PREDICATE;

    vector<NativeTypedSlot> slots;
    const auto add_bigint = [&](NativeSlotId id, bool nullable) {
        slots.emplace_back(
            id, NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                    NativeStagePhysicalType::INT64,
                                    nullable));
    };
    const auto add_varchar = [&](NativeSlotId id, bool nullable) {
        slots.emplace_back(
            id, NativeStageSlotType(NativeStageLogicalType::VARCHAR,
                                    NativeStagePhysicalType::STRING,
                                    nullable));
    };
    add_bigint(NESTED_BUILD_JOIN_KEY, true);
    add_bigint(NESTED_BUILD_COUNT_VALUE, true);
    add_varchar(NESTED_BUILD_FILTER_STRING, true);
    slots.emplace_back(
        NESTED_BUILD_PREDICATE,
        NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                            NativeStagePhysicalType::BOOL, true));
    add_bigint(NESTED_PROBE_JOIN_KEY, true);
    add_bigint(NESTED_JOINED_PROBE_KEY, true);
    add_bigint(NESTED_JOINED_COUNT_VALUE, true);
    add_bigint(NESTED_INNER_GROUP_ID, false);
    add_bigint(NESTED_INNER_COUNT, false);
    add_bigint(NESTED_OUTER_GROUP_ID, false);
    add_bigint(NESTED_OUTER_COUNT, false);
    add_bigint(NESTED_OUTER_KEY_ORDER, true);
    add_bigint(NESTED_SELECTED_GROUP_ID, false);
    add_bigint(NESTED_PUBLIC_0, false);
    add_bigint(NESTED_PUBLIC_1, false);

    const vector<NativeSlotId> build_scan_slots {
        NESTED_BUILD_JOIN_KEY, NESTED_BUILD_COUNT_VALUE,
        NESTED_BUILD_FILTER_STRING};
    const vector<NativeSlotId> build_evaluate_outputs {
        NESTED_BUILD_PREDICATE};
    const vector<NativeSlotId> probe_scan_slots {
        NESTED_PROBE_JOIN_KEY};
    const vector<NativeSlotId> joined_slots {
        NESTED_JOINED_PROBE_KEY, NESTED_JOINED_COUNT_VALUE};

    vector<NativeScanStageSpec> scan_specs;
    scan_specs.emplace_back(0, build_scan_slots, 1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(1, probe_scan_slots, 1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluate_specs;
    evaluate_specs.emplace_back(
        build_scan_slots, build_evaluate_outputs,
        NESTED_BUILD_PREDICATE, true,
        NumericCast<uint32_t>(
            build_evaluate_runtime.string_bools.size()));
    vector<NativeHashBuildStageSpec> build_specs;
    build_specs.emplace_back(
        NESTED_JOIN_STATE, NativeStageJoinKind::LEFT, true,
        vector<NativeSlotId> {NESTED_BUILD_JOIN_KEY},
        vector<NativeSlotId> {NESTED_BUILD_COUNT_VALUE}, 262144,
        32ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probe_specs;
    probe_specs.emplace_back(
        NESTED_JOIN_STATE,
        vector<NativeSlotId> {NESTED_PROBE_JOIN_KEY},
        vector<NativeSlotId> {NESTED_PROBE_JOIN_KEY},
        vector<NativeSlotId> {NESTED_BUILD_COUNT_VALUE}, joined_slots);
    vector<NativeGroupEncodeStageSpec> group_specs;
    group_specs.emplace_back(
        NESTED_INNER_GROUP_STATE,
        vector<NativeSlotId> {NESTED_JOINED_PROBE_KEY},
        NESTED_INNER_GROUP_ID, 10ULL * 1024ULL * 1024ULL);
    group_specs.emplace_back(
        NESTED_OUTER_GROUP_STATE,
        vector<NativeSlotId> {NESTED_INNER_COUNT},
        NESTED_OUTER_GROUP_ID, 2048);
    vector<NativeGroupUpdateStageSpec> update_specs;
    update_specs.emplace_back(
        NESTED_INNER_AGGREGATE_STATE, NESTED_INNER_GROUP_STATE,
        NESTED_INNER_GROUP_ID,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::COUNT_VALUE,
            NESTED_JOINED_COUNT_VALUE, NESTED_INNER_COUNT)});
    update_specs.emplace_back(
        NESTED_OUTER_AGGREGATE_STATE, NESTED_OUTER_GROUP_STATE,
        NESTED_OUTER_GROUP_ID,
        vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(NativeStageAggregateKind::COUNT_STAR,
                                     NATIVE_STAGE_INVALID_ID,
                                     NESTED_OUTER_COUNT),
            NativeStageAggregateSpec(NativeStageAggregateKind::MIN,
                                     NESTED_INNER_COUNT,
                                     NESTED_OUTER_KEY_ORDER)});
    vector<NativeFinalOrderStageSpec> order_specs;
    order_specs.emplace_back(
        vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(NESTED_OUTER_COUNT, true,
                                    roles.aggregate_order_nulls_first),
            NativeStageOrderKeySpec(NESTED_OUTER_KEY_ORDER, true,
                                    roles.key_order_nulls_first)},
        NESTED_SELECTED_GROUP_ID, -1, 0, true);
    vector<NativeSlotId> final_inputs;
    vector<NativeSlotId> final_outputs;
    for (idx_t output = 0; output < roles.public_output_sources.size();
         ++output) {
        final_inputs.push_back(
            roles.public_output_sources[output] == 0
                ? NESTED_INNER_COUNT
                : NESTED_OUTER_COUNT);
        final_outputs.push_back(
            output == 0 ? NESTED_PUBLIC_0 : NESTED_PUBLIC_1);
    }
    vector<NativeFinalProjectStageSpec> project_specs;
    project_specs.emplace_back(NESTED_SELECTED_GROUP_ID, final_inputs,
                               final_outputs);

    vector<NativeStageNode> nodes;
    nodes.emplace_back(
        NESTED_BUILD_SCAN, NativeStageKind::SCAN,
        vector<NativeStageId> {}, vector<NativeStateId> {},
        vector<NativeSlotId> {}, build_scan_slots, 0);
    nodes.emplace_back(
        NESTED_BUILD_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {NESTED_BUILD_SCAN},
        vector<NativeStateId> {}, build_scan_slots,
        build_evaluate_outputs, 0);
    nodes.emplace_back(
        NESTED_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {NESTED_BUILD_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {NESTED_BUILD_JOIN_KEY,
                              NESTED_BUILD_COUNT_VALUE},
        vector<NativeSlotId> {}, 0);
    nodes.emplace_back(
        NESTED_PROBE_SCAN, NativeStageKind::SCAN,
        vector<NativeStageId> {}, vector<NativeStateId> {},
        vector<NativeSlotId> {}, probe_scan_slots, 1);
    nodes.emplace_back(
        NESTED_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {NESTED_PROBE_SCAN},
        vector<NativeStateId> {NESTED_JOIN_STATE}, probe_scan_slots,
        joined_slots, 0);
    nodes.emplace_back(
        NESTED_INNER_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {NESTED_HASH_PROBE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {NESTED_JOINED_PROBE_KEY},
        vector<NativeSlotId> {NESTED_INNER_GROUP_ID}, 0);
    nodes.emplace_back(
        NESTED_INNER_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {NESTED_INNER_GROUP_ENCODE},
        vector<NativeStateId> {NESTED_INNER_GROUP_STATE},
        vector<NativeSlotId> {NESTED_INNER_GROUP_ID,
                              NESTED_JOINED_COUNT_VALUE},
        vector<NativeSlotId> {NESTED_INNER_COUNT}, 0);
    nodes.emplace_back(
        NESTED_OUTER_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {NESTED_INNER_GROUP_UPDATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {NESTED_INNER_COUNT},
        vector<NativeSlotId> {NESTED_OUTER_GROUP_ID}, 1);
    nodes.emplace_back(
        NESTED_OUTER_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {NESTED_OUTER_GROUP_ENCODE},
        vector<NativeStateId> {NESTED_OUTER_GROUP_STATE},
        vector<NativeSlotId> {NESTED_OUTER_GROUP_ID,
                              NESTED_INNER_COUNT},
        vector<NativeSlotId> {NESTED_OUTER_COUNT,
                              NESTED_OUTER_KEY_ORDER}, 1);
    nodes.emplace_back(
        NESTED_FINAL_ORDER, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {NESTED_OUTER_GROUP_UPDATE},
        vector<NativeStateId> {NESTED_OUTER_GROUP_STATE,
                               NESTED_OUTER_AGGREGATE_STATE},
        vector<NativeSlotId> {NESTED_OUTER_COUNT,
                              NESTED_OUTER_KEY_ORDER},
        vector<NativeSlotId> {NESTED_SELECTED_GROUP_ID}, 0);
    vector<NativeSlotId> project_inputs {NESTED_SELECTED_GROUP_ID};
    project_inputs.insert(project_inputs.end(), final_inputs.begin(),
                          final_inputs.end());
    nodes.emplace_back(
        NESTED_FINAL_PROJECT, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {NESTED_FINAL_ORDER},
        vector<NativeStateId> {}, project_inputs, final_outputs, 0);

    NativeStageGraphBudget budget(
        11, 15, 5, 16ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL, 32ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL, 2048,
        12ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scan_specs),
        std::move(evaluate_specs), std::move(build_specs),
        std::move(probe_specs), std::move(group_specs),
        std::move(update_specs), std::move(order_specs),
        std::move(project_specs), NESTED_FINAL_PROJECT,
        std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "nested grouped stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " + std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec build_runtime;
    build_runtime.stage_id = NESTED_BUILD_SCAN;
    build_runtime.scan = CopyStageGroupedScan(*shape.build_get);
    build_runtime.output_slots = build_scan_slots;
    build_runtime.output_sources = {
        roles.build_join_key, roles.build_count_value,
        roles.build_filter_string};
    plan->stage_scan_runtime_specs.push_back(std::move(build_runtime));
    NativeStageScanRuntimeSpec probe_runtime;
    probe_runtime.stage_id = NESTED_PROBE_SCAN;
    probe_runtime.scan = CopyStageGroupedScan(*shape.probe_get);
    probe_runtime.output_slots = probe_scan_slots;
    probe_runtime.output_sources = {roles.probe_join_key};
    plan->stage_scan_runtime_specs.push_back(std::move(probe_runtime));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(build_evaluate_runtime));
    plan->stage_graph = std::move(graph);
    return plan;
}

} // namespace

bool IsStageNestedCountLeftCandidate(const LogicalOperator &root) {
    StageNestedCountLeftShape shape;
    string error;
    return TryParseStageNestedCountLeftShape(root, shape, error);
}

NativePlanCandidate LowerStageNestedCountLeftScan(
    const LogicalOperator &root) {
    StageNestedCountLeftShape shape;
    string error;
    if (!TryParseStageNestedCountLeftShape(root, shape, error)) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/AGGREGATE/AGGREGATE/RIGHT_JOIN/stage_graph");
    }
    StageNestedCountLeftRoles roles;
    if (!TryParseStageNestedCountLeftRoles(root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/AGGREGATE/AGGREGATE/RIGHT_JOIN/stage_graph");
    }
    auto plan = BuildStageNestedCountLeftPlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/AGGREGATE/AGGREGATE/RIGHT_JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless nested grouped LEFT join lowered to a validated native stage graph",
        "ORDER_BY/AGGREGATE/AGGREGATE/RIGHT_JOIN/stage_graph");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
