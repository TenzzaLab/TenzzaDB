// SPDX-License-Identifier: Apache-2.0
// Stage-graph correlated minimum and correlated extrema Top-N lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

struct StageCorrelatedMinTopNShape {
    const LogicalTopN *top_n = nullptr;
    vector<const LogicalProjection *> projections;
    const LogicalFilter *correlated_filter = nullptr;
    const LogicalComparisonJoin *delim_join = nullptr;
};

bool TryParseStageCorrelatedMinTopNShape(
    const LogicalOperator &root, StageCorrelatedMinTopNShape &shape,
    string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_TOP_N ||
        root.children.size() != 1) {
        error = "correlated MIN row TOP_N requires a unary TOP_N root";
        return false;
    }
    shape.top_n = &root.Cast<LogicalTopN>();
    const LogicalOperator *current = root.children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "correlated MIN row TOP_N projection must be unary";
            return false;
        }
        shape.projections.push_back(&current->Cast<LogicalProjection>());
        current = current->children[0].get();
    }
    if (shape.projections.empty() ||
        current->type != LogicalOperatorType::LOGICAL_FILTER ||
        current->children.size() != 1) {
        error = "correlated MIN row TOP_N requires projections over one filter";
        return false;
    }
    shape.correlated_filter = &current->Cast<LogicalFilter>();
    current = current->children[0].get();
    if (current->type != LogicalOperatorType::LOGICAL_DELIM_JOIN ||
        current->children.size() < 2) {
        error = "correlated MIN row TOP_N requires a RIGHT_DELIM join";
        return false;
    }
    auto &join = current->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::RIGHT || join.conditions.size() != 1) {
        error = "correlated MIN row TOP_N requires one-key RIGHT_DELIM semantics";
        return false;
    }
    shape.delim_join = &join;
    return true;
}

} // namespace

bool IsStageCorrelatedMinTopNCandidate(const LogicalOperator &root) {
    StageCorrelatedMinTopNShape shape;
    string error;
    return TryParseStageCorrelatedMinTopNShape(root, shape, error);
}

namespace {

struct StageCorrelatedMinTopNRoles {
    StageMultiJoinRevenueShape min_shape;
    StageMultiJoinRevenueShape outer_shape;
    vector<StageMultiJoinLeafFilter> min_filters;
    vector<StageMultiJoinLeafFilter> outer_filters;
    StageMultiJoinColumn min_group;
    StageMultiJoinColumn min_value;
    StageMultiJoinColumn outer_lookup_key;
    StageMultiJoinColumn outer_value;
    vector<StageMultiJoinColumn> payloads;
    vector<StageMultiJoinColumn> order_keys;
    vector<bool> order_descending;
    vector<bool> order_nulls_first;
    vector<LogicalType> output_types;
};

} // namespace

const LogicalOperator *PeelStageCorrelatedMinUnary(
    const LogicalOperator *source) {
    while (source &&
           (source->type == LogicalOperatorType::LOGICAL_PROJECTION ||
            source->type == LogicalOperatorType::LOGICAL_FILTER) &&
           source->children.size() == 1) {
        source = source->children[0].get();
    }
    return source;
}

namespace {

bool StageCorrelatedMinIsColumnData(const LogicalOperator *source) {
    source = PeelStageCorrelatedMinUnary(source);
    return source &&
           source->type == LogicalOperatorType::LOGICAL_DELIM_GET;
}

bool CollectStageCorrelatedMinTree(
    const LogicalOperator *source, StageMultiJoinRevenueShape &shape,
    unique_ptr<StageMultiJoinRevenueShape::Node> &result,
    unique_ptr<StageMultiJoinColumn> &correlation_column,
    unique_ptr<ColumnBinding> &correlation_binding, string &error) {
    const LogicalOperator *current = PeelStageCorrelatedMinUnary(source);
    if (!current) {
        error = "correlated MIN join source is missing";
        return false;
    }
    if (current->type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = current->Cast<LogicalGet>();
        if (get.function.name != "seq_scan" || !get.function.function ||
            !get.bind_data || get.extra_info.sample_options ||
            !get.extra_info.file_filters.empty() ||
            !ValidateStageGroupedScan(get, error)) {
            if (error.empty()) {
                error = "correlated MIN leaves must be bounded base scans";
            }
            return false;
        }
        StageMultiJoinRevenueShape::Leaf leaf;
        leaf.source = source;
        leaf.get = &get;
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
        error = "correlated MIN tree must contain INNER joins, one delimiter leaf, and base scans";
        return false;
    }
    auto &join = current->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.predicate ||
        join.conditions.empty() || join.conditions.size() > 8) {
        error = "correlated MIN requires predicate-free INNER equi-joins";
        return false;
    }
    const bool left_delim =
        StageCorrelatedMinIsColumnData(current->children[0].get());
    const bool right_delim =
        StageCorrelatedMinIsColumnData(current->children[1].get());
    if (left_delim || right_delim) {
        if (left_delim == right_delim || correlation_column ||
            join.conditions.size() != 1 ||
            join.conditions[0].comparison !=
                ExpressionType::COMPARE_EQUAL) {
            error = "correlated MIN delimiter edge must be one direct equality";
            return false;
        }
        const auto *base_source = current->children[left_delim ? 1 : 0].get();
        if (!CollectStageCorrelatedMinTree(
                base_source, shape, result, correlation_column,
                correlation_binding, error)) {
            return false;
        }
        const Expression *base_expression =
            left_delim ? join.conditions[0].right.get()
                       : join.conditions[0].left.get();
        const Expression *delim_expression =
            left_delim ? join.conditions[0].left.get()
                       : join.conditions[0].right.get();
        base_expression = StripInternalGroupedKeyWrappers(base_expression);
        delim_expression = StripInternalGroupedKeyWrappers(delim_expression);
        if (!base_expression || !delim_expression ||
            base_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            delim_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "correlated MIN delimiter equality must use direct columns";
            return false;
        }
        StageMultiJoinColumn base_column;
        if (!TryResolveStageMultiJoinColumn(
                base_expression->Cast<BoundColumnRefExpression>(), shape,
                base_column, error)) {
            return false;
        }
        correlation_column =
            make_uniq<StageMultiJoinColumn>(base_column);
        correlation_binding = make_uniq<ColumnBinding>(
            delim_expression->Cast<BoundColumnRefExpression>().binding);
        return true;
    }
    auto node = make_uniq<StageMultiJoinRevenueShape::Node>();
    node->join = &join;
    if (!CollectStageCorrelatedMinTree(
            current->children[0].get(), shape, node->left,
            correlation_column, correlation_binding, error) ||
        !CollectStageCorrelatedMinTree(
            current->children[1].get(), shape, node->right,
            correlation_column, correlation_binding, error)) {
        return false;
    }
    node->leaf_indices = node->left->leaf_indices;
    node->leaf_indices.insert(node->leaf_indices.end(),
                              node->right->leaf_indices.begin(),
                              node->right->leaf_indices.end());
    result = std::move(node);
    return true;
}

bool TryStageCorrelatedMinAggregateBranch(
    const LogicalOperator *source, StageMultiJoinRevenueShape &shape,
    unique_ptr<StageMultiJoinColumn> &correlation_column,
    unique_ptr<ColumnBinding> &correlation_binding, string &error) {
    const LogicalOperator *current = source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        shape.post_aggregate_projections.push_back(
            &current->Cast<LogicalProjection>());
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    shape.aggregate_input = current->children[0].get();
    shape.join_source = PeelStageCorrelatedMinUnary(shape.aggregate_input);
    if (shape.aggregate->groups.size() != 1 ||
        shape.aggregate->expressions.size() != 1 ||
        !shape.aggregate->grouping_functions.empty() ||
        (!shape.aggregate->grouping_sets.empty() &&
         !TryValidateCanonicalGroupingSet(*shape.aggregate, error)) ||
        !CollectStageCorrelatedMinTree(
            shape.aggregate_input, shape, shape.root, correlation_column,
            correlation_binding, error) ||
        !correlation_column || !correlation_binding ||
        shape.leaves.size() < 2 || shape.leaves.size() > 8 ||
        !ParseStageMultiJoinConditions(*shape.root, shape, error)) {
        return false;
    }
    auto &aggregate_expression = *shape.aggregate->expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "correlated MIN aggregate is not bound";
        return false;
    }
    auto &aggregate = aggregate_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(aggregate.function.name, "min") ||
        aggregate.IsDistinct() || aggregate.filter || aggregate.order_bys ||
        aggregate.children.size() != 1) {
        error = "correlated MIN branch requires one plain MIN";
        return false;
    }
    const auto *group_expression = ResolveStageSemiUnaryExpression(
        *shape.aggregate->groups[0], *shape.aggregate_input,
        *shape.join_source, error);
    group_expression =
        StripInternalGroupedKeyWrappers(group_expression);
    bool group_matches_correlation = false;
    if (group_expression && group_expression->GetExpressionClass() ==
                                ExpressionClass::BOUND_COLUMN_REF) {
        auto &reference =
            group_expression->Cast<BoundColumnRefExpression>();
        group_matches_correlation = reference.binding ==
                                    *correlation_binding;
        if (!group_matches_correlation) {
            StageMultiJoinColumn resolved_group;
            string ignored;
            group_matches_correlation =
                TryResolveStageMultiJoinColumn(
                    reference, shape, resolved_group, ignored) &&
                resolved_group == *correlation_column;
        }
    }
    if (!group_matches_correlation) {
        error = "correlated MIN group must be the delimiter key";
        return false;
    }
    return true;
}

bool TryResolveStageCorrelatedMinOuterColumn(
    const Expression &expression, const LogicalOperator &source,
    const LogicalOperator &stop,
    const StageMultiJoinRevenueShape &outer_shape,
    StageMultiJoinColumn &column, string &error) {
    const auto *resolved = ResolveStageSemiUnaryExpression(
        expression, source, stop, error);
    resolved = StripInternalGroupedKeyWrappers(resolved);
    while (resolved && resolved->GetExpressionClass() ==
                           ExpressionClass::BOUND_CAST) {
        resolved = StripInternalGroupedKeyWrappers(
            resolved->Cast<BoundCastExpression>().child.get());
    }
    if (!resolved || resolved->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "correlated MIN outer expression is not a direct base column";
        return false;
    }
    return TryResolveStageMultiJoinColumn(
        resolved->Cast<BoundColumnRefExpression>(), outer_shape, column,
        error);
}

bool TryParseStageCorrelatedMinTopNRoles(
    const LogicalOperator &root, StageCorrelatedMinTopNShape &shape,
    StageCorrelatedMinTopNRoles &roles, string &error) {
    if (!TryParseStageCorrelatedMinTopNShape(root, shape, error) ||
        shape.delim_join->children.size() != 2) {
        return false;
    }
    unique_ptr<StageMultiJoinColumn> left_correlation;
    unique_ptr<ColumnBinding> left_binding;
    unique_ptr<StageMultiJoinColumn> right_correlation;
    unique_ptr<ColumnBinding> right_binding;
    StageMultiJoinRevenueShape left_shape;
    StageMultiJoinRevenueShape right_shape;
    string left_error;
    string right_error;
    const bool left_min = TryStageCorrelatedMinAggregateBranch(
        shape.delim_join->children[0].get(), left_shape,
        left_correlation, left_binding, left_error);
    const bool right_min = TryStageCorrelatedMinAggregateBranch(
        shape.delim_join->children[1].get(), right_shape,
        right_correlation, right_binding, right_error);
    if (left_min == right_min) {
        error = left_min
                    ? "correlated MIN RIGHT_DELIM contains multiple MIN branches"
                    : (!left_error.empty() ? left_error : right_error);
        return false;
    }
    const idx_t min_side = left_min ? 0 : 1;
    roles.min_shape = left_min ? std::move(left_shape)
                               : std::move(right_shape);
    roles.min_group = *(left_min ? left_correlation
                                 : right_correlation);
    const LogicalOperator &min_branch_source =
        *shape.delim_join->children[min_side];
    const LogicalOperator *outer_source =
        shape.delim_join->children[1 - min_side].get();
    roles.outer_shape.aggregate_input = outer_source;
    roles.outer_shape.join_source =
        PeelStageCorrelatedMinUnary(outer_source);
    if (!CollectStageMultiJoinTree(
            outer_source, roles.outer_shape, roles.outer_shape.root,
            error) ||
        roles.outer_shape.leaves.size() < 2 ||
        roles.outer_shape.leaves.size() > 8 ||
        !ParseStageMultiJoinConditions(
            *roles.outer_shape.root, roles.outer_shape, error)) {
        return false;
    }
    StageMultiJoinRevenueRoles min_filter_roles;
    StageMultiJoinRevenueRoles outer_filter_roles;
    if (!ParseStageMultiJoinLeafFilters(
            roles.min_shape, min_filter_roles, error) ||
        !ParseStageMultiJoinLeafFilters(
            roles.outer_shape, outer_filter_roles, error)) {
        return false;
    }
    roles.min_filters = std::move(min_filter_roles.leaf_filters);
    roles.outer_filters = std::move(outer_filter_roles.leaf_filters);

    auto &min_expression = roles.min_shape.aggregate->expressions[0]
                               ->Cast<BoundAggregateExpression>();
    if (!TryResolveStageMultiJoinAggregateColumn(
            *min_expression.children[0], roles.min_shape,
            roles.min_value, error)) {
        return false;
    }
    const auto &min_type = NativeScanColumnType(
        *roles.min_shape.leaves[roles.min_value.leaf_index].get,
        roles.min_value.scan_index);
    const auto &group_type = NativeScanColumnType(
        *roles.min_shape.leaves[roles.min_group.leaf_index].get,
        roles.min_group.scan_index);
    if (min_type.id() != LogicalTypeId::DECIMAL ||
        min_type.InternalType() != PhysicalType::INT64 ||
        (group_type.id() != LogicalTypeId::INTEGER &&
         group_type.id() != LogicalTypeId::BIGINT)) {
        error = "correlated MIN requires an integral key and INT64 DECIMAL value";
        return false;
    }

    auto &delim_condition = shape.delim_join->conditions[0];
    if (delim_condition.comparison !=
            ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
        delim_condition.left->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        delim_condition.right->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
        error = "correlated MIN RIGHT_DELIM key must use NOT DISTINCT FROM direct columns";
        return false;
    }
    bool resolved_outer_key = false;
    bool resolved_min_group_output = false;
    for (const auto *candidate : {delim_condition.left.get(),
                                  delim_condition.right.get()}) {
        string ignored;
        StageMultiJoinColumn column;
        if (TryResolveStageMultiJoinColumn(
                candidate->Cast<BoundColumnRefExpression>(),
                roles.outer_shape, column, ignored)) {
            if (resolved_outer_key) {
                error = "correlated MIN delimiter key resolves ambiguously to the outer branch";
                return false;
            }
            roles.outer_lookup_key = column;
            resolved_outer_key = true;
            continue;
        }
        idx_t min_output = 0;
        ignored.clear();
        if (TryResolveStageAggregateOutput(
                *candidate, min_branch_source,
                *roles.min_shape.aggregate, min_output, ignored) &&
            min_output == 0) {
            if (resolved_min_group_output) {
                error = "correlated MIN delimiter resolves multiple grouped keys";
                return false;
            }
            resolved_min_group_output = true;
        }
    }
    if (!resolved_outer_key || !resolved_min_group_output ||
        NativeScanColumnType(
            *roles.outer_shape
                 .leaves[roles.outer_lookup_key.leaf_index]
                 .get,
            roles.outer_lookup_key.scan_index) != group_type) {
        error = "correlated MIN outer lookup key differs from its grouped key";
        return false;
    }

    if (shape.correlated_filter->expressions.size() != 1 ||
        shape.correlated_filter->expressions[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON) {
        error = "correlated MIN requires one exact equality filter";
        return false;
    }
    auto &comparison = shape.correlated_filter->expressions[0]
                           ->Cast<BoundComparisonExpression>();
    if (comparison.GetExpressionType() != ExpressionType::COMPARE_EQUAL) {
        error = "correlated MIN result must be compared with equality";
        return false;
    }
    bool resolved_outer_value = false;
    bool resolved_min_value_output = false;
    for (const auto *candidate : {comparison.left.get(),
                                  comparison.right.get()}) {
        const auto *direct = StripNativeCasts(candidate);
        if (!direct || direct->GetExpressionClass() !=
                           ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        string ignored;
        StageMultiJoinColumn column;
        if (TryResolveStageMultiJoinColumn(
                direct->Cast<BoundColumnRefExpression>(), roles.outer_shape,
                column, ignored)) {
            if (resolved_outer_value) {
                error = "correlated MIN equality resolves multiple outer values";
                return false;
            }
            roles.outer_value = column;
            resolved_outer_value = true;
            continue;
        }
        idx_t min_output = 0;
        ignored.clear();
        if (TryResolveStageAggregateOutput(
                *candidate, min_branch_source,
                *roles.min_shape.aggregate, min_output, ignored) &&
            min_output == 1) {
            if (resolved_min_value_output) {
                error = "correlated MIN equality resolves multiple MIN outputs";
                return false;
            }
            resolved_min_value_output = true;
        }
    }
    if (!resolved_outer_value || !resolved_min_value_output ||
        NativeScanColumnType(
            *roles.outer_shape.leaves[roles.outer_value.leaf_index].get,
            roles.outer_value.scan_index) != min_type) {
        error = "correlated MIN outer equality value differs from MIN input";
        return false;
    }

    const auto &public_projection = *shape.projections.front();
    if (public_projection.expressions.empty() ||
        public_projection.expressions.size() > 8) {
        error = "correlated MIN ROW_TOP_N requires one to eight payload columns";
        return false;
    }
    const auto &public_source = *public_projection.children[0];
    for (const auto &expression : public_projection.expressions) {
        StageMultiJoinColumn column;
        if (!TryResolveStageCorrelatedMinOuterColumn(
                *expression, public_source, *shape.delim_join,
                roles.outer_shape, column, error)) {
            return false;
        }
        const auto &type = NativeScanColumnType(
            *roles.outer_shape.leaves[column.leaf_index].get,
            column.scan_index);
        if ((type.id() != LogicalTypeId::BIGINT &&
             type.id() != LogicalTypeId::DECIMAL &&
             type.id() != LogicalTypeId::VARCHAR) ||
            (type.id() == LogicalTypeId::DECIMAL &&
             type.InternalType() != PhysicalType::INT64)) {
            error = "correlated MIN ROW_TOP_N payload type is unsupported";
            return false;
        }
        roles.payloads.push_back(column);
        roles.output_types.push_back(type);
    }
    if (shape.top_n->orders.empty() || shape.top_n->orders.size() > 8 ||
        shape.top_n->limit != 100 || shape.top_n->offset != 0) {
        error = "correlated MIN ROW_TOP_N requires LIMIT 100, OFFSET 0, and one to eight keys";
        return false;
    }
    const auto &order_source = *root.children[0];
    for (const auto &order : shape.top_n->orders) {
        StageMultiJoinColumn column;
        if (!TryResolveStageCorrelatedMinOuterColumn(
                *order.expression, order_source, *shape.delim_join,
                roles.outer_shape, column, error)) {
            return false;
        }
        const auto &type = NativeScanColumnType(
            *roles.outer_shape.leaves[column.leaf_index].get,
            column.scan_index);
        if (type.id() != LogicalTypeId::BIGINT &&
            type.id() != LogicalTypeId::DECIMAL &&
            type.id() != LogicalTypeId::VARCHAR) {
            error = "correlated MIN ROW_TOP_N order key type is unsupported";
            return false;
        }
        roles.order_keys.push_back(column);
        roles.order_descending.push_back(
            order.type == OrderType::DESCENDING);
        roles.order_nulls_first.push_back(
            order.null_order == OrderByNullType::NULLS_FIRST);
    }
    return true;
}

struct StageCorrelatedMinBuildContext {
    NativePlan &plan;
    vector<NativeTypedSlot> &slots;
    vector<NativeStageNode> &nodes;
    vector<NativeScanStageSpec> &scans;
    vector<NativeEvaluateStageSpec> &evaluations;
    vector<NativeHashBuildStageSpec> &builds;
    vector<NativeHashProbeStageSpec> &probes;
    uint64_t scan_morsel_rows;
    NativeSlotId &next_slot;
    NativeStageId &next_stage;
    NativeStateId &next_state;

    NativeSlotId AddSlot(const NativeStageSlotType &type) {
        const auto slot = next_slot++;
        slots.emplace_back(slot, type);
        return slot;
    }

    vector<NativeSlotId> Unique(vector<NativeSlotId> values) {
        vector<NativeSlotId> result;
        for (auto value : values) {
            if (std::find(result.begin(), result.end(), value) ==
                result.end()) {
                result.push_back(value);
            }
        }
        return result;
    }

    StageMultiJoinPipeline Build(
        const StageMultiJoinRevenueShape &shape,
        const vector<StageMultiJoinLeafFilter> &filters,
        const StageMultiJoinRevenueShape::Node &node,
        const vector<StageMultiJoinColumn> &needed_above) {
        if (node.leaf) {
            auto needed = needed_above;
            const auto &leaf_filters = filters[node.leaf_index];
            for (auto scan_index : leaf_filters.filter_scan_indices) {
                StageMultiJoinAddUnique(
                    needed, StageMultiJoinColumn {node.leaf_index,
                                                  scan_index});
            }
            for (const auto &string_filter : leaf_filters.string_filters) {
                StageMultiJoinAddUnique(
                    needed, StageMultiJoinColumn {node.leaf_index,
                                                  string_filter.input_index});
            }
            StageMultiJoinPipeline pipeline;
            vector<NativeSlotId> scan_slots;
            vector<idx_t> scan_sources;
            for (const auto &column : needed) {
                const auto &type = NativeScanColumnType(
                    *shape.leaves[column.leaf_index].get,
                    column.scan_index);
                const auto slot = AddSlot(StageMultiJoinSlotType(type, true));
                pipeline.bindings.push_back({column, slot});
                scan_slots.push_back(slot);
                scan_sources.push_back(column.scan_index);
            }
            const auto scan_index = scans.size();
            scans.emplace_back(NumericCast<uint32_t>(scan_index), scan_slots,
                               scan_morsel_rows,
                               64ULL * 1024ULL * 1024ULL);
            const auto scan_stage = next_stage++;
            nodes.emplace_back(
                scan_stage, NativeStageKind::SCAN,
                vector<NativeStageId> {}, vector<NativeStateId> {},
                vector<NativeSlotId> {}, scan_slots,
                NumericCast<uint32_t>(scan_index));
            NativeStageScanRuntimeSpec runtime;
            runtime.stage_id = scan_stage;
            runtime.scan = CopyStageGroupedScan(
                *shape.leaves[node.leaf_index].get);
            runtime.output_slots = scan_slots;
            runtime.output_sources = scan_sources;
            plan.stage_scan_runtime_specs.push_back(std::move(runtime));
            pipeline.node = scan_stage;

            if (!leaf_filters.filter_clauses.empty() ||
                !leaf_filters.string_filters.empty()) {
                NativeStageEvaluateRuntimeSpec evaluate;
                const auto evaluate_stage = next_stage++;
                evaluate.stage_id = evaluate_stage;
                evaluate.filter_clauses = leaf_filters.filter_clauses;
                evaluate.filter_input_scalar_types =
                    leaf_filters.filter_scalar_types;
                evaluate.filter_root_index =
                    leaf_filters.filter_root_index;
                for (auto scan_index : leaf_filters.filter_scan_indices) {
                    evaluate.filter_input_slots.push_back(
                        RequireStageMultiJoinSlot(
                            pipeline, StageMultiJoinColumn {
                                          node.leaf_index, scan_index}));
                }
                vector<NativeSlotId> outputs;
                for (const auto &string_filter :
                     leaf_filters.string_filters) {
                    NativeStageStringBoolRuntimeSpec string_bool;
                    string_bool.input_slot = RequireStageMultiJoinSlot(
                        pipeline, StageMultiJoinColumn {
                                      node.leaf_index,
                                      string_filter.input_index});
                    string_bool.output_slot = AddSlot(
                        NativeStageSlotType(
                            NativeStageLogicalType::BOOLEAN,
                            NativeStagePhysicalType::BOOL, true));
                    string_bool.predicate = string_filter;
                    string_bool.predicate.input_index =
                        string_bool.input_slot;
                    evaluate.string_bools.push_back(string_bool);
                    outputs.push_back(string_bool.output_slot);
                    evaluate.intersect_selection = true;
                    evaluate.predicate_slot = string_bool.output_slot;
                }
                vector<NativeSlotId> inputs = evaluate.filter_input_slots;
                for (const auto &string_bool : evaluate.string_bools) {
                    inputs.push_back(string_bool.input_slot);
                }
                inputs = Unique(std::move(inputs));
                const auto spec_index = evaluations.size();
                evaluations.emplace_back(
                    inputs, outputs,
                    evaluate.intersect_selection
                        ? evaluate.predicate_slot
                        : NATIVE_STAGE_INVALID_ID,
                    evaluate.intersect_selection,
                    NumericCast<uint32_t>(
                        evaluate.filter_clauses.size() +
                        evaluate.string_bools.size()));
                nodes.emplace_back(
                    evaluate_stage, NativeStageKind::EVALUATE,
                    vector<NativeStageId> {scan_stage},
                    vector<NativeStateId> {}, inputs, outputs,
                    NumericCast<uint32_t>(spec_index));
                plan.stage_evaluate_runtime_specs.push_back(
                    std::move(evaluate));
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
            } else if (StageMultiNodeContainsLeaf(
                           *node.right, column.leaf_index)) {
                StageMultiJoinAddUnique(right_needed, column);
            } else {
                throw InternalException(
                    "correlated MIN live column is outside its join tree");
            }
        }
        for (const auto &condition : node.conditions) {
            StageMultiJoinAddUnique(left_needed, condition.first);
            StageMultiJoinAddUnique(right_needed, condition.second);
        }
        auto build = Build(shape, filters, *node.right, right_needed);
        vector<NativeSlotId> build_keys;
        for (const auto &condition : node.conditions) {
            build_keys.push_back(
                RequireStageMultiJoinSlot(build, condition.second));
        }
        vector<NativeSlotId> build_payload;
        vector<StageMultiJoinColumn> build_columns;
        for (const auto &column : needed_above) {
            if (StageMultiNodeContainsLeaf(*node.right,
                                           column.leaf_index)) {
                build_columns.push_back(column);
                build_payload.push_back(
                    RequireStageMultiJoinSlot(build, column));
            }
        }
        if (build_payload.size() > 8) {
            throw InvalidInputException(
                "correlated MIN build payload exceeds eight columns");
        }
        const auto state = next_state++;
        const auto build_index = builds.size();
        builds.emplace_back(
            state, NativeStageJoinKind::INNER, true, build_keys,
            build_payload, 1024, 32ULL * 1024ULL * 1024ULL);
        const auto build_stage = next_stage++;
        auto build_inputs = build_keys;
        build_inputs.insert(build_inputs.end(), build_payload.begin(),
                            build_payload.end());
        build_inputs = Unique(std::move(build_inputs));
        nodes.emplace_back(
            build_stage, NativeStageKind::HASH_BUILD,
            vector<NativeStageId> {build.node},
            vector<NativeStateId> {}, build_inputs,
            vector<NativeSlotId> {}, NumericCast<uint32_t>(build_index));

        auto probe = Build(shape, filters, *node.left, left_needed);
        vector<NativeSlotId> probe_keys;
        for (const auto &condition : node.conditions) {
            probe_keys.push_back(
                RequireStageMultiJoinSlot(probe, condition.first));
        }
        vector<NativeSlotId> probe_payload;
        vector<StageMultiJoinColumn> probe_columns;
        for (const auto &column : needed_above) {
            if (StageMultiNodeContainsLeaf(*node.left,
                                           column.leaf_index)) {
                probe_columns.push_back(column);
                probe_payload.push_back(
                    RequireStageMultiJoinSlot(probe, column));
            }
        }
        if (probe_payload.size() > 8) {
            throw InvalidInputException(
                "correlated MIN probe payload exceeds eight columns");
        }
        StageMultiJoinPipeline result;
        vector<NativeSlotId> outputs;
        for (const auto &column : probe_columns) {
            const auto &type = NativeScanColumnType(
                *shape.leaves[column.leaf_index].get,
                column.scan_index);
            const auto slot = AddSlot(StageMultiJoinSlotType(type, true));
            outputs.push_back(slot);
            result.bindings.push_back({column, slot});
        }
        for (const auto &column : build_columns) {
            const auto &type = NativeScanColumnType(
                *shape.leaves[column.leaf_index].get,
                column.scan_index);
            const auto slot = AddSlot(StageMultiJoinSlotType(type, true));
            outputs.push_back(slot);
            result.bindings.push_back({column, slot});
        }
        const auto probe_index = probes.size();
        probes.emplace_back(state, probe_keys, probe_payload,
                            build_payload, outputs);
        const auto probe_stage = next_stage++;
        auto probe_inputs = probe_keys;
        probe_inputs.insert(probe_inputs.end(), probe_payload.begin(),
                            probe_payload.end());
        probe_inputs = Unique(std::move(probe_inputs));
        nodes.emplace_back(
            probe_stage, NativeStageKind::HASH_PROBE,
            vector<NativeStageId> {probe.node},
            vector<NativeStateId> {state}, probe_inputs, outputs,
            NumericCast<uint32_t>(probe_index));
        result.node = probe_stage;
        return result;
    }
};

unique_ptr<NativePlan> BuildStageCorrelatedMinTopNPlan(
    const StageCorrelatedMinTopNRoles &roles, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.output_types;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;
    plan->stage_requires_batch_bool_selection = true;

    vector<NativeTypedSlot> slots;
    vector<NativeStageNode> nodes;
    vector<NativeScanStageSpec> scans;
    vector<NativeEvaluateStageSpec> evaluations;
    vector<NativeHashBuildStageSpec> builds;
    vector<NativeHashProbeStageSpec> probes;
    vector<NativeGroupEncodeStageSpec> groups;
    vector<NativeGroupUpdateStageSpec> updates;
    vector<NativeGroupLookupStageSpec> lookups;
    vector<NativeRowTopNStageSpec> row_topns;
    NativeSlotId next_slot = 0;
    NativeStageId next_stage = 0;
    NativeStateId next_state = 0;
    StageCorrelatedMinBuildContext context {
        *plan, slots, nodes, scans, evaluations, builds, probes,
        1024ULL * 1024ULL,
        next_slot, next_stage, next_state};

    vector<StageMultiJoinColumn> min_needed;
    StageMultiJoinAddUnique(min_needed, roles.min_group);
    StageMultiJoinAddUnique(min_needed, roles.min_value);
    auto min_pipeline = context.Build(
        roles.min_shape, roles.min_filters, *roles.min_shape.root,
        min_needed);
    const auto min_key_slot = RequireStageMultiJoinSlot(
        min_pipeline, roles.min_group);
    const auto min_value_slot = RequireStageMultiJoinSlot(
        min_pipeline, roles.min_value);
    const auto group_state = next_state++;
    const auto aggregate_state = next_state++;
    const auto group_id_slot = context.AddSlot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    groups.emplace_back(group_state, vector<NativeSlotId> {min_key_slot},
                        group_id_slot, 10ULL * 1024ULL * 1024ULL);
    const auto group_stage = next_stage++;
    nodes.emplace_back(
        group_stage, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {min_pipeline.node},
        vector<NativeStateId> {}, vector<NativeSlotId> {min_key_slot},
        vector<NativeSlotId> {group_id_slot}, 0);
    const auto &min_type = NativeScanColumnType(
        *roles.min_shape.leaves[roles.min_value.leaf_index].get,
        roles.min_value.scan_index);
    const auto min_result_slot = context.AddSlot(
        StageMultiJoinSlotType(min_type, true));
    updates.emplace_back(
        aggregate_state, group_state, group_id_slot,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::MIN, min_value_slot,
            min_result_slot)});
    const auto update_stage = next_stage++;
    nodes.emplace_back(
        update_stage, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {group_stage},
        vector<NativeStateId> {group_state},
        vector<NativeSlotId> {group_id_slot, min_value_slot},
        vector<NativeSlotId> {min_result_slot}, 0);

    vector<StageMultiJoinColumn> outer_needed;
    StageMultiJoinAddUnique(outer_needed, roles.outer_lookup_key);
    StageMultiJoinAddUnique(outer_needed, roles.outer_value);
    for (const auto &column : roles.payloads) {
        StageMultiJoinAddUnique(outer_needed, column);
    }
    for (const auto &column : roles.order_keys) {
        StageMultiJoinAddUnique(outer_needed, column);
    }
    auto outer_pipeline = context.Build(
        roles.outer_shape, roles.outer_filters, *roles.outer_shape.root,
        outer_needed);
    const auto outer_key_slot = RequireStageMultiJoinSlot(
        outer_pipeline, roles.outer_lookup_key);
    const auto outer_value_slot = RequireStageMultiJoinSlot(
        outer_pipeline, roles.outer_value);
    const auto lookup_group_slot = context.AddSlot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, true));
    const auto lookup_min_slot = context.AddSlot(
        StageMultiJoinSlotType(min_type, true));
    lookups.emplace_back(
        group_state, aggregate_state, outer_key_slot, lookup_group_slot,
        vector<uint32_t> {0}, vector<NativeSlotId> {lookup_min_slot});
    const auto lookup_stage = next_stage++;
    nodes.emplace_back(
        lookup_stage, NativeStageKind::GROUP_LOOKUP,
        vector<NativeStageId> {outer_pipeline.node},
        vector<NativeStateId> {group_state, aggregate_state},
        vector<NativeSlotId> {outer_key_slot},
        vector<NativeSlotId> {lookup_group_slot, lookup_min_slot}, 0);

    const auto equality_slot = context.AddSlot(
        NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                            NativeStagePhysicalType::BOOL, true));
    NativeStageEvaluateRuntimeSpec equality;
    equality.stage_id = next_stage;
    equality.expression_input_slots = {outer_value_slot, lookup_min_slot};
    AddStageExpressionColumn(equality.expression_instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionColumn(equality.expression_instructions, 1,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionOp(equality.expression_instructions,
                         TQEX_EXPRESSION_OPCODE_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(equality, equality_slot, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    equality.predicate_slot = equality_slot;
    equality.intersect_selection = true;
    evaluations.emplace_back(
        vector<NativeSlotId> {outer_value_slot, lookup_min_slot},
        vector<NativeSlotId> {equality_slot}, equality_slot, true,
        NumericCast<uint32_t>(equality.expression_instructions.size()));
    const auto equality_stage = next_stage++;
    nodes.emplace_back(
        equality_stage, NativeStageKind::EVALUATE,
        vector<NativeStageId> {lookup_stage},
        vector<NativeStateId> {},
        vector<NativeSlotId> {outer_value_slot, lookup_min_slot},
        vector<NativeSlotId> {equality_slot},
        NumericCast<uint32_t>(evaluations.size() - 1));
    plan->stage_evaluate_runtime_specs.push_back(std::move(equality));

    vector<NativeStageOrderKeySpec> native_keys;
    vector<NativeSlotId> payload_slots;
    for (idx_t index = 0; index < roles.order_keys.size(); ++index) {
        native_keys.emplace_back(
            RequireStageMultiJoinSlot(outer_pipeline,
                                      roles.order_keys[index]),
            roles.order_descending[index],
            roles.order_nulls_first[index]);
    }
    for (const auto &payload : roles.payloads) {
        payload_slots.push_back(
            RequireStageMultiJoinSlot(outer_pipeline, payload));
    }
    vector<NativeSlotId> row_inputs;
    for (const auto &key : native_keys) {
        if (std::find(row_inputs.begin(), row_inputs.end(), key.slot) ==
            row_inputs.end()) {
            row_inputs.push_back(key.slot);
        }
    }
    for (auto payload : payload_slots) {
        if (std::find(row_inputs.begin(), row_inputs.end(), payload) ==
            row_inputs.end()) {
            row_inputs.push_back(payload);
        }
    }
    vector<NativeSlotId> public_slots;
    for (const auto &type : roles.output_types) {
        public_slots.push_back(
            context.AddSlot(StageMultiJoinSlotType(type, true)));
    }
    const auto row_state = next_state++;
    row_topns.emplace_back(
        row_state, native_keys, payload_slots, 100, 0,
        2ULL * 1024ULL * 1024ULL,
        20ULL * 1024ULL * 1024ULL * 1024ULL);
    const auto row_stage = next_stage++;
    nodes.emplace_back(
        row_stage, NativeStageKind::ROW_TOP_N,
        vector<NativeStageId> {equality_stage},
        vector<NativeStateId> {}, row_inputs, public_slots, 0);

    NativeStageGraphBudget budget(
        64, 256, 32, 2ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL, 100,
        20ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scans),
        std::move(evaluations), std::move(builds), std::move(probes),
        std::move(groups), std::move(updates), std::move(lookups),
        vector<NativeGlobalAggregateStageSpec> {},
        vector<NativeFinalOrderStageSpec> {},
        vector<NativeFinalProjectStageSpec> {}, row_stage,
        std::move(budget), vector<NativeScalarBroadcastStageSpec> {},
        std::move(row_topns));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "correlated MIN ROW_TOP_N stage graph validation failed";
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

} // namespace

NativePlanCandidate LowerStageCorrelatedMinTopN(
    const LogicalOperator &root) {
    StageCorrelatedMinTopNShape shape;
    StageCorrelatedMinTopNRoles roles;
    string error;
    if (!TryParseStageCorrelatedMinTopNRoles(
            root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error.empty()
                      ? "correlated MIN ROW_TOP_N shape is unsupported"
                      : error,
            "TOP_N/PROJECTION/FILTER/RIGHT_DELIM/correlated_min");
    }
    auto plan = BuildStageCorrelatedMinTopNPlan(roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/FILTER/RIGHT_DELIM/correlated_min/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete correlated MIN GROUP_LOOKUP and ROW_TOP_N lowered to a validated native stage graph",
        "TOP_N/PROJECTION/FILTER/RIGHT_DELIM/correlated_min/ROW_TOP_N");
    return result;
}

namespace {

struct StageCorrelatedExtremaBranch {
    StageMultiJoinRevenueShape shape;
    vector<StageMultiJoinLeafFilter> filters;
    StageMultiJoinColumn order_key;
    StageMultiJoinColumn supplier_key;
    StageMultiJoinColumn receipt_date;
    StageMultiJoinColumn commit_date;
    bool late_only = false;
};

struct StageCorrelatedExtremaTopNShape {
    const LogicalTopN *top_n = nullptr;
    const LogicalProjection *projection = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    const LogicalComparisonJoin *anti_join = nullptr;
    const LogicalComparisonJoin *semi_join = nullptr;
    StageCorrelatedExtremaBranch all_branch;
    StageCorrelatedExtremaBranch late_branch;
    StageMultiJoinRevenueShape outer_shape;
    vector<StageMultiJoinLeafFilter> outer_filters;
    StageMultiJoinColumn outer_order_key;
    StageMultiJoinColumn outer_supplier_key;
    StageMultiJoinColumn outer_receipt_date;
    StageMultiJoinColumn outer_commit_date;
    StageMultiJoinColumn supplier_name;
    bool count_descending = true;
    bool name_nulls_first = false;
};

bool TryStageCorrelatedExtremaResidual(
    const LogicalOperator *source,
    const StageMultiJoinRevenueShape &shape,
    StageMultiJoinColumn &left, StageMultiJoinColumn &right,
    string &error) {
    const LogicalOperator *current = source;
    const LogicalFilter *filter = nullptr;
    while (current &&
           (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
            current->type == LogicalOperatorType::LOGICAL_FILTER) &&
           current->children.size() == 1) {
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            if (filter) {
                error = "correlated extrema branch contains multiple residual filters";
                return false;
            }
            filter = &current->Cast<LogicalFilter>();
        }
        current = current->children[0].get();
    }
    if (!filter || filter->expressions.size() != 1 ||
        filter->expressions[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON) {
        error = "correlated extrema late branch requires one direct comparison";
        return false;
    }
    auto &comparison = filter->expressions[0]
                           ->Cast<BoundComparisonExpression>();
    if (comparison.GetExpressionType() !=
            ExpressionType::COMPARE_GREATERTHAN) {
        error = "correlated extrema late predicate must use greater-than";
        return false;
    }
    const auto *lhs = StripNativeCasts(comparison.left.get());
    const auto *rhs = StripNativeCasts(comparison.right.get());
    if (!lhs || !rhs || lhs->GetExpressionClass() !=
                             ExpressionClass::BOUND_COLUMN_REF ||
        rhs->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        !TryResolveStageMultiJoinColumn(
            lhs->Cast<BoundColumnRefExpression>(), shape, left, error) ||
        !TryResolveStageMultiJoinColumn(
            rhs->Cast<BoundColumnRefExpression>(), shape, right, error)) {
        error = "correlated extrema late predicate must compare two base columns";
        return false;
    }
    const auto &left_type = NativeScanColumnType(
        *shape.leaves[left.leaf_index].get, left.scan_index);
    const auto &right_type = NativeScanColumnType(
        *shape.leaves[right.leaf_index].get, right.scan_index);
    if (left_type != right_type || left_type.id() != LogicalTypeId::DATE ||
        left.leaf_index != right.leaf_index) {
        error = "correlated extrema late predicate requires same-scan DATE columns";
        return false;
    }
    return true;
}

bool TryParseStageCorrelatedExtremaBranch(
    const LogicalOperator *source, bool require_late,
    StageCorrelatedExtremaBranch &branch, string &error) {
    const LogicalOperator *current = source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "correlated extrema branch requires one delimiter comparison join";
        return false;
    }
    auto &join = current->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.predicate ||
        join.conditions.size() != 2) {
        error = "correlated extrema delimiter join requires equality and inequality keys";
        return false;
    }
    const bool left_delim = StageCorrelatedMinIsColumnData(
        current->children[0].get());
    const bool right_delim = StageCorrelatedMinIsColumnData(
        current->children[1].get());
    if (left_delim == right_delim) {
        error = "correlated extrema branch requires exactly one delimiter child";
        return false;
    }
    const auto *base_source = current->children[left_delim ? 1 : 0].get();
    branch.shape.aggregate_input = base_source;
    branch.shape.join_source = PeelStageCorrelatedMinUnary(base_source);
    if (!CollectStageMultiJoinTree(
            base_source, branch.shape, branch.shape.root, error) ||
        branch.shape.leaves.size() != 1 ||
        !ParseStageMultiJoinConditions(
            *branch.shape.root, branch.shape, error)) {
        return false;
    }
    bool saw_equal = false;
    bool saw_not_equal = false;
    for (const auto &condition : join.conditions) {
        const Expression *base_expression =
            left_delim ? condition.right.get() : condition.left.get();
        base_expression = StripNativeCasts(base_expression);
        if (!base_expression || base_expression->GetExpressionClass() !=
                                   ExpressionClass::BOUND_COLUMN_REF) {
            error = "correlated extrema delimiter key must resolve to a base column";
            return false;
        }
        StageMultiJoinColumn column;
        if (!TryResolveStageMultiJoinColumn(
                base_expression->Cast<BoundColumnRefExpression>(),
                branch.shape, column, error)) {
            return false;
        }
        if (condition.comparison == ExpressionType::COMPARE_EQUAL &&
            !saw_equal) {
            branch.order_key = column;
            saw_equal = true;
        } else if (condition.comparison ==
                       ExpressionType::COMPARE_NOTEQUAL &&
                   !saw_not_equal) {
            branch.supplier_key = column;
            saw_not_equal = true;
        } else {
            error = "correlated extrema delimiter predicates must be one equality and one inequality";
            return false;
        }
    }
    const auto &order_type = NativeScanColumnType(
        *branch.shape.leaves[branch.order_key.leaf_index].get,
        branch.order_key.scan_index);
    const auto &supplier_type = NativeScanColumnType(
        *branch.shape.leaves[branch.supplier_key.leaf_index].get,
        branch.supplier_key.scan_index);
    if (!saw_equal || !saw_not_equal || order_type != supplier_type ||
        (order_type.id() != LogicalTypeId::INTEGER &&
         order_type.id() != LogicalTypeId::BIGINT)) {
        error = "correlated extrema keys must share one exact integral type";
        return false;
    }
    StageMultiJoinRevenueRoles filter_roles;
    if (!ParseStageMultiJoinLeafFilters(branch.shape, filter_roles, error)) {
        return false;
    }
    branch.filters = std::move(filter_roles.leaf_filters);
    branch.late_only = require_late;
    if (require_late) {
        return TryStageCorrelatedExtremaResidual(
            base_source, branch.shape, branch.receipt_date,
            branch.commit_date, error);
    }
    const LogicalOperator *scan = base_source;
    while (scan->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           scan->children.size() == 1) {
        scan = scan->children[0].get();
    }
    if (scan->type == LogicalOperatorType::LOGICAL_FILTER) {
        error = "correlated extrema all-row branch must not carry a residual filter";
        return false;
    }
    return true;
}

bool StageCorrelatedExtremaSamePhysicalColumn(
    const StageCorrelatedExtremaBranch &left,
    const StageMultiJoinColumn &left_column,
    const StageCorrelatedExtremaBranch &right,
    const StageMultiJoinColumn &right_column) {
    if (!StageSameBoundTable(*left.shape.leaves[0].get,
                             *right.shape.leaves[0].get)) {
        return false;
    }
    return left.shape.leaves[0]
               .get->GetColumnIds()[left_column.scan_index]
               .GetPrimaryIndex() ==
           right.shape.leaves[0]
               .get->GetColumnIds()[right_column.scan_index]
               .GetPrimaryIndex();
}

bool TryMapStageCorrelatedExtremaOuterColumn(
    const StageCorrelatedExtremaBranch &source,
    const StageMultiJoinColumn &source_column,
    const StageMultiJoinRevenueShape &outer_shape,
    idx_t outer_leaf, StageMultiJoinColumn &result, string &error) {
    const auto &column_id = source.shape.leaves[0]
                                .get->GetColumnIds()[source_column.scan_index];
    auto scan_index = FindScanColumn(*outer_shape.leaves[outer_leaf].get,
                                     column_id.GetPrimaryIndex());
    if (!scan_index.IsValid()) {
        error = "correlated extrema outer scan omits a required physical column";
        return false;
    }
    result = StageMultiJoinColumn {outer_leaf, scan_index.GetIndex()};
    return true;
}

bool TryParseStageCorrelatedExtremaTopN(
    const LogicalOperator &root, StageCorrelatedExtremaTopNShape &shape,
    string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_TOP_N ||
        root.children.size() != 1) {
        return false;
    }
    shape.top_n = &root.Cast<LogicalTopN>();
    if (shape.top_n->limit != 100 || shape.top_n->offset != 0 ||
        shape.top_n->orders.size() != 2) {
        return false;
    }
    const LogicalOperator *current = root.children[0].get();
    if (current->type != LogicalOperatorType::LOGICAL_PROJECTION ||
        current->children.size() != 1) {
        return false;
    }
    shape.projection = &current->Cast<LogicalProjection>();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    if (shape.aggregate->groups.size() != 1 ||
        shape.aggregate->expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(*shape.aggregate, error)) {
        return false;
    }
    auto &count_expression = *shape.aggregate->expressions[0];
    if (count_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "correlated extrema result aggregate is not bound";
        return false;
    }
    auto &count = count_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(count.function.name, "count_star") ||
        count.IsDistinct() || count.filter || count.order_bys ||
        !count.children.empty()) {
        error = "correlated extrema result requires canonical COUNT_STAR";
        return false;
    }
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if ((current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
         current->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
        current->children.size() != 2) {
        return false;
    }
    shape.anti_join = &current->Cast<LogicalComparisonJoin>();
    if (shape.anti_join->join_type != JoinType::RIGHT_ANTI ||
        shape.anti_join->predicate ||
        shape.anti_join->conditions.size() != 2) {
        return false;
    }
    const LogicalOperator *semi_source = current->children[1].get();
    if ((semi_source->type !=
             LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
         semi_source->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
        semi_source->children.size() != 2) {
        error = "correlated extrema anti branch requires a nested RIGHT_SEMI";
        return false;
    }
    shape.semi_join = &semi_source->Cast<LogicalComparisonJoin>();
    if (shape.semi_join->join_type != JoinType::RIGHT_SEMI ||
        shape.semi_join->predicate ||
        shape.semi_join->conditions.size() != 2 ||
        !TryParseStageCorrelatedExtremaBranch(
            shape.semi_join->children[0].get(), false,
            shape.all_branch, error) ||
        !TryParseStageCorrelatedExtremaBranch(
            shape.anti_join->children[0].get(), true,
            shape.late_branch, error)) {
        return false;
    }
    if (!StageCorrelatedExtremaSamePhysicalColumn(
            shape.all_branch, shape.all_branch.order_key,
            shape.late_branch, shape.late_branch.order_key) ||
        !StageCorrelatedExtremaSamePhysicalColumn(
            shape.all_branch, shape.all_branch.supplier_key,
            shape.late_branch, shape.late_branch.supplier_key)) {
        error = "correlated extrema all/late branches use different key columns";
        return false;
    }

    const LogicalOperator *outer_source =
        shape.semi_join->children[1].get();
    shape.outer_shape.aggregate_input = outer_source;
    shape.outer_shape.join_source =
        PeelStageCorrelatedMinUnary(outer_source);
    if (!CollectStageMultiJoinTree(
            outer_source, shape.outer_shape, shape.outer_shape.root,
            error) ||
        shape.outer_shape.leaves.size() < 2 ||
        shape.outer_shape.leaves.size() > 8 ||
        !ParseStageMultiJoinConditions(
            *shape.outer_shape.root, shape.outer_shape, error)) {
        return false;
    }
    StageMultiJoinRevenueRoles outer_filter_roles;
    if (!ParseStageMultiJoinLeafFilters(
            shape.outer_shape, outer_filter_roles, error)) {
        return false;
    }
    shape.outer_filters = std::move(outer_filter_roles.leaf_filters);
    optional_idx fact_leaf;
    for (idx_t index = 0; index < shape.outer_shape.leaves.size(); ++index) {
        if (StageSameBoundTable(
                *shape.all_branch.shape.leaves[0].get,
                *shape.outer_shape.leaves[index].get)) {
            if (fact_leaf.IsValid()) {
                error = "correlated extrema outer fact mapping is ambiguous";
                return false;
            }
            fact_leaf = index;
        }
    }
    if (!fact_leaf.IsValid() ||
        !TryMapStageCorrelatedExtremaOuterColumn(
            shape.all_branch, shape.all_branch.order_key,
            shape.outer_shape, fact_leaf.GetIndex(),
            shape.outer_order_key, error) ||
        !TryMapStageCorrelatedExtremaOuterColumn(
            shape.all_branch, shape.all_branch.supplier_key,
            shape.outer_shape, fact_leaf.GetIndex(),
            shape.outer_supplier_key, error) ||
        !TryMapStageCorrelatedExtremaOuterColumn(
            shape.late_branch, shape.late_branch.receipt_date,
            shape.outer_shape, fact_leaf.GetIndex(),
            shape.outer_receipt_date, error) ||
        !TryMapStageCorrelatedExtremaOuterColumn(
            shape.late_branch, shape.late_branch.commit_date,
            shape.outer_shape, fact_leaf.GetIndex(),
            shape.outer_commit_date, error)) {
        return false;
    }
    StageMultiJoinColumn outer_residual_left;
    StageMultiJoinColumn outer_residual_right;
    if (!TryStageCorrelatedExtremaResidual(
            shape.outer_shape.leaves[fact_leaf.GetIndex()].source,
            shape.outer_shape, outer_residual_left,
            outer_residual_right, error) ||
        !(outer_residual_left == shape.outer_receipt_date) ||
        !(outer_residual_right == shape.outer_commit_date)) {
        error = "correlated extrema outer late predicate differs from its anti branch";
        return false;
    }

    const auto *group_expression = ResolveStageSemiUnaryExpression(
        *shape.aggregate->groups[0], *shape.aggregate_input,
        *shape.anti_join, error);
    group_expression = StripInternalGroupedKeyWrappers(group_expression);
    if (!group_expression || group_expression->GetExpressionClass() !=
                               ExpressionClass::BOUND_COLUMN_REF ||
        !TryResolveStageMultiJoinColumn(
            group_expression->Cast<BoundColumnRefExpression>(),
            shape.outer_shape, shape.supplier_name, error) ||
        NativeScanColumnType(
            *shape.outer_shape.leaves[shape.supplier_name.leaf_index].get,
            shape.supplier_name.scan_index).id() !=
            LogicalTypeId::VARCHAR) {
        error = "correlated extrema group must resolve to one VARCHAR base column";
        return false;
    }
    if (shape.projection->expressions.size() != 2) {
        error = "correlated extrema public projection requires group and count";
        return false;
    }
    vector<idx_t> public_sources;
    for (const auto &expression : shape.projection->expressions) {
        idx_t source = 0;
        if (!TryResolveStageAggregateOutput(
                *expression, *shape.projection->children[0],
                *shape.aggregate,
                source, error)) {
            return false;
        }
        public_sources.push_back(source);
    }
    if (public_sources != vector<idx_t> {0, 1}) {
        error = "correlated extrema public output must be group then count";
        return false;
    }
    vector<idx_t> order_sources;
    for (const auto &order : shape.top_n->orders) {
        idx_t source = 0;
        if (!TryResolveStageAggregateOutput(
                *order.expression, *shape.projection,
                *shape.aggregate, source, error)) {
            return false;
        }
        order_sources.push_back(source);
    }
    if (order_sources != vector<idx_t> {1, 0} ||
        shape.top_n->orders[0].type != OrderType::DESCENDING ||
        shape.top_n->orders[1].type != OrderType::ASCENDING) {
        error = "correlated extrema Top100 must order count DESC then group ASC";
        return false;
    }
    shape.count_descending = true;
    shape.name_nulls_first =
        shape.top_n->orders[1].null_order ==
        OrderByNullType::NULLS_FIRST;
    return true;
}

struct StageCorrelatedExtremaState {
    NativeStateId group_state = NATIVE_STAGE_INVALID_ID;
    NativeStateId aggregate_state = NATIVE_STAGE_INVALID_ID;
};

unique_ptr<NativePlan> BuildStageCorrelatedExtremaTopNPlan(
    const StageCorrelatedExtremaTopNShape &shape, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = {LogicalType::VARCHAR, LogicalType::BIGINT};
    plan->supports_gpu = true;
    plan->supports_hybrid = true;
    plan->stage_requires_batch_bool_selection = true;

    vector<NativeTypedSlot> slots;
    vector<NativeStageNode> nodes;
    vector<NativeScanStageSpec> scans;
    vector<NativeEvaluateStageSpec> evaluations;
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
    StageCorrelatedMinBuildContext context {
        *plan, slots, nodes, scans, evaluations, builds, probes,
        64ULL * 1024ULL,
        next_slot, next_stage, next_state};

    const auto append_date_filter = [&] (
        StageMultiJoinPipeline pipeline,
        const StageMultiJoinColumn &receipt,
        const StageMultiJoinColumn &commit) {
        const auto receipt_slot = RequireStageMultiJoinSlot(pipeline, receipt);
        const auto commit_slot = RequireStageMultiJoinSlot(pipeline, commit);
        const auto predicate_slot = context.AddSlot(
            NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                                NativeStagePhysicalType::BOOL, true));
        NativeStageEvaluateRuntimeSpec runtime;
        runtime.stage_id = next_stage;
        runtime.expression_input_slots = {receipt_slot, commit_slot};
        AddStageExpressionColumn(runtime.expression_instructions, 0,
                                 TQEX_EXPRESSION_SCALAR_DATE);
        AddStageExpressionColumn(runtime.expression_instructions, 1,
                                 TQEX_EXPRESSION_SCALAR_DATE);
        AddStageExpressionOp(runtime.expression_instructions,
                             TQEX_EXPRESSION_OPCODE_GREATER_THAN,
                             TQEX_EXPRESSION_SCALAR_BOOL);
        AddStageExpressionOutput(runtime, predicate_slot, 0,
                                 TQEX_EXPRESSION_SCALAR_BOOL);
        runtime.predicate_slot = predicate_slot;
        runtime.intersect_selection = true;
        const auto spec_index = evaluations.size();
        evaluations.emplace_back(
            vector<NativeSlotId> {receipt_slot, commit_slot},
            vector<NativeSlotId> {predicate_slot}, predicate_slot, true,
            NumericCast<uint32_t>(runtime.expression_instructions.size()));
        const auto stage = next_stage++;
        nodes.emplace_back(
            stage, NativeStageKind::EVALUATE,
            vector<NativeStageId> {pipeline.node},
            vector<NativeStateId> {},
            vector<NativeSlotId> {receipt_slot, commit_slot},
            vector<NativeSlotId> {predicate_slot},
            NumericCast<uint32_t>(spec_index));
        plan->stage_evaluate_runtime_specs.push_back(std::move(runtime));
        pipeline.node = stage;
        return pipeline;
    };

    const auto build_extrema = [&] (
        const StageCorrelatedExtremaBranch &branch) {
        vector<StageMultiJoinColumn> needed;
        StageMultiJoinAddUnique(needed, branch.order_key);
        StageMultiJoinAddUnique(needed, branch.supplier_key);
        if (branch.late_only) {
            StageMultiJoinAddUnique(needed, branch.receipt_date);
            StageMultiJoinAddUnique(needed, branch.commit_date);
        }
        auto pipeline = context.Build(
            branch.shape, branch.filters, *branch.shape.root, needed);
        if (branch.late_only) {
            pipeline = append_date_filter(
                std::move(pipeline), branch.receipt_date,
                branch.commit_date);
        }
        const auto order_slot = RequireStageMultiJoinSlot(
            pipeline, branch.order_key);
        const auto supplier_slot = RequireStageMultiJoinSlot(
            pipeline, branch.supplier_key);
        StageCorrelatedExtremaState result;
        result.group_state = next_state++;
        result.aggregate_state = next_state++;
        const auto group_id_slot = context.AddSlot(
            NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                NativeStagePhysicalType::INT64, false));
        const auto group_spec_index = groups.size();
        groups.emplace_back(
            result.group_state, vector<NativeSlotId> {order_slot},
            group_id_slot, 16ULL * 1024ULL * 1024ULL);
        const auto group_stage = next_stage++;
        nodes.emplace_back(
            group_stage, NativeStageKind::GROUP_ENCODE,
            vector<NativeStageId> {pipeline.node},
            vector<NativeStateId> {}, vector<NativeSlotId> {order_slot},
            vector<NativeSlotId> {group_id_slot},
            NumericCast<uint32_t>(group_spec_index));
        const auto &supplier_type = NativeScanColumnType(
            *branch.shape.leaves[branch.supplier_key.leaf_index].get,
            branch.supplier_key.scan_index);
        const auto min_slot = context.AddSlot(
            StageMultiJoinSlotType(supplier_type, true));
        const auto max_slot = context.AddSlot(
            StageMultiJoinSlotType(supplier_type, true));
        const auto update_spec_index = updates.size();
        updates.emplace_back(
            result.aggregate_state, result.group_state, group_id_slot,
            vector<NativeStageAggregateSpec> {
                NativeStageAggregateSpec(NativeStageAggregateKind::MIN,
                                         supplier_slot, min_slot),
                NativeStageAggregateSpec(NativeStageAggregateKind::MAX,
                                         supplier_slot, max_slot)});
        const auto update_stage = next_stage++;
        nodes.emplace_back(
            update_stage, NativeStageKind::GROUP_UPDATE,
            vector<NativeStageId> {group_stage},
            vector<NativeStateId> {result.group_state},
            vector<NativeSlotId> {group_id_slot, supplier_slot},
            vector<NativeSlotId> {min_slot, max_slot},
            NumericCast<uint32_t>(update_spec_index));
        return result;
    };

    const auto all_state = build_extrema(shape.all_branch);
    const auto late_state = build_extrema(shape.late_branch);

    vector<StageMultiJoinColumn> outer_needed {
        shape.outer_order_key, shape.outer_supplier_key,
        shape.outer_receipt_date, shape.outer_commit_date,
        shape.supplier_name};
    auto outer = context.Build(
        shape.outer_shape, shape.outer_filters, *shape.outer_shape.root,
        outer_needed);
    outer = append_date_filter(
        std::move(outer), shape.outer_receipt_date,
        shape.outer_commit_date);
    const auto order_slot = RequireStageMultiJoinSlot(
        outer, shape.outer_order_key);
    const auto supplier_slot = RequireStageMultiJoinSlot(
        outer, shape.outer_supplier_key);
    const auto name_slot = RequireStageMultiJoinSlot(
        outer, shape.supplier_name);

    const auto add_lookup = [&] (
        StageMultiJoinPipeline pipeline,
        const StageCorrelatedExtremaState &state,
        NativeSlotId &min_slot, NativeSlotId &max_slot) {
        const auto group_id_slot = context.AddSlot(
            NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                NativeStagePhysicalType::INT64, true));
        const auto &supplier_type = NativeScanColumnType(
            *shape.outer_shape
                 .leaves[shape.outer_supplier_key.leaf_index]
                 .get,
            shape.outer_supplier_key.scan_index);
        min_slot = context.AddSlot(
            StageMultiJoinSlotType(supplier_type, true));
        max_slot = context.AddSlot(
            StageMultiJoinSlotType(supplier_type, true));
        const auto lookup_index = lookups.size();
        lookups.emplace_back(
            state.group_state, state.aggregate_state, order_slot,
            group_id_slot, vector<uint32_t> {0, 1},
            vector<NativeSlotId> {min_slot, max_slot});
        const auto stage = next_stage++;
        nodes.emplace_back(
            stage, NativeStageKind::GROUP_LOOKUP,
            vector<NativeStageId> {pipeline.node},
            vector<NativeStateId> {state.group_state,
                                   state.aggregate_state},
            vector<NativeSlotId> {order_slot},
            vector<NativeSlotId> {group_id_slot, min_slot, max_slot},
            NumericCast<uint32_t>(lookup_index));
        pipeline.node = stage;
        return pipeline;
    };
    NativeSlotId all_min = NATIVE_STAGE_INVALID_ID;
    NativeSlotId all_max = NATIVE_STAGE_INVALID_ID;
    NativeSlotId late_min = NATIVE_STAGE_INVALID_ID;
    NativeSlotId late_max = NATIVE_STAGE_INVALID_ID;
    outer = add_lookup(std::move(outer), all_state, all_min, all_max);
    outer = add_lookup(std::move(outer), late_state, late_min, late_max);

    const auto eligibility_slot = context.AddSlot(
        NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                            NativeStagePhysicalType::BOOL, true));
    NativeStageEvaluateRuntimeSpec eligibility;
    eligibility.stage_id = next_stage;
    eligibility.expression_input_slots = {
        supplier_slot, all_min, all_max, late_min, late_max};
    auto &instructions = eligibility.expression_instructions;
    AddStageExpressionColumn(instructions, 1,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_NOT_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 2,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_NOT_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 3,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 4,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(eligibility, eligibility_slot, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    eligibility.predicate_slot = eligibility_slot;
    eligibility.intersect_selection = true;
    const auto eligibility_index = evaluations.size();
    evaluations.emplace_back(
        eligibility.expression_input_slots,
        vector<NativeSlotId> {eligibility_slot}, eligibility_slot, true,
        NumericCast<uint32_t>(instructions.size()));
    const auto eligibility_stage = next_stage++;
    nodes.emplace_back(
        eligibility_stage, NativeStageKind::EVALUATE,
        vector<NativeStageId> {outer.node}, vector<NativeStateId> {},
        eligibility.expression_input_slots,
        vector<NativeSlotId> {eligibility_slot},
        NumericCast<uint32_t>(eligibility_index));
    plan->stage_evaluate_runtime_specs.push_back(std::move(eligibility));

    const auto output_group_state = next_state++;
    const auto output_aggregate_state = next_state++;
    const auto output_group_id = context.AddSlot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    const auto output_group_index = groups.size();
    groups.emplace_back(
        output_group_state, vector<NativeSlotId> {name_slot},
        output_group_id, 256ULL * 1024ULL);
    const auto output_group_stage = next_stage++;
    nodes.emplace_back(
        output_group_stage, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {eligibility_stage},
        vector<NativeStateId> {}, vector<NativeSlotId> {name_slot},
        vector<NativeSlotId> {output_group_id},
        NumericCast<uint32_t>(output_group_index));
    const auto count_slot = context.AddSlot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    const auto output_update_index = updates.size();
    updates.emplace_back(
        output_aggregate_state, output_group_state, output_group_id,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::COUNT_STAR,
            NATIVE_STAGE_INVALID_ID, count_slot)});
    const auto output_update_stage = next_stage++;
    nodes.emplace_back(
        output_update_stage, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {output_group_stage},
        vector<NativeStateId> {output_group_state},
        vector<NativeSlotId> {output_group_id},
        vector<NativeSlotId> {count_slot},
        NumericCast<uint32_t>(output_update_index));
    const auto selected_slot = context.AddSlot(
        NativeStageSlotType(NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false));
    orders.emplace_back(
        vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(count_slot, true, false),
            NativeStageOrderKeySpec(name_slot, false,
                                    shape.name_nulls_first)},
        selected_slot, 100, 0, true);
    const auto order_stage = next_stage++;
    nodes.emplace_back(
        order_stage, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {output_update_stage},
        vector<NativeStateId> {output_group_state,
                               output_aggregate_state},
        vector<NativeSlotId> {count_slot, name_slot},
        vector<NativeSlotId> {selected_slot}, 0);
    const auto public_name = context.AddSlot(
        StageMultiJoinSlotType(LogicalType::VARCHAR, true));
    const auto public_count = context.AddSlot(
        StageMultiJoinSlotType(LogicalType::BIGINT, false));
    projects.emplace_back(
        selected_slot, vector<NativeSlotId> {name_slot, count_slot},
        vector<NativeSlotId> {public_name, public_count});
    const auto project_stage = next_stage++;
    nodes.emplace_back(
        project_stage, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {order_stage}, vector<NativeStateId> {},
        vector<NativeSlotId> {selected_slot, name_slot, count_slot},
        vector<NativeSlotId> {public_name, public_count}, 0);

    NativeStageGraphBudget budget(
        64, 256, 32, 2ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL, 100,
        20ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scans),
        std::move(evaluations), std::move(builds), std::move(probes),
        std::move(groups), std::move(updates), std::move(lookups),
        vector<NativeGlobalAggregateStageSpec> {}, std::move(orders),
        std::move(projects), project_stage, std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "correlated extrema Top100 stage graph validation failed";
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

} // namespace

bool IsStageCorrelatedExtremaTopNCandidate(const LogicalOperator &root) {
    StageCorrelatedExtremaTopNShape shape;
    string error;
    return TryParseStageCorrelatedExtremaTopN(root, shape, error);
}

namespace {

bool LooksLikeStageCorrelatedExtremaTopN(const LogicalOperator &root) {
    return root.type == LogicalOperatorType::LOGICAL_TOP_N &&
           root.children.size() == 1 &&
           root.Cast<LogicalTopN>().orders.size() == 2;
}

} // namespace

NativePlanCandidate LowerStageCorrelatedExtremaTopN(
    const LogicalOperator &root) {
    StageCorrelatedExtremaTopNShape shape;
    string error;
    if (!TryParseStageCorrelatedExtremaTopN(root, shape, error)) {
        return UnsupportedExpression(
            root, error.empty()
                      ? "correlated extrema Top100 shape is unsupported"
                      : error,
            "TOP_N/COUNT/RIGHT_ANTI/RIGHT_SEMI/correlated_extrema");
    }
    auto plan = BuildStageCorrelatedExtremaTopNPlan(shape, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/COUNT/RIGHT_ANTI/RIGHT_SEMI/correlated_extrema/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete correlated MIN/MAX extrema lookups and mixed COUNT/VARCHAR Top100 lowered to a validated native stage graph",
        "TOP_N/COUNT/RIGHT_ANTI/RIGHT_SEMI/GROUP_LOOKUP/FINAL_ORDER");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
