// SPDX-License-Identifier: Apache-2.0
// Stage-graph correlated semi-join and mark-distinct Top-N lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

struct StageCorrelatedSemiShape {
    const LogicalProjection *outer_projection = nullptr;
    const LogicalOrder *order = nullptr;
    const LogicalOperator *ordered_source = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    const LogicalComparisonJoin *delim_join = nullptr;
    const LogicalOperator *delim_output_source = nullptr;
    const LogicalComparisonJoin *actual_join = nullptr;
    const LogicalOperator *probe_source = nullptr;
    const LogicalFilter *probe_filter = nullptr;
    const LogicalGet *probe_get = nullptr;
    const LogicalOperator *build_source = nullptr;
    const LogicalGet *build_get = nullptr;
    const LogicalDelimGet *delim_get = nullptr;
};

struct StageCorrelatedSemiRoles {
    idx_t build_key = 0;
    idx_t build_group = 0;
    idx_t build_date = 0;
    idx_t probe_key = 0;
    idx_t probe_commit = 0;
    idx_t probe_receipt = 0;
    date_t date_lower;
    date_t date_upper;
    bool order_nulls_first = false;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
};

enum StageCorrelatedSemiSlot : NativeSlotId {
    SEMI_BUILD_KEY = 0,
    SEMI_BUILD_GROUP = 1,
    SEMI_BUILD_DATE = 2,
    SEMI_BUILD_PREDICATE = 3,
    SEMI_PROBE_KEY = 4,
    SEMI_PROBE_COMMIT = 5,
    SEMI_PROBE_RECEIPT = 6,
    SEMI_PROBE_PREDICATE = 7,
    SEMI_MATCHED_BUILD_GROUP = 8,
    SEMI_GROUP_ID = 9,
    SEMI_COUNT = 10,
    SEMI_SELECTED_GROUP_ID = 11,
    SEMI_PUBLIC_GROUP = 12,
    SEMI_PUBLIC_COUNT = 13,
};

enum StageCorrelatedSemiStage : NativeStageId {
    SEMI_BUILD_SCAN = 0,
    SEMI_BUILD_EVALUATE = 1,
    SEMI_HASH_BUILD = 2,
    SEMI_PROBE_SCAN = 3,
    SEMI_PROBE_EVALUATE = 4,
    SEMI_HASH_PROBE = 5,
    SEMI_GROUP_ENCODE = 6,
    SEMI_GROUP_UPDATE = 7,
    SEMI_FINAL_ORDER = 8,
    SEMI_FINAL_PROJECT = 9,
};

constexpr NativeStateId SEMI_JOIN_STATE = 0;

constexpr NativeStateId SEMI_GROUP_STATE = 1;

constexpr NativeStateId SEMI_AGGREGATE_STATE = 2;

} // namespace

const Expression *ResolveStageSemiUnaryExpression(
    const Expression &expression, const LogicalOperator &source,
    const LogicalOperator &stop, string &error) {
    const Expression *current_expression =
        StripInternalGroupedKeyWrappers(&expression);
    const LogicalOperator *current_source = &source;
    while (current_source != &stop) {
        if (!current_source || current_source->children.size() != 1) {
            error = "correlated SEMI wrapper is not unary";
            return nullptr;
        }
        if (current_source->type == LogicalOperatorType::LOGICAL_FILTER) {
            if (!current_expression ||
                current_expression->GetExpressionClass() !=
                    ExpressionClass::BOUND_COLUMN_REF) {
                error = "correlated SEMI filter wrapper requires a direct column";
                return nullptr;
            }
            auto &reference =
                current_expression->Cast<BoundColumnRefExpression>();
            auto bindings = const_cast<LogicalOperator *>(current_source)
                                ->GetColumnBindings();
            if (reference.depth != 0 ||
                std::find(bindings.begin(), bindings.end(),
                          reference.binding) == bindings.end()) {
                error = "correlated SEMI filter removes the referenced column";
                return nullptr;
            }
            current_source = current_source->children[0].get();
            continue;
        }
        if (current_source->type !=
            LogicalOperatorType::LOGICAL_PROJECTION) {
            error = "correlated SEMI path contains an unsupported wrapper";
            return nullptr;
        }
        if (!current_expression ||
            current_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "correlated SEMI projection input is not a direct column";
            return nullptr;
        }
        auto &reference =
            current_expression->Cast<BoundColumnRefExpression>();
        auto &projection = current_source->Cast<LogicalProjection>();
        if (reference.depth != 0 ||
            reference.binding.table_index != projection.table_index ||
            reference.binding.column_index >= projection.expressions.size()) {
            error = "correlated SEMI column is outside its projection";
            return nullptr;
        }
        current_expression = StripInternalGroupedKeyWrappers(
            projection.expressions[reference.binding.column_index].get());
        current_source = current_source->children[0].get();
    }
    if (!current_expression) {
        error = "correlated SEMI expression resolved to an empty wrapper";
    }
    return current_expression;
}

namespace {

bool TryResolveStageSemiScanColumn(
    const Expression &expression, const LogicalOperator &source,
    const LogicalGet &get, idx_t &scan_index, string &error) {
    const auto *stripped = StripInternalGroupedKeyWrappers(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "correlated SEMI scan input must be a direct column";
        return false;
    }
    return TryResolveGroupedScanBinding(
        source, stripped->Cast<BoundColumnRefExpression>(), get, scan_index,
        error);
}

bool TryParseStageCorrelatedSemiShape(const LogicalOperator &root,
                                      StageCorrelatedSemiShape &shape,
                                      string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "correlated SEMI outer projection must be unary";
            return false;
        }
        shape.outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        error = "correlated SEMI grouped plan requires a unary ORDER BY";
        return false;
    }
    shape.order = &current->Cast<LogicalOrder>();
    shape.ordered_source = current->children[0].get();
    current = shape.ordered_source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "correlated SEMI grouped output projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "correlated SEMI plan requires one grouped aggregate";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "correlated SEMI aggregate input projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_DELIM_JOIN ||
        current->children.size() != 2) {
        error = "correlated SEMI plan requires one binary delimiter join";
        return false;
    }
    shape.delim_join = &current->Cast<LogicalComparisonJoin>();
    shape.delim_output_source = current->children[0].get();
    shape.build_source = current->children[1].get();
    shape.build_get = FindStageUnaryBaseGet(*shape.build_source, nullptr);
    if (!shape.build_get) {
        error = "correlated SEMI build side must resolve to one base scan";
        return false;
    }

    current = shape.delim_output_source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "correlated SEMI delimiter projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "correlated SEMI delimiter branch requires one comparison join";
        return false;
    }
    shape.actual_join = &current->Cast<LogicalComparisonJoin>();
    const LogicalOperator *left = current->children[0].get();
    const LogicalOperator *right = current->children[1].get();
    const LogicalFilter *left_filter = nullptr;
    const LogicalFilter *right_filter = nullptr;
    const auto *left_get = FindStageUnaryBaseGet(*left, &left_filter);
    const auto *right_get = FindStageUnaryBaseGet(*right, &right_filter);
    const auto *left_delim = left->type ==
                                     LogicalOperatorType::LOGICAL_DELIM_GET
                                 ? &left->Cast<LogicalDelimGet>()
                                 : nullptr;
    const auto *right_delim = right->type ==
                                      LogicalOperatorType::LOGICAL_DELIM_GET
                                  ? &right->Cast<LogicalDelimGet>()
                                  : nullptr;
    if (left_delim && right_get && right_filter && !left_filter) {
        shape.delim_get = left_delim;
        shape.probe_source = right;
        shape.probe_filter = right_filter;
        shape.probe_get = right_get;
    } else if (right_delim && left_get && left_filter && !right_filter) {
        shape.delim_get = right_delim;
        shape.probe_source = left;
        shape.probe_filter = left_filter;
        shape.probe_get = left_get;
    } else {
        error = "correlated SEMI actual join requires one filtered scan and one delimiter input";
        return false;
    }
    return true;
}

bool TryParseStageCorrelatedSemiJoinRoles(
    const StageCorrelatedSemiShape &shape, StageCorrelatedSemiRoles &roles,
    string &error) {
    auto &delim_join = *shape.delim_join;
    auto &actual_join = *shape.actual_join;
    if (delim_join.join_type != JoinType::RIGHT_SEMI ||
        !delim_join.delim_flipped ||
        delim_join.conditions.size() != 1 || delim_join.predicate ||
        delim_join.conditions[0].comparison !=
            ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
        delim_join.duplicate_eliminated_columns.size() != 1) {
        error = "correlated SEMI delimiter join must be one-key RIGHT_SEMI correlation";
        return false;
    }
    if (actual_join.join_type != JoinType::INNER ||
        actual_join.conditions.size() != 1 || actual_join.predicate ||
        actual_join.conditions[0].comparison !=
            ExpressionType::COMPARE_EQUAL) {
        error = "correlated SEMI actual predicate must be one SQL equality";
        return false;
    }
    if (shape.delim_get->chunk_types.size() != 1 ||
        shape.delim_get->chunk_types[0].id() != LogicalTypeId::BIGINT ||
        !shape.delim_get->children.empty()) {
        error = "correlated SEMI delimiter input must expose one BIGINT key";
        return false;
    }
    const auto delim_bindings =
        const_cast<LogicalDelimGet *>(shape.delim_get)->GetColumnBindings();
    if (delim_bindings.size() != 1) {
        error = "correlated SEMI delimiter binding arity differs";
        return false;
    }

    const auto &actual_condition = actual_join.conditions[0];
    const Expression *actual_probe = nullptr;
    const Expression *actual_delim = nullptr;
    idx_t left_probe_index = 0;
    idx_t right_probe_index = 0;
    string left_error;
    string right_error;
    const bool left_is_probe = TryResolveStageSemiScanColumn(
        *actual_condition.left, *shape.probe_source, *shape.probe_get,
        left_probe_index, left_error);
    const bool right_is_probe = TryResolveStageSemiScanColumn(
        *actual_condition.right, *shape.probe_source, *shape.probe_get,
        right_probe_index, right_error);
    if (left_is_probe == right_is_probe) {
        error = "correlated SEMI equality must connect probe and delimiter keys";
        return false;
    }
    if (left_is_probe) {
        actual_probe = actual_condition.left.get();
        actual_delim = actual_condition.right.get();
        roles.probe_key = left_probe_index;
    } else {
        actual_probe = actual_condition.right.get();
        actual_delim = actual_condition.left.get();
        roles.probe_key = right_probe_index;
    }
    (void)actual_probe;
    const auto *actual_delim_column =
        StripInternalGroupedKeyWrappers(actual_delim);
    if (!actual_delim_column ||
        actual_delim_column->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        actual_delim_column->Cast<BoundColumnRefExpression>().depth != 0 ||
        actual_delim_column->Cast<BoundColumnRefExpression>().binding !=
            delim_bindings[0] ||
        NativeScanColumnType(*shape.probe_get, roles.probe_key).id() !=
            LogicalTypeId::BIGINT) {
        error = "correlated SEMI equality does not use its sole delimiter BIGINT key";
        return false;
    }

    const auto &correlation = delim_join.conditions[0];
    idx_t left_build_index = 0;
    idx_t right_build_index = 0;
    string left_build_error;
    string right_build_error;
    const bool left_is_build = TryResolveStageSemiScanColumn(
        *correlation.left, *shape.build_source, *shape.build_get,
        left_build_index, left_build_error);
    const bool right_is_build = TryResolveStageSemiScanColumn(
        *correlation.right, *shape.build_source, *shape.build_get,
        right_build_index, right_build_error);
    if (left_is_build == right_is_build) {
        error = "correlated SEMI delimiter condition must connect candidate and inner keys";
        return false;
    }
    const Expression *inner_correlation =
        left_is_build ? correlation.right.get() : correlation.left.get();
    roles.build_key = left_is_build ? left_build_index : right_build_index;
    const auto *resolved_inner = ResolveStageSemiUnaryExpression(
        *inner_correlation, *shape.delim_output_source, *shape.actual_join,
        error);
    if (!resolved_inner ||
        resolved_inner->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        resolved_inner->Cast<BoundColumnRefExpression>().depth != 0 ||
        NativeScanColumnType(*shape.build_get, roles.build_key).id() !=
            LogicalTypeId::BIGINT) {
        error = "correlated SEMI inner key is not the candidate delimiter key";
        return false;
    }
    const auto resolved_inner_binding =
        resolved_inner->Cast<BoundColumnRefExpression>().binding;
    const auto actual_probe_binding =
        StripInternalGroupedKeyWrappers(actual_probe)
            ->Cast<BoundColumnRefExpression>()
            .binding;
    if (resolved_inner_binding != delim_bindings[0] &&
        resolved_inner_binding != actual_probe_binding) {
        error = "correlated SEMI inner key is not equality-equivalent to its delimiter key";
        return false;
    }
    idx_t duplicate_build_index = 0;
    if (!TryResolveStageSemiScanColumn(
            *delim_join.duplicate_eliminated_columns[0],
            *shape.build_source, *shape.build_get, duplicate_build_index,
            error) ||
        duplicate_build_index != roles.build_key ||
        delim_join.duplicate_eliminated_columns[0]->return_type.id() !=
            LogicalTypeId::BIGINT ||
        delim_join.duplicate_eliminated_columns[0]->return_type !=
            shape.delim_get->chunk_types[0]) {
        error = "correlated SEMI duplicate-eliminated key must be the direct candidate BIGINT key";
        return false;
    }
    return true;
}

bool TryParseStageCorrelatedSemiFilters(
    const StageCorrelatedSemiShape &shape, StageCorrelatedSemiRoles &roles,
    string &error) {
    if (!shape.probe_get->table_filters.filters.empty() ||
        shape.probe_filter->expressions.size() != 1 ||
        shape.probe_filter->children.size() != 1 ||
        shape.probe_filter->projection_map.size() != 1) {
        error = "correlated SEMI probe requires one direct residual predicate";
        return false;
    }
    auto &filter_child = *shape.probe_filter->children[0];
    const auto child_bindings =
        const_cast<LogicalOperator &>(filter_child).GetColumnBindings();
    const auto exposed_bindings =
        const_cast<LogicalFilter *>(shape.probe_filter)->GetColumnBindings();
    const auto mapped_output = shape.probe_filter->projection_map[0];
    if (mapped_output >= child_bindings.size() ||
        mapped_output >= filter_child.types.size() ||
        exposed_bindings.size() != 1 ||
        exposed_bindings[0] != child_bindings[mapped_output]) {
        error = "correlated SEMI probe projection map is not one exact child binding";
        return false;
    }
    BoundColumnRefExpression mapped_key(filter_child.types[mapped_output],
                                        child_bindings[mapped_output]);
    idx_t mapped_key_index = 0;
    if (!TryResolveStageSemiScanColumn(
            mapped_key, filter_child, *shape.probe_get, mapped_key_index,
            error) ||
        mapped_key_index != roles.probe_key) {
        error = "correlated SEMI probe projection map does not expose its exact join key";
        return false;
    }
    const auto *residual = StripInternalGroupedKeyWrappers(
        shape.probe_filter->expressions[0].get());
    if (!residual || residual->GetExpressionClass() !=
                         ExpressionClass::BOUND_COMPARISON) {
        error = "correlated SEMI probe residual must be a direct comparison";
        return false;
    }
    auto &comparison = residual->Cast<BoundComparisonExpression>();
    if (comparison.GetExpressionType() != ExpressionType::COMPARE_LESSTHAN ||
        !TryResolveStageSemiScanColumn(
            *comparison.left, filter_child,
            *shape.probe_get,
            roles.probe_commit, error) ||
        !TryResolveStageSemiScanColumn(
            *comparison.right, filter_child,
            *shape.probe_get,
            roles.probe_receipt, error) ||
        roles.probe_commit == roles.probe_receipt ||
        NativeScanColumnType(*shape.probe_get, roles.probe_commit).id() !=
            LogicalTypeId::DATE ||
        NativeScanColumnType(*shape.probe_get, roles.probe_receipt).id() !=
            LogicalTypeId::DATE) {
        error = "correlated SEMI probe residual must be direct DATE < DATE";
        return false;
    }

    if (shape.build_get->table_filters.filters.size() != 1) {
        error = "correlated SEMI candidate requires one pushed date window";
        return false;
    }
    auto &entry = *shape.build_get->table_filters.filters.begin();
    auto date_index = FindScanColumn(*shape.build_get, entry.first);
    bool saw_lower = false;
    bool saw_upper = false;
    if (!date_index.IsValid() ||
        NativeScanColumnType(*shape.build_get, date_index.GetIndex()).id() !=
            LogicalTypeId::DATE ||
        entry.second->filter_type == TableFilterType::OPTIONAL_FILTER ||
        !ParseStageDateWindow(*entry.second, saw_lower, saw_upper,
                              roles.date_lower, roles.date_upper) ||
        !saw_lower || !saw_upper ||
        roles.date_lower.days >= roles.date_upper.days) {
        error = "correlated SEMI candidate window must be DATE [lower, upper)";
        return false;
    }
    roles.build_date = date_index.GetIndex();
    return true;
}

bool TryParseStageCorrelatedSemiGroupedRoles(
    const LogicalOperator &root, const StageCorrelatedSemiShape &shape,
    StageCorrelatedSemiRoles &roles, string &error) {
    auto &aggregate = *shape.aggregate;
    if (aggregate.groups.size() != 1 || aggregate.expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(aggregate, error)) {
        if (error.empty()) {
            error = "correlated SEMI requires one group and one aggregate";
        }
        return false;
    }
    const auto *group = ResolveStageSemiUnaryExpression(
        *aggregate.groups[0], *shape.aggregate_input, *shape.delim_join,
        error);
    if (!group || !TryResolveStageSemiScanColumn(
                      *group, *shape.build_source, *shape.build_get,
                      roles.build_group, error) ||
        NativeScanColumnType(*shape.build_get, roles.build_group).id() !=
            LogicalTypeId::VARCHAR ||
        roles.build_group == roles.build_key ||
        roles.build_group == roles.build_date) {
        error = "correlated SEMI group must be one direct candidate VARCHAR column";
        return false;
    }
    auto &aggregate_expression = *aggregate.expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "correlated SEMI aggregate expression is not bound";
        return false;
    }
    auto &count = aggregate_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(count.function.name, "count_star") ||
        count.IsDistinct() || count.filter || count.order_bys ||
        !count.children.empty() ||
        count.return_type.id() != LogicalTypeId::BIGINT) {
        error = "correlated SEMI aggregate must be plain COUNT_STAR";
        return false;
    }
    if (shape.order->orders.size() != 1 ||
        shape.order->orders[0].type != OrderType::ASCENDING) {
        error = "correlated SEMI output requires one ascending group order";
        return false;
    }
    idx_t order_source = 0;
    if (!TryResolveStageAggregateOutput(
            *shape.order->orders[0].expression, *shape.ordered_source,
            aggregate, order_source, error) ||
        order_source != 0) {
        error = "correlated SEMI ORDER BY must reference the sole group";
        return false;
    }
    roles.order_nulls_first =
        shape.order->orders[0].null_order == OrderByNullType::NULLS_FIRST;

    roles.public_output_sources.clear();
    roles.public_output_types.clear();
    if (shape.outer_projection) {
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
        auto bindings = const_cast<LogicalOperator &>(root).GetColumnBindings();
        for (auto &binding : bindings) {
            idx_t source = 0;
            if (!TryResolveStageAggregateBinding(binding, root, aggregate,
                                                 source, error)) {
                return false;
            }
            roles.public_output_sources.push_back(source);
        }
        roles.public_output_types = root.types;
    }
    auto sorted_sources = roles.public_output_sources;
    std::sort(sorted_sources.begin(), sorted_sources.end());
    if (sorted_sources != vector<idx_t>({0, 1}) ||
        roles.public_output_types.size() != 2) {
        error = "correlated SEMI public output must contain group and COUNT_STAR exactly once";
        return false;
    }
    for (idx_t output = 0; output < roles.public_output_sources.size();
         ++output) {
        const auto &expected = roles.public_output_sources[output] == 0
                                   ? LogicalType::VARCHAR
                                   : LogicalType::BIGINT;
        if (roles.public_output_types[output] != expected) {
            error = "correlated SEMI public output type differs from its grouped source";
            return false;
        }
    }
    return true;
}

void BuildStageSemiBuildRuntime(const StageCorrelatedSemiRoles &roles,
                                NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = SEMI_BUILD_EVALUATE;
    runtime.expression_input_slots = {SEMI_BUILD_DATE};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.date_lower.days);
    AddStageExpressionOp(instructions,
                         TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.date_upper.days);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(runtime, SEMI_BUILD_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    runtime.intersect_selection = true;
    runtime.predicate_slot = SEMI_BUILD_PREDICATE;
}

void BuildStageSemiProbeRuntime(NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = SEMI_PROBE_EVALUATE;
    runtime.expression_input_slots = {SEMI_PROBE_COMMIT,
                                      SEMI_PROBE_RECEIPT};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionColumn(instructions, 1, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(runtime, SEMI_PROBE_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    runtime.intersect_selection = true;
    runtime.predicate_slot = SEMI_PROBE_PREDICATE;
}

unique_ptr<NativePlan> BuildStageCorrelatedSemiPlan(
    const StageCorrelatedSemiShape &shape,
    const StageCorrelatedSemiRoles &roles, string &error) {
    if (!ValidateStageGroupedScan(*shape.build_get, error) ||
        !ValidateStageGroupedScan(*shape.probe_get, error)) {
        return nullptr;
    }
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->stage_requires_batch_bool_selection = true;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;

    NativeStageEvaluateRuntimeSpec build_evaluate_runtime;
    BuildStageSemiBuildRuntime(roles, build_evaluate_runtime);
    NativeStageEvaluateRuntimeSpec probe_evaluate_runtime;
    BuildStageSemiProbeRuntime(probe_evaluate_runtime);

    vector<NativeTypedSlot> slots;
    const auto add_slot = [&](NativeSlotId id,
                              NativeStageLogicalType logical,
                              NativeStagePhysicalType physical,
                              bool nullable) {
        slots.emplace_back(
            id, NativeStageSlotType(logical, physical, nullable));
    };
    add_slot(SEMI_BUILD_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(SEMI_BUILD_GROUP, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(SEMI_BUILD_DATE, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(SEMI_BUILD_PREDICATE, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(SEMI_PROBE_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(SEMI_PROBE_COMMIT, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(SEMI_PROBE_RECEIPT, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(SEMI_PROBE_PREDICATE, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(SEMI_MATCHED_BUILD_GROUP, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(SEMI_GROUP_ID, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    add_slot(SEMI_COUNT, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    add_slot(SEMI_SELECTED_GROUP_ID, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    const vector<NativeSlotId> public_slots {SEMI_PUBLIC_GROUP,
                                             SEMI_PUBLIC_COUNT};
    for (idx_t output = 0; output < public_slots.size(); ++output) {
        if (roles.public_output_sources[output] == 0) {
            add_slot(public_slots[output], NativeStageLogicalType::VARCHAR,
                     NativeStagePhysicalType::STRING, true);
        } else {
            add_slot(public_slots[output], NativeStageLogicalType::BIGINT,
                     NativeStagePhysicalType::INT64, false);
        }
    }

    const vector<NativeSlotId> build_scan_slots {
        SEMI_BUILD_KEY, SEMI_BUILD_GROUP, SEMI_BUILD_DATE};
    const vector<NativeSlotId> probe_scan_slots {
        SEMI_PROBE_KEY, SEMI_PROBE_COMMIT, SEMI_PROBE_RECEIPT};
    vector<NativeScanStageSpec> scan_specs;
    scan_specs.emplace_back(0, build_scan_slots, 1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(1, probe_scan_slots, 1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluate_specs;
    evaluate_specs.emplace_back(
        vector<NativeSlotId> {SEMI_BUILD_DATE},
        vector<NativeSlotId> {SEMI_BUILD_PREDICATE},
        SEMI_BUILD_PREDICATE, true,
        NumericCast<uint32_t>(
            build_evaluate_runtime.expression_instructions.size()));
    evaluate_specs.emplace_back(
        vector<NativeSlotId> {SEMI_PROBE_COMMIT, SEMI_PROBE_RECEIPT},
        vector<NativeSlotId> {SEMI_PROBE_PREDICATE},
        SEMI_PROBE_PREDICATE, true,
        NumericCast<uint32_t>(
            probe_evaluate_runtime.expression_instructions.size()));
    vector<NativeHashBuildStageSpec> build_specs;
    build_specs.emplace_back(
        SEMI_JOIN_STATE, NativeStageJoinKind::SEMI, false,
        vector<NativeSlotId> {SEMI_BUILD_KEY},
        vector<NativeSlotId> {SEMI_BUILD_GROUP}, 262144,
        4ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probe_specs;
    probe_specs.emplace_back(
        SEMI_JOIN_STATE, vector<NativeSlotId> {SEMI_PROBE_KEY},
        vector<NativeSlotId> {},
        vector<NativeSlotId> {SEMI_BUILD_GROUP},
        vector<NativeSlotId> {SEMI_MATCHED_BUILD_GROUP},
        NativeHashProbeOutputMode::MATCHED_BUILD_ROWS);
    vector<NativeGroupEncodeStageSpec> group_specs;
    group_specs.emplace_back(
        SEMI_GROUP_STATE,
        vector<NativeSlotId> {SEMI_MATCHED_BUILD_GROUP}, SEMI_GROUP_ID,
        STANDARD_VECTOR_SIZE);
    vector<NativeGroupUpdateStageSpec> update_specs;
    update_specs.emplace_back(
        SEMI_AGGREGATE_STATE, SEMI_GROUP_STATE, SEMI_GROUP_ID,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::COUNT_STAR,
            NATIVE_STAGE_INVALID_ID, SEMI_COUNT)});
    vector<NativeFinalOrderStageSpec> order_specs;
    order_specs.emplace_back(
        vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            SEMI_MATCHED_BUILD_GROUP, false, roles.order_nulls_first)},
        SEMI_SELECTED_GROUP_ID, -1, 0, true);
    vector<NativeSlotId> final_inputs;
    for (auto source : roles.public_output_sources) {
        final_inputs.push_back(source == 0 ? SEMI_MATCHED_BUILD_GROUP
                                           : SEMI_COUNT);
    }
    vector<NativeFinalProjectStageSpec> project_specs;
    project_specs.emplace_back(
        SEMI_SELECTED_GROUP_ID, final_inputs, public_slots);

    vector<NativeStageNode> nodes;
    nodes.emplace_back(SEMI_BUILD_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, build_scan_slots, 0);
    nodes.emplace_back(
        SEMI_BUILD_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {SEMI_BUILD_SCAN},
        vector<NativeStateId> {},
        vector<NativeSlotId> {SEMI_BUILD_DATE},
        vector<NativeSlotId> {SEMI_BUILD_PREDICATE}, 0);
    nodes.emplace_back(
        SEMI_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {SEMI_BUILD_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {SEMI_BUILD_KEY, SEMI_BUILD_GROUP},
        vector<NativeSlotId> {}, 0);
    nodes.emplace_back(SEMI_PROBE_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, probe_scan_slots, 1);
    nodes.emplace_back(
        SEMI_PROBE_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {SEMI_PROBE_SCAN},
        vector<NativeStateId> {},
        vector<NativeSlotId> {SEMI_PROBE_COMMIT, SEMI_PROBE_RECEIPT},
        vector<NativeSlotId> {SEMI_PROBE_PREDICATE}, 1);
    nodes.emplace_back(
        SEMI_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {SEMI_PROBE_EVALUATE},
        vector<NativeStateId> {SEMI_JOIN_STATE},
        vector<NativeSlotId> {SEMI_PROBE_KEY},
        vector<NativeSlotId> {SEMI_MATCHED_BUILD_GROUP}, 0);
    nodes.emplace_back(
        SEMI_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {SEMI_HASH_PROBE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {SEMI_MATCHED_BUILD_GROUP},
        vector<NativeSlotId> {SEMI_GROUP_ID}, 0);
    nodes.emplace_back(
        SEMI_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {SEMI_GROUP_ENCODE},
        vector<NativeStateId> {SEMI_GROUP_STATE},
        vector<NativeSlotId> {SEMI_GROUP_ID},
        vector<NativeSlotId> {SEMI_COUNT}, 0);
    nodes.emplace_back(
        SEMI_FINAL_ORDER, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {SEMI_GROUP_UPDATE},
        vector<NativeStateId> {SEMI_GROUP_STATE,
                               SEMI_AGGREGATE_STATE},
        vector<NativeSlotId> {SEMI_MATCHED_BUILD_GROUP},
        vector<NativeSlotId> {SEMI_SELECTED_GROUP_ID}, 0);
    vector<NativeSlotId> project_node_inputs {SEMI_SELECTED_GROUP_ID};
    project_node_inputs.insert(project_node_inputs.end(),
                               final_inputs.begin(), final_inputs.end());
    nodes.emplace_back(
        SEMI_FINAL_PROJECT, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {SEMI_FINAL_ORDER},
        vector<NativeStateId> {},
        project_node_inputs, public_slots, 0);

    NativeStageGraphBudget budget(
        10, 14, 3, 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL,
        STANDARD_VECTOR_SIZE, STANDARD_VECTOR_SIZE,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scan_specs),
        std::move(evaluate_specs), std::move(build_specs),
        std::move(probe_specs), std::move(group_specs),
        std::move(update_specs), std::move(order_specs),
        std::move(project_specs), SEMI_FINAL_PROJECT, std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "correlated SEMI stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " + std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec build_runtime;
    build_runtime.stage_id = SEMI_BUILD_SCAN;
    build_runtime.scan = CopyStageGroupedScan(*shape.build_get);
    build_runtime.output_slots = build_scan_slots;
    build_runtime.output_sources = {roles.build_key, roles.build_group,
                                    roles.build_date};
    plan->stage_scan_runtime_specs.push_back(std::move(build_runtime));
    NativeStageScanRuntimeSpec probe_runtime;
    probe_runtime.stage_id = SEMI_PROBE_SCAN;
    probe_runtime.scan = CopyStageGroupedScan(*shape.probe_get);
    probe_runtime.output_slots = probe_scan_slots;
    probe_runtime.output_sources = {roles.probe_key, roles.probe_commit,
                                    roles.probe_receipt};
    plan->stage_scan_runtime_specs.push_back(std::move(probe_runtime));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(build_evaluate_runtime));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(probe_evaluate_runtime));
    plan->stage_graph = std::move(graph);
    return plan;
}

} // namespace

bool IsStageCorrelatedSemiCandidate(const LogicalOperator &root) {
    StageCorrelatedSemiShape shape;
    string error;
    return TryParseStageCorrelatedSemiShape(root, shape, error);
}

NativePlanCandidate LowerStageCorrelatedSemiScan(
    const LogicalOperator &root) {
    StageCorrelatedSemiShape shape;
    string error;
    if (!TryParseStageCorrelatedSemiShape(root, shape, error)) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/PROJECTION/AGGREGATE/DELIM_JOIN");
    }
    StageCorrelatedSemiRoles roles;
    if (!TryParseStageCorrelatedSemiJoinRoles(shape, roles, error) ||
        !TryParseStageCorrelatedSemiFilters(shape, roles, error) ||
        !TryParseStageCorrelatedSemiGroupedRoles(root, shape, roles,
                                                 error)) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/PROJECTION/AGGREGATE/DELIM_JOIN/stage_graph");
    }
    auto plan = BuildStageCorrelatedSemiPlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/PROJECTION/AGGREGATE/DELIM_JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless correlated SEMI lowered to a validated native stage graph",
        "ORDER_BY/PROJECTION/AGGREGATE/DELIM_JOIN/stage_graph");
    return result;
}

namespace {

struct StageMarkDistinctTopNShape {
    const LogicalOrder *order = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalGet *fact = nullptr;
    const LogicalGet *dimension = nullptr;
    const LogicalGet *excluded = nullptr;
    idx_t fact_part_key = 0;
    idx_t fact_supplier_key = 0;
    idx_t dimension_part_key = 0;
    idx_t dimension_brand = 0;
    idx_t dimension_type = 0;
    idx_t dimension_size = 0;
    idx_t excluded_supplier_key = 0;
    vector<Value> size_values;
    vector<NativeStringFilterSpec> dimension_string_filters;
    vector<NativeStringFilterSpec> excluded_string_filters;
    bool count_nulls_first = false;
    vector<bool> group_nulls_first;
};

const LogicalGet *StageMarkUnaryGet(const LogicalOperator *source) {
    source = PeelStageCorrelatedMinUnary(source);
    return source && source->type == LogicalOperatorType::LOGICAL_GET
               ? &source->Cast<LogicalGet>()
               : nullptr;
}

bool TryStageMarkDirectColumn(const Expression &expression,
                              const LogicalGet &get, idx_t &scan_index) {
    const auto *current = StripInternalGroupedKeyWrappers(&expression);
    while (current && current->GetExpressionClass() ==
                          ExpressionClass::BOUND_CAST) {
        current = StripInternalGroupedKeyWrappers(
            current->Cast<BoundCastExpression>().child.get());
    }
    if (!current || current->GetExpressionClass() !=
                        ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    string ignored;
    return TryResolveGroupedScanBinding(
        get, current->Cast<BoundColumnRefExpression>(), get, scan_index,
        ignored);
}

bool StageMarkColumnNotNull(const LogicalGet &get, idx_t scan_index) {
    if (!get.bind_data || scan_index >= get.GetColumnIds().size()) {
        return false;
    }
    const auto &column_id = get.GetColumnIds()[scan_index];
    if (column_id.IsVirtualColumn()) {
        return false;
    }
    const auto &table = get.bind_data->Cast<TableScanBindData>().table;
    const auto logical = column_id.ToLogical();
    for (const auto &constraint : table.GetConstraints()) {
        if (constraint->type == ConstraintType::NOT_NULL &&
            constraint->Cast<NotNullConstraint>().index == logical) {
            return true;
        }
    }
    return false;
}

bool StageMarkDirectMarkerFilter(const LogicalFilter &filter,
                                 const LogicalComparisonJoin &join,
                                 bool negated) {
    if (filter.expressions.size() != 1) {
        return false;
    }
    const Expression *expression = filter.expressions[0].get();
    if (negated) {
        if (expression->GetExpressionClass() !=
                ExpressionClass::BOUND_OPERATOR) {
            return false;
        }
        auto &op = expression->Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() != ExpressionType::OPERATOR_NOT ||
            op.children.size() != 1) {
            return false;
        }
        expression = op.children[0].get();
    }
    return expression->GetExpressionClass() ==
               ExpressionClass::BOUND_COLUMN_REF &&
           expression->Cast<BoundColumnRefExpression>().depth == 0 &&
           expression->Cast<BoundColumnRefExpression>().binding ==
               ColumnBinding(join.mark_index, 0);
}

bool CollectStageMarkStringFilters(
    const LogicalGet &get, vector<NativeStringFilterSpec> &filters,
    string &error) {
    NativePlan lowered;
    for (const auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid()) {
            error = "MARK lowering filter column is unavailable";
            return false;
        }
        if (entry.second->filter_type == TableFilterType::OPTIONAL_FILTER) {
            continue;
        }
        if (NativeScanColumnType(get, scan_index.GetIndex()).id() !=
                LogicalTypeId::VARCHAR ||
            !AppendNativeStringFilter(
                *entry.second, scan_index.GetIndex(), lowered, error)) {
            return false;
        }
    }
    filters = std::move(lowered.string_filters);
    return true;
}

bool TryParseStageMarkDistinctTopN(
    const LogicalOperator &root, StageMarkDistinctTopNShape &shape,
    string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        return false;
    }
    shape.order = &current->Cast<LogicalOrder>();
    const LogicalOperator *order_source = current->children[0].get();
    current = order_source;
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
    if (shape.aggregate->groups.size() != 3 ||
        shape.aggregate->expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(*shape.aggregate, error)) {
        return false;
    }
    auto &aggregate_expression = *shape.aggregate->expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    auto &count = aggregate_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(count.function.name, "count") ||
        !count.IsDistinct() || count.filter || count.order_bys ||
        count.children.size() != 1) {
        error = "MARK grouped aggregate requires COUNT(DISTINCT direct integral column)";
        return false;
    }
    const LogicalOperator *aggregate_input = current->children[0].get();
    current = aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_FILTER ||
        current->children.size() != 1 ||
        current->children[0]->type !=
            LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return false;
    }
    auto &excluded_filter = current->Cast<LogicalFilter>();
    auto &excluded_join =
        current->children[0]->Cast<LogicalComparisonJoin>();
    if (excluded_join.join_type != JoinType::MARK ||
        excluded_join.children.size() != 2 ||
        excluded_join.conditions.size() != 1 ||
        excluded_join.conditions[0].comparison !=
            ExpressionType::COMPARE_EQUAL ||
        !StageMarkDirectMarkerFilter(excluded_filter, excluded_join, true)) {
        error = "MARK grouped aggregate requires one direct NOT marker exclusion";
        return false;
    }
    const LogicalOperator *joined_source = excluded_join.children[0].get();
    if (joined_source->type !=
            LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        joined_source->children.size() != 2) {
        return false;
    }
    auto &join = joined_source->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.predicate ||
        join.conditions.size() != 1 ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL) {
        error = "MARK grouped aggregate requires one direct INNER equality";
        return false;
    }
    shape.fact = StageMarkUnaryGet(join.children[0].get());
    const LogicalOperator *dimension_source = join.children[1].get();
    if (!shape.fact || dimension_source->type !=
                           LogicalOperatorType::LOGICAL_FILTER ||
        dimension_source->children.size() != 1 ||
        dimension_source->children[0]->type !=
            LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return false;
    }
    auto &in_filter = dimension_source->Cast<LogicalFilter>();
    auto &in_join =
        dimension_source->children[0]->Cast<LogicalComparisonJoin>();
    if (in_join.join_type != JoinType::MARK ||
        in_join.children.size() != 2 || in_join.conditions.size() != 1 ||
        in_join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        in_join.children[1]->type !=
            LogicalOperatorType::LOGICAL_CHUNK_GET ||
        !StageMarkDirectMarkerFilter(in_filter, in_join, false)) {
        error = "MARK grouped aggregate requires a direct IN marker over CHUNK_GET constants";
        return false;
    }
    shape.dimension = StageMarkUnaryGet(in_join.children[0].get());
    shape.excluded = StageMarkUnaryGet(excluded_join.children[1].get());
    if (!shape.dimension || !shape.excluded) {
        return false;
    }
    auto &chunk = in_join.children[1]->Cast<LogicalColumnDataGet>();
    if (!chunk.collection || chunk.chunk_types.size() != 1 ||
        !chunk.chunk_types[0].IsIntegral() ||
        chunk.collection->ColumnCount() != 1 ||
        chunk.collection->Count() == 0) {
        error = "MARK IN constants collection is malformed";
        return false;
    }
    auto rows = chunk.collection->GetRows();
    for (idx_t row = 0; row < rows.size(); ++row) {
        auto value = rows.GetValue(0, row);
        if (value.IsNull()) {
            error = "MARK IN constants must be non-null";
            return false;
        }
        shape.size_values.push_back(std::move(value));
    }
    const auto resolve_join = [&](const JoinCondition &condition,
                                  const LogicalGet &left,
                                  const LogicalGet &right,
                                  idx_t &left_index, idx_t &right_index) {
        return TryStageMarkDirectColumn(*condition.left, left, left_index) &&
               TryStageMarkDirectColumn(*condition.right, right,
                                        right_index) ||
               TryStageMarkDirectColumn(*condition.right, left, left_index) &&
               TryStageMarkDirectColumn(*condition.left, right,
                                        right_index);
    };
    const auto resolve_branch = [&](const Expression &expression,
                                    const LogicalOperator &source,
                                    const LogicalGet &get,
                                    idx_t &scan_index) {
        if (TryStageMarkDirectColumn(expression, get, scan_index)) {
            return true;
        }
        string ignored;
        const auto *resolved = ResolveStageSemiUnaryExpression(
            expression, source, get, ignored);
        return resolved &&
               TryStageMarkDirectColumn(*resolved, get, scan_index);
    };
    if (!resolve_join(join.conditions[0], *shape.fact, *shape.dimension,
                      shape.fact_part_key, shape.dimension_part_key)) {
        error = "MARK join keys do not resolve to direct base columns";
        return false;
    }
    auto &excluded_condition = excluded_join.conditions[0];
    const bool excluded_normal =
        TryStageMarkDirectColumn(*excluded_condition.left, *shape.fact,
                                 shape.fact_supplier_key) &&
        resolve_branch(*excluded_condition.right,
                       *excluded_join.children[1], *shape.excluded,
                       shape.excluded_supplier_key);
    const bool excluded_reversed =
        TryStageMarkDirectColumn(*excluded_condition.right, *shape.fact,
                                 shape.fact_supplier_key) &&
        resolve_branch(*excluded_condition.left,
                       *excluded_join.children[1], *shape.excluded,
                       shape.excluded_supplier_key);
    if (excluded_normal == excluded_reversed) {
        error = "MARK exclusion keys do not resolve uniquely to base columns";
        return false;
    }
    const Expression *in_base = in_join.conditions[0].left.get();
    if (!TryStageMarkDirectColumn(
            *in_base, *shape.dimension, shape.dimension_size)) {
        in_base = in_join.conditions[0].right.get();
    }
    if (!TryStageMarkDirectColumn(
            *in_base, *shape.dimension, shape.dimension_size) ||
        NativeScanColumnType(*shape.dimension, shape.dimension_size) !=
            chunk.chunk_types[0]) {
        error = "MARK IN base column differs from its constants";
        return false;
    }
    if (!StageMarkColumnNotNull(*shape.fact, shape.fact_supplier_key) ||
        !StageMarkColumnNotNull(*shape.excluded,
                                shape.excluded_supplier_key)) {
        error = "NOT MARK to ANTI requires NOT NULL keys on both sides";
        return false;
    }
    for (idx_t group = 0; group < 3; ++group) {
        idx_t scan_index = 0;
        const auto *resolved_group = ResolveStageSemiUnaryExpression(
            *shape.aggregate->groups[group], *aggregate_input,
            excluded_filter, error);
        if (!resolved_group ||
            !TryStageMarkDirectColumn(*resolved_group,
                                      *shape.dimension, scan_index)) {
            error = "MARK grouped key is not a direct dimension column";
            return false;
        }
        if (group == 0) shape.dimension_brand = scan_index;
        if (group == 1) shape.dimension_type = scan_index;
        if (group == 2) shape.dimension_size = scan_index;
    }
    const auto *resolved_count = ResolveStageSemiUnaryExpression(
        *count.children[0], *aggregate_input, excluded_filter, error);
    if (!resolved_count ||
        !TryStageMarkDirectColumn(*resolved_count, *shape.fact,
                                  shape.fact_supplier_key) ||
        !CollectStageMarkStringFilters(
            *shape.dimension, shape.dimension_string_filters, error) ||
        !CollectStageMarkStringFilters(
            *shape.excluded, shape.excluded_string_filters, error) ||
        shape.dimension_string_filters.size() != 2 ||
        shape.excluded_string_filters.size() != 1) {
        if (error.empty()) {
            error = "MARK grouped string predicate shape is unsupported";
        }
        return false;
    }
    vector<idx_t> order_sources;
    if (shape.order->orders.size() != 4) {
        error = "MARK grouped output requires four ORDER BY keys";
        return false;
    }
    for (const auto &order : shape.order->orders) {
        idx_t source = 0;
        if (!TryResolveStageAggregateOutput(
                *order.expression, *order_source, *shape.aggregate,
                source, error)) {
            return false;
        }
        order_sources.push_back(source);
    }
    if (order_sources != vector<idx_t> {3, 0, 1, 2} ||
        shape.order->orders[0].type != OrderType::DESCENDING) {
        error = "MARK grouped output order must be count DESC then three group keys ASC";
        return false;
    }
    shape.count_nulls_first =
        shape.order->orders[0].null_order == OrderByNullType::NULLS_FIRST;
    for (idx_t index = 1; index < 4; ++index) {
        if (shape.order->orders[index].type != OrderType::ASCENDING) {
            return false;
        }
        shape.group_nulls_first.push_back(
            shape.order->orders[index].null_order ==
            OrderByNullType::NULLS_FIRST);
    }
    return true;
}

unique_ptr<NativePlan> BuildStageMarkDistinctTopNPlan(
    const StageMarkDistinctTopNShape &shape, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = {
        NativeScanColumnType(*shape.dimension, shape.dimension_brand),
        NativeScanColumnType(*shape.dimension, shape.dimension_type),
        NativeScanColumnType(*shape.dimension, shape.dimension_size),
        LogicalType::BIGINT};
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
    vector<NativeFinalOrderStageSpec> orders;
    vector<NativeFinalProjectStageSpec> projects;
    NativeSlotId next_slot = 0;
    NativeStageId next_stage = 0;
    NativeStateId next_state = 0;
    const auto add_slot = [&](const LogicalType &type, bool nullable) {
        const auto slot = next_slot++;
        slots.emplace_back(slot, StageMultiJoinSlotType(type, nullable));
        return slot;
    };
    struct ScanPipeline {
        NativeStageId node = NATIVE_STAGE_INVALID_ID;
        vector<idx_t> sources;
        vector<NativeSlotId> slots;
        NativeSlotId Require(idx_t source) const {
            for (idx_t index = 0; index < sources.size(); ++index) {
                if (sources[index] == source) return slots[index];
            }
            throw InternalException("MARK scan pipeline omits a required column");
        }
    };
    const auto unique_sources = [](vector<idx_t> values) {
        vector<idx_t> result;
        for (auto value : values) {
            if (std::find(result.begin(), result.end(), value) == result.end()) {
                result.push_back(value);
            }
        }
        return result;
    };
    const auto add_scan = [&](const LogicalGet &get,
                              vector<idx_t> sources) {
        ScanPipeline pipeline;
        pipeline.sources = unique_sources(std::move(sources));
        for (auto source : pipeline.sources) {
            pipeline.slots.push_back(add_slot(
                NativeScanColumnType(get, source), true));
        }
        const auto spec_index = scans.size();
        scans.emplace_back(NumericCast<uint32_t>(spec_index), pipeline.slots,
                           64ULL * 1024ULL,
                           64ULL * 1024ULL * 1024ULL);
        pipeline.node = next_stage++;
        nodes.emplace_back(
            pipeline.node, NativeStageKind::SCAN,
            vector<NativeStageId> {}, vector<NativeStateId> {},
            vector<NativeSlotId> {}, pipeline.slots,
            NumericCast<uint32_t>(spec_index));
        NativeStageScanRuntimeSpec runtime;
        runtime.stage_id = pipeline.node;
        runtime.scan = CopyStageGroupedScan(get);
        runtime.output_slots = pipeline.slots;
        runtime.output_sources = pipeline.sources;
        plan->stage_scan_runtime_specs.push_back(std::move(runtime));
        return pipeline;
    };
    const auto add_string_evaluate = [&] (
        ScanPipeline pipeline,
        const vector<NativeStringFilterSpec> &string_filters,
        const vector<Value> *in_values, idx_t in_source) {
        NativeStageEvaluateRuntimeSpec runtime;
        runtime.stage_id = next_stage;
        vector<NativeSlotId> inputs;
        vector<NativeSlotId> outputs;
        for (const auto &filter : string_filters) {
            NativeStageStringBoolRuntimeSpec string_bool;
            string_bool.input_slot = pipeline.Require(filter.input_index);
            string_bool.output_slot = next_slot++;
            slots.emplace_back(
                string_bool.output_slot,
                NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                                    NativeStagePhysicalType::BOOL, true));
            string_bool.predicate = filter;
            string_bool.predicate.input_index = string_bool.input_slot;
            runtime.string_bools.push_back(string_bool);
            inputs.push_back(string_bool.input_slot);
            outputs.push_back(string_bool.output_slot);
        }
        if (in_values) {
            int32_t scalar_type = 0;
            const auto &type = NativeScanColumnType(*shape.dimension,
                                                    in_source);
            if (!TryMapFilterScalarType(type, scalar_type)) {
                throw InvalidInputException(
                    "MARK IN filter type is not native integral");
            }
            NativeFilterClauseSpec clause;
            clause.kind = TQEX_FILTER_CLAUSE_IN;
            clause.column_index = 0;
            clause.scalar_type = scalar_type;
            clause.in_values = *in_values;
            runtime.filter_clauses.push_back(std::move(clause));
            runtime.filter_input_slots.push_back(pipeline.Require(in_source));
            runtime.filter_input_scalar_types.push_back(
                FilterBatchScalarType(scalar_type));
            runtime.filter_root_index = 0;
            inputs.push_back(pipeline.Require(in_source));
        }
        if (runtime.string_bools.empty()) {
            throw InvalidInputException(
                "MARK string evaluate requires at least one predicate");
        }
        if (runtime.string_bools.size() == 1) {
            runtime.predicate_slot = runtime.string_bools[0].output_slot;
        } else {
            for (idx_t index = 0; index < runtime.string_bools.size(); ++index) {
                runtime.expression_input_slots.push_back(
                    runtime.string_bools[index].output_slot);
                AddStageExpressionColumn(runtime.expression_instructions,
                                         NumericCast<int32_t>(index),
                                         TQEX_EXPRESSION_SCALAR_BOOL);
                if (index > 0) {
                    AddStageExpressionOp(runtime.expression_instructions,
                                         TQEX_EXPRESSION_OPCODE_AND,
                                         TQEX_EXPRESSION_SCALAR_BOOL);
                }
            }
            runtime.predicate_slot = next_slot++;
            slots.emplace_back(
                runtime.predicate_slot,
                NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                                    NativeStagePhysicalType::BOOL, true));
            AddStageExpressionOutput(runtime, runtime.predicate_slot, 0,
                                     TQEX_EXPRESSION_SCALAR_BOOL);
            outputs.push_back(runtime.predicate_slot);
        }
        runtime.intersect_selection = true;
        inputs = [&] {
            vector<NativeSlotId> unique;
            for (auto input : inputs) {
                if (std::find(unique.begin(), unique.end(), input) == unique.end())
                    unique.push_back(input);
            }
            return unique;
        }();
        const auto spec_index = evaluations.size();
        evaluations.emplace_back(
            inputs, outputs, runtime.predicate_slot, true,
            NumericCast<uint32_t>(runtime.filter_clauses.size() +
                                  runtime.string_bools.size() +
                                  runtime.expression_instructions.size()));
        const auto stage = next_stage++;
        nodes.emplace_back(
            stage, NativeStageKind::EVALUATE,
            vector<NativeStageId> {pipeline.node},
            vector<NativeStateId> {}, inputs, outputs,
            NumericCast<uint32_t>(spec_index));
        plan->stage_evaluate_runtime_specs.push_back(std::move(runtime));
        pipeline.node = stage;
        return pipeline;
    };

    vector<idx_t> excluded_sources {shape.excluded_supplier_key};
    for (const auto &filter : shape.excluded_string_filters)
        excluded_sources.push_back(filter.input_index);
    auto excluded = add_scan(*shape.excluded, excluded_sources);
    excluded = add_string_evaluate(
        std::move(excluded), shape.excluded_string_filters, nullptr, 0);
    const auto anti_state = next_state++;
    builds.emplace_back(
        anti_state, NativeStageJoinKind::ANTI, true,
        vector<NativeSlotId> {excluded.Require(shape.excluded_supplier_key)},
        vector<NativeSlotId> {}, 1024, 10ULL * 1024ULL * 1024ULL);
    const auto anti_build_stage = next_stage++;
    nodes.emplace_back(
        anti_build_stage, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {excluded.node}, vector<NativeStateId> {},
        vector<NativeSlotId> {excluded.Require(shape.excluded_supplier_key)},
        vector<NativeSlotId> {}, 0);

    vector<idx_t> dimension_sources {
        shape.dimension_part_key, shape.dimension_brand,
        shape.dimension_type, shape.dimension_size};
    for (const auto &filter : shape.dimension_string_filters)
        dimension_sources.push_back(filter.input_index);
    auto dimension = add_scan(*shape.dimension, dimension_sources);
    dimension = add_string_evaluate(
        std::move(dimension), shape.dimension_string_filters,
        &shape.size_values, shape.dimension_size);
    const auto part_state = next_state++;
    const vector<NativeSlotId> dimension_payload {
        dimension.Require(shape.dimension_brand),
        dimension.Require(shape.dimension_type),
        dimension.Require(shape.dimension_size)};
    builds.emplace_back(
        part_state, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {dimension.Require(shape.dimension_part_key)},
        dimension_payload, 1024, 10ULL * 1024ULL * 1024ULL);
    const auto part_build_stage = next_stage++;
    vector<NativeSlotId> part_build_inputs {
        dimension.Require(shape.dimension_part_key)};
    part_build_inputs.insert(part_build_inputs.end(),
                             dimension_payload.begin(),
                             dimension_payload.end());
    nodes.emplace_back(
        part_build_stage, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {dimension.node}, vector<NativeStateId> {},
        part_build_inputs, vector<NativeSlotId> {}, 1);

    auto fact = add_scan(
        *shape.fact,
        {shape.fact_part_key, shape.fact_supplier_key});
    const auto anti_part_out = add_slot(
        NativeScanColumnType(*shape.fact, shape.fact_part_key), true);
    const auto anti_supplier_out = add_slot(
        NativeScanColumnType(*shape.fact, shape.fact_supplier_key), true);
    probes.emplace_back(
        anti_state, vector<NativeSlotId> {fact.Require(shape.fact_supplier_key)},
        vector<NativeSlotId> {fact.Require(shape.fact_part_key),
                              fact.Require(shape.fact_supplier_key)},
        vector<NativeSlotId> {},
        vector<NativeSlotId> {anti_part_out, anti_supplier_out});
    const auto anti_probe_stage = next_stage++;
    nodes.emplace_back(
        anti_probe_stage, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {fact.node},
        vector<NativeStateId> {anti_state},
        vector<NativeSlotId> {fact.Require(shape.fact_supplier_key),
                              fact.Require(shape.fact_part_key)},
        vector<NativeSlotId> {anti_part_out, anti_supplier_out}, 0);
    const auto joined_supplier = add_slot(
        NativeScanColumnType(*shape.fact, shape.fact_supplier_key), true);
    const auto joined_brand = add_slot(
        NativeScanColumnType(*shape.dimension, shape.dimension_brand), true);
    const auto joined_type = add_slot(
        NativeScanColumnType(*shape.dimension, shape.dimension_type), true);
    const auto joined_size = add_slot(
        NativeScanColumnType(*shape.dimension, shape.dimension_size), true);
    probes.emplace_back(
        part_state, vector<NativeSlotId> {anti_part_out},
        vector<NativeSlotId> {anti_supplier_out}, dimension_payload,
        vector<NativeSlotId> {joined_supplier, joined_brand,
                              joined_type, joined_size});
    const auto part_probe_stage = next_stage++;
    nodes.emplace_back(
        part_probe_stage, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {anti_probe_stage},
        vector<NativeStateId> {part_state},
        vector<NativeSlotId> {anti_part_out, anti_supplier_out},
        vector<NativeSlotId> {joined_supplier, joined_brand,
                              joined_type, joined_size}, 1);

    const auto group_state = next_state++;
    const auto aggregate_state = next_state++;
    const auto group_id = add_slot(LogicalType::BIGINT, false);
    groups.emplace_back(
        group_state,
        vector<NativeSlotId> {joined_brand, joined_type, joined_size},
        group_id, 65536);
    const auto group_stage = next_stage++;
    nodes.emplace_back(
        group_stage, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {part_probe_stage},
        vector<NativeStateId> {},
        vector<NativeSlotId> {joined_brand, joined_type, joined_size},
        vector<NativeSlotId> {group_id}, 0);
    const auto count_slot = add_slot(LogicalType::BIGINT, false);
    updates.emplace_back(
        aggregate_state, group_state, group_id,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::COUNT_DISTINCT, joined_supplier,
            count_slot)},
        2ULL * 1024ULL * 1024ULL);
    const auto update_stage = next_stage++;
    nodes.emplace_back(
        update_stage, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {group_stage},
        vector<NativeStateId> {group_state},
        vector<NativeSlotId> {group_id, joined_supplier},
        vector<NativeSlotId> {count_slot}, 0);
    const auto selected = add_slot(LogicalType::BIGINT, false);
    orders.emplace_back(
        vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(count_slot, true,
                                    shape.count_nulls_first),
            NativeStageOrderKeySpec(joined_brand, false,
                                    shape.group_nulls_first[0]),
            NativeStageOrderKeySpec(joined_type, false,
                                    shape.group_nulls_first[1]),
            NativeStageOrderKeySpec(joined_size, false,
                                    shape.group_nulls_first[2])},
        selected, -1, 0, true);
    const auto order_stage = next_stage++;
    nodes.emplace_back(
        order_stage, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {update_stage},
        vector<NativeStateId> {group_state, aggregate_state},
        vector<NativeSlotId> {count_slot, joined_brand,
                              joined_type, joined_size},
        vector<NativeSlotId> {selected}, 0);
    const auto public_brand = add_slot(plan->types[0], true);
    const auto public_type = add_slot(plan->types[1], true);
    const auto public_size = add_slot(plan->types[2], true);
    const auto public_count = add_slot(plan->types[3], false);
    projects.emplace_back(
        selected,
        vector<NativeSlotId> {joined_brand, joined_type, joined_size,
                              count_slot},
        vector<NativeSlotId> {public_brand, public_type, public_size,
                              public_count});
    const auto project_stage = next_stage++;
    nodes.emplace_back(
        project_stage, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {order_stage}, vector<NativeStateId> {},
        vector<NativeSlotId> {selected, joined_brand, joined_type,
                              joined_size, count_slot},
        vector<NativeSlotId> {public_brand, public_type, public_size,
                              public_count}, 0);

    NativeStageGraphBudget budget(
        64, 256, 32, 64ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 65536, 65536,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scans),
        std::move(evaluations), std::move(builds), std::move(probes),
        std::move(groups), std::move(updates),
        vector<NativeGroupLookupStageSpec> {},
        vector<NativeGlobalAggregateStageSpec> {}, std::move(orders),
        std::move(projects), project_stage, std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "MARK COUNT_DISTINCT stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID)
            error += " at stage " + std::to_string(validation.stage_id);
        error += ": " + validation.error;
        return nullptr;
    }
    plan->stage_graph = std::move(graph);
    return plan;
}

} // namespace

bool LooksLikeStageMarkDistinctTopN(const LogicalOperator &root) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        current->children.size() == 1)
        current = current->children[0].get();
    return current->type == LogicalOperatorType::LOGICAL_ORDER_BY &&
           current->Cast<LogicalOrder>().orders.size() == 4;
}

NativePlanCandidate LowerStageMarkDistinctTopN(const LogicalOperator &root) {
    StageMarkDistinctTopNShape shape;
    string error;
    if (!TryParseStageMarkDistinctTopN(root, shape, error)) {
        return UnsupportedExpression(
            root, error.empty()
                      ? "MARK COUNT_DISTINCT ordered shape is unsupported"
                      : error,
            "ORDER_BY/COUNT_DISTINCT/MARK/ANTI");
    }
    auto plan = BuildStageMarkDistinctTopNPlan(shape, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/COUNT_DISTINCT/MARK/ANTI/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete MARK IN/ANTI COUNT_DISTINCT composite ordering lowered to a paginated native stage graph",
        "ORDER_BY/COUNT_DISTINCT/MARK/ANTI/FINAL_PROJECT");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
