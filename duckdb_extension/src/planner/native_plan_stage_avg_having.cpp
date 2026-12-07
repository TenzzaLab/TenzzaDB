// SPDX-License-Identifier: Apache-2.0
// Stage-graph correlated average and scalar HAVING sum lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

struct StageCorrelatedAvgShape {
    const LogicalProjection *projection = nullptr;
    const LogicalAggregate *global_aggregate = nullptr;
    const LogicalFilter *threshold_filter = nullptr;
    const LogicalComparisonJoin *delim_join = nullptr;
    const LogicalOperator *subquery_source = nullptr;
    const LogicalAggregate *subquery_aggregate = nullptr;
    const LogicalOperator *subquery_input = nullptr;
    const LogicalComparisonJoin *subquery_join = nullptr;
    const LogicalOperator *subquery_scan_source = nullptr;
    const LogicalGet *subquery_get = nullptr;
    const LogicalComparisonJoin *outer_join = nullptr;
    const LogicalOperator *dimension_source = nullptr;
    const LogicalGet *dimension_get = nullptr;
    const LogicalOperator *fact_source = nullptr;
    const LogicalGet *fact_get = nullptr;
};

struct StageCorrelatedAvgRoles {
    idx_t dimension_key = 0;
    vector<idx_t> dimension_filter_columns;
    vector<string> dimension_filter_literals;
    idx_t fact_key = 0;
    idx_t fact_price = 0;
    idx_t fact_quantity = 0;
    idx_t avg_key = 0;
    idx_t avg_quantity = 0;
    double threshold_multiplier = 0.0;
    double final_divisor = 0.0;
};

const LogicalOperator *PeelStageCorrelatedAvgProjections(
    const LogicalOperator *source) {
    while (source && source->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           source->children.size() == 1) {
        source = source->children[0].get();
    }
    return source;
}

bool TryStageCorrelatedAvgColumn(const Expression &expression,
                                 const LogicalOperator &source,
                                 const LogicalGet &get, idx_t &scan_index,
                                 string &error) {
    const Expression *current = StripInternalGroupedKeyWrappers(&expression);
    while (current && current->GetExpressionClass() ==
                          ExpressionClass::BOUND_CAST) {
        auto &cast = current->Cast<BoundCastExpression>();
        current = StripInternalGroupedKeyWrappers(cast.child.get());
    }
    if (!current || current->GetExpressionClass() !=
                        ExpressionClass::BOUND_COLUMN_REF) {
        error = "correlated AVG input must resolve to a direct column";
        return false;
    }
    return TryResolveGroupedScanBinding(
        source, current->Cast<BoundColumnRefExpression>(), get, scan_index,
        error);
}

bool TryStageCorrelatedAvgDimensionFilters(
    const LogicalGet &get, vector<idx_t> &columns, vector<string> &literals,
    string &error) {
    columns.clear();
    literals.clear();
    if (get.table_filters.filters.size() != 2) {
        return false;
    }
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        const TableFilter *filter = entry.second.get();
        if (!scan_index.IsValid() || !filter ||
            filter->filter_type != TableFilterType::CONSTANT_COMPARISON) {
            return false;
        }
        auto &constant = filter->Cast<ConstantFilter>();
        if (constant.comparison_type != ExpressionType::COMPARE_EQUAL ||
            constant.constant.IsNull() ||
            constant.constant.type().id() != LogicalTypeId::VARCHAR ||
            NativeScanColumnType(get, scan_index.GetIndex()).id() !=
                LogicalTypeId::VARCHAR) {
            return false;
        }
        columns.push_back(scan_index.GetIndex());
        literals.push_back(constant.constant.GetValue<string>());
    }
    if (columns[0] == columns[1]) {
        error = "correlated AVG dimension filters reference one column twice";
        return false;
    }
    return true;
}

bool TryParseStageCorrelatedAvgShape(const LogicalOperator &root,
                                     StageCorrelatedAvgShape &shape,
                                     StageCorrelatedAvgRoles &roles,
                                     string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION ||
        root.children.size() != 1) {
        return false;
    }
    shape.projection = &root.Cast<LogicalProjection>();
    if (shape.projection->expressions.size() != 1 ||
        shape.projection->expressions[0]->return_type.id() !=
            LogicalTypeId::DOUBLE ||
        shape.projection->expressions[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    auto &divide =
        shape.projection->expressions[0]->Cast<BoundFunctionExpression>();
    if (divide.function.name != "/" || divide.children.size() != 2 ||
        !TryExactNumericConstant(*divide.children[1], roles.final_divisor) ||
        !std::isfinite(roles.final_divisor) || roles.final_divisor == 0.0) {
        return false;
    }

    const LogicalOperator *current = root.children[0].get();
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        return false;
    }
    shape.global_aggregate = &current->Cast<LogicalAggregate>();
    if (!shape.global_aggregate->groups.empty() ||
        shape.global_aggregate->expressions.size() != 1 ||
        shape.global_aggregate->expressions[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    auto &sum = shape.global_aggregate->expressions[0]
                    ->Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        sum.children[0]->return_type.id() != LogicalTypeId::DECIMAL ||
        sum.children[0]->return_type.InternalType() != PhysicalType::INT64) {
        return false;
    }
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_FILTER ||
        current->children.size() != 1 || current->expressions.size() != 1) {
        return false;
    }
    shape.threshold_filter = &current->Cast<LogicalFilter>();
    auto &threshold = *shape.threshold_filter->expressions[0];
    if (threshold.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON ||
        threshold.Cast<BoundComparisonExpression>().GetExpressionType() !=
            ExpressionType::COMPARE_LESSTHAN) {
        return false;
    }
    current = current->children[0].get();
    current = PeelStageCorrelatedAvgProjections(current);
    if (!current || current->type != LogicalOperatorType::LOGICAL_DELIM_JOIN ||
        current->children.size() != 2) {
        return false;
    }
    shape.delim_join = &current->Cast<LogicalComparisonJoin>();
    if (shape.delim_join->join_type != JoinType::RIGHT ||
        shape.delim_join->conditions.empty() || shape.delim_join->predicate) {
        return false;
    }

    const LogicalOperator *left = current->children[0].get();
    const LogicalOperator *right = current->children[1].get();
    const auto *left_peeled = PeelStageCorrelatedAvgProjections(left);
    const auto *right_peeled = PeelStageCorrelatedAvgProjections(right);
    if (left_peeled && left_peeled->type ==
                           LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
        right_peeled && right_peeled->type ==
                            LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        shape.subquery_source = left;
        shape.subquery_aggregate =
            &left_peeled->Cast<LogicalAggregate>();
        shape.outer_join = &right_peeled->Cast<LogicalComparisonJoin>();
    } else if (right_peeled && right_peeled->type ==
                                  LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
               left_peeled && left_peeled->type ==
                                   LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        shape.subquery_source = right;
        shape.subquery_aggregate =
            &right_peeled->Cast<LogicalAggregate>();
        shape.outer_join = &left_peeled->Cast<LogicalComparisonJoin>();
    } else {
        return false;
    }
    if (shape.outer_join->join_type != JoinType::INNER ||
        shape.outer_join->conditions.size() != 1 ||
        shape.outer_join->predicate ||
        shape.outer_join->children.size() != 2 ||
        shape.subquery_aggregate->groups.size() != 1 ||
        shape.subquery_aggregate->expressions.size() != 1 ||
        shape.subquery_aggregate->children.size() != 1) {
        return false;
    }

    const LogicalOperator *outer_sources[2] = {
        shape.outer_join->children[0].get(),
        shape.outer_join->children[1].get()};
    const LogicalGet *outer_gets[2] = {
        FindStageUnaryBaseGet(*outer_sources[0], nullptr),
        FindStageUnaryBaseGet(*outer_sources[1], nullptr)};
    if (!outer_gets[0] || !outer_gets[1]) {
        return false;
    }
    vector<idx_t> filter_columns[2];
    vector<string> filter_literals[2];
    string ignored;
    const bool filtered[2] = {
        TryStageCorrelatedAvgDimensionFilters(
            *outer_gets[0], filter_columns[0], filter_literals[0], ignored),
        TryStageCorrelatedAvgDimensionFilters(
            *outer_gets[1], filter_columns[1], filter_literals[1], ignored)};
    if (filtered[0] == filtered[1]) {
        return false;
    }
    const idx_t dimension_side = filtered[0] ? 0 : 1;
    const idx_t fact_side = 1 - dimension_side;
    shape.dimension_source = outer_sources[dimension_side];
    shape.dimension_get = outer_gets[dimension_side];
    shape.fact_source = outer_sources[fact_side];
    shape.fact_get = outer_gets[fact_side];
    roles.dimension_filter_columns = filter_columns[dimension_side];
    roles.dimension_filter_literals = filter_literals[dimension_side];
    if (!shape.fact_get->table_filters.filters.empty() ||
        !ValidateStageGroupedScan(*shape.dimension_get, error) ||
        !ValidateStageGroupedScan(*shape.fact_get, error)) {
        return false;
    }

    auto &outer_condition = shape.outer_join->conditions[0];
    idx_t left_key = 0;
    idx_t right_key = 0;
    if (outer_condition.comparison != ExpressionType::COMPARE_EQUAL ||
        !TryStageCorrelatedAvgColumn(*outer_condition.left,
                                     *outer_sources[0], *outer_gets[0],
                                     left_key, error) ||
        !TryStageCorrelatedAvgColumn(*outer_condition.right,
                                     *outer_sources[1], *outer_gets[1],
                                     right_key, error)) {
        return false;
    }
    roles.dimension_key = dimension_side == 0 ? left_key : right_key;
    roles.fact_key = fact_side == 0 ? left_key : right_key;
    if (NativeScanColumnType(*shape.dimension_get, roles.dimension_key) !=
            NativeScanColumnType(*shape.fact_get, roles.fact_key) ||
        (NativeScanColumnType(*shape.fact_get, roles.fact_key).id() !=
             LogicalTypeId::INTEGER &&
         NativeScanColumnType(*shape.fact_get, roles.fact_key).id() !=
             LogicalTypeId::BIGINT)) {
        return false;
    }

    auto &comparison = threshold.Cast<BoundComparisonExpression>();
    if (!TryStageCorrelatedAvgColumn(*comparison.left, *shape.fact_source,
                                     *shape.fact_get, roles.fact_quantity,
                                     error) ||
        !TryStageCorrelatedAvgColumn(*sum.children[0], *shape.fact_source,
                                     *shape.fact_get, roles.fact_price,
                                     error)) {
        return false;
    }
    const auto quantity_type =
        NativeScanColumnType(*shape.fact_get, roles.fact_quantity);
    const auto price_type = NativeScanColumnType(*shape.fact_get,
                                                 roles.fact_price);
    if (quantity_type.id() != LogicalTypeId::DECIMAL ||
        quantity_type.InternalType() != PhysicalType::INT64 ||
        price_type.id() != LogicalTypeId::DECIMAL ||
        price_type.InternalType() != PhysicalType::INT64 ||
        roles.fact_price == roles.fact_quantity) {
        return false;
    }

    shape.subquery_input = shape.subquery_aggregate->children[0].get();
    const LogicalOperator *sub_join_source =
        PeelStageCorrelatedAvgProjections(shape.subquery_input);
    if (!sub_join_source || sub_join_source->type !=
                                LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        sub_join_source->children.size() != 2) {
        return false;
    }
    shape.subquery_join =
        &sub_join_source->Cast<LogicalComparisonJoin>();
    const LogicalOperator *sub_left = sub_join_source->children[0].get();
    const LogicalOperator *sub_right = sub_join_source->children[1].get();
    const LogicalGet *sub_left_get = FindStageUnaryBaseGet(*sub_left, nullptr);
    const LogicalGet *sub_right_get = FindStageUnaryBaseGet(*sub_right, nullptr);
    const bool left_delim =
        PeelStageCorrelatedAvgProjections(sub_left)->type ==
        LogicalOperatorType::LOGICAL_DELIM_GET;
    const bool right_delim =
        PeelStageCorrelatedAvgProjections(sub_right)->type ==
        LogicalOperatorType::LOGICAL_DELIM_GET;
    if (left_delim == right_delim || (sub_left_get && sub_right_get)) {
        return false;
    }
    shape.subquery_scan_source = left_delim ? sub_right : sub_left;
    shape.subquery_get = left_delim ? sub_right_get : sub_left_get;
    if (!shape.subquery_get ||
        !shape.subquery_get->table_filters.filters.empty() ||
        !ValidateStageGroupedScan(*shape.subquery_get, error)) {
        return false;
    }
    auto &avg_expression = *shape.subquery_aggregate->expressions[0];
    if (avg_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    auto &avg = avg_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(avg.function.name, "avg") || avg.IsDistinct() ||
        avg.filter || avg.order_bys || avg.children.size() != 1) {
        return false;
    }
    const auto *resolved_group = ResolveStageSemiUnaryExpression(
        *shape.subquery_aggregate->groups[0], *shape.subquery_input,
        *shape.subquery_join, error);
    const auto *resolved_avg = ResolveStageSemiUnaryExpression(
        *avg.children[0], *shape.subquery_input, *shape.subquery_join, error);
    if (!resolved_group || !resolved_avg ||
        !TryStageCorrelatedAvgColumn(*resolved_group,
                                     *shape.subquery_scan_source,
                                     *shape.subquery_get, roles.avg_key,
                                     error) ||
        !TryStageCorrelatedAvgColumn(*resolved_avg,
                                     *shape.subquery_scan_source,
                                     *shape.subquery_get, roles.avg_quantity,
                                     error) ||
        NativeScanColumnType(*shape.subquery_get, roles.avg_key) !=
            NativeScanColumnType(*shape.fact_get, roles.fact_key) ||
        NativeScanColumnType(*shape.subquery_get, roles.avg_quantity) !=
            quantity_type) {
        return false;
    }

    bool saw_multiplier = false;
    const LogicalOperator *wrapper = shape.subquery_source;
    while (wrapper != shape.subquery_aggregate) {
        if (!wrapper || wrapper->type !=
                            LogicalOperatorType::LOGICAL_PROJECTION ||
            wrapper->children.size() != 1) {
            return false;
        }
        auto &projection = wrapper->Cast<LogicalProjection>();
        for (auto &expression : projection.expressions) {
            const auto *candidate = StripInternalGroupedKeyWrappers(
                expression.get());
            if (!candidate || candidate->GetExpressionClass() !=
                                  ExpressionClass::BOUND_FUNCTION) {
                continue;
            }
            auto &function = candidate->Cast<BoundFunctionExpression>();
            if (function.function.name != "*" ||
                function.children.size() != 2) {
                continue;
            }
            double multiplier = 0;
            if (TryExactNumericConstant(*function.children[0], multiplier) ||
                TryExactNumericConstant(*function.children[1], multiplier)) {
                if (!std::isfinite(multiplier) || multiplier <= 0.0 ||
                    saw_multiplier) {
                    return false;
                }
                roles.threshold_multiplier = multiplier;
                saw_multiplier = true;
            }
        }
        wrapper = wrapper->children[0].get();
    }
    return saw_multiplier;
}

enum StageCorrelatedAvgSlot : NativeSlotId {
    CAVG_AVG_KEY = 0,
    CAVG_AVG_QUANTITY = 1,
    CAVG_AVG_GROUP_ID = 2,
    CAVG_AVG_RESULT_STATE = 3,
    CAVG_DIM_KEY = 4,
    CAVG_DIM_FILTER_0 = 5,
    CAVG_DIM_FILTER_1 = 6,
    CAVG_DIM_MATCH_0 = 7,
    CAVG_DIM_MATCH_1 = 8,
    CAVG_DIM_PREDICATE = 9,
    CAVG_FACT_KEY = 10,
    CAVG_FACT_PRICE = 11,
    CAVG_FACT_QUANTITY = 12,
    CAVG_JOINED_KEY = 13,
    CAVG_JOINED_PRICE = 14,
    CAVG_JOINED_QUANTITY = 15,
    CAVG_LOOKUP_GROUP_ID = 16,
    CAVG_LOOKUP_AVG = 17,
    CAVG_THRESHOLD_PREDICATE = 18,
    CAVG_GLOBAL_RESULT = 19,
};

enum StageCorrelatedAvgStage : NativeStageId {
    CAVG_AVG_SCAN = 0,
    CAVG_GROUP_ENCODE = 1,
    CAVG_GROUP_UPDATE = 2,
    CAVG_DIM_SCAN = 3,
    CAVG_DIM_EVALUATE = 4,
    CAVG_HASH_BUILD = 5,
    CAVG_FACT_SCAN = 6,
    CAVG_HASH_PROBE = 7,
    CAVG_GROUP_LOOKUP = 8,
    CAVG_THRESHOLD_EVALUATE = 9,
    CAVG_GLOBAL_AGGREGATE = 10,
};

constexpr NativeStateId CAVG_GROUP_STATE = 0;

constexpr NativeStateId CAVG_GROUPED_STATE = 1;

constexpr NativeStateId CAVG_HASH_STATE = 2;

unique_ptr<NativePlan> BuildStageCorrelatedAvgPlan(
    const StageCorrelatedAvgShape &shape,
    const StageCorrelatedAvgRoles &roles, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = {LogicalType::DOUBLE};
    plan->stage_requires_batch_bool_selection = true;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;

    vector<NativeTypedSlot> slots;
    const auto add = [&](NativeSlotId id, const LogicalType &type,
                         bool nullable) {
        slots.emplace_back(id, StageMultiJoinSlotType(type, nullable));
    };
    const auto key_type =
        NativeScanColumnType(*shape.fact_get, roles.fact_key);
    const auto quantity_type =
        NativeScanColumnType(*shape.fact_get, roles.fact_quantity);
    const auto price_type =
        NativeScanColumnType(*shape.fact_get, roles.fact_price);
    add(CAVG_AVG_KEY, key_type, true);
    add(CAVG_AVG_QUANTITY, quantity_type, true);
    slots.emplace_back(CAVG_AVG_GROUP_ID,
                       NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                           NativeStagePhysicalType::INT64,
                                           false));
    slots.emplace_back(CAVG_AVG_RESULT_STATE,
                       NativeStageSlotType(NativeStageLogicalType::DOUBLE,
                                           NativeStagePhysicalType::FLOAT64,
                                           true));
    add(CAVG_DIM_KEY, key_type, true);
    add(CAVG_DIM_FILTER_0, LogicalType::VARCHAR, true);
    add(CAVG_DIM_FILTER_1, LogicalType::VARCHAR, true);
    for (auto slot : {CAVG_DIM_MATCH_0, CAVG_DIM_MATCH_1,
                      CAVG_DIM_PREDICATE, CAVG_THRESHOLD_PREDICATE}) {
        slots.emplace_back(slot,
                           NativeStageSlotType(
                               NativeStageLogicalType::BOOLEAN,
                               NativeStagePhysicalType::BOOL, true));
    }
    add(CAVG_FACT_KEY, key_type, true);
    add(CAVG_FACT_PRICE, price_type, true);
    add(CAVG_FACT_QUANTITY, quantity_type, true);
    add(CAVG_JOINED_KEY, key_type, true);
    add(CAVG_JOINED_PRICE, price_type, true);
    add(CAVG_JOINED_QUANTITY, quantity_type, true);
    slots.emplace_back(CAVG_LOOKUP_GROUP_ID,
                       NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                           NativeStagePhysicalType::INT64,
                                           true));
    slots.emplace_back(CAVG_LOOKUP_AVG,
                       NativeStageSlotType(NativeStageLogicalType::DOUBLE,
                                           NativeStagePhysicalType::FLOAT64,
                                           true));
    slots.emplace_back(CAVG_GLOBAL_RESULT,
                       NativeStageSlotType(NativeStageLogicalType::DOUBLE,
                                           NativeStagePhysicalType::FLOAT64,
                                           true));

    NativeStageEvaluateRuntimeSpec dim_evaluate;
    dim_evaluate.stage_id = CAVG_DIM_EVALUATE;
    dim_evaluate.intersect_selection = true;
    dim_evaluate.predicate_slot = CAVG_DIM_PREDICATE;
    dim_evaluate.string_bools.push_back(MakeStageStringBool(
        CAVG_DIM_FILTER_0, CAVG_DIM_MATCH_0, TQEX_STRING_PREDICATE_EQ,
        roles.dimension_filter_literals[0]));
    dim_evaluate.string_bools.push_back(MakeStageStringBool(
        CAVG_DIM_FILTER_1, CAVG_DIM_MATCH_1, TQEX_STRING_PREDICATE_EQ,
        roles.dimension_filter_literals[1]));
    dim_evaluate.expression_input_slots = {CAVG_DIM_MATCH_0,
                                           CAVG_DIM_MATCH_1};
    auto &dim_instructions = dim_evaluate.expression_instructions;
    AddStageExpressionColumn(dim_instructions, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(dim_instructions, 1,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(dim_instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(dim_evaluate, CAVG_DIM_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);

    NativeStageEvaluateRuntimeSpec threshold_evaluate;
    threshold_evaluate.stage_id = CAVG_THRESHOLD_EVALUATE;
    threshold_evaluate.intersect_selection = true;
    threshold_evaluate.predicate_slot = CAVG_THRESHOLD_PREDICATE;
    threshold_evaluate.expression_input_slots = {CAVG_JOINED_QUANTITY,
                                                 CAVG_LOOKUP_AVG};
    auto &threshold_instructions =
        threshold_evaluate.expression_instructions;
    AddStageExpressionColumn(threshold_instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionOp(threshold_instructions,
                         TQEX_EXPRESSION_OPCODE_CAST,
                         TQEX_EXPRESSION_SCALAR_FLOAT64);
    AddStageExpressionColumn(threshold_instructions, 1,
                             TQEX_EXPRESSION_SCALAR_FLOAT64);
    AddStageExpressionDoubleConstant(threshold_instructions,
                                     roles.threshold_multiplier);
    AddStageExpressionOp(threshold_instructions,
                         TQEX_EXPRESSION_OPCODE_MULTIPLY,
                         TQEX_EXPRESSION_SCALAR_FLOAT64);
    AddStageExpressionOp(threshold_instructions,
                         TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(threshold_evaluate,
                             CAVG_THRESHOLD_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);

    const vector<NativeSlotId> avg_scan_slots {CAVG_AVG_KEY,
                                               CAVG_AVG_QUANTITY};
    const vector<NativeSlotId> dim_scan_slots {
        CAVG_DIM_KEY, CAVG_DIM_FILTER_0, CAVG_DIM_FILTER_1};
    const vector<NativeSlotId> dim_outputs {
        CAVG_DIM_MATCH_0, CAVG_DIM_MATCH_1, CAVG_DIM_PREDICATE};
    const vector<NativeSlotId> fact_scan_slots {
        CAVG_FACT_KEY, CAVG_FACT_PRICE, CAVG_FACT_QUANTITY};
    const vector<NativeSlotId> joined_slots {
        CAVG_JOINED_KEY, CAVG_JOINED_PRICE, CAVG_JOINED_QUANTITY};

    vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, avg_scan_slots, 1024ULL * 1024ULL,
                       64ULL * 1024ULL * 1024ULL);
    scans.emplace_back(1, dim_scan_slots, 1024ULL * 1024ULL,
                       64ULL * 1024ULL * 1024ULL);
    scans.emplace_back(2, fact_scan_slots, 1024ULL * 1024ULL,
                       64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluations;
    evaluations.emplace_back(
        dim_scan_slots, dim_outputs, CAVG_DIM_PREDICATE, true,
        NumericCast<uint32_t>(dim_evaluate.string_bools.size() +
                              dim_evaluate.expression_instructions.size()));
    evaluations.emplace_back(
        vector<NativeSlotId> {CAVG_JOINED_QUANTITY, CAVG_LOOKUP_AVG},
        vector<NativeSlotId> {CAVG_THRESHOLD_PREDICATE},
        CAVG_THRESHOLD_PREDICATE, true,
        NumericCast<uint32_t>(
            threshold_evaluate.expression_instructions.size()));
    vector<NativeHashBuildStageSpec> builds;
    builds.emplace_back(CAVG_HASH_STATE, NativeStageJoinKind::INNER, true,
                        vector<NativeSlotId> {CAVG_DIM_KEY},
                        vector<NativeSlotId> {}, 262144,
                        10ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probes;
    probes.emplace_back(
        CAVG_HASH_STATE, vector<NativeSlotId> {CAVG_FACT_KEY},
        fact_scan_slots, vector<NativeSlotId> {}, joined_slots);
    vector<NativeGroupEncodeStageSpec> groups;
    groups.emplace_back(CAVG_GROUP_STATE,
                        vector<NativeSlotId> {CAVG_AVG_KEY},
                        CAVG_AVG_GROUP_ID, 10ULL * 1024ULL * 1024ULL);
    vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        CAVG_GROUPED_STATE, CAVG_GROUP_STATE, CAVG_AVG_GROUP_ID,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::AVG, CAVG_AVG_QUANTITY,
            CAVG_AVG_RESULT_STATE)});
    vector<NativeGroupLookupStageSpec> lookups;
    lookups.emplace_back(
        CAVG_GROUP_STATE, CAVG_GROUPED_STATE, CAVG_JOINED_KEY,
        CAVG_LOOKUP_GROUP_ID, vector<uint32_t> {0},
        vector<NativeSlotId> {CAVG_LOOKUP_AVG});
    vector<NativeGlobalAggregateStageSpec> globals;
    globals.emplace_back(NativeStageAggregateKind::SUM, CAVG_JOINED_PRICE,
                         CAVG_GLOBAL_RESULT, roles.final_divisor);

    vector<NativeStageNode> nodes;
    nodes.emplace_back(CAVG_AVG_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, avg_scan_slots, 0);
    nodes.emplace_back(CAVG_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
                       vector<NativeStageId> {CAVG_AVG_SCAN},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {CAVG_AVG_KEY},
                       vector<NativeSlotId> {CAVG_AVG_GROUP_ID}, 0);
    nodes.emplace_back(
        CAVG_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {CAVG_GROUP_ENCODE},
        vector<NativeStateId> {CAVG_GROUP_STATE},
        vector<NativeSlotId> {CAVG_AVG_GROUP_ID, CAVG_AVG_QUANTITY},
        vector<NativeSlotId> {CAVG_AVG_RESULT_STATE}, 0);
    nodes.emplace_back(CAVG_DIM_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, dim_scan_slots, 1);
    nodes.emplace_back(CAVG_DIM_EVALUATE, NativeStageKind::EVALUATE,
                       vector<NativeStageId> {CAVG_DIM_SCAN},
                       vector<NativeStateId> {}, dim_scan_slots, dim_outputs,
                       0);
    nodes.emplace_back(
        CAVG_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {CAVG_DIM_EVALUATE},
        vector<NativeStateId> {}, vector<NativeSlotId> {CAVG_DIM_KEY},
        vector<NativeSlotId> {}, 0);
    nodes.emplace_back(CAVG_FACT_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, fact_scan_slots, 2);
    nodes.emplace_back(CAVG_HASH_PROBE, NativeStageKind::HASH_PROBE,
                       vector<NativeStageId> {CAVG_FACT_SCAN},
                       vector<NativeStateId> {CAVG_HASH_STATE},
                       fact_scan_slots, joined_slots, 0);
    nodes.emplace_back(
        CAVG_GROUP_LOOKUP, NativeStageKind::GROUP_LOOKUP,
        vector<NativeStageId> {CAVG_HASH_PROBE},
        vector<NativeStateId> {CAVG_GROUP_STATE, CAVG_GROUPED_STATE},
        vector<NativeSlotId> {CAVG_JOINED_KEY},
        vector<NativeSlotId> {CAVG_LOOKUP_GROUP_ID, CAVG_LOOKUP_AVG}, 0);
    nodes.emplace_back(
        CAVG_THRESHOLD_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {CAVG_GROUP_LOOKUP},
        vector<NativeStateId> {},
        vector<NativeSlotId> {CAVG_JOINED_QUANTITY, CAVG_LOOKUP_AVG},
        vector<NativeSlotId> {CAVG_THRESHOLD_PREDICATE}, 1);
    nodes.emplace_back(
        CAVG_GLOBAL_AGGREGATE, NativeStageKind::GLOBAL_AGGREGATE,
        vector<NativeStageId> {CAVG_THRESHOLD_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {CAVG_JOINED_PRICE},
        vector<NativeSlotId> {CAVG_GLOBAL_RESULT}, 0);

    NativeStageGraphBudget budget(
        16, 32, 8, 1024ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 10ULL * 1024ULL * 1024ULL, 1,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scans),
        std::move(evaluations), std::move(builds), std::move(probes),
        std::move(groups), std::move(updates), std::move(lookups),
        std::move(globals), vector<NativeFinalOrderStageSpec> {},
        vector<NativeFinalProjectStageSpec> {}, CAVG_GLOBAL_AGGREGATE,
        std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "correlated AVG stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " + std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec avg_runtime;
    avg_runtime.stage_id = CAVG_AVG_SCAN;
    avg_runtime.scan = CopyStageGroupedScan(*shape.subquery_get);
    avg_runtime.output_slots = avg_scan_slots;
    avg_runtime.output_sources = {roles.avg_key, roles.avg_quantity};
    plan->stage_scan_runtime_specs.push_back(std::move(avg_runtime));
    NativeStageScanRuntimeSpec dim_runtime;
    dim_runtime.stage_id = CAVG_DIM_SCAN;
    dim_runtime.scan = CopyStageGroupedScan(*shape.dimension_get);
    dim_runtime.output_slots = dim_scan_slots;
    dim_runtime.output_sources = {roles.dimension_key,
                                  roles.dimension_filter_columns[0],
                                  roles.dimension_filter_columns[1]};
    plan->stage_scan_runtime_specs.push_back(std::move(dim_runtime));
    NativeStageScanRuntimeSpec fact_runtime;
    fact_runtime.stage_id = CAVG_FACT_SCAN;
    fact_runtime.scan = CopyStageGroupedScan(*shape.fact_get);
    fact_runtime.output_slots = fact_scan_slots;
    fact_runtime.output_sources = {roles.fact_key, roles.fact_price,
                                   roles.fact_quantity};
    plan->stage_scan_runtime_specs.push_back(std::move(fact_runtime));
    plan->stage_evaluate_runtime_specs.push_back(std::move(dim_evaluate));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(threshold_evaluate));
    plan->stage_graph = std::move(graph);
    return plan;
}

} // namespace

bool IsStageCorrelatedAvgCandidate(const LogicalOperator &root) {
    StageCorrelatedAvgShape shape;
    StageCorrelatedAvgRoles roles;
    string error;
    return TryParseStageCorrelatedAvgShape(root, shape, roles, error);
}

NativePlanCandidate LowerStageCorrelatedAvg(const LogicalOperator &root) {
    StageCorrelatedAvgShape shape;
    StageCorrelatedAvgRoles roles;
    string error;
    if (!TryParseStageCorrelatedAvgShape(root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error.empty() ? "correlated AVG shape is unsupported" : error,
            "PROJECTION/AGGREGATE/FILTER/DELIM_JOIN");
    }
    auto plan = BuildStageCorrelatedAvgPlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "PROJECTION/AGGREGATE/FILTER/DELIM_JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete correlated AVG lookup and global SUM lowered to a validated native stage graph",
        "PROJECTION/AGGREGATE/FILTER/DELIM_JOIN/stage_graph");
    return result;
}

namespace {

struct StageScalarHavingSumShape {
    const LogicalProjection *outer_projection = nullptr;
    const LogicalOrder *order = nullptr;
    const LogicalComparisonJoin *scalar_join = nullptr;
    StageMultiJoinRevenueShape grouped;
    StageMultiJoinRevenueShape scalar;
};

bool TryStageScalarHavingJoinShape(
    const LogicalOperator *source, StageMultiJoinRevenueShape &shape,
    const LogicalAggregate *expected_aggregate, string &error) {
    const LogicalOperator *current = source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "scalar-HAVING SUM projection chain is malformed";
            return false;
        }
        current = current->children[0].get();
    }
    if (current != expected_aggregate || current->children.size() != 1) {
        error = "scalar-HAVING SUM aggregate is not on a unary projection path";
        return false;
    }
    shape.aggregate = expected_aggregate;
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
           current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1) {
            error = "scalar-HAVING SUM input wrapper is malformed";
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
        shape.leaves.size() < 2 || shape.leaves.size() > 8 ||
        !ParseStageMultiJoinConditions(*shape.root, shape, error)) {
        return false;
    }
    return true;
}

void FindStageScalarHavingPlainSums(
    const LogicalOperator &node, vector<const LogicalAggregate *> &result) {
    if (node.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        auto &aggregate = node.Cast<LogicalAggregate>();
        if (aggregate.groups.empty() && aggregate.expressions.size() == 1 &&
            aggregate.expressions[0]->GetExpressionClass() ==
                ExpressionClass::BOUND_AGGREGATE) {
            auto &sum = aggregate.expressions[0]
                            ->Cast<BoundAggregateExpression>();
            if ((StringUtil::CIEquals(sum.function.name, "sum") ||
                 StringUtil::CIEquals(sum.function.name,
                                      "sum_no_overflow")) &&
                !sum.IsDistinct() && !sum.filter && !sum.order_bys &&
                sum.children.size() == 1) {
                result.push_back(&aggregate);
            }
        }
    }
    for (const auto &child : node.children) {
        FindStageScalarHavingPlainSums(*child, result);
    }
}

bool TryStageScalarHavingProduct(
    const StageMultiJoinRevenueShape &shape, StageMultiJoinColumn &left,
    StageMultiJoinColumn &right, uint8_t &scale, string &error) {
    if (!shape.aggregate || shape.aggregate->expressions.size() != 1 ||
        shape.aggregate->expressions[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "scalar-HAVING requires one bound SUM";
        return false;
    }
    auto &sum = shape.aggregate->expressions[0]
                    ->Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        sum.return_type.id() != LogicalTypeId::DECIMAL ||
        sum.return_type.InternalType() != PhysicalType::INT128) {
        error = "scalar-HAVING aggregate must be one exact DECIMAL SUM";
        return false;
    }
    const auto *input = ResolveStageMultiJoinAggregateInput(
        *sum.children[0], shape, error);
    input = StripNativeCasts(input);
    if (!input || input->GetExpressionClass() !=
                      ExpressionClass::BOUND_FUNCTION) {
        error = "scalar-HAVING SUM input must be a product";
        return false;
    }
    auto &product = input->Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2) {
        error = "scalar-HAVING SUM input must contain exactly two product operands";
        return false;
    }
    const auto *lhs = StripNativeCasts(product.children[0].get());
    const auto *rhs = StripNativeCasts(product.children[1].get());
    if (!lhs || !rhs || lhs->GetExpressionClass() !=
                             ExpressionClass::BOUND_COLUMN_REF ||
        rhs->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        !TryResolveStageMultiJoinColumn(
            lhs->Cast<BoundColumnRefExpression>(), shape, left, error) ||
        !TryResolveStageMultiJoinColumn(
            rhs->Cast<BoundColumnRefExpression>(), shape, right, error)) {
        if (error.empty()) {
            error = "scalar-HAVING product operands must be direct scan columns";
        }
        return false;
    }
    const auto &left_type = NativeScanColumnType(
        *shape.leaves[left.leaf_index].get, left.scan_index);
    const auto &right_type = NativeScanColumnType(
        *shape.leaves[right.leaf_index].get, right.scan_index);
    const LogicalType *decimal = nullptr;
    const LogicalType *integer = nullptr;
    if (left_type.id() == LogicalTypeId::DECIMAL) {
        decimal = &left_type;
        integer = &right_type;
    } else if (right_type.id() == LogicalTypeId::DECIMAL) {
        decimal = &right_type;
        integer = &left_type;
    }
    if (!decimal || decimal->InternalType() != PhysicalType::INT64 ||
        (integer->id() != LogicalTypeId::INTEGER &&
         integer->id() != LogicalTypeId::BIGINT)) {
        error = "scalar-HAVING product requires one INT64 DECIMAL and one integer carrier";
        return false;
    }
    if (right_type.id() == LogicalTypeId::DECIMAL) {
        std::swap(left, right);
    }
    scale = DecimalType::GetScale(*decimal);
    if (DecimalType::GetScale(sum.return_type) != scale) {
        error = "scalar-HAVING SUM scale differs from its exact product";
        return false;
    }
    return true;
}

bool TryStageScalarHavingFractionExpression(
    const Expression &expression, uint64_t &numerator,
    uint64_t &denominator) {
    const auto *stripped = StripNativeCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    auto &function = stripped->Cast<BoundFunctionExpression>();
    if (function.function.name != "*" || function.children.size() != 2) {
        return false;
    }
    const Expression *constant = function.children[0].get();
    const Expression *other = function.children[1].get();
    if (StripNativeCasts(constant)->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        std::swap(constant, other);
    }
    constant = StripNativeCasts(constant);
    other = StripNativeCasts(other);
    if (!constant || !other || constant->GetExpressionClass() !=
                                 ExpressionClass::BOUND_CONSTANT ||
        other->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    auto &value = constant->Cast<BoundConstantExpression>().value;
    if (value.IsNull() || value.type().id() != LogicalTypeId::DECIMAL) {
        return false;
    }
    int64_t carrier = 0;
    switch (value.type().InternalType()) {
    case PhysicalType::INT16:
        carrier = value.GetValueUnsafe<int16_t>();
        break;
    case PhysicalType::INT32:
        carrier = value.GetValueUnsafe<int32_t>();
        break;
    case PhysicalType::INT64:
        carrier = value.GetValueUnsafe<int64_t>();
        break;
    case PhysicalType::INT128:
        if (!Hugeint::TryCast(value.GetValueUnsafe<hugeint_t>(), carrier)) {
            return false;
        }
        break;
    default:
        return false;
    }
    const auto scale = DecimalType::GetScale(value.type());
    if (carrier <= 0 || scale > 18) {
        return false;
    }
    uint64_t divisor = 1;
    for (uint8_t index = 0; index < scale; ++index) {
        divisor *= 10;
    }
    auto gcd_left = NumericCast<uint64_t>(carrier);
    auto gcd_right = divisor;
    while (gcd_right != 0) {
        const auto remainder = gcd_left % gcd_right;
        gcd_left = gcd_right;
        gcd_right = remainder;
    }
    const auto common = gcd_left;
    numerator = NumericCast<uint64_t>(carrier) / common;
    denominator = divisor / common;
    return true;
}

} // namespace

bool FindStageScalarHavingFraction(
    const LogicalOperator &node, uint64_t &numerator,
    uint64_t &denominator, uint32_t &matches) {
    for (const auto &expression : node.expressions) {
        uint64_t candidate_numerator = 0;
        uint64_t candidate_denominator = 1;
        if (TryStageScalarHavingFractionExpression(
                *expression, candidate_numerator,
                candidate_denominator)) {
            numerator = candidate_numerator;
            denominator = candidate_denominator;
            ++matches;
        }
    }
    for (const auto &child : node.children) {
        FindStageScalarHavingFraction(*child, numerator, denominator,
                                      matches);
    }
    return matches == 1;
}

namespace {

bool StageScalarHavingSameColumn(
    const StageMultiJoinColumn &left, const StageMultiJoinColumn &right,
    const StageMultiJoinRevenueShape &left_shape,
    const StageMultiJoinRevenueShape &right_shape,
    const vector<idx_t> &leaf_map) {
    return left.leaf_index < leaf_map.size() &&
           leaf_map[left.leaf_index] == right.leaf_index &&
           left_shape.leaves[left.leaf_index]
                   .get->GetColumnIds()[left.scan_index]
                   .GetPrimaryIndex() ==
               right_shape.leaves[right.leaf_index]
                   .get->GetColumnIds()[right.scan_index]
                   .GetPrimaryIndex();
}

bool StageScalarHavingSameConditions(
    const StageMultiJoinRevenueShape::Node &left,
    const StageMultiJoinRevenueShape::Node &right,
    const StageMultiJoinRevenueShape &left_shape,
    const StageMultiJoinRevenueShape &right_shape,
    const vector<idx_t> &leaf_map, bool swapped) {
    if (left.conditions.size() != right.conditions.size()) {
        return false;
    }
    vector<bool> used(right.conditions.size(), false);
    for (const auto &condition : left.conditions) {
        bool found = false;
        for (idx_t index = 0; index < right.conditions.size(); ++index) {
            if (used[index]) {
                continue;
            }
            const auto &candidate = right.conditions[index];
            const bool same = swapped
                                  ? StageScalarHavingSameColumn(
                                        condition.first, candidate.second,
                                        left_shape, right_shape, leaf_map) &&
                                        StageScalarHavingSameColumn(
                                            condition.second,
                                            candidate.first, left_shape,
                                            right_shape, leaf_map)
                                  : StageScalarHavingSameColumn(
                                        condition.first, candidate.first,
                                        left_shape, right_shape, leaf_map) &&
                                        StageScalarHavingSameColumn(
                                            condition.second,
                                            candidate.second, left_shape,
                                            right_shape, leaf_map);
            if (same) {
                used[index] = true;
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

bool StageScalarHavingSameTree(
    const StageMultiJoinRevenueShape::Node &left,
    const StageMultiJoinRevenueShape::Node &right,
    const StageMultiJoinRevenueShape &left_shape,
    const StageMultiJoinRevenueShape &right_shape,
    const vector<idx_t> &leaf_map) {
    if (left.leaf || right.leaf) {
        return left.leaf && right.leaf &&
               leaf_map[left.leaf_index] == right.leaf_index;
    }
    const bool normal =
        StageScalarHavingSameConditions(left, right, left_shape,
                                        right_shape, leaf_map, false) &&
        StageScalarHavingSameTree(*left.left, *right.left, left_shape,
                                  right_shape, leaf_map) &&
        StageScalarHavingSameTree(*left.right, *right.right, left_shape,
                                  right_shape, leaf_map);
    if (normal) {
        return true;
    }
    return StageScalarHavingSameConditions(left, right, left_shape,
                                           right_shape, leaf_map, true) &&
           StageScalarHavingSameTree(*left.left, *right.right, left_shape,
                                     right_shape, leaf_map) &&
           StageScalarHavingSameTree(*left.right, *right.left, left_shape,
                                     right_shape, leaf_map);
}

bool TryParseStageScalarHavingSum(
    const LogicalOperator &root, StageScalarHavingSumShape &shape,
    StageMultiJoinRevenueRoles &roles, string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return false;
        }
        shape.outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        return false;
    }
    shape.order = &current->Cast<LogicalOrder>();
    const LogicalOperator *order_input = current->children[0].get();
    current = order_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "scalar-HAVING output projection chain is malformed";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        return false;
    }
    shape.scalar_join = &current->Cast<LogicalComparisonJoin>();
    if (shape.scalar_join->join_type != JoinType::INNER ||
        shape.scalar_join->predicate ||
        shape.scalar_join->conditions.size() != 1) {
        error = "scalar-HAVING requires one predicate-free INNER comparison join";
        return false;
    }
    const LogicalAggregate *grouped_aggregate = nullptr;
    idx_t grouped_side = 0;
    for (idx_t side = 0; side < 2; ++side) {
        const LogicalOperator *candidate = current->children[side].get();
        while (candidate->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               candidate->children.size() == 1) {
            candidate = candidate->children[0].get();
        }
        if (candidate->type ==
                LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
            candidate->Cast<LogicalAggregate>().groups.size() == 1 &&
            candidate->Cast<LogicalAggregate>().expressions.size() == 1) {
            if (grouped_aggregate) {
                error = "scalar-HAVING has multiple grouped sides";
                return false;
            }
            grouped_aggregate = &candidate->Cast<LogicalAggregate>();
            grouped_side = side;
        }
    }
    if (!grouped_aggregate) {
        return false;
    }
    auto comparison = shape.scalar_join->conditions[0].comparison;
    if ((grouped_side == 0 && comparison !=
                                  ExpressionType::COMPARE_GREATERTHAN) ||
        (grouped_side == 1 && comparison !=
                                  ExpressionType::COMPARE_LESSTHAN)) {
        error = "scalar-HAVING comparison must be grouped SUM greater than scalar SUM fraction";
        return false;
    }
    const auto *grouped_source = current->children[grouped_side].get();
    const auto *scalar_source = current->children[1 - grouped_side].get();
    if (!TryStageScalarHavingJoinShape(grouped_source, shape.grouped,
                                       grouped_aggregate, error)) {
        return false;
    }
    vector<const LogicalAggregate *> scalar_sums;
    FindStageScalarHavingPlainSums(*scalar_source, scalar_sums);
    if (scalar_sums.size() != 1 ||
        !TryStageScalarHavingJoinShape(
            scalar_sums[0], shape.scalar, scalar_sums[0], error)) {
        if (error.empty()) {
            error = "scalar-HAVING scalar branch requires one plain SUM";
        }
        return false;
    }
    if (shape.grouped.leaves.size() != shape.scalar.leaves.size()) {
        error = "scalar-HAVING grouped and scalar join scans differ";
        return false;
    }
    vector<idx_t> leaf_map(shape.grouped.leaves.size(), DConstants::INVALID_INDEX);
    vector<bool> used(shape.scalar.leaves.size(), false);
    for (idx_t left_index = 0; left_index < shape.grouped.leaves.size();
         ++left_index) {
        optional_idx match;
        for (idx_t right_index = 0; right_index < shape.scalar.leaves.size();
             ++right_index) {
            if (!used[right_index] && StageSameBoundTable(
                    *shape.grouped.leaves[left_index].get,
                    *shape.scalar.leaves[right_index].get)) {
                if (match.IsValid()) {
                    error = "scalar-HAVING table mapping is ambiguous";
                    return false;
                }
                match = right_index;
            }
        }
        if (!match.IsValid()) {
            error = "scalar-HAVING grouped and scalar scans are not structurally equivalent";
            return false;
        }
        leaf_map[left_index] = match.GetIndex();
        used[match.GetIndex()] = true;
    }
    if (!StageScalarHavingSameTree(*shape.grouped.root, *shape.scalar.root,
                                   shape.grouped, shape.scalar, leaf_map)) {
        error = "scalar-HAVING grouped and scalar join trees differ";
        return false;
    }
    StageMultiJoinColumn grouped_left;
    StageMultiJoinColumn grouped_right;
    StageMultiJoinColumn scalar_left;
    StageMultiJoinColumn scalar_right;
    uint8_t grouped_scale = 0;
    uint8_t scalar_scale = 0;
    if (!TryStageScalarHavingProduct(shape.grouped, grouped_left,
                                     grouped_right, grouped_scale, error) ||
        !TryStageScalarHavingProduct(shape.scalar, scalar_left,
                                     scalar_right, scalar_scale, error) ||
        grouped_scale != scalar_scale) {
        return false;
    }
    const bool same_product =
        (StageScalarHavingSameColumn(grouped_left, scalar_left,
                                    shape.grouped, shape.scalar, leaf_map) &&
         StageScalarHavingSameColumn(grouped_right, scalar_right,
                                    shape.grouped, shape.scalar, leaf_map)) ||
        (StageScalarHavingSameColumn(grouped_left, scalar_right,
                                    shape.grouped, shape.scalar, leaf_map) &&
         StageScalarHavingSameColumn(grouped_right, scalar_left,
                                    shape.grouped, shape.scalar, leaf_map));
    if (!same_product) {
        error = "scalar-HAVING grouped and scalar SUM products differ";
        return false;
    }
    uint32_t fraction_matches = 0;
    if (!FindStageScalarHavingFraction(*scalar_source,
                                       roles.having_numerator,
                                       roles.having_denominator,
                                       fraction_matches) ||
        fraction_matches != 1) {
        error = "scalar-HAVING scalar SUM must be multiplied by one positive exact DECIMAL fraction";
        return false;
    }
    if (!ParseStageMultiJoinLeafFilters(shape.grouped, roles, error)) {
        return false;
    }
    if (!shape.grouped.post_join_filters.empty()) {
        error = "scalar-HAVING post-join filters are unsupported";
        return false;
    }
    StageMultiJoinColumn group;
    if (!TryResolveStageMultiJoinAggregateColumn(
            *grouped_aggregate->groups[0], shape.grouped, group, error)) {
        return false;
    }
    const auto &group_type = NativeScanColumnType(
        *shape.grouped.leaves[group.leaf_index].get, group.scan_index);
    if (group_type.id() != LogicalTypeId::INTEGER &&
        group_type.id() != LogicalTypeId::BIGINT) {
        error = "scalar-HAVING group key must be INTEGER or BIGINT";
        return false;
    }
    if (shape.order->orders.size() != 1) {
        error = "scalar-HAVING requires one ORDER BY key";
        return false;
    }
    const auto *resolved_order = ResolveStageSemiUnaryExpression(
        *shape.order->orders[0].expression, *order_input,
        *shape.scalar_join, error);
    if (!resolved_order) {
        error = "scalar-HAVING ORDER BY key cannot be resolved through its output projections";
        return false;
    }
    idx_t order_source = 0;
    if (!TryResolveStageAggregateOutput(
            *resolved_order, *grouped_source,
            *grouped_aggregate, order_source, error) ||
        order_source != 1 ||
        shape.order->orders[0].type != OrderType::DESCENDING) {
        error = "scalar-HAVING must order by grouped SUM descending";
        return false;
    }
    const auto &sum_type = grouped_aggregate->expressions[0]->return_type;
    if (sum_type.id() != LogicalTypeId::DECIMAL ||
        (!root.types.empty() &&
         (root.types.size() != 2 ||
          (root.types[0].id() != LogicalTypeId::INTEGER &&
           root.types[0].id() != LogicalTypeId::BIGINT) ||
          root.types[1].id() != LogicalTypeId::DECIMAL ||
          DecimalType::GetScale(root.types[1]) !=
              DecimalType::GetScale(sum_type)))) {
        error = "scalar-HAVING public output must be group key followed by SUM (root=";
        for (idx_t index = 0; index < root.types.size(); ++index) {
            if (index) error += ",";
            error += root.types[index].ToString();
        }
        error += "; group=" + group_type.ToString() +
                 "; sum=" + sum_type.ToString() + ")";
        return false;
    }
    roles.groups = {group};
    roles.group_extract_year = {false};
    roles.group_types = {group_type};
    roles.price = grouped_left;
    roles.discount = grouped_right;
    roles.public_output_sources = {0, 1};
    roles.public_output_types = {group_type, sum_type};
    roles.order_sources = {1};
    roles.order_descending = {true};
    roles.order_nulls_first = {
        shape.order->orders[0].null_order == OrderByNullType::NULLS_FIRST};
    roles.direct_product_expression = true;
    // The resident expression ABI intentionally carries intermediates in
    // checked INT64. Wider products fail closed during evaluation.
    roles.direct_product_width = 18;
    roles.direct_product_scale = grouped_scale;
    roles.dynamic_sum_having = true;
    return true;
}

bool IsStageScalarHavingSumCandidate(const LogicalOperator &root) {
    StageScalarHavingSumShape shape;
    StageMultiJoinRevenueRoles roles;
    string error;
    return TryParseStageScalarHavingSum(root, shape, roles, error);
}

} // namespace

bool LooksLikeStageScalarHavingSum(const LogicalOperator &root) {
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
    return current->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
           current->children.size() == 2 &&
           current->Cast<LogicalComparisonJoin>().join_type ==
               JoinType::INNER &&
           current->Cast<LogicalComparisonJoin>().conditions.size() == 1 &&
           current->Cast<LogicalComparisonJoin>().conditions[0].comparison !=
               ExpressionType::COMPARE_EQUAL;
}

NativePlanCandidate LowerStageScalarHavingSum(const LogicalOperator &root) {
    StageScalarHavingSumShape shape;
    StageMultiJoinRevenueRoles roles;
    string error;
    if (!TryParseStageScalarHavingSum(root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error.empty() ? "scalar-HAVING SUM shape is unsupported"
                                : error,
            "ORDER_BY/PROJECTION/SCALAR_JOIN/GROUP_SUM");
    }
    auto plan = BuildStageMultiJoinRevenuePlan(shape.grouped, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/PROJECTION/SCALAR_JOIN/GROUP_SUM/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete scalar-HAVING grouped SUM and shared global SUM lowered to a validated native stage graph",
        "ORDER_BY/PROJECTION/SCALAR_JOIN/GROUP_SUM/stage_graph");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
