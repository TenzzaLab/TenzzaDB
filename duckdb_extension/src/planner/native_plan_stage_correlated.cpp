// SPDX-License-Identifier: Apache-2.0
// Stage-graph materialized CTE extrema and composite correlated sum lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

bool LooksLikeStageMaterializedRevenueMax(const LogicalOperator &root) {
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
               LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
           current->children.size() == 2;
}

namespace {

struct StageMaterializedRevenueMaxRoles {
    StageMultiJoinRevenueShape revenue;
    vector<StageMultiJoinLeafFilter> revenue_filters;
    StageMultiJoinColumn group;
    StageMultiJoinColumn price;
    StageMultiJoinColumn discount;
    const LogicalGet *supplier_get = nullptr;
    const LogicalOperator *supplier_source = nullptr;
    vector<idx_t> supplier_payloads;
    idx_t supplier_key = 0;
    LogicalType value_type;
    LogicalType sum_type;
    LogicalType subtract_type;
    int64_t one_raw = 0;
    vector<LogicalType> output_types;
};

const Expression *StripStageMaterializedRevenueCasts(
    const Expression *expression) {
    expression = StripInternalGroupedKeyWrappers(expression);
    while (expression && expression->GetExpressionClass() ==
                             ExpressionClass::BOUND_CAST) {
        expression = StripInternalGroupedKeyWrappers(
            expression->Cast<BoundCastExpression>().child.get());
    }
    return expression;
}

bool TryStageMaterializedRevenueRawConstant(const Expression &expression,
                                            int64_t &raw) {
    const auto *stripped = StripStageMaterializedRevenueCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &value =
        stripped->Cast<BoundConstantExpression>().value;
    if (value.IsNull()) {
        return false;
    }
    switch (value.type().InternalType()) {
    case PhysicalType::INT16:
        raw = value.GetValueUnsafe<int16_t>();
        return true;
    case PhysicalType::INT32:
        raw = value.GetValueUnsafe<int32_t>();
        return true;
    case PhysicalType::INT64:
        raw = value.GetValueUnsafe<int64_t>();
        return true;
    case PhysicalType::INT128:
        return Hugeint::TryCast(value.GetValueUnsafe<hugeint_t>(), raw);
    default:
        return false;
    }
}

bool TryStageMaterializedRevenueColumn(
    const Expression &expression, const StageMultiJoinRevenueShape &shape,
    StageMultiJoinColumn &column, string &error) {
    const auto *stripped = StripStageMaterializedRevenueCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "materialized revenue expression is not a direct scan column";
        return false;
    }
    return TryResolveStageMultiJoinColumn(
        stripped->Cast<BoundColumnRefExpression>(), shape, column, error);
}

void CollectStageMaterializedRevenueRefs(
    const LogicalOperator &node, vector<const LogicalCTERef *> &refs,
    vector<const BoundAggregateExpression *> &maxima) {
    if (node.type == LogicalOperatorType::LOGICAL_CTE_REF) {
        refs.push_back(&node.Cast<LogicalCTERef>());
    }
    for (const auto &expression : node.expressions) {
        if (expression->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
            continue;
        }
        auto &aggregate = expression->Cast<BoundAggregateExpression>();
        if (StringUtil::CIEquals(aggregate.function.name, "max")) {
            maxima.push_back(&aggregate);
        }
    }
    for (const auto &child : node.children) {
        CollectStageMaterializedRevenueRefs(*child, refs, maxima);
    }
}

bool TryParseStageMaterializedRevenueMax(
    const LogicalOperator &root, StageMaterializedRevenueMaxRoles &roles,
    string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "materialized revenue outer projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        return false;
    }
    auto &order = current->Cast<LogicalOrder>();
    const LogicalOperator *order_input = current->children[0].get();
    const LogicalProjection *public_projection = nullptr;
    current = order_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "materialized revenue output projection chain is malformed";
            return false;
        }
        public_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }
    if (!public_projection ||
        current->type != LogicalOperatorType::LOGICAL_MATERIALIZED_CTE ||
        current->children.size() != 2) {
        return false;
    }
    auto &cte = current->Cast<LogicalCTE>();
    const LogicalOperator *definition = current->children[0].get();
    while (definition->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (definition->children.size() != 1) {
            error = "materialized revenue CTE definition projection is malformed";
            return false;
        }
        definition = definition->children[0].get();
    }
    if (definition->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        definition->children.size() != 1) {
        error = "materialized revenue CTE must be one grouped aggregate";
        return false;
    }
    roles.revenue.aggregate = &definition->Cast<LogicalAggregate>();
    roles.revenue.aggregate_input = definition->children[0].get();
    roles.revenue.join_source = roles.revenue.aggregate_input;
    while ((roles.revenue.join_source->type ==
                LogicalOperatorType::LOGICAL_PROJECTION ||
            roles.revenue.join_source->type ==
                LogicalOperatorType::LOGICAL_FILTER) &&
           roles.revenue.join_source->children.size() == 1) {
        roles.revenue.join_source =
            roles.revenue.join_source->children[0].get();
    }
    if (roles.revenue.aggregate->groups.size() != 1 ||
        roles.revenue.aggregate->expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(*roles.revenue.aggregate, error) ||
        !CollectStageMultiJoinTree(roles.revenue.aggregate_input,
                                   roles.revenue, roles.revenue.root,
                                   error) ||
        roles.revenue.leaves.size() != 1 ||
        !ParseStageMultiJoinConditions(*roles.revenue.root, roles.revenue,
                                       error)) {
        if (error.empty()) {
            error = "materialized revenue CTE requires one scan, one group, and one SUM";
        }
        return false;
    }
    StageMultiJoinRevenueRoles filter_roles;
    if (!ParseStageMultiJoinLeafFilters(roles.revenue, filter_roles,
                                        error)) {
        return false;
    }
    roles.revenue_filters = std::move(filter_roles.leaf_filters);
    if (!TryResolveStageMultiJoinAggregateColumn(
            *roles.revenue.aggregate->groups[0], roles.revenue,
            roles.group, error)) {
        return false;
    }
    const auto &group_type = NativeScanColumnType(
        *roles.revenue.leaves[0].get, roles.group.scan_index);
    if (group_type.id() != LogicalTypeId::INTEGER &&
        group_type.id() != LogicalTypeId::BIGINT) {
        error = "materialized revenue group key must be INTEGER or BIGINT";
        return false;
    }
    auto &sum_expression = *roles.revenue.aggregate->expressions[0];
    if (sum_expression.GetExpressionClass() !=
        ExpressionClass::BOUND_AGGREGATE) {
        error = "materialized revenue aggregate is not bound";
        return false;
    }
    auto &sum = sum_expression.Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        sum.return_type.id() != LogicalTypeId::DECIMAL ||
        sum.return_type.InternalType() != PhysicalType::INT128) {
        error = "materialized revenue aggregate must be one exact DECIMAL SUM";
        return false;
    }
    const auto *sum_input = ResolveStageMultiJoinAggregateInput(
        *sum.children[0], roles.revenue, error);
    sum_input = StripStageMaterializedRevenueCasts(sum_input);
    if (!sum_input || sum_input->GetExpressionClass() !=
                          ExpressionClass::BOUND_FUNCTION) {
        error = "materialized revenue SUM input must be a product";
        return false;
    }
    auto &product = sum_input->Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2 ||
        product.return_type.id() != LogicalTypeId::DECIMAL ||
        product.return_type.InternalType() != PhysicalType::INT64) {
        error = "materialized revenue SUM input must be a resident DECIMAL product";
        return false;
    }
    const Expression *price_expression = product.children[0].get();
    const Expression *factor_expression =
        StripStageMaterializedRevenueCasts(product.children[1].get());
    if (!factor_expression || factor_expression->GetExpressionClass() !=
                                  ExpressionClass::BOUND_FUNCTION) {
        std::swap(price_expression, factor_expression);
        factor_expression =
            StripStageMaterializedRevenueCasts(factor_expression);
    }
    if (!factor_expression || factor_expression->GetExpressionClass() !=
                                  ExpressionClass::BOUND_FUNCTION) {
        error = "materialized revenue product requires a subtraction factor";
        return false;
    }
    auto &subtract = factor_expression->Cast<BoundFunctionExpression>();
    if (subtract.function.name != "-" || subtract.children.size() != 2 ||
        subtract.return_type.id() != LogicalTypeId::DECIMAL ||
        subtract.return_type.InternalType() != PhysicalType::INT64 ||
        !TryStageMaterializedRevenueRawConstant(*subtract.children[0],
                                                roles.one_raw) ||
        !TryStageMaterializedRevenueColumn(*price_expression,
                                           roles.revenue, roles.price,
                                           error) ||
        !TryStageMaterializedRevenueColumn(*subtract.children[1],
                                           roles.revenue, roles.discount,
                                           error)) {
        if (error.empty()) {
            error = "materialized revenue expression must be price * (one - discount)";
        }
        return false;
    }
    const auto &price_type = NativeScanColumnType(
        *roles.revenue.leaves[0].get, roles.price.scan_index);
    const auto &discount_type = NativeScanColumnType(
        *roles.revenue.leaves[0].get, roles.discount.scan_index);
    uint64_t expected_one = 1;
    for (uint8_t digit = 0;
         digit < DecimalType::GetScale(subtract.return_type); ++digit) {
        expected_one *= 10;
    }
    if (price_type.id() != LogicalTypeId::DECIMAL ||
        price_type.InternalType() != PhysicalType::INT64 ||
        discount_type.id() != LogicalTypeId::DECIMAL ||
        (discount_type.InternalType() != PhysicalType::INT32 &&
         discount_type.InternalType() != PhysicalType::INT64) ||
        DecimalType::GetScale(discount_type) !=
            DecimalType::GetScale(subtract.return_type) ||
        DecimalType::GetScale(product.return_type) !=
            DecimalType::GetScale(price_type) +
                DecimalType::GetScale(subtract.return_type) ||
        DecimalType::GetScale(sum.return_type) !=
            DecimalType::GetScale(product.return_type) ||
        roles.one_raw <= 0 ||
        NumericCast<uint64_t>(roles.one_raw) != expected_one) {
        error = "materialized revenue DECIMAL scales or exact one literal are inconsistent";
        return false;
    }
    roles.value_type = product.return_type;
    roles.sum_type = sum.return_type;
    roles.subtract_type = subtract.return_type;

    const LogicalOperator *body = current->children[1].get();
    while (body->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           body->children.size() == 1) {
        body = body->children[0].get();
    }
    if (body->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        body->children.size() != 2) {
        error = "materialized revenue body must join supplier rows to its CTE";
        return false;
    }
    auto &supplier_join = body->Cast<LogicalComparisonJoin>();
    if (supplier_join.join_type != JoinType::INNER || supplier_join.predicate ||
        supplier_join.conditions.size() != 1 ||
        supplier_join.conditions[0].comparison !=
            ExpressionType::COMPARE_EQUAL) {
        error = "materialized revenue supplier edge must be one INNER equality";
        return false;
    }
    const LogicalGet *left_get =
        FindStageUnaryBaseGet(*body->children[0], nullptr);
    const LogicalGet *right_get =
        FindStageUnaryBaseGet(*body->children[1], nullptr);
    if ((left_get != nullptr) == (right_get != nullptr)) {
        error = "materialized revenue body must contain exactly one supplier scan";
        return false;
    }
    const idx_t supplier_side = left_get ? 0 : 1;
    roles.supplier_get = left_get ? left_get : right_get;
    roles.supplier_source = body->children[supplier_side].get();
    const LogicalOperator *max_join_source =
        body->children[1 - supplier_side].get();
    const LogicalOperator *max_join_node = max_join_source;
    while (max_join_node->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           max_join_node->children.size() == 1) {
        max_join_node = max_join_node->children[0].get();
    }
    if (max_join_node->type !=
            LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        max_join_node->children.size() != 2 ||
        max_join_node->Cast<LogicalComparisonJoin>().join_type !=
            JoinType::INNER ||
        max_join_node->Cast<LogicalComparisonJoin>().predicate ||
        max_join_node->Cast<LogicalComparisonJoin>().conditions.size() != 1 ||
        max_join_node->Cast<LogicalComparisonJoin>()
                .conditions[0]
                .comparison != ExpressionType::COMPARE_EQUAL) {
        error = "materialized revenue MAX edge must be one INNER equality";
        return false;
    }
    vector<const LogicalCTERef *> refs;
    vector<const BoundAggregateExpression *> maxima;
    CollectStageMaterializedRevenueRefs(*max_join_source, refs, maxima);
    if (refs.size() != 2 || maxima.size() != 1 ||
        !StringUtil::CIEquals(maxima[0]->function.name, "max") ||
        maxima[0]->IsDistinct() || maxima[0]->filter ||
        maxima[0]->order_bys || maxima[0]->children.size() != 1 ||
        maxima[0]->return_type != roles.sum_type) {
        error = "materialized revenue body requires two CTE consumers and one plain MAX";
        return false;
    }
    for (const auto *ref : refs) {
        if (ref->cte_index != cte.table_index ||
            ref->chunk_types.size() != 2 ||
            ref->chunk_types[0] != group_type ||
            ref->chunk_types[1] != roles.sum_type) {
            error = "materialized revenue consumers do not reference the grouped CTE schema";
            return false;
        }
    }
    if (!ValidateStageGroupedScan(*roles.supplier_get, error) ||
        NativeScanColumnCount(*roles.supplier_get) != 4 ||
        !roles.supplier_get->table_filters.filters.empty() ||
        public_projection->expressions.size() != 5 ||
        (!root.types.empty() && root.types.size() != 5)) {
        error = "materialized revenue public supplier payload must contain four unfiltered columns and one SUM";
        return false;
    }
    for (idx_t output = 0; output < 4; ++output) {
        const auto *expression = StripStageMaterializedRevenueCasts(
            public_projection->expressions[output].get());
        idx_t scan_index = 0;
        if (!expression || expression->GetExpressionClass() !=
                               ExpressionClass::BOUND_COLUMN_REF ||
            !TryResolveGroupedScanBinding(
                *roles.supplier_source,
                expression->Cast<BoundColumnRefExpression>(),
                *roles.supplier_get, scan_index, error) ||
            NativeScanColumnType(*roles.supplier_get, scan_index) !=
                public_projection->expressions[output]->return_type ||
            (!root.types.empty() &&
             NativeScanColumnType(*roles.supplier_get, scan_index) !=
                 root.types[output])) {
            error = "materialized revenue public supplier output does not map directly to its scan";
            return false;
        }
        roles.supplier_payloads.push_back(scan_index);
    }
    if (public_projection->expressions[4]->return_type != roles.sum_type ||
        (!root.types.empty() && root.types[4] != roles.sum_type)) {
        error = "materialized revenue public total does not preserve the exact SUM type";
        return false;
    }
    const auto &supplier_condition = supplier_join.conditions[0];
    idx_t resolved_key = 0;
    uint32_t key_matches = 0;
    for (const auto *candidate : {supplier_condition.left.get(),
                                  supplier_condition.right.get()}) {
        const auto *expression =
            StripStageMaterializedRevenueCasts(candidate);
        if (!expression || expression->GetExpressionClass() !=
                               ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        idx_t scan_index = 0;
        string ignored;
        if (TryResolveGroupedScanBinding(
                *roles.supplier_source,
                expression->Cast<BoundColumnRefExpression>(),
                *roles.supplier_get, scan_index, ignored)) {
            resolved_key = scan_index;
            ++key_matches;
        }
    }
    if (key_matches != 1 ||
        NativeScanColumnType(*roles.supplier_get, resolved_key) !=
            group_type ||
        roles.supplier_payloads[0] != resolved_key ||
        order.orders.size() != 1 ||
        order.orders[0].type != OrderType::ASCENDING ||
        order.orders[0].null_order == OrderByNullType::NULLS_FIRST) {
        error = "materialized revenue supplier/group equality and ascending key order are inconsistent";
        return false;
    }
    const auto *order_expression = ResolveStageSemiUnaryExpression(
        *order.orders[0].expression, *order_input, *current, error);
    order_expression =
        StripStageMaterializedRevenueCasts(order_expression);
    idx_t order_scan_index = 0;
    if (!order_expression || order_expression->GetExpressionClass() !=
                                 ExpressionClass::BOUND_COLUMN_REF ||
        !TryResolveGroupedScanBinding(
            *roles.supplier_source,
            order_expression->Cast<BoundColumnRefExpression>(),
            *roles.supplier_get, order_scan_index, error) ||
        order_scan_index != resolved_key) {
        error = "materialized revenue ORDER BY must be its ascending supplier key";
        return false;
    }
    roles.supplier_key = resolved_key;
    roles.output_types.clear();
    for (auto scan_index : roles.supplier_payloads) {
        roles.output_types.push_back(
            NativeScanColumnType(*roles.supplier_get, scan_index));
    }
    roles.output_types.push_back(roles.sum_type);
    return true;
}

NativeStageSlotType StageMaterializedRevenueScanSlotType(
    const LogicalType &type, bool nullable) {
    if (type.id() == LogicalTypeId::DECIMAL &&
        type.InternalType() == PhysicalType::INT32) {
        return NativeStageSlotType(NativeStageLogicalType::INTEGER,
                                   NativeStagePhysicalType::INT32,
                                   nullable);
    }
    return StageMultiJoinSlotType(type, nullable);
}

unique_ptr<NativePlan> BuildStageMaterializedRevenueMaxPlan(
    const StageMaterializedRevenueMaxRoles &roles, string &error) {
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
    vector<NativeGroupEncodeStageSpec> groups;
    vector<NativeGroupUpdateStageSpec> updates;
    vector<NativeGroupLookupStageSpec> lookups;
    vector<NativeRowTopNStageSpec> row_topns;
    NativeSlotId next_slot = 0;
    NativeStageId next_stage = 0;
    NativeStateId next_state = 0;
    auto add_slot = [&](const NativeStageSlotType &type) {
        const auto slot = next_slot++;
        slots.emplace_back(slot, type);
        return slot;
    };
    const auto unique = [](vector<NativeSlotId> values) {
        vector<NativeSlotId> result;
        for (auto value : values) {
            if (std::find(result.begin(), result.end(), value) ==
                result.end()) {
                result.push_back(value);
            }
        }
        return result;
    };

    vector<idx_t> revenue_sources {roles.group.scan_index,
                                   roles.price.scan_index,
                                   roles.discount.scan_index};
    for (auto source : roles.revenue_filters[0].filter_scan_indices) {
        if (std::find(revenue_sources.begin(), revenue_sources.end(), source) ==
            revenue_sources.end()) {
            revenue_sources.push_back(source);
        }
    }
    vector<NativeSlotId> revenue_slots;
    for (auto source : revenue_sources) {
        revenue_slots.push_back(add_slot(StageMaterializedRevenueScanSlotType(
            NativeScanColumnType(*roles.revenue.leaves[0].get, source), true)));
    }
    const auto revenue_slot = [&](idx_t source) {
        auto found = std::find(revenue_sources.begin(), revenue_sources.end(),
                               source);
        if (found == revenue_sources.end()) {
            throw InternalException("materialized revenue scan slot is missing");
        }
        return revenue_slots[NumericCast<idx_t>(found - revenue_sources.begin())];
    };
    scans.emplace_back(0, revenue_slots, 256ULL * 1024ULL,
                       64ULL * 1024ULL * 1024ULL);
    const auto revenue_scan_stage = next_stage++;
    nodes.emplace_back(revenue_scan_stage, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, revenue_slots, 0);
    NativeStageScanRuntimeSpec revenue_scan;
    revenue_scan.stage_id = revenue_scan_stage;
    revenue_scan.scan =
        CopyStageGroupedScan(*roles.revenue.leaves[0].get);
    revenue_scan.output_slots = revenue_slots;
    revenue_scan.output_sources = revenue_sources;
    plan->stage_scan_runtime_specs.push_back(std::move(revenue_scan));

    NativeStageEvaluateRuntimeSpec value_runtime;
    const auto value_stage = next_stage++;
    value_runtime.stage_id = value_stage;
    value_runtime.filter_clauses = roles.revenue_filters[0].filter_clauses;
    value_runtime.filter_input_scalar_types =
        roles.revenue_filters[0].filter_scalar_types;
    value_runtime.filter_root_index =
        roles.revenue_filters[0].filter_root_index;
    for (auto source : roles.revenue_filters[0].filter_scan_indices) {
        value_runtime.filter_input_slots.push_back(revenue_slot(source));
    }
    const auto price_slot = revenue_slot(roles.price.scan_index);
    const auto discount_slot = revenue_slot(roles.discount.scan_index);
    value_runtime.expression_input_slots = {price_slot, discount_slot};
    auto &instructions = value_runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionConstant(instructions,
                               TQEX_EXPRESSION_SCALAR_INT64,
                               roles.one_raw);
    const auto &discount_type = NativeScanColumnType(
        *roles.revenue.leaves[0].get, roles.discount.scan_index);
    AddStageExpressionColumn(
        instructions, 1,
        discount_type.InternalType() == PhysicalType::INT32
            ? TQEX_EXPRESSION_SCALAR_INT32
            : TQEX_EXPRESSION_SCALAR_INT64);
    if (discount_type.InternalType() == PhysicalType::INT32) {
        AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_CAST,
                             TQEX_EXPRESSION_SCALAR_INT64);
    }
    tqex_expression_instruction subtract {};
    subtract.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT;
    subtract.result_type = TQEX_EXPRESSION_SCALAR_INT64;
    subtract.input_index = -1;
    subtract.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(
        DecimalType::GetWidth(roles.subtract_type),
        DecimalType::GetScale(roles.subtract_type));
    instructions.push_back(subtract);
    tqex_expression_instruction multiply {};
    multiply.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY;
    multiply.result_type = TQEX_EXPRESSION_SCALAR_INT64;
    multiply.input_index = -1;
    multiply.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(
        DecimalType::GetWidth(roles.value_type),
        DecimalType::GetScale(roles.value_type));
    instructions.push_back(multiply);
    const auto value_slot = add_slot(NativeStageSlotType(
        NativeStageLogicalType::DECIMAL, NativeStagePhysicalType::INT64,
        true, DecimalType::GetWidth(roles.value_type),
        DecimalType::GetScale(roles.value_type)));
    AddStageExpressionOutput(value_runtime, value_slot, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    vector<NativeSlotId> value_inputs = value_runtime.filter_input_slots;
    value_inputs.push_back(price_slot);
    value_inputs.push_back(discount_slot);
    value_inputs = unique(std::move(value_inputs));
    evaluations.emplace_back(
        value_inputs, vector<NativeSlotId> {value_slot},
        NATIVE_STAGE_INVALID_ID, false,
        NumericCast<uint32_t>(instructions.size() +
                              value_runtime.filter_clauses.size()));
    nodes.emplace_back(value_stage, NativeStageKind::EVALUATE,
                       vector<NativeStageId> {revenue_scan_stage},
                       vector<NativeStateId> {}, value_inputs,
                       vector<NativeSlotId> {value_slot}, 0);
    plan->stage_evaluate_runtime_specs.push_back(std::move(value_runtime));

    const auto group_state = next_state++;
    const auto aggregate_state = next_state++;
    const auto group_id_slot = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BIGINT, NativeStagePhysicalType::INT64,
        false));
    groups.emplace_back(group_state,
                        vector<NativeSlotId> {
                            revenue_slot(roles.group.scan_index)},
                        group_id_slot, 10ULL * 1024ULL * 1024ULL);
    const auto group_stage = next_stage++;
    nodes.emplace_back(
        group_stage, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {value_stage}, vector<NativeStateId> {},
        vector<NativeSlotId> {revenue_slot(roles.group.scan_index)},
        vector<NativeSlotId> {group_id_slot}, 0);
    const auto sum_slot = add_slot(NativeStageSlotType(
        NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT128_RESULT, true,
        DecimalType::GetWidth(roles.sum_type),
        DecimalType::GetScale(roles.sum_type)));
    updates.emplace_back(
        aggregate_state, group_state, group_id_slot,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::SUM, value_slot, sum_slot)});
    const auto update_stage = next_stage++;
    nodes.emplace_back(
        update_stage, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {group_stage},
        vector<NativeStateId> {group_state},
        vector<NativeSlotId> {group_id_slot, value_slot},
        vector<NativeSlotId> {sum_slot}, 0);

    vector<NativeSlotId> supplier_slots;
    for (auto source : roles.supplier_payloads) {
        supplier_slots.push_back(add_slot(StageMaterializedRevenueScanSlotType(
            NativeScanColumnType(*roles.supplier_get, source), true)));
    }
    scans.emplace_back(1, supplier_slots, 256ULL * 1024ULL,
                       64ULL * 1024ULL * 1024ULL);
    const auto supplier_scan_stage = next_stage++;
    nodes.emplace_back(supplier_scan_stage, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, supplier_slots, 1);
    NativeStageScanRuntimeSpec supplier_scan;
    supplier_scan.stage_id = supplier_scan_stage;
    supplier_scan.scan = CopyStageGroupedScan(*roles.supplier_get);
    supplier_scan.output_slots = supplier_slots;
    supplier_scan.output_sources = roles.supplier_payloads;
    plan->stage_scan_runtime_specs.push_back(std::move(supplier_scan));
    const auto key_position = NumericCast<idx_t>(
        std::find(roles.supplier_payloads.begin(),
                  roles.supplier_payloads.end(), roles.supplier_key) -
        roles.supplier_payloads.begin());
    const auto supplier_key_slot = supplier_slots[key_position];
    const auto lookup_group_slot = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BIGINT, NativeStagePhysicalType::INT64,
        true));
    const auto predicate_slot = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BOOLEAN, NativeStagePhysicalType::BOOL,
        true));
    lookups.emplace_back(
        group_state, aggregate_state, supplier_key_slot, lookup_group_slot,
        vector<uint32_t> {}, vector<NativeSlotId> {},
        vector<NativeGroupLookupSumPredicateSpec> {}, true,
        vector<NativeGroupLookupSumMaxPredicateSpec> {
            NativeGroupLookupSumMaxPredicateSpec(0, predicate_slot)});
    const auto lookup_stage = next_stage++;
    nodes.emplace_back(
        lookup_stage, NativeStageKind::GROUP_LOOKUP,
        vector<NativeStageId> {supplier_scan_stage},
        vector<NativeStateId> {group_state, aggregate_state},
        vector<NativeSlotId> {supplier_key_slot},
        vector<NativeSlotId> {lookup_group_slot, predicate_slot}, 0);

    vector<NativeSlotId> public_slots;
    for (idx_t output = 0; output < 4; ++output) {
        public_slots.push_back(add_slot(StageMultiJoinSlotType(
            roles.output_types[output], true)));
    }
    const auto public_sum_slot = add_slot(NativeStageSlotType(
        NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT128_RESULT, true,
        DecimalType::GetWidth(roles.sum_type),
        DecimalType::GetScale(roles.sum_type)));
    public_slots.push_back(public_sum_slot);
    const auto row_state = next_state++;
    row_topns.emplace_back(
        row_state,
        vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            supplier_key_slot, false, false)},
        supplier_slots, 100, 0, 256ULL * 1024ULL,
        6ULL * 1024ULL * 1024ULL * 1024ULL, group_state,
        aggregate_state, 0, public_sum_slot);
    const auto row_stage = next_stage++;
    nodes.emplace_back(
        row_stage, NativeStageKind::ROW_TOP_N,
        vector<NativeStageId> {lookup_stage},
        vector<NativeStateId> {group_state, aggregate_state},
        supplier_slots, public_slots, 0);

    NativeStageGraphBudget budget(
        16, 64, 8, 256ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 10ULL * 1024ULL * 1024ULL, 100,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scans),
        std::move(evaluations), vector<NativeHashBuildStageSpec> {},
        vector<NativeHashProbeStageSpec> {}, std::move(groups),
        std::move(updates), std::move(lookups),
        vector<NativeGlobalAggregateStageSpec> {},
        vector<NativeFinalOrderStageSpec> {},
        vector<NativeFinalProjectStageSpec> {}, row_stage,
        std::move(budget), vector<NativeScalarBroadcastStageSpec> {},
        std::move(row_topns));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "materialized revenue/MAX stage graph validation failed";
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

NativePlanCandidate LowerStageMaterializedRevenueMax(
    const LogicalOperator &root) {
    StageMaterializedRevenueMaxRoles roles;
    string error;
    if (!TryParseStageMaterializedRevenueMax(root, roles, error)) {
        return UnsupportedExpression(
            root,
            error.empty() ? "materialized revenue/MAX CTE shape is unsupported"
                          : error,
            "ORDER_BY/PROJECTION/MATERIALIZED_CTE/GROUP_SUM/MAX_JOIN");
    }
    auto plan = BuildStageMaterializedRevenueMaxPlan(roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/PROJECTION/MATERIALIZED_CTE/GROUP_SUM/MAX_JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete materialized grouped revenue/MAX tie join lowered to a validated native stage graph",
        "ORDER_BY/PROJECTION/MATERIALIZED_CTE/GROUP_SUM/MAX_JOIN/stage_graph");
    return result;
}

bool LooksLikeStageCompositeCorrelatedSum(const LogicalOperator &root) {
    const LogicalOperator *candidate = &root;
    if (candidate->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        candidate->children.size() == 1) {
        candidate = candidate->children[0].get();
    }
    if (candidate->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        candidate->children.size() != 1 || root.types.size() != 2 ||
        root.types[0].id() != LogicalTypeId::VARCHAR ||
        root.types[1].id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    bool saw_right_delim = false;
    bool saw_two_group_sum = false;
    std::function<void(const LogicalOperator &)> visit =
        [&](const LogicalOperator &node) {
            if (node.type == LogicalOperatorType::LOGICAL_DELIM_JOIN &&
                node.Cast<LogicalComparisonJoin>().join_type ==
                    JoinType::RIGHT) {
                saw_right_delim = true;
            }
            if (node.type ==
                    LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
                auto &aggregate = node.Cast<LogicalAggregate>();
                saw_two_group_sum =
                    saw_two_group_sum ||
                    (aggregate.groups.size() == 2 &&
                     aggregate.expressions.size() == 1);
            }
            for (const auto &child : node.children) {
                visit(*child);
            }
        };
    visit(*candidate);
    return saw_right_delim && saw_two_group_sum;
}

namespace {

struct StageCompositeCorrelatedSumRoles {
    const LogicalGet *part = nullptr;
    const LogicalGet *partsupp = nullptr;
    const LogicalGet *lineitem = nullptr;
    const LogicalGet *supplier = nullptr;
    const LogicalGet *nation = nullptr;
    idx_t part_key = 0;
    idx_t partsupp_part_key = 0;
    idx_t partsupp_supplier_key = 0;
    idx_t partsupp_probe = 0;
    idx_t lineitem_part_key = 0;
    idx_t lineitem_supplier_key = 0;
    idx_t lineitem_sum = 0;
    idx_t supplier_key = 0;
    idx_t supplier_nation_key = 0;
    idx_t supplier_name = 0;
    idx_t supplier_address = 0;
    idx_t nation_key = 0;
    StageMultiJoinLeafFilter part_filter;
    StageMultiJoinLeafFilter lineitem_filter;
    StageMultiJoinLeafFilter nation_filter;
    uint64_t probe_multiplier = 0;
    uint64_t sum_multiplier = 0;
    LogicalType sum_type;
    vector<LogicalType> output_types;
};

const LogicalOperator *PeelStageCompositeUnary(
    const LogicalOperator *node) {
    while (node &&
           (node->type == LogicalOperatorType::LOGICAL_PROJECTION ||
            node->type == LogicalOperatorType::LOGICAL_FILTER) &&
           node->children.size() == 1) {
        node = node->children[0].get();
    }
    return node;
}

void CollectStageCompositeGets(const LogicalOperator &node,
                               vector<const LogicalGet *> &gets) {
    if (node.type == LogicalOperatorType::LOGICAL_GET) {
        gets.push_back(&node.Cast<LogicalGet>());
    }
    for (const auto &child : node.children) {
        CollectStageCompositeGets(*child, gets);
    }
}

const LogicalAggregate *FindStageCompositeTwoKeySum(
    const LogicalOperator &node) {
    const LogicalAggregate *result = nullptr;
    std::function<void(const LogicalOperator &)> visit =
        [&](const LogicalOperator &candidate) {
            if (candidate.type ==
                LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
                auto &aggregate = candidate.Cast<LogicalAggregate>();
                if (aggregate.groups.size() == 2 &&
                    aggregate.expressions.size() == 1) {
                    if (result) {
                        result = reinterpret_cast<const LogicalAggregate *>(1);
                        return;
                    }
                    result = &aggregate;
                }
            }
            for (const auto &child : candidate.children) {
                if (result != reinterpret_cast<const LogicalAggregate *>(1)) {
                    visit(*child);
                }
            }
        };
    visit(node);
    return result == reinterpret_cast<const LogicalAggregate *>(1)
               ? nullptr
               : result;
}

bool TryStageCompositeDirectGetColumn(
    const Expression &expression, const LogicalGet &get, idx_t &scan_index) {
    const auto *stripped = StripStageMaterializedRevenueCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    string ignored;
    return TryResolveGroupedScanBinding(
        get, stripped->Cast<BoundColumnRefExpression>(), get, scan_index,
        ignored);
}

bool TryStageCompositeSourceGetColumn(
    const Expression &expression, const LogicalOperator &source,
    const LogicalGet &get, idx_t &scan_index) {
    const auto *stripped = StripStageMaterializedRevenueCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    string ignored;
    return TryResolveGroupedScanBinding(
        source, stripped->Cast<BoundColumnRefExpression>(), get,
        scan_index, ignored) ||
           TryResolveGroupedScanBinding(
               get, stripped->Cast<BoundColumnRefExpression>(), get,
               scan_index, ignored);
}

bool StageCompositeContainsGet(const LogicalOperator &source,
                               const LogicalGet &get) {
    if (&source == &get) {
        return true;
    }
    for (const auto &child : source.children) {
        if (StageCompositeContainsGet(*child, get)) {
            return true;
        }
    }
    return false;
}

StageMultiJoinRevenueShape StageCompositeSingleScanShape(
    const LogicalGet &get) {
    StageMultiJoinRevenueShape shape;
    shape.aggregate_input = &get;
    shape.join_source = &get;
    StageMultiJoinRevenueShape::Leaf leaf;
    leaf.source = &get;
    leaf.get = &get;
    shape.leaves.push_back(leaf);
    shape.root = make_uniq<StageMultiJoinRevenueShape::Node>();
    shape.root->leaf = true;
    shape.root->leaf_index = 0;
    shape.root->leaf_indices.push_back(0);
    return shape;
}

bool ParseStageCompositeScanFilter(
    const LogicalGet &get, StageMultiJoinLeafFilter &filter,
    string &error) {
    auto shape = StageCompositeSingleScanShape(get);
    StageMultiJoinRevenueRoles filter_roles;
    if (!ParseStageMultiJoinLeafFilters(shape, filter_roles, error) ||
        filter_roles.leaf_filters.size() != 1) {
        return false;
    }
    filter = std::move(filter_roles.leaf_filters[0]);
    return true;
}

bool CollectStageCompositePrefixBounds(
    const TableFilter &filter, string &lower, string &upper,
    bool &saw_lower, bool &saw_upper) {
    if (filter.filter_type == TableFilterType::OPTIONAL_FILTER) {
        return true;
    }
    if (filter.filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &and_filter = filter.Cast<ConjunctionAndFilter>();
        for (const auto &child : and_filter.child_filters) {
            if (!CollectStageCompositePrefixBounds(
                    *child, lower, upper, saw_lower, saw_upper)) {
                return false;
            }
        }
        return true;
    }
    if (filter.filter_type != TableFilterType::CONSTANT_COMPARISON) {
        return false;
    }
    auto &constant = filter.Cast<ConstantFilter>();
    if (constant.constant.IsNull() ||
        constant.constant.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    int32_t compare = 0;
    if (!TryMapFilterComparison(constant.comparison_type, compare)) {
        return false;
    }
    const auto value = constant.constant.GetValue<string>();
    if (compare == TQEX_FILTER_COMPARE_GE && !saw_lower) {
        lower = value;
        saw_lower = true;
        return true;
    }
    if (compare == TQEX_FILTER_COMPARE_LT && !saw_upper) {
        upper = value;
        saw_upper = true;
        return true;
    }
    return false;
}

bool ParseStageCompositePrefixFilter(
    const LogicalGet &get, StageMultiJoinLeafFilter &filter,
    string &error) {
    bool saw_filter = false;
    for (const auto &entry : get.table_filters.filters) {
        const auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() ||
            NativeScanColumnType(get, scan_index.GetIndex()).id() !=
                LogicalTypeId::VARCHAR ||
            saw_filter) {
            error = "composite correlated SUM prefix scan requires one VARCHAR filter";
            return false;
        }
        string lower;
        string upper;
        bool saw_lower = false;
        bool saw_upper = false;
        if (!CollectStageCompositePrefixBounds(
                *entry.second, lower, upper, saw_lower, saw_upper) ||
            !saw_lower || !saw_upper || lower.empty() ||
            upper.size() != lower.size()) {
            error = "composite correlated SUM prefix range is malformed";
            return false;
        }
        auto expected_upper = lower;
        const auto last = static_cast<uint8_t>(expected_upper.back());
        if (last == std::numeric_limits<uint8_t>::max()) {
            error = "composite correlated SUM prefix upper bound is unsupported";
            return false;
        }
        expected_upper.back() = static_cast<char>(last + 1);
        if (upper != expected_upper) {
            error = "composite correlated SUM VARCHAR range is not an exact prefix interval";
            return false;
        }
        NativeStringFilterSpec prefix;
        prefix.input_index = scan_index.GetIndex();
        prefix.kind = TQEX_STRING_PREDICATE_LIKE;
        prefix.like_kind = TQEX_STRING_LIKE_PREFIX;
        prefix.negate = 0;
        prefix.literal.assign(lower.begin(), lower.end());
        filter.string_filters.push_back(std::move(prefix));
        saw_filter = true;
    }
    if (!saw_filter) {
        error = "composite correlated SUM prefix scan has no filter";
    }
    return saw_filter;
}

bool TryParseStageCompositeCorrelatedSum(
    const LogicalOperator &root, StageCompositeCorrelatedSumRoles &roles,
    string &error) {
    if (!LooksLikeStageCompositeCorrelatedSum(root)) {
        return false;
    }
    const LogicalOperator *order_node = &root;
    if (order_node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        order_node = order_node->children[0].get();
    }
    auto &order = order_node->Cast<LogicalOrder>();
    if (order.orders.size() != 1 ||
        order.orders[0].type != OrderType::ASCENDING ||
        order.orders[0].null_order == OrderByNullType::NULLS_FIRST) {
        error = "composite correlated SUM requires one ascending output key";
        return false;
    }
    const LogicalOperator *current = order_node->children[0].get();
    const LogicalProjection *public_projection = nullptr;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        public_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }
    if (!public_projection || public_projection->expressions.size() != 2 ||
        current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "composite correlated SUM requires projected RIGHT_SEMI output";
        return false;
    }
    auto &outer = current->Cast<LogicalComparisonJoin>();
    if (outer.join_type != JoinType::RIGHT_SEMI || outer.predicate ||
        outer.conditions.size() != 1 ||
        outer.conditions[0].comparison != ExpressionType::COMPARE_EQUAL) {
        error = "composite correlated SUM outer edge must be one RIGHT_SEMI equality";
        return false;
    }
    idx_t supplier_side = DConstants::INVALID_INDEX;
    for (idx_t side = 0; side < 2; ++side) {
        const auto *candidate =
            PeelStageCompositeUnary(current->children[side].get());
        if (candidate && candidate->type ==
                             LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
            candidate->Cast<LogicalComparisonJoin>().join_type ==
                JoinType::INNER) {
            vector<const LogicalGet *> gets;
            CollectStageCompositeGets(*candidate, gets);
            if (gets.size() == 2) {
                supplier_side = side;
            }
        }
    }
    if (supplier_side == DConstants::INVALID_INDEX) {
        error = "composite correlated SUM supplier/nation join is missing";
        return false;
    }
    const auto *supplier_join_node = PeelStageCompositeUnary(
        current->children[supplier_side].get());
    auto &supplier_join =
        supplier_join_node->Cast<LogicalComparisonJoin>();
    if (supplier_join.conditions.size() != 1 || supplier_join.predicate ||
        supplier_join.conditions[0].comparison !=
            ExpressionType::COMPARE_EQUAL) {
        error = "composite correlated SUM dimension edge must be one equality";
        return false;
    }
    vector<const LogicalGet *> dimension_gets;
    CollectStageCompositeGets(*supplier_join_node, dimension_gets);
    for (const auto *get : dimension_gets) {
        idx_t varchar_count = 0;
        for (idx_t index = 0; index < NativeScanColumnCount(*get); ++index) {
            varchar_count += NativeScanColumnType(*get, index).id() ==
                                     LogicalTypeId::VARCHAR
                                 ? 1
                                 : 0;
        }
        if (varchar_count >= 2 && NativeScanColumnCount(*get) >= 4) {
            roles.supplier = get;
        } else if (varchar_count == 1) {
            roles.nation = get;
        }
    }
    if (!roles.supplier || !roles.nation ||
        !ValidateStageGroupedScan(*roles.supplier, error) ||
        !ValidateStageGroupedScan(*roles.nation, error) ||
        !ParseStageCompositeScanFilter(*roles.nation, roles.nation_filter,
                                       error) ||
        roles.nation_filter.string_filters.size() != 1) {
        if (error.empty()) {
            error = "composite correlated SUM dimension scans are unsupported";
        }
        return false;
    }
    for (const auto *candidate : {supplier_join.conditions[0].left.get(),
                                  supplier_join.conditions[0].right.get()}) {
        idx_t index = 0;
        if (TryStageCompositeDirectGetColumn(*candidate, *roles.supplier,
                                             index)) {
            roles.supplier_nation_key = index;
        }
        if (TryStageCompositeDirectGetColumn(*candidate, *roles.nation,
                                             index)) {
            roles.nation_key = index;
        }
    }
    for (idx_t output = 0; output < 2; ++output) {
        idx_t index = 0;
        if (!TryStageCompositeDirectGetColumn(
                *public_projection->expressions[output], *roles.supplier,
                index) ||
            NativeScanColumnType(*roles.supplier, index).id() !=
                LogicalTypeId::VARCHAR) {
            error = "composite correlated SUM outputs must be direct supplier VARCHAR columns";
            return false;
        }
        if (output == 0) {
            roles.supplier_name = index;
        } else {
            roles.supplier_address = index;
        }
    }
    idx_t supplier_key_matches = 0;
    for (const auto *candidate : {outer.conditions[0].left.get(),
                                  outer.conditions[0].right.get()}) {
        idx_t index = 0;
        if (TryStageCompositeDirectGetColumn(*candidate, *roles.supplier,
                                             index)) {
            roles.supplier_key = index;
            supplier_key_matches++;
        }
    }
    if (supplier_key_matches != 1 ||
        roles.supplier_name == roles.supplier_address ||
        roles.supplier_key == roles.supplier_nation_key) {
        error = "composite correlated SUM supplier roles are ambiguous";
        return false;
    }

    const LogicalOperator *eligible =
        current->children[1 - supplier_side].get();
    const LogicalProjection *eligible_projection = nullptr;
    while (eligible->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           eligible->children.size() == 1) {
        eligible_projection = &eligible->Cast<LogicalProjection>();
        eligible = eligible->children[0].get();
    }
    if (!eligible_projection ||
        eligible_projection->expressions.size() != 1 ||
        eligible->type != LogicalOperatorType::LOGICAL_FILTER ||
        eligible->children.size() != 1 || eligible->expressions.size() != 1) {
        error = "composite correlated SUM eligible branch is malformed";
        return false;
    }
    auto &eligible_filter = eligible->Cast<LogicalFilter>();
    const auto *delim_node =
        PeelStageCompositeUnary(eligible->children[0].get());
    if (!delim_node ||
        delim_node->type != LogicalOperatorType::LOGICAL_DELIM_JOIN ||
        delim_node->children.size() < 2 ||
        delim_node->Cast<LogicalComparisonJoin>().join_type !=
            JoinType::RIGHT) {
        error = "composite correlated SUM requires RIGHT_DELIM correlation";
        return false;
    }
    const auto *left_aggregate =
        FindStageCompositeTwoKeySum(*delim_node->children[0]);
    const auto *right_aggregate =
        FindStageCompositeTwoKeySum(*delim_node->children[1]);
    if ((left_aggregate != nullptr) == (right_aggregate != nullptr)) {
        error = "composite correlated SUM must contain one two-key aggregate branch";
        return false;
    }
    const idx_t aggregate_side = left_aggregate ? 0 : 1;
    const auto *aggregate = left_aggregate ? left_aggregate : right_aggregate;
    const auto *part_branch = delim_node->children[1 - aggregate_side].get();
    const auto *part_join_node = PeelStageCompositeUnary(part_branch);
    if (!part_join_node || part_join_node->type !=
                                     LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        part_join_node->Cast<LogicalComparisonJoin>().join_type !=
            JoinType::SEMI ||
        part_join_node->Cast<LogicalComparisonJoin>().conditions.size() != 1) {
        error = "composite correlated SUM part filter branch must be SEMI";
        return false;
    }
    auto &part_join = part_join_node->Cast<LogicalComparisonJoin>();
    vector<const LogicalGet *> part_gets;
    CollectStageCompositeGets(*part_join_node, part_gets);
    for (const auto *get : part_gets) {
        bool has_varchar = false;
        for (idx_t index = 0; index < NativeScanColumnCount(*get); ++index) {
            has_varchar = has_varchar ||
                          NativeScanColumnType(*get, index).id() ==
                              LogicalTypeId::VARCHAR;
        }
        if (has_varchar) {
            roles.part = get;
        } else if (NativeScanColumnCount(*get) >= 3) {
            roles.partsupp = get;
        }
    }
    if (!roles.part || !roles.partsupp ||
        !ValidateStageGroupedScan(*roles.part, error) ||
        !ValidateStageGroupedScan(*roles.partsupp, error) ||
        !(ParseStageCompositeScanFilter(*roles.part, roles.part_filter,
                                        error) ||
          (roles.part_filter = StageMultiJoinLeafFilter {},
           ParseStageCompositePrefixFilter(*roles.part,
                                           roles.part_filter, error))) ||
        roles.part_filter.string_filters.size() != 1) {
        if (error.empty()) {
            error = "composite correlated SUM part/partsupp scans are unsupported";
        }
        return false;
    }
    for (idx_t side = 0; side < 2; ++side) {
        const auto &source = *part_join.children[side];
        const auto &candidate = side == 0
                                    ? *part_join.conditions[0].left
                                    : *part_join.conditions[0].right;
        idx_t index = 0;
        if (StageCompositeContainsGet(source, *roles.part) &&
            TryStageCompositeSourceGetColumn(candidate, source,
                                              *roles.part, index)) {
            roles.part_key = index;
        }
        if (StageCompositeContainsGet(source, *roles.partsupp) &&
            TryStageCompositeSourceGetColumn(candidate, source,
                                              *roles.partsupp, index)) {
            roles.partsupp_part_key = index;
        }
    }
    if (!TryStageCompositeDirectGetColumn(
            *eligible_projection->expressions[0], *roles.partsupp,
            roles.partsupp_supplier_key)) {
        error = "composite correlated SUM eligible output must be the partsupp supplier key";
        return false;
    }
    const auto *comparison_expression =
        StripStageMaterializedRevenueCasts(
            eligible_filter.expressions[0].get());
    if (!comparison_expression ||
        comparison_expression->GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON ||
        comparison_expression->GetExpressionType() !=
            ExpressionType::COMPARE_GREATERTHAN) {
        error = "composite correlated SUM probe predicate must be greater-than";
        return false;
    }
    auto &comparison =
        comparison_expression->Cast<BoundComparisonExpression>();
    if (!TryStageCompositeDirectGetColumn(
            *comparison.left, *roles.partsupp, roles.partsupp_probe)) {
        error = "composite correlated SUM probe must be a direct partsupp column";
        return false;
    }

    vector<const LogicalGet *> aggregate_gets;
    CollectStageCompositeGets(*delim_node->children[aggregate_side],
                              aggregate_gets);
    if (aggregate_gets.size() != 1) {
        error = "composite correlated SUM aggregate branch must contain one base scan";
        return false;
    }
    roles.lineitem = aggregate_gets[0];
    if (!ValidateStageGroupedScan(*roles.lineitem, error) ||
        !ParseStageCompositeScanFilter(*roles.lineitem,
                                       roles.lineitem_filter, error)) {
        return false;
    }
    StageMultiJoinRevenueShape aggregate_shape;
    aggregate_shape.aggregate = aggregate;
    aggregate_shape.aggregate_input = aggregate->children[0].get();
    aggregate_shape.join_source = PeelStageCompositeUnary(
        aggregate_shape.aggregate_input);
    StageMultiJoinRevenueShape::Leaf aggregate_leaf;
    aggregate_leaf.source = roles.lineitem;
    aggregate_leaf.get = roles.lineitem;
    aggregate_shape.leaves.push_back(aggregate_leaf);
    StageMultiJoinColumn first_group;
    StageMultiJoinColumn second_group;
    StageMultiJoinColumn sum_input;
    if (!TryResolveStageMultiJoinAggregateColumn(
            *aggregate->groups[0], aggregate_shape, first_group, error) ||
        !TryResolveStageMultiJoinAggregateColumn(
            *aggregate->groups[1], aggregate_shape, second_group, error)) {
        return false;
    }
    auto &sum_expression = aggregate->expressions[0]
                               ->Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum_expression.function.name, "sum") &&
         !StringUtil::CIEquals(sum_expression.function.name,
                               "sum_no_overflow")) ||
        sum_expression.IsDistinct() || sum_expression.filter ||
        sum_expression.order_bys || sum_expression.children.size() != 1 ||
        !TryResolveStageMultiJoinAggregateColumn(
            *sum_expression.children[0], aggregate_shape, sum_input,
            error)) {
        error = "composite correlated SUM aggregate must be one plain direct-column SUM";
        return false;
    }
    roles.lineitem_part_key = first_group.scan_index;
    roles.lineitem_supplier_key = second_group.scan_index;
    roles.lineitem_sum = sum_input.scan_index;
    roles.sum_type = sum_expression.return_type;
    uint32_t fraction_matches = 0;
    FindStageScalarHavingFraction(
        *delim_node->children[aggregate_side], roles.sum_multiplier,
        roles.probe_multiplier, fraction_matches);
    if (fraction_matches != 1 || roles.sum_multiplier == 0 ||
        roles.probe_multiplier == 0 ||
        roles.part_key == roles.partsupp_supplier_key ||
        roles.partsupp_part_key == roles.partsupp_supplier_key ||
        roles.partsupp_probe == roles.partsupp_part_key ||
        roles.partsupp_probe == roles.partsupp_supplier_key) {
        error = "composite correlated SUM key/probe/fraction roles are inconsistent";
        return false;
    }
    const auto &probe_type = NativeScanColumnType(
        *roles.partsupp, roles.partsupp_probe);
    const auto &sum_input_type = NativeScanColumnType(
        *roles.lineitem, roles.lineitem_sum);
    const auto probe_scale = probe_type.id() == LogicalTypeId::DECIMAL
                                 ? DecimalType::GetScale(probe_type)
                                 : uint8_t(0);
    const auto sum_scale = sum_input_type.id() == LogicalTypeId::DECIMAL
                               ? DecimalType::GetScale(sum_input_type)
                               : uint8_t(0);
    for (uint8_t digit = 0; digit < sum_scale; ++digit) {
        if (roles.probe_multiplier >
            std::numeric_limits<uint64_t>::max() / 10) {
            error = "composite correlated SUM probe scale multiplier overflows";
            return false;
        }
        roles.probe_multiplier *= 10;
    }
    for (uint8_t digit = 0; digit < probe_scale; ++digit) {
        if (roles.sum_multiplier >
            std::numeric_limits<uint64_t>::max() / 10) {
            error = "composite correlated SUM state scale multiplier overflows";
            return false;
        }
        roles.sum_multiplier *= 10;
    }
    const auto &part_key_type =
        NativeScanColumnType(*roles.part, roles.part_key);
    const auto &partsupp_part_type =
        NativeScanColumnType(*roles.partsupp, roles.partsupp_part_key);
    const auto &partsupp_supplier_type =
        NativeScanColumnType(*roles.partsupp,
                             roles.partsupp_supplier_key);
    const auto &line_part_type =
        NativeScanColumnType(*roles.lineitem, roles.lineitem_part_key);
    const auto &line_supplier_type = NativeScanColumnType(
        *roles.lineitem, roles.lineitem_supplier_key);
    if (part_key_type != partsupp_part_type ||
        part_key_type != line_part_type ||
        partsupp_supplier_type != line_supplier_type ||
        NativeScanColumnType(*roles.supplier, roles.supplier_key) !=
            partsupp_supplier_type ||
        (part_key_type.id() != LogicalTypeId::INTEGER &&
         part_key_type.id() != LogicalTypeId::BIGINT) ||
        (partsupp_supplier_type.id() != LogicalTypeId::INTEGER &&
         partsupp_supplier_type.id() != LogicalTypeId::BIGINT)) {
        error = "composite correlated SUM key carriers do not match";
        return false;
    }
    roles.output_types = root.types;
    return true;
}

struct StageCompositePipeline {
    NativeStageId node = NATIVE_STAGE_INVALID_ID;
    vector<idx_t> sources;
    vector<NativeSlotId> slots;

    NativeSlotId Require(idx_t source) const {
        auto found = std::find(sources.begin(), sources.end(), source);
        if (found == sources.end()) {
            throw InternalException(
                "composite correlated SUM pipeline source is missing");
        }
        return slots[NumericCast<idx_t>(found - sources.begin())];
    }
};

unique_ptr<NativePlan> BuildStageCompositeCorrelatedSumPlan(
    const StageCompositeCorrelatedSumRoles &roles, string &error) {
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
    auto add_slot = [&](const NativeStageSlotType &type) {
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
    const auto slot_type = [&](NativeSlotId id) -> const NativeStageSlotType & {
        for (const auto &slot : slots) {
            if (slot.id == id) {
                return slot.type;
            }
        }
        throw InternalException(
            "composite correlated SUM slot type is missing");
    };

    auto add_scan = [&](const LogicalGet &get, vector<idx_t> sources,
                        const StageMultiJoinLeafFilter *filter) {
        if (filter) {
            for (auto source : filter->filter_scan_indices) {
                if (std::find(sources.begin(), sources.end(), source) ==
                    sources.end()) {
                    sources.push_back(source);
                }
            }
            for (const auto &string_filter : filter->string_filters) {
                if (std::find(sources.begin(), sources.end(),
                              string_filter.input_index) == sources.end()) {
                    sources.push_back(string_filter.input_index);
                }
            }
        }
        StageCompositePipeline pipeline;
        pipeline.sources = sources;
        for (auto source : sources) {
            pipeline.slots.push_back(add_slot(StageMultiJoinSlotType(
                NativeScanColumnType(get, source), true)));
        }
        const auto scan_index = scans.size();
        scans.emplace_back(NumericCast<uint32_t>(scan_index), pipeline.slots,
                           256ULL * 1024ULL,
                           64ULL * 1024ULL * 1024ULL);
        const auto scan_stage = next_stage++;
        nodes.emplace_back(
            scan_stage, NativeStageKind::SCAN,
            vector<NativeStageId> {}, vector<NativeStateId> {},
            vector<NativeSlotId> {}, pipeline.slots,
            NumericCast<uint32_t>(scan_index));
        NativeStageScanRuntimeSpec scan_runtime;
        scan_runtime.stage_id = scan_stage;
        scan_runtime.scan = CopyStageGroupedScan(get);
        scan_runtime.output_slots = pipeline.slots;
        scan_runtime.output_sources = pipeline.sources;
        plan->stage_scan_runtime_specs.push_back(std::move(scan_runtime));
        pipeline.node = scan_stage;
        if (!filter || (filter->filter_clauses.empty() &&
                        filter->string_filters.empty())) {
            return pipeline;
        }
        NativeStageEvaluateRuntimeSpec runtime;
        runtime.stage_id = next_stage;
        runtime.filter_clauses = filter->filter_clauses;
        runtime.filter_input_scalar_types = filter->filter_scalar_types;
        runtime.filter_root_index = filter->filter_root_index;
        for (auto source : filter->filter_scan_indices) {
            runtime.filter_input_slots.push_back(pipeline.Require(source));
        }
        vector<NativeSlotId> outputs;
        for (const auto &predicate : filter->string_filters) {
            NativeStageStringBoolRuntimeSpec string_bool;
            string_bool.input_slot = pipeline.Require(predicate.input_index);
            string_bool.output_slot = add_slot(NativeStageSlotType(
                NativeStageLogicalType::BOOLEAN,
                NativeStagePhysicalType::BOOL, true));
            string_bool.predicate = predicate;
            string_bool.predicate.input_index = string_bool.input_slot;
            runtime.string_bools.push_back(string_bool);
            outputs.push_back(string_bool.output_slot);
            runtime.predicate_slot = string_bool.output_slot;
            runtime.intersect_selection = true;
        }
        auto inputs = runtime.filter_input_slots;
        for (const auto &string_bool : runtime.string_bools) {
            inputs.push_back(string_bool.input_slot);
        }
        inputs = unique_slots(std::move(inputs));
        const auto evaluate_index = evaluations.size();
        evaluations.emplace_back(
            inputs, outputs,
            runtime.intersect_selection ? runtime.predicate_slot
                                        : NATIVE_STAGE_INVALID_ID,
            runtime.intersect_selection,
            NumericCast<uint32_t>(runtime.filter_clauses.size() +
                                  runtime.string_bools.size()));
        const auto evaluate_stage = next_stage++;
        nodes.emplace_back(
            evaluate_stage, NativeStageKind::EVALUATE,
            vector<NativeStageId> {scan_stage}, vector<NativeStateId> {},
            inputs, outputs, NumericCast<uint32_t>(evaluate_index));
        plan->stage_evaluate_runtime_specs.push_back(std::move(runtime));
        pipeline.node = evaluate_stage;
        return pipeline;
    };

    auto add_hash_build = [&](const StageCompositePipeline &input,
                              vector<NativeSlotId> keys,
                              vector<NativeSlotId> payload,
                              NativeStageJoinKind kind) {
        const auto state = next_state++;
        const auto spec_index = builds.size();
        builds.emplace_back(state, kind, true, keys, payload, 1024,
                            10ULL * 1024ULL * 1024ULL);
        auto inputs = keys;
        inputs.insert(inputs.end(), payload.begin(), payload.end());
        inputs = unique_slots(std::move(inputs));
        const auto stage = next_stage++;
        nodes.emplace_back(
            stage, NativeStageKind::HASH_BUILD,
            vector<NativeStageId> {input.node}, vector<NativeStateId> {},
            inputs, vector<NativeSlotId> {},
            NumericCast<uint32_t>(spec_index));
        return state;
    };

    auto add_hash_probe = [&](const StageCompositePipeline &input,
                              NativeStateId state,
                              vector<NativeSlotId> keys,
                              vector<NativeSlotId> payload) {
        StageCompositePipeline result;
        result.sources.resize(payload.size());
        for (idx_t index = 0; index < payload.size(); ++index) {
            result.sources[index] = index;
            result.slots.push_back(add_slot(slot_type(payload[index])));
        }
        const auto spec_index = probes.size();
        probes.emplace_back(state, keys, payload,
                            vector<NativeSlotId> {}, result.slots);
        auto inputs = keys;
        inputs.insert(inputs.end(), payload.begin(), payload.end());
        inputs = unique_slots(std::move(inputs));
        const auto stage = next_stage++;
        nodes.emplace_back(
            stage, NativeStageKind::HASH_PROBE,
            vector<NativeStageId> {input.node},
            vector<NativeStateId> {state}, inputs, result.slots,
            NumericCast<uint32_t>(spec_index));
        result.node = stage;
        return result;
    };

    auto part = add_scan(*roles.part, {roles.part_key}, &roles.part_filter);
    const auto part_state = add_hash_build(
        part, {part.Require(roles.part_key)}, {}, NativeStageJoinKind::INNER);
    auto partsupp = add_scan(
        *roles.partsupp,
        {roles.partsupp_part_key, roles.partsupp_supplier_key,
         roles.partsupp_probe},
        nullptr);
    auto eligible_candidates = add_hash_probe(
        partsupp, part_state,
        {partsupp.Require(roles.partsupp_part_key)},
        {partsupp.Require(roles.partsupp_part_key),
         partsupp.Require(roles.partsupp_supplier_key),
         partsupp.Require(roles.partsupp_probe)});

    auto lineitem = add_scan(
        *roles.lineitem,
        {roles.lineitem_part_key, roles.lineitem_supplier_key,
         roles.lineitem_sum},
        &roles.lineitem_filter);
    const auto group_state = next_state++;
    const auto aggregate_state = next_state++;
    const auto line_group_id = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BIGINT, NativeStagePhysicalType::INT64,
        false));
    groups.emplace_back(
        group_state,
        vector<NativeSlotId> {
            lineitem.Require(roles.lineitem_part_key),
            lineitem.Require(roles.lineitem_supplier_key)},
        line_group_id, 10ULL * 1024ULL * 1024ULL);
    const auto group_stage = next_stage++;
    nodes.emplace_back(
        group_stage, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {lineitem.node}, vector<NativeStateId> {},
        vector<NativeSlotId> {
            lineitem.Require(roles.lineitem_part_key),
            lineitem.Require(roles.lineitem_supplier_key)},
        vector<NativeSlotId> {line_group_id}, 0);
    NativeStageSlotType sum_output_type(
        roles.sum_type.id() == LogicalTypeId::DECIMAL
            ? NativeStageLogicalType::DECIMAL
            : NativeStageLogicalType::HUGEINT,
        NativeStagePhysicalType::INT128_RESULT, true,
        roles.sum_type.id() == LogicalTypeId::DECIMAL
            ? DecimalType::GetWidth(roles.sum_type)
            : 0,
        roles.sum_type.id() == LogicalTypeId::DECIMAL
            ? DecimalType::GetScale(roles.sum_type)
            : 0);
    const auto sum_output = add_slot(sum_output_type);
    updates.emplace_back(
        aggregate_state, group_state, line_group_id,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::SUM,
            lineitem.Require(roles.lineitem_sum), sum_output)});
    const auto update_stage = next_stage++;
    nodes.emplace_back(
        update_stage, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {group_stage},
        vector<NativeStateId> {group_state},
        vector<NativeSlotId> {line_group_id,
                              lineitem.Require(roles.lineitem_sum)},
        vector<NativeSlotId> {sum_output}, 0);

    const auto lookup_group_id = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BIGINT, NativeStagePhysicalType::INT64,
        true));
    const auto eligible_predicate = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BOOLEAN, NativeStagePhysicalType::BOOL,
        true));
    lookups.emplace_back(
        group_state, aggregate_state, NATIVE_STAGE_INVALID_ID,
        lookup_group_id, vector<uint32_t> {}, vector<NativeSlotId> {},
        vector<NativeGroupLookupSumPredicateSpec> {}, true,
        vector<NativeGroupLookupSumMaxPredicateSpec> {},
        vector<NativeSlotId> {eligible_candidates.slots[0],
                              eligible_candidates.slots[1]},
        vector<NativeGroupLookupScaledSumPredicateSpec> {
            NativeGroupLookupScaledSumPredicateSpec(
                0, eligible_candidates.slots[2], roles.probe_multiplier,
                roles.sum_multiplier, eligible_predicate)});
    const auto lookup_stage = next_stage++;
    nodes.emplace_back(
        lookup_stage, NativeStageKind::GROUP_LOOKUP,
        vector<NativeStageId> {eligible_candidates.node},
        vector<NativeStateId> {group_state, aggregate_state},
        vector<NativeSlotId> {eligible_candidates.slots[0],
                              eligible_candidates.slots[1],
                              eligible_candidates.slots[2]},
        vector<NativeSlotId> {lookup_group_id, eligible_predicate}, 0);
    StageCompositePipeline eligible;
    eligible.node = lookup_stage;
    eligible.sources = {0};
    eligible.slots = {eligible_candidates.slots[1]};
    const auto eligible_state = add_hash_build(
        eligible, {eligible.slots[0]}, {}, NativeStageJoinKind::SEMI);

    auto nation = add_scan(*roles.nation, {roles.nation_key},
                           &roles.nation_filter);
    const auto nation_state = add_hash_build(
        nation, {nation.Require(roles.nation_key)}, {},
        NativeStageJoinKind::INNER);
    auto supplier = add_scan(
        *roles.supplier,
        {roles.supplier_key, roles.supplier_nation_key,
         roles.supplier_name, roles.supplier_address},
        nullptr);
    auto national_suppliers = add_hash_probe(
        supplier, nation_state,
        {supplier.Require(roles.supplier_nation_key)},
        {supplier.Require(roles.supplier_key),
         supplier.Require(roles.supplier_name),
         supplier.Require(roles.supplier_address)});
    auto selected_suppliers = add_hash_probe(
        national_suppliers, eligible_state,
        {national_suppliers.slots[0]},
        {national_suppliers.slots[1], national_suppliers.slots[2]});

    vector<NativeSlotId> public_slots;
    public_slots.push_back(add_slot(slot_type(selected_suppliers.slots[0])));
    public_slots.push_back(add_slot(slot_type(selected_suppliers.slots[1])));
    const auto row_state = next_state++;
    row_topns.emplace_back(
        row_state,
        vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            selected_suppliers.slots[0], false, false)},
        selected_suppliers.slots, 2048, 0, 256ULL * 1024ULL,
        6ULL * 1024ULL * 1024ULL * 1024ULL,
        NATIVE_STAGE_INVALID_ID, NATIVE_STAGE_INVALID_ID, UINT32_MAX,
        NATIVE_STAGE_INVALID_ID, true);
    const auto row_stage = next_stage++;
    nodes.emplace_back(
        row_stage, NativeStageKind::ROW_TOP_N,
        vector<NativeStageId> {selected_suppliers.node},
        vector<NativeStateId> {}, selected_suppliers.slots, public_slots, 0);

    NativeStageGraphBudget budget(
        32, 128, 16, 256ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL, 10ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 2048,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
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
        error = "composite correlated SUM stage graph validation failed";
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

NativePlanCandidate LowerStageCompositeCorrelatedSum(
    const LogicalOperator &root) {
    StageCompositeCorrelatedSumRoles roles;
    string error;
    if (!TryParseStageCompositeCorrelatedSum(root, roles, error)) {
        return UnsupportedExpression(
            root, error.empty()
                      ? "composite correlated SUM shape is unsupported"
                      : error,
            "ORDER_BY/RIGHT_SEMI/RIGHT_DELIM/COMPOSITE_GROUP_SUM");
    }
    auto plan = BuildStageCompositeCorrelatedSumPlan(roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/RIGHT_SEMI/RIGHT_DELIM/COMPOSITE_GROUP_SUM/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete composite correlated SUM and bounded supplier SEMI lowered to a validated native stage graph",
        "ORDER_BY/RIGHT_SEMI/RIGHT_DELIM/COMPOSITE_GROUP_SUM/stage_graph");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
