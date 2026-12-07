// SPDX-License-Identifier: Apache-2.0
// Stage-graph multi-table grouped Top-N lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

struct StageRevenueTopNShape {
    const LogicalTopN *top_n = nullptr;
    const LogicalProjection *public_projection = nullptr;
    const LogicalOperator *ordered_source = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    const LogicalComparisonJoin *outer_join = nullptr;
    const LogicalComparisonJoin *inner_join = nullptr;
    struct Leaf {
        const LogicalOperator *source = nullptr;
        const LogicalGet *get = nullptr;
    };
    vector<Leaf> leaves;
};

struct StageRevenueTopNRoles {
    idx_t customer_leaf = 0;
    idx_t orders_leaf = 0;
    idx_t lineitem_leaf = 0;
    idx_t customer_key = 0;
    idx_t customer_segment = 0;
    idx_t orders_customer_key = 0;
    idx_t orders_order_key = 0;
    idx_t orders_date = 0;
    idx_t orders_priority = 0;
    idx_t lineitem_order_key = 0;
    idx_t lineitem_price = 0;
    idx_t lineitem_discount = 0;
    idx_t lineitem_ship_date = 0;
    string segment_literal;
    date_t cutoff;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    bool revenue_nulls_first = false;
    bool date_nulls_first = false;
};

enum StageRevenueTopNSlot : NativeSlotId {
    REVENUE_CUSTOMER_KEY = 0,
    REVENUE_CUSTOMER_SEGMENT = 1,
    REVENUE_CUSTOMER_MATCH = 2,
    REVENUE_CUSTOMER_PREDICATE = 3,
    REVENUE_ORDERS_CUSTOMER_KEY = 4,
    REVENUE_ORDERS_ORDER_KEY = 5,
    REVENUE_ORDERS_DATE = 6,
    REVENUE_ORDERS_PRIORITY = 7,
    REVENUE_ORDERS_DATE_PREDICATE = 8,
    REVENUE_MATCHED_ORDER_KEY = 9,
    REVENUE_MATCHED_ORDER_DATE = 10,
    REVENUE_MATCHED_ORDER_PRIORITY = 11,
    REVENUE_LINEITEM_ORDER_KEY = 12,
    REVENUE_LINEITEM_PRICE = 13,
    REVENUE_LINEITEM_DISCOUNT = 14,
    REVENUE_LINEITEM_SHIP_DATE = 15,
    REVENUE_LINEITEM_DATE_PREDICATE = 16,
    REVENUE_JOINED_ORDER_KEY = 17,
    REVENUE_JOINED_PRICE = 18,
    REVENUE_JOINED_DISCOUNT = 19,
    REVENUE_JOINED_ORDER_DATE = 20,
    REVENUE_JOINED_ORDER_PRIORITY = 21,
    REVENUE_VALUE = 22,
    REVENUE_GROUP_ID = 23,
    REVENUE_SUM = 24,
    REVENUE_SELECTED_GROUP_ID = 25,
    REVENUE_PUBLIC_0 = 26,
    REVENUE_PUBLIC_1 = 27,
    REVENUE_PUBLIC_2 = 28,
    REVENUE_PUBLIC_3 = 29,
    REVENUE_MIN_ORDER_DATE = 30,
};

enum StageRevenueTopNStage : NativeStageId {
    REVENUE_CUSTOMER_SCAN = 0,
    REVENUE_CUSTOMER_EVALUATE = 1,
    REVENUE_CUSTOMER_HASH_BUILD = 2,
    REVENUE_ORDERS_SCAN = 3,
    REVENUE_ORDERS_EVALUATE = 4,
    REVENUE_ORDERS_HASH_PROBE = 5,
    REVENUE_ORDERS_HASH_BUILD = 6,
    REVENUE_LINEITEM_SCAN = 7,
    REVENUE_LINEITEM_EVALUATE = 8,
    REVENUE_LINEITEM_HASH_PROBE = 9,
    REVENUE_VALUE_EVALUATE = 10,
    REVENUE_GROUP_ENCODE = 11,
    REVENUE_GROUP_UPDATE = 12,
    REVENUE_FINAL_ORDER = 13,
    REVENUE_FINAL_PROJECT = 14,
};

constexpr NativeStateId REVENUE_CUSTOMER_JOIN_STATE = 0;

constexpr NativeStateId REVENUE_ORDERS_JOIN_STATE = 1;

constexpr NativeStateId REVENUE_GROUP_STATE = 2;

constexpr NativeStateId REVENUE_AGGREGATE_STATE = 3;

} // namespace

const LogicalOperator *PeelStageRevenueUnary(const LogicalOperator *source) {
    while (source &&
           (source->type == LogicalOperatorType::LOGICAL_PROJECTION ||
            source->type == LogicalOperatorType::LOGICAL_FILTER)) {
        if (source->children.size() != 1) {
            return nullptr;
        }
        source = source->children[0].get();
    }
    return source;
}

namespace {

bool TryParseStageRevenueTopNShape(const LogicalOperator &root,
                                   StageRevenueTopNShape &shape,
                                   string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_TOP_N ||
        root.children.size() != 1) {
        error = "revenue stage graph requires a unary TOP_N root";
        return false;
    }
    shape.top_n = &root.Cast<LogicalTopN>();
    shape.ordered_source = root.children[0].get();
    const LogicalOperator *current = shape.ordered_source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "revenue TOP_N projection wrapper must be unary";
            return false;
        }
        if (!shape.public_projection) {
            shape.public_projection = &current->Cast<LogicalProjection>();
        }
        current = current->children[0].get();
    }
    if (!shape.public_projection ||
        current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "revenue TOP_N requires a projected grouped aggregate";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "revenue aggregate input projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "revenue aggregate requires a two-level comparison join";
        return false;
    }
    shape.outer_join = &current->Cast<LogicalComparisonJoin>();

    const LogicalOperator *outer_children[2] = {
        current->children[0].get(), current->children[1].get()};
    const LogicalOperator *peeled[2] = {
        PeelStageRevenueUnary(outer_children[0]),
        PeelStageRevenueUnary(outer_children[1])};
    const idx_t nested =
        peeled[0] && peeled[0]->type ==
                          LogicalOperatorType::LOGICAL_COMPARISON_JOIN
            ? 0
            : peeled[1] && peeled[1]->type ==
                              LogicalOperatorType::LOGICAL_COMPARISON_JOIN
                  ? 1
                  : 2;
    if (nested == 2 ||
        (peeled[1 - nested] &&
         peeled[1 - nested]->type ==
             LogicalOperatorType::LOGICAL_COMPARISON_JOIN)) {
        error = "revenue join tree must contain exactly one nested join";
        return false;
    }
    auto add_leaf = [&](const LogicalOperator *source) {
        const auto *base = PeelStageRevenueUnary(source);
        if (!base || base->type != LogicalOperatorType::LOGICAL_GET) {
            return false;
        }
        StageRevenueTopNShape::Leaf leaf;
        leaf.source = source;
        leaf.get = &base->Cast<LogicalGet>();
        shape.leaves.push_back(leaf);
        return true;
    };
    if (!add_leaf(outer_children[1 - nested])) {
        error = "revenue outer join leaf must resolve to one base scan";
        return false;
    }
    shape.inner_join = &peeled[nested]->Cast<LogicalComparisonJoin>();
    if (shape.inner_join->children.size() != 2 ||
        !add_leaf(shape.inner_join->children[0].get()) ||
        !add_leaf(shape.inner_join->children[1].get()) ||
        shape.leaves.size() != 3) {
        error = "revenue inner join must resolve to two base scans";
        return false;
    }
    return true;
}

struct StageRevenueLeafFilters {
    optional_idx string_equal_column;
    string string_equal_literal;
    optional_idx date_less_column;
    date_t date_less;
    optional_idx date_greater_column;
    date_t date_greater;
};

bool TryParseStageRevenueLeafFilters(
    const StageRevenueTopNShape::Leaf &leaf,
    StageRevenueLeafFilters &filters, string &error) {
    for (auto &entry : leaf.get->table_filters.filters) {
        auto scan_index = FindScanColumn(*leaf.get, entry.first);
        if (!scan_index.IsValid()) {
            error = "revenue scan filter column is unavailable";
            return false;
        }
        const auto *filter = StageUnwrapOptionalTableFilter(*entry.second);
        if (!filter) {
            error = "revenue scan contains an empty optional filter";
            return false;
        }
        if (entry.second->filter_type == TableFilterType::OPTIONAL_FILTER) {
            continue;
        }
        if (filter->filter_type !=
            TableFilterType::CONSTANT_COMPARISON) {
            error = "revenue scan semantic filter must be one constant comparison";
            return false;
        }
        auto &comparison = filter->Cast<ConstantFilter>();
        const auto &column_type =
            NativeScanColumnType(*leaf.get, scan_index.GetIndex());
        if (column_type.id() == LogicalTypeId::VARCHAR &&
            comparison.comparison_type == ExpressionType::COMPARE_EQUAL &&
            !comparison.constant.IsNull() &&
            comparison.constant.type().id() == LogicalTypeId::VARCHAR &&
            !filters.string_equal_column.IsValid()) {
            filters.string_equal_column = scan_index;
            filters.string_equal_literal =
                comparison.constant.GetValue<string>();
            continue;
        }
        date_t date;
        if (column_type.id() == LogicalTypeId::DATE &&
            TryStageDateConstant(comparison.constant, date)) {
            if (comparison.comparison_type ==
                    ExpressionType::COMPARE_LESSTHAN &&
                !filters.date_less_column.IsValid()) {
                filters.date_less_column = scan_index;
                filters.date_less = date;
                continue;
            }
            if (comparison.comparison_type ==
                    ExpressionType::COMPARE_GREATERTHAN &&
                !filters.date_greater_column.IsValid()) {
                filters.date_greater_column = scan_index;
                filters.date_greater = date;
                continue;
            }
        }
        error = "revenue scan contains an extra or malformed semantic filter";
        return false;
    }
    return true;
}

bool TryResolveStageRevenueColumn(
    const BoundColumnRefExpression &reference,
    const StageRevenueTopNShape &shape, idx_t &leaf_index,
    idx_t &scan_index, string &error) {
    optional_idx resolved_leaf;
    idx_t resolved_scan = 0;
    for (idx_t index = 0; index < shape.leaves.size(); ++index) {
        idx_t candidate_scan = 0;
        string ignored;
        bool resolved = TryResolveGroupedScanBinding(
            *shape.leaves[index].source, reference,
            *shape.leaves[index].get, candidate_scan, ignored);
        if (!resolved) {
            resolved = TryResolveGroupedScanBinding(
                *shape.leaves[index].get, reference,
                *shape.leaves[index].get, candidate_scan, ignored);
        }
        if (!resolved) {
            continue;
        }
        if (resolved_leaf.IsValid()) {
            error = "revenue column resolves to more than one scan";
            return false;
        }
        resolved_leaf = index;
        resolved_scan = candidate_scan;
    }
    if (!resolved_leaf.IsValid()) {
        error = "revenue column does not resolve to a stage scan";
        return false;
    }
    leaf_index = resolved_leaf.GetIndex();
    scan_index = resolved_scan;
    return true;
}

const Expression *ResolveStageRevenueAggregateInput(
    const Expression &expression, const StageRevenueTopNShape &shape,
    string &error) {
    const Expression *current_expression =
        StripInternalGroupedKeyWrappers(&expression);
    const LogicalOperator *current_source = shape.aggregate_input;
    while (current_expression &&
           current_expression->GetExpressionClass() ==
               ExpressionClass::BOUND_COLUMN_REF &&
           current_source != shape.outer_join) {
        if (!current_source || current_source->type !=
                                   LogicalOperatorType::LOGICAL_PROJECTION ||
            current_source->children.size() != 1) {
            error = "revenue aggregate input has an unsupported wrapper";
            return nullptr;
        }
        auto &reference =
            current_expression->Cast<BoundColumnRefExpression>();
        auto &projection = current_source->Cast<LogicalProjection>();
        if (reference.depth != 0 ||
            reference.binding.table_index != projection.table_index ||
            reference.binding.column_index >= projection.expressions.size()) {
            error = "revenue aggregate input is outside its projection";
            return nullptr;
        }
        current_expression = StripInternalGroupedKeyWrappers(
            projection.expressions[reference.binding.column_index].get());
        current_source = current_source->children[0].get();
    }
    if (!current_expression) {
        error = "revenue aggregate input expression is empty";
    }
    return current_expression;
}

bool TryResolveStageRevenueAggregateColumn(
    const Expression &expression, const StageRevenueTopNShape &shape,
    idx_t &leaf_index, idx_t &scan_index, string &error) {
    const auto *resolved =
        ResolveStageRevenueAggregateInput(expression, shape, error);
    if (!resolved || resolved->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "revenue grouped input must resolve to one direct scan column";
        return false;
    }
    auto &reference = resolved->Cast<BoundColumnRefExpression>();
    return reference.depth == 0 &&
           TryResolveStageRevenueColumn(reference, shape, leaf_index,
                                        scan_index, error);
}

bool TryStageRevenueIntegerConstant(const Expression &expression,
                                    int64_t &value) {
    if (expression.GetExpressionClass() !=
        ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    auto &constant = expression.Cast<BoundConstantExpression>().value;
    if (constant.IsNull()) {
        return false;
    }
    switch (constant.type().id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
        value = constant.DefaultCastAs(LogicalType::BIGINT)
                    .GetValue<int64_t>();
        return true;
    default:
        return false;
    }
}

int32_t FlipStageRevenueComparison(int32_t opcode) {
    switch (opcode) {
    case TQEX_EXPRESSION_OPCODE_LESS_THAN:
        return TQEX_EXPRESSION_OPCODE_GREATER_THAN;
    case TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL:
        return TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL;
    case TQEX_EXPRESSION_OPCODE_GREATER_THAN:
        return TQEX_EXPRESSION_OPCODE_LESS_THAN;
    case TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL:
        return TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL;
    default:
        return opcode;
    }
}

bool TryMapStageRevenueComparison(ExpressionType comparison,
                                  int32_t &opcode) {
    switch (comparison) {
    case ExpressionType::COMPARE_LESSTHAN:
        opcode = TQEX_EXPRESSION_OPCODE_LESS_THAN;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        opcode = TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        opcode = TQEX_EXPRESSION_OPCODE_GREATER_THAN;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        opcode = TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL;
        return true;
    default:
        return false;
    }
}

bool TryValidateStageRevenueCustomerBounds(
    const StageRevenueTopNShape &shape,
    const StageRevenueTopNRoles &roles,
    string &error) {
    const auto &leaf = shape.leaves[roles.customer_leaf];
    const LogicalOperator *current = leaf.source;
    while (current != leaf.get) {
        if (!current || current->children.size() != 1) {
            error = "revenue customer wrapper must be unary";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            current = current->children[0].get();
            continue;
        }
        if (current->type != LogicalOperatorType::LOGICAL_FILTER) {
            error = "revenue customer path contains an unsupported wrapper";
            return false;
        }
        auto &filter = current->Cast<LogicalFilter>();
        for (auto &expression : filter.expressions) {
            if (expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COMPARISON) {
                error = "revenue customer derived bound is not a comparison";
                return false;
            }
            auto &comparison = expression->Cast<BoundComparisonExpression>();
            const BoundColumnRefExpression *column = nullptr;
            const Expression *constant = nullptr;
            bool column_on_left = true;
            if (comparison.left->GetExpressionClass() ==
                    ExpressionClass::BOUND_COLUMN_REF &&
                comparison.right->GetExpressionClass() ==
                    ExpressionClass::BOUND_CONSTANT) {
                column = &comparison.left->Cast<BoundColumnRefExpression>();
                constant = comparison.right.get();
            } else if (comparison.right->GetExpressionClass() ==
                           ExpressionClass::BOUND_COLUMN_REF &&
                       comparison.left->GetExpressionClass() ==
                           ExpressionClass::BOUND_CONSTANT) {
                column = &comparison.right->Cast<BoundColumnRefExpression>();
                constant = comparison.left.get();
                column_on_left = false;
            } else {
                error = "revenue customer derived bound must compare its key to a constant";
                return false;
            }
            idx_t leaf_index = 0;
            idx_t scan_index = 0;
            int64_t value = 0;
            int32_t opcode = 0;
            if (!TryResolveStageRevenueColumn(*column, shape, leaf_index,
                                              scan_index, error) ||
                leaf_index != roles.customer_leaf ||
                scan_index != roles.customer_key ||
                !TryStageRevenueIntegerConstant(*constant, value) ||
                !TryMapStageRevenueComparison(
                    comparison.GetExpressionType(), opcode)) {
                error = "revenue customer derived bound must constrain only its BIGINT join key";
                return false;
            }
            // DuckDB derives these range guards from join-side statistics.
            // They are useful shape-admission hints, but are not SQL
            // predicates and must never enter the native runtime. A prepared
            // statement may execute after either side has grown past them.
            (void)value;
            (void)(column_on_left
                       ? opcode
                       : FlipStageRevenueComparison(opcode));
        }
        current = current->children[0].get();
    }
    return true;
}

bool TryParseStageRevenueScanRoles(const StageRevenueTopNShape &shape,
                                   StageRevenueTopNRoles &roles,
                                   string &error) {
    vector<StageRevenueLeafFilters> filters(shape.leaves.size());
    optional_idx customer;
    optional_idx orders;
    optional_idx lineitem;
    for (idx_t index = 0; index < shape.leaves.size(); ++index) {
        if (!ValidateStageGroupedScan(*shape.leaves[index].get, error) ||
            !TryParseStageRevenueLeafFilters(shape.leaves[index],
                                             filters[index], error)) {
            return false;
        }
        const bool has_string = filters[index].string_equal_column.IsValid();
        const bool has_less = filters[index].date_less_column.IsValid();
        const bool has_greater = filters[index].date_greater_column.IsValid();
        if (has_string && !has_less && !has_greater &&
            !customer.IsValid()) {
            customer = index;
        } else if (!has_string && has_less && !has_greater &&
                   !orders.IsValid()) {
            orders = index;
        } else if (!has_string && !has_less && has_greater &&
                   !lineitem.IsValid()) {
            lineitem = index;
        } else {
            error = "revenue stage scans do not have one segment, one date-less, and one date-greater role";
            return false;
        }
    }
    if (!customer.IsValid() || !orders.IsValid() ||
        !lineitem.IsValid()) {
        error = "revenue stage scan roles are incomplete";
        return false;
    }
    roles.customer_leaf = customer.GetIndex();
    roles.orders_leaf = orders.GetIndex();
    roles.lineitem_leaf = lineitem.GetIndex();
    roles.customer_segment =
        filters[roles.customer_leaf].string_equal_column.GetIndex();
    roles.segment_literal =
        filters[roles.customer_leaf].string_equal_literal;
    roles.orders_date =
        filters[roles.orders_leaf].date_less_column.GetIndex();
    roles.lineitem_ship_date =
        filters[roles.lineitem_leaf].date_greater_column.GetIndex();
    roles.cutoff = filters[roles.orders_leaf].date_less;
    if (roles.cutoff.days !=
        filters[roles.lineitem_leaf].date_greater.days) {
        error = "revenue order and shipment filters must share one DATE cutoff";
        return false;
    }
    return true;
}

bool TryParseStageRevenueJoin(
    const LogicalComparisonJoin &join,
    const StageRevenueTopNShape &shape, StageRevenueTopNRoles &roles,
    bool &saw_customer_orders, bool &saw_orders_lineitem,
    string &error) {
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 ||
        join.predicate ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.conditions[0].left->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        join.conditions[0].right->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
        error = "revenue stage requires two predicate-free INNER equality joins";
        return false;
    }
    auto &left =
        join.conditions[0].left->Cast<BoundColumnRefExpression>();
    auto &right =
        join.conditions[0].right->Cast<BoundColumnRefExpression>();
    idx_t left_leaf = 0;
    idx_t left_scan = 0;
    idx_t right_leaf = 0;
    idx_t right_scan = 0;
    if (left.depth != 0 || right.depth != 0 ||
        !TryResolveStageRevenueColumn(left, shape, left_leaf, left_scan,
                                      error) ||
        !TryResolveStageRevenueColumn(right, shape, right_leaf, right_scan,
                                      error) ||
        left_leaf == right_leaf ||
        NativeScanColumnType(*shape.leaves[left_leaf].get, left_scan).id() !=
            LogicalTypeId::BIGINT ||
        NativeScanColumnType(*shape.leaves[right_leaf].get, right_scan).id() !=
            LogicalTypeId::BIGINT) {
        error = "revenue join must connect direct BIGINT columns from distinct scans";
        return false;
    }
    auto assign_edge = [&](idx_t first_leaf, idx_t first_scan,
                           idx_t second_leaf, idx_t second_scan) {
        if ((first_leaf == roles.customer_leaf &&
             second_leaf == roles.orders_leaf) ||
            (first_leaf == roles.orders_leaf &&
             second_leaf == roles.customer_leaf)) {
            if (saw_customer_orders) {
                return false;
            }
            saw_customer_orders = true;
            roles.customer_key = first_leaf == roles.customer_leaf
                                     ? first_scan
                                     : second_scan;
            roles.orders_customer_key = first_leaf == roles.orders_leaf
                                            ? first_scan
                                            : second_scan;
            return true;
        }
        if ((first_leaf == roles.orders_leaf &&
             second_leaf == roles.lineitem_leaf) ||
            (first_leaf == roles.lineitem_leaf &&
             second_leaf == roles.orders_leaf)) {
            if (saw_orders_lineitem) {
                return false;
            }
            saw_orders_lineitem = true;
            roles.orders_order_key = first_leaf == roles.orders_leaf
                                         ? first_scan
                                         : second_scan;
            roles.lineitem_order_key = first_leaf == roles.lineitem_leaf
                                           ? first_scan
                                           : second_scan;
            return true;
        }
        return false;
    };
    if (!assign_edge(left_leaf, left_scan, right_leaf, right_scan)) {
        error = "revenue joins must form the segment-scan to dated-scan to shipment-scan chain";
        return false;
    }
    return true;
}

bool TryParseStageRevenueJoinRoles(const StageRevenueTopNShape &shape,
                                   StageRevenueTopNRoles &roles,
                                   string &error) {
    bool saw_customer_orders = false;
    bool saw_orders_lineitem = false;
    if (!TryParseStageRevenueJoin(*shape.inner_join, shape, roles,
                                  saw_customer_orders,
                                  saw_orders_lineitem, error) ||
        !TryParseStageRevenueJoin(*shape.outer_join, shape, roles,
                                  saw_customer_orders,
                                  saw_orders_lineitem, error) ||
        !saw_customer_orders || !saw_orders_lineitem ||
        roles.orders_customer_key == roles.orders_order_key) {
        if (error.empty()) {
            error = "revenue join chain is incomplete or reuses one orders key";
        }
        return false;
    }
    return TryValidateStageRevenueCustomerBounds(shape, roles, error);
}

} // namespace

bool IsExactStageRevenueDecimal(const LogicalType &type, uint8_t width,
                                uint8_t scale, PhysicalType physical) {
    return type.id() == LogicalTypeId::DECIMAL &&
           DecimalType::GetWidth(type) == width &&
           DecimalType::GetScale(type) == scale &&
           type.InternalType() == physical;
}

namespace {

bool TryParseStageRevenueAggregate(const StageRevenueTopNShape &shape,
                                   StageRevenueTopNRoles &roles,
                                   string &error) {
    auto &aggregate = *shape.aggregate;
    if (aggregate.groups.size() != 3 ||
        aggregate.expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(aggregate, error)) {
        if (error.empty()) {
            error = "revenue stage requires exactly three groups and one aggregate";
        }
        return false;
    }
    bool saw_order_key = false;
    bool saw_date = false;
    bool saw_priority = false;
    idx_t date_group_source = 0;
    for (idx_t group_index = 0; group_index < aggregate.groups.size();
         ++group_index) {
        idx_t leaf_index = 0;
        idx_t scan_index = 0;
        if (!TryResolveStageRevenueAggregateColumn(
                *aggregate.groups[group_index], shape, leaf_index,
                scan_index, error)) {
            return false;
        }
        const auto &type = NativeScanColumnType(
            *shape.leaves[leaf_index].get, scan_index);
        if (((leaf_index == roles.lineitem_leaf &&
              scan_index == roles.lineitem_order_key) ||
             (leaf_index == roles.orders_leaf &&
              scan_index == roles.orders_order_key)) &&
            type.id() == LogicalTypeId::BIGINT && !saw_order_key) {
            saw_order_key = true;
        } else if (leaf_index == roles.orders_leaf &&
                   scan_index == roles.orders_date &&
                   type.id() == LogicalTypeId::DATE && !saw_date) {
            saw_date = true;
            date_group_source = group_index;
        } else if (leaf_index == roles.orders_leaf &&
                   type.id() == LogicalTypeId::INTEGER && !saw_priority &&
                   scan_index != roles.orders_customer_key &&
                   scan_index != roles.orders_order_key) {
            saw_priority = true;
            roles.orders_priority = scan_index;
        } else {
            error = "revenue groups must be the joined BIGINT order key, DATE, and INTEGER priority (group=" +
                    std::to_string(group_index) + ", leaf=" +
                    std::to_string(leaf_index) + ", scan=" +
                    std::to_string(scan_index) + ", type=" +
                    type.ToString() + ")";
            return false;
        }
    }
    if (!saw_order_key || !saw_date || !saw_priority) {
        error = "revenue grouped key tuple is incomplete";
        return false;
    }

    auto &aggregate_expression = *aggregate.expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
        ExpressionClass::BOUND_AGGREGATE) {
        error = "revenue aggregate is not bound";
        return false;
    }
    auto &sum = aggregate_expression.Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        !IsExactStageRevenueDecimal(sum.return_type, 38, 4,
                                    PhysicalType::INT128)) {
        error = "revenue aggregate must be plain DECIMAL(38,4) SUM";
        return false;
    }
    const auto *sum_input =
        ResolveStageRevenueAggregateInput(*sum.children[0], shape, error);
    if (!sum_input || sum_input->GetExpressionClass() !=
                          ExpressionClass::BOUND_FUNCTION) {
        error = "revenue SUM input must be an exact DECIMAL product";
        return false;
    }
    auto &product = sum_input->Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2 ||
        !IsExactStageRevenueDecimal(product.return_type, 18, 4,
                                    PhysicalType::INT64) ||
        product.children[1]->GetExpressionClass() !=
            ExpressionClass::BOUND_FUNCTION) {
        error = "revenue SUM input must be DECIMAL(18,4) price times discount factor";
        return false;
    }
    idx_t price_leaf = 0;
    idx_t price_index = 0;
    if (!TryResolveStageRevenueAggregateColumn(
            *product.children[0], shape, price_leaf, price_index, error) ||
        price_leaf != roles.lineitem_leaf) {
        error = "revenue price must be one direct shipment-side column";
        return false;
    }
    auto &subtract = product.children[1]->Cast<BoundFunctionExpression>();
    if (subtract.function.name != "-" || subtract.children.size() != 2 ||
        !IsExactStageRevenueDecimal(subtract.return_type, 16, 2,
                                    PhysicalType::INT64) ||
        subtract.children[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        error = "revenue discount factor must be exact DECIMAL(16,2) subtraction";
        return false;
    }
    auto &one = subtract.children[0]->Cast<BoundConstantExpression>().value;
    idx_t discount_leaf = 0;
    idx_t discount_index = 0;
    if (one.IsNull() || one.type().id() != LogicalTypeId::DECIMAL ||
        one.GetValueUnsafe<int64_t>() != 100 ||
        !TryResolveStageRevenueAggregateColumn(
            *subtract.children[1], shape, discount_leaf, discount_index,
            error) ||
        discount_leaf != roles.lineitem_leaf ||
        !IsExactStageRevenueDecimal(
            NativeScanColumnType(*shape.leaves[price_leaf].get,
                                 price_index),
            15, 2, PhysicalType::INT64) ||
        !IsExactStageRevenueDecimal(
            NativeScanColumnType(*shape.leaves[discount_leaf].get,
                                 discount_index),
            15, 2, PhysicalType::INT64) ||
        price_index == discount_index) {
        error = "revenue inputs must be distinct direct DECIMAL(15,2) columns and exact 1.00";
        return false;
    }
    roles.lineitem_price = price_index;
    roles.lineitem_discount = discount_index;

    auto &top_n = *shape.top_n;
    if (top_n.limit != 10 || top_n.offset != 0 ||
        top_n.orders.size() != 2 ||
        top_n.orders[0].type != OrderType::DESCENDING ||
        top_n.orders[1].type != OrderType::ASCENDING) {
        error = "revenue TOP_N must be LIMIT 10 ordered by SUM DESC then DATE ASC";
        return false;
    }
    idx_t revenue_order_source = 0;
    idx_t date_order_source = 0;
    if (!TryResolveStageAggregateOutput(
            *top_n.orders[0].expression, *shape.ordered_source,
            aggregate, revenue_order_source, error) ||
        !TryResolveStageAggregateOutput(
            *top_n.orders[1].expression, *shape.ordered_source,
            aggregate, date_order_source, error) ||
        revenue_order_source != 3 ||
        date_order_source != date_group_source) {
        error = "revenue TOP_N order expressions must reference aggregate revenue then grouped DATE";
        return false;
    }
    roles.revenue_nulls_first =
        top_n.orders[0].null_order == OrderByNullType::NULLS_FIRST;
    roles.date_nulls_first =
        top_n.orders[1].null_order == OrderByNullType::NULLS_FIRST;

    roles.public_output_sources.clear();
    roles.public_output_types.clear();
    for (auto &expression : shape.public_projection->expressions) {
        idx_t source = 0;
        if (!TryResolveStageAggregateOutput(
                *expression, *shape.public_projection->children[0],
                aggregate, source, error)) {
            return false;
        }
        roles.public_output_sources.push_back(source);
        roles.public_output_types.push_back(expression->return_type);
    }
    auto sorted_sources = roles.public_output_sources;
    std::sort(sorted_sources.begin(), sorted_sources.end());
    if (sorted_sources != vector<idx_t>({0, 1, 2, 3}) ||
        roles.public_output_types.size() != 4) {
        error = "revenue public projection must contain all four grouped outputs exactly once";
        return false;
    }
    for (idx_t output = 0; output < 4; ++output) {
        const auto source = roles.public_output_sources[output];
        const auto &expected = source == 0
                                   ? LogicalType::BIGINT
                                   : source == 1
                                         ? LogicalType::DATE
                                         : source == 2
                                               ? LogicalType::INTEGER
                                               : LogicalType::DECIMAL(38, 4);
        if (roles.public_output_types[output] != expected) {
            error = "revenue public output type differs from its grouped source";
            return false;
        }
    }
    return true;
}

void BuildStageRevenueCustomerRuntime(
    const StageRevenueTopNRoles &roles,
    NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = REVENUE_CUSTOMER_EVALUATE;
    runtime.string_bools.push_back(MakeStageStringBool(
        REVENUE_CUSTOMER_SEGMENT, REVENUE_CUSTOMER_MATCH,
        TQEX_STRING_PREDICATE_EQ, roles.segment_literal));
    runtime.expression_input_slots = {REVENUE_CUSTOMER_MATCH};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(runtime, REVENUE_CUSTOMER_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    runtime.intersect_selection = true;
    runtime.predicate_slot = REVENUE_CUSTOMER_PREDICATE;
}

void BuildStageRevenueDateRuntime(NativeStageId stage_id,
                                  NativeSlotId date_slot,
                                  NativeSlotId predicate_slot,
                                  int32_t opcode, date_t cutoff,
                                  NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = stage_id;
    runtime.expression_input_slots = {date_slot};
    AddStageExpressionColumn(runtime.expression_instructions, 0,
                             TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(runtime.expression_instructions,
                               TQEX_EXPRESSION_SCALAR_DATE,
                               cutoff.days);
    AddStageExpressionOp(runtime.expression_instructions, opcode,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(runtime, predicate_slot, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    runtime.intersect_selection = true;
    runtime.predicate_slot = predicate_slot;
}

void BuildStageRevenueValueRuntime(
    NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = REVENUE_VALUE_EVALUATE;
    runtime.expression_input_slots = {REVENUE_JOINED_PRICE,
                                      REVENUE_JOINED_DISCOUNT};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionConstant(instructions,
                               TQEX_EXPRESSION_SCALAR_INT64, 100);
    AddStageExpressionColumn(instructions, 1,
                             TQEX_EXPRESSION_SCALAR_INT64);
    tqex_expression_instruction subtract {};
    subtract.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT;
    subtract.result_type = TQEX_EXPRESSION_SCALAR_INT64;
    subtract.input_index = -1;
    subtract.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(16, 2);
    instructions.push_back(subtract);
    tqex_expression_instruction multiply {};
    multiply.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY;
    multiply.result_type = TQEX_EXPRESSION_SCALAR_INT64;
    multiply.input_index = -1;
    multiply.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(18, 4);
    instructions.push_back(multiply);
    AddStageExpressionOutput(runtime, REVENUE_VALUE, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
}

unique_ptr<NativePlan> BuildStageRevenueTopNPlan(
    const StageRevenueTopNShape &shape,
    const StageRevenueTopNRoles &roles, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->stage_requires_batch_bool_selection = true;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;

    NativeStageEvaluateRuntimeSpec customer_evaluate;
    BuildStageRevenueCustomerRuntime(roles, customer_evaluate);
    NativeStageEvaluateRuntimeSpec orders_evaluate;
    BuildStageRevenueDateRuntime(
        REVENUE_ORDERS_EVALUATE, REVENUE_ORDERS_DATE,
        REVENUE_ORDERS_DATE_PREDICATE,
        TQEX_EXPRESSION_OPCODE_LESS_THAN, roles.cutoff,
        orders_evaluate);
    NativeStageEvaluateRuntimeSpec lineitem_evaluate;
    BuildStageRevenueDateRuntime(
        REVENUE_LINEITEM_EVALUATE, REVENUE_LINEITEM_SHIP_DATE,
        REVENUE_LINEITEM_DATE_PREDICATE,
        TQEX_EXPRESSION_OPCODE_GREATER_THAN, roles.cutoff,
        lineitem_evaluate);
    NativeStageEvaluateRuntimeSpec value_evaluate;
    BuildStageRevenueValueRuntime(value_evaluate);

    vector<NativeTypedSlot> slots;
    const auto add_slot = [&](NativeSlotId id,
                              NativeStageLogicalType logical,
                              NativeStagePhysicalType physical,
                              bool nullable, uint8_t width = 0,
                              uint8_t scale = 0) {
        slots.emplace_back(
            id, NativeStageSlotType(logical, physical, nullable, width,
                                    scale));
    };
    add_slot(REVENUE_CUSTOMER_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(REVENUE_CUSTOMER_SEGMENT, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(REVENUE_CUSTOMER_MATCH, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(REVENUE_CUSTOMER_PREDICATE, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(REVENUE_ORDERS_CUSTOMER_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(REVENUE_ORDERS_ORDER_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(REVENUE_ORDERS_DATE, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(REVENUE_ORDERS_PRIORITY, NativeStageLogicalType::INTEGER,
             NativeStagePhysicalType::INT32, true);
    add_slot(REVENUE_ORDERS_DATE_PREDICATE,
             NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(REVENUE_MATCHED_ORDER_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(REVENUE_MATCHED_ORDER_DATE, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(REVENUE_MATCHED_ORDER_PRIORITY,
             NativeStageLogicalType::INTEGER,
             NativeStagePhysicalType::INT32, true);
    add_slot(REVENUE_LINEITEM_ORDER_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(REVENUE_LINEITEM_PRICE, NativeStageLogicalType::DECIMAL,
             NativeStagePhysicalType::INT64, true, 15, 2);
    add_slot(REVENUE_LINEITEM_DISCOUNT, NativeStageLogicalType::DECIMAL,
             NativeStagePhysicalType::INT64, true, 15, 2);
    add_slot(REVENUE_LINEITEM_SHIP_DATE, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(REVENUE_LINEITEM_DATE_PREDICATE,
             NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(REVENUE_JOINED_ORDER_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(REVENUE_JOINED_PRICE, NativeStageLogicalType::DECIMAL,
             NativeStagePhysicalType::INT64, true, 15, 2);
    add_slot(REVENUE_JOINED_DISCOUNT, NativeStageLogicalType::DECIMAL,
             NativeStagePhysicalType::INT64, true, 15, 2);
    add_slot(REVENUE_JOINED_ORDER_DATE, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(REVENUE_JOINED_ORDER_PRIORITY,
             NativeStageLogicalType::INTEGER,
             NativeStagePhysicalType::INT32, true);
    add_slot(REVENUE_VALUE, NativeStageLogicalType::DECIMAL,
             NativeStagePhysicalType::INT64, true, 18, 4);
    add_slot(REVENUE_GROUP_ID, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    add_slot(REVENUE_SUM, NativeStageLogicalType::DECIMAL,
             NativeStagePhysicalType::INT128_RESULT, true, 38, 4);
    add_slot(REVENUE_MIN_ORDER_DATE, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(REVENUE_SELECTED_GROUP_ID, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    const vector<NativeSlotId> public_slots {
        REVENUE_PUBLIC_0, REVENUE_PUBLIC_1, REVENUE_PUBLIC_2,
        REVENUE_PUBLIC_3};
    for (idx_t output = 0; output < 4; ++output) {
        const auto source = roles.public_output_sources[output];
        if (source == 0) {
            add_slot(public_slots[output], NativeStageLogicalType::BIGINT,
                     NativeStagePhysicalType::INT64, true);
        } else if (source == 1) {
            add_slot(public_slots[output], NativeStageLogicalType::DATE,
                     NativeStagePhysicalType::INT32, true);
        } else if (source == 2) {
            add_slot(public_slots[output], NativeStageLogicalType::INTEGER,
                     NativeStagePhysicalType::INT32, true);
        } else {
            add_slot(public_slots[output], NativeStageLogicalType::DECIMAL,
                     NativeStagePhysicalType::INT128_RESULT, true, 38, 4);
        }
    }

    const vector<NativeSlotId> customer_scan_slots {
        REVENUE_CUSTOMER_KEY, REVENUE_CUSTOMER_SEGMENT};
    const vector<NativeSlotId> customer_evaluate_outputs {
        REVENUE_CUSTOMER_MATCH, REVENUE_CUSTOMER_PREDICATE};
    const vector<NativeSlotId> orders_scan_slots {
        REVENUE_ORDERS_CUSTOMER_KEY, REVENUE_ORDERS_ORDER_KEY,
        REVENUE_ORDERS_DATE, REVENUE_ORDERS_PRIORITY};
    const vector<NativeSlotId> matched_order_slots {
        REVENUE_MATCHED_ORDER_KEY, REVENUE_MATCHED_ORDER_DATE,
        REVENUE_MATCHED_ORDER_PRIORITY};
    const vector<NativeSlotId> lineitem_scan_slots {
        REVENUE_LINEITEM_ORDER_KEY, REVENUE_LINEITEM_PRICE,
        REVENUE_LINEITEM_DISCOUNT, REVENUE_LINEITEM_SHIP_DATE};
    const vector<NativeSlotId> joined_slots {
        REVENUE_JOINED_ORDER_KEY, REVENUE_JOINED_PRICE,
        REVENUE_JOINED_DISCOUNT, REVENUE_JOINED_ORDER_DATE,
        REVENUE_JOINED_ORDER_PRIORITY};
    const vector<NativeSlotId> group_slots {
        REVENUE_JOINED_ORDER_KEY, REVENUE_JOINED_ORDER_DATE,
        REVENUE_JOINED_ORDER_PRIORITY};

    vector<NativeScanStageSpec> scan_specs;
    scan_specs.emplace_back(0, customer_scan_slots,
                            1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(1, orders_scan_slots,
                            1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(2, lineitem_scan_slots,
                            1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluate_specs;
    evaluate_specs.emplace_back(
        customer_scan_slots, customer_evaluate_outputs,
        REVENUE_CUSTOMER_PREDICATE, true,
        NumericCast<uint32_t>(
            customer_evaluate.string_bools.size() +
            customer_evaluate.expression_instructions.size()));
    evaluate_specs.emplace_back(
        vector<NativeSlotId> {REVENUE_ORDERS_DATE},
        vector<NativeSlotId> {REVENUE_ORDERS_DATE_PREDICATE},
        REVENUE_ORDERS_DATE_PREDICATE, true,
        NumericCast<uint32_t>(
            orders_evaluate.expression_instructions.size()));
    evaluate_specs.emplace_back(
        vector<NativeSlotId> {REVENUE_LINEITEM_SHIP_DATE},
        vector<NativeSlotId> {REVENUE_LINEITEM_DATE_PREDICATE},
        REVENUE_LINEITEM_DATE_PREDICATE, true,
        NumericCast<uint32_t>(
            lineitem_evaluate.expression_instructions.size()));
    evaluate_specs.emplace_back(
        vector<NativeSlotId> {REVENUE_JOINED_PRICE,
                              REVENUE_JOINED_DISCOUNT},
        vector<NativeSlotId> {REVENUE_VALUE},
        NATIVE_STAGE_INVALID_ID, false,
        NumericCast<uint32_t>(
            value_evaluate.expression_instructions.size()));
    vector<NativeHashBuildStageSpec> build_specs;
    build_specs.emplace_back(
        REVENUE_CUSTOMER_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {REVENUE_CUSTOMER_KEY},
        vector<NativeSlotId> {}, 262144,
        1024ULL * 1024ULL);
    build_specs.emplace_back(
        REVENUE_ORDERS_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {REVENUE_MATCHED_ORDER_KEY},
        vector<NativeSlotId> {REVENUE_MATCHED_ORDER_DATE,
                              REVENUE_MATCHED_ORDER_PRIORITY},
        1048576, 2ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probe_specs;
    probe_specs.emplace_back(
        REVENUE_CUSTOMER_JOIN_STATE,
        vector<NativeSlotId> {REVENUE_ORDERS_CUSTOMER_KEY},
        vector<NativeSlotId> {REVENUE_ORDERS_ORDER_KEY,
                              REVENUE_ORDERS_DATE,
                              REVENUE_ORDERS_PRIORITY},
        vector<NativeSlotId> {}, matched_order_slots);
    probe_specs.emplace_back(
        REVENUE_ORDERS_JOIN_STATE,
        vector<NativeSlotId> {REVENUE_LINEITEM_ORDER_KEY},
        vector<NativeSlotId> {REVENUE_LINEITEM_ORDER_KEY,
                              REVENUE_LINEITEM_PRICE,
                              REVENUE_LINEITEM_DISCOUNT},
        vector<NativeSlotId> {REVENUE_MATCHED_ORDER_DATE,
                              REVENUE_MATCHED_ORDER_PRIORITY},
        joined_slots);
    vector<NativeGroupEncodeStageSpec> group_specs;
    group_specs.emplace_back(REVENUE_GROUP_STATE, group_slots,
                             REVENUE_GROUP_ID,
                             10ULL * 1024ULL * 1024ULL);
    vector<NativeGroupUpdateStageSpec> update_specs;
    update_specs.emplace_back(
        REVENUE_AGGREGATE_STATE, REVENUE_GROUP_STATE,
        REVENUE_GROUP_ID,
        vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(NativeStageAggregateKind::SUM,
                                     REVENUE_VALUE, REVENUE_SUM),
            NativeStageAggregateSpec(NativeStageAggregateKind::MIN,
                                     REVENUE_JOINED_ORDER_DATE,
                                     REVENUE_MIN_ORDER_DATE)});
    vector<NativeFinalOrderStageSpec> order_specs;
    order_specs.emplace_back(
        vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(REVENUE_SUM, true,
                                    roles.revenue_nulls_first),
            NativeStageOrderKeySpec(REVENUE_MIN_ORDER_DATE, false,
                                    roles.date_nulls_first)},
        REVENUE_SELECTED_GROUP_ID, 10, 0, true);
    vector<NativeSlotId> final_inputs;
    for (auto source : roles.public_output_sources) {
        final_inputs.push_back(
            source == 0
                ? REVENUE_JOINED_ORDER_KEY
                : source == 1
                      ? REVENUE_JOINED_ORDER_DATE
                      : source == 2 ? REVENUE_JOINED_ORDER_PRIORITY
                                    : REVENUE_SUM);
    }
    vector<NativeFinalProjectStageSpec> project_specs;
    project_specs.emplace_back(REVENUE_SELECTED_GROUP_ID,
                               final_inputs, public_slots);

    vector<NativeStageNode> nodes;
    nodes.emplace_back(
        REVENUE_CUSTOMER_SCAN, NativeStageKind::SCAN,
        vector<NativeStageId> {}, vector<NativeStateId> {},
        vector<NativeSlotId> {}, customer_scan_slots, 0);
    nodes.emplace_back(
        REVENUE_CUSTOMER_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {REVENUE_CUSTOMER_SCAN},
        vector<NativeStateId> {}, customer_scan_slots,
        customer_evaluate_outputs, 0);
    nodes.emplace_back(
        REVENUE_CUSTOMER_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {REVENUE_CUSTOMER_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {REVENUE_CUSTOMER_KEY},
        vector<NativeSlotId> {}, 0);
    nodes.emplace_back(
        REVENUE_ORDERS_SCAN, NativeStageKind::SCAN,
        vector<NativeStageId> {}, vector<NativeStateId> {},
        vector<NativeSlotId> {}, orders_scan_slots, 1);
    nodes.emplace_back(
        REVENUE_ORDERS_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {REVENUE_ORDERS_SCAN},
        vector<NativeStateId> {},
        vector<NativeSlotId> {REVENUE_ORDERS_DATE},
        vector<NativeSlotId> {REVENUE_ORDERS_DATE_PREDICATE}, 1);
    nodes.emplace_back(
        REVENUE_ORDERS_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {REVENUE_ORDERS_EVALUATE},
        vector<NativeStateId> {REVENUE_CUSTOMER_JOIN_STATE},
        orders_scan_slots, matched_order_slots, 0);
    nodes.emplace_back(
        REVENUE_ORDERS_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {REVENUE_ORDERS_HASH_PROBE},
        vector<NativeStateId> {}, matched_order_slots,
        vector<NativeSlotId> {}, 1);
    nodes.emplace_back(
        REVENUE_LINEITEM_SCAN, NativeStageKind::SCAN,
        vector<NativeStageId> {}, vector<NativeStateId> {},
        vector<NativeSlotId> {}, lineitem_scan_slots, 2);
    nodes.emplace_back(
        REVENUE_LINEITEM_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {REVENUE_LINEITEM_SCAN},
        vector<NativeStateId> {},
        vector<NativeSlotId> {REVENUE_LINEITEM_SHIP_DATE},
        vector<NativeSlotId> {REVENUE_LINEITEM_DATE_PREDICATE}, 2);
    nodes.emplace_back(
        REVENUE_LINEITEM_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {REVENUE_LINEITEM_EVALUATE},
        vector<NativeStateId> {REVENUE_ORDERS_JOIN_STATE},
        lineitem_scan_slots, joined_slots, 1);
    nodes.emplace_back(
        REVENUE_VALUE_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {REVENUE_LINEITEM_HASH_PROBE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {REVENUE_JOINED_PRICE,
                              REVENUE_JOINED_DISCOUNT},
        vector<NativeSlotId> {REVENUE_VALUE}, 3);
    nodes.emplace_back(
        REVENUE_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {REVENUE_VALUE_EVALUATE},
        vector<NativeStateId> {}, group_slots,
        vector<NativeSlotId> {REVENUE_GROUP_ID}, 0);
    nodes.emplace_back(
        REVENUE_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {REVENUE_GROUP_ENCODE},
        vector<NativeStateId> {REVENUE_GROUP_STATE},
        vector<NativeSlotId> {REVENUE_GROUP_ID, REVENUE_VALUE,
                              REVENUE_JOINED_ORDER_DATE},
        vector<NativeSlotId> {REVENUE_SUM, REVENUE_MIN_ORDER_DATE}, 0);
    nodes.emplace_back(
        REVENUE_FINAL_ORDER, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {REVENUE_GROUP_UPDATE},
        vector<NativeStateId> {REVENUE_GROUP_STATE,
                               REVENUE_AGGREGATE_STATE},
        vector<NativeSlotId> {REVENUE_SUM, REVENUE_MIN_ORDER_DATE},
        vector<NativeSlotId> {REVENUE_SELECTED_GROUP_ID}, 0);
    vector<NativeSlotId> project_inputs {REVENUE_SELECTED_GROUP_ID};
    project_inputs.insert(project_inputs.end(), final_inputs.begin(),
                          final_inputs.end());
    nodes.emplace_back(
        REVENUE_FINAL_PROJECT, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {REVENUE_FINAL_ORDER},
        vector<NativeStateId> {}, project_inputs, public_slots, 0);

    NativeStageGraphBudget budget(
        15, 31, 4, 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 10,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scan_specs),
        std::move(evaluate_specs), std::move(build_specs),
        std::move(probe_specs), std::move(group_specs),
        std::move(update_specs), std::move(order_specs),
        std::move(project_specs), REVENUE_FINAL_PROJECT,
        std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "revenue stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " +
                     std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec customer_runtime;
    customer_runtime.stage_id = REVENUE_CUSTOMER_SCAN;
    customer_runtime.scan = CopyStageGroupedScan(
        *shape.leaves[roles.customer_leaf].get);
    customer_runtime.output_slots = customer_scan_slots;
    customer_runtime.output_sources = {roles.customer_key,
                                       roles.customer_segment};
    plan->stage_scan_runtime_specs.push_back(
        std::move(customer_runtime));
    NativeStageScanRuntimeSpec orders_runtime;
    orders_runtime.stage_id = REVENUE_ORDERS_SCAN;
    orders_runtime.scan = CopyStageGroupedScan(
        *shape.leaves[roles.orders_leaf].get);
    orders_runtime.output_slots = orders_scan_slots;
    orders_runtime.output_sources = {
        roles.orders_customer_key, roles.orders_order_key,
        roles.orders_date, roles.orders_priority};
    plan->stage_scan_runtime_specs.push_back(std::move(orders_runtime));
    NativeStageScanRuntimeSpec lineitem_runtime;
    lineitem_runtime.stage_id = REVENUE_LINEITEM_SCAN;
    lineitem_runtime.scan = CopyStageGroupedScan(
        *shape.leaves[roles.lineitem_leaf].get);
    lineitem_runtime.output_slots = lineitem_scan_slots;
    lineitem_runtime.output_sources = {
        roles.lineitem_order_key, roles.lineitem_price,
        roles.lineitem_discount, roles.lineitem_ship_date};
    plan->stage_scan_runtime_specs.push_back(
        std::move(lineitem_runtime));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(customer_evaluate));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(orders_evaluate));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(lineitem_evaluate));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(value_evaluate));
    plan->stage_graph = std::move(graph);
    return plan;
}

} // namespace

bool IsStageRevenueTopNCandidate(const LogicalOperator &root) {
    StageRevenueTopNShape shape;
    string error;
    return TryParseStageRevenueTopNShape(root, shape, error);
}

NativePlanCandidate LowerStageRevenueTopN(const LogicalOperator &root) {
    StageRevenueTopNShape shape;
    string error;
    if (!TryParseStageRevenueTopNShape(root, shape, error)) {
        return UnsupportedExpression(root, error,
                                     "TOP_N/PROJECTION/AGGREGATE/JOIN");
    }
    StageRevenueTopNRoles roles;
    if (!TryParseStageRevenueScanRoles(shape, roles, error) ||
        !TryParseStageRevenueJoinRoles(shape, roles, error) ||
        !TryParseStageRevenueAggregate(shape, roles, error)) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    auto plan = BuildStageRevenueTopNPlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless two-join revenue TOP_N lowered to a validated native stage graph",
        "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
