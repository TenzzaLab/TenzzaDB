// SPDX-License-Identifier: Apache-2.0
// Stage-graph anti-join average comparison lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

struct StageCountryAntiAvgShape {
    const LogicalOrder *order = nullptr;
    const LogicalProjection *public_projection = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalProjection *group_input_projection = nullptr;
    const LogicalComparisonJoin *anti_join = nullptr;
    const LogicalOperator *orders_source = nullptr;
    const LogicalOperator *orders_scan_source = nullptr;
    const LogicalComparisonJoin *orders_delim_join = nullptr;
    const LogicalGet *orders_get = nullptr;
    const LogicalOperator *customer_source = nullptr;
    const LogicalOperator *customer_scan_source = nullptr;
    const LogicalComparisonJoin *scalar_join = nullptr;
    const LogicalGet *customer_get = nullptr;
    const LogicalOperator *avg_source = nullptr;
    const LogicalAggregate *scalar_guard_aggregate = nullptr;
    const LogicalAggregate *avg_aggregate = nullptr;
    const LogicalOperator *avg_input = nullptr;
    const LogicalGet *avg_get = nullptr;
};

struct StageCountryAntiAvgRoles {
    idx_t customer_phone = 0;
    idx_t customer_account = 0;
    idx_t customer_key = 0;
    idx_t avg_phone = 0;
    idx_t avg_account = 0;
    idx_t orders_key = 0;
    vector<string> codes;
    LogicalType account_type;
    LogicalType sum_type;
    double decimal_divisor = 1.0;
    bool order_nulls_first = false;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
};

bool TryStageCountryColumn(const Expression &expression,
                           const LogicalOperator &source,
                           const LogicalGet &get, idx_t &scan_index,
                           string &error) {
    const Expression *current = StripInternalGroupedKeyWrappers(&expression);
    while (current && current->GetExpressionClass() ==
                          ExpressionClass::BOUND_CAST) {
        current = StripInternalGroupedKeyWrappers(
            current->Cast<BoundCastExpression>().child.get());
    }
    if (!current || current->GetExpressionClass() !=
                        ExpressionClass::BOUND_COLUMN_REF) {
        error = "country-code input must resolve to a direct column";
        return false;
    }
    return TryResolveGroupedScanBinding(
        source, current->Cast<BoundColumnRefExpression>(), get,
        scan_index, error);
}

const TableFilter *StageCountryUnwrapOptional(
    const TableFilter &filter, bool &optional) {
    optional = filter.filter_type == TableFilterType::OPTIONAL_FILTER;
    if (!optional) {
        return &filter;
    }
    auto &wrapper = filter.Cast<OptionalFilter>();
    return wrapper.child_filter.get();
}

bool TryStageCountrySubstringFilterInput(const Expression &expression) {
    const auto *current = StripInternalGroupedKeyWrappers(&expression);
    if (!current || current->GetExpressionClass() !=
                        ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    auto &function = current->Cast<BoundFunctionExpression>();
    double start = 0;
    double length = 0;
    if (!StringUtil::CIEquals(function.function.name, "substring") ||
        function.children.size() != 3 ||
        function.return_type.id() != LogicalTypeId::VARCHAR ||
        !TryExactNumericConstant(*function.children[1], start) ||
        !TryExactNumericConstant(*function.children[2], length) ||
        start != 1.0 || length != 2.0) {
        return false;
    }
    const auto *input = StripInternalGroupedKeyWrappers(
        function.children[0].get());
    return input && input->GetExpressionClass() ==
                        ExpressionClass::BOUND_REF &&
           input->Cast<BoundReferenceExpression>().index == 0 &&
           input->return_type.id() == LogicalTypeId::VARCHAR;
}

bool TryStageCountryStringLiteral(const Expression &expression,
                                  string &literal) {
    const auto *current = StripNativeCasts(&expression);
    if (!current || current->GetExpressionClass() !=
                        ExpressionClass::BOUND_CONSTANT ||
        current->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    auto &value = current->Cast<BoundConstantExpression>().value;
    if (value.IsNull() || value.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    literal = value.GetValue<string>();
    return true;
}

bool TryStageCountryCodeEquality(const Expression &expression,
                                 string &literal) {
    if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON) {
        return false;
    }
    auto &comparison = expression.Cast<BoundComparisonExpression>();
    if (comparison.GetExpressionType() != ExpressionType::COMPARE_EQUAL) {
        return false;
    }
    return (TryStageCountrySubstringFilterInput(*comparison.left) &&
            TryStageCountryStringLiteral(*comparison.right, literal)) ||
           (TryStageCountrySubstringFilterInput(*comparison.right) &&
            TryStageCountryStringLiteral(*comparison.left, literal));
}

bool TryStageCountryCodeFilter(const TableFilter &filter,
                               vector<string> &codes) {
    bool optional = false;
    const auto *unwrapped = StageCountryUnwrapOptional(filter, optional);
    if (!unwrapped || optional ||
        unwrapped->filter_type != TableFilterType::EXPRESSION_FILTER) {
        return false;
    }
    auto &expression_filter = unwrapped->Cast<ExpressionFilter>();
    if (!expression_filter.expr) {
        return false;
    }
    const auto &expression = *expression_filter.expr;
    vector<string> parsed;
    if (expression.GetExpressionClass() ==
        ExpressionClass::BOUND_OPERATOR) {
        auto &in = expression.Cast<BoundOperatorExpression>();
        if (in.GetExpressionType() != ExpressionType::COMPARE_IN ||
            in.children.size() < 2 ||
            !TryStageCountrySubstringFilterInput(*in.children[0])) {
            return false;
        }
        for (idx_t index = 1; index < in.children.size(); ++index) {
            string literal;
            if (!TryStageCountryStringLiteral(*in.children[index],
                                              literal)) {
                return false;
            }
            parsed.push_back(std::move(literal));
        }
    } else if (expression.GetExpressionClass() ==
               ExpressionClass::BOUND_CONJUNCTION) {
        auto &disjunction = expression.Cast<BoundConjunctionExpression>();
        if (disjunction.GetExpressionType() !=
                ExpressionType::CONJUNCTION_OR ||
            disjunction.children.empty()) {
            return false;
        }
        for (auto &child : disjunction.children) {
            string literal;
            if (!TryStageCountryCodeEquality(*child, literal)) {
                return false;
            }
            parsed.push_back(std::move(literal));
        }
    } else {
        string literal;
        if (!TryStageCountryCodeEquality(expression, literal)) {
            return false;
        }
        parsed.push_back(std::move(literal));
    }
    std::sort(parsed.begin(), parsed.end());
    if (parsed.empty() || parsed.size() > 32 ||
        std::adjacent_find(parsed.begin(), parsed.end()) != parsed.end()) {
        return false;
    }
    codes = std::move(parsed);
    return true;
}

bool IsStageCountryPositiveFilter(const TableFilter &filter,
                                  const LogicalType &type) {
    bool optional = false;
    const auto *unwrapped = StageCountryUnwrapOptional(filter, optional);
    if (!unwrapped || optional ||
        unwrapped->filter_type !=
            TableFilterType::CONSTANT_COMPARISON) {
        return false;
    }
    auto &comparison = unwrapped->Cast<ConstantFilter>();
    if (comparison.comparison_type !=
            ExpressionType::COMPARE_GREATERTHAN ||
        comparison.constant.IsNull()) {
        return false;
    }
    try {
        auto zero = comparison.constant.DefaultCastAs(type);
        return type.id() == LogicalTypeId::DECIMAL &&
               type.InternalType() == PhysicalType::INT64 &&
               zero.GetValueUnsafe<int64_t>() == 0;
    } catch (...) {
        return false;
    }
}

bool TryStageCountryScanFilters(const LogicalGet &get,
                                bool require_positive,
                                idx_t &phone_index,
                                idx_t &account_index,
                                vector<string> &codes, string &error) {
    bool saw_codes = false;
    bool saw_positive = false;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() || !entry.second) {
            error = "country-code scan filter column is unavailable";
            return false;
        }
        bool optional = false;
        StageCountryUnwrapOptional(*entry.second, optional);
        if (optional) {
            continue;
        }
        vector<string> parsed_codes;
        if (!saw_codes &&
            TryStageCountryCodeFilter(*entry.second, parsed_codes)) {
            if (NativeScanColumnType(get, scan_index.GetIndex()).id() !=
                LogicalTypeId::VARCHAR) {
                error = "country-code substring filter must use VARCHAR";
                return false;
            }
            phone_index = scan_index.GetIndex();
            codes = std::move(parsed_codes);
            saw_codes = true;
            continue;
        }
        const auto &type =
            NativeScanColumnType(get, scan_index.GetIndex());
        if (require_positive && !saw_positive &&
            IsStageCountryPositiveFilter(*entry.second, type)) {
            account_index = scan_index.GetIndex();
            saw_positive = true;
            continue;
        }
        error = "country-code scan contains an unsupported semantic filter: " +
                entry.second->DebugToString();
        return false;
    }
    if (!saw_codes || require_positive != saw_positive) {
        error = require_positive
                    ? "country-code AVG scan requires substring IN and account > 0 filters"
                    : "country-code outer scan requires one substring IN filter";
        return false;
    }
    return true;
}

bool TryStageCountrySubstringColumn(const Expression &expression,
                                    const LogicalOperator &source,
                                    const LogicalGet &get,
                                    idx_t &scan_index, string &error) {
    const auto *current = StripInternalGroupedKeyWrappers(&expression);
    if (!current || current->GetExpressionClass() !=
                        ExpressionClass::BOUND_FUNCTION) {
        error = "country-code projection requires substring(VARCHAR,1,2)";
        return false;
    }
    auto &function = current->Cast<BoundFunctionExpression>();
    double start = 0;
    double length = 0;
    if (!StringUtil::CIEquals(function.function.name, "substring") ||
        function.children.size() != 3 ||
        function.return_type.id() != LogicalTypeId::VARCHAR ||
        !TryExactNumericConstant(*function.children[1], start) ||
        !TryExactNumericConstant(*function.children[2], length) ||
        start != 1.0 || length != 2.0 ||
        !TryStageCountryColumn(*function.children[0], source, get,
                               scan_index, error) ||
        NativeScanColumnType(get, scan_index).id() !=
            LogicalTypeId::VARCHAR) {
        if (error.empty()) {
            error = "country-code projection requires direct VARCHAR substring start 1 length 2";
        }
        return false;
    }
    return true;
}

bool IsStageCountryProjectionReference(const Expression &expression,
                                       const LogicalProjection &projection,
                                       idx_t index) {
    const auto *current = StripInternalGroupedKeyWrappers(&expression);
    return current && current->GetExpressionClass() ==
                          ExpressionClass::BOUND_COLUMN_REF &&
           current->Cast<BoundColumnRefExpression>().depth == 0 &&
           current->Cast<BoundColumnRefExpression>().binding ==
               ColumnBinding(projection.table_index, index);
}

bool TryParseStageCountryAvgScalar(
    const LogicalOperator &source, StageCountryAntiAvgShape &shape,
    StageCountryAntiAvgRoles &roles, string &error) {
    shape.avg_source = &source;
    const LogicalOperator *current = &source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "country-code scalar AVG requires DuckDB scalar guard aggregate";
        return false;
    }
    shape.scalar_guard_aggregate = &current->Cast<LogicalAggregate>();
    if (!shape.scalar_guard_aggregate->groups.empty() ||
        shape.scalar_guard_aggregate->expressions.size() != 2) {
        error = "country-code scalar AVG guard must contain FIRST and COUNT";
        return false;
    }
    bool saw_first = false;
    bool saw_count = false;
    for (auto &expression : shape.scalar_guard_aggregate->expressions) {
        if (expression->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        auto &aggregate = expression->Cast<BoundAggregateExpression>();
        saw_first = saw_first ||
                    StringUtil::CIEquals(aggregate.function.name, "first");
        saw_count = saw_count ||
                    StringUtil::CIEquals(aggregate.function.name,
                                         "count_star");
    }
    if (!saw_first || !saw_count) {
        error = "country-code scalar AVG guard must contain FIRST and COUNT_STAR";
        return false;
    }
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "country-code scalar subquery requires one AVG aggregate";
        return false;
    }
    shape.avg_aggregate = &current->Cast<LogicalAggregate>();
    if (!shape.avg_aggregate->groups.empty() ||
        shape.avg_aggregate->expressions.size() != 1 ||
        shape.avg_aggregate->expressions[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "country-code scalar subquery must contain only AVG";
        return false;
    }
    auto &avg = shape.avg_aggregate->expressions[0]
                    ->Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(avg.function.name, "avg") ||
        avg.IsDistinct() || avg.filter || avg.order_bys ||
        avg.children.size() != 1) {
        error = "country-code scalar aggregate must be plain AVG(column)";
        return false;
    }
    shape.avg_input = current->children[0].get();
    shape.avg_get = FindStageUnaryBaseGet(*shape.avg_input, nullptr);
    if (!shape.avg_get ||
        !ValidateStageGroupedScan(*shape.avg_get, error) ||
        !TryStageCountryColumn(*avg.children[0], *shape.avg_input,
                               *shape.avg_get, roles.avg_account,
                               error)) {
        return false;
    }
    vector<string> avg_codes;
    idx_t filter_account = 0;
    if (!TryStageCountryScanFilters(
            *shape.avg_get, true, roles.avg_phone, filter_account,
            avg_codes, error) ||
        filter_account != roles.avg_account) {
        if (error.empty()) {
            error = "country-code AVG filter must reference the AVG account column";
        }
        return false;
    }
    roles.codes = std::move(avg_codes);
    return true;
}

const LogicalOperator *StageCountryPeelProjections(
    const LogicalOperator *source) {
    while (source &&
           source->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           source->children.size() == 1) {
        source = source->children[0].get();
    }
    return source;
}

bool TryParseStageCountryOrdersCorrelation(
    const LogicalOperator &source, StageCountryAntiAvgShape &shape,
    StageCountryAntiAvgRoles &roles, string &error) {
    shape.orders_source = &source;
    const auto *current = StageCountryPeelProjections(&source);
    if (!current || current->type !=
                        LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "country-code ANTI build requires orders joined to one delimiter";
        return false;
    }
    shape.orders_delim_join = &current->Cast<LogicalComparisonJoin>();
    if (shape.orders_delim_join->join_type != JoinType::INNER ||
        shape.orders_delim_join->predicate ||
        shape.orders_delim_join->conditions.size() != 1 ||
        shape.orders_delim_join->conditions[0].comparison !=
            ExpressionType::COMPARE_EQUAL) {
        error = "country-code orders delimiter join must be one equality";
        return false;
    }
    const LogicalOperator *orders_side = nullptr;
    for (idx_t side = 0; side < 2; ++side) {
        const auto *peeled = StageCountryPeelProjections(
            current->children[side].get());
        if (peeled && peeled->type ==
                          LogicalOperatorType::LOGICAL_DELIM_GET) {
            continue;
        }
        auto get = FindStageUnaryBaseGet(*current->children[side], nullptr);
        if (!get || shape.orders_get) {
            error = "country-code orders correlation must contain one base scan and one delimiter";
            return false;
        }
        shape.orders_get = get;
        orders_side = current->children[side].get();
    }
    if (!shape.orders_get || !orders_side ||
        !ValidateStageGroupedScan(*shape.orders_get, error)) {
        return false;
    }
    shape.orders_scan_source = orders_side;
    for (auto &entry : shape.orders_get->table_filters.filters) {
        bool optional = false;
        StageCountryUnwrapOptional(*entry.second, optional);
        if (!optional) {
            error = "country-code orders ANTI build cannot contain semantic filters";
            return false;
        }
    }
    auto &condition = shape.orders_delim_join->conditions[0];
    bool orders_on_left = TryStageCountryColumn(
        *condition.left, *orders_side, *shape.orders_get,
        roles.orders_key, error);
    if (!orders_on_left) {
        error.clear();
        if (!TryStageCountryColumn(
            *condition.right, *orders_side, *shape.orders_get,
            roles.orders_key, error)) {
            error = "country-code orders delimiter equality does not expose its base key";
            return false;
        }
    }
    const auto *delimiter_expression = StripInternalGroupedKeyWrappers(
        orders_on_left ? condition.right.get() : condition.left.get());
    if (!delimiter_expression ||
        delimiter_expression->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        delimiter_expression->Cast<BoundColumnRefExpression>().depth != 0) {
        error = "country-code orders correlation delimiter key is not direct";
        return false;
    }
    return true;
}

bool TryParseStageCountryAntiAvg(const LogicalOperator &root,
                                 StageCountryAntiAvgShape &shape,
                                 StageCountryAntiAvgRoles &roles,
                                 string &error) {
    const LogicalOperator *current = &root;
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        error = "country-code ANTI AVG requires a unary ORDER_BY root";
        return false;
    }
    shape.order = &current->Cast<LogicalOrder>();
    current = current->children[0].get();
    if (current->type != LogicalOperatorType::LOGICAL_PROJECTION ||
        current->children.size() != 1) {
        error = "country-code ANTI AVG requires a public projection";
        return false;
    }
    shape.public_projection = &current->Cast<LogicalProjection>();
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "country-code ANTI AVG requires one grouped aggregate";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    if (shape.aggregate->groups.size() != 1 ||
        shape.aggregate->expressions.size() != 2) {
        error = "country-code ANTI AVG requires one group, COUNT_STAR, and SUM";
        return false;
    }
    current = current->children[0].get();
    if (current->type != LogicalOperatorType::LOGICAL_PROJECTION ||
        current->children.size() != 1 || current->expressions.size() != 2) {
        error = "country-code grouped input must project substring code and account";
        return false;
    }
    shape.group_input_projection = &current->Cast<LogicalProjection>();
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if ((current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
         current->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
        current->children.size() != 2) {
        error = "country-code grouped input requires RIGHT_ANTI correlation";
        return false;
    }
    shape.anti_join = &current->Cast<LogicalComparisonJoin>();
    if (shape.anti_join->join_type != JoinType::RIGHT_ANTI ||
        shape.anti_join->predicate ||
        shape.anti_join->conditions.size() != 1 ||
        shape.anti_join->conditions[0].comparison !=
            ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
        !shape.anti_join->delim_flipped ||
        shape.anti_join->duplicate_eliminated_columns.size() != 1 ||
        !shape.anti_join->left_projection_map.empty() ||
        shape.anti_join->right_projection_map !=
            vector<idx_t>({0, 1})) {
        error = "country-code correlation must be one RIGHT_ANTI NOT DISTINCT equality";
        return false;
    }
    if (!TryParseStageCountryOrdersCorrelation(
            *current->children[0], shape, roles, error)) {
        return false;
    }
    shape.customer_source = current->children[1].get();
    const auto *scalar = StageCountryPeelProjections(shape.customer_source);
    if (!scalar || scalar->type !=
                       LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        scalar->children.size() != 2) {
        error = "country-code outer customer requires a scalar AVG comparison join";
        return false;
    }
    shape.scalar_join = &scalar->Cast<LogicalComparisonJoin>();
    if (shape.scalar_join->join_type != JoinType::INNER ||
        shape.scalar_join->predicate ||
        shape.scalar_join->conditions.size() != 1) {
        error = "country-code scalar AVG join must contain one comparison";
        return false;
    }
    idx_t customer_side = 0;
    const LogicalGet *customer_get = FindStageUnaryBaseGet(
        *scalar->children[0], nullptr);
    if (!customer_get) {
        customer_side = 1;
        customer_get = FindStageUnaryBaseGet(
            *scalar->children[1], nullptr);
    }
    if (!customer_get ||
        FindStageUnaryBaseGet(*scalar->children[1 - customer_side],
                              nullptr)) {
        error = "country-code scalar AVG join requires one customer scan and one scalar subtree";
        return false;
    }
    shape.customer_get = customer_get;
    const auto *customer_scan_source =
        scalar->children[customer_side].get();
    shape.customer_scan_source = customer_scan_source;
    if (!ValidateStageGroupedScan(*shape.customer_get, error)) {
        return false;
    }
    auto &scalar_condition = shape.scalar_join->conditions[0];
    bool customer_on_left = TryStageCountryColumn(
        *scalar_condition.left, *customer_scan_source,
        *shape.customer_get, roles.customer_account, error);
    if (!customer_on_left) {
        error.clear();
        if (!TryStageCountryColumn(
                *scalar_condition.right, *customer_scan_source,
                *shape.customer_get, roles.customer_account, error)) {
            error = "country-code scalar comparison must reference a direct customer account column";
            return false;
        }
    }
    if ((customer_on_left && scalar_condition.comparison !=
                                 ExpressionType::COMPARE_GREATERTHAN) ||
        (!customer_on_left && scalar_condition.comparison !=
                                  ExpressionType::COMPARE_LESSTHAN)) {
        error = "country-code scalar comparison must be account > AVG";
        return false;
    }
    if (!TryParseStageCountryAvgScalar(
            *scalar->children[1 - customer_side], shape, roles,
            error)) {
        return false;
    }
    idx_t outer_filter_account = 0;
    vector<string> outer_codes;
    if (!TryStageCountryScanFilters(
            *shape.customer_get, false, roles.customer_phone,
            outer_filter_account, outer_codes, error) ||
        outer_codes != roles.codes) {
        if (error.empty()) {
            error = "country-code outer and AVG scans must use the same bound code set";
        }
        return false;
    }

    auto &anti_condition = shape.anti_join->conditions[0];
    const auto try_orders_output = [&](const Expression &expression) {
        const auto *resolved = ResolveStageSemiUnaryExpression(
            expression, *shape.orders_source,
            *shape.orders_delim_join, error);
        const auto *direct = resolved
                                 ? StripInternalGroupedKeyWrappers(resolved)
                                 : nullptr;
        return direct && direct->GetExpressionClass() ==
                             ExpressionClass::BOUND_COLUMN_REF &&
               direct->Cast<BoundColumnRefExpression>().depth == 0;
    };
    bool anti_normal = try_orders_output(*anti_condition.left);
    if (!anti_normal) {
        error.clear();
        anti_normal = try_orders_output(*anti_condition.right);
    }
    const Expression &customer_key_expression =
        anti_normal ? *anti_condition.right : *anti_condition.left;
    if (!anti_normal) {
        error = "country-code RIGHT_ANTI left output is not the delimiter correlation key";
        return false;
    }
    if (!TryStageCountryColumn(
            customer_key_expression, *shape.customer_scan_source,
            *shape.customer_get, roles.customer_key, error)) {
        error = "country-code RIGHT_ANTI right output is not a direct customer key: " +
                error;
        return false;
    }
    idx_t duplicate_key = 0;
    if (!TryStageCountryColumn(
            *shape.anti_join->duplicate_eliminated_columns[0],
            *shape.customer_scan_source, *shape.customer_get,
            duplicate_key, error) ||
        duplicate_key != roles.customer_key) {
        error = "country-code RIGHT_ANTI duplicate-eliminated key must be the direct customer key";
        return false;
    }
    const auto &customer_key_type = NativeScanColumnType(
        *shape.customer_get, roles.customer_key);
    if (customer_key_type != NativeScanColumnType(
                                 *shape.orders_get, roles.orders_key) ||
        (customer_key_type.id() != LogicalTypeId::INTEGER &&
         customer_key_type.id() != LogicalTypeId::BIGINT)) {
        error = "country-code ANTI keys must be matching INTEGER or BIGINT columns";
        return false;
    }

    idx_t projected_phone = 0;
    idx_t projected_account = 0;
    if (!TryStageCountrySubstringColumn(
            *shape.group_input_projection->expressions[0],
            *shape.customer_scan_source,
            *shape.customer_get, projected_phone, error) ||
        projected_phone != roles.customer_phone ||
        !TryStageCountryColumn(
            *shape.group_input_projection->expressions[1],
            *shape.customer_scan_source,
            *shape.customer_get, projected_account, error) ||
        projected_account != roles.customer_account ||
        !IsStageCountryProjectionReference(
            *shape.aggregate->groups[0],
            *shape.group_input_projection, 0)) {
        if (error.empty()) {
            error = "country-code group input projection does not match its filtered customer columns";
        }
        return false;
    }
    auto &count_expression = *shape.aggregate->expressions[0];
    auto &sum_expression = *shape.aggregate->expressions[1];
    if (count_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE ||
        sum_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        error = "country-code grouped outputs must be bound aggregates";
        return false;
    }
    auto &count = count_expression.Cast<BoundAggregateExpression>();
    auto &sum = sum_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(count.function.name, "count_star") ||
        count.IsDistinct() || count.filter || count.order_bys ||
        !count.children.empty() ||
        (!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        !IsStageCountryProjectionReference(
            *sum.children[0], *shape.group_input_projection, 1)) {
        error = "country-code grouped outputs must be COUNT_STAR and plain SUM(account)";
        return false;
    }
    roles.account_type = NativeScanColumnType(
        *shape.customer_get, roles.customer_account);
    roles.sum_type = sum.return_type;
    if (roles.account_type.id() != LogicalTypeId::DECIMAL ||
        roles.account_type.InternalType() != PhysicalType::INT64 ||
        NativeScanColumnType(*shape.avg_get, roles.avg_account) !=
            roles.account_type ||
        roles.sum_type.id() != LogicalTypeId::DECIMAL ||
        roles.sum_type.InternalType() != PhysicalType::INT128 ||
        DecimalType::GetScale(roles.sum_type) !=
            DecimalType::GetScale(roles.account_type)) {
        error = "country-code account must be matching INT64 DECIMAL with INT128 SUM";
        return false;
    }
    roles.decimal_divisor = 1.0;
    for (idx_t index = 0;
         index < DecimalType::GetScale(roles.account_type); ++index) {
        roles.decimal_divisor *= 10.0;
    }

    for (auto &expression : shape.public_projection->expressions) {
        idx_t source = 0;
        if (!TryResolveStageAggregateOutput(
                *expression, *shape.public_projection->children[0],
                *shape.aggregate, source, error)) {
            return false;
        }
        roles.public_output_sources.push_back(source);
        roles.public_output_types.push_back(expression->return_type);
    }
    auto sorted_sources = roles.public_output_sources;
    std::sort(sorted_sources.begin(), sorted_sources.end());
    if (sorted_sources != vector<idx_t>({0, 1, 2}) ||
        roles.public_output_types.size() != 3) {
        error = "country-code public output must contain group, count, and sum exactly once";
        return false;
    }
    const vector<LogicalType> expected_types {
        LogicalType::VARCHAR, LogicalType::BIGINT, roles.sum_type};
    for (idx_t output = 0; output < roles.public_output_sources.size();
         ++output) {
        if (roles.public_output_types[output] !=
            expected_types[roles.public_output_sources[output]]) {
            error = "country-code public output type differs from its grouped source";
            return false;
        }
    }
    if (shape.order->orders.size() != 1 ||
        shape.order->orders[0].type != OrderType::ASCENDING) {
        error = "country-code result requires one ascending group order";
        return false;
    }
    idx_t order_source = 0;
    if (!TryResolveStageAggregateOutput(
            *shape.order->orders[0].expression,
            *shape.order->children[0], *shape.aggregate,
            order_source, error) ||
        order_source != 0) {
        error = "country-code ORDER_BY must reference its substring group";
        return false;
    }
    roles.order_nulls_first =
        shape.order->orders[0].null_order ==
        OrderByNullType::NULLS_FIRST;
    return true;
}

unique_ptr<NativePlan> BuildStageCountryAntiAvgPlan(
    const StageCountryAntiAvgShape &shape,
    const StageCountryAntiAvgRoles &roles, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;
    plan->stage_requires_batch_bool_selection = true;

    vector<NativeTypedSlot> slots;
    NativeSlotId next_slot = 0;
    const auto add_slot = [&](const NativeStageSlotType &type) {
        const auto slot = next_slot++;
        slots.emplace_back(slot, type);
        return slot;
    };
    const auto string_type = StageMultiJoinSlotType(
        LogicalType::VARCHAR, true);
    const auto account_type = StageMultiJoinSlotType(
        roles.account_type, true);
    const auto key_type = StageMultiJoinSlotType(
        NativeScanColumnType(*shape.customer_get, roles.customer_key),
        true);

    const auto avg_phone = add_slot(string_type);
    const auto avg_account = add_slot(account_type);
    const auto avg_code = add_slot(string_type);
    vector<NativeSlotId> avg_matches;
    for (idx_t index = 0; index < roles.codes.size(); ++index) {
        avg_matches.push_back(add_slot(NativeStageSlotType(
            NativeStageLogicalType::BOOLEAN,
            NativeStagePhysicalType::BOOL, true)));
    }
    const auto avg_predicate = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BOOLEAN,
        NativeStagePhysicalType::BOOL, true));
    const auto avg_result = add_slot(NativeStageSlotType(
        NativeStageLogicalType::DOUBLE,
        NativeStagePhysicalType::FLOAT64, true));

    const auto customer_phone = add_slot(string_type);
    const auto customer_account = add_slot(account_type);
    const auto customer_key = add_slot(key_type);
    const auto customer_code = add_slot(string_type);
    vector<NativeSlotId> customer_matches;
    for (idx_t index = 0; index < roles.codes.size(); ++index) {
        customer_matches.push_back(add_slot(NativeStageSlotType(
            NativeStageLogicalType::BOOLEAN,
            NativeStagePhysicalType::BOOL, true)));
    }
    const auto customer_code_predicate = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BOOLEAN,
        NativeStagePhysicalType::BOOL, true));
    const auto broadcast_avg = add_slot(NativeStageSlotType(
        NativeStageLogicalType::DOUBLE,
        NativeStagePhysicalType::FLOAT64, true));
    const auto account_above_avg = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BOOLEAN,
        NativeStagePhysicalType::BOOL, true));
    const auto orders_key = add_slot(StageMultiJoinSlotType(
        NativeScanColumnType(*shape.orders_get, roles.orders_key), true));
    const auto anti_code = add_slot(string_type);
    const auto anti_account = add_slot(account_type);
    const auto group_id = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, false));
    const auto count_result = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, false));
    const auto sum_result = add_slot(StageGroupedSemiResultSlotType(
        roles.sum_type));
    const auto selected_group = add_slot(NativeStageSlotType(
        NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, false));

    NativeStageEvaluateRuntimeSpec avg_evaluate;
    NativeStageEvaluateRuntimeSpec customer_evaluate;
    NativeStageEvaluateRuntimeSpec threshold_evaluate;
    const auto make_transform = [](NativeSlotId input,
                                   NativeSlotId output) {
        NativeStageStringTransformRuntimeSpec transform;
        transform.input_slot = input;
        transform.output_slot = output;
        transform.transform.kind =
            TQEX_STRING_TRANSFORM_UTF8_SUBSTRING;
        transform.transform.start = 1;
        transform.transform.length = 2;
        transform.transform.max_output_payload_bytes =
            64LL * 1024LL * 1024LL;
        transform.transform.max_temporary_payload_bytes =
            1024LL * 1024LL * 1024LL;
        return transform;
    };
    avg_evaluate.string_transforms.push_back(
        make_transform(avg_phone, avg_code));
    for (idx_t index = 0; index < roles.codes.size(); ++index) {
        avg_evaluate.string_bools.push_back(MakeStageStringBool(
            avg_code, avg_matches[index], TQEX_STRING_PREDICATE_EQ,
            roles.codes[index]));
        avg_evaluate.expression_input_slots.push_back(avg_matches[index]);
    }
    avg_evaluate.expression_input_slots.push_back(avg_account);
    auto &avg_instructions = avg_evaluate.expression_instructions;
    AddStageExpressionColumn(avg_instructions, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    for (idx_t index = 1; index < avg_matches.size(); ++index) {
        AddStageExpressionColumn(avg_instructions,
                                 NumericCast<int32_t>(index),
                                 TQEX_EXPRESSION_SCALAR_BOOL);
        AddStageExpressionOp(avg_instructions,
                             TQEX_EXPRESSION_OPCODE_OR,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    }
    AddStageExpressionColumn(
        avg_instructions, NumericCast<int32_t>(avg_matches.size()),
        TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionConstant(avg_instructions,
                               TQEX_EXPRESSION_SCALAR_INT64, 0);
    AddStageExpressionOp(avg_instructions,
                         TQEX_EXPRESSION_OPCODE_GREATER_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(avg_instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(avg_evaluate, avg_predicate, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    avg_evaluate.predicate_slot = avg_predicate;
    avg_evaluate.intersect_selection = true;

    customer_evaluate.string_transforms.push_back(
        make_transform(customer_phone, customer_code));
    for (idx_t index = 0; index < roles.codes.size(); ++index) {
        customer_evaluate.string_bools.push_back(MakeStageStringBool(
            customer_code, customer_matches[index],
            TQEX_STRING_PREDICATE_EQ, roles.codes[index]));
        customer_evaluate.expression_input_slots.push_back(
            customer_matches[index]);
    }
    auto &customer_instructions =
        customer_evaluate.expression_instructions;
    AddStageExpressionColumn(customer_instructions, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    for (idx_t index = 1; index < customer_matches.size(); ++index) {
        AddStageExpressionColumn(customer_instructions,
                                 NumericCast<int32_t>(index),
                                 TQEX_EXPRESSION_SCALAR_BOOL);
        AddStageExpressionOp(customer_instructions,
                             TQEX_EXPRESSION_OPCODE_OR,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    }
    AddStageExpressionOutput(customer_evaluate,
                             customer_code_predicate, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    customer_evaluate.predicate_slot = customer_code_predicate;
    customer_evaluate.intersect_selection = true;

    threshold_evaluate.expression_input_slots = {customer_account,
                                                 broadcast_avg};
    auto &threshold_instructions =
        threshold_evaluate.expression_instructions;
    AddStageExpressionColumn(threshold_instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionOp(threshold_instructions,
                         TQEX_EXPRESSION_OPCODE_CAST,
                         TQEX_EXPRESSION_SCALAR_FLOAT64);
    AddStageExpressionDoubleConstant(threshold_instructions,
                                     roles.decimal_divisor);
    AddStageExpressionOp(threshold_instructions,
                         TQEX_EXPRESSION_OPCODE_DIVIDE,
                         TQEX_EXPRESSION_SCALAR_FLOAT64);
    AddStageExpressionColumn(threshold_instructions, 1,
                             TQEX_EXPRESSION_SCALAR_FLOAT64);
    AddStageExpressionOp(threshold_instructions,
                         TQEX_EXPRESSION_OPCODE_GREATER_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(threshold_evaluate, account_above_avg, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    threshold_evaluate.predicate_slot = account_above_avg;
    threshold_evaluate.intersect_selection = true;

    vector<NativeScanStageSpec> scans;
    const vector<NativeSlotId> avg_scan_slots {avg_phone, avg_account};
    const vector<NativeSlotId> customer_scan_slots {
        customer_phone, customer_account, customer_key};
    scans.emplace_back(0, avg_scan_slots, 262144,
                       64ULL * 1024ULL * 1024ULL);
    scans.emplace_back(1, customer_scan_slots, 262144,
                       64ULL * 1024ULL * 1024ULL);
    scans.emplace_back(2, vector<NativeSlotId> {orders_key}, 262144,
                       64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluations;
    vector<NativeSlotId> avg_outputs {avg_code};
    avg_outputs.insert(avg_outputs.end(), avg_matches.begin(),
                       avg_matches.end());
    avg_outputs.push_back(avg_predicate);
    evaluations.emplace_back(
        avg_scan_slots, avg_outputs, avg_predicate, true,
        NumericCast<uint32_t>(1 + roles.codes.size() +
                              avg_instructions.size()));
    vector<NativeSlotId> customer_outputs {customer_code};
    customer_outputs.insert(customer_outputs.end(),
                            customer_matches.begin(),
                            customer_matches.end());
    customer_outputs.push_back(customer_code_predicate);
    evaluations.emplace_back(
        customer_scan_slots, customer_outputs,
        customer_code_predicate, true,
        NumericCast<uint32_t>(1 + roles.codes.size() +
                              customer_instructions.size()));
    evaluations.emplace_back(
        vector<NativeSlotId> {customer_account, broadcast_avg},
        vector<NativeSlotId> {account_above_avg}, account_above_avg,
        true,
        NumericCast<uint32_t>(threshold_instructions.size()));

    constexpr NativeStateId AVG_STATE = 0;
    constexpr NativeStateId ANTI_STATE = 1;
    constexpr NativeStateId GROUP_STATE = 2;
    constexpr NativeStateId AGGREGATE_STATE = 3;
    vector<NativeGlobalAggregateStageSpec> globals;
    globals.emplace_back(NativeStageAggregateKind::AVG, avg_account,
                         avg_result, roles.decimal_divisor, AVG_STATE);
    vector<NativeScalarBroadcastStageSpec> broadcasts;
    broadcasts.emplace_back(AVG_STATE, broadcast_avg);
    vector<NativeHashBuildStageSpec> builds;
    builds.emplace_back(ANTI_STATE, NativeStageJoinKind::ANTI, true,
                        vector<NativeSlotId> {orders_key},
                        vector<NativeSlotId> {}, 262144,
                        10ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probes;
    probes.emplace_back(
        ANTI_STATE, vector<NativeSlotId> {customer_key},
        vector<NativeSlotId> {customer_code, customer_account},
        vector<NativeSlotId> {},
        vector<NativeSlotId> {anti_code, anti_account});
    vector<NativeGroupEncodeStageSpec> groups;
    groups.emplace_back(GROUP_STATE, vector<NativeSlotId> {anti_code},
                        group_id, NumericCast<uint64_t>(roles.codes.size()));
    vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        AGGREGATE_STATE, GROUP_STATE, group_id,
        vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(
                NativeStageAggregateKind::COUNT_STAR,
                NATIVE_STAGE_INVALID_ID, count_result),
            NativeStageAggregateSpec(NativeStageAggregateKind::SUM,
                                     anti_account, sum_result)});
    vector<NativeFinalOrderStageSpec> orders;
    orders.emplace_back(
        vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            anti_code, false, roles.order_nulls_first)},
        selected_group, -1, 0, true);
    vector<NativeSlotId> final_inputs;
    vector<NativeSlotId> public_outputs;
    for (auto source : roles.public_output_sources) {
        final_inputs.push_back(source == 0
                                   ? anti_code
                                   : source == 1 ? count_result
                                                 : sum_result);
        public_outputs.push_back(add_slot(
            source == 0
                ? string_type
                : source == 1
                      ? NativeStageSlotType(
                            NativeStageLogicalType::BIGINT,
                            NativeStagePhysicalType::INT64, false)
                      : StageGroupedSemiResultSlotType(roles.sum_type)));
    }
    vector<NativeFinalProjectStageSpec> projects;
    projects.emplace_back(selected_group, final_inputs,
                          public_outputs);

    enum StageCountryStage : NativeStageId {
        AVG_SCAN = 0,
        AVG_EVALUATE = 1,
        AVG_GLOBAL = 2,
        CUSTOMER_SCAN = 3,
        CUSTOMER_EVALUATE = 4,
        CUSTOMER_BROADCAST = 5,
        CUSTOMER_THRESHOLD = 6,
        ORDERS_SCAN = 7,
        ORDERS_BUILD = 8,
        ORDERS_ANTI = 9,
        COUNTRY_GROUP = 10,
        COUNTRY_UPDATE = 11,
        COUNTRY_ORDER = 12,
        COUNTRY_PROJECT = 13,
    };
    avg_evaluate.stage_id = AVG_EVALUATE;
    customer_evaluate.stage_id = CUSTOMER_EVALUATE;
    threshold_evaluate.stage_id = CUSTOMER_THRESHOLD;
    vector<NativeStageNode> nodes;
    nodes.emplace_back(AVG_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, avg_scan_slots, 0);
    nodes.emplace_back(AVG_EVALUATE, NativeStageKind::EVALUATE,
                       vector<NativeStageId> {AVG_SCAN},
                       vector<NativeStateId> {}, avg_scan_slots,
                       avg_outputs, 0);
    nodes.emplace_back(AVG_GLOBAL, NativeStageKind::GLOBAL_AGGREGATE,
                       vector<NativeStageId> {AVG_EVALUATE},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {avg_account},
                       vector<NativeSlotId> {avg_result}, 0);
    nodes.emplace_back(CUSTOMER_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, customer_scan_slots, 1);
    nodes.emplace_back(CUSTOMER_EVALUATE, NativeStageKind::EVALUATE,
                       vector<NativeStageId> {CUSTOMER_SCAN},
                       vector<NativeStateId> {}, customer_scan_slots,
                       customer_outputs, 1);
    nodes.emplace_back(CUSTOMER_BROADCAST,
                       NativeStageKind::SCALAR_BROADCAST,
                       vector<NativeStageId> {CUSTOMER_EVALUATE},
                       vector<NativeStateId> {AVG_STATE},
                       vector<NativeSlotId> {},
                       vector<NativeSlotId> {broadcast_avg}, 0);
    nodes.emplace_back(CUSTOMER_THRESHOLD, NativeStageKind::EVALUATE,
                       vector<NativeStageId> {CUSTOMER_BROADCAST},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {customer_account,
                                             broadcast_avg},
                       vector<NativeSlotId> {account_above_avg}, 2);
    nodes.emplace_back(ORDERS_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {},
                       vector<NativeSlotId> {orders_key}, 2);
    nodes.emplace_back(ORDERS_BUILD, NativeStageKind::HASH_BUILD,
                       vector<NativeStageId> {ORDERS_SCAN},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {orders_key},
                       vector<NativeSlotId> {}, 0);
    nodes.emplace_back(
        ORDERS_ANTI, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {CUSTOMER_THRESHOLD},
        vector<NativeStateId> {ANTI_STATE},
        vector<NativeSlotId> {customer_key, customer_code,
                              customer_account},
        vector<NativeSlotId> {anti_code, anti_account}, 0);
    nodes.emplace_back(COUNTRY_GROUP, NativeStageKind::GROUP_ENCODE,
                       vector<NativeStageId> {ORDERS_ANTI},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {anti_code},
                       vector<NativeSlotId> {group_id}, 0);
    nodes.emplace_back(COUNTRY_UPDATE, NativeStageKind::GROUP_UPDATE,
                       vector<NativeStageId> {COUNTRY_GROUP},
                       vector<NativeStateId> {GROUP_STATE},
                       vector<NativeSlotId> {group_id, anti_account},
                       vector<NativeSlotId> {count_result, sum_result}, 0);
    nodes.emplace_back(COUNTRY_ORDER, NativeStageKind::FINAL_ORDER,
                       vector<NativeStageId> {COUNTRY_UPDATE},
                       vector<NativeStateId> {GROUP_STATE,
                                              AGGREGATE_STATE},
                       vector<NativeSlotId> {anti_code},
                       vector<NativeSlotId> {selected_group}, 0);
    auto project_inputs = vector<NativeSlotId> {selected_group};
    project_inputs.insert(project_inputs.end(), final_inputs.begin(),
                          final_inputs.end());
    nodes.emplace_back(COUNTRY_PROJECT, NativeStageKind::FINAL_PROJECT,
                       vector<NativeStageId> {COUNTRY_ORDER},
                       vector<NativeStateId> {}, project_inputs,
                       public_outputs, 0);

    NativeStageGraphBudget budget(
        32, 128, 16, 262144,
        64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL,
        NumericCast<uint64_t>(roles.codes.size()),
        NumericCast<uint64_t>(roles.codes.size()),
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scans),
        std::move(evaluations), std::move(builds), std::move(probes),
        std::move(groups), std::move(updates),
        vector<NativeGroupLookupStageSpec> {}, std::move(globals),
        std::move(orders), std::move(projects), COUNTRY_PROJECT,
        std::move(budget), std::move(broadcasts));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "country-code ANTI AVG stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " +
                     std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec avg_scan_runtime;
    avg_scan_runtime.stage_id = AVG_SCAN;
    avg_scan_runtime.scan = CopyStageGroupedScan(*shape.avg_get);
    avg_scan_runtime.output_slots = avg_scan_slots;
    avg_scan_runtime.output_sources = {roles.avg_phone,
                                       roles.avg_account};
    plan->stage_scan_runtime_specs.push_back(
        std::move(avg_scan_runtime));
    NativeStageScanRuntimeSpec customer_scan_runtime;
    customer_scan_runtime.stage_id = CUSTOMER_SCAN;
    customer_scan_runtime.scan =
        CopyStageGroupedScan(*shape.customer_get);
    customer_scan_runtime.output_slots = customer_scan_slots;
    customer_scan_runtime.output_sources = {
        roles.customer_phone, roles.customer_account,
        roles.customer_key};
    plan->stage_scan_runtime_specs.push_back(
        std::move(customer_scan_runtime));
    NativeStageScanRuntimeSpec orders_scan_runtime;
    orders_scan_runtime.stage_id = ORDERS_SCAN;
    orders_scan_runtime.scan = CopyStageGroupedScan(*shape.orders_get);
    orders_scan_runtime.output_slots = {orders_key};
    orders_scan_runtime.output_sources = {roles.orders_key};
    plan->stage_scan_runtime_specs.push_back(
        std::move(orders_scan_runtime));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(avg_evaluate));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(customer_evaluate));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(threshold_evaluate));
    plan->stage_graph = std::move(graph);
    return plan;
}

} // namespace

bool IsStageCountryAntiAvgCandidate(const LogicalOperator &root) {
    const LogicalOperator *current = &root;
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        return false;
    }
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1 ||
        current->Cast<LogicalAggregate>().groups.size() != 1 ||
        current->Cast<LogicalAggregate>().expressions.size() != 2) {
        return false;
    }
    std::function<bool(const LogicalOperator &)> contains_right_anti;
    contains_right_anti = [&](const LogicalOperator &node) {
        if ((node.type ==
                 LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
             node.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
            node.Cast<LogicalComparisonJoin>().join_type ==
                JoinType::RIGHT_ANTI) {
            return true;
        }
        for (auto &child : node.children) {
            if (contains_right_anti(*child)) {
                return true;
            }
        }
        return false;
    };
    return contains_right_anti(*current->children[0]);
}

NativePlanCandidate LowerStageCountryAntiAvg(
    const LogicalOperator &root) {
    StageCountryAntiAvgShape shape;
    StageCountryAntiAvgRoles roles;
    string error;
    if (!TryParseStageCountryAntiAvg(root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/AGGREGATE/RIGHT_ANTI/SCALAR_AVG");
    }
    auto plan = BuildStageCountryAntiAvgPlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "ORDER_BY/AGGREGATE/RIGHT_ANTI/SCALAR_AVG/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless country-code scalar AVG and bounded ANTI aggregation lowered to a validated native stage graph",
        "ORDER_BY/AGGREGATE/RIGHT_ANTI/SCALAR_AVG/stage_graph");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
