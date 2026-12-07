// SPDX-License-Identifier: Apache-2.0
// Shared planner constants, diagnostics, type mappers, wrapper strippers, scan metadata, and stage-expression helpers.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

int64_t NativeGroupedMaxGroups() {
    constexpr int64_t kDefault = 268435456;
    constexpr int64_t kMaximum = 268435456;
    const auto *raw = std::getenv("TQEX_NATIVE_GROUPED_MAX_GROUPS");
    if (!raw || !*raw) {
        return kDefault;
    }
    char *end = nullptr;
    errno = 0;
    const auto parsed = std::strtoll(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || parsed <= 0) {
        return kDefault;
    }
    return std::min<int64_t>(parsed, kMaximum);
}

NativePlanCandidate Unsupported(const LogicalOperator &plan, const string &message) {
    NativePlanCandidate result;
    result.decision = TqexSupportDecision(false, TqexSupportCode::UNSUPPORTED_LOGICAL_OPERATOR,
                                          message, LogicalOperatorToString(plan.type));
    return result;
}

NativePlanCandidate UnsupportedExpression(const LogicalOperator &plan, const string &message,
                                          const string &plan_path) {
    NativePlanCandidate result;
    result.decision = TqexSupportDecision(
        false, TqexSupportCode::UNSUPPORTED_EXPRESSION, message,
        plan_path.empty() ? LogicalOperatorToString(plan.type) : plan_path);
    return result;
}

NativePlanCandidate GroupedNotWired(const string &message) {
    NativePlanCandidate result;
    result.decision = TqexSupportDecision(
        false, TqexSupportCode::EXECUTION_NOT_WIRED, message,
        "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET");
    return result;
}

bool TryMapAggregateScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        scalar_type = TQEX_AGGREGATE_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
        return true;
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() != PhysicalType::INT64) {
            return false;
        }
        scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
        return true;
    case LogicalTypeId::FLOAT:
        scalar_type = TQEX_AGGREGATE_SCALAR_FLOAT32;
        return true;
    case LogicalTypeId::DOUBLE:
        scalar_type = TQEX_AGGREGATE_SCALAR_FLOAT64;
        return true;
    default:
        return false;
    }
}

bool TryMapGroupedKeyScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
        scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
        scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
        return true;
    default:
        return false;
    }
}

bool TryMapEncodedGroupKeyScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        scalar_type = TQEX_GROUP_KEY_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        scalar_type = TQEX_GROUP_KEY_SCALAR_INT64;
        return true;
    case LogicalTypeId::VARCHAR:
        scalar_type = TQEX_GROUP_KEY_SCALAR_STRING;
        return true;
    default:
        return false;
    }
}

bool TryMapLinearAggregateScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
        scalar_type = TQEX_LINEAR_AGGREGATE_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
        scalar_type = TQEX_LINEAR_AGGREGATE_SCALAR_INT64;
        return true;
    default:
        return false;
    }
}

bool TryValidateCanonicalGroupingSet(const LogicalAggregate &aggregate,
                                     string &error) {
    if (!aggregate.grouping_functions.empty()) {
        error = "native grouped execution requires no GROUPING functions";
        return false;
    }
    if (aggregate.grouping_sets.size() != 1 ||
        aggregate.grouping_sets[0].size() != aggregate.groups.size()) {
        error = "native grouped execution requires exactly one canonical grouping set";
        return false;
    }
    const auto &grouping_set = aggregate.grouping_sets[0];
    for (idx_t group_index = 0; group_index < aggregate.groups.size();
         group_index++) {
        if (grouping_set.find(group_index) == grouping_set.end()) {
            error = "native grouped execution requires exactly one canonical grouping set";
            return false;
        }
    }
    return true;
}

bool IsSignedFixedWidthInteger(const LogicalType &type) {
    return type.id() == LogicalTypeId::TINYINT ||
           type.id() == LogicalTypeId::SMALLINT ||
           type.id() == LogicalTypeId::INTEGER ||
           type.id() == LogicalTypeId::BIGINT;
}

bool TryGetExactSignedIntegerConstant(const BoundConstantExpression &constant,
                                      int64_t &value) {
    if (constant.value.IsNull() ||
        constant.value.type() != constant.return_type ||
        !IsSignedFixedWidthInteger(constant.return_type)) {
        return false;
    }
    switch (constant.return_type.id()) {
    case LogicalTypeId::TINYINT:
        value = constant.value.GetValue<int8_t>();
        return true;
    case LogicalTypeId::SMALLINT:
        value = constant.value.GetValue<int16_t>();
        return true;
    case LogicalTypeId::INTEGER:
        value = constant.value.GetValue<int32_t>();
        return true;
    case LogicalTypeId::BIGINT:
        value = constant.value.GetValue<int64_t>();
        return true;
    default:
        return false;
    }
}

namespace {

bool IsInternalCompressedUnsignedType(LogicalTypeId type) {
    return type == LogicalTypeId::UTINYINT ||
           type == LogicalTypeId::USMALLINT ||
           type == LogicalTypeId::UINTEGER ||
           type == LogicalTypeId::UBIGINT;
}

bool IsInternalIntegralSourceType(LogicalTypeId type) {
    return type == LogicalTypeId::SMALLINT ||
           type == LogicalTypeId::INTEGER ||
           type == LogicalTypeId::BIGINT ||
           type == LogicalTypeId::HUGEINT ||
           type == LogicalTypeId::USMALLINT ||
           type == LogicalTypeId::UINTEGER ||
           type == LogicalTypeId::UBIGINT ||
           type == LogicalTypeId::UHUGEINT;
}

bool TryInternalIntegralCompressResult(const string &name,
                                       LogicalTypeId &result_type) {
    if (name == "__internal_compress_integral_utinyint") {
        result_type = LogicalTypeId::UTINYINT;
    } else if (name == "__internal_compress_integral_usmallint") {
        result_type = LogicalTypeId::USMALLINT;
    } else if (name == "__internal_compress_integral_uinteger") {
        result_type = LogicalTypeId::UINTEGER;
    } else if (name == "__internal_compress_integral_ubigint") {
        result_type = LogicalTypeId::UBIGINT;
    } else {
        return false;
    }
    return true;
}

bool TryInternalIntegralDecompressResult(const string &name,
                                         LogicalTypeId &result_type) {
    if (name == "__internal_decompress_integral_smallint") {
        result_type = LogicalTypeId::SMALLINT;
    } else if (name == "__internal_decompress_integral_integer") {
        result_type = LogicalTypeId::INTEGER;
    } else if (name == "__internal_decompress_integral_bigint") {
        result_type = LogicalTypeId::BIGINT;
    } else if (name == "__internal_decompress_integral_hugeint") {
        result_type = LogicalTypeId::HUGEINT;
    } else if (name == "__internal_decompress_integral_usmallint") {
        result_type = LogicalTypeId::USMALLINT;
    } else if (name == "__internal_decompress_integral_uinteger") {
        result_type = LogicalTypeId::UINTEGER;
    } else if (name == "__internal_decompress_integral_ubigint") {
        result_type = LogicalTypeId::UBIGINT;
    } else if (name == "__internal_decompress_integral_uhugeint") {
        result_type = LogicalTypeId::UHUGEINT;
    } else {
        return false;
    }
    return true;
}

bool TryInternalStringCompressResult(const string &name,
                                     LogicalTypeId &result_type) {
    if (name == "__internal_compress_string_utinyint") {
        result_type = LogicalTypeId::UTINYINT;
    } else if (name == "__internal_compress_string_usmallint") {
        result_type = LogicalTypeId::USMALLINT;
    } else if (name == "__internal_compress_string_uinteger") {
        result_type = LogicalTypeId::UINTEGER;
    } else if (name == "__internal_compress_string_ubigint") {
        result_type = LogicalTypeId::UBIGINT;
    } else if (name == "__internal_compress_string_hugeint") {
        result_type = LogicalTypeId::HUGEINT;
    } else {
        return false;
    }
    return true;
}

} // namespace

bool IsStrictInternalIntegralWrapper(const BoundFunctionExpression &function) {
    LogicalTypeId expected_type;
    if (TryInternalIntegralCompressResult(function.function.name,
                                          expected_type)) {
        if (function.children.size() != 2 ||
            function.children[1]->GetExpressionClass() !=
                ExpressionClass::BOUND_CONSTANT ||
            function.return_type.id() != expected_type) {
            return false;
        }
        auto &constant =
            function.children[1]->Cast<BoundConstantExpression>();
        return !constant.value.IsNull() &&
               function.children[0]->return_type ==
                   function.children[1]->return_type &&
               IsInternalIntegralSourceType(
                   function.children[0]->return_type.id());
    }
    if (!TryInternalIntegralDecompressResult(function.function.name,
                                             expected_type) ||
        function.children.size() != 2 ||
        function.children[1]->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT ||
        function.return_type.id() != expected_type ||
        function.children[1]->return_type.id() != expected_type ||
        !IsInternalCompressedUnsignedType(
            function.children[0]->return_type.id())) {
        return false;
    }
    auto &constant = function.children[1]->Cast<BoundConstantExpression>();
    return !constant.value.IsNull();
}

bool IsStrictInternalStringWrapper(const BoundFunctionExpression &function) {
    LogicalTypeId expected_type;
    if (TryInternalStringCompressResult(function.function.name,
                                        expected_type)) {
        return function.children.size() == 1 &&
               function.children[0]->return_type.id() ==
                   LogicalTypeId::VARCHAR &&
               function.return_type.id() == expected_type;
    }
    if (function.function.name != "__internal_decompress_string" ||
        function.children.size() != 1 ||
        function.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const auto input_type = function.children[0]->return_type.id();
    return IsInternalCompressedUnsignedType(input_type) ||
           input_type == LogicalTypeId::HUGEINT;
}

const Expression *StripInternalIntegralWrappers(const Expression *expression) {
    while (expression && expression->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        auto &function = expression->Cast<BoundFunctionExpression>();
        if (!IsStrictInternalIntegralWrapper(function)) {
            break;
        }
        expression = function.children[0].get();
    }
    return expression;
}

// DuckDB may add internal compression wrappers around direct GROUP BY keys.
// Only these proven optimizer wrappers are stripped; user string functions and
// arbitrary casts remain derived expressions and fail closed.
const Expression *StripInternalGroupedKeyWrappers(const Expression *expression) {
    while (expression &&
           expression->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        auto &function = expression->Cast<BoundFunctionExpression>();
        const bool integral_wrapper = IsStrictInternalIntegralWrapper(function);
        const bool string_wrapper = IsStrictInternalStringWrapper(function);
        if (!integral_wrapper && !string_wrapper) {
            break;
        }
        expression = function.children[0].get();
    }
    return expression;
}

namespace {

bool GroupedProjectionMatchesChildBindings(
    const LogicalProjection &projection, const LogicalOperator &child,
    string &error) {
    const auto child_bindings =
        const_cast<LogicalOperator &>(child).GetColumnBindings();
    if (projection.expressions.size() != child_bindings.size()) {
        error = "projection arity differs from its child";
        return false;
    }
    for (idx_t index = 0; index < projection.expressions.size(); ++index) {
        const auto *expression = StripInternalGroupedKeyWrappers(
            projection.expressions[index].get());
        if (!expression ||
            expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "projection contains a non-identity grouped expression";
            return false;
        }
        auto &reference = expression->Cast<BoundColumnRefExpression>();
        const auto &expected = child_bindings[index];
        if (reference.depth != 0 ||
            reference.binding.table_index != expected.table_index ||
            reference.binding.column_index != expected.column_index) {
            error = "projection is not a simple grouped identity wrapper";
            return false;
        }
    }
    return true;
}

} // namespace

bool PeelGroupedIdentityProjectionChain(
    const LogicalOperator *&source,
    const LogicalProjection *&first_projection,
    const LogicalProjection *&last_projection, string &error) {
    first_projection = nullptr;
    last_projection = nullptr;
    while (source->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           source->children.size() == 1) {
        auto &projection = source->Cast<LogicalProjection>();
        if (!GroupedProjectionMatchesChildBindings(
                projection, *source->children[0], error)) {
            return false;
        }
        if (!first_projection) {
            first_projection = &projection;
        }
        last_projection = &projection;
        source = source->children[0].get();
    }
    return true;
}

bool ProjectionMatchesChildBindings(const LogicalProjection &projection, const LogicalOperator &child,
                                   string &error) {
    const auto child_bindings = const_cast<LogicalOperator &>(child).GetColumnBindings();
    if (projection.expressions.size() != child_bindings.size()) {
        error = "projection arity differs from its child";
        return false;
    }
    for (idx_t index = 0; index < projection.expressions.size(); index++) {
        const auto *expression = StripInternalIntegralWrappers(projection.expressions[index].get());
        if (!expression || expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            error = "projection contains a non-identity expression";
            return false;
        }
        auto &reference = expression->Cast<BoundColumnRefExpression>();
        const auto &expected = child_bindings[index];
        if (reference.depth != 0 || reference.binding.table_index != expected.table_index ||
            reference.binding.column_index != expected.column_index) {
            error = "projection is not a simple identity wrapper";
            return false;
        }
    }
    return true;
}

bool PeelIdentityProjectionChain(const LogicalOperator *&source, const LogicalProjection *&first_projection,
                                 const LogicalProjection *&last_projection, string &error) {
    first_projection = nullptr;
    last_projection = nullptr;
    while (source->type == LogicalOperatorType::LOGICAL_PROJECTION && source->children.size() == 1) {
        auto &projection = source->Cast<LogicalProjection>();
        if (!ProjectionMatchesChildBindings(projection, *source->children[0], error)) {
            return false;
        }
        if (!first_projection) {
            first_projection = &projection;
        }
        last_projection = &projection;
        source = source->children[0].get();
    }
    return true;
}

bool TryExtractConstantLimit(const BoundLimitNode &node, int64_t &value, string &error,
                             const string &what) {
    if (node.Type() != LimitNodeType::CONSTANT_VALUE) {
        error = "native ordered filtered scan requires a constant " + what;
        return false;
    }
    value = NumericCast<int64_t>(node.GetConstantValue());
    return true;
}

bool TryMapSortScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        scalar_type = TQEX_SORT_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        scalar_type = TQEX_SORT_SCALAR_INT64;
        return true;
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() != PhysicalType::INT64) {
            return false;
        }
        scalar_type = TQEX_SORT_SCALAR_INT64;
        return true;
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
        scalar_type = TQEX_SORT_SCALAR_INT32;
        return true;
    case LogicalTypeId::UBIGINT:
        scalar_type = TQEX_SORT_SCALAR_INT64;
        return true;
    case LogicalTypeId::FLOAT:
        scalar_type = TQEX_SORT_SCALAR_FLOAT32;
        return true;
    case LogicalTypeId::DOUBLE:
        scalar_type = TQEX_SORT_SCALAR_FLOAT64;
        return true;
    case LogicalTypeId::VARCHAR:
        scalar_type = TQEX_SORT_SCALAR_STRING;
        return true;
    default:
        return false;
    }
}

bool TryMapFilterScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
        scalar_type = TQEX_FILTER_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
        scalar_type = TQEX_FILTER_SCALAR_INT64;
        return true;
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() != PhysicalType::INT64) {
            return false;
        }
        scalar_type = TQEX_FILTER_SCALAR_INT64;
        return true;
    case LogicalTypeId::FLOAT:
        scalar_type = TQEX_FILTER_SCALAR_FLOAT32;
        return true;
    case LogicalTypeId::DOUBLE:
        scalar_type = TQEX_FILTER_SCALAR_FLOAT64;
        return true;
    case LogicalTypeId::DATE:
        scalar_type = TQEX_FILTER_SCALAR_DATE;
        return true;
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        scalar_type = TQEX_FILTER_SCALAR_TIMESTAMP;
        return true;
    default:
        return false;
    }
}

bool TryMapFilterComparison(ExpressionType comparison, int32_t &result) {
    switch (comparison) {
    case ExpressionType::COMPARE_EQUAL:
        result = TQEX_FILTER_COMPARE_EQ;
        return true;
    case ExpressionType::COMPARE_NOTEQUAL:
        result = TQEX_FILTER_COMPARE_NE;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        result = TQEX_FILTER_COMPARE_LT;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        result = TQEX_FILTER_COMPARE_LE;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        result = TQEX_FILTER_COMPARE_GT;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        result = TQEX_FILTER_COMPARE_GE;
        return true;
    default:
        return false;
    }
}

optional_idx FindScanColumn(const LogicalGet &get, idx_t primary_column) {
    auto column_ids = get.GetColumnIds();
    for (idx_t index = 0; index < column_ids.size(); index++) {
        if (column_ids[index].GetPrimaryIndex() == primary_column) {
            return optional_idx(index);
        }
    }
    return optional_idx();
}

idx_t NativeScanColumnCount(const LogicalGet &get) {
    return get.GetColumnIds().size();
}

const LogicalType &NativeScanColumnType(const LogicalGet &get, idx_t scan_index) {
    auto &column_ids = get.GetColumnIds();
    if (scan_index >= column_ids.size()) {
        throw InternalException("native scan column index is out of range");
    }
    return get.GetColumnType(column_ids[scan_index]);
}

vector<LogicalType> NativeScanOutputTypes(const LogicalGet &get) {
    vector<LogicalType> types;
    types.reserve(get.GetColumnIds().size());
    for (idx_t scan_index = 0; scan_index < get.GetColumnIds().size(); scan_index++) {
        types.push_back(NativeScanColumnType(get, scan_index));
    }
    return types;
}

const Expression *StripNativeCasts(const Expression *expression) {
    while (expression && expression->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        auto &cast = expression->Cast<BoundCastExpression>();
        if (cast.try_cast) {
            return nullptr;
        }
        expression = cast.child.get();
    }
    return expression;
}

bool TryStageStringConstant(const Expression &expression, string &value) {
    if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT ||
        expression.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    auto &constant = expression.Cast<BoundConstantExpression>().value;
    if (constant.IsNull() ||
        constant.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    value = constant.GetValue<string>();
    return true;
}

bool TryStageIntegerConstant(const Expression &expression, int32_t &value) {
    if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT ||
        expression.return_type.id() != LogicalTypeId::INTEGER) {
        return false;
    }
    auto &constant = expression.Cast<BoundConstantExpression>().value;
    if (constant.IsNull() ||
        constant.type().id() != LogicalTypeId::INTEGER) {
        return false;
    }
    value = constant.GetValue<int32_t>();
    return true;
}

bool TryStageDateConstant(const Value &constant, date_t &value) {
    if (constant.IsNull() || constant.type().id() != LogicalTypeId::DATE) {
        return false;
    }
    value = constant.GetValue<date_t>();
    return true;
}

bool ParseStageDateWindow(const TableFilter &filter, bool &saw_lower,
                          bool &saw_upper, date_t &lower, date_t &upper) {
    if (filter.filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &conjunction = filter.Cast<ConjunctionAndFilter>();
        if (conjunction.child_filters.size() != 2) {
            return false;
        }
        for (auto &child : conjunction.child_filters) {
            if (!ParseStageDateWindow(*child, saw_lower, saw_upper, lower,
                                      upper)) {
                return false;
            }
        }
        return true;
    }
    if (filter.filter_type != TableFilterType::CONSTANT_COMPARISON) {
        return false;
    }
    auto &comparison = filter.Cast<ConstantFilter>();
    date_t value;
    if (!TryStageDateConstant(comparison.constant, value)) {
        return false;
    }
    if (comparison.comparison_type ==
            ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
        !saw_lower) {
        saw_lower = true;
        lower = value;
        return true;
    }
    if (comparison.comparison_type == ExpressionType::COMPARE_LESSTHAN &&
        !saw_upper) {
        saw_upper = true;
        upper = value;
        return true;
    }
    return false;
}

const TableFilter *StageUnwrapOptionalTableFilter(const TableFilter &filter) {
    if (filter.filter_type != TableFilterType::OPTIONAL_FILTER) {
        return &filter;
    }
    auto &optional = filter.Cast<OptionalFilter>();
    return optional.child_filter.get();
}

bool IsStageDerivedDateUpperFilter(const TableFilter &filter,
                                   date_t expected_upper) {
    const auto *current = StageUnwrapOptionalTableFilter(filter);
    if (!current ||
        current->filter_type != TableFilterType::CONSTANT_COMPARISON) {
        return false;
    }
    auto &comparison = current->Cast<ConstantFilter>();
    date_t upper;
    return comparison.comparison_type == ExpressionType::COMPARE_LESSTHAN &&
           TryStageDateConstant(comparison.constant, upper) &&
           upper.days == expected_upper.days;
}

bool IsStageDerivedStringSetFilter(const TableFilter &filter,
                                   const vector<string> &expected) {
    const auto *current = StageUnwrapOptionalTableFilter(filter);
    if (!current || current->filter_type != TableFilterType::IN_FILTER) {
        return false;
    }
    auto &in = current->Cast<InFilter>();
    vector<string> actual;
    actual.reserve(in.values.size());
    for (auto &value : in.values) {
        if (value.IsNull() || value.type().id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        actual.push_back(value.GetValue<string>());
    }
    auto sorted_expected = expected;
    std::sort(actual.begin(), actual.end());
    std::sort(sorted_expected.begin(), sorted_expected.end());
    return actual == sorted_expected;
}

bool ValidateStageGroupedScan(const LogicalGet &get, string &error) {
    if (get.function.name != "seq_scan" || !get.function.function ||
        !get.bind_data || get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        error = "stage graph inputs must be base-table sequential scans without sampling";
        return false;
    }
    return true;
}

unique_ptr<NativeScanSpec> CopyStageGroupedScan(const LogicalGet &get) {
    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    return scan;
}

NativeStageStringBoolRuntimeSpec MakeStageStringBool(
    NativeSlotId input_slot, NativeSlotId output_slot, int32_t kind,
    const string &literal) {
    NativeStageStringBoolRuntimeSpec spec;
    spec.input_slot = input_slot;
    spec.output_slot = output_slot;
    spec.predicate.input_index = input_slot;
    spec.predicate.kind = kind;
    spec.predicate.like_kind = TQEX_STRING_LIKE_EXACT;
    spec.predicate.negate = 0;
    spec.predicate.literal.assign(literal.begin(), literal.end());
    return spec;
}

void AddStageExpressionColumn(
    vector<tqex_expression_instruction> &instructions, int32_t input_index,
    int32_t scalar_type) {
    tqex_expression_instruction instruction {};
    instruction.opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
    instruction.result_type = scalar_type;
    instruction.input_index = input_index;
    instructions.push_back(instruction);
}

void AddStageExpressionConstant(
    vector<tqex_expression_instruction> &instructions, int32_t scalar_type,
    int64_t value) {
    tqex_expression_instruction instruction {};
    instruction.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
    instruction.result_type = scalar_type;
    instruction.input_index = -1;
    instruction.int64_value = value;
    instructions.push_back(instruction);
}

void AddStageExpressionDoubleConstant(
    vector<tqex_expression_instruction> &instructions, double value) {
    tqex_expression_instruction instruction {};
    instruction.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
    instruction.result_type = TQEX_EXPRESSION_SCALAR_FLOAT64;
    instruction.input_index = -1;
    instruction.double_value = value;
    instructions.push_back(instruction);
}

void AddStageExpressionOp(vector<tqex_expression_instruction> &instructions,
                          int32_t opcode, int32_t result_type) {
    tqex_expression_instruction instruction {};
    instruction.opcode = opcode;
    instruction.result_type = result_type;
    instruction.input_index = -1;
    instructions.push_back(instruction);
}

void AddStageExpressionOutput(NativeStageEvaluateRuntimeSpec &runtime,
                              NativeSlotId output_slot,
                              int64_t instruction_offset,
                              int32_t result_type) {
    tqex_expression_output_spec output {};
    output.instruction_offset = instruction_offset;
    output.instruction_count = NumericCast<int64_t>(
        runtime.expression_instructions.size()) - instruction_offset;
    output.result_type = result_type;
    runtime.expression_outputs.push_back(output);
    runtime.expression_output_slots.push_back(output_slot);
}

const LogicalGet *FindStageUnaryBaseGet(const LogicalOperator &source,
                                        const LogicalFilter **filter) {
    const LogicalOperator *current = &source;
    if (filter) {
        *filter = nullptr;
    }
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
           current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1) {
            return nullptr;
        }
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            if (!filter || *filter) {
                return nullptr;
            }
            *filter = &current->Cast<LogicalFilter>();
        }
        current = current->children[0].get();
    }
    return current->type == LogicalOperatorType::LOGICAL_GET
               ? &current->Cast<LogicalGet>()
               : nullptr;
}

bool TryGetNumericConstant(const Expression &expression, double &value) {
    const auto *stripped = StripNativeCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    auto &constant = stripped->Cast<BoundConstantExpression>().value;
    if (constant.IsNull()) {
        return false;
    }
    try {
        value = constant.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
        return true;
    } catch (...) {
        return false;
    }
}

bool TryGetStringConstant(const Expression &expression, string &value) {
    const auto *stripped = StripNativeCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    auto &constant = stripped->Cast<BoundConstantExpression>().value;
    if (constant.IsNull()) {
        return false;
    }
    try {
        value = constant.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
        return true;
    } catch (...) {
        return false;
    }
}

bool TryExactNumericConstant(const Expression &expression, double &value) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    auto &constant = expression.Cast<BoundConstantExpression>().value;
    if (constant.IsNull()) {
        return false;
    }
    try {
        value = constant.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
        return std::isfinite(value);
    } catch (...) {
        return false;
    }
}

namespace {

bool StageTableFiltersEqual(const TableFilterSet &left,
                            const TableFilterSet &right) {
    if (left.filters.size() != right.filters.size()) {
        return false;
    }
    for (const auto &entry : left.filters) {
        const auto found = right.filters.find(entry.first);
        if (found == right.filters.end() ||
            !entry.second->Equals(*found->second)) {
            return false;
        }
    }
    return true;
}

} // namespace

bool StageSameBoundTable(const LogicalGet &left, const LogicalGet &right) {
    if (left.function.name != "seq_scan" || right.function.name != "seq_scan" ||
        !left.bind_data || !right.bind_data) {
        return false;
    }
    const auto &left_bind = left.bind_data->Cast<TableScanBindData>();
    const auto &right_bind = right.bind_data->Cast<TableScanBindData>();
    return left_bind.Equals(right_bind) &&
           StageTableFiltersEqual(left.table_filters, right.table_filters);
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
