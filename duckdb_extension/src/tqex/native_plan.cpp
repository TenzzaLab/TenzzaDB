// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_plan.hpp"
#include "tqex/native_aggregate_backend.hpp"

#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_empty_result.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_prepare.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/storage/data_table.hpp"

namespace duckdb {
namespace tqex {

namespace {

constexpr int32_t NATIVE_FILTER_ERROR = -1;
constexpr int32_t NATIVE_FILTER_IGNORED = -2;
constexpr int64_t NATIVE_ORDERED_MAX_WINDOW = 100000;
constexpr int64_t NATIVE_GROUPED_MAX_GROUPS = 10000000;
constexpr int64_t NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS = 4096;
constexpr int64_t NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS = 4096;
constexpr idx_t NATIVE_GROUPED_FILTER_MAX_CLAUSES = 64;

const Expression *StripNativeCasts(const Expression *expression);
const Expression *StripInternalGroupedKeyWrappers(const Expression *expression);
bool GroupedProjectionMatchesChildBindings(
    const LogicalProjection &projection, const LogicalOperator &child,
    string &error);
bool PeelGroupedIdentityProjectionChain(
    const LogicalOperator *&source,
    const LogicalProjection *&first_projection,
    const LogicalProjection *&last_projection, string &error);
bool ProjectionMatchesChildBindings(const LogicalProjection &projection, const LogicalOperator &child,
                                   string &error);
bool PeelIdentityProjectionChain(const LogicalOperator *&source, const LogicalProjection *&first_projection,
                                 const LogicalProjection *&last_projection, string &error);
bool TryExtractConstantLimit(const BoundLimitNode &node, int64_t &value,
                             string &error, const string &what);
idx_t NativeScanColumnCount(const LogicalGet &get);
const LogicalType &NativeScanColumnType(const LogicalGet &get, idx_t scan_index);
int32_t AppendNativeFilter(const TableFilter &filter, idx_t filter_column,
                           const LogicalType &column_type, NativePlan &plan, string &error);
bool AppendNativeStringFilter(const TableFilter &filter, idx_t filter_column, NativePlan &plan,
                              string &error);

NativePlanCandidate Unsupported(const LogicalOperator &plan, const string &message) {
    NativePlanCandidate result;
    result.decision = TqexSupportDecision(false, TqexSupportCode::UNSUPPORTED_LOGICAL_OPERATOR,
                                          message, LogicalOperatorToString(plan.type));
    return result;
}

NativePlanCandidate UnsupportedExpression(const LogicalOperator &plan, const string &message,
                                          const string &plan_path = string()) {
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

const Expression *StripNativeCasts(const Expression *expression);
const Expression *StripInternalIntegralWrappers(const Expression *expression);
bool ProjectionMatchesChildBindings(const LogicalProjection &projection,
                                    const LogicalOperator &child, string &error);
bool PeelIdentityProjectionChain(const LogicalOperator *&source,
                                 const LogicalProjection *&first_projection,
                                 const LogicalProjection *&last_projection, string &error);
optional_idx FindScanColumn(const LogicalGet &get, idx_t primary_column);
idx_t NativeScanColumnCount(const LogicalGet &get);
const LogicalType &NativeScanColumnType(const LogicalGet &get, idx_t scan_index);
vector<LogicalType> NativeScanOutputTypes(const LogicalGet &get);
int32_t AppendNativeFilter(const TableFilter &filter, idx_t filter_column,
                           const LogicalType &column_type, NativePlan &plan,
                           string &error);
bool AppendNativeStringFilter(const TableFilter &filter, idx_t filter_column,
                              NativePlan &plan, string &error);
int32_t AppendNativeResidualFilter(const Expression &expression,
                                   const LogicalGet &get, NativePlan &plan,
                                   string &error);
bool ConjoinNativeFilterRoot(NativePlan &plan, int32_t next,
                             int32_t &root, string &error);
bool TryMapExpressionScalarType(const LogicalType &type, int32_t &expression_type,
                                int32_t &batch_type);
idx_t FindOrAddExpressionInput(NativePlan &plan, idx_t scan_index,
                               int32_t batch_type);
bool AppendExpressionInstructions(const Expression &expression, const LogicalGet &get,
                                  NativePlan &plan, string &error,
                                  const LogicalOperator *input_source = nullptr);
bool TryMapAggregateKind(const BoundAggregateExpression &aggregate, int32_t &kind);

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

bool TryResolveGroupedScanBinding(const LogicalOperator &source,
                                  const BoundColumnRefExpression &reference,
                                  const LogicalGet &get, idx_t &scan_index,
                                  string &error) {
    if (reference.depth != 0) {
        error = "native grouped column binding has non-zero depth";
        return false;
    }
    auto binding = reference.binding;
    const LogicalOperator *current = &source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
           current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1) {
            error = "native grouped source wrapper is not unary";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            auto exposed_bindings =
                const_cast<LogicalOperator *>(current)->GetColumnBindings();
            bool binding_is_exposed = false;
            for (auto &exposed : exposed_bindings) {
                if (exposed == binding) {
                    binding_is_exposed = true;
                    break;
                }
            }
            if (!binding_is_exposed) {
                error = "native grouped column is removed by the residual filter projection";
                return false;
            }
            current = current->children[0].get();
            continue;
        }

        auto &projection = current->Cast<LogicalProjection>();
        if (binding.table_index != projection.table_index ||
            binding.column_index >= projection.expressions.size()) {
            error = "native grouped column is outside its source projection";
            return false;
        }
        const Expression *expression = StripInternalGroupedKeyWrappers(
            projection.expressions[binding.column_index].get());
        if (!expression ||
            expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "native grouped source projection is not a direct column mapping";
            return false;
        }
        auto &child_reference = expression->Cast<BoundColumnRefExpression>();
        if (child_reference.depth != 0) {
            error = "native grouped source projection has a correlated column";
            return false;
        }
        binding = child_reference.binding;
        current = current->children[0].get();
    }
    if (current != &get || binding.table_index != get.table_index) {
        error = "native grouped column does not resolve to the base scan";
        return false;
    }

    auto exposed_bindings = const_cast<LogicalGet &>(get).GetColumnBindings();
    for (auto &exposed : exposed_bindings) {
        if (exposed == binding) {
            if (binding.column_index >= NativeScanColumnCount(get)) {
                error = "native grouped base scan binding is out of range";
                return false;
            }
            scan_index = binding.column_index;
            return true;
        }
    }
    if (!get.projection_ids.empty() &&
        binding.column_index < get.projection_ids.size()) {
        const auto projected_scan_index =
            get.projection_ids[binding.column_index];
        if (projected_scan_index < NativeScanColumnCount(get)) {
            scan_index = projected_scan_index;
            return true;
        }
    }
    error = "native grouped column is not exposed by the base scan";
    return false;
}

idx_t FindOrAddStringTransform(NativePlan &plan, idx_t input_index,
                               int32_t kind, const LogicalType &output_type,
                               int32_t output_scalar_type) {
    for (auto &transform : plan.string_transforms) {
        if (transform.input_index == input_index && transform.kind == kind) {
            if (transform.output_type != output_type ||
                transform.output_scalar_type != output_scalar_type) {
                throw InternalException(
                    "native string transform output contract is inconsistent");
            }
            return transform.output_index;
        }
    }
    NativeStringTransformSpec transform;
    transform.input_index = input_index;
    transform.output_index = plan.runtime_input_count++;
    transform.kind = kind;
    transform.output_scalar_type = output_scalar_type;
    transform.output_type = output_type;
    plan.string_transforms.push_back(std::move(transform));
    return plan.string_transforms.back().output_index;
}

bool TryResolveDirectVarcharTransformInput(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, idx_t &scan_index, string &error) {
    if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        expression.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native string transform input must be a direct VARCHAR column";
        return false;
    }
    auto &reference = expression.Cast<BoundColumnRefExpression>();
    if (!TryResolveGroupedScanBinding(scan_source, reference, get, scan_index,
                                     error)) {
        error = "native string transform input is outside the native scan: " +
                error;
        return false;
    }
    if (NativeScanColumnType(get, scan_index).id() !=
        LogicalTypeId::VARCHAR) {
        error = "native string transform input does not resolve to VARCHAR";
        return false;
    }
    return true;
}

bool TryLowerUtf8LengthTransform(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, NativePlan &plan, idx_t &output_index,
    string &error) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "native length transform must be a bound scalar function";
        return false;
    }
    auto &function = expression.Cast<BoundFunctionExpression>();
    if (!StringUtil::CIEquals(function.function.name, "length") ||
        function.children.size() != 1 ||
        function.return_type.id() != LogicalTypeId::BIGINT) {
        error = "native length transform requires exact length(direct VARCHAR) returning BIGINT";
        return false;
    }
    idx_t scan_index = 0;
    if (!TryResolveDirectVarcharTransformInput(
            *function.children[0], scan_source, get, scan_index, error)) {
        return false;
    }
    output_index = FindOrAddStringTransform(
        plan, scan_index, TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH,
        LogicalType::BIGINT, TQEX_BATCH_SCALAR_INT64);
    return true;
}

bool TryLowerRefererDomainTransform(
    const BoundFunctionExpression &function,
    const LogicalOperator &scan_source, const LogicalGet &get,
    NativePlan &plan, idx_t &output_index, string &error) {
    if (!StringUtil::CIEquals(function.function.name, "regexp_replace") ||
        function.children.size() != 3 ||
        function.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native Referer transform requires the exact three-argument REGEXP_REPLACE shape";
        return false;
    }
    idx_t scan_index = 0;
    if (!TryResolveDirectVarcharTransformInput(
            *function.children[0], scan_source, get, scan_index, error)) {
        return false;
    }
    for (idx_t constant_index = 1; constant_index < 3; constant_index++) {
        if (function.children[constant_index]->GetExpressionClass() !=
                ExpressionClass::BOUND_CONSTANT ||
            function.children[constant_index]->return_type.id() !=
                LogicalTypeId::VARCHAR) {
            error = "native Referer transform pattern and replacement must be non-null VARCHAR constants";
            return false;
        }
        auto &constant =
            function.children[constant_index]->Cast<BoundConstantExpression>();
        if (constant.value.IsNull() ||
            constant.value.type().id() != LogicalTypeId::VARCHAR) {
            error = "native Referer transform pattern and replacement must be non-null VARCHAR constants";
            return false;
        }
    }
    const auto pattern = function.children[1]
                             ->Cast<BoundConstantExpression>()
                             .value.GetValue<string>();
    const auto replacement = function.children[2]
                                 ->Cast<BoundConstantExpression>()
                                 .value.GetValue<string>();
    if (pattern != "^https?://(?:www\\.)?([^/]+)/.*$" ||
        replacement != "\\1") {
        error = "native Referer transform supports only the exact ClickBench REGEXP_REPLACE pattern and \\1 replacement";
        return false;
    }
    output_index = FindOrAddStringTransform(
        plan, scan_index,
        TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN,
        LogicalType::VARCHAR, TQEX_BATCH_SCALAR_STRING);
    return true;
}

bool IsExactNonNullIntegerZero(const Expression &expression) {
    if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT ||
        expression.return_type.id() != LogicalTypeId::INTEGER) {
        return false;
    }
    auto &constant = expression.Cast<BoundConstantExpression>();
    return !constant.value.IsNull() &&
           constant.value.type().id() == LogicalTypeId::INTEGER &&
           constant.value.GetValue<int32_t>() == 0;
}

bool TryResolveExactStringCaseColumn(
    const Expression &expression, LogicalTypeId expected_type,
    const LogicalOperator &scan_source, const LogicalGet &get,
    idx_t &scan_index, string &error) {
    // User casts and derived expressions are intentionally not stripped here.
    // The frozen string CASE kernel accepts only direct physical columns.
    if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        expression.return_type.id() != expected_type) {
        error = "native string CASE input must be a direct " +
                LogicalType(expected_type).ToString() + " column";
        return false;
    }
    auto &reference = expression.Cast<BoundColumnRefExpression>();
    if (!TryResolveGroupedScanBinding(scan_source, reference, get,
                                     scan_index, error)) {
        error = "native string CASE input is outside the native scan: " +
                error;
        return false;
    }
    if (NativeScanColumnType(get, scan_index).id() != expected_type) {
        error = "native string CASE input physical type differs from its bound type";
        return false;
    }
    return true;
}

bool TryParseStringCaseZeroComparison(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, idx_t &scan_index, string &error) {
    if (expression.GetExpressionClass() !=
        ExpressionClass::BOUND_COMPARISON) {
        error = "native string CASE WHEN terms must be equality comparisons";
        return false;
    }
    auto &comparison = expression.Cast<BoundComparisonExpression>();
    if (comparison.GetExpressionType() != ExpressionType::COMPARE_EQUAL) {
        error = "native string CASE WHEN terms must use equality";
        return false;
    }

    const Expression *column = nullptr;
    if (IsExactNonNullIntegerZero(*comparison.right) &&
        comparison.left->GetExpressionClass() ==
            ExpressionClass::BOUND_COLUMN_REF) {
        column = comparison.left.get();
    } else if (IsExactNonNullIntegerZero(*comparison.left) &&
               comparison.right->GetExpressionClass() ==
                   ExpressionClass::BOUND_COLUMN_REF) {
        column = comparison.right.get();
    } else {
        error = "native string CASE WHEN terms require direct INTEGER = non-null INTEGER 0";
        return false;
    }
    return TryResolveExactStringCaseColumn(
        *column, LogicalTypeId::INTEGER, scan_source, get, scan_index,
        error);
}

bool TryLowerStringCaseKey(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, NativePlan &expression_plan,
    NativeGroupedKeySpec &key_spec, string &error) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CASE ||
        expression.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native string CASE group key must be an exact VARCHAR CASE";
        return false;
    }
    if (expression_plan.string_case) {
        error = "native grouped plan supports exactly one string CASE key";
        return false;
    }
    if (!expression_plan.expression_instructions.empty() ||
        !expression_plan.string_transforms.empty()) {
        error = "native string CASE cannot be combined with another derived grouped-key family";
        return false;
    }

    auto &case_expression = expression.Cast<BoundCaseExpression>();
    if (case_expression.case_checks.size() != 1 ||
        !case_expression.else_expr) {
        error = "native string CASE requires exactly one WHEN branch and one ELSE";
        return false;
    }
    auto &check = case_expression.case_checks[0];
    if (!check.when_expr || !check.then_expr ||
        check.when_expr->GetExpressionClass() !=
            ExpressionClass::BOUND_CONJUNCTION) {
        error = "native string CASE WHEN must be exactly two comparisons joined by AND";
        return false;
    }
    auto &conjunction = check.when_expr->Cast<BoundConjunctionExpression>();
    if (conjunction.GetExpressionType() != ExpressionType::CONJUNCTION_AND ||
        conjunction.children.size() != 2) {
        error = "native string CASE WHEN must be exactly two comparisons joined by AND";
        return false;
    }

    idx_t first_condition_index = 0;
    idx_t second_condition_index = 0;
    if (!TryParseStringCaseZeroComparison(
            *conjunction.children[0], scan_source, get,
            first_condition_index, error) ||
        !TryParseStringCaseZeroComparison(
            *conjunction.children[1], scan_source, get,
            second_condition_index, error)) {
        return false;
    }
    if (first_condition_index == second_condition_index) {
        error = "native string CASE WHEN requires two distinct INTEGER columns";
        return false;
    }

    idx_t referer_index = 0;
    if (!TryResolveExactStringCaseColumn(
            *check.then_expr, LogicalTypeId::VARCHAR, scan_source, get,
            referer_index, error)) {
        return false;
    }
    if (case_expression.else_expr->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT ||
        case_expression.else_expr->return_type.id() !=
            LogicalTypeId::VARCHAR) {
        error = "native string CASE ELSE must be the exact non-null empty VARCHAR";
        return false;
    }
    auto &else_constant =
        case_expression.else_expr->Cast<BoundConstantExpression>();
    if (else_constant.value.IsNull() ||
        else_constant.value.type().id() != LogicalTypeId::VARCHAR ||
        !else_constant.value.GetValue<string>().empty()) {
        error = "native string CASE ELSE must be the exact non-null empty VARCHAR";
        return false;
    }

    auto case_spec = make_uniq<NativeStringCaseSpec>();
    case_spec->search_engine_input_index = first_condition_index;
    case_spec->adv_engine_input_index = second_condition_index;
    case_spec->referer_input_index = referer_index;
    case_spec->output_index = expression_plan.runtime_input_count++;
    key_spec.runtime_source_index = case_spec->output_index;
    key_spec.logical_type = LogicalType::VARCHAR;
    expression_plan.string_case = std::move(case_spec);
    return true;
}

bool TryLowerGroupedAggregateSpec(const BoundAggregateExpression &aggregate, const LogicalGet &get,
                                  const LogicalOperator &scan_source,
                                  NativePlan &transform_plan,
                                  NativeGroupedAggregateSpec &spec, string &error) {
    spec.backend_spec.input_index = -1;
    spec.backend_spec.scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    spec.input_type = LogicalType::INVALID;
    spec.result_type = aggregate.return_type;
    spec.runtime_input_index = 0;
    spec.string_min = false;

    if (StringUtil::CIEquals(aggregate.function.name, "count_star")) {
        if (!aggregate.children.empty() || aggregate.IsDistinct() || aggregate.filter ||
            aggregate.order_bys) {
            error = "native grouped aggregate COUNT(*) shape is not canonical";
            return false;
        }
        spec.backend_spec.kind = TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
        spec.result_type = LogicalType::BIGINT;
        return true;
    }

    if (aggregate.filter || aggregate.order_bys) {
        error = "native grouped aggregate expression has unsupported modifiers";
        return false;
    }
    if (aggregate.children.size() != 1) {
        error = "native grouped aggregate expression must have one input";
        return false;
    }

    const auto *original_child = aggregate.children[0].get();
    if (original_child->GetExpressionClass() ==
            ExpressionClass::BOUND_FUNCTION &&
        StringUtil::CIEquals(
            original_child->Cast<BoundFunctionExpression>().function.name,
            "length")) {
        if (!StringUtil::CIEquals(aggregate.function.name, "avg") ||
            aggregate.IsDistinct() ||
            aggregate.return_type.id() != LogicalTypeId::DOUBLE) {
            error = "native length transform is admitted only as AVG(length(direct VARCHAR))";
            return false;
        }
        idx_t output_index = 0;
        if (!TryLowerUtf8LengthTransform(*original_child, scan_source, get,
                                         transform_plan, output_index,
                                         error)) {
            return false;
        }
        spec.backend_spec.kind = TQEX_GROUPED_AGGREGATE_KIND_AVG;
        spec.backend_spec.scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
        spec.backend_spec.input_index = NumericCast<int32_t>(output_index);
        spec.input_type = LogicalType::BIGINT;
        spec.result_type = LogicalType::DOUBLE;
        spec.runtime_input_index = output_index;
        return true;
    }
    const auto *child = original_child->return_type.id() == LogicalTypeId::DECIMAL
                            ? original_child
                            : StripNativeCasts(original_child);
    idx_t scan_index = 0;
    string direct_error;
    const bool direct_scan_column =
        child && child->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
        TryResolveGroupedScanBinding(
            scan_source, child->Cast<BoundColumnRefExpression>(), get,
            scan_index, direct_error);
    if (!direct_scan_column) {
        if (aggregate.IsDistinct()) {
            error = "native grouped DISTINCT input must be a direct scan column";
            return false;
        }
        const Expression *derived_expression = original_child;
        const auto instruction_offset =
            transform_plan.expression_instructions.size();
        if (!AppendExpressionInstructions(
                *derived_expression, get, transform_plan, error,
                &scan_source)) {
            return false;
        }
        int32_t expression_type = 0;
        int32_t batch_type = 0;
        if (!TryMapExpressionScalarType(derived_expression->return_type,
                                        expression_type, batch_type)) {
            error = "native grouped derived aggregate type is not implemented: " +
                    derived_expression->return_type.ToString();
            return false;
        }
        int32_t scalar_type = 0;
        if (!TryMapAggregateScalarType(derived_expression->return_type,
                                       scalar_type)) {
            error = "native grouped derived aggregate carrier is not implemented: " +
                    derived_expression->return_type.ToString();
            return false;
        }
        if (!TryMapAggregateKind(aggregate, spec.backend_spec.kind)) {
            error = "native grouped aggregate function is not implemented: " +
                    aggregate.function.name;
            return false;
        }
        tqex_expression_output_spec output {};
        output.instruction_offset =
            NumericCast<int64_t>(instruction_offset);
        output.instruction_count = NumericCast<int64_t>(
            transform_plan.expression_instructions.size() - instruction_offset);
        output.result_type = expression_type;
        transform_plan.expression_outputs.push_back(output);
        const auto runtime_index = transform_plan.runtime_input_count++;
        transform_plan.expression_output_indices.push_back(runtime_index);
        spec.backend_spec.scalar_type = scalar_type;
        spec.backend_spec.input_index = NumericCast<int32_t>(runtime_index);
        spec.input_type = derived_expression->return_type;
        spec.runtime_input_index = runtime_index;
        (void)batch_type;
        if (spec.backend_spec.kind ==
            TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE) {
            spec.result_type = LogicalType::BIGINT;
        }
        return true;
    }

    const auto input_type = NativeScanColumnType(get, scan_index);
    spec.runtime_input_index = scan_index;
    if (input_type.id() == LogicalTypeId::VARCHAR) {
        if (original_child->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            !StringUtil::CIEquals(aggregate.function.name, "min") ||
            aggregate.IsDistinct() ||
            aggregate.return_type.id() != LogicalTypeId::VARCHAR) {
            error = "native grouped VARCHAR aggregates support only MIN(direct VARCHAR column)";
            return false;
        }
        spec.string_min = true;
        spec.input_type = input_type;
        spec.result_type = LogicalType::VARCHAR;
        spec.backend_spec.kind = TQEX_GROUPED_AGGREGATE_KIND_MIN;
        spec.backend_spec.input_index = -1;
        return true;
    }
    int32_t scalar_type = 0;
    if (!TryMapAggregateScalarType(input_type, scalar_type)) {
        error = "native grouped aggregate input type is not implemented: " + input_type.ToString();
        return false;
    }
    spec.input_type = input_type;
    spec.backend_spec.scalar_type = scalar_type;
    spec.backend_spec.input_index = NumericCast<int32_t>(scan_index);

    if (aggregate.IsDistinct()) {
        if (!StringUtil::CIEquals(aggregate.function.name, "count")) {
            error = "native grouped aggregate DISTINCT is only implemented for COUNT(DISTINCT ...)";
            return false;
        }
        spec.backend_spec.kind = TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT;
        spec.result_type = LogicalType::BIGINT;
        return true;
    }

    if (!TryMapAggregateKind(aggregate, spec.backend_spec.kind)) {
        error = "native grouped aggregate function is not implemented: " + aggregate.function.name;
        return false;
    }
    if (spec.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE) {
        spec.result_type = LogicalType::BIGINT;
    }
    return true;
}

bool TryLowerGroupedExpressionKey(const Expression &expression,
                                  const LogicalOperator &scan_source,
                                  const LogicalGet &get, NativePlan &expression_plan,
                                  NativeGroupedKeySpec &key_spec, string &error) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        auto &constant = expression.Cast<BoundConstantExpression>();
        const auto logical_type = expression.return_type.id();
        const bool supported_integral =
            logical_type == LogicalTypeId::TINYINT ||
            logical_type == LogicalTypeId::SMALLINT ||
            logical_type == LogicalTypeId::INTEGER ||
            logical_type == LogicalTypeId::BIGINT;
        if (!supported_integral || constant.value.IsNull() ||
            constant.value.type().id() != logical_type) {
            error = "native grouped constant key requires a non-null signed integral constant";
            return false;
        }
        int32_t expression_type = 0;
        int32_t batch_type = 0;
        if (!TryMapExpressionScalarType(expression.return_type, expression_type,
                                        batch_type)) {
            error = "native grouped constant key type is not implemented";
            return false;
        }
        const auto instruction_offset =
            expression_plan.expression_instructions.size();
        tqex_expression_instruction instruction {};
        instruction.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
        instruction.result_type = expression_type;
        instruction.int64_value = expression_type == TQEX_EXPRESSION_SCALAR_INT32
                                      ? constant.value.DefaultCastAs(LogicalType::INTEGER)
                                            .GetValue<int32_t>()
                                      : constant.value.GetValue<int64_t>();
        expression_plan.expression_instructions.push_back(instruction);
        tqex_expression_output_spec output {};
        output.instruction_offset = NumericCast<int64_t>(instruction_offset);
        output.instruction_count = 1;
        output.result_type = expression_type;
        expression_plan.expression_outputs.push_back(output);
        key_spec.runtime_source_index = expression_plan.runtime_input_count++;
        key_spec.logical_type = expression.return_type;
        expression_plan.expression_output_indices.push_back(
            key_spec.runtime_source_index);
        (void)batch_type;
        return true;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "native grouped expression key is not an approved scalar function";
        return false;
    }
    auto &function = expression.Cast<BoundFunctionExpression>();
    if (StringUtil::CIEquals(function.function.name, "regexp_replace")) {
        idx_t output_index = 0;
        if (!TryLowerRefererDomainTransform(
                function, scan_source, get, expression_plan, output_index,
                error)) {
            return false;
        }
        key_spec.runtime_source_index = output_index;
        key_spec.logical_type = LogicalType::VARCHAR;
        return true;
    }
    const BoundColumnRefExpression *source_column = nullptr;
    const BoundConstantExpression *subtraction_constant = nullptr;
    bool subtraction = false;
    bool extract_minute = false;

    if (function.function.name == "-") {
        if (expression.return_type.id() != LogicalTypeId::INTEGER ||
            function.children.size() != 2 ||
            function.children[0]->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            function.children[1]->GetExpressionClass() !=
                ExpressionClass::BOUND_CONSTANT) {
            error = "native grouped subtraction key requires INTEGER column - INTEGER constant";
            return false;
        }
        auto &constant_expression =
            function.children[1]->Cast<BoundConstantExpression>();
        if (function.children[0]->return_type.id() != LogicalTypeId::INTEGER ||
            constant_expression.return_type.id() != LogicalTypeId::INTEGER ||
            constant_expression.value.IsNull() ||
            constant_expression.value.type().id() != LogicalTypeId::INTEGER) {
            error = "native grouped subtraction key requires exact non-null INTEGER operands";
            return false;
        }
        source_column =
            &function.children[0]->Cast<BoundColumnRefExpression>();
        subtraction_constant = &constant_expression;
        subtraction = true;
    } else if (StringUtil::CIEquals(function.function.name, "date_trunc")) {
        if (expression.return_type.id() != LogicalTypeId::TIMESTAMP ||
            function.children.size() != 2 ||
            function.children[0]->GetExpressionClass() !=
                ExpressionClass::BOUND_CONSTANT ||
            function.children[1]->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "native grouped date_trunc key requires date_trunc('minute', TIMESTAMP column)";
            return false;
        }
        auto &unit_expression =
            function.children[0]->Cast<BoundConstantExpression>();
        if (unit_expression.return_type.id() != LogicalTypeId::VARCHAR ||
            unit_expression.value.IsNull() ||
            unit_expression.value.type().id() != LogicalTypeId::VARCHAR ||
            !StringUtil::CIEquals(unit_expression.value.GetValue<string>(), "minute") ||
            function.children[1]->return_type.id() != LogicalTypeId::TIMESTAMP) {
            error = "native grouped date_trunc key supports only the minute unit over TIMESTAMP";
            return false;
        }
        source_column =
            &function.children[1]->Cast<BoundColumnRefExpression>();
    } else if (StringUtil::CIEquals(function.function.name, "minute")) {
        if (expression.return_type.id() != LogicalTypeId::BIGINT ||
            function.children.size() != 1 ||
            function.children[0]->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            function.children[0]->return_type.id() != LogicalTypeId::TIMESTAMP) {
            error = "native grouped minute key requires minute(direct TIMESTAMP) returning BIGINT";
            return false;
        }
        source_column =
            &function.children[0]->Cast<BoundColumnRefExpression>();
        extract_minute = true;
    } else {
        error = "native grouped expression key function is not in the strict native allowlist";
        return false;
    }

    idx_t scan_index = 0;
    if (!TryResolveGroupedScanBinding(scan_source, *source_column, get, scan_index,
                                     error)) {
        error = "native grouped expression input is outside the native scan: " + error;
        return false;
    }
    const auto &scan_type = NativeScanColumnType(get, scan_index);
    if (function.function.name == "-" && scan_type.id() != LogicalTypeId::INTEGER) {
        error = "native grouped subtraction input does not resolve to an INTEGER scan column";
        return false;
    }
    if (StringUtil::CIEquals(function.function.name, "date_trunc") &&
        scan_type.id() != LogicalTypeId::TIMESTAMP) {
        error = "native grouped date_trunc input does not resolve to a TIMESTAMP scan column";
        return false;
    }
    if (extract_minute && scan_type.id() != LogicalTypeId::TIMESTAMP) {
        error = "native grouped minute input does not resolve to a TIMESTAMP scan column";
        return false;
    }

    int32_t input_expression_type = 0;
    int32_t input_batch_type = 0;
    if (!TryMapExpressionScalarType(scan_type, input_expression_type,
                                    input_batch_type)) {
        error = "native grouped expression input type is not implemented: " +
                scan_type.ToString();
        return false;
    }
    const auto instruction_offset = expression_plan.expression_instructions.size();
    tqex_expression_instruction column_instruction {};
    column_instruction.opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
    column_instruction.result_type = input_expression_type;
    column_instruction.input_index = NumericCast<int32_t>(FindOrAddExpressionInput(
        expression_plan, scan_index, input_batch_type));
    expression_plan.expression_instructions.push_back(column_instruction);

    tqex_expression_instruction result_instruction {};
    if (subtraction) {
        tqex_expression_instruction constant_instruction {};
        constant_instruction.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
        constant_instruction.result_type = TQEX_EXPRESSION_SCALAR_INT32;
        constant_instruction.int64_value =
            subtraction_constant->value.GetValue<int32_t>();
        expression_plan.expression_instructions.push_back(constant_instruction);
        result_instruction.opcode = TQEX_EXPRESSION_OPCODE_SUBTRACT;
        result_instruction.result_type = TQEX_EXPRESSION_SCALAR_INT32;
    } else if (extract_minute) {
        result_instruction.opcode = TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE;
        result_instruction.result_type = TQEX_EXPRESSION_SCALAR_INT64;
    } else {
        result_instruction.opcode = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE;
        result_instruction.result_type = TQEX_EXPRESSION_SCALAR_TIMESTAMP;
    }
    expression_plan.expression_instructions.push_back(result_instruction);

    int32_t expression_type = 0;
    int32_t batch_type = 0;
    if (!TryMapExpressionScalarType(expression.return_type, expression_type, batch_type)) {
        error = "native grouped expression result type is not implemented: " +
                expression.return_type.ToString();
        return false;
    }
    (void)batch_type;
    tqex_expression_output_spec output {};
    output.instruction_offset = NumericCast<int64_t>(instruction_offset);
    output.instruction_count = NumericCast<int64_t>(
        expression_plan.expression_instructions.size() - instruction_offset);
    output.result_type = expression_type;
    expression_plan.expression_outputs.push_back(output);
    key_spec.runtime_source_index = expression_plan.runtime_input_count++;
    key_spec.logical_type = expression.return_type;
    expression_plan.expression_output_indices.push_back(
        key_spec.runtime_source_index);
    return true;
}

bool TryMapGroupedProjectionPermutation(
    const LogicalProjection &projection, const LogicalOperator &child,
    vector<idx_t> &sources, string &error) {
    const auto child_bindings =
        const_cast<LogicalOperator &>(child).GetColumnBindings();
    if (projection.expressions.size() != child_bindings.size()) {
        error = "native grouped output projection must preserve grouped arity";
        return false;
    }
    sources.clear();
    sources.reserve(projection.expressions.size());
    vector<bool> seen(child_bindings.size(), false);
    for (auto &projected : projection.expressions) {
        const auto *expression =
            StripInternalGroupedKeyWrappers(projected.get());
        if (!expression || expression->GetExpressionClass() !=
                               ExpressionClass::BOUND_COLUMN_REF) {
            error = "native grouped output projection must contain only direct grouped references";
            return false;
        }
        auto &reference = expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0) {
            error = "native grouped output projection contains a correlated reference";
            return false;
        }
        optional_idx source;
        for (idx_t child_index = 0; child_index < child_bindings.size();
             child_index++) {
            if (reference.binding == child_bindings[child_index]) {
                source = child_index;
                break;
            }
        }
        if (!source.IsValid() || seen[source.GetIndex()]) {
            error = "native grouped output projection must be a one-to-one permutation";
            return false;
        }
        seen[source.GetIndex()] = true;
        sources.push_back(source.GetIndex());
    }
    return true;
}

struct GroupedTopNScanShape {
    const LogicalTopN *top_n = nullptr;
    const LogicalProjection *projection = nullptr;
    const LogicalFilter *having_filter = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalFilter *residual_filter = nullptr;
    const LogicalGet *get = nullptr;
    idx_t source_table_index = 0;
    int64_t limit = -1;
    int64_t offset = 0;
    vector<idx_t> output_sources;
};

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

bool TryValidateFilteredUtf8Average(const NativePlan &plan,
                                    idx_t aggregate_index,
                                    const LogicalGet &get, string &error) {
    if (aggregate_index >= plan.grouped_aggregates.size()) {
        error = "native filtered AVG aggregate source is out of range";
        return false;
    }
    const auto &aggregate = plan.grouped_aggregates[aggregate_index];
    const auto &backend_spec = aggregate.backend_spec;
    if (backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
        backend_spec.scalar_type != TQEX_GROUPED_AGGREGATE_SCALAR_INT64 ||
        backend_spec.input_index < 0 ||
        NumericCast<idx_t>(backend_spec.input_index) !=
            aggregate.runtime_input_index) {
        error = "native filtered AVG must consume its exact UTF8_LENGTH runtime slot";
        return false;
    }

    const NativeStringTransformSpec *length_transform = nullptr;
    for (const auto &transform : plan.string_transforms) {
        if (transform.output_index != aggregate.runtime_input_index) {
            continue;
        }
        if (length_transform) {
            error = "native filtered AVG runtime slot is produced by multiple string transforms";
            return false;
        }
        length_transform = &transform;
    }
    if (!length_transform ||
        length_transform->kind != TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH ||
        length_transform->output_type.id() != LogicalTypeId::BIGINT ||
        length_transform->output_scalar_type != TQEX_BATCH_SCALAR_INT64) {
        error = "native filtered AVG requires an exact UTF8_LENGTH transform output";
        return false;
    }
    if (length_transform->input_index >= NativeScanColumnCount(get) ||
        NativeScanColumnType(get, length_transform->input_index).id() !=
            LogicalTypeId::VARCHAR) {
        error = "native filtered AVG UTF8_LENGTH source must be a direct VARCHAR scan column";
        return false;
    }

    for (const auto &transform : plan.string_transforms) {
        if (transform.kind ==
                TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN &&
            transform.input_index != length_transform->input_index) {
            error = "native filtered AVG and Referer-domain key must use the same direct VARCHAR column";
            return false;
        }
    }
    return true;
}

bool TryParseGroupedTopNScanShape(const LogicalOperator &root, GroupedTopNScanShape &shape,
                                  string &error) {
    const LogicalOperator *current = &root;
    if (current->type != LogicalOperatorType::LOGICAL_TOP_N) {
        error = "native grouped top-n scan requires a TOP_N root";
        return false;
    }
    if (current->children.size() != 1) {
        error = "native grouped top-n scan requires a unary TOP_N root";
        return false;
    }
    auto &top_n = current->Cast<LogicalTopN>();
    if (top_n.orders.size() != 1) {
        error = "native grouped top-n scan currently supports one ORDER BY key";
        return false;
    }
    if (top_n.limit < 0 || top_n.offset < 0 || top_n.limit > NATIVE_ORDERED_MAX_WINDOW ||
        top_n.offset > NATIVE_ORDERED_MAX_WINDOW ||
        top_n.limit > NATIVE_ORDERED_MAX_WINDOW - top_n.offset) {
        error = "native grouped top-n scan LIMIT plus OFFSET exceeds the 100000-row safety cap";
        return false;
    }
    shape.top_n = &top_n;
    shape.limit = NumericCast<int64_t>(top_n.limit);
    shape.offset = NumericCast<int64_t>(top_n.offset);

    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native grouped top-n scan requires a unary projection below TOP_N";
            return false;
        }
        auto &projection = current->Cast<LogicalProjection>();
        if (!shape.projection) {
            shape.projection = &projection;
        }
        vector<idx_t> next_sources;
        if (!TryMapGroupedProjectionPermutation(
                projection, *current->children[0], next_sources, error)) {
            return false;
        }
        if (shape.output_sources.empty()) {
            shape.output_sources = std::move(next_sources);
        } else {
            vector<idx_t> composed;
            composed.reserve(shape.output_sources.size());
            for (auto source : shape.output_sources) {
                if (source >= next_sources.size()) {
                    error = "native grouped projection permutation composition is out of range";
                    return false;
                }
                composed.push_back(next_sources[source]);
            }
            shape.output_sources = std::move(composed);
        }
        current = current->children[0].get();
    }
    if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1) {
            error = "native grouped HAVING filter must be unary";
            return false;
        }
        shape.having_filter = &current->Cast<LogicalFilter>();
        current = current->children[0].get();
    }
    const LogicalProjection *having_first_projection = nullptr;
    const LogicalProjection *having_last_projection = nullptr;
    if (!PeelGroupedIdentityProjectionChain(
            current, having_first_projection, having_last_projection,
            error)) {
        return false;
    }
    if (current->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "native grouped top-n scan requires a grouped aggregate child";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    if (shape.aggregate->groups.empty() || shape.aggregate->groups.size() > 8 ||
        shape.aggregate->expressions.empty()) {
        error = "native grouped top-n scan requires one to eight group keys and at least one aggregate";
        return false;
    }
    if (!TryValidateCanonicalGroupingSet(*shape.aggregate, error)) {
        return false;
    }
    const auto grouped_arity = shape.aggregate->groups.size() +
                               shape.aggregate->expressions.size();
    if (shape.output_sources.empty()) {
        shape.output_sources.reserve(grouped_arity);
        for (idx_t source = 0; source < grouped_arity; source++) {
            shape.output_sources.push_back(source);
        }
    } else if (shape.output_sources.size() != grouped_arity) {
        error = "native grouped output projection arity differs from the aggregate";
        return false;
    }
    (void)having_first_projection;
    (void)having_last_projection;

    const auto *scan_source = current->children[0].get();
    const LogicalProjection *scan_first_projection = nullptr;
    const LogicalProjection *scan_last_projection = nullptr;
    if (!PeelGroupedIdentityProjectionChain(
            scan_source, scan_first_projection, scan_last_projection, error)) {
        return false;
    }
    if (scan_source->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (scan_source->children.size() != 1 ||
            scan_source->children[0]->type != LogicalOperatorType::LOGICAL_GET) {
            error = "native grouped top-n residual filter must be unary over a base-table scan";
            return false;
        }
        auto &filter = scan_source->Cast<LogicalFilter>();
        if (filter.expressions.empty()) {
            error = "native grouped top-n residual filter has no predicate";
            return false;
        }
        shape.residual_filter = &filter;
        scan_source = scan_source->children[0].get();
    }
    if (scan_source->type != LogicalOperatorType::LOGICAL_GET) {
        error = "native grouped top-n scan requires a base-table scan";
        return false;
    }
    shape.get = &scan_source->Cast<LogicalGet>();
    shape.source_table_index = scan_first_projection ? scan_first_projection->table_index
                                                     : shape.get->table_index;
    (void)scan_first_projection;
    (void)scan_last_projection;
    return true;
}

bool TryParseGroupedCountHaving(const GroupedTopNScanShape &shape,
                                idx_t &sql_aggregate_index,
                                int64_t &greater_than, string &error) {
    if (!shape.having_filter || !shape.aggregate) {
        return false;
    }
    if (shape.having_filter->expressions.size() != 1 ||
        shape.having_filter->children.size() != 1) {
        error = "native grouped HAVING requires exactly one predicate";
        return false;
    }
    auto &predicate = *shape.having_filter->expressions[0];
    if (predicate.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        error = "native grouped HAVING supports only COUNT(*) > BIGINT constant";
        return false;
    }
    auto &comparison = predicate.Cast<BoundComparisonExpression>();
    const auto *left = StripInternalGroupedKeyWrappers(comparison.left.get());
    if (comparison.GetExpressionType() != ExpressionType::COMPARE_GREATERTHAN ||
        !left || left->GetExpressionClass() !=
                     ExpressionClass::BOUND_COLUMN_REF ||
        comparison.right->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        error = "native grouped HAVING supports only COUNT(*) > BIGINT constant";
        return false;
    }
    auto &constant = comparison.right->Cast<BoundConstantExpression>();
    if (constant.return_type.id() != LogicalTypeId::BIGINT ||
        constant.value.IsNull() ||
        constant.value.type().id() != LogicalTypeId::BIGINT) {
        error = "native grouped HAVING threshold must be a non-null BIGINT constant";
        return false;
    }
    auto &reference = left->Cast<BoundColumnRefExpression>();
    if (reference.depth != 0) {
        error = "native grouped HAVING contains a correlated reference";
        return false;
    }
    const auto child_bindings = const_cast<LogicalOperator &>(
        *shape.having_filter->children[0]).GetColumnBindings();
    optional_idx source;
    for (idx_t child_index = 0; child_index < child_bindings.size();
         child_index++) {
        if (reference.binding == child_bindings[child_index]) {
            source = child_index;
            break;
        }
    }
    const auto group_key_count = shape.aggregate->groups.size();
    if (!source.IsValid() || source.GetIndex() < group_key_count) {
        error = "native grouped HAVING reference is not an aggregate output";
        return false;
    }
    sql_aggregate_index = source.GetIndex() - group_key_count;
    if (sql_aggregate_index >= shape.aggregate->expressions.size() ||
        shape.aggregate->expressions[sql_aggregate_index]
                ->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        error = "native grouped HAVING aggregate reference is out of range";
        return false;
    }
    auto &aggregate = shape.aggregate->expressions[sql_aggregate_index]
                          ->Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(aggregate.function.name, "count_star") ||
        !aggregate.children.empty() || aggregate.IsDistinct() ||
        aggregate.filter || aggregate.order_bys) {
        error = "native grouped HAVING aggregate must be canonical COUNT(*)";
        return false;
    }
    greater_than = constant.value.GetValue<int64_t>();
    return true;
}

NativePlanCandidate LowerGroupedTopNScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    GroupedTopNScanShape shape;
    string error;
    if (!TryParseGroupedTopNScanShape(root, shape, error)) {
        return Unsupported(root, error);
    }

    auto &top_n = *shape.top_n;
    auto *projection = shape.projection;
    auto &aggregate_op = *shape.aggregate;
    auto &get = *shape.get;
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        return Unsupported(get,
                           "native grouped top-n requires a base-table sequential scan without sampling");
    }

    NativePlan grouped_expression_plan;
    grouped_expression_plan.runtime_input_count = NativeScanColumnCount(get);
    vector<NativeGroupedKeySpec> grouped_keys;
    grouped_keys.reserve(aggregate_op.groups.size());
    for (idx_t group_index = 0; group_index < aggregate_op.groups.size();
         group_index++) {
        const auto *group_expression = StripInternalGroupedKeyWrappers(
            aggregate_op.groups[group_index].get());
        const auto group_path =
            "AGGREGATE/groups[" + std::to_string(group_index) + "]";
        NativeGroupedKeySpec key_spec;
        if (group_expression &&
            group_expression->GetExpressionClass() ==
                ExpressionClass::BOUND_COLUMN_REF) {
            auto &group_ref =
                group_expression->Cast<BoundColumnRefExpression>();
            idx_t scan_index = 0;
            if (!TryResolveGroupedScanBinding(*aggregate_op.children[0], group_ref,
                                             get, scan_index, error)) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native grouped top-n group key is outside the native scan: " +
                        error,
                    group_path);
            }
            key_spec.runtime_source_index = scan_index;
            key_spec.logical_type = NativeScanColumnType(get, scan_index);
        } else if (group_expression &&
                   group_expression->GetExpressionClass() ==
                       ExpressionClass::BOUND_CASE) {
            if (!TryLowerStringCaseKey(
                    *group_expression, *aggregate_op.children[0], get,
                    grouped_expression_plan, key_spec, error)) {
                return UnsupportedExpression(aggregate_op, error, group_path);
            }
        } else if (grouped_expression_plan.string_case) {
            return UnsupportedExpression(
                aggregate_op,
                "native string CASE cannot be combined with another derived grouped-key family",
                group_path);
        } else if (!group_expression ||
                   !TryLowerGroupedExpressionKey(
                       *group_expression, *aggregate_op.children[0], get,
                       grouped_expression_plan, key_spec, error)) {
            return UnsupportedExpression(
                aggregate_op,
                error.empty()
                    ? "native grouped top-n group key expression is not implemented"
                    : error,
                group_path);
        }
        if (!TryMapEncodedGroupKeyScalarType(
                key_spec.logical_type, key_spec.encoder_scalar_type)) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped top-n group key type is not implemented: " +
                    key_spec.logical_type.ToString(),
                group_path);
        }
        grouped_keys.push_back(std::move(key_spec));
    }
    const auto group_key_count = grouped_keys.size();
    const auto &first_group_key = grouped_keys[0];

    const auto &order_spec = top_n.orders[0];
    if (order_spec.type != OrderType::DESCENDING && order_spec.type != OrderType::ASCENDING) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped top-n scan requires a directional ORDER BY",
                                     "TOP_N/ordering[0]");
    }
    const auto *order_expression =
        StripInternalGroupedKeyWrappers(order_spec.expression.get());
    if (!order_expression || order_expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped top-n ORDER BY key must be a column reference",
                                     "TOP_N/ordering[0]");
    }
    auto &order_ref = order_expression->Cast<BoundColumnRefExpression>();
    const auto order_table_index = projection ? projection->table_index
                                              : aggregate_op.aggregate_index;
    if (order_ref.depth != 0 || order_ref.binding.table_index != order_table_index ||
        order_ref.binding.column_index >= shape.output_sources.size()) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped top-n ORDER BY key is outside the projection",
                                     "TOP_N/ordering[0]");
    }
    const auto order_source =
        shape.output_sources[order_ref.binding.column_index];
    if (group_key_count > 1) {
        if (order_source < group_key_count) {
            if (grouped_keys[order_source]
                    .logical_type.id() == LogicalTypeId::VARCHAR) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native composite grouped top-n cannot ORDER BY a VARCHAR tuple component",
                    "TOP_N/ordering[0]");
            }
            return UnsupportedExpression(
                aggregate_op,
                "native composite grouped top-n cannot ORDER BY a tuple component until resident composite gather is available",
                "TOP_N/ordering[0]");
        }
        if (shape.limit > NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS) {
            return UnsupportedExpression(
                top_n,
                "native composite grouped top-n output window exceeds the 4096-row safety cap",
                "TOP_N/limit");
        }
    } else if (first_group_key.logical_type.id() == LogicalTypeId::VARCHAR) {
        if (order_source == 0) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped top-n cannot ORDER BY the VARCHAR group key until resident string gather is available",
                "TOP_N/ordering[0]");
        }
        if (shape.limit > NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS) {
            return UnsupportedExpression(
                top_n,
                "native grouped top-n VARCHAR output window exceeds the 4096-row safety cap",
                "TOP_N/limit");
        }
    }
    if (root.types.size() != group_key_count + aggregate_op.expressions.size()) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped top-n output arity does not match its keys and aggregates",
            "TOP_N/PROJECTION/AGGREGATE");
    }

    NativePlan grouped_filter_plan;
    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "TOP_N/PROJECTION/AGGREGATE/GET/table_filter");
            return result;
        }
        string filter_error;
        if (NativeScanColumnType(get, scan_index.GetIndex()).id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(), grouped_filter_plan,
                                          filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                    "TOP_N/PROJECTION/AGGREGATE/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(),
            NativeScanColumnType(get, scan_index.GetIndex()), grouped_filter_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                "TOP_N/PROJECTION/AGGREGATE/GET/table_filter");
            return result;
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (grouped_filter_plan.filter_clauses.size() >
            NATIVE_GROUPED_FILTER_MAX_CLAUSES) {
            return UnsupportedExpression(
                get,
                "native grouped residual filter exceeds the 64-clause safety cap",
                "TOP_N/PROJECTION/AGGREGATE/GET/table_filter");
        }
        if (!ConjoinNativeFilterRoot(grouped_filter_plan, next, filter_root,
                                     filter_error)) {
            return UnsupportedExpression(
                get, filter_error,
                "TOP_N/PROJECTION/AGGREGATE/GET/table_filter");
        }
    }
    if (shape.residual_filter) {
        for (idx_t expression_index = 0;
             expression_index < shape.residual_filter->expressions.size();
             expression_index++) {
            string filter_error;
            const auto next = AppendNativeResidualFilter(
                *shape.residual_filter->expressions[expression_index], get,
                grouped_filter_plan, filter_error);
            const auto filter_path =
                "TOP_N/PROJECTION/AGGREGATE/FILTER/expression[" +
                std::to_string(expression_index) + "]";
            if (next == NATIVE_FILTER_ERROR) {
                return UnsupportedExpression(*shape.residual_filter,
                                             filter_error, filter_path);
            }
            if (!ConjoinNativeFilterRoot(grouped_filter_plan, next,
                                         filter_root, filter_error)) {
                return UnsupportedExpression(*shape.residual_filter,
                                             filter_error, filter_path);
            }
        }
    }
    grouped_filter_plan.filter_root_index = filter_root;

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::GROUPED_AGGREGATE_SCAN;
    native_plan->types = root.types;
    native_plan->scan = std::move(scan);
    native_plan->grouped_group_key_input_index =
        first_group_key.runtime_source_index;
    native_plan->grouped_group_key_type = first_group_key.logical_type;
    native_plan->grouped_group_key_scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    native_plan->grouped_group_key_encoder_scalar_type =
        first_group_key.encoder_scalar_type;
    native_plan->grouped_keys = std::move(grouped_keys);
    auto &scan_bind_data = get.bind_data->Cast<TableScanBindData>();
    const auto total_rows = NumericCast<int64_t>(
        scan_bind_data.table.GetStorage().GetTotalRows());
    if (total_rows > NATIVE_GROUPED_MAX_GROUPS) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped top-n scan exceeds the 10000000-group safety capacity",
            "AGGREGATE/groups[0]");
    }
    native_plan->grouped_group_count = std::max<int64_t>(total_rows, 1);
    native_plan->grouped_limit = shape.limit;
    native_plan->grouped_offset = shape.offset;
    native_plan->expression_instructions =
        std::move(grouped_expression_plan.expression_instructions);
    native_plan->expression_outputs =
        std::move(grouped_expression_plan.expression_outputs);
    native_plan->expression_input_indices =
        std::move(grouped_expression_plan.expression_input_indices);
    native_plan->expression_input_scalar_types =
        std::move(grouped_expression_plan.expression_input_scalar_types);
    native_plan->expression_output_indices =
        std::move(grouped_expression_plan.expression_output_indices);
    native_plan->string_case = std::move(grouped_expression_plan.string_case);
    native_plan->string_transforms =
        std::move(grouped_expression_plan.string_transforms);
    native_plan->runtime_input_count = grouped_expression_plan.runtime_input_count;
    native_plan->requires_group_key_encoding = true;
    native_plan->grouped_output_sources = shape.output_sources;
    native_plan->grouped_order_sources = {order_source};
    native_plan->grouped_order_descending = {order_spec.type == OrderType::DESCENDING ? 1 : 0};
    native_plan->grouped_order_nulls_first = {
        order_spec.null_order == OrderByNullType::NULLS_FIRST ? 1 : 0};
    native_plan->filter_clauses = std::move(grouped_filter_plan.filter_clauses);
    native_plan->filter_input_indices = std::move(grouped_filter_plan.filter_input_indices);
    native_plan->filter_input_scalar_types =
        std::move(grouped_filter_plan.filter_input_scalar_types);
    native_plan->filter_root_index = grouped_filter_plan.filter_root_index;
    native_plan->string_filters = std::move(grouped_filter_plan.string_filters);

    native_plan->grouped_aggregates.reserve(aggregate_op.expressions.size());
    for (idx_t aggregate_index = 0; aggregate_index < aggregate_op.expressions.size();
         aggregate_index++) {
        auto &expression = *aggregate_op.expressions[aggregate_index];
        if (expression.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return UnsupportedExpression(
                aggregate_op, "native grouped top-n aggregate is not bound",
                "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]");
        }
        auto &aggregate = expression.Cast<BoundAggregateExpression>();
        NativeGroupedAggregateSpec grouped_spec;
        if (!TryLowerGroupedAggregateSpec(
                aggregate, get, *aggregate_op.children[0], *native_plan,
                grouped_spec, error)) {
            return UnsupportedExpression(
                aggregate_op, error,
                "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]");
        }
        if (!grouped_spec.string_min) {
            native_plan->grouped_numeric_aggregate_output_indices.push_back(
                aggregate_index);
        }
        native_plan->grouped_aggregates.push_back(std::move(grouped_spec));
    }
    if (native_plan->grouped_output_sources.size() != root.types.size()) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped output projection/type arity is inconsistent",
            "TOP_N/PROJECTION");
    }
    for (idx_t output_index = 0;
         output_index < native_plan->grouped_output_sources.size();
         output_index++) {
        const auto source = native_plan->grouped_output_sources[output_index];
        LogicalType source_type;
        if (source < group_key_count) {
            source_type = native_plan->grouped_keys[source].logical_type;
        } else {
            const auto aggregate_index = source - group_key_count;
            if (aggregate_index >= native_plan->grouped_aggregates.size()) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native grouped output projection source is out of range",
                    "TOP_N/PROJECTION");
            }
            source_type =
                native_plan->grouped_aggregates[aggregate_index].result_type;
        }
        if (root.types[output_index] != source_type) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped output projection type differs from its source",
                "TOP_N/PROJECTION");
        }
    }
    if (shape.having_filter && native_plan->string_transforms.empty()) {
        return UnsupportedExpression(
            *shape.having_filter,
            "native post-aggregate HAVING is admitted only for the string transform AVG path",
            "TOP_N/PROJECTION/FILTER");
    }
    if (!native_plan->string_transforms.empty()) {
        if (shape.limit > NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS) {
            return UnsupportedExpression(
                top_n,
                "native string transform grouped output window exceeds the 4096-row safety cap",
                "TOP_N/limit");
        }
        if (order_source < group_key_count) {
            return UnsupportedExpression(
                top_n,
                "native string transform grouped path requires ORDER BY AVG output",
                "TOP_N/ordering[0]");
        }
        const auto order_sql_aggregate_index = order_source - group_key_count;
        if (order_sql_aggregate_index >=
            native_plan->grouped_aggregates.size()) {
            return UnsupportedExpression(
                top_n, "native string transform AVG order source is out of range",
                "TOP_N/ordering[0]");
        }
        if (!TryValidateFilteredUtf8Average(
                *native_plan, order_sql_aggregate_index, get, error)) {
            return UnsupportedExpression(
                top_n, error,
                "TOP_N/ordering[0]");
        }

        optional_idx count_star_aggregate;
        for (idx_t aggregate_index = 0;
             aggregate_index < native_plan->grouped_aggregates.size();
             aggregate_index++) {
            if (native_plan->grouped_aggregates[aggregate_index]
                    .backend_spec.kind ==
                TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
                count_star_aggregate = aggregate_index;
                break;
            }
        }
        if (!count_star_aggregate.IsValid()) {
            return UnsupportedExpression(
                aggregate_op,
                "native string transform grouped AVG path requires COUNT(*)",
                "AGGREGATE");
        }
        int64_t having_threshold = -1;
        idx_t having_sql_aggregate_index = count_star_aggregate.GetIndex();
        if (shape.having_filter &&
            !TryParseGroupedCountHaving(
                shape, having_sql_aggregate_index, having_threshold, error)) {
            return UnsupportedExpression(*shape.having_filter, error,
                                         "TOP_N/PROJECTION/FILTER");
        }
        if (having_sql_aggregate_index >=
                native_plan->grouped_aggregates.size() ||
            native_plan->grouped_aggregates[having_sql_aggregate_index]
                    .backend_spec.kind !=
                TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
            return UnsupportedExpression(
                aggregate_op,
                "native string transform HAVING source is not COUNT(*)",
                "TOP_N/PROJECTION/FILTER");
        }
        native_plan->grouped_filtered_topn = true;
        native_plan->grouped_having_count_aggregate_index =
            having_sql_aggregate_index;
        native_plan->grouped_order_avg_aggregate_index =
            order_sql_aggregate_index;
        native_plan->grouped_having_count_greater_than = having_threshold;
    }
    bool has_string_min = false;
    for (auto &aggregate : native_plan->grouped_aggregates) {
        has_string_min = has_string_min || aggregate.string_min;
    }
    if (has_string_min &&
        shape.limit > NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS) {
        return UnsupportedExpression(
            top_n,
            "native grouped string MIN output window exceeds the 4096-row safety cap",
            "TOP_N/limit");
    }
    if (native_plan->grouped_order_sources.size() != 1) {
        return UnsupportedExpression(
            top_n,
            "native encoded grouped top-n requires exactly one ORDER BY source",
            "TOP_N/ordering");
    }
    if (order_source < group_key_count) {
        if (group_key_count != 1 ||
            first_group_key.logical_type.id() == LogicalTypeId::VARCHAR) {
            return UnsupportedExpression(
                top_n,
                "native encoded grouped top-n ORDER BY supports only one fixed-width group key",
                "TOP_N/ordering[0]");
        }
    } else {
        const auto order_aggregate_index = order_source - group_key_count;
        if (order_aggregate_index >= native_plan->grouped_aggregates.size()) {
            return UnsupportedExpression(
                top_n,
                "native encoded grouped top-n ORDER BY aggregate is out of range",
                "TOP_N/ordering[0]");
        }
        const auto &order_aggregate =
            native_plan->grouped_aggregates[order_aggregate_index];
        if (order_aggregate.string_min) {
            return UnsupportedExpression(
                top_n,
                "native encoded grouped top-n cannot ORDER BY a VARCHAR aggregate",
                "TOP_N/ordering[0]");
        }
        const auto order_kind = order_aggregate.backend_spec.kind;
        if (!native_plan->grouped_filtered_topn &&
            order_kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
            order_kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE &&
            order_kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
            return UnsupportedExpression(
                top_n,
                "native encoded grouped top-n ORDER BY currently supports COUNT aggregates only",
                "TOP_N/ordering[0]");
        }
    }

    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete grouped TOP_N aggregate scan lowered for native ATen execution",
        shape.residual_filter ? "TOP_N/PROJECTION/AGGREGATE/FILTER/GET"
                              : "TOP_N/PROJECTION/AGGREGATE/GET");
    return result;
}

NativePlanCandidate LowerGroupedUnorderedLimitScan(const LogicalOperator &root) {
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION ||
        root.children.size() != 1 ||
        root.children[0]->type != LogicalOperatorType::LOGICAL_LIMIT ||
        root.children[0]->children.size() != 1) {
        return Unsupported(
            root,
            "native grouped unordered LIMIT requires PROJECTION over LIMIT");
    }
    auto &projection = root.Cast<LogicalProjection>();
    auto &limit = root.children[0]->Cast<LogicalLimit>();
    vector<idx_t> output_sources;
    string error;
    if (!TryMapGroupedProjectionPermutation(
            projection, limit, output_sources, error)) {
        return UnsupportedExpression(
            projection, error, "PROJECTION/expression[0]");
    }
    auto *aggregate_source = limit.children[0].get();
    while (aggregate_source->type ==
           LogicalOperatorType::LOGICAL_PROJECTION) {
        if (aggregate_source->children.size() != 1) {
            return Unsupported(
                *aggregate_source,
                "native grouped unordered LIMIT requires unary internal projections");
        }
        vector<idx_t> next_sources;
        auto &inner_projection =
            aggregate_source->Cast<LogicalProjection>();
        if (!TryMapGroupedProjectionPermutation(
                inner_projection, *aggregate_source->children[0],
                next_sources, error)) {
            return UnsupportedExpression(
                inner_projection, error,
                "PROJECTION/LIMIT/PROJECTION/expression[0]");
        }
        vector<idx_t> composed;
        composed.reserve(output_sources.size());
        for (auto source : output_sources) {
            if (source >= next_sources.size()) {
                return UnsupportedExpression(
                    inner_projection,
                    "native grouped unordered LIMIT projection composition is out of range",
                    "PROJECTION/LIMIT/PROJECTION");
            }
            composed.push_back(next_sources[source]);
        }
        output_sources = std::move(composed);
        aggregate_source = aggregate_source->children[0].get();
    }
    if (aggregate_source->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        aggregate_source->children.size() != 1) {
        return Unsupported(
            *aggregate_source,
            "native grouped unordered LIMIT requires a direct grouped aggregate over one scan");
    }

    int64_t limit_value = -1;
    int64_t offset_value = 0;
    if (!TryExtractConstantLimit(limit.limit_val, limit_value, error, "LIMIT")) {
        return UnsupportedExpression(limit, error, "PROJECTION/LIMIT");
    }
    if (limit.offset_val.Type() != LimitNodeType::UNSET &&
        !TryExtractConstantLimit(limit.offset_val, offset_value, error, "OFFSET")) {
        return UnsupportedExpression(limit, error, "PROJECTION/LIMIT");
    }
    if (limit_value < 0 || offset_value < 0 ||
        limit_value > NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS) {
        return UnsupportedExpression(
            limit,
            "native grouped unordered LIMIT output window exceeds the 4096-row safety cap",
            "PROJECTION/LIMIT");
    }
    if (offset_value > NATIVE_ORDERED_MAX_WINDOW ||
        limit_value > NATIVE_ORDERED_MAX_WINDOW - offset_value) {
        return UnsupportedExpression(
            limit,
            "native grouped unordered LIMIT plus OFFSET exceeds the 100000-row safety cap",
            "PROJECTION/LIMIT");
    }

    auto &aggregate_op = aggregate_source->Cast<LogicalAggregate>();
    const LogicalOperator *scan_source = aggregate_op.children[0].get();
    const LogicalProjection *scan_first_projection = nullptr;
    const LogicalProjection *scan_last_projection = nullptr;
    if (!PeelGroupedIdentityProjectionChain(
            scan_source, scan_first_projection, scan_last_projection,
            error)) {
        return UnsupportedExpression(
            aggregate_op, error,
            "PROJECTION/LIMIT/AGGREGATE/PROJECTION");
    }
    if (scan_source->type != LogicalOperatorType::LOGICAL_GET) {
        return Unsupported(
            *scan_source,
            "native grouped unordered LIMIT requires a base-table scan");
    }
    auto &get = scan_source->Cast<LogicalGet>();
    if (aggregate_op.groups.size() != 2 ||
        aggregate_op.expressions.size() != 1) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped unordered LIMIT supports exactly two group keys and COUNT(*)",
            "PROJECTION/LIMIT/AGGREGATE");
    }
    if (!TryValidateCanonicalGroupingSet(aggregate_op, error)) {
        return UnsupportedExpression(
            aggregate_op, error,
            "PROJECTION/LIMIT/AGGREGATE");
    }
    if (get.function.name != "seq_scan" || !get.function.function ||
        !get.bind_data || get.dynamic_filters ||
        get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty() ||
        !get.table_filters.filters.empty()) {
        return Unsupported(
            get,
            "native grouped unordered LIMIT requires an unfiltered base-table sequential scan");
    }

    if (output_sources.size() != 3) {
        return UnsupportedExpression(
            projection,
            "native grouped unordered LIMIT output arity must be three",
            "PROJECTION");
    }

    vector<NativeGroupedKeySpec> grouped_keys;
    grouped_keys.reserve(2);
    vector<bool> required_scan_columns(NativeScanColumnCount(get), false);
    idx_t required_scan_column_count = 0;
    for (idx_t group_index = 0; group_index < aggregate_op.groups.size();
         group_index++) {
        auto &group_expression = *aggregate_op.groups[group_index];
        if (group_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped unordered LIMIT keys must be direct grouped references",
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        auto &group_ref = group_expression.Cast<BoundColumnRefExpression>();
        idx_t scan_index = 0;
        if (!TryResolveGroupedScanBinding(
                *aggregate_op.children[0], group_ref, get, scan_index, error)) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped unordered LIMIT key is outside the scan: " + error,
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        NativeGroupedKeySpec key_spec;
        key_spec.runtime_source_index = scan_index;
        key_spec.logical_type = NativeScanColumnType(get, scan_index);
        if (!TryMapEncodedGroupKeyScalarType(
                key_spec.logical_type, key_spec.encoder_scalar_type)) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped unordered LIMIT key type is unsupported: " +
                    key_spec.logical_type.ToString(),
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        if (!required_scan_columns[scan_index]) {
            required_scan_columns[scan_index] = true;
            required_scan_column_count++;
        }
        grouped_keys.push_back(std::move(key_spec));
    }
    if (grouped_keys[0].logical_type.id() != LogicalTypeId::BIGINT ||
        grouped_keys[1].logical_type.id() != LogicalTypeId::VARCHAR) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped unordered LIMIT requires BIGINT and VARCHAR group keys",
            "AGGREGATE/groups");
    }
    if (required_scan_column_count != NativeScanColumnCount(get)) {
        return UnsupportedExpression(
            get,
            "native grouped unordered LIMIT scan exposes an unused column",
            "PROJECTION/LIMIT/AGGREGATE/GET");
    }

    auto &aggregate_expression = *aggregate_op.expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
        ExpressionClass::BOUND_AGGREGATE) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped unordered LIMIT aggregate is not bound",
            "AGGREGATE/expression[0]");
    }
    auto &aggregate = aggregate_expression.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(aggregate.function.name, "count_star") ||
        !aggregate.children.empty() || aggregate.IsDistinct() ||
        aggregate.filter || aggregate.order_bys) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped unordered LIMIT supports canonical COUNT(*) only",
            "AGGREGATE/expression[0]");
    }

    vector<LogicalType> output_types;
    output_types.reserve(projection.expressions.size());
    for (auto &expression : projection.expressions) {
        output_types.push_back(expression->return_type);
    }
    const vector<LogicalType> source_types = {
        grouped_keys[0].logical_type,
        grouped_keys[1].logical_type,
        aggregate.return_type,
    };
    for (idx_t output_index = 0; output_index < output_sources.size();
         output_index++) {
        if (output_sources[output_index] >= source_types.size() ||
            output_types[output_index] !=
                source_types[output_sources[output_index]]) {
            return UnsupportedExpression(
                projection,
                "native grouped unordered LIMIT output type differs from its source",
                "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::GROUPED_AGGREGATE_SCAN;
    native_plan->types = std::move(output_types);
    native_plan->runtime_input_count = NativeScanColumnCount(get);
    native_plan->grouped_group_key_input_index =
        grouped_keys[0].runtime_source_index;
    native_plan->grouped_group_key_type = grouped_keys[0].logical_type;
    native_plan->grouped_group_key_scalar_type =
        TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    native_plan->grouped_group_key_encoder_scalar_type =
        grouped_keys[0].encoder_scalar_type;
    native_plan->grouped_keys = std::move(grouped_keys);
    native_plan->grouped_limit = limit_value;
    native_plan->grouped_offset = offset_value;
    native_plan->grouped_unordered_limit = true;
    native_plan->requires_group_key_encoding = true;
    native_plan->grouped_output_sources = std::move(output_sources);

    NativeGroupedAggregateSpec grouped_spec;
    if (!TryLowerGroupedAggregateSpec(
            aggregate, get, *aggregate_op.children[0], *native_plan,
            grouped_spec, error) || grouped_spec.string_min ||
        grouped_spec.backend_spec.kind !=
            TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
        return UnsupportedExpression(
            aggregate_op,
            error.empty()
                ? "native grouped unordered LIMIT COUNT(*) lowering is invalid"
                : error,
            "AGGREGATE/expression[0]");
    }
    native_plan->grouped_aggregates.push_back(std::move(grouped_spec));
    native_plan->grouped_numeric_aggregate_output_indices.push_back(0);

    auto &scan_bind_data = get.bind_data->Cast<TableScanBindData>();
    const auto total_rows = NumericCast<int64_t>(
        scan_bind_data.table.GetStorage().GetTotalRows());
    if (total_rows > NATIVE_GROUPED_MAX_GROUPS) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped unordered LIMIT exceeds the 10000000-group safety capacity",
            "AGGREGATE/groups");
    }
    // CreateGroupedBounded allocates only its small initial capacity. Keep the
    // query-level ceiling available for transaction-local rows without
    // preallocating the full ten-million-group state.
    native_plan->grouped_group_count = NATIVE_GROUPED_MAX_GROUPS;

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    native_plan->scan = std::move(scan);
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;
    (void)scan_first_projection;
    (void)scan_last_projection;

    NativePlanCandidate result;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "grouped unordered LIMIT uses resident discovery-order dense ids",
        "PROJECTION/LIMIT/AGGREGATE/GET");
    return result;
}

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

idx_t FindOrAddFilterInput(NativePlan &plan, idx_t scan_index, int32_t scalar_type) {
    for (idx_t index = 0; index < plan.filter_input_indices.size(); index++) {
        if (plan.filter_input_indices[index] == scan_index) {
            return index;
        }
    }
    plan.filter_input_indices.push_back(scan_index);
    plan.filter_input_scalar_types.push_back(scalar_type);
    return plan.filter_input_indices.size() - 1;
}

int32_t FilterBatchScalarType(int32_t filter_scalar_type) {
    if (filter_scalar_type == TQEX_FILTER_SCALAR_DATE) {
        return TQEX_BATCH_SCALAR_INT32;
    }
    if (filter_scalar_type == TQEX_FILTER_SCALAR_TIMESTAMP) {
        return TQEX_BATCH_SCALAR_INT64;
    }
    return filter_scalar_type;
}

int32_t AppendNativeFilter(const TableFilter &filter, idx_t filter_column,
                           const LogicalType &column_type, NativePlan &plan,
                           string &error) {
    if (filter.filter_type == TableFilterType::OPTIONAL_FILTER) {
        // DuckDB uses these as dynamic scan-pruning hints (for example, TOP N
        // bounds). Skipping them cannot change query correctness.
        return NATIVE_FILTER_IGNORED;
    }
    int32_t scalar_type;
    if (!TryMapFilterScalarType(column_type, scalar_type)) {
        error = "native filter input type is not implemented: " + column_type.ToString() +
                " (" + filter.DebugToString() + ")";
        return -1;
    }
    const auto dense_column = NumericCast<int32_t>(
        FindOrAddFilterInput(plan, filter_column, FilterBatchScalarType(scalar_type)));
    NativeFilterClauseSpec clause;
    clause.column_index = dense_column;
    clause.scalar_type = scalar_type;
    switch (filter.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON: {
        auto &constant_filter = filter.Cast<ConstantFilter>();
        clause.kind = TQEX_FILTER_CLAUSE_COMPARE;
        if (!TryMapFilterComparison(constant_filter.comparison_type, clause.compare_kind)) {
            error = "native filter comparison is not implemented";
            return -1;
        }
        clause.scalar_value = constant_filter.constant.DefaultCastAs(column_type);
        break;
    }
    case TableFilterType::IS_NULL:
        clause.kind = TQEX_FILTER_CLAUSE_IS_NULL;
        break;
    case TableFilterType::IS_NOT_NULL:
        clause.kind = TQEX_FILTER_CLAUSE_IS_NOT_NULL;
        break;
    case TableFilterType::IN_FILTER: {
        auto &in_filter = filter.Cast<InFilter>();
        clause.kind = TQEX_FILTER_CLAUSE_IN;
        clause.in_values.reserve(in_filter.values.size());
        for (auto &value : in_filter.values) {
            clause.in_values.push_back(value.DefaultCastAs(column_type));
        }
        break;
    }
    case TableFilterType::CONJUNCTION_AND:
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionFilter *conjunction = nullptr;
        if (filter.filter_type == TableFilterType::CONJUNCTION_AND) {
            conjunction = &filter.Cast<ConjunctionAndFilter>();
        } else {
            conjunction = &filter.Cast<ConjunctionOrFilter>();
        }
        if (conjunction->child_filters.empty()) {
            error = "native filter conjunction is empty";
            return -1;
        }
        int32_t current = NATIVE_FILTER_IGNORED;
        for (idx_t child = 0; child < conjunction->child_filters.size(); child++) {
            const auto right = AppendNativeFilter(*conjunction->child_filters[child],
                                                  filter_column, column_type, plan, error);
            if (right == NATIVE_FILTER_ERROR) {
                return NATIVE_FILTER_ERROR;
            }
            if (right == NATIVE_FILTER_IGNORED) {
                if (filter.filter_type == TableFilterType::CONJUNCTION_OR) {
                    error = "native OR filter cannot contain an optional dynamic filter";
                    return NATIVE_FILTER_ERROR;
                }
                continue;
            }
            if (current == NATIVE_FILTER_IGNORED) {
                current = right;
                continue;
            }
            NativeFilterClauseSpec parent;
            parent.kind = filter.filter_type == TableFilterType::CONJUNCTION_AND
                              ? TQEX_FILTER_CLAUSE_AND
                              : TQEX_FILTER_CLAUSE_OR;
            parent.left_index = current;
            parent.right_index = right;
            plan.filter_clauses.push_back(std::move(parent));
            current = NumericCast<int32_t>(plan.filter_clauses.size() - 1);
        }
        return current;
    }
    default:
        error = "pushed filter kind is not implemented in LibTorch/ATen";
        return -1;
    }
    plan.filter_clauses.push_back(std::move(clause));
    return NumericCast<int32_t>(plan.filter_clauses.size() - 1);
}

int32_t AppendNativeFilterParent(NativePlan &plan, int32_t kind,
                                 int32_t left, int32_t right,
                                 string &error) {
    if (left < 0 || right < 0) {
        error = "native residual filter parent is missing a child";
        return NATIVE_FILTER_ERROR;
    }
    if (plan.filter_clauses.size() >= NATIVE_GROUPED_FILTER_MAX_CLAUSES) {
        error = "native grouped residual filter exceeds the 64-clause safety cap";
        return NATIVE_FILTER_ERROR;
    }
    NativeFilterClauseSpec parent;
    parent.kind = kind;
    parent.left_index = left;
    parent.right_index = right;
    plan.filter_clauses.push_back(std::move(parent));
    return NumericCast<int32_t>(plan.filter_clauses.size() - 1);
}

bool ConjoinNativeFilterRoot(NativePlan &plan, int32_t next,
                             int32_t &root, string &error) {
    if (next < 0) {
        error = "native grouped residual filter produced no predicate";
        return false;
    }
    if (root < 0) {
        root = next;
        return true;
    }
    const auto parent = AppendNativeFilterParent(
        plan, TQEX_FILTER_CLAUSE_AND, root, next, error);
    if (parent == NATIVE_FILTER_ERROR) {
        return false;
    }
    root = parent;
    return true;
}

int32_t AppendNativeResidualFilter(const Expression &expression,
                                   const LogicalGet &get, NativePlan &plan,
                                   string &error) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        auto &conjunction = expression.Cast<BoundConjunctionExpression>();
        const auto expression_type = conjunction.GetExpressionType();
        if ((expression_type != ExpressionType::CONJUNCTION_AND &&
             expression_type != ExpressionType::CONJUNCTION_OR) ||
            conjunction.children.size() < 2) {
            error = "native residual filter only supports non-empty positive AND/OR predicates";
            return NATIVE_FILTER_ERROR;
        }
        const auto parent_kind = expression_type == ExpressionType::CONJUNCTION_AND
                                     ? TQEX_FILTER_CLAUSE_AND
                                     : TQEX_FILTER_CLAUSE_OR;
        int32_t current = NATIVE_FILTER_ERROR;
        for (auto &child : conjunction.children) {
            const auto next = AppendNativeResidualFilter(*child, get, plan, error);
            if (next == NATIVE_FILTER_ERROR) {
                return NATIVE_FILTER_ERROR;
            }
            if (current == NATIVE_FILTER_ERROR) {
                current = next;
                continue;
            }
            current = AppendNativeFilterParent(plan, parent_kind, current, next,
                                               error);
            if (current == NATIVE_FILTER_ERROR) {
                return NATIVE_FILTER_ERROR;
            }
        }
        return current;
    }

    if (expression.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        error = "native residual filter only supports direct column-to-constant comparisons and positive AND/OR";
        return NATIVE_FILTER_ERROR;
    }
    auto &comparison = expression.Cast<BoundComparisonExpression>();
    const Expression *column_expression = comparison.left.get();
    const Expression *constant_expression = comparison.right.get();
    bool reverse_comparison = false;
    if (column_expression->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        constant_expression->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        if (comparison.right->GetExpressionClass() ==
                ExpressionClass::BOUND_COLUMN_REF &&
            comparison.left->GetExpressionClass() ==
                ExpressionClass::BOUND_CONSTANT) {
            column_expression = comparison.right.get();
            constant_expression = comparison.left.get();
            reverse_comparison = true;
        } else {
            error = "native residual comparison must have one direct scan column and one constant";
            return NATIVE_FILTER_ERROR;
        }
    }

    auto &column = column_expression->Cast<BoundColumnRefExpression>();
    idx_t scan_index = 0;
    if (!TryResolveGroupedScanBinding(get, column, get, scan_index, error)) {
        error = "native residual comparison column is outside the base scan: " +
                error;
        return NATIVE_FILTER_ERROR;
    }
    const auto &column_type = NativeScanColumnType(get, scan_index);
    if (column_type.id() == LogicalTypeId::FLOAT ||
        column_type.id() == LogicalTypeId::DOUBLE) {
        error = "native residual floating-point comparisons are fail-closed because DuckDB NaN ordering differs from ATen";
        return NATIVE_FILTER_ERROR;
    }
    int32_t scalar_type = 0;
    if (!TryMapFilterScalarType(column_type, scalar_type)) {
        error = "native residual comparison input type is not implemented: " +
                column_type.ToString();
        return NATIVE_FILTER_ERROR;
    }

    auto &constant = constant_expression->Cast<BoundConstantExpression>().value;
    if (constant.IsNull()) {
        error = "native residual comparison requires a non-null constant";
        return NATIVE_FILTER_ERROR;
    }
    int32_t compare_kind = 0;
    if (!TryMapFilterComparison(comparison.GetExpressionType(), compare_kind)) {
        error = "native residual comparison kind is not implemented";
        return NATIVE_FILTER_ERROR;
    }
    if (reverse_comparison) {
        switch (compare_kind) {
        case TQEX_FILTER_COMPARE_LT:
            compare_kind = TQEX_FILTER_COMPARE_GT;
            break;
        case TQEX_FILTER_COMPARE_LE:
            compare_kind = TQEX_FILTER_COMPARE_GE;
            break;
        case TQEX_FILTER_COMPARE_GT:
            compare_kind = TQEX_FILTER_COMPARE_LT;
            break;
        case TQEX_FILTER_COMPARE_GE:
            compare_kind = TQEX_FILTER_COMPARE_LE;
            break;
        default:
            break;
        }
    }
    if (plan.filter_clauses.size() >= NATIVE_GROUPED_FILTER_MAX_CLAUSES) {
        error = "native grouped residual filter exceeds the 64-clause safety cap";
        return NATIVE_FILTER_ERROR;
    }

    NativeFilterClauseSpec clause;
    clause.kind = TQEX_FILTER_CLAUSE_COMPARE;
    clause.column_index = NumericCast<int32_t>(FindOrAddFilterInput(
        plan, scan_index, FilterBatchScalarType(scalar_type)));
    clause.compare_kind = compare_kind;
    clause.scalar_type = scalar_type;
    try {
        clause.scalar_value = constant.DefaultCastAs(column_type);
    } catch (const std::exception &exception) {
        error = "native residual comparison constant cannot be cast to " +
                column_type.ToString() + ": " + exception.what();
        return NATIVE_FILTER_ERROR;
    }
    plan.filter_clauses.push_back(std::move(clause));
    return NumericCast<int32_t>(plan.filter_clauses.size() - 1);
}

bool AppendNativeStringFilter(const TableFilter &filter, idx_t filter_column,
                              NativePlan &plan, string &error) {
    if (filter.filter_type == TableFilterType::OPTIONAL_FILTER) {
        // Optional dynamic filters are performance hints only.
        return true;
    }
    if (filter.filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &conjunction = filter.Cast<ConjunctionAndFilter>();
        if (conjunction.child_filters.empty()) {
            error = "native VARCHAR filter conjunction is empty";
            return false;
        }
        for (auto &child : conjunction.child_filters) {
            if (!AppendNativeStringFilter(*child, filter_column, plan, error)) {
                return false;
            }
        }
        return true;
    }
    if (filter.filter_type == TableFilterType::CONJUNCTION_OR) {
        error = "native VARCHAR OR filter is not implemented";
        return false;
    }
    if (filter.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        auto &constant_filter = filter.Cast<ConstantFilter>();
        if (constant_filter.constant.IsNull()) {
            error = "native VARCHAR constant comparison requires a non-null literal";
            return false;
        }
        int32_t compare_kind = 0;
        if (!TryMapFilterComparison(constant_filter.comparison_type, compare_kind) ||
            (compare_kind != TQEX_FILTER_COMPARE_EQ && compare_kind != TQEX_FILTER_COMPARE_NE)) {
            error = "native VARCHAR constant comparison only supports equality or inequality";
            return false;
        }
        const auto literal_text =
            constant_filter.constant.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
        NativeStringFilterSpec spec;
        spec.input_index = filter_column;
        spec.kind = compare_kind == TQEX_FILTER_COMPARE_EQ ? TQEX_STRING_PREDICATE_EQ
                                                           : TQEX_STRING_PREDICATE_NE;
        spec.like_kind = 0;
        spec.negate = 0;
        spec.literal.assign(literal_text.begin(), literal_text.end());
        plan.string_filters.push_back(std::move(spec));
        return true;
    }
    if (filter.filter_type != TableFilterType::EXPRESSION_FILTER) {
        error = "native VARCHAR filter kind is not implemented";
        return false;
    }
    auto &expression_filter = filter.Cast<ExpressionFilter>();
    if (!expression_filter.expr) {
        error = "native VARCHAR filter expression is missing";
        return false;
    }
    const Expression *predicate_expression = expression_filter.expr.get();
    int32_t negate = 0;
    if (predicate_expression->GetExpressionClass() ==
        ExpressionClass::BOUND_OPERATOR) {
        auto &operator_expression =
            predicate_expression->Cast<BoundOperatorExpression>();
        if (operator_expression.GetExpressionType() !=
                ExpressionType::OPERATOR_NOT ||
            operator_expression.children.size() != 1 ||
            operator_expression.return_type.id() != LogicalTypeId::BOOLEAN) {
            error = "native VARCHAR NOT filter requires one positive contains child";
            return false;
        }
        predicate_expression = operator_expression.children[0].get();
        negate = 1;
    }
    if (predicate_expression->GetExpressionClass() !=
        ExpressionClass::BOUND_FUNCTION) {
        error = "native VARCHAR filter expression is not a contains function";
        return false;
    }
    auto &function = predicate_expression->Cast<BoundFunctionExpression>();
    if ((function.function.name == "~~" ||
         function.function.name == "!~~") &&
        function.children.size() == 2 &&
        function.return_type.id() == LogicalTypeId::BOOLEAN &&
        function.children[0]->GetExpressionClass() ==
            ExpressionClass::BOUND_REF &&
        function.children[1]->GetExpressionClass() ==
            ExpressionClass::BOUND_CONSTANT) {
        auto &column =
            function.children[0]->Cast<BoundReferenceExpression>();
        auto &literal =
            function.children[1]->Cast<BoundConstantExpression>();
        if (column.index != 0 ||
            column.return_type.id() != LogicalTypeId::VARCHAR ||
            literal.value.IsNull() ||
            literal.return_type.id() != LogicalTypeId::VARCHAR) {
            error = "native VARCHAR LIKE table filter requires one direct column and a non-null pattern";
            return false;
        }
        const auto pattern = literal.value.GetValue<string>();
        if (pattern.find('_') != string::npos) {
            error = "native VARCHAR LIKE ordered-segments does not support underscore wildcards";
            return false;
        }
        NativeStringFilterSpec spec;
        spec.input_index = filter_column;
        spec.kind = TQEX_STRING_PREDICATE_LIKE;
        spec.like_kind = TQEX_STRING_LIKE_ORDERED_SEGMENTS;
        spec.negate = function.function.name == "!~~" ? 1 : 0;
        spec.literal.assign(pattern.begin(), pattern.end());
        plan.string_filters.push_back(std::move(spec));
        return true;
    }
    if ((function.function.name == "suffix" ||
         function.function.name == "prefix") &&
        function.children.size() == 2 &&
        function.return_type.id() == LogicalTypeId::BOOLEAN &&
        function.children[0]->GetExpressionClass() ==
            ExpressionClass::BOUND_REF &&
        function.children[1]->GetExpressionClass() ==
            ExpressionClass::BOUND_CONSTANT) {
        auto &column =
            function.children[0]->Cast<BoundReferenceExpression>();
        auto &literal =
            function.children[1]->Cast<BoundConstantExpression>();
        if (column.index != 0 ||
            column.return_type.id() != LogicalTypeId::VARCHAR ||
            literal.value.IsNull() ||
            literal.return_type.id() != LogicalTypeId::VARCHAR) {
            error = "native VARCHAR prefix/suffix requires one direct column and a non-null literal";
            return false;
        }
        NativeStringFilterSpec spec;
        spec.input_index = filter_column;
        spec.kind = TQEX_STRING_PREDICATE_LIKE;
        spec.like_kind = function.function.name == "suffix"
                             ? TQEX_STRING_LIKE_SUFFIX
                             : TQEX_STRING_LIKE_PREFIX;
        spec.negate = negate;
        const auto literal_text = literal.value.GetValue<string>();
        spec.literal.assign(literal_text.begin(), literal_text.end());
        plan.string_filters.push_back(std::move(spec));
        return true;
    }
    if (function.children.size() != 2 || function.function.name != "contains" ||
        function.return_type.id() != LogicalTypeId::BOOLEAN ||
        function.children[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_REF ||
        function.children[1]->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        error = "native VARCHAR function is not implemented: " + function.function.name;
        return false;
    }
    auto &column = function.children[0]->Cast<BoundReferenceExpression>();
    auto &literal = function.children[1]->Cast<BoundConstantExpression>();
    if (column.index != 0 ||
        column.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native contains filter requires its direct VARCHAR table-filter column";
        return false;
    }
    if (literal.value.IsNull() ||
        literal.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native contains filter requires a non-null literal";
        return false;
    }
    const auto literal_text =
        literal.value.GetValue<string>();
    NativeStringFilterSpec spec;
    spec.input_index = filter_column;
    spec.kind = TQEX_STRING_PREDICATE_LIKE;
    spec.like_kind = TQEX_STRING_LIKE_CONTAINS;
    spec.negate = negate;
    spec.literal.assign(literal_text.begin(), literal_text.end());
    plan.string_filters.push_back(std::move(spec));
    return true;
}

struct FilterClauseStorage {
    int32_t int32_value = 0;
    int64_t int64_value = 0;
    float float32_value = 0;
    double float64_value = 0;
    vector<int32_t> int32_values;
    vector<int64_t> int64_values;
    vector<float> float32_values;
    vector<double> float64_values;
};

int32_t FilterInt32Value(const Value &value, int32_t scalar_type) {
    if (scalar_type == TQEX_FILTER_SCALAR_DATE) {
        return value.GetValue<date_t>().days;
    }
    return value.DefaultCastAs(LogicalType::INTEGER).GetValue<int32_t>();
}

int64_t FilterInt64Value(const Value &value, int32_t scalar_type) {
    if (scalar_type == TQEX_FILTER_SCALAR_TIMESTAMP) {
        return value.GetValue<timestamp_t>().value;
    }
    if (value.type().id() == LogicalTypeId::DECIMAL &&
        value.type().InternalType() == PhysicalType::INT64) {
        return value.GetValueUnsafe<int64_t>();
    }
    return value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
}

vector<tqex_filter_clause> BuildFilterClauses(
    const vector<NativeFilterClauseSpec> &source_clauses,
    vector<FilterClauseStorage> &storage) {
    vector<tqex_filter_clause> clauses(source_clauses.size());
    storage.resize(source_clauses.size());
    for (idx_t index = 0; index < source_clauses.size(); index++) {
        const auto &source = source_clauses[index];
        auto &target = clauses[index];
        auto &values = storage[index];
        target.kind = source.kind;
        target.column_index = source.column_index;
        target.compare_kind = source.compare_kind;
        target.scalar_type = source.scalar_type;
        target.left_index = source.left_index;
        target.right_index = source.right_index;
        if (source.kind == TQEX_FILTER_CLAUSE_COMPARE) {
            switch (source.scalar_type) {
            case TQEX_FILTER_SCALAR_INT32:
            case TQEX_FILTER_SCALAR_DATE:
                values.int32_value = FilterInt32Value(source.scalar_value, source.scalar_type);
                target.scalar_value = &values.int32_value;
                break;
            case TQEX_FILTER_SCALAR_INT64:
            case TQEX_FILTER_SCALAR_TIMESTAMP:
                values.int64_value = FilterInt64Value(source.scalar_value, source.scalar_type);
                target.scalar_value = &values.int64_value;
                break;
            case TQEX_FILTER_SCALAR_FLOAT32:
                values.float32_value = source.scalar_value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>();
                target.scalar_value = &values.float32_value;
                break;
            case TQEX_FILTER_SCALAR_FLOAT64:
                values.float64_value = source.scalar_value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                target.scalar_value = &values.float64_value;
                break;
            default:
                throw InternalException("unsupported prepared native filter scalar type");
            }
        } else if (source.kind == TQEX_FILTER_CLAUSE_IN) {
            target.in_value_count = NumericCast<int64_t>(source.in_values.size());
            switch (source.scalar_type) {
            case TQEX_FILTER_SCALAR_INT32:
            case TQEX_FILTER_SCALAR_DATE:
                for (auto &value : source.in_values) {
                    values.int32_values.push_back(FilterInt32Value(value, source.scalar_type));
                }
                target.in_values = values.int32_values.data();
                break;
            case TQEX_FILTER_SCALAR_INT64:
            case TQEX_FILTER_SCALAR_TIMESTAMP:
                for (auto &value : source.in_values) {
                    values.int64_values.push_back(FilterInt64Value(value, source.scalar_type));
                }
                target.in_values = values.int64_values.data();
                break;
            case TQEX_FILTER_SCALAR_FLOAT32:
                for (auto &value : source.in_values) {
                    values.float32_values.push_back(
                        value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>());
                }
                target.in_values = values.float32_values.data();
                break;
            case TQEX_FILTER_SCALAR_FLOAT64:
                for (auto &value : source.in_values) {
                    values.float64_values.push_back(
                        value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>());
                }
                target.in_values = values.float64_values.data();
                break;
            default:
                throw InternalException("unsupported prepared native IN scalar type");
            }
        }
    }
    return clauses;
}

vector<tqex_filter_clause> BuildFilterClauses(
    const NativePlan &plan, vector<FilterClauseStorage> &storage) {
    return BuildFilterClauses(plan.filter_clauses, storage);
}

bool TryMapExpressionScalarType(const LogicalType &type, int32_t &expression_type,
                                int32_t &batch_type) {
    switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
        expression_type = TQEX_EXPRESSION_SCALAR_BOOL;
        batch_type = TQEX_BATCH_SCALAR_BOOL;
        return true;
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
        expression_type = TQEX_EXPRESSION_SCALAR_INT32;
        batch_type = TQEX_BATCH_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
        expression_type = TQEX_EXPRESSION_SCALAR_INT64;
        batch_type = TQEX_BATCH_SCALAR_INT64;
        return true;
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() != PhysicalType::INT64) {
            return false;
        }
        expression_type = TQEX_EXPRESSION_SCALAR_INT64;
        batch_type = TQEX_BATCH_SCALAR_INT64;
        return true;
    case LogicalTypeId::DATE:
        expression_type = TQEX_EXPRESSION_SCALAR_DATE;
        batch_type = TQEX_BATCH_SCALAR_INT32;
        return true;
    case LogicalTypeId::TIMESTAMP:
        expression_type = TQEX_EXPRESSION_SCALAR_TIMESTAMP;
        batch_type = TQEX_BATCH_SCALAR_INT64;
        return true;
    case LogicalTypeId::FLOAT:
        expression_type = TQEX_EXPRESSION_SCALAR_FLOAT32;
        batch_type = TQEX_BATCH_SCALAR_FLOAT32;
        return true;
    case LogicalTypeId::DOUBLE:
        expression_type = TQEX_EXPRESSION_SCALAR_FLOAT64;
        batch_type = TQEX_BATCH_SCALAR_FLOAT64;
        return true;
    default:
        return false;
    }
}

bool TryMapExactDecimalBinaryOpcode(const BoundFunctionExpression &function,
                                    int32_t &opcode, string &error) {
    if (function.return_type.id() != LogicalTypeId::DECIMAL ||
        function.return_type.InternalType() != PhysicalType::INT64 ||
        function.children.size() != 2) {
        error = "native DECIMAL arithmetic requires two INT64 DECIMAL operands and result";
        return false;
    }
    const auto &left_type = function.children[0]->return_type;
    const auto &right_type = function.children[1]->return_type;
    if (left_type.id() != LogicalTypeId::DECIMAL ||
        right_type.id() != LogicalTypeId::DECIMAL ||
        left_type.InternalType() != PhysicalType::INT64 ||
        right_type.InternalType() != PhysicalType::INT64) {
        error = "native DECIMAL arithmetic requires INT64 physical carriers";
        return false;
    }
    const auto left_scale = DecimalType::GetScale(left_type);
    const auto right_scale = DecimalType::GetScale(right_type);
    const auto result_scale = DecimalType::GetScale(function.return_type);
    if (function.function.name == "+" || function.function.name == "-") {
        if (left_scale != right_scale || result_scale != left_scale) {
            error = "native DECIMAL add/subtract does not support rescaling";
            return false;
        }
        opcode = function.function.name == "+"
                     ? TQEX_EXPRESSION_OPCODE_DECIMAL_ADD
                     : TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT;
        return true;
    }
    if (function.function.name == "*") {
        if (left_scale + right_scale != result_scale) {
            error = "native DECIMAL multiply does not support rescaling";
            return false;
        }
        opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY;
        return true;
    }
    error = "native DECIMAL scalar function is not implemented: " +
            function.function.name;
    return false;
}

idx_t FindOrAddExpressionInput(NativePlan &plan, idx_t scan_index, int32_t batch_type) {
    for (idx_t index = 0; index < plan.expression_input_indices.size(); index++) {
        if (plan.expression_input_indices[index] == scan_index) {
            return index;
        }
    }
    plan.expression_input_indices.push_back(scan_index);
    plan.expression_input_scalar_types.push_back(batch_type);
    return plan.expression_input_indices.size() - 1;
}

bool AppendExpressionInstructions(const Expression &expression, const LogicalGet &get,
                                  NativePlan &plan, string &error,
                                  const LogicalOperator *input_source) {
    int32_t expression_type;
    int32_t batch_type;
    if (!TryMapExpressionScalarType(expression.return_type, expression_type, batch_type)) {
        error = expression.return_type.id() == LogicalTypeId::DECIMAL
                    ? "native DECIMAL expression requires an INT64 physical carrier: " +
                          expression.return_type.ToString()
                    : "native expression type is not implemented: " +
                          expression.return_type.ToString();
        return false;
    }
    tqex_expression_instruction instruction {};
    instruction.result_type = expression_type;
    switch (expression.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF: {
        auto &column = expression.Cast<BoundColumnRefExpression>();
        if (column.depth != 0) {
            error = "native expression column binding is correlated";
            return false;
        }
        if (column.binding.table_index != get.table_index ||
            column.binding.column_index >= NativeScanColumnCount(get)) {
            const LogicalOperator *current = input_source;
            while (current &&
                   current->type ==
                       LogicalOperatorType::LOGICAL_PROJECTION &&
                   current->children.size() == 1) {
                auto &projection = current->Cast<LogicalProjection>();
                if (column.binding.table_index == projection.table_index &&
                    column.binding.column_index <
                        projection.expressions.size()) {
                    return AppendExpressionInstructions(
                        *projection.expressions[column.binding.column_index],
                        get, plan, error, current->children[0].get());
                }
                current = current->children[0].get();
            }
            error = "native expression column binding is outside the scan output (table=" +
                    std::to_string(column.binding.table_index) + ", scan_table=" +
                    std::to_string(get.table_index) + ", column=" +
                    std::to_string(column.binding.column_index) + ", scan_columns=" +
                    std::to_string(NativeScanColumnCount(get)) + ")";
            return false;
        }
        instruction.opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
        instruction.input_index = NumericCast<int32_t>(FindOrAddExpressionInput(
            plan, column.binding.column_index, batch_type));
        plan.expression_instructions.push_back(instruction);
        return true;
    }
    case ExpressionClass::BOUND_CONSTANT: {
        auto &constant = expression.Cast<BoundConstantExpression>().value;
        instruction.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
        instruction.is_null = constant.IsNull() ? 1 : 0;
        if (!constant.IsNull()) {
            switch (expression_type) {
            case TQEX_EXPRESSION_SCALAR_BOOL:
                instruction.int64_value = BooleanValue::Get(constant) ? 1 : 0;
                break;
            case TQEX_EXPRESSION_SCALAR_INT32:
                instruction.int64_value =
                    constant.DefaultCastAs(LogicalType::INTEGER).GetValue<int32_t>();
                break;
            case TQEX_EXPRESSION_SCALAR_INT64:
                instruction.int64_value =
                    expression.return_type.id() == LogicalTypeId::DECIMAL
                        ? constant.GetValueUnsafe<int64_t>()
                        : constant.DefaultCastAs(LogicalType::BIGINT)
                              .GetValue<int64_t>();
                break;
            case TQEX_EXPRESSION_SCALAR_FLOAT32:
                instruction.double_value =
                    constant.DefaultCastAs(LogicalType::FLOAT).GetValue<float>();
                break;
            case TQEX_EXPRESSION_SCALAR_FLOAT64:
                instruction.double_value =
                    constant.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                break;
            case TQEX_EXPRESSION_SCALAR_DATE:
                instruction.int64_value =
                    constant.DefaultCastAs(LogicalType::DATE).GetValue<date_t>().days;
                break;
            case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
                instruction.int64_value =
                    constant.DefaultCastAs(LogicalType::TIMESTAMP)
                        .GetValue<timestamp_t>()
                        .value;
                break;
            default:
                throw InternalException("unexpected native expression constant type");
            }
        }
        plan.expression_instructions.push_back(instruction);
        return true;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        auto &function = expression.Cast<BoundFunctionExpression>();
        if (StringUtil::CIEquals(function.function.name, "date_trunc")) {
            if (function.children.size() != 2 ||
                function.children[0]->GetExpressionClass() !=
                    ExpressionClass::BOUND_CONSTANT ||
                function.children[1]->return_type.id() != LogicalTypeId::TIMESTAMP ||
                expression.return_type.id() != LogicalTypeId::TIMESTAMP) {
                error = "native date_trunc expression requires date_trunc('minute', TIMESTAMP)";
                return false;
            }
            auto &unit = function.children[0]->Cast<BoundConstantExpression>();
            if (unit.return_type.id() != LogicalTypeId::VARCHAR ||
                unit.value.IsNull() ||
                unit.value.type().id() != LogicalTypeId::VARCHAR ||
                !StringUtil::CIEquals(unit.value.GetValue<string>(), "minute")) {
                error = "native date_trunc expression supports only the minute unit";
                return false;
            }
            if (!AppendExpressionInstructions(*function.children[1], get, plan,
                                              error, input_source)) {
                return false;
            }
            instruction.opcode = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE;
            plan.expression_instructions.push_back(instruction);
            return true;
        }
        if (function.children.size() != 2) {
            error = "native arithmetic expression requires two operands";
            return false;
        }
        if (!AppendExpressionInstructions(*function.children[0], get, plan, error,
                                          input_source) ||
            !AppendExpressionInstructions(*function.children[1], get, plan, error,
                                          input_source)) {
            return false;
        }
        if (expression.return_type.id() == LogicalTypeId::DECIMAL) {
            if (!TryMapExactDecimalBinaryOpcode(function, instruction.opcode,
                                                error)) {
                return false;
            }
            instruction.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(
                DecimalType::GetWidth(expression.return_type),
                DecimalType::GetScale(expression.return_type));
        } else if (function.function.name == "+") {
            instruction.opcode = TQEX_EXPRESSION_OPCODE_ADD;
        } else if (function.function.name == "-") {
            instruction.opcode = TQEX_EXPRESSION_OPCODE_SUBTRACT;
        } else if (function.function.name == "*") {
            instruction.opcode = TQEX_EXPRESSION_OPCODE_MULTIPLY;
        } else if (function.function.name == "/") {
            instruction.opcode = TQEX_EXPRESSION_OPCODE_DIVIDE;
        } else {
            error = "native scalar function is not implemented: " + function.function.name;
            return false;
        }
        plan.expression_instructions.push_back(instruction);
        return true;
    }
    case ExpressionClass::BOUND_CAST: {
        auto &cast = expression.Cast<BoundCastExpression>();
        if (cast.try_cast) {
            error = "TRY_CAST is not implemented in native expressions";
            return false;
        }
        if (expression.return_type.id() == LogicalTypeId::DECIMAL ||
            cast.child->return_type.id() == LogicalTypeId::DECIMAL) {
            if (expression.return_type.id() != LogicalTypeId::DECIMAL ||
                cast.child->return_type.id() != LogicalTypeId::DECIMAL ||
                expression.return_type.InternalType() != PhysicalType::INT64 ||
                cast.child->return_type.InternalType() != PhysicalType::INT64 ||
                DecimalType::GetScale(expression.return_type) !=
                    DecimalType::GetScale(cast.child->return_type) ||
                DecimalType::GetWidth(expression.return_type) <
                    DecimalType::GetWidth(cast.child->return_type)) {
                error = "native DECIMAL cast does not support rescaling or narrowing; only same-scale lossless widening is accepted";
                return false;
            }
            return AppendExpressionInstructions(*cast.child, get, plan, error,
                                                input_source);
        }
        if (!AppendExpressionInstructions(*cast.child, get, plan, error,
                                          input_source)) {
            error = cast.try_cast ? "TRY_CAST is not implemented in native expressions" : error;
            return false;
        }
        instruction.opcode = TQEX_EXPRESSION_OPCODE_CAST;
        plan.expression_instructions.push_back(instruction);
        return true;
    }
    default:
        error = "native expression class is not implemented";
        return false;
    }
}

bool TryMapAggregateKind(const BoundAggregateExpression &aggregate, int32_t &kind) {
    if (StringUtil::CIEquals(aggregate.function.name, "count_star")) {
        kind = TQEX_AGGREGATE_KIND_COUNT_STAR;
        return aggregate.children.empty();
    }
    if (StringUtil::CIEquals(aggregate.function.name, "count")) {
        kind = TQEX_AGGREGATE_KIND_COUNT_VALUE;
    } else if (StringUtil::CIEquals(aggregate.function.name, "sum") ||
               StringUtil::CIEquals(aggregate.function.name, "sum_no_overflow")) {
        kind = TQEX_AGGREGATE_KIND_SUM;
    } else if (StringUtil::CIEquals(aggregate.function.name, "min")) {
        kind = TQEX_AGGREGATE_KIND_MIN;
    } else if (StringUtil::CIEquals(aggregate.function.name, "max")) {
        kind = TQEX_AGGREGATE_KIND_MAX;
    } else if (StringUtil::CIEquals(aggregate.function.name, "avg")) {
        kind = TQEX_AGGREGATE_KIND_AVG;
    } else {
        return false;
    }
    return aggregate.children.size() == 1;
}

bool TryLowerDecimalProductSum(const BoundAggregateExpression &aggregate,
                               const LogicalGet &get, NativeAggregateSpec &spec,
                               string &error) {
    if ((!StringUtil::CIEquals(aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(aggregate.function.name, "sum_no_overflow")) ||
        aggregate.children.size() != 1) {
        return false;
    }
    const auto &product = *aggregate.children[0];
    if (product.return_type.id() != LogicalTypeId::DECIMAL ||
        product.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    auto &function = product.Cast<BoundFunctionExpression>();
    if (function.function.name != "*" || function.children.size() != 2) {
        error = "native DECIMAL aggregate currently requires SUM(decimal_column * decimal_column)";
        return false;
    }

    idx_t input_indices[2];
    LogicalType input_types[2];
    for (idx_t child_index = 0; child_index < 2; child_index++) {
        auto &child = *function.children[child_index];
        if (child.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            error = "native DECIMAL product operands must be direct scan columns";
            return false;
        }
        auto &column = child.Cast<BoundColumnRefExpression>();
        if (column.depth != 0 || column.binding.table_index != get.table_index ||
            column.binding.column_index >= NativeScanColumnCount(get)) {
            error = "native DECIMAL product operand is outside the scan output (table=" +
                    std::to_string(column.binding.table_index) + ", scan_table=" +
                    std::to_string(get.table_index) + ", column=" +
                    std::to_string(column.binding.column_index) + ", scan_columns=" +
                    std::to_string(NativeScanColumnCount(get)) + ")";
            return false;
        }
        input_indices[child_index] = column.binding.column_index;
        input_types[child_index] = NativeScanColumnType(get, column.binding.column_index);
        if (input_types[child_index].id() != LogicalTypeId::DECIMAL ||
            input_types[child_index].InternalType() != PhysicalType::INT64) {
            error = "native DECIMAL product currently requires DECIMAL columns with INT64 carriers";
            return false;
        }
    }
    if (aggregate.return_type.id() != LogicalTypeId::DECIMAL ||
        aggregate.return_type.InternalType() != PhysicalType::INT128) {
        error = "native DECIMAL SUM currently requires an INT128 DECIMAL result";
        return false;
    }

    spec.backend_spec.kind = TQEX_AGGREGATE_KIND_SUM;
    spec.backend_spec.scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
    spec.backend_spec.input_index = NumericCast<int32_t>(input_indices[0]);
    spec.input_type = product.return_type;
    spec.result_type = aggregate.return_type;
    spec.decimal_product_sum = true;
    spec.decimal_rhs_input_index = NumericCast<int32_t>(input_indices[1]);
    spec.decimal_spec.lhs_width = DecimalType::GetWidth(input_types[0]);
    spec.decimal_spec.lhs_scale = DecimalType::GetScale(input_types[0]);
    spec.decimal_spec.rhs_width = DecimalType::GetWidth(input_types[1]);
    spec.decimal_spec.rhs_scale = DecimalType::GetScale(input_types[1]);
    spec.decimal_spec.product_width = DecimalType::GetWidth(product.return_type);
    spec.decimal_spec.product_scale = DecimalType::GetScale(product.return_type);
    spec.decimal_spec.aggregate_width = DecimalType::GetWidth(aggregate.return_type);
    spec.decimal_spec.aggregate_scale = DecimalType::GetScale(aggregate.return_type);
    return true;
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

bool IsAggregateColumnReference(const Expression *expression, idx_t aggregate_table_index,
                                idx_t aggregate_column_index) {
    expression = StripNativeCasts(expression);
    if (!expression || expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    auto &column = expression->Cast<BoundColumnRefExpression>();
    return column.depth == 0 && column.binding.table_index == aggregate_table_index &&
           column.binding.column_index == aggregate_column_index;
}

bool TryGetLinearOffset(const Expression *expression, int64_t &offset) {
    expression = StripNativeCasts(expression);
    if (!expression || expression->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    auto &value = expression->Cast<BoundConstantExpression>().value;
    if (value.IsNull()) {
        return false;
    }
    try {
        offset = value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        return true;
    } catch (...) {
        return false;
    }
}

bool TryParseLinearScanInput(const Expression &expression, const LogicalGet &get,
                             idx_t &scan_column_index, int64_t &scale,
                             int64_t &offset, string &error) {
    const auto *stripped = StripNativeCasts(&expression);
    if (!stripped) {
        error = "linear aggregate input expression is empty";
        return false;
    }
    if (stripped->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        auto &column = stripped->Cast<BoundColumnRefExpression>();
        if (column.depth != 0 || column.binding.table_index != get.table_index ||
            column.binding.column_index >= NativeScanColumnCount(get)) {
            error = "linear aggregate input column is outside the scan";
            return false;
        }
        scan_column_index = column.binding.column_index;
        scale = 1;
        offset = 0;
        return true;
    }
    if (stripped->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "linear aggregate input must be an affine scan-column expression";
        return false;
    }
    auto &function = stripped->Cast<BoundFunctionExpression>();
    if (function.children.size() != 2) {
        error = "linear aggregate affine input requires two operands";
        return false;
    }

    int64_t constant = 0;
    idx_t child_column = 0;
    int64_t child_scale = 0;
    int64_t child_offset = 0;
    const Expression *affine_child = nullptr;
    if (TryGetLinearOffset(function.children[1].get(), constant)) {
        affine_child = function.children[0].get();
    } else if (function.function.name != "-" &&
               TryGetLinearOffset(function.children[0].get(), constant)) {
        affine_child = function.children[1].get();
    }
    if (!affine_child ||
        !TryParseLinearScanInput(*affine_child, get, child_column, child_scale,
                                 child_offset, error)) {
        if (error.empty()) {
            error = "linear aggregate affine input requires one constant operand";
        }
        return false;
    }

    if (function.function.name == "*") {
        if (!TryMultiplyOperator::Operation(child_scale, constant, scale) ||
            !TryMultiplyOperator::Operation(child_offset, constant, offset)) {
            error = "linear aggregate input affine coefficients overflow INT64";
            return false;
        }
    } else if (function.function.name == "+" || function.function.name == "-") {
        scale = child_scale;
        const auto valid = function.function.name == "+"
                               ? TryAddOperator::Operation(child_offset, constant, offset)
                               : TrySubtractOperator::Operation(child_offset, constant, offset);
        if (!valid) {
            error = "linear aggregate input affine offset overflows INT64";
            return false;
        }
    } else {
        error = "linear aggregate input function is not affine: " + function.function.name;
        return false;
    }
    scan_column_index = child_column;
    return true;
}

bool TryParseLinearAggregateOutput(const Expression &expression, idx_t aggregate_table_index,
                                   tqex_linear_aggregate_spec &spec, string &error) {
    spec.scale = 1;
    spec.offset = 0;
    if (IsAggregateColumnReference(&expression, aggregate_table_index, 0)) {
        return true;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "linear aggregate output must reference SUM or SUM + COUNT * constant";
        return false;
    }
    auto &addition = expression.Cast<BoundFunctionExpression>();
    if (addition.function.name != "+" || addition.children.size() != 2) {
        error = "linear aggregate output must be an affine addition";
        return false;
    }
    const Expression *product_expression = nullptr;
    if (IsAggregateColumnReference(addition.children[0].get(), aggregate_table_index, 0)) {
        product_expression = addition.children[1].get();
    } else if (IsAggregateColumnReference(addition.children[1].get(), aggregate_table_index, 0)) {
        product_expression = addition.children[0].get();
    } else {
        error = "linear aggregate output does not reference the shared SUM";
        return false;
    }
    product_expression = StripNativeCasts(product_expression);
    if (!product_expression ||
        product_expression->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "linear aggregate offset must multiply COUNT by a constant";
        return false;
    }
    auto &product = product_expression->Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2) {
        error = "linear aggregate offset must be COUNT * constant";
        return false;
    }
    if (IsAggregateColumnReference(product.children[0].get(), aggregate_table_index, 1) &&
        TryGetLinearOffset(product.children[1].get(), spec.offset)) {
        return true;
    }
    if (IsAggregateColumnReference(product.children[1].get(), aggregate_table_index, 1) &&
        TryGetLinearOffset(product.children[0].get(), spec.offset)) {
        return true;
    }
    error = "linear aggregate offset must use the shared COUNT and an INT64 constant";
    return false;
}

NativePlanCandidate LowerLinearAggregateScan(const LogicalOperator &root) {
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION || root.children.size() != 1 ||
        root.children[0]->type != LogicalOperatorType::LOGICAL_PROJECTION) {
        return Unsupported(root, "native linear aggregate requires two projections above an aggregate");
    }
    auto &outer_projection = root.Cast<LogicalProjection>();
    auto &linear_projection = root.children[0]->Cast<LogicalProjection>();
    if (linear_projection.children.size() != 1 ||
        linear_projection.children[0]->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return Unsupported(linear_projection,
                           "native linear aggregate projection must consume an aggregate");
    }
    auto &aggregate_op = linear_projection.children[0]->Cast<LogicalAggregate>();
    if (!aggregate_op.groups.empty() || aggregate_op.expressions.size() != 2 ||
        aggregate_op.children.size() != 1) {
        return Unsupported(aggregate_op,
                           "native linear aggregate requires SUM and COUNT over one scan");
    }
    auto &sum_expression = *aggregate_op.expressions[0];
    auto &count_expression = *aggregate_op.expressions[1];
    if (sum_expression.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE ||
        count_expression.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return UnsupportedExpression(aggregate_op, "linear aggregate inputs are not bound aggregates");
    }
    auto &sum = sum_expression.Cast<BoundAggregateExpression>();
    auto &count = count_expression.Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.children.size() != 1 || sum.filter || sum.order_bys ||
        !StringUtil::CIEquals(count.function.name, "count") || count.IsDistinct() ||
        count.children.size() != 1 || count.filter || count.order_bys) {
        return UnsupportedExpression(aggregate_op,
                                     "linear aggregate requires non-distinct SUM(value) and COUNT(value)");
    }
    auto *sum_input = StripNativeCasts(sum.children[0].get());
    auto *count_input = StripNativeCasts(count.children[0].get());
    if (!sum_input || !count_input ||
        sum_input->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        count_input->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return UnsupportedExpression(aggregate_op,
                                     "linear aggregate SUM and COUNT inputs must be scan columns");
    }
    auto &sum_column = sum_input->Cast<BoundColumnRefExpression>();
    auto &count_column = count_input->Cast<BoundColumnRefExpression>();
    if (sum_column.depth != 0 || count_column.depth != 0 ||
        sum_column.binding != count_column.binding) {
        return UnsupportedExpression(aggregate_op,
                                     "linear aggregate SUM and COUNT must share one input column");
    }

    const LogicalProjection *input_projection = nullptr;
    LogicalGet *get_ptr = nullptr;
    if (aggregate_op.children[0]->type == LogicalOperatorType::LOGICAL_GET) {
        get_ptr = &aggregate_op.children[0]->Cast<LogicalGet>();
    } else if (aggregate_op.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        input_projection = &aggregate_op.children[0]->Cast<LogicalProjection>();
        if (input_projection->children.size() != 1 ||
            input_projection->children[0]->type != LogicalOperatorType::LOGICAL_GET) {
            return UnsupportedExpression(
                aggregate_op,
                "linear aggregate affine input projection must consume one scan");
        }
        get_ptr = &input_projection->children[0]->Cast<LogicalGet>();
    } else {
        return UnsupportedExpression(
            aggregate_op, "linear aggregate input must be a scan or affine projection");
    }
    auto &get = *get_ptr;

    idx_t scan_input_index = 0;
    int64_t input_scale = 1;
    int64_t input_offset = 0;
    string input_error;
    if (input_projection) {
        if (sum_column.binding.table_index != input_projection->table_index ||
            sum_column.binding.column_index >= input_projection->expressions.size() ||
            !TryParseLinearScanInput(
                *input_projection->expressions[sum_column.binding.column_index], get,
                scan_input_index, input_scale, input_offset, input_error)) {
            return UnsupportedExpression(
                aggregate_op,
                input_error.empty()
                    ? "linear aggregate SUM/COUNT reference is outside the affine projection"
                    : input_error);
        }
    } else {
        if (sum_column.binding.table_index != get.table_index ||
            sum_column.binding.column_index >= NativeScanColumnCount(get)) {
            return UnsupportedExpression(
                aggregate_op, "linear aggregate SUM/COUNT reference is outside the scan");
        }
        scan_input_index = sum_column.binding.column_index;
    }
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        return Unsupported(get,
                           "native linear aggregate requires a base-table scan without dynamic filters or sampling");
    }
    int32_t scalar_type = 0;
    const auto input_type = NativeScanColumnType(get, scan_input_index);
    if (!TryMapLinearAggregateScalarType(input_type, scalar_type)) {
        return UnsupportedExpression(aggregate_op,
                                     "linear aggregate input type is not implemented: " +
                                         input_type.ToString());
    }

    vector<tqex_linear_aggregate_spec> projected_specs;
    projected_specs.reserve(linear_projection.expressions.size());
    for (idx_t expression_index = 0; expression_index < linear_projection.expressions.size();
         expression_index++) {
        tqex_linear_aggregate_spec spec {};
        string error;
        if (!TryParseLinearAggregateOutput(*linear_projection.expressions[expression_index],
                                           aggregate_op.aggregate_index, spec, error)) {
            return UnsupportedExpression(
                linear_projection, error,
                "PROJECTION/LINEAR/expression[" + std::to_string(expression_index) + "]");
        }
        const auto output_scale = spec.scale;
        int64_t combined_scale = 0;
        int64_t scaled_input_offset = 0;
        int64_t combined_offset = 0;
        if (!TryMultiplyOperator::Operation(output_scale, input_scale, combined_scale) ||
            !TryMultiplyOperator::Operation(output_scale, input_offset,
                                            scaled_input_offset) ||
            !TryAddOperator::Operation(scaled_input_offset, spec.offset,
                                       combined_offset)) {
            return UnsupportedExpression(
                linear_projection,
                "combined linear aggregate coefficients overflow INT64",
                "PROJECTION/LINEAR/expression[" + std::to_string(expression_index) + "]");
        }
        spec.scale = combined_scale;
        spec.offset = combined_offset;
        projected_specs.push_back(spec);
    }
    if (outer_projection.expressions.size() != root.types.size()) {
        return UnsupportedExpression(root, "linear aggregate output arity differs from its schema");
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::LINEAR_AGGREGATE_SCAN;
    native_plan->types = root.types;
    native_plan->linear_input_index = scan_input_index;
    native_plan->linear_input_scalar_type = scalar_type;
    native_plan->runtime_input_count = NativeScanColumnCount(get);
    native_plan->linear_aggregate_specs.reserve(outer_projection.expressions.size());
    for (idx_t output_index = 0; output_index < outer_projection.expressions.size();
         output_index++) {
        auto &output = *outer_projection.expressions[output_index];
        if (output.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(root, "linear aggregate outer projection is not identity");
        }
        auto &reference = output.Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 ||
            reference.binding.table_index != linear_projection.table_index ||
            reference.binding.column_index >= projected_specs.size() ||
            root.types[output_index].id() != LogicalTypeId::HUGEINT) {
            return UnsupportedExpression(root,
                                         "linear aggregate outer projection binding/type is invalid");
        }
        native_plan->linear_aggregate_specs.push_back(
            projected_specs[reference.binding.column_index]);
    }

    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            return UnsupportedExpression(
                get, "linear aggregate filter column cannot be mapped to the scan",
                "PROJECTION/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
        }
        string filter_error;
        const auto column_type = NativeScanColumnType(get, scan_index.GetIndex());
        if (column_type.id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          *native_plan, filter_error)) {
                return UnsupportedExpression(
                    get, filter_error,
                    "PROJECTION/PROJECTION/AGGREGATE/PROJECTION/GET/string_filter");
            }
            continue;
        }
        const auto next = AppendNativeFilter(*entry.second, scan_index.GetIndex(),
                                             column_type, *native_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            return UnsupportedExpression(
                get, filter_error,
                "PROJECTION/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            native_plan->filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(native_plan->filter_clauses.size() - 1);
        }
    }
    native_plan->filter_root_index = filter_root;
    if (native_plan->filter_clauses.size() == 1 &&
        native_plan->filter_clauses[0].kind == TQEX_FILTER_CLAUSE_COMPARE &&
        native_plan->filter_input_indices.size() == 1 &&
        native_plan->filter_input_indices[0] == scan_input_index &&
        native_plan->string_filters.empty() &&
        scalar_type >= TQEX_LINEAR_AGGREGATE_SCALAR_INT32 &&
        scalar_type <= TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT64) {
        const auto &filter = native_plan->filter_clauses[0];
        native_plan->linear_filter_fusion_available = true;
        native_plan->linear_filter_fusion_auto_eligible =
            scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT32;
        native_plan->linear_filter_compare_kind = filter.compare_kind;
        switch (filter.scalar_type) {
        case TQEX_FILTER_SCALAR_INT32:
        case TQEX_FILTER_SCALAR_DATE:
            native_plan->linear_filter_int64_value =
                FilterInt32Value(filter.scalar_value, filter.scalar_type);
            break;
        case TQEX_FILTER_SCALAR_INT64:
        case TQEX_FILTER_SCALAR_TIMESTAMP:
            native_plan->linear_filter_int64_value =
                FilterInt64Value(filter.scalar_value, filter.scalar_type);
            break;
        case TQEX_FILTER_SCALAR_FLOAT32:
            native_plan->linear_filter_double_value =
                filter.scalar_value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>();
            break;
        case TQEX_FILTER_SCALAR_FLOAT64:
            native_plan->linear_filter_double_value =
                filter.scalar_value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
            break;
        default:
            native_plan->linear_filter_fusion_available = false;
            break;
        }
    }

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    native_plan->scan = std::move(scan);
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    NativePlanCandidate result;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete affine SUM rewrite lowered for one-pass native ATen execution",
        "PROJECTION/PROJECTION/AGGREGATE/GET");
    return result;
}

struct StageGroupedJoinShape {
    const LogicalProjection *outer_projection = nullptr;
    const LogicalOrder *order = nullptr;
    const LogicalProjection *output_projection = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    const LogicalComparisonJoin *join = nullptr;
    const LogicalOperator *probe_source = nullptr;
    const LogicalGet *probe_get = nullptr;
    const LogicalOperator *build_source = nullptr;
    const LogicalFilter *build_filter = nullptr;
    const LogicalGet *build_get = nullptr;
};

enum class StageJoinSide : uint8_t { PROBE, BUILD };

struct StageGroupedJoinRoles {
    idx_t probe_key = 0;
    idx_t probe_priority = 0;
    idx_t build_key = 0;
    idx_t build_group = 0;
    idx_t build_commit = 0;
    idx_t build_receipt = 0;
    idx_t build_ship = 0;
    string high_literal_a;
    string high_literal_b;
    string mode_literal_a;
    string mode_literal_b;
    date_t receipt_lower;
    date_t receipt_upper;
    idx_t high_aggregate_index = 0;
    idx_t low_aggregate_index = 0;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    bool order_nulls_first = false;
};

enum StageGroupedJoinSlot : NativeSlotId {
    STAGE_BUILD_KEY = 0,
    STAGE_BUILD_GROUP = 1,
    STAGE_BUILD_COMMIT = 2,
    STAGE_BUILD_RECEIPT = 3,
    STAGE_BUILD_SHIP = 4,
    STAGE_BUILD_MODE_A = 5,
    STAGE_BUILD_MODE_B = 6,
    STAGE_BUILD_PREDICATE = 7,
    STAGE_PROBE_KEY = 8,
    STAGE_PROBE_PRIORITY = 9,
    STAGE_JOINED_PRIORITY = 10,
    STAGE_JOINED_GROUP = 11,
    STAGE_PRIORITY_EQ_A = 12,
    STAGE_PRIORITY_EQ_B = 13,
    STAGE_PRIORITY_NE_A = 14,
    STAGE_PRIORITY_NE_B = 15,
    STAGE_HIGH_VALUE = 16,
    STAGE_LOW_VALUE = 17,
    STAGE_GROUP_ID = 18,
    STAGE_AGGREGATE_0 = 19,
    STAGE_AGGREGATE_1 = 20,
    STAGE_SELECTED_GROUP_ID = 21,
    STAGE_PUBLIC_0 = 22,
    STAGE_PUBLIC_1 = 23,
    STAGE_PUBLIC_2 = 24,
};

enum StageGroupedJoinStage : NativeStageId {
    STAGE_BUILD_SCAN = 0,
    STAGE_BUILD_EVALUATE = 1,
    STAGE_HASH_BUILD = 2,
    STAGE_PROBE_SCAN = 3,
    STAGE_HASH_PROBE = 4,
    STAGE_POSTJOIN_EVALUATE = 5,
    STAGE_GROUP_ENCODE = 6,
    STAGE_GROUP_UPDATE = 7,
    STAGE_FINAL_ORDER = 8,
    STAGE_FINAL_PROJECT = 9,
};

constexpr NativeStateId STAGE_JOIN_STATE = 0;
constexpr NativeStateId STAGE_GROUP_STATE = 1;
constexpr NativeStateId STAGE_AGGREGATE_STATE = 2;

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

bool ResolveStageJoinColumn(const BoundColumnRefExpression &reference,
                            const StageGroupedJoinShape &shape,
                            StageJoinSide &side, idx_t &scan_index,
                            string &error) {
    idx_t probe_index = 0;
    string probe_error;
    const bool probe = TryResolveGroupedScanBinding(
        *shape.probe_source, reference, *shape.probe_get, probe_index,
        probe_error);
    bool resolved_probe = probe;
    if (!resolved_probe) {
        resolved_probe = TryResolveGroupedScanBinding(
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
    if (!resolved_probe && !build) {
        const LogicalOperator *current = shape.aggregate_input;
        while (current && current != shape.join) {
            if (current->type != LogicalOperatorType::LOGICAL_PROJECTION ||
                current->children.size() != 1) {
                break;
            }
            auto &projection = current->Cast<LogicalProjection>();
            if (reference.binding.table_index == projection.table_index &&
                reference.binding.column_index <
                    projection.expressions.size()) {
                const auto *mapped = StripInternalGroupedKeyWrappers(
                    projection.expressions[reference.binding.column_index]
                        .get());
                if (!mapped || mapped->GetExpressionClass() !=
                                   ExpressionClass::BOUND_COLUMN_REF) {
                    error = "stage graph projected column is not a direct join input";
                    return false;
                }
                return ResolveStageJoinColumn(
                    mapped->Cast<BoundColumnRefExpression>(), shape, side,
                    scan_index, error);
            }
            current = current->children[0].get();
        }
        error = "stage graph column is outside both join inputs";
        return false;
    }
    if (resolved_probe && build) {
        error = "stage graph column resolves to both join inputs";
        return false;
    }
    side = resolved_probe ? StageJoinSide::PROBE : StageJoinSide::BUILD;
    scan_index = resolved_probe ? probe_index : build_index;
    return true;
}

bool IsStageJoinColumn(const Expression &expression,
                       const StageGroupedJoinShape &shape,
                       StageJoinSide expected_side, idx_t expected_index) {
    if (expression.GetExpressionClass() !=
        ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    auto &reference = expression.Cast<BoundColumnRefExpression>();
    if (reference.depth != 0) {
        return false;
    }
    StageJoinSide side;
    idx_t index = 0;
    string error;
    return ResolveStageJoinColumn(reference, shape, side, index, error) &&
           side == expected_side && index == expected_index;
}

bool TryParseStageCaseAggregate(
    const BoundAggregateExpression &aggregate,
    const Expression &case_input,
    const StageGroupedJoinShape &shape, ExpressionType conjunction_type,
    ExpressionType comparison_type, idx_t &priority_index,
    vector<string> &literals, string &error) {
    if ((!StringUtil::CIEquals(aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(aggregate.function.name, "sum_no_overflow")) ||
        aggregate.IsDistinct() || aggregate.filter || aggregate.order_bys ||
        aggregate.children.size() != 1 ||
        aggregate.return_type.id() != LogicalTypeId::HUGEINT ||
        case_input.GetExpressionClass() != ExpressionClass::BOUND_CASE) {
        error = "stage graph aggregate must be one plain HUGEINT SUM over INTEGER CASE";
        return false;
    }
    auto &case_expression = case_input.Cast<BoundCaseExpression>();
    if (case_expression.return_type.id() != LogicalTypeId::INTEGER ||
        case_expression.case_checks.size() != 1 ||
        !case_expression.else_expr) {
        error = "stage graph SUM input must be one INTEGER CASE branch";
        return false;
    }
    int32_t then_value = 0;
    int32_t else_value = 0;
    auto &check = case_expression.case_checks[0];
    if (!check.when_expr || !check.then_expr ||
        !TryStageIntegerConstant(*check.then_expr, then_value) ||
        !TryStageIntegerConstant(*case_expression.else_expr, else_value) ||
        then_value != 1 || else_value != 0 ||
        check.when_expr->GetExpressionClass() !=
            ExpressionClass::BOUND_CONJUNCTION) {
        error = "stage graph CASE must map its condition to exact INTEGER 1 ELSE 0";
        return false;
    }
    auto &conjunction = check.when_expr->Cast<BoundConjunctionExpression>();
    if (conjunction.GetExpressionType() != conjunction_type ||
        conjunction.children.size() != 2) {
        error = "stage graph CASE condition must contain exactly two canonical comparisons";
        return false;
    }

    literals.clear();
    optional_idx resolved_priority;
    for (auto &child : conjunction.children) {
        if (child->GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON) {
            error = "stage graph CASE condition contains a non-comparison term";
            return false;
        }
        auto &comparison = child->Cast<BoundComparisonExpression>();
        string literal;
        if (comparison.GetExpressionType() != comparison_type ||
            comparison.left->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            !TryStageStringConstant(*comparison.right, literal)) {
            error = "stage graph CASE comparisons must be direct VARCHAR column-to-constant terms";
            return false;
        }
        auto &reference = comparison.left->Cast<BoundColumnRefExpression>();
        StageJoinSide side;
        idx_t index = 0;
        if (reference.depth != 0 ||
            !ResolveStageJoinColumn(reference, shape, side, index, error) ||
            side != StageJoinSide::PROBE ||
            NativeScanColumnType(*shape.probe_get, index).id() !=
                LogicalTypeId::VARCHAR) {
            error = "stage graph CASE must reference one direct probe VARCHAR column";
            return false;
        }
        if (resolved_priority.IsValid() &&
            resolved_priority.GetIndex() != index) {
            error = "stage graph CASE comparisons reference different probe columns";
            return false;
        }
        resolved_priority = index;
        literals.push_back(std::move(literal));
    }
    std::sort(literals.begin(), literals.end());
    if (!resolved_priority.IsValid() || literals[0] == literals[1]) {
        error = "stage graph CASE requires two distinct VARCHAR literals";
        return false;
    }
    priority_index = resolved_priority.GetIndex();
    return true;
}

bool TryExtractStageStringSet(const Expression &expression,
                              const StageGroupedJoinShape &shape,
                              StageJoinSide expected_side,
                              idx_t &column_index, vector<string> &literals) {
    vector<const Expression *> comparisons;
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        auto &in = expression.Cast<BoundOperatorExpression>();
        if (in.GetExpressionType() != ExpressionType::COMPARE_IN ||
            in.children.size() != 3) {
            return false;
        }
        auto &column = *in.children[0];
        if (column.GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        auto &reference = column.Cast<BoundColumnRefExpression>();
        StageJoinSide side;
        string error;
        if (reference.depth != 0 ||
            !ResolveStageJoinColumn(reference, shape, side, column_index,
                                    error) ||
            side != expected_side) {
            return false;
        }
        literals.clear();
        for (idx_t index = 1; index < in.children.size(); ++index) {
            string literal;
            if (!TryStageStringConstant(*in.children[index], literal)) {
                return false;
            }
            literals.push_back(std::move(literal));
        }
    } else if (expression.GetExpressionClass() ==
               ExpressionClass::BOUND_CONJUNCTION) {
        auto &or_expression = expression.Cast<BoundConjunctionExpression>();
        if (or_expression.GetExpressionType() !=
                ExpressionType::CONJUNCTION_OR ||
            or_expression.children.size() != 2) {
            return false;
        }
        optional_idx common_column;
        literals.clear();
        for (auto &child : or_expression.children) {
            if (child->GetExpressionClass() !=
                ExpressionClass::BOUND_COMPARISON) {
                return false;
            }
            auto &comparison = child->Cast<BoundComparisonExpression>();
            if (comparison.GetExpressionType() !=
                    ExpressionType::COMPARE_EQUAL ||
                comparison.left->GetExpressionClass() !=
                    ExpressionClass::BOUND_COLUMN_REF) {
                return false;
            }
            auto &reference =
                comparison.left->Cast<BoundColumnRefExpression>();
            StageJoinSide side;
            idx_t index = 0;
            string error;
            string literal;
            if (reference.depth != 0 ||
                !ResolveStageJoinColumn(reference, shape, side, index, error) ||
                side != expected_side ||
                !TryStageStringConstant(*comparison.right, literal) ||
                (common_column.IsValid() && common_column.GetIndex() != index)) {
                return false;
            }
            common_column = index;
            literals.push_back(std::move(literal));
        }
        if (!common_column.IsValid()) {
            return false;
        }
        column_index = common_column.GetIndex();
    } else {
        return false;
    }
    std::sort(literals.begin(), literals.end());
    return literals.size() == 2 && literals[0] != literals[1];
}

bool TryParseStageBuildResidual(const StageGroupedJoinShape &shape,
                                StageGroupedJoinRoles &roles,
                                string &error) {
    if (!shape.build_filter || shape.build_filter->expressions.size() != 3) {
        error = "stage graph build filter requires exactly three residual predicates";
        return false;
    }
    vector<std::pair<idx_t, idx_t>> date_edges;
    bool saw_modes = false;
    for (auto &expression : shape.build_filter->expressions) {
        idx_t mode_index = 0;
        vector<string> modes;
        if (TryExtractStageStringSet(*expression, shape, StageJoinSide::BUILD,
                                     mode_index, modes)) {
            if (saw_modes ||
                NativeScanColumnType(*shape.build_get, mode_index).id() !=
                    LogicalTypeId::VARCHAR) {
                error = "stage graph build mode predicate is duplicated or not VARCHAR";
                return false;
            }
            saw_modes = true;
            roles.build_group = mode_index;
            roles.mode_literal_a = modes[0];
            roles.mode_literal_b = modes[1];
            continue;
        }
        if (expression->GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON) {
            error = "stage graph build residual contains an unsupported predicate";
            return false;
        }
        auto &comparison = expression->Cast<BoundComparisonExpression>();
        if (comparison.GetExpressionType() != ExpressionType::COMPARE_LESSTHAN ||
            comparison.left->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            comparison.right->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "stage graph build date edges must be direct strict-less comparisons";
            return false;
        }
        auto &left = comparison.left->Cast<BoundColumnRefExpression>();
        auto &right = comparison.right->Cast<BoundColumnRefExpression>();
        StageJoinSide left_side;
        StageJoinSide right_side;
        idx_t left_index = 0;
        idx_t right_index = 0;
        string resolve_error;
        if (!ResolveStageJoinColumn(left, shape, left_side, left_index,
                                    resolve_error) ||
            !ResolveStageJoinColumn(right, shape, right_side, right_index,
                                    resolve_error) ||
            left_side != StageJoinSide::BUILD ||
            right_side != StageJoinSide::BUILD || left_index == right_index ||
            NativeScanColumnType(*shape.build_get, left_index).id() !=
                LogicalTypeId::DATE ||
            NativeScanColumnType(*shape.build_get, right_index).id() !=
                LogicalTypeId::DATE) {
            error = "stage graph build date edge bindings are invalid";
            return false;
        }
        date_edges.emplace_back(left_index, right_index);
    }
    if (!saw_modes || date_edges.size() != 2) {
        error = "stage graph build filter is missing mode or date predicates";
        return false;
    }
    bool found_chain = false;
    for (auto &first : date_edges) {
        for (auto &second : date_edges) {
            if (&first == &second || first.second != second.first ||
                first.first == second.second) {
                continue;
            }
            if (found_chain) {
                error = "stage graph build date edges form an ambiguous chain";
                return false;
            }
            roles.build_ship = first.first;
            roles.build_commit = first.second;
            roles.build_receipt = second.second;
            found_chain = true;
        }
    }
    if (!found_chain) {
        error = "stage graph build date edges do not form ship<commit<receipt";
        return false;
    }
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

bool TryParseStageBuildDateWindow(const StageGroupedJoinShape &shape,
                                  StageGroupedJoinRoles &roles,
                                  string &error) {
    const TableFilter *receipt_filter = nullptr;
    vector<std::pair<idx_t, const TableFilter *>> derived_filters;
    for (auto &entry : shape.build_get->table_filters.filters) {
        auto scan_index = FindScanColumn(*shape.build_get, entry.first);
        if (!scan_index.IsValid()) {
            error = "stage graph build scan filter column is unavailable";
            return false;
        }
        if (scan_index.GetIndex() == roles.build_receipt) {
            if (receipt_filter) {
                error = "stage graph build scan contains duplicate receipt filters";
                return false;
            }
            receipt_filter = entry.second.get();
        } else {
            derived_filters.emplace_back(scan_index.GetIndex(),
                                         entry.second.get());
        }
    }
    if (!receipt_filter ||
        receipt_filter->filter_type == TableFilterType::OPTIONAL_FILTER) {
        error = "stage graph build scan requires one semantic receipt date window";
        return false;
    }
    bool saw_lower = false;
    bool saw_upper = false;
    if (!ParseStageDateWindow(*receipt_filter, saw_lower, saw_upper,
                              roles.receipt_lower, roles.receipt_upper) ||
        !saw_lower || !saw_upper ||
        roles.receipt_lower.days >= roles.receipt_upper.days) {
        error = "stage graph pushed receipt window must be [lower, upper) over DATE";
        return false;
    }

    bool saw_commit_upper = false;
    bool saw_ship_upper = false;
    bool saw_mode_set = false;
    const vector<string> modes {roles.mode_literal_a, roles.mode_literal_b};
    for (auto &entry : derived_filters) {
        if (entry.first == roles.build_commit && !saw_commit_upper &&
            IsStageDerivedDateUpperFilter(*entry.second,
                                          roles.receipt_upper)) {
            saw_commit_upper = true;
        } else if (entry.first == roles.build_ship && !saw_ship_upper &&
                   IsStageDerivedDateUpperFilter(*entry.second,
                                                 roles.receipt_upper)) {
            saw_ship_upper = true;
        } else if (entry.first == roles.build_group && !saw_mode_set &&
                   IsStageDerivedStringSetFilter(*entry.second, modes)) {
            saw_mode_set = true;
        } else {
            error = "stage graph build scan contains a non-derived or malformed pushed filter";
            return false;
        }
    }
    return true;
}

bool TryResolveStageAggregateBinding(ColumnBinding binding,
                                     const LogicalOperator &source,
                                     const LogicalAggregate &aggregate,
                                     idx_t &output_index, string &error) {
    const LogicalOperator *current = &source;
    while (current != &aggregate) {
        if (current->children.size() != 1) {
            error = "stage graph output wrapper is not unary";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            current = current->children[0].get();
            continue;
        }
        if (current->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            error = "stage graph output contains an unsupported wrapper";
            return false;
        }
        auto &projection = current->Cast<LogicalProjection>();
        if (binding.table_index != projection.table_index ||
            binding.column_index >= projection.expressions.size()) {
            error = "stage graph output binding is outside its projection";
            return false;
        }
        const auto *expression = StripInternalGroupedKeyWrappers(
            projection.expressions[binding.column_index].get());
        if (!expression || expression->GetExpressionClass() !=
                               ExpressionClass::BOUND_COLUMN_REF) {
            error = "stage graph output projection must contain only direct references";
            return false;
        }
        auto &reference = expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0) {
            error = "stage graph output projection contains a correlated reference";
            return false;
        }
        binding = reference.binding;
        current = current->children[0].get();
    }
    auto bindings = const_cast<LogicalAggregate &>(aggregate).GetColumnBindings();
    for (idx_t index = 0; index < bindings.size(); ++index) {
        if (bindings[index] == binding) {
            output_index = index;
            return true;
        }
    }
    error = "stage graph output does not resolve to the grouped aggregate";
    return false;
}

bool TryResolveStageAggregateOutput(const Expression &expression,
                                    const LogicalOperator &source,
                                    const LogicalAggregate &aggregate,
                                    idx_t &output_index, string &error) {
    const auto *stripped = StripInternalGroupedKeyWrappers(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "stage graph output must be a direct grouped reference";
        return false;
    }
    auto &reference = stripped->Cast<BoundColumnRefExpression>();
    if (reference.depth != 0) {
        error = "stage graph output contains a correlated reference";
        return false;
    }
    return TryResolveStageAggregateBinding(reference.binding, source,
                                           aggregate, output_index, error);
}

bool TryParseStageJoinRoles(const StageGroupedJoinShape &shape,
                            StageGroupedJoinRoles &roles, string &error) {
    auto &join = *shape.join;
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 ||
        join.predicate ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL) {
        error = "stage graph requires one predicate-free INNER equality join";
        return false;
    }
    auto &condition = join.conditions[0];
    if (condition.left->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        condition.right->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
        error = "stage graph join keys must be direct columns";
        return false;
    }
    StageJoinSide left_side;
    StageJoinSide right_side;
    idx_t left_index = 0;
    idx_t right_index = 0;
    auto &left = condition.left->Cast<BoundColumnRefExpression>();
    auto &right = condition.right->Cast<BoundColumnRefExpression>();
    if (left.depth != 0 || right.depth != 0 ||
        !ResolveStageJoinColumn(left, shape, left_side, left_index, error) ||
        !ResolveStageJoinColumn(right, shape, right_side, right_index, error) ||
        left_side == right_side) {
        error = "stage graph equality must connect one direct column from each join input";
        return false;
    }
    roles.probe_key = left_side == StageJoinSide::PROBE ? left_index
                                                        : right_index;
    roles.build_key = left_side == StageJoinSide::BUILD ? left_index
                                                        : right_index;
    if (NativeScanColumnType(*shape.probe_get, roles.probe_key).id() !=
            LogicalTypeId::BIGINT ||
        NativeScanColumnType(*shape.build_get, roles.build_key).id() !=
            LogicalTypeId::BIGINT) {
        error = "stage graph join keys must use exact BIGINT carriers";
        return false;
    }
    return true;
}

const Expression *ResolveStageAggregateInputExpression(
    const Expression &expression, const StageGroupedJoinShape &shape,
    string &error) {
    const Expression *current_expression =
        StripInternalGroupedKeyWrappers(&expression);
    const LogicalOperator *current_source = shape.aggregate_input;
    while (current_expression &&
           current_expression->GetExpressionClass() ==
               ExpressionClass::BOUND_COLUMN_REF &&
           current_source != shape.join) {
        if (!current_source || current_source->type !=
                                   LogicalOperatorType::LOGICAL_PROJECTION ||
            current_source->children.size() != 1) {
            error = "stage graph aggregate input has an unsupported wrapper";
            return nullptr;
        }
        auto &reference =
            current_expression->Cast<BoundColumnRefExpression>();
        auto &projection = current_source->Cast<LogicalProjection>();
        if (reference.depth != 0 ||
            reference.binding.table_index != projection.table_index ||
            reference.binding.column_index >= projection.expressions.size()) {
            error = "stage graph aggregate input binding is outside its projection";
            return nullptr;
        }
        current_expression = StripInternalGroupedKeyWrappers(
            projection.expressions[reference.binding.column_index].get());
        current_source = current_source->children[0].get();
    }
    if (!current_expression) {
        error = "stage graph aggregate input expression is empty";
        return nullptr;
    }
    return current_expression;
}

bool TryParseStageGroupedRoles(const LogicalOperator &root,
                               const StageGroupedJoinShape &shape,
                               StageGroupedJoinRoles &roles, string &error) {
    auto &aggregate = *shape.aggregate;
    if (aggregate.groups.size() != 1 || aggregate.expressions.size() != 2 ||
        !TryValidateCanonicalGroupingSet(aggregate, error)) {
        if (error.empty()) {
            error = "stage graph requires one group key and two aggregates";
        }
        return false;
    }
    const auto *group = ResolveStageAggregateInputExpression(
        *aggregate.groups[0], shape, error);
    if (!group || group->GetExpressionClass() !=
                      ExpressionClass::BOUND_COLUMN_REF) {
        error = "stage graph group key must be a direct VARCHAR column";
        return false;
    }
    auto &group_reference = group->Cast<BoundColumnRefExpression>();
    StageJoinSide group_side;
    idx_t group_index = 0;
    if (group_reference.depth != 0 ||
        !ResolveStageJoinColumn(group_reference, shape, group_side,
                                group_index, error) ||
        group_side != StageJoinSide::BUILD ||
        group_index != roles.build_group ||
        NativeScanColumnType(*shape.build_get, group_index).id() !=
            LogicalTypeId::VARCHAR) {
        error = "stage graph group key must be the filtered build VARCHAR column";
        return false;
    }

    optional_idx high_index;
    optional_idx low_index;
    idx_t priority_index = 0;
    vector<string> high_literals;
    vector<string> low_literals;
    for (idx_t index = 0; index < aggregate.expressions.size(); ++index) {
        if (aggregate.expressions[index]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
            error = "stage graph aggregate expression is not bound";
            return false;
        }
        auto &candidate = aggregate.expressions[index]
                              ->Cast<BoundAggregateExpression>();
        if (candidate.children.size() != 1) {
            error = "stage graph aggregate must contain one projected CASE input";
            return false;
        }
        const auto *case_input = ResolveStageAggregateInputExpression(
            *candidate.children[0], shape, error);
        if (!case_input) {
            return false;
        }
        idx_t candidate_priority = 0;
        vector<string> candidate_literals;
        string high_error;
        if (TryParseStageCaseAggregate(
                candidate, *case_input, shape, ExpressionType::CONJUNCTION_OR,
                ExpressionType::COMPARE_EQUAL, candidate_priority,
                candidate_literals, high_error)) {
            if (high_index.IsValid()) {
                error = "stage graph contains duplicate high-priority aggregates";
                return false;
            }
            high_index = index;
            priority_index = candidate_priority;
            high_literals = std::move(candidate_literals);
            continue;
        }
        string low_error;
        if (TryParseStageCaseAggregate(
                candidate, *case_input, shape, ExpressionType::CONJUNCTION_AND,
                ExpressionType::COMPARE_NOTEQUAL, candidate_priority,
                candidate_literals, low_error)) {
            if (low_index.IsValid()) {
                error = "stage graph contains duplicate low-priority aggregates";
                return false;
            }
            low_index = index;
            if (high_index.IsValid() && candidate_priority != priority_index) {
                error = "stage graph CASE aggregates reference different probe columns";
                return false;
            }
            priority_index = candidate_priority;
            low_literals = std::move(candidate_literals);
            continue;
        }
        error = "stage graph aggregate is neither the exact high nor low CASE SUM shape (high: " +
                high_error + "; low: " + low_error + ")";
        return false;
    }
    if (!high_index.IsValid() || !low_index.IsValid() ||
        high_literals != low_literals ||
        NativeScanColumnType(*shape.probe_get, priority_index).id() !=
            LogicalTypeId::VARCHAR) {
        error = "stage graph requires complementary high/low CASE aggregates over one literal pair";
        return false;
    }
    roles.probe_priority = priority_index;
    roles.high_literal_a = high_literals[0];
    roles.high_literal_b = high_literals[1];
    roles.high_aggregate_index = high_index.GetIndex();
    roles.low_aggregate_index = low_index.GetIndex();

    if (shape.order->orders.size() != 1 ||
        shape.order->orders[0].type != OrderType::ASCENDING) {
        error = "stage graph requires one ascending grouped ORDER BY key";
        return false;
    }
    idx_t order_source = 0;
    if (!TryResolveStageAggregateOutput(
            *shape.order->orders[0].expression,
            *shape.order->children[0], aggregate, order_source, error) ||
        order_source != 0) {
        error = "stage graph ORDER BY must reference the sole group key";
        return false;
    }
    roles.order_nulls_first =
        shape.order->orders[0].null_order == OrderByNullType::NULLS_FIRST;

    roles.public_output_sources.clear();
    roles.public_output_types.clear();
    if (shape.outer_projection) {
        if (shape.outer_projection->expressions.size() != 3) {
            error = "stage graph public projection must contain three outputs";
            return false;
        }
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
        if (root.types.size() != bindings.size()) {
            error = "stage graph public wrapper types are unresolved without an explicit projection";
            return false;
        }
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
    if (sorted_sources != vector<idx_t>({0, 1, 2}) ||
        roles.public_output_types.size() != 3) {
        error = "stage graph public outputs must be a three-column grouped permutation";
        return false;
    }
    for (idx_t output = 0; output < 3; ++output) {
        const auto source = roles.public_output_sources[output];
        const auto &expected = source == 0
                                   ? LogicalType::VARCHAR
                                   : LogicalType::HUGEINT;
        if (roles.public_output_types[output] != expected) {
            error = "stage graph public output type differs from its grouped source";
            return false;
        }
    }
    return true;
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

void BuildStagePrebuildRuntime(const StageGroupedJoinRoles &roles,
                               NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = STAGE_BUILD_EVALUATE;
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_BUILD_GROUP, STAGE_BUILD_MODE_A, TQEX_STRING_PREDICATE_EQ,
        roles.mode_literal_a));
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_BUILD_GROUP, STAGE_BUILD_MODE_B, TQEX_STRING_PREDICATE_EQ,
        roles.mode_literal_b));
    runtime.expression_input_slots = {
        STAGE_BUILD_RECEIPT, STAGE_BUILD_COMMIT, STAGE_BUILD_SHIP,
        STAGE_BUILD_MODE_A, STAGE_BUILD_MODE_B};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.receipt_lower.days);
    AddStageExpressionOp(instructions,
                         TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.receipt_upper.days);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 1, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 2, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionColumn(instructions, 1, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 3, TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 4, TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(runtime, STAGE_BUILD_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    runtime.intersect_selection = true;
    runtime.predicate_slot = STAGE_BUILD_PREDICATE;
}

void AppendStageCaseOutput(NativeStageEvaluateRuntimeSpec &runtime,
                           NativeSlotId output_slot, int32_t left_input,
                           int32_t right_input, int32_t conjunction_opcode) {
    const auto offset = NumericCast<int64_t>(
        runtime.expression_instructions.size());
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, left_input,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, right_input,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, conjunction_opcode,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_INT32, 1);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_INT32, 0);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_CASE_WHEN,
                         TQEX_EXPRESSION_SCALAR_INT32);
    AddStageExpressionOutput(runtime, output_slot, offset,
                             TQEX_EXPRESSION_SCALAR_INT32);
}

void BuildStagePostjoinRuntime(const StageGroupedJoinRoles &roles,
                               NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = STAGE_POSTJOIN_EVALUATE;
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_JOINED_PRIORITY, STAGE_PRIORITY_EQ_A,
        TQEX_STRING_PREDICATE_EQ, roles.high_literal_a));
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_JOINED_PRIORITY, STAGE_PRIORITY_EQ_B,
        TQEX_STRING_PREDICATE_EQ, roles.high_literal_b));
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_JOINED_PRIORITY, STAGE_PRIORITY_NE_A,
        TQEX_STRING_PREDICATE_NE, roles.high_literal_a));
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_JOINED_PRIORITY, STAGE_PRIORITY_NE_B,
        TQEX_STRING_PREDICATE_NE, roles.high_literal_b));
    runtime.expression_input_slots = {
        STAGE_PRIORITY_EQ_A, STAGE_PRIORITY_EQ_B,
        STAGE_PRIORITY_NE_A, STAGE_PRIORITY_NE_B};
    AppendStageCaseOutput(runtime, STAGE_HIGH_VALUE, 0, 1,
                          TQEX_EXPRESSION_OPCODE_OR);
    AppendStageCaseOutput(runtime, STAGE_LOW_VALUE, 2, 3,
                          TQEX_EXPRESSION_OPCODE_AND);
}

unique_ptr<NativePlan> BuildStageGroupedJoinPlan(
    const LogicalOperator &root, const StageGroupedJoinShape &shape,
    const StageGroupedJoinRoles &roles, string &error) {
    if (!ValidateStageGroupedScan(*shape.probe_get, error) ||
        !ValidateStageGroupedScan(*shape.build_get, error)) {
        return nullptr;
    }
    if (!shape.probe_get->table_filters.filters.empty()) {
        error = "stage graph probe scan must not contain semantic table filters";
        return nullptr;
    }

    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->stage_requires_batch_bool_selection = true;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;

    NativeStageEvaluateRuntimeSpec prebuild_runtime;
    BuildStagePrebuildRuntime(roles, prebuild_runtime);
    NativeStageEvaluateRuntimeSpec postjoin_runtime;
    BuildStagePostjoinRuntime(roles, postjoin_runtime);

    vector<NativeTypedSlot> slots;
    slots.reserve(25);
    const auto add_slot = [&](NativeSlotId id,
                              NativeStageLogicalType logical,
                              NativeStagePhysicalType physical,
                              bool nullable) {
        slots.emplace_back(id, NativeStageSlotType(logical, physical,
                                                   nullable));
    };
    add_slot(STAGE_BUILD_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(STAGE_BUILD_GROUP, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(STAGE_BUILD_COMMIT, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(STAGE_BUILD_RECEIPT, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(STAGE_BUILD_SHIP, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(STAGE_BUILD_MODE_A, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_BUILD_MODE_B, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_BUILD_PREDICATE, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_PROBE_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(STAGE_PROBE_PRIORITY, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(STAGE_JOINED_PRIORITY, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(STAGE_JOINED_GROUP, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(STAGE_PRIORITY_EQ_A, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_PRIORITY_EQ_B, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_PRIORITY_NE_A, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_PRIORITY_NE_B, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_HIGH_VALUE, NativeStageLogicalType::INTEGER,
             NativeStagePhysicalType::INT32, false);
    add_slot(STAGE_LOW_VALUE, NativeStageLogicalType::INTEGER,
             NativeStagePhysicalType::INT32, false);
    add_slot(STAGE_GROUP_ID, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    add_slot(STAGE_AGGREGATE_0, NativeStageLogicalType::HUGEINT,
             NativeStagePhysicalType::INT128_RESULT, true);
    add_slot(STAGE_AGGREGATE_1, NativeStageLogicalType::HUGEINT,
             NativeStagePhysicalType::INT128_RESULT, true);
    add_slot(STAGE_SELECTED_GROUP_ID, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    for (idx_t output = 0; output < 3; ++output) {
        const auto output_slot = NumericCast<NativeSlotId>(
            STAGE_PUBLIC_0 + output);
        if (roles.public_output_sources[output] == 0) {
            add_slot(output_slot, NativeStageLogicalType::VARCHAR,
                     NativeStagePhysicalType::STRING, true);
        } else {
            add_slot(output_slot, NativeStageLogicalType::HUGEINT,
                     NativeStagePhysicalType::INT128_RESULT, true);
        }
    }

    const vector<NativeSlotId> build_scan_slots {
        STAGE_BUILD_KEY, STAGE_BUILD_GROUP, STAGE_BUILD_COMMIT,
        STAGE_BUILD_RECEIPT, STAGE_BUILD_SHIP};
    const vector<NativeSlotId> prebuild_outputs {
        STAGE_BUILD_MODE_A, STAGE_BUILD_MODE_B, STAGE_BUILD_PREDICATE};
    const vector<NativeSlotId> probe_scan_slots {
        STAGE_PROBE_KEY, STAGE_PROBE_PRIORITY};
    const vector<NativeSlotId> joined_slots {
        STAGE_JOINED_PRIORITY, STAGE_JOINED_GROUP};
    const vector<NativeSlotId> postjoin_outputs {
        STAGE_PRIORITY_EQ_A, STAGE_PRIORITY_EQ_B, STAGE_PRIORITY_NE_A,
        STAGE_PRIORITY_NE_B, STAGE_HIGH_VALUE, STAGE_LOW_VALUE};
    const vector<NativeSlotId> aggregate_slots {
        STAGE_AGGREGATE_0, STAGE_AGGREGATE_1};

    vector<NativeScanStageSpec> scan_specs;
    scan_specs.emplace_back(0, build_scan_slots, 1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(1, probe_scan_slots, 1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluate_specs;
    evaluate_specs.emplace_back(
        build_scan_slots, prebuild_outputs, STAGE_BUILD_PREDICATE, true,
        NumericCast<uint32_t>(prebuild_runtime.string_bools.size() +
                              prebuild_runtime.expression_instructions.size()));
    evaluate_specs.emplace_back(
        joined_slots, postjoin_outputs, NATIVE_STAGE_INVALID_ID, false,
        NumericCast<uint32_t>(postjoin_runtime.string_bools.size() +
                              postjoin_runtime.expression_instructions.size()));
    vector<NativeHashBuildStageSpec> build_specs;
    build_specs.emplace_back(
        STAGE_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {STAGE_BUILD_KEY},
        vector<NativeSlotId> {STAGE_BUILD_GROUP}, 262144,
        10ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probe_specs;
    probe_specs.emplace_back(
        STAGE_JOIN_STATE, vector<NativeSlotId> {STAGE_PROBE_KEY},
        vector<NativeSlotId> {STAGE_PROBE_PRIORITY},
        vector<NativeSlotId> {STAGE_BUILD_GROUP}, joined_slots);
    vector<NativeGroupEncodeStageSpec> group_specs;
    group_specs.emplace_back(
        STAGE_GROUP_STATE, vector<NativeSlotId> {STAGE_JOINED_GROUP},
        STAGE_GROUP_ID, 2);
    vector<NativeStageAggregateSpec> aggregates;
    for (idx_t aggregate_index = 0; aggregate_index < 2;
         ++aggregate_index) {
        aggregates.emplace_back(
            NativeStageAggregateKind::SUM,
            aggregate_index == roles.high_aggregate_index
                ? STAGE_HIGH_VALUE
                : STAGE_LOW_VALUE,
            aggregate_slots[aggregate_index]);
    }
    vector<NativeGroupUpdateStageSpec> update_specs;
    update_specs.emplace_back(STAGE_AGGREGATE_STATE, STAGE_GROUP_STATE,
                              STAGE_GROUP_ID, std::move(aggregates));
    vector<NativeFinalOrderStageSpec> order_specs;
    order_specs.emplace_back(
        vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            STAGE_JOINED_GROUP, false, roles.order_nulls_first)},
        STAGE_SELECTED_GROUP_ID, -1, 0, true);
    vector<NativeSlotId> final_inputs;
    vector<NativeSlotId> final_outputs;
    for (idx_t output = 0; output < 3; ++output) {
        const auto source = roles.public_output_sources[output];
        final_inputs.push_back(source == 0 ? STAGE_JOINED_GROUP
                                          : aggregate_slots[source - 1]);
        final_outputs.push_back(NumericCast<NativeSlotId>(STAGE_PUBLIC_0 +
                                                          output));
    }
    vector<NativeFinalProjectStageSpec> project_specs;
    project_specs.emplace_back(STAGE_SELECTED_GROUP_ID, final_inputs,
                               final_outputs);

    vector<NativeStageNode> nodes;
    nodes.emplace_back(STAGE_BUILD_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, build_scan_slots, 0);
    nodes.emplace_back(
        STAGE_BUILD_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {STAGE_BUILD_SCAN},
        vector<NativeStateId> {}, build_scan_slots, prebuild_outputs, 0);
    nodes.emplace_back(
        STAGE_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {STAGE_BUILD_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {STAGE_BUILD_KEY, STAGE_BUILD_GROUP},
        vector<NativeSlotId> {}, 0);
    nodes.emplace_back(STAGE_PROBE_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, probe_scan_slots, 1);
    nodes.emplace_back(
        STAGE_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {STAGE_PROBE_SCAN},
        vector<NativeStateId> {STAGE_JOIN_STATE}, probe_scan_slots,
        joined_slots, 0);
    nodes.emplace_back(
        STAGE_POSTJOIN_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {STAGE_HASH_PROBE},
        vector<NativeStateId> {}, joined_slots, postjoin_outputs, 1);
    nodes.emplace_back(
        STAGE_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {STAGE_POSTJOIN_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {STAGE_JOINED_GROUP},
        vector<NativeSlotId> {STAGE_GROUP_ID}, 0);
    nodes.emplace_back(
        STAGE_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {STAGE_GROUP_ENCODE},
        vector<NativeStateId> {STAGE_GROUP_STATE},
        vector<NativeSlotId> {STAGE_GROUP_ID, STAGE_HIGH_VALUE,
                              STAGE_LOW_VALUE},
        aggregate_slots, 0);
    nodes.emplace_back(
        STAGE_FINAL_ORDER, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {STAGE_GROUP_UPDATE},
        vector<NativeStateId> {STAGE_GROUP_STATE, STAGE_AGGREGATE_STATE},
        vector<NativeSlotId> {STAGE_JOINED_GROUP},
        vector<NativeSlotId> {STAGE_SELECTED_GROUP_ID}, 0);
    vector<NativeSlotId> project_node_inputs {STAGE_SELECTED_GROUP_ID};
    project_node_inputs.insert(project_node_inputs.end(), final_inputs.begin(),
                               final_inputs.end());
    nodes.emplace_back(
        STAGE_FINAL_PROJECT, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {STAGE_FINAL_ORDER},
        vector<NativeStateId> {}, project_node_inputs, final_outputs, 0);

    NativeStageGraphBudget budget(
        10, 25, 3, 1024ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 2, 2,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scan_specs),
        std::move(evaluate_specs), std::move(build_specs),
        std::move(probe_specs), std::move(group_specs),
        std::move(update_specs), std::move(order_specs),
        std::move(project_specs), STAGE_FINAL_PROJECT, std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " + std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec build_runtime;
    build_runtime.stage_id = STAGE_BUILD_SCAN;
    build_runtime.scan = CopyStageGroupedScan(*shape.build_get);
    build_runtime.output_slots = build_scan_slots;
    build_runtime.output_sources = {
        roles.build_key, roles.build_group, roles.build_commit,
        roles.build_receipt, roles.build_ship};
    plan->stage_scan_runtime_specs.push_back(std::move(build_runtime));
    NativeStageScanRuntimeSpec probe_runtime;
    probe_runtime.stage_id = STAGE_PROBE_SCAN;
    probe_runtime.scan = CopyStageGroupedScan(*shape.probe_get);
    probe_runtime.output_slots = probe_scan_slots;
    probe_runtime.output_sources = {roles.probe_key, roles.probe_priority};
    plan->stage_scan_runtime_specs.push_back(std::move(probe_runtime));
    plan->stage_evaluate_runtime_specs.push_back(std::move(prebuild_runtime));
    plan->stage_evaluate_runtime_specs.push_back(std::move(postjoin_runtime));
    plan->stage_graph = std::move(graph);
    return plan;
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

bool TryParseStageGroupedJoinShape(const LogicalOperator &root,
                                   StageGroupedJoinShape &shape,
                                   string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "stage graph outer projection must be unary";
            return false;
        }
        shape.outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        error = "stage graph grouped join requires a unary ORDER BY";
        return false;
    }
    shape.order = &current->Cast<LogicalOrder>();
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "stage graph grouped output projection must be unary";
            return false;
        }
        if (!shape.output_projection) {
            shape.output_projection = &current->Cast<LogicalProjection>();
        }
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "stage graph grouped join requires an aggregate child";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "stage graph aggregate input projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "stage graph grouped join requires a binary comparison join";
        return false;
    }
    shape.join = &current->Cast<LogicalComparisonJoin>();
    shape.probe_source = current->children[0].get();
    shape.build_source = current->children[1].get();
    shape.probe_get = FindStageUnaryBaseGet(*shape.probe_source, nullptr);
    shape.build_get =
        FindStageUnaryBaseGet(*shape.build_source, &shape.build_filter);
    if (!shape.probe_get || !shape.build_get || !shape.build_filter) {
        error = "stage graph grouped join requires an unfiltered left probe and filtered right build scan";
        return false;
    }
    return true;
}

bool IsStageGroupedJoinCandidate(const LogicalOperator &root) {
    StageGroupedJoinShape shape;
    string error;
    return TryParseStageGroupedJoinShape(root, shape, error) &&
           shape.aggregate->groups.size() == 1 &&
           shape.aggregate->expressions.size() == 2;
}

NativePlanCandidate LowerStageGroupedJoinScan(const LogicalOperator &root) {
    StageGroupedJoinShape shape;
    string error;
    if (!TryParseStageGroupedJoinShape(root, shape, error)) {
        return UnsupportedExpression(root, error, "ORDER_BY/PROJECTION/AGGREGATE/JOIN");
    }
    StageGroupedJoinRoles roles;
    if (!TryParseStageJoinRoles(shape, roles, error) ||
        !TryParseStageBuildResidual(shape, roles, error) ||
        !TryParseStageBuildDateWindow(shape, roles, error) ||
        !TryParseStageGroupedRoles(root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error, "ORDER_BY/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    auto plan = BuildStageGroupedJoinPlan(root, shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error, "ORDER_BY/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless grouped join lowered to a validated native stage graph",
        "ORDER_BY/PROJECTION/AGGREGATE/JOIN/stage_graph");
    return result;
}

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

bool IsExactStageRevenueDecimal(const LogicalType &type, uint8_t width,
                                uint8_t scale, PhysicalType physical) {
    return type.id() == LogicalTypeId::DECIMAL &&
           DecimalType::GetWidth(type) == width &&
           DecimalType::GetScale(type) == scale &&
           type.InternalType() == physical;
}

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

struct StageSevenKeyRevenueTopNShape {
    const LogicalTopN *top_n = nullptr;
    const LogicalProjection *public_projection = nullptr;
    const LogicalOperator *ordered_source = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    const LogicalComparisonJoin *join_root = nullptr;
    struct Leaf {
        const LogicalOperator *source = nullptr;
        const LogicalGet *get = nullptr;
    };
    vector<Leaf> leaves;
    vector<const LogicalComparisonJoin *> joins;
};

struct StageSevenKeyLeafFilters {
    optional_idx string_equal_column;
    string string_equal_literal;
    optional_idx date_window_column;
    date_t date_lower;
    date_t date_upper;
};

struct StageSevenKeyRevenueTopNRoles {
    idx_t dimension_leaf = 0;
    idx_t entity_leaf = 0;
    idx_t dated_leaf = 0;
    idx_t fact_leaf = 0;
    idx_t dimension_key = 0;
    idx_t dimension_group = 0;
    idx_t entity_dimension_key = 0;
    idx_t entity_key = 0;
    idx_t dated_entity_key = 0;
    idx_t dated_fact_key = 0;
    idx_t dated_date = 0;
    idx_t fact_key = 0;
    idx_t fact_price = 0;
    idx_t fact_discount = 0;
    idx_t fact_flag = 0;
    string flag_literal;
    date_t date_lower;
    date_t date_upper;
    vector<idx_t> group_leaves;
    vector<idx_t> group_scan_indices;
    vector<LogicalType> group_types;
    vector<idx_t> entity_group_positions;
    idx_t dimension_group_position = 0;
    idx_t entity_key_group_position = 0;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    bool revenue_nulls_first = false;
};

enum StageSevenKeyRevenueSlot : NativeSlotId {
    SEVEN_DIMENSION_KEY = 0,
    SEVEN_DIMENSION_GROUP = 1,
    SEVEN_DATED_ENTITY_KEY = 2,
    SEVEN_DATED_FACT_KEY = 3,
    SEVEN_DATED_DATE = 4,
    SEVEN_DATED_PREDICATE = 5,
    SEVEN_ENTITY_DIMENSION_KEY = 6,
    SEVEN_ENTITY_GROUP_0 = 7,
    SEVEN_ENTITY_GROUP_1 = 8,
    SEVEN_ENTITY_GROUP_2 = 9,
    SEVEN_ENTITY_GROUP_3 = 10,
    SEVEN_ENTITY_GROUP_4 = 11,
    SEVEN_ENTITY_GROUP_5 = 12,
    SEVEN_DIMENSION_JOIN_GROUP_0 = 13,
    SEVEN_DIMENSION_JOIN_GROUP_1 = 14,
    SEVEN_DIMENSION_JOIN_GROUP_2 = 15,
    SEVEN_DIMENSION_JOIN_GROUP_3 = 16,
    SEVEN_DIMENSION_JOIN_GROUP_4 = 17,
    SEVEN_DIMENSION_JOIN_GROUP_5 = 18,
    SEVEN_DIMENSION_JOIN_LABEL = 19,
    SEVEN_DATED_JOIN_GROUP_0 = 20,
    SEVEN_DATED_JOIN_GROUP_1 = 21,
    SEVEN_DATED_JOIN_GROUP_2 = 22,
    SEVEN_DATED_JOIN_GROUP_3 = 23,
    SEVEN_DATED_JOIN_GROUP_4 = 24,
    SEVEN_DATED_JOIN_GROUP_5 = 25,
    SEVEN_DATED_JOIN_GROUP_6 = 26,
    SEVEN_DATED_JOIN_FACT_KEY = 27,
    SEVEN_FACT_KEY = 28,
    SEVEN_FACT_PRICE = 29,
    SEVEN_FACT_DISCOUNT = 30,
    SEVEN_FACT_FLAG = 31,
    SEVEN_FACT_FLAG_MATCH = 32,
    SEVEN_FACT_VALUE = 33,
    SEVEN_FINAL_VALUE = 34,
    SEVEN_FINAL_GROUP_0 = 35,
    SEVEN_FINAL_GROUP_1 = 36,
    SEVEN_FINAL_GROUP_2 = 37,
    SEVEN_FINAL_GROUP_3 = 38,
    SEVEN_FINAL_GROUP_4 = 39,
    SEVEN_FINAL_GROUP_5 = 40,
    SEVEN_FINAL_GROUP_6 = 41,
    SEVEN_GROUP_ID = 42,
    SEVEN_REVENUE_SUM = 43,
    SEVEN_SELECTED_GROUP_ID = 44,
    SEVEN_PUBLIC_0 = 45,
    SEVEN_PUBLIC_1 = 46,
    SEVEN_PUBLIC_2 = 47,
    SEVEN_PUBLIC_3 = 48,
    SEVEN_PUBLIC_4 = 49,
    SEVEN_PUBLIC_5 = 50,
    SEVEN_PUBLIC_6 = 51,
    SEVEN_PUBLIC_7 = 52,
};

enum StageSevenKeyRevenueStage : NativeStageId {
    SEVEN_DIMENSION_SCAN = 0,
    SEVEN_DIMENSION_HASH_BUILD = 1,
    SEVEN_DATED_SCAN = 2,
    SEVEN_DATED_EVALUATE = 3,
    SEVEN_DATED_HASH_BUILD = 4,
    SEVEN_ENTITY_SCAN = 5,
    SEVEN_DIMENSION_HASH_PROBE = 6,
    SEVEN_DATED_HASH_PROBE = 7,
    SEVEN_ENRICHED_HASH_BUILD = 8,
    SEVEN_FACT_SCAN = 9,
    SEVEN_FACT_EVALUATE = 10,
    SEVEN_FACT_HASH_PROBE = 11,
    SEVEN_GROUP_ENCODE = 12,
    SEVEN_GROUP_UPDATE = 13,
    SEVEN_FINAL_ORDER = 14,
    SEVEN_FINAL_PROJECT = 15,
};

constexpr NativeStateId SEVEN_DIMENSION_JOIN_STATE = 0;
constexpr NativeStateId SEVEN_DATED_JOIN_STATE = 1;
constexpr NativeStateId SEVEN_ENRICHED_JOIN_STATE = 2;
constexpr NativeStateId SEVEN_GROUP_STATE = 3;
constexpr NativeStateId SEVEN_AGGREGATE_STATE = 4;

bool CollectStageSevenKeyJoinTree(
    const LogicalOperator *source, StageSevenKeyRevenueTopNShape &shape,
    string &error) {
    const auto *peeled = PeelStageRevenueUnary(source);
    if (!peeled) {
        error = "seven-key revenue join branch has a malformed unary wrapper";
        return false;
    }
    if (peeled->type == LogicalOperatorType::LOGICAL_GET) {
        StageSevenKeyRevenueTopNShape::Leaf leaf;
        leaf.source = source;
        leaf.get = &peeled->Cast<LogicalGet>();
        shape.leaves.push_back(leaf);
        return true;
    }
    if (peeled->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        peeled->children.size() != 2) {
        error = "seven-key revenue join leaves must resolve to base scans";
        return false;
    }
    auto &join = peeled->Cast<LogicalComparisonJoin>();
    shape.joins.push_back(&join);
    return CollectStageSevenKeyJoinTree(join.children[0].get(), shape,
                                        error) &&
           CollectStageSevenKeyJoinTree(join.children[1].get(), shape,
                                        error);
}

bool TryParseStageSevenKeyRevenueShape(
    const LogicalOperator &root, StageSevenKeyRevenueTopNShape &shape,
    string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_TOP_N ||
        root.children.size() != 1) {
        error = "seven-key revenue stage graph requires a unary TOP_N root";
        return false;
    }
    shape.top_n = &root.Cast<LogicalTopN>();
    shape.ordered_source = root.children[0].get();
    const LogicalOperator *current = shape.ordered_source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "seven-key revenue output wrapper must be unary";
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
        error = "seven-key revenue TOP_N requires a projected grouped aggregate";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "seven-key revenue aggregate projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "seven-key revenue aggregate requires a three-level join tree";
        return false;
    }
    shape.join_root = &current->Cast<LogicalComparisonJoin>();
    if (!CollectStageSevenKeyJoinTree(current, shape, error) ||
        shape.leaves.size() != 4 || shape.joins.size() != 3) {
        if (error.empty()) {
            error = "seven-key revenue stage requires exactly four scans and three joins";
        }
        return false;
    }
    return true;
}

bool TryResolveStageSevenKeyColumn(
    const BoundColumnRefExpression &reference,
    const StageSevenKeyRevenueTopNShape &shape, idx_t &leaf_index,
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
            error = "seven-key revenue column resolves to multiple scans";
            return false;
        }
        resolved_leaf = index;
        resolved_scan = candidate_scan;
    }
    if (!resolved_leaf.IsValid()) {
        error = "seven-key revenue column is outside all stage scans";
        return false;
    }
    leaf_index = resolved_leaf.GetIndex();
    scan_index = resolved_scan;
    return true;
}

const Expression *ResolveStageSevenKeyAggregateInput(
    const Expression &expression,
    const StageSevenKeyRevenueTopNShape &shape, string &error) {
    const Expression *current_expression =
        StripInternalGroupedKeyWrappers(&expression);
    const LogicalOperator *current_source = shape.aggregate_input;
    while (current_expression &&
           current_expression->GetExpressionClass() ==
               ExpressionClass::BOUND_COLUMN_REF &&
           current_source != shape.join_root) {
        if (!current_source ||
            current_source->type !=
                LogicalOperatorType::LOGICAL_PROJECTION ||
            current_source->children.size() != 1) {
            error = "seven-key revenue aggregate input has an unsupported wrapper";
            return nullptr;
        }
        auto &reference =
            current_expression->Cast<BoundColumnRefExpression>();
        auto &projection = current_source->Cast<LogicalProjection>();
        if (reference.depth != 0 ||
            reference.binding.table_index != projection.table_index ||
            reference.binding.column_index >= projection.expressions.size()) {
            error = "seven-key revenue aggregate input is outside its projection";
            return nullptr;
        }
        current_expression = StripInternalGroupedKeyWrappers(
            projection.expressions[reference.binding.column_index].get());
        current_source = current_source->children[0].get();
    }
    if (!current_expression) {
        error = "seven-key revenue aggregate input expression is empty";
    }
    return current_expression;
}

bool TryResolveStageSevenKeyAggregateColumn(
    const Expression &expression,
    const StageSevenKeyRevenueTopNShape &shape, idx_t &leaf_index,
    idx_t &scan_index, string &error) {
    const auto *resolved =
        ResolveStageSevenKeyAggregateInput(expression, shape, error);
    if (!resolved || resolved->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "seven-key revenue grouped input must be a direct scan column";
        return false;
    }
    auto &reference = resolved->Cast<BoundColumnRefExpression>();
    return reference.depth == 0 &&
           TryResolveStageSevenKeyColumn(reference, shape, leaf_index,
                                         scan_index, error);
}

bool TryParseStageSevenKeyLeafFilters(
    const StageSevenKeyRevenueTopNShape::Leaf &leaf,
    StageSevenKeyLeafFilters &filters, string &error) {
    for (auto &entry : leaf.get->table_filters.filters) {
        auto scan_index = FindScanColumn(*leaf.get, entry.first);
        if (!scan_index.IsValid()) {
            error = "seven-key revenue scan filter column is unavailable";
            return false;
        }
        const auto *filter = StageUnwrapOptionalTableFilter(*entry.second);
        if (!filter) {
            error = "seven-key revenue scan contains an empty optional filter";
            return false;
        }
        if (entry.second->filter_type == TableFilterType::OPTIONAL_FILTER) {
            continue;
        }
        const auto &type =
            NativeScanColumnType(*leaf.get, scan_index.GetIndex());
        if (type.id() == LogicalTypeId::VARCHAR &&
            filter->filter_type ==
                TableFilterType::CONSTANT_COMPARISON &&
            !filters.string_equal_column.IsValid()) {
            auto &comparison = filter->Cast<ConstantFilter>();
            if (comparison.comparison_type !=
                    ExpressionType::COMPARE_EQUAL ||
                comparison.constant.IsNull() ||
                comparison.constant.type().id() !=
                    LogicalTypeId::VARCHAR) {
                error = "seven-key revenue string predicate must be exact equality";
                return false;
            }
            filters.string_equal_column = scan_index;
            filters.string_equal_literal =
                comparison.constant.GetValue<string>();
            continue;
        }
        if (type.id() == LogicalTypeId::DATE &&
            !filters.date_window_column.IsValid()) {
            bool saw_lower = false;
            bool saw_upper = false;
            date_t lower;
            date_t upper;
            if (!ParseStageDateWindow(*filter, saw_lower, saw_upper, lower,
                                      upper) ||
                !saw_lower || !saw_upper || lower.days >= upper.days) {
                error = "seven-key revenue date predicate must be one [lower, upper) window";
                return false;
            }
            filters.date_window_column = scan_index;
            filters.date_lower = lower;
            filters.date_upper = upper;
            continue;
        }
        error = "seven-key revenue scan contains an extra semantic filter (scan=" +
                std::to_string(scan_index.GetIndex()) + ", logical=" +
                type.ToString() + ", filter=" +
                std::to_string(static_cast<uint8_t>(filter->filter_type));
        if (filter->filter_type ==
            TableFilterType::CONSTANT_COMPARISON) {
            auto &comparison = filter->Cast<ConstantFilter>();
            error += ", comparison=" +
                     std::to_string(static_cast<uint8_t>(
                         comparison.comparison_type)) +
                     ", value=" + comparison.constant.ToString();
        }
        error += ")";
        return false;
    }
    if (filters.string_equal_column.IsValid() &&
        filters.date_window_column.IsValid()) {
        error = "seven-key revenue scan cannot combine role-defining filters";
        return false;
    }
    return true;
}

bool TryParseStageSevenKeyScanRoles(
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles,
    vector<StageSevenKeyLeafFilters> &filters, string &error) {
    filters.resize(shape.leaves.size());
    optional_idx dated;
    optional_idx fact;
    for (idx_t index = 0; index < shape.leaves.size(); ++index) {
        if (!ValidateStageGroupedScan(*shape.leaves[index].get, error) ||
            !TryParseStageSevenKeyLeafFilters(shape.leaves[index],
                                              filters[index], error)) {
            return false;
        }
        if (filters[index].date_window_column.IsValid()) {
            if (dated.IsValid()) {
                error = "seven-key revenue contains multiple date-window scans";
                return false;
            }
            dated = index;
        } else if (filters[index].string_equal_column.IsValid()) {
            if (fact.IsValid()) {
                error = "seven-key revenue contains multiple string-filter scans";
                return false;
            }
            fact = index;
        }
    }
    if (!dated.IsValid() || !fact.IsValid()) {
        error = "seven-key revenue requires one date window and one string equality";
        return false;
    }
    roles.dated_leaf = dated.GetIndex();
    roles.fact_leaf = fact.GetIndex();
    roles.dated_date =
        filters[roles.dated_leaf].date_window_column.GetIndex();
    roles.date_lower = filters[roles.dated_leaf].date_lower;
    roles.date_upper = filters[roles.dated_leaf].date_upper;
    roles.fact_flag =
        filters[roles.fact_leaf].string_equal_column.GetIndex();
    roles.flag_literal = filters[roles.fact_leaf].string_equal_literal;
    return true;
}

bool TryParseStageSevenKeyGroups(
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles, string &error) {
    auto &aggregate = *shape.aggregate;
    if (aggregate.groups.size() != 7 ||
        aggregate.expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(aggregate, error)) {
        if (error.empty()) {
            error = "seven-key revenue requires exactly seven groups and one aggregate";
        }
        return false;
    }
    roles.group_leaves.clear();
    roles.group_scan_indices.clear();
    roles.group_types.clear();
    vector<vector<idx_t>> positions(shape.leaves.size());
    for (idx_t group = 0; group < aggregate.groups.size(); ++group) {
        idx_t leaf = 0;
        idx_t scan = 0;
        if (!TryResolveStageSevenKeyAggregateColumn(
                *aggregate.groups[group], shape, leaf, scan, error)) {
            return false;
        }
        const auto type = NativeScanColumnType(*shape.leaves[leaf].get,
                                               scan);
        const bool supported = type.id() == LogicalTypeId::BIGINT ||
                               type.id() == LogicalTypeId::VARCHAR ||
                               IsExactStageRevenueDecimal(
                                   type, 15, 2, PhysicalType::INT64);
        if (!supported) {
            error = "seven-key revenue group type is not BIGINT, VARCHAR, or DECIMAL(15,2)";
            return false;
        }
        roles.group_leaves.push_back(leaf);
        roles.group_scan_indices.push_back(scan);
        roles.group_types.push_back(type);
        positions[leaf].push_back(group);
    }

    optional_idx entity;
    optional_idx dimension;
    for (idx_t leaf = 0; leaf < shape.leaves.size(); ++leaf) {
        if (leaf == roles.dated_leaf || leaf == roles.fact_leaf) {
            if (!positions[leaf].empty()) {
                error = "seven-key revenue filtered scans cannot contribute group keys";
                return false;
            }
            continue;
        }
        if (positions[leaf].size() == 6 && !entity.IsValid()) {
            idx_t bigint_count = 0;
            idx_t decimal_count = 0;
            idx_t varchar_count = 0;
            for (auto position : positions[leaf]) {
                const auto &type = roles.group_types[position];
                bigint_count += type.id() == LogicalTypeId::BIGINT;
                decimal_count += type.id() == LogicalTypeId::DECIMAL;
                varchar_count += type.id() == LogicalTypeId::VARCHAR;
            }
            if (bigint_count == 1 && decimal_count == 1 &&
                varchar_count == 4) {
                entity = leaf;
                continue;
            }
        }
        if (positions[leaf].size() == 1 && !dimension.IsValid() &&
            roles.group_types[positions[leaf][0]].id() ==
                LogicalTypeId::VARCHAR) {
            dimension = leaf;
            continue;
        }
        error = "seven-key revenue unfiltered scans do not provide the exact six-plus-one group layout";
        return false;
    }
    if (!entity.IsValid() || !dimension.IsValid()) {
        error = "seven-key revenue group-source roles are incomplete";
        return false;
    }
    roles.entity_leaf = entity.GetIndex();
    roles.dimension_leaf = dimension.GetIndex();
    roles.entity_group_positions = positions[roles.entity_leaf];
    roles.dimension_group_position = positions[roles.dimension_leaf][0];
    roles.dimension_group =
        roles.group_scan_indices[roles.dimension_group_position];
    for (auto position : roles.entity_group_positions) {
        if (roles.group_types[position].id() == LogicalTypeId::BIGINT) {
            roles.entity_key_group_position = position;
            roles.entity_key = roles.group_scan_indices[position];
            break;
        }
    }
    return true;
}

bool TryParseStageSevenKeyJoin(
    const LogicalComparisonJoin &join,
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles, bool &saw_dimension_entity,
    bool &saw_entity_dated, bool &saw_dated_fact, string &error) {
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 ||
        join.predicate ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.conditions[0].left->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        join.conditions[0].right->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
        error = "seven-key revenue requires three predicate-free INNER equality joins";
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
        !TryResolveStageSevenKeyColumn(left, shape, left_leaf, left_scan,
                                       error) ||
        !TryResolveStageSevenKeyColumn(right, shape, right_leaf,
                                       right_scan, error) ||
        left_leaf == right_leaf) {
        error = "seven-key revenue join keys must be direct columns on distinct scans";
        return false;
    }
    const auto &left_type = NativeScanColumnType(
        *shape.leaves[left_leaf].get, left_scan);
    const auto &right_type = NativeScanColumnType(
        *shape.leaves[right_leaf].get, right_scan);
    if (left_type != right_type ||
        (left_type.id() != LogicalTypeId::INTEGER &&
         left_type.id() != LogicalTypeId::BIGINT)) {
        error = "seven-key revenue join key carriers must match as INTEGER or BIGINT";
        return false;
    }
    auto is_edge = [&](idx_t first, idx_t second, idx_t expected_first,
                       idx_t expected_second) {
        return (first == expected_first && second == expected_second) ||
               (first == expected_second && second == expected_first);
    };
    auto index_for = [&](idx_t wanted_leaf) {
        return left_leaf == wanted_leaf ? left_scan : right_scan;
    };
    if (is_edge(left_leaf, right_leaf, roles.dimension_leaf,
                roles.entity_leaf)) {
        if (left_type.id() != LogicalTypeId::INTEGER) {
            error = "seven-key revenue first join edge requires exact INTEGER keys";
            return false;
        }
        if (saw_dimension_entity) {
            error = "seven-key revenue duplicates its first join edge";
            return false;
        }
        saw_dimension_entity = true;
        roles.dimension_key = index_for(roles.dimension_leaf);
        roles.entity_dimension_key = index_for(roles.entity_leaf);
        return true;
    }
    if (is_edge(left_leaf, right_leaf, roles.entity_leaf,
                roles.dated_leaf)) {
        if (left_type.id() != LogicalTypeId::BIGINT) {
            error = "seven-key revenue second join edge requires exact BIGINT keys";
            return false;
        }
        if (saw_entity_dated) {
            error = "seven-key revenue duplicates its second join edge";
            return false;
        }
        saw_entity_dated = true;
        const auto entity_key = index_for(roles.entity_leaf);
        if (entity_key != roles.entity_key) {
            error = "seven-key revenue entity join key must be its grouped BIGINT key";
            return false;
        }
        roles.dated_entity_key = index_for(roles.dated_leaf);
        return true;
    }
    if (is_edge(left_leaf, right_leaf, roles.dated_leaf,
                roles.fact_leaf)) {
        if (left_type.id() != LogicalTypeId::BIGINT) {
            error = "seven-key revenue third join edge requires exact BIGINT keys";
            return false;
        }
        if (saw_dated_fact) {
            error = "seven-key revenue duplicates its third join edge";
            return false;
        }
        saw_dated_fact = true;
        roles.dated_fact_key = index_for(roles.dated_leaf);
        roles.fact_key = index_for(roles.fact_leaf);
        return true;
    }
    error = "seven-key revenue joins must form the required four-scan chain";
    return false;
}

bool TryParseStageSevenKeyJoinRoles(
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles, string &error) {
    bool saw_dimension_entity = false;
    bool saw_entity_dated = false;
    bool saw_dated_fact = false;
    for (auto *join : shape.joins) {
        if (!TryParseStageSevenKeyJoin(
                *join, shape, roles, saw_dimension_entity,
                saw_entity_dated, saw_dated_fact, error)) {
            return false;
        }
    }
    if (!saw_dimension_entity || !saw_entity_dated ||
        !saw_dated_fact ||
        roles.entity_dimension_key == roles.entity_key ||
        roles.dated_entity_key == roles.dated_fact_key) {
        error = "seven-key revenue join chain is incomplete or reuses a key";
        return false;
    }
    return true;
}

bool TryParseStageSevenKeyAggregate(
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles, string &error) {
    auto &aggregate = *shape.aggregate;
    auto &aggregate_expression = *aggregate.expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
        ExpressionClass::BOUND_AGGREGATE) {
        error = "seven-key revenue aggregate is not bound";
        return false;
    }
    auto &sum = aggregate_expression.Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        !IsExactStageRevenueDecimal(sum.return_type, 38, 4,
                                    PhysicalType::INT128)) {
        error = "seven-key revenue aggregate must be one plain DECIMAL(38,4) SUM";
        return false;
    }
    const auto *sum_input =
        ResolveStageSevenKeyAggregateInput(*sum.children[0], shape, error);
    if (!sum_input || sum_input->GetExpressionClass() !=
                          ExpressionClass::BOUND_FUNCTION) {
        error = "seven-key revenue SUM input must be an exact DECIMAL product";
        return false;
    }
    auto &product = sum_input->Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2 ||
        !IsExactStageRevenueDecimal(product.return_type, 18, 4,
                                    PhysicalType::INT64) ||
        product.children[1]->GetExpressionClass() !=
            ExpressionClass::BOUND_FUNCTION) {
        error = "seven-key revenue SUM input must be DECIMAL(18,4) value times factor";
        return false;
    }
    idx_t price_leaf = 0;
    idx_t price_index = 0;
    if (!TryResolveStageSevenKeyAggregateColumn(
            *product.children[0], shape, price_leaf, price_index, error) ||
        price_leaf != roles.fact_leaf) {
        error = "seven-key revenue value must be a direct filtered-fact column";
        return false;
    }
    auto &subtract = product.children[1]->Cast<BoundFunctionExpression>();
    if (subtract.function.name != "-" || subtract.children.size() != 2 ||
        !IsExactStageRevenueDecimal(subtract.return_type, 16, 2,
                                    PhysicalType::INT64) ||
        subtract.children[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        error = "seven-key revenue factor must be exact DECIMAL(16,2) subtraction";
        return false;
    }
    auto &one = subtract.children[0]->Cast<BoundConstantExpression>().value;
    idx_t discount_leaf = 0;
    idx_t discount_index = 0;
    if (one.IsNull() || one.type().id() != LogicalTypeId::DECIMAL ||
        one.GetValueUnsafe<int64_t>() != 100 ||
        !TryResolveStageSevenKeyAggregateColumn(
            *subtract.children[1], shape, discount_leaf, discount_index,
            error) ||
        discount_leaf != roles.fact_leaf ||
        !IsExactStageRevenueDecimal(
            NativeScanColumnType(*shape.leaves[price_leaf].get,
                                 price_index),
            15, 2, PhysicalType::INT64) ||
        !IsExactStageRevenueDecimal(
            NativeScanColumnType(*shape.leaves[discount_leaf].get,
                                 discount_index),
            15, 2, PhysicalType::INT64) ||
        price_index == discount_index) {
        error = "seven-key revenue inputs must be distinct DECIMAL(15,2) columns and exact 1.00";
        return false;
    }
    roles.fact_price = price_index;
    roles.fact_discount = discount_index;

    auto &top_n = *shape.top_n;
    if (top_n.limit != 20 || top_n.offset != 0 ||
        top_n.orders.size() != 1 ||
        top_n.orders[0].type != OrderType::DESCENDING) {
        error = "seven-key revenue TOP_N must be LIMIT 20 ordered by SUM descending";
        return false;
    }
    idx_t revenue_order_source = 0;
    if (!TryResolveStageAggregateOutput(
            *top_n.orders[0].expression, *shape.ordered_source,
            aggregate, revenue_order_source, error) ||
        revenue_order_source != 7) {
        error = "seven-key revenue TOP_N must order by its sole aggregate";
        return false;
    }
    roles.revenue_nulls_first =
        top_n.orders[0].null_order == OrderByNullType::NULLS_FIRST;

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
    if (sorted_sources != vector<idx_t>({0, 1, 2, 3, 4, 5, 6, 7}) ||
        roles.public_output_types.size() != 8) {
        error = "seven-key revenue public projection must be an exact eight-column permutation";
        return false;
    }
    for (idx_t output = 0; output < 8; ++output) {
        const auto source = roles.public_output_sources[output];
        const auto expected = source < 7
                                  ? roles.group_types[source]
                                  : LogicalType::DECIMAL(38, 4);
        if (roles.public_output_types[output] != expected) {
            error = "seven-key revenue public output type differs from its source";
            return false;
        }
    }
    return true;
}

void BuildStageSevenKeyDateRuntime(
    const StageSevenKeyRevenueTopNRoles &roles,
    NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = SEVEN_DATED_EVALUATE;
    runtime.expression_input_slots = {SEVEN_DATED_DATE};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.date_lower.days);
    AddStageExpressionOp(instructions,
                         TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.date_upper.days);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(runtime, SEVEN_DATED_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    runtime.intersect_selection = true;
    runtime.predicate_slot = SEVEN_DATED_PREDICATE;
}

void BuildStageSevenKeyFactRuntime(
    const StageSevenKeyRevenueTopNRoles &roles,
    NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = SEVEN_FACT_EVALUATE;
    runtime.string_bools.push_back(MakeStageStringBool(
        SEVEN_FACT_FLAG, SEVEN_FACT_FLAG_MATCH,
        TQEX_STRING_PREDICATE_EQ, roles.flag_literal));
    runtime.expression_input_slots = {SEVEN_FACT_PRICE,
                                      SEVEN_FACT_DISCOUNT};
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
    AddStageExpressionOutput(runtime, SEVEN_FACT_VALUE, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    runtime.intersect_selection = true;
    runtime.predicate_slot = SEVEN_FACT_FLAG_MATCH;
}

NativeStageSlotType StageSevenKeySlotType(const LogicalType &type,
                                          bool nullable) {
    if (type.id() == LogicalTypeId::BIGINT) {
        return NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                   NativeStagePhysicalType::INT64,
                                   nullable);
    }
    if (type.id() == LogicalTypeId::VARCHAR) {
        return NativeStageSlotType(NativeStageLogicalType::VARCHAR,
                                   NativeStagePhysicalType::STRING,
                                   nullable);
    }
    return NativeStageSlotType(NativeStageLogicalType::DECIMAL,
                               NativeStagePhysicalType::INT64, nullable,
                               15, 2);
}

unique_ptr<NativePlan> BuildStageSevenKeyRevenuePlan(
    const StageSevenKeyRevenueTopNShape &shape,
    const StageSevenKeyRevenueTopNRoles &roles, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;
    plan->stage_requires_batch_bool_selection = true;

    NativeStageEvaluateRuntimeSpec dated_evaluate;
    BuildStageSevenKeyDateRuntime(roles, dated_evaluate);
    NativeStageEvaluateRuntimeSpec fact_evaluate;
    BuildStageSevenKeyFactRuntime(roles, fact_evaluate);

    vector<NativeTypedSlot> slots;
    auto add = [&](NativeSlotId id, NativeStageLogicalType logical,
                   NativeStagePhysicalType physical, bool nullable,
                   uint8_t width = 0, uint8_t scale = 0) {
        slots.emplace_back(
            id, NativeStageSlotType(logical, physical, nullable, width,
                                    scale));
    };
    add(SEVEN_DIMENSION_KEY, NativeStageLogicalType::INTEGER,
        NativeStagePhysicalType::INT32, true);
    add(SEVEN_DIMENSION_GROUP, NativeStageLogicalType::VARCHAR,
        NativeStagePhysicalType::STRING, true);
    add(SEVEN_DATED_ENTITY_KEY, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, true);
    add(SEVEN_DATED_FACT_KEY, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, true);
    add(SEVEN_DATED_DATE, NativeStageLogicalType::DATE,
        NativeStagePhysicalType::INT32, true);
    add(SEVEN_DATED_PREDICATE, NativeStageLogicalType::BOOLEAN,
        NativeStagePhysicalType::BOOL, true);
    add(SEVEN_ENTITY_DIMENSION_KEY, NativeStageLogicalType::INTEGER,
        NativeStagePhysicalType::INT32, true);
    for (idx_t index = 0; index < 6; ++index) {
        slots.emplace_back(
            SEVEN_ENTITY_GROUP_0 + NumericCast<NativeSlotId>(index),
            StageSevenKeySlotType(
                roles.group_types[roles.entity_group_positions[index]],
                true));
        slots.emplace_back(
            SEVEN_DIMENSION_JOIN_GROUP_0 +
                NumericCast<NativeSlotId>(index),
            StageSevenKeySlotType(
                roles.group_types[roles.entity_group_positions[index]],
                true));
    }
    add(SEVEN_DIMENSION_JOIN_LABEL, NativeStageLogicalType::VARCHAR,
        NativeStagePhysicalType::STRING, true);
    for (idx_t index = 0; index < 7; ++index) {
        slots.emplace_back(
            SEVEN_DATED_JOIN_GROUP_0 + NumericCast<NativeSlotId>(index),
            StageSevenKeySlotType(roles.group_types[index], true));
    }
    add(SEVEN_DATED_JOIN_FACT_KEY, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, true);
    add(SEVEN_FACT_KEY, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, true);
    add(SEVEN_FACT_PRICE, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT64, true, 15, 2);
    add(SEVEN_FACT_DISCOUNT, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT64, true, 15, 2);
    add(SEVEN_FACT_FLAG, NativeStageLogicalType::VARCHAR,
        NativeStagePhysicalType::STRING, true);
    add(SEVEN_FACT_FLAG_MATCH, NativeStageLogicalType::BOOLEAN,
        NativeStagePhysicalType::BOOL, true);
    add(SEVEN_FACT_VALUE, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT64, true, 18, 4);
    add(SEVEN_FINAL_VALUE, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT64, true, 18, 4);
    for (idx_t index = 0; index < 7; ++index) {
        slots.emplace_back(
            SEVEN_FINAL_GROUP_0 + NumericCast<NativeSlotId>(index),
            StageSevenKeySlotType(roles.group_types[index], true));
    }
    add(SEVEN_GROUP_ID, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, false);
    add(SEVEN_REVENUE_SUM, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT128_RESULT, true, 38, 4);
    add(SEVEN_SELECTED_GROUP_ID, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, false);
    const vector<NativeSlotId> public_slots {
        SEVEN_PUBLIC_0, SEVEN_PUBLIC_1, SEVEN_PUBLIC_2, SEVEN_PUBLIC_3,
        SEVEN_PUBLIC_4, SEVEN_PUBLIC_5, SEVEN_PUBLIC_6, SEVEN_PUBLIC_7};
    for (idx_t output = 0; output < 8; ++output) {
        const auto source = roles.public_output_sources[output];
        if (source < 7) {
            slots.emplace_back(public_slots[output],
                               StageSevenKeySlotType(
                                   roles.group_types[source], true));
        } else {
            add(public_slots[output], NativeStageLogicalType::DECIMAL,
                NativeStagePhysicalType::INT128_RESULT, true, 38, 4);
        }
    }

    const vector<NativeSlotId> dimension_scan_slots {
        SEVEN_DIMENSION_KEY, SEVEN_DIMENSION_GROUP};
    const vector<NativeSlotId> dated_scan_slots {
        SEVEN_DATED_ENTITY_KEY, SEVEN_DATED_FACT_KEY, SEVEN_DATED_DATE};
    vector<NativeSlotId> entity_scan_slots {SEVEN_ENTITY_DIMENSION_KEY};
    for (idx_t index = 0; index < 6; ++index) {
        entity_scan_slots.push_back(
            SEVEN_ENTITY_GROUP_0 + NumericCast<NativeSlotId>(index));
    }
    vector<NativeSlotId> dimension_join_outputs;
    for (idx_t index = 0; index < 6; ++index) {
        dimension_join_outputs.push_back(
            SEVEN_DIMENSION_JOIN_GROUP_0 +
            NumericCast<NativeSlotId>(index));
    }
    dimension_join_outputs.push_back(SEVEN_DIMENSION_JOIN_LABEL);
    vector<NativeSlotId> dimension_join_groups(7);
    idx_t entity_ordinal = 0;
    for (idx_t group = 0; group < 7; ++group) {
        if (group == roles.dimension_group_position) {
            dimension_join_groups[group] = SEVEN_DIMENSION_JOIN_LABEL;
        } else {
            dimension_join_groups[group] =
                SEVEN_DIMENSION_JOIN_GROUP_0 +
                NumericCast<NativeSlotId>(entity_ordinal++);
        }
    }
    vector<NativeSlotId> dated_join_groups;
    vector<NativeSlotId> dated_join_outputs;
    for (idx_t index = 0; index < 7; ++index) {
        const auto slot =
            SEVEN_DATED_JOIN_GROUP_0 + NumericCast<NativeSlotId>(index);
        dated_join_groups.push_back(slot);
        dated_join_outputs.push_back(slot);
    }
    dated_join_outputs.push_back(SEVEN_DATED_JOIN_FACT_KEY);
    const vector<NativeSlotId> fact_scan_slots {
        SEVEN_FACT_KEY, SEVEN_FACT_PRICE, SEVEN_FACT_DISCOUNT,
        SEVEN_FACT_FLAG};
    vector<NativeSlotId> final_group_slots;
    vector<NativeSlotId> final_outputs {SEVEN_FINAL_VALUE};
    for (idx_t index = 0; index < 7; ++index) {
        const auto slot =
            SEVEN_FINAL_GROUP_0 + NumericCast<NativeSlotId>(index);
        final_group_slots.push_back(slot);
        final_outputs.push_back(slot);
    }

    vector<NativeScanStageSpec> scan_specs;
    scan_specs.emplace_back(0, dimension_scan_slots,
                            262144ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(1, dated_scan_slots, 262144ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(2, entity_scan_slots, 262144ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(3, fact_scan_slots, 262144ULL,
                            64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluate_specs;
    evaluate_specs.emplace_back(
        dated_evaluate.expression_input_slots,
        vector<NativeSlotId> {SEVEN_DATED_PREDICATE},
        SEVEN_DATED_PREDICATE, true,
        NumericCast<uint32_t>(
            dated_evaluate.expression_instructions.size()));
    const auto fact_evaluate_spec =
        NumericCast<uint32_t>(evaluate_specs.size());
    evaluate_specs.emplace_back(
        fact_scan_slots,
        vector<NativeSlotId> {SEVEN_FACT_FLAG_MATCH, SEVEN_FACT_VALUE},
        SEVEN_FACT_FLAG_MATCH, true,
        NumericCast<uint32_t>(
            fact_evaluate.string_bools.size() +
            fact_evaluate.expression_instructions.size()));
    vector<NativeHashBuildStageSpec> build_specs;
    build_specs.emplace_back(
        SEVEN_DIMENSION_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {SEVEN_DIMENSION_KEY},
        vector<NativeSlotId> {SEVEN_DIMENSION_GROUP}, 1024,
        10ULL * 1024ULL * 1024ULL);
    build_specs.emplace_back(
        SEVEN_DATED_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {SEVEN_DATED_ENTITY_KEY},
        vector<NativeSlotId> {SEVEN_DATED_FACT_KEY}, 1048576,
        10ULL * 1024ULL * 1024ULL);
    build_specs.emplace_back(
        SEVEN_ENRICHED_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {SEVEN_DATED_JOIN_FACT_KEY},
        dated_join_groups, 1048576, 10ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probe_specs;
    vector<NativeSlotId> entity_payload(entity_scan_slots.begin() + 1,
                                        entity_scan_slots.end());
    probe_specs.emplace_back(
        SEVEN_DIMENSION_JOIN_STATE,
        vector<NativeSlotId> {SEVEN_ENTITY_DIMENSION_KEY},
        entity_payload,
        vector<NativeSlotId> {SEVEN_DIMENSION_GROUP},
        dimension_join_outputs);
    probe_specs.emplace_back(
        SEVEN_DATED_JOIN_STATE,
        vector<NativeSlotId> {
            dimension_join_groups[roles.entity_key_group_position]},
        dimension_join_groups,
        vector<NativeSlotId> {SEVEN_DATED_FACT_KEY},
        dated_join_outputs);
    probe_specs.emplace_back(
        SEVEN_ENRICHED_JOIN_STATE,
        vector<NativeSlotId> {SEVEN_FACT_KEY},
        vector<NativeSlotId> {SEVEN_FACT_VALUE}, dated_join_groups,
        final_outputs);
    vector<NativeGroupEncodeStageSpec> group_specs;
    group_specs.emplace_back(SEVEN_GROUP_STATE, final_group_slots,
                             SEVEN_GROUP_ID, 1024ULL * 1024ULL);
    vector<NativeGroupUpdateStageSpec> update_specs;
    update_specs.emplace_back(
        SEVEN_AGGREGATE_STATE, SEVEN_GROUP_STATE, SEVEN_GROUP_ID,
        vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::SUM, SEVEN_FINAL_VALUE,
            SEVEN_REVENUE_SUM)});
    vector<NativeFinalOrderStageSpec> order_specs;
    order_specs.emplace_back(
        vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            SEVEN_REVENUE_SUM, true, roles.revenue_nulls_first)},
        SEVEN_SELECTED_GROUP_ID, 20, 0, true);
    vector<NativeSlotId> final_inputs;
    for (auto source : roles.public_output_sources) {
        final_inputs.push_back(source < 7
                                   ? final_group_slots[source]
                                   : SEVEN_REVENUE_SUM);
    }
    vector<NativeFinalProjectStageSpec> project_specs;
    project_specs.emplace_back(SEVEN_SELECTED_GROUP_ID, final_inputs,
                               public_slots);

    vector<NativeStageNode> nodes;
    nodes.emplace_back(SEVEN_DIMENSION_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, dimension_scan_slots, 0);
    nodes.emplace_back(
        SEVEN_DIMENSION_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {SEVEN_DIMENSION_SCAN},
        vector<NativeStateId> {}, dimension_scan_slots,
        vector<NativeSlotId> {}, 0);
    nodes.emplace_back(SEVEN_DATED_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, dated_scan_slots, 1);
    nodes.emplace_back(
        SEVEN_DATED_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {SEVEN_DATED_SCAN},
        vector<NativeStateId> {},
        dated_evaluate.expression_input_slots,
        vector<NativeSlotId> {SEVEN_DATED_PREDICATE}, 0);
    nodes.emplace_back(
        SEVEN_DATED_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {SEVEN_DATED_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {SEVEN_DATED_ENTITY_KEY,
                              SEVEN_DATED_FACT_KEY},
        vector<NativeSlotId> {}, 1);
    nodes.emplace_back(SEVEN_ENTITY_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, entity_scan_slots, 2);
    nodes.emplace_back(
        SEVEN_DIMENSION_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {SEVEN_ENTITY_SCAN},
        vector<NativeStateId> {SEVEN_DIMENSION_JOIN_STATE},
        entity_scan_slots, dimension_join_outputs, 0);
    nodes.emplace_back(
        SEVEN_DATED_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {SEVEN_DIMENSION_HASH_PROBE},
        vector<NativeStateId> {SEVEN_DATED_JOIN_STATE},
        dimension_join_outputs, dated_join_outputs, 1);
    nodes.emplace_back(
        SEVEN_ENRICHED_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {SEVEN_DATED_HASH_PROBE},
        vector<NativeStateId> {}, dated_join_outputs,
        vector<NativeSlotId> {}, 2);
    nodes.emplace_back(SEVEN_FACT_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, fact_scan_slots, 3);
    nodes.emplace_back(
        SEVEN_FACT_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {SEVEN_FACT_SCAN},
        vector<NativeStateId> {}, fact_scan_slots,
        vector<NativeSlotId> {SEVEN_FACT_FLAG_MATCH, SEVEN_FACT_VALUE},
        fact_evaluate_spec);
    nodes.emplace_back(
        SEVEN_FACT_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {SEVEN_FACT_EVALUATE},
        vector<NativeStateId> {SEVEN_ENRICHED_JOIN_STATE},
        vector<NativeSlotId> {SEVEN_FACT_KEY, SEVEN_FACT_VALUE},
        final_outputs, 2);
    nodes.emplace_back(
        SEVEN_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {SEVEN_FACT_HASH_PROBE},
        vector<NativeStateId> {}, final_group_slots,
        vector<NativeSlotId> {SEVEN_GROUP_ID}, 0);
    nodes.emplace_back(
        SEVEN_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {SEVEN_GROUP_ENCODE},
        vector<NativeStateId> {SEVEN_GROUP_STATE},
        vector<NativeSlotId> {SEVEN_GROUP_ID, SEVEN_FINAL_VALUE},
        vector<NativeSlotId> {SEVEN_REVENUE_SUM}, 0);
    nodes.emplace_back(
        SEVEN_FINAL_ORDER, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {SEVEN_GROUP_UPDATE},
        vector<NativeStateId> {SEVEN_GROUP_STATE,
                               SEVEN_AGGREGATE_STATE},
        vector<NativeSlotId> {SEVEN_REVENUE_SUM},
        vector<NativeSlotId> {SEVEN_SELECTED_GROUP_ID}, 0);
    vector<NativeSlotId> project_inputs {SEVEN_SELECTED_GROUP_ID};
    project_inputs.insert(project_inputs.end(), final_inputs.begin(),
                          final_inputs.end());
    nodes.emplace_back(
        SEVEN_FINAL_PROJECT, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {SEVEN_FINAL_ORDER},
        vector<NativeStateId> {}, project_inputs, public_slots, 0);

    NativeStageGraphBudget budget(
        16, 53, 5, 262144ULL,
        64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 1024ULL * 1024ULL, 20,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scan_specs),
        std::move(evaluate_specs), std::move(build_specs),
        std::move(probe_specs), std::move(group_specs),
        std::move(update_specs), std::move(order_specs),
        std::move(project_specs), SEVEN_FINAL_PROJECT,
        std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "seven-key revenue stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " + std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec dimension_runtime;
    dimension_runtime.stage_id = SEVEN_DIMENSION_SCAN;
    dimension_runtime.scan = CopyStageGroupedScan(
        *shape.leaves[roles.dimension_leaf].get);
    dimension_runtime.output_slots = dimension_scan_slots;
    dimension_runtime.output_sources = {roles.dimension_key,
                                        roles.dimension_group};
    plan->stage_scan_runtime_specs.push_back(
        std::move(dimension_runtime));
    NativeStageScanRuntimeSpec dated_runtime;
    dated_runtime.stage_id = SEVEN_DATED_SCAN;
    dated_runtime.scan =
        CopyStageGroupedScan(*shape.leaves[roles.dated_leaf].get);
    dated_runtime.output_slots = dated_scan_slots;
    dated_runtime.output_sources = {roles.dated_entity_key,
                                    roles.dated_fact_key,
                                    roles.dated_date};
    plan->stage_scan_runtime_specs.push_back(std::move(dated_runtime));
    NativeStageScanRuntimeSpec entity_runtime;
    entity_runtime.stage_id = SEVEN_ENTITY_SCAN;
    entity_runtime.scan =
        CopyStageGroupedScan(*shape.leaves[roles.entity_leaf].get);
    entity_runtime.output_slots = entity_scan_slots;
    entity_runtime.output_sources.push_back(roles.entity_dimension_key);
    for (auto position : roles.entity_group_positions) {
        entity_runtime.output_sources.push_back(
            roles.group_scan_indices[position]);
    }
    plan->stage_scan_runtime_specs.push_back(std::move(entity_runtime));
    NativeStageScanRuntimeSpec fact_runtime;
    fact_runtime.stage_id = SEVEN_FACT_SCAN;
    fact_runtime.scan =
        CopyStageGroupedScan(*shape.leaves[roles.fact_leaf].get);
    fact_runtime.output_slots = fact_scan_slots;
    fact_runtime.output_sources = {roles.fact_key, roles.fact_price,
                                   roles.fact_discount, roles.fact_flag};
    plan->stage_scan_runtime_specs.push_back(std::move(fact_runtime));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(dated_evaluate));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(fact_evaluate));
    plan->stage_graph = std::move(graph);
    return plan;
}

bool IsStageSevenKeyRevenueCandidate(const LogicalOperator &root) {
    StageSevenKeyRevenueTopNShape shape;
    string error;
    return TryParseStageSevenKeyRevenueShape(root, shape, error);
}

NativePlanCandidate LowerStageSevenKeyRevenueTopN(
    const LogicalOperator &root) {
    StageSevenKeyRevenueTopNShape shape;
    string error;
    if (!TryParseStageSevenKeyRevenueShape(root, shape, error)) {
        return UnsupportedExpression(root, error,
                                     "TOP_N/PROJECTION/AGGREGATE/JOIN");
    }
    StageSevenKeyRevenueTopNRoles roles;
    vector<StageSevenKeyLeafFilters> filters;
    if (!TryParseStageSevenKeyScanRoles(shape, roles, filters, error) ||
        !TryParseStageSevenKeyGroups(shape, roles, error) ||
        !TryParseStageSevenKeyJoinRoles(shape, roles, error) ||
        !TryParseStageSevenKeyAggregate(shape, roles, error)) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    auto plan = BuildStageSevenKeyRevenuePlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless three-join seven-key revenue TOP_N lowered to a validated native stage graph",
        "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    return result;
}

struct StageMultiJoinColumn {
    StageMultiJoinColumn() = default;
    StageMultiJoinColumn(idx_t leaf_index_p, idx_t scan_index_p)
        : leaf_index(leaf_index_p), scan_index(scan_index_p) {
    }

    idx_t leaf_index = 0;
    idx_t scan_index = 0;
};

bool operator==(const StageMultiJoinColumn &left,
                const StageMultiJoinColumn &right) {
    return left.leaf_index == right.leaf_index &&
           left.scan_index == right.scan_index;
}

bool StageMultiJoinContains(const vector<StageMultiJoinColumn> &columns,
                            const StageMultiJoinColumn &column) {
    return std::find(columns.begin(), columns.end(), column) !=
           columns.end();
}

void StageMultiJoinAddUnique(vector<StageMultiJoinColumn> &columns,
                             const StageMultiJoinColumn &column) {
    if (!StageMultiJoinContains(columns, column)) {
        columns.push_back(column);
    }
}

struct StageMultiJoinRevenueShape {
    struct Leaf {
        const LogicalOperator *source = nullptr;
        const LogicalGet *get = nullptr;
    };
    struct Node {
        bool leaf = false;
        idx_t leaf_index = 0;
        const LogicalComparisonJoin *join = nullptr;
        unique_ptr<Node> left;
        unique_ptr<Node> right;
        vector<idx_t> leaf_indices;
        vector<std::pair<StageMultiJoinColumn, StageMultiJoinColumn>>
            conditions;
    };

    const LogicalProjection *outer_projection = nullptr;
    const LogicalOrder *order = nullptr;
    vector<const LogicalProjection *> post_aggregate_projections;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    vector<const LogicalFilter *> post_join_filters;
    const LogicalOperator *join_source = nullptr;
    vector<Leaf> leaves;
    unique_ptr<Node> root;
};

struct StageMultiJoinLeafFilter {
    vector<NativeFilterClauseSpec> filter_clauses;
    vector<idx_t> filter_scan_indices;
    vector<int32_t> filter_scalar_types;
    int32_t filter_root_index = -1;
    vector<NativeStringFilterSpec> string_filters;
};

struct StageMultiJoinRevenueRoles {
    struct ResidualStringPredicate {
        StageMultiJoinColumn column;
        string literal;
    };

    vector<StageMultiJoinColumn> groups;
    vector<bool> group_extract_year;
    vector<LogicalType> group_types;
    vector<ResidualStringPredicate> residual_string_predicates;
    // Non-negative values reference residual_string_predicates; -1 is AND
    // and -2 is OR. The stream is postfix and therefore shape-preserving.
    vector<int32_t> residual_boolean_postfix;
    StageMultiJoinColumn price;
    StageMultiJoinColumn discount;
    StageMultiJoinColumn supply_cost;
    StageMultiJoinColumn quantity;
    bool profit_expression = false;
    StageMultiJoinColumn case_string_column;
    string case_string_literal;
    bool ratio_expression = false;
    idx_t ratio_public_output_index = 0;
    vector<StageMultiJoinLeafFilter> leaf_filters;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    vector<idx_t> order_sources;
    vector<bool> order_descending;
    vector<bool> order_nulls_first;
    bool revenue_nulls_first = false;
    // Exact fixed-point product SUM used by scalar-HAVING plans. Unlike the
    // revenue expression this multiplies the two raw carriers without the
    // percentage subtraction. The product is intentionally kept in an INT64
    // morsel slot; both grouped and global SUM states widen it to INT128.
    bool direct_product_expression = false;
    uint8_t direct_product_width = 18;
    uint8_t direct_product_scale = 0;
    bool dynamic_sum_having = false;
    uint64_t having_numerator = 0;
    uint64_t having_denominator = 1;
};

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

struct StageMultiJoinSlotBinding {
    StageMultiJoinSlotBinding() = default;
    StageMultiJoinSlotBinding(StageMultiJoinColumn column_p,
                              NativeSlotId slot_p)
        : column(std::move(column_p)), slot(slot_p) {
    }

    StageMultiJoinColumn column;
    NativeSlotId slot = NATIVE_STAGE_INVALID_ID;
};

struct StageMultiJoinPipeline {
    NativeStageId node = NATIVE_STAGE_INVALID_ID;
    vector<StageMultiJoinSlotBinding> bindings;
};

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
                256ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL);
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
            build_payload, 1024, 10ULL * 1024ULL * 1024ULL);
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
        64, 256, 32, 256ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        10ULL * (1024ULL * 1024ULL),
        roles.dynamic_sum_having ? 10ULL * 1024ULL * 1024ULL : 2048,
        2048,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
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
    if (StageMultiNodeContainsLeaf(*node->right,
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
                        lookup_group_id_slot, 10000000);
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
                            10ULL * 1024ULL * 1024ULL);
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
                        final_group_id_slot, 10000000);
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
        64, 256, 32, 256ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 10000000, 2048,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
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
    bool count_order_nulls_first = false;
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
            roles.count_order_nulls_first =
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
        10ULL * 1024ULL * 1024ULL);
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
                                    roles.count_order_nulls_first),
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
        11, 15, 5, 2ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL, 10ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 2048,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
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

struct GroupedFullOrderScanShape {
    const LogicalOrder *order = nullptr;
    const LogicalProjection *outer_projection = nullptr;
    const LogicalProjection *output_projection = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalProjection *input_projection = nullptr;
    const LogicalFilter *residual_filter = nullptr;
    const LogicalGet *get = nullptr;
    vector<idx_t> output_sources;
};

bool IsGroupedFullOrderCandidate(const LogicalOperator &root) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return false;
        }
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
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        return false;
    }
    auto &aggregate = current->Cast<LogicalAggregate>();
    return aggregate.groups.size() > 1;
}

bool TryParseGroupedFullOrderScanShape(const LogicalOperator &root,
                                       GroupedFullOrderScanShape &shape,
                                       string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native full ordered grouped outer projection must be unary";
            return false;
        }
        auto &outer_projection = current->Cast<LogicalProjection>();
        shape.outer_projection = &outer_projection;
        if (!TryMapGroupedProjectionPermutation(
                outer_projection, *current->children[0],
                shape.output_sources, error)) {
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        error = "native full ordered grouped scan requires a unary ORDER BY root";
        return false;
    }
    auto &order = current->Cast<LogicalOrder>();
    if (order.orders.empty() || order.orders.size() > 8) {
        error = "native full ordered grouped scan requires one to eight ORDER BY keys";
        return false;
    }
    shape.order = &order;

    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native full ordered grouped output projection must be unary";
            return false;
        }
        auto &projection = current->Cast<LogicalProjection>();
        if (!shape.output_projection) {
            shape.output_projection = &projection;
        }
        vector<idx_t> next_sources;
        if (!TryMapGroupedProjectionPermutation(
                projection, *current->children[0], next_sources, error)) {
            return false;
        }
        if (shape.output_sources.empty()) {
            shape.output_sources = std::move(next_sources);
        } else {
            vector<idx_t> composed;
            composed.reserve(shape.output_sources.size());
            for (auto source : shape.output_sources) {
                if (source >= next_sources.size()) {
                    error = "native full ordered grouped projection composition is out of range";
                    return false;
                }
                composed.push_back(next_sources[source]);
            }
            shape.output_sources = std::move(composed);
        }
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "native full ordered grouped scan requires a grouped aggregate child";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    if (shape.aggregate->groups.size() < 2 ||
        shape.aggregate->groups.size() > 8 ||
        shape.aggregate->expressions.empty()) {
        error = "native full ordered grouped scan requires two to eight keys and at least one aggregate";
        return false;
    }
    if (!TryValidateCanonicalGroupingSet(*shape.aggregate, error)) {
        return false;
    }
    const auto grouped_arity = shape.aggregate->groups.size() +
                               shape.aggregate->expressions.size();
    if (shape.output_sources.empty()) {
        shape.output_sources.reserve(grouped_arity);
        for (idx_t source = 0; source < grouped_arity; ++source) {
            shape.output_sources.push_back(source);
        }
    } else if (shape.output_sources.size() != grouped_arity) {
        error = "native full ordered grouped output arity differs from the aggregate";
        return false;
    }

    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native full ordered grouped input projection must be unary";
            return false;
        }
        if (!shape.input_projection) {
            shape.input_projection = &current->Cast<LogicalProjection>();
        }
        current = current->children[0].get();
    }
    if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1 ||
            current->children[0]->type !=
                LogicalOperatorType::LOGICAL_GET) {
            error = "native full ordered grouped residual filter must be unary over a base scan";
            return false;
        }
        shape.residual_filter = &current->Cast<LogicalFilter>();
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_GET) {
        error = "native full ordered grouped scan requires a base-table scan";
        return false;
    }
    shape.get = &current->Cast<LogicalGet>();
    return true;
}

NativePlanCandidate LowerGroupedFullOrderScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    GroupedFullOrderScanShape shape;
    string error;
    if (!TryParseGroupedFullOrderScanShape(root, shape, error)) {
        return Unsupported(root, error);
    }
    auto &order = *shape.order;
    auto &aggregate_op = *shape.aggregate;
    auto &get = *shape.get;
    if (get.function.name != "seq_scan" || !get.function.function ||
        !get.bind_data || get.dynamic_filters ||
        get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        return Unsupported(
            get,
            "native full ordered grouped scan requires a base-table sequential scan without sampling");
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::GROUPED_AGGREGATE_SCAN;
    native_plan->runtime_input_count = NativeScanColumnCount(get);

    native_plan->grouped_keys.reserve(aggregate_op.groups.size());
    for (idx_t group_index = 0; group_index < aggregate_op.groups.size();
         ++group_index) {
        const auto *group_expression = StripInternalGroupedKeyWrappers(
            aggregate_op.groups[group_index].get());
        if (!group_expression ||
            group_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped key must be a direct column reference",
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        auto &reference =
            group_expression->Cast<BoundColumnRefExpression>();
        idx_t scan_index = 0;
        if (!TryResolveGroupedScanBinding(
                *aggregate_op.children[0], reference, get, scan_index,
                error)) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped key is outside the scan: " + error,
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        NativeGroupedKeySpec key;
        key.runtime_source_index = scan_index;
        key.logical_type = NativeScanColumnType(get, scan_index);
        if (!TryMapEncodedGroupKeyScalarType(key.logical_type,
                                             key.encoder_scalar_type)) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped key type is not implemented: " +
                    key.logical_type.ToString(),
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        native_plan->grouped_keys.push_back(std::move(key));
    }
    const auto key_count = native_plan->grouped_keys.size();
    native_plan->grouped_group_key_input_index =
        native_plan->grouped_keys[0].runtime_source_index;
    native_plan->grouped_group_key_type =
        native_plan->grouped_keys[0].logical_type;
    native_plan->grouped_group_key_scalar_type =
        TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    native_plan->grouped_group_key_encoder_scalar_type =
        native_plan->grouped_keys[0].encoder_scalar_type;

    const auto order_table_index = shape.output_projection
                                       ? shape.output_projection->table_index
                                       : aggregate_op.aggregate_index;
    for (idx_t order_index = 0; order_index < order.orders.size();
         ++order_index) {
        const auto &order_spec = order.orders[order_index];
        if (order_spec.type != OrderType::ASCENDING &&
            order_spec.type != OrderType::DESCENDING) {
            return UnsupportedExpression(
                order,
                "native full ordered grouped ordering must be directional",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        const auto *order_expression = StripInternalGroupedKeyWrappers(
            order_spec.expression.get());
        if (!order_expression ||
            order_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(
                order,
                "native full ordered grouped ordering must reference an output column",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        auto &reference =
            order_expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 ||
            reference.binding.table_index != order_table_index ||
            reference.binding.column_index >= shape.output_sources.size()) {
            return UnsupportedExpression(
                order,
                "native full ordered grouped ordering is outside the output projection",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        const auto source =
            shape.output_sources[reference.binding.column_index];
        if (source >= key_count) {
            return UnsupportedExpression(
                order,
                "native full ordered grouped ordering currently supports group-key components only",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        native_plan->grouped_order_sources.push_back(source);
        native_plan->grouped_order_descending.push_back(
            order_spec.type == OrderType::DESCENDING ? 1 : 0);
        native_plan->grouped_order_nulls_first.push_back(
            order_spec.null_order == OrderByNullType::NULLS_FIRST ? 1 : 0);
    }

    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() ||
            scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            return UnsupportedExpression(
                get,
                "native full ordered grouped filter column cannot be mapped to the scan",
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
        }
        string filter_error;
        const auto &column_type =
            NativeScanColumnType(get, scan_index.GetIndex());
        if (column_type.id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second,
                                          scan_index.GetIndex(),
                                          *native_plan, filter_error)) {
                return UnsupportedExpression(
                    get, filter_error,
                    "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/string_filter");
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(), column_type,
            *native_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            return UnsupportedExpression(
                get, filter_error,
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (!ConjoinNativeFilterRoot(*native_plan, next, filter_root,
                                     filter_error)) {
            return UnsupportedExpression(
                get, filter_error,
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
        }
    }
    if (shape.residual_filter) {
        for (idx_t expression_index = 0;
             expression_index < shape.residual_filter->expressions.size();
             ++expression_index) {
            string filter_error;
            const auto next = AppendNativeResidualFilter(
                *shape.residual_filter->expressions[expression_index], get,
                *native_plan, filter_error);
            if (next == NATIVE_FILTER_ERROR ||
                !ConjoinNativeFilterRoot(*native_plan, next, filter_root,
                                         filter_error)) {
                return UnsupportedExpression(
                    *shape.residual_filter, filter_error,
                    "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/FILTER/expression[" +
                        std::to_string(expression_index) + "]");
            }
        }
    }
    native_plan->filter_root_index = filter_root;

    native_plan->grouped_aggregates.reserve(aggregate_op.expressions.size());
    for (idx_t aggregate_index = 0;
         aggregate_index < aggregate_op.expressions.size();
         ++aggregate_index) {
        auto &expression = *aggregate_op.expressions[aggregate_index];
        if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped aggregate is not bound",
                "AGGREGATE/expression[" +
                    std::to_string(aggregate_index) + "]");
        }
        NativeGroupedAggregateSpec grouped_spec;
        if (!TryLowerGroupedAggregateSpec(
                expression.Cast<BoundAggregateExpression>(), get,
                *aggregate_op.children[0], *native_plan, grouped_spec,
                error)) {
            return UnsupportedExpression(
                aggregate_op, error,
                "AGGREGATE/expression[" +
                    std::to_string(aggregate_index) + "]");
        }
        if (grouped_spec.string_min) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped output does not support VARCHAR aggregates",
                "AGGREGATE/expression[" +
                    std::to_string(aggregate_index) + "]");
        }
        native_plan->grouped_numeric_aggregate_output_indices.push_back(
            aggregate_index);
        native_plan->grouped_aggregates.push_back(
            std::move(grouped_spec));
    }

    native_plan->types.clear();
    native_plan->types.reserve(shape.output_sources.size());
    for (idx_t output_index = 0;
         output_index < shape.output_sources.size();
         ++output_index) {
        const auto source = shape.output_sources[output_index];
        LogicalType source_type;
        if (source < key_count) {
            source_type = native_plan->grouped_keys[source].logical_type;
        } else {
            const auto aggregate_index = source - key_count;
            if (aggregate_index >= native_plan->grouped_aggregates.size()) {
                return UnsupportedExpression(
                    root,
                    "native full ordered grouped output source is out of range");
            }
            source_type =
                native_plan->grouped_aggregates[aggregate_index].result_type;
        }
        native_plan->types.push_back(std::move(source_type));
    }

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    native_plan->scan = std::move(scan);
    native_plan->grouped_output_sources = shape.output_sources;
    native_plan->grouped_group_count =
        NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS;
    native_plan->grouped_limit = -1;
    native_plan->grouped_offset = 0;
    native_plan->grouped_ordered_full = true;
    native_plan->requires_group_key_encoding = true;
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete full ordered grouped scan lowered for native ATen execution",
        shape.input_projection
            ? "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET"
            : "ORDER_BY/PROJECTION/AGGREGATE/GET");
    return result;
}

NativePlanCandidate LowerGroupedAggregateScan(const LogicalOperator &root) {
    if (root.type == LogicalOperatorType::LOGICAL_TOP_N) {
        return LowerGroupedTopNScan(root);
    }
    if (IsStageMultiJoinRevenueCandidate(root)) {
        return LowerStageMultiJoinRevenue(root);
    }
    if (IsStageNestedCountLeftCandidate(root)) {
        return LowerStageNestedCountLeftScan(root);
    }
    if (IsStageCorrelatedSemiCandidate(root)) {
        return LowerStageCorrelatedSemiScan(root);
    }
    if (IsStageGroupedJoinCandidate(root)) {
        return LowerStageGroupedJoinScan(root);
    }
    if (IsGroupedFullOrderCandidate(root)) {
        return LowerGroupedFullOrderScan(root);
    }
    NativePlanCandidate result;
    const LogicalOperator *current = &root;
    const LogicalProjection *outer_projection = nullptr;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return Unsupported(*current, "native grouped aggregate scan requires a unary projection root");
        }
        outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }

    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY || current->children.size() != 1) {
        return Unsupported(*current, "native grouped aggregate scan requires an ORDER BY root or child");
    }
    if (outer_projection &&
        !ProjectionMatchesChildBindings(*outer_projection, *current, result.decision.message)) {
        return UnsupportedExpression(root, result.decision.message, "PROJECTION/expression[0]");
    }

    auto &order = current->Cast<LogicalOrder>();
    if (order.orders.size() != 1) {
        return GroupedNotWired("native grouped aggregate scan currently supports one ORDER BY key");
    }
    auto &order_spec = order.orders[0];
    if (order_spec.type != OrderType::DESCENDING && order_spec.type != OrderType::ASCENDING) {
        return UnsupportedExpression(order, "native grouped aggregate scan requires a directional ORDER BY",
                                     "ORDER_BY/ordering[0]");
    }
    const auto *order_expression = StripInternalIntegralWrappers(order_spec.expression.get());
    if (!order_expression || order_expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return UnsupportedExpression(order, "native grouped aggregate ORDER BY key must be a column reference",
                                     "ORDER_BY/ordering[0]");
    }

    const LogicalProjection *order_projection = nullptr;
    const LogicalProjection *aggregate_projection = nullptr;
    const auto *aggregate_source = order.children[0].get();
    if (!PeelIdentityProjectionChain(aggregate_source, order_projection, aggregate_projection,
                                     result.decision.message)) {
        return UnsupportedExpression(order, result.decision.message, "ORDER_BY/PROJECTION/expression[0]");
    }
    if (aggregate_source->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        aggregate_source->children.size() != 1) {
        return Unsupported(*aggregate_source,
                           "native grouped aggregate scan requires a grouped aggregate child");
    }

    auto &aggregate_op = aggregate_source->Cast<LogicalAggregate>();
    if (aggregate_op.groups.size() != 1 || aggregate_op.expressions.size() != 1) {
        return GroupedNotWired("native grouped aggregate scan currently supports one group key and one aggregate");
    }
    if (!TryValidateCanonicalGroupingSet(aggregate_op,
                                         result.decision.message)) {
        return UnsupportedExpression(aggregate_op, result.decision.message,
                                     "AGGREGATE");
    }
    if (aggregate_op.groups[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped aggregate group key must be a column reference",
                                     "AGGREGATE/groups[0]");
    }
    auto &group_ref = aggregate_op.groups[0]->Cast<BoundColumnRefExpression>();
    if (group_ref.depth != 0) {
        return GroupedNotWired("native grouped aggregate group key is outside the native scan");
    }

    auto &aggregate_expr = *aggregate_op.expressions[0];
    if (aggregate_expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped aggregate expression is not bound",
                                     "AGGREGATE/expression[0]");
    }
    auto &aggregate = aggregate_expr.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(aggregate.function.name, "count_star") || !aggregate.children.empty() ||
        aggregate.filter || aggregate.order_bys) {
        return GroupedNotWired("native grouped aggregate scan currently supports COUNT(*) only");
    }

    const auto *get_source = aggregate_op.children[0].get();
    const LogicalProjection *scan_first_projection = nullptr;
    const LogicalProjection *scan_last_projection = nullptr;
    if (!PeelIdentityProjectionChain(get_source, scan_first_projection, scan_last_projection,
                                     result.decision.message)) {
        return GroupedNotWired(result.decision.message);
    }
    if (get_source->type != LogicalOperatorType::LOGICAL_GET) {
        return GroupedNotWired("native grouped aggregate scan requires a base table scan");
    }

    auto &get = get_source->Cast<LogicalGet>();
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        return Unsupported(get,
                           "native grouped aggregate scan requires a base-table sequential scan without dynamic filters or sampling");
    }

    auto &order_ref = order_expression->Cast<BoundColumnRefExpression>();
    if (order_ref.depth != 0) {
        return UnsupportedExpression(order, "native grouped aggregate ORDER BY key is outside the projection",
                                     "ORDER_BY/ordering[0]");
    }
    if (order_projection) {
        if (order_ref.binding.table_index != order_projection->table_index) {
            return UnsupportedExpression(order, "native grouped aggregate ORDER BY key is not bound to the projection",
                                         "ORDER_BY/ordering[0]");
        }
    } else if (order_ref.binding.table_index != aggregate_op.aggregate_index) {
        return UnsupportedExpression(order, "native grouped aggregate ORDER BY key is not bound to the aggregate",
                                     "ORDER_BY/ordering[0]");
    }
    if (order_ref.binding.column_index != 1) {
        return UnsupportedExpression(order, "native grouped aggregate ORDER BY key must target COUNT(*)",
                                     "ORDER_BY/ordering[0]");
    }

    const auto group_column_index = group_ref.binding.column_index;
    if (scan_first_projection) {
        if (group_ref.binding.table_index != scan_first_projection->table_index) {
            return UnsupportedExpression(aggregate_op,
                                         "native grouped aggregate group key is not bound to the grouped projection",
                                         "AGGREGATE/groups[0]");
        }
    } else if (group_ref.binding.table_index != get.table_index) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped aggregate group key is not bound to the scan",
                                     "AGGREGATE/groups[0]");
    }
    (void)scan_last_projection;
    if (!scan_first_projection ||
        group_ref.binding.column_index >= scan_first_projection->expressions.size()) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped aggregate requires a bounded integral compression domain",
            "AGGREGATE/groups[0]");
    }
    auto &compressed_group =
        *scan_first_projection->expressions[group_ref.binding.column_index];
    if (compressed_group.return_type.id() != LogicalTypeId::UTINYINT ||
        compressed_group.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped aggregate currently requires a zero-based UTINYINT group domain",
            "AGGREGATE/groups[0]");
    }
    auto &compression = compressed_group.Cast<BoundFunctionExpression>();
    if (!IsStrictInternalIntegralWrapper(compression)) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped aggregate compression wrapper is not a recognized DuckDB internal function",
            "AGGREGATE/groups[0]");
    }
    auto &compression_base =
        compression.children[1]->Cast<BoundConstantExpression>();
    if (compression_base.value !=
        Value::Numeric(compression_base.return_type, int64_t(0))) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped aggregate compression domain must have zero base",
            "AGGREGATE/groups[0]");
    }
    if (group_column_index >= NativeScanColumnCount(get)) {
        return GroupedNotWired("native grouped aggregate group key is outside the scan output");
    }
    const auto group_type = NativeScanColumnType(get, group_column_index);
    int32_t group_scalar_type = 0;
    if (!TryMapGroupedKeyScalarType(group_type, group_scalar_type)) {
        return GroupedNotWired("native grouped aggregate group key type is not implemented: " +
                               group_type.ToString());
    }

    NativePlan grouped_filter_plan;
    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
            return result;
        }
        string filter_error;
        if (NativeScanColumnType(get, scan_index.GetIndex()).id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(), grouped_filter_plan,
                                          filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                    "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(),
            NativeScanColumnType(get, scan_index.GetIndex()), grouped_filter_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
            return result;
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            grouped_filter_plan.filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(grouped_filter_plan.filter_clauses.size() - 1);
        }
    }
    grouped_filter_plan.filter_root_index = filter_root;

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    // TQEX applies pushed predicates itself, so every required scan/filter
    // column must be present in the resident morsel. DuckDB projection IDs can
    // otherwise hide filter-only columns from the table-function output.
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::GROUPED_AGGREGATE_SCAN;
    native_plan->types = root.types;
    native_plan->scan = std::move(scan);
    native_plan->grouped_group_key_input_index = group_column_index;
    native_plan->grouped_group_key_type = group_type;
    native_plan->grouped_group_key_scalar_type = group_scalar_type;
    native_plan->grouped_group_count = 1LL << 8;
    native_plan->grouped_output_sources = {0, 1};
    native_plan->grouped_order_sources = {1};
    native_plan->grouped_order_descending = {order_spec.type == OrderType::DESCENDING ? 1 : 0};
    native_plan->grouped_order_nulls_first = {0};
    native_plan->grouped_limit = -1;
    native_plan->grouped_offset = 0;
    native_plan->runtime_input_count = native_plan->scan->output_types.size();
    native_plan->filter_clauses = std::move(grouped_filter_plan.filter_clauses);
    native_plan->filter_input_indices = std::move(grouped_filter_plan.filter_input_indices);
    native_plan->filter_input_scalar_types =
        std::move(grouped_filter_plan.filter_input_scalar_types);
    native_plan->filter_root_index = grouped_filter_plan.filter_root_index;
    native_plan->string_filters = std::move(grouped_filter_plan.string_filters);

    NativeGroupedAggregateSpec grouped_spec;
    grouped_spec.backend_spec.kind = TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
    grouped_spec.backend_spec.scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT32;
    grouped_spec.backend_spec.input_index = -1;
    grouped_spec.input_type = LogicalType::INVALID;
    grouped_spec.result_type = LogicalType::BIGINT;
    grouped_spec.runtime_input_index = 0;
    grouped_spec.string_min = false;
    native_plan->grouped_numeric_aggregate_output_indices.push_back(0);
    native_plan->grouped_aggregates.push_back(std::move(grouped_spec));

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete grouped aggregate scan lowered for native ATen execution",
        "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET");
    return result;
}

bool IsDirectBinding(const Expression &expression, const ColumnBinding &binding) {
    const auto *stripped = StripNativeCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    auto &reference = stripped->Cast<BoundColumnRefExpression>();
    return reference.depth == 0 && reference.binding == binding;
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

bool ValidateQ14DateFilter(const TableFilter &filter, bool &saw_lower, bool &saw_upper) {
    if (filter.filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &conjunction = filter.Cast<ConjunctionAndFilter>();
        if (conjunction.child_filters.empty()) {
            return false;
        }
        for (auto &child : conjunction.child_filters) {
            if (!ValidateQ14DateFilter(*child, saw_lower, saw_upper)) {
                return false;
            }
        }
        return true;
    }
    if (filter.filter_type != TableFilterType::CONSTANT_COMPARISON) {
        return false;
    }
    auto &comparison = filter.Cast<ConstantFilter>();
    if (comparison.constant.IsNull()) {
        return false;
    }
    date_t date_value;
    try {
        date_value = comparison.constant.DefaultCastAs(LogicalType::DATE).GetValue<date_t>();
    } catch (...) {
        return false;
    }
    if (comparison.comparison_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
        date_value == Date::FromString("1995-09-01")) {
        saw_lower = true;
        return true;
    }
    if (comparison.comparison_type == ExpressionType::COMPARE_LESSTHAN &&
        date_value == Date::FromString("1995-10-01")) {
        saw_upper = true;
        return true;
    }
    return false;
}

bool ValidateNativeJoinScan(const LogicalGet &get, const string &table_name, string &error) {
    auto table = get.GetTable();
    if (!table || !StringUtil::CIEquals(table->name, table_name)) {
        error = "native Q14 join requires table " + table_name;
        return false;
    }
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        error = "native Q14 requires base-table sequential scans without sampling";
        return false;
    }
    return true;
}

unique_ptr<NativeScanSpec> CopyNativeJoinScan(const LogicalGet &get) {
    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    return scan;
}

bool ParseQ14RevenueExpression(const Expression &expression,
                               const ColumnBinding &extended_price_binding,
                               const ColumnBinding &discount_binding,
                               const LogicalType &extended_price_type,
                               const LogicalType &discount_type,
                               const LogicalType &aggregate_type,
                               NativeDecimalAffineProductSumSpec &spec,
                               string &error) {
    const auto *stripped = StripNativeCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "native Q14 revenue expression must be a DECIMAL product";
        return false;
    }
    auto &product = stripped->Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2 ||
        !IsDirectBinding(*product.children[0], extended_price_binding)) {
        error = "native Q14 revenue expression must start with l_extendedprice";
        return false;
    }
    const auto *discount_factor = StripNativeCasts(product.children[1].get());
    if (!discount_factor ||
        discount_factor->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "native Q14 revenue expression must contain 1.00 - l_discount";
        return false;
    }
    auto &subtract = discount_factor->Cast<BoundFunctionExpression>();
    double one = 0;
    if (subtract.function.name != "-" || subtract.children.size() != 2 ||
        !TryGetNumericConstant(*subtract.children[0], one) || one != 1.0 ||
        !IsDirectBinding(*subtract.children[1], discount_binding)) {
        error = "native Q14 revenue expression must contain exact 1.00 - l_discount";
        return false;
    }
    if (extended_price_type.id() != LogicalTypeId::DECIMAL ||
        extended_price_type.InternalType() != PhysicalType::INT64 ||
        discount_type.id() != LogicalTypeId::DECIMAL ||
        discount_type.InternalType() != PhysicalType::INT64 ||
        stripped->return_type.id() != LogicalTypeId::DECIMAL ||
        aggregate_type.id() != LogicalTypeId::DECIMAL ||
        aggregate_type.InternalType() != PhysicalType::INT128) {
        error = "native Q14 requires INT64 DECIMAL inputs and an INT128 DECIMAL SUM";
        return false;
    }
    int64_t scale_one = 1;
    for (idx_t scale = 0; scale < DecimalType::GetScale(discount_type); scale++) {
        scale_one *= 10;
    }
    spec.lhs_input_index = 1;
    spec.rhs_input_index = 2;
    spec.lhs_multiplier = 1;
    spec.lhs_offset = 0;
    spec.rhs_multiplier = -1;
    spec.rhs_offset = scale_one;
    spec.decimal_spec.lhs_width = DecimalType::GetWidth(extended_price_type);
    spec.decimal_spec.lhs_scale = DecimalType::GetScale(extended_price_type);
    spec.decimal_spec.rhs_width = DecimalType::GetWidth(discount_type);
    spec.decimal_spec.rhs_scale = DecimalType::GetScale(discount_type);
    spec.decimal_spec.product_width = DecimalType::GetWidth(stripped->return_type);
    spec.decimal_spec.product_scale = DecimalType::GetScale(stripped->return_type);
    spec.decimal_spec.aggregate_width = DecimalType::GetWidth(aggregate_type);
    spec.decimal_spec.aggregate_scale = DecimalType::GetScale(aggregate_type);
    spec.result_type = aggregate_type;
    return true;
}

bool ValidateQ14RatioProjection(const LogicalProjection &projection,
                                const LogicalAggregate &aggregate, string &error) {
    if (projection.expressions.size() != 1 || projection.types.size() != 1 ||
        projection.types[0].id() != LogicalTypeId::DOUBLE) {
        error = "native Q14 requires one DOUBLE ratio output";
        return false;
    }
    const auto *ratio_expression = StripNativeCasts(projection.expressions[0].get());
    if (!ratio_expression ||
        ratio_expression->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "native Q14 output must be a division";
        return false;
    }
    auto &divide = ratio_expression->Cast<BoundFunctionExpression>();
    if (divide.function.name != "/" || divide.children.size() != 2 ||
        !IsAggregateColumnReference(divide.children[1].get(), aggregate.aggregate_index, 1)) {
        error = "native Q14 denominator must reference the total revenue aggregate";
        return false;
    }
    const auto *numerator = StripNativeCasts(divide.children[0].get());
    if (!numerator || numerator->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "native Q14 numerator must multiply promo revenue by 100";
        return false;
    }
    auto &multiply = numerator->Cast<BoundFunctionExpression>();
    if (multiply.function.name != "*" || multiply.children.size() != 2) {
        error = "native Q14 numerator must multiply promo revenue by 100";
        return false;
    }
    double multiplier = 0;
    const bool left_constant = TryGetNumericConstant(*multiply.children[0], multiplier);
    const auto *aggregate_child = left_constant ? multiply.children[1].get()
                                                : multiply.children[0].get();
    if ((!left_constant && !TryGetNumericConstant(*multiply.children[1], multiplier)) ||
        multiplier != 100.0 ||
        !IsAggregateColumnReference(aggregate_child, aggregate.aggregate_index, 0)) {
        error = "native Q14 numerator must be exactly 100 * promo revenue";
        return false;
    }
    return true;
}

NativePlanCandidate LowerPromoRevenueJoinAggregate(const LogicalOperator &root) {
    NativePlanCandidate result;
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION || root.children.size() != 1 ||
        root.children[0]->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return Unsupported(root, "native join aggregate requires projection over aggregate");
    }
    auto &projection = root.Cast<LogicalProjection>();
    auto &aggregate = root.children[0]->Cast<LogicalAggregate>();
    string error;
    if (!aggregate.groups.empty() || aggregate.expressions.size() != 2 ||
        aggregate.children.size() != 1 ||
        aggregate.children[0]->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        !ValidateQ14RatioProjection(projection, aggregate, error)) {
        return UnsupportedExpression(root, error.empty() ?
            "native Q14 requires two ungrouped SUM aggregates over an inner join" : error,
            "PROJECTION/AGGREGATE/JOIN");
    }
    auto &join = aggregate.children[0]->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.children.size() != 2 ||
        join.children[0]->type != LogicalOperatorType::LOGICAL_GET ||
        join.children[1]->type != LogicalOperatorType::LOGICAL_GET || join.predicate) {
        return Unsupported(join, "native Q14 requires one predicate-free inner equality join");
    }
    auto &left_get = join.children[0]->Cast<LogicalGet>();
    auto &right_get = join.children[1]->Cast<LogicalGet>();
    auto left_table = left_get.GetTable();
    auto right_table = right_get.GetTable();
    if (!left_table || !right_table) {
        return Unsupported(join, "native Q14 join scans must resolve to base tables");
    }
    LogicalGet *lineitem = nullptr;
    LogicalGet *part = nullptr;
    bool left_is_lineitem = false;
    if (StringUtil::CIEquals(left_table->name, "lineitem") &&
        StringUtil::CIEquals(right_table->name, "part")) {
        lineitem = &left_get;
        part = &right_get;
        left_is_lineitem = true;
    } else if (StringUtil::CIEquals(left_table->name, "part") &&
               StringUtil::CIEquals(right_table->name, "lineitem")) {
        lineitem = &right_get;
        part = &left_get;
    } else {
        return Unsupported(join, "native Q14 requires lineitem joined with part");
    }
    if (!ValidateNativeJoinScan(*lineitem, "lineitem", error) ||
        !ValidateNativeJoinScan(*part, "part", error)) {
        return Unsupported(join, error);
    }

    const auto lineitem_partkey = FindScanColumn(*lineitem, 1);
    const auto lineitem_shipdate = FindScanColumn(*lineitem, 10);
    const auto lineitem_extendedprice = FindScanColumn(*lineitem, 5);
    const auto lineitem_discount = FindScanColumn(*lineitem, 6);
    const auto part_partkey = FindScanColumn(*part, 0);
    const auto part_type = FindScanColumn(*part, 4);
    if (!lineitem_partkey.IsValid() || !lineitem_shipdate.IsValid() ||
        !lineitem_extendedprice.IsValid() || !lineitem_discount.IsValid() ||
        !part_partkey.IsValid() || !part_type.IsValid()) {
        return Unsupported(join, "native Q14 scans do not expose the canonical columns");
    }
    if (!IsDirectBinding(*join.conditions[0].left,
                         ColumnBinding(left_get.table_index,
                                       left_is_lineitem
                                           ? lineitem_partkey.GetIndex()
                                           : part_partkey.GetIndex())) ||
        !IsDirectBinding(*join.conditions[0].right,
                         ColumnBinding(right_get.table_index,
                                       left_is_lineitem
                                           ? part_partkey.GetIndex()
                                           : lineitem_partkey.GetIndex()))) {
        return UnsupportedExpression(join, "native Q14 join condition must be partkey equality");
    }
    if (!part->table_filters.filters.empty() || lineitem->table_filters.filters.size() != 1) {
        return Unsupported(*lineitem, "native Q14 requires only the canonical shipdate filter");
    }
    auto &date_entry = *lineitem->table_filters.filters.begin();
    auto date_scan_index = FindScanColumn(*lineitem, date_entry.first);
    bool saw_lower = false;
    bool saw_upper = false;
    if (!date_scan_index.IsValid() ||
        date_scan_index.GetIndex() != lineitem_shipdate.GetIndex() ||
        !ValidateQ14DateFilter(*date_entry.second, saw_lower, saw_upper) ||
        !saw_lower || !saw_upper) {
        return Unsupported(*lineitem, "native Q14 requires the September 1995 shipdate window");
    }

    const ColumnBinding extended_price_binding(lineitem->table_index,
                                                lineitem_extendedprice.GetIndex());
    const ColumnBinding discount_binding(lineitem->table_index,
                                         lineitem_discount.GetIndex());
    const ColumnBinding part_type_binding(part->table_index, part_type.GetIndex());
    if (aggregate.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE ||
        aggregate.expressions[1]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return UnsupportedExpression(aggregate, "native Q14 requires bound SUM aggregates");
    }
    auto &promo_aggregate = aggregate.expressions[0]->Cast<BoundAggregateExpression>();
    auto &total_aggregate = aggregate.expressions[1]->Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(promo_aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(promo_aggregate.function.name, "sum_no_overflow")) ||
        (!StringUtil::CIEquals(total_aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(total_aggregate.function.name, "sum_no_overflow")) ||
        promo_aggregate.IsDistinct() || total_aggregate.IsDistinct() ||
        promo_aggregate.filter || total_aggregate.filter || promo_aggregate.order_bys ||
        total_aggregate.order_bys || promo_aggregate.children.size() != 1 ||
        total_aggregate.children.size() != 1 ||
        promo_aggregate.children[0]->GetExpressionClass() != ExpressionClass::BOUND_CASE) {
        return UnsupportedExpression(aggregate, "native Q14 requires two plain SUM aggregates");
    }
    auto &promo_case = promo_aggregate.children[0]->Cast<BoundCaseExpression>();
    if (promo_case.case_checks.size() != 1 || !promo_case.else_expr) {
        return UnsupportedExpression(aggregate, "native Q14 promo SUM requires one CASE branch");
    }
    auto &promo_check = promo_case.case_checks[0];
    const auto *prefix_expression = StripNativeCasts(promo_check.when_expr.get());
    string prefix_literal;
    double else_value = 0;
    if (!prefix_expression ||
        prefix_expression->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return UnsupportedExpression(aggregate, "native Q14 promo CASE requires prefix(p_type, 'PROMO')");
    }
    auto &prefix = prefix_expression->Cast<BoundFunctionExpression>();
    if (prefix.function.name != "prefix" || prefix.children.size() != 2 ||
        !IsDirectBinding(*prefix.children[0], part_type_binding) ||
        !TryGetStringConstant(*prefix.children[1], prefix_literal) ||
        prefix_literal != "PROMO" || !TryGetNumericConstant(*promo_case.else_expr, else_value) ||
        else_value != 0.0) {
        return UnsupportedExpression(aggregate, "native Q14 promo CASE shape is not canonical");
    }

    NativeDecimalAffineProductSumSpec promo_spec;
    NativeDecimalAffineProductSumSpec total_spec;
    const auto extended_price_type =
        NativeScanColumnType(*lineitem, lineitem_extendedprice.GetIndex());
    const auto discount_type = NativeScanColumnType(*lineitem, lineitem_discount.GetIndex());
    if (!ParseQ14RevenueExpression(*promo_check.then_expr, extended_price_binding,
                                   discount_binding, extended_price_type, discount_type,
                                   promo_aggregate.return_type, promo_spec, error) ||
        !ParseQ14RevenueExpression(*total_aggregate.children[0], extended_price_binding,
                                   discount_binding, extended_price_type, discount_type,
                                   total_aggregate.return_type, total_spec, error)) {
        return UnsupportedExpression(aggregate, error);
    }
    promo_spec.predicate_bool_index = 0;
    total_spec.predicate_bool_index = -1;

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::JOIN_UNGROUPED_AGGREGATE;
    native_plan->types = root.types;
    native_plan->runtime_input_count = NativeScanColumnCount(*lineitem);
    native_plan->join = make_uniq<NativeJoinSpec>();
    native_plan->join->kind = NativeJoinKind::INNER;
    native_plan->join->build_scan = CopyNativeJoinScan(*part);
    native_plan->join->probe_scan = CopyNativeJoinScan(*lineitem);
    native_plan->join->build_key_sources = {part_partkey.GetIndex()};
    native_plan->join->probe_key_sources = {lineitem_partkey.GetIndex()};
    native_plan->join->build_payload_sources = {part_type.GetIndex()};
    native_plan->join->probe_payload_sources = {lineitem_extendedprice.GetIndex(),
                                                lineitem_discount.GetIndex()};
    NativeStringBoolSpec promo_bool;
    promo_bool.joined_input_index = 0;
    promo_bool.predicate.input_index = 0;
    promo_bool.predicate.kind = TQEX_STRING_PREDICATE_LIKE;
    promo_bool.predicate.like_kind = TQEX_STRING_LIKE_PREFIX;
    promo_bool.predicate.literal.assign(prefix_literal.begin(), prefix_literal.end());
    native_plan->joined_string_bools.push_back(std::move(promo_bool));
    native_plan->joined_decimal_aggregates.push_back(std::move(promo_spec));
    native_plan->joined_decimal_aggregates.push_back(std::move(total_spec));
    NativePostAggregateRatioSpec ratio;
    ratio.numerator_index = 0;
    ratio.denominator_index = 1;
    ratio.multiplier = 100.0;
    ratio.result_type = LogicalType::DOUBLE;
    native_plan->post_aggregate_ratios.push_back(std::move(ratio));

    int32_t filter_root = -1;
    const auto next = AppendNativeFilter(*date_entry.second, lineitem_shipdate.GetIndex(),
                                         NativeScanColumnType(*lineitem,
                                                              lineitem_shipdate.GetIndex()),
                                         *native_plan, error);
    if (next < 0) {
        return UnsupportedExpression(*lineitem, error);
    }
    filter_root = next;
    native_plan->filter_root_index = filter_root;
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "canonical TPC-H Q14 join aggregate lowered for native ATen execution",
        "PROJECTION/AGGREGATE/JOIN");
    return result;
}

struct PersistentFilteredJoinShape {
    const LogicalProjection *projection = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalFilter *post_join_filter = nullptr;
    const LogicalComparisonJoin *join = nullptr;
    const LogicalOperator *probe_source = nullptr;
    const LogicalGet *probe_get = nullptr;
    const LogicalOperator *build_source = nullptr;
    const LogicalGet *build_get = nullptr;
};

const LogicalGet *FindUnaryBaseGet(const LogicalOperator &source) {
    auto current = &source;
    while (current->type == LogicalOperatorType::LOGICAL_FILTER ||
           current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return nullptr;
        }
        current = current->children[0].get();
    }
    return current->type == LogicalOperatorType::LOGICAL_GET
               ? &current->Cast<LogicalGet>()
               : nullptr;
}

bool TryParsePersistentFilteredJoinShape(const LogicalOperator &root,
                                         PersistentFilteredJoinShape &shape,
                                         string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION ||
        root.children.size() != 1 ||
        root.children[0]->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        error = "persistent native join aggregate requires projection over aggregate";
        return false;
    }
    shape.projection = &root.Cast<LogicalProjection>();
    shape.aggregate = &root.children[0]->Cast<LogicalAggregate>();
    if (shape.aggregate->children.size() != 1) {
        error = "persistent native join aggregate requires one input";
        return false;
    }
    const LogicalOperator *current = shape.aggregate->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_FILTER) {
        auto &filter = current->Cast<LogicalFilter>();
        if (!filter.expressions.empty()) {
            if (shape.post_join_filter || filter.expressions.size() != 1) {
                error = "persistent native join aggregate requires one post-join predicate";
                return false;
            }
            shape.post_join_filter = &filter;
        }
        if (current->children.size() != 1) {
            error = "persistent native join filter must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (!shape.post_join_filter ||
        current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        error = "persistent native join aggregate requires a filtered comparison join";
        return false;
    }
    shape.join = &current->Cast<LogicalComparisonJoin>();
    if (shape.join->children.size() != 2) {
        error = "persistent native join aggregate requires two join inputs";
        return false;
    }
    shape.probe_source = shape.join->children[0].get();
    shape.build_source = shape.join->children[1].get();
    shape.probe_get = FindUnaryBaseGet(*shape.probe_source);
    shape.build_get = FindUnaryBaseGet(*shape.build_source);
    if (!shape.probe_get || !shape.build_get) {
        error = "persistent native join inputs must resolve to base scans";
        return false;
    }
    return true;
}

bool IsExactStringConstant(const Expression &expression, const string &expected) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        expression.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    auto &value = expression.Cast<BoundConstantExpression>().value;
    return !value.IsNull() && value.type().id() == LogicalTypeId::VARCHAR &&
           value.GetValue<string>() == expected;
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
        return true;
    } catch (...) {
        return false;
    }
}

enum class PersistentJoinSide : uint8_t { PROBE, BUILD };

bool ResolvePersistentJoinColumn(const BoundColumnRefExpression &reference,
                                 const PersistentFilteredJoinShape &shape,
                                 PersistentJoinSide &side, idx_t &scan_index,
                                 string &error) {
    string probe_error;
    idx_t probe_index = 0;
    bool probe = TryResolveGroupedScanBinding(
        *shape.probe_source, reference, *shape.probe_get, probe_index,
        probe_error);
    if (!probe) {
        probe = TryResolveGroupedScanBinding(
            *shape.probe_get, reference, *shape.probe_get, probe_index,
            probe_error);
    }
    string build_error;
    idx_t build_index = 0;
    bool build = TryResolveGroupedScanBinding(
        *shape.build_source, reference, *shape.build_get, build_index,
        build_error);
    if (!build) {
        build = TryResolveGroupedScanBinding(
            *shape.build_get, reference, *shape.build_get, build_index,
            build_error);
    }
    if (probe == build) {
        error = probe ? "persistent join column resolves to both inputs"
                      : "persistent join column is outside both inputs";
        return false;
    }
    side = probe ? PersistentJoinSide::PROBE : PersistentJoinSide::BUILD;
    scan_index = probe ? probe_index : build_index;
    return true;
}

bool IsPersistentJoinColumn(const Expression &expression,
                            const PersistentFilteredJoinShape &shape,
                            PersistentJoinSide expected_side,
                            idx_t expected_scan_index) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    auto &reference = expression.Cast<BoundColumnRefExpression>();
    if (reference.depth != 0) {
        return false;
    }
    PersistentJoinSide side;
    idx_t scan_index = 0;
    string error;
    return ResolvePersistentJoinColumn(reference, shape, side, scan_index, error) &&
           side == expected_side && scan_index == expected_scan_index;
}

bool IsExactStringIn(const Expression &expression,
                     const PersistentFilteredJoinShape &shape,
                     PersistentJoinSide expected_side,
                     idx_t expected_scan_index,
                     const vector<string> &expected) {
    vector<string> actual;
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        auto &in = expression.Cast<BoundOperatorExpression>();
        if (in.GetExpressionType() != ExpressionType::COMPARE_IN ||
            in.children.size() != expected.size() + 1 ||
            !IsPersistentJoinColumn(*in.children[0], shape, expected_side,
                                    expected_scan_index)) {
            return false;
        }
        for (idx_t index = 1; index < in.children.size(); ++index) {
            if (in.children[index]->GetExpressionClass() !=
                    ExpressionClass::BOUND_CONSTANT ||
                in.children[index]->return_type.id() !=
                    LogicalTypeId::VARCHAR) {
                return false;
            }
            auto &value =
                in.children[index]->Cast<BoundConstantExpression>().value;
            if (value.IsNull() ||
                value.type().id() != LogicalTypeId::VARCHAR) {
                return false;
            }
            actual.push_back(value.GetValue<string>());
        }
    } else if (expression.GetExpressionClass() ==
               ExpressionClass::BOUND_CONJUNCTION) {
        auto &or_expression = expression.Cast<BoundConjunctionExpression>();
        if (or_expression.GetExpressionType() !=
                ExpressionType::CONJUNCTION_OR ||
            or_expression.children.size() != expected.size()) {
            return false;
        }
        for (auto &child : or_expression.children) {
            if (child->GetExpressionClass() !=
                ExpressionClass::BOUND_COMPARISON) {
                return false;
            }
            auto &comparison = child->Cast<BoundComparisonExpression>();
            if (comparison.GetExpressionType() !=
                    ExpressionType::COMPARE_EQUAL ||
                !IsPersistentJoinColumn(*comparison.left, shape,
                                        expected_side,
                                        expected_scan_index) ||
                comparison.right->GetExpressionClass() !=
                    ExpressionClass::BOUND_CONSTANT ||
                comparison.right->return_type.id() !=
                    LogicalTypeId::VARCHAR) {
                return false;
            }
            auto &value =
                comparison.right->Cast<BoundConstantExpression>().value;
            if (value.IsNull() ||
                value.type().id() != LogicalTypeId::VARCHAR) {
                return false;
            }
            actual.push_back(value.GetValue<string>());
        }
    } else {
        return false;
    }
    auto sorted_expected = expected;
    std::sort(actual.begin(), actual.end());
    std::sort(sorted_expected.begin(), sorted_expected.end());
    return actual == sorted_expected;
}

bool IsExactStringTableFilter(const TableFilter &filter,
                              const vector<string> &expected,
                              bool require_optional) {
    const TableFilter *current = &filter;
    if (require_optional) {
        if (current->filter_type != TableFilterType::OPTIONAL_FILTER) {
            return false;
        }
        auto &optional = current->Cast<OptionalFilter>();
        if (!optional.child_filter) {
            return false;
        }
        current = optional.child_filter.get();
    } else if (current->filter_type == TableFilterType::OPTIONAL_FILTER) {
        return false;
    }
    if (expected.size() == 1 &&
        current->filter_type == TableFilterType::CONSTANT_COMPARISON) {
        auto &constant = current->Cast<ConstantFilter>();
        return constant.comparison_type == ExpressionType::COMPARE_EQUAL &&
               !constant.constant.IsNull() &&
               constant.constant.type().id() == LogicalTypeId::VARCHAR &&
               constant.constant.GetValue<string>() == expected[0];
    }
    if (current->filter_type != TableFilterType::IN_FILTER) {
        return false;
    }
    auto &in = current->Cast<InFilter>();
    vector<string> actual;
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

bool ValidatePersistentProbeFilters(const PersistentFilteredJoinShape &shape,
                                    idx_t shipmode_index,
                                    idx_t shipinstruct_index,
                                    string &error) {
    idx_t expression_count = 0;
    const LogicalOperator *current = shape.probe_source;
    while (current != shape.probe_get) {
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            auto &filter = current->Cast<LogicalFilter>();
            for (auto &expression : filter.expressions) {
                expression_count++;
                if (!IsExactStringIn(*expression, shape,
                                     PersistentJoinSide::PROBE,
                                     shipmode_index,
                                     {"AIR", "AIR REG"})) {
                    error = "persistent join probe filter must be exact shipmode IN ('AIR','AIR REG')";
                    return false;
                }
            }
        } else if (current->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            error = "persistent join probe contains an unsupported wrapper";
            return false;
        }
        if (current->children.size() != 1) {
            error = "persistent join probe wrapper must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (expression_count != 1) {
        error = "persistent join probe requires one exact shipmode residual filter";
        return false;
    }

    bool saw_shipmode = false;
    bool saw_shipinstruct = false;
    if (shape.probe_get->table_filters.filters.size() != 2) {
        error = "persistent join probe requires only shipmode and shipinstruct scan filters";
        return false;
    }
    for (auto &entry : shape.probe_get->table_filters.filters) {
        auto scan_index = FindScanColumn(*shape.probe_get, entry.first);
        if (!scan_index.IsValid()) {
            error = "persistent join probe scan filter column is unavailable";
            return false;
        }
        if (scan_index.GetIndex() == shipmode_index &&
            IsExactStringTableFilter(*entry.second, {"AIR", "AIR REG"}, true)) {
            saw_shipmode = true;
        } else if (scan_index.GetIndex() == shipinstruct_index &&
                   IsExactStringTableFilter(*entry.second,
                                            {"DELIVER IN PERSON"}, false)) {
            saw_shipinstruct = true;
        } else {
            error = "persistent join probe scan filter is not canonical";
            return false;
        }
    }
    return saw_shipmode && saw_shipinstruct;
}

struct PersistentRevenueBranch {
    PersistentRevenueBranch(string brand_p, vector<string> containers_p,
                            double quantity_lower_p,
                            double quantity_upper_p, double size_upper_p,
                            bool optimizer_removed_quantity_lower_p)
        : brand(std::move(brand_p)), containers(std::move(containers_p)),
          quantity_lower(quantity_lower_p), quantity_upper(quantity_upper_p),
          size_upper(size_upper_p),
          optimizer_removed_quantity_lower(
              optimizer_removed_quantity_lower_p) {
    }

    string brand;
    vector<string> containers;
    double quantity_lower = 0;
    double quantity_upper = 0;
    double size_upper = 0;
    bool optimizer_removed_quantity_lower = false;
};

bool TryParsePersistentRevenueBranch(
    const Expression &expression, const PersistentFilteredJoinShape &shape,
    idx_t quantity_index, idx_t brand_index, idx_t container_index,
    idx_t size_index, const PersistentRevenueBranch &expected,
    bool &quantity_lower_present, bool &size_lower_present, string &error) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONJUNCTION) {
        error = "persistent joined predicate branch must be an AND";
        return false;
    }
    auto &and_expression = expression.Cast<BoundConjunctionExpression>();
    if (and_expression.GetExpressionType() != ExpressionType::CONJUNCTION_AND) {
        error = "persistent joined predicate branch must be a positive AND";
        return false;
    }
    bool saw_brand = false;
    bool saw_container = false;
    bool saw_quantity_lower = false;
    bool saw_quantity_upper = false;
    bool saw_size_lower = false;
    bool saw_size_upper = false;
    for (auto &child : and_expression.children) {
        if (IsExactStringIn(*child, shape, PersistentJoinSide::BUILD,
                            container_index, expected.containers)) {
            if (saw_container) {
                return false;
            }
            saw_container = true;
            continue;
        }
        if (child->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
            error = "persistent joined predicate branch contains an unsupported term";
            return false;
        }
        auto &comparison = child->Cast<BoundComparisonExpression>();
        if (comparison.left->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            comparison.right->GetExpressionClass() !=
                ExpressionClass::BOUND_CONSTANT) {
            error = "persistent joined predicate comparisons require direct columns and constants";
            return false;
        }
        if (IsPersistentJoinColumn(*comparison.left, shape,
                                   PersistentJoinSide::BUILD, brand_index)) {
            if (saw_brand || comparison.GetExpressionType() !=
                                 ExpressionType::COMPARE_EQUAL ||
                !IsExactStringConstant(*comparison.right, expected.brand)) {
                error = "persistent joined predicate brand is not canonical";
                return false;
            }
            saw_brand = true;
            continue;
        }
        double constant = 0;
        if (!TryExactNumericConstant(*comparison.right, constant)) {
            error = "persistent joined predicate numeric constant is invalid";
            return false;
        }
        if (IsPersistentJoinColumn(*comparison.left, shape,
                                   PersistentJoinSide::PROBE, quantity_index)) {
            if (comparison.GetExpressionType() ==
                    ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
                constant == expected.quantity_lower && !saw_quantity_lower) {
                saw_quantity_lower = true;
            } else if (comparison.GetExpressionType() ==
                           ExpressionType::COMPARE_LESSTHANOREQUALTO &&
                       constant == expected.quantity_upper &&
                       !saw_quantity_upper) {
                saw_quantity_upper = true;
            } else {
                error = "persistent joined predicate quantity range is not canonical";
                return false;
            }
            continue;
        }
        if (IsPersistentJoinColumn(*comparison.left, shape,
                                   PersistentJoinSide::BUILD, size_index)) {
            if (comparison.GetExpressionType() ==
                    ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
                constant == 1.0 && !saw_size_lower) {
                saw_size_lower = true;
                continue;
            }
            if (comparison.GetExpressionType() ==
                    ExpressionType::COMPARE_LESSTHANOREQUALTO &&
                constant == expected.size_upper && !saw_size_upper) {
                saw_size_upper = true;
                continue;
            }
        }
        error = "persistent joined predicate comparison references an unexpected column";
        return false;
    }
    const bool lower_ok = saw_quantity_lower ||
                          expected.optimizer_removed_quantity_lower;
    const bool result = saw_brand && saw_container && lower_ok &&
                        saw_quantity_upper && saw_size_upper;
    if (result) {
        quantity_lower_present = saw_quantity_lower;
        size_lower_present = saw_size_lower;
    }
    return result;
}

void AddJoinedStringEquality(NativePlan &plan, idx_t joined_input_index,
                             const string &literal) {
    NativeStringBoolSpec spec;
    spec.joined_input_index = joined_input_index;
    spec.predicate.input_index = joined_input_index;
    spec.predicate.kind = TQEX_STRING_PREDICATE_EQ;
    spec.predicate.like_kind = TQEX_STRING_LIKE_EXACT;
    spec.predicate.negate = 0;
    spec.predicate.literal.assign(literal.begin(), literal.end());
    plan.joined_string_bools.push_back(std::move(spec));
}

void AddJoinedExpressionColumn(vector<tqex_expression_instruction> &instructions,
                               int32_t input_index, int32_t scalar_type) {
    tqex_expression_instruction instruction {};
    instruction.opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
    instruction.result_type = scalar_type;
    instruction.input_index = input_index;
    instructions.push_back(instruction);
}

void AddJoinedExpressionConstant(vector<tqex_expression_instruction> &instructions,
                                 int32_t scalar_type, int64_t value) {
    tqex_expression_instruction instruction {};
    instruction.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
    instruction.result_type = scalar_type;
    instruction.input_index = -1;
    instruction.int64_value = value;
    instructions.push_back(instruction);
}

void AddJoinedExpressionOp(vector<tqex_expression_instruction> &instructions,
                           int32_t opcode) {
    tqex_expression_instruction instruction {};
    instruction.opcode = opcode;
    instruction.result_type = TQEX_EXPRESSION_SCALAR_BOOL;
    instruction.input_index = -1;
    instructions.push_back(instruction);
}

void BuildPersistentRevenuePredicateProgram(
    NativePlan &plan, int64_t quantity_scale_one,
    const vector<bool> &quantity_lower_present,
    const vector<bool> &size_lower_present) {
    if (quantity_lower_present.size() != 3 || size_lower_present.size() != 3) {
        throw InternalException(
            "persistent joined predicate bound metadata must contain three branches");
    }
    plan.joined_expression_value_inputs = {0, 7};
    plan.joined_expression_bool_inputs.resize(plan.joined_string_bools.size());
    for (idx_t index = 0; index < plan.joined_expression_bool_inputs.size(); ++index) {
        plan.joined_expression_bool_inputs[index] = index;
    }
    auto &instructions = plan.joined_expression_instructions;
    const auto bool_input = [](idx_t predicate_index) {
        return NumericCast<int32_t>(2 + predicate_index);
    };
    auto add_bool = [&](idx_t predicate_index) {
        AddJoinedExpressionColumn(instructions, bool_input(predicate_index),
                                  TQEX_EXPRESSION_SCALAR_BOOL);
    };
    auto add_quantity_comparison = [&](int32_t opcode, int64_t value) {
        AddJoinedExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_INT64);
        AddJoinedExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_INT64,
                                    value * quantity_scale_one);
        AddJoinedExpressionOp(instructions, opcode);
    };
    auto add_size_comparison = [&](int32_t opcode, int64_t value) {
        AddJoinedExpressionColumn(instructions, 1, TQEX_EXPRESSION_SCALAR_INT32);
        AddJoinedExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_INT32,
                                    value);
        AddJoinedExpressionOp(instructions, opcode);
    };
    auto add_branch = [&](idx_t branch_index, int64_t quantity_lower,
                          int64_t quantity_upper, int64_t size_upper,
                          idx_t predicate_base) {
        bool has_term = false;
        if (quantity_lower_present[branch_index]) {
            add_quantity_comparison(
                TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL,
                quantity_lower);
            has_term = true;
        }
        add_quantity_comparison(TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL,
                                quantity_upper);
        if (has_term) {
            AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND);
        }
        has_term = true;
        if (size_lower_present[branch_index]) {
            add_size_comparison(
                TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL, 1);
            AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND);
        }
        add_size_comparison(TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL, size_upper);
        AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND);
        add_bool(predicate_base);
        AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND);
        add_bool(predicate_base + 1);
        add_bool(predicate_base + 2);
        AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR);
        add_bool(predicate_base + 3);
        AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR);
        add_bool(predicate_base + 4);
        AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR);
        AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND);
    };

    add_bool(0);
    add_bool(1);
    AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR);
    add_bool(2);
    AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND);
    add_branch(0, 1, 11, 5, 3);
    add_branch(1, 10, 20, 10, 8);
    AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR);
    add_branch(2, 20, 30, 15, 13);
    AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR);
    AddJoinedExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND);

    tqex_expression_output_spec output {};
    output.instruction_offset = 0;
    output.instruction_count = NumericCast<int64_t>(instructions.size());
    output.result_type = TQEX_EXPRESSION_SCALAR_BOOL;
    plan.joined_expression_outputs.push_back(output);
}

bool ParsePersistentRevenueAggregate(
    const BoundAggregateExpression &aggregate,
    const PersistentFilteredJoinShape &shape, idx_t extended_price_index,
    idx_t discount_index, NativeDecimalAffineProductSumSpec &spec,
    string &error) {
    if ((!StringUtil::CIEquals(aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(aggregate.function.name, "sum_no_overflow")) ||
        aggregate.IsDistinct() || aggregate.filter || aggregate.order_bys ||
        aggregate.children.size() != 1) {
        error = "persistent native join requires one plain SUM";
        return false;
    }
    auto &expression = *aggregate.children[0];
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "persistent native join SUM input must be an exact DECIMAL product";
        return false;
    }
    auto &product = expression.Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2 ||
        !IsPersistentJoinColumn(*product.children[0], shape,
                                PersistentJoinSide::PROBE,
                                extended_price_index) ||
        product.children[1]->GetExpressionClass() !=
            ExpressionClass::BOUND_FUNCTION) {
        error = "persistent native join revenue product is not canonical";
        return false;
    }
    auto &subtract = product.children[1]->Cast<BoundFunctionExpression>();
    double one = 0;
    if (subtract.function.name != "-" || subtract.children.size() != 2 ||
        !TryExactNumericConstant(*subtract.children[0], one) || one != 1.0 ||
        !IsPersistentJoinColumn(*subtract.children[1], shape,
                                PersistentJoinSide::PROBE, discount_index)) {
        error = "persistent native join revenue discount factor is not canonical";
        return false;
    }
    const auto &extended_type =
        NativeScanColumnType(*shape.probe_get, extended_price_index);
    const auto &discount_type =
        NativeScanColumnType(*shape.probe_get, discount_index);
    if (extended_type.id() != LogicalTypeId::DECIMAL ||
        extended_type.InternalType() != PhysicalType::INT64 ||
        discount_type.id() != LogicalTypeId::DECIMAL ||
        discount_type.InternalType() != PhysicalType::INT64 ||
        expression.return_type.id() != LogicalTypeId::DECIMAL ||
        aggregate.return_type.id() != LogicalTypeId::DECIMAL ||
        aggregate.return_type.InternalType() != PhysicalType::INT128) {
        error = "persistent native join revenue requires INT64 DECIMAL inputs and INT128 SUM";
        return false;
    }
    int64_t discount_scale_one = 1;
    for (idx_t scale = 0; scale < DecimalType::GetScale(discount_type); ++scale) {
        discount_scale_one *= 10;
    }
    spec.lhs_input_index = 1;
    spec.rhs_input_index = 2;
    spec.lhs_multiplier = 1;
    spec.lhs_offset = 0;
    spec.rhs_multiplier = -1;
    spec.rhs_offset = discount_scale_one;
    spec.predicate_bool_index = 18;
    spec.decimal_spec.lhs_width = DecimalType::GetWidth(extended_type);
    spec.decimal_spec.lhs_scale = DecimalType::GetScale(extended_type);
    spec.decimal_spec.rhs_width = DecimalType::GetWidth(discount_type);
    spec.decimal_spec.rhs_scale = DecimalType::GetScale(discount_type);
    spec.decimal_spec.product_width = DecimalType::GetWidth(expression.return_type);
    spec.decimal_spec.product_scale = DecimalType::GetScale(expression.return_type);
    spec.decimal_spec.aggregate_width = DecimalType::GetWidth(aggregate.return_type);
    spec.decimal_spec.aggregate_scale = DecimalType::GetScale(aggregate.return_type);
    spec.result_type = aggregate.return_type;
    return true;
}

NativePlanCandidate LowerPersistentFilteredRevenueJoinAggregate(
    const LogicalOperator &root) {
    PersistentFilteredJoinShape shape;
    string error;
    if (!TryParsePersistentFilteredJoinShape(root, shape, error)) {
        return UnsupportedExpression(root, error, "PROJECTION/AGGREGATE/FILTER/JOIN");
    }
    auto probe_table = shape.probe_get->GetTable();
    auto build_table = shape.build_get->GetTable();
    if (!probe_table || !build_table ||
        !StringUtil::CIEquals(probe_table->name, "lineitem") ||
        !StringUtil::CIEquals(build_table->name, "part")) {
        return Unsupported(*shape.join,
                           "persistent native revenue join requires lineitem probe and part build scans");
    }
    if (!ValidateNativeJoinScan(*shape.probe_get, "lineitem", error) ||
        !ValidateNativeJoinScan(*shape.build_get, "part", error)) {
        return Unsupported(*shape.join, error);
    }
    if (shape.build_source != shape.build_get ||
        !shape.build_get->table_filters.filters.empty()) {
        return Unsupported(*shape.build_source,
                           "persistent native revenue join requires an unfiltered part build scan");
    }

    const auto probe_partkey = FindScanColumn(*shape.probe_get, 1);
    const auto probe_quantity = FindScanColumn(*shape.probe_get, 4);
    const auto probe_extendedprice = FindScanColumn(*shape.probe_get, 5);
    const auto probe_discount = FindScanColumn(*shape.probe_get, 6);
    const auto probe_shipinstruct = FindScanColumn(*shape.probe_get, 13);
    const auto probe_shipmode = FindScanColumn(*shape.probe_get, 14);
    const auto build_partkey = FindScanColumn(*shape.build_get, 0);
    const auto build_brand = FindScanColumn(*shape.build_get, 3);
    const auto build_size = FindScanColumn(*shape.build_get, 5);
    const auto build_container = FindScanColumn(*shape.build_get, 6);
    if (!probe_partkey.IsValid() || !probe_quantity.IsValid() ||
        !probe_extendedprice.IsValid() || !probe_discount.IsValid() ||
        !probe_shipinstruct.IsValid() || !probe_shipmode.IsValid() ||
        !build_partkey.IsValid() || !build_brand.IsValid() ||
        !build_size.IsValid() || !build_container.IsValid() ||
        NativeScanColumnCount(*shape.probe_get) != 6 ||
        NativeScanColumnCount(*shape.build_get) != 4) {
        return Unsupported(*shape.join,
                           "persistent native revenue join scans do not expose exactly the canonical columns");
    }
    if (NativeScanColumnType(*shape.probe_get, probe_partkey.GetIndex()).id() !=
            LogicalTypeId::BIGINT ||
        NativeScanColumnType(*shape.build_get, build_partkey.GetIndex()).id() !=
            LogicalTypeId::BIGINT ||
        NativeScanColumnType(*shape.probe_get, probe_quantity.GetIndex()).id() !=
            LogicalTypeId::DECIMAL ||
        NativeScanColumnType(*shape.probe_get, probe_quantity.GetIndex()).InternalType() !=
            PhysicalType::INT64 ||
        NativeScanColumnType(*shape.build_get, build_size.GetIndex()).id() !=
            LogicalTypeId::INTEGER ||
        NativeScanColumnType(*shape.probe_get, probe_shipmode.GetIndex()).id() !=
            LogicalTypeId::VARCHAR ||
        NativeScanColumnType(*shape.probe_get, probe_shipinstruct.GetIndex()).id() !=
            LogicalTypeId::VARCHAR ||
        NativeScanColumnType(*shape.build_get, build_brand.GetIndex()).id() !=
            LogicalTypeId::VARCHAR ||
        NativeScanColumnType(*shape.build_get, build_container.GetIndex()).id() !=
            LogicalTypeId::VARCHAR) {
        return UnsupportedExpression(*shape.join,
                                     "persistent native revenue join column types are not canonical");
    }

    if (shape.join->join_type != JoinType::INNER ||
        shape.join->conditions.size() != 1 || shape.join->predicate ||
        shape.join->conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        !IsPersistentJoinColumn(*shape.join->conditions[0].left, shape,
                                PersistentJoinSide::PROBE,
                                probe_partkey.GetIndex()) ||
        !IsPersistentJoinColumn(*shape.join->conditions[0].right, shape,
                                PersistentJoinSide::BUILD,
                                build_partkey.GetIndex())) {
        return UnsupportedExpression(*shape.join,
                                     "persistent native revenue join requires direct partkey equality");
    }
    if (!ValidatePersistentProbeFilters(shape, probe_shipmode.GetIndex(),
                                        probe_shipinstruct.GetIndex(), error)) {
        return UnsupportedExpression(*shape.probe_source, error);
    }

    const auto &post_expression = *shape.post_join_filter->expressions[0];
    if (post_expression.GetExpressionClass() !=
        ExpressionClass::BOUND_CONJUNCTION) {
        return UnsupportedExpression(*shape.post_join_filter,
                                     "persistent joined predicate must be a three-branch OR");
    }
    auto &post_or = post_expression.Cast<BoundConjunctionExpression>();
    if (post_or.GetExpressionType() != ExpressionType::CONJUNCTION_OR ||
        post_or.children.size() != 3) {
        return UnsupportedExpression(*shape.post_join_filter,
                                     "persistent joined predicate must contain exactly three OR branches");
    }
    const vector<PersistentRevenueBranch> expected_branches = {
        {"Brand#12", {"SM CASE", "SM BOX", "SM PACK", "SM PKG"},
         1, 11, 5, true},
        {"Brand#23", {"MED BAG", "MED BOX", "MED PKG", "MED PACK"},
         10, 20, 10, false},
        {"Brand#34", {"LG CASE", "LG BOX", "LG PACK", "LG PKG"},
         20, 30, 15, false},
    };
    vector<bool> matched(expected_branches.size(), false);
    vector<bool> quantity_lower_present(expected_branches.size(), false);
    vector<bool> size_lower_present(expected_branches.size(), false);
    for (auto &branch_expression : post_or.children) {
        idx_t match_count = 0;
        idx_t match_index = 0;
        bool matched_quantity_lower = false;
        bool matched_size_lower = false;
        for (idx_t expected_index = 0;
             expected_index < expected_branches.size(); ++expected_index) {
            string branch_error;
            bool candidate_quantity_lower = false;
            bool candidate_size_lower = false;
            if (TryParsePersistentRevenueBranch(
                    *branch_expression, shape, probe_quantity.GetIndex(),
                    build_brand.GetIndex(), build_container.GetIndex(),
                    build_size.GetIndex(), expected_branches[expected_index],
                    candidate_quantity_lower, candidate_size_lower,
                    branch_error)) {
                match_count++;
                match_index = expected_index;
                matched_quantity_lower = candidate_quantity_lower;
                matched_size_lower = candidate_size_lower;
            }
        }
        if (match_count != 1 || matched[match_index]) {
            return UnsupportedExpression(*shape.post_join_filter,
                                         "persistent joined predicate branch constants are not canonical");
        }
        matched[match_index] = true;
        quantity_lower_present[match_index] = matched_quantity_lower;
        size_lower_present[match_index] = matched_size_lower;
    }
    if (std::find(matched.begin(), matched.end(), false) != matched.end()) {
        return UnsupportedExpression(*shape.post_join_filter,
                                     "persistent joined predicate is missing a canonical branch");
    }

    if (!shape.aggregate->groups.empty() ||
        shape.aggregate->expressions.size() != 1 ||
        shape.aggregate->expressions[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE ||
        shape.projection->expressions.size() != 1 ||
        shape.projection->types.size() != 1) {
        return UnsupportedExpression(*shape.aggregate,
                                     "persistent native revenue join requires one projected ungrouped aggregate");
    }
    auto &aggregate =
        shape.aggregate->expressions[0]->Cast<BoundAggregateExpression>();
    auto &projected_expression = *shape.projection->expressions[0];
    if (projected_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        projected_expression.return_type != aggregate.return_type ||
        shape.projection->types[0] != aggregate.return_type ||
        root.types.size() != 1 || root.types[0] != aggregate.return_type) {
        return UnsupportedExpression(
            *shape.projection,
            "persistent native revenue projection must be an exact uncast aggregate reference");
    }
    auto &projected_reference =
        projected_expression.Cast<BoundColumnRefExpression>();
    if (projected_reference.depth != 0 ||
        projected_reference.binding.table_index !=
            shape.aggregate->aggregate_index ||
        projected_reference.binding.column_index != 0) {
        return UnsupportedExpression(
            *shape.projection,
            "persistent native revenue projection must reference the exact aggregate output");
    }
    NativeDecimalAffineProductSumSpec aggregate_spec;
    if (!ParsePersistentRevenueAggregate(
            aggregate, shape, probe_extendedprice.GetIndex(),
            probe_discount.GetIndex(), aggregate_spec, error)) {
        return UnsupportedExpression(*shape.aggregate, error);
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind =
        NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE;
    native_plan->types = root.types;
    native_plan->runtime_input_count = NativeScanColumnCount(*shape.probe_get);
    native_plan->join = make_uniq<NativeJoinSpec>();
    native_plan->join->kind = NativeJoinKind::INNER;
    native_plan->join->strategy = NativeJoinStrategy::PERSISTENT;
    native_plan->join->build_scan = CopyNativeJoinScan(*shape.build_get);
    native_plan->join->probe_scan = CopyNativeJoinScan(*shape.probe_get);
    native_plan->join->build_key_sources = {build_partkey.GetIndex()};
    native_plan->join->probe_key_sources = {probe_partkey.GetIndex()};
    native_plan->join->build_payload_sources = {
        build_brand.GetIndex(), build_container.GetIndex(), build_size.GetIndex()};
    native_plan->join->probe_payload_sources = {
        probe_quantity.GetIndex(), probe_extendedprice.GetIndex(),
        probe_discount.GetIndex(), probe_shipmode.GetIndex(),
        probe_shipinstruct.GetIndex()};
    native_plan->join->key_scalar_types = {TQEX_HASH_JOIN_SCALAR_INT64};
    native_plan->join->initial_build_capacity = 262144;
    native_plan->join->max_build_rows = 4000000;

    AddJoinedStringEquality(*native_plan, 3, "AIR");
    AddJoinedStringEquality(*native_plan, 3, "AIR REG");
    AddJoinedStringEquality(*native_plan, 4, "DELIVER IN PERSON");
    for (auto &branch : expected_branches) {
        AddJoinedStringEquality(*native_plan, 5, branch.brand);
        for (auto &container : branch.containers) {
            AddJoinedStringEquality(*native_plan, 6, container);
        }
    }
    int64_t quantity_scale_one = 1;
    const auto &quantity_type =
        NativeScanColumnType(*shape.probe_get, probe_quantity.GetIndex());
    for (idx_t scale = 0; scale < DecimalType::GetScale(quantity_type); ++scale) {
        quantity_scale_one *= 10;
    }
    BuildPersistentRevenuePredicateProgram(
        *native_plan, quantity_scale_one, quantity_lower_present,
        size_lower_present);
    native_plan->joined_decimal_aggregates.push_back(std::move(aggregate_spec));
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    NativePlanCandidate result;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "canonical filtered part/lineitem revenue join lowered to persistent native specs",
        "PROJECTION/AGGREGATE/FILTER/JOIN");
    return result;
}

NativePlanCandidate LowerJoinUngroupedAggregate(const LogicalOperator &root) {
    auto &aggregate = root.children[0]->Cast<LogicalAggregate>();
    if (aggregate.children.size() == 1 &&
        aggregate.children[0]->type ==
            LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return LowerPromoRevenueJoinAggregate(root);
    }
    return LowerPersistentFilteredRevenueJoinAggregate(root);
}

NativePlanCandidate LowerUngroupedAggregateScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    auto &aggregate_op = root.children[0]->Cast<LogicalAggregate>();
    if (!aggregate_op.groups.empty() || aggregate_op.expressions.empty() ||
        root.expressions.empty() || aggregate_op.children.size() != 1) {
        return Unsupported(aggregate_op,
                           "native aggregate scan requires ungrouped aggregates over one table scan");
    }
    LogicalProjection *input_projection = nullptr;
    LogicalGet *get_ptr = nullptr;
    if (aggregate_op.children[0]->type == LogicalOperatorType::LOGICAL_GET) {
        get_ptr = &aggregate_op.children[0]->Cast<LogicalGet>();
    } else if (aggregate_op.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               aggregate_op.children[0]->children.size() == 1 &&
               aggregate_op.children[0]->children[0]->type == LogicalOperatorType::LOGICAL_GET) {
        input_projection = &aggregate_op.children[0]->Cast<LogicalProjection>();
        get_ptr = &input_projection->children[0]->Cast<LogicalGet>();
    } else {
        return Unsupported(*aggregate_op.children[0],
                           "native aggregate input must be a scan or numeric projection over a scan");
    }
    if (root.types.size() != root.expressions.size()) {
        return Unsupported(root, "native aggregate output type arity differs from projection arity");
    }
    vector<idx_t> output_indices;
    output_indices.reserve(root.expressions.size());
    for (idx_t output_index = 0; output_index < root.expressions.size(); output_index++) {
        auto &output = *root.expressions[output_index];
        if (output.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(root, "native aggregate output is not an identity reference",
                                         "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        auto &reference = output.Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 || reference.binding.table_index != aggregate_op.aggregate_index ||
            reference.binding.column_index >= aggregate_op.expressions.size()) {
            return UnsupportedExpression(root, "native aggregate output reference is outside the aggregate",
                                         "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        output_indices.push_back(reference.binding.column_index);
    }

    auto &get = *get_ptr;
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data || get.dynamic_filters ||
        get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        return Unsupported(get,
                           "native aggregate scan requires a base-table sequential scan without dynamic filters or sampling");
    }
    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::UNGROUPED_AGGREGATE_SCAN;
    native_plan->types = root.types;
    native_plan->scan = std::move(scan);
    native_plan->aggregate_output_indices = std::move(output_indices);
    native_plan->runtime_input_count = native_plan->scan->output_types.size();
    if (input_projection) {
        native_plan->expression_outputs.reserve(input_projection->expressions.size());
        native_plan->expression_output_indices.reserve(input_projection->expressions.size());
        for (idx_t expression_index = 0; expression_index < input_projection->expressions.size();
             expression_index++) {
            const auto instruction_offset = native_plan->expression_instructions.size();
            string expression_error;
            if (!AppendExpressionInstructions(*input_projection->expressions[expression_index], get,
                                              *native_plan, expression_error)) {
                return UnsupportedExpression(
                    *input_projection, expression_error,
                    "AGGREGATE/PROJECTION/expression[" + std::to_string(expression_index) + "]");
            }
            int32_t expression_type;
            int32_t batch_type;
            if (!TryMapExpressionScalarType(input_projection->expressions[expression_index]->return_type,
                                            expression_type, batch_type)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::UNSUPPORTED_TYPE,
                    "native projection output type is not implemented",
                    "AGGREGATE/PROJECTION/expression[" + std::to_string(expression_index) + "]");
                return result;
            }
            tqex_expression_output_spec output {};
            output.instruction_offset = NumericCast<int64_t>(instruction_offset);
            output.instruction_count = NumericCast<int64_t>(
                native_plan->expression_instructions.size() - instruction_offset);
            output.result_type = expression_type;
            native_plan->expression_outputs.push_back(output);
            native_plan->expression_output_indices.push_back(native_plan->runtime_input_count++);
        }
    }
    native_plan->aggregates.reserve(aggregate_op.expressions.size());
    for (idx_t aggregate_index = 0; aggregate_index < aggregate_op.expressions.size(); aggregate_index++) {
        auto &expression = *aggregate_op.expressions[aggregate_index];
        if (expression.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return UnsupportedExpression(aggregate_op, "aggregate expression is not bound",
                                         "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]");
        }
        auto &aggregate = expression.Cast<BoundAggregateExpression>();
        if (aggregate.filter || aggregate.order_bys) {
            return UnsupportedExpression(
                aggregate_op, "filtered and ordered aggregates are not implemented",
                "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]");
        }

        NativeAggregateSpec spec;
        spec.backend_spec.input_index = -1;
        spec.backend_spec.scalar_type = TQEX_AGGREGATE_SCALAR_INT32;
        spec.result_type = expression.return_type;
        if (aggregate.IsDistinct() && StringUtil::CIEquals(aggregate.function.name, "count") &&
            aggregate.children.size() == 1) {
            spec.backend_spec.kind = TQEX_AGGREGATE_KIND_COUNT_DISTINCT;
        } else if (aggregate.IsDistinct() || !TryMapAggregateKind(aggregate, spec.backend_spec.kind)) {
            return UnsupportedExpression(
                aggregate_op, "aggregate function is not implemented: " + aggregate.function.name,
                "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]");
        }
        if (spec.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            spec.input_type = LogicalType::INVALID;
            native_plan->aggregates.push_back(std::move(spec));
            continue;
        }

        auto &input = *aggregate.children[0];
        if (input.return_type.id() == LogicalTypeId::DECIMAL) {
            string decimal_error;
            if (TryLowerDecimalProductSum(aggregate, get, spec, decimal_error)) {
                native_plan->aggregates.push_back(std::move(spec));
                continue;
            }
            if (!decimal_error.empty()) {
                return UnsupportedExpression(
                    aggregate_op, decimal_error,
                    "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]/input");
            }
        }
        if (input.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            const auto instruction_offset = native_plan->expression_instructions.size();
            string expression_error;
            if (!AppendExpressionInstructions(input, get, *native_plan, expression_error)) {
                return UnsupportedExpression(
                    aggregate_op, expression_error,
                    "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]/input");
            }
            int32_t expression_type;
            int32_t batch_type;
            if (!TryMapExpressionScalarType(input.return_type, expression_type, batch_type)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::UNSUPPORTED_TYPE,
                    "aggregate expression input type is not implemented: " + input.return_type.ToString(),
                    "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]/input");
                return result;
            }
            tqex_expression_output_spec output {};
            output.instruction_offset = NumericCast<int64_t>(instruction_offset);
            output.instruction_count = NumericCast<int64_t>(
                native_plan->expression_instructions.size() - instruction_offset);
            output.result_type = expression_type;
            native_plan->expression_outputs.push_back(output);
            const auto runtime_index = native_plan->runtime_input_count++;
            native_plan->expression_output_indices.push_back(runtime_index);
            spec.backend_spec.input_index = NumericCast<int32_t>(runtime_index);
            spec.input_type = input.return_type;
        } else {
            auto &column = input.Cast<BoundColumnRefExpression>();
            if (column.depth != 0) {
                return UnsupportedExpression(
                    aggregate_op, "aggregate input binding is outside the scan output",
                    "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]/input");
            }
            if (column.binding.table_index == get.table_index &&
                column.binding.column_index < NativeScanColumnCount(get)) {
                spec.backend_spec.input_index = NumericCast<int32_t>(column.binding.column_index);
                spec.input_type = NativeScanColumnType(get, column.binding.column_index);
            } else if (input_projection && column.binding.table_index == input_projection->table_index &&
                       column.binding.column_index < input_projection->expressions.size()) {
                spec.backend_spec.input_index = NumericCast<int32_t>(
                    native_plan->expression_output_indices[column.binding.column_index]);
                spec.input_type = input_projection->expressions[column.binding.column_index]->return_type;
            } else {
                return UnsupportedExpression(
                    aggregate_op, "aggregate input binding is outside the native scan/projection",
                    "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]/input");
            }
        }
        if (spec.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT &&
            spec.input_type.id() == LogicalTypeId::VARCHAR) {
            // String distinct owns its byte-oriented resident state. The
            // fixed-width aggregate scalar type is deliberately unused.
            spec.string_distinct = true;
            spec.backend_spec.scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
        } else if (!TryMapAggregateScalarType(spec.input_type, spec.backend_spec.scalar_type)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::UNSUPPORTED_TYPE,
                "aggregate input type is not implemented: " + spec.input_type.ToString(),
                "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]/input");
            return result;
        }
        if (spec.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT &&
            !spec.string_distinct &&
            spec.backend_spec.scalar_type != TQEX_AGGREGATE_SCALAR_INT32 &&
            spec.backend_spec.scalar_type != TQEX_AGGREGATE_SCALAR_INT64) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::UNSUPPORTED_TYPE,
                "COUNT(DISTINCT) currently supports fixed-width integer inputs only",
                "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]/input");
            return result;
        }
        native_plan->aggregates.push_back(std::move(spec));
    }
    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() ||
            scan_index.GetIndex() >= native_plan->scan->output_types.size()) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "PROJECTION/AGGREGATE/GET/table_filter");
            return result;
        }
        string filter_error;
        if (native_plan->scan->output_types[scan_index.GetIndex()].id() ==
            LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          *native_plan, filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                    "PROJECTION/AGGREGATE/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(),
            native_plan->scan->output_types[scan_index.GetIndex()],
            *native_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                "PROJECTION/AGGREGATE/GET/table_filter");
            return result;
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            native_plan->filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(native_plan->filter_clauses.size() - 1);
        }
    }
    native_plan->filter_root_index = filter_root;
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                          "complete ungrouped aggregate scan lowered for native ATen execution",
                                          "PROJECTION/AGGREGATE/GET");
    return result;
}

NativePlanCandidate LowerExpressionGet(const LogicalOperator &root) {
    auto &get = root.children[0]->Cast<LogicalExpressionGet>();
    if (get.expressions.size() != 1 || root.expressions.empty()) {
        return Unsupported(get, "native foundation supports one-row expression data only");
    }
    auto &source_row = get.expressions[0];
    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::CONSTANT_ROW;
    native_plan->types = root.types;
    native_plan->values.reserve(root.expressions.size());
    for (idx_t output_index = 0; output_index < root.expressions.size(); output_index++) {
        auto &output = *root.expressions[output_index];
        if (output.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return Unsupported(root, "expression-data projection is not an identity column reference");
        }
        auto &reference = output.Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 || reference.binding.table_index != get.table_index ||
            reference.binding.column_index >= source_row.size()) {
            return Unsupported(root, "expression-data projection binding is outside the source row");
        }
        auto &source = *source_row[reference.binding.column_index];
        if (source.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return Unsupported(get, "expression-data source contains a non-constant value");
        }
        native_plan->values.push_back(source.Cast<BoundConstantExpression>().value);
    }
    NativePlanCandidate result;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                          "complete one-row expression data lowered",
                                          "PROJECTION/EXPRESSION_GET");
    return result;
}

NativePlanCandidate LowerFilteredScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION || root.children.size() != 1) {
        return Unsupported(root, "native filtered scan requires a projection over one scan");
    }

    auto *get_node = root.children[0].get();
    if (get_node->type != LogicalOperatorType::LOGICAL_GET) {
        return Unsupported(*get_node, "native filtered scan requires a sequential scan child");
    }
    auto &get = get_node->Cast<LogicalGet>();
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        return Unsupported(get,
                           "native filtered scan requires a base-table sequential scan without dynamic filters or sampling");
    }
    if (get.table_filters.filters.empty()) {
        return Unsupported(get, "native filtered scan requires pushed filters");
    }
    if (root.types.size() != root.expressions.size()) {
        return Unsupported(root, "native filtered scan output arity differs from its projection");
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::FILTERED_SCAN;
    native_plan->types = root.types;
    native_plan->runtime_input_count = NativeScanColumnCount(get);
    native_plan->filtered_output_sources.reserve(root.expressions.size());

    for (idx_t output_index = 0; output_index < root.expressions.size(); output_index++) {
        auto &output = *root.expressions[output_index];
        if (output.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(root,
                                         "native filtered scan output is not a direct scan column reference",
                                         "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        auto &reference = output.Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 || reference.binding.table_index != get.table_index ||
            reference.binding.column_index >= NativeScanColumnCount(get)) {
            return UnsupportedExpression(root,
                                         "native filtered scan output reference is outside the scan",
                                         "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        const auto scan_index = reference.binding.column_index;
        if (root.types[output_index] != NativeScanColumnType(get, scan_index)) {
            return UnsupportedExpression(root,
                                         "native filtered scan output type does not match the scan column",
                                         "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        native_plan->filtered_output_sources.push_back(scan_index);
    }

    NativePlan filtered_filter_plan;
    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "PROJECTION/GET/table_filter");
            return result;
        }
        string filter_error;
        if (NativeScanColumnType(get, scan_index.GetIndex()).id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          filtered_filter_plan, filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                    "PROJECTION/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(),
            NativeScanColumnType(get, scan_index.GetIndex()), filtered_filter_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                "PROJECTION/GET/table_filter");
            return result;
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            filtered_filter_plan.filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(filtered_filter_plan.filter_clauses.size() - 1);
        }
    }
    filtered_filter_plan.filter_root_index = filter_root;

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    native_plan->scan = std::move(scan);
    native_plan->filter_clauses = std::move(filtered_filter_plan.filter_clauses);
    native_plan->filter_input_indices = std::move(filtered_filter_plan.filter_input_indices);
    native_plan->filter_input_scalar_types =
        std::move(filtered_filter_plan.filter_input_scalar_types);
    native_plan->filter_root_index = filtered_filter_plan.filter_root_index;
    native_plan->string_filters = std::move(filtered_filter_plan.string_filters);
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                          "complete filtered scan lowered for native ATen execution",
                                          "PROJECTION/GET");
    return result;
}

struct OrderedFilteredScanShape {
    const LogicalProjection *outer_projection = nullptr;
    const vector<BoundOrderByNode> *orders = nullptr;
    const LogicalProjection *order_projection = nullptr;
    const LogicalGet *get = nullptr;
    int64_t limit = -1;
    int64_t offset = 0;
    bool has_limit_wrapper = false;
    int64_t limit_wrapper_limit = -1;
    int64_t limit_wrapper_offset = 0;
};

bool TryParseOrderedFilteredScanShape(const LogicalOperator &root, OrderedFilteredScanShape &shape,
                                      string &error) {
    const LogicalOperator *current = &root;

    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native ordered filtered scan requires a unary projection root";
            return false;
        }
        shape.outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }

    if (current->type == LogicalOperatorType::LOGICAL_LIMIT) {
        if (current->children.size() != 1) {
            error = "native ordered filtered scan requires a unary limit wrapper";
            return false;
        }
        auto &limit = current->Cast<LogicalLimit>();
        if (!TryExtractConstantLimit(limit.limit_val, shape.limit, error, "LIMIT")) {
            return false;
        }
        if (limit.offset_val.Type() == LimitNodeType::UNSET) {
            shape.offset = 0;
        } else if (!TryExtractConstantLimit(limit.offset_val, shape.offset, error, "OFFSET")) {
            return false;
        }
        shape.limit_wrapper_limit = shape.limit;
        shape.limit_wrapper_offset = shape.offset;
        shape.has_limit_wrapper = true;
        current = current->children[0].get();
    }

    if (current->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        if (current->children.size() != 1) {
            error = "native ordered filtered scan requires an ORDER BY root or child";
            return false;
        }
        shape.orders = &current->Cast<LogicalOrder>().orders;
    } else if (current->type == LogicalOperatorType::LOGICAL_TOP_N) {
        if (current->children.size() != 1) {
            error = "native ordered filtered scan requires a unary top-n node";
            return false;
        }
        auto &top_n = current->Cast<LogicalTopN>();
        shape.orders = &top_n.orders;
        if (shape.has_limit_wrapper &&
            (shape.limit_wrapper_limit != NumericCast<int64_t>(top_n.limit) ||
             shape.limit_wrapper_offset != NumericCast<int64_t>(top_n.offset))) {
            error = "native ordered filtered scan limit wrapper must match TOP N";
            return false;
        }
        shape.limit = NumericCast<int64_t>(top_n.limit);
        shape.offset = NumericCast<int64_t>(top_n.offset);
    } else {
        error = "native ordered filtered scan requires an ORDER BY or TOP N root";
        return false;
    }

    if (shape.limit < 0) {
        error = "native ordered filtered scan requires an explicit LIMIT";
        return false;
    }
    if (shape.offset < 0 || shape.offset > NATIVE_ORDERED_MAX_WINDOW ||
        shape.limit > NATIVE_ORDERED_MAX_WINDOW - shape.offset) {
        error = "native ordered filtered scan LIMIT plus OFFSET exceeds the 100000-row safety cap";
        return false;
    }

    if (shape.orders->empty() || shape.orders->size() > 2) {
        error = "native ordered filtered scan currently supports one or two sort keys";
        return false;
    }

    for (idx_t order_index = 0; order_index < shape.orders->size(); order_index++) {
        const auto &order_spec = (*shape.orders)[order_index];
        if (order_spec.type != OrderType::ASCENDING) {
            error = "native ordered filtered scan currently supports ORDER BY ... ASC only";
            return false;
        }
        const auto *order_expression = StripInternalIntegralWrappers(order_spec.expression.get());
        if (!order_expression || order_expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            error = "native ordered filtered scan sort key must be a column reference";
            return false;
        }
    }

    const auto *source = current->children[0].get();
    const LogicalProjection *first_projection = nullptr;
    const LogicalProjection *last_projection = nullptr;
    if (!PeelIdentityProjectionChain(source, first_projection, last_projection, error)) {
        return false;
    }
    if (!first_projection || !last_projection) {
        error = "native ordered filtered scan requires a projection chain below ORDER BY";
        return false;
    }
    if (source->type != LogicalOperatorType::LOGICAL_GET) {
        error = "native ordered filtered scan requires a sequential scan child";
        return false;
    }

    auto &get = source->Cast<LogicalGet>();
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        error = "native ordered filtered scan requires a base-table sequential scan without dynamic filters or sampling";
        return false;
    }
    shape.get = &get;
    shape.order_projection = first_projection;
    return true;
}

NativePlanCandidate LowerOrderedFilteredScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    OrderedFilteredScanShape shape;
    string error;
    if (!TryParseOrderedFilteredScanShape(root, shape, error)) {
        if (error == "native ordered filtered scan requires an explicit LIMIT") {
            return UnsupportedExpression(root, error, "ORDER_BY");
        }
        return Unsupported(root, error);
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::ORDERED_FILTERED_SCAN;
    native_plan->types = root.types;
    native_plan->runtime_input_count = NativeScanColumnCount(*shape.get);
    native_plan->ordered_limit = shape.limit;
    native_plan->ordered_offset = shape.offset;
    native_plan->ordered_limit_from_wrapper = shape.has_limit_wrapper;

    if (shape.outer_projection) {
        const auto &projected_bindings =
            const_cast<LogicalOperator &>(*shape.outer_projection->children[0]).GetColumnBindings();
        native_plan->ordered_output_sources.reserve(shape.outer_projection->expressions.size());
        for (idx_t output_index = 0; output_index < shape.outer_projection->expressions.size();
             output_index++) {
            auto &output = *shape.outer_projection->expressions[output_index];
            const auto *output_expression = StripInternalIntegralWrappers(&output);
            if (!output_expression ||
                output_expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                return UnsupportedExpression(root,
                                             "native ordered filtered scan output is not an identity reference",
                                             "PROJECTION/expression[" + std::to_string(output_index) + "]");
            }
            auto &reference = output_expression->Cast<BoundColumnRefExpression>();
            if (reference.depth != 0 || reference.binding.column_index >= projected_bindings.size()) {
                return UnsupportedExpression(root,
                                             "native ordered filtered scan output reference is outside the projection",
                                             "PROJECTION/expression[" + std::to_string(output_index) + "]");
            }
            const auto &expected = projected_bindings[reference.binding.column_index];
            if (reference.binding.table_index != expected.table_index ||
                reference.binding.column_index != expected.column_index) {
                return UnsupportedExpression(root,
                                             "native ordered filtered scan output reference is outside the projection",
                                             "PROJECTION/expression[" + std::to_string(output_index) + "]");
            }
            native_plan->ordered_output_sources.push_back(reference.binding.column_index);
        }
    } else {
        native_plan->ordered_output_sources.reserve(native_plan->types.size());
        for (idx_t output_index = 0; output_index < native_plan->types.size(); output_index++) {
            native_plan->ordered_output_sources.push_back(output_index);
        }
    }

    native_plan->ordered_sort_keys.reserve(shape.orders->size());
    for (idx_t order_index = 0; order_index < shape.orders->size(); order_index++) {
        const auto &order_spec = (*shape.orders)[order_index];
        const auto *order_expression = StripInternalIntegralWrappers(order_spec.expression.get());
        auto &reference = order_expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 ||
            reference.binding.table_index != shape.order_projection->table_index ||
            reference.binding.column_index >= NativeScanColumnCount(*shape.get)) {
            return UnsupportedExpression(
                root, "native ordered filtered scan sort key is outside the projection",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        NativeOrderedSortKeySpec key_spec;
        key_spec.source_index = reference.binding.column_index;
        key_spec.type = NativeScanColumnType(*shape.get, key_spec.source_index);
        key_spec.order_type = order_spec.type == OrderType::DESCENDING ? 1 : 0;
        key_spec.null_order = order_spec.null_order == OrderByNullType::NULLS_FIRST ? 1 : 0;
        native_plan->ordered_sort_keys.push_back(std::move(key_spec));
    }

    int32_t filter_root = -1;
    for (auto &entry : shape.get->table_filters.filters) {
        auto scan_index = FindScanColumn(*shape.get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(*shape.get)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "ORDER_BY/PROJECTION/GET/table_filter");
            return result;
        }
        const auto &column_type = NativeScanColumnType(*shape.get, scan_index.GetIndex());
        string filter_error;
        if (column_type.id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          *native_plan, filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                    "ORDER_BY/PROJECTION/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(*entry.second, scan_index.GetIndex(),
                                             column_type, *native_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                "ORDER_BY/PROJECTION/GET/table_filter");
            return result;
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            native_plan->filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(native_plan->filter_clauses.size() - 1);
        }
    }
    native_plan->filter_root_index = filter_root;

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = shape.get->function;
    scan->bind_data = shape.get->bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(*shape.get);
    scan->column_ids = shape.get->GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    native_plan->scan = std::move(scan);
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "ordered filtered scan is wired to the native executor",
        "ORDER_BY/PROJECTION/GET");
    return result;
}

const Expression *StripLateMaterializationWrapper(const Expression *expression) {
    while (expression && expression->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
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

bool SameLateMaterializedColumn(const ColumnIndex &left, const ColumnIndex &right) {
    if (left.GetPrimaryIndex() != right.GetPrimaryIndex() ||
        left.ChildIndexCount() != right.ChildIndexCount()) {
        return false;
    }
    for (idx_t child = 0; child < left.ChildIndexCount(); child++) {
        if (!SameLateMaterializedColumn(left.GetChildIndex(child),
                                        right.GetChildIndex(child))) {
            return false;
        }
    }
    return true;
}

bool ResolveLateMaterializedScanColumn(
    const Expression &source_expression,
    const vector<const LogicalProjection *> &projections,
    const LogicalGet &get, idx_t &scan_index, string &error) {
    const Expression *expression = &source_expression;
    for (idx_t depth = 0; depth <= projections.size(); depth++) {
        expression = StripLateMaterializationWrapper(expression);
        if (!expression ||
            expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            error = "late-materialized expression is not a direct column reference";
            return false;
        }
        auto &reference = expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0) {
            error = "late-materialized expression has a correlated column reference";
            return false;
        }
        if (reference.binding.table_index == get.table_index) {
            if (reference.binding.column_index >= NativeScanColumnCount(get)) {
                error = "late-materialized scan binding is out of range";
                return false;
            }
            scan_index = reference.binding.column_index;
            return true;
        }

        const LogicalProjection *projection = nullptr;
        for (auto candidate : projections) {
            if (candidate->table_index == reference.binding.table_index) {
                projection = candidate;
                break;
            }
        }
        if (!projection || reference.binding.column_index >= projection->expressions.size()) {
            error = "late-materialized column binding does not resolve through its projection chain";
            return false;
        }
        expression = projection->expressions[reference.binding.column_index].get();
    }
    error = "late-materialized projection chain contains a binding cycle";
    return false;
}

bool LooksLikeLateMaterializedOrderedScan(const LogicalOperator &root) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        return false;
    }
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return false;
    }
    auto &join = current->Cast<LogicalComparisonJoin>();
    return join.join_type == JoinType::SEMI && join.children.size() == 2 &&
           join.children[1]->type == LogicalOperatorType::LOGICAL_TOP_N;
}

NativePlanCandidate LowerLateMaterializedOrderedScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    const LogicalProjection *output_projection = nullptr;
    const LogicalOperator *order_source = &root;
    if (order_source->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        output_projection = &order_source->Cast<LogicalProjection>();
        order_source = order_source->children[0].get();
    }
    auto &outer_order = order_source->Cast<LogicalOrder>();
    vector<const LogicalProjection *> left_projections;
    const LogicalOperator *left_source = outer_order.children[0].get();
    while (left_source->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (left_source->children.size() != 1) {
            return Unsupported(*left_source,
                               "native late-materialized projection must be unary");
        }
        left_projections.push_back(&left_source->Cast<LogicalProjection>());
        left_source = left_source->children[0].get();
    }
    if (left_projections.empty() ||
        left_source->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return Unsupported(root,
                           "native late-materialized ordered scan shape is not canonical");
    }
    if (!output_projection) {
        output_projection = left_projections.front();
    }
    auto &join = left_source->Cast<LogicalComparisonJoin>();
    if (outer_order.orders.size() != 1 ||
        outer_order.orders[0].type != OrderType::ASCENDING ||
        join.join_type != JoinType::SEMI || join.conditions.size() != 1 ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.children.size() != 2 ||
        join.children[0]->type != LogicalOperatorType::LOGICAL_GET ||
        join.children[1]->type != LogicalOperatorType::LOGICAL_TOP_N) {
        return Unsupported(join,
                           "native late-materialized ordered scan requires a rowid SEMI join");
    }
    auto &left_get = join.children[0]->Cast<LogicalGet>();
    auto &top_n = join.children[1]->Cast<LogicalTopN>();
    if (top_n.children.size() != 1 || top_n.orders.size() != 1 ||
        top_n.orders[0].type != OrderType::ASCENDING ||
        top_n.orders[0].null_order != outer_order.orders[0].null_order ||
        top_n.limit > STANDARD_VECTOR_SIZE ||
        top_n.offset > NATIVE_ORDERED_MAX_WINDOW ||
        top_n.limit > NATIVE_ORDERED_MAX_WINDOW - top_n.offset) {
        return Unsupported(top_n,
                           "native late-materialized TOP_N exceeds the one-chunk output or safety limit");
    }

    vector<const LogicalProjection *> right_projections;
    const LogicalOperator *right_source = top_n.children[0].get();
    while (right_source->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (right_source->children.size() != 1) {
            return Unsupported(*right_source,
                               "native late-materialized TOP_N projection must be unary");
        }
        right_projections.push_back(&right_source->Cast<LogicalProjection>());
        right_source = right_source->children[0].get();
    }
    if (right_projections.empty() || right_source->type != LogicalOperatorType::LOGICAL_GET) {
        return Unsupported(top_n,
                           "native late-materialized TOP_N requires a projection over one scan");
    }
    auto &right_get = right_source->Cast<LogicalGet>();
    auto left_table = left_get.GetTable();
    auto right_table = right_get.GetTable();
    if (!left_table || !right_table || left_table.get() != right_table.get() ||
        !left_table->IsDuckTable() || left_get.function.name != "seq_scan" ||
        right_get.function.name != "seq_scan" || !left_get.function.function ||
        !right_get.function.function || !left_get.bind_data || !right_get.bind_data ||
        left_get.extra_info.sample_options || right_get.extra_info.sample_options ||
        !left_get.extra_info.file_filters.empty() ||
        !right_get.extra_info.file_filters.empty() ||
        !left_get.table_filters.filters.empty()) {
        return Unsupported(join,
                           "native late materialization requires two unmodified scans of one DuckDB table");
    }

    auto find_rowid = [](const LogicalGet &get) {
        for (idx_t index = 0; index < get.GetColumnIds().size(); index++) {
            if (get.GetColumnIds()[index].IsRowIdColumn()) {
                return optional_idx(index);
            }
        }
        return optional_idx();
    };
    const auto left_rowid = find_rowid(left_get);
    const auto right_rowid = find_rowid(right_get);
    if (!left_rowid.IsValid() || !right_rowid.IsValid()) {
        return Unsupported(join,
                           "native late-materialized scans must expose rowid");
    }

    string error;
    idx_t joined_left = 0;
    idx_t joined_right = 0;
    const vector<const LogicalProjection *> no_projections;
    if (!ResolveLateMaterializedScanColumn(*join.conditions[0].left, no_projections,
                                          left_get, joined_left, error) ||
        !ResolveLateMaterializedScanColumn(*join.conditions[0].right, right_projections,
                                          right_get, joined_right, error) ||
        joined_left != left_rowid.GetIndex() ||
        joined_right != right_rowid.GetIndex()) {
        return UnsupportedExpression(
            join, error.empty() ? "native late-materialized SEMI join must compare rowids"
                                : error,
            "PROJECTION/ORDER_BY/PROJECTION/SEMI_JOIN/condition");
    }

    idx_t left_sort_index = 0;
    idx_t right_sort_index = 0;
    if (!ResolveLateMaterializedScanColumn(*outer_order.orders[0].expression,
                                          left_projections, left_get,
                                          left_sort_index, error) ||
        !ResolveLateMaterializedScanColumn(*top_n.orders[0].expression,
                                          right_projections, right_get,
                                          right_sort_index, error) ||
        !SameLateMaterializedColumn(left_get.GetColumnIds()[left_sort_index],
                                    right_get.GetColumnIds()[right_sort_index]) ||
        NativeScanColumnType(left_get, left_sort_index) !=
            NativeScanColumnType(right_get, right_sort_index)) {
        return UnsupportedExpression(
            top_n, error.empty() ? "late-materialized outer and inner sort keys differ"
                                 : error,
            "PROJECTION/ORDER_BY/SEMI_JOIN/TOP_N/ordering[0]");
    }
    int32_t ignored_sort_scalar_type = 0;
    if (!TryMapSortScalarType(NativeScanColumnType(right_get, right_sort_index),
                              ignored_sort_scalar_type)) {
        return UnsupportedExpression(top_n,
                                     "native late-materialized sort key type is unsupported",
                                     "TOP_N/ordering[0]");
    }

    vector<bool> required_right_columns(NativeScanColumnCount(right_get), false);
    idx_t required_right_column_count = 0;
    auto require_right_column = [&](idx_t source_index) {
        if (!required_right_columns[source_index]) {
            required_right_columns[source_index] = true;
            required_right_column_count++;
        }
    };
    require_right_column(right_sort_index);
    require_right_column(right_rowid.GetIndex());
    for (auto &entry : right_get.table_filters.filters) {
        auto scan_index = FindScanColumn(right_get, entry.first);
        if (!scan_index.IsValid()) {
            return Unsupported(right_get,
                               "late-materialized filter column is outside the scan");
        }
        require_right_column(scan_index.GetIndex());
    }
    for (idx_t left = 0; left < NativeScanColumnCount(right_get); left++) {
        for (idx_t right = left + 1; right < NativeScanColumnCount(right_get); right++) {
            if (SameLateMaterializedColumn(right_get.GetColumnIds()[left],
                                           right_get.GetColumnIds()[right])) {
                return UnsupportedExpression(
                    right_get,
                    "native late-materialized narrow scan exposes a duplicate column",
                    "TOP_N/PROJECTION/GET");
            }
        }
    }
    if (required_right_column_count != NativeScanColumnCount(right_get)) {
        return UnsupportedExpression(
            right_get,
            "native late-materialized narrow scan exposes an unused column",
            "TOP_N/PROJECTION/GET");
    }

    vector<LogicalType> output_types;
    output_types.reserve(output_projection->expressions.size());
    for (auto &expression : output_projection->expressions) {
        output_types.push_back(expression->return_type);
    }
    vector<idx_t> fetch_output_sources;
    fetch_output_sources.reserve(output_projection->expressions.size());
    for (idx_t output_index = 0; output_index < output_projection->expressions.size();
         output_index++) {
        idx_t source_index = 0;
        if (!ResolveLateMaterializedScanColumn(
                *output_projection->expressions[output_index], left_projections,
                left_get, source_index, error)) {
            return UnsupportedExpression(
                root, error,
                "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        const auto &column_id = left_get.GetColumnIds()[source_index];
        if (column_id.IsVirtualColumn() ||
            left_table->GetColumn(column_id.ToLogical()).Generated() ||
            output_types[output_index] != NativeScanColumnType(left_get, source_index)) {
            return UnsupportedExpression(
                root, "late-materialized output does not match its stored base column",
                "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        fetch_output_sources.push_back(source_index);
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::ORDERED_FILTERED_SCAN;
    native_plan->types = std::move(output_types);
    native_plan->runtime_input_count = NativeScanColumnCount(right_get);
    native_plan->ordered_limit = NumericCast<int64_t>(top_n.limit);
    native_plan->ordered_offset = NumericCast<int64_t>(top_n.offset);
    native_plan->ordered_output_sources = {right_rowid.GetIndex()};
    native_plan->ordered_late_materialized = true;
    NativeOrderedSortKeySpec sort_key;
    sort_key.source_index = right_sort_index;
    sort_key.type = NativeScanColumnType(right_get, right_sort_index);
    sort_key.order_type = 0;
    sort_key.null_order =
        top_n.orders[0].null_order == OrderByNullType::NULLS_FIRST ? 1 : 0;
    native_plan->ordered_sort_keys.push_back(std::move(sort_key));

    int32_t filter_root = -1;
    for (auto &entry : right_get.table_filters.filters) {
        auto scan_index = FindScanColumn(right_get, entry.first);
        if (!scan_index.IsValid()) {
            return Unsupported(right_get,
                               "late-materialized filter column is outside the scan");
        }
        const auto &column_type = NativeScanColumnType(right_get, scan_index.GetIndex());
        string filter_error;
        if (column_type.id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          *native_plan, filter_error)) {
                return UnsupportedExpression(right_get, filter_error,
                                             "TOP_N/PROJECTION/GET/string_filter");
            }
            continue;
        }
        const auto next = AppendNativeFilter(*entry.second, scan_index.GetIndex(), column_type,
                                             *native_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            return UnsupportedExpression(right_get, filter_error,
                                         "TOP_N/PROJECTION/GET/table_filter");
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            native_plan->filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(native_plan->filter_clauses.size() - 1);
        }
    }
    native_plan->filter_root_index = filter_root;
    if (native_plan->string_filters.empty() && native_plan->filter_clauses.empty()) {
        return Unsupported(right_get,
                           "native late-materialized ordered scan requires a pushed filter");
    }

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = right_get.function;
    scan->bind_data = right_get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(right_get);
    scan->column_ids = right_get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    native_plan->scan = std::move(scan);

    auto fetch_scan = make_uniq<NativeScanSpec>();
    fetch_scan->function = left_get.function;
    fetch_scan->bind_data = left_get.bind_data->Copy();
    fetch_scan->output_types = NativeScanOutputTypes(left_get);
    fetch_scan->column_ids = left_get.GetColumnIds();
    fetch_scan->projection_ids.clear();
    fetch_scan->table_filters = make_uniq<TableFilterSet>();
    native_plan->ordered_fetch_scan = std::move(fetch_scan);
    native_plan->ordered_fetch_output_sources = std::move(fetch_output_sources);
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "late-materialized rowid TOP_N uses resident ATen and selected-row storage fetch",
        "PROJECTION/ORDER_BY/PROJECTION/SEMI_JOIN/TOP_N/GET");
    return result;
}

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

bool IsStageCorrelatedMinTopNCandidate(const LogicalOperator &root) {
    StageCorrelatedMinTopNShape shape;
    string error;
    return TryParseStageCorrelatedMinTopNShape(root, shape, error);
}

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
                               1024ULL * 1024ULL,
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
            build_payload, 1024, 10ULL * 1024ULL * 1024ULL);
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
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    const auto row_stage = next_stage++;
    nodes.emplace_back(
        row_stage, NativeStageKind::ROW_TOP_N,
        vector<NativeStageId> {equality_stage},
        vector<NativeStateId> {}, row_inputs, public_slots, 0);

    NativeStageGraphBudget budget(
        64, 256, 32, 2ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 100,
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

struct StageScalarHavingSumShape {
    const LogicalProjection *outer_projection = nullptr;
    const LogicalOrder *order = nullptr;
    const LogicalComparisonJoin *scalar_join = nullptr;
    StageMultiJoinRevenueShape grouped;
    StageMultiJoinRevenueShape scalar;
};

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

} // namespace

NativePlanCandidate LowerTqexPlan(const LogicalOperator &plan) {
    if (plan.type == LogicalOperatorType::LOGICAL_PREPARE && plan.children.size() == 1) {
        auto result = LowerTqexPlan(*plan.children[0]);
        if (!result.decision.plan_path.empty()) {
            result.decision.plan_path = "PREPARE/" + result.decision.plan_path;
        }
        return result;
    }
    NativePlanCandidate result;
    if (plan.type == LogicalOperatorType::LOGICAL_EMPTY_RESULT) {
        auto native_plan = make_uniq<NativePlan>();
        native_plan->kind = NativePlanKind::EMPTY_RESULT;
        native_plan->types = plan.types;
        result.plan = std::move(native_plan);
        result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                              "complete empty-result plan lowered",
                                              LogicalOperatorToString(plan.type));
        return result;
    }

    if (LooksLikeLateMaterializedOrderedScan(plan)) {
        return LowerLateMaterializedOrderedScan(plan);
    }

    if (LooksLikeStageScalarHavingSum(plan)) {
        return LowerStageScalarHavingSum(plan);
    }

    OrderedFilteredScanShape ordered_shape;
    string ordered_shape_error;
    if (TryParseOrderedFilteredScanShape(plan, ordered_shape, ordered_shape_error)) {
        return LowerOrderedFilteredScan(plan);
    }

    if (IsStageCorrelatedMinTopNCandidate(plan)) {
        return LowerStageCorrelatedMinTopN(plan);
    }

    if (IsStageCountryAntiAvgCandidate(plan)) {
        return LowerStageCountryAntiAvg(plan);
    }

    if (IsStageCorrelatedAvgCandidate(plan)) {
        return LowerStageCorrelatedAvg(plan);
    }

    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        plan.children[0]->children.size() == 1 &&
        plan.children[0]->children[0]->type ==
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return LowerLinearAggregateScan(plan);
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION &&
        plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_LIMIT &&
        plan.children[0]->children.size() == 1) {
        const LogicalOperator *limit_source =
            plan.children[0]->children[0].get();
        while (limit_source->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               limit_source->children.size() == 1) {
            limit_source = limit_source->children[0].get();
        }
        if (limit_source->type ==
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
            return LowerGroupedUnorderedLimitScan(plan);
        }
    }
    auto is_grouped_aggregate_candidate = [](const LogicalOperator &candidate) {
        const LogicalOperator *current = &candidate;
        if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            if (current->children.size() != 1) {
                return false;
            }
            current = current->children[0].get();
        }
        if ((current->type != LogicalOperatorType::LOGICAL_ORDER_BY &&
             current->type != LogicalOperatorType::LOGICAL_TOP_N) ||
            current->children.size() != 1) {
            return false;
        }
        const auto *aggregate_source = current->children[0].get();
        while (aggregate_source->type ==
                   LogicalOperatorType::LOGICAL_PROJECTION &&
               aggregate_source->children.size() == 1) {
            aggregate_source = aggregate_source->children[0].get();
        }
        if (aggregate_source->type == LogicalOperatorType::LOGICAL_FILTER &&
            aggregate_source->children.size() == 1) {
            aggregate_source = aggregate_source->children[0].get();
        }
        while (aggregate_source->type ==
                   LogicalOperatorType::LOGICAL_PROJECTION &&
               aggregate_source->children.size() == 1) {
            aggregate_source = aggregate_source->children[0].get();
        }
        return aggregate_source->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    };

    if (is_grouped_aggregate_candidate(plan)) {
        if (plan.type == LogicalOperatorType::LOGICAL_TOP_N) {
            if (IsStageGroupedSemiTopNCandidate(plan)) {
                return LowerStageGroupedSemiTopN(plan);
            }
            if (IsStageSevenKeyRevenueCandidate(plan)) {
                return LowerStageSevenKeyRevenueTopN(plan);
            }
            if (IsStageRevenueTopNCandidate(plan)) {
                return LowerStageRevenueTopN(plan);
            }
            return LowerGroupedTopNScan(plan);
        }
        return LowerGroupedAggregateScan(plan);
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION &&
        plan.children.size() == 1 &&
        plan.children[0]->type ==
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
        plan.children[0]->children.size() == 1) {
        const LogicalOperator *join_source =
            plan.children[0]->children[0].get();
        while (join_source->type == LogicalOperatorType::LOGICAL_FILTER &&
               join_source->children.size() == 1) {
            join_source = join_source->children[0].get();
        }
        if (join_source->type ==
            LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
            return LowerJoinUngroupedAggregate(plan);
        }
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return LowerUngroupedAggregateScan(plan);
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_GET) {
        return LowerFilteredScan(plan);
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_EXPRESSION_GET) {
        return LowerExpressionGet(plan);
    }

    if (ordered_shape_error == "native ordered filtered scan requires an explicit LIMIT") {
        return UnsupportedExpression(plan, ordered_shape_error, "ORDER_BY");
    }

    if (plan.type != LogicalOperatorType::LOGICAL_PROJECTION || plan.children.size() != 1 ||
        plan.children[0]->type != LogicalOperatorType::LOGICAL_DUMMY_SCAN) {
        return Unsupported(plan, "native foundation currently supports only constant projection and empty result");
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::CONSTANT_ROW;
    native_plan->types = plan.types;
    native_plan->values.reserve(plan.expressions.size());
    for (idx_t expression_index = 0; expression_index < plan.expressions.size(); expression_index++) {
        auto &expression = *plan.expressions[expression_index];
        if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            result.decision = TqexSupportDecision(false, TqexSupportCode::UNSUPPORTED_EXPRESSION,
                                                  "constant projection contains a non-constant expression",
                                                  LogicalOperatorToString(plan.type) + "/expression[" +
                                                      std::to_string(expression_index) + "]");
            return result;
        }
        native_plan->values.push_back(expression.Cast<BoundConstantExpression>().value);
    }
    if (native_plan->types.size() != native_plan->values.size()) {
        result.decision = TqexSupportDecision(false, TqexSupportCode::UNSUPPORTED_TYPE,
                                              "constant projection type/value arity differs",
                                              LogicalOperatorToString(plan.type));
        return result;
    }
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                          "complete constant projection lowered",
                                          LogicalOperatorToString(plan.type));
    return result;
}

NativeAggregateBackendRequirements BackendRequirementsForPlan(const NativePlan &plan) {
    NativeAggregateBackendRequirements requirements;
    requirements.standard_aggregate =
        plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN;
    requirements.grouped_aggregate =
        plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN;
    for (auto &aggregate : plan.grouped_aggregates) {
        requirements.grouped_string_min =
            requirements.grouped_string_min || aggregate.string_min;
    }
    const bool composite_group_key =
        plan.requires_group_key_encoding && plan.grouped_keys.size() > 1;
    requirements.group_key =
        plan.requires_group_key_encoding && !composite_group_key;
    requirements.string_group_key =
        requirements.group_key &&
        plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR;
    requirements.composite_group_key = composite_group_key;
    requirements.linear_aggregate =
        plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN;
    requirements.sort = plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN ||
                        plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN ||
                        plan.kind == NativePlanKind::STAGE_GRAPH;
    requirements.batch_selection_export = plan.kind == NativePlanKind::FILTERED_SCAN ||
                                          plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN;
    requirements.hash_join_batch_project =
        plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE;
    requirements.persistent_hash_join =
        plan.kind ==
            NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE ||
        plan.kind == NativePlanKind::STAGE_GRAPH;
    requirements.string_append_bool =
        (plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE ||
         plan.kind ==
             NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) &&
        !plan.joined_string_bools.empty();
    requirements.decimal_affine_product_sum =
        (plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE ||
         plan.kind ==
             NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) &&
        !plan.joined_decimal_aggregates.empty();
    requirements.filter = !plan.filter_clauses.empty();
    requirements.expression = !plan.expression_instructions.empty() ||
                              !plan.joined_expression_instructions.empty();
    requirements.string_filter = !plan.string_filters.empty();
    requirements.string_case = static_cast<bool>(plan.string_case);
    requirements.string_transform = !plan.string_transforms.empty();
    if (plan.kind == NativePlanKind::STAGE_GRAPH) {
        if (plan.stage_graph) {
            requirements.standard_aggregate =
                !plan.stage_graph->GlobalAggregates().empty();
            requirements.grouped_aggregate =
                !plan.stage_graph->GroupUpdates().empty();
            for (auto &group : plan.stage_graph->GroupEncodes()) {
                if (group.key_slots.size() > 1) {
                    requirements.composite_group_key = true;
                    requirements.bounded_composite_group_key = true;
                } else {
                    requirements.group_key = true;
                }
                for (auto key_slot : group.key_slots) {
                    auto slot = std::find_if(
                        plan.stage_graph->Slots().begin(),
                        plan.stage_graph->Slots().end(),
                        [&](const NativeTypedSlot &candidate) {
                            return candidate.id == key_slot;
                        });
                    requirements.string_group_key =
                        requirements.string_group_key ||
                        (slot != plan.stage_graph->Slots().end() &&
                         slot->type.logical_type ==
                             NativeStageLogicalType::VARCHAR);
                }
            }
            for (auto &probe : plan.stage_graph->HashProbes()) {
                requirements.persistent_hash_join_build_output =
                    requirements.persistent_hash_join_build_output ||
                    probe.output_mode ==
                        NativeHashProbeOutputMode::MATCHED_BUILD_ROWS;
            }
            for (auto &order : plan.stage_graph->FinalOrders()) {
                requirements.batch_selection_export =
                    requirements.batch_selection_export ||
                    order.having_global_state_id !=
                        NATIVE_STAGE_INVALID_ID;
                for (auto &key : order.keys) {
                    for (auto &update :
                         plan.stage_graph->GroupUpdates()) {
                        requirements.grouped_ordered_topn =
                            requirements.grouped_ordered_topn ||
                            std::find_if(
                                update.aggregates.begin(),
                                update.aggregates.end(),
                                [&](const NativeStageAggregateSpec
                                        &aggregate) {
                                    return aggregate.output_slot == key.slot;
                                }) != update.aggregates.end();
                    }
                }
            }
        }
        for (auto &stage : plan.stage_evaluate_runtime_specs) {
            requirements.filter =
                requirements.filter || !stage.filter_clauses.empty();
            requirements.expression =
                requirements.expression ||
                !stage.expression_instructions.empty();
            requirements.string_append_bool =
                requirements.string_append_bool || !stage.string_bools.empty();
            requirements.string_transform =
                requirements.string_transform ||
                !stage.string_transforms.empty();
        }
    }
    for (auto &aggregate : plan.aggregates) {
        requirements.string_distinct =
            requirements.string_distinct || aggregate.string_distinct;
        requirements.decimal_product_sum =
            requirements.decimal_product_sum || aggregate.decimal_product_sum;
        if (aggregate.decimal_product_sum && !plan.filter_clauses.empty()) {
            requirements.batch_selection_export = true;
        }
    }
    return requirements;
}

TqexSupportDecision PrepareTqexPlan(NativePlan &plan, TqexExecutionMode mode,
                                    const string &device,
                                    TqexFusionPolicy fusion_policy) {
    plan.fusion_policy = fusion_policy;
    if (plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::FILTERED_SCAN &&
        plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN &&
        plan.kind != NativePlanKind::JOIN_UNGROUPED_AGGREGATE &&
        plan.kind !=
            NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE &&
        plan.kind != NativePlanKind::STAGE_GRAPH) {
        return TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                   "native plan has no external runtime dependency");
    }
    vector<int32_t> device_candidates;
    if (device == "auto") {
        device_candidates.push_back(0);
        if (mode != TqexExecutionMode::TQEX_GPU) {
            device_candidates.push_back(-1);
        }
    } else {
        string parse_error;
        const auto device_index = ResolveNativeAggregateDevice(device, parse_error);
        if (device_index < -1) {
            return TqexSupportDecision(false, TqexSupportCode::BACKEND_UNAVAILABLE,
                                       parse_error, "PROJECTION/AGGREGATE/GET");
        }
        if (mode == TqexExecutionMode::TQEX_GPU && device_index < 0) {
            return TqexSupportDecision(false, TqexSupportCode::GPU_IMPLEMENTATION_UNAVAILABLE,
                                       "tqex-gpu cannot use tqex_device=cpu",
                                       "PROJECTION/AGGREGATE/GET");
        }
        device_candidates.push_back(device_index);
    }
    string error;
    string selected_device;
    const auto backend_requirements = BackendRequirementsForPlan(plan);
    for (auto device_index : device_candidates) {
        auto backend = NativeAggregateBackend::Open(device_index, backend_requirements, error);
        if (backend) {
            plan.aggregate_backend = std::move(backend);
            selected_device = device_index < 0 ? "cpu" : "cuda:" + std::to_string(device_index);
            break;
        }
    }
    if (!plan.aggregate_backend) {
        return TqexSupportDecision(
            false, TqexSupportCode::BACKEND_UNAVAILABLE,
            "LibTorch backend is unavailable for this plan: " + error,
            "PROJECTION/AGGREGATE/GET");
    }
    vector<FilterClauseStorage> fused_filter_storage;
    vector<tqex_filter_clause> prepared_filter_clauses;
    if (!plan.filter_clauses.empty()) {
        try {
            prepared_filter_clauses = BuildFilterClauses(plan, fused_filter_storage);
            plan.filter_program = plan.aggregate_backend->CreateFilter(
                prepared_filter_clauses, plan.filter_root_index);
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch filter preparation failed: " + string(exception.what()),
                "PROJECTION/AGGREGATE/GET/table_filter");
        }
    }
    if (!plan.expression_instructions.empty()) {
        try {
            plan.expression_program = plan.aggregate_backend->CreateExpression(
                plan.expression_instructions, plan.expression_outputs);
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch expression preparation failed: " + string(exception.what()),
                "PROJECTION/AGGREGATE/PROJECTION/GET");
        }
    }
    if (!plan.joined_expression_instructions.empty()) {
        try {
            plan.joined_expression_program =
                plan.aggregate_backend->CreateExpression(
                    plan.joined_expression_instructions,
                    plan.joined_expression_outputs);
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch joined expression preparation failed: " +
                    string(exception.what()),
                "PROJECTION/AGGREGATE/FILTER/JOIN/expression");
        }
    }
    if (plan.kind == NativePlanKind::STAGE_GRAPH) {
        if (!plan.stage_graph) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "native stage graph plan is missing its validated graph",
                "STAGE_GRAPH");
        }
        vector<const NativeStageNode *> scan_nodes;
        vector<const NativeStageNode *> evaluate_nodes;
        for (auto &node : plan.stage_graph->Nodes()) {
            if (node.kind == NativeStageKind::SCAN) {
                scan_nodes.push_back(&node);
            } else if (node.kind == NativeStageKind::EVALUATE) {
                evaluate_nodes.push_back(&node);
            }
        }
        if (scan_nodes.size() != plan.stage_scan_runtime_specs.size()) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "native stage graph scan runtime side-table arity differs",
                "STAGE_GRAPH/SCAN");
        }
        for (idx_t index = 0; index < scan_nodes.size(); ++index) {
            auto &node = *scan_nodes[index];
            auto &runtime = plan.stage_scan_runtime_specs[index];
            if (node.spec_index != index ||
                node.spec_index >= plan.stage_graph->Scans().size() ||
                runtime.stage_id != node.id || !runtime.scan ||
                runtime.output_slots !=
                    plan.stage_graph->Scans()[node.spec_index].output_slots ||
                runtime.output_slots.size() != runtime.output_sources.size()) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "native stage graph scan stage-id/spec alignment differs",
                    "STAGE_GRAPH/SCAN");
            }
            for (auto source : runtime.output_sources) {
                if (source >= runtime.scan->output_types.size()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph scan source is out of range",
                        "STAGE_GRAPH/SCAN");
                }
            }
        }
        if (evaluate_nodes.size() !=
            plan.stage_evaluate_runtime_specs.size()) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "native stage graph evaluate runtime side-table arity differs",
                "STAGE_GRAPH/EVALUATE");
        }
        plan.stage_prepared_evaluate_stage_ids.clear();
        plan.stage_filter_programs.clear();
        plan.stage_string_transform_programs.clear();
        plan.stage_string_programs.clear();
        plan.stage_expression_programs.clear();
        bool requires_bool_selection = std::any_of(
            plan.stage_graph->GroupLookups().begin(),
            plan.stage_graph->GroupLookups().end(),
            [](const NativeGroupLookupStageSpec &lookup) {
                return lookup.intersect_selection;
            });
        for (idx_t index = 0; index < evaluate_nodes.size(); ++index) {
            auto &node = *evaluate_nodes[index];
            auto &runtime = plan.stage_evaluate_runtime_specs[index];
            if (node.spec_index != index ||
                node.spec_index >= plan.stage_graph->Evaluations().size() ||
                runtime.stage_id != node.id) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "native stage graph evaluate stage-id/spec alignment differs",
                    "STAGE_GRAPH/EVALUATE");
            }
            auto &graph_spec =
                plan.stage_graph->Evaluations()[node.spec_index];
            requires_bool_selection =
                requires_bool_selection || graph_spec.intersect_selection;
            vector<NativeSlotId> runtime_outputs;
            for (auto &transform : runtime.string_transforms) {
                runtime_outputs.push_back(transform.output_slot);
                if (std::find(graph_spec.input_slots.begin(),
                              graph_spec.input_slots.end(),
                              transform.input_slot) ==
                    graph_spec.input_slots.end()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph string transform input is outside the stage",
                        "STAGE_GRAPH/EVALUATE");
                }
            }
            for (auto &string_bool : runtime.string_bools) {
                runtime_outputs.push_back(string_bool.output_slot);
                if (std::find(graph_spec.input_slots.begin(),
                              graph_spec.input_slots.end(),
                              string_bool.input_slot) ==
                        graph_spec.input_slots.end() &&
                    std::find(runtime_outputs.begin(),
                              runtime_outputs.end(),
                              string_bool.input_slot) ==
                        runtime_outputs.end()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph string BOOL input is outside the stage",
                        "STAGE_GRAPH/EVALUATE");
                }
            }
            runtime_outputs.insert(runtime_outputs.end(),
                                   runtime.expression_output_slots.begin(),
                                   runtime.expression_output_slots.end());
            const auto instruction_count = runtime.filter_clauses.size() +
                                           runtime.string_transforms.size() +
                                           runtime.string_bools.size() +
                                           runtime.expression_instructions.size();
            if (runtime_outputs != graph_spec.output_slots ||
                runtime.intersect_selection !=
                    graph_spec.intersect_selection ||
                runtime.predicate_slot != graph_spec.predicate_slot ||
                instruction_count != graph_spec.instruction_count) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "native stage graph evaluate runtime contract differs from its graph spec",
                    "STAGE_GRAPH/EVALUATE");
            }
            for (auto input_slot : runtime.filter_input_slots) {
                if (std::find(graph_spec.input_slots.begin(),
                              graph_spec.input_slots.end(), input_slot) ==
                    graph_spec.input_slots.end()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph filter input is outside the stage",
                        "STAGE_GRAPH/EVALUATE");
                }
            }
            for (auto input_slot : runtime.expression_input_slots) {
                if (std::find(graph_spec.input_slots.begin(),
                              graph_spec.input_slots.end(), input_slot) ==
                        graph_spec.input_slots.end() &&
                    std::find(runtime_outputs.begin(), runtime_outputs.end(),
                              input_slot) == runtime_outputs.end()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph expression input is outside the stage",
                        "STAGE_GRAPH/EVALUATE");
                }
            }

            shared_ptr<NativeFilterProgram> filter_program;
            vector<shared_ptr<NativeStringTransformProgram>>
                string_transform_programs;
            vector<shared_ptr<NativeStringProgram>> string_programs;
            shared_ptr<NativeExpressionProgram> expression_program;
            try {
                if (!runtime.filter_clauses.empty()) {
                    vector<FilterClauseStorage> storage;
                    auto clauses =
                        BuildFilterClauses(runtime.filter_clauses, storage);
                    filter_program = plan.aggregate_backend->CreateFilter(
                        clauses, runtime.filter_root_index);
                } else if (runtime.filter_root_index != -1) {
                    throw InvalidInputException(
                        "empty stage filter cannot name a root clause");
                }
                for (auto &transform : runtime.string_transforms) {
                    auto program = plan.aggregate_backend
                                       ->CreateStringTransform(
                                           transform.transform);
                    auto output = std::find_if(
                        plan.stage_graph->Slots().begin(),
                        plan.stage_graph->Slots().end(),
                        [&](const NativeTypedSlot &slot) {
                            return slot.id == transform.output_slot;
                        });
                    if (output == plan.stage_graph->Slots().end()) {
                        throw InvalidInputException(
                            "stage string transform output slot is missing");
                    }
                    const auto &output_type = output->type;
                    const auto expected_scalar =
                        output_type.physical_type ==
                                NativeStagePhysicalType::STRING
                            ? TQEX_BATCH_SCALAR_STRING
                            : output_type.physical_type ==
                                      NativeStagePhysicalType::INT64
                                  ? TQEX_BATCH_SCALAR_INT64
                                  : -1;
                    if (program->Kind() != transform.transform.kind ||
                        program->OutputScalarType() != expected_scalar) {
                        throw InvalidInputException(
                            "stage string transform output contract differs from its graph slot");
                    }
                    string_transform_programs.push_back(
                        std::move(program));
                }
                for (auto &string_bool : runtime.string_bools) {
                    tqex_string_predicate predicate {};
                    predicate.kind = string_bool.predicate.kind;
                    predicate.like_kind = string_bool.predicate.like_kind;
                    predicate.negate = string_bool.predicate.negate;
                    predicate.literal.bytes =
                        string_bool.predicate.literal.data();
                    predicate.literal.byte_length = NumericCast<int64_t>(
                        string_bool.predicate.literal.size());
                    string_programs.push_back(
                        plan.aggregate_backend->CreateStringFilter(predicate));
                }
                if (!runtime.expression_instructions.empty()) {
                    expression_program =
                        plan.aggregate_backend->CreateExpression(
                            runtime.expression_instructions,
                            runtime.expression_outputs);
                }
            } catch (const std::exception &exception) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "LibTorch stage graph evaluate preparation failed: " +
                        string(exception.what()),
                    "STAGE_GRAPH/EVALUATE/stage[" +
                        std::to_string(node.id) + "]");
            }
            plan.stage_prepared_evaluate_stage_ids.push_back(node.id);
            plan.stage_filter_programs.push_back(std::move(filter_program));
            plan.stage_string_transform_programs.push_back(
                std::move(string_transform_programs));
            plan.stage_string_programs.push_back(std::move(string_programs));
            plan.stage_expression_programs.push_back(
                std::move(expression_program));
        }
        if (plan.stage_requires_batch_bool_selection !=
            requires_bool_selection) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "native stage graph BOOL-selection capability flag differs",
                "STAGE_GRAPH/EVALUATE");
        }
    }
    const bool has_fusion_work =
        !prepared_filter_clauses.empty() || !plan.expression_instructions.empty();
    bool linear_filter_fusion_handled = false;
    const bool select_linear_filter_fusion =
        (fusion_policy == TqexFusionPolicy::REQUIRED &&
         plan.linear_filter_fusion_available) ||
        (fusion_policy == TqexFusionPolicy::AUTO &&
         plan.linear_filter_fusion_auto_eligible);
    if (select_linear_filter_fusion &&
        plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.linear_filter_fusion_available) {
        if (plan.aggregate_backend->DeviceIndex() < 0) {
            linear_filter_fusion_handled = true;
            plan.linear_filter_fusion_selected = true;
        } else if (fusion_policy == TqexFusionPolicy::REQUIRED) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "required fused filtered-linear provider currently supports CPU only",
                "PROJECTION/PROJECTION/AGGREGATE/PROJECTION/GET/fusion");
        }
    }
    if (!linear_filter_fusion_handled &&
        fusion_policy == TqexFusionPolicy::REQUIRED && has_fusion_work &&
        plan.aggregate_backend->DeviceIndex() < 0 && plan.string_filters.empty()) {
        string fusion_error;
        plan.fused_expression_program = plan.aggregate_backend->TryCreateFusedExpression(
            prepared_filter_clauses,
            prepared_filter_clauses.empty() ? -1 : plan.filter_root_index,
            plan.expression_instructions, plan.expression_outputs, fusion_error);
        if (!plan.fused_expression_program) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "required fused WHERE/SELECT provider is unavailable: " + fusion_error,
                "PROJECTION/AGGREGATE/GET/fusion");
        }
    } else if (!linear_filter_fusion_handled &&
               fusion_policy == TqexFusionPolicy::REQUIRED && has_fusion_work) {
        return TqexSupportDecision(
            false, TqexSupportCode::BACKEND_UNAVAILABLE,
            "required fused WHERE/SELECT provider is unavailable for the selected device or expression set",
            "PROJECTION/AGGREGATE/GET/fusion");
    }
    for (auto &string_filter : plan.string_filters) {
        try {
            tqex_string_predicate predicate {};
            predicate.kind = string_filter.kind;
            predicate.like_kind = string_filter.like_kind;
            predicate.negate = string_filter.negate;
            predicate.literal.bytes = string_filter.literal.data();
            predicate.literal.byte_length = NumericCast<int64_t>(string_filter.literal.size());
            plan.string_filter_programs.push_back(
                plan.aggregate_backend->CreateStringFilter(predicate));
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch string filter preparation failed: " + string(exception.what()),
                "PROJECTION/AGGREGATE/GET/string_filter");
        }
    }
    if (plan.string_case) {
        try {
            plan.string_case_program =
                plan.aggregate_backend->CreateStringCase();
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch string CASE preparation failed: " +
                    string(exception.what()),
                "TOP_N/PROJECTION/AGGREGATE/string_case");
        }
    }
    for (auto &transform : plan.string_transforms) {
        try {
            auto program =
                plan.aggregate_backend->CreateStringTransform(transform.kind);
            if (program->Kind() != transform.kind ||
                program->OutputScalarType() !=
                    transform.output_scalar_type) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "LibTorch string transform output contract differs from the native plan",
                    "TOP_N/PROJECTION/FILTER/AGGREGATE/string_transform");
            }
            plan.string_transform_programs.push_back(std::move(program));
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch string transform preparation failed: " +
                    string(exception.what()),
                "TOP_N/PROJECTION/FILTER/AGGREGATE/string_transform");
        }
    }
    return TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        plan.kind == NativePlanKind::STAGE_GRAPH
            ? "LibTorch native stage graph runtime prepared on " +
                  selected_device
            : "LibTorch native batch runtime prepared on " + selected_device,
        "PROJECTION/AGGREGATE/GET");
}

} // namespace tqex
} // namespace duckdb
