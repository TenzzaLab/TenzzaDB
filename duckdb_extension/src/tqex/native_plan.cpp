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
                                  NativePlan &plan, string &error);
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
    const auto *child = StripNativeCasts(original_child);
    if (!child || child->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        error = "native grouped aggregate input must be a direct scan column";
        return false;
    }
    auto &reference = child->Cast<BoundColumnRefExpression>();
    idx_t scan_index = 0;
    if (!TryResolveGroupedScanBinding(scan_source, reference, get, scan_index,
                                     error)) {
        error = "native grouped aggregate input is outside the native scan";
        return false;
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
        const auto &avg_spec =
            native_plan->grouped_aggregates[order_sql_aggregate_index]
                .backend_spec;
        if (avg_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
            avg_spec.scalar_type != TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
            return UnsupportedExpression(
                top_n,
                "native string transform grouped ORDER BY must reference AVG(length(VARCHAR))",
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
    if (aggregate_op.grouping_sets.size() != 1 ||
        aggregate_op.grouping_sets[0].size() != 2 ||
        aggregate_op.grouping_sets[0].find(0) ==
            aggregate_op.grouping_sets[0].end() ||
        aggregate_op.grouping_sets[0].find(1) ==
            aggregate_op.grouping_sets[0].end() ||
        !aggregate_op.grouping_functions.empty()) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped unordered LIMIT requires one canonical grouping set and no GROUPING functions",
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
    const NativePlan &plan, vector<FilterClauseStorage> &storage) {
    vector<tqex_filter_clause> clauses(plan.filter_clauses.size());
    storage.resize(plan.filter_clauses.size());
    for (idx_t index = 0; index < plan.filter_clauses.size(); index++) {
        const auto &source = plan.filter_clauses[index];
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
                                  NativePlan &plan, string &error) {
    int32_t expression_type;
    int32_t batch_type;
    if (!TryMapExpressionScalarType(expression.return_type, expression_type, batch_type)) {
        error = "native expression type is not implemented: " + expression.return_type.ToString();
        return false;
    }
    tqex_expression_instruction instruction {};
    instruction.result_type = expression_type;
    switch (expression.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF: {
        auto &column = expression.Cast<BoundColumnRefExpression>();
        if (column.depth != 0 || column.binding.table_index != get.table_index ||
            column.binding.column_index >= NativeScanColumnCount(get)) {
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
                    constant.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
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
            if (!AppendExpressionInstructions(*function.children[1], get, plan, error)) {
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
        if (!AppendExpressionInstructions(*function.children[0], get, plan, error) ||
            !AppendExpressionInstructions(*function.children[1], get, plan, error)) {
            return false;
        }
        if (function.function.name == "+") {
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
        if (cast.try_cast || !AppendExpressionInstructions(*cast.child, get, plan, error)) {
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

NativePlanCandidate LowerGroupedAggregateScan(const LogicalOperator &root) {
    if (root.type == LogicalOperatorType::LOGICAL_TOP_N) {
        return LowerGroupedTopNScan(root);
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

NativePlanCandidate LowerJoinUngroupedAggregate(const LogicalOperator &root) {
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

    OrderedFilteredScanShape ordered_shape;
    string ordered_shape_error;
    if (TryParseOrderedFilteredScanShape(plan, ordered_shape, ordered_shape_error)) {
        return LowerOrderedFilteredScan(plan);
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
            return LowerGroupedTopNScan(plan);
        }
        return LowerGroupedAggregateScan(plan);
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
        plan.children[0]->children.size() == 1 &&
        plan.children[0]->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return LowerJoinUngroupedAggregate(plan);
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
                        plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN;
    requirements.batch_selection_export = plan.kind == NativePlanKind::FILTERED_SCAN ||
                                          plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN;
    requirements.hash_join_batch_project =
        plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE;
    requirements.string_append_bool =
        plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE &&
        !plan.joined_string_bools.empty();
    requirements.decimal_affine_product_sum =
        plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE &&
        !plan.joined_decimal_aggregates.empty();
    requirements.filter = !plan.filter_clauses.empty();
    requirements.expression = !plan.expression_instructions.empty();
    requirements.string_filter = !plan.string_filters.empty();
    requirements.string_transform = !plan.string_transforms.empty();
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
        plan.kind != NativePlanKind::JOIN_UNGROUPED_AGGREGATE) {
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
        "LibTorch native batch runtime prepared on " + selected_device,
        "PROJECTION/AGGREGATE/GET");
}

} // namespace tqex
} // namespace duckdb
