// SPDX-License-Identifier: Apache-2.0
// Grouped aggregate/key lowering and grouped Top-N scan lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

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
        IsStringLengthFunction(original_child->Cast<BoundFunctionExpression>())) {
        if (!StringUtil::CIEquals(aggregate.function.name, "avg") ||
            aggregate.IsDistinct() ||
            aggregate.return_type.id() != LogicalTypeId::DOUBLE) {
            error = "native length transforms are admitted only as AVG(length or strlen of a direct VARCHAR)";
            return false;
        }
        idx_t output_index = 0;
        if (!TryLowerLengthTransform(*original_child, scan_source, get,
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

namespace {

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

} // namespace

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

namespace {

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

bool TryValidateFilteredLengthAverage(const NativePlan &plan,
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
        error = "native filtered AVG must consume its exact string length runtime slot";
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
        (length_transform->kind != TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH &&
         length_transform->kind != TQEX_STRING_TRANSFORM_BYTE_LENGTH) ||
        length_transform->output_type.id() != LogicalTypeId::BIGINT ||
        length_transform->output_scalar_type != TQEX_BATCH_SCALAR_INT64) {
        error = "native filtered AVG requires an exact UTF8_LENGTH transform output or BYTE_LENGTH transform output";
        return false;
    }
    if (length_transform->input_index >= NativeScanColumnCount(get) ||
        NativeScanColumnType(get, length_transform->input_index).id() !=
            LogicalTypeId::VARCHAR) {
        error = "native filtered AVG length source must be a direct VARCHAR scan column";
        return false;
    }

    for (const auto &transform : plan.string_transforms) {
        if (transform.kind ==
                TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT &&
            transform.input_index != length_transform->input_index) {
            error = "native filtered AVG and URL host-extract key must use the same direct VARCHAR column";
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

bool IsEliminableGroupedConstant(const Expression *expression) {
    expression = StripInternalGroupedKeyWrappers(expression);
    if (!expression || expression->GetExpressionClass() !=
                           ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &constant =
        expression->Cast<BoundConstantExpression>();
    const auto logical_type = expression->return_type.id();
    return !constant.value.IsNull() &&
           constant.value.type().id() == logical_type &&
           (logical_type == LogicalTypeId::TINYINT ||
            logical_type == LogicalTypeId::SMALLINT ||
            logical_type == LogicalTypeId::INTEGER ||
            logical_type == LogicalTypeId::BIGINT);
}

bool TryBuildGroupedLiteralOutput(
    const Expression &expression, NativeGroupedLiteralOutputSpec &literal,
    string &error) {
    const auto *unwrapped = StripInternalGroupedKeyWrappers(&expression);
    if (!IsEliminableGroupedConstant(unwrapped)) {
        error = "native grouped literal output must be a non-NULL signed integral constant";
        return false;
    }
    const auto &constant = unwrapped->Cast<BoundConstantExpression>();
    literal.value = constant.value;
    return true;
}

struct GroupedAffineDeterminantCandidate {
    idx_t base_scan_index = 0;
    LogicalType result_type;
    int64_t constant = 0;
    bool subtract = false;
};

bool TryParseGroupedAffineDeterminant(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, const vector<idx_t> &direct_integral_sources,
    GroupedAffineDeterminantCandidate &candidate) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        !IsSignedFixedWidthInteger(expression.return_type)) {
        return false;
    }
    auto &function = expression.Cast<BoundFunctionExpression>();
    const bool subtract = function.function.name == "-";
    const bool add = function.function.name == "+";
    if ((!subtract && !add) || function.children.size() != 2 ||
        function.children[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        function.children[1]->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT ||
        function.children[0]->return_type != expression.return_type ||
        function.children[1]->return_type != expression.return_type) {
        return false;
    }
    auto &source =
        function.children[0]->Cast<BoundColumnRefExpression>();
    idx_t scan_index = 0;
    string ignored;
    if (!TryResolveGroupedScanBinding(scan_source, source, get, scan_index,
                                     ignored) ||
        NativeScanColumnType(get, scan_index) != expression.return_type ||
        std::find(direct_integral_sources.begin(),
                  direct_integral_sources.end(), scan_index) ==
            direct_integral_sources.end()) {
        return false;
    }
    int64_t constant = 0;
    if (!TryGetExactSignedIntegerConstant(
            function.children[1]->Cast<BoundConstantExpression>(),
            constant)) {
        return false;
    }
    candidate.base_scan_index = scan_index;
    candidate.result_type = expression.return_type;
    candidate.constant = constant;
    candidate.subtract = subtract;
    return true;
}

} // namespace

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

    vector<idx_t> direct_varchar_group_sources;
    for (const auto &group : aggregate_op.groups) {
        const auto *group_expression =
            StripInternalGroupedKeyWrappers(group.get());
        if (!group_expression ||
            group_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        idx_t scan_index = 0;
        string ignored;
        if (TryResolveGroupedScanBinding(
                *aggregate_op.children[0],
                group_expression->Cast<BoundColumnRefExpression>(), get,
                scan_index, ignored) &&
            NativeScanColumnType(get, scan_index).id() ==
                LogicalTypeId::VARCHAR &&
            std::find(direct_varchar_group_sources.begin(),
                      direct_varchar_group_sources.end(), scan_index) ==
                direct_varchar_group_sources.end()) {
            direct_varchar_group_sources.push_back(scan_index);
        }
    }

    auto storage_filters = CopyNativeScanFilters(get);
    NativePlan grouped_filter_plan;
    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() ||
            scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "TOP_N/PROJECTION/AGGREGATE/GET/table_filter");
            return result;
        }
        // The set is an exact re-keyed copy of this GET's filters and is moved
        // to this scan below. Residual expressions are lowered separately.
        if (storage_filters->filters.count(scan_index.GetIndex()) &&
            StorageOwnsGroupedComparison(*entry.second, NativeScanColumnType(get, scan_index.GetIndex()))) {
            continue;
        }
        string filter_error;
        if (NativeScanColumnType(get, scan_index.GetIndex()).id() ==
            LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(
                    *entry.second, scan_index.GetIndex(), grouped_filter_plan,
                    filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE,
                    filter_error,
                    "TOP_N/PROJECTION/AGGREGATE/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(),
            NativeScanColumnType(get, scan_index.GetIndex()),
            grouped_filter_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE,
                filter_error,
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
    const auto has_string_case_group = std::any_of(
        aggregate_op.groups.begin(), aggregate_op.groups.end(),
        [](const unique_ptr<Expression> &group) {
            const auto *expression =
                StripInternalGroupedKeyWrappers(group.get());
            return expression && expression->GetExpressionClass() ==
                                     ExpressionClass::BOUND_CASE;
        });
    vector<idx_t> category_transform_sources;
    for (const auto &expression : aggregate_op.expressions) {
        if (expression->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const auto &aggregate = expression->Cast<BoundAggregateExpression>();
        if (!StringUtil::CIEquals(aggregate.function.name, "avg") || aggregate.IsDistinct() ||
            aggregate.filter || aggregate.order_bys || aggregate.children.size() != 1 ||
            aggregate.return_type.id() != LogicalTypeId::DOUBLE) continue;
        idx_t source = 0;
        int32_t kind = 0;
        string transform_error;
        if (TryResolveLengthTransformInput(*aggregate.children[0], *aggregate_op.children[0],
                                           get, source, kind, transform_error) &&
            kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH &&
            IsEligibleDirectBaseVarcharDictionarySource(get, source) &&
            !ContainsSource(category_transform_sources, source)) {
            category_transform_sources.push_back(source);
        }
    }
    const auto requires_dictionary_rowid =
        !direct_varchar_group_sources.empty() ||
        !category_transform_sources.empty() ||
        has_string_case_group ||
        std::any_of(
            grouped_filter_plan.string_filters.begin(),
            grouped_filter_plan.string_filters.end(),
            [](const NativeStringFilterSpec &filter) {
                return StringFilterSupportsDictionaryLut(filter);
            });

    NativePlan grouped_expression_plan;
    grouped_expression_plan.runtime_input_count =
        NativeScanColumnCount(get) +
        (requires_dictionary_rowid ? 1 : 0);
    const auto sql_group_key_count = aggregate_op.groups.size();
    vector<idx_t> direct_integral_sources;
    for (const auto &group : aggregate_op.groups) {
        const auto *group_expression =
            StripInternalGroupedKeyWrappers(group.get());
        if (!group_expression ||
            group_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            !IsSignedFixedWidthInteger(group_expression->return_type)) {
            continue;
        }
        idx_t scan_index = 0;
        string ignored;
        if (!TryResolveGroupedScanBinding(
                *aggregate_op.children[0],
                group_expression->Cast<BoundColumnRefExpression>(), get,
                scan_index, ignored) ||
            NativeScanColumnType(get, scan_index) !=
                group_expression->return_type ||
            std::find(direct_integral_sources.begin(),
                      direct_integral_sources.end(), scan_index) !=
                direct_integral_sources.end()) {
            continue;
        }
        direct_integral_sources.push_back(scan_index);
    }
    vector<optional_idx> affine_candidate_indices(sql_group_key_count);
    vector<GroupedAffineDeterminantCandidate> affine_candidates;
    affine_candidates.reserve(sql_group_key_count);
    for (idx_t group_index = 0; group_index < sql_group_key_count;
         group_index++) {
        const auto *group_expression = StripInternalGroupedKeyWrappers(
            aggregate_op.groups[group_index].get());
        GroupedAffineDeterminantCandidate candidate;
        if (group_expression && TryParseGroupedAffineDeterminant(
                                    *group_expression,
                                    *aggregate_op.children[0], get,
                                    direct_integral_sources, candidate)) {
            affine_candidate_indices[group_index] =
                affine_candidates.size();
            affine_candidates.push_back(std::move(candidate));
        }
    }
    const auto eliminable_constant_count = NumericCast<idx_t>(std::count_if(
        aggregate_op.groups.begin(), aggregate_op.groups.end(),
        [](const unique_ptr<Expression> &group) {
            return IsEliminableGroupedConstant(group.get());
        }));
    const bool eliminate_constant_keys =
        eliminable_constant_count > 0 &&
        eliminable_constant_count < sql_group_key_count;
    vector<optional_idx> sql_group_source_remap(sql_group_key_count);
    vector<idx_t> eliminated_constant_groups;
    vector<NativeGroupedLiteralOutputSpec> constant_literal_outputs;
    vector<idx_t> eliminated_affine_groups;
    vector<NativeGroupedAffineOutputSpec> affine_outputs;
    vector<pair<idx_t, idx_t>> direct_integral_key_indices;
    eliminated_constant_groups.reserve(eliminable_constant_count);
    constant_literal_outputs.reserve(eliminable_constant_count);
    eliminated_affine_groups.reserve(affine_candidates.size());
    affine_outputs.reserve(affine_candidates.size());
    vector<NativeGroupedKeySpec> grouped_keys;
    grouped_keys.reserve(sql_group_key_count -
                         (eliminate_constant_keys
                              ? eliminable_constant_count
                              : 0) -
                         affine_candidates.size());
    for (idx_t group_index = 0; group_index < sql_group_key_count;
         group_index++) {
        const auto *group_expression = StripInternalGroupedKeyWrappers(
            aggregate_op.groups[group_index].get());
        const auto group_path =
            "AGGREGATE/groups[" + std::to_string(group_index) + "]";
        if (eliminate_constant_keys &&
            IsEliminableGroupedConstant(group_expression)) {
            NativeGroupedLiteralOutputSpec constant_output;
            if (!TryBuildGroupedLiteralOutput(
                    *group_expression, constant_output, error)) {
                return UnsupportedExpression(
                    aggregate_op, error, group_path);
            }
            eliminated_constant_groups.push_back(group_index);
            constant_literal_outputs.push_back(
                std::move(constant_output));
            continue;
        }
        if (affine_candidate_indices[group_index].IsValid()) {
            const auto candidate_index =
                affine_candidate_indices[group_index].GetIndex();
            if (candidate_index >= affine_candidates.size()) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native grouped affine determinant index is out of range",
                    group_path);
            }
            const auto &candidate = affine_candidates[candidate_index];
            NativeGroupedAffineOutputSpec output;
            // Resolve the scan source to a retained real-key index after all
            // SQL group expressions have been visited.
            output.base_key_index = candidate.base_scan_index;
            output.result_type = candidate.result_type;
            output.constant = candidate.constant;
            output.subtract = candidate.subtract;
            eliminated_affine_groups.push_back(group_index);
            affine_outputs.push_back(std::move(output));
            continue;
        }
        NativeGroupedKeySpec key_spec;
        optional_idx direct_integral_scan_index;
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
            if (key_spec.logical_type.id() == LogicalTypeId::VARCHAR) {
                key_spec.dictionary_kind =
                    NativeGroupedKeySpec::DictionaryKind::DIRECT;
                key_spec.dictionary_source_index = scan_index;
            }
            if (IsSignedFixedWidthInteger(key_spec.logical_type)) {
                direct_integral_scan_index = scan_index;
            }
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
        string group_collation;
        if (key_spec.logical_type.id() == LogicalTypeId::VARCHAR &&
            !TryNormalizeBinaryVarcharCollation(
                key_spec.logical_type, group_collation)) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped top-n VARCHAR keys require binary collation",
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
        sql_group_source_remap[group_index] = grouped_keys.size();
        if (direct_integral_scan_index.IsValid()) {
            direct_integral_key_indices.emplace_back(
                direct_integral_scan_index.GetIndex(), grouped_keys.size());
        }
        grouped_keys.push_back(std::move(key_spec));
    }
    const auto group_key_count = grouped_keys.size();
    if (group_key_count == 0) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped top-n constant-key elimination requires at least one non-constant group key",
            "AGGREGATE/groups");
    }
    for (idx_t affine_index = 0; affine_index < affine_outputs.size();
         affine_index++) {
        auto &output = affine_outputs[affine_index];
        const auto resolved = std::find_if(
            direct_integral_key_indices.begin(),
            direct_integral_key_indices.end(),
            [&](const pair<idx_t, idx_t> &entry) {
                return entry.first == output.base_key_index;
            });
        if (resolved == direct_integral_key_indices.end() ||
            resolved->second >= grouped_keys.size() ||
            grouped_keys[resolved->second].logical_type != output.result_type) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped affine determinant lost its retained base key",
                "AGGREGATE/groups[" +
                    std::to_string(eliminated_affine_groups[affine_index]) +
                    "]");
        }
        output.base_key_index = resolved->second;
        sql_group_source_remap[eliminated_affine_groups[affine_index]] =
            group_key_count + affine_index;
    }
    const auto affine_output_count = affine_outputs.size();
    for (idx_t constant_index = 0;
         constant_index < eliminated_constant_groups.size();
         ++constant_index) {
        sql_group_source_remap[eliminated_constant_groups[constant_index]] =
            group_key_count + affine_output_count + constant_index;
    }
    const auto literal_output_count = constant_literal_outputs.size();
    auto remap_sql_grouped_source =
        [&](idx_t sql_source, idx_t &native_source) -> bool {
        if (sql_source < sql_group_key_count) {
            if (!sql_group_source_remap[sql_source].IsValid()) {
                return false;
            }
            native_source = sql_group_source_remap[sql_source].GetIndex();
            return true;
        }
        const auto sql_aggregate_index =
            sql_source - sql_group_key_count;
        if (sql_aggregate_index >= aggregate_op.expressions.size()) {
            return false;
        }
        native_source = group_key_count + affine_output_count +
                        literal_output_count + sql_aggregate_index;
        return true;
    };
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
    const auto sql_order_source =
        shape.output_sources[order_ref.binding.column_index];
    idx_t order_source = 0;
    if (!remap_sql_grouped_source(sql_order_source, order_source)) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped top-n ORDER BY source cannot be remapped after constant-key elimination",
            "TOP_N/ordering[0]");
    }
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
    if (root.types.size() !=
        sql_group_key_count + aggregate_op.expressions.size()) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped top-n output arity does not match its keys and aggregates",
            "TOP_N/PROJECTION/AGGREGATE");
    }

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = std::move(storage_filters);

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
    native_plan->grouped_affine_outputs = std::move(affine_outputs);
    native_plan->runtime_input_count = NativeScanColumnCount(get);
    native_plan->string_filters =
        std::move(grouped_filter_plan.string_filters);
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
        *native_plan, get);
    for (const auto source : direct_varchar_group_sources) {
        (void)AddPrimaryScanVarcharDictionaryRequest(
            *native_plan, get, source);
    }
    // Length producers require an authoritative category source independently
    // of WHERE. Reserve ROWID before derived slots are assigned, so it cannot
    // collide with a later AVG(length(...)) output.
    for (const auto source : category_transform_sources) {
        (void)AddPrimaryScanVarcharDictionaryRequest(*native_plan, get, source);
    }
    if (grouped_expression_plan.string_case) {
        (void)AddPrimaryScanVarcharDictionaryRequest(
            *native_plan, get,
            grouped_expression_plan.string_case->source_input_index);
    }
    if ((!direct_varchar_group_sources.empty() ||
         !category_transform_sources.empty() ||
         grouped_expression_plan.string_case) &&
        native_plan->runtime_input_count !=
            NativeScanColumnCount(get) + 1) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped VARCHAR dictionary could not reserve physical ROWID provenance",
            "AGGREGATE/groups");
    }
    auto &scan_bind_data = get.bind_data->Cast<TableScanBindData>();
    const auto total_rows = NumericCast<int64_t>(
        scan_bind_data.table.GetStorage().GetTotalRows());
    const auto grouped_max_groups = NativeGroupedMaxGroups();
    if (total_rows > grouped_max_groups) {
        return UnsupportedExpression(
            aggregate_op,
            "native grouped top-n scan exceeds the " +
                std::to_string(grouped_max_groups) + "-group safety capacity",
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
    native_plan->runtime_input_count =
        grouped_expression_plan.runtime_input_count;
    native_plan->requires_group_key_encoding = true;
    native_plan->grouped_output_sources.reserve(
        shape.output_sources.size());
    for (const auto sql_source : shape.output_sources) {
        idx_t native_source = 0;
        if (!remap_sql_grouped_source(sql_source, native_source)) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped output source cannot be remapped after constant-key elimination",
                "TOP_N/PROJECTION");
        }
        native_plan->grouped_output_sources.push_back(native_source);
    }
    native_plan->grouped_order_sources = {order_source};
    native_plan->grouped_order_descending = {order_spec.type == OrderType::DESCENDING ? 1 : 0};
    native_plan->grouped_order_nulls_first = {
        order_spec.null_order == OrderByNullType::NULLS_FIRST ? 1 : 0};
    native_plan->filter_clauses = std::move(grouped_filter_plan.filter_clauses);
    native_plan->filter_input_indices = std::move(grouped_filter_plan.filter_input_indices);
    native_plan->filter_input_scalar_types =
        std::move(grouped_filter_plan.filter_input_scalar_types);
    native_plan->filter_root_index = grouped_filter_plan.filter_root_index;

    // Numeric derived aggregate producers are the only grouped expression
    // family allowed to share tensor results. String transforms and their
    // runtime slots stay on their existing dedicated path.
    native_plan->expression_cse_enabled = true;
    native_plan->grouped_literal_outputs =
        std::move(constant_literal_outputs);
    native_plan->grouped_aggregates.reserve(
        aggregate_op.expressions.size());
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
        string aggregate_collation;
        if (grouped_spec.string_min &&
            !TryNormalizeBinaryVarcharCollation(
                grouped_spec.input_type, aggregate_collation)) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped VARCHAR MIN requires binary collation",
                "AGGREGATE/expression[" +
                    std::to_string(aggregate_index) + "]");
        }
        if (!grouped_spec.string_min) {
            native_plan->grouped_numeric_aggregate_output_indices.push_back(
                native_plan->grouped_aggregates.size());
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
        const auto aggregate_source_offset =
            group_key_count + native_plan->grouped_affine_outputs.size() +
            native_plan->grouped_literal_outputs.size();
        if (source < group_key_count) {
            source_type = native_plan->grouped_keys[source].logical_type;
        } else if (source <
                   group_key_count +
                       native_plan->grouped_affine_outputs.size()) {
            source_type =
                native_plan
                    ->grouped_affine_outputs[source - group_key_count]
                    .result_type;
        } else if (source < aggregate_source_offset) {
            source_type = native_plan
                              ->grouped_literal_outputs[
                                  source - group_key_count -
                                  native_plan->grouped_affine_outputs.size()]
                              .value.type();
        } else {
            const auto aggregate_index = source - aggregate_source_offset;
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
        const auto aggregate_source_offset =
            group_key_count + native_plan->grouped_affine_outputs.size() +
            native_plan->grouped_literal_outputs.size();
        if (order_source < aggregate_source_offset) {
            return UnsupportedExpression(
                top_n,
                "native string transform grouped path requires ORDER BY AVG output",
                "TOP_N/ordering[0]");
        }
        const auto order_sql_aggregate_index =
            order_source - aggregate_source_offset;
        if (order_sql_aggregate_index >=
            native_plan->grouped_aggregates.size()) {
            return UnsupportedExpression(
                top_n, "native string transform AVG order source is out of range",
                "TOP_N/ordering[0]");
        }
        if (!TryValidateFilteredLengthAverage(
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
        idx_t having_native_aggregate_index =
            count_star_aggregate.GetIndex();
        if (shape.having_filter) {
            idx_t having_sql_aggregate_index = 0;
            if (!TryParseGroupedCountHaving(
                    shape, having_sql_aggregate_index, having_threshold,
                    error)) {
                return UnsupportedExpression(*shape.having_filter, error,
                                             "TOP_N/PROJECTION/FILTER");
            }
            having_native_aggregate_index = having_sql_aggregate_index;
        }
        if (having_native_aggregate_index >=
                native_plan->grouped_aggregates.size() ||
            native_plan->grouped_aggregates[having_native_aggregate_index]
                    .backend_spec.kind !=
                TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
            return UnsupportedExpression(
                aggregate_op,
                "native string transform HAVING source is not COUNT(*)",
                "TOP_N/PROJECTION/FILTER");
        }
        native_plan->grouped_filtered_topn = true;
        native_plan->grouped_having_count_aggregate_index =
            having_native_aggregate_index;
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
    const auto aggregate_source_offset =
        group_key_count + native_plan->grouped_affine_outputs.size() +
        native_plan->grouped_literal_outputs.size();
    if (order_source < group_key_count) {
        if (group_key_count != 1 ||
            first_group_key.logical_type.id() == LogicalTypeId::VARCHAR) {
            return UnsupportedExpression(
                top_n,
                "native encoded grouped top-n ORDER BY supports only one fixed-width group key",
                "TOP_N/ordering[0]");
        }
    } else if (order_source <
               group_key_count +
                   native_plan->grouped_affine_outputs.size()) {
        return UnsupportedExpression(
            top_n,
            "native encoded grouped top-n cannot ORDER BY an affine determinant output without a proven base-key order mapping",
            "TOP_N/ordering[0]");
    } else if (order_source < aggregate_source_offset) {
        return UnsupportedExpression(
            top_n,
            "native encoded grouped top-n cannot ORDER BY a literal output",
            "TOP_N/ordering[0]");
    } else {
        const auto order_aggregate_index =
            order_source - aggregate_source_offset;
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

    for (const auto &key : native_plan->grouped_keys) {
        if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
            (void)AddPrimaryScanVarcharDictionaryRequest(
                *native_plan, get, key.runtime_source_index);
        }
    }
    for (const auto &aggregate : native_plan->grouped_aggregates) {
        if (aggregate.string_min) {
            (void)AddPrimaryScanVarcharDictionaryRequest(
                *native_plan, get, aggregate.runtime_input_index);
        }
    }
    for (const auto &transform : native_plan->string_transforms) {
        if (transform.input_index <
                native_plan->scan->output_types.size() &&
            StringTransformSupportsDictionaryCategories(transform)) {
            (void)AddPrimaryScanVarcharDictionaryRequest(
                *native_plan, get, transform.input_index);
        }
    }

    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete grouped TOP_N aggregate scan lowered for native ATen execution" +
            NativeExpressionCseSummary(*result.plan) +
            (affine_output_count == 0
                 ? string()
                 : "; affine-group-keys-eliminated=" +
                       std::to_string(affine_output_count)) +
            (literal_output_count == 0
                 ? string()
                 : "; constant-group-keys-eliminated=" +
                       std::to_string(literal_output_count)),
        shape.residual_filter ? "TOP_N/PROJECTION/AGGREGATE/FILTER/GET"
                              : "TOP_N/PROJECTION/AGGREGATE/GET");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
