// SPDX-License-Identifier: Apache-2.0
// Scalar expression lowering, structural CSE, linear aggregates, and ungrouped aggregate scans.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {
bool AppendExpressionInstructionsUncached(const Expression &expression,
                                          const LogicalGet &get,
                                          NativePlan &plan, string &error,
                                          const LogicalOperator *input_source);
} // namespace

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

bool TryResolveDateTruncOpcode(const BoundFunctionExpression &function,
                               const LogicalType &return_type,
                               int32_t &opcode,
                               int32_t &result_expr_type,
                               string &error) {
    if (!StringUtil::CIEquals(function.function.name, "date_trunc") &&
        !StringUtil::CIEquals(function.function.name, "datetrunc")) {
        return false;
    }
    if (function.children.size() != 2 ||
        function.children[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT ||
        function.children[1]->return_type.id() != LogicalTypeId::TIMESTAMP) {
        error = "native date_trunc expression requires date_trunc(unit, TIMESTAMP)";
        return false;
    }
    auto &unit = function.children[0]->Cast<BoundConstantExpression>();
    if (unit.return_type.id() != LogicalTypeId::VARCHAR ||
        unit.value.IsNull() ||
        unit.value.type().id() != LogicalTypeId::VARCHAR) {
        error = "native date_trunc expression requires a non-null VARCHAR unit constant";
        return false;
    }
    const auto unit_lower = StringUtil::Lower(unit.value.GetValue<string>());
    if (unit_lower == "second" || unit_lower == "seconds") {
        if (return_type.id() != LogicalTypeId::TIMESTAMP) {
            error = "native date_trunc('second', TIMESTAMP) requires TIMESTAMP return type";
            return false;
        }
        opcode = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_SECOND;
        result_expr_type = TQEX_EXPRESSION_SCALAR_TIMESTAMP;
        return true;
    }
    if (unit_lower == "minute" || unit_lower == "minutes") {
        if (return_type.id() != LogicalTypeId::TIMESTAMP) {
            error = "native date_trunc('minute', TIMESTAMP) requires TIMESTAMP return type";
            return false;
        }
        opcode = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE;
        result_expr_type = TQEX_EXPRESSION_SCALAR_TIMESTAMP;
        return true;
    }
    if (unit_lower == "hour" || unit_lower == "hours") {
        if (return_type.id() != LogicalTypeId::TIMESTAMP) {
            error = "native date_trunc('hour', TIMESTAMP) requires TIMESTAMP return type";
            return false;
        }
        opcode = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_HOUR;
        result_expr_type = TQEX_EXPRESSION_SCALAR_TIMESTAMP;
        return true;
    }
    if (unit_lower == "day" || unit_lower == "days") {
        if (return_type.id() != LogicalTypeId::DATE) {
            error = "native date_trunc('day', TIMESTAMP) requires DATE return type";
            return false;
        }
        opcode = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_DAY;
        result_expr_type = TQEX_EXPRESSION_SCALAR_DATE;
        return true;
    }
    error = "native date_trunc expression supports only second, minute, hour, and day units";
    return false;
}

namespace {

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

} // namespace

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

namespace {

void AppendExpressionKeyPart(string &key, const string &part) {
    key += std::to_string(part.size());
    key.push_back(':');
    key += part;
}

bool IsNativeCseNumericType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
        return true;
    case LogicalTypeId::DECIMAL:
        return type.InternalType() == PhysicalType::INT64;
    default:
        return false;
    }
}

bool TryBuildNativeExpressionKey(const Expression &expression, string &key) {
    key.clear();
    if (!IsNativeCseNumericType(expression.return_type)) {
        return false;
    }
    switch (expression.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF: {
        const auto &column = expression.Cast<BoundColumnRefExpression>();
        AppendExpressionKeyPart(key, "column");
        AppendExpressionKeyPart(key, std::to_string(column.depth));
        AppendExpressionKeyPart(key, std::to_string(column.binding.table_index));
        AppendExpressionKeyPart(key, std::to_string(column.binding.column_index));
        AppendExpressionKeyPart(key, expression.return_type.ToString());
        return true;
    }
    case ExpressionClass::BOUND_CONSTANT: {
        const auto &constant = expression.Cast<BoundConstantExpression>().value;
        AppendExpressionKeyPart(key, "constant");
        AppendExpressionKeyPart(key, expression.return_type.ToString());
        AppendExpressionKeyPart(key, constant.type().ToString());
        AppendExpressionKeyPart(key, constant.ToString());
        return true;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const auto &function = expression.Cast<BoundFunctionExpression>();
        AppendExpressionKeyPart(key, "function");
        AppendExpressionKeyPart(key, StringUtil::Lower(function.function.name));
        AppendExpressionKeyPart(key, expression.return_type.ToString());
        AppendExpressionKeyPart(key, std::to_string(function.children.size()));
        for (const auto &child : function.children) {
            string child_key;
            if (!TryBuildNativeExpressionKey(*child, child_key)) {
                return false;
            }
            AppendExpressionKeyPart(key, child_key);
        }
        return true;
    }
    case ExpressionClass::BOUND_CAST: {
        const auto &cast = expression.Cast<BoundCastExpression>();
        string child_key;
        if (!TryBuildNativeExpressionKey(*cast.child, child_key)) {
            return false;
        }
        AppendExpressionKeyPart(key, "cast");
        AppendExpressionKeyPart(key, cast.try_cast ? "try" : "plain");
        AppendExpressionKeyPart(key, expression.return_type.ToString());
        AppendExpressionKeyPart(key, child_key);
        return true;
    }
    default:
        return false;
    }
}

} // namespace

string NativeExpressionCseSummary(const NativePlan &plan) {
    idx_t reference_count = 0;
    for (const auto &instruction : plan.expression_instructions) {
        if (instruction.opcode == TQEX_EXPRESSION_OPCODE_REFERENCE) {
            reference_count++;
        }
    }
    return "; expression_cse_refs=" + std::to_string(reference_count);
}

bool AppendExpressionInstructions(const Expression &expression, const LogicalGet &get,
                                  NativePlan &plan, string &error,
                                  const LogicalOperator *input_source) {
    if (!plan.expression_cse_enabled) {
        return AppendExpressionInstructionsUncached(expression, get, plan, error,
                                                    input_source);
    }

    string key;
    if (!TryBuildNativeExpressionKey(expression, key)) {
        return AppendExpressionInstructionsUncached(expression, get, plan, error,
                                                    input_source);
    }
    for (const auto &entry : plan.expression_cse_entries) {
        if (entry.key != key) {
            continue;
        }
        if (entry.instruction_index >
            NumericCast<idx_t>(std::numeric_limits<int32_t>::max())) {
            break;
        }
        tqex_expression_instruction reference {};
        reference.opcode = TQEX_EXPRESSION_OPCODE_REFERENCE;
        reference.result_type = entry.result_type;
        reference.input_index = NumericCast<int32_t>(entry.instruction_index);
        plan.expression_instructions.push_back(reference);
        return true;
    }

    const auto instruction_count_before = plan.expression_instructions.size();
    if (!AppendExpressionInstructionsUncached(expression, get, plan, error,
                                              input_source)) {
        return false;
    }
    if (plan.expression_instructions.size() == instruction_count_before) {
        return true;
    }
    const auto instruction_index = plan.expression_instructions.size() - 1;
    if (instruction_index <=
        NumericCast<idx_t>(std::numeric_limits<int32_t>::max())) {
        NativeExpressionCseEntry entry;
        entry.key = std::move(key);
        entry.instruction_index = instruction_index;
        entry.result_type = plan.expression_instructions.back().result_type;
        plan.expression_cse_entries.push_back(std::move(entry));
    }
    return true;
}

namespace {

bool AppendExpressionInstructionsUncached(const Expression &expression,
                                          const LogicalGet &get,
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
        if (StringUtil::CIEquals(function.function.name, "date_trunc") ||
            StringUtil::CIEquals(function.function.name, "datetrunc")) {
            int32_t dt_opcode = 0;
            int32_t dt_result_type = 0;
            if (!TryResolveDateTruncOpcode(function, expression.return_type,
                                           dt_opcode, dt_result_type, error)) {
                return false;
            }
            if (!AppendExpressionInstructions(*function.children[1], get, plan,
                                              error, input_source)) {
                return false;
            }
            instruction.opcode = dt_opcode;
            instruction.result_type = dt_result_type;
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

} // namespace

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

namespace {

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

} // namespace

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

namespace {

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

} // namespace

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
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
        *native_plan, get);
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
    scan->table_filters = CopyNativeScanFilters(get);
    const bool can_use_prepared_ungrouped =
        native_plan->filter_root_index < 0 &&
        native_plan->filter_clauses.empty() &&
        native_plan->filter_input_indices.empty() &&
        native_plan->string_filters.empty() &&
        native_plan->string_filter_programs.empty() &&
        IsSignedFixedWidthInteger(input_type) &&
        std::all_of(native_plan->linear_aggregate_specs.begin(),
                    native_plan->linear_aggregate_specs.end(),
                    [](const tqex_linear_aggregate_spec &spec) {
                        return spec.scale == 1;
                    });
    if (can_use_prepared_ungrouped) {
        int32_t aggregate_scalar_type = 0;
        if (!TryMapAggregateScalarType(input_type, aggregate_scalar_type)) {
            return UnsupportedExpression(aggregate_op,
                                         "prepared linear aggregate input type is not implemented: " +
                                             input_type.ToString());
        }
        auto prepared_plan = make_uniq<NativePlan>();
        prepared_plan->kind = NativePlanKind::UNGROUPED_AGGREGATE_SCAN;
        prepared_plan->types = root.types;
        prepared_plan->scan = std::move(scan);
        prepared_plan->runtime_input_count = NativeScanColumnCount(get);
        NativeAggregateSpec sum_spec;
        sum_spec.backend_spec.kind = TQEX_AGGREGATE_KIND_SUM;
        sum_spec.backend_spec.input_index =
            NumericCast<int32_t>(scan_input_index);
        sum_spec.backend_spec.scalar_type = aggregate_scalar_type;
        sum_spec.input_type = input_type;
        sum_spec.result_type = LogicalType::HUGEINT;
        prepared_plan->aggregates.push_back(sum_spec);
        bool has_affine_output = false;
        for (const auto &spec : native_plan->linear_aggregate_specs) {
            has_affine_output |= spec.offset != 0;
        }
        if (has_affine_output) {
            NativeAggregateSpec count_spec;
            count_spec.backend_spec.kind = TQEX_AGGREGATE_KIND_COUNT_VALUE;
            count_spec.backend_spec.input_index =
                NumericCast<int32_t>(scan_input_index);
            count_spec.backend_spec.scalar_type = aggregate_scalar_type;
            count_spec.input_type = input_type;
            count_spec.result_type = LogicalType::BIGINT;
            prepared_plan->aggregates.push_back(count_spec);
            prepared_plan->ungrouped_affine_outputs.reserve(
                native_plan->linear_aggregate_specs.size());
        }
        prepared_plan->aggregate_output_indices.reserve(
            native_plan->linear_aggregate_specs.size());
        for (const auto &spec : native_plan->linear_aggregate_specs) {
            prepared_plan->aggregate_output_indices.push_back(0);
            if (has_affine_output) {
                NativeUngroupedAffineAggregateOutputSpec affine;
                if (spec.offset != 0) {
                    affine.base_sum_aggregate_index = 0;
                    affine.count_aggregate_index = 1;
                    affine.constant = spec.offset;
                }
                prepared_plan->ungrouped_affine_outputs.push_back(affine);
            }
        }
        prepared_plan->supports_gpu = true;
        prepared_plan->supports_hybrid = true;
        NativePlanCandidate result;
        result.plan = std::move(prepared_plan);
        result.decision = TqexSupportDecision(
            true, TqexSupportCode::SUPPORTED,
            "complete affine SUM rewrite lowered to prepared ungrouped aggregate replay",
            "PROJECTION/PROJECTION/AGGREGATE/GET");
        return result;
    }
    native_plan->scan = std::move(scan);
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    NativePlanCandidate result;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete affine SUM rewrite lowered for one-pass native ATen execution; "
        "shared_numeric_producer_outputs=" +
            std::to_string(result.plan->linear_aggregate_specs.size()),
        "PROJECTION/PROJECTION/AGGREGATE/GET");
    return result;
}

namespace {

// Integer SUM returns HUGEINT regardless of these signed input widths. A
// lossless widening cast therefore does not change values, NULLs or the exact
// sum, and need not materialize an entire derived column. This resolver is
// deliberately SUM-only: AVG's bound argument type determines its rounding.
const Expression *TryResolveRawSignedColumnInput(const Expression &input, const LogicalGet &get) {
    const auto signed_width = [](const LogicalType &type) -> int32_t {
        switch (type.id()) {
        case LogicalTypeId::TINYINT: return 8;
        case LogicalTypeId::SMALLINT: return 16;
        case LogicalTypeId::INTEGER: return 32;
        case LogicalTypeId::BIGINT: return 64;
        default: return 0;
        }
    };
    const Expression *current = &input;
    while (current->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = current->Cast<BoundCastExpression>();
        const auto from = signed_width(cast.child->return_type);
        const auto to = signed_width(cast.return_type);
        if (cast.try_cast || !from || !to || from > to) return nullptr;
        current = cast.child.get();
    }
    if (current->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return nullptr;
    const auto &column = current->Cast<BoundColumnRefExpression>();
    if (column.depth != 0 || column.binding.table_index != get.table_index ||
        column.binding.column_index >= NativeScanColumnCount(get) ||
        current->return_type != NativeScanColumnType(get, column.binding.column_index)) return nullptr;
    return current;
}

const Expression *TryResolveRawSignedWideningSumInput(const Expression &input, const LogicalGet &get) {
    if (input.GetExpressionClass() != ExpressionClass::BOUND_CAST) return nullptr;
    return TryResolveRawSignedColumnInput(input, get);
}

bool TryResolveSignedIntegerConstant(const Expression &expression, int64_t &value) {
    const auto *stripped = StripNativeCasts(&expression);
    if (!stripped || stripped->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    return TryGetExactSignedIntegerConstant(stripped->Cast<BoundConstantExpression>(), value);
}

bool TryResolveRawSignedAffineSumInput(const BoundAggregateExpression &aggregate, const LogicalGet &get,
                                       idx_t &input_index, LogicalType &input_type, int64_t &constant) {
    if ((!StringUtil::CIEquals(aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(aggregate.function.name, "sum_no_overflow")) ||
        aggregate.children.size() != 1 || aggregate.return_type != LogicalType::HUGEINT) {
        return false;
    }
    const auto *input = StripNativeCasts(aggregate.children[0].get());
    if (!input || input->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        !IsSignedFixedWidthInteger(input->return_type)) {
        return false;
    }
    const auto &function = input->Cast<BoundFunctionExpression>();
    if ((function.function.name != "+" && function.function.name != "-") ||
        function.children.size() != 2) {
        return false;
    }
    const Expression *column_input = nullptr;
    int64_t offset = 0;
    if (function.function.name == "+" &&
        TryResolveSignedIntegerConstant(*function.children[0], offset)) {
        column_input = TryResolveRawSignedColumnInput(*function.children[1], get);
    } else if (TryResolveSignedIntegerConstant(*function.children[1], offset)) {
        column_input = TryResolveRawSignedColumnInput(*function.children[0], get);
        if (function.function.name == "-") {
            if (offset == std::numeric_limits<int64_t>::min()) return false;
            offset = -offset;
        }
    }
    if (!column_input) return false;
    const auto &column = column_input->Cast<BoundColumnRefExpression>();
    input_index = column.binding.column_index;
    input_type = NativeScanColumnType(get, input_index);
    constant = offset;
    return true;
}

} // namespace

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
    scan->table_filters = CopyNativeScanFilters(get);

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::UNGROUPED_AGGREGATE_SCAN;
    native_plan->types = root.types;
    native_plan->scan = std::move(scan);
    native_plan->runtime_input_count = native_plan->scan->output_types.size();
    // Share only numeric projection/aggregate producers. VARCHAR and
    // dedicated string-transform paths never enter this expression cache,
    // so their runtime slot numbering remains unchanged.
    native_plan->expression_cse_enabled = true;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() ||
            scan_index.GetIndex() >= native_plan->scan->output_types.size() ||
            native_plan->scan->output_types[scan_index.GetIndex()].id() !=
                LogicalTypeId::VARCHAR) {
            continue;
        }
        string filter_error;
        if (!AppendNativeStringFilter(
                *entry.second, scan_index.GetIndex(), *native_plan,
                filter_error)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE,
                filter_error,
                "PROJECTION/AGGREGATE/GET/string_filter");
            return result;
        }
    }
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
        *native_plan, get);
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
    vector<idx_t> native_aggregate_indices(aggregate_op.expressions.size(),
                                           DConstants::INVALID_INDEX);
    vector<NativeUngroupedAffineAggregateOutputSpec> affine_outputs_by_aggregate(
        aggregate_op.expressions.size());
    bool has_affine_outputs = false;
    const auto find_or_append_aggregate = [&](const NativeAggregateSpec &candidate) -> idx_t {
        for (idx_t index = 0; index < native_plan->aggregates.size(); ++index) {
            const auto &current = native_plan->aggregates[index];
            if (current.backend_spec.kind == candidate.backend_spec.kind &&
                current.backend_spec.input_index == candidate.backend_spec.input_index &&
                current.backend_spec.scalar_type == candidate.backend_spec.scalar_type &&
                current.input_type == candidate.input_type &&
                current.result_type == candidate.result_type &&
                !current.string_distinct && !candidate.string_distinct &&
                !current.decimal_product_sum && !candidate.decimal_product_sum) {
                return index;
            }
        }
        native_plan->aggregates.push_back(candidate);
        return native_plan->aggregates.size() - 1;
    };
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

        idx_t affine_input_index = DConstants::INVALID_INDEX;
        LogicalType affine_input_type;
        int64_t affine_constant = 0;
        if (TryResolveRawSignedAffineSumInput(aggregate, get, affine_input_index,
                                              affine_input_type, affine_constant)) {
            int32_t scalar_type;
            if (!TryMapAggregateScalarType(affine_input_type, scalar_type)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::UNSUPPORTED_TYPE,
                    "aggregate input type is not implemented: " + affine_input_type.ToString(),
                    "AGGREGATE/expression[" + std::to_string(aggregate_index) + "]/input");
                return result;
            }
            NativeAggregateSpec base_sum;
            base_sum.backend_spec.kind = TQEX_AGGREGATE_KIND_SUM;
            base_sum.backend_spec.input_index = NumericCast<int32_t>(affine_input_index);
            base_sum.backend_spec.scalar_type = scalar_type;
            base_sum.input_type = affine_input_type;
            base_sum.result_type = LogicalType::HUGEINT;
            const auto base_sum_index = find_or_append_aggregate(base_sum);
            native_aggregate_indices[aggregate_index] = base_sum_index;
            if (affine_constant != 0) {
                NativeAggregateSpec count_value;
                count_value.backend_spec.kind = TQEX_AGGREGATE_KIND_COUNT_VALUE;
                count_value.backend_spec.input_index = NumericCast<int32_t>(affine_input_index);
                count_value.backend_spec.scalar_type = scalar_type;
                count_value.input_type = affine_input_type;
                count_value.result_type = LogicalType::BIGINT;
                const auto count_index = find_or_append_aggregate(count_value);
                affine_outputs_by_aggregate[aggregate_index].base_sum_aggregate_index = base_sum_index;
                affine_outputs_by_aggregate[aggregate_index].count_aggregate_index = count_index;
                affine_outputs_by_aggregate[aggregate_index].constant = affine_constant;
                has_affine_outputs = true;
            }
            continue;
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
            native_aggregate_indices[aggregate_index] = find_or_append_aggregate(spec);
            continue;
        }

        const Expression *input_expression = aggregate.children[0].get();
        if (spec.backend_spec.kind == TQEX_AGGREGATE_KIND_SUM && spec.result_type == LogicalType::HUGEINT) {
            const auto *raw_sum_input = TryResolveRawSignedWideningSumInput(*input_expression, get);
            if (raw_sum_input) input_expression = raw_sum_input;
        }
        const auto &input = *input_expression;
        if (input.return_type.id() == LogicalTypeId::DECIMAL) {
            string decimal_error;
            if (TryLowerDecimalProductSum(aggregate, get, spec, decimal_error)) {
                native_aggregate_indices[aggregate_index] = find_or_append_aggregate(spec);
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
        native_aggregate_indices[aggregate_index] = find_or_append_aggregate(spec);
    }
    native_plan->aggregate_output_indices.reserve(output_indices.size());
    if (has_affine_outputs) {
        native_plan->ungrouped_affine_outputs.reserve(output_indices.size());
    }
    for (const auto aggregate_index : output_indices) {
        if (aggregate_index >= native_aggregate_indices.size() ||
            native_aggregate_indices[aggregate_index] == DConstants::INVALID_INDEX) {
            return UnsupportedExpression(root, "native aggregate output source was not lowered",
                                         "PROJECTION/AGGREGATE/output");
        }
        native_plan->aggregate_output_indices.push_back(native_aggregate_indices[aggregate_index]);
        if (has_affine_outputs) {
            native_plan->ungrouped_affine_outputs.push_back(
                affine_outputs_by_aggregate[aggregate_index]);
        }
    }
    for (const auto &spec : native_plan->aggregates) {
        if (!spec.string_distinct || spec.backend_spec.input_index < 0) {
            continue;
        }
        const auto input_index =
            NumericCast<idx_t>(spec.backend_spec.input_index);
        if (input_index < NativeScanColumnCount(get) &&
            NativeScanColumnType(get, input_index).id() ==
                LogicalTypeId::VARCHAR) {
            (void)AddPrimaryScanVarcharDictionaryRequest(
                *native_plan, get, input_index);
        }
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
            continue;
        }
        if (NativeScanOwnsIntegerComparison(*native_plan->scan,
                                            scan_index.GetIndex(), *entry.second)) {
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
                                          "complete ungrouped aggregate scan lowered for native ATen execution" +
                                              NativeExpressionCseSummary(*result.plan),
                                          "PROJECTION/AGGREGATE/GET");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
