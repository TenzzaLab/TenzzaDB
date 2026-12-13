#include "tqex_expression_c_api.h"
#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using std::string;
using std::unordered_map;
using std::vector;

struct tqex_expression_program {
    vector<tqex_expression_instruction> instructions;
    vector<tqex_expression_output_spec> outputs;
    unordered_map<int32_t, int32_t> expected_input_types;
};

namespace {

constexpr int32_t OP_COLUMN = TQEX_EXPRESSION_OPCODE_COLUMN;
constexpr int32_t OP_CONSTANT = TQEX_EXPRESSION_OPCODE_CONSTANT;
constexpr int32_t OP_ADD = TQEX_EXPRESSION_OPCODE_ADD;
constexpr int32_t OP_SUBTRACT = TQEX_EXPRESSION_OPCODE_SUBTRACT;
constexpr int32_t OP_MULTIPLY = TQEX_EXPRESSION_OPCODE_MULTIPLY;
constexpr int32_t OP_DIVIDE = TQEX_EXPRESSION_OPCODE_DIVIDE;
constexpr int32_t OP_EQUAL = TQEX_EXPRESSION_OPCODE_EQUAL;
constexpr int32_t OP_NOT_EQUAL = TQEX_EXPRESSION_OPCODE_NOT_EQUAL;
constexpr int32_t OP_LESS_THAN = TQEX_EXPRESSION_OPCODE_LESS_THAN;
constexpr int32_t OP_LESS_THAN_OR_EQUAL = TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL;
constexpr int32_t OP_GREATER_THAN = TQEX_EXPRESSION_OPCODE_GREATER_THAN;
constexpr int32_t OP_GREATER_THAN_OR_EQUAL = TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL;
constexpr int32_t OP_AND = TQEX_EXPRESSION_OPCODE_AND;
constexpr int32_t OP_OR = TQEX_EXPRESSION_OPCODE_OR;
constexpr int32_t OP_NOT = TQEX_EXPRESSION_OPCODE_NOT;
constexpr int32_t OP_CAST = TQEX_EXPRESSION_OPCODE_CAST;
constexpr int32_t OP_CASE_WHEN = TQEX_EXPRESSION_OPCODE_CASE_WHEN;
constexpr int32_t OP_EXTRACT_YEAR = TQEX_EXPRESSION_OPCODE_EXTRACT_YEAR;
constexpr int32_t OP_DATE_TRUNC_MINUTE = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE;
constexpr int32_t OP_EXTRACT_MINUTE = TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE;
constexpr int32_t OP_DECIMAL_ADD = TQEX_EXPRESSION_OPCODE_DECIMAL_ADD;
constexpr int32_t OP_DECIMAL_SUBTRACT = TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT;
constexpr int32_t OP_DECIMAL_MULTIPLY = TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY;
constexpr int32_t OP_REFERENCE = TQEX_EXPRESSION_OPCODE_REFERENCE;
constexpr int32_t OP_DATE_TRUNC_SECOND = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_SECOND;
constexpr int32_t OP_DATE_TRUNC_HOUR = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_HOUR;
constexpr int32_t OP_DATE_TRUNC_DAY = TQEX_EXPRESSION_OPCODE_DATE_TRUNC_DAY;

constexpr int64_t MICROSECONDS_PER_SECOND = 1'000'000LL;
constexpr int64_t MICROSECONDS_PER_MINUTE = 60LL * MICROSECONDS_PER_SECOND;
constexpr int64_t MICROSECONDS_PER_HOUR = 60LL * MICROSECONDS_PER_MINUTE;
constexpr int64_t MICROSECONDS_PER_DAY = 24LL * MICROSECONDS_PER_HOUR;
constexpr int64_t UNIX_EPOCH_DAY_OFFSET = 719468LL;

struct ExpressionValue {
    at::Tensor values;
    at::Tensor validity;
    int32_t scalar_type = 0;
};

struct DecimalResultMetadata {
    int32_t width = 0;
    int32_t scale = 0;
};

void CopyError(char *destination, size_t capacity, const string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? string(exception.what()) : string("unknown native exception");
}

bool IsSupportedScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_EXPRESSION_SCALAR_BOOL:
    case TQEX_EXPRESSION_SCALAR_INT32:
    case TQEX_EXPRESSION_SCALAR_INT64:
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
    case TQEX_EXPRESSION_SCALAR_DATE:
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        return true;
    default:
        return false;
    }
}

bool IsBooleanScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_EXPRESSION_SCALAR_BOOL;
}

bool IsNumericScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_EXPRESSION_SCALAR_INT32 || scalar_type == TQEX_EXPRESSION_SCALAR_INT64 ||
           scalar_type == TQEX_EXPRESSION_SCALAR_FLOAT32 || scalar_type == TQEX_EXPRESSION_SCALAR_FLOAT64;
}

bool IsTemporalScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_EXPRESSION_SCALAR_DATE || scalar_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP;
}

bool IsIntegerScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_EXPRESSION_SCALAR_INT32 || scalar_type == TQEX_EXPRESSION_SCALAR_INT64;
}

bool IsOrderedComparableScalarType(int32_t scalar_type) {
    return IsNumericScalarType(scalar_type) || IsTemporalScalarType(scalar_type);
}

bool IsDecimalArithmeticOpcode(int32_t opcode) {
    return opcode == OP_DECIMAL_ADD || opcode == OP_DECIMAL_SUBTRACT ||
           opcode == OP_DECIMAL_MULTIPLY;
}

const char *ScalarTypeName(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_EXPRESSION_SCALAR_BOOL:
        return "BOOL";
    case TQEX_EXPRESSION_SCALAR_INT32:
        return "INT32";
    case TQEX_EXPRESSION_SCALAR_INT64:
        return "INT64";
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
        return "FLOAT32";
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
        return "FLOAT64";
    case TQEX_EXPRESSION_SCALAR_DATE:
        return "DATE";
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        return "TIMESTAMP";
    default:
        return "UNKNOWN";
    }
}

const char *OpcodeName(int32_t opcode) {
    switch (opcode) {
    case OP_COLUMN:
        return "COLUMN";
    case OP_CONSTANT:
        return "CONSTANT";
    case OP_ADD:
        return "ADD";
    case OP_SUBTRACT:
        return "SUBTRACT";
    case OP_MULTIPLY:
        return "MULTIPLY";
    case OP_DIVIDE:
        return "DIVIDE";
    case OP_EQUAL:
        return "EQUAL";
    case OP_NOT_EQUAL:
        return "NOT_EQUAL";
    case OP_LESS_THAN:
        return "LESS_THAN";
    case OP_LESS_THAN_OR_EQUAL:
        return "LESS_THAN_OR_EQUAL";
    case OP_GREATER_THAN:
        return "GREATER_THAN";
    case OP_GREATER_THAN_OR_EQUAL:
        return "GREATER_THAN_OR_EQUAL";
    case OP_AND:
        return "AND";
    case OP_OR:
        return "OR";
    case OP_NOT:
        return "NOT";
    case OP_CAST:
        return "CAST";
    case OP_EXTRACT_YEAR:
        return "EXTRACT_YEAR";
    case OP_DATE_TRUNC_SECOND:
        return "DATE_TRUNC_SECOND";
    case OP_DATE_TRUNC_MINUTE:
        return "DATE_TRUNC_MINUTE";
    case OP_DATE_TRUNC_HOUR:
        return "DATE_TRUNC_HOUR";
    case OP_DATE_TRUNC_DAY:
        return "DATE_TRUNC_DAY";
    case OP_EXTRACT_MINUTE:
        return "EXTRACT_MINUTE";
    case OP_DECIMAL_ADD:
        return "DECIMAL_ADD";
    case OP_DECIMAL_SUBTRACT:
        return "DECIMAL_SUBTRACT";
    case OP_DECIMAL_MULTIPLY:
        return "DECIMAL_MULTIPLY";
    case OP_REFERENCE:
        return "REFERENCE";
    case OP_CASE_WHEN:
        return "CASE_WHEN";
    default:
        return "UNKNOWN";
    }
}

DecimalResultMetadata DecodeDecimalResultMetadata(int64_t packed) {
    const auto bits = static_cast<uint64_t>(packed);
    const auto width = static_cast<uint32_t>(bits >> 32U);
    const auto scale = static_cast<uint32_t>(bits & 0xFFFFFFFFULL);
    if (width == 0 || width > 18) {
        throw std::invalid_argument(
            "decimal result width must be between 1 and 18 for an INT64 carrier");
    }
    if (scale > width) {
        throw std::invalid_argument(
            "decimal result scale must be between 0 and its width");
    }
    return DecimalResultMetadata {static_cast<int32_t>(width),
                                  static_cast<int32_t>(scale)};
}

int64_t DecimalCarrierMaximum(int32_t width) {
    int64_t maximum = 0;
    for (int32_t digit = 0; digit < width; ++digit) {
        maximum = maximum * 10 + 9;
    }
    return maximum;
}

at::ScalarType ToAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_EXPRESSION_SCALAR_BOOL:
        return at::kBool;
    case TQEX_EXPRESSION_SCALAR_INT32:
        return at::kInt;
    case TQEX_EXPRESSION_SCALAR_INT64:
        return at::kLong;
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
        return at::kDouble;
    case TQEX_EXPRESSION_SCALAR_DATE:
        return at::kInt;
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        return at::kLong;
    default:
        throw std::invalid_argument("unsupported expression scalar type");
    }
}

at::Device ResolveDevice(int32_t device_index) {
    if (device_index == -1) {
        return at::Device(at::kCPU);
    }
    if (device_index < -1) {
        throw std::invalid_argument("device index must be -1 for CPU or non-negative for CUDA");
    }
    return at::Device(at::kCUDA, device_index);
}

at::TensorOptions ValueTensorOptions(int32_t scalar_type, const at::Device &device) {
    return at::TensorOptions().dtype(ToAtenScalarType(scalar_type)).device(device);
}

at::TensorOptions ValidityTensorOptions(const at::Device &device) {
    return at::TensorOptions().dtype(at::kBool).device(device);
}

ExpressionValue MakeEmptyValue(int32_t scalar_type, const at::Device &device, int64_t row_count) {
    return ExpressionValue {
        at::empty({row_count}, ValueTensorOptions(scalar_type, device)),
        at::empty({row_count}, ValidityTensorOptions(device)),
        scalar_type,
    };
}

ExpressionValue MakeColumnValue(const tqex_expression_column_view &view, int64_t row_count,
                                const at::Device &device) {
    if (row_count == 0) {
        return MakeEmptyValue(view.scalar_type, device, 0);
    }
    auto cpu_values = at::from_blob(
        const_cast<void *>(view.values), {row_count},
        ValueTensorOptions(view.scalar_type, at::Device(at::kCPU)));
    auto values = device.is_cpu() ? cpu_values : cpu_values.to(device);
    at::Tensor validity;
    if (view.validity) {
        auto cpu_validity = at::from_blob(
            const_cast<uint8_t *>(view.validity), {row_count},
            at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        validity = cpu_validity.to(device).to(at::kBool);
    } else {
        validity = at::ones({row_count}, ValidityTensorOptions(device));
    }
    return ExpressionValue {values, validity, view.scalar_type};
}

ExpressionValue MakeConstantValue(const tqex_expression_instruction &instruction, int64_t row_count,
                                  const at::Device &device) {
    if (row_count == 0) {
        return MakeEmptyValue(instruction.result_type, device, 0);
    }
    if (instruction.is_null != 0) {
        auto values = at::zeros({row_count}, ValueTensorOptions(instruction.result_type, device));
        auto validity = at::zeros({row_count}, ValidityTensorOptions(device));
        return ExpressionValue {values, validity, instruction.result_type};
    }
    switch (instruction.result_type) {
    case TQEX_EXPRESSION_SCALAR_BOOL: {
        auto values = at::full({row_count}, instruction.int64_value != 0, ValueTensorOptions(TQEX_EXPRESSION_SCALAR_BOOL, device));
        auto validity = at::ones({row_count}, ValidityTensorOptions(device));
        return ExpressionValue {values, validity, instruction.result_type};
    }
    case TQEX_EXPRESSION_SCALAR_INT32: {
        auto values = at::full({row_count}, static_cast<int32_t>(instruction.int64_value),
                               ValueTensorOptions(TQEX_EXPRESSION_SCALAR_INT32, device));
        auto validity = at::ones({row_count}, ValidityTensorOptions(device));
        return ExpressionValue {values, validity, instruction.result_type};
    }
    case TQEX_EXPRESSION_SCALAR_INT64: {
        auto values = at::full({row_count}, instruction.int64_value,
                               ValueTensorOptions(TQEX_EXPRESSION_SCALAR_INT64, device));
        auto validity = at::ones({row_count}, ValidityTensorOptions(device));
        return ExpressionValue {values, validity, instruction.result_type};
    }
    case TQEX_EXPRESSION_SCALAR_FLOAT32: {
        auto values = at::full({row_count}, static_cast<float>(instruction.double_value),
                               ValueTensorOptions(TQEX_EXPRESSION_SCALAR_FLOAT32, device));
        auto validity = at::ones({row_count}, ValidityTensorOptions(device));
        return ExpressionValue {values, validity, instruction.result_type};
    }
    case TQEX_EXPRESSION_SCALAR_FLOAT64: {
        auto values = at::full({row_count}, instruction.double_value,
                               ValueTensorOptions(TQEX_EXPRESSION_SCALAR_FLOAT64, device));
        auto validity = at::ones({row_count}, ValidityTensorOptions(device));
        return ExpressionValue {values, validity, instruction.result_type};
    }
    case TQEX_EXPRESSION_SCALAR_DATE: {
        auto values = at::full({row_count}, static_cast<int32_t>(instruction.int64_value),
                               ValueTensorOptions(TQEX_EXPRESSION_SCALAR_DATE, device));
        auto validity = at::ones({row_count}, ValidityTensorOptions(device));
        return ExpressionValue {values, validity, instruction.result_type};
    }
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP: {
        auto values = at::full({row_count}, instruction.int64_value,
                               ValueTensorOptions(TQEX_EXPRESSION_SCALAR_TIMESTAMP, device));
        auto validity = at::ones({row_count}, ValidityTensorOptions(device));
        return ExpressionValue {values, validity, instruction.result_type};
    }
    default:
        throw std::invalid_argument("unsupported constant result type");
    }
}

at::Tensor CastTensor(const at::Tensor &tensor, int32_t target_type) {
    return tensor.to(ToAtenScalarType(target_type));
}

ExpressionValue MakeBinaryNumericValue(const ExpressionValue &left, const ExpressionValue &right,
                                       int32_t result_type, int32_t opcode,
                                       const std::function<at::Tensor(const at::Tensor &, const at::Tensor &)> &op) {
    auto validity = left.validity.logical_and(right.validity);
    if (result_type == TQEX_EXPRESSION_SCALAR_INT32) {
        // DuckDB INTEGER arithmetic is checked. Compute in INT64 so ATen does
        // not silently wrap before the range test, and ignore payloads of SQL
        // NULL rows when deciding whether the expression overflows.
        auto wide_values = op(left.values.to(at::kLong), right.values.to(at::kLong));
        auto overflow = wide_values.lt(std::numeric_limits<int32_t>::min()) |
                        wide_values.gt(std::numeric_limits<int32_t>::max());
        if (overflow.logical_and(validity).any().item<bool>()) {
            throw std::overflow_error("INT32 arithmetic overflow");
        }
        auto values = wide_values.to(at::kInt);
        return ExpressionValue {values, validity, result_type};
    }
    auto left_values = CastTensor(left.values, result_type);
    auto right_values = CastTensor(right.values, result_type);
    auto values = op(left_values, right_values);
    if (result_type == TQEX_EXPRESSION_SCALAR_INT64) {
        at::Tensor overflow;
        if (opcode == OP_ADD) {
            overflow = at::bitwise_and(
                           at::bitwise_xor(left_values, values),
                           at::bitwise_xor(right_values, values))
                           .lt(0);
        } else if (opcode == OP_SUBTRACT) {
            overflow = at::bitwise_and(
                           at::bitwise_xor(left_values, right_values),
                           at::bitwise_xor(left_values, values))
                           .lt(0);
        } else if (opcode == OP_MULTIPLY) {
            const auto minimum = std::numeric_limits<int64_t>::min();
            auto zero_rhs = right_values.eq(0);
            auto dangerous_divide = values.eq(minimum).logical_and(right_values.eq(-1));
            auto safe_numerator = at::where(
                dangerous_divide, at::zeros_like(values), values);
            auto safe_denominator = at::where(
                zero_rhs.logical_or(dangerous_divide), at::ones_like(right_values),
                right_values);
            auto recovered = at::div(safe_numerator, safe_denominator, "trunc");
            overflow = dangerous_divide.logical_or(
                zero_rhs.logical_not().logical_and(recovered.ne(left_values)));
        } else {
            throw std::invalid_argument("unsupported checked INT64 arithmetic opcode");
        }
        if (overflow.logical_and(validity).any().item<bool>()) {
            throw std::overflow_error("INT64 arithmetic overflow");
        }
    }
    return ExpressionValue {values, validity, result_type};
}

ExpressionValue MakeDecimalBinaryValue(
    const ExpressionValue &left, const ExpressionValue &right,
    const tqex_expression_instruction &instruction) {
    if (left.scalar_type != TQEX_EXPRESSION_SCALAR_INT64 ||
        right.scalar_type != TQEX_EXPRESSION_SCALAR_INT64 ||
        instruction.result_type != TQEX_EXPRESSION_SCALAR_INT64) {
        throw std::invalid_argument(
            "decimal arithmetic requires INT64 physical carriers");
    }
    const auto metadata = DecodeDecimalResultMetadata(instruction.int64_value);
    int32_t checked_opcode = 0;
    std::function<at::Tensor(const at::Tensor &, const at::Tensor &)> operation;
    switch (instruction.opcode) {
    case OP_DECIMAL_ADD:
        checked_opcode = OP_ADD;
        operation = [](const at::Tensor &a, const at::Tensor &b) {
            return at::add(a, b);
        };
        break;
    case OP_DECIMAL_SUBTRACT:
        checked_opcode = OP_SUBTRACT;
        operation = [](const at::Tensor &a, const at::Tensor &b) {
            return at::sub(a, b);
        };
        break;
    case OP_DECIMAL_MULTIPLY:
        checked_opcode = OP_MULTIPLY;
        operation = [](const at::Tensor &a, const at::Tensor &b) {
            return at::mul(a, b);
        };
        break;
    default:
        throw std::invalid_argument("unsupported decimal arithmetic opcode");
    }

    auto result = MakeBinaryNumericValue(
        left, right, TQEX_EXPRESSION_SCALAR_INT64, checked_opcode, operation);
    const auto maximum = DecimalCarrierMaximum(metadata.width);
    const auto width_overflow = result.values.lt(-maximum).logical_or(
        result.values.gt(maximum));
    if (width_overflow.logical_and(result.validity).any().item<bool>()) {
        throw std::overflow_error(
            "DECIMAL(" + std::to_string(metadata.width) + "," +
            std::to_string(metadata.scale) + ") arithmetic overflow");
    }
    return result;
}

ExpressionValue MakeComparisonValue(const ExpressionValue &left, const ExpressionValue &right,
                                    int32_t result_type,
                                    const std::function<at::Tensor(const at::Tensor &, const at::Tensor &)> &op) {
    auto values = op(left.values, right.values);
    auto validity = left.validity.logical_and(right.validity);
    return ExpressionValue {values, validity, result_type};
}

at::Tensor FloorDivTensor(const at::Tensor &numerator, int64_t denominator) {
    return at::div(numerator, denominator, "floor");
}

ExpressionValue MakeExtractYearValue(const ExpressionValue &input, int32_t result_type) {
    if (!IsTemporalScalarType(input.scalar_type)) {
        throw std::invalid_argument("EXTRACT_YEAR requires a DATE or TIMESTAMP input");
    }
    if (!IsIntegerScalarType(result_type)) {
        throw std::invalid_argument("EXTRACT_YEAR result must be an integer type");
    }

    auto raw_values = input.values.to(at::kLong);
    const auto infinity = input.scalar_type == TQEX_EXPRESSION_SCALAR_DATE
                              ? static_cast<int64_t>(std::numeric_limits<int32_t>::max())
                              : std::numeric_limits<int64_t>::max();
    auto finite = raw_values.ne(infinity).logical_and(raw_values.ne(-infinity));
    auto validity = input.validity.logical_and(finite);
    auto day_count = at::where(finite, raw_values, at::zeros_like(raw_values));
    if (input.scalar_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
        day_count = FloorDivTensor(day_count, MICROSECONDS_PER_DAY);
    }
    day_count = day_count + UNIX_EPOCH_DAY_OFFSET;

    auto era = at::where(day_count >= 0,
                         at::div(day_count, 146097LL, "trunc"),
                         at::div(day_count - 146096LL, 146097LL, "trunc"));
    auto day_of_era = day_count - era * 146097LL;
    auto year_of_era = at::div(day_of_era - at::div(day_of_era, 1460LL, "trunc") +
                                   at::div(day_of_era, 36524LL, "trunc") -
                                   at::div(day_of_era, 146096LL, "trunc"),
                               365LL, "trunc");
    auto year = year_of_era + era * 400LL;
    auto day_of_year = day_of_era - (year_of_era * 365LL + at::div(year_of_era, 4LL, "trunc") -
                                     at::div(year_of_era, 100LL, "trunc"));
    auto month_proxy = at::div(5LL * day_of_year + 2LL, 153LL, "trunc");
    year = year + at::where(month_proxy >= 10, at::ones_like(year), at::zeros_like(year));
    auto values = CastTensor(year, result_type);
    return ExpressionValue {values, validity, result_type};
}

ExpressionValue MakeDateTruncTimestampValue(const ExpressionValue &input, int64_t step_micros,
                                            const char *op_name) {
    if (input.scalar_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
        throw std::invalid_argument(std::string(op_name) + " requires a TIMESTAMP input");
    }
    auto micros = CastTensor(input.values, TQEX_EXPRESSION_SCALAR_TIMESTAMP);
    // DuckDB preserves +/-infinity (+/-INT64_MAX) sentinels; also guard INT64_MIN
    // before floor division so eager ATen lanes never overflow signed int64.
    const auto pos_inf = std::numeric_limits<int64_t>::max();
    const auto neg_inf = -pos_inf;
    auto finite = micros.ne(pos_inf).logical_and(micros.gt(neg_inf));
    auto safe_micros = at::where(finite, micros, at::zeros_like(micros));
    auto truncated = FloorDivTensor(safe_micros, step_micros) * step_micros;
    auto values = at::where(finite, truncated, micros);
    return ExpressionValue {values, input.validity, TQEX_EXPRESSION_SCALAR_TIMESTAMP};
}

ExpressionValue MakeDateTruncDayValue(const ExpressionValue &input) {
    if (input.scalar_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
        throw std::invalid_argument("DATE_TRUNC_DAY requires a TIMESTAMP input");
    }
    auto micros = CastTensor(input.values, TQEX_EXPRESSION_SCALAR_TIMESTAMP);
    const auto pos_inf = std::numeric_limits<int64_t>::max();
    const auto neg_inf = -pos_inf;
    const auto i64_min = std::numeric_limits<int64_t>::min();
    auto finite = micros.ne(pos_inf).logical_and(micros.gt(neg_inf));
    auto safe_micros = at::where(finite, micros, at::zeros_like(micros));
    auto days = FloorDivTensor(safe_micros, MICROSECONDS_PER_DAY).to(at::kInt);
    auto date_pos_inf = at::full_like(days, std::numeric_limits<int32_t>::max());
    auto date_neg_inf = at::full_like(days, -std::numeric_limits<int32_t>::max());
    auto date_i32_min = at::full_like(days, std::numeric_limits<int32_t>::min());
    auto values = at::where(micros.eq(pos_inf), date_pos_inf,
                  at::where(micros.eq(neg_inf), date_neg_inf,
                  at::where(micros.eq(i64_min), date_i32_min, days)));
    return ExpressionValue {values, input.validity, TQEX_EXPRESSION_SCALAR_DATE};
}

ExpressionValue MakeExtractMinuteValue(const ExpressionValue &input) {
    if (input.scalar_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
        throw std::invalid_argument("EXTRACT_MINUTE requires a TIMESTAMP input");
    }
    auto micros = CastTensor(input.values, TQEX_EXPRESSION_SCALAR_TIMESTAMP);
    const auto infinity = std::numeric_limits<int64_t>::max();
    auto finite = micros.ne(infinity).logical_and(micros.ne(-infinity));
    auto safe_micros = at::where(finite, micros, at::zeros_like(micros));
    auto minute_index = FloorDivTensor(safe_micros, MICROSECONDS_PER_MINUTE);
    auto values = at::remainder(minute_index, 60).to(at::kLong);
    auto validity = input.validity.logical_and(finite);
    return ExpressionValue {values, validity, TQEX_EXPRESSION_SCALAR_INT64};
}

ExpressionValue MakeIntegerDivideValue(const ExpressionValue &left, const ExpressionValue &right,
                                       int32_t result_type) {
    auto left_values = CastTensor(left.values, result_type);
    auto right_values = CastTensor(right.values, result_type);
    auto validity = left.validity.logical_and(right.validity);
    auto zero_mask = right_values.eq(0);
    const auto minimum = result_type == TQEX_EXPRESSION_SCALAR_INT32
                             ? static_cast<int64_t>(std::numeric_limits<int32_t>::min())
                             : std::numeric_limits<int64_t>::min();
    auto overflow_mask = left_values.eq(minimum).logical_and(right_values.eq(-1));
    if (overflow_mask.logical_and(validity).any().item<bool>()) {
        throw std::overflow_error("integer division overflow");
    }
    // ATen evaluates every lane eagerly; replace both divide-by-zero and
    // MIN/-1 lanes before division even when SQL validity/selection masks them.
    auto dangerous = zero_mask.logical_or(overflow_mask);
    auto safe_numerator = at::where(overflow_mask, at::zeros_like(left_values), left_values);
    auto safe_denominator = at::where(dangerous, at::ones_like(right_values), right_values);
    auto values = at::div(safe_numerator, safe_denominator, "trunc");
    validity = validity.logical_and(zero_mask.logical_not());
    return ExpressionValue {values, validity, result_type};
}

ExpressionValue MakeFloatingDivideValue(const ExpressionValue &left, const ExpressionValue &right,
                                        int32_t result_type) {
    auto values = at::div(CastTensor(left.values, result_type), CastTensor(right.values, result_type));
    auto validity = left.validity.logical_and(right.validity);
    return ExpressionValue {values, validity, result_type};
}

ExpressionValue MakeBooleanAndValue(const ExpressionValue &left, const ExpressionValue &right) {
    auto left_true = left.validity.logical_and(left.values);
    auto right_true = right.validity.logical_and(right.values);
    auto left_false = left.validity.logical_and(left.values.logical_not());
    auto right_false = right.validity.logical_and(right.values.logical_not());
    auto true_mask = left_true.logical_and(right_true);
    auto false_mask = left_false.logical_or(right_false);
    auto validity = true_mask.logical_or(false_mask);
    auto values = true_mask;
    return ExpressionValue {values, validity, TQEX_EXPRESSION_SCALAR_BOOL};
}

ExpressionValue MakeBooleanOrValue(const ExpressionValue &left, const ExpressionValue &right) {
    auto left_true = left.validity.logical_and(left.values);
    auto right_true = right.validity.logical_and(right.values);
    auto left_false = left.validity.logical_and(left.values.logical_not());
    auto right_false = right.validity.logical_and(right.values.logical_not());
    auto true_mask = left_true.logical_or(right_true);
    auto false_mask = left_false.logical_and(right_false);
    auto validity = true_mask.logical_or(false_mask);
    auto values = true_mask;
    return ExpressionValue {values, validity, TQEX_EXPRESSION_SCALAR_BOOL};
}

ExpressionValue MakeBooleanNotValue(const ExpressionValue &input) {
    auto values = input.values.logical_not();
    auto validity = input.validity;
    return ExpressionValue {values, validity, TQEX_EXPRESSION_SCALAR_BOOL};
}

ExpressionValue MakeCaseWhenValue(const ExpressionValue &condition, const ExpressionValue &then_value,
                                  const ExpressionValue &else_value, int32_t result_type) {
    auto cond_true = condition.validity.logical_and(condition.values);
    auto values = at::where(cond_true, then_value.values, else_value.values);
    auto validity = at::where(cond_true, then_value.validity, else_value.validity);
    return ExpressionValue {values, validity, result_type};
}

void SanitizeNulls(ExpressionValue &value) {
    if (value.values.numel() == 0) {
        return;
    }
    auto zero = at::zeros_like(value.values);
    value.values = at::where(value.validity, value.values, zero);
}

void WriteValueToBuffer(const ExpressionValue &value, tqex_expression_output_view &output,
                        int64_t row_count) {
    if (row_count == 0) {
        return;
    }
    if (!output.values || !output.validity) {
        throw std::invalid_argument("output buffers must not be null when row_count is non-zero");
    }
    auto cpu_values = value.values.device().is_cpu() ? value.values : value.values.to(at::kCPU);
    auto cpu_validity = value.validity.device().is_cpu() ? value.validity : value.validity.to(at::kCPU);
    auto validity_destination = at::from_blob(
        output.validity, {row_count}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    validity_destination.copy_(cpu_validity.to(at::kByte));

    if (output.scalar_type == TQEX_EXPRESSION_SCALAR_BOOL) {
        auto destination = at::from_blob(
            output.values, {row_count},
            at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        destination.copy_(cpu_values.to(at::kByte));
        return;
    }

    auto destination = at::from_blob(
        output.values, {row_count}, ValueTensorOptions(output.scalar_type, at::Device(at::kCPU)));
    destination.copy_(cpu_values);
}

ExpressionValue EvaluateInstruction(const tqex_expression_instruction &instruction,
                                    vector<ExpressionValue> &stack,
                                    const unordered_map<int32_t, ExpressionValue> &inputs,
                                    int64_t row_count, const at::Device &device,
                                    int64_t instruction_index,
                                    vector<ExpressionValue> &memo,
                                    vector<uint8_t> &memo_valid) {
    auto pop = [&stack](const char *message) {
        if (stack.empty()) {
            throw std::invalid_argument(message);
        }
        auto value = std::move(stack.back());
        stack.pop_back();
        return value;
    };

    switch (instruction.opcode) {
    case OP_COLUMN: {
        auto found = inputs.find(instruction.input_index);
        if (found == inputs.end()) {
            throw std::invalid_argument("column input is missing");
        }
        return found->second;
    }
    case OP_CONSTANT:
        return MakeConstantValue(instruction, row_count, device);
    case OP_REFERENCE: {
        if (instruction.input_index < 0 ||
            static_cast<size_t>(instruction.input_index) >= memo.size() ||
            !memo_valid[static_cast<size_t>(instruction.input_index)]) {
            throw std::invalid_argument("expression reference target has not been evaluated");
        }
        if (instruction.input_index >= instruction_index) {
            throw std::invalid_argument("expression reference target must precede the reference");
        }
        const auto &target = memo[static_cast<size_t>(instruction.input_index)];
        if (target.scalar_type != instruction.result_type) {
            throw std::invalid_argument("expression reference target type does not match the reference");
        }
        return target;
    }
    case OP_ADD: {
        auto right = pop("ADD requires two inputs");
        auto left = pop("ADD requires two inputs");
        return MakeBinaryNumericValue(left, right, instruction.result_type, instruction.opcode,
                                      [](const at::Tensor &a, const at::Tensor &b) { return at::add(a, b); });
    }
    case OP_SUBTRACT: {
        auto right = pop("SUBTRACT requires two inputs");
        auto left = pop("SUBTRACT requires two inputs");
        return MakeBinaryNumericValue(left, right, instruction.result_type, instruction.opcode,
                                      [](const at::Tensor &a, const at::Tensor &b) { return at::sub(a, b); });
    }
    case OP_MULTIPLY: {
        auto right = pop("MULTIPLY requires two inputs");
        auto left = pop("MULTIPLY requires two inputs");
        return MakeBinaryNumericValue(left, right, instruction.result_type, instruction.opcode,
                                      [](const at::Tensor &a, const at::Tensor &b) { return at::mul(a, b); });
    }
    case OP_DECIMAL_ADD:
    case OP_DECIMAL_SUBTRACT:
    case OP_DECIMAL_MULTIPLY: {
        auto right = pop("decimal arithmetic requires two inputs");
        auto left = pop("decimal arithmetic requires two inputs");
        return MakeDecimalBinaryValue(left, right, instruction);
    }
    case OP_DIVIDE: {
        auto right = pop("DIVIDE requires two inputs");
        auto left = pop("DIVIDE requires two inputs");
        if (IsIntegerScalarType(instruction.result_type)) {
            return MakeIntegerDivideValue(left, right, instruction.result_type);
        }
        return MakeFloatingDivideValue(left, right, instruction.result_type);
    }
    case OP_EQUAL: {
        auto right = pop("EQUAL requires two inputs");
        auto left = pop("EQUAL requires two inputs");
        return MakeComparisonValue(left, right, TQEX_EXPRESSION_SCALAR_BOOL,
                                   [](const at::Tensor &a, const at::Tensor &b) { return at::eq(a, b); });
    }
    case OP_NOT_EQUAL: {
        auto right = pop("NOT_EQUAL requires two inputs");
        auto left = pop("NOT_EQUAL requires two inputs");
        return MakeComparisonValue(left, right, TQEX_EXPRESSION_SCALAR_BOOL,
                                   [](const at::Tensor &a, const at::Tensor &b) { return at::ne(a, b); });
    }
    case OP_LESS_THAN: {
        auto right = pop("LESS_THAN requires two inputs");
        auto left = pop("LESS_THAN requires two inputs");
        return MakeComparisonValue(left, right, TQEX_EXPRESSION_SCALAR_BOOL,
                                   [](const at::Tensor &a, const at::Tensor &b) { return at::lt(a, b); });
    }
    case OP_LESS_THAN_OR_EQUAL: {
        auto right = pop("LESS_THAN_OR_EQUAL requires two inputs");
        auto left = pop("LESS_THAN_OR_EQUAL requires two inputs");
        return MakeComparisonValue(left, right, TQEX_EXPRESSION_SCALAR_BOOL,
                                   [](const at::Tensor &a, const at::Tensor &b) { return at::le(a, b); });
    }
    case OP_GREATER_THAN: {
        auto right = pop("GREATER_THAN requires two inputs");
        auto left = pop("GREATER_THAN requires two inputs");
        return MakeComparisonValue(left, right, TQEX_EXPRESSION_SCALAR_BOOL,
                                   [](const at::Tensor &a, const at::Tensor &b) { return at::gt(a, b); });
    }
    case OP_GREATER_THAN_OR_EQUAL: {
        auto right = pop("GREATER_THAN_OR_EQUAL requires two inputs");
        auto left = pop("GREATER_THAN_OR_EQUAL requires two inputs");
        return MakeComparisonValue(left, right, TQEX_EXPRESSION_SCALAR_BOOL,
                                   [](const at::Tensor &a, const at::Tensor &b) { return at::ge(a, b); });
    }
    case OP_AND: {
        auto right = pop("AND requires two inputs");
        auto left = pop("AND requires two inputs");
        return MakeBooleanAndValue(left, right);
    }
    case OP_OR: {
        auto right = pop("OR requires two inputs");
        auto left = pop("OR requires two inputs");
        return MakeBooleanOrValue(left, right);
    }
    case OP_NOT: {
        auto input = pop("NOT requires one input");
        return MakeBooleanNotValue(input);
    }
    case OP_CAST: {
        auto input = pop("CAST requires one input");
        if (!IsSupportedScalarType(instruction.result_type)) {
            throw std::invalid_argument("CAST target type is unsupported");
        }
        if (!IsNumericScalarType(input.scalar_type) || !IsNumericScalarType(instruction.result_type)) {
            throw std::invalid_argument("CAST is only supported across numeric types in this slice");
        }
        auto values = CastTensor(input.values, instruction.result_type);
        return ExpressionValue {values, input.validity, instruction.result_type};
    }
    case OP_EXTRACT_YEAR: {
        auto input = pop("EXTRACT_YEAR requires one input");
        return MakeExtractYearValue(input, instruction.result_type);
    }
    case OP_DATE_TRUNC_SECOND: {
        auto input = pop("DATE_TRUNC_SECOND requires one input");
        return MakeDateTruncTimestampValue(input, MICROSECONDS_PER_SECOND, "DATE_TRUNC_SECOND");
    }
    case OP_DATE_TRUNC_MINUTE: {
        auto input = pop("DATE_TRUNC_MINUTE requires one input");
        return MakeDateTruncTimestampValue(input, MICROSECONDS_PER_MINUTE, "DATE_TRUNC_MINUTE");
    }
    case OP_DATE_TRUNC_HOUR: {
        auto input = pop("DATE_TRUNC_HOUR requires one input");
        return MakeDateTruncTimestampValue(input, MICROSECONDS_PER_HOUR, "DATE_TRUNC_HOUR");
    }
    case OP_DATE_TRUNC_DAY: {
        auto input = pop("DATE_TRUNC_DAY requires one input");
        return MakeDateTruncDayValue(input);
    }
    case OP_EXTRACT_MINUTE: {
        auto input = pop("EXTRACT_MINUTE requires one input");
        return MakeExtractMinuteValue(input);
    }
    case OP_CASE_WHEN: {
        auto else_value = pop("CASE_WHEN requires three inputs");
        auto then_value = pop("CASE_WHEN requires three inputs");
        auto condition = pop("CASE_WHEN requires three inputs");
        if (!IsBooleanScalarType(condition.scalar_type)) {
            throw std::invalid_argument("CASE_WHEN condition must be boolean");
        }
        if (then_value.scalar_type != else_value.scalar_type || then_value.scalar_type != instruction.result_type) {
            throw std::invalid_argument("CASE_WHEN branches must produce the declared result type");
        }
        return MakeCaseWhenValue(condition, then_value, else_value, instruction.result_type);
    }
    default:
        throw std::invalid_argument(string("unsupported opcode: ") + OpcodeName(instruction.opcode));
    }
}

ExpressionValue EvaluateSlice(const tqex_expression_program &program, const int64_t offset, const int64_t count,
                              const unordered_map<int32_t, ExpressionValue> &inputs, int64_t row_count,
                              const at::Device &device,
                              vector<ExpressionValue> &memo,
                              vector<uint8_t> &memo_valid) {
    vector<ExpressionValue> stack;
    stack.reserve(static_cast<size_t>(count));
    for (int64_t index = 0; index < count; index++) {
        const auto &instruction = program.instructions[static_cast<size_t>(offset + index)];
        const auto absolute_index = offset + index;
        auto value = EvaluateInstruction(instruction, stack, inputs, row_count, device,
                                         absolute_index, memo, memo_valid);
        stack.push_back(std::move(value));
        memo[static_cast<size_t>(absolute_index)] = stack.back();
        memo_valid[static_cast<size_t>(absolute_index)] = 1;
    }
    if (stack.size() != 1) {
        throw std::invalid_argument("malformed expression program leaves an invalid stack depth");
    }
    return std::move(stack.back());
}

unordered_map<int32_t, ExpressionValue> BuildInputValues(const tqex_expression_program &program,
                                                         const tqex_expression_column_view *inputs,
                                                         int64_t input_count, int64_t row_count,
                                                         const at::Device &device) {
    unordered_map<int32_t, ExpressionValue> result;
    result.reserve(program.expected_input_types.size());
    for (const auto &entry : program.expected_input_types) {
        if (entry.first < 0 || entry.first >= input_count) {
            throw std::invalid_argument("program references an input column index that is not provided");
        }
        const auto &view = inputs[entry.first];
        if (view.scalar_type != entry.second) {
            throw std::invalid_argument(string("input column type mismatch for index ") +
                                        std::to_string(entry.first));
        }
        if (row_count > 0 && !view.values) {
            throw std::invalid_argument("input values must not be null when row_count is non-zero");
        }
        result.emplace(entry.first, MakeColumnValue(view, row_count, device));
    }
    return result;
}

int32_t ExpressionTypeFromBatchColumn(const TqexBatchColumn &column) {
    switch (column.scalar_type) {
    case TQEX_BATCH_SCALAR_INT32:
        if (column.values.defined() && column.values.scalar_type() == at::kInt) {
            return TQEX_EXPRESSION_SCALAR_INT32;
        }
        break;
    case TQEX_BATCH_SCALAR_INT64:
        if (column.values.defined() && column.values.scalar_type() == at::kLong) {
            return TQEX_EXPRESSION_SCALAR_INT64;
        }
        break;
    case TQEX_BATCH_SCALAR_FLOAT32:
        if (column.values.defined() && column.values.scalar_type() == at::kFloat) {
            return TQEX_EXPRESSION_SCALAR_FLOAT32;
        }
        break;
    case TQEX_BATCH_SCALAR_FLOAT64:
        if (column.values.defined() && column.values.scalar_type() == at::kDouble) {
            return TQEX_EXPRESSION_SCALAR_FLOAT64;
        }
        break;
    case TQEX_BATCH_SCALAR_BOOL:
        if (column.values.defined() && column.values.scalar_type() == at::kBool) {
            return TQEX_EXPRESSION_SCALAR_BOOL;
        }
        break;
    default:
        break;
    }
    throw std::invalid_argument("unsupported resident expression input type");
}

bool BatchColumnMatchesExpressionType(const TqexBatchColumn &column,
                                      int32_t expected_type) {
    const auto actual_type = ExpressionTypeFromBatchColumn(column);
    return actual_type == expected_type ||
           (expected_type == TQEX_EXPRESSION_SCALAR_DATE &&
            actual_type == TQEX_EXPRESSION_SCALAR_INT32) ||
           (expected_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP &&
            actual_type == TQEX_EXPRESSION_SCALAR_INT64);
}

int32_t BatchTypeFromExpressionType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_EXPRESSION_SCALAR_INT32:
        return TQEX_BATCH_SCALAR_INT32;
    case TQEX_EXPRESSION_SCALAR_INT64:
        return TQEX_BATCH_SCALAR_INT64;
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
        return TQEX_BATCH_SCALAR_FLOAT32;
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
        return TQEX_BATCH_SCALAR_FLOAT64;
    case TQEX_EXPRESSION_SCALAR_BOOL:
        return TQEX_BATCH_SCALAR_BOOL;
    case TQEX_EXPRESSION_SCALAR_DATE:
        return TQEX_BATCH_SCALAR_INT32;
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        return TQEX_BATCH_SCALAR_INT64;
    default:
        throw std::invalid_argument("unsupported resident expression output type");
    }
}

unordered_map<int32_t, ExpressionValue> BuildResidentInputValues(
    const tqex_expression_program &program, const tqex_batch_state &batch,
    const int32_t *input_slots, int64_t input_count) {
    unordered_map<int32_t, ExpressionValue> result;
    result.reserve(program.expected_input_types.size());
    if (!batch.selection.defined() || batch.selection.scalar_type() != at::kBool ||
        batch.selection.device() != batch.device ||
        batch.selection.numel() != batch.row_count) {
        throw std::invalid_argument("resident expression batch selection is invalid");
    }
    for (const auto &entry : program.expected_input_types) {
        if (entry.first < 0 || entry.first >= input_count) {
            throw std::invalid_argument("program references an unmapped resident input index");
        }
        const auto slot = input_slots[entry.first];
        if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
            throw std::out_of_range("resident expression input slot is out of range");
        }
        const auto &column = batch.columns[static_cast<size_t>(slot)];
        if (!BatchColumnMatchesExpressionType(column, entry.second)) {
            throw std::invalid_argument("resident expression input type mismatch");
        }
        if (column.values.device() != batch.device ||
            column.values.numel() != batch.row_count ||
            !column.validity.defined() ||
            column.validity.scalar_type() != at::kBool ||
            column.validity.device() != batch.device ||
            column.validity.numel() != batch.row_count) {
            throw std::invalid_argument(
                "resident expression input physical layout is invalid");
        }
        auto validity = column.validity.logical_and(batch.selection);
        result.emplace(entry.first,
                       ExpressionValue {column.values, std::move(validity), entry.second});
    }
    return result;
}

void ValidateOutputViews(const tqex_expression_program &program, tqex_expression_output_view *outputs,
                         int64_t output_count, int64_t row_count) {
    if (output_count != static_cast<int64_t>(program.outputs.size())) {
        throw std::invalid_argument("output count does not match the program definition");
    }
    for (int64_t output_index = 0; output_index < output_count; output_index++) {
        const auto &program_output = program.outputs[static_cast<size_t>(output_index)];
        const auto &view = outputs[output_index];
        if (view.scalar_type != program_output.result_type) {
            throw std::invalid_argument("output scalar type does not match the program definition");
        }
        if (row_count > 0 && (!view.values || !view.validity)) {
            throw std::invalid_argument("output buffers must not be null when row_count is non-zero");
        }
    }
}

} // namespace

extern "C" uint32_t tqex_expression_c_api_version(void) {
    return TQEX_EXPRESSION_C_API_VERSION;
}

extern "C" int32_t tqex_expression_backend_available(int32_t device_index, char *error,
                                                      size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        const auto device = ResolveDevice(device_index);
        auto probe = at::ones({1}, at::TensorOptions().dtype(at::kDouble).device(device));
        (void)probe.sum().item<double>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native backend error");
        return 0;
    }
}

extern "C" int32_t tqex_expression_program_create(
    const tqex_expression_instruction *instructions, int64_t instruction_count,
    const tqex_expression_output_spec *outputs, int64_t output_count, tqex_expression_program **program,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!program) {
            throw std::invalid_argument("program output pointer must not be null");
        }
        *program = nullptr;
        if (!instructions || instruction_count <= 0) {
            throw std::invalid_argument("instruction stream must not be empty");
        }
        if (!outputs || output_count <= 0) {
            throw std::invalid_argument("program must define at least one output");
        }

        auto created = std::make_unique<tqex_expression_program>();
        created->instructions.assign(instructions, instructions + instruction_count);
        created->outputs.assign(outputs, outputs + output_count);

        for (const auto &output : created->outputs) {
            if (output.instruction_offset < 0 || output.instruction_count <= 0 ||
                output.instruction_offset + output.instruction_count > instruction_count) {
                throw std::invalid_argument("output slice is out of range");
            }
            if (!IsSupportedScalarType(output.result_type)) {
                throw std::invalid_argument("output type is unsupported");
            }
        }

        for (size_t instruction_index = 0;
             instruction_index < created->instructions.size(); ++instruction_index) {
            const auto &instruction = created->instructions[instruction_index];
            if (!IsSupportedScalarType(instruction.result_type)) {
                throw std::invalid_argument(string("unsupported result type in instruction ") +
                                            OpcodeName(instruction.opcode));
            }
            if (instruction.opcode == OP_CONSTANT && instruction.is_null != 0 && instruction.is_null != 1) {
                throw std::invalid_argument("constant null flag must be 0 or 1");
            }
            if (IsDecimalArithmeticOpcode(instruction.opcode)) {
                if (instruction.result_type != TQEX_EXPRESSION_SCALAR_INT64) {
                    throw std::invalid_argument(
                        "decimal arithmetic result must use an INT64 physical carrier");
                }
                (void)DecodeDecimalResultMetadata(instruction.int64_value);
            }
            if (instruction.opcode == OP_REFERENCE) {
                if (instruction.input_index < 0 ||
                    static_cast<size_t>(instruction.input_index) >=
                        created->instructions.size()) {
                    throw std::invalid_argument(
                        "expression reference target is out of range");
                }
                if (static_cast<size_t>(instruction.input_index) >=
                    instruction_index) {
                    throw std::invalid_argument(
                        "expression reference target must precede the reference");
                }
                if (created->instructions[static_cast<size_t>(instruction.input_index)]
                        .result_type != instruction.result_type) {
                    throw std::invalid_argument(
                        "expression reference target type does not match the reference");
                }
            }
        }

        for (size_t output_index = 0; output_index < created->outputs.size();
             ++output_index) {
            const auto &output = created->outputs[output_index];
            vector<int32_t> stack;
            stack.reserve(static_cast<size_t>(output.instruction_count));
            for (int64_t index = 0; index < output.instruction_count; index++) {
                const auto absolute_index = output.instruction_offset + index;
                const auto &instruction = created->instructions[static_cast<size_t>(absolute_index)];
                switch (instruction.opcode) {
                case OP_COLUMN:
                    if (instruction.input_index < 0) {
                        throw std::invalid_argument("column input index must be non-negative");
                    }
                    if (!IsSupportedScalarType(instruction.result_type)) {
                        throw std::invalid_argument("column result type is unsupported");
                    }
                    if (auto existing = created->expected_input_types.find(instruction.input_index);
                        existing != created->expected_input_types.end()) {
                        if (existing->second != instruction.result_type) {
                            throw std::invalid_argument(string("input column type mismatch for index ") +
                                                        std::to_string(instruction.input_index) + ": expected " +
                                                        ScalarTypeName(existing->second) + ", got " +
                                                        ScalarTypeName(instruction.result_type));
                        }
                    } else {
                        created->expected_input_types.emplace(instruction.input_index, instruction.result_type);
                    }
                    stack.push_back(instruction.result_type);
                    break;
                case OP_CONSTANT:
                    if (instruction.result_type == TQEX_EXPRESSION_SCALAR_BOOL) {
                        if (instruction.int64_value != 0 && instruction.int64_value != 1) {
                            throw std::invalid_argument("boolean constants must use int64_value 0 or 1");
                        }
                    }
                    stack.push_back(instruction.result_type);
                    break;
                case OP_REFERENCE:
                    if (instruction.input_index < output.instruction_offset ||
                        instruction.input_index >= absolute_index) {
                        bool target_is_in_prior_output = false;
                        for (size_t prior_output_index = 0;
                             prior_output_index < output_index;
                             ++prior_output_index) {
                            const auto &prior_output =
                                created->outputs[prior_output_index];
                            if (instruction.input_index >=
                                    prior_output.instruction_offset &&
                                instruction.input_index <
                                    prior_output.instruction_offset +
                                        prior_output.instruction_count) {
                                target_is_in_prior_output = true;
                                break;
                            }
                        }
                        if (!target_is_in_prior_output) {
                            throw std::invalid_argument(
                                "expression reference target is not available before this output");
                        }
                    }
                    stack.push_back(instruction.result_type);
                    break;
                case OP_ADD:
                case OP_SUBTRACT:
                case OP_MULTIPLY:
                case OP_DIVIDE: {
                    if (stack.size() < 2) {
                        throw std::invalid_argument("binary arithmetic op underflow");
                    }
                    const auto right = stack.back();
                    stack.pop_back();
                    const auto left = stack.back();
                    stack.pop_back();
                    if (left != right || left != instruction.result_type || !IsNumericScalarType(left)) {
                        throw std::invalid_argument("binary arithmetic op requires matching numeric operand types");
                    }
                    stack.push_back(instruction.result_type);
                    break;
                }
                case OP_DECIMAL_ADD:
                case OP_DECIMAL_SUBTRACT:
                case OP_DECIMAL_MULTIPLY: {
                    if (stack.size() < 2) {
                        throw std::invalid_argument(
                            "decimal arithmetic op underflow");
                    }
                    const auto right = stack.back();
                    stack.pop_back();
                    const auto left = stack.back();
                    stack.pop_back();
                    if (left != TQEX_EXPRESSION_SCALAR_INT64 ||
                        right != TQEX_EXPRESSION_SCALAR_INT64 ||
                        instruction.result_type !=
                            TQEX_EXPRESSION_SCALAR_INT64) {
                        throw std::invalid_argument(
                            "decimal arithmetic requires matching INT64 physical carriers");
                    }
                    stack.push_back(TQEX_EXPRESSION_SCALAR_INT64);
                    break;
                }
                case OP_EQUAL:
                case OP_NOT_EQUAL: {
                    if (stack.size() < 2) {
                        throw std::invalid_argument("comparison op underflow");
                    }
                    const auto right = stack.back();
                    stack.pop_back();
                    const auto left = stack.back();
                    stack.pop_back();
                    if (left != right || !IsSupportedScalarType(left)) {
                        throw std::invalid_argument("comparison op requires matching operand types");
                    }
                    stack.push_back(TQEX_EXPRESSION_SCALAR_BOOL);
                    break;
                }
                case OP_LESS_THAN:
                case OP_LESS_THAN_OR_EQUAL:
                case OP_GREATER_THAN:
                case OP_GREATER_THAN_OR_EQUAL: {
                    if (stack.size() < 2) {
                        throw std::invalid_argument("comparison op underflow");
                    }
                    const auto right = stack.back();
                    stack.pop_back();
                    const auto left = stack.back();
                    stack.pop_back();
                    if (left != right || !IsOrderedComparableScalarType(left)) {
                        throw std::invalid_argument("ordered comparison requires matching comparable operands");
                    }
                    stack.push_back(TQEX_EXPRESSION_SCALAR_BOOL);
                    break;
                }
                case OP_AND:
                case OP_OR: {
                    if (stack.size() < 2) {
                        throw std::invalid_argument("boolean op underflow");
                    }
                    const auto right = stack.back();
                    stack.pop_back();
                    const auto left = stack.back();
                    stack.pop_back();
                    if (!IsBooleanScalarType(left) || !IsBooleanScalarType(right)) {
                        throw std::invalid_argument("boolean op requires boolean operands");
                    }
                    stack.push_back(TQEX_EXPRESSION_SCALAR_BOOL);
                    break;
                }
                case OP_NOT: {
                    if (stack.empty()) {
                        throw std::invalid_argument("NOT underflow");
                    }
                    const auto input = stack.back();
                    stack.pop_back();
                    if (!IsBooleanScalarType(input)) {
                        throw std::invalid_argument("NOT requires a boolean operand");
                    }
                    stack.push_back(TQEX_EXPRESSION_SCALAR_BOOL);
                    break;
                }
                case OP_CAST: {
                    if (stack.empty()) {
                        throw std::invalid_argument("CAST underflow");
                    }
                    const auto input = stack.back();
                    stack.pop_back();
                    if (!IsNumericScalarType(input) || !IsNumericScalarType(instruction.result_type)) {
                        throw std::invalid_argument("CAST is only supported among numeric types");
                    }
                    stack.push_back(instruction.result_type);
                    break;
                }
                case OP_EXTRACT_YEAR: {
                    if (stack.empty()) {
                        throw std::invalid_argument("EXTRACT_YEAR underflow");
                    }
                    const auto input = stack.back();
                    stack.pop_back();
                    if (!IsTemporalScalarType(input)) {
                        throw std::invalid_argument("EXTRACT_YEAR requires a DATE or TIMESTAMP operand");
                    }
                    if (!IsIntegerScalarType(instruction.result_type)) {
                        throw std::invalid_argument("EXTRACT_YEAR result must be an integer type");
                    }
                    stack.push_back(instruction.result_type);
                    break;
                }
                case OP_DATE_TRUNC_SECOND:
                case OP_DATE_TRUNC_MINUTE:
                case OP_DATE_TRUNC_HOUR: {
                    if (stack.empty()) {
                        throw std::invalid_argument(
                            std::string(OpcodeName(instruction.opcode)) + " underflow");
                    }
                    const auto input = stack.back();
                    stack.pop_back();
                    if (input != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
                        instruction.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
                        throw std::invalid_argument(
                            std::string(OpcodeName(instruction.opcode)) +
                            " requires a TIMESTAMP operand and result");
                    }
                    stack.push_back(instruction.result_type);
                    break;
                }
                case OP_DATE_TRUNC_DAY: {
                    if (stack.empty()) {
                        throw std::invalid_argument("DATE_TRUNC_DAY underflow");
                    }
                    const auto input = stack.back();
                    stack.pop_back();
                    if (input != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
                        instruction.result_type != TQEX_EXPRESSION_SCALAR_DATE) {
                        throw std::invalid_argument(
                            "DATE_TRUNC_DAY requires a TIMESTAMP operand and DATE result");
                    }
                    stack.push_back(instruction.result_type);
                    break;
                }
                case OP_EXTRACT_MINUTE: {
                    if (stack.empty()) {
                        throw std::invalid_argument("EXTRACT_MINUTE underflow");
                    }
                    const auto input = stack.back();
                    stack.pop_back();
                    if (input != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
                        instruction.result_type != TQEX_EXPRESSION_SCALAR_INT64) {
                        throw std::invalid_argument(
                            "EXTRACT_MINUTE requires a TIMESTAMP operand and INT64 result");
                    }
                    stack.push_back(instruction.result_type);
                    break;
                }
                case OP_CASE_WHEN: {
                    if (stack.size() < 3) {
                        throw std::invalid_argument("CASE_WHEN underflow");
                    }
                    const auto else_type = stack.back();
                    stack.pop_back();
                    const auto then_type = stack.back();
                    stack.pop_back();
                    const auto condition = stack.back();
                    stack.pop_back();
                    if (!IsBooleanScalarType(condition)) {
                        throw std::invalid_argument("CASE_WHEN condition must be boolean");
                    }
                    if (then_type != else_type || then_type != instruction.result_type) {
                        throw std::invalid_argument("CASE_WHEN branches must share the declared result type");
                    }
                    stack.push_back(instruction.result_type);
                    break;
                }
                default:
                    throw std::invalid_argument(string("unsupported opcode: ") + OpcodeName(instruction.opcode));
                }
            }
            if (stack.size() != 1 || stack.back() != output.result_type) {
                throw std::invalid_argument("output slice does not resolve to the declared result type");
            }
        }

        *program = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown expression program creation error");
        return 1;
    }
}

extern "C" int32_t tqex_expression_program_evaluate(
    const tqex_expression_program *program, const tqex_expression_column_view *inputs, int64_t input_count,
    int64_t row_count, int32_t device_index, tqex_expression_output_view *outputs, int64_t output_count,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!program) {
            throw std::invalid_argument("program must not be null");
        }
        if (input_count < 0) {
            throw std::invalid_argument("input count must be non-negative");
        }
        if (output_count < 0) {
            throw std::invalid_argument("output count must be non-negative");
        }
        if (row_count < 0) {
            throw std::invalid_argument("row count must be non-negative");
        }
        if (!outputs && output_count > 0) {
            throw std::invalid_argument("output view array must not be null");
        }
        if (!inputs && input_count > 0) {
            throw std::invalid_argument("input view array must not be null");
        }

        ValidateOutputViews(*program, outputs, output_count, row_count);
        if (row_count == 0) {
            return 0;
        }

        const auto device = ResolveDevice(device_index);
        auto input_values = BuildInputValues(*program, inputs, input_count, row_count, device);
        vector<ExpressionValue> memo(program->instructions.size());
        vector<uint8_t> memo_valid(program->instructions.size(), 0);

        for (int64_t output_index = 0; output_index < output_count; output_index++) {
            const auto &program_output = program->outputs[static_cast<size_t>(output_index)];
            auto result = EvaluateSlice(*program, program_output.instruction_offset, program_output.instruction_count,
                                        input_values, row_count, device, memo, memo_valid);
            if (result.scalar_type != program_output.result_type) {
                throw std::invalid_argument("evaluated output type does not match its declared type");
            }
            SanitizeNulls(result);
            WriteValueToBuffer(result, outputs[output_index], row_count);
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown expression evaluation error");
        return 1;
    }
}

extern "C" int32_t tqex_expression_program_evaluate_batch(
    const tqex_expression_program *program, tqex_batch_state *batch,
    const int32_t *input_slots, int64_t input_count, int32_t *output_slots,
    int64_t output_slots_capacity, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!program || !batch) {
            throw std::invalid_argument("expression program and resident batch must not be null");
        }
        if (input_count < 0 || (input_count > 0 && !input_slots)) {
            throw std::invalid_argument("resident expression input mapping is invalid");
        }
        const auto output_count = static_cast<int64_t>(program->outputs.size());
        if (output_slots_capacity < output_count || (output_count > 0 && !output_slots)) {
            throw std::invalid_argument("resident expression output slot buffer is too small");
        }
        auto inputs = BuildResidentInputValues(*program, *batch, input_slots, input_count);
        vector<ExpressionValue> memo(program->instructions.size());
        vector<uint8_t> memo_valid(program->instructions.size(), 0);
        for (int64_t output_index = 0; output_index < output_count; output_index++) {
            const auto &program_output = program->outputs[static_cast<size_t>(output_index)];
            auto result = EvaluateSlice(*program, program_output.instruction_offset,
                                        program_output.instruction_count, inputs,
                                        batch->row_count, batch->device, memo,
                                        memo_valid);
            if (result.scalar_type != program_output.result_type) {
                throw std::invalid_argument("resident expression output type mismatch");
            }
            SanitizeNulls(result);
            if (batch->columns.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                throw std::overflow_error("resident batch column count exceeds int32 range");
            }
            TqexBatchColumn column;
            column.scalar_type = BatchTypeFromExpressionType(result.scalar_type);
            column.values = std::move(result.values);
            column.validity = std::move(result.validity);
            output_slots[output_index] = static_cast<int32_t>(batch->columns.size());
            batch->columns.push_back(std::move(column));
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown resident expression evaluation error");
        return 1;
    }
}

extern "C" void tqex_expression_program_destroy(tqex_expression_program *program) {
    delete program;
}
