#include "tqex_fused_expression_c_api.h"
#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int64_t MICROSECONDS_PER_SECOND = 1'000'000LL;
constexpr int64_t MICROSECONDS_PER_MINUTE = 60LL * MICROSECONDS_PER_SECOND;
constexpr int64_t MICROSECONDS_PER_HOUR = 60LL * MICROSECONDS_PER_MINUTE;
constexpr int64_t MICROSECONDS_PER_DAY = 24LL * MICROSECONDS_PER_HOUR;
constexpr int64_t UNIX_EPOCH_DAY_OFFSET = 719468LL;

struct ScalarValue {
    int32_t type = 0;
    bool valid = false;
    int64_t integer = 0;
    double floating = 0.0;
};

struct OwnedFilterClause {
    int32_t kind = 0;
    int32_t column_index = -1;
    int32_t compare_kind = 0;
    int32_t scalar_type = 0;
    int32_t left_index = -1;
    int32_t right_index = -1;
    ScalarValue scalar;
    std::vector<ScalarValue> in_values;
};

struct tqex_fused_expression_program_impl {
    std::vector<OwnedFilterClause> filter_clauses;
    int32_t filter_root_index = -1;
    std::unordered_map<int32_t, int32_t> filter_input_types;
    std::vector<tqex_expression_instruction> expression_instructions;
    std::vector<tqex_expression_output_spec> expression_outputs;
    std::unordered_map<int32_t, int32_t> expression_input_types;
};

void CopyError(char *destination, size_t capacity, const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what()) : std::string("unknown native exception");
}

bool IsExpressionType(int32_t type) {
    return type >= TQEX_EXPRESSION_SCALAR_BOOL && type <= TQEX_EXPRESSION_SCALAR_TIMESTAMP;
}

bool IsExpressionIntegerType(int32_t type) {
    return type == TQEX_EXPRESSION_SCALAR_BOOL || type == TQEX_EXPRESSION_SCALAR_INT32 ||
           type == TQEX_EXPRESSION_SCALAR_INT64 || type == TQEX_EXPRESSION_SCALAR_DATE ||
           type == TQEX_EXPRESSION_SCALAR_TIMESTAMP;
}

bool IsExpressionNumericType(int32_t type) {
    return type == TQEX_EXPRESSION_SCALAR_INT32 || type == TQEX_EXPRESSION_SCALAR_INT64 ||
           type == TQEX_EXPRESSION_SCALAR_FLOAT32 || type == TQEX_EXPRESSION_SCALAR_FLOAT64;
}

bool IsExpressionTemporalType(int32_t type) {
    return type == TQEX_EXPRESSION_SCALAR_DATE || type == TQEX_EXPRESSION_SCALAR_TIMESTAMP;
}

int32_t ExpressionTypeForFilterType(int32_t type) {
    switch (type) {
    case TQEX_FILTER_SCALAR_INT32:
        return TQEX_EXPRESSION_SCALAR_INT32;
    case TQEX_FILTER_SCALAR_INT64:
        return TQEX_EXPRESSION_SCALAR_INT64;
    case TQEX_FILTER_SCALAR_FLOAT32:
        return TQEX_EXPRESSION_SCALAR_FLOAT32;
    case TQEX_FILTER_SCALAR_FLOAT64:
        return TQEX_EXPRESSION_SCALAR_FLOAT64;
    case TQEX_FILTER_SCALAR_DATE:
        return TQEX_EXPRESSION_SCALAR_DATE;
    case TQEX_FILTER_SCALAR_TIMESTAMP:
        return TQEX_EXPRESSION_SCALAR_TIMESTAMP;
    default:
        throw std::invalid_argument("unsupported fused filter scalar type");
    }
}

int32_t ExpressionTypeForBatchColumn(const TqexBatchColumn &column) {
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
    throw std::invalid_argument("unsupported resident fused-expression input type");
}

bool BatchColumnMatchesExpressionType(const TqexBatchColumn &column, int32_t expected_type) {
    const auto actual_type = ExpressionTypeForBatchColumn(column);
    return actual_type == expected_type ||
           (expected_type == TQEX_EXPRESSION_SCALAR_DATE &&
            actual_type == TQEX_EXPRESSION_SCALAR_INT32) ||
           (expected_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP &&
            actual_type == TQEX_EXPRESSION_SCALAR_INT64);
}

int32_t BatchTypeForExpressionType(int32_t type) {
    switch (type) {
    case TQEX_EXPRESSION_SCALAR_BOOL:
        return TQEX_BATCH_SCALAR_BOOL;
    case TQEX_EXPRESSION_SCALAR_INT32:
        return TQEX_BATCH_SCALAR_INT32;
    case TQEX_EXPRESSION_SCALAR_INT64:
        return TQEX_BATCH_SCALAR_INT64;
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
        return TQEX_BATCH_SCALAR_FLOAT32;
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
        return TQEX_BATCH_SCALAR_FLOAT64;
    case TQEX_EXPRESSION_SCALAR_DATE:
        return TQEX_BATCH_SCALAR_INT32;
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        return TQEX_BATCH_SCALAR_INT64;
    default:
        throw std::invalid_argument("unsupported fused-expression output type");
    }
}

at::ScalarType AtenTypeForExpressionType(int32_t type) {
    switch (type) {
    case TQEX_EXPRESSION_SCALAR_BOOL:
        return at::kBool;
    case TQEX_EXPRESSION_SCALAR_INT32:
    case TQEX_EXPRESSION_SCALAR_DATE:
        return at::kInt;
    case TQEX_EXPRESSION_SCALAR_INT64:
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        return at::kLong;
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
        return at::kDouble;
    default:
        throw std::invalid_argument("unsupported fused-expression ATen type");
    }
}

ScalarValue IntegerValue(int32_t type, int64_t value, bool valid = true) {
    return ScalarValue {type, valid, value, static_cast<double>(value)};
}

ScalarValue FloatingValue(int32_t type, double value, bool valid = true) {
    return ScalarValue {type, valid, static_cast<int64_t>(value), value};
}

ScalarValue NullValue(int32_t type) {
    return IsExpressionIntegerType(type) ? IntegerValue(type, 0, false)
                                         : FloatingValue(type, 0.0, false);
}

ScalarValue CastValue(const ScalarValue &value, int32_t target_type) {
    if (!value.valid) {
        return NullValue(target_type);
    }
    if (IsExpressionIntegerType(target_type)) {
        const auto integer = IsExpressionIntegerType(value.type)
                                 ? value.integer
                                 : static_cast<int64_t>(value.floating);
        return IntegerValue(target_type, integer);
    }
    const auto floating = IsExpressionIntegerType(value.type)
                              ? static_cast<double>(value.integer)
                              : value.floating;
    return FloatingValue(target_type, floating);
}

ScalarValue CopyFilterLiteral(const void *pointer, int32_t filter_type) {
    if (!pointer) {
        throw std::invalid_argument("fused filter literal pointer is null");
    }
    const auto expression_type = ExpressionTypeForFilterType(filter_type);
    switch (filter_type) {
    case TQEX_FILTER_SCALAR_INT32:
    case TQEX_FILTER_SCALAR_DATE:
        return IntegerValue(expression_type, *static_cast<const int32_t *>(pointer));
    case TQEX_FILTER_SCALAR_INT64:
    case TQEX_FILTER_SCALAR_TIMESTAMP:
        return IntegerValue(expression_type, *static_cast<const int64_t *>(pointer));
    case TQEX_FILTER_SCALAR_FLOAT32:
        return FloatingValue(expression_type, *static_cast<const float *>(pointer));
    case TQEX_FILTER_SCALAR_FLOAT64:
        return FloatingValue(expression_type, *static_cast<const double *>(pointer));
    default:
        throw std::invalid_argument("unsupported fused filter literal type");
    }
}

void RegisterExpectedType(std::unordered_map<int32_t, int32_t> &types, int32_t index,
                          int32_t type, const char *label) {
    if (index < 0 || static_cast<uint32_t>(index) >= TQEX_FUSED_EXPRESSION_MAX_INPUTS) {
        throw std::invalid_argument(std::string(label) + " input index is out of range");
    }
    const auto found = types.find(index);
    if (found != types.end() && found->second != type) {
        throw std::invalid_argument(std::string(label) + " input uses inconsistent scalar types");
    }
    types[index] = type;
}

void ValidateAndCopyFilters(const tqex_filter_clause *clauses, int64_t clause_count,
                            int32_t root_index, tqex_fused_expression_program_impl &program) {
    if (clause_count < 0 ||
        static_cast<uint64_t>(clause_count) > TQEX_FUSED_EXPRESSION_MAX_FILTER_CLAUSES) {
        throw std::invalid_argument("fused filter clause count is out of range");
    }
    if (clause_count == 0) {
        if (root_index != -1) {
            throw std::invalid_argument("empty fused filter requires root index -1");
        }
        return;
    }
    if (!clauses) {
        throw std::invalid_argument("fused filter clauses must not be null");
    }
    if (root_index < 0 || root_index >= clause_count) {
        throw std::invalid_argument("fused filter root index is out of range");
    }
    program.filter_clauses.reserve(static_cast<size_t>(clause_count));
    for (int64_t index = 0; index < clause_count; ++index) {
        const auto &source = clauses[index];
        OwnedFilterClause target;
        target.kind = source.kind;
        target.column_index = source.column_index;
        target.compare_kind = source.compare_kind;
        target.scalar_type = source.scalar_type;
        target.left_index = source.left_index;
        target.right_index = source.right_index;
        switch (source.kind) {
        case TQEX_FILTER_CLAUSE_COMPARE:
            if (source.column_index < 0 || source.compare_kind < TQEX_FILTER_COMPARE_EQ ||
                source.compare_kind > TQEX_FILTER_COMPARE_GE) {
                throw std::invalid_argument("invalid fused comparison clause");
            }
            target.scalar = CopyFilterLiteral(source.scalar_value, source.scalar_type);
            RegisterExpectedType(program.filter_input_types, source.column_index,
                                 ExpressionTypeForFilterType(source.scalar_type), "filter");
            break;
        case TQEX_FILTER_CLAUSE_IS_NULL:
        case TQEX_FILTER_CLAUSE_IS_NOT_NULL:
            if (source.column_index < 0) {
                throw std::invalid_argument("invalid fused null-check clause");
            }
            RegisterExpectedType(program.filter_input_types, source.column_index,
                                 ExpressionTypeForFilterType(source.scalar_type), "filter");
            break;
        case TQEX_FILTER_CLAUSE_IN:
            if (source.column_index < 0 || source.in_value_count < 0 ||
                (source.in_value_count > 0 && !source.in_values)) {
                throw std::invalid_argument("invalid fused IN clause");
            }
            if (source.in_value_count > 64) {
                throw std::invalid_argument("fused IN clause exceeds 64 values");
            }
            target.in_values.reserve(static_cast<size_t>(source.in_value_count));
            for (int64_t value = 0; value < source.in_value_count; ++value) {
                const auto width = source.scalar_type == TQEX_FILTER_SCALAR_INT32 ||
                                           source.scalar_type == TQEX_FILTER_SCALAR_DATE
                                       ? sizeof(int32_t)
                                   : source.scalar_type == TQEX_FILTER_SCALAR_FLOAT32
                                       ? sizeof(float)
                                       : sizeof(int64_t);
                const auto *pointer = static_cast<const uint8_t *>(source.in_values) + value * width;
                target.in_values.push_back(CopyFilterLiteral(pointer, source.scalar_type));
            }
            RegisterExpectedType(program.filter_input_types, source.column_index,
                                 ExpressionTypeForFilterType(source.scalar_type), "filter");
            break;
        case TQEX_FILTER_CLAUSE_AND:
        case TQEX_FILTER_CLAUSE_OR:
            if (source.left_index < 0 || source.right_index < 0 ||
                source.left_index >= index || source.right_index >= index) {
                throw std::invalid_argument("fused logical filter children must precede the parent");
            }
            break;
        default:
            throw std::invalid_argument("unsupported fused filter clause kind");
        }
        program.filter_clauses.push_back(std::move(target));
    }
    program.filter_root_index = root_index;
}

void ValidateExpressionSlice(const tqex_fused_expression_program_impl &program, int64_t offset,
                             int64_t count, int32_t result_type) {
    if (offset < 0 || count <= 0 || offset + count >
                                           static_cast<int64_t>(program.expression_instructions.size())) {
        throw std::invalid_argument("fused expression output slice is out of range");
    }
    std::vector<int32_t> stack;
    stack.reserve(static_cast<size_t>(count));
    auto pop = [&stack](const char *message) {
        if (stack.empty()) {
            throw std::invalid_argument(message);
        }
        const auto type = stack.back();
        stack.pop_back();
        return type;
    };
    for (int64_t index = offset; index < offset + count; ++index) {
        const auto &instruction = program.expression_instructions[static_cast<size_t>(index)];
        if (!IsExpressionType(instruction.result_type)) {
            throw std::invalid_argument("fused expression instruction has unsupported type");
        }
        switch (instruction.opcode) {
        case TQEX_EXPRESSION_OPCODE_COLUMN:
        case TQEX_EXPRESSION_OPCODE_CONSTANT:
            stack.push_back(instruction.result_type);
            break;
        case TQEX_EXPRESSION_OPCODE_NOT:
        case TQEX_EXPRESSION_OPCODE_CAST:
        case TQEX_EXPRESSION_OPCODE_EXTRACT_YEAR:
            (void)pop("fused unary expression is missing its input");
            stack.push_back(instruction.result_type);
            break;
        case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_SECOND:
        case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE:
        case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_HOUR: {
            const auto input = pop("fused DATE_TRUNC is missing its input");
            if (input != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
                instruction.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
                throw std::invalid_argument(
                    "fused DATE_TRUNC requires TIMESTAMP input and TIMESTAMP result");
            }
            stack.push_back(instruction.result_type);
            break;
        }
        case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_DAY: {
            const auto input = pop("fused DATE_TRUNC_DAY is missing its input");
            if (input != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
                instruction.result_type != TQEX_EXPRESSION_SCALAR_DATE) {
                throw std::invalid_argument(
                    "fused DATE_TRUNC_DAY requires TIMESTAMP input and DATE result");
            }
            stack.push_back(instruction.result_type);
            break;
        }
        case TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE: {
            const auto input = pop("fused EXTRACT_MINUTE is missing its input");
            if (input != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
                instruction.result_type != TQEX_EXPRESSION_SCALAR_INT64) {
                throw std::invalid_argument(
                    "fused EXTRACT_MINUTE requires TIMESTAMP input and INT64 result");
            }
            stack.push_back(instruction.result_type);
            break;
        }
        case TQEX_EXPRESSION_OPCODE_CASE_WHEN:
            (void)pop("fused CASE expression is missing ELSE");
            (void)pop("fused CASE expression is missing THEN");
            (void)pop("fused CASE expression is missing condition");
            stack.push_back(instruction.result_type);
            break;
        case TQEX_EXPRESSION_OPCODE_ADD:
        case TQEX_EXPRESSION_OPCODE_SUBTRACT:
        case TQEX_EXPRESSION_OPCODE_MULTIPLY:
        case TQEX_EXPRESSION_OPCODE_DIVIDE:
        case TQEX_EXPRESSION_OPCODE_EQUAL:
        case TQEX_EXPRESSION_OPCODE_NOT_EQUAL:
        case TQEX_EXPRESSION_OPCODE_LESS_THAN:
        case TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL:
        case TQEX_EXPRESSION_OPCODE_GREATER_THAN:
        case TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL:
        case TQEX_EXPRESSION_OPCODE_AND:
        case TQEX_EXPRESSION_OPCODE_OR:
            (void)pop("fused binary expression is missing its right input");
            (void)pop("fused binary expression is missing its left input");
            stack.push_back(instruction.result_type);
            break;
        default:
            throw std::invalid_argument("fused expression opcode is unsupported");
        }
    }
    if (stack.size() != 1 || stack.back() != result_type) {
        throw std::invalid_argument("fused expression slice leaves an invalid result type or stack depth");
    }
}

void ValidateAndCopyExpressions(const tqex_expression_instruction *instructions,
                                int64_t instruction_count,
                                const tqex_expression_output_spec *outputs,
                                int64_t output_count,
                                tqex_fused_expression_program_impl &program) {
    if (instruction_count < 0 || output_count < 0 ||
        static_cast<uint64_t>(instruction_count) > TQEX_FUSED_EXPRESSION_MAX_INSTRUCTIONS ||
        static_cast<uint64_t>(output_count) > TQEX_FUSED_EXPRESSION_MAX_OUTPUTS) {
        throw std::invalid_argument("fused expression program size is out of range");
    }
    if ((instruction_count > 0 && !instructions) || (output_count > 0 && !outputs)) {
        throw std::invalid_argument("fused expression buffers must not be null");
    }
    if ((instruction_count == 0) != (output_count == 0)) {
        throw std::invalid_argument("fused expression instructions and outputs must both be empty or non-empty");
    }
    if (instruction_count > 0) {
        program.expression_instructions.assign(instructions, instructions + instruction_count);
        program.expression_outputs.assign(outputs, outputs + output_count);
    }
    for (const auto &instruction : program.expression_instructions) {
        if (instruction.opcode == TQEX_EXPRESSION_OPCODE_COLUMN) {
            RegisterExpectedType(program.expression_input_types, instruction.input_index,
                                 instruction.result_type, "expression");
        }
    }
    for (const auto &output : program.expression_outputs) {
        if (!IsExpressionType(output.result_type)) {
            throw std::invalid_argument("fused expression output has unsupported type");
        }
        ValidateExpressionSlice(program, output.instruction_offset, output.instruction_count,
                                output.result_type);
    }
}

ScalarValue LoadColumnValue(const TqexBatchColumn &column, int32_t expected_type, int64_t row) {
    if (!BatchColumnMatchesExpressionType(column, expected_type)) {
        throw std::invalid_argument("resident fused-expression input type mismatch");
    }
    const bool valid = column.validity.data_ptr<bool>()[row];
    switch (expected_type) {
    case TQEX_EXPRESSION_SCALAR_BOOL:
        return IntegerValue(expected_type, column.values.data_ptr<bool>()[row] ? 1 : 0, valid);
    case TQEX_EXPRESSION_SCALAR_INT32:
    case TQEX_EXPRESSION_SCALAR_DATE:
        return IntegerValue(expected_type, column.values.data_ptr<int32_t>()[row], valid);
    case TQEX_EXPRESSION_SCALAR_INT64:
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        return IntegerValue(expected_type, column.values.data_ptr<int64_t>()[row], valid);
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
        return FloatingValue(expected_type, column.values.data_ptr<float>()[row], valid);
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
        return FloatingValue(expected_type, column.values.data_ptr<double>()[row], valid);
    default:
        throw std::invalid_argument("unsupported fused-expression input type");
    }
}

bool CompareValues(const ScalarValue &left, const ScalarValue &right, int32_t compare_kind) {
    if (left.type != right.type) {
        throw std::invalid_argument("fused comparison operands use different scalar types");
    }
    if (IsExpressionIntegerType(left.type)) {
        switch (compare_kind) {
        case TQEX_FILTER_COMPARE_EQ:
            return left.integer == right.integer;
        case TQEX_FILTER_COMPARE_NE:
            return left.integer != right.integer;
        case TQEX_FILTER_COMPARE_LT:
            return left.integer < right.integer;
        case TQEX_FILTER_COMPARE_LE:
            return left.integer <= right.integer;
        case TQEX_FILTER_COMPARE_GT:
            return left.integer > right.integer;
        case TQEX_FILTER_COMPARE_GE:
            return left.integer >= right.integer;
        default:
            throw std::invalid_argument("unsupported fused comparison kind");
        }
    }
    switch (compare_kind) {
    case TQEX_FILTER_COMPARE_EQ:
        return left.floating == right.floating;
    case TQEX_FILTER_COMPARE_NE:
        return left.floating != right.floating;
    case TQEX_FILTER_COMPARE_LT:
        return left.floating < right.floating;
    case TQEX_FILTER_COMPARE_LE:
        return left.floating <= right.floating;
    case TQEX_FILTER_COMPARE_GT:
        return left.floating > right.floating;
    case TQEX_FILTER_COMPARE_GE:
        return left.floating >= right.floating;
    default:
        throw std::invalid_argument("unsupported fused comparison kind");
    }
}

bool EvaluateFilterRow(const tqex_fused_expression_program_impl &program,
                       const tqex_batch_state &batch, const int32_t *slots,
                       int64_t slot_count, int64_t row, std::vector<uint8_t> &results) {
    if (program.filter_clauses.empty()) {
        return true;
    }
    for (size_t index = 0; index < program.filter_clauses.size(); ++index) {
        const auto &clause = program.filter_clauses[index];
        switch (clause.kind) {
        case TQEX_FILTER_CLAUSE_COMPARE: {
            if (clause.column_index >= slot_count) {
                throw std::invalid_argument("fused filter input slot is missing");
            }
            const auto slot = slots[clause.column_index];
            if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
                throw std::invalid_argument("fused filter input slot is out of range");
            }
            const auto value = LoadColumnValue(batch.columns[static_cast<size_t>(slot)],
                                               ExpressionTypeForFilterType(clause.scalar_type), row);
            results[index] = value.valid && CompareValues(value, clause.scalar, clause.compare_kind);
            break;
        }
        case TQEX_FILTER_CLAUSE_IS_NULL:
        case TQEX_FILTER_CLAUSE_IS_NOT_NULL: {
            if (clause.column_index >= slot_count) {
                throw std::invalid_argument("fused null-check input slot is missing");
            }
            const auto slot = slots[clause.column_index];
            if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
                throw std::invalid_argument("fused null-check input slot is out of range");
            }
            const auto &column = batch.columns[static_cast<size_t>(slot)];
            const bool valid = column.validity.data_ptr<bool>()[row];
            results[index] = clause.kind == TQEX_FILTER_CLAUSE_IS_NULL ? !valid : valid;
            break;
        }
        case TQEX_FILTER_CLAUSE_IN: {
            if (clause.column_index >= slot_count) {
                throw std::invalid_argument("fused IN input slot is missing");
            }
            const auto slot = slots[clause.column_index];
            if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
                throw std::invalid_argument("fused IN input slot is out of range");
            }
            const auto value = LoadColumnValue(batch.columns[static_cast<size_t>(slot)],
                                               ExpressionTypeForFilterType(clause.scalar_type), row);
            bool match = false;
            if (value.valid) {
                for (const auto &candidate : clause.in_values) {
                    if (CompareValues(value, candidate, TQEX_FILTER_COMPARE_EQ)) {
                        match = true;
                        break;
                    }
                }
            }
            results[index] = match;
            break;
        }
        case TQEX_FILTER_CLAUSE_AND:
            results[index] = results[static_cast<size_t>(clause.left_index)] &&
                             results[static_cast<size_t>(clause.right_index)];
            break;
        case TQEX_FILTER_CLAUSE_OR:
            results[index] = results[static_cast<size_t>(clause.left_index)] ||
                             results[static_cast<size_t>(clause.right_index)];
            break;
        default:
            throw std::invalid_argument("unsupported fused filter clause kind");
        }
    }
    return results[static_cast<size_t>(program.filter_root_index)] != 0;
}

int64_t FloorDivide(int64_t numerator, int64_t denominator) {
    const auto quotient = numerator / denominator;
    const auto remainder = numerator % denominator;
    return quotient - ((remainder != 0 && ((remainder < 0) != (denominator < 0))) ? 1 : 0);
}

int64_t ExtractYear(int64_t raw, int32_t input_type) {
    auto day_count = input_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP
                         ? FloorDivide(raw, MICROSECONDS_PER_DAY)
                         : raw;
    day_count += UNIX_EPOCH_DAY_OFFSET;
    const auto era = day_count >= 0 ? day_count / 146097 : (day_count - 146096) / 146097;
    const auto day_of_era = day_count - era * 146097;
    const auto year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36524 - day_of_era / 146096) /
        365;
    auto year = year_of_era + era * 400;
    const auto day_of_year =
        day_of_era - (year_of_era * 365 + year_of_era / 4 - year_of_era / 100);
    const auto month_proxy = (5 * day_of_year + 2) / 153;
    year += month_proxy >= 10 ? 1 : 0;
    return year;
}

ScalarValue MakeConstant(const tqex_expression_instruction &instruction) {
    if (instruction.is_null != 0) {
        return NullValue(instruction.result_type);
    }
    if (IsExpressionIntegerType(instruction.result_type)) {
        return IntegerValue(instruction.result_type, instruction.int64_value);
    }
    return FloatingValue(instruction.result_type, instruction.double_value);
}

ScalarValue BooleanAnd(const ScalarValue &left, const ScalarValue &right) {
    const bool left_true = left.valid && left.integer != 0;
    const bool right_true = right.valid && right.integer != 0;
    const bool left_false = left.valid && left.integer == 0;
    const bool right_false = right.valid && right.integer == 0;
    const bool true_value = left_true && right_true;
    const bool false_value = left_false || right_false;
    return IntegerValue(TQEX_EXPRESSION_SCALAR_BOOL, true_value ? 1 : 0,
                        true_value || false_value);
}

ScalarValue BooleanOr(const ScalarValue &left, const ScalarValue &right) {
    const bool left_true = left.valid && left.integer != 0;
    const bool right_true = right.valid && right.integer != 0;
    const bool left_false = left.valid && left.integer == 0;
    const bool right_false = right.valid && right.integer == 0;
    const bool true_value = left_true || right_true;
    const bool false_value = left_false && right_false;
    return IntegerValue(TQEX_EXPRESSION_SCALAR_BOOL, true_value ? 1 : 0,
                        true_value || false_value);
}

int64_t SignedInt64FromBits(uint64_t bits) {
    int64_t result = 0;
    static_assert(sizeof(result) == sizeof(bits));
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

int64_t WrappedIntegerBinary(int32_t type, int32_t opcode, int64_t left, int64_t right) {
    if (type == TQEX_EXPRESSION_SCALAR_INT32) {
        const auto result = opcode == TQEX_EXPRESSION_OPCODE_ADD
                                ? left + right
                            : opcode == TQEX_EXPRESSION_OPCODE_SUBTRACT
                                ? left - right
                                : left * right;
        if (result < std::numeric_limits<int32_t>::min() ||
            result > std::numeric_limits<int32_t>::max()) {
            throw std::overflow_error("INT32 arithmetic overflow");
        }
        return result;
    }
    const auto minimum = std::numeric_limits<int64_t>::min();
    const auto maximum = std::numeric_limits<int64_t>::max();
    bool overflow = false;
    if (opcode == TQEX_EXPRESSION_OPCODE_ADD) {
        overflow = (right > 0 && left > maximum - right) ||
                   (right < 0 && left < minimum - right);
    } else if (opcode == TQEX_EXPRESSION_OPCODE_SUBTRACT) {
        overflow = (right > 0 && left < minimum + right) ||
                   (right < 0 && left > maximum + right);
    } else if (opcode == TQEX_EXPRESSION_OPCODE_MULTIPLY) {
        if (left > 0) {
            overflow = right > 0 ? left > maximum / right
                                 : right < minimum / left;
        } else if (left < 0) {
            overflow = right > 0 ? left < minimum / right
                                 : right < maximum / left;
        }
    } else {
        throw std::invalid_argument("unsupported checked INT64 arithmetic opcode");
    }
    if (overflow) {
        throw std::overflow_error("INT64 arithmetic overflow");
    }
    const auto lhs = static_cast<uint64_t>(left);
    const auto rhs = static_cast<uint64_t>(right);
    const auto bits = opcode == TQEX_EXPRESSION_OPCODE_ADD
                          ? lhs + rhs
                      : opcode == TQEX_EXPRESSION_OPCODE_SUBTRACT
                          ? lhs - rhs
                          : lhs * rhs;
    return SignedInt64FromBits(bits);
}

ScalarValue EvaluateExpressionInstruction(const tqex_expression_instruction &instruction,
                                          const tqex_batch_state &batch,
                                          const int32_t *input_slots,
                                          int64_t input_count, int64_t row,
                                          std::vector<ScalarValue> &stack) {
    auto pop = [&stack](const char *message) {
        if (stack.empty()) {
            throw std::invalid_argument(message);
        }
        auto value = stack.back();
        stack.pop_back();
        return value;
    };
    switch (instruction.opcode) {
    case TQEX_EXPRESSION_OPCODE_COLUMN: {
        if (instruction.input_index < 0 || instruction.input_index >= input_count) {
            throw std::invalid_argument("fused expression input slot is missing");
        }
        const auto slot = input_slots[instruction.input_index];
        if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
            throw std::invalid_argument("fused expression input slot is out of range");
        }
        return LoadColumnValue(batch.columns[static_cast<size_t>(slot)], instruction.result_type,
                               row);
    }
    case TQEX_EXPRESSION_OPCODE_CONSTANT:
        return MakeConstant(instruction);
    case TQEX_EXPRESSION_OPCODE_ADD:
    case TQEX_EXPRESSION_OPCODE_SUBTRACT:
    case TQEX_EXPRESSION_OPCODE_MULTIPLY:
    case TQEX_EXPRESSION_OPCODE_DIVIDE: {
        auto right = CastValue(pop("fused arithmetic is missing its right input"),
                               instruction.result_type);
        auto left = CastValue(pop("fused arithmetic is missing its left input"),
                              instruction.result_type);
        if (!left.valid || !right.valid) {
            return NullValue(instruction.result_type);
        }
        if (IsExpressionIntegerType(instruction.result_type)) {
            if (instruction.opcode == TQEX_EXPRESSION_OPCODE_DIVIDE && right.integer == 0) {
                return NullValue(instruction.result_type);
            }
            switch (instruction.opcode) {
            case TQEX_EXPRESSION_OPCODE_ADD:
            case TQEX_EXPRESSION_OPCODE_SUBTRACT:
            case TQEX_EXPRESSION_OPCODE_MULTIPLY:
                return IntegerValue(
                    instruction.result_type,
                    WrappedIntegerBinary(instruction.result_type, instruction.opcode,
                                         left.integer, right.integer));
            default:
                const auto minimum =
                    instruction.result_type == TQEX_EXPRESSION_SCALAR_INT32
                        ? static_cast<int64_t>(std::numeric_limits<int32_t>::min())
                        : std::numeric_limits<int64_t>::min();
                if (left.integer == minimum && right.integer == -1) {
                    throw std::overflow_error("integer division overflow");
                }
                return IntegerValue(instruction.result_type, left.integer / right.integer);
            }
        }
        switch (instruction.opcode) {
        case TQEX_EXPRESSION_OPCODE_ADD:
            return FloatingValue(instruction.result_type, left.floating + right.floating);
        case TQEX_EXPRESSION_OPCODE_SUBTRACT:
            return FloatingValue(instruction.result_type, left.floating - right.floating);
        case TQEX_EXPRESSION_OPCODE_MULTIPLY:
            return FloatingValue(instruction.result_type, left.floating * right.floating);
        default:
            return FloatingValue(instruction.result_type, left.floating / right.floating);
        }
    }
    case TQEX_EXPRESSION_OPCODE_EQUAL:
    case TQEX_EXPRESSION_OPCODE_NOT_EQUAL:
    case TQEX_EXPRESSION_OPCODE_LESS_THAN:
    case TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL:
    case TQEX_EXPRESSION_OPCODE_GREATER_THAN:
    case TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL: {
        const auto right = pop("fused comparison is missing its right input");
        const auto left = pop("fused comparison is missing its left input");
        if (!left.valid || !right.valid) {
            return NullValue(TQEX_EXPRESSION_SCALAR_BOOL);
        }
        const auto filter_compare = instruction.opcode - TQEX_EXPRESSION_OPCODE_EQUAL +
                                    TQEX_FILTER_COMPARE_EQ;
        return IntegerValue(TQEX_EXPRESSION_SCALAR_BOOL,
                            CompareValues(left, right, filter_compare) ? 1 : 0);
    }
    case TQEX_EXPRESSION_OPCODE_AND: {
        const auto right = pop("fused AND is missing its right input");
        const auto left = pop("fused AND is missing its left input");
        return BooleanAnd(left, right);
    }
    case TQEX_EXPRESSION_OPCODE_OR: {
        const auto right = pop("fused OR is missing its right input");
        const auto left = pop("fused OR is missing its left input");
        return BooleanOr(left, right);
    }
    case TQEX_EXPRESSION_OPCODE_NOT: {
        auto value = pop("fused NOT is missing its input");
        value.integer = value.integer == 0 ? 1 : 0;
        value.type = TQEX_EXPRESSION_SCALAR_BOOL;
        return value;
    }
    case TQEX_EXPRESSION_OPCODE_CAST:
        return CastValue(pop("fused CAST is missing its input"), instruction.result_type);
    case TQEX_EXPRESSION_OPCODE_CASE_WHEN: {
        const auto else_value = pop("fused CASE is missing ELSE");
        const auto then_value = pop("fused CASE is missing THEN");
        const auto condition = pop("fused CASE is missing condition");
        return condition.valid && condition.integer != 0 ? then_value : else_value;
    }
    case TQEX_EXPRESSION_OPCODE_EXTRACT_YEAR: {
        const auto input = pop("fused EXTRACT_YEAR is missing its input");
        if (!input.valid) {
            return NullValue(instruction.result_type);
        }
        const auto infinity = input.type == TQEX_EXPRESSION_SCALAR_DATE
                                  ? static_cast<int64_t>(std::numeric_limits<int32_t>::max())
                                  : std::numeric_limits<int64_t>::max();
        if (input.integer == infinity || input.integer == -infinity) {
            return NullValue(instruction.result_type);
        }
        return IntegerValue(instruction.result_type, ExtractYear(input.integer, input.type));
    }
    case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_SECOND:
    case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE:
    case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_HOUR: {
        const auto input = pop("fused DATE_TRUNC is missing its input");
        if (!input.valid) {
            return NullValue(TQEX_EXPRESSION_SCALAR_TIMESTAMP);
        }
        const auto infinity = std::numeric_limits<int64_t>::max();
        if (input.integer == infinity || input.integer <= -infinity) {
            return IntegerValue(TQEX_EXPRESSION_SCALAR_TIMESTAMP, input.integer);
        }
        const int64_t step = (instruction.opcode == TQEX_EXPRESSION_OPCODE_DATE_TRUNC_SECOND)
                                 ? MICROSECONDS_PER_SECOND
                                 : ((instruction.opcode == TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE)
                                        ? MICROSECONDS_PER_MINUTE
                                        : MICROSECONDS_PER_HOUR);
        return IntegerValue(TQEX_EXPRESSION_SCALAR_TIMESTAMP,
                            FloorDivide(input.integer, step) * step);
    }
    case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_DAY: {
        const auto input = pop("fused DATE_TRUNC_DAY is missing its input");
        if (!input.valid) {
            return NullValue(TQEX_EXPRESSION_SCALAR_DATE);
        }
        const auto pos_inf = std::numeric_limits<int64_t>::max();
        if (input.integer == pos_inf) {
            return IntegerValue(TQEX_EXPRESSION_SCALAR_DATE, std::numeric_limits<int32_t>::max());
        }
        if (input.integer == -pos_inf) {
            return IntegerValue(TQEX_EXPRESSION_SCALAR_DATE, -std::numeric_limits<int32_t>::max());
        }
        if (input.integer == std::numeric_limits<int64_t>::min()) {
            return IntegerValue(TQEX_EXPRESSION_SCALAR_DATE, std::numeric_limits<int32_t>::min());
        }
        return IntegerValue(TQEX_EXPRESSION_SCALAR_DATE,
                            FloorDivide(input.integer, MICROSECONDS_PER_DAY));
    }
    case TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE: {
        const auto input = pop("fused EXTRACT_MINUTE is missing its input");
        if (!input.valid) {
            return NullValue(TQEX_EXPRESSION_SCALAR_INT64);
        }
        const auto infinity = std::numeric_limits<int64_t>::max();
        if (input.integer == infinity || input.integer == -infinity) {
            return NullValue(TQEX_EXPRESSION_SCALAR_INT64);
        }
        const auto minute_index =
            FloorDivide(input.integer, MICROSECONDS_PER_MINUTE);
        auto minute = minute_index % 60;
        if (minute < 0) {
            minute += 60;
        }
        return IntegerValue(TQEX_EXPRESSION_SCALAR_INT64, minute);
    }
    default:
        throw std::invalid_argument("unsupported fused expression opcode");
    }
}

ScalarValue EvaluateExpressionSlice(const tqex_fused_expression_program_impl &program,
                                    const tqex_expression_output_spec &output,
                                    const tqex_batch_state &batch,
                                    const int32_t *input_slots, int64_t input_count,
                                    int64_t row, std::vector<ScalarValue> &stack) {
    stack.clear();
    stack.reserve(static_cast<size_t>(output.instruction_count));
    for (int64_t index = output.instruction_offset;
         index < output.instruction_offset + output.instruction_count; ++index) {
        auto value = EvaluateExpressionInstruction(
            program.expression_instructions[static_cast<size_t>(index)], batch, input_slots,
            input_count, row, stack);
        stack.push_back(value);
    }
    if (stack.size() != 1) {
        throw std::invalid_argument("fused expression evaluation leaves an invalid stack depth");
    }
    return stack.back();
}

void StoreColumnValue(TqexBatchColumn &column, int32_t type, int64_t row,
                      const ScalarValue &value) {
    column.validity.data_ptr<bool>()[row] = value.valid;
    switch (type) {
    case TQEX_EXPRESSION_SCALAR_BOOL:
        column.values.data_ptr<bool>()[row] = value.valid && value.integer != 0;
        break;
    case TQEX_EXPRESSION_SCALAR_INT32:
    case TQEX_EXPRESSION_SCALAR_DATE:
        column.values.data_ptr<int32_t>()[row] = value.valid ? static_cast<int32_t>(value.integer) : 0;
        break;
    case TQEX_EXPRESSION_SCALAR_INT64:
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        column.values.data_ptr<int64_t>()[row] = value.valid ? value.integer : 0;
        break;
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
        column.values.data_ptr<float>()[row] = value.valid ? static_cast<float>(value.floating) : 0.0F;
        break;
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
        column.values.data_ptr<double>()[row] = value.valid ? value.floating : 0.0;
        break;
    default:
        throw std::invalid_argument("unsupported fused-expression output type");
    }
}

void ValidateMappedInputs(const std::unordered_map<int32_t, int32_t> &expected,
                          const tqex_batch_state &batch, const int32_t *slots,
                          int64_t slot_count, const char *label) {
    if (!expected.empty() && !slots) {
        throw std::invalid_argument(std::string(label) + " input slots must not be null");
    }
    for (const auto &entry : expected) {
        if (entry.first < 0 || entry.first >= slot_count) {
            throw std::invalid_argument(std::string(label) + " input slot is missing");
        }
        const auto slot = slots[entry.first];
        if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
            throw std::invalid_argument(std::string(label) + " input slot is out of range");
        }
        if (!BatchColumnMatchesExpressionType(batch.columns[static_cast<size_t>(slot)],
                                              entry.second)) {
            throw std::invalid_argument(std::string(label) + " input slot type mismatch");
        }
        const auto &column = batch.columns[static_cast<size_t>(slot)];
        if (column.values.device() != batch.device ||
            column.values.numel() != batch.row_count ||
            !column.validity.defined() ||
            column.validity.scalar_type() != at::kBool ||
            column.validity.device() != batch.device ||
            column.validity.numel() != batch.row_count) {
            throw std::invalid_argument(std::string(label) +
                                        " input slot physical layout is invalid");
        }
    }
}

} // namespace

struct tqex_fused_expression_program : tqex_fused_expression_program_impl {
};

extern "C" uint32_t tqex_fused_expression_c_api_version(void) {
    return TQEX_FUSED_EXPRESSION_C_API_VERSION;
}

extern "C" int32_t tqex_fused_expression_backend_available(int32_t device_index,
                                                             char *error,
                                                             size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (device_index != -1) {
            CopyError(error, error_capacity,
                      "no portable fused-expression provider is registered for this accelerator");
            return 0;
        }
        auto probe = at::ones({1}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
        (void)probe.sum().item<float>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity, "unknown fused-expression backend error");
        return 0;
    }
}

extern "C" int32_t tqex_fused_expression_program_create(
    const tqex_filter_clause *filter_clauses, int64_t filter_clause_count,
    int32_t filter_root_index,
    const tqex_expression_instruction *expression_instructions,
    int64_t expression_instruction_count,
    const tqex_expression_output_spec *expression_outputs,
    int64_t expression_output_count,
    tqex_fused_expression_program **program, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (program) {
        *program = nullptr;
    }
    try {
        if (!program) {
            throw std::invalid_argument("fused expression output program pointer is null");
        }
        if (filter_clause_count == 0 && expression_output_count == 0) {
            throw std::invalid_argument("fused expression program must contain a filter or output");
        }
        auto result = std::make_unique<tqex_fused_expression_program>();
        ValidateAndCopyFilters(filter_clauses, filter_clause_count, filter_root_index, *result);
        ValidateAndCopyExpressions(expression_instructions, expression_instruction_count,
                                   expression_outputs, expression_output_count, *result);
        *program = result.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return -1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown fused-expression creation error");
        return -1;
    }
}

extern "C" int32_t tqex_fused_expression_program_evaluate_batch(
    tqex_fused_expression_program *program, tqex_batch_state *batch,
    const int32_t *filter_input_slots, int64_t filter_input_count,
    const int32_t *expression_input_slots, int64_t expression_input_count,
    int32_t *output_slots, int64_t output_slots_capacity, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!program || !batch) {
            throw std::invalid_argument("fused expression program and batch must not be null");
        }
        if (filter_input_count < 0 || expression_input_count < 0 || output_slots_capacity < 0) {
            throw std::invalid_argument("fused expression slot count must be non-negative");
        }
        if (output_slots_capacity < static_cast<int64_t>(program->expression_outputs.size()) ||
            (!program->expression_outputs.empty() && !output_slots)) {
            throw std::invalid_argument("fused expression output slot capacity is too small");
        }
        if (!batch->selection.defined() ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.device() != batch->device ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument("fused expression batch selection is invalid");
        }
        ValidateMappedInputs(program->filter_input_types, *batch, filter_input_slots,
                             filter_input_count, "filter");
        ValidateMappedInputs(program->expression_input_types, *batch, expression_input_slots,
                             expression_input_count, "expression");
        if (!batch->device.is_cpu()) {
            throw std::runtime_error(
                "no fused-expression provider is registered for this accelerator");
        }

        const auto first_output_slot = batch->columns.size();
        batch->columns.reserve(first_output_slot + program->expression_outputs.size());
        for (const auto &output : program->expression_outputs) {
            TqexBatchColumn column;
            column.scalar_type = BatchTypeForExpressionType(output.result_type);
            column.values = at::empty(
                {batch->row_count},
                at::TensorOptions().dtype(AtenTypeForExpressionType(output.result_type)).device(batch->device));
            column.validity = at::empty(
                {batch->row_count},
                at::TensorOptions().dtype(at::kBool).device(batch->device));
            output_slots[batch->columns.size() - first_output_slot] =
                static_cast<int32_t>(batch->columns.size());
            batch->columns.push_back(std::move(column));
        }

        // Row evaluation may throw after earlier rows have already changed.
        batch->selection_pristine = false;
        auto *selection = batch->selection.data_ptr<bool>();
        at::parallel_for(0, batch->row_count, 1024, [&](int64_t begin, int64_t end) {
            std::vector<uint8_t> filter_results(program->filter_clauses.size());
            std::vector<ScalarValue> expression_stack;
            for (int64_t row = begin; row < end; ++row) {
                const bool predicate = EvaluateFilterRow(*program, *batch, filter_input_slots,
                                                         filter_input_count, row, filter_results);
                selection[row] = selection[row] && predicate;
                if (!selection[row]) {
                    for (size_t output_index = 0;
                         output_index < program->expression_outputs.size(); ++output_index) {
                        const auto result_type =
                            program->expression_outputs[output_index].result_type;
                        StoreColumnValue(batch->columns[first_output_slot + output_index],
                                         result_type, row, NullValue(result_type));
                    }
                    continue;
                }
                for (size_t output_index = 0;
                     output_index < program->expression_outputs.size(); ++output_index) {
                    const auto value = EvaluateExpressionSlice(
                        *program, program->expression_outputs[output_index], *batch,
                        expression_input_slots, expression_input_count, row, expression_stack);
                    StoreColumnValue(batch->columns[first_output_slot + output_index],
                                     program->expression_outputs[output_index].result_type, row,
                                     value);
                }
            }
        });
        batch->selection_pristine = false;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return -1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown fused-expression evaluation error");
        return -1;
    }
}

extern "C" void tqex_fused_expression_program_destroy(
    tqex_fused_expression_program *program) {
    delete program;
}
