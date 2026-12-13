#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_EXPRESSION_C_API __declspec(dllexport)
#else
#define TQEX_EXPRESSION_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_EXPRESSION_C_API_VERSION 6u
#define TQEX_EXPRESSION_C_API_ERROR_CAPACITY 256u
#define TQEX_EXPRESSION_DECIMAL_WIDTH_SHIFT 32u
#define TQEX_EXPRESSION_DECIMAL_METADATA(width, scale)                                      \
    ((int64_t)(((uint64_t)(uint32_t)(width) << TQEX_EXPRESSION_DECIMAL_WIDTH_SHIFT) |       \
               (uint64_t)(uint32_t)(scale)))

typedef enum tqex_expression_scalar_type {
    TQEX_EXPRESSION_SCALAR_BOOL = 1,
    TQEX_EXPRESSION_SCALAR_INT32 = 2,
    TQEX_EXPRESSION_SCALAR_INT64 = 3,
    TQEX_EXPRESSION_SCALAR_FLOAT32 = 4,
    TQEX_EXPRESSION_SCALAR_FLOAT64 = 5,
    TQEX_EXPRESSION_SCALAR_DATE = 6,
    TQEX_EXPRESSION_SCALAR_TIMESTAMP = 7,
} tqex_expression_scalar_type;

typedef enum tqex_expression_opcode {
    TQEX_EXPRESSION_OPCODE_COLUMN = 1,
    TQEX_EXPRESSION_OPCODE_CONSTANT = 2,
    TQEX_EXPRESSION_OPCODE_ADD = 3,
    TQEX_EXPRESSION_OPCODE_SUBTRACT = 4,
    TQEX_EXPRESSION_OPCODE_MULTIPLY = 5,
    TQEX_EXPRESSION_OPCODE_DIVIDE = 6,
    TQEX_EXPRESSION_OPCODE_EQUAL = 7,
    TQEX_EXPRESSION_OPCODE_NOT_EQUAL = 8,
    TQEX_EXPRESSION_OPCODE_LESS_THAN = 9,
    TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL = 10,
    TQEX_EXPRESSION_OPCODE_GREATER_THAN = 11,
    TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL = 12,
    TQEX_EXPRESSION_OPCODE_AND = 13,
    TQEX_EXPRESSION_OPCODE_OR = 14,
    TQEX_EXPRESSION_OPCODE_NOT = 15,
    TQEX_EXPRESSION_OPCODE_CAST = 16,
    TQEX_EXPRESSION_OPCODE_CASE_WHEN = 17,
    TQEX_EXPRESSION_OPCODE_EXTRACT_YEAR = 18,
    TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE = 19,
    TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE = 20,
    // Exact fixed-point operations over physical INT64 DECIMAL carriers. The
    // result DECIMAL(width, scale) is packed into instruction.int64_value as
    // width in the upper 32 bits and scale in the lower 32 bits. Operands and
    // result must all use TQEX_EXPRESSION_SCALAR_INT64. The caller must only
    // emit shapes whose bound operand scales require no runtime rescaling:
    // equal scales for ADD/SUBTRACT and result_scale=lhs_scale+rhs_scale for
    // MULTIPLY. The evaluator performs checked INT64 arithmetic followed by
    // the exact declared DECIMAL-width bound check.
    TQEX_EXPRESSION_OPCODE_DECIMAL_ADD = 21,
    TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT = 22,
    TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY = 23,
    // Push the already evaluated value of an earlier instruction. The
    // input_index stores the absolute instruction index being reused. This
    // is intentionally a reference, not a copy: the evaluator keeps the
    // underlying value and validity tensors shared in its invocation memo.
    TQEX_EXPRESSION_OPCODE_REFERENCE = 24,
    // Generalized TIMESTAMP date_trunc units (strictly appended to preserve ABI).
    // SECOND and HOUR return TIMESTAMP (int64 microseconds, preserving +/-infinity).
    // DAY returns DATE (int32 days since 1970-01-01, mapping +/-infinity -> INT32_MIN/MAX).
    TQEX_EXPRESSION_OPCODE_DATE_TRUNC_SECOND = 25,
    TQEX_EXPRESSION_OPCODE_DATE_TRUNC_HOUR = 26,
    TQEX_EXPRESSION_OPCODE_DATE_TRUNC_DAY = 27,
} tqex_expression_opcode;

typedef struct tqex_expression_instruction {
    int32_t opcode;
    int32_t result_type;
    int32_t input_index;
    int32_t is_null;
    int64_t int64_value;
    double double_value;
} tqex_expression_instruction;

typedef struct tqex_expression_output_spec {
    int64_t instruction_offset;
    int64_t instruction_count;
    int32_t result_type;
    int32_t reserved;
} tqex_expression_output_spec;

typedef struct tqex_expression_column_view {
    int32_t scalar_type;
    const void *values;
    const uint8_t *validity;
} tqex_expression_column_view;

typedef struct tqex_expression_output_view {
    int32_t scalar_type;
    void *values;
    uint8_t *validity;
} tqex_expression_output_view;

typedef struct tqex_expression_program tqex_expression_program;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_EXPRESSION_C_API uint32_t tqex_expression_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select a CUDA device.
TQEX_EXPRESSION_C_API int32_t tqex_expression_backend_available(int32_t device_index, char *error,
                                                               size_t error_capacity);

// Creates a validated postfix program. instructions are copied into the opaque
// program object. Each output spec names a contiguous slice of instructions
// that must leave exactly one typed value on the stack.
TQEX_EXPRESSION_C_API int32_t tqex_expression_program_create(
    const tqex_expression_instruction *instructions, int64_t instruction_count,
    const tqex_expression_output_spec *outputs, int64_t output_count,
    tqex_expression_program **program, char *error, size_t error_capacity);

// Evaluates the program over one dense batch.
// Inputs and outputs are caller-owned host buffers. Validity is optional on
// inputs and required on outputs; null inputs are treated as all valid.
// Output buffers are written in place and never reallocated by the ABI.
TQEX_EXPRESSION_C_API int32_t tqex_expression_program_evaluate(
    const tqex_expression_program *program, const tqex_expression_column_view *inputs,
    int64_t input_count, int64_t row_count, int32_t device_index,
    tqex_expression_output_view *outputs, int64_t output_count, char *error,
    size_t error_capacity);

// Evaluates over resident NativeBatch slots and appends every output as a new
// resident column. input_slots maps expression input indices to batch slots;
// output_slots receives the appended slots. No values are materialized on the host.
TQEX_EXPRESSION_C_API int32_t tqex_expression_program_evaluate_batch(
    const tqex_expression_program *program, tqex_batch_state *batch,
    const int32_t *input_slots, int64_t input_count, int32_t *output_slots,
    int64_t output_slots_capacity, char *error, size_t error_capacity);

TQEX_EXPRESSION_C_API void tqex_expression_program_destroy(tqex_expression_program *program);

#ifdef __cplusplus
}
#endif
