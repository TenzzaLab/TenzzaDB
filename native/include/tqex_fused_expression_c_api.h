#pragma once

#include "tqex_expression_c_api.h"
#include "tqex_filter_c_api.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_FUSED_EXPRESSION_C_API __declspec(dllexport)
#else
#define TQEX_FUSED_EXPRESSION_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_FUSED_EXPRESSION_C_API_VERSION 1u
#define TQEX_FUSED_EXPRESSION_C_API_ERROR_CAPACITY 1024u
#define TQEX_FUSED_EXPRESSION_MAX_FILTER_CLAUSES 64u
#define TQEX_FUSED_EXPRESSION_MAX_INSTRUCTIONS 256u
#define TQEX_FUSED_EXPRESSION_MAX_INPUTS 32u
#define TQEX_FUSED_EXPRESSION_MAX_OUTPUTS 16u

typedef struct tqex_fused_expression_program tqex_fused_expression_program;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_FUSED_EXPRESSION_C_API uint32_t tqex_fused_expression_c_api_version(void);

// Returns 1 when a fused provider is registered for the requested LibTorch
// device. The first implementation supports CPU (device_index=-1). Other
// devices continue through the separate device-neutral ATen path.
TQEX_FUSED_EXPRESSION_C_API int32_t tqex_fused_expression_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Copies and validates one optional topological WHERE clause tree and zero or
// more postfix SELECT expression slices. filter_root_index must be -1 when
// filter_clause_count is zero. Scalar literals and IN buffers are copied.
TQEX_FUSED_EXPRESSION_C_API int32_t tqex_fused_expression_program_create(
    const tqex_filter_clause *filter_clauses, int64_t filter_clause_count,
    int32_t filter_root_index,
    const tqex_expression_instruction *expression_instructions,
    int64_t expression_instruction_count,
    const tqex_expression_output_spec *expression_outputs,
    int64_t expression_output_count,
    tqex_fused_expression_program **program, char *error,
    size_t error_capacity);

// Evaluates the fused program over one resident batch. Filter and expression
// input slots use their existing independent index spaces. The batch selection
// is intersected in place and every SELECT output is appended as a resident
// column. output_slots receives the appended stable slots.
TQEX_FUSED_EXPRESSION_C_API int32_t tqex_fused_expression_program_evaluate_batch(
    tqex_fused_expression_program *program, tqex_batch_state *batch,
    const int32_t *filter_input_slots, int64_t filter_input_count,
    const int32_t *expression_input_slots, int64_t expression_input_count,
    int32_t *output_slots, int64_t output_slots_capacity, char *error,
    size_t error_capacity);

TQEX_FUSED_EXPRESSION_C_API void tqex_fused_expression_program_destroy(
    tqex_fused_expression_program *program);

#ifdef __cplusplus
}
#endif
