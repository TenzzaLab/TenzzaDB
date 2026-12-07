#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_FILTER_C_API __declspec(dllexport)
#else
#define TQEX_FILTER_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_FILTER_C_API_VERSION 2u
#define TQEX_FILTER_C_API_ERROR_CAPACITY 256u

typedef enum tqex_filter_scalar_type {
    TQEX_FILTER_SCALAR_INT32 = 1,
    TQEX_FILTER_SCALAR_INT64 = 2,
    TQEX_FILTER_SCALAR_FLOAT32 = 3,
    TQEX_FILTER_SCALAR_FLOAT64 = 4,
    TQEX_FILTER_SCALAR_DATE = 5,
    TQEX_FILTER_SCALAR_TIMESTAMP = 6,
} tqex_filter_scalar_type;

typedef enum tqex_filter_compare_kind {
    TQEX_FILTER_COMPARE_EQ = 1,
    TQEX_FILTER_COMPARE_NE = 2,
    TQEX_FILTER_COMPARE_LT = 3,
    TQEX_FILTER_COMPARE_LE = 4,
    TQEX_FILTER_COMPARE_GT = 5,
    TQEX_FILTER_COMPARE_GE = 6,
} tqex_filter_compare_kind;

typedef enum tqex_filter_clause_kind {
    TQEX_FILTER_CLAUSE_COMPARE = 1,
    TQEX_FILTER_CLAUSE_IS_NULL = 2,
    TQEX_FILTER_CLAUSE_IS_NOT_NULL = 3,
    TQEX_FILTER_CLAUSE_IN = 4,
    TQEX_FILTER_CLAUSE_AND = 5,
    TQEX_FILTER_CLAUSE_OR = 6,
} tqex_filter_clause_kind;

typedef struct tqex_filter_clause {
    int32_t kind;
    int32_t column_index;
    int32_t compare_kind;
    int32_t scalar_type;
    const void *scalar_value;
    const void *in_values;
    int64_t in_value_count;
    int32_t left_index;
    int32_t right_index;
} tqex_filter_clause;

typedef struct tqex_filter_column {
    int32_t scalar_type;
    const void *data;
    const uint8_t *validity;
} tqex_filter_column;

typedef struct tqex_filter_state tqex_filter_state;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_FILTER_C_API uint32_t tqex_filter_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select a CUDA device.
TQEX_FILTER_C_API int32_t tqex_filter_backend_available(int32_t device_index, char *error,
                                                        size_t error_capacity);

// Creates a predicate tree in topological order. Child indices must be smaller than
// their parent indices. The root clause is selected by root_index.
TQEX_FILTER_C_API int32_t tqex_filter_state_create(const tqex_filter_clause *clauses,
                                                   int64_t clause_count, int32_t root_index,
                                                   int32_t device_index,
                                                   tqex_filter_state **state, char *error,
                                                   size_t error_capacity);

// Evaluates the compiled tree over row_count rows and writes a byte mask where 1
// means keep the row and 0 means drop it. output_mask must have at least row_count bytes.
TQEX_FILTER_C_API int32_t tqex_filter_state_evaluate(const tqex_filter_state *state,
                                                     const tqex_filter_column *columns,
                                                     int64_t column_count, int64_t row_count,
                                                     uint8_t *output_mask, char *error,
                                                     size_t error_capacity);

// Evaluates directly over resident NativeBatch columns and intersects the
// batch selection in place. column_slots maps predicate column indices to
// resident batch slots. No mask is materialized on the host.
TQEX_FILTER_C_API int32_t tqex_filter_state_evaluate_batch(
    const tqex_filter_state *state, tqex_batch_state *batch,
    const int32_t *column_slots, int64_t column_count, char *error,
    size_t error_capacity);

TQEX_FILTER_C_API void tqex_filter_state_destroy(tqex_filter_state *state);

#ifdef __cplusplus
}
#endif
