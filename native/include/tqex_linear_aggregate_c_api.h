#pragma once

#include "tqex_filter_c_api.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_LINEAR_AGGREGATE_C_API __declspec(dllexport)
#else
#define TQEX_LINEAR_AGGREGATE_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_LINEAR_AGGREGATE_C_API_VERSION 2u
#define TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY 256u

typedef enum tqex_linear_aggregate_scalar_type {
    TQEX_LINEAR_AGGREGATE_SCALAR_INT32 = 1,
    TQEX_LINEAR_AGGREGATE_SCALAR_INT64 = 2,
    TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT32 = 3,
    TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT64 = 4,
    TQEX_LINEAR_AGGREGATE_SCALAR_DATE = 5,
    TQEX_LINEAR_AGGREGATE_SCALAR_TIMESTAMP = 6,
} tqex_linear_aggregate_scalar_type;

typedef enum tqex_linear_aggregate_value_kind {
    TQEX_LINEAR_AGGREGATE_VALUE_KIND_INT64 = 1,
    TQEX_LINEAR_AGGREGATE_VALUE_KIND_FLOAT64 = 2,
    TQEX_LINEAR_AGGREGATE_VALUE_KIND_INT128 = 3,
} tqex_linear_aggregate_value_kind;

typedef struct tqex_linear_aggregate_spec {
    int64_t scale;
    int64_t offset;
} tqex_linear_aggregate_spec;

typedef struct tqex_linear_aggregate_result {
    int32_t status;
    int32_t is_null;
    int32_t value_kind;
    int64_t int64_value;
    double double_value;
    uint64_t int128_lower;
    int64_t int128_upper;
    char error[TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY];
} tqex_linear_aggregate_result;

typedef struct tqex_linear_aggregate_state tqex_linear_aggregate_state;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_LINEAR_AGGREGATE_C_API uint32_t tqex_linear_aggregate_c_api_version(void);

// Returns 1 when the backend can allocate and execute on the requested device.
// device_index = -1 selects CPU; non-negative values select a CUDA device.
TQEX_LINEAR_AGGREGATE_C_API int32_t tqex_linear_aggregate_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Creates one linear-SUM state for a single fixed-width input slot. Every spec
// uses the same input slot and is evaluated as SUM(scale * x + offset) with SQL
// null semantics. COUNT is accumulated once and combined at finalize time.
TQEX_LINEAR_AGGREGATE_C_API int32_t tqex_linear_aggregate_state_create(
    const tqex_linear_aggregate_spec *specs, int64_t spec_count, int32_t scalar_type,
    int32_t device_index, tqex_linear_aggregate_state **state, char *error,
    size_t error_capacity);

// Creates the CPU fused provider for one same-column comparison predicate and
// affine SUM/COUNT outputs. Integer/date/timestamp thresholds use
// filter_int64_value; floating thresholds use filter_double_value.
TQEX_LINEAR_AGGREGATE_C_API int32_t tqex_linear_aggregate_state_create_filtered(
    const tqex_linear_aggregate_spec *specs, int64_t spec_count, int32_t scalar_type,
    int32_t device_index, int32_t filter_compare_kind, int64_t filter_int64_value,
    double filter_double_value, tqex_linear_aggregate_state **state, char *error,
    size_t error_capacity);

// Updates from a host-resident dense input buffer and optional byte-per-row
// validity mask. Non-zero validity bytes mean the row is valid.
TQEX_LINEAR_AGGREGATE_C_API int32_t tqex_linear_aggregate_state_update(
    tqex_linear_aggregate_state *state, const void *data, int64_t count,
    const uint8_t *validity, char *error, size_t error_capacity);

// Updates from a resident NativeBatch column without host re-materialization.
// The batch selection mask is intersected with the resident column validity.
TQEX_LINEAR_AGGREGATE_C_API int32_t tqex_linear_aggregate_state_update_batch(
    tqex_linear_aggregate_state *state, const tqex_batch_state *batch, int32_t column_slot,
    char *error, size_t error_capacity);

// Executes the prepared comparison, input validity, existing batch selection,
// SUM, and COUNT in one CPU parallel loop without a selection or projection
// tensor. The filtered state must have been created by create_filtered.
TQEX_LINEAR_AGGREGATE_C_API int32_t tqex_linear_aggregate_state_update_batch_filtered(
    tqex_linear_aggregate_state *state, const tqex_batch_state *batch,
    int32_t column_slot, char *error, size_t error_capacity);

// Finalizes all specs in creation order. result_count must equal spec_count.
TQEX_LINEAR_AGGREGATE_C_API int32_t tqex_linear_aggregate_state_finalize(
    tqex_linear_aggregate_state *state, tqex_linear_aggregate_result *results,
    int64_t result_count, char *error, size_t error_capacity);

TQEX_LINEAR_AGGREGATE_C_API void tqex_linear_aggregate_state_destroy(
    tqex_linear_aggregate_state *state);

#ifdef __cplusplus
}
#endif
