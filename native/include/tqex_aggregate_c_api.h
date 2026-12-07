#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_AGGREGATE_C_API __declspec(dllexport)
#else
#define TQEX_AGGREGATE_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_AGGREGATE_C_API_VERSION 5u
#define TQEX_AGGREGATE_C_API_ERROR_CAPACITY 256u

typedef enum tqex_aggregate_scalar_type {
    TQEX_AGGREGATE_SCALAR_INT32 = 1,
    TQEX_AGGREGATE_SCALAR_INT64 = 2,
    TQEX_AGGREGATE_SCALAR_FLOAT32 = 3,
    TQEX_AGGREGATE_SCALAR_FLOAT64 = 4,
    TQEX_AGGREGATE_SCALAR_DATE = 5,
    TQEX_AGGREGATE_SCALAR_TIMESTAMP = 6,
} tqex_aggregate_scalar_type;

typedef enum tqex_aggregate_kind {
    TQEX_AGGREGATE_KIND_COUNT_STAR = 1,
    TQEX_AGGREGATE_KIND_COUNT_VALUE = 2,
    TQEX_AGGREGATE_KIND_SUM = 3,
    TQEX_AGGREGATE_KIND_MIN = 4,
    TQEX_AGGREGATE_KIND_MAX = 5,
    TQEX_AGGREGATE_KIND_AVG = 6,
    TQEX_AGGREGATE_KIND_COUNT_DISTINCT = 7,
} tqex_aggregate_kind;

typedef enum tqex_aggregate_value_kind {
    TQEX_AGGREGATE_VALUE_KIND_INT64 = 1,
    TQEX_AGGREGATE_VALUE_KIND_FLOAT64 = 2,
    TQEX_AGGREGATE_VALUE_KIND_INT128 = 3,
} tqex_aggregate_value_kind;

typedef struct tqex_aggregate_spec {
    int32_t kind;
    int32_t scalar_type;
    int32_t input_index;
} tqex_aggregate_spec;

// One logical input consumed by a resident multi-input update. COUNT_STAR uses
// input_index=-1 and data_slot=-1. Other inputs name the same input_index used
// by their creation specs and a fixed-width resident batch column.
typedef struct tqex_aggregate_batch_input {
    int32_t input_index;
    int32_t data_slot;
} tqex_aggregate_batch_input;

typedef struct tqex_aggregate_result {
    int32_t status;
    int32_t is_null;
    int32_t value_kind;
    int64_t int64_value;
    double double_value;
    // Signed two's-complement 128-bit carrier used by integer SUM.
    uint64_t int128_lower;
    int64_t int128_upper;
    char error[TQEX_AGGREGATE_C_API_ERROR_CAPACITY];
} tqex_aggregate_result;

typedef struct tqex_aggregate_state tqex_aggregate_state;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_AGGREGATE_C_API uint32_t tqex_aggregate_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select a CUDA device.
TQEX_AGGREGATE_C_API int32_t tqex_aggregate_backend_available(int32_t device_index, char *error,
                                                              size_t error_capacity);

// Creates a multi-aggregate state. specs must describe one or more aggregate slots.
// COUNT_STAR specs use input_index=-1 and ignore scalar_type; all other specs use one
// input slot at a time and require a supported scalar_type.
TQEX_AGGREGATE_C_API int32_t tqex_aggregate_state_create(const tqex_aggregate_spec *specs,
                                                         int64_t spec_count, int32_t device_index,
                                                         tqex_aggregate_state **state, char *error,
                                                         size_t error_capacity);

// Updates one input slot at a time. For COUNT_STAR, pass input_index=-1, count=row_count,
// and data=nullptr. For other aggregates, pass the slot index, the dense input buffer,
// count rows, and an optional byte-per-row validity mask where non-zero means valid.
TQEX_AGGREGATE_C_API int32_t tqex_aggregate_state_update(tqex_aggregate_state *state,
                                                         int32_t input_index, const void *data,
                                                         int64_t count, const uint8_t *validity,
                                                         char *error, size_t error_capacity);

// Updates from a device-resident NativeBatch column without another host
// materialization or H2D copy. The batch and aggregate state must use the same
// backend device. input_index still selects matching aggregate specs.
TQEX_AGGREGATE_C_API int32_t tqex_aggregate_state_update_batch(
    tqex_aggregate_state *state, int32_t input_index, const tqex_batch_state *batch,
    int32_t column_slot, char *error, size_t error_capacity);

// Updates multiple COUNT_STAR/COUNT_VALUE/SUM/AVG inputs from one resident
// batch. Selection and column validity are combined as tensor lanes, allowing
// compatible reductions to share dispatch and synchronization. MIN, MAX, and
// COUNT_DISTINCT remain available through the single-input entry point.
TQEX_AGGREGATE_C_API int32_t tqex_aggregate_state_update_many_batch(
    tqex_aggregate_state *state, const tqex_batch_state *batch,
    const tqex_aggregate_batch_input *inputs, int64_t input_count,
    char *error, size_t error_capacity);

// Finalizes all specs in the same order they were created. result_count must match spec_count.
TQEX_AGGREGATE_C_API int32_t tqex_aggregate_state_finalize(tqex_aggregate_state *state,
                                                           tqex_aggregate_result *results,
                                                           int64_t result_count, char *error,
                                                           size_t error_capacity);

TQEX_AGGREGATE_C_API void tqex_aggregate_state_destroy(tqex_aggregate_state *state);

#ifdef __cplusplus
}
#endif
