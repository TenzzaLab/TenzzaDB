// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API __declspec(dllexport)
#else
#define TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API \
    __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API_VERSION 1u
#define TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API_ERROR_CAPACITY 256u
#define TQEX_NUMERIC_PAIR_COUNT_WINDOW_KEY_COUNT 2u
#define TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_ROWS 2097152LL
#define TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_LIMIT 10000LL
#define TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_OFFSET 10000LL

typedef enum tqex_numeric_pair_count_window_scalar_type {
    TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT32 = 1,
    TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT64 = 2,
} tqex_numeric_pair_count_window_scalar_type;

// Planner-proven inclusive domains for two resident integer group keys.
// nullable, descending, and nulls_first are boolean. Equal COUNT values are
// ordered by key0 then key1 ascending, with nulls_first applied to each key.
typedef struct tqex_numeric_pair_count_window_spec {
    int32_t key_slots[TQEX_NUMERIC_PAIR_COUNT_WINDOW_KEY_COUNT];
    int32_t key_scalar_types[TQEX_NUMERIC_PAIR_COUNT_WINDOW_KEY_COUNT];
    int64_t key_min_values[TQEX_NUMERIC_PAIR_COUNT_WINDOW_KEY_COUNT];
    int64_t key_max_values[TQEX_NUMERIC_PAIR_COUNT_WINDOW_KEY_COUNT];
    int32_t key_nullable[TQEX_NUMERIC_PAIR_COUNT_WINDOW_KEY_COUNT];
    int32_t descending;
    int32_t nulls_first;
    int64_t limit;
    int64_t offset;
} tqex_numeric_pair_count_window_spec;

// Validity fields are canonical 0/1 INT64 values so the complete selected
// [key0,key1,count,key0_valid,key1_valid] window crosses the device boundary
// in one packed transfer. NULL key payloads are canonical zero.
typedef struct tqex_numeric_pair_count_window_row {
    int64_t key0;
    int64_t key1;
    int64_t count;
    int64_t key0_valid;
    int64_t key1_valid;
} tqex_numeric_pair_count_window_row;

typedef struct tqex_batch_state tqex_batch_state;

TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API uint32_t
tqex_numeric_pair_count_window_c_api_version(void);

// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API int32_t
tqex_numeric_pair_count_window_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Executes two-key GROUP BY COUNT(*) over the current resident selection.
// Collision-free mixed-radix grouping is used when the nullable domain product
// fits INT64; otherwise grouping uses exact stable two-key lexicographic runs.
// COUNT ordering, bounded Top-N, and OFFSET stay resident. Only the final
// selected rows cross to host, in one packed transfer.
TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API int32_t
tqex_numeric_pair_count_window_export_ordered(
    const tqex_batch_state *batch,
    const tqex_numeric_pair_count_window_spec *spec,
    tqex_numeric_pair_count_window_row *rows, int64_t capacity,
    int64_t *written, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
