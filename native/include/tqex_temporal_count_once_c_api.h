// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_TEMPORAL_COUNT_ONCE_C_API __declspec(dllexport)
#else
#define TQEX_TEMPORAL_COUNT_ONCE_C_API \
    __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_TEMPORAL_COUNT_ONCE_C_API_VERSION 1u
#define TQEX_TEMPORAL_COUNT_ONCE_C_API_ERROR_CAPACITY 256u
#define TQEX_TEMPORAL_COUNT_ONCE_MAX_INPUT_ROWS 2097152u
#define TQEX_TEMPORAL_COUNT_ONCE_MAX_LIMIT 10000u
#define TQEX_TEMPORAL_COUNT_ONCE_MAX_OFFSET 10000u

typedef struct tqex_batch_state tqex_batch_state;

typedef struct tqex_temporal_count_once_order_spec {
    int32_t descending;
    int32_t nulls_first;
} tqex_temporal_count_once_order_spec;

TQEX_TEMPORAL_COUNT_ONCE_C_API uint32_t
tqex_temporal_count_once_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_TEMPORAL_COUNT_ONCE_C_API int32_t
tqex_temporal_count_once_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Executes this native-only shape over the current resident selection:
//
//   SELECT date_trunc('minute', timestamp), COUNT(*)
//   GROUP BY date_trunc('minute', timestamp)
//   ORDER BY date_trunc('minute', timestamp) [ASC|DESC] [NULLS FIRST|LAST]
//   LIMIT limit OFFSET offset
//
// timestamp_slot must be the INT64 physical carrier of one DuckDB TIMESTAMP.
// Finite values use mathematical floor division at negative epochs. DuckDB's
// +/-infinity INT64 sentinels are preserved, and NULL is an independent group
// with canonical bucket payload zero. Unique/count/order/window selection run
// on the batch device without expression, group-key, or aggregate state. Only
// the selected packed output window crosses the host boundary.
TQEX_TEMPORAL_COUNT_ONCE_C_API int32_t
tqex_temporal_count_once_export_minute_ordered_window(
    const tqex_batch_state *batch, int32_t timestamp_slot,
    const tqex_temporal_count_once_order_spec *spec, int64_t limit,
    int64_t offset, int64_t *minute_buckets_out,
    uint8_t *key_validity_out, int64_t *counts_out,
    int64_t output_capacity, int64_t *rows_written, char *error,
    size_t error_capacity);

#ifdef __cplusplus
}
#endif
