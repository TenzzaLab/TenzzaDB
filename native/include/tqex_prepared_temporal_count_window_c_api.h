// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_batch_c_api.h"

#if defined(_WIN32)
#define TQEX_PREPARED_TEMPORAL_API __declspec(dllexport)
#else
#define TQEX_PREPARED_TEMPORAL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_PREPARED_TEMPORAL_COUNT_WINDOW_C_API_VERSION 1u
#define TQEX_PREPARED_TEMPORAL_COUNT_MAX_ROWS 2097152LL
#define TQEX_PREPARED_TEMPORAL_COUNT_MAX_FINITE_BUCKETS 65536LL
#define TQEX_PREPARED_TEMPORAL_COUNT_MAX_LIMIT 10000LL
#define TQEX_PREPARED_TEMPORAL_COUNT_MAX_OFFSET 10000LL
#define TQEX_PREPARED_TEMPORAL_COUNT_ADMISSION_MISS 2

typedef struct tqex_prepared_temporal_count_window_state
    tqex_prepared_temporal_count_window_state;

typedef struct tqex_prepared_temporal_count_window_spec {
    int32_t timestamp_slot; // Original immutable INT64 TIMESTAMP microseconds.
    int32_t descending;
    int32_t nulls_first;
    int32_t reserved; // Zero.
    int64_t limit;
    int64_t offset;
    int64_t max_input_rows;
    int64_t max_finite_buckets;
    // Conservative preparation/replay estimate and full pinned source storage
    // plus owned tensors/host output/private graph pool segments. Shared
    // storage can be charged more than once; this is not a process-peak bound.
    int64_t max_workspace_bytes;
} tqex_prepared_temporal_count_window_spec;

typedef struct tqex_prepared_temporal_count_window_row {
    int64_t minute_bucket; // Exact microseconds, +/-INT64_MAX, or zero for NULL.
    int64_t count;
    int32_t key_validity;
    int32_t reserved; // Zero.
} tqex_prepared_temporal_count_window_row;

typedef struct tqex_prepared_temporal_count_window_metrics {
    int32_t prepared;
    int32_t captured;
    int32_t capture_fallback;
    int32_t last_replay_used_graph;
    int64_t row_count;
    int64_t finite_bucket_count;
    int64_t replay_count;
    int64_t resident_payload_bytes;
    int64_t private_pool_bytes;
} tqex_prepared_temporal_count_window_metrics;

TQEX_PREPARED_TEMPORAL_API uint32_t
tqex_prepared_temporal_count_window_c_api_version(void);
TQEX_PREPARED_TEMPORAL_API int32_t tqex_prepared_temporal_count_window_create(
    const tqex_prepared_temporal_count_window_spec *, int32_t device_index,
    tqex_prepared_temporal_count_window_state **, char *, size_t);

// One attempt; indexes ALL immutable input rows regardless of selection.
// Exact finite extrema determine the bounded minute domain. Host __int128
// floor/range checks reject unrepresentable minutes and DuckDB's lowest
// partial day. +/-infinity and NULL always have three independent buckets.
// Returns 2 for an admission miss (domain/rows/budget/unsafe timestamp), 1 for
// invalid arguments/runtime failure, 0 for success. Destroy a rejected state.
// A miss never clamps data, substitutes results, or invokes an old native path.
TQEX_PREPARED_TEMPORAL_API int32_t tqex_prepared_temporal_count_window_prepare(
    tqex_prepared_temporal_count_window_state *, const tqex_batch_state *,
    uint64_t snapshot_id, char *, size_t);
TQEX_PREPARED_TEMPORAL_API int32_t tqex_prepared_temporal_count_window_capture(
    tqex_prepared_temporal_count_window_state *, char *, size_t);
// Caller serializes operations. Identity/layout rejection retains prior rows;
// execution failure invalidates output. Selection is recomputed each replay.
TQEX_PREPARED_TEMPORAL_API int32_t tqex_prepared_temporal_count_window_replay(
    tqex_prepared_temporal_count_window_state *, const tqex_batch_state *,
    uint64_t snapshot_id, char *, size_t);
// Packed bounded D2H window, ASC/DESC and NULLS independent; applies OFFSET.
// Capacity must cover min(limit, max(0, min(N, finite_bucket_count+3)-offset)).
TQEX_PREPARED_TEMPORAL_API int32_t tqex_prepared_temporal_count_window_export(
    tqex_prepared_temporal_count_window_state *,
    tqex_prepared_temporal_count_window_row *, int64_t capacity,
    int64_t *written, char *, size_t);
TQEX_PREPARED_TEMPORAL_API int32_t tqex_prepared_temporal_count_window_get_metrics(
    const tqex_prepared_temporal_count_window_state *,
    tqex_prepared_temporal_count_window_metrics *, char *, size_t);
TQEX_PREPARED_TEMPORAL_API void tqex_prepared_temporal_count_window_destroy(
    tqex_prepared_temporal_count_window_state *);

#ifdef __cplusplus
}
#endif
