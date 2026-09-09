// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_batch_c_api.h"
#if defined(_WIN32)
#define TQEX_PREPARED_AVG_API __declspec(dllexport)
#else
#define TQEX_PREPARED_AVG_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
// Version 2 guarantees hit-only dictionary LUT reuse and typed, complete-
// candidate AVG result ordering. Structure layouts remain unchanged.
#define TQEX_PREPARED_AVG_WINDOW_C_API_VERSION 2u
#define TQEX_PREPARED_AVG_WINDOW_MAX_ROWS 2097152LL
#define TQEX_PREPARED_AVG_WINDOW_MAX_CANDIDATES 4096LL
#define TQEX_PREPARED_AVG_WINDOW_MAX_WINDOW 10000LL
typedef struct tqex_prepared_avg_window_state tqex_prepared_avg_window_state;
typedef struct tqex_string_dictionary_state tqex_string_dictionary_state;
typedef enum tqex_prepared_avg_value_kind {
    TQEX_PREPARED_AVG_RAW_INTEGER = 1,
    TQEX_PREPARED_AVG_DICTIONARY_UTF8_LENGTH = 2
} tqex_prepared_avg_value_kind;
typedef struct tqex_prepared_avg_window_spec {
    int32_t key_slot, key_scalar_type; // Nullable INT32/INT64; NULL key ties last.
    int32_t value_slot, value_scalar_type, value_kind;
    int32_t descending, nulls_first; // AVG order and AVG NULL placement.
    int64_t max_input_rows, min_activity_count, max_candidates;
    int64_t limit, offset;
    int64_t max_workspace_bytes, max_transform_lut_cache_bytes;
} tqex_prepared_avg_window_spec;
typedef struct tqex_prepared_avg_window_row {
    int64_t key_value, activity_count, value_count, sum_value;
    double avg_value; // Canonical 0 when avg_validity=0.
    int32_t key_validity, avg_validity;
} tqex_prepared_avg_window_row;
typedef struct tqex_prepared_avg_window_metrics {
    uint32_t struct_size, abi_version;
    int32_t prepared, captured, capture_fallback, last_replay_used_graph;
    int64_t row_count, group_count, candidate_capacity;
    int64_t observed_min, observed_max, max_abs_value, replay_count;
    int64_t producer_lut_bytes, prepare_workspace_bytes;
    int64_t resident_payload_bytes, private_pool_bytes;
} tqex_prepared_avg_window_metrics;
TQEX_PREPARED_AVG_API uint32_t tqex_prepared_avg_window_c_api_version(void);
TQEX_PREPARED_AVG_API int32_t tqex_prepared_avg_window_create(
    const tqex_prepared_avg_window_spec *, int32_t device_index,
    tqex_prepared_avg_window_state **, char *, size_t);
// Builds full-input indexes/feature, independent of selection. RAW requires
// dictionary=NULL and an INT32/INT64 value source. UTF8_LENGTH requires STRING
// codes and a matching finalized dictionary; feature is generated internally
// by the existing native producer. The UTF8 length category LUT must already
// exist, with its lifetime budget owned by the dictionary registry. Prepare
// rejects cache misses without growing that dictionary; it never builds LUTs.
// Actual max(abs(value))*N must fit 2^53.
// Candidate bound min(G,N/min_activity_count) must fit max_candidates; it is
// never truncated. A failed prepare handle must be destroyed.
TQEX_PREPARED_AVG_API int32_t tqex_prepared_avg_window_prepare(
    tqex_prepared_avg_window_state *, const tqex_batch_state *,
    tqex_string_dictionary_state *dictionary, uint64_t snapshot_id, char *, size_t);
// Budget covers conservative prepare producer/index workspace and retained
// storage, including the actual length LUT storage pinned by this program
// (possibly also charged by its dictionary owner). Capture
// adds actual private-pool segments (including unused blocks). It is not an
// exact physical peak guarantee; shared storage may be charged more than once.
TQEX_PREPARED_AVG_API int32_t tqex_prepared_avg_window_capture(
    tqex_prepared_avg_window_state *, char *, size_t);
// Caller serializes state access. Snapshot/source/domain identities must match;
// selection alone may change. Activity and AVG value validity are independent.
// GPU replay collects the complete bounded candidate set. Export computes
// DuckDB INTEGER/BIGINT-compatible AVG (INT32/INT64/length long-double division
// then double), stably sorts these output values and applies OFFSET/LIMIT. A
// logical SMALLINT input has different finalization and must not be mapped to
// this raw INTEGER ABI merely because its resident carrier is INT32. This is
// bounded result processing (at most 4096 candidates), not CPU row aggregation.
TQEX_PREPARED_AVG_API int32_t tqex_prepared_avg_window_replay(
    tqex_prepared_avg_window_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
TQEX_PREPARED_AVG_API int32_t tqex_prepared_avg_window_export(
    tqex_prepared_avg_window_state *, tqex_prepared_avg_window_row *, int64_t capacity,
    int64_t *written, char *, size_t);
TQEX_PREPARED_AVG_API int32_t tqex_prepared_avg_window_get_value_domain(
    const tqex_prepared_avg_window_state *, tqex_dictionary_domain *, char *, size_t);
TQEX_PREPARED_AVG_API int32_t tqex_prepared_avg_window_get_metrics(
    const tqex_prepared_avg_window_state *, tqex_prepared_avg_window_metrics *,
    size_t metadata_capacity, char *, size_t);
TQEX_PREPARED_AVG_API void tqex_prepared_avg_window_destroy(tqex_prepared_avg_window_state *);
#ifdef __cplusplus
}
#endif
