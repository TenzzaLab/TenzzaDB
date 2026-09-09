// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_multi_key_count_once_c_api.h"
#ifdef _WIN32
#define TQEX_PREPARED_MULTI_DISTINCT_API __declspec(dllexport)
#else
#define TQEX_PREPARED_MULTI_DISTINCT_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define TQEX_PREPARED_MULTI_DISTINCT_WINDOW_C_API_VERSION 1u
#define TQEX_PREPARED_MULTI_DISTINCT_WINDOW_MAX_ROWS 2097152LL
typedef struct tqex_prepared_multi_distinct_window_state tqex_prepared_multi_distinct_window_state;
typedef struct tqex_prepared_multi_distinct_window_spec {
    // Raw 2..8 INT32/INT64/authoritative STRING keys. descending orders
    // DISTINCT count; per-key NULL flags order ties. limit/offset each <=10000.
    tqex_multi_key_count_once_spec window;
    int32_t distinct_slot;
    int32_t distinct_scalar_type; // INT32 or INT64; NULL values do not count.
    int64_t max_input_rows;
    // Conservative tensor-workspace estimate and retained admission, not a
    // hard process peak. Source aliases may be charged repeatedly; captured
    // programs also charge full allocator-private segments.
    int64_t max_workspace_bytes;
} tqex_prepared_multi_distinct_window_spec;
typedef struct tqex_prepared_multi_distinct_window_metrics {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t prepared;
    int32_t capture_attempted;
    int32_t captured;
    int32_t capture_fallback;
    int32_t output_ready;
    int32_t last_replay_used_graph;
    int64_t row_count;
    int64_t group_count;
    int64_t pair_count;
    int64_t group_stripe_count;
    int64_t pair_stripe_count;
    int64_t distinct_stripe_count;
    int64_t output_capacity;
    int64_t replay_count;
    int64_t prepare_estimated_bytes;
    int64_t base_retained_bytes;
    int64_t private_pool_bytes;
    int64_t retained_bytes;
} tqex_prepared_multi_distinct_window_metrics;
TQEX_PREPARED_MULTI_DISTINCT_API uint32_t tqex_prepared_multi_distinct_window_c_api_version(void);
TQEX_PREPARED_MULTI_DISTINCT_API int32_t tqex_prepared_multi_distinct_window_create(
    const tqex_prepared_multi_distinct_window_spec *, int32_t device_index,
    tqex_prepared_multi_distinct_window_state **, char *, size_t);
// One attempt, over complete immutable input regardless of selection. Failure
// is terminal. Sources and dictionary domains remain pinned to the snapshot.
TQEX_PREPARED_MULTI_DISTINCT_API int32_t tqex_prepared_multi_distinct_window_prepare(
    tqex_prepared_multi_distinct_window_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
// Once only. CPU/empty/capture/accounting/budget miss returns 0 with
// capture_fallback=1; eager replay remains valid, automatic Graph admission does not.
TQEX_PREPARED_MULTI_DISTINCT_API int32_t tqex_prepared_multi_distinct_window_capture(
    tqex_prepared_multi_distinct_window_state *, char *, size_t);
// Caller serializes calls. Copies current selection and recomputes every
// activity/presence/distinct count. Every failed replay invalidates old output.
TQEX_PREPARED_MULTI_DISTINCT_API int32_t tqex_prepared_multi_distinct_window_replay(
    tqex_prepared_multi_distinct_window_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
// rows[i].count is COUNT DISTINCT, which may be zero for an active group.
// activity_counts[i] is COUNT(*): 0 <= rows[i].count <= activity_counts[i] <= N,
// and every exported activity_count is positive. Both capacities must cover
// metrics.output_capacity. Numeric domains and unused/NULL key lanes are zero.
TQEX_PREPARED_MULTI_DISTINCT_API int32_t tqex_prepared_multi_distinct_window_export(
    tqex_prepared_multi_distinct_window_state *, tqex_multi_key_count_once_row *, int64_t row_capacity,
    int64_t *activity_counts, int64_t activity_capacity,
    tqex_multi_key_count_once_domain *, int64_t domain_capacity, int64_t *written, char *, size_t);
TQEX_PREPARED_MULTI_DISTINCT_API int32_t tqex_prepared_multi_distinct_window_get_metrics(
    const tqex_prepared_multi_distinct_window_state *, tqex_prepared_multi_distinct_window_metrics *,
    size_t metadata_capacity, char *, size_t);
TQEX_PREPARED_MULTI_DISTINCT_API void tqex_prepared_multi_distinct_window_destroy(
    tqex_prepared_multi_distinct_window_state *);
#ifdef __cplusplus
}
#endif
