// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_batch_c_api.h"
#if defined(_WIN32)
#define TQEX_PREPARED_COUNT_API __declspec(dllexport)
#else
#define TQEX_PREPARED_COUNT_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define TQEX_PREPARED_COUNT_WINDOW_C_API_VERSION 1u
#define TQEX_PREPARED_COUNT_WINDOW_MAX_ROWS 2097152LL
#define TQEX_PREPARED_COUNT_WINDOW_MAX_LIMIT 10000LL
#define TQEX_PREPARED_COUNT_WINDOW_MAX_OFFSET 10000LL
// Same domain ceiling as tqex_dictionary_count_once_c_api.h. Storage is sized
// by observed groups G<=N, never by this possibly sparse domain cardinality.
#define TQEX_PREPARED_COUNT_WINDOW_MAX_CARDINALITY 16777216LL
typedef struct tqex_prepared_count_window_state tqex_prepared_count_window_state;
typedef enum tqex_prepared_count_window_order {
    TQEX_PREPARED_COUNT_ORDER_COUNT = 1,
    TQEX_PREPARED_COUNT_ORDER_DISTINCT = 2
} tqex_prepared_count_window_order;
typedef struct tqex_prepared_count_window_spec {
    int32_t key_slot;
    // TQEX_BATCH_SCALAR_INT32/INT64 or authoritative STRING dictionary codes.
    int32_t key_scalar_type;
    int32_t distinct_slot; // -1 disables DISTINCT.
    int32_t distinct_scalar_type; // INT32/INT64 when enabled.
    int32_t order_kind;
    int32_t descending;
    int32_t nulls_first; // NULL key position within equal-count ties.
    int64_t limit;
    int64_t offset;
    int64_t max_input_rows;
    // Bounds conservative preparation/replay workspace estimates and measured
    // retained storage plus graph-private allocator segments after capture.
    // Aliases can be charged repeatedly; this is not a hard process-peak limit.
    int64_t max_workspace_bytes;
} tqex_prepared_count_window_spec;
typedef struct tqex_prepared_count_window_row {
    int64_t key_value; // Numeric value or original dictionary code; NULL -> 0.
    int64_t count; // Activity COUNT(*), independent of DISTINCT validity.
    int64_t distinct_count;
    int32_t key_validity;
    int32_t reserved; // Always zero; fixes the public row layout at 32 bytes.
} tqex_prepared_count_window_row;
typedef struct tqex_prepared_count_window_domain {
    int32_t key_scalar_type;
    tqex_dictionary_domain dictionary; // All zeros for numeric keys.
} tqex_prepared_count_window_domain;
typedef struct tqex_prepared_count_window_metrics {
    int32_t prepared;
    int32_t captured;
    int32_t capture_fallback;
    int32_t last_replay_used_graph;
    int64_t row_count;
    int64_t group_count;
    int64_t pair_count;
    int64_t replay_count;
    int64_t resident_payload_bytes;
    int64_t private_pool_bytes;
} tqex_prepared_count_window_metrics;

TQEX_PREPARED_COUNT_API uint32_t tqex_prepared_count_window_c_api_version(void);
TQEX_PREPARED_COUNT_API int32_t tqex_prepared_count_window_create(
    const tqex_prepared_count_window_spec *, int32_t device_index,
    tqex_prepared_count_window_state **, char *, size_t);
// Indexes ALL immutable input rows, regardless of the initial selection.
// Nullable keys form one separate group. DISTINCT ignores value NULLs.
// Prepare pins numeric/code and validity storage. The consumer owns/pins the
// matching authoritative host dictionary mirror used to decode exported codes.
TQEX_PREPARED_COUNT_API int32_t tqex_prepared_count_window_prepare(
    tqex_prepared_count_window_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
// Once only; returns success with capture_fallback=1 for CPU/unsupported
// capture/accounting/budget. Such states remain usable through eager replay.
TQEX_PREPARED_COUNT_API int32_t tqex_prepared_count_window_capture(
    tqex_prepared_count_window_state *, char *, size_t);
// Caller serializes operations. Nonzero snapshot and all source/domain
// identities must match prepare. Selection may change arbitrarily; rejected
// identity/layout arguments do not replace the last successfully computed rows.
TQEX_PREPARED_COUNT_API int32_t tqex_prepared_count_window_replay(
    tqex_prepared_count_window_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
TQEX_PREPARED_COUNT_API int32_t tqex_prepared_count_window_export(
    tqex_prepared_count_window_state *, tqex_prepared_count_window_row *, int64_t capacity,
    int64_t *written, char *, size_t);
TQEX_PREPARED_COUNT_API int32_t tqex_prepared_count_window_get_domain(
    const tqex_prepared_count_window_state *, tqex_prepared_count_window_domain *, char *, size_t);
TQEX_PREPARED_COUNT_API int32_t tqex_prepared_count_window_get_metrics(
    const tqex_prepared_count_window_state *, tqex_prepared_count_window_metrics *, char *, size_t);
TQEX_PREPARED_COUNT_API void tqex_prepared_count_window_destroy(tqex_prepared_count_window_state *);
#ifdef __cplusplus
}
#endif
