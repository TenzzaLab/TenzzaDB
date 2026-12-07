// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "tqex_batch_c_api.h"
#if defined(_WIN32)
#define TQEX_GROUPED_TOPN_V2_API __declspec(dllexport)
#else
#define TQEX_GROUPED_TOPN_V2_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define TQEX_GROUPED_TOPN_V2_C_API_VERSION 1u
#define TQEX_GROUPED_TOPN_V2_MAX_ROWS 2097152LL
#define TQEX_GROUPED_TOPN_V2_MAX_LIMIT 100LL
typedef struct tqex_grouped_topn_v2_state tqex_grouped_topn_v2_state;
typedef struct tqex_batch_state tqex_batch_state;

// Scalar types are TQEX_BATCH_SCALAR_INT32 and TQEX_BATCH_SCALAR_INT64
// from tqex_batch_c_api.h. COUNT DESC, OFFSET 0. Inputs are
// immutable for the lifetime of the nonzero snapshot ID supplied at prepare.
// Keys/SUM/AVG must be non-NULL; DISTINCT ignores NULLs. distinct_slot=-1
// disables DISTINCT. Sum bounds cover ALL rows, not just the current mask.
typedef struct tqex_grouped_topn_v2_spec {
    int32_t key_count;
    int32_t key_slots[2];
    int32_t key_scalar_types[2];
    int32_t sum_slot;
    int32_t sum_scalar_type;
    int32_t avg_slot;
    int32_t avg_scalar_type;
    int32_t distinct_slot;
    int32_t distinct_scalar_type;
    int64_t sum_min;
    int64_t sum_max;
    int64_t avg_min;
    int64_t avg_max;
    int64_t max_input_rows;
    int64_t limit;
    // Retained admission limit plus conservative prepare-workspace admission;
    // not a hard process peak. Aliases may be charged repeatedly. Capture adds
    // full allocator-private segments and rejects unsupported accounting.
    int64_t max_workspace_bytes;
} tqex_grouped_topn_v2_spec;

typedef struct tqex_grouped_topn_v2_row {
    int64_t keys[2];
    int64_t count;
    int64_t sum;
    int64_t avg_sum;
    int64_t avg_count;
    int64_t distinct_count;
    double avg_value;
} tqex_grouped_topn_v2_row;

typedef struct tqex_grouped_topn_v2_metrics {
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
} tqex_grouped_topn_v2_metrics;

TQEX_GROUPED_TOPN_V2_API uint32_t tqex_grouped_topn_v2_c_api_version(void);
TQEX_GROUPED_TOPN_V2_API int32_t tqex_grouped_topn_v2_create(
    const tqex_grouped_topn_v2_spec *, int32_t device_index,
    tqex_grouped_topn_v2_state **, char *, size_t);
TQEX_GROUPED_TOPN_V2_API int32_t tqex_grouped_topn_v2_prepare(
    tqex_grouped_topn_v2_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
// Capture is attempted once. Return 0 includes CPU/unsupported/budget eager
// fallback (inspect metrics); invalid state transitions return 1.
TQEX_GROUPED_TOPN_V2_API int32_t tqex_grouped_topn_v2_capture(
    tqex_grouped_topn_v2_state *, char *, size_t);
// Caller serializes every operation on a state. Replay checks snapshot ID,
// source storage, offset, dtype, shape and validity identity before mutation.
// A new query-local batch may alias the same immutable columns with any mask.
TQEX_GROUPED_TOPN_V2_API int32_t tqex_grouped_topn_v2_replay(
    tqex_grouped_topn_v2_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
TQEX_GROUPED_TOPN_V2_API int32_t tqex_grouped_topn_v2_export(
    tqex_grouped_topn_v2_state *, tqex_grouped_topn_v2_row *, int64_t capacity,
    int64_t *written, char *, size_t);
TQEX_GROUPED_TOPN_V2_API int32_t tqex_grouped_topn_v2_get_metrics(
    const tqex_grouped_topn_v2_state *, tqex_grouped_topn_v2_metrics *, char *, size_t);
TQEX_GROUPED_TOPN_V2_API void tqex_grouped_topn_v2_destroy(tqex_grouped_topn_v2_state *);
#ifdef __cplusplus
}
#endif
