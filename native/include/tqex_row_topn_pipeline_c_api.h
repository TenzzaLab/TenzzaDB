// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "tqex_batch_c_api.h"
#include "tqex_numeric_order_rank_c_api.h"
#if defined(_WIN32)
#define TQEX_ROW_TOPN_PIPELINE_API __declspec(dllexport)
#else
#define TQEX_ROW_TOPN_PIPELINE_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define TQEX_ROW_TOPN_PIPELINE_C_API_VERSION 1u
#define TQEX_ROW_TOPN_PIPELINE_MAX_ROWS 2097152LL
#define TQEX_ROW_TOPN_PIPELINE_MAX_WINDOW 10000LL
typedef struct tqex_row_topn_pipeline_state tqex_row_topn_pipeline_state;
typedef struct tqex_row_topn_pipeline_key {
    int32_t slot;
    // TQEX_BATCH_SCALAR_INT32, INT64, or STRING (authoritative exact codes).
    int32_t scalar_type;
    int32_t descending;
    int32_t nulls_first;
} tqex_row_topn_pipeline_key;
typedef struct tqex_row_topn_pipeline_spec {
    int32_t key_count;
    tqex_row_topn_pipeline_key keys[2];
    int32_t payload_slot;
    int32_t payload_scalar_type;
    int64_t max_input_rows;
    int64_t limit;
    int64_t offset;
    // Conservative logical tensor/workspace estimate; not an allocator-peak
    // guarantee. Numeric rank creation is performed and budgeted by the caller.
    int64_t max_prepare_estimated_bytes;
    // Full pinned source/rank storages plus owned tensors/pinned host output;
    // successful capture also charges every private allocator-pool segment.
    // Shared aliases may be charged repeatedly; caller must hold a ledger lease.
    int64_t max_retained_bytes;
} tqex_row_topn_pipeline_spec;
typedef struct tqex_row_topn_pipeline_row {
    int64_t row_index;
    // Original integer value, or STRING dictionary code. NULL value is zero.
    int64_t payload_value;
    int32_t payload_valid;
    int32_t reserved;
} tqex_row_topn_pipeline_row;
typedef struct tqex_row_topn_pipeline_metrics {
    int32_t prepared;
    int32_t capture_attempted;
    int32_t captured;
    int32_t capture_fallback;
    int32_t output_ready;
    int32_t last_replay_used_graph;
    int64_t row_count;
    int64_t window_rows;
    int64_t replay_count;
    int64_t prepare_estimated_bytes;
    int64_t base_retained_bytes;
    int64_t private_pool_bytes;
    int64_t retained_bytes;
} tqex_row_topn_pipeline_metrics;
TQEX_ROW_TOPN_PIPELINE_API uint32_t tqex_row_topn_pipeline_c_api_version(void);
TQEX_ROW_TOPN_PIPELINE_API int32_t tqex_row_topn_pipeline_create(
    const tqex_row_topn_pipeline_spec *, int32_t device_index,
    tqex_row_topn_pipeline_state **, char *, size_t);
// Exactly one attempt. Full input, independent of selection. Each integer key
// requires its matching rank handle; STRING keys require NULL handles. Handles
// are borrowed only during this call: tensor aliases and identities are pinned
// by the prepared state. Input values/validity/codes must remain immutable for
// snapshot_id's lifetime. Overflow/unavailable exact packing fails preparation;
// destroy the failed state and use the original native path.
// Budget-qualified sorted-prefix selection is enabled by default on CUDA only.
// TQEX_ROW_TOPN_PREFIX is read at prepare: "0" or any unknown value disables it,
// "1" explicitly enables it (also for CPU diagnostics). The first insufficient
// prefix retries the complete program and permanently uses it for this state.
// Every replay recomputes selection and output; no query results are cached.
TQEX_ROW_TOPN_PIPELINE_API int32_t tqex_row_topn_pipeline_prepare(
    tqex_row_topn_pipeline_state *, const tqex_batch_state *,
    const tqex_numeric_order_rank *const numeric_ranks[2], uint64_t snapshot_id,
    char *, size_t);
// Attempt once. CPU/empty input/unsupported capture/accounting/over-budget
// capture returns success with captured=0 and eager execution available. Such
// a state is NOT qualified for automatic Graph admission. Inspect metrics.
TQEX_ROW_TOPN_PIPELINE_API int32_t tqex_row_topn_pipeline_capture(
    tqex_row_topn_pipeline_state *, char *, size_t);
// Caller serializes all operations. Any failed replay invalidates prior output.
// Checks snapshot, source storage/layout/type, validity and dictionary domain.
// A new batch descriptor may alias identical inputs with any current selection.
TQEX_ROW_TOPN_PIPELINE_API int32_t tqex_row_topn_pipeline_replay(
    tqex_row_topn_pipeline_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
// One bounded packed D2H export, applying OFFSET and discarding masked rows.
// capacity >= min(limit, max(0, min(N, limit+offset)-offset)). payload_domain is
// always supplied: zero for numeric payload, exact source domain for STRING.
// The caller must verify this domain against its pinned decoder before decode.
TQEX_ROW_TOPN_PIPELINE_API int32_t tqex_row_topn_pipeline_export(
    tqex_row_topn_pipeline_state *, tqex_row_topn_pipeline_row *, int64_t capacity,
    int64_t *written, tqex_dictionary_domain *payload_domain, char *, size_t);
TQEX_ROW_TOPN_PIPELINE_API int32_t tqex_row_topn_pipeline_get_metrics(
    const tqex_row_topn_pipeline_state *, tqex_row_topn_pipeline_metrics *, char *, size_t);
TQEX_ROW_TOPN_PIPELINE_API void tqex_row_topn_pipeline_destroy(tqex_row_topn_pipeline_state *);
#ifdef __cplusplus
}
#endif
