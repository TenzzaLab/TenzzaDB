// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_multi_key_count_once_c_api.h"
#include "tqex_string_case_c_api.h"
#if defined(_WIN32)
#define TQEX_PREPARED_MULTI_COUNT_API __declspec(dllexport)
#else
#define TQEX_PREPARED_MULTI_COUNT_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define TQEX_PREPARED_MULTI_COUNT_WINDOW_C_API_VERSION 1u
#define TQEX_PREPARED_MULTI_COUNT_WINDOW_MAX_ROWS 2097152LL
#define TQEX_PREPARED_MULTI_COUNT_KEY_TRANSFORM_METRICS_VERSION 1u
typedef enum tqex_prepared_multi_count_key_transform {
    TQEX_PREPARED_MULTI_COUNT_KEY_RAW = 0,
    TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP = 1
} tqex_prepared_multi_count_key_transform;
typedef struct tqex_prepared_multi_count_window_state tqex_prepared_multi_count_window_state;
typedef struct tqex_prepared_multi_count_window_spec {
    // 2..8 keys, using TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32/INT64/
    // AUTHORITATIVE_STRING. COUNT ASC/DESC, per-key NULL tie ordering.
    // Both limit and offset are independently bounded by 10000.
    tqex_multi_key_count_once_spec window;
    int64_t max_input_rows;
    // Conservative logical prepare/workspace allowance and retained admission
    // ceiling, not a hard process allocator peak. All borrowed source storages
    // are charged (possibly repeatedly), as are fixed output/pinned buffers.
    // Successful capture adds every allocator-private pool segment.
    int64_t max_workspace_bytes;
} tqex_prepared_multi_count_window_spec;
typedef struct tqex_prepared_multi_count_window_metrics {
    int32_t prepared;
    int32_t capture_attempted;
    int32_t captured;
    int32_t capture_fallback;
    int32_t output_ready;
    int32_t last_replay_used_graph;
    int64_t row_count;
    int64_t group_count;
    int64_t stripe_count;
    int64_t output_capacity;
    int64_t replay_count;
    int64_t prepare_estimated_bytes;
    int64_t base_retained_bytes;
    int64_t private_pool_bytes;
    int64_t retained_bytes;
} tqex_prepared_multi_count_window_metrics;
// Additive metadata: the original v1 metrics layout is unchanged. Feature
// bytes are actual retained storage for transformed keys only; RAW aliases
// do not incur an additional feature charge. The producer estimate includes
// its feature and temporary tensors, not an observed allocator peak.
typedef struct tqex_prepared_multi_count_key_transform_metrics {
    uint32_t struct_size, abi_version;
    int64_t transformed_key_count;
    int64_t feature_payload_bytes;
    int64_t producer_prepare_estimated_bytes;
} tqex_prepared_multi_count_key_transform_metrics;
// Additive fixed producer contract; not a query-local feature import API.
#define TQEX_PREPARED_MULTI_COUNT_CASE_KEY_VERSION 1u
#define TQEX_PREPARED_MULTI_COUNT_CASE_INT32_EQ_AND 1
#define TQEX_PREPARED_MULTI_COUNT_CASE_INT64_EQ_AND 2
typedef struct tqex_prepared_multi_count_case_key_spec {
    uint32_t struct_size, abi_version;
    int32_t key_index, left_slot, right_slot, source_slot;
    int32_t predicate_kind, reserved;
    int64_t left_constant, right_constant;
} tqex_prepared_multi_count_case_key_spec;
typedef struct tqex_prepared_multi_count_case_metrics {
    uint32_t struct_size, abi_version;
    int64_t producer_prepare_estimated_bytes;
    // Additional pinned original predicate storage; aliases may be charged twice.
    int64_t predicate_retained_bytes;
    // Zero after successful prepare: full-input CASE/condition/authority is temporary.
    int64_t feature_retained_bytes;
} tqex_prepared_multi_count_case_metrics;
// Exactly one CASE key: WHEN raw INT32|INT64=constant AND
// raw INT32|INT64=constant THEN authoritative source ELSE non-NULL empty
// string. Both predicate columns use the scalar width selected by
// predicate_kind; INT32 constants must fit INT32. The designated base key slot
// MUST equal source_slot. Descriptor is copied; no external derived tensor or
// authority is accepted.
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_create_with_case_key(
    const tqex_prepared_multi_count_window_spec *, const tqex_prepared_multi_count_case_key_spec *,
    int32_t, tqex_prepared_multi_count_window_state **, char *, size_t);
// Metadata is borrowed only during prepare; caller pins its dictionary owner
// and retains the matching decoder for exported derived-domain codes. Native
// prepare invokes the existing producer on a local all-true selection, then
// discards full-N features. Original raw inputs remain pinned and immutable.
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_prepare_with_case_dictionary(
    tqex_prepared_multi_count_window_state *, const tqex_batch_state *, uint64_t,
    const tqex_string_case_dictionary_result *, char *, size_t);
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_get_case_metrics(
    const tqex_prepared_multi_count_window_state *, tqex_prepared_multi_count_case_metrics *,
    size_t metadata_capacity, char *, size_t);
TQEX_PREPARED_MULTI_COUNT_API uint32_t tqex_prepared_multi_count_window_c_api_version(void);
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_create(
    const tqex_prepared_multi_count_window_spec *, int32_t device_index,
    tqex_prepared_multi_count_window_state **, char *, size_t);
// Additive creation boundary. kind_count must equal window.key_count; kinds
// are copied. RAW retains v1 behavior. EXTRACT_MINUTE_TIMESTAMP requires an
// INT64 key descriptor whose slot names the ORIGINAL immutable TIMESTAMP
// microsecond source, never an externally derived minute tensor. SQL callers
// must prove logical TIMESTAMP (not TIMESTAMPTZ, alternate units or arbitrary
// BIGINT). Prepare invokes only the fixed existing COLUMN(TIMESTAMP) ->
// EXTRACT_MINUTE(INT64) producer over an all-true local selection. Finite
// minutes are 0..59; original NULL and +/-INT64_MAX produce one NULL key.
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_create_with_key_transforms(
    const tqex_prepared_multi_count_window_spec *, const int32_t *kinds,
    int64_t kind_count, int32_t device_index,
    tqex_prepared_multi_count_window_state **, char *, size_t);
// Exactly one prepare attempt. The complete input is indexed, independently of
// selection. Source storage is pinned, and values/validity/codes must remain
// immutable for snapshot_id's lifetime. Failed preparation is terminal.
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_prepare(
    tqex_prepared_multi_count_window_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
// CPU/empty/unsupported capture/accounting/budget rejection leaves eager replay
// available but captured=0; such a program is not eligible for automatic Graph
// publication. Attempt at most once; caller serializes every state operation.
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_capture(
    tqex_prepared_multi_count_window_state *, char *, size_t);
// Every failed replay invalidates prior output, including identity rejection.
// Selection may change freely; source shape/storage/offset/type/validity and
// STRING domain/cardinality/semantics must match the prepared snapshot.
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_replay(
    tqex_prepared_multi_count_window_state *, const tqex_batch_state *, uint64_t snapshot_id,
    char *, size_t);
// Reuses the existing 17*INT64 row and per-key domain contracts. Numeric domains
// and all unused key lanes are zero; NULL key carriers are zero. The caller
// validates STRING domains against its pinned decoder. Capacity must cover
// metrics.output_capacity; fewer groups may survive the current selection.
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_export(
    tqex_prepared_multi_count_window_state *, tqex_multi_key_count_once_row *, int64_t row_capacity,
    tqex_multi_key_count_once_domain *, int64_t domain_capacity, int64_t *written,
    char *, size_t);
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_get_metrics(
    const tqex_prepared_multi_count_window_state *, tqex_prepared_multi_count_window_metrics *, char *, size_t);
TQEX_PREPARED_MULTI_COUNT_API int32_t tqex_prepared_multi_count_window_get_key_transform_metrics(
    const tqex_prepared_multi_count_window_state *, tqex_prepared_multi_count_key_transform_metrics *,
    size_t metadata_capacity, char *, size_t);
TQEX_PREPARED_MULTI_COUNT_API void tqex_prepared_multi_count_window_destroy(tqex_prepared_multi_count_window_state *);
#ifdef __cplusplus
}
#endif
