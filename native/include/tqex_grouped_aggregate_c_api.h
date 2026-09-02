#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_GROUPED_AGGREGATE_C_API __declspec(dllexport)
#else
#define TQEX_GROUPED_AGGREGATE_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_GROUPED_AGGREGATE_C_API_VERSION 13u
#define TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY 256u

typedef enum tqex_grouped_aggregate_scalar_type {
    TQEX_GROUPED_AGGREGATE_SCALAR_INT32 = 1,
    TQEX_GROUPED_AGGREGATE_SCALAR_INT64 = 2,
    TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT32 = 3,
    TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT64 = 4,
} tqex_grouped_aggregate_scalar_type;

typedef enum tqex_grouped_aggregate_kind {
    TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR = 1,
    TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE = 2,
    TQEX_GROUPED_AGGREGATE_KIND_SUM = 3,
    TQEX_GROUPED_AGGREGATE_KIND_MIN = 4,
    TQEX_GROUPED_AGGREGATE_KIND_MAX = 5,
    TQEX_GROUPED_AGGREGATE_KIND_AVG = 6,
    TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT = 7,
} tqex_grouped_aggregate_kind;

typedef enum tqex_grouped_aggregate_value_kind {
    TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64 = 1,
    TQEX_GROUPED_AGGREGATE_VALUE_KIND_FLOAT64 = 2,
    TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128 = 3,
} tqex_grouped_aggregate_value_kind;

typedef struct tqex_grouped_aggregate_spec {
    int32_t kind;
    int32_t scalar_type;
    int32_t input_index;
} tqex_grouped_aggregate_spec;

// One logical input consumed by a resident multi-input update. COUNT_STAR uses
// input_index=-1 and data_slot=-1. Other inputs name the same input_index used
// by their creation specs and a fixed-width resident batch column.
typedef struct tqex_grouped_aggregate_batch_input {
    int32_t input_index;
    int32_t data_slot;
} tqex_grouped_aggregate_batch_input;

typedef struct tqex_grouped_topn_spec {
    int32_t aggregate_index;
    int32_t descending;
    int32_t nulls_first;
    int64_t active_group_count;
    int64_t limit;
    int64_t offset;
} tqex_grouped_topn_spec;

typedef struct tqex_grouped_filtered_topn_spec {
    int32_t having_count_aggregate_index;
    int32_t order_avg_aggregate_index;
    int32_t descending;
    int32_t nulls_first;
    int64_t having_count_greater_than;
    int64_t active_group_count;
    int64_t limit;
    int64_t offset;
} tqex_grouped_filtered_topn_spec;

// One key in a stable ordered aggregate selection. aggregate_index addresses
// the state creation spec array. The generic ordered selector accepts
// COUNT_STAR/COUNT_VALUE, integer SUM (ordered exactly as signed INT128), and
// integer MIN/MAX. COUNT_DISTINCT is rejected before its lazy cache can be
// materialized; AVG is rejected until exact rational ordering is available.
typedef struct tqex_grouped_order_key_spec {
    int32_t aggregate_index;
    int32_t descending;
    int32_t nulls_first;
} tqex_grouped_order_key_spec;

// COUNT(DISTINCT value) order used by the one-morsel grouped pipeline. Equal
// counts retain ascending numeric group-key order. nulls_first controls the
// SQL NULL group only within an equal-count tie.
typedef struct tqex_grouped_distinct_once_order_spec {
    int32_t descending;
    int32_t nulls_first;
    int64_t limit;
    int64_t offset;
} tqex_grouped_distinct_once_order_spec;

typedef struct tqex_grouped_aggregate_result {
    int32_t status;
    int32_t is_null;
    int32_t value_kind;
    int32_t spec_index;
    int64_t group_index;
    int64_t int64_value;
    double double_value;
    uint64_t int128_lower;
    int64_t int128_upper;
    char error[TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY];
} tqex_grouped_aggregate_result;

typedef struct tqex_grouped_aggregate_state tqex_grouped_aggregate_state;
typedef struct tqex_grouped_distinct_once_result tqex_grouped_distinct_once_result;
typedef struct tqex_grouped_dictionary_distinct_once_result
    tqex_grouped_dictionary_distinct_once_result;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_GROUPED_AGGREGATE_C_API uint32_t tqex_grouped_aggregate_c_api_version(void);
TQEX_GROUPED_AGGREGATE_C_API int32_t tqex_grouped_aggregate_backend_available(int32_t device_index,
                                                                              char *error,
                                                                              size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int32_t tqex_grouped_aggregate_state_create(
    const tqex_grouped_aggregate_spec *specs, int64_t spec_count, int64_t group_count,
    int32_t group_id_scalar_type, int32_t device_index, tqex_grouped_aggregate_state **state,
    char *error, size_t error_capacity);
// Creates a geometrically growing state for encoded group ids. Only
// initial_group_capacity is allocated up front; observed/reserved active groups
// may grow up to max_group_count. The legacy create entry point remains fixed
// capacity and fully active for ABI-compatible callers.
TQEX_GROUPED_AGGREGATE_C_API int32_t tqex_grouped_aggregate_state_create_bounded(
    const tqex_grouped_aggregate_spec *specs, int64_t spec_count,
    int64_t initial_group_capacity, int64_t max_group_count,
    int32_t group_id_scalar_type, int32_t device_index,
    tqex_grouped_aggregate_state **state, char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int32_t tqex_grouped_aggregate_state_reserve(
    tqex_grouped_aggregate_state *state, int64_t active_group_count,
    char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int64_t
tqex_grouped_aggregate_state_active_group_count(
    const tqex_grouped_aggregate_state *state);
TQEX_GROUPED_AGGREGATE_C_API int64_t
tqex_grouped_aggregate_state_allocated_group_capacity(
    const tqex_grouped_aggregate_state *state);
TQEX_GROUPED_AGGREGATE_C_API int64_t
tqex_grouped_aggregate_state_max_group_count(
    const tqex_grouped_aggregate_state *state);
TQEX_GROUPED_AGGREGATE_C_API int32_t tqex_grouped_aggregate_state_update(
    tqex_grouped_aggregate_state *state, int32_t input_index, const void *group_ids,
    const void *data, int64_t count, const uint8_t *validity, char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int32_t tqex_grouped_aggregate_state_update_batch(
    tqex_grouped_aggregate_state *state, int32_t input_index, const tqex_batch_state *batch,
    int32_t group_id_slot, int32_t data_slot, char *error, size_t error_capacity);
// Updates multiple COUNT_STAR/COUNT_VALUE/SUM/AVG inputs from one resident
// batch. The group column, selection, input descriptors, and data columns are
// validated before mutation. Compatible inputs are reduced as tensor lanes so
// group validation and grouped scatter work are shared. MIN, MAX, and
// COUNT_DISTINCT inputs are rejected by this MVP entry point; callers may use
// the legacy single-input update for those kinds.
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_update_many_batch(
    tqex_grouped_aggregate_state *state, const tqex_batch_state *batch,
    int32_t group_id_slot, const tqex_grouped_aggregate_batch_input *inputs,
    int64_t input_count, char *error, size_t error_capacity);

// Executes GROUP BY one fixed-width INT32/INT64 key with
// COUNT(DISTINCT fixed-width INT32/INT64 value) directly over one resident
// morsel. The current selection is honored, NULL values do not contribute,
// and a NULL key is retained as a separate SQL group. All grouping, pair
// ordering, duplicate removal, and counting stay in ATen on the batch device.
// max_input_rows is a caller-owned hard cap checked before allocating work.
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_distinct_once_create_batch(
    const tqex_batch_state *batch, int32_t group_key_slot,
    int32_t distinct_value_slot, int64_t max_input_rows,
    tqex_grouped_distinct_once_result **result, char *error,
    size_t error_capacity);

// Returns the complete SQL group count, including the optional NULL-key
// group. This accessor is an explicit device synchronization boundary.
TQEX_GROUPED_AGGREGATE_C_API int64_t
tqex_grouped_distinct_once_group_count(
    const tqex_grouped_distinct_once_result *result);

// Orders resident groups by distinct count and exports only the requested
// LIMIT/OFFSET slice. Group keys are widened to INT64 at this host boundary;
// group_key_validity_out is zero only for SQL NULL. output_capacity is a hard
// cap and must hold the selected slice.
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_distinct_once_export_count_ordered(
    const tqex_grouped_distinct_once_result *result,
    const tqex_grouped_distinct_once_order_spec *spec,
    int64_t *group_keys_out, uint8_t *group_key_validity_out,
    int64_t *distinct_counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity);

TQEX_GROUPED_AGGREGATE_C_API void
tqex_grouped_distinct_once_destroy(
    tqex_grouped_distinct_once_result *result);

// Executes GROUP BY one authoritative exact-lex VARCHAR dictionary with
// COUNT(DISTINCT fixed-width INT32/INT64 value) directly over one resident
// morsel. Dictionary codes address a dense domain, avoiding generic group-key
// discovery and searchsorted. Group activity is independent of value validity,
// so a selected group containing only NULL values is retained with count zero.
// Ordering and the LIMIT/OFFSET slice remain on the batch device; limit and
// offset are each bounded to 10000 rows. The result owns only the selected
// dictionary codes, key validity, and counts.
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_dictionary_distinct_once_create_batch(
    const tqex_batch_state *batch, int32_t group_string_slot,
    int32_t distinct_value_slot, int64_t max_input_rows,
    const tqex_grouped_distinct_once_order_spec *spec,
    tqex_grouped_dictionary_distinct_once_result **result, char *error,
    size_t error_capacity);

TQEX_GROUPED_AGGREGATE_C_API int64_t
tqex_grouped_dictionary_distinct_once_row_count(
    const tqex_grouped_dictionary_distinct_once_result *result);

// Copies the already ordered and sliced resident result to host buffers.
// Dictionary codes use INT32 and NULL keys have validity zero with canonical
// code payload zero. output_capacity must hold the complete selected result.
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_dictionary_distinct_once_export_count(
    const tqex_grouped_dictionary_distinct_once_result *result,
    int32_t *group_codes_out, uint8_t *group_key_validity_out,
    int64_t *distinct_counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity);

TQEX_GROUPED_AGGREGATE_C_API void
tqex_grouped_dictionary_distinct_once_destroy(
    tqex_grouped_dictionary_distinct_once_result *result);

// Gathers one resident MIN(INT64), MAX(INT64), or AVG(INT64) result by a batch
// group-id column and appends it to that batch. MIN/MAX produce INT64; AVG
// produces FLOAT64. NULL/absent/out-of-range group ids, rows outside selection,
// and groups without values produce NULL. Integer AVG fails closed when its
// exact sum is outside the signed 2^53 range required for CPU/CUDA parity.
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_gather_batch(
    const tqex_grouped_aggregate_state *state, int32_t aggregate_index,
    tqex_batch_state *batch, int32_t group_id_slot, int32_t *output_slot,
    char *error, size_t error_capacity);

// Gathers the SQL predicate integer SUM(group) > constant as a resident BOOL
// column without changing batch selection. The constant is a signed two's-
// complement INT128 split into low unsigned and high signed 64-bit words.
// Invalid/out-of-range group ids, groups with no SUM input, and rows outside
// the current selection produce NULL (and therefore filter as false in WHERE).
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_gather_sum_greater_than_batch(
    const tqex_grouped_aggregate_state *state, int32_t aggregate_index,
    uint64_t constant_lower, int64_t constant_upper,
    tqex_batch_state *batch, int32_t group_id_slot, int32_t *output_slot,
    char *error, size_t error_capacity);

// Appends the exact SQL predicate
//   probe_value * probe_multiplier > SUM(group) * sum_multiplier
// as a resident nullable BOOL column. SUM must use an INT64 input and its
// exact INT128 state; probe may be INT32 or INT64. Multipliers must be
// positive. Invalid/absent groups, NULL probes, empty SUM groups, and rows
// outside selection produce FALSE with invalid output validity. The batch
// selection itself is never modified.
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_gather_probe_scaled_greater_than_sum_batch(
    const tqex_grouped_aggregate_state *state, int32_t aggregate_index,
    uint64_t probe_multiplier, uint64_t sum_multiplier,
    tqex_batch_state *batch, int32_t group_id_slot, int32_t probe_slot,
    int32_t *output_slot, char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int32_t tqex_grouped_aggregate_state_finalize(
    tqex_grouped_aggregate_state *state, tqex_grouped_aggregate_result *results,
    int64_t result_count, char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_select_topn_group_ids(
    tqex_grouped_aggregate_state *state, const tqex_grouped_topn_spec *spec,
    int64_t *group_ids_out, int64_t capacity, int64_t *written,
    char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_select_filtered_topn_group_ids(
    tqex_grouped_aggregate_state *state,
    const tqex_grouped_filtered_topn_spec *spec,
    int64_t *group_ids_out, int64_t capacity, int64_t *written,
    char *error, size_t error_capacity);
// Returns the conservative peak logical ATen payload required by the generic
// ordered selector. The estimate excludes the persistent aggregate input state,
// allocator/cache metadata, and the caller-owned output buffer. Selection
// preflights this value before allocating resident sort/limb/validity/index
// tensors, so a budget equal to the returned value is accepted deterministically.
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_estimate_ordered_topn_workspace(
    const tqex_grouped_aggregate_state *state,
    const tqex_grouped_order_key_spec *keys, int64_t key_count,
    int64_t active_group_count, int64_t limit, int64_t offset,
    int64_t *required_workspace_payload_bytes,
    char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_select_ordered_topn_group_ids(
    tqex_grouped_aggregate_state *state,
    const tqex_grouped_order_key_spec *keys, int64_t key_count,
    int64_t active_group_count, int64_t limit, int64_t offset,
    int64_t max_workspace_payload_bytes,
    int64_t *group_ids_out, int64_t capacity, int64_t *written,
    char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API int32_t
tqex_grouped_aggregate_state_finalize_selected(
    tqex_grouped_aggregate_state *state, const int64_t *group_ids,
    int64_t group_id_count, tqex_grouped_aggregate_result *results,
    int64_t result_count, char *error, size_t error_capacity);
TQEX_GROUPED_AGGREGATE_C_API void tqex_grouped_aggregate_state_destroy(
    tqex_grouped_aggregate_state *state);

#ifdef __cplusplus
}
#endif
