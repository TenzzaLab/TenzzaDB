#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_GROUP_KEY_C_API __declspec(dllexport)
#else
#define TQEX_GROUP_KEY_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_GROUP_KEY_C_API_VERSION 10u
#define TQEX_GROUP_KEY_C_API_ERROR_CAPACITY 256u

typedef enum tqex_group_key_scalar_type {
    TQEX_GROUP_KEY_SCALAR_INT32 = 1,
    TQEX_GROUP_KEY_SCALAR_INT64 = 2,
    TQEX_GROUP_KEY_SCALAR_STRING = 6,
} tqex_group_key_scalar_type;

typedef struct tqex_group_key_topn_spec {
    int32_t descending;
    int32_t nulls_first;
    int64_t limit;
    int64_t offset;
} tqex_group_key_topn_spec;

typedef struct tqex_group_key_unique_count_order_spec {
    int32_t descending;
    int32_t nulls_first;
} tqex_group_key_unique_count_order_spec;

typedef struct tqex_group_key_state tqex_group_key_state;
typedef struct tqex_group_key_unique_count_result tqex_group_key_unique_count_result;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_GROUP_KEY_C_API uint32_t tqex_group_key_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_backend_available(int32_t device_index,
                                                              char *error,
                                                              size_t error_capacity);

// Creates one persistent dense-key encoder for a single INT32, INT64, or
// resident VARCHAR key slot. Encoded ids are append-only in selected-row
// discovery order and remain stable for the lifetime of the state. VARCHAR
// equality is exact over the raw bytes; SQL NULL is distinct from empty.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_state_create(int32_t scalar_type,
                                                         int32_t device_index,
                                                         tqex_group_key_state **state,
                                                         char *error,
                                                         size_t error_capacity);

// Creates a resource-bounded persistent INT32, INT64, or VARCHAR encoder. All
// limits are hard, non-negative upper bounds. max_groups counts NULL as a
// group; max_string_bytes counts only authoritative raw VARCHAR bytes; and
// max_live_payload_bytes bounds the conservatively preflighted logical ATen
// tensor payload, including persistent tensors, numeric unique/sort workspaces,
// geometric string arena growth overlap, lookup/radix workspaces, and exact
// ordering. Allocator metadata and allocator caches are intentionally outside
// this logical-payload contract.
//
// Resource-limit failures occur before persistent mutation and leave the state
// reusable. The legacy create entry point remains unbounded and ABI-compatible.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_state_create_bounded(
    int32_t scalar_type, int32_t device_index, int64_t max_groups,
    int64_t max_string_bytes, int64_t max_live_payload_bytes,
    tqex_group_key_state **state, char *error, size_t error_capacity);

// Encodes a selected resident batch key slot into dense INT64 ids, appends the
// encoded column to the batch, and returns its slot through output_slot.
// Authoritative query-dictionary VARCHAR columns are grouped directly through
// their resident domain codes; raw bytes are retained only as exact export
// representatives for newly observed codes. Authoritative code ranges are
// proved by dictionary attachment and are not re-synchronized during encode.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_state_encode_batch(
    tqex_group_key_state *state, tqex_batch_state *batch, int32_t key_slot,
    int32_t *output_slot, char *error, size_t error_capacity);

// Looks up one resident INT32/INT64 key column without mutating the persistent
// dictionary. Existing keys produce their stable dense INT64 id. Absent keys,
// SQL NULLs, and rows outside the current batch selection produce NULL. The
// lookup result remains invalid if selection is reset later. VARCHAR states
// are deliberately rejected by this MVP entry point.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_state_lookup_batch(
    const tqex_group_key_state *state, tqex_batch_state *batch,
    int32_t key_slot, int32_t *output_slot, char *error,
    size_t error_capacity);

// Computes GROUP BY one fixed-width INT32/INT64 key with COUNT(*) directly
// from the current resident batch selection. Valid keys and their counts stay
// resident in ascending SQL value order. SQL NULL is a separate group exposed
// through has_null/null_count so the caller can choose its final sort position.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_unique_count_create_batch(
    const tqex_batch_state *batch, int32_t key_slot,
    tqex_group_key_unique_count_result **result, char *error,
    size_t error_capacity);

// Variant for a planner-proven zero-based domain [0, maximum_value]. The
// proof is trusted: this entry avoids runtime min/max synchronization and
// directly uses a bounded dense histogram when the selected row count makes
// that profitable. maximum_value must be below 65536. Call the generic entry
// when the physical plan cannot prove the domain.
TQEX_GROUP_KEY_C_API int32_t
tqex_group_key_unique_count_create_batch_proven_zero_based_domain(
    const tqex_batch_state *batch, int32_t key_slot, int64_t maximum_value,
    tqex_group_key_unique_count_result **result, char *error,
    size_t error_capacity);

// Returns the number of resident valid-key groups. The optional NULL group is
// not included in this count.
TQEX_GROUP_KEY_C_API int64_t tqex_group_key_unique_count_valid_group_count(
    const tqex_group_key_unique_count_result *result);

TQEX_GROUP_KEY_C_API int32_t tqex_group_key_unique_count_has_null(
    const tqex_group_key_unique_count_result *result);

TQEX_GROUP_KEY_C_API int64_t tqex_group_key_unique_count_null_count(
    const tqex_group_key_unique_count_result *result);

// Exports a bounded slice of ascending valid keys and matching COUNT(*)
// values. INT32 keys are widened to INT64 only at this explicit host boundary.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_unique_count_export(
    const tqex_group_key_unique_count_result *result, int64_t start_index,
    int64_t *keys_out, int64_t *counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity);

// Orders every group by COUNT(*) using resident ATen stable sorts. COUNT is
// the primary key in the requested direction. Equal-count valid keys are
// always ordered by ascending numeric value; nulls_first controls the NULL
// group's position within an equal-count tie. key_validity_out is 0 only for
// the NULL group and its corresponding key payload is 0. output_capacity is a
// hard safety cap and must accommodate the complete result; partial ordered
// output is deliberately rejected.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_unique_count_export_ordered(
    const tqex_group_key_unique_count_result *result,
    const tqex_group_key_unique_count_order_spec *spec, int64_t *keys_out,
    uint8_t *key_validity_out, int64_t *counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity);

// Orders by the same exact COUNT/key/NULL contract as the full ordered export,
// then applies offset/limit while the tensors are still resident. Only that
// bounded window crosses the host boundary. output_capacity must accommodate
// min(limit, max(0, complete_group_count - offset)); larger capacities are
// accepted so callers can allocate directly from the SQL LIMIT.
TQEX_GROUP_KEY_C_API int32_t
tqex_group_key_unique_count_export_ordered_window(
    const tqex_group_key_unique_count_result *result,
    const tqex_group_key_unique_count_order_spec *spec, int64_t limit,
    int64_t offset, int64_t *keys_out, uint8_t *key_validity_out,
    int64_t *counts_out, int64_t output_capacity, int64_t *rows_written,
    char *error, size_t error_capacity);

TQEX_GROUP_KEY_C_API void tqex_group_key_unique_count_destroy(
    tqex_group_key_unique_count_result *result);

// Returns the number of active dense keys currently owned by the state, or -1
// when a failed encode poisoned a partially published persistent state.
TQEX_GROUP_KEY_C_API int64_t tqex_group_key_active_group_count(const tqex_group_key_state *state);

// Returns the dense group id reserved for NULL, -1 if no NULL group has been
// observed, or -2 when the persistent state is poisoned.
TQEX_GROUP_KEY_C_API int64_t tqex_group_key_null_group_id(const tqex_group_key_state *state);

// Returns the resident logical ATen tensor payload currently owned by the
// state, or -1 for a null/poisoned state.
TQEX_GROUP_KEY_C_API int64_t tqex_group_key_state_current_payload_bytes(
    const tqex_group_key_state *state);

// Returns the largest conservative logical tensor payload admitted by a
// preflight for this state, or -1 for a null/poisoned state.
TQEX_GROUP_KEY_C_API int64_t tqex_group_key_state_peak_payload_bytes(
    const tqex_group_key_state *state);

// Exports a bounded slice of numeric dense keys in dense-id order. Keys are
// widened to INT64 for output and can be exported in chunks by varying
// start_index.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_state_export_dense_keys(
    const tqex_group_key_state *state, int64_t start_index, int64_t *keys_out,
    int64_t keys_out_capacity, int64_t *keys_written, char *error, size_t error_capacity);

// Selects a bounded window of numeric or exact byte-lexicographic VARCHAR
// dense ids in SQL value order. Persistent sorted rank and TCR tensors remain
// resident; only the final selected dense-id window is copied to group_ids_out.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_state_select_topn_dense_ids(
    const tqex_group_key_state *state, const tqex_group_key_topn_spec *spec,
    int64_t *group_ids_out, int64_t group_ids_out_capacity, int64_t *group_ids_written,
    char *error, size_t error_capacity);

// Exports a bounded slice of resident VARCHAR dense keys in dense-id order.
// offsets_out must have room for at least one offset. When strings are written,
// the function emits N+1 offsets for N strings, with offsets_out[0] == 0 and
// offsets_out[N] == bytes_written. bytes_out is the raw byte buffer and the
// function stops before the first string that would exceed bytes_out_capacity;
// strings are never split across calls. null_group_id receives the reserved
// dense id for SQL NULL or -1 when no NULL group has been observed.
TQEX_GROUP_KEY_C_API int32_t tqex_group_key_state_export_dense_strings(
    const tqex_group_key_state *state, int64_t start_index, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out, int64_t bytes_out_capacity,
    int64_t *offsets_written, int64_t *bytes_written, int64_t *null_group_id,
    char *error, size_t error_capacity);

TQEX_GROUP_KEY_C_API void tqex_group_key_state_destroy(tqex_group_key_state *state);

#ifdef __cplusplus
}
#endif
