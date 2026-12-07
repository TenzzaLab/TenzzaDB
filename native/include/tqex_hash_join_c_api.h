#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_HASH_JOIN_C_API __declspec(dllexport)
#else
#define TQEX_HASH_JOIN_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_HASH_JOIN_C_API_VERSION 9u
#define TQEX_HASH_JOIN_C_API_ERROR_CAPACITY 256u

typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_hash_join_state tqex_hash_join_state;

typedef enum tqex_hash_join_scalar_type {
    TQEX_HASH_JOIN_SCALAR_INT32 = 1,
    TQEX_HASH_JOIN_SCALAR_INT64 = 2,
    TQEX_HASH_JOIN_SCALAR_FLOAT32 = 3,
    TQEX_HASH_JOIN_SCALAR_FLOAT64 = 4,
} tqex_hash_join_scalar_type;

typedef enum tqex_hash_join_kind {
    TQEX_HASH_JOIN_KIND_INNER = 1,
    TQEX_HASH_JOIN_KIND_LEFT = 2,
    TQEX_HASH_JOIN_KIND_SEMI = 3,
    TQEX_HASH_JOIN_KIND_ANTI = 4,
} tqex_hash_join_kind;

typedef enum tqex_hash_join_build_unique_index_kind {
    TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_NONE = 0,
    TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_DENSE = 1,
    TQEX_HASH_JOIN_BUILD_UNIQUE_INDEX_SORTED = 2,
} tqex_hash_join_build_unique_index_kind;

typedef struct tqex_hash_join_key_spec {
    int32_t scalar_type;
    const void *values;
    const uint8_t *validity;
} tqex_hash_join_key_spec;

typedef struct tqex_hash_join_result {
    int32_t status;
    int32_t join_kind;
    int64_t output_count;
    int64_t matched_build_count;
    int64_t unmatched_build_count;
    int64_t marker_count;
    char error[TQEX_HASH_JOIN_C_API_ERROR_CAPACITY];
} tqex_hash_join_result;

TQEX_HASH_JOIN_C_API uint32_t tqex_hash_join_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select a CUDA device.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_backend_available(int32_t device_index, char *error,
                                                              size_t error_capacity);

// Computes a stable hash join over fixed-width numeric keys.
// The implementation partitions by the combined row hash and only compares
// rows that fall into the same hash bucket, with exact key comparison guarding
// against hash collisions.
//
// INNER and LEFT write row-index pairs into build_row_indices/probe_row_indices.
// LEFT emits probe_row_indices=-1 for build rows with no match.
// SEMI and ANTI write the selected build row indices into build_row_indices and optionally
// write build-side match markers when match_markers is supplied.
//
// Keys are compared in the order provided. Build and probe key counts must match and be > 0.
// Validity masks use non-zero for valid; null rows never match.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_execute(
    const tqex_hash_join_key_spec *build_keys, int64_t build_key_count, int64_t build_row_count,
    const tqex_hash_join_key_spec *probe_keys, int64_t probe_key_count, int64_t probe_row_count,
    int32_t join_kind, int32_t device_index, int64_t *build_row_indices,
    int64_t build_row_indices_capacity, int64_t *probe_row_indices, int64_t probe_row_indices_capacity,
    uint8_t *match_markers, int64_t match_markers_capacity, tqex_hash_join_result *result,
    char *error, size_t error_capacity);

// Resident variant that reads key columns from build/probe NativeBatch objects.
// key_slots map join keys to resident batch column slots. Only rows selected by
// each batch's ATen selection participate in matching. Host row-index outputs
// are still copied at the boundary.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_execute_batch(
    const tqex_batch_state *build_batch, const int32_t *build_key_slots, int64_t build_key_count,
    const tqex_batch_state *probe_batch, const int32_t *probe_key_slots, int64_t probe_key_count,
    int32_t join_kind, int64_t *build_row_indices, int64_t build_row_indices_capacity,
    int64_t *probe_row_indices, int64_t probe_row_indices_capacity, uint8_t *match_markers,
    int64_t match_markers_capacity, tqex_hash_join_result *result, char *error,
    size_t error_capacity);

// Resident inner-join projection over build/probe NativeBatch objects. The
// output batch contains the requested build payload columns followed by the
// requested probe payload columns, with one row per exact match.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_execute_batch_project(
    const tqex_batch_state *build_batch, const int32_t *build_key_slots, int64_t build_key_count,
    const int32_t *build_payload_slots, int64_t build_payload_count,
    const tqex_batch_state *probe_batch, const int32_t *probe_key_slots, int64_t probe_key_count,
    const int32_t *probe_payload_slots, int64_t probe_payload_count,
    tqex_batch_state **result_batch, tqex_hash_join_result *result, char *error,
    size_t error_capacity);

// Creates a bounded persistent build-side hash index for streaming joins.
// The build side is the logical right input when probe_is_left=1, which is
// required by LEFT, SEMI, and ANTI so that large logical-left/fact morsels can
// be probed and consumed independently. INNER currently accepts either
// orientation, while every result remains deterministic and probe-major.
// Stateful keys are deliberately restricted to 1..8 INT32/INT64 components.
// Creation and execution may lower the process-global ATen thread pools to the
// configured TQEX_MAX_CPU_THREADS cap (never above 8) but never raise a lower
// caller setting.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_create(
    const int32_t *key_scalar_types, int64_t key_count, int32_t join_kind,
    int32_t probe_is_left, int64_t initial_build_capacity,
    int64_t max_build_rows, int32_t device_index,
    tqex_hash_join_state **state, char *error, size_t error_capacity);

// Creates a bounded persistent INNER, probe-left LEFT, or probe-output ANTI
// state with 1..8 INT32/INT64 keys and a hard logical ATen tensor payload
// budget. The first build update fixes a schema of 0..8 payload columns;
// supported payload types are INT32, INT64, FLOAT32, FLOAT64, BOOL, and
// VARCHAR. ANTI returns probe payloads only. The budget covers typed
// arenas/indexes and conservative transient upper bounds while growing,
// merging, existence matching, adding unmatched probe rows, and gathering. It
// excludes host staging containers, allocator metadata, and caching allocator
// reserves.
// Budget failures occur before state mutation and leave the state reusable.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_create_bounded(
    const int32_t *key_scalar_types, int64_t key_count, int32_t join_kind,
    int32_t probe_is_left, int64_t initial_build_capacity,
    int64_t max_build_rows, int64_t max_resident_payload_bytes,
    int32_t device_index, tqex_hash_join_state **state, char *error,
    size_t error_capacity);

// Creates an opt-in bounded persistent state for one build-unique INT32/INT64
// key. Valid build keys must be unique across all build morsels; duplicate
// NULL keys are allowed because NULL never matches. Finalize rejects duplicate
// valid keys before publishing the lookup index. A dense direct row map is
// selected when the inclusive key range is at most max_dense_key_range and its
// conservative live payload fits the resident budget; otherwise the state
// retains sorted unique keys and probes with searchsorted. A zero dense-range
// cap forces the sorted representation. Existing constructors remain the
// generic non-unique fallback.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_create_build_unique_bounded(
    int32_t key_scalar_type, int32_t join_kind, int32_t probe_is_left,
    int64_t initial_build_capacity, int64_t max_build_rows,
    int64_t max_resident_payload_bytes, int64_t max_dense_key_range,
    int32_t device_index, tqex_hash_join_state **state, char *error,
    size_t error_capacity);

// Creates the bounded build-output SEMI/EXISTS state used when the persisted
// build side is the logical left input (probe_is_left=0). This is additive to
// the v6 probe-output state: join_kind must be SEMI, keys are 1..8 INT32/INT64
// components, and the first build update establishes exactly one VARCHAR
// payload column. Every selected build row remains independently observable,
// including duplicate keys. The resident budget covers build arenas, indexes,
// the matched-build bitmap, and the finalized matched-row cache.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_create_build_output_bounded(
    const int32_t *key_scalar_types, int64_t key_count, int32_t join_kind,
    int32_t probe_is_left, int64_t initial_build_capacity,
    int64_t max_build_rows, int64_t max_resident_payload_bytes,
    int32_t device_index, tqex_hash_join_state **state, char *error,
    size_t error_capacity);

// Appends the selected build rows to geometrically grown resident arenas and
// inserts one exact-key hash run into a binary-carry index. Payload slots are
// fixed by the first update and must have the same schema on later morsels.
// The call copies no key or run metadata back to the host.
// A failure after resident mutation permanently poisons the state so a partial
// index can never be finalized or probed.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_build_update_batch(
    tqex_hash_join_state *state, const tqex_batch_state *build_batch,
    const int32_t *build_key_slots, int64_t build_key_count,
    const int32_t *build_payload_slots, int64_t build_payload_count,
    char *error, size_t error_capacity);

// Freezes the build-side arenas and lookup runs. At least one update is
// required to establish the payload schema; a zero-row update is sufficient
// for an empty build. Calling this function more than once is idempotent;
// build updates are rejected after the first call.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_finalize_build(
    tqex_hash_join_state *state, char *error, size_t error_capacity);

// Probes one selected resident morsel and immediately returns a resident
// result batch; the state never retains probe keys or payloads. Output order is
// probe row order, then append-order build row id for duplicates. With
// include_row_ids=0 (the normal SQL path), columns are requested probe payloads
// followed by persisted build payloads; SEMI/ANTI omit build payloads. With
// include_row_ids=1, two INT64 carriers are prepended: probe row id then build
// append-order row id. probe_row_id_slot=-1 means batch-local probe position;
// otherwise the slot must be INT32/INT64 and is widened exactly. LEFT-unmatched
// and every SEMI/ANTI build row-id carrier are invalid, as are build payloads
// for LEFT-unmatched rows.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_probe_batch_project(
    const tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_key_slots, int64_t probe_key_count,
    const int32_t *probe_payload_slots, int64_t probe_payload_count,
    int32_t include_row_ids, int32_t probe_row_id_slot,
    tqex_batch_state **result_batch, tqex_hash_join_result *result,
    char *error, size_t error_capacity);

// Bounded INNER/LEFT/ANTI probe with 0..8 supported payload columns. INNER and
// LEFT output requested probe payloads followed by the persisted build payload
// schema; LEFT-unmatched build payloads and build row ids are NULL. ANTI emits
// requested probe payloads only and returns selected probe rows with no match.
// Candidate expansion, exact matches, output row count, fixed/VARCHAR result
// bytes, per-column gather workspaces, and total logical tensor payload are
// checked before the corresponding allocations. A budget failure is read-only
// and leaves the finalized state reusable. No bulk key, row-id, or payload
// tensor is materialized on the host; dynamic-shape metadata synchronization
// remains subject to the final performance gate.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_probe_batch_project_bounded(
    const tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_key_slots, int64_t probe_key_count,
    const int32_t *probe_payload_slots, int64_t probe_payload_count,
    int32_t include_row_ids, int32_t probe_row_id_slot,
    int64_t max_output_rows, int64_t max_output_payload_bytes,
    int64_t max_live_payload_bytes, tqex_batch_state **result_batch,
    tqex_hash_join_result *result, char *error, size_t error_capacity);

// Accumulates exact EXISTS matches from one selected probe morsel into the
// resident matched-build bitmap. Duplicate probes, within or across morsels,
// are idempotent; NULL keys never match. The row/live caps are checked before
// match workspaces are allocated. A rejected morsel does not mutate the state
// and may be retried. No bulk key, row-id, or payload tensor is materialized
// on the host. CUDA nonzero/dynamic-shape metadata synchronization remains a
// known performance risk and must therefore qualify at the final 2x gate.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_accumulate_build_matches(
    tqex_hash_join_state *state, const tqex_batch_state *probe_batch,
    const int32_t *probe_key_slots, int64_t probe_key_count,
    int64_t max_probe_rows, int64_t max_live_payload_bytes,
    tqex_hash_join_result *result, char *error, size_t error_capacity);

// Freezes build-match accumulation and creates an append-order resident cache
// of matched build row ids. This is idempotent. It never copies the id set to
// the host; only scalar counts cross the API boundary. Accumulation is rejected
// after this call. A resident-budget failure happens before cache allocation
// and leaves the state retryable.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_finalize_build_matches(
    tqex_hash_join_state *state, tqex_hash_join_result *result,
    char *error, size_t error_capacity);

// Projects one append-order window of the persisted build VARCHAR payload.
// window_offset is an offset into matched rows, not a build row id. At most
// max_output_rows are returned. matched_build_total, window_row_count, and
// next_window_offset are scalar control metadata; next_window_offset equals
// matched_build_total at end-of-stream. Row/output-byte/live-byte limits are
// hard pre-allocation budgets. Budget failures are read-only and retryable.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_project_matched_build_window(
    const tqex_hash_join_state *state, int64_t window_offset,
    int64_t max_output_rows, int64_t max_output_payload_bytes,
    int64_t max_live_payload_bytes, tqex_batch_state **result_batch,
    int64_t *matched_build_total, int64_t *window_row_count,
    int64_t *next_window_offset, char *error, size_t error_capacity);

// Read-only host metadata. These functions never inspect resident key data and
// return -1 for a null state.
TQEX_HASH_JOIN_C_API int64_t tqex_hash_join_state_build_row_count(
    const tqex_hash_join_state *state);
TQEX_HASH_JOIN_C_API int64_t tqex_hash_join_state_allocated_build_capacity(
    const tqex_hash_join_state *state);
TQEX_HASH_JOIN_C_API int64_t tqex_hash_join_state_index_run_count(
    const tqex_hash_join_state *state);
// Returns the finalized build-unique index representation. Generic and
// unfinalized states return NONE; a null state returns -1.
TQEX_HASH_JOIN_C_API int32_t tqex_hash_join_state_build_unique_index_kind(
    const tqex_hash_join_state *state);
// Exact sum of currently state-owned logical ATen tensor payloads, including
// the v7 matched-build bitmap/cache. Aliased tensor views may be counted more
// than once, making this conservative.
TQEX_HASH_JOIN_C_API int64_t tqex_hash_join_state_current_payload_bytes(
    const tqex_hash_join_state *state);
// Maximum conservative payload preflight observed by bounded build/probe.
// Probe peaks include the simultaneously-live probe/result/transient tensor
// payload upper bound. Allocator metadata and caching reserves are excluded.
TQEX_HASH_JOIN_C_API int64_t tqex_hash_join_state_peak_payload_bytes(
    const tqex_hash_join_state *state);

TQEX_HASH_JOIN_C_API void tqex_hash_join_state_destroy(
    tqex_hash_join_state *state);

#ifdef __cplusplus
}
#endif
