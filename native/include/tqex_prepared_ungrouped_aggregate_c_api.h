// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_batch_c_api.h"
#include "tqex_aggregate_c_api.h"
#if defined(_WIN32)
#define TQEX_PREPARED_UNGROUPED_API __declspec(dllexport)
#else
#define TQEX_PREPARED_UNGROUPED_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define TQEX_PREPARED_UNGROUPED_AGGREGATE_C_API_VERSION 1u
#define TQEX_PREPARED_UNGROUPED_AGGREGATE_V2_C_API_VERSION 2u
#define TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS 2097152LL
#define TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_SPECS 16LL
typedef struct tqex_prepared_ungrouped_aggregate_state tqex_prepared_ungrouped_aggregate_state;
typedef enum tqex_prepared_ungrouped_selection_mode {
    TQEX_PREPARED_UNGROUPED_CURRENT_SELECTION = 0,
    TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY = 1
} tqex_prepared_ungrouped_selection_mode;
typedef struct tqex_prepared_ungrouped_aggregate_spec {
    int32_t kind; // COUNT_STAR, COUNT_VALUE, MIN or MAX from aggregate C API.
    int32_t scalar_type; // Physical batch INT32/INT64, not a SQL logical type.
    int32_t input_slot; // COUNT_STAR requires -1 and ignores scalar_type.
    int32_t reserved; // Must be zero.
} tqex_prepared_ungrouped_aggregate_spec;
typedef enum tqex_prepared_ungrouped_logical_input_type {
    TQEX_PREPARED_UNGROUPED_SIGNED8 = 8,
    TQEX_PREPARED_UNGROUPED_SIGNED16 = 16,
    TQEX_PREPARED_UNGROUPED_SIGNED32 = 32,
    TQEX_PREPARED_UNGROUPED_SIGNED64 = 64
} tqex_prepared_ungrouped_logical_input_type;
typedef enum tqex_prepared_ungrouped_avg_finalize {
    TQEX_PREPARED_UNGROUPED_AVG_NONE = 0,
    TQEX_PREPARED_UNGROUPED_AVG_DOUBLE_DIVIDE = 1,
    TQEX_PREPARED_UNGROUPED_AVG_HUGEINT_LONG_DOUBLE_DIVIDE = 2
} tqex_prepared_ungrouped_avg_finalize;
typedef struct tqex_prepared_ungrouped_aggregate_spec_v2 {
    int32_t kind; // Adds exact signed integer SUM and AVG to v1 kinds.
    int32_t scalar_type; // Physical INT32 for SIGNED8/16/32, INT64 for SIGNED64.
    int32_t input_slot;
    // The actual bound aggregate argument type, not the uncast SQL source.
    // In particular AVG(TINYINT) must be bound by the adapter to its actual
    // supported overload; direct SIGNED8 AVG is rejected, never guessed.
    int32_t logical_input_type; // COUNT_STAR requires zero; other kinds signed.
    int32_t avg_finalize; // NONE except AVG: SIGNED16 -> DOUBLE; 32/64 -> HUGEINT.
    int32_t reserved; // Zero. Prepare verifies valid source values fit the type.
} tqex_prepared_ungrouped_aggregate_spec_v2; // 24 bytes.
typedef struct tqex_prepared_ungrouped_aggregate_sum_metrics {
    uint32_t struct_size;
    uint32_t abi_version;
    int64_t sum_source_count;
    int64_t int32_fast_source_count;
    int64_t int64_fast_source_count;
    int64_t wide_source_count;
    int64_t avg_spec_count;
    int64_t sum_workspace_bytes; // Sum-owned retained lanes, already in base bytes.
    int64_t packed_export_bytes; // One D2H payload, <=384 bytes for v2.
} tqex_prepared_ungrouped_aggregate_sum_metrics; // 64 bytes.
typedef struct tqex_prepared_ungrouped_aggregate_metrics {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t prepared;
    int32_t capture_attempted;
    int32_t captured;
    int32_t capture_fallback;
    int32_t last_replay_used_graph;
    int32_t selection_mode;
    int64_t row_count;
    int64_t source_count;
    int64_t aggregate_count;
    int64_t all_valid_source_count;
    int64_t aminmax_source_count;
    int64_t replay_count;
    int64_t prepare_estimated_bytes;
    int64_t base_retained_bytes;
    int64_t private_pool_bytes;
    int64_t retained_bytes;
} tqex_prepared_ungrouped_aggregate_metrics; // 112 bytes.
TQEX_PREPARED_UNGROUPED_API uint32_t tqex_prepared_ungrouped_aggregate_c_api_version(void);
TQEX_PREPARED_UNGROUPED_API uint32_t tqex_prepared_ungrouped_aggregate_v2_c_api_version(void);
TQEX_PREPARED_UNGROUPED_API int32_t tqex_prepared_ungrouped_aggregate_create(
    const tqex_prepared_ungrouped_aggregate_spec *, int64_t spec_count,
    int32_t device_index, int64_t max_input_rows, int64_t max_workspace_bytes,
    int32_t selection_mode, tqex_prepared_ungrouped_aggregate_state **, char *, size_t);
// Additive create. The existing create/version/spec and 112-byte metrics stay
// unchanged; all lifecycle functions below also accept a v2-created handle.
// SUM exports INT128; AVG exports FLOAT64 with the explicitly bound convention.
// Both ignore NULL and return NULL on no valid rows. Same-source SUM/AVG share
// a fresh exact reduction on every replay. FLOAT/DECIMAL/unsigned are rejected.
TQEX_PREPARED_UNGROUPED_API int32_t tqex_prepared_ungrouped_aggregate_create_v2(
    const tqex_prepared_ungrouped_aggregate_spec_v2 *, int64_t spec_count,
    int32_t device_index, int64_t max_input_rows, int64_t max_workspace_bytes,
    int32_t selection_mode, tqex_prepared_ungrouped_aggregate_state **, char *, size_t);
// Once only, including failed attempts. Pins immutable source and validity storage.
// Caller owns the nonzero snapshot authority and must not mutate pinned inputs.
// Selection is not an immutable source; CURRENT_SELECTION copies it every replay.
// All-valid facts are measured from the pinned validity, never caller assertions.
// Workspace bounds conservative prepare/replay estimates AND measured retained
// storage plus private allocator segments, not total process peak. Aliases may
// be charged more than once. Failed prepare releases all tensor references.
TQEX_PREPARED_UNGROUPED_API int32_t tqex_prepared_ungrouped_aggregate_prepare(
    tqex_prepared_ungrouped_aggregate_state *, const tqex_batch_state *,
    uint64_t snapshot_id, char *, size_t);
// Once only. CPU/unsupported capture/accounting/budget returns 0 with fallback=1
// and a diagnostic, retaining eager replay. Only captured=1 authorizes Graph use.
TQEX_PREPARED_UNGROUPED_API int32_t tqex_prepared_ungrouped_aggregate_capture(
    tqex_prepared_ungrouped_aggregate_state *, char *, size_t);
// Caller serializes all operations. 0=success, 1=error, 2=PRISTINE_ONLY admission
// miss. The latter checks the opaque batch's native-maintained pristine proof;
// even a nonpristine all-true bitmap is rejected. EVERY replay attempt invalidates
// old output before validation, including identity and policy rejection. Export
// becomes available only after successful execution, never after a failed replay.
TQEX_PREPARED_UNGROUPED_API int32_t tqex_prepared_ungrouped_aggregate_replay(
    tqex_prepared_ungrouped_aggregate_state *, const tqex_batch_state *,
    uint64_t snapshot_id, char *, size_t);
// Exactly spec_count outputs; no partial publication. One bounded D2H copy.
// INT64 carrier for all supported physical types; adapter restores SQL types.
// Empty/all-NULL MIN/MAX -> NULL, COUNT -> non-NULL zero. SUM/AVG require create_v2.
TQEX_PREPARED_UNGROUPED_API int32_t tqex_prepared_ungrouped_aggregate_export(
    tqex_prepared_ungrouped_aggregate_state *, tqex_aggregate_result *,
    int64_t result_count, char *, size_t);
// Checks metadata_capacity before writing; getter reports actual retained bytes.
TQEX_PREPARED_UNGROUPED_API int32_t tqex_prepared_ungrouped_aggregate_get_metrics(
    const tqex_prepared_ungrouped_aggregate_state *,
    tqex_prepared_ungrouped_aggregate_metrics *, size_t metadata_capacity, char *, size_t);
// v2 handles only. Capacity checked before writing; version is 2, size is 64.
// base_retained_bytes in the original metrics includes all sum-owned storage;
// do not charge this breakdown a second time. No result values are exposed here.
TQEX_PREPARED_UNGROUPED_API int32_t tqex_prepared_ungrouped_aggregate_get_sum_metrics(
    const tqex_prepared_ungrouped_aggregate_state *,
    tqex_prepared_ungrouped_aggregate_sum_metrics *, size_t metadata_capacity, char *, size_t);
TQEX_PREPARED_UNGROUPED_API void tqex_prepared_ungrouped_aggregate_destroy(
    tqex_prepared_ungrouped_aggregate_state *);
#ifdef __cplusplus
}
#endif
