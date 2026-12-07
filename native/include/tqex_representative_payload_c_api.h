// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_REPRESENTATIVE_PAYLOAD_C_API __declspec(dllexport)
#else
#define TQEX_REPRESENTATIVE_PAYLOAD_C_API \
    __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_REPRESENTATIVE_PAYLOAD_C_API_VERSION 2u
#define TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY 256u
#define TQEX_REPRESENTATIVE_PAYLOAD_MAX_COMPONENTS 8u
#define TQEX_REPRESENTATIVE_PAYLOAD_SELECTED_EXPORT_MAX_ROWS 4096u

typedef enum tqex_representative_payload_scalar_type {
    TQEX_REPRESENTATIVE_SCALAR_INT32 = 1,
    TQEX_REPRESENTATIVE_SCALAR_INT64 = 2,
    TQEX_REPRESENTATIVE_SCALAR_BOOL = 5,
    TQEX_REPRESENTATIVE_SCALAR_STRING = 6,
} tqex_representative_payload_scalar_type;

typedef enum tqex_representative_payload_validation_mode {
    TQEX_REPRESENTATIVE_PAYLOAD_PROVEN = 1,
    TQEX_REPRESENTATIVE_PAYLOAD_RUNTIME_EXACT = 2,
} tqex_representative_payload_validation_mode;

typedef struct tqex_representative_payload_state
    tqex_representative_payload_state;
typedef struct tqex_representative_payload_selected_export
    tqex_representative_payload_selected_export;
typedef struct tqex_batch_state tqex_batch_state;

typedef struct tqex_representative_payload_selected_component_view {
    int32_t scalar_type;
    const int64_t *values;
    const int64_t *offsets;
    const uint8_t *bytes;
    const uint8_t *validity;
    int64_t row_count;
    int64_t byte_count;
} tqex_representative_payload_selected_component_view;

TQEX_REPRESENTATIVE_PAYLOAD_C_API uint32_t
tqex_representative_payload_c_api_version(void);

// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_REPRESENTATIVE_PAYLOAD_C_API int32_t
tqex_representative_payload_backend_available(int32_t device_index,
                                              char *error,
                                              size_t error_capacity);

// Creates a bounded resident state for one to eight representative payload
// components. DATE, TIMESTAMP, and INT64-backed DECIMAL use their physical
// INT32/INT64 carriers. The live-payload bound includes state-owned arenas,
// conservative ATen workspace, and old/new arena overlap, but excludes the
// caller-owned batch and framework allocator metadata. INT64_MAX disables an
// individual bound.
TQEX_REPRESENTATIVE_PAYLOAD_C_API int32_t
tqex_representative_payload_state_create_bounded(
    const int32_t *scalar_types, int32_t payload_count,
    int32_t validation_mode, int32_t device_index, int64_t max_groups,
    int64_t max_string_bytes, int64_t max_live_payload_bytes,
    tqex_representative_payload_state **state, char *error,
    size_t error_capacity);

// Captures the first selected row for every newly discovered dense group id.
// group_id_slot must be a valid resident INT64 column. active_group_count is
// monotonic and every new id in [old_count, active_group_count) must occur in
// this selected morsel. RUNTIME_EXACT accumulates payload mismatches entirely
// on device; only finalize_validation synchronizes that result to the host.
TQEX_REPRESENTATIVE_PAYLOAD_C_API int32_t
tqex_representative_payload_state_capture_batch(
    tqex_representative_payload_state *state, const tqex_batch_state *batch,
    int32_t group_id_slot, const int32_t *payload_slots,
    int32_t payload_count, int64_t active_group_count,
    int64_t max_call_live_payload_bytes, char *error,
    size_t error_capacity);

// Reports a deferred exact-validation mismatch. A mismatch does not publish a
// partial result and leaves the state invalid for output.
TQEX_REPRESENTATIVE_PAYLOAD_C_API int32_t
tqex_representative_payload_state_finalize_validation(
    tqex_representative_payload_state *state, char *error,
    size_t error_capacity);

TQEX_REPRESENTATIVE_PAYLOAD_C_API int64_t
tqex_representative_payload_active_group_count(
    const tqex_representative_payload_state *state);
TQEX_REPRESENTATIVE_PAYLOAD_C_API int64_t
tqex_representative_payload_current_string_bytes(
    const tqex_representative_payload_state *state);
TQEX_REPRESENTATIVE_PAYLOAD_C_API int64_t
tqex_representative_payload_current_live_payload_bytes(
    const tqex_representative_payload_state *state);
TQEX_REPRESENTATIVE_PAYLOAD_C_API int64_t
tqex_representative_payload_peak_live_payload_bytes(
    const tqex_representative_payload_state *state);

// Dense final-window export. INT32/INT64/BOOL values are widened to INT64;
// NULL payloads have validity_out[i]==0 and a canonical zero value.
TQEX_REPRESENTATIVE_PAYLOAD_C_API int32_t
tqex_representative_payload_state_export_dense_component(
    const tqex_representative_payload_state *state, int32_t component_index,
    int64_t start_index, int64_t *values_out, uint8_t *validity_out,
    int64_t capacity, int64_t *written, char *error,
    size_t error_capacity);

// Dense final-window VARCHAR export. Strings are exact raw bytes and are never
// split across calls. offsets_out receives N+1 compact offsets, starting at
// zero; NULL and valid empty strings remain distinct via validity_out.
TQEX_REPRESENTATIVE_PAYLOAD_C_API int32_t
tqex_representative_payload_state_export_dense_string_component(
    const tqex_representative_payload_state *state, int32_t component_index,
    int64_t start_index, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out,
    int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *offsets_written,
    int64_t *bytes_written, char *error, size_t error_capacity);

// Tensorized arbitrary-order selected export. selected_dense_ids is copied to
// the target device once; every component is gathered in the caller's exact
// order, including duplicate ids. The opaque result owns packed CPU buffers
// until destroy. max_selected_string_bytes bounds the combined raw VARCHAR
// payload, while max_call_live_payload_bytes bounds state plus conservative
// device workspace before any output result is published.
TQEX_REPRESENTATIVE_PAYLOAD_C_API int32_t
tqex_representative_payload_state_export_selected(
    const tqex_representative_payload_state *state,
    const int64_t *selected_dense_ids, int64_t selected_count,
    int64_t max_selected_string_bytes,
    int64_t max_call_live_payload_bytes,
    tqex_representative_payload_selected_export **result, char *error,
    size_t error_capacity);

// Returns a read-only component view. Numeric components expose values and
// validity; VARCHAR components expose offsets, bytes, and validity. All
// pointers remain valid until selected_export_destroy.
TQEX_REPRESENTATIVE_PAYLOAD_C_API int32_t
tqex_representative_payload_selected_export_component_view(
    const tqex_representative_payload_selected_export *result,
    int32_t component_index,
    tqex_representative_payload_selected_component_view *view, char *error,
    size_t error_capacity);

TQEX_REPRESENTATIVE_PAYLOAD_C_API void
tqex_representative_payload_selected_export_destroy(
    tqex_representative_payload_selected_export *result);

TQEX_REPRESENTATIVE_PAYLOAD_C_API void
tqex_representative_payload_state_destroy(
    tqex_representative_payload_state *state);

#ifdef __cplusplus
}
#endif
