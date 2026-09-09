// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_GROUPED_STRING_MIN_C_API __declspec(dllexport)
#else
#define TQEX_GROUPED_STRING_MIN_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_GROUPED_STRING_MIN_C_API_VERSION 1u
#define TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY 256u

typedef struct tqex_grouped_string_min_state tqex_grouped_string_min_state;
typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_string_dictionary_state tqex_string_dictionary_state;

TQEX_GROUPED_STRING_MIN_C_API uint32_t
tqex_grouped_string_min_c_api_version(void);

// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_GROUPED_STRING_MIN_C_API int32_t
tqex_grouped_string_min_backend_available(int32_t device_index, char *error,
                                          size_t error_capacity);

// max_group_count is a fail-closed upper bound. Resident per-group tensors are
// allocated lazily by reserve(), not at this maximum.
TQEX_GROUPED_STRING_MIN_C_API int32_t
tqex_grouped_string_min_state_create(
    int64_t max_group_count, int32_t device_index,
    tqex_grouped_string_min_state **state, char *error,
    size_t error_capacity);

// Geometrically grows resident metadata and advances the monotonic logical
// group range to [0, active_group_count). Physical spare capacity is never a
// valid group-id range.
TQEX_GROUPED_STRING_MIN_C_API int32_t
tqex_grouped_string_min_state_reserve(
    tqex_grouped_string_min_state *state, int64_t active_group_count,
    char *error, size_t error_capacity);

// Updates MIN(VARCHAR) from the current resident batch selection. SQL NULL is
// ignored. group_id_slot must be INT32/INT64; string_slot must retain complete
// raw VARCHAR bytes. Code-only input requires update_dictionary_batch below.
TQEX_GROUPED_STRING_MIN_C_API int32_t
tqex_grouped_string_min_state_update_batch(
    tqex_grouped_string_min_state *state, const tqex_batch_state *batch,
    int32_t group_id_slot, int32_t string_slot, char *error,
    size_t error_capacity);

// Additive capability: retain immutable dictionary tensors and reduce codes
// only; decode selected groups at finalize, even after the dictionary is freed.
// Further updates must use this entry point with the same dictionary domain.
TQEX_GROUPED_STRING_MIN_C_API int32_t
tqex_grouped_string_min_state_update_dictionary_batch(
    tqex_grouped_string_min_state *state,
    const tqex_string_dictionary_state *dictionary,
    const tqex_batch_state *batch, int32_t group_id_slot, int32_t string_slot,
    char *error, size_t error_capacity);

// Exports only the requested groups, preserving group_ids order. The output is
// a compact TCR buffer: offsets_out has group_id_count+1 entries and validity
// has group_id_count entries. Call once with all three output buffers NULL and
// zero capacities to obtain the required byte capacity in bytes_written.
TQEX_GROUPED_STRING_MIN_C_API int32_t
tqex_grouped_string_min_state_finalize_selected(
    const tqex_grouped_string_min_state *state, const int64_t *group_ids,
    int64_t group_id_count, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out,
    int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *bytes_written, char *error,
    size_t error_capacity);

TQEX_GROUPED_STRING_MIN_C_API void
tqex_grouped_string_min_state_destroy(tqex_grouped_string_min_state *state);

#ifdef __cplusplus
}
#endif
