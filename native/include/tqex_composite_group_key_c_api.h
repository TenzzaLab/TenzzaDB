#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_COMPOSITE_GROUP_KEY_C_API __declspec(dllexport)
#else
#define TQEX_COMPOSITE_GROUP_KEY_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_COMPOSITE_GROUP_KEY_C_API_VERSION 2u
#define TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY 256u
#define TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS 8u

typedef enum tqex_composite_group_key_scalar_type {
    TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 = 1,
    TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 = 2,
    TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING = 6,
} tqex_composite_group_key_scalar_type;

typedef struct tqex_composite_group_key_state tqex_composite_group_key_state;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_COMPOSITE_GROUP_KEY_C_API uint32_t tqex_composite_group_key_c_api_version(void);

// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t tqex_composite_group_key_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Creates an append-only dense encoder for one to eight INT32, INT64, or
// resident VARCHAR tuple components. DATE and TIMESTAMP use their physical
// INT32/INT64 carriers. VARCHAR identity is exact over raw bytes; SQL NULL is
// distinct from a valid empty string.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t tqex_composite_group_key_state_create(
    const int32_t *scalar_types, int32_t key_count, int32_t device_index,
    tqex_composite_group_key_state **state, char *error, size_t error_capacity);

// Encodes the selected rows into one resident INT64 dense-id column and appends
// it to batch. output_slot receives the appended slot. Dense ids are stable
// across calls and follow first-selected-row discovery order.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t tqex_composite_group_key_state_encode_batch(
    tqex_composite_group_key_state *state, tqex_batch_state *batch,
    const int32_t *key_slots, int32_t key_count, int32_t *output_slot,
    char *error, size_t error_capacity);

TQEX_COMPOSITE_GROUP_KEY_C_API int64_t
tqex_composite_group_key_active_group_count(const tqex_composite_group_key_state *state);

// Exports one numeric component in dense-id order. INT32 values are widened to
// INT64. NULL values have validity_out[i]==0 and a canonical value of zero.
// VARCHAR components are rejected and must use the string export API below.
// Host transfer occurs only at these explicit final-export boundaries.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_export_dense_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    int64_t start_index, int64_t *values_out, uint8_t *validity_out,
    int64_t capacity, int64_t *written, char *error, size_t error_capacity);

// Exports one VARCHAR component in dense-id order. offsets_out receives N+1
// offsets for N strings and starts at zero; validity_out receives N bytes.
// Export stops before the first string that would exceed bytes_out_capacity,
// and strings are never split across calls. NULL payloads are canonical empty
// spans and remain distinguishable from valid empty strings via validity_out.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_export_dense_string_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    int64_t start_index, int64_t *offsets_out, int64_t offsets_out_capacity,
    uint8_t *bytes_out, int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *offsets_written,
    int64_t *bytes_written, char *error, size_t error_capacity);

TQEX_COMPOSITE_GROUP_KEY_C_API void
tqex_composite_group_key_state_destroy(tqex_composite_group_key_state *state);

#ifdef __cplusplus
}
#endif
