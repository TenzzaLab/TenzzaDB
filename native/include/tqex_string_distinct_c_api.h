#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_STRING_DISTINCT_C_API __declspec(dllexport)
#else
#define TQEX_STRING_DISTINCT_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_STRING_DISTINCT_C_API_VERSION 1u
#define TQEX_STRING_DISTINCT_C_API_ERROR_CAPACITY 256u

typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_string_distinct_state tqex_string_distinct_state;

TQEX_STRING_DISTINCT_C_API uint32_t tqex_string_distinct_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select a CUDA device.
TQEX_STRING_DISTINCT_C_API int32_t tqex_string_distinct_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Creates an empty streaming COUNT(DISTINCT string) state on the requested
// device.
TQEX_STRING_DISTINCT_C_API int32_t tqex_string_distinct_state_create(
    int32_t device_index, tqex_string_distinct_state **state, char *error,
    size_t error_capacity);

// Updates the state from one resident NativeBatch string slot. Only rows that
// are currently selected in batch->selection and valid in the string column are
// admitted. When dictionary codes are present they are used as an optional
// exact fast path for within-batch compaction before byte-wise verification.
TQEX_STRING_DISTINCT_C_API int32_t tqex_string_distinct_state_update_batch(
    tqex_string_distinct_state *state, const tqex_batch_state *batch,
    int32_t column_slot, char *error, size_t error_capacity);

// Finalizes the exact distinct count.
TQEX_STRING_DISTINCT_C_API int32_t tqex_string_distinct_state_finalize(
    const tqex_string_distinct_state *state, int64_t *distinct_count, char *error,
    size_t error_capacity);

TQEX_STRING_DISTINCT_C_API void tqex_string_distinct_state_destroy(
    tqex_string_distinct_state *state);

#ifdef __cplusplus
}
#endif
