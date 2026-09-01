#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_SORT_C_API __declspec(dllexport)
#else
#define TQEX_SORT_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_SORT_C_API_VERSION 3u
#define TQEX_SORT_C_API_ERROR_CAPACITY 256u

typedef struct tqex_batch_state tqex_batch_state;

typedef enum tqex_sort_scalar_type {
    TQEX_SORT_SCALAR_INT32 = 1,
    TQEX_SORT_SCALAR_INT64 = 2,
    TQEX_SORT_SCALAR_FLOAT32 = 3,
    TQEX_SORT_SCALAR_FLOAT64 = 4,
    TQEX_SORT_SCALAR_STRING = 5,
} tqex_sort_scalar_type;

typedef struct tqex_sort_key_spec {
    int32_t scalar_type;
    int32_t descending;
    int32_t nulls_first;
    const void *values;
    const uint8_t *validity;
} tqex_sort_key_spec;

typedef struct tqex_sort_batch_key_spec {
    int32_t slot;
    int32_t scalar_type;
    int32_t descending;
    int32_t nulls_first;
} tqex_sort_batch_key_spec;

TQEX_SORT_C_API uint32_t tqex_sort_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select a CUDA device.
TQEX_SORT_C_API int32_t tqex_sort_backend_available(int32_t device_index, char *error,
                                                    size_t error_capacity);

// Computes a stable lexicographic row-index permutation over one or more fixed-width keys.
// Keys are compared in the order provided, each key may be ascending or descending, and each
// key may independently request NULLS FIRST or NULLS LAST. Validity masks use non-zero for valid.
// limit < 0 means "all rows after offset"; offset must be non-negative.
// row_indices must have room for at least the returned count.
TQEX_SORT_C_API int32_t tqex_sort_row_indices(const tqex_sort_key_spec *keys, int64_t key_count,
                                              int64_t row_count, int64_t limit, int64_t offset,
                                              int32_t device_index, int64_t *row_indices,
                                              int64_t row_indices_capacity,
                                              int64_t *row_indices_count, char *error,
                                              size_t error_capacity);

// Resident variant that reads key columns from a NativeBatch and sorts only the
// currently selected rows. Each key spec names the resident column slot and
// preserves the same ascending/descending and NULLS FIRST/LAST semantics as the
// host API. The returned indices always refer to the original batch row numbers.
TQEX_SORT_C_API int32_t tqex_sort_row_indices_batch(const tqex_batch_state *batch,
                                                    const tqex_sort_batch_key_spec *keys,
                                                    int64_t key_count, int64_t limit,
                                                    int64_t offset, int64_t *row_indices,
                                                    int64_t row_indices_capacity,
                                                    int64_t *row_indices_count, char *error,
                                                    size_t error_capacity);

#ifdef __cplusplus
}
#endif
