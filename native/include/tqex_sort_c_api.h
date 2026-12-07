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

#define TQEX_SORT_C_API_VERSION 7u
#define TQEX_SORT_C_API_ERROR_CAPACITY 256u
#define TQEX_ROW_TOPN_MAX_WINDOW 10000u
#define TQEX_BOUNDED_TOPN_MAX_WINDOW 10000u

typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_string_dictionary_state tqex_string_dictionary_state;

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

// Optional ROCm entry point. Input has already been filtered. VARCHAR values
// are int64 offsets into bytes. The first min(rows, window) row ids are written.
typedef struct tqex_host_window_key {
    int32_t type, descending, nulls_first;
    const void *values;
    const uint8_t *validity, *bytes;
    int64_t byte_count;
} tqex_host_window_key;
TQEX_SORT_C_API int32_t tqex_rocm_host_window_v1(const tqex_host_window_key *keys, int32_t nkeys,
    int64_t rows, int32_t window, int32_t device, int64_t *ids, size_t capacity, char *error, size_t error_capacity);

typedef struct tqex_row_topn_column_spec {
    int32_t slot;
    int32_t scalar_type;
} tqex_row_topn_column_spec;

typedef struct tqex_row_topn_output_column {
    int32_t scalar_type;
    void *values;
    int64_t values_capacity;
    int64_t *string_offsets;
    int64_t string_offsets_capacity;
    uint8_t *string_bytes;
    int64_t string_bytes_capacity;
    uint8_t *validity;
    int64_t validity_capacity;
    int64_t required_string_bytes;
} tqex_row_topn_output_column;

typedef struct tqex_row_topn_state tqex_row_topn_state;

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

// Selects a stable bounded numeric row window from the currently selected
// rows of a resident batch. The MVP accepts exactly one fixed-width numeric
// key (INT32, INT64, FLOAT32, or FLOAT64), applies its ascending/descending
// and NULLS FIRST/LAST policy, and returns only the selected row ids after the
// offset. limit+offset must be no greater than
// TQEX_BOUNDED_TOPN_MAX_WINDOW; key/payload columns never leave the device.
TQEX_SORT_C_API int32_t tqex_sort_bounded_row_indices_batch(
    const tqex_batch_state *batch, const tqex_sort_batch_key_spec *keys,
    int64_t key_count, int64_t limit, int64_t offset, int64_t *row_indices,
    int64_t row_indices_capacity, int64_t *row_indices_count, char *error,
    size_t error_capacity);

// Maintains a bounded stable ROW_TOP_N window across resident batches. The
// state retains limit+offset rows (at most TQEX_ROW_TOPN_MAX_WINDOW) and all
// key/payload tensors on the requested device. max_input_rows bounds each
// update; max_live_payload_bytes bounds old+incoming candidates and the
// published retained state.
TQEX_SORT_C_API int32_t tqex_row_topn_state_create(
    const tqex_sort_batch_key_spec *keys, int64_t key_count,
    const tqex_row_topn_column_spec *payloads, int64_t payload_count,
    int64_t limit, int64_t offset, int64_t max_input_rows,
    int64_t max_live_payload_bytes, int32_t device_index,
    tqex_row_topn_state **state, char *error, size_t error_capacity);

// Binds one finalized authoritative exact-binary-lex dictionary to every
// VARCHAR key/payload that references slot. Binding is optional: without it,
// a VARCHAR payload retains the exact raw fallback needed for final export.
// A bound VARCHAR is code-only in the persistent candidate state and decodes
// only the selected final window. The dictionary is non-owning and the caller
// must keep it alive until after tqex_row_topn_state_destroy. Binding is only
// valid before the first update and a later domain/device mismatch fails
// closed.
TQEX_SORT_C_API int32_t tqex_row_topn_state_bind_dictionary(
    tqex_row_topn_state *state, int32_t slot,
    const tqex_string_dictionary_state *dictionary, char *error,
    size_t error_capacity);

TQEX_SORT_C_API int32_t tqex_row_topn_state_update(
    tqex_row_topn_state *state, const tqex_batch_state *batch,
    char *error, size_t error_capacity);

// Sizing calls may pass null buffers with zero capacities. row_count and each
// output's required_string_bytes are always populated on success.
TQEX_SORT_C_API int32_t tqex_row_topn_state_finalize(
    const tqex_row_topn_state *state, tqex_row_topn_output_column *outputs,
    int64_t output_count, int64_t *row_count, char *error,
    size_t error_capacity);

TQEX_SORT_C_API void tqex_row_topn_state_destroy(tqex_row_topn_state *state);

#ifdef __cplusplus
}
#endif
