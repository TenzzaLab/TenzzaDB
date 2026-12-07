#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_BATCH_C_API __declspec(dllexport)
#else
#define TQEX_BATCH_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_BATCH_C_API_VERSION 8u
#define TQEX_BATCH_C_API_ERROR_CAPACITY 256u

typedef enum tqex_batch_scalar_type {
    TQEX_BATCH_SCALAR_INT32 = 1,
    TQEX_BATCH_SCALAR_INT64 = 2,
    TQEX_BATCH_SCALAR_FLOAT32 = 3,
    TQEX_BATCH_SCALAR_FLOAT64 = 4,
    TQEX_BATCH_SCALAR_BOOL = 5,
    TQEX_BATCH_SCALAR_STRING = 6,
} tqex_batch_scalar_type;

typedef enum tqex_dictionary_semantics {
    TQEX_DICTIONARY_SEMANTICS_NONE = 0,
    TQEX_DICTIONARY_SEMANTICS_BATCH_LOCAL_HINT = 1,
    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 = 2,
} tqex_dictionary_semantics;

typedef struct tqex_dictionary_domain {
    uint64_t id;
    int64_t cardinality;
    int32_t semantics;
} tqex_dictionary_domain;

typedef struct tqex_batch_scalar_value {
    int32_t scalar_type;
    int32_t is_null;
    int64_t int64_value;
    double double_value;
} tqex_batch_scalar_value;

typedef enum tqex_batch_gather_mode {
    TQEX_BATCH_GATHER_SELECTION = 1,
    TQEX_BATCH_GATHER_ROW_INDICES = 2,
} tqex_batch_gather_mode;

typedef struct tqex_batch_column_export {
    int32_t scalar_type;
    int64_t row_count;
    int64_t values_bytes;
    int64_t validity_bytes;
    int64_t offsets_count;
    int64_t string_bytes;
} tqex_batch_column_export;

typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_column_page tqex_column_page;

TQEX_BATCH_C_API uint32_t tqex_batch_c_api_version(void);

// Creates one query-owned resident morsel. device_index=-1 selects LibTorch
// CPU and non-negative values select CUDA. row_count may be zero.
TQEX_BATCH_C_API int32_t tqex_batch_create(int64_t row_count, int32_t device_index,
                                           tqex_batch_state **state, char *error,
                                           size_t error_capacity);

// Copies one dense host column into the batch exactly once. validity is an
// optional byte-per-row mask where non-zero means valid. The returned slot is
// stable for the lifetime of the batch.
TQEX_BATCH_C_API int32_t tqex_batch_add_column(tqex_batch_state *state, const void *data,
                                               int32_t scalar_type, const uint8_t *validity,
                                               int32_t *slot, char *error,
                                               size_t error_capacity);

// Appends one scalar broadcast column directly on the batch device without a
// host row array. FLOAT64 and INT64 are supported. is_null=1 creates a zero
// payload with all-false validity; otherwise the selected typed value is
// repeated for every row. The batch selection is never read or modified.
TQEX_BATCH_C_API int32_t tqex_batch_append_scalar(
    tqex_batch_state *state, const tqex_batch_scalar_value *value,
    int32_t *slot, char *error, size_t error_capacity);

// Adds one offsets+bytes string column. offsets contains row_count+1 entries,
// offsets[0]=0, and offsets[row_count]=byte_length. dictionary_codes is optional.
TQEX_BATCH_C_API int32_t tqex_batch_add_string_column(
    tqex_batch_state *state, const int64_t *offsets, const uint8_t *bytes,
    int64_t byte_length, const uint8_t *validity, const int32_t *dictionary_codes,
    int32_t *slot, char *error, size_t error_capacity);

// Captures one resident column as an immutable opaque page without copying its
// tensor storage. Dictionary codes and provenance are deliberately excluded.
// The caller owns the returned page and must destroy it.
TQEX_BATCH_C_API int32_t tqex_batch_capture_column_page(
    const tqex_batch_state *state, int32_t column_slot,
    tqex_column_page **page, char *error, size_t error_capacity);

// Shallow-attaches an immutable page to a query-owned batch. The batch gets a
// local column descriptor, so selection and dictionary metadata remain local.
TQEX_BATCH_C_API int32_t tqex_batch_attach_column_page(
    tqex_batch_state *state, const tqex_column_page *page, int32_t *slot,
    char *error, size_t error_capacity);

TQEX_BATCH_C_API int64_t tqex_column_page_row_count(
    const tqex_column_page *page);
TQEX_BATCH_C_API int32_t tqex_column_page_device_index(
    const tqex_column_page *page);
TQEX_BATCH_C_API int32_t tqex_column_page_scalar_type(
    const tqex_column_page *page);
TQEX_BATCH_C_API int64_t tqex_column_page_resident_bytes(
    const tqex_column_page *page);
TQEX_BATCH_C_API void tqex_column_page_destroy(tqex_column_page *page);

// Attaches authoritative INT32 codes to an existing resident VARCHAR column.
// The code buffer contains exactly one entry per batch row. Valid rows use
// [0, cardinality); NULL rows use canonical zero. Legacy dictionary_codes
// supplied by add_string_column remain semantics NONE until explicitly
// attached here.
TQEX_BATCH_C_API int32_t tqex_batch_attach_dictionary_domain(
    tqex_batch_state *state, int32_t string_slot, const int32_t *codes,
    int64_t code_count, const tqex_dictionary_domain *domain, char *error,
    size_t error_capacity);

TQEX_BATCH_C_API int32_t tqex_batch_query_dictionary_domain(
    const tqex_batch_state *state, int32_t string_slot,
    tqex_dictionary_domain *domain, char *error, size_t error_capacity);

// Clears both authoritative provenance and resident codes. Identity
// projections/gathers reattach through the internal propagation helper;
// transforms and concatenations must call clear.
TQEX_BATCH_C_API int32_t tqex_batch_clear_dictionary_domain(
    tqex_batch_state *state, int32_t string_slot, char *error,
    size_t error_capacity);

// Preflights a dense host gather for either the current batch selection or an
// explicit host INT64 row-index array. Selection mode requires row_indices=NULL
// and row_indices_count=0. Explicit indices preserve caller order.
TQEX_BATCH_C_API int32_t tqex_batch_export_column_metadata(
    const tqex_batch_state *state, int32_t column_slot, int32_t gather_mode,
    const int64_t *row_indices, int64_t row_indices_count,
    tqex_batch_column_export *result, char *error, size_t error_capacity);

// Gathers one column using the same selection contract as metadata preflight.
// Fixed-width output uses values+validity. VARCHAR output uses
// offsets+string_bytes+validity. Capacities are bytes except offsets_capacity,
// which is an INT64 element count. All capacities are validated before writes.
TQEX_BATCH_C_API int32_t tqex_batch_gather_column(
    const tqex_batch_state *state, int32_t column_slot, int32_t gather_mode,
    const int64_t *row_indices, int64_t row_indices_count, void *values,
    int64_t values_capacity, uint8_t *validity, int64_t validity_capacity,
    int64_t *offsets, int64_t offsets_capacity, uint8_t *string_bytes,
    int64_t string_bytes_capacity, char *error, size_t error_capacity);

TQEX_BATCH_C_API int64_t tqex_batch_row_count(const tqex_batch_state *state);
// Produces a new batch holding exactly the gathered rows of ``state`` in
// gather order, and returns it with every row selected. The source batch is
// never modified. Column descriptors, validity, VARCHAR payloads and
// authoritative dictionary codes/domains are preserved, so a compacted batch
// may replace its source wherever the row set, not the row identity, is the
// contract. The caller owns the returned batch and must destroy it.
TQEX_BATCH_C_API int32_t tqex_batch_compact(
    const tqex_batch_state *state, int32_t gather_mode,
    const int64_t *row_indices, int64_t row_indices_count,
    tqex_batch_state **out, char *error, size_t error_capacity);
TQEX_BATCH_C_API int32_t tqex_batch_column_count(const tqex_batch_state *state);
TQEX_BATCH_C_API int32_t tqex_batch_device_index(const tqex_batch_state *state);
TQEX_BATCH_C_API int32_t tqex_batch_export_selection(
    const tqex_batch_state *state, int64_t *row_indices, int64_t row_indices_capacity,
    int64_t *row_indices_count, char *error, size_t error_capacity);
TQEX_BATCH_C_API int32_t tqex_batch_reset_selection(tqex_batch_state *state, char *error,
                                                    size_t error_capacity);
// Drops append-only derived columns while retaining the first raw_column_count
// resident columns, resets selection to all rows, and invalidates batch-local
// execution caches. Used to replay query-owned raw scan morsels safely.
TQEX_BATCH_C_API int32_t tqex_batch_truncate_columns(
    tqex_batch_state *state, int32_t raw_column_count, char *error,
    size_t error_capacity);
// Intersects the resident selection with one resident BOOL column. SQL WHERE
// semantics retain only rows where the BOOL is both valid and TRUE:
// selection = selection & bool_validity & bool_value. The operation is
// append-only across repeated calls until tqex_batch_reset_selection.
TQEX_BATCH_C_API int32_t tqex_batch_intersect_selection_bool_slot(
    tqex_batch_state *state, int32_t bool_slot, char *error,
    size_t error_capacity);
TQEX_BATCH_C_API void tqex_batch_destroy(tqex_batch_state *state);

#ifdef __cplusplus
}
#endif
