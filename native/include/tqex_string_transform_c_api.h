// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_STRING_TRANSFORM_C_API __declspec(dllexport)
#else
#define TQEX_STRING_TRANSFORM_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_STRING_TRANSFORM_C_API_VERSION 4u
#define TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY 256u
#define TQEX_STRING_TRANSFORM_DICTIONARY_LINEAGE_VERSION 1u
#define TQEX_STRING_TRANSFORM_DICTIONARY_SELECTED_MAX_ROWS 10000u

typedef enum tqex_string_transform_kind {
    // SQL length(VARCHAR): raw UTF-8 byte length minus bytes matching
    // 0b10xxxxxx. This intentionally preserves the original TQEX semantics
    // for malformed byte sequences instead of adding Unicode validation.
    TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH = 1,

    // Legacy anchored delimited-capture transform (default scheme+authority
    // extraction profile). Generalized parameterized anchored delimited capture
    // is exposed via TqexDelimitedCaptureSpec in tqex_string_engine_c_api.h and
    // res_string_key_agg_v2 in tqex_gpu_column_store_c_api.h.
    TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT = 2,

    // SQL substring(VARCHAR, start, length) over strict UTF-8 codepoints.
    // start is one-based and positive; length is non-negative. Invalid UTF-8
    // is rejected before an output column is appended.
    TQEX_STRING_TRANSFORM_UTF8_SUBSTRING = 3,

    // SQL strlen(VARCHAR): the number of bytes in the original value.
    TQEX_STRING_TRANSFORM_BYTE_LENGTH = 4,
} tqex_string_transform_kind;

typedef struct tqex_string_transform_spec {
    int32_t kind;
    int32_t reserved;
    int64_t start;
    int64_t length;
    // Hard logical ATen tensor payload limits for UTF8_SUBSTRING. Output
    // payload is offsets + bytes + validity. Temporary payload is preflighted
    // conservatively as 4096 + 96 * input_bytes + 160 * row_count. Input and
    // pre-existing batch columns are excluded. Existing transform kinds
    // require every parameter field below `kind` to be zero.
    int64_t max_output_payload_bytes;
    int64_t max_temporary_payload_bytes;
} tqex_string_transform_spec;

typedef struct tqex_string_transform_state tqex_string_transform_state;
typedef struct tqex_string_transform_dictionary_result
    tqex_string_transform_dictionary_result;
typedef struct tqex_string_transform_dictionary_selected_export
    tqex_string_transform_dictionary_selected_export;
typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_string_dictionary_state tqex_string_dictionary_state;

typedef struct tqex_string_transform_dictionary_info {
    uint64_t source_domain_id;
    uint64_t derived_domain_id;
    int64_t source_cardinality;
    int64_t derived_cardinality;
    int64_t derived_string_bytes;
    int64_t resident_payload_bytes;
    int32_t source_semantics;
    int32_t derived_semantics;
    int32_t transform_kind;
    uint32_t lineage_version;
} tqex_string_transform_dictionary_info;

typedef struct tqex_string_transform_dictionary_selected_view {
    const int64_t *offsets;
    const uint8_t *bytes;
    const uint8_t *validity;
    int64_t row_count;
    int64_t byte_count;
} tqex_string_transform_dictionary_selected_view;

TQEX_STRING_TRANSFORM_C_API uint32_t
tqex_string_transform_c_api_version(void);

// Returns 1 when the requested LibTorch backend can allocate and execute.
// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_backend_available(int32_t device_index, char *error,
                                        size_t error_capacity);

// Creates one strictly validated transform. UTF8_SUBSTRING requires start > 0,
// length >= 0, and non-negative output/temporary payload limits. Other kinds
// require every field after kind to be zero.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_state_create(
    const tqex_string_transform_spec *spec, int32_t device_index,
    tqex_string_transform_state **state, char *error, size_t error_capacity);

// Evaluates a resident VARCHAR slot and appends one resident result slot:
// INT64 for UTF8_CODEPOINT_LENGTH/BYTE_LENGTH, VARCHAR for
// URL_HOST_EXTRACT/UTF8_SUBSTRING.
// SQL validity is cloned from the input and batch selection is left unchanged.
// String payloads never cross to the host in this call.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_state_evaluate_batch(
    const tqex_string_transform_state *state, tqex_batch_state *batch,
    int32_t input_slot, int32_t *output_slot, char *error,
    size_t error_capacity);

// Evaluates against an authoritative dictionary domain when one is attached
// to input_slot. UTF8_CODEPOINT_LENGTH computes one INT64 value per category,
// caches that resident LUT on dictionary, and expands rows only through the
// authoritative INT32 codes. URL_HOST_EXTRACT caches category slices
// and optional exact-lex codes, preserving complete raw output for downstream
// consumers. Other transforms, mismatched domains, or rejected slice-cache
// admission use the ordinary raw VARCHAR path. Code-only VARCHAR input
// requires the category LUT. used_transform_lut is reset to zero on failure.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_state_evaluate_dictionary_batch(
    const tqex_string_transform_state *state,
    tqex_string_dictionary_state *dictionary, tqex_batch_state *batch,
    int32_t input_slot, int64_t max_transform_lut_cache_bytes,
    int32_t *output_slot, int32_t *used_transform_lut, char *error,
    size_t error_capacity);

// Prepares the URL host-extraction transform once over an
// authoritative source dictionary's categories. The immutable result owns a
// source-code -> derived-code INT32 LUT, a source-code -> UTF-8 length INT64
// LUT for the same source VARCHAR, and an exact unsigned-byte-lex derived
// category TCR. Its lineage is bound to source domain id/semantics/cardinality,
// transform kind, and TQEX_STRING_TRANSFORM_DICTIONARY_LINEAGE_VERSION.
//
// max_resident_payload_bytes bounds the shared result/state LUT/category
// tensors. Destroying the last result handle and its preparing transform state
// releases them.
// The dictionary additionally applies its own transform-cache and live-state
// budgets atomically. Reuse one prepared result across morsels; no raw row
// string payload is read by either apply call below.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_state_prepare_dictionary_result(
    const tqex_string_transform_state *state,
    tqex_string_dictionary_state *dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    int64_t max_resident_payload_bytes,
    tqex_string_transform_dictionary_result **result, char *error,
    size_t error_capacity);

// Validates the source domain lineage and appends one resident INT32 derived
// category-code column. Valid rows execute only source-code index_select;
// NULL rows use canonical code zero and retain cloned SQL validity. Batch
// selection is unchanged.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_dictionary_result_apply_codes_batch(
    const tqex_string_transform_dictionary_result *result,
    tqex_batch_state *batch, int32_t source_slot, int32_t *output_slot,
    char *error, size_t error_capacity);

// Appends source VARCHAR UTF-8 codepoint lengths from the category LUT built
// during the same category traversal as the derived-domain preparation.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_dictionary_result_apply_source_lengths_batch(
    const tqex_string_transform_dictionary_result *result,
    tqex_batch_state *batch, int32_t source_slot, int32_t *output_slot,
    char *error, size_t error_capacity);

TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_dictionary_result_info(
    const tqex_string_transform_dictionary_result *result,
    tqex_string_transform_dictionary_info *info, char *error,
    size_t error_capacity);

// Explicit diagnostic/final-materialization boundary. Copies the complete
// derived category table to caller-owned host buffers; it is not part of the
// per-morsel hot path. Capacities must be at least derived_cardinality + 1 and
// the final offset respectively. NULL pointers are accepted only for zero
// required elements.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_dictionary_result_copy_categories(
    const tqex_string_transform_dictionary_result *result,
    int64_t *offsets_out, int64_t offsets_capacity,
    uint8_t *bytes_out, int64_t bytes_capacity, char *error,
    size_t error_capacity);

// Gathers at most 10,000 caller-selected derived category codes on the result
// device, then copies only the packed selected TCR and validity to host-owned
// result buffers. validity may be NULL, meaning every code is valid. NULL
// rows receive canonical empty spans and do not require a valid category code.
// max_selected_string_bytes is checked before the selected payload crosses to
// the host. The returned view stays valid until destroy.
TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_dictionary_result_export_selected(
    const tqex_string_transform_dictionary_result *result,
    const int32_t *category_codes, const uint8_t *validity,
    int64_t row_count, int64_t max_selected_string_bytes,
    tqex_string_transform_dictionary_selected_export **selected,
    char *error, size_t error_capacity);

TQEX_STRING_TRANSFORM_C_API int32_t
tqex_string_transform_dictionary_selected_export_view(
    const tqex_string_transform_dictionary_selected_export *selected,
    tqex_string_transform_dictionary_selected_view *view, char *error,
    size_t error_capacity);

TQEX_STRING_TRANSFORM_C_API void
tqex_string_transform_dictionary_selected_export_destroy(
    tqex_string_transform_dictionary_selected_export *selected);

TQEX_STRING_TRANSFORM_C_API void
tqex_string_transform_dictionary_result_destroy(
    tqex_string_transform_dictionary_result *result);

TQEX_STRING_TRANSFORM_C_API void
tqex_string_transform_state_destroy(tqex_string_transform_state *state);

#ifdef __cplusplus
}
#endif
