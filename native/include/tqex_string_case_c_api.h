// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_exact_code_domain_c_api.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_STRING_CASE_C_API __declspec(dllexport)
#else
#define TQEX_STRING_CASE_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_STRING_CASE_C_API_VERSION 2u
#define TQEX_STRING_CASE_C_API_ERROR_CAPACITY 256u
#define TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION 1u
#define TQEX_STRING_CASE_DICTIONARY_SELECTED_MAX_ROWS 10000u

typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_string_case_state tqex_string_case_state;
typedef struct tqex_string_dictionary_state tqex_string_dictionary_state;
typedef struct tqex_string_case_dictionary_result
    tqex_string_case_dictionary_result;
typedef struct tqex_string_case_dictionary_selected_export
    tqex_string_case_dictionary_selected_export;

typedef struct tqex_string_case_literal {
    const uint8_t *bytes;
    int64_t byte_length;
} tqex_string_case_literal;

typedef struct tqex_string_case_dictionary_info {
    uint64_t source_domain_id;
    uint64_t derived_domain_id;
    int64_t source_cardinality;
    int64_t derived_cardinality;
    int64_t derived_string_bytes;
    int64_t resident_payload_bytes;
    int32_t source_semantics;
    int32_t derived_semantics;
    int32_t constant_dictionary_code;
    int32_t reused_source_domain;
    uint32_t lineage_version;
} tqex_string_case_dictionary_info;

typedef struct tqex_string_case_dictionary_selected_view {
    const int64_t *offsets;
    const uint8_t *bytes;
    const uint8_t *validity;
    int64_t row_count;
    int64_t byte_count;
} tqex_string_case_dictionary_selected_view;

TQEX_STRING_CASE_C_API uint32_t tqex_string_case_c_api_version(void);

// Returns 1 when the requested LibTorch backend can allocate and execute.
// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_backend_available(int32_t device_index, char *error,
                                   size_t error_capacity);

// Creates a reusable dual-integer zero-equality conditional string CASE state:
//
//   CASE WHEN cond_left = 0 AND cond_right = 0
//        THEN source ELSE '' END
//
// The state is reusable across morsels on one device.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_state_create(int32_t device_index,
                              tqex_string_case_state **state, char *error,
                              size_t error_capacity);

// Evaluates three resident input slots and appends one resident VARCHAR slot.
// Both numeric inputs must be resident INT32 or INT64 columns and source_slot
// must be VARCHAR. SQL NULL in either condition operand makes the condition
// false, producing a valid empty string for selected rows. A true condition
// with NULL source produces NULL. Unselected rows remain zero-length and
// invalid; the current selection tensor itself is never changed, and resetting
// it does not expose values that were intentionally skipped by this transform.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_state_evaluate_batch(
    const tqex_string_case_state *state, tqex_batch_state *batch,
    int32_t cond_left_slot, int32_t cond_right_slot,
    int32_t source_slot, int32_t *output_slot, char *error,
    size_t error_capacity);

// Prepares the code-preserving form of
//
//   CASE WHEN condition THEN source ELSE constant END
//
// over one finalized authoritative exact-binary-lex source dictionary. The
// v2 MVP accepts only the non-NULL empty-string constant. If empty already
// exists it is exact-lex code zero and the source domain is reused. Otherwise
// a derived exact-lex domain inserts empty at code zero and stores only an
// INT32 source-code + 1 remap and a derived offsets tensor; category bytes are
// shallow aliases and are never copied. The derived lineage binds the complete
// source domain, literal bytes, and CASE lineage version.
//
// max_resident_payload_bytes bounds result-owned remap/offset tensors. The
// source dictionary must remain alive until every prepared result is destroyed.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_state_prepare_dictionary_result(
    const tqex_string_case_state *state,
    tqex_string_dictionary_state *dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    const tqex_string_case_literal *constant,
    int64_t max_resident_payload_bytes,
    tqex_string_case_dictionary_result **result, char *error,
    size_t error_capacity);

// Appends one resident INT32 derived category-code column. condition_slot must
// be nullable BOOL and source_slot must retain the prepared authoritative
// source domain. SQL NULL condition chooses the constant. A true condition
// preserves source validity, while false/unknown produces valid empty. The
// current batch selection is unchanged; unselected output rows are invalid
// with canonical code zero. The hot path uses only tensor where/index_select.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_dictionary_result_apply_codes_batch(
    const tqex_string_case_dictionary_result *result,
    tqex_batch_state *batch, int32_t condition_slot,
    int32_t source_slot, int32_t *output_slot, char *error,
    size_t error_capacity);

// Additive application publishing authority bound to this exact output tensor
// pair and derived dictionary scope. Destroy the handle after consumption;
// applying CASE again produces a new pair and requires a new handle.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_dictionary_result_apply_codes_batch_with_domain(
    const tqex_string_case_dictionary_result *result,
    tqex_batch_state *batch, int32_t condition_slot, int32_t source_slot,
    int32_t *output_slot, tqex_exact_code_domain **domain,
    char *error, size_t error_capacity);

TQEX_STRING_CASE_C_API int32_t
tqex_string_case_dictionary_result_info(
    const tqex_string_case_dictionary_result *result,
    tqex_string_case_dictionary_info *info, char *error,
    size_t error_capacity);

// Materializes only the requested derived categories at the final host
// boundary. Duplicate codes are allowed. Invalid rows retain an empty span and
// are distinguished from valid empty by validity. The opaque export owns its
// host buffers until destroy.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_dictionary_result_export_selected(
    const tqex_string_case_dictionary_result *result,
    const int32_t *category_codes, const uint8_t *validity,
    int64_t row_count, int64_t max_selected_string_bytes,
    tqex_string_case_dictionary_selected_export **selected,
    char *error, size_t error_capacity);

TQEX_STRING_CASE_C_API int32_t
tqex_string_case_dictionary_selected_export_view(
    const tqex_string_case_dictionary_selected_export *selected,
    tqex_string_case_dictionary_selected_view *view, char *error,
    size_t error_capacity);

TQEX_STRING_CASE_C_API void
tqex_string_case_dictionary_selected_export_destroy(
    tqex_string_case_dictionary_selected_export *selected);

TQEX_STRING_CASE_C_API void
tqex_string_case_dictionary_result_destroy(
    tqex_string_case_dictionary_result *result);

TQEX_STRING_CASE_C_API void
tqex_string_case_state_destroy(tqex_string_case_state *state);

#ifdef __cplusplus
}
#endif
