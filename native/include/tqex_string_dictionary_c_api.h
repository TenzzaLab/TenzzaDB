// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_batch_c_api.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_STRING_DICTIONARY_C_API __declspec(dllexport)
#else
#define TQEX_STRING_DICTIONARY_C_API \
    __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_STRING_DICTIONARY_C_API_VERSION 1u
#define TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY 256u
#define TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS 4096u
#define TQEX_STRING_DICTIONARY_PREDICATE_LUT_MAX_ENTRIES 64u
#define TQEX_STRING_DICTIONARY_TRANSFORM_LUT_MAX_ENTRIES 32u

typedef enum tqex_string_dictionary_phase {
    TQEX_STRING_DICTIONARY_BUILDING = 1,
    TQEX_STRING_DICTIONARY_FINALIZED = 2,
    TQEX_STRING_DICTIONARY_POISONED = 3,
} tqex_string_dictionary_phase;

typedef enum tqex_string_dictionary_workspace_operation {
    TQEX_STRING_DICTIONARY_WORKSPACE_UPDATE = 1,
    TQEX_STRING_DICTIONARY_WORKSPACE_FINALIZE = 2,
    TQEX_STRING_DICTIONARY_WORKSPACE_ATTACH = 3,
    TQEX_STRING_DICTIONARY_WORKSPACE_EXPORT = 4,
} tqex_string_dictionary_workspace_operation;

typedef struct tqex_string_dictionary_state tqex_string_dictionary_state;
typedef struct tqex_string_dictionary_selected_export
    tqex_string_dictionary_selected_export;

typedef struct tqex_string_dictionary_selected_view {
    const int64_t *offsets;
    const uint8_t *bytes;
    const uint8_t *validity;
    int64_t row_count;
    int64_t byte_count;
} tqex_string_dictionary_selected_view;

TQEX_STRING_DICTIONARY_C_API uint32_t
tqex_string_dictionary_c_api_version(void);

// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Creates a bounded exact binary-lex dictionary builder. The state accepts at
// most max_rows distinct ROWIDs, max_unique_values valid raw-byte categories,
// and max_string_bytes valid input/category bytes. max_live_payload_bytes
// bounds state-owned tensors, old/new publication overlap, and conservative
// ATen build/finalize workspace. Caller-owned batches and allocator metadata
// are outside this logical-payload contract.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_create_bounded(
    int64_t max_rows, int64_t max_unique_values,
    int64_t max_string_bytes, int64_t max_live_payload_bytes,
    int32_t device_index, tqex_string_dictionary_state **state,
    char *error, size_t error_capacity);

// Optional BUILDING-only budget for an immutable CPU category mirror. Zero
// (the default) disables additional CUDA-to-host payload. CPU dictionaries
// reuse their category tensors without additional ownership even at zero.
// Finalize omits the optional mirror if its payload or conservative build
// overlap would exceed this budget or the state's original max_live bound.
// Configure before dictionary registry publication; FINALIZED states reject
// changes so warm exports cannot add uncharged persistent memory.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_set_host_category_mirror_budget(
    tqex_string_dictionary_state *state, int64_t max_owned_bytes,
    char *error, size_t error_capacity);

// Ready is 0 while BUILDING and 0/1 when FINALIZED. Owned bytes are additional
// CPU tensor payload, included in current_live_payload_bytes; CPU aliases cost
// zero. Both getters return -1 for NULL/poisoned state.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_host_category_mirror_ready(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_host_category_mirror_owned_bytes(
    const tqex_string_dictionary_state *state);

// Appends one pristine full-selection resident morsel. row_id_slot must be a
// valid non-NULL INT64 column; string_slot must be VARCHAR. SQL NULL strings
// retain row validity but contribute no dictionary category or bytes.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_update_batch(
    tqex_string_dictionary_state *state, const tqex_batch_state *batch,
    int32_t row_id_slot, int32_t string_slot, char *error,
    size_t error_capacity);

// Atomically publishes immutable tensors: sorted ROWIDs, row-aligned INT32
// exact-lex codes/validity, and a code-ordered category TCR. Duplicate or
// negative ROWIDs fail before publication. A pre-publication failure leaves
// BUILDING state reusable; a test-injected post-publication failure poisons it.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_finalize(
    tqex_string_dictionary_state *state,
    int64_t expected_row_count_at_eof, char *error,
    size_t error_capacity);

// Resolves batch ROWIDs against a FINALIZED dictionary and attaches one
// authoritative GLOBAL_EXACT_BINARY_LEX_V1 domain. A non-negative string_slot
// attaches to an existing raw VARCHAR column. string_slot=-1 appends a
// code-only VARCHAR column whose codes/validity are authoritative and whose
// raw TCR is a canonical empty placeholder; callers may use that mode only
// when every downstream consumer is dictionary-code-only. Contiguous ROWID
// ranges alias immutable cache tensors through narrow views; arbitrary ROWIDs
// use index_select. attached_payload_bytes reports only batch-owned gathered
// codes/validity (zero for cache-backed views). Missing ROWIDs or raw-column
// validity drift fail without modifying the batch.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_attach_batch(
    const tqex_string_dictionary_state *state, tqex_batch_state *batch,
    int32_t row_id_slot, int32_t string_slot,
    int64_t max_call_live_payload_bytes,
    int64_t *attached_payload_bytes, char *error,
    size_t error_capacity);

// Uses the same conservative estimator as UPDATE/FINALIZE/ATTACH/EXPORT.
// row_count/string_bytes are the incoming call dimensions for UPDATE,
// ATTACH, and EXPORT; FINALIZE ignores them. required_live_payload_bytes is
// reset to -1 on failure. This is a diagnostic/preflight contract, not a
// reservation, so the subsequent mutating call rechecks the same bound.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_estimate_live_payload(
    const tqex_string_dictionary_state *state, int32_t operation,
    int64_t row_count, int64_t string_bytes,
    int64_t *required_live_payload_bytes, char *error,
    size_t error_capacity);

// Returns the authoritative domain identity. Only FINALIZED state succeeds.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_domain_info(
    const tqex_string_dictionary_state *state,
    tqex_dictionary_domain *domain, char *error, size_t error_capacity);

// Exports category codes in caller order. validity may be NULL, meaning every
// code is valid. Invalid outputs have a canonical empty span and remain
// distinct from valid empty VARCHAR through validity_out. Duplicate codes are
// allowed. The opaque result owns host buffers until destroy.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_export_selected(
    const tqex_string_dictionary_state *state,
    const int32_t *category_codes, const uint8_t *validity,
    int64_t code_count, int64_t max_selected_string_bytes,
    tqex_string_dictionary_selected_export **result, char *error,
    size_t error_capacity);

TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_selected_export_view(
    const tqex_string_dictionary_selected_export *result,
    tqex_string_dictionary_selected_view *view, char *error,
    size_t error_capacity);

TQEX_STRING_DICTIONARY_C_API void
tqex_string_dictionary_selected_export_destroy(
    tqex_string_dictionary_selected_export *result);

// Metric getters return -1 for a null/poisoned state. category metrics are zero
// while BUILDING. device_index and phase are valid for every non-null state.
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_phase(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int32_t
tqex_string_dictionary_state_device_index(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_row_count(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_category_count(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_current_string_bytes(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_current_live_payload_bytes(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_peak_live_payload_bytes(
    const tqex_string_dictionary_state *state);

// Dictionary-owned predicate LUT metrics. Payload includes the bounded binary
// predicate keys and resident BOOL category tensors. Counts return -1 for a
// null/poisoned state and remain zero before FINALIZED predicate evaluation.
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_predicate_lut_entry_count(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_predicate_lut_payload_bytes(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_predicate_lut_build_count(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_predicate_lut_hit_count(
    const tqex_string_dictionary_state *state);
TQEX_STRING_DICTIONARY_C_API int64_t
tqex_string_dictionary_state_predicate_lut_rejection_count(
    const tqex_string_dictionary_state *state);

TQEX_STRING_DICTIONARY_C_API void
tqex_string_dictionary_state_destroy(
    tqex_string_dictionary_state *state);

#ifdef __cplusplus
}
#endif
