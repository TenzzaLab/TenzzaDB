#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_STRING_C_API __declspec(dllexport)
#else
#define TQEX_STRING_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_STRING_C_API_VERSION 5u
#define TQEX_STRING_C_API_ERROR_CAPACITY 256u

typedef enum tqex_string_predicate_kind {
    TQEX_STRING_PREDICATE_EQ = 1,
    TQEX_STRING_PREDICATE_NE = 2,
    TQEX_STRING_PREDICATE_LIKE = 3,
} tqex_string_predicate_kind;

typedef enum tqex_string_like_kind {
    TQEX_STRING_LIKE_EXACT = 1,
    TQEX_STRING_LIKE_PREFIX = 2,
    TQEX_STRING_LIKE_SUFFIX = 3,
    TQEX_STRING_LIKE_CONTAINS = 4,
    // The literal stores the complete constant LIKE pattern. Every '%' byte is
    // a wildcard; '_' and higher-level ESCAPE/ILIKE/collation semantics are not
    // supported by this ABI kind and must remain fail-closed in the caller.
    TQEX_STRING_LIKE_ORDERED_SEGMENTS = 5,
} tqex_string_like_kind;

typedef struct tqex_string_literal {
    const uint8_t *bytes;
    int64_t byte_length;
} tqex_string_literal;

typedef struct tqex_string_predicate {
    int32_t kind;
    int32_t like_kind;
    int32_t dictionary_code_valid;
    // Applies SQL NOT to the predicate value before validity is considered.
    // NULL rows therefore remain NULL/filtered rather than becoming TRUE.
    int32_t negate;
    int32_t dictionary_code;
    int32_t reserved2;
    tqex_string_literal literal;
} tqex_string_predicate;

typedef struct tqex_string_column {
    const int64_t *offsets;
    const uint8_t *bytes;
    int64_t byte_length;
    const uint8_t *validity;
    const int32_t *dictionary_codes;
} tqex_string_column;

typedef struct tqex_string_state tqex_string_state;
typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_string_dictionary_state tqex_string_dictionary_state;

TQEX_STRING_C_API uint32_t tqex_string_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select a CUDA device.
TQEX_STRING_C_API int32_t tqex_string_backend_available(int32_t device_index, char *error,
                                                        size_t error_capacity);

// Compiles a single string predicate against a literal byte pattern. LIKE
// supports exact/prefix/suffix/contains plus ordered constant '%' segments.
// dictionary_code_valid enables an optional code fast path for exact EQ/NE.
TQEX_STRING_C_API int32_t tqex_string_state_create(const tqex_string_predicate *predicate,
                                                   int32_t device_index,
                                                   tqex_string_state **state, char *error,
                                                   size_t error_capacity);

// Evaluates the compiled predicate over row_count rows and writes a byte mask
// where 1 means keep the row and 0 means drop it.
TQEX_STRING_C_API int32_t tqex_string_state_evaluate(const tqex_string_state *state,
                                                     const tqex_string_column *column,
                                                     int64_t row_count, uint8_t *output_mask,
                                                     char *error, size_t error_capacity);

TQEX_STRING_C_API int32_t tqex_string_state_evaluate_batch(
    const tqex_string_state *state, tqex_batch_state *batch, int32_t column_slot,
    char *error, size_t error_capacity);

// Evaluates each category of a matching finalized exact-lex dictionary once,
// atomically caches a bounded BOOL LUT on that dictionary, and applies it to
// rows with index_select(dictionary_codes) plus SQL validity/selection. The
// total cache payload may not exceed max_predicate_lut_cache_bytes or the
// dictionary's state budget. Rejected/inapplicable LUTs use the exact raw path
// when the batch owns a complete raw VARCHAR TCR; code-only columns fail
// closed. used_predicate_lut is reset to zero and becomes one on a LUT path.
TQEX_STRING_C_API int32_t tqex_string_state_evaluate_dictionary_batch(
    const tqex_string_state *state,
    tqex_string_dictionary_state *dictionary,
    tqex_batch_state *batch, int32_t column_slot,
    int64_t max_predicate_lut_cache_bytes,
    int32_t *used_predicate_lut, char *error, size_t error_capacity);

// Evaluates the predicate over a resident string column and appends a BOOL
// column. The appended column preserves SQL validity and batch selection is
// left unchanged. output_slot receives the appended slot.
TQEX_STRING_C_API int32_t tqex_string_state_evaluate_batch_append_bool_column(
    const tqex_string_state *state, tqex_batch_state *batch, int32_t column_slot,
    int32_t *output_slot, char *error, size_t error_capacity);

TQEX_STRING_C_API void tqex_string_state_destroy(tqex_string_state *state);

#ifdef __cplusplus
}
#endif
