#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_DICTIONARY_COUNT_ONCE_C_API __declspec(dllexport)
#else
#define TQEX_DICTIONARY_COUNT_ONCE_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_DICTIONARY_COUNT_ONCE_C_API_VERSION 1u
#define TQEX_DICTIONARY_COUNT_ONCE_C_API_ERROR_CAPACITY 256u
#define TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS 2097152u
#define TQEX_DICTIONARY_COUNT_ONCE_MAX_CARDINALITY 16777216u
#define TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT 10000u
#define TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET 10000u

typedef struct tqex_batch_state tqex_batch_state;

typedef struct tqex_dictionary_count_once_order_spec {
    int32_t descending;
    // COUNT is the primary order key. Equal-count valid groups use ascending
    // authoritative dictionary code. This flag places the optional NULL group
    // before or after valid groups within an equal-count tie.
    int32_t nulls_first;
} tqex_dictionary_count_once_order_spec;

TQEX_DICTIONARY_COUNT_ONCE_C_API uint32_t
tqex_dictionary_count_once_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_DICTIONARY_COUNT_ONCE_C_API int32_t
tqex_dictionary_count_once_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Executes GROUP BY one authoritative exact-binary-lex VARCHAR dictionary key
// with COUNT(*) over the current resident selection. No persistent key or
// aggregate state is constructed. Device-side bincount, active-code
// compaction, stable ordering, and LIMIT/OFFSET narrowing complete before the
// selected dictionary codes, counts, and validity cross the host boundary.
//
// Domain gaps are omitted. SQL NULL is a separate group with validity 0 and a
// canonical output code payload of zero. Empty selections write zero rows.
// limit and offset are independently capped at 10000. output_capacity must
// accommodate the selected window; zero-row calls may use null output buffers.
TQEX_DICTIONARY_COUNT_ONCE_C_API int32_t
tqex_dictionary_count_once_export_ordered_window(
    const tqex_batch_state *batch, int32_t string_slot,
    const tqex_dictionary_count_once_order_spec *spec, int64_t limit,
    int64_t offset, int32_t *dictionary_codes_out,
    uint8_t *key_validity_out, int64_t *counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
