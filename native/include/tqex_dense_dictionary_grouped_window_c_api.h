// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_batch_c_api.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_C_API __declspec(dllexport)
#else
#define TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_C_API \
    __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_C_API_VERSION 1u
#define TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_C_API_ERROR_CAPACITY 256u
#define TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_MAX_INPUT_ROWS 2097152LL
#define TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_MAX_CARDINALITY 16777216LL
#define TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_MAX_LIMIT 10000LL
#define TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_MAX_OFFSET 10000LL

// Query-agnostic one-morsel shape:
//
//   GROUP BY derived_dictionary_key
//   COUNT(*), SUM(source_length), AVG(source_length), MIN(source_string)
//   HAVING COUNT(*) > having_count_greater_than
//   ORDER BY AVG(source_length) [ASC|DESC] [NULLS FIRST|LAST]
//   LIMIT/OFFSET
//
// max_source_length is a trusted inclusive producer/planner proof for every
// selected valid length. It is not rescanned by this hot-path ABI.
// Creation rejects proofs for which
// max_source_length * max_input_rows * max_input_rows exceeds INT64_MAX. This
// keeps both SUM and exact rational AVG cross-products in signed INT64.
typedef struct tqex_dense_dictionary_grouped_window_spec {
    int64_t max_input_rows;
    int64_t max_source_length;
    int64_t having_count_greater_than;
    int64_t limit;
    int64_t offset;
    int32_t descending;
    int32_t nulls_first;
    // Trusted proof that every selected derived/source/length value is
    // non-NULL and shares one source lineage. The fast path computes selected
    // rows once and reuses COUNT(*) as AVG count. Unproven callers pass zero.
    int32_t selected_inputs_non_null;
} tqex_dense_dictionary_grouped_window_spec;

// Codes are authoritative unsigned-byte exact-lex ranks in their respective
// domains. Invalid strings use canonical code zero. The caller decodes the
// selected derived codes through the dictionary-result selected export and
// source MIN codes through the source-dictionary selected export. avg_value is
// derived on the host from the exact length_sum/length_count pair.
typedef struct tqex_dense_dictionary_grouped_window_row {
    int32_t derived_code;
    int32_t derived_valid;
    int32_t source_min_code;
    int32_t source_min_valid;
    int64_t count;
    int64_t length_sum;
    int64_t length_count;
    int32_t avg_valid;
    int32_t reserved;
    double avg_value;
} tqex_dense_dictionary_grouped_window_row;

typedef struct tqex_batch_state tqex_batch_state;

TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_C_API uint32_t
tqex_dense_dictionary_grouped_window_c_api_version(void);

// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_C_API int32_t
tqex_dense_dictionary_grouped_window_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// derived_code_slot must be the resident INT32 category-code column produced
// by the dictionary-result apply ABI for derived_domain. source_string_slot
// must carry codes installed by validated authoritative attachment, and
// source_length_slot must come from the same dictionary result's length LUT.
// Generic/unproven columns must not enter this ABI. These producer/planner
// proofs are trusted and deliberately avoid per-call full-column range scans.
// source_string_slot's attached lineage is still matched to source_domain.
// Both domains must use
// GLOBAL_EXACT_BINARY_LEX_V1, where ascending code is ascending unsigned-byte
// lexicographic rank; this is what makes scatter-reduced MIN(code) sound.
// The current batch selection is honored and never changed.
//
// Dense activity, aggregation, HAVING, ordering, and windowing remain on the
// batch device. Only the selected result window crosses to the host. A
// successful call is exactly rationally ordered: FLOAT64 is only a candidate
// ordering and every adjacent pair is verified by signed INT64 cross-products.
// A candidate misordering fails closed so a caller may use a generic path.
TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_C_API int32_t
tqex_dense_dictionary_grouped_window_export_batch(
    const tqex_batch_state *batch, int32_t derived_code_slot,
    const tqex_dictionary_domain *derived_domain,
    int32_t source_string_slot,
    const tqex_dictionary_domain *source_domain,
    int32_t source_length_slot,
    const tqex_dense_dictionary_grouped_window_spec *spec,
    tqex_dense_dictionary_grouped_window_row *rows,
    int64_t output_capacity, int64_t *rows_written,
    char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
