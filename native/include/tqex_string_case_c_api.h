// SPDX-License-Identifier: Apache-2.0
#pragma once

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

#define TQEX_STRING_CASE_C_API_VERSION 1u
#define TQEX_STRING_CASE_C_API_ERROR_CAPACITY 256u

typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_string_case_state tqex_string_case_state;

TQEX_STRING_CASE_C_API uint32_t tqex_string_case_c_api_version(void);

// Returns 1 when the requested LibTorch backend can allocate and execute.
// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_backend_available(int32_t device_index, char *error,
                                   size_t error_capacity);

// Creates the exact ClickBench Q40 specialization:
//
//   CASE WHEN SearchEngineID = 0 AND AdvEngineID = 0
//        THEN Referer ELSE '' END
//
// The state is reusable across morsels on one device.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_state_create(int32_t device_index,
                              tqex_string_case_state **state, char *error,
                              size_t error_capacity);

// Evaluates three resident input slots and appends one resident VARCHAR slot.
// Both numeric inputs must be INT32 and referer_slot must be VARCHAR. SQL NULL
// in either condition operand makes the condition false, producing a valid
// empty string for selected rows. A true condition with NULL Referer produces
// NULL. Unselected rows remain zero-length and invalid; the current selection
// tensor itself is never changed, and resetting it does not expose values that
// were intentionally skipped by this transform.
TQEX_STRING_CASE_C_API int32_t
tqex_string_case_state_evaluate_batch(
    const tqex_string_case_state *state, tqex_batch_state *batch,
    int32_t search_engine_slot, int32_t adv_engine_slot,
    int32_t referer_slot, int32_t *output_slot, char *error,
    size_t error_capacity);

TQEX_STRING_CASE_C_API void
tqex_string_case_state_destroy(tqex_string_case_state *state);

#ifdef __cplusplus
}
#endif
