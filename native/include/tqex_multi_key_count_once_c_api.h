// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_MULTI_KEY_COUNT_ONCE_C_API __declspec(dllexport)
#else
#define TQEX_MULTI_KEY_COUNT_ONCE_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_MULTI_KEY_COUNT_ONCE_C_API_VERSION 1u
#define TQEX_MULTI_KEY_COUNT_ONCE_C_API_ERROR_CAPACITY 256u
#define TQEX_MULTI_KEY_COUNT_ONCE_MIN_KEYS 2u
#define TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS 8u
#define TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS 2097152LL
#define TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT 10000LL
#define TQEX_MULTI_KEY_COUNT_ONCE_MAX_OFFSET 10000LL

typedef enum tqex_multi_key_count_once_scalar_type {
    TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 = 1,
    TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 = 2,
    TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING = 6,
} tqex_multi_key_count_once_scalar_type;

typedef struct tqex_multi_key_count_once_key {
    int32_t slot;
    int32_t scalar_type;
    int32_t nulls_first;
} tqex_multi_key_count_once_key;

typedef struct tqex_multi_key_count_once_spec {
    int32_t key_count;
    tqex_multi_key_count_once_key keys[TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS];
    int32_t descending;
    int64_t limit;
    int64_t offset;
} tqex_multi_key_count_once_spec;

typedef struct tqex_multi_key_count_once_domain {
    uint64_t id;
    int64_t cardinality;
    int32_t semantics;
} tqex_multi_key_count_once_domain;

// Fixed 17-INT64 layout: eight values, eight validity tags, and COUNT.
// Unused key positions are canonical zero. The complete selected window is
// copied from one contiguous device tensor in one D2H transfer.
typedef struct tqex_multi_key_count_once_row {
    int64_t key_values[TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS];
    int64_t key_validity[TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS];
    int64_t count;
} tqex_multi_key_count_once_row;

typedef struct tqex_batch_state tqex_batch_state;

TQEX_MULTI_KEY_COUNT_ONCE_C_API uint32_t
tqex_multi_key_count_once_c_api_version(void);
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t
tqex_multi_key_count_once_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Exact N-key GROUP BY COUNT(*) over the current selection. String keys consume
// only authoritative GLOBAL_EXACT_BINARY_LEX_V1 codes; row bytes are never
// inspected. Equal COUNT ties use ascending key lexicographic order with the
// descriptor's explicit NULL rank. domains receives key_count entries.
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t
tqex_multi_key_count_once_export_ordered(
    const tqex_batch_state *batch,
    const tqex_multi_key_count_once_spec *spec,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
