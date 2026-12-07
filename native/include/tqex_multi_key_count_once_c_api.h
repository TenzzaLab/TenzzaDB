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
typedef struct tqex_numeric_order_rank tqex_numeric_order_rank;
typedef struct tqex_exact_code_domain tqex_exact_code_domain;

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

// Optional immutable numeric order sidecars, aligned exactly with spec keys.
// NULL entries retain ordinary handling. Non-NULL entries must match the
// corresponding INT32/INT64 source column, otherwise the call fails. Ranks
// affect only grouping/order: original integers and numeric domains are output.
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t
tqex_multi_key_count_once_export_ordered_with_numeric_ranks(
    const tqex_batch_state *batch,
    const tqex_multi_key_count_once_spec *spec,
    const tqex_numeric_order_rank *const *numeric_ranks,
    int64_t numeric_rank_count,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity);

// Producer-authorized exact code domains can accompany numeric ranks. At
// least one array is non-NULL, each present array has order_domain_count entries
// (exactly key_count), and a key may have at most one non-NULL authority.
// Output values/domains retain the ordinary descriptor contract.
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t
tqex_multi_key_count_once_export_ordered_with_order_domains(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    const tqex_numeric_order_rank *const *numeric_ranks,
    const tqex_exact_code_domain *const *code_domains, int64_t order_domain_count,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity);

// Unordered bounded COUNT window. Each returned count covers the full input;
// keys may be any distinct complete groups. descending has no ordering effect.
// Admission requires pristine selection, limit+offset<=64, one exact packed key,
// and sufficient distinct prefix candidates (or a prefix covering all rows).
// Return 2 is an admission miss: written=0, no rows published; the caller may
// run ordinary native grouping. Return 1 is an error. Optional numeric_ranks
// is NULL/count=0 or an array of exactly key_count entries as above.
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t
tqex_multi_key_count_once_export_unordered_bounded(
    const tqex_batch_state *batch,
    const tqex_multi_key_count_once_spec *spec,
    const tqex_numeric_order_rank *const *numeric_ranks,
    int64_t numeric_rank_count,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity);

// Additive capability: exact grouped COUNT(DISTINCT value), with the same
// window/key/domain contract. NULL values do not count; groups containing only
// NULL values remain present with count zero. Value uses an integer or an
// authoritative string-code descriptor. Its nulls_first field is validated but
// has no effect on the count or output group ordering.
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t
tqex_multi_key_count_distinct_once_export_ordered(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    const tqex_multi_key_count_once_key *value,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
