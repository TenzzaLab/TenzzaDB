// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_multi_key_count_once_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_GROUPED_WINDOW_C_API_VERSION 1u
#define TQEX_GROUPED_WINDOW_MAX_AGGREGATES 8u

typedef enum tqex_grouped_window_kind {
    TQEX_GROUPED_WINDOW_COUNT_STAR = 1,
    TQEX_GROUPED_WINDOW_COUNT_DISTINCT = 2,
    TQEX_GROUPED_WINDOW_MIN = 3,
    TQEX_GROUPED_WINDOW_MAX = 4
} tqex_grouped_window_kind;

typedef struct tqex_grouped_window_aggregate {
    int32_t kind;
    // Ignored for COUNT_STAR; otherwise nulls_first must be zero or one.
    tqex_multi_key_count_once_key value;
} tqex_grouped_window_aggregate;

typedef struct tqex_grouped_window_row {
    int64_t key_values[TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS];
    int64_t key_validity[TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS];
    int64_t aggregate_values[TQEX_GROUPED_WINDOW_MAX_AGGREGATES];
    int64_t aggregate_validity[TQEX_GROUPED_WINDOW_MAX_AGGREGATES];
} tqex_grouped_window_row;

TQEX_MULTI_KEY_COUNT_ONCE_C_API uint32_t tqex_grouped_window_c_api_version(void);

// Stateless, exact grouped window over 1..8 typed keys and up to 8 aggregates.
// Supports at most one DISTINCT value, integer or authoritative string codes.
// COUNT is non-NULL; MIN/MAX ignore NULL values and return NULL for null-only
// groups. Ordering is by a COUNT aggregate with key-lexicographic ties. String
// MIN/MAX return dictionary codes and domains for bounded selected decoding.
// Limits and row caps are inherited from the multi-key COUNT contract.
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t tqex_grouped_window_export(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *grouping,
    const tqex_grouped_window_aggregate *aggregates, int32_t aggregate_count,
    int32_t order_aggregate, tqex_grouped_window_row *rows, int64_t row_capacity,
    tqex_multi_key_count_once_domain *key_domains, int64_t key_domain_capacity,
    tqex_multi_key_count_once_domain *aggregate_domains, int64_t aggregate_domain_capacity,
    int64_t *written, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
