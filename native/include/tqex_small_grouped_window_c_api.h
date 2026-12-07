// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_grouped_window_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Version 2 guarantees post-capture retained allocator accounting.
#define TQEX_SMALL_GROUPED_WINDOW_C_API_VERSION 2u
#define TQEX_SMALL_GROUPED_WINDOW_MAX_ROWS 512
typedef struct tqex_small_grouped_window_state tqex_small_grouped_window_state;
TQEX_MULTI_KEY_COUNT_ONCE_C_API uint32_t tqex_small_grouped_window_c_api_version(void);
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t
tqex_small_grouped_window_graph_enabled(const tqex_small_grouped_window_state *state);

// Fixed-capacity tensor program; input slots refer to each execution's batch.
// An estimated workspace reservation is checked before allocating tensors.
// Graph creation additionally checks measured private-pool segments and rounded
// persistent-input allocations after capture. This is a retained-tensor admission
// budget, not a hard peak-process limit (driver allocations and execution scratch
// are outside it). Unsupported allocator accounting rejects graph creation.
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t tqex_small_grouped_window_create(
    const tqex_multi_key_count_once_spec *grouping, const tqex_grouped_window_aggregate *aggregates,
    int32_t aggregate_count, int32_t order_aggregate, int32_t capacity, int32_t device_index,
    int32_t use_graph, int64_t max_workspace_bytes, tqex_small_grouped_window_state **state,
    char *error, size_t error_capacity);
TQEX_MULTI_KEY_COUNT_ONCE_C_API int64_t
tqex_small_grouped_window_reserved_bytes(const tqex_small_grouped_window_state *state);
// Return 2 when selected rows exceed capacity, before changing program inputs.
// Return 1 on invalid input/error. Success recomputes outputs from this batch.
TQEX_MULTI_KEY_COUNT_ONCE_C_API int32_t tqex_small_grouped_window_execute(
    tqex_small_grouped_window_state *state, const tqex_batch_state *batch,
    tqex_grouped_window_row *rows, int64_t row_capacity,
    tqex_multi_key_count_once_domain *key_domains, int64_t key_domain_capacity,
    tqex_multi_key_count_once_domain *aggregate_domains, int64_t aggregate_domain_capacity,
    int64_t *written, char *error, size_t error_capacity);
TQEX_MULTI_KEY_COUNT_ONCE_C_API void
tqex_small_grouped_window_destroy(tqex_small_grouped_window_state *state);

#ifdef __cplusplus
}
#endif
