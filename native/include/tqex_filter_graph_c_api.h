// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "tqex_filter_c_api.h"
#ifdef _WIN32
#define TQEX_FILTER_GRAPH_API __declspec(dllexport)
#else
#define TQEX_FILTER_GRAPH_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define TQEX_FILTER_GRAPH_C_API_VERSION 1u
#define TQEX_FILTER_GRAPH_MAX_ROWS 2097152LL
#define TQEX_FILTER_GRAPH_MAX_CLAUSES 64LL
#define TQEX_FILTER_GRAPH_MAX_IN_VALUES 16LL
typedef struct tqex_filter_graph_state tqex_filter_graph_state;
typedef struct tqex_filter_graph_metrics {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t captured;
    int32_t last_replay_used_graph;
    int64_t row_count;
    int64_t clause_count;
    int64_t replay_count;
    int64_t fixed_mask_bytes;
    // Conservative retained raw-source and literal storage charge; aliases
    // may be counted repeatedly, independently of the caller's input lease.
    int64_t retained_source_bytes;
    int64_t private_pool_bytes;
    int64_t reserved_bytes;
    // Logical tensor admission estimate, not a hard allocator/process peak.
    int64_t build_estimated_tensor_bytes;
} tqex_filter_graph_metrics;
TQEX_FILTER_GRAPH_API uint32_t tqex_filter_graph_c_api_version(void);
// Return 0 success, 2 admission/identity miss, 1 error. Output pointers are
// initialized before validation. No handle is published on creation failure.
TQEX_FILTER_GRAPH_API int32_t tqex_filter_graph_estimate(
    const tqex_filter_state *, int64_t row_count, int64_t *fixed_mask_bytes,
    int64_t *build_estimated_tensor_bytes, char *error, size_t error_capacity);
TQEX_FILTER_GRAPH_API int32_t tqex_filter_graph_create(
    const tqex_filter_state *, const tqex_batch_state *, const int32_t *slots,
    int64_t slot_count, uint64_t snapshot_id, int64_t max_workspace_bytes,
    tqex_filter_graph_state **result, char *error, size_t error_capacity);
// Caller serializes operations on each handle. Sources must remain immutable.
// Each replay consumes the current selection and copies a newly computed mask
// back into it. Identity misses occur before any caller selection mutation.
TQEX_FILTER_GRAPH_API int32_t tqex_filter_graph_replay(
    tqex_filter_graph_state *, const tqex_filter_state *, tqex_batch_state *,
    const int32_t *slots, int64_t slot_count, uint64_t snapshot_id,
    char *error, size_t error_capacity);
TQEX_FILTER_GRAPH_API int32_t tqex_filter_graph_get_metrics(
    const tqex_filter_graph_state *, tqex_filter_graph_metrics *, size_t metadata_capacity,
    char *error, size_t error_capacity);
TQEX_FILTER_GRAPH_API void tqex_filter_graph_destroy(tqex_filter_graph_state *);
#ifdef __cplusplus
}
#endif
