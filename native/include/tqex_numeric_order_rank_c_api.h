// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_NUMERIC_ORDER_RANK_C_API __declspec(dllexport)
#else
#define TQEX_NUMERIC_ORDER_RANK_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_NUMERIC_ORDER_RANK_C_API_VERSION 1u
#define TQEX_NUMERIC_ORDER_RANK_SEMANTICS_SIGNED_EXACT_ASC_V1 1u
#define TQEX_NUMERIC_ORDER_RANK_MAX_ROWS 2097152LL

typedef struct tqex_batch_state tqex_batch_state;
typedef struct tqex_numeric_order_rank tqex_numeric_order_rank;

typedef struct tqex_numeric_order_rank_metadata {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t semantics;
    uint32_t reserved;
    int32_t source_scalar_type;
    int32_t device_index;
    int64_t row_count;
    int64_t cardinality;
    int64_t owned_tensor_bytes;
    int64_t source_logical_bytes;
    // Logical tensor admission estimate, not a measured allocator peak or a
    // hard upper bound on opaque ATen/CUB workspace or reserved memory.
    int64_t build_estimated_tensor_bytes;
} tqex_numeric_order_rank_metadata;

TQEX_NUMERIC_ORDER_RANK_C_API uint32_t
tqex_numeric_order_rank_c_api_version(void);

// Persistent tensor bytes are 4 * rows; the build estimate includes them.
TQEX_NUMERIC_ORDER_RANK_C_API int32_t tqex_numeric_order_rank_estimate(
    int64_t row_count, int32_t source_scalar_type,
    int64_t *owned_tensor_bytes, int64_t *build_estimated_tensor_bytes,
    char *error, size_t error_capacity);

// Codes cover the complete immutable input, independently of batch selection.
// Valid codes preserve signed integer order; NULL codes are canonical zero.
// The handle pins source values/validity and owns a separate INT32 rank tensor.
TQEX_NUMERIC_ORDER_RANK_C_API int32_t tqex_numeric_order_rank_create(
    const tqex_batch_state *batch, int32_t source_slot,
    int64_t max_owned_tensor_bytes, int64_t max_build_estimated_tensor_bytes,
    tqex_numeric_order_rank **result, char *error, size_t error_capacity);

TQEX_NUMERIC_ORDER_RANK_C_API int32_t tqex_numeric_order_rank_get_metadata(
    const tqex_numeric_order_rank *rank,
    tqex_numeric_order_rank_metadata *metadata, size_t metadata_capacity,
    char *error, size_t error_capacity);

// Well-formed different sources return success with matches=0. Invalid
// arguments/layout fail. Matching checks immutable tensor identity/layout,
// never contents or selection, and does not synchronize the device.
TQEX_NUMERIC_ORDER_RANK_C_API int32_t tqex_numeric_order_rank_matches_batch(
    const tqex_numeric_order_rank *rank, const tqex_batch_state *batch,
    int32_t source_slot, int32_t *matches, char *error, size_t error_capacity);

TQEX_NUMERIC_ORDER_RANK_C_API void
tqex_numeric_order_rank_destroy(tqex_numeric_order_rank *rank);

#ifdef __cplusplus
}
#endif
