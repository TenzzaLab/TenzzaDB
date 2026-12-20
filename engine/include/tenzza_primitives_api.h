/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for Zero-Copy GPU Tensor Primitives (CUB on CUDA / rocPRIM on ROCm HIP),
 * Device Memory Pool Helpers, Batched Readback, and Base-128 Physical Column Leases.
 * Host-safe header: zero vendor GPU runtime, CUB, rocPRIM, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_PRIMITIVES_API_H
#define TENZZA_PRIMITIVES_API_H

#include "tenzza_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_PRIMITIVES_ABI_VERSION 1u

typedef enum TenzzaPrimStatus {
    TENZZA_PRIM_OK = 0,
    TENZZA_PRIM_ERR_INVALID_ARG = -1,
    TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE = -2,
    TENZZA_PRIM_ERR_DEVICE_ALLOC = -3,
    TENZZA_PRIM_ERR_KERNEL_LAUNCH = -4,
    TENZZA_PRIM_ERR_OVERFLOW = -5,
    TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS = -6
} TenzzaPrimStatus;

typedef enum TenzzaPrimAggKind {
    TENZZA_PRIM_AGG_COUNT = 0,
    TENZZA_PRIM_AGG_SUM = 1,
    TENZZA_PRIM_AGG_MIN = 2,
    TENZZA_PRIM_AGG_MAX = 3,
    TENZZA_PRIM_AGG_SUM_I128 = 4
} TenzzaPrimAggKind;

typedef enum TenzzaBinarySearchMode {
    TENZZA_BSEARCH_LOWER_BOUND = 0,
    TENZZA_BSEARCH_UPPER_BOUND = 1,
    TENZZA_BSEARCH_BUCKETIZE_RIGHT = 2
} TenzzaBinarySearchMode;

typedef enum TenzzaElementwiseOp {
    TENZZA_EW_WHERE = 0,
    TENZZA_EW_ARANGE = 1,
    TENZZA_EW_CAT = 2,
    TENZZA_EW_FILL = 3,
    TENZZA_EW_VALIDITY_AND = 4,
    TENZZA_EW_VALIDITY_OR = 5,
    TENZZA_EW_VALIDITY_NOT = 6
} TenzzaElementwiseOp;

/* Returns TENZZA_PRIMITIVES_ABI_VERSION (1). */
uint32_t tenzza_prim_abi_version(void);

/* --- Core Tensor Primitives (engine/runtime/primitives_*.hip) --- */

/* 1. Gather (supports fixed types, gather_or_null via negative index sentinel, and VARCHAR). */
int32_t tenzza_prim_gather(const TenzzaColumnView *src,
                           const int32_t *d_indices,
                           uint64_t out_count,
                           uint8_t allow_null_sentinel,
                           TenzzaColumnView *dst_out,
                           int32_t device_id);

/* 2. Select / Nonzero (compacts bool flags or LSB-first validity bitmask into uint32 row IDs). */
int32_t tenzza_prim_select_nonzero(const uint8_t *d_flags_or_null,
                                   const uint64_t *d_bitmask_or_null,
                                   uint64_t row_count,
                                   uint32_t *d_out_indices,
                                   uint64_t *h_out_count,
                                   int32_t device_id);

/* 3. Prefix Sum (inclusive or exclusive, optional segment-head flag array for segmented scan). */
int32_t tenzza_prim_prefix_sum(const TenzzaColumnView *src,
                               const uint8_t *d_segment_heads_or_null,
                               uint8_t exclusive,
                               TenzzaColumnView *dst_out,
                               int32_t device_id);

/* 4. Radix Sort (order-preserving signed/float bit transforms, optional uint32 payload indices). */
int32_t tenzza_prim_radix_sort(const TenzzaColumnView *keys_in,
                               const uint32_t *d_vals_in_or_null,
                               uint32_t order_flags,
                               TenzzaColumnView *keys_out,
                               uint32_t *d_vals_out_or_null,
                               int32_t device_id);

/* 5. Merge Sort (strict DuckDB total order: NaN > +Inf, -0.0 == +0.0, NULLS FIRST/LAST). */
int32_t tenzza_prim_merge_sort(const TenzzaColumnView *keys_in,
                               const uint32_t *d_vals_in_or_null,
                               uint32_t order_flags,
                               TenzzaColumnView *keys_out,
                               uint32_t *d_vals_out_or_null,
                               int32_t device_id);

/* --- Advanced Tensor Primitives (engine/runtime/primitives_adv.hip) --- */

/* 6. Run-Length Encode / Unique (outputs unique keys, run lengths, and group count). */
int32_t tenzza_prim_rle_unique(const TenzzaColumnView *keys_in,
                               TenzzaColumnView *unique_keys_out,
                               uint32_t *d_run_lengths_out,
                               uint64_t *h_num_runs_out,
                               int32_t device_id);

/* 7. Binary Search (lower_bound/upper_bound/bucketize) + Repeat-Interleave helper. */
int32_t tenzza_prim_binary_search(const TenzzaColumnView *sorted_haystack,
                                  const TenzzaColumnView *needles,
                                  int32_t search_mode,
                                  uint32_t *d_out_positions,
                                  int32_t device_id);

int32_t tenzza_prim_repeat_interleave(const TenzzaColumnView *src,
                                      const uint32_t *d_repeats,
                                      uint64_t total_out_rows,
                                      TenzzaColumnView *dst_out,
                                      int32_t device_id);

/* 8. Reduce-By-Key (carry-safe 128-bit SUM, NaN > +Inf MIN/MAX, validity-aware COUNT). */
int32_t tenzza_prim_reduce_by_key(const TenzzaColumnView *sorted_keys,
                                  const TenzzaColumnView *values,
                                  int32_t agg_kind,
                                  TenzzaColumnView *unique_keys_out,
                                  TenzzaColumnView *agg_values_out,
                                  uint64_t *h_num_groups_out,
                                  int32_t device_id);

/* 9. Histogram & Scatter-Add (bincount / radix histogram / atomic scatter_add). */
int32_t tenzza_prim_histogram_scatter(const uint32_t *d_bins,
                                      const TenzzaColumnView *weights_or_null,
                                      uint64_t row_count,
                                      uint32_t num_bins,
                                      TenzzaColumnView *bins_out,
                                      int32_t device_id);

/* 10. Elementwise / Where / Arange / Cat / Fill / Validity Bitmask ops. */
int32_t tenzza_prim_elementwise_where(int32_t op_kind,
                                      const uint8_t *d_cond_or_null,
                                      const TenzzaColumnView *lhs_or_null,
                                      const TenzzaColumnView *rhs_or_null,
                                      int64_t scalar_a,
                                      int64_t scalar_b,
                                      TenzzaColumnView *dst_out,
                                      int32_t device_id);

/* 11. Bit-exact compressed-materialization string packing (U8/U16/U32/U64) over FLAT,
 * VARCHAR_NATIVE_REF, or VARCHAR_DICT_REF inputs without unpacking compressed storage.
 * Returns TENZZA_PRIM_ERR_OVERFLOW if any non-null string exceeds target byte capacity. */
int32_t tenzza_prim_compress_string(const TenzzaColumnView *src,
                                    TenzzaColumnView *dst_out,
                                    int32_t device_id);

/* 12. Scatters valid-and-true BOOL values from src_bool (length src_count) into an
 * initially-zero all-valid BOOL column dst_out (length dst_rows) at d_row_ids. */
int32_t tenzza_prim_scatter_bool(const TenzzaColumnView *src_bool,
                                 const uint32_t *d_row_ids,
                                 uint64_t src_count,
                                 uint64_t dst_rows,
                                 TenzzaColumnView *dst_out,
                                 int32_t device_id);

/* Generates concatenated uint32 row-ID spans directly on GPU from host span arrays. */
int32_t tenzza_prim_fill_spans_u32(const uint32_t *h_starts,
                                   const uint32_t *h_out_offs,
                                   const uint32_t *h_lens,
                                   uint32_t num_spans,
                                   uint64_t total_rows,
                                   uint32_t *d_out,
                                   int32_t device_id);

/* Single-pass portable packing of a FLAT BOOL/U8 buffer (d_bool_data + optional
 * d_valid_bits_or_null) into an LSB-first uint64_t truth bitmask d_dst_bits
 * (bit r = 1 iff row r is valid and d_bool_data[r] != 0).
 * Trailing bits >= row_count are guaranteed zero. */
int32_t tenzza_prim_pack_bool_to_bitmask(const uint8_t *d_bool_data,
                                         const uint64_t *d_valid_bits_or_null,
                                         const uint64_t *d_in_mask_or_null,
                                         uint64_t row_count,
                                         uint64_t *d_dst_bits,
                                         uint8_t intersect_in_place,
                                         int32_t device_id);

/* Composes deferred row-ID maps on GPU:
 *   out_ids[i] = (allow_null_sentinel && gather_ids[i] < 0) ? -1
 *              : (base_ids ? base_ids[gather_ids[i]] : gather_ids[i]).
 * Returns TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS if any non-sentinel gather_ids[i] is out of [0, base_n). */
int32_t tenzza_prim_compose_row_ids(const int32_t *base_ids,
                                    uint64_t base_n,
                                    const int32_t *gather_ids,
                                    uint64_t out_n,
                                    uint8_t allow_null_sentinel,
                                    int32_t *out_ids,
                                    int32_t device_id);

/* --- Device Memory Pool & Transfer Helpers (engine/runtime/device_pool_alloc.hip) --- */

/* Allocates bytes of device memory on device_id (0 bytes yields NULL + OK). */
int32_t tenzza_device_alloc(uint64_t bytes, void **d_ptr_out, int32_t device_id);

/* Frees device memory previously allocated by tenzza_device_alloc (NULL is a no-op). */
int32_t tenzza_device_free(void *d_ptr, int32_t device_id);

/* Synchronous host-to-device copy (bytes == 0 is a no-op). */
int32_t tenzza_memcpy_h2d(void *d_dst, const void *h_src, uint64_t bytes, int32_t device_id);

/* Synchronous device-to-host copy (bytes == 0 is a no-op). */
int32_t tenzza_memcpy_d2h(void *h_dst, const void *d_src, uint64_t bytes, int32_t device_id);

/* Independent byte-span descriptor for batched synchronous device-to-host readback. */
typedef struct TenzzaD2HSpan {
    void *host_dst;
    const void *device_src;
    uint64_t bytes;
} TenzzaD2HSpan;

int32_t tenzza_memcpy_d2h_batch(const TenzzaD2HSpan *spans, uint32_t count, int32_t device_id);

/* Synchronous device byte memset (bytes == 0 is a no-op). */
int32_t tenzza_device_memset(void *d_dst, int32_t byte_value, uint64_t bytes, int32_t device_id);

/* Synchronizes the active GPU device. */
int32_t tenzza_device_sync(int32_t device_id);

/* Reports live and peak device bytes currently allocated via tenzza_device_alloc. */
int32_t tenzza_device_vram_stats(uint64_t *live_bytes_out, uint64_t *peak_bytes_out);

/* Releases cached idle pool slabs back to the driver until at most keep_bytes remain idle. */
void tenzza_pool_trim(size_t keep_bytes);

/* Returns cached idle pool bytes currently reusable on device_id without driver allocation. */
uint64_t tenzza_pool_idle_bytes(int32_t device_id);

/* --- Base-128 Physical Column Read Lease (engine/runtime/flat_base128.hpp) --- */

typedef int32_t (*TenzzaFillBase128Fn)(void *context,
                                       void *device_values,
                                       uint64_t *device_validity,
                                       uint8_t *has_nulls);

typedef struct TenzzaBase128Lease {
    const void *values;
    const uint64_t *valid_bits; /* NULL for all valid */
    void *owner;
    void (*release)(void *);
} TenzzaBase128Lease;

int32_t tenzza_base128_acquire(uint64_t table_hash,
                               uint64_t row_count,
                               uint32_t col_idx,
                               uint64_t open_id,
                               int32_t device_id,
                               TenzzaFillBase128Fn fill,
                               void *context,
                               TenzzaBase128Lease *out);

/* Ends an open catalog's residency. Outstanding read leases remain usable. */
void tenzza_base128_retire(uint64_t open_id);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_PRIMITIVES_API_H */
