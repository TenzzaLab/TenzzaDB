/* SPDX-License-Identifier: Apache-2.0
 * Pure-C ABI for Native Zero-Copy TCR Primitives (CUB on CUDA / rocPRIM on ROCm HIP).
 * Host-safe header: contains zero CUDA, HIP, CUB, rocPRIM, LibTorch, or DuckDB C++ types.
 */
#ifndef TQEX_TCR_PRIMITIVES_C_API_H
#define TQEX_TCR_PRIMITIVES_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_TCR_PRIMITIVES_ABI_VERSION 1u

typedef enum TqexTcrStatus {
    TQEX_TCR_OK = 0,
    TQEX_TCR_ERR_INVALID_ARG = -1,
    TQEX_TCR_ERR_UNSUPPORTED_DTYPE = -2,
    TQEX_TCR_ERR_DEVICE_ALLOC = -3,
    TQEX_TCR_ERR_KERNEL_LAUNCH = -4,
    TQEX_TCR_ERR_OVERFLOW = -5,
    TQEX_TCR_ERR_EMPTY_OR_BOUNDS = -6,
} TqexTcrStatus;

typedef enum TqexTcrDType {
    TQEX_TCR_I8 = 0,
    TQEX_TCR_I16 = 1,
    TQEX_TCR_I32 = 2,
    TQEX_TCR_I64 = 3,
    TQEX_TCR_U8 = 4,
    TQEX_TCR_U16 = 5,
    TQEX_TCR_U32 = 6,
    TQEX_TCR_U64 = 7,
    TQEX_TCR_F32 = 8,
    TQEX_TCR_F64 = 9,
    TQEX_TCR_BOOL = 10,
    TQEX_TCR_VARCHAR = 11,
    TQEX_TCR_I128 = 12,
} TqexTcrDType;

typedef enum TqexTcrStorageKind {
    TQEX_TCR_STORAGE_FLAT = 0,
    TQEX_TCR_STORAGE_FIXED_COMP_REF = 1,
    TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF = 2,
    TQEX_TCR_STORAGE_VARCHAR_DICT_REF = 3,
} TqexTcrStorageKind;

typedef enum TqexTcrOrderFlags {
    TQEX_TCR_ORDER_ASC = 0u,
    TQEX_TCR_ORDER_DESC = 1u,
    TQEX_TCR_ORDER_NULLS_FIRST = 0u,
    TQEX_TCR_ORDER_NULLS_LAST = 2u,
} TqexTcrOrderFlags;

typedef enum TqexTcrAggKind {
    TQEX_TCR_AGG_COUNT = 0,
    TQEX_TCR_AGG_SUM = 1,
    TQEX_TCR_AGG_MIN = 2,
    TQEX_TCR_AGG_MAX = 3,
    TQEX_TCR_AGG_SUM_I128 = 4,
} TqexTcrAggKind;

typedef enum TqexTcrBinarySearchMode {
    TQEX_TCR_BSEARCH_LOWER_BOUND = 0,
    TQEX_TCR_BSEARCH_UPPER_BOUND = 1,
    TQEX_TCR_BSEARCH_BUCKETIZE_RIGHT = 2,
} TqexTcrBinarySearchMode;

typedef enum TqexTcrElementwiseOp {
    TQEX_TCR_EW_WHERE = 0,
    TQEX_TCR_EW_ARANGE = 1,
    TQEX_TCR_EW_CAT = 2,
    TQEX_TCR_EW_FILL = 3,
    TQEX_TCR_EW_VALIDITY_AND = 4,
    TQEX_TCR_EW_VALIDITY_OR = 5,
    TQEX_TCR_EW_VALIDITY_NOT = 6,
} TqexTcrElementwiseOp;

/* Zero-copy device column descriptor (flat materialized or resident compressed ref). */
typedef struct TqexTcrColumnView {
    void *data;                 /* flat values buffer or VARCHAR char_arr device ptr */
    uint32_t *offsets;          /* VARCHAR offsets[row_count + 1] device ptr (optional) */
    uint32_t *lengths;          /* VARCHAR lengths[row_count] device ptr (optional) */
    uint64_t *valid_bits;       /* LSB-first validity bitmask (1 = valid, NULL = all valid) */
    uint64_t row_count;
    uint64_t byte_count;        /* total char_arr bytes for VARCHAR */
    int32_t dtype;              /* TqexTcrDType */
    int32_t storage_kind;       /* TqexTcrStorageKind */
    uint8_t has_nulls;          /* 0 if provably no NULLs */
    uint8_t _pad[7];
    /* Resident compressed reference key (when storage_kind != TQEX_TCR_STORAGE_FLAT). */
    uint64_t ref_table_hash;
    uint64_t ref_table_rows;
    uint32_t ref_col_idx;
    uint32_t _pad2;
    /* Optional deferred-gather row-ID indirection for IndexedStoreRef columns. */
    const int32_t *indexed_row_ids;
    uint8_t indexed_allow_null_sentinel;
    uint8_t _pad3[7];
} TqexTcrColumnView;

typedef struct TqexTcrTableDesc {
    uint32_t num_cols;
    uint32_t _pad;
    uint64_t row_count;
    const TqexTcrColumnView *cols;
} TqexTcrTableDesc;

typedef struct TqexTcrI128 {
    uint64_t lo;
    int64_t hi;
} TqexTcrI128;

/* Returns TQEX_TCR_PRIMITIVES_ABI_VERSION (1). */
uint32_t tqex_tcr_primitives_abi_version_v1(void);

/* --- Core Primitives 1-5 (native/tcr/tcr_primitives_core.hip) --- */

/* 1. Gather (supports fixed types, gather_or_null via negative index sentinel, and VARCHAR). */
int32_t tqex_tcr_gather_v1(const TqexTcrColumnView *src,
                           const int32_t *d_indices,
                           uint64_t out_count,
                           uint8_t allow_null_sentinel,
                           TqexTcrColumnView *dst_out,
                           int32_t device_id);

/* 2. Select / Nonzero (compacts bool flags or LSB-first validity bitmask into uint32 row IDs). */
int32_t tqex_tcr_select_nonzero_v1(const uint8_t *d_flags_or_null,
                                   const uint64_t *d_bitmask_or_null,
                                   uint64_t row_count,
                                   uint32_t *d_out_indices,
                                   uint64_t *h_out_count,
                                   int32_t device_id);

/* 3. Prefix Sum (inclusive or exclusive, optional segment-head flag array for segmented scan). */
int32_t tqex_tcr_prefix_sum_v1(const TqexTcrColumnView *src,
                               const uint8_t *d_segment_heads_or_null,
                               uint8_t exclusive,
                               TqexTcrColumnView *dst_out,
                               int32_t device_id);

/* 4. Radix Sort (order-preserving signed/float bit transforms, optional uint32 payload indices). */
int32_t tqex_tcr_radix_sort_v1(const TqexTcrColumnView *keys_in,
                               const uint32_t *d_vals_in_or_null,
                               uint32_t order_flags,
                               TqexTcrColumnView *keys_out,
                               uint32_t *d_vals_out_or_null,
                               int32_t device_id);

/* 5. Merge Sort (strict DuckDB total order: NaN > +Inf, -0.0 == +0.0, NULLS FIRST/LAST). */
int32_t tqex_tcr_merge_sort_v1(const TqexTcrColumnView *keys_in,
                               const uint32_t *d_vals_in_or_null,
                               uint32_t order_flags,
                               TqexTcrColumnView *keys_out,
                               uint32_t *d_vals_out_or_null,
                               int32_t device_id);

/* --- Advanced Primitives 6-10 (native/tcr/tcr_primitives_adv.hip) --- */

/* 6. Run-Length Encode / Unique (outputs unique keys, run lengths, and group count). */
int32_t tqex_tcr_rle_unique_v1(const TqexTcrColumnView *keys_in,
                               TqexTcrColumnView *unique_keys_out,
                               uint32_t *d_run_lengths_out,
                               uint64_t *h_num_runs_out,
                               int32_t device_id);

/* 7. Binary Search (lower_bound/upper_bound/bucketize) + Repeat-Interleave helper. */
int32_t tqex_tcr_binary_search_v1(const TqexTcrColumnView *sorted_haystack,
                                  const TqexTcrColumnView *needles,
                                  int32_t search_mode,
                                  uint32_t *d_out_positions,
                                  int32_t device_id);

int32_t tqex_tcr_repeat_interleave_v1(const TqexTcrColumnView *src,
                                      const uint32_t *d_repeats,
                                      uint64_t total_out_rows,
                                      TqexTcrColumnView *dst_out,
                                      int32_t device_id);

/* 8. Reduce-By-Key (carry-safe 128-bit SUM, NaN > +Inf MIN/MAX, validity-aware COUNT). */
int32_t tqex_tcr_reduce_by_key_v1(const TqexTcrColumnView *sorted_keys,
                                  const TqexTcrColumnView *values,
                                  int32_t agg_kind,
                                  TqexTcrColumnView *unique_keys_out,
                                  TqexTcrColumnView *agg_values_out,
                                  uint64_t *h_num_groups_out,
                                  int32_t device_id);

/* 9. Histogram & Scatter-Add (bincount / radix histogram / atomic scatter_add). */
int32_t tqex_tcr_histogram_scatter_v1(const uint32_t *d_bins,
                                      const TqexTcrColumnView *weights_or_null,
                                      uint64_t row_count,
                                      uint32_t num_bins,
                                      TqexTcrColumnView *bins_out,
                                      int32_t device_id);

/* 10. Elementwise / Where / Arange / Cat / Fill / Validity Bitmask ops. */
int32_t tqex_tcr_elementwise_where_v1(int32_t op_kind,
                                      const uint8_t *d_cond_or_null,
                                      const TqexTcrColumnView *lhs_or_null,
                                      const TqexTcrColumnView *rhs_or_null,
                                      int64_t scalar_a,
                                      int64_t scalar_b,
                                      TqexTcrColumnView *dst_out,
                                      int32_t device_id);

/* 11. Bit-exact compressed-materialization string packing (U8/U16/U32/U64) over FLAT,
 * VARCHAR_NATIVE_REF, or VARCHAR_DICT_REF inputs without unpacking compressed storage.
 * Returns TQEX_TCR_ERR_OVERFLOW if any non-null string exceeds target byte capacity. */
int32_t tqex_tcr_compress_string_v1(const TqexTcrColumnView *src,
                                    TqexTcrColumnView *dst_out,
                                    int32_t device_id);

/* 12. Scatters valid-and-true BOOL values from `src_bool` (length `src_count`) into an
 * initially-zero all-valid BOOL column `dst_out` (length `dst_rows`) at `d_row_ids`. */
int32_t tqex_tcr_scatter_bool_v1(const TqexTcrColumnView *src_bool,
                                 const uint32_t *d_row_ids,
                                 uint64_t src_count,
                                 uint64_t dst_rows,
                                 TqexTcrColumnView *dst_out,
                                 int32_t device_id);

/* --- Pure-C11 Zero-LibTorch Device Buffer Helpers (native/tcr/tcr_primitives_core.hip) --- */

/* Allocates `bytes` bytes of device memory on `device_id` (0 bytes yields NULL + OK). */
int32_t tqex_tcr_device_alloc_v1(uint64_t bytes, void **d_ptr_out, int32_t device_id);

/* Frees device memory previously allocated by `tqex_tcr_device_alloc_v1` (NULL is a no-op). */
int32_t tqex_tcr_device_free_v1(void *d_ptr, int32_t device_id);

/* Synchronous host-to-device copy (`bytes == 0` is a no-op). */
int32_t tqex_tcr_memcpy_h2d_v1(void *d_dst, const void *h_src, uint64_t bytes, int32_t device_id);

/* Synchronous device-to-host copy (`bytes == 0` is a no-op). */
int32_t tqex_tcr_memcpy_d2h_v1(void *h_dst, const void *d_src, uint64_t bytes, int32_t device_id);

/* Optional synchronous readback of independent byte spans. The host
 * destinations must not overlap. No span or pointer is retained on return.
 * Zero-byte spans require no storage. The original scalar API is unchanged. */
typedef struct TqexTcrD2HSpan {
    void *host_dst;
    const void *device_src;
    uint64_t bytes;
} TqexTcrD2HSpan;

int32_t tqex_tcr_memcpy_d2h_batch_v1(const TqexTcrD2HSpan *spans, uint32_t count, int32_t device_id);

/* Synchronous device byte memset (`bytes == 0` is a no-op). */
int32_t tqex_tcr_device_memset_v1(void *d_dst, int32_t byte_value, uint64_t bytes,
                                  int32_t device_id);

/* Synchronizes the active GPU device. */
int32_t tqex_tcr_device_sync_v1(int32_t device_id);

/* Reports live and peak device bytes currently allocated via tqex_tcr_device_alloc_v1. */
int32_t tqex_tcr_device_vram_stats_v1(uint64_t *live_bytes_out, uint64_t *peak_bytes_out);

/* Optional physical-column lease. The producer runs synchronously only on a
 * miss. It must fill all rows in physical order, with LSB-first validity
 * words, on the device's default stream. No callback is retained by the store.
 * A successful lease must be released exactly once after all readers finish.
 * A return value of 1 means no entry was admitted, e.g. insufficient budget.
 * An absent producer requests lookup only. Negative codes are TqexTcrStatus.
 */
typedef int32_t (*TqexTcrFillBase128Fn)(void *context, void *device_values,
                                       uint64_t *device_validity, uint8_t *has_nulls);
typedef struct TqexTcrBase128Lease {
    const void *values;
    const uint64_t *valid_bits; /* NULL for all valid */
    void *owner;
    void (*release)(void *);
} TqexTcrBase128Lease;

int32_t tqex_tcr_acquire_base128_v1(uint64_t table_hash, uint64_t row_count,
                                    uint32_t col_idx, uint64_t open_id, int32_t device_id,
                                    TqexTcrFillBase128Fn fill, void *context,
                                    TqexTcrBase128Lease *out);
/* End an open catalog's residency. Outstanding read leases remain usable. */
void tqex_tcr_retire_base128_v1(uint64_t open_id);

/* Generates concatenated uint32 row-ID spans directly on GPU from host span arrays. */
int32_t tqex_tcr_fill_spans_u32_v1(const uint32_t *h_starts, const uint32_t *h_out_offs,
                                   const uint32_t *h_lens, uint32_t num_spans, uint64_t total_rows,
                                   uint32_t *d_out, int32_t device_id);

/* Single-pass portable packing of a FLAT BOOL/U8 buffer (`d_bool_data` + optional
 * `d_valid_bits_or_null`) into an LSB-first uint64_t truth bitmask `d_dst_bits`
 * (bit r = 1 iff row r is valid and `d_bool_data[r] != 0`).
 * - If `d_in_mask_or_null` is non-NULL, writes `d_dst_bits[w] = d_in_mask_or_null[w] & packed_w`.
 * - Else if `intersect_in_place` is non-zero, updates `d_dst_bits[w] &= packed_w` in place.
 * - Else writes `d_dst_bits[w] = packed_w` directly (no prior memset required).
 * Trailing bits >= `row_count` are guaranteed zero. */
int32_t tqex_tcr_pack_bool_to_bitmask_v1(const uint8_t *d_bool_data,
                                         const uint64_t *d_valid_bits_or_null,
                                         const uint64_t *d_in_mask_or_null,
                                         uint64_t row_count,
                                         uint64_t *d_dst_bits,
                                         uint8_t intersect_in_place,
                                         int32_t device_id);

/* Composes deferred row-ID maps on GPU:
 *   out_ids[i] = (allow_null_sentinel && gather_ids[i] < 0) ? -1
 *              : (base_ids ? base_ids[gather_ids[i]] : gather_ids[i]).
 * Returns TQEX_TCR_ERR_EMPTY_OR_BOUNDS if any non-sentinel gather_ids[i] is out of [0, base_n). */
int32_t tqex_tcr_compose_row_ids_v1(const int32_t *base_ids, uint64_t base_n,
                                    const int32_t *gather_ids, uint64_t out_n,
                                    uint8_t allow_null_sentinel, int32_t *out_ids,
                                    int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_TCR_PRIMITIVES_C_API_H */
