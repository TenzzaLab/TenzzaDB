/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for Zero-Copy GPU Tensor Primitives (CUB on CUDA / rocPRIM on ROCm HIP),
 * Device Memory Pool Helpers, Batched Readback, and Base-128 Physical Column Leases.
 * Host-safe header: zero vendor GPU runtime, CUB, rocPRIM, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_PRIMITIVES_API_H
#define TENZZA_PRIMITIVES_API_H

#include "tenzza_types.h"
#include "tenzza_tzdb_format.h"
#include "tenzza_expr_api.h"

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
    TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS = -6,
    TENZZA_PRIM_ERR_CANCELLED = -7,
    TENZZA_PRIM_ERR_IO = -8,
    TENZZA_PRIM_ERR_UNSUPPORTED = -9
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

/* --- M2 Unified MemoryArbitrator, DeviceContext & HostSpillManager --- */

typedef enum TenzzaMemoryPoolClass {
    TENZZA_MEM_POOL_STORE = 0,
    TENZZA_MEM_POOL_QUERY = 1,
    TENZZA_MEM_POOL_SCRATCH = 2,
    TENZZA_MEM_POOL_SPILL_HOST = 3
} TenzzaMemoryPoolClass;

typedef enum TenzzaSpillTier {
    TENZZA_SPILL_TIER_NONE = 0,
    TENZZA_SPILL_TIER_PINNED_HOST = 1,
    TENZZA_SPILL_TIER_NVME_TMP = 2
} TenzzaSpillTier;

typedef struct TenzzaMemoryArbitratorStats {
    uint64_t total_vram_bytes;
    uint64_t effective_budget_bytes;
    uint64_t store_live_bytes;
    uint64_t store_pinned_bytes;
    uint64_t query_live_bytes;
    uint64_t query_peak_bytes;
    uint64_t query_pool_cached_bytes;
    uint64_t scratch_live_bytes;
    uint64_t host_spill_live_bytes;
    uint64_t host_spill_peak_bytes;
    uint64_t spill_out_bytes_total;
    uint64_t spill_in_bytes_total;
    uint64_t driver_alloc_count;
    uint64_t slab_reuse_count;
    uint64_t reclaim_tier1_count;
    uint64_t reclaim_tier2_count;
    uint64_t reclaim_tier3_spill_count;
    uint8_t unified_memory;
    uint8_t _pad[7];
} TenzzaMemoryArbitratorStats;

typedef struct TenzzaSpillHandle {
    uint64_t id;
    uint64_t bytes;
    int32_t device_id;
    uint32_t tier; /* TenzzaSpillTier */
} TenzzaSpillHandle;

/* Opens a query-scoped memory lease inside the per-device MemoryArbitrator. */
int32_t tenzza_mem_begin_query(int32_t device_id,
                               uint64_t soft_quota_bytes,
                               uint64_t *query_id_out);

/* Closes a query-scoped memory lease and returns its idle slabs to the reusable pool. */
int32_t tenzza_mem_end_query(uint64_t query_id);

/* Allocates device memory attributed to query_id and pool_class (TenzzaMemoryPoolClass). */
int32_t tenzza_mem_alloc_for_query(uint64_t query_id,
                                   uint64_t bytes,
                                   int32_t pool_class,
                                   void **d_ptr_out,
                                   int32_t device_id);

/* Frees device memory allocated via tenzza_mem_alloc_for_query. */
int32_t tenzza_mem_free_for_query(uint64_t query_id, void *d_ptr, int32_t device_id);

/* Queries unified MemoryArbitrator counters & UMA status for device_id. */
int32_t tenzza_mem_arbitrator_stats(int32_t device_id, TenzzaMemoryArbitratorStats *out);

/* Sets or clears (0 = auto) an explicit runtime VRAM budget override for device_id. */
int32_t tenzza_mem_set_budget(int32_t device_id, uint64_t budget_bytes);

/* Runs 3-tier reclamation (Tier 1 idle slabs -> Tier 2 unpinned store -> Tier 3 spill ready). */
int32_t tenzza_mem_reclaim(int32_t device_id,
                           uint64_t target_free_bytes,
                           uint64_t *freed_bytes_out);

/* Spills a device buffer to pinned host memory (or NVMe temp file if host cap is reached). */
int32_t tenzza_host_spill_out(const void *d_src,
                              uint64_t bytes,
                              int32_t device_id,
                              TenzzaSpillHandle *handle_out);

/* Restores a previously spilled buffer back into caller-provided device memory d_dst. */
int32_t tenzza_host_spill_in(const TenzzaSpillHandle *handle,
                             void *d_dst,
                             int32_t device_id);

/* Releases pinned host memory / NVMe backing associated with handle. */
int32_t tenzza_host_spill_release(const TenzzaSpillHandle *handle);

/* --- M2 Zero-Overhead-When-Off GpuProfiler C ABI --- */

typedef enum TenzzaProfilerSpanKind {
    TENZZA_PROF_SPAN_KERNEL = 0,
    TENZZA_PROF_SPAN_H2D = 1,
    TENZZA_PROF_SPAN_D2H = 2,
    TENZZA_PROF_SPAN_ALLOC = 3,
    TENZZA_PROF_SPAN_SYNC = 4
} TenzzaProfilerSpanKind;

typedef struct TenzzaProfilerNodeRecord {
    uint32_t node_id;
    uint32_t parent_node_id;
    char op_name[48];
    char chosen_variant[64];
    char fallback_or_miss_reason[96];
    double gpu_kernel_ms;
    double h2d_ms;
    double d2h_ms;
    double alloc_ms;
    double sync_wait_ms;
    double host_ms;
    uint64_t rows_in;
    uint64_t rows_out;
    uint64_t est_ndv;
    uint64_t actual_ndv;
    uint64_t peak_scratch_bytes;
    uint64_t spill_bytes;
    uint32_t rg_pruned;
    uint32_t rg_total;
} TenzzaProfilerNodeRecord;

int32_t tenzza_profiler_set_enabled(int32_t enabled);
int32_t tenzza_profiler_is_enabled(void);
int32_t tenzza_profiler_begin_query(uint64_t *profile_handle_out);
int32_t tenzza_profiler_end_query(uint64_t profile_handle, int32_t device_id);
int32_t tenzza_profiler_record_node(uint64_t profile_handle,
                                    const TenzzaProfilerNodeRecord *record);
int32_t tenzza_profiler_begin_gpu_span(uint64_t profile_handle,
                                       uint32_t node_id,
                                       int32_t kind,
                                       TenzzaStream stream,
                                       uint32_t *span_id_out);
int32_t tenzza_profiler_end_gpu_span(uint64_t profile_handle,
                                     uint32_t span_id,
                                     TenzzaStream stream);
int32_t tenzza_profiler_get_nodes(uint64_t profile_handle,
                                  TenzzaProfilerNodeRecord *out_nodes,
                                  uint32_t max_nodes,
                                  uint32_t *out_count);
int32_t tenzza_profiler_destroy(uint64_t profile_handle);

/* --- M2 Native Arrow-Style Nested Column Primitives (LIST / STRUCT / MAP / FIXED_VECTOR) --- */

/* Recursively gathers a native Arrow-style nested or FIXED_VECTOR column on GPU without
 * lossy sort-key round-tripping (preserving exact IEEE-754 float/double bit patterns).
 * Caller destroys allocated child buffers in dst_out via tenzza_prim_free_nested_column. */
int32_t tenzza_prim_gather_nested_column(const TenzzaColumnView *src_nested,
                                         const int32_t *d_row_ids,
                                         uint64_t out_rows,
                                         uint8_t allow_null_sentinel,
                                         TenzzaColumnView *dst_nested_out,
                                         int32_t device_id);

/* Frees device buffers & host child descriptors owned by a nested view produced by
 * tenzza_prim_gather_nested_column (safe no-op on empty/zeroed views). */
void tenzza_prim_free_nested_column(TenzzaColumnView *nested_view, int32_t device_id);

/* Encodes a native Arrow-style nested (or FIXED_VECTOR) column into canonical binary sort-key
 * flat VARCHAR (exact DuckDB 1.3.0 total order: -Inf < finite < +Inf < NaN, -0.0 == +0.0,
 * NULLS LAST per element) strictly for ORDER BY / GROUP BY / JOIN / DISTINCT / Equality
 * without mutating or losing raw bit precision in the source nested view. */
int32_t tenzza_prim_nested_encode_sort_key(const TenzzaColumnView *src_nested,
                                           TenzzaColumnView *dst_key_varchar_out,
                                           int32_t device_id);

/* Computes deterministic 64-bit canonical hashes per row for a native nested column on GPU. */
int32_t tenzza_prim_hash_nested_column(const TenzzaColumnView *src_nested,
                                       uint64_t *d_hashes_out,
                                       int32_t device_id);

/* --- M3 Cooperative GPU CancellationToken C ABI (Host Atomic + Mapped Device Flag) --- */

/* Allocates a host+mapped-device cancellation token for device_id (zero-copy visible to kernels). */
int32_t tenzza_cancel_token_create(int32_t device_id, uint64_t *token_handle_out);

/* Triggers cancellation asynchronously (lock-free, no GPU sync; aborts kernels/morsels/waits <2ms). */
int32_t tenzza_cancel_token_trigger(uint64_t token_handle);

/* Returns 1 if token_handle has been triggered, 0 otherwise (safe on 0 handle). */
int32_t tenzza_cancel_token_is_cancelled(uint64_t token_handle);

/* Returns the device-mapped volatile uint32_t abort flag pointer for kernel/morsel polling. */
int32_t tenzza_cancel_token_device_flag(uint64_t token_handle,
                                        const volatile uint32_t **d_flag_out);

/* Binds (or unbinds when 0) token_handle to the current host thread for implicit operator lookup. */
int32_t tenzza_cancel_token_bind_thread(uint64_t token_handle);

/* Destroys token_handle and releases its mapped pinned flag (safe no-op on 0 handle). */
int32_t tenzza_cancel_token_destroy(uint64_t token_handle);

/* Sets/gets thread-local native specialization disable override (0 = enabled, 1 = disabled).
 * tenzza_runtime_set_disable_specializations_thread returns the previous thread-local value. */
uint32_t tenzza_runtime_set_disable_specializations_thread(uint32_t disable);
uint32_t tenzza_runtime_get_disable_specializations_thread(void);

/* --- M3 VRAM-Aware GpuAdmissionGate C ABI --- */

typedef enum TenzzaAdmissionLane {
    TENZZA_ADMISSION_LANE_FAST = 0,
    TENZZA_ADMISSION_LANE_HEAVY = 1,
    TENZZA_ADMISSION_LANE_MORSEL_SPILL = 2
} TenzzaAdmissionLane;

typedef struct TenzzaAdmissionRequest {
    uint64_t query_id;
    uint64_t estimated_vram_bytes;
    uint64_t cancel_token_handle;
    uint32_t timeout_ms;
    uint8_t allow_morsel_spill;
    uint8_t _pad[3];
} TenzzaAdmissionRequest;

typedef struct TenzzaAdmissionGrant {
    uint64_t grant_id;
    uint64_t granted_vram_bytes;
    uint64_t recommended_morsel_rows;
    uint8_t lane;                /* TenzzaAdmissionLane */
    uint8_t use_morsel_pipeline; /* 1 when admission recommends morsel streaming */
    uint8_t _pad[6];
} TenzzaAdmissionGrant;

typedef struct TenzzaAdmissionStats {
    uint64_t fast_lane_admitted;
    uint64_t heavy_lane_admitted;
    uint64_t morsel_spill_admitted;
    uint64_t queued_waiters;
    uint64_t total_wait_events;
    uint64_t cancelled_while_waiting;
    uint64_t active_grants;
    uint64_t reserved_vram_bytes;
} TenzzaAdmissionStats;

/* Acquires a VRAM-aware admission grant; queues heavy queries interruptibly via cancel_token_handle. */
int32_t tenzza_admission_acquire(int32_t device_id,
                                 const TenzzaAdmissionRequest *req,
                                 TenzzaAdmissionGrant *grant_out);

/* Releases a previously acquired admission grant (safe no-op on grant_id == 0). */
int32_t tenzza_admission_release(int32_t device_id, uint64_t grant_id);

/* Queries live GpuAdmissionGate counters for device_id. */
int32_t tenzza_admission_stats(int32_t device_id, TenzzaAdmissionStats *stats_out);

/* --- M3 MorselPipeline & Multi-Stream StreamRing C ABI --- */

typedef struct TenzzaMorselPlan {
    uint64_t total_rows;
    uint64_t morsel_rows;                /* RowGroup-aligned 1M..4M target (or total_rows on fast path) */
    uint32_t num_streams;                /* 2..3 overlapped streams in StreamRing */
    uint8_t adaptive_resident_fast_path; /* 1 = VRAM-resident whole-table zero-overhead path */
    uint8_t force_morsel_mode;
    uint8_t _pad[2];
    uint64_t estimated_vram_bytes;
    uint64_t available_vram_bytes;
} TenzzaMorselPlan;

typedef struct TenzzaMorselRange {
    uint32_t morsel_idx;
    uint32_t stream_slot;
    uint64_t row_offset;
    uint64_t row_count;
} TenzzaMorselRange;

/* Computes RowGroup-aligned morsel sizing and adaptive whole-table resident fast-path eligibility. */
int32_t tenzza_morsel_plan_compute(int32_t device_id,
                                   uint64_t total_rows,
                                   uint32_t bytes_per_row,
                                   uint8_t is_vram_resident,
                                   uint8_t force_morsel,
                                   TenzzaMorselPlan *plan_out);

/* Creates a 2..3 stream ring with pooled synchronization events for overlapped morsel execution. */
int32_t tenzza_stream_ring_create(int32_t device_id,
                                  uint32_t num_streams,
                                  uint64_t *ring_handle_out);

/* Returns opaque TenzzaStream handle for slot (0 <= slot < num_streams). */
int32_t tenzza_stream_ring_get_stream(uint64_t ring_handle,
                                      uint32_t slot,
                                      TenzzaStream *stream_out);

/* Records completion event on slot and waits cooperatively (polling cancel_token_handle <2ms). */
int32_t tenzza_stream_ring_record_and_wait(uint64_t ring_handle,
                                           uint32_t slot,
                                           uint64_t cancel_token_handle);

/* Waits cooperatively for all active streams in ring_handle (aborts <2ms on cancellation). */
int32_t tenzza_stream_ring_sync_all(uint64_t ring_handle, uint64_t cancel_token_handle);

/* Destroys stream ring and releases streams/events (safe no-op on 0 handle). */
int32_t tenzza_stream_ring_destroy(uint64_t ring_handle);

/* --- M3 Fast Pinned D2H Batch Transfer C ABI (Arrow/ADBC/Polars DataChunk acceleration) --- */

/* Copies num_bufs device buffers into pageable host destinations via a reusable double-buffered
 * pinned host ring (or direct UMA memcpy when DeviceProfile.unified_memory == 1), checking
 * cancel_token_handle between chunks. Returns TENZZA_PRIM_ERR_CANCELLED if aborted. */
int32_t tenzza_memcpy_d2h_pinned_batch(int32_t device_id,
                                       void *const *h_dsts,
                                       const void *const *d_srcs,
                                       const uint64_t *bytes_arr,
                                       uint32_t num_bufs,
                                       uint64_t cancel_token_handle);

/* --- GPU-Based Scheduler (Wave-Sliced Persistent Worker & Coalescing Host Proxy) --- */

typedef enum TenzzaGpuSchedTransportKind {
    TENZZA_GPUSCHED_TRANSPORT_NONE = 0,
    TENZZA_GPUSCHED_TRANSPORT_PREAD = 1,
    TENZZA_GPUSCHED_TRANSPORT_IO_URING = 2,
    TENZZA_GPUSCHED_TRANSPORT_GDS = 3,
    TENZZA_GPUSCHED_TRANSPORT_METAL_UMA = 4
} TenzzaGpuSchedTransportKind;

typedef enum TenzzaGpuSchedPredOp {
    TENZZA_GPUSCHED_PRED_EQ = 0,
    TENZZA_GPUSCHED_PRED_NE = 1,
    TENZZA_GPUSCHED_PRED_LT = 2,
    TENZZA_GPUSCHED_PRED_LE = 3,
    TENZZA_GPUSCHED_PRED_GT = 4,
    TENZZA_GPUSCHED_PRED_GE = 5,
    TENZZA_GPUSCHED_PRED_BETWEEN = 6,
    TENZZA_GPUSCHED_PRED_IS_NULL = 7,
    TENZZA_GPUSCHED_PRED_IS_NOT_NULL = 8,
    TENZZA_GPUSCHED_PRED_IN_SET = 9
} TenzzaGpuSchedPredOp;

typedef enum TenzzaGpuSchedAggOp {
    TENZZA_GPUSCHED_AGG_COUNT_STAR = 0,
    TENZZA_GPUSCHED_AGG_COUNT_COL = 1,
    TENZZA_GPUSCHED_AGG_SUM_I128 = 2,
    TENZZA_GPUSCHED_AGG_SUM_F64 = 3,
    TENZZA_GPUSCHED_AGG_MIN_I64 = 4,
    TENZZA_GPUSCHED_AGG_MAX_I64 = 5,
    TENZZA_GPUSCHED_AGG_MIN_F64 = 6,
    TENZZA_GPUSCHED_AGG_MAX_F64 = 7
} TenzzaGpuSchedAggOp;

typedef enum TenzzaGpuSchedJoinKind {
    TENZZA_GPUSCHED_JOIN_INNER = 0,
    TENZZA_GPUSCHED_JOIN_SEMI = 1,
    TENZZA_GPUSCHED_JOIN_ANTI = 2,
    TENZZA_GPUSCHED_JOIN_LEFT = 3
} TenzzaGpuSchedJoinKind;

typedef struct TenzzaGpuSchedulerCaps {
    uint32_t abi_version;        /* 1 */
    uint32_t transport_kind;     /* TenzzaGpuSchedTransportKind */
    uint8_t  available;          /* 1 if supported on device_id */
    uint8_t  mapped_ring_ok;     /* 1 if host-mapped coherent ring supported */
    uint8_t  io_uring_ok;        /* 1 if Linux io_uring O_DIRECT supported */
    uint8_t  uma_zero_dma;       /* 1 on Apple Silicon UMA */
    uint8_t  gds_ok;             /* 1 if cuFile GDS available */
    uint8_t  _pad[3];
    uint64_t recommended_pool_bytes;
} TenzzaGpuSchedulerCaps;        /* 24 bytes */

typedef struct TenzzaGpuSchedulerConfig {
    uint64_t vram_pool_budget_bytes; /* 0 => auto from MemoryArbitrator headroom */
    uint64_t host_spill_cap_bytes;   /* Tier-1 pinned host spill cap before NVMe Tier-2 */
    uint32_t sq_ring_capacity;       /* Power of 2 (default 1024) */
    uint32_t wave_budget_ms;         /* Time-slice quantum in ms (default 3, range 1..10) */
    uint32_t max_in_flight_ios;      /* Host proxy queue depth (default 64) */
    uint8_t  enable_coalescing;      /* 1 = merge adjacent sub-page SQ reads (default 1) */
    uint8_t  prefer_o_direct;        /* 1 = use O_DIRECT when supported (default 1) */
    uint8_t  _pad[2];
    const char *spill_temp_dir;      /* Optional Tier-2 NVMe temp dir (NULL => /tmp) */
} TenzzaGpuSchedulerConfig;          /* 40 bytes */

typedef struct TenzzaGpuSchedulerStats {
    uint64_t waves_executed;
    uint64_t subpages_read;
    uint64_t subpages_skipped;
    uint64_t coalesced_ios;
    uint64_t ring_wait_ns;
    uint64_t spill_bytes;
    uint64_t unspill_bytes;
    uint64_t vram_pool_bytes;
    uint32_t transport_kind;         /* TenzzaGpuSchedTransportKind */
    uint32_t io_error_count;
} TenzzaGpuSchedulerStats;           /* 72 bytes */

typedef struct TenzzaGpuSchedColChunkMeta {
    int32_t  fd;                     /* Open POSIX file descriptor */
    uint32_t compressed_bytes;       /* On-disk byte length of RG chunk */
    uint64_t file_offset;            /* File offset of RG chunk */
    uint64_t row_start;              /* Global starting row of RG */
    uint32_t uncompressed_bytes;     /* Inner payload byte length */
    uint32_t row_count;              /* Exact row count in RG */
    int64_t  min_i64;                /* ZoneMap min signed/bit-cast uint64 */
    int64_t  max_i64;                /* ZoneMap max signed/bit-cast uint64 */
    double   min_f64;                /* ZoneMap min double */
    double   max_f64;                /* ZoneMap max double */
    uint64_t null_count;             /* ZoneMap exact NULL count */
    uint8_t  inner_codec;            /* TzdbInnerCodec */
    uint8_t  outer_codec;            /* TenzzaBlockCodecKind */
    uint8_t  validity_mode;          /* TzdbValidityMode */
    uint8_t  elem_bytes;             /* 1, 2, 4, 8, 16; 0 for VARCHAR */
    uint8_t  is_signed;              /* 1 if signed integer */
    uint8_t  is_floating;            /* 1 if IEEE-754 floating point */
    uint8_t  has_zone_map;           /* 1 if min/max bounds valid */
    uint8_t  _pad;
    TzdbRgSubPageEntry subpage_entry; /* Embedded 96B Sub-Page map */
} TenzzaGpuSchedColChunkMeta;        /* 176 bytes */

typedef struct TenzzaGpuSchedPredSpec {
    uint32_t col_slot;               /* Index into filter_cols (0..num_filter_cols-1) */
    uint32_t op;                     /* TenzzaGpuSchedPredOp */
    int64_t  lo_i64;                 /* Value or lower bound for integer/date/ts */
    int64_t  hi_i64;                 /* Upper bound for BETWEEN */
    double   lo_f64;                 /* Value or lower bound for floating point */
    double   hi_f64;                 /* Upper bound for BETWEEN */
    const int64_t *in_set_vals;      /* Optional host pointer to IN_SET int64 values */
    uint32_t in_set_count;           /* Element count of in_set_vals */
    uint32_t flags;                  /* bit0: is_floating, bit1: is_unsigned */
    const TenzzaExprProgramDesc *e3_prog_or_null; /* Optional E3 bytecode filter */
} TenzzaGpuSchedPredSpec;            /* 64 bytes */

typedef struct TenzzaGpuSchedAggSpec {
    uint32_t agg_op;                 /* TenzzaGpuSchedAggOp */
    uint32_t payload_col_slot;       /* Index into payload_cols (ignored for COUNT_STAR) */
    uint32_t dst_slot;               /* Output slot index */
    uint32_t flags;                  /* Reserved (0) */
} TenzzaGpuSchedAggSpec;             /* 16 bytes */

typedef struct TenzzaGpuSchedScanAggDesc {
    uint64_t query_id;               /* MemoryArbitrator query_id (0 => internal) */
    uint64_t cancel_token_handle;    /* CancellationToken handle (0 => none) */
    uint32_t num_rgs;                /* Row-group count */
    uint32_t num_filter_cols;        /* Filter column count */
    uint32_t num_payload_cols;       /* Payload column count */
    uint32_t num_preds;              /* Predicate count */
    uint32_t num_group_keys;         /* 0 = ungrouped scalar agg, >=1 = grouped */
    uint32_t num_aggs;               /* Aggregate spec count */
    uint32_t max_groups;             /* Output group buffer capacity (>=1) */
    uint32_t limit_k;                /* Optional TopN limit (0 = no limit) */
    uint8_t  order_desc;             /* 1 = descending TopN order */
    uint8_t  dst_is_device;          /* 1 = output ptrs are device ptrs, 0 = host ptrs */
    uint8_t  _pad[2];
    uint32_t order_agg_slot;         /* Agg slot used for TopN ordering */
    const TenzzaGpuSchedColChunkMeta *filter_chunks;  /* [col * num_rgs + rg] */
    const TenzzaGpuSchedColChunkMeta *payload_chunks; /* [col * num_rgs + rg] */
    const TenzzaGpuSchedPredSpec *preds;              /* [num_preds] */
    const uint32_t *group_key_payload_slots;          /* [num_group_keys] */
    const TenzzaGpuSchedAggSpec *aggs;                /* [num_aggs] */
    int64_t  *const *out_group_keys;                  /* [num_group_keys] -> max_groups */
    uint8_t  *const *out_group_key_valid;             /* Optional [num_group_keys] */
    uint64_t *const *out_agg_lo;                      /* [num_aggs] -> max_groups */
    int64_t  *const *out_agg_hi;                      /* Optional [num_aggs] (SUM_I128 hi) */
    uint8_t  *const *out_agg_valid;                   /* Optional [num_aggs] */
} TenzzaGpuSchedScanAggDesc;         /* 136 bytes */

typedef struct TenzzaGpuSchedScanAggResult {
    uint64_t out_group_count;
    uint64_t matched_rows;
    TenzzaGpuSchedulerStats stats;
    int32_t  status;                 /* TenzzaPrimStatus */
    uint32_t _pad;
} TenzzaGpuSchedScanAggResult;       /* 96 bytes */

typedef struct TenzzaGpuSchedSipProbeDesc {
    uint64_t query_id;
    uint64_t cancel_token_handle;
    const uint64_t *d_bloom_bits;
    uint64_t bloom_num_bits;
    uint64_t bloom_hash_seed;
    const int64_t  *d_ht_keys;
    const uint8_t  *d_ht_occupied;
    const int64_t  *d_ht_payloads;
    uint64_t ht_slot_count;
    uint32_t join_kind;              /* TenzzaGpuSchedJoinKind */
    uint32_t num_rgs;
    uint32_t num_probe_key_cols;
    uint32_t num_probe_payload_cols;
    uint32_t num_probe_preds;
    uint32_t num_group_keys;
    uint32_t num_aggs;
    uint32_t max_groups;
    uint8_t  dst_is_device;
    uint8_t  _pad[7];
    const TenzzaGpuSchedColChunkMeta *probe_key_chunks;
    const TenzzaGpuSchedColChunkMeta *probe_payload_chunks;
    const TenzzaGpuSchedPredSpec *probe_preds;
    const uint32_t *group_key_payload_slots;
    const TenzzaGpuSchedAggSpec *aggs;
    int64_t  *const *out_group_keys;
    uint8_t  *const *out_group_key_valid;
    uint64_t *const *out_agg_lo;
    int64_t  *const *out_agg_hi;
    uint8_t  *const *out_agg_valid;
} TenzzaGpuSchedSipProbeDesc;        /* 192 bytes */

typedef struct TenzzaGpuSchedSipProbeResult {
    uint64_t out_row_or_group_count;
    uint64_t matched_rows;
    uint64_t bloom_pruned_subpages;
    TenzzaGpuSchedulerStats stats;
    int32_t  status;                 /* TenzzaPrimStatus */
    uint32_t _pad;
} TenzzaGpuSchedSipProbeResult;      /* 104 bytes */

typedef struct TenzzaGpuSchedSpillAggDesc {
    uint64_t query_id;
    uint64_t cancel_token_handle;
    uint64_t vram_budget_bytes;
    uint32_t num_rgs;
    uint32_t num_input_cols;
    uint32_t num_group_keys;
    uint32_t num_aggs;
    uint32_t num_radix_partitions;
    uint32_t max_groups;
    uint8_t  dst_is_device;
    uint8_t  _pad[7];
    const TenzzaGpuSchedColChunkMeta *input_chunks;
    const TenzzaColumnView *resident_cols;
    const uint32_t *group_key_col_slots;
    const TenzzaGpuSchedAggSpec *aggs;
    int64_t  *const *out_group_keys;
    uint8_t  *const *out_group_key_valid;
    uint64_t *const *out_agg_lo;
    int64_t  *const *out_agg_hi;
    uint8_t  *const *out_agg_valid;
} TenzzaGpuSchedSpillAggDesc;        /* 128 bytes */

typedef struct TenzzaGpuSchedSpillAggResult {
    uint64_t out_group_count;
    uint32_t partitions_spilled;
    uint32_t _pad0;
    TenzzaGpuSchedulerStats stats;
    int32_t  status;                 /* TenzzaPrimStatus */
    uint32_t _pad1;
} TenzzaGpuSchedSpillAggResult;      /* 96 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaGpuSchedulerCaps) == 24u, "TenzzaGpuSchedulerCaps must be 24 bytes");
static_assert(sizeof(TenzzaGpuSchedulerConfig) == 40u, "TenzzaGpuSchedulerConfig must be 40 bytes");
static_assert(sizeof(TenzzaGpuSchedulerStats) == 72u, "TenzzaGpuSchedulerStats must be 72 bytes");
static_assert(sizeof(TenzzaGpuSchedColChunkMeta) == 176u, "TenzzaGpuSchedColChunkMeta must be 176 bytes");
static_assert(sizeof(TenzzaGpuSchedPredSpec) == 64u, "TenzzaGpuSchedPredSpec must be 64 bytes");
static_assert(sizeof(TenzzaGpuSchedAggSpec) == 16u, "TenzzaGpuSchedAggSpec must be 16 bytes");
static_assert(sizeof(TenzzaGpuSchedScanAggDesc) == 136u, "TenzzaGpuSchedScanAggDesc must be 136 bytes");
static_assert(sizeof(TenzzaGpuSchedScanAggResult) == 96u, "TenzzaGpuSchedScanAggResult must be 96 bytes");
static_assert(sizeof(TenzzaGpuSchedSipProbeDesc) == 192u, "TenzzaGpuSchedSipProbeDesc must be 192 bytes");
static_assert(sizeof(TenzzaGpuSchedSipProbeResult) == 104u, "TenzzaGpuSchedSipProbeResult must be 104 bytes");
static_assert(sizeof(TenzzaGpuSchedSpillAggDesc) == 128u, "TenzzaGpuSchedSpillAggDesc must be 128 bytes");
static_assert(sizeof(TenzzaGpuSchedSpillAggResult) == 96u, "TenzzaGpuSchedSpillAggResult must be 96 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaGpuSchedulerCaps) == 24u, "TenzzaGpuSchedulerCaps must be 24 bytes");
_Static_assert(sizeof(TenzzaGpuSchedulerConfig) == 40u, "TenzzaGpuSchedulerConfig must be 40 bytes");
_Static_assert(sizeof(TenzzaGpuSchedulerStats) == 72u, "TenzzaGpuSchedulerStats must be 72 bytes");
_Static_assert(sizeof(TenzzaGpuSchedColChunkMeta) == 176u, "TenzzaGpuSchedColChunkMeta must be 176 bytes");
_Static_assert(sizeof(TenzzaGpuSchedPredSpec) == 64u, "TenzzaGpuSchedPredSpec must be 64 bytes");
_Static_assert(sizeof(TenzzaGpuSchedAggSpec) == 16u, "TenzzaGpuSchedAggSpec must be 16 bytes");
_Static_assert(sizeof(TenzzaGpuSchedScanAggDesc) == 136u, "TenzzaGpuSchedScanAggDesc must be 136 bytes");
_Static_assert(sizeof(TenzzaGpuSchedScanAggResult) == 96u, "TenzzaGpuSchedScanAggResult must be 96 bytes");
_Static_assert(sizeof(TenzzaGpuSchedSipProbeDesc) == 192u, "TenzzaGpuSchedSipProbeDesc must be 192 bytes");
_Static_assert(sizeof(TenzzaGpuSchedSipProbeResult) == 104u, "TenzzaGpuSchedSipProbeResult must be 104 bytes");
_Static_assert(sizeof(TenzzaGpuSchedSpillAggDesc) == 128u, "TenzzaGpuSchedSpillAggDesc must be 128 bytes");
_Static_assert(sizeof(TenzzaGpuSchedSpillAggResult) == 96u, "TenzzaGpuSchedSpillAggResult must be 96 bytes");
#endif

/* Probes GPU-Based Scheduler capabilities and optimal storage transport for device_id. */
int32_t tenzza_gpu_scheduler_probe(int32_t device_id, TenzzaGpuSchedulerCaps *caps_out);

/* Creates a reusable GPU-Based Scheduler handle (0 bytes idle GPU VRAM; mapped ring + host proxy). */
int32_t tenzza_gpu_scheduler_create(int32_t device_id,
                                    const TenzzaGpuSchedulerConfig *cfg,
                                    uint64_t *handle_out);

/* Destroys handle, stopping its host proxy and freeing mapped rings (safe no-op on 0). */
int32_t tenzza_gpu_scheduler_destroy(uint64_t handle);

/* Executes GPU-driven Scan + Filter + Grouped/Ungrouped Agg via time-sliced waves. */
int32_t tenzza_gpu_scheduler_exec_scan_agg(uint64_t handle,
                                           const TenzzaGpuSchedScanAggDesc *desc,
                                           TenzzaGpuSchedScanAggResult *result_out);

/* Executes GPU-driven SIP Bloom Join Probe via time-sliced waves. */
int32_t tenzza_gpu_scheduler_exec_sip_probe(uint64_t handle,
                                            const TenzzaGpuSchedSipProbeDesc *desc,
                                            TenzzaGpuSchedSipProbeResult *result_out);

/* Executes GPU-driven Radix-Partitioned Out-of-Core Spill/Unspill Aggregation. */
int32_t tenzza_gpu_scheduler_exec_spill_agg(uint64_t handle,
                                            const TenzzaGpuSchedSpillAggDesc *desc,
                                            TenzzaGpuSchedSpillAggResult *result_out);

/* Queries last-execution telemetry counters for handle. */
int32_t tenzza_gpu_scheduler_stats(uint64_t handle, TenzzaGpuSchedulerStats *stats_out);

/* --- Unified GpuScheduler x StageIR Wave Execution & UMA Zero-Copy Host Wrapping --- */

typedef enum TenzzaGpuSchedMorselKind {
    TENZZA_MORSEL_COLD_SUBPAGE = 0,
    TENZZA_MORSEL_COLD_WHOLE_RG = 1,
    TENZZA_MORSEL_WARM_STORE_REF = 2,
    TENZZA_MORSEL_SPILL_SLAB = 3
} TenzzaGpuSchedMorselKind;

typedef enum TenzzaGpuSchedStageOpKind {
    TENZZA_SCHED_STAGE_OP_NONE = 0u,
    TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG = 1u << 0,
    TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG = 1u << 1,
    TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG = 1u << 2,
    TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE = 1u << 3,
    TENZZA_SCHED_STAGE_OP_TOP_N = 1u << 4,
    TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING = 1u << 5
} TenzzaGpuSchedStageOpKind;

#define TENZZA_SCHED_STAGE_FLAG_NONE                    0u
#define TENZZA_SCHED_STAGE_FLAG_STREAM_POPULATE         (1u << 0)
#define TENZZA_SCHED_STAGE_FLAG_TRANSIENT_SUBPAGE       (1u << 1)
#define TENZZA_SCHED_STAGE_FLAG_DISABLE_SPECIALIZATIONS (1u << 2)

typedef struct TenzzaGpuSchedulerStageReq {
    uint32_t struct_size;                  /* sizeof(TenzzaGpuSchedulerStageReq) */
    uint32_t flags;                        /* TENZZA_SCHED_STAGE_FLAG_* bitmask */
    uint32_t morsel_kind;                  /* TenzzaGpuSchedMorselKind */
    uint32_t stage_op_kind;                /* TenzzaGpuSchedStageOpKind bitmask */
    const void *stage_plan_desc;           /* Opaque stage/scheduler plan descriptor */
    uint64_t stage_plan_bytes;             /* Byte size of *stage_plan_desc */
    const void *stage_ir_blob;             /* Optional serialized StageIR payload */
    uint64_t stage_ir_blob_bytes;          /* Byte size of *stage_ir_blob */
    uint64_t ingest_handle;                /* Optional Stream-While-Populate handle (0 = transient) */
    const uint32_t *fd_stripped_group_indices; /* Optional functional-dependency stripped group indices */
    uint32_t num_fd_stripped_groups;       /* Count of fd_stripped_group_indices */
    uint32_t max_groups_hint;              /* Caller output group capacity hint (0 = auto) */
    uint64_t limit_k;                      /* Optional bounded Top-K / LIMIT */
    uint64_t offset_m;                     /* Optional OFFSET */
    TenzzaStream stream;                   /* Compute stream (NULL = default/pool stream) */
    int32_t device_id;                     /* Target GPU device ordinal */
    uint32_t _pad0;
    void *aux_desc;                        /* Optional auxiliary descriptor pointer */
    uint64_t reserved[4];                  /* Reserved for future additive fields (0) */
} TenzzaGpuSchedulerStageReq;              /* 144 bytes */

typedef struct TenzzaGpuSchedulerStageResult {
    uint32_t struct_size;                  /* sizeof(TenzzaGpuSchedulerStageResult) */
    int32_t status;                        /* TenzzaPrimStatus */
    uint64_t rows_processed;
    uint64_t rows_emitted;
    uint64_t out_num_groups;
    uint64_t populated_rgs;                /* Row groups published via Stream-While-Populate */
    uint64_t populated_bytes;              /* Store bytes published via Stream-While-Populate */
    uint32_t executed_morsel_kind;         /* Actual TenzzaGpuSchedMorselKind executed */
    uint32_t flags_out;                    /* Output telemetry / capability flags */
    TenzzaGpuSchedulerStats stats;         /* 72-byte scheduler wave/IO telemetry */
    void *out_payload;                     /* Optional stage-specific output payload pointer */
    uint64_t reserved[4];                  /* Reserved for future additive fields (0) */
} TenzzaGpuSchedulerStageResult;           /* 168 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaGpuSchedulerStageReq) == 144u,
              "TenzzaGpuSchedulerStageReq must be 144 bytes");
static_assert(sizeof(TenzzaGpuSchedulerStageResult) == 168u,
              "TenzzaGpuSchedulerStageResult must be 168 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaGpuSchedulerStageReq) == 144u,
               "TenzzaGpuSchedulerStageReq must be 144 bytes");
_Static_assert(sizeof(TenzzaGpuSchedulerStageResult) == 168u,
               "TenzzaGpuSchedulerStageResult must be 168 bytes");
#endif

/* Executes a unified GpuScheduler x StageIR wave request across cold sub-page,
 * cold whole-RG, warm StoreRef, or spill-slab morsels. */
int32_t tenzza_gpu_scheduler_exec_stage(uint64_t handle,
                                        const TenzzaGpuSchedulerStageReq *req,
                                        TenzzaGpuSchedulerStageResult *out);

/* Wraps host_ptr zero-copy on Unified Memory Architecture (UMA) backends such as
 * Apple Metal MTLResourceStorageModeShared without DMA copies.
 * Returns TENZZA_PRIM_ERR_UNSUPPORTED (-9) on discrete GPUs. */
int32_t tenzza_device_wrap_host_uma(void *host_ptr,
                                    uint64_t bytes,
                                    int32_t device_id,
                                    void **d_ptr_out);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_PRIMITIVES_API_H */
