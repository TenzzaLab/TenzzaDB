// SPDX-License-Identifier: Apache-2.0
// Lazy runtime bridge for native GPU primitives, device buffer management
// helpers, and batched GPU block codecs via the central engine_loader
// manager (strict -std=c++11).
#pragma once

#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace duckdb {
namespace tenzza {

typedef uint32_t (*TenzzaPrimAbiVersionFn)(void);
typedef int32_t (*TenzzaPrimGatherFn)(const TenzzaColumnView *, const int32_t *, uint64_t, uint8_t,
                                      TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimSelectNonzeroFn)(const uint8_t *, const uint64_t *, uint64_t,
                                             uint32_t *, uint64_t *, int32_t);
typedef int32_t (*TenzzaPrimPrefixSumFn)(const TenzzaColumnView *, const uint8_t *, uint8_t,
                                         TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimRadixSortFn)(const TenzzaColumnView *, const uint32_t *, uint32_t,
                                         TenzzaColumnView *, uint32_t *, int32_t);
typedef int32_t (*TenzzaPrimMergeSortFn)(const TenzzaColumnView *, const uint32_t *, uint32_t,
                                         TenzzaColumnView *, uint32_t *, int32_t);
typedef int32_t (*TenzzaPrimRleUniqueFn)(const TenzzaColumnView *, TenzzaColumnView *, uint32_t *,
                                         uint64_t *, int32_t);
typedef int32_t (*TenzzaPrimBinarySearchFn)(const TenzzaColumnView *, const TenzzaColumnView *,
                                            int32_t, uint32_t *, int32_t);
typedef int32_t (*TenzzaPrimRepeatInterleaveFn)(const TenzzaColumnView *, const uint32_t *,
                                                uint64_t, TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimReduceByKeyFn)(const TenzzaColumnView *, const TenzzaColumnView *,
                                           int32_t, TenzzaColumnView *, TenzzaColumnView *,
                                           uint64_t *, int32_t);
typedef int32_t (*TenzzaPrimHistogramScatterFn)(const uint32_t *, const TenzzaColumnView *,
                                                uint64_t, uint32_t, TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimElementwiseWhereFn)(int32_t, const uint8_t *, const TenzzaColumnView *,
                                                const TenzzaColumnView *, int64_t, int64_t,
                                                TenzzaColumnView *, int32_t);

typedef int32_t (*TenzzaDeviceAllocFn)(uint64_t, void **, int32_t);
typedef int32_t (*TenzzaDeviceFreeFn)(void *, int32_t);
typedef int32_t (*TenzzaMemcpyH2DFn)(void *, const void *, uint64_t, int32_t);
typedef int32_t (*TenzzaMemcpyD2HFn)(void *, const void *, uint64_t, int32_t);
typedef int32_t (*TenzzaDeviceMemsetFn)(void *, int32_t, uint64_t, int32_t);
typedef int32_t (*TenzzaDeviceSyncFn)(int32_t);
typedef int32_t (*TenzzaDeviceVramStatsFn)(uint64_t *, uint64_t *);
typedef int32_t (*TenzzaPrimFillSpansU32Fn)(const uint32_t *, const uint32_t *, const uint32_t *,
                                            uint32_t, uint64_t, uint32_t *, int32_t);
typedef int32_t (*TenzzaPrimPackBoolToBitmaskFn)(const uint8_t *, const uint64_t *,
                                                 const uint64_t *, uint64_t, uint64_t *, uint8_t,
                                                 int32_t);
typedef int32_t (*TenzzaPrimComposeRowIdsFn)(const int32_t *, uint64_t, const int32_t *, uint64_t,
                                             uint8_t, int32_t *, int32_t);

typedef uint32_t (*TenzzaCodecProbeFn)(void);
typedef int32_t (*TenzzaCodecDecompressBatchFn)(const TenzzaCodecPageDesc *, uint32_t,
                                                const uint8_t *, size_t, uint8_t *, size_t,
                                                uint32_t, TenzzaStream, uint32_t *, int32_t *);

struct PrimitivesApiTable {
    bool library_loaded;
    std::string library_path;
    uint32_t abi_version;

    TenzzaPrimAbiVersionFn abi_version_fn;
    TenzzaPrimGatherFn gather;
    TenzzaPrimSelectNonzeroFn select_nonzero;
    TenzzaPrimPrefixSumFn prefix_sum;
    TenzzaPrimRadixSortFn radix_sort;
    TenzzaPrimMergeSortFn merge_sort;
    TenzzaPrimRleUniqueFn rle_unique;
    TenzzaPrimBinarySearchFn binary_search;
    TenzzaPrimRepeatInterleaveFn repeat_interleave;
    TenzzaPrimReduceByKeyFn reduce_by_key;
    TenzzaPrimHistogramScatterFn histogram_scatter;
    TenzzaPrimElementwiseWhereFn elementwise_where;

    TenzzaDeviceAllocFn device_alloc;
    TenzzaDeviceFreeFn device_free;
    TenzzaMemcpyH2DFn memcpy_h2d;
    TenzzaMemcpyD2HFn memcpy_d2h;
    decltype(&tenzza_memcpy_d2h_batch) memcpy_d2h_batch;
    TenzzaDeviceMemsetFn device_memset;
    TenzzaDeviceSyncFn device_sync;
    TenzzaDeviceVramStatsFn device_vram_stats;
    TenzzaPrimFillSpansU32Fn fill_spans_u32;
    TenzzaPrimPackBoolToBitmaskFn pack_bool_to_bitmask;
    TenzzaPrimComposeRowIdsFn compose_row_ids;
    decltype(&tenzza_base128_acquire) acquire_base128;
    decltype(&tenzza_base128_retire) retire_base128;

    TenzzaCodecProbeFn gpu_codec_probe;
    TenzzaCodecDecompressBatchFn gpu_decompress_batch;

    // M2 Unified MemoryArbitrator & HostSpillManager (10 symbols)
    decltype(&tenzza_mem_begin_query) mem_begin_query;
    decltype(&tenzza_mem_end_query) mem_end_query;
    decltype(&tenzza_mem_alloc_for_query) mem_alloc_for_query;
    decltype(&tenzza_mem_free_for_query) mem_free_for_query;
    decltype(&tenzza_mem_arbitrator_stats) mem_arbitrator_stats;
    decltype(&tenzza_mem_set_budget) mem_set_budget;
    decltype(&tenzza_mem_reclaim) mem_reclaim;
    decltype(&tenzza_host_spill_out) host_spill_out;
    decltype(&tenzza_host_spill_in) host_spill_in;
    decltype(&tenzza_host_spill_release) host_spill_release;

    // M2 Zero-Overhead-When-Off GpuProfiler (9 symbols)
    decltype(&tenzza_profiler_set_enabled) profiler_set_enabled;
    decltype(&tenzza_profiler_is_enabled) profiler_is_enabled;
    decltype(&tenzza_profiler_begin_query) profiler_begin_query;
    decltype(&tenzza_profiler_end_query) profiler_end_query;
    decltype(&tenzza_profiler_record_node) profiler_record_node;
    decltype(&tenzza_profiler_begin_gpu_span) profiler_begin_gpu_span;
    decltype(&tenzza_profiler_end_gpu_span) profiler_end_gpu_span;
    decltype(&tenzza_profiler_get_nodes) profiler_get_nodes;
    decltype(&tenzza_profiler_destroy) profiler_destroy;

    // M2 Native Arrow-Style Nested Column Primitives (4 symbols)
    decltype(&tenzza_prim_gather_nested_column) gather_nested_column;
    decltype(&tenzza_prim_free_nested_column) free_nested_column;
    decltype(&tenzza_prim_nested_encode_sort_key) nested_encode_sort_key;
    decltype(&tenzza_prim_hash_nested_column) hash_nested_column;

    // M3 Cooperative CancellationToken (6 symbols)
    decltype(&tenzza_cancel_token_create) cancel_token_create;
    decltype(&tenzza_cancel_token_trigger) cancel_token_trigger;
    decltype(&tenzza_cancel_token_is_cancelled) cancel_token_is_cancelled;
    decltype(&tenzza_cancel_token_device_flag) cancel_token_device_flag;
    decltype(&tenzza_cancel_token_bind_thread) cancel_token_bind_thread;
    decltype(&tenzza_cancel_token_destroy) cancel_token_destroy;

    // Runtime native specialization policy (2 optional symbols)
    decltype(&tenzza_runtime_set_disable_specializations_thread)
        runtime_set_disable_specializations_thread;
    decltype(&tenzza_runtime_get_disable_specializations_thread)
        runtime_get_disable_specializations_thread;

    // M3 VRAM-Aware GpuAdmissionGate (3 symbols)
    decltype(&tenzza_admission_acquire) admission_acquire;
    decltype(&tenzza_admission_release) admission_release;
    decltype(&tenzza_admission_stats) admission_stats;

    // M3 MorselPipeline & Multi-Stream StreamRing (6 symbols)
    decltype(&tenzza_morsel_plan_compute) morsel_plan_compute;
    decltype(&tenzza_stream_ring_create) stream_ring_create;
    decltype(&tenzza_stream_ring_get_stream) stream_ring_get_stream;
    decltype(&tenzza_stream_ring_record_and_wait) stream_ring_record_and_wait;
    decltype(&tenzza_stream_ring_sync_all) stream_ring_sync_all;
    decltype(&tenzza_stream_ring_destroy) stream_ring_destroy;

    // M3 Fast Pinned D2H Batch Transfer (1 symbol)
    decltype(&tenzza_memcpy_d2h_pinned_batch) memcpy_d2h_pinned_batch;

    // GPU-Based Scheduler (8 symbols)
    decltype(&tenzza_gpu_scheduler_probe) gpu_scheduler_probe;
    decltype(&tenzza_gpu_scheduler_create) gpu_scheduler_create;
    decltype(&tenzza_gpu_scheduler_destroy) gpu_scheduler_destroy;
    decltype(&tenzza_gpu_scheduler_exec_scan_agg) gpu_scheduler_exec_scan_agg;
    decltype(&tenzza_gpu_scheduler_exec_sip_probe) gpu_scheduler_exec_sip_probe;
    decltype(&tenzza_gpu_scheduler_exec_spill_agg) gpu_scheduler_exec_spill_agg;
    decltype(&tenzza_gpu_scheduler_stats) gpu_scheduler_stats;
    decltype(&tenzza_gpu_scheduler_exec_stage) gpu_scheduler_exec_stage;

    // UMA Zero-Copy Host Wrapping (1 symbol)
    decltype(&tenzza_device_wrap_host_uma) device_wrap_host_uma;

    // Stream-While-Populate RG Ingestion (3 symbols)
    decltype(&tenzza_storage_begin_rg_ingest) storage_begin_rg_ingest;
    decltype(&tenzza_storage_publish_rg_chunk) storage_publish_rg_chunk;
    decltype(&tenzza_storage_commit_rg_ingest) storage_commit_rg_ingest;

    PrimitivesApiTable()
        : library_loaded(false),
          abi_version(0),
          abi_version_fn(nullptr),
          gather(nullptr),
          select_nonzero(nullptr),
          prefix_sum(nullptr),
          radix_sort(nullptr),
          merge_sort(nullptr),
          rle_unique(nullptr),
          binary_search(nullptr),
          repeat_interleave(nullptr),
          reduce_by_key(nullptr),
          histogram_scatter(nullptr),
          elementwise_where(nullptr),
          device_alloc(nullptr),
          device_free(nullptr),
          memcpy_h2d(nullptr),
          memcpy_d2h(nullptr),
          memcpy_d2h_batch(nullptr),
          device_memset(nullptr),
          device_sync(nullptr),
          device_vram_stats(nullptr),
          fill_spans_u32(nullptr),
          pack_bool_to_bitmask(nullptr),
          compose_row_ids(nullptr),
          acquire_base128(nullptr),
          retire_base128(nullptr),
          gpu_codec_probe(nullptr),
          gpu_decompress_batch(nullptr),
          mem_begin_query(nullptr),
          mem_end_query(nullptr),
          mem_alloc_for_query(nullptr),
          mem_free_for_query(nullptr),
          mem_arbitrator_stats(nullptr),
          mem_set_budget(nullptr),
          mem_reclaim(nullptr),
          host_spill_out(nullptr),
          host_spill_in(nullptr),
          host_spill_release(nullptr),
          profiler_set_enabled(nullptr),
          profiler_is_enabled(nullptr),
          profiler_begin_query(nullptr),
          profiler_end_query(nullptr),
          profiler_record_node(nullptr),
          profiler_begin_gpu_span(nullptr),
          profiler_end_gpu_span(nullptr),
          profiler_get_nodes(nullptr),
          profiler_destroy(nullptr),
          gather_nested_column(nullptr),
          free_nested_column(nullptr),
          nested_encode_sort_key(nullptr),
          hash_nested_column(nullptr),
          cancel_token_create(nullptr),
          cancel_token_trigger(nullptr),
          cancel_token_is_cancelled(nullptr),
          cancel_token_device_flag(nullptr),
          cancel_token_bind_thread(nullptr),
          cancel_token_destroy(nullptr),
          runtime_set_disable_specializations_thread(nullptr),
          runtime_get_disable_specializations_thread(nullptr),
          admission_acquire(nullptr),
          admission_release(nullptr),
          admission_stats(nullptr),
          morsel_plan_compute(nullptr),
          stream_ring_create(nullptr),
          stream_ring_get_stream(nullptr),
          stream_ring_record_and_wait(nullptr),
          stream_ring_sync_all(nullptr),
          stream_ring_destroy(nullptr),
          memcpy_d2h_pinned_batch(nullptr),
          gpu_scheduler_probe(nullptr),
          gpu_scheduler_create(nullptr),
          gpu_scheduler_destroy(nullptr),
          gpu_scheduler_exec_scan_agg(nullptr),
          gpu_scheduler_exec_sip_probe(nullptr),
          gpu_scheduler_exec_spill_agg(nullptr),
          gpu_scheduler_stats(nullptr),
          gpu_scheduler_exec_stage(nullptr),
          device_wrap_host_uma(nullptr),
          storage_begin_rg_ingest(nullptr),
          storage_publish_rg_chunk(nullptr),
          storage_commit_rg_ingest(nullptr) {}

    bool HasDeviceMemoryApi() const {
        return library_loaded && device_alloc != nullptr && device_free != nullptr &&
               memcpy_h2d != nullptr && memcpy_d2h != nullptr && device_memset != nullptr &&
               device_sync != nullptr;
    }

    bool HasCorePrimitives() const {
        return HasDeviceMemoryApi() && gather != nullptr && select_nonzero != nullptr &&
               prefix_sum != nullptr && radix_sort != nullptr && merge_sort != nullptr &&
               rle_unique != nullptr && binary_search != nullptr &&
               repeat_interleave != nullptr && reduce_by_key != nullptr &&
               histogram_scatter != nullptr && elementwise_where != nullptr;
    }

    bool HasGpuCodecApi() const {
        return library_loaded && gpu_codec_probe != nullptr && gpu_decompress_batch != nullptr;
    }

    bool HasMemoryArbitratorApi() const {
        return library_loaded && mem_begin_query != nullptr && mem_end_query != nullptr &&
               mem_alloc_for_query != nullptr && mem_free_for_query != nullptr &&
               mem_arbitrator_stats != nullptr && mem_set_budget != nullptr &&
               mem_reclaim != nullptr;
    }

    bool HasHostSpillApi() const {
        return library_loaded && host_spill_out != nullptr && host_spill_in != nullptr &&
               host_spill_release != nullptr;
    }

    bool HasProfilerApi() const {
        return library_loaded && profiler_set_enabled != nullptr &&
               profiler_is_enabled != nullptr && profiler_begin_query != nullptr &&
               profiler_end_query != nullptr && profiler_record_node != nullptr &&
               profiler_begin_gpu_span != nullptr && profiler_end_gpu_span != nullptr &&
               profiler_get_nodes != nullptr && profiler_destroy != nullptr;
    }

    bool HasNestedPrimitivesApi() const {
        return library_loaded && gather_nested_column != nullptr &&
               free_nested_column != nullptr && nested_encode_sort_key != nullptr &&
               hash_nested_column != nullptr;
    }

    bool HasCancelTokenApi() const {
        return library_loaded && cancel_token_create != nullptr &&
               cancel_token_trigger != nullptr && cancel_token_is_cancelled != nullptr &&
               cancel_token_device_flag != nullptr && cancel_token_bind_thread != nullptr &&
               cancel_token_destroy != nullptr;
    }

    bool HasAdmissionApi() const {
        return library_loaded && admission_acquire != nullptr &&
               admission_release != nullptr && admission_stats != nullptr;
    }

    bool HasMorselPipelineApi() const {
        return library_loaded && morsel_plan_compute != nullptr &&
               stream_ring_create != nullptr && stream_ring_get_stream != nullptr &&
               stream_ring_record_and_wait != nullptr && stream_ring_sync_all != nullptr &&
               stream_ring_destroy != nullptr;
    }

    bool HasPinnedD2HBatchApi() const {
        return library_loaded && memcpy_d2h_pinned_batch != nullptr;
    }

    bool HasGpuSchedulerApi() const {
        return library_loaded && gpu_scheduler_probe != nullptr &&
               gpu_scheduler_create != nullptr && gpu_scheduler_destroy != nullptr &&
               gpu_scheduler_exec_scan_agg != nullptr &&
               gpu_scheduler_exec_sip_probe != nullptr &&
               gpu_scheduler_exec_spill_agg != nullptr &&
               gpu_scheduler_stats != nullptr;
    }

    bool HasGpuSchedulerStageApi() const {
        return HasGpuSchedulerApi() && gpu_scheduler_exec_stage != nullptr;
    }

    bool HasDeviceWrapHostUmaApi() const {
        return library_loaded && device_wrap_host_uma != nullptr;
    }

    bool HasStorageRgIngestApi() const {
        return library_loaded && storage_begin_rg_ingest != nullptr &&
               storage_publish_rg_chunk != nullptr &&
               storage_commit_rg_ingest != nullptr;
    }
};

// Lock-free atomic check: true iff libtenzza_engine was already loaded via this loader.
// NEVER triggers dlopen.
bool IsPrimitivesEngineLoadedNow();

// Lock-free non-loading availability probe for GPU-Based Scheduler:
// returns false immediately when !IsPrimitivesEngineLoadedNow() without EVER triggering
// dlopen or GPU driver init; caches the probe result once the primitives engine is loaded.
bool IsGpuSchedulerAvailableNow();

// Non-loading thread-local check for tenzza_runtime_get_disable_specializations_thread().
// Uses the cached PrimitivesApiTable fast path when already loaded; otherwise delegates to
// ResolveEngineSymbolIfLoaded() (observer-safe RTLD_NOLOAD in sidecar mode or cold-safe
// static lookup in embedded mode; never loads or initializes GPU).
bool IsNativeDisableSpecializationsThreadActive();

// Tier-oriented wrapper over IsNativeDisableSpecializationsThreadActive() for callers
// outside the C ABI bridge (zero SC-07 tier-flag tokens in callers).
inline bool IsNativeTier1BaseThreadActive() {
    return IsNativeDisableSpecializationsThreadActive();
}

// RAII scope synchronizing the native C ABI thread-local Tier1Base policy.
struct ScopedNativeTier1Policy {
    decltype(&tenzza_runtime_set_disable_specializations_thread) set_fn;
    uint32_t prev;
    bool active;
    bool effective_tier1;

    ScopedNativeTier1Policy(const PrimitivesApiTable &api, bool requested_tier1)
        : set_fn(api.runtime_set_disable_specializations_thread),
          prev(0u),
          active(false),
          effective_tier1(requested_tier1) {
        if (api.runtime_get_disable_specializations_thread != nullptr) {
            prev = api.runtime_get_disable_specializations_thread();
            effective_tier1 = requested_tier1 || (prev != 0u);
            if (effective_tier1 && prev == 0u && set_fn != nullptr) {
                prev = set_fn(1u);
                active = true;
            }
        } else if (set_fn != nullptr) {
            prev = set_fn(1u);
            effective_tier1 = requested_tier1 || (prev != 0u);
            if (effective_tier1) {
                active = (prev == 0u);
            } else {
                (void)set_fn(0u);
            }
        }
    }
    ~ScopedNativeTier1Policy() {
        if (active && set_fn != nullptr) {
            (void)set_fn(prev);
        }
    }
    ScopedNativeTier1Policy(const ScopedNativeTier1Policy &) = delete;
    ScopedNativeTier1Policy &operator=(const ScopedNativeTier1Policy &) = delete;
};

// Lazily resolves primitives, device helpers, and GPU codec symbols from libtenzza_engine.{so,dylib}.
const PrimitivesApiTable &GetPrimitivesApi();

// Zero-ABI-overhead D2D byte copy via TENZZA_EW_CAT (hipMemcpyAsync D2D on CUDA/ROCm, portable on Metal).
inline int32_t DeviceMemcpyD2D(const PrimitivesApiTable &papi, void *dst, const void *src,
                               uint64_t bytes, int32_t device_id) {
    if (bytes == 0ULL) return TENZZA_PRIM_OK;
    if (!papi.library_loaded || papi.elementwise_where == nullptr || dst == nullptr ||
        src == nullptr) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    int32_t dt = TENZZA_DTYPE_U8;
    uint64_t count = bytes;
    if ((bytes & 7ULL) == 0ULL) {
        dt = TENZZA_DTYPE_U64;
        count = bytes >> 3u;
    } else if ((bytes & 3ULL) == 0ULL) {
        dt = TENZZA_DTYPE_U32;
        count = bytes >> 2u;
    }
    TenzzaColumnView lhs;
    TenzzaColumnView rhs;
    TenzzaColumnView out;
    std::memset(&lhs, 0, sizeof(lhs));
    std::memset(&rhs, 0, sizeof(rhs));
    std::memset(&out, 0, sizeof(out));
    lhs.d_data = const_cast<void *>(src);
    lhs.row_count = count;
    lhs.dtype = dt;
    lhs.storage_kind = TENZZA_STORAGE_FLAT;
    rhs.d_data = nullptr;
    rhs.row_count = 0ULL;
    rhs.dtype = dt;
    rhs.storage_kind = TENZZA_STORAGE_FLAT;
    out.d_data = dst;
    out.row_count = count;
    out.dtype = dt;
    out.storage_kind = TENZZA_STORAGE_FLAT;
    return papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lhs, &rhs, 0LL, 0LL, &out, device_id);
}

// Resets and re-probes the lazy dlsym cache (for unit tests).
void ReloadPrimitivesApiForTesting();

} // namespace tenzza
} // namespace duckdb
