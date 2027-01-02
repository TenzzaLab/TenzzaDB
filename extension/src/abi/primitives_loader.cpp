// SPDX-License-Identifier: Apache-2.0
// Lazy runtime bridge for native GPU primitives, device helpers, and batched GPU
// block codecs via the central engine_loader manager (strict -std=c++11).

#include "abi/primitives_loader.hpp"
#include "abi/engine_loader.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace duckdb {
namespace tenzza {

namespace {

std::atomic<bool> g_primitives_engine_loaded(false);
// -1 = unprobed, 0 = unavailable, 1 = available.
std::atomic<int> g_gpu_scheduler_available_cache(-1);

void ResetFailedPrimitivesLoader();

struct PrimitivesLoaderState {
    std::mutex mu;
    bool initialized;
    PrimitivesApiTable table;

    PrimitivesLoaderState() : initialized(false) {
        RegisterEngineLoaderResetCallback(&ResetFailedPrimitivesLoader);
    }
};

PrimitivesLoaderState &GetPrimitivesLoaderState() {
    static PrimitivesLoaderState state;
    return state;
}

void ResetFailedPrimitivesLoader() {
    PrimitivesLoaderState &state = GetPrimitivesLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.table.library_loaded) {
        state.initialized = false;
        g_primitives_engine_loaded.store(false, std::memory_order_release);
        g_gpu_scheduler_available_cache.store(-1, std::memory_order_release);
    } else if (g_gpu_scheduler_available_cache.load(std::memory_order_acquire) == 0) {
        g_gpu_scheduler_available_cache.store(-1, std::memory_order_release);
    }
}

void LoadPrimitivesApiLocked(PrimitivesLoaderState &state) {
    state.initialized = true;

    TenzzaPrimAbiVersionFn abi_fn =
        ResolveEngineSymbol<TenzzaPrimAbiVersionFn>("tenzza_prim_abi_version");
    if (abi_fn == nullptr) {
        g_primitives_engine_loaded.store(false, std::memory_order_release);
        g_gpu_scheduler_available_cache.store(-1, std::memory_order_release);
        return;
    }

    PrimitivesApiTable tmp;
    tmp.library_loaded = true;
    tmp.library_path = GetLoadedEngineLibraryPath();
    tmp.abi_version_fn = abi_fn;
    tmp.abi_version = abi_fn();

    tmp.gather = ResolveEngineSymbol<TenzzaPrimGatherFn>("tenzza_prim_gather");
    tmp.select_nonzero =
        ResolveEngineSymbol<TenzzaPrimSelectNonzeroFn>("tenzza_prim_select_nonzero");
    tmp.prefix_sum = ResolveEngineSymbol<TenzzaPrimPrefixSumFn>("tenzza_prim_prefix_sum");
    tmp.radix_sort = ResolveEngineSymbol<TenzzaPrimRadixSortFn>("tenzza_prim_radix_sort");
    tmp.merge_sort = ResolveEngineSymbol<TenzzaPrimMergeSortFn>("tenzza_prim_merge_sort");
    tmp.rle_unique = ResolveEngineSymbol<TenzzaPrimRleUniqueFn>("tenzza_prim_rle_unique");
    tmp.binary_search = ResolveEngineSymbol<TenzzaPrimBinarySearchFn>("tenzza_prim_binary_search");
    tmp.repeat_interleave =
        ResolveEngineSymbol<TenzzaPrimRepeatInterleaveFn>("tenzza_prim_repeat_interleave");
    tmp.reduce_by_key = ResolveEngineSymbol<TenzzaPrimReduceByKeyFn>("tenzza_prim_reduce_by_key");
    tmp.histogram_scatter =
        ResolveEngineSymbol<TenzzaPrimHistogramScatterFn>("tenzza_prim_histogram_scatter");
    tmp.elementwise_where =
        ResolveEngineSymbol<TenzzaPrimElementwiseWhereFn>("tenzza_prim_elementwise_where");

    tmp.device_alloc = ResolveEngineSymbol<TenzzaDeviceAllocFn>("tenzza_device_alloc");
    tmp.device_free = ResolveEngineSymbol<TenzzaDeviceFreeFn>("tenzza_device_free");
    tmp.memcpy_h2d = ResolveEngineSymbol<TenzzaMemcpyH2DFn>("tenzza_memcpy_h2d");
    tmp.memcpy_d2h = ResolveEngineSymbol<TenzzaMemcpyD2HFn>("tenzza_memcpy_d2h");
    tmp.memcpy_d2h_batch =
        ResolveEngineSymbol<decltype(tmp.memcpy_d2h_batch)>("tenzza_memcpy_d2h_batch");
    tmp.device_memset = ResolveEngineSymbol<TenzzaDeviceMemsetFn>("tenzza_device_memset");
    tmp.device_sync = ResolveEngineSymbol<TenzzaDeviceSyncFn>("tenzza_device_sync");
    tmp.device_vram_stats =
        ResolveEngineSymbol<TenzzaDeviceVramStatsFn>("tenzza_device_vram_stats");
    tmp.fill_spans_u32 =
        ResolveEngineSymbol<TenzzaPrimFillSpansU32Fn>("tenzza_prim_fill_spans_u32");
    tmp.pack_bool_to_bitmask =
        ResolveEngineSymbol<TenzzaPrimPackBoolToBitmaskFn>("tenzza_prim_pack_bool_to_bitmask");
    tmp.compose_row_ids =
        ResolveEngineSymbol<TenzzaPrimComposeRowIdsFn>("tenzza_prim_compose_row_ids");
    tmp.acquire_base128 =
        ResolveEngineSymbol<decltype(tmp.acquire_base128)>("tenzza_base128_acquire");
    tmp.retire_base128 =
        ResolveEngineSymbol<decltype(tmp.retire_base128)>("tenzza_base128_retire");

    tmp.gpu_codec_probe = ResolveEngineSymbol<TenzzaCodecProbeFn>("tenzza_codec_probe");
    tmp.gpu_decompress_batch =
        ResolveEngineSymbol<TenzzaCodecDecompressBatchFn>("tenzza_codec_decompress_batch");

    // M2 Unified MemoryArbitrator & HostSpillManager (10 symbols)
    tmp.mem_begin_query =
        ResolveEngineSymbol<decltype(tmp.mem_begin_query)>("tenzza_mem_begin_query");
    tmp.mem_end_query = ResolveEngineSymbol<decltype(tmp.mem_end_query)>("tenzza_mem_end_query");
    tmp.mem_alloc_for_query =
        ResolveEngineSymbol<decltype(tmp.mem_alloc_for_query)>("tenzza_mem_alloc_for_query");
    tmp.mem_free_for_query =
        ResolveEngineSymbol<decltype(tmp.mem_free_for_query)>("tenzza_mem_free_for_query");
    tmp.mem_arbitrator_stats =
        ResolveEngineSymbol<decltype(tmp.mem_arbitrator_stats)>("tenzza_mem_arbitrator_stats");
    tmp.mem_set_budget =
        ResolveEngineSymbol<decltype(tmp.mem_set_budget)>("tenzza_mem_set_budget");
    tmp.mem_reclaim = ResolveEngineSymbol<decltype(tmp.mem_reclaim)>("tenzza_mem_reclaim");
    tmp.host_spill_out =
        ResolveEngineSymbol<decltype(tmp.host_spill_out)>("tenzza_host_spill_out");
    tmp.host_spill_in = ResolveEngineSymbol<decltype(tmp.host_spill_in)>("tenzza_host_spill_in");
    tmp.host_spill_release =
        ResolveEngineSymbol<decltype(tmp.host_spill_release)>("tenzza_host_spill_release");

    // M2 Zero-Overhead-When-Off GpuProfiler (9 symbols)
    tmp.profiler_set_enabled =
        ResolveEngineSymbol<decltype(tmp.profiler_set_enabled)>("tenzza_profiler_set_enabled");
    tmp.profiler_is_enabled =
        ResolveEngineSymbol<decltype(tmp.profiler_is_enabled)>("tenzza_profiler_is_enabled");
    tmp.profiler_begin_query =
        ResolveEngineSymbol<decltype(tmp.profiler_begin_query)>("tenzza_profiler_begin_query");
    tmp.profiler_end_query =
        ResolveEngineSymbol<decltype(tmp.profiler_end_query)>("tenzza_profiler_end_query");
    tmp.profiler_record_node =
        ResolveEngineSymbol<decltype(tmp.profiler_record_node)>("tenzza_profiler_record_node");
    tmp.profiler_begin_gpu_span = ResolveEngineSymbol<decltype(tmp.profiler_begin_gpu_span)>(
        "tenzza_profiler_begin_gpu_span");
    tmp.profiler_end_gpu_span =
        ResolveEngineSymbol<decltype(tmp.profiler_end_gpu_span)>("tenzza_profiler_end_gpu_span");
    tmp.profiler_get_nodes =
        ResolveEngineSymbol<decltype(tmp.profiler_get_nodes)>("tenzza_profiler_get_nodes");
    tmp.profiler_destroy =
        ResolveEngineSymbol<decltype(tmp.profiler_destroy)>("tenzza_profiler_destroy");

    // M2 Native Arrow-Style Nested Column Primitives (4 symbols)
    tmp.gather_nested_column = ResolveEngineSymbol<decltype(tmp.gather_nested_column)>(
        "tenzza_prim_gather_nested_column");
    tmp.free_nested_column =
        ResolveEngineSymbol<decltype(tmp.free_nested_column)>("tenzza_prim_free_nested_column");
    tmp.nested_encode_sort_key = ResolveEngineSymbol<decltype(tmp.nested_encode_sort_key)>(
        "tenzza_prim_nested_encode_sort_key");
    tmp.hash_nested_column =
        ResolveEngineSymbol<decltype(tmp.hash_nested_column)>("tenzza_prim_hash_nested_column");

    // M3 Cooperative CancellationToken (6 symbols)
    tmp.cancel_token_create =
        ResolveEngineSymbol<decltype(tmp.cancel_token_create)>("tenzza_cancel_token_create");
    tmp.cancel_token_trigger =
        ResolveEngineSymbol<decltype(tmp.cancel_token_trigger)>("tenzza_cancel_token_trigger");
    tmp.cancel_token_is_cancelled = ResolveEngineSymbol<decltype(tmp.cancel_token_is_cancelled)>(
        "tenzza_cancel_token_is_cancelled");
    tmp.cancel_token_device_flag = ResolveEngineSymbol<decltype(tmp.cancel_token_device_flag)>(
        "tenzza_cancel_token_device_flag");
    tmp.cancel_token_bind_thread = ResolveEngineSymbol<decltype(tmp.cancel_token_bind_thread)>(
        "tenzza_cancel_token_bind_thread");
    tmp.cancel_token_destroy =
        ResolveEngineSymbol<decltype(tmp.cancel_token_destroy)>("tenzza_cancel_token_destroy");

    // Runtime native specialization policy (2 optional symbols)
    tmp.runtime_set_disable_specializations_thread =
        ResolveEngineSymbol<decltype(tmp.runtime_set_disable_specializations_thread)>(
            "tenzza_runtime_set_disable_specializations_thread");
    tmp.runtime_get_disable_specializations_thread =
        ResolveEngineSymbol<decltype(tmp.runtime_get_disable_specializations_thread)>(
            "tenzza_runtime_get_disable_specializations_thread");

    // M3 VRAM-Aware GpuAdmissionGate (3 symbols)
    tmp.admission_acquire =
        ResolveEngineSymbol<decltype(tmp.admission_acquire)>("tenzza_admission_acquire");
    tmp.admission_release =
        ResolveEngineSymbol<decltype(tmp.admission_release)>("tenzza_admission_release");
    tmp.admission_stats =
        ResolveEngineSymbol<decltype(tmp.admission_stats)>("tenzza_admission_stats");

    // M3 MorselPipeline & Multi-Stream StreamRing (6 symbols)
    tmp.morsel_plan_compute =
        ResolveEngineSymbol<decltype(tmp.morsel_plan_compute)>("tenzza_morsel_plan_compute");
    tmp.stream_ring_create =
        ResolveEngineSymbol<decltype(tmp.stream_ring_create)>("tenzza_stream_ring_create");
    tmp.stream_ring_get_stream = ResolveEngineSymbol<decltype(tmp.stream_ring_get_stream)>(
        "tenzza_stream_ring_get_stream");
    tmp.stream_ring_record_and_wait =
        ResolveEngineSymbol<decltype(tmp.stream_ring_record_and_wait)>(
            "tenzza_stream_ring_record_and_wait");
    tmp.stream_ring_sync_all =
        ResolveEngineSymbol<decltype(tmp.stream_ring_sync_all)>("tenzza_stream_ring_sync_all");
    tmp.stream_ring_destroy =
        ResolveEngineSymbol<decltype(tmp.stream_ring_destroy)>("tenzza_stream_ring_destroy");

    // M3 Fast Pinned D2H Batch Transfer (1 symbol)
    tmp.memcpy_d2h_pinned_batch = ResolveEngineSymbol<decltype(tmp.memcpy_d2h_pinned_batch)>(
        "tenzza_memcpy_d2h_pinned_batch");

    // GPU-Based Scheduler (8 symbols)
    tmp.gpu_scheduler_probe =
        ResolveEngineSymbol<decltype(tmp.gpu_scheduler_probe)>("tenzza_gpu_scheduler_probe");
    tmp.gpu_scheduler_create =
        ResolveEngineSymbol<decltype(tmp.gpu_scheduler_create)>("tenzza_gpu_scheduler_create");
    tmp.gpu_scheduler_destroy =
        ResolveEngineSymbol<decltype(tmp.gpu_scheduler_destroy)>("tenzza_gpu_scheduler_destroy");
    tmp.gpu_scheduler_exec_scan_agg =
        ResolveEngineSymbol<decltype(tmp.gpu_scheduler_exec_scan_agg)>(
            "tenzza_gpu_scheduler_exec_scan_agg");
    tmp.gpu_scheduler_exec_sip_probe =
        ResolveEngineSymbol<decltype(tmp.gpu_scheduler_exec_sip_probe)>(
            "tenzza_gpu_scheduler_exec_sip_probe");
    tmp.gpu_scheduler_exec_spill_agg =
        ResolveEngineSymbol<decltype(tmp.gpu_scheduler_exec_spill_agg)>(
            "tenzza_gpu_scheduler_exec_spill_agg");
    tmp.gpu_scheduler_stats =
        ResolveEngineSymbol<decltype(tmp.gpu_scheduler_stats)>("tenzza_gpu_scheduler_stats");
    tmp.gpu_scheduler_exec_stage =
        ResolveEngineSymbol<decltype(tmp.gpu_scheduler_exec_stage)>(
            "tenzza_gpu_scheduler_exec_stage");

    // UMA Zero-Copy Host Wrapping (1 symbol)
    tmp.device_wrap_host_uma =
        ResolveEngineSymbol<decltype(tmp.device_wrap_host_uma)>("tenzza_device_wrap_host_uma");

    // Stream-While-Populate RG Ingestion (3 symbols)
    tmp.storage_begin_rg_ingest = ResolveEngineSymbol<decltype(tmp.storage_begin_rg_ingest)>(
        "tenzza_storage_begin_rg_ingest");
    tmp.storage_publish_rg_chunk = ResolveEngineSymbol<decltype(tmp.storage_publish_rg_chunk)>(
        "tenzza_storage_publish_rg_chunk");
    tmp.storage_commit_rg_ingest = ResolveEngineSymbol<decltype(tmp.storage_commit_rg_ingest)>(
        "tenzza_storage_commit_rg_ingest");

    state.table = tmp;
    g_gpu_scheduler_available_cache.store(-1, std::memory_order_release);
    g_primitives_engine_loaded.store(true, std::memory_order_release);
}

} // namespace

bool IsPrimitivesEngineLoadedNow() {
    return g_primitives_engine_loaded.load(std::memory_order_acquire);
}

bool IsGpuSchedulerAvailableNow() {
    if (!IsPrimitivesEngineLoadedNow()) {
        return false;
    }
    const int cached = g_gpu_scheduler_available_cache.load(std::memory_order_acquire);
    if (cached >= 0) {
        return cached != 0;
    }
    const PrimitivesApiTable &api = GetPrimitivesApi();
    bool avail = false;
    if (api.HasGpuSchedulerApi()) {
        TenzzaGpuSchedulerCaps caps;
        std::memset(&caps, 0, sizeof(caps));
        if (api.gpu_scheduler_probe(0, &caps) == TENZZA_PRIM_OK && caps.available != 0u) {
            avail = true;
        }
    }
    g_gpu_scheduler_available_cache.store(avail ? 1 : 0, std::memory_order_release);
    return avail;
}

bool IsNativeDisableSpecializationsThreadActive() {
    if (IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &api = GetPrimitivesApi();
        if (api.runtime_get_disable_specializations_thread != nullptr) {
            return api.runtime_get_disable_specializations_thread() != 0u;
        }
        return false;
    }
    typedef decltype(&tenzza_runtime_get_disable_specializations_thread) GetDisableSpecFn;
    GetDisableSpecFn fn = ResolveEngineSymbolIfLoaded<GetDisableSpecFn>(
        "tenzza_runtime_get_disable_specializations_thread");
    return (fn != nullptr) ? (fn() != 0u) : false;
}

const PrimitivesApiTable &GetPrimitivesApi() {
    static const PrimitivesApiTable kEmptyTable;
    PrimitivesLoaderState &state = GetPrimitivesLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadPrimitivesApiLocked(state);
    }
    return state.table.library_loaded ? state.table : kEmptyTable;
}

void ReloadPrimitivesApiForTesting() {
    ReloadEngineLoaderForTesting();
    PrimitivesLoaderState &state = GetPrimitivesLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    state.initialized = false;
    state.table = PrimitivesApiTable();
    g_primitives_engine_loaded.store(false, std::memory_order_release);
    g_gpu_scheduler_available_cache.store(-1, std::memory_order_release);
    LoadPrimitivesApiLocked(state);
}

} // namespace tenzza
} // namespace duckdb
