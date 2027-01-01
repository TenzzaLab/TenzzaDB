// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym bridge for native GPU primitives, device helpers, and
// batched GPU block codecs inside libtenzza_engine.{so,dylib} (strict -std=c++11).

#include "abi/primitives_loader.hpp"
#include "abi/engine_loader.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

std::atomic<bool> g_primitives_engine_loaded(false);
// -1 = unprobed, 0 = unavailable, 1 = available.
std::atomic<int> g_gpu_scheduler_available_cache(-1);

struct PrimitivesLoaderState {
    std::mutex mu;
    bool initialized;
    void *handle;
    PrimitivesApiTable table;

    PrimitivesLoaderState() : initialized(false), handle(nullptr) {}
};

PrimitivesLoaderState &GetPrimitivesLoaderState() {
    static PrimitivesLoaderState state;
    return state;
}

#if !defined(_WIN32)
template <typename FnPtr>
FnPtr ResolveSym(void *handle, const char *name) {
    if (handle == nullptr || name == nullptr) {
        return nullptr;
    }
    void *raw = dlsym(handle, name);
    FnPtr out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}
#endif

void LoadPrimitivesApiLocked(PrimitivesLoaderState &state) {
    state.table = PrimitivesApiTable();
    state.initialized = true;
    g_primitives_engine_loaded.store(false, std::memory_order_release);
    g_gpu_scheduler_available_cache.store(-1, std::memory_order_release);

#if !defined(_WIN32)
    const std::vector<std::string> candidates = BuildEngineLibraryCandidates(
        reinterpret_cast<const void *>(&GetPrimitivesApi), true);
    void *loaded = nullptr;
    std::string loaded_path;
    for (size_t i = 0; i < candidates.size(); ++i) {
        void *h = dlopen(candidates[i].c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            loaded = h;
            loaded_path = candidates[i];
            break;
        }
    }
    if (loaded == nullptr) {
        return;
    }

    state.handle = loaded;
    state.table.library_loaded = true;
    state.table.library_path = loaded_path;

    state.table.abi_version_fn =
        ResolveSym<TenzzaPrimAbiVersionFn>(loaded, "tenzza_prim_abi_version");
    if (state.table.abi_version_fn != nullptr) {
        state.table.abi_version = state.table.abi_version_fn();
    }

    state.table.gather = ResolveSym<TenzzaPrimGatherFn>(loaded, "tenzza_prim_gather");
    state.table.select_nonzero =
        ResolveSym<TenzzaPrimSelectNonzeroFn>(loaded, "tenzza_prim_select_nonzero");
    state.table.prefix_sum = ResolveSym<TenzzaPrimPrefixSumFn>(loaded, "tenzza_prim_prefix_sum");
    state.table.radix_sort = ResolveSym<TenzzaPrimRadixSortFn>(loaded, "tenzza_prim_radix_sort");
    state.table.merge_sort = ResolveSym<TenzzaPrimMergeSortFn>(loaded, "tenzza_prim_merge_sort");
    state.table.rle_unique = ResolveSym<TenzzaPrimRleUniqueFn>(loaded, "tenzza_prim_rle_unique");
    state.table.binary_search =
        ResolveSym<TenzzaPrimBinarySearchFn>(loaded, "tenzza_prim_binary_search");
    state.table.repeat_interleave =
        ResolveSym<TenzzaPrimRepeatInterleaveFn>(loaded, "tenzza_prim_repeat_interleave");
    state.table.reduce_by_key =
        ResolveSym<TenzzaPrimReduceByKeyFn>(loaded, "tenzza_prim_reduce_by_key");
    state.table.histogram_scatter =
        ResolveSym<TenzzaPrimHistogramScatterFn>(loaded, "tenzza_prim_histogram_scatter");
    state.table.elementwise_where =
        ResolveSym<TenzzaPrimElementwiseWhereFn>(loaded, "tenzza_prim_elementwise_where");

    state.table.device_alloc =
        ResolveSym<TenzzaDeviceAllocFn>(loaded, "tenzza_device_alloc");
    state.table.device_free =
        ResolveSym<TenzzaDeviceFreeFn>(loaded, "tenzza_device_free");
    state.table.memcpy_h2d = ResolveSym<TenzzaMemcpyH2DFn>(loaded, "tenzza_memcpy_h2d");
    state.table.memcpy_d2h = ResolveSym<TenzzaMemcpyD2HFn>(loaded, "tenzza_memcpy_d2h");
    state.table.memcpy_d2h_batch = ResolveSym<decltype(state.table.memcpy_d2h_batch)>(
        loaded, "tenzza_memcpy_d2h_batch");
    state.table.device_memset =
        ResolveSym<TenzzaDeviceMemsetFn>(loaded, "tenzza_device_memset");
    state.table.device_sync = ResolveSym<TenzzaDeviceSyncFn>(loaded, "tenzza_device_sync");
    state.table.device_vram_stats =
        ResolveSym<TenzzaDeviceVramStatsFn>(loaded, "tenzza_device_vram_stats");
    state.table.fill_spans_u32 =
        ResolveSym<TenzzaPrimFillSpansU32Fn>(loaded, "tenzza_prim_fill_spans_u32");
    state.table.pack_bool_to_bitmask =
        ResolveSym<TenzzaPrimPackBoolToBitmaskFn>(loaded, "tenzza_prim_pack_bool_to_bitmask");
    state.table.compose_row_ids =
        ResolveSym<TenzzaPrimComposeRowIdsFn>(loaded, "tenzza_prim_compose_row_ids");
    state.table.acquire_base128 = ResolveSym<decltype(state.table.acquire_base128)>(
        loaded, "tenzza_base128_acquire");
    state.table.retire_base128 = ResolveSym<decltype(state.table.retire_base128)>(
        loaded, "tenzza_base128_retire");

    state.table.gpu_codec_probe =
        ResolveSym<TenzzaCodecProbeFn>(loaded, "tenzza_codec_probe");
    state.table.gpu_decompress_batch =
        ResolveSym<TenzzaCodecDecompressBatchFn>(loaded, "tenzza_codec_decompress_batch");

    // M2 Unified MemoryArbitrator & HostSpillManager (10 symbols)
    state.table.mem_begin_query = ResolveSym<decltype(state.table.mem_begin_query)>(
        loaded, "tenzza_mem_begin_query");
    state.table.mem_end_query = ResolveSym<decltype(state.table.mem_end_query)>(
        loaded, "tenzza_mem_end_query");
    state.table.mem_alloc_for_query = ResolveSym<decltype(state.table.mem_alloc_for_query)>(
        loaded, "tenzza_mem_alloc_for_query");
    state.table.mem_free_for_query = ResolveSym<decltype(state.table.mem_free_for_query)>(
        loaded, "tenzza_mem_free_for_query");
    state.table.mem_arbitrator_stats = ResolveSym<decltype(state.table.mem_arbitrator_stats)>(
        loaded, "tenzza_mem_arbitrator_stats");
    state.table.mem_set_budget = ResolveSym<decltype(state.table.mem_set_budget)>(
        loaded, "tenzza_mem_set_budget");
    state.table.mem_reclaim = ResolveSym<decltype(state.table.mem_reclaim)>(
        loaded, "tenzza_mem_reclaim");
    state.table.host_spill_out = ResolveSym<decltype(state.table.host_spill_out)>(
        loaded, "tenzza_host_spill_out");
    state.table.host_spill_in = ResolveSym<decltype(state.table.host_spill_in)>(
        loaded, "tenzza_host_spill_in");
    state.table.host_spill_release = ResolveSym<decltype(state.table.host_spill_release)>(
        loaded, "tenzza_host_spill_release");

    // M2 Zero-Overhead-When-Off GpuProfiler (9 symbols)
    state.table.profiler_set_enabled = ResolveSym<decltype(state.table.profiler_set_enabled)>(
        loaded, "tenzza_profiler_set_enabled");
    state.table.profiler_is_enabled = ResolveSym<decltype(state.table.profiler_is_enabled)>(
        loaded, "tenzza_profiler_is_enabled");
    state.table.profiler_begin_query = ResolveSym<decltype(state.table.profiler_begin_query)>(
        loaded, "tenzza_profiler_begin_query");
    state.table.profiler_end_query = ResolveSym<decltype(state.table.profiler_end_query)>(
        loaded, "tenzza_profiler_end_query");
    state.table.profiler_record_node = ResolveSym<decltype(state.table.profiler_record_node)>(
        loaded, "tenzza_profiler_record_node");
    state.table.profiler_begin_gpu_span = ResolveSym<decltype(state.table.profiler_begin_gpu_span)>(
        loaded, "tenzza_profiler_begin_gpu_span");
    state.table.profiler_end_gpu_span = ResolveSym<decltype(state.table.profiler_end_gpu_span)>(
        loaded, "tenzza_profiler_end_gpu_span");
    state.table.profiler_get_nodes = ResolveSym<decltype(state.table.profiler_get_nodes)>(
        loaded, "tenzza_profiler_get_nodes");
    state.table.profiler_destroy = ResolveSym<decltype(state.table.profiler_destroy)>(
        loaded, "tenzza_profiler_destroy");

    // M2 Native Arrow-Style Nested Column Primitives (4 symbols)
    state.table.gather_nested_column = ResolveSym<decltype(state.table.gather_nested_column)>(
        loaded, "tenzza_prim_gather_nested_column");
    state.table.free_nested_column = ResolveSym<decltype(state.table.free_nested_column)>(
        loaded, "tenzza_prim_free_nested_column");
    state.table.nested_encode_sort_key = ResolveSym<decltype(state.table.nested_encode_sort_key)>(
        loaded, "tenzza_prim_nested_encode_sort_key");
    state.table.hash_nested_column = ResolveSym<decltype(state.table.hash_nested_column)>(
        loaded, "tenzza_prim_hash_nested_column");

    // M3 Cooperative CancellationToken (6 symbols)
    state.table.cancel_token_create = ResolveSym<decltype(state.table.cancel_token_create)>(
        loaded, "tenzza_cancel_token_create");
    state.table.cancel_token_trigger = ResolveSym<decltype(state.table.cancel_token_trigger)>(
        loaded, "tenzza_cancel_token_trigger");
    state.table.cancel_token_is_cancelled =
        ResolveSym<decltype(state.table.cancel_token_is_cancelled)>(
            loaded, "tenzza_cancel_token_is_cancelled");
    state.table.cancel_token_device_flag =
        ResolveSym<decltype(state.table.cancel_token_device_flag)>(
            loaded, "tenzza_cancel_token_device_flag");
    state.table.cancel_token_bind_thread =
        ResolveSym<decltype(state.table.cancel_token_bind_thread)>(
            loaded, "tenzza_cancel_token_bind_thread");
    state.table.cancel_token_destroy = ResolveSym<decltype(state.table.cancel_token_destroy)>(
        loaded, "tenzza_cancel_token_destroy");

    // Runtime native specialization policy (2 optional symbols)
    state.table.runtime_set_disable_specializations_thread =
        ResolveSym<decltype(state.table.runtime_set_disable_specializations_thread)>(
            loaded, "tenzza_runtime_set_disable_specializations_thread");
    state.table.runtime_get_disable_specializations_thread =
        ResolveSym<decltype(state.table.runtime_get_disable_specializations_thread)>(
            loaded, "tenzza_runtime_get_disable_specializations_thread");

    // M3 VRAM-Aware GpuAdmissionGate (3 symbols)
    state.table.admission_acquire = ResolveSym<decltype(state.table.admission_acquire)>(
        loaded, "tenzza_admission_acquire");
    state.table.admission_release = ResolveSym<decltype(state.table.admission_release)>(
        loaded, "tenzza_admission_release");
    state.table.admission_stats = ResolveSym<decltype(state.table.admission_stats)>(
        loaded, "tenzza_admission_stats");

    // M3 MorselPipeline & Multi-Stream StreamRing (6 symbols)
    state.table.morsel_plan_compute = ResolveSym<decltype(state.table.morsel_plan_compute)>(
        loaded, "tenzza_morsel_plan_compute");
    state.table.stream_ring_create = ResolveSym<decltype(state.table.stream_ring_create)>(
        loaded, "tenzza_stream_ring_create");
    state.table.stream_ring_get_stream = ResolveSym<decltype(state.table.stream_ring_get_stream)>(
        loaded, "tenzza_stream_ring_get_stream");
    state.table.stream_ring_record_and_wait =
        ResolveSym<decltype(state.table.stream_ring_record_and_wait)>(
            loaded, "tenzza_stream_ring_record_and_wait");
    state.table.stream_ring_sync_all = ResolveSym<decltype(state.table.stream_ring_sync_all)>(
        loaded, "tenzza_stream_ring_sync_all");
    state.table.stream_ring_destroy = ResolveSym<decltype(state.table.stream_ring_destroy)>(
        loaded, "tenzza_stream_ring_destroy");

    // M3 Fast Pinned D2H Batch Transfer (1 symbol)
    state.table.memcpy_d2h_pinned_batch =
        ResolveSym<decltype(state.table.memcpy_d2h_pinned_batch)>(
            loaded, "tenzza_memcpy_d2h_pinned_batch");

    // GPU-Based Scheduler (8 symbols)
    state.table.gpu_scheduler_probe = ResolveSym<decltype(state.table.gpu_scheduler_probe)>(
        loaded, "tenzza_gpu_scheduler_probe");
    state.table.gpu_scheduler_create = ResolveSym<decltype(state.table.gpu_scheduler_create)>(
        loaded, "tenzza_gpu_scheduler_create");
    state.table.gpu_scheduler_destroy = ResolveSym<decltype(state.table.gpu_scheduler_destroy)>(
        loaded, "tenzza_gpu_scheduler_destroy");
    state.table.gpu_scheduler_exec_scan_agg =
        ResolveSym<decltype(state.table.gpu_scheduler_exec_scan_agg)>(
            loaded, "tenzza_gpu_scheduler_exec_scan_agg");
    state.table.gpu_scheduler_exec_sip_probe =
        ResolveSym<decltype(state.table.gpu_scheduler_exec_sip_probe)>(
            loaded, "tenzza_gpu_scheduler_exec_sip_probe");
    state.table.gpu_scheduler_exec_spill_agg =
        ResolveSym<decltype(state.table.gpu_scheduler_exec_spill_agg)>(
            loaded, "tenzza_gpu_scheduler_exec_spill_agg");
    state.table.gpu_scheduler_stats = ResolveSym<decltype(state.table.gpu_scheduler_stats)>(
        loaded, "tenzza_gpu_scheduler_stats");
    state.table.gpu_scheduler_exec_stage =
        ResolveSym<decltype(state.table.gpu_scheduler_exec_stage)>(
            loaded, "tenzza_gpu_scheduler_exec_stage");

    // UMA Zero-Copy Host Wrapping (1 symbol)
    state.table.device_wrap_host_uma = ResolveSym<decltype(state.table.device_wrap_host_uma)>(
        loaded, "tenzza_device_wrap_host_uma");

    // Stream-While-Populate RG Ingestion (3 symbols)
    state.table.storage_begin_rg_ingest =
        ResolveSym<decltype(state.table.storage_begin_rg_ingest)>(
            loaded, "tenzza_storage_begin_rg_ingest");
    state.table.storage_publish_rg_chunk =
        ResolveSym<decltype(state.table.storage_publish_rg_chunk)>(
            loaded, "tenzza_storage_publish_rg_chunk");
    state.table.storage_commit_rg_ingest =
        ResolveSym<decltype(state.table.storage_commit_rg_ingest)>(
            loaded, "tenzza_storage_commit_rg_ingest");

    g_primitives_engine_loaded.store(true, std::memory_order_release);
#endif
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
#if !defined(_WIN32)
    typedef decltype(&tenzza_runtime_get_disable_specializations_thread) GetDisableSpecFn;
#ifdef RTLD_NOLOAD
    const std::vector<std::string> candidates = BuildEngineLibraryCandidates(
        reinterpret_cast<const void *>(&GetPrimitivesApi), true);
    for (size_t i = 0; i < candidates.size(); ++i) {
        void *h = dlopen(candidates[i].c_str(), RTLD_LAZY | RTLD_NOLOAD);
        if (h != nullptr) {
            GetDisableSpecFn fn = ResolveSym<GetDisableSpecFn>(
                h, "tenzza_runtime_get_disable_specializations_thread");
            if (fn != nullptr) {
                const uint32_t val = fn();
                dlclose(h);
                return val != 0u;
            }
            dlclose(h);
        }
    }
#endif
    void *raw = dlsym(RTLD_DEFAULT, "tenzza_runtime_get_disable_specializations_thread");
    if (raw != nullptr) {
        GetDisableSpecFn fn = nullptr;
        std::memcpy(&fn, &raw, sizeof(fn));
        if (fn != nullptr) {
            return fn() != 0u;
        }
    }
#endif
    return false;
}

const PrimitivesApiTable &GetPrimitivesApi() {
    PrimitivesLoaderState &state = GetPrimitivesLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadPrimitivesApiLocked(state);
    }
    return state.table;
}

void ReloadPrimitivesApiForTesting() {
    PrimitivesLoaderState &state = GetPrimitivesLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    state.initialized = false;
    state.table = PrimitivesApiTable();
    LoadPrimitivesApiLocked(state);
}

} // namespace tenzza
} // namespace duckdb
