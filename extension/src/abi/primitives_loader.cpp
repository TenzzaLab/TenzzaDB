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
    g_primitives_engine_loaded.store(true, std::memory_order_release);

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
#endif
}

} // namespace

bool IsPrimitivesEngineLoadedNow() {
    return g_primitives_engine_loaded.load(std::memory_order_acquire);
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
