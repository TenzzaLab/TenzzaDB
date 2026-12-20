// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym bridge for zero-LibTorch native GPU TCR primitives,
// device buffer management helpers, and batched GPU block decompression codecs
// inside libtqex_rocm_fast.so (strict -std=c++11).

#include "runtime/tcr_primitives_api.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tqex {

namespace {

struct TcrPrimitivesLoaderState {
    std::mutex mu;
    bool initialized;
    void *handle;
    TcrPrimitivesApiTable table;

    TcrPrimitivesLoaderState() : initialized(false), handle(nullptr) {}
};

TcrPrimitivesLoaderState &GetPrimitivesLoaderState() {
    static TcrPrimitivesLoaderState state;
    return state;
}

#if !defined(_WIN32)
bool EndsWithStr(const std::string &str, const std::string &suffix) {
    if (suffix.size() > str.size()) {
        return false;
    }
    return std::memcmp(str.data() + (str.size() - suffix.size()), suffix.data(),
                       suffix.size()) == 0;
}

std::string CurrentModuleDirectory() {
    Dl_info info;
    std::memset(&info, 0, sizeof(info));
    if (!dladdr(reinterpret_cast<const void *>(&GetTcrPrimitivesApi), &info) ||
        info.dli_fname == nullptr) {
        return std::string();
    }
    const std::string path(info.dli_fname);
    const size_t sep = path.find_last_of("/\\");
    return (sep == std::string::npos) ? std::string() : path.substr(0, sep);
}

std::vector<std::string> BuildFastLibraryCandidates() {
    std::vector<std::string> candidates;

    const char *explicit_fast = std::getenv("TQEX_ROCM_FAST_LIBRARY");
    if (explicit_fast != nullptr && explicit_fast[0] != '\0') {
        candidates.push_back(std::string(explicit_fast));
        return candidates;
    }

    const char *libtorch_override = std::getenv("TQEX_LIBTORCH_LIBRARY");
    if (libtorch_override != nullptr && libtorch_override[0] != '\0') {
        const std::string lt(libtorch_override);
        const std::string lt_name("libtqex_libtorch.so");
        if (lt == lt_name || EndsWithStr(lt, "/" + lt_name)) {
            candidates.push_back(lt.substr(0, lt.size() - lt_name.size()) +
                                 "libtqex_rocm_fast.so");
        }
    }

    const std::string mod_dir = CurrentModuleDirectory();
    if (!mod_dir.empty()) {
        candidates.push_back(mod_dir + "/libtqex_rocm_fast.so");
        candidates.push_back(mod_dir + "/../../../../../native/build/libtqex_rocm_fast.so");
        candidates.push_back(mod_dir + "/../../../../native/build/libtqex_rocm_fast.so");
        candidates.push_back(mod_dir + "/../../../native/build/libtqex_rocm_fast.so");
        candidates.push_back(mod_dir + "/../../native/build/libtqex_rocm_fast.so");
    }
    candidates.push_back("native/build/libtqex_rocm_fast.so");
    candidates.push_back("libtqex_rocm_fast.so");
    return candidates;
}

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

void LoadPrimitivesApiLocked(TcrPrimitivesLoaderState &state) {
    state.table = TcrPrimitivesApiTable();
    state.initialized = true;

#if !defined(_WIN32)
    const std::vector<std::string> candidates = BuildFastLibraryCandidates();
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
        ResolveSym<TqexTcrPrimitivesAbiVersionFn>(loaded, "tqex_tcr_primitives_abi_version_v1");
    if (state.table.abi_version_fn != nullptr) {
        state.table.abi_version = state.table.abi_version_fn();
    }

    state.table.gather = ResolveSym<TqexTcrGatherFn>(loaded, "tqex_tcr_gather_v1");
    state.table.select_nonzero =
        ResolveSym<TqexTcrSelectNonzeroFn>(loaded, "tqex_tcr_select_nonzero_v1");
    state.table.prefix_sum = ResolveSym<TqexTcrPrefixSumFn>(loaded, "tqex_tcr_prefix_sum_v1");
    state.table.radix_sort = ResolveSym<TqexTcrRadixSortFn>(loaded, "tqex_tcr_radix_sort_v1");
    state.table.merge_sort = ResolveSym<TqexTcrMergeSortFn>(loaded, "tqex_tcr_merge_sort_v1");
    state.table.rle_unique = ResolveSym<TqexTcrRleUniqueFn>(loaded, "tqex_tcr_rle_unique_v1");
    state.table.binary_search =
        ResolveSym<TqexTcrBinarySearchFn>(loaded, "tqex_tcr_binary_search_v1");
    state.table.repeat_interleave =
        ResolveSym<TqexTcrRepeatInterleaveFn>(loaded, "tqex_tcr_repeat_interleave_v1");
    state.table.reduce_by_key =
        ResolveSym<TqexTcrReduceByKeyFn>(loaded, "tqex_tcr_reduce_by_key_v1");
    state.table.histogram_scatter =
        ResolveSym<TqexTcrHistogramScatterFn>(loaded, "tqex_tcr_histogram_scatter_v1");
    state.table.elementwise_where =
        ResolveSym<TqexTcrElementwiseWhereFn>(loaded, "tqex_tcr_elementwise_where_v1");

    state.table.device_alloc =
        ResolveSym<TqexTcrDeviceAllocFn>(loaded, "tqex_tcr_device_alloc_v1");
    state.table.device_free =
        ResolveSym<TqexTcrDeviceFreeFn>(loaded, "tqex_tcr_device_free_v1");
    state.table.memcpy_h2d = ResolveSym<TqexTcrMemcpyH2DFn>(loaded, "tqex_tcr_memcpy_h2d_v1");
    state.table.memcpy_d2h = ResolveSym<TqexTcrMemcpyD2HFn>(loaded, "tqex_tcr_memcpy_d2h_v1");
    state.table.memcpy_d2h_batch = ResolveSym<decltype(state.table.memcpy_d2h_batch)>(
        loaded, "tqex_tcr_memcpy_d2h_batch_v1");
    state.table.device_memset =
        ResolveSym<TqexTcrDeviceMemsetFn>(loaded, "tqex_tcr_device_memset_v1");
    state.table.device_sync = ResolveSym<TqexTcrDeviceSyncFn>(loaded, "tqex_tcr_device_sync_v1");
    state.table.device_vram_stats =
        ResolveSym<TqexTcrDeviceVramStatsFn>(loaded, "tqex_tcr_device_vram_stats_v1");
    state.table.fill_spans_u32 =
        ResolveSym<TqexTcrFillSpansU32Fn>(loaded, "tqex_tcr_fill_spans_u32_v1");
    state.table.pack_bool_to_bitmask =
        ResolveSym<TqexTcrPackBoolToBitmaskFn>(loaded, "tqex_tcr_pack_bool_to_bitmask_v1");
    state.table.compose_row_ids_v1 =
        ResolveSym<TqexTcrComposeRowIdsFn>(loaded, "tqex_tcr_compose_row_ids_v1");
    state.table.acquire_base128 = ResolveSym<decltype(state.table.acquire_base128)>(
        loaded, "tqex_tcr_acquire_base128_v1");
    state.table.retire_base128 = ResolveSym<decltype(state.table.retire_base128)>(
        loaded, "tqex_tcr_retire_base128_v1");

    state.table.gpu_codec_probe =
        ResolveSym<TqexGpuCodecProbeFn>(loaded, "tqex_gpu_codec_probe_v1");
    state.table.gpu_decompress_batch =
        ResolveSym<TqexGpuDecompressBatchFn>(loaded, "tqex_gpu_decompress_batch_v1");
#endif
}

} // namespace

const TcrPrimitivesApiTable &GetTcrPrimitivesApi() {
    TcrPrimitivesLoaderState &state = GetPrimitivesLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadPrimitivesApiLocked(state);
    }
    return state.table;
}

void ReloadTcrPrimitivesApiForTesting() {
    TcrPrimitivesLoaderState &state = GetPrimitivesLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    state.initialized = false;
    state.table = TcrPrimitivesApiTable();
    LoadPrimitivesApiLocked(state);
}

} // namespace tqex
} // namespace duckdb
