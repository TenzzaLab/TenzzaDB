// SPDX-License-Identifier: Apache-2.0
// Single-instance macro-table dlsym loader for libtqex_rocm_fast.so with explicit
// libtqex_libtorch.so fallback when the fast library is absent (e.g. CPU-only builds).
#include "c_abi_bridge_internal.hpp"

#include "duckdb/common/dl.hpp"
#include "duckdb/common/string_util.hpp"

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>

namespace duckdb {
namespace tqex {

void LoadFastScanApiTable(void *handle, FastScanApiTable &table) {
    table = FastScanApiTable();
    if (!handle) {
        return;
    }
#define TQEX_LOAD_FAST_GETTER(field, sym) \
    table.field = LoadSymbol<decltype(&sym)>(handle, #sym);
    TQEX_FAST_SCAN_GETTER_SYMBOLS(TQEX_LOAD_FAST_GETTER)
#undef TQEX_LOAD_FAST_GETTER

#define TQEX_LOAD_FAST_DIRECT(field, sym) \
    table.field = LoadSymbol<decltype(&sym)>(handle, #sym);
    TQEX_FAST_SCAN_DIRECT_SYMBOLS(TQEX_LOAD_FAST_DIRECT)
#undef TQEX_LOAD_FAST_DIRECT

    table.probe = LoadSymbol<int (*)(int, char *, size_t)>(
        handle, "tqex_rocm_fast_device_available");
    table.device_count = LoadSymbol<int (*)(int *)>(handle, "tqex_rocm_fast_device_count");
    if (!table.device_count) {
        table.device_count = LoadSymbol<int (*)(int *)>(handle, "hipGetDeviceCount");
    }
    if (!table.device_count) {
        table.device_count = LoadSymbol<int (*)(int *)>(handle, "cudaGetDeviceCount");
    }
}

#if defined(__linux__)
namespace {

struct FastScanSingletonState {
    std::mutex lock;
    void *handle = nullptr;
    string path;
    FastScanApiTable api;
    bool warm_probed = false;
    bool warm_ok = false;
    string warm_error;
    std::atomic<const tqex_gpu_store::GpuColumnStoreAPI *> cached_store_api {nullptr};
    bool store_api_resolved = false;
    void *tzdb_fallback_handle = nullptr;
    TqexTzdbCodecAPI tzdb_api;
    std::atomic<const TqexTzdbCodecAPI *> cached_tzdb_api {nullptr};
    std::atomic<bool> tzdb_api_resolved {false};
};

FastScanSingletonState &GetFastScanSingleton() {
    static FastScanSingletonState state;
    return state;
}

bool DeriveFastLibraryPath(const string &libtorch_candidate, string &fast_path) {
    const string name = "libtqex_libtorch.so";
    if (libtorch_candidate != name && !StringUtil::EndsWith(libtorch_candidate, "/" + name)) {
        return false;
    }
    fast_path =
        libtorch_candidate.substr(0, libtorch_candidate.size() - name.size()) +
        "libtqex_rocm_fast.so";
    return true;
}

bool FastScanKindSupported(const NativeAggregateBackend &backend,
                           NativeAggregateBackend::FastScanKind kind) {
    using Kind = NativeAggregateBackend::FastScanKind;
    if (kind == Kind::HOST_WINDOW) {
        return backend.HostWindowAPI() != nullptr;
    }
    if (kind == Kind::TEXT_MIN) {
        const auto *api = backend.TextContainsAPI();
        return api && api->match && api->destroy && backend.SmallTextMinCountAPI() != nullptr;
    }
    if (kind == Kind::COMPACT_COUNT) {
        return backend.CompactTextCountAPI() != nullptr &&
               backend.CompactCountWindowAPI() != nullptr;
    }
    if (kind == Kind::FIXED_REDUCE) {
        return backend.FixedReduceTLAPI() != nullptr ||
               backend.FixedScanReduceAPI() != nullptr;
    }
    if (kind == Kind::DISTINCT_I64) {
        return backend.DistinctI64TLAPI() != nullptr;
    }
    if (kind == Kind::PAIR_HEAVY) {
        return backend.PairHeavyTLAPI() != nullptr || backend.PairStatsAPI() != nullptr;
    }
    if (kind == Kind::INT_DISTINCT) {
        return backend.IntDistinctAPI() != nullptr;
    }
    if (kind == Kind::NUMERIC_COUNT) {
        return backend.NumericCountAPI() != nullptr;
    }
    if (kind == Kind::LENGTH_AVG) {
        return backend.LengthAvgAPI(true) != nullptr ||
               backend.LengthAvgAPI(false) != nullptr;
    }
    if (kind == Kind::STRING_DISTINCT) {
        return backend.StringDistinctTLAPI() != nullptr;
    }
    if (kind == Kind::STRING_KEY_AGG) {
        return backend.StringKeyAggTLAPI() != nullptr;
    }
    if (kind == Kind::STRING_CONTAINS) {
        return backend.StringContainsTLAPI() != nullptr;
    }
    if (kind == Kind::SMALL_GROUPED_AGG) {
        return backend.StringContainsTLAPI() != nullptr &&
               backend.SmallGroupedAggTLAPI() != nullptr;
    }
    return backend.CompactCountAPI(true, false, false, true) != nullptr;
}

} // namespace
#endif

shared_ptr<NativeAggregateBackend> NativeAggregateBackend::OpenFastScan(
    const NativeAggregateBackendRequirements &requirements, FastScanKind kind,
    std::shared_future<void> &ready,
    std::shared_future<shared_ptr<NativeAggregateBackend>> &full) {
#if defined(__linux__)
    auto &ws = GetFastScanSingleton();
    const char *override_env = std::getenv("TQEX_LIBTORCH_LIBRARY");
    const bool has_override = override_env && override_env[0];

    for (const auto &candidate : BackendCandidates()) {
        string fast_path;
        if (!DeriveFastLibraryPath(candidate, fast_path)) {
            continue;
        }
        void *fast_handle = nullptr;
        FastScanApiTable api;
        bool owns_handle = false;
        {
            std::lock_guard<std::mutex> guard(ws.lock);
            if (ws.handle && ws.path == fast_path) {
                fast_handle = ws.handle;
                api = ws.api;
                owns_handle = false;
            }
        }
        if (!fast_handle) {
            void *loaded = dlopen(fast_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!loaded) {
                // Absent libtqex_rocm_fast.so (e.g. CPU-only build): continue so callers
                // fall back cleanly to NativeAggregateBackend::Open() (libtqex_libtorch.so).
                continue;
            }
            LoadFastScanApiTable(loaded, api);
            if (!api.probe || !api.device_count) {
                dlclose(loaded);
                continue;
            }
            if (!has_override) {
                std::lock_guard<std::mutex> guard(ws.lock);
                if (!ws.handle) {
                    ws.handle = loaded;
                    ws.path = fast_path;
                    ws.api = api;
                    fast_handle = ws.handle;
                    owns_handle = false;
                } else if (ws.path == fast_path) {
                    dlclose(loaded);
                    fast_handle = ws.handle;
                    api = ws.api;
                    owns_handle = false;
                } else {
                    fast_handle = loaded;
                    owns_handle = true;
                }
            } else {
                fast_handle = loaded;
                owns_handle = true;
            }
        }
        if (!api.probe || !api.device_count) {
            if (owns_handle) {
                dlclose(fast_handle);
            }
            continue;
        }
        auto opened = shared_ptr<NativeAggregateBackend>(new NativeAggregateBackend());
        opened->handle = fast_handle;
        opened->owns_handle = owns_handle;
        opened->path = fast_path;
        opened->device_index = 0;
        opened->syms->fast_api = api;
        if (!FastScanKindSupported(*opened, kind)) {
            continue;
        }
        int devices = 0;
        if (api.device_count(&devices) || devices < 1) {
            return nullptr;
        }
        const auto probe = api.probe;
        // A filtered COUNT can prepare storage packets during the GPU probe.
        const auto launch =
            kind == FastScanKind::COMPACT_COUNT ? std::launch::async : std::launch::deferred;
        ready = std::async(launch, [opened, probe] {
            char err[256] {};
            if (!probe(0, err, sizeof(err))) {
                throw ExecutorException("GPU backend device check failed: %s", err);
            }
        }).share();
        // Deferred fallback to libtqex_libtorch.so whenever full backend ops are requested.
        full = std::async(std::launch::deferred, [requirements, candidate] {
            string error;
            auto lib = Open(0, requirements, error, nullptr, candidate);
            if (!lib) {
                throw ExecutorException("GPU backend unavailable: %s", error);
            }
            return lib;
        }).share();
        return opened;
    }
#else
    (void)requirements;
    (void)kind;
    (void)ready;
    (void)full;
#endif
    return nullptr;
}

bool NativeAggregateBackend::WarmFastScan(int32_t device_index, string &error) {
#if defined(__linux__)
    auto &ws = GetFastScanSingleton();
    std::lock_guard<std::mutex> guard(ws.lock);
    if (ws.handle && ws.warm_probed) {
        error = ws.warm_error;
        return ws.warm_ok;
    }
    if (ws.handle && !ws.warm_probed) {
        if (ws.api.probe) {
            char message[256] {};
            if (ws.api.probe(device_index, message, sizeof(message))) {
                ws.warm_probed = true;
                ws.warm_ok = true;
                ws.warm_error.clear();
                error.clear();
                return true;
            }
            if (message[0]) {
                ws.warm_error = message;
            }
        }
        ws.warm_ok = false;
        if (ws.warm_error.empty()) {
            ws.warm_error = "ROCm fast backend is unavailable";
        }
        error = ws.warm_error;
        return false;
    }
    for (const auto &candidate : BackendCandidates()) {
        string fast_path;
        if (!DeriveFastLibraryPath(candidate, fast_path)) {
            continue;
        }
        void *loaded = dlopen(fast_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!loaded) {
            continue;
        }
        FastScanApiTable api;
        LoadFastScanApiTable(loaded, api);
        if (!api.probe) {
            dlclose(loaded);
            continue;
        }
        char message[256] {};
        if (api.probe(device_index, message, sizeof(message))) {
            // Keep the single-instance handle resident so loaded GPU modules stay warm.
            ws.handle = loaded;
            ws.path = fast_path;
            ws.api = api;
            ws.warm_probed = true;
            ws.warm_ok = true;
            ws.warm_error.clear();
            error.clear();
            return true;
        }
        if (message[0]) {
            ws.warm_error = message;
        }
        dlclose(loaded);
    }
    ws.warm_ok = false;
    if (ws.warm_error.empty()) {
        ws.warm_error = "ROCm fast backend is unavailable";
    }
    error = ws.warm_error;
    return false;
#else
    (void)device_index;
    error = "ROCm fast warmup is only available on Linux";
    return false;
#endif
}

const tqex_gpu_store::GpuColumnStoreAPI *NativeAggregateBackend::FastGpuColumnStoreAPI() {
#if defined(__linux__)
    auto &ws = GetFastScanSingleton();
    const auto *cached = ws.cached_store_api.load(std::memory_order_acquire);
    if (cached) {
        return cached;
    }
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.store_api_resolved) {
            return ws.cached_store_api.load(std::memory_order_relaxed);
        }
    }
    string warm_err;
    if (!WarmFastScan(0, warm_err)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> guard(ws.lock);
    if (!ws.store_api_resolved && ws.handle) {
        const auto *api =
            ws.api.gpu_column_store ? ws.api.gpu_column_store() : nullptr;
        ws.cached_store_api.store(api, std::memory_order_release);
        ws.store_api_resolved = true;
    }
    return ws.cached_store_api.load(std::memory_order_acquire);
#else
    return nullptr;
#endif
}

const TqexTzdbCodecAPI *NativeAggregateBackend::TzdbCodecAPI() {
#if defined(__linux__)
    auto &ws = GetFastScanSingleton();
    if (ws.tzdb_api_resolved.load(std::memory_order_acquire)) {
        return ws.cached_tzdb_api.load(std::memory_order_relaxed);
    }
    {
        string warm_err;
        (void)WarmFastScan(0, warm_err);
    }
    std::lock_guard<std::mutex> guard(ws.lock);
    if (ws.tzdb_api_resolved.load(std::memory_order_relaxed)) {
        return ws.cached_tzdb_api.load(std::memory_order_relaxed);
    }
    void *h = ws.handle;
    if (!h) {
        const char *explicit_fast = std::getenv("TQEX_ROCM_FAST_LIBRARY");
        if (explicit_fast && explicit_fast[0]) {
            h = dlopen(explicit_fast, RTLD_LAZY | RTLD_LOCAL);
            if (h) {
                ws.tzdb_fallback_handle = h;
            }
        }
        if (!h) {
            const vector<string> candidates = BackendCandidates();
            for (size_t i = 0; i < candidates.size(); ++i) {
                string fast_path;
                if (!DeriveFastLibraryPath(candidates[i], fast_path)) {
                    continue;
                }
                void *loaded = dlopen(fast_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
                if (loaded) {
                    ws.tzdb_fallback_handle = loaded;
                    h = loaded;
                    break;
                }
            }
        }
    }

    ws.tzdb_api = TqexTzdbCodecAPI();
    if (h) {
        ws.tzdb_api.encode_fixed_batch =
            LoadSymbol<TqexTzdbCodecAPI::EncodeFixedBatchFn>(h, "tqex_gpu_tzdb_encode_fixed_batch_v1");
        ws.tzdb_api.encode_varchar_rg =
            LoadSymbol<TqexTzdbCodecAPI::EncodeVarcharRgFn>(h, "tqex_gpu_tzdb_encode_varchar_rg_v1");
        ws.tzdb_api.decode_fixed_batch =
            LoadSymbol<TqexTzdbCodecAPI::DecodeFixedBatchFn>(h, "tqex_gpu_tzdb_decode_fixed_batch_v1");
        ws.tzdb_api.decode_varchar_batch =
            LoadSymbol<TqexTzdbCodecAPI::DecodeVarcharBatchFn>(h, "tqex_gpu_tzdb_decode_varchar_batch_v1");
        ws.tzdb_api.compress_outer_blob =
            LoadSymbol<TqexTzdbCodecAPI::CompressOuterBlobFn>(h, "tqex_gpu_tzdb_compress_outer_blob_v1");
        ws.tzdb_api.cpu_block_decompress =
            LoadSymbol<TqexTzdbCodecAPI::CpuBlockDecompressFn>(h, "tqex_cpu_block_decompress_v1");
        ws.tzdb_api.cpu_decompress_outer =
            LoadSymbol<TqexTzdbCodecAPI::CpuDecompressOuterFn>(h, "tqex_cpu_tzdb_decompress_outer_v1");
        ws.tzdb_api.cpu_decode_fixed_chunk =
            LoadSymbol<TqexTzdbCodecAPI::CpuDecodeFixedChunkFn>(h, "tqex_cpu_tzdb_decode_fixed_chunk_v1");
        ws.tzdb_api.cpu_decode_varchar_chunk =
            LoadSymbol<TqexTzdbCodecAPI::CpuDecodeVarcharChunkFn>(h, "tqex_cpu_tzdb_decode_varchar_chunk_v1");
    }

    const bool any_resolved =
        ws.tzdb_api.encode_fixed_batch != nullptr || ws.tzdb_api.encode_varchar_rg != nullptr ||
        ws.tzdb_api.decode_fixed_batch != nullptr || ws.tzdb_api.decode_varchar_batch != nullptr ||
        ws.tzdb_api.compress_outer_blob != nullptr || ws.tzdb_api.cpu_block_decompress != nullptr ||
        ws.tzdb_api.cpu_decompress_outer != nullptr || ws.tzdb_api.cpu_decode_fixed_chunk != nullptr ||
        ws.tzdb_api.cpu_decode_varchar_chunk != nullptr;

    ws.cached_tzdb_api.store(any_resolved ? &ws.tzdb_api : nullptr, std::memory_order_relaxed);
    ws.tzdb_api_resolved.store(true, std::memory_order_release);
    return ws.cached_tzdb_api.load(std::memory_order_relaxed);
#else
    return nullptr;
#endif
}

const tqex_compact_count_api *NativeAggregateBackend::CompactTextCountAPI() const {
    return syms->fast_api.compact_text_count ? syms->fast_api.compact_text_count() : nullptr;
}

const tqex_compact_count_api *NativeAggregateBackend::CompactCountAPI(
    bool large_input, bool minute_key, bool case_key, bool distinct) const {
    const auto get = distinct ? syms->fast_api.compact_distinct
                     : case_key ? syms->fast_api.compact_case_count
                     : minute_key ? syms->fast_api.compact_minute_count
                     : large_input ? syms->fast_api.compact_count_v2
                                   : syms->fast_api.compact_count_v1;
    return get ? get() : nullptr;
}

decltype(&tqex_rocm_small_text_min_count_v1)
NativeAggregateBackend::SmallTextMinCountAPI() const {
    return syms->fast_api.small_text_min_count;
}

const tqex_text_contains_api *NativeAggregateBackend::TextContainsAPI() const {
    return syms->fast_api.text_contains ? syms->fast_api.text_contains() : nullptr;
}

const tqex_async_contains_api *NativeAggregateBackend::AsyncContainsAPI() const {
    return syms->fast_api.async_contains ? syms->fast_api.async_contains() : nullptr;
}

const tqex_length_avg::API *NativeAggregateBackend::LengthAvgAPI(bool byte_length) const {
    const auto get = byte_length ? syms->fast_api.byte_length_avg : syms->fast_api.length_avg;
    return get ? get() : nullptr;
}

const tqex_pair_stats::API *NativeAggregateBackend::PairStatsAPI() const {
    return syms->fast_api.pair_stats ? syms->fast_api.pair_stats() : nullptr;
}

const tqex_tcr_fused::FixedReduceAPI *NativeAggregateBackend::FixedReduceTLAPI() const {
    return syms->fast_api.tl_fixed_reduce ? syms->fast_api.tl_fixed_reduce() : nullptr;
}

const tqex_tcr_fused::DistinctI64API *NativeAggregateBackend::DistinctI64TLAPI() const {
    return syms->fast_api.tl_distinct_i64 ? syms->fast_api.tl_distinct_i64() : nullptr;
}

const tqex_tcr_fused::PairHeavyAPI *NativeAggregateBackend::PairHeavyTLAPI() const {
    return syms->fast_api.tl_pair_heavy ? syms->fast_api.tl_pair_heavy() : nullptr;
}

const tqex_tcr_fused::StringDistinctAPI *NativeAggregateBackend::StringDistinctTLAPI() const {
    return syms->fast_api.tl_string_distinct ? syms->fast_api.tl_string_distinct() : nullptr;
}

const tqex_tcr_fused::StringKeyAggAPI *NativeAggregateBackend::StringKeyAggTLAPI() const {
    return syms->fast_api.tl_string_key_agg ? syms->fast_api.tl_string_key_agg() : nullptr;
}

const tqex_tcr_fused::StringContainsAPI *NativeAggregateBackend::StringContainsTLAPI() const {
    return syms->fast_api.tl_string_contains ? syms->fast_api.tl_string_contains() : nullptr;
}

const tqex_tcr_fused::SmallGroupedAggAPI *NativeAggregateBackend::SmallGroupedAggTLAPI() const {
    return syms->fast_api.tl_small_grouped_agg ? syms->fast_api.tl_small_grouped_agg() : nullptr;
}

const tqex_tcr_fused::StringCountTopNAPI *NativeAggregateBackend::StringCountTopNTLAPI() const {
    return syms->fast_api.tl_string_count_topn ? syms->fast_api.tl_string_count_topn() : nullptr;
}

const tqex_gpu_store::GpuColumnStoreAPI *NativeAggregateBackend::GpuColumnStoreAPI() const {
    const char *override_lib = std::getenv("TQEX_LIBTORCH_LIBRARY");
    if (!override_lib || !override_lib[0]) {
        if (const auto *fast_api = FastGpuColumnStoreAPI()) {
            return fast_api;
        }
    }
    return syms->fast_api.gpu_column_store ? syms->fast_api.gpu_column_store() : nullptr;
}

const tqex_int_distinct::API *NativeAggregateBackend::IntDistinctAPI() const {
    return syms->fast_api.int_distinct ? syms->fast_api.int_distinct() : nullptr;
}

const tqex_numeric_count::API *NativeAggregateBackend::NumericCountAPI() const {
    return syms->fast_api.numeric_count ? syms->fast_api.numeric_count() : nullptr;
}

const tqex_fixed_scan_reduce::API *NativeAggregateBackend::FixedScanReduceAPI() const {
    return syms->fast_api.fixed_scan_reduce ? syms->fast_api.fixed_scan_reduce() : nullptr;
}

decltype(&tqex_rocm_compact_count_window_v1)
NativeAggregateBackend::CompactCountWindowAPI() const {
    return syms->fast_api.compact_count_window;
}

decltype(&tqex_rocm_host_window_v1) NativeAggregateBackend::HostWindowAPI() const {
    return syms->fast_api.host_window;
}

} // namespace tqex
} // namespace duckdb
