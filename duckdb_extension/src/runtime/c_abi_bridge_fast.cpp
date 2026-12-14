// SPDX-License-Identifier: Apache-2.0
// Single-instance macro-table dlsym loader for libtqex_rocm_fast.so with explicit
// libtqex_libtorch.so fallback when the fast library is absent (e.g. CPU-only builds).
#include "c_abi_bridge_internal.hpp"

#include "duckdb/common/dl.hpp"
#include "duckdb/common/string_util.hpp"

#include <atomic>
#include <cstdlib>
#include <future>
#include <mutex>
#include <string>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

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
    // Lock hierarchy (strictly acyclic):
    //   Level 1: warm_exec_lock (serializes slow dlopen + device probe; never acquired under `lock`)
    //   Level 2: lock (lightweight in-memory fields only; never held across dlopen/probe/wait)
    std::mutex warm_exec_lock;
    std::mutex lock;
    void *handle = nullptr;
    string path;
    FastScanApiTable api;
    bool warm_probed = false;
    bool warm_ok = false;
    bool warm_running = false;
    string warm_error;
    std::atomic<bool> warm_ready_atomic {false};
    bool async_in_flight = false;
    int32_t async_device_index = 0;
    std::shared_future<bool> async_future;
    std::atomic<const tqex_gpu_store::GpuColumnStoreAPI *> cached_store_api {nullptr};
    bool store_api_resolved = false;
    void *tzdb_fallback_handle = nullptr;
    TqexTzdbCodecAPI tzdb_api;
    std::atomic<const TqexTzdbCodecAPI *> cached_tzdb_api {nullptr};
    std::atomic<bool> tzdb_api_resolved {false};

    ~FastScanSingletonState() {
        std::shared_future<bool> fut;
        {
            std::lock_guard<std::mutex> guard(lock);
            fut = async_future;
        }
        if (fut.valid()) {
            try {
                fut.wait();
            } catch (...) {
            }
        }
    }
};

FastScanSingletonState &GetFastScanSingleton() {
    static FastScanSingletonState state;
    return state;
}

void EnsureFastGpuLazyLoadingEnv() {
    // Respect explicit user overrides (overwrite = 0). On ROCm HIP, deferred/lazy
    // module loading avoids eagerly loading unused GPU code objects on first query.
    ::setenv("HIP_ENABLE_DEFERRED_LOADING", "1", 0);
    ::setenv("HIP_MODULE_LAZY_LOADING", "1", 0);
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

vector<string> FastLibraryCandidates() {
    vector<string> out;
    const char *explicit_fast = std::getenv("TQEX_ROCM_FAST_LIBRARY");
    if (explicit_fast && explicit_fast[0]) {
        out.push_back(explicit_fast);
        return out;
    }
    const vector<string> candidates = BackendCandidates();
    for (size_t i = 0; i < candidates.size(); ++i) {
        string fast_path;
        if (DeriveFastLibraryPath(candidates[i], fast_path)) {
            out.push_back(fast_path);
        }
    }
    return out;
}

bool RunWarmFastScanSyncImpl(int32_t device_index, string &error) {
    auto &ws = GetFastScanSingleton();
    std::lock_guard<std::mutex> exec_guard(ws.warm_exec_lock);

    struct RunningFlagGuard {
        FastScanSingletonState &st;
        explicit RunningFlagGuard(FastScanSingletonState &s) : st(s) {
            std::lock_guard<std::mutex> g(st.lock);
            st.warm_running = true;
        }
        ~RunningFlagGuard() {
            std::lock_guard<std::mutex> g(st.lock);
            st.warm_running = false;
        }
    } running_guard(ws);

    void *existing_handle = nullptr;
    FastScanApiTable existing_api;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.handle && ws.warm_probed) {
            error = ws.warm_error;
            return ws.warm_ok;
        }
        if (ws.handle) {
            existing_handle = ws.handle;
            existing_api = ws.api;
        }
    }

    if (existing_handle) {
        bool ok = false;
        string local_err;
        if (existing_api.probe) {
            char message[256] {};
            if (existing_api.probe(device_index, message, sizeof(message))) {
                ok = true;
            } else if (message[0]) {
                local_err = message;
            }
        }
        const tqex_gpu_store::GpuColumnStoreAPI *sapi =
            (ok && existing_api.gpu_column_store) ? existing_api.gpu_column_store() : nullptr;
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ok) {
            if (!ws.store_api_resolved && sapi) {
                ws.cached_store_api.store(sapi, std::memory_order_release);
                ws.store_api_resolved = true;
            }
            ws.warm_probed = true;
            ws.warm_ok = true;
            ws.warm_error.clear();
            ws.warm_ready_atomic.store(true, std::memory_order_release);
            error.clear();
            return true;
        }
        ws.warm_ok = false;
        if (!local_err.empty()) {
            ws.warm_error = local_err;
        }
        if (ws.warm_error.empty()) {
            ws.warm_error = "ROCm fast backend is unavailable";
        }
        error = ws.warm_error;
        return false;
    }

    const vector<string> fast_candidates = FastLibraryCandidates();
    EnsureFastGpuLazyLoadingEnv();
    string last_err;
    for (size_t i = 0; i < fast_candidates.size(); ++i) {
        const string &fast_path = fast_candidates[i];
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
            const tqex_gpu_store::GpuColumnStoreAPI *sapi =
                api.gpu_column_store ? api.gpu_column_store() : nullptr;
            // Keep the single-instance handle resident so loaded GPU modules stay warm.
            std::lock_guard<std::mutex> guard(ws.lock);
            if (!ws.handle) {
                ws.handle = loaded;
                ws.path = fast_path;
                ws.api = api;
            } else {
                dlclose(loaded);
                if (ws.api.gpu_column_store != api.gpu_column_store) {
                    sapi = nullptr;
                }
            }
            if (!ws.store_api_resolved && sapi) {
                ws.cached_store_api.store(sapi, std::memory_order_release);
                ws.store_api_resolved = true;
            }
            ws.warm_probed = true;
            ws.warm_ok = true;
            ws.warm_error.clear();
            ws.warm_ready_atomic.store(true, std::memory_order_release);
            error.clear();
            return true;
        }
        if (message[0]) {
            last_err = message;
        }
        dlclose(loaded);
    }

    std::lock_guard<std::mutex> guard(ws.lock);
    ws.warm_ok = false;
    if (!last_err.empty()) {
        ws.warm_error = last_err;
    }
    if (ws.warm_error.empty()) {
        ws.warm_error = "ROCm fast backend is unavailable";
    }
    error = ws.warm_error;
    return false;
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

    // Strictly in-query lazy overlap: when libtqex_rocm_fast.so has not been warmed yet on a
    // machine with a local GPU device node and fast library, kick off async warmup immediately
    // and return a deferred handle so cold queries overlap NVMe pread() + CPU Zstd decompression
    // with ROCm/CUDA driver initialization instead of blocking at plan preparation.
    if (!has_override && !IsFastScanReadyNow() && HasFastGpuDeviceNode()) {
        const vector<string> fast_candidates = FastLibraryCandidates();
        string fast_path;
        for (size_t i = 0; i < fast_candidates.size(); ++i) {
            if (::access(fast_candidates[i].c_str(), R_OK) == 0) {
                fast_path = fast_candidates[i];
                break;
            }
        }
        if (!fast_path.empty()) {
            KickoffAsyncWarmFastScan(0);
            auto opened = shared_ptr<NativeAggregateBackend>(new NativeAggregateBackend());
            opened->handle = nullptr;
            opened->owns_handle = false;
            opened->path = fast_path;
            opened->device_index = 0;
            opened->fast_api_bound.store(false, std::memory_order_release);
            ready = std::async(std::launch::deferred, [opened]() {
                opened->EnsureFastApiBound();
            }).share();
            full = std::async(std::launch::deferred, [requirements]() {
                string error;
                auto lib = Open(0, requirements, error, nullptr, {});
                if (!lib) {
                    throw ExecutorException("GPU backend unavailable: %s", error);
                }
                return lib;
            }).share();
            return opened;
        }
    }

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
            EnsureFastGpuLazyLoadingEnv();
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

bool NativeAggregateBackend::HasFastGpuDeviceNode() {
#if defined(__linux__)
    const bool has_dev = (::access("/dev/kfd", F_OK) == 0) ||
                         (::access("/dev/nvidiactl", F_OK) == 0) ||
                         (::access("/dev/nvidia0", F_OK) == 0) ||
                         (::access("/dev/dxg", F_OK) == 0);
    if (!has_dev) {
        return false;
    }
    const vector<string> fast_candidates = FastLibraryCandidates();
    for (size_t i = 0; i < fast_candidates.size(); ++i) {
        if (::access(fast_candidates[i].c_str(), R_OK) == 0) {
            return true;
        }
    }
    return false;
#else
    return false;
#endif
}

bool NativeAggregateBackend::IsFastScanReadyNow() {
#if defined(__linux__)
    return GetFastScanSingleton().warm_ready_atomic.load(std::memory_order_acquire);
#else
    return false;
#endif
}

void NativeAggregateBackend::KickoffAsyncWarmFastScan(int32_t device_index) {
#if defined(__linux__)
    auto &ws = GetFastScanSingleton();
    if (ws.warm_ready_atomic.load(std::memory_order_acquire)) {
        return;
    }
    if (!HasFastGpuDeviceNode()) {
        return;
    }
    std::lock_guard<std::mutex> guard(ws.lock);
    if (ws.warm_probed || ws.warm_running || ws.async_in_flight ||
        (ws.async_future.valid() && ws.async_device_index == device_index)) {
        return;
    }
    ws.async_in_flight = true;
    ws.async_device_index = device_index;
    try {
        ws.async_future = std::async(std::launch::async, [device_index]() -> bool {
            string err;
            const bool ok = RunWarmFastScanSyncImpl(device_index, err);
            auto &st = GetFastScanSingleton();
            std::lock_guard<std::mutex> done_guard(st.lock);
            st.async_in_flight = false;
            return ok;
        }).share();
    } catch (...) {
        ws.async_in_flight = false;
        ws.async_future = std::shared_future<bool>();
    }
#else
    (void)device_index;
#endif
}

bool NativeAggregateBackend::WaitAsyncWarmFastScan(int32_t device_index, string &error) {
#if defined(__linux__)
    auto &ws = GetFastScanSingleton();
    if (ws.warm_ready_atomic.load(std::memory_order_acquire)) {
        error.clear();
        return true;
    }

    std::shared_future<bool> fut;
    int32_t fut_device = 0;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.handle && ws.warm_probed) {
            error = ws.warm_error;
            return ws.warm_ok;
        }
        if (ws.async_future.valid()) {
            fut = ws.async_future;
            fut_device = ws.async_device_index;
        }
    }

    if (fut.valid()) {
        // Join outside ws.lock to prevent any lock-inversion deadlock.
        bool fut_ok = false;
        try {
            fut_ok = fut.get();
        } catch (...) {
            fut_ok = false;
        }
        if (fut_device == device_index) {
            std::lock_guard<std::mutex> guard(ws.lock);
            if (ws.handle && ws.warm_probed) {
                error = ws.warm_error;
                return ws.warm_ok;
            }
            if (!fut_ok) {
                error = ws.warm_error.empty() ? "ROCm fast backend is unavailable" : ws.warm_error;
                return false;
            }
        }
        if (ws.warm_ready_atomic.load(std::memory_order_acquire)) {
            error.clear();
            return true;
        }
    }

    return RunWarmFastScanSyncImpl(device_index, error);
#else
    (void)device_index;
    error = "ROCm fast warmup is only available on Linux";
    return false;
#endif
}

bool NativeAggregateBackend::WarmFastScan(int32_t device_index, string &error) {
    return WaitAsyncWarmFastScan(device_index, error);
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
    if (!WaitAsyncWarmFastScan(0, warm_err)) {
        return nullptr;
    }
    cached = ws.cached_store_api.load(std::memory_order_acquire);
    if (cached) {
        return cached;
    }
    decltype(&tqex_gpu_column_store_v1) getter = nullptr;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.store_api_resolved) {
            return ws.cached_store_api.load(std::memory_order_relaxed);
        }
        if (ws.handle) {
            getter = ws.api.gpu_column_store;
        }
    }
    const auto *api = getter ? getter() : nullptr;
    std::lock_guard<std::mutex> guard(ws.lock);
    if (!ws.store_api_resolved && ws.handle) {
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
        EnsureFastGpuLazyLoadingEnv();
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

void NativeAggregateBackend::EnsureFastApiBound() const {
#if defined(__linux__)
    if (fast_api_bound.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> bind_guard(fast_api_bind_mu);
    if (fast_api_bound.load(std::memory_order_relaxed)) {
        return;
    }
    string err;
    const int32_t dev = (device_index >= 0) ? device_index : 0;
    if (!WaitAsyncWarmFastScan(dev, err)) {
        throw ExecutorException("GPU backend device check failed: %s", err);
    }
    auto &ws = GetFastScanSingleton();
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.handle) {
            const_cast<NativeAggregateBackend *>(this)->handle = ws.handle;
            syms->fast_api = ws.api;
        }
    }
    fast_api_bound.store(true, std::memory_order_release);
#endif
}

const tqex_compact_count_api *NativeAggregateBackend::CompactTextCountAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.compact_text_count ? syms->fast_api.compact_text_count() : nullptr;
}

const tqex_compact_count_api *NativeAggregateBackend::CompactCountAPI(
    bool large_input, bool minute_key, bool case_key, bool distinct) const {
    EnsureFastApiBound();
    const auto get = distinct ? syms->fast_api.compact_distinct
                     : case_key ? syms->fast_api.compact_case_count
                     : minute_key ? syms->fast_api.compact_minute_count
                     : large_input ? syms->fast_api.compact_count_v2
                                   : syms->fast_api.compact_count_v1;
    return get ? get() : nullptr;
}

decltype(&tqex_rocm_small_text_min_count_v1)
NativeAggregateBackend::SmallTextMinCountAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.small_text_min_count;
}

const tqex_text_contains_api *NativeAggregateBackend::TextContainsAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.text_contains ? syms->fast_api.text_contains() : nullptr;
}

const tqex_async_contains_api *NativeAggregateBackend::AsyncContainsAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.async_contains ? syms->fast_api.async_contains() : nullptr;
}

const tqex_length_avg::API *NativeAggregateBackend::LengthAvgAPI(bool byte_length) const {
    EnsureFastApiBound();
    const auto get = byte_length ? syms->fast_api.byte_length_avg : syms->fast_api.length_avg;
    return get ? get() : nullptr;
}

const tqex_pair_stats::API *NativeAggregateBackend::PairStatsAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.pair_stats ? syms->fast_api.pair_stats() : nullptr;
}

const tqex_tcr_fused::FixedReduceAPI *NativeAggregateBackend::FixedReduceTLAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.tl_fixed_reduce ? syms->fast_api.tl_fixed_reduce() : nullptr;
}

const tqex_tcr_fused::DistinctI64API *NativeAggregateBackend::DistinctI64TLAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.tl_distinct_i64 ? syms->fast_api.tl_distinct_i64() : nullptr;
}

const tqex_tcr_fused::PairHeavyAPI *NativeAggregateBackend::PairHeavyTLAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.tl_pair_heavy ? syms->fast_api.tl_pair_heavy() : nullptr;
}

const tqex_tcr_fused::StringDistinctAPI *NativeAggregateBackend::StringDistinctTLAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.tl_string_distinct ? syms->fast_api.tl_string_distinct() : nullptr;
}

const tqex_tcr_fused::StringKeyAggAPI *NativeAggregateBackend::StringKeyAggTLAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.tl_string_key_agg ? syms->fast_api.tl_string_key_agg() : nullptr;
}

const tqex_tcr_fused::StringContainsAPI *NativeAggregateBackend::StringContainsTLAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.tl_string_contains ? syms->fast_api.tl_string_contains() : nullptr;
}

const tqex_tcr_fused::SmallGroupedAggAPI *NativeAggregateBackend::SmallGroupedAggTLAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.tl_small_grouped_agg ? syms->fast_api.tl_small_grouped_agg() : nullptr;
}

const tqex_tcr_fused::StringCountTopNAPI *NativeAggregateBackend::StringCountTopNTLAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.tl_string_count_topn ? syms->fast_api.tl_string_count_topn() : nullptr;
}

const tqex_gpu_store::GpuColumnStoreAPI *NativeAggregateBackend::GpuColumnStoreAPI() const {
    const char *override_lib = std::getenv("TQEX_LIBTORCH_LIBRARY");
    if (!override_lib || !override_lib[0]) {
        if (const auto *fast_api = FastGpuColumnStoreAPI()) {
            return fast_api;
        }
    }
    EnsureFastApiBound();
    return syms->fast_api.gpu_column_store ? syms->fast_api.gpu_column_store() : nullptr;
}

const tqex_int_distinct::API *NativeAggregateBackend::IntDistinctAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.int_distinct ? syms->fast_api.int_distinct() : nullptr;
}

const tqex_numeric_count::API *NativeAggregateBackend::NumericCountAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.numeric_count ? syms->fast_api.numeric_count() : nullptr;
}

const tqex_fixed_scan_reduce::API *NativeAggregateBackend::FixedScanReduceAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.fixed_scan_reduce ? syms->fast_api.fixed_scan_reduce() : nullptr;
}

decltype(&tqex_rocm_compact_count_window_v1)
NativeAggregateBackend::CompactCountWindowAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.compact_count_window;
}

decltype(&tqex_rocm_host_window_v1) NativeAggregateBackend::HostWindowAPI() const {
    EnsureFastApiBound();
    return syms->fast_api.host_window;
}

} // namespace tqex
} // namespace duckdb
