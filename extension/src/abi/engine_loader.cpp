// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Local-dict weights API probe changes: MITNAR-1.0, TenzzaLab 2026.
// Slim single-instance dlsym bridge for libtenzza_engine.{so,dylib} (strict -std=c++11).
// Preserves strict lazy GPU initialization on cold startup and supports Apple Silicon (.dylib).
#include "abi/engine_loader.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace duckdb {
namespace tenzza {

#if defined(__linux__) || defined(__APPLE__)
namespace {

typedef int32_t (*EngineDeviceProbeFn)(int32_t, char *, size_t);
typedef int32_t (*EngineDeviceCountFn)(int32_t *);
typedef int32_t (*EngineDeviceInfoFn)(int32_t, TenzzaDeviceInfo *);
typedef int32_t (*EngineWarmupRuntimeFn)(void);
typedef const TenzzaColumnStoreAPI *(*EngineColumnStoreGetterFn)(void);

template <typename FnPtr>
FnPtr ResolveSym(void *handle, const char *name) {
    if (!handle || !name) {
        return nullptr;
    }
    void *raw = dlsym(handle, name);
    FnPtr out = nullptr;
    if (raw) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}

struct EngineSingletonState {
    // Lock hierarchy (strictly acyclic):
    //   Level 1: warm_exec_lock (serializes slow dlopen + device probe; never acquired under `lock`)
    //   Level 2: lock (lightweight in-memory fields only; never held across dlopen/probe/wait)
    std::mutex warm_exec_lock;
    std::mutex lock;
    void *handle;
    string path;
    EngineDeviceProbeFn probe_fn;
    EngineDeviceCountFn count_fn;
    EngineDeviceInfoFn info_fn;
    EngineWarmupRuntimeFn warmup_fn;
    EngineColumnStoreGetterFn store_getter_fn;
    bool warm_probed;
    bool warm_ok;
    bool warm_running;
    string warm_error;
    std::atomic<bool> engine_loaded_atomic;
    std::atomic<bool> warm_ready_atomic;
    std::atomic<uint32_t> cached_device_count_atomic;
    bool async_in_flight;
    int32_t async_device_index;
    std::shared_future<bool> async_future;
    std::atomic<const TenzzaColumnStoreAPI *> cached_store_api;
    bool store_api_resolved;
    void *tzdb_fallback_handle;
    TenzzaTzdbCodecAPI tzdb_api;
    std::atomic<const TenzzaTzdbCodecAPI *> cached_tzdb_api;
    std::atomic<bool> tzdb_api_resolved;
    TenzzaLocalDictWeightsAPI local_dict_api;
    std::atomic<const TenzzaLocalDictWeightsAPI *> cached_local_dict_api;
    std::atomic<bool> local_dict_api_resolved;
    std::atomic<bool> local_dict_api_available;

    EngineSingletonState()
        : handle(nullptr),
          probe_fn(nullptr),
          count_fn(nullptr),
          info_fn(nullptr),
          warmup_fn(nullptr),
          store_getter_fn(nullptr),
          warm_probed(false),
          warm_ok(false),
          warm_running(false),
          engine_loaded_atomic(false),
          warm_ready_atomic(false),
          cached_device_count_atomic(0u),
          async_in_flight(false),
          async_device_index(0),
          cached_store_api(nullptr),
          store_api_resolved(false),
          tzdb_fallback_handle(nullptr),
          cached_tzdb_api(nullptr),
          tzdb_api_resolved(false),
          cached_local_dict_api(nullptr),
          local_dict_api_resolved(false),
          local_dict_api_available(false) {}

    ~EngineSingletonState() {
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

EngineSingletonState &GetEngineSingleton() {
    static EngineSingletonState state;
    return state;
}

void EnsureGpuLazyLoadingEnv() {
#if defined(__linux__)
    // Respect explicit user overrides (overwrite = 0). On ROCm HIP, deferred/lazy
    // module loading avoids eagerly loading unused GPU code objects on first query.
    ::setenv("HIP_ENABLE_DEFERRED_LOADING", "1", 0);
    ::setenv("HIP_MODULE_LAZY_LOADING", "1", 0);
#endif
}

std::vector<std::string> EngineLibraryCandidates(bool include_bare_soname) {
    return BuildEngineLibraryCandidates(
        reinterpret_cast<const void *>(&NativeEngineBackend::WarmFastScan), include_bare_soname);
}

bool RunWarmEngineSyncImpl(int32_t device_index, string &error) {
    auto &ws = GetEngineSingleton();
    std::lock_guard<std::mutex> exec_guard(ws.warm_exec_lock);

    struct RunningFlagGuard {
        EngineSingletonState &st;
        explicit RunningFlagGuard(EngineSingletonState &s) : st(s) {
            std::lock_guard<std::mutex> g(st.lock);
            st.warm_running = true;
        }
        ~RunningFlagGuard() {
            std::lock_guard<std::mutex> g(st.lock);
            st.warm_running = false;
        }
    } running_guard(ws);

    void *existing_handle = nullptr;
    EngineDeviceProbeFn existing_probe = nullptr;
    EngineDeviceCountFn existing_count = nullptr;
    EngineColumnStoreGetterFn existing_store_getter = nullptr;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.handle && ws.warm_probed) {
            error = ws.warm_error;
            return ws.warm_ok;
        }
        if (ws.handle) {
            existing_handle = ws.handle;
            existing_probe = ws.probe_fn;
            existing_count = ws.count_fn;
            existing_store_getter = ws.store_getter_fn;
        }
    }

    if (existing_handle) {
        bool ok = false;
        string local_err;
        if (existing_probe) {
            char message[256];
            std::memset(message, 0, sizeof(message));
            if (existing_probe(device_index, message, sizeof(message))) {
                ok = true;
            } else if (message[0]) {
                local_err = message;
            }
        }
        int32_t dev_count = ok ? 1 : 0;
        if (ok && existing_count) {
            int32_t queried = 0;
            if (existing_count(&queried) == 0 && queried >= 0) {
                dev_count = queried;
            }
        }
        const TenzzaColumnStoreAPI *sapi =
            (ok && existing_store_getter) ? existing_store_getter() : nullptr;
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ok) {
            if (!ws.store_api_resolved && sapi) {
                ws.cached_store_api.store(sapi, std::memory_order_release);
                ws.store_api_resolved = true;
            }
            ws.warm_probed = true;
            ws.warm_ok = true;
            ws.warm_error.clear();
            ws.cached_device_count_atomic.store(static_cast<uint32_t>(dev_count),
                                                std::memory_order_release);
            ws.warm_ready_atomic.store(true, std::memory_order_release);
            error.clear();
            return true;
        }
        ws.warm_ok = false;
        if (!local_err.empty()) {
            ws.warm_error = local_err;
        }
        if (ws.warm_error.empty()) {
            ws.warm_error = "GPU engine backend is unavailable";
        }
        error = ws.warm_error;
        return false;
    }

    const std::vector<std::string> candidates = EngineLibraryCandidates(true);
    EnsureGpuLazyLoadingEnv();
    string last_err;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const std::string &lib_path = candidates[i];
        void *loaded = dlopen(lib_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!loaded) {
            continue;
        }
        EngineDeviceProbeFn probe_fn =
            ResolveSym<EngineDeviceProbeFn>(loaded, "tenzza_device_available");
        if (!probe_fn) {
            dlclose(loaded);
            continue;
        }
        EngineDeviceCountFn count_fn =
            ResolveSym<EngineDeviceCountFn>(loaded, "tenzza_device_count");
        EngineDeviceInfoFn info_fn =
            ResolveSym<EngineDeviceInfoFn>(loaded, "tenzza_device_info");
        EngineWarmupRuntimeFn warmup_fn =
            ResolveSym<EngineWarmupRuntimeFn>(loaded, "tenzza_warmup_runtime");
        EngineColumnStoreGetterFn store_getter =
            ResolveSym<EngineColumnStoreGetterFn>(loaded, "tenzza_storage_column_store_api");
        char message[256];
        std::memset(message, 0, sizeof(message));
        if (probe_fn(device_index, message, sizeof(message))) {
            int32_t dev_count = 1;
            if (count_fn) {
                int32_t queried = 0;
                if (count_fn(&queried) == 0 && queried >= 0) {
                    dev_count = queried;
                }
            }
            const TenzzaColumnStoreAPI *sapi = store_getter ? store_getter() : nullptr;
            // Keep the single-instance handle resident so loaded GPU modules stay warm.
            std::lock_guard<std::mutex> guard(ws.lock);
            if (!ws.handle) {
                ws.handle = loaded;
                ws.path = lib_path;
                ws.probe_fn = probe_fn;
                ws.count_fn = count_fn;
                ws.info_fn = info_fn;
                ws.warmup_fn = warmup_fn;
                ws.store_getter_fn = store_getter;
                ws.engine_loaded_atomic.store(true, std::memory_order_release);
            } else {
                dlclose(loaded);
                if (ws.store_getter_fn != store_getter) {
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
            ws.cached_device_count_atomic.store(static_cast<uint32_t>(dev_count),
                                                std::memory_order_release);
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
        ws.warm_error = "GPU engine backend is unavailable";
    }
    error = ws.warm_error;
    return false;
}

} // namespace
#endif // defined(__linux__) || defined(__APPLE__)

bool NativeEngineBackend::HasFastGpuDeviceNode() {
#if defined(__linux__)
    const bool has_dev = (::access("/dev/kfd", F_OK) == 0) ||
                         (::access("/dev/nvidiactl", F_OK) == 0) ||
                         (::access("/dev/nvidia0", F_OK) == 0) ||
                         (::access("/dev/dxg", F_OK) == 0);
    if (!has_dev) {
        return false;
    }
    const std::vector<std::string> candidates = EngineLibraryCandidates(false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (::access(candidates[i].c_str(), R_OK) == 0) {
            return true;
        }
    }
    return false;
#elif defined(__APPLE__)
    const std::vector<std::string> candidates = EngineLibraryCandidates(false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (::access(candidates[i].c_str(), R_OK) == 0) {
            return true;
        }
    }
    return false;
#else
    return false;
#endif
}

bool NativeEngineBackend::IsEngineLoadedNow() {
#if defined(__linux__) || defined(__APPLE__)
    return GetEngineSingleton().engine_loaded_atomic.load(std::memory_order_acquire);
#else
    return false;
#endif
}

bool NativeEngineBackend::IsFastScanReadyNow() {
#if defined(__linux__) || defined(__APPLE__)
    return GetEngineSingleton().warm_ready_atomic.load(std::memory_order_acquire);
#else
    return false;
#endif
}

uint32_t NativeEngineBackend::CachedGpuDeviceCountNow() {
#if defined(__linux__) || defined(__APPLE__)
    return GetEngineSingleton().cached_device_count_atomic.load(std::memory_order_acquire);
#else
    return 0u;
#endif
}

void NativeEngineBackend::KickoffAsyncWarmFastScan(int32_t device_index) {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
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
            const bool ok = RunWarmEngineSyncImpl(device_index, err);
            auto &st = GetEngineSingleton();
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

bool NativeEngineBackend::WaitAsyncWarmFastScan(int32_t device_index, string &error) {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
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
                error = ws.warm_error.empty() ? "GPU engine backend is unavailable" : ws.warm_error;
                return false;
            }
        }
        if (ws.warm_ready_atomic.load(std::memory_order_acquire)) {
            error.clear();
            return true;
        }
    }

    return RunWarmEngineSyncImpl(device_index, error);
#else
    (void)device_index;
    error = "GPU engine warmup is unavailable on this platform";
    return false;
#endif
}

bool NativeEngineBackend::WarmFastScan(int32_t device_index, string &error) {
    return WaitAsyncWarmFastScan(device_index, error);
}

bool NativeEngineBackend::QueryDeviceInfo(int32_t device_index, TenzzaDeviceInfo &info_out) {
    std::memset(&info_out, 0, sizeof(info_out));
#if defined(__linux__) || defined(__APPLE__)
    string warm_err;
    if (!WaitAsyncWarmFastScan(device_index, warm_err)) {
        return false;
    }
    EngineDeviceInfoFn fn = nullptr;
    {
        auto &ws = GetEngineSingleton();
        std::lock_guard<std::mutex> guard(ws.lock);
        fn = ws.info_fn;
    }
    if (!fn) {
        return false;
    }
    return fn(device_index, &info_out) == TENZZA_OK;
#else
    (void)device_index;
    return false;
#endif
}

bool NativeEngineBackend::WarmupRuntime() {
#if defined(__linux__) || defined(__APPLE__)
    string warm_err;
    if (!WaitAsyncWarmFastScan(0, warm_err)) {
        return false;
    }
    EngineWarmupRuntimeFn fn = nullptr;
    {
        auto &ws = GetEngineSingleton();
        std::lock_guard<std::mutex> guard(ws.lock);
        fn = ws.warmup_fn;
    }
    if (fn) {
        return fn() == 0;
    }
    if (const auto *api = FastGpuColumnStoreAPI()) {
        if (api->warmup_runtime) {
            return api->warmup_runtime() == 0;
        }
    }
    return false;
#else
    return false;
#endif
}

const TenzzaColumnStoreAPI *NativeEngineBackend::FastGpuColumnStoreAPI() {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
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
    EngineColumnStoreGetterFn getter = nullptr;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.store_api_resolved) {
            return ws.cached_store_api.load(std::memory_order_relaxed);
        }
        if (ws.handle) {
            getter = ws.store_getter_fn;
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

const TenzzaTzdbCodecAPI *NativeEngineBackend::TzdbCodecAPI() {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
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
        EnsureGpuLazyLoadingEnv();
        const std::vector<std::string> candidates = EngineLibraryCandidates(true);
        for (size_t i = 0; i < candidates.size(); ++i) {
            void *loaded = dlopen(candidates[i].c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (loaded) {
                ws.tzdb_fallback_handle = loaded;
                ws.engine_loaded_atomic.store(true, std::memory_order_release);
                h = loaded;
                break;
            }
        }
    }

    ws.tzdb_api = TenzzaTzdbCodecAPI();
    if (h) {
        ws.tzdb_api.encode_fixed_batch = ResolveSym<TenzzaTzdbCodecAPI::EncodeFixedBatchFn>(
            h, "tenzza_tzdb_encode_fixed_batch");
        ws.tzdb_api.encode_varchar_rg = ResolveSym<TenzzaTzdbCodecAPI::EncodeVarcharRgFn>(
            h, "tenzza_tzdb_encode_varchar_rg");
        ws.tzdb_api.decode_fixed_batch = ResolveSym<TenzzaTzdbCodecAPI::DecodeFixedBatchFn>(
            h, "tenzza_tzdb_decode_fixed_batch");
        ws.tzdb_api.decode_varchar_batch = ResolveSym<TenzzaTzdbCodecAPI::DecodeVarcharBatchFn>(
            h, "tenzza_tzdb_decode_varchar_batch");
        ws.tzdb_api.compress_outer_blob = ResolveSym<TenzzaTzdbCodecAPI::CompressOuterBlobFn>(
            h, "tenzza_tzdb_compress_outer_blob");
        ws.tzdb_api.cpu_block_decompress = ResolveSym<TenzzaTzdbCodecAPI::CpuBlockDecompressFn>(
            h, "tenzza_cpu_block_decompress");
        ws.tzdb_api.cpu_decompress_outer = ResolveSym<TenzzaTzdbCodecAPI::CpuDecompressOuterFn>(
            h, "tenzza_cpu_tzdb_decompress_outer");
        ws.tzdb_api.cpu_decode_fixed_chunk = ResolveSym<TenzzaTzdbCodecAPI::CpuDecodeFixedChunkFn>(
            h, "tenzza_cpu_tzdb_decode_fixed_chunk");
        ws.tzdb_api.cpu_decode_varchar_chunk =
            ResolveSym<TenzzaTzdbCodecAPI::CpuDecodeVarcharChunkFn>(
                h, "tenzza_cpu_tzdb_decode_varchar_chunk");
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

const TenzzaLocalDictWeightsAPI *NativeEngineBackend::LocalDictWeightsAPI() {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
    if (ws.local_dict_api_resolved.load(std::memory_order_acquire)) {
        return ws.cached_local_dict_api.load(std::memory_order_relaxed);
    }
    if (!FastGpuColumnStoreAPI()) {
        return nullptr;
    }
    std::lock_guard<std::mutex> guard(ws.lock);
    if (ws.local_dict_api_resolved.load(std::memory_order_relaxed)) {
        return ws.cached_local_dict_api.load(std::memory_order_relaxed);
    }
    if (!ws.handle) {
        return nullptr;
    }
    ws.local_dict_api = TenzzaLocalDictWeightsAPI();
    ws.local_dict_api.prepare = ResolveSym<TenzzaLocalDictWeightsAPI::PrepareFn>(
        ws.handle, "tenzza_storage_local_dict_weights_prepare");
    ws.local_dict_api.materialize = ResolveSym<TenzzaLocalDictWeightsAPI::MaterializeFn>(
        ws.handle, "tenzza_storage_local_dict_weights_materialize");
    ws.local_dict_api.destroy = ResolveSym<TenzzaLocalDictWeightsAPI::DestroyFn>(
        ws.handle, "tenzza_storage_local_dict_weights_destroy");
    const bool avail = ws.local_dict_api.Complete();
    ws.cached_local_dict_api.store(avail ? &ws.local_dict_api : nullptr,
                                   std::memory_order_relaxed);
    ws.local_dict_api_available.store(avail, std::memory_order_relaxed);
    ws.local_dict_api_resolved.store(true, std::memory_order_release);
    return ws.cached_local_dict_api.load(std::memory_order_relaxed);
#else
    return nullptr;
#endif
}

bool NativeEngineBackend::HasLocalDictWeightsApi() {
    return LocalDictWeightsAPI() != nullptr;
}

} // namespace tenzza
} // namespace duckdb
