// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Local-dict weights API probe changes: MITNAR-1.0, TenzzaLab 2026.
// Central native engine C ABI handle, symbol resolution, and discovery manager (strict -std=c++11).
// Sole owner of libtenzza_engine.{so,dylib} handle lifecycle in sidecar mode and lazy
// activation of the compile-time 199-symbol static table in TENZZA_EMBEDDED_ENGINE builds.
#include "abi/engine_loader.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

typedef int32_t (*EngineDeviceProbeFn)(int32_t, char *, size_t);
typedef int32_t (*EngineDeviceCountFn)(int32_t *);
typedef int32_t (*EngineDeviceInfoFn)(int32_t, TenzzaDeviceInfo *);
typedef int32_t (*EngineWarmupRuntimeFn)(void);
typedef uint32_t (*EnginePrimAbiVersionFn)(void);
typedef const TenzzaColumnStoreAPI *(*EngineColumnStoreGetterFn)(void);

struct ResetCallbackRegistry {
    std::mutex mu;
    std::vector<void (*)()> callbacks;
};

ResetCallbackRegistry &GetResetCallbackRegistry() {
    static ResetCallbackRegistry reg;
    return reg;
}

void InvokeRegisteredResetCallbacks() {
    std::vector<void (*)()> snapshot;
    {
        auto &reg = GetResetCallbackRegistry();
        std::lock_guard<std::mutex> guard(reg.mu);
        snapshot = reg.callbacks;
    }
    for (size_t i = 0; i < snapshot.size(); ++i) {
        if (snapshot[i] != nullptr) {
            snapshot[i]();
        }
    }
}

#if defined(__linux__) || defined(__APPLE__)

std::string StripTrailingSlashes(const std::string &path) {
    size_t end = path.size();
    while (end > 1u && path[end - 1u] == '/') {
        --end;
    }
    return path.substr(0, end);
}

bool IsDirWritableOrCreatable(const std::string &dir_path) {
    if (dir_path.empty()) {
        return false;
    }
    std::string cur = StripTrailingSlashes(dir_path);
    while (!cur.empty()) {
        struct stat st;
        if (::stat(cur.c_str(), &st) == 0) {
            if (!S_ISDIR(st.st_mode)) {
                return false;
            }
            return ::access(cur.c_str(), W_OK | X_OK) == 0;
        }
        if (errno != ENOENT) {
            return false;
        }
        if (cur == "/") {
            return false;
        }
        const size_t sep = cur.find_last_of('/');
        if (sep == std::string::npos) {
            return ::access(".", W_OK | X_OK) == 0;
        }
        cur = (sep == 0u) ? std::string("/") : cur.substr(0, sep);
    }
    return false;
}

template <typename FnPtr>
FnPtr UnwrapErasedFn(ErasedEngineFn raw) {
    static_assert(sizeof(FnPtr) == sizeof(ErasedEngineFn),
                  "Function pointer size mismatch in UnwrapErasedFn");
    FnPtr out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}

#ifndef TENZZA_EMBEDDED_ENGINE
ErasedEngineFn ResolveErasedFromHandle(void *handle, const char *name) {
    if (handle == nullptr || name == nullptr || name[0] == '\0') {
        return nullptr;
    }
    void *raw = dlsym(handle, name);
    ErasedEngineFn out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}

template <typename FnPtr>
FnPtr ResolveSymFromHandle(void *handle, const char *name) {
    return UnwrapErasedFn<FnPtr>(ResolveErasedFromHandle(handle, name));
}
#endif

EngineLoadState ClassifyProbeFailure(const std::string &message) {
    std::string low = message;
    for (size_t i = 0; i < low.size(); ++i) {
        low[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(low[i])));
    }
    if (low.find("driver") != std::string::npos ||
        low.find("insufficient") != std::string::npos ||
        low.find("unsupported") != std::string::npos ||
        low.find("architecture") != std::string::npos ||
        low.find("compute capability") != std::string::npos ||
        low.find("gfx") != std::string::npos) {
        return EngineLoadState::DRIVER_UNSUPPORTED;
    }
    return EngineLoadState::NO_GPU_DEVICE;
}

struct EngineSingletonState {
    // Lock hierarchy (strictly acyclic):
    //   Level 1: warm_exec_lock (serializes slow dlopen + ABI check + device probe;
    //            never acquired under `lock`)
    //   Level 2: lock (lightweight in-memory fields only; never held across dlopen/probe/wait
    //            or external reset callbacks)
    std::mutex warm_exec_lock;
    std::mutex lock;
    void *handle;
    std::vector<void *> retired_handles;
    bool library_loaded;
    bool load_attempted;
    std::string path;
    EngineLoadState load_state;
    uint32_t loaded_abi_major;
    uint32_t loaded_abi_minor;
    std::string load_error;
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
    TenzzaTzdbCodecAPI tzdb_api;
    std::atomic<const TenzzaTzdbCodecAPI *> cached_tzdb_api;
    std::atomic<bool> tzdb_api_resolved;
    TenzzaLocalDictWeightsAPI local_dict_api;
    std::atomic<const TenzzaLocalDictWeightsAPI *> cached_local_dict_api;
    std::atomic<bool> local_dict_api_resolved;
    uint64_t reset_epoch;
    bool has_cached_device_info;
    TenzzaDeviceInfo cached_device_info;

    EngineSingletonState()
        : handle(nullptr),
          library_loaded(false),
          load_attempted(false),
          load_state(EngineLoadState::UNPROBED),
          loaded_abi_major(0u),
          loaded_abi_minor(0u),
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
          cached_tzdb_api(nullptr),
          tzdb_api_resolved(false),
          cached_local_dict_api(nullptr),
          local_dict_api_resolved(false),
          reset_epoch(0u),
          has_cached_device_info(false) {
        std::memset(&cached_device_info, 0, sizeof(cached_device_info));
    }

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
        // Intentionally never dlclose() `handle` or `retired_handles` on process teardown
        // to avoid CUDA/HIP static-destructor unload crashes.
    }
};

EngineSingletonState &GetEngineSingleton() {
    static EngineSingletonState state;
    return state;
}

void WaitForInFlightAsyncWarm(EngineSingletonState &ws) {
    std::shared_future<bool> fut;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.async_future.valid()) {
            fut = ws.async_future;
        }
    }
    if (fut.valid()) {
        try {
            fut.wait();
        } catch (...) {
        }
    }
}

void EnsureGpuLazyLoadingEnv() {
#if defined(__linux__)
    // Respect explicit user overrides (overwrite = 0). On ROCm HIP, deferred/lazy
    // module loading avoids eagerly loading unused GPU code objects on first query.
    ::setenv("HIP_ENABLE_DEFERRED_LOADING", "1", 0);
    ::setenv("HIP_MODULE_LAZY_LOADING", "1", 0);
#endif
}

#ifndef TENZZA_EMBEDDED_ENGINE
std::vector<std::string> EngineLibraryCandidates(bool include_bare_soname) {
    return BuildEngineLibraryCandidates(
        reinterpret_cast<const void *>(&NativeEngineBackend::WarmFastScan), include_bare_soname);
}
#endif

// Caller MUST hold ws.warm_exec_lock and MUST NOT hold ws.lock.
bool EnsureEngineLibraryLoadedUnderExecLock(EngineSingletonState &ws) {
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.library_loaded) {
            return true;
        }
        if (ws.load_attempted) {
            return false;
        }
    }

#ifdef TENZZA_EMBEDDED_ENGINE
    EnsureGpuLazyLoadingEnv();
    EngineDeviceProbeFn probe_fn =
        UnwrapErasedFn<EngineDeviceProbeFn>(LookupEmbeddedEngineSymbol("tenzza_device_available"));
    EnginePrimAbiVersionFn abi_fn =
        UnwrapErasedFn<EnginePrimAbiVersionFn>(LookupEmbeddedEngineSymbol("tenzza_prim_abi_version"));
    if (probe_fn == nullptr || abi_fn == nullptr) {
        std::lock_guard<std::mutex> guard(ws.lock);
        ws.load_attempted = true;
        ws.library_loaded = false;
        ws.load_state = EngineLoadState::ENGINE_ABI_MISMATCH;
        ws.load_error = "Embedded engine table is missing core ABI symbols";
        return false;
    }
    const uint32_t found_abi = abi_fn();
    if (found_abi != TENZZA_ABI_VERSION) {
        std::lock_guard<std::mutex> guard(ws.lock);
        ws.load_attempted = true;
        ws.library_loaded = false;
        ws.loaded_abi_major = found_abi;
        ws.loaded_abi_minor = 0u;
        ws.load_state = EngineLoadState::ENGINE_ABI_MISMATCH;
        ws.load_error = "Embedded engine ABI mismatch: expected v" +
                        std::to_string(TENZZA_ABI_VERSION) + ", found v" +
                        std::to_string(found_abi);
        return false;
    }
    EngineDeviceCountFn count_fn =
        UnwrapErasedFn<EngineDeviceCountFn>(LookupEmbeddedEngineSymbol("tenzza_device_count"));
    EngineDeviceInfoFn info_fn =
        UnwrapErasedFn<EngineDeviceInfoFn>(LookupEmbeddedEngineSymbol("tenzza_device_info"));
    EngineWarmupRuntimeFn warmup_fn =
        UnwrapErasedFn<EngineWarmupRuntimeFn>(LookupEmbeddedEngineSymbol("tenzza_warmup_runtime"));
    EngineColumnStoreGetterFn store_getter = UnwrapErasedFn<EngineColumnStoreGetterFn>(
        LookupEmbeddedEngineSymbol("tenzza_storage_column_store_api"));

    std::lock_guard<std::mutex> guard(ws.lock);
    ws.library_loaded = true;
    ws.load_attempted = true;
    ws.path = "<embedded>";
    ws.loaded_abi_major = found_abi;
    ws.loaded_abi_minor = TENZZA_ABI_MINOR;
    if (ws.load_state == EngineLoadState::UNPROBED) {
        ws.load_state = EngineLoadState::LOADED;
    }
    ws.load_error.clear();
    ws.probe_fn = probe_fn;
    ws.count_fn = count_fn;
    ws.info_fn = info_fn;
    ws.warmup_fn = warmup_fn;
    ws.store_getter_fn = store_getter;
    ws.engine_loaded_atomic.store(true, std::memory_order_release);
    return true;
#else
    EnsureGpuLazyLoadingEnv();
    const std::vector<std::string> candidates = EngineLibraryCandidates(true);
    const char *explicit_env = std::getenv("TENZZA_ENGINE_LIBRARY");
    const bool has_explicit_env = (explicit_env != nullptr && explicit_env[0] != '\0');

    bool saw_abi_mismatch = false;
    uint32_t mismatch_abi = 0u;
    std::string mismatch_err;
    std::string last_dlopen_err;

    for (size_t i = 0; i < candidates.size(); ++i) {
        const std::string &lib_path = candidates[i];
        (void)dlerror();
        void *loaded = dlopen(lib_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (loaded == nullptr) {
            const char *dlerr = dlerror();
            if (dlerr != nullptr && dlerr[0] != '\0' && last_dlopen_err.empty()) {
                last_dlopen_err = dlerr;
            }
            continue;
        }
        EnginePrimAbiVersionFn abi_fn =
            ResolveSymFromHandle<EnginePrimAbiVersionFn>(loaded, "tenzza_prim_abi_version");
        EngineDeviceProbeFn probe_fn =
            ResolveSymFromHandle<EngineDeviceProbeFn>(loaded, "tenzza_device_available");
        if (abi_fn == nullptr) {
            saw_abi_mismatch = true;
            mismatch_err = "Engine library at '" + lib_path +
                           "' is missing required ABI version symbol 'tenzza_prim_abi_version'";
            dlclose(loaded);
            continue;
        }
        const uint32_t found_abi = abi_fn();
        if (found_abi != TENZZA_ABI_VERSION) {
            saw_abi_mismatch = true;
            mismatch_abi = found_abi;
            mismatch_err = "Engine library ABI mismatch at '" + lib_path + "': expected v" +
                           std::to_string(TENZZA_ABI_VERSION) + ", found v" +
                           std::to_string(found_abi);
            dlclose(loaded);
            continue;
        }
        if (probe_fn == nullptr) {
            saw_abi_mismatch = true;
            mismatch_abi = found_abi;
            mismatch_err = "Engine library at '" + lib_path +
                           "' is missing required core symbol 'tenzza_device_available'";
            dlclose(loaded);
            continue;
        }
        EngineDeviceCountFn count_fn =
            ResolveSymFromHandle<EngineDeviceCountFn>(loaded, "tenzza_device_count");
        EngineDeviceInfoFn info_fn =
            ResolveSymFromHandle<EngineDeviceInfoFn>(loaded, "tenzza_device_info");
        EngineWarmupRuntimeFn warmup_fn =
            ResolveSymFromHandle<EngineWarmupRuntimeFn>(loaded, "tenzza_warmup_runtime");
        EngineColumnStoreGetterFn store_getter = ResolveSymFromHandle<EngineColumnStoreGetterFn>(
            loaded, "tenzza_storage_column_store_api");

        std::lock_guard<std::mutex> guard(ws.lock);
        ws.handle = loaded;
        ws.library_loaded = true;
        ws.load_attempted = true;
        ws.path = lib_path;
        ws.loaded_abi_major = found_abi;
        ws.loaded_abi_minor = TENZZA_ABI_MINOR;
        ws.load_state = EngineLoadState::LOADED;
        ws.load_error.clear();
        ws.probe_fn = probe_fn;
        ws.count_fn = count_fn;
        ws.info_fn = info_fn;
        ws.warmup_fn = warmup_fn;
        ws.store_getter_fn = store_getter;
        ws.engine_loaded_atomic.store(true, std::memory_order_release);
        return true;
    }

    std::lock_guard<std::mutex> guard(ws.lock);
    ws.load_attempted = true;
    ws.library_loaded = false;
    ws.loaded_abi_major = saw_abi_mismatch ? mismatch_abi : 0u;
    ws.loaded_abi_minor = 0u;
    if (saw_abi_mismatch) {
        ws.load_state = EngineLoadState::ENGINE_ABI_MISMATCH;
        ws.load_error = mismatch_err;
    } else {
        ws.load_state = EngineLoadState::ENGINE_NOT_INSTALLED;
        if (has_explicit_env) {
            ws.load_error = "Failed to load TENZZA_ENGINE_LIBRARY '" +
                            std::string(explicit_env) + "'";
            if (!last_dlopen_err.empty()) {
                ws.load_error += ": " + last_dlopen_err;
            }
        } else {
            ws.load_error = std::string("GPU engine library ") + TenzzaEngineLibraryFileName() +
                            " is not installed";
        }
    }
    return false;
#endif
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

    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.library_loaded && ws.warm_probed) {
            error = ws.warm_error;
            return ws.warm_ok;
        }
    }

    if (!EnsureEngineLibraryLoadedUnderExecLock(ws)) {
        std::lock_guard<std::mutex> guard(ws.lock);
        ws.warm_ok = false;
        ws.warm_error = ws.load_error.empty() ? "GPU engine backend is unavailable" : ws.load_error;
        error = ws.warm_error;
        return false;
    }

    EngineDeviceProbeFn probe_fn = nullptr;
    EngineDeviceCountFn count_fn = nullptr;
    EngineDeviceInfoFn info_fn = nullptr;
    EngineColumnStoreGetterFn store_getter_fn = nullptr;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.warm_probed) {
            error = ws.warm_error;
            return ws.warm_ok;
        }
        probe_fn = ws.probe_fn;
        count_fn = ws.count_fn;
        info_fn = ws.info_fn;
        store_getter_fn = ws.store_getter_fn;
    }

    bool ok = false;
    string local_err;
    if (probe_fn != nullptr) {
        char message[256];
        std::memset(message, 0, sizeof(message));
        if (probe_fn(device_index, message, sizeof(message))) {
            ok = true;
        } else if (message[0] != '\0') {
            local_err = message;
        }
    }

    int32_t dev_count = ok ? 1 : 0;
    if (ok && count_fn != nullptr) {
        int32_t queried = 0;
        if (count_fn(&queried) == 0 && queried >= 0) {
            dev_count = queried;
        }
    }
    TenzzaDeviceInfo queried_info;
    std::memset(&queried_info, 0, sizeof(queried_info));
    bool got_device_info = false;
    if (ok && info_fn != nullptr) {
        if (info_fn(device_index, &queried_info) == TENZZA_OK) {
            got_device_info = true;
        }
    }
    const TenzzaColumnStoreAPI *sapi =
        (ok && store_getter_fn != nullptr) ? store_getter_fn() : nullptr;

    std::lock_guard<std::mutex> guard(ws.lock);
    if (ok) {
        if (!ws.store_api_resolved && sapi != nullptr) {
            ws.cached_store_api.store(sapi, std::memory_order_release);
            ws.store_api_resolved = true;
        }
        if (got_device_info) {
            ws.cached_device_info = queried_info;
            ws.has_cached_device_info = true;
        }
        ws.warm_probed = true;
        ws.warm_ok = true;
        ws.warm_error.clear();
        ws.load_state = EngineLoadState::LOADED;
        ws.load_error.clear();
        ws.cached_device_count_atomic.store(static_cast<uint32_t>(dev_count),
                                            std::memory_order_release);
        ws.warm_ready_atomic.store(true, std::memory_order_release);
        error.clear();
        return true;
    }

    ws.warm_probed = true;
    ws.warm_ok = false;
    ws.warm_error = local_err.empty() ? "GPU engine backend is unavailable" : local_err;
    ws.load_state = ClassifyProbeFailure(ws.warm_error);
    ws.load_error = ws.warm_error;
    error = ws.warm_error;
    return false;
}

#endif // defined(__linux__) || defined(__APPLE__)

} // namespace

std::string ResolveTenzzaEngineCacheDir() {
#if defined(__linux__) || defined(__APPLE__)
    const char *env_cache = std::getenv("TENZZA_CACHE_DIR");
    if (env_cache != nullptr && env_cache[0] != '\0') {
        const std::string cand = StripTrailingSlashes(env_cache) + "/engines";
        if (IsDirWritableOrCreatable(cand)) {
            return cand;
        }
    }
    const char *home = std::getenv("HOME");
    if (home != nullptr && home[0] != '\0') {
        const std::string home_clean = StripTrailingSlashes(home);
        if (home_clean != "/") {
            const std::string cand = home_clean + "/.tenzza/engines";
            if (IsDirWritableOrCreatable(cand)) {
                return cand;
            }
        }
    }
    const char *xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg != nullptr && xdg[0] != '\0') {
        const std::string cand = StripTrailingSlashes(xdg) + "/tenzza/engines";
        if (IsDirWritableOrCreatable(cand)) {
            return cand;
        }
    }
    const std::string tmp_root =
        "/tmp/tenzza-" + std::to_string(static_cast<unsigned long>(::geteuid()));
    struct stat lst;
    if (::lstat(tmp_root.c_str(), &lst) == 0) {
        // Fail closed if /tmp/tenzza-<uid> is a symlink, owned by another user,
        // or group/world-writable.
        if (!S_ISDIR(lst.st_mode) || lst.st_uid != ::geteuid() || (lst.st_mode & 0022) != 0 ||
            ::access(tmp_root.c_str(), W_OK | X_OK) != 0) {
            return std::string();
        }
        const std::string tmp_engines = tmp_root + "/engines";
        struct stat eng_lst;
        if (::lstat(tmp_engines.c_str(), &eng_lst) == 0) {
            if (!S_ISDIR(eng_lst.st_mode) || eng_lst.st_uid != ::geteuid() ||
                (eng_lst.st_mode & 0022) != 0 ||
                ::access(tmp_engines.c_str(), W_OK | X_OK) != 0) {
                return std::string();
            }
        } else if (errno != ENOENT) {
            return std::string();
        }
        return tmp_engines;
    }
    if (errno == ENOENT && ::access("/tmp", W_OK | X_OK) == 0) {
        return tmp_root + "/engines";
    }
    return std::string();
#else
    return std::string();
#endif
}

#if !defined(_WIN32)
std::vector<std::string> BuildEngineLibraryCandidates(const void *anchor_addr,
                                                      bool include_bare_soname) {
    std::vector<std::string> out;
    // 1. Explicit override: fail closed (never fall through to stale dev or cache libraries).
    const char *explicit_lib = std::getenv("TENZZA_ENGINE_LIBRARY");
    if (explicit_lib != nullptr && explicit_lib[0] != '\0') {
        out.push_back(std::string(explicit_lib));
        return out;
    }

    const std::string lib_name(TenzzaEngineLibraryFileName());
    const std::string mod_dir = ResolveModuleDirectoryFromAnchor(anchor_addr);

    // 2. Same directory as tenzza.duckdb_extension.
    if (!mod_dir.empty()) {
        out.push_back(mod_dir + "/" + lib_name);
    }

    // 3. User engine cache: <cache_dir>/v<major>.<minor>/<backend>/libtenzza_engine.{so,dylib}
    const std::string cache_dir = ResolveTenzzaEngineCacheDir();
    if (!cache_dir.empty()) {
        const std::string abi_dir = "v" + std::to_string(TENZZA_ABI_VERSION) + "." +
                                    std::to_string(TENZZA_ABI_MINOR);
#if defined(__APPLE__)
        static const char *const kBackends[] = {"metal", "cuda", "rocm"};
#else
        const bool prefer_rocm =
            (::access("/dev/kfd", F_OK) == 0) &&
            (::access("/dev/nvidiactl", F_OK) != 0) &&
            (::access("/dev/nvidia0", F_OK) != 0) &&
            (::access("/dev/dxg", F_OK) != 0);
        const char *const kBackendsCudaFirst[] = {"cuda", "rocm", "metal"};
        const char *const kBackendsRocmFirst[] = {"rocm", "cuda", "metal"};
        const char *const *kBackends = prefer_rocm ? kBackendsRocmFirst : kBackendsCudaFirst;
#endif
        for (size_t i = 0; i < 3u; ++i) {
            out.push_back(cache_dir + "/" + abi_dir + "/" + kBackends[i] + "/" + lib_name);
        }
    }

    // 4. Dev build relative paths (engine/build/...).
    if (!mod_dir.empty()) {
        out.push_back(mod_dir + "/../../../../../engine/build/" + lib_name);
        out.push_back(mod_dir + "/../../../../engine/build/" + lib_name);
        out.push_back(mod_dir + "/../../../engine/build/" + lib_name);
        out.push_back(mod_dir + "/../../engine/build/" + lib_name);
    }
    out.push_back("engine/build/" + lib_name);

    // 5. Bare soname / @loader_path/.
    if (include_bare_soname) {
        out.push_back(lib_name);
#ifdef __APPLE__
        out.push_back("@loader_path/" + lib_name);
#endif
    }
    return out;
}
#endif

ErasedEngineFn ResolveEngineSymbolRaw(const char *name) {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
#ifdef TENZZA_EMBEDDED_ENGINE
    if (!ws.engine_loaded_atomic.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> exec_guard(ws.warm_exec_lock);
        if (!EnsureEngineLibraryLoadedUnderExecLock(ws)) {
            return nullptr;
        }
    }
    return LookupEmbeddedEngineSymbol(name);
#else
    void *h = nullptr;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.handle != nullptr) {
            h = ws.handle;
        } else if (ws.load_attempted) {
            return nullptr;
        }
    }
    if (h != nullptr) {
        return ResolveErasedFromHandle(h, name);
    }
    {
        std::lock_guard<std::mutex> exec_guard(ws.warm_exec_lock);
        if (!EnsureEngineLibraryLoadedUnderExecLock(ws)) {
            return nullptr;
        }
        std::lock_guard<std::mutex> guard(ws.lock);
        h = ws.handle;
    }
    return ResolveErasedFromHandle(h, name);
#endif
#else
    return nullptr;
#endif
}

ErasedEngineFn ResolveEngineSymbolIfLoadedRaw(const char *name) {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
#ifdef TENZZA_EMBEDDED_ENGINE
    if (ws.engine_loaded_atomic.load(std::memory_order_acquire)) {
        return LookupEmbeddedEngineSymbol(name);
    }
    // Strictly observer-safe before first lazy GPU probe/query: allow pure
    // thread-local and ABI-version getters without flipping IsEngineLoadedNow()
    // or initializing GPU state.
    return LookupEmbeddedEngineSymbolColdSafe(name);
#else
    void *h = nullptr;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        h = ws.handle;
    }
    if (h != nullptr) {
        return ResolveErasedFromHandle(h, name);
    }
#ifdef RTLD_NOLOAD
    // Cold-start RTLD_NOLOAD probe: finds symbols in an already-mapped engine DSO
    // (e.g. pre-loaded via ctypes.CDLL) without ever mapping an unmapped library.
    const std::vector<std::string> candidates = EngineLibraryCandidates(true);
    for (size_t i = 0; i < candidates.size(); ++i) {
        void *noload_h = dlopen(candidates[i].c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (noload_h != nullptr) {
            ErasedEngineFn fn = ResolveErasedFromHandle(noload_h, name);
            dlclose(noload_h);
            if (fn != nullptr) {
                return fn;
            }
        }
    }
#endif
    return nullptr;
#endif
#else
    return nullptr;
#endif
}

void RegisterEngineLoaderResetCallback(void (*cb)()) {
    if (cb == nullptr) {
        return;
    }
    auto &reg = GetResetCallbackRegistry();
    std::lock_guard<std::mutex> guard(reg.mu);
    if (std::find(reg.callbacks.begin(), reg.callbacks.end(), cb) == reg.callbacks.end()) {
        reg.callbacks.push_back(cb);
    }
}

void ResetFailedEngineLoaders() {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
    WaitForInFlightAsyncWarm(ws);
    {
        std::lock_guard<std::mutex> exec_guard(ws.warm_exec_lock);
        std::lock_guard<std::mutex> guard(ws.lock);
        ++ws.reset_epoch;
        // NEVER dlclose() an already-loaded CUDA/HIP handle!
        if (!ws.library_loaded) {
            ws.load_attempted = false;
            ws.path.clear();
            ws.load_state = EngineLoadState::UNPROBED;
            ws.loaded_abi_major = 0u;
            ws.loaded_abi_minor = 0u;
            ws.load_error.clear();
            ws.warm_probed = false;
            ws.warm_ok = false;
            ws.warm_error.clear();
            if (!ws.async_in_flight) {
                ws.async_future = std::shared_future<bool>();
            }
            ws.cached_store_api.store(nullptr, std::memory_order_release);
            ws.store_api_resolved = false;
            ws.cached_tzdb_api.store(nullptr, std::memory_order_release);
            ws.tzdb_api_resolved.store(false, std::memory_order_release);
            ws.cached_local_dict_api.store(nullptr, std::memory_order_release);
            ws.local_dict_api_resolved.store(false, std::memory_order_release);
            ws.has_cached_device_info = false;
            std::memset(&ws.cached_device_info, 0, sizeof(ws.cached_device_info));
        } else {
            if (!ws.warm_ok) {
                ws.warm_probed = false;
                if (!ws.async_in_flight) {
                    ws.async_future = std::shared_future<bool>();
                }
            }
            if (ws.cached_tzdb_api.load(std::memory_order_acquire) == nullptr) {
                ws.tzdb_api_resolved.store(false, std::memory_order_release);
            }
            if (ws.cached_local_dict_api.load(std::memory_order_acquire) == nullptr) {
                ws.local_dict_api_resolved.store(false, std::memory_order_release);
            }
        }
    }
#endif
    InvokeRegisteredResetCallbacks();
}

void ReloadEngineLoaderForTesting() {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
    WaitForInFlightAsyncWarm(ws);
    {
        std::lock_guard<std::mutex> exec_guard(ws.warm_exec_lock);
        std::lock_guard<std::mutex> guard(ws.lock);
        ++ws.reset_epoch;
        if (ws.handle != nullptr) {
            // Retire without dlclose() so CUDA/HIP static state stays safe across test reloads.
            ws.retired_handles.push_back(ws.handle);
            ws.handle = nullptr;
        }
        ws.library_loaded = false;
        ws.load_attempted = false;
        ws.path.clear();
        ws.load_state = EngineLoadState::UNPROBED;
        ws.loaded_abi_major = 0u;
        ws.loaded_abi_minor = 0u;
        ws.load_error.clear();
        ws.probe_fn = nullptr;
        ws.count_fn = nullptr;
        ws.info_fn = nullptr;
        ws.warmup_fn = nullptr;
        ws.store_getter_fn = nullptr;
        ws.warm_probed = false;
        ws.warm_ok = false;
        ws.warm_error.clear();
        if (!ws.async_in_flight) {
            ws.async_future = std::shared_future<bool>();
        }
        ws.engine_loaded_atomic.store(false, std::memory_order_release);
        ws.warm_ready_atomic.store(false, std::memory_order_release);
        ws.cached_device_count_atomic.store(0u, std::memory_order_release);
        ws.cached_store_api.store(nullptr, std::memory_order_release);
        ws.store_api_resolved = false;
        ws.cached_tzdb_api.store(nullptr, std::memory_order_release);
        ws.tzdb_api_resolved.store(false, std::memory_order_release);
        ws.cached_local_dict_api.store(nullptr, std::memory_order_release);
        ws.local_dict_api_resolved.store(false, std::memory_order_release);
        ws.has_cached_device_info = false;
        std::memset(&ws.cached_device_info, 0, sizeof(ws.cached_device_info));
    }
#endif
    InvokeRegisteredResetCallbacks();
}

EngineLoadDiagnostics GetEngineLoadDiagnostics() {
    EngineLoadDiagnostics diag;
    diag.embedded_mode = IsEmbeddedEngineBuild();
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
    std::lock_guard<std::mutex> guard(ws.lock);
    diag.state = ws.load_state;
    diag.library_loaded = ws.library_loaded;
    diag.has_device_info = ws.has_cached_device_info;
    diag.loaded_abi_major = ws.loaded_abi_major;
    diag.loaded_abi_minor = ws.loaded_abi_minor;
    diag.loaded_path = ws.path;
    diag.error_message = !ws.load_error.empty() ? ws.load_error : ws.warm_error;
    if (ws.has_cached_device_info) {
        diag.backend_kind = ws.cached_device_info.backend_kind;
        diag.total_vram_bytes = ws.cached_device_info.total_vram_bytes;
        diag.device_name = std::string(ws.cached_device_info.name);
    }
#endif
    return diag;
}

std::string GetLoadedEngineLibraryPath() {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
    std::lock_guard<std::mutex> guard(ws.lock);
    return ws.library_loaded ? ws.path : std::string();
#else
    return std::string();
#endif
}

bool TryGetCachedEngineDeviceInfo(TenzzaDeviceInfo &out) {
    std::memset(&out, 0, sizeof(out));
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
    std::lock_guard<std::mutex> guard(ws.lock);
    if (!ws.has_cached_device_info) {
        return false;
    }
    out = ws.cached_device_info;
    return true;
#else
    return false;
#endif
}

void CacheEngineDeviceInfoIfLoaded(int32_t device_index) {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
    EngineDeviceInfoFn fn = nullptr;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (!ws.library_loaded || ws.has_cached_device_info || ws.info_fn == nullptr) {
            return;
        }
        fn = ws.info_fn;
    }
    TenzzaDeviceInfo info;
    std::memset(&info, 0, sizeof(info));
    if (fn(device_index, &info) == TENZZA_OK) {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.library_loaded) {
            ws.cached_device_info = info;
            ws.has_cached_device_info = true;
        }
    }
#else
    (void)device_index;
#endif
}

std::string FindExistingLocalEngineLibrary() {
#if defined(__linux__) || defined(__APPLE__)
#ifdef TENZZA_EMBEDDED_ENGINE
    return std::string("<embedded>");
#else
    const std::vector<std::string> candidates = EngineLibraryCandidates(false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        struct stat st;
        if (::stat(candidates[i].c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
            ::access(candidates[i].c_str(), R_OK) == 0) {
            return candidates[i];
        }
    }
    return std::string();
#endif
#else
    return std::string();
#endif
}

bool NativeEngineBackend::HasFastGpuDeviceNode() {
#if defined(__linux__)
    const bool has_dev = (::access("/dev/kfd", F_OK) == 0) ||
                         (::access("/dev/nvidiactl", F_OK) == 0) ||
                         (::access("/dev/nvidia0", F_OK) == 0) ||
                         (::access("/dev/dxg", F_OK) == 0);
    if (!has_dev) {
        return false;
    }
#ifdef TENZZA_EMBEDDED_ENGINE
    return true;
#else
    const std::vector<std::string> candidates = EngineLibraryCandidates(false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (::access(candidates[i].c_str(), R_OK) == 0) {
            return true;
        }
    }
    return false;
#endif
#elif defined(__APPLE__)
#ifdef TENZZA_EMBEDDED_ENGINE
#if defined(__aarch64__) || defined(__arm64__)
    return true;
#else
    return false;
#endif
#else
    const std::vector<std::string> candidates = EngineLibraryCandidates(false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (::access(candidates[i].c_str(), R_OK) == 0) {
            return true;
        }
    }
    return false;
#endif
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
    if ((ws.load_attempted && !ws.library_loaded) || ws.warm_probed || ws.warm_running ||
        ws.async_in_flight || (ws.async_future.valid() && ws.async_device_index == device_index)) {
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
        if (ws.library_loaded && ws.warm_probed) {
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
            if (ws.library_loaded && ws.warm_probed) {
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
    if (fn == nullptr) {
        return false;
    }
    if (fn(device_index, &info_out) != TENZZA_OK) {
        return false;
    }
    {
        auto &ws = GetEngineSingleton();
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.library_loaded) {
            ws.cached_device_info = info_out;
            ws.has_cached_device_info = true;
        }
    }
    return true;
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
    if (fn != nullptr) {
        return fn() == 0;
    }
    if (const auto *api = FastGpuColumnStoreAPI()) {
        if (api->warmup_runtime != nullptr) {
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
    if (cached != nullptr) {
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
    if (cached != nullptr) {
        return cached;
    }
    EngineColumnStoreGetterFn getter = nullptr;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.store_api_resolved) {
            return ws.cached_store_api.load(std::memory_order_relaxed);
        }
        if (ws.library_loaded) {
            getter = ws.store_getter_fn;
        }
    }
    const auto *api = (getter != nullptr) ? getter() : nullptr;
    std::lock_guard<std::mutex> guard(ws.lock);
    if (!ws.store_api_resolved && ws.library_loaded) {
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
        return ws.cached_tzdb_api.load(std::memory_order_acquire);
    }

    uint64_t epoch_before = 0u;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.tzdb_api_resolved.load(std::memory_order_acquire)) {
            return ws.cached_tzdb_api.load(std::memory_order_acquire);
        }
        epoch_before = ws.reset_epoch;
    }

    // Resolve through the single central engine manager (no duplicate dlopen).
    // Works in both sidecar mode (including CPU-only hosts with libtenzza_engine.{so,dylib}
    // present for CPU TZDB codecs) and embedded mode.
    TenzzaTzdbCodecAPI resolved;
    resolved.encode_fixed_batch = ResolveEngineSymbol<TenzzaTzdbCodecAPI::EncodeFixedBatchFn>(
        "tenzza_tzdb_encode_fixed_batch");
    resolved.encode_varchar_rg = ResolveEngineSymbol<TenzzaTzdbCodecAPI::EncodeVarcharRgFn>(
        "tenzza_tzdb_encode_varchar_rg");
    resolved.decode_fixed_batch = ResolveEngineSymbol<TenzzaTzdbCodecAPI::DecodeFixedBatchFn>(
        "tenzza_tzdb_decode_fixed_batch");
    resolved.decode_varchar_batch = ResolveEngineSymbol<TenzzaTzdbCodecAPI::DecodeVarcharBatchFn>(
        "tenzza_tzdb_decode_varchar_batch");
    resolved.compress_outer_blob = ResolveEngineSymbol<TenzzaTzdbCodecAPI::CompressOuterBlobFn>(
        "tenzza_tzdb_compress_outer_blob");
    resolved.cpu_block_decompress = ResolveEngineSymbol<TenzzaTzdbCodecAPI::CpuBlockDecompressFn>(
        "tenzza_cpu_block_decompress");
    resolved.cpu_decompress_outer = ResolveEngineSymbol<TenzzaTzdbCodecAPI::CpuDecompressOuterFn>(
        "tenzza_cpu_tzdb_decompress_outer");
    resolved.cpu_decode_fixed_chunk =
        ResolveEngineSymbol<TenzzaTzdbCodecAPI::CpuDecodeFixedChunkFn>(
            "tenzza_cpu_tzdb_decode_fixed_chunk");
    resolved.cpu_decode_varchar_chunk =
        ResolveEngineSymbol<TenzzaTzdbCodecAPI::CpuDecodeVarcharChunkFn>(
            "tenzza_cpu_tzdb_decode_varchar_chunk");

    const bool any_resolved =
        resolved.encode_fixed_batch != nullptr || resolved.encode_varchar_rg != nullptr ||
        resolved.decode_fixed_batch != nullptr || resolved.decode_varchar_batch != nullptr ||
        resolved.compress_outer_blob != nullptr || resolved.cpu_block_decompress != nullptr ||
        resolved.cpu_decompress_outer != nullptr || resolved.cpu_decode_fixed_chunk != nullptr ||
        resolved.cpu_decode_varchar_chunk != nullptr;

    std::lock_guard<std::mutex> guard(ws.lock);
    if (!ws.tzdb_api_resolved.load(std::memory_order_acquire)) {
        if (!any_resolved && ws.reset_epoch != epoch_before) {
            return nullptr;
        }
        if (any_resolved) {
            ws.tzdb_api = resolved;
        }
        ws.cached_tzdb_api.store(any_resolved ? &ws.tzdb_api : nullptr, std::memory_order_release);
        ws.tzdb_api_resolved.store(true, std::memory_order_release);
    }
    return ws.cached_tzdb_api.load(std::memory_order_acquire);
#else
    return nullptr;
#endif
}

const TenzzaLocalDictWeightsAPI *NativeEngineBackend::LocalDictWeightsAPI() {
#if defined(__linux__) || defined(__APPLE__)
    auto &ws = GetEngineSingleton();
    if (ws.local_dict_api_resolved.load(std::memory_order_acquire)) {
        return ws.cached_local_dict_api.load(std::memory_order_acquire);
    }

    uint64_t epoch_before = 0u;
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.local_dict_api_resolved.load(std::memory_order_acquire)) {
            return ws.cached_local_dict_api.load(std::memory_order_acquire);
        }
        epoch_before = ws.reset_epoch;
    }

    if (!FastGpuColumnStoreAPI()) {
        return nullptr;
    }

    TenzzaLocalDictWeightsAPI resolved;
    resolved.prepare = ResolveEngineSymbol<TenzzaLocalDictWeightsAPI::PrepareFn>(
        "tenzza_storage_local_dict_weights_prepare");
    resolved.materialize = ResolveEngineSymbol<TenzzaLocalDictWeightsAPI::MaterializeFn>(
        "tenzza_storage_local_dict_weights_materialize");
    resolved.destroy = ResolveEngineSymbol<TenzzaLocalDictWeightsAPI::DestroyFn>(
        "tenzza_storage_local_dict_weights_destroy");
    const bool avail = resolved.Complete();

    std::lock_guard<std::mutex> guard(ws.lock);
    if (!ws.local_dict_api_resolved.load(std::memory_order_acquire)) {
        if (!avail && ws.reset_epoch != epoch_before) {
            return nullptr;
        }
        if (avail) {
            ws.local_dict_api = resolved;
        }
        ws.cached_local_dict_api.store(avail ? &ws.local_dict_api : nullptr,
                                       std::memory_order_release);
        ws.local_dict_api_resolved.store(true, std::memory_order_release);
    }
    return ws.cached_local_dict_api.load(std::memory_order_acquire);
#else
    return nullptr;
#endif
}

bool NativeEngineBackend::HasLocalDictWeightsApi() {
    return LocalDictWeightsAPI() != nullptr;
}

} // namespace tenzza
} // namespace duckdb
