// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Local-dict weights API probe changes: MITNAR-1.0, TenzzaLab 2026.
// Central native engine C ABI handle, symbol resolution, and cross-platform library
// discovery manager (strict -std=c++11).
// Supports sidecar (.so/.dylib) and compile-time embedded (TENZZA_EMBEDDED_ENGINE) builds
// with strict lazy GPU initialization and observer-safe probes.
#pragma once

#include "duckdb/common/common.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_version.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

// Erased C ABI function pointer type (function-pointer type rather than void* so
// casts remain strictly ISO C++11 / Apple Clang -Wpedantic clean).
typedef void (*ErasedEngineFn)();

enum class EngineLoadState : uint8_t {
    UNPROBED = 0,
    LOADED = 1,
    NO_GPU_DEVICE = 2,
    ENGINE_NOT_INSTALLED = 3,
    ENGINE_ABI_MISMATCH = 4,
    DRIVER_UNSUPPORTED = 5,
    ENGINE_DOWNLOAD_FAILED = 6
};

struct EngineLoadDiagnostics {
    EngineLoadState state;
    bool embedded_mode;
    bool library_loaded;
    bool has_device_info;
    uint32_t expected_abi_major;
    uint32_t expected_abi_minor;
    uint32_t loaded_abi_major;
    uint32_t loaded_abi_minor;
    int32_t backend_kind;
    uint64_t total_vram_bytes;
    std::string device_name;
    std::string loaded_path;
    std::string error_message;

    EngineLoadDiagnostics()
        : state(EngineLoadState::UNPROBED),
          embedded_mode(false),
          library_loaded(false),
          has_device_info(false),
          expected_abi_major(TENZZA_ABI_VERSION),
          expected_abi_minor(TENZZA_ABI_MINOR),
          loaded_abi_major(0u),
          loaded_abi_minor(0u),
          backend_kind(TENZZA_BACKEND_UNKNOWN),
          total_vram_bytes(0u) {}
};

// Returns true iff this extension was compiled with TENZZA_EMBEDDED_ENGINE.
bool IsEmbeddedEngineBuild();

// Compile-time static symbol table lookup over all 199 frozen C ABI exports
// (defined in embedded_symbol_table.cpp; returns nullptr in sidecar builds).
ErasedEngineFn LookupEmbeddedEngineSymbol(const char *name);

// Observer-safe embedded lookup restricted to pure non-GPU-initializing getters
// (e.g. ABI version and thread-local runtime state accessors) before first GPU init.
ErasedEngineFn LookupEmbeddedEngineSymbolColdSafe(const char *name);

// Central symbol resolver: loads the singleton engine library lazily on first call in
// sidecar mode (verifying tenzza_prim_abi_version() == TENZZA_ABI_VERSION and core
// symbol tenzza_device_available), or resolves from the compile-time static table in
// embedded mode (flipping IsEngineLoadedNow() to true on first lazy resolution).
ErasedEngineFn ResolveEngineSymbolRaw(const char *name);

template <typename Fn>
inline Fn ResolveEngineSymbol(const char *name) {
    static_assert(sizeof(Fn) == sizeof(ErasedEngineFn),
                  "Function pointer size mismatch in ResolveEngineSymbol");
    ErasedEngineFn raw = ResolveEngineSymbolRaw(name);
    Fn out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}

// Strictly observer-safe symbol resolver: NEVER maps an unmapped library and NEVER
// initializes GPU state. In sidecar mode, resolves from the singleton handle if loaded,
// otherwise performs an RTLD_NOLOAD check against candidate paths for already-mapped
// engine libraries. In embedded mode, resolves from the static table without activating
// or initializing the GPU (restricted to cold-safe getters while IsEngineLoadedNow() is false).
ErasedEngineFn ResolveEngineSymbolIfLoadedRaw(const char *name);

template <typename Fn>
inline Fn ResolveEngineSymbolIfLoaded(const char *name) {
    static_assert(sizeof(Fn) == sizeof(ErasedEngineFn),
                  "Function pointer size mismatch in ResolveEngineSymbolIfLoaded");
    ErasedEngineFn raw = ResolveEngineSymbolIfLoadedRaw(name);
    Fn out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}

// Registers an idempotent reset callback invoked by ResetFailedEngineLoaders() to clear
// negative/unloaded caches across ABI, storage, and executor loaders after runtime install.
void RegisterEngineLoaderResetCallback(void (*cb)());

// Invalidates negative/unloaded engine loader caches across the central handle manager and
// all registered subsystem loaders. NEVER calls dlclose() on an already-loaded CUDA/HIP handle.
void ResetFailedEngineLoaders();

// Test-only helper: detaches the central singleton state (retiring any prior handle without
// dlclose) so unit tests exercising $TENZZA_ENGINE_LIBRARY overrides can cleanly re-probe.
void ReloadEngineLoaderForTesting();

// Observer-safe snapshot of structured load state, loaded path, ABI, and last error.
// NEVER triggers dlopen or GPU initialization.
EngineLoadDiagnostics GetEngineLoadDiagnostics();

// Observer-safe path of the currently loaded engine library (empty if not loaded;
// "<embedded>" when activated in embedded mode). NEVER triggers dlopen.
std::string GetLoadedEngineLibraryPath();

// Strictly observer-safe read of cached TenzzaDeviceInfo from the last successful device probe.
// NEVER triggers dlopen or GPU driver initialization.
bool TryGetCachedEngineDeviceInfo(TenzzaDeviceInfo &out);

// Populates the cached TenzzaDeviceInfo ONLY if the engine library is already loaded in-process.
// NEVER triggers dlopen when the engine is not loaded.
void CacheEngineDeviceInfoIfLoaded(int32_t device_index);

// Passive filesystem check (::access R_OK only; ZERO dlopen / GPU / network) returning the first
// existing readable sidecar library path along the discovery order, or empty string if none exists.
std::string FindExistingLocalEngineLibrary();

// Resolves the writable per-user engine cache directory in order:
//   1. $TENZZA_CACHE_DIR/engines
//   2. ~/.tenzza/engines
//   3. $XDG_CACHE_HOME/tenzza/engines
//   4. /tmp/tenzza-<uid>/engines
// Checking directory writability / unset $HOME without mutating the filesystem.
std::string ResolveTenzzaEngineCacheDir();

inline const char *TenzzaEngineLibraryFileName() {
#if defined(__APPLE__)
    return "libtenzza_engine.dylib";
#elif defined(_WIN32)
    return "tenzza_engine.dll";
#else
    return "libtenzza_engine.so";
#endif
}

#if !defined(_WIN32)
inline std::string ResolveModuleDirectoryFromAnchor(const void *anchor_addr) {
    Dl_info info;
    std::memset(&info, 0, sizeof(info));
    if (!anchor_addr || !dladdr(anchor_addr, &info) || info.dli_fname == nullptr) {
        return std::string();
    }
    const std::string module_path(info.dli_fname);
    const size_t sep = module_path.find_last_of("/\\");
    return (sep == std::string::npos) ? std::string() : module_path.substr(0, sep);
}

// Deterministic sidecar discovery order:
//   1. $TENZZA_ENGINE_LIBRARY (explicit fail-closed override: returns ONLY this path)
//   2. Same directory as tenzza.duckdb_extension (ResolveModuleDirectoryFromAnchor)
//   3. User engine cache <cache_dir>/v<major>.<minor>/<backend>/libtenzza_engine.{so,dylib}
//   4. Dev build relative paths (engine/build/...)
//   5. Bare soname / @loader_path/ (when include_bare_soname is true)
std::vector<std::string> BuildEngineLibraryCandidates(const void *anchor_addr,
                                                      bool include_bare_soname);
#endif

struct TenzzaTzdbCodecAPI {
    typedef int32_t (*EncodeFixedBatchFn)(const TzdbFixedEncodeInput *, uint32_t, uint32_t,
                                          uint32_t, TenzzaStream, uint8_t *, size_t,
                                          TzdbChunkDesc *, size_t *);
    typedef int32_t (*EncodeVarcharRgFn)(const TzdbVarcharEncodeInput *, uint32_t, uint32_t,
                                         TenzzaStream, uint8_t *, size_t, TzdbChunkDesc *);
    typedef int32_t (*DecodeFixedBatchFn)(const TzdbFixedDecodeChunkDesc *, uint32_t,
                                          const uint8_t *, size_t, void *, size_t, uint64_t *,
                                          size_t, uint32_t, TenzzaStream);
    typedef int32_t (*DecodeVarcharBatchFn)(const TzdbVarcharDecodeChunkDesc *, uint32_t,
                                            const uint8_t *, size_t, TzdbVarcharDecodedBatchOut *,
                                            uint32_t, TenzzaStream);
    typedef int32_t (*CompressOuterBlobFn)(const uint8_t *, uint32_t, uint32_t, TenzzaStream,
                                           uint8_t *, size_t, uint8_t *, uint32_t *);
    typedef int32_t (*CpuBlockDecompressFn)(int32_t, const uint8_t *, uint32_t, uint8_t *,
                                            uint32_t, uint32_t *);
    typedef int32_t (*CpuDecompressOuterFn)(uint8_t, const uint8_t *, uint32_t, uint8_t *,
                                            uint32_t);
    typedef int32_t (*CpuDecodeFixedChunkFn)(const TzdbFixedDecodeChunkDesc *, const uint8_t *,
                                             void *, uint64_t *);
    typedef int32_t (*CpuDecodeVarcharChunkFn)(const TzdbVarcharDecodeChunkDesc *, const uint8_t *,
                                               uint32_t *, uint8_t *, size_t, uint64_t *,
                                               size_t *);

    EncodeFixedBatchFn encode_fixed_batch;
    EncodeVarcharRgFn encode_varchar_rg;
    DecodeFixedBatchFn decode_fixed_batch;
    DecodeVarcharBatchFn decode_varchar_batch;
    CompressOuterBlobFn compress_outer_blob;
    CpuBlockDecompressFn cpu_block_decompress;
    CpuDecompressOuterFn cpu_decompress_outer;
    CpuDecodeFixedChunkFn cpu_decode_fixed_chunk;
    CpuDecodeVarcharChunkFn cpu_decode_varchar_chunk;

    TenzzaTzdbCodecAPI()
        : encode_fixed_batch(nullptr),
          encode_varchar_rg(nullptr),
          decode_fixed_batch(nullptr),
          decode_varchar_batch(nullptr),
          compress_outer_blob(nullptr),
          cpu_block_decompress(nullptr),
          cpu_decompress_outer(nullptr),
          cpu_decode_fixed_chunk(nullptr),
          cpu_decode_varchar_chunk(nullptr) {}

    bool HasGpuEncode() const {
        return encode_fixed_batch != nullptr && encode_varchar_rg != nullptr;
    }

    bool HasGpuDecode() const {
        return decode_fixed_batch != nullptr && decode_varchar_batch != nullptr;
    }

    bool HasCpuDecode() const {
        return cpu_decompress_outer != nullptr && cpu_decode_fixed_chunk != nullptr &&
               cpu_decode_varchar_chunk != nullptr;
    }
};

struct TenzzaLocalDictWeightsAPI {
    typedef int32_t (*PrepareFn)(uint64_t, uint64_t, uint32_t, const uint64_t *, uint64_t,
                                 uint64_t, TenzzaLocalDictWeightsPlan *, void **, int32_t);
    typedef int32_t (*MaterializeFn)(void *, void *, uint32_t *, uint32_t *, uint64_t *,
                                     int64_t *, int32_t);
    typedef void (*DestroyFn)(void *);

    PrepareFn prepare;
    MaterializeFn materialize;
    DestroyFn destroy;

    TenzzaLocalDictWeightsAPI()
        : prepare(nullptr), materialize(nullptr), destroy(nullptr) {}

    bool Complete() const {
        return prepare != nullptr && materialize != nullptr && destroy != nullptr;
    }
};

class NativeEngineBackend {
public:
    NativeEngineBackend() = delete;
    NativeEngineBackend(const NativeEngineBackend &) = delete;
    NativeEngineBackend &operator=(const NativeEngineBackend &) = delete;

    // Fast (<0.01 ms) driver-free check: on Linux verifies GPU device node
    // (/dev/kfd, /dev/nvidiactl, /dev/nvidia0, /dev/dxg); on macOS verifies Apple Silicon.
    // In sidecar builds also verifies readable libtenzza_engine.{so,dylib}; in embedded
    // builds checks hardware availability only. NEVER calls dlopen or GPU drivers.
    static bool HasFastGpuDeviceNode();

    // Lock-free atomic read returning true iff libtenzza_engine.{so,dylib} is loaded.
    // NEVER calls dlopen or touches GPU drivers.
    static bool IsEngineLoadedNow();

    // Lock-free atomic read returning true iff WarmFastScan has already completed
    // successfully. NEVER calls dlopen or touches GPU drivers.
    static bool IsFastScanReadyNow();

    // Lock-free atomic read of cached GPU device count from the last successful probe (0 if unprobed).
    // NEVER calls dlopen or touches GPU drivers.
    static uint32_t CachedGpuDeviceCountNow();

    // Idempotently launches ONE background std::async warmup calling WarmFastScan
    // (dlopen + device probe) if not already ready or in flight.
    static void KickoffAsyncWarmFastScan(int32_t device_index);

    // Waits for any in-flight async warmup future (outside singleton mutex) and
    // falls back to synchronous warmup if none was started.
    static bool WaitAsyncWarmFastScan(int32_t device_index, string &error);

    // Runs the engine library device probe once (joining any in-flight async warmup).
    // Returns false when no engine library is installed or no GPU device is available.
    static bool WarmFastScan(int32_t device_index, string &error);

    // Queries hardware-agnostic device characteristics via tenzza_device_info (Apple Silicon UMA ready).
    static bool QueryDeviceInfo(int32_t device_index, TenzzaDeviceInfo &info_out);

    // Pre-warms runtime via tenzza_warmup_runtime or TenzzaColumnStoreAPI::warmup_runtime.
    static bool WarmupRuntime();

    // Process-wide single-instance 27-slot GPU column store API backed by libtenzza_engine.{so,dylib}
    // (reuses WarmFastScan's persistent handle to avoid RTLD_LOCAL split-brain).
    static const TenzzaColumnStoreAPI *FastGpuColumnStoreAPI();

    // Process-wide single-instance `.tzdb` codec API backed by libtenzza_engine.{so,dylib}.
    static const TenzzaTzdbCodecAPI *TzdbCodecAPI();

    // Process-wide single-instance local-dictionary weighted pre-aggregation C ABI table.
    static const TenzzaLocalDictWeightsAPI *LocalDictWeightsAPI();

    // Returns true iff libtenzza_engine.{so,dylib} exports all three local-dictionary
    // weighted pre-aggregation ABI entrypoints (prepare, materialize, destroy).
    static bool HasLocalDictWeightsApi();
};

} // namespace tenzza
} // namespace duckdb
