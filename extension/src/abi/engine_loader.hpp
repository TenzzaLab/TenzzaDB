// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Local-dict weights API probe changes: MITNAR-1.0, TenzzaLab 2026.
// Slim native engine C ABI loader & cross-platform library discovery (strict -std=c++11).
// Supports Linux (.so), macOS Apple Silicon (.dylib), and lazy initialization.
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

inline std::vector<std::string> BuildEngineLibraryCandidates(const void *anchor_addr,
                                                             bool include_bare_soname) {
    std::vector<std::string> out;
    const char *explicit_lib = std::getenv("TENZZA_ENGINE_LIBRARY");
    if (explicit_lib != nullptr && explicit_lib[0] != '\0') {
        out.push_back(std::string(explicit_lib));
        return out;
    }
    const std::string lib_name(TenzzaEngineLibraryFileName());
    const std::string mod_dir = ResolveModuleDirectoryFromAnchor(anchor_addr);
    if (!mod_dir.empty()) {
        out.push_back(mod_dir + "/" + lib_name);
        out.push_back(mod_dir + "/../../../../../engine/build/" + lib_name);
        out.push_back(mod_dir + "/../../../../engine/build/" + lib_name);
        out.push_back(mod_dir + "/../../../engine/build/" + lib_name);
        out.push_back(mod_dir + "/../../engine/build/" + lib_name);
    }
    out.push_back("engine/build/" + lib_name);
    if (include_bare_soname) {
        out.push_back(lib_name);
#ifdef __APPLE__
        out.push_back("@loader_path/" + lib_name);
#endif
    }
    return out;
}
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
    // (/dev/kfd, /dev/nvidiactl, /dev/nvidia0, /dev/dxg) AND readable libtenzza_engine.so;
    // on macOS verifies readable libtenzza_engine.dylib. NEVER calls dlopen or GPU drivers.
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
