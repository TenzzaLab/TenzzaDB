// SPDX-License-Identifier: Apache-2.0
// Verified remote GPU engine auto-fetcher, hardware/driver prober, explicit SQL installer
// (CALL tenzza_install_engine), and strictly observer-safe diagnostic view (tenzza_engine_info)
// (strict -std=c++11; pure abi/ layer with zero executor/ or GPU SDK header dependencies).
#pragma once

#include "duckdb/common/common.hpp"
#include "tenzza_support.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
class ClientContext;
class Connection;

namespace tenzza {

enum class GpuProbeStatus : uint8_t {
    READY = 0,
    NO_GPU_DEVICE = 1,
    DRIVER_UNSUPPORTED = 2
};

struct GpuHardwareProbeResult {
    GpuProbeStatus status;
    std::string canonical_backend;            // "cuda", "rocm", "metal", or ""
    std::vector<std::string> remote_variants; // priority-ordered remote artifact variants
    int32_t driver_version;                   // e.g. 12060 for CUDA 12.6
    int32_t cc_major;
    int32_t cc_minor;
    std::string arch_tag;
    std::string detail;

    GpuHardwareProbeResult()
        : status(GpuProbeStatus::NO_GPU_DEVICE),
          driver_version(0),
          cc_major(0),
          cc_minor(0) {}
};

struct EngineReadinessResult {
    bool ready;
    TenzzaSupportCode code;
    std::string message;
    std::string backend;
    std::string installed_path;

    EngineReadinessResult()
        : ready(false), code(TenzzaSupportCode::NOT_EVALUATED) {}
};

// Returns true iff the current thread is actively executing inside the engine installer
// (used to prevent re-entrancy deadlocks when autoloading DuckDB extensions like httpfs).
bool IsEngineInstallerActiveOnCurrentThread();

// Probes live GPU hardware & driver capabilities via dlopen of libcuda.so.1 / libamdhip64.so
// (or Apple Silicon compile-time guard on macOS) with zero GPU SDK headers and zero network I/O.
GpuHardwareProbeResult ProbeGpuHardware();

// Ensures the native GPU compute engine is loaded, ABI-verified, and ready on `norm_device`.
// When `allow_auto_download` is true, `$TENZZA_ENGINE_LIBRARY` is unset, no local sidecar library
// exists, and `ProbeGpuHardware()` confirms supported GPU hardware, runs a single-flight,
// flock-serialized, SHA-256 + RSA-2048 verified download via DuckDB HTTPUtil (+ in-mutex httpfs
// autoload for https://) and streaming GZipFileSystem decompression.
bool EnsureEngineReady(ClientContext &context,
                       const string &norm_device,
                       bool allow_auto_download,
                       int32_t &gpu_dev_id_out,
                       EngineReadinessResult &readiness_out);

// Registers:
//   - CALL tenzza_install_engine(backend := 'auto', local_path := NULL,
//                                force := false, verify_checksum := true)
//   - SELECT * FROM tenzza_engine_info()   (strictly observer-safe, 10 columns)
void RegisterTenzzaEngineInstallerFunctions(const Connection &connection);

} // namespace tenzza
} // namespace duckdb
