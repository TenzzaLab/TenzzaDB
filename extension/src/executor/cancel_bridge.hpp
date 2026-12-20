// SPDX-License-Identifier: Apache-2.0
// Thin GPU Cancellation Bridge (~150 LOC):
// Mirrors DuckDB ClientContext::interrupted into a libtenzza_engine CancellationToken
// (Host std::atomic<bool> + zero-copy mapped device volatile uint32_t *d_abort_flag)
// so con.interrupt() / Ctrl-C aborts running GPU kernels, morsels, and queued admission waits
// in <2ms, releases 100% of MemoryArbitrator quotas, and raises standard DuckDB InterruptException.
// Strict -std=c++11.
#pragma once

#include <cstdint>

namespace duckdb {

class ClientContext;

namespace tenzza {

// RAII bridge active for the lifetime of a single GPU query execution.
// Automatically binds the CancellationToken to the current thread, watches ClientContext::interrupted
// with sub-millisecond responsiveness, and unbinds + destroys the token on scope exit.
class ScopedGpuCancelBridge {
public:
    ScopedGpuCancelBridge(const ClientContext &client, int32_t device_id);
    ~ScopedGpuCancelBridge();

    ScopedGpuCancelBridge(const ScopedGpuCancelBridge &) = delete;
    ScopedGpuCancelBridge &operator=(const ScopedGpuCancelBridge &) = delete;

    // Opaque libtenzza_engine cancellation token handle (0 if engine cancel ABI unavailable).
    uint64_t TokenHandle() const { return token_handle_; }

    // Synchronously checks ClientContext::interrupted; triggers GPU token and throws
    // DuckDB InterruptException immediately if interrupted.
    void CheckOrThrow() const;

    // Returns true if either DuckDB ClientContext::interrupted or GPU token is cancelled.
    bool IsCancelled() const;

private:
    const ClientContext &client_;
    int32_t device_id_;
    uint64_t token_handle_;
};

// RAII wrapper for VRAM-aware GpuAdmissionGate acquire/release with interruptible waiting.
class ScopedGpuAdmission {
public:
    ScopedGpuAdmission(const ClientContext &client,
                       int32_t device_id,
                       uint64_t query_id,
                       uint64_t estimated_vram_bytes,
                       uint64_t cancel_token_handle,
                       bool allow_morsel_spill = true);
    ~ScopedGpuAdmission();

    ScopedGpuAdmission(const ScopedGpuAdmission &) = delete;
    ScopedGpuAdmission &operator=(const ScopedGpuAdmission &) = delete;

    uint64_t GrantId() const { return grant_id_; }
    uint64_t GrantedVramBytes() const { return granted_vram_bytes_; }
    uint64_t RecommendedMorselRows() const { return recommended_morsel_rows_; }
    uint8_t Lane() const { return lane_; }
    bool UseMorselPipeline() const { return use_morsel_pipeline_; }

private:
    int32_t device_id_;
    uint64_t grant_id_;
    uint64_t granted_vram_bytes_;
    uint64_t recommended_morsel_rows_;
    uint8_t lane_;
    bool use_morsel_pipeline_;
};

} // namespace tenzza
} // namespace duckdb
