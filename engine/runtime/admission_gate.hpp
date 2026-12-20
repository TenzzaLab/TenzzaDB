// SPDX-License-Identifier: Apache-2.0
// Per-device VRAM-aware GpuAdmissionGate: Fast Lane bypass, Heavy Lane quota reservation,
// Morsel Spill negotiation, and interruptible queued waits (<2ms cancel latency).
// Portable across NVIDIA CUDA and AMD ROCm HIP.
#pragma once

#include "tenzza_primitives_api.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace tenzza::runtime {

class GpuAdmissionGate {
public:
    explicit GpuAdmissionGate(int32_t device_id) noexcept;
    ~GpuAdmissionGate() = default;

    GpuAdmissionGate(const GpuAdmissionGate &) = delete;
    GpuAdmissionGate &operator=(const GpuAdmissionGate &) = delete;

    int32_t Acquire(const TenzzaAdmissionRequest &req, TenzzaAdmissionGrant *grant_out);
    int32_t Release(uint64_t grant_id);
    void GetStats(TenzzaAdmissionStats *stats_out) const;

private:
    struct ActiveGrant {
        uint64_t query_id = 0ULL;
        uint64_t reserved_bytes = 0ULL;
        uint8_t lane = static_cast<uint8_t>(TENZZA_ADMISSION_LANE_FAST);
    };

    struct HeadroomSnapshot {
        uint64_t total_vram = 0ULL;
        uint64_t explicit_budget = 0ULL;
        uint64_t base_headroom = 0ULL;
        uint64_t fast_lane_threshold = 0ULL;
        uint64_t min_morsel_quota = 0ULL;
    };

    HeadroomSnapshot QueryHeadroomOutsideLock() const;
    static uint64_t ComputeRecommendedMorselRows(uint64_t quota_bytes,
                                                 uint64_t explicit_budget) noexcept;
    uint64_t NextGrantIdLocked() noexcept;

    int32_t device_id_ = 0;
    mutable std::mutex mu_;
    std::condition_variable cv_;

    uint64_t next_grant_id_ = 1ULL;
    uint64_t active_fast_grants_ = 0ULL;
    uint64_t active_heavy_grants_ = 0ULL;
    uint64_t reserved_vram_bytes_ = 0ULL;
    std::unordered_map<uint64_t, ActiveGrant> active_grants_;

    uint64_t fast_lane_admitted_ = 0ULL;
    uint64_t heavy_lane_admitted_ = 0ULL;
    uint64_t morsel_spill_admitted_ = 0ULL;
    uint64_t queued_waiters_ = 0ULL;
    uint64_t total_wait_events_ = 0ULL;
    uint64_t cancelled_while_waiting_ = 0ULL;
};

// Returns the immortal per-device GpuAdmissionGate singleton.
GpuAdmissionGate &GetAdmissionGate(int32_t device_id = 0);

} // namespace tenzza::runtime
