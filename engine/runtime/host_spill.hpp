// SPDX-License-Identifier: Apache-2.0
// Per-device two-tier GPU->Host->NVMe Spill Manager (CUDA + ROCm HIP portable).
// Tier 1: Pinned host RAM (hipHostMalloc / hipHostFree) up to TENZZA_HOST_SPILL_MAX_MB
//         (default min(16 GiB, host_ram / 4)); avoids pin bounce overhead on UMA.
// Tier 2: Unlinked temporary NVMe file (mkstemp + unlink + pwrite/pread) under
//         TENZZA_SPILL_DIR / TMPDIR / /tmp when pinned host cap is reached.
#pragma once

#include "tenzza_primitives_api.h"
#include "runtime/gpu_device_profile.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace tenzza::runtime {

class HostSpillManager {
public:
    HostSpillManager(int32_t device_id, const hw::GpuDeviceProfile &profile);
    ~HostSpillManager();

    HostSpillManager(const HostSpillManager &) = delete;
    HostSpillManager &operator=(const HostSpillManager &) = delete;

    int32_t SpillOut(const void *d_src, uint64_t bytes, TenzzaSpillHandle *handle_out);
    int32_t SpillIn(const TenzzaSpillHandle &handle, void *d_dst, int32_t dst_device_id);
    int32_t Release(const TenzzaSpillHandle &handle);

    uint64_t LiveBytes() const noexcept { return live_bytes_.load(std::memory_order_relaxed); }
    uint64_t PeakBytes() const noexcept { return peak_bytes_.load(std::memory_order_relaxed); }
    uint64_t SpillOutBytesTotal() const noexcept {
        return spill_out_bytes_total_.load(std::memory_order_relaxed);
    }
    uint64_t SpillInBytesTotal() const noexcept {
        return spill_in_bytes_total_.load(std::memory_order_relaxed);
    }
    uint64_t PinnedCapBytes() const noexcept;

    struct SpillEntry;

private:
    int32_t device_id_ = 0;
    hw::GpuDeviceProfile profile_{};
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::shared_ptr<SpillEntry>> entries_;
    uint64_t next_handle_id_ = 1ULL;
    uint64_t pinned_live_bytes_ = 0ULL;

    std::atomic<uint64_t> live_bytes_{0ULL};
    std::atomic<uint64_t> peak_bytes_{0ULL};
    std::atomic<uint64_t> spill_out_bytes_total_{0ULL};
    std::atomic<uint64_t> spill_in_bytes_total_{0ULL};
};

} // namespace tenzza::runtime
