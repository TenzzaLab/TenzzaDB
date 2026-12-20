// SPDX-License-Identifier: Apache-2.0
// Explicit per-device GPU runtime context encapsulating GpuDeviceProfile (with UMA flag),
// HostSpillManager, and MemoryArbitrator. Portable across NVIDIA CUDA and AMD ROCm HIP.
#pragma once

#include "runtime/gpu_device_profile.hpp"
#include "runtime/host_spill.hpp"
#include "runtime/memory_arbitrator.hpp"

#include <cstdint>
#include <functional>

namespace tenzza::runtime {

class DeviceContext {
public:
    explicit DeviceContext(int32_t device_id);
    ~DeviceContext() = default;

    DeviceContext(const DeviceContext &) = delete;
    DeviceContext &operator=(const DeviceContext &) = delete;

    int32_t DeviceId() const noexcept { return device_id_; }
    const hw::GpuDeviceProfile &Profile() const noexcept { return profile_; }
    bool IsUnifiedMemory() const noexcept { return profile_.unified_memory != 0u; }
    uint64_t TotalVramBytes() const noexcept { return profile_.total_vram_bytes; }

    HostSpillManager &SpillManager() noexcept { return spill_manager_; }
    const HostSpillManager &SpillManager() const noexcept { return spill_manager_; }

    MemoryArbitrator &Arbitrator() noexcept { return arbitrator_; }
    const MemoryArbitrator &Arbitrator() const noexcept { return arbitrator_; }

private:
    int32_t device_id_ = 0;
    hw::GpuDeviceProfile profile_{};
    HostSpillManager spill_manager_;
    MemoryArbitrator arbitrator_;
};

// Returns the immortal per-device context for `device_id`.
DeviceContext &GetDeviceContext(int32_t device_id = 0);

// Invokes `fn` on every instantiated DeviceContext (safe outside internal locks).
void ForEachDeviceContext(const std::function<void(DeviceContext &)> &fn);

} // namespace tenzza::runtime
