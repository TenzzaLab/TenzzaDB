// SPDX-License-Identifier: Apache-2.0
// Per-device GPU runtime context registry implementation (CUDA + ROCm HIP portable).
#include "runtime/device_context.hpp"

#include <array>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tenzza::runtime {
namespace {

struct DeviceContextRegistry {
    static constexpr int32_t kFastSlots = 16;
    std::mutex mu;
    std::array<std::atomic<DeviceContext *>, kFastSlots> fast{};
    std::unordered_map<int32_t, DeviceContext *> overflow;

    DeviceContextRegistry() {
        for (auto &slot : fast) {
            slot.store(nullptr, std::memory_order_relaxed);
        }
    }
};

// Immortal singleton avoids GPU runtime teardown races during process exit.
DeviceContextRegistry &GetRegistry() {
    static auto *reg = new DeviceContextRegistry();
    return *reg;
}

} // namespace

DeviceContext::DeviceContext(int32_t device_id)
    : device_id_(device_id),
      profile_(hw::GetGpuDeviceProfile(device_id)),
      spill_manager_(device_id, profile_),
      arbitrator_(device_id, profile_, spill_manager_) {}

DeviceContext &GetDeviceContext(int32_t device_id) {
    if (device_id < 0) {
        int cur = 0;
        if (hipGetDevice(&cur) == hipSuccess && cur >= 0) {
            device_id = static_cast<int32_t>(cur);
        } else {
            (void)hipGetLastError();
            device_id = 0;
        }
    }
    auto &reg = GetRegistry();
    if (device_id < DeviceContextRegistry::kFastSlots) {
        const auto idx = static_cast<size_t>(device_id);
        if (DeviceContext *existing = reg.fast[idx].load(std::memory_order_acquire)) {
            return *existing;
        }
        std::lock_guard<std::mutex> lk(reg.mu);
        if (DeviceContext *existing = reg.fast[idx].load(std::memory_order_relaxed)) {
            return *existing;
        }
        auto *created = new DeviceContext(device_id);
        reg.fast[idx].store(created, std::memory_order_release);
        return *created;
    }

    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.overflow.find(device_id);
    if (it != reg.overflow.end()) {
        return *it->second;
    }
    auto *created = new DeviceContext(device_id);
    reg.overflow.emplace(device_id, created);
    return *created;
}

void ForEachDeviceContext(const std::function<void(DeviceContext &)> &fn) {
    if (!fn) return;
    std::vector<DeviceContext *> contexts;
    auto &reg = GetRegistry();
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        for (int32_t i = 0; i < DeviceContextRegistry::kFastSlots; ++i) {
            if (DeviceContext *ctx = reg.fast[static_cast<size_t>(i)].load(std::memory_order_acquire)) {
                contexts.push_back(ctx);
            }
        }
        for (const auto &kv : reg.overflow) {
            if (kv.second != nullptr) {
                contexts.push_back(kv.second);
            }
        }
    }
    for (DeviceContext *ctx : contexts) {
        fn(*ctx);
    }
}

} // namespace tenzza::runtime
