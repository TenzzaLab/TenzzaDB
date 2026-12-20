// SPDX-License-Identifier: Apache-2.0
// Dynamic, hardware-agnostic GPU device profile & sizing helpers (CUDA + ROCm HIP).
#pragma once

#include "runtime/gpu_compat.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace tenzza::runtime::hw {

struct GpuDeviceProfile {
    uint64_t total_vram_bytes = 0ULL;
    uint64_t l2_cache_bytes = 4ULL << 20;
    uint32_t multiprocessor_count = 32u;
    uint32_t warp_size = 32u;
    uint32_t max_shared_mem_per_block = 48u << 10;

    // Target L2-resident partition working set: clamp(55% * L2, 2 MiB, 64 MiB).
    uint64_t L2PartitionTargetBytes() const noexcept {
        const uint64_t raw = (l2_cache_bytes / 100ULL) * 55ULL +
                             ((l2_cache_bytes % 100ULL) * 55ULL) / 100ULL;
        return std::clamp<uint64_t>(raw, 2ULL << 20, 64ULL << 20);
    }
    // Maximum L2-resident SIP Bloom filter size: clamp(L2 / 2, 1 MiB, 48 MiB).
    uint64_t SipBloomMaxBytes() const noexcept {
        return std::clamp<uint64_t>(l2_cache_bytes / 2ULL, 1ULL << 20, 48ULL << 20);
    }
    // Smooth hardware-agnostic MRU flat-unpack cache ceiling across small and large GPUs.
    uint64_t FixedCompMruCapBytes(uint64_t free_vram_bytes) const noexcept {
        if (total_vram_bytes == 0ULL) {
            return (free_vram_bytes > 0ULL)
                       ? std::min<uint64_t>(512ULL << 20, free_vram_bytes / 2ULL)
                       : (256ULL << 20);
        }
        const uint64_t free_term = std::min<uint64_t>(2ULL << 30, free_vram_bytes / 4ULL);
        uint64_t cap = std::min<uint64_t>(total_vram_bytes / 20ULL,
                                          std::max<uint64_t>(384ULL << 20, free_term));
        if (total_vram_bytes >= (4ULL << 30)) cap = std::max<uint64_t>(256ULL << 20, cap);
        return std::min<uint64_t>(cap, free_vram_bytes / 3ULL);
    }
    // Minimum safety VRAM reserve kept free for driver and concurrent launches.
    uint64_t ScratchReserveBytes() const noexcept {
        return (total_vram_bytes == 0ULL)
                   ? (512ULL << 20)
                   : std::min<uint64_t>(1536ULL << 20, total_vram_bytes / 8ULL);
    }
    // Safe transient operator scratch budget preserving at least ScratchReserveBytes() free.
    uint64_t ScratchSoftCapBytes(uint64_t free_vram_bytes) const noexcept {
        const uint64_t reserve = ScratchReserveBytes();
        return (free_vram_bytes > reserve) ? (free_vram_bytes - reserve) : 0ULL;
    }
};

namespace detail {

inline bool QueryDeviceProfile(int32_t device_id, GpuDeviceProfile &out) {
    out = GpuDeviceProfile{};
    int cur = -1;
    const bool have_cur = (hipGetDevice(&cur) == hipSuccess && cur >= 0);
    if (!have_cur) (void)hipGetLastError();
    const bool need_switch = (!have_cur || cur != device_id);
    if (need_switch && hipSetDevice(device_id) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    size_t free_b = 0u, total_b = 0u;
    const bool ok = (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u);
    if (ok) out.total_vram_bytes = static_cast<uint64_t>(total_b);
    else (void)hipGetLastError();

    auto attr = [device_id](hipDeviceAttribute_t a, int fb) -> int {
        int v = 0;
        if (hipDeviceGetAttribute(&v, a, device_id) == hipSuccess && v > 0) return v;
        (void)hipGetLastError();
        return fb;
    };
    out.l2_cache_bytes = static_cast<uint64_t>(attr(hipDeviceAttributeL2CacheSize, 4 << 20));
    out.multiprocessor_count =
        static_cast<uint32_t>(attr(hipDeviceAttributeMultiprocessorCount, 32));
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kDefaultWarp = 64;
#else
    constexpr int kDefaultWarp = 32;
#endif
    const int w = attr(hipDeviceAttributeWarpSize, kDefaultWarp);
    out.warp_size = static_cast<uint32_t>((w == 32 || w == 64) ? w : kDefaultWarp);
    out.max_shared_mem_per_block =
        static_cast<uint32_t>(attr(hipDeviceAttributeMaxSharedMemoryPerBlock, 48 << 10));

    if (need_switch && have_cur) {
        (void)hipSetDevice(cur);
        (void)hipGetLastError();
    }
    return ok;
}

struct ProfileCache {
    static constexpr int32_t kFastSlots = 16;
    std::mutex mu;
    std::array<GpuDeviceProfile, kFastSlots> fast{};
    std::array<std::atomic<bool>, kFastSlots> ready{};
    std::unordered_map<int32_t, GpuDeviceProfile> overflow;
    ProfileCache() { for (auto &f : ready) f.store(false, std::memory_order_relaxed); }
};

inline ProfileCache &GetProfileCache() {
    static auto *cache = new ProfileCache();
    return *cache;
}

} // namespace detail

inline const GpuDeviceProfile &GetGpuDeviceProfile(int32_t device_id = 0) {
    if (device_id < 0) {
        int cur = 0;
        if (hipGetDevice(&cur) == hipSuccess && cur >= 0) device_id = static_cast<int32_t>(cur);
        else { (void)hipGetLastError(); device_id = 0; }
    }
    auto &cache = detail::GetProfileCache();
    if (device_id < detail::ProfileCache::kFastSlots &&
        cache.ready[static_cast<size_t>(device_id)].load(std::memory_order_acquire)) {
        return cache.fast[static_cast<size_t>(device_id)];
    }
    static const GpuDeviceProfile kDefault{};
    std::lock_guard<std::mutex> lk(cache.mu);
    if (device_id < detail::ProfileCache::kFastSlots) {
        const auto idx = static_cast<size_t>(device_id);
        if (cache.ready[idx].load(std::memory_order_relaxed)) return cache.fast[idx];
        GpuDeviceProfile p{};
        if (!detail::QueryDeviceProfile(device_id, p)) return kDefault;
        cache.fast[idx] = p;
        cache.ready[idx].store(true, std::memory_order_release);
        return cache.fast[idx];
    }
    auto it = cache.overflow.find(device_id);
    if (it != cache.overflow.end()) return it->second;
    GpuDeviceProfile p{};
    if (!detail::QueryDeviceProfile(device_id, p)) return kDefault;
    return cache.overflow.emplace(device_id, p).first->second;
}

} // namespace tenzza::runtime::hw
