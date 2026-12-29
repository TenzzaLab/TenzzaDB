// SPDX-License-Identifier: Apache-2.0
// Pure host arithmetic shared by the unified MemoryArbitrator and workspace consumers.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace tenzza::runtime::workspace {

constexpr uint64_t MiB = 1ULL << 20;
constexpr uint64_t alignment = 256;

// Pre-Ampere targets can have only 1,024 resident threads per SM. Keep
// launch bounds feasible for the target that is actually being compiled.
constexpr int DistinctBlockHint(int threads, int preferred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return preferred * threads > 1024 ? 1024 / threads : preferred;
#else
    (void)threads;
    return preferred;
#endif
}

struct DynamicPoolLimits {
    uint64_t max_cache_bytes = 0ULL;      // dynamic ceiling on cached query pool slabs
    uint64_t warm_floor_bytes = 0ULL;     // minimum warm slabs kept for zero-malloc hot replay
    uint64_t max_block_bytes = 0ULL;      // max single allocation served from slab pool
    uint64_t reserve_bytes = 0ULL;        // physical free-VRAM reserve before Tier 2 eviction
    uint64_t soft_vram_ceiling = 0ULL;    // proactive Tier 1 trim target (tracked VRAM)
    uint64_t phys_vram_ceiling = 0ULL;    // proactive Tier 1 trim target (driver-reported used VRAM)
    uint64_t cold_upload_headroom = 0ULL; // free-VRAM floor triggering Tier 1 drain on cold upload
};

// Headroom-driven dynamic sizing across arbitrary VRAM capacities and explicit budgets.
// Keeps idle query slabs tightly bounded as resident store grows, preventing peak VRAM overshoot
// while preserving warm slabs for zero-malloc steady-state hot replays.
inline DynamicPoolLimits ComputeDynamicPoolLimits(uint64_t total_vram,
                                                  uint64_t explicit_budget,
                                                  uint64_t store_live_bytes,
                                                  uint64_t scratch_live_bytes,
                                                  uint64_t cache_override,
                                                  uint64_t vram_limit_bytes,
                                                  uint64_t external_vram_bytes = 0ULL) {
    DynamicPoolLimits lim{};
    const uint64_t phys = total_vram;
    const uint64_t eff_avail =
        (phys > external_vram_bytes) ? (phys - external_vram_bytes) : 0ULL;

    const uint64_t auto_soft_ceiling =
        phys ? ((phys / 100ULL) * 77ULL + ((phys % 100ULL) * 77ULL) / 100ULL) : (8192ULL * MiB);
    const uint64_t auto_phys_ceiling =
        phys ? ((phys / 100ULL) * 79ULL + ((phys % 100ULL) * 79ULL) / 100ULL) : (8192ULL * MiB);

    uint64_t soft_ceiling = auto_soft_ceiling;
    uint64_t phys_ceiling = auto_phys_ceiling;
    if (phys > 0ULL && external_vram_bytes > 0ULL) {
        const uint64_t avail_soft =
            (eff_avail / 100ULL) * 72ULL + ((eff_avail % 100ULL) * 72ULL) / 100ULL;
        const uint64_t avail_phys =
            (eff_avail / 100ULL) * 76ULL + ((eff_avail % 100ULL) * 76ULL) / 100ULL;
        soft_ceiling = std::min<uint64_t>(soft_ceiling, avail_soft);
        phys_ceiling = std::min<uint64_t>(phys_ceiling, avail_phys);
    }
    if (explicit_budget > 0ULL) {
        soft_ceiling = std::min<uint64_t>(soft_ceiling, explicit_budget);
        phys_ceiling = std::min<uint64_t>(phys_ceiling, explicit_budget);
    }
    if (vram_limit_bytes > 0ULL) {
        soft_ceiling = std::min<uint64_t>(soft_ceiling, vram_limit_bytes);
        phys_ceiling = std::min<uint64_t>(phys_ceiling, vram_limit_bytes);
    }
    lim.soft_vram_ceiling = soft_ceiling;
    lim.phys_vram_ceiling = phys_ceiling;

    lim.reserve_bytes =
        phys ? std::min<uint64_t>(phys / 4ULL,
                                  std::clamp<uint64_t>(phys / 48ULL, 128ULL * MiB, 512ULL * MiB))
             : (256ULL * MiB);

    lim.cold_upload_headroom =
        phys ? std::min<uint64_t>(2048ULL * MiB,
                                  std::max<uint64_t>(lim.reserve_bytes * 2ULL, phys / 12ULL))
             : (512ULL * MiB);

    uint64_t warm_floor =
        phys ? std::clamp<uint64_t>(phys / 32ULL, 128ULL * MiB, 768ULL * MiB) : (256ULL * MiB);
    if (phys > 0ULL && external_vram_bytes > 0ULL) {
        warm_floor = std::min<uint64_t>(warm_floor, eff_avail / 8ULL);
    }
    if (explicit_budget > 0ULL) {
        warm_floor = std::min<uint64_t>(warm_floor, explicit_budget / 4ULL);
    }
    if (vram_limit_bytes > 0ULL) {
        warm_floor = std::min<uint64_t>(warm_floor, vram_limit_bytes / 4ULL);
    }
    lim.warm_floor_bytes = warm_floor;

    // Bound idle query slab caching by BOTH physical VRAM and actual available VRAM
    // (total_vram - external_vram_bytes) so shared-desktop/WDDM hosts never hoard idle
    // query slabs into PCIe paging while keeping multi-GiB working sets zero-hipMalloc hot.
    uint64_t max_auto_cache = 2048ULL * MiB;
    if (phys > 0ULL) {
        const uint64_t avail_share =
            (eff_avail / 16ULL) * 3ULL + ((eff_avail % 16ULL) * 3ULL) / 16ULL;
        const uint64_t target_cache = std::min<uint64_t>(phys / 6ULL, avail_share);
        const uint64_t cache_lo =
            std::min<uint64_t>(512ULL * MiB, std::max<uint64_t>(warm_floor, eff_avail / 4ULL));
        const uint64_t cache_hi = std::max<uint64_t>(cache_lo, 4096ULL * MiB);
        max_auto_cache = std::clamp<uint64_t>(target_cache, cache_lo, cache_hi);
        if (max_auto_cache < warm_floor) {
            max_auto_cache = warm_floor;
        }
    }

    uint64_t cache = cache_override ? cache_override : max_auto_cache;
    if (!cache_override) {
        const uint64_t occupied =
            (store_live_bytes <= std::numeric_limits<uint64_t>::max() - scratch_live_bytes)
                ? (store_live_bytes + scratch_live_bytes)
                : std::numeric_limits<uint64_t>::max();
        if (occupied < soft_ceiling) {
            const uint64_t free_headroom = soft_ceiling - occupied;
            const uint64_t headroom_cap = std::max<uint64_t>(warm_floor, free_headroom);
            cache = std::min<uint64_t>(cache, headroom_cap);
        } else {
            cache = std::min<uint64_t>(cache, warm_floor);
        }
    }
    if (explicit_budget > 0ULL) {
        cache = std::min<uint64_t>(cache, std::max<uint64_t>(warm_floor, explicit_budget / 2ULL));
    }
    if (vram_limit_bytes > 0ULL) {
        cache = std::min<uint64_t>(cache, std::max<uint64_t>(warm_floor, vram_limit_bytes / 2ULL));
    }
    lim.max_cache_bytes = cache;

    const uint64_t base_block =
        phys ? std::max<uint64_t>(1024ULL * MiB, phys / 8ULL) : (1024ULL * MiB);
    lim.max_block_bytes = std::min<uint64_t>(cache, base_block);
    return lim;
}

// Small allocations share a slab. Round larger requests to the next quarter
// of a power of two. Geometric growth bounds slack without a per-model table.
inline uint64_t SlabTarget(uint64_t need, uint64_t block) {
    if (need > block || !need) return 0;
    uint64_t quantum = MiB;
    while (quantum < need / 8u + (need % 8u != 0)) quantum *= 2u;
    const uint64_t rounded = (need + quantum - 1u) & ~(quantum - 1u);
    return std::min(block, std::max(16u * MiB, rounded));
}

inline uint64_t Available(uint64_t cap, uint64_t reserved) {
    return cap > reserved ? ((cap - reserved) & ~(alignment - 1u)) : 0u;
}

// A larger reusable block must never displace data just to reserve slack.
inline uint64_t Fit(uint64_t demand, uint64_t target, uint64_t available) {
    return available < demand ? 0u : (available >= target ? target : demand);
}

inline uint64_t WithMargin(uint64_t bytes, uint64_t margin) {
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    return bytes > max - margin ? max : bytes + margin;
}

// Use high hash bits to split disjoint partitions. Low bits are the bucket
// address, so the set capacity must be a power of two even under a hard cap.
inline uint64_t DistinctTableSlots(uint64_t wanted, uint64_t budget) {
    const uint64_t bound = std::min<uint64_t>(wanted, budget / sizeof(uint64_t));
    if (!bound) return 0;
    uint64_t slots = 1u;
    while (slots <= bound / 2u) slots *= 2u;
    return slots;
}

} // namespace tenzza::runtime::workspace
