// SPDX-License-Identifier: Apache-2.0
// Pure host arithmetic shared by the device pool and workspace consumers.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace tqex_workspace {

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

struct Limits {
    uint64_t cache;
    uint64_t block;
    uint64_t reserve;
};

// Keep the existing cache ceilings and overrides. A device with little
// memory should never dedicate a full gigabyte to idle temporary storage.
inline Limits DeviceLimits(uint64_t physical, uint64_t cache_override, uint64_t live_limit) {
    const bool large = physical >= (40ULL << 30);
    const uint64_t ceiling = (large ? 8192u : 1024u) * MiB;
    uint64_t cache = cache_override ? cache_override :
        (physical ? std::min(ceiling, physical / 8u) : ceiling);
    if (live_limit) cache = std::min(cache, live_limit / 4u);
    const uint64_t block = std::min(cache, (large ? 2048u : 1024u) * MiB);
    const uint64_t margin = std::min(physical / 4u, (large ? 512u : 384u) * MiB);
    return {cache, block, margin};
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

} // namespace tqex_workspace
