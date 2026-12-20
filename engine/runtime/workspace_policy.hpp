// SPDX-License-Identifier: Apache-2.0
// Pure host arithmetic shared by the device pool and workspace consumers.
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

struct Limits {
    uint64_t cache;
    uint64_t block;
    uint64_t reserve;
};

// Scale pool cache, max pooled block, and headroom margin smoothly with physical VRAM.
inline Limits DeviceLimits(uint64_t physical, uint64_t cache_override, uint64_t live_limit) {
    constexpr uint64_t ceiling = 16384ULL * MiB;
    const uint64_t default_cache =
        physical
            ? std::min<uint64_t>(
                  ceiling,
                  std::max<uint64_t>(std::min<uint64_t>(512ULL * MiB, physical / 2u),
                                     physical / 6u))
            : (2048ULL * MiB);
    uint64_t cache = cache_override ? cache_override : default_cache;
    if (live_limit) cache = std::min(cache, live_limit / 4u);
    const uint64_t block_cap =
        physical ? std::max<uint64_t>(512ULL * MiB, physical / 8u) : (1024ULL * MiB);
    const uint64_t block = std::min<uint64_t>(cache, block_cap);
    const uint64_t margin =
        physical
            ? std::min<uint64_t>(
                  physical / 4u,
                  std::min<uint64_t>(512ULL * MiB, std::max<uint64_t>(128ULL * MiB, physical / 48u)))
            : (256ULL * MiB);
    return {cache, block, margin};
}

// Target free-VRAM floor before retaining large idle scratch slabs; scales smoothly with VRAM
// so cold resident column loads and warm scratch reuse coexist without hitting OS headroom limits.
inline uint64_t SoftHeadroomBytes(uint64_t physical, uint64_t reserve) {
    if (!physical) return reserve;
    return std::min<uint64_t>(3584ULL * MiB, std::max<uint64_t>(reserve, physical / 7u));
}

// Soft free-VRAM floor below which warm DevicePool slabs yield headroom on new slab misses or
// cold store uploads; stays below SoftHeadroomBytes so idle non-Tenzza caches drain first.
inline uint64_t PoolSoftHeadroomBytes(uint64_t physical, uint64_t reserve) {
    if (!physical) return reserve;
    return std::min<uint64_t>(2048ULL * MiB, std::max<uint64_t>(reserve, physical / 12u));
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
