// SPDX-License-Identifier: Apache-2.0
// General-purpose reusable GPU staging pool (streams, events, pinned host & device slabs).
// Zero query-specific state; eliminates per-query cudaHostAlloc/hipHostMalloc OS pinning latency.
#pragma once

#include "tqex_gpu_compat.hpp"
#include <cstddef>
#include <cstdint>

namespace tqex_fast_pool {

constexpr unsigned kMaxPoolWorkers = 8;
constexpr unsigned kPoolSlotsPerWorker = 2;
constexpr size_t kDefaultPinnedBytes = 128ULL << 20; // 128 MiB reusable pinned host slab
constexpr size_t kDefaultDeviceBytes = 256ULL << 20; // 256 MiB reusable device staging slab

struct Lease {
    uint8_t *pinned = nullptr;
    size_t pinned_bytes = 0;
    uint8_t *device = nullptr;
    size_t device_bytes = 0;
    hipStream_t streams[kMaxPoolWorkers]{};
    hipEvent_t events[kMaxPoolWorkers][kPoolSlotsPerWorker]{};
    unsigned workers = 0;
    bool from_pool = false;
    bool valid = false;

    Lease() = default;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    Lease(Lease &&other) noexcept;
    Lease &operator=(Lease &&other) noexcept;
    ~Lease();

    void Release();
};

// Pre-warms device 0 staging pool (safe to call repeatedly; no-op after first success).
bool WarmPool(int device = 0);

// Acquires streams, events, and pinned/device slabs of at least the requested byte sizes.
// Uses the pre-warmed pool in O(1) when available, falling back to private allocation if busy.
Lease Acquire(unsigned workers, size_t pinned_bytes, size_t device_bytes);

} // namespace tqex_fast_pool
