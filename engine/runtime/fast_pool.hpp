// SPDX-License-Identifier: Apache-2.0
// General-purpose reusable GPU staging pool (streams, events, pinned host & device slabs).
// Zero query-specific state; eliminates per-query pinned host allocation OS pinning latency.
#pragma once

#include "runtime/gpu_compat.hpp"
#include <cstddef>
#include <cstdint>

namespace tenzza::runtime::fast_pool {

constexpr unsigned kMaxPoolWorkers = 8;
constexpr unsigned kPoolSlotsPerWorker = 2;
constexpr unsigned kPinnedRingSlots = 4;
constexpr size_t kPinnedSlotBytes = 32ULL << 20;                    // 32 MiB per ring slot
constexpr size_t kPinnedSlotDeviceBytes = 16ULL << 20;              // 16 MiB persistent device staging per slot
constexpr size_t kDefaultPinnedBytes = kPinnedRingSlots * kPinnedSlotBytes; // 128 MiB reusable pinned host slab
constexpr size_t kDefaultDeviceBytes = 256ULL << 20;                // 256 MiB reusable device staging slab

// Independent 32 MiB pinned host staging slot with its own dedicated non-blocking stream/event
// (100% disjoint from legacy Lease streams/events).
// Global anti-deadlock rules:
//   1. Never call AcquirePinnedSlot() while holding ExecContextSlot or Store().mu.
//   2. Any thread holds at most ONE PinnedSlotLease at a time.
//   3. Release() always synchronizes event/stream outside slot_mu.
struct PinnedSlotLease {
    uint8_t *pinned = nullptr;
    size_t bytes = 0;
    uint8_t *device_staging = nullptr;
    size_t device_staging_bytes = 0;
    hipStream_t stream = nullptr;
    hipEvent_t event = nullptr;
    int slot_idx = -1;
    bool from_pool = false;
    bool valid = false;
    bool track_lock_order = false;

    PinnedSlotLease() = default;
    PinnedSlotLease(const PinnedSlotLease &) = delete;
    PinnedSlotLease &operator=(const PinnedSlotLease &) = delete;
    PinnedSlotLease(PinnedSlotLease &&other) noexcept;
    PinnedSlotLease &operator=(PinnedSlotLease &&other) noexcept;
    ~PinnedSlotLease();

    void Release();
};

struct Lease {
    uint8_t *pinned = nullptr;
    size_t pinned_bytes = 0;
    uint8_t *device = nullptr;
    size_t device_bytes = 0;
    hipStream_t streams[kMaxPoolWorkers]{};
    hipEvent_t events[kMaxPoolWorkers][kPoolSlotsPerWorker]{};
    unsigned workers = 0;
    uint8_t claimed_slot_mask = 0;
    bool claimed_device = false;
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

// Returns the pool's ring-slot byte size for device 0 (256 MiB on >= 64 GiB GPUs,
// 128 MiB on >= 20 GiB GPUs, 64 MiB on >= 12 GiB GPUs, 32 MiB otherwise).
size_t DefaultPinnedSlotBytes();

// Acquires one pinned ring slot (<= DefaultPinnedSlotBytes()) paired with a dedicated non-blocking stream/event.
// If min_bytes > DefaultPinnedSlotBytes(), NEVER blocks on slot_cv and falls back cleanly to a private
// pinned allocation + private stream/event freed on Release().
PinnedSlotLease AcquirePinnedSlot(size_t min_bytes = kPinnedSlotBytes, bool block_if_busy = true);

// Acquires legacy multi-worker streams, events, and pinned/device slabs of at least the requested
// byte sizes. Uses contiguous free slots from the pre-warmed pool when available, falling back to
// private allocation if busy or oversized.
Lease Acquire(unsigned workers, size_t pinned_bytes, size_t device_bytes);

} // namespace tenzza::runtime::fast_pool
