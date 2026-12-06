// SPDX-License-Identifier: Apache-2.0
#include "tqex_fast_pool.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <utility>

namespace tqex_fast_pool {
namespace {

constexpr uint8_t kAllRingSlotsMask = static_cast<uint8_t>((1u << kPinnedRingSlots) - 1u);

struct GlobalPool {
    std::mutex init_mu;
    std::atomic<bool> ready{false};

    std::mutex slot_mu;
    std::condition_variable slot_cv;
    uint8_t pinned_slot_mask = 0; // bits 0..(kPinnedRingSlots-1): 1 = leased
    bool device_slab_in_use = false;
    bool legacy_streams_in_use = false;

    uint8_t *pinned = nullptr;
    size_t pinned_bytes = 0;
    uint8_t *device = nullptr;
    size_t device_bytes = 0;

    // Legacy Acquire() streams & events (disjoint from ring_streams/ring_events).
    hipStream_t streams[kMaxPoolWorkers]{};
    hipEvent_t events[kMaxPoolWorkers][kPoolSlotsPerWorker]{};

    // Dedicated PinnedSlotLease streams & events (disjoint from streams/events).
    hipStream_t ring_streams[kPinnedRingSlots]{};
    hipEvent_t ring_events[kPinnedRingSlots]{};

    bool EnsureInitialized(int dev) {
        if (ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lock(init_mu);
        if (ready.load(std::memory_order_relaxed)) return true;
        int cur = -1;
        if (hipGetDevice(&cur) != hipSuccess || cur != dev) {
            if (hipSetDevice(dev) != hipSuccess) return false;
        }
        uint8_t *h = nullptr;
        uint8_t *d = nullptr;
        if (hipHostMalloc(&h, kDefaultPinnedBytes) != hipSuccess) return false;
        if (hipMalloc(&d, kDefaultDeviceBytes) != hipSuccess) {
            (void)hipHostFree(h);
            return false;
        }
        hipStream_t st[kMaxPoolWorkers]{};
        hipEvent_t ev[kMaxPoolWorkers][kPoolSlotsPerWorker]{};
        hipStream_t rst[kPinnedRingSlots]{};
        hipEvent_t rev[kPinnedRingSlots]{};
        bool ok = true;
        for (unsigned w = 0; w < kMaxPoolWorkers && ok; ++w) {
            ok = hipStreamCreateWithFlags(&st[w], hipStreamNonBlocking) == hipSuccess;
            for (unsigned s = 0; s < kPoolSlotsPerWorker && ok; ++s) {
                ok = hipEventCreateWithFlags(&ev[w][s], hipEventDisableTiming) == hipSuccess;
            }
        }
        for (unsigned r = 0; r < kPinnedRingSlots && ok; ++r) {
            ok = hipStreamCreateWithFlags(&rst[r], hipStreamNonBlocking) == hipSuccess;
            if (ok) {
                ok = hipEventCreateWithFlags(&rev[r], hipEventDisableTiming) == hipSuccess;
            }
        }
        if (!ok) {
            for (unsigned r = 0; r < kPinnedRingSlots; ++r) {
                if (rev[r]) (void)hipEventDestroy(rev[r]);
                if (rst[r]) (void)hipStreamDestroy(rst[r]);
            }
            for (unsigned w = 0; w < kMaxPoolWorkers; ++w) {
                for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
                    if (ev[w][s]) (void)hipEventDestroy(ev[w][s]);
                }
                if (st[w]) (void)hipStreamDestroy(st[w]);
            }
            (void)hipFree(d);
            (void)hipHostFree(h);
            return false;
        }
        pinned = h;
        pinned_bytes = kDefaultPinnedBytes;
        device = d;
        device_bytes = kDefaultDeviceBytes;
        for (unsigned w = 0; w < kMaxPoolWorkers; ++w) {
            streams[w] = st[w];
            for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
                events[w][s] = ev[w][s];
            }
        }
        for (unsigned r = 0; r < kPinnedRingSlots; ++r) {
            ring_streams[r] = rst[r];
            ring_events[r] = rev[r];
        }
        ready.store(true, std::memory_order_release);
        return true;
    }
};

// Intentionally immortal singleton so GPU runtime teardown at process exit
// never races with static destructor ordering on CUDA/HIP.
GlobalPool &Pool() {
    static GlobalPool *instance = new GlobalPool();
    return *instance;
}

} // namespace

PinnedSlotLease::PinnedSlotLease(PinnedSlotLease &&other) noexcept { *this = std::move(other); }

PinnedSlotLease &PinnedSlotLease::operator=(PinnedSlotLease &&other) noexcept {
    if (this == &other) return *this;
    Release();
    pinned = other.pinned;
    bytes = other.bytes;
    stream = other.stream;
    event = other.event;
    slot_idx = other.slot_idx;
    from_pool = other.from_pool;
    valid = other.valid;
    other.pinned = nullptr;
    other.bytes = 0;
    other.stream = nullptr;
    other.event = nullptr;
    other.slot_idx = -1;
    other.from_pool = false;
    other.valid = false;
    return *this;
}

PinnedSlotLease::~PinnedSlotLease() { Release(); }

void PinnedSlotLease::Release() {
    if (!valid) return;
    // Synchronize strictly outside slot_mu.
    if (event) (void)hipEventSynchronize(event);
    if (stream) (void)hipStreamSynchronize(stream);
    if (from_pool) {
        auto &pool = Pool();
        {
            std::lock_guard<std::mutex> lk(pool.slot_mu);
            if (slot_idx >= 0 && slot_idx < static_cast<int>(kPinnedRingSlots)) {
                pool.pinned_slot_mask &= static_cast<uint8_t>(~(1u << slot_idx));
            }
        }
        pool.slot_cv.notify_one();
    } else {
        if (event) (void)hipEventDestroy(event);
        if (stream) (void)hipStreamDestroy(stream);
        if (pinned) (void)hipHostFree(pinned);
    }
    pinned = nullptr;
    bytes = 0;
    stream = nullptr;
    event = nullptr;
    slot_idx = -1;
    from_pool = false;
    valid = false;
}

Lease::Lease(Lease &&other) noexcept { *this = std::move(other); }

Lease &Lease::operator=(Lease &&other) noexcept {
    if (this == &other) return *this;
    Release();
    pinned = other.pinned;
    pinned_bytes = other.pinned_bytes;
    device = other.device;
    device_bytes = other.device_bytes;
    workers = other.workers;
    claimed_slot_mask = other.claimed_slot_mask;
    claimed_device = other.claimed_device;
    from_pool = other.from_pool;
    valid = other.valid;
    for (unsigned w = 0; w < kMaxPoolWorkers; ++w) {
        streams[w] = other.streams[w];
        other.streams[w] = nullptr;
        for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
            events[w][s] = other.events[w][s];
            other.events[w][s] = nullptr;
        }
    }
    other.pinned = nullptr;
    other.pinned_bytes = 0;
    other.device = nullptr;
    other.device_bytes = 0;
    other.workers = 0;
    other.claimed_slot_mask = 0;
    other.claimed_device = false;
    other.from_pool = false;
    other.valid = false;
    return *this;
}

Lease::~Lease() { Release(); }

void Lease::Release() {
    if (!valid) return;
    // Synchronize strictly outside slot_mu.
    for (unsigned w = 0; w < workers; ++w) {
        if (streams[w]) (void)hipStreamSynchronize(streams[w]);
    }
    if (from_pool) {
        auto &pool = Pool();
        {
            std::lock_guard<std::mutex> lk(pool.slot_mu);
            pool.pinned_slot_mask &= static_cast<uint8_t>(~claimed_slot_mask);
            if (claimed_device) pool.device_slab_in_use = false;
            pool.legacy_streams_in_use = false;
        }
        pool.slot_cv.notify_all();
    } else {
        for (unsigned w = 0; w < workers; ++w) {
            for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
                if (events[w][s]) (void)hipEventDestroy(events[w][s]);
            }
            if (streams[w]) (void)hipStreamDestroy(streams[w]);
        }
        if (device) (void)hipFree(device);
        if (pinned) (void)hipHostFree(pinned);
    }
    pinned = nullptr;
    pinned_bytes = 0;
    device = nullptr;
    device_bytes = 0;
    workers = 0;
    claimed_slot_mask = 0;
    claimed_device = false;
    from_pool = false;
    valid = false;
}

bool WarmPool(int device) { return Pool().EnsureInitialized(device); }

PinnedSlotLease AcquirePinnedSlot(size_t min_bytes, bool block_if_busy) {
    PinnedSlotLease lease;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return lease;
    }

    auto &pool = Pool();
    // Never block on slot_cv if min_bytes exceeds a single 32 MiB ring slot.
    if (min_bytes <= kPinnedSlotBytes && pool.EnsureInitialized(0)) {
        std::unique_lock<std::mutex> lk(pool.slot_mu);
        auto find_free_slot = [&]() -> int {
            for (unsigned s = 0; s < kPinnedRingSlots; ++s) {
                if ((pool.pinned_slot_mask & (1u << s)) == 0u) {
                    return static_cast<int>(s);
                }
            }
            return -1;
        };
        int free_slot = find_free_slot();
        if (free_slot < 0 && block_if_busy) {
            pool.slot_cv.wait(lk, [&]() {
                return (pool.pinned_slot_mask & kAllRingSlotsMask) != kAllRingSlotsMask;
            });
            free_slot = find_free_slot();
        }
        if (free_slot >= 0) {
            pool.pinned_slot_mask |= static_cast<uint8_t>(1u << free_slot);
            lease.pinned = pool.pinned + static_cast<size_t>(free_slot) * kPinnedSlotBytes;
            lease.bytes = kPinnedSlotBytes;
            lease.stream = pool.ring_streams[free_slot];
            lease.event = pool.ring_events[free_slot];
            lease.slot_idx = free_slot;
            lease.from_pool = true;
            lease.valid = true;
            return lease;
        }
    }

    // Fallback: allocate private pinned buffer + dedicated non-blocking stream & event.
    const size_t alloc_bytes = std::max<size_t>(min_bytes, 4096u);
    lease.from_pool = false;
    lease.slot_idx = -1;
    if (hipHostMalloc(&lease.pinned, alloc_bytes) != hipSuccess) {
        (void)hipGetLastError();
        return lease;
    }
    lease.bytes = alloc_bytes;
    if (hipStreamCreateWithFlags(&lease.stream, hipStreamNonBlocking) != hipSuccess) {
        (void)hipGetLastError();
        lease.valid = true;
        lease.Release();
        return lease;
    }
    if (hipEventCreateWithFlags(&lease.event, hipEventDisableTiming) != hipSuccess) {
        (void)hipGetLastError();
        lease.valid = true;
        lease.Release();
        return lease;
    }
    lease.valid = true;
    return lease;
}

Lease Acquire(unsigned workers, size_t pinned_bytes, size_t device_bytes) {
    Lease lease;
    if (!workers || workers > kMaxPoolWorkers) return lease;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) return lease;

    auto &pool = Pool();
    if (pinned_bytes <= kDefaultPinnedBytes && device_bytes <= kDefaultDeviceBytes &&
        pool.EnsureInitialized(0)) {
        const unsigned slots_needed =
            pinned_bytes == 0u ? 0u
                               : static_cast<unsigned>(
                                     (pinned_bytes + kPinnedSlotBytes - 1u) / kPinnedSlotBytes);
        std::lock_guard<std::mutex> lk(pool.slot_mu);
        if (!pool.legacy_streams_in_use && (device_bytes == 0u || !pool.device_slab_in_use)) {
            int start_slot = -1;
            uint8_t claim_mask = 0;
            if (slots_needed == 0u) {
                start_slot = 0;
                claim_mask = 0;
            } else {
                const uint8_t width_mask = static_cast<uint8_t>((1u << slots_needed) - 1u);
                for (unsigned s = 0; s + slots_needed <= kPinnedRingSlots; ++s) {
                    const uint8_t cand = static_cast<uint8_t>(width_mask << s);
                    if ((pool.pinned_slot_mask & cand) == 0u) {
                        start_slot = static_cast<int>(s);
                        claim_mask = cand;
                        break;
                    }
                }
            }
            if (start_slot >= 0) {
                pool.pinned_slot_mask |= claim_mask;
                if (device_bytes > 0u) pool.device_slab_in_use = true;
                pool.legacy_streams_in_use = true;

                lease.pinned =
                    slots_needed > 0u ? (pool.pinned + static_cast<size_t>(start_slot) * kPinnedSlotBytes)
                                      : nullptr;
                lease.pinned_bytes = static_cast<size_t>(slots_needed) * kPinnedSlotBytes;
                lease.device = device_bytes > 0u ? pool.device : nullptr;
                lease.device_bytes = device_bytes > 0u ? pool.device_bytes : 0u;
                lease.workers = workers;
                for (unsigned w = 0; w < workers; ++w) {
                    lease.streams[w] = pool.streams[w];
                    for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
                        lease.events[w][s] = pool.events[w][s];
                    }
                }
                lease.claimed_slot_mask = claim_mask;
                lease.claimed_device = (device_bytes > 0u);
                lease.from_pool = true;
                lease.valid = true;
                return lease;
            }
        }
    }

    // Fallback: allocate private resources if pool is busy or request exceeds default slab.
    lease.workers = workers;
    lease.from_pool = false;
    if (pinned_bytes > 0) {
        if (hipHostMalloc(&lease.pinned, pinned_bytes) != hipSuccess) return lease;
        lease.pinned_bytes = pinned_bytes;
    }
    if (device_bytes > 0) {
        if (hipMalloc(&lease.device, device_bytes) != hipSuccess) {
            lease.valid = true;
            lease.Release();
            return lease;
        }
        lease.device_bytes = device_bytes;
    }
    for (unsigned w = 0; w < workers; ++w) {
        if (hipStreamCreateWithFlags(&lease.streams[w], hipStreamNonBlocking) != hipSuccess) {
            lease.valid = true;
            lease.Release();
            return lease;
        }
        for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
            if (hipEventCreateWithFlags(&lease.events[w][s], hipEventDisableTiming) != hipSuccess) {
                lease.valid = true;
                lease.Release();
                return lease;
            }
        }
    }
    lease.valid = true;
    return lease;
}

} // namespace tqex_fast_pool
