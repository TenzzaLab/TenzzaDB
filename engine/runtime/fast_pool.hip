// SPDX-License-Identifier: Apache-2.0
#include "runtime/fast_pool.hpp"
#include "runtime/scratch_arena_pool.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <utility>

namespace tenzza::runtime::fast_pool {
namespace {

constexpr uint8_t kAllRingSlotsMask = static_cast<uint8_t>((1u << kPinnedRingSlots) - 1u);

struct GlobalPool {
    std::mutex slot_mu;
    std::condition_variable slot_cv;
    uint8_t pinned_slot_mask = 0; // bits 0..(kPinnedRingSlots-1): 1 = leased

    // Lazy per-slot pinned ring storage + device staging (256/128 MiB on >= 64 GiB GPUs,
    // 128/64 MiB on >= 20 GiB GPUs, 64/32 MiB on >= 12 GiB GPUs, 32/16 MiB otherwise).
    std::mutex ring_init_mu[kPinnedRingSlots];
    std::atomic<bool> ring_ready[kPinnedRingSlots]{};
    std::atomic<bool> ring_touched[kPinnedRingSlots]{};
    std::atomic<bool> ring_device_drained[kPinnedRingSlots]{};
    std::atomic<size_t> ring_alloc_bytes[kPinnedRingSlots]{};
    std::atomic<size_t> ring_slot_bytes{0u};
    std::atomic<uint64_t> total_vram_bytes{0ULL};
    uint8_t *ring_pinned[kPinnedRingSlots]{};
    uint8_t *ring_device[kPinnedRingSlots]{};
    hipStream_t ring_streams[kPinnedRingSlots]{};
    hipEvent_t ring_events[kPinnedRingSlots]{};

    uint64_t ResolveTotalVramBytes(int dev) {
        uint64_t cached = total_vram_bytes.load(std::memory_order_acquire);
        if (cached != 0ULL) return cached;
        uint64_t measured = 0ULL;
        if (EnsureDevice(dev)) {
            size_t free_b = 0u, total_b = 0u;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u) {
                measured = static_cast<uint64_t>(total_b);
            } else {
                (void)hipGetLastError();
            }
        }
        if (measured == 0ULL) return 0ULL;
        uint64_t expected = 0ULL;
        if (!total_vram_bytes.compare_exchange_strong(expected, measured,
                                                      std::memory_order_acq_rel)) {
            return expected;
        }
        return measured;
    }

    size_t ResolveRingSlotBytes(int dev) {
        size_t cached = ring_slot_bytes.load(std::memory_order_acquire);
        if (cached != 0u) return cached;
        size_t chosen = kPinnedSlotBytes;
        const uint64_t total_b = ResolveTotalVramBytes(dev);
        if (total_b >= (64ULL << 30)) {
            chosen = 256ULL << 20;
        } else if (total_b >= (20ULL << 30)) {
            chosen = 128ULL << 20;
        } else if (total_b >= (12ULL << 30)) {
            chosen = 64ULL << 20;
        }
        size_t expected = 0u;
        if (!ring_slot_bytes.compare_exchange_strong(expected, chosen, std::memory_order_acq_rel)) {
            return expected;
        }
        return chosen;
    }

    // Lazy legacy Acquire() slabs, streams & events (allocated only if Acquire() is called).
    std::mutex legacy_init_mu;
    std::atomic<bool> legacy_streams_ready{false};
    std::atomic<bool> legacy_pinned_ready{false};
    std::atomic<bool> legacy_device_ready{false};
    bool legacy_pinned_in_use = false;
    bool device_slab_in_use = false;
    bool legacy_streams_in_use = false;

    uint8_t *pinned = nullptr;
    size_t pinned_bytes = 0;
    uint8_t *device = nullptr;
    size_t device_bytes = 0;

    // Legacy Acquire() streams & events (disjoint from ring_streams/ring_events).
    hipStream_t streams[kMaxPoolWorkers]{};
    hipEvent_t events[kMaxPoolWorkers][kPoolSlotsPerWorker]{};

    static bool EnsureDevice(int dev) {
        int cur = -1;
        if (hipGetDevice(&cur) != hipSuccess || cur != dev) {
            if (hipSetDevice(dev) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
        }
        return true;
    }

    static size_t RoundSlotBytes(size_t min_bytes, size_t max_bytes) {
        constexpr size_t kMinSlotBytes = 8ULL << 20;
        if (min_bytes == 0u || min_bytes >= max_bytes) return max_bytes;
        size_t sz = kMinSlotBytes;
        while (sz < min_bytes && sz < max_bytes) {
            sz <<= 1u;
        }
        return std::min<size_t>(sz, max_bytes);
    }

    bool EnsureRingSlot(unsigned slot, int dev, size_t min_bytes = 0u) {
        if (slot >= kPinnedRingSlots) return false;
        const size_t max_pbytes = ResolveRingSlotBytes(dev);
        // Allocate every ring slot directly at full DefaultPinnedSlotBytes() (host RAM only on
        // <= 32 GiB GPUs) so early small uploads never force repeated 8->16->32->64->128 MiB
        // hipHostMalloc/hipHostFree re-allocations during later cold loads.
        (void)min_bytes;
        const size_t want_pbytes = max_pbytes;
        if (ring_ready[slot].load(std::memory_order_acquire) &&
            ring_alloc_bytes[slot].load(std::memory_order_acquire) >= want_pbytes) {
            if (ring_device_drained[slot].load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lock(ring_init_mu[slot]);
                if (ring_device_drained[slot].load(std::memory_order_relaxed) &&
                    ring_device[slot] == nullptr && EnsureDevice(dev)) {
                    const uint64_t total_u64 = ResolveTotalVramBytes(dev);
                    if (total_u64 >= (40ULL << 30)) {
                        const size_t dbytes =
                            ring_alloc_bytes[slot].load(std::memory_order_relaxed) >> 1u;
                        size_t free_b = 0u, total_b = 0u;
                        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
                            if (free_b >= dbytes + (2ULL << 30)) {
                                uint8_t *d = nullptr;
                                if (hipMalloc(&d, dbytes) == hipSuccess && d != nullptr) {
                                    ring_device[slot] = d;
                                    ring_device_drained[slot].store(false,
                                                                    std::memory_order_release);
                                } else {
                                    (void)hipGetLastError();
                                }
                            }
                        } else {
                            (void)hipGetLastError();
                        }
                    } else {
                        ring_device_drained[slot].store(false, std::memory_order_release);
                    }
                }
            }
            return true;
        }
        std::lock_guard<std::mutex> lock(ring_init_mu[slot]);
        if (ring_ready[slot].load(std::memory_order_relaxed) &&
            ring_alloc_bytes[slot].load(std::memory_order_relaxed) >= want_pbytes) {
            return true;
        }
        if (!EnsureDevice(dev)) return false;

        hipStream_t st = ring_streams[slot];
        hipEvent_t ev = ring_events[slot];
        bool created_st = false;
        bool created_ev = false;
        if (!st) {
            if (hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            created_st = true;
        }
        if (!ev) {
            if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
                (void)hipGetLastError();
                if (created_st) (void)hipStreamDestroy(st);
                return false;
            }
            created_ev = true;
        }

        uint8_t *h = nullptr;
        uint8_t *d = nullptr;
        const size_t dbytes = want_pbytes >> 1u;
        if (hipHostMalloc(&h, want_pbytes, hipHostMallocNonCoherent) != hipSuccess) {
            (void)hipGetLastError();
            if (created_ev) (void)hipEventDestroy(ev);
            if (created_st) (void)hipStreamDestroy(st);
            return false;
        }
        // On <= 32 GiB GPUs, keep FastPool strictly 0-VRAM (host pinned RAM + streams/events only)
        // and let streaming cold uploads reuse unified DevicePool device staging slabs cleanly.
        const uint64_t cached_total = ResolveTotalVramBytes(dev);
        const bool allow_dev_staging = (cached_total >= (40ULL << 30));
        if (allow_dev_staging && hipMalloc(&d, dbytes) != hipSuccess) {
            (void)hipGetLastError();
            d = nullptr;
        }

        // Caller holds exclusive lease on `slot` via pinned_slot_mask.
        if (ring_device[slot] || ring_pinned[slot]) {
            (void)hipStreamSynchronize(st);
        }
        if (ring_device[slot]) (void)hipFree(ring_device[slot]);
        if (ring_pinned[slot]) (void)hipHostFree(ring_pinned[slot]);

        ring_pinned[slot] = h;
        ring_device[slot] = d;
        ring_streams[slot] = st;
        ring_events[slot] = ev;
        ring_touched[slot].store(false, std::memory_order_release);
        ring_device_drained[slot].store(allow_dev_staging && d == nullptr,
                                        std::memory_order_release);
        ring_alloc_bytes[slot].store(want_pbytes, std::memory_order_release);
        ring_ready[slot].store(true, std::memory_order_release);
        return true;
    }

    bool EnsureLegacyResources(int dev, bool need_pinned, bool need_device,
                               size_t want_device_bytes = kDefaultDeviceBytes) {
        const size_t req_dev =
            need_device
                ? std::min<size_t>(kDefaultDeviceBytes,
                                   std::max<size_t>(want_device_bytes, 32ULL << 20))
                : 0u;
        if (legacy_streams_ready.load(std::memory_order_acquire) &&
            (!need_pinned || legacy_pinned_ready.load(std::memory_order_acquire)) &&
            (!need_device ||
             (legacy_device_ready.load(std::memory_order_acquire) && device_bytes >= req_dev))) {
            return true;
        }
        std::lock_guard<std::mutex> lock(legacy_init_mu);
        if (!EnsureDevice(dev)) return false;

        if (!legacy_streams_ready.load(std::memory_order_relaxed)) {
            hipStream_t st[kMaxPoolWorkers]{};
            hipEvent_t ev[kMaxPoolWorkers][kPoolSlotsPerWorker]{};
            bool ok = true;
            for (unsigned w = 0; w < kMaxPoolWorkers && ok; ++w) {
                ok = hipStreamCreateWithFlags(&st[w], hipStreamNonBlocking) == hipSuccess;
                for (unsigned s = 0; s < kPoolSlotsPerWorker && ok; ++s) {
                    ok = hipEventCreateWithFlags(&ev[w][s], hipEventDisableTiming) == hipSuccess;
                }
            }
            if (!ok) {
                (void)hipGetLastError();
                for (unsigned w = 0; w < kMaxPoolWorkers; ++w) {
                    for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
                        if (ev[w][s]) (void)hipEventDestroy(ev[w][s]);
                    }
                    if (st[w]) (void)hipStreamDestroy(st[w]);
                }
                return false;
            }
            for (unsigned w = 0; w < kMaxPoolWorkers; ++w) {
                streams[w] = st[w];
                for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
                    events[w][s] = ev[w][s];
                }
            }
            legacy_streams_ready.store(true, std::memory_order_release);
        }

        if (need_pinned && !legacy_pinned_ready.load(std::memory_order_relaxed)) {
            uint8_t *h = nullptr;
            if (hipHostMalloc(&h, kDefaultPinnedBytes, hipHostMallocNonCoherent) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            pinned = h;
            pinned_bytes = kDefaultPinnedBytes;
            legacy_pinned_ready.store(true, std::memory_order_release);
        }

        if (need_device && (!legacy_device_ready.load(std::memory_order_relaxed) ||
                            device_bytes < req_dev)) {
            size_t alloc_dev = kDefaultDeviceBytes;
            const uint64_t total_b = ResolveTotalVramBytes(dev);
            if (total_b > 0ULL && total_b < (40ULL << 30)) {
                // On <= 32 GiB GPUs, allocate only what callers need instead of pinning 256 MiB.
                alloc_dev = req_dev;
            }
            uint8_t *d = nullptr;
            if (hipMalloc(&d, alloc_dev) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            if (device) {
                (void)hipFree(device);
            }
            device = d;
            device_bytes = alloc_dev;
            legacy_device_ready.store(true, std::memory_order_release);
        }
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
    device_staging = other.device_staging;
    device_staging_bytes = other.device_staging_bytes;
    stream = other.stream;
    event = other.event;
    slot_idx = other.slot_idx;
    from_pool = other.from_pool;
    valid = other.valid;
    track_lock_order = other.track_lock_order;
    other.pinned = nullptr;
    other.bytes = 0;
    other.device_staging = nullptr;
    other.device_staging_bytes = 0;
    other.stream = nullptr;
    other.event = nullptr;
    other.slot_idx = -1;
    other.from_pool = false;
    other.valid = false;
    other.track_lock_order = false;
    return *this;
}

PinnedSlotLease::~PinnedSlotLease() { Release(); }

void PinnedSlotLease::Release() {
    if (!valid) return;
    const bool release_order = track_lock_order;
    track_lock_order = false;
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
    device_staging = nullptr;
    device_staging_bytes = 0;
    stream = nullptr;
    event = nullptr;
    slot_idx = -1;
    from_pool = false;
    valid = false;
    if (release_order) {
        tenzza::runtime::lock_order::OnRelease(tenzza::runtime::lock_order::kPinnedRingSlot);
    }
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
            if (claimed_slot_mask != 0u) pool.legacy_pinned_in_use = false;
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

bool WarmPool(int device) {
    auto &pool = Pool();
    const size_t full_bytes = pool.ResolveRingSlotBytes(device);
    {
        std::lock_guard<std::mutex> lk(pool.slot_mu);
        if ((pool.pinned_slot_mask & 1u) != 0u) {
            return true;  // Slot 0 already actively leased; never race active lease holder.
        }
        pool.pinned_slot_mask |= 1u;
    }
    const bool ok = pool.EnsureRingSlot(0u, device, full_bytes);
    if (ok && !pool.ring_touched[0].load(std::memory_order_acquire)) {
        uint8_t *p = pool.ring_pinned[0];
        const size_t nbytes = pool.ring_alloc_bytes[0].load(std::memory_order_acquire);
        if (p != nullptr && nbytes > 0u) {
            volatile uint8_t *vp = p;
            for (size_t off = 0u; off < nbytes; off += 4096u) {
                vp[off] = 0u;
            }
            vp[nbytes - 1u] = 0u;
        }
        pool.ring_touched[0].store(true, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lk(pool.slot_mu);
        pool.pinned_slot_mask &= static_cast<uint8_t>(~1u);
    }
    pool.slot_cv.notify_one();
    return ok;
}

size_t DefaultPinnedSlotBytes() { return Pool().ResolveRingSlotBytes(0); }

bool HasIdleDeviceStaging() {
    auto &pool = Pool();
    std::unique_lock<std::mutex> lk(pool.slot_mu, std::try_to_lock);
    if (!lk.owns_lock()) return true;
    for (unsigned s = 0u; s < kPinnedRingSlots; ++s) {
        if ((pool.pinned_slot_mask & (1u << s)) == 0u && pool.ring_device[s] != nullptr) {
            return true;
        }
    }
    return !pool.device_slab_in_use && pool.device != nullptr;
}

// Reclaims idle device staging buffers from unleased ring slots and legacy pool while keeping
// pinned host buffers, streams, and events warm. Uses try_to_lock on entry so calling from any
// VRAM-pressure recovery path (regardless of lock level) is strictly deadlock-free.
void DrainIdleDeviceStaging() {
    auto &pool = Pool();
    uint8_t claimed_ring = 0u;
    bool claimed_legacy_dev = false;
    {
        std::unique_lock<std::mutex> lk(pool.slot_mu, std::try_to_lock);
        if (!lk.owns_lock()) return;
        for (unsigned s = 0u; s < kPinnedRingSlots; ++s) {
            if ((pool.pinned_slot_mask & (1u << s)) == 0u && pool.ring_device[s] != nullptr) {
                pool.pinned_slot_mask |= static_cast<uint8_t>(1u << s);
                claimed_ring |= static_cast<uint8_t>(1u << s);
            }
        }
        if (!pool.device_slab_in_use && pool.device != nullptr) {
            pool.device_slab_in_use = true;
            claimed_legacy_dev = true;
        }
    }
    if (claimed_ring == 0u && !claimed_legacy_dev) return;

    const bool dev_ok = GlobalPool::EnsureDevice(0);
    if (dev_ok) {
        for (unsigned s = 0u; s < kPinnedRingSlots; ++s) {
            if ((claimed_ring & (1u << s)) == 0u) continue;
            std::lock_guard<std::mutex> rlk(pool.ring_init_mu[s]);
            if (pool.ring_streams[s]) {
                (void)hipStreamSynchronize(pool.ring_streams[s]);
            }
            if (pool.ring_device[s]) {
                (void)hipFree(pool.ring_device[s]);
                pool.ring_device[s] = nullptr;
                pool.ring_device_drained[s].store(true, std::memory_order_release);
            }
        }
        if (claimed_legacy_dev) {
            std::lock_guard<std::mutex> llk(pool.legacy_init_mu);
            pool.legacy_device_ready.store(false, std::memory_order_release);
            if (pool.device) {
                (void)hipFree(pool.device);
                pool.device = nullptr;
                pool.device_bytes = 0u;
            }
        }
        (void)hipGetLastError();
    }

    {
        std::lock_guard<std::mutex> lk(pool.slot_mu);
        pool.pinned_slot_mask &= static_cast<uint8_t>(~claimed_ring);
        if (claimed_legacy_dev) {
            pool.device_slab_in_use = false;
        }
    }
    pool.slot_cv.notify_all();
}

PinnedSlotLease AcquirePinnedSlot(size_t min_bytes, bool block_if_busy) {
    tenzza::runtime::lock_order::AssertCanAcquire(tenzza::runtime::lock_order::kPinnedRingSlot);

    PinnedSlotLease lease;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return lease;
    }

    auto &pool = Pool();
    const size_t slot_bytes = pool.ResolveRingSlotBytes(0);
    // Never block on slot_cv if min_bytes exceeds a single ring slot.
    if (min_bytes <= slot_bytes) {
        int free_slot = -1;
        {
            std::unique_lock<std::mutex> lk(pool.slot_mu);
            const size_t want_pbytes = GlobalPool::RoundSlotBytes(min_bytes, slot_bytes);
            auto find_free_slot = [&]() -> int {
                // Prefer an already-allocated free slot large enough for min_bytes with warm device staging.
                for (unsigned s = 0; s < kPinnedRingSlots; ++s) {
                    if ((pool.pinned_slot_mask & (1u << s)) == 0u &&
                        pool.ring_ready[s].load(std::memory_order_relaxed) &&
                        !pool.ring_device_drained[s].load(std::memory_order_relaxed) &&
                        pool.ring_alloc_bytes[s].load(std::memory_order_relaxed) >= want_pbytes) {
                        return static_cast<int>(s);
                    }
                }
                for (unsigned s = 0; s < kPinnedRingSlots; ++s) {
                    if ((pool.pinned_slot_mask & (1u << s)) == 0u &&
                        pool.ring_ready[s].load(std::memory_order_relaxed) &&
                        pool.ring_alloc_bytes[s].load(std::memory_order_relaxed) >= want_pbytes) {
                        return static_cast<int>(s);
                    }
                }
                for (unsigned s = 0; s < kPinnedRingSlots; ++s) {
                    if ((pool.pinned_slot_mask & (1u << s)) == 0u &&
                        pool.ring_ready[s].load(std::memory_order_relaxed)) {
                        return static_cast<int>(s);
                    }
                }
                for (unsigned s = 0; s < kPinnedRingSlots; ++s) {
                    if ((pool.pinned_slot_mask & (1u << s)) == 0u) {
                        return static_cast<int>(s);
                    }
                }
                return -1;
            };
            free_slot = find_free_slot();
            if (free_slot < 0 && block_if_busy) {
                pool.slot_cv.wait(lk, [&]() {
                    return (pool.pinned_slot_mask & kAllRingSlotsMask) != kAllRingSlotsMask;
                });
                free_slot = find_free_slot();
            }
            if (free_slot >= 0) {
                pool.pinned_slot_mask |= static_cast<uint8_t>(1u << free_slot);
            }
        }

        if (free_slot >= 0) {
            if (pool.EnsureRingSlot(static_cast<unsigned>(free_slot), 0, min_bytes)) {
                const size_t actual_bytes =
                    pool.ring_alloc_bytes[free_slot].load(std::memory_order_acquire);
                lease.pinned = pool.ring_pinned[free_slot];
                lease.bytes = actual_bytes;
                lease.device_staging = pool.ring_device[free_slot];
                lease.device_staging_bytes =
                    pool.ring_device[free_slot] ? (actual_bytes >> 1u) : 0u;
                lease.stream = pool.ring_streams[free_slot];
                lease.event = pool.ring_events[free_slot];
                lease.slot_idx = free_slot;
                lease.from_pool = true;
                lease.valid = true;
                tenzza::runtime::lock_order::OnAcquire(tenzza::runtime::lock_order::kPinnedRingSlot);
                lease.track_lock_order = true;
                return lease;
            }
            {
                std::lock_guard<std::mutex> lk(pool.slot_mu);
                pool.pinned_slot_mask &= static_cast<uint8_t>(~(1u << free_slot));
            }
            pool.slot_cv.notify_one();
        }
    }

    // Fallback: allocate private pinned buffer + dedicated non-blocking stream & event.
    const size_t alloc_bytes = std::max<size_t>(min_bytes, 4096u);
    lease.from_pool = false;
    lease.slot_idx = -1;
    if (hipHostMalloc(&lease.pinned, alloc_bytes, hipHostMallocNonCoherent) != hipSuccess) {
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
    tenzza::runtime::lock_order::OnAcquire(tenzza::runtime::lock_order::kPinnedRingSlot);
    lease.track_lock_order = true;
    return lease;
}

Lease Acquire(unsigned workers, size_t pinned_bytes, size_t device_bytes) {
    Lease lease;
    if (!workers || workers > kMaxPoolWorkers) return lease;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) return lease;

    auto &pool = Pool();
    if (pinned_bytes <= kDefaultPinnedBytes && device_bytes <= kDefaultDeviceBytes) {
        const bool need_pinned = (pinned_bytes > 0u);
        const bool need_device = (device_bytes > 0u);
        bool reserved = false;
        {
            std::lock_guard<std::mutex> lk(pool.slot_mu);
            if (!pool.legacy_streams_in_use && (!need_pinned || !pool.legacy_pinned_in_use) &&
                (!need_device || !pool.device_slab_in_use)) {
                pool.legacy_streams_in_use = true;
                if (need_pinned) pool.legacy_pinned_in_use = true;
                if (need_device) pool.device_slab_in_use = true;
                reserved = true;
            }
        }
        if (reserved) {
            if (pool.EnsureLegacyResources(0, need_pinned, need_device, device_bytes)) {
                lease.pinned = need_pinned ? pool.pinned : nullptr;
                lease.pinned_bytes = need_pinned ? pool.pinned_bytes : 0u;
                lease.device = need_device ? pool.device : nullptr;
                lease.device_bytes = need_device ? pool.device_bytes : 0u;
                lease.workers = workers;
                for (unsigned w = 0; w < workers; ++w) {
                    lease.streams[w] = pool.streams[w];
                    for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
                        lease.events[w][s] = pool.events[w][s];
                    }
                }
                lease.claimed_slot_mask = need_pinned ? 1u : 0u;
                lease.claimed_device = need_device;
                lease.from_pool = true;
                lease.valid = true;
                return lease;
            }
            {
                std::lock_guard<std::mutex> lk(pool.slot_mu);
                if (need_pinned) pool.legacy_pinned_in_use = false;
                if (need_device) pool.device_slab_in_use = false;
                pool.legacy_streams_in_use = false;
            }
            pool.slot_cv.notify_all();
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

} // namespace tenzza::runtime::fast_pool
