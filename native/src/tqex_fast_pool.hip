// SPDX-License-Identifier: Apache-2.0
#include "tqex_fast_pool.hpp"

#include <atomic>
#include <mutex>
#include <utility>

namespace tqex_fast_pool {
namespace {

struct GlobalPool {
    std::mutex init_mu;
    std::atomic<bool> ready{false};
    std::atomic<bool> in_use{false};
    uint8_t *pinned = nullptr;
    size_t pinned_bytes = 0;
    uint8_t *device = nullptr;
    size_t device_bytes = 0;
    hipStream_t streams[kMaxPoolWorkers]{};
    hipEvent_t events[kMaxPoolWorkers][kPoolSlotsPerWorker]{};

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
        bool ok = true;
        for (unsigned w = 0; w < kMaxPoolWorkers && ok; ++w) {
            ok = hipStreamCreateWithFlags(&st[w], hipStreamNonBlocking) == hipSuccess;
            for (unsigned s = 0; s < kPoolSlotsPerWorker && ok; ++s) {
                ok = hipEventCreateWithFlags(&ev[w][s], hipEventDisableTiming) == hipSuccess;
            }
        }
        if (!ok) {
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

Lease::Lease(Lease &&other) noexcept { *this = std::move(other); }

Lease &Lease::operator=(Lease &&other) noexcept {
    if (this == &other) return *this;
    Release();
    pinned = other.pinned;
    pinned_bytes = other.pinned_bytes;
    device = other.device;
    device_bytes = other.device_bytes;
    workers = other.workers;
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
    other.from_pool = false;
    other.valid = false;
    return *this;
}

Lease::~Lease() { Release(); }

void Lease::Release() {
    if (!valid) return;
    for (unsigned w = 0; w < workers; ++w) {
        if (streams[w]) (void)hipStreamSynchronize(streams[w]);
    }
    if (from_pool) {
        Pool().in_use.store(false, std::memory_order_release);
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
    from_pool = false;
    valid = false;
}

bool WarmPool(int device) { return Pool().EnsureInitialized(device); }

Lease Acquire(unsigned workers, size_t pinned_bytes, size_t device_bytes) {
    Lease lease;
    if (!workers || workers > kMaxPoolWorkers) return lease;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) return lease;

    auto &pool = Pool();
    if (pinned_bytes <= kDefaultPinnedBytes && device_bytes <= kDefaultDeviceBytes &&
        pool.EnsureInitialized(0)) {
        bool expected = false;
        if (pool.in_use.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
            lease.pinned = pool.pinned;
            lease.pinned_bytes = pool.pinned_bytes;
            lease.device = pool.device;
            lease.device_bytes = pool.device_bytes;
            lease.workers = workers;
            for (unsigned w = 0; w < workers; ++w) {
                lease.streams[w] = pool.streams[w];
                for (unsigned s = 0; s < kPoolSlotsPerWorker; ++s) {
                    lease.events[w][s] = pool.events[w][s];
                }
            }
            lease.from_pool = true;
            lease.valid = true;
            return lease;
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
