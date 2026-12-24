// SPDX-License-Identifier: Apache-2.0
// Constructive stream-safe device memory RAII and async pinned H2D staging.
// Zero C ABI exports (pure internal C++20 runtime header).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_primitives_api.h"
#include "runtime/gpu_compat.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>

namespace tenzza::runtime {

// Releases `d_ptr` safely with respect to in-flight work on `stream` (including
// legacy default stream 0 when `stream == nullptr`, queried on `device_id`):
//   - Fast path (0 events, 0 stalls): if `d_ptr == nullptr`, returns 0; if
//     `hipStreamQuery(stream) == hipSuccess`, frees immediately through
//     `MemoryArbitrator::Free`.
//   - Async/error path: if `hipStreamQuery(stream) == hipErrorNotReady`,
//     records a pooled timing-disabled `hipEvent_t` on `stream` and enqueues
//     `{d_ptr, ev}` onto `MemoryArbitrator`'s bounded deferred-free queue
//     (drained lazily on subsequent Alloc/Free and synchronously on
//     OOM/Reclaim/Trim/SetBudget). Falls back cleanly to
//     `hipStreamSynchronize(stream)` + immediate free on cap or event failure.
int32_t DeviceFreeOnStream(void *d_ptr, int32_t device_id, hipStream_t stream);

// Synchronizes `stream` on `dev` while preserving the caller's current device
// and without swallowing pending non-NotReady CUDA/HIP errors.
inline void SyncStreamOnDevice(int32_t dev, hipStream_t stream) noexcept {
    if (dev < 0) {
        (void)hipStreamSynchronize(stream);
        return;
    }
    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess && prev_dev >= 0);
    const bool switched = (!have_prev || prev_dev != dev);
    if (switched) {
        (void)hipSetDevice(dev);
    }
    (void)hipStreamSynchronize(stream);
    if (switched && have_prev) {
        (void)hipSetDevice(prev_dev);
    }
}

// Copies `bytes` from pageable host memory `h_src` to device memory `d_dst` on
// `stream` without leaving any host lifetime dependency on `h_src` after return:
//   - `bytes == 0`: returns 0 immediately.
//   - `bytes <= 64 KiB` (discrete device 0): copies into a pooled 64 KiB pinned
//     staging slot, launches `hipMemcpyAsync` on `stream`, records the slot's
//     completion event, and returns immediately with zero host stall.
//   - `64 KiB < bytes <= 256 KiB` (discrete device 0): chunks across pooled
//     pinned slots with zero host stall when slots are available.
//   - `bytes > 256 KiB`, non-zero device, UMA, or pool exhaustion: launches
//     `hipMemcpyAsync` and synchronizes `stream` before returning so `h_src`
//     is guaranteed consumed before the caller mutates or destroys it.
int32_t StageH2DAsync(void *d_dst, const void *h_src, size_t bytes, int32_t device_id,
                      hipStream_t stream);

// Constructively stream-safe RAII owner for device memory allocated via
// `tenzza_device_alloc`. Destruction and `Reset()` automatically invoke
// `DeviceFreeOnStream(ptr, dev, stream)` unless explicitly marked synced,
// making C++ declaration-order bugs and missing error-path stream syncs
// structurally impossible.
struct StreamScopedDeviceBuf {
    void *ptr = nullptr;
    int32_t dev = 0;
    hipStream_t stream = nullptr;
    bool stream_bound = false;
    bool synced = false;

    StreamScopedDeviceBuf() noexcept = default;
    explicit StreamScopedDeviceBuf(int32_t d) noexcept : dev(d) {}
    StreamScopedDeviceBuf(int32_t d, hipStream_t s) noexcept
        : dev(d), stream(s), stream_bound(true) {}

    StreamScopedDeviceBuf(const StreamScopedDeviceBuf &) = delete;
    StreamScopedDeviceBuf &operator=(const StreamScopedDeviceBuf &) = delete;

    StreamScopedDeviceBuf(StreamScopedDeviceBuf &&o) noexcept
        : ptr(o.ptr),
          dev(o.dev),
          stream(o.stream),
          stream_bound(o.stream_bound),
          synced(o.synced) {
        o.ptr = nullptr;
        o.stream = nullptr;
        o.stream_bound = false;
        o.synced = false;
    }

    StreamScopedDeviceBuf &operator=(StreamScopedDeviceBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            dev = o.dev;
            stream = o.stream;
            stream_bound = o.stream_bound;
            synced = o.synced;
            o.ptr = nullptr;
            o.stream = nullptr;
            o.stream_bound = false;
            o.synced = false;
        }
        return *this;
    }

    ~StreamScopedDeviceBuf() { Reset(); }

    bool Alloc(uint64_t bytes, int32_t d, hipStream_t s) {
        Reset();
        dev = d;
        stream = s;
        stream_bound = true;
        synced = false;
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, dev) == TENZZA_PRIM_OK && ptr != nullptr;
    }

    bool Alloc(uint64_t bytes, int32_t d) {
        Reset();
        if (d != dev) {
            stream = nullptr;
            stream_bound = false;
        }
        dev = d;
        synced = false;
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, dev) == TENZZA_PRIM_OK && ptr != nullptr;
    }

    bool AllocOnStream(uint64_t bytes, hipStream_t s) {
        Reset();
        stream = s;
        stream_bound = true;
        synced = false;
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, dev) == TENZZA_PRIM_OK && ptr != nullptr;
    }

    bool Alloc(uint64_t bytes) {
        Reset();
        synced = false;
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, dev) == TENZZA_PRIM_OK && ptr != nullptr;
    }

    template <typename T>
    bool AllocElems(uint64_t count, int32_t d, hipStream_t s) {
        if (count > std::numeric_limits<uint64_t>::max() / sizeof(T)) {
            Reset();
            return false;
        }
        return Alloc(count * sizeof(T), d, s);
    }

    template <typename T>
    bool AllocElems(uint64_t count, int32_t d) {
        if (count > std::numeric_limits<uint64_t>::max() / sizeof(T)) {
            Reset();
            return false;
        }
        return Alloc(count * sizeof(T), d);
    }

    template <typename T>
    bool AllocElems(uint64_t count) {
        if (count > std::numeric_limits<uint64_t>::max() / sizeof(T)) {
            Reset();
            return false;
        }
        return Alloc(count * sizeof(T));
    }

    static StreamScopedDeviceBuf Adopt(void *p, int32_t d) noexcept {
        StreamScopedDeviceBuf buf;
        buf.ptr = p;
        buf.dev = d;
        buf.stream = nullptr;
        buf.stream_bound = false;
        buf.synced = false;
        return buf;
    }

    static StreamScopedDeviceBuf AdoptOnStream(void *p, int32_t d, hipStream_t s) noexcept {
        StreamScopedDeviceBuf buf;
        buf.ptr = p;
        buf.dev = d;
        buf.stream = s;
        buf.stream_bound = true;
        buf.synced = false;
        return buf;
    }

    // Rebinds stream association. If a live buffer is already bound to a different
    // unsynced stream, synchronizes the prior stream first so outstanding work on
    // the old stream cannot race with the new owner.
    void BindStream(hipStream_t s) noexcept {
        if (ptr != nullptr && stream_bound && !synced && stream != s) {
            SyncStreamOnDevice(dev, stream);
        }
        stream = s;
        stream_bound = true;
        synced = false;
    }

    void MarkSynced() noexcept { synced = true; }

    void *Release() noexcept {
        void *p = ptr;
        ptr = nullptr;
        synced = false;
        return p;
    }

    void Reset() noexcept {
        if (ptr != nullptr) {
            void *p = ptr;
            ptr = nullptr;
            if (synced || !stream_bound) {
                (void)tenzza_device_free(p, dev);
            } else {
                (void)DeviceFreeOnStream(p, dev, stream);
            }
        }
        synced = false;
    }

    template <typename T>
    T *As() const noexcept {
        return static_cast<T *>(ptr);
    }

    explicit operator bool() const noexcept { return ptr != nullptr; }
};

// Canonical RAII stream synchronization guard for exception/early-return safety.
// Preserves pending non-NotReady CUDA/HIP errors and supports both dirty-flag and
// Arm/Disarm/MarkDirty/MarkSynced caller patterns.
struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    int32_t dev = -1;
    bool dirty = false;
    bool sync_default_stream = false;

    StreamSyncGuard() noexcept = default;
    explicit StreamSyncGuard(hipStream_t s, int32_t d = -1,
                             bool allow_default_stream = false) noexcept
        : stream(s), dev(d), dirty(false), sync_default_stream(allow_default_stream) {}

    StreamSyncGuard(const StreamSyncGuard &) = delete;
    StreamSyncGuard &operator=(const StreamSyncGuard &) = delete;

    void Arm(hipStream_t s, int32_t d = -1, bool allow_default_stream = false) noexcept {
        if (dirty &&
            (stream != s || dev != d || (sync_default_stream && !allow_default_stream)) &&
            (stream != nullptr || sync_default_stream)) {
            SyncNow();
        }
        stream = s;
        dev = d;
        sync_default_stream = allow_default_stream;
        dirty = true;
    }

    void Disarm() noexcept { dirty = false; }
    void MarkDirty() noexcept { dirty = true; }
    void MarkSynced() noexcept { dirty = false; }

    bool Active() const noexcept {
        return dirty && (stream != nullptr || sync_default_stream);
    }

    void SyncNow() noexcept {
        if (dirty && (stream != nullptr || sync_default_stream)) {
            SyncStreamOnDevice(dev, stream);
            ClearHipNotReadyLastError();
        }
        dirty = false;
    }

    ~StreamSyncGuard() noexcept { SyncNow(); }
};

// Immortal fixed-capacity per-device0 pool of timing-disabled events so
// DefaultStreamFence avoids per-op hipEventCreateWithFlags/hipEventDestroy
// driver thunks on hot paths without static-teardown destructor hazards.
struct DefaultStreamFenceEventPool {
    static constexpr size_t kMaxCachedEvents = 64u;
    std::mutex mu;
    hipEvent_t free_events[kMaxCachedEvents]{};
    size_t count = 0u;
};

inline DefaultStreamFenceEventPool &GetDefaultStreamFenceEventPool() noexcept {
    static auto *pool = new DefaultStreamFenceEventPool();
    return *pool;
}

// RAII helper that activates `dev` (when >= 0) only if it differs from the
// current device and restores the previous device on scope exit, without ever
// clearing or overwriting a prior pending CUDA/HIP error.
struct ScopedFenceDeviceGuard {
    int prev_dev = -1;
    bool have_prev = false;
    bool switched = false;
    bool ok = true;

    explicit ScopedFenceDeviceGuard(int32_t dev) noexcept {
        if (dev < 0) return;
        const hipError_t prior = hipPeekAtLastError();
        const bool had_prior = (prior != hipSuccess && prior != hipErrorNotReady);
        if (hipGetDevice(&prev_dev) == hipSuccess && prev_dev >= 0) {
            have_prev = true;
        } else if (!had_prior) {
            (void)hipGetLastError();
        }
        if (!have_prev || prev_dev != dev) {
            if (hipSetDevice(dev) == hipSuccess) {
                switched = true;
            } else {
                ok = false;
                if (!had_prior) (void)hipGetLastError();
            }
        }
    }

    ScopedFenceDeviceGuard(const ScopedFenceDeviceGuard &) = delete;
    ScopedFenceDeviceGuard &operator=(const ScopedFenceDeviceGuard &) = delete;

    ~ScopedFenceDeviceGuard() noexcept {
        if (switched && have_prev) {
            const hipError_t prior = hipPeekAtLastError();
            const bool had_prior = (prior != hipSuccess && prior != hipErrorNotReady);
            if (hipSetDevice(prev_dev) != hipSuccess && !had_prior) {
                (void)hipGetLastError();
            }
        }
    }
};

inline hipEvent_t AcquireFenceEvent(int32_t device_id) noexcept {
    if (device_id == 0) {
        auto &pool = GetDefaultStreamFenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.count > 0u) {
            return pool.free_events[--pool.count];
        }
    }
    ScopedFenceDeviceGuard dev_guard(device_id);
    if (!dev_guard.ok) return nullptr;
    const hipError_t prior = hipPeekAtLastError();
    const bool had_prior = (prior != hipSuccess && prior != hipErrorNotReady);
    hipEvent_t ev = nullptr;
    const hipError_t err = hipEventCreateWithFlags(&ev, hipEventDisableTiming);
    if (err != hipSuccess || ev == nullptr) {
        if (err != hipSuccess && !had_prior) (void)hipGetLastError();
        return nullptr;
    }
    return ev;
}

inline void ReleaseFenceEvent(hipEvent_t ev, int32_t device_id) noexcept {
    if (ev == nullptr) return;
    ScopedFenceDeviceGuard dev_guard(device_id);
    const hipError_t prior = hipPeekAtLastError();
    bool had_prior = (prior != hipSuccess && prior != hipErrorNotReady);
    if (device_id == 0 && dev_guard.ok) {
        const hipError_t q = hipEventQuery(ev);
        if (q == hipSuccess) {
            auto &pool = GetDefaultStreamFenceEventPool();
            std::lock_guard<std::mutex> lk(pool.mu);
            if (pool.count < DefaultStreamFenceEventPool::kMaxCachedEvents) {
                pool.free_events[pool.count++] = ev;
                return;
            }
        } else if (q == hipErrorNotReady) {
            if (!had_prior) ClearHipNotReadyLastError();
        } else {
            had_prior = true;
        }
    }
    if (hipEventDestroy(ev) != hipSuccess && !had_prior) {
        (void)hipGetLastError();
    }
}

// Non-blocking GPU-side event dependency fence ordering a target stream after any
// pending default-stream (stream 0) work and optional `extra_src` stream work.
// Never calls hipStreamSynchronize. Declare before ExecSlotLease when pairing
// with pooled arena streams so slot teardown completes prior to event release.
struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    hipEvent_t ev_extra = nullptr;
    int32_t dev_id = -1;

    DefaultStreamFence() noexcept = default;
    DefaultStreamFence(const DefaultStreamFence &) = delete;
    DefaultStreamFence &operator=(const DefaultStreamFence &) = delete;

    DefaultStreamFence(DefaultStreamFence &&o) noexcept
        : ev(o.ev), ev_extra(o.ev_extra), dev_id(o.dev_id) {
        o.ev = nullptr;
        o.ev_extra = nullptr;
        o.dev_id = -1;
    }

    DefaultStreamFence &operator=(DefaultStreamFence &&o) noexcept {
        if (this != &o) {
            Reset();
            ev = o.ev;
            ev_extra = o.ev_extra;
            dev_id = o.dev_id;
            o.ev = nullptr;
            o.ev_extra = nullptr;
            o.dev_id = -1;
        }
        return *this;
    }

    ~DefaultStreamFence() noexcept { Reset(); }

    void Reset() noexcept {
        if (ev == nullptr && ev_extra == nullptr) {
            dev_id = -1;
            return;
        }
        ScopedFenceDeviceGuard dev_guard(dev_id);
        if (ev_extra != nullptr) {
            ReleaseFenceEvent(ev_extra, dev_id);
            ev_extra = nullptr;
        }
        if (ev != nullptr) {
            ReleaseFenceEvent(ev, dev_id);
            ev = nullptr;
        }
        dev_id = -1;
    }

    bool Wait(hipStream_t stream, int32_t device_id) noexcept {
        return Wait(stream, nullptr, device_id);
    }

    bool Wait(hipStream_t stream, hipStream_t extra_src = nullptr,
              int32_t device_id = -1) noexcept {
        Reset();
        const hipError_t prior = hipPeekAtLastError();
        const bool had_prior = (prior != hipSuccess && prior != hipErrorNotReady);

        int32_t target_dev = device_id;
        if (target_dev < 0) {
            int cur = -1;
            if (hipGetDevice(&cur) == hipSuccess && cur >= 0) {
                target_dev = cur;
            } else if (!had_prior) {
                (void)hipGetLastError();
            }
        }

        ScopedFenceDeviceGuard dev_guard(device_id);
        if (!dev_guard.ok) {
            return false;
        }
        dev_id = target_dev;

        bool ok = true;
        if (stream != nullptr) {
            ev = AcquireFenceEvent(dev_id);
            if (ev == nullptr ||
                hipEventRecord(ev, nullptr) != hipSuccess ||
                hipStreamWaitEvent(stream, ev, 0u) != hipSuccess) {
                if (!had_prior) (void)hipGetLastError();
                ok = false;
            }
        }
        if (ok && extra_src != nullptr && extra_src != stream) {
            ev_extra = AcquireFenceEvent(dev_id);
            if (ev_extra == nullptr ||
                hipEventRecord(ev_extra, extra_src) != hipSuccess ||
                hipStreamWaitEvent(stream, ev_extra, 0u) != hipSuccess) {
                if (!had_prior) (void)hipGetLastError();
                ok = false;
            }
        }
        if (!ok) {
            Reset();
        }
        return ok;
    }
};

} // namespace tenzza::runtime
