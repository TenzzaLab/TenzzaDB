// SPDX-License-Identifier: Apache-2.0
// Constructive stream-safe device memory RAII and async pinned H2D staging.
// Zero C ABI exports (pure internal C++20 runtime header).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_primitives_api.h"
#include "runtime/gpu_compat.hpp"

#include <cstddef>
#include <cstdint>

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
    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess && prev_dev >= 0);
    const bool switched = (dev >= 0 && (!have_prev || prev_dev != dev));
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
        dev = d;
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

} // namespace tenzza::runtime
