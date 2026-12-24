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

// Releases `d_ptr` safely with respect to in-flight work on `stream`:
//   - Fast path (0 events, 0 stalls): if `d_ptr == nullptr`, returns 0; if
//     `stream == nullptr` or `hipStreamQuery(stream) == hipSuccess`, frees
//     immediately through `MemoryArbitrator::Free`.
//   - Async/error path: if `hipStreamQuery(stream) == hipErrorNotReady`,
//     records a pooled timing-disabled `hipEvent_t` on `stream` and enqueues
//     `{d_ptr, ev}` onto `MemoryArbitrator`'s deferred-free queue (drained
//     lazily on subsequent Alloc/Free and synchronously on OOM/Reclaim/Trim/SetBudget).
//     Falls back cleanly to `hipStreamSynchronize(stream)` + immediate free if
//     event creation or recording fails.
int32_t DeviceFreeOnStream(void *d_ptr, int32_t device_id, hipStream_t stream);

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
    bool synced = false;

    explicit StreamScopedDeviceBuf(int32_t d = 0, hipStream_t s = nullptr) noexcept
        : dev(d), stream(s) {}

    StreamScopedDeviceBuf(const StreamScopedDeviceBuf &) = delete;
    StreamScopedDeviceBuf &operator=(const StreamScopedDeviceBuf &) = delete;

    StreamScopedDeviceBuf(StreamScopedDeviceBuf &&o) noexcept
        : ptr(o.ptr), dev(o.dev), stream(o.stream), synced(o.synced) {
        o.ptr = nullptr;
        o.synced = false;
    }

    StreamScopedDeviceBuf &operator=(StreamScopedDeviceBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            dev = o.dev;
            stream = o.stream;
            synced = o.synced;
            o.ptr = nullptr;
            o.synced = false;
        }
        return *this;
    }

    ~StreamScopedDeviceBuf() { Reset(); }

    bool Alloc(uint64_t bytes, int32_t d, hipStream_t s = nullptr) {
        Reset();
        dev = d;
        stream = s;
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

    void BindStream(hipStream_t s) noexcept {
        stream = s;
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
            if (synced) {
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
