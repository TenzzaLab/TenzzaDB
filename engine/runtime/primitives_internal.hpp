// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers for Tenzza core primitives (gather, scan/sort, device pool).
// Intentionally excludes CUB/rocPRIM headers (encapsulated inside primitives_*.hip).
#pragma once

#include "tenzza_primitives_api.h"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/gpu_compat.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

#ifndef TENZZA_INTERNAL_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define TENZZA_INTERNAL_EXPORT __attribute__((visibility("default")))
#else
#define TENZZA_INTERNAL_EXPORT
#endif
#endif

namespace tenzza::runtime::prim_core {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint32_t kValidOrderMask =
    static_cast<uint32_t>(TENZZA_ORDER_DESC) |
    static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1u) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int CachedDeviceCount() {
    static std::atomic<int> cached{0};
    int c = cached.load(std::memory_order_relaxed);
    if (c <= 0) {
        int n = 0;
        if (!HipFail(hipGetDeviceCount(&n)) && n > 0) {
            cached.store(n, std::memory_order_relaxed);
            c = n;
        }
    }
    return c;
}

inline int32_t ValidateDeviceFast(int32_t device_id, bool ensure_current) {
    if (device_id < 0) return TENZZA_PRIM_ERR_INVALID_ARG;
    const int count = CachedDeviceCount();
    if (count <= 0 || device_id >= count) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (ensure_current) {
        int cur = -1;
        if (hipGetDevice(&cur) != hipSuccess || cur != device_id) {
            if (HipFail(hipSetDevice(device_id))) return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    return TENZZA_PRIM_OK;
}

inline int32_t ValidateDevice(int32_t device_id) {
    return ValidateDeviceFast(device_id, true);
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

// Immortal per-device0 pool of timing-disabled events so DefaultStreamFence avoids
// per-op hipEventCreateWithFlags/hipEventDestroy WDDM driver thunks on hot paths.
struct FenceEventPool {
    static constexpr size_t kMaxCachedEvents = 64u;
    std::mutex mu;
    std::vector<hipEvent_t> free_events;
};

inline FenceEventPool &GetFenceEventPool() {
    static auto *pool = new FenceEventPool();
    return *pool;
}

inline hipEvent_t AcquireFenceEvent(int32_t device_id) {
    if (device_id == 0) {
        auto &pool = GetFenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (!pool.free_events.empty()) {
            hipEvent_t ev = pool.free_events.back();
            pool.free_events.pop_back();
            return ev;
        }
    }
    hipEvent_t ev = nullptr;
    if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return nullptr;
    return ev;
}

inline void ReleaseFenceEvent(hipEvent_t ev, int32_t device_id) {
    if (ev == nullptr) return;
    if (device_id == 0 && hipEventQuery(ev) == hipSuccess) {
        auto &pool = GetFenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.free_events.size() < FenceEventPool::kMaxCachedEvents) {
            pool.free_events.push_back(ev);
            return;
        }
    } else {
        (void)hipGetLastError();
    }
    (void)hipEventDestroy(ev);
}

// Orders a non-blocking ArenaPool stream after any pending legacy default-stream
// (stream 0) work via a GPU-side event without stalling other non-blocking slots.
// Declare before ExecSlotLease so slot teardown syncs the stream prior to destroy.
struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    int32_t dev_id = -1;
    bool Wait(hipStream_t stream, int32_t device_id = -1) {
        if (device_id < 0) {
            int cur = -1;
            if (hipGetDevice(&cur) == hipSuccess) device_id = cur;
        }
        dev_id = device_id;
        ev = AcquireFenceEvent(dev_id);
        if (ev == nullptr) return false;
        return !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) {
            ReleaseFenceEvent(ev, dev_id);
            ev = nullptr;
        }
    }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc(uint8_t *ptr, size_t capacity) : base(ptr), cap(capacity), off(0u) {}

    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr : static_cast<T *>(AllocBytes(bytes));
    }
};

// Packs 256 per-thread validity flags into 4 LSB-first uint64_t words with zero races
// and zero warp-size assumptions (safe on both wave32 and wave64).
__device__ inline void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag, uint64_t block_row,
                                          uint64_t total_rows, uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + tid;
        if ((word_idx << 6u) < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

} // namespace tenzza::runtime::prim_core
