// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers for Tenzza core primitives (gather, scan/sort, device pool).
// Intentionally excludes CUB/rocPRIM headers (encapsulated inside primitives_*.hip).
#pragma once

#include "tenzza_primitives_api.h"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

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

using tenzza::runtime::AcquireFenceEvent;
using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::ReleaseFenceEvent;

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

// Wave32/wave64-safe warp-ballot LSB-first validity bitmask packer (256 rows -> 4 uint64_t words).
// MUST be called uniformly by all 256 threads in the block.
// Guarantees trailing bits >= total_rows are strictly zero (callers pass valid_flag == 0 OOB).
__device__ __forceinline__ void PackBlockValidBits(uint32_t *s_warp_masks, uint8_t valid_flag,
                                                   uint64_t block_row, uint64_t total_rows,
                                                   uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    const int pred = (valid_flag != 0u) ? 1 : 0;
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) {
        const uint64_t word = static_cast<uint64_t>(__ballot(pred));
        if ((tid & 63u) == 0u) {
            const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid >> 6u);
            if ((word_idx << 6u) < total_rows) dst_valid[word_idx] = word;
        }
        return;
    }
    const uint32_t m = static_cast<uint32_t>(__ballot(pred));
#else
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, pred);
#endif
    if ((tid & 31u) == 0u) s_warp_masks[tid >> 5u] = m;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        if ((word_idx << 6u) < total_rows) {
            const uint64_t lo = static_cast<uint64_t>(s_warp_masks[tid * 2u]);
            const uint64_t hi = static_cast<uint64_t>(s_warp_masks[tid * 2u + 1u]);
            dst_valid[word_idx] = lo | (hi << 32u);
        }
    }
    __syncthreads();
}

// Overload for byte-typed shared staging buffers (e.g., __shared__ uint8_t s_valid[256]).
__device__ __forceinline__ void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag,
                                                   uint64_t block_row, uint64_t total_rows,
                                                   uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    const int pred = (valid_flag != 0u) ? 1 : 0;
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) {
        const uint64_t word = static_cast<uint64_t>(__ballot(pred));
        if ((tid & 63u) == 0u) {
            const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid >> 6u);
            if ((word_idx << 6u) < total_rows) dst_valid[word_idx] = word;
        }
        return;
    }
    const uint32_t m = static_cast<uint32_t>(__ballot(pred));
#else
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, pred);
#endif
    if ((tid & 31u) == 0u) {
        const uint32_t base = (tid >> 5u) * 4u;
        s_valid[base + 0u] = static_cast<uint8_t>(m & 0xFFu);
        s_valid[base + 1u] = static_cast<uint8_t>((m >> 8u) & 0xFFu);
        s_valid[base + 2u] = static_cast<uint8_t>((m >> 16u) & 0xFFu);
        s_valid[base + 3u] = static_cast<uint8_t>((m >> 24u) & 0xFFu);
    }
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        if ((word_idx << 6u) < total_rows) {
            const uint32_t base = tid * 8u;
            uint64_t word = 0ULL;
            for (uint32_t b = 0u; b < 8u; ++b) {
                word |= static_cast<uint64_t>(s_valid[base + b]) << (b * 8u);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

} // namespace tenzza::runtime::prim_core
