// SPDX-License-Identifier: Apache-2.0
// Block-cooperative shared-memory FSST symbol-table and symbol-length caches with
// double-barrier (WAR + RAW) uniform segment reload for GPU kernels.
// Zero dependency on engine/string/; portable NVIDIA CUDA + AMD ROCm HIP (wave32/64,
// blockDim.x-generic, trivial POD layout for __shared__ & unions).
#pragma once

#include "runtime/gpu_compat.hpp"

#include <cstdint>

namespace tenzza::storage {

constexpr uint32_t kFsstSymTableSize = 256u;
constexpr uint32_t kFsstUnloadedSeg = 0xFFFFFFFFu;
constexpr uint32_t kFsstClearedSeg = 0xFFFFFFFEu;

// Block-cooperative SMEM cache holding a 256-entry FSST symbol table (sym[256] + slen[256]).
// Every method calling __syncthreads() MUST execute in 100% block-uniform control flow with
// a uniform per-thread register `loaded_seg` initialized to kUnloadedSeg (0xFFFFFFFFu).
struct BlockFsstSymCache {
    static constexpr uint32_t kUnloadedSeg = kFsstUnloadedSeg;
    static constexpr uint32_t kClearedSeg = kFsstClearedSeg;

    uint64_t sym[kFsstSymTableSize];
    uint8_t slen[kFsstSymTableSize];

    __device__ __forceinline__ bool Load(const uint64_t *__restrict__ d_syms,
                                         const uint8_t *__restrict__ d_slens, uint32_t fsst_seg,
                                         uint32_t &loaded_seg) {
        return LoadWith(d_syms, d_slens, fsst_seg, loaded_seg,
                        [](uint32_t, uint64_t, uint8_t) {});
    }

    template <typename ExtraFn>
    __device__ __forceinline__ bool LoadWith(const uint64_t *__restrict__ d_syms,
                                             const uint8_t *__restrict__ d_slens, uint32_t fsst_seg,
                                             uint32_t &loaded_seg, ExtraFn &&extra_fn) {
        if (fsst_seg == loaded_seg && loaded_seg < kClearedSeg) return false;
        if (loaded_seg != kUnloadedSeg) __syncthreads();
        const uint64_t fbase = static_cast<uint64_t>(fsst_seg) * 256ULL;
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            const uint64_t sw = d_syms[fbase + i];
            const uint8_t sl = d_slens[fbase + i];
            sym[i] = sw;
            slen[i] = sl;
            extra_fn(i, sw, sl);
        }
        __syncthreads();
        loaded_seg = fsst_seg;
        return true;
    }

    __device__ __forceinline__ bool LoadLenOnly(const uint8_t *__restrict__ d_slens,
                                                uint32_t fsst_seg, uint32_t &loaded_seg) {
        if (fsst_seg == loaded_seg && loaded_seg < kClearedSeg) return false;
        if (loaded_seg != kUnloadedSeg) __syncthreads();
        const uint64_t fbase = static_cast<uint64_t>(fsst_seg) * 256ULL;
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            slen[i] = d_slens[fbase + i];
        }
        __syncthreads();
        loaded_seg = fsst_seg;
        return true;
    }

    // Double-barrier uniform transform without writing sym[]/slen[] (safe inside unions).
    template <typename TransformFn>
    __device__ __forceinline__ static bool LoadTransformOnly(const uint64_t *__restrict__ d_syms,
                                                             const uint8_t *__restrict__ d_slens,
                                                             uint32_t fsst_seg,
                                                             uint32_t &loaded_seg,
                                                             TransformFn &&transform_fn) {
        if (fsst_seg == loaded_seg && loaded_seg < kClearedSeg) return false;
        if (loaded_seg != kUnloadedSeg) __syncthreads();
        const uint64_t fbase = static_cast<uint64_t>(fsst_seg) * 256ULL;
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            transform_fn(i, d_syms[fbase + i], d_slens[fbase + i]);
        }
        __syncthreads();
        loaded_seg = fsst_seg;
        return true;
    }

    __device__ __forceinline__ bool Clear(uint32_t &loaded_seg) {
        return ClearWith(loaded_seg, [](uint32_t) {});
    }

    template <typename ExtraFn>
    __device__ __forceinline__ bool ClearWith(uint32_t &loaded_seg, ExtraFn &&extra_fn) {
        if (loaded_seg == kClearedSeg) return false;
        if (loaded_seg != kUnloadedSeg) __syncthreads();
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            sym[i] = 0ULL;
            slen[i] = 0u;
            extra_fn(i);
        }
        __syncthreads();
        loaded_seg = kClearedSeg;
        return true;
    }

    __device__ __forceinline__ void LoadSingleShot(const uint64_t *__restrict__ d_syms,
                                                   const uint8_t *__restrict__ d_slens,
                                                   uint32_t fsst_seg) {
        const uint64_t fbase = static_cast<uint64_t>(fsst_seg) * 256ULL;
        LoadSingleShotFromPtrs(d_syms + fbase, d_slens + fbase);
    }

    __device__ __forceinline__ void LoadSingleShotFromPtrs(const uint64_t *__restrict__ sym_ptr,
                                                           const uint8_t *__restrict__ slen_ptr) {
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            sym[i] = sym_ptr[i];
            slen[i] = slen_ptr[i];
        }
        __syncthreads();
    }

    __device__ __forceinline__ void ZeroSingleShot() {
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            sym[i] = 0ULL;
            slen[i] = 0u;
        }
        __syncthreads();
    }
};

// Block-cooperative SMEM cache holding a 256-entry FSST length or derived-byte LUT (slen[256]).
struct BlockFsstLenCache {
    static constexpr uint32_t kUnloadedSeg = kFsstUnloadedSeg;
    static constexpr uint32_t kClearedSeg = kFsstClearedSeg;

    uint8_t slen[kFsstSymTableSize];

    __device__ __forceinline__ bool Load(const uint8_t *__restrict__ d_slens, uint32_t fsst_seg,
                                         uint32_t &loaded_seg) {
        if (fsst_seg == loaded_seg && loaded_seg < kClearedSeg) return false;
        if (loaded_seg != kUnloadedSeg) __syncthreads();
        const uint64_t fbase = static_cast<uint64_t>(fsst_seg) * 256ULL;
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            slen[i] = d_slens[fbase + i];
        }
        __syncthreads();
        loaded_seg = fsst_seg;
        return true;
    }

    __device__ __forceinline__ void LoadSingleShot(const uint8_t *__restrict__ slen_ptr) {
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            slen[i] = slen_ptr[i];
        }
        __syncthreads();
    }

    __device__ __forceinline__ void LoadSingleShot(const uint8_t *__restrict__ d_slens,
                                                   uint32_t fsst_seg) {
        LoadSingleShot(d_slens + static_cast<uint64_t>(fsst_seg) * 256ULL);
    }

    template <typename Fn>
    __device__ __forceinline__ void LoadSingleShotTransformed(
        const uint64_t *__restrict__ sym_ptr, const uint8_t *__restrict__ slen_ptr, Fn &&fn) {
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            slen[i] = fn(sym_ptr[i], slen_ptr[i]);
        }
        __syncthreads();
    }

    __device__ __forceinline__ void ZeroSingleShot() {
        for (uint32_t i = threadIdx.x; i < kFsstSymTableSize; i += blockDim.x) {
            slen[i] = 0u;
        }
        __syncthreads();
    }
};

} // namespace tenzza::storage
