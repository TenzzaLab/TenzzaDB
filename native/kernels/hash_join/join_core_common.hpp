// SPDX-License-Identifier: Apache-2.0
// Shared utility, stream, and portable atomic primitives for join_build_probe_core.hip.
#pragma once

#include "include/tqex_hash_join_v2_c_api.h"
#include "expr_engine/expr_bytecode_vm.hpp"
#include "kernels/hash_join/join_key_codec.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "src/tqex_gpu_column_store_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#define TQEX_HJ_CHK(cond, err) do { if (cond) return (err); } while (0)
#define TQEX_HJ_GSTRIDE(i, lim)                                                                    \
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (lim);     \
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tqex_hash_join_core {


using namespace tqex_join_codec;
using U64 = unsigned long long;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kJ1MaxBuildRows = 4096ULL;
constexpr uint32_t kJ1SmemSlots = 2048u;
constexpr uint64_t kJ1OpenAddrMaxRows = 1024ULL;
constexpr uint32_t kMaxChainStages = TQEX_HASH_JOIN_MAX_CHAIN_DEPTH; // 8
constexpr uint32_t kMaxTablesInChain = kMaxChainStages + 1u;
constexpr uint32_t kMaxJ3PartBits = 10u;

// ---------------------------------------------------------------------------
// 1. Utility, Memory, Stream, & Portable Atomic Primitives
// ---------------------------------------------------------------------------

inline size_t AlignUp(size_t n, size_t a = kScratchAlign) { return (n + a - 1u) & ~(a - 1u); }
inline bool MulOvf(size_t a, size_t b, size_t *o) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *o = a * b;
    return false;
}
inline bool AddAligned(size_t &tot, size_t cnt, size_t elem) {
    size_t r = 0u;
    if (MulOvf(cnt, elem, &r)) return false;
    const size_t mr = (r == 0u) ? kScratchAlign : r;
    if (mr > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    const size_t al = AlignUp(mr);
    if (al > std::numeric_limits<size_t>::max() - tot) return false;
    tot += al;
    return true;
}
inline bool HipFail(hipError_t e) { if (e == hipSuccess) return false; (void)hipGetLastError(); return true; }
inline uint32_t GridFor(uint64_t n) {
    if (n == 0ULL) return 0u;
    const uint64_t b = (n + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(b > kMaxGridBlocks ? kMaxGridBlocks : b);
}
inline uint64_t NextPow2(uint64_t x, uint64_t lo = 64ULL) {
    uint64_t p = lo;
    while (p < x && p < (1ULL << 62u)) p <<= 1u;
    return p;
}
__host__ __device__ inline uint64_t BitWords(uint64_t n) { return (n + 63ULL) >> 6u; }
inline size_t FixedWidth(int32_t dt) {
    switch (dt) {
    case TQEX_TCR_I8: case TQEX_TCR_U8: case TQEX_TCR_BOOL: return 1u;
    case TQEX_TCR_I16: case TQEX_TCR_U16: return 2u;
    case TQEX_TCR_I32: case TQEX_TCR_U32: case TQEX_TCR_F32: return 4u;
    case TQEX_TCR_I64: case TQEX_TCR_U64: case TQEX_TCR_F64: return 8u;
    case TQEX_TCR_I128: return 16u;
    default: return 0u;
    }
}
inline int32_t ValidateDevice(int32_t dev) {
    int c = 0;
    TQEX_HJ_CHK(HipFail(hipGetDeviceCount(&c)) || c <= 0 || dev < 0 || dev >= c || HipFail(hipSetDevice(dev)),
                TQEX_JOIN_ERR_INVALID_ARG);
    return TQEX_JOIN_OK;
}
inline tqex_arena_pool::ExecLane LaneFor(size_t need) {
    return (need <= tqex_arena_pool::kFastSlotMaxResidentBytes) ? tqex_arena_pool::ExecLane::FAST
                                                                : tqex_arena_pool::ExecLane::HEAVY;
}
template <typename T>
inline bool H2DAsync(T *dst, const T *src, size_t cnt, hipStream_t st) {
    return cnt == 0u || !HipFail(hipMemcpyAsync(dst, src, cnt * sizeof(T), hipMemcpyHostToDevice, st));
}
template <typename T>
inline bool ZeroAsync(T *dst, size_t cnt, hipStream_t st) {
    return cnt == 0u || !HipFail(hipMemsetAsync(dst, 0, cnt * sizeof(T), st));
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t s) {
        return !HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming)) &&
               !HipFail(hipEventRecord(ev, nullptr)) && !HipFail(hipStreamWaitEvent(s, ev, 0u));
    }
    ~DefaultStreamFence() { if (ev) (void)hipEventDestroy(ev); }
};
struct StreamSyncGuard {
    hipStream_t s = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t st) : s(st) {}
    ~StreamSyncGuard() { if (dirty && s) (void)hipStreamSynchronize(s); }
};
struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c) {}
    void *AllocBytes(size_t b) {
        const size_t al = AlignUp(b == 0u ? kScratchAlign : b);
        if (off > cap || al > cap - off) return nullptr;
        void *out = base + off; off += al; return out;
    }
    template <typename T>
    T *Alloc(size_t n) {
        size_t b = 0u;
        return MulOvf(n, sizeof(T), &b) ? nullptr : static_cast<T *>(AllocBytes(b));
    }
};
struct OwnedTempPool {
    std::vector<void *> bufs;
    std::vector<std::shared_ptr<const void>> pins;
    ~OwnedTempPool() { for (void *p : bufs) if (p) (void)hipFree(p); }
    void *AllocBytes(size_t b) {
        void *p = nullptr;
        if (HipFail(hipMalloc(&p, b == 0u ? 16u : b))) return nullptr;
        bufs.push_back(p); return p;
    }
    template <typename T>
    T *Alloc(size_t n) {
        size_t b = 0u;
        return MulOvf(n, sizeof(T), &b) ? nullptr : static_cast<T *>(AllocBytes(b));
    }
};

__device__ inline void RecordDevOverflow(uint32_t *d_flag) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    tqex_semantics::RecordOverflowFlag(d_flag, 1u);
#else
    (void)d_flag;
#endif
}
__device__ inline uint32_t BlockExclScan256(uint32_t v, uint32_t *s, uint32_t &tot) {
    const uint32_t t = threadIdx.x;
    s[t] = v; __syncthreads();
    for (uint32_t o = 1u; o < kBlockThreads; o <<= 1u) {
        const uint32_t x = (t >= o) ? s[t - o] : 0u;
        __syncthreads(); s[t] += x; __syncthreads();
    }
    tot = s[kBlockThreads - 1u];
    const uint32_t ex = (t > 0u) ? s[t - 1u] : 0u;
    __syncthreads();
    return ex;
}
__device__ inline uint64_t BlockReduceSum256U64(uint64_t v, uint64_t *s) {
    const uint32_t t = threadIdx.x;
    s[t] = v; __syncthreads();
    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
        if (t < st) s[t] += s[t + st];
        __syncthreads();
    }
    const uint64_t out = s[0]; __syncthreads(); return out;
}
__device__ inline void AtomicAddSignedI128(uint64_t *lo, int64_t *hi, uint64_t alo, int64_t ahi) {
    const U64 old_lo = atomicAdd(reinterpret_cast<U64 *>(lo), static_cast<U64>(alo));
    const int64_t dhi = ahi + ((old_lo + static_cast<U64>(alo) < old_lo) ? 1LL : 0LL);
    if (dhi != 0LL) atomicAdd(reinterpret_cast<U64 *>(hi), static_cast<U64>(dhi));
}
__device__ inline void AtomicAddF64(uint64_t *bits, double v) {
    auto *p = reinterpret_cast<U64 *>(bits);
    U64 a = *p;
    for (;;) {
        const U64 c = a, d = static_cast<U64>(tqex_semantics::DoubleToBits(
            tqex_semantics::CanonicalizeF64(tqex_semantics::BitsToDouble(c) + v)));
        if (d == c) break;
        if ((a = atomicCAS(p, c, d)) == c) break;
    }
}
template <bool kMin>
__device__ inline void AtomicExtremumU64(uint64_t *bits, uint64_t v) {
    auto *p = reinterpret_cast<U64 *>(bits);
    U64 a = *p;
    while (kMin ? (static_cast<uint64_t>(a) > v) : (static_cast<uint64_t>(a) < v)) {
        const U64 c = a;
        if ((a = atomicCAS(p, c, static_cast<U64>(v))) == c) break;
    }
}
__device__ inline uint32_t AtomicLoadAcqU32(const uint32_t *p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ inline bool AtomicCasAcqRelU32(uint32_t *p, uint32_t exp, uint32_t des) {
    return __hip_atomic_compare_exchange_strong(p, &exp, des, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_AGENT);
}

}  // namespace tqex_hash_join_core
