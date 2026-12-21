// SPDX-License-Identifier: Apache-2.0
// L2-resident build-side deduplicated hash-set fast path for pure-equality
// SEMI / ANTI / MARK joins on 1-key or 2-key fixed integer/bool keys.
// Uses a 4,096-row single-CTA strided build NDV sampler, a 512-slot SMEM
// pre-dedup filter per CTA, and a compact L2-resident open-addressed hash set
// with fail-closed overflow fallback to the standard join engine.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/join/join_semi_dedup_hashset.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tenzza::join::dedup {
namespace {

using U64 = unsigned long long;
using tenzza::join::codec::CombineHash64;
using tenzza::join::codec::JoinKeyColumnDevice;
using tenzza::join::codec::ReadSignedNarrowI64;
using tenzza::join::codec::RowIsValid;
using tenzza::join::codec::SplitMix64;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kBlockScanSmemLen = kBlockThreads + 17u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;

constexpr uint64_t kMinBuildRowsForDedup = 32768ULL;
constexpr uint32_t kSampleRows = 4096u;
constexpr uint32_t kSampleHtCap = 8192u;
constexpr uint32_t kSampleHtMask = kSampleHtCap - 1u;
constexpr uint32_t kSmemFiltCap = 512u;
constexpr uint32_t kSmemFiltMask = kSmemFiltCap - 1u;
constexpr uint32_t kSmemFiltSteps = 4u;
constexpr uint32_t kMaxGlobalProbe = 128u;
constexpr uint64_t kMinHtCap = 8192ULL;
constexpr uint64_t kMaxHtCap = 262144ULL;

struct alignas(16) DedupSlot128 {
    uint64_t k0;
    uint64_t k1;
};
static_assert(sizeof(DedupSlot128) == 16u, "DedupSlot128 must be 16 bytes");

struct DedupKeyView {
    const void *data;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t fixed_width;
    uint8_t valid_is_u8;
    uint8_t kind; // 0..3: i8..i64, 4..8: u8..u64/bool, 9: narrow unsigned/bool
};

struct DedupKeyPlan {
    DedupKeyView bk0;
    DedupKeyView bk1;
    DedupKeyView pk0;
    DedupKeyView pk1;
    uint64_t mask0;
    uint64_t mask1;
    uint32_t shift0;
    uint8_t num_keys;   // 1 or 2
    uint8_t pack_mode;  // 0 = 1-key 64b, 1 = 2-key packed 64b, 2 = 2-key 128b
    uint8_t _pad[2];
};

inline size_t AlignUp(size_t n, size_t a = kScratchAlign) { return (n + a - 1u) & ~(a - 1u); }

inline bool MulOvf(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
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

inline bool HipFail(hipError_t e) {
    if (e == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridFor(uint64_t n) {
    if (n == 0ULL) return 0u;
    const uint64_t b = (n + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(b > kMaxGridBlocks ? kMaxGridBlocks : b);
}

inline uint64_t NextPow2(uint64_t x, uint64_t lo) {
    uint64_t p = lo;
    while (p < x && p < kMaxHtCap) p <<= 1u;
    return p;
}

__host__ __device__ __forceinline__ uint64_t BitWords(uint64_t n) { return (n + 63ULL) >> 6u; }

inline tenzza::runtime::arena_pool::ExecLane LaneFor(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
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
    ~DefaultStreamFence() {
        if (ev) (void)hipEventDestroy(ev);
    }
};

struct StreamSyncGuard {
    hipStream_t s = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t st) : s(st) {}
    ~StreamSyncGuard() {
        if (dirty && s) (void)hipStreamSynchronize(s);
    }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c) {}
    void *AllocBytes(size_t b) {
        const size_t al = AlignUp(b == 0u ? kScratchAlign : b);
        if (off > cap || al > cap - off) return nullptr;
        void *out = base + off;
        off += al;
        return out;
    }
    template <typename T>
    T *Alloc(size_t n) {
        size_t b = 0u;
        return MulOvf(n, sizeof(T), &b) ? nullptr : static_cast<T *>(AllocBytes(b));
    }
};

inline bool IsFixedIntOrBoolDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL;
}

inline uint32_t FixedIntBitWidth(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return 8u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  return 16u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:  return 32u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:  return 64u;
    default:                return 0u;
    }
}

inline DedupKeyView MakeDedupKeyView(const JoinKeyColumnDevice &col) {
    DedupKeyView v{};
    v.data = col.data;
    v.valid_bits = col.valid_bits;
    v.valid_u8 = col.valid_u8;
    v.dtype = col.dtype;
    v.has_nulls = col.has_nulls;
    v.fixed_width = col.fixed_width;
    v.valid_is_u8 = col.valid_is_u8;
    if (col.dtype == TENZZA_DTYPE_I8 || col.dtype == TENZZA_DTYPE_I16 ||
        col.dtype == TENZZA_DTYPE_I32 || col.dtype == TENZZA_DTYPE_I64) {
        const uint8_t w = (col.fixed_width != 0u)
                              ? col.fixed_width
                              : (col.dtype == TENZZA_DTYPE_I8 ? 1u
                                 : (col.dtype == TENZZA_DTYPE_I16 ? 2u
                                    : (col.dtype == TENZZA_DTYPE_I32 ? 4u : 8u)));
        v.kind = (w == 1u) ? 0u : ((w == 2u) ? 1u : ((w == 4u) ? 2u : 3u));
    } else if (col.fixed_width != 0u) {
        v.kind = 9u;
    } else {
        switch (col.dtype) {
        case TENZZA_DTYPE_U8:   v.kind = 4u; break;
        case TENZZA_DTYPE_U16:  v.kind = 5u; break;
        case TENZZA_DTYPE_U32:  v.kind = 6u; break;
        case TENZZA_DTYPE_U64:  v.kind = 7u; break;
        case TENZZA_DTYPE_BOOL: v.kind = 8u; break;
        default:                v.kind = 7u; break;
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t LoadKeyCanon64(const DedupKeyView &v, uint64_t row) {
    switch (v.kind) {
    case 0u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(v.data)[row]));
    case 1u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(v.data)[row]));
    case 2u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(v.data)[row]));
    case 3u: return static_cast<uint64_t>(static_cast<const int64_t *>(v.data)[row]);
    case 4u: return static_cast<uint64_t>(static_cast<const uint8_t *>(v.data)[row]);
    case 5u: return static_cast<uint64_t>(static_cast<const uint16_t *>(v.data)[row]);
    case 6u: return static_cast<uint64_t>(static_cast<const uint32_t *>(v.data)[row]);
    case 7u: return static_cast<const uint64_t *>(v.data)[row];
    case 8u: return (static_cast<const uint8_t *>(v.data)[row] != 0u) ? 1ULL : 0ULL;
    default: {
        const int64_t sv = ReadSignedNarrowI64(v.data, v.fixed_width, row);
        switch (v.dtype) {
        case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(sv) & 0xFFULL;
        case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(sv) & 0xFFFFULL;
        case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
        case TENZZA_DTYPE_BOOL: return (sv != 0LL) ? 1ULL : 0ULL;
        default:                return static_cast<uint64_t>(sv);
        }
    }
    }
}

__device__ __forceinline__ bool KeyViewRowValid(const DedupKeyView &v, uint64_t row) {
    if (v.has_nulls == 0u) return true;
    if (v.valid_is_u8 != 0u) return (v.valid_u8 == nullptr) || (v.valid_u8[row] != 0u);
    return RowIsValid(v.valid_bits, row);
}

__device__ __forceinline__ uint64_t ReadKeyCanon64(const DedupKeyView &v, uint64_t row,
                                                   bool &is_null) {
    if (v.has_nulls != 0u && !KeyViewRowValid(v, row)) {
        is_null = true;
        return 0ULL;
    }
    is_null = false;
    return LoadKeyCanon64(v, row);
}

__device__ __forceinline__ uint64_t Hash128(uint64_t k0, uint64_t k1) {
    const uint64_t h = CombineHash64(SplitMix64(k0), SplitMix64(k1));
    return (h == 0ULL) ? 1ULL : h;
}

__device__ __forceinline__ uint64_t ReadPacked64(
    const DedupKeyView &v0, const DedupKeyView &v1,
    uint64_t m0, uint64_t m1, uint32_t sh0, uint8_t pack_mode,
    uint64_t row, bool &is_null) {
    if (pack_mode == 0u) return ReadKeyCanon64(v0, row, is_null);
    bool n0 = false, n1 = false;
    const uint64_t a = ReadKeyCanon64(v0, row, n0);
    if (n0) { is_null = true; return 0ULL; }
    const uint64_t b = ReadKeyCanon64(v1, row, n1);
    if (n1) { is_null = true; return 0ULL; }
    is_null = false;
    return ((a & m0) << sh0) | (b & m1);
}

__device__ __forceinline__ void ReadKey128(
    const DedupKeyView &v0, const DedupKeyView &v1,
    uint64_t row, uint64_t &out0, uint64_t &out1, bool &is_null) {
    bool n0 = false, n1 = false;
    const uint64_t a = ReadKeyCanon64(v0, row, n0);
    if (n0) { is_null = true; out0 = 0ULL; out1 = 0ULL; return; }
    const uint64_t b = ReadKeyCanon64(v1, row, n1);
    if (n1) { is_null = true; out0 = 0ULL; out1 = 0ULL; return; }
    is_null = false;
    out0 = a;
    out1 = b;
}

__device__ __forceinline__ uint32_t BlockExclScan256(uint32_t v, uint32_t *s, uint32_t &tot) {
    const uint32_t t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    if (t < 16u) {
        const uint32_t base = t << 4u;
        uint32_t sum = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t x = s[base + k];
            s[base + k] = sum;
            sum += x;
        }
        s[kBlockThreads + t] = sum;
    }
    __syncthreads();
    if (t == 0u) {
        uint32_t gsum = 0u;
        #pragma unroll
        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint32_t x = s[kBlockThreads + g];
            s[kBlockThreads + g] = gsum;
            gsum += x;
        }
        s[kBlockThreads + 16u] = gsum;
    }
    __syncthreads();
    tot = s[kBlockThreads + 16u];
    const uint32_t ex = s[t] + s[kBlockThreads + (t >> 4u)];
    __syncthreads();
    return ex;
}

__device__ __forceinline__ uint64_t BlockReduceSum256U64(uint64_t v, uint64_t *s) {
    const uint32_t t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
        if (t < st) s[t] += s[t + st];
        __syncthreads();
    }
    const uint64_t out = s[0];
    __syncthreads();
    return out;
}

// ---------------------------------------------------------------------------
// 1. Single-CTA 4,096-Row Strided Build-Side NDV Sampler (35 KiB SMEM)
// ---------------------------------------------------------------------------

__global__ void SampleBuildNdvKernel(DedupKeyPlan kp, uint64_t build_rows, uint32_t *d_out) {
    __shared__ uint32_t s_ht[kSampleHtCap];
    __shared__ uint32_t s_dist[kBlockThreads];
    __shared__ uint32_t s_valid[kBlockThreads];
    __shared__ uint32_t s_null[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kSampleHtCap; i += kBlockThreads) s_ht[i] = 0u;
    __syncthreads();

    volatile uint32_t *vs_ht = s_ht;
    uint32_t l_dist = 0u, l_valid = 0u, l_null = 0u;
    #pragma unroll 1
    for (uint32_t idx = tid; idx < kSampleRows; idx += kBlockThreads) {
        const uint64_t row = (static_cast<uint64_t>(idx) * build_rows) / kSampleRows;
        bool is_null = false;
        uint64_t h = 0ULL;
        if (kp.pack_mode != 2u) {
            const uint64_t k = ReadPacked64(
                kp.bk0, kp.bk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode, row, is_null);
            if (!is_null) h = SplitMix64(k);
        } else {
            uint64_t k0 = 0ULL, k1 = 0ULL;
            ReadKey128(kp.bk0, kp.bk1, row, k0, k1, is_null);
            if (!is_null) h = Hash128(k0, k1);
        }
        if (is_null) {
            ++l_null;
            continue;
        }
        ++l_valid;
        const uint32_t fp = static_cast<uint32_t>(h ^ (h >> 32u)) | 1u;
        uint32_t p = fp & kSampleHtMask;
        #pragma unroll 1
        for (uint32_t step = 0u; step < 64u; ++step) {
            const uint32_t cur = vs_ht[p];
            if (cur == fp) break;
            if (cur == 0u) {
                const uint32_t old = atomicCAS(&s_ht[p], 0u, fp);
                if (old == 0u) { ++l_dist; break; }
                if (old == fp) break;
            }
            p = (p + 1u) & kSampleHtMask;
        }
    }

    s_dist[tid] = l_dist;
    s_valid[tid] = l_valid;
    s_null[tid] = l_null;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_dist[tid] += s_dist[tid + s];
            s_valid[tid] += s_valid[tid + s];
            s_null[tid] += s_null[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_out[0] = s_dist[0];
        d_out[1] = s_valid[0];
        d_out[2] = s_null[0];
    }
}

// ---------------------------------------------------------------------------
// 2. Build Deduplicated L2 Hash Set (512-Slot SMEM Pre-Filter + Test-Before-CAS)
//    d_meta: [0]=unique_cnt, [1]=overflow, [2]=has_zero_key, [3]=build_has_null
// ---------------------------------------------------------------------------

__global__ void BuildDedupHashSet64Kernel(DedupKeyPlan kp, uint64_t build_rows,
                                          uint64_t *d_ht, uint64_t ht_mask,
                                          uint32_t max_unique, uint32_t *d_meta) {
    __shared__ uint64_t s_filt[kSmemFiltCap];
    __shared__ uint32_t s_flags; // bit0=has_zero, bit1=has_null

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kSmemFiltCap; i += kBlockThreads) s_filt[i] = 0ULL;
    if (tid == 0u) s_flags = 0u;
    __syncthreads();

    volatile uint64_t *vs_filt = s_filt;
    volatile uint32_t *vs_flags = &s_flags;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; b < build_rows;
         b += stride) {
        bool is_null = false;
        const uint64_t key = ReadPacked64(
            kp.bk0, kp.bk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode, b, is_null);
        if (is_null) {
            if ((*vs_flags & 2u) == 0u) atomicOr(&s_flags, 2u);
            continue;
        }
        if (key == 0ULL) {
            if ((*vs_flags & 1u) == 0u) atomicOr(&s_flags, 1u);
            continue;
        }
        const uint64_t h = SplitMix64(key);
        uint32_t sp = static_cast<uint32_t>(h) & kSmemFiltMask;
        bool smem_hit = false;
        #pragma unroll 1
        for (uint32_t s = 0u; s < kSmemFiltSteps; ++s) {
            const uint64_t sv = vs_filt[sp];
            if (sv == key) { smem_hit = true; break; }
            if (sv == 0ULL) {
                const U64 old = atomicCAS(
                    reinterpret_cast<U64 *>(&s_filt[sp]), 0ULL, static_cast<U64>(key));
                if (old == static_cast<U64>(key)) smem_hit = true;
                if (old == 0ULL || old == static_cast<U64>(key)) break;
            }
            sp = (sp + 1u) & kSmemFiltMask;
        }
        if (smem_hit) continue;

        if (__hip_atomic_load(&d_meta[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) break;
        uint64_t pos = h & ht_mask;
        bool placed = false;
        #pragma unroll 1
        for (uint32_t step = 0u; step < kMaxGlobalProbe; ++step) {
            const U64 cur = __hip_atomic_load(
                reinterpret_cast<const U64 *>(&d_ht[pos]), __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            if (cur == static_cast<U64>(key)) { placed = true; break; }
            if (cur == 0ULL) {
                const U64 old = atomicCAS(
                    reinterpret_cast<U64 *>(&d_ht[pos]), 0ULL, static_cast<U64>(key));
                if (old == 0ULL) {
                    const uint32_t cnt = atomicAdd(&d_meta[0], 1u) + 1u;
                    if (cnt > max_unique) atomicOr(&d_meta[1], 1u);
                    placed = true;
                    break;
                }
                if (old == static_cast<U64>(key)) { placed = true; break; }
            }
            pos = (pos + 1ULL) & ht_mask;
        }
        if (!placed) atomicOr(&d_meta[1], 1u);
    }

    __syncthreads();
    if (tid == 0u) {
        const uint32_t fl = s_flags;
        if ((fl & 1u) != 0u && d_meta[2] == 0u) atomicOr(&d_meta[2], 1u);
        if ((fl & 2u) != 0u && d_meta[3] == 0u) atomicOr(&d_meta[3], 1u);
    }
}

__global__ void BuildDedupHashSet128Kernel(DedupKeyPlan kp, uint64_t build_rows,
                                           uint64_t *d_ht_idx, uint64_t ht_mask,
                                           uint32_t max_unique, uint32_t *d_meta) {
    __shared__ uint64_t s_filt[kSmemFiltCap];
    __shared__ uint32_t s_flags;

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kSmemFiltCap; i += kBlockThreads) s_filt[i] = 0ULL;
    if (tid == 0u) s_flags = 0u;
    __syncthreads();

    volatile uint64_t *vs_filt = s_filt;
    volatile uint32_t *vs_flags = &s_flags;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; b < build_rows;
         b += stride) {
        bool is_null = false;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        ReadKey128(kp.bk0, kp.bk1, b, k0, k1, is_null);
        if (is_null) {
            if ((*vs_flags & 2u) == 0u) atomicOr(&s_flags, 2u);
            continue;
        }
        if (k0 == 0ULL && k1 == 0ULL) {
            if ((*vs_flags & 1u) == 0u) atomicOr(&s_flags, 1u);
            continue;
        }
        const uint64_t h = Hash128(k0, k1);
        const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);
        const U64 claim =
            (static_cast<U64>(tag32) << 32u) | static_cast<U64>(static_cast<uint32_t>(b) + 1u);

        uint32_t sp = static_cast<uint32_t>(h) & kSmemFiltMask;
        bool smem_hit = false;
        #pragma unroll 1
        for (uint32_t s = 0u; s < kSmemFiltSteps; ++s) {
            U64 sv = static_cast<U64>(vs_filt[sp]);
            if (sv == 0ULL) {
                const U64 old = atomicCAS(reinterpret_cast<U64 *>(&s_filt[sp]), 0ULL, claim);
                if (old == 0ULL) break;
                sv = old;
            }
            if (static_cast<uint32_t>(sv >> 32u) == tag32) {
                const uint32_t rep = static_cast<uint32_t>(sv) - 1u;
                if (LoadKeyCanon64(kp.bk0, rep) == k0 && LoadKeyCanon64(kp.bk1, rep) == k1) {
                    smem_hit = true;
                    break;
                }
            }
            sp = (sp + 1u) & kSmemFiltMask;
        }
        if (smem_hit) continue;

        if (__hip_atomic_load(&d_meta[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) break;
        uint64_t pos = h & ht_mask;
        bool placed = false;
        #pragma unroll 1
        for (uint32_t step = 0u; step < kMaxGlobalProbe; ++step) {
            U64 cur = __hip_atomic_load(
                reinterpret_cast<const U64 *>(&d_ht_idx[pos]), __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const U64 old = atomicCAS(reinterpret_cast<U64 *>(&d_ht_idx[pos]), 0ULL, claim);
                if (old == 0ULL) {
                    const uint32_t cnt = atomicAdd(&d_meta[0], 1u) + 1u;
                    if (cnt > max_unique) atomicOr(&d_meta[1], 1u);
                    placed = true;
                    break;
                }
                cur = old;
            }
            if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                const uint32_t rep = static_cast<uint32_t>(cur) - 1u;
                if (LoadKeyCanon64(kp.bk0, rep) == k0 && LoadKeyCanon64(kp.bk1, rep) == k1) {
                    placed = true;
                    break;
                }
            }
            pos = (pos + 1ULL) & ht_mask;
        }
        if (!placed) atomicOr(&d_meta[1], 1u);
    }

    __syncthreads();
    if (tid == 0u) {
        const uint32_t fl = s_flags;
        if ((fl & 1u) != 0u && d_meta[2] == 0u) atomicOr(&d_meta[2], 1u);
        if ((fl & 2u) != 0u && d_meta[3] == 0u) atomicOr(&d_meta[3], 1u);
    }
}

__global__ void FinalizeDedup128Kernel(DedupKeyPlan kp, const uint64_t *d_ht_idx,
                                       uint64_t ht_cap, DedupSlot128 *d_slots128) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < ht_cap; i += stride) {
        const uint64_t packed = d_ht_idx[i];
        if (packed == 0ULL) {
            d_slots128[i] = DedupSlot128{0ULL, 0ULL};
        } else {
            const uint32_t rep = static_cast<uint32_t>(packed) - 1u;
            d_slots128[i] =
                DedupSlot128{LoadKeyCanon64(kp.bk0, rep), LoadKeyCanon64(kp.bk1, rep)};
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-Pass Coalesced Probe Kernel (BITMASK_OUT / ROW_ID_OUT / MARK_OUT)
//    kOutMode: 0 = BITMASK_OUT, 1 = ROW_ID_OUT, 2 = MARK_OUT
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool LookupDedup64(const uint64_t *d_ht, uint64_t ht_mask,
                                              uint8_t has_zero, uint64_t key) {
    if (key == 0ULL) return has_zero != 0u;
    uint64_t pos = SplitMix64(key) & ht_mask;
    #pragma unroll 1
    for (uint32_t step = 0u; step < kMaxGlobalProbe; ++step) {
        const uint64_t cur = d_ht[pos];
        if (cur == 0ULL) return false;
        if (cur == key) return true;
        pos = (pos + 1ULL) & ht_mask;
    }
    return false;
}

__device__ __forceinline__ bool LookupDedup128(const DedupSlot128 *d_slots, uint64_t ht_mask,
                                               uint8_t has_zero, uint64_t k0, uint64_t k1) {
    if (k0 == 0ULL && k1 == 0ULL) return has_zero != 0u;
    uint64_t pos = Hash128(k0, k1) & ht_mask;
    #pragma unroll 1
    for (uint32_t step = 0u; step < kMaxGlobalProbe; ++step) {
        const DedupSlot128 sl = d_slots[pos];
        if (sl.k0 == 0ULL && sl.k1 == 0ULL) return false;
        if (sl.k0 == k0 && sl.k1 == k1) return true;
        pos = (pos + 1ULL) & ht_mask;
    }
    return false;
}

template <bool kIs128, int kOutMode>
__global__ void ProbeDedupHashSetKernel(
    DedupKeyPlan kp, const uint64_t *d_ht64, const DedupSlot128 *d_ht128,
    uint64_t ht_mask, uint8_t has_zero, uint8_t b_has_null, int32_t join_kind,
    uint64_t probe_rows, uint64_t max_cap, const uint64_t *d_probe_fmask,
    uint64_t *d_bitmask_out, int32_t *d_probe_out, int32_t *d_build_out,
    uint8_t *d_mark_vals, uint64_t *d_mark_valid, U64 *d_out_cnt,
    const volatile uint32_t *d_abort_flag) {
    __shared__ uint8_t s_pass[(kOutMode == 1) ? 1u : kBlockThreads];
    __shared__ uint8_t s_packed[(kOutMode == 1) ? 1u : 32u];
    __shared__ uint64_t s_red[(kOutMode == 0) ? kBlockThreads : 1u];
    __shared__ uint32_t s_scan[(kOutMode == 1) ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_base;
    __shared__ uint32_t s_aborted;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    uint64_t my_out_cnt = 0ULL;
    uint32_t cancel_iter = 0u;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride, ++cancel_iter) {
        if (d_abort_flag != nullptr && cancel_iter > 0u && (cancel_iter & 255u) == 0u) {
            if (tid == 0u) {
                s_aborted = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_aborted != 0u) return;
        }
        const uint64_t p = bb + tid;
        const bool in_range = (p < probe_rows);
        const bool row_alive =
            in_range && (d_probe_fmask == nullptr || RowIsValid(d_probe_fmask, p));

        bool matched = false;
        bool p_is_null = false;
        if (row_alive) {
            if constexpr (!kIs128) {
                const uint64_t key = ReadPacked64(
                    kp.pk0, kp.pk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode, p, p_is_null);
                if (!p_is_null) matched = LookupDedup64(d_ht64, ht_mask, has_zero, key);
            } else {
                uint64_t k0 = 0ULL, k1 = 0ULL;
                ReadKey128(kp.pk0, kp.pk1, p, k0, k1, p_is_null);
                if (!p_is_null) matched = LookupDedup128(d_ht128, ht_mask, has_zero, k0, k1);
            }
        }

        if constexpr (kOutMode == 0) {
            const bool keep = row_alive && (is_semi ? matched : !matched);
            s_pass[tid] = keep ? 1u : 0u;
            __syncthreads();
            if (tid < 32u) {
                const uint32_t bt = tid << 3u;
                uint32_t b = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) b |= static_cast<uint32_t>(s_pass[bt + k]) << k;
                s_packed[tid] = static_cast<uint8_t>(b);
            }
            __syncthreads();
            if (tid < 4u) {
                const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(tid);
                if (w_idx < BitWords(probe_rows)) {
                    const uint32_t bb_off = tid << 3u;
                    uint64_t word = 0ULL;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        word |= static_cast<uint64_t>(s_packed[bb_off + k]) << (k << 3u);
                    }
                    d_bitmask_out[w_idx] = word;
                    my_out_cnt += static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
                }
            }
            __syncthreads();
        } else if constexpr (kOutMode == 1) {
            const bool keep = row_alive && (is_semi ? matched : !matched);
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(keep ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (keep && s_base + mo < max_cap) {
                d_probe_out[s_base + mo] = static_cast<int32_t>(p);
                if (d_build_out != nullptr) d_build_out[s_base + mo] = -1;
            }
            __syncthreads();
        } else {
            bool mark_valid = false;
            if (in_range) {
                if (row_alive) {
                    d_mark_vals[p] = matched ? 1u : 0u;
                    mark_valid = matched || !(p_is_null || (b_has_null != 0u));
                } else {
                    d_mark_vals[p] = 0u;
                    mark_valid = false;
                }
            }
            if (d_mark_valid != nullptr) {
                s_pass[tid] = mark_valid ? 1u : 0u;
                __syncthreads();
                if (tid < 32u) {
                    const uint32_t bt = tid << 3u;
                    uint32_t b = 0u;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        b |= static_cast<uint32_t>(s_pass[bt + k]) << k;
                    }
                    s_packed[tid] = static_cast<uint8_t>(b);
                }
                __syncthreads();
                if (tid < 4u) {
                    const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(tid);
                    if (w_idx < BitWords(probe_rows)) {
                        const uint32_t bb_off = tid << 3u;
                        uint64_t word = 0ULL;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            word |= static_cast<uint64_t>(s_packed[bb_off + k]) << (k << 3u);
                        }
                        d_mark_valid[w_idx] = word;
                    }
                }
                __syncthreads();
            }
        }
    }

    if constexpr (kOutMode == 0) {
        const uint64_t bm = BlockReduceSum256U64(my_out_cnt, s_red);
        if (tid == 0u && bm > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(bm));
    }
}

} // namespace

bool TryExecuteSemiDedupHashSet(
    const TenzzaJoinPlanDesc *plan,
    int32_t executed_variant,
    uint64_t build_rows,
    uint64_t probe_rows,
    uint64_t max_cap,
    const JoinKeyColumnDevice *h_bkeys,
    const JoinKeyColumnDevice *h_pkeys,
    uint32_t num_keys,
    const uint64_t *d_probe_fmask,
    bool bitmask_out,
    TenzzaJoinResultDesc *result_inout,
    int32_t device_id,
    int32_t *status_out) {
    if (!plan || !h_bkeys || !h_pkeys || !result_inout || !status_out) return false;
    const int32_t jk = plan->join_kind;
    if (jk != TENZZA_JOIN_SEMI && jk != TENZZA_JOIN_ANTI && jk != TENZZA_JOIN_MARK) return false;
    if (plan->residual_expr_or_null != nullptr || plan->enable_zero_mat_agg_sink != 0u) return false;
    if (plan->is_not_distinct_from_mask != 0u) return false;
    if (build_rows < kMinBuildRowsForDedup || probe_rows == 0ULL) return false;
    if (build_rows > static_cast<uint64_t>(INT32_MAX) ||
        probe_rows > static_cast<uint64_t>(INT32_MAX)) return false;
    if (num_keys == 0u || num_keys > 2u) return false;
    if (jk == TENZZA_JOIN_SEMI && !bitmask_out && result_inout->d_build_row_ids_out != nullptr) {
        return false;
    }

    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (h_bkeys[k].is_not_distinct_from != 0u || h_pkeys[k].is_not_distinct_from != 0u) {
            return false;
        }
        if (h_bkeys[k].dtype != h_pkeys[k].dtype || !IsFixedIntOrBoolDType(h_bkeys[k].dtype)) {
            return false;
        }
    }

    DedupKeyPlan kp{};
    kp.num_keys = static_cast<uint8_t>(num_keys);
    kp.bk0 = MakeDedupKeyView(h_bkeys[0]);
    kp.pk0 = MakeDedupKeyView(h_pkeys[0]);
    if (num_keys == 1u) {
        kp.pack_mode = 0u;
    } else {
        kp.bk1 = MakeDedupKeyView(h_bkeys[1]);
        kp.pk1 = MakeDedupKeyView(h_pkeys[1]);
        const uint32_t w0 = FixedIntBitWidth(h_bkeys[0].dtype);
        const uint32_t w1 = FixedIntBitWidth(h_bkeys[1].dtype);
        if (w0 == 0u || w1 == 0u) return false;
        if (w0 + w1 <= 64u) {
            kp.pack_mode = 1u;
            kp.mask0 = (1ULL << w0) - 1ULL;
            kp.mask1 = (1ULL << w1) - 1ULL;
            kp.shift0 = w1;
        } else {
            kp.pack_mode = 2u;
        }
    }

    if (jk == TENZZA_JOIN_MARK && !result_inout->d_mark_values_out) {
        *status_out = TENZZA_JOIN_ERR_INVALID_ARG;
        return true;
    }
    if (bitmask_out && !result_inout->d_mark_valid_bits_out) {
        *status_out = TENZZA_JOIN_ERR_INVALID_ARG;
        return true;
    }
    if (!bitmask_out && jk != TENZZA_JOIN_MARK && max_cap > 0ULL &&
        !result_inout->d_probe_row_ids_out) {
        *status_out = TENZZA_JOIN_ERR_INVALID_ARG;
        return true;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *status_out = TENZZA_ERR_CANCELLED;
        return true;
    }

    const bool is_128 = (kp.pack_mode == 2u);
    size_t max_need = kScratchAlign * 4u;
    if (!AddAligned(max_need, kMaxHtCap, sizeof(uint64_t)) ||
        (is_128 && !AddAligned(max_need, kMaxHtCap, sizeof(DedupSlot128)))) {
        return false;
    }
    if (plan->vram_budget_bytes > 0ULL && max_need > plan->vram_budget_bytes) return false;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        LaneFor(max_need), max_need, device_id);
    if (!sc || !sc.Ensure(max_need, 64u, device_id)) return false;
    hipStream_t st = sc.stream();
    StreamSyncGuard guard(st);
    if (!fence.Wait(st)) return false;
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_ctrl = ba.Alloc<uint32_t>(8u);
    auto *d_out_cnt = ba.Alloc<U64>(1u);
    if (!d_ctrl || !d_out_cnt) return false;

    SampleBuildNdvKernel<<<1u, kBlockThreads, 0, st>>>(kp, build_rows, d_ctrl);
    auto *h_ctrl = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_ctrl, d_ctrl, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        guard.dirty = false;
        return false;
    }
    const uint32_t samp_dist = h_ctrl[0];
    const uint32_t samp_valid = h_ctrl[1];

    uint64_t est_ndv = 64ULL;
    if (samp_valid > 0u) {
        const double ratio = static_cast<double>(samp_dist) / static_cast<double>(samp_valid);
        if (samp_valid >= 256u && ratio >= 0.972) {
            guard.dirty = false;
            return false;
        }
        if (ratio <= 0.5) {
            est_ndv = static_cast<uint64_t>(samp_dist) * 2ULL;
        } else {
            const double denom = std::max(0.02, 2.0 * (1.0 - ratio));
            est_ndv = static_cast<uint64_t>(static_cast<double>(samp_valid) / denom);
        }
        est_ndv = std::max<uint64_t>(est_ndv, static_cast<uint64_t>(samp_dist));
        est_ndv = std::min<uint64_t>(est_ndv, build_rows);
    }

    uint64_t ht_cap = NextPow2(std::max<uint64_t>(kMinHtCap, est_ndv * 4ULL), kMinHtCap);
    if (ht_cap > kMaxHtCap) ht_cap = kMaxHtCap;
    const uint64_t ht_mask = ht_cap - 1ULL;
    const uint32_t max_unique = static_cast<uint32_t>((ht_cap * 7ULL) / 10ULL);

    auto *d_ht64 = ba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
    auto *d_ht128 = is_128 ? ba.Alloc<DedupSlot128>(static_cast<size_t>(ht_cap)) : nullptr;
    if (!d_ht64 || (is_128 && !d_ht128)) {
        guard.dirty = false;
        return false;
    }

    uint32_t *d_bmeta = d_ctrl + 4u;
    if (!ZeroAsync(d_ht64, static_cast<size_t>(ht_cap), st) ||
        !ZeroAsync(d_bmeta, 4u, st) || !ZeroAsync(d_out_cnt, 1u, st)) {
        return false;
    }

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t max_persist_grid = std::max<uint32_t>(1u, prof.multiprocessor_count * 8u);
    const uint32_t bgrid = std::min<uint32_t>(GridFor(build_rows), max_persist_grid);
    if (!is_128) {
        BuildDedupHashSet64Kernel<<<bgrid, kBlockThreads, 0, st>>>(
            kp, build_rows, d_ht64, ht_mask, max_unique, d_bmeta);
    } else {
        BuildDedupHashSet128Kernel<<<bgrid, kBlockThreads, 0, st>>>(
            kp, build_rows, d_ht64, ht_mask, max_unique, d_bmeta);
    }
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_ctrl, d_bmeta, sizeof(uint32_t) * 4u, hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        guard.dirty = false;
        return false;
    }
    if (h_ctrl[1] != 0u) {
        guard.dirty = false;
        return false;
    }

    const uint32_t unique_cnt = h_ctrl[0];
    const uint8_t has_zero = (h_ctrl[2] != 0u) ? 1u : 0u;
    const uint8_t b_has_null = (h_ctrl[3] != 0u) ? 1u : 0u;

    if (is_128) {
        FinalizeDedup128Kernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(
            kp, d_ht64, ht_cap, d_ht128);
        if (HipFail(hipGetLastError())) {
            *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            return true;
        }
    }

    const uint32_t pgrid = std::min<uint32_t>(GridFor(probe_rows), max_persist_grid);
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
    uint64_t *d_bm_out = bitmask_out ? result_inout->d_mark_valid_bits_out : nullptr;
    int32_t *d_p_out = (!bitmask_out && jk != TENZZA_JOIN_MARK) ? result_inout->d_probe_row_ids_out : nullptr;
    int32_t *d_b_out = (!bitmask_out && jk == TENZZA_JOIN_ANTI) ? result_inout->d_build_row_ids_out : nullptr;
    uint8_t *d_m_vals = (jk == TENZZA_JOIN_MARK) ? result_inout->d_mark_values_out : nullptr;
    uint64_t *d_m_valid = (jk == TENZZA_JOIN_MARK) ? result_inout->d_mark_valid_bits_out : nullptr;

    if (bitmask_out) {
        if (!is_128) {
            ProbeDedupHashSetKernel<false, 0><<<pgrid, kBlockThreads, 0, st>>>(
                kp, d_ht64, nullptr, ht_mask, has_zero, b_has_null, jk, probe_rows, max_cap,
                d_probe_fmask, d_bm_out, nullptr, nullptr, nullptr, nullptr, d_out_cnt, d_abort);
        } else {
            ProbeDedupHashSetKernel<true, 0><<<pgrid, kBlockThreads, 0, st>>>(
                kp, nullptr, d_ht128, ht_mask, has_zero, b_has_null, jk, probe_rows, max_cap,
                d_probe_fmask, d_bm_out, nullptr, nullptr, nullptr, nullptr, d_out_cnt, d_abort);
        }
    } else if (jk == TENZZA_JOIN_MARK) {
        if (!is_128) {
            ProbeDedupHashSetKernel<false, 2><<<pgrid, kBlockThreads, 0, st>>>(
                kp, d_ht64, nullptr, ht_mask, has_zero, b_has_null, jk, probe_rows, max_cap,
                d_probe_fmask, nullptr, nullptr, nullptr, d_m_vals, d_m_valid, d_out_cnt, d_abort);
        } else {
            ProbeDedupHashSetKernel<true, 2><<<pgrid, kBlockThreads, 0, st>>>(
                kp, nullptr, d_ht128, ht_mask, has_zero, b_has_null, jk, probe_rows, max_cap,
                d_probe_fmask, nullptr, nullptr, nullptr, d_m_vals, d_m_valid, d_out_cnt, d_abort);
        }
    } else {
        if (!is_128) {
            ProbeDedupHashSetKernel<false, 1><<<pgrid, kBlockThreads, 0, st>>>(
                kp, d_ht64, nullptr, ht_mask, has_zero, b_has_null, jk, probe_rows, max_cap,
                d_probe_fmask, nullptr, d_p_out, d_b_out, nullptr, nullptr, d_out_cnt, d_abort);
        } else {
            ProbeDedupHashSetKernel<true, 1><<<pgrid, kBlockThreads, 0, st>>>(
                kp, nullptr, d_ht128, ht_mask, has_zero, b_has_null, jk, probe_rows, max_cap,
                d_probe_fmask, nullptr, d_p_out, d_b_out, nullptr, nullptr, d_out_cnt, d_abort);
        }
    }

    auto *h_cnt = reinterpret_cast<U64 *>(sc.h_meta());
    *h_cnt = 0ULL;
    if (HipFail(hipGetLastError()) ||
        (jk != TENZZA_JOIN_MARK &&
         HipFail(hipMemcpyAsync(h_cnt, d_out_cnt, sizeof(U64), hipMemcpyDeviceToHost, st))) ||
        HipFail(hipStreamSynchronize(st))) {
        *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        return true;
    }
    guard.dirty = false;
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *status_out = TENZZA_ERR_CANCELLED;
        return true;
    }

    result_inout->executed_variant = executed_variant;
    result_inout->max_chain_len_observed = (unique_cnt > 0u || has_zero != 0u) ? 1u : 0u;
    result_inout->bloom_pruned_rows = 0ULL;
    result_inout->out_match_count =
        (jk == TENZZA_JOIN_MARK) ? probe_rows : static_cast<uint64_t>(*h_cnt);

    if (!bitmask_out && jk != TENZZA_JOIN_MARK && result_inout->out_match_count > max_cap) {
        *status_out = TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        return true;
    }
    *status_out = TENZZA_JOIN_OK;
    return true;
}

} // namespace tenzza::join::dedup
