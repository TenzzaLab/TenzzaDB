// SPDX-License-Identifier: Apache-2.0
// Lock-free GPU Hash SetOp engine for UNION (DISTINCT), INTERSECT [ALL], and
// EXCEPT [ALL] across all flat dtypes (integers, bool, F32/F64, I128, VARCHAR,
// arbitrary column count) with SQL IS NOT DISTINCT FROM (NULL == NULL, -0.0 == +0.0,
// NaN == NaN) semantics. Eliminates O(N log N) MergeSortPairs full sorting.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/setop/ra_hash_setop.hpp"
#include "common/hash_and_keys/hash_primitives.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tenzza::setop::hash {
namespace {

using U64 = unsigned long long;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kBlockScanSmemLen = kBlockThreads + 17u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxHashBuildRows = 16777216ULL; // 16M rows -> <= 32M slots
constexpr uint64_t kMaxHashSlots = 33554432ULL;     // 32M * 8B = 256 MiB
constexpr uint64_t kMaxHashScratchBytes = 512ULL << 20;
constexpr uint64_t kEmittedBit = 1ULL << 31u; // Also used as RHS side bit in UNION HT.
constexpr uint64_t kRowIdMask = 0x7FFFFFFFULL;

struct SetOpFixedColDev {
    const void *data;
    const uint64_t *valid_bits;
    uint8_t dtype;
    uint8_t _pad[7];
};

struct SetOpGeneralColDev {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    int32_t dtype;
    uint32_t _pad;
};

inline size_t AlignUp(size_t n, size_t a = kScratchAlign) { return (n + a - 1u) & ~(a - 1u); }

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddRegion(size_t &total, size_t cnt, size_t elem) {
    size_t raw = 0u;
    if (MulOverflow(cnt, elem, &raw)) return false;
    const size_t min_raw = (raw == 0u) ? kScratchAlign : raw;
    if (min_raw > std::numeric_limits<size_t>::max() - kScratchAlign) return false;
    const size_t aligned = AlignUp(min_raw);
    if (aligned > std::numeric_limits<size_t>::max() - total) return false;
    total += aligned;
    return true;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline uint64_t NextPow2(uint64_t v) {
    uint64_t p = 64ULL;
    while (p < v && p < kMaxHashSlots) p <<= 1u;
    return p;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

inline bool IsHashSetOpFixedIntDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL;
}

inline bool IsHashSetOpGeneralDType(int32_t dt) {
    return (dt >= static_cast<int32_t>(TENZZA_DTYPE_I8) &&
            dt <= static_cast<int32_t>(TENZZA_DTYPE_I128));
}

inline uint32_t DTypeBitWidth(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:   return 8u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  return 16u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:  return 32u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:  return 64u;
    default:                return 0u;
    }
}

using tenzza::runtime::DefaultStreamFence;

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c), off(0u) {}
    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }
    template <typename T>
    T *Alloc(size_t cnt) {
        size_t b = 0u;
        return MulOverflow(cnt, sizeof(T), &b) ? nullptr : static_cast<T *>(AllocBytes(b));
    }
};

// ---------------------------------------------------------------------------
// Device Hash / Equality Primitives (SQL IS NOT DISTINCT FROM: NULL == NULL)
// ---------------------------------------------------------------------------

using tenzza::common::hash::CombineHash64;
using tenzza::common::hash::SplitMix64;

__device__ __forceinline__ uint64_t LoadFixedColCanon(const SetOpFixedColDev &col, uint32_t row,
                                                      bool &valid_out) {
    valid_out = tenzza::runtime::prim::BitmaskRowValid(col.valid_bits, row);
    if (!valid_out) return 0ULL;
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:   return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]));
    case TENZZA_DTYPE_I16:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]));
    case TENZZA_DTYPE_I32:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]));
    case TENZZA_DTYPE_I64:  return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<const uint64_t *>(col.data)[row];
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    default:                return 0ULL;
    }
}

__device__ __forceinline__ uint64_t HashColVal(uint64_t seed, uint32_t c_idx, bool valid,
                                               uint64_t val) {
    const uint64_t kh =
        valid ? SplitMix64(val) : (0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(c_idx));
    return CombineHash64(seed, kh);
}

__device__ __forceinline__ bool ColValEqNdf(const SetOpFixedColDev &col, uint32_t row,
                                            bool target_valid, uint64_t target_val) {
    bool v = false;
    const uint64_t x = LoadFixedColCanon(col, row, v);
    if (v != target_valid) return false;
    return !v || (x == target_val);
}

__device__ __forceinline__ uint64_t HashGeneralColVal(uint64_t seed, const SetOpGeneralColDev &col,
                                                      uint32_t c_idx, uint32_t row) {
    if (!tenzza::runtime::prim::BitmaskRowValid(col.valid_bits, row)) {
        return CombineHash64(seed, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(c_idx));
    }
    uint64_t kh = 0ULL;
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
        kh = SplitMix64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row])));
        break;
    case TENZZA_DTYPE_I16:
        kh = SplitMix64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row])));
        break;
    case TENZZA_DTYPE_I32:
        kh = SplitMix64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row])));
        break;
    case TENZZA_DTYPE_I64:
        kh = SplitMix64(static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]));
        break;
    case TENZZA_DTYPE_U8:
        kh = SplitMix64(static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]));
        break;
    case TENZZA_DTYPE_U16:
        kh = SplitMix64(static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]));
        break;
    case TENZZA_DTYPE_U32:
        kh = SplitMix64(static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]));
        break;
    case TENZZA_DTYPE_U64:
        kh = SplitMix64(static_cast<const uint64_t *>(col.data)[row]);
        break;
    case TENZZA_DTYPE_BOOL:
        kh = SplitMix64((static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL);
        break;
    case TENZZA_DTYPE_F32:
        kh = SplitMix64(static_cast<uint64_t>(
            tenzza::runtime::semantics::CanonicalKeyCodec<float>::Encode(
                static_cast<const float *>(col.data)[row])));
        break;
    case TENZZA_DTYPE_F64:
        kh = SplitMix64(tenzza::runtime::semantics::CanonicalKeyCodec<double>::Encode(
            static_cast<const double *>(col.data)[row]));
        break;
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(col.data)[row];
        kh = CombineHash64(SplitMix64(v.lo), SplitMix64(static_cast<uint64_t>(v.hi)));
        break;
    }
    case TENZZA_DTYPE_VARCHAR: {
        const uint32_t off = col.offsets[row];
        const uint32_t len = col.lengths ? col.lengths[row] : (col.offsets[row + 1u] - off);
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
        if (len > 0u) {
            const auto *p = static_cast<const uint8_t *>(col.data) + off;
            uint32_t i = 0u;
            for (; i + 8u <= len; i += 8u) {
                uint64_t w = 0ULL;
                __builtin_memcpy(&w, p + i, 8u);
                h = CombineHash64(h, SplitMix64(w));
            }
            if (i < len) {
                uint64_t tail = 0ULL;
                for (uint32_t k = 0u; i + k < len; ++k) {
                    tail |= static_cast<uint64_t>(p[i + k]) << (k << 3u);
                }
                h = CombineHash64(h, SplitMix64(tail));
            }
        }
        kh = h;
        break;
    }
    default:
        kh = 0ULL;
        break;
    }
    return CombineHash64(seed, kh);
}

__device__ __forceinline__ uint64_t HashRowGeneral(const SetOpGeneralColDev *cols, uint32_t nc,
                                                   uint32_t row) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (uint32_t c = 0u; c < nc; ++c) {
        h = HashGeneralColVal(h, cols[c], c, row);
    }
    return (h == 0ULL) ? 1ULL : h;
}

__device__ __forceinline__ bool GeneralColEqNdf(const SetOpGeneralColDev &ca, uint32_t ra,
                                                const SetOpGeneralColDev &cb, uint32_t rb) {
    const bool va = tenzza::runtime::prim::BitmaskRowValid(ca.valid_bits, ra);
    const bool vb = tenzza::runtime::prim::BitmaskRowValid(cb.valid_bits, rb);
    if (va != vb) return false;
    if (!va) return true;
    switch (ca.dtype) {
    case TENZZA_DTYPE_I8:
        return static_cast<const int8_t *>(ca.data)[ra] == static_cast<const int8_t *>(cb.data)[rb];
    case TENZZA_DTYPE_I16:
        return static_cast<const int16_t *>(ca.data)[ra] == static_cast<const int16_t *>(cb.data)[rb];
    case TENZZA_DTYPE_I32:
        return static_cast<const int32_t *>(ca.data)[ra] == static_cast<const int32_t *>(cb.data)[rb];
    case TENZZA_DTYPE_I64:
        return static_cast<const int64_t *>(ca.data)[ra] == static_cast<const int64_t *>(cb.data)[rb];
    case TENZZA_DTYPE_U8:
        return static_cast<const uint8_t *>(ca.data)[ra] == static_cast<const uint8_t *>(cb.data)[rb];
    case TENZZA_DTYPE_U16:
        return static_cast<const uint16_t *>(ca.data)[ra] == static_cast<const uint16_t *>(cb.data)[rb];
    case TENZZA_DTYPE_U32:
        return static_cast<const uint32_t *>(ca.data)[ra] == static_cast<const uint32_t *>(cb.data)[rb];
    case TENZZA_DTYPE_U64:
        return static_cast<const uint64_t *>(ca.data)[ra] == static_cast<const uint64_t *>(cb.data)[rb];
    case TENZZA_DTYPE_BOOL:
        return (static_cast<const uint8_t *>(ca.data)[ra] != 0u) ==
               (static_cast<const uint8_t *>(cb.data)[rb] != 0u);
    case TENZZA_DTYPE_F32:
        return tenzza::runtime::semantics::CanonicalKeyCodec<float>::Encode(
                   static_cast<const float *>(ca.data)[ra]) ==
               tenzza::runtime::semantics::CanonicalKeyCodec<float>::Encode(
                   static_cast<const float *>(cb.data)[rb]);
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::CanonicalKeyCodec<double>::Encode(
                   static_cast<const double *>(ca.data)[ra]) ==
               tenzza::runtime::semantics::CanonicalKeyCodec<double>::Encode(
                   static_cast<const double *>(cb.data)[rb]);
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 a = static_cast<const TenzzaI128 *>(ca.data)[ra];
        const TenzzaI128 b = static_cast<const TenzzaI128 *>(cb.data)[rb];
        return a.lo == b.lo && a.hi == b.hi;
    }
    case TENZZA_DTYPE_VARCHAR: {
        const uint32_t oa = ca.offsets[ra];
        const uint32_t la = ca.lengths ? ca.lengths[ra] : (ca.offsets[ra + 1u] - oa);
        const uint32_t ob = cb.offsets[rb];
        const uint32_t lb = cb.lengths ? cb.lengths[rb] : (cb.offsets[rb + 1u] - ob);
        if (la != lb) return false;
        if (la == 0u) return true;
        const auto *pa = static_cast<const uint8_t *>(ca.data) + oa;
        const auto *pb = static_cast<const uint8_t *>(cb.data) + ob;
        uint32_t i = 0u;
        for (; i + 8u <= la; i += 8u) {
            uint64_t wa = 0ULL, wb = 0ULL;
            __builtin_memcpy(&wa, pa + i, 8u);
            __builtin_memcpy(&wb, pb + i, 8u);
            if (wa != wb) return false;
        }
        for (; i < la; ++i) {
            if (pa[i] != pb[i]) return false;
        }
        return true;
    }
    default:
        return false;
    }
}

__device__ __forceinline__ bool RowsEqualGeneral(const SetOpGeneralColDev *acols, uint32_t arow,
                                                 const SetOpGeneralColDev *bcols, uint32_t brow,
                                                 uint32_t nc) {
    for (uint32_t c = 0u; c < nc; ++c) {
        if (!GeneralColEqNdf(acols[c], arow, bcols[c], brow)) return false;
    }
    return true;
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

// ---------------------------------------------------------------------------
// Fast Fixed-Int Path (1-Col / 2-Col / N-Col <= 128-bit) for INTERSECT/EXCEPT
// ---------------------------------------------------------------------------

struct PairCols2 {
    SetOpFixedColDev c0;
    SetOpFixedColDev c1;
};

template <uint32_t kCols>
__device__ __forceinline__ uint64_t HashRowFixed(
    const PairCols2 &fast, const SetOpFixedColDev *cols, uint32_t nc, uint32_t row,
    uint64_t &v0_out, bool &ok0_out, uint64_t &v1_out, bool &ok1_out) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    if constexpr (kCols == 1u) {
        v0_out = LoadFixedColCanon(fast.c0, row, ok0_out);
        v1_out = 0ULL;
        ok1_out = false;
        h = HashColVal(h, 0u, ok0_out, v0_out);
    } else if constexpr (kCols == 2u) {
        v0_out = LoadFixedColCanon(fast.c0, row, ok0_out);
        v1_out = LoadFixedColCanon(fast.c1, row, ok1_out);
        h = HashColVal(h, 0u, ok0_out, v0_out);
        h = HashColVal(h, 1u, ok1_out, v1_out);
    } else {
        v0_out = 0ULL;
        ok0_out = false;
        v1_out = 0ULL;
        ok1_out = false;
        for (uint32_t c = 0u; c < nc; ++c) {
            bool ok = false;
            const uint64_t v = LoadFixedColCanon(cols[c], row, ok);
            h = HashColVal(h, c, ok, v);
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

template <uint32_t kCols>
__device__ __forceinline__ bool RowsEqualFixed(
    const PairCols2 &bfast, const SetOpFixedColDev *bcols, uint32_t rep,
    const SetOpFixedColDev *pcols, uint32_t prow, uint32_t nc,
    uint64_t pv0, bool pok0, uint64_t pv1, bool pok1) {
    if constexpr (kCols == 1u) {
        return ColValEqNdf(bfast.c0, rep, pok0, pv0);
    } else if constexpr (kCols == 2u) {
        return ColValEqNdf(bfast.c0, rep, pok0, pv0) &&
               ColValEqNdf(bfast.c1, rep, pok1, pv1);
    } else {
        for (uint32_t c = 0u; c < nc; ++c) {
            bool pb = false;
            const uint64_t pv = LoadFixedColCanon(pcols[c], prow, pb);
            if (!ColValEqNdf(bcols[c], rep, pb, pv)) return false;
        }
        return true;
    }
}

template <uint32_t kCols>
__global__ void HashSetOpBuildKernel(PairCols2 bfast, const SetOpFixedColDev *bcols,
                                     uint32_t nc, uint64_t build_n, uint64_t *d_ht,
                                     uint64_t ht_mask) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < build_n; b += stride) {
        const uint32_t brow = static_cast<uint32_t>(b);
        uint64_t v0 = 0ULL, v1 = 0ULL;
        bool ok0 = false, ok1 = false;
        const uint64_t h = HashRowFixed<kCols>(bfast, bcols, nc, brow, v0, ok0, v1, ok1);
        const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);
        const U64 claim =
            (static_cast<U64>(tag32) << 32u) | static_cast<U64>(brow + 1u);

        uint64_t pos = h & ht_mask;
        for (;;) {
            U64 cur = __hip_atomic_load(
                reinterpret_cast<const U64 *>(&d_ht[pos]), __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const U64 old = atomicCAS(reinterpret_cast<U64 *>(&d_ht[pos]), 0ULL, claim);
                if (old == 0ULL) break;
                cur = old;
            }
            if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                if (RowsEqualFixed<kCols>(bfast, bcols, rep, bcols, brow, nc, v0, ok0, v1, ok1)) {
                    break;
                }
            }
            pos = (pos + 1ULL) & ht_mask;
        }
    }
}

template <uint32_t kCols, bool kDirectEmit>
__global__ void HashSetOpIntersectProbeKernel(
    PairCols2 bfast, const SetOpFixedColDev *bcols,
    PairCols2 pfast, const SetOpFixedColDev *pcols,
    uint32_t nc, uint64_t probe_n, uint8_t build_side, uint64_t *d_ht, uint64_t ht_mask,
    uint8_t *d_out_side, uint32_t *d_out_ids, U64 *d_out_cnt) {
    __shared__ uint32_t s_scan[kDirectEmit ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_red[kDirectEmit ? 1u : kBlockThreads];
    __shared__ uint64_t s_base;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((probe_n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_cnt = 0ULL;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride) {
        const uint64_t p = bb + tid;
        bool won = false;
        uint32_t emit_row = 0u;
        if (p < probe_n) {
            const uint32_t prow = static_cast<uint32_t>(p);
            uint64_t v0 = 0ULL, v1 = 0ULL;
            bool ok0 = false, ok1 = false;
            const uint64_t h = HashRowFixed<kCols>(pfast, pcols, nc, prow, v0, ok0, v1, ok1);
            const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);

            uint64_t pos = h & ht_mask;
            for (;;) {
                const U64 cur = __hip_atomic_load(
                    reinterpret_cast<const U64 *>(&d_ht[pos]), __ATOMIC_RELAXED,
                    __HIP_MEMORY_SCOPE_AGENT);
                if (cur == 0ULL) break;
                if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                    const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                    if (RowsEqualFixed<kCols>(bfast, bcols, rep, pcols, prow, nc, v0, ok0, v1, ok1)) {
                        if ((cur & kEmittedBit) == 0ULL) {
                            const U64 old =
                                atomicOr(reinterpret_cast<U64 *>(&d_ht[pos]), kEmittedBit);
                            if ((old & kEmittedBit) == 0ULL) {
                                won = true;
                                emit_row = (build_side == 0u) ? rep : prow;
                            }
                        }
                        break;
                    }
                }
                pos = (pos + 1ULL) & ht_mask;
            }
        }
        if constexpr (kDirectEmit) {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(won ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (won) {
                d_out_side[s_base + mo] = 0u;
                d_out_ids[s_base + mo] = emit_row;
            }
            __syncthreads();
        } else {
            if (won) ++local_cnt;
        }
    }

    if constexpr (!kDirectEmit) {
        s_red[tid] = local_cnt;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_red[0] > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(s_red[0]));
    }
}

template <uint32_t kCols, bool kDirectEmit>
__global__ void HashSetOpExceptProbeKernel(
    PairCols2 rfast, const SetOpFixedColDev *rcols, const uint64_t *d_rhs_ht, uint64_t rhs_mask,
    PairCols2 lfast, const SetOpFixedColDev *lcols, uint64_t *d_lhs_ht, uint64_t lhs_mask,
    uint32_t nc, uint64_t lhs_n, uint8_t *d_out_side, uint32_t *d_out_ids, U64 *d_out_cnt) {
    __shared__ uint32_t s_scan[kDirectEmit ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_red[kDirectEmit ? 1u : kBlockThreads];
    __shared__ uint64_t s_base;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((lhs_n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_cnt = 0ULL;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride) {
        const uint64_t l = bb + tid;
        bool won = false;
        const uint32_t lrow = static_cast<uint32_t>(l);
        if (l < lhs_n) {
            uint64_t v0 = 0ULL, v1 = 0ULL;
            bool ok0 = false, ok1 = false;
            const uint64_t h = HashRowFixed<kCols>(lfast, lcols, nc, lrow, v0, ok0, v1, ok1);
            const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);

            bool in_rhs = false;
            if (d_rhs_ht != nullptr) {
                uint64_t pos = h & rhs_mask;
                for (;;) {
                    const uint64_t cur = d_rhs_ht[pos];
                    if (cur == 0ULL) break;
                    if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                        const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                        if (RowsEqualFixed<kCols>(rfast, rcols, rep, lcols, lrow, nc, v0, ok0, v1, ok1)) {
                            in_rhs = true;
                            break;
                        }
                    }
                    pos = (pos + 1ULL) & rhs_mask;
                }
            }

            if (!in_rhs) {
                const U64 claim =
                    (static_cast<U64>(tag32) << 32u) | static_cast<U64>(lrow + 1u);
                uint64_t pos = h & lhs_mask;
                for (;;) {
                    U64 cur = __hip_atomic_load(
                        reinterpret_cast<const U64 *>(&d_lhs_ht[pos]), __ATOMIC_RELAXED,
                        __HIP_MEMORY_SCOPE_AGENT);
                    if (cur == 0ULL) {
                        const U64 old =
                            atomicCAS(reinterpret_cast<U64 *>(&d_lhs_ht[pos]), 0ULL, claim);
                        if (old == 0ULL) {
                            won = true;
                            break;
                        }
                        cur = old;
                    }
                    if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                        const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                        if (RowsEqualFixed<kCols>(lfast, lcols, rep, lcols, lrow, nc, v0, ok0, v1, ok1)) {
                            break;
                        }
                    }
                    pos = (pos + 1ULL) & lhs_mask;
                }
            }
        }
        if constexpr (kDirectEmit) {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(won ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (won) {
                d_out_side[s_base + mo] = 0u;
                d_out_ids[s_base + mo] = lrow;
            }
            __syncthreads();
        } else {
            if (won) ++local_cnt;
        }
    }

    if constexpr (!kDirectEmit) {
        s_red[tid] = local_cnt;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_red[0] > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(s_red[0]));
    }
}

// ---------------------------------------------------------------------------
// General Multi-Type / Wide / VARCHAR Hash SetOp Kernels:
//   - UNION (DISTINCT)
//   - INTERSECT / INTERSECT ALL
//   - EXCEPT / EXCEPT ALL
// ---------------------------------------------------------------------------

template <bool kIsRhs, bool kDirectEmit>
__global__ void HashSetOpUnionInsertKernel(
    const SetOpGeneralColDev *lcols, const SetOpGeneralColDev *rcols, uint32_t nc,
    uint64_t side_n, uint64_t *d_ht, uint64_t ht_mask, uint8_t *d_out_side,
    uint32_t *d_out_ids, U64 *d_out_cnt) {
    __shared__ uint32_t s_scan[kDirectEmit ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_red[kDirectEmit ? 1u : kBlockThreads];
    __shared__ uint64_t s_base;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((side_n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const SetOpGeneralColDev *my_cols = kIsRhs ? rcols : lcols;
    uint64_t local_cnt = 0ULL;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride) {
        const uint64_t i = bb + tid;
        bool won = false;
        const uint32_t row = static_cast<uint32_t>(i);
        if (i < side_n) {
            const uint64_t h = HashRowGeneral(my_cols, nc, row);
            const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);
            const U64 claim = (static_cast<U64>(tag32) << 32u) |
                              (kIsRhs ? static_cast<U64>(kEmittedBit) : 0ULL) |
                              static_cast<U64>(row + 1u);
            uint64_t pos = h & ht_mask;
            for (;;) {
                U64 cur = __hip_atomic_load(
                    reinterpret_cast<const U64 *>(&d_ht[pos]), __ATOMIC_RELAXED,
                    __HIP_MEMORY_SCOPE_AGENT);
                if (cur == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&d_ht[pos]), 0ULL, claim);
                    if (old == 0ULL) {
                        won = true;
                        break;
                    }
                    cur = old;
                }
                if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                    const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                    const SetOpGeneralColDev *rep_cols =
                        (kIsRhs && ((cur & kEmittedBit) == 0ULL)) ? lcols : my_cols;
                    if (RowsEqualGeneral(rep_cols, rep, my_cols, row, nc)) {
                        break;
                    }
                }
                pos = (pos + 1ULL) & ht_mask;
            }
        }
        if constexpr (kDirectEmit) {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(won ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (won) {
                d_out_side[s_base + mo] = kIsRhs ? 1u : 0u;
                d_out_ids[s_base + mo] = row;
            }
            __syncthreads();
        } else {
            if (won) ++local_cnt;
        }
    }

    if constexpr (!kDirectEmit) {
        s_red[tid] = local_cnt;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_red[0] > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(s_red[0]));
    }
}

template <bool kCountBag>
__global__ void HashSetOpGeneralBuildKernel(const SetOpGeneralColDev *bcols, uint32_t nc,
                                            uint64_t build_n, uint64_t *d_ht, uint32_t *d_cnt,
                                            uint64_t ht_mask) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < build_n; b += stride) {
        const uint32_t brow = static_cast<uint32_t>(b);
        const uint64_t h = HashRowGeneral(bcols, nc, brow);
        const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);
        const U64 claim =
            (static_cast<U64>(tag32) << 32u) | static_cast<U64>(brow + 1u);

        uint64_t pos = h & ht_mask;
        for (;;) {
            U64 cur = __hip_atomic_load(
                reinterpret_cast<const U64 *>(&d_ht[pos]), __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const U64 old = atomicCAS(reinterpret_cast<U64 *>(&d_ht[pos]), 0ULL, claim);
                if (old == 0ULL) break;
                cur = old;
            }
            if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                if (RowsEqualGeneral(bcols, rep, bcols, brow, nc)) {
                    break;
                }
            }
            pos = (pos + 1ULL) & ht_mask;
        }
        if constexpr (kCountBag) {
            atomicAdd(&d_cnt[pos], 1u);
        }
    }
}

template <bool kIsAll, bool kDirectEmit>
__global__ void HashSetOpGeneralIntersectProbeKernel(
    const SetOpGeneralColDev *bcols, const SetOpGeneralColDev *pcols, uint32_t nc,
    uint64_t probe_n, uint8_t build_side, uint64_t *d_ht, uint32_t *d_cnt, uint64_t ht_mask,
    uint32_t *d_win_emit, uint8_t *d_out_side, uint32_t *d_out_ids, U64 *d_out_cnt) {
    __shared__ uint32_t s_scan[kDirectEmit ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_red[kDirectEmit ? 1u : kBlockThreads];
    __shared__ uint64_t s_base;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((probe_n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_cnt = 0ULL;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride) {
        const uint64_t p = bb + tid;
        bool won = false;
        uint32_t emit_row = 0u;
        if (p < probe_n) {
            const uint32_t prow = static_cast<uint32_t>(p);
            const uint64_t h = HashRowGeneral(pcols, nc, prow);
            const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);

            uint64_t pos = h & ht_mask;
            for (;;) {
                const U64 cur = __hip_atomic_load(
                    reinterpret_cast<const U64 *>(&d_ht[pos]), __ATOMIC_RELAXED,
                    __HIP_MEMORY_SCOPE_AGENT);
                if (cur == 0ULL) break;
                if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                    const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                    if (RowsEqualGeneral(bcols, rep, pcols, prow, nc)) {
                        if constexpr (!kIsAll) {
                            if ((cur & kEmittedBit) == 0ULL) {
                                const U64 old =
                                    atomicOr(reinterpret_cast<U64 *>(&d_ht[pos]), kEmittedBit);
                                if ((old & kEmittedBit) == 0ULL) {
                                    won = true;
                                    emit_row = (build_side == 0u) ? rep : prow;
                                }
                            }
                        } else {
                            uint32_t cur_c = __hip_atomic_load(
                                &d_cnt[pos], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                            while (cur_c > 0u) {
                                const uint32_t old_c = atomicCAS(&d_cnt[pos], cur_c, cur_c - 1u);
                                if (old_c == cur_c) {
                                    won = true;
                                    emit_row = (build_side == 0u) ? rep : prow;
                                    break;
                                }
                                cur_c = old_c;
                            }
                        }
                        break;
                    }
                }
                pos = (pos + 1ULL) & ht_mask;
            }
            if constexpr (!kDirectEmit && kIsAll) {
                d_win_emit[prow] = won ? (emit_row + 1u) : 0u;
            }
        }
        if constexpr (kDirectEmit) {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(won ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (won) {
                d_out_side[s_base + mo] = 0u;
                d_out_ids[s_base + mo] = emit_row;
            }
            __syncthreads();
        } else {
            if (won) ++local_cnt;
        }
    }

    if constexpr (!kDirectEmit) {
        s_red[tid] = local_cnt;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_red[0] > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(s_red[0]));
    }
}

template <bool kIsAll, bool kDirectEmit>
__global__ void HashSetOpGeneralExceptProbeKernel(
    const SetOpGeneralColDev *rcols, const uint64_t *d_rhs_ht, uint32_t *d_rhs_cnt,
    uint64_t rhs_mask, const SetOpGeneralColDev *lcols, uint64_t *d_lhs_ht, uint64_t lhs_mask,
    uint32_t nc, uint64_t lhs_n, uint32_t *d_win_emit, uint8_t *d_out_side, uint32_t *d_out_ids,
    U64 *d_out_cnt) {
    __shared__ uint32_t s_scan[kDirectEmit ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_red[kDirectEmit ? 1u : kBlockThreads];
    __shared__ uint64_t s_base;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((lhs_n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_cnt = 0ULL;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride) {
        const uint64_t l = bb + tid;
        bool won = false;
        const uint32_t lrow = static_cast<uint32_t>(l);
        if (l < lhs_n) {
            const uint64_t h = HashRowGeneral(lcols, nc, lrow);
            const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);

            bool cancelled_by_rhs = false;
            if (d_rhs_ht != nullptr) {
                uint64_t pos = h & rhs_mask;
                for (;;) {
                    const uint64_t cur = d_rhs_ht[pos];
                    if (cur == 0ULL) break;
                    if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                        const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                        if (RowsEqualGeneral(rcols, rep, lcols, lrow, nc)) {
                            if constexpr (!kIsAll) {
                                cancelled_by_rhs = true;
                            } else {
                                uint32_t cur_c = __hip_atomic_load(
                                    &d_rhs_cnt[pos], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                                while (cur_c > 0u) {
                                    const uint32_t old_c =
                                        atomicCAS(&d_rhs_cnt[pos], cur_c, cur_c - 1u);
                                    if (old_c == cur_c) {
                                        cancelled_by_rhs = true;
                                        break;
                                    }
                                    cur_c = old_c;
                                }
                            }
                            break;
                        }
                    }
                    pos = (pos + 1ULL) & rhs_mask;
                }
            }

            if (!cancelled_by_rhs) {
                if constexpr (kIsAll) {
                    won = true;
                } else {
                    const U64 claim =
                        (static_cast<U64>(tag32) << 32u) | static_cast<U64>(lrow + 1u);
                    uint64_t pos = h & lhs_mask;
                    for (;;) {
                        U64 cur = __hip_atomic_load(
                            reinterpret_cast<const U64 *>(&d_lhs_ht[pos]), __ATOMIC_RELAXED,
                            __HIP_MEMORY_SCOPE_AGENT);
                        if (cur == 0ULL) {
                            const U64 old =
                                atomicCAS(reinterpret_cast<U64 *>(&d_lhs_ht[pos]), 0ULL, claim);
                            if (old == 0ULL) {
                                won = true;
                                break;
                            }
                            cur = old;
                        }
                        if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                            const uint32_t rep = static_cast<uint32_t>(cur & kRowIdMask) - 1u;
                            if (RowsEqualGeneral(lcols, rep, lcols, lrow, nc)) {
                                break;
                            }
                        }
                        pos = (pos + 1ULL) & lhs_mask;
                    }
                }
            }
            if constexpr (!kDirectEmit && kIsAll) {
                d_win_emit[lrow] = won ? (lrow + 1u) : 0u;
            }
        }
        if constexpr (kDirectEmit) {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(won ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (won) {
                d_out_side[s_base + mo] = 0u;
                d_out_ids[s_base + mo] = lrow;
            }
            __syncthreads();
        } else {
            if (won) ++local_cnt;
        }
    }

    if constexpr (!kDirectEmit) {
        s_red[tid] = local_cnt;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_red[0] > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(s_red[0]));
    }
}

// ---------------------------------------------------------------------------
// Fallback Compaction Kernels (when caller cap < max_possible) & Trivial Emit
// ---------------------------------------------------------------------------

template <bool kRequireEmittedBit, bool kUnionDecodeSide>
__global__ void HashSetOpEmitFromHtKernel(const uint64_t *d_ht, uint64_t ht_cap,
                                          uint8_t emit_side, uint8_t *d_out_side,
                                          uint32_t *d_out_ids, U64 *d_write_pos) {
    __shared__ uint32_t s_scan[kBlockScanSmemLen];
    __shared__ uint64_t s_base;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((ht_cap + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride) {
        const uint64_t i = bb + tid;
        uint64_t slot = 0ULL;
        bool take = false;
        if (i < ht_cap) {
            slot = d_ht[i];
            if constexpr (kRequireEmittedBit) {
                take = (slot & kEmittedBit) != 0ULL;
            } else {
                take = (slot != 0ULL);
            }
        }
        uint32_t bt = 0u;
        const uint32_t mo = BlockExclScan256(take ? 1u : 0u, s_scan, bt);
        if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_write_pos, bt)) : 0ULL;
        __syncthreads();
        if (take) {
            d_out_side[s_base + mo] =
                kUnionDecodeSide ? (((slot & kEmittedBit) != 0ULL) ? 1u : 0u) : emit_side;
            d_out_ids[s_base + mo] = static_cast<uint32_t>(slot & kRowIdMask) - 1u;
        }
        __syncthreads();
    }
}

__global__ void HashSetOpEmitWinRowsKernel(const uint32_t *d_win_emit, uint64_t n,
                                           uint8_t *d_out_side, uint32_t *d_out_ids,
                                           U64 *d_write_pos) {
    __shared__ uint32_t s_scan[kBlockScanSmemLen];
    __shared__ uint64_t s_base;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride) {
        const uint64_t i = bb + tid;
        const uint32_t v = (i < n) ? d_win_emit[i] : 0u;
        const bool take = (v != 0u);
        uint32_t bt = 0u;
        const uint32_t mo = BlockExclScan256(take ? 1u : 0u, s_scan, bt);
        if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_write_pos, bt)) : 0ULL;
        __syncthreads();
        if (take) {
            d_out_side[s_base + mo] = 0u;
            d_out_ids[s_base + mo] = v - 1u;
        }
        __syncthreads();
    }
}

__global__ void FillLhsOnlySetOpKernel(uint64_t lhs_n, uint8_t *d_out_side, uint32_t *d_out_ids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < lhs_n; i += stride) {
        d_out_side[i] = 0u;
        d_out_ids[i] = static_cast<uint32_t>(i);
    }
}

template <uint32_t kCols>
void LaunchBuild(PairCols2 bfast, const SetOpFixedColDev *d_bcols, uint32_t nc,
                 uint64_t build_n, uint64_t *d_ht, uint64_t ht_mask,
                 uint32_t grid, hipStream_t stream) {
    HashSetOpBuildKernel<kCols><<<grid, kBlockThreads, 0, stream>>>(
        bfast, d_bcols, nc, build_n, d_ht, ht_mask);
}

template <uint32_t kCols>
void LaunchIntersectProbe(bool direct_emit, PairCols2 bfast, const SetOpFixedColDev *d_bcols,
                          PairCols2 pfast, const SetOpFixedColDev *d_pcols, uint32_t nc,
                          uint64_t probe_n, uint8_t build_side, uint64_t *d_ht, uint64_t ht_mask,
                          uint8_t *d_out_side, uint32_t *d_out_ids, U64 *d_out_cnt,
                          uint32_t grid, hipStream_t stream) {
    if (direct_emit) {
        HashSetOpIntersectProbeKernel<kCols, true><<<grid, kBlockThreads, 0, stream>>>(
            bfast, d_bcols, pfast, d_pcols, nc, probe_n, build_side, d_ht, ht_mask,
            d_out_side, d_out_ids, d_out_cnt);
    } else {
        HashSetOpIntersectProbeKernel<kCols, false><<<grid, kBlockThreads, 0, stream>>>(
            bfast, d_bcols, pfast, d_pcols, nc, probe_n, build_side, d_ht, ht_mask,
            nullptr, nullptr, d_out_cnt);
    }
}

template <uint32_t kCols>
void LaunchExceptProbe(bool direct_emit, PairCols2 rfast, const SetOpFixedColDev *d_rcols,
                       const uint64_t *d_rhs_ht, uint64_t rhs_mask,
                       PairCols2 lfast, const SetOpFixedColDev *d_lcols, uint64_t *d_lhs_ht,
                       uint64_t lhs_mask, uint32_t nc, uint64_t lhs_n,
                       uint8_t *d_out_side, uint32_t *d_out_ids, U64 *d_out_cnt,
                       uint32_t grid, hipStream_t stream) {
    if (direct_emit) {
        HashSetOpExceptProbeKernel<kCols, true><<<grid, kBlockThreads, 0, stream>>>(
            rfast, d_rcols, d_rhs_ht, rhs_mask, lfast, d_lcols, d_lhs_ht, lhs_mask,
            nc, lhs_n, d_out_side, d_out_ids, d_out_cnt);
    } else {
        HashSetOpExceptProbeKernel<kCols, false><<<grid, kBlockThreads, 0, stream>>>(
            rfast, d_rcols, d_rhs_ht, rhs_mask, lfast, d_lcols, d_lhs_ht, lhs_mask,
            nc, lhs_n, nullptr, nullptr, d_out_cnt);
    }
}

bool TryExecuteGeneralHashSetOp(const TenzzaColumnView *lhs_cols, uint64_t lhs_n,
                                const TenzzaColumnView *rhs_cols, uint64_t rhs_n,
                                uint32_t num_cols, int32_t setop_kind,
                                TenzzaSetOpResult *result_inout, int32_t device_id,
                                int32_t *status_out) {
    const bool is_union = (setop_kind == TENZZA_SETOP_UNION);
    const bool is_intersect =
        (setop_kind == TENZZA_SETOP_INTERSECT || setop_kind == TENZZA_SETOP_INTERSECT_ALL);
    const bool is_except =
        (setop_kind == TENZZA_SETOP_EXCEPT || setop_kind == TENZZA_SETOP_EXCEPT_ALL);
    const bool is_all =
        (setop_kind == TENZZA_SETOP_INTERSECT_ALL || setop_kind == TENZZA_SETOP_EXCEPT_ALL);

    const uint64_t total = lhs_n + rhs_n;
    if (total == 0ULL) return false;
    if (lhs_n >= kRowIdMask || rhs_n >= kRowIdMask) return false;

    // Fast O(N) path for EXCEPT ALL when RHS is empty: every LHS row survives.
    if (setop_kind == TENZZA_SETOP_EXCEPT_ALL && rhs_n == 0ULL) {
        result_inout->out_row_count = lhs_n;
        if (result_inout->capacity_rows < lhs_n) {
            *status_out = TENZZA_SETOP_ERR_BUFFER_TOO_SMALL;
            return true;
        }
        if (!result_inout->d_out_side || !result_inout->d_out_row_ids) {
            *status_out = TENZZA_SETOP_ERR_INVALID_ARG;
            return true;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return false;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return false;
        FillLhsOnlySetOpKernel<<<GridBlocksFor(lhs_n), kBlockThreads, 0, stream>>>(
            lhs_n, result_inout->d_out_side, result_inout->d_out_row_ids);
        *status_out = (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
                          ? TENZZA_SETOP_ERR_KERNEL_LAUNCH
                          : TENZZA_SETOP_OK;
        return true;
    }

    SetOpGeneralColDev h_lcols[TENZZA_SETOP_MAX_COLS]{};
    SetOpGeneralColDev h_rcols[TENZZA_SETOP_MAX_COLS]{};
    for (uint32_t c = 0u; c < num_cols; ++c) {
        if (lhs_cols[c].storage_kind != TENZZA_STORAGE_FLAT ||
            rhs_cols[c].storage_kind != TENZZA_STORAGE_FLAT ||
            lhs_cols[c].dtype != rhs_cols[c].dtype ||
            !IsHashSetOpGeneralDType(lhs_cols[c].dtype)) {
            return false;
        }
        h_lcols[c] = SetOpGeneralColDev{
            lhs_cols[c].d_data, lhs_cols[c].d_offs, lhs_cols[c].d_lens,
            lhs_cols[c].d_valid_bits, lhs_cols[c].dtype, 0u};
        h_rcols[c] = SetOpGeneralColDev{
            rhs_cols[c].d_data, rhs_cols[c].d_offs, rhs_cols[c].d_lens,
            rhs_cols[c].d_valid_bits, rhs_cols[c].dtype, 0u};
    }

    const uint64_t build_n = is_union ? total : (is_intersect ? std::min(lhs_n, rhs_n) : rhs_n);
    if (build_n > kMaxHashBuildRows) return false;
    if (setop_kind == TENZZA_SETOP_EXCEPT && lhs_n > kMaxHashBuildRows) return false;

    const uint64_t ht0_cap = (build_n > 0ULL) ? NextPow2(build_n * 2ULL) : 0ULL;
    const uint64_t ht1_cap = (setop_kind == TENZZA_SETOP_EXCEPT) ? NextPow2(lhs_n * 2ULL) : 0ULL;
    if ((ht0_cap > 0ULL && build_n * 2ULL > kMaxHashSlots) ||
        (ht1_cap > 0ULL && lhs_n * 2ULL > kMaxHashSlots)) {
        return false;
    }

    uint8_t *out_side = result_inout->d_out_side;
    uint32_t *out_ids = result_inout->d_out_row_ids;
    const uint64_t cap = result_inout->capacity_rows;
    const uint64_t max_possible =
        is_union ? total : (is_intersect ? std::min(lhs_n, rhs_n) : lhs_n);
    const bool direct_emit = (cap >= max_possible) && (out_side != nullptr) && (out_ids != nullptr);
    const uint8_t build_side = (is_intersect && lhs_n <= rhs_n) ? 0u : 1u;
    const uint64_t probe_n =
        is_intersect ? ((build_side == 0u) ? rhs_n : lhs_n) : (is_except ? lhs_n : 0ULL);
    const bool need_cnt0 = is_all && (ht0_cap > 0ULL);
    const bool need_win_emit = is_all && !direct_emit && (probe_n > 0ULL);

    size_t need_dev = kScratchAlign * 4u;
    if (!AddRegion(need_dev, num_cols, sizeof(SetOpGeneralColDev)) ||
        !AddRegion(need_dev, num_cols, sizeof(SetOpGeneralColDev)) ||
        (ht0_cap > 0ULL && !AddRegion(need_dev, static_cast<size_t>(ht0_cap), sizeof(uint64_t))) ||
        (ht1_cap > 0ULL && !AddRegion(need_dev, static_cast<size_t>(ht1_cap), sizeof(uint64_t))) ||
        (need_cnt0 && !AddRegion(need_dev, static_cast<size_t>(ht0_cap), sizeof(uint32_t))) ||
        (need_win_emit && !AddRegion(need_dev, static_cast<size_t>(probe_n), sizeof(uint32_t)))) {
        return false;
    }

    uint64_t total_vram = 0ULL;
    const uint64_t eff_free =
        tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, nullptr, &total_vram);
    if (total_vram == 0ULL || need_dev > kMaxHashScratchBytes || eff_free == 0ULL ||
        need_dev > eff_free / 2ULL) {
        return false;
    }

    const size_t h_col_bytes = static_cast<size_t>(num_cols) * sizeof(SetOpGeneralColDev);
    const size_t h_rhs_off = AlignUp(h_col_bytes, 64u);
    const size_t h_scalar_off = h_rhs_off * 2u;
    const size_t need_host = h_scalar_off + 64u;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return false;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return false;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_lcols = ba.Alloc<SetOpGeneralColDev>(num_cols);
    auto *d_rcols = ba.Alloc<SetOpGeneralColDev>(num_cols);
    auto *d_ht0 = (ht0_cap > 0ULL) ? ba.Alloc<uint64_t>(static_cast<size_t>(ht0_cap)) : nullptr;
    auto *d_ht1 = (ht1_cap > 0ULL) ? ba.Alloc<uint64_t>(static_cast<size_t>(ht1_cap)) : nullptr;
    auto *d_cnt0 = need_cnt0 ? ba.Alloc<uint32_t>(static_cast<size_t>(ht0_cap)) : nullptr;
    auto *d_win_emit = need_win_emit ? ba.Alloc<uint32_t>(static_cast<size_t>(probe_n)) : nullptr;
    auto *d_out_cnt = ba.Alloc<U64>(1u);
    if (!d_lcols || !d_rcols || (ht0_cap > 0ULL && !d_ht0) || (ht1_cap > 0ULL && !d_ht1) ||
        (need_cnt0 && !d_cnt0) || (need_win_emit && !d_win_emit) || !d_out_cnt) {
        return false;
    }

    uint8_t *h_ls = sc.h_meta();
    uint8_t *h_rs = sc.h_meta() + h_rhs_off;
    std::memcpy(h_ls, h_lcols, h_col_bytes);
    std::memcpy(h_rs, h_rcols, h_col_bytes);
    if (HipFail(hipMemcpyAsync(d_lcols, h_ls, h_col_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_rcols, h_rs, h_col_bytes, hipMemcpyHostToDevice, stream)) ||
        (d_ht0 && HipFail(hipMemsetAsync(d_ht0, 0, static_cast<size_t>(ht0_cap) * sizeof(uint64_t), stream))) ||
        (d_ht1 && HipFail(hipMemsetAsync(d_ht1, 0, static_cast<size_t>(ht1_cap) * sizeof(uint64_t), stream))) ||
        (d_cnt0 && HipFail(hipMemsetAsync(d_cnt0, 0, static_cast<size_t>(ht0_cap) * sizeof(uint32_t), stream))) ||
        HipFail(hipMemsetAsync(d_out_cnt, 0, sizeof(U64), stream))) {
        (void)hipStreamSynchronize(stream);
        *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        return true;
    }

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t persist_cap = std::max<uint32_t>(1u, prof.multiprocessor_count * 8u);
    const uint64_t ht0_mask = (ht0_cap > 0ULL) ? (ht0_cap - 1ULL) : 0ULL;

    if (is_union) {
        if (lhs_n > 0ULL) {
            const uint32_t lgrid = std::min<uint32_t>(GridBlocksFor(lhs_n), persist_cap);
            if (direct_emit) {
                HashSetOpUnionInsertKernel<false, true><<<lgrid, kBlockThreads, 0, stream>>>(
                    d_lcols, d_rcols, num_cols, lhs_n, d_ht0, ht0_mask, out_side, out_ids, d_out_cnt);
            } else {
                HashSetOpUnionInsertKernel<false, false><<<lgrid, kBlockThreads, 0, stream>>>(
                    d_lcols, d_rcols, num_cols, lhs_n, d_ht0, ht0_mask, nullptr, nullptr, d_out_cnt);
            }
        }
        if (rhs_n > 0ULL) {
            const uint32_t rgrid = std::min<uint32_t>(GridBlocksFor(rhs_n), persist_cap);
            if (direct_emit) {
                HashSetOpUnionInsertKernel<true, true><<<rgrid, kBlockThreads, 0, stream>>>(
                    d_lcols, d_rcols, num_cols, rhs_n, d_ht0, ht0_mask, out_side, out_ids, d_out_cnt);
            } else {
                HashSetOpUnionInsertKernel<true, false><<<rgrid, kBlockThreads, 0, stream>>>(
                    d_lcols, d_rcols, num_cols, rhs_n, d_ht0, ht0_mask, nullptr, nullptr, d_out_cnt);
            }
        }
    } else if (is_intersect) {
        const SetOpGeneralColDev *d_bcols = (build_side == 0u) ? d_lcols : d_rcols;
        const SetOpGeneralColDev *d_pcols = (build_side == 0u) ? d_rcols : d_lcols;
        const uint32_t bgrid = std::min<uint32_t>(GridBlocksFor(build_n), persist_cap);
        const uint32_t pgrid = std::min<uint32_t>(GridBlocksFor(probe_n), persist_cap);
        if (is_all) {
            HashSetOpGeneralBuildKernel<true><<<bgrid, kBlockThreads, 0, stream>>>(
                d_bcols, num_cols, build_n, d_ht0, d_cnt0, ht0_mask);
            if (direct_emit) {
                HashSetOpGeneralIntersectProbeKernel<true, true><<<pgrid, kBlockThreads, 0, stream>>>(
                    d_bcols, d_pcols, num_cols, probe_n, build_side, d_ht0, d_cnt0, ht0_mask,
                    nullptr, out_side, out_ids, d_out_cnt);
            } else {
                HashSetOpGeneralIntersectProbeKernel<true, false><<<pgrid, kBlockThreads, 0, stream>>>(
                    d_bcols, d_pcols, num_cols, probe_n, build_side, d_ht0, d_cnt0, ht0_mask,
                    d_win_emit, nullptr, nullptr, d_out_cnt);
            }
        } else {
            HashSetOpGeneralBuildKernel<false><<<bgrid, kBlockThreads, 0, stream>>>(
                d_bcols, num_cols, build_n, d_ht0, nullptr, ht0_mask);
            if (direct_emit) {
                HashSetOpGeneralIntersectProbeKernel<false, true><<<pgrid, kBlockThreads, 0, stream>>>(
                    d_bcols, d_pcols, num_cols, probe_n, build_side, d_ht0, nullptr, ht0_mask,
                    nullptr, out_side, out_ids, d_out_cnt);
            } else {
                HashSetOpGeneralIntersectProbeKernel<false, false><<<pgrid, kBlockThreads, 0, stream>>>(
                    d_bcols, d_pcols, num_cols, probe_n, build_side, d_ht0, nullptr, ht0_mask,
                    nullptr, nullptr, nullptr, d_out_cnt);
            }
        }
    } else {
        const uint64_t lhs_mask = (ht1_cap > 0ULL) ? (ht1_cap - 1ULL) : 0ULL;
        const uint32_t rgrid =
            (rhs_n > 0ULL) ? std::min<uint32_t>(GridBlocksFor(rhs_n), persist_cap) : 0u;
        const uint32_t lgrid = std::min<uint32_t>(GridBlocksFor(lhs_n), persist_cap);
        if (is_all) {
            if (rhs_n > 0ULL) {
                HashSetOpGeneralBuildKernel<true><<<rgrid, kBlockThreads, 0, stream>>>(
                    d_rcols, num_cols, rhs_n, d_ht0, d_cnt0, ht0_mask);
            }
            if (direct_emit) {
                HashSetOpGeneralExceptProbeKernel<true, true><<<lgrid, kBlockThreads, 0, stream>>>(
                    d_rcols, d_ht0, d_cnt0, ht0_mask, d_lcols, nullptr, 0ULL, num_cols, lhs_n,
                    nullptr, out_side, out_ids, d_out_cnt);
            } else {
                HashSetOpGeneralExceptProbeKernel<true, false><<<lgrid, kBlockThreads, 0, stream>>>(
                    d_rcols, d_ht0, d_cnt0, ht0_mask, d_lcols, nullptr, 0ULL, num_cols, lhs_n,
                    d_win_emit, nullptr, nullptr, d_out_cnt);
            }
        } else {
            if (rhs_n > 0ULL) {
                HashSetOpGeneralBuildKernel<false><<<rgrid, kBlockThreads, 0, stream>>>(
                    d_rcols, num_cols, rhs_n, d_ht0, nullptr, ht0_mask);
            }
            if (direct_emit) {
                HashSetOpGeneralExceptProbeKernel<false, true><<<lgrid, kBlockThreads, 0, stream>>>(
                    d_rcols, d_ht0, nullptr, ht0_mask, d_lcols, d_ht1, lhs_mask, num_cols, lhs_n,
                    nullptr, out_side, out_ids, d_out_cnt);
            } else {
                HashSetOpGeneralExceptProbeKernel<false, false><<<lgrid, kBlockThreads, 0, stream>>>(
                    d_rcols, d_ht0, nullptr, ht0_mask, d_lcols, d_ht1, lhs_mask, num_cols, lhs_n,
                    nullptr, nullptr, nullptr, d_out_cnt);
            }
        }
    }

    auto *h_cnt = reinterpret_cast<U64 *>(sc.h_meta() + h_scalar_off);
    *h_cnt = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_cnt, d_out_cnt, sizeof(U64), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        return true;
    }

    const uint64_t out_count = static_cast<uint64_t>(*h_cnt);
    result_inout->out_row_count = out_count;
    if (out_count == 0ULL) {
        *status_out = TENZZA_SETOP_OK;
        return true;
    }
    if (cap < out_count) {
        *status_out = TENZZA_SETOP_ERR_BUFFER_TOO_SMALL;
        return true;
    }
    if (!out_side || !out_ids) {
        *status_out = TENZZA_SETOP_ERR_INVALID_ARG;
        return true;
    }
    if (direct_emit) {
        *status_out = TENZZA_SETOP_OK;
        return true;
    }

    if (HipFail(hipMemsetAsync(d_out_cnt, 0, sizeof(U64), stream))) {
        *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        return true;
    }
    if (is_union) {
        const uint32_t egrid = std::min<uint32_t>(GridBlocksFor(ht0_cap), persist_cap);
        HashSetOpEmitFromHtKernel<false, true><<<egrid, kBlockThreads, 0, stream>>>(
            d_ht0, ht0_cap, 0u, out_side, out_ids, d_out_cnt);
    } else if (is_all) {
        const uint32_t egrid = std::min<uint32_t>(GridBlocksFor(probe_n), persist_cap);
        HashSetOpEmitWinRowsKernel<<<egrid, kBlockThreads, 0, stream>>>(
            d_win_emit, probe_n, out_side, out_ids, d_out_cnt);
    } else if (is_intersect) {
        const uint32_t egrid = std::min<uint32_t>(GridBlocksFor(ht0_cap), persist_cap);
        HashSetOpEmitFromHtKernel<true, false><<<egrid, kBlockThreads, 0, stream>>>(
            d_ht0, ht0_cap, build_side, out_side, out_ids, d_out_cnt);
    } else {
        const uint32_t egrid = std::min<uint32_t>(GridBlocksFor(ht1_cap), persist_cap);
        HashSetOpEmitFromHtKernel<false, false><<<egrid, kBlockThreads, 0, stream>>>(
            d_ht1, ht1_cap, 0u, out_side, out_ids, d_out_cnt);
    }
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        return true;
    }
    *status_out = TENZZA_SETOP_OK;
    return true;
}

} // namespace

bool TryExecuteHashSetOp(const TenzzaColumnView *lhs_cols, uint64_t lhs_n,
                         const TenzzaColumnView *rhs_cols, uint64_t rhs_n,
                         uint32_t num_cols, int32_t setop_kind,
                         TenzzaSetOpResult *result_inout, int32_t device_id,
                         int32_t *status_out) {
    if (!lhs_cols || !rhs_cols || !result_inout || !status_out) return false;
    if (num_cols == 0u || num_cols > TENZZA_SETOP_MAX_COLS) return false;
    if (setop_kind != TENZZA_SETOP_UNION && setop_kind != TENZZA_SETOP_INTERSECT &&
        setop_kind != TENZZA_SETOP_INTERSECT_ALL && setop_kind != TENZZA_SETOP_EXCEPT &&
        setop_kind != TENZZA_SETOP_EXCEPT_ALL) {
        return false;
    }
    if (setop_kind == TENZZA_SETOP_UNION) {
        if (lhs_n + rhs_n == 0ULL) return false;
        return TryExecuteGeneralHashSetOp(lhs_cols, lhs_n, rhs_cols, rhs_n, num_cols, setop_kind,
                                          result_inout, device_id, status_out);
    }
    if (lhs_n == 0ULL) return false;
    if ((setop_kind == TENZZA_SETOP_INTERSECT || setop_kind == TENZZA_SETOP_INTERSECT_ALL) &&
        rhs_n == 0ULL) {
        return false;
    }
    if (setop_kind == TENZZA_SETOP_INTERSECT_ALL || setop_kind == TENZZA_SETOP_EXCEPT_ALL) {
        return TryExecuteGeneralHashSetOp(lhs_cols, lhs_n, rhs_cols, rhs_n, num_cols, setop_kind,
                                          result_inout, device_id, status_out);
    }

    // Specialized narrow fixed-int fast path for INTERSECT / EXCEPT (DISTINCT) <= 128 bits.
    bool fast_narrow_int = true;
    uint32_t total_bits = 0u;
    SetOpFixedColDev h_lcols[TENZZA_SETOP_MAX_COLS]{};
    SetOpFixedColDev h_rcols[TENZZA_SETOP_MAX_COLS]{};
    for (uint32_t c = 0u; c < num_cols; ++c) {
        if (lhs_cols[c].storage_kind != TENZZA_STORAGE_FLAT ||
            rhs_cols[c].storage_kind != TENZZA_STORAGE_FLAT ||
            lhs_cols[c].dtype != rhs_cols[c].dtype) {
            return false;
        }
        if (!IsHashSetOpFixedIntDType(lhs_cols[c].dtype)) {
            fast_narrow_int = false;
            break;
        }
        const uint32_t w = DTypeBitWidth(lhs_cols[c].dtype);
        if (w == 0u) {
            fast_narrow_int = false;
            break;
        }
        total_bits += w;
        h_lcols[c] = SetOpFixedColDev{
            lhs_cols[c].d_data, lhs_cols[c].d_valid_bits,
            static_cast<uint8_t>(lhs_cols[c].dtype), {}};
        h_rcols[c] = SetOpFixedColDev{
            rhs_cols[c].d_data, rhs_cols[c].d_valid_bits,
            static_cast<uint8_t>(rhs_cols[c].dtype), {}};
    }
    if (!fast_narrow_int || total_bits > 128u) {
        return TryExecuteGeneralHashSetOp(lhs_cols, lhs_n, rhs_cols, rhs_n, num_cols, setop_kind,
                                          result_inout, device_id, status_out);
    }

    const bool is_intersect = (setop_kind == TENZZA_SETOP_INTERSECT);
    const uint64_t build_n = is_intersect ? std::min(lhs_n, rhs_n) : rhs_n;
    if (build_n > kMaxHashBuildRows) return false;
    if (!is_intersect && lhs_n > kMaxHashBuildRows) return false;

    const uint64_t ht0_cap = (build_n > 0ULL) ? NextPow2(build_n * 2ULL) : 0ULL;
    const uint64_t ht1_cap = is_intersect ? 0ULL : NextPow2(lhs_n * 2ULL);
    if ((ht0_cap > 0ULL && build_n * 2ULL > kMaxHashSlots) ||
        (ht1_cap > 0ULL && lhs_n * 2ULL > kMaxHashSlots)) {
        return false;
    }

    size_t need_dev = kScratchAlign * 4u;
    if ((num_cols > 2u && (!AddRegion(need_dev, num_cols, sizeof(SetOpFixedColDev)) ||
                           !AddRegion(need_dev, num_cols, sizeof(SetOpFixedColDev)))) ||
        (ht0_cap > 0ULL && !AddRegion(need_dev, static_cast<size_t>(ht0_cap), sizeof(uint64_t))) ||
        (ht1_cap > 0ULL && !AddRegion(need_dev, static_cast<size_t>(ht1_cap), sizeof(uint64_t)))) {
        return false;
    }

    uint64_t total_vram = 0ULL;
    const uint64_t eff_free =
        tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, nullptr, &total_vram);
    if (total_vram == 0ULL || need_dev > kMaxHashScratchBytes || eff_free == 0ULL ||
        need_dev > eff_free / 2ULL) {
        return false;
    }

    const size_t h_col_bytes = static_cast<size_t>(num_cols) * sizeof(SetOpFixedColDev);
    const size_t h_rhs_off = AlignUp(h_col_bytes, 64u);
    const size_t h_scalar_off = h_rhs_off * 2u;
    const size_t need_host = h_scalar_off + 64u;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return false;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return false;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_lcols = (num_cols > 2u) ? ba.Alloc<SetOpFixedColDev>(num_cols) : nullptr;
    auto *d_rcols = (num_cols > 2u) ? ba.Alloc<SetOpFixedColDev>(num_cols) : nullptr;
    auto *d_ht0 = (ht0_cap > 0ULL) ? ba.Alloc<uint64_t>(static_cast<size_t>(ht0_cap)) : nullptr;
    auto *d_ht1 = (ht1_cap > 0ULL) ? ba.Alloc<uint64_t>(static_cast<size_t>(ht1_cap)) : nullptr;
    auto *d_out_cnt = ba.Alloc<U64>(1u);
    if ((num_cols > 2u && (!d_lcols || !d_rcols)) ||
        (ht0_cap > 0ULL && !d_ht0) || (ht1_cap > 0ULL && !d_ht1) || !d_out_cnt) {
        return false;
    }

    if (num_cols > 2u) {
        uint8_t *h_ls = sc.h_meta();
        uint8_t *h_rs = sc.h_meta() + h_rhs_off;
        std::memcpy(h_ls, h_lcols, h_col_bytes);
        std::memcpy(h_rs, h_rcols, h_col_bytes);
        if (HipFail(hipMemcpyAsync(d_lcols, h_ls, h_col_bytes, hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_rcols, h_rs, h_col_bytes, hipMemcpyHostToDevice, stream))) {
            (void)hipStreamSynchronize(stream);
            *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
            return true;
        }
    }

    if ((d_ht0 && HipFail(hipMemsetAsync(d_ht0, 0, static_cast<size_t>(ht0_cap) * sizeof(uint64_t), stream))) ||
        (d_ht1 && HipFail(hipMemsetAsync(d_ht1, 0, static_cast<size_t>(ht1_cap) * sizeof(uint64_t), stream))) ||
        HipFail(hipMemsetAsync(d_out_cnt, 0, sizeof(U64), stream))) {
        (void)hipStreamSynchronize(stream);
        *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        return true;
    }

    const PairCols2 lfast{h_lcols[0], (num_cols > 1u) ? h_lcols[1] : SetOpFixedColDev{}};
    const PairCols2 rfast{h_rcols[0], (num_cols > 1u) ? h_rcols[1] : SetOpFixedColDev{}};
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t persist_cap = std::max<uint32_t>(1u, prof.multiprocessor_count * 8u);

    uint8_t *out_side = result_inout->d_out_side;
    uint32_t *out_ids = result_inout->d_out_row_ids;
    const uint64_t cap = result_inout->capacity_rows;
    const uint64_t max_possible = is_intersect ? std::min(lhs_n, rhs_n) : lhs_n;
    const bool direct_emit = (cap >= max_possible) && (out_side != nullptr) && (out_ids != nullptr);

    const uint8_t build_side = (is_intersect && lhs_n <= rhs_n) ? 0u : 1u;
    if (is_intersect) {
        const PairCols2 &bfast = (build_side == 0u) ? lfast : rfast;
        const PairCols2 &pfast = (build_side == 0u) ? rfast : lfast;
        const SetOpFixedColDev *d_bcols = (build_side == 0u) ? d_lcols : d_rcols;
        const SetOpFixedColDev *d_pcols = (build_side == 0u) ? d_rcols : d_lcols;
        const uint64_t probe_n = (build_side == 0u) ? rhs_n : lhs_n;
        const uint32_t bgrid = std::min<uint32_t>(GridBlocksFor(build_n), persist_cap);
        const uint32_t pgrid = std::min<uint32_t>(GridBlocksFor(probe_n), persist_cap);
        const uint64_t ht_mask = ht0_cap - 1ULL;

        if (num_cols == 1u) {
            LaunchBuild<1u>(bfast, d_bcols, num_cols, build_n, d_ht0, ht_mask, bgrid, stream);
            LaunchIntersectProbe<1u>(direct_emit, bfast, d_bcols, pfast, d_pcols, num_cols,
                                     probe_n, build_side, d_ht0, ht_mask, out_side, out_ids,
                                     d_out_cnt, pgrid, stream);
        } else if (num_cols == 2u) {
            LaunchBuild<2u>(bfast, d_bcols, num_cols, build_n, d_ht0, ht_mask, bgrid, stream);
            LaunchIntersectProbe<2u>(direct_emit, bfast, d_bcols, pfast, d_pcols, num_cols,
                                     probe_n, build_side, d_ht0, ht_mask, out_side, out_ids,
                                     d_out_cnt, pgrid, stream);
        } else {
            LaunchBuild<0u>(bfast, d_bcols, num_cols, build_n, d_ht0, ht_mask, bgrid, stream);
            LaunchIntersectProbe<0u>(direct_emit, bfast, d_bcols, pfast, d_pcols, num_cols,
                                     probe_n, build_side, d_ht0, ht_mask, out_side, out_ids,
                                     d_out_cnt, pgrid, stream);
        }
    } else {
        const uint64_t rhs_mask = (ht0_cap > 0ULL) ? (ht0_cap - 1ULL) : 0ULL;
        const uint64_t lhs_mask = ht1_cap - 1ULL;
        const uint32_t rgrid =
            (rhs_n > 0ULL) ? std::min<uint32_t>(GridBlocksFor(rhs_n), persist_cap) : 0u;
        const uint32_t lgrid = std::min<uint32_t>(GridBlocksFor(lhs_n), persist_cap);

        if (num_cols == 1u) {
            if (rhs_n > 0ULL) {
                LaunchBuild<1u>(rfast, d_rcols, num_cols, rhs_n, d_ht0, rhs_mask, rgrid, stream);
            }
            LaunchExceptProbe<1u>(direct_emit, rfast, d_rcols, d_ht0, rhs_mask,
                                  lfast, d_lcols, d_ht1, lhs_mask, num_cols, lhs_n,
                                  out_side, out_ids, d_out_cnt, lgrid, stream);
        } else if (num_cols == 2u) {
            if (rhs_n > 0ULL) {
                LaunchBuild<2u>(rfast, d_rcols, num_cols, rhs_n, d_ht0, rhs_mask, rgrid, stream);
            }
            LaunchExceptProbe<2u>(direct_emit, rfast, d_rcols, d_ht0, rhs_mask,
                                  lfast, d_lcols, d_ht1, lhs_mask, num_cols, lhs_n,
                                  out_side, out_ids, d_out_cnt, lgrid, stream);
        } else {
            if (rhs_n > 0ULL) {
                LaunchBuild<0u>(rfast, d_rcols, num_cols, rhs_n, d_ht0, rhs_mask, rgrid, stream);
            }
            LaunchExceptProbe<0u>(direct_emit, rfast, d_rcols, d_ht0, rhs_mask,
                                  lfast, d_lcols, d_ht1, lhs_mask, num_cols, lhs_n,
                                  out_side, out_ids, d_out_cnt, lgrid, stream);
        }
    }

    auto *h_cnt = reinterpret_cast<U64 *>(sc.h_meta() + h_scalar_off);
    *h_cnt = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_cnt, d_out_cnt, sizeof(U64), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        return true;
    }

    const uint64_t out_count = static_cast<uint64_t>(*h_cnt);
    result_inout->out_row_count = out_count;
    if (out_count == 0ULL) {
        *status_out = TENZZA_SETOP_OK;
        return true;
    }
    if (cap < out_count) {
        *status_out = TENZZA_SETOP_ERR_BUFFER_TOO_SMALL;
        return true;
    }
    if (!out_side || !out_ids) {
        *status_out = TENZZA_SETOP_ERR_INVALID_ARG;
        return true;
    }
    if (direct_emit) {
        *status_out = TENZZA_SETOP_OK;
        return true;
    }

    if (HipFail(hipMemsetAsync(d_out_cnt, 0, sizeof(U64), stream))) {
        *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        return true;
    }
    if (is_intersect) {
        const uint32_t egrid = std::min<uint32_t>(GridBlocksFor(ht0_cap), persist_cap);
        HashSetOpEmitFromHtKernel<true, false><<<egrid, kBlockThreads, 0, stream>>>(
            d_ht0, ht0_cap, build_side, out_side, out_ids, d_out_cnt);
    } else {
        const uint32_t egrid = std::min<uint32_t>(GridBlocksFor(ht1_cap), persist_cap);
        HashSetOpEmitFromHtKernel<false, false><<<egrid, kBlockThreads, 0, stream>>>(
            d_ht1, ht1_cap, 0u, out_side, out_ids, d_out_cnt);
    }
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        *status_out = TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        return true;
    }
    *status_out = TENZZA_SETOP_OK;
    return true;
}

} // namespace tenzza::setop::hash
