// SPDX-License-Identifier: Apache-2.0
// Write-once block SMEM combiner, register coalescer, and fused multi-agg SMEM combiner.
#pragma once

#include "ops/agg/agg_atomics.hpp"

namespace tenzza::agg {

#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
// Cap SMEM sub-replicas at 4 (256/64) on ROCm so every wave64 lane maps to one sub-replica.
constexpr uint32_t kAggCombMaxWaveReps = 4u;
#else
constexpr uint32_t kAggCombMaxWaveReps = 8u;
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Portable Write-Once Block-Level SMEM Pre-Aggregation Combiner
// (Zero spin-locks, wave32/wave64 safe, arbitrary G, coalesced block chunks)
// ---------------------------------------------------------------------------

union SmemWord64 {
    uint64_t u;
    double d;
};

__device__ inline void ComputeBlockRowChunk(uint64_t num_rows, uint64_t &row_begin_out,
                                            uint64_t &row_end_out) {
    const uint64_t blocks_u64 = static_cast<uint64_t>(gridDim.x);
    const uint64_t tiles_total = (num_rows + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t tiles_per_block = (tiles_total + blocks_u64 - 1ULL) / blocks_u64;
    const uint64_t tile_begin = static_cast<uint64_t>(blockIdx.x) * tiles_per_block;
    const uint64_t tile_end = tile_begin + tiles_per_block;
    row_begin_out = (tile_begin < tiles_total) ? (tile_begin * kBlockThreads) : num_rows;
    row_end_out = (tile_end < tiles_total) ? (tile_end * kBlockThreads) : num_rows;
}

// ---------------------------------------------------------------------------
// Portable Warp-Level Peer-Matching & Tree-Reduction Helpers
// (CUDA wave32 __match_any_sync + AMD ROCm wave32/wave64 ballot fallback;
//  always uses live active lane mask so divergent call sites stay synccheck-safe)
// ---------------------------------------------------------------------------

using AggWarpMask = uint64_t;

__device__ __forceinline__ uint32_t AggWarpLaneId() {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint32_t>(threadIdx.x & (warpSize - 1));
#else
    return threadIdx.x & 31u;
#endif
}

__device__ __forceinline__ AggWarpMask AggWarpActiveMask() {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<AggWarpMask>(__ballot(1));
#else
    return static_cast<AggWarpMask>(__activemask());
#endif
}

__device__ __forceinline__ uint32_t AggWarpFirstLane(AggWarpMask m) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
#else
    return static_cast<uint32_t>(__ffs(static_cast<int>(static_cast<uint32_t>(m))) - 1);
#endif
}

__device__ __forceinline__ uint32_t AggWarpPopc(AggWarpMask m) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(m)));
#else
    return static_cast<uint32_t>(__popc(static_cast<unsigned int>(static_cast<uint32_t>(m))));
#endif
}

__device__ __forceinline__ uint32_t AggWarpShflU32(AggWarpMask mask, uint32_t val, int src_lane) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    (void)mask;
    return static_cast<uint32_t>(__shfl(val, src_lane));
#else
    return __shfl_sync(static_cast<uint32_t>(mask), val, src_lane);
#endif
}

__device__ __forceinline__ uint64_t AggWarpShflU64(AggWarpMask mask, uint64_t val, int src_lane) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    (void)mask;
    return static_cast<uint64_t>(__shfl(static_cast<unsigned long long>(val), src_lane));
#else
    return static_cast<uint64_t>(
        __shfl_sync(static_cast<uint32_t>(mask), static_cast<unsigned long long>(val), src_lane));
#endif
}

__device__ __forceinline__ AggWarpMask AggWarpBallot(AggWarpMask mask, int pred) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<AggWarpMask>(__ballot(pred)) & mask;
#else
    return static_cast<AggWarpMask>(__ballot_sync(static_cast<uint32_t>(mask), pred));
#endif
}

__device__ __forceinline__ AggWarpMask AggWarpMatchAnyU32(AggWarpMask active, uint32_t key) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    AggWarpMask rem = active;
    AggWarpMask result = 0ULL;
    const uint32_t lane = AggWarpLaneId();
    while (rem != 0ULL) {
        const int leader = static_cast<int>(AggWarpFirstLane(rem));
        const uint32_t lk = AggWarpShflU32(active, key, leader);
        const AggWarpMask eq = static_cast<AggWarpMask>(__ballot(key == lk)) & rem;
        if (((eq >> lane) & 1ULL) != 0ULL) result = eq;
        rem &= ~eq;
    }
    return result;
#else
    return static_cast<AggWarpMask>(__match_any_sync(static_cast<uint32_t>(active), key));
#endif
}

__device__ __forceinline__ bool AggWarpPeerIsLeader(AggWarpMask peer) {
    return AggWarpLaneId() == AggWarpFirstLane(peer);
}

__device__ __forceinline__ uint64_t AggWarpPeerReduceSumU64(AggWarpMask peer, uint64_t val) {
    const uint32_t lane = AggWarpLaneId();
    const AggWarpMask my_bit = 1ULL << lane;
    if (peer == my_bit) return val;
    const AggWarpMask above_mask = (~my_bit) & ~(my_bit - 1ULL);
    AggWarpMask rem = peer;
    while (rem != my_bit) {
        const uint32_t rank = AggWarpPopc(rem & (my_bit - 1ULL));
        const AggWarpMask above = rem & above_mask;
        const bool take = ((rank & 1u) == 0u) && (above != 0ULL);
        const int partner = take ? static_cast<int>(AggWarpFirstLane(above)) : static_cast<int>(lane);
        const uint64_t pv = AggWarpShflU64(rem, val, partner);
        if (take) val += pv;
        rem = AggWarpBallot(rem, (rank & 1u) == 0u);
        if (((rem >> lane) & 1ULL) == 0ULL) break;
    }
    return val;
}

__device__ __forceinline__ void AggWarpPeerReduceSumF64(AggWarpMask peer, double &dval,
                                                        uint64_t &cnt) {
    const uint32_t lane = AggWarpLaneId();
    const AggWarpMask my_bit = 1ULL << lane;
    if (peer == my_bit) return;
    const AggWarpMask above_mask = (~my_bit) & ~(my_bit - 1ULL);
    AggWarpMask rem = peer;
    while (rem != my_bit) {
        const uint32_t rank = AggWarpPopc(rem & (my_bit - 1ULL));
        const AggWarpMask above = rem & above_mask;
        const bool take = ((rank & 1u) == 0u) && (above != 0ULL);
        const int partner = take ? static_cast<int>(AggWarpFirstLane(above)) : static_cast<int>(lane);
        const uint64_t pbits = AggWarpShflU64(rem, __double_as_longlong(dval), partner);
        const uint64_t pcnt = AggWarpShflU64(rem, cnt, partner);
        if (take && pcnt != 0ULL) {
            const double pd = __longlong_as_double(static_cast<long long>(pbits));
            dval = (cnt == 0ULL) ? pd : (dval + pd);
            cnt += pcnt;
        }
        rem = AggWarpBallot(rem, (rank & 1u) == 0u);
        if (((rem >> lane) & 1ULL) == 0ULL) break;
    }
}

__device__ __forceinline__ void AggWarpPeerReduceSumI192(AggWarpMask peer, uint64_t &lo,
                                                         int64_t &hi, uint64_t &ext,
                                                         uint64_t &cnt) {
    const uint32_t lane = AggWarpLaneId();
    const AggWarpMask my_bit = 1ULL << lane;
    if (peer == my_bit) return;
    const AggWarpMask above_mask = (~my_bit) & ~(my_bit - 1ULL);
    AggWarpMask rem = peer;
    while (rem != my_bit) {
        const uint32_t rank = AggWarpPopc(rem & (my_bit - 1ULL));
        const AggWarpMask above = rem & above_mask;
        const bool take = ((rank & 1u) == 0u) && (above != 0ULL);
        const int partner = take ? static_cast<int>(AggWarpFirstLane(above)) : static_cast<int>(lane);
        const uint64_t plo = AggWarpShflU64(rem, lo, partner);
        const uint64_t uphi = AggWarpShflU64(rem, static_cast<uint64_t>(hi), partner);
        const uint64_t pext = AggWarpShflU64(rem, ext, partner);
        const uint64_t pcnt = AggWarpShflU64(rem, cnt, partner);
        if (take && pcnt != 0ULL) {
            if (cnt == 0ULL) {
                lo = plo;
                hi = static_cast<int64_t>(uphi);
                ext = pext;
                cnt = pcnt;
            } else {
                const uint64_t nlo = lo + plo;
                const uint64_t c0 = (nlo < lo) ? 1ULL : 0ULL;
                const uint64_t uhi = static_cast<uint64_t>(hi);
                const uint64_t nhi0 = uhi + uphi;
                uint64_t c1 = (nhi0 < uhi) ? 1ULL : 0ULL;
                const uint64_t nhi = nhi0 + c0;
                if (nhi < nhi0) ++c1;
                lo = nlo;
                hi = static_cast<int64_t>(nhi);
                ext = ext + pext + c1;
                cnt += pcnt;
            }
        }
        rem = AggWarpBallot(rem, (rank & 1u) == 0u);
        if (((rem >> lane) & 1ULL) == 0ULL) break;
    }
}

__device__ __forceinline__ void AggWarpPeerReduceMinMaxU64(AggWarpMask peer, uint64_t &ok,
                                                           uint64_t &mm_tag, bool is_min) {
    const uint32_t lane = AggWarpLaneId();
    const AggWarpMask my_bit = 1ULL << lane;
    if (peer == my_bit) return;
    const AggWarpMask above_mask = (~my_bit) & ~(my_bit - 1ULL);
    AggWarpMask rem = peer;
    while (rem != my_bit) {
        const uint32_t rank = AggWarpPopc(rem & (my_bit - 1ULL));
        const AggWarpMask above = rem & above_mask;
        const bool take = ((rank & 1u) == 0u) && (above != 0ULL);
        const int partner = take ? static_cast<int>(AggWarpFirstLane(above)) : static_cast<int>(lane);
        const uint64_t pok = AggWarpShflU64(rem, ok, partner);
        const uint64_t ptag = AggWarpShflU64(rem, mm_tag, partner);
        if (take && ptag != 0ULL) {
            if (mm_tag == 0ULL || (is_min ? (pok < ok) : (pok > ok))) ok = pok;
            if (ptag > mm_tag) mm_tag = ptag;
        }
        rem = AggWarpBallot(rem, (rank & 1u) == 0u);
        if (((rem >> lane) & 1ULL) == 0ULL) break;
    }
}

__device__ __forceinline__ uint32_t AggCombSubRepCount(uint32_t comb_slots) {
    const uint32_t raw = (comb_slots >= 256u) ? 8u
                       : ((comb_slots >= 64u) ? 4u
                       : ((comb_slots >= 32u) ? 2u : 1u));
    return (raw > kAggCombMaxWaveReps) ? kAggCombMaxWaveReps : raw;
}

__device__ __forceinline__ uint32_t AggCombSubRepId(uint32_t reps) {
    const uint32_t eff = (reps > kAggCombMaxWaveReps) ? kAggCombMaxWaveReps : reps;
    return (eff == 8u) ? (threadIdx.x >> 5u)
         : ((eff == 4u) ? (threadIdx.x >> 6u)
         : ((eff == 2u) ? (threadIdx.x >> 7u) : 0u));
}


__device__ __host__ inline uint32_t AggCombWordsPerSlot(const GaggAggDesc &ad,
                                                        bool bypass_varchar_mm = false) {
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
        return 1u;
    case TENZZA_AGG_OP_SUM_I128:
        return 4u;
    case TENZZA_AGG_OP_SUM_F64:
        return 2u;
    case TENZZA_AGG_OP_AVG:
        return (ad.is_int_avg != 0u) ? 4u : 2u;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        if (IsVarcharMinMaxAgg(ad)) {
            return bypass_varchar_mm ? 0u : 2u;
        }
        return IsRowIdMinMaxCol(ad.val_col) ? 1u : 2u;
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP:
        return 2u;
    case TENZZA_AGG_OP_COUNT_DISTINCT:
    default:
        return 0u;
    }
}

// 1-atomic fast path for 64-bit signed/unsigned values into 192-bit (lo, hi, ext) accumulators:
// promotes carry/borrow to hi/ext ONLY when 64-bit unsigned addition wraps (exact 192-bit math).
__device__ __forceinline__ void AtomicAddI64ToI192Fast(uint64_t *lo_ptr, uint64_t *hi_ptr,
                                                       uint64_t *ext_ptr, int64_t v64) {
    if (v64 == 0LL) return;
    const uint64_t u = static_cast<uint64_t>(v64);
    const uint64_t old_lo = AtomicAddU64(lo_ptr, u);
    const bool wrapped = ((old_lo + u) < old_lo);
    if (v64 > 0LL) {
        if (wrapped) {
            const uint64_t old_hi = AtomicAddU64(hi_ptr, 1ULL);
            if (old_hi == 0xFFFFFFFFFFFFFFFFULL) AtomicAddU64(ext_ptr, 1ULL);
        }
    } else {
        if (!wrapped) {
            const uint64_t old_hi = AtomicAddU64(hi_ptr, 0xFFFFFFFFFFFFFFFFULL);
            if (old_hi == 0ULL) AtomicAddU64(ext_ptr, 0xFFFFFFFFFFFFFFFFULL);
        }
    }
}

__device__ __forceinline__ void AtomicAddU64ToI192Fast(uint64_t *lo_ptr, uint64_t *hi_ptr,
                                                       uint64_t *ext_ptr, uint64_t u) {
    if (u == 0ULL) return;
    const uint64_t old_lo = AtomicAddU64(lo_ptr, u);
    if ((old_lo + u) < old_lo) {
        const uint64_t old_hi = AtomicAddU64(hi_ptr, 1ULL);
        if (old_hi == 0xFFFFFFFFFFFFFFFFULL) AtomicAddU64(ext_ptr, 1ULL);
    }
}

__device__ __forceinline__ void AtomicAddNumericToI192Fast(const GaggDeviceCol &col, uint64_t row,
                                                           bool has_vlen, int64_t vlen,
                                                           uint64_t *lo_ptr, uint64_t *hi_ptr,
                                                           uint64_t *ext_ptr) {
    if (has_vlen) {
        AtomicAddI64ToI192Fast(lo_ptr, hi_ptr, ext_ptr, vlen);
        return;
    }
    if (col.dtype == TENZZA_DTYPE_I128) {
        AtomicAddI128Checked(lo_ptr, hi_ptr, ext_ptr, LoadNumericAsI128(col, row));
        return;
    }
    if (col.dtype == TENZZA_DTYPE_U64) {
        const uint64_t u = (col.fixed_width != 0u)
                               ? static_cast<uint64_t>(ReadNarrowedSignedI64(col.data, col.fixed_width, row))
                               : static_cast<const uint64_t *>(col.data)[row];
        AtomicAddU64ToI192Fast(lo_ptr, hi_ptr, ext_ptr, u);
        return;
    }
    const auto v = LoadNumericAsI128Fixed(col, row);
    AtomicAddI64ToI192Fast(lo_ptr, hi_ptr, ext_ptr, static_cast<int64_t>(v.lo));
}

constexpr uint32_t kSmemCombRepFlag = 0x80000000u;
constexpr uint32_t kSmemCombMaxRepGroups = 256u;

__device__ __host__ __forceinline__ bool SmemCombIsReplicated(uint32_t comb_slots) {
    return (comb_slots & kSmemCombRepFlag) != 0u;
}

__device__ __host__ __forceinline__ uint32_t SmemCombRepCount(uint32_t comb_slots) {
    return (comb_slots >> 16u) & 0xFFu;
}

__device__ __host__ __forceinline__ uint32_t SmemCombRepStride(uint32_t comb_slots) {
    return comb_slots & 0xFFFFu;
}

__device__ __host__ __forceinline__ uint32_t SmemCombTotalSlots(uint32_t comb_slots) {
    return SmemCombIsReplicated(comb_slots)
               ? (SmemCombRepCount(comb_slots) * SmemCombRepStride(comb_slots))
               : comb_slots;
}

__device__ inline uint32_t SmemCombSetupDyn(const GaggAggSet &aggs, uint32_t *s_gid,
                                            SmemWord64 *s_pool, uint32_t pool_words,
                                            uint16_t *s_agg_off, bool bypass_varchar_mm = false,
                                            uint64_t num_groups_hint = 0ULL) {
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    bool has_nonzero_init = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (tid == 0u) s_agg_off[a] = static_cast<uint16_t>(words_per_slot);
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], bypass_varchar_mm);
        words_per_slot += w;
        if (w > 0u &&
            ((aggs.aggs[a].agg_op == TENZZA_AGG_OP_MIN &&
              !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) ||
             (IsMinMaxOp(aggs.aggs[a].agg_op) &&
              IsRowIdMinMaxCol(aggs.aggs[a].val_col)))) {
            has_nonzero_init = true;
        }
    }
    if (words_per_slot == 0u || pool_words == 0u) {
        __syncthreads();
        return 0u;
    }

    uint32_t handle = 0u;
    uint32_t total_slots = 0u;
    bool replicated = false;
    if (num_groups_hint > 0ULL && num_groups_hint <= static_cast<uint64_t>(kSmemCombMaxRepGroups)) {
        const uint32_t stride = static_cast<uint32_t>(num_groups_hint);
        uint32_t reps = 0u;
        if (kAggCombMaxWaveReps >= 8u && 8u * stride * words_per_slot <= pool_words) reps = 8u;
        else if (4u * stride * words_per_slot <= pool_words) reps = 4u;
        else if (2u * stride * words_per_slot <= pool_words) reps = 2u;
        else if (stride * words_per_slot <= pool_words) reps = 1u;
        if (reps > 0u) {
            replicated = true;
            total_slots = reps * stride;
            handle = kSmemCombRepFlag | (reps << 16u) | stride;
        }
    }
    if (!replicated) {
        uint32_t comb_slots = kAggCombMaxSlots;
        while (comb_slots > 16u && (comb_slots * words_per_slot) > pool_words) {
            comb_slots >>= 1u;
        }
        if ((comb_slots * words_per_slot) > pool_words) {
            __syncthreads();
            return 0u;
        }
        total_slots = comb_slots;
        handle = comb_slots;
    }

    const uint32_t total_words = total_slots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) {
        s_pool[i].u = 0ULL;
    }
    if (!replicated) {
        for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
            s_gid[sl] = kInvalidGroupId;
        }
    }
    __syncthreads();
    if (has_nonzero_init) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) {
                continue;
            }
            if (ad.agg_op == TENZZA_AGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                }
            } else if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = static_cast<uint64_t>(kEmptyRowId);
                }
                if (IsVarcharMinMaxAgg(ad) && ad.agg_op == TENZZA_AGG_OP_MIN) {
                    for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
                        s_pool[base + total_slots + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                    }
                }
            }
        }
        __syncthreads();
    }
    return handle;
}

__device__ inline uint32_t SmemCombSetup(const GaggAggSet &aggs, uint32_t *s_gid,
                                         SmemWord64 *s_pool, uint16_t *s_agg_off,
                                         bool bypass_varchar_mm = false,
                                         uint64_t num_groups_hint = 0ULL) {
    return SmemCombSetupDyn(aggs, s_gid, s_pool, kAggCombPoolWords, s_agg_off,
                            bypass_varchar_mm, num_groups_hint);
}

__device__ inline void SmemCombResetNoSync(const GaggAggSet &aggs, uint32_t *s_gid,
                                           SmemWord64 *s_pool, const uint16_t *s_agg_off,
                                           uint32_t comb_slots, bool bypass_varchar_mm = false) {
    if (comb_slots == 0u) return;
    const uint32_t tid = threadIdx.x;
    const bool replicated = SmemCombIsReplicated(comb_slots);
    const uint32_t total_slots = SmemCombTotalSlots(comb_slots);
    uint32_t words_per_slot = 0u;
    bool has_nonzero_init = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], bypass_varchar_mm);
        words_per_slot += w;
        if (w > 0u &&
            ((aggs.aggs[a].agg_op == TENZZA_AGG_OP_MIN &&
              !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) ||
             (IsMinMaxOp(aggs.aggs[a].agg_op) &&
              IsRowIdMinMaxCol(aggs.aggs[a].val_col)))) {
            has_nonzero_init = true;
        }
    }
    const uint32_t total_words = total_slots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) {
        s_pool[i].u = 0ULL;
    }
    if (!replicated) {
        for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
            s_gid[sl] = kInvalidGroupId;
        }
    }
    if (has_nonzero_init) {
        __syncthreads();
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) {
                continue;
            }
            if (ad.agg_op == TENZZA_AGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                }
            } else if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = static_cast<uint64_t>(kEmptyRowId);
                }
                if (IsVarcharMinMaxAgg(ad) && ad.agg_op == TENZZA_AGG_OP_MIN) {
                    for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
                        s_pool[base + total_slots + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                    }
                }
            }
        }
    }
}

__device__ inline uint32_t SmemCombLookupSlot(uint32_t *s_gid, uint32_t total_slots, uint32_t gid) {
    const uint32_t reps = AggCombSubRepCount(total_slots);
    const uint32_t sub_slots = total_slots / reps;
    const uint32_t sub_base = AggCombSubRepId(reps) * sub_slots;
    const uint32_t sub_mask = sub_slots - 1u;
    const uint32_t base_slot = (gid ^ (gid >> 6u)) & sub_mask;
    for (uint32_t probe = 0u; probe < 4u; ++probe) {
        const uint32_t cand = sub_base + ((base_slot + probe) & sub_mask);
        uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cand]);
        if (owner == gid) return cand;
        if (owner == kInvalidGroupId) {
            const uint32_t prev = atomicCAS(&s_gid[cand], kInvalidGroupId, gid);
            if (prev == kInvalidGroupId || prev == gid) return cand;
        }
    }
    return total_slots;
}

__device__ inline bool SmemCombAccumulateRow(const GaggAggSet &aggs, const AggSoaSet &soa,
                                             uint32_t *s_gid, SmemWord64 *s_pool,
                                             const uint16_t *s_agg_off, uint32_t comb_slots,
                                             uint32_t gid, uint32_t row,
                                             bool bypass_varchar_mm = false) {
    const AggWarpMask am = AggWarpActiveMask();
    const AggWarpMask peer = AggWarpMatchAnyU32(am, gid);
    const AggWarpMask my_bit = 1ULL << AggWarpLaneId();
    const bool is_leader = AggWarpPeerIsLeader(peer);
    const uint32_t total_slots = (comb_slots == 0u) ? 0u : SmemCombTotalSlots(comb_slots);
    uint32_t cslot = total_slots;
    bool hit_smem = false;
    if (comb_slots != 0u) {
        if (SmemCombIsReplicated(comb_slots)) {
            const uint32_t stride = SmemCombRepStride(comb_slots);
            if (gid < stride) {
                const uint32_t reps = SmemCombRepCount(comb_slots);
                const uint32_t rep_id = AggCombSubRepId(reps);
                cslot = rep_id * stride + gid;
                hit_smem = true;
            }
        } else if (is_leader) {
            cslot = SmemCombLookupSlot(s_gid, total_slots, gid);
            hit_smem = (cslot < total_slots);
        }
        if (!SmemCombIsReplicated(comb_slots) && peer != my_bit) {
            const int leader_lane = static_cast<int>(AggWarpFirstLane(peer));
            cslot = AggWarpShflU32(peer, cslot, leader_lane);
            hit_smem = (cslot < total_slots);
        }
    }
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) continue;
        const bool pass_filt = (ad.has_filter == 0u || RowIsValid(ad.filter_bits, row));
        const AggSoaPtrs &p = soa.ptrs[a];
        const uint32_t base = hit_smem ? (static_cast<uint32_t>(s_agg_off[a]) * total_slots) : 0u;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            const uint64_t cnt = AggWarpPeerReduceSumU64(peer, pass_filt ? 1ULL : 0ULL);
            if (is_leader && cnt != 0ULL) {
                AtomicAddU64(hit_smem ? &s_pool[base + cslot].u : &p.u64_a[gid], cnt);
            }
            continue;
        }
        if (IsVarcharMinMaxAgg(ad)) {
            if (pass_filt) {
                uint64_t p0 = 0ULL, p1 = 0ULL;
                if (ReadVarcharBe128PrefixAndValid(ad.val_col, row, p0, p1)) {
                    if (hit_smem) {
                        const uint64_t *g_p0 = p.u64_a ? &p.u64_a[gid] : nullptr;
                        const uint64_t *g_p1 = p.u64_b ? &p.u64_b[gid] : nullptr;
                        const uint64_t *g_sp0 = p.u64_c ? &p.u64_c[gid] : nullptr;
                        const uint64_t *g_seq = p.u64_d ? &p.u64_d[gid] : nullptr;
                        AtomicMinMaxVarcharRowIdSmem(&s_pool[base + cslot].u,
                                                     &s_pool[base + total_slots + cslot].u, g_p0,
                                                     g_p1, g_sp0, g_seq, row, p0, p1, ad.val_col,
                                                     ad.agg_op == TENZZA_AGG_OP_MIN);
                    } else {
                        AtomicMinMaxVarcharRowId(&p.row_id[gid],
                                                 p.u64_a ? &p.u64_a[gid] : nullptr,
                                                 p.u64_b ? &p.u64_b[gid] : nullptr,
                                                 p.u64_c ? &p.u64_c[gid] : nullptr,
                                                 p.u64_d ? &p.u64_d[gid] : nullptr, row, p0, p1,
                                                 ad.val_col, ad.agg_op == TENZZA_AGG_OP_MIN);
                    }
                }
            }
            continue;
        }
        if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) {
            if (pass_filt && ColRowValid(ad.val_col, row)) {
                if (hit_smem) {
                    AtomicMinMaxRowIdSmem(&s_pool[base + cslot].u, row, ad.val_col,
                                          ad.agg_op == TENZZA_AGG_OP_MIN);
                } else {
                    AtomicMinMaxRowId(&p.row_id[gid], row, ad.val_col,
                                      ad.agg_op == TENZZA_AGG_OP_MIN);
                }
            }
            continue;
        }
        bool has_val = pass_filt;
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if (has_val) {
            if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                uint32_t seg_hint = 0xFFFFFFFFu;
                vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
                if (vlen < 0LL) has_val = false;
                else has_vlen = true;
            } else if (!ColRowValid(ad.val_col, row)) {
                has_val = false;
            }
        }
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT: {
            const uint64_t cnt = AggWarpPeerReduceSumU64(peer, has_val ? 1ULL : 0ULL);
            if (is_leader && cnt != 0ULL) {
                AtomicAddU64(hit_smem ? &s_pool[base + cslot].u : &p.u64_a[gid], cnt);
            }
            break;
        }
        case TENZZA_AGG_OP_SUM_I128:
        case TENZZA_AGG_OP_AVG:
            if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 || ad.is_int_avg != 0u) {
                uint64_t lo = 0ULL, ext = 0ULL, cnt = 0ULL;
                int64_t hi = 0LL;
                if (has_val) {
                    const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                            : LoadNumericAsI128(ad.val_col, row);
                    lo = v.lo;
                    hi = v.hi;
                    ext = (hi < 0) ? ~0ULL : 0ULL;
                    cnt = 1ULL;
                }
                AggWarpPeerReduceSumI192(peer, lo, hi, ext, cnt);
                if (is_leader && cnt != 0ULL) {
                    uint64_t *lo_p = hit_smem ? &s_pool[base + cslot].u : &p.u64_a[gid];
                    uint64_t *hi_p = hit_smem ? &s_pool[base + total_slots + cslot].u : &p.u64_b[gid];
                    uint64_t *ex_p = hit_smem ? &s_pool[base + 2u * total_slots + cslot].u : &p.u64_c[gid];
                    uint64_t *cn_p = hit_smem ? &s_pool[base + 3u * total_slots + cslot].u : &p.u64_d[gid];
                    AtomicAddI128Checked(lo_p, hi_p, ex_p,
                                         tenzza::runtime::semantics::SignedI128{lo, hi});
                    const uint64_t sgn = (hi < 0) ? ~0ULL : 0ULL;
                    if (ext != sgn) AtomicAddU64(ex_p, ext - sgn);
                    if (ad.agg_op == TENZZA_AGG_OP_AVG) {
                        AtomicAddU64(cn_p, cnt);
                    } else if (*reinterpret_cast<const volatile uint64_t *>(cn_p) == 0ULL) {
                        AtomicAddU64(cn_p, 1ULL);
                    }
                }
                break;
            }
            [[fallthrough]];
        case TENZZA_AGG_OP_SUM_F64:
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP: {
            double dv = 0.0;
            uint64_t cnt = 0ULL;
            if (has_val) {
                dv = has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row);
                cnt = 1ULL;
            }
            AggWarpPeerReduceSumF64(peer, dv, cnt);
            if (is_leader && cnt != 0ULL) {
                double *dp = hit_smem ? &s_pool[base + cslot].d : &p.f64_a[gid];
                uint64_t *cp = hit_smem ? &s_pool[base + total_slots + cslot].u : &p.u64_b[gid];
                AtomicAddF64(dp, dv);
                if (ad.agg_op == TENZZA_AGG_OP_SUM_F64) {
                    if (*reinterpret_cast<const volatile uint64_t *>(cp) == 0ULL) AtomicAddU64(cp, 1ULL);
                } else {
                    AtomicAddU64(cp, cnt);
                }
            }
            break;
        }
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
            uint64_t ok = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
            uint64_t mm_tag = 0ULL;
            if (has_val) {
                ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                              : EncodeTotalOrderKey64(ad.val_col, row);
                mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTag(ad.val_col, row);
            }
            AggWarpPeerReduceMinMaxU64(peer, ok, mm_tag, is_min);
            if (is_leader && mm_tag != 0ULL) {
                uint64_t *vp = hit_smem ? &s_pool[base + cslot].u : &p.u64_a[gid];
                uint64_t *cp = hit_smem ? &s_pool[base + total_slots + cslot].u : &p.u64_b[gid];
                const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(vp);
                if (is_min) { if (ok < cur) AtomicMinU64(vp, ok); }
                else { if (ok > cur) AtomicMaxU64(vp, ok); }
                AtomicUpdateMinMaxTag(cp, mm_tag);
            }
            break;
        }
        default:
            break;
        }
    }
    return hit_smem;
}

[[maybe_unused]] static __device__ __noinline__ void SmemCombFlushToSoaNoSync(
    const GaggAggSet &aggs, const AggSoaSet &soa, const uint32_t *s_gid, const SmemWord64 *s_pool,
    const uint16_t *s_agg_off, uint32_t comb_slots, bool bypass_varchar_mm = false) {
    if (comb_slots == 0u) return;
    if (SmemCombIsReplicated(comb_slots)) {
        const uint32_t reps = SmemCombRepCount(comb_slots);
        const uint32_t stride = SmemCombRepStride(comb_slots);
        const uint32_t total_slots = reps * stride;
        for (uint32_t gid = threadIdx.x; gid < stride; gid += kBlockThreads) {
            for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                const GaggAggDesc &ad = aggs.aggs[a];
                if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) continue;
                const AggSoaPtrs &p = soa.ptrs[a];
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                switch (ad.agg_op) {
                case TENZZA_AGG_OP_COUNT_STAR:
                case TENZZA_AGG_OP_COUNT: {
                    uint64_t cnt = 0ULL;
                    for (uint32_t r = 0u; r < reps; ++r) cnt += s_pool[base + r * stride + gid].u;
                    if (cnt != 0ULL) AtomicAddU64(&p.u64_a[gid], cnt);
                    break;
                }
                case TENZZA_AGG_OP_SUM_I128:
                case TENZZA_AGG_OP_AVG:
                    if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 || ad.is_int_avg != 0u) {
                        uint64_t sum_lo = 0ULL, sum_hi = 0ULL, sum_ext = 0ULL, sum_cnt = 0ULL;
                        for (uint32_t r = 0u; r < reps; ++r) {
                            const uint32_t cslot = r * stride + gid;
                            const uint64_t rc = s_pool[base + 3u * total_slots + cslot].u;
                            if (rc == 0ULL) continue;
                            const uint64_t lo = s_pool[base + cslot].u;
                            const uint64_t hi = s_pool[base + total_slots + cslot].u;
                            const uint64_t ext = s_pool[base + 2u * total_slots + cslot].u;
                            const uint64_t nlo = sum_lo + lo;
                            const uint64_t c0 = (nlo < sum_lo) ? 1ULL : 0ULL;
                            const uint64_t nhi = sum_hi + hi;
                            uint64_t c1 = (nhi < sum_hi) ? 1ULL : 0ULL;
                            const uint64_t nhi2 = nhi + c0;
                            if (nhi2 < nhi) ++c1;
                            sum_lo = nlo;
                            sum_hi = nhi2;
                            sum_ext += ext + c1;
                            sum_cnt += rc;
                        }
                        if (sum_cnt != 0ULL) {
                            const tenzza::runtime::semantics::SignedI128 v{
                                sum_lo, static_cast<int64_t>(sum_hi)};
                            AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                            const uint64_t sign_ext =
                                (static_cast<int64_t>(sum_hi) < 0) ? ~0ULL : 0ULL;
                            if (sum_ext != sign_ext) {
                                AtomicAddU64(&p.u64_c[gid], sum_ext - sign_ext);
                            }
                            AtomicAddU64(&p.u64_d[gid], sum_cnt);
                        }
                        break;
                    }
                    [[fallthrough]];
                case TENZZA_AGG_OP_SUM_F64:
                case TENZZA_AGG_OP_VAR_SAMP:
                case TENZZA_AGG_OP_VAR_POP:
                case TENZZA_AGG_OP_STDDEV_SAMP:
                case TENZZA_AGG_OP_STDDEV_POP: {
                    double sum_d = 0.0;
                    uint64_t sum_cnt = 0ULL;
                    for (uint32_t r = 0u; r < reps; ++r) {
                        const uint32_t cslot = r * stride + gid;
                        const uint64_t rc = s_pool[base + total_slots + cslot].u;
                        if (rc != 0ULL) {
                            sum_d = (sum_cnt == 0ULL) ? s_pool[base + cslot].d
                                                      : (sum_d + s_pool[base + cslot].d);
                            sum_cnt += rc;
                        }
                    }
                    if (sum_cnt != 0ULL) {
                        AtomicAddF64(&p.f64_a[gid], sum_d);
                        AtomicAddU64(&p.u64_b[gid], sum_cnt);
                    }
                    break;
                }
                case TENZZA_AGG_OP_MIN:
                case TENZZA_AGG_OP_MAX:
                    if (IsVarcharMinMaxAgg(ad)) {
                        for (uint32_t r = 0u; r < reps; ++r) {
                            const uint32_t best =
                                static_cast<uint32_t>(s_pool[base + r * stride + gid].u);
                            if (best != kEmptyRowId) {
                                uint64_t best_p0 = 0ULL, best_p1 = 0ULL;
                                (void)ReadVarcharBe128PrefixAndValid(ad.val_col, best, best_p0,
                                                                     best_p1);
                                AtomicMinMaxVarcharRowId(
                                    &p.row_id[gid], p.u64_a ? &p.u64_a[gid] : nullptr,
                                    p.u64_b ? &p.u64_b[gid] : nullptr,
                                    p.u64_c ? &p.u64_c[gid] : nullptr,
                                    p.u64_d ? &p.u64_d[gid] : nullptr, best, best_p0, best_p1,
                                    ad.val_col, ad.agg_op == TENZZA_AGG_OP_MIN);
                            }
                        }
                    } else if (IsRowIdMinMaxCol(ad.val_col)) {
                        for (uint32_t r = 0u; r < reps; ++r) {
                            const uint32_t best =
                                static_cast<uint32_t>(s_pool[base + r * stride + gid].u);
                            if (best != kEmptyRowId) {
                                AtomicMinMaxRowId(&p.row_id[gid], best, ad.val_col,
                                                  ad.agg_op == TENZZA_AGG_OP_MIN);
                            }
                        }
                    } else {
                        const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
                        uint64_t best_ok = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
                        uint64_t best_tag = 0ULL;
                        for (uint32_t r = 0u; r < reps; ++r) {
                            const uint32_t cslot = r * stride + gid;
                            const uint64_t tag = s_pool[base + total_slots + cslot].u;
                            if (tag != 0ULL) {
                                const uint64_t ok = s_pool[base + cslot].u;
                                if (best_tag == 0ULL || (is_min ? (ok < best_ok) : (ok > best_ok))) {
                                    best_ok = ok;
                                }
                                if (tag > best_tag) best_tag = tag;
                            }
                        }
                        if (best_tag != 0ULL) {
                            if (is_min) AtomicMinU64(&p.u64_a[gid], best_ok);
                            else AtomicMaxU64(&p.u64_a[gid], best_ok);
                            AtomicUpdateMinMaxTag(&p.u64_b[gid], best_tag);
                        }
                    }
                    break;
                default:
                    break;
                }
            }
        }
        return;
    }
    for (uint32_t cslot = threadIdx.x; cslot < comb_slots; cslot += kBlockThreads) {
        const uint32_t gid = s_gid[cslot];
        if (gid == kInvalidGroupId) continue;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) {
                continue;
            }
            const AggSoaPtrs &p = soa.ptrs[a];
            const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
            switch (ad.agg_op) {
            case TENZZA_AGG_OP_COUNT_STAR:
            case TENZZA_AGG_OP_COUNT: {
                const uint64_t cnt = s_pool[base + cslot].u;
                if (cnt != 0ULL) AtomicAddU64(&p.u64_a[gid], cnt);
                break;
            }
            case TENZZA_AGG_OP_SUM_I128: {
                const uint64_t cnt = s_pool[base + 3u * comb_slots + cslot].u;
                if (cnt != 0ULL) {
                    const uint64_t lo = s_pool[base + cslot].u;
                    const uint64_t hi_u = s_pool[base + comb_slots + cslot].u;
                    const uint64_t ext = s_pool[base + 2u * comb_slots + cslot].u;
                    const tenzza::runtime::semantics::SignedI128 v{lo, static_cast<int64_t>(hi_u)};
                    AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                    const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                    if (ext != sign_ext) {
                        AtomicAddU64(&p.u64_c[gid], ext - sign_ext);
                    }
                    AtomicAddU64(&p.u64_d[gid], cnt);
                }
                break;
            }
            case TENZZA_AGG_OP_SUM_F64:
            case TENZZA_AGG_OP_VAR_SAMP:
            case TENZZA_AGG_OP_VAR_POP:
            case TENZZA_AGG_OP_STDDEV_SAMP:
            case TENZZA_AGG_OP_STDDEV_POP: {
                const uint64_t cnt = s_pool[base + comb_slots + cslot].u;
                if (cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[gid], s_pool[base + cslot].d);
                    AtomicAddU64(&p.u64_b[gid], cnt);
                }
                break;
            }
            case TENZZA_AGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const uint64_t cnt = s_pool[base + 3u * comb_slots + cslot].u;
                    if (cnt != 0ULL) {
                        const uint64_t lo = s_pool[base + cslot].u;
                        const uint64_t hi_u = s_pool[base + comb_slots + cslot].u;
                        const uint64_t ext = s_pool[base + 2u * comb_slots + cslot].u;
                        const tenzza::runtime::semantics::SignedI128 v{lo, static_cast<int64_t>(hi_u)};
                        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                        const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                        if (ext != sign_ext) {
                            AtomicAddU64(&p.u64_c[gid], ext - sign_ext);
                        }
                        AtomicAddU64(&p.u64_d[gid], cnt);
                    }
                } else {
                    const uint64_t cnt = s_pool[base + comb_slots + cslot].u;
                    if (cnt != 0ULL) {
                        AtomicAddF64(&p.f64_a[gid], s_pool[base + cslot].d);
                        AtomicAddU64(&p.u64_b[gid], cnt);
                    }
                }
                break;
            case TENZZA_AGG_OP_MIN:
            case TENZZA_AGG_OP_MAX:
                if (IsVarcharMinMaxAgg(ad)) {
                    const uint32_t best = static_cast<uint32_t>(s_pool[base + cslot].u);
                    if (best != kEmptyRowId) {
                        uint64_t best_p0 = 0ULL;
                        uint64_t best_p1 = 0ULL;
                        (void)ReadVarcharBe128PrefixAndValid(ad.val_col, best, best_p0, best_p1);
                        AtomicMinMaxVarcharRowId(&p.row_id[gid],
                                                 p.u64_a ? &p.u64_a[gid] : nullptr,
                                                 p.u64_b ? &p.u64_b[gid] : nullptr,
                                                 p.u64_c ? &p.u64_c[gid] : nullptr,
                                                 p.u64_d ? &p.u64_d[gid] : nullptr, best, best_p0,
                                                 best_p1, ad.val_col,
                                                 ad.agg_op == TENZZA_AGG_OP_MIN);
                    }
                } else if (IsRowIdMinMaxCol(ad.val_col)) {
                    const uint32_t best = static_cast<uint32_t>(s_pool[base + cslot].u);
                    if (best != kEmptyRowId) {
                        AtomicMinMaxRowId(&p.row_id[gid], best, ad.val_col,
                                          ad.agg_op == TENZZA_AGG_OP_MIN);
                    }
                } else {
                    const uint64_t cnt = s_pool[base + comb_slots + cslot].u;
                    if (cnt != 0ULL) {
                        const uint64_t ok = s_pool[base + cslot].u;
                        if (ad.agg_op == TENZZA_AGG_OP_MIN) AtomicMinU64(&p.u64_a[gid], ok);
                        else AtomicMaxU64(&p.u64_a[gid], ok);
                        AtomicUpdateMinMaxTag(&p.u64_b[gid], cnt);
                    }
                }
                break;
            default:
                break;
            }
        }
    }
}

__device__ inline void SmemCombFlushToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                          const uint32_t *s_gid, const SmemWord64 *s_pool,
                                          const uint16_t *s_agg_off, uint32_t comb_slots,
                                          bool bypass_varchar_mm = false) {
    if (comb_slots == 0u) return;
    __syncthreads();
    SmemCombFlushToSoaNoSync(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, bypass_varchar_mm);
}

// Lock-free 64-slot block SMEM counter combiner for fused COUNT(*) insert kernels.
__device__ inline void FusedCountCombInit(uint32_t *s_slot, uint64_t *s_cnt) {
    if (threadIdx.x < kFusedCountCombSlots) {
        s_slot[threadIdx.x] = kEmptyRowId;
        s_cnt[threadIdx.x] = 0ULL;
    }
    __syncthreads();
}

__device__ inline void FusedCountCombAdd(uint32_t *s_slot, uint64_t *s_cnt, uint64_t *d_slot_cnt,
                                         uint32_t slot, uint64_t delta) {
    const AggWarpMask am = AggWarpActiveMask();
    const AggWarpMask peer = AggWarpMatchAnyU32(am, slot);
    const uint64_t sum_delta = AggWarpPeerReduceSumU64(peer, delta);
    if (!AggWarpPeerIsLeader(peer) || sum_delta == 0ULL) return;
    constexpr uint32_t kSubSlots = kFusedCountCombSlots / 4u;
    const uint32_t sub_base = (threadIdx.x >> 6u) * kSubSlots;
    uint32_t off = (slot ^ (slot >> 4u)) & (kSubSlots - 1u);
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t cs = sub_base + off;
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
        if (cur == slot) {
            AtomicAddU64(&s_cnt[cs], sum_delta);
            return;
        }
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
            if (prev == kEmptyRowId || prev == slot) {
                AtomicAddU64(&s_cnt[cs], sum_delta);
                return;
            }
        }
        off = (off + 1u) & (kSubSlots - 1u);
    }
    AtomicAddU64(&d_slot_cnt[slot], sum_delta);
}

__device__ inline void FusedCountCombFlush(const uint32_t *s_slot, const uint64_t *s_cnt,
                                           uint64_t *d_slot_cnt, const uint32_t *d_need_grow) {
    __syncthreads();
    if (threadIdx.x < kFusedCountCombSlots &&
        *reinterpret_cast<const volatile uint32_t *>(d_need_grow) == 0u) {
        const uint32_t sl = s_slot[threadIdx.x];
        const uint64_t c = s_cnt[threadIdx.x];
        if (sl != kEmptyRowId && c != 0ULL) {
            AtomicAddU64(&d_slot_cnt[sl], c);
        }
    }
}

// ---------------------------------------------------------------------------
// 1-Entry Register Coalescer & 64-Slot Direct-Mapped SMEM Combiner for
// High-Group Direct Accumulation & Single-Pass Fused Insert + Multi-Agg
// ---------------------------------------------------------------------------

struct RegCoalPlan {
    uint16_t cstar_mask = 0u;   // unfiltered COUNT(*) aggregate bitmask
    uint16_t direct_mask = 0u;  // remaining non-distinct, non-varchar-mm aggregate bitmask
    uint8_t coal_idx[2] = {0xFFu, 0xFFu};
    uint8_t num_coal = 0u;
    uint8_t has_varchar_mm = 0u;
    int8_t first_vn_mm_agg = -1;
};

struct RegCoalSlot {
    SmemWord64 a{0ULL}; // sum_i128.lo / sum_f64
    int64_t hi = 0LL;   // sum_i128.hi
    uint64_t cnt = 0ULL;
};

__device__ inline RegCoalPlan MakeRegCoalPlan(const GaggAggSet &aggs, uint8_t max_coal = 2u,
                                              uint32_t skip_mask = 0u) {
    RegCoalPlan p{};
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if ((skip_mask & (1u << a)) != 0u) continue;
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        if (IsVarcharMinMaxAgg(ad)) {
            p.has_varchar_mm = 1u;
            if (p.first_vn_mm_agg < 0 && ad.val_col.is_flex_varchar == 1u) {
                p.first_vn_mm_agg = static_cast<int8_t>(a);
            }
            continue;
        }
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR && ad.has_filter == 0u) {
            p.cstar_mask |= static_cast<uint16_t>(1u << a);
            continue;
        }
        const bool can_coal =
            (ad.has_filter == 0u) && (p.num_coal < max_coal) &&
            ((ad.agg_op == TENZZA_AGG_OP_COUNT &&
              (ad.val_col.is_flex_varchar == 0u || ad.val_transform != TENZZA_AGG_VAL_IDENTITY)) ||
             (ad.agg_op == TENZZA_AGG_OP_SUM_I128 && ad.val_col.dtype != TENZZA_DTYPE_I128) ||
             (ad.agg_op == TENZZA_AGG_OP_SUM_F64) ||
             (ad.agg_op == TENZZA_AGG_OP_AVG && ad.val_col.dtype != TENZZA_DTYPE_I128) ||
             IsVarOrStdOp(ad.agg_op));
        if (can_coal) {
            p.coal_idx[p.num_coal++] = static_cast<uint8_t>(a);
        } else {
            p.direct_mask |= static_cast<uint16_t>(1u << a);
        }
    }
    return p;
}

// kValXformMode: 0 = no val_transform (100% fixed leaf), 1 = leaf all-LocalDict/flat val_transform
// (0 __noinline__ calls), 2 = general val_transform with FSST/RAW/VDict fallback.
template <int kValXformMode = 0>
__device__ inline void RegCoalAccumSlot(const GaggAggDesc &ad, RegCoalSlot &st, uint32_t row,
                                        uint32_t *seg_hint = nullptr) {
    if constexpr (kValXformMode != 0) {
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            uint32_t local_seg = (seg_hint != nullptr) ? *seg_hint : 0xFFFFFFFFu;
            const int64_t vlen = (kValXformMode == 1)
                                     ? LoadVarcharTransformedLenLeafDev(ad.val_col, row, local_seg)
                                     : LoadVarcharTransformedLenDevWithHint(ad.val_col, row, local_seg);
            if (seg_hint != nullptr) *seg_hint = local_seg;
            if (vlen < 0LL) return;
            if (ad.agg_op == TENZZA_AGG_OP_COUNT) {
                ++st.cnt;
            } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                       (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
                const uint64_t vlo = static_cast<uint64_t>(vlen);
                const uint64_t nlo = st.a.u + vlo;
                const uint64_t carry = (nlo < st.a.u) ? 1ULL : 0ULL;
                st.a.u = nlo;
                st.hi = static_cast<int64_t>(static_cast<uint64_t>(st.hi) + carry);
                ++st.cnt;
            } else {
                const double x = static_cast<double>(vlen);
                st.a.d = (st.cnt == 0ULL) ? x : (st.a.d + x);
                ++st.cnt;
            }
            return;
        }
    }
    if (!ColRowValidFixed(ad.val_col, row)) return;
    if (ad.agg_op == TENZZA_AGG_OP_COUNT) {
        ++st.cnt;
    } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
               (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
        const auto v = LoadNumericAsI128Fixed(ad.val_col, row);
        const uint64_t nlo = st.a.u + v.lo;
        const uint64_t carry = (nlo < st.a.u) ? 1ULL : 0ULL;
        st.a.u = nlo;
        st.hi = static_cast<int64_t>(static_cast<uint64_t>(st.hi) +
                                     static_cast<uint64_t>(v.hi) + carry);
        ++st.cnt;
    } else {
        const double x = LoadNumericAsDoubleFixed(ad.val_col, row);
        st.a.d = (st.cnt == 0ULL) ? x : (st.a.d + x);
        ++st.cnt;
    }
}

__device__ inline void RegCoalFlushSlotToSoa(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                             uint32_t dst_idx, RegCoalSlot &st) {
    if (st.cnt == 0ULL) return;
    if (ad.agg_op == TENZZA_AGG_OP_COUNT) {
        AtomicAddU64(&p.u64_a[dst_idx], st.cnt);
    } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
               (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
        AtomicAddI128Checked(&p.u64_a[dst_idx], &p.u64_b[dst_idx], &p.u64_c[dst_idx],
                             tenzza::runtime::semantics::SignedI128{st.a.u, st.hi});
        if (ad.agg_op == TENZZA_AGG_OP_SUM_I128) {
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[dst_idx]) == 0ULL) {
                AtomicAddU64(&p.u64_d[dst_idx], 1ULL);
            }
        } else {
            AtomicAddU64(&p.u64_d[dst_idx], st.cnt);
        }
    } else {
        AtomicAddF64(&p.f64_a[dst_idx], st.a.d);
        if (ad.agg_op == TENZZA_AGG_OP_SUM_F64) {
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[dst_idx]) == 0ULL) {
                AtomicAddU64(&p.u64_b[dst_idx], 1ULL);
            }
        } else {
            AtomicAddU64(&p.u64_b[dst_idx], st.cnt);
        }
    }
    st.a.u = 0ULL;
    st.hi = 0LL;
    st.cnt = 0ULL;
}

__device__ inline void RegCoalFlushToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                         const RegCoalPlan &rp, uint32_t dst_idx,
                                         uint64_t &cstar_run, RegCoalSlot &s0, RegCoalSlot &s1) {
    if (cstar_run != 0ULL) {
        uint32_t m = rp.cstar_mask;
        while (m != 0u) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            AtomicAddU64(&soa.ptrs[a].u64_a[dst_idx], cstar_run);
            m &= (m - 1u);
        }
        cstar_run = 0ULL;
    }
    if (rp.num_coal >= 1u) {
        const uint32_t a0 = rp.coal_idx[0];
        RegCoalFlushSlotToSoa(aggs.aggs[a0], soa.ptrs[a0], dst_idx, s0);
    }
    if (rp.num_coal >= 2u) {
        const uint32_t a1 = rp.coal_idx[1];
        RegCoalFlushSlotToSoa(aggs.aggs[a1], soa.ptrs[a1], dst_idx, s1);
    }
}

__device__ inline void AccumulateVarcharMmWithCursor(const GaggAggSet &aggs, const AggSoaSet &soa,
                                                     int32_t first_vn_mm_agg, uint32_t dst_idx,
                                                     uint32_t r, VNativePrefCursor &vn_pref_cur) {
    // Fast-reject against the L2-resident 16B prefix bound BEFORE capturing __activemask() so
    // 99.9%+ of rows skip all warp collectives completely, while surviving lanes capture a fresh
    // converged __activemask() immediately before __match_any_sync (100% Volta+/Ada ITS safe).
    const AggWarpMask my_bit = 1ULL << AggWarpLaneId();
    bool first_vn_loaded = false;
    bool first_vn_ok = false;
    uint64_t first_vn_p0 = 0ULL;
    uint64_t first_vn_p1 = 0ULL;
    const GaggFlexVarcharRef *first_vn_flex =
        (first_vn_mm_agg >= 0) ? aggs.aggs[first_vn_mm_agg].val_col.d_flex : nullptr;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (!IsVarcharMinMaxAgg(ad)) continue;
        const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
        const AggSoaPtrs &ap = soa.ptrs[a];
        const bool pass_filt = (ad.has_filter == 0u || RowIsValid(ad.filter_bits, r));
        uint64_t p0 = 0ULL;
        uint64_t p1 = 0ULL;
        bool ok = false;
        if (pass_filt) {
            if (first_vn_mm_agg >= 0 && ad.val_col.is_flex_varchar == 1u &&
                ad.val_col.d_flex == first_vn_flex) {
                if (!first_vn_loaded) {
                    first_vn_ok = ReadVarcharBe128PrefixWithCursor(ad.val_col, r, vn_pref_cur,
                                                                   first_vn_p0, first_vn_p1);
                    first_vn_loaded = true;
                }
                ok = first_vn_ok;
                p0 = first_vn_p0;
                p1 = first_vn_p1;
            } else {
                ok = ReadVarcharBe128PrefixAndValid(ad.val_col, r, p0, p1);
            }
        }
        if (ok) {
            if (ap.u64_a != nullptr) {
                const uint64_t cur_p0 =
                    *reinterpret_cast<const volatile uint64_t *>(&ap.u64_a[dst_idx]);
                if (is_min ? (p0 > cur_p0) : (p0 < cur_p0)) ok = false;
            }
            if (ok) {
                bool snap_valid = false;
                uint64_t sp0 = 0ULL, sp1 = 0ULL;
                if (VarcharFastRejectBySnap128(
                        ap.u64_c ? &ap.u64_c[dst_idx] : nullptr,
                        ap.u64_b ? &ap.u64_b[dst_idx] : nullptr,
                        ap.u64_d ? &ap.u64_d[dst_idx] : nullptr, p0, p1, is_min, snap_valid, sp0,
                        sp1)) {
                    ok = false;
                }
            }
        }
        if (ok) {
            const AggWarpMask cand_mask = AggWarpActiveMask();
            bool emit = true;
            if (cand_mask != my_bit) {
                const AggWarpMask peer =
                    AggWarpMatchAnyU32(cand_mask, dst_idx) & AggWarpMatchAnyU32(cand_mask, a);
                if (peer != my_bit) {
                    const int leader = static_cast<int>(AggWarpFirstLane(peer));
                    uint64_t bp0 = p0;
                    uint64_t btag = 1ULL;
                    AggWarpPeerReduceMinMaxU64(peer, bp0, btag, is_min);
                    const uint64_t win_p0 = AggWarpShflU64(peer, bp0, leader);
                    const bool cand_p0 = (p0 == win_p0);
                    uint64_t bp1 = cand_p0 ? p1 : (is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL);
                    uint64_t btag1 = cand_p0 ? 1ULL : 0ULL;
                    AggWarpPeerReduceMinMaxU64(peer, bp1, btag1, is_min);
                    const uint64_t win_p1 = AggWarpShflU64(peer, bp1, leader);
                    emit = cand_p0 && (p1 == win_p1);
                }
            }
            if (emit) {
                AtomicMinMaxVarcharRowId(&ap.row_id[dst_idx],
                                         ap.u64_a ? &ap.u64_a[dst_idx] : nullptr,
                                         ap.u64_b ? &ap.u64_b[dst_idx] : nullptr,
                                         ap.u64_c ? &ap.u64_c[dst_idx] : nullptr,
                                         ap.u64_d ? &ap.u64_d[dst_idx] : nullptr, r, p0, p1,
                                         ad.val_col, is_min);
            }
        }
    }
}

// Single source-of-truth predicate for aggregates bypassed directly to global SoA
// (zero SMEM words allocated in Setup, bypassed in DirectMask, skipped in FlushToSoa).
__host__ __device__ inline bool FusedMultiCombBypassAgg(const GaggAggDesc &ad) {
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) return true;
    if (IsVarcharMinMaxAgg(ad)) return true;
    if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) return true;
    if (ad.agg_op != TENZZA_AGG_OP_COUNT_STAR && ad.val_col.is_flex_varchar == 1u &&
        ad.val_transform == TENZZA_AGG_VAL_IDENTITY) {
        return true;
    }
    return false;
}

// 4-step open-addressed SMEM combiner for fused Insert + Multi-Agg (kCombSlots = 32..256,
// zero barriers in the row loop, wave32/wave64 safe).
template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline uint32_t FusedMultiCombSetupDyn(const GaggAggSet &aggs, uint32_t *s_slot,
                                                  SmemWord64 *s_pool, uint32_t pool_words,
                                                  uint16_t *s_agg_off) {
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    bool has_min_fixed = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (tid == 0u) s_agg_off[a] = static_cast<uint16_t>(words_per_slot);
        const GaggAggDesc &ad = aggs.aggs[a];
        const uint32_t w = FusedMultiCombBypassAgg(ad)
                               ? 0u
                               : AggCombWordsPerSlot(ad, /*bypass_varchar_mm=*/true);
        words_per_slot += w;
        if (w > 0u && ad.agg_op == TENZZA_AGG_OP_MIN) {
            has_min_fixed = true;
        }
    }
    if (words_per_slot == 0u || (words_per_slot * kCombSlots) > pool_words) {
        __syncthreads();
        return 0u;
    }
    const uint32_t total_words = kCombSlots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
    for (uint32_t cs = tid; cs < kCombSlots; cs += kBlockThreads) s_slot[cs] = kEmptyRowId;
    __syncthreads();
    if (has_min_fixed) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (!FusedMultiCombBypassAgg(ad) && ad.agg_op == TENZZA_AGG_OP_MIN) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                for (uint32_t cs = tid; cs < kCombSlots; cs += kBlockThreads) {
                    s_pool[base + cs].u = 0xFFFFFFFFFFFFFFFFULL;
                }
            }
        }
        __syncthreads();
    }
    return words_per_slot;
}

template <uint32_t kCombSlots = kFusedMultiCombSlots, uint32_t kPoolWords = kAggCombPoolWords>
__device__ inline uint32_t FusedMultiCombSetup(const GaggAggSet &aggs, uint32_t *s_slot,
                                               SmemWord64 *s_pool, uint16_t *s_agg_off) {
    return FusedMultiCombSetupDyn<kCombSlots>(aggs, s_slot, s_pool, kPoolWords, s_agg_off);
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline uint32_t FusedMultiCombLookup(uint32_t *s_slot, uint32_t slot) {
    // 512-slot combiners keep all 512 distinct slots to avoid L2 spill on medium-NDV workloads;
    // 64-256-slot tables use 4x sub-replicas to absorb heavy-hitter skew with zero contention.
    constexpr uint32_t kRawReps =
        (kCombSlots >= 512u) ? 1u : ((kCombSlots >= 64u) ? 4u : ((kCombSlots >= 32u) ? 2u : 1u));
    constexpr uint32_t kReps = (kRawReps > kAggCombMaxWaveReps) ? kAggCombMaxWaveReps : kRawReps;
    constexpr uint32_t kSubSlots = kCombSlots / kReps;
    constexpr uint32_t kShift =
        (kSubSlots >= 512u) ? 9u
                            : ((kSubSlots >= 256u) ? 8u
                                                   : ((kSubSlots >= 128u) ? 7u
                                                                          : ((kSubSlots >= 64u) ? 6u
                                                                                                : ((kSubSlots >= 32u) ? 5u : 4u))));
    const uint32_t sub_base = (kReps > 1u) ? (AggCombSubRepId(kReps) * kSubSlots) : 0u;
    uint32_t off = (slot ^ (slot >> kShift)) & (kSubSlots - 1u);
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t cs = sub_base + off;
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
        if (cur == slot) return cs;
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
            if (prev == kEmptyRowId || prev == slot) return cs;
        }
        off = (off + 1u) & (kSubSlots - 1u);
    }
    return kCombSlots;
}

__device__ inline void RegCoalFlushSlotToSmemDyn(const GaggAggDesc &ad, SmemWord64 *s_pool,
                                                 uint16_t agg_off, uint32_t total_slots,
                                                 uint32_t cs, RegCoalSlot &st) {
    if (st.cnt == 0ULL) return;
    const uint32_t base = static_cast<uint32_t>(agg_off) * total_slots;
    if (ad.agg_op == TENZZA_AGG_OP_COUNT) {
        AtomicAddU64(&s_pool[base + cs].u, st.cnt);
    } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
               (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
        AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + total_slots + cs].u,
                             &s_pool[base + 2u * total_slots + cs].u,
                             tenzza::runtime::semantics::SignedI128{st.a.u, st.hi});
        if (ad.agg_op == TENZZA_AGG_OP_SUM_I128) {
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * total_slots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * total_slots + cs].u, 1ULL);
            }
        } else {
            AtomicAddU64(&s_pool[base + 3u * total_slots + cs].u, st.cnt);
        }
    } else {
        AtomicAddF64(&s_pool[base + cs].d, st.a.d);
        if (ad.agg_op == TENZZA_AGG_OP_SUM_F64) {
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + total_slots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + total_slots + cs].u, 1ULL);
            }
        } else {
            AtomicAddU64(&s_pool[base + total_slots + cs].u, st.cnt);
        }
    }
    st.a.u = 0ULL;
    st.hi = 0LL;
    st.cnt = 0ULL;
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void RegCoalFlushSlotToSmem(const GaggAggDesc &ad, SmemWord64 *s_pool,
                                              uint16_t agg_off, uint32_t cs, RegCoalSlot &st) {
    RegCoalFlushSlotToSmemDyn(ad, s_pool, agg_off, kCombSlots, cs, st);
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombFlushRegSingle(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const RegCoalPlan &rp, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, bool comb_on, uint32_t slot, uint64_t &cstar_run,
    RegCoalSlot &s0) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL) return;
    const uint32_t cs = comb_on ? FusedMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    if (cs < kCombSlots) {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            RegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a0], s_pool, s_agg_off[a0], cs, s0);
        }
    } else {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                AtomicAddU64(&slot_soa.ptrs[a].u64_a[slot], cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            RegCoalFlushSlotToSoa(aggs.aggs[a0], slot_soa.ptrs[a0], slot, s0);
        }
    }
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombFlushReg(const GaggAggSet &aggs, const AggSoaSet &slot_soa,
                                              const RegCoalPlan &rp, uint32_t *s_slot,
                                              SmemWord64 *s_pool, const uint16_t *s_agg_off,
                                              bool comb_on, uint32_t slot, uint64_t &cstar_run,
                                              RegCoalSlot &s0, RegCoalSlot &s1) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL && s1.cnt == 0ULL) return;
    const uint32_t cs = comb_on ? FusedMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    if (cs < kCombSlots) {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            RegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a0], s_pool, s_agg_off[a0], cs, s0);
        }
        if (rp.num_coal >= 2u) {
            const uint32_t a1 = rp.coal_idx[1];
            RegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a1], s_pool, s_agg_off[a1], cs, s1);
        }
    } else {
        RegCoalFlushToSoa(aggs, slot_soa, rp, slot, cstar_run, s0, s1);
    }
}

// Inline fixed-agg direct accumulator with warp-level peer pre-dedup and replicated SMEM combiner.
template <int kValXformMode = 0, uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombAccumDirectMask(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, uint16_t direct_mask, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, bool comb_on, uint32_t slot, uint32_t row,
    uint32_t *seg_hint = nullptr) {
    const AggWarpMask am = AggWarpActiveMask();
    const AggWarpMask peer = AggWarpMatchAnyU32(am, slot);
    const bool is_leader = AggWarpPeerIsLeader(peer);
    const uint32_t cs =
        (is_leader && comb_on) ? FusedMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    const bool hit = (cs < kCombSlots);
    uint32_t m = direct_mask;
    while (m != 0u) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const GaggAggDesc &ad = aggs.aggs[a];
        if (FusedMultiCombBypassAgg(ad)) {
            if (ad.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT && !IsVarcharMinMaxAgg(ad)) {
                AtomicAccumulateSingleAggToSoa(ad, slot_soa.ptrs[a], slot, row);
            }
            continue;
        }
        const bool pass_filt = (ad.has_filter == 0u || RowIsValid(ad.filter_bits, row));
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const uint32_t base = hit ? (static_cast<uint32_t>(s_agg_off[a]) * kCombSlots) : 0u;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            const uint64_t cnt = AggWarpPeerReduceSumU64(peer, pass_filt ? 1ULL : 0ULL);
            if (is_leader && cnt != 0ULL) {
                AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], cnt);
            }
            continue;
        }
        bool has_val = pass_filt;
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if (has_val) {
            if constexpr (kValXformMode != 0) {
                if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                    uint32_t local_seg = (seg_hint != nullptr) ? *seg_hint : 0xFFFFFFFFu;
                    vlen = (kValXformMode == 1)
                               ? LoadVarcharTransformedLenLeafDev(ad.val_col, row, local_seg)
                               : LoadVarcharTransformedLenDevWithHint(ad.val_col, row, local_seg);
                    if (seg_hint != nullptr) *seg_hint = local_seg;
                    if (vlen < 0LL) has_val = false;
                    else has_vlen = true;
                }
            }
            if (has_val && !has_vlen && !ColRowValidFixed(ad.val_col, row)) has_val = false;
        }
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT: {
            const uint64_t cnt = AggWarpPeerReduceSumU64(peer, has_val ? 1ULL : 0ULL);
            if (is_leader && cnt != 0ULL) {
                AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], cnt);
            }
            break;
        }
        case TENZZA_AGG_OP_SUM_I128:
        case TENZZA_AGG_OP_AVG:
            if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 || ad.is_int_avg != 0u) {
                uint64_t lo = 0ULL, ext = 0ULL, cnt = 0ULL;
                int64_t hi = 0LL;
                if (has_val) {
                    const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                            : LoadNumericAsI128Fixed(ad.val_col, row);
                    lo = v.lo; hi = v.hi; ext = (hi < 0) ? ~0ULL : 0ULL; cnt = 1ULL;
                }
                AggWarpPeerReduceSumI192(peer, lo, hi, ext, cnt);
                if (is_leader && cnt != 0ULL) {
                    uint64_t *lo_p = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
                    uint64_t *hi_p = hit ? &s_pool[base + kCombSlots + cs].u : &p.u64_b[slot];
                    uint64_t *ex_p = hit ? &s_pool[base + 2u * kCombSlots + cs].u : &p.u64_c[slot];
                    uint64_t *cn_p = hit ? &s_pool[base + 3u * kCombSlots + cs].u : &p.u64_d[slot];
                    AtomicAddI128Checked(lo_p, hi_p, ex_p,
                                         tenzza::runtime::semantics::SignedI128{lo, hi});
                    const uint64_t sgn = (hi < 0) ? ~0ULL : 0ULL;
                    if (ext != sgn) AtomicAddU64(ex_p, ext - sgn);
                    if (ad.agg_op == TENZZA_AGG_OP_AVG) {
                        AtomicAddU64(cn_p, cnt);
                    } else if (*reinterpret_cast<const volatile uint64_t *>(cn_p) == 0ULL) {
                        AtomicAddU64(cn_p, 1ULL);
                    }
                }
                break;
            }
            [[fallthrough]];
        case TENZZA_AGG_OP_SUM_F64:
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP: {
            double x = 0.0;
            uint64_t cnt = 0ULL;
            if (has_val) {
                x = has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
                cnt = 1ULL;
            }
            AggWarpPeerReduceSumF64(peer, x, cnt);
            if (is_leader && cnt != 0ULL) {
                double *dp = hit ? &s_pool[base + cs].d : &p.f64_a[slot];
                uint64_t *cp = hit ? &s_pool[base + kCombSlots + cs].u : &p.u64_b[slot];
                AtomicAddF64(dp, x);
                if (ad.agg_op == TENZZA_AGG_OP_SUM_F64) {
                    if (*reinterpret_cast<const volatile uint64_t *>(cp) == 0ULL) AtomicAddU64(cp, 1ULL);
                } else {
                    AtomicAddU64(cp, cnt);
                }
            }
            break;
        }
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
            uint64_t ok = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
            uint64_t mm_tag = 0ULL;
            if (has_val) {
                ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                              : EncodeTotalOrderKey64Fixed(ad.val_col, row);
                mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTagFixed(ad.val_col, row);
            }
            AggWarpPeerReduceMinMaxU64(peer, ok, mm_tag, is_min);
            if (is_leader && mm_tag != 0ULL) {
                uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
                uint64_t *cnt_ptr = hit ? &s_pool[base + kCombSlots + cs].u : &p.u64_b[slot];
                const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
                if (is_min) { if (ok < cur) AtomicMinU64(val_ptr, ok); }
                else { if (ok > cur) AtomicMaxU64(val_ptr, ok); }
                AtomicUpdateMinMaxTag(cnt_ptr, mm_tag);
            }
            break;
        }
        default:
            break;
        }
    }
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombAccumInlineScalar(
    const GaggAggDesc &ad, const AggSoaPtrs &p, uint8_t dtype, uint64_t raw, uint32_t cs,
    SmemWord64 *s_pool, uint16_t agg_off, uint32_t slot, uint64_t row = 0ULL) {
    const bool hit = (cs < kCombSlots);
    const uint32_t base = hit ? (static_cast<uint32_t>(agg_off) * kCombSlots) : 0u;
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT:
        AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
        break;
    case TENZZA_AGG_OP_SUM_I128: {
        const auto v = tenzza::expr::inlined::InlineScalarToI128(dtype, raw);
        if (hit) {
            AtomicAddI128Checked(&s_pool[base + cs].u,
                                 &s_pool[base + kCombSlots + cs].u,
                                 &s_pool[base + 2u * kCombSlots + cs].u, v);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * kCombSlots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) {
                AtomicAddU64(&p.u64_d[slot], 1ULL);
            }
        }
        break;
    }
    case TENZZA_AGG_OP_SUM_F64: {
        const double x = tenzza::expr::inlined::InlineScalarToDouble(dtype, raw);
        if (hit) {
            AtomicAddF64(&s_pool[base + cs].d, x);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + kCombSlots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddF64(&p.f64_a[slot], x);
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) {
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
        }
        break;
    }
    case TENZZA_AGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = tenzza::expr::inlined::InlineScalarToI128(dtype, raw);
            if (hit) {
                AtomicAddI128Checked(&s_pool[base + cs].u,
                                     &s_pool[base + kCombSlots + cs].u,
                                     &s_pool[base + 2u * kCombSlots + cs].u, v);
                AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, 1ULL);
            } else {
                AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                AtomicAddU64(&p.u64_d[slot], 1ULL);
            }
        } else {
            const double x = tenzza::expr::inlined::InlineScalarToDouble(dtype, raw);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
        }
        break;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX: {
        const uint64_t ok = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dtype, raw);
        const uint64_t mm_tag = EncodeInlineScalarMinMaxTag(dtype, raw, row);
        uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
        uint64_t *cnt_ptr =
            hit ? &s_pool[base + kCombSlots + cs].u : &p.u64_b[slot];
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
        if (ad.agg_op == TENZZA_AGG_OP_MIN) {
            if (ok < cur) AtomicMinU64(val_ptr, ok);
        } else {
            if (ok > cur) AtomicMaxU64(val_ptr, ok);
        }
        AtomicUpdateMinMaxTag(cnt_ptr, mm_tag);
        break;
    }
    default:
        break;
    }
}

__device__ inline void AccumulateInlineScalarToPartial(const GaggAggDesc &ad, uint8_t dtype,
                                                       uint64_t raw, GaggPartialAggState &acc,
                                                       uint32_t *d_overflow, uint64_t row = 0ULL) {
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT:
        acc.u0 += 1ULL;
        break;
    case TENZZA_AGG_OP_SUM_I128: {
        const auto v = tenzza::expr::inlined::InlineScalarToI128(dtype, raw);
        tenzza::runtime::semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
        tenzza::runtime::semantics::SignedI128 next{};
        if (!tenzza::runtime::semantics::CheckedAddI128(cur, v, next)) atomicOr(d_overflow, 1u);
        acc.u0 = next.lo;
        acc.u1 = static_cast<uint64_t>(next.hi);
        acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        acc.u3 += 1ULL;
        break;
    }
    case TENZZA_AGG_OP_SUM_F64: {
        const double x = tenzza::expr::inlined::InlineScalarToDouble(dtype, raw);
        acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        acc.u3 += 1ULL;
        break;
    }
    case TENZZA_AGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = tenzza::expr::inlined::InlineScalarToI128(dtype, raw);
            tenzza::runtime::semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
            tenzza::runtime::semantics::SignedI128 next{};
            (void)tenzza::runtime::semantics::CheckedAddI128(cur, v, next);
            acc.u0 = next.lo;
            acc.u1 = static_cast<uint64_t>(next.hi);
            acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        } else {
            const double x = tenzza::expr::inlined::InlineScalarToDouble(dtype, raw);
            acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        }
        acc.u3 += 1ULL;
        break;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
        const uint64_t ok = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dtype, raw);
        const uint64_t mm_tag = EncodeInlineScalarMinMaxTag(dtype, raw, row);
        if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
        if (mm_tag > acc.u3) acc.u3 = mm_tag;
        break;
    }
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP: {
        WelfordState wf{acc.u3, acc.d0, acc.d1};
        WelfordAdd(wf, tenzza::expr::inlined::InlineScalarToDouble(dtype, raw));
        acc.u3 = wf.count;
        acc.d0 = wf.mean;
        acc.d1 = wf.m2;
        break;
    }
    default:
        break;
    }
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombFlushToSoa(const GaggAggSet &aggs, const AggSoaSet &slot_soa,
                                                const uint32_t *s_slot, const SmemWord64 *s_pool,
                                                const uint16_t *s_agg_off, bool comb_on,
                                                const uint32_t *d_need_grow) {
    if (!comb_on) return;
    __syncthreads();
    if (d_need_grow != nullptr &&
        *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
        return;
    }
    for (uint32_t cs = threadIdx.x; cs < kCombSlots; cs += kBlockThreads) {
        const uint32_t sl = s_slot[cs];
        if (sl == kEmptyRowId) continue;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (FusedMultiCombBypassAgg(ad)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT: {
            const uint64_t cnt = s_pool[base + cs].u;
            if (cnt != 0ULL) AtomicAddU64(&p.u64_a[sl], cnt);
            break;
        }
        case TENZZA_AGG_OP_SUM_I128: {
            const uint64_t cnt = s_pool[base + 3u * kCombSlots + cs].u;
            if (cnt != 0ULL) {
                const uint64_t lo = s_pool[base + cs].u;
                const uint64_t hi_u = s_pool[base + kCombSlots + cs].u;
                const uint64_t ext = s_pool[base + 2u * kCombSlots + cs].u;
                AtomicAddI128Checked(&p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                                     tenzza::runtime::semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                AtomicAddU64(&p.u64_d[sl], cnt);
            }
            break;
        }
        case TENZZA_AGG_OP_SUM_F64:
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP: {
            const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
            if (cnt != 0ULL) {
                AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                AtomicAddU64(&p.u64_b[sl], cnt);
            }
            break;
        }
        case TENZZA_AGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const uint64_t cnt = s_pool[base + 3u * kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    const uint64_t lo = s_pool[base + cs].u;
                    const uint64_t hi_u = s_pool[base + kCombSlots + cs].u;
                    const uint64_t ext = s_pool[base + 2u * kCombSlots + cs].u;
                    AtomicAddI128Checked(
                        &p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                        tenzza::runtime::semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                    const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                    if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                    AtomicAddU64(&p.u64_d[sl], cnt);
                }
            } else {
                const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                    AtomicAddU64(&p.u64_b[sl], cnt);
                }
            }
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
            if (cnt != 0ULL) {
                const uint64_t ok = s_pool[base + cs].u;
                if (ad.agg_op == TENZZA_AGG_OP_MIN) AtomicMinU64(&p.u64_a[sl], ok);
                else AtomicMaxU64(&p.u64_a[sl], ok);
                AtomicUpdateMinMaxTag(&p.u64_b[sl], cnt);
            }
            break;
        }
        default:
            break;
        }
        }
    }
}

template <bool kShortStr = false>
__device__ __forceinline__ uint32_t PreAggProbeGlobalInline128(
    const GaggKeySet &keys, const InlineKeyPackPlan &kp, uint64_t *d_entries, uint64_t *d_k0,
    uint64_t *d_k1, uint64_t cap_mask, uint64_t max_probe, uint64_t k0, uint64_t k1,
    uint32_t rep_row, uint32_t *d_need_grow, bool track_min_rep = false,
    const ShortStrCompositePlan *sp_or_null = nullptr) {
    (void)kp;
    (void)sp_or_null;
    uint64_t h64 = tenzza::common::hash::CombineHash64(
        0x243F6A8885A308D3ULL, tenzza::common::hash::SplitMix64(k0));
    h64 = tenzza::common::hash::CombineHash64(h64, tenzza::common::hash::SplitMix64(k1));
    if (h64 == 0ULL) h64 = 1ULL;
    const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
    const uint64_t desired_pending =
        (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(rep_row);
    const uint64_t desired_ready = desired_pending | (1ULL << 32u);
    uint64_t sl = h64 & cap_mask;
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
        if (cur == kEmptyEntryU64) {
            const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
            if (prev == kEmptyEntryU64) {
                d_k0[sl] = k0;
                d_k1[sl] = k1;
                if (track_min_rep) {
                    PublishInline128ReadyPreserveMinRow(&d_entries[sl], desired_pending);
                } else {
                    AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                }
                return static_cast<uint32_t>(sl);
            }
            cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_entries[sl]) : prev;
        }
        if (static_cast<uint32_t>(cur >> 33u) == tag31) {
            if (((cur >> 32u) & 1ULL) != 0ULL) {
                if (*reinterpret_cast<const volatile uint64_t *>(&d_k0[sl]) == k0 &&
                    *reinterpret_cast<const volatile uint64_t *>(&d_k1[sl]) == k1) {
                    if (track_min_rep) AtomicMinEntryRowU64(&d_entries[sl], rep_row);
                    return static_cast<uint32_t>(sl);
                }
            } else {
                const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                uint64_t ck0 = 0ULL, ck1 = 0ULL;
                bool cok = true;
                if constexpr (kShortStr) {
                    cok = TryPackShortStrComposite128Dev(keys, *sp_or_null, crow, nullptr, ck0, ck1);
                } else {
                    LoadInlineFixed128KeyWithPlan(keys, kp, crow, ck0, ck1);
                }
                if (cok && ck0 == k0 && ck1 == k1) {
                    if (track_min_rep) AtomicMinEntryRowU64(&d_entries[sl], rep_row);
                    return static_cast<uint32_t>(sl);
                }
            }
        }
        sl = (sl + 1ULL) & cap_mask;
    }
    atomicOr(d_need_grow, 1u);
    return kEmptyRowId;
}

#endif // __CUDACC__ || __HIPCC__

} // namespace tenzza::agg
