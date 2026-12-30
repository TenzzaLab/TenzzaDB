// SPDX-License-Identifier: Apache-2.0
// Write-once block SMEM combiner, register coalescer, and fused multi-agg SMEM combiner.
#pragma once

#include "ops/agg/agg_atomics.hpp"

namespace tenzza::agg {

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
constexpr uint32_t kSmemCombMaxRepGroups = 128u;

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

__device__ inline uint32_t SmemCombSetup(const GaggAggSet &aggs, uint32_t *s_gid,
                                         SmemWord64 *s_pool, uint16_t *s_agg_off,
                                         bool bypass_varchar_mm = false,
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
    if (words_per_slot == 0u) {
        __syncthreads();
        return 0u;
    }

    uint32_t handle = 0u;
    uint32_t total_slots = 0u;
    bool replicated = false;
    if (num_groups_hint > 0ULL && num_groups_hint <= static_cast<uint64_t>(kSmemCombMaxRepGroups)) {
        const uint32_t stride = static_cast<uint32_t>(num_groups_hint);
        uint32_t reps = 0u;
        if (8u * stride * words_per_slot <= kAggCombPoolWords) reps = 8u;
        else if (4u * stride * words_per_slot <= kAggCombPoolWords) reps = 4u;
        else if (2u * stride * words_per_slot <= kAggCombPoolWords) reps = 2u;
        else if (stride * words_per_slot <= kAggCombPoolWords) reps = 1u;
        if (reps > 0u) {
            replicated = true;
            total_slots = reps * stride;
            handle = kSmemCombRepFlag | (reps << 16u) | stride;
        }
    }
    if (!replicated) {
        uint32_t comb_slots = kAggCombMaxSlots;
        while (comb_slots > 16u && (comb_slots * words_per_slot) > kAggCombPoolWords) {
            comb_slots >>= 1u;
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

__device__ inline bool SmemCombAccumulateRow(const GaggAggSet &aggs, const AggSoaSet &soa,
                                             uint32_t *s_gid, SmemWord64 *s_pool,
                                             const uint16_t *s_agg_off, uint32_t comb_slots,
                                             uint32_t gid, uint32_t row,
                                             bool bypass_varchar_mm = false) {
    if (comb_slots == 0u) {
        AtomicAccumulateRowToSoa(aggs, soa, gid, row, bypass_varchar_mm);
        return false;
    }
    const bool replicated = SmemCombIsReplicated(comb_slots);
    const uint32_t total_slots = SmemCombTotalSlots(comb_slots);
    uint32_t cslot = total_slots;
    if (replicated) {
        const uint32_t stride = SmemCombRepStride(comb_slots);
        if (gid >= stride) {
            AtomicAccumulateRowToSoa(aggs, soa, gid, row, bypass_varchar_mm);
            return false;
        }
        const uint32_t reps = SmemCombRepCount(comb_slots);
        const uint32_t rep_id = (reps == 8u)
                                    ? (threadIdx.x >> 5u)
                                    : ((reps == 4u) ? (threadIdx.x >> 6u)
                                                    : ((reps == 2u) ? (threadIdx.x >> 7u) : 0u));
        cslot = rep_id * stride + gid;
    } else {
        const uint32_t comb_mask = total_slots - 1u;
        const uint32_t base_slot = (gid ^ (gid >> 8u)) & comb_mask;
        for (uint32_t probe = 0u; probe < 4u; ++probe) {
            const uint32_t cand = (base_slot + probe) & comb_mask;
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cand]);
            if (owner == gid) {
                cslot = cand;
                break;
            }
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cand], kInvalidGroupId, gid);
                if (prev == kInvalidGroupId || prev == gid) {
                    cslot = cand;
                    break;
                }
            }
        }
        if (cslot >= total_slots) {
            AtomicAccumulateRowToSoa(aggs, soa, gid, row, bypass_varchar_mm);
            return false;
        }
    }
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) {
            continue;
        }
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
            AtomicAddU64(&s_pool[base + cslot].u, 1ULL);
            continue;
        }
        if (IsVarcharMinMaxAgg(ad)) {
            uint64_t p0 = 0ULL;
            uint64_t p1 = 0ULL;
            if (ReadVarcharBe128PrefixAndValid(ad.val_col, row, p0, p1)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                const uint64_t *g_p0 = soa.ptrs[a].u64_a ? &soa.ptrs[a].u64_a[gid] : nullptr;
                const uint64_t *g_p1 = soa.ptrs[a].u64_b ? &soa.ptrs[a].u64_b[gid] : nullptr;
                const uint64_t *g_sp0 = soa.ptrs[a].u64_c ? &soa.ptrs[a].u64_c[gid] : nullptr;
                const uint64_t *g_seq = soa.ptrs[a].u64_d ? &soa.ptrs[a].u64_d[gid] : nullptr;
                AtomicMinMaxVarcharRowIdSmem(&s_pool[base + cslot].u,
                                             &s_pool[base + total_slots + cslot].u, g_p0, g_p1,
                                             g_sp0, g_seq, row, p0, p1, ad.val_col,
                                             ad.agg_op == TENZZA_AGG_OP_MIN);
            }
            continue;
        }
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
            if (vlen < 0LL) continue;
            has_vlen = true;
        } else if (!ColRowValid(ad.val_col, row)) {
            continue;
        }
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT:
            AtomicAddU64(&s_pool[base + cslot].u, 1ULL);
            break;
        case TENZZA_AGG_OP_SUM_I128: {
            AtomicAddNumericToI192Fast(ad.val_col, row, has_vlen, vlen,
                                       &s_pool[base + cslot].u,
                                       &s_pool[base + total_slots + cslot].u,
                                       &s_pool[base + 2u * total_slots + cslot].u);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * total_slots + cslot].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * total_slots + cslot].u, 1ULL);
            }
            break;
        }
        case TENZZA_AGG_OP_SUM_F64:
            AtomicAddF64(&s_pool[base + cslot].d, has_vlen ? static_cast<double>(vlen)
                                                           : LoadNumericAsDouble(ad.val_col, row));
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + total_slots + cslot].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + total_slots + cslot].u, 1ULL);
            }
            break;
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
            AtomicAddF64(&s_pool[base + cslot].d, has_vlen ? static_cast<double>(vlen)
                                                           : LoadNumericAsDouble(ad.val_col, row));
            AtomicAddU64(&s_pool[base + total_slots + cslot].u, 1ULL);
            break;
        case TENZZA_AGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                AtomicAddNumericToI192Fast(ad.val_col, row, has_vlen, vlen,
                                           &s_pool[base + cslot].u,
                                           &s_pool[base + total_slots + cslot].u,
                                           &s_pool[base + 2u * total_slots + cslot].u);
                AtomicAddU64(&s_pool[base + 3u * total_slots + cslot].u, 1ULL);
            } else {
                AtomicAddF64(&s_pool[base + cslot].d,
                             has_vlen ? static_cast<double>(vlen)
                                      : LoadNumericAsDouble(ad.val_col, row));
                AtomicAddU64(&s_pool[base + total_slots + cslot].u, 1ULL);
            }
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
            if (IsRowIdMinMaxCol(ad.val_col)) {
                AtomicMinMaxRowIdSmem(&s_pool[base + cslot].u, row, ad.val_col, is_min);
            } else {
                const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                             : EncodeTotalOrderKey64(ad.val_col, row);
                const uint64_t mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTag(ad.val_col, row);
                const uint64_t cur =
                    *reinterpret_cast<const volatile uint64_t *>(&s_pool[base + cslot].u);
                if (is_min) {
                    if (ok < cur) AtomicMinU64(&s_pool[base + cslot].u, ok);
                } else {
                    if (ok > cur) AtomicMaxU64(&s_pool[base + cslot].u, ok);
                }
                AtomicUpdateMinMaxTag(&s_pool[base + total_slots + cslot].u, mm_tag);
            }
            break;
        }
        default:
            break;
        }
    }
    return true;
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
    const uint32_t cs = (slot ^ (slot >> 6u)) & (kFusedCountCombSlots - 1u);
    uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
    if (cur == kEmptyRowId) {
        const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
        cur = (prev == kEmptyRowId) ? slot : prev;
    }
    if (cur == slot) {
        AtomicAddU64(&s_cnt[cs], delta);
    } else {
        AtomicAddU64(&d_slot_cnt[slot], delta);
    }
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
    bool first_vn_loaded = false;
    bool first_vn_ok = false;
    uint64_t first_vn_p0 = 0ULL;
    uint64_t first_vn_p1 = 0ULL;
    const GaggFlexVarcharRef *first_vn_flex =
        (first_vn_mm_agg >= 0) ? aggs.aggs[first_vn_mm_agg].val_col.d_flex : nullptr;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (!IsVarcharMinMaxAgg(ad)) continue;
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
        uint64_t p0 = 0ULL;
        uint64_t p1 = 0ULL;
        bool ok = false;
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
        if (ok) {
            const AggSoaPtrs &ap = soa.ptrs[a];
            AtomicMinMaxVarcharRowId(&ap.row_id[dst_idx], ap.u64_a ? &ap.u64_a[dst_idx] : nullptr,
                                     ap.u64_b ? &ap.u64_b[dst_idx] : nullptr,
                                     ap.u64_c ? &ap.u64_c[dst_idx] : nullptr,
                                     ap.u64_d ? &ap.u64_d[dst_idx] : nullptr, r, p0, p1, ad.val_col,
                                     ad.agg_op == TENZZA_AGG_OP_MIN);
        }
    }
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
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], /*bypass_varchar_mm=*/true);
        words_per_slot += w;
        if (w > 0u && aggs.aggs[a].agg_op == TENZZA_AGG_OP_MIN &&
            !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) {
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
            if (ad.agg_op == TENZZA_AGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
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
    constexpr uint32_t kShift =
        (kCombSlots >= 256u) ? 8u : ((kCombSlots >= 128u) ? 7u : ((kCombSlots >= 64u) ? 6u : 5u));
    uint32_t cs = (slot ^ (slot >> kShift)) & (kCombSlots - 1u);
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
        if (cur == slot) return cs;
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
            if (prev == kEmptyRowId || prev == slot) return cs;
        }
        cs = (cs + 1u) & (kCombSlots - 1u);
    }
    return kCombSlots;
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void RegCoalFlushSlotToSmem(const GaggAggDesc &ad, SmemWord64 *s_pool,
                                              uint16_t agg_off, uint32_t cs, RegCoalSlot &st) {
    if (st.cnt == 0ULL) return;
    const uint32_t base = static_cast<uint32_t>(agg_off) * kCombSlots;
    if (ad.agg_op == TENZZA_AGG_OP_COUNT) {
        AtomicAddU64(&s_pool[base + cs].u, st.cnt);
    } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
               (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
        AtomicAddI128Checked(&s_pool[base + cs].u,
                             &s_pool[base + kCombSlots + cs].u,
                             &s_pool[base + 2u * kCombSlots + cs].u,
                             tenzza::runtime::semantics::SignedI128{st.a.u, st.hi});
        if (ad.agg_op == TENZZA_AGG_OP_SUM_I128) {
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * kCombSlots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, st.cnt);
        }
    } else {
        AtomicAddF64(&s_pool[base + cs].d, st.a.d);
        if (ad.agg_op == TENZZA_AGG_OP_SUM_F64) {
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + kCombSlots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddU64(&s_pool[base + kCombSlots + cs].u, st.cnt);
        }
    }
    st.a.u = 0ULL;
    st.hi = 0LL;
    st.cnt = 0ULL;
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

// Inline fixed-agg direct accumulator (zero __noinline__ calls taking &aggs/&slot_soa, keeping
// GaggAggSet/AggSoaSet 100% in constant cache with STACK=0 bytes/thread!).
template <int kValXformMode = 0, uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombAccumDirectMask(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, uint16_t direct_mask, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, bool comb_on, uint32_t slot, uint32_t row,
    uint32_t *seg_hint = nullptr) {
    const uint32_t cs = comb_on ? FusedMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    uint32_t m = direct_mask;
    while (m != 0u) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const bool hit = (cs < kCombSlots);
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            if (hit) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, 1ULL);
            } else {
                AtomicAddU64(&p.u64_a[slot], 1ULL);
            }
            continue;
        }
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if constexpr (kValXformMode != 0) {
            if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                uint32_t local_seg = (seg_hint != nullptr) ? *seg_hint : 0xFFFFFFFFu;
                vlen = (kValXformMode == 1)
                           ? LoadVarcharTransformedLenLeafDev(ad.val_col, row, local_seg)
                           : LoadVarcharTransformedLenDevWithHint(ad.val_col, row, local_seg);
                if (seg_hint != nullptr) *seg_hint = local_seg;
                if (vlen < 0LL) continue;
                has_vlen = true;
            }
        }
        if (!has_vlen && !ColRowValidFixed(ad.val_col, row)) {
            continue;
        }
        const uint32_t base =
            hit ? (static_cast<uint32_t>(s_agg_off[a]) * kCombSlots) : 0u;
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT:
            AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
            break;
        case TENZZA_AGG_OP_SUM_I128: {
            const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128Fixed(ad.val_col, row);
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
            const double x =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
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
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP: {
            const double x =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
            break;
        }
        case TENZZA_AGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                        : LoadNumericAsI128Fixed(ad.val_col, row);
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
                const double x =
                    has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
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
            const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                         : EncodeTotalOrderKey64Fixed(ad.val_col, row);
            const uint64_t mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTagFixed(ad.val_col, row);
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
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
    for (uint32_t cs = threadIdx.x; cs < kCombSlots; cs += kBlockThreads) {
        const uint32_t sl = s_slot[cs];
        if (sl == kEmptyRowId) continue;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        if (IsVarcharMinMaxAgg(ad)) continue;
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
