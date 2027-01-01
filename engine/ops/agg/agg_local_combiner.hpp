// SPDX-License-Identifier: Apache-2.0
// Floating mean output changes are licensed under LicenseRef-MITNAR-1.0.
// Narrow-sum local multi-agg combiner, SoA slot copy, Welford/variance helpers, and finalizers.
#pragma once

#include "common/semantics/floating_mean.hpp"
#include "ops/agg/agg_smem_combiner.hpp"

namespace tenzza::agg {

__host__ __device__ inline double DivI128ByU64ToDoubleExact(
    tenzza::runtime::semantics::SignedI128 sum, uint64_t cnt);

#if defined(__CUDACC__) || defined(__HIPCC__)

// Ultra-lean compile-time 512/256/128-slot write-once direct-mapped SMEM combiner (2048 pool words
// = 16 KiB pool + <= 2 KiB slot table -> 4-5 blocks/SM on sm_89, 3 blocks/CU on ROCm).
// Uses overflow-proof 64-bit block accumulation for narrow integer (<= 32-bit, including narrowed
// fixed_width <= 4 on I64 columns) SUM/AVG and shares unfiltered COUNT(*) slot counts for non-null
// SUM/AVG, quadrupling effective combiner capacity (64/128 -> 512 slots) and cutting global atomics.
constexpr uint32_t kLocalMultiCombPoolWords = 2048u;
constexpr uint64_t kLocalMultiNarrowMaxRows = 1ULL << 30u; // <= 1.07B rows: max |sum| < 2^62 < INT64_MAX

enum : uint8_t {
    kLocalCombFull = 0u,
    kLocalCombNarrow2W = 1u,
    kLocalCombNarrowShareCstar = 2u,
    kLocalCombF64ShareCstar = 3u,
};

__host__ __device__ inline int8_t LocalFindFirstUnfilteredCstar(const GaggAggSet &aggs) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR && ad.has_filter == 0u) {
            return static_cast<int8_t>(a);
        }
    }
    return -1;
}

__host__ __device__ inline bool LocalIsNarrowI64SumSafe(const GaggAggDesc &ad,
                                                        bool narrow_rows_ok) {
    if (!narrow_rows_ok) return false;
    if (ad.agg_op != TENZZA_AGG_OP_SUM_I128 &&
        !(ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
        return false;
    }
    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) return true;
    const uint8_t dt = ad.val_col.dtype;
    if (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16 ||
        dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32) {
        return true;
    }
    return (dt == TENZZA_DTYPE_I64 && ad.val_col.fixed_width > 0u && ad.val_col.fixed_width <= 4u);
}

__host__ __device__ inline uint8_t LocalCombModeForAgg(const GaggAggDesc &ad, bool narrow_rows_ok,
                                                       int8_t first_cstar) {
    const bool always_non_null = (ad.has_filter == 0u) && (ad.val_col.has_nulls == 0u) &&
                                 (ad.val_transform == TENZZA_AGG_VAL_IDENTITY);
    if (LocalIsNarrowI64SumSafe(ad, narrow_rows_ok)) {
        return (always_non_null && first_cstar >= 0) ? kLocalCombNarrowShareCstar
                                                     : kLocalCombNarrow2W;
    }
    if (always_non_null && first_cstar >= 0 &&
        (ad.agg_op == TENZZA_AGG_OP_SUM_F64 ||
         (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg == 0u) ||
         IsVarOrStdOp(ad.agg_op))) {
        return kLocalCombF64ShareCstar;
    }
    return kLocalCombFull;
}

__host__ __device__ inline uint32_t LocalCombWordsForAgg(const GaggAggDesc &ad, bool narrow_rows_ok,
                                                         int8_t first_cstar) {
    const uint8_t mode = LocalCombModeForAgg(ad, narrow_rows_ok, first_cstar);
    if (mode == kLocalCombNarrow2W) return 2u;
    if (mode == kLocalCombNarrowShareCstar || mode == kLocalCombF64ShareCstar) return 1u;
    return AggCombWordsPerSlot(ad, /*bypass_varchar_mm=*/true);
}

__host__ __device__ inline uint32_t LocalCombTotalWords(const GaggAggSet &aggs,
                                                        bool narrow_rows_ok) {
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(aggs);
    uint32_t total = 0u;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        total += LocalCombWordsForAgg(aggs.aggs[a], narrow_rows_ok, first_cstar);
    }
    return total;
}

template <uint32_t kCombSlots>
__device__ inline uint32_t LocalMultiCombSetupDyn(const GaggAggSet &aggs, bool narrow_rows_ok,
                                                  int8_t first_cstar, uint32_t *s_slot,
                                                  SmemWord64 *s_pool, uint32_t pool_words,
                                                  uint16_t *s_agg_off, uint8_t *s_agg_mode) {
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    bool has_min_fixed = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const uint8_t mode = LocalCombModeForAgg(aggs.aggs[a], narrow_rows_ok, first_cstar);
        const uint32_t w = LocalCombWordsForAgg(aggs.aggs[a], narrow_rows_ok, first_cstar);
        if (tid == 0u) {
            s_agg_off[a] = static_cast<uint16_t>(words_per_slot);
            s_agg_mode[a] = mode;
        }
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

template <uint32_t kCombSlots, uint32_t kPoolWords>
__device__ inline uint32_t LocalMultiCombSetup(const GaggAggSet &aggs, bool narrow_rows_ok,
                                               int8_t first_cstar, uint32_t *s_slot,
                                               SmemWord64 *s_pool, uint16_t *s_agg_off,
                                               uint8_t *s_agg_mode) {
    return LocalMultiCombSetupDyn<kCombSlots>(aggs, narrow_rows_ok, first_cstar, s_slot, s_pool,
                                              kPoolWords, s_agg_off, s_agg_mode);
}

// Replicated 4-step open-addressed SMEM combiner lookup (8x/4x/2x sub-block partitioned,
// eliminating cross-warp SMEM atomic contention under heavy-hitter skew).
template <uint32_t kCombSlots>
__device__ inline uint32_t LocalMultiCombLookup(uint32_t *s_slot, uint32_t slot) {
    constexpr uint32_t kRawReps =
        (kCombSlots >= 256u) ? 8u : ((kCombSlots >= 64u) ? 4u : ((kCombSlots >= 32u) ? 2u : 1u));
    constexpr uint32_t kReps = (kRawReps > kAggCombMaxWaveReps) ? kAggCombMaxWaveReps : kRawReps;
    constexpr uint32_t kSubSlots = kCombSlots / kReps;
    constexpr uint32_t kShift =
        (kSubSlots >= 64u) ? 6u : ((kSubSlots >= 32u) ? 5u : 4u);
    const uint32_t sub_base = AggCombSubRepId(kReps) * kSubSlots;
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

template <uint32_t kCombSlots>
__device__ inline void LocalRegCoalFlushSlotToSmem(const GaggAggDesc &ad, SmemWord64 *s_pool,
                                                   uint16_t agg_off, uint8_t mode, uint32_t cs,
                                                   RegCoalSlot &st) {
    if (st.cnt == 0ULL) return;
    if (mode == kLocalCombFull) {
        RegCoalFlushSlotToSmem<kCombSlots>(ad, s_pool, agg_off, cs, st);
        return;
    }
    const uint32_t base = static_cast<uint32_t>(agg_off) * kCombSlots;
    if (mode == kLocalCombNarrowShareCstar) {
        if (st.a.u != 0ULL) AtomicAddU64(&s_pool[base + cs].u, st.a.u);
    } else if (mode == kLocalCombNarrow2W) {
        if (st.a.u != 0ULL) AtomicAddU64(&s_pool[base + cs].u, st.a.u);
        if (ad.agg_op == TENZZA_AGG_OP_SUM_I128) {
            if (*reinterpret_cast<const volatile uint64_t *>(&s_pool[base + kCombSlots + cs].u) ==
                0ULL) {
                AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddU64(&s_pool[base + kCombSlots + cs].u, st.cnt);
        }
    } else {
        AtomicAddF64(&s_pool[base + cs].d, st.a.d);
    }
    st.a.u = 0ULL;
    st.hi = 0LL;
    st.cnt = 0ULL;
}

template <uint32_t kCombSlots>
__device__ inline void LocalMultiCombFlushRegSingle(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const RegCoalPlan &rp, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, const uint8_t *s_agg_mode, bool comb_on,
    uint32_t slot, uint64_t &cstar_run, RegCoalSlot &s0) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL) return;
    const AggWarpMask am = AggWarpActiveMask();
    const AggWarpMask peer = AggWarpMatchAnyU32(am, slot);
    const bool is_leader = AggWarpPeerIsLeader(peer);
    if (rp.cstar_mask != 0u) cstar_run = AggWarpPeerReduceSumU64(peer, cstar_run);
    if (rp.num_coal >= 1u) WarpReduceRegCoalSlot(peer, aggs.aggs[rp.coal_idx[0]], s0);
    if (!is_leader) {
        cstar_run = 0ULL;
        s0.a.u = 0ULL; s0.hi = 0LL; s0.cnt = 0ULL;
        return;
    }
    const uint32_t cs = comb_on ? LocalMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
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
            LocalRegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a0], s_pool, s_agg_off[a0],
                                                    s_agg_mode[a0], cs, s0);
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

template <uint32_t kCombSlots>
__device__ inline void LocalMultiCombFlushReg(const GaggAggSet &aggs, const AggSoaSet &slot_soa,
                                              const RegCoalPlan &rp, uint32_t *s_slot,
                                              SmemWord64 *s_pool, const uint16_t *s_agg_off,
                                              const uint8_t *s_agg_mode, bool comb_on,
                                              uint32_t slot, uint64_t &cstar_run, RegCoalSlot &s0,
                                              RegCoalSlot &s1) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL && s1.cnt == 0ULL) return;
    const AggWarpMask am = AggWarpActiveMask();
    const AggWarpMask peer = AggWarpMatchAnyU32(am, slot);
    const bool is_leader = AggWarpPeerIsLeader(peer);
    if (rp.cstar_mask != 0u) cstar_run = AggWarpPeerReduceSumU64(peer, cstar_run);
    if (rp.num_coal >= 1u) WarpReduceRegCoalSlot(peer, aggs.aggs[rp.coal_idx[0]], s0);
    if (rp.num_coal >= 2u) WarpReduceRegCoalSlot(peer, aggs.aggs[rp.coal_idx[1]], s1);
    if (!is_leader) {
        cstar_run = 0ULL;
        s0.a.u = 0ULL; s0.hi = 0LL; s0.cnt = 0ULL;
        s1.a.u = 0ULL; s1.hi = 0LL; s1.cnt = 0ULL;
        return;
    }
    const uint32_t cs = comb_on ? LocalMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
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
            LocalRegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a0], s_pool, s_agg_off[a0],
                                                    s_agg_mode[a0], cs, s0);
        }
        if (rp.num_coal >= 2u) {
            const uint32_t a1 = rp.coal_idx[1];
            LocalRegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a1], s_pool, s_agg_off[a1],
                                                    s_agg_mode[a1], cs, s1);
        }
    } else {
        RegCoalFlushToSoa(aggs, slot_soa, rp, slot, cstar_run, s0, s1);
    }
}

template <int kValXformMode, uint32_t kCombSlots>
__device__ inline void LocalMultiCombAccumDirectMask(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, uint16_t direct_mask, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, const uint8_t *s_agg_mode, bool comb_on,
    uint32_t slot, uint32_t row, uint32_t *seg_hint = nullptr) {
    const AggWarpMask am = AggWarpActiveMask();
    const AggWarpMask peer = AggWarpMatchAnyU32(am, slot);
    const bool is_leader = AggWarpPeerIsLeader(peer);
    const uint32_t cs =
        (is_leader && comb_on) ? LocalMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    const bool hit = (cs < kCombSlots);
    uint32_t m = direct_mask;
    while (m != 0u) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const GaggAggDesc &ad = aggs.aggs[a];
        const bool pass_filt = (ad.has_filter == 0u || RowIsValid(ad.filter_bits, row));
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const uint32_t base = hit ? (static_cast<uint32_t>(s_agg_off[a]) * kCombSlots) : 0u;
        const uint8_t mode = hit ? s_agg_mode[a] : kLocalCombFull;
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
                    if (hit && mode == kLocalCombNarrowShareCstar) {
                        if (lo != 0ULL) AtomicAddU64(&s_pool[base + cs].u, lo);
                    } else if (hit && mode == kLocalCombNarrow2W) {
                        if (lo != 0ULL) AtomicAddU64(&s_pool[base + cs].u, lo);
                        if (ad.agg_op == TENZZA_AGG_OP_AVG) {
                            AtomicAddU64(&s_pool[base + kCombSlots + cs].u, cnt);
                        } else if (*reinterpret_cast<const volatile uint64_t *>(
                                       &s_pool[base + kCombSlots + cs].u) == 0ULL) {
                            AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
                        }
                    } else {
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
                AtomicAddF64(dp, x);
                if (!hit || mode != kLocalCombF64ShareCstar) {
                    uint64_t *cp = hit ? &s_pool[base + kCombSlots + cs].u : &p.u64_b[slot];
                    if (ad.agg_op == TENZZA_AGG_OP_SUM_F64) {
                        if (*reinterpret_cast<const volatile uint64_t *>(cp) == 0ULL) {
                            AtomicAddU64(cp, 1ULL);
                        }
                    } else {
                        AtomicAddU64(cp, cnt);
                    }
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

template <uint32_t kCombSlots>
__device__ inline void LocalMultiCombFlushToSoa(const GaggAggSet &aggs, const AggSoaSet &slot_soa,
                                                int8_t first_cstar, const uint32_t *s_slot,
                                                const SmemWord64 *s_pool, const uint16_t *s_agg_off,
                                                const uint8_t *s_agg_mode, bool comb_on,
                                                const uint32_t *d_need_grow) {
    if (!comb_on) return;
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
    const uint32_t cstar_base =
        (first_cstar >= 0) ? (static_cast<uint32_t>(s_agg_off[first_cstar]) * kCombSlots) : 0u;
    for (uint32_t cs = threadIdx.x; cs < kCombSlots; cs += kBlockThreads) {
        const uint32_t sl = s_slot[cs];
        if (sl == kEmptyRowId) continue;
        const uint64_t cstar_cnt = (first_cstar >= 0) ? s_pool[cstar_base + cs].u : 0ULL;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            if (IsVarcharMinMaxAgg(ad)) continue;
            const AggSoaPtrs &p = slot_soa.ptrs[a];
            const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
            const uint8_t mode = s_agg_mode[a];
            if (mode == kLocalCombNarrowShareCstar || mode == kLocalCombNarrow2W) {
                const uint64_t cnt = (mode == kLocalCombNarrowShareCstar)
                                         ? cstar_cnt
                                         : s_pool[base + kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    const int64_t s64 = static_cast<int64_t>(s_pool[base + cs].u);
                    AtomicAddI128Checked(&p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                                         tenzza::runtime::semantics::MakeI128FromI64(s64));
                    if (ad.agg_op == TENZZA_AGG_OP_SUM_I128) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[sl]) == 0ULL) {
                            AtomicAddU64(&p.u64_d[sl], 1ULL);
                        }
                    } else {
                        AtomicAddU64(&p.u64_d[sl], cnt);
                    }
                }
                continue;
            }
            if (mode == kLocalCombF64ShareCstar) {
                if (cstar_cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                    if (ad.agg_op == TENZZA_AGG_OP_SUM_F64) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[sl]) == 0ULL) {
                            AtomicAddU64(&p.u64_b[sl], 1ULL);
                        }
                    } else {
                        AtomicAddU64(&p.u64_b[sl], cstar_cnt);
                    }
                }
                continue;
            }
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
                    AtomicAddI128Checked(
                        &p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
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

__device__ inline void CopySoaSlotToGroup(const GaggAggSet &aggs, const AggSoaSet &src_slot_soa,
                                          uint32_t sl, const AggSoaSet &dst_soa, uint32_t g) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        const AggSoaPtrs &sp = src_slot_soa.ptrs[a];
        const AggSoaPtrs &dp = dst_soa.ptrs[a];
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT:
            dp.u64_a[g] = sp.u64_a[sl];
            break;
        case TENZZA_AGG_OP_SUM_I128:
            dp.u64_a[g] = sp.u64_a[sl];
            dp.u64_b[g] = sp.u64_b[sl];
            dp.u64_c[g] = sp.u64_c[sl];
            dp.u64_d[g] = sp.u64_d[sl];
            break;
        case TENZZA_AGG_OP_SUM_F64:
            dp.f64_a[g] = sp.f64_a[sl];
            dp.u64_b[g] = sp.u64_b[sl];
            break;
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
            dp.u64_b[g] = sp.u64_b[sl];
            dp.f64_a[g] = sp.f64_a[sl];
            dp.f64_b[g] = sp.f64_b[sl];
            dp.f64_c[g] = sp.f64_c[sl];
            break;
        case TENZZA_AGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                dp.u64_a[g] = sp.u64_a[sl];
                dp.u64_b[g] = sp.u64_b[sl];
                dp.u64_c[g] = sp.u64_c[sl];
                dp.u64_d[g] = sp.u64_d[sl];
            } else {
                dp.f64_a[g] = sp.f64_a[sl];
                dp.u64_b[g] = sp.u64_b[sl];
            }
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX:
            if (IsVarcharMinMaxAgg(ad)) {
                dp.row_id[g] = sp.row_id[sl];
                if (dp.u64_a && sp.u64_a) dp.u64_a[g] = sp.u64_a[sl];
                if (dp.u64_b && sp.u64_b) dp.u64_b[g] = sp.u64_b[sl];
                if (dp.u64_c && sp.u64_c) dp.u64_c[g] = sp.u64_c[sl];
                if (dp.u64_d && sp.u64_d) dp.u64_d[g] = sp.u64_d[sl];
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                dp.row_id[g] = sp.row_id[sl];
            } else {
                dp.u64_a[g] = sp.u64_a[sl];
                dp.u64_b[g] = sp.u64_b[sl];
            }
            break;
        default:
            break;
        }
    }
}

__device__ inline uint32_t SmemVar2Setup(const GaggAggSet &aggs, uint32_t *s_gid,
                                         SmemWord64 *s_pool, uint16_t *s_var_off) {
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (tid == 0u) s_var_off[a] = static_cast<uint16_t>(words_per_slot);
        if (IsVarOrStdOp(aggs.aggs[a].agg_op)) words_per_slot += 2u;
    }
    if (words_per_slot == 0u) {
        __syncthreads();
        return 0u;
    }
    uint32_t comb_slots = kAggCombMaxSlots;
    while (comb_slots > 16u && (comb_slots * words_per_slot) > kAggCombPoolWords) {
        comb_slots >>= 1u;
    }
    const uint32_t total_words = comb_slots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
    for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) s_gid[sl] = kInvalidGroupId;
    __syncthreads();
    return comb_slots;
}

__device__ inline void SmemVar2AccumulateRow(const GaggAggSet &aggs, const AggSoaSet &soa,
                                             uint32_t *s_gid, SmemWord64 *s_pool,
                                             const uint16_t *s_var_off, uint32_t comb_slots,
                                             uint32_t gid, uint32_t row) {
    if (comb_slots == 0u) return;
    const uint32_t cslot = gid & (comb_slots - 1u);
    uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cslot]);
    if (owner == kInvalidGroupId) {
        const uint32_t prev = atomicCAS(&s_gid[cslot], kInvalidGroupId, gid);
        owner = (prev == kInvalidGroupId) ? gid : prev;
    }
    const bool hit_smem = (owner == gid);
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (!IsVarOrStdOp(ad.agg_op)) continue;
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        double xv = 0.0;
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            const int64_t vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
            if (vlen < 0LL) continue;
            xv = static_cast<double>(vlen);
        } else {
            if (!ColRowValid(ad.val_col, row)) continue;
            xv = LoadNumericAsDouble(ad.val_col, row);
        }
        const AggSoaPtrs &p = soa.ptrs[a];
        const uint64_t cnt = p.u64_b[gid];
        if (cnt < 2ULL) continue;
        const double mean = p.f64_a[gid] / static_cast<double>(cnt);
        if (ObserveVarianceAnchor(p, gid, mean, xv)) continue;
        const double d = xv - mean;
        if (hit_smem) {
            const uint32_t base = static_cast<uint32_t>(s_var_off[a]) * comb_slots;
            AtomicAddF64(&s_pool[base + cslot].d, d * d);
            AtomicAddF64(&s_pool[base + comb_slots + cslot].d, d);
        } else {
            AtomicAddF64(&p.f64_b[gid], d * d);
            AtomicAddF64(&p.f64_c[gid], d);
        }
    }
}

__device__ inline void SmemVar2FlushToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                          const uint32_t *s_gid, const SmemWord64 *s_pool,
                                          const uint16_t *s_var_off, uint32_t comb_slots) {
    if (comb_slots == 0u) return;
    __syncthreads();
    for (uint32_t cslot = threadIdx.x; cslot < comb_slots; cslot += kBlockThreads) {
        const uint32_t gid = s_gid[cslot];
        if (gid == kInvalidGroupId) continue;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            if (!IsVarOrStdOp(aggs.aggs[a].agg_op)) continue;
            const uint32_t base = static_cast<uint32_t>(s_var_off[a]) * comb_slots;
            const SmemWord64 sb = s_pool[base + cslot];
            const SmemWord64 sc = s_pool[base + comb_slots + cslot];
            if (sb.u != 0ULL) AtomicAddF64(&soa.ptrs[a].f64_b[gid], sb.d);
            if (sc.u != 0ULL) AtomicAddF64(&soa.ptrs[a].f64_c[gid], sc.d);
        }
    }
}

// Merges a flushed SMEM partial aggregate state into SoA group `gid` (zero rescan).
__device__ inline void AtomicMergePartialToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                               uint32_t gid, const GaggPartialAggState *partials) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        const GaggPartialAggState &st = partials[a];
        const AggSoaPtrs &p = soa.ptrs[a];

        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT:
            if (st.u0 != 0ULL) AtomicAddU64(&p.u64_a[gid], st.u0);
            break;
        case TENZZA_AGG_OP_SUM_I128:
            if (st.u3 != 0ULL) {
                const tenzza::runtime::semantics::SignedI128 v{st.u0, static_cast<int64_t>(st.u1)};
                AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                const uint64_t sign_ext = (static_cast<int64_t>(st.u1) < 0) ? ~0ULL : 0ULL;
                if (st.u2 != sign_ext) {
                    AtomicAddU64(&p.u64_c[gid], st.u2 - sign_ext);
                }
                AtomicAddU64(&p.u64_d[gid], st.u3);
            }
            break;
        case TENZZA_AGG_OP_SUM_F64:
            if (st.u3 != 0ULL) {
                AtomicAddF64(&p.f64_a[gid], st.d0);
                AtomicAddU64(&p.u64_b[gid], st.u3);
            }
            break;
        case TENZZA_AGG_OP_AVG:
            if (st.u3 != 0ULL) {
                if (ad.is_int_avg != 0u) {
                    const tenzza::runtime::semantics::SignedI128 v{st.u0, static_cast<int64_t>(st.u1)};
                    AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                    const uint64_t sign_ext = (static_cast<int64_t>(st.u1) < 0) ? ~0ULL : 0ULL;
                    if (st.u2 != sign_ext) {
                        AtomicAddU64(&p.u64_c[gid], st.u2 - sign_ext);
                    }
                    AtomicAddU64(&p.u64_d[gid], st.u3);
                } else {
                    AtomicAddF64(&p.f64_a[gid], st.d0);
                    AtomicAddU64(&p.u64_b[gid], st.u3);
                }
            }
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
            if (IsVarcharMinMaxAgg(ad)) {
                const uint32_t brow = static_cast<uint32_t>(st.u0);
                if (brow != kEmptyRowId) {
                    uint64_t p0 = 0ULL;
                    uint64_t p1 = 0ULL;
                    if (ReadVarcharBe128PrefixAndValid(ad.val_col, brow, p0, p1)) {
                        AtomicMinMaxVarcharRowId(&p.row_id[gid],
                                                 p.u64_a ? &p.u64_a[gid] : nullptr,
                                                 p.u64_b ? &p.u64_b[gid] : nullptr,
                                                 p.u64_c ? &p.u64_c[gid] : nullptr,
                                                 p.u64_d ? &p.u64_d[gid] : nullptr, brow, p0, p1,
                                                 ad.val_col, is_min);
                    }
                }
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t brow = static_cast<uint32_t>(st.u0);
                if (brow != kEmptyRowId) AtomicMinMaxRowId(&p.row_id[gid], brow, ad.val_col, is_min);
            } else if (st.u3 != 0ULL) {
                if (is_min) AtomicMinU64(&p.u64_a[gid], st.u0);
                else AtomicMaxU64(&p.u64_a[gid], st.u0);
                AtomicUpdateMinMaxTag(&p.u64_b[gid], st.u3);
            }
            break;
        }
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
            // Variance partials hold WelfordState (u3=count, d0=mean, d1=m2) merged separately.
            break;
        default:
            break;
        }
    }
}

// Wave32/wave64-safe LSB-first validity bitmask packer (256 rows -> 4 uint64_t words).
__device__ inline void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag, uint64_t block_row,
                                          uint64_t total_rows, uint64_t *dst_valid,
                                          uint32_t *d_any_null) {
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + tid;
        const uint64_t num_words = NumBitmaskWords(total_rows);
        if (word_idx < num_words) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            const uint64_t remain = total_rows - (word_idx << 6u);
            const uint32_t lim = (remain < 64ULL) ? static_cast<uint32_t>(remain) : 64u;
            for (uint32_t b = 0u; b < lim; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            if (dst_valid != nullptr) dst_valid[word_idx] = word;
            if (d_any_null != nullptr && word != WordTailMask(word_idx, num_words, total_rows)) {
                atomicOr(d_any_null, 1u);
            }
        }
    }
    __syncthreads();
}

// Shared partial-state helpers (used by A0 tree reduce, A2 SMEM, and A6 ReduceByKey).
__host__ __device__ inline GaggPartialAggState IdentityPartial(const GaggAggDesc &ad) {
    GaggPartialAggState st{};
    if (ad.agg_op == TENZZA_AGG_OP_MIN) {
        st.u0 = IsRowIdMinMaxCol(ad.val_col) ? static_cast<uint64_t>(kEmptyRowId)
                                             : 0xFFFFFFFFFFFFFFFFULL;
    } else if (ad.agg_op == TENZZA_AGG_OP_MAX) {
        st.u0 = IsRowIdMinMaxCol(ad.val_col) ? static_cast<uint64_t>(kEmptyRowId) : 0ULL;
    }
    return st;
}

__host__ __device__ inline void CombinePartialInPlace(const GaggAggDesc &ad,
                                                      GaggPartialAggState &dst,
                                                      const GaggPartialAggState &src,
                                                      uint32_t *d_overflow) {
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
        dst.u0 += src.u0;
        break;
    case TENZZA_AGG_OP_SUM_I128:
        if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL) { dst = src; return; }
            const int64_t ahi = static_cast<int64_t>(dst.u1);
            const int64_t bhi = static_cast<int64_t>(src.u1);
            const bool ovf_in = (dst.u2 != ((ahi < 0) ? ~0ULL : 0ULL)) ||
                                (src.u2 != ((bhi < 0) ? ~0ULL : 0ULL));
            tenzza::runtime::semantics::SignedI128 a{dst.u0, ahi};
            tenzza::runtime::semantics::SignedI128 b{src.u0, bhi};
            tenzza::runtime::semantics::SignedI128 sum{};
            const bool ok = tenzza::runtime::semantics::CheckedAddI128(a, b, sum);
            const uint64_t exp_ext = (sum.hi < 0) ? ~0ULL : 0ULL;
            dst.u0 = sum.lo;
            dst.u1 = static_cast<uint64_t>(sum.hi);
            dst.u2 = (ovf_in || !ok) ? (exp_ext ^ 1ULL) : exp_ext;
            dst.u3 += src.u3;
            (void)d_overflow;
        }
        break;
    case TENZZA_AGG_OP_SUM_F64:
        if (src.u3 != 0ULL) {
            dst.d0 = (dst.u3 == 0ULL) ? src.d0 : (dst.d0 + src.d0);
            dst.u3 += src.u3;
        }
        break;
    case TENZZA_AGG_OP_AVG:
        if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL) { dst = src; return; }
            if (ad.is_int_avg != 0u) {
                tenzza::runtime::semantics::SignedI128 a{dst.u0, static_cast<int64_t>(dst.u1)};
                tenzza::runtime::semantics::SignedI128 b{src.u0, static_cast<int64_t>(src.u1)};
                tenzza::runtime::semantics::SignedI128 sum{};
                (void)tenzza::runtime::semantics::CheckedAddI128(a, b, sum);
                dst.u0 = sum.lo;
                dst.u1 = static_cast<uint64_t>(sum.hi);
                dst.u2 = (sum.hi < 0) ? ~0ULL : 0ULL;
            } else {
                dst.d0 += src.d0;
            }
            dst.u3 += src.u3;
        }
        break;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
        if (IsRowIdMinMaxCol(ad.val_col)) {
            const uint32_t srow = static_cast<uint32_t>(src.u0);
            const uint32_t drow = static_cast<uint32_t>(dst.u0);
            if (srow != kEmptyRowId) {
                if (drow == kEmptyRowId) dst.u0 = static_cast<uint64_t>(srow);
                else {
                    const int cmp = CompareSingleValuesNonNull(ad.val_col, srow, drow);
                    if (is_min ? (cmp < 0) : (cmp > 0)) dst.u0 = static_cast<uint64_t>(srow);
                }
            }
        } else if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL || (is_min ? (src.u0 < dst.u0) : (src.u0 > dst.u0))) dst.u0 = src.u0;
            if (src.u3 > dst.u3) dst.u3 = src.u3;
        }
        break;
    }
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP:
        if (src.u3 != 0ULL) {
            const WelfordState wm =
                WelfordMerge(WelfordState{dst.u3, dst.d0, dst.d1}, WelfordState{src.u3, src.d0, src.d1});
            dst.u3 = wm.count;
            dst.d0 = wm.mean;
            dst.d1 = wm.m2;
        }
        break;
    default:
        break;
    }
}

__device__ inline void UnpackPartialToSoaSlot(const GaggAggDesc &ad, const GaggPartialAggState &f,
                                              uint64_t g, const AggSoaPtrs &dst) {
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT: dst.u64_a[g] = f.u0; break;
    case TENZZA_AGG_OP_SUM_I128:
        dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u1; dst.u64_c[g] = f.u2; dst.u64_d[g] = f.u3;
        break;
    case TENZZA_AGG_OP_SUM_F64: dst.f64_a[g] = f.d0; dst.u64_b[g] = f.u3; break;
    case TENZZA_AGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u1; dst.u64_c[g] = f.u2; dst.u64_d[g] = f.u3;
        } else {
            dst.f64_a[g] = f.d0; dst.u64_b[g] = f.u3;
        }
        break;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        if (IsRowIdMinMaxCol(ad.val_col)) dst.row_id[g] = static_cast<uint32_t>(f.u0);
        else { dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u3; }
        break;
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP:
        dst.wf[g] = WelfordState{f.u3, f.d0, f.d1};
        break;
    default: break;
    }
}

__device__ inline void WriteU64AsIntDst(void *dst, int32_t dtype, uint64_t idx, uint64_t v) {
    switch (dtype) {
    case TENZZA_DTYPE_I64: static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(v); break;
    case TENZZA_DTYPE_U64: static_cast<uint64_t *>(dst)[idx] = v; break;
    case TENZZA_DTYPE_I32: static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(v); break;
    case TENZZA_DTYPE_U32: static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(v); break;
    case TENZZA_DTYPE_F64: static_cast<double *>(dst)[idx] = static_cast<double>(v); break;
    default: break;
    }
}

__device__ inline void WriteF64Dst(void *dst, int32_t dtype, uint64_t idx, double v) {
    if (dtype == TENZZA_DTYPE_F32) static_cast<float *>(dst)[idx] = tenzza::runtime::semantics::CanonicalizeNaNF32(static_cast<float>(v));
    else if (dtype == TENZZA_DTYPE_F64) static_cast<double *>(dst)[idx] = tenzza::runtime::semantics::CanonicalizeNaNF64(v);
}

// Finalizes one non-VARCHAR aggregate value from SoA group `g` into output index `dst_i`.
__device__ inline uint8_t FinalizeSingleAggToDst(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                                 uint32_t g, uint64_t dst_i, uint8_t use_welford_soa,
                                                 void *dst_data, int32_t dst_dtype,
                                                 uint32_t *d_overflow) {
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
    case TENZZA_AGG_OP_COUNT_DISTINCT:
        WriteU64AsIntDst(dst_data, dst_dtype, dst_i, p.u64_a[g]);
        return 1u;
    case TENZZA_AGG_OP_SUM_I128: {
        if (p.u64_d[g] > 0ULL) {
            const uint64_t lo = p.u64_a[g];
            const int64_t hi = static_cast<int64_t>(p.u64_b[g]);
            if (p.u64_c[g] != ((hi < 0) ? ~0ULL : 0ULL)) atomicOr(d_overflow, 1u);
            if (dst_dtype == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(dst_data)[dst_i] = TenzzaI128{lo, hi};
            else if (dst_dtype == TENZZA_DTYPE_I64) {
                if (hi != ((static_cast<int64_t>(lo) < 0) ? -1LL : 0LL)) atomicOr(d_overflow, 1u);
                static_cast<int64_t *>(dst_data)[dst_i] = static_cast<int64_t>(lo);
            } else if (dst_dtype == TENZZA_DTYPE_F64) {
                static_cast<double *>(dst_data)[dst_i] = SignedI128ToDouble(tenzza::runtime::semantics::SignedI128{lo, hi});
            }
            return 1u;
        }
        if (dst_dtype == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(dst_data)[dst_i] = TenzzaI128{0ULL, 0LL};
        else if (dst_dtype == TENZZA_DTYPE_I64) static_cast<int64_t *>(dst_data)[dst_i] = 0LL;
        else if (dst_dtype == TENZZA_DTYPE_F64) static_cast<double *>(dst_data)[dst_i] = 0.0;
        return 0u;
    }
    case TENZZA_AGG_OP_SUM_F64:
        if (p.u64_b[g] > 0ULL) {
            WriteF64Dst(dst_data, dst_dtype, dst_i, tenzza::runtime::semantics::CanonicalizeF64(p.f64_a[g]));
            return 1u;
        }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    case TENZZA_AGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            if (p.u64_d[g] > 0ULL) {
                const tenzza::runtime::semantics::SignedI128 sv{p.u64_a[g], static_cast<int64_t>(p.u64_b[g])};
                WriteF64Dst(dst_data, dst_dtype, dst_i,
                            tenzza::runtime::semantics::CanonicalizeF64(
                                DivI128ByU64ToDoubleExact(sv, p.u64_d[g])));
                return 1u;
            }
        } else if (p.u64_b[g] > 0ULL) {
            WriteF64Dst(dst_data, dst_dtype, dst_i,
                        tenzza::common::semantics::FloatingMean(p.f64_a[g], p.u64_b[g]));
            return 1u;
        }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        if (ad.val_col.dtype == TENZZA_DTYPE_I128) {
            const uint32_t brow = p.row_id[g];
            if (brow != kEmptyRowId) {
                const auto sv = LoadNumericAsI128(ad.val_col, brow);
                static_cast<TenzzaI128 *>(dst_data)[dst_i] = TenzzaI128{sv.lo, sv.hi};
                return 1u;
            }
            static_cast<TenzzaI128 *>(dst_data)[dst_i] = TenzzaI128{0ULL, 0LL};
            return 0u;
        }
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            if (p.u64_b[g] > 0ULL) {
                WriteU64AsIntDst(dst_data, dst_dtype, dst_i,
                                 p.u64_a[g] ^ 0x8000000000000000ULL);
                return 1u;
            }
            WriteU64AsIntDst(dst_data, dst_dtype, dst_i, 0ULL);
            return 0u;
        }
        if (p.u64_b[g] > 0ULL) { DecodeMinMaxOrderKey64(dst_data, dst_dtype, dst_i, p.u64_a[g], p.u64_b[g]); return 1u; }
        DecodeTotalOrderKey64(dst_data, dst_dtype, dst_i, 0ULL);
        return 0u;
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP: {
        const WelfordState state = use_welford_soa != 0u && p.wf != nullptr
            ? p.wf[g] : FinishTwoPassVariance(p.u64_b[g], p.f64_a[g], p.f64_b[g], p.f64_c[g]);
        double out_v = 0.0;
        if (FinalizeVarianceOp(ad.agg_op, state.count, state.m2, out_v)) {
            // DuckDB validates non-NULL variance and standard deviation
            // after applying the population and sample cardinality rules.
            if (!IsFiniteF64(out_v)) atomicOr(d_overflow, 1u);
            WriteF64Dst(dst_data, dst_dtype, dst_i, tenzza::runtime::semantics::CanonicalizeF64(out_v));
            return 1u;
        }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    }
    default:
        return 0u;
    }
}


#endif // __CUDACC__ || __HIPCC__

} // namespace tenzza::agg
