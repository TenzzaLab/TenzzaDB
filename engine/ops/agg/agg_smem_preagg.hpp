// SPDX-License-Identifier: Apache-2.0
// Universal block-local key-indexed SMEM pre-aggregator for low/medium cardinality grouped
// aggregation (G <= 1024): Tier 1 (4x sub-block replicated for G <= 32, wave32/wave64 safe)
// and Tier 2 (open-addressed block-local SMEM HT up to 2048 slots with exact per-row spill
// to global HT on overflow). Supports flat Inline64 and Inline128.
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero spin-locks, uniform barriers).
#pragma once

#include "ops/agg/agg_local_combiner.hpp"
#include "runtime/cancellation.hpp"

namespace tenzza::agg {

constexpr uint32_t kPreAggMaxAggs = 8u;
constexpr uint32_t kPreAggMaxNdv = 1024u;
constexpr uint32_t kPreAggTier1MaxNdv = 32u;
constexpr uint32_t kPreAggTier1MaxAggs = 6u;
constexpr uint32_t kPreAggTier1Reps = 4u; // 64 threads/replica in 256-thread CTA (wave32 & wave64 aligned)
constexpr uint32_t kPreAggProbeSteps = 8u;
constexpr uint32_t kPreAggMaxDynBytesFlat = 43008u; // 42 KiB dynamic SMEM (< 48 KiB w/ static keyset)
constexpr uint32_t kPreAggMaxTotalBytesTiny = 46080u; // 45 KiB static + dynamic SMEM (< 48 KiB cap)

struct PreAggLayout {
    uint32_t num_reps = 0u;
    uint32_t smem_cap = 0u;     // power of 2
    uint32_t extra_slots = 0u;  // 1 (sentinel) or 2 (sentinel + null) for Inline64; 0 for Inline128
    uint32_t stride_slots = 0u; // smem_cap + extra_slots
    uint32_t total_slots = 0u;  // num_reps * stride_slots
    uint32_t wps = 0u;          // words (uint64_t) per slot across all aggs
    uint32_t prog_bytes = 0u;   // TinyAluProg dynamic SMEM prefix (16B aligned)
    uint32_t dyn_smem_bytes = 0u;
    uint8_t agg_mode[kPreAggMaxAggs]{};
    uint16_t agg_off[kPreAggMaxAggs]{};
    int8_t first_cstar = -1;
    bool has_min = false;
    bool valid = false;
};

inline bool CanUsePreAggFlatAggs(const GaggAggSet &aggs) {
    if (aggs.num_aggs == 0u || aggs.num_aggs > kPreAggMaxAggs) return false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT || IsVarOrStdOp(ad.agg_op)) return false;
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY && ad.val_xform_leaf_ok == 0u) return false;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT && ad.val_col.is_flex_varchar != 0u &&
            ad.val_transform == TENZZA_AGG_VAL_IDENTITY) {
            return false;
        }
        if (IsMinMaxOp(ad.agg_op) && (IsVarcharMinMaxAgg(ad) || IsRowIdMinMaxCol(ad.val_col))) {
            return false;
        }
    }
    return true;
}

inline PreAggLayout PlanPreAggLayoutCommon(uint32_t num_aggs, const uint8_t *modes,
                                           const uint32_t *words, bool has_min, int8_t first_cstar,
                                           uint64_t est_ndv, uint32_t extra_slots, bool is_128,
                                           uint32_t prog_bytes, uint32_t max_dyn_bytes,
                                           uint32_t generic_meta_bytes = 0u) {
    PreAggLayout lay{};
    if (num_aggs == 0u || num_aggs > kPreAggMaxAggs || est_ndv == 0ULL ||
        est_ndv > kPreAggMaxNdv || prog_bytes >= max_dyn_bytes) {
        return lay;
    }
    uint32_t wps = 0u;
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        lay.agg_mode[a] = modes[a];
        lay.agg_off[a] = static_cast<uint16_t>(wps);
        wps += words[a];
    }
    if (wps == 0u) return lay;
    lay.wps = wps;
    lay.extra_slots = (is_128 || generic_meta_bytes > 0u) ? 0u : extra_slots;
    lay.first_cstar = first_cstar;
    lay.has_min = has_min;
    lay.prog_bytes = prog_bytes;

    auto bytes_for = [&](uint32_t reps, uint32_t cap) -> uint32_t {
        const uint32_t stride = cap + lay.extra_slots;
        const uint32_t total = reps * stride;
        const uint64_t meta_b =
            (generic_meta_bytes > 0u)
                ? (static_cast<uint64_t>(total) * static_cast<uint64_t>(generic_meta_bytes))
                : (is_128 ? (static_cast<uint64_t>(total) * 24ULL)
                          : (static_cast<uint64_t>(reps * cap) * 8ULL +
                             static_cast<uint64_t>(total) * 4ULL));
        const uint64_t pool_b = static_cast<uint64_t>(total) * wps * 8ULL;
        const uint64_t tot = static_cast<uint64_t>(prog_bytes) + meta_b + pool_b;
        const uint64_t aligned = (tot + 15ULL) & ~15ULL;
        return (aligned > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(aligned);
    };

    const uint32_t avail = max_dyn_bytes;
    // Dynamic-SMEM-bounded replication ladder (8x -> 4x -> 2x -> 1x): eliminates cross-warp
    // SMEM atomic contention under heavy-hitter skew while degrading cleanly when SMEM-bound.
    auto try_reps = [&](uint32_t reps, uint32_t max_ndv, uint32_t cap_lo, uint32_t cap_hi) -> bool {
        if (est_ndv > max_ndv) return false;
        uint32_t want = static_cast<uint32_t>(NextPow2(std::max<uint64_t>(cap_lo, est_ndv * 2ULL)));
        if (want > cap_hi) want = cap_hi;
        for (uint32_t cap = want; cap >= cap_lo; cap >>= 1u) {
            if (reps > 1u && cap < est_ndv) break;
            const uint32_t nb = bytes_for(reps, cap);
            if (nb <= avail) {
                lay.num_reps = reps;
                lay.smem_cap = cap;
                lay.stride_slots = cap + lay.extra_slots;
                lay.total_slots = lay.num_reps * lay.stride_slots;
                lay.dyn_smem_bytes = nb;
                lay.valid = true;
                return true;
            }
        }
        return false;
    };
    if (kAggCombMaxWaveReps >= 8u && try_reps(8u, kPreAggTier1MaxNdv, 16u, 64u)) return lay;
    if (try_reps(4u, 128u, 16u, 256u)) return lay;
    if (try_reps(2u, 256u, 32u, 512u)) return lay;
    const uint32_t max_cap = (is_128 || generic_meta_bytes > 0u) ? 1024u : 2048u;
    (void)try_reps(1u, kPreAggMaxNdv, 64u, max_cap);
    return lay;
}

inline PreAggLayout PlanPreAggLayoutFlat(const GaggAggSet &aggs, uint64_t num_rows,
                                         uint64_t est_ndv, uint32_t extra_slots, bool is_128,
                                         uint32_t generic_meta_bytes = 0u) {
    if (!CanUsePreAggFlatAggs(aggs)) return PreAggLayout{};
    const bool narrow_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    const int8_t fc = LocalFindFirstUnfilteredCstar(aggs);
    uint8_t modes[kPreAggMaxAggs]{};
    uint32_t words[kPreAggMaxAggs]{};
    bool has_min = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        modes[a] = LocalCombModeForAgg(aggs.aggs[a], narrow_ok, fc);
        words[a] = LocalCombWordsForAgg(aggs.aggs[a], narrow_ok, fc);
        if (aggs.aggs[a].agg_op == TENZZA_AGG_OP_MIN) has_min = true;
    }
    return PlanPreAggLayoutCommon(aggs.num_aggs, modes, words, has_min, fc, est_ndv, extra_slots,
                                  is_128, 0u, kPreAggMaxDynBytesFlat, generic_meta_bytes);
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Device Helpers: SMEM Slot Lookup, Accumulation, Spill-to-Global, & Exit Merge
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t PreAggLookupInsertInline64Smem(
    uint64_t *rep_keys, uint32_t *rep_rep, uint32_t smem_cap, uint64_t key, bool key_is_null,
    uint32_t row, bool track_min_rep = false) {
    if (key_is_null) {
        const uint32_t ls = smem_cap + 1u;
        if (track_min_rep) {
            AtomicMinInlineRep(&rep_rep[ls], row);
        } else if (*reinterpret_cast<const volatile uint32_t *>(&rep_rep[ls]) == kEmptyRowId) {
            (void)atomicCAS(&rep_rep[ls], kEmptyRowId, row);
        }
        return ls;
    }
    if (key == kEmptyInlineKey) {
        const uint32_t ls = smem_cap;
        if (track_min_rep) {
            AtomicMinInlineRep(&rep_rep[ls], row);
        } else if (*reinterpret_cast<const volatile uint32_t *>(&rep_rep[ls]) == kEmptyRowId) {
            (void)atomicCAS(&rep_rep[ls], kEmptyRowId, row);
        }
        return ls;
    }
    const uint32_t mask = smem_cap - 1u;
    uint32_t s = static_cast<uint32_t>(SplitMix64(key)) & mask;
    #pragma unroll
    for (uint32_t step = 0u; step < kPreAggProbeSteps; ++step) {
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&rep_keys[s]);
        if (cur == key) {
            if (track_min_rep) AtomicMinInlineRep(&rep_rep[s], row);
            return s;
        }
        if (cur == kEmptyInlineKey) {
            const uint64_t prev = AtomicCasU64(&rep_keys[s], kEmptyInlineKey, key);
            if (prev == kEmptyInlineKey) {
                if (track_min_rep) AtomicMinInlineRep(&rep_rep[s], row);
                else rep_rep[s] = row;
                return s;
            }
            if (prev == key) {
                if (track_min_rep) AtomicMinInlineRep(&rep_rep[s], row);
                return s;
            }
        }
        s = (s + 1u) & mask;
    }
    return kEmptyRowId; // SMEM full/collision: caller spills this row to global HT
}

__device__ __forceinline__ uint32_t PreAggProbeGlobalInline64(
    uint64_t *d_inline_keys, uint32_t *d_inline_rep, uint64_t ht_cap, uint64_t max_probe,
    uint64_t key, bool key_is_null, uint32_t rep_row, uint32_t *d_need_grow,
    bool track_min_rep = false) {
    if (key_is_null) {
        const uint32_t null_slot = static_cast<uint32_t>(ht_cap + 1ULL);
        if (track_min_rep) {
            AtomicMinInlineRep(&d_inline_rep[null_slot], rep_row);
        } else if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) == kEmptyRowId) {
            (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, rep_row);
        }
        return null_slot;
    }
    if (key == kEmptyInlineKey) {
        const uint32_t sent_slot = static_cast<uint32_t>(ht_cap);
        if (track_min_rep) {
            AtomicMinInlineRep(&d_inline_rep[sent_slot], rep_row);
        } else if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sent_slot]) == kEmptyRowId) {
            (void)atomicCAS(&d_inline_rep[sent_slot], kEmptyRowId, rep_row);
        }
        return sent_slot;
    }
    const uint64_t cap_mask = ht_cap - 1ULL;
    uint64_t sl = SplitMix64(key) & cap_mask;
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&d_inline_keys[sl]);
        if (cur == key) {
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], rep_row);
            return static_cast<uint32_t>(sl);
        }
        if (cur == kEmptyInlineKey) {
            const uint64_t prev = AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
            if (prev == kEmptyInlineKey) {
                if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], rep_row);
                else d_inline_rep[sl] = rep_row;
                return static_cast<uint32_t>(sl);
            }
            if (prev == key) {
                if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], rep_row);
                return static_cast<uint32_t>(sl);
            }
        }
        sl = (sl + 1ULL) & cap_mask;
    }
    atomicOr(d_need_grow, 1u);
    return kEmptyRowId;
}

template <bool kShortStr = false>
__device__ __forceinline__ uint32_t PreAggLookupInsertInline128Smem(
    const GaggKeySet &keys, const InlineKeyPackPlan &kp, uint64_t *rep_ent, uint64_t *rep_k0,
    uint64_t *rep_k1, uint32_t smem_cap, uint64_t k0, uint64_t k1, uint32_t row,
    bool track_min_rep = false, const ShortStrCompositePlan *sp_or_null = nullptr) {
    (void)kp;
    (void)sp_or_null;
    uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
    h64 = CombineHash64(h64, SplitMix64(k1));
    if (h64 == 0ULL) h64 = 1ULL;
    const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
    const uint64_t desired_pending =
        (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(row);
    const uint32_t mask = smem_cap - 1u;
    uint32_t s = static_cast<uint32_t>(h64) & mask;
    #pragma unroll
    for (uint32_t step = 0u; step < kPreAggProbeSteps; ++step) {
        uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&rep_ent[s]);
        if (cur == kEmptyEntryU64) {
            const uint64_t prev = AtomicCasU64(&rep_ent[s], kEmptyEntryU64, desired_pending);
            if (prev == kEmptyEntryU64) {
                (void)atomicExch(reinterpret_cast<unsigned long long *>(&rep_k0[s]),
                                 static_cast<unsigned long long>(k0));
                (void)atomicExch(reinterpret_cast<unsigned long long *>(&rep_k1[s]),
                                 static_cast<unsigned long long>(k1));
                __threadfence_block();
                AtomicOrU64(&rep_ent[s], 1ULL << 32u);
                return s;
            }
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 33u) == tag31) {
            if (((cur >> 32u) & 1ULL) != 0ULL) {
                __threadfence_block();
                if (*reinterpret_cast<const volatile uint64_t *>(&rep_k0[s]) == k0 &&
                    *reinterpret_cast<const volatile uint64_t *>(&rep_k1[s]) == k1) {
                    if (track_min_rep) AtomicMinEntryRowU64(&rep_ent[s], row);
                    return s;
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
                    if (track_min_rep) AtomicMinEntryRowU64(&rep_ent[s], row);
                    return s;
                }
            }
        }
        s = (s + 1u) & mask;
    }
    return kEmptyRowId;
}

__device__ __forceinline__ uint32_t PreAggLookupInsertGenericSmem(
    const GaggKeySet &keys, uint64_t *rep_ent, uint64_t *rep_h64, uint32_t smem_cap, uint64_t h64,
    uint32_t row, const VNativeSegCursor &seg_cur, bool track_min_rep = false) {
    const uint32_t tag32 = static_cast<uint32_t>(h64 >> 32u);
    const uint64_t desired = (static_cast<uint64_t>(tag32) << 32u) | static_cast<uint64_t>(row);
    const uint32_t mask = smem_cap - 1u;
    uint32_t s = static_cast<uint32_t>(h64) & mask;
    #pragma unroll
    for (uint32_t step = 0u; step < kPreAggProbeSteps; ++step) {
        uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&rep_ent[s]);
        if (cur == kEmptyEntryU64) {
            const uint64_t prev = AtomicCasU64(&rep_ent[s], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) {
                rep_h64[s] = h64;
                return s;
            }
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 32u) == tag32) {
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (FastKeyTuplesEqualWithCursor(keys, crow, row, seg_cur)) {
                if (track_min_rep && row < crow) AtomicMinEntryRowU64(&rep_ent[s], row);
                return s;
            }
        }
        s = (s + 1u) & mask;
    }
    return kEmptyRowId;
}

__device__ __forceinline__ void PreAggAccumScalarSmem(
    uint8_t op, uint8_t is_iavg, uint8_t mode, SmemWord64 *s_pool, uint32_t base, uint32_t idx,
    uint32_t total_slots, uint64_t lo_ok, int64_t hi, double d_val, uint64_t mm_tag = 1ULL,
    uint64_t cnt = 1ULL, uint64_t ext = 0ULL, bool has_ext = false) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
        AtomicAddU64(&s_pool[base + idx].u, cnt);
        return;
    }
    if (mode == kLocalCombNarrowShareCstar) {
        if (lo_ok != 0ULL) AtomicAddU64(&s_pool[base + idx].u, lo_ok);
        return;
    }
    if (mode == kLocalCombNarrow2W) {
        if (lo_ok != 0ULL) AtomicAddU64(&s_pool[base + idx].u, lo_ok);
        uint64_t *cp = &s_pool[base + total_slots + idx].u;
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(cp, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(cp) == 0ULL) AtomicAddU64(cp, 1ULL);
        return;
    }
    if (mode == kLocalCombF64ShareCstar) {
        AtomicAddF64(&s_pool[base + idx].d, d_val);
        return;
    }
    if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        AtomicAddI128Checked(&s_pool[base + idx].u, &s_pool[base + total_slots + idx].u,
                             &s_pool[base + 2u * total_slots + idx].u,
                             tenzza::runtime::semantics::SignedI128{lo_ok, hi});
        if (has_ext) {
            const uint64_t sgn = (hi < 0) ? ~0ULL : 0ULL;
            if (ext != sgn) AtomicAddU64(&s_pool[base + 2u * total_slots + idx].u, ext - sgn);
        }
        uint64_t *cp = &s_pool[base + 3u * total_slots + idx].u;
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(cp, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(cp) == 0ULL) AtomicAddU64(cp, 1ULL);
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        AtomicAddF64(&s_pool[base + idx].d, d_val);
        uint64_t *cp = &s_pool[base + total_slots + idx].u;
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(cp, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(cp) == 0ULL) AtomicAddU64(cp, 1ULL);
    } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
        uint64_t *vp = &s_pool[base + idx].u;
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(vp);
        if (op == TENZZA_AGG_OP_MIN) { if (lo_ok < cur) AtomicMinU64(vp, lo_ok); }
        else { if (lo_ok > cur) AtomicMaxU64(vp, lo_ok); }
        AtomicUpdateMinMaxTag(&s_pool[base + total_slots + idx].u, mm_tag);
    }
}

__device__ __forceinline__ void PreAggAccumScalarGlobal(
    uint8_t op, uint8_t is_iavg, const AggSoaPtrs &p, uint32_t gslot,
    uint64_t lo_ok, int64_t hi, double d_val, uint64_t mm_tag = 1ULL,
    uint64_t cnt = 1ULL, uint64_t ext = 0ULL, bool has_ext = false) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
        AtomicAddU64(&p.u64_a[gslot], cnt);
    } else if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        AtomicAddI128Checked(&p.u64_a[gslot], &p.u64_b[gslot], &p.u64_c[gslot],
                             tenzza::runtime::semantics::SignedI128{lo_ok, hi});
        if (has_ext) {
            const uint64_t sgn = (hi < 0) ? ~0ULL : 0ULL;
            if (ext != sgn) AtomicAddU64(&p.u64_c[gslot], ext - sgn);
        }
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_d[gslot], cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[gslot]) == 0ULL) {
            AtomicAddU64(&p.u64_d[gslot], 1ULL);
        }
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        AtomicAddF64(&p.f64_a[gslot], d_val);
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_b[gslot], cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[gslot]) == 0ULL) {
            AtomicAddU64(&p.u64_b[gslot], 1ULL);
        }
    } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&p.u64_a[gslot]);
        if (op == TENZZA_AGG_OP_MIN) { if (lo_ok < cur) AtomicMinU64(&p.u64_a[gslot], lo_ok); }
        else { if (lo_ok > cur) AtomicMaxU64(&p.u64_a[gslot], lo_ok); }
        AtomicUpdateMinMaxTag(&p.u64_b[gslot], mm_tag);
    }
}

__device__ __forceinline__ void PreAggMergeSlotToGlobalSoa(
    uint32_t num_aggs, const uint8_t *agg_ops, const uint8_t *agg_is_iavg,
    const uint8_t *agg_modes, const uint16_t *agg_offs, int8_t first_cstar,
    const SmemWord64 *s_pool, uint32_t idx, uint32_t total_slots,
    const AggSoaSet &slot_soa, uint32_t gslot) {
    const uint64_t cstar_cnt =
        (first_cstar >= 0)
            ? s_pool[static_cast<uint32_t>(agg_offs[first_cstar]) * total_slots + idx].u
            : 0ULL;
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const uint8_t op = agg_ops[a];
        const uint8_t is_iavg = agg_is_iavg[a];
        const uint8_t mode = agg_modes[a];
        const uint32_t base = static_cast<uint32_t>(agg_offs[a]) * total_slots;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
            const uint64_t c = s_pool[base + idx].u;
            if (c != 0ULL) AtomicAddU64(&p.u64_a[gslot], c);
        } else if (mode == kLocalCombNarrowShareCstar || mode == kLocalCombNarrow2W) {
            const uint64_t c = (mode == kLocalCombNarrowShareCstar)
                                   ? cstar_cnt
                                   : s_pool[base + total_slots + idx].u;
            if (c != 0ULL) {
                const int64_t s64 = static_cast<int64_t>(s_pool[base + idx].u);
                AtomicAddI128Checked(&p.u64_a[gslot], &p.u64_b[gslot], &p.u64_c[gslot],
                                     tenzza::runtime::semantics::MakeI128FromI64(s64));
                if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_d[gslot], c);
                else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[gslot]) == 0ULL) {
                    AtomicAddU64(&p.u64_d[gslot], 1ULL);
                }
            }
        } else if (mode == kLocalCombF64ShareCstar) {
            if (cstar_cnt != 0ULL) {
                AtomicAddF64(&p.f64_a[gslot], s_pool[base + idx].d);
                if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_b[gslot], cstar_cnt);
                else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[gslot]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[gslot], 1ULL);
                }
            }
        } else if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
            const uint64_t c = s_pool[base + 3u * total_slots + idx].u;
            if (c != 0ULL) {
                const uint64_t lo = s_pool[base + idx].u;
                const uint64_t hi_u = s_pool[base + total_slots + idx].u;
                const uint64_t ext = s_pool[base + 2u * total_slots + idx].u;
                AtomicAddI128Checked(
                    &p.u64_a[gslot], &p.u64_b[gslot], &p.u64_c[gslot],
                    tenzza::runtime::semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                const uint64_t sgn = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                if (ext != sgn) AtomicAddU64(&p.u64_c[gslot], ext - sgn);
                if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_d[gslot], c);
                else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[gslot]) == 0ULL) {
                    AtomicAddU64(&p.u64_d[gslot], 1ULL);
                }
            }
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
            const uint64_t c = s_pool[base + total_slots + idx].u;
            if (c != 0ULL) {
                AtomicAddF64(&p.f64_a[gslot], s_pool[base + idx].d);
                if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_b[gslot], c);
                else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[gslot]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[gslot], 1ULL);
                }
            }
        } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            const uint64_t c = s_pool[base + total_slots + idx].u;
            if (c != 0ULL) {
                const uint64_t ok = s_pool[base + idx].u;
                if (op == TENZZA_AGG_OP_MIN) AtomicMinU64(&p.u64_a[gslot], ok);
                else AtomicMaxU64(&p.u64_a[gslot], ok);
                AtomicUpdateMinMaxTag(&p.u64_b[gslot], c);
            }
        }
    }
}

template <bool kValXform>
__device__ __forceinline__ void PreAggAccumFlatRow(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const uint8_t *s_agg_mode,
    const uint16_t *s_agg_off, SmemWord64 *s_pool, uint32_t smem_idx, uint32_t total_slots,
    bool in_smem, uint32_t gslot, uint32_t row, uint32_t skip_cstar_mask,
    uint32_t &vlen_seg_hint) {
    const AggWarpMask am = AggWarpActiveMask();
    const uint32_t match_key = in_smem ? smem_idx : (0x80000000u | gslot);
    const AggWarpMask peer = AggWarpMatchAnyU32(am, match_key);
    const bool is_leader = AggWarpPeerIsLeader(peer);
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (((skip_cstar_mask >> a) & 1u) != 0u) continue;
        const GaggAggDesc &ad = aggs.aggs[a];
        const bool pass_filt = (ad.has_filter == 0u || RowIsValid(ad.filter_bits, row));
        const uint8_t op = static_cast<uint8_t>(ad.agg_op);
        if (op == TENZZA_AGG_OP_COUNT_STAR) {
            const uint64_t cnt = AggWarpPeerReduceSumU64(peer, pass_filt ? 1ULL : 0ULL);
            if (is_leader && cnt != 0ULL) {
                if (in_smem) {
                    AtomicAddU64(
                        &s_pool[static_cast<uint32_t>(s_agg_off[a]) * total_slots + smem_idx].u,
                        cnt);
                } else {
                    AtomicAddU64(&slot_soa.ptrs[a].u64_a[gslot], cnt);
                }
            }
            continue;
        }
        bool has_val = pass_filt;
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if (has_val) {
            if constexpr (kValXform) {
                if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                    vlen = LoadVarcharTransformedLenLeafDev(ad.val_col, row, vlen_seg_hint);
                    if (vlen < 0LL) has_val = false;
                    else has_vlen = true;
                }
            }
            if (has_val && !has_vlen && !ColRowValidFixed(ad.val_col, row)) has_val = false;
        }

        if (op == TENZZA_AGG_OP_COUNT) {
            const uint64_t cnt = AggWarpPeerReduceSumU64(peer, has_val ? 1ULL : 0ULL);
            if (is_leader && cnt != 0ULL) {
                if (in_smem) {
                    PreAggAccumScalarSmem(op, ad.is_int_avg, s_agg_mode[a], s_pool,
                                          static_cast<uint32_t>(s_agg_off[a]) * total_slots,
                                          smem_idx, total_slots, 0ULL, 0LL, 0.0, 1ULL, cnt);
                } else {
                    PreAggAccumScalarGlobal(op, ad.is_int_avg, slot_soa.ptrs[a], gslot,
                                            0ULL, 0LL, 0.0, 1ULL, cnt);
                }
            }
        } else if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
            uint64_t lo = 0ULL, ext = 0ULL, cnt = 0ULL;
            int64_t hi = 0LL;
            if (has_val) {
                const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                        : LoadNumericAsI128Fixed(ad.val_col, row);
                lo = v.lo; hi = v.hi; ext = (hi < 0) ? ~0ULL : 0ULL; cnt = 1ULL;
            }
            AggWarpPeerReduceSumI192(peer, lo, hi, ext, cnt);
            if (is_leader && cnt != 0ULL) {
                if (in_smem) {
                    PreAggAccumScalarSmem(op, ad.is_int_avg, s_agg_mode[a], s_pool,
                                          static_cast<uint32_t>(s_agg_off[a]) * total_slots,
                                          smem_idx, total_slots, lo, hi, 0.0, 1ULL, cnt, ext, true);
                } else {
                    PreAggAccumScalarGlobal(op, ad.is_int_avg, slot_soa.ptrs[a], gslot,
                                            lo, hi, 0.0, 1ULL, cnt, ext, true);
                }
            }
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
            double dv = 0.0;
            uint64_t cnt = 0ULL;
            if (has_val) {
                dv = has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
                cnt = 1ULL;
            }
            AggWarpPeerReduceSumF64(peer, dv, cnt);
            if (is_leader && cnt != 0ULL) {
                if (in_smem) {
                    PreAggAccumScalarSmem(op, ad.is_int_avg, s_agg_mode[a], s_pool,
                                          static_cast<uint32_t>(s_agg_off[a]) * total_slots,
                                          smem_idx, total_slots, 0ULL, 0LL, dv, 1ULL, cnt);
                } else {
                    PreAggAccumScalarGlobal(op, ad.is_int_avg, slot_soa.ptrs[a], gslot,
                                            0ULL, 0LL, dv, 1ULL, cnt);
                }
            }
        } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            const bool is_min = (op == TENZZA_AGG_OP_MIN);
            uint64_t lo_ok = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
            uint64_t mm_tag = 0ULL;
            if (has_val) {
                lo_ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                 : EncodeTotalOrderKey64Fixed(ad.val_col, row);
                mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTagFixed(ad.val_col, row);
            }
            AggWarpPeerReduceMinMaxU64(peer, lo_ok, mm_tag, is_min);
            if (is_leader && mm_tag != 0ULL) {
                if (in_smem) {
                    PreAggAccumScalarSmem(op, ad.is_int_avg, s_agg_mode[a], s_pool,
                                          static_cast<uint32_t>(s_agg_off[a]) * total_slots,
                                          smem_idx, total_slots, lo_ok, 0LL, 0.0, mm_tag);
                } else {
                    PreAggAccumScalarGlobal(op, ad.is_int_avg, slot_soa.ptrs[a], gslot,
                                            lo_ok, 0LL, 0.0, mm_tag);
                }
            }
        }
    }
}

// Stack-free in-place InlineKeyPackPlan builder (writes directly to __shared__ without local
// vbits/needs_vb arrays or return-by-value struct, eliminating ~200B per-thread stack frames).
__device__ __forceinline__ void BuildInlineKeyPackPlanInPlace(const GaggKeySet &keys,
                                                              InlineKeyPackPlan &p) {
    p.mode = 0u;
    p.fast_kind = 0u;
    p.num_keys = 0u;
    p.has_vdict = 0u;
    for (uint32_t k = 0u; k < TENZZA_AGG_MAX_KEYS; ++k) {
        p.word_idx[k] = 0u;
        p.val_shift[k] = 0u;
        p.val_bits[k] = 0u;
        p.valid_word[k] = 0xFFu;
        p.valid_bit[k] = 0u;
    }
    if (keys.num_keys == 0u || keys.num_keys > TENZZA_AGG_MAX_KEYS) return;
    p.num_keys = static_cast<uint8_t>(keys.num_keys);

    if (keys.num_keys == 1u) {
        const GaggDeviceCol &c0 = keys.cols[0];
        if (c0.has_nulls == 0u && c0.is_flex_varchar == 0u && c0.data != nullptr &&
            IsFixed64EncodableDType(c0.dtype)) {
            p.mode = 1u;
            p.fast_kind = 1u;
            p.val_bits[0] = 64u;
            return;
        }
    }
    if (keys.num_keys == 2u && CanPackKeyAsU32(keys.cols[0]) && CanPackKeyAsU32(keys.cols[1])) {
        p.mode = 1u;
        p.fast_kind = 2u;
        p.val_shift[0] = 32u;
        p.val_bits[0] = 32u;
        p.val_bits[1] = 32u;
        return;
    }

    uint32_t needs_vb_mask = 0u;
    uint32_t total_bits = 0u;
    uint8_t any_vdict = 0u;
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &c = keys.cols[k];
        const uint32_t vb = InlineKeyColValBits(c);
        if (vb == 0u) return;
        p.val_bits[k] = static_cast<uint8_t>(vb);
        if (c.is_flex_varchar == 2u) any_vdict = 1u;
        const uint32_t nv = (c.is_flex_varchar == 0u && c.has_nulls != 0u) ? 1u : 0u;
        if (nv != 0u) needs_vb_mask |= (1u << k);
        total_bits += vb + nv;
    }
    p.has_vdict = any_vdict;

    if (total_bits <= 64u) {
        uint32_t bit = 0u;
        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
            p.word_idx[k] = 0u;
            p.val_shift[k] = static_cast<uint8_t>(bit);
            bit += static_cast<uint32_t>(p.val_bits[k]);
            if ((needs_vb_mask & (1u << k)) != 0u) {
                p.valid_word[k] = 0u;
                p.valid_bit[k] = static_cast<uint8_t>(bit);
                ++bit;
            }
        }
        p.mode = 1u;
        return;
    }

    if (keys.num_keys == 2u && any_vdict == 0u && needs_vb_mask == 0u) {
        p.mode = 2u;
        p.fast_kind = 3u;
        p.word_idx[0] = 0u;
        p.val_shift[0] = 0u;
        p.val_bits[0] = 64u;
        p.word_idx[1] = 1u;
        p.val_shift[1] = 0u;
        p.val_bits[1] = 64u;
        return;
    }

    if (total_bits <= 128u) {
        uint32_t used0 = 0u;
        uint32_t used1 = 0u;
        for (uint32_t sz = 64u; sz != 0u; sz = (sz > 8u) ? (sz >> 1u) : ((sz == 8u) ? 1u : 0u)) {
            for (uint32_t k = 0u; k < keys.num_keys; ++k) {
                if (static_cast<uint32_t>(p.val_bits[k]) != sz) continue;
                if (used0 + sz <= 64u) {
                    p.word_idx[k] = 0u;
                    p.val_shift[k] = static_cast<uint8_t>(used0);
                    used0 += sz;
                } else if (used1 + sz <= 64u) {
                    p.word_idx[k] = 1u;
                    p.val_shift[k] = static_cast<uint8_t>(used1);
                    used1 += sz;
                } else {
                    return;
                }
            }
        }
        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
            if ((needs_vb_mask & (1u << k)) == 0u) continue;
            if (used0 < 64u) {
                p.valid_word[k] = 0u;
                p.valid_bit[k] = static_cast<uint8_t>(used0++);
            } else if (used1 < 64u) {
                p.valid_word[k] = 1u;
                p.valid_bit[k] = static_cast<uint8_t>(used1++);
            } else {
                return;
            }
        }
        p.mode = 2u;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Flat Inline64 Block-Local Key-Indexed SMEM Pre-Aggregator
// ---------------------------------------------------------------------------

template <bool kPair32, bool kValXform>
__launch_bounds__(256, 2)
__global__ void A4SmemPreAggInline64Kernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *__restrict__ d_row_ids_or_null,
    uint64_t num_rows, uint64_t *__restrict__ d_inline_keys, uint32_t *__restrict__ d_inline_rep,
    AggSoaSet slot_soa, uint64_t ht_cap, uint64_t max_probe, uint32_t num_reps, uint32_t smem_cap,
    uint32_t extra_slots, uint32_t wps, uint8_t allow_null_key, uint32_t *__restrict__ d_need_grow,
    const volatile uint32_t *d_abort_flag = nullptr) {
    extern __shared__ uint4 s_dyn_u4[];
    __shared__ uint8_t s_agg_ops[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_iavg[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_mode[kPreAggMaxAggs];
    __shared__ uint16_t s_agg_off[kPreAggMaxAggs];
    __shared__ std::conditional_t<kPair32, GaggKeySet, uint32_t> s_keyset;
    __shared__ std::conditional_t<kPair32, InlineKeyPackPlan, uint32_t> s_kp;

    const uint32_t tid = threadIdx.x;
    if constexpr (kPair32) {
        if (tid == 0u) {
            s_keyset = keys;
            BuildInlineKeyPackPlanInPlace(s_keyset, s_kp);
        }
    }
    const uint32_t stride_slots = smem_cap + extra_slots;
    const uint32_t total_slots = num_reps * stride_slots;
    const bool narrow_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(aggs);

    auto *s_keys = reinterpret_cast<uint64_t *>(s_dyn_u4);
    auto *s_pool = reinterpret_cast<SmemWord64 *>(s_keys + num_reps * smem_cap);
    auto *s_rep = reinterpret_cast<uint32_t *>(s_pool + total_slots * wps);

    uint32_t cstar_mask = 0u;
    bool has_min = false;
    {
        uint32_t off = 0u;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const uint8_t mode = LocalCombModeForAgg(ad, narrow_ok, first_cstar);
            const uint32_t w = LocalCombWordsForAgg(ad, narrow_ok, first_cstar);
            if (tid == 0u) {
                s_agg_ops[a] = static_cast<uint8_t>(ad.agg_op);
                s_agg_iavg[a] = ad.is_int_avg;
                s_agg_mode[a] = mode;
                s_agg_off[a] = static_cast<uint16_t>(off);
            }
            off += w;
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR && ad.has_filter == 0u) {
                cstar_mask |= (1u << a);
            }
            if (ad.agg_op == TENZZA_AGG_OP_MIN) has_min = true;
        }
    }
    for (uint32_t i = tid; i < num_reps * smem_cap; i += kBlockThreads) s_keys[i] = kEmptyInlineKey;
    for (uint32_t i = tid; i < total_slots * wps; i += kBlockThreads) s_pool[i].u = 0ULL;
    for (uint32_t i = tid; i < total_slots; i += kBlockThreads) s_rep[i] = kEmptyRowId;
    __syncthreads();
    if (has_min) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            if (s_agg_ops[a] == TENZZA_AGG_OP_MIN) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t i = tid; i < total_slots; i += kBlockThreads) s_pool[base + i].u = ~0ULL;
            }
        }
        __syncthreads();
    }

    const uint32_t my_rep = AggCombSubRepId(num_reps);
    uint64_t *my_keys = s_keys + my_rep * smem_cap;
    uint32_t *my_rep_arr = s_rep + my_rep * stride_slots;
    const uint32_t my_idx_base = my_rep * stride_slots;

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const bool track_min_rep = KeysHaveFloatDType(keys);
    bool has_prev = false, prev_is_null = false, prev_in_smem = false;
    uint64_t prev_key = 0ULL, prev_cstar_run = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;

    auto flush_cstar = [&]() {
        if (prev_cstar_run == 0ULL) return;
        const AggWarpMask am = AggWarpActiveMask();
        const uint32_t mk = prev_in_smem ? prev_slot : (0x80000000u | prev_slot);
        const AggWarpMask peer = AggWarpMatchAnyU32(am, mk);
        const uint64_t sum_c = AggWarpPeerReduceSumU64(peer, prev_cstar_run);
        prev_cstar_run = 0ULL;
        if (!AggWarpPeerIsLeader(peer) || sum_c == 0ULL) return;
        for (uint32_t m = cstar_mask; m != 0u; m &= (m - 1u)) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            if (prev_in_smem) {
                AtomicAddU64(&s_pool[static_cast<uint32_t>(s_agg_off[a]) * total_slots + prev_slot].u,
                             sum_c);
            } else {
                AtomicAddU64(&slot_soa.ptrs[a].u64_a[prev_slot], sum_c);
            }
        }
    };

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if (((iter & 31u) == 0u &&
             *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) ||
            (iter > 0u && (iter & 1023u) == 0u &&
             tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const bool key_is_null =
            (allow_null_key != 0u && !kPair32 && !ColRowValidFixed(keys.cols[0], r));
        uint64_t key = 0ULL;
        if (!key_is_null) {
            if constexpr (kPair32) {
                key = LoadInlineFixed64KeyWithPlan(s_keyset, s_kp, r);
            } else {
                key = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
            }
        }

        bool in_smem = false;
        uint32_t slot = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            in_smem = prev_in_smem;
            slot = prev_slot;
            if (track_min_rep) {
                AtomicMinInlineRep(in_smem ? &s_rep[slot] : &d_inline_rep[slot], r);
            }
        } else {
            if (has_prev) flush_cstar();
            const uint32_t ls = PreAggLookupInsertInline64Smem(
                my_keys, my_rep_arr, smem_cap, key, key_is_null, r, track_min_rep);
            if (ls != kEmptyRowId) {
                in_smem = true;
                slot = my_idx_base + ls;
            } else {
                slot = PreAggProbeGlobalInline64(d_inline_keys, d_inline_rep, ht_cap, max_probe,
                                                 key, key_is_null, r, d_need_grow, track_min_rep);
                if (slot == kEmptyRowId) break;
                in_smem = false;
            }
            has_prev = true;
            prev_is_null = key_is_null;
            prev_key = key;
            prev_in_smem = in_smem;
            prev_slot = slot;
        }
        if (cstar_mask != 0u) ++prev_cstar_run;
        PreAggAccumFlatRow<kValXform>(aggs, slot_soa, s_agg_mode, s_agg_off, s_pool,
                                      in_smem ? slot : 0u, total_slots, in_smem,
                                      in_smem ? 0u : slot, r, cstar_mask, vlen_seg_hint);
    }
    if (has_prev) flush_cstar();
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;

    for (uint32_t idx = tid; idx < total_slots; idx += kBlockThreads) {
        const uint32_t rep = idx / stride_slots;
        const uint32_t ls = idx - rep * stride_slots;
        uint64_t key = 0ULL;
        bool is_null = false;
        uint32_t rep_row = s_rep[idx];
        if (ls < smem_cap) {
            key = s_keys[rep * smem_cap + ls];
            if (key == kEmptyInlineKey) continue;
        } else {
            if (rep_row == kEmptyRowId) continue;
            if (ls == smem_cap) key = kEmptyInlineKey;
            else is_null = true;
        }
        const uint32_t gslot = PreAggProbeGlobalInline64(
            d_inline_keys, d_inline_rep, ht_cap, max_probe, key, is_null, rep_row, d_need_grow,
            track_min_rep);
        if (gslot == kEmptyRowId) continue;
        PreAggMergeSlotToGlobalSoa(aggs.num_aggs, s_agg_ops, s_agg_iavg, s_agg_mode, s_agg_off,
                                   first_cstar, s_pool, idx, total_slots, slot_soa, gslot);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Flat Inline128 Block-Local Key-Indexed SMEM Pre-Aggregator
// ---------------------------------------------------------------------------

template <bool kValXform, bool kShortStr = false>
__launch_bounds__(256, 2)
__global__ void A4SmemPreAggInline128Kernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *__restrict__ d_row_ids_or_null,
    uint64_t num_rows, uint64_t *__restrict__ d_entries, uint64_t *__restrict__ d_k0,
    uint64_t *__restrict__ d_k1, AggSoaSet slot_soa, uint64_t cap_mask, uint64_t max_probe,
    uint32_t num_reps, uint32_t smem_cap, uint32_t wps, uint32_t *__restrict__ d_need_grow,
    const volatile uint32_t *d_abort_flag = nullptr,
    ShortStrCompositePlan short_plan = {}, uint32_t *__restrict__ d_str_overflow = nullptr) {
    extern __shared__ uint4 s_dyn_u4[];
    __shared__ uint8_t s_agg_ops[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_iavg[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_mode[kPreAggMaxAggs];
    __shared__ uint16_t s_agg_off[kPreAggMaxAggs];
    __shared__ GaggKeySet s_keyset;
    __shared__ InlineKeyPackPlan s_kp;
    __shared__ ShortStrCompositePlan s_sp;
    (void)short_plan;
    (void)d_str_overflow;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_keyset = keys;
        if constexpr (kShortStr) s_sp = short_plan;
        else BuildInlineKeyPackPlanInPlace(s_keyset, s_kp);
    }
    const uint32_t total_slots = num_reps * smem_cap;
    const bool narrow_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(aggs);

    auto *s_ent = reinterpret_cast<uint64_t *>(s_dyn_u4);
    auto *s_k0 = s_ent + total_slots;
    auto *s_k1 = s_k0 + total_slots;
    auto *s_pool = reinterpret_cast<SmemWord64 *>(s_k1 + total_slots);

    uint32_t cstar_mask = 0u;
    bool has_min = false;
    {
        uint32_t off = 0u;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const uint8_t mode = LocalCombModeForAgg(ad, narrow_ok, first_cstar);
            const uint32_t w = LocalCombWordsForAgg(ad, narrow_ok, first_cstar);
            if (tid == 0u) {
                s_agg_ops[a] = static_cast<uint8_t>(ad.agg_op);
                s_agg_iavg[a] = ad.is_int_avg;
                s_agg_mode[a] = mode;
                s_agg_off[a] = static_cast<uint16_t>(off);
            }
            off += w;
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR && ad.has_filter == 0u) {
                cstar_mask |= (1u << a);
            }
            if (ad.agg_op == TENZZA_AGG_OP_MIN) has_min = true;
        }
    }
    for (uint32_t i = tid; i < total_slots; i += kBlockThreads) s_ent[i] = kEmptyEntryU64;
    for (uint32_t i = tid; i < total_slots * wps; i += kBlockThreads) s_pool[i].u = 0ULL;
    __syncthreads();
    if (has_min) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            if (s_agg_ops[a] == TENZZA_AGG_OP_MIN) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t i = tid; i < total_slots; i += kBlockThreads) s_pool[base + i].u = ~0ULL;
            }
        }
        __syncthreads();
    }

    const uint32_t my_rep = AggCombSubRepId(num_reps);
    const uint32_t my_base = my_rep * smem_cap;
    uint64_t *my_ent = s_ent + my_base;
    uint64_t *my_k0 = s_k0 + my_base;
    uint64_t *my_k1 = s_k1 + my_base;

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const bool track_min_rep = KeysHaveFloatDType(s_keyset);
    bool has_prev = false, prev_in_smem = false;
    uint64_t prev_k0 = 0ULL, prev_k1 = 0ULL, prev_cstar_run = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    std::conditional_t<kShortStr, VNativeSegSlot, uint8_t> str_seg_slot{};
    (void)str_seg_slot;
    uint32_t iter = 0u;

    auto flush_cstar = [&]() {
        if (prev_cstar_run == 0ULL) return;
        const AggWarpMask am = AggWarpActiveMask();
        const uint32_t mk = prev_in_smem ? prev_slot : (0x80000000u | prev_slot);
        const AggWarpMask peer = AggWarpMatchAnyU32(am, mk);
        const uint64_t sum_c = AggWarpPeerReduceSumU64(peer, prev_cstar_run);
        prev_cstar_run = 0ULL;
        if (!AggWarpPeerIsLeader(peer) || sum_c == 0ULL) return;
        for (uint32_t m = cstar_mask; m != 0u; m &= (m - 1u)) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            if (prev_in_smem) {
                AtomicAddU64(&s_pool[static_cast<uint32_t>(s_agg_off[a]) * total_slots + prev_slot].u,
                             sum_c);
            } else {
                AtomicAddU64(&slot_soa.ptrs[a].u64_a[prev_slot], sum_c);
            }
        }
    };

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if (((iter & 31u) == 0u &&
             (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u ||
              (kShortStr && *reinterpret_cast<const volatile uint32_t *>(d_str_overflow) != 0u))) ||
            (iter > 0u && (iter & 1023u) == 0u &&
             tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if constexpr (kShortStr) {
            if (!TryPackShortStrComposite128Dev(s_keyset, s_sp, r, &str_seg_slot, k0, k1)) {
                atomicOr(d_str_overflow, 1u);
                break;
            }
        } else {
            LoadInlineFixed128KeyWithPlan(s_keyset, s_kp, r, k0, k1);
        }

        bool in_smem = false;
        uint32_t slot = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            in_smem = prev_in_smem;
            slot = prev_slot;
            if (track_min_rep) {
                AtomicMinEntryRowU64(in_smem ? &s_ent[slot] : &d_entries[slot], r);
            }
        } else {
            if (has_prev) flush_cstar();
            const uint32_t ls = PreAggLookupInsertInline128Smem<kShortStr>(
                s_keyset, s_kp, my_ent, my_k0, my_k1, smem_cap, k0, k1, r, track_min_rep,
                kShortStr ? &s_sp : nullptr);
            if (ls != kEmptyRowId) {
                in_smem = true;
                slot = my_base + ls;
            } else {
                slot = PreAggProbeGlobalInline128<kShortStr>(
                    s_keyset, s_kp, d_entries, d_k0, d_k1, cap_mask, max_probe, k0, k1, r,
                    d_need_grow, track_min_rep, kShortStr ? &s_sp : nullptr);
                if (slot == kEmptyRowId) break;
                in_smem = false;
            }
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_in_smem = in_smem;
            prev_slot = slot;
        }
        if (cstar_mask != 0u) ++prev_cstar_run;
        PreAggAccumFlatRow<kValXform>(aggs, slot_soa, s_agg_mode, s_agg_off, s_pool,
                                      in_smem ? slot : 0u, total_slots, in_smem,
                                      in_smem ? 0u : slot, r, cstar_mask, vlen_seg_hint);
    }
    if (has_prev) flush_cstar();
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u ||
        (kShortStr && *reinterpret_cast<const volatile uint32_t *>(d_str_overflow) != 0u)) {
        return;
    }

    for (uint32_t idx = tid; idx < total_slots; idx += kBlockThreads) {
        const uint64_t ent = s_ent[idx];
        if (ent == kEmptyEntryU64) continue;
        const uint32_t rep_row = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        const uint32_t gslot = PreAggProbeGlobalInline128<kShortStr>(
            s_keyset, s_kp, d_entries, d_k0, d_k1, cap_mask, max_probe, s_k0[idx], s_k1[idx],
            rep_row, d_need_grow, track_min_rep, kShortStr ? &s_sp : nullptr);
        if (gslot == kEmptyRowId) continue;
        PreAggMergeSlotToGlobalSoa(aggs.num_aggs, s_agg_ops, s_agg_iavg, s_agg_mode, s_agg_off,
                                   first_cstar, s_pool, idx, total_slots, slot_soa, gslot);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Generic/VARCHAR Block-Local Key-Indexed SMEM Pre-Aggregator
// ---------------------------------------------------------------------------

template <bool kValXform>
__launch_bounds__(256, 2)
__global__ void A4SmemPreAggGenericKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *__restrict__ d_row_ids_or_null,
    uint64_t num_rows, uint64_t *__restrict__ d_entries, AggSoaSet slot_soa, uint64_t cap_mask,
    uint64_t max_probe, uint32_t num_reps, uint32_t smem_cap, uint32_t wps,
    uint32_t *__restrict__ d_need_grow, const volatile uint32_t *d_abort_flag = nullptr) {
    extern __shared__ uint4 s_dyn_u4[];
    __shared__ uint8_t s_agg_ops[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_iavg[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_mode[kPreAggMaxAggs];
    __shared__ uint16_t s_agg_off[kPreAggMaxAggs];
    __shared__ GaggKeySet s_keyset;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_keyset = keys;
    const uint32_t total_slots = num_reps * smem_cap;
    const bool narrow_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(aggs);

    auto *s_ent = reinterpret_cast<uint64_t *>(s_dyn_u4);
    auto *s_h64 = s_ent + total_slots;
    auto *s_pool = reinterpret_cast<SmemWord64 *>(s_h64 + total_slots);

    uint32_t cstar_mask = 0u;
    bool has_min = false;
    {
        uint32_t off = 0u;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const uint8_t mode = LocalCombModeForAgg(ad, narrow_ok, first_cstar);
            const uint32_t w = LocalCombWordsForAgg(ad, narrow_ok, first_cstar);
            if (tid == 0u) {
                s_agg_ops[a] = static_cast<uint8_t>(ad.agg_op);
                s_agg_iavg[a] = ad.is_int_avg;
                s_agg_mode[a] = mode;
                s_agg_off[a] = static_cast<uint16_t>(off);
            }
            off += w;
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR && ad.has_filter == 0u) {
                cstar_mask |= (1u << a);
            }
            if (ad.agg_op == TENZZA_AGG_OP_MIN) has_min = true;
        }
    }
    for (uint32_t i = tid; i < total_slots; i += kBlockThreads) s_ent[i] = kEmptyEntryU64;
    for (uint32_t i = tid; i < total_slots * wps; i += kBlockThreads) s_pool[i].u = 0ULL;
    __syncthreads();
    if (has_min) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            if (s_agg_ops[a] == TENZZA_AGG_OP_MIN) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t i = tid; i < total_slots; i += kBlockThreads) s_pool[base + i].u = ~0ULL;
            }
        }
        __syncthreads();
    }

    const uint32_t my_rep = AggCombSubRepId(num_reps);
    const uint32_t my_base = my_rep * smem_cap;
    uint64_t *my_ent = s_ent + my_base;
    uint64_t *my_h64 = s_h64 + my_base;

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const bool track_min_rep = KeysHaveFloatDType(s_keyset);
    VNativeSegCursor seg_cur{};
    bool has_prev = false, prev_in_smem = false;
    uint32_t prev_row = kEmptyRowId;
    uint64_t prev_h64 = 0ULL, prev_cstar_run = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;

    auto flush_cstar = [&]() {
        if (prev_cstar_run == 0ULL) return;
        const AggWarpMask am = AggWarpActiveMask();
        const uint32_t mk = prev_in_smem ? prev_slot : (0x80000000u | prev_slot);
        const AggWarpMask peer = AggWarpMatchAnyU32(am, mk);
        const uint64_t sum_c = AggWarpPeerReduceSumU64(peer, prev_cstar_run);
        prev_cstar_run = 0ULL;
        if (!AggWarpPeerIsLeader(peer) || sum_c == 0ULL) return;
        for (uint32_t m = cstar_mask; m != 0u; m &= (m - 1u)) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            if (prev_in_smem) {
                AtomicAddU64(&s_pool[static_cast<uint32_t>(s_agg_off[a]) * total_slots + prev_slot].u,
                             sum_c);
            } else {
                AtomicAddU64(&slot_soa.ptrs[a].u64_a[prev_slot], sum_c);
            }
        }
    };

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if (((iter & 31u) == 0u &&
             *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) ||
            (iter > 0u && (iter & 1023u) == 0u &&
             tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint64_t h64 = FastHashKeyWithCursor(s_keyset, r, seg_cur);

        bool in_smem = false;
        uint32_t slot = kEmptyRowId;
        if (has_prev && h64 == prev_h64 &&
            FastKeyTuplesEqualWithCursor(s_keyset, prev_row, r, seg_cur)) {
            in_smem = prev_in_smem;
            slot = prev_slot;
            if (track_min_rep && r < prev_row) {
                AtomicMinEntryRowU64(in_smem ? &s_ent[slot] : &d_entries[slot], r);
                prev_row = r;
            }
        } else {
            if (has_prev) flush_cstar();
            const uint32_t ls = PreAggLookupInsertGenericSmem(
                s_keyset, my_ent, my_h64, smem_cap, h64, r, seg_cur, track_min_rep);
            if (ls != kEmptyRowId) {
                in_smem = true;
                slot = my_base + ls;
            } else {
                slot = ProbeOrInsertKeySlot(s_keyset, r, h64, d_entries, cap_mask, max_probe,
                                            &seg_cur);
                if (slot == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    break;
                }
                in_smem = false;
            }
            has_prev = true;
            prev_row = r;
            prev_h64 = h64;
            prev_in_smem = in_smem;
            prev_slot = slot;
        }
        if (cstar_mask != 0u) ++prev_cstar_run;
        PreAggAccumFlatRow<kValXform>(aggs, slot_soa, s_agg_mode, s_agg_off, s_pool,
                                      in_smem ? slot : 0u, total_slots, in_smem,
                                      in_smem ? 0u : slot, r, cstar_mask, vlen_seg_hint);
    }
    if (has_prev) flush_cstar();
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;

    for (uint32_t idx = tid; idx < total_slots; idx += kBlockThreads) {
        const uint64_t ent = s_ent[idx];
        if (ent == kEmptyEntryU64) continue;
        const uint32_t rep_row = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        const uint32_t gslot = ProbeOrInsertKeySlot(s_keyset, rep_row, s_h64[idx], d_entries,
                                                    cap_mask, max_probe, &seg_cur);
        if (gslot == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            continue;
        }
        PreAggMergeSlotToGlobalSoa(aggs.num_aggs, s_agg_ops, s_agg_iavg, s_agg_mode, s_agg_off,
                                   first_cstar, s_pool, idx, total_slots, slot_soa, gslot);
    }
}

// ---------------------------------------------------------------------------
// Host Launchers
// ---------------------------------------------------------------------------

inline bool TryLaunchA4SmemPreAggInline64(
    hipStream_t stream, uint32_t igrid, const GaggKeySet &keys, const GaggAggSet &aggs,
    const uint32_t *d_act_rows, uint64_t n, uint64_t est_ndv, bool is_pair32, bool allow_null_key,
    bool has_vx, uint64_t *d_inline_keys, uint32_t *d_inline_rep, const AggSoaSet &slot_soa,
    uint64_t ht_cap, uint64_t max_probe, uint32_t *d_need_grow,
    const volatile uint32_t *d_cancel_flag = nullptr) {
    const uint32_t extra = allow_null_key ? 2u : 1u;
    const PreAggLayout lay = PlanPreAggLayoutFlat(aggs, n, est_ndv, extra, false);
    if (!lay.valid) return false;
    const uint8_t anull = allow_null_key ? 1u : 0u;
    auto go = [&](auto p32_t, auto vx_t) {
        A4SmemPreAggInline64Kernel<decltype(p32_t)::value, decltype(vx_t)::value>
            <<<igrid, kBlockThreads, lay.dyn_smem_bytes, stream>>>(
                keys, aggs, d_act_rows, n, d_inline_keys, d_inline_rep, slot_soa, ht_cap, max_probe,
                lay.num_reps, lay.smem_cap, lay.extra_slots, lay.wps, anull, d_need_grow,
                d_cancel_flag);
    };
    if (is_pair32) {
        if (has_vx) go(std::true_type{}, std::true_type{});
        else go(std::true_type{}, std::false_type{});
    } else {
        if (has_vx) go(std::false_type{}, std::true_type{});
        else go(std::false_type{}, std::false_type{});
    }
    return true;
}

inline bool TryLaunchA4SmemPreAggInline128(
    hipStream_t stream, uint32_t igrid, const GaggKeySet &keys, const GaggAggSet &aggs,
    const uint32_t *d_act_rows, uint64_t n, uint64_t est_ndv, bool has_vx, uint64_t *d_entries,
    uint64_t *d_k0, uint64_t *d_k1, const AggSoaSet &slot_soa, uint64_t ht_cap, uint64_t max_probe,
    uint32_t *d_need_grow, const volatile uint32_t *d_cancel_flag = nullptr,
    const ShortStrCompositePlan *short_plan_or_null = nullptr,
    uint32_t *d_str_overflow = nullptr) {
    const PreAggLayout lay = PlanPreAggLayoutFlat(aggs, n, est_ndv, 0u, true);
    if (!lay.valid) return false;
    const bool use_ss = (short_plan_or_null != nullptr && short_plan_or_null->mode != 0u &&
                         d_str_overflow != nullptr);
    const ShortStrCompositePlan sp = use_ss ? *short_plan_or_null : ShortStrCompositePlan{};
    if (use_ss) {
        if (has_vx) {
            A4SmemPreAggInline128Kernel<true, true>
                <<<igrid, kBlockThreads, lay.dyn_smem_bytes, stream>>>(
                    keys, aggs, d_act_rows, n, d_entries, d_k0, d_k1, slot_soa, ht_cap - 1ULL,
                    max_probe, lay.num_reps, lay.smem_cap, lay.wps, d_need_grow, d_cancel_flag, sp,
                    d_str_overflow);
        } else {
            A4SmemPreAggInline128Kernel<false, true>
                <<<igrid, kBlockThreads, lay.dyn_smem_bytes, stream>>>(
                    keys, aggs, d_act_rows, n, d_entries, d_k0, d_k1, slot_soa, ht_cap - 1ULL,
                    max_probe, lay.num_reps, lay.smem_cap, lay.wps, d_need_grow, d_cancel_flag, sp,
                    d_str_overflow);
        }
    } else if (has_vx) {
        A4SmemPreAggInline128Kernel<true, false>
            <<<igrid, kBlockThreads, lay.dyn_smem_bytes, stream>>>(
                keys, aggs, d_act_rows, n, d_entries, d_k0, d_k1, slot_soa, ht_cap - 1ULL,
                max_probe, lay.num_reps, lay.smem_cap, lay.wps, d_need_grow, d_cancel_flag);
    } else {
        A4SmemPreAggInline128Kernel<false, false>
            <<<igrid, kBlockThreads, lay.dyn_smem_bytes, stream>>>(
                keys, aggs, d_act_rows, n, d_entries, d_k0, d_k1, slot_soa, ht_cap - 1ULL,
                max_probe, lay.num_reps, lay.smem_cap, lay.wps, d_need_grow, d_cancel_flag);
    }
    return true;
}

inline bool TryLaunchA4SmemPreAggGeneric(
    hipStream_t stream, uint32_t igrid, const GaggKeySet &keys, const GaggAggSet &aggs,
    const uint32_t *d_act_rows, uint64_t n, uint64_t est_ndv, bool has_vx, uint64_t *d_entries,
    const AggSoaSet &slot_soa, uint64_t ht_cap, uint64_t max_probe, uint32_t *d_need_grow,
    const volatile uint32_t *d_cancel_flag = nullptr) {
    const PreAggLayout lay = PlanPreAggLayoutFlat(aggs, n, est_ndv, 0u, false, 16u);
    if (!lay.valid) return false;
    if (has_vx) {
        A4SmemPreAggGenericKernel<true><<<igrid, kBlockThreads, lay.dyn_smem_bytes, stream>>>(
            keys, aggs, d_act_rows, n, d_entries, slot_soa, ht_cap - 1ULL, max_probe, lay.num_reps,
            lay.smem_cap, lay.wps, d_need_grow, d_cancel_flag);
    } else {
        A4SmemPreAggGenericKernel<false><<<igrid, kBlockThreads, lay.dyn_smem_bytes, stream>>>(
            keys, aggs, d_act_rows, n, d_entries, slot_soa, ht_cap - 1ULL, max_probe, lay.num_reps,
            lay.smem_cap, lay.wps, d_need_grow, d_cancel_flag);
    }
    return true;
}

#endif // __CUDACC__ || __HIPCC__

} // namespace tenzza::agg
