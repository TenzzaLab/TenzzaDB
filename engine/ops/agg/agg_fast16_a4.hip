// SPDX-License-Identifier: Apache-2.0
// SMEM-cached Inline64 Fast16 fused multi-aggregate GPU kernels (6 template variants) and driver.
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/agg/agg_fast16_eval.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Fast16 SMEM-Cached Inline64 Fused Multi-Agg Kernel (Zero Spill, Zero ABI)
// ---------------------------------------------------------------------------

__device__ inline uint64_t Fast16LoadInlineKeyCols(const GaggDeviceCol &c0, const GaggDeviceCol &c1,
                                                   uint32_t r, bool is_pair32) {
    if (is_pair32) {
        const uint64_t a = EncodeTotalOrderKey64Fixed(c0, r) & 0xFFFFFFFFULL;
        const uint64_t b = EncodeTotalOrderKey64Fixed(c1, r) & 0xFFFFFFFFULL;
        return (a << 32u) | b;
    }
    return EncodeTotalOrderKey64Fixed(c0, r);
}

// Dynamic-slot (32/64/128/256) 4-step open-addressed SMEM combiner helpers for Fast16 inline multi-agg.
__device__ inline uint32_t Fast16CombSetupDyn(const GaggAggSet &aggs, uint32_t *s_slot,
                                              SmemWord64 *s_pool, uint32_t pool_words,
                                              uint16_t *s_agg_off) {
    const uint32_t tid = threadIdx.x;
    uint32_t wps = 0u;
    bool has_min_fixed = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (tid == 0u) s_agg_off[a] = static_cast<uint16_t>(wps);
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], /*bypass_varchar_mm=*/true);
        wps += w;
        if (w > 0u && aggs.aggs[a].agg_op == TENZZA_AGG_OP_MIN &&
            !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) {
            has_min_fixed = true;
        }
    }
    uint32_t comb_slots = 0u;
    if (wps > 0u) {
        if (wps * 256u <= pool_words) comb_slots = 256u;
        else if (wps * 128u <= pool_words) comb_slots = 128u;
        else if (wps * 64u <= pool_words) comb_slots = 64u;
        else if (wps * 32u <= pool_words) comb_slots = 32u;
    }
    if (comb_slots == 0u) {
        __syncthreads();
        return 0u;
    }
    const uint32_t total_words = comb_slots * wps;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
    if (tid < comb_slots) s_slot[tid] = kEmptyRowId;
    __syncthreads();
    if (has_min_fixed) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.agg_op == TENZZA_AGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                if (tid < comb_slots) s_pool[base + tid].u = 0xFFFFFFFFFFFFFFFFULL;
            }
        }
        __syncthreads();
    }
    return comb_slots;
}

__device__ __forceinline__ uint32_t Fast16CombLookupDyn(uint32_t *s_slot, uint32_t comb_slots,
                                                        uint32_t slot) {
    const uint32_t mask = comb_slots - 1u;
    const uint32_t shift = (comb_slots >= 256u) ? 8u
                                                : ((comb_slots >= 128u) ? 7u
                                                                        : ((comb_slots >= 64u) ? 6u : 5u));
    uint32_t cs = (slot ^ (slot >> shift)) & mask;
    #pragma unroll
    for (uint32_t probe = 0u; probe < 4u; ++probe) {
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
        if (cur == slot) return cs;
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
            if (prev == kEmptyRowId || prev == slot) return cs;
        }
        cs = (cs + 1u) & mask;
    }
    return comb_slots;
}

__device__ inline void Fast16CombAccumInlineScalarDyn(
    const GaggAggDesc &ad, const AggSoaPtrs &p, uint8_t dtype, uint64_t raw, uint32_t cs,
    uint32_t comb_slots, SmemWord64 *s_pool, uint16_t agg_off, uint32_t slot) {
    const bool hit = (comb_slots != 0u && cs < comb_slots);
    const uint32_t base = hit ? (static_cast<uint32_t>(agg_off) * comb_slots) : 0u;
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT:
        AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
        break;
    case TENZZA_AGG_OP_SUM_I128: {
        const auto v = tenzza::expr::inlined::InlineScalarToI128(dtype, raw);
        if (hit) {
            AtomicAddI128Checked(&s_pool[base + cs].u,
                                 &s_pool[base + comb_slots + cs].u,
                                 &s_pool[base + 2u * comb_slots + cs].u, v);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * comb_slots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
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
                    &s_pool[base + comb_slots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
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
                                     &s_pool[base + comb_slots + cs].u,
                                     &s_pool[base + 2u * comb_slots + cs].u, v);
                AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
            } else {
                AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                AtomicAddU64(&p.u64_d[slot], 1ULL);
            }
        } else {
            const double x = tenzza::expr::inlined::InlineScalarToDouble(dtype, raw);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
        }
        break;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX: {
        const uint64_t ok = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dtype, raw);
        uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
        uint64_t *cnt_ptr = hit ? &s_pool[base + comb_slots + cs].u : &p.u64_b[slot];
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
        if (ad.agg_op == TENZZA_AGG_OP_MIN) {
            if (ok < cur) AtomicMinU64(val_ptr, ok);
        } else {
            if (ok > cur) AtomicMaxU64(val_ptr, ok);
        }
        if (*reinterpret_cast<const volatile uint64_t *>(cnt_ptr) == 0ULL) {
            AtomicAddU64(cnt_ptr, 1ULL);
        }
        break;
    }
    default:
        break;
    }
}

__device__ inline void Fast16CombFlushRegSingleDyn(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const RegCoalPlan &rp, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, uint32_t comb_slots, uint32_t slot,
    uint64_t &cstar_run, RegCoalSlot &s0) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL) return;
    const uint32_t cs =
        (comb_slots != 0u) ? Fast16CombLookupDyn(s_slot, comb_slots, slot) : 0u;
    const bool hit = (comb_slots != 0u && cs < comb_slots);
    if (hit) {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                AtomicAddU64(&s_pool[base + cs].u, cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u && s0.cnt != 0ULL) {
            const uint32_t a0 = rp.coal_idx[0];
            const GaggAggDesc &ad = aggs.aggs[a0];
            const uint32_t base = static_cast<uint32_t>(s_agg_off[a0]) * comb_slots;
            if (ad.agg_op == TENZZA_AGG_OP_COUNT) {
                AtomicAddU64(&s_pool[base + cs].u, s0.cnt);
            } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                       (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
                AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u,
                                     &s_pool[base + 2u * comb_slots + cs].u,
                                     tenzza::runtime::semantics::SignedI128{s0.a.u, s0.hi});
                if (ad.agg_op == TENZZA_AGG_OP_SUM_I128) {
                    if (*reinterpret_cast<const volatile uint64_t *>(
                            &s_pool[base + 3u * comb_slots + cs].u) == 0ULL) {
                        AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
                    }
                } else {
                    AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, s0.cnt);
                }
            } else {
                AtomicAddF64(&s_pool[base + cs].d, s0.a.d);
                if (ad.agg_op == TENZZA_AGG_OP_SUM_F64) {
                    if (*reinterpret_cast<const volatile uint64_t *>(
                            &s_pool[base + comb_slots + cs].u) == 0ULL) {
                        AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
                    }
                } else {
                    AtomicAddU64(&s_pool[base + comb_slots + cs].u, s0.cnt);
                }
            }
            s0.a.u = 0ULL;
            s0.hi = 0LL;
            s0.cnt = 0ULL;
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

__device__ inline void Fast16CombAccumDirectMaskDyn(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, uint16_t direct_mask, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, uint32_t comb_slots, uint32_t slot,
    uint32_t row) {
    const uint32_t cs =
        (comb_slots != 0u) ? Fast16CombLookupDyn(s_slot, comb_slots, slot) : 0u;
    const bool hit = (comb_slots != 0u && cs < comb_slots);
    uint32_t m = direct_mask;
    while (m != 0u) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const uint32_t base = hit ? (static_cast<uint32_t>(s_agg_off[a]) * comb_slots) : 0u;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
            continue;
        }
        if (!ColRowValidFixed(ad.val_col, row)) continue;
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT:
            AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
            break;
        case TENZZA_AGG_OP_SUM_I128: {
            const auto v = LoadNumericAsI128Fixed(ad.val_col, row);
            if (hit) {
                AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u,
                                     &s_pool[base + 2u * comb_slots + cs].u, v);
                if (*reinterpret_cast<const volatile uint64_t *>(
                        &s_pool[base + 3u * comb_slots + cs].u) == 0ULL) {
                    AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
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
            const double x = LoadNumericAsDoubleFixed(ad.val_col, row);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                if (*reinterpret_cast<const volatile uint64_t *>(
                        &s_pool[base + comb_slots + cs].u) == 0ULL) {
                    AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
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
                const auto v = LoadNumericAsI128Fixed(ad.val_col, row);
                if (hit) {
                    AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u,
                                         &s_pool[base + 2u * comb_slots + cs].u, v);
                    AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
                } else {
                    AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                    AtomicAddU64(&p.u64_d[slot], 1ULL);
                }
            } else {
                const double x = LoadNumericAsDoubleFixed(ad.val_col, row);
                if (hit) {
                    AtomicAddF64(&s_pool[base + cs].d, x);
                    AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
                } else {
                    AtomicAddF64(&p.f64_a[slot], x);
                    AtomicAddU64(&p.u64_b[slot], 1ULL);
                }
            }
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            const uint64_t ok = EncodeTotalOrderKey64Fixed(ad.val_col, row);
            uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
            uint64_t *cnt_ptr = hit ? &s_pool[base + comb_slots + cs].u : &p.u64_b[slot];
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
            if (ad.agg_op == TENZZA_AGG_OP_MIN) {
                if (ok < cur) AtomicMinU64(val_ptr, ok);
            } else {
                if (ok > cur) AtomicMaxU64(val_ptr, ok);
            }
            if (*reinterpret_cast<const volatile uint64_t *>(cnt_ptr) == 0ULL) {
                AtomicAddU64(cnt_ptr, 1ULL);
            }
            break;
        }
        default:
            break;
        }
    }
}

__device__ inline void Fast16CombFlushToSoaDyn(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const uint32_t *s_slot,
    const SmemWord64 *s_pool, const uint16_t *s_agg_off, uint32_t comb_slots,
    const uint32_t *d_need_grow) {
    if (comb_slots == 0u) return;
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
    const uint32_t cs = threadIdx.x;
    if (cs >= comb_slots) return;
    const uint32_t sl = s_slot[cs];
    if (sl == kEmptyRowId) return;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT || IsVarcharMinMaxAgg(ad)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT: {
            const uint64_t cnt = s_pool[base + cs].u;
            if (cnt != 0ULL) AtomicAddU64(&p.u64_a[sl], cnt);
            break;
        }
        case TENZZA_AGG_OP_SUM_I128: {
            const uint64_t cnt = s_pool[base + 3u * comb_slots + cs].u;
            if (cnt != 0ULL) {
                const uint64_t lo = s_pool[base + cs].u;
                const uint64_t hi_u = s_pool[base + comb_slots + cs].u;
                const uint64_t ext = s_pool[base + 2u * comb_slots + cs].u;
                AtomicAddI128Checked(&p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                                     tenzza::runtime::semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[sl]) == 0ULL) {
                    AtomicAddU64(&p.u64_d[sl], 1ULL);
                }
            }
            break;
        }
        case TENZZA_AGG_OP_SUM_F64: {
            const uint64_t cnt = s_pool[base + comb_slots + cs].u;
            if (cnt != 0ULL) {
                AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[sl]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[sl], 1ULL);
                }
            }
            break;
        }
        case TENZZA_AGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const uint64_t cnt = s_pool[base + 3u * comb_slots + cs].u;
                if (cnt != 0ULL) {
                    const uint64_t lo = s_pool[base + cs].u;
                    const uint64_t hi_u = s_pool[base + comb_slots + cs].u;
                    const uint64_t ext = s_pool[base + 2u * comb_slots + cs].u;
                    AtomicAddI128Checked(&p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                                         tenzza::runtime::semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                    const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                    if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                    AtomicAddU64(&p.u64_d[sl], cnt);
                }
            } else {
                const uint64_t cnt = s_pool[base + comb_slots + cs].u;
                if (cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                    AtomicAddU64(&p.u64_b[sl], cnt);
                }
            }
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            const uint64_t cnt = s_pool[base + comb_slots + cs].u;
            if (cnt != 0ULL) {
                const uint64_t ok = s_pool[base + cs].u;
                if (ad.agg_op == TENZZA_AGG_OP_MIN) AtomicMinU64(&p.u64_a[sl], ok);
                else AtomicMaxU64(&p.u64_a[sl], ok);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[sl]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[sl], 1ULL);
                }
            }
            break;
        }
        default:
            break;
        }
    }
}

__global__ void Fast16CountOccupiedInline64ExtraKernel(const uint64_t *d_inline_keys,
                                                       const uint32_t *d_inline_rep, uint64_t cap,
                                                       uint32_t extra_slots,
                                                       uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) ++acc;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        for (uint32_t e = 0u; e < extra_slots; ++e) {
            if (d_inline_rep[cap + e] != kEmptyRowId) ++acc;
        }
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void Fast16CompactInline64MultiAggExtraKernel(
    GaggAggSet aggs, const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
    AggSoaSet slot_soa, uint64_t cap, uint32_t extra_slots, uint32_t *d_rep_rows,
    AggSoaSet dst_soa, uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const bool active = (sl < cap) && (d_inline_keys[sl] != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            d_rep_rows[g] = d_inline_rep[sl];
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        for (uint32_t e = 0u; e < extra_slots; ++e) {
            const uint32_t srep = d_inline_rep[cap + e];
            if (srep != kEmptyRowId) {
                const uint32_t g = atomicAdd(d_cursor, 1u);
                d_rep_rows[g] = srep;
                CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(cap + e), dst_soa, g);
            }
        }
    }
}

template <bool kInlineFilter, bool kInlineKeyOrAgg, bool k16Regs>
__launch_bounds__(256, 2)
__global__ void A4InsertInline64MultiAggFusedFast16Kernel(
    GaggDeviceCol key0, GaggDeviceCol key1, const GaggAggSet *__restrict__ d_aggs,
    const GaggInlineAggExprSet *__restrict__ d_inline_exprs, uint8_t is_pair32,
    uint8_t allow_null_key, const uint32_t *__restrict__ d_row_ids_or_null, uint64_t num_rows,
    uint64_t *__restrict__ d_inline_keys, uint32_t *__restrict__ d_inline_rep,
    const AggSoaSet *__restrict__ d_slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t comb_pool_words, uint32_t *__restrict__ d_need_grow,
    uint32_t *__restrict__ d_overflow) {
    constexpr uint32_t kAggCacheSlots =
        kInlineKeyOrAgg
            ? (kInlineFilter ? kFastAggSmemCacheMaxWithFilt : kFastAggSmemCacheMaxNoFilt)
            : 1u;
    extern __shared__ SmemWord64 s_comb_pool[];
    __shared__ uint32_t s_comb_slot[kFast16CombMaxSlots];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ std::conditional_t<kInlineFilter, CompactInlineProgSmem, EmptyCompactProgSmem> s_filt;
    __shared__ std::conditional_t<kInlineKeyOrAgg, CompactInlineProgSmem, EmptyCompactProgSmem> s_key;
    __shared__ std::conditional_t<kInlineKeyOrAgg, CompactInlineProgSmem, EmptyCompactProgSmem>
        s_agg[kAggCacheSlots];
    __shared__ int8_t s_agg_slot[TENZZA_AGG_MAX_AGGS];

    const GaggAggSet &aggs = *d_aggs;
    const AggSoaSet &slot_soa = *d_slot_soa;
    const uint32_t tid = threadIdx.x;
    const uint32_t inline_key_mask = kInlineKeyOrAgg ? d_inline_exprs->inline_key_mask : 0u;
    const uint32_t inline_agg_mask = kInlineKeyOrAgg ? d_inline_exprs->inline_agg_mask : 0u;

    if constexpr (kInlineFilter) {
        LoadCompactInlineProgToShared(d_inline_exprs->filter_prog, s_filt);
    }
    if constexpr (kInlineKeyOrAgg) {
        if ((inline_key_mask & 1u) != 0u) {
            LoadCompactInlineProgToShared(d_inline_exprs->key_progs[0], s_key);
        }
        if (tid < TENZZA_AGG_MAX_AGGS) s_agg_slot[tid] = -1;
        __syncthreads();
        uint32_t cached_cnt = 0u;
        uint32_t am = inline_agg_mask;
        while (am != 0u && cached_cnt < kAggCacheSlots) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
            am &= (am - 1u);
            if (tid == 0u) s_agg_slot[a] = static_cast<int8_t>(cached_cnt);
            LoadCompactInlineProgToShared(d_inline_exprs->agg_progs[a], s_agg[cached_cnt]);
            ++cached_cnt;
        }
    }
    if (tid == 0u) s_rp = MakeRegCoalPlan(aggs, 1u, inline_agg_mask);
    const uint32_t comb_slots =
        Fast16CombSetupDyn(aggs, s_comb_slot, s_comb_pool, comb_pool_words, s_agg_off);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    const uint32_t null_slot = static_cast<uint32_t>(cap + 1ULL);
    bool has_prev = false, prev_is_null = false, aborted = false;
    uint64_t prev_key = 0ULL, prev_cstar_run = 0ULL;
    uint32_t prev_slot = kEmptyRowId, iter = 0u;
    RegCoalSlot s0{};

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
              *reinterpret_cast<const volatile uint32_t *>(d_overflow)) != 0u)) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalFastCompactProgSmem<k16Regs>(s_filt, r);
            if (fres.overflow != 0u) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }

        uint64_t key = 0ULL;
        bool key_is_null = false;
        if constexpr (kInlineKeyOrAgg) {
            if ((inline_key_mask & 1u) != 0u) {
                const auto kres = EvalFastCompactProgSmem<k16Regs>(s_key, r);
                if (kres.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    break;
                }
                if (kres.valid == 0u) {
                    key_is_null = true;
                } else {
                    key = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(s_key.output_dtype,
                                                                               kres.val);
                }
            } else if (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(key0, r)) {
                key_is_null = true;
            } else {
                key = Fast16LoadInlineKeyCols(key0, key1, r, is_pair32 != 0u);
            }
        } else {
            if (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(key0, r)) {
                key_is_null = true;
            } else {
                key = Fast16LoadInlineKeyCols(key0, key1, r, is_pair32 != 0u);
            }
        }

        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                Fast16CombFlushRegSingleDyn(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                            s_agg_off, comb_slots, prev_slot, prev_cstar_run, s0);
            }
            if (key_is_null) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, r);
                }
                matched = null_slot;
            } else if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                uint64_t sl = SplitMix64(key) & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) { matched = static_cast<uint32_t>(sl); break; }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) { matched = static_cast<uint32_t>(sl); break; }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
            }
            has_prev = true;
            prev_is_null = key_is_null;
            prev_key = key;
            prev_slot = matched;
        }

        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.direct_mask != 0u) {
            Fast16CombAccumDirectMaskDyn(aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool,
                                         s_agg_off, comb_slots, matched, r);
        }
        if constexpr (kInlineKeyOrAgg) {
            if (inline_agg_mask != 0u) {
                const uint32_t cs =
                    (comb_slots != 0u) ? Fast16CombLookupDyn(s_comb_slot, comb_slots, matched) : 0u;
                uint32_t am = inline_agg_mask;
                bool agg_ovf = false;
                while (am != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
                    am &= (am - 1u);
                    if (aggs.aggs[a].has_filter != 0u && !RowIsValid(aggs.aggs[a].filter_bits, r)) {
                        continue;
                    }
                    const int8_t cslot = s_agg_slot[a];
                    const CompactInlineProgSmem &sp = s_agg[static_cast<uint32_t>(cslot)];
                    const auto ares = EvalFastCompactProgSmem<k16Regs>(sp, r);
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        agg_ovf = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        Fast16CombAccumInlineScalarDyn(aggs.aggs[a], slot_soa.ptrs[a],
                                                       sp.output_dtype, ares.val, cs, comb_slots,
                                                       s_comb_pool, s_agg_off[a], matched);
                    }
                }
                if (agg_ovf) { aborted = true; break; }
            }
        }
    }

    if (!aborted && has_prev) {
        Fast16CombFlushRegSingleDyn(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                    comb_slots, prev_slot, prev_cstar_run, s0);
    }
    Fast16CombFlushToSoaDyn(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_slots,
                            d_need_grow);
}

} // namespace

int32_t TryRunA4Inline64MultiAggFusedFast16(
    const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
    TenzzaAggResultDesc *result, int32_t device_id, ScratchBudgetTracker &tracker,
    uint8_t max_fast_mode, const TinyAluA4Plan *tiny_a4_or_null) {
    const bool use_tiny = (tiny_a4_or_null != nullptr);
    if ((!use_tiny && max_fast_mode == 0u) || ctx.has_any_distinct || ctx.has_any_var ||
        ctx.d_inline_exprs == nullptr || ctx.keys.num_keys == 0u || ctx.keys.num_keys > 2u ||
        ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kFusedMultiAggMaxAggrs) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    // Verify all active inline programs fit our compact SMEM cache (zero raw fallback code bloat).
    const uint32_t max_agg_slots =
        ctx.has_inline_filter ? kFastAggSmemCacheMaxWithFilt : kFastAggSmemCacheMaxNoFilt;
    if (!use_tiny) {
        if (ctx.has_inline_filter && ctx.inline_exprs.filter_prog.num_inputs > kFastCompactMaxInputs) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if ((ctx.inline_exprs.inline_key_mask & 1u) != 0u &&
            ctx.inline_exprs.key_progs[0].num_inputs > kFastCompactMaxInputs) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
    }
    uint32_t inline_agg_cnt = 0u;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (is_ia && !use_tiny) {
            ++inline_agg_cnt;
            if (inline_agg_cnt > max_agg_slots ||
                ctx.inline_exprs.agg_progs[a].num_inputs > kFastCompactMaxInputs) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
        }
        if (ad.has_filter != 0u || ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT ||
            IsVarOrStdOp(ad.agg_op)) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT && !is_ia && ad.val_col.is_flex_varchar != 0u &&
            ad.val_transform == TENZZA_AGG_VAL_IDENTITY) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (IsMinMaxOp(ad.agg_op) && !is_ia && IsRowIdMinMaxCol(ad.val_col)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
    }
    auto key_ok = [&](uint32_t k) -> bool {
        if ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
            return IsFixed64EncodableDType(
                static_cast<int32_t>(ctx.inline_exprs.key_progs[k].output_dtype));
        }
        return ctx.keys.cols[k].is_flex_varchar == 0u &&
               IsFixed64EncodableDType(ctx.keys.cols[k].dtype);
    };
    for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
        if (!key_ok(k)) return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    bool inline_pair32 = false;
    bool use_inline64 = false;
    bool allow_null_key = false;
    if (ctx.keys.num_keys == 1u) {
        use_inline64 = true;
        allow_null_key = ((ctx.inline_exprs.inline_key_mask & 1u) != 0u) ||
                         (ctx.keys.cols[0].has_nulls != 0u);
    } else if (ctx.inline_exprs.inline_key_mask == 0u &&
               CanUseSimpleFixedInline64Key(ctx.keys, inline_pair32) && inline_pair32) {
        use_inline64 = true;
    }
    if (!use_inline64) return TENZZA_AGG_ERR_UNSUPPORTED;

    const size_t stage_bytes =
        AlignUp(sizeof(uint32_t) * 4u) +
        std::max<size_t>(AlignUp(sizeof(GaggAggSet)), use_tiny ? AlignUp(sizeof(TinyAluA4Plan)) : 0u) +
        AlignUp(sizeof(AggSoaSet));
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                   std::max<size_t>(4096u, stage_bytes), device_id);
    if (!sc || !sc.Ensure(std::max<size_t>(4096u, stage_bytes), 4096u, device_id)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        ctx.pending_default_stream_work = false;
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, result);
    }

    const uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n) : std::min<uint64_t>(n, 65536ULL);
    if (ctx.has_inline_key_expr) est_ndv = std::min<uint64_t>(est_ndv, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
    if (n >= 1000000ULL && ht_cap < 32768ULL) ht_cap = 32768ULL;
    while (ht_cap > 64ULL &&
           (ht_cap > kFusedMultiAggMaxCap ||
            static_cast<uint64_t>(EstimateAggSoaBytes(ctx.aggs, ht_cap + (allow_null_key ? 2u : 1u),
                                                      false, true)) > kFusedMultiAggMaxSoaBytes ||
            (tracker.budget_bytes > 0ULL &&
             !tracker.CanReserve(static_cast<uint64_t>(EstimateAggSoaBytes(
                                     ctx.aggs, ht_cap + (allow_null_key ? 2u : 1u), false, true)) +
                                 ht_cap * 12ULL + 65536ULL)))) {
        ht_cap >>= 1u;
    }
    if (ht_cap > kFusedMultiAggMaxCap) return TENZZA_AGG_ERR_UNSUPPORTED;

    uint32_t fast16_wps = 0u;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        fast16_wps += AggCombWordsPerSlot(ctx.aggs.aggs[a], /*bypass_varchar_mm=*/true);
    }
    constexpr uint32_t kFast16MaxDynPoolWords = 3072u; // 24 KiB dynamic SMEM (total < 42 KiB)
    uint32_t fast16_comb_slots = 0u;
    if (fast16_wps > 0u) {
        if (fast16_wps * 256u <= kFast16MaxDynPoolWords) fast16_comb_slots = 256u;
        else if (fast16_wps * 128u <= kFast16MaxDynPoolWords) fast16_comb_slots = 128u;
        else if (fast16_wps * 64u <= kFast16MaxDynPoolWords) fast16_comb_slots = 64u;
        else if (fast16_wps * 32u <= kFast16MaxDynPoolWords) fast16_comb_slots = 32u;
    }
    const uint32_t fast16_pool_words = fast16_comb_slots * fast16_wps;
    const size_t fast16_dyn_smem = static_cast<size_t>(fast16_pool_words) * sizeof(SmemWord64);

    BumpAlloc meta_ba(sc.d_base(), sc.d_cap());
    auto *flags = meta_ba.Alloc<uint32_t>(4u);
    auto *d_slot_soa_dev = meta_ba.Alloc<AggSoaSet>(1u);
    GaggAggSet *d_aggs_dev = use_tiny ? nullptr : meta_ba.Alloc<GaggAggSet>(1u);
    TinyAluA4Plan *d_tiny_dev = use_tiny ? meta_ba.Alloc<TinyAluA4Plan>(1u) : nullptr;
    if (!flags || !d_slot_soa_dev || (use_tiny ? (d_tiny_dev == nullptr) : (d_aggs_dev == nullptr))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (use_tiny) {
        if (!StageH2DAsync(d_tiny_dev, tiny_a4_or_null, sizeof(TinyAluA4Plan), stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    } else if (!StageH2DAsync(d_aggs_dev, &ctx.aggs, sizeof(GaggAggSet), stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t extra_slots = allow_null_key ? 2u : 1u;
    const bool has_filt = ctx.has_inline_filter;
    const bool has_ekey_or_eagg = (ctx.has_inline_key_expr || ctx.has_inline_agg_expr);
    const bool use16 = (max_fast_mode == 2u);
    const GaggDeviceCol key0 = ctx.keys.cols[0];
    const GaggDeviceCol key1 = (ctx.keys.num_keys >= 2u) ? ctx.keys.cols[1] : GaggDeviceCol{};

    DeviceBuf d_inline_keys, d_inline_rep, d_slot_soa_buf;
    StreamSyncGuard loop_guard;
    AggSoaSet slot_soa{};
    uint32_t out_groups = 0u;
    for (;;) {
        if (ht_cap > kFusedMultiAggMaxCap) return TENZZA_AGG_ERR_UNSUPPORTED;
        const uint64_t slot_soa_slots = ht_cap + extra_slots;
        const size_t slot_soa_bytes =
            EstimateAggSoaBytes(ctx.aggs, slot_soa_slots, false, true);
        if (static_cast<uint64_t>(slot_soa_bytes) > kFusedMultiAggMaxSoaBytes ||
            (tracker.budget_bytes > 0ULL &&
             !tracker.CanReserve(static_cast<uint64_t>(slot_soa_bytes) + 65536ULL))) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
            !d_inline_rep.Alloc(static_cast<size_t>(slot_soa_slots) * sizeof(uint32_t), &tracker) ||
            !d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
        loop_guard.Arm(stream);
        if (!AllocAndInitAggSoa(ctx.aggs, slot_soa_slots, sba, stream, slot_soa, false, true)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (!StageH2DAsync(d_slot_soa_dev, &slot_soa, sizeof(AggSoaSet), stream) ||
            HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                   static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_inline_rep.As<uint32_t>() + ht_cap, 0xFF,
                                   static_cast<size_t>(extra_slots) * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
        const uint8_t p32 = inline_pair32 ? 1u : 0u;
        const uint8_t anull = allow_null_key ? 1u : 0u;

        if (use_tiny) {
            LaunchA4TinyAluInline64Kernel(
                stream, igrid, *tiny_a4_or_null, d_tiny_dev, ctx.aggs.global_filter, d_act_rows, n,
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), d_slot_soa_dev, ht_cap,
                max_probe, &flags[0], &flags[2]);
        } else {
            auto launch = [&](auto f_tag, auto ka_tag, auto r_tag) {
                A4InsertInline64MultiAggFusedFast16Kernel<decltype(f_tag)::value,
                                                          decltype(ka_tag)::value,
                                                          decltype(r_tag)::value>
                    <<<igrid, kBlockThreads, fast16_dyn_smem, stream>>>(
                        key0, key1, d_aggs_dev, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), d_slot_soa_dev,
                        ht_cap, max_probe, fast16_pool_words, &flags[0], &flags[2]);
            };
            if (has_filt && has_ekey_or_eagg) {
                if (use16) launch(std::true_type{}, std::true_type{}, std::true_type{});
                else launch(std::true_type{}, std::true_type{}, std::false_type{});
            } else if (has_filt) {
                if (use16) launch(std::true_type{}, std::false_type{}, std::true_type{});
                else launch(std::true_type{}, std::false_type{}, std::false_type{});
            } else {
                if (use16) launch(std::false_type{}, std::true_type{}, std::true_type{});
                else launch(std::false_type{}, std::true_type{}, std::false_type{});
            }
        }
        Fast16CountOccupiedInline64ExtraKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                 kBlockThreads, 0, stream>>>(
            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, extra_slots,
            &flags[1]);
        uint32_t h_f[3] = {0u, 0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(h_f), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        loop_guard.Disarm();
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        ctx.pending_default_stream_work = false;
        if (h_f[2] != 0u) {
            if (ctx.d_external_overflow_flag != nullptr) {
                const uint32_t one = 1u;
                (void)StageH2DAsync(ctx.d_external_overflow_flag, &one, sizeof(uint32_t), stream);
                (void)hipStreamSynchronize(stream);
            }
            return TENZZA_AGG_ERR_OVERFLOW;
        }
        if (h_f[0] != 0u) {
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_slot_soa_buf.Reset();
            const uint64_t grow_shift =
                (ht_cap * 4ULL <= kFusedMultiAggMaxCap && ht_cap < n) ? 2u : 1u;
            ht_cap <<= grow_shift;
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows, d_soa_buf;
    StreamSyncGuard stream_guard;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, false);
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
        !d_soa_buf.Alloc(soa_bytes, &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(&flags[1], 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    stream_guard.Arm(stream);
    Fast16CompactInline64MultiAggExtraKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
        ctx.aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
        extra_slots, d_rep_rows.As<uint32_t>(), soa, &flags[1]);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr, false,
                                                result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    stream_guard.Disarm();
    result->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}

} // namespace tenzza::agg
