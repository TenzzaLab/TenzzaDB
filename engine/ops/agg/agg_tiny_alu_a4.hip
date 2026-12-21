// SPDX-License-Identifier: Apache-2.0
// Fused A4 Inline64 Tiny ALU multi-aggregate GPU kernels (flat + direct FIXED_COMP)
// with 4-step open-addressed SMEM block combiner and zero-unpack direct driver.
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/agg/agg_tiny_alu_device.hpp"

namespace tenzza::agg {
namespace {

// 4-step open-addressed SMEM combiner lookup (eliminates birthday collisions at G <= 128).
__device__ __forceinline__ uint32_t TinyCombLookup(uint32_t *s_slot, uint32_t comb_slots,
                                                   uint32_t slot) {
    const uint32_t mask = comb_slots - 1u;
    const uint32_t sh = (comb_slots >= 256u) ? 8u : ((comb_slots >= 128u) ? 7u : 6u);
    uint32_t cs = (slot ^ (slot >> sh)) & mask;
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

// Separate pure-SMEM and pure-GMEM atomic helpers (zero generic-pointer QSPC overhead).
template <bool kWithMinMax>
__device__ __forceinline__ void TinyAccumSmem(
    uint8_t op, uint8_t is_iavg, SmemWord64 *s_pool, uint32_t base, uint32_t cs, uint32_t comb_slots,
    uint64_t lo_ok, int64_t hi, double d_val, uint64_t cnt) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
        AtomicAddU64(&s_pool[base + cs].u, cnt);
    } else if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u,
                             &s_pool[base + 2u * comb_slots + cs].u, {lo_ok, hi});
        uint64_t *pd = &s_pool[base + 3u * comb_slots + cs].u;
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(pd, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(pd) == 0ULL) AtomicAddU64(pd, 1ULL);
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        AtomicAddF64(&s_pool[base + cs].d, d_val);
        uint64_t *pb = &s_pool[base + comb_slots + cs].u;
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(pb, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(pb) == 0ULL) AtomicAddU64(pb, 1ULL);
    } else if constexpr (kWithMinMax) {
        uint64_t *vp = &s_pool[base + cs].u;
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(vp);
        if (op == TENZZA_AGG_OP_MIN) { if (lo_ok < cur) AtomicMinU64(vp, lo_ok); }
        else if (op == TENZZA_AGG_OP_MAX) { if (lo_ok > cur) AtomicMaxU64(vp, lo_ok); }
        uint64_t *pb = &s_pool[base + comb_slots + cs].u;
        if (*reinterpret_cast<const volatile uint64_t *>(pb) == 0ULL) AtomicAddU64(pb, 1ULL);
    }
}

template <bool kWithMinMax, bool kWithExt>
__device__ __forceinline__ void TinyAccumGlobal(
    uint8_t op, uint8_t is_iavg, const AggSoaPtrs &p, uint32_t slot,
    uint64_t lo_ok, int64_t hi, uint64_t ext, double d_val, uint64_t cnt) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
        AtomicAddU64(&p.u64_a[slot], cnt);
    } else if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], {lo_ok, hi});
        if constexpr (kWithExt) {
            const uint64_t sgn = (hi < 0) ? ~0ULL : 0ULL;
            if (ext != sgn) AtomicAddU64(&p.u64_c[slot], ext - sgn);
        }
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_d[slot], cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) {
            AtomicAddU64(&p.u64_d[slot], 1ULL);
        }
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        AtomicAddF64(&p.f64_a[slot], d_val);
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_b[slot], cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) {
            AtomicAddU64(&p.u64_b[slot], 1ULL);
        }
    } else if constexpr (kWithMinMax) {
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&p.u64_a[slot]);
        if (op == TENZZA_AGG_OP_MIN) { if (lo_ok < cur) AtomicMinU64(&p.u64_a[slot], lo_ok); }
        else if (op == TENZZA_AGG_OP_MAX) { if (lo_ok > cur) AtomicMaxU64(&p.u64_a[slot], lo_ok); }
        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) {
            AtomicAddU64(&p.u64_b[slot], 1ULL);
        }
    }
}

template <bool kInlineFilter, bool kInlineKey, bool kInlineAgg, bool kHasComp>
__launch_bounds__(256, 3)
__global__ void A4TinyAluInline64MultiAggKernel(
    const TinyAluA4Plan *__restrict__ d_plan, const uint64_t *__restrict__ global_filter,
    const uint32_t *__restrict__ d_row_ids_or_null, uint64_t num_rows,
    uint64_t *__restrict__ d_inline_keys, uint32_t *__restrict__ d_inline_rep,
    const AggSoaSet *__restrict__ d_slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *__restrict__ d_need_grow, uint32_t *__restrict__ d_overflow,
    uint32_t *__restrict__ d_need_fb) {
    __shared__ uint32_t s_comb_slot[kTinyCombMaxSlots];
    __shared__ SmemWord64 s_comb_pool[kTinyCombPoolWords];
    __shared__ uint16_t s_agg_off[kTinyMaxAggs];
    __shared__ TinyAggColMeta s_agg_m[kTinyMaxAggs];
    __shared__ uint32_t s_stop;
    __shared__ std::conditional_t<kInlineFilter, TinyAluProg, TinyEmptyProg> s_filt;
    __shared__ std::conditional_t<kInlineKey, TinyAluProg, TinyEmptyProg> s_key;
    __shared__ std::conditional_t<kInlineAgg, TinyAluProg, TinyEmptyProg> s_agg[kInlineAgg ? kTinyMaxAggs : 1u];
    using CompCacheT = std::conditional_t<kHasComp, TinyBlockCompCache, TinyEmptyCompCache>;
    __shared__ alignas(16) uint8_t s_comp_cache_raw[sizeof(CompCacheT)];
    CompCacheT &s_comp_cache = *reinterpret_cast<CompCacheT *>(s_comp_cache_raw);

    const uint32_t tid = threadIdx.x, num_aggs = d_plan->num_aggs;
    const uint32_t num_comp = d_plan->num_comp_cols;
    const AggSoaSet &slot_soa = *d_slot_soa;
    if (tid == 0u) s_stop = 0u;
    if (tid < num_aggs && tid < kTinyMaxAggs) s_agg_m[tid] = d_plan->aggs[tid];
    if constexpr (kInlineFilter) CopyTinyProgToShared(&d_plan->filter_prog, s_filt);
    if constexpr (kInlineKey) CopyTinyProgToShared(&d_plan->key_prog, s_key);
    if constexpr (kInlineAgg) {
        for (uint32_t a = 0u; a < num_aggs && a < kTinyMaxAggs; ++a)
            if ((d_plan->inline_agg_mask & (1u << a)) != 0u) CopyTinyProgToShared(&d_plan->agg_progs[a], s_agg[a]);
    }
    if constexpr (kHasComp) InitTinyBlockCompCache(s_comp_cache);
    __syncthreads();

    uint32_t wps = 0u; bool has_min = false;
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        if (tid == 0u) s_agg_off[a] = static_cast<uint16_t>(wps);
        const uint8_t op = s_agg_m[a].agg_op;
        wps += (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) ? 1u
               : ((op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && s_agg_m[a].is_int_avg != 0u)) ? 4u : 2u);
        if (op == TENZZA_AGG_OP_MIN) has_min = true;
    }
    const uint32_t comb_slots = (wps == 0u) ? 0u : ((wps * 256u <= kTinyCombPoolWords) ? 256u
                                : ((wps * 128u <= kTinyCombPoolWords) ? 128u : ((wps * 64u <= kTinyCombPoolWords) ? 64u : 0u)));
    if (comb_slots != 0u) {
        for (uint32_t i = tid; i < comb_slots * wps; i += kBlockThreads) s_comb_pool[i].u = 0ULL;
        if (tid < comb_slots) s_comb_slot[tid] = kEmptyRowId;
    }
    __syncthreads();
    if (comb_slots != 0u && has_min) {
        for (uint32_t a = 0u; a < num_aggs; ++a)
            if (s_agg_m[a].agg_op == TENZZA_AGG_OP_MIN && tid < comb_slots)
                s_comb_pool[static_cast<uint32_t>(s_agg_off[a]) * comb_slots + tid].u = ~0ULL;
        __syncthreads();
    }

    const TinyColPtr k0_ptr = d_plan->key0_ptr, k1_ptr = d_plan->key1_ptr;
    const uint8_t k0_tag = d_plan->key0_tag, k0_dt = d_plan->key0_dtype;
    const uint8_t k1_tag = d_plan->key1_tag, k1_dt = d_plan->key1_dtype;
    const uint8_t k0_cidx = d_plan->key0_comp_idx, k1_cidx = d_plan->key1_comp_idx;
    const bool is_pair32 = d_plan->is_pair32 != 0u, allow_null_key = d_plan->allow_null_key != 0u;
    const int8_t coal_idx = d_plan->coal_agg_idx; const uint32_t cstar_mask = d_plan->cstar_mask;
    uint64_t row_begin = 0ULL, row_end = 0ULL; ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap), null_slot = static_cast<uint32_t>(cap + 1ULL);

    bool has_prev = false, prev_is_null = false, aborted = false, local_fb = false;
    uint64_t prev_key = 0ULL, r_cstar = 0ULL, r_lo = 0ULL, r_cnt = 0ULL;
    int64_t r_hi = 0LL; double r_d = 0.0; uint32_t prev_slot = kEmptyRowId;

    auto flush_run = [&]() {
        if (r_cstar == 0ULL && r_cnt == 0ULL) return;
        const uint32_t cs = (comb_slots != 0u) ? TinyCombLookup(s_comb_slot, comb_slots, prev_slot) : 0u;
        const bool hit = (comb_slots != 0u && cs < comb_slots);
        for (uint32_t m = cstar_mask; r_cstar != 0ULL && m != 0u; m &= (m - 1u)) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            if (hit) AtomicAddU64(&s_comb_pool[static_cast<uint32_t>(s_agg_off[a]) * comb_slots + cs].u, r_cstar);
            else AtomicAddU64(&slot_soa.ptrs[a].u64_a[prev_slot], r_cstar);
        }
        r_cstar = 0ULL;
        if (coal_idx >= 0 && r_cnt != 0ULL) {
            const uint32_t a = static_cast<uint32_t>(coal_idx);
            if (hit) TinyAccumSmem<false>(s_agg_m[a].agg_op, s_agg_m[a].is_int_avg, s_comb_pool, static_cast<uint32_t>(s_agg_off[a]) * comb_slots, cs, comb_slots, r_lo, r_hi, r_d, r_cnt);
            else TinyAccumGlobal<false, false>(s_agg_m[a].agg_op, s_agg_m[a].is_int_avg, slot_soa.ptrs[a], prev_slot, r_lo, r_hi, 0ULL, r_d, r_cnt);
            r_lo = 0ULL; r_hi = 0LL; r_d = 0.0; r_cnt = 0ULL;
        }
    };

    auto process_row = [&](uint32_t r, const TinyBlockCompCache *cache_ptr) {
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) return;
        if constexpr (kInlineFilter) {
            const auto fres = EvalTinyAluProg<kHasComp>(
                s_filt, r, kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, &local_fb);
            if (local_fb) { aborted = true; return; }
            if (fres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; return; }
            if (fres.valid == 0u || fres.val == 0ULL) return;
        }
        uint64_t key = 0ULL; bool key_is_null = false;
        if constexpr (kInlineKey) {
            const auto kres = EvalTinyAluProg<kHasComp>(
                s_key, r, kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, &local_fb);
            if (local_fb) { aborted = true; return; }
            if (kres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; return; }
            auto enc_pair32_half = [&](uint8_t dt, uint64_t raw, uint64_t &out_h) -> bool {
                if (dt == TENZZA_DTYPE_I64) {
                    const int64_t sv = static_cast<int64_t>(raw);
                    if (sv < static_cast<int64_t>(INT32_MIN) || sv > static_cast<int64_t>(INT32_MAX)) {
                        return false;
                    }
                    out_h = static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(sv)) ^ 0x80000000u);
                    return true;
                }
                if (dt == TENZZA_DTYPE_U64) {
                    if (raw > 0xFFFFFFFFULL) return false;
                    out_h = raw;
                    return true;
                }
                out_h = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dt, raw) & 0xFFFFFFFFULL;
                return true;
            };
            if (is_pair32) {
                if (kres.valid == 0u) { local_fb = true; aborted = true; return; }
                uint64_t ek0 = 0ULL, ek1 = 0ULL;
                if (!enc_pair32_half(s_key.output_dtype, kres.val, ek0)) {
                    local_fb = true; aborted = true; return;
                }
                uint64_t kv1 = 0ULL;
                const bool k1_ok = TinyLoadColOrComp<kHasComp>(
                    k1_ptr.data, k1_ptr.valid, k1_tag, k1_cidx,
                    kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, r, kv1, local_fb);
                if (local_fb || !k1_ok || !enc_pair32_half(k1_dt, kv1, ek1)) {
                    local_fb = true; aborted = true; return;
                }
                key = (ek0 << 32u) | ek1;
            } else if (kres.valid == 0u) {
                key_is_null = true;
            } else {
                key = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(s_key.output_dtype, kres.val);
            }
        } else {
            auto enc_pair32_half = [&](uint8_t dt, uint64_t raw, uint64_t &out_h) -> bool {
                if (dt == TENZZA_DTYPE_I64) {
                    const int64_t sv = static_cast<int64_t>(raw);
                    if (sv < static_cast<int64_t>(INT32_MIN) || sv > static_cast<int64_t>(INT32_MAX)) {
                        return false;
                    }
                    out_h = static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(sv)) ^ 0x80000000u);
                    return true;
                }
                if (dt == TENZZA_DTYPE_U64) {
                    if (raw > 0xFFFFFFFFULL) return false;
                    out_h = raw;
                    return true;
                }
                out_h = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dt, raw) & 0xFFFFFFFFULL;
                return true;
            };
            uint64_t kv0 = 0ULL;
            const bool k0_ok = TinyLoadColOrComp<kHasComp>(
                k0_ptr.data, k0_ptr.valid, k0_tag, k0_cidx,
                kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, r, kv0, local_fb);
            if (local_fb) { aborted = true; return; }
            if (!k0_ok) {
                if (is_pair32) { local_fb = true; aborted = true; return; }
                key_is_null = allow_null_key;
            } else if (is_pair32) {
                uint64_t ek0 = 0ULL, ek1 = 0ULL, kv1 = 0ULL;
                if (!enc_pair32_half(k0_dt, kv0, ek0)) { local_fb = true; aborted = true; return; }
                const bool k1_ok = TinyLoadColOrComp<kHasComp>(
                    k1_ptr.data, k1_ptr.valid, k1_tag, k1_cidx,
                    kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, r, kv1, local_fb);
                if (local_fb || !k1_ok || !enc_pair32_half(k1_dt, kv1, ek1)) {
                    local_fb = true; aborted = true; return;
                }
                key = (ek0 << 32u) | ek1;
            } else {
                key = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(k0_dt, kv0);
            }
        }
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
        } else {
            if (has_prev) flush_run();
            if (key_is_null || key == kEmptyInlineKey) {
                const uint32_t xsl = key_is_null ? null_slot : sentinel_slot;
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[xsl]) == kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[xsl], kEmptyRowId, r);
                }
                matched = xsl;
            } else {
                uint64_t sl = SplitMix64(key) & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) { matched = static_cast<uint32_t>(sl); break; }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev = AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) { d_inline_rep[sl] = r; matched = static_cast<uint32_t>(sl); break; }
                        if (prev == key) { matched = static_cast<uint32_t>(sl); break; }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) { atomicOr(d_need_grow, 1u); aborted = true; return; }
            }
            has_prev = true; prev_is_null = key_is_null; prev_key = key; prev_slot = matched;
        }
        if (cstar_mask != 0u) ++r_cstar;
        uint32_t cs = comb_slots; bool cs_done = false;
        #pragma unroll 1
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const TinyAggColMeta &am = s_agg_m[a];
            if (am.agg_op == TENZZA_AGG_OP_COUNT_STAR && ((cstar_mask & (1u << a)) != 0u)) continue;
            if (am.has_filter != 0u && !RowIsValid(am.filter_bits, r)) continue;
            if (am.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                if (!cs_done && comb_slots != 0u) { cs = TinyCombLookup(s_comb_slot, comb_slots, matched); cs_done = true; }
                if (comb_slots != 0u && cs < comb_slots) {
                    AtomicAddU64(&s_comb_pool[static_cast<uint32_t>(s_agg_off[a]) * comb_slots + cs].u, 1ULL);
                } else {
                    AtomicAddU64(&slot_soa.ptrs[a].u64_a[matched], 1ULL);
                }
                continue;
            }
            uint64_t raw = 0ULL; uint8_t vdt = am.dtype; bool valid = false;
            if constexpr (kInlineAgg) {
                if (am.is_inline_expr != 0u) {
                    const auto ares = EvalTinyAluProg<kHasComp>(
                        s_agg[a], r, kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, &local_fb);
                    if (local_fb) { aborted = true; break; }
                    if (ares.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
                    valid = (ares.valid != 0u); raw = ares.val; vdt = s_agg[a].output_dtype;
                } else {
                    valid = TinyLoadColOrComp<kHasComp>(
                        am.data, am.valid, am.col_tag, am.comp_idx,
                        kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, r, raw, local_fb);
                    if (local_fb) { aborted = true; break; }
                }
            } else {
                valid = TinyLoadColOrComp<kHasComp>(
                    am.data, am.valid, am.col_tag, am.comp_idx,
                    kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, r, raw, local_fb);
                if (local_fb) { aborted = true; break; }
            }
            if (!valid) continue;
            if (static_cast<int8_t>(a) == coal_idx) {
                if (am.agg_op == TENZZA_AGG_OP_COUNT) ++r_cnt;
                else if (am.agg_op == TENZZA_AGG_OP_SUM_I128 || (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) {
                    const auto v = tenzza::expr::inlined::InlineScalarToI128(vdt, raw);
                    tenzza::runtime::semantics::SignedI128 nxt{};
                    if (tenzza::runtime::semantics::CheckedAddI128({r_lo, r_hi}, v, nxt)) { r_lo = nxt.lo; r_hi = nxt.hi; ++r_cnt; }
                    else { TinyAccumGlobal<false, false>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a], matched, v.lo, v.hi, 0ULL, 0.0, 1ULL); }
                } else {
                    const double x = tenzza::expr::inlined::InlineScalarToDouble(vdt, raw);
                    r_d = (r_cnt == 0ULL) ? x : (r_d + x); ++r_cnt;
                }
            } else {
                if (!cs_done && comb_slots != 0u) { cs = TinyCombLookup(s_comb_slot, comb_slots, matched); cs_done = true; }
                uint64_t lo_ok = 0ULL; int64_t hi_v = 0LL; double dv = 0.0;
                if (am.agg_op == TENZZA_AGG_OP_SUM_I128 || (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) {
                    const auto v = tenzza::expr::inlined::InlineScalarToI128(vdt, raw); lo_ok = v.lo; hi_v = v.hi;
                } else if (am.agg_op == TENZZA_AGG_OP_SUM_F64 || am.agg_op == TENZZA_AGG_OP_AVG) {
                    dv = tenzza::expr::inlined::InlineScalarToDouble(vdt, raw);
                } else if (am.agg_op == TENZZA_AGG_OP_MIN || am.agg_op == TENZZA_AGG_OP_MAX) {
                    lo_ok = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(vdt, raw);
                }
                if (comb_slots != 0u && cs < comb_slots) {
                    TinyAccumSmem<true>(am.agg_op, am.is_int_avg, s_comb_pool,
                                        static_cast<uint32_t>(s_agg_off[a]) * comb_slots, cs,
                                        comb_slots, lo_ok, hi_v, dv, 1ULL);
                } else {
                    TinyAccumGlobal<true, false>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a],
                                                 matched, lo_ok, hi_v, 0ULL, dv, 1ULL);
                }
            }
        }
    };

    if constexpr (kHasComp) {
        const bool use_cache = (d_row_ids_or_null == nullptr);
        uint32_t iter = 0u;
        for (uint64_t block_row = row_begin; block_row < row_end; block_row += kBlockThreads, ++iter) {
            if ((iter & 63u) == 0u) {
                if (tid == 0u) {
                    const uint32_t f = *reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
                                       *reinterpret_cast<const volatile uint32_t *>(d_overflow) |
                                       (d_need_fb ? *reinterpret_cast<const volatile uint32_t *>(d_need_fb) : 0u);
                    if (f != 0u) s_stop = 1u;
                }
                __syncthreads();
                if (s_stop != 0u) { aborted = true; break; }
            }
            const TinyBlockCompCache *cache_ptr = nullptr;
            if (use_cache) {
                const uint64_t block_end =
                    (block_row + kBlockThreads < row_end) ? (block_row + kBlockThreads) : row_end;
                RefreshTinyBlockCompCache(d_plan->comp_cols, num_comp, block_row,
                                          block_end - 1ULL, s_comp_cache);
                cache_ptr = &s_comp_cache;
            }
            const uint64_t i = block_row + tid;
            if (!aborted && i < row_end) {
                const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
                process_row(r, cache_ptr);
            }
        }
    } else {
        uint32_t iter = 0u;
        for (uint64_t i = row_begin + tid; i < row_end && !aborted; i += kBlockThreads, ++iter) {
            if ((iter & 15u) == 0u &&
                ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
                  *reinterpret_cast<const volatile uint32_t *>(d_overflow) |
                  (d_need_fb ? *reinterpret_cast<const volatile uint32_t *>(d_need_fb) : 0u)) != 0u)) {
                aborted = true;
                break;
            }
            const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
            process_row(r, nullptr);
        }
    }

    if (local_fb && d_need_fb != nullptr) atomicOr(d_need_fb, 1u);
    if (!aborted && has_prev) flush_run();
    if (comb_slots == 0u) return;
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u ||
        (d_need_fb != nullptr && *reinterpret_cast<const volatile uint32_t *>(d_need_fb) != 0u) ||
        tid >= comb_slots) {
        return;
    }
    const uint32_t sl = s_comb_slot[tid];
    if (sl == kEmptyRowId) return;
    #pragma unroll 1
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const TinyAggColMeta &am = s_agg_m[a];
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
        const bool is_i128 = (am.agg_op == TENZZA_AGG_OP_SUM_I128 || (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u));
        const uint64_t cnt = (am.agg_op == TENZZA_AGG_OP_COUNT_STAR || am.agg_op == TENZZA_AGG_OP_COUNT)
                             ? s_comb_pool[base + tid].u : s_comb_pool[base + (is_i128 ? 3u : 1u) * comb_slots + tid].u;
        if (cnt == 0ULL) continue;
        const uint64_t lo_ok = s_comb_pool[base + tid].u, ext = is_i128 ? s_comb_pool[base + 2u * comb_slots + tid].u : 0ULL;
        const int64_t hi_v = is_i128 ? static_cast<int64_t>(s_comb_pool[base + comb_slots + tid].u) : 0LL;
        TinyAccumGlobal<true, true>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a], sl, lo_ok, hi_v, ext, s_comb_pool[base + tid].d, cnt);
    }
}

__global__ void TinyCountOccupiedInline64Kernel(const uint64_t *d_inline_keys,
                                                const uint32_t *d_inline_rep, uint64_t cap,
                                                uint32_t extra_slots, uint32_t *d_count) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t total = cap + static_cast<uint64_t>(extra_slots);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local = 0u;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < total; sl += stride) {
        const bool occ = (sl < cap) ? (d_inline_keys[sl] != kEmptyInlineKey)
                                    : (d_inline_rep[sl] != kEmptyRowId);
        if (occ) ++local;
    }
    s_cnt[tid] = local;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_count, s_cnt[0]);
}

__global__ void TinyCompactInline64KeysAndSoaKernel(
    GaggAggSet aggs, const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
    AggSoaSet slot_soa, uint64_t cap, uint32_t extra_slots, uint32_t *d_rep_out,
    uint64_t *d_keys_out, uint8_t *d_key_null_out, AggSoaSet out_soa, uint32_t *d_cursor) {
    const uint64_t total = cap + static_cast<uint64_t>(extra_slots);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < total;
         sl += stride) {
        const bool occ = (sl < cap) ? (d_inline_keys[sl] != kEmptyInlineKey)
                                    : (d_inline_rep[sl] != kEmptyRowId);
        if (!occ) continue;
        const uint32_t dst = atomicAdd(d_cursor, 1u);
        d_rep_out[dst] = d_inline_rep[sl];
        if (sl < cap) {
            d_keys_out[dst] = d_inline_keys[sl];
            d_key_null_out[dst] = 0u;
        } else if (sl == cap) {
            d_keys_out[dst] = kEmptyInlineKey;
            d_key_null_out[dst] = 0u;
        } else {
            d_keys_out[dst] = 0ULL;
            d_key_null_out[dst] = 1u;
        }
        const uint32_t src_sl = static_cast<uint32_t>(sl);
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const AggSoaPtrs &sp = slot_soa.ptrs[a];
            const AggSoaPtrs &dp = out_soa.ptrs[a];
            switch (ad.agg_op) {
            case TENZZA_AGG_OP_COUNT_STAR:
            case TENZZA_AGG_OP_COUNT:
                dp.u64_a[dst] = sp.u64_a[src_sl];
                break;
            case TENZZA_AGG_OP_SUM_I128:
                dp.u64_a[dst] = sp.u64_a[src_sl];
                dp.u64_b[dst] = sp.u64_b[src_sl];
                dp.u64_c[dst] = sp.u64_c[src_sl];
                dp.u64_d[dst] = sp.u64_d[src_sl];
                break;
            case TENZZA_AGG_OP_SUM_F64:
                dp.f64_a[dst] = sp.f64_a[src_sl];
                dp.u64_b[dst] = sp.u64_b[src_sl];
                break;
            case TENZZA_AGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    dp.u64_a[dst] = sp.u64_a[src_sl];
                    dp.u64_b[dst] = sp.u64_b[src_sl];
                    dp.u64_c[dst] = sp.u64_c[src_sl];
                    dp.u64_d[dst] = sp.u64_d[src_sl];
                } else {
                    dp.f64_a[dst] = sp.f64_a[src_sl];
                    dp.u64_b[dst] = sp.u64_b[src_sl];
                }
                break;
            case TENZZA_AGG_OP_MIN:
            case TENZZA_AGG_OP_MAX:
                dp.u64_a[dst] = sp.u64_a[src_sl];
                dp.u64_b[dst] = sp.u64_b[src_sl];
                break;
            default:
                break;
            }
        }
    }
}

__global__ void DecodeTinyInlineKeyColKernel(
    const uint64_t *d_keys, const uint8_t *d_key_null, uint64_t out_groups,
    int32_t dtype, uint8_t pair_shift, uint8_t is_pair32, void *dst_data,
    uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            if (is_pair32 == 0u && d_key_null[i] != 0u) {
                DecodeTotalOrderKey64(dst_data, dtype, i, 0ULL);
                vf = 0u;
            } else {
                const uint64_t k = (is_pair32 != 0u)
                                       ? ((d_keys[i] >> pair_shift) & 0xFFFFFFFFULL)
                                       : d_keys[i];
                if (is_pair32 != 0u && dtype == TENZZA_DTYPE_I64) {
                    static_cast<int64_t *>(dst_data)[i] =
                        static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(k) ^ 0x80000000u));
                } else if (is_pair32 != 0u && dtype == TENZZA_DTYPE_U64) {
                    static_cast<uint64_t *>(dst_data)[i] = k;
                } else {
                    DecodeTotalOrderKey64(dst_data, dtype, i, k);
                }
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

void LaunchA4TinyAluInline64Impl(
    hipStream_t stream, uint32_t igrid, const TinyAluA4Plan &h_plan, const TinyAluA4Plan *d_plan,
    const uint64_t *global_filter, const uint32_t *d_act_rows, uint64_t n, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, const AggSoaSet *d_slot_soa, uint64_t ht_cap, uint64_t max_probe,
    uint32_t *d_need_grow, uint32_t *d_overflow, uint32_t *d_need_fb) {
    auto go = [&](auto f_t, auto k_t, auto a_t, auto c_t) {
        A4TinyAluInline64MultiAggKernel<decltype(f_t)::value, decltype(k_t)::value,
                                        decltype(a_t)::value, decltype(c_t)::value>
            <<<igrid, kBlockThreads, 0, stream>>>(
                d_plan, global_filter, d_act_rows, n, d_inline_keys, d_inline_rep, d_slot_soa,
                ht_cap, max_probe, d_need_grow, d_overflow, d_need_fb);
    };
    const bool hf = h_plan.has_filter != 0u, hk = h_plan.has_key_expr != 0u;
    const bool ha = h_plan.inline_agg_mask != 0u, hc = h_plan.has_compressed != 0u;
    auto dispatch_fka = [&](auto c_t) {
        if (hf) {
            if (hk && ha) go(std::true_type{}, std::true_type{}, std::true_type{}, c_t);
            else if (hk) go(std::true_type{}, std::true_type{}, std::false_type{}, c_t);
            else if (ha) go(std::true_type{}, std::false_type{}, std::true_type{}, c_t);
            else go(std::true_type{}, std::false_type{}, std::false_type{}, c_t);
        } else if (hk && ha) go(std::false_type{}, std::true_type{}, std::true_type{}, c_t);
        else if (hk) go(std::false_type{}, std::true_type{}, std::false_type{}, c_t);
        else if (ha) go(std::false_type{}, std::false_type{}, std::true_type{}, c_t);
        else go(std::false_type{}, std::false_type{}, std::false_type{}, c_t);
    };
    if (hc) dispatch_fka(std::true_type{});
    else dispatch_fka(std::false_type{});
}

} // namespace

void LaunchA4TinyAluInline64Kernel(
    hipStream_t stream, uint32_t igrid, const TinyAluA4Plan &h_plan, const TinyAluA4Plan *d_plan,
    const uint64_t *global_filter, const uint32_t *d_act_rows, uint64_t n, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, const AggSoaSet *d_slot_soa, uint64_t ht_cap, uint64_t max_probe,
    uint32_t *d_need_grow, uint32_t *d_overflow) {
    LaunchA4TinyAluInline64Impl(stream, igrid, h_plan, d_plan, global_filter, d_act_rows, n,
                                d_inline_keys, d_inline_rep, d_slot_soa, ht_cap, max_probe,
                                d_need_grow, d_overflow, nullptr);
}

int32_t RunA4TinyAluInline64Direct(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                   const TinyAluA4Plan &h_plan, TenzzaAggResultDesc *result,
                                   int32_t device_id, ScratchBudgetTracker &tracker) {
    if (ctx.has_any_distinct || ctx.has_any_var || ctx.keys.num_keys == 0u ||
        ctx.keys.num_keys > 2u || ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kTinyMaxAggs) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    if (result->out_key_cols != nullptr) {
        if (h_plan.is_pair32 != 0u) {
            if (!result->out_key_cols[0].d_data || !result->out_key_cols[1].d_data ||
                result->out_key_cols[0].dtype != static_cast<int32_t>(h_plan.key0_dtype) ||
                result->out_key_cols[1].dtype != static_cast<int32_t>(h_plan.key1_dtype)) {
                return TENZZA_AGG_ERR_INVALID_ARG;
            }
        } else {
            const int32_t k0_dt = (h_plan.has_key_expr != 0u)
                                      ? static_cast<int32_t>(h_plan.key_prog.output_dtype)
                                      : static_cast<int32_t>(h_plan.key0_dtype);
            if (!result->out_key_cols[0].d_data || result->out_key_cols[0].dtype != k0_dt) {
                return TENZZA_AGG_ERR_INVALID_ARG;
            }
        }
    }

    const size_t stage_bytes =
        AlignUp(sizeof(uint32_t) * 6u) + AlignUp(sizeof(TinyAluA4Plan)) + AlignUp(sizeof(AggSoaSet));
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, std::max<size_t>(4096u, stage_bytes),
        device_id);
    if (!sc || !sc.Ensure(std::max<size_t>(4096u, stage_bytes), 4096u, device_id)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, result);
    }

    const uint64_t n = ctx.active_row_count;
    uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n)
                                : std::min<uint64_t>(n, 65536ULL);
    if (h_plan.is_pair32 == 0u) {
        const uint8_t k0_dt = (h_plan.has_key_expr != 0u) ? h_plan.key_prog.output_dtype
                                                          : h_plan.key0_dtype;
        if (k0_dt == TENZZA_DTYPE_BOOL) est_ndv = std::min<uint64_t>(est_ndv, 4ULL);
        else if (k0_dt == TENZZA_DTYPE_I8 || k0_dt == TENZZA_DTYPE_U8) {
            est_ndv = std::min<uint64_t>(est_ndv, 256ULL);
        } else if (k0_dt == TENZZA_DTYPE_I16 || k0_dt == TENZZA_DTYPE_U16) {
            est_ndv = std::min<uint64_t>(est_ndv, 65536ULL);
        }
    }
    if (h_plan.has_key_expr != 0u || h_plan.is_pair32 != 0u) {
        est_ndv = std::min<uint64_t>(est_ndv, 65536ULL);
    }
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
    if (ht_cap > kFusedMultiAggMaxCap) return TENZZA_AGG_ERR_UNSUPPORTED;

    BumpAlloc meta_ba(sc.d_base(), sc.d_cap());
    auto *flags = meta_ba.Alloc<uint32_t>(6u); // [0]=grow,[1]=cnt,[2]=ovf,[3]=fb,[4]=k0null,[5]=k1null
    auto *d_slot_soa_dev = meta_ba.Alloc<AggSoaSet>(1u);
    auto *d_tiny_dev = meta_ba.Alloc<TinyAluA4Plan>(1u);
    if (!flags || !d_slot_soa_dev || !d_tiny_dev) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (!StageH2DAsync(d_tiny_dev, &h_plan, sizeof(TinyAluA4Plan), stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t extra_slots = (h_plan.allow_null_key != 0u) ? 2u : 1u;
    DeviceBuf d_inline_keys, d_inline_rep, d_slot_soa_buf;
    StreamSyncGuard loop_guard;
    AggSoaSet slot_soa{};
    uint32_t out_groups = 0u;
    for (;;) {
        if (ht_cap > kFusedMultiAggMaxCap) return TENZZA_AGG_ERR_UNSUPPORTED;
        const uint64_t slot_soa_slots = ht_cap + extra_slots;
        const size_t slot_soa_bytes = EstimateAggSoaBytes(ctx.aggs, slot_soa_slots, false, true);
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
            HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 6u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
        LaunchA4TinyAluInline64Impl(stream, igrid, h_plan, d_tiny_dev, ctx.aggs.global_filter,
                                    ctx.d_active_rows, n, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), d_slot_soa_dev, ht_cap, max_probe,
                                    &flags[0], &flags[2], &flags[3]);
        TinyCountOccupiedInline64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                          kBlockThreads, 0, stream>>>(
            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, extra_slots,
            &flags[1]);
        uint32_t h_f[4] = {0u, 0u, 0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(h_f), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        loop_guard.Disarm();
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        if (h_f[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (h_f[2] != 0u) {
            PropagateExternalOverflow(stream, ctx);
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

    DeviceBuf d_rep_rows, d_comp_keys, d_comp_knull, d_soa_buf;
    StreamSyncGuard stream_guard;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, false);
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
        !d_comp_keys.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
        !d_comp_knull.Alloc(static_cast<size_t>(out_groups) * sizeof(uint8_t), &tracker) ||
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
    TinyCompactInline64KeysAndSoaKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                          kBlockThreads, 0, stream>>>(
        ctx.aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
        extra_slots, d_rep_rows.As<uint32_t>(), d_comp_keys.As<uint64_t>(),
        d_comp_knull.As<uint8_t>(), soa, &flags[1]);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    // Decode out_key_cols directly from compacted inline keys (ZERO key re-eval / ZERO unpack!).
    const uint32_t kgrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    if (result->out_key_cols != nullptr) {
        if (h_plan.is_pair32 != 0u) {
            DecodeTinyInlineKeyColKernel<<<kgrid, kBlockThreads, 0, stream>>>(
                d_comp_keys.As<uint64_t>(), d_comp_knull.As<uint8_t>(), out_groups,
                static_cast<int32_t>(h_plan.key0_dtype), 32u, 1u,
                result->out_key_cols[0].d_data, result->out_key_cols[0].d_valid_bits, &flags[4]);
            DecodeTinyInlineKeyColKernel<<<kgrid, kBlockThreads, 0, stream>>>(
                d_comp_keys.As<uint64_t>(), d_comp_knull.As<uint8_t>(), out_groups,
                static_cast<int32_t>(h_plan.key1_dtype), 0u, 1u,
                result->out_key_cols[1].d_data, result->out_key_cols[1].d_valid_bits, &flags[5]);
        } else {
            const int32_t k0_dt = (h_plan.has_key_expr != 0u)
                                      ? static_cast<int32_t>(h_plan.key_prog.output_dtype)
                                      : static_cast<int32_t>(h_plan.key0_dtype);
            DecodeTinyInlineKeyColKernel<<<kgrid, kBlockThreads, 0, stream>>>(
                d_comp_keys.As<uint64_t>(), d_comp_knull.As<uint8_t>(), out_groups, k0_dt, 0u, 0u,
                result->out_key_cols[0].d_data, result->out_key_cols[0].d_valid_bits, &flags[4]);
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Materialize aggregate outputs & d_rep_row_ids_out via MaterializeFinalOutputs (skipping keys).
    TenzzaAggResultDesc agg_res = *result;
    agg_res.out_key_cols = nullptr;
    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr, false,
                                                &agg_res, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;

    if (result->out_key_cols != nullptr) {
        uint32_t h_knull[2] = {0u, 0u};
        if (HipFail(hipMemcpyAsync(sc.h_meta(), &flags[4], sizeof(h_knull), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_knull, sc.h_meta(), sizeof(h_knull));
        result->out_key_cols[0].row_count = out_groups;
        result->out_key_cols[0].has_nulls = (h_knull[0] != 0u) ? 1u : 0u;
        if (h_plan.is_pair32 != 0u) {
            result->out_key_cols[1].row_count = out_groups;
            result->out_key_cols[1].has_nulls = (h_knull[1] != 0u) ? 1u : 0u;
        }
    }
    stream_guard.Disarm();
    result->out_num_groups = agg_res.out_num_groups;
    result->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}

} // namespace tenzza::agg
