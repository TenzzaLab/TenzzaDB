// SPDX-License-Identifier: Apache-2.0
// Fused A4 Inline64 Tiny ALU multi-aggregate GPU kernels (7 template variants).
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/agg/agg_tiny_alu_device.hpp"

namespace tenzza::agg {
namespace {

__device__ __forceinline__ uint32_t TinyCombLookup(uint32_t *s_slot, uint32_t comb_slots, uint32_t slot) {
    const uint32_t sh = (comb_slots >= 256u) ? 8u : ((comb_slots >= 128u) ? 7u : 6u);
    const uint32_t cs = (slot ^ (slot >> sh)) & (comb_slots - 1u);
    uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
    if (cur == kEmptyRowId) {
        const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
        cur = (prev == kEmptyRowId) ? slot : prev;
    }
    return (cur == slot) ? cs : comb_slots;
}

// Separate pure-SMEM and pure-GMEM atomic helpers (zero generic-pointer QSPC overhead).
template <bool kWithMinMax>
__device__ __forceinline__ void TinyAccumSmem(
    uint8_t op, uint8_t is_iavg, SmemWord64 *s_pool, uint32_t base, uint32_t cs, uint32_t comb_slots,
    uint64_t lo_ok, int64_t hi, double d_val, uint64_t cnt) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) AtomicAddU64(&s_pool[base + cs].u, cnt);
    else if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u, &s_pool[base + 2u * comb_slots + cs].u, {lo_ok, hi});
        uint64_t *pd = &s_pool[base + 3u * comb_slots + cs].u;
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(pd, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(pd) == 0ULL) AtomicAddU64(pd, 1ULL);
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        AtomicAddF64(&s_pool[base + cs].d, d_val);
        uint64_t *pb = &s_pool[base + comb_slots + cs].u;
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(pb, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(pb) == 0ULL) AtomicAddU64(pb, 1ULL);
    } else if constexpr (kWithMinMax) {
        if (op == TENZZA_AGG_OP_MIN) AtomicMinU64(&s_pool[base + cs].u, lo_ok); else if (op == TENZZA_AGG_OP_MAX) AtomicMaxU64(&s_pool[base + cs].u, lo_ok);
        uint64_t *pb = &s_pool[base + comb_slots + cs].u;
        if (*reinterpret_cast<const volatile uint64_t *>(pb) == 0ULL) AtomicAddU64(pb, 1ULL);
    }
}

template <bool kWithMinMax, bool kWithExt>
__device__ __forceinline__ void TinyAccumGlobal(
    uint8_t op, uint8_t is_iavg, const AggSoaPtrs &p, uint32_t slot,
    uint64_t lo_ok, int64_t hi, uint64_t ext, double d_val, uint64_t cnt) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) AtomicAddU64(&p.u64_a[slot], cnt);
    else if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], {lo_ok, hi});
        if constexpr (kWithExt) { const uint64_t sgn = (hi < 0) ? ~0ULL : 0ULL; if (ext != sgn) AtomicAddU64(&p.u64_c[slot], ext - sgn); }
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_d[slot], cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) AtomicAddU64(&p.u64_d[slot], 1ULL);
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        AtomicAddF64(&p.f64_a[slot], d_val);
        if (op == TENZZA_AGG_OP_AVG) AtomicAddU64(&p.u64_b[slot], cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) AtomicAddU64(&p.u64_b[slot], 1ULL);
    } else if constexpr (kWithMinMax) {
        if (op == TENZZA_AGG_OP_MIN) AtomicMinU64(&p.u64_a[slot], lo_ok); else if (op == TENZZA_AGG_OP_MAX) AtomicMaxU64(&p.u64_a[slot], lo_ok);
        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) AtomicAddU64(&p.u64_b[slot], 1ULL);
    }
}

template <bool kInlineFilter, bool kInlineKey, bool kInlineAgg>
__launch_bounds__(256, 3)
__global__ void A4TinyAluInline64MultiAggKernel(
    const TinyAluA4Plan *__restrict__ d_plan, const uint64_t *__restrict__ global_filter,
    const uint32_t *__restrict__ d_row_ids_or_null, uint64_t num_rows,
    uint64_t *__restrict__ d_inline_keys, uint32_t *__restrict__ d_inline_rep,
    const AggSoaSet *__restrict__ d_slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *__restrict__ d_need_grow, uint32_t *__restrict__ d_overflow) {
    __shared__ uint32_t s_comb_slot[kTinyCombMaxSlots];
    __shared__ SmemWord64 s_comb_pool[kTinyCombPoolWords];
    __shared__ uint16_t s_agg_off[kTinyMaxAggs];
    __shared__ TinyAggColMeta s_agg_m[kTinyMaxAggs];
    __shared__ std::conditional_t<kInlineFilter, TinyAluProg, TinyEmptyProg> s_filt;
    __shared__ std::conditional_t<kInlineKey, TinyAluProg, TinyEmptyProg> s_key;
    __shared__ std::conditional_t<kInlineAgg, TinyAluProg, TinyEmptyProg> s_agg[kInlineAgg ? kTinyMaxAggs : 1u];

    const uint32_t tid = threadIdx.x, num_aggs = d_plan->num_aggs;
    const AggSoaSet &slot_soa = *d_slot_soa;
    if (tid < num_aggs && tid < kTinyMaxAggs) s_agg_m[tid] = d_plan->aggs[tid];
    if constexpr (kInlineFilter) CopyTinyProgToShared(&d_plan->filter_prog, s_filt);
    if constexpr (kInlineKey) CopyTinyProgToShared(&d_plan->key_prog, s_key);
    if constexpr (kInlineAgg) {
        for (uint32_t a = 0u; a < num_aggs && a < kTinyMaxAggs; ++a)
            if ((d_plan->inline_agg_mask & (1u << a)) != 0u) CopyTinyProgToShared(&d_plan->agg_progs[a], s_agg[a]);
    }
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
    const uint8_t k0_tag = d_plan->key0_tag, k0_dt = d_plan->key0_dtype, k1_tag = d_plan->key1_tag, k1_dt = d_plan->key1_dtype;
    const bool is_pair32 = d_plan->is_pair32 != 0u, allow_null_key = d_plan->allow_null_key != 0u;
    const int8_t coal_idx = d_plan->coal_agg_idx; const uint32_t cstar_mask = d_plan->cstar_mask;
    uint64_t row_begin = 0ULL, row_end = 0ULL; ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap), null_slot = static_cast<uint32_t>(cap + 1ULL);

    bool has_prev = false, prev_is_null = false, aborted = false;
    uint64_t prev_key = 0ULL, r_cstar = 0ULL, r_lo = 0ULL, r_cnt = 0ULL;
    int64_t r_hi = 0LL; double r_d = 0.0; uint32_t prev_slot = kEmptyRowId, iter = 0u;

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

    for (uint64_t i = row_begin + tid; i < row_end && !aborted; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u && ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
            *reinterpret_cast<const volatile uint32_t *>(d_overflow)) != 0u)) { aborted = true; break; }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalTinyAluProg(s_filt, r);
            if (fres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }
        uint64_t key = 0ULL; bool key_is_null = false;
        if constexpr (kInlineKey) {
            const auto kres = EvalTinyAluProg(s_key, r);
            if (kres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
            if (kres.valid == 0u) key_is_null = true;
            else key = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(s_key.output_dtype, kres.val);
        } else {
            uint64_t kv0 = 0ULL;
            if (!TinyLoadCol(k0_ptr.data, k0_ptr.valid, k0_tag, r, kv0)) key_is_null = allow_null_key;
            else {
                const uint64_t ek0 = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(k0_dt, kv0);
                if (is_pair32) {
                    uint64_t kv1 = 0ULL; (void)TinyLoadCol(k1_ptr.data, k1_ptr.valid, k1_tag, r, kv1);
                    key = ((ek0 & 0xFFFFFFFFULL) << 32u) | (tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(k1_dt, kv1) & 0xFFFFFFFFULL);
                } else key = ek0;
            }
        }
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) matched = prev_slot;
        else {
            if (has_prev) flush_run();
            if (key_is_null || key == kEmptyInlineKey) {
                const uint32_t xsl = key_is_null ? null_slot : sentinel_slot;
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[xsl]) == kEmptyRowId)
                    (void)atomicCAS(&d_inline_rep[xsl], kEmptyRowId, r);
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
                if (matched == kEmptyRowId) { atomicOr(d_need_grow, 1u); aborted = true; break; }
            }
            has_prev = true; prev_is_null = key_is_null; prev_key = key; prev_slot = matched;
        }
        if (cstar_mask != 0u) ++r_cstar;
        uint32_t cs = comb_slots; bool cs_done = false;
        #pragma unroll 1
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const TinyAggColMeta &am = s_agg_m[a];
            if (am.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
            uint64_t raw = 0ULL; uint8_t vdt = am.dtype; bool valid = false;
            if constexpr (kInlineAgg) {
                if (am.is_inline_expr != 0u) {
                    const auto ares = EvalTinyAluProg(s_agg[a], r);
                    if (ares.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
                    valid = (ares.valid != 0u); raw = ares.val; vdt = s_agg[a].output_dtype;
                } else valid = TinyLoadCol(am.data, am.valid, am.col_tag, r, raw);
            } else valid = TinyLoadCol(am.data, am.valid, am.col_tag, r, raw);
            if (!valid) continue;
            if (static_cast<int8_t>(a) == coal_idx) {
                if (am.agg_op == TENZZA_AGG_OP_COUNT) ++r_cnt;
                else if (am.agg_op == TENZZA_AGG_OP_SUM_I128 || (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) {
                    const auto v = tenzza::expr::inlined::InlineScalarToI128(vdt, raw);
                    tenzza::runtime::semantics::SignedI128 nxt{};
                    if (tenzza::runtime::semantics::CheckedAddI128({r_lo, r_hi}, v, nxt)) { r_lo = nxt.lo; r_hi = nxt.hi; ++r_cnt; }
                    else { TinyAccumGlobal<false, false>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a], matched, v.lo, v.hi, 0ULL, 0.0, 1ULL); }
                } else { const double x = tenzza::expr::inlined::InlineScalarToDouble(vdt, raw); r_d = (r_cnt == 0ULL) ? x : (r_d + x); ++r_cnt; }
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
        if (comb_slots != 0u && cs < comb_slots) TinyAccumSmem<true>(am.agg_op, am.is_int_avg, s_comb_pool, static_cast<uint32_t>(s_agg_off[a]) * comb_slots, cs, comb_slots, lo_ok, hi_v, dv, 1ULL);
                else TinyAccumGlobal<true, false>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a], matched, lo_ok, hi_v, 0ULL, dv, 1ULL);
            }
        }
    }

    if (!aborted && has_prev) flush_run();
    if (comb_slots == 0u) return;
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u || tid >= comb_slots) return;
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

} // namespace

void LaunchA4TinyAluInline64Kernel(
    hipStream_t stream, uint32_t igrid, const TinyAluA4Plan &h_plan, const TinyAluA4Plan *d_plan,
    const uint64_t *global_filter, const uint32_t *d_act_rows, uint64_t n, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, const AggSoaSet *d_slot_soa, uint64_t ht_cap, uint64_t max_probe,
    uint32_t *d_need_grow, uint32_t *d_overflow) {
    auto go = [&](auto f_t, auto k_t, auto a_t) {
        A4TinyAluInline64MultiAggKernel<decltype(f_t)::value, decltype(k_t)::value, decltype(a_t)::value><<<igrid, kBlockThreads, 0, stream>>>(
            d_plan, global_filter, d_act_rows, n, d_inline_keys, d_inline_rep, d_slot_soa, ht_cap, max_probe, d_need_grow, d_overflow);
    };
    const bool hf = h_plan.has_filter != 0u, hk = h_plan.has_key_expr != 0u, ha = h_plan.inline_agg_mask != 0u;
    if (hf) {
        if (hk && ha) go(std::true_type{}, std::true_type{}, std::true_type{});
        else if (hk) go(std::true_type{}, std::true_type{}, std::false_type{});
        else if (ha) go(std::true_type{}, std::false_type{}, std::true_type{});
        else go(std::true_type{}, std::false_type{}, std::false_type{});
    } else if (hk && ha) go(std::false_type{}, std::true_type{}, std::true_type{});
    else if (hk) go(std::false_type{}, std::true_type{}, std::false_type{});
    else go(std::false_type{}, std::false_type{}, std::true_type{});
}

} // namespace tenzza::agg
