// SPDX-License-Identifier: Apache-2.0
// Fused A4 Inline64 Tiny ALU multi-aggregate GPU kernels (flat + direct FIXED_COMP)
// with 4-step open-addressed SMEM block combiner and zero-unpack direct driver.
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/agg/agg_smem_preagg.hpp"
#include "ops/agg/agg_tiny_alu_device.hpp"

namespace tenzza::agg {
namespace {

// 4-step open-addressed SMEM combiner lookup (eliminates birthday collisions at G <= 256).
__device__ __forceinline__ uint32_t TinyCombLookup(uint32_t *s_slot, uint32_t comb_slots,
                                                   uint32_t slot) {
    const uint32_t mask = comb_slots - 1u;
    const uint32_t sh = (comb_slots >= 256u) ? 8u
                                             : ((comb_slots >= 128u) ? 7u
                                                                     : ((comb_slots >= 64u) ? 6u : 5u));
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
        AtomicUpdateMinMaxTag(&s_pool[base + comb_slots + cs].u, cnt);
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
        AtomicUpdateMinMaxTag(&p.u64_b[slot], cnt);
    }
}

__device__ __forceinline__ bool TinyEncPair32Half(uint8_t dt, uint64_t raw, uint64_t &out_h) {
    if (dt == TENZZA_DTYPE_I64) {
        const int64_t sv = static_cast<int64_t>(raw);
        if (sv < static_cast<int64_t>(INT32_MIN) || sv > static_cast<int64_t>(INT32_MAX)) {
            return false;
        }
        out_h = static_cast<uint64_t>(
            static_cast<uint32_t>(static_cast<int32_t>(sv)) ^ 0x80000000u);
        return true;
    }
    if (dt == TENZZA_DTYPE_U64) {
        if (raw > 0xFFFFFFFFULL) return false;
        out_h = raw;
        return true;
    }
    out_h = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dt, raw) & 0xFFFFFFFFULL;
    return true;
}

__device__ __forceinline__ void TinyFlushRunA4(
    uint32_t cstar_mask, int8_t coal_idx, const TinyAggColMeta *s_agg_m, const uint16_t *s_agg_off,
    uint32_t *s_comb_slot, SmemWord64 *s_comb_pool, uint32_t comb_slots,
    const AggSoaSet &slot_soa, uint32_t prev_slot, uint64_t &r_cstar, uint64_t &r_lo,
    int64_t &r_hi, double &r_d, uint64_t &r_cnt) {
    if (r_cstar == 0ULL && r_cnt == 0ULL) return;
    const uint32_t cs =
        (comb_slots != 0u) ? TinyCombLookup(s_comb_slot, comb_slots, prev_slot) : 0u;
    const bool hit = (comb_slots != 0u && cs < comb_slots);
    for (uint32_t m = cstar_mask; r_cstar != 0ULL && m != 0u; m &= (m - 1u)) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        if (hit) {
            AtomicAddU64(&s_comb_pool[static_cast<uint32_t>(s_agg_off[a]) * comb_slots + cs].u,
                         r_cstar);
        } else {
            AtomicAddU64(&slot_soa.ptrs[a].u64_a[prev_slot], r_cstar);
        }
    }
    r_cstar = 0ULL;
    if (coal_idx >= 0 && r_cnt != 0ULL) {
        const uint32_t a = static_cast<uint32_t>(coal_idx);
        if (hit) {
            TinyAccumSmem<false>(s_agg_m[a].agg_op, s_agg_m[a].is_int_avg, s_comb_pool,
                                 static_cast<uint32_t>(s_agg_off[a]) * comb_slots, cs, comb_slots,
                                 r_lo, r_hi, r_d, r_cnt);
        } else {
            TinyAccumGlobal<false, false>(s_agg_m[a].agg_op, s_agg_m[a].is_int_avg,
                                          slot_soa.ptrs[a], prev_slot, r_lo, r_hi, 0ULL, r_d,
                                          r_cnt);
        }
        r_lo = 0ULL;
        r_hi = 0LL;
        r_d = 0.0;
        r_cnt = 0ULL;
    }
}

__device__ __forceinline__ void TinyFlushCstarPreAgg(
    uint32_t cstar_mask, const uint16_t *s_agg_off, uint32_t total_slots, SmemWord64 *s_pool,
    const AggSoaSet &slot_soa, bool prev_in_smem, uint32_t prev_slot, uint64_t &prev_cstar_run) {
    if (prev_cstar_run == 0ULL) return;
    for (uint32_t m = cstar_mask; m != 0u; m &= (m - 1u)) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        if (prev_in_smem) {
            AtomicAddU64(&s_pool[static_cast<uint32_t>(s_agg_off[a]) * total_slots + prev_slot].u,
                         prev_cstar_run);
        } else {
            AtomicAddU64(&slot_soa.ptrs[a].u64_a[prev_slot], prev_cstar_run);
        }
    }
    prev_cstar_run = 0ULL;
}

template <bool kInlineFilter, bool kInlineKey, bool kInlineAgg, bool kHasComp>
__launch_bounds__(256, 2)
__global__ void A4TinyAluInline64MultiAggKernel(
    const TinyAluA4Plan *__restrict__ d_plan, const uint64_t *__restrict__ global_filter,
    const uint32_t *__restrict__ d_row_ids_or_null, uint64_t num_rows,
    uint64_t *__restrict__ d_inline_keys, uint32_t *__restrict__ d_inline_rep,
    const AggSoaSet *__restrict__ d_slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t num_inline_aggs, uint32_t comb_pool_words, uint32_t *__restrict__ d_need_grow,
    uint32_t *__restrict__ d_overflow, uint32_t *__restrict__ d_need_fb) {
    extern __shared__ uint4 s_dyn_u4[];
    __shared__ uint32_t s_comb_slot[kTinyCombMaxSlots];
    __shared__ uint16_t s_agg_off[kTinyMaxAggs];
    __shared__ uint8_t s_agg_prog_idx[kTinyMaxAggs];
    __shared__ TinyAggColMeta s_agg_m[kTinyMaxAggs];
    __shared__ uint32_t s_stop;
    using CompCacheT = std::conditional_t<kHasComp, TinyBlockCompCache, TinyEmptyCompCache>;
    using CompColsT = std::conditional_t<kHasComp, TinyCompColsSmem, TinyEmptyCompCache>;
    __shared__ alignas(16) uint8_t s_comp_cache_raw[sizeof(CompCacheT)];
    __shared__ alignas(8) uint8_t s_comp_cols_raw[sizeof(CompColsT)];
    CompCacheT &s_comp_cache = *reinterpret_cast<CompCacheT *>(s_comp_cache_raw);
    CompColsT &s_comp_cols = *reinterpret_cast<CompColsT *>(s_comp_cols_raw);

    const uint32_t tid = threadIdx.x, num_aggs = d_plan->num_aggs;
    const uint32_t num_comp = d_plan->num_comp_cols;
    const bool has_k0_expr = (d_plan->has_key_expr != 0u);
    const bool has_k1_expr = (d_plan->has_key1_expr != 0u);
    const AggSoaSet &slot_soa = *d_slot_soa;

    auto *p_prog = reinterpret_cast<TinyAluProg *>(s_dyn_u4);
    TinyAluProg *s_filt = nullptr;
    TinyAluProg *s_key0 = nullptr;
    TinyAluProg *s_key1 = nullptr;
    if constexpr (kInlineFilter) {
        s_filt = p_prog++;
        CopyTinyProgToShared(&d_plan->filter_prog, *s_filt);
    }
    if constexpr (kInlineKey) {
        if (has_k0_expr) {
            s_key0 = p_prog++;
            CopyTinyProgToShared(&d_plan->key_prog, *s_key0);
        }
        if (has_k1_expr) {
            s_key1 = p_prog++;
            CopyTinyProgToShared(&d_plan->key_prog1, *s_key1);
        }
    }
    TinyAluProg *s_agg = p_prog;
    if constexpr (kInlineAgg) {
        uint32_t slot_p = 0u;
        for (uint32_t a = 0u; a < num_aggs && a < kTinyMaxAggs; ++a) {
            if ((d_plan->inline_agg_mask & (1u << a)) != 0u) {
                if (tid == 0u) s_agg_prog_idx[a] = static_cast<uint8_t>(slot_p);
                CopyTinyProgToShared(&d_plan->agg_progs[a], s_agg[slot_p]);
                ++slot_p;
            } else if (tid == 0u) {
                s_agg_prog_idx[a] = 0xFFu;
            }
        }
        p_prog += num_inline_aggs;
    } else if (tid < kTinyMaxAggs) {
        s_agg_prog_idx[tid] = 0xFFu;
    }
    auto *s_comb_pool = reinterpret_cast<SmemWord64 *>(p_prog);

    if (tid == 0u) s_stop = 0u;
    if (tid < num_aggs && tid < kTinyMaxAggs) s_agg_m[tid] = d_plan->aggs[tid];
    if constexpr (kHasComp) {
        InitTinyBlockCompCache(s_comp_cache);
        CopyTinyCompColsToShared(d_plan->comp_cols, num_comp, s_comp_cols);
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
    const uint32_t comb_slots =
        (wps == 0u || comb_pool_words == 0u)
            ? 0u
            : ((wps * 256u <= comb_pool_words)
                   ? 256u
                   : ((wps * 128u <= comb_pool_words)
                          ? 128u
                          : ((wps * 64u <= comb_pool_words)
                                 ? 64u
                                 : ((wps * 32u <= comb_pool_words) ? 32u : 0u))));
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
    const uint8_t eff_dt0 = has_k0_expr ? d_plan->key_prog.output_dtype : k0_dt;
    const uint8_t eff_dt1 = has_k1_expr ? d_plan->key_prog1.output_dtype : k1_dt;
    const bool track_min_rep = IsFloatKeyDType(eff_dt0) || (is_pair32 && IsFloatKeyDType(eff_dt1));
    const int8_t coal_idx = d_plan->coal_agg_idx; const uint32_t cstar_mask = d_plan->cstar_mask;
    uint64_t row_begin = 0ULL, row_end = 0ULL; ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap), null_slot = static_cast<uint32_t>(cap + 1ULL);

    bool has_prev = false, prev_is_null = false, aborted = false, local_fb = false;
    uint64_t prev_key = 0ULL, r_cstar = 0ULL, r_lo = 0ULL, r_cnt = 0ULL;
    int64_t r_hi = 0LL; double r_d = 0.0; uint32_t prev_slot = kEmptyRowId;

    const bool use_cache = (kHasComp && d_row_ids_or_null == nullptr);
    const uint16_t df_mask = kHasComp ? d_plan->delta_for_col_mask : 0u;
    uint64_t cached_fast_end = 0ULL;
    uint32_t iter = 0u;
    for (uint64_t block_row = row_begin; block_row < row_end; block_row += kBlockThreads, ++iter) {
        if constexpr (kHasComp) {
            if ((iter & 63u) == 0u) {
                __syncthreads();
                if (tid == 0u) {
                    const uint32_t f = *reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
                                       *reinterpret_cast<const volatile uint32_t *>(d_overflow) |
                                       (d_need_fb ? *reinterpret_cast<const volatile uint32_t *>(d_need_fb) : 0u);
                    if (f != 0u) s_stop = 1u;
                }
                __syncthreads();
                if (s_stop != 0u) { aborted = true; break; }
            }
        } else {
            if (aborted) break;
            if ((iter & 31u) == 0u &&
                ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
                  *reinterpret_cast<const volatile uint32_t *>(d_overflow) |
                  (d_need_fb ? *reinterpret_cast<const volatile uint32_t *>(d_need_fb) : 0u)) != 0u)) {
                aborted = true;
                break;
            }
        }
        const uint64_t block_end =
            (block_row + kBlockThreads < row_end) ? (block_row + kBlockThreads) : row_end;
        if (d_row_ids_or_null == nullptr && global_filter != nullptr && (block_row & 63ULL) == 0ULL) {
            const uint64_t w0 = block_row >> 6u;
            const uint64_t w_end = (block_end + 63ULL) >> 6u;
            uint64_t any_bits = 0ULL;
            for (uint64_t w = w0; w < w_end; ++w) any_bits |= global_filter[w];
            if (any_bits == 0ULL) continue;
        }
        const TinyBlockCompCache *cache_ptr = nullptr;
        const tenzza::expr::CompressedFixedColDev *comp_ptr = nullptr;
        if constexpr (kHasComp) {
            comp_ptr = s_comp_cols.cols;
            if (use_cache) {
                if (block_end > cached_fast_end) {
                    cached_fast_end = RefreshTinyBlockCompCache(
                        comp_ptr, num_comp, block_row, block_end - 1ULL, s_comp_cache, df_mask);
                }
                cache_ptr = &s_comp_cache;
            }
        }
        const uint64_t i = block_row + tid;
        if (aborted || i >= row_end) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalTinyAluProg<kHasComp>(
                *s_filt, r, comp_ptr, cache_ptr, &local_fb);
            if (local_fb) { aborted = true; continue; }
            if (fres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; continue; }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }
        uint64_t key = 0ULL; bool key_is_null = false;
        uint64_t kv0 = 0ULL; uint8_t dt0 = k0_dt; bool ok0 = false;
        if constexpr (kInlineKey) {
            if (has_k0_expr) {
                const auto kres0 = EvalTinyAluProg<kHasComp>(
                    *s_key0, r, comp_ptr, cache_ptr, &local_fb);
                if (local_fb) { aborted = true; continue; }
                if (kres0.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; continue; }
                ok0 = (kres0.valid != 0u); kv0 = kres0.val; dt0 = s_key0->output_dtype;
            } else {
                ok0 = TinyLoadColOrComp<kHasComp>(
                    k0_ptr.data, k0_ptr.valid, k0_tag, k0_cidx, comp_ptr, cache_ptr, r, kv0,
                    local_fb);
                if (local_fb) { aborted = true; continue; }
            }
        } else {
            ok0 = TinyLoadColOrComp<kHasComp>(
                k0_ptr.data, k0_ptr.valid, k0_tag, k0_cidx, comp_ptr, cache_ptr, r, kv0, local_fb);
            if (local_fb) { aborted = true; continue; }
        }
        if (is_pair32) {
            if (!ok0) { local_fb = true; aborted = true; continue; }
            uint64_t ek0 = 0ULL, ek1 = 0ULL, kv1 = 0ULL; uint8_t dt1 = k1_dt; bool ok1 = false;
            if (!TinyEncPair32Half(dt0, kv0, ek0)) { local_fb = true; aborted = true; continue; }
            if constexpr (kInlineKey) {
                if (has_k1_expr) {
                    const auto kres1 = EvalTinyAluProg<kHasComp>(
                        *s_key1, r, comp_ptr, cache_ptr, &local_fb);
                    if (local_fb) { aborted = true; continue; }
                    if (kres1.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; continue; }
                    ok1 = (kres1.valid != 0u); kv1 = kres1.val; dt1 = s_key1->output_dtype;
                } else {
                    ok1 = TinyLoadColOrComp<kHasComp>(
                        k1_ptr.data, k1_ptr.valid, k1_tag, k1_cidx, comp_ptr, cache_ptr, r, kv1,
                        local_fb);
                    if (local_fb) { aborted = true; continue; }
                }
            } else {
                ok1 = TinyLoadColOrComp<kHasComp>(
                    k1_ptr.data, k1_ptr.valid, k1_tag, k1_cidx, comp_ptr, cache_ptr, r, kv1,
                    local_fb);
                if (local_fb) { aborted = true; continue; }
            }
            if (!ok1 || !TinyEncPair32Half(dt1, kv1, ek1)) { local_fb = true; aborted = true; continue; }
            key = (ek0 << 32u) | ek1;
        } else if (!ok0) {
            key_is_null = allow_null_key;
        } else {
            key = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dt0, kv0);
        }
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[matched], r);
        } else {
            if (has_prev) {
                TinyFlushRunA4(cstar_mask, coal_idx, s_agg_m, s_agg_off, s_comb_slot, s_comb_pool,
                               comb_slots, slot_soa, prev_slot, r_cstar, r_lo, r_hi, r_d, r_cnt);
            }
            if (key_is_null || key == kEmptyInlineKey) {
                const uint32_t xsl = key_is_null ? null_slot : sentinel_slot;
                if (track_min_rep) {
                    AtomicMinInlineRep(&d_inline_rep[xsl], r);
                } else if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[xsl]) == kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[xsl], kEmptyRowId, r);
                }
                matched = xsl;
            } else {
                uint64_t sl = SplitMix64(key) & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev = AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                            else d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) { atomicOr(d_need_grow, 1u); aborted = true; continue; }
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
                    const TinyAluProg &ap = s_agg[s_agg_prog_idx[a]];
                    const auto ares = EvalTinyAluProg<kHasComp>(
                        ap, r, comp_ptr, cache_ptr, &local_fb);
                    if (local_fb) { aborted = true; break; }
                    if (ares.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
                    valid = (ares.valid != 0u); raw = ares.val; vdt = ap.output_dtype;
                } else {
                    valid = TinyLoadColOrComp<kHasComp>(
                        am.data, am.valid, am.col_tag, am.comp_idx, comp_ptr, cache_ptr, r, raw,
                        local_fb);
                    if (local_fb) { aborted = true; break; }
                }
            } else {
                valid = TinyLoadColOrComp<kHasComp>(
                    am.data, am.valid, am.col_tag, am.comp_idx, comp_ptr, cache_ptr, r, raw,
                    local_fb);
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
                uint64_t lo_ok = 0ULL; int64_t hi_v = 0LL; double dv = 0.0; uint64_t cnt_v = 1ULL;
                if (am.agg_op == TENZZA_AGG_OP_SUM_I128 || (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) {
                    const auto v = tenzza::expr::inlined::InlineScalarToI128(vdt, raw); lo_ok = v.lo; hi_v = v.hi;
                } else if (am.agg_op == TENZZA_AGG_OP_SUM_F64 || am.agg_op == TENZZA_AGG_OP_AVG) {
                    dv = tenzza::expr::inlined::InlineScalarToDouble(vdt, raw);
                } else if (am.agg_op == TENZZA_AGG_OP_MIN || am.agg_op == TENZZA_AGG_OP_MAX) {
                    lo_ok = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(vdt, raw);
                    cnt_v = EncodeInlineScalarMinMaxTag(vdt, raw, r);
                }
                if (comb_slots != 0u && cs < comb_slots) {
                    TinyAccumSmem<true>(am.agg_op, am.is_int_avg, s_comb_pool,
                                        static_cast<uint32_t>(s_agg_off[a]) * comb_slots, cs,
                                        comb_slots, lo_ok, hi_v, dv, cnt_v);
                } else {
                    TinyAccumGlobal<true, false>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a],
                                                 matched, lo_ok, hi_v, 0ULL, dv, cnt_v);
                }
            }
        }
    }

    if (local_fb && d_need_fb != nullptr) atomicOr(d_need_fb, 1u);
    if (!aborted && has_prev) {
        TinyFlushRunA4(cstar_mask, coal_idx, s_agg_m, s_agg_off, s_comb_slot, s_comb_pool,
                       comb_slots, slot_soa, prev_slot, r_cstar, r_lo, r_hi, r_d, r_cnt);
    }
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

// Single-CTA ~0.04 ms NDV sampler for TinyAlu inline/computed keys (samples up to 4096 strided rows).
__launch_bounds__(256)
__global__ void TinySampleInline64NdvKernel(
    const TinyAluA4Plan *__restrict__ d_plan, const uint64_t *__restrict__ global_filter,
    const uint32_t *__restrict__ d_row_ids_or_null, uint64_t num_rows,
    uint32_t *__restrict__ d_out_stats) {
    constexpr uint32_t kSetCap = 2048u;
    constexpr uint32_t kSetMask = kSetCap - 1u;
    __shared__ uint64_t s_set[kSetCap];
    __shared__ uint32_t s_unique;
    __shared__ uint32_t s_passed;
    __shared__ uint32_t s_sat;
    __shared__ uint32_t s_has_null;
    __shared__ uint32_t s_has_sent;
    __shared__ uint32_t s_fb;
    __shared__ TinyAluProg s_filt;
    __shared__ TinyAluProg s_key0;
    __shared__ TinyAluProg s_key1;

    const uint32_t tid = threadIdx.x;
    const bool hf = d_plan->has_filter != 0u;
    const bool hk0 = d_plan->has_key_expr != 0u;
    const bool hk1 = d_plan->has_key1_expr != 0u;
    const bool hc = d_plan->has_compressed != 0u;
    const bool is_pair32 = d_plan->is_pair32 != 0u;
    if (hf) CopyTinyProgToShared(&d_plan->filter_prog, s_filt);
    if (hk0) CopyTinyProgToShared(&d_plan->key_prog, s_key0);
    if (hk1) CopyTinyProgToShared(&d_plan->key_prog1, s_key1);
    for (uint32_t i = tid; i < kSetCap; i += kBlockThreads) s_set[i] = kEmptyInlineKey;
    if (tid == 0u) {
        s_unique = 0u;
        s_passed = 0u;
        s_sat = 0u;
        s_has_null = 0u;
        s_has_sent = 0u;
        s_fb = 0u;
    }
    __syncthreads();

    constexpr uint32_t kSamples = 4096u;
    const uint64_t stride = (num_rows > kSamples) ? (num_rows / kSamples) : 1ULL;
    const tenzza::expr::CompressedFixedColDev *cc = hc ? d_plan->comp_cols : nullptr;
    uint32_t my_passed = 0u;
    bool fb = false;
    for (uint32_t s = tid; s < kSamples; s += kBlockThreads) {
        const uint64_t idx = static_cast<uint64_t>(s) * stride;
        if (idx >= num_rows) break;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[idx] : static_cast<uint32_t>(idx);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (hf) {
            const auto fr = hc ? EvalTinyAluProg<true>(s_filt, r, cc, nullptr, &fb)
                               : EvalTinyAluProg<false>(s_filt, r, nullptr, nullptr, &fb);
            if (fb) { atomicOr(&s_fb, 1u); break; }
            if (fr.overflow != 0u || fr.valid == 0u || fr.val == 0ULL) continue;
        }
        uint64_t kv0 = 0ULL; uint8_t dt0 = d_plan->key0_dtype; bool ok0 = false;
        if (hk0) {
            const auto kr0 = hc ? EvalTinyAluProg<true>(s_key0, r, cc, nullptr, &fb)
                                : EvalTinyAluProg<false>(s_key0, r, nullptr, nullptr, &fb);
            if (fb) { atomicOr(&s_fb, 1u); break; }
            if (kr0.overflow != 0u) continue;
            ok0 = (kr0.valid != 0u); kv0 = kr0.val; dt0 = s_key0.output_dtype;
        } else {
            ok0 = hc ? TinyLoadColOrComp<true>(d_plan->key0_ptr.data, d_plan->key0_ptr.valid,
                                               d_plan->key0_tag, d_plan->key0_comp_idx, cc, nullptr,
                                               r, kv0, fb)
                     : TinyLoadColOrComp<false>(d_plan->key0_ptr.data, d_plan->key0_ptr.valid,
                                                d_plan->key0_tag, d_plan->key0_comp_idx, nullptr,
                                                nullptr, r, kv0, fb);
            if (fb) { atomicOr(&s_fb, 1u); break; }
        }
        uint64_t key = 0ULL;
        bool is_null = false;
        if (is_pair32) {
            if (!ok0) { atomicOr(&s_fb, 1u); break; }
            uint64_t ek0 = 0ULL, ek1 = 0ULL, kv1 = 0ULL; uint8_t dt1 = d_plan->key1_dtype; bool ok1 = false;
            if (!TinyEncPair32Half(dt0, kv0, ek0)) { atomicOr(&s_fb, 1u); break; }
            if (hk1) {
                const auto kr1 = hc ? EvalTinyAluProg<true>(s_key1, r, cc, nullptr, &fb)
                                    : EvalTinyAluProg<false>(s_key1, r, nullptr, nullptr, &fb);
                if (fb) { atomicOr(&s_fb, 1u); break; }
                if (kr1.overflow != 0u) continue;
                ok1 = (kr1.valid != 0u); kv1 = kr1.val; dt1 = s_key1.output_dtype;
            } else {
                ok1 = hc ? TinyLoadColOrComp<true>(d_plan->key1_ptr.data, d_plan->key1_ptr.valid,
                                                   d_plan->key1_tag, d_plan->key1_comp_idx, cc,
                                                   nullptr, r, kv1, fb)
                         : TinyLoadColOrComp<false>(d_plan->key1_ptr.data, d_plan->key1_ptr.valid,
                                                    d_plan->key1_tag, d_plan->key1_comp_idx,
                                                    nullptr, nullptr, r, kv1, fb);
                if (fb) { atomicOr(&s_fb, 1u); break; }
            }
            if (!ok1 || !TinyEncPair32Half(dt1, kv1, ek1)) { atomicOr(&s_fb, 1u); break; }
            key = (ek0 << 32u) | ek1;
        } else if (!ok0) {
            is_null = true;
        } else {
            key = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dt0, kv0);
        }
        ++my_passed;
        if (is_null) {
            atomicOr(&s_has_null, 1u);
            continue;
        }
        if (key == kEmptyInlineKey) {
            atomicOr(&s_has_sent, 1u);
            continue;
        }
        uint32_t sl = static_cast<uint32_t>(SplitMix64(key)) & kSetMask;
        bool placed = false;
        for (uint32_t p = 0u; p < 16u; ++p) {
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_set[sl]);
            if (cur == key) { placed = true; break; }
            if (cur == kEmptyInlineKey) {
                const uint64_t prev = AtomicCasU64(&s_set[sl], kEmptyInlineKey, key);
                if (prev == kEmptyInlineKey) { atomicAdd(&s_unique, 1u); placed = true; break; }
                if (prev == key) { placed = true; break; }
            }
            sl = (sl + 1u) & kSetMask;
        }
        if (!placed) atomicOr(&s_sat, 1u);
    }
    if (my_passed != 0u) atomicAdd(&s_passed, my_passed);
    __syncthreads();
    if (tid == 0u) {
        d_out_stats[0] = s_unique + s_has_null + s_has_sent;
        d_out_stats[1] = s_passed;
        d_out_stats[2] = s_sat;
        d_out_stats[3] = s_fb;
    }
}

void LaunchA4TinyAluInline64Impl(
    hipStream_t stream, uint32_t igrid, const TinyAluA4Plan &h_plan, const TinyAluA4Plan *d_plan,
    const uint64_t *global_filter, const uint32_t *d_act_rows, uint64_t n, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, const AggSoaSet *d_slot_soa, uint64_t ht_cap, uint64_t max_probe,
    uint32_t *d_need_grow, uint32_t *d_overflow, uint32_t *d_need_fb) {
    uint32_t num_inline_aggs = 0u;
    uint32_t wps = 0u;
    for (uint32_t a = 0u; a < h_plan.num_aggs && a < kTinyMaxAggs; ++a) {
        if ((h_plan.inline_agg_mask & (1u << a)) != 0u) ++num_inline_aggs;
        const uint8_t op = h_plan.aggs[a].agg_op;
        wps += (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT)
                   ? 1u
                   : ((op == TENZZA_AGG_OP_SUM_I128 ||
                       (op == TENZZA_AGG_OP_AVG && h_plan.aggs[a].is_int_avg != 0u))
                          ? 4u
                          : 2u);
    }
    const bool hf = h_plan.has_filter != 0u;
    const bool hk = (h_plan.has_key_expr != 0u) || (h_plan.has_key1_expr != 0u);
    const bool ha = h_plan.inline_agg_mask != 0u;
    const bool hc = h_plan.has_compressed != 0u;
    const uint32_t num_progs =
        (hf ? 1u : 0u) + (h_plan.has_key_expr != 0u ? 1u : 0u) +
        (h_plan.has_key1_expr != 0u ? 1u : 0u) + num_inline_aggs;
    const uint32_t prog_bytes = num_progs * static_cast<uint32_t>(sizeof(TinyAluProg));
    const uint32_t static_bytes =
        (hc ? static_cast<uint32_t>(sizeof(TinyBlockCompCache) + sizeof(TinyCompColsSmem)) : 32u) +
        kTinyCombMaxSlots * static_cast<uint32_t>(sizeof(uint32_t)) + 512u;
    const uint32_t avail_pool_bytes =
        (kPreAggMaxTotalBytesTiny > static_bytes + prog_bytes)
            ? (kPreAggMaxTotalBytesTiny - static_bytes - prog_bytes)
            : 0u;
    const uint32_t max_pool_words = avail_pool_bytes / static_cast<uint32_t>(sizeof(SmemWord64));
    uint32_t comb_slots = 0u;
    if (wps > 0u) {
        if (wps * 256u <= max_pool_words) comb_slots = 256u;
        else if (wps * 128u <= max_pool_words) comb_slots = 128u;
        else if (wps * 64u <= max_pool_words) comb_slots = 64u;
        else if (wps * 32u <= max_pool_words) comb_slots = 32u;
    }
    const uint32_t pool_words = comb_slots * wps;
    const size_t dyn_smem =
        static_cast<size_t>(prog_bytes) + static_cast<size_t>(pool_words) * sizeof(SmemWord64);

    auto go = [&](auto f_t, auto k_t, auto a_t, auto c_t) {
        A4TinyAluInline64MultiAggKernel<decltype(f_t)::value, decltype(k_t)::value,
                                        decltype(a_t)::value, decltype(c_t)::value>
            <<<igrid, kBlockThreads, dyn_smem, stream>>>(
                d_plan, global_filter, d_act_rows, n, d_inline_keys, d_inline_rep, d_slot_soa,
                ht_cap, max_probe, num_inline_aggs, pool_words, d_need_grow, d_overflow, d_need_fb);
    };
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

inline bool PreAggTinyNarrowSafe(const TinyAggColMeta &am, bool narrow_rows_ok) {
    if (!narrow_rows_ok) return false;
    if (am.agg_op != TENZZA_AGG_OP_SUM_I128 &&
        !(am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) {
        return false;
    }
    return am.dtype == TENZZA_DTYPE_I8 || am.dtype == TENZZA_DTYPE_U8 ||
           am.dtype == TENZZA_DTYPE_I16 || am.dtype == TENZZA_DTYPE_U16 ||
           am.dtype == TENZZA_DTYPE_I32 || am.dtype == TENZZA_DTYPE_U32 ||
           am.dtype == TENZZA_DTYPE_BOOL;
}

inline PreAggLayout PlanPreAggLayoutTiny(const TinyAluA4Plan &hp, uint64_t num_rows,
                                         uint64_t est_ndv, uint32_t &num_inline_aggs_out) {
    num_inline_aggs_out = 0u;
    if (hp.num_aggs == 0u || hp.num_aggs > kPreAggMaxAggs) return PreAggLayout{};
    const bool narrow_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    int8_t fc = -1;
    for (uint32_t a = 0u; a < hp.num_aggs; ++a) {
        if (hp.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR && hp.aggs[a].has_filter == 0u) {
            fc = static_cast<int8_t>(a);
            break;
        }
    }
    uint8_t modes[kPreAggMaxAggs]{};
    uint32_t words[kPreAggMaxAggs]{};
    bool has_min = false;
    for (uint32_t a = 0u; a < hp.num_aggs; ++a) {
        const auto &am = hp.aggs[a];
        if ((hp.inline_agg_mask & (1u << a)) != 0u) ++num_inline_aggs_out;
        const bool non_null_unfilt =
            (am.has_filter == 0u) && (am.is_inline_expr == 0u) && (am.comp_idx == 0xFFu) &&
            (am.col_tag < 16u);
        if (PreAggTinyNarrowSafe(am, narrow_ok)) {
            modes[a] = (non_null_unfilt && fc >= 0) ? kLocalCombNarrowShareCstar
                                                    : kLocalCombNarrow2W;
            words[a] = (modes[a] == kLocalCombNarrowShareCstar) ? 1u : 2u;
        } else if (non_null_unfilt && fc >= 0 &&
                   (am.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                    (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg == 0u))) {
            modes[a] = kLocalCombF64ShareCstar;
            words[a] = 1u;
        } else {
            modes[a] = kLocalCombFull;
            words[a] = (am.agg_op == TENZZA_AGG_OP_COUNT_STAR || am.agg_op == TENZZA_AGG_OP_COUNT)
                           ? 1u
                           : ((am.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                               (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u))
                                  ? 4u
                                  : 2u);
        }
        if (am.agg_op == TENZZA_AGG_OP_MIN) has_min = true;
    }
    const uint32_t num_progs =
        (hp.has_filter != 0u ? 1u : 0u) + (hp.has_key_expr != 0u ? 1u : 0u) +
        (hp.has_key1_expr != 0u ? 1u : 0u) + num_inline_aggs_out;
    const uint32_t prog_bytes = num_progs * static_cast<uint32_t>(sizeof(TinyAluProg));
    const uint32_t static_bytes =
        (hp.has_compressed != 0u
             ? static_cast<uint32_t>(sizeof(TinyBlockCompCache) + sizeof(TinyCompColsSmem))
             : 32u) +
        512u;
    if (static_bytes >= kPreAggMaxTotalBytesTiny) return PreAggLayout{};
    const uint32_t max_dyn = kPreAggMaxTotalBytesTiny - static_bytes;
    const uint32_t extra_slots = (hp.allow_null_key != 0u) ? 2u : 1u;
    return PlanPreAggLayoutCommon(hp.num_aggs, modes, words, has_min, fc, est_ndv, extra_slots,
                                  false, prog_bytes, max_dyn);
}

// Block-local key-indexed SMEM pre-aggregator for fused TinyAlu Inline64 (G <= 1024).
template <bool kInlineFilter, bool kInlineKey, bool kInlineAgg, bool kHasComp>
__launch_bounds__(256, 2)
__global__ void TinyA4SmemPreAggKernel(
    const TinyAluA4Plan *__restrict__ d_plan, const uint64_t *__restrict__ global_filter,
    const uint32_t *__restrict__ d_row_ids_or_null, uint64_t num_rows,
    uint64_t *__restrict__ d_inline_keys, uint32_t *__restrict__ d_inline_rep,
    const AggSoaSet *__restrict__ d_slot_soa, uint64_t ht_cap, uint64_t max_probe,
    uint32_t num_reps, uint32_t smem_cap, uint32_t extra_slots, uint32_t wps,
    uint32_t num_inline_aggs, uint32_t *__restrict__ d_need_grow,
    uint32_t *__restrict__ d_overflow, uint32_t *__restrict__ d_need_fb) {
    extern __shared__ uint4 s_dyn_u4[];
    __shared__ TinyAggColMeta s_agg_m[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_ops[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_iavg[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_mode[kPreAggMaxAggs];
    __shared__ uint16_t s_agg_off[kPreAggMaxAggs];
    __shared__ uint8_t s_agg_prog_idx[kPreAggMaxAggs];
    __shared__ uint32_t s_stop;
    using CompCacheT = std::conditional_t<kHasComp, TinyBlockCompCache, TinyEmptyCompCache>;
    using CompColsT = std::conditional_t<kHasComp, TinyCompColsSmem, TinyEmptyCompCache>;
    __shared__ alignas(16) uint8_t s_comp_cache_raw[sizeof(CompCacheT)];
    __shared__ alignas(8) uint8_t s_comp_cols_raw[sizeof(CompColsT)];
    CompCacheT &s_comp_cache = *reinterpret_cast<CompCacheT *>(s_comp_cache_raw);
    CompColsT &s_comp_cols = *reinterpret_cast<CompColsT *>(s_comp_cols_raw);

    const uint32_t tid = threadIdx.x;
    const uint32_t num_aggs = d_plan->num_aggs;
    const uint32_t num_comp = d_plan->num_comp_cols;
    const bool has_k0_expr = (d_plan->has_key_expr != 0u);
    const bool has_k1_expr = (d_plan->has_key1_expr != 0u);
    const AggSoaSet &slot_soa = *d_slot_soa;

    // Partition dynamic SMEM: [TinyAluProg prefix (16B aligned)] [s_keys] [s_pool] [s_rep]
    auto *p_prog = reinterpret_cast<TinyAluProg *>(s_dyn_u4);
    TinyAluProg *s_filt = nullptr;
    TinyAluProg *s_key0 = nullptr;
    TinyAluProg *s_key1 = nullptr;
    if constexpr (kInlineFilter) {
        s_filt = p_prog++;
        CopyTinyProgToShared(&d_plan->filter_prog, *s_filt);
    }
    if constexpr (kInlineKey) {
        if (has_k0_expr) {
            s_key0 = p_prog++;
            CopyTinyProgToShared(&d_plan->key_prog, *s_key0);
        }
        if (has_k1_expr) {
            s_key1 = p_prog++;
            CopyTinyProgToShared(&d_plan->key_prog1, *s_key1);
        }
    }
    TinyAluProg *s_aggs = p_prog;
    if constexpr (kInlineAgg) {
        uint32_t slot_p = 0u;
        for (uint32_t a = 0u; a < num_aggs && a < kPreAggMaxAggs; ++a) {
            if ((d_plan->inline_agg_mask & (1u << a)) != 0u) {
                if (tid == 0u) s_agg_prog_idx[a] = static_cast<uint8_t>(slot_p);
                CopyTinyProgToShared(&d_plan->agg_progs[a], s_aggs[slot_p]);
                ++slot_p;
            } else if (tid == 0u) {
                s_agg_prog_idx[a] = 0xFFu;
            }
        }
        p_prog += num_inline_aggs;
    } else if (tid < kPreAggMaxAggs) {
        s_agg_prog_idx[tid] = 0xFFu;
    }

    const uint32_t stride_slots = smem_cap + extra_slots;
    const uint32_t total_slots = num_reps * stride_slots;
    auto *s_keys = reinterpret_cast<uint64_t *>(p_prog);
    auto *s_pool = reinterpret_cast<SmemWord64 *>(s_keys + num_reps * smem_cap);
    auto *s_rep = reinterpret_cast<uint32_t *>(s_pool + total_slots * wps);

    if (tid == 0u) s_stop = 0u;
    if (tid < num_aggs && tid < kPreAggMaxAggs) s_agg_m[tid] = d_plan->aggs[tid];
    if constexpr (kHasComp) {
        InitTinyBlockCompCache(s_comp_cache);
        CopyTinyCompColsToShared(d_plan->comp_cols, num_comp, s_comp_cols);
    }
    for (uint32_t i = tid; i < num_reps * smem_cap; i += kBlockThreads) s_keys[i] = kEmptyInlineKey;
    for (uint32_t i = tid; i < total_slots * wps; i += kBlockThreads) s_pool[i].u = 0ULL;
    for (uint32_t i = tid; i < total_slots; i += kBlockThreads) s_rep[i] = kEmptyRowId;
    __syncthreads();

    const bool narrow_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    int8_t first_cstar = -1;
    uint32_t cstar_mask = 0u;
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        if (s_agg_m[a].agg_op == TENZZA_AGG_OP_COUNT_STAR && s_agg_m[a].has_filter == 0u) {
            if (first_cstar < 0) first_cstar = static_cast<int8_t>(a);
            cstar_mask |= (1u << a);
        }
    }
    bool has_min = false;
    {
        uint32_t off = 0u;
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const auto &am = s_agg_m[a];
            const bool non_null_unfilt =
                (am.has_filter == 0u) && (am.is_inline_expr == 0u) && (am.comp_idx == 0xFFu) &&
                (am.col_tag < 16u);
            const bool n_safe =
                narrow_ok &&
                (am.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                 (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) &&
                (am.dtype == TENZZA_DTYPE_I8 || am.dtype == TENZZA_DTYPE_U8 ||
                 am.dtype == TENZZA_DTYPE_I16 || am.dtype == TENZZA_DTYPE_U16 ||
                 am.dtype == TENZZA_DTYPE_I32 || am.dtype == TENZZA_DTYPE_U32 ||
                 am.dtype == TENZZA_DTYPE_BOOL);
            uint8_t mode = kLocalCombFull;
            uint32_t w = 2u;
            if (n_safe) {
                mode = (non_null_unfilt && first_cstar >= 0) ? kLocalCombNarrowShareCstar
                                                             : kLocalCombNarrow2W;
                w = (mode == kLocalCombNarrowShareCstar) ? 1u : 2u;
            } else if (non_null_unfilt && first_cstar >= 0 &&
                       (am.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                        (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg == 0u))) {
                mode = kLocalCombF64ShareCstar;
                w = 1u;
            } else if (am.agg_op == TENZZA_AGG_OP_COUNT_STAR || am.agg_op == TENZZA_AGG_OP_COUNT) {
                w = 1u;
            } else if (am.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                       (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) {
                w = 4u;
            }
            if (tid == 0u) {
                s_agg_ops[a] = am.agg_op;
                s_agg_iavg[a] = am.is_int_avg;
                s_agg_mode[a] = mode;
                s_agg_off[a] = static_cast<uint16_t>(off);
            }
            off += w;
            if (am.agg_op == TENZZA_AGG_OP_MIN) has_min = true;
        }
    }
    __syncthreads();
    if (has_min) {
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            if (s_agg_ops[a] == TENZZA_AGG_OP_MIN) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t i = tid; i < total_slots; i += kBlockThreads) s_pool[base + i].u = ~0ULL;
            }
        }
        __syncthreads();
    }

    const uint32_t my_rep = (num_reps > 1u) ? (tid >> 6u) : 0u;
    uint64_t *my_keys = s_keys + my_rep * smem_cap;
    uint32_t *my_rep_arr = s_rep + my_rep * stride_slots;
    const uint32_t my_idx_base = my_rep * stride_slots;

    const TinyColPtr k0_ptr = d_plan->key0_ptr, k1_ptr = d_plan->key1_ptr;
    const uint8_t k0_tag = d_plan->key0_tag, k0_dt = d_plan->key0_dtype;
    const uint8_t k1_tag = d_plan->key1_tag, k1_dt = d_plan->key1_dtype;
    const uint8_t k0_cidx = d_plan->key0_comp_idx, k1_cidx = d_plan->key1_comp_idx;
    const bool is_pair32 = (d_plan->is_pair32 != 0u);
    const bool allow_null_key = (d_plan->allow_null_key != 0u);
    const uint8_t eff_dt0 = has_k0_expr ? d_plan->key_prog.output_dtype : k0_dt;
    const uint8_t eff_dt1 = has_k1_expr ? d_plan->key_prog1.output_dtype : k1_dt;
    const bool track_min_rep = IsFloatKeyDType(eff_dt0) || (is_pair32 && IsFloatKeyDType(eff_dt1));

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool has_prev = false, prev_is_null = false, prev_in_smem = false;
    bool aborted = false, local_fb = false;
    uint64_t prev_key = 0ULL, prev_cstar_run = 0ULL;
    uint32_t prev_slot = kEmptyRowId;

    const bool use_cache = (kHasComp && d_row_ids_or_null == nullptr);
    const uint16_t df_mask = kHasComp ? d_plan->delta_for_col_mask : 0u;
    uint64_t cached_fast_end = 0ULL;
    uint32_t iter = 0u;
    for (uint64_t block_row = row_begin; block_row < row_end; block_row += kBlockThreads, ++iter) {
        if ((iter & 63u) == 0u) {
            __syncthreads();
            if (tid == 0u) {
                s_stop = *reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
                         *reinterpret_cast<const volatile uint32_t *>(d_overflow) |
                         (d_need_fb ? *reinterpret_cast<const volatile uint32_t *>(d_need_fb) : 0u);
            }
            __syncthreads();
            if (s_stop != 0u) { aborted = true; break; }
        }
        const uint64_t block_end =
            (block_row + kBlockThreads < row_end) ? (block_row + kBlockThreads) : row_end;
        if (d_row_ids_or_null == nullptr && global_filter != nullptr && (block_row & 63ULL) == 0ULL) {
            const uint64_t w0 = block_row >> 6u;
            const uint64_t w_end = (block_end + 63ULL) >> 6u;
            uint64_t any_bits = 0ULL;
            for (uint64_t w = w0; w < w_end; ++w) any_bits |= global_filter[w];
            if (any_bits == 0ULL) continue;
        }
        const TinyBlockCompCache *cache_ptr = nullptr;
        const tenzza::expr::CompressedFixedColDev *comp_ptr = nullptr;
        if constexpr (kHasComp) {
            comp_ptr = s_comp_cols.cols;
            if (use_cache) {
                if (block_end > cached_fast_end) {
                    cached_fast_end = RefreshTinyBlockCompCache(
                        comp_ptr, num_comp, block_row, block_end - 1ULL, s_comp_cache, df_mask);
                }
                cache_ptr = &s_comp_cache;
            }
        }
        const uint64_t i = block_row + tid;
        if (aborted || i >= row_end) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalTinyAluProg<kHasComp>(
                *s_filt, r, comp_ptr, cache_ptr, &local_fb);
            if (local_fb) { aborted = true; continue; }
            if (fres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; continue; }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }

        uint64_t key = 0ULL;
        bool key_is_null = false;
        uint64_t kv0 = 0ULL;
        uint8_t dt0 = k0_dt;
        bool ok0 = false;
        if constexpr (kInlineKey) {
            if (has_k0_expr) {
                const auto kres0 = EvalTinyAluProg<kHasComp>(
                    *s_key0, r, comp_ptr, cache_ptr, &local_fb);
                if (local_fb) { aborted = true; continue; }
                if (kres0.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; continue; }
                ok0 = (kres0.valid != 0u);
                kv0 = kres0.val;
                dt0 = s_key0->output_dtype;
            } else {
                ok0 = TinyLoadColOrComp<kHasComp>(
                    k0_ptr.data, k0_ptr.valid, k0_tag, k0_cidx, comp_ptr, cache_ptr, r, kv0,
                    local_fb);
                if (local_fb) { aborted = true; continue; }
            }
        } else {
            ok0 = TinyLoadColOrComp<kHasComp>(
                k0_ptr.data, k0_ptr.valid, k0_tag, k0_cidx, comp_ptr, cache_ptr, r, kv0, local_fb);
            if (local_fb) { aborted = true; continue; }
        }

        if (is_pair32) {
            if (!ok0) { local_fb = true; aborted = true; continue; }
            uint64_t ek0 = 0ULL, ek1 = 0ULL, kv1 = 0ULL;
            uint8_t dt1 = k1_dt;
            bool ok1 = false;
            if (!TinyEncPair32Half(dt0, kv0, ek0)) { local_fb = true; aborted = true; continue; }
            if constexpr (kInlineKey) {
                if (has_k1_expr) {
                    const auto kres1 = EvalTinyAluProg<kHasComp>(
                        *s_key1, r, comp_ptr, cache_ptr, &local_fb);
                    if (local_fb) { aborted = true; continue; }
                    if (kres1.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; continue; }
                    ok1 = (kres1.valid != 0u);
                    kv1 = kres1.val;
                    dt1 = s_key1->output_dtype;
                } else {
                    ok1 = TinyLoadColOrComp<kHasComp>(
                        k1_ptr.data, k1_ptr.valid, k1_tag, k1_cidx, comp_ptr, cache_ptr, r, kv1,
                        local_fb);
                    if (local_fb) { aborted = true; continue; }
                }
            } else {
                ok1 = TinyLoadColOrComp<kHasComp>(
                    k1_ptr.data, k1_ptr.valid, k1_tag, k1_cidx, comp_ptr, cache_ptr, r, kv1,
                    local_fb);
                if (local_fb) { aborted = true; continue; }
            }
            if (!ok1 || !TinyEncPair32Half(dt1, kv1, ek1)) { local_fb = true; aborted = true; continue; }
            key = (ek0 << 32u) | ek1;
        } else if (!ok0) {
            key_is_null = allow_null_key;
        } else {
            key = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dt0, kv0);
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
            if (has_prev) {
                TinyFlushCstarPreAgg(cstar_mask, s_agg_off, total_slots, s_pool, slot_soa,
                                     prev_in_smem, prev_slot, prev_cstar_run);
            }
            const uint32_t ls = PreAggLookupInsertInline64Smem(
                my_keys, my_rep_arr, smem_cap, key, key_is_null, r, track_min_rep);
            if (ls != kEmptyRowId) {
                in_smem = true;
                slot = my_idx_base + ls;
            } else {
                slot = PreAggProbeGlobalInline64(d_inline_keys, d_inline_rep, ht_cap, max_probe,
                                                 key, key_is_null, r, d_need_grow, track_min_rep);
                if (slot == kEmptyRowId) { aborted = true; continue; }
                in_smem = false;
            }
            has_prev = true;
            prev_is_null = key_is_null;
            prev_key = key;
            prev_in_smem = in_smem;
            prev_slot = slot;
        }

        if (cstar_mask != 0u) ++prev_cstar_run;
        #pragma unroll 1
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            if (((cstar_mask >> a) & 1u) != 0u) continue;
            const TinyAggColMeta &am = s_agg_m[a];
            if (am.has_filter != 0u && !RowIsValid(am.filter_bits, r)) continue;
            if (am.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                if (in_smem) {
                    AtomicAddU64(&s_pool[static_cast<uint32_t>(s_agg_off[a]) * total_slots + slot].u,
                                 1ULL);
                } else {
                    AtomicAddU64(&slot_soa.ptrs[a].u64_a[slot], 1ULL);
                }
                continue;
            }
            uint64_t raw = 0ULL;
            uint8_t vdt = am.dtype;
            bool valid = false;
            if constexpr (kInlineAgg) {
                if (am.is_inline_expr != 0u) {
                    const TinyAluProg &ap = s_aggs[s_agg_prog_idx[a]];
                    const auto ares = EvalTinyAluProg<kHasComp>(
                        ap, r, comp_ptr, cache_ptr, &local_fb);
                    if (local_fb) { aborted = true; break; }
                    if (ares.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
                    valid = (ares.valid != 0u);
                    raw = ares.val;
                    vdt = ap.output_dtype;
                } else {
                    valid = TinyLoadColOrComp<kHasComp>(
                        am.data, am.valid, am.col_tag, am.comp_idx, comp_ptr, cache_ptr, r, raw,
                        local_fb);
                    if (local_fb) { aborted = true; break; }
                }
            } else {
                valid = TinyLoadColOrComp<kHasComp>(
                    am.data, am.valid, am.col_tag, am.comp_idx, comp_ptr, cache_ptr, r, raw,
                    local_fb);
                if (local_fb) { aborted = true; break; }
            }
            if (!valid) continue;

            uint64_t lo_ok = 0ULL;
            int64_t hi = 0LL;
            double dv = 0.0;
            uint64_t mm_tag = 1ULL;
            if (am.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) {
                const auto v = tenzza::expr::inlined::InlineScalarToI128(vdt, raw);
                lo_ok = v.lo;
                hi = v.hi;
            } else if (am.agg_op == TENZZA_AGG_OP_SUM_F64 || am.agg_op == TENZZA_AGG_OP_AVG) {
                dv = tenzza::expr::inlined::InlineScalarToDouble(vdt, raw);
            } else if (am.agg_op == TENZZA_AGG_OP_MIN || am.agg_op == TENZZA_AGG_OP_MAX) {
                lo_ok = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(vdt, raw);
                mm_tag = EncodeInlineScalarMinMaxTag(vdt, raw, r);
            }
            if (in_smem) {
                PreAggAccumScalarSmem(am.agg_op, am.is_int_avg, s_agg_mode[a], s_pool,
                                      static_cast<uint32_t>(s_agg_off[a]) * total_slots, slot,
                                      total_slots, lo_ok, hi, dv, mm_tag);
            } else {
                PreAggAccumScalarGlobal(am.agg_op, am.is_int_avg, slot_soa.ptrs[a], slot, lo_ok,
                                        hi, dv, mm_tag);
            }
        }
    }
    if (local_fb && d_need_fb != nullptr) atomicOr(d_need_fb, 1u);
    if (!aborted && has_prev) {
        TinyFlushCstarPreAgg(cstar_mask, s_agg_off, total_slots, s_pool, slot_soa, prev_in_smem,
                             prev_slot, prev_cstar_run);
    }
    __syncthreads();
    if ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
         *reinterpret_cast<const volatile uint32_t *>(d_overflow) |
         (d_need_fb ? *reinterpret_cast<const volatile uint32_t *>(d_need_fb) : 0u)) != 0u) {
        return;
    }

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
        PreAggMergeSlotToGlobalSoa(num_aggs, s_agg_ops, s_agg_iavg, s_agg_mode, s_agg_off,
                                   first_cstar, s_pool, idx, total_slots, slot_soa, gslot);
    }
}

inline bool TryLaunchTinyA4SmemPreAgg(
    hipStream_t stream, uint32_t igrid, const TinyAluA4Plan &h_plan, const TinyAluA4Plan *d_plan,
    const uint64_t *global_filter, const uint32_t *d_act_rows, uint64_t n, uint64_t est_ndv,
    uint64_t *d_inline_keys, uint32_t *d_inline_rep, const AggSoaSet *d_slot_soa, uint64_t ht_cap,
    uint64_t max_probe, uint32_t *d_need_grow, uint32_t *d_overflow, uint32_t *d_need_fb) {
    uint32_t num_inline_aggs = 0u;
    const PreAggLayout lay = PlanPreAggLayoutTiny(h_plan, n, est_ndv, num_inline_aggs);
    if (!lay.valid) return false;
    const bool hf = h_plan.has_filter != 0u;
    const bool hk = (h_plan.has_key_expr != 0u) || (h_plan.has_key1_expr != 0u);
    const bool ha = h_plan.inline_agg_mask != 0u;
    const bool hc = h_plan.has_compressed != 0u;
    auto go = [&](auto f_t, auto k_t, auto a_t, auto c_t) {
        TinyA4SmemPreAggKernel<decltype(f_t)::value, decltype(k_t)::value, decltype(a_t)::value,
                               decltype(c_t)::value>
            <<<igrid, kBlockThreads, lay.dyn_smem_bytes, stream>>>(
                d_plan, global_filter, d_act_rows, n, d_inline_keys, d_inline_rep, d_slot_soa,
                ht_cap, max_probe, lay.num_reps, lay.smem_cap, lay.extra_slots, lay.wps,
                num_inline_aggs, d_need_grow, d_overflow, d_need_fb);
    };
    auto disp = [&](auto c_t) {
        if (hf && hk && ha) go(std::true_type{}, std::true_type{}, std::true_type{}, c_t);
        else if (hf && hk) go(std::true_type{}, std::true_type{}, std::false_type{}, c_t);
        else if (hf && ha) go(std::true_type{}, std::false_type{}, std::true_type{}, c_t);
        else if (hf) go(std::true_type{}, std::false_type{}, std::false_type{}, c_t);
        else if (hk && ha) go(std::false_type{}, std::true_type{}, std::true_type{}, c_t);
        else if (hk) go(std::false_type{}, std::true_type{}, std::false_type{}, c_t);
        else if (ha) go(std::false_type{}, std::false_type{}, std::true_type{}, c_t);
        else go(std::false_type{}, std::false_type{}, std::false_type{}, c_t);
    };
    if (hc) disp(std::true_type{});
    else disp(std::false_type{});
    return true;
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
    const int32_t eff_k0_dt = (h_plan.has_key_expr != 0u)
                                  ? static_cast<int32_t>(h_plan.key_prog.output_dtype)
                                  : static_cast<int32_t>(h_plan.key0_dtype);
    const int32_t eff_k1_dt = (h_plan.has_key1_expr != 0u)
                                  ? static_cast<int32_t>(h_plan.key_prog1.output_dtype)
                                  : static_cast<int32_t>(h_plan.key1_dtype);
    const bool has_float_key =
        IsFloatKeyDType(eff_k0_dt) || (h_plan.is_pair32 != 0u && IsFloatKeyDType(eff_k1_dt));
    if (has_float_key && (h_plan.has_key_expr != 0u || h_plan.has_key1_expr != 0u ||
                          h_plan.has_compressed != 0u)) {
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
    BumpAlloc meta_ba(sc.d_base(), sc.d_cap());
    auto *flags = meta_ba.Alloc<uint32_t>(6u); // [0]=grow,[1]=cnt,[2]=ovf,[3]=fb,[4]=k0null,[5]=k1null
    auto *d_slot_soa_dev = meta_ba.Alloc<AggSoaSet>(1u);
    auto *d_tiny_dev = meta_ba.Alloc<TinyAluA4Plan>(1u);
    if (!flags || !d_slot_soa_dev || !d_tiny_dev) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (!StageH2DAsync(d_tiny_dev, &h_plan, sizeof(TinyAluA4Plan), stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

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
    if (n >= 262144ULL && (plan->ndv_hint == 0ULL || plan->ndv_hint > 64ULL)) {
        TinySampleInline64NdvKernel<<<1u, kBlockThreads, 0, stream>>>(
            d_tiny_dev, ctx.aggs.global_filter, ctx.d_active_rows, n, flags);
        uint32_t h_s[4] = {0u, 0u, 0u, 0u};
        if (!HipFail(hipGetLastError()) &&
            !HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(h_s), hipMemcpyDeviceToHost,
                                    stream)) &&
            !HipFail(hipStreamSynchronize(stream))) {
            std::memcpy(h_s, sc.h_meta(), sizeof(h_s));
            if (h_s[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            const uint32_t uniq = h_s[0], passed = h_s[1], sat = h_s[2];
            if (passed >= 64u && sat == 0u && uniq > 0u) {
                if (uniq <= kPreAggTier1MaxNdv && passed >= 256u) {
                    est_ndv = std::min<uint64_t>(n, static_cast<uint64_t>(uniq));
                } else if (uniq <= kPreAggMaxNdv && static_cast<uint64_t>(uniq) * 3ULL < passed) {
                    est_ndv = std::min<uint64_t>(
                        n, static_cast<uint64_t>(uniq) + (static_cast<uint64_t>(uniq) >> 2u) + 8ULL);
                } else if (uniq <= kPreAggMaxNdv && est_ndv > 65536ULL) {
                    est_ndv = 65536ULL;
                }
            }
        }
    }
    if (h_plan.has_key_expr != 0u || h_plan.has_key1_expr != 0u || h_plan.is_pair32 != 0u) {
        est_ndv = std::min<uint64_t>(est_ndv, 65536ULL);
    }
    const uint32_t extra_slots = (h_plan.allow_null_key != 0u) ? 2u : 1u;
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
    if (n >= 1000000ULL && ht_cap < 32768ULL) ht_cap = 32768ULL;
    while (ht_cap > 64ULL &&
           (ht_cap > kFusedMultiAggMaxCap ||
            static_cast<uint64_t>(EstimateAggSoaBytes(ctx.aggs, ht_cap + extra_slots, false,
                                                      true)) > kFusedMultiAggMaxSoaBytes ||
            (tracker.budget_bytes > 0ULL &&
             !tracker.CanReserve(static_cast<uint64_t>(EstimateAggSoaBytes(
                                     ctx.aggs, ht_cap + extra_slots, false, true)) +
                                 ht_cap * 12ULL + 65536ULL)))) {
        ht_cap >>= 1u;
    }
    if (ht_cap > kFusedMultiAggMaxCap) return TENZZA_AGG_ERR_UNSUPPORTED;

    DeviceBuf d_inline_keys, d_inline_rep, d_slot_soa_buf;
    StreamSyncGuard loop_guard;
    AggSoaSet slot_soa{};
    uint32_t out_groups = 0u;
    for (uint32_t attempt = 0u;; ++attempt) {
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
            HipFail(hipMemsetAsync(has_float_key ? d_inline_rep.ptr
                                                 : static_cast<void *>(d_inline_rep.As<uint32_t>() + ht_cap),
                                   0xFF,
                                   static_cast<size_t>(has_float_key ? slot_soa_slots : extra_slots) *
                                       sizeof(uint32_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 6u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
        bool launched_preagg = false;
        if (attempt == 0u && est_ndv > 0ULL && est_ndv <= kPreAggMaxNdv) {
            launched_preagg = TryLaunchTinyA4SmemPreAgg(
                stream, igrid, h_plan, d_tiny_dev, ctx.aggs.global_filter, ctx.d_active_rows, n,
                est_ndv, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), d_slot_soa_dev,
                ht_cap, max_probe, &flags[0], &flags[2], &flags[3]);
        }
        if (!launched_preagg) {
            LaunchA4TinyAluInline64Impl(stream, igrid, h_plan, d_tiny_dev, ctx.aggs.global_filter,
                                        ctx.d_active_rows, n, d_inline_keys.As<uint64_t>(),
                                        d_inline_rep.As<uint32_t>(), d_slot_soa_dev, ht_cap,
                                        max_probe, &flags[0], &flags[2], &flags[3]);
        }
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

    // Decode out_key_cols directly from compacted inline keys when no float keys need exact -0.0.
    const uint32_t kgrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    const bool decode_keys_inline = (result->out_key_cols != nullptr && !has_float_key);
    if (decode_keys_inline) {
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

    // Materialize aggregate outputs & d_rep_row_ids_out via MaterializeFinalOutputs.
    TenzzaAggResultDesc agg_res = *result;
    if (decode_keys_inline) agg_res.out_key_cols = nullptr;
    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr, false,
                                                &agg_res, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;

    if (decode_keys_inline) {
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
