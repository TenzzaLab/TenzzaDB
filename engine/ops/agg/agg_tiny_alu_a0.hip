// SPDX-License-Identifier: Apache-2.0
// A0 ungrouped fused Tiny ALU and inline-E3 block-reduction GPU kernels and host driver.
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/agg/agg_fast16_eval.hpp"
#include "ops/agg/agg_tiny_alu_device.hpp"

namespace tenzza::agg {
namespace {

template <bool kInlineFilter, bool kInlineAgg, bool kHasComp>
__launch_bounds__(256, 3)
__global__ void A0TinyAluMultiAggKernel(
    const TinyAluA0Plan *__restrict__ d_plan, const uint64_t *__restrict__ global_filter,
    const uint32_t *__restrict__ d_active_rows_or_null, uint64_t num_rows,
    GaggPartialAggState *__restrict__ block_out, uint32_t *__restrict__ d_overflow,
    uint32_t *__restrict__ d_need_fb) {
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    __shared__ TinyAggColMeta s_agg_m[kTinyMaxAggs];
    __shared__ std::conditional_t<kInlineFilter, TinyAluProg, TinyEmptyProg> s_filt;
    __shared__ std::conditional_t<kInlineAgg, TinyAluProg, TinyEmptyProg> s_agg[kInlineAgg ? kTinyMaxAggs : 1u];
    using CompCacheT = std::conditional_t<kHasComp, TinyBlockCompCache, TinyEmptyCompCache>;
    __shared__ alignas(16) uint8_t s_comp_cache_raw[sizeof(CompCacheT)];
    CompCacheT &s_comp_cache = *reinterpret_cast<CompCacheT *>(s_comp_cache_raw);

    const uint32_t tid = threadIdx.x, num_aggs = d_plan->num_aggs;
    const uint32_t num_comp = d_plan->num_comp_cols;
    if (tid < num_aggs && tid < kTinyMaxAggs) s_agg_m[tid] = d_plan->aggs[tid];
    if constexpr (kInlineFilter) CopyTinyProgToShared(&d_plan->filter_prog, s_filt);
    if constexpr (kInlineAgg) {
        for (uint32_t a = 0u; a < num_aggs && a < kTinyMaxAggs; ++a)
            if ((d_plan->inline_agg_mask & (1u << a)) != 0u) CopyTinyProgToShared(&d_plan->agg_progs[a], s_agg[a]);
    }
    if constexpr (kHasComp) InitTinyBlockCompCache(s_comp_cache);
    __syncthreads();

    uint64_t au0_0 = 0ULL, au0_1 = 0ULL, au0_2 = 0ULL, au0_3 = 0ULL;
    uint64_t au1_0 = 0ULL, au1_1 = 0ULL, au1_2 = 0ULL, au1_3 = 0ULL;
    uint64_t ac_0 = 0ULL, ac_1 = 0ULL, ac_2 = 0ULL, ac_3 = 0ULL;
    uint32_t ovf_mask = 0u;
    auto sel4 = [](uint32_t a, uint64_t v0, uint64_t v1, uint64_t v2, uint64_t v3) -> uint64_t {
        return ((a & 2u) != 0u) ? (((a & 1u) != 0u) ? v3 : v2) : (((a & 1u) != 0u) ? v1 : v0);
    };
    auto wr4 = [](uint32_t a, uint64_t v, uint64_t &v0, uint64_t &v1, uint64_t &v2, uint64_t &v3) {
        if (a == 0u) v0 = v; if (a == 1u) v1 = v; if (a == 2u) v2 = v; if (a == 3u) v3 = v;
    };

    bool aborted = false;
    bool local_fb = false;
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    if constexpr (kHasComp) {
        ComputeBlockRowChunk(num_rows, row_begin, row_end);
    }

    auto process_row = [&](uint64_t r, const TinyBlockCompCache *cache_ptr) {
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) return;
        if constexpr (kInlineFilter) {
            const auto fres = EvalTinyAluProg<kHasComp>(
                s_filt, r, kHasComp ? d_plan->comp_cols : nullptr, cache_ptr, &local_fb);
            if (local_fb) { aborted = true; return; }
            if (fres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; return; }
            if (fres.valid == 0u || fres.val == 0ULL) return;
        }
        #pragma unroll 1
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const TinyAggColMeta &am = s_agg_m[a];
            if (am.has_filter != 0u && !RowIsValid(am.filter_bits, r)) continue;
            if (am.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                wr4(a, sel4(a, au0_0, au0_1, au0_2, au0_3) + 1ULL, au0_0, au0_1, au0_2, au0_3);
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
            uint64_t u0 = sel4(a, au0_0, au0_1, au0_2, au0_3), u1 = sel4(a, au1_0, au1_1, au1_2, au1_3);
            uint64_t cc = sel4(a, ac_0, ac_1, ac_2, ac_3); uint32_t ob = (ovf_mask >> a) & 1u;
            TinyAccumCompact(am.agg_op, am.is_int_avg, vdt, raw, u0, u1, cc, ob, d_overflow);
            wr4(a, u0, au0_0, au0_1, au0_2, au0_3); wr4(a, u1, au1_0, au1_1, au1_2, au1_3);
            wr4(a, cc, ac_0, ac_1, ac_2, ac_3); if (ob != 0u) ovf_mask |= (1u << a);
        }
    };

    if constexpr (kHasComp) {
        const bool use_cache = (d_active_rows_or_null == nullptr);
        for (uint64_t block_row = row_begin; block_row < row_end; block_row += kBlockThreads) {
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
                const uint64_t r =
                    d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
                process_row(r, cache_ptr);
            }
        }
    } else {
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
             i < num_rows && !aborted; i += stride) {
            const uint64_t r =
                d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
            process_row(r, nullptr);
        }
    }
    if (local_fb && d_need_fb != nullptr) atomicOr(d_need_fb, 1u);

    #pragma unroll 1
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const TinyAggColMeta &am = s_agg_m[a];
        GaggPartialAggState st{};
        const uint64_t u0 = sel4(a, au0_0, au0_1, au0_2, au0_3), u1 = sel4(a, au1_0, au1_1, au1_2, au1_3);
        const uint64_t cc = sel4(a, ac_0, ac_1, ac_2, ac_3);
        if (am.agg_op == TENZZA_AGG_OP_COUNT_STAR || am.agg_op == TENZZA_AGG_OP_COUNT) st.u0 = u0;
        else if (am.agg_op == TENZZA_AGG_OP_SUM_I128 || (am.agg_op == TENZZA_AGG_OP_AVG && am.is_int_avg != 0u)) {
            st.u0 = u0; st.u1 = u1; st.u3 = cc;
            const uint64_t ext = (static_cast<int64_t>(u1) < 0) ? ~0ULL : 0ULL;
            st.u2 = (((ovf_mask >> a) & 1u) != 0u && am.agg_op == TENZZA_AGG_OP_SUM_I128) ? (ext ^ 1ULL) : ext;
        } else if (am.agg_op == TENZZA_AGG_OP_SUM_F64 || am.agg_op == TENZZA_AGG_OP_AVG) {
            st.d0 = tenzza::runtime::semantics::BitsToDouble(u0); st.u3 = cc;
        } else { st.u0 = u0; st.u3 = cc; }
        s_part[tid] = st; __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) TinyCombinePartial(am.agg_op, am.is_int_avg, s_part[tid], s_part[tid + s], d_overflow);
            __syncthreads();
        }
        if (tid == 0u) block_out[static_cast<size_t>(a) * gridDim.x + blockIdx.x] = s_part[0];
        __syncthreads();
    }
}

__device__ __forceinline__ void AccumulatePlainColToPartial(const GaggAggDesc &ad, uint64_t r,
                                                            GaggPartialAggState &acc,
                                                            uint32_t *d_overflow) {
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
        acc.u0 += 1ULL;
        return;
    }
    bool has_vlen = false;
    int64_t vlen = 0LL;
    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        uint32_t seg_hint = 0xFFFFFFFFu;
        vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
        if (vlen < 0LL) return;
        has_vlen = true;
    } else if (!ColRowValid(ad.val_col, r)) {
        return;
    }
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT:
        acc.u0 += 1ULL;
        break;
    case TENZZA_AGG_OP_SUM_I128: {
        const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                : LoadNumericAsI128(ad.val_col, r);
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
        const double x =
            has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, r);
        acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        acc.u3 += 1ULL;
        break;
    }
    case TENZZA_AGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128(ad.val_col, r);
            tenzza::runtime::semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
            tenzza::runtime::semantics::SignedI128 next{};
            (void)tenzza::runtime::semantics::CheckedAddI128(cur, v, next);
            acc.u0 = next.lo;
            acc.u1 = static_cast<uint64_t>(next.hi);
            acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        } else {
            const double x =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, r);
            acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        }
        acc.u3 += 1ULL;
        break;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
        if (IsRowIdMinMaxCol(ad.val_col)) {
            const uint32_t cur = static_cast<uint32_t>(acc.u0);
            if (cur == kEmptyRowId) {
                acc.u0 = r;
            } else {
                const int cmp = CompareSingleValuesNonNull(ad.val_col, r, cur);
                if (is_min ? (cmp < 0) : (cmp > 0)) acc.u0 = r;
            }
        } else {
            const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                         : EncodeTotalOrderKey64Fixed(ad.val_col, r);
            if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
            acc.u3 += 1ULL;
        }
        break;
    }
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP: {
        WelfordState wf{acc.u3, acc.d0, acc.d1};
        WelfordAdd(wf, has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, r));
        acc.u3 = wf.count;
        acc.d0 = wf.mean;
        acc.d1 = wf.m2;
        break;
    }
    default:
        break;
    }
}

template <bool kInlineFilter, bool kInlineAggExpr>
__launch_bounds__(256, 2)
__global__ void A0FusedMultiAggBlockReduceKernel(
    GaggAggSet aggs, GaggInlineAggExprSet inline_exprs, const uint32_t *d_active_rows_or_null,
    uint64_t num_rows, GaggPartialAggState *block_out, uint32_t *d_overflow) {
    constexpr uint32_t kMaxFusedA0 = 4u;
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    __shared__ std::conditional_t<kInlineFilter, FilterProgSmemFast, EmptyFilterSmemFast> s_filt;
    __shared__ std::conditional_t<kInlineAggExpr, CompactInlineProgSmem, EmptyCompactProgSmem>
        s_agg[kInlineAggExpr ? kMaxFusedA0 : 1u];
    if constexpr (kInlineFilter) {
        tenzza::expr::inlined::LoadInlineProgramToShared(inline_exprs.filter_prog, s_filt.prog,
                                                    s_filt.meta, s_filt.inputs);
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t na = aggs.num_aggs;
    uint8_t fast_filt_mode = 0u;
    if constexpr (kInlineFilter) {
        fast_filt_mode = ClassifyFastInlineProgram(s_filt.prog);
    }
    if constexpr (kInlineAggExpr) {
        for (uint32_t a = 0u; a < na && a < kMaxFusedA0; ++a) {
            if ((inline_exprs.inline_agg_mask & (1u << a)) != 0u) {
                LoadCompactInlineProgToShared(inline_exprs.agg_progs[a], s_agg[a]);
            }
        }
    }
    GaggPartialAggState acc[kMaxFusedA0];
    for (uint32_t a = 0u; a < na; ++a) acc[a] = IdentityPartial(aggs.aggs[a]);

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    bool aborted = false;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r =
            d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalInlineProgFastDispatch(fast_filt_mode, s_filt.prog, s_filt.meta,
                                                         s_filt.inputs, r);
            if (fres.overflow != 0u) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }
        for (uint32_t a = 0u; a < na; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
            if constexpr (kInlineAggExpr) {
                if ((inline_exprs.inline_agg_mask & (1u << a)) != 0u) {
                    const auto &aref = inline_exprs.agg_progs[a];
                    const auto ares = EvalCompactInlineProg(s_agg[a], aref, r);
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        aborted = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        AccumulateInlineScalarToPartial(ad, aref.output_dtype, ares.val, acc[a],
                                                        d_overflow);
                    }
                    continue;
                }
            }
            AccumulatePlainColToPartial(ad, r, acc[a], d_overflow);
        }
        if (aborted) break;
    }

    for (uint32_t a = 0u; a < na; ++a) {
        s_part[tid] = acc[a];
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) CombinePartialInPlace(aggs.aggs[a], s_part[tid], s_part[tid + s], d_overflow);
            __syncthreads();
        }
        if (tid == 0u) {
            block_out[static_cast<size_t>(a) * gridDim.x + blockIdx.x] = s_part[0];
        }
        __syncthreads();
    }
}

template <bool kInlineFilter, bool kInlineAggExpr>
__launch_bounds__(256, 2)
__global__ void A0FusedSingleAggBlockReduceKernel(
    GaggAggDesc ad, const uint64_t *global_filter, tenzza::expr::inlined::ExprInlineProgramRef fref,
    tenzza::expr::inlined::ExprInlineProgramRef aref, const uint32_t *d_active_rows_or_null,
    uint64_t num_rows, GaggPartialAggState *block_out, uint32_t *d_overflow) {
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    __shared__ std::conditional_t<kInlineFilter, FilterProgSmemFast, EmptyFilterSmemFast> s_filt;
    __shared__ std::conditional_t<kInlineAggExpr, CompactInlineProgSmem, EmptyCompactProgSmem> s_agg;
    if constexpr (kInlineFilter) {
        tenzza::expr::inlined::LoadInlineProgramToShared(fref, s_filt.prog, s_filt.meta, s_filt.inputs);
    }
    if constexpr (kInlineAggExpr) {
        LoadCompactInlineProgToShared(aref, s_agg);
    }

    const uint32_t tid = threadIdx.x;
    uint8_t fast_filt_mode = 0u;
    if constexpr (kInlineFilter) {
        fast_filt_mode = ClassifyFastInlineProgram(s_filt.prog);
    }
    GaggPartialAggState acc = IdentityPartial(ad);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r =
            d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalInlineProgFastDispatch(fast_filt_mode, s_filt.prog, s_filt.meta,
                                                         s_filt.inputs, r);
            if (fres.overflow != 0u) {
                atomicOr(d_overflow, 1u);
                break;
            }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }
        if constexpr (kInlineAggExpr) {
            if (aref.active != 0u) {
                const auto ares = EvalCompactInlineProg(s_agg, aref, r);
                if (ares.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    break;
                }
                if (ares.valid != 0u) {
                    AccumulateInlineScalarToPartial(ad, aref.output_dtype, ares.val, acc,
                                                    d_overflow);
                }
                continue;
            }
        }
        AccumulatePlainColToPartial(ad, r, acc, d_overflow);
    }

    s_part[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) CombinePartialInPlace(ad, s_part[tid], s_part[tid + s], d_overflow);
        __syncthreads();
    }
    if (tid == 0u) block_out[blockIdx.x] = s_part[0];
}

} // namespace

bool TryLaunchA0TinyAluMultiAgg(hipStream_t stream, const GaggResolvedContext &ctx,
                                const TinyAluA0Plan *h_plan, uint32_t nblocks,
                                GaggPartialAggState *d_part, uint32_t *d_overflow,
                                void *d_stage_buf, size_t stage_cap, uint32_t *d_need_fb) {
    if (!h_plan || stage_cap < sizeof(TinyAluA0Plan)) return false;
    auto *d_plan = static_cast<TinyAluA0Plan *>(d_stage_buf);
    if (!StageH2DAsync(d_plan, h_plan, sizeof(TinyAluA0Plan), stream)) return false;
    const bool hf = h_plan->has_filter != 0u, ha = h_plan->inline_agg_mask != 0u;
    const bool hc = h_plan->has_compressed != 0u;
    auto go = [&](auto f_t, auto a_t, auto c_t) {
        A0TinyAluMultiAggKernel<decltype(f_t)::value, decltype(a_t)::value, decltype(c_t)::value>
            <<<nblocks, kBlockThreads, 0, stream>>>(d_plan, ctx.aggs.global_filter,
                                                    ctx.d_active_rows, ctx.active_row_count, d_part,
                                                    d_overflow, d_need_fb);
    };
    if (hc) {
        if (hf && ha) go(std::true_type{}, std::true_type{}, std::true_type{});
        else if (hf) go(std::true_type{}, std::false_type{}, std::true_type{});
        else if (ha) go(std::false_type{}, std::true_type{}, std::true_type{});
        else go(std::false_type{}, std::false_type{}, std::true_type{});
    } else {
        if (hf && ha) go(std::true_type{}, std::true_type{}, std::false_type{});
        else if (hf) go(std::true_type{}, std::false_type{}, std::false_type{});
        else if (ha) go(std::false_type{}, std::true_type{}, std::false_type{});
        else go(std::false_type{}, std::false_type{}, std::false_type{});
    }
    return true;
}

int32_t RunA0UngroupedFused(const GaggResolvedContext &ctx, TenzzaAggResultDesc *result,
                            int32_t device_id, ScratchBudgetTracker &tracker,
                            uint8_t max_fast_mode,
                            const TinyAluA0Plan *tiny_a0_or_null) {
    if (result->capacity_groups < 1ULL) {
        result->out_num_groups = 1ULL;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }
    if (ctx.has_any_distinct) return TENZZA_AGG_ERR_UNSUPPORTED;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (IsVarcharMinMaxAgg(ad)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
    }

    DefaultStreamFence fence;
    const uint64_t eff_rows = ctx.active_row_count;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, 1ULL, /*alloc_welford=*/true);
    const uint32_t max_a0_blocks = (eff_rows >= 1000000ULL) ? 1024u : 256u;
    const uint32_t nblocks =
        (eff_rows > 0ULL)
            ? std::min<uint32_t>(max_a0_blocks, std::max<uint32_t>(1u, GridBlocksFor(eff_rows)))
            : 1u;
    const bool use_multi = (ctx.aggs.num_aggs <= 4u);
    const size_t part_slots = use_multi ? (static_cast<size_t>(nblocks) * ctx.aggs.num_aggs)
                                        : static_cast<size_t>(nblocks);
    const size_t part_bytes = AlignUp(part_slots * sizeof(GaggPartialAggState));
    const size_t fast_stage_bytes = std::max<size_t>(
        AlignUp(sizeof(GaggAggDesc) * 4u) + AlignUp(sizeof(GaggInlineAggExprSet)),
        AlignUp(sizeof(TinyAluA0Plan)));
    const size_t need_dev = soa_bytes + part_bytes + fast_stage_bytes + kScratchAlign * 4u;

    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, 1ULL, ba, stream, soa, /*alloc_welford=*/true)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    auto *d_part = ba.Alloc<GaggPartialAggState>(part_slots);
    auto *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_rep = ba.Alloc<uint32_t>(1u);
    void *d_fast_stage = ba.AllocBytes(fast_stage_bytes);
    if (!d_part || !d_flags || !d_rep || !d_fast_stage) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    uint32_t *d_overflow = &d_flags[0];
    uint32_t *d_need_fb = &d_flags[1];
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_rep, 0xFF, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (eff_rows > 0ULL) {
        const bool has_filt = ctx.has_inline_filter;
        const bool has_agg = ctx.has_inline_agg_expr;
        if (use_multi) {
            const bool launched_tiny =
                (tiny_a0_or_null != nullptr) &&
                TryLaunchA0TinyAluMultiAgg(stream, ctx, tiny_a0_or_null, nblocks, d_part,
                                           d_overflow, d_fast_stage, fast_stage_bytes, d_need_fb);
            bool launched_fast = launched_tiny;
            if (!launched_fast && max_fast_mode != 0u) {
                launched_fast = TryLaunchA0FusedMultiAggFast(stream, ctx, nblocks, d_part,
                                                             d_overflow, d_fast_stage,
                                                             fast_stage_bytes, max_fast_mode);
            }
            if (!launched_fast) {
                if (has_filt && has_agg) {
                    A0FusedMultiAggBlockReduceKernel<true, true><<<nblocks, kBlockThreads, 0, stream>>>(
                        ctx.aggs, ctx.inline_exprs, ctx.d_active_rows, eff_rows, d_part, d_overflow);
                } else if (has_filt) {
                    A0FusedMultiAggBlockReduceKernel<true, false><<<nblocks, kBlockThreads, 0, stream>>>(
                        ctx.aggs, ctx.inline_exprs, ctx.d_active_rows, eff_rows, d_part, d_overflow);
                } else {
                    A0FusedMultiAggBlockReduceKernel<false, true><<<nblocks, kBlockThreads, 0, stream>>>(
                        ctx.aggs, ctx.inline_exprs, ctx.d_active_rows, eff_rows, d_part, d_overflow);
                }
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (launched_tiny) {
                uint32_t h_fb = 0u;
                if (HipFail(hipMemcpyAsync(sc.h_meta(), d_need_fb, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&h_fb, sc.h_meta(), sizeof(uint32_t));
                if (h_fb != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (!LaunchA0FinalReduceToSoa(stream, ctx.aggs.aggs[a],
                                              d_part + static_cast<size_t>(a) * nblocks, nblocks,
                                              soa.ptrs[a], d_overflow)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        } else {
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                const bool a_inl = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
                if (has_filt && a_inl) {
                    A0FusedSingleAggBlockReduceKernel<true, true>
                        <<<nblocks, kBlockThreads, 0, stream>>>(
                            ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.inline_exprs.filter_prog,
                            ctx.inline_exprs.agg_progs[a], ctx.d_active_rows, eff_rows, d_part,
                            d_overflow);
                } else if (has_filt) {
                    A0FusedSingleAggBlockReduceKernel<true, false>
                        <<<nblocks, kBlockThreads, 0, stream>>>(
                            ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.inline_exprs.filter_prog,
                            ctx.inline_exprs.agg_progs[a], ctx.d_active_rows, eff_rows, d_part,
                            d_overflow);
                } else if (a_inl) {
                    A0FusedSingleAggBlockReduceKernel<false, true>
                        <<<nblocks, kBlockThreads, 0, stream>>>(
                            ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.inline_exprs.filter_prog,
                            ctx.inline_exprs.agg_progs[a], ctx.d_active_rows, eff_rows, d_part,
                            d_overflow);
                } else {
                    if (!LaunchA0BlockReduce(stream, nblocks, ctx.aggs.aggs[a],
                                             ctx.aggs.global_filter, ctx.d_active_rows, eff_rows,
                                             d_part, d_overflow)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                }
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                if (!LaunchA0FinalReduceToSoa(stream, ctx.aggs.aggs[a], d_part, nblocks,
                                              soa.ptrs[a], d_overflow)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, 1ULL, d_rep, soa, nullptr,
                                                /*use_welford_soa=*/true, result, tracker,
                                                d_overflow);
    if (mrc != TENZZA_AGG_OK) return mrc;
    result->executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}

} // namespace tenzza::agg
