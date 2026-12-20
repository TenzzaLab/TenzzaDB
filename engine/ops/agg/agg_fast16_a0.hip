// SPDX-License-Identifier: Apache-2.0
// Zero-ABI A0 ungrouped fused Fast16 multi-aggregate GPU kernels (6 template variants).
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/agg/agg_fast16_eval.hpp"

namespace tenzza::agg {
namespace {

template <bool kInlineFilter, bool kInlineAggExpr, bool k16Regs>
__launch_bounds__(256, 2)
__global__ void A0FusedMultiAggFastKernel(
    const GaggAggDesc *__restrict__ d_ads, uint32_t num_aggs, const uint64_t *global_filter,
    const GaggInlineAggExprSet *__restrict__ d_inline_exprs,
    const uint32_t *__restrict__ d_active_rows_or_null, uint64_t num_rows,
    GaggPartialAggState *__restrict__ block_out, uint32_t *__restrict__ d_overflow) {
    constexpr uint32_t kMaxFusedA0 = 4u;
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    __shared__ GaggAggDesc s_ad[kMaxFusedA0];
    __shared__ std::conditional_t<kInlineFilter, CompactInlineProgSmem, EmptyCompactProgSmem> s_filt;
    __shared__ std::conditional_t<kInlineAggExpr, CompactInlineProgSmem, EmptyCompactProgSmem>
        s_agg[kInlineAggExpr ? kMaxFusedA0 : 1u];

    const uint32_t tid = threadIdx.x;
    if (tid < num_aggs && tid < kMaxFusedA0) {
        s_ad[tid] = d_ads[tid];
    }
    if constexpr (kInlineFilter) {
        LoadCompactInlineProgToShared(d_inline_exprs->filter_prog, s_filt);
    }
    const uint32_t inline_agg_mask = kInlineAggExpr ? d_inline_exprs->inline_agg_mask : 0u;
    if constexpr (kInlineAggExpr) {
        for (uint32_t a = 0u; a < num_aggs && a < kMaxFusedA0; ++a) {
            if ((inline_agg_mask & (1u << a)) != 0u) {
                LoadCompactInlineProgToShared(d_inline_exprs->agg_progs[a], s_agg[a]);
            }
        }
    }
    __syncthreads();

    GaggPartialAggState acc0 = (num_aggs > 0u) ? IdentityPartial(s_ad[0]) : GaggPartialAggState{};
    GaggPartialAggState acc1 = (num_aggs > 1u) ? IdentityPartial(s_ad[1]) : GaggPartialAggState{};
    GaggPartialAggState acc2 = (num_aggs > 2u) ? IdentityPartial(s_ad[2]) : GaggPartialAggState{};
    GaggPartialAggState acc3 = (num_aggs > 3u) ? IdentityPartial(s_ad[3]) : GaggPartialAggState{};

    auto accum_one = [&](uint32_t a, GaggPartialAggState &acc, uint64_t r, bool &aborted) {
        const GaggAggDesc &ad = s_ad[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) return;
        if constexpr (kInlineAggExpr) {
            if ((inline_agg_mask & (1u << a)) != 0u) {
                const auto ares = EvalFastCompactProgSmem<k16Regs>(s_agg[a], r);
                if (ares.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    return;
                }
                if (ares.valid != 0u) {
                    AccumulateInlineScalarToPartial(ad, s_agg[a].output_dtype, ares.val, acc,
                                                    d_overflow);
                }
                return;
            }
        }
        Fast16AccumPlainColToPartial(ad, r, acc, d_overflow);
    };

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    bool aborted = false;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r =
            d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalFastCompactProgSmem<k16Regs>(s_filt, r);
            if (fres.overflow != 0u) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }
        if (num_aggs > 0u) { accum_one(0u, acc0, r, aborted); if (aborted) break; }
        if (num_aggs > 1u) { accum_one(1u, acc1, r, aborted); if (aborted) break; }
        if (num_aggs > 2u) { accum_one(2u, acc2, r, aborted); if (aborted) break; }
        if (num_aggs > 3u) { accum_one(3u, acc3, r, aborted); if (aborted) break; }
    }

    auto reduce_one = [&](uint32_t a, const GaggPartialAggState &acc) {
        s_part[tid] = acc;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) CombinePartialInPlace(s_ad[a], s_part[tid], s_part[tid + s], d_overflow);
            __syncthreads();
        }
        if (tid == 0u) block_out[static_cast<size_t>(a) * gridDim.x + blockIdx.x] = s_part[0];
        __syncthreads();
    };
    if (num_aggs > 0u) reduce_one(0u, acc0);
    if (num_aggs > 1u) reduce_one(1u, acc1);
    if (num_aggs > 2u) reduce_one(2u, acc2);
    if (num_aggs > 3u) reduce_one(3u, acc3);
}

} // namespace

bool TryLaunchA0FusedMultiAggFast(
    hipStream_t stream, const GaggResolvedContext &ctx, uint32_t nblocks,
    GaggPartialAggState *d_part, uint32_t *d_overflow, void *d_stage_buf, size_t stage_cap,
    uint8_t max_fast_mode) {
    if (max_fast_mode == 0u || ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > 4u) return false;
    if (ctx.has_inline_filter && ctx.inline_exprs.filter_prog.num_inputs > kFastCompactMaxInputs) {
        return false;
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) return false;
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (is_ia && ctx.inline_exprs.agg_progs[a].num_inputs > kFastCompactMaxInputs) return false;
        if (ad.agg_op != TENZZA_AGG_OP_COUNT_STAR && !is_ia) {
            if (ad.val_col.is_flex_varchar != 0u) return false;
            if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) return false;
        }
    }
    const size_t ads_bytes = AlignUp(sizeof(GaggAggDesc) * ctx.aggs.num_aggs);
    const size_t ie_bytes = AlignUp(sizeof(GaggInlineAggExprSet));
    if (stage_cap < ads_bytes + ie_bytes) return false;

    auto *d_ads = static_cast<GaggAggDesc *>(d_stage_buf);
    auto *d_ie = reinterpret_cast<GaggInlineAggExprSet *>(
        static_cast<uint8_t *>(d_stage_buf) + ads_bytes);
    if (!StageH2DAsync(d_ads, ctx.aggs.aggs, sizeof(GaggAggDesc) * ctx.aggs.num_aggs, stream) ||
        !StageH2DAsync(d_ie, &ctx.inline_exprs, sizeof(GaggInlineAggExprSet), stream)) {
        return false;
    }

    const bool has_filt = ctx.has_inline_filter;
    const bool has_agg = ctx.has_inline_agg_expr;
    const bool use16 = (max_fast_mode == 2u);
    auto launch = [&](auto f_tag, auto a_tag, auto r_tag) {
        A0FusedMultiAggFastKernel<decltype(f_tag)::value, decltype(a_tag)::value,
                                  decltype(r_tag)::value><<<nblocks, kBlockThreads, 0, stream>>>(
            d_ads, ctx.aggs.num_aggs, ctx.aggs.global_filter, d_ie, ctx.d_active_rows,
            ctx.active_row_count, d_part, d_overflow);
    };
    if (has_filt && has_agg) {
        if (use16) launch(std::true_type{}, std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::true_type{}, std::false_type{});
    } else if (has_filt) {
        if (use16) launch(std::true_type{}, std::false_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (use16) launch(std::false_type{}, std::true_type{}, std::true_type{});
        else launch(std::false_type{}, std::true_type{}, std::false_type{});
    }
    return true;
}

} // namespace tenzza::agg
