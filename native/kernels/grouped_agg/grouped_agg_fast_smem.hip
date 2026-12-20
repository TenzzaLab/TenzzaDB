// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Multi-Variant GPU Grouped Aggregation Engine:
//   - Public C ABI entrypoints (tqex_grouped_agg_v2_abi_version_v1 / _eval_v1)
//   - Fail-closed non-binary collation guard & optional ExprProgram resolution
//   - Shared finalizer & VARCHAR/fixed output gather
//   - Variant A0 (A0_TREE_RLE): ungrouped tree reduction
//   - Variant A1 (A1_SMEM_DIRECT): warp-replicated dense SMEM aggregation
//   - Variant A2 (A2_SMEM_SPILL): SMEM heavy-hitter + coalescing + zero-rescan spill
//   - Variant A3 (A3_COMPRESSED_PREAGG): !seg_has_null-gated RLE & LocalDict pre-agg
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "kernels/grouped_agg/grouped_agg_internal.hpp"
#include "kernels/grouped_agg/grouped_agg_fast16_inline.hpp"

namespace tqex_gagg {
namespace {

// ---------------------------------------------------------------------------
// Shared Column Gather & Output Finalization Kernels
// ---------------------------------------------------------------------------

template <typename T>
__global__ void GatherFixedByRowIdsKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                          uint64_t out_count, T *dst_data, uint64_t *dst_valid,
                                          uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_count) {
            const uint32_t r = row_ids[i];
            if (r == kEmptyRowId || !ColRowValid(src, r)) {
                dst_data[i] = T{};
            } else {
                T val = ReadFixedTyped<T>(src, r);
                if constexpr (std::is_same_v<T, float>) {
                    val = tqex_semantics::CanonicalizeF32(val);
                } else if constexpr (std::is_same_v<T, double>) {
                    val = tqex_semantics::CanonicalizeF64(val);
                }
                dst_data[i] = val;
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_count, dst_valid, d_any_null);
    }
}

__global__ void DecodeInlineKeyColKernel(GaggDeviceCol src, InlineKeyPackPlan kp, uint32_t kidx,
                                         const uint64_t *d_k0, const uint64_t *d_k1_or_null,
                                         uint64_t out_count, void *dst_data, uint64_t *dst_valid,
                                         uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_count) {
            const uint64_t key0 = d_k0[i];
            const uint64_t key1 = d_k1_or_null ? d_k1_or_null[i] : 0ULL;
            vf = DecodeInlineKeyColValue(src, kp, kidx, key0, key1, dst_data,
                                         static_cast<uint32_t>(i));
        }
        PackBlockValidBits(s_valid, vf, block_row, out_count, dst_valid, d_any_null);
    }
}

__global__ void GatherVarcharMetaKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                        uint64_t out_count, uint32_t *d_lens, uint32_t *dst_lengths,
                                        uint64_t *dst_valid, uint32_t *d_any_null,
                                        unsigned long long *d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_count) {
            const uint32_t r = row_ids[i];
            uint32_t len = 0u;
            if (r != kEmptyRowId && GetVarcharRowLenAndValid(src, r, len)) {
                vf = 1u;
                local_bytes += static_cast<uint64_t>(len);
            }
            d_lens[i] = len;
            if (dst_lengths != nullptr) dst_lengths[i] = len;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_count, dst_valid, d_any_null);
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens[out_count] = 0u;

    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
}

__global__ void GatherVarcharCopyKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                        const uint32_t *dst_offsets, const uint32_t *d_lens,
                                        uint64_t out_count, uint8_t *dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < out_count;
         i += stride) {
        const uint32_t len = d_lens[i];
        if (len == 0u) continue;
        const uint32_t r = row_ids[i];
        CopyVarcharRowBytes(src, r, dst_chars, dst_offsets[i], len);
    }
}

__global__ void SelectU32ByIdxKernel(const uint32_t *src, const uint32_t *sel, uint64_t count,
                                     uint32_t *dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        dst[i] = src[sel[i]];
    }
}

__global__ void FinalizeNonVarcharAggKernel(GaggAggDesc ad, AggSoaPtrs p,
                                            const uint32_t *d_sel_or_null, uint64_t out_groups,
                                            uint8_t use_welford_soa, void *dst_data,
                                            int32_t dst_dtype, uint64_t *dst_valid,
                                            uint32_t *d_any_null, uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            const uint32_t g = d_sel_or_null ? d_sel_or_null[i] : static_cast<uint32_t>(i);
            vf = FinalizeSingleAggToDst(ad, p, g, i, use_welford_soa, dst_data, dst_dtype,
                                        d_overflow);
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

// ---------------------------------------------------------------------------
// F1/F2 Inline E3 Filter, Key-Gather, & Fused A0 Ungrouped Kernels
// ---------------------------------------------------------------------------

struct FilterProgSmemFast {
    TqexExprProgramDesc prog;
    tqex_expr::ExprProgramMeta meta;
    tqex_expr::ExprDeviceCol inputs[tqex_expr_inline::kInlineMaxInputs];
};

struct EmptyFilterSmemFast {
    uint32_t unused;
};

__global__ void GatherInlineKeyExprByRowIdsKernel(
    tqex_expr_inline::ExprInlineProgramRef kref, const uint32_t *row_ids, uint64_t out_count,
    void *dst_data, uint64_t *dst_valid, uint32_t *d_any_null, uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ FilterProgSmemFast s_kp;
    tqex_expr_inline::LoadInlineProgramToShared(kref, s_kp.prog, s_kp.meta, s_kp.inputs);

    const uint32_t tid = threadIdx.x;
    const uint8_t fast_mode = ClassifyFastInlineProgram(s_kp.prog);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t dt = kref.output_dtype;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_count) {
            const uint32_t r = row_ids[i];
            if (r == kEmptyRowId) {
                tqex_expr::StoreScalar64ToCol(dst_data, dt, i, 0ULL);
            } else {
                const auto res =
                    EvalInlineProgFastDispatch(fast_mode, s_kp.prog, s_kp.meta, s_kp.inputs, r);
                if (res.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    tqex_expr::StoreScalar64ToCol(dst_data, dt, i, 0ULL);
                } else if (res.valid == 0u) {
                    tqex_expr::StoreScalar64ToCol(dst_data, dt, i, 0ULL);
                } else {
                    if (dt == TQEX_TCR_F32) {
                        static_cast<float *>(dst_data)[i] = tqex_semantics::CanonicalizeF32(
                            tqex_semantics::BitsToFloat(static_cast<uint32_t>(res.val)));
                    } else if (dt == TQEX_TCR_F64) {
                        static_cast<double *>(dst_data)[i] = tqex_semantics::CanonicalizeF64(
                            tqex_semantics::BitsToDouble(res.val));
                    } else {
                        tqex_expr::StoreScalar64ToCol(dst_data, dt, i, res.val);
                    }
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_count, dst_valid, d_any_null);
    }
}

__launch_bounds__(256, 2)
__global__ void EvalInlineFilterToBitmaskKernel(
    tqex_expr_inline::ExprInlineProgramRef fref, const uint64_t *existing_filter_or_null,
    uint64_t num_rows, uint64_t *dst_bitmask, uint64_t *d_pass_cnt, uint32_t *d_overflow) {
    __shared__ uint8_t s_pass[kBlockThreads];
    __shared__ uint8_t s_bytes[32u];
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ FilterProgSmemFast s_fp;
    tqex_expr_inline::LoadInlineProgramToShared(fref, s_fp.prog, s_fp.meta, s_fp.inputs);

    const uint32_t tid = threadIdx.x;
    const uint8_t fast_mode = ClassifyFastInlineProgram(s_fp.prog);
    const uint64_t num_words = NumBitmaskWords(num_rows);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_pass = 0ULL;
    bool local_ovf = false;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < num_rows; block_row += block_stride) {
        const uint64_t r = block_row + tid;
        uint8_t p = 0u;
        if (r < num_rows && !local_ovf) {
            if (existing_filter_or_null == nullptr || RowIsValid(existing_filter_or_null, r)) {
                const auto res =
                    EvalInlineProgFastDispatch(fast_mode, s_fp.prog, s_fp.meta, s_fp.inputs, r);
                if (res.overflow != 0u) {
                    local_ovf = true;
                } else if (res.valid != 0u && res.val != 0ULL) {
                    p = 1u;
                    ++local_pass;
                }
            }
        }
        s_pass[tid] = p;
        __syncthreads();
        if (tid < 32u) {
            const uint32_t base = tid << 3u;
            uint32_t bval = 0u;
            bval |= static_cast<uint32_t>(s_pass[base + 0u]);
            bval |= static_cast<uint32_t>(s_pass[base + 1u]) << 1u;
            bval |= static_cast<uint32_t>(s_pass[base + 2u]) << 2u;
            bval |= static_cast<uint32_t>(s_pass[base + 3u]) << 3u;
            bval |= static_cast<uint32_t>(s_pass[base + 4u]) << 4u;
            bval |= static_cast<uint32_t>(s_pass[base + 5u]) << 5u;
            bval |= static_cast<uint32_t>(s_pass[base + 6u]) << 6u;
            bval |= static_cast<uint32_t>(s_pass[base + 7u]) << 7u;
            s_bytes[tid] = static_cast<uint8_t>(bval);
        }
        __syncthreads();
        if (tid < 4u) {
            const uint64_t w = (block_row >> 6u) + tid;
            if (w < num_words) {
                const uint32_t b0 = tid << 3u;
                const uint64_t word =
                    static_cast<uint64_t>(s_bytes[b0 + 0u]) |
                    (static_cast<uint64_t>(s_bytes[b0 + 1u]) << 8u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 2u]) << 16u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 3u]) << 24u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 4u]) << 32u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 5u]) << 40u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 6u]) << 48u) |
                    (static_cast<uint64_t>(s_bytes[b0 + 7u]) << 56u);
                dst_bitmask[w] = word;
            }
        }
    }

    if (local_ovf) atomicOr(d_overflow, 1u);
    s_cnt[tid] = local_pass;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_pass_cnt, s_cnt[0]);
}

__global__ void BoolColToBitmaskKernel(const uint8_t *src_bool, const uint64_t *src_valid,
                                       const uint64_t *existing_filter_or_null, uint64_t num_rows,
                                       uint64_t *dst_bitmask, uint64_t *d_pass_cnt) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t num_words = NumBitmaskWords(num_rows);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t local_pass = 0ULL;

    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; w < num_words;
         w += stride) {
        const uint64_t base = w << 6u;
        const uint64_t remain = num_rows - base;
        const uint32_t lim = (remain < 64ULL) ? static_cast<uint32_t>(remain) : 64u;
        const uint64_t ext_w = existing_filter_or_null ? existing_filter_or_null[w] : ~0ULL;
        const uint64_t val_w = src_valid ? src_valid[w] : ~0ULL;
        uint64_t out_w = 0ULL;
        for (uint32_t b = 0u; b < lim; ++b) {
            if (((ext_w >> b) & 1ULL) != 0ULL && ((val_w >> b) & 1ULL) != 0ULL &&
                src_bool[base + b] != 0u) {
                out_w |= (1ULL << b);
            }
        }
        dst_bitmask[w] = out_w;
        local_pass += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(out_w)));
    }
    s_cnt[tid] = local_pass;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_pass_cnt, s_cnt[0]);
}

__device__ __forceinline__ void AccumulatePlainColToPartial(const GaggAggDesc &ad, uint64_t r,
                                                            GaggPartialAggState &acc,
                                                            uint32_t *d_overflow) {
    if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
        acc.u0 += 1ULL;
        return;
    }
    bool has_vlen = false;
    int64_t vlen = 0LL;
    if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        uint32_t seg_hint = 0xFFFFFFFFu;
        vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
        if (vlen < 0LL) return;
        has_vlen = true;
    } else if (!ColRowValid(ad.val_col, r)) {
        return;
    }
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT:
        acc.u0 += 1ULL;
        break;
    case TQEX_GAGG_OP_SUM_I128: {
        const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                : LoadNumericAsI128(ad.val_col, r);
        tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
        tqex_semantics::SignedI128 next{};
        if (!tqex_semantics::CheckedAddI128(cur, v, next)) atomicOr(d_overflow, 1u);
        acc.u0 = next.lo;
        acc.u1 = static_cast<uint64_t>(next.hi);
        acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        acc.u3 += 1ULL;
        break;
    }
    case TQEX_GAGG_OP_SUM_F64: {
        const double x =
            has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, r);
        acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        acc.u3 += 1ULL;
        break;
    }
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128(ad.val_col, r);
            tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
            tqex_semantics::SignedI128 next{};
            (void)tqex_semantics::CheckedAddI128(cur, v, next);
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
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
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
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP: {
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
        tqex_expr_inline::LoadInlineProgramToShared(inline_exprs.filter_prog, s_filt.prog,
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
    GaggAggDesc ad, const uint64_t *global_filter, tqex_expr_inline::ExprInlineProgramRef fref,
    tqex_expr_inline::ExprInlineProgramRef aref, const uint32_t *d_active_rows_or_null,
    uint64_t num_rows, GaggPartialAggState *block_out, uint32_t *d_overflow) {
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    __shared__ std::conditional_t<kInlineFilter, FilterProgSmemFast, EmptyFilterSmemFast> s_filt;
    __shared__ std::conditional_t<kInlineAggExpr, CompactInlineProgSmem, EmptyCompactProgSmem> s_agg;
    if constexpr (kInlineFilter) {
        tqex_expr_inline::LoadInlineProgramToShared(fref, s_filt.prog, s_filt.meta, s_filt.inputs);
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

// ---------------------------------------------------------------------------
// Variant A0: Ungrouped 2-Stage Parallel Tree Reduction & Vectorized Fast Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t NonZeroByteMsbU32(uint32_t w) {
    return (((w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | w) & 0x80808080u;
}

__device__ __forceinline__ uint32_t CountNonZeroBytesU4(uint4 v) {
    const uint32_t m0 = NonZeroByteMsbU32(v.x);
    const uint32_t m1 = NonZeroByteMsbU32(v.y);
    const uint32_t m2 = NonZeroByteMsbU32(v.z);
    const uint32_t m3 = NonZeroByteMsbU32(v.w);
    return static_cast<uint32_t>(__popc(m0 | (m1 >> 1u) | (m2 >> 2u) | (m3 >> 3u)));
}

__device__ __forceinline__ uint32_t ExpandNibbleToByteMsbU32(uint32_t m4) {
    return ((m4 & 15u) * 0x10204080u) & 0x80808080u;
}

// Vectorized uint4 (128 bits/load) streaming bitmask popcount kernel for ungrouped unfiltered
// COUNT(col) / COUNT(*) on flat validity or filter bitmasks (0 spills).
__launch_bounds__(256, 6)
__global__ void FastA0CountBitmaskKernel(const uint64_t *__restrict__ bits, uint64_t num_rows,
                                         uint64_t *__restrict__ dst_count) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (bits == nullptr) {
        if (blockIdx.x == 0u && tid == 0u && num_rows != 0ULL) {
            AtomicAddU64(dst_count, num_rows);
        }
        return;
    }

    const uint64_t full_words = num_rows >> 6u;
    const uint64_t tail_bits = num_rows & 63ULL;
    uint64_t acc = 0ULL;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(bits);
    if ((addr & 7u) == 0u) {
        uint64_t w_start = 0ULL;
        if ((addr & 15u) == 8u && full_words > 0ULL) {
            if (blockIdx.x == 0u && tid == 0u) {
                acc += static_cast<uint64_t>(__popcll(StreamLoadU64(&bits[0])));
            }
            w_start = 1ULL;
        }
        const uint64_t rem_full = full_words - w_start;
        const uint64_t n_u4 = rem_full >> 1u;
        const uint4 *__restrict__ vptr = reinterpret_cast<const uint4 *>(bits + w_start);
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        uint64_t vi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
        for (; vi + stride < n_u4; vi += (stride << 1u)) {
            const uint4 v0 = StreamLoadU4(&vptr[vi]);
            const uint4 v1 = StreamLoadU4(&vptr[vi + stride]);
            acc += static_cast<uint64_t>(__popc(v0.x) + __popc(v0.y) + __popc(v0.z) +
                                         __popc(v0.w) + __popc(v1.x) + __popc(v1.y) +
                                         __popc(v1.z) + __popc(v1.w));
        }
        if (vi < n_u4) {
            const uint4 v0 = StreamLoadU4(&vptr[vi]);
            acc += static_cast<uint64_t>(__popc(v0.x) + __popc(v0.y) + __popc(v0.z) +
                                         __popc(v0.w));
        }
        if ((rem_full & 1ULL) != 0ULL && blockIdx.x == 0u && tid == 0u) {
            acc += static_cast<uint64_t>(__popcll(StreamLoadU64(&bits[full_words - 1ULL])));
        }
    } else {
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; w < full_words;
             w += stride) {
            acc += static_cast<uint64_t>(__popcll(bits[w]));
        }
    }
    if (tail_bits != 0ULL && blockIdx.x == 0u && tid == 0u) {
        const uint64_t mask = (1ULL << tail_bits) - 1ULL;
        acc += static_cast<uint64_t>(__popcll(StreamLoadU64(&bits[full_words]) & mask));
    }

    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] != 0ULL) AtomicAddU64(dst_count, s_sum[0]);
}

// Vectorized uint4 (16 bytes/load) SWAR non-zero byte counter for ungrouped unfiltered
// SUM(BOOL) (with or without valid_bits, DuckDB NULL-on-zero-count semantics) and COUNT on
// flat u8 validity arrays (0 spills).
template <bool kHasValidBits>
__launch_bounds__(256, 6)
__global__ void FastA0SumFlatBoolKernel(const uint8_t *__restrict__ data,
                                        const uint64_t *__restrict__ valid_bits, uint64_t num_rows,
                                        uint64_t *__restrict__ dst_sum_lo,
                                        uint64_t *__restrict__ dst_cnt_or_null) {
    __shared__ uint64_t s_sum[kBlockThreads];
    __shared__ uint64_t s_cnt[kHasValidBits ? kBlockThreads : 1u];
    const uint32_t tid = threadIdx.x;
    uint64_t sum_acc = 0ULL;
    uint64_t cnt_acc = 0ULL;

    if constexpr (!kHasValidBits) {
        (void)valid_bits;
        (void)cnt_acc;
        (void)s_cnt;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(data);
        uint64_t lead = (16ULL - (addr & 15ULL)) & 15ULL;
        if (lead > num_rows) lead = num_rows;
        if (blockIdx.x == 0u && tid == 0u) {
            for (uint64_t r = 0ULL; r < lead; ++r) {
                if (data[r] != 0u) ++sum_acc;
            }
            if (dst_cnt_or_null != nullptr && num_rows != 0ULL) {
                AtomicAddU64(dst_cnt_or_null, num_rows);
            }
        }
        const uint64_t rem = num_rows - lead;
        const uint64_t n_u4 = rem >> 4u;
        const uint4 *__restrict__ vptr = reinterpret_cast<const uint4 *>(data + lead);
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        uint64_t vi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
        for (; vi + stride < n_u4; vi += (stride << 1u)) {
            const uint4 v0 = StreamLoadU4(&vptr[vi]);
            const uint4 v1 = StreamLoadU4(&vptr[vi + stride]);
            sum_acc += static_cast<uint64_t>(CountNonZeroBytesU4(v0) + CountNonZeroBytesU4(v1));
        }
        if (vi < n_u4) {
            const uint4 v0 = StreamLoadU4(&vptr[vi]);
            sum_acc += static_cast<uint64_t>(CountNonZeroBytesU4(v0));
        }
        const uint64_t tail_start = lead + (n_u4 << 4u);
        if (tail_start < num_rows && blockIdx.x == 0u && tid == 0u) {
            for (uint64_t r = tail_start; r < num_rows; ++r) {
                if (data[r] != 0u) ++sum_acc;
            }
        }
    } else {
        const uint64_t n_u4 = num_rows >> 4u;
        const uint4 *__restrict__ vptr = reinterpret_cast<const uint4 *>(data);
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        for (uint64_t vi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; vi < n_u4;
             vi += stride) {
            const uint64_t vw = ReadOnlyLoadU64(&valid_bits[vi >> 2u]);
            const uint32_t vm16 = static_cast<uint32_t>((vw >> ((vi & 3ULL) << 4u)) & 0xFFFFULL);
            if (vm16 != 0u) {
                const uint4 v = StreamLoadU4(&vptr[vi]);
                cnt_acc += static_cast<uint64_t>(__popc(vm16));
                const uint32_t m0 = NonZeroByteMsbU32(v.x) & ExpandNibbleToByteMsbU32(vm16);
                const uint32_t m1 =
                    NonZeroByteMsbU32(v.y) & ExpandNibbleToByteMsbU32(vm16 >> 4u);
                const uint32_t m2 =
                    NonZeroByteMsbU32(v.z) & ExpandNibbleToByteMsbU32(vm16 >> 8u);
                const uint32_t m3 =
                    NonZeroByteMsbU32(v.w) & ExpandNibbleToByteMsbU32(vm16 >> 12u);
                sum_acc +=
                    static_cast<uint64_t>(__popc(m0 | (m1 >> 1u) | (m2 >> 2u) | (m3 >> 3u)));
            }
        }
        const uint64_t tail_start = n_u4 << 4u;
        if (tail_start < num_rows && blockIdx.x == 0u && tid == 0u) {
            for (uint64_t r = tail_start; r < num_rows; ++r) {
                if (RowIsValid(valid_bits, r)) {
                    ++cnt_acc;
                    if (data[r] != 0u) ++sum_acc;
                }
            }
        }
    }

    s_sum[tid] = sum_acc;
    if constexpr (kHasValidBits) s_cnt[tid] = cnt_acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            if constexpr (kHasValidBits) s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_sum[0] != 0ULL) AtomicAddU64(dst_sum_lo, s_sum[0]);
        if constexpr (kHasValidBits) {
            if (dst_cnt_or_null != nullptr && s_cnt[0] != 0ULL) {
                AtomicAddU64(dst_cnt_or_null, s_cnt[0]);
            }
        }
    }
}

__global__ void A0BlockReduceKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                    const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                    GaggPartialAggState *block_out, uint32_t *d_overflow) {
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    GaggPartialAggState acc = IdentityPartial(ad);

    if (IsVarcharMinMaxAgg(ad)) {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
        uint32_t best_row = kEmptyRowId;
        uint64_t best_p0 = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
        uint64_t best_p1 = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
        VNativePrefCursor vn_cur{};
        uint64_t row_begin = 0ULL;
        uint64_t row_end = 0ULL;
        ComputeBlockRowChunk(num_rows, row_begin, row_end);
        for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
            const uint64_t r =
                d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
            if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) {
                continue;
            }
            uint64_t p0 = 0ULL;
            uint64_t p1 = 0ULL;
            if (!ReadVarcharBe128PrefixWithCursor(ad.val_col, r, vn_cur, p0, p1)) continue;
            if (best_row == kEmptyRowId) {
                best_row = static_cast<uint32_t>(r);
                best_p0 = p0;
                best_p1 = p1;
            } else if (p0 != best_p0) {
                if (is_min ? (p0 < best_p0) : (p0 > best_p0)) {
                    best_row = static_cast<uint32_t>(r);
                    best_p0 = p0;
                    best_p1 = p1;
                }
            } else if (p1 != best_p1) {
                if (is_min ? (p1 < best_p1) : (p1 > best_p1)) {
                    best_row = static_cast<uint32_t>(r);
                    best_p1 = p1;
                }
            } else {
                const int cmp = CompareVarcharRows(ad.val_col, r, best_row);
                if (is_min ? (cmp < 0) : (cmp > 0)) {
                    best_row = static_cast<uint32_t>(r);
                }
            }
        }
        acc.u0 = static_cast<uint64_t>(best_row);
    } else if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        uint32_t vlen_seg_hint = 0xFFFFFFFFu;
        uint64_t row_begin = 0ULL;
        uint64_t row_end = 0ULL;
        ComputeBlockRowChunk(num_rows, row_begin, row_end);
        for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
            const uint64_t r =
                d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
            if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) {
                continue;
            }
            const int64_t vlen =
                LoadVarcharTransformedLenDevWithHint(ad.val_col, r, vlen_seg_hint);
            if (vlen < 0LL) continue;
            switch (ad.agg_op) {
            case TQEX_GAGG_OP_COUNT:
                acc.u0 += 1ULL;
                break;
            case TQEX_GAGG_OP_SUM_I128: {
                const auto v = tqex_semantics::MakeI128FromI64(vlen);
                tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
                tqex_semantics::SignedI128 next{};
                if (!tqex_semantics::CheckedAddI128(cur, v, next)) atomicOr(d_overflow, 1u);
                acc.u0 = next.lo;
                acc.u1 = static_cast<uint64_t>(next.hi);
                acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
                acc.u3 += 1ULL;
                break;
            }
            case TQEX_GAGG_OP_SUM_F64: {
                const double x = static_cast<double>(vlen);
                acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                acc.u3 += 1ULL;
                break;
            }
            case TQEX_GAGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const auto v = tqex_semantics::MakeI128FromI64(vlen);
                    tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
                    tqex_semantics::SignedI128 next{};
                    (void)tqex_semantics::CheckedAddI128(cur, v, next);
                    acc.u0 = next.lo;
                    acc.u1 = static_cast<uint64_t>(next.hi);
                    acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
                } else {
                    const double x = static_cast<double>(vlen);
                    acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                }
                acc.u3 += 1ULL;
                break;
            case TQEX_GAGG_OP_MIN:
            case TQEX_GAGG_OP_MAX: {
                const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
                const uint64_t ok = static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL;
                if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
                acc.u3 += 1ULL;
                break;
            }
            case TQEX_GAGG_OP_VAR_SAMP:
            case TQEX_GAGG_OP_VAR_POP:
            case TQEX_GAGG_OP_STDDEV_SAMP:
            case TQEX_GAGG_OP_STDDEV_POP: {
                WelfordState wf{acc.u3, acc.d0, acc.d1};
                WelfordAdd(wf, static_cast<double>(vlen));
                acc.u3 = wf.count;
                acc.d0 = wf.mean;
                acc.d1 = wf.m2;
                break;
            }
            default:
                break;
            }
        }
    } else {
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
             i += stride) {
            const uint64_t r =
                d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
            if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) {
                continue;
            }
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
                acc.u0 += 1ULL;
                continue;
            }
            if (!ColRowValid(ad.val_col, r)) continue;

            switch (ad.agg_op) {
            case TQEX_GAGG_OP_COUNT:
                acc.u0 += 1ULL;
                break;
            case TQEX_GAGG_OP_SUM_I128: {
                const auto v = LoadNumericAsI128(ad.val_col, r);
                tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
                tqex_semantics::SignedI128 next{};
                if (!tqex_semantics::CheckedAddI128(cur, v, next)) atomicOr(d_overflow, 1u);
                acc.u0 = next.lo;
                acc.u1 = static_cast<uint64_t>(next.hi);
                acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
                acc.u3 += 1ULL;
                break;
            }
            case TQEX_GAGG_OP_SUM_F64: {
                const double x = LoadNumericAsDouble(ad.val_col, r);
                acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                acc.u3 += 1ULL;
                break;
            }
            case TQEX_GAGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const auto v = LoadNumericAsI128(ad.val_col, r);
                    tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
                    tqex_semantics::SignedI128 next{};
                    (void)tqex_semantics::CheckedAddI128(cur, v, next);
                    acc.u0 = next.lo;
                    acc.u1 = static_cast<uint64_t>(next.hi);
                    acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
                } else {
                    const double x = LoadNumericAsDouble(ad.val_col, r);
                    acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                }
                acc.u3 += 1ULL;
                break;
            case TQEX_GAGG_OP_MIN:
            case TQEX_GAGG_OP_MAX: {
                const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
                if (IsRowIdMinMaxCol(ad.val_col)) {
                    const uint32_t cur = static_cast<uint32_t>(acc.u0);
                    if (cur == kEmptyRowId) {
                        acc.u0 = r;
                    } else {
                        const int cmp = CompareSingleValuesNonNull(ad.val_col, r, cur);
                        if (is_min ? (cmp < 0) : (cmp > 0)) acc.u0 = r;
                    }
                } else {
                    const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, r);
                    if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
                    acc.u3 += 1ULL;
                }
                break;
            }
            case TQEX_GAGG_OP_VAR_SAMP:
            case TQEX_GAGG_OP_VAR_POP:
            case TQEX_GAGG_OP_STDDEV_SAMP:
            case TQEX_GAGG_OP_STDDEV_POP: {
                WelfordState wf{acc.u3, acc.d0, acc.d1};
                WelfordAdd(wf, LoadNumericAsDouble(ad.val_col, r));
                acc.u3 = wf.count;
                acc.d0 = wf.mean;
                acc.d1 = wf.m2;
                break;
            }
            default:
                break;
            }
        }
    }

    s_part[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) CombinePartialInPlace(ad, s_part[tid], s_part[tid + s], d_overflow);
        __syncthreads();
    }
    if (tid == 0u) block_out[blockIdx.x] = s_part[0];
}

__global__ void A0FinalReduceToSoaKernel(GaggAggDesc ad, const GaggPartialAggState *block_in,
                                         uint32_t num_blocks, AggSoaPtrs dst,
                                         uint32_t *d_overflow) {
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    GaggPartialAggState acc = IdentityPartial(ad);
    for (uint32_t i = tid; i < num_blocks; i += kBlockThreads) {
        CombinePartialInPlace(ad, acc, block_in[i], d_overflow);
    }
    s_part[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) CombinePartialInPlace(ad, s_part[tid], s_part[tid + s], d_overflow);
        __syncthreads();
    }
    if (tid == 0u) UnpackPartialToSoaSlot(ad, s_part[0], 0ULL, dst);
}

// ---------------------------------------------------------------------------
// Variant A1 & A3-LocalDict: Domain Scan + Dense Direct-Slot SMEM Kernels
// ---------------------------------------------------------------------------

__global__ void FindIntKeyDomainKernel(GaggDeviceCol col, const uint64_t *global_filter,
                                       const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                       uint64_t *d_min_ord, uint64_t *d_max_ord,
                                       uint32_t *d_has_valid, uint32_t *d_has_null_key) {
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];
    __shared__ uint32_t s_any[kBlockThreads];
    __shared__ uint32_t s_null[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t lmin = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t lmax = 0ULL;
    uint32_t lany = 0u;
    uint32_t lnull = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (!ColRowValid(col, r)) {
            lnull = 1u;
            continue;
        }
        const uint64_t ok = EncodeTotalOrderKey64Fixed(col, r);
        if (ok < lmin) lmin = ok;
        if (ok > lmax) lmax = ok;
        lany = 1u;
    }

    s_min[tid] = lmin;
    s_max[tid] = lmax;
    s_any[tid] = lany;
    s_null[tid] = lnull;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_any[tid] |= s_any[tid + s];
            s_null[tid] |= s_null[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_any[0] != 0u) {
            AtomicMinU64(d_min_ord, s_min[0]);
            AtomicMaxU64(d_max_ord, s_max[0]);
            atomicOr(d_has_valid, 1u);
        }
        if (s_null[0] != 0u) atomicOr(d_has_null_key, 1u);
    }
}

// Warp-replicated (sub-block 32-lane slices, wave32/wave64 safe) dense SMEM slot aggregation.
__global__ void A1DenseSmemCountAndSlotKernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                              const uint32_t *d_active_rows_or_null,
                                              uint64_t num_rows, uint64_t min_ord,
                                              uint32_t domain_size, uint32_t *d_slot_rep,
                                              AggSoaSet soa) {
    // 8 replicas of 65 dense slots for primary presence + COUNT_STAR / fast path in SMEM.
    constexpr uint32_t kMaxSlots = kA1MaxDomain + 1u;
    constexpr uint32_t kReplicas = 8u;
    __shared__ uint32_t s_rep[kMaxSlots];
    __shared__ uint64_t s_cnt0[kReplicas][kMaxSlots];

    const uint32_t tid = threadIdx.x;
    const uint32_t rep_id = (tid >> 5u) & (kReplicas - 1u);
    const uint32_t num_slots = domain_size + 1u;
    const bool agg0_is_cstar = (aggs.num_aggs > 0u && aggs.aggs[0].agg_op == TQEX_GAGG_OP_COUNT_STAR &&
                                aggs.aggs[0].has_filter == 0u);

    for (uint32_t i = tid; i < num_slots; i += kBlockThreads) s_rep[i] = kEmptyRowId;
    for (uint32_t i = tid; i < kReplicas * num_slots; i += kBlockThreads) {
        s_cnt0[i / num_slots][i % num_slots] = 0ULL;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = ColRowValidFixed(key_col, r)
                                  ? static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(key_col, r) - min_ord)
                                  : domain_size;
        atomicMin(&s_rep[slot], static_cast<uint32_t>(r));
        if (agg0_is_cstar) {
            AtomicAddU64(&s_cnt0[rep_id][slot], 1ULL);
        }
        for (uint32_t a = agg0_is_cstar ? 1u : 0u; a < aggs.num_aggs; ++a) {
            AtomicAccumulateSingleAggToSoa(aggs.aggs[a], soa.ptrs[a], slot, static_cast<uint32_t>(r));
        }
    }
    __syncthreads();

    for (uint32_t s = tid; s < num_slots; s += kBlockThreads) {
        if (s_rep[s] != kEmptyRowId) atomicMin(&d_slot_rep[s], s_rep[s]);
        if (agg0_is_cstar) {
            uint64_t total = 0ULL;
            for (uint32_t k = 0u; k < kReplicas; ++k) total += s_cnt0[k][s];
            if (total != 0ULL) AtomicAddU64(&soa.ptrs[0].u64_a[s], total);
        }
    }
}

__global__ void DenseDirectSlotAggKernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                         const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                         uint64_t min_ord, uint32_t domain_size,
                                         uint32_t *d_slot_rep, AggSoaSet soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemCombSetup(aggs, s_gid, s_pool, s_agg_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const volatile uint32_t *v_slot_rep = d_slot_rep;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = ColRowValidFixed(key_col, r)
                                  ? static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(key_col, r) - min_ord)
                                  : domain_size;
        const uint32_t r32 = static_cast<uint32_t>(r);
        if (r32 < v_slot_rep[slot]) atomicMin(&d_slot_rep[slot], r32);
        (void)SmemCombAccumulateRow(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, slot, r32);
    }
    SmemCombFlushToSoa(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots);
}

__global__ void DenseVariancePass2Kernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                         const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                         uint64_t min_ord, uint32_t domain_size, AggSoaSet soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemVar2Setup(aggs, s_gid, s_pool, s_var_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = ColRowValidFixed(key_col, r)
                                  ? static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(key_col, r) - min_ord)
                                  : domain_size;
        SmemVar2AccumulateRow(aggs, soa, s_gid, s_pool, s_var_off, comb_slots, slot,
                              static_cast<uint32_t>(r));
    }
    SmemVar2FlushToSoa(aggs, soa, s_gid, s_pool, s_var_off, comb_slots);
}

__global__ void MapDenseSlotToGidKernel(GaggDeviceCol key_col, const uint64_t *global_filter,
                                        const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                        uint64_t min_ord, uint32_t domain_size,
                                        const uint32_t *d_slot_to_gid, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_gids[i] = kInvalidGroupId;
            continue;
        }
        const uint32_t slot = ColRowValidFixed(key_col, r)
                                  ? static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(key_col, r) - min_ord)
                                  : domain_size;
        d_row_gids[i] = d_slot_to_gid[slot];
    }
}

// ---------------------------------------------------------------------------
// Variant A2: SMEM Heavy-Hitter + Coalescing + Zero-Rescan Mid-Scan Spill
// ---------------------------------------------------------------------------

__device__ inline void InitPartialBlockSlot(const GaggAggSet &aggs, GaggPartialAggState *slot_aggs,
                                            uint32_t *slot_var_anchor) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        slot_aggs[a] = IdentityPartial(ad);
        slot_var_anchor[a] = kEmptyRowId;
    }
}

__device__ inline void AccumulateRowToBlockPartial(const GaggAggSet &aggs,
                                                   GaggPartialAggState *slot_aggs,
                                                   uint32_t *slot_var_anchor, uint32_t row,
                                                   uint64_t weight) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        GaggPartialAggState &st = slot_aggs[a];

        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
            AtomicAddU64(&st.u0, weight);
            continue;
        }
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
            if (vlen < 0LL) continue;
            has_vlen = true;
        } else if (!ColRowValid(ad.val_col, row)) {
            continue;
        }
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT:
            AtomicAddU64(&st.u0, weight);
            break;
        case TQEX_GAGG_OP_SUM_I128: {
            const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128(ad.val_col, row);
            AtomicAddI128Checked(&st.u0, &st.u1, &st.u2, v);
            AtomicAddU64(&st.u3, 1ULL);
            break;
        }
        case TQEX_GAGG_OP_SUM_F64:
            AtomicAddF64(&st.d0, has_vlen ? static_cast<double>(vlen)
                                          : LoadNumericAsDouble(ad.val_col, row));
            AtomicAddU64(&st.u3, 1ULL);
            break;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                        : LoadNumericAsI128(ad.val_col, row);
                AtomicAddI128Checked(&st.u0, &st.u1, &st.u2, v);
                AtomicAddU64(&st.u3, 1ULL);
            } else {
                AtomicAddF64(&st.d0, has_vlen ? static_cast<double>(vlen)
                                              : LoadNumericAsDouble(ad.val_col, row));
                AtomicAddU64(&st.u3, 1ULL);
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
            if (IsRowIdMinMaxCol(ad.val_col)) {
                auto *brow = reinterpret_cast<uint32_t *>(&st.u0);
                AtomicMinMaxRowId(brow, row, ad.val_col, is_min);
            } else {
                const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                             : EncodeTotalOrderKey64Fixed(ad.val_col, row);
                if (is_min) AtomicMinU64(&st.u0, ok);
                else AtomicMaxU64(&st.u0, ok);
                AtomicAddU64(&st.u3, 1ULL);
            }
            break;
        }
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP: {
            uint32_t arow = atomicCAS(&slot_var_anchor[a], kEmptyRowId, row);
            if (arow == kEmptyRowId) arow = row;
            const double x =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row);
            const double anchor = (arow == row) ? x : LoadNumericAsDouble(ad.val_col, arow);
            const double d = IsFiniteF64(anchor) ? (x - anchor) : (x - x);
            AtomicAddF64(&st.d0, d);
            AtomicAddF64(&st.d1, d * d);
            AtomicAddU64(&st.u3, 1ULL);
            break;
        }
        default:
            break;
        }
    }
}

__global__ void A2SmemHeavyHitterKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_active_rows_or_null, uint64_t num_rows,
    uint64_t num_tiles, uint32_t tile_rows, uint32_t *d_tile_cursor, uint32_t *d_spill_flag,
    uint8_t *d_tile_done, uint32_t *d_overflow_rows, uint32_t *d_overflow_cnt,
    GaggPartialAggState *d_block_partials, uint32_t *d_block_var_anchors,
    FlushedSmemKey *d_flushed_keys, GaggPartialAggState *d_flushed_aggs, uint32_t *d_flushed_cnt) {
    constexpr uint32_t kMaxLoad = 192u;
    constexpr uint32_t kMask = kA2SmemCap - 1u;

    __shared__ uint64_t s_entries[kA2SmemCap];
    __shared__ uint64_t s_hashes[kA2SmemCap];
    __shared__ uint64_t s_cstar[kA2SmemCap];
    __shared__ uint32_t s_distinct_cnt;
    __shared__ uint32_t s_tile_id;
    __shared__ uint32_t s_stop;
    __shared__ uint64_t s_lane_hash[kBlockThreads];
    __shared__ uint32_t s_lane_row[kBlockThreads];
    __shared__ uint32_t s_lane_slot[kBlockThreads];
    __shared__ uint8_t s_lane_active[kBlockThreads];
    __shared__ uint8_t s_lane_eq_prev[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint32_t na = aggs.num_aggs;
    const bool pure_cstar = (na == 1u && aggs.aggs[0].agg_op == TQEX_GAGG_OP_COUNT_STAR &&
                             aggs.aggs[0].has_filter == 0u);
    GaggPartialAggState *my_partials = d_block_partials +
                                       static_cast<size_t>(blockIdx.x) * kA2SmemCap * na;
    uint32_t *my_anchors = d_block_var_anchors + static_cast<size_t>(blockIdx.x) * kA2SmemCap * na;

    for (uint32_t s = tid; s < kA2SmemCap; s += kBlockThreads) {
        s_entries[s] = kEmptyEntryU64;
        s_hashes[s] = 0ULL;
        s_cstar[s] = 0ULL;
        if (!pure_cstar) {
            InitPartialBlockSlot(aggs, my_partials + static_cast<size_t>(s) * na,
                                 my_anchors + static_cast<size_t>(s) * na);
        }
    }
    if (tid == 0u) {
        s_distinct_cnt = 0u;
        s_stop = 0u;
    }
    __syncthreads();

    VNativeSegCursor seg_cur{};

    for (;;) {
        if (tid == 0u) {
            if (AtomicLoadU32(d_spill_flag) != 0u) {
                s_stop = 1u;
            } else {
                const uint32_t t = atomicAdd(d_tile_cursor, 1u);
                if (static_cast<uint64_t>(t) >= num_tiles) {
                    s_stop = 1u;
                } else {
                    s_tile_id = t;
                }
            }
        }
        __syncthreads();
        if (s_stop != 0u) break;

        const uint64_t t_start = static_cast<uint64_t>(s_tile_id) * tile_rows;
        const uint64_t t_end = (t_start + tile_rows < num_rows) ? (t_start + tile_rows) : num_rows;

        for (uint64_t base = t_start; base < t_end; base += kBlockThreads) {
            const uint64_t idx = base + tid;
            const bool in_range = (idx < t_end);
            const uint64_t r =
                in_range ? (d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[idx]) : idx)
                         : 0ULL;
            const bool active =
                in_range && (aggs.global_filter == nullptr || RowIsValid(aggs.global_filter, r));
            uint64_t h64 = 0ULL;
            if (active) h64 = FastHashKeyWithCursor(keys, r, seg_cur);

            s_lane_active[tid] = active ? 1u : 0u;
            s_lane_hash[tid] = h64;
            s_lane_row[tid] = static_cast<uint32_t>(r);
            s_lane_slot[tid] = kEmptyRowId;
            __syncthreads();

            // Wave32/wave64-safe adjacent-lane coalescing inside each 32-lane sub-block.
            bool coalesced_follower = false;
            if (active && (tid & 31u) != 0u && s_lane_active[tid - 1u] != 0u &&
                s_lane_hash[tid - 1u] == h64 &&
                FastKeyTuplesEqualWithCursor(keys, r, s_lane_row[tid - 1u], seg_cur)) {
                coalesced_follower = true;
            }
            s_lane_eq_prev[tid] = coalesced_follower ? 1u : 0u;

            uint32_t found_slot = kEmptyRowId;
            if (active && !coalesced_follower) {
                const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
                const uint64_t desired =
                    (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
                const volatile uint64_t *v_entries =
                    reinterpret_cast<const volatile uint64_t *>(s_entries);
                const volatile uint32_t *v_distinct =
                    reinterpret_cast<const volatile uint32_t *>(&s_distinct_cnt);
                for (uint32_t step = 0u; step < kA2SmemCap; ++step) {
                    const uint32_t sl = (static_cast<uint32_t>(h64) + step) & kMask;
                    uint64_t cur = v_entries[sl];
                    if (cur == kEmptyEntryU64) {
                        if (*v_distinct >= kMaxLoad) break;
                        const uint64_t prev = AtomicCasU64(&s_entries[sl], kEmptyEntryU64, desired);
                        if (prev == kEmptyEntryU64) {
                            s_hashes[sl] = h64;
                            atomicAdd(&s_distinct_cnt, 1u);
                            found_slot = sl;
                            break;
                        }
                        cur = prev;
                    }
                    const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
                    const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                    if (ctag == tag && FastKeyTuplesEqualWithCursor(keys, crow, r, seg_cur)) {
                        found_slot = sl;
                        break;
                    }
                }
                s_lane_slot[tid] = found_slot;
            }
            __syncthreads();

            // Resolve coalesced followers to their run leader's slot & coalesce pure COUNT(*).
            if (active) {
                uint32_t sl = s_lane_slot[tid];
                if (coalesced_follower) {
                    uint32_t leader = tid;
                    while ((leader & 31u) != 0u && s_lane_eq_prev[leader] != 0u) {
                        --leader;
                    }
                    sl = s_lane_slot[leader];
                }
                if (sl != kEmptyRowId) {
                    if (pure_cstar) {
                        if (!coalesced_follower) {
                            uint64_t run_w = 1ULL;
                            uint32_t nxt = tid + 1u;
                            while ((nxt & 31u) != 0u && nxt < kBlockThreads &&
                                   s_lane_eq_prev[nxt] != 0u) {
                                ++run_w;
                                ++nxt;
                            }
                            AtomicAddU64(&s_cstar[sl], run_w);
                        }
                    } else {
                        AccumulateRowToBlockPartial(aggs, my_partials + static_cast<size_t>(sl) * na,
                                                    my_anchors + static_cast<size_t>(sl) * na,
                                                    static_cast<uint32_t>(r), 1ULL);
                    }
                } else {
                    // SMEM full: append ONLY this unaggregated row to overflow buffer & flag spill.
                    const uint32_t pos = atomicAdd(d_overflow_cnt, 1u);
                    d_overflow_rows[pos] = static_cast<uint32_t>(r);
                    atomicExch(d_spill_flag, 1u);
                }
            }
            __syncthreads();
        }

        if (tid == 0u) d_tile_done[s_tile_id] = 1u;
        __syncthreads();
    }

    // Flush occupied SMEM slots once per block (converting shifted variance to exact WelfordState).
    for (uint32_t sl = tid; sl < kA2SmemCap; sl += kBlockThreads) {
        const uint64_t ent = s_entries[sl];
        if (ent == kEmptyEntryU64) continue;
        const uint32_t owner_row = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        const uint32_t out_idx = atomicAdd(d_flushed_cnt, 1u);
        d_flushed_keys[out_idx] = FlushedSmemKey{owner_row, 0u, s_hashes[sl]};
        GaggPartialAggState *src_p = my_partials + static_cast<size_t>(sl) * na;
        uint32_t *src_a = my_anchors + static_cast<size_t>(sl) * na;
        GaggPartialAggState *dst_p = d_flushed_aggs + static_cast<size_t>(out_idx) * na;
        if (pure_cstar) {
            GaggPartialAggState st{};
            st.u0 = s_cstar[sl];
            dst_p[0] = st;
            continue;
        }
        for (uint32_t a = 0u; a < na; ++a) {
            GaggPartialAggState st = src_p[a];
            if (IsVarOrStdOp(aggs.aggs[a].agg_op) && st.u3 > 0ULL) {
                const uint32_t arow = src_a[a];
                const double anchor = LoadNumericAsDouble(aggs.aggs[a].val_col, arow);
                const double n = static_cast<double>(st.u3);
                if (st.u3 == 1ULL) {
                    st.d0 = anchor;
                    st.d1 = 0.0;
                } else if (IsFiniteF64(anchor) && IsFiniteF64(st.d0) && IsFiniteF64(st.d1)) {
                    const double s1 = st.d0;
                    const double s2 = st.d1;
                    st.d0 = anchor + s1 / n;
                    double m2 = s2 - (s1 * s1) / n;
                    if (IsFiniteF64(m2) && m2 < 0.0) m2 = 0.0;
                    st.d1 = m2;
                } else {
                    st.d0 = anchor;
                    st.d1 = tqex_semantics::BitsToDouble(0x7FF8000000000000ULL);
                }
            }
            dst_p[a] = st;
        }
    }
}

// ---------------------------------------------------------------------------
// Variant A3: Strictly !seg_has_null-Gated RLE Run-Length Pre-Aggregation
// ---------------------------------------------------------------------------

__global__ void A3InsertRleRunsKernel(GaggKeySet keys, const uint32_t *d_run_lens,
                                      const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                      uint64_t *d_entries, uint64_t cap_mask,
                                      uint32_t *d_run_slots, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        if (d_run_lens[r] == 0u) {
            d_run_slots[r] = kEmptyRowId;
            continue;
        }
        const uint32_t key_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);
        const uint64_t h64 = HashKeyTuple(keys, key_row);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired =
            (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(key_row);

        uint32_t matched = kEmptyRowId;
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && KeyTuplesEqual(keys, crow, key_row)) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) atomicOr(d_need_grow, 1u);
        d_run_slots[r] = matched;
    }
}

__global__ void A3CompactSlotsKernel(const uint64_t *d_entries, uint64_t cap, uint32_t *d_slot_gid,
                                     uint32_t *d_rep_rows, uint32_t *d_num_groups) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        const uint64_t ent = d_entries[sl];
        if (ent != kEmptyEntryU64) {
            const uint32_t g = atomicAdd(d_num_groups, 1u);
            d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
    }
}

__global__ void A3RleWeightedAggKernel(GaggAggSet aggs, const uint32_t *d_run_lens,
                                       const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                       const uint32_t *d_run_slots, const uint32_t *d_slot_gid,
                                       AggSoaSet soa, uint32_t *d_overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        const uint32_t sl = d_run_slots[r];
        if (sl == kEmptyRowId) continue;
        const uint32_t w = d_run_lens[r];
        if (w == 0u) continue;
        const uint32_t gid = d_slot_gid[sl];
        const uint32_t start_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);

        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const AggSoaPtrs &p = soa.ptrs[a];
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
                AtomicAddU64(&p.u64_a[gid], static_cast<uint64_t>(w));
                continue;
            }
            const bool val_is_run_array =
                (d_run_starts_or_null == nullptr) || (ad.val_col.row_count == num_runs);
            if (val_is_run_array) {
                const uint32_t vr = static_cast<uint32_t>(r);
                if (!ColRowValid(ad.val_col, vr)) continue;
                switch (ad.agg_op) {
                case TQEX_GAGG_OP_COUNT:
                    AtomicAddU64(&p.u64_a[gid], static_cast<uint64_t>(w));
                    break;
                case TQEX_GAGG_OP_SUM_I128: {
                    const auto base = LoadNumericAsI128(ad.val_col, vr);
                    tqex_semantics::SignedI128 prod{};
                    if (!tqex_semantics::CheckedMulI128(
                            base, tqex_semantics::MakeI128FromI64(static_cast<int64_t>(w)), prod)) {
                        atomicOr(d_overflow, 1u);
                    }
                    AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], prod);
                    AtomicAddU64(&p.u64_d[gid], static_cast<uint64_t>(w));
                    break;
                }
                case TQEX_GAGG_OP_SUM_F64:
                    AtomicAddF64(&p.f64_a[gid],
                                 LoadNumericAsDouble(ad.val_col, vr) * static_cast<double>(w));
                    AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    break;
                case TQEX_GAGG_OP_AVG:
                    if (ad.is_int_avg != 0u) {
                        const auto base = LoadNumericAsI128(ad.val_col, vr);
                        tqex_semantics::SignedI128 prod{};
                        (void)tqex_semantics::CheckedMulI128(
                            base, tqex_semantics::MakeI128FromI64(static_cast<int64_t>(w)), prod);
                        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], prod);
                        AtomicAddU64(&p.u64_d[gid], static_cast<uint64_t>(w));
                    } else {
                        AtomicAddF64(&p.f64_a[gid], LoadNumericAsDouble(ad.val_col, vr) *
                                                        static_cast<double>(w));
                        AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    }
                    break;
                case TQEX_GAGG_OP_MIN:
                case TQEX_GAGG_OP_MAX: {
                    const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
                    if (IsVarcharMinMaxAgg(ad)) {
                        uint64_t p0 = 0ULL;
                        uint64_t p1 = 0ULL;
                        if (ReadVarcharBe128PrefixAndValid(ad.val_col, vr, p0, p1)) {
                            AtomicMinMaxVarcharRowId(&p.row_id[gid],
                                                     p.u64_a ? &p.u64_a[gid] : nullptr,
                                                     p.u64_b ? &p.u64_b[gid] : nullptr,
                                                     p.u64_c ? &p.u64_c[gid] : nullptr,
                                                     p.u64_d ? &p.u64_d[gid] : nullptr, vr, p0, p1,
                                                     ad.val_col, is_min);
                        }
                    } else if (IsRowIdMinMaxCol(ad.val_col)) {
                        AtomicMinMaxRowId(&p.row_id[gid], vr, ad.val_col, is_min);
                    } else {
                        const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, vr);
                        if (is_min) AtomicMinU64(&p.u64_a[gid], ok);
                        else AtomicMaxU64(&p.u64_a[gid], ok);
                        AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    }
                    break;
                }
                case TQEX_GAGG_OP_VAR_SAMP:
                case TQEX_GAGG_OP_VAR_POP:
                case TQEX_GAGG_OP_STDDEV_SAMP:
                case TQEX_GAGG_OP_STDDEV_POP:
                    AtomicAddF64(&p.f64_a[gid],
                                 LoadNumericAsDouble(ad.val_col, vr) * static_cast<double>(w));
                    AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    break;
                default:
                    break;
                }
            } else {
                for (uint32_t k = 0u; k < w; ++k) {
                    AtomicAccumulateSingleAggToSoa(ad, p, gid, start_row + k);
                }
            }
        }
    }
}

__global__ void A3RleVariancePass2Kernel(GaggAggSet aggs, const uint32_t *d_run_lens,
                                         const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                         const uint32_t *d_run_slots, const uint32_t *d_slot_gid,
                                         AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        const uint32_t sl = d_run_slots[r];
        if (sl == kEmptyRowId) continue;
        const uint32_t w = d_run_lens[r];
        if (w == 0u) continue;
        const uint32_t gid = d_slot_gid[sl];
        const uint32_t start_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);

        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (!IsVarOrStdOp(ad.agg_op)) continue;
            const AggSoaPtrs &p = soa.ptrs[a];
            const uint64_t cnt = p.u64_b[gid];
            if (cnt < 2ULL) continue;
            const double mean = p.f64_a[gid] / static_cast<double>(cnt);
            const bool compressed = !d_run_starts_or_null || ad.val_col.row_count == num_runs;
            const uint32_t count = compressed ? 1u : w;
            const double weight = compressed ? static_cast<double>(w) : 1.0;
            for (uint32_t k = 0u; k < count; ++k) {
                const uint32_t row = compressed ? static_cast<uint32_t>(r) : start_row + k;
                if (!ColRowValid(ad.val_col, row)) continue;
                const double x = LoadNumericAsDouble(ad.val_col, row);
                if (ObserveVarianceAnchor(p, gid, mean, x)) continue;
                const double d = x - mean;
                AtomicAddF64(&p.f64_b[gid], d * d * weight);
                AtomicAddF64(&p.f64_c[gid], d * weight);
            }
        }
    }
}

__global__ void SumU32ToU64Kernel(const uint32_t *src, uint64_t n, uint64_t *d_sum) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t acc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        acc += static_cast<uint64_t>(src[i]);
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] != 0ULL) AtomicAddU64(d_sum, s_sum[0]);
}

// ---------------------------------------------------------------------------
// Host Orchestrators for A0, A1, A2, A3 & Plan Resolution
// ---------------------------------------------------------------------------

int32_t MapExprStatus(int32_t erc) {
    switch (erc) {
    case TQEX_EXPR_OK: return TQEX_GAGG_OK;
    case TQEX_EXPR_OVERFLOW_OUT_OF_RANGE: return TQEX_GAGG_ERR_OVERFLOW;
    case TQEX_EXPR_ERR_NON_BINARY_COLLATION: return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
    case TQEX_EXPR_ERR_DEVICE_ALLOC: return TQEX_GAGG_ERR_DEVICE_ALLOC;
    case TQEX_EXPR_ERR_INVALID_ARG: return TQEX_GAGG_ERR_INVALID_ARG;
    case TQEX_EXPR_ERR_UNSUPPORTED: return TQEX_GAGG_ERR_UNSUPPORTED;
    default: return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
}

int32_t EvalExprColsToTempView(const TqexExprProgramDesc *prog, const TqexTcrColumnView *cols,
                               uint32_t num_cols, uint64_t rows, int32_t device_id,
                               GaggResolvedContext &ctx, ScratchBudgetTracker &tracker,
                               TqexTcrColumnView &view_out) {
    if (!prog) return TQEX_GAGG_ERR_INVALID_ARG;
    if (prog->collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
    const int32_t out_dt = static_cast<int32_t>(prog->output_dtype);

    view_out = TqexTcrColumnView{};
    view_out.row_count = rows;
    view_out.dtype = out_dt;
    view_out.storage_kind = TQEX_TCR_STORAGE_FLAT;

    DeviceBuf data_buf;
    DeviceBuf valid_buf;
    DeviceBuf off_buf;
    DeviceBuf len_buf;
    if (rows > 0ULL) {
        const size_t valid_bytes = static_cast<size_t>(NumBitmaskWords(rows)) * sizeof(uint64_t);
        if (!valid_buf.Alloc(valid_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        view_out.valid_bits = valid_buf.As<uint64_t>();
        if (out_dt == TQEX_TCR_VARCHAR) {
            if (!off_buf.Alloc(static_cast<size_t>(rows + 1ULL) * sizeof(uint32_t), &tracker) ||
                !len_buf.Alloc(static_cast<size_t>(rows) * sizeof(uint32_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            uint64_t est_bytes = rows * 32ULL;
            for (uint32_t c = 0u; c < num_cols; ++c) {
                if (cols[c].dtype == TQEX_TCR_VARCHAR && cols[c].byte_count > est_bytes) {
                    est_bytes = cols[c].byte_count;
                }
            }
            if (!data_buf.Alloc(static_cast<size_t>(est_bytes), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            view_out.data = data_buf.ptr;
            view_out.offsets = off_buf.As<uint32_t>();
            view_out.lengths = len_buf.As<uint32_t>();
            view_out.byte_count = est_bytes;
        } else {
            const size_t w = tqex_tcr::TcrDTypeByteWidth(static_cast<TqexTcrDType>(out_dt));
            if (w == 0u) return TQEX_GAGG_ERR_UNSUPPORTED;
            if (!data_buf.Alloc(static_cast<size_t>(rows) * w, &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            view_out.data = data_buf.ptr;
        }
    }

    const bool need_microtile =
        (prog->max_live_regs > TQEX_EXPR_MAX_REGISTERS) || ((prog->flags & 1u) != 0u) ||
        (out_dt == TQEX_TCR_I128);
    const int32_t erc =
        need_microtile
            ? tqex_expr_eval_microtile_v1(prog, cols, num_cols, nullptr, 0u, &view_out, device_id)
            : tqex_expr_eval_vm_v1(prog, cols, num_cols, nullptr, 0u, &view_out, device_id);
    if (erc != TQEX_EXPR_OK) return MapExprStatus(erc);

    if (data_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(data_buf));
    if (valid_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(valid_buf));
    if (off_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(off_buf));
    if (len_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(len_buf));
    return TQEX_GAGG_OK;
}

int32_t EvalExprToTempView(const TqexExprProgramDesc *prog, const TqexTcrTableDesc *table,
                           int32_t device_id, GaggResolvedContext &ctx, ScratchBudgetTracker &tracker,
                           TqexTcrColumnView &view_out) {
    return EvalExprColsToTempView(prog, table->cols, table->num_cols, table->row_count, device_id,
                                  ctx, tracker, view_out);
}

struct InlineStageItem {
    const TqexExprProgramDesc *prog = nullptr;
    tqex_expr::ExprProgramMeta meta{};
    std::vector<tqex_expr::ExprDeviceCol> inputs;
    tqex_expr_inline::ExprInlineProgramRef *dst_ref = nullptr;
};

int32_t PrepareInlineStageItem(const TqexExprProgramDesc *prog, const TqexTcrColumnView *cols,
                               uint32_t num_cols, uint64_t row_count, int32_t device_id,
                               GaggResolvedContext &ctx, tqex_expr_inline::ExprInlineProgramRef *dst,
                               std::vector<InlineStageItem> &items) {
    InlineStageItem item{};
    item.prog = prog;
    item.dst_ref = dst;
    if (!tqex_expr_inline::CanInlineEvalFixedProgram(prog, cols, num_cols, row_count, item.meta)) {
        return TQEX_GAGG_ERR_UNSUPPORTED;
    }
    item.inputs.resize(num_cols);
    for (uint32_t i = 0u; i < num_cols; ++i) {
        const int32_t rc =
            tqex_expr::ResolveDeviceCol(cols[i], row_count, device_id, ctx.pinned_store_refs,
                                        item.inputs[i]);
        if (rc != TQEX_EXPR_OK) return MapExprStatus(rc);
    }
    items.push_back(std::move(item));
    return TQEX_GAGG_OK;
}

int32_t CommitInlineStageItems(const std::vector<InlineStageItem> &items, GaggResolvedContext &ctx,
                               ScratchBudgetTracker &tracker) {
    if (items.empty()) return TQEX_GAGG_OK;
    const size_t prog_sz = AlignUp(sizeof(TqexExprProgramDesc), 64u);
    const size_t meta_sz = AlignUp(sizeof(tqex_expr::ExprProgramMeta), 64u);
    size_t total_bytes = 0u;
    std::vector<size_t> item_offs(items.size(), 0u);
    for (size_t i = 0u; i < items.size(); ++i) {
        item_offs[i] = total_bytes;
        const size_t in_sz = AlignUp(
            std::max<size_t>(1u, items[i].inputs.size()) * sizeof(tqex_expr::ExprDeviceCol), 64u);
        total_bytes += prog_sz + meta_sz + in_sz;
    }
    const size_t set_sz = AlignUp(sizeof(GaggInlineAggExprSet), 64u);
    const size_t set_off = total_bytes;
    total_bytes += set_sz;
    std::vector<uint8_t> h_blob(total_bytes, 0u);
    for (size_t i = 0u; i < items.size(); ++i) {
        uint8_t *dst = h_blob.data() + item_offs[i];
        std::memcpy(dst, items[i].prog, sizeof(TqexExprProgramDesc));
        std::memcpy(dst + prog_sz, &items[i].meta, sizeof(tqex_expr::ExprProgramMeta));
        if (!items[i].inputs.empty()) {
            std::memcpy(dst + prog_sz + meta_sz, items[i].inputs.data(),
                        items[i].inputs.size() * sizeof(tqex_expr::ExprDeviceCol));
        }
    }
    DeviceBuf stage_buf;
    if (!stage_buf.Alloc(total_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    auto *d_base = stage_buf.As<uint8_t>();
    for (size_t i = 0u; i < items.size(); ++i) {
        const uint8_t *p = d_base + item_offs[i];
        auto *ref = items[i].dst_ref;
        ref->d_prog = reinterpret_cast<const TqexExprProgramDesc *>(p);
        ref->d_meta = reinterpret_cast<const tqex_expr::ExprProgramMeta *>(p + prog_sz);
        ref->d_inputs = items[i].inputs.empty()
                            ? nullptr
                            : reinterpret_cast<const tqex_expr::ExprDeviceCol *>(p + prog_sz + meta_sz);
        ref->num_inputs = static_cast<uint32_t>(items[i].inputs.size());
        ref->active = 1u;
        ref->output_dtype = items[i].prog->output_dtype;
    }
    std::memcpy(h_blob.data() + set_off, &ctx.inline_exprs, sizeof(GaggInlineAggExprSet));
    if (!StageH2DAsync(stage_buf.ptr, h_blob.data(), total_bytes, nullptr)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    ctx.pending_default_stream_work = true;
    ctx.d_inline_exprs = reinterpret_cast<const GaggInlineAggExprSet *>(d_base + set_off);
    ctx.owned_expr_bufs.push_back(std::move(stage_buf));
    return TQEX_GAGG_OK;
}

inline void PropagateExternalOverflow(hipStream_t stream, const GaggResolvedContext &ctx) {
    if (ctx.d_external_overflow_flag != nullptr) {
        const uint32_t one = 1u;
        (void)StageH2DAsync(ctx.d_external_overflow_flag, &one, sizeof(uint32_t), stream);
    }
}

// Fast 2-kernel active-row compaction for selective global filter bitmasks (< 25% selectivity).
__global__ void CountBitmaskPopcntKernel(const uint64_t *bitmask, uint64_t num_words,
                                         uint64_t row_count, uint64_t *d_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t acc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; w < num_words;
         w += stride) {
        const uint64_t word = bitmask[w] & WordTailMask(w, num_words, row_count);
        acc += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(word)));
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] != 0ULL) AtomicAddU64(d_total, s_sum[0]);
}

__global__ void CompactBitmaskRowsKernel(const uint64_t *bitmask, uint64_t num_words,
                                         uint64_t row_count, uint32_t *d_active_rows,
                                         uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_tile_base;
    const uint32_t tid = threadIdx.x;
    uint64_t w_begin = 0ULL;
    uint64_t w_end = 0ULL;
    ComputeBlockRowChunk(num_words, w_begin, w_end);
    for (uint64_t base = w_begin; base < w_end; base += kBlockThreads) {
        const uint64_t w = base + tid;
        uint64_t word = 0ULL;
        uint32_t cnt = 0u;
        if (w < w_end) {
            word = bitmask[w] & WordTailMask(w, num_words, row_count);
            cnt = static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(word)));
        }
        s_scan[tid] = cnt;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t excl = s_scan[tid] - cnt;
        if (tid == kBlockThreads - 1u) {
            const uint32_t tile_total = s_scan[tid];
            s_tile_base = (tile_total != 0u) ? atomicAdd(d_cursor, tile_total) : 0u;
        }
        __syncthreads();
        if (word != 0ULL) {
            uint32_t out_pos = s_tile_base + excl;
            const uint32_t row_base = static_cast<uint32_t>(w << 6u);
            while (word != 0ULL) {
                const uint32_t bit =
                    static_cast<uint32_t>(__ffsll(static_cast<long long>(word)) - 1);
                d_active_rows[out_pos++] = row_base + bit;
                word &= (word - 1ULL);
            }
        }
        __syncthreads();
    }
}

struct EphemDictSegPod {
    uint32_t cur_li;
    uint32_t base;
    uint32_t end;
    uint32_t num_entries;
    uint32_t empty_code;
    uint32_t bytes_len;
    uint64_t weights_off;
    const uint32_t *idx_buf;
    const uint8_t *seg_bytes;
};

static __device__ __noinline__ void LoadEphemDictSegPodDev(
    const tqex_gpu_store_internal::VarcharNativeSegDesc *d_segs, const uint32_t *d_idx,
    const uint8_t *d_bytes, const uint32_t *d_ld_seg_ids, const uint32_t *d_ld_prefix,
    uint32_t num_ld_segs, uint32_t pos32, EphemDictSegPod *s_seg) {
    uint32_t li = 0u;
    if (s_seg->cur_li != 0xFFFFFFFFu && s_seg->cur_li + 1u < num_ld_segs &&
        pos32 >= s_seg->end && pos32 < d_ld_prefix[s_seg->cur_li + 2u]) {
        li = s_seg->cur_li + 1u;
    } else {
        uint32_t lo = 0u;
        uint32_t hi = num_ld_segs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (d_ld_prefix[mid] <= pos32) lo = mid;
            else hi = mid;
        }
        li = lo;
    }
    s_seg->cur_li = li;
    s_seg->base = d_ld_prefix[li];
    s_seg->end = d_ld_prefix[li + 1u];
    const auto &seg = d_segs[d_ld_seg_ids[li]];
    s_seg->num_entries = seg.num_entries;
    s_seg->empty_code = seg.empty_code;
    s_seg->bytes_len = seg.bytes_len;
    s_seg->weights_off = seg.weights_off;
    s_seg->idx_buf = d_idx ? (d_idx + seg.idx_off) : nullptr;
    s_seg->seg_bytes = d_bytes ? (d_bytes + seg.bytes_off) : nullptr;
}

static __device__ __noinline__ uint64_t HashLocalDictEntrySlowDev(const EphemDictSegPod *s_seg,
                                                                  uint32_t code) {
    const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
        code, s_seg->num_entries, s_seg->empty_code, s_seg->bytes_len, s_seg->idx_buf,
        s_seg->seg_bytes);
    if (sp.is_null) return 0x9E3779B97F4A7C15ULL;
    if (sp.len == 0u) return 0xBF58476D1CE4E5B9ULL;
    return tqex_tl::HashBytes64(sp.ptr, 0u, sp.len);
}

static __device__ __noinline__ uint64_t HashLocalDictEntrySlowWithClassDev(
    const EphemDictSegPod *s_seg, uint32_t code, uint32_t *sp_cls_out) {
    const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
        code, s_seg->num_entries, s_seg->empty_code, s_seg->bytes_len, s_seg->idx_buf,
        s_seg->seg_bytes);
    if (sp.is_null) {
        *sp_cls_out = 1u;
        return 0x9E3779B97F4A7C15ULL;
    }
    if (sp.len == 0u) {
        *sp_cls_out = 2u;
        return 0xBF58476D1CE4E5B9ULL;
    }
    *sp_cls_out = 0u;
    return tqex_tl::HashBytes64(sp.ptr, 0u, sp.len);
}

// Lightweight 64-bit-hash heavy-hitter lower-bound tracker for Pass 1 weighted CMS pruning.
// Exactness is always post-verified by A7CountGeThreshGroupsKernel over exact Pass 2 counts,
// eliminating global DRAM binary searches and string comparisons during the SMEM hashing pass.
struct EphemLocalDictHhCtx {
    uint64_t *d_hh_hash;
    uint32_t *d_hh_lb;
    uint32_t *d_hh_occupied;
    uint32_t hh_mask;
};

static __device__ __noinline__ void EphemLocalDictTrackHh(const EphemLocalDictHhCtx *ctx,
                                                          uint64_t fh, uint32_t fw) {
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    const uint32_t hh_mask = ctx->hh_mask;
    uint64_t *d_hh_hash = ctx->d_hh_hash;
    uint32_t *d_hh_lb = ctx->d_hh_lb;
    uint32_t *d_hh_occupied = ctx->d_hh_occupied;
    uint32_t sl = static_cast<uint32_t>(h_nz) & hh_mask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        const uint64_t cur = d_hh_hash[sl];
        if (cur == h_nz) {
            atomicAdd(&d_hh_lb[sl], fw);
            return;
        }
        if (cur == 0ULL) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_hash[sl], 0ULL, h_nz);
            if (prev == 0ULL) {
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], fw);
                return;
            }
            if (prev == h_nz) {
                atomicAdd(&d_hh_lb[sl], fw);
                return;
            }
        }
        sl = (sl + 1u) & hh_mask;
    }
}

__device__ __forceinline__ uint32_t FunnelShiftR32(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 320
    return __funnelshift_r(lo, hi, sh);
#else
    return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
#endif
}

// Branchless single-loop 32-bit funnel-shift SMEM byte-slice hash, bit-exact with
// FastHashBytes64Exact and tqex_tl::HashBytes64 (requires >= 16 B padding past off + len).
__device__ __forceinline__ uint64_t FastHashSmemBytes64Exact(const uint8_t *s_bytes, uint32_t off,
                                                             uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    const uint32_t *s32 = reinterpret_cast<const uint32_t *>(s_bytes);
    uint32_t widx = off >> 2u;
    const uint32_t sh = (off & 3u) << 3u;
    uint32_t n64 = len >> 3u;
    uint32_t cur = s32[widx];
    if (n64 > 0u) {
#pragma unroll 1
        while (n64-- > 0u) {
            const uint32_t mid = s32[widx + 1u];
            const uint32_t nxt = s32[widx + 2u];
            widx += 2u;
            const uint32_t lo32 = FunnelShiftR32(cur, mid, sh);
            const uint32_t hi32 = FunnelShiftR32(mid, nxt, sh);
            cur = nxt;
            h ^= (static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi32) << 32u));
            h *= 0x9E3779B185EBCA87ULL;
            h ^= h >> 31u;
        }
    }
    uint64_t tail = 0ULL;
    uint32_t pos = len & ~7u;
    uint32_t tsh = 0u;
    if (pos + 4u <= len) {
        const uint32_t mid = s32[widx + 1u];
        const uint32_t lo32 = FunnelShiftR32(cur, mid, sh);
        tail = static_cast<uint64_t>(lo32);
        cur = mid;
        widx += 1u;
        pos += 4u;
        tsh = 32u;
    }
    const uint32_t rem = len - pos;
    if (rem > 0u) {
        const uint32_t w = FunnelShiftR32(cur, s32[widx + 1u], sh) & ((1u << (rem << 3u)) - 1u);
        tail |= static_cast<uint64_t>(w) << tsh;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

constexpr uint32_t kEphemHashBlockThreads = 64u;

// Strictly per-query ephemeral hash table over unique LocalDict entries of a
// COL_VARCHAR_NATIVE_COMP column (11.75 KiB SMEM-tiled 2x-unrolled uint4 StreamLoadU4 loads at
// 64 threads/block = 2 warps (NVIDIA) / 1 wave64 (AMD), fitting 8 blocks/SM with MaxShared
// carveout on sm_89: ~97% active lanes on long URLs, 2-warp barrier, sliding batch advancement,
// branchless funnel-shift SMEM hash bit-exact with FastHashBytes64Exact). When kUpdateCms=true,
// fuses L2-hot weighted CMS + heavy-hitter accumulation using streaming d_dict_h64 writes.
template <bool kUpdateCms = false>
__launch_bounds__(64, 8)
__global__ void ComputeEphemeralLocalDictHashesKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *__restrict__ d_ld_seg_ids,
    const uint32_t *__restrict__ d_ld_prefix, uint32_t num_ld_segs, uint32_t total_entries,
    uint64_t *__restrict__ d_dict_h64, EphemLocalDictCmsParams cms) {
    constexpr uint32_t kSmemTileBytes = 12032u;
    alignas(16) __shared__ uint8_t s_bytes[kSmemTileBytes + 32u];
    __shared__ uint32_t s_warp_fail[kEphemHashBlockThreads / 32u];
    __shared__ EphemDictSegPod s_seg;
    __shared__ std::conditional_t<kUpdateCms, EphemLocalDictHhCtx, uint32_t> s_hh_ctx;

    uint64_t entry_begin64 = 0ULL;
    uint64_t entry_end64 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin64, entry_end64);
    uint32_t pos = static_cast<uint32_t>(entry_begin64);
    const uint32_t entry_end = static_cast<uint32_t>(entry_end64);
    const uint32_t tid = threadIdx.x;

    if (tid == 0u) {
        s_seg.cur_li = 0xFFFFFFFFu;
        s_seg.base = 0u;
        s_seg.end = 0u;
        s_seg.num_entries = 0u;
        s_seg.empty_code = 0xFFFFFFFFu;
        s_seg.bytes_len = 0u;
        s_seg.weights_off = 0ULL;
        s_seg.idx_buf = nullptr;
        s_seg.seg_bytes = nullptr;
        if constexpr (kUpdateCms) {
            s_hh_ctx.d_hh_hash = cms.d_hh_hash;
            s_hh_ctx.d_hh_lb = cms.d_hh_lb;
            s_hh_ctx.d_hh_occupied = cms.d_hh_occupied;
            s_hh_ctx.hh_mask = cms.hh_mask;
        }
    }
    __syncthreads();
    (void)s_hh_ctx;
    (void)cms;

    uint32_t reg_seg_base = 0u;
    uint32_t reg_seg_end = 0u;
    uint32_t reg_num_entries = 0u;
    uint32_t reg_empty_code = 0xFFFFFFFFu;
    uint32_t reg_bytes_len = 0u;
    const uint32_t *reg_idx_buf = nullptr;
    const uint8_t *reg_seg_bytes = nullptr;
    const uint32_t *reg_seg_weights = nullptr;
    (void)reg_seg_weights;

    while (pos < entry_end) {
        if (pos < reg_seg_base || pos >= reg_seg_end) {
            __syncthreads();
            if (tid == 0u) {
                LoadEphemDictSegPodDev(vn.d_segs, vn.d_idx, vn.d_bytes, d_ld_seg_ids, d_ld_prefix,
                                       num_ld_segs, pos, &s_seg);
            }
            __syncthreads();
            reg_seg_base = s_seg.base;
            reg_seg_end = s_seg.end;
            reg_num_entries = s_seg.num_entries;
            reg_empty_code = s_seg.empty_code;
            reg_bytes_len = s_seg.bytes_len;
            reg_idx_buf = s_seg.idx_buf;
            reg_seg_bytes = s_seg.seg_bytes;
            if constexpr (kUpdateCms) {
                reg_seg_weights = cms.d_local_weights + s_seg.weights_off;
            }
            if (reg_seg_end <= pos) break;
        }

        const uint32_t seg_limit = (entry_end < reg_seg_end) ? entry_end : reg_seg_end;
        const uint32_t rem = seg_limit - pos;
        const uint32_t batch = (rem > kEphemHashBlockThreads) ? kEphemHashBlockThreads : rem;
        const uint32_t c0 = pos - reg_seg_base;

        if (reg_idx_buf == nullptr || reg_seg_bytes == nullptr || reg_bytes_len == 0u) {
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                const uint32_t eid = pos + tid;
                if constexpr (kUpdateCms) {
                    uint32_t sp_cls = 0u;
                    const uint64_t h = HashLocalDictEntrySlowWithClassDev(&s_seg, code, &sp_cls);
                    StreamStoreU64(&d_dict_h64[eid], h);
                    const uint32_t w =
                        (code < reg_num_entries) ? StreamLoadU32(&reg_seg_weights[code]) : 0u;
                    if (w > 0u) {
                        if (sp_cls == 1u) {
                            AtomicAddU64(&cms.d_special[0], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[2], kEmptyEntryU64,
                                         static_cast<uint64_t>(eid));
                        } else if (sp_cls == 2u) {
                            AtomicAddU64(&cms.d_special[1], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[3], kEmptyEntryU64,
                                         static_cast<uint64_t>(eid));
                        } else {
                            const uint32_t i0 =
                                (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) &
                                cms.cms_mask;
                            const uint32_t est = atomicAdd(&cms.d_cms[i0], w) + w;
                            if (est >= cms.hh_thresh) {
                                EphemLocalDictTrackHh(&s_hh_ctx, h, w);
                            }
                        }
                    }
                } else {
                    d_dict_h64[eid] = HashLocalDictEntrySlowDev(&s_seg, code);
                }
            }
            pos += batch;
            continue;
        }

        if (c0 == 0u) {
            if (tid == 0u) {
                if constexpr (kUpdateCms) {
                    StreamStoreU64(&d_dict_h64[pos], 0x9E3779B97F4A7C15ULL);
                    if (reg_num_entries > 0u) {
                        const uint32_t w = StreamLoadU32(&reg_seg_weights[0]);
                        if (w > 0u) {
                            AtomicAddU64(&cms.d_special[0], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[2], kEmptyEntryU64,
                                         static_cast<uint64_t>(pos));
                        }
                    }
                } else {
                    d_dict_h64[pos] = 0x9E3779B97F4A7C15ULL;
                }
            }
            pos += 1u;
            continue;
        }

        const uint32_t off_lo = ReadOnlyLoadU32(&reg_idx_buf[c0 - 1u]);
        uint32_t prev_o = 0u;
        uint32_t next_o = 0u;
        uint32_t pre_w = 0u;
        bool fail = false;
        if (tid < batch) {
            const uint32_t code = c0 + tid;
            if (code < reg_num_entries) {
                prev_o = (tid == 0u) ? off_lo : ReadOnlyLoadU32(&reg_idx_buf[code - 1u]);
                next_o = ReadOnlyLoadU32(&reg_idx_buf[code]);
                if constexpr (kUpdateCms) {
                    pre_w = StreamLoadU32(&reg_seg_weights[code]);
                }
                const bool ok = (prev_o >= off_lo) && (next_o >= prev_o) &&
                                (next_o <= reg_bytes_len) && ((next_o - off_lo) <= kSmemTileBytes);
                fail = !ok;
            } else {
                fail = true;
            }
        }
        (void)pre_w;

#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        {
            const uint32_t fmask = __ballot_sync(0xFFFFFFFFu, fail);
            if ((tid & 31u) == 0u) {
                s_warp_fail[tid >> 5u] = fmask;
            }
        }
        __syncthreads();
        uint32_t sub_hi = batch;
#pragma unroll
        for (uint32_t w = 0u; w < (kEphemHashBlockThreads / 32u); ++w) {
            const uint32_t m = s_warp_fail[w];
            if (m != 0u) {
                sub_hi = (w << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                break;
            }
        }
#else
        if (tid == 0u) s_warp_fail[0] = batch;
        __syncthreads();
        if (fail) atomicMin(&s_warp_fail[0], tid);
        __syncthreads();
        const uint32_t sub_hi = s_warp_fail[0];
#endif

        if (sub_hi == 0u) {
            if (tid == 0u) {
                const uint32_t code = c0;
                const uint32_t eid = pos;
                if constexpr (kUpdateCms) {
                    uint32_t sp_cls = 0u;
                    const uint64_t h = HashLocalDictEntrySlowWithClassDev(&s_seg, code, &sp_cls);
                    StreamStoreU64(&d_dict_h64[eid], h);
                    const uint32_t w =
                        (code < reg_num_entries) ? StreamLoadU32(&reg_seg_weights[code]) : 0u;
                    if (w > 0u) {
                        if (sp_cls == 1u) {
                            AtomicAddU64(&cms.d_special[0], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[2], kEmptyEntryU64,
                                         static_cast<uint64_t>(eid));
                        } else if (sp_cls == 2u) {
                            AtomicAddU64(&cms.d_special[1], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[3], kEmptyEntryU64,
                                         static_cast<uint64_t>(eid));
                        } else {
                            const uint32_t i0 =
                                (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) &
                                cms.cms_mask;
                            const uint32_t est = atomicAdd(&cms.d_cms[i0], w) + w;
                            if (est >= cms.hh_thresh) {
                                EphemLocalDictTrackHh(&s_hh_ctx, h, w);
                            }
                        }
                    }
                } else {
                    d_dict_h64[eid] = HashLocalDictEntrySlowDev(&s_seg, code);
                }
            }
            __syncthreads();
            pos += 1u;
            continue;
        }

        const uint32_t off_hi = ReadOnlyLoadU32(&reg_idx_buf[c0 + sub_hi - 1u]);
        const uint32_t span_bytes = off_hi - off_lo;
        uint32_t pad = 0u;
        if (span_bytes > 0u) {
            const uint8_t *base_ptr = reg_seg_bytes + (reg_bytes_len - off_hi);
            pad = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base_ptr) & 15u);
            const uint32_t lead_raw = (16u - pad) & 15u;
            const uint32_t lead = (lead_raw < span_bytes) ? lead_raw : span_bytes;
            if (tid < lead) {
                s_bytes[pad + tid] = base_ptr[tid];
            }
            const uint32_t rem_bytes = span_bytes - lead;
            const uint32_t n16 = rem_bytes >> 4u;
            const uint4 *src16 = reinterpret_cast<const uint4 *>(base_ptr + lead);
            uint4 *dst16 = reinterpret_cast<uint4 *>(s_bytes + pad + lead);
            uint32_t wi = tid;
            for (; wi + kEphemHashBlockThreads < n16; wi += kEphemHashBlockThreads * 2u) {
                const uint4 v0 = StreamLoadU4(&src16[wi]);
                const uint4 v1 = StreamLoadU4(&src16[wi + kEphemHashBlockThreads]);
                dst16[wi] = v0;
                dst16[wi + kEphemHashBlockThreads] = v1;
            }
            if (wi < n16) {
                dst16[wi] = StreamLoadU4(&src16[wi]);
            }
            const uint32_t tail_off = lead + (n16 << 4u);
            const uint32_t tail_len = span_bytes - tail_off;
            if (tid < tail_len) {
                s_bytes[pad + tail_off + tid] = base_ptr[tail_off + tid];
            }
        }
        __syncthreads();

        if (tid < sub_hi) {
            const uint32_t code = c0 + tid;
            const uint32_t eid = pos + tid;
            uint64_t h = 0xBF58476D1CE4E5B9ULL;
            bool is_empty = true;
            if (code != reg_empty_code) {
                const uint32_t len = next_o - prev_o;
                if (len > 0u) {
                    h = FastHashSmemBytes64Exact(s_bytes, pad + (off_hi - next_o), len);
                    is_empty = false;
                }
            }
            if constexpr (kUpdateCms) {
                StreamStoreU64(&d_dict_h64[eid], h);
                const uint32_t w = pre_w;
                if (w > 0u) {
                    if (is_empty) {
                        AtomicAddU64(&cms.d_special[1], static_cast<uint64_t>(w));
                        AtomicCasU64(&cms.d_special[3], kEmptyEntryU64, static_cast<uint64_t>(eid));
                    } else {
                        const uint32_t i0 =
                            (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) &
                            cms.cms_mask;
                        const uint32_t est = atomicAdd(&cms.d_cms[i0], w) + w;
                        if (est >= cms.hh_thresh) {
                            EphemLocalDictTrackHh(&s_hh_ctx, h, w);
                        }
                    }
                }
            } else {
                d_dict_h64[eid] = h;
            }
        }
        pos += sub_hi;
    }
}

static __device__ __noinline__ uint32_t CountLocalDictEntryCharLenSlowDev(
    const EphemDictSegPod *s_seg, uint32_t code) {
    const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
        code, s_seg->num_entries, s_seg->empty_code, s_seg->bytes_len, s_seg->idx_buf,
        s_seg->seg_bytes);
    if (sp.is_null || sp.len == 0u) return 0u;
    return CountUtf8CodepointsSwar(sp.ptr, sp.len);
}

// Branchless 32-bit funnel-shift UTF-8 codepoint counter over SMEM tile (bit-exact with DuckDB
// STRLEN/LENGTH: counts bytes with (b & 0xC0) != 0x80; requires >= 16 B padding past off + len).
__device__ __forceinline__ uint32_t FastCountUtf8SmemSwar(const uint8_t *s_bytes, uint32_t off,
                                                          uint32_t len) {
    const uint32_t *s32 = reinterpret_cast<const uint32_t *>(s_bytes);
    uint32_t widx = off >> 2u;
    const uint32_t sh = (off & 3u) << 3u;
    uint32_t cont = 0u;
    uint32_t n64 = len >> 3u;
    if (n64 > 0u) {
        uint32_t cur = s32[widx];
#pragma unroll 1
        while (n64-- > 0u) {
            const uint32_t mid = s32[widx + 1u];
            const uint32_t nxt = s32[widx + 2u];
            widx += 2u;
            const uint32_t lo32 = FunnelShiftR32(cur, mid, sh);
            const uint32_t hi32 = FunnelShiftR32(mid, nxt, sh);
            cur = nxt;
            if (((lo32 | hi32) & 0x80808080u) != 0u) {
                const uint32_t m0 = lo32 & ~(lo32 << 1u) & 0x80808080u;
                const uint32_t m1 = hi32 & ~(hi32 << 1u) & 0x80808080u;
                cont += static_cast<uint32_t>(__popc(m0 | (m1 >> 1u)));
            }
        }
    }
    uint32_t pos = len & ~7u;
    if (pos + 4u <= len) {
        const uint32_t lo32 = FunnelShiftR32(s32[widx], s32[widx + 1u], sh);
        if ((lo32 & 0x80808080u) != 0u) {
            cont += static_cast<uint32_t>(__popc(lo32 & ~(lo32 << 1u) & 0x80808080u));
        }
        pos += 4u;
    }
#pragma unroll 1
    for (; pos < len; ++pos) {
        cont += ((s_bytes[off + pos] & 0xC0u) == 0x80u) ? 1u : 0u;
    }
    return len - cont;
}

template <bool kCharLen>
struct EphemDictLenSmemBytes {
    alignas(16) uint8_t buf[23552u + 32u];
};

template <>
struct EphemDictLenSmemBytes<false> {
    alignas(16) uint8_t buf[16u];
};

// Strictly per-query ephemeral LocalDict entry length table for inline STRLEN (kCharLen=true) or
// OCTET_LENGTH (kCharLen=false) aggregate value transforms.
// kCharLen=false reads idx_buf ONLY (zero seg_bytes loads); kCharLen=true uses 23 KiB SMEM-tiled
// StreamLoadU4 + FastCountUtf8SmemSwar with uniform register-checked segment reload (0 spills).
template <bool kCharLen>
__launch_bounds__(256, 5)
__global__ void ComputeEphemeralLocalDictLensKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *__restrict__ d_ld_seg_ids,
    const uint32_t *__restrict__ d_ld_prefix, uint32_t num_ld_segs, uint32_t total_entries,
    uint32_t *__restrict__ d_dict_len) {
    constexpr uint32_t kSmemTileBytes = 23552u;
    __shared__ EphemDictLenSmemBytes<kCharLen> s_bytes;
    __shared__ uint32_t s_off[kBlockThreads + 1u];
    __shared__ uint32_t s_warp_fail[kBlockThreads / 32u];
    __shared__ EphemDictSegPod s_seg;

    uint64_t entry_begin64 = 0ULL;
    uint64_t entry_end64 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin64, entry_end64);
    uint32_t pos = static_cast<uint32_t>(entry_begin64);
    const uint32_t entry_end = static_cast<uint32_t>(entry_end64);
    const uint32_t tid = threadIdx.x;

    if (tid == 0u) {
        s_seg.cur_li = 0xFFFFFFFFu;
        s_seg.base = 0u;
        s_seg.end = 0u;
        s_seg.num_entries = 0u;
        s_seg.empty_code = 0xFFFFFFFFu;
        s_seg.bytes_len = 0u;
        s_seg.weights_off = 0ULL;
        s_seg.idx_buf = nullptr;
        s_seg.seg_bytes = nullptr;
    }
    __syncthreads();

    uint32_t reg_seg_base = 0u;
    uint32_t reg_seg_end = 0u;
    while (pos < entry_end) {
        if (pos < reg_seg_base || pos >= reg_seg_end) {
            __syncthreads();
            if (tid == 0u) {
                LoadEphemDictSegPodDev(vn.d_segs, vn.d_idx, vn.d_bytes, d_ld_seg_ids, d_ld_prefix,
                                       num_ld_segs, pos, &s_seg);
            }
            __syncthreads();
            reg_seg_base = s_seg.base;
            reg_seg_end = s_seg.end;
            if (reg_seg_end <= pos) break;
        }

        const uint32_t seg_limit = (entry_end < reg_seg_end) ? entry_end : reg_seg_end;
        const uint32_t rem = seg_limit - pos;
        const uint32_t batch = (rem > kBlockThreads) ? kBlockThreads : rem;
        const uint32_t c0 = pos - reg_seg_base;

        if (s_seg.idx_buf == nullptr || s_seg.bytes_len == 0u ||
            (kCharLen && s_seg.seg_bytes == nullptr)) {
            if (tid < batch) {
                d_dict_len[pos + tid] = 0u;
            }
            pos += batch;
            __syncthreads();
            continue;
        }

        {
            const uint32_t *idx_buf = s_seg.idx_buf;
            if (tid == 0u) {
                s_off[0] = (c0 > 0u) ? ReadOnlyLoadU32(&idx_buf[c0 - 1u]) : 0u;
            }
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                s_off[tid + 1u] = (code < s_seg.num_entries) ? ReadOnlyLoadU32(&idx_buf[code])
                                                             : s_seg.bytes_len;
            }
        }
        __syncthreads();

        if constexpr (!kCharLen) {
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                uint32_t out_len = 0u;
                if (code > 0u && code < s_seg.num_entries && code != s_seg.empty_code) {
                    const uint32_t prev_o = s_off[tid];
                    const uint32_t end_o = s_off[tid + 1u];
                    out_len =
                        (end_o >= prev_o && end_o <= s_seg.bytes_len) ? (end_o - prev_o) : 0u;
                }
                d_dict_len[pos + tid] = out_len;
            }
            __syncthreads();
            pos += batch;
            continue;
        } else {
            uint32_t sub_lo = 0u;
            if (c0 == 0u && batch > 0u) {
                if (tid == 0u) {
                    d_dict_len[pos] = 0u;
                }
                sub_lo = 1u;
            }

            while (sub_lo < batch) {
                const uint32_t off_lo = s_off[sub_lo];
                bool fail = false;
                if (tid >= sub_lo && tid < batch) {
                    const uint32_t prev_o = s_off[tid];
                    const uint32_t next_o = s_off[tid + 1u];
                    const uint32_t code = c0 + tid;
                    const bool ok = (code < s_seg.num_entries) && (next_o >= prev_o) &&
                                    (next_o <= s_seg.bytes_len) && (next_o >= off_lo) &&
                                    ((next_o - off_lo) <= kSmemTileBytes);
                    fail = !ok;
                }
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                {
                    const uint32_t fmask = __ballot_sync(0xFFFFFFFFu, fail);
                    if ((tid & 31u) == 0u) {
                        s_warp_fail[tid >> 5u] = fmask;
                    }
                }
                __syncthreads();
                uint32_t sub_hi = batch;
#pragma unroll
                for (uint32_t w = 0u; w < (kBlockThreads / 32u); ++w) {
                    const uint32_t m = s_warp_fail[w];
                    if (m != 0u) {
                        sub_hi = (w << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                        break;
                    }
                }
#else
                if (tid == 0u) s_warp_fail[0] = batch;
                __syncthreads();
                if (fail) atomicMin(&s_warp_fail[0], tid);
                __syncthreads();
                const uint32_t sub_hi = s_warp_fail[0];
#endif

                if (sub_hi <= sub_lo) {
                    if (tid == 0u) {
                        d_dict_len[pos + sub_lo] =
                            CountLocalDictEntryCharLenSlowDev(&s_seg, c0 + sub_lo);
                    }
                    __syncthreads();
                    sub_lo += 1u;
                    continue;
                }

                const uint32_t off_hi = s_off[sub_hi];
                const uint32_t span_bytes = off_hi - off_lo;
                uint32_t pad = 0u;
                if (span_bytes > 0u) {
                    const uint8_t *base_ptr = s_seg.seg_bytes + (s_seg.bytes_len - off_hi);
                    pad = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base_ptr) & 15u);
                    const uint32_t lead_raw = (16u - pad) & 15u;
                    const uint32_t lead = (lead_raw < span_bytes) ? lead_raw : span_bytes;
                    if (tid < lead) {
                        s_bytes.buf[pad + tid] = base_ptr[tid];
                    }
                    const uint32_t rem_bytes = span_bytes - lead;
                    const uint32_t n16 = rem_bytes >> 4u;
                    const uint4 *src16 = reinterpret_cast<const uint4 *>(base_ptr + lead);
                    uint4 *dst16 = reinterpret_cast<uint4 *>(s_bytes.buf + pad + lead);
                    for (uint32_t w = tid; w < n16; w += kBlockThreads) {
                        dst16[w] = StreamLoadU4(&src16[w]);
                    }
                    const uint32_t tail_off = lead + (n16 << 4u);
                    const uint32_t tail_len = span_bytes - tail_off;
                    if (tid < tail_len) {
                        s_bytes.buf[pad + tail_off + tid] = base_ptr[tail_off + tid];
                    }
                }
                __syncthreads();

                const uint32_t k = sub_lo + tid;
                if (k < sub_hi) {
                    const uint32_t code = c0 + k;
                    uint32_t clen = 0u;
                    if (code > 0u && code < s_seg.num_entries && code != s_seg.empty_code) {
                        const uint32_t prev_o = s_off[k];
                        const uint32_t end_o = s_off[k + 1u];
                        const uint32_t len = (end_o >= prev_o) ? (end_o - prev_o) : 0u;
                        if (len > 0u) {
                            clen = FastCountUtf8SmemSwar(s_bytes.buf, pad + (off_hi - end_o), len);
                        }
                    }
                    d_dict_len[pos + k] = clen;
                }
                __syncthreads();
                sub_lo = sub_hi;
            }
            pos += batch;
        }
    }
}

int32_t ResolveInputColumn(
    const TqexTcrColumnView &cv, uint64_t table_rows, int32_t device_id, GaggResolvedContext &ctx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    std::vector<uint8_t> &h_need_ephemeral_hash, bool need_ephemeral_hash, int32_t &flex_idx_out,
    GaggDeviceCol &col_out, bool *is_known_const_out = nullptr) {
    flex_idx_out = -1;
    if (is_known_const_out != nullptr) *is_known_const_out = false;
    if (cv.dtype < TQEX_TCR_I8 || cv.dtype > TQEX_TCR_I128) return TQEX_GAGG_ERR_UNSUPPORTED;

    if (cv.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        if (cv.indexed_row_ids != nullptr) return TQEX_GAGG_ERR_UNSUPPORTED;
        col_out = MakeDeviceCol(cv);
        return TQEX_GAGG_OK;
    }

    if (cv.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF) {
        if (cv.indexed_row_ids != nullptr) return TQEX_GAGG_ERR_UNSUPPORTED;
        if (cv.dtype == TQEX_TCR_VARCHAR || cv.dtype == TQEX_TCR_I128) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (table_rows == 0ULL) {
            col_out = GaggDeviceCol{};
            col_out.dtype = cv.dtype;
            col_out.row_count = 0ULL;
            return TQEX_GAGG_OK;
        }
        if (device_id != 0) return TQEX_GAGG_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (cv.ref_table_rows != 0ULL) ? cv.ref_table_rows : table_rows;
        tqex_gpu_store::ColKey ck{cv.ref_table_hash, ref_rows, cv.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_GAGG_ERR_INVALID_ARG;
        auto ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows < table_rows) return TQEX_GAGG_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if ((cv.dtype == TQEX_TCR_F32 && ff->width != 4u) ||
            (cv.dtype == TQEX_TCR_F64 && ff->width != 8u)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (is_known_const_out != nullptr && entry->fixed_comp != nullptr &&
            entry->fixed_comp->total_rows >= table_rows) {
            const auto &fc = *entry->fixed_comp;
            if (!fc.has_null && fc.has_minmax && fc.min_val == fc.max_val &&
                cv.dtype != TQEX_TCR_F32 && cv.dtype != TQEX_TCR_F64) {
                *is_known_const_out = true;
            } else if (fc.num_segs > 0u && fc.h_segs.size() == fc.num_segs) {
                bool all_const_val = true;
                bool all_const_null = true;
                const int64_t cv0 = fc.h_segs[0].const_val;
                for (const auto &seg : fc.h_segs) {
                    if (seg.encoding != tqex_gpu_store::TQEX_FIXED_SEG_CONST_VAL ||
                        seg.const_val != cv0 || seg.seg_has_null != 0u) {
                        all_const_val = false;
                    }
                    if (seg.encoding != tqex_gpu_store::TQEX_FIXED_SEG_CONST_ALL_NULL) {
                        all_const_null = false;
                    }
                }
                if (all_const_val || all_const_null) *is_known_const_out = true;
            }
        }
        ctx.pinned_store_refs.push_back(std::move(entry));
        ctx.pinned_store_refs.push_back(ff);

        col_out = GaggDeviceCol{};
        col_out.data = ff->d_data;
        col_out.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        col_out.row_count = table_rows;
        col_out.dtype = cv.dtype;
        col_out.has_nulls = (col_out.valid_u8 != nullptr) ? 1u : 0u;
        col_out.valid_is_u8 = (col_out.valid_u8 != nullptr) ? 1u : 0u;
        col_out.fixed_width = ff->width;
        return TQEX_GAGG_OK;
    }

    if (cv.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        cv.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        if (cv.dtype != TQEX_TCR_VARCHAR) return TQEX_GAGG_ERR_UNSUPPORTED;
        if (table_rows == 0ULL) {
            col_out = GaggDeviceCol{};
            col_out.dtype = TQEX_TCR_VARCHAR;
            col_out.row_count = 0ULL;
            return TQEX_GAGG_OK;
        }
        if (device_id != 0) return TQEX_GAGG_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (cv.ref_table_rows != 0ULL) ? cv.ref_table_rows : table_rows;
        tqex_gpu_store::ColKey ck{cv.ref_table_hash, ref_rows, cv.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_GAGG_ERR_INVALID_ARG;
        const bool is_indexed = (cv.indexed_row_ids != nullptr);
        const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get(), &cv);
        if (flex.kind != 1 && flex.kind != 2) return TQEX_GAGG_ERR_UNSUPPORTED;
        if (is_indexed && flex.kind != 1) return TQEX_GAGG_ERR_UNSUPPORTED;

        bool has_nulls = false;
        uint64_t aux_meta = 0ULL;
        const tqex_gpu_store_internal::GpuVarcharNativeCompCol *vnative_ptr = nullptr;
        if (flex.kind == 1) {
            if (!entry->vnative ||
                (!is_indexed && entry->vnative->total_rows < table_rows) ||
                (is_indexed && table_rows > 0ULL && entry->vnative->total_rows == 0ULL)) {
                return TQEX_GAGG_ERR_INVALID_ARG;
            }
            // Do not expose raw segment-table host_vnative on IndexedStoreRef (row IDs are
            // remapped through indexed_row_ids, so dict-only/LocalDict fast paths must skip it).
            vnative_ptr = is_indexed ? nullptr : entry->vnative.get();
            has_nulls = entry->vnative->has_null || (entry->vnative->null_rows > 0ULL) ||
                        (is_indexed && (cv.indexed_allow_null_sentinel != 0u || cv.has_nulls != 0u));
            if (!has_nulls) {
                for (const auto &seg : entry->vnative->h_segs) {
                    if (seg.seg_has_null != 0u ||
                        seg.valid_kind != tqex_gpu_store::TQEX_VALID_ALL_VALID) {
                        has_nulls = true;
                        break;
                    }
                }
            }
        } else {
            if (!entry->vdict || entry->vdict->total_rows < table_rows) {
                return TQEX_GAGG_ERR_INVALID_ARG;
            }
            has_nulls = (entry->vdict->null_rows > 0ULL) || (cv.has_nulls != 0u);
            aux_meta = static_cast<uint64_t>(flex.dict_num_unique);
        }
        ctx.pinned_store_refs.push_back(std::move(entry));
        flex_idx_out = static_cast<int32_t>(h_flex.size());
        GaggFlexVarcharRef fref{};
        fref.flex = flex;
        h_flex.push_back(fref);
        h_vnative_ptrs.push_back(vnative_ptr);
        h_need_ephemeral_hash.push_back(need_ephemeral_hash ? 1u : 0u);

        col_out = GaggDeviceCol{};
        col_out.row_count = table_rows;
        col_out.byte_count = aux_meta;
        col_out.dtype = TQEX_TCR_VARCHAR;
        col_out.has_nulls = has_nulls ? 1u : 0u;
        col_out.is_flex_varchar = static_cast<uint8_t>(flex.kind);
        return TQEX_GAGG_OK;
    }

    return TQEX_GAGG_ERR_UNSUPPORTED;
}

int32_t ValidateAndResolvePlan(const TqexTcrTableDesc *table, const TqexGroupAggPlanDesc *plan,
                               const TqexGroupAggResultDesc *result, int32_t device_id,
                               GaggResolvedContext &ctx, ScratchBudgetTracker &tracker) {
    if (!table || !plan || !result) return TQEX_GAGG_ERR_INVALID_ARG;
    if (plan->num_keys > TQEX_GROUPED_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TQEX_GROUPED_AGG_MAX_AGGS) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > 0u && !plan->keys) return TQEX_GAGG_ERR_INVALID_ARG;
    if (!plan->aggs || !result->out_agg_cols) return TQEX_GAGG_ERR_INVALID_ARG;
    if (table->num_cols > 0u && !table->cols) return TQEX_GAGG_ERR_INVALID_ARG;
    if (table->row_count >= static_cast<uint64_t>(kEmptyRowId)) return TQEX_GAGG_ERR_OVERFLOW;
    if (plan->variant_hint < TQEX_GAGG_VARIANT_AUTO ||
        plan->variant_hint > TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }

    // Mandatory fail-closed non-binary collation guard (checked before any GPU work).
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (plan->keys[k].is_expr != 0u && plan->keys[k].expr_program_or_null != nullptr &&
            plan->keys[k].expr_program_or_null->collation_is_non_binary != 0u) {
            return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (plan->aggs[a].collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (plan->aggs[a].has_expr_input != 0u && plan->aggs[a].expr_input_or_null != nullptr &&
            plan->aggs[a].expr_input_or_null->collation_is_non_binary != 0u) {
            return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        }
    }

    if (const int32_t drc = ValidateDevice(device_id); drc != TQEX_GAGG_OK) return drc;

    ctx.row_count = table->row_count;
    if (ctx.d_active_rows == nullptr) {
        if (ctx.has_precomputed_filter_popcnt && ctx.precomputed_filter_popcnt == 0ULL) {
            ctx.active_row_count = 0ULL;
            ctx.global_filter_all_false = true;
        } else {
            ctx.active_row_count = table->row_count;
            ctx.global_filter_all_false = false;
        }
    } else {
        ctx.global_filter_all_false = (ctx.active_row_count == 0ULL);
    }
    ctx.keys.num_keys = plan->num_keys;
    ctx.aggs.num_aggs = plan->num_aggs;
    ctx.aggs.global_filter =
        (ctx.d_active_rows != nullptr) ? nullptr : plan->d_global_filter_bitmask_or_null;

    std::vector<GaggFlexVarcharRef> h_flex;
    std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> h_vnative_ptrs;
    std::vector<uint8_t> h_need_ephemeral_hash;
    int32_t key_flex_idx[TQEX_GROUPED_AGG_MAX_KEYS];
    int32_t agg_flex_idx[TQEX_GROUPED_AGG_MAX_AGGS];
    for (uint32_t i = 0u; i < TQEX_GROUPED_AGG_MAX_KEYS; ++i) key_flex_idx[i] = -1;
    for (uint32_t i = 0u; i < TQEX_GROUPED_AGG_MAX_AGGS; ++i) agg_flex_idx[i] = -1;

    // Resolve keys (evaluating ExprPrograms & Store() lookups strictly BEFORE acquiring ExecSlotLease).
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TqexGroupKeySpec &ks = plan->keys[k];
        if (ks.is_expr != 0u) {
            const int32_t rc = EvalExprToTempView(ks.expr_program_or_null, table, device_id, ctx,
                                                  tracker, ctx.key_views[k]);
            if (rc != TQEX_GAGG_OK) return rc;
            ctx.keys.cols[k] = MakeDeviceCol(ctx.key_views[k]);
        } else {
            if (ks.col_idx >= table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
            const TqexTcrColumnView &cv = table->cols[ks.col_idx];
            ctx.key_views[k] = cv;
            const int32_t rc = ResolveInputColumn(
                cv, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs, h_need_ephemeral_hash,
                /*need_ephemeral_hash=*/true, key_flex_idx[k], ctx.keys.cols[k],
                &ctx.key_is_known_const[k]);
            if (rc != TQEX_GAGG_OK) return rc;
            if (key_flex_idx[k] >= 0) {
                ctx.key_host_vnative[k] = h_vnative_ptrs[static_cast<size_t>(key_flex_idx[k])];
            }
        }
    }

    // Resolve aggregates & optional ExprProgram inputs.
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TqexGroupAggSpec &as = plan->aggs[a];
        if (as.agg_op < TQEX_GAGG_OP_COUNT_STAR || as.agg_op > TQEX_GAGG_OP_STDDEV_POP) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        if (as.val_transform > TQEX_GAGG_VAL_VARCHAR_OCTET_LEN) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR && as.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        GaggAggDesc &ad = ctx.aggs.aggs[a];
        ad = GaggAggDesc{};
        ad.agg_op = as.agg_op;
        ad.val_transform = as.val_transform;
        ad.distinct_tier_hint = as.distinct_tier_hint;
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr &&
            table->row_count > 0ULL) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        ad.has_filter = (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
        ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;

        if (as.agg_op != TQEX_GAGG_OP_COUNT_STAR) {
            if (as.has_expr_input != 0u) {
                const int32_t rc = EvalExprToTempView(as.expr_input_or_null, table, device_id, ctx,
                                                      tracker, ctx.agg_views[a]);
                if (rc != TQEX_GAGG_OK) return rc;
                ad.val_col = MakeDeviceCol(ctx.agg_views[a]);
            } else {
                if (as.value_col_idx >= table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
                const TqexTcrColumnView &cv = table->cols[as.value_col_idx];
                ctx.agg_views[a] = cv;
                const bool need_hash = (as.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT &&
                                        as.val_transform == TQEX_GAGG_VAL_IDENTITY);
                const int32_t rc = ResolveInputColumn(
                    cv, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs,
                    h_need_ephemeral_hash, need_hash, agg_flex_idx[a], ad.val_col);
                if (rc != TQEX_GAGG_OK) return rc;
                if (agg_flex_idx[a] >= 0) {
                    ad.host_vnative = h_vnative_ptrs[static_cast<size_t>(agg_flex_idx[a])];
                }
            }
            if (as.val_transform != TQEX_GAGG_VAL_IDENTITY) {
                if (ad.val_col.dtype != TQEX_TCR_VARCHAR) return TQEX_GAGG_ERR_INVALID_ARG;
                ad.val_col.val_transform = as.val_transform;
                if (ad.val_col.is_flex_varchar == 0u) ad.val_xform_leaf_ok = 1u;
            }
            if (as.agg_op == TQEX_GAGG_OP_SUM_I128 || as.agg_op == TQEX_GAGG_OP_SUM_F64 ||
                as.agg_op == TQEX_GAGG_OP_AVG || IsVarOrStdOp(as.agg_op)) {
                if (ad.val_col.dtype == TQEX_TCR_VARCHAR &&
                    ad.val_transform == TQEX_GAGG_VAL_IDENTITY) {
                    return TQEX_GAGG_ERR_UNSUPPORTED;
                }
            }
            if (as.agg_op == TQEX_GAGG_OP_AVG &&
                (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TQEX_TCR_I128 ||
                 ad.val_col.dtype == TQEX_TCR_BOOL ||
                 ad.val_transform != TQEX_GAGG_VAL_IDENTITY)) {
                ad.is_int_avg = 1u;
            }
        }
        if (IsVarOrStdOp(as.agg_op)) ctx.has_any_var = true;
        if (as.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) ctx.has_any_distinct = true;
    }

    // Internal active-row compaction for selective global filters (< 25% selectivity):
    // counts passing rows in ~0.05 ms and compacts row IDs so all downstream variants run on
    // active_count threads and skip full-dictionary hashing when active_count is small.
    // Reuses pre-computed filter popcount/active rows from fused evaluation when available.
    uint64_t effective_active_rows =
        (ctx.d_active_rows != nullptr)
            ? ctx.active_row_count
            : (ctx.has_precomputed_filter_popcnt ? ctx.precomputed_filter_popcnt : ctx.row_count);
    if (plan->d_global_filter_bitmask_or_null != nullptr && ctx.d_active_rows == nullptr &&
        !ctx.global_filter_all_false && ctx.row_count >= 262144ULL) {
        const uint64_t num_words = NumBitmaskWords(ctx.row_count);
        uint64_t h_pop = 0ULL;
        bool have_pop = false;
        if (ctx.has_precomputed_filter_popcnt) {
            h_pop = ctx.precomputed_filter_popcnt;
            have_pop = true;
        } else {
            DeviceBuf d_pop_cnt;
            if (d_pop_cnt.Alloc(sizeof(uint64_t), &tracker) &&
                !HipFail(hipMemsetAsync(d_pop_cnt.ptr, 0, sizeof(uint64_t), nullptr))) {
                const uint32_t pgrid =
                    std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(num_words)));
                CountBitmaskPopcntKernel<<<pgrid, kBlockThreads, 0, nullptr>>>(
                    plan->d_global_filter_bitmask_or_null, num_words, ctx.row_count,
                    d_pop_cnt.As<uint64_t>());
                if (!HipFail(hipGetLastError()) &&
                    StageD2HSync(&h_pop, d_pop_cnt.ptr, sizeof(uint64_t), nullptr)) {
                    have_pop = true;
                }
            }
        }
        if (have_pop) {
            effective_active_rows = h_pop;
            if (h_pop == 0ULL) {
                ctx.global_filter_all_false = true;
                ctx.active_row_count = 0ULL;
            } else if (h_pop * 4ULL < ctx.row_count) {
                const size_t act_bytes = static_cast<size_t>(h_pop) * sizeof(uint32_t);
                if (tracker.CanReserve(static_cast<uint64_t>(AlignUp(act_bytes)) + 4096ULL)) {
                    DeviceBuf d_act;
                    DeviceBuf d_cur;
                    if (d_act.Alloc(act_bytes, &tracker) &&
                        d_cur.Alloc(sizeof(uint32_t), &tracker) &&
                        !HipFail(hipMemsetAsync(d_cur.ptr, 0, sizeof(uint32_t), nullptr))) {
                        const uint32_t cgrid = std::min<uint32_t>(
                            1024u, std::max<uint32_t>(1u, GridBlocksFor(num_words)));
                        CompactBitmaskRowsKernel<<<cgrid, kBlockThreads, 0, nullptr>>>(
                            plan->d_global_filter_bitmask_or_null, num_words, ctx.row_count,
                            d_act.As<uint32_t>(), d_cur.As<uint32_t>());
                        if (!HipFail(hipGetLastError())) {
                            ctx.d_active_rows = d_act.As<uint32_t>();
                            ctx.active_row_count = h_pop;
                            ctx.aggs.global_filter = nullptr;
                            ctx.pending_default_stream_work = true;
                            ctx.owned_expr_bufs.push_back(std::move(d_act));
                            ctx.owned_expr_bufs.push_back(std::move(d_cur));
                        }
                    }
                }
            }
        }
    }

    if (!h_flex.empty()) {
        // Build strictly per-query ephemeral LocalDict entry hashes for hashed native VARCHAR
        // columns (owned by ctx.owned_expr_bufs, destroyed automatically at query exit).
        uint64_t max_eph_bytes = 256ULL << 20;
        if (tracker.budget_bytes > 0ULL) {
            max_eph_bytes = tracker.budget_bytes / 8ULL;
        } else {
            const uint64_t total_b = CachedDeviceTotalVramBytes(device_id);
            if (total_b > 0ULL) {
                max_eph_bytes = std::min<uint64_t>(512ULL << 20, total_b / 16ULL);
            }
        }
        std::vector<const uint32_t *> h_eph_ld_prefix(h_flex.size(), nullptr);
        std::vector<const uint32_t *> h_eph_ld_seg_ids(h_flex.size(), nullptr);
        std::vector<uint64_t *> h_eph_dict_h64_mut(h_flex.size(), nullptr);
        std::vector<uint32_t> h_eph_num_ld_segs(h_flex.size(), 0u);
        std::vector<uint32_t> h_eph_total_entries(h_flex.size(), 0u);
        std::vector<uint8_t> h_eph_deferred(h_flex.size(), 0u);
        std::vector<uint8_t> h_eph_all_ld(h_flex.size(), 0u);
        std::vector<uint8_t> h_ephemeral_len_kind(h_flex.size(), TQEX_GAGG_VAL_IDENTITY);
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (agg_flex_idx[a] >= 0 &&
                plan->aggs[a].val_transform != TQEX_GAGG_VAL_IDENTITY) {
                h_ephemeral_len_kind[static_cast<size_t>(agg_flex_idx[a])] =
                    plan->aggs[a].val_transform;
            }
        }

        // Detect when A7 Stage -1 (weighted LocalDict-entry Top-K) is eligible so we can fuse
        // SMEM-tiled dictionary hashing directly into Pass 1 and skip the standalone hash kernel.
        int32_t defer_ld_fi = -1;
        {
            const bool will_run_a7 =
                (plan->variant_hint == TQEX_GAGG_VARIANT_A7_BLOOM_TOPK) ||
                (plan->variant_hint == TQEX_GAGG_VARIANT_AUTO && plan->num_keys > 0u &&
                 plan->has_limit != 0u && plan->order_by_agg_idx != UINT32_MAX);
            bool all_unfiltered_cstar = (plan->num_aggs > 0u);
            for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
                if (plan->aggs[a].agg_op != TQEX_GAGG_OP_COUNT_STAR ||
                    plan->aggs[a].has_filter_mask != 0u) {
                    all_unfiltered_cstar = false;
                    break;
                }
            }
            const bool limit_sum_safe =
                (plan->has_limit != 0u) &&
                (plan->limit_k <= std::numeric_limits<uint64_t>::max() - plan->offset_m);
            const uint64_t needed_window = limit_sum_safe ? (plan->limit_k + plan->offset_m) : 0ULL;
            if (will_run_a7 && all_unfiltered_cstar &&
                plan->d_global_filter_bitmask_or_null == nullptr &&
                ctx.aggs.global_filter == nullptr && ctx.d_active_rows == nullptr &&
                ctx.active_row_count == ctx.row_count && limit_sum_safe &&
                needed_window >= 1ULL && needed_window <= 2048ULL && plan->order_desc != 0u &&
                ctx.row_count >= 262144ULL &&
                (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (64ULL << 20))) {
                int32_t k_ld_cand = -1;
                bool ok = (plan->num_keys >= 1u);
                for (uint32_t k = 0u; k < plan->num_keys && ok; ++k) {
                    if (key_flex_idx[k] >= 0 &&
                        h_flex[static_cast<size_t>(key_flex_idx[k])].flex.kind == 1) {
                        if (k_ld_cand >= 0) {
                            ok = false;
                        } else {
                            k_ld_cand = static_cast<int32_t>(k);
                        }
                    } else {
                        const GaggDeviceCol &col = ctx.keys.cols[k];
                        const bool can_check_const =
                            ctx.key_is_known_const[k] ||
                            (col.is_flex_varchar == 0u &&
                             ((col.data != nullptr && IsFixed64EncodableDType(col.dtype)) ||
                              col.dtype == TQEX_TCR_VARCHAR));
                        if (!can_check_const) ok = false;
                    }
                }
                if (ok && k_ld_cand >= 0) {
                    defer_ld_fi = key_flex_idx[static_cast<size_t>(k_ld_cand)];
                }
            }
        }

        for (size_t fi = 0u; fi < h_flex.size(); ++fi) {
            if (ctx.global_filter_all_false) break;
            const bool want_hash = (h_need_ephemeral_hash[fi] != 0u);
            const uint8_t len_kind = h_ephemeral_len_kind[fi];
            const bool want_len = (len_kind != TQEX_GAGG_VAL_IDENTITY);
            if (h_flex[fi].flex.kind != 1 || (!want_hash && !want_len)) continue;
            const auto *vn = h_vnative_ptrs[fi];
            if (!vn || vn->num_segs == 0u || vn->h_segs.size() != vn->num_segs ||
                ctx.row_count == 0ULL) {
                continue;
            }
            // Skip ephemeral LocalDict hashing if this column is ONLY used by COUNT(DISTINCT)
            // paths (Tier 0 weighted dict-entry or Tier 0b active-entry bitset) that hash active
            // dictionary entries directly and never read d_ephemeral_dict_h64.
            if (want_hash && !want_len) {
                bool used_as_key = false;
                for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                    if (key_flex_idx[k] == static_cast<int32_t>(fi)) {
                        used_as_key = true;
                        break;
                    }
                }
                if (!used_as_key) {
                    bool only_ld_distinct = true;
                    bool any_agg_filter_here = false;
                    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
                        if (agg_flex_idx[a] == static_cast<int32_t>(fi)) {
                            const TqexGroupAggSpec &as = plan->aggs[a];
                            if (as.agg_op != TQEX_GAGG_OP_COUNT_DISTINCT ||
                                as.val_transform != TQEX_GAGG_VAL_IDENTITY ||
                                as.distinct_tier_hint == TQEX_GAGG_DISTINCT_SORT_DEDUP) {
                                only_ld_distinct = false;
                                break;
                            }
                            if (as.has_filter_mask != 0u) any_agg_filter_here = true;
                        }
                    }
                    if (only_ld_distinct) {
                        bool all_ld = true;
                        uint64_t ld_entries_sum = 0ULL;
                        uint64_t non_ld_rows_sum = 0ULL;
                        for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                            const auto &seg = vn->h_segs[s];
                            if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT) {
                                ld_entries_sum += static_cast<uint64_t>(seg.num_entries);
                            } else {
                                all_ld = false;
                                non_ld_rows_sum += static_cast<uint64_t>(seg.row_count);
                            }
                        }
                        const bool tier0_direct =
                            all_ld && plan->num_keys == 0u &&
                            plan->d_global_filter_bitmask_or_null == nullptr &&
                            !any_agg_filter_here && vn->d_local_weights != nullptr &&
                            vn->total_rows == ctx.row_count && ld_entries_sum <= 67108864ULL;
                        const bool small_g_hint =
                            (plan->num_keys == 0u) ||
                            (plan->ndv_hint > 0ULL && plan->ndv_hint <= 64ULL);
                        const bool tier0b_direct =
                            small_g_hint && ld_entries_sum > 0ULL &&
                            ld_entries_sum <= 67108864ULL &&
                            (non_ld_rows_sum * 2ULL < ctx.row_count) &&
                            ((ld_entries_sum + non_ld_rows_sum) * 2ULL < ctx.row_count ||
                             ctx.row_count < 262144ULL);
                        if (tier0_direct || tier0b_direct) continue;
                    }
                }
            }
            bool reused = false;
            for (size_t prev = 0u; prev < fi; ++prev) {
                if (h_vnative_ptrs[prev] != vn) continue;
                if (want_hash && !want_len && h_flex[prev].d_ephemeral_dict_h64 != nullptr) {
                    h_flex[fi].d_ephemeral_dict_h64 = h_flex[prev].d_ephemeral_dict_h64;
                    h_flex[fi].d_ephemeral_seg_dict_base = h_flex[prev].d_ephemeral_seg_dict_base;
                    h_flex[fi].ephemeral_num_segs = h_flex[prev].ephemeral_num_segs;
                    h_eph_ld_prefix[fi] = h_eph_ld_prefix[prev];
                    h_eph_ld_seg_ids[fi] = h_eph_ld_seg_ids[prev];
                    h_eph_dict_h64_mut[fi] = h_eph_dict_h64_mut[prev];
                    h_eph_num_ld_segs[fi] = h_eph_num_ld_segs[prev];
                    h_eph_total_entries[fi] = h_eph_total_entries[prev];
                    h_eph_deferred[fi] = h_eph_deferred[prev];
                    reused = true;
                    break;
                }
                if (want_len && !want_hash && h_ephemeral_len_kind[prev] == len_kind &&
                    h_flex[prev].d_ephemeral_dict_len != nullptr) {
                    h_flex[fi].d_ephemeral_dict_len = h_flex[prev].d_ephemeral_dict_len;
                    h_flex[fi].d_ephemeral_seg_dict_base = h_flex[prev].d_ephemeral_seg_dict_base;
                    h_flex[fi].ephemeral_num_segs = h_flex[prev].ephemeral_num_segs;
                    h_eph_ld_prefix[fi] = h_eph_ld_prefix[prev];
                    h_eph_ld_seg_ids[fi] = h_eph_ld_seg_ids[prev];
                    h_eph_num_ld_segs[fi] = h_eph_num_ld_segs[prev];
                    h_eph_total_entries[fi] = h_eph_total_entries[prev];
                    h_eph_all_ld[fi] = h_eph_all_ld[prev];
                    reused = true;
                    break;
                }
            }
            if (reused) continue;

            const uint32_t *d_seg_base_ptr = nullptr;
            const uint32_t *d_ld_seg_ids = nullptr;
            const uint32_t *d_ld_prefix = nullptr;
            uint32_t local_dict_segs = 0u;
            uint64_t total_entries = 0ULL;
            uint64_t sum_ld_rows = 0ULL;
            DeviceBuf d_seg_base_buf;
            bool reused_seg_meta = false;
            for (size_t prev = 0u; prev < fi; ++prev) {
                if (h_vnative_ptrs[prev] == vn && h_flex[prev].d_ephemeral_seg_dict_base != nullptr &&
                    h_eph_total_entries[prev] > 0u) {
                    d_seg_base_ptr = h_flex[prev].d_ephemeral_seg_dict_base;
                    d_ld_seg_ids = h_eph_ld_seg_ids[prev];
                    d_ld_prefix = h_eph_ld_prefix[prev];
                    local_dict_segs = h_eph_num_ld_segs[prev];
                    total_entries = static_cast<uint64_t>(h_eph_total_entries[prev]);
                    reused_seg_meta = true;
                    break;
                }
            }

            std::vector<uint32_t> h_seg_meta;
            size_t seg_meta_bytes = 0u;
            if (!reused_seg_meta) {
                h_seg_meta.assign(vn->num_segs, 0xFFFFFFFFu);
                std::vector<uint32_t> h_ld_seg_ids;
                std::vector<uint32_t> h_ld_prefix;
                h_ld_seg_ids.reserve(vn->num_segs);
                h_ld_prefix.reserve(static_cast<size_t>(vn->num_segs) + 1u);
                h_ld_prefix.push_back(0u);
                for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                    const auto &seg = vn->h_segs[s];
                    if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT &&
                        seg.num_entries > 0u) {
                        if (total_entries > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) {
                            total_entries = 0ULL;
                            local_dict_segs = 0u;
                            break;
                        }
                        h_seg_meta[s] = static_cast<uint32_t>(total_entries);
                        h_ld_seg_ids.push_back(s);
                        total_entries += static_cast<uint64_t>(seg.num_entries);
                        sum_ld_rows += static_cast<uint64_t>(seg.row_count);
                        h_ld_prefix.push_back(static_cast<uint32_t>(total_entries));
                        ++local_dict_segs;
                    }
                }
                const uint64_t active_mult = want_hash ? 2ULL : 4ULL;
                if (local_dict_segs == 0u || total_entries == 0ULL ||
                    total_entries > 67108864ULL || total_entries > ctx.row_count ||
                    effective_active_rows * active_mult < total_entries) {
                    continue;
                }
                h_seg_meta.insert(h_seg_meta.end(), h_ld_seg_ids.begin(), h_ld_seg_ids.end());
                h_seg_meta.insert(h_seg_meta.end(), h_ld_prefix.begin(), h_ld_prefix.end());
                seg_meta_bytes = h_seg_meta.size() * sizeof(uint32_t);
            } else {
                for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                    const auto &seg = vn->h_segs[s];
                    if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT &&
                        seg.num_entries > 0u) {
                        sum_ld_rows += static_cast<uint64_t>(seg.row_count);
                    }
                }
            }

            const size_t hash_bytes =
                want_hash ? (static_cast<size_t>(total_entries) * sizeof(uint64_t)) : 0u;
            const size_t len_bytes =
                want_len ? (static_cast<size_t>(total_entries) * sizeof(uint32_t)) : 0u;
            const uint64_t need_bytes = static_cast<uint64_t>(
                (reused_seg_meta ? 0u : AlignUp(seg_meta_bytes)) +
                (want_hash ? AlignUp(hash_bytes) : 0u) + (want_len ? AlignUp(len_bytes) : 0u));
            if (need_bytes > max_eph_bytes || !tracker.CanReserve(need_bytes)) continue;

            if (!reused_seg_meta) {
                if (!d_seg_base_buf.Alloc(seg_meta_bytes, &tracker)) continue;
                if (!StageH2DAsync(d_seg_base_buf.ptr, h_seg_meta.data(), seg_meta_bytes,
                                   nullptr)) {
                    continue;
                }
                ctx.pending_default_stream_work = true;
                d_seg_base_ptr = d_seg_base_buf.As<uint32_t>();
                d_ld_seg_ids = d_seg_base_ptr + vn->num_segs;
                d_ld_prefix = d_ld_seg_ids + local_dict_segs;
            }

            DeviceBuf d_dict_h64_buf;
            DeviceBuf d_dict_len_buf;
            if (want_hash && !d_dict_h64_buf.Alloc(hash_bytes, &tracker)) continue;
            if (want_len && !d_dict_len_buf.Alloc(len_bytes, &tracker)) continue;

            const uint32_t sgrid = std::min<uint32_t>(
                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
            bool defer_hash = false;
            if (want_hash) {
                defer_hash =
                    (defer_ld_fi >= 0 && static_cast<int32_t>(fi) == defer_ld_fi &&
                     vn->d_local_weights != nullptr && vn->total_rows == ctx.row_count &&
                     local_dict_segs == vn->num_segs && sum_ld_rows == vn->total_rows &&
                     total_entries < ctx.row_count);
                if (!defer_hash) {
                    static const bool s_carve0 = []() {
                        tqexPreferMaxSharedCarveout(ComputeEphemeralLocalDictHashesKernel<false>);
                        return true;
                    }();
                    (void)s_carve0;
                    const uint32_t hgrid = std::min<uint32_t>(
                        kInsertMaxBlocks * 4u,
                        std::max<uint32_t>(1u, static_cast<uint32_t>((total_entries + 63u) / 64u)));
                    ComputeEphemeralLocalDictHashesKernel<false>
                        <<<hgrid, kEphemHashBlockThreads, 0, nullptr>>>(
                            h_flex[fi].flex.vn, d_ld_seg_ids, d_ld_prefix, local_dict_segs,
                            static_cast<uint32_t>(total_entries), d_dict_h64_buf.As<uint64_t>(),
                            EphemLocalDictCmsParams{});
                    if (HipFail(hipGetLastError())) continue;
                    ctx.pending_default_stream_work = true;
                }
            }
            if (want_len) {
                if (len_kind == TQEX_GAGG_VAL_VARCHAR_CHAR_LEN) {
                    ComputeEphemeralLocalDictLensKernel<true>
                        <<<sgrid, kBlockThreads, 0, nullptr>>>(
                            h_flex[fi].flex.vn, d_ld_seg_ids, d_ld_prefix, local_dict_segs,
                            static_cast<uint32_t>(total_entries), d_dict_len_buf.As<uint32_t>());
                } else {
                    ComputeEphemeralLocalDictLensKernel<false>
                        <<<sgrid, kBlockThreads, 0, nullptr>>>(
                            h_flex[fi].flex.vn, d_ld_seg_ids, d_ld_prefix, local_dict_segs,
                            static_cast<uint32_t>(total_entries), d_dict_len_buf.As<uint32_t>());
                }
                if (HipFail(hipGetLastError())) continue;
                ctx.pending_default_stream_work = true;
            }

            if (want_hash) {
                h_flex[fi].d_ephemeral_dict_h64 = d_dict_h64_buf.As<uint64_t>();
                h_eph_dict_h64_mut[fi] = d_dict_h64_buf.As<uint64_t>();
                h_eph_deferred[fi] = defer_hash ? 1u : 0u;
            }
            if (want_len) {
                h_flex[fi].d_ephemeral_dict_len = d_dict_len_buf.As<uint32_t>();
            }
            h_flex[fi].d_ephemeral_seg_dict_base = d_seg_base_ptr;
            h_flex[fi].ephemeral_num_segs = vn->num_segs;
            h_eph_ld_prefix[fi] = d_ld_prefix;
            h_eph_ld_seg_ids[fi] = d_ld_seg_ids;
            h_eph_num_ld_segs[fi] = local_dict_segs;
            h_eph_total_entries[fi] = static_cast<uint32_t>(total_entries);
            h_eph_all_ld[fi] = (local_dict_segs == vn->num_segs) ? 1u : 0u;
            if (!reused_seg_meta) ctx.owned_expr_bufs.push_back(std::move(d_seg_base_buf));
            if (want_hash) ctx.owned_expr_bufs.push_back(std::move(d_dict_h64_buf));
            if (want_len) ctx.owned_expr_bufs.push_back(std::move(d_dict_len_buf));
        }

        DeviceBuf flex_buf;
        const size_t nbytes = h_flex.size() * sizeof(GaggFlexVarcharRef);
        if (!flex_buf.Alloc(nbytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (!StageH2DAsync(flex_buf.ptr, h_flex.data(), nbytes, nullptr)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        ctx.pending_default_stream_work = true;
        const auto *d_base = flex_buf.As<GaggFlexVarcharRef>();
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_flex_idx[k] >= 0) {
                const size_t fi = static_cast<size_t>(key_flex_idx[k]);
                ctx.keys.cols[k].d_flex = d_base + fi;
                ctx.key_ephemeral_dict_h64[k] = h_flex[fi].d_ephemeral_dict_h64;
                ctx.key_ephemeral_dict_h64_mut[k] = h_eph_dict_h64_mut[fi];
                ctx.key_ephemeral_ld_seg_ids[k] = h_eph_ld_seg_ids[fi];
                ctx.key_ephemeral_ld_prefix[k] = h_eph_ld_prefix[fi];
                ctx.key_ephemeral_num_ld_segs[k] = h_eph_num_ld_segs[fi];
                ctx.key_ephemeral_total_entries[k] = h_eph_total_entries[fi];
                ctx.key_ephemeral_hashes_deferred[k] = (h_eph_deferred[fi] != 0u);
            }
        }
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (agg_flex_idx[a] >= 0) {
                const size_t fi = static_cast<size_t>(agg_flex_idx[a]);
                ctx.aggs.aggs[a].val_col.d_flex = d_base + fi;
                if (ctx.aggs.aggs[a].val_transform != TQEX_GAGG_VAL_IDENTITY &&
                    h_flex[fi].d_ephemeral_dict_len != nullptr && h_eph_all_ld[fi] != 0u) {
                    ctx.aggs.aggs[a].val_xform_leaf_ok = 1u;
                }
            }
        }
        ctx.owned_expr_bufs.push_back(std::move(flex_buf));
    }

    return TQEX_GAGG_OK;
}

int32_t RunA0Ungrouped(const GaggResolvedContext &ctx, TqexGroupAggResultDesc *result,
                       int32_t device_id, ScratchBudgetTracker &tracker) {
    if (result->capacity_groups < 1ULL) {
        result->out_num_groups = 1ULL;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DefaultStreamFence fence;
    const uint64_t eff_rows = ctx.active_row_count;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, 1ULL, /*alloc_welford=*/true);
    const uint32_t max_a0_blocks = (eff_rows >= 1000000ULL) ? 1024u : 256u;
    const uint32_t nblocks =
        (eff_rows > 0ULL)
            ? std::min<uint32_t>(max_a0_blocks, std::max<uint32_t>(1u, GridBlocksFor(eff_rows)))
            : 1u;
    const size_t part_bytes = AlignUp(static_cast<size_t>(nblocks) * sizeof(GaggPartialAggState));
    const size_t need_dev = soa_bytes + part_bytes + kScratchAlign * 4u;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, 1ULL, ba, stream, soa, /*alloc_welford=*/true)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *d_part = ba.Alloc<GaggPartialAggState>(nblocks);
    auto *d_overflow = ba.Alloc<uint32_t>(1u);
    auto *d_rep = ba.Alloc<uint32_t>(1u);
    if (!d_part || !d_overflow || !d_rep) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_rep, 0xFF, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    if (eff_rows > 0ULL) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) {
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ad, ctx.aggs.global_filter, ctx.d_active_rows, nullptr,
                    eff_rows, 1ULL, soa.ptrs[a].u64_a, tracker);
                if (drc != TQEX_GAGG_OK) return drc;
                continue;
            }
            if (ctx.d_active_rows == nullptr) {
                const bool fast_cstar_global =
                    (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR && ad.has_filter == 0u);
                const bool fast_cstar_agg_filt =
                    (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR && ad.has_filter != 0u &&
                     ad.filter_bits != nullptr && ctx.aggs.global_filter == nullptr);
                const bool fast_count_bits =
                    (ad.agg_op == TQEX_GAGG_OP_COUNT && ad.has_filter == 0u &&
                     ctx.aggs.global_filter == nullptr && ad.val_col.is_flex_varchar == 0u &&
                     ad.val_col.valid_is_u8 == 0u);
                if (fast_cstar_global || fast_cstar_agg_filt || fast_count_bits) {
                    const uint64_t *bits =
                        fast_cstar_global
                            ? ctx.aggs.global_filter
                            : (fast_cstar_agg_filt
                                   ? ad.filter_bits
                                   : ((ad.val_col.has_nulls != 0u) ? ad.val_col.valid_bits
                                                                   : nullptr));
                    const uint32_t fblocks =
                        (bits == nullptr)
                            ? 1u
                            : std::min<uint32_t>(
                                  1024u, std::max<uint32_t>(
                                             1u, GridBlocksFor((eff_rows + 127ULL) >> 7u)));
                    FastA0CountBitmaskKernel<<<fblocks, kBlockThreads, 0, stream>>>(
                        bits, eff_rows, soa.ptrs[a].u64_a);
                    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                    continue;
                }
                if (ad.agg_op == TQEX_GAGG_OP_COUNT && ad.has_filter == 0u &&
                    ctx.aggs.global_filter == nullptr && ad.val_col.is_flex_varchar == 0u &&
                    ad.val_col.valid_is_u8 != 0u && ad.val_col.has_nulls != 0u &&
                    ad.val_col.valid_u8 != nullptr) {
                    const uint32_t fblocks = std::min<uint32_t>(
                        1024u, std::max<uint32_t>(1u, GridBlocksFor((eff_rows + 15ULL) >> 4u)));
                    FastA0SumFlatBoolKernel<false><<<fblocks, kBlockThreads, 0, stream>>>(
                        ad.val_col.valid_u8, nullptr, eff_rows, soa.ptrs[a].u64_a, nullptr);
                    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                    continue;
                }
                if (ad.agg_op == TQEX_GAGG_OP_SUM_I128 && ad.has_filter == 0u &&
                    ctx.aggs.global_filter == nullptr && ad.val_col.dtype == TQEX_TCR_BOOL &&
                    ad.val_col.data != nullptr && ad.val_col.is_flex_varchar == 0u &&
                    (ad.val_col.fixed_width == 0u || ad.val_col.fixed_width == 1u) &&
                    ad.val_col.valid_is_u8 == 0u) {
                    const bool has_vbits =
                        (ad.val_col.has_nulls != 0u && ad.val_col.valid_bits != nullptr);
                    const uint32_t fblocks = std::min<uint32_t>(
                        1024u, std::max<uint32_t>(1u, GridBlocksFor((eff_rows + 15ULL) >> 4u)));
                    if (!has_vbits) {
                        FastA0SumFlatBoolKernel<false><<<fblocks, kBlockThreads, 0, stream>>>(
                            static_cast<const uint8_t *>(ad.val_col.data), nullptr, eff_rows,
                            soa.ptrs[a].u64_a, soa.ptrs[a].u64_d);
                        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                        continue;
                    }
                    if ((reinterpret_cast<uintptr_t>(ad.val_col.data) & 15u) == 0u) {
                        FastA0SumFlatBoolKernel<true><<<fblocks, kBlockThreads, 0, stream>>>(
                            static_cast<const uint8_t *>(ad.val_col.data), ad.val_col.valid_bits,
                            eff_rows, soa.ptrs[a].u64_a, soa.ptrs[a].u64_d);
                        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                        continue;
                    }
                }
            }
            A0BlockReduceKernel<<<nblocks, kBlockThreads, 0, stream>>>(
                ad, ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, d_part, d_overflow);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            A0FinalReduceToSoaKernel<<<1u, kBlockThreads, 0, stream>>>(
                ad, d_part, nblocks, soa.ptrs[a], d_overflow);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, 1ULL, d_rep, soa, nullptr,
                                                /*use_welford_soa=*/true, result, tracker,
                                                d_overflow);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->executed_variant = TQEX_GAGG_VARIANT_A0_TREE_RLE;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// 2-Pass Single-Key 100%-LocalDict Entry-Weight COUNT(*) Fast Path
// ---------------------------------------------------------------------------

__launch_bounds__(256, 4)
__global__ void LocalDictCountByEntryKernel(
    GaggDeviceCol key_col, const uint64_t *global_filter, const uint32_t *d_active_rows_or_null,
    uint64_t num_rows, uint32_t total_entries, uint64_t *d_entry_cnt, uint32_t *d_entry_rep) {
    constexpr uint32_t kCombSlots = 256u;
    constexpr uint32_t kCombMask = kCombSlots - 1u;
    __shared__ uint32_t s_slot[kCombSlots];
    __shared__ uint64_t s_cnt[kCombSlots];
    const uint32_t tid = threadIdx.x;
    s_slot[tid] = kEmptyRowId;
    s_cnt[tid] = 0ULL;
    __syncthreads();

    const GaggFlexVarcharRef &fref = *key_col.d_flex;
    VNativeSegSlot seg{};
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    auto flush_run = [&](uint32_t eid, uint64_t run) {
        if (run == 0ULL) return;
        const uint32_t cs = (eid ^ (eid >> 8u)) & kCombMask;
        uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, eid);
            cur = (prev == kEmptyRowId) ? eid : prev;
        }
        if (cur == eid) AtomicAddU64(&s_cnt[cs], run);
        else AtomicAddU64(&d_entry_cnt[eid], run);
    };

    uint32_t prev_eid = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t ur = static_cast<uint64_t>(r);
        uint32_t eid = total_entries;
        if (RemapFlexStrRow(fref.flex, ur)) {
            if (seg.seg_idx == 0xFFFFFFFFu || ur < seg.row_start || ur >= seg.row_end) {
                (void)ReloadVNativeSegSlotDev(fref, ur, seg);
            }
            if (seg.seg_idx != 0xFFFFFFFFu && seg.IsLocalDict() != 0u && seg.seg_base != 0xFFFFFFFFu) {
                const uint32_t r_in_seg = static_cast<uint32_t>(ur - seg.row_start);
                if (tqex_tl::ValidityBitIsValid(seg.ValidKind(), seg.vwords, r_in_seg)) {
                    const uint32_t code =
                        tqex_tl::UnpackBitpackedU32(seg.packed, r_in_seg, seg.BitWidth());
                    if (code != 0u && code < seg.num_entries) {
                        eid = seg.seg_base + code;
                    }
                }
            }
        }
        if (eid == prev_eid) {
            ++prev_run;
        } else {
            if (prev_run != 0ULL) flush_run(prev_eid, prev_run);
            if (*reinterpret_cast<const volatile uint32_t *>(&d_entry_rep[eid]) == kEmptyRowId) {
                (void)atomicCAS(&d_entry_rep[eid], kEmptyRowId, r);
            }
            prev_eid = eid;
            prev_run = 1ULL;
        }
    }
    if (prev_run != 0ULL) flush_run(prev_eid, prev_run);
    __syncthreads();
    const uint32_t sl = s_slot[tid];
    const uint64_t c = s_cnt[tid];
    if (sl != kEmptyRowId && c != 0ULL) AtomicAddU64(&d_entry_cnt[sl], c);
}

__global__ void LocalDictMergeWeightedEntriesKernel(
    GaggKeySet keys, const uint64_t *d_dict_h64, uint32_t total_entries,
    const uint64_t *d_entry_cnt, const uint32_t *d_entry_rep, uint64_t *d_entries,
    uint64_t *d_slot_cnt, uint64_t cap_mask, uint64_t max_probe, uint32_t *d_need_grow) {
    const uint32_t num_slots = total_entries + 1u;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t eid = blockIdx.x * blockDim.x + threadIdx.x; eid < num_slots; eid += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        const uint64_t w = d_entry_cnt[eid];
        if (w == 0ULL) continue;
        const uint32_t r = d_entry_rep[eid];
        if (r == kEmptyRowId) continue;
        uint64_t h64 = 0ULL;
        if (eid == total_entries) {
            h64 = CombineHash64(0x243F6A8885A308D3ULL, 0xD1B54A32D192ED03ULL);
        } else if (d_dict_h64 != nullptr) {
            h64 = CombineHash64(0x243F6A8885A308D3ULL, ReadOnlyLoadU64(&d_dict_h64[eid]));
        } else {
            h64 = HashKeyTuple(keys, r);
        }
        if (h64 == 0ULL) h64 = 1ULL;
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
        uint32_t matched = kEmptyRowId;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && (crow == r || KeyTuplesEqual(keys, crow, r))) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        AtomicAddU64(&d_slot_cnt[matched], w);
    }
}

__global__ void LocalDictCountAndCompactSlotsKernel(
    const uint64_t *d_entries, const uint64_t *d_slot_cnt, uint64_t cap,
    uint32_t *d_rep_rows_or_null, uint64_t *d_counts_out_or_null, uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && (ent != kEmptyEntryU64);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active && d_rep_rows_or_null != nullptr) {
            d_rep_rows_or_null[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            d_counts_out_or_null[g] = d_slot_cnt[sl];
        }
    }
}

inline int32_t TryRunLocalDictPureCountStar(const GaggResolvedContext &ctx,
                                            const TqexGroupAggPlanDesc *plan,
                                            TqexGroupAggResultDesc *result, int32_t device_id,
                                            ScratchBudgetTracker &tracker, int32_t variant_tag,
                                            bool &handled_out) {
    handled_out = false;
    if (ctx.active_row_count == 0ULL || ctx.keys.num_keys != 1u ||
        !IsPureFusedCountStar(ctx.aggs)) {
        return TQEX_GAGG_OK;
    }
    if (ctx.keys.cols[0].is_flex_varchar != 1u || ctx.keys.cols[0].d_flex == nullptr ||
        ctx.key_host_vnative[0] == nullptr) {
        return TQEX_GAGG_OK;
    }
    const uint32_t num_segs = ctx.key_host_vnative[0]->num_segs;
    const uint32_t total_entries = ctx.key_ephemeral_total_entries[0];
    if (num_segs == 0u || ctx.key_ephemeral_num_ld_segs[0] != num_segs ||
        total_entries == 0u || total_entries > 2097152u ||
        ctx.key_ephemeral_hashes_deferred[0] ||
        static_cast<uint64_t>(total_entries) > ctx.active_row_count * 2ULL) {
        return TQEX_GAGG_OK;
    }

    const size_t num_slots = static_cast<size_t>(total_entries) + 1u;
    DeviceBuf d_entry_cnt, d_entry_rep;
    StreamSyncGuard p1_guard;
    if (!d_entry_cnt.Alloc(num_slots * sizeof(uint64_t), &tracker) ||
        !d_entry_rep.Alloc(num_slots * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_OK;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    p1_guard.Arm(stream);
    if (HipFail(hipMemsetAsync(d_entry_cnt.ptr, 0, num_slots * sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_entry_rep.ptr, 0xFF, num_slots * sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t p1_grid = std::min<uint32_t>(
        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(ctx.active_row_count)));
    LocalDictCountByEntryKernel<<<p1_grid, kBlockThreads, 0, stream>>>(
        ctx.keys.cols[0], ctx.aggs.global_filter, ctx.d_active_rows, ctx.active_row_count,
        total_entries, d_entry_cnt.As<uint64_t>(), d_entry_rep.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const uint64_t max_ht = NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(num_slots) * 2ULL));
    uint64_t init_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, static_cast<uint64_t>(num_slots))
                                : std::min<uint64_t>(static_cast<uint64_t>(num_slots), 4096ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, init_ndv * 2ULL));
    auto *d_flags = reinterpret_cast<uint32_t *>(sc.d_base());

    DeviceBuf d_entries, d_slot_cnt;
    StreamSyncGuard merge_guard;
    uint32_t out_groups = 0u;
    for (;;) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
            !d_slot_cnt.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        merge_guard.Arm(stream);
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                   static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0,
                                   static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 128ULL);
        const uint32_t mgrid = std::max<uint32_t>(1u, GridBlocksFor(num_slots));
        LocalDictMergeWeightedEntriesKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            ctx.keys, ctx.key_ephemeral_dict_h64[0], total_entries, d_entry_cnt.As<uint64_t>(),
            d_entry_rep.As<uint32_t>(), d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(),
            ht_cap - 1ULL, max_probe, &d_flags[0]);
        LocalDictCountAndCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                              kBlockThreads, 0, stream>>>(
            d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap, nullptr, nullptr,
            &d_flags[1]);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_flags, sizeof(h_f), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        merge_guard.Disarm();
        p1_guard.Disarm();
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        ctx.pending_default_stream_work = false;
        if (h_f[0] != 0u) {
            if (ht_cap >= max_ht) return TQEX_GAGG_ERR_OVERFLOW;
            d_entries.Reset();
            d_slot_cnt.Reset();
            ht_cap = std::min<uint64_t>(max_ht, ht_cap << 2u);
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    handled_out = true;
    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, variant_tag, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows, d_soa_buf;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, false);
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
        !d_soa_buf.Alloc(soa_bytes, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(&d_flags[1], 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    StreamSyncGuard compact_guard;
    compact_guard.Arm(stream);
    LocalDictCountAndCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                          kBlockThreads, 0, stream>>>(
        d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap, d_rep_rows.As<uint32_t>(),
        soa.ptrs[0].u64_a, &d_flags[1]);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr, false,
                                                result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    compact_guard.Disarm();
    result->executed_variant = variant_tag;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

int32_t RunA0UngroupedFused(const GaggResolvedContext &ctx, TqexGroupAggResultDesc *result,
                            int32_t device_id, ScratchBudgetTracker &tracker,
                            uint8_t max_fast_mode = 0u,
                            const TinyAluA0Plan *tiny_a0_or_null = nullptr) {
    if (result->capacity_groups < 1ULL) {
        result->out_num_groups = 1ULL;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }
    if (ctx.has_any_distinct) return TQEX_GAGG_ERR_UNSUPPORTED;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (IsVarcharMinMaxAgg(ad)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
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

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, 1ULL, ba, stream, soa, /*alloc_welford=*/true)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *d_part = ba.Alloc<GaggPartialAggState>(part_slots);
    auto *d_overflow = ba.Alloc<uint32_t>(1u);
    auto *d_rep = ba.Alloc<uint32_t>(1u);
    void *d_fast_stage = ba.AllocBytes(fast_stage_bytes);
    if (!d_part || !d_overflow || !d_rep || !d_fast_stage) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_rep, 0xFF, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    if (eff_rows > 0ULL) {
        const bool has_filt = ctx.has_inline_filter;
        const bool has_agg = ctx.has_inline_agg_expr;
        if (use_multi) {
            bool launched_fast =
                (tiny_a0_or_null != nullptr) &&
                TryLaunchA0TinyAluMultiAgg(stream, ctx, tiny_a0_or_null, nblocks, d_part,
                                           d_overflow, d_fast_stage, fast_stage_bytes);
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
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                A0FinalReduceToSoaKernel<<<1u, kBlockThreads, 0, stream>>>(
                    ctx.aggs.aggs[a], d_part + static_cast<size_t>(a) * nblocks, nblocks,
                    soa.ptrs[a], d_overflow);
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                    A0BlockReduceKernel<<<nblocks, kBlockThreads, 0, stream>>>(
                        ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.d_active_rows, eff_rows,
                        d_part, d_overflow);
                }
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                A0FinalReduceToSoaKernel<<<1u, kBlockThreads, 0, stream>>>(
                    ctx.aggs.aggs[a], d_part, nblocks, soa.ptrs[a], d_overflow);
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, 1ULL, d_rep, soa, nullptr,
                                                /*use_welford_soa=*/true, result, tracker,
                                                d_overflow);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->executed_variant = TQEX_GAGG_VARIANT_A0_TREE_RLE;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

int32_t RunDenseDirectSlotPath(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                               TqexGroupAggResultDesc *result, int32_t device_id,
                               ScratchBudgetTracker &tracker, uint32_t max_domain,
                               int32_t variant_tag, bool use_smem_replicated) {
    const uint64_t eff_rows = ctx.active_row_count;
    if (eff_rows == 0ULL) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        return FinalizeEmptyResult(sc.stream(), ctx, variant_tag, result);
    }

    if (ctx.keys.num_keys != 1u ||
        (!IsIntegerDType(ctx.keys.cols[0].dtype) && ctx.keys.cols[0].dtype != TQEX_TCR_BOOL)) {
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }

    DefaultStreamFence fence;
    const size_t est_slots = static_cast<size_t>(max_domain) + 1u;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, est_slots, /*alloc_welford=*/false);
    const size_t need_dev = soa_bytes + AlignUp(est_slots * sizeof(uint32_t) * 3u) + 4096u;
    const size_t need_hmeta = AlignUp(est_slots * sizeof(uint64_t) * 2u +
                                      est_slots * sizeof(uint32_t) * 4u + 1024u,
                                      64u);
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, need_hmeta, device_id)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    struct DomainDev {
        uint64_t min_ord;
        uint64_t max_ord;
        uint32_t has_valid;
        uint32_t has_null;
    };
    static_assert(sizeof(DomainDev) == 24u, "DomainDev layout");

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_dom = ba.Alloc<DomainDev>(1u);
    if (!d_dom) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(&d_dom->min_ord, 0xFF, sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(&d_dom->max_ord, 0x00, sizeof(uint64_t) + sizeof(uint32_t) * 2u,
                               stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(eff_rows)));
    FindIntKeyDomainKernel<<<grid, kBlockThreads, 0, stream>>>(
        ctx.keys.cols[0], ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, &d_dom->min_ord,
        &d_dom->max_ord, &d_dom->has_valid, &d_dom->has_null);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    auto *h_dom = reinterpret_cast<DomainDev *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_dom, d_dom, sizeof(DomainDev), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    const uint64_t dom_min_ord = h_dom->min_ord;
    const uint64_t dom_max_ord = h_dom->max_ord;
    const uint32_t dom_has_valid = h_dom->has_valid;
    const uint32_t dom_has_null = h_dom->has_null;

    if (dom_has_valid == 0u && dom_has_null == 0u) {
        return FinalizeEmptyResult(stream, ctx, variant_tag, result);
    }
    const uint64_t diff = (dom_has_valid != 0u) ? (dom_max_ord - dom_min_ord) : 0ULL;
    if (dom_has_valid != 0u && diff >= static_cast<uint64_t>(max_domain)) {
        sc.Release();
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }
    const uint64_t span = (dom_has_valid != 0u) ? (diff + 1ULL) : 0ULL;

    const uint32_t domain_size = static_cast<uint32_t>(span);
    const uint32_t num_slots = domain_size + 1u;
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, num_slots, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *d_slot_rep = ba.Alloc<uint32_t>(num_slots);
    auto *d_slot_to_gid = ba.Alloc<uint32_t>(num_slots);
    auto *d_selected_slots = ba.Alloc<uint32_t>(num_slots);
    auto *d_rep_compact = ba.Alloc<uint32_t>(num_slots);
    if (!d_slot_rep || !d_slot_to_gid || !d_selected_slots || !d_rep_compact) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_slot_rep, 0xFF, num_slots * sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const bool pure_a1_cstar =
        use_smem_replicated && domain_size <= kA1MaxDomain && ctx.aggs.num_aggs == 1u &&
        ctx.aggs.aggs[0].agg_op == TQEX_GAGG_OP_COUNT_STAR && ctx.aggs.aggs[0].has_filter == 0u;
    if (pure_a1_cstar) {
        A1DenseSmemCountAndSlotKernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, dom_min_ord, domain_size,
            d_slot_rep, soa);
    } else {
        DenseDirectSlotAggKernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, dom_min_ord, domain_size,
            d_slot_rep, soa);
    }
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var) {
        DenseVariancePass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, dom_min_ord, domain_size,
            soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    // Download tiny d_slot_rep (<= 4097 uint32s) into pinned sc.h_meta() to compact occupied slots.
    const size_t pin_slot_bytes = AlignUp(static_cast<size_t>(num_slots) * sizeof(uint32_t), 64u);
    auto *h_rep_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
    auto *h_s2g_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u + pin_slot_bytes);
    auto *h_sel_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u + pin_slot_bytes * 2u);
    auto *h_rep_c_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u + pin_slot_bytes * 3u);
    if (HipFail(hipMemcpyAsync(h_rep_pin, d_slot_rep, num_slots * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    uint64_t out_groups = 0ULL;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        if (h_rep_pin[s] != kEmptyRowId) {
            h_s2g_pin[s] = static_cast<uint32_t>(out_groups);
            h_sel_pin[out_groups] = s;
            h_rep_c_pin[out_groups] = h_rep_pin[s];
            ++out_groups;
        } else {
            h_s2g_pin[s] = kInvalidGroupId;
        }
    }
    if (out_groups == 0ULL) return FinalizeEmptyResult(stream, ctx, variant_tag, result);
    if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    if (HipFail(hipMemcpyAsync(d_slot_to_gid, h_s2g_pin, num_slots * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_selected_slots, h_sel_pin, out_groups * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_rep_compact, h_rep_c_pin, out_groups * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    if (ctx.has_any_distinct) {
        DeviceBuf row_gids;
        DeviceBuf dist_compact;
        if (!row_gids.Alloc(static_cast<size_t>(eff_rows) * sizeof(uint32_t), &tracker) ||
            !dist_compact.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        MapDenseSlotToGidKernel<<<GridBlocksFor(eff_rows), kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, dom_min_ord,
            domain_size, d_slot_to_gid, row_gids.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        const size_t dc_off = 256u + pin_slot_bytes * 4u;
        const size_t dc_bytes = AlignUp(static_cast<size_t>(num_slots) * sizeof(uint64_t), 64u);
        auto *h_dc_pin = reinterpret_cast<uint64_t *>(sc.h_meta() + dc_off);
        auto *h_slot_dc_pin = reinterpret_cast<uint64_t *>(sc.h_meta() + dc_off + dc_bytes);
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.d_active_rows,
                row_gids.As<uint32_t>(), eff_rows, out_groups, dist_compact.As<uint64_t>(),
                tracker);
            if (drc != TQEX_GAGG_OK) return drc;
            // Scatter compact distinct counts into slot-indexed soa.ptrs[a].u64_a via pinned staging.
            if (HipFail(hipMemcpyAsync(h_dc_pin, dist_compact.ptr,
                                       out_groups * sizeof(uint64_t), hipMemcpyDeviceToHost,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memset(h_slot_dc_pin, 0, static_cast<size_t>(num_slots) * sizeof(uint64_t));
            for (uint64_t g = 0ULL; g < out_groups; ++g) h_slot_dc_pin[h_sel_pin[g]] = h_dc_pin[g];
            if (HipFail(hipMemcpyAsync(soa.ptrs[a].u64_a, h_slot_dc_pin,
                                       num_slots * sizeof(uint64_t), hipMemcpyHostToDevice,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups, d_rep_compact,
                                                soa, d_selected_slots, /*use_welford_soa=*/false,
                                                result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->executed_variant = variant_tag;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

int32_t RunA2SmemSpill(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker) {
    const uint64_t eff_rows = ctx.active_row_count;
    if (eff_rows == 0ULL) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        return FinalizeEmptyResult(sc.stream(), ctx, TQEX_GAGG_VARIANT_A2_SMEM_SPILL, result);
    }

    const uint64_t num_tiles = (eff_rows + kA2TileRows - 1ULL) / kA2TileRows;
    const uint64_t max_a2_blocks = IsPureFusedCountStar(ctx.aggs) ? 512ULL : 128ULL;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(max_a2_blocks, num_tiles));
    const size_t max_flushed = static_cast<size_t>(blocks) * kA2SmemCap;
    const size_t na = ctx.aggs.num_aggs;

    const size_t block_part_bytes = AlignUp(max_flushed * na * sizeof(GaggPartialAggState));
    const size_t block_anc_bytes = AlignUp(max_flushed * na * sizeof(uint32_t));
    const size_t flush_key_bytes = AlignUp(max_flushed * sizeof(FlushedSmemKey));
    const size_t flush_agg_bytes = AlignUp(max_flushed * na * sizeof(GaggPartialAggState));
    const size_t tile_done_bytes = AlignUp(static_cast<size_t>(num_tiles));
    const size_t ovf_rows_bytes = AlignUp(static_cast<size_t>(eff_rows) * sizeof(uint32_t));
    const size_t need_dev = block_part_bytes + block_anc_bytes + flush_key_bytes + flush_agg_bytes +
                            tile_done_bytes + ovf_rows_bytes + 4096u;

    const auto lane = (need_dev > tqex_arena_pool::kFastSlotMaxResidentBytes)
                          ? tqex_arena_pool::ExecLane::HEAVY
                          : tqex_arena_pool::ExecLane::FAST;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(lane, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_ctrl = ba.Alloc<uint32_t>(4u); // [0]=tile_cursor, [1]=spill_flag, [2]=ovf_cnt, [3]=flush_cnt
    auto *d_tile_done = ba.Alloc<uint8_t>(num_tiles);
    auto *d_ovf_rows = ba.Alloc<uint32_t>(eff_rows);
    auto *d_block_partials = ba.Alloc<GaggPartialAggState>(max_flushed * na);
    auto *d_block_anchors = ba.Alloc<uint32_t>(max_flushed * na);
    auto *d_flushed_keys = ba.Alloc<FlushedSmemKey>(max_flushed);
    auto *d_flushed_aggs = ba.Alloc<GaggPartialAggState>(max_flushed * na);
    if (!d_ctrl || !d_tile_done || !d_ovf_rows || !d_block_partials || !d_block_anchors ||
        !d_flushed_keys || !d_flushed_aggs) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint32_t) * 4u, stream)) ||
        HipFail(hipMemsetAsync(d_tile_done, 0, static_cast<size_t>(num_tiles), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    A2SmemHeavyHitterKernel<<<blocks, kBlockThreads, 0, stream>>>(
        ctx.keys, ctx.aggs, ctx.d_active_rows, eff_rows, num_tiles, kA2TileRows, &d_ctrl[0],
        &d_ctrl[1], d_tile_done, d_ovf_rows, &d_ctrl[2], d_block_partials, d_block_anchors,
        d_flushed_keys, d_flushed_aggs, &d_ctrl[3]);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    uint32_t h_ctrl[4] = {0u, 0u, 0u, 0u};
    if (HipFail(hipMemcpyAsync(sc.h_meta(), d_ctrl, sizeof(uint32_t) * 4u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_ctrl, sc.h_meta(), sizeof(h_ctrl));

    const bool spilled = (h_ctrl[1] != 0u);
    SpillHandoff handoff{};
    handoff.d_flushed_keys = d_flushed_keys;
    handoff.d_flushed_aggs = d_flushed_aggs;
    handoff.num_flushed = h_ctrl[3];
    handoff.d_overflow_rows = d_ovf_rows;
    handoff.num_overflow_rows = h_ctrl[2];
    handoff.d_tile_done = d_tile_done;
    handoff.num_tiles = num_tiles;
    handoff.tile_rows = kA2TileRows;

    const int32_t rc = RunA4FromSpill(ctx, plan, result, device_id, tracker, handoff, stream,
                                      sc.h_meta());
    if (rc != TQEX_GAGG_OK) return rc;
    if (spilled) {
        result->spill_triggered = 1u;
        result->executed_variant = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
    } else {
        result->spill_triggered = 0u;
        result->executed_variant = TQEX_GAGG_VARIANT_A2_SMEM_SPILL;
    }
    return TQEX_GAGG_OK;
}

int32_t RunA3CompressedPreAgg(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                              TqexGroupAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker) {
    bool any_seg_has_null = false;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].seg_has_null != 0u) any_seg_has_null = true;
    }
    const bool has_rle = (plan->num_keys > 0u && plan->keys[0].d_rle_run_lengths_or_null != nullptr &&
                          plan->keys[0].rle_num_runs > 0ULL);

    // Strictly !seg_has_null-gated RLE shortcut!
    if (any_seg_has_null) {
        if (has_rle && ctx.row_count == plan->keys[0].rle_num_runs) {
            // Verify whether input is compact-run-only (cannot safely expand per-row NULLs).
            DefaultStreamFence fence;
            auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                           device_id);
            if (!sc || !sc.Ensure(4096u, 256u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
            if (!fence.Wait(sc.stream())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            auto *d_sum = reinterpret_cast<uint64_t *>(sc.d_base());
            if (HipFail(hipMemsetAsync(d_sum, 0, sizeof(uint64_t), sc.stream()))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            SumU32ToU64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(plan->keys[0].rle_num_runs)),
                                kBlockThreads, 0, sc.stream()>>>(
                plan->keys[0].d_rle_run_lengths_or_null, plan->keys[0].rle_num_runs, d_sum);
            uint64_t h_sum = 0ULL;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(sc.h_meta(), d_sum, sizeof(uint64_t), hipMemcpyDeviceToHost,
                                       sc.stream())) ||
                HipFail(hipStreamSynchronize(sc.stream()))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&h_sum, sc.h_meta(), sizeof(uint64_t));
            sc.Release();
            if (h_sum > ctx.row_count) return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        // Clean fallback to A4 on flat rows with exact per-row NULL validity!
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }

    bool any_filter = (plan->d_global_filter_bitmask_or_null != nullptr);
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (ctx.aggs.aggs[a].has_filter != 0u) any_filter = true;
    }

    if (has_rle && !any_filter && !ctx.has_any_distinct) {
        const uint64_t num_runs = plan->keys[0].rle_num_runs;
        const uint32_t *d_lens = plan->keys[0].d_rle_run_lengths_or_null;
        const bool compact_runs = (ctx.row_count == num_runs);

        size_t scan_temp = 0u;
        if (!compact_runs) {
            if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp, d_lens,
                                                    static_cast<uint32_t *>(nullptr),
                                                    static_cast<size_t>(num_runs + 1ULL),
                                                    nullptr))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, num_runs * 2ULL));
        const size_t need_dev =
            AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint64_t)) +
            AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint32_t) * 2u) +
            AlignUp(static_cast<size_t>(num_runs + 1ULL) * sizeof(uint32_t) * 2u) +
            AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) +
            EstimateAggSoaBytes(ctx.aggs, num_runs, false) + 4096u;
        const auto lane = (need_dev > tqex_arena_pool::kFastSlotMaxResidentBytes)
                              ? tqex_arena_pool::ExecLane::HEAVY
                              : tqex_arena_pool::ExecLane::FAST;
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(lane, need_dev, device_id);
        if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        tracker.RecordUsed(tracker.current_bytes + need_dev);

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_run_starts = nullptr;
        if (!compact_runs) {
            auto *d_len_pad = ba.Alloc<uint32_t>(num_runs + 1ULL);
            d_run_starts = ba.Alloc<uint32_t>(num_runs + 1ULL);
            void *d_temp = ba.AllocBytes(scan_temp == 0u ? kScratchAlign : scan_temp);
            if (!d_len_pad || !d_run_starts || !d_temp) return TQEX_GAGG_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemcpyAsync(d_len_pad, d_lens, num_runs * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream)) ||
                HipFail(hipMemsetAsync(d_len_pad + num_runs, 0, sizeof(uint32_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            size_t tmp = scan_temp;
            if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, tmp, d_len_pad, d_run_starts,
                                                    static_cast<size_t>(num_runs + 1ULL),
                                                    stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            uint32_t total_len = 0u;
            if (HipFail(hipMemcpyAsync(sc.h_meta(), d_run_starts + num_runs, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&total_len, sc.h_meta(), sizeof(uint32_t));
            if (static_cast<uint64_t>(total_len) != ctx.row_count) {
                sc.Release();
                return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
            }
        }

        auto *d_entries = ba.Alloc<uint64_t>(ht_cap);
        auto *d_slot_gid = ba.Alloc<uint32_t>(ht_cap);
        auto *d_rep_rows = ba.Alloc<uint32_t>(num_runs);
        auto *d_run_slots = ba.Alloc<uint32_t>(num_runs);
        auto *d_flags = ba.Alloc<uint32_t>(3u); // [0]=grow, [1]=num_groups, [2]=overflow
        if (!d_entries || !d_slot_gid || !d_rep_rows || !d_run_slots || !d_flags) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries, 0xFF, ht_cap * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }

        A3InsertRleRunsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)), kBlockThreads, 0,
                                stream>>>(ctx.keys, d_lens, d_run_starts, num_runs, d_entries,
                                          ht_cap - 1ULL, d_run_slots, &d_flags[0]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        A3CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                               stream>>>(d_entries, ht_cap, d_slot_gid, d_rep_rows, &d_flags[1]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        uint32_t h_flags[3] = {0u, 0u, 0u};
        if (HipFail(hipMemcpyAsync(sc.h_meta(), d_flags, sizeof(uint32_t) * 2u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_flags, sc.h_meta(), sizeof(uint32_t) * 2u);
        if (h_flags[0] != 0u) {
            sc.Release();
            return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
        }
        const uint64_t out_groups = h_flags[1];
        if (out_groups == 0ULL) {
            return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG, result);
        }
        if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

        AggSoaSet soa{};
        if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        A3RleWeightedAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)), kBlockThreads, 0,
                                 stream>>>(ctx.aggs, d_lens, d_run_starts, num_runs, d_run_slots,
                                           d_slot_gid, soa, &d_flags[2]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        if (ctx.has_any_var) {
            A3RleVariancePass2Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)),
                                       kBlockThreads, 0, stream>>>(
                ctx.aggs, d_lens, d_run_starts, num_runs, d_run_slots, d_slot_gid, soa);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }

        const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups, d_rep_rows,
                                                    soa, nullptr, /*use_welford_soa=*/false, result,
                                                    tracker, &d_flags[2]);
        if (mrc != TQEX_GAGG_OK) return mrc;
        result->executed_variant = TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG;
        result->spill_triggered = 0u;
        result->partitions_processed = 0u;
        return TQEX_GAGG_OK;
    }

    // LocalDict dense code pre-aggregation (when single integer/code key domain <= 4096).
    return RunDenseDirectSlotPath(ctx, plan, result, device_id, tracker, /*max_domain=*/4096u,
                                  TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG,
                                  /*use_smem_replicated=*/false);
}

__global__ void SampleInlineKeyNdv64KKernel(GaggKeySet keys, InlineKeyPackPlan kp,
                                            const uint64_t *global_filter,
                                            const uint32_t *d_act_rows, uint64_t active_rows,
                                            uint64_t sample_cnt, uint64_t stride,
                                            uint64_t *d_ht_fp, uint64_t ht_mask,
                                            uint32_t *d_unique_cnt) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t local_u = 0u;
    const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid;
    const uint64_t gstride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t s = gtid; s < sample_cnt; s += gstride) {
        const uint64_t idx = s * stride;
        if (idx >= active_rows) break;
        const uint64_t r = d_act_rows ? static_cast<uint64_t>(d_act_rows[idx]) : idx;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t fp = 0ULL;
        uint64_t h = 0ULL;
        if (kp.mode == 1u) {
            fp = LoadInlineFixed64KeyWithPlan(keys, kp, r);
            h = SplitMix64(fp);
        } else {
            uint64_t k0 = 0ULL;
            uint64_t k1 = 0ULL;
            LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
            h = CombineHash64(SplitMix64(k0), SplitMix64(k1));
            fp = h;
        }
        if (fp == kEmptyInlineKey) fp ^= 0x1ULL;
        uint64_t sl = h & ht_mask;
        for (uint32_t step = 0u; step < 64u; ++step) {
            uint64_t cur = AtomicLoadAcquireU64(&d_ht_fp[sl]);
            if (cur == kEmptyInlineKey) {
                const uint64_t prev = AtomicCasU64(&d_ht_fp[sl], kEmptyInlineKey, fp);
                if (prev == kEmptyInlineKey) {
                    ++local_u;
                    break;
                }
                cur = prev;
            }
            if (cur == fp) break;
            sl = (sl + 1ULL) & ht_mask;
        }
    }
    s_cnt[tid] = local_u;
    __syncthreads();
    for (uint32_t off = kBlockThreads >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) s_cnt[tid] += s_cnt[tid + off];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_unique_cnt, s_cnt[0]);
}

bool ConfirmHighNdvViaSample64K(const GaggResolvedContext &ctx, int32_t device_id) {
    const InlineKeyPackPlan kp = BuildInlineKeyPackPlan(ctx.keys);
    if (kp.mode != 1u && kp.mode != 2u) return false;
    constexpr uint64_t kSampleRows = 65536ULL;
    constexpr uint64_t kHtCap = 131072ULL;
    const size_t fp_bytes = static_cast<size_t>(kHtCap) * sizeof(uint64_t);
    const size_t need = fp_bytes + 256u;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need, device_id);
    if (!sc || !sc.Ensure(need, 256u, device_id)) return false;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return false;
    auto *d_fp = reinterpret_cast<uint64_t *>(sc.d_base());
    auto *d_cnt = reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(sc.d_base()) + fp_bytes);
    if (HipFail(hipMemsetAsync(d_fp, 0xFF, fp_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_cnt, 0, sizeof(uint32_t), stream))) {
        return false;
    }
    const uint64_t stride = std::max<uint64_t>(1ULL, ctx.active_row_count / kSampleRows);
    const uint64_t scnt = std::min<uint64_t>(kSampleRows, (ctx.active_row_count + stride - 1ULL) / stride);
    const uint32_t blocks = std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(scnt)));
    SampleInlineKeyNdv64KKernel<<<blocks, kBlockThreads, 0, stream>>>(
        ctx.keys, kp, ctx.aggs.global_filter, ctx.d_active_rows, ctx.active_row_count, scnt, stride,
        d_fp, kHtCap - 1ULL, d_cnt);
    uint32_t h_unique = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(sc.h_meta(), d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return false;
    }
    std::memcpy(&h_unique, sc.h_meta(), sizeof(uint32_t));
    // Coupon-collector gate: at 65536 samples, G <= 250K yields <= 57K uniques;
    // true high-NDV (>= 4M) yields ~65K uniques (> 88%). Require >= 56K uniques to enter A5.
    return (scnt >= 32768ULL) && (static_cast<uint64_t>(h_unique) * 100ULL >= scnt * 85ULL);
}

int32_t SelectAutoVariant(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                          int32_t device_id) {
    if (plan->num_keys == 0u) return TQEX_GAGG_VARIANT_A0_TREE_RLE;
    if (plan->has_limit != 0u) {
        if (plan->order_by_agg_idx != UINT32_MAX) return TQEX_GAGG_VARIANT_A7_BLOOM_TOPK;
        return TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT;
    }
    if (plan->vram_budget_bytes > 0ULL) {
        const uint64_t eff_rows = ctx.active_row_count;
        const uint64_t est_ndv = (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, eff_rows) : eff_rows;
        const uint64_t est_a4 =
            NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL)) * 12ULL +
            eff_rows * 4ULL +
            EstimateAggSoaBytes(ctx.aggs, std::min(est_ndv, eff_rows), false);
        if (est_a4 > plan->vram_budget_bytes) return TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED;
    }
    bool any_seg_null = false;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].seg_has_null != 0u) any_seg_null = true;
    }
    bool any_agg_filter = false;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].has_filter != 0u) any_agg_filter = true;
    }
    if (!any_seg_null && !any_agg_filter && plan->keys[0].d_rle_run_lengths_or_null != nullptr &&
        plan->keys[0].rle_num_runs > 0ULL && plan->d_global_filter_bitmask_or_null == nullptr &&
        !ctx.has_any_distinct) {
        return TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG;
    }
    if (plan->num_keys == 1u && plan->ndv_hint > 0ULL && plan->ndv_hint <= 32ULL &&
        (IsIntegerDType(ctx.keys.cols[0].dtype) || ctx.keys.cols[0].dtype == TQEX_TCR_BOOL)) {
        return TQEX_GAGG_VARIANT_A1_SMEM_DIRECT;
    }
    // Restrict A2_SMEM_SPILL strictly to pure COUNT(*) because A2SmemHeavyHitterKernel places
    // my_partials in global memory doing multiple 64-bit global atomics per row; let A4 fused
    // inline64/128 multi-agg handle low-G non-COUNT(*) aggregates.
    bool pure_count_star = true;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_STAR) {
            pure_count_star = false;
            break;
        }
    }
    const bool prefer_a4_fast_key =
        (BuildInlineKeyPackPlan(ctx.keys).mode == 1u) ||
        (ctx.keys.num_keys == 1u && ctx.keys.cols[0].is_flex_varchar == 1u) ||
        (ctx.keys.num_keys == 1u && ctx.keys.cols[0].is_flex_varchar == 0u &&
         ctx.keys.cols[0].data != nullptr && IsFixed64EncodableDType(ctx.keys.cols[0].dtype));
    if (plan->ndv_hint > 0ULL && plan->ndv_hint <= 192ULL && !ctx.has_any_distinct &&
        pure_count_star && !prefer_a4_fast_key) {
        return TQEX_GAGG_VARIANT_A2_SMEM_SPILL;
    }
    if (!ctx.has_any_distinct && ctx.active_row_count >= 16000000ULL &&
        (plan->ndv_hint >= 4000000ULL || plan->ndv_hint == 0ULL) &&
        (BuildInlineKeyPackPlan(ctx.keys).mode != 0u)) {
        const auto &prof = tqex_hw::GetGpuDeviceProfile(device_id);
        const uint64_t est_ndv = (plan->ndv_hint > 0ULL)
                                     ? std::min<uint64_t>(plan->ndv_hint, ctx.active_row_count)
                                     : std::min<uint64_t>(ctx.active_row_count, 16777216ULL);
        const uint64_t est_ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
        if (EstimateSingleTableGroupByBytes(ctx, est_ht_cap) > prof.L2PartitionTargetBytes() * 4ULL &&
            ConfirmHighNdvViaSample64K(ctx, device_id)) {
            return TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED;
        }
    }
    return TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
}

} // namespace

// ---------------------------------------------------------------------------
// Cross-TU Shared Helpers (declared in grouped_agg_internal.hpp)
// ---------------------------------------------------------------------------

inline int32_t ResetEmptyView(hipStream_t stream, TqexTcrColumnView &v) {
    v.row_count = 0ULL;
    v.has_nulls = 0u;
    if (v.dtype == TQEX_TCR_VARCHAR) {
        v.byte_count = 0ULL;
        if (v.offsets && HipFail(hipMemsetAsync(v.offsets, 0, sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    return TQEX_GAGG_OK;
}

bool MaterializeDeferredLocalDictHashes(hipStream_t stream, const GaggResolvedContext &ctx,
                                        uint32_t key_idx) {
    if (key_idx >= ctx.keys.num_keys) return false;
    const auto *vn_host = ctx.key_host_vnative[key_idx];
    uint64_t *d_dict_h64 = ctx.key_ephemeral_dict_h64_mut[key_idx];
    const uint32_t *d_ld_seg_ids = ctx.key_ephemeral_ld_seg_ids[key_idx];
    const uint32_t *d_ld_prefix = ctx.key_ephemeral_ld_prefix[key_idx];
    const uint32_t num_ld_segs = ctx.key_ephemeral_num_ld_segs[key_idx];
    const uint32_t total_entries = ctx.key_ephemeral_total_entries[key_idx];
    if (!vn_host || !d_dict_h64 || !d_ld_seg_ids || !d_ld_prefix || num_ld_segs == 0u ||
        total_entries == 0u) {
        return false;
    }
    static const bool s_carve_f = []() {
        tqexPreferMaxSharedCarveout(ComputeEphemeralLocalDictHashesKernel<false>);
        return true;
    }();
    (void)s_carve_f;
    const auto vn_view = tqex_gpu_store_internal::MakeVNativeColView(*vn_host);
    const uint32_t sgrid = std::min<uint32_t>(
        kInsertMaxBlocks * 4u, std::max<uint32_t>(1u, (total_entries + 63u) / 64u));
    ComputeEphemeralLocalDictHashesKernel<false><<<sgrid, kEphemHashBlockThreads, 0, stream>>>(
        vn_view, d_ld_seg_ids, d_ld_prefix, num_ld_segs, total_entries, d_dict_h64,
        EphemLocalDictCmsParams{});
    return !HipFail(hipGetLastError());
}

bool MaterializeDeferredLocalDictHashesAndCms(hipStream_t stream, const GaggResolvedContext &ctx,
                                              uint32_t key_idx,
                                              const EphemLocalDictCmsParams &cms) {
    if (key_idx >= ctx.keys.num_keys) return false;
    const auto *vn_host = ctx.key_host_vnative[key_idx];
    uint64_t *d_dict_h64 = ctx.key_ephemeral_dict_h64_mut[key_idx];
    const uint32_t *d_ld_seg_ids = ctx.key_ephemeral_ld_seg_ids[key_idx];
    const uint32_t *d_ld_prefix = ctx.key_ephemeral_ld_prefix[key_idx];
    const uint32_t num_ld_segs = ctx.key_ephemeral_num_ld_segs[key_idx];
    const uint32_t total_entries = ctx.key_ephemeral_total_entries[key_idx];
    if (!vn_host || !d_dict_h64 || !d_ld_seg_ids || !d_ld_prefix || num_ld_segs == 0u ||
        total_entries == 0u || !cms.d_local_weights || !cms.d_cms || !cms.d_hh_slots ||
        !cms.d_hh_hash || !cms.d_hh_lb || !cms.d_hh_occupied || !cms.d_special) {
        return false;
    }
    static const bool s_carve_t = []() {
        tqexPreferMaxSharedCarveout(ComputeEphemeralLocalDictHashesKernel<true>);
        return true;
    }();
    (void)s_carve_t;
    const auto vn_view = tqex_gpu_store_internal::MakeVNativeColView(*vn_host);
    const uint32_t sgrid = std::min<uint32_t>(
        kInsertMaxBlocks * 4u, std::max<uint32_t>(1u, (total_entries + 63u) / 64u));
    ComputeEphemeralLocalDictHashesKernel<true><<<sgrid, kEphemHashBlockThreads, 0, stream>>>(
        vn_view, d_ld_seg_ids, d_ld_prefix, num_ld_segs, total_entries, d_dict_h64, cms);
    return !HipFail(hipGetLastError());
}

int32_t ResolveExtColumnView(
    const TqexTcrColumnView &cv, uint64_t table_rows, int32_t device_id, GaggResolvedContext &ctx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    std::vector<uint8_t> &h_need_ephemeral_hash, bool need_ephemeral_hash, int32_t &flex_idx_out,
    GaggDeviceCol &col_out) {
    return ResolveInputColumn(cv, table_rows, device_id, ctx, h_flex, h_vnative_ptrs,
                              h_need_ephemeral_hash, need_ephemeral_hash, flex_idx_out, col_out);
}

int32_t EvalExtExprToTempView(const TqexExprProgramDesc *prog, const TqexTcrTableDesc *table,
                              int32_t device_id, GaggResolvedContext &ctx,
                              ScratchBudgetTracker &tracker, TqexTcrColumnView &view_out) {
    return EvalExprToTempView(prog, table, device_id, ctx, tracker, view_out);
}

int32_t FinalizeEmptyResult(hipStream_t stream, const GaggResolvedContext &ctx,
                            int32_t executed_variant, TqexGroupAggResultDesc *result) {
    result->out_num_groups = 0ULL;
    result->executed_variant = executed_variant;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    if (result->out_key_cols) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (const int32_t rc = ResetEmptyView(stream, result->out_key_cols[k]); rc != TQEX_GAGG_OK) return rc;
        }
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (const int32_t rc = ResetEmptyView(stream, result->out_agg_cols[a]); rc != TQEX_GAGG_OK) return rc;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    ctx.pending_default_stream_work = false;
    return TQEX_GAGG_OK;
}

int32_t GatherSingleColumnByRowIds(hipStream_t stream, uint8_t *h_meta, const GaggDeviceCol &src,
                                   const uint32_t *d_row_ids, uint64_t out_count,
                                   TqexTcrColumnView *dst_out, ScratchBudgetTracker &tracker) {
    if (!dst_out) return TQEX_GAGG_ERR_INVALID_ARG;
    if (out_count == 0ULL) return ResetEmptyView(stream, *dst_out);

    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(out_count));
    if (src.dtype == TQEX_TCR_VARCHAR) {
        if (!dst_out->offsets) return TQEX_GAGG_ERR_INVALID_ARG;
        const size_t scan_count = static_cast<size_t>(out_count) + 1u;
        size_t temp_bytes = 0u;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, temp_bytes,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        struct VmMeta {
            uint32_t any_null;
            uint32_t _pad;
            unsigned long long total_bytes;
        };
        static_assert(sizeof(VmMeta) == 16u, "VmMeta layout");
        DeviceBuf scratch;
        const size_t need = AlignUp(scan_count * sizeof(uint32_t)) +
                            AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes) + 512u;
        if (!scratch.Alloc(need, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        BumpAlloc ba(scratch.As<uint8_t>(), scratch.bytes);
        auto *d_vm = ba.Alloc<VmMeta>(1u);
        auto *d_lens = ba.Alloc<uint32_t>(scan_count);
        void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        if (!d_vm || !d_lens || !d_temp) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_vm, 0, sizeof(VmMeta), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }

        GatherVarcharMetaKernel<<<grid, kBlockThreads, 0, stream>>>(
            src, d_row_ids, out_count, d_lens, dst_out->lengths, dst_out->valid_bits,
            &d_vm->any_null, &d_vm->total_bytes);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        size_t exec_temp = temp_bytes;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_lens, dst_out->offsets,
                                                scan_count, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }

        VmMeta hm{};
        if (HipFail(hipMemcpyAsync(h_meta, d_vm, sizeof(VmMeta), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&hm, h_meta, sizeof(VmMeta));
        const uint64_t total_bytes = static_cast<uint64_t>(hm.total_bytes);
        if (dst_out->byte_count > 0ULL && total_bytes > dst_out->byte_count) {
            return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
        }
        if (total_bytes > 0ULL && !dst_out->data) return TQEX_GAGG_ERR_INVALID_ARG;

        if (total_bytes > 0ULL) {
            GatherVarcharCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, d_row_ids, dst_out->offsets, d_lens, out_count,
                static_cast<uint8_t *>(dst_out->data));
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = (hm.any_null != 0u) ? 1u : 0u;
        return TQEX_GAGG_OK;
    }

    if (!dst_out->data) return TQEX_GAGG_ERR_INVALID_ARG;
    DeviceBuf flag_buf;
    if (!flag_buf.Alloc(sizeof(uint32_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    auto *d_any_null = flag_buf.As<uint32_t>();
    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        GatherFixedByRowIdsKernel<T><<<grid, kBlockThreads, 0, stream>>>(
            src, d_row_ids, out_count, static_cast<T *>(dst_out->data), dst_out->valid_bits,
            d_any_null);
    };
    switch (src.dtype) {
    case TQEX_TCR_I8:   launch(int8_t{}); break;
    case TQEX_TCR_I16:  launch(int16_t{}); break;
    case TQEX_TCR_I32:  launch(int32_t{}); break;
    case TQEX_TCR_I64:  launch(int64_t{}); break;
    case TQEX_TCR_U8:
    case TQEX_TCR_BOOL: launch(uint8_t{}); break;
    case TQEX_TCR_U16:  launch(uint16_t{}); break;
    case TQEX_TCR_U32:  launch(uint32_t{}); break;
    case TQEX_TCR_U64:  launch(uint64_t{}); break;
    case TQEX_TCR_F32:  launch(float{}); break;
    case TQEX_TCR_F64:  launch(double{}); break;
    case TQEX_TCR_I128: launch(TqexTcrI128{}); break;
    default: return TQEX_GAGG_ERR_UNSUPPORTED;
    }
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    uint32_t h_null = 0u;
    if (HipFail(hipMemcpyAsync(h_meta, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&h_null, h_meta, sizeof(uint32_t));
    dst_out->row_count = out_count;
    dst_out->has_nulls = (h_null != 0u) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

int32_t MaterializeFinalOutputs(hipStream_t stream, uint8_t *h_meta,
                                const GaggResolvedContext &ctx, uint64_t out_groups,
                                const uint32_t *d_rep_rows, const AggSoaSet &soa,
                                const uint32_t *d_selected_gids_or_null, bool use_welford_soa,
                                TqexGroupAggResultDesc *result, ScratchBudgetTracker &tracker,
                                const uint32_t *d_extra_overflow_or_null,
                                const InlineKeyMaterializeView *inline_keys_or_null) {
    if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }
    result->out_num_groups = out_groups;

    if (out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, result->executed_variant, result);
    }

    if (result->d_rep_row_ids_out != nullptr && d_rep_rows != nullptr) {
        if (HipFail(hipMemcpyAsync(result->d_rep_row_ids_out, d_rep_rows,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    // Batch all fixed-width / inline-expr out_key_cols and non-VARCHAR out_agg_cols into
    // a single flag buffer and single hipStreamSynchronize(stream).
    const bool has_out_keys = (result->out_key_cols != nullptr && ctx.keys.num_keys > 0u);
    const size_t key_flag_slots = has_out_keys ? (static_cast<size_t>(ctx.keys.num_keys) * 2u) : 0u;
    const size_t agg_flag_slots = static_cast<size_t>(ctx.aggs.num_aggs) * 2u;
    const size_t flags_count = key_flag_slots + agg_flag_slots;
    DeviceBuf flag_buf;
    if (!flag_buf.Alloc(flags_count * sizeof(uint32_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard flag_sync_guard;
    auto *d_flags = flag_buf.As<uint32_t>(); // [2*i]=any_null, [2*i+1]=overflow
    if (HipFail(hipMemsetAsync(d_flags, 0, flags_count * sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    flag_sync_guard.Arm(stream);
    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    bool any_batched_flag = false;

    if (has_out_keys) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            TqexTcrColumnView *kdst = &result->out_key_cols[k];
            if ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
                const auto &kref = ctx.inline_exprs.key_progs[k];
                if (!kdst->data || kdst->dtype != static_cast<int32_t>(kref.output_dtype)) {
                    return TQEX_GAGG_ERR_INVALID_ARG;
                }
                GatherInlineKeyExprByRowIdsKernel<<<grid, kBlockThreads, 0, stream>>>(
                    kref, d_rep_rows, out_groups, kdst->data, kdst->valid_bits, &d_flags[k * 2u],
                    &d_flags[k * 2u + 1u]);
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                any_batched_flag = true;
                continue;
            }
            const GaggDeviceCol &ksrc = ctx.keys.cols[k];
            if (ksrc.dtype == TQEX_TCR_VARCHAR) {
                const int32_t krc = GatherSingleColumnByRowIds(
                    stream, h_meta, ksrc, d_rep_rows, out_groups, kdst, tracker);
                if (krc != TQEX_GAGG_OK) return krc;
                continue;
            }
            if (!kdst->data) return TQEX_GAGG_ERR_INVALID_ARG;
            const bool can_decode_inline =
                (inline_keys_or_null != nullptr && inline_keys_or_null->d_k0 != nullptr &&
                 (inline_keys_or_null->plan.mode == 1u ||
                  (inline_keys_or_null->plan.mode == 2u && inline_keys_or_null->d_k1 != nullptr)));
            if (can_decode_inline) {
                DecodeInlineKeyColKernel<<<grid, kBlockThreads, 0, stream>>>(
                    ksrc, inline_keys_or_null->plan, k, inline_keys_or_null->d_k0,
                    inline_keys_or_null->d_k1, out_groups, kdst->data, kdst->valid_bits,
                    &d_flags[k * 2u]);
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                any_batched_flag = true;
                continue;
            }
            auto launch_key = [&](auto tag) {
                using T = decltype(tag);
                GatherFixedByRowIdsKernel<T><<<grid, kBlockThreads, 0, stream>>>(
                    ksrc, d_rep_rows, out_groups, static_cast<T *>(kdst->data), kdst->valid_bits,
                    &d_flags[k * 2u]);
            };
            switch (ksrc.dtype) {
            case TQEX_TCR_I8:   launch_key(int8_t{}); break;
            case TQEX_TCR_I16:  launch_key(int16_t{}); break;
            case TQEX_TCR_I32:  launch_key(int32_t{}); break;
            case TQEX_TCR_I64:  launch_key(int64_t{}); break;
            case TQEX_TCR_U8:
            case TQEX_TCR_BOOL: launch_key(uint8_t{}); break;
            case TQEX_TCR_U16:  launch_key(uint16_t{}); break;
            case TQEX_TCR_U32:  launch_key(uint32_t{}); break;
            case TQEX_TCR_U64:  launch_key(uint64_t{}); break;
            case TQEX_TCR_F32:  launch_key(float{}); break;
            case TQEX_TCR_F64:  launch_key(double{}); break;
            case TQEX_TCR_I128: launch_key(TqexTcrI128{}); break;
            default: return TQEX_GAGG_ERR_UNSUPPORTED;
            }
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            any_batched_flag = true;
        }
    }

    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        TqexTcrColumnView *dst = &result->out_agg_cols[a];
        if (IsVarcharMinMaxAgg(ad)) {
            const uint32_t *d_best_rows = soa.ptrs[a].row_id;
            DeviceBuf sel_rows;
            if (d_selected_gids_or_null != nullptr) {
                if (!sel_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
                SelectU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
                    d_best_rows, d_selected_gids_or_null, out_groups, sel_rows.As<uint32_t>());
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                d_best_rows = sel_rows.As<uint32_t>();
            }
            const int32_t vrc = GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_best_rows,
                                                           out_groups, dst, tracker);
            if (vrc != TQEX_GAGG_OK) return vrc;
            continue;
        }

        if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
        FinalizeNonVarcharAggKernel<<<grid, kBlockThreads, 0, stream>>>(
            ad, soa.ptrs[a], d_selected_gids_or_null, out_groups, use_welford_soa ? 1u : 0u,
            dst->data, dst->dtype, dst->valid_bits, &d_flags[key_flag_slots + a * 2u],
            &d_flags[key_flag_slots + a * 2u + 1u]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        any_batched_flag = true;
    }

    const size_t extra_ovf_off = AlignUp(flags_count * sizeof(uint32_t), 16u);
    if (any_batched_flag || d_extra_overflow_or_null != nullptr) {
        uint32_t h_f[(TQEX_GROUPED_AGG_MAX_KEYS + TQEX_GROUPED_AGG_MAX_AGGS) * 2u]{};
        if (any_batched_flag &&
            HipFail(hipMemcpyAsync(h_meta, d_flags, flags_count * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (d_extra_overflow_or_null != nullptr &&
            HipFail(hipMemcpyAsync(h_meta + extra_ovf_off, d_extra_overflow_or_null,
                                   sizeof(uint32_t), hipMemcpyDeviceToHost, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        flag_sync_guard.Disarm();
        ctx.pending_default_stream_work = false;
        if (d_extra_overflow_or_null != nullptr) {
            uint32_t h_extra_ovf = 0u;
            std::memcpy(&h_extra_ovf, h_meta + extra_ovf_off, sizeof(uint32_t));
            if (h_extra_ovf != 0u) {
                PropagateExternalOverflow(stream, ctx);
                return TQEX_GAGG_ERR_OVERFLOW;
            }
        }
        if (any_batched_flag) {
            std::memcpy(h_f, h_meta, flags_count * sizeof(uint32_t));
            if (has_out_keys) {
                for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                    const bool is_inl_k = ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u);
                    if (!is_inl_k && ctx.keys.cols[k].dtype == TQEX_TCR_VARCHAR) continue;
                    if (h_f[k * 2u + 1u] != 0u) {
                        PropagateExternalOverflow(stream, ctx);
                        return TQEX_GAGG_ERR_OVERFLOW;
                    }
                    TqexTcrColumnView *kdst = &result->out_key_cols[k];
                    kdst->row_count = out_groups;
                    kdst->has_nulls = (h_f[k * 2u] != 0u) ? 1u : 0u;
                }
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                const GaggAggDesc &ad = ctx.aggs.aggs[a];
                if (IsVarcharMinMaxAgg(ad)) continue;
                if (h_f[key_flag_slots + a * 2u + 1u] != 0u) {
                    PropagateExternalOverflow(stream, ctx);
                    return TQEX_GAGG_ERR_OVERFLOW;
                }
                TqexTcrColumnView *dst = &result->out_agg_cols[a];
                dst->row_count = out_groups;
                dst->has_nulls = (h_f[key_flag_slots + a * 2u] != 0u) ? 1u : 0u;
            }
        }
    } else {
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        flag_sync_guard.Disarm();
        ctx.pending_default_stream_work = false;
    }

    return TQEX_GAGG_OK;
}

int32_t DispatchResolvedVariant(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                                TqexGroupAggResultDesc *result_inout, int32_t device_id,
                                ScratchBudgetTracker &tracker) {
    int32_t variant = plan->variant_hint;
    if (variant == TQEX_GAGG_VARIANT_AUTO) {
        variant = SelectAutoVariant(ctx, plan, device_id);
    }
    if (variant == TQEX_GAGG_VARIANT_A0_TREE_RLE && plan->num_keys != 0u) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }
    if (variant != TQEX_GAGG_VARIANT_A0_TREE_RLE && plan->num_keys == 0u) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }

    if (ctx.global_filter_all_false && plan->num_keys > 0u &&
        variant != TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream(), ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        const int32_t erc = FinalizeEmptyResult(sc.stream(), ctx, variant, result_inout);
        result_inout->peak_scratch_bytes = tracker.peak_bytes;
        return erc;
    }

    int32_t rc = TQEX_GAGG_ERR_UNSUPPORTED;
    switch (variant) {
    case TQEX_GAGG_VARIANT_A0_TREE_RLE:          rc = RunA0Ungrouped(ctx, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A1_SMEM_DIRECT:       rc = RunDenseDirectSlotPath(ctx, plan, result_inout, device_id, tracker, kA1MaxDomain, TQEX_GAGG_VARIANT_A1_SMEM_DIRECT, true); break;
    case TQEX_GAGG_VARIANT_A2_SMEM_SPILL:        rc = RunA2SmemSpill(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG: rc = RunA3CompressedPreAgg(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A4_GLOBAL_HASH: {
        bool ld_handled = false;
        const int32_t ld_rc = TryRunLocalDictPureCountStar(
            ctx, plan, result_inout, device_id, tracker, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH,
            ld_handled);
        rc = (ld_rc != TQEX_GAGG_OK || ld_handled)
                 ? ld_rc
                 : RunA4GlobalHash(ctx, plan, result_inout, device_id, tracker);
        break;
    }
    case TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED: rc = RunA5RadixPartitioned(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A6_SORT_RADIX257:     rc = RunA6SortRadix257(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A7_BLOOM_TOPK:        rc = RunA7BloomTopK(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT:   rc = RunA8UnorderedLimit(ctx, plan, result_inout, device_id, tracker); break;
    default: return TQEX_GAGG_ERR_INVALID_ARG;
    }
    result_inout->peak_scratch_bytes = tracker.peak_bytes;
    return rc;
}

} // namespace tqex_gagg

// ---------------------------------------------------------------------------
// Host Compiler for Zero-CALL Tiny ALU Inline Evaluator (grouped_agg_tiny_alu.hpp)
// ---------------------------------------------------------------------------
namespace tqex_gagg {
namespace {

TinyMagicDiv64 TinyMakeMagicSigned64(int64_t d) {
    TinyMagicDiv64 m{};
    m.d = static_cast<uint64_t>(d);
    if (d == 1LL) { m.flags = 4u; return m; }
    const uint64_t ad = static_cast<uint64_t>(d);
    if ((ad & (ad - 1ULL)) == 0ULL) {
        for (uint64_t t = ad; t > 1ULL; t >>= 1u) ++m.shift;
        m.flags = 2u; return m;
    }
    constexpr uint64_t kT = 1ULL << 63u;
    const uint64_t anc = kT - 1ULL - (kT % ad);
    uint32_t p = 63u;
    uint64_t q1 = kT / anc, r1 = kT - q1 * anc, q2 = kT / ad, r2 = kT - q2 * ad, delta = 0ULL;
    do {
        ++p; q1 <<= 1u; r1 <<= 1u; if (r1 >= anc) { ++q1; r1 -= anc; }
        q2 <<= 1u; r2 <<= 1u; if (r2 >= ad) { ++q2; r2 -= ad; }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0ULL));
    const int64_t M = static_cast<int64_t>(q2 + 1ULL);
    m.magic = static_cast<uint64_t>(M); m.shift = static_cast<uint8_t>(p - 64u);
    m.flags = (M < 0LL) ? 1u : 0u;
    return m;
}

uint8_t TinyResolveColTag(uint8_t dt, uint8_t fw, uint8_t has_nulls, uint8_t is_u8, const void *vp) {
    if (dt > TQEX_TCR_BOOL) return 0xFFu;
    uint8_t eff = dt;
    if (fw != 0u && dt != TQEX_TCR_F32 && dt != TQEX_TCR_F64) {
        if (tqex_expr::IsSignedIntDType(dt)) {
            eff = (fw == 1u) ? TQEX_TCR_I8 : ((fw == 2u) ? TQEX_TCR_I16
                  : ((fw == 4u) ? TQEX_TCR_I32 : ((fw == 8u) ? TQEX_TCR_I64 : 0xFFu)));
            if (eff == 0xFFu) return 0xFFu;
        } else if (dt == TQEX_TCR_BOOL) {
            if (fw != 1u) return 0xFFu;
        } else {
            const uint8_t nw = (dt == TQEX_TCR_U8) ? 1u : ((dt == TQEX_TCR_U16) ? 2u : ((dt == TQEX_TCR_U32) ? 4u : 8u));
            if (fw != nw) return 0xFFu;
        }
    }
    return (has_nulls == 0u || vp == nullptr) ? eff : static_cast<uint8_t>((is_u8 != 0u ? 32u : 16u) + eff);
}

bool TinyIsLosslessIntWiden(uint8_t s, uint8_t d) {
    if (s == d) return true;
    if (tqex_expr::IsSignedIntDType(s) && tqex_expr::IsSignedIntDType(d)) return d > s;
    if (tqex_expr::IsUnsignedIntDType(s) && tqex_expr::IsUnsignedIntDType(d)) return d > s;
    return (s == TQEX_TCR_U8 && (d == TQEX_TCR_I16 || d == TQEX_TCR_I32 || d == TQEX_TCR_I64)) ||
           (s == TQEX_TCR_U16 && (d == TQEX_TCR_I32 || d == TQEX_TCR_I64)) || (s == TQEX_TCR_U32 && d == TQEX_TCR_I64);
}

bool TinyIsExactF64DivConst(double b) {
    if (!std::isfinite(b)) return false;
    const double ab = std::fabs(b);
    if (ab < 1e-100 || ab > 1e100) return false;
    const uint64_t bits = tqex_semantics::DoubleToBits(ab);
    uint64_t mant = (bits & ((1ULL << 52u) - 1ULL)) | (1ULL << 52u);
    while ((mant & 1ULL) == 0ULL) mant >>= 1u;
    return mant < (1ULL << 49u);
}

bool TryCompileTinyAluProg(const TinyAluSourceProg &src, TinyAluProg &out) {
    out = TinyAluProg{};
    if (!src.prog || !src.meta) return false;
    const TqexExprProgramDesc &p = *src.prog;
    if (p.num_instructions == 0u || p.num_instructions > kTinyMaxInstrs ||
        p.max_live_regs > 8u || p.output_reg >= 8u || p.output_dtype > TQEX_TCR_BOOL ||
        src.num_inputs > kTinyMaxInputs) return false;

    for (uint32_t c = 0u; c < src.num_inputs; ++c) {
        const auto &in = src.inputs[c];
        const void *vp = (in.has_nulls == 0u) ? nullptr
                         : (in.valid_is_u8 != 0u ? static_cast<const void *>(in.valid_u8)
                                                 : static_cast<const void *>(in.valid_bits));
        const uint8_t tag = TinyResolveColTag(in.dtype, in.fixed_width, in.has_nulls, in.valid_is_u8, vp);
        if (tag == 0xFFu) return false;
        out.cols[c] = TinyColPtr{in.data, vp}; out.col_tag[c] = tag;
    }

    uint8_t num_divs = 0u;
    auto add_div = [&](const TinyMagicDiv64 &md, uint8_t &idx_out) -> bool {
        for (uint8_t i = 0u; i < num_divs; ++i) {
            if (out.divs[i].d == md.d && out.divs[i].magic == md.magic &&
                out.divs[i].shift == md.shift && out.divs[i].flags == md.flags) { idx_out = i; return true; }
        }
        if (num_divs >= kTinyMaxDivs) return false;
        idx_out = num_divs; out.divs[num_divs++] = md; return true;
    };

    bool r_const[8]{}, r_cvalid[8]{};
    uint64_t r_cval[8]{};
    uint8_t r_sf64[8]{};
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) {
        const TqexExprInstr &ins = p.instructions[pc];
        if (ins.dst_reg >= 8u || ins.result_type > TQEX_TCR_BOOL) return false;
        const uint8_t dst = ins.dst_reg, s0 = ins.src0_reg, s1 = ins.src1_reg, s2 = ins.src2_reg;
        const uint8_t s0_dt = src.meta->src0_dtype[pc], s1_dt = src.meta->src1_dtype[pc], dt = ins.result_type;
        TinyAluInstr ti{}; ti.dst = dst; ti.s0 = s0; ti.s1 = s1; ti.s2 = s2;
        bool dst_const = false, dst_cvalid = false; uint64_t dst_cval = 0ULL; uint8_t dst_sf64 = 0u;

        switch (ins.opcode) {
        case TQEX_EOP_COLUMN:
            if (s0 >= src.num_inputs) return false;
            ti.op = TINY_COL; ti.s1 = out.col_tag[s0]; break;
        case TQEX_EOP_CONSTANT:
            tqex_expr::EvalConstScalar64(ins, dst_cval, dst_cvalid);
            ti.op = TINY_CONST; ti.imm = dst_cval; ti.aux = dst_cvalid ? 1u : 0u; dst_const = true;
            if (dt == TQEX_TCR_F64 && dst_cvalid) {
                const double dv = tqex_semantics::BitsToDouble(dst_cval);
                if (dv == 0.0 || (std::fabs(dv) >= 1e-100 && std::fabs(dv) <= 1e100)) dst_sf64 = 1u;
            }
            break;
        case TQEX_EOP_REFERENCE:
            if (s0 >= 8u) return false;
            ti.op = TINY_MOV; ti.use_mask = 1u;
            dst_const = r_const[s0]; dst_cval = r_cval[s0]; dst_cvalid = r_cvalid[s0]; dst_sf64 = r_sf64[s0]; break;
        case TQEX_EOP_ADD: case TQEX_EOP_SUBTRACT: case TQEX_EOP_MULTIPLY:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.use_mask = 3u;
            if (tqex_expr::IsSignedIntDType(dt)) {
                ti.op = (ins.opcode == TQEX_EOP_ADD) ? TINY_ADD_S
                        : ((ins.opcode == TQEX_EOP_SUBTRACT) ? TINY_SUB_S : TINY_MUL_S);
                ti.aux = (dt == TQEX_TCR_I64) ? 0u : ((dt == TQEX_TCR_I32) ? 1u : ((dt == TQEX_TCR_I16) ? 2u : 3u));
            } else if (dt == TQEX_TCR_F64) {
                ti.op = TINY_F64_ARITH; ti.aux = (ins.opcode == TQEX_EOP_ADD) ? 0u : ((ins.opcode == TQEX_EOP_SUBTRACT) ? 1u : 2u);
                if (r_sf64[s0] == 1u && r_sf64[s1] == 1u) dst_sf64 = 2u;
            } else return false;
            break;
        case TQEX_EOP_DECIMAL_ADD: case TQEX_EOP_DECIMAL_SUBTRACT: case TQEX_EOP_DECIMAL_MULTIPLY: {
            if (s0 >= 8u || s1 >= 8u) return false;
            const uint32_t w = tqex_expr::ResolveDecimalWidth(ins.aux_u8, ins.imm_i64, (dt == TQEX_TCR_I32) ? 9u : 18u);
            if (w == 0u || w > 18u) return false;
            uint64_t ma = tqex_semantics::Pow10U64(w) - 1ULL;
            if (dt == TQEX_TCR_I32 && ma > static_cast<uint64_t>(INT32_MAX)) ma = static_cast<uint64_t>(INT32_MAX);
            ti.op = (ins.opcode == TQEX_EOP_DECIMAL_ADD) ? TINY_ADD_S
                    : ((ins.opcode == TQEX_EOP_DECIMAL_SUBTRACT) ? TINY_SUB_S : TINY_MUL_S);
            ti.aux = 4u; ti.imm = ma; ti.use_mask = 3u; break;
        }
        case TQEX_EOP_DIVIDE: {
            if (s0 >= 8u || s1 >= 8u || dt != TQEX_TCR_F64 || s0_dt != TQEX_TCR_F64 || s1_dt != TQEX_TCR_F64 ||
                !r_const[s1] || !r_cvalid[s1] || r_sf64[s0] == 0u) return false;
            const double b = tqex_semantics::BitsToDouble(r_cval[s1]);
            if (!TinyIsExactF64DivConst(b)) return false;
            TinyMagicDiv64 fd{}; fd.d = r_cval[s1];
            uint8_t didx = 0u;
            if (!add_div(fd, didx)) return false;
            ti.op = TINY_F64_DIV_K; ti.aux = didx; ti.imm = tqex_semantics::DoubleToBits(1.0 / b); ti.use_mask = 3u;
            if (r_const[s0] && r_cvalid[s0]) {
                const double q = tqex_semantics::CanonicalizeF64(tqex_semantics::BitsToDouble(r_cval[s0]) / b);
                dst_const = true; dst_cvalid = true; dst_cval = tqex_semantics::DoubleToBits(q);
                ti.op = TINY_CONST; ti.imm = dst_cval; ti.aux = 1u; ti.use_mask = 0u;
            }
            break;
        }
        case TQEX_EOP_INT_DIV: case TQEX_EOP_MOD: {
            if (s0 >= 8u || s1 >= 8u || !r_const[s1] || !r_cvalid[s1]) return false;
            const bool ok_u = (dt == TQEX_TCR_U8 || dt == TQEX_TCR_U16 || dt == TQEX_TCR_U32);
            if (!tqex_expr::IsSignedIntDType(dt) && !ok_u) return false;
            const int64_t d = static_cast<int64_t>(r_cval[s1]);
            uint8_t didx = 0u;
            if (d <= 0LL || !add_div(TinyMakeMagicSigned64(d), didx)) return false;
            ti.op = (ins.opcode == TQEX_EOP_INT_DIV) ? TINY_SDIV_K : TINY_SMOD_K;
            ti.aux = didx; ti.use_mask = 3u; break;
        }
        case TQEX_EOP_EQUAL: case TQEX_EOP_NOT_EQUAL: case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL: case TQEX_EOP_GREATER_THAN: case TQEX_EOP_GREATER_THAN_OR_EQUAL:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = tqex_expr::IsSignedIntDType(s0_dt) ? TINY_CMP_S
                    : ((tqex_expr::IsUnsignedIntDType(s0_dt) || s0_dt == TQEX_TCR_BOOL) ? TINY_CMP_U
                       : ((s0_dt == TQEX_TCR_F64) ? TINY_CMP_F64 : 0xFFu));
            if (ti.op == 0xFFu) return false;
            ti.aux = static_cast<uint8_t>(ins.opcode - TQEX_EOP_EQUAL); ti.use_mask = 3u; break;
        case TQEX_EOP_AND: case TQEX_EOP_OR:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = (ins.opcode == TQEX_EOP_AND) ? TINY_AND : TINY_OR; ti.use_mask = 3u; break;
        case TQEX_EOP_NOT:
            if (s0 >= 8u) return false;
            ti.op = TINY_NOT; ti.use_mask = 1u; break;
        case TQEX_EOP_IS_NULL: case TQEX_EOP_IS_NOT_NULL: case TQEX_EOP_IS_TRUE:
        case TQEX_EOP_IS_FALSE: case TQEX_EOP_IS_NOT_TRUE: case TQEX_EOP_IS_NOT_FALSE:
            if (s0 >= 8u) return false;
            ti.op = TINY_NULL_TEST; ti.use_mask = 1u;
            ti.aux = (ins.opcode == TQEX_EOP_IS_NULL) ? 0u : ((ins.opcode == TQEX_EOP_IS_NOT_NULL) ? 1u
                     : static_cast<uint8_t>(2u + (ins.opcode - TQEX_EOP_IS_TRUE)));
            break;
        case TQEX_EOP_CASE_WHEN:
            if (s0 >= 8u || s1 >= 8u || s2 >= 8u) return false;
            ti.op = TINY_CASE; ti.use_mask = 0x80u;
            if (r_sf64[s1] != 0u && r_sf64[s2] != 0u) dst_sf64 = std::max(r_sf64[s1], r_sf64[s2]);
            break;
        case TQEX_EOP_COALESCE:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = TINY_COALESCE; ti.use_mask = 0x80u;
            if (r_sf64[s0] != 0u && r_sf64[s1] != 0u) dst_sf64 = std::max(r_sf64[s0], r_sf64[s1]);
            break;
        case TQEX_EOP_NEG: case TQEX_EOP_ABS:
            if (s0 >= 8u) return false;
            ti.op = TINY_UNARY_S; ti.use_mask = 1u;
            if (tqex_expr::IsSignedIntDType(dt)) {
                ti.aux = (ins.opcode == TQEX_EOP_NEG) ? 0u : 1u;
                ti.imm = static_cast<uint64_t>(tqex_expr::SignedMinFor(dt));
            } else if (dt == TQEX_TCR_F64) { ti.aux = (ins.opcode == TQEX_EOP_NEG) ? 2u : 3u; dst_sf64 = r_sf64[s0]; }
            else return false;
            break;
        case TQEX_EOP_CAST: case TQEX_EOP_TRY_CAST: {
            if (s0 >= 8u) return false;
            const bool is_try = (ins.opcode == TQEX_EOP_TRY_CAST);
            ti.use_mask = 1u;
            if ((ins.flags & tqex_expr_cast::kLogicalCast) != 0u) {
                const auto sp = tqex_expr_cast::Decode(ins.imm_u64);
                if (sp.src >= tqex_expr_cast::DATE || sp.dst >= tqex_expr_cast::DATE) return false;
                if (sp.src == tqex_expr_cast::DECIMAL && dt == TQEX_TCR_F64 && sp.src_scale <= 18u) {
                    const int64_t div_i = static_cast<int64_t>(tqex_semantics::Pow10U64(sp.src_scale));
                    dst_sf64 = 1u;
                    if (r_const[s0] && r_cvalid[s0]) {
                        const int64_t v = static_cast<int64_t>(r_cval[s0]);
                        const double dv = (sp.src_scale == 0u) ? static_cast<double>(v)
                                          : (static_cast<double>(v / div_i) + static_cast<double>(v % div_i) / static_cast<double>(div_i));
                        dst_const = true; dst_cvalid = true; dst_cval = tqex_semantics::DoubleToBits(dv);
                        ti.op = TINY_CONST; ti.imm = dst_cval; ti.aux = 1u; ti.use_mask = 0u;
                    } else {
                        uint8_t didx = 0u;
                        if (sp.src_scale > 0u && !add_div(TinyMakeMagicSigned64(div_i), didx)) return false;
                        ti.op = TINY_CAST_DEC_F64; ti.s1 = sp.src_scale > 0u ? 1u : 0u; ti.aux = didx;
                        ti.imm = tqex_semantics::DoubleToBits(1.0 / static_cast<double>(div_i));
                    }
                } else if (sp.dst == tqex_expr_cast::DECIMAL && !tqex_expr::IsFloatDType(s0_dt) &&
                           s0_dt != TQEX_TCR_BOOL && sp.src_scale <= sp.dst_scale &&
                           sp.dst_width >= 1u && sp.dst_width <= 18u) {
                    const uint32_t diff = static_cast<uint32_t>(sp.dst_scale - sp.src_scale);
                    const uint64_t scale_m = (diff > 18u) ? 0ULL : tqex_semantics::Pow10U64(diff);
                    const int64_t lim_i = static_cast<int64_t>(tqex_semantics::Pow10U64(sp.dst_width));
                    bool folded = false;
                    if (r_const[s0] && r_cvalid[s0]) {
                        const bool is_u = tqex_expr::IsUnsignedIntDType(s0_dt);
                        bool ok = (!is_u || r_cval[s0] <= static_cast<uint64_t>(INT64_MAX));
                        int64_t sc = static_cast<int64_t>(r_cval[s0]);
                        if (ok && scale_m != 1ULL) {
                            if (scale_m == 0ULL) { ok = (sc == 0LL); sc = 0LL; }
                            else ok = tqex_semantics::CheckedMulI64(sc, static_cast<int64_t>(scale_m), sc);
                        }
                        if (ok && sc > -lim_i && sc < lim_i) {
                            dst_const = true; dst_cvalid = true; dst_cval = static_cast<uint64_t>(sc);
                            ti.op = TINY_CONST; ti.imm = dst_cval; ti.aux = 1u; ti.use_mask = 0u; folded = true;
                        }
                    }
                    if (!folded) {
                        TinyMagicDiv64 lim{}; lim.d = static_cast<uint64_t>(lim_i);
                        uint8_t didx = 0u;
                        if (!add_div(lim, didx)) return false;
                        ti.op = TINY_CAST_INT_DEC; ti.s1 = tqex_expr::IsUnsignedIntDType(s0_dt) ? 1u : 0u;
                        ti.s2 = is_try ? 1u : 0u; ti.aux = didx; ti.imm = scale_m;
                    }
                } else if (sp.src == tqex_expr_cast::DECIMAL && sp.dst == tqex_expr_cast::NUMBER &&
                           dt == TQEX_TCR_I64 && sp.src_scale == 0u) {
                    ti.op = TINY_MOV; dst_const = r_const[s0]; dst_cval = r_cval[s0]; dst_cvalid = r_cvalid[s0];
                } else return false;
            } else {
                if (is_try) return false;
                if (TinyIsLosslessIntWiden(s0_dt, dt)) {
                    ti.op = TINY_MOV; dst_const = r_const[s0]; dst_cval = r_cval[s0]; dst_cvalid = r_cvalid[s0];
                } else if (dt == TQEX_TCR_F64 && s0_dt <= TQEX_TCR_BOOL) {
                    dst_sf64 = (s0_dt != TQEX_TCR_F64) ? 1u : r_sf64[s0];
                    ti.op = TINY_CAST_TO_F64;
                    ti.aux = tqex_expr::IsSignedIntDType(s0_dt) ? 0u
                             : ((s0_dt == TQEX_TCR_F32) ? 2u : ((s0_dt == TQEX_TCR_F64) ? 3u : 1u));
                    if (r_const[s0] && r_cvalid[s0]) {
                        const uint64_t raw = r_cval[s0];
                        const double dv = (ti.aux == 0u) ? static_cast<double>(static_cast<int64_t>(raw))
                                          : ((ti.aux == 2u) ? static_cast<double>(tqex_semantics::BitsToFloat(static_cast<uint32_t>(raw)))
                                             : ((ti.aux == 3u) ? tqex_semantics::BitsToDouble(raw) : static_cast<double>(raw)));
                        dst_const = true; dst_cvalid = true; dst_cval = tqex_semantics::DoubleToBits(dv);
                        ti.op = TINY_CONST; ti.imm = dst_cval; ti.aux = 1u; ti.use_mask = 0u;
                    }
                } else if (tqex_expr::IsIntegerDType(s0_dt) && tqex_expr::IsIntegerDType(dt)) {
                    ti.op = TINY_CAST_INT_CHK; ti.s1 = tqex_expr::IsSignedIntDType(s0_dt) ? 1u : 0u; ti.aux = dt;
                } else return false;
            }
            break;
        }
        default: return false;
        }
        out.instrs[pc] = ti; r_const[dst] = dst_const; r_cval[dst] = dst_cval; r_cvalid[dst] = dst_cvalid; r_sf64[dst] = dst_sf64;
    }
    out.num_instrs = p.num_instructions; out.output_reg = p.output_reg;
    out.output_dtype = p.output_dtype; out.active = 1u;
    return true;
}

bool TinyPopulateAggMeta(const GaggAggDesc &ad, bool is_inline, TinyAggColMeta &m) {
    m = TinyAggColMeta{};
    if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY || ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT ||
        IsVarOrStdOp(ad.agg_op)) return false;
    m.agg_op = static_cast<uint8_t>(ad.agg_op); m.is_int_avg = ad.is_int_avg;
    m.is_inline_expr = is_inline ? 1u : 0u; m.has_filter = ad.has_filter;
    m.filter_bits = ad.filter_bits; m.col_tag = 0xFFu;
    if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) return true;
    m.dtype = static_cast<uint8_t>(ad.val_col.dtype);
    if (is_inline) return m.dtype <= TQEX_TCR_BOOL;
    if (ad.val_col.is_flex_varchar != 0u || (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col))) return false;
    const void *vp = (ad.val_col.has_nulls == 0u) ? nullptr
                     : (ad.val_col.valid_is_u8 != 0u ? static_cast<const void *>(ad.val_col.valid_u8)
                                                     : static_cast<const void *>(ad.val_col.valid_bits));
    m.col_tag = TinyResolveColTag(m.dtype, ad.val_col.fixed_width, ad.val_col.has_nulls, ad.val_col.valid_is_u8, vp);
    if (m.col_tag == 0xFFu) return false;
    m.data = ad.val_col.data; m.valid = vp;
    return true;
}

bool TryBuildTinyAluA0Plan(const GaggResolvedContext &ctx, const std::vector<InlineStageItem> &items,
                           TinyAluA0Plan &plan_out) {
    plan_out = TinyAluA0Plan{};
    if (ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kTinyMaxAggs) return false;
    auto find_src = [&](const tqex_expr_inline::ExprInlineProgramRef *ref, TinyAluSourceProg &sp) -> bool {
        for (const auto &it : items) {
            if (it.dst_ref == ref) {
                sp = TinyAluSourceProg{it.prog, &it.meta, it.inputs.empty() ? nullptr : it.inputs.data(),
                                       static_cast<uint32_t>(it.inputs.size())};
                return true;
            }
        }
        return false;
    };
    if (ctx.has_inline_filter) {
        TinyAluSourceProg sp{};
        if (!find_src(&ctx.inline_exprs.filter_prog, sp) || !TryCompileTinyAluProg(sp, plan_out.filter_prog)) return false;
        plan_out.has_filter = 1u;
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (!TinyPopulateAggMeta(ctx.aggs.aggs[a], is_ia, plan_out.aggs[a])) return false;
        if (is_ia) {
            TinyAluSourceProg sp{};
            if (!find_src(&ctx.inline_exprs.agg_progs[a], sp) || !TryCompileTinyAluProg(sp, plan_out.agg_progs[a])) return false;
            plan_out.inline_agg_mask |= (1u << a);
        }
    }
    plan_out.num_aggs = ctx.aggs.num_aggs;
    return (plan_out.has_filter != 0u) || (plan_out.inline_agg_mask != 0u);
}

bool TryBuildTinyAluA4Plan(const GaggResolvedContext &ctx, const std::vector<InlineStageItem> &items,
                           TinyAluA4Plan &h_plan) {
    h_plan = TinyAluA4Plan{};
    if (ctx.has_any_distinct || ctx.has_any_var || ctx.keys.num_keys == 0u ||
        ctx.keys.num_keys > 2u || ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kTinyMaxAggs) return false;
    auto find_src = [&](const tqex_expr_inline::ExprInlineProgramRef *ref, TinyAluSourceProg &sp) -> bool {
        for (const auto &it : items) {
            if (it.dst_ref == ref) {
                sp = TinyAluSourceProg{it.prog, &it.meta, it.inputs.empty() ? nullptr : it.inputs.data(),
                                       static_cast<uint32_t>(it.inputs.size())};
                return true;
            }
        }
        return false;
    };
    h_plan.num_aggs = ctx.aggs.num_aggs; h_plan.coal_agg_idx = -1;
    if (ctx.has_inline_filter) {
        TinyAluSourceProg sp{};
        if (!find_src(&ctx.inline_exprs.filter_prog, sp) || !TryCompileTinyAluProg(sp, h_plan.filter_prog)) return false;
        h_plan.has_filter = 1u;
    }
    bool inline_pair32 = false, allow_null_key = false;
    if (ctx.keys.num_keys == 1u) {
        if ((ctx.inline_exprs.inline_key_mask & 1u) != 0u) {
            TinyAluSourceProg sp{};
            if (!find_src(&ctx.inline_exprs.key_progs[0], sp) || !TryCompileTinyAluProg(sp, h_plan.key_prog) ||
                !IsFixed64EncodableDType(static_cast<int32_t>(h_plan.key_prog.output_dtype))) return false;
            h_plan.has_key_expr = 1u; allow_null_key = true;
        } else {
            const GaggDeviceCol &c0 = ctx.keys.cols[0];
            if (c0.is_flex_varchar != 0u || !IsFixed64EncodableDType(c0.dtype)) return false;
            const void *vp = (c0.has_nulls == 0u) ? nullptr
                             : (c0.valid_is_u8 != 0u ? static_cast<const void *>(c0.valid_u8)
                                                     : static_cast<const void *>(c0.valid_bits));
            h_plan.key0_tag = TinyResolveColTag(static_cast<uint8_t>(c0.dtype), c0.fixed_width, c0.has_nulls, c0.valid_is_u8, vp);
            if (h_plan.key0_tag == 0xFFu) return false;
            h_plan.key0_ptr = TinyColPtr{c0.data, vp}; h_plan.key0_dtype = static_cast<uint8_t>(c0.dtype);
            allow_null_key = (c0.has_nulls != 0u);
        }
    } else if (ctx.inline_exprs.inline_key_mask == 0u &&
               CanUseSimpleFixedInline64Key(ctx.keys, inline_pair32) && inline_pair32) {
        const GaggDeviceCol &c0 = ctx.keys.cols[0], &c1 = ctx.keys.cols[1];
        h_plan.key0_tag = TinyResolveColTag(static_cast<uint8_t>(c0.dtype), c0.fixed_width, 0u, 0u, nullptr);
        h_plan.key1_tag = TinyResolveColTag(static_cast<uint8_t>(c1.dtype), c1.fixed_width, 0u, 0u, nullptr);
        if (h_plan.key0_tag == 0xFFu || h_plan.key1_tag == 0xFFu) return false;
        h_plan.key0_ptr = TinyColPtr{c0.data, nullptr}; h_plan.key1_ptr = TinyColPtr{c1.data, nullptr};
        h_plan.key0_dtype = static_cast<uint8_t>(c0.dtype); h_plan.key1_dtype = static_cast<uint8_t>(c1.dtype);
        h_plan.is_pair32 = 1u;
    } else return false;
    h_plan.allow_null_key = allow_null_key ? 1u : 0u;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (ad.has_filter != 0u) return false;
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (!TinyPopulateAggMeta(ad, is_ia, h_plan.aggs[a])) return false;
        if (is_ia) {
            TinyAluSourceProg sp{};
            if (!find_src(&ctx.inline_exprs.agg_progs[a], sp) || !TryCompileTinyAluProg(sp, h_plan.agg_progs[a])) return false;
            h_plan.inline_agg_mask |= (1u << a);
        }
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) h_plan.cstar_mask |= static_cast<uint8_t>(1u << a);
        else if (h_plan.coal_agg_idx < 0 &&
                 (ad.agg_op == TQEX_GAGG_OP_COUNT || ad.agg_op == TQEX_GAGG_OP_SUM_I128 ||
                  ad.agg_op == TQEX_GAGG_OP_SUM_F64 || ad.agg_op == TQEX_GAGG_OP_AVG)) {
            h_plan.coal_agg_idx = static_cast<int8_t>(a);
        }
    }
    return (h_plan.has_filter != 0u) || (h_plan.has_key_expr != 0u) || (h_plan.inline_agg_mask != 0u);
}

} // namespace
} // namespace tqex_gagg

// ---------------------------------------------------------------------------
// Public C ABI Entrypoints
// ---------------------------------------------------------------------------

extern "C" uint32_t tqex_grouped_agg_v2_abi_version_v1(void) {
    return TQEX_GROUPED_AGG_V2_ABI_VERSION;
}

extern "C" int32_t tqex_grouped_agg_v2_eval_v1(const TqexTcrTableDesc *input_table,
                                               const TqexGroupAggPlanDesc *plan,
                                               TqexGroupAggResultDesc *result_inout,
                                               int32_t device_id) {
    using namespace tqex_gagg;
    if (!input_table || !plan || !result_inout) return TQEX_GAGG_ERR_INVALID_ARG;

    result_inout->out_num_groups = 0ULL;
    result_inout->executed_variant = TQEX_GAGG_VARIANT_AUTO;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = 0ULL;

    ScratchBudgetTracker tracker{};
    tracker.budget_bytes = plan->vram_budget_bytes;

    GaggResolvedContext ctx{};
    const int32_t vrc = ValidateAndResolvePlan(input_table, plan, result_inout, device_id, ctx,
                                               tracker);
    if (vrc != TQEX_GAGG_OK) return vrc;
    return DispatchResolvedVariant(ctx, plan, result_inout, device_id, tracker);
}

extern "C" int32_t tqex_grouped_agg_v2_eval_fused_v1(
    const TqexTcrTableDesc *input_table, const TqexGroupAggPlanDesc *plan,
    const TqexGroupFusedExprInput *fused_expr_or_null, TqexGroupAggResultDesc *result_inout,
    int32_t device_id) {
    using namespace tqex_gagg;
    if (!input_table || !plan || !result_inout) return TQEX_GAGG_ERR_INVALID_ARG;
    if (fused_expr_or_null != nullptr && fused_expr_or_null->flags != 0u) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > TQEX_GROUPED_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TQEX_GROUPED_AGG_MAX_AGGS) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > 0u && !plan->keys) return TQEX_GAGG_ERR_INVALID_ARG;
    if (!plan->aggs || !result_inout->out_agg_cols) return TQEX_GAGG_ERR_INVALID_ARG;
    if (input_table->num_cols > 0u && !input_table->cols) return TQEX_GAGG_ERR_INVALID_ARG;
    if (input_table->row_count >= static_cast<uint64_t>(kEmptyRowId)) return TQEX_GAGG_ERR_OVERFLOW;
    if (plan->variant_hint < TQEX_GAGG_VARIANT_AUTO ||
        plan->variant_hint > TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }

    // Collect effective filter / key / agg expression programs & custom column arrays.
    const TqexExprProgramDesc *fprog =
        fused_expr_or_null ? fused_expr_or_null->filter_prog_or_null : nullptr;
    const TqexTcrColumnView *fcols =
        (fused_expr_or_null && fused_expr_or_null->filter_cols_or_null)
            ? fused_expr_or_null->filter_cols_or_null
            : input_table->cols;
    const uint32_t fnum_cols =
        (fused_expr_or_null && fused_expr_or_null->filter_cols_or_null)
            ? fused_expr_or_null->num_filter_cols
            : input_table->num_cols;

    const TqexExprProgramDesc *kprogs[TQEX_GROUPED_AGG_MAX_KEYS]{};
    const TqexTcrColumnView *kcols[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint32_t knum_cols[TQEX_GROUPED_AGG_MAX_KEYS]{};
    bool any_key_expr = false;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (fused_expr_or_null && fused_expr_or_null->key_progs_or_null &&
            fused_expr_or_null->key_progs_or_null[k] != nullptr) {
            kprogs[k] = fused_expr_or_null->key_progs_or_null[k];
            const bool custom = fused_expr_or_null->key_prog_cols_or_null &&
                                fused_expr_or_null->key_prog_cols_or_null[k] != nullptr;
            kcols[k] = custom ? fused_expr_or_null->key_prog_cols_or_null[k] : input_table->cols;
            knum_cols[k] = (custom && fused_expr_or_null->key_prog_num_cols_or_null)
                               ? fused_expr_or_null->key_prog_num_cols_or_null[k]
                               : input_table->num_cols;
            any_key_expr = true;
        } else if (plan->keys[k].is_expr != 0u) {
            kprogs[k] = plan->keys[k].expr_program_or_null;
            kcols[k] = input_table->cols;
            knum_cols[k] = input_table->num_cols;
            any_key_expr = true;
        }
        if (kprogs[k] != nullptr && kprogs[k]->collation_is_non_binary != 0u) {
            return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        }
    }

    const TqexExprProgramDesc *aprogs[TQEX_GROUPED_AGG_MAX_AGGS]{};
    const TqexTcrColumnView *acols[TQEX_GROUPED_AGG_MAX_AGGS]{};
    uint32_t anum_cols[TQEX_GROUPED_AGG_MAX_AGGS]{};
    bool any_agg_expr = false;
    bool any_var = false;
    bool any_distinct = false;
    bool any_agg_filter = false;
    bool any_val_transform = false;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TqexGroupAggSpec &as = plan->aggs[a];
        if (as.agg_op < TQEX_GAGG_OP_COUNT_STAR || as.agg_op > TQEX_GAGG_OP_STDDEV_POP) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        if (as.val_transform > TQEX_GAGG_VAL_VARCHAR_OCTET_LEN) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR && as.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        if (as.val_transform != TQEX_GAGG_VAL_IDENTITY) any_val_transform = true;
        if (as.collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (IsVarOrStdOp(as.agg_op)) any_var = true;
        if (as.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) any_distinct = true;
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr &&
            input_table->row_count > 0ULL) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) {
            any_agg_filter = true;
        }
        if (as.agg_op != TQEX_GAGG_OP_COUNT_STAR) {
            if (fused_expr_or_null && fused_expr_or_null->agg_progs_or_null &&
                fused_expr_or_null->agg_progs_or_null[a] != nullptr) {
                aprogs[a] = fused_expr_or_null->agg_progs_or_null[a];
                const bool custom = fused_expr_or_null->agg_prog_cols_or_null &&
                                    fused_expr_or_null->agg_prog_cols_or_null[a] != nullptr;
                acols[a] =
                    custom ? fused_expr_or_null->agg_prog_cols_or_null[a] : input_table->cols;
                anum_cols[a] = (custom && fused_expr_or_null->agg_prog_num_cols_or_null)
                                   ? fused_expr_or_null->agg_prog_num_cols_or_null[a]
                                   : input_table->num_cols;
                any_agg_expr = true;
            } else if (as.has_expr_input != 0u) {
                aprogs[a] = as.expr_input_or_null;
                acols[a] = input_table->cols;
                anum_cols[a] = input_table->num_cols;
                any_agg_expr = true;
            }
            if (aprogs[a] != nullptr && aprogs[a]->collation_is_non_binary != 0u) {
                return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
            }
        }
    }
    if (fprog != nullptr) {
        if (fprog->collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (fprog->output_dtype != TQEX_TCR_BOOL) return TQEX_GAGG_ERR_INVALID_ARG;
    }

    // Fast pass-through when there are no inline expressions at all.
    if (fprog == nullptr && !any_key_expr && !any_agg_expr &&
        (fused_expr_or_null == nullptr ||
         (fused_expr_or_null->d_overflow_flag_or_null == nullptr &&
          fused_expr_or_null->stream_or_null == nullptr))) {
        return tqex_grouped_agg_v2_eval_v1(input_table, plan, result_inout, device_id);
    }

    if (const int32_t drc = ValidateDevice(device_id); drc != TQEX_GAGG_OK) return drc;

    result_inout->out_num_groups = 0ULL;
    result_inout->executed_variant = TQEX_GAGG_VARIANT_AUTO;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = 0ULL;

    ScratchBudgetTracker tracker{};
    tracker.budget_bytes = plan->vram_budget_bytes;

    const uint64_t rows = input_table->row_count;
    tqex_expr::ExprProgramMeta dummy_meta{};
    const bool fprog_inline =
        (fprog != nullptr) &&
        tqex_expr_inline::CanInlineEvalFixedProgram(fprog, fcols, fnum_cols, rows, dummy_meta);

    bool kprog_inline[TQEX_GROUPED_AGG_MAX_KEYS]{};
    bool all_keys_f2_ok = (plan->num_keys >= 1u && plan->num_keys <= 2u);
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (kprogs[k] != nullptr) {
            kprog_inline[k] = tqex_expr_inline::CanInlineEvalFixedProgram(
                kprogs[k], kcols[k], knum_cols[k], rows, dummy_meta);
            if (!kprog_inline[k] ||
                !IsFixed64EncodableDType(static_cast<int32_t>(kprogs[k]->output_dtype))) {
                all_keys_f2_ok = false;
            }
        } else {
            if (plan->keys[k].col_idx >= input_table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
            const TqexTcrColumnView &cv = input_table->cols[plan->keys[k].col_idx];
            if ((cv.storage_kind != TQEX_TCR_STORAGE_FLAT &&
                 cv.storage_kind != TQEX_TCR_STORAGE_FIXED_COMP_REF) ||
                !IsFixed64EncodableDType(cv.dtype)) {
                all_keys_f2_ok = false;
            }
        }
    }

    bool aprog_inline[TQEX_GROUPED_AGG_MAX_AGGS]{};
    bool any_varchar_mm_agg = false;
    bool any_rowid_mm_agg = false;
    bool any_flex_count_agg = false;
    bool any_inline_distinct = false;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TqexGroupAggSpec &as = plan->aggs[a];
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR) continue;
        if (aprogs[a] != nullptr) {
            aprog_inline[a] = tqex_expr_inline::CanInlineEvalFixedProgram(
                aprogs[a], acols[a], anum_cols[a], rows, dummy_meta);
            if (as.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) any_inline_distinct = true;
        } else {
            if (as.value_col_idx >= input_table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
            const TqexTcrColumnView &cv = input_table->cols[as.value_col_idx];
            if (IsMinMaxOp(as.agg_op)) {
                if (cv.dtype == TQEX_TCR_VARCHAR && as.val_transform == TQEX_GAGG_VAL_IDENTITY) {
                    any_varchar_mm_agg = true;
                } else if (cv.dtype == TQEX_TCR_I128) {
                    any_rowid_mm_agg = true;
                }
            } else if (as.agg_op == TQEX_GAGG_OP_COUNT &&
                       (cv.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
                        cv.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF)) {
                any_flex_count_agg = true;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Path F1: Ungrouped A0 Single-Pass Register-Fused E3 Evaluation
    // -----------------------------------------------------------------------
    if (plan->num_keys == 0u) {
        if (plan->variant_hint != TQEX_GAGG_VARIANT_AUTO &&
            plan->variant_hint != TQEX_GAGG_VARIANT_A0_TREE_RLE) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        const bool can_f1 = !any_distinct && !any_varchar_mm_agg && !any_val_transform &&
                            (fprog == nullptr || fprog_inline) &&
                            (fprog_inline || any_agg_expr);
        if (can_f1) {
            GaggResolvedContext f1_ctx{};
            f1_ctx.row_count = rows;
            f1_ctx.active_row_count = rows;
            f1_ctx.keys.num_keys = 0u;
            f1_ctx.aggs.num_aggs = plan->num_aggs;
            f1_ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;
            f1_ctx.d_external_overflow_flag =
                fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;
            f1_ctx.caller_stream =
                fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null)
                                   : nullptr;

            std::vector<InlineStageItem> stage_items;
            bool stage_ok = true;
            if (fprog != nullptr) {
                if (PrepareInlineStageItem(fprog, fcols, fnum_cols, rows, device_id, f1_ctx,
                                           &f1_ctx.inline_exprs.filter_prog, stage_items) ==
                    TQEX_GAGG_OK) {
                    f1_ctx.has_inline_filter = true;
                } else {
                    stage_ok = false;
                }
            }
            std::vector<GaggFlexVarcharRef> h_flex;
            std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> h_vn;
            std::vector<uint8_t> h_need_eh;
            for (uint32_t a = 0u; a < plan->num_aggs && stage_ok; ++a) {
                const TqexGroupAggSpec &as = plan->aggs[a];
                GaggAggDesc &ad = f1_ctx.aggs.aggs[a];
                ad = GaggAggDesc{};
                ad.agg_op = as.agg_op;
                ad.distinct_tier_hint = as.distinct_tier_hint;
                ad.has_filter =
                    (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
                ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;
                if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR) continue;

                if (aprogs[a] != nullptr) {
                    if (aprog_inline[a] &&
                        PrepareInlineStageItem(aprogs[a], acols[a], anum_cols[a], rows, device_id,
                                               f1_ctx, &f1_ctx.inline_exprs.agg_progs[a],
                                               stage_items) == TQEX_GAGG_OK) {
                        f1_ctx.inline_exprs.inline_agg_mask |= (1u << a);
                        f1_ctx.has_inline_agg_expr = true;
                        ad.val_col.dtype = static_cast<int32_t>(aprogs[a]->output_dtype);
                    } else {
                        const int32_t erc = EvalExprColsToTempView(
                            aprogs[a], acols[a], anum_cols[a], rows, device_id, f1_ctx, tracker,
                            f1_ctx.agg_views[a]);
                        if (erc != TQEX_GAGG_OK) {
                            if (erc == TQEX_GAGG_ERR_OVERFLOW) {
                                PropagateExternalOverflow(nullptr, f1_ctx);
                            }
                            return erc;
                        }
                        ad.val_col = MakeDeviceCol(f1_ctx.agg_views[a]);
                    }
                } else {
                    const TqexTcrColumnView &cv = input_table->cols[as.value_col_idx];
                    f1_ctx.agg_views[a] = cv;
                    int32_t fidx = -1;
                    const int32_t rrc = ResolveInputColumn(
                        cv, rows, device_id, f1_ctx, h_flex, h_vn, h_need_eh, false, fidx,
                        ad.val_col);
                    if (rrc != TQEX_GAGG_OK) return rrc;
                    if (fidx >= 0) {
                        stage_ok = false;
                        break;
                    }
                }
                if (as.agg_op == TQEX_GAGG_OP_SUM_I128 || as.agg_op == TQEX_GAGG_OP_SUM_F64 ||
                    as.agg_op == TQEX_GAGG_OP_AVG || IsVarOrStdOp(as.agg_op)) {
                    if (ad.val_col.dtype == TQEX_TCR_VARCHAR) return TQEX_GAGG_ERR_UNSUPPORTED;
                }
                if (as.agg_op == TQEX_GAGG_OP_AVG &&
                    (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TQEX_TCR_I128 ||
                     ad.val_col.dtype == TQEX_TCR_BOOL)) {
                    ad.is_int_avg = 1u;
                }
                if (IsVarOrStdOp(as.agg_op)) f1_ctx.has_any_var = true;
            }
            if (stage_ok && (f1_ctx.has_inline_filter || f1_ctx.has_inline_agg_expr)) {
                const int32_t crc = CommitInlineStageItems(stage_items, f1_ctx, tracker);
                if (crc != TQEX_GAGG_OK) return crc;
                uint8_t max_fast_mode = 1u;
                if (f1_ctx.has_inline_filter) {
                    const uint8_t fm = fprog ? ClassifyFastInlineProgram(*fprog) : 0u;
                    if (fm == 0u) max_fast_mode = 0u;
                    else if (fm > max_fast_mode) max_fast_mode = fm;
                }
                for (uint32_t a = 0u; a < plan->num_aggs && max_fast_mode != 0u; ++a) {
                    if ((f1_ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u) {
                        const uint8_t am = aprogs[a] ? ClassifyFastInlineProgram(*aprogs[a]) : 0u;
                        if (am == 0u) max_fast_mode = 0u;
                        else if (am > max_fast_mode) max_fast_mode = am;
                    }
                }
                TinyAluA0Plan tiny_a0{};
                const bool has_tiny_a0 = TryBuildTinyAluA0Plan(f1_ctx, stage_items, tiny_a0);
                const int32_t a0rc = RunA0UngroupedFused(
                    f1_ctx, result_inout, device_id, tracker, max_fast_mode,
                    has_tiny_a0 ? &tiny_a0 : nullptr);
                if (a0rc != TQEX_GAGG_ERR_UNSUPPORTED) {
                    result_inout->peak_scratch_bytes = tracker.peak_bytes;
                    return a0rc;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Path F2: Grouped Single-Pass Register-Fused E3 Evaluation (A1/A2/A4)
    // -----------------------------------------------------------------------
    const bool variant_f2_ok =
        (plan->num_keys > 0u) &&
        ((plan->variant_hint == TQEX_GAGG_VARIANT_AUTO && plan->has_limit == 0u) ||
         plan->variant_hint == TQEX_GAGG_VARIANT_A1_SMEM_DIRECT ||
         plan->variant_hint == TQEX_GAGG_VARIANT_A2_SMEM_SPILL ||
         plan->variant_hint == TQEX_GAGG_VARIANT_A4_GLOBAL_HASH);
    const bool can_f2 = variant_f2_ok && all_keys_f2_ok &&
                        plan->num_aggs <= kFusedMultiAggMaxAggrs && !any_var && !any_agg_filter &&
                        !any_varchar_mm_agg && !any_rowid_mm_agg && !any_flex_count_agg &&
                        !any_inline_distinct && !any_val_transform &&
                        (fprog == nullptr || fprog_inline) &&
                        (fprog_inline || any_key_expr || any_agg_expr);

    if (can_f2) {
        GaggResolvedContext f2_ctx{};
        f2_ctx.row_count = rows;
        f2_ctx.active_row_count = rows;
        f2_ctx.keys.num_keys = plan->num_keys;
        f2_ctx.aggs.num_aggs = plan->num_aggs;
        f2_ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;
        f2_ctx.has_any_distinct = any_distinct;
        f2_ctx.d_external_overflow_flag =
            fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;
        f2_ctx.caller_stream =
            fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null)
                               : nullptr;

        std::vector<InlineStageItem> stage_items;
        bool stage_ok = true;
        if (fprog != nullptr) {
            if (PrepareInlineStageItem(fprog, fcols, fnum_cols, rows, device_id, f2_ctx,
                                       &f2_ctx.inline_exprs.filter_prog, stage_items) ==
                TQEX_GAGG_OK) {
                f2_ctx.has_inline_filter = true;
            } else {
                stage_ok = false;
            }
        }
        std::vector<GaggFlexVarcharRef> h_flex;
        std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> h_vn;
        std::vector<uint8_t> h_need_eh;
        for (uint32_t k = 0u; k < plan->num_keys && stage_ok; ++k) {
            if (kprogs[k] != nullptr) {
                if (kprog_inline[k] &&
                    PrepareInlineStageItem(kprogs[k], kcols[k], knum_cols[k], rows, device_id,
                                           f2_ctx, &f2_ctx.inline_exprs.key_progs[k],
                                           stage_items) == TQEX_GAGG_OK) {
                    f2_ctx.inline_exprs.inline_key_mask |= (1u << k);
                    f2_ctx.has_inline_key_expr = true;
                    f2_ctx.keys.cols[k].dtype = static_cast<int32_t>(kprogs[k]->output_dtype);
                } else {
                    stage_ok = false;
                }
            } else {
                const TqexTcrColumnView &cv = input_table->cols[plan->keys[k].col_idx];
                f2_ctx.key_views[k] = cv;
                int32_t fidx = -1;
                if (ResolveInputColumn(cv, rows, device_id, f2_ctx, h_flex, h_vn, h_need_eh, false,
                                       fidx, f2_ctx.keys.cols[k]) != TQEX_GAGG_OK ||
                    fidx >= 0) {
                    stage_ok = false;
                }
            }
        }
        for (uint32_t a = 0u; a < plan->num_aggs && stage_ok; ++a) {
            const TqexGroupAggSpec &as = plan->aggs[a];
            GaggAggDesc &ad = f2_ctx.aggs.aggs[a];
            ad = GaggAggDesc{};
            ad.agg_op = as.agg_op;
            ad.distinct_tier_hint = as.distinct_tier_hint;
            if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR) continue;
            if (aprogs[a] != nullptr) {
                if (aprog_inline[a] &&
                    PrepareInlineStageItem(aprogs[a], acols[a], anum_cols[a], rows, device_id,
                                           f2_ctx, &f2_ctx.inline_exprs.agg_progs[a],
                                           stage_items) == TQEX_GAGG_OK) {
                    f2_ctx.inline_exprs.inline_agg_mask |= (1u << a);
                    f2_ctx.has_inline_agg_expr = true;
                    ad.val_col.dtype = static_cast<int32_t>(aprogs[a]->output_dtype);
                } else {
                    stage_ok = false;
                    break;
                }
            } else {
                const TqexTcrColumnView &cv = input_table->cols[as.value_col_idx];
                f2_ctx.agg_views[a] = cv;
                int32_t fidx = -1;
                if (ResolveInputColumn(cv, rows, device_id, f2_ctx, h_flex, h_vn, h_need_eh, false,
                                       fidx, ad.val_col) != TQEX_GAGG_OK ||
                    fidx >= 0) {
                    stage_ok = false;
                    break;
                }
            }
            if (as.agg_op == TQEX_GAGG_OP_SUM_I128 || as.agg_op == TQEX_GAGG_OP_SUM_F64 ||
                as.agg_op == TQEX_GAGG_OP_AVG) {
                if (ad.val_col.dtype == TQEX_TCR_VARCHAR) return TQEX_GAGG_ERR_UNSUPPORTED;
            }
            if (as.agg_op == TQEX_GAGG_OP_AVG &&
                (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TQEX_TCR_I128 ||
                 ad.val_col.dtype == TQEX_TCR_BOOL)) {
                ad.is_int_avg = 1u;
            }
        }
        if (stage_ok &&
            (f2_ctx.has_inline_filter || f2_ctx.has_inline_key_expr || f2_ctx.has_inline_agg_expr)) {
            const int32_t crc = CommitInlineStageItems(stage_items, f2_ctx, tracker);
            if (crc != TQEX_GAGG_OK) return crc;
            uint8_t max_fast_mode = 1u;
            if (f2_ctx.has_inline_filter) {
                const uint8_t fm = fprog ? ClassifyFastInlineProgram(*fprog) : 0u;
                if (fm == 0u) max_fast_mode = 0u;
                else if (fm > max_fast_mode) max_fast_mode = fm;
            }
            for (uint32_t k = 0u; k < plan->num_keys && max_fast_mode != 0u; ++k) {
                if ((f2_ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
                    const uint8_t km = kprogs[k] ? ClassifyFastInlineProgram(*kprogs[k]) : 0u;
                    if (km == 0u) max_fast_mode = 0u;
                    else if (km > max_fast_mode) max_fast_mode = km;
                }
            }
            for (uint32_t a = 0u; a < plan->num_aggs && max_fast_mode != 0u; ++a) {
                if ((f2_ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u) {
                    const uint8_t am = aprogs[a] ? ClassifyFastInlineProgram(*aprogs[a]) : 0u;
                    if (am == 0u) max_fast_mode = 0u;
                    else if (am > max_fast_mode) max_fast_mode = am;
                }
            }
            TinyAluA4Plan tiny_a4{};
            const bool has_tiny_a4 = TryBuildTinyAluA4Plan(f2_ctx, stage_items, tiny_a4);
            if (has_tiny_a4 || max_fast_mode != 0u) {
                const int32_t fast16_rc = TryRunA4Inline64MultiAggFusedFast16(
                    f2_ctx, plan, result_inout, device_id, tracker, max_fast_mode,
                    has_tiny_a4 ? &tiny_a4 : nullptr);
                if (fast16_rc != TQEX_GAGG_ERR_UNSUPPORTED) {
                    result_inout->peak_scratch_bytes = tracker.peak_bytes;
                    return fast16_rc;
                }
            }
            const int32_t f2rc =
                RunA4GlobalHashFused(f2_ctx, plan, result_inout, device_id, tracker);
            if (f2rc != TQEX_GAGG_ERR_UNSUPPORTED) {
                result_inout->peak_scratch_bytes = tracker.peak_bytes;
                return f2rc;
            }
        }
    }

    // -----------------------------------------------------------------------
    // General Fallback: 1-Pass Compact Bitmask Filter + Full E3/E4 Materialization
    // -----------------------------------------------------------------------
    GaggResolvedContext fb_ctx{};
    fb_ctx.d_external_overflow_flag =
        fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;
    fb_ctx.caller_stream =
        fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null) : nullptr;

    TqexGroupAggPlanDesc eff_plan = *plan;
    TqexGroupKeySpec eff_keys[TQEX_GROUPED_AGG_MAX_KEYS]{};
    TqexGroupAggSpec eff_aggs[TQEX_GROUPED_AGG_MAX_AGGS]{};
    if (plan->num_keys > 0u) {
        std::memcpy(eff_keys, plan->keys, plan->num_keys * sizeof(TqexGroupKeySpec));
        eff_plan.keys = eff_keys;
    }
    std::memcpy(eff_aggs, plan->aggs, plan->num_aggs * sizeof(TqexGroupAggSpec));
    eff_plan.aggs = eff_aggs;

    std::vector<TqexTcrColumnView> eff_cols;
    eff_cols.reserve(static_cast<size_t>(input_table->num_cols) + plan->num_keys + plan->num_aggs);
    for (uint32_t c = 0u; c < input_table->num_cols; ++c) {
        eff_cols.push_back(input_table->cols[c]);
    }

    DeviceBuf d_filt_bitmask;
    if (fprog != nullptr && rows > 0ULL) {
        const uint64_t nwords = NumBitmaskWords(rows);
        if (!d_filt_bitmask.Alloc(static_cast<size_t>(nwords) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        auto compact_selective_on_stream = [&](hipStream_t stream, uint32_t *d_cur,
                                               uint64_t h_pass) -> bool {
            fb_ctx.has_precomputed_filter_popcnt = true;
            fb_ctx.precomputed_filter_popcnt = h_pass;
            if (h_pass == 0ULL) {
                fb_ctx.global_filter_all_false = true;
                fb_ctx.active_row_count = 0ULL;
                eff_plan.d_global_filter_bitmask_or_null = nullptr;
                return true;
            }
            if (rows >= 262144ULL && h_pass * 4ULL < rows) {
                const size_t act_bytes = static_cast<size_t>(h_pass) * sizeof(uint32_t);
                if (tracker.CanReserve(static_cast<uint64_t>(AlignUp(act_bytes)) + 4096ULL)) {
                    DeviceBuf d_act;
                    if (d_act.Alloc(act_bytes, &tracker) &&
                        !HipFail(hipMemsetAsync(d_cur, 0, sizeof(uint32_t), stream))) {
                        const uint32_t cgrid = std::min<uint32_t>(
                            1024u, std::max<uint32_t>(1u, GridBlocksFor(nwords)));
                        CompactBitmaskRowsKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                            d_filt_bitmask.As<uint64_t>(), nwords, rows, d_act.As<uint32_t>(),
                            d_cur);
                        if (!HipFail(hipGetLastError())) {
                            fb_ctx.d_active_rows = d_act.As<uint32_t>();
                            fb_ctx.active_row_count = h_pass;
                            fb_ctx.owned_expr_bufs.push_back(std::move(d_act));
                            eff_plan.d_global_filter_bitmask_or_null = nullptr;
                            return true;
                        }
                    }
                }
            }
            eff_plan.d_global_filter_bitmask_or_null = d_filt_bitmask.As<uint64_t>();
            return true;
        };

        bool filter_done = false;
        if (fprog_inline) {
            std::vector<InlineStageItem> fitems;
            tqex_expr_inline::ExprInlineProgramRef fref{};
            if (PrepareInlineStageItem(fprog, fcols, fnum_cols, rows, device_id, fb_ctx, &fref,
                                       fitems) == TQEX_GAGG_OK &&
                CommitInlineStageItems(fitems, fb_ctx, tracker) == TQEX_GAGG_OK) {
                struct InlineFiltMeta {
                    uint64_t pass;
                    uint32_t ovf;
                    uint32_t _pad;
                };
                static_assert(sizeof(InlineFiltMeta) == 16u, "InlineFiltMeta layout");
                DefaultStreamFence fence;
                auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST,
                                                               4096u, device_id);
                if (!sc || !sc.Ensure(4096u, 256u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
                hipStream_t stream = sc.stream();
                if (!fence.Wait(stream, fb_ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                BumpAlloc ba(sc.d_base(), sc.d_cap());
                auto *d_fmeta = ba.Alloc<InlineFiltMeta>(1u);
                auto *d_cur = ba.Alloc<uint32_t>(1u);
                if (!d_fmeta || !d_cur) return TQEX_GAGG_ERR_DEVICE_ALLOC;
                if (HipFail(hipMemsetAsync(d_fmeta, 0, sizeof(InlineFiltMeta), stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                const uint32_t fgrid =
                    std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(rows)));
                EvalInlineFilterToBitmaskKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    fref, plan->d_global_filter_bitmask_or_null, rows,
                    d_filt_bitmask.As<uint64_t>(), &d_fmeta->pass, &d_fmeta->ovf);
                InlineFiltMeta h_fmeta{};
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(sc.h_meta(), d_fmeta, sizeof(InlineFiltMeta),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&h_fmeta, sc.h_meta(), sizeof(InlineFiltMeta));
                if (h_fmeta.ovf != 0u) {
                    PropagateExternalOverflow(stream, fb_ctx);
                    return TQEX_GAGG_ERR_OVERFLOW;
                }
                (void)compact_selective_on_stream(stream, d_cur, h_fmeta.pass);
                filter_done = true;
            }
        }
        if (!filter_done) {
            TqexTcrColumnView bview{};
            const int32_t brc = EvalExprColsToTempView(fprog, fcols, fnum_cols, rows, device_id,
                                                       fb_ctx, tracker, bview);
            if (brc != TQEX_GAGG_OK) {
                if (brc == TQEX_GAGG_ERR_OVERFLOW) PropagateExternalOverflow(nullptr, fb_ctx);
                return brc;
            }
            DefaultStreamFence fence;
            auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                           device_id);
            if (!sc || !sc.Ensure(4096u, 256u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
            hipStream_t stream = sc.stream();
            if (!fence.Wait(stream, fb_ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            auto *d_pass = ba.Alloc<uint64_t>(1u);
            auto *d_cur = ba.Alloc<uint32_t>(1u);
            if (!d_pass || !d_cur) return TQEX_GAGG_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemsetAsync(d_pass, 0, sizeof(uint64_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t wgrid =
                std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(nwords)));
            BoolColToBitmaskKernel<<<wgrid, kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(bview.data), bview.valid_bits,
                plan->d_global_filter_bitmask_or_null, rows, d_filt_bitmask.As<uint64_t>(), d_pass);
            uint64_t h_pass = 0ULL;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(sc.h_meta(), d_pass, sizeof(uint64_t), hipMemcpyDeviceToHost,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&h_pass, sc.h_meta(), sizeof(uint64_t));
            (void)compact_selective_on_stream(stream, d_cur, h_pass);
        }
        // Release d_filt_bitmask strictly after ExecSlotLease teardown synced CompactBitmaskRowsKernel.
        if (fb_ctx.d_active_rows != nullptr || fb_ctx.global_filter_all_false) {
            d_filt_bitmask.Reset();
        }
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (kprogs[k] != nullptr) {
            TqexTcrColumnView kv{};
            const int32_t krc = EvalExprColsToTempView(kprogs[k], kcols[k], knum_cols[k], rows,
                                                       device_id, fb_ctx, tracker, kv);
            if (krc != TQEX_GAGG_OK) {
                if (krc == TQEX_GAGG_ERR_OVERFLOW) PropagateExternalOverflow(nullptr, fb_ctx);
                return krc;
            }
            eff_keys[k].is_expr = 0u;
            eff_keys[k].expr_program_or_null = nullptr;
            eff_keys[k].col_idx = static_cast<uint32_t>(eff_cols.size());
            eff_cols.push_back(kv);
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (plan->aggs[a].agg_op != TQEX_GAGG_OP_COUNT_STAR && aprogs[a] != nullptr) {
            TqexTcrColumnView av{};
            const int32_t arc = EvalExprColsToTempView(aprogs[a], acols[a], anum_cols[a], rows,
                                                       device_id, fb_ctx, tracker, av);
            if (arc != TQEX_GAGG_OK) {
                if (arc == TQEX_GAGG_ERR_OVERFLOW) PropagateExternalOverflow(nullptr, fb_ctx);
                return arc;
            }
            eff_aggs[a].has_expr_input = 0u;
            eff_aggs[a].expr_input_or_null = nullptr;
            eff_aggs[a].value_col_idx = static_cast<uint32_t>(eff_cols.size());
            eff_cols.push_back(av);
        }
    }

    TqexTcrTableDesc eff_table = *input_table;
    eff_table.cols = eff_cols.empty() ? nullptr : eff_cols.data();
    eff_table.num_cols = static_cast<uint32_t>(eff_cols.size());

    const int32_t vrc =
        ValidateAndResolvePlan(&eff_table, &eff_plan, result_inout, device_id, fb_ctx, tracker);
    if (vrc != TQEX_GAGG_OK) return vrc;
    return DispatchResolvedVariant(fb_ctx, &eff_plan, result_inout, device_id, tracker);
}
