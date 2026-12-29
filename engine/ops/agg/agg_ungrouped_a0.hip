// SPDX-License-Identifier: Apache-2.0
// Variant A0 ungrouped reduction, shared column gather/finalization, and bitmask compaction.

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {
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
                    val = tenzza::runtime::semantics::CanonicalizeNaNF32(val);
                } else if constexpr (std::is_same_v<T, double>) {
                    val = tenzza::runtime::semantics::CanonicalizeNaNF64(val);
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
        const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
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
    } else if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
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
            case TENZZA_AGG_OP_COUNT:
                acc.u0 += 1ULL;
                break;
            case TENZZA_AGG_OP_SUM_I128: {
                const auto v = tenzza::runtime::semantics::MakeI128FromI64(vlen);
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
                const double x = static_cast<double>(vlen);
                acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                acc.u3 += 1ULL;
                break;
            }
            case TENZZA_AGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const auto v = tenzza::runtime::semantics::MakeI128FromI64(vlen);
                    tenzza::runtime::semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
                    tenzza::runtime::semantics::SignedI128 next{};
                    (void)tenzza::runtime::semantics::CheckedAddI128(cur, v, next);
                    acc.u0 = next.lo;
                    acc.u1 = static_cast<uint64_t>(next.hi);
                    acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
                } else {
                    const double x = static_cast<double>(vlen);
                    acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                }
                acc.u3 += 1ULL;
                break;
            case TENZZA_AGG_OP_MIN:
            case TENZZA_AGG_OP_MAX: {
                const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
                const uint64_t ok = static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL;
                if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
                acc.u3 += 1ULL;
                break;
            }
            case TENZZA_AGG_OP_VAR_SAMP:
            case TENZZA_AGG_OP_VAR_POP:
            case TENZZA_AGG_OP_STDDEV_SAMP:
            case TENZZA_AGG_OP_STDDEV_POP: {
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
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                acc.u0 += 1ULL;
                continue;
            }
            if (!ColRowValid(ad.val_col, r)) continue;

            switch (ad.agg_op) {
            case TENZZA_AGG_OP_COUNT:
                acc.u0 += 1ULL;
                break;
            case TENZZA_AGG_OP_SUM_I128: {
                const auto v = LoadNumericAsI128(ad.val_col, r);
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
                const double x = LoadNumericAsDouble(ad.val_col, r);
                acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                acc.u3 += 1ULL;
                break;
            }
            case TENZZA_AGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const auto v = LoadNumericAsI128(ad.val_col, r);
                    tenzza::runtime::semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
                    tenzza::runtime::semantics::SignedI128 next{};
                    (void)tenzza::runtime::semantics::CheckedAddI128(cur, v, next);
                    acc.u0 = next.lo;
                    acc.u1 = static_cast<uint64_t>(next.hi);
                    acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
                } else {
                    const double x = LoadNumericAsDouble(ad.val_col, r);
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
                    const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, r);
                    const uint64_t mm_tag = EncodeMinMaxRowTag(ad.val_col, r);
                    if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
                    if (mm_tag > acc.u3) acc.u3 = mm_tag;
                }
                break;
            }
            case TENZZA_AGG_OP_VAR_SAMP:
            case TENZZA_AGG_OP_VAR_POP:
            case TENZZA_AGG_OP_STDDEV_SAMP:
            case TENZZA_AGG_OP_STDDEV_POP: {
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

struct FilterProgSmemFast {
    TenzzaExprProgramDesc prog;
    tenzza::expr::ExprProgramMeta meta;
    tenzza::expr::ExprDeviceCol inputs[tenzza::expr::inlined::kInlineMaxInputs];
};

struct EmptyFilterSmemFast {
    uint32_t unused;
};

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
            const uint64_t mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTagFixed(ad.val_col, r);
            if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
            if (mm_tag > acc.u3) acc.u3 = mm_tag;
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
    if constexpr (kInlineFilter) {
        tenzza::expr::inlined::LoadInlineProgramToShared(inline_exprs.filter_prog, s_filt.prog,
                                                         s_filt.meta, s_filt.inputs);
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t na = aggs.num_aggs;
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
            const auto fres = tenzza::expr::inlined::EvalFixedExprRow64Call(
                &s_filt.prog, &s_filt.meta, s_filt.inputs, r);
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
                    const auto ares = tenzza::expr::inlined::EvalFixedExprRow64Call(
                        aref.d_prog, aref.d_meta, aref.d_inputs, r);
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        aborted = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        AccumulateInlineScalarToPartial(ad, aref.output_dtype, ares.val, acc[a],
                                                        d_overflow, r);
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

inline int32_t ResetEmptyView(hipStream_t stream, TenzzaColumnView &v) {
    v.row_count = 0ULL;
    v.has_nulls = 0u;
    if (v.dtype == TENZZA_DTYPE_VARCHAR) {
        v.byte_count = 0ULL;
        if (v.d_offs && HipFail(hipMemsetAsync(v.d_offs, 0, sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_AGG_OK;
}

} // namespace

int32_t RunA0Ungrouped(const GaggResolvedContext &ctx, TenzzaAggResultDesc *result,
                       int32_t device_id, ScratchBudgetTracker &tracker) {
    if (result->capacity_groups < 1ULL) {
        result->out_num_groups = 1ULL;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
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
    auto *d_part = ba.Alloc<GaggPartialAggState>(nblocks);
    auto *d_overflow = ba.Alloc<uint32_t>(1u);
    auto *d_rep = ba.Alloc<uint32_t>(1u);
    if (!d_part || !d_overflow || !d_rep) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_rep, 0xFF, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (eff_rows > 0ULL) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ad, ctx.aggs.global_filter, ctx.d_active_rows, nullptr,
                    eff_rows, 1ULL, soa.ptrs[a].u64_a, tracker);
                if (drc != TENZZA_AGG_OK) return drc;
                continue;
            }
            if (ctx.d_active_rows == nullptr) {
                const bool fast_cstar_global =
                    (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR && ad.has_filter == 0u);
                const bool fast_cstar_agg_filt =
                    (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR && ad.has_filter != 0u &&
                     ad.filter_bits != nullptr && ctx.aggs.global_filter == nullptr);
                const bool fast_count_bits =
                    (ad.agg_op == TENZZA_AGG_OP_COUNT && ad.has_filter == 0u &&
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
                    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    continue;
                }
                if (ad.agg_op == TENZZA_AGG_OP_COUNT && ad.has_filter == 0u &&
                    ctx.aggs.global_filter == nullptr && ad.val_col.is_flex_varchar == 0u &&
                    ad.val_col.valid_is_u8 != 0u && ad.val_col.has_nulls != 0u &&
                    ad.val_col.valid_u8 != nullptr) {
                    const uint32_t fblocks = std::min<uint32_t>(
                        1024u, std::max<uint32_t>(1u, GridBlocksFor((eff_rows + 15ULL) >> 4u)));
                    FastA0SumFlatBoolKernel<false><<<fblocks, kBlockThreads, 0, stream>>>(
                        ad.val_col.valid_u8, nullptr, eff_rows, soa.ptrs[a].u64_a, nullptr);
                    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    continue;
                }
                if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 && ad.has_filter == 0u &&
                    ctx.aggs.global_filter == nullptr && ad.val_col.dtype == TENZZA_DTYPE_BOOL &&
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
                        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        continue;
                    }
                    if ((reinterpret_cast<uintptr_t>(ad.val_col.data) & 15u) == 0u) {
                        FastA0SumFlatBoolKernel<true><<<fblocks, kBlockThreads, 0, stream>>>(
                            static_cast<const uint8_t *>(ad.val_col.data), ad.val_col.valid_bits,
                            eff_rows, soa.ptrs[a].u64_a, soa.ptrs[a].u64_d);
                        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        continue;
                    }
                }
            }
            A0BlockReduceKernel<<<nblocks, kBlockThreads, 0, stream>>>(
                ad, ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, d_part, d_overflow);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            A0FinalReduceToSoaKernel<<<1u, kBlockThreads, 0, stream>>>(
                ad, d_part, nblocks, soa.ptrs[a], d_overflow);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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

int32_t RunA0UngroupedFused(const GaggResolvedContext &ctx, TenzzaAggResultDesc *result,
                            int32_t device_id, ScratchBudgetTracker &tracker) {
    if (result->capacity_groups < 1ULL) {
        result->out_num_groups = 1ULL;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }
    if (ctx.has_any_distinct) return TENZZA_AGG_ERR_UNSUPPORTED;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (IsVarcharMinMaxAgg(ctx.aggs.aggs[a])) {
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
    constexpr uint32_t kBatchCap = 4u;
    const uint32_t max_batch_aggs = std::min<uint32_t>(ctx.aggs.num_aggs, kBatchCap);
    const size_t part_slots = static_cast<size_t>(nblocks) * std::max<uint32_t>(1u, max_batch_aggs);
    const size_t part_bytes = AlignUp(part_slots * sizeof(GaggPartialAggState));
    const size_t need_dev = soa_bytes + part_bytes + kScratchAlign * 4u;

    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, need_dev, device_id);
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
    auto *d_overflow = ba.Alloc<uint32_t>(1u);
    auto *d_rep = ba.Alloc<uint32_t>(1u);
    if (!d_part || !d_overflow || !d_rep) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_rep, 0xFF, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (eff_rows > 0ULL) {
        const bool has_filt = ctx.has_inline_filter;
        const bool has_agg = ctx.has_inline_agg_expr;
        if (ctx.aggs.num_aggs <= kBatchCap) {
            if (has_filt && has_agg) {
                A0FusedMultiAggBlockReduceKernel<true, true><<<nblocks, kBlockThreads, 0, stream>>>(
                    ctx.aggs, ctx.inline_exprs, ctx.d_active_rows, eff_rows, d_part, d_overflow);
            } else if (has_filt) {
                A0FusedMultiAggBlockReduceKernel<true, false><<<nblocks, kBlockThreads, 0, stream>>>(
                    ctx.aggs, ctx.inline_exprs, ctx.d_active_rows, eff_rows, d_part, d_overflow);
            } else if (has_agg) {
                A0FusedMultiAggBlockReduceKernel<false, true><<<nblocks, kBlockThreads, 0, stream>>>(
                    ctx.aggs, ctx.inline_exprs, ctx.d_active_rows, eff_rows, d_part, d_overflow);
            } else {
                for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                    A0BlockReduceKernel<<<nblocks, kBlockThreads, 0, stream>>>(
                        ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.d_active_rows, eff_rows,
                        d_part + static_cast<size_t>(a) * nblocks, d_overflow);
                }
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                A0FinalReduceToSoaKernel<<<1u, kBlockThreads, 0, stream>>>(
                    ctx.aggs.aggs[a], d_part + static_cast<size_t>(a) * nblocks, nblocks,
                    soa.ptrs[a], d_overflow);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        } else {
            // Batch >4 aggs in groups of 4 to avoid 1-by-1 full-table scans (preserves DS=1 parity).
            for (uint32_t base = 0u; base < ctx.aggs.num_aggs; base += kBatchCap) {
                const uint32_t cnt = std::min<uint32_t>(kBatchCap, ctx.aggs.num_aggs - base);
                GaggAggSet sub_aggs{};
                sub_aggs.num_aggs = cnt;
                sub_aggs.global_filter = ctx.aggs.global_filter;
                GaggInlineAggExprSet sub_inl{};
                sub_inl.filter_prog = ctx.inline_exprs.filter_prog;
                uint32_t sub_mask = 0u;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    sub_aggs.aggs[j] = ctx.aggs.aggs[base + j];
                    if ((ctx.inline_exprs.inline_agg_mask & (1u << (base + j))) != 0u) {
                        sub_inl.agg_progs[j] = ctx.inline_exprs.agg_progs[base + j];
                        sub_mask |= (1u << j);
                    }
                }
                sub_inl.inline_agg_mask = sub_mask;
                const bool b_has_agg = (sub_mask != 0u);
                if (has_filt && b_has_agg) {
                    A0FusedMultiAggBlockReduceKernel<true, true><<<nblocks, kBlockThreads, 0, stream>>>(
                        sub_aggs, sub_inl, ctx.d_active_rows, eff_rows, d_part, d_overflow);
                } else if (has_filt) {
                    A0FusedMultiAggBlockReduceKernel<true, false><<<nblocks, kBlockThreads, 0, stream>>>(
                        sub_aggs, sub_inl, ctx.d_active_rows, eff_rows, d_part, d_overflow);
                } else if (b_has_agg) {
                    A0FusedMultiAggBlockReduceKernel<false, true><<<nblocks, kBlockThreads, 0, stream>>>(
                        sub_aggs, sub_inl, ctx.d_active_rows, eff_rows, d_part, d_overflow);
                } else {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        A0BlockReduceKernel<<<nblocks, kBlockThreads, 0, stream>>>(
                            sub_aggs.aggs[j], sub_aggs.global_filter, ctx.d_active_rows, eff_rows,
                            d_part + static_cast<size_t>(j) * nblocks, d_overflow);
                    }
                }
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    A0FinalReduceToSoaKernel<<<1u, kBlockThreads, 0, stream>>>(
                        ctx.aggs.aggs[base + j], d_part + static_cast<size_t>(j) * nblocks,
                        nblocks, soa.ptrs[base + j], d_overflow);
                    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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


int32_t FinalizeEmptyResult(hipStream_t stream, const GaggResolvedContext &ctx,
                            int32_t executed_variant, TenzzaAggResultDesc *result) {
    result->out_num_groups = 0ULL;
    result->executed_variant = executed_variant;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    if (result->out_key_cols) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (const int32_t rc = ResetEmptyView(stream, result->out_key_cols[k]); rc != TENZZA_AGG_OK) return rc;
        }
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (const int32_t rc = ResetEmptyView(stream, result->out_agg_cols[a]); rc != TENZZA_AGG_OK) return rc;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    ctx.pending_default_stream_work = false;
    return TENZZA_AGG_OK;
}

int32_t GatherSingleColumnByRowIds(hipStream_t stream, uint8_t *h_meta, const GaggDeviceCol &src,
                                   const uint32_t *d_row_ids, uint64_t out_count,
                                   TenzzaColumnView *dst_out, ScratchBudgetTracker &tracker) {
    if (!dst_out) return TENZZA_AGG_ERR_INVALID_ARG;
    if (out_count == 0ULL) return ResetEmptyView(stream, *dst_out);

    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(out_count));
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        if (!dst_out->d_offs) return TENZZA_AGG_ERR_INVALID_ARG;
        const size_t scan_count = static_cast<size_t>(out_count) + 1u;
        size_t temp_bytes = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_bytes,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
        if (!scratch.Alloc(need, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        BumpAlloc ba(scratch.As<uint8_t>(), scratch.bytes);
        auto *d_vm = ba.Alloc<VmMeta>(1u);
        auto *d_lens = ba.Alloc<uint32_t>(scan_count);
        void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        if (!d_vm || !d_lens || !d_temp) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_vm, 0, sizeof(VmMeta), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        GatherVarcharMetaKernel<<<grid, kBlockThreads, 0, stream>>>(
            src, d_row_ids, out_count, d_lens, dst_out->d_lens, dst_out->d_valid_bits,
            &d_vm->any_null, &d_vm->total_bytes);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        size_t exec_temp = temp_bytes;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_lens, dst_out->d_offs,
                                                scan_count, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        VmMeta hm{};
        if (HipFail(hipMemcpyAsync(h_meta, d_vm, sizeof(VmMeta), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&hm, h_meta, sizeof(VmMeta));
        const uint64_t total_bytes = static_cast<uint64_t>(hm.total_bytes);
        if (dst_out->byte_count > 0ULL && total_bytes > dst_out->byte_count) {
            dst_out->byte_count = total_bytes;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }
        if (total_bytes > 0ULL && !dst_out->d_data) return TENZZA_AGG_ERR_INVALID_ARG;

        if (total_bytes > 0ULL) {
            GatherVarcharCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, d_row_ids, dst_out->d_offs, d_lens, out_count,
                static_cast<uint8_t *>(dst_out->d_data));
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = (hm.any_null != 0u) ? 1u : 0u;
        return TENZZA_AGG_OK;
    }

    if (!dst_out->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    DeviceBuf flag_buf;
    if (!flag_buf.Alloc(sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    auto *d_any_null = flag_buf.As<uint32_t>();
    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        GatherFixedByRowIdsKernel<T><<<grid, kBlockThreads, 0, stream>>>(
            src, d_row_ids, out_count, static_cast<T *>(dst_out->d_data), dst_out->d_valid_bits,
            d_any_null);
    };
    switch (src.dtype) {
    case TENZZA_DTYPE_I8:   launch(int8_t{}); break;
    case TENZZA_DTYPE_I16:  launch(int16_t{}); break;
    case TENZZA_DTYPE_I32:  launch(int32_t{}); break;
    case TENZZA_DTYPE_I64:  launch(int64_t{}); break;
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: launch(uint8_t{}); break;
    case TENZZA_DTYPE_U16:  launch(uint16_t{}); break;
    case TENZZA_DTYPE_U32:  launch(uint32_t{}); break;
    case TENZZA_DTYPE_U64:  launch(uint64_t{}); break;
    case TENZZA_DTYPE_F32:  launch(float{}); break;
    case TENZZA_DTYPE_F64:  launch(double{}); break;
    case TENZZA_DTYPE_I128: launch(TenzzaI128{}); break;
    default: return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    uint32_t h_null = 0u;
    if (HipFail(hipMemcpyAsync(h_meta, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&h_null, h_meta, sizeof(uint32_t));
    dst_out->row_count = out_count;
    dst_out->has_nulls = (h_null != 0u) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

int32_t MaterializeFinalOutputs(hipStream_t stream, uint8_t *h_meta,
                                const GaggResolvedContext &ctx, uint64_t out_groups,
                                const uint32_t *d_rep_rows, const AggSoaSet &soa,
                                const uint32_t *d_selected_gids_or_null, bool use_welford_soa,
                                TenzzaAggResultDesc *result, ScratchBudgetTracker &tracker,
                                const uint32_t *d_extra_overflow_or_null,
                                const InlineKeyMaterializeView *inline_keys_or_null,
                                int32_t skip_key_idx) {
    if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }
    result->out_num_groups = out_groups;

    if (out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, result->executed_variant, result);
    }

    if (result->d_rep_row_ids_out != nullptr && d_rep_rows != nullptr) {
        if (HipFail(hipMemcpyAsync(result->d_rep_row_ids_out, d_rep_rows,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    // Batch all fixed-width / inline-expr out_key_cols and non-VARCHAR out_agg_cols into
    // a single flag buffer and single hipStreamSynchronize(stream).
    const bool has_out_keys = (result->out_key_cols != nullptr && ctx.keys.num_keys > 0u);
    const size_t key_flag_slots = has_out_keys ? (static_cast<size_t>(ctx.keys.num_keys) * 2u) : 0u;
    const size_t agg_flag_slots = static_cast<size_t>(ctx.aggs.num_aggs) * 2u;
    const size_t flags_count = key_flag_slots + agg_flag_slots;
    DeviceBuf flag_buf;
    if (!flag_buf.Alloc(flags_count * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard flag_sync_guard;
    auto *d_flags = flag_buf.As<uint32_t>(); // [2*i]=any_null, [2*i+1]=overflow
    if (HipFail(hipMemsetAsync(d_flags, 0, flags_count * sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    flag_sync_guard.Arm(stream);
    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    bool any_batched_flag = false;

    if (has_out_keys) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (static_cast<int32_t>(k) == skip_key_idx) continue;
            TenzzaColumnView *kdst = &result->out_key_cols[k];
            if ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
                const auto &kref = ctx.inline_exprs.key_progs[k];
                if (!kdst->d_data || kdst->dtype != static_cast<int32_t>(kref.output_dtype)) {
                    return TENZZA_AGG_ERR_INVALID_ARG;
                }
                if (!LaunchGatherInlineKeyExprByRowIds(stream, grid, kref, d_rep_rows, out_groups,
                                                       kdst->d_data, kdst->d_valid_bits,
                                                       &d_flags[k * 2u], &d_flags[k * 2u + 1u])) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                any_batched_flag = true;
                continue;
            }
            const GaggDeviceCol &ksrc = ctx.keys.cols[k];
            if (ksrc.dtype == TENZZA_DTYPE_VARCHAR) {
                const int32_t krc = GatherSingleColumnByRowIds(
                    stream, h_meta, ksrc, d_rep_rows, out_groups, kdst, tracker);
                if (krc != TENZZA_AGG_OK) return krc;
                continue;
            }
            if (!kdst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
            const bool can_decode_inline =
                (!IsFloatKeyDType(ksrc.dtype) || d_rep_rows == nullptr) &&
                (inline_keys_or_null != nullptr && inline_keys_or_null->d_k0 != nullptr &&
                 (inline_keys_or_null->plan.mode == 1u ||
                  (inline_keys_or_null->plan.mode == 2u && inline_keys_or_null->d_k1 != nullptr)));
            if (can_decode_inline) {
                DecodeInlineKeyColKernel<<<grid, kBlockThreads, 0, stream>>>(
                    ksrc, inline_keys_or_null->plan, k, inline_keys_or_null->d_k0,
                    inline_keys_or_null->d_k1, out_groups, kdst->d_data, kdst->d_valid_bits,
                    &d_flags[k * 2u]);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                any_batched_flag = true;
                continue;
            }
            auto launch_key = [&](auto tag) {
                using T = decltype(tag);
                GatherFixedByRowIdsKernel<T><<<grid, kBlockThreads, 0, stream>>>(
                    ksrc, d_rep_rows, out_groups, static_cast<T *>(kdst->d_data), kdst->d_valid_bits,
                    &d_flags[k * 2u]);
            };
            switch (ksrc.dtype) {
            case TENZZA_DTYPE_I8:   launch_key(int8_t{}); break;
            case TENZZA_DTYPE_I16:  launch_key(int16_t{}); break;
            case TENZZA_DTYPE_I32:  launch_key(int32_t{}); break;
            case TENZZA_DTYPE_I64:  launch_key(int64_t{}); break;
            case TENZZA_DTYPE_U8:
            case TENZZA_DTYPE_BOOL: launch_key(uint8_t{}); break;
            case TENZZA_DTYPE_U16:  launch_key(uint16_t{}); break;
            case TENZZA_DTYPE_U32:  launch_key(uint32_t{}); break;
            case TENZZA_DTYPE_U64:  launch_key(uint64_t{}); break;
            case TENZZA_DTYPE_F32:  launch_key(float{}); break;
            case TENZZA_DTYPE_F64:  launch_key(double{}); break;
            case TENZZA_DTYPE_I128: launch_key(TenzzaI128{}); break;
            default: return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            any_batched_flag = true;
        }
    }

    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        TenzzaColumnView *dst = &result->out_agg_cols[a];
        if (IsVarcharMinMaxAgg(ad)) {
            const uint32_t *d_best_rows = soa.ptrs[a].row_id;
            DeviceBuf sel_rows;
            if (d_selected_gids_or_null != nullptr) {
                if (!sel_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
                SelectU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
                    d_best_rows, d_selected_gids_or_null, out_groups, sel_rows.As<uint32_t>());
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                d_best_rows = sel_rows.As<uint32_t>();
            }
            const int32_t vrc = GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_best_rows,
                                                           out_groups, dst, tracker);
            if (vrc != TENZZA_AGG_OK) return vrc;
            continue;
        }

        if (!dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        FinalizeNonVarcharAggKernel<<<grid, kBlockThreads, 0, stream>>>(
            ad, soa.ptrs[a], d_selected_gids_or_null, out_groups, use_welford_soa ? 1u : 0u,
            dst->d_data, dst->dtype, dst->d_valid_bits, &d_flags[key_flag_slots + a * 2u],
            &d_flags[key_flag_slots + a * 2u + 1u]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        any_batched_flag = true;
    }

    const size_t extra_ovf_off = AlignUp(flags_count * sizeof(uint32_t), 16u);
    if (any_batched_flag || d_extra_overflow_or_null != nullptr) {
        uint32_t h_f[(TENZZA_AGG_MAX_KEYS + TENZZA_AGG_MAX_AGGS) * 2u]{};
        if (any_batched_flag &&
            HipFail(hipMemcpyAsync(h_meta, d_flags, flags_count * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (d_extra_overflow_or_null != nullptr &&
            HipFail(hipMemcpyAsync(h_meta + extra_ovf_off, d_extra_overflow_or_null,
                                   sizeof(uint32_t), hipMemcpyDeviceToHost, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        flag_sync_guard.Disarm();
        ctx.pending_default_stream_work = false;
        if (d_extra_overflow_or_null != nullptr) {
            uint32_t h_extra_ovf = 0u;
            std::memcpy(&h_extra_ovf, h_meta + extra_ovf_off, sizeof(uint32_t));
            if (h_extra_ovf != 0u) {
                PropagateExternalOverflow(stream, ctx);
                return TENZZA_AGG_ERR_OVERFLOW;
            }
        }
        if (any_batched_flag) {
            std::memcpy(h_f, h_meta, flags_count * sizeof(uint32_t));
            if (has_out_keys) {
                for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                    const bool is_inl_k = ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u);
                    if (!is_inl_k && ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR) continue;
                    if (h_f[k * 2u + 1u] != 0u) {
                        PropagateExternalOverflow(stream, ctx);
                        return TENZZA_AGG_ERR_OVERFLOW;
                    }
                    TenzzaColumnView *kdst = &result->out_key_cols[k];
                    kdst->row_count = out_groups;
                    kdst->has_nulls = (h_f[k * 2u] != 0u) ? 1u : 0u;
                }
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                const GaggAggDesc &ad = ctx.aggs.aggs[a];
                if (IsVarcharMinMaxAgg(ad)) continue;
                if (h_f[key_flag_slots + a * 2u + 1u] != 0u) {
                    PropagateExternalOverflow(stream, ctx);
                    return TENZZA_AGG_ERR_OVERFLOW;
                }
                TenzzaColumnView *dst = &result->out_agg_cols[a];
                dst->row_count = out_groups;
                dst->has_nulls = (h_f[key_flag_slots + a * 2u] != 0u) ? 1u : 0u;
            }
        }
    } else {
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        flag_sync_guard.Disarm();
        ctx.pending_default_stream_work = false;
    }

    return TENZZA_AGG_OK;
}


bool LaunchA0BlockReduce(hipStream_t stream, uint32_t nblocks, const GaggAggDesc &ad,
                         const uint64_t *global_filter, const uint32_t *d_active_rows_or_null,
                         uint64_t num_rows, GaggPartialAggState *block_out, uint32_t *d_overflow) {
    A0BlockReduceKernel<<<nblocks, kBlockThreads, 0, stream>>>(
        ad, global_filter, d_active_rows_or_null, num_rows, block_out, d_overflow);
    return !HipFail(hipGetLastError());
}

bool LaunchA0FinalReduceToSoa(hipStream_t stream, const GaggAggDesc &ad,
                              const GaggPartialAggState *block_in, uint32_t num_blocks,
                              const AggSoaPtrs &dst, uint32_t *d_overflow) {
    A0FinalReduceToSoaKernel<<<1u, kBlockThreads, 0, stream>>>(ad, block_in, num_blocks, dst,
                                                               d_overflow);
    return !HipFail(hipGetLastError());
}

bool LaunchCountBitmaskPopcnt(hipStream_t stream, uint32_t grid, const uint64_t *bitmask,
                              uint64_t num_words, uint64_t row_count, uint64_t *d_total) {
    CountBitmaskPopcntKernel<<<grid, kBlockThreads, 0, stream>>>(bitmask, num_words, row_count,
                                                                 d_total);
    return !HipFail(hipGetLastError());
}

bool LaunchCompactBitmaskRows(hipStream_t stream, uint32_t grid, const uint64_t *bitmask,
                              uint64_t num_words, uint64_t row_count, uint32_t *d_active_rows,
                              uint32_t *d_cursor) {
    CompactBitmaskRowsKernel<<<grid, kBlockThreads, 0, stream>>>(bitmask, num_words, row_count,
                                                                 d_active_rows, d_cursor);
    return !HipFail(hipGetLastError());
}

} // namespace tenzza::agg
