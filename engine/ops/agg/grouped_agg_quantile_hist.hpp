// SPDX-License-Identifier: Apache-2.0
// The quantile ranking and interpolation changes are licensed under LicenseRef-MITNAR-1.0.
// Grouped Small-G (2 <= G <= 64) O(N) Radix Histogram-Select Quantiles.
// Eliminates O(N) full-table counting-scatter + 100M radix sort by computing
// per-group 256-bin top-byte histograms, jumping directly over identical leading
// bits on skewed/narrow distributions via per-bucket [min, max], and sorting only
// the surviving target bucket candidates (~256x data reduction).
// 100% AMD ROCm HIP + NVIDIA CUDA portable (pure __syncthreads(), wave32/wave64 safe).
#pragma once

#include "ops/fusion_axes.hpp"

namespace tenzza::agg {
namespace {

constexpr uint32_t kGroupedQHistSmallGMax = 64u;
constexpr uint32_t kGroupedQHistMaxGroups = (1u << 24u);
constexpr uint32_t kGroupedQHistSmemMaxGroups = 24u;
constexpr uint32_t kGroupedQHistMaxLiveBkts = 256u;
constexpr uint32_t kGroupedQHistMaxZoomSlots = 128u;
constexpr uint32_t kGroupedQHistSmemMaxZoom = 32u;
constexpr uint32_t kGroupedQHistZoomSingleThresh = 1048576u;
constexpr uint32_t kGroupedQHistZoomTotalThresh = 4194304u;
constexpr uint32_t kGroupedQHistMaxCandRows = 8388608u;
constexpr int32_t kQuantileHistFallback = 1;

// DuckDB 1.3.0 FMA-free continuous quantile linear interpolation (volatile intermediates,
// zero __dmul_rn, 100% NVIDIA CUDA & AMD ROCm HIP portable).
__device__ __forceinline__ void WriteQuantileCont64NoFma(
    void *dst, int32_t dst_dtype, uint64_t idx, int32_t src_dtype, uint64_t k_lo, uint64_t k_hi,
    double frac, bool narrow_decimal) {
    if (narrow_decimal) {
        WriteQuantileCont64(dst, dst_dtype, idx, src_dtype, k_lo, k_hi, frac, true);
        return;
    }
    if (frac <= 0.0) {
        WriteDecodedValueConverted(dst, dst_dtype, idx, src_dtype, k_lo);
        return;
    }
    if (frac >= 1.0) {
        WriteDecodedValueConverted(dst, dst_dtype, idx, src_dtype, k_hi);
        return;
    }
    if (dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_F32) {
        const double d_lo = DecodeOrderKey64AsDouble(src_dtype, k_lo);
        const double d_hi = DecodeOrderKey64AsDouble(src_dtype, k_hi);
        double res = d_lo;
        if (d_lo == 0.0 && d_hi == 0.0) {
            // DuckDB 1.3.0 CastInterpolation::Interpolate:
            // DOUBLE uses lo*(1-d)+hi*d (preserves -0.0 iff both -0.0);
            // FLOAT uses lo + (hi-lo)*d (-0.0 + +0.0 = +0.0f).
            res = (dst_dtype == TENZZA_DTYPE_F64)
                      ? (d_lo * (1.0 - frac) + d_hi * frac)
                      : (d_lo + frac * (d_hi - d_lo));
        } else if (d_lo != d_hi) {
            const volatile double diff = d_hi - d_lo;
            const volatile double prod = frac * diff;
            res = d_lo + prod;
        }
        WriteF64Dst(dst, dst_dtype, idx, res);
        return;
    }
    if (InterpolateInt64QuantileContDev(src_dtype, dst_dtype, k_lo, k_hi, frac, dst, idx)) {
        return;
    }
    if (dst_dtype == TENZZA_DTYPE_I128) {
        const auto s_lo = DecodeOrderKey64AsI128(src_dtype, k_lo);
        const auto s_hi = DecodeOrderKey64AsI128(src_dtype, k_hi);
        tenzza::common::semantics::SignedI128 res{};
        // Endpoints decoded from at most 64 bits cannot exceed the I128 range.
        (void)tenzza::common::quantile::InterpolateWideDecimal(s_lo, s_hi, frac, res);
        static_cast<TenzzaI128 *>(dst)[idx] = TenzzaI128{res.lo, res.hi};
        return;
    }
    if (k_lo == k_hi) {
        WriteDecodedValueConverted(dst, dst_dtype, idx, src_dtype, k_lo);
        return;
    }
    const double d_lo = DecodeOrderKey64AsDouble(src_dtype, k_lo);
    const double d_hi = DecodeOrderKey64AsDouble(src_dtype, k_hi);
    const volatile double diff = d_hi - d_lo;
    const volatile double prod = frac * diff;
    const double interp = d_lo + prod;
    if (IsUnsignedIntDType(dst_dtype)) {
        const uint64_t ures = (interp <= 0.0) ? 0ULL : static_cast<uint64_t>(llround(interp));
        WriteRawBitsIntDst(dst, dst_dtype, idx, ures);
    } else {
        WriteRawBitsIntDst(dst, dst_dtype, idx, static_cast<uint64_t>(llround(interp)));
    }
}

struct GroupedQHistZoomDesc {
    uint64_t prefix_mask;
    uint64_t prefix_val;
    uint32_t shift;
    uint32_t gid;
};

struct GroupedQHistCompactSpec {
    uint32_t num_bkts;
    uint16_t grp_bkt_begin[kGroupedQHistSmallGMax];
    uint16_t grp_bkt_end[kGroupedQHistSmallGMax];
    uint64_t bkt_mask[kGroupedQHistMaxLiveBkts];
    uint64_t bkt_val[kGroupedQHistMaxLiveBkts];
};

struct GroupedQHistFinalItem {
    uint64_t lo_key;
    uint64_t hi_key;
    double frac;
    uint32_t lo_cand_idx;
    uint32_t hi_cand_idx;
    uint8_t is_null;
    uint8_t is_cont;
    uint8_t lo_direct;
    uint8_t hi_direct;
};

struct GroupedQHistDstDesc {
    void *data;
    uint64_t *valid;
    int32_t dtype;
    bool narrow_decimal;
};

template <bool kUseSmem>
__global__ void ExtQuantileGroupedHistPass1Kernel(GaggDeviceCol val_col,
                                                  const uint64_t *agg_filter,
                                                  const uint32_t *d_row_gids, uint64_t num_rows,
                                                  uint32_t num_groups, uint32_t shift,
                                                  uint32_t *d_hist, uint64_t *d_gmin,
                                                  uint64_t *d_gmax) {
    __shared__ uint32_t s_hist[kUseSmem ? (kGroupedQHistSmemMaxGroups * 256u) : 1u];
    __shared__ uint64_t s_gmin[kGroupedQHistSmallGMax];
    __shared__ uint64_t s_gmax[kGroupedQHistSmallGMax];

    const uint32_t tid = threadIdx.x;
    if constexpr (kUseSmem) {
        const uint32_t total_bins = num_groups * 256u;
        for (uint32_t i = tid; i < total_bins; i += kBlockThreads) s_hist[i] = 0u;
    }
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        s_gmin[g] = 0xFFFFFFFFFFFFFFFFULL;
        s_gmax[g] = 0ULL;
    }
    __syncthreads();

    uint32_t run_key = 0xFFFFFFFFu;
    uint32_t run_cnt = 0u;
    uint32_t run_gid = kInvalidGroupId;
    uint64_t r_min = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t r_max = 0ULL;
    bool r_has_mm = false;

    auto flush_bin = [&]() {
        if (run_cnt == 0u) return;
        if constexpr (kUseSmem) {
            atomicAdd(&s_hist[run_key], run_cnt);
        } else {
            atomicAdd(&d_hist[run_key], run_cnt);
        }
        run_cnt = 0u;
    };
    auto flush_mm = [&]() {
        if (!r_has_mm) return;
        if (r_min < *reinterpret_cast<const volatile uint64_t *>(&s_gmin[run_gid])) {
            AtomicMinU64(&s_gmin[run_gid], r_min);
        }
        if (r_max > *reinterpret_cast<const volatile uint64_t *>(&s_gmax[run_gid])) {
            AtomicMaxU64(&s_gmax[run_gid], r_max);
        }
        r_has_mm = false;
    };

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeSignPreservingOrderKey64Fixed(val_col, r);
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & 0xFFULL);
        const uint32_t hk = (gid << 8u) | bin;
        if (hk == run_key) {
            ++run_cnt;
        } else {
            flush_bin();
            run_key = hk;
            run_cnt = 1u;
        }
        if (gid == run_gid && r_has_mm) {
            if (k < r_min) r_min = k;
            if (k > r_max) r_max = k;
        } else {
            flush_mm();
            run_gid = gid;
            r_min = k;
            r_max = k;
            r_has_mm = true;
        }
    }
    flush_bin();
    flush_mm();
    __syncthreads();

    if constexpr (kUseSmem) {
        const uint32_t total_bins = num_groups * 256u;
        for (uint32_t i = tid; i < total_bins; i += kBlockThreads) {
            const uint32_t c = s_hist[i];
            if (c != 0u) atomicAdd(&d_hist[i], c);
        }
    }
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        if (s_gmin[g] <= s_gmax[g]) {
            AtomicMinU64(&d_gmin[g], s_gmin[g]);
            AtomicMaxU64(&d_gmax[g], s_gmax[g]);
        }
    }
}

template <bool kUseSmem>
__global__ void ExtQuantileGroupedZoomKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                             const uint32_t *d_row_gids, uint64_t num_rows,
                                             uint32_t num_groups, const uint16_t *d_grp_z_begin,
                                             const uint16_t *d_grp_z_end,
                                             const GroupedQHistZoomDesc *d_zdesc,
                                             uint32_t num_zoom, uint32_t *d_zhist,
                                             uint64_t *d_zmin, uint64_t *d_zmax) {
    extern __shared__ uint32_t s_zhist_dyn[];
    __shared__ uint16_t s_zbegin[kGroupedQHistSmallGMax];
    __shared__ uint16_t s_zend[kGroupedQHistSmallGMax];
    __shared__ uint64_t s_zmask[kGroupedQHistMaxZoomSlots];
    __shared__ uint64_t s_zval[kGroupedQHistMaxZoomSlots];
    __shared__ uint32_t s_zshift[kGroupedQHistMaxZoomSlots];
    __shared__ uint64_t s_zmin[kGroupedQHistMaxZoomSlots];
    __shared__ uint64_t s_zmax[kGroupedQHistMaxZoomSlots];

    const uint32_t tid = threadIdx.x;
    if constexpr (kUseSmem) {
        const uint32_t total_bins = num_zoom * 256u;
        for (uint32_t i = tid; i < total_bins; i += kBlockThreads) s_zhist_dyn[i] = 0u;
    }
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        s_zbegin[g] = d_grp_z_begin[g];
        s_zend[g] = d_grp_z_end[g];
    }
    for (uint32_t z = tid; z < num_zoom; z += kBlockThreads) {
        s_zmask[z] = d_zdesc[z].prefix_mask;
        s_zval[z] = d_zdesc[z].prefix_val;
        s_zshift[z] = d_zdesc[z].shift;
        s_zmin[z] = 0xFFFFFFFFFFFFFFFFULL;
        s_zmax[z] = 0ULL;
    }
    __syncthreads();

    uint32_t run_key = 0xFFFFFFFFu;
    uint32_t run_cnt = 0u;
    uint32_t run_z = 0xFFFFFFFFu;
    uint64_t r_min = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t r_max = 0ULL;
    bool r_has_mm = false;

    auto flush_bin = [&]() {
        if (run_cnt == 0u) return;
        if constexpr (kUseSmem) {
            atomicAdd(&s_zhist_dyn[run_key], run_cnt);
        } else {
            atomicAdd(&d_zhist[run_key], run_cnt);
        }
        run_cnt = 0u;
    };
    auto flush_mm = [&]() {
        if (!r_has_mm) return;
        if (r_min < *reinterpret_cast<const volatile uint64_t *>(&s_zmin[run_z])) {
            AtomicMinU64(&s_zmin[run_z], r_min);
        }
        if (r_max > *reinterpret_cast<const volatile uint64_t *>(&s_zmax[run_z])) {
            AtomicMaxU64(&s_zmax[run_z], r_max);
        }
        r_has_mm = false;
    };

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        const uint32_t zb = s_zbegin[gid];
        const uint32_t ze = s_zend[gid];
        if (zb >= ze) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeSignPreservingOrderKey64Fixed(val_col, r);
        for (uint32_t z = zb; z < ze; ++z) {
            if ((k & s_zmask[z]) == s_zval[z]) {
                const uint32_t sub = static_cast<uint32_t>((k >> s_zshift[z]) & 0xFFULL);
                const uint32_t hk = (z << 8u) | sub;
                if (hk == run_key) {
                    ++run_cnt;
                } else {
                    flush_bin();
                    run_key = hk;
                    run_cnt = 1u;
                }
                if (z == run_z && r_has_mm) {
                    if (k < r_min) r_min = k;
                    if (k > r_max) r_max = k;
                } else {
                    flush_mm();
                    run_z = z;
                    r_min = k;
                    r_max = k;
                    r_has_mm = true;
                }
                break;
            }
        }
    }
    flush_bin();
    flush_mm();
    __syncthreads();

    if constexpr (kUseSmem) {
        const uint32_t total_bins = num_zoom * 256u;
        for (uint32_t i = tid; i < total_bins; i += kBlockThreads) {
            const uint32_t c = s_zhist_dyn[i];
            if (c != 0u) atomicAdd(&d_zhist[i], c);
        }
    }
    for (uint32_t z = tid; z < num_zoom; z += kBlockThreads) {
        if (s_zmin[z] <= s_zmax[z]) {
            AtomicMinU64(&d_zmin[z], s_zmin[z]);
            AtomicMaxU64(&d_zmax[z], s_zmax[z]);
        }
    }
}

template <typename KeyT>
__global__ void ExtQuantileGroupedCompactCandKernel(GaggDeviceCol val_col,
                                                    const uint64_t *agg_filter,
                                                    const uint32_t *d_row_gids, uint64_t num_rows,
                                                    uint32_t num_groups,
                                                    const GroupedQHistCompactSpec *d_spec,
                                                    uint32_t *d_bkt_cursor, KeyT *d_cand_keys,
                                                    uint32_t *d_cand_bkt) {
    __shared__ uint16_t s_begin[kGroupedQHistSmallGMax];
    __shared__ uint16_t s_end[kGroupedQHistSmallGMax];
    __shared__ uint64_t s_mask[kGroupedQHistMaxLiveBkts];
    __shared__ uint64_t s_val[kGroupedQHistMaxLiveBkts];

    const uint32_t tid = threadIdx.x;
    const uint32_t num_bkts = d_spec->num_bkts;
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        s_begin[g] = d_spec->grp_bkt_begin[g];
        s_end[g] = d_spec->grp_bkt_end[g];
    }
    for (uint32_t b = tid; b < num_bkts; b += kBlockThreads) {
        s_mask[b] = d_spec->bkt_mask[b];
        s_val[b] = d_spec->bkt_val[b];
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        const uint32_t bb = s_begin[gid];
        const uint32_t be = s_end[gid];
        if (bb >= be) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeSignPreservingOrderKey64Fixed(val_col, r);
        for (uint32_t b = bb; b < be; ++b) {
            if ((k & s_mask[b]) == s_val[b]) {
                const uint32_t pos = atomicAdd(&d_bkt_cursor[b], 1u);
                d_cand_keys[pos] = static_cast<KeyT>(k);
                d_cand_bkt[pos] = b;
                break;
            }
        }
    }
}

template <typename KeyT>
__global__ void ExtQuantileGroupedHistFinalizeKernel(const KeyT *d_sorted_keys,
                                                     const GroupedQHistFinalItem *d_items,
                                                     uint32_t num_groups, int32_t src_dtype,
                                                     GroupedQHistDstDesc dst,
                                                     uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint8_t vf = 0u;
    if (tid < num_groups) {
        const GroupedQHistFinalItem it = d_items[tid];
        if (it.is_null != 0u) {
            ZeroSingleDstSlot(dst.data, dst.dtype, tid);
        } else {
            const uint64_t k_lo = it.lo_direct
                                      ? it.lo_key
                                      : static_cast<uint64_t>(d_sorted_keys[it.lo_cand_idx]);
            if (it.is_cont == 0u) {
                WriteDecodedValueConverted(dst.data, dst.dtype, tid, src_dtype, k_lo);
            } else {
                const uint64_t k_hi = it.hi_direct
                                          ? it.hi_key
                                          : static_cast<uint64_t>(d_sorted_keys[it.hi_cand_idx]);
                WriteQuantileCont64NoFma(dst.data, dst.dtype, tid, src_dtype, k_lo, k_hi, it.frac, dst.narrow_decimal);
            }
            vf = 1u;
        }
    }
    PackBlockValidBits(s_valid, vf, 0ULL, static_cast<uint64_t>(num_groups), dst.valid, d_any_null);
}

// ---------------------------------------------------------------------------
// Compact Single-Key Packed Sort for 8/16/32-bit & Narrowed I64/U64 Columns
// Uses tenzza::fusion::PackBiasI8/I16/I32ToU32 & PackPairU16ToU32 to fuse
// (gid, order_key) into a single uint32_t (G <= 65536, <=16-bit values) or
// uint64_t (G <= 2^24, <=32-bit values) RadixSortKeys call (zero pair sort).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t EncodeCompactOrderU32(const GaggDeviceCol &col,
                                                          int32_t eff_dtype, uint64_t r) {
    switch (eff_dtype) {
    case TENZZA_DTYPE_BOOL:
        return (static_cast<const uint8_t *>(col.data)[r] != 0u) ? 1u : 0u;
    case TENZZA_DTYPE_I8:
        return tenzza::fusion::PackBiasI8ToU32(static_cast<const int8_t *>(col.data)[r]);
    case TENZZA_DTYPE_U8:
        return static_cast<uint32_t>(static_cast<const uint8_t *>(col.data)[r]);
    case TENZZA_DTYPE_I16:
        return tenzza::fusion::PackBiasI16ToU32(static_cast<const int16_t *>(col.data)[r]);
    case TENZZA_DTYPE_U16:
        return static_cast<uint32_t>(static_cast<const uint16_t *>(col.data)[r]);
    case TENZZA_DTYPE_I32:
        return tenzza::fusion::PackBiasI32ToU32(static_cast<const int32_t *>(col.data)[r]);
    case TENZZA_DTYPE_U32:
        return static_cast<const uint32_t *>(col.data)[r];
    case TENZZA_DTYPE_F32:
        return tenzza::runtime::semantics::FloatSignPreservingOrderKey(
            static_cast<const float *>(col.data)[r]);
    default:
        return 0u;
    }
}

template <typename PackedT, uint32_t kValShift>
__launch_bounds__(256, 4)
__global__ void ExtPackCompactQuantileKeysKernel(GaggDeviceCol val_col, int32_t eff_dtype,
                                                 const uint64_t *agg_filter,
                                                 const uint32_t *d_row_gids, uint64_t num_rows,
                                                 uint32_t num_groups, PackedT *d_out,
                                                 uint32_t *d_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        const uint64_t r = base + tid;
        uint32_t keep = 0u;
        PackedT packed = 0;
        if (r < row_end) {
            const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
            if (gid < num_groups && (agg_filter == nullptr || RowIsValid(agg_filter, r)) &&
                ColRowValidFixed(val_col, r)) {
                const uint32_t ord = EncodeCompactOrderU32(val_col, eff_dtype, r);
                if constexpr (sizeof(PackedT) == 4u && kValShift == 16u) {
                    packed = tenzza::fusion::PackPairU16ToU32(static_cast<uint16_t>(gid),
                                                              static_cast<uint16_t>(ord));
                } else {
                    packed = (static_cast<PackedT>(gid) << kValShift) | static_cast<PackedT>(ord);
                }
                keep = 1u;
            }
        }
        const uint32_t pos = BlockCompactAlloc256(keep, d_cnt, s_scan, s_chunk, s_base);
        if (keep != 0u) d_out[pos] = packed;
    }
}

template <typename PackedT>
__global__ void ExtFindShiftedGroupRangesKernel(const PackedT *d_sorted, uint32_t vcnt,
                                                uint32_t val_shift, uint32_t *d_grp_start,
                                                uint32_t *d_grp_end) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(vcnt); i += stride) {
        const uint32_t g = static_cast<uint32_t>(d_sorted[i] >> val_shift);
        if (i == 0ULL || g != static_cast<uint32_t>(d_sorted[i - 1ULL] >> val_shift)) {
            d_grp_start[g] = static_cast<uint32_t>(i);
        }
        if (i + 1ULL == static_cast<uint64_t>(vcnt) ||
            g != static_cast<uint32_t>(d_sorted[i + 1ULL] >> val_shift)) {
            d_grp_end[g] = static_cast<uint32_t>(i + 1ULL);
        }
    }
}

template <typename PackedT>
__global__ void ExtFinalizeQuantilePackedDeltaKernel(
    const PackedT *d_sorted, const uint32_t *d_grp_start, const uint32_t *d_grp_end,
    uint64_t out_groups, uint64_t val_mask, uint64_t min_base, int32_t src_dtype, uint8_t is_cont,
    TenzzaAggExtSpec spec, void *dst_data, int32_t dst_dtype, uint64_t *dst_valid,
    uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint32_t start = d_grp_start[g];
            const uint32_t end = d_grp_end[g];
            const uint32_t n = (end > start) ? (end - start) : 0u;
            if (n == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else if (is_cont == 0u) {
                const uint32_t idx = tenzza::common::quantile::Index(n, spec);
                const uint64_t k =
                    min_base + (static_cast<uint64_t>(d_sorted[start + idx]) & val_mask);
                WriteDecodedValueConverted(dst_data, dst_dtype, g, src_dtype, k);
                vf = 1u;
            } else {
                uint32_t lo_i = 0u, hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, spec.quantile_q, spec.quantile_desc, lo_i, hi_i, frac);
                const uint64_t k_lo =
                    min_base + (static_cast<uint64_t>(d_sorted[start + lo_i]) & val_mask);
                const uint64_t k_hi =
                    min_base + (static_cast<uint64_t>(d_sorted[start + hi_i]) & val_mask);
                WriteQuantileCont64NoFma(dst_data, dst_dtype, g, src_dtype, k_lo, k_hi, frac,
                                         tenzza::common::quantile::IsNarrowDecimal(spec));
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

template <typename PackedT, uint32_t kValShift>
inline int32_t TryRunCompactPackedQuantileSort(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad, int32_t eff_dtype,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker) {
    if (d_row_gids == nullptr || num_rows == 0ULL || num_rows > 0xFFFFFFFFULL) {
        return kQuantileHistFallback;
    }
    const unsigned int end_bit = std::min<unsigned int>(
        static_cast<unsigned int>(sizeof(PackedT) * 8u),
        kValShift + static_cast<unsigned int>(QuantileBitsForCount(out_groups)));
    size_t rtmp_est = 0u;
    int ksel_est = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<PackedT>(
            nullptr, rtmp_est, static_cast<PackedT *>(nullptr), static_cast<PackedT *>(nullptr),
            ksel_est, static_cast<size_t>(num_rows), false, 0u, end_bit, nullptr))) {
        return kQuantileHistFallback;
    }
    const uint64_t need_bytes = static_cast<uint64_t>(num_rows) * sizeof(PackedT) * 2ULL +
                                static_cast<uint64_t>(rtmp_est) +
                                out_groups * 2ULL * sizeof(uint32_t) + (16ULL << 20);
    int32_t cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev < 0) {
        (void)hipGetLastError();
        cur_dev = 0;
    }
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
    uint64_t eff_free = 0ULL;
    (void)ComputeAggEffectiveFreeVram(cur_dev, prof, eff_free);
    const uint64_t min_res = std::min<uint64_t>(prof.ScratchReserveBytes(), 512ULL << 20);
    uint64_t soft_cap = (eff_free > min_res) ? (eff_free - min_res) : 0ULL;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        soft_cap = std::min<uint64_t>(soft_cap, rem);
    }
    if (need_bytes > soft_cap || (tracker.budget_bytes > 0ULL && !tracker.CanReserve(need_bytes))) {
        return kQuantileHistFallback;
    }

    DeviceBuf d_in(stream), d_cnt(stream), d_out(stream), d_rtmp(stream), d_grp_start(stream),
        d_grp_end(stream), d_any_nulls(stream);
    StreamSyncGuard sync_guard;
    if (!d_in.Alloc(static_cast<size_t>(num_rows) * sizeof(PackedT), &tracker) ||
        !d_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return kQuantileHistFallback;
    }
    sync_guard.Arm(stream);
    if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    ExtPackCompactQuantileKeysKernel<PackedT, kValShift><<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, eff_dtype, agg_filter, d_row_gids, num_rows, static_cast<uint32_t>(out_groups),
        d_in.As<PackedT>(), d_cnt.As<uint32_t>());
    uint32_t vcnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    d_cnt.Reset();

    if (vcnt == 0u) {
        sync_guard.Disarm();
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    size_t rtmp_bytes = 0u;
    int ksel = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<PackedT>(
            nullptr, rtmp_bytes, static_cast<PackedT *>(nullptr), static_cast<PackedT *>(nullptr),
            ksel, static_cast<size_t>(vcnt), false, 0u, end_bit, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const size_t g = static_cast<size_t>(out_groups);
    if (!d_out.Alloc(static_cast<size_t>(vcnt) * sizeof(PackedT), &tracker) ||
        !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, rtmp_bytes), &tracker) ||
        !d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_end.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
        return kQuantileHistFallback;
    }
    size_t run_rtmp = d_rtmp.bytes;
    ksel = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<PackedT>(
            d_rtmp.ptr, run_rtmp, d_in.As<PackedT>(), d_out.As<PackedT>(), ksel,
            static_cast<size_t>(vcnt), false, 0u, end_bit, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const PackedT *d_sorted_packed = (ksel == 0) ? d_in.As<PackedT>() : d_out.As<PackedT>();
    if (HipFail(hipMemsetAsync(d_grp_start.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_grp_end.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(vcnt));
    ExtFindShiftedGroupRangesKernel<PackedT><<<fgrid, kBlockThreads, 0, stream>>>(
        d_sorted_packed, vcnt, kValShift, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint64_t val_mask = (1ULL << kValShift) - 1ULL;
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantilePackedDeltaKernel<PackedT><<<ggrid, kBlockThreads, 0, stream>>>(
            d_sorted_packed, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), out_groups,
            val_mask, 0ULL, eff_dtype, is_cont, es, dst.d_data,
            dst.dtype, dst.d_valid_bits, d_any_nulls.As<uint32_t>() + qi);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = out_groups;
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

template <typename KeyT>
inline int32_t EvalGroupedSmallGNumericQuantilesHistSelect(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker) {
    if (out_groups < 2ULL || q_count == 0u) return kQuantileHistFallback;
    if (out_groups > static_cast<uint64_t>(kGroupedQHistSmallGMax)) {
        if (out_groups > static_cast<uint64_t>(kGroupedQHistMaxGroups) ||
            ad.val_col.data == nullptr || ad.val_col.is_flex_varchar != 0u ||
            ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            return kQuantileHistFallback;
        }
        int32_t eff_dt = ad.val_col.dtype;
        const uint8_t fw = ad.val_col.fixed_width;
        if (fw != 0u) {
            if (IsSignedIntDType(eff_dt)) {
                if (fw == 1u) eff_dt = TENZZA_DTYPE_I8;
                else if (fw == 2u) eff_dt = TENZZA_DTYPE_I16;
                else if (fw == 4u) eff_dt = TENZZA_DTYPE_I32;
                else if (fw == 8u) eff_dt = TENZZA_DTYPE_I64;
                else return kQuantileHistFallback;
            } else if (IsUnsignedIntDType(eff_dt)) {
                if (fw == 1u) eff_dt = TENZZA_DTYPE_U8;
                else if (fw == 2u) eff_dt = TENZZA_DTYPE_U16;
                else if (fw == 4u) eff_dt = TENZZA_DTYPE_U32;
                else if (fw == 8u) eff_dt = TENZZA_DTYPE_U64;
                else return kQuantileHistFallback;
            } else if (eff_dt == TENZZA_DTYPE_F32 && fw != 4u) {
                return kQuantileHistFallback;
            } else if (eff_dt == TENZZA_DTYPE_BOOL && fw != 1u) {
                return kQuantileHistFallback;
            }
        }
        if (eff_dt == TENZZA_DTYPE_BOOL || eff_dt == TENZZA_DTYPE_I8 || eff_dt == TENZZA_DTYPE_U8) {
            return TryRunCompactPackedQuantileSort<uint32_t, 8u>(
                stream, h_meta, ad, eff_dt, ext_specs, q_indices, q_count, aggs, d_row_gids,
                num_rows, out_groups, destinations, finished, tracker);
        }
        if (eff_dt == TENZZA_DTYPE_I16 || eff_dt == TENZZA_DTYPE_U16) {
            if (out_groups <= 65536ULL) {
                return TryRunCompactPackedQuantileSort<uint32_t, 16u>(
                    stream, h_meta, ad, eff_dt, ext_specs, q_indices, q_count, aggs, d_row_gids,
                    num_rows, out_groups, destinations, finished, tracker);
            }
            return TryRunCompactPackedQuantileSort<uint64_t, 16u>(
                stream, h_meta, ad, eff_dt, ext_specs, q_indices, q_count, aggs, d_row_gids,
                num_rows, out_groups, destinations, finished, tracker);
        }
        if (eff_dt == TENZZA_DTYPE_I32 || eff_dt == TENZZA_DTYPE_U32 ||
            eff_dt == TENZZA_DTYPE_F32) {
            return TryRunCompactPackedQuantileSort<uint64_t, 32u>(
                stream, h_meta, ad, eff_dt, ext_specs, q_indices, q_count, aggs, d_row_gids,
                num_rows, out_groups, destinations, finished, tracker);
        }
        return kQuantileHistFallback;
    }
    const uint32_t ng = static_cast<uint32_t>(out_groups);
    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

    uint32_t initial_bits = 64u;
    switch (ad.val_col.dtype) {
    case TENZZA_DTYPE_BOOL:
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:   initial_bits = 8u; break;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  initial_bits = 16u; break;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:  initial_bits = 32u; break;
    default:            initial_bits = 64u; break;
    }
    const uint32_t shift0 = (initial_bits > 8u) ? (initial_bits - 8u) : 0u;
    const uint64_t top_mask = (shift0 > 0u) ? (0xFFULL << shift0) : 0xFFULL;

    DeviceBuf d_hist;
    DeviceBuf d_gmin;
    DeviceBuf d_gmax;
    const size_t hist_bytes = static_cast<size_t>(ng) * 256u * sizeof(uint32_t);
    const size_t mm_bytes = static_cast<size_t>(ng) * sizeof(uint64_t);
    if (!d_hist.Alloc(hist_bytes, &tracker) || !d_gmin.Alloc(mm_bytes, &tracker) ||
        !d_gmax.Alloc(mm_bytes, &tracker)) {
        return kQuantileHistFallback;
    }
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);

    if (HipFail(hipMemsetAsync(d_hist.ptr, 0, hist_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_gmin.ptr, 0xFF, mm_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_gmax.ptr, 0, mm_bytes, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (ng <= kGroupedQHistSmemMaxGroups) {
        ExtQuantileGroupedHistPass1Kernel<true><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, ng, shift0, d_hist.As<uint32_t>(),
            d_gmin.As<uint64_t>(), d_gmax.As<uint64_t>());
    } else {
        ExtQuantileGroupedHistPass1Kernel<false><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, ng, shift0, d_hist.As<uint32_t>(),
            d_gmin.As<uint64_t>(), d_gmax.As<uint64_t>());
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    std::vector<uint32_t> h_hist(static_cast<size_t>(ng) * 256u, 0u);
    std::vector<uint64_t> h_gmin(ng, ~0ULL);
    std::vector<uint64_t> h_gmax(ng, 0ULL);
    if (HipFail(hipMemcpyAsync(h_hist.data(), d_hist.ptr, hist_bytes, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(h_gmin.data(), d_gmin.ptr, mm_bytes, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(h_gmax.data(), d_gmax.ptr, mm_bytes, hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    d_hist.Reset();
    d_gmin.Reset();
    d_gmax.Reset();

    struct LiveBucket {
        uint32_t gid;
        uint64_t mask;
        uint64_t val;
        uint32_t count;
        uint32_t shift; // bit position of last resolved byte
        uint64_t bmin;
        uint64_t bmax;
        bool has_exact_mm;
        bool resolved;
        uint64_t exact_key;
    };
    struct TargetRef {
        int32_t bkt_idx = -1; // -1 if null or direct resolved
        uint32_t rank_in_bkt = 0u;
        uint64_t direct_key = 0ULL;
        bool resolved = false;
    };

    std::vector<LiveBucket> bkts;
    bkts.reserve(static_cast<size_t>(ng) * 4u);
    std::vector<TargetRef> lo_refs(static_cast<size_t>(q_count) * ng);
    std::vector<TargetRef> hi_refs(static_cast<size_t>(q_count) * ng);
    std::vector<double> q_fracs(static_cast<size_t>(q_count) * ng, 0.0);
    std::vector<uint8_t> grp_empty(ng, 0u);

    auto find_or_add_bkt = [&](uint32_t g, uint64_t mask, uint64_t val, uint32_t cnt, uint32_t sh,
                               uint64_t bmin, uint64_t bmax, bool exact_mm) -> int32_t {
        for (size_t i = 0; i < bkts.size(); ++i) {
            if (bkts[i].gid == g && bkts[i].mask == mask && bkts[i].val == val) {
                return static_cast<int32_t>(i);
            }
        }
        LiveBucket lb{};
        lb.gid = g;
        lb.mask = mask;
        lb.val = val;
        lb.count = cnt;
        lb.shift = sh;
        lb.bmin = bmin;
        lb.bmax = bmax;
        lb.has_exact_mm = exact_mm;
        lb.resolved = (sh == 0u) || (exact_mm && bmin == bmax);
        lb.exact_key = (exact_mm && bmin == bmax) ? bmin : val;
        bkts.push_back(lb);
        return static_cast<int32_t>(bkts.size() - 1u);
    };

    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t *gh = h_hist.data() + static_cast<size_t>(g) * 256u;
        uint32_t prefix[257];
        prefix[0] = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) prefix[b + 1u] = prefix[b] + gh[b];
        const uint32_t n = prefix[256];
        if (n == 0u) {
            grp_empty[g] = 1u;
            continue;
        }
        const bool grp_const = (h_gmin[g] == h_gmax[g]);
        const bool single_bin = [&]() {
            uint32_t nz = 0u;
            for (uint32_t b = 0u; b < 256u; ++b) nz += (gh[b] != 0u) ? 1u : 0u;
            return nz == 1u;
        }();
        auto locate_rank = [&](uint32_t rank) -> TargetRef {
            TargetRef tr{};
            if (grp_const) {
                tr.bkt_idx = -1;
                tr.rank_in_bkt = 0u;
                tr.direct_key = h_gmin[g];
                tr.resolved = true;
                return tr;
            }
            uint32_t lo = 0u;
            uint32_t hi = 256u;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1u;
                if (prefix[mid] <= rank) lo = mid;
                else hi = mid;
            }
            const uint32_t b = lo;
            const uint32_t off = rank - prefix[b];
            const uint64_t bval = static_cast<uint64_t>(b) << shift0;
            if (shift0 == 0u) {
                tr.bkt_idx = -1;
                tr.rank_in_bkt = 0u;
                tr.direct_key = bval;
                tr.resolved = true;
                return tr;
            }
            tr.bkt_idx = find_or_add_bkt(g, top_mask, bval, gh[b], shift0,
                                         single_bin ? h_gmin[g] : bval,
                                         single_bin ? h_gmax[g] : (bval | ((1ULL << shift0) - 1ULL)),
                                         single_bin);
            tr.rank_in_bkt = off;
            tr.direct_key = bkts[static_cast<size_t>(tr.bkt_idx)].exact_key;
            tr.resolved = bkts[static_cast<size_t>(tr.bkt_idx)].resolved;
            return tr;
        };

        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const auto &es = ext_specs[orig];
            const bool is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT);
            const size_t idx = static_cast<size_t>(qi) * ng + g;
            if (!is_cont) {
                const uint32_t ridx = tenzza::common::quantile::Index(n, es);
                lo_refs[idx] = locate_rank(ridx);
                hi_refs[idx] = lo_refs[idx];
                q_fracs[idx] = 0.0;
            } else {
                uint32_t lo_i = 0u;
                uint32_t hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, es.quantile_q, es.quantile_desc, lo_i, hi_i, frac);
                lo_refs[idx] = locate_rank(lo_i);
                hi_refs[idx] = (hi_i == lo_i) ? lo_refs[idx] : locate_rank(hi_i);
                q_fracs[idx] = frac;
            }
        }
    }

    // Iterative 8-bit zoom passes whenever any live bucket is oversized (handles skewed
    // distributions, narrow timestamp ranges, and small integers stored in I64).
    for (uint32_t pass = 0u; pass < 3u; ++pass) {
        uint64_t total_live = 0ULL;
        uint32_t max_live = 0u;
        uint32_t unresolved_cnt = 0u;
        bool all_terminal_8 = true;
        for (const auto &lb : bkts) {
            if (!lb.resolved && lb.shift > 0u) {
                total_live += lb.count;
                if (lb.count > max_live) max_live = lb.count;
                ++unresolved_cnt;
                if (lb.shift != 8u) all_terminal_8 = false;
            }
        }
        const bool do_terminal_smem =
            (unresolved_cnt > 0u && unresolved_cnt <= kGroupedQHistSmemMaxZoom &&
             all_terminal_8 && total_live > 65536u);
        if (!do_terminal_smem && max_live <= kGroupedQHistZoomSingleThresh &&
            total_live <= kGroupedQHistZoomTotalThresh) {
            break;
        }

        std::vector<uint32_t> zoom_bkt_ids;
        std::vector<GroupedQHistZoomDesc> h_zdesc;
        std::vector<uint16_t> h_zbeg(ng, 0u);
        std::vector<uint16_t> h_zend(ng, 0u);
        for (uint32_t g = 0u; g < ng; ++g) {
            h_zbeg[g] = static_cast<uint16_t>(h_zdesc.size());
            for (size_t bi = 0; bi < bkts.size(); ++bi) {
                const auto &lb = bkts[bi];
                if (lb.gid != g || lb.resolved || lb.shift == 0u) continue;
                // For terminal 1-byte remaining buckets (e.g. 16-bit ints after Pass 1), a single
                // SMEM zoom pass resolves targets directly with zero candidate compaction/sort.
                const bool terminal_smem_zoom =
                    (lb.shift == 8u && total_live > 65536u &&
                     h_zdesc.size() < kGroupedQHistSmemMaxZoom);
                const bool need_zoom =
                    terminal_smem_zoom ||
                    (lb.count > kGroupedQHistZoomSingleThresh) ||
                    (total_live > kGroupedQHistZoomTotalThresh && lb.count > 65536u);
                if (!need_zoom) continue;
                if (h_zdesc.size() >= kGroupedQHistMaxZoomSlots) break;
                uint32_t zshift = (lb.shift >= 8u) ? (lb.shift - 8u) : 0u;
                uint64_t zmask = lb.mask;
                uint64_t zval = lb.val;
                if (lb.has_exact_mm && lb.bmin < lb.bmax) {
                    const uint32_t diff_bits = QuantileHighestBitPos64(lb.bmin ^ lb.bmax);
                    zshift = (diff_bits > 8u) ? (diff_bits - 8u) : 0u;
                    const uint32_t top_keep = zshift + 8u;
                    zmask = lb.mask | ((top_keep >= 64u) ? 0ULL : (~0ULL << top_keep));
                    zval = lb.bmin & zmask;
                }
                GroupedQHistZoomDesc zd{};
                zd.prefix_mask = zmask;
                zd.prefix_val = zval;
                zd.shift = zshift;
                zd.gid = g;
                h_zdesc.push_back(zd);
                zoom_bkt_ids.push_back(static_cast<uint32_t>(bi));
            }
            h_zend[g] = static_cast<uint16_t>(h_zdesc.size());
        }
        if (h_zdesc.empty()) break;

        const uint32_t num_zoom = static_cast<uint32_t>(h_zdesc.size());
        DeviceBuf d_zbeg, d_zend, d_zdesc, d_zhist, d_zmin, d_zmax;
        const size_t zhist_bytes = static_cast<size_t>(num_zoom) * 256u * sizeof(uint32_t);
        const size_t zmm_bytes = static_cast<size_t>(num_zoom) * sizeof(uint64_t);
        if (!d_zbeg.Alloc(ng * sizeof(uint16_t), &tracker) ||
            !d_zend.Alloc(ng * sizeof(uint16_t), &tracker) ||
            !d_zdesc.Alloc(num_zoom * sizeof(GroupedQHistZoomDesc), &tracker) ||
            !d_zhist.Alloc(zhist_bytes, &tracker) || !d_zmin.Alloc(zmm_bytes, &tracker) ||
            !d_zmax.Alloc(zmm_bytes, &tracker)) {
            return kQuantileHistFallback;
        }
        if (HipFail(hipMemcpyAsync(d_zbeg.ptr, h_zbeg.data(), ng * sizeof(uint16_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_zend.ptr, h_zend.data(), ng * sizeof(uint16_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_zdesc.ptr, h_zdesc.data(),
                                   num_zoom * sizeof(GroupedQHistZoomDesc), hipMemcpyHostToDevice,
                                   stream)) ||
            HipFail(hipMemsetAsync(d_zhist.ptr, 0, zhist_bytes, stream)) ||
            HipFail(hipMemsetAsync(d_zmin.ptr, 0xFF, zmm_bytes, stream)) ||
            HipFail(hipMemsetAsync(d_zmax.ptr, 0, zmm_bytes, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        if (num_zoom <= kGroupedQHistSmemMaxZoom) {
            const size_t zsmem = static_cast<size_t>(num_zoom) * 256u * sizeof(uint32_t);
            ExtQuantileGroupedZoomKernel<true><<<rgrid, kBlockThreads, zsmem, stream>>>(
                ad.val_col, agg_filter, d_row_gids, num_rows, ng, d_zbeg.As<uint16_t>(),
                d_zend.As<uint16_t>(), d_zdesc.As<GroupedQHistZoomDesc>(), num_zoom,
                d_zhist.As<uint32_t>(), d_zmin.As<uint64_t>(), d_zmax.As<uint64_t>());
        } else {
            ExtQuantileGroupedZoomKernel<false><<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, agg_filter, d_row_gids, num_rows, ng, d_zbeg.As<uint16_t>(),
                d_zend.As<uint16_t>(), d_zdesc.As<GroupedQHistZoomDesc>(), num_zoom,
                d_zhist.As<uint32_t>(), d_zmin.As<uint64_t>(), d_zmax.As<uint64_t>());
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        std::vector<uint32_t> h_zhist(static_cast<size_t>(num_zoom) * 256u, 0u);
        std::vector<uint64_t> h_zmin(num_zoom, ~0ULL);
        std::vector<uint64_t> h_zmax(num_zoom, 0ULL);
        if (HipFail(hipMemcpyAsync(h_zhist.data(), d_zhist.ptr, zhist_bytes, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipMemcpyAsync(h_zmin.data(), d_zmin.ptr, zmm_bytes, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipMemcpyAsync(h_zmax.data(), d_zmax.ptr, zmm_bytes, hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncExtStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        std::vector<int32_t> bkt_to_z(bkts.size(), -1);
        for (uint32_t z = 0u; z < num_zoom; ++z) bkt_to_z[zoom_bkt_ids[z]] = static_cast<int32_t>(z);

        std::vector<std::vector<uint32_t>> zprefix(num_zoom, std::vector<uint32_t>(257u, 0u));
        std::vector<uint8_t> z_single_bin(num_zoom, 0u);
        for (uint32_t z = 0u; z < num_zoom; ++z) {
            const uint32_t *zh = h_zhist.data() + static_cast<size_t>(z) * 256u;
            uint32_t nz = 0u;
            for (uint32_t b = 0u; b < 256u; ++b) {
                zprefix[z][b + 1u] = zprefix[z][b] + zh[b];
                nz += (zh[b] != 0u) ? 1u : 0u;
            }
            z_single_bin[z] = (nz == 1u) ? 1u : 0u;
            if (h_zmin[z] == h_zmax[z]) {
                bkts[zoom_bkt_ids[z]].resolved = true;
                bkts[zoom_bkt_ids[z]].exact_key = h_zmin[z];
            }
        }

        auto update_ref = [&](TargetRef &tr) {
            if (tr.resolved || tr.bkt_idx < 0 ||
                static_cast<size_t>(tr.bkt_idx) >= bkt_to_z.size()) {
                return;
            }
            const int32_t z = bkt_to_z[static_cast<size_t>(tr.bkt_idx)];
            if (z < 0) return;
            const uint32_t uz = static_cast<uint32_t>(z);
            if (h_zmin[uz] == h_zmax[uz]) {
                tr.resolved = true;
                tr.direct_key = h_zmin[uz];
                tr.bkt_idx = -1;
                return;
            }
            const auto &zp = zprefix[uz];
            uint32_t lo = 0u;
            uint32_t hi = 256u;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1u;
                if (zp[mid] <= tr.rank_in_bkt) lo = mid;
                else hi = mid;
            }
            const uint32_t sub = lo;
            const uint32_t new_off = tr.rank_in_bkt - zp[sub];
            const auto &zd = h_zdesc[uz];
            const uint64_t new_mask = zd.prefix_mask | (0xFFULL << zd.shift);
            const uint64_t new_val = zd.prefix_val | (static_cast<uint64_t>(sub) << zd.shift);
            if (zd.shift == 0u) {
                tr.resolved = true;
                tr.direct_key = new_val;
                tr.bkt_idx = -1;
                return;
            }
            const uint32_t sub_cnt = zp[sub + 1u] - zp[sub];
            const bool exact_mm = (z_single_bin[uz] != 0u);
            const int32_t nb =
                find_or_add_bkt(zd.gid, new_mask, new_val, sub_cnt, zd.shift,
                                exact_mm ? h_zmin[uz] : new_val,
                                exact_mm ? h_zmax[uz] : (new_val | ((1ULL << zd.shift) - 1ULL)),
                                exact_mm);
            tr.bkt_idx = nb;
            tr.rank_in_bkt = new_off;
            tr.resolved = bkts[static_cast<size_t>(nb)].resolved;
            tr.direct_key = bkts[static_cast<size_t>(nb)].exact_key;
        };

        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            for (uint32_t g = 0u; g < ng; ++g) {
                if (grp_empty[g] != 0u) continue;
                const size_t idx = static_cast<size_t>(qi) * ng + g;
                update_ref(lo_refs[idx]);
                update_ref(hi_refs[idx]);
            }
        }

        // Retire old zoomed parent buckets so they are not counted as live.
        for (uint32_t z = 0u; z < num_zoom; ++z) {
            bkts[zoom_bkt_ids[z]].resolved = true;
        }
    }

    // Collect surviving unresolved live buckets grouped by gid for O(1) compaction.
    std::vector<int32_t> old_to_compact(bkts.size(), -1);
    std::vector<uint32_t> compact_bkt_cnt;
    std::vector<uint32_t> compact_bkt_off;
    GroupedQHistCompactSpec h_spec{};
    uint64_t total_cand = 0ULL;

    // Identify which buckets are actually still referenced by any unresolved TargetRef.
    std::vector<uint8_t> bkt_used(bkts.size(), 0u);
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        for (uint32_t g = 0u; g < ng; ++g) {
            if (grp_empty[g] != 0u) continue;
            const size_t idx = static_cast<size_t>(qi) * ng + g;
            const auto &lr = lo_refs[idx];
            if (!lr.resolved && lr.bkt_idx >= 0 &&
                static_cast<size_t>(lr.bkt_idx) < bkts.size()) {
                bkt_used[static_cast<size_t>(lr.bkt_idx)] = 1u;
            }
            const auto &hr = hi_refs[idx];
            if (!hr.resolved && hr.bkt_idx >= 0 &&
                static_cast<size_t>(hr.bkt_idx) < bkts.size()) {
                bkt_used[static_cast<size_t>(hr.bkt_idx)] = 1u;
            }
        }
    }

    for (uint32_t g = 0u; g < ng; ++g) {
        h_spec.grp_bkt_begin[g] = static_cast<uint16_t>(h_spec.num_bkts);
        for (size_t bi = 0; bi < bkts.size(); ++bi) {
            if (!bkt_used[bi] || bkts[bi].gid != g || bkts[bi].resolved) continue;
            if (h_spec.num_bkts >= kGroupedQHistMaxLiveBkts) return kQuantileHistFallback;
            const uint32_t cb = h_spec.num_bkts++;
            old_to_compact[bi] = static_cast<int32_t>(cb);
            h_spec.bkt_mask[cb] = bkts[bi].mask;
            h_spec.bkt_val[cb] = bkts[bi].val;
            compact_bkt_off.push_back(static_cast<uint32_t>(total_cand));
            compact_bkt_cnt.push_back(bkts[bi].count);
            total_cand += bkts[bi].count;
        }
        h_spec.grp_bkt_end[g] = static_cast<uint16_t>(h_spec.num_bkts);
    }

    if (total_cand > static_cast<uint64_t>(kGroupedQHistMaxCandRows)) {
        return kQuantileHistFallback;
    }

    DeviceBuf d_sorted_keys(stream);
    if (total_cand > 0ULL) {
        const uint32_t tc = static_cast<uint32_t>(total_cand);
        const uint32_t nb = h_spec.num_bkts;
        constexpr unsigned int kKeyBits = static_cast<unsigned int>(sizeof(KeyT) * 8u);
        DeviceBuf d_spec(stream), d_bkt_cur(stream), d_keys_a(stream), d_keys_b(stream),
            d_bkt_a(stream), d_bkt_b(stream), d_rtmp(stream);
        if (!d_spec.Alloc(sizeof(GroupedQHistCompactSpec), &tracker) ||
            !d_bkt_cur.Alloc(nb * sizeof(uint32_t), &tracker) ||
            !d_keys_a.Alloc(static_cast<size_t>(tc) * sizeof(KeyT), &tracker) ||
            !d_keys_b.Alloc(static_cast<size_t>(tc) * sizeof(KeyT), &tracker) ||
            !d_bkt_a.Alloc(static_cast<size_t>(tc) * sizeof(uint32_t), &tracker) ||
            !d_bkt_b.Alloc(static_cast<size_t>(tc) * sizeof(uint32_t), &tracker)) {
            return kQuantileHistFallback;
        }
        if (HipFail(hipMemcpyAsync(d_spec.ptr, &h_spec, sizeof(GroupedQHistCompactSpec),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_bkt_cur.ptr, compact_bkt_off.data(), nb * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        ExtQuantileGroupedCompactCandKernel<KeyT><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, ng,
            d_spec.As<GroupedQHistCompactSpec>(), d_bkt_cur.As<uint32_t>(), d_keys_a.As<KeyT>(),
            d_bkt_a.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        size_t tmp1 = 0;
        size_t tmp2 = 0;
        int ksel1 = 0, vsel1 = 0, ksel2 = 0, vsel2 = 0;
        const uint32_t bkt_end_bit = QuantileBitsForCount(nb);
        if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<KeyT, uint32_t>(
                nullptr, tmp1, static_cast<KeyT *>(nullptr), static_cast<KeyT *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ksel1, vsel1,
                tc, false, 0u, kKeyBits, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (nb > 1u &&
            HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint32_t, KeyT>(
                nullptr, tmp2, static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                static_cast<KeyT *>(nullptr), static_cast<KeyT *>(nullptr), ksel2, vsel2, tc, false,
                0u, bkt_end_bit, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const size_t tmp_bytes = std::max<size_t>(kScratchAlign, std::max(tmp1, tmp2));
        if (!d_rtmp.Alloc(tmp_bytes, &tracker)) return kQuantileHistFallback;
        size_t s1 = d_rtmp.bytes;
        ksel1 = 0;
        vsel1 = 0;
        if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<KeyT, uint32_t>(
                d_rtmp.ptr, s1, d_keys_a.As<KeyT>(), d_keys_b.As<KeyT>(), d_bkt_a.As<uint32_t>(),
                d_bkt_b.As<uint32_t>(), ksel1, vsel1, tc, false, 0u, kKeyBits, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (nb > 1u) {
            size_t s2 = d_rtmp.bytes;
            ksel2 = vsel1;
            vsel2 = ksel1;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint32_t, KeyT>(
                    d_rtmp.ptr, s2, d_bkt_a.As<uint32_t>(), d_bkt_b.As<uint32_t>(),
                    d_keys_a.As<KeyT>(), d_keys_b.As<KeyT>(), ksel2, vsel2, tc, false, 0u,
                    bkt_end_bit, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            d_sorted_keys = (vsel2 == 0) ? std::move(d_keys_a) : std::move(d_keys_b);
        } else {
            d_sorted_keys = (ksel1 == 0) ? std::move(d_keys_a) : std::move(d_keys_b);
        }
    }

    // Build finalize descriptors for all q_count quantiles and write in one batched upload.
    std::vector<GroupedQHistFinalItem> h_items(static_cast<size_t>(q_count) * ng);
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        for (uint32_t g = 0u; g < ng; ++g) {
            const size_t idx = static_cast<size_t>(qi) * ng + g;
            GroupedQHistFinalItem &it = h_items[idx];
            it = GroupedQHistFinalItem{};
            it.is_cont = is_cont;
            if (grp_empty[g] != 0u) {
                it.is_null = 1u;
                continue;
            }
            const auto &lr = lo_refs[idx];
            if (lr.resolved) {
                it.lo_direct = 1u;
                it.lo_key = lr.direct_key;
            } else {
                if (lr.bkt_idx < 0 ||
                    static_cast<size_t>(lr.bkt_idx) >= old_to_compact.size() ||
                    old_to_compact[static_cast<size_t>(lr.bkt_idx)] < 0) {
                    return kQuantileHistFallback;
                }
                const uint32_t cb =
                    static_cast<uint32_t>(old_to_compact[static_cast<size_t>(lr.bkt_idx)]);
                it.lo_direct = 0u;
                it.lo_cand_idx = compact_bkt_off[cb] + lr.rank_in_bkt;
            }
            if (is_cont != 0u) {
                const auto &hr = hi_refs[idx];
                if (hr.resolved) {
                    it.hi_direct = 1u;
                    it.hi_key = hr.direct_key;
                } else {
                    if (hr.bkt_idx < 0 ||
                        static_cast<size_t>(hr.bkt_idx) >= old_to_compact.size() ||
                        old_to_compact[static_cast<size_t>(hr.bkt_idx)] < 0) {
                        return kQuantileHistFallback;
                    }
                    const uint32_t cb =
                        static_cast<uint32_t>(old_to_compact[static_cast<size_t>(hr.bkt_idx)]);
                    it.hi_direct = 0u;
                    it.hi_cand_idx = compact_bkt_off[cb] + hr.rank_in_bkt;
                }
                it.frac = q_fracs[idx];
            }
        }
    }

    DeviceBuf d_items;
    DeviceBuf d_any_nulls;
    const size_t items_bytes = h_items.size() * sizeof(GroupedQHistFinalItem);
    if (!d_items.Alloc(items_bytes, &tracker) ||
        !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
        return kQuantileHistFallback;
    }
    if (HipFail(hipMemcpyAsync(d_items.ptr, h_items.data(), items_bytes, hipMemcpyHostToDevice,
                               stream)) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        TenzzaColumnView &dst = destinations[orig];
        GroupedQHistDstDesc dd{dst.d_data, dst.d_valid_bits, dst.dtype,
                               tenzza::common::quantile::IsNarrowDecimal(ext_specs[orig])};
        ExtQuantileGroupedHistFinalizeKernel<KeyT><<<1u, kBlockThreads, 0, stream>>>(
            d_sorted_keys.As<KeyT>(), d_items.As<GroupedQHistFinalItem>() + static_cast<size_t>(qi) * ng,
            ng, ad.val_col.dtype, dd, d_any_nulls.As<uint32_t>() + qi);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = out_groups;
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Direct 64-bit Value + uint16_t GID 2-Step Radix Sort for Medium-G (65..65535)
// Eliminates CountingScatter's random scatter + large-group repack + scatter-back
// passes while cutting gid sort payload in half (2 bytes vs 4 bytes) and using
// ~1.2 GB less VRAM than CountingScatter on 100M-row 64-bit inputs.
// ---------------------------------------------------------------------------

__launch_bounds__(256, 4)
__global__ void ExtPackValidGid16Key64Kernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                             const uint32_t *d_row_gids, uint64_t num_rows,
                                             uint32_t num_groups, uint64_t *d_keys_out,
                                             uint16_t *d_gids_out, uint32_t *d_cnt,
                                             uint64_t *d_minmax) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    uint64_t l_min = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t l_max = 0ULL;
    bool l_any = false;

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        const uint64_t r = base + tid;
        uint32_t keep = 0u;
        uint64_t ord = 0ULL;
        uint16_t g16 = 0u;
        if (r < row_end) {
            const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
            if (gid < num_groups && (agg_filter == nullptr || RowIsValid(agg_filter, r)) &&
                ColRowValidFixed(val_col, r)) {
                ord = EncodeSignPreservingOrderKey64Fixed(val_col, r);
                g16 = static_cast<uint16_t>(gid);
                keep = 1u;
                if (!l_any || ord < l_min) l_min = ord;
                if (!l_any || ord > l_max) l_max = ord;
                l_any = true;
            }
        }
        const uint32_t pos = BlockCompactAlloc256(keep, d_cnt, s_scan, s_chunk, s_base);
        if (keep != 0u) {
            d_keys_out[pos] = ord;
            d_gids_out[pos] = g16;
        }
    }

    s_min[tid] = l_any ? l_min : 0xFFFFFFFFFFFFFFFFULL;
    s_max[tid] = l_any ? l_max : 0ULL;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u && s_min[0] <= s_max[0]) {
        if (s_min[0] < *reinterpret_cast<const volatile uint64_t *>(&d_minmax[0])) {
            AtomicMinU64(&d_minmax[0], s_min[0]);
        }
        if (s_max[0] > *reinterpret_cast<const volatile uint64_t *>(&d_minmax[1])) {
            AtomicMaxU64(&d_minmax[1], s_max[0]);
        }
    }
}

__global__ void ExtMarkNonEmptyU16GidsKernel(const uint16_t *d_gids, uint32_t vcnt,
                                             uint8_t *d_non_empty) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(vcnt); i += stride) {
        const uint32_t g = static_cast<uint32_t>(d_gids[i]);
        if (d_non_empty[g] == 0u) d_non_empty[g] = 1u;
    }
}

__global__ void ExtFinalizeConstQuantileKernel(const uint8_t *d_non_empty, uint64_t out_groups,
                                               uint64_t const_key, int32_t src_dtype,
                                               void *dst_data, int32_t dst_dtype,
                                               uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            if (d_non_empty[g] == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else {
                WriteDecodedValueConverted(dst_data, dst_dtype, g, src_dtype, const_key);
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

template <typename PackedT>
__global__ void ExtFuseGid16DeltaKeyKernel(const uint64_t *d_keys_in, const uint16_t *d_gids_in,
                                           uint32_t vcnt, uint64_t min_base, uint32_t val_bits,
                                           PackedT *d_packed_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(vcnt); i += stride) {
        const PackedT g = static_cast<PackedT>(d_gids_in[i]);
        const PackedT d = static_cast<PackedT>(d_keys_in[i] - min_base);
        d_packed_out[i] = (g << val_bits) | d;
    }
}

__global__ void ExtFuseGid16DeltaKeyInPlace64Kernel(uint64_t *d_keys_inout,
                                                    const uint16_t *d_gids_in, uint32_t vcnt,
                                                    uint64_t min_base, uint32_t val_bits) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(vcnt); i += stride) {
        const uint64_t g = static_cast<uint64_t>(d_gids_in[i]);
        const uint64_t d = d_keys_inout[i] - min_base;
        d_keys_inout[i] = (g << val_bits) | d;
    }
}

__global__ void ExtFindU16GroupRangesKernel(const uint16_t *d_sorted_gids, uint32_t vcnt,
                                            uint32_t *d_grp_start, uint32_t *d_grp_end) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(vcnt); i += stride) {
        const uint32_t g = static_cast<uint32_t>(d_sorted_gids[i]);
        if (i == 0ULL || g != static_cast<uint32_t>(d_sorted_gids[i - 1ULL])) {
            d_grp_start[g] = static_cast<uint32_t>(i);
        }
        if (i + 1ULL == static_cast<uint64_t>(vcnt) ||
            g != static_cast<uint32_t>(d_sorted_gids[i + 1ULL])) {
            d_grp_end[g] = static_cast<uint32_t>(i + 1ULL);
        }
    }
}

__global__ void ExtFinalizeQuantileSorted64Kernel(const uint64_t *d_sorted_keys,
                                                  const uint32_t *d_grp_start,
                                                  const uint32_t *d_grp_end, uint64_t out_groups,
                                                  int32_t src_dtype, uint8_t is_cont, TenzzaAggExtSpec spec, void *dst_data, int32_t dst_dtype,
                                                  uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint32_t start = d_grp_start[g];
            const uint32_t end = d_grp_end[g];
            const uint32_t n = (end > start) ? (end - start) : 0u;
            if (n == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else if (is_cont == 0u) {
                const uint32_t idx = tenzza::common::quantile::Index(n, spec);
                WriteDecodedValueConverted(dst_data, dst_dtype, g, src_dtype,
                                           d_sorted_keys[start + idx]);
                vf = 1u;
            } else {
                uint32_t lo_i = 0u;
                uint32_t hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, spec.quantile_q, spec.quantile_desc, lo_i, hi_i, frac);
                WriteQuantileCont64NoFma(dst_data, dst_dtype, g, src_dtype,
                                         d_sorted_keys[start + lo_i], d_sorted_keys[start + hi_i],
                                         frac, tenzza::common::quantile::IsNarrowDecimal(spec));
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

inline int32_t TryEvalGroupedQuantilesDirect64Sort(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker,
    bool &handled_out) {
    handled_out = false;
    if (d_row_gids == nullptr || num_rows == 0ULL || num_rows > 0xFFFFFFFFULL ||
        out_groups <= 64ULL || out_groups > 65535ULL || num_rows < out_groups * 512ULL) {
        return TENZZA_AGG_OK;
    }

    const unsigned int gid_end_bit = static_cast<unsigned int>(QuantileBitsForCount(out_groups));
    size_t t1_est = 0u;
    size_t t2_est = 0u;
    int est_k1 = 0, est_v1 = 0, est_k2 = 0, est_v2 = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint64_t, uint16_t>(
            nullptr, t1_est, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<uint16_t *>(nullptr), static_cast<uint16_t *>(nullptr), est_k1, est_v1,
            static_cast<size_t>(num_rows), false, 0u, 64u, nullptr)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint16_t, uint64_t>(
            nullptr, t2_est, static_cast<uint16_t *>(nullptr), static_cast<uint16_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr), est_k2, est_v2,
            static_cast<size_t>(num_rows), false, 0u, gid_end_bit, nullptr))) {
        return TENZZA_AGG_OK;
    }
    const uint64_t need_bytes =
        static_cast<uint64_t>(num_rows) * (sizeof(uint64_t) + sizeof(uint16_t)) * 2ULL +
        static_cast<uint64_t>(std::max(t1_est, t2_est)) + out_groups * 2ULL * sizeof(uint32_t) +
        (16ULL << 20);
    int32_t cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev < 0) {
        (void)hipGetLastError();
        cur_dev = 0;
    }
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
    uint64_t eff_free = 0ULL;
    (void)ComputeAggEffectiveFreeVram(cur_dev, prof, eff_free);
    const uint64_t min_res = std::min<uint64_t>(prof.ScratchReserveBytes(), 512ULL << 20);
    uint64_t soft_cap = (eff_free > min_res) ? (eff_free - min_res) : 0ULL;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        soft_cap = std::min<uint64_t>(soft_cap, rem);
    }
    if (need_bytes > soft_cap || (tracker.budget_bytes > 0ULL && !tracker.CanReserve(need_bytes))) {
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_keys_a(stream), d_gids_a(stream), d_cnt(stream), d_minmax(stream),
        d_keys_b(stream), d_gids_b(stream), d_rtmp(stream), d_grp_start(stream),
        d_grp_end(stream), d_any_nulls(stream);
    StreamSyncGuard sync_guard;
    if (!d_keys_a.Alloc(static_cast<size_t>(num_rows) * sizeof(uint64_t), &tracker) ||
        !d_gids_a.Alloc(static_cast<size_t>(num_rows) * sizeof(uint16_t), &tracker) ||
        !d_cnt.Alloc(sizeof(uint32_t), &tracker) ||
        !d_minmax.Alloc(sizeof(uint64_t) * 2u, &tracker)) {
        return TENZZA_AGG_OK;
    }
    sync_guard.Arm(stream);

    const uint64_t init_mm[2] = {0xFFFFFFFFFFFFFFFFULL, 0ULL};
    std::memcpy(h_meta, init_mm, sizeof(init_mm));
    if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemcpyAsync(d_minmax.ptr, h_meta, sizeof(init_mm), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    ExtPackValidGid16Key64Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, agg_filter, d_row_gids, num_rows, static_cast<uint32_t>(out_groups),
        d_keys_a.As<uint64_t>(), d_gids_a.As<uint16_t>(), d_cnt.As<uint32_t>(),
        d_minmax.As<uint64_t>());
    uint32_t vcnt = 0u;
    uint64_t h_mm[2] = {0xFFFFFFFFFFFFFFFFULL, 0ULL};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(h_meta + 16u, d_minmax.ptr, sizeof(h_mm), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    std::memcpy(h_mm, h_meta + 16u, sizeof(h_mm));
    d_cnt.Reset();
    d_minmax.Reset();

    if (vcnt == 0u) {
        sync_guard.Disarm();
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        handled_out = true;
        return TENZZA_AGG_OK;
    }

    const size_t g = static_cast<size_t>(out_groups);
    const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(vcnt));
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));

    // Zero-sort fast path when all valid values are identical (skip for F32 -0.0 because
    // DuckDB 1.3.0 continuous interpolation of even-count FLOAT -0.0 returns +0.0f).
    const bool const_f32_neg0 =
        (ad.val_col.dtype == TENZZA_DTYPE_F32 && h_mm[0] == 0x7FFFFFFFULL);
    if (h_mm[0] == h_mm[1] && !const_f32_neg0) {
        d_keys_a.Reset();
        DeviceBuf d_non_empty;
        if (!d_non_empty.Alloc(g * sizeof(uint8_t), &tracker) ||
            !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_OK;
        }
        if (HipFail(hipMemsetAsync(d_non_empty.ptr, 0, g * sizeof(uint8_t), stream)) ||
            HipFail(hipMemsetAsync(d_any_nulls.ptr, 0,
                                   static_cast<size_t>(q_count) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        ExtMarkNonEmptyU16GidsKernel<<<fgrid, kBlockThreads, 0, stream>>>(
            d_gids_a.As<uint16_t>(), vcnt, d_non_empty.As<uint8_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            TenzzaColumnView &dst = destinations[orig];
            ExtFinalizeConstQuantileKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                d_non_empty.As<uint8_t>(), out_groups, h_mm[0], ad.val_col.dtype, dst.d_data,
                dst.dtype, dst.d_valid_bits, d_any_nulls.As<uint32_t>() + qi);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
        if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                                   static_cast<size_t>(q_count) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncExtStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        sync_guard.Disarm();
        std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            destinations[orig].row_count = out_groups;
            destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
            finished[orig] = true;
        }
        handled_out = true;
        return TENZZA_AGG_OK;
    }

    const size_t vn = static_cast<size_t>(vcnt);
    const uint64_t val_range = h_mm[1] - h_mm[0];
    const uint32_t val_bits = QuantileHighestBitPos64(val_range);

    // Subcase 3a: (gid << val_bits) | (ord - min) fits in 32 bits -> single 32-bit RadixSortKeys!
    if (val_bits > 0u && val_bits + gid_end_bit <= 32u) {
        const unsigned int end_bit = val_bits + gid_end_bit;
        size_t t32 = 0u;
        int ksel32 = 0;
        if (!HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<uint32_t>(
                nullptr, t32, static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                ksel32, vn, false, 0u, end_bit, nullptr))) {
            DeviceBuf d_p32_a(stream), d_p32_b(stream);
            if (d_p32_a.Alloc(vn * sizeof(uint32_t), &tracker)) {
                ExtFuseGid16DeltaKeyKernel<uint32_t><<<fgrid, kBlockThreads, 0, stream>>>(
                    d_keys_a.As<uint64_t>(), d_gids_a.As<uint16_t>(), vcnt, h_mm[0], val_bits,
                    d_p32_a.As<uint32_t>());
                if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                d_keys_a.Reset();
                d_gids_a.Reset();
                if (d_p32_b.Alloc(vn * sizeof(uint32_t), &tracker) &&
                    d_rtmp.Alloc(std::max<size_t>(kScratchAlign, t32), &tracker) &&
                    d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) &&
                    d_grp_end.Alloc(g * sizeof(uint32_t), &tracker) &&
                    d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
                    size_t run_t = d_rtmp.bytes;
                    ksel32 = 0;
                    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<uint32_t>(
                            d_rtmp.ptr, run_t, d_p32_a.As<uint32_t>(), d_p32_b.As<uint32_t>(),
                            ksel32, vn, false, 0u, end_bit, stream)) ||
                        HipFail(hipMemsetAsync(d_grp_start.ptr, 0, g * sizeof(uint32_t), stream)) ||
                        HipFail(hipMemsetAsync(d_grp_end.ptr, 0, g * sizeof(uint32_t), stream)) ||
                        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0,
                                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                                               stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    const uint32_t *d_sorted32 =
                        (ksel32 == 0) ? d_p32_a.As<uint32_t>() : d_p32_b.As<uint32_t>();
                    ExtFindShiftedGroupRangesKernel<uint32_t><<<fgrid, kBlockThreads, 0, stream>>>(
                        d_sorted32, vcnt, val_bits, d_grp_start.As<uint32_t>(),
                        d_grp_end.As<uint32_t>());
                    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    const uint64_t val_mask = (1ULL << val_bits) - 1ULL;
                    for (uint32_t qi = 0u; qi < q_count; ++qi) {
                        const uint32_t orig = q_indices[qi];
                        const auto &es = ext_specs[orig];
                        TenzzaColumnView &dst = destinations[orig];
                        const uint8_t is_cont =
                            (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
                        ExtFinalizeQuantilePackedDeltaKernel<uint32_t>
                            <<<ggrid, kBlockThreads, 0, stream>>>(
                                d_sorted32, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(),
                                out_groups, val_mask, h_mm[0], ad.val_col.dtype, is_cont,
                                es, dst.d_data, dst.dtype,
                                dst.d_valid_bits, d_any_nulls.As<uint32_t>() + qi);
                        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
                    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        !SyncExtStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    sync_guard.Disarm();
                    std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
                    for (uint32_t qi = 0u; qi < q_count; ++qi) {
                        const uint32_t orig = q_indices[qi];
                        destinations[orig].row_count = out_groups;
                        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
                        finished[orig] = true;
                    }
                    handled_out = true;
                    return TENZZA_AGG_OK;
                }
                return TENZZA_AGG_OK;
            }
        }
    }

    // Subcase 3b: (gid << val_bits) | (ord - min) fits in 64 bits -> single 64-bit RadixSortKeys!
    if (val_bits > 0u && val_bits + gid_end_bit <= 64u) {
        const unsigned int end_bit = val_bits + gid_end_bit;
        size_t t64 = 0u;
        int ksel64 = 0;
        if (!HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<uint64_t>(
                nullptr, t64, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
                ksel64, vn, false, 0u, end_bit, nullptr))) {
            ExtFuseGid16DeltaKeyInPlace64Kernel<<<fgrid, kBlockThreads, 0, stream>>>(
                d_keys_a.As<uint64_t>(), d_gids_a.As<uint16_t>(), vcnt, h_mm[0], val_bits);
            if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            d_gids_a.Reset();
            if (!d_keys_b.Alloc(vn * sizeof(uint64_t), &tracker) ||
                !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, t64), &tracker) ||
                !d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) ||
                !d_grp_end.Alloc(g * sizeof(uint32_t), &tracker) ||
                !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_OK;
            }
            size_t run_t = d_rtmp.bytes;
            ksel64 = 0;
            if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<uint64_t>(
                    d_rtmp.ptr, run_t, d_keys_a.As<uint64_t>(), d_keys_b.As<uint64_t>(), ksel64,
                    vn, false, 0u, end_bit, stream)) ||
                HipFail(hipMemsetAsync(d_grp_start.ptr, 0, g * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_grp_end.ptr, 0, g * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_any_nulls.ptr, 0,
                                       static_cast<size_t>(q_count) * sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint64_t *d_sorted64 =
                (ksel64 == 0) ? d_keys_a.As<uint64_t>() : d_keys_b.As<uint64_t>();
            ExtFindShiftedGroupRangesKernel<uint64_t><<<fgrid, kBlockThreads, 0, stream>>>(
                d_sorted64, vcnt, val_bits, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            const uint64_t val_mask = (1ULL << val_bits) - 1ULL;
            for (uint32_t qi = 0u; qi < q_count; ++qi) {
                const uint32_t orig = q_indices[qi];
                const auto &es = ext_specs[orig];
                TenzzaColumnView &dst = destinations[orig];
                const uint8_t is_cont =
                    (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
                ExtFinalizeQuantilePackedDeltaKernel<uint64_t><<<ggrid, kBlockThreads, 0, stream>>>(
                    d_sorted64, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), out_groups,
                    val_mask, h_mm[0], ad.val_col.dtype, is_cont, es,
                    dst.d_data, dst.dtype, dst.d_valid_bits, d_any_nulls.As<uint32_t>() + qi);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
            if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                                       static_cast<size_t>(q_count) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            sync_guard.Disarm();
            std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
            for (uint32_t qi = 0u; qi < q_count; ++qi) {
                const uint32_t orig = q_indices[qi];
                destinations[orig].row_count = out_groups;
                destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
                finished[orig] = true;
            }
            handled_out = true;
            return TENZZA_AGG_OK;
        }
    }

    // Subcase 3c: Full-width 64-bit values spanning > (64 - gid_bits) -> tight-bit 2-step pair sort.
    const unsigned int xor_bits =
        std::max<unsigned int>(1u, static_cast<unsigned int>(QuantileHighestBitPos64(h_mm[0] ^ h_mm[1])));
    size_t t1 = 0u;
    size_t t2 = 0u;
    int ksel1 = 0, vsel1 = 0, ksel2 = 0, vsel2 = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint64_t, uint16_t>(
            nullptr, t1, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<uint16_t *>(nullptr), static_cast<uint16_t *>(nullptr), ksel1, vsel1, vn,
            false, 0u, xor_bits, nullptr)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint16_t, uint64_t>(
            nullptr, t2, static_cast<uint16_t *>(nullptr), static_cast<uint16_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr), ksel2, vsel2, vn,
            false, 0u, gid_end_bit, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (!d_keys_b.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_gids_b.Alloc(vn * sizeof(uint16_t), &tracker) ||
        !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker) ||
        !d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_end.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }

    size_t s1 = d_rtmp.bytes;
    ksel1 = 0;
    vsel1 = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint64_t, uint16_t>(
            d_rtmp.ptr, s1, d_keys_a.As<uint64_t>(), d_keys_b.As<uint64_t>(),
            d_gids_a.As<uint16_t>(), d_gids_b.As<uint16_t>(), ksel1, vsel1, vn, false, 0u, xor_bits,
            stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    size_t s2 = d_rtmp.bytes;
    ksel2 = vsel1;
    vsel2 = ksel1;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint16_t, uint64_t>(
            d_rtmp.ptr, s2, d_gids_a.As<uint16_t>(), d_gids_b.As<uint16_t>(),
            d_keys_a.As<uint64_t>(), d_keys_b.As<uint64_t>(), ksel2, vsel2, vn, false, 0u,
            gid_end_bit, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint16_t *d_sorted_gids =
        (ksel2 == 0) ? d_gids_a.As<uint16_t>() : d_gids_b.As<uint16_t>();
    const uint64_t *d_sorted_keys =
        (vsel2 == 0) ? d_keys_a.As<uint64_t>() : d_keys_b.As<uint64_t>();
    if (HipFail(hipMemsetAsync(d_grp_start.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_grp_end.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    ExtFindU16GroupRangesKernel<<<fgrid, kBlockThreads, 0, stream>>>(
        d_sorted_gids, vcnt, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantileSorted64Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_sorted_keys, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), out_groups,
            ad.val_col.dtype, is_cont, es, dst.d_data, dst.dtype,
            dst.d_valid_bits, d_any_nulls.As<uint32_t>() + qi);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = out_groups;
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    handled_out = true;
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
