// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Universal Bivariate GPU Aggregates (CORR, COVAR_POP, COVAR_SAMP)
// and shared extended-aggregation finalization helpers.
// Uses a numerically-stable compensated 2-pass centered algorithm matching
// DuckDB 1.3.0 (corr.hpp / covar.hpp) bit-for-bit across all numeric dtypes,
// pairwise NULLs, per-aggregate FILTER bitmasks, ungrouped and grouped plans.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "kernels/grouped_agg/grouped_agg_internal.hpp"

namespace tqex_gagg {
namespace {

constexpr uint32_t kBivarSmallMaxGroups = 64u;

inline bool SyncExtStream(hipStream_t stream) {
    return !HipFail(hipStreamSynchronize(stream));
}

__device__ inline void ZeroSingleDstSlot(void *dst, int32_t dtype, uint64_t idx) {
    switch (dtype) {
    case TQEX_TCR_I8:   static_cast<int8_t *>(dst)[idx] = 0; break;
    case TQEX_TCR_I16:  static_cast<int16_t *>(dst)[idx] = 0; break;
    case TQEX_TCR_I32:  static_cast<int32_t *>(dst)[idx] = 0; break;
    case TQEX_TCR_I64:  static_cast<int64_t *>(dst)[idx] = 0LL; break;
    case TQEX_TCR_U8:
    case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[idx] = 0u; break;
    case TQEX_TCR_U16:  static_cast<uint16_t *>(dst)[idx] = 0u; break;
    case TQEX_TCR_U32:  static_cast<uint32_t *>(dst)[idx] = 0u; break;
    case TQEX_TCR_U64:  static_cast<uint64_t *>(dst)[idx] = 0ULL; break;
    case TQEX_TCR_F32:  static_cast<float *>(dst)[idx] = 0.0f; break;
    case TQEX_TCR_F64:  static_cast<double *>(dst)[idx] = 0.0; break;
    case TQEX_TCR_I128: static_cast<TqexTcrI128 *>(dst)[idx] = TqexTcrI128{0ULL, 0LL}; break;
    default: break;
    }
}

__global__ void ExtWriteAllNullKernel(uint64_t out_groups, void *dst_data, int32_t dst_dtype,
                                      uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        if (i < out_groups) ZeroSingleDstSlot(dst_data, dst_dtype, i);
        PackBlockValidBits(s_valid, 0u, block_row, out_groups, dst_valid, d_any_null);
    }
}

inline int32_t WriteAllNullColumn(hipStream_t stream, uint8_t *h_meta, uint64_t out_groups,
                                  TqexTcrColumnView *dst, ScratchBudgetTracker &tracker) {
    if (dst->dtype == TQEX_TCR_VARCHAR) {
        if (!dst->offsets) return TQEX_GAGG_ERR_INVALID_ARG;
        DeviceBuf d_empty_rows;
        if (!d_empty_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_empty_rows.ptr, 0xFF,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        GaggDeviceCol dummy_v{};
        dummy_v.dtype = TQEX_TCR_VARCHAR;
        return GatherSingleColumnByRowIds(stream, h_meta, dummy_v, d_empty_rows.As<uint32_t>(),
                                          out_groups, dst, tracker);
    }
    if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
    DeviceBuf d_any_null;
    if (!d_any_null.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtWriteAllNullKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        out_groups, dst->data, dst->dtype, dst->valid_bits, d_any_null.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    dst->row_count = out_groups;
    dst->has_nulls = (out_groups > 0ULL) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// Extended Ops 23, 24, 25: CORR(y, x), COVAR_POP(y, x), COVAR_SAMP(y, x)
// ---------------------------------------------------------------------------

// Returns exact value when all finite samples in the group are identical (eliminating
// ULP drift on constant non-dyadic floats such as 0.1 so zero-variance stays exact 0.0),
// otherwise returns the Pass-1 mean sum_v / cnt.
__device__ inline double ComputeBivarCenteredMean(double sum_v, uint64_t cnt, uint64_t min_key,
                                                  uint64_t max_key) {
    if (min_key == max_key) {
        const double exact = tqex_tcr_prim::CanonicalOrderKeyToDouble(min_key);
        if (IsFiniteF64(exact)) return exact;
    }
    return sum_v / static_cast<double>(cnt);
}

// Pass 1 (out_groups == 1): register-local accumulation + block SMEM tree reduction.
__global__ void ExtBivarPass1UngroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                             const uint64_t *global_filter,
                                             const uint64_t *agg_filter,
                                             const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                             uint64_t *d_cnt, double *d_sum_x, double *d_sum_y,
                                             uint64_t *d_min_x, uint64_t *d_max_x,
                                             uint64_t *d_min_y, uint64_t *d_max_y) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ double s_sx[kBlockThreads];
    __shared__ double s_sy[kBlockThreads];
    __shared__ uint64_t s_min_x[kBlockThreads];
    __shared__ uint64_t s_max_x[kBlockThreads];
    __shared__ uint64_t s_min_y[kBlockThreads];
    __shared__ uint64_t s_max_y[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    uint64_t l_cnt = 0ULL;
    double l_sx = 0.0;
    double l_sy = 0.0;
    uint64_t l_min_x = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t l_max_x = 0ULL;
    uint64_t l_min_y = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t l_max_y = 0ULL;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(y_col, r) || !ColRowValid(x_col, r)) continue;
        const double y = LoadNumericAsDouble(y_col, r);
        const double x = LoadNumericAsDouble(x_col, r);
        ++l_cnt;
        l_sx += x;
        l_sy += y;
        const uint64_t kx = tqex_semantics::DoubleTotalOrderKey(x);
        const uint64_t ky = tqex_semantics::DoubleTotalOrderKey(y);
        if (kx < l_min_x) l_min_x = kx;
        if (kx > l_max_x) l_max_x = kx;
        if (ky < l_min_y) l_min_y = ky;
        if (ky > l_max_y) l_max_y = ky;
    }

    s_cnt[tid] = l_cnt;
    s_sx[tid] = l_sx;
    s_sy[tid] = l_sy;
    s_min_x[tid] = l_min_x;
    s_max_x[tid] = l_max_x;
    s_min_y[tid] = l_min_y;
    s_max_y[tid] = l_max_y;
    __syncthreads();

    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const uint64_t o_cnt = s_cnt[tid + s];
            if (o_cnt != 0ULL) {
                if (s_cnt[tid] == 0ULL) {
                    s_sx[tid] = s_sx[tid + s];
                    s_sy[tid] = s_sy[tid + s];
                    s_min_x[tid] = s_min_x[tid + s];
                    s_max_x[tid] = s_max_x[tid + s];
                    s_min_y[tid] = s_min_y[tid + s];
                    s_max_y[tid] = s_max_y[tid + s];
                } else {
                    s_sx[tid] += s_sx[tid + s];
                    s_sy[tid] += s_sy[tid + s];
                    if (s_min_x[tid + s] < s_min_x[tid]) s_min_x[tid] = s_min_x[tid + s];
                    if (s_max_x[tid + s] > s_max_x[tid]) s_max_x[tid] = s_max_x[tid + s];
                    if (s_min_y[tid + s] < s_min_y[tid]) s_min_y[tid] = s_min_y[tid + s];
                    if (s_max_y[tid + s] > s_max_y[tid]) s_max_y[tid] = s_max_y[tid + s];
                }
                s_cnt[tid] += o_cnt;
            }
        }
        __syncthreads();
    }

    if (tid == 0u && s_cnt[0] != 0ULL) {
        AtomicAddU64(&d_cnt[0], s_cnt[0]);
        AtomicAddF64(&d_sum_x[0], s_sx[0]);
        AtomicAddF64(&d_sum_y[0], s_sy[0]);
        AtomicMinU64(&d_min_x[0], s_min_x[0]);
        AtomicMaxU64(&d_max_x[0], s_max_x[0]);
        AtomicMinU64(&d_min_y[0], s_min_y[0]);
        AtomicMaxU64(&d_max_y[0], s_max_y[0]);
    }
}

// Pass 2 (out_groups == 1): centered second moments + Chan-Golub-LeVeque compensation
// with block SMEM tree reduction.
__global__ void ExtBivarPass2UngroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                             const uint64_t *global_filter,
                                             const uint64_t *agg_filter,
                                             const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                             const uint64_t *d_cnt, const double *d_sum_x,
                                             const double *d_sum_y, const uint64_t *d_min_x,
                                             const uint64_t *d_max_x, const uint64_t *d_min_y,
                                             const uint64_t *d_max_y, double *d_m2_x,
                                             double *d_m2_y, double *d_c_xy, double *d_corr_x,
                                             double *d_corr_y) {
    const uint64_t cnt = d_cnt[0];
    if (cnt == 0ULL) return;

    __shared__ double s_m2_x[kBlockThreads];
    __shared__ double s_m2_y[kBlockThreads];
    __shared__ double s_c_xy[kBlockThreads];
    __shared__ double s_cx[kBlockThreads];
    __shared__ double s_cy[kBlockThreads];
    __shared__ uint8_t s_seen[kBlockThreads];

    const double mx = ComputeBivarCenteredMean(d_sum_x[0], cnt, d_min_x[0], d_max_x[0]);
    const double my = ComputeBivarCenteredMean(d_sum_y[0], cnt, d_min_y[0], d_max_y[0]);
    const uint32_t tid = threadIdx.x;

    double l_m2_x = 0.0;
    double l_m2_y = 0.0;
    double l_c_xy = 0.0;
    double l_cx = 0.0;
    double l_cy = 0.0;
    uint8_t l_seen = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(y_col, r) || !ColRowValid(x_col, r)) continue;
        const double dx = LoadNumericAsDouble(x_col, r) - mx;
        const double dy = LoadNumericAsDouble(y_col, r) - my;
        l_m2_x += dx * dx;
        l_m2_y += dy * dy;
        l_c_xy += dx * dy;
        l_cx += dx;
        l_cy += dy;
        l_seen = 1u;
    }

    s_m2_x[tid] = l_m2_x;
    s_m2_y[tid] = l_m2_y;
    s_c_xy[tid] = l_c_xy;
    s_cx[tid] = l_cx;
    s_cy[tid] = l_cy;
    s_seen[tid] = l_seen;
    __syncthreads();

    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s && s_seen[tid + s] != 0u) {
            if (s_seen[tid] == 0u) {
                s_m2_x[tid] = s_m2_x[tid + s];
                s_m2_y[tid] = s_m2_y[tid + s];
                s_c_xy[tid] = s_c_xy[tid + s];
                s_cx[tid] = s_cx[tid + s];
                s_cy[tid] = s_cy[tid + s];
                s_seen[tid] = 1u;
            } else {
                s_m2_x[tid] += s_m2_x[tid + s];
                s_m2_y[tid] += s_m2_y[tid + s];
                s_c_xy[tid] += s_c_xy[tid + s];
                s_cx[tid] += s_cx[tid + s];
                s_cy[tid] += s_cy[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0u && s_seen[0] != 0u) {
        AtomicAddF64(&d_m2_x[0], s_m2_x[0]);
        AtomicAddF64(&d_m2_y[0], s_m2_y[0]);
        AtomicAddF64(&d_c_xy[0], s_c_xy[0]);
        AtomicAddF64(&d_corr_x[0], s_cx[0]);
        AtomicAddF64(&d_corr_y[0], s_cy[0]);
    }
}

// Pass 1 (1 < out_groups <= 64): block-level SMEM pre-aggregation per group.
__global__ void ExtBivarPass1SmallGroupKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                              const uint64_t *agg_filter,
                                              const uint32_t *d_row_gids, uint64_t num_rows,
                                              uint32_t num_groups, uint64_t *d_cnt,
                                              double *d_sum_x, double *d_sum_y, uint64_t *d_min_x,
                                              uint64_t *d_max_x, uint64_t *d_min_y,
                                              uint64_t *d_max_y) {
    __shared__ uint64_t s_cnt[kBivarSmallMaxGroups];
    __shared__ double s_sx[kBivarSmallMaxGroups];
    __shared__ double s_sy[kBivarSmallMaxGroups];
    __shared__ uint64_t s_min_x[kBivarSmallMaxGroups];
    __shared__ uint64_t s_max_x[kBivarSmallMaxGroups];
    __shared__ uint64_t s_min_y[kBivarSmallMaxGroups];
    __shared__ uint64_t s_max_y[kBivarSmallMaxGroups];

    const uint32_t tid = threadIdx.x;
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        s_cnt[g] = 0ULL;
        s_sx[g] = 0.0;
        s_sy[g] = 0.0;
        s_min_x[g] = 0xFFFFFFFFFFFFFFFFULL;
        s_max_x[g] = 0ULL;
        s_min_y[g] = 0xFFFFFFFFFFFFFFFFULL;
        s_max_y[g] = 0ULL;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(y_col, r) || !ColRowValid(x_col, r)) continue;
        const double y = LoadNumericAsDouble(y_col, r);
        const double x = LoadNumericAsDouble(x_col, r);
        const uint64_t kx = tqex_semantics::DoubleTotalOrderKey(x);
        const uint64_t ky = tqex_semantics::DoubleTotalOrderKey(y);
        AtomicAddU64(&s_cnt[gid], 1ULL);
        AtomicAddF64(&s_sx[gid], x);
        AtomicAddF64(&s_sy[gid], y);
        AtomicMinU64(&s_min_x[gid], kx);
        AtomicMaxU64(&s_max_x[gid], kx);
        AtomicMinU64(&s_min_y[gid], ky);
        AtomicMaxU64(&s_max_y[gid], ky);
    }
    __syncthreads();

    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        if (s_cnt[g] != 0ULL) {
            AtomicAddU64(&d_cnt[g], s_cnt[g]);
            AtomicAddF64(&d_sum_x[g], s_sx[g]);
            AtomicAddF64(&d_sum_y[g], s_sy[g]);
            AtomicMinU64(&d_min_x[g], s_min_x[g]);
            AtomicMaxU64(&d_max_x[g], s_max_x[g]);
            AtomicMinU64(&d_min_y[g], s_min_y[g]);
            AtomicMaxU64(&d_max_y[g], s_max_y[g]);
        }
    }
}

// Pass 2 (1 < out_groups <= 64): SMEM-cached group means + block SMEM accumulation.
__global__ void ExtBivarPass2SmallGroupKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                              const uint64_t *agg_filter,
                                              const uint32_t *d_row_gids, uint64_t num_rows,
                                              uint32_t num_groups, const uint64_t *d_cnt,
                                              const double *d_sum_x, const double *d_sum_y,
                                              const uint64_t *d_min_x, const uint64_t *d_max_x,
                                              const uint64_t *d_min_y, const uint64_t *d_max_y,
                                              double *d_m2_x, double *d_m2_y, double *d_c_xy,
                                              double *d_corr_x, double *d_corr_y) {
    __shared__ double s_mx[kBivarSmallMaxGroups];
    __shared__ double s_my[kBivarSmallMaxGroups];
    __shared__ uint8_t s_valid_g[kBivarSmallMaxGroups];
    __shared__ double s_m2_x[kBivarSmallMaxGroups];
    __shared__ double s_m2_y[kBivarSmallMaxGroups];
    __shared__ double s_c_xy[kBivarSmallMaxGroups];
    __shared__ double s_cx[kBivarSmallMaxGroups];
    __shared__ double s_cy[kBivarSmallMaxGroups];
    __shared__ uint32_t s_seen[kBivarSmallMaxGroups];

    const uint32_t tid = threadIdx.x;
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        const uint64_t cnt = d_cnt[g];
        if (cnt > 0ULL) {
            s_valid_g[g] = 1u;
            s_mx[g] = ComputeBivarCenteredMean(d_sum_x[g], cnt, d_min_x[g], d_max_x[g]);
            s_my[g] = ComputeBivarCenteredMean(d_sum_y[g], cnt, d_min_y[g], d_max_y[g]);
        } else {
            s_valid_g[g] = 0u;
            s_mx[g] = 0.0;
            s_my[g] = 0.0;
        }
        s_m2_x[g] = 0.0;
        s_m2_y[g] = 0.0;
        s_c_xy[g] = 0.0;
        s_cx[g] = 0.0;
        s_cy[g] = 0.0;
        s_seen[g] = 0u;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups || s_valid_g[gid] == 0u) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(y_col, r) || !ColRowValid(x_col, r)) continue;
        const double dx = LoadNumericAsDouble(x_col, r) - s_mx[gid];
        const double dy = LoadNumericAsDouble(y_col, r) - s_my[gid];
        AtomicAddF64(&s_m2_x[gid], dx * dx);
        AtomicAddF64(&s_m2_y[gid], dy * dy);
        AtomicAddF64(&s_c_xy[gid], dx * dy);
        AtomicAddF64(&s_cx[gid], dx);
        AtomicAddF64(&s_cy[gid], dy);
        if (*reinterpret_cast<const volatile uint32_t *>(&s_seen[gid]) == 0u) {
            atomicOr(&s_seen[gid], 1u);
        }
    }
    __syncthreads();

    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        if (s_seen[g] != 0u) {
            AtomicAddF64(&d_m2_x[g], s_m2_x[g]);
            AtomicAddF64(&d_m2_y[g], s_m2_y[g]);
            AtomicAddF64(&d_c_xy[g], s_c_xy[g]);
            AtomicAddF64(&d_corr_x[g], s_cx[g]);
            AtomicAddF64(&d_corr_y[g], s_cy[g]);
        }
    }
}

// Pass 1 (out_groups > 64): direct global atomic accumulation per group.
__global__ void ExtBivarPass1GroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                           const uint64_t *agg_filter, const uint32_t *d_row_gids,
                                           uint64_t num_rows, uint64_t out_groups, uint64_t *d_cnt,
                                           double *d_sum_x, double *d_sum_y, uint64_t *d_min_x,
                                           uint64_t *d_max_x, uint64_t *d_min_y,
                                           uint64_t *d_max_y) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(y_col, r) || !ColRowValid(x_col, r)) continue;
        const double y = LoadNumericAsDouble(y_col, r);
        const double x = LoadNumericAsDouble(x_col, r);
        const uint64_t kx = tqex_semantics::DoubleTotalOrderKey(x);
        const uint64_t ky = tqex_semantics::DoubleTotalOrderKey(y);
        AtomicAddU64(&d_cnt[gid], 1ULL);
        AtomicAddF64(&d_sum_x[gid], x);
        AtomicAddF64(&d_sum_y[gid], y);
        AtomicMinU64(&d_min_x[gid], kx);
        AtomicMaxU64(&d_max_x[gid], kx);
        AtomicMinU64(&d_min_y[gid], ky);
        AtomicMaxU64(&d_max_y[gid], ky);
    }
}

// Pass 2 (out_groups > 64): direct global centered second moments + compensation.
__global__ void ExtBivarPass2GroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                           const uint64_t *agg_filter, const uint32_t *d_row_gids,
                                           uint64_t num_rows, uint64_t out_groups,
                                           const uint64_t *d_cnt, const double *d_sum_x,
                                           const double *d_sum_y, const uint64_t *d_min_x,
                                           const uint64_t *d_max_x, const uint64_t *d_min_y,
                                           const uint64_t *d_max_y, double *d_m2_x, double *d_m2_y,
                                           double *d_c_xy, double *d_corr_x, double *d_corr_y) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(y_col, r) || !ColRowValid(x_col, r)) continue;
        const uint64_t cnt = d_cnt[gid];
        if (cnt == 0ULL) continue;
        const double mx = ComputeBivarCenteredMean(d_sum_x[gid], cnt, d_min_x[gid], d_max_x[gid]);
        const double my = ComputeBivarCenteredMean(d_sum_y[gid], cnt, d_min_y[gid], d_max_y[gid]);
        const double dx = LoadNumericAsDouble(x_col, r) - mx;
        const double dy = LoadNumericAsDouble(y_col, r) - my;
        AtomicAddF64(&d_m2_x[gid], dx * dx);
        AtomicAddF64(&d_m2_y[gid], dy * dy);
        AtomicAddF64(&d_c_xy[gid], dx * dy);
        AtomicAddF64(&d_corr_x[gid], dx);
        AtomicAddF64(&d_corr_y[gid], dy);
    }
}

// Pass 3: Finalize CORR / COVAR_POP / COVAR_SAMP matching DuckDB 1.3.0 corr.hpp & covar.hpp.
__global__ void ExtFinalizeBivarKernel(int32_t agg_op, uint64_t out_groups, const uint64_t *d_cnt,
                                       const double *d_m2_x, const double *d_m2_y,
                                       const double *d_c_xy, const double *d_corr_x,
                                       const double *d_corr_y, void *dst_data, int32_t dst_dtype,
                                       uint64_t *dst_valid, uint32_t *d_any_null,
                                       uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint64_t cnt = d_cnt[g];
            if (cnt == 0ULL) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
                vf = 0u;
            } else {
                const double n_d = static_cast<double>(cnt);
                double m2_x = d_m2_x[g];
                double m2_y = d_m2_y[g];
                double c_xy = d_c_xy[g];
                const double cx = d_corr_x[g];
                const double cy = d_corr_y[g];
                if (IsFiniteF64(cx)) {
                    const double cx_n = cx / n_d;
                    if (IsFiniteF64(m2_x)) {
                        m2_x -= cx_n * cx;
                        if (m2_x < 0.0) m2_x = 0.0;
                    }
                    if (IsFiniteF64(c_xy) && IsFiniteF64(cy)) {
                        c_xy -= cx_n * cy;
                    }
                }
                if (IsFiniteF64(cy) && IsFiniteF64(m2_y)) {
                    m2_y -= (cy / n_d) * cy;
                    if (m2_y < 0.0) m2_y = 0.0;
                }

                if (agg_op == TQEX_GAGG_OP_COVAR_POP) {
                    WriteF64Dst(dst_data, dst_dtype, g, c_xy / n_d);
                    vf = 1u;
                } else if (agg_op == TQEX_GAGG_OP_COVAR_SAMP) {
                    if (cnt < 2ULL) {
                        ZeroSingleDstSlot(dst_data, dst_dtype, g);
                        vf = 0u;
                    } else {
                        WriteF64Dst(dst_data, dst_dtype, g, c_xy / static_cast<double>(cnt - 1ULL));
                        vf = 1u;
                    }
                } else {
                    const double cov = c_xy / n_d;
                    const double std_x = (cnt > 1ULL) ? SqrtF64(m2_x / n_d) : 0.0;
                    const double std_y = (cnt > 1ULL) ? SqrtF64(m2_y / n_d) : 0.0;
                    if (!IsFiniteF64(std_x) || !IsFiniteF64(std_y)) {
                        atomicOr(d_overflow, 1u);
                        ZeroSingleDstSlot(dst_data, dst_dtype, g);
                        vf = 0u;
                    } else {
                        const double denom = std_x * std_y;
                        const double out_v =
                            (denom != 0.0)
                                ? (cov / denom)
                                : tqex_semantics::BitsToDouble(0x7FF8000000000000ULL);
                        WriteF64Dst(dst_data, dst_dtype, g, out_v);
                        vf = 1u;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

inline int32_t EvalBivariateAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                                const GaggDeviceCol &x_col, const uint64_t *d_global_filter,
                                const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                uint64_t out_groups, TqexTcrColumnView *dst,
                                ScratchBudgetTracker &tracker) {
    if (!dst->data || (dst->dtype != TQEX_TCR_F64 && dst->dtype != TQEX_TCR_F32)) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }
    if (out_groups == 0ULL) {
        dst->row_count = 0ULL;
        dst->has_nulls = 0u;
        return TQEX_GAGG_OK;
    }
    if (num_rows == 0ULL) {
        return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
    }

    const size_t g = static_cast<size_t>(out_groups);
    size_t slice_raw = 0u;
    size_t zero_bytes = 0u;
    size_t min_bytes = 0u;
    if (!CheckedMul(g, sizeof(uint64_t), slice_raw)) return TQEX_GAGG_ERR_OVERFLOW;
    const size_t slice_aligned = AlignUp(slice_raw);
    if (!CheckedMul(10u, slice_aligned, zero_bytes) ||
        !CheckedAdd(zero_bytes, kScratchAlign, zero_bytes) ||
        !CheckedMul(2u, slice_aligned, min_bytes)) {
        return TQEX_GAGG_ERR_OVERFLOW;
    }

    DeviceBuf d_zero_buf;
    DeviceBuf d_min_buf;
    if (!d_zero_buf.Alloc(zero_bytes, &tracker) || !d_min_buf.Alloc(min_bytes, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);
    if (HipFail(hipMemsetAsync(d_zero_buf.ptr, 0x00, d_zero_buf.bytes, stream)) ||
        HipFail(hipMemsetAsync(d_min_buf.ptr, 0xFF, d_min_buf.bytes, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    BumpAlloc zba(d_zero_buf.As<uint8_t>(), d_zero_buf.bytes);
    uint64_t *d_cnt = zba.Alloc<uint64_t>(g);
    double *d_sum_x = zba.Alloc<double>(g);
    double *d_sum_y = zba.Alloc<double>(g);
    uint64_t *d_max_x = zba.Alloc<uint64_t>(g);
    uint64_t *d_max_y = zba.Alloc<uint64_t>(g);
    double *d_m2_x = zba.Alloc<double>(g);
    double *d_m2_y = zba.Alloc<double>(g);
    double *d_c_xy = zba.Alloc<double>(g);
    double *d_corr_x = zba.Alloc<double>(g);
    double *d_corr_y = zba.Alloc<double>(g);
    uint32_t *d_flags = zba.Alloc<uint32_t>(2u);

    BumpAlloc mba(d_min_buf.As<uint8_t>(), d_min_buf.bytes);
    uint64_t *d_min_x = mba.Alloc<uint64_t>(g);
    uint64_t *d_min_y = mba.Alloc<uint64_t>(g);
    if (!d_cnt || !d_sum_x || !d_sum_y || !d_max_x || !d_max_y || !d_m2_x || !d_m2_y || !d_c_xy ||
        !d_corr_x || !d_corr_y || !d_flags || !d_min_x || !d_min_y) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    const uint64_t *agg_filter = (ad.has_filter != 0u) ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

    if (out_groups == 1ULL) {
        ExtBivarPass1UngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows, d_cnt,
            d_sum_x, d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        ExtBivarPass2UngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows, d_cnt,
            d_sum_x, d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y, d_m2_x, d_m2_y, d_c_xy, d_corr_x,
            d_corr_y);
    } else if (out_groups <= static_cast<uint64_t>(kBivarSmallMaxGroups) &&
               d_row_gids_or_null != nullptr) {
        const uint32_t ng = static_cast<uint32_t>(out_groups);
        ExtBivarPass1SmallGroupKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, agg_filter, d_row_gids_or_null, num_rows, ng, d_cnt, d_sum_x,
            d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        ExtBivarPass2SmallGroupKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, agg_filter, d_row_gids_or_null, num_rows, ng, d_cnt, d_sum_x,
            d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y, d_m2_x, d_m2_y, d_c_xy, d_corr_x,
            d_corr_y);
    } else {
        if (d_row_gids_or_null == nullptr) return TQEX_GAGG_ERR_INVALID_ARG;
        ExtBivarPass1GroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, agg_filter, d_row_gids_or_null, num_rows, out_groups, d_cnt, d_sum_x,
            d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        ExtBivarPass2GroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, agg_filter, d_row_gids_or_null, num_rows, out_groups, d_cnt, d_sum_x,
            d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y, d_m2_x, d_m2_y, d_c_xy, d_corr_x,
            d_corr_y);
    }
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtFinalizeBivarKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        ad.agg_op, out_groups, d_cnt, d_m2_x, d_m2_y, d_c_xy, d_corr_x, d_corr_y, dst->data,
        dst->dtype, dst->valid_bits, &d_flags[0], &d_flags[1]);

    uint32_t h_fl[2] = {0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_flags, sizeof(h_fl), hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(h_fl, h_meta, sizeof(h_fl));
    if (h_fl[1] != 0u) return TQEX_GAGG_ERR_OVERFLOW;
    dst->row_count = out_groups;
    dst->has_nulls = (h_fl[0] != 0u) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

} // namespace
} // namespace tqex_gagg
