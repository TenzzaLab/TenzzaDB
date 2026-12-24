// SPDX-License-Identifier: Apache-2.0
// Pure native GPU O(N) Radix Histogram-Select (Ungrouped), 1-Pass Counting-Scatter +
// SMEM Bitonic / Async Per-Group Radix Sort (Grouped), Multi-Quantile Batching,
// and Portable Block-Prefix Compaction for QUANTILE_CONT / QUANTILE_DISC / MEDIAN.
// 100% AMD ROCm HIP + NVIDIA CUDA portable (pure __syncthreads(), wave32/wave64 safe).
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/grouped_agg_bivariate.hpp"

extern "C" uint64_t tenzza_pool_idle_bytes(int32_t device_id);
#include "ops/agg/grouped_agg_scalar_reduce.hpp"
#include "ops/agg/grouped_agg_ext_fused.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tenzza::agg {

// External-linkage functor & key types for portable CUB / rocPRIM MergeSortPairs.
struct GidRowKey {
    uint32_t gid;
    uint32_t row;
};

struct GidVarcharLess {
    GaggDeviceCol col;
    __host__ __device__ inline bool operator()(const GidRowKey &a, const GidRowKey &b) const {
        if (a.gid != b.gid) return a.gid < b.gid;
        const int cmp = CompareVarcharRowsNoInline(col, a.row, b.row);
        return (cmp != 0) ? (cmp < 0) : (a.row < b.row);
    }
};

namespace {

constexpr uint32_t kQuantileHistBins11 = 2048u;
constexpr uint32_t kQuantileHistBins8 = 256u;
constexpr uint32_t kQuantileEarlyCompactMax = 65536u;
constexpr uint32_t kQuantileMaxMultiPrefix = 16u;
constexpr uint32_t kQuantileGroupCombSlots = 256u;
constexpr uint32_t kQuantileSmemLimitU32 = 2048u;
constexpr uint32_t kQuantileSmemLimitU64 = 1024u;
constexpr uint32_t kQuantileMaxAsyncLargeGroups = 512u;

inline uint32_t QuantileBitsForCount(uint64_t count) {
    if (count <= 1ULL) return 1u;
    uint64_t v = count - 1ULL;
    uint32_t bits = 0u;
    while (v > 0ULL) {
        ++bits;
        v >>= 1u;
    }
    return bits;
}

inline uint32_t QuantileHighestBitPos64(uint64_t x) {
    uint32_t bits = 0u;
    while (x > 0ULL) {
        ++bits;
        x >>= 1u;
    }
    return bits; // 0 if x == 0, else 1..64
}

// ---------------------------------------------------------------------------
// Portable Numeric Decode & Interpolation Helpers (DuckDB 1.3.0 Exact Parity)
// ---------------------------------------------------------------------------

__device__ inline tenzza::runtime::semantics::SignedI128 DecodeOrderKey64AsI128(int32_t src_dtype,
                                                                    uint64_t key) {
    switch (src_dtype) {
    case TENZZA_DTYPE_I8:
        return tenzza::runtime::semantics::MakeI128FromI64(
            static_cast<int64_t>(static_cast<int8_t>(static_cast<uint8_t>(key) ^ 0x80u)));
    case TENZZA_DTYPE_I16:
        return tenzza::runtime::semantics::MakeI128FromI64(
            static_cast<int64_t>(static_cast<int16_t>(static_cast<uint16_t>(key) ^ 0x8000u)));
    case TENZZA_DTYPE_I32:
        return tenzza::runtime::semantics::MakeI128FromI64(
            static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(key) ^ 0x80000000u)));
    case TENZZA_DTYPE_I64:
        return tenzza::runtime::semantics::MakeI128FromI64(static_cast<int64_t>(key ^ 0x8000000000000000ULL));
    case TENZZA_DTYPE_U8:
        return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(static_cast<uint8_t>(key)), 0LL};
    case TENZZA_DTYPE_U16:
        return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(static_cast<uint16_t>(key)), 0LL};
    case TENZZA_DTYPE_U32:
        return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(static_cast<uint32_t>(key)), 0LL};
    case TENZZA_DTYPE_U64:  return tenzza::runtime::semantics::SignedI128{key, 0LL};
    case TENZZA_DTYPE_BOOL: return tenzza::runtime::semantics::SignedI128{(key != 0ULL) ? 1ULL : 0ULL, 0LL};
    default:            return tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
    }
}

__device__ inline double DecodeOrderKey64AsDouble(int32_t src_dtype, uint64_t key) {
    switch (src_dtype) {
    case TENZZA_DTYPE_I8:
        return static_cast<double>(static_cast<int8_t>(static_cast<uint8_t>(key) ^ 0x80u));
    case TENZZA_DTYPE_I16:
        return static_cast<double>(static_cast<int16_t>(static_cast<uint16_t>(key) ^ 0x8000u));
    case TENZZA_DTYPE_I32:
        return static_cast<double>(static_cast<int32_t>(static_cast<uint32_t>(key) ^ 0x80000000u));
    case TENZZA_DTYPE_I64:
        return static_cast<double>(static_cast<int64_t>(key ^ 0x8000000000000000ULL));
    case TENZZA_DTYPE_U8:   return static_cast<double>(static_cast<uint8_t>(key));
    case TENZZA_DTYPE_U16:  return static_cast<double>(static_cast<uint16_t>(key));
    case TENZZA_DTYPE_U32:  return static_cast<double>(static_cast<uint32_t>(key));
    case TENZZA_DTYPE_U64:  return static_cast<double>(key);
    case TENZZA_DTYPE_BOOL: return (key != 0ULL) ? 1.0 : 0.0;
    case TENZZA_DTYPE_F32:
        return static_cast<double>(
            tenzza::runtime::prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(key)));
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::prim::CanonicalOrderKeyToDouble(key);
    default:
        return 0.0;
    }
}

__device__ inline double SignedI192ToDouble(uint64_t lo, uint64_t hi_u, uint64_t ext_u) {
    constexpr double kTwo64 = 18446744073709551616.0;
    constexpr double kTwo128 = 340282366920938463463374607431768211456.0;
    const int64_t ext_s = static_cast<int64_t>(ext_u);
    if (ext_s < 0) {
        const uint64_t inv_lo = ~lo + 1ULL;
        const uint64_t c0 = (inv_lo == 0ULL) ? 1ULL : 0ULL;
        const uint64_t inv_hi = ~hi_u + c0;
        const uint64_t c1 = (c0 != 0ULL && inv_hi == 0ULL) ? 1ULL : 0ULL;
        const uint64_t inv_ext = ~ext_u + c1;
        return -(static_cast<double>(inv_ext) * kTwo128 +
                 static_cast<double>(inv_hi) * kTwo64 + static_cast<double>(inv_lo));
    }
    return static_cast<double>(ext_u) * kTwo128 +
           static_cast<double>(hi_u) * kTwo64 + static_cast<double>(lo);
}

__device__ inline tenzza::runtime::semantics::SignedI128 DoubleTruncToSignedI128(double x) {
    constexpr double kTwo64 = 18446744073709551616.0;
    const bool neg = (x < 0.0);
    const double ax = neg ? -x : x;
    const double hi_d = floor(ax / kTwo64);
    const uint64_t hi_u = static_cast<uint64_t>(hi_d);
    const double rem = ax - static_cast<double>(hi_u) * kTwo64;
    const uint64_t lo_u = (rem >= 0.0) ? static_cast<uint64_t>(rem) : 0ULL;
    tenzza::runtime::semantics::SignedI128 mag{lo_u, static_cast<int64_t>(hi_u)};
    if (neg) {
        tenzza::runtime::semantics::SignedI128 out{};
        (void)tenzza::runtime::semantics::CheckedNegI128(mag, out);
        return out;
    }
    return mag;
}

__device__ inline tenzza::runtime::semantics::SignedI128 InterpolateI128Trunc(tenzza::runtime::semantics::SignedI128 s_lo,
                                                                  tenzza::runtime::semantics::SignedI128 s_hi,
                                                                  double frac) {
    if (frac <= 0.0 || (s_lo.lo == s_hi.lo && s_lo.hi == s_hi.hi)) return s_lo;
    if (frac >= 1.0) return s_hi;
    // Exact DuckDB 1.3.0 CastInterpolation::Interpolate<hugeint_t>:
    //   Hugeint::Convert(Hugeint::Cast<double>(lo) * (1.0 - d) + Hugeint::Cast<double>(hi) * d)
    const double lo_d = SignedI128ToDouble(s_lo);
    const double hi_d = SignedI128ToDouble(s_hi);
    return DoubleTruncToSignedI128(lo_d * (1.0 - frac) + hi_d * frac);
}

__host__ __device__ inline uint32_t ComputeQuantileDiscIndex(uint32_t n, double q, uint8_t desc) {
    uint32_t idx = 0u;
    if (q <= 0.0) {
        idx = 0u;
    } else if (q >= 1.0) {
        idx = n - 1u;
    } else {
        const double qn = q * static_cast<double>(n);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const int64_t raw = static_cast<int64_t>(ceil(qn)) - 1LL;
#else
        const int64_t raw = static_cast<int64_t>(std::ceil(qn)) - 1LL;
#endif
        if (raw <= 0LL) idx = 0u;
        else if (raw >= static_cast<int64_t>(n)) idx = n - 1u;
        else idx = static_cast<uint32_t>(raw);
    }
    return (desc != 0u) ? ((n - 1u) - idx) : idx;
}

__host__ __device__ inline void ComputeQuantileContBounds(uint32_t n, double q, uint8_t desc,
                                                          uint32_t &lo_out, uint32_t &hi_out,
                                                          double &frac_out) {
    const double pos = q * static_cast<double>(n - 1u);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const double lo_f = floor(pos);
    const double hi_f = ceil(pos);
#else
    const double lo_f = std::floor(pos);
    const double hi_f = std::ceil(pos);
#endif
    uint32_t lo_i = (lo_f <= 0.0)
                        ? 0u
                        : ((lo_f >= static_cast<double>(n - 1u)) ? (n - 1u)
                                                                 : static_cast<uint32_t>(lo_f));
    uint32_t hi_i = (hi_f <= 0.0)
                        ? 0u
                        : ((hi_f >= static_cast<double>(n - 1u)) ? (n - 1u)
                                                                 : static_cast<uint32_t>(hi_f));
    frac_out = pos - static_cast<double>(lo_i);
    if (desc != 0u) {
        lo_i = (n - 1u) - lo_i;
        hi_i = (n - 1u) - hi_i;
    }
    lo_out = lo_i;
    hi_out = hi_i;
}

__device__ inline void WriteDecodedValueConverted(void *dst, int32_t dst_dtype, uint64_t idx,
                                                  int32_t src_dtype, uint64_t ord_key) {
    if (dst_dtype == src_dtype) {
        DecodeTotalOrderKey64(dst, dst_dtype, idx, ord_key);
        return;
    }
    if (dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_F32) {
        WriteF64Dst(dst, dst_dtype, idx, DecodeOrderKey64AsDouble(src_dtype, ord_key));
        return;
    }
    if (dst_dtype == TENZZA_DTYPE_I128) {
        const auto v = DecodeOrderKey64AsI128(src_dtype, ord_key);
        static_cast<TenzzaI128 *>(dst)[idx] = TenzzaI128{v.lo, v.hi};
        return;
    }
    const auto v = DecodeOrderKey64AsI128(src_dtype, ord_key);
    WriteRawBitsIntDst(dst, dst_dtype, idx, v.lo);
}

// Exact DuckDB 1.3.0 CastInterpolation::Interpolate<timestamp_t> (I64->I64 without k_lo==k_hi
// bypass, returning INT64_MIN on out-of-range double matching x86_64 std::llround) and
// CastInterpolation::Interpolate<interval_t> (U64->U64 delta-based exact interpolation).
__device__ __forceinline__ bool InterpolateInt64QuantileContDev(
    int32_t src_dtype, int32_t dst_dtype, uint64_t k_lo, uint64_t k_hi, double frac, void *dst,
    uint64_t idx) {
    if (IsSignedIntDType(src_dtype) && IsSignedIntDType(dst_dtype)) {
        const int64_t v_lo = static_cast<int64_t>(DecodeOrderKey64AsI128(src_dtype, k_lo).lo);
        const int64_t v_hi = static_cast<int64_t>(DecodeOrderKey64AsI128(src_dtype, k_hi).lo);
        const volatile double t0 = static_cast<double>(v_lo) * (1.0 - frac);
        const volatile double t1 = static_cast<double>(v_hi) * frac;
        const double interp = t0 + t1;
        const int64_t res = (interp >= -9223372036854775808.0 && interp < 9223372036854775808.0)
                                ? static_cast<int64_t>(llround(interp))
                                : INT64_MIN;
        WriteRawBitsIntDst(dst, dst_dtype, idx, static_cast<uint64_t>(res));
        return true;
    }
    if (src_dtype == TENZZA_DTYPE_U64 && dst_dtype == TENZZA_DTYPE_U64) {
        const uint64_t res =
            (k_hi >= k_lo)
                ? (k_lo + static_cast<uint64_t>(llround(static_cast<double>(k_hi - k_lo) * frac)))
                : (k_lo - static_cast<uint64_t>(llround(static_cast<double>(k_lo - k_hi) * frac)));
        static_cast<uint64_t *>(dst)[idx] = res;
        return true;
    }
    return false;
}

__device__ inline void WriteQuantileCont64(void *dst, int32_t dst_dtype, uint64_t idx,
                                           int32_t src_dtype, uint64_t k_lo, uint64_t k_hi,
                                           double frac) {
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
            res = d_lo + frac * (d_hi - d_lo);
        }
        WriteF64Dst(dst, dst_dtype, idx, res);
        return;
    }
    if (InterpolateInt64QuantileContDev(src_dtype, dst_dtype, k_lo, k_hi, frac, dst, idx)) {
        return;
    }
    if (k_lo == k_hi) {
        WriteDecodedValueConverted(dst, dst_dtype, idx, src_dtype, k_lo);
        return;
    }
    if (dst_dtype == TENZZA_DTYPE_I128) {
        const auto s_lo = DecodeOrderKey64AsI128(src_dtype, k_lo);
        const auto s_hi = DecodeOrderKey64AsI128(src_dtype, k_hi);
        const auto res = InterpolateI128Trunc(s_lo, s_hi, frac);
        static_cast<TenzzaI128 *>(dst)[idx] = TenzzaI128{res.lo, res.hi};
        return;
    }
    const double d_lo = DecodeOrderKey64AsDouble(src_dtype, k_lo);
    const double d_hi = DecodeOrderKey64AsDouble(src_dtype, k_hi);
    const double interp = d_lo + frac * (d_hi - d_lo);
    if (IsUnsignedIntDType(dst_dtype)) {
        const uint64_t ures = (interp <= 0.0) ? 0ULL : static_cast<uint64_t>(llround(interp));
        WriteRawBitsIntDst(dst, dst_dtype, idx, ures);
    } else {
        WriteRawBitsIntDst(dst, dst_dtype, idx, static_cast<uint64_t>(llround(interp)));
    }
}

// ---------------------------------------------------------------------------
// Portable Block-Prefix Compaction (1 atomicAdd per 256-row tile, wave32/64 safe)
// ---------------------------------------------------------------------------

template <bool kSignPreserving = false>
__global__ void ExtCompactValidRows64Kernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                            const uint64_t *agg_filter,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                            uint32_t *d_out_gids, uint64_t *d_out_keys,
                                            uint32_t *d_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < num_rows;
         base += tile_stride) {
        const uint64_t r = base + tid;
        uint32_t gid = 0u;
        uint32_t keep = 0u;
        if (r < num_rows) {
            bool ok = true;
            if (d_row_gids_or_null != nullptr) {
                gid = d_row_gids_or_null[r];
                if (gid == kInvalidGroupId) ok = false;
            } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
                ok = false;
            }
            if (ok && agg_filter != nullptr && !RowIsValid(agg_filter, r)) ok = false;
            if (ok && !ColRowValid(val_col, r)) ok = false;
            keep = ok ? 1u : 0u;
        }
        s_scan[tid] = keep;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t total = s_scan[kBlockThreads - 1u];
            s_base = (total != 0u) ? atomicAdd(d_cnt, total) : 0u;
        }
        __syncthreads();
        if (keep != 0u) {
            const uint32_t pos = s_base + (s_scan[tid] - 1u);
            d_out_gids[pos] = gid;
            if constexpr (kSignPreserving) {
                d_out_keys[pos] = EncodeSignPreservingOrderKey64Fixed(val_col, r);
            } else {
                d_out_keys[pos] = EncodeTotalOrderKey64Fixed(val_col, r);
            }
        }
        __syncthreads();
    }
}

__global__ void ExtCompactValidRowsIdKernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                            const uint64_t *agg_filter,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                            uint32_t *d_out_gids, uint32_t *d_out_rows,
                                            uint32_t *d_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < num_rows;
         base += tile_stride) {
        const uint64_t r = base + tid;
        uint32_t gid = 0u;
        uint32_t keep = 0u;
        if (r < num_rows) {
            bool ok = true;
            if (d_row_gids_or_null != nullptr) {
                gid = d_row_gids_or_null[r];
                if (gid == kInvalidGroupId) ok = false;
            } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
                ok = false;
            }
            if (ok && agg_filter != nullptr && !RowIsValid(agg_filter, r)) ok = false;
            if (ok && !ColRowValid(val_col, r)) ok = false;
            keep = ok ? 1u : 0u;
        }
        s_scan[tid] = keep;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t total = s_scan[kBlockThreads - 1u];
            s_base = (total != 0u) ? atomicAdd(d_cnt, total) : 0u;
        }
        __syncthreads();
        if (keep != 0u) {
            const uint32_t pos = s_base + (s_scan[tid] - 1u);
            d_out_gids[pos] = gid;
            d_out_rows[pos] = static_cast<uint32_t>(r);
        }
        __syncthreads();
    }
}

__global__ void ExtExtractI128LoKernel(GaggDeviceCol val_col, const uint32_t *d_rows, uint32_t n,
                                       uint64_t *d_lo_out, uint32_t *d_idx_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const auto v = LoadNumericAsI128Fixed(val_col, d_rows[i]);
        d_lo_out[i] = v.lo;
        d_idx_out[i] = i;
    }
}

__global__ void ExtExtractI128HiOrdKernel(GaggDeviceCol val_col, const uint32_t *d_rows,
                                          const uint32_t *d_idx, uint32_t n,
                                          uint64_t *d_hi_ord_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const auto v = LoadNumericAsI128Fixed(val_col, d_rows[d_idx[i]]);
        d_hi_ord_out[i] = static_cast<uint64_t>(v.hi) ^ 0x8000000000000000ULL;
    }
}

__global__ void ExtGatherU32ByIdxKernel(const uint32_t *d_src, const uint32_t *d_idx, uint32_t n,
                                        uint32_t *d_dst) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        d_dst[i] = d_src[d_idx[i]];
    }
}

__global__ void ExtFindGroupRangesKernel(const uint32_t *d_sorted_gids, uint32_t n,
                                         uint32_t *d_grp_start, uint32_t *d_grp_end) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t g = d_sorted_gids[i];
        if (i == 0u || d_sorted_gids[i - 1u] != g) d_grp_start[g] = i;
        if (i + 1u == n || d_sorted_gids[i + 1u] != g) d_grp_end[g] = i + 1u;
    }
}

__global__ void ExtPackGidRowKernel(const uint32_t *d_gids, const uint32_t *d_rows, uint32_t n,
                                    GidRowKey *d_keys, uint32_t *d_dummy_vals) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        d_keys[i] = GidRowKey{d_gids[i], d_rows[i]};
        d_dummy_vals[i] = i;
    }
}

__global__ void ExtUnpackGidRowKernel(const GidRowKey *d_keys, uint32_t n, uint32_t *d_gids,
                                      uint32_t *d_rows) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        d_gids[i] = d_keys[i].gid;
        d_rows[i] = d_keys[i].row;
    }
}

// ---------------------------------------------------------------------------
// Ungrouped (G == 1) O(N) Radix Histogram-Select Kernels (Zero 2.2 GB Sort!)
// ---------------------------------------------------------------------------

struct QuantileHistPass0Out {
    uint64_t cnt;
    uint64_t min_key;
    uint64_t max_key;
    uint32_t hist[kQuantileHistBins11];
};

// Pass 0: counts valid rows, global min/max encoded key, and initial 11-bit (2048-bin) histogram.
__global__ void ExtQuantileHistPass0Kernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                           const uint64_t *agg_filter,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                           uint32_t shift, QuantileHistPass0Out *d_out) {
    __shared__ uint32_t s_hist[kQuantileHistBins11];
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < kQuantileHistBins11; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();

    uint64_t l_cnt = 0ULL;
    uint64_t l_min = ~0ULL;
    uint64_t l_max = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (!ExtScalarRowPasses(global_filter, agg_filter, d_row_gids_or_null, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeSignPreservingOrderKey64Fixed(val_col, r);
        ++l_cnt;
        if (k < l_min) l_min = k;
        if (k > l_max) l_max = k;
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & (kQuantileHistBins11 - 1u));
        atomicAdd(&s_hist[bin], 1u);
    }

    s_cnt[tid] = l_cnt;
    s_min[tid] = l_min;
    s_max[tid] = l_max;
    __syncthreads();

    for (uint32_t b = tid; b < kQuantileHistBins11; b += kBlockThreads) {
        const uint32_t c = s_hist[b];
        if (c != 0u) atomicAdd(&d_out->hist[b], c);
    }
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const uint64_t oc = s_cnt[tid + s];
            if (oc != 0ULL) {
                if (s_cnt[tid] == 0ULL) {
                    s_min[tid] = s_min[tid + s];
                    s_max[tid] = s_max[tid + s];
                } else {
                    if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
                    if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
                }
                s_cnt[tid] += oc;
            }
        }
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) {
        AtomicAddU64(&d_out->cnt, s_cnt[0]);
        AtomicMinU64(&d_out->min_key, s_min[0]);
        AtomicMaxU64(&d_out->max_key, s_max[0]);
    }
}

// Single-prefix 11-bit (2048-bin) refinement pass.
__global__ void ExtQuantileHistRefine11Kernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                              const uint64_t *agg_filter,
                                              const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                              uint64_t prefix_mask, uint64_t prefix_val,
                                              uint32_t shift, uint32_t bin_mask,
                                              uint32_t *d_hist) {
    __shared__ uint32_t s_hist[kQuantileHistBins11];
    const uint32_t tid = threadIdx.x;
    const uint32_t num_bins = bin_mask + 1u;
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (!ExtScalarRowPasses(global_filter, agg_filter, d_row_gids_or_null, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeSignPreservingOrderKey64Fixed(val_col, r);
        if ((k & prefix_mask) != prefix_val) continue;
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & bin_mask);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
        const uint32_t c = s_hist[b];
        if (c != 0u) atomicAdd(&d_hist[b], c);
    }
}

struct QuantilePrefixSet {
    uint32_t count;
    uint64_t prefix_mask;
    uint64_t prefixes[kQuantileMaxMultiPrefix];
};

// Multi-prefix (up to 16 active prefixes) 8-bit (256-bin) refinement pass in ONE scan (<= 16 KiB SMEM).
__global__ void ExtQuantileHistRefineMulti8Kernel(GaggDeviceCol val_col,
                                                  const uint64_t *global_filter,
                                                  const uint64_t *agg_filter,
                                                  const uint32_t *d_row_gids_or_null,
                                                  uint64_t num_rows, QuantilePrefixSet pset,
                                                  uint32_t shift, uint32_t bin_mask,
                                                  uint32_t *d_hists) {
    __shared__ uint32_t s_hists[kQuantileMaxMultiPrefix * kQuantileHistBins8];
    const uint32_t tid = threadIdx.x;
    const uint32_t num_bins = bin_mask + 1u;
    const uint32_t total_bins = pset.count * num_bins;
    for (uint32_t i = tid; i < total_bins; i += kBlockThreads) s_hists[i] = 0u;
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (!ExtScalarRowPasses(global_filter, agg_filter, d_row_gids_or_null, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeSignPreservingOrderKey64Fixed(val_col, r);
        const uint64_t p = k & pset.prefix_mask;
        for (uint32_t u = 0u; u < pset.count; ++u) {
            if (p == pset.prefixes[u]) {
                const uint32_t bin = static_cast<uint32_t>((k >> shift) & bin_mask);
                atomicAdd(&s_hists[u * num_bins + bin], 1u);
                break;
            }
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < total_bins; i += kBlockThreads) {
        const uint32_t c = s_hists[i];
        if (c != 0u) atomicAdd(&d_hists[i], c);
    }
}

struct QuantileCompactSet {
    uint32_t count;
    uint64_t prefix_mask;
    uint64_t prefixes[2u * TENZZA_AGG_MAX_AGGS];
};

// Portable block-prefix compaction of ONLY tiny candidate keys matching active prefixes (<= 65,536 rows).
__global__ void ExtQuantileCompactCandidatesKernel(GaggDeviceCol val_col,
                                                   const uint64_t *global_filter,
                                                   const uint64_t *agg_filter,
                                                   const uint32_t *d_row_gids_or_null,
                                                   uint64_t num_rows, QuantileCompactSet cset,
                                                   uint64_t *d_out_keys, uint32_t cap,
                                                   uint32_t *d_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < num_rows;
         base += tile_stride) {
        const uint64_t r = base + tid;
        uint64_t k = 0ULL;
        uint32_t keep = 0u;
        if (r < num_rows && ExtScalarRowPasses(global_filter, agg_filter, d_row_gids_or_null, r) &&
            ColRowValidFixed(val_col, r)) {
            k = EncodeSignPreservingOrderKey64Fixed(val_col, r);
            const uint64_t p = k & cset.prefix_mask;
            for (uint32_t u = 0u; u < cset.count; ++u) {
                if (p == cset.prefixes[u]) {
                    keep = 1u;
                    break;
                }
            }
        }
        s_scan[tid] = keep;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t total = s_scan[kBlockThreads - 1u];
            s_base = (total != 0u) ? atomicAdd(d_cnt, total) : 0u;
        }
        __syncthreads();
        if (keep != 0u) {
            const uint32_t pos = s_base + (s_scan[tid] - 1u);
            if (pos < cap) d_out_keys[pos] = k;
        }
        __syncthreads();
    }
}

struct UngroupedQuantileWriteItem {
    void *dst_data;
    uint64_t *dst_valid;
    int32_t dst_dtype;
    uint8_t is_cont;
    uint64_t k_lo;
    uint64_t k_hi;
    double frac;
};

struct UngroupedQuantileWriteBatch {
    uint32_t count;
    int32_t src_dtype;
    UngroupedQuantileWriteItem items[TENZZA_AGG_MAX_AGGS];
};

__global__ void ExtWriteUngroupedQuantilesKernel(UngroupedQuantileWriteBatch batch) {
    const uint32_t i = threadIdx.x;
    if (i >= batch.count) return;
    const auto &it = batch.items[i];
    if (it.is_cont != 0u) {
        WriteQuantileCont64(it.dst_data, it.dst_dtype, 0ULL, batch.src_dtype, it.k_lo, it.k_hi,
                            it.frac);
    } else {
        WriteDecodedValueConverted(it.dst_data, it.dst_dtype, 0ULL, batch.src_dtype, it.k_lo);
    }
    if (it.dst_valid != nullptr) it.dst_valid[0] = 1ULL;
}

// ---------------------------------------------------------------------------
// Grouped (G > 1) 1-Pass Counting-Scatter + SMEM Bitonic Sort Kernels
// ---------------------------------------------------------------------------

__global__ void ExtQuantileCountByGidKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                            const uint32_t *d_row_gids, uint64_t num_rows,
                                            uint64_t out_groups, uint32_t *d_grp_cnt) {
    __shared__ uint32_t s_gid[kQuantileGroupCombSlots];
    __shared__ uint32_t s_cnt[kQuantileGroupCombSlots];

    const uint32_t tid = threadIdx.x;
    const bool direct_smem = (out_groups <= static_cast<uint64_t>(kQuantileGroupCombSlots));
    uint32_t ng = direct_smem ? static_cast<uint32_t>(out_groups) : 0u;
    uint32_t num_reps = 1u;
    if (direct_smem) {
        if (ng <= 32u) num_reps = 8u;
        else if (ng <= 64u) num_reps = 4u;
        else if (ng <= 128u) num_reps = 2u;
    }
    const uint32_t init_slots = direct_smem ? (num_reps * ng) : kQuantileGroupCombSlots;
    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        if (!direct_smem) s_gid[i] = kInvalidGroupId;
        s_cnt[i] = 0u;
    }
    __syncthreads();

    uint32_t rep = 0u;
    if (num_reps == 8u) rep = (tid >> 5u) & 7u;
    else if (num_reps == 4u) rep = (tid >> 6u) & 3u;
    else if (num_reps == 2u) rep = (tid >> 7u) & 1u;
    const uint32_t rep_base = rep * ng;

    uint32_t run_gid = kInvalidGroupId;
    uint32_t run_cnt = 0u;
    auto flush_run = [&]() {
        if (run_cnt == 0u) return;
        if (direct_smem) {
            atomicAdd(&s_cnt[rep_base + run_gid], run_cnt);
        } else {
            const uint32_t cs = (run_gid ^ (run_gid >> 8u)) & (kQuantileGroupCombSlots - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, run_gid);
                owner = (prev == kInvalidGroupId) ? run_gid : prev;
            }
            if (owner == run_gid) atomicAdd(&s_cnt[cs], run_cnt);
            else atomicAdd(&d_grp_cnt[run_gid], run_cnt);
        }
        run_cnt = 0u;
    };

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        if (gid == run_gid) {
            ++run_cnt;
        } else {
            flush_run();
            run_gid = gid;
            run_cnt = 1u;
        }
    }
    flush_run();
    __syncthreads();

    if (direct_smem) {
        for (uint32_t g = tid; g < ng; g += kBlockThreads) {
            uint32_t sum = 0u;
            for (uint32_t rp = 0u; rp < num_reps; ++rp) sum += s_cnt[rp * ng + g];
            if (sum != 0u) atomicAdd(&d_grp_cnt[g], sum);
        }
    } else {
        for (uint32_t i = tid; i < kQuantileGroupCombSlots; i += kBlockThreads) {
            const uint32_t c = s_cnt[i];
            if (c != 0u) {
                const uint32_t gid = s_gid[i];
                if (gid != kInvalidGroupId) atomicAdd(&d_grp_cnt[gid], c);
            }
        }
    }
}

struct QuantileGroupStats {
    uint32_t total_vcnt;
    uint32_t max_grp_cnt;
    uint32_t num_large_groups;
    uint32_t large_rows;
};

__global__ void ExtQuantileGroupStatsKernel(const uint32_t *d_grp_cnt, const uint32_t *d_grp_start,
                                            uint64_t out_groups, uint32_t smem_limit,
                                            uint32_t *d_grp_cursor, QuantileGroupStats *d_stats) {
    __shared__ uint32_t s_max[kBlockThreads];
    __shared__ uint32_t s_nlarge[kBlockThreads];
    __shared__ uint32_t s_lrows[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    uint32_t l_max = 0u;
    uint32_t l_nlarge = 0u;
    uint32_t l_lrows = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; g < out_groups;
         g += stride) {
        const uint32_t c = d_grp_cnt[g];
        const uint32_t st = d_grp_start[g];
        d_grp_cursor[g] = st;
        if (c > l_max) l_max = c;
        if (c > smem_limit) {
            ++l_nlarge;
            l_lrows += c;
        }
        if (g + 1ULL == out_groups) d_stats->total_vcnt = st + c;
    }

    s_max[tid] = l_max;
    s_nlarge[tid] = l_nlarge;
    s_lrows[tid] = l_lrows;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_nlarge[tid] += s_nlarge[tid + s];
            s_lrows[tid] += s_lrows[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_max[0] != 0u) atomicMax(&d_stats->max_grp_cnt, s_max[0]);
        if (s_nlarge[0] != 0u) atomicAdd(&d_stats->num_large_groups, s_nlarge[0]);
        if (s_lrows[0] != 0u) atomicAdd(&d_stats->large_rows, s_lrows[0]);
    }
}

template <typename KeyT>
__global__ void ExtQuantileScatterSmallGKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                               const uint32_t *d_row_gids, uint64_t num_rows,
                                               uint32_t num_groups, uint32_t *d_grp_cursor,
                                               KeyT *d_out_keys) {
    __shared__ uint32_t s_cnt[kQuantileGroupCombSlots];
    __shared__ uint32_t s_base[kQuantileGroupCombSlots];
    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < num_rows;
         base += tile_stride) {
        for (uint32_t g = tid; g < num_groups; g += kBlockThreads) s_cnt[g] = 0u;
        __syncthreads();

        const uint64_t r = base + tid;
        uint32_t gid = kInvalidGroupId;
        KeyT key = 0;
        uint32_t local_off = 0u;
        if (r < num_rows) {
            const uint32_t g = d_row_gids[r];
            if (g < num_groups && (agg_filter == nullptr || RowIsValid(agg_filter, r)) &&
                ColRowValidFixed(val_col, r)) {
                gid = g;
                key = static_cast<KeyT>(EncodeSignPreservingOrderKey64Fixed(val_col, r));
                local_off = atomicAdd(&s_cnt[g], 1u);
            }
        }
        __syncthreads();

        for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
            const uint32_t c = s_cnt[g];
            s_base[g] = (c != 0u) ? atomicAdd(&d_grp_cursor[g], c) : 0u;
        }
        __syncthreads();

        if (gid != kInvalidGroupId) d_out_keys[s_base[gid] + local_off] = key;
        __syncthreads();
    }
}

template <typename KeyT>
__global__ void ExtQuantileScatterGeneralKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                                const uint32_t *d_row_gids, uint64_t num_rows,
                                                uint64_t out_groups, uint32_t *d_grp_cursor,
                                                KeyT *d_out_keys) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint32_t pos = atomicAdd(&d_grp_cursor[gid], 1u);
        d_out_keys[pos] = static_cast<KeyT>(EncodeSignPreservingOrderKey64Fixed(val_col, r));
    }
}

// Portable __syncthreads() per-group SMEM bitonic sort (1 block per group, zero warp intrinsics).
template <typename KeyT, uint32_t kSmemLimit>
__global__ void ExtQuantileBitonicSortGroupsKernel(KeyT *d_keys, const uint32_t *d_grp_start,
                                                   const uint32_t *d_grp_cnt, uint64_t out_groups) {
    __shared__ KeyT s_k[kSmemLimit];
    const uint32_t tid = threadIdx.x;

    for (uint64_t g = blockIdx.x; g < out_groups; g += gridDim.x) {
        const uint32_t len = d_grp_cnt[g];
        if (len <= 1u || len > kSmemLimit) continue;
        const uint32_t start = d_grp_start[g];
        uint32_t pow2 = 2u;
        while (pow2 < len) pow2 <<= 1u;

        for (uint32_t i = tid; i < pow2; i += kBlockThreads) {
            s_k[i] = (i < len) ? d_keys[start + i] : static_cast<KeyT>(~static_cast<KeyT>(0));
        }
        __syncthreads();

        for (uint32_t k = 2u; k <= pow2; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint32_t i = tid; i < pow2; i += kBlockThreads) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const bool asc = ((i & k) == 0u);
                        const KeyT a = s_k[i];
                        const KeyT b = s_k[ixj];
                        if (asc ? (a > b) : (a < b)) {
                            s_k[i] = b;
                            s_k[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }

        for (uint32_t i = tid; i < len; i += kBlockThreads) {
            d_keys[start + i] = s_k[i];
        }
        __syncthreads();
    }
}

struct LargeGroupDesc {
    uint32_t gid;
    uint32_t start;
    uint32_t len;
};

__global__ void ExtCollectLargeGroupsKernel(const uint32_t *d_grp_start, const uint32_t *d_grp_cnt,
                                            uint64_t out_groups, uint32_t smem_limit,
                                            LargeGroupDesc *d_large, uint32_t cap,
                                            uint32_t *d_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < out_groups;
         g += stride) {
        const uint32_t len = d_grp_cnt[g];
        if (len > smem_limit) {
            const uint32_t pos = atomicAdd(d_cnt, 1u);
            if (pos < cap) d_large[pos] = LargeGroupDesc{static_cast<uint32_t>(g), d_grp_start[g], len};
        }
    }
}

template <typename KeyT>
__global__ void ExtPackLargeGroupRowsKernel(const KeyT *d_keys, const uint32_t *d_grp_start,
                                            const uint32_t *d_grp_cnt, uint64_t out_groups,
                                            uint32_t smem_limit, uint32_t *d_out_gids,
                                            KeyT *d_out_keys, uint32_t *d_cursor) {
    for (uint64_t g = blockIdx.x; g < out_groups; g += gridDim.x) {
        const uint32_t len = d_grp_cnt[g];
        if (len <= smem_limit) continue;
        __shared__ uint32_t s_dst;
        if (threadIdx.x == 0u) s_dst = atomicAdd(d_cursor, len);
        __syncthreads();
        const uint32_t start = d_grp_start[g];
        const uint32_t dst = s_dst;
        for (uint32_t i = threadIdx.x; i < len; i += kBlockThreads) {
            d_out_gids[dst + i] = static_cast<uint32_t>(g);
            d_out_keys[dst + i] = d_keys[start + i];
        }
        __syncthreads();
    }
}

template <typename KeyT>
__global__ void ExtScatterSortedLargeRowsKernel(const uint32_t *d_sorted_gids,
                                                const KeyT *d_sorted_keys, uint32_t n,
                                                const uint32_t *d_grp_start,
                                                const uint32_t *d_large_grp_base, KeyT *d_keys) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t g = d_sorted_gids[i];
        const uint32_t local_off = i - d_large_grp_base[g];
        d_keys[d_grp_start[g] + local_off] = d_sorted_keys[i];
    }
}

__global__ void ExtFindLargeGroupBaseKernel(const uint32_t *d_sorted_gids, uint32_t n,
                                            uint32_t *d_large_grp_base) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t g = d_sorted_gids[i];
        if (i == 0u || d_sorted_gids[i - 1u] != g) d_large_grp_base[g] = i;
    }
}

template <typename KeyT>
__global__ void ExtFinalizeQuantileGroupedKernel(const KeyT *d_sorted_keys,
                                                 const uint32_t *d_grp_start,
                                                 const uint32_t *d_grp_cnt, uint64_t out_groups,
                                                 int32_t src_dtype, uint8_t is_cont, double q,
                                                 uint8_t desc, void *dst_data, int32_t dst_dtype,
                                                 uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint32_t n = d_grp_cnt[g];
            if (n == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else {
                const uint32_t start = d_grp_start[g];
                if (is_cont == 0u) {
                    const uint32_t idx = ComputeQuantileDiscIndex(n, q, desc);
                    WriteDecodedValueConverted(dst_data, dst_dtype, g, src_dtype,
                                               static_cast<uint64_t>(d_sorted_keys[start + idx]));
                    vf = 1u;
                } else {
                    uint32_t lo_i = 0u;
                    uint32_t hi_i = 0u;
                    double frac = 0.0;
                    ComputeQuantileContBounds(n, q, desc, lo_i, hi_i, frac);
                    WriteQuantileCont64(dst_data, dst_dtype, g, src_dtype,
                                        static_cast<uint64_t>(d_sorted_keys[start + lo_i]),
                                        static_cast<uint64_t>(d_sorted_keys[start + hi_i]), frac);
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

__global__ void ExtFinalizeQuantile128Kernel(GaggDeviceCol val_col, const uint32_t *d_sorted_rows,
                                             const uint32_t *d_grp_start_or_null,
                                             const uint32_t *d_grp_end_or_null,
                                             uint32_t single_group_n, uint64_t out_groups,
                                             uint8_t is_cont, double q, uint8_t desc,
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
            const uint32_t start = d_grp_start_or_null ? d_grp_start_or_null[g] : 0u;
            const uint32_t end = d_grp_end_or_null ? d_grp_end_or_null[g] : single_group_n;
            const uint32_t n = (end > start) ? (end - start) : 0u;
            if (n == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else if (is_cont == 0u) {
                const uint32_t idx = ComputeQuantileDiscIndex(n, q, desc);
                const auto v = LoadNumericAsI128Fixed(val_col, d_sorted_rows[start + idx]);
                if (dst_dtype == TENZZA_DTYPE_I128) {
                    static_cast<TenzzaI128 *>(dst_data)[g] = TenzzaI128{v.lo, v.hi};
                } else if (dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_F32) {
                    WriteF64Dst(dst_data, dst_dtype, g, SignedI128ToDouble(v));
                } else {
                    WriteRawBitsIntDst(dst_data, dst_dtype, g, v.lo);
                }
                vf = 1u;
            } else {
                uint32_t lo_i = 0u;
                uint32_t hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, q, desc, lo_i, hi_i, frac);
                const auto v_lo = LoadNumericAsI128Fixed(val_col, d_sorted_rows[start + lo_i]);
                const auto v_hi = LoadNumericAsI128Fixed(val_col, d_sorted_rows[start + hi_i]);
                if (dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_F32) {
                    const double d_lo = SignedI128ToDouble(v_lo);
                    const double d_hi = SignedI128ToDouble(v_hi);
                    const double res =
                        (lo_i == hi_i || frac <= 0.0) ? d_lo : (d_lo + frac * (d_hi - d_lo));
                    WriteF64Dst(dst_data, dst_dtype, g, res);
                } else {
                    const auto res = InterpolateI128Trunc(v_lo, v_hi, frac);
                    if (dst_dtype == TENZZA_DTYPE_I128) {
                        static_cast<TenzzaI128 *>(dst_data)[g] = TenzzaI128{res.lo, res.hi};
                    } else {
                        WriteRawBitsIntDst(dst_data, dst_dtype, g, res.lo);
                    }
                }
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

__global__ void ExtSelectQuantileVarcharRowKernel(const uint32_t *d_sorted_rows,
                                                  const uint32_t *d_grp_start_or_null,
                                                  const uint32_t *d_grp_end_or_null,
                                                  uint32_t single_group_n, uint64_t out_groups,
                                                  double q, uint8_t desc, uint32_t *d_out_rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < out_groups;
         g += stride) {
        const uint32_t start = d_grp_start_or_null ? d_grp_start_or_null[g] : 0u;
        const uint32_t end = d_grp_end_or_null ? d_grp_end_or_null[g] : single_group_n;
        const uint32_t n = (end > start) ? (end - start) : 0u;
        if (n == 0u) {
            d_out_rows[g] = kEmptyRowId;
        } else {
            const uint32_t idx = ComputeQuantileDiscIndex(n, q, desc);
            d_out_rows[g] = d_sorted_rows[start + idx];
        }
    }
}

// ---------------------------------------------------------------------------
// Portable Sort Helpers (Used by SUM/AVG_DISTINCT & I128/VARCHAR Quantiles)
// ---------------------------------------------------------------------------

inline int32_t SortPairsByGidAndKey64(hipStream_t stream, uint32_t vcnt, uint64_t out_groups,
                                      const uint32_t *d_in_gids, const uint64_t *d_in_keys,
                                      DeviceBuf &d_sorted_gids_out, DeviceBuf &d_sorted_keys_out,
                                      ScratchBudgetTracker &tracker) {
    const size_t vn = static_cast<size_t>(vcnt);
    if (out_groups <= 1ULL) {
        size_t tmp_bytes = 0u;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(nullptr, tmp_bytes, d_in_keys,
                                                 static_cast<uint64_t *>(nullptr), vn, false,
                                                 nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp(stream);
        if (!d_sorted_keys_out.Alloc(vn * sizeof(uint64_t), &tracker, stream) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_bytes), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        size_t run_tmp = d_tmp.bytes;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(d_tmp.ptr, run_tmp, d_in_keys,
                                                 d_sorted_keys_out.As<uint64_t>(), vn, false,
                                                 stream)) ||
            !SyncExtStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_AGG_OK;
    }

    const unsigned int gid_end_bit = static_cast<unsigned int>(QuantileBitsForCount(out_groups));
    size_t t1 = 0u;
    size_t t2 = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            nullptr, t1, static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), vn, false,
            nullptr)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBits(
            nullptr, t2, static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr), vn, false,
            gid_end_bit, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_key_mid(stream), d_gid_mid(stream), d_tmp(stream);
    if (!d_key_mid.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_gid_mid.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_sorted_gids_out.Alloc(vn * sizeof(uint32_t), &tracker, stream) ||
        !d_sorted_keys_out.Alloc(vn * sizeof(uint64_t), &tracker, stream) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    size_t s1 = d_tmp.bytes;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(d_tmp.ptr, s1, d_in_keys, d_key_mid.As<uint64_t>(),
                                              d_in_gids, d_gid_mid.As<uint32_t>(), vn, false,
                                              stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    size_t s2 = d_tmp.bytes;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(
            d_tmp.ptr, s2, d_gid_mid.As<uint32_t>(), d_sorted_gids_out.As<uint32_t>(),
            d_key_mid.As<uint64_t>(), d_sorted_keys_out.As<uint64_t>(), vn, false, gid_end_bit,
            stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_AGG_OK;
}

inline int32_t SortRowsByGidAndI128(hipStream_t stream, const GaggDeviceCol &val_col, uint32_t vcnt,
                                    uint64_t out_groups, const uint32_t *d_in_gids,
                                    const uint32_t *d_in_rows, DeviceBuf &d_sorted_gids_out,
                                    DeviceBuf &d_sorted_rows_out, ScratchBudgetTracker &tracker) {
    const size_t vn = static_cast<size_t>(vcnt);
    const unsigned int gid_end_bit = static_cast<unsigned int>(QuantileBitsForCount(out_groups));
    size_t t64 = 0u;
    size_t t32 = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            nullptr, t64, static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), vn, false,
            nullptr)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBits(
            nullptr, t32, static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), vn, false,
            gid_end_bit, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_k64_a(stream), d_k64_b(stream), d_idx_a(stream), d_idx_b(stream), d_tmp(stream);
    if (!d_k64_a.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_k64_b.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_idx_a.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_idx_b.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t64, t32)), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(vn));
    ExtExtractI128LoKernel<<<grid, kBlockThreads, 0, stream>>>(
        val_col, d_in_rows, vcnt, d_k64_a.As<uint64_t>(), d_idx_a.As<uint32_t>());
    size_t s1 = d_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::RadixSortPairs(d_tmp.ptr, s1, d_k64_a.As<uint64_t>(),
                                              d_k64_b.As<uint64_t>(), d_idx_a.As<uint32_t>(),
                                              d_idx_b.As<uint32_t>(), vn, false, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    ExtExtractI128HiOrdKernel<<<grid, kBlockThreads, 0, stream>>>(
        val_col, d_in_rows, d_idx_b.As<uint32_t>(), vcnt, d_k64_a.As<uint64_t>());
    size_t s2 = d_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::RadixSortPairs(d_tmp.ptr, s2, d_k64_a.As<uint64_t>(),
                                              d_k64_b.As<uint64_t>(), d_idx_b.As<uint32_t>(),
                                              d_idx_a.As<uint32_t>(), vn, false, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t *d_final_idx = d_idx_a.As<uint32_t>();
    DeviceBuf d_gid_in(stream);
    if (out_groups > 1ULL) {
        if (!d_gid_in.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_sorted_gids_out.Alloc(vn * sizeof(uint32_t), &tracker, stream)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtGatherU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_in_gids, d_idx_a.As<uint32_t>(), vcnt, d_gid_in.As<uint32_t>());
        size_t s3 = d_tmp.bytes;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                d_tmp.ptr, s3, d_gid_in.As<uint32_t>(), d_sorted_gids_out.As<uint32_t>(),
                d_idx_a.As<uint32_t>(), d_idx_b.As<uint32_t>(), vn, false, gid_end_bit, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        d_final_idx = d_idx_b.As<uint32_t>();
    }

    if (!d_sorted_rows_out.Alloc(vn * sizeof(uint32_t), &tracker, stream)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    ExtGatherU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_in_rows, d_final_idx, vcnt, d_sorted_rows_out.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    return TENZZA_AGG_OK;
}

inline int32_t SortRowsByGidAndVarchar(hipStream_t stream, const GaggDeviceCol &val_col,
                                       uint32_t vcnt, const uint32_t *d_in_gids,
                                       const uint32_t *d_in_rows, DeviceBuf &d_sorted_gids_out,
                                       DeviceBuf &d_sorted_rows_out,
                                       ScratchBudgetTracker &tracker) {
    const size_t vn = static_cast<size_t>(vcnt);
    GidVarcharLess cmp{val_col};
    size_t tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::MergeSortPairs(
            nullptr, tmp_bytes, static_cast<GidRowKey *>(nullptr), static_cast<uint32_t *>(nullptr),
            vn, cmp, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_pairs(stream), d_vals(stream), d_tmp(stream);
    if (!d_pairs.Alloc(vn * sizeof(GidRowKey), &tracker) ||
        !d_vals.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_bytes), &tracker) ||
        !d_sorted_gids_out.Alloc(vn * sizeof(uint32_t), &tracker, stream) ||
        !d_sorted_rows_out.Alloc(vn * sizeof(uint32_t), &tracker, stream)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(vn));
    ExtPackGidRowKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_in_gids, d_in_rows, vcnt, d_pairs.As<GidRowKey>(), d_vals.As<uint32_t>());
    size_t run_tmp = d_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::MergeSortPairs(d_tmp.ptr, run_tmp, d_pairs.As<GidRowKey>(),
                                              d_vals.As<uint32_t>(), vn, cmp, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    ExtUnpackGidRowKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_pairs.As<GidRowKey>(), vcnt, d_sorted_gids_out.As<uint32_t>(),
        d_sorted_rows_out.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Ungrouped (G == 1) O(N) Multi-Quantile Radix Histogram-Select Host Driver
// ---------------------------------------------------------------------------

struct HistRankTarget {
    uint32_t rank;
    uint64_t prefix;
    uint32_t rank_offset;
    uint32_t bucket_cnt;
    uint64_t resolved_key;
    bool resolved;
};

inline int32_t EvalUngroupedNumericQuantilesHistSelect(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids_or_null, uint64_t num_rows,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker) {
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
    const uint32_t shift0 = (initial_bits > 11u) ? (initial_bits - 11u) : 0u;

    DeviceBuf d_pass0(stream), d_ref_hist(stream);
    if (!d_pass0.Alloc(sizeof(QuantileHistPass0Out), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);

    QuantileHistPass0Out init_p0{};
    init_p0.cnt = 0ULL;
    init_p0.min_key = ~0ULL;
    init_p0.max_key = 0ULL;
    if (HipFail(hipMemsetAsync(d_pass0.ptr, 0, sizeof(QuantileHistPass0Out), stream)) ||
        !StageH2DAsync(d_pass0.ptr, &init_p0, sizeof(uint64_t) * 3u, stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    ExtQuantileHistPass0Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, aggs.global_filter, agg_filter, d_row_gids_or_null, num_rows, shift0,
        d_pass0.As<QuantileHistPass0Out>());

    QuantileHistPass0Out h_p0{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_p0, d_pass0.ptr, sizeof(QuantileHistPass0Out),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (h_p0.cnt == 0ULL) {
        sync_guard.Disarm();
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t idx = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, 1ULL, &destinations[idx], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[idx] = true;
        }
        return TENZZA_AGG_OK;
    }

    const uint32_t vcnt = static_cast<uint32_t>(h_p0.cnt);
    std::vector<HistRankTarget> targets;
    targets.reserve(static_cast<size_t>(q_count) * 2u);
    uint32_t q_lo_t[TENZZA_AGG_MAX_AGGS]{};
    uint32_t q_hi_t[TENZZA_AGG_MAX_AGGS]{};
    double q_frac[TENZZA_AGG_MAX_AGGS]{};

    auto add_target = [&](uint32_t rank) -> uint32_t {
        for (uint32_t t = 0u; t < static_cast<uint32_t>(targets.size()); ++t) {
            if (targets[t].rank == rank) return t;
        }
        targets.push_back(HistRankTarget{rank, 0ULL, 0u, vcnt, 0ULL, false});
        return static_cast<uint32_t>(targets.size() - 1u);
    };

    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        if (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_DISC) {
            const uint32_t r0 = ComputeQuantileDiscIndex(vcnt, es.quantile_q, es.quantile_desc);
            const uint32_t t0 = add_target(r0);
            q_lo_t[qi] = t0;
            q_hi_t[qi] = t0;
            q_frac[qi] = 0.0;
        } else {
            uint32_t lo_i = 0u;
            uint32_t hi_i = 0u;
            double frac = 0.0;
            ComputeQuantileContBounds(vcnt, es.quantile_q, es.quantile_desc, lo_i, hi_i, frac);
            q_lo_t[qi] = add_target(lo_i);
            q_hi_t[qi] = add_target(hi_i);
            q_frac[qi] = frac;
        }
    }

    uint32_t cur_shift = shift0;
    uint64_t cur_prefix_mask = (shift0 >= 64u) ? 0ULL : (~0ULL << shift0);

    if (h_p0.min_key == h_p0.max_key) {
        for (auto &t : targets) {
            t.resolved_key = h_p0.min_key;
            t.resolved = true;
        }
    } else {
        // Check if all elements share leading bits below shift0 (e.g. narrow range inside I64/F64).
        const uint32_t diff_bits = QuantileHighestBitPos64(h_p0.min_key ^ h_p0.max_key);
        if (shift0 >= diff_bits) {
            cur_shift = diff_bits;
            cur_prefix_mask = (diff_bits >= 64u) ? 0ULL : (~0ULL << diff_bits);
            const uint64_t common_prefix = h_p0.min_key & cur_prefix_mask;
            for (auto &t : targets) {
                t.prefix = common_prefix;
                t.rank_offset = 0u;
                t.bucket_cnt = vcnt;
            }
        } else {
            // Resolve Pass-0 histogram buckets for every target.
            for (auto &t : targets) {
                uint32_t acc = 0u;
                for (uint32_t b = 0u; b < kQuantileHistBins11; ++b) {
                    const uint32_t c = h_p0.hist[b];
                    if (c == 0u) continue;
                    if (t.rank < acc + c) {
                        t.prefix = static_cast<uint64_t>(b) << shift0;
                        t.rank_offset = acc;
                        t.bucket_cnt = c;
                        if (shift0 == 0u) {
                            t.resolved_key = t.prefix;
                            t.resolved = true;
                        }
                        break;
                    }
                    acc += c;
                }
            }
        }
    }

    // Refine remaining unresolved targets via O(N) radix histogram passes until either
    // cur_shift == 0 OR total active candidates <= kQuantileEarlyCompactMax (65,536).
    while (cur_shift > 0u) {
        // Deduplicate unresolved prefixes and compute total candidate rows.
        std::vector<uint64_t> uniq_pref;
        std::vector<uint32_t> uniq_cnt;
        uint64_t total_cands = 0ULL;
        for (const auto &t : targets) {
            if (t.resolved) continue;
            bool found = false;
            for (size_t u = 0u; u < uniq_pref.size(); ++u) {
                if (uniq_pref[u] == t.prefix) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                uniq_pref.push_back(t.prefix);
                uniq_cnt.push_back(t.bucket_cnt);
                total_cands += static_cast<uint64_t>(t.bucket_cnt);
            }
        }
        if (uniq_pref.empty()) break;

        if (total_cands <= static_cast<uint64_t>(kQuantileEarlyCompactMax)) {
            // Early exit: compact ONLY the <= 65,536 matching keys and radix-sort in L2!
            std::sort(uniq_pref.begin(), uniq_pref.end());
            QuantileCompactSet cset{};
            cset.count = static_cast<uint32_t>(uniq_pref.size());
            cset.prefix_mask = cur_prefix_mask;
            std::vector<uint32_t> pref_start(uniq_pref.size(), 0u);
            uint32_t run_off = 0u;
            for (size_t u = 0u; u < uniq_pref.size(); ++u) {
                cset.prefixes[u] = uniq_pref[u];
                pref_start[u] = run_off;
                uint32_t cnt_u = 0u;
                for (const auto &t : targets) {
                    if (!t.resolved && t.prefix == uniq_pref[u]) {
                        cnt_u = t.bucket_cnt;
                        break;
                    }
                }
                run_off += cnt_u;
            }
            const uint32_t cap = run_off;
            DeviceBuf d_cands(stream), d_sorted(stream), d_cnt(stream), d_sort_tmp(stream);
            size_t stmp_bytes = 0u;
            if (HipFail(tenzza::runtime::prim::RadixSortKeys(
                    nullptr, stmp_bytes, static_cast<const uint64_t *>(nullptr),
                    static_cast<uint64_t *>(nullptr), cap, false, nullptr))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (!d_cands.Alloc(static_cast<size_t>(cap) * sizeof(uint64_t), &tracker) ||
                !d_sorted.Alloc(static_cast<size_t>(cap) * sizeof(uint64_t), &tracker) ||
                !d_cnt.Alloc(sizeof(uint32_t), &tracker) ||
                !d_sort_tmp.Alloc(std::max<size_t>(kScratchAlign, stmp_bytes), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            ExtQuantileCompactCandidatesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, aggs.global_filter, agg_filter, d_row_gids_or_null, num_rows, cset,
                d_cands.As<uint64_t>(), cap, d_cnt.As<uint32_t>());
            size_t run_tmp = d_sort_tmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::RadixSortKeys(d_sort_tmp.ptr, run_tmp,
                                                     d_cands.As<uint64_t>(),
                                                     d_sorted.As<uint64_t>(), cap, false, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::vector<uint64_t> h_sorted(cap);
            if (HipFail(hipMemcpyAsync(h_sorted.data(), d_sorted.ptr,
                                       static_cast<size_t>(cap) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            for (auto &t : targets) {
                if (t.resolved) continue;
                size_t u = 0u;
                while (u < uniq_pref.size() && uniq_pref[u] != t.prefix) ++u;
                const uint32_t idx = pref_start[u] + (t.rank - t.rank_offset);
                t.resolved_key = h_sorted[idx];
                t.resolved = true;
            }
            break;
        }

        // Histogram refinement pass: 11-bit (2048-bin) if 1 unique prefix, else 8-bit (256-bin) per prefix.
        if (uniq_pref.size() == 1u) {
            const uint32_t step_bits = (cur_shift > 11u) ? 11u : cur_shift;
            const uint32_t next_shift = cur_shift - step_bits;
            const uint32_t num_bins = 1u << step_bits;
            const uint32_t bin_mask = num_bins - 1u;
            const size_t hbytes = static_cast<size_t>(num_bins) * sizeof(uint32_t);
            if (d_ref_hist.bytes < hbytes && !d_ref_hist.Alloc(hbytes, &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_ref_hist.ptr, 0, hbytes, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            ExtQuantileHistRefine11Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, aggs.global_filter, agg_filter, d_row_gids_or_null, num_rows,
                cur_prefix_mask, uniq_pref[0], next_shift, bin_mask, d_ref_hist.As<uint32_t>());
            std::vector<uint32_t> h_hist(num_bins);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_hist.data(), d_ref_hist.ptr, hbytes,
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            for (auto &t : targets) {
                if (t.resolved) continue;
                uint32_t acc = t.rank_offset;
                for (uint32_t b = 0u; b < num_bins; ++b) {
                    const uint32_t c = h_hist[b];
                    if (c == 0u) continue;
                    if (t.rank < acc + c) {
                        t.prefix |= (static_cast<uint64_t>(b) << next_shift);
                        t.rank_offset = acc;
                        t.bucket_cnt = c;
                        if (next_shift == 0u) {
                            t.resolved_key = t.prefix;
                            t.resolved = true;
                        }
                        break;
                    }
                    acc += c;
                }
            }
            cur_shift = next_shift;
            cur_prefix_mask = (cur_shift >= 64u) ? 0ULL : (~0ULL << cur_shift);
        } else {
            const uint32_t step_bits = (cur_shift > 8u) ? 8u : cur_shift;
            const uint32_t next_shift = cur_shift - step_bits;
            const uint32_t num_bins = 1u << step_bits;
            const uint32_t bin_mask = num_bins - 1u;

            // Process up to 16 active prefixes per pass (<= 16 KiB SMEM).
            std::vector<uint8_t> target_updated(targets.size(), 0u);
            for (size_t base_u = 0u; base_u < uniq_pref.size();
                 base_u += kQuantileMaxMultiPrefix) {
                const uint32_t chunk_u = static_cast<uint32_t>(
                    std::min<size_t>(kQuantileMaxMultiPrefix, uniq_pref.size() - base_u));
                QuantilePrefixSet pset{};
                pset.count = chunk_u;
                pset.prefix_mask = cur_prefix_mask;
                for (uint32_t u = 0u; u < chunk_u; ++u) pset.prefixes[u] = uniq_pref[base_u + u];

                const size_t hbytes =
                    static_cast<size_t>(chunk_u) * static_cast<size_t>(num_bins) * sizeof(uint32_t);
                if (d_ref_hist.bytes < hbytes && !d_ref_hist.Alloc(hbytes, &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
                if (HipFail(hipMemsetAsync(d_ref_hist.ptr, 0, hbytes, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                ExtQuantileHistRefineMulti8Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ad.val_col, aggs.global_filter, agg_filter, d_row_gids_or_null, num_rows, pset,
                    next_shift, bin_mask, d_ref_hist.As<uint32_t>());
                std::vector<uint32_t> h_hists(static_cast<size_t>(chunk_u) * num_bins);
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_hists.data(), d_ref_hist.ptr, hbytes,
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncExtStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                for (size_t ti = 0u; ti < targets.size(); ++ti) {
                    auto &t = targets[ti];
                    if (t.resolved || target_updated[ti] != 0u) continue;
                    int32_t match_u = -1;
                    for (uint32_t u = 0u; u < chunk_u; ++u) {
                        if (t.prefix == pset.prefixes[u]) {
                            match_u = static_cast<int32_t>(u);
                            break;
                        }
                    }
                    if (match_u < 0) continue;
                    target_updated[ti] = 1u;
                    const uint32_t *hist_u =
                        h_hists.data() + static_cast<size_t>(match_u) * num_bins;
                    uint32_t acc = t.rank_offset;
                    for (uint32_t b = 0u; b < num_bins; ++b) {
                        const uint32_t c = hist_u[b];
                        if (c == 0u) continue;
                        if (t.rank < acc + c) {
                            t.prefix |= (static_cast<uint64_t>(b) << next_shift);
                            t.rank_offset = acc;
                            t.bucket_cnt = c;
                            if (next_shift == 0u) {
                                t.resolved_key = t.prefix;
                                t.resolved = true;
                            }
                            break;
                        }
                        acc += c;
                    }
                }
            }
            cur_shift = next_shift;
            cur_prefix_mask = (cur_shift >= 64u) ? 0ULL : (~0ULL << cur_shift);
        }
    }

    // Write ALL Q exact outputs on device in 1 tiny 1-block kernel (exact DuckDB decode/interp).
    UngroupedQuantileWriteBatch wbatch{};
    wbatch.count = q_count;
    wbatch.src_dtype = ad.val_col.dtype;
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        TenzzaColumnView &dst = destinations[orig];
        wbatch.items[qi] = UngroupedQuantileWriteItem{
            dst.d_data,
            dst.d_valid_bits,
            dst.dtype,
            (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? uint8_t{1u} : uint8_t{0u},
            targets[q_lo_t[qi]].resolved_key,
            targets[q_hi_t[qi]].resolved_key,
            q_frac[qi]};
    }
    ExtWriteUngroupedQuantilesKernel<<<1u, 32u, 0, stream>>>(wbatch);
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    sync_guard.Disarm();

    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = 1ULL;
        destinations[orig].has_nulls = 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Fast Single-Sort Packed Composite-Key Quantiles for Multi-Group (G > 64)
// ---------------------------------------------------------------------------

template <typename KeyT>
inline hipError_t QuantileRadixSortKeysBits(void *d_temp, size_t &temp_bytes,
                                            const KeyT *d_keys_in, KeyT *d_keys_out,
                                            size_t num_items, unsigned int end_bit,
                                            hipStream_t stream) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return rocprim::radix_sort_keys(d_temp, temp_bytes, d_keys_in, d_keys_out, num_items, 0u,
                                    end_bit, stream);
#else
    return cub::DeviceRadixSort::SortKeys(d_temp, temp_bytes, d_keys_in, d_keys_out, num_items, 0,
                                          static_cast<int>(end_bit), stream);
#endif
}

template <typename PackedT, uint32_t kValShift>
__launch_bounds__(256, 4)
__global__ void ExtPackCompositeQuantileKeysKernel(GaggDeviceCol val_col,
                                                   const uint64_t *agg_filter,
                                                   const uint32_t *d_row_gids, uint64_t num_rows,
                                                   uint32_t num_groups, PackedT *d_out,
                                                   uint32_t *d_cnt) {
    constexpr uint64_t kValMask = (kValShift == 16u) ? 0xFFFFULL : 0xFFFFFFFFULL;
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;

    const uint32_t tid = threadIdx.x;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        const uint64_t r = base + tid;
        uint32_t keep = 0u;
        PackedT pk = 0;
        if (r < row_end) {
            const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
            if (gid < num_groups && (agg_filter == nullptr || RowIsValid(agg_filter, r)) &&
                ColRowValidFixed(val_col, r)) {
                const uint64_t ord = EncodeSignPreservingOrderKey64Fixed(val_col, r) & kValMask;
                pk = (static_cast<PackedT>(gid) << kValShift) | static_cast<PackedT>(ord);
                keep = 1u;
            }
        }
        const uint32_t pos = BlockCompactAlloc256(keep, d_cnt, s_scan, s_chunk, s_base);
        if (keep != 0u) d_out[pos] = pk;
    }
}

template <typename PackedT, uint32_t kValShift>
__global__ void ExtFindPackedGroupRangesKernel(const PackedT *d_sorted, uint32_t vcnt,
                                               uint32_t *d_grp_start, uint32_t *d_grp_end) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(vcnt); i += stride) {
        const uint32_t g = static_cast<uint32_t>(d_sorted[i] >> kValShift);
        if (i == 0ULL || g != static_cast<uint32_t>(d_sorted[i - 1ULL] >> kValShift)) {
            d_grp_start[g] = static_cast<uint32_t>(i);
        }
        if (i + 1ULL == static_cast<uint64_t>(vcnt) ||
            g != static_cast<uint32_t>(d_sorted[i + 1ULL] >> kValShift)) {
            d_grp_end[g] = static_cast<uint32_t>(i + 1ULL);
        }
    }
}

template <typename PackedT, uint32_t kValShift>
__global__ void ExtFinalizeQuantilePackedKernel(const PackedT *d_sorted,
                                                const uint32_t *d_grp_start,
                                                const uint32_t *d_grp_end, uint64_t out_groups,
                                                int32_t src_dtype, uint8_t is_cont, double q,
                                                uint8_t desc, void *dst_data, int32_t dst_dtype,
                                                uint64_t *dst_valid, uint32_t *d_any_null) {
    constexpr uint64_t kValMask = (kValShift == 16u) ? 0xFFFFULL : 0xFFFFFFFFULL;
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
                const uint32_t idx = ComputeQuantileDiscIndex(n, q, desc);
                const uint64_t k = static_cast<uint64_t>(d_sorted[start + idx]) & kValMask;
                WriteDecodedValueConverted(dst_data, dst_dtype, g, src_dtype, k);
                vf = 1u;
            } else {
                uint32_t lo_i = 0u, hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, q, desc, lo_i, hi_i, frac);
                const uint64_t k_lo = static_cast<uint64_t>(d_sorted[start + lo_i]) & kValMask;
                const uint64_t k_hi = static_cast<uint64_t>(d_sorted[start + hi_i]) & kValMask;
                WriteQuantileCont64(dst_data, dst_dtype, g, src_dtype, k_lo, k_hi, frac);
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

template <typename PackedT, uint32_t kValShift>
inline int32_t TryEvalGroupedQuantilesPackedSort(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker,
    bool &handled_out) {
    handled_out = false;
    if (num_rows == 0ULL || num_rows > 0xFFFFFFFFULL || out_groups <= 64ULL) return TENZZA_AGG_OK;
    const unsigned int end_bit = std::min<unsigned int>(
        static_cast<unsigned int>(sizeof(PackedT) * 8u),
        kValShift + static_cast<unsigned int>(QuantileBitsForCount(out_groups)));

    size_t rtmp_est = 0u;
    if (HipFail(QuantileRadixSortKeysBits<PackedT>(
            nullptr, rtmp_est, static_cast<const PackedT *>(nullptr),
            static_cast<PackedT *>(nullptr), static_cast<size_t>(num_rows), end_bit, nullptr))) {
        return TENZZA_AGG_OK;
    }
    const uint64_t need_bytes = static_cast<uint64_t>(num_rows) * sizeof(PackedT) * 2ULL +
                                static_cast<uint64_t>(rtmp_est) +
                                out_groups * 2ULL * sizeof(uint32_t) + (16ULL << 20);
    int32_t cur_dev = 0;
    (void)hipGetDevice(&cur_dev);
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
    size_t free_b = 0u, total_b = 0u;
    uint64_t soft_cap = (prof.total_vram_bytes > 0ULL) ? (prof.total_vram_bytes / 2ULL) : (2ULL << 30);
    if (!HipFail(hipMemGetInfo(&free_b, &total_b))) {
        const uint64_t eff_free =
            static_cast<uint64_t>(free_b) + tenzza_pool_idle_bytes(cur_dev);
        if (eff_free > 0ULL) {
            const uint64_t min_res = std::min<uint64_t>(prof.ScratchReserveBytes(), 512ULL << 20);
            soft_cap = (eff_free > min_res) ? (eff_free - min_res) : 0ULL;
        }
    }
    if (need_bytes > soft_cap || (tracker.budget_bytes > 0ULL && !tracker.CanReserve(need_bytes))) {
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_in(stream), d_cnt(stream), d_out(stream), d_rtmp(stream), d_grp_start(stream),
        d_grp_end(stream), d_any_nulls(stream);
    StreamSyncGuard sync_guard;
    if (!d_in.Alloc(static_cast<size_t>(num_rows) * sizeof(PackedT), &tracker) ||
        !d_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }
    sync_guard.Arm(stream);

    if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    ExtPackCompositeQuantileKeysKernel<PackedT, kValShift><<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, agg_filter, d_row_gids, num_rows, static_cast<uint32_t>(out_groups),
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
        handled_out = true;
        return TENZZA_AGG_OK;
    }

    size_t rtmp_bytes = 0u;
    if (HipFail(QuantileRadixSortKeysBits<PackedT>(
            nullptr, rtmp_bytes, d_in.As<PackedT>(), static_cast<PackedT *>(nullptr),
            static_cast<size_t>(vcnt), end_bit, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const size_t g = static_cast<size_t>(out_groups);
    if (!d_out.Alloc(static_cast<size_t>(vcnt) * sizeof(PackedT), &tracker) ||
        !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, rtmp_bytes), &tracker) ||
        !d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_end.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }
    size_t run_rtmp = d_rtmp.bytes;
    if (HipFail(QuantileRadixSortKeysBits<PackedT>(d_rtmp.ptr, run_rtmp, d_in.As<PackedT>(),
                                                   d_out.As<PackedT>(), static_cast<size_t>(vcnt),
                                                   end_bit, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipMemsetAsync(d_grp_start.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_grp_end.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(vcnt));
    ExtFindPackedGroupRangesKernel<PackedT, kValShift><<<fgrid, kBlockThreads, 0, stream>>>(
        d_out.As<PackedT>(), vcnt, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantilePackedKernel<PackedT, kValShift><<<ggrid, kBlockThreads, 0, stream>>>(
            d_out.As<PackedT>(), d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), out_groups,
            ad.val_col.dtype, is_cont, es.quantile_q, es.quantile_desc, dst.d_data, dst.dtype,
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

// ---------------------------------------------------------------------------
// Grouped (G > 1) 1-Pass Counting-Scatter + SMEM Bitonic / Async Radix Driver
// ---------------------------------------------------------------------------

template <typename KeyT, uint32_t kSmemLimit>
inline int32_t EvalGroupedNumericQuantilesCountingScatter(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker) {
    if (d_row_gids != nullptr && out_groups > 64ULL && num_rows > 0ULL &&
        num_rows <= 0xFFFFFFFFULL) {
        const int32_t vdt = ad.val_col.dtype;
        const bool fits_u16 = (vdt == TENZZA_DTYPE_BOOL || vdt == TENZZA_DTYPE_I8 || vdt == TENZZA_DTYPE_U8 ||
                               vdt == TENZZA_DTYPE_I16 || vdt == TENZZA_DTYPE_U16);
        bool packed_handled = false;
        int32_t prc = TENZZA_AGG_OK;
        if (fits_u16 && out_groups <= 65536ULL) {
            prc = TryEvalGroupedQuantilesPackedSort<uint32_t, 16u>(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids, num_rows,
                out_groups, destinations, finished, tracker, packed_handled);
        } else if (Is32BitOrNarrowerDType(vdt) && out_groups <= 0xFFFFFFULL) {
            prc = TryEvalGroupedQuantilesPackedSort<uint64_t, 32u>(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids, num_rows,
                out_groups, destinations, finished, tracker, packed_handled);
        }
        if (prc != TENZZA_AGG_OK || packed_handled) return prc;
    }

    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    const size_t g = static_cast<size_t>(out_groups);

    size_t scan_tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tmp_bytes,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), g, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    DeviceBuf d_grp_cnt(stream), d_grp_start(stream), d_grp_cursor(stream), d_scan_tmp(stream),
        d_stats(stream), d_keys(stream), d_any_nulls(stream);
    if (!d_grp_cnt.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_cursor.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp_bytes), &tracker) ||
        !d_stats.Alloc(sizeof(QuantileGroupStats), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);

    if (HipFail(hipMemsetAsync(d_grp_cnt.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_stats.ptr, 0, sizeof(QuantileGroupStats), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Pass 1: Count valid rows per gid with SMEM combiner.
    ExtQuantileCountByGidKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, agg_filter, d_row_gids, num_rows, out_groups, d_grp_cnt.As<uint32_t>());
    size_t run_scan_tmp = d_scan_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, run_scan_tmp, d_grp_cnt.As<uint32_t>(),
                                            d_grp_start.As<uint32_t>(), g, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    ExtQuantileGroupStatsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        d_grp_cnt.As<uint32_t>(), d_grp_start.As<uint32_t>(), out_groups, kSmemLimit,
        d_grp_cursor.As<uint32_t>(), d_stats.As<QuantileGroupStats>());

    QuantileGroupStats stats{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_stats.ptr, sizeof(stats), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&stats, h_meta, sizeof(stats));
    d_scan_tmp.Reset();

    if (stats.total_vcnt == 0u) {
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

    // Pass 3: 1-pass scatter into contiguous per-group slices d_keys[0..total_vcnt-1].
    if (!d_keys.Alloc(static_cast<size_t>(stats.total_vcnt) * sizeof(KeyT), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (out_groups <= static_cast<uint64_t>(kQuantileGroupCombSlots)) {
        ExtQuantileScatterSmallGKernel<KeyT><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, static_cast<uint32_t>(out_groups),
            d_grp_cursor.As<uint32_t>(), d_keys.As<KeyT>());
    } else {
        ExtQuantileScatterGeneralKernel<KeyT><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, out_groups, d_grp_cursor.As<uint32_t>(),
            d_keys.As<KeyT>());
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    d_grp_cursor.Reset();

    // Pass 4A: Sort all groups with len <= kSmemLimit in-place via SMEM bitonic sort.
    if (stats.num_large_groups < out_groups) {
        const uint32_t bgrid =
            static_cast<uint32_t>(std::min<uint64_t>(kMaxGridBlocks, out_groups));
        ExtQuantileBitonicSortGroupsKernel<KeyT, kSmemLimit>
            <<<bgrid, kBlockThreads, 0, stream>>>(
                d_keys.As<KeyT>(), d_grp_start.As<uint32_t>(), d_grp_cnt.As<uint32_t>(),
                out_groups);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Pass 4B: Sort any large groups (len > kSmemLimit).
    if (stats.num_large_groups > 0u) {
        if (stats.num_large_groups <= kQuantileMaxAsyncLargeGroups) {
            // Async per-group RadixSortKeys using ONE reusable slice buffer (zero host syncs between groups!).
            DeviceBuf d_large_desc(stream), d_large_cnt(stream);
            if (!d_large_desc.Alloc(
                    static_cast<size_t>(stats.num_large_groups) * sizeof(LargeGroupDesc),
                    &tracker) ||
                !d_large_cnt.Alloc(sizeof(uint32_t), &tracker) ||
                HipFail(hipMemsetAsync(d_large_cnt.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            ExtCollectLargeGroupsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                d_grp_start.As<uint32_t>(), d_grp_cnt.As<uint32_t>(), out_groups, kSmemLimit,
                d_large_desc.As<LargeGroupDesc>(), stats.num_large_groups,
                d_large_cnt.As<uint32_t>());
            std::vector<LargeGroupDesc> h_large(stats.num_large_groups);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_large.data(), d_large_desc.ptr,
                                       h_large.size() * sizeof(LargeGroupDesc),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            d_large_desc.Reset();
            d_large_cnt.Reset();

            size_t rtmp_bytes = 0u;
            if (HipFail(tenzza::runtime::prim::RadixSortKeys(
                    nullptr, rtmp_bytes, static_cast<const KeyT *>(nullptr),
                    static_cast<KeyT *>(nullptr), stats.max_grp_cnt, false, nullptr))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            DeviceBuf d_slice_out(stream), d_rtmp(stream);
            if (!d_slice_out.Alloc(static_cast<size_t>(stats.max_grp_cnt) * sizeof(KeyT),
                                   &tracker) ||
                !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, rtmp_bytes), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            for (const auto &lg : h_large) {
                size_t run_rtmp = d_rtmp.bytes;
                KeyT *slice_ptr = d_keys.As<KeyT>() + lg.start;
                if (HipFail(tenzza::runtime::prim::RadixSortKeys(d_rtmp.ptr, run_rtmp, slice_ptr,
                                                         d_slice_out.As<KeyT>(), lg.len, false,
                                                         stream)) ||
                    HipFail(hipMemcpyAsync(slice_ptr, d_slice_out.ptr,
                                           static_cast<size_t>(lg.len) * sizeof(KeyT),
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        } else {
            // Many large groups (> 512): sort ONLY large-group rows via RadixSortPairs + narrow gid pass.
            const size_t lr = static_cast<size_t>(stats.large_rows);
            const unsigned int gid_end_bit =
                static_cast<unsigned int>(QuantileBitsForCount(out_groups));
            size_t t1 = 0u;
            size_t t2 = 0u;
            if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                    nullptr, t1, static_cast<const KeyT *>(nullptr), static_cast<KeyT *>(nullptr),
                    static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), lr,
                    false, nullptr)) ||
                HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                    nullptr, t2, static_cast<const uint32_t *>(nullptr),
                    static_cast<uint32_t *>(nullptr), static_cast<const KeyT *>(nullptr),
                    static_cast<KeyT *>(nullptr), lr, false, gid_end_bit, nullptr))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            DeviceBuf d_lg_gids_a(stream), d_lg_gids_b(stream), d_lg_keys_a(stream),
                d_lg_keys_b(stream), d_rtmp(stream), d_cur(stream), d_lbase(stream);
            if (!d_lg_gids_a.Alloc(lr * sizeof(uint32_t), &tracker) ||
                !d_lg_gids_b.Alloc(lr * sizeof(uint32_t), &tracker) ||
                !d_lg_keys_a.Alloc(lr * sizeof(KeyT), &tracker) ||
                !d_lg_keys_b.Alloc(lr * sizeof(KeyT), &tracker) ||
                !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker) ||
                !d_cur.Alloc(sizeof(uint32_t), &tracker) ||
                !d_lbase.Alloc(g * sizeof(uint32_t), &tracker) ||
                HipFail(hipMemsetAsync(d_cur.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            const uint32_t bgrid =
                static_cast<uint32_t>(std::min<uint64_t>(kMaxGridBlocks, out_groups));
            ExtPackLargeGroupRowsKernel<KeyT><<<bgrid, kBlockThreads, 0, stream>>>(
                d_keys.As<KeyT>(), d_grp_start.As<uint32_t>(), d_grp_cnt.As<uint32_t>(), out_groups,
                kSmemLimit, d_lg_gids_a.As<uint32_t>(), d_lg_keys_a.As<KeyT>(),
                d_cur.As<uint32_t>());
            size_t s1 = d_rtmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::RadixSortPairs(
                    d_rtmp.ptr, s1, d_lg_keys_a.As<KeyT>(), d_lg_keys_b.As<KeyT>(),
                    d_lg_gids_a.As<uint32_t>(), d_lg_gids_b.As<uint32_t>(), lr, false, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            size_t s2 = d_rtmp.bytes;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                    d_rtmp.ptr, s2, d_lg_gids_b.As<uint32_t>(), d_lg_gids_a.As<uint32_t>(),
                    d_lg_keys_b.As<KeyT>(), d_lg_keys_a.As<KeyT>(), lr, false, gid_end_bit,
                    stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t lgrid = std::max<uint32_t>(1u, GridBlocksFor(lr));
            ExtFindLargeGroupBaseKernel<<<lgrid, kBlockThreads, 0, stream>>>(
                d_lg_gids_a.As<uint32_t>(), stats.large_rows, d_lbase.As<uint32_t>());
            ExtScatterSortedLargeRowsKernel<KeyT><<<lgrid, kBlockThreads, 0, stream>>>(
                d_lg_gids_a.As<uint32_t>(), d_lg_keys_a.As<KeyT>(), stats.large_rows,
                d_grp_start.As<uint32_t>(), d_lbase.As<uint32_t>(), d_keys.As<KeyT>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    // Pass 5: Finalize ALL Q quantiles sharing this input with ONE batched null readback!
    if (!d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantileGroupedKernel<KeyT><<<ggrid, kBlockThreads, 0, stream>>>(
            d_keys.As<KeyT>(), d_grp_start.As<uint32_t>(), d_grp_cnt.As<uint32_t>(), out_groups,
            ad.val_col.dtype, is_cont, es.quantile_q, es.quantile_desc, dst.d_data, dst.dtype,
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
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg

#include "ops/agg/grouped_agg_quantile_hist.hpp"
#include "ops/agg/grouped_agg_quantile_float.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Unified Multi-Quantile Batch Entrypoint (Numeric Fixed, I128, VARCHAR)
// ---------------------------------------------------------------------------

inline bool SameQuantileInputCol(const GaggDeviceCol &a, const GaggDeviceCol &b) {
    if (a.dtype != b.dtype || a.row_count != b.row_count || a.has_nulls != b.has_nulls ||
        a.valid_is_u8 != b.valid_is_u8 || a.valid_bits != b.valid_bits ||
        a.valid_u8 != b.valid_u8 || a.val_transform != b.val_transform) {
        return false;
    }
    if (a.dtype == TENZZA_DTYPE_VARCHAR) {
        return a.is_flex_varchar == b.is_flex_varchar && a.data == b.data &&
               a.offsets == b.offsets && a.d_flex == b.d_flex;
    }
    return SameResolvedFixedColumn(a, b);
}

inline int32_t EvalQuantileBatch(hipStream_t stream, uint8_t *h_meta, const GaggAggSet &aggs,
                                 const TenzzaAggExtSpec *ext_specs, uint32_t first,
                                 const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                 uint64_t out_groups, TenzzaColumnView *destinations,
                                 bool *finished, ScratchBudgetTracker &tracker) {
    const GaggAggDesc &ad = aggs.aggs[first];
    const bool is_varchar = (ad.val_col.dtype == TENZZA_DTYPE_VARCHAR);
    const bool is_i128 = (ad.val_col.dtype == TENZZA_DTYPE_I128);
    const bool is_float =
        (ad.val_col.dtype == TENZZA_DTYPE_F32 || ad.val_col.dtype == TENZZA_DTYPE_F64);

    uint32_t q_indices[TENZZA_AGG_MAX_AGGS]{};
    uint32_t q_count = 0u;
    for (uint32_t j = first; j < aggs.num_aggs; ++j) {
        if (j != first) {
            if (finished[j]) continue;
            const GaggAggDesc &other = aggs.aggs[j];
            if (other.agg_op != TENZZA_AGG_OP_QUANTILE_CONT &&
                other.agg_op != TENZZA_AGG_OP_QUANTILE_DISC) {
                continue;
            }
            if (ad.has_filter != other.has_filter || ad.filter_bits != other.filter_bits ||
                !SameQuantileInputCol(ad.val_col, other.val_col)) {
                continue;
            }
            if (is_float && ext_specs[first].quantile_desc != ext_specs[j].quantile_desc) {
                continue;
            }
        }
        if (!is_varchar && !destinations[j].d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        q_indices[q_count++] = j;
    }

    if (num_rows == 0ULL) {
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    if (is_float) {
        return EvalFloatQuantileBatch(stream, h_meta, ad, ext_specs, q_indices, q_count, aggs,
                                      d_row_gids_or_null, num_rows, out_groups, destinations,
                                      finished, tracker);
    }

    // Fast paths for numeric fixed <= 64-bit integer/bool columns (I8..I64, U8..U64, BOOL).
    if (!is_i128 && !is_varchar) {
        if (out_groups == 1ULL) {
            return EvalUngroupedNumericQuantilesHistSelect(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids_or_null,
                num_rows, destinations, finished, tracker);
        }
        if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
        if (out_groups >= 2ULL && out_groups <= static_cast<uint64_t>(kGroupedQHistMaxGroups)) {
            const int32_t hrc =
                Is32BitOrNarrowerDType(ad.val_col.dtype)
                    ? EvalGroupedSmallGNumericQuantilesHistSelect<uint32_t>(
                          stream, h_meta, ad, ext_specs, q_indices, q_count, aggs,
                          d_row_gids_or_null, num_rows, out_groups, destinations, finished, tracker)
                    : EvalGroupedSmallGNumericQuantilesHistSelect<uint64_t>(
                          stream, h_meta, ad, ext_specs, q_indices, q_count, aggs,
                          d_row_gids_or_null, num_rows, out_groups, destinations, finished, tracker);
            if (hrc != kQuantileHistFallback) return hrc;
        }
        if (Is32BitOrNarrowerDType(ad.val_col.dtype)) {
            return EvalGroupedNumericQuantilesCountingScatter<uint32_t, kQuantileSmemLimitU32>(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids_or_null,
                num_rows, out_groups, destinations, finished, tracker);
        }
        if (out_groups > 64ULL && out_groups <= 65535ULL) {
            bool d64_handled = false;
            const int32_t drc = TryEvalGroupedQuantilesDirect64Sort(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids_or_null,
                num_rows, out_groups, destinations, finished, tracker, d64_handled);
            if (drc != TENZZA_AGG_OK || d64_handled) return drc;
        }
        return EvalGroupedNumericQuantilesCountingScatter<uint64_t, kQuantileSmemLimitU64>(
            stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids_or_null, num_rows,
            out_groups, destinations, finished, tracker);
    }

    // Shared compaction + sort path for I128 and VARCHAR quantiles (shares 1 sort across all Q!).
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    DeviceBuf d_cnt_dev(stream), d_in_gids(stream), d_in_rows(stream);
    if (!d_cnt_dev.Alloc(sizeof(uint32_t), &tracker) ||
        !d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_in_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_cnt_dev.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    ExtCompactValidRowsIdKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, aggs.global_filter, ad.has_filter ? ad.filter_bits : nullptr,
        d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(),
        d_cnt_dev.As<uint32_t>());
    uint32_t vcnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    if (vcnt == 0u) {
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_sorted_gids(stream), d_sorted_rows(stream);
    const int32_t src =
        is_i128
            ? SortRowsByGidAndI128(stream, ad.val_col, vcnt, out_groups, d_in_gids.As<uint32_t>(),
                                   d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows, tracker)
            : SortRowsByGidAndVarchar(stream, ad.val_col, vcnt, d_in_gids.As<uint32_t>(),
                                      d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows,
                                      tracker);
    if (src != TENZZA_AGG_OK) return src;
    d_in_gids.Reset();
    d_in_rows.Reset();

    DeviceBuf d_grp_start(stream), d_grp_end(stream);
    if (out_groups > 1ULL) {
        if (!d_grp_start.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
            !d_grp_end.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
            HipFail(hipMemsetAsync(d_grp_start.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_grp_end.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtFindGroupRangesKernel<<<std::max<uint32_t>(1u, GridBlocksFor(vcnt)), kBlockThreads, 0,
                                   stream>>>(
            d_sorted_gids.As<uint32_t>(), vcnt, d_grp_start.As<uint32_t>(),
            d_grp_end.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    const uint32_t *d_gs = (out_groups > 1ULL) ? d_grp_start.As<uint32_t>() : nullptr;
    const uint32_t *d_ge = (out_groups > 1ULL) ? d_grp_end.As<uint32_t>() : nullptr;

    if (is_varchar) {
        DeviceBuf d_pick_rows(stream);
        if (!d_pick_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const auto &es = ext_specs[orig];
            ExtSelectQuantileVarcharRowKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                d_sorted_rows.As<uint32_t>(), d_gs, d_ge, vcnt, out_groups, es.quantile_q,
                es.quantile_desc, d_pick_rows.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            const int32_t grc = GatherSingleColumnByRowIds(
                stream, h_meta, ad.val_col, d_pick_rows.As<uint32_t>(), out_groups,
                &destinations[orig], tracker);
            if (grc != TENZZA_AGG_OK) return grc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_any_nulls(stream);
    if (!d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantile128Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_sorted_rows.As<uint32_t>(), d_gs, d_ge, vcnt, out_groups, is_cont,
            es.quantile_q, es.quantile_desc, dst.d_data, dst.dtype, dst.d_valid_bits,
            d_any_nulls.As<uint32_t>() + qi);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = out_groups;
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
