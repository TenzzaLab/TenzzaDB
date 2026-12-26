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

// Sorts (d_in_gids, d_in_keys) into (d_sorted_gids_out, d_sorted_keys_out) by double-buffering
// directly against the caller-owned dead input scratch buffers (saving ~2.2 GiB at 100M rows).
inline int32_t SortPairsByGidAndKey64(hipStream_t stream, uint32_t vcnt, uint64_t out_groups,
                                      uint32_t *d_in_gids, uint64_t *d_in_keys,
                                      DeviceBuf &d_sorted_gids_out, DeviceBuf &d_sorted_keys_out,
                                      ScratchBudgetTracker &tracker) {
    const size_t vn = static_cast<size_t>(vcnt);
    if (out_groups <= 1ULL) {
        size_t tmp_bytes = 0u;
        int ksel = 0;
        if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
                nullptr, tmp_bytes, static_cast<uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), ksel, vn, false, 0u, 64u, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp(stream);
        if (!d_sorted_keys_out.Alloc(vn * sizeof(uint64_t), &tracker, stream) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_bytes), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        size_t run_tmp = d_tmp.bytes;
        if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
                d_tmp.ptr, run_tmp, d_in_keys, d_sorted_keys_out.As<uint64_t>(), ksel, vn, false,
                0u, 64u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (vn > 0u && ksel == 0 &&
            HipFail(hipMemcpyAsync(d_sorted_keys_out.ptr, d_in_keys, vn * sizeof(uint64_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (!SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        d_tmp.MarkSynced();
        d_sorted_keys_out.MarkSynced();
        return TENZZA_AGG_OK;
    }

    const unsigned int gid_end_bit = static_cast<unsigned int>(QuantileBitsForCount(out_groups));
    size_t t1 = 0u;
    size_t t2 = 0u;
    int ksel1 = 0, vsel1 = 0, ksel2 = 0, vsel2 = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            nullptr, t1, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ksel1, vsel1, vn,
            false, 0u, 64u, nullptr)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            nullptr, t2, static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr), ksel2, vsel2, vn,
            false, 0u, gid_end_bit, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_tmp(stream);
    if (!d_sorted_gids_out.Alloc(vn * sizeof(uint32_t), &tracker, stream) ||
        !d_sorted_keys_out.Alloc(vn * sizeof(uint64_t), &tracker, stream) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    size_t s1 = d_tmp.bytes;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            d_tmp.ptr, s1, d_in_keys, d_sorted_keys_out.As<uint64_t>(), d_in_gids,
            d_sorted_gids_out.As<uint32_t>(), ksel1, vsel1, vn, false, 0u, 64u, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    ksel2 = vsel1;
    vsel2 = ksel1;
    size_t s2 = d_tmp.bytes;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            d_tmp.ptr, s2, d_in_gids, d_sorted_gids_out.As<uint32_t>(), d_in_keys,
            d_sorted_keys_out.As<uint64_t>(), ksel2, vsel2, vn, false, 0u, gid_end_bit,
            stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (vn > 0u && ksel2 == 0 &&
        HipFail(hipMemcpyAsync(d_sorted_gids_out.ptr, d_in_gids, vn * sizeof(uint32_t),
                               hipMemcpyDeviceToDevice, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (vn > 0u && vsel2 == 0 &&
        HipFail(hipMemcpyAsync(d_sorted_keys_out.ptr, d_in_keys, vn * sizeof(uint64_t),
                               hipMemcpyDeviceToDevice, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (!SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    d_tmp.MarkSynced();
    d_sorted_gids_out.MarkSynced();
    d_sorted_keys_out.MarkSynced();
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
    int ksel_q = 0, vsel_q = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            nullptr, t64, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ksel_q, vsel_q,
            vn, false, 0u, 64u, nullptr)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            nullptr, t32, static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ksel_q, vsel_q,
            vn, false, 0u, gid_end_bit, nullptr))) {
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
    int ksel1 = 0, isel = 0;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            d_tmp.ptr, s1, d_k64_a.As<uint64_t>(), d_k64_b.As<uint64_t>(),
            d_idx_a.As<uint32_t>(), d_idx_b.As<uint32_t>(), ksel1, isel, vn, false, 0u, 64u,
            stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t *d_idx_cur = isel ? d_idx_b.As<uint32_t>() : d_idx_a.As<uint32_t>();
    ExtExtractI128HiOrdKernel<<<grid, kBlockThreads, 0, stream>>>(
        val_col, d_in_rows, d_idx_cur, vcnt, d_k64_a.As<uint64_t>());
    size_t s2 = d_tmp.bytes;
    int ksel2 = 0;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            d_tmp.ptr, s2, d_k64_a.As<uint64_t>(), d_k64_b.As<uint64_t>(),
            d_idx_a.As<uint32_t>(), d_idx_b.As<uint32_t>(), ksel2, isel, vn, false, 0u, 64u,
            stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    d_idx_cur = isel ? d_idx_b.As<uint32_t>() : d_idx_a.As<uint32_t>();

    const uint32_t *d_final_idx = d_idx_cur;
    DeviceBuf d_gid_in(stream);
    int gsel = 1;
    if (out_groups > 1ULL) {
        if (!d_gid_in.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_sorted_gids_out.Alloc(vn * sizeof(uint32_t), &tracker, stream)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtGatherU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_in_gids, d_idx_cur, vcnt, d_gid_in.As<uint32_t>());
        size_t s3 = d_tmp.bytes;
        gsel = 0;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
                d_tmp.ptr, s3, d_gid_in.As<uint32_t>(), d_sorted_gids_out.As<uint32_t>(),
                d_idx_a.As<uint32_t>(), d_idx_b.As<uint32_t>(), gsel, isel, vn, false, 0u,
                gid_end_bit, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        d_final_idx = isel ? d_idx_b.As<uint32_t>() : d_idx_a.As<uint32_t>();
    }

    if (!d_sorted_rows_out.Alloc(vn * sizeof(uint32_t), &tracker, stream)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    ExtGatherU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_in_rows, d_final_idx, vcnt, d_sorted_rows_out.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    d_k64_a.MarkSynced();
    d_k64_b.MarkSynced();
    d_idx_a.MarkSynced();
    d_idx_b.MarkSynced();
    d_tmp.MarkSynced();
    d_gid_in.MarkSynced();
    d_sorted_gids_out.MarkSynced();
    d_sorted_rows_out.MarkSynced();
    if (out_groups > 1ULL && gsel == 0) std::swap(d_sorted_gids_out, d_gid_in);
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

} // namespace
} // namespace tenzza::agg

#include "ops/agg/grouped_agg_mode_mad.hpp"
