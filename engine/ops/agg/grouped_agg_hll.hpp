// SPDX-License-Identifier: Apache-2.0
// Pure native GPU HyperLogLog (APPROX_COUNT_DISTINCT), PRODUCT, and ENTROPY
// grouped & ungrouped aggregation kernels with bit-exact DuckDB 1.3.0 parity.
// Portable across NVIDIA CUDA (CUB) and AMD ROCm HIP (rocPRIM), wave32/wave64 safe.
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/grouped_agg_bivariate.hpp"
#include "ops/agg/grouped_agg_quantile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Bit-Exact DuckDB 1.3.0 MurmurHash64 & Type Hashing
// (third_party/duckdb/src/include/duckdb/common/types/hash.hpp,
//  third_party/duckdb/src/common/types/hash.cpp,
//  third_party/duckdb/src/common/vector_operations/vector_hash.cpp)
// ---------------------------------------------------------------------------

constexpr uint32_t kDuckDbHllP = 6u;
constexpr uint32_t kDuckDbHllQ = 64u - kDuckDbHllP; // 58
constexpr uint32_t kDuckDbHllM = 1u << kDuckDbHllP; // 64
constexpr uint32_t kDuckDbHllPackedWords = kDuckDbHllM / 4u; // 16 uint32_t words
constexpr double kDuckDbHllAlpha = 0.721347520444481703680;  // 1 / (2 log(2))
constexpr uint32_t kHllSmemMaxGroups = 64u;

__device__ __forceinline__ uint64_t DuckDbMurmurHash64(uint64_t x) {
    x ^= x >> 32u;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32u;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32u;
    return x;
}

__device__ __forceinline__ uint64_t DuckDbHashBytes(const uint8_t *ptr, uint32_t len) {
    uint64_t h = 0xe17a1465ULL ^ (static_cast<uint64_t>(len) * 0xc6a4a7935bd1e995ULL);
    const uint32_t rem = len & 7u;
    const uint32_t full = len - rem;
    for (uint32_t off = 0u; off < full; off += 8u) {
        const uint64_t w =
            static_cast<uint64_t>(ptr[off]) |
            (static_cast<uint64_t>(ptr[off + 1u]) << 8u) |
            (static_cast<uint64_t>(ptr[off + 2u]) << 16u) |
            (static_cast<uint64_t>(ptr[off + 3u]) << 24u) |
            (static_cast<uint64_t>(ptr[off + 4u]) << 32u) |
            (static_cast<uint64_t>(ptr[off + 5u]) << 40u) |
            (static_cast<uint64_t>(ptr[off + 6u]) << 48u) |
            (static_cast<uint64_t>(ptr[off + 7u]) << 56u);
        h ^= w;
        h *= 0xd6e8feb86659fd93ULL;
    }
    if (rem != 0u) {
        uint64_t hr = 0ULL;
        for (uint32_t j = 0u; j < rem; ++j) {
            hr |= static_cast<uint64_t>(ptr[full + j]) << (j * 8u);
        }
        h ^= hr;
        h *= 0xd6e8feb86659fd93ULL;
    }
    return DuckDbMurmurHash64(h);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __noinline__ uint64_t DuckDbHashFsstSpan(const uint8_t *cbytes, uint32_t clen,
                                                    const uint64_t *sym, const uint8_t *slen,
                                                    uint32_t decoded_len) {
    uint64_t h = 0xe17a1465ULL ^ (static_cast<uint64_t>(decoded_len) * 0xc6a4a7935bd1e995ULL);
    uint64_t word = 0ULL;
    uint32_t wpos = 0u;
    auto push_byte = [&](uint8_t b) {
        word |= static_cast<uint64_t>(b) << (wpos * 8u);
        ++wpos;
        if (wpos == 8u) {
            h ^= word;
            h *= 0xd6e8feb86659fd93ULL;
            word = 0ULL;
            wpos = 0u;
        }
    };
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) push_byte(cbytes[i + 1u]);
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t sw = sym[c];
            for (uint32_t k = 0u; k < L; ++k) {
                push_byte(static_cast<uint8_t>(sw & 0xFFULL));
                sw >>= 8u;
            }
            i += 1u;
        }
    }
    if (wpos != 0u) {
        h ^= word;
        h *= 0xd6e8feb86659fd93ULL;
    }
    return DuckDbMurmurHash64(h);
}

__device__ __forceinline__ bool DuckDbHashColRowDev(const GaggDeviceCol &col, uint64_t row,
                                                    uint64_t &hash_out) {
    if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        if (col.is_flex_varchar != 0u) {
            if (col.d_flex == nullptr) return false;
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp = ReadGaggFlexStrRowDev(*col.d_flex, row, sym, slen);
            if (sp.is_null != 0u) return false;
            if (sp.is_fsst != 0u) {
                const uint32_t dec_len = tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen);
                hash_out = DuckDbHashFsstSpan(sp.ptr, sp.len, sym, slen, dec_len);
            } else {
                hash_out = DuckDbHashBytes(sp.ptr, sp.len);
            }
            return true;
        }
        if (!ColRowValidFixed(col, row)) return false;
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        GetVarcharSpan(col, row, ptr, len);
        hash_out = DuckDbHashBytes(ptr, len);
        return true;
    }

    if (!ColRowValidFixed(col, row)) return false;
    switch (col.dtype) {
    case TENZZA_DTYPE_BOOL: {
        const int8_t b = (ReadFixedTyped<uint8_t>(col, row) != 0u) ? 1 : 0;
        hash_out = DuckDbMurmurHash64(
            static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(b))));
        return true;
    }
    case TENZZA_DTYPE_I8: {
        const int8_t v = ReadFixedTyped<int8_t>(col, row);
        hash_out = DuckDbMurmurHash64(
            static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(v))));
        return true;
    }
    case TENZZA_DTYPE_I16: {
        const int16_t v = ReadFixedTyped<int16_t>(col, row);
        hash_out = DuckDbMurmurHash64(
            static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(v))));
        return true;
    }
    case TENZZA_DTYPE_I32: {
        const int32_t v = ReadFixedTyped<int32_t>(col, row);
        hash_out = DuckDbMurmurHash64(static_cast<uint64_t>(static_cast<uint32_t>(v)));
        return true;
    }
    case TENZZA_DTYPE_I64: {
        const int64_t v = ReadFixedTyped<int64_t>(col, row);
        hash_out = DuckDbMurmurHash64(static_cast<uint64_t>(v));
        return true;
    }
    case TENZZA_DTYPE_U8: {
        const uint8_t v = ReadFixedTyped<uint8_t>(col, row);
        hash_out = DuckDbMurmurHash64(static_cast<uint64_t>(v));
        return true;
    }
    case TENZZA_DTYPE_U16: {
        const uint16_t v = ReadFixedTyped<uint16_t>(col, row);
        hash_out = DuckDbMurmurHash64(static_cast<uint64_t>(v));
        return true;
    }
    case TENZZA_DTYPE_U32: {
        const uint32_t v = ReadFixedTyped<uint32_t>(col, row);
        hash_out = DuckDbMurmurHash64(static_cast<uint64_t>(v));
        return true;
    }
    case TENZZA_DTYPE_U64: {
        const uint64_t v = ReadFixedTyped<uint64_t>(col, row);
        hash_out = DuckDbMurmurHash64(v);
        return true;
    }
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = ReadFixedTyped<TenzzaI128>(col, row);
        hash_out = DuckDbMurmurHash64(v.lo) ^ DuckDbMurmurHash64(static_cast<uint64_t>(v.hi));
        return true;
    }
    case TENZZA_DTYPE_F32: {
        const float v = ReadFixedTyped<float>(col, row);
        uint32_t bits = 0u;
        if (v == 0.0f) {
            bits = 0u;
        } else if (isnan(v)) {
            bits = 0x7FC00000u;
        } else {
            bits = tenzza::runtime::semantics::FloatToBits(v);
        }
        hash_out = DuckDbMurmurHash64(static_cast<uint64_t>(bits));
        return true;
    }
    case TENZZA_DTYPE_F64: {
        const double v = ReadFixedTyped<double>(col, row);
        uint64_t bits = 0ULL;
        if (v == 0.0) {
            bits = 0ULL;
        } else if (isnan(v)) {
            bits = 0x7FF8000000000000ULL;
        } else {
            bits = tenzza::runtime::semantics::DoubleToBits(v);
        }
        hash_out = DuckDbMurmurHash64(bits);
        return true;
    }
    default:
        return false;
    }
}

__device__ __forceinline__ void DuckDbHllExtractReg(uint64_t h, uint32_t &reg_idx_out,
                                                    uint32_t &z_out) {
    reg_idx_out = static_cast<uint32_t>(h & (kDuckDbHllM - 1u));
    const uint64_t shifted = (h >> kDuckDbHllP) | (1ULL << kDuckDbHllQ);
    z_out = static_cast<uint32_t>(__ffsll(static_cast<long long>(shifted)));
}

__device__ __forceinline__ void HllAtomicMaxPackedGlobal(uint32_t *words, uint32_t reg_idx,
                                                         uint32_t z) {
    const uint32_t word_idx = reg_idx >> 2u;
    const uint32_t shift = (reg_idx & 3u) * 8u;
    const uint32_t mask = 0xFFu << shift;
    uint32_t *addr = &words[word_idx];
    uint32_t cur = AtomicLoadU32(addr);
    while (((cur >> shift) & 0xFFu) < z) {
        const uint32_t desired = (cur & ~mask) | (z << shift);
        const uint32_t prev = atomicCAS(addr, cur, desired);
        if (prev == cur) break;
        cur = prev;
    }
}

// Exact DuckDB 1.3.0 Ertl HLLSigma / HLLTau / EstimateCardinality
// (third_party/duckdb/src/common/types/hyperloglog.cpp:38-83).
__device__ __forceinline__ double DuckDbHllSigma(double x) {
    if (x == 1.0) {
        return tenzza::runtime::semantics::BitsToDouble(0x7FF0000000000000ULL);
    }
    double z_prime = 0.0;
    double y = 1.0;
    double z = x;
    do {
        x *= x;
        z_prime = z;
        const volatile double prod = x * y;
        z += prod;
        y += y;
    } while (z_prime != z);
    return z;
}

__device__ __forceinline__ double DuckDbHllTau(double x) {
    if (x == 0.0 || x == 1.0) {
        return 0.0;
    }
    double z_prime = 0.0;
    double y = 1.0;
    double z = 1.0 - x;
    do {
        x = sqrt(x);
        z_prime = z;
        y *= 0.5;
        const double d = 1.0 - x;
        const volatile double dsq = d * d;
        const volatile double prod = dsq * y;
        z -= prod;
    } while (z_prime != z);
    return z / 3.0;
}

__device__ __forceinline__ int64_t DuckDbHllEstimateCardinality(const uint32_t *c) {
    // Matches DuckDB 1.3.0 hyperloglog.cpp:73 verbatim (uses c[Q] = c[58]).
    const double dm = static_cast<double>(kDuckDbHllM);
    double z = dm * DuckDbHllTau((dm - static_cast<double>(c[kDuckDbHllQ])) / dm);
    for (uint32_t k = kDuckDbHllQ; k >= 1u; --k) {
        z += static_cast<double>(c[k]);
        z *= 0.5;
    }
    z += dm * DuckDbHllSigma(static_cast<double>(c[0]) / dm);
    if (z <= 0.0 || !IsFiniteF64(z)) return 0LL;
    return static_cast<int64_t>(llround(kDuckDbHllAlpha * dm * dm / z));
}

// ---------------------------------------------------------------------------
// Extended Op 44: APPROX_COUNT_DISTINCT (HLL) Kernels
// ---------------------------------------------------------------------------

__global__ void ExtHllAccumUngroupedKernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                           const uint64_t *agg_filter,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                           uint32_t *d_regs64) {
    __shared__ uint32_t s_regs[kDuckDbHllM];
    const uint32_t tid = threadIdx.x;
    if (tid < kDuckDbHllM) s_regs[tid] = 0u;
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        uint64_t h = 0ULL;
        if (!DuckDbHashColRowDev(val_col, r, h)) continue;
        uint32_t reg_idx = 0u;
        uint32_t z = 0u;
        DuckDbHllExtractReg(h, reg_idx, z);
        atomicMax(&s_regs[reg_idx], z);
    }
    __syncthreads();
    if (tid < kDuckDbHllM && s_regs[tid] != 0u) {
        atomicMax(&d_regs64[tid], s_regs[tid]);
    }
}

__global__ void ExtHllAccumSmallGroupedKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                              const uint32_t *d_row_gids, uint64_t num_rows,
                                              uint32_t num_groups, uint32_t *d_regs_flat) {
    __shared__ uint32_t s_regs[kHllSmemMaxGroups * kDuckDbHllM];
    const uint32_t tid = threadIdx.x;
    const uint32_t total_regs = num_groups * kDuckDbHllM;
    for (uint32_t i = tid; i < total_regs; i += kBlockThreads) s_regs[i] = 0u;
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid >= num_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        uint64_t h = 0ULL;
        if (!DuckDbHashColRowDev(val_col, r, h)) continue;
        uint32_t reg_idx = 0u;
        uint32_t z = 0u;
        DuckDbHllExtractReg(h, reg_idx, z);
        atomicMax(&s_regs[gid * kDuckDbHllM + reg_idx], z);
    }
    __syncthreads();
    for (uint32_t i = tid; i < total_regs; i += kBlockThreads) {
        const uint32_t v = s_regs[i];
        if (v != 0u) atomicMax(&d_regs_flat[i], v);
    }
}

__global__ void ExtHllAccumPackedGroupedKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                               const uint32_t *d_row_gids, uint64_t num_rows,
                                               uint64_t out_groups, uint32_t *d_packed_words) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        uint64_t h = 0ULL;
        if (!DuckDbHashColRowDev(val_col, r, h)) continue;
        uint32_t reg_idx = 0u;
        uint32_t z = 0u;
        DuckDbHllExtractReg(h, reg_idx, z);
        HllAtomicMaxPackedGlobal(
            d_packed_words + static_cast<uint64_t>(gid) * kDuckDbHllPackedWords, reg_idx, z);
    }
}

template <bool kPacked>
__global__ void ExtHllFinalizeKernel(const uint32_t *d_regs, uint64_t out_groups, void *dst_data,
                                     int32_t dst_dtype, uint64_t *dst_valid) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            uint32_t c[kDuckDbHllQ + 2u];
            for (uint32_t k = 0u; k < kDuckDbHllQ + 2u; ++k) c[k] = 0u;
            if constexpr (kPacked) {
                const uint32_t *pw = d_regs + g * kDuckDbHllPackedWords;
                for (uint32_t w = 0u; w < kDuckDbHllPackedWords; ++w) {
                    const uint32_t word = pw[w];
                    const uint32_t r0 = word & 0xFFu;
                    const uint32_t r1 = (word >> 8u) & 0xFFu;
                    const uint32_t r2 = (word >> 16u) & 0xFFu;
                    const uint32_t r3 = (word >> 24u) & 0xFFu;
                    if (r0 <= kDuckDbHllQ + 1u) ++c[r0];
                    if (r1 <= kDuckDbHllQ + 1u) ++c[r1];
                    if (r2 <= kDuckDbHllQ + 1u) ++c[r2];
                    if (r3 <= kDuckDbHllQ + 1u) ++c[r3];
                }
            } else {
                const uint32_t *rw = d_regs + g * kDuckDbHllM;
                for (uint32_t i = 0u; i < kDuckDbHllM; ++i) {
                    const uint32_t rv = rw[i];
                    if (rv <= kDuckDbHllQ + 1u) ++c[rv];
                }
            }
            const int64_t est = DuckDbHllEstimateCardinality(c);
            WriteU64AsIntDst(dst_data, dst_dtype, g, static_cast<uint64_t>(est));
            vf = 1u;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, nullptr);
    }
}

__global__ void ExtWriteZeroIntNonNullKernel(uint64_t out_groups, void *dst_data, int32_t dst_dtype,
                                             uint64_t *dst_valid) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            WriteU64AsIntDst(dst_data, dst_dtype, g, 0ULL);
            vf = 1u;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, nullptr);
    }
}

inline int32_t EvalApproxCountDistinctAgg(hipStream_t stream, const GaggAggDesc &ad,
                                          const uint64_t *d_global_filter,
                                          const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                          uint64_t out_groups, TenzzaColumnView *dst,
                                          ScratchBudgetTracker &tracker) {
    if (!dst || !dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    if (num_rows == 0ULL) {
        ExtWriteZeroIntNonNullKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            out_groups, dst->d_data, dst->dtype, dst->d_valid_bits);
        if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        dst->row_count = out_groups;
        dst->has_nulls = 0u;
        return TENZZA_AGG_OK;
    }

    const uint64_t *agg_filter = (ad.has_filter != 0u) ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

    const bool use_unpacked = (out_groups <= static_cast<uint64_t>(kHllSmemMaxGroups));
    const size_t reg_words = use_unpacked
                                 ? (static_cast<size_t>(out_groups) * kDuckDbHllM)
                                 : (static_cast<size_t>(out_groups) * kDuckDbHllPackedWords);
    DeviceBuf d_regs(stream);
    if (!d_regs.Alloc(reg_words * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_regs.ptr, 0, reg_words * sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    StreamSyncGuard guard;
    guard.Arm(stream);

    if (out_groups == 1ULL) {
        ExtHllAccumUngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows,
            d_regs.As<uint32_t>());
    } else if (use_unpacked) {
        if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
        ExtHllAccumSmallGroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids_or_null, num_rows, static_cast<uint32_t>(out_groups),
            d_regs.As<uint32_t>());
    } else {
        if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
        ExtHllAccumPackedGroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids_or_null, num_rows, out_groups,
            d_regs.As<uint32_t>());
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (use_unpacked) {
        ExtHllFinalizeKernel<false><<<ggrid, kBlockThreads, 0, stream>>>(
            d_regs.As<uint32_t>(), out_groups, dst->d_data, dst->dtype, dst->d_valid_bits);
    } else {
        ExtHllFinalizeKernel<true><<<ggrid, kBlockThreads, 0, stream>>>(
            d_regs.As<uint32_t>(), out_groups, dst->d_data, dst->dtype, dst->d_valid_bits);
    }
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    guard.Disarm();
    dst->row_count = out_groups;
    dst->has_nulls = 0u;
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Extended Op 45: PRODUCT(DOUBLE) -> DOUBLE
// ---------------------------------------------------------------------------

__device__ __forceinline__ void AtomicMulF64(double *addr, double val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *uaddr;
    for (;;) {
        const double cur = tenzza::runtime::semantics::BitsToDouble(static_cast<uint64_t>(old));
        const double next = cur * val;
        const unsigned long long next_bits =
            static_cast<unsigned long long>(tenzza::runtime::semantics::DoubleToBits(next));
        if (next_bits == old) break;
        const unsigned long long prev = atomicCAS(uaddr, old, next_bits);
        if (prev == old) break;
        old = prev;
    }
}

__global__ void ExtInitProductKernel(double *d_prod, uint64_t *d_cnt, uint64_t out_groups) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < out_groups;
         g += stride) {
        d_prod[g] = 1.0;
        d_cnt[g] = 0ULL;
    }
}

__global__ void ExtProductUngroupedKernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                          const uint64_t *agg_filter,
                                          const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                          double *d_prod, uint64_t *d_cnt) {
    __shared__ double s_prod[kBlockThreads];
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    double loc_p = 1.0;
    uint64_t loc_c = 0ULL;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        loc_p *= LoadNumericAsDoubleFixed(val_col, r);
        ++loc_c;
    }

    s_prod[tid] = loc_p;
    s_cnt[tid] = loc_c;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_cnt[tid + s] != 0ULL) {
                if (s_cnt[tid] != 0ULL) {
                    s_prod[tid] *= s_prod[tid + s];
                } else {
                    s_prod[tid] = s_prod[tid + s];
                }
                s_cnt[tid] += s_cnt[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) {
        AtomicMulF64(&d_prod[0], s_prod[0]);
        AtomicAddU64(&d_cnt[0], s_cnt[0]);
    }
}

__global__ void ExtProductGroupedKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                        const uint32_t *d_row_gids, uint64_t num_rows,
                                        uint64_t out_groups, double *d_prod, uint64_t *d_cnt) {
    uint32_t run_gid = kInvalidGroupId;
    double run_p = 1.0;
    uint64_t run_c = 0ULL;
    auto flush_run = [&]() {
        if (run_c != 0ULL) {
            AtomicMulF64(&d_prod[run_gid], run_p);
            AtomicAddU64(&d_cnt[run_gid], run_c);
            run_c = 0ULL;
            run_p = 1.0;
        }
    };

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const double v = LoadNumericAsDoubleFixed(val_col, r);
        if (gid == run_gid) {
            run_p *= v;
            ++run_c;
        } else {
            flush_run();
            run_gid = gid;
            run_p = v;
            run_c = 1ULL;
        }
    }
    flush_run();
}

__global__ void ExtFinalizeProductKernel(const double *d_prod, const uint64_t *d_cnt,
                                         uint64_t out_groups, void *dst_data, int32_t dst_dtype,
                                         uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            if (d_cnt[g] != 0ULL) {
                WriteF64Dst(dst_data, dst_dtype, g, d_prod[g]);
                vf = 1u;
            } else {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

inline int32_t EvalProductAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                              const uint64_t *d_global_filter, const uint32_t *d_row_gids_or_null,
                              uint64_t num_rows, uint64_t out_groups, TenzzaColumnView *dst,
                              ScratchBudgetTracker &tracker) {
    if (!dst || !dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    if (num_rows == 0ULL) {
        return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
    }

    const size_t g = static_cast<size_t>(out_groups);
    DeviceBuf d_prod(stream), d_cnt(stream), d_any_null(stream);
    if (!d_prod.Alloc(g * sizeof(double), &tracker) ||
        !d_cnt.Alloc(g * sizeof(uint64_t), &tracker) ||
        !d_any_null.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    StreamSyncGuard guard;
    guard.Arm(stream);

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtInitProductKernel<<<ggrid, kBlockThreads, 0, stream>>>(d_prod.As<double>(),
                                                              d_cnt.As<uint64_t>(), out_groups);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint64_t *agg_filter = (ad.has_filter != 0u) ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    if (out_groups == 1ULL) {
        ExtProductUngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows,
            d_prod.As<double>(), d_cnt.As<uint64_t>());
    } else {
        if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
        ExtProductGroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids_or_null, num_rows, out_groups, d_prod.As<double>(),
            d_cnt.As<uint64_t>());
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    ExtFinalizeProductKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        d_prod.As<double>(), d_cnt.As<uint64_t>(), out_groups, dst->d_data, dst->dtype,
        dst->d_valid_bits, d_any_null.As<uint32_t>());
    uint32_t any_null = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_any_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    guard.Disarm();
    std::memcpy(&any_null, h_meta, sizeof(uint32_t));
    dst->row_count = out_groups;
    dst->has_nulls = (any_null != 0u) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Extended Op 46: ENTROPY(ANY) -> DOUBLE (non-null, 0.0 for empty/all-NULL)
// Exact DuckDB 1.3.0 formula: sum((c_j / N) * log2(N / c_j))
// ---------------------------------------------------------------------------

__global__ void ExtMarkEntropyRunStarts64Kernel(const uint32_t *d_sorted_gids_or_null,
                                                const uint64_t *d_sorted_keys, uint32_t vcnt,
                                                uint32_t *d_is_start) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vcnt; i += stride) {
        uint32_t start = 1u;
        if (i > 0u) {
            const uint32_t g0 = d_sorted_gids_or_null ? d_sorted_gids_or_null[i - 1u] : 0u;
            const uint32_t g1 = d_sorted_gids_or_null ? d_sorted_gids_or_null[i] : 0u;
            if (g0 == g1 && d_sorted_keys[i - 1u] == d_sorted_keys[i]) start = 0u;
        }
        d_is_start[i] = start;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_is_start[vcnt] = 0u;
}

template <bool kIsVarchar>
__global__ void ExtMarkEntropyRunStartsRowKernel(GaggDeviceCol val_col,
                                                 const uint32_t *d_sorted_gids_or_null,
                                                 const uint32_t *d_sorted_rows, uint32_t vcnt,
                                                 uint32_t *d_is_start) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vcnt; i += stride) {
        uint32_t start = 1u;
        if (i > 0u) {
            const uint32_t g0 = d_sorted_gids_or_null ? d_sorted_gids_or_null[i - 1u] : 0u;
            const uint32_t g1 = d_sorted_gids_or_null ? d_sorted_gids_or_null[i] : 0u;
            if (g0 == g1) {
                const uint32_t r0 = d_sorted_rows[i - 1u];
                const uint32_t r1 = d_sorted_rows[i];
                if constexpr (kIsVarchar) {
                    if (CompareVarcharRowsNoInline(val_col, r0, r1) == 0) start = 0u;
                } else {
                    const auto v0 = LoadNumericAsI128Fixed(val_col, r0);
                    const auto v1 = LoadNumericAsI128Fixed(val_col, r1);
                    if (v0.lo == v1.lo && v0.hi == v1.hi) start = 0u;
                }
            }
        }
        d_is_start[i] = start;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_is_start[vcnt] = 0u;
}

__global__ void ExtScatterEntropyRunStartsKernel(const uint32_t *d_is_start,
                                                 const uint32_t *d_run_id, uint32_t vcnt,
                                                 uint32_t num_runs, uint32_t *d_run_starts) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vcnt; i += stride) {
        if (d_is_start[i] != 0u) {
            d_run_starts[d_run_id[i]] = i;
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_run_starts[num_runs] = vcnt;
    }
}

__global__ void ExtAccumEntropyRunsKernel(const uint32_t *d_run_starts,
                                          const uint32_t *d_sorted_gids_or_null,
                                          const uint32_t *d_grp_start_or_null,
                                          const uint32_t *d_grp_end_or_null, uint32_t vcnt,
                                          uint32_t num_runs, uint64_t out_groups,
                                          double *d_entropy) {
    if (out_groups == 1ULL) {
        __shared__ double s_sum[kBlockThreads];
        const uint32_t tid = threadIdx.x;
        double acc = 0.0;
        const double cnt_d = static_cast<double>(vcnt);
        const uint32_t stride = gridDim.x * blockDim.x;
        for (uint32_t r = blockIdx.x * blockDim.x + tid; r < num_runs; r += stride) {
            const uint32_t len = d_run_starts[r + 1u] - d_run_starts[r];
            const double run_d = static_cast<double>(len);
            acc += (run_d / cnt_d) * log2(cnt_d / run_d);
        }
        s_sum[tid] = acc;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_sum[tid] += s_sum[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_sum[0] != 0.0) {
            AtomicAddF64(&d_entropy[0], s_sum[0]);
        }
        return;
    }

    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < num_runs; r += stride) {
        const uint32_t st = d_run_starts[r];
        const uint32_t len = d_run_starts[r + 1u] - st;
        const uint32_t gid = d_sorted_gids_or_null[st];
        const uint32_t grp_n = d_grp_end_or_null[gid] - d_grp_start_or_null[gid];
        if (grp_n == 0u || len == 0u) continue;
        const double cnt_d = static_cast<double>(grp_n);
        const double run_d = static_cast<double>(len);
        const double term = (run_d / cnt_d) * log2(cnt_d / run_d);
        AtomicAddF64(&d_entropy[gid], term);
    }
}

__global__ void ExtWriteEntropyKernel(const double *d_entropy_or_null, uint64_t out_groups,
                                      void *dst_data, int32_t dst_dtype, uint64_t *dst_valid) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const double val = d_entropy_or_null ? d_entropy_or_null[g] : 0.0;
            WriteF64Dst(dst_data, dst_dtype, g, tenzza::runtime::semantics::CanonicalizeF64(val));
            vf = 1u;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, nullptr);
    }
}

inline int32_t WriteZeroEntropyColumn(hipStream_t stream, uint64_t out_groups,
                                      TenzzaColumnView *dst) {
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtWriteEntropyKernel<<<ggrid, kBlockThreads, 0, stream>>>(nullptr, out_groups, dst->d_data,
                                                               dst->dtype, dst->d_valid_bits);
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    dst->row_count = out_groups;
    dst->has_nulls = 0u;
    return TENZZA_AGG_OK;
}

inline int32_t EvalEntropyAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                              const uint64_t *d_global_filter, const uint32_t *d_row_gids_or_null,
                              uint64_t num_rows, uint64_t out_groups, TenzzaColumnView *dst,
                              ScratchBudgetTracker &tracker) {
    if (!dst || !dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    if (num_rows == 0ULL) {
        return WriteZeroEntropyColumn(stream, out_groups, dst);
    }

    const int32_t vdt = ad.val_col.dtype;
    const bool is_varchar = (vdt == TENZZA_DTYPE_VARCHAR);
    const bool is_i128 = (vdt == TENZZA_DTYPE_I128);
    const bool is_fixed64 = (!is_varchar && !is_i128);
    if (is_fixed64 && !IsFixed64EncodableDType(vdt)) return TENZZA_AGG_ERR_UNSUPPORTED;

    const uint64_t *agg_filter = (ad.has_filter != 0u) ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

    DeviceBuf d_vcnt(stream), d_in_gids(stream), d_in_keys(stream), d_in_rows(stream);
    if (!d_vcnt.Alloc(sizeof(uint32_t), &tracker) ||
        !d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_vcnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (is_fixed64) {
        if (!d_in_keys.Alloc(static_cast<size_t>(num_rows) * sizeof(uint64_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtCompactValidRows64Kernel<false><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows,
            d_in_gids.As<uint32_t>(), d_in_keys.As<uint64_t>(), d_vcnt.As<uint32_t>());
    } else {
        if (!d_in_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtCompactValidRowsIdKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows,
            d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(), d_vcnt.As<uint32_t>());
    }
    uint32_t vcnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_vcnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    d_vcnt.Reset();
    if (vcnt == 0u) {
        return WriteZeroEntropyColumn(stream, out_groups, dst);
    }

    DeviceBuf d_sorted_gids(stream), d_sorted_keys(stream), d_sorted_rows(stream);
    int32_t src = TENZZA_AGG_ERR_UNSUPPORTED;
    if (is_fixed64) {
        src = SortPairsByGidAndKey64(stream, vcnt, out_groups, d_in_gids.As<uint32_t>(),
                                     d_in_keys.As<uint64_t>(), d_sorted_gids, d_sorted_keys,
                                     tracker);
    } else if (is_i128) {
        src = SortRowsByGidAndI128(stream, ad.val_col, vcnt, out_groups, d_in_gids.As<uint32_t>(),
                                   d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows, tracker);
    } else {
        src = SortRowsByGidAndVarchar(stream, ad.val_col, vcnt, d_in_gids.As<uint32_t>(),
                                      d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows,
                                      tracker);
    }
    if (src != TENZZA_AGG_OK) return src;
    d_in_gids.Reset();
    d_in_keys.Reset();
    d_in_rows.Reset();

    DeviceBuf d_grp_start(stream), d_grp_end(stream), d_is_start(stream), d_run_id(stream),
        d_scan_tmp(stream), d_run_starts(stream), d_entropy(stream);
    StreamSyncGuard guard;
    guard.Arm(stream);

    const uint32_t *d_sgids = (out_groups > 1ULL) ? d_sorted_gids.As<uint32_t>() : nullptr;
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
            d_sgids, vcnt, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const size_t vn1 = static_cast<size_t>(vcnt) + 1u;
    size_t scan_tmp = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), vn1, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (!d_is_start.Alloc(vn1 * sizeof(uint32_t), &tracker) ||
        !d_run_id.Alloc(vn1 * sizeof(uint32_t), &tracker) ||
        !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(vcnt));
    if (is_fixed64) {
        ExtMarkEntropyRunStarts64Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
            d_sgids, d_sorted_keys.As<uint64_t>(), vcnt, d_is_start.As<uint32_t>());
    } else if (is_varchar) {
        ExtMarkEntropyRunStartsRowKernel<true><<<vgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_sgids, d_sorted_rows.As<uint32_t>(), vcnt, d_is_start.As<uint32_t>());
    } else {
        ExtMarkEntropyRunStartsRowKernel<false><<<vgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_sgids, d_sorted_rows.As<uint32_t>(), vcnt, d_is_start.As<uint32_t>());
    }
    size_t run_scan = d_scan_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, run_scan,
                                                    d_is_start.As<uint32_t>(),
                                                    d_run_id.As<uint32_t>(), vn1, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t num_runs = 0u;
    if (HipFail(hipMemcpyAsync(h_meta, d_run_id.As<uint32_t>() + vcnt, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&num_runs, h_meta, sizeof(uint32_t));
    d_scan_tmp.Reset();
    d_sorted_keys.Reset();
    d_sorted_rows.Reset();

    if (num_runs == 0u) {
        guard.Disarm();
        return WriteZeroEntropyColumn(stream, out_groups, dst);
    }

    if (!d_run_starts.Alloc((static_cast<size_t>(num_runs) + 1u) * sizeof(uint32_t), &tracker) ||
        !d_entropy.Alloc(static_cast<size_t>(out_groups) * sizeof(double), &tracker) ||
        HipFail(hipMemsetAsync(d_entropy.ptr, 0, static_cast<size_t>(out_groups) * sizeof(double),
                               stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    ExtScatterEntropyRunStartsKernel<<<vgrid, kBlockThreads, 0, stream>>>(
        d_is_start.As<uint32_t>(), d_run_id.As<uint32_t>(), vcnt, num_runs,
        d_run_starts.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint32_t run_grid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_runs)));
    ExtAccumEntropyRunsKernel<<<run_grid, kBlockThreads, 0, stream>>>(
        d_run_starts.As<uint32_t>(), d_sgids,
        (out_groups > 1ULL) ? d_grp_start.As<uint32_t>() : nullptr,
        (out_groups > 1ULL) ? d_grp_end.As<uint32_t>() : nullptr, vcnt, num_runs, out_groups,
        d_entropy.As<double>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtWriteEntropyKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        d_entropy.As<double>(), out_groups, dst->d_data, dst->dtype, dst->d_valid_bits);
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    guard.Disarm();
    dst->row_count = out_groups;
    dst->has_nulls = 0u;
    return TENZZA_AGG_OK;
}
#endif

} // namespace
} // namespace tenzza::agg
