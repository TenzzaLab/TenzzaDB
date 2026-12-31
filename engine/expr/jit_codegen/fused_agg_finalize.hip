// SPDX-License-Identifier: Apache-2.0
// Floating mean output and probe synchronization changes are licensed under LicenseRef-MITNAR-1.0.
// AOT GPU kernels for Whole-Stage E5 JIT:
//   - Mode A0 final block reduction & scalar/INT128 output materialization
//   - Mode B occupied slot count, compaction, and universal 1..8 key bijective unpack + finalize
//   - Dictionary-coded key string materialization over the G output groups
//   - 8,192-row multi-CTA strided N-key NDV sampler into an L2-resident 16K scratch table
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero stack/spill).

#include "common/semantics/floating_mean.hpp"
#include "fused_agg_finalize.hpp"

#include "expr/expr_compressed_reader.hpp"
#include "common/semantics/exact_avg.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/prim_compat.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace tenzza::jit::detail {
namespace {

using StoreSegDesc = tenzza::storage::internal::FixedCompSegDesc;

__device__ __forceinline__ double SignedI128ToDoubleDev(uint64_t lo, int64_t hi) {
    constexpr double kTwo64 = 18446744073709551616.0;
    if (hi < 0) {
        if (hi == INT64_MIN && lo == 0ULL) return -9223372036854775808.0 * kTwo64;
        const uint64_t nlo = ~lo + 1ULL;
        const uint64_t carry = (nlo == 0ULL) ? 1ULL : 0ULL;
        const uint64_t nhi = static_cast<uint64_t>(~hi) + carry;
        return -(static_cast<double>(nhi) * kTwo64 + static_cast<double>(nlo));
    }
    return static_cast<double>(static_cast<uint64_t>(hi)) * kTwo64 + static_cast<double>(lo);
}

__device__ __forceinline__ void WriteU64IntDst(void *dst, uint8_t dt, uint64_t idx, uint64_t v) {
    switch (dt) {
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(v); break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(v); break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(v); break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(v); break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(v); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(v); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(v); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[idx] = v; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[idx] = (v != 0ULL) ? 1u : 0u; break;
    default: break;
    }
}

__device__ __forceinline__ void WriteF64Dst(void *dst, uint8_t dt, uint64_t idx, double v) {
    if (dt == TENZZA_DTYPE_F32) {
        static_cast<float *>(dst)[idx] = tenzza::runtime::semantics::CanonicalizeNaNF32(static_cast<float>(v));
    } else if (dt == TENZZA_DTYPE_F64) {
        static_cast<double *>(dst)[idx] = tenzza::runtime::semantics::CanonicalizeNaNF64(v);
    }
}

__device__ __forceinline__ void DecodeOrder64ToDst(void *dst, uint8_t dt, uint64_t idx, uint64_t key) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
        static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(static_cast<uint8_t>(key) ^ 0x80u);
        break;
    case TENZZA_DTYPE_I16:
        static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(static_cast<uint16_t>(key) ^ 0x8000u);
        break;
    case TENZZA_DTYPE_I32:
        static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(static_cast<uint32_t>(key) ^ 0x80000000u);
        break;
    case TENZZA_DTYPE_I64:
        static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(key ^ 0x8000000000000000ULL);
        break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(key); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(key); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(key); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[idx] = key; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[idx] = (key != 0ULL) ? 1u : 0u; break;
    case TENZZA_DTYPE_F32:
        static_cast<float *>(dst)[idx] =
            tenzza::runtime::prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(key));
        break;
    case TENZZA_DTYPE_F64:
        static_cast<double *>(dst)[idx] = tenzza::runtime::prim::CanonicalOrderKeyToDouble(key);
        break;
    default: break;
    }
}

__device__ __forceinline__ void WriteZeroKeyDst(const FusedFinalKeyDesc &kd, uint64_t idx) {
    if (kd.is_dict_code != 0u) {
        static_cast<uint32_t *>(kd.dst_data)[idx] = kFusedEmptyRow;
        return;
    }
    switch (kd.dtype) {
    case TENZZA_DTYPE_F32: static_cast<float *>(kd.dst_data)[idx] = 0.0f; break;
    case TENZZA_DTYPE_F64: static_cast<double *>(kd.dst_data)[idx] = 0.0; break;
    case TENZZA_DTYPE_I128: static_cast<TenzzaI128 *>(kd.dst_data)[idx] = TenzzaI128{0ULL, 0LL}; break;
    case TENZZA_DTYPE_VARCHAR: {
        auto *p = static_cast<uint64_t *>(kd.dst_data);
        p[idx * 2ULL] = ~0ULL; p[idx * 2ULL + 1ULL] = ~0ULL;
        break;
    }
    default: WriteU64IntDst(kd.dst_data, kd.dtype, idx, 0ULL); break;
    }
}

__device__ __forceinline__ void WriteDecodedKeyField(const FusedFinalKeyDesc &kd, uint64_t idx,
                                                     uint64_t raw, uint32_t rep_row) {
    if (kd.requires_rep_gather != 0u && kd.src_rep_data != nullptr) {
        if (kd.dtype == TENZZA_DTYPE_F32) {
            const float v = static_cast<const float *>(kd.src_rep_data)[rep_row];
            static_cast<float *>(kd.dst_data)[idx] =
                tenzza::runtime::semantics::CanonicalizeNaNF32(v);
            return;
        }
        if (kd.dtype == TENZZA_DTYPE_F64) {
            const double v = static_cast<const double *>(kd.src_rep_data)[rep_row];
            static_cast<double *>(kd.dst_data)[idx] =
                tenzza::runtime::semantics::CanonicalizeNaNF64(v);
            return;
        }
    }
    if (kd.is_dict_code != 0u) {
        static_cast<uint32_t *>(kd.dst_data)[idx] = static_cast<uint32_t>(raw);
    } else if (kd.has_bias != 0u) {
        WriteU64IntDst(kd.dst_data, kd.dtype, idx, kd.bias_u64 + raw);
    } else {
        DecodeOrder64ToDst(kd.dst_data, kd.dtype, idx, raw);
    }
}

__device__ __forceinline__ void PackValid256(uint8_t *s_valid, uint8_t vf, uint64_t block_row,
                                             uint64_t total, uint64_t *dst_valid,
                                             uint32_t *d_any_null) {
    const uint32_t tid = threadIdx.x;
    const uint64_t row = block_row + tid;
    if (row < total && vf == 0u && d_any_null != nullptr) atomicOr(d_any_null, 1u);
    if (dst_valid == nullptr) return;
    s_valid[tid] = (row < total) ? vf : 0u;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t widx = (block_row >> 6u) + tid;
        const uint64_t wrow = widx << 6u;
        if (wrow < total) {
            const uint32_t lim = static_cast<uint32_t>(
                (total - wrow < 64ULL) ? (total - wrow) : 64ULL);
            const uint32_t off = tid << 6u;
            uint64_t bits = 0ULL;
            for (uint32_t b = 0u; b < lim; ++b) {
                if (s_valid[off + b] != 0u) bits |= (1ULL << b);
            }
            dst_valid[widx] = bits;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint8_t FinalizeAggValueDev(
    const FusedFinalAggDesc &d, uint64_t u0, uint64_t u1, uint64_t u2, uint64_t cnt,
    double f64_sum, uint64_t dst_i, uint32_t *d_overflow) {
    switch (d.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
    case TENZZA_AGG_OP_COUNT_DISTINCT:
        WriteU64IntDst(d.dst_data, d.dst_dtype, dst_i, u0);
        return 1u;
    case TENZZA_AGG_OP_SUM_I128: {
        if (cnt > 0ULL) {
            const int64_t hi = static_cast<int64_t>(u1);
            if (u2 != ((hi < 0) ? ~0ULL : 0ULL)) atomicOr(d_overflow, 1u);
            if (d.dst_dtype == TENZZA_DTYPE_I128) {
                static_cast<TenzzaI128 *>(d.dst_data)[dst_i] = TenzzaI128{u0, hi};
            } else if (d.dst_dtype == TENZZA_DTYPE_I64) {
                if (hi != ((static_cast<int64_t>(u0) < 0) ? -1LL : 0LL)) atomicOr(d_overflow, 1u);
                static_cast<int64_t *>(d.dst_data)[dst_i] = static_cast<int64_t>(u0);
            } else if (d.dst_dtype == TENZZA_DTYPE_F64) {
                static_cast<double *>(d.dst_data)[dst_i] = SignedI128ToDoubleDev(u0, hi);
            }
            return 1u;
        }
        if (d.dst_dtype == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(d.dst_data)[dst_i] = TenzzaI128{0ULL, 0LL};
        else if (d.dst_dtype == TENZZA_DTYPE_I64) static_cast<int64_t *>(d.dst_data)[dst_i] = 0LL;
        else if (d.dst_dtype == TENZZA_DTYPE_F64) static_cast<double *>(d.dst_data)[dst_i] = 0.0;
        return 0u;
    }
    case TENZZA_AGG_OP_SUM_F64:
        if (cnt > 0ULL) {
            WriteF64Dst(d.dst_data, d.dst_dtype, dst_i,
                        tenzza::runtime::semantics::CanonicalizeSignedZeroDev(f64_sum));
            return 1u;
        }
        WriteF64Dst(d.dst_data, d.dst_dtype, dst_i, 0.0);
        return 0u;
    case TENZZA_AGG_OP_AVG:
        if (cnt > 0ULL) {
            const bool wide = d.input_dtype == TENZZA_DTYPE_I32 || d.input_dtype == TENZZA_DTYPE_I64 ||
                              d.input_dtype == TENZZA_DTYPE_I128;
            const double avg = d.is_int_avg && wide
                ? tenzza::agg::DivI128ByU64ToDoubleExact({u0, static_cast<int64_t>(u1)}, cnt)
                : tenzza::common::semantics::FloatingMean(
                      d.is_int_avg ? SignedI128ToDoubleDev(u0, static_cast<int64_t>(u1)) : f64_sum, cnt);
            WriteF64Dst(d.dst_data, d.dst_dtype, dst_i, avg);
            return 1u;
        }
        WriteF64Dst(d.dst_data, d.dst_dtype, dst_i, 0.0);
        return 0u;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        if (d.input_dtype == TENZZA_DTYPE_I128) {
            if (cnt > 0ULL) {
                static_cast<TenzzaI128 *>(d.dst_data)[dst_i] =
                    TenzzaI128{u0, static_cast<int64_t>(u1)};
                return 1u;
            }
            static_cast<TenzzaI128 *>(d.dst_data)[dst_i] = TenzzaI128{0ULL, 0LL};
            return 0u;
        }
        if (cnt > 0ULL) { DecodeOrder64ToDst(d.dst_data, d.dst_dtype, dst_i, u0); return 1u; }
        DecodeOrder64ToDst(d.dst_data, d.dst_dtype, dst_i, 0ULL);
        return 0u;
    default:
        return 0u;
    }
}

__device__ __forceinline__ void CombineA0PartialDev(uint8_t agg_op, uint8_t input_dtype,
                                                    uint8_t is_int_avg, StageA0Partial &dst,
                                                    const StageA0Partial &src) {
    if (agg_op == TENZZA_AGG_OP_COUNT_STAR || agg_op == TENZZA_AGG_OP_COUNT ||
        agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
        dst.u0 += src.u0;
        return;
    }
    if (src.u3 == 0ULL) return;
    if (agg_op == TENZZA_AGG_OP_SUM_I128 || (agg_op == TENZZA_AGG_OP_AVG && is_int_avg != 0u)) {
        const uint64_t nl = dst.u0 + src.u0;
        const uint64_t c0 = (nl < dst.u0) ? 1ULL : 0ULL;
        const uint64_t nh0 = dst.u1 + src.u1;
        const uint64_t c1a = (nh0 < dst.u1) ? 1ULL : 0ULL;
        const uint64_t nh = nh0 + c0;
        const uint64_t c1b = (nh < nh0) ? 1ULL : 0ULL;
        dst.u0 = nl;
        dst.u1 = nh;
        dst.u2 = dst.u2 + src.u2 + c1a + c1b;
        dst.u3 += src.u3;
    } else if (agg_op == TENZZA_AGG_OP_SUM_F64 || agg_op == TENZZA_AGG_OP_AVG) {
        if (dst.u3 == 0ULL) {
            dst.u0 = src.u0;
        } else {
            const double sum = tenzza::runtime::semantics::BitsToDouble(dst.u0) +
                               tenzza::runtime::semantics::BitsToDouble(src.u0);
            dst.u0 = tenzza::runtime::semantics::DoubleToBits(sum);
        }
        dst.u3 += src.u3;
    } else if (input_dtype == TENZZA_DTYPE_I128) {
        const bool is_min = (agg_op == TENZZA_AGG_OP_MIN);
        const int64_t sh = static_cast<int64_t>(src.u1);
        const int64_t dh = static_cast<int64_t>(dst.u1);
        const bool better = (dst.u3 == 0ULL) ||
                            (is_min ? (sh < dh || (sh == dh && src.u0 < dst.u0))
                                    : (sh > dh || (sh == dh && src.u0 > dst.u0)));
        if (better) {
            dst.u0 = src.u0;
            dst.u1 = src.u1;
        }
        dst.u3 += src.u3;
    } else {
        const bool is_min = (agg_op == TENZZA_AGG_OP_MIN);
        if (dst.u3 == 0ULL || (is_min ? (src.u0 < dst.u0) : (src.u0 > dst.u0))) {
            dst.u0 = src.u0;
        }
        dst.u3 += src.u3;
    }
}

__global__ void FusedA0FinalizeKernel(const FusedA0FinalPlan *__restrict__ d_fplan,
                                      const StageA0Partial *__restrict__ d_partials,
                                      uint32_t num_blocks, uint32_t *__restrict__ d_any_null,
                                      uint32_t *__restrict__ d_overflow) {
    __shared__ StageA0Partial s_red[kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t num_aggs = d_fplan->num_aggs;
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const FusedFinalAggDesc desc = d_fplan->aggs[a];
        StageA0Partial acc{0ULL, 0ULL, 0ULL, 0ULL};
        for (uint32_t b = tid; b < num_blocks; b += kFusedBlockThreads) {
            CombineA0PartialDev(desc.agg_op, desc.input_dtype, desc.is_int_avg, acc,
                                d_partials[static_cast<size_t>(a) * num_blocks + b]);
        }
        s_red[tid] = acc;
        __syncthreads();
        for (uint32_t s = kFusedBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                CombineA0PartialDev(desc.agg_op, desc.input_dtype, desc.is_int_avg,
                                    s_red[tid], s_red[tid + s]);
            }
            __syncthreads();
        }
        if (tid == 0u) {
            const StageA0Partial tot = s_red[0];
            const double fsum = tenzza::runtime::semantics::BitsToDouble(tot.u0);
            const uint8_t vf = FinalizeAggValueDev(desc, tot.u0, tot.u1, tot.u2, tot.u3, fsum,
                                                   0ULL, d_overflow);
            if (desc.dst_valid != nullptr) desc.dst_valid[0] = (vf != 0u) ? 1ULL : 0ULL;
            d_any_null[a] = (vf == 0u) ? 1u : 0u;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ bool IsModeBSlotOccupied(uint64_t sl, uint64_t ht_cap, uint8_t key_words,
                                                    const uint64_t *d_ht_k0,
                                                    const uint32_t *d_ht_rep) {
    if (key_words == 2u) return d_ht_k0[sl] != kFusedEmptyKey64;
    if (key_words == 3u) return d_ht_rep[sl] < 0xFFFFFFFEu;
    return (sl < ht_cap) ? (d_ht_k0[sl] != kFusedEmptyKey64) : (d_ht_rep[sl] != kFusedEmptyRow);
}

__global__ void FusedBCountOccupiedKernel(const uint64_t *__restrict__ d_ht_k0,
                                          const uint32_t *__restrict__ d_ht_rep, uint64_t ht_cap,
                                          uint32_t extra_slots, uint8_t key_words,
                                          uint32_t *__restrict__ d_count) {
    __shared__ uint32_t s_cnt[kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t total = ht_cap + static_cast<uint64_t>(extra_slots);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local = 0u;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < total; sl += stride) {
        if (IsModeBSlotOccupied(sl, ht_cap, key_words, d_ht_k0, d_ht_rep)) ++local;
    }
    s_cnt[tid] = local;
    __syncthreads();
    for (uint32_t s = kFusedBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_count, s_cnt[0]);
}

__global__ void FusedBCompactSlotsKernel(const uint64_t *__restrict__ d_ht_k0,
                                         const uint32_t *__restrict__ d_ht_rep, uint64_t ht_cap,
                                         uint32_t extra_slots, uint8_t key_words,
                                         uint32_t *__restrict__ d_occ_slots,
                                         uint32_t *__restrict__ d_cursor) {
    const uint64_t total = ht_cap + static_cast<uint64_t>(extra_slots);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < total;
         sl += stride) {
        if (!IsModeBSlotOccupied(sl, ht_cap, key_words, d_ht_k0, d_ht_rep)) continue;
        const uint32_t dst = atomicAdd(d_cursor, 1u);
        d_occ_slots[dst] = static_cast<uint32_t>(sl);
    }
}

__device__ __forceinline__ uint64_t ExtractBitsFrom3Words(uint64_t w0, uint64_t w1, uint64_t w2,
                                                          uint32_t bit_off, uint32_t val_bits) {
    const uint64_t mask = (val_bits >= 64u) ? ~0ULL : ((1ULL << val_bits) - 1ULL);
    const uint32_t wi = bit_off >> 6u;
    const uint32_t bo = bit_off & 63u;
    const uint64_t lo_w = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
    if (bo + val_bits <= 64u) {
        return (lo_w >> bo) & mask;
    }
    const uint64_t hi_w = (wi == 0u) ? w1 : w2;
    return ((lo_w >> bo) | (hi_w << (64u - bo))) & mask;
}

__global__ void FusedBFinalizeFromSlotsKernel(
    const FusedBFinalPlan *__restrict__ d_fplan, const uint32_t *__restrict__ d_occ_slots,
    const uint64_t *__restrict__ d_ht_k0, const uint64_t *__restrict__ d_ht_k1,
    const uint64_t *__restrict__ d_ht_k2, const uint32_t *__restrict__ d_ht_rep,
    uint64_t ht_cap, uint64_t out_groups, uint32_t *__restrict__ d_rep_out,
    uint32_t *__restrict__ d_key_null, uint32_t *__restrict__ d_agg_null,
    uint32_t *__restrict__ d_overflow) {
    __shared__ uint8_t s_valid[kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t num_keys = d_fplan->num_keys;
    const uint32_t num_aggs = d_fplan->num_aggs;
    const bool has_keys = (d_fplan->has_out_keys != 0u);
    const uint8_t key_words = d_fplan->key_words;
    const uint64_t bstride = static_cast<uint64_t>(gridDim.x) * kFusedBlockThreads;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kFusedBlockThreads;
         block_row < out_groups; block_row += bstride) {
        const uint64_t i = block_row + tid;
        const bool active = (i < out_groups);
        const uint32_t sl = active ? d_occ_slots[i] : 0u;
        const uint32_t rep_row = active
                                     ? ((key_words == 2u)
                                            ? static_cast<uint32_t>(d_ht_k0[sl] & 0xFFFFFFFFULL)
                                            : d_ht_rep[sl])
                                     : 0u;

        if (active && d_rep_out != nullptr) {
            d_rep_out[i] = rep_row;
        }

        if (has_keys) {
            const uint64_t raw_k64 = (key_words == 1u && active)
                                         ? ((static_cast<uint64_t>(sl) == ht_cap)
                                                ? kFusedEmptyKey64
                                                : ((static_cast<uint64_t>(sl) < ht_cap) ? d_ht_k0[sl] : 0ULL))
                                         : 0ULL;
            const uint64_t ent128 = (key_words == 2u && active) ? d_ht_k0[sl] : 0ULL;
            const uint32_t nmask128 = static_cast<uint32_t>((ent128 >> 33u) & 0xFFULL);
            const uint64_t w0 = (key_words >= 2u && active)
                                    ? ((key_words == 2u) ? d_ht_k1[sl] : d_ht_k0[sl])
                                    : 0ULL;
            const uint64_t w1 = (key_words >= 2u && active)
                                    ? ((key_words == 2u) ? d_ht_k2[sl] : d_ht_k1[sl])
                                    : 0ULL;
            const uint64_t w2 = (key_words == 3u && active) ? d_ht_k2[sl] : 0ULL;

            for (uint32_t k = 0u; k < num_keys; ++k) {
                const FusedFinalKeyDesc kd = d_fplan->keys[k];
                uint8_t vf = 0u;
                if (active) {
                    if (key_words == 1u) {
                        if (kd.single_direct != 0u) {
                            if (static_cast<uint64_t>(sl) == ht_cap + 1ULL) {
                                WriteZeroKeyDst(kd, i);
                                vf = 0u;
                            } else {
                                WriteDecodedKeyField(kd, i, raw_k64, rep_row);
                                vf = 1u;
                            }
                        } else {
                            const bool valid =
                                (kd.has_null_bit != 0u)
                                    ? (((raw_k64 >> kd.null_bit_pos) & 1ULL) != 0ULL)
                                    : true;
                            if (!valid) {
                                WriteZeroKeyDst(kd, i);
                                vf = 0u;
                            } else {
                                const uint64_t mask = (kd.val_bits >= 64u)
                                                          ? ~0ULL
                                                          : ((1ULL << kd.val_bits) - 1ULL);
                                const uint64_t raw = (raw_k64 >> kd.bit_offset) & mask;
                                WriteDecodedKeyField(kd, i, raw, rep_row);
                                vf = 1u;
                            }
                        }
                    } else if (key_words == 2u) {
                        if (((nmask128 >> k) & 1u) != 0u) {
                            WriteZeroKeyDst(kd, i);
                            vf = 0u;
                        } else if (num_keys == 1u && kd.dtype == TENZZA_DTYPE_I128) {
                            static_cast<TenzzaI128 *>(kd.dst_data)[i] =
                                TenzzaI128{w0, static_cast<int64_t>(w1)};
                            vf = 1u;
                        } else if (num_keys == 1u && kd.dtype == TENZZA_DTYPE_VARCHAR && kd.is_dict_code == 0u) {
                            auto *p = static_cast<uint64_t *>(kd.dst_data);
                            p[i * 2ULL] = w0; p[i * 2ULL + 1ULL] = w1;
                            vf = 1u;
                        } else {
                            const uint64_t raw =
                                ExtractBitsFrom3Words(w0, w1, 0ULL, kd.bit_offset, kd.val_bits);
                            WriteDecodedKeyField(kd, i, raw, rep_row);
                            vf = 1u;
                        }
                    } else {
                        const uint64_t nw = (kd.null_bit_pos < 64u)
                                                ? w0
                                                : ((kd.null_bit_pos < 128u) ? w1 : w2);
                        const bool valid =
                            (kd.has_null_bit != 0u)
                                ? (((nw >> (kd.null_bit_pos & 63u)) & 1ULL) != 0ULL)
                                : true;
                        if (!valid) {
                            WriteZeroKeyDst(kd, i);
                            vf = 0u;
                        } else {
                            const uint64_t raw =
                                ExtractBitsFrom3Words(w0, w1, w2, kd.bit_offset, kd.val_bits);
                            WriteDecodedKeyField(kd, i, raw, rep_row);
                            vf = 1u;
                        }
                    }
                }
                PackValid256(s_valid, vf, block_row, out_groups, kd.dst_valid, &d_key_null[k]);
            }
        }

        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const FusedFinalAggDesc ad = d_fplan->aggs[a];
            const StageAggSoaSlotPtrs &sp = d_fplan->soa.ptrs[a];
            uint8_t vf = 0u;
            if (active) {
                uint64_t u0 = 0ULL, u1 = 0ULL, u2 = 0ULL, cnt = 0ULL;
                double fsum = 0.0;
                if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR || ad.agg_op == TENZZA_AGG_OP_COUNT ||
                    ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                    u0 = sp.u64_a[sl];
                } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                           (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
                    u0 = sp.u64_a[sl];
                    u1 = sp.u64_b[sl];
                    u2 = sp.u64_c[sl];
                    cnt = sp.u64_d[sl];
                } else if (ad.agg_op == TENZZA_AGG_OP_SUM_F64 || ad.agg_op == TENZZA_AGG_OP_AVG) {
                    fsum = sp.f64_a[sl];
                    cnt = sp.u64_b[sl];
                } else if (ad.input_dtype == TENZZA_DTYPE_I128) {
                    u0 = sp.u64_b[sl];
                    u1 = sp.u64_a[sl] ^ 0x8000000000000000ULL;
                    cnt = sp.u64_d[sl];
                } else {
                    u0 = sp.u64_a[sl];
                    cnt = sp.u64_b[sl];
                }
                vf = FinalizeAggValueDev(ad, u0, u1, u2, cnt, fsum, i, d_overflow);
            }
            PackValid256(s_valid, vf, block_row, out_groups, ad.dst_valid, &d_agg_null[a]);
        }
    }
}

// ---------------------------------------------------------------------------
// Dictionary-Code -> Flat VARCHAR Output Kernels (Runs ONLY on the G Groups!)
// ---------------------------------------------------------------------------

__global__ void FusedDictKeyLensKernel(const uint32_t *__restrict__ d_codes, uint64_t out_groups,
                                       const uint32_t *__restrict__ d_dict_off,
                                       const uint32_t *__restrict__ d_dict_len,
                                       uint32_t dict_cardinality, uint8_t code_zero_is_empty,
                                       uint32_t *__restrict__ d_lens_scan,
                                       uint32_t *__restrict__ d_out_lens,
                                       FusedDictKeyStatusDev *__restrict__ d_status) {
    __shared__ uint64_t s_bytes[kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t local_bytes = 0ULL;
    uint32_t local_null = 0u;

    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i <= out_groups;
         i += stride) {
        if (i == out_groups) {
            d_lens_scan[i] = 0u;
            continue;
        }
        const uint32_t code = d_codes[i];
        uint32_t len = 0u;
        if (code == kFusedEmptyRow) {
            local_null = 1u;
        } else if (code_zero_is_empty != 0u) {
            if (code > 0u && code <= dict_cardinality) {
                len = d_dict_len ? d_dict_len[code] : (d_dict_off[code + 1u] - d_dict_off[code]);
            }
        } else if (code < dict_cardinality) {
            len = d_dict_len ? d_dict_len[code] : (d_dict_off[code + 1u] - d_dict_off[code]);
        }
        d_lens_scan[i] = len;
        if (d_out_lens != nullptr) d_out_lens[i] = len;
        local_bytes += static_cast<uint64_t>(len);
    }
    if (local_null != 0u) atomicOr(&d_status->any_null, 1u);
    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t s = kFusedBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] != 0ULL) {
        atomicAdd(&d_status->total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
}

__global__ void FusedDictKeyCopyKernel(const uint32_t *__restrict__ d_codes, uint64_t out_groups,
                                       const uint8_t *__restrict__ d_dict_bytes,
                                       const uint32_t *__restrict__ d_dict_off,
                                       const uint32_t *__restrict__ d_lens_scan,
                                       const uint32_t *__restrict__ d_out_offs,
                                       uint32_t dict_cardinality, uint8_t code_zero_is_empty,
                                       uint8_t *__restrict__ d_out_data) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < out_groups;
         i += stride) {
        const uint32_t len = d_lens_scan[i];
        if (len == 0u) continue;
        const uint32_t code = d_codes[i];
        if (code == kFusedEmptyRow) continue;
        if (code_zero_is_empty != 0u ? (code == 0u || code > dict_cardinality) : (code >= dict_cardinality)) {
            continue;
        }
        const uint32_t src_off = d_dict_off[code];
        const uint32_t dst_off = d_out_offs[i];
        const uint8_t *src = d_dict_bytes + src_off;
        uint8_t *dst = d_out_data + dst_off;
        for (uint32_t b = 0u; b < len; ++b) dst[b] = src[b];
    }
}

// ---------------------------------------------------------------------------
// 8,192-Row Multi-CTA Strided N-Key (1..8) NDV Sampler into 16K L2 Table
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t SampleSplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint64_t SampleReadFlatVal(const FusedSampleKeyArg &ka, uint64_t row) {
    if (ka.fixed_width != 0u && ka.dtype != TENZZA_DTYPE_F32 && ka.dtype != TENZZA_DTYPE_F64) {
        int64_t sv = 0LL;
        if (ka.fixed_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(ka.flat.data)[row]);
        else if (ka.fixed_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(ka.flat.data)[row]);
        else if (ka.fixed_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(ka.flat.data)[row]);
        else sv = static_cast<const int64_t *>(ka.flat.data)[row];
        return (ka.dtype == TENZZA_DTYPE_BOOL) ? ((sv != 0LL) ? 1ULL : 0ULL) : static_cast<uint64_t>(sv);
    }
    switch (ka.dtype) {
    case TENZZA_DTYPE_I8:   return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(ka.flat.data)[row]));
    case TENZZA_DTYPE_I16:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(ka.flat.data)[row]));
    case TENZZA_DTYPE_I32:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(ka.flat.data)[row]));
    case TENZZA_DTYPE_I64:  return static_cast<uint64_t>(static_cast<const int64_t *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(static_cast<const uint8_t *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(static_cast<const uint16_t *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(static_cast<const uint32_t *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<const uint64_t *>(ka.flat.data)[row];
    case TENZZA_DTYPE_F32:  return static_cast<uint64_t>(tenzza::runtime::prim::FloatToCanonicalOrderKey(static_cast<const float *>(ka.flat.data)[row]));
    case TENZZA_DTYPE_F64:  return tenzza::runtime::prim::DoubleToCanonicalOrderKey(static_cast<const double *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(ka.flat.data)[row] != 0u) ? 1ULL : 0ULL;
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 w = static_cast<const TenzzaI128 *>(ka.flat.data)[row];
        return SampleSplitMix64(w.lo) ^ SampleSplitMix64(static_cast<uint64_t>(w.hi));
    }
    default: return 0ULL;
    }
}

__device__ __forceinline__ bool SampleReadKeyDev(const FusedSampleKeyArg &ka, uint64_t row,
                                                 uint32_t &cached_seg_io,
                                                 uint64_t &val_out, bool &ok_out) {
    if (ka.storage_kind == FusedSampleColKind::DictCodeU32) {
        const uint32_t code = static_cast<const uint32_t *>(ka.flat.data)[row];
        ok_out = (code != kFusedEmptyRow);
        if (ok_out && ka.has_nulls != 0u && ka.flat.valid != nullptr) {
            const uint64_t wv = static_cast<const uint64_t *>(ka.flat.valid)[row >> 6u];
            ok_out = (((wv >> (row & 63u)) & 1ULL) != 0ULL);
        }
        val_out = ok_out ? static_cast<uint64_t>(code) : 0ULL;
        return true;
    }
    if (ka.storage_kind == FusedSampleColKind::CompressedFixed) {
        const auto *segs = reinterpret_cast<const StoreSegDesc *>(ka.comp.d_segs);
        if (ka.comp.num_segs == 0u || segs == nullptr) return false;
        uint32_t seg_idx = cached_seg_io;
        StoreSegDesc seg{};
        bool seg_hit = false;
        if (seg_idx != kFusedEmptyRow && seg_idx < ka.comp.num_segs) {
            const StoreSegDesc cand = segs[seg_idx];
            if (row >= cand.row_start &&
                row < cand.row_start + static_cast<uint64_t>(cand.row_count)) {
                seg = cand;
                seg_hit = true;
            } else if (seg_idx + 1u < ka.comp.num_segs) {
                const StoreSegDesc nxt = segs[seg_idx + 1u];
                if (row >= nxt.row_start &&
                    row < nxt.row_start + static_cast<uint64_t>(nxt.row_count)) {
                    seg = nxt;
                    seg_idx = seg_idx + 1u;
                    seg_hit = true;
                }
            }
        }
        if (!seg_hit) {
            seg_idx = tenzza::expr::CompFindSegForRow(segs, ka.comp.num_segs, row);
            seg = segs[seg_idx];
        }
        cached_seg_io = seg_idx;
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            ok_out = false;
            val_out = 0ULL;
            return true;
        }
        const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
        if (!tenzza::expr::CompSegRowValid(seg, ka.comp.d_valid, lr)) {
            ok_out = false;
            val_out = 0ULL;
            return true;
        }
        ok_out = true;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        uint64_t raw = 0ULL;
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
            raw = static_cast<uint64_t>(seg.const_val);
        } else if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            raw = tenzza::expr::CompExtendRaw(
                tenzza::expr::CompReadRawU(ka.comp.d_payload + seg.payload_off + static_cast<uint64_t>(lr) * w, w),
                w, sgn);
        } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
            if (!ka.comp.d_rle_prefix || seg.entry_count == 0u) return false;
            const uint32_t rk = tenzza::expr::CompFindRleRun(
                ka.comp.d_rle_prefix + seg.rle_prefix_off, seg.entry_count, lr);
            const uint8_t *vals = ka.comp.d_payload + seg.payload_off + 8u;
            raw = tenzza::expr::CompExtendRaw(
                tenzza::expr::CompReadRawU(vals + static_cast<uint64_t>(rk) * w, w), w, sgn);
        } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            const uint8_t *sb = ka.comp.d_payload + seg.payload_off;
            const uint32_t g = lr / tenzza::expr::kCompBpGroupSize;
            const uint32_t gi = lr - g * tenzza::expr::kCompBpGroupSize;
            const uint32_t e = tenzza::expr::CompReadU32(sb + (seg.aux_off - (g + 1u) * 4u));
            const uint8_t mode = static_cast<uint8_t>(e >> 24u);
            const uint32_t off = e & 0x00FFFFFFu;
            const uint8_t *gp = sb + off;
            if (mode == 2u) {
                raw = tenzza::expr::CompExtendRaw(tenzza::expr::CompReadRawU(gp, w), w, sgn);
            } else if (mode == 3u) {
                raw = tenzza::expr::CompExtendRaw(
                    tenzza::expr::CompReadRawU(gp + w, w) * static_cast<uint64_t>(gi) +
                        tenzza::expr::CompReadRawU(gp, w),
                    w, sgn);
            } else if (mode == 5u) {
                uint32_t bw = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gp + w, w));
                if (bw > static_cast<uint32_t>(w) * 8u) bw = static_cast<uint32_t>(w) * 8u;
                raw = tenzza::expr::CompExtendRaw(
                    tenzza::expr::CompExtractBpU64(sb + off + 2u * w, gi, bw) +
                        tenzza::expr::CompReadRawU(gp, w),
                    w, sgn);
            } else if (mode == 4u) {
                const uint64_t f = tenzza::expr::CompReadRawU(gp, w);
                const uint64_t d = tenzza::expr::CompReadRawU(gp + 2u * w, w);
                uint32_t bw = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gp + w, w));
                if (bw > static_cast<uint32_t>(w) * 8u) bw = static_cast<uint32_t>(w) * 8u;
                uint64_t acc = d + f * static_cast<uint64_t>(gi + 1u);
                if (bw > 0u) {
                    const uint8_t *pk = sb + off + 3u * w;
                    const uint32_t sb_idx = gi >> 5u;
                    const uint32_t lane = gi & 31u;
                    for (uint32_t s = 0u; s < sb_idx; ++s) {
                        const uint8_t *sbp = pk + static_cast<size_t>(s) * 4u * bw;
                        for (uint32_t l = 0u; l < 32u; ++l) {
                            acc += tenzza::expr::CompExtractBpSubU64(sbp, l, bw);
                        }
                    }
                    const uint8_t *sbp = pk + static_cast<size_t>(sb_idx) * 4u * bw;
                    for (uint32_t l = 0u; l <= lane; ++l) {
                        acc += tenzza::expr::CompExtractBpSubU64(sbp, l, bw);
                    }
                }
                raw = tenzza::expr::CompExtendRaw(acc, w, sgn);
            } else {
                return false;
            }
        } else if (seg.encoding == 5) { // BYTE_SPLIT segment
            const uint8_t *sb = ka.comp.d_payload + seg.payload_off;
            const uint64_t base_val =
                static_cast<uint64_t>(tenzza::expr::CompReadU32(sb)) |
                (static_cast<uint64_t>(tenzza::expr::CompReadU32(sb + 4u)) << 32u);
            const uint32_t n_rows = tenzza::expr::CompReadU32(sb + 8u);
            const uint32_t eb = tenzza::expr::CompReadU32(sb + 12u);
            const uint32_t ab = tenzza::expr::CompReadU32(sb + 16u);
            const uint32_t bs_flags = tenzza::expr::CompReadU32(sb + 20u);
            const uint64_t sf =
                ((bs_flags & 2u) != 0u)
                    ? (static_cast<uint64_t>(tenzza::expr::CompReadU32(sb + 24u)) |
                       (static_cast<uint64_t>(tenzza::expr::CompReadU32(sb + 28u)) << 32u))
                    : 1ULL;
            const uint64_t scale = (sf > 1ULL) ? sf : 1ULL;
            if (ab == 0u || ab > 8u || eb == 0u || eb > 8u || lr >= n_rows) return false;
            const uint8_t *planes = sb + 32u;
            if ((bs_flags & 1u) == 0u) {
                uint64_t delta = 0ULL;
                for (uint32_t b = 0u; b < ab; ++b) {
                    delta |= static_cast<uint64_t>(planes[static_cast<uint64_t>(b) * n_rows + lr])
                             << (b * 8u);
                }
                raw = tenzza::expr::CompExtendRaw(base_val + delta * scale, w, sgn);
            } else {
                uint64_t acc = 0ULL;
                for (uint32_t k = 1u; k <= lr; ++k) {
                    uint64_t zz = 0ULL;
                    for (uint32_t b = 0u; b < ab; ++b) {
                        zz |= static_cast<uint64_t>(planes[static_cast<uint64_t>(b) * n_rows + k])
                              << (b * 8u);
                    }
                    acc += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                }
                raw = tenzza::expr::CompExtendRaw(base_val + acc * scale, w, sgn);
            }
        } else {
            return false;
        }
        val_out = (ka.dtype == TENZZA_DTYPE_BOOL) ? ((raw != 0ULL) ? 1ULL : 0ULL) : raw;
        return true;
    }

    ok_out = true;
    if (ka.has_nulls != 0u && ka.flat.valid != nullptr) {
        if (ka.storage_kind == FusedSampleColKind::FlatByteValid) {
            ok_out = (static_cast<const uint8_t *>(ka.flat.valid)[row] != 0u);
        } else {
            const uint64_t wv = static_cast<const uint64_t *>(ka.flat.valid)[row >> 6u];
            ok_out = (((wv >> (row & 63u)) & 1ULL) != 0ULL);
        }
    }
    val_out = ok_out ? SampleReadFlatVal(ka, row) : 0ULL;
    return true;
}

// Multi-CTA 8,192-row strided probe kernel into L2-resident 16K scratch table (64 KiB).
// Uses an atomic per-CTA saturation cache and a per-thread segment cache so
// hot Zipfian keys avoid L2 CAS serialization and consecutive compressed reads hit O(1).
__global__ void FusedSampleKeysNdvProbeKernel(const FusedSamplePlan *__restrict__ d_plan,
                                              const uint64_t *__restrict__ d_global_filter,
                                              uint64_t num_rows,
                                              uint32_t *__restrict__ d_ht,
                                              uint32_t *__restrict__ d_out) {
    __shared__ uint32_t s_ht[512u];
    __shared__ uint32_t s_last_seg[kFusedMaxGroupedKeys * kFusedBlockThreads];
    __shared__ uint32_t s_valid_red[kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t nkeys = d_plan->num_keys;
    const uint64_t target = (num_rows < kFusedSampleTargetRows) ? num_rows : kFusedSampleTargetRows;
    const uint64_t step = (target > 1ULL && num_rows > target) ? ((num_rows - 1ULL) / (target - 1ULL)) : 1ULL;
    constexpr uint32_t kMask = kFusedSampleHtSlots - 1u;

    for (uint32_t i = tid; i < 512u; i += kFusedBlockThreads) s_ht[i] = 0u;
    for (uint32_t k = 0u; k < nkeys; ++k) s_last_seg[k * kFusedBlockThreads + tid] = kFusedEmptyRow;
    __syncthreads();

    const uint64_t total_threads = static_cast<uint64_t>(gridDim.x) * kFusedBlockThreads;
    const uint64_t per_thread = (target + total_threads - 1ULL) / total_threads;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * kFusedBlockThreads + tid;
    const uint64_t i_begin = gid * per_thread;
    const uint64_t i_end = (i_begin + per_thread < target) ? (i_begin + per_thread) : target;

    uint32_t local_valid = 0u;
    uint32_t local_ovf = 0u;
    uint32_t local_fb = 0u;
    uint64_t last_sat_h = 0ULL;
    bool has_last_sat = false;

    for (uint64_t i = i_begin; i < i_end; ++i) {
        uint64_t row = i * step;
        if (row >= num_rows) row = num_rows - 1ULL;
        if (d_global_filter != nullptr) {
            const uint64_t w = d_global_filter[row >> 6u];
            if (((w >> (row & 63u)) & 1ULL) == 0ULL) {
                if (w == 0ULL) continue;
                const uint64_t alt = (row & ~63ULL) + static_cast<uint64_t>(__ffsll(static_cast<long long>(w)) - 1);
                if (alt >= num_rows) continue;
                row = alt;
            }
        }
        uint64_t h = 0x243F6A8885A308D3ULL;
        bool row_ok = true;
        for (uint32_t k = 0u; k < nkeys; ++k) {
            uint64_t vk = 0ULL;
            bool okk = true;
            if (!SampleReadKeyDev(d_plan->keys[k], row, s_last_seg[k * kFusedBlockThreads + tid], vk, okk)) {
                local_fb = 1u;
                row_ok = false;
                break;
            }
            const uint64_t term = okk ? SampleSplitMix64(vk ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(k + 1u)))
                                      : (0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
            h = SampleSplitMix64(h ^ (term + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u)));
        }
        if (!row_ok) break;

        ++local_valid;
        if (has_last_sat && h == last_sat_h) continue;
        const uint32_t tag = (static_cast<uint32_t>(h >> 34u) | 1u) << 2u;
        uint32_t sl = static_cast<uint32_t>(h) & kMask;
        const uint32_t s_idx = sl & 511u;
        const uint32_t sat_word = tag | 3u;
        // Slots are shared across warps; a colliding publisher may replace
        // this tag at any time. The complete cache entry is one atomic word.
        if (atomicAdd(&s_ht[s_idx], 0u) == sat_word) {
            last_sat_h = h;
            has_last_sat = true;
            continue;
        }
        bool placed = false;
        for (uint32_t st = 0u; st < 64u; ++st) {
            // Read or claim a slot with the same atomic operation used by
            // all concurrent writers to the global frequency table.
            uint32_t cur = atomicCAS(&d_ht[sl], 0u, tag | 1u);
            if (cur == 0u) { placed = true; break; }
            if ((cur & ~3u) == tag) {
                while ((cur & 3u) < 3u) {
                    const uint32_t prev = atomicCAS(&d_ht[sl], cur, tag | ((cur & 3u) + 1u));
                    if (prev == cur) { cur = tag | ((cur & 3u) + 1u); break; }
                    cur = prev;
                }
                if ((cur & 3u) == 3u) {
                    atomicExch(&s_ht[s_idx], sat_word);
                    last_sat_h = h;
                    has_last_sat = true;
                }
                placed = true;
                break;
            }
            sl = (sl + 1u) & kMask;
        }
        if (!placed) local_ovf = 1u;
    }

    s_valid_red[tid] = local_valid;
    if (local_ovf != 0u) atomicOr(&d_out[4], 1u);
    if (local_fb != 0u) atomicOr(&d_out[5], 1u);
    __syncthreads();
    for (uint32_t s = kFusedBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_valid_red[tid] += s_valid_red[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_valid_red[0] != 0u) atomicAdd(&d_out[0], s_valid_red[0]);
}

__global__ void FusedSampleKeysNdvReduceKernel(const uint32_t *__restrict__ d_ht,
                                               uint32_t *__restrict__ d_out) {
    __shared__ uint32_t s_red[3u][kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint4 *ht4 = reinterpret_cast<const uint4 *>(d_ht);
    uint32_t dist = 0u, f1 = 0u, f2 = 0u;
    for (uint32_t i = tid; i < (kFusedSampleHtSlots >> 2u); i += kFusedBlockThreads) {
        const uint4 v = ht4[i];
        const uint32_t c0 = v.x & 3u, c1 = v.y & 3u, c2 = v.z & 3u, c3 = v.w & 3u;
        dist += static_cast<uint32_t>(c0 != 0u) + static_cast<uint32_t>(c1 != 0u) +
                static_cast<uint32_t>(c2 != 0u) + static_cast<uint32_t>(c3 != 0u);
        f1 += static_cast<uint32_t>(c0 == 1u) + static_cast<uint32_t>(c1 == 1u) +
              static_cast<uint32_t>(c2 == 1u) + static_cast<uint32_t>(c3 == 1u);
        f2 += static_cast<uint32_t>(c0 == 2u) + static_cast<uint32_t>(c1 == 2u) +
              static_cast<uint32_t>(c2 == 2u) + static_cast<uint32_t>(c3 == 2u);
    }
    s_red[0][tid] = dist;
    s_red[1][tid] = f1;
    s_red[2][tid] = f2;
    __syncthreads();
    for (uint32_t s = kFusedBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_red[0][tid] += s_red[0][tid + s];
            s_red[1][tid] += s_red[1][tid + s];
            s_red[2][tid] += s_red[2][tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_out[1] = s_red[0][0];
        d_out[2] = s_red[1][0];
        d_out[3] = s_red[2][0];
    }
}

} // namespace

void LaunchFusedA0Finalize(hipStream_t stream,
                           const FusedA0FinalPlan *d_fplan,
                           const StageA0Partial *d_partials,
                           uint32_t num_blocks,
                           uint32_t *d_any_null,
                           uint32_t *d_overflow) {
    FusedA0FinalizeKernel<<<1u, kFusedBlockThreads, 0, stream>>>(
        d_fplan, d_partials, num_blocks, d_any_null, d_overflow);
}

void LaunchFusedBCountOccupied(hipStream_t stream, uint32_t grid,
                               const uint64_t *d_ht_k0,
                               const uint32_t *d_ht_rep,
                               uint64_t ht_cap, uint32_t extra_slots, uint8_t key_words,
                               uint32_t *d_count) {
    FusedBCountOccupiedKernel<<<grid, kFusedBlockThreads, 0, stream>>>(
        d_ht_k0, d_ht_rep, ht_cap, extra_slots, key_words, d_count);
}

void LaunchFusedBCompactSlots(hipStream_t stream, uint32_t grid,
                              const uint64_t *d_ht_k0,
                              const uint32_t *d_ht_rep,
                              uint64_t ht_cap, uint32_t extra_slots, uint8_t key_words,
                              uint32_t *d_occ_slots, uint32_t *d_cursor) {
    FusedBCompactSlotsKernel<<<grid, kFusedBlockThreads, 0, stream>>>(
        d_ht_k0, d_ht_rep, ht_cap, extra_slots, key_words, d_occ_slots, d_cursor);
}

void LaunchFusedBFinalizeFromSlots(hipStream_t stream, uint32_t grid,
                                   const FusedBFinalPlan *d_fplan,
                                   const uint32_t *d_occ_slots,
                                   const uint64_t *d_ht_k0,
                                   const uint64_t *d_ht_k1,
                                   const uint64_t *d_ht_k2,
                                   const uint32_t *d_ht_rep,
                                   uint64_t ht_cap, uint64_t out_groups,
                                   uint32_t *d_rep_out,
                                   uint32_t *d_key_null,
                                   uint32_t *d_agg_null,
                                   uint32_t *d_overflow) {
    FusedBFinalizeFromSlotsKernel<<<grid, kFusedBlockThreads, 0, stream>>>(
        d_fplan, d_occ_slots, d_ht_k0, d_ht_k1, d_ht_k2, d_ht_rep, ht_cap, out_groups,
        d_rep_out, d_key_null, d_agg_null, d_overflow);
}

void LaunchFusedSampleKeysNdv(hipStream_t stream,
                              const FusedSamplePlan *d_plan,
                              const uint64_t *d_global_filter,
                              uint64_t num_rows,
                              uint32_t *d_ht,
                              uint32_t *d_out) {
    const uint64_t target = (num_rows < kFusedSampleTargetRows) ? num_rows : kFusedSampleTargetRows;
    if (target == 0ULL) return;
    const uint32_t probe_blocks = static_cast<uint32_t>(
        std::min<uint64_t>(16ULL, (target + kFusedBlockThreads - 1ULL) / kFusedBlockThreads));
    FusedSampleKeysNdvProbeKernel<<<probe_blocks, kFusedBlockThreads, 0, stream>>>(
        d_plan, d_global_filter, num_rows, d_ht, d_out);
    FusedSampleKeysNdvReduceKernel<<<1u, kFusedBlockThreads, 0, stream>>>(d_ht, d_out);
}

void LaunchFusedDictKeyLens(hipStream_t stream, uint32_t grid,
                            const uint32_t *d_codes, uint64_t out_groups,
                            const uint32_t *d_dict_off, const uint32_t *d_dict_len,
                            uint32_t dict_cardinality, uint8_t code_zero_is_empty,
                            uint32_t *d_lens_scan, uint32_t *d_out_lens,
                            FusedDictKeyStatusDev *d_status) {
    FusedDictKeyLensKernel<<<grid, kFusedBlockThreads, 0, stream>>>(
        d_codes, out_groups, d_dict_off, d_dict_len, dict_cardinality, code_zero_is_empty,
        d_lens_scan, d_out_lens, d_status);
}

void LaunchFusedDictKeyCopy(hipStream_t stream, uint32_t grid,
                            const uint32_t *d_codes, uint64_t out_groups,
                            const uint8_t *d_dict_bytes, const uint32_t *d_dict_off,
                            const uint32_t *d_lens_scan, const uint32_t *d_out_offs,
                            uint32_t dict_cardinality, uint8_t code_zero_is_empty,
                            uint8_t *d_out_data) {
    FusedDictKeyCopyKernel<<<grid, kFusedBlockThreads, 0, stream>>>(
        d_codes, out_groups, d_dict_bytes, d_dict_off, d_lens_scan, d_out_offs,
        dict_cardinality, code_zero_is_empty, d_out_data);
}

FusedSampleNdvOutcome EvaluateSampleNdvCounters(const uint32_t h_res[6], uint64_t max_b3_ndv) {
    FusedSampleNdvOutcome out{};
    const uint32_t s_valid = h_res[0], s_dist = h_res[1], s_f1 = h_res[2], s_f2 = h_res[3];
    const uint32_t s_ovf = h_res[4], s_fb = h_res[5];
    if (s_fb != 0u) return out;
    out.ok = true;
    if (s_ovf != 0u) {
        out.high_card = true;
        return out;
    }
    if (s_valid == 0u || s_dist == 0u) {
        out.est_ndv = 64ULL;
        return out;
    }

    // Chao1 lower-bound NDV estimate on strided samples.
    uint64_t chao1 = static_cast<uint64_t>(s_dist);
    if (s_f1 > 0u) {
        chao1 += (static_cast<uint64_t>(s_f1) * static_cast<uint64_t>(s_f1)) /
                 (2ULL * std::max<uint64_t>(1ULL, static_cast<uint64_t>(s_f2)));
    }

    const uint64_t cap = std::max<uint64_t>(65536ULL, max_b3_ndv);
    if (cap <= 65536ULL) {
        if (s_valid >= 256u &&
            static_cast<uint64_t>(s_dist) * 1000ULL >= static_cast<uint64_t>(s_valid) * 955ULL) {
            out.high_card = true;
            return out;
        }
        if (s_valid >= 256u &&
            static_cast<uint64_t>(s_f1) * 100ULL > static_cast<uint64_t>(s_valid) * 70ULL &&
            chao1 > 98304ULL) {
            out.high_card = true;
            return out;
        }
    } else if (s_valid >= 256u) {
        const bool all_unique = (s_dist == s_valid) ||
                                (s_f2 == 0u && static_cast<uint64_t>(s_f1) * 100ULL >=
                                                   static_cast<uint64_t>(s_valid) * 90ULL);
        const bool ultra_sparse =
            (static_cast<uint64_t>(s_dist) * 1000ULL >= static_cast<uint64_t>(s_valid) * 997ULL);
        if (all_unique || ultra_sparse || chao1 > cap) {
            out.high_card = true;
            return out;
        }
    }

    uint64_t est = std::max<uint64_t>(static_cast<uint64_t>(s_dist), chao1);
    if (est < 1ULL) est = 1ULL;
    if (est > cap) est = cap;
    out.est_ndv = est;
    return out;
}

} // namespace tenzza::jit::detail
