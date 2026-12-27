// SPDX-License-Identifier: Apache-2.0
// GPU device kernels, packed payload structs, and scalar helpers for
// L2-Radix Partitioned Aggregation + 64-bit/256-bit Bitmask Distinct.
// Included exclusively by engine/ops/agg/agg_l2_radix_bitmask.hip.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "tenzza_agg_api.h"
#include "expr/tiny_alu_device.hpp"
#include "ops/agg/grouped_agg_internal.hpp"
#include "common/fusion_and_vm/fusion_axes.hpp"
#include "runtime/device_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tenzza::agg {
namespace {

constexpr uint32_t kBmMaxWordsPerGroup = 32u;
constexpr uint32_t kBmMinParts = 16u;
constexpr uint32_t kBmMaxParts = 512u;
constexpr uint32_t kBmMaxHistBlocks = 1024u;
constexpr uint32_t kBmSampleRows = 65536u;
constexpr uint32_t kBmSampleCap = 131072u;
constexpr uint32_t kBmSampleMask = kBmSampleCap - 1u;

struct BmAggSlot { uint64_t lo; int64_t hi; uint64_t count; };

struct BmDistinctHintDev {
    int64_t min_val, max_val;
    uint32_t agg_index;
    uint16_t max_span, word_offset;
    uint8_t is_signed, has_expr, has_filter, _pad;
    tenzza::expr::CompressedFixedColDev col;
    const uint64_t *filter_bits;
    const tenzza::expr::tiny::TinyAluProgV2 *tiny_expr;
};

struct BmStdAggDev {
    int32_t agg_op;
    uint32_t agg_index;
    uint8_t in_dtype, out_dtype, is_int_avg, has_expr, has_filter, _pad[3];
    tenzza::expr::CompressedFixedColDev col;
    const uint64_t *filter_bits;
    const tenzza::expr::tiny::TinyAluProgV2 *tiny_expr;
};

struct BmKeyColDev {
    uint8_t dtype, has_expr, _pad[6];
    tenzza::expr::CompressedFixedColDev col;
    const tenzza::expr::tiny::TinyAluProgV2 *tiny_expr;
};

struct BmPlanDev {
    uint32_t num_keys, num_aggs, num_std_aggs, num_hints, total_bm_words;
    int32_t key_mode; // 0=ungrouped, 1=1-key fixed, 2=2-key fixed, 3=1-key ShortStrKey128
    const uint64_t *global_filter;
    BmKeyColDev fkeys[2];
    GaggDeviceCol str_key_col;
    BmStdAggDev std_aggs[TENZZA_AGG_MAX_AGGS];
    BmDistinctHintDev hints[TENZZA_AGG_MAX_AGGS];
};

struct BmOutViewsDev {
    uint64_t capacity_groups;
    uint32_t *d_rep_out;
    uint8_t has_out_keys, _pad[7];
    void *out_key_data[2];
    uint64_t *out_key_valid[2];
    void *out_agg_data[TENZZA_AGG_MAX_AGGS];
    uint64_t *out_agg_valid[TENZZA_AGG_MAX_AGGS];
    uint8_t out_agg_dtype[TENZZA_AGG_MAX_AGGS];
};

__device__ __forceinline__ uint64_t BmScalarToOrderKey64(uint8_t dt, uint64_t raw) {
    if (tenzza::expr::IsSignedIntDType(dt)) {
        return tenzza::runtime::semantics::CanonicalKeyCodec<int64_t>::Encode(
            static_cast<int64_t>(raw));
    }
    if (dt == TENZZA_DTYPE_F32) {
        return static_cast<uint64_t>(tenzza::runtime::semantics::CanonicalKeyCodec<float>::Encode(
            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    }
    if (dt == TENZZA_DTYPE_F64) {
        return tenzza::runtime::semantics::CanonicalKeyCodec<double>::Encode(
            tenzza::runtime::semantics::BitsToDouble(raw));
    }
    return raw;
}

__device__ __forceinline__ uint64_t BmOrderKey64ToScalar(uint8_t dt, uint64_t key) {
    if (tenzza::expr::IsSignedIntDType(dt)) {
        return static_cast<uint64_t>(
            tenzza::runtime::semantics::CanonicalKeyCodec<int64_t>::Decode(key));
    }
    if (dt == TENZZA_DTYPE_F32) {
        return static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(
            tenzza::runtime::semantics::CanonicalKeyCodec<float>::Decode(
                static_cast<uint32_t>(key))));
    }
    if (dt == TENZZA_DTYPE_F64) {
        return tenzza::runtime::semantics::DoubleToBits(
            tenzza::runtime::semantics::CanonicalKeyCodec<double>::Decode(key));
    }
    return key;
}

__device__ __forceinline__ uint64_t BmMinMaxOrderKey64ToScalar(uint8_t dt, uint64_t key,
                                                               uint64_t tag) {
    if (tenzza::runtime::semantics::MinMaxZeroTag::IsFirstSeenNegZeroForKey(dt, key, tag)) {
        if (dt == TENZZA_DTYPE_F32) {
            return static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(
                tenzza::runtime::semantics::NegZeroF32()));
        }
        if (dt == TENZZA_DTYPE_F64) {
            return tenzza::runtime::semantics::DoubleToBits(
                tenzza::runtime::semantics::NegZeroF64());
        }
    }
    return BmOrderKey64ToScalar(dt, key);
}

__device__ __forceinline__ void BmStoreScalarOut(void *dst, uint8_t dt, uint64_t idx, uint64_t raw) {
    switch (dt) {
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(raw); break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(raw); break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(raw); break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(raw); break;
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(raw); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(raw); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(raw); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[idx] = raw; break;
    case TENZZA_DTYPE_F32:  static_cast<float *>(dst)[idx] = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw)); break;
    case TENZZA_DTYPE_F64:  static_cast<double *>(dst)[idx] = tenzza::runtime::semantics::BitsToDouble(raw); break;
    default: break;
    }
}

__device__ __forceinline__ void BmAtomicAddI128(uint64_t *lo_ptr, int64_t *hi_ptr, uint64_t alo, int64_t ahi) {
    const uint64_t old_lo = AtomicAddU64(lo_ptr, alo);
    const int64_t dh = ahi + ((old_lo + alo < old_lo) ? 1LL : 0LL);
    if (dh != 0LL) AtomicAddU64(reinterpret_cast<uint64_t *>(hi_ptr), static_cast<uint64_t>(dh));
}

__device__ __forceinline__ bool BmLoadVal64(uint8_t has_expr, const tenzza::expr::tiny::TinyAluProgV2 *tp,
                                            const tenzza::expr::CompressedFixedColDev &col, uint64_t row,
                                            uint64_t &raw, bool &valid, uint32_t *d_comp_fb,
                                            uint32_t *d_expr_ovf) {
    raw = 0ULL;
    valid = false;
    bool ovf = false, fb = false;
    if (has_expr != 0u && tp != nullptr) {
        tenzza::expr::tiny::EvalTinyAluProgV2Dev(*tp, row, nullptr, raw, valid, ovf, fb);
        if (ovf) { if (d_expr_ovf) atomicOr(d_expr_ovf, 1u); return false; }
        if (fb)  { if (d_comp_fb)  atomicOr(d_comp_fb, 1u);  return false; }
    } else {
        tenzza::expr::LoadCompressedFixedScalar64Dev(col, 0u, row, nullptr, raw, valid, fb);
        if (fb) { if (d_comp_fb) atomicOr(d_comp_fb, 1u); return false; }
    }
    return true;
}

__device__ __forceinline__ bool BmComputeDistinctOffset(const BmDistinctHintDev &hd, uint64_t raw,
                                                        uint32_t &off_out, uint32_t *d_oor) {
    uint64_t off64 = 0ULL;
    if (hd.is_signed != 0u) {
        const int64_t sv = static_cast<int64_t>(raw);
        if (sv < hd.min_val || sv > hd.max_val) { atomicOr(d_oor, 1u); return false; }
        off64 = static_cast<uint64_t>(sv) - static_cast<uint64_t>(hd.min_val);
    } else {
        const uint64_t umin = static_cast<uint64_t>(hd.min_val);
        const uint64_t umax = static_cast<uint64_t>(hd.max_val);
        if (raw < umin || raw > umax) { atomicOr(d_oor, 1u); return false; }
        off64 = raw - umin;
    }
    if (off64 >= static_cast<uint64_t>(hd.max_span)) { atomicOr(d_oor, 1u); return false; }
    off_out = static_cast<uint32_t>(off64);
    return true;
}

__device__ __forceinline__ bool BmTryPackGaggVarcharShort128(const GaggDeviceCol &col, uint64_t row,
                                                             tenzza::common::fusion::ShortStrKey128 &out,
                                                             uint32_t *d_str_overflow) {
    if (col.is_flex_varchar == 0u) {
        if (col.has_nulls != 0u && !RowIsValid(col.valid_bits, row)) {
            out = tenzza::common::fusion::MakeShortStrNull();
            return true;
        }
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        GetVarcharSpan(col, row, ptr, len);
        if (!tenzza::common::fusion::PackShortStrKey128(ptr, len, true, out)) {
            if (d_str_overflow) atomicOr(d_str_overflow, 1u);
            return false;
        }
        return true;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = ReadGaggFlexStrRowDev(*col.d_flex, row, sym, slen);
    if (sp.is_null != 0u) { out = tenzza::common::fusion::MakeShortStrNull(); return true; }
    if (sp.is_fsst == 0u) {
        if (!tenzza::common::fusion::PackShortStrKey128(sp.ptr, sp.len, true, out)) {
            if (d_str_overflow) atomicOr(d_str_overflow, 1u);
            return false;
        }
        return true;
    }
    uint8_t buf[16];
    uint32_t filled = 0u;
    for (uint32_t i = 0u; i < sp.len;) {
        const uint8_t c = sp.ptr[i];
        if (c == 0xFFu) {
            if (i + 1u >= sp.len) break;
            if (filled >= tenzza::common::fusion::kShortStrMaxBytes) { if (d_str_overflow) atomicOr(d_str_overflow, 1u); return false; }
            buf[filled++] = sp.ptr[i + 1u];
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L; ++k) {
                if (filled >= tenzza::common::fusion::kShortStrMaxBytes) { if (d_str_overflow) atomicOr(d_str_overflow, 1u); return false; }
                buf[filled++] = static_cast<uint8_t>(w & 0xFFULL);
                w >>= 8u;
            }
            i += 1u;
        }
    }
    (void)tenzza::common::fusion::PackShortStrKey128(buf, filled, true, out);
    return true;
}

__device__ __forceinline__ bool BmLoadFixedKey(const BmKeyColDev &kc, uint64_t row, uint64_t &ord_out,
                                               bool &valid_out, uint32_t *d_comp_fb, uint32_t *d_expr_ovf) {
    uint64_t raw = 0ULL;
    if (!BmLoadVal64(kc.has_expr, kc.tiny_expr, kc.col, row, raw, valid_out, d_comp_fb, d_expr_ovf)) return false;
    ord_out = valid_out ? BmScalarToOrderKey64(kc.dtype, raw) : 0ULL;
    return true;
}

__device__ __forceinline__ bool BmExtractRowKey(const BmPlanDev &p, uint64_t row, uint64_t &k0,
                                                uint64_t &k1, uint8_t &nmask, uint64_t &h64,
                                                uint32_t *d_comp_fb, uint32_t *d_expr_ovf,
                                                uint32_t *d_str_ovf) {
    k0 = 0ULL; k1 = 0ULL; nmask = 0u;
    if (p.key_mode == 1) {
        bool v0 = false;
        if (!BmLoadFixedKey(p.fkeys[0], row, k0, v0, d_comp_fb, d_expr_ovf)) return false;
        nmask = v0 ? 0u : 1u;
        h64 = v0 ? SplitMix64(k0) : 0xD1B54A32D192ED03ULL;
    } else if (p.key_mode == 2) {
        bool v0 = false, v1 = false;
        if (!BmLoadFixedKey(p.fkeys[0], row, k0, v0, d_comp_fb, d_expr_ovf)) return false;
        if (!BmLoadFixedKey(p.fkeys[1], row, k1, v1, d_comp_fb, d_expr_ovf)) return false;
        nmask = static_cast<uint8_t>((v0 ? 0u : 1u) | (v1 ? 0u : 2u));
        uint64_t h = CombineHash64(0x243F6A8885A308D3ULL, v0 ? SplitMix64(k0) : 0xD1B54A32D192ED03ULL);
        h = CombineHash64(h, v1 ? SplitMix64(k1) : 0x94D049BB133111EBULL);
        h64 = (h == 0ULL) ? 1ULL : h;
    } else if (p.key_mode == 3) {
        tenzza::common::fusion::ShortStrKey128 sk{};
        if (!BmTryPackGaggVarcharShort128(p.str_key_col, row, sk, d_str_ovf)) return false;
        k0 = sk.hi; k1 = sk.lo;
        nmask = tenzza::common::fusion::ShortStrKey128IsNull(sk) ? 1u : 0u;
        h64 = tenzza::common::fusion::ShortStrKey128Hash(sk);
        if (h64 == 0ULL) h64 = 1ULL;
    } else {
        h64 = 1ULL;
    }
    return true;
}

__device__ __forceinline__ void BmInitStdSlots(const BmPlanDev &p, BmAggSlot *slots) {
    for (uint32_t s = 0u; s < p.num_std_aggs; ++s) {
        slots[s].count = 0ULL;
        slots[s].hi = 0LL;
        slots[s].lo = (p.std_aggs[s].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    }
}

__device__ __forceinline__ void BmAccumStdToSlotAtomic(const BmPlanDev &p, uint64_t row, BmAggSlot *slots,
                                                       uint32_t *d_comp_fb, uint32_t *d_expr_ovf) {
    for (uint32_t s = 0u; s < p.num_std_aggs; ++s) {
        const BmStdAggDev &sa = p.std_aggs[s];
        if (sa.has_filter != 0u && sa.filter_bits != nullptr && !RowIsValid(sa.filter_bits, row)) continue;
        if (sa.agg_op == TENZZA_AGG_OP_COUNT_STAR) { AtomicAddU64(&slots[s].count, 1ULL); continue; }
        uint64_t raw = 0ULL;
        bool valid = false;
        if (!BmLoadVal64(sa.has_expr, sa.tiny_expr, sa.col, row, raw, valid, d_comp_fb, d_expr_ovf) || !valid) continue;
        AtomicAddU64(&slots[s].count, 1ULL);
        if (sa.agg_op == TENZZA_AGG_OP_COUNT) continue;
        if (sa.agg_op == TENZZA_AGG_OP_SUM_I128 || (sa.agg_op == TENZZA_AGG_OP_AVG && sa.is_int_avg != 0u)) {
            const int64_t ahi = (tenzza::expr::IsSignedIntDType(sa.in_dtype) && static_cast<int64_t>(raw) < 0LL) ? -1LL : 0LL;
            BmAtomicAddI128(&slots[s].lo, &slots[s].hi, raw, ahi);
        } else if (sa.agg_op == TENZZA_AGG_OP_SUM_F64 || sa.agg_op == TENZZA_AGG_OP_AVG) {
            AtomicAddF64(reinterpret_cast<double *>(&slots[s].lo), tenzza::expr::Scalar64ToDouble(sa.in_dtype, raw));
        } else if (sa.agg_op == TENZZA_AGG_OP_MIN) {
            AtomicMinU64(&slots[s].lo, BmScalarToOrderKey64(sa.in_dtype, raw));
            AtomicUpdateMinMaxTag(reinterpret_cast<uint64_t *>(&slots[s].hi),
                                  EncodeInlineScalarMinMaxTag(sa.in_dtype, raw, row));
        } else if (sa.agg_op == TENZZA_AGG_OP_MAX) {
            AtomicMaxU64(&slots[s].lo, BmScalarToOrderKey64(sa.in_dtype, raw));
            AtomicUpdateMinMaxTag(reinterpret_cast<uint64_t *>(&slots[s].hi),
                                  EncodeInlineScalarMinMaxTag(sa.in_dtype, raw, row));
        }
    }
}

__device__ __forceinline__ void BmAccumDistinctToSlot(const BmPlanDev &p, uint64_t row, uint64_t *bm_base,
                                                      uint32_t *d_oor, uint32_t *d_comp_fb, uint32_t *d_expr_ovf) {
    for (uint32_t h = 0u; h < p.num_hints; ++h) {
        const BmDistinctHintDev &hd = p.hints[h];
        if (hd.has_filter != 0u && hd.filter_bits != nullptr && !RowIsValid(hd.filter_bits, row)) continue;
        uint64_t raw = 0ULL;
        bool valid = false;
        if (!BmLoadVal64(hd.has_expr, hd.tiny_expr, hd.col, row, raw, valid, d_comp_fb, d_expr_ovf) || !valid) continue;
        uint32_t off = 0u;
        if (!BmComputeDistinctOffset(hd, raw, off, d_oor)) continue;
        if (hd.max_span == 64u) tenzza::common::fusion::BitmaskDistinctSet64(bm_base + hd.word_offset, off);
        else tenzza::common::fusion::BitmaskDistinctSet256(bm_base + hd.word_offset, off);
    }
}

__global__ void BmInitSlotsKernel(const BmPlanDev *d_plan, uint64_t num_slots, BmAggSlot *d_std_slots) {
    const BmPlanDev &p = *d_plan;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < num_slots; sl += stride) {
        BmInitStdSlots(p, d_std_slots + sl * p.num_std_aggs);
    }
}

__global__ void BmUngroupedKernel(const BmPlanDev *d_plan, uint64_t row_count, BmAggSlot *d_std_out,
                                  uint64_t *d_bm_out, uint32_t *d_flags) {
    const BmPlanDev &p = *d_plan;
    __shared__ uint64_t s_bm[kBmMaxWordsPerGroup];
    const uint32_t tid = threadIdx.x;
    for (uint32_t w = tid; w < p.total_bm_words && w < kBmMaxWordsPerGroup; w += kBlockThreads) s_bm[w] = 0ULL;
    __syncthreads();

    BmAggSlot loc_std[TENZZA_AGG_MAX_AGGS];
    BmInitStdSlots(p, loc_std);
    uint64_t loc_bm[kBmMaxWordsPerGroup];
    for (uint32_t w = 0u; w < p.total_bm_words && w < kBmMaxWordsPerGroup; ++w) loc_bm[w] = 0ULL;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < row_count; r += stride) {
        if (p.global_filter != nullptr && !RowIsValid(p.global_filter, r)) continue;
        for (uint32_t s = 0u; s < p.num_std_aggs; ++s) {
            const BmStdAggDev &sa = p.std_aggs[s];
            if (sa.has_filter != 0u && sa.filter_bits != nullptr && !RowIsValid(sa.filter_bits, r)) continue;
            if (sa.agg_op == TENZZA_AGG_OP_COUNT_STAR) { ++loc_std[s].count; continue; }
            uint64_t raw = 0ULL; bool valid = false;
            if (!BmLoadVal64(sa.has_expr, sa.tiny_expr, sa.col, r, raw, valid, &d_flags[1], &d_flags[2]) || !valid) continue;
            ++loc_std[s].count;
            if (sa.agg_op == TENZZA_AGG_OP_COUNT) continue;
            if (sa.agg_op == TENZZA_AGG_OP_SUM_I128 || (sa.agg_op == TENZZA_AGG_OP_AVG && sa.is_int_avg != 0u)) {
                const int64_t ahi = (tenzza::expr::IsSignedIntDType(sa.in_dtype) && static_cast<int64_t>(raw) < 0LL) ? -1LL : 0LL;
                const uint64_t nlo = loc_std[s].lo + raw;
                loc_std[s].hi += ahi + ((nlo < loc_std[s].lo) ? 1LL : 0LL);
                loc_std[s].lo = nlo;
            } else if (sa.agg_op == TENZZA_AGG_OP_SUM_F64 || sa.agg_op == TENZZA_AGG_OP_AVG) {
                const double cur = tenzza::runtime::semantics::BitsToDouble(loc_std[s].lo);
                loc_std[s].lo = tenzza::runtime::semantics::DoubleToBits(
                    tenzza::runtime::semantics::CanonicalizeF64(cur + tenzza::expr::Scalar64ToDouble(sa.in_dtype, raw)));
            } else if (sa.agg_op == TENZZA_AGG_OP_MIN) {
                const uint64_t ok = BmScalarToOrderKey64(sa.in_dtype, raw);
                if (ok < loc_std[s].lo) loc_std[s].lo = ok;
                const uint64_t tag = EncodeInlineScalarMinMaxTag(sa.in_dtype, raw, r);
                if (tag > static_cast<uint64_t>(loc_std[s].hi)) loc_std[s].hi = static_cast<int64_t>(tag);
            } else if (sa.agg_op == TENZZA_AGG_OP_MAX) {
                const uint64_t ok = BmScalarToOrderKey64(sa.in_dtype, raw);
                if (ok > loc_std[s].lo) loc_std[s].lo = ok;
                const uint64_t tag = EncodeInlineScalarMinMaxTag(sa.in_dtype, raw, r);
                if (tag > static_cast<uint64_t>(loc_std[s].hi)) loc_std[s].hi = static_cast<int64_t>(tag);
            }
        }
        for (uint32_t h = 0u; h < p.num_hints; ++h) {
            const BmDistinctHintDev &hd = p.hints[h];
            if (hd.has_filter != 0u && hd.filter_bits != nullptr && !RowIsValid(hd.filter_bits, r)) continue;
            uint64_t raw = 0ULL; bool valid = false;
            if (!BmLoadVal64(hd.has_expr, hd.tiny_expr, hd.col, r, raw, valid, &d_flags[1], &d_flags[2]) || !valid) continue;
            uint32_t off = 0u;
            if (!BmComputeDistinctOffset(hd, raw, off, &d_flags[0])) continue;
            const uint32_t widx = hd.word_offset + (off >> 6u);
            if (widx < kBmMaxWordsPerGroup) loc_bm[widx] |= (1ULL << (off & 63u));
            else tenzza::common::fusion::AtomicOrU64(d_bm_out + widx, 1ULL << (off & 63u));
        }
    }
    for (uint32_t w = 0u; w < p.total_bm_words && w < kBmMaxWordsPerGroup; ++w) {
        if (loc_bm[w] != 0ULL) tenzza::common::fusion::AtomicOrU64(&s_bm[w], loc_bm[w]);
    }
    __syncthreads();
    for (uint32_t w = tid; w < p.total_bm_words && w < kBmMaxWordsPerGroup; w += kBlockThreads) {
        if (s_bm[w] != 0ULL) tenzza::common::fusion::AtomicOrU64(&d_bm_out[w], s_bm[w]);
    }
    for (uint32_t s = 0u; s < p.num_std_aggs; ++s) {
        if (loc_std[s].count == 0ULL) continue;
        AtomicAddU64(&d_std_out[s].count, loc_std[s].count);
        const int32_t op = p.std_aggs[s].agg_op;
        if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && p.std_aggs[s].is_int_avg != 0u)) {
            BmAtomicAddI128(&d_std_out[s].lo, &d_std_out[s].hi, loc_std[s].lo, loc_std[s].hi);
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
            AtomicAddF64(reinterpret_cast<double *>(&d_std_out[s].lo),
                         tenzza::runtime::semantics::BitsToDouble(loc_std[s].lo));
        } else if (op == TENZZA_AGG_OP_MIN) {
            AtomicMinU64(&d_std_out[s].lo, loc_std[s].lo);
            AtomicUpdateMinMaxTag(reinterpret_cast<uint64_t *>(&d_std_out[s].hi),
                                  static_cast<uint64_t>(loc_std[s].hi));
        } else if (op == TENZZA_AGG_OP_MAX) {
            AtomicMaxU64(&d_std_out[s].lo, loc_std[s].lo);
            AtomicUpdateMinMaxTag(reinterpret_cast<uint64_t *>(&d_std_out[s].hi),
                                  static_cast<uint64_t>(loc_std[s].hi));
        }
    }
}

__global__ void BmSampleNdvKernel(const BmPlanDev *d_plan, uint64_t row_count, uint64_t step,
                                  uint64_t *d_ht, uint32_t *d_cnt, uint32_t *d_stats, uint32_t *d_flags) {
    const BmPlanDev &p = *d_plan;
    __shared__ uint32_t s_v[kBlockThreads], s_d[kBlockThreads], s_g[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t s_idx = blockIdx.x * kBlockThreads + tid;
    uint32_t lv = 0u, ld = 0u, lg = 0u;
    if (s_idx < kBmSampleRows) {
        const uint64_t r = static_cast<uint64_t>(s_idx) * step;
        if (r < row_count && (p.global_filter == nullptr || RowIsValid(p.global_filter, r))) {
            uint64_t k0 = 0ULL, k1 = 0ULL, h64 = 0ULL; uint8_t nm = 0u;
            if (BmExtractRowKey(p, r, k0, k1, nm, h64, &d_flags[1], &d_flags[2], &d_flags[3])) {
                lv = 1u;
                if (h64 == 0ULL) h64 = 1ULL;
                uint32_t sl = static_cast<uint32_t>(h64) & kBmSampleMask;
                for (uint32_t probe = 0u; probe < 4u; ++probe) {
                    uint64_t cur = AtomicLoadAcquireU64(&d_ht[sl]);
                    if (cur == 0ULL) {
                        const uint64_t prev = AtomicCasU64(&d_ht[sl], 0ULL, h64);
                        if (prev == 0ULL) { ld = 1u; cur = h64; } else cur = prev;
                    }
                    if (cur == h64) { if (atomicAdd(&d_cnt[sl], 1u) + 1u == 2u) lg = 1u; break; }
                    sl = (sl + 1u) & kBmSampleMask;
                }
            }
        }
    }
    s_v[tid] = lv; s_d[tid] = ld; s_g[tid] = lg;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { s_v[tid] += s_v[tid + s]; s_d[tid] += s_d[tid + s]; s_g[tid] += s_g[tid + s]; }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_v[0] != 0u) atomicAdd(&d_stats[0], s_v[0]);
        if (s_d[0] != 0u) atomicAdd(&d_stats[1], s_d[0]);
        if (s_g[0] != 0u) atomicAdd(&d_stats[2], s_g[0]);
    }
}


struct alignas(16) BmPackedRow16 {
    uint64_t key_ord;
    uint64_t payload; // bits[0..6]=bm_off (0..63, 0x7F=NULL), bit7=std_valid, bits[32..63]=std_raw32
};

__device__ __forceinline__ bool BmBuildPackedPayload(const BmPlanDev &p, uint64_t r,
                                                     uint64_t &key_ord_out, uint64_t &payload_out,
                                                     uint32_t *d_flags) {
    uint64_t k0 = 0ULL;
    bool k_ok = false;
    if (!BmLoadFixedKey(p.fkeys[0], r, k0, k_ok, &d_flags[1], &d_flags[2])) return false;
    if (!k_ok || k0 == kEmptyEntryU64) { atomicOr(&d_flags[1], 1u); return false; }
    uint64_t pay = 0ULL;
    key_ord_out = k0;

    const BmDistinctHintDev &h = p.hints[0];
    uint64_t dv = 0ULL;
    bool d_ok = false, d_fb = false;
    tenzza::expr::LoadCompressedFixedScalar64Dev(h.col, 0u, r, nullptr, dv, d_ok, d_fb);
    if (d_fb) { atomicOr(&d_flags[1], 1u); return false; }
    if (!d_ok) {
        pay |= 0x7FULL;
    } else {
        uint64_t off = 0ULL;
        if (h.is_signed != 0u) {
            const int64_t sv = static_cast<int64_t>(dv);
            if (sv < h.min_val || sv > h.max_val) { atomicOr(&d_flags[0], 1u); return false; }
            off = static_cast<uint64_t>(sv - h.min_val);
        } else {
            const uint64_t mn = static_cast<uint64_t>(h.min_val);
            const uint64_t mx = static_cast<uint64_t>(h.max_val);
            if (dv < mn || dv > mx) { atomicOr(&d_flags[0], 1u); return false; }
            off = dv - mn;
        }
        if (off >= static_cast<uint64_t>(h.max_span)) { atomicOr(&d_flags[0], 1u); return false; }
        pay |= (off & 0x3FULL);
    }

    if (p.num_std_aggs == 1u) {
        const BmStdAggDev &sa = p.std_aggs[0];
        if (sa.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            pay |= (1ULL << 7u);
        } else {
            uint64_t sv = 0ULL;
            bool s_ok = false;
            if (!BmLoadVal64(sa.has_expr, sa.tiny_expr, sa.col, r, sv, s_ok, &d_flags[1], &d_flags[2])) {
                return false;
            }
            if (s_ok) {
                if (sa.in_dtype == TENZZA_DTYPE_I64) {
                    const int64_t x = static_cast<int64_t>(sv);
                    if (x < static_cast<int64_t>(INT32_MIN) || x > static_cast<int64_t>(INT32_MAX)) {
                        atomicOr(&d_flags[1], 1u);
                        return false;
                    }
                } else if (sa.in_dtype == TENZZA_DTYPE_U64) {
                    if (sv > 0xFFFFFFFFULL) {
                        atomicOr(&d_flags[1], 1u);
                        return false;
                    }
                }
                pay |= (1ULL << 7u);
                pay |= (sv & 0xFFFFFFFFULL) << 32u;
            }
        }
    }
    payload_out = pay;
    return true;
}

template <bool kScatter>
__global__ void BmRadixPartPackedKernel(const BmPlanDev *d_plan, uint64_t row_count,
                                        uint32_t num_parts, uint32_t *d_hist_or_boff,
                                        BmPackedRow16 *d_part_packed, uint32_t *d_flags) {
    const BmPlanDev &p = *d_plan;
    __shared__ uint32_t s_bins[kBmMaxParts];
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_parts; b += kBlockThreads) {
        s_bins[b] = kScatter ? d_hist_or_boff[static_cast<size_t>(b) * gridDim.x + blockIdx.x] : 0u;
    }
    __syncthreads();

    const uint64_t per_blk = (row_count + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * per_blk;
    const uint64_t r_end = (r_beg + per_blk < row_count) ? (r_beg + per_blk) : row_count;
    const uint32_t pmask = num_parts - 1u;

    for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
        if (p.global_filter != nullptr && !RowIsValid(p.global_filter, r)) continue;
        if constexpr (!kScatter) {
            uint64_t k0 = 0ULL; bool k_ok = false;
            if (!BmLoadFixedKey(p.fkeys[0], r, k0, k_ok, &d_flags[1], &d_flags[2])) continue;
            const uint64_t h64 = k_ok ? SplitMix64(k0) : 0x9E3779B97F4A7C15ULL;
            atomicAdd(&s_bins[static_cast<uint32_t>(h64) & pmask], 1u);
        } else {
            uint64_t k0 = 0ULL, pay = 0ULL;
            if (!BmBuildPackedPayload(p, r, k0, pay, d_flags)) continue;
            const uint64_t h64 = SplitMix64(k0);
            const uint32_t pos = atomicAdd(&s_bins[static_cast<uint32_t>(h64) & pmask], 1u);
            d_part_packed[pos] = BmPackedRow16{k0, pay};
        }
    }
    if constexpr (!kScatter) {
        __syncthreads();
        for (uint32_t b = tid; b < num_parts; b += kBlockThreads) {
            d_hist_or_boff[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = s_bins[b];
        }
    }
}

__global__ void BmGroupedInsertPackedKernel(const BmPlanDev *d_plan,
                                            const BmPackedRow16 *d_part_packed,
                                            const uint32_t *d_part_off, uint32_t part_base,
                                            uint32_t batch_cnt, uint64_t ht_cap,
                                            uint64_t slot_stride, uint64_t *d_ht_main,
                                            BmAggSlot *d_std, uint64_t *d_bm, uint32_t *d_flags) {
    const BmPlanDev &p = *d_plan;
    const uint32_t b = blockIdx.y;
    if (b >= batch_cnt) return;
    const uint32_t part = part_base + b;
    const uint32_t beg = d_part_off[part];
    const uint32_t end = d_part_off[part + 1u];
    const uint64_t n = static_cast<uint64_t>(end - beg);
    if (n == 0ULL) return;

    uint64_t *ht_main = d_ht_main + static_cast<size_t>(b) * ht_cap;
    BmAggSlot *std_base = (p.num_std_aggs > 0u) ? (d_std + static_cast<size_t>(b) * slot_stride) : nullptr;
    uint64_t *bm_base = d_bm + static_cast<size_t>(b) * slot_stride;

    const uint64_t cap_mask = ht_cap - 1ULL;
    const uint64_t max_probe = (ht_cap < 512ULL) ? ht_cap : 512ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    const uint8_t std_op = (p.num_std_aggs == 1u) ? static_cast<uint8_t>(p.std_aggs[0].agg_op) : 0xFFu;
    const uint8_t std_dt = (p.num_std_aggs == 1u) ? p.std_aggs[0].in_dtype : 0u;
    const bool std_signed = (p.num_std_aggs == 1u) && tenzza::expr::IsSignedIntDType(std_dt);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_slot = 0ULL;

    for (uint64_t i = start; i < n; i += stride) {
        const BmPackedRow16 rec = d_part_packed[beg + i];
        const uint64_t k0 = rec.key_ord;
        const uint64_t pay = rec.payload;

        uint64_t slot = 0ULL;
        bool found = false;
        if (has_prev && prev_k0 == k0) {
            slot = prev_slot;
            found = true;
        } else {
            uint64_t pos = SplitMix64(k0) & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&ht_main[pos]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev = AtomicCasU64(&ht_main[pos], kEmptyEntryU64, k0);
                    if (prev == kEmptyEntryU64) { slot = pos; found = true; break; }
                    cur = prev;
                }
                if (cur == k0) { slot = pos; found = true; break; }
                pos = (pos + 1ULL) & cap_mask;
            }
        }
        if (!found) { atomicOr(&d_flags[4], 1u); return; }
        has_prev = true; prev_k0 = k0; prev_slot = slot;

        const uint32_t bm_off = static_cast<uint32_t>(pay & 0x7FULL);
        if (bm_off < 64u) {
            tenzza::common::fusion::BitmaskDistinctSet64(&bm_base[slot], bm_off);
        }
        if (std_base != nullptr) {
            const bool sv_ok = ((pay >> 7u) & 1ULL) != 0ULL;
            if (std_op == TENZZA_AGG_OP_COUNT_STAR) {
                AtomicAddU64(&std_base[slot].count, 1ULL);
            } else if (sv_ok) {
                if (std_op == TENZZA_AGG_OP_COUNT) {
                    AtomicAddU64(&std_base[slot].count, 1ULL);
                } else {
                    const uint32_t raw32 = static_cast<uint32_t>(pay >> 32u);
                    const uint64_t v64 = std_signed
                        ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw32)))
                        : static_cast<uint64_t>(raw32);
                    if (std_op == TENZZA_AGG_OP_SUM_I128) {
                        BmAtomicAddI128(&std_base[slot].lo, &std_base[slot].hi, v64,
                                        (std_signed && static_cast<int64_t>(v64) < 0LL) ? -1LL : 0LL);
                        AtomicAddU64(&std_base[slot].count, 1ULL);
                    } else if (std_op == TENZZA_AGG_OP_MIN) {
                        const uint64_t ord = BmScalarToOrderKey64(std_dt, v64);
                        AtomicMinU64(&std_base[slot].lo, ord);
                        AtomicAddU64(&std_base[slot].count, 1ULL);
                    } else if (std_op == TENZZA_AGG_OP_MAX) {
                        const uint64_t ord = BmScalarToOrderKey64(std_dt, v64);
                        AtomicMaxU64(&std_base[slot].lo, ord);
                        AtomicAddU64(&std_base[slot].count, 1ULL);
                    }
                }
            }
        }
    }
}

__global__ void BmCompactBatchPackedKernel(const BmPlanDev *d_plan, BmOutViewsDev ov,
                                           uint32_t batch_cnt, uint64_t ht_cap,
                                           uint64_t slot_stride, const uint64_t *d_ht_main,
                                           const BmAggSlot *d_std, const uint64_t *d_bm,
                                           uint32_t *d_meta, uint32_t *d_flags) {
    if (d_flags[4] != 0u) return;
    const BmPlanDev &p = *d_plan;
    const uint32_t b = blockIdx.y;
    if (b >= batch_cnt) return;
    const uint64_t *ht_main = d_ht_main + static_cast<size_t>(b) * ht_cap;
    const BmAggSlot *std_base = (p.num_std_aggs > 0u) ? (d_std + static_cast<size_t>(b) * slot_stride) : nullptr;
    const uint64_t *bm_base = d_bm + static_cast<size_t>(b) * slot_stride;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t s = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         s < ht_cap; s += stride) {
        const uint64_t k0 = ht_main[s];
        if (k0 == kEmptyEntryU64) continue;
        const uint32_t g = atomicAdd(&d_meta[0], 1u);
        if (static_cast<uint64_t>(g) >= ov.capacity_groups) continue;

        if (ov.has_out_keys != 0u) {
            BmStoreScalarOut(ov.out_key_data[0], p.fkeys[0].dtype, g,
                             BmOrderKey64ToScalar(p.fkeys[0].dtype, k0));
            if (ov.out_key_valid[0] != nullptr) {
                AtomicOrU64(&ov.out_key_valid[0][g >> 6u], 1ULL << (g & 63u));
            }
        }
        if (p.num_std_aggs == 1u) {
            const BmStdAggDev &sa = p.std_aggs[0];
            const uint32_t ai = sa.agg_index;
            const BmAggSlot st = std_base[s];
            void *dst = ov.out_agg_data[ai];
            uint64_t *vb = ov.out_agg_valid[ai];
            const uint8_t odt = sa.out_dtype;
            if (sa.agg_op == TENZZA_AGG_OP_COUNT_STAR || sa.agg_op == TENZZA_AGG_OP_COUNT) {
                if (odt == TENZZA_DTYPE_U64) static_cast<uint64_t *>(dst)[g] = st.count;
                else static_cast<int64_t *>(dst)[g] = static_cast<int64_t>(st.count);
                if (vb != nullptr) AtomicOrU64(&vb[g >> 6u], 1ULL << (g & 63u));
            } else if (st.count == 0ULL) {
                if (odt == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(dst)[g] = TenzzaI128{0ULL, 0LL};
                else BmStoreScalarOut(dst, odt, g, 0ULL);
                atomicOr(&d_meta[4u + ai], 1u);
            } else if (sa.agg_op == TENZZA_AGG_OP_SUM_I128) {
                if (odt == TENZZA_DTYPE_I128) {
                    static_cast<TenzzaI128 *>(dst)[g] = TenzzaI128{st.lo, st.hi};
                } else {
                    const int64_t sv = static_cast<int64_t>(st.lo);
                    if (st.hi != (sv >> 63)) atomicOr(&d_meta[1], 1u);
                    static_cast<int64_t *>(dst)[g] = sv;
                }
                if (vb != nullptr) AtomicOrU64(&vb[g >> 6u], 1ULL << (g & 63u));
            } else {
                BmStoreScalarOut(dst, odt, g, BmOrderKey64ToScalar(sa.in_dtype, st.lo));
                if (vb != nullptr) AtomicOrU64(&vb[g >> 6u], 1ULL << (g & 63u));
            }
        }
        const uint32_t bai = p.hints[0].agg_index;
        const uint64_t cnt = tenzza::common::fusion::BitmaskDistinctCount64(bm_base[s]);
        if (ov.out_agg_dtype[bai] == TENZZA_DTYPE_U64) {
            static_cast<uint64_t *>(ov.out_agg_data[bai])[g] = cnt;
        } else {
            static_cast<int64_t *>(ov.out_agg_data[bai])[g] = static_cast<int64_t>(cnt);
        }
        if (ov.out_agg_valid[bai] != nullptr) {
            AtomicOrU64(&ov.out_agg_valid[bai][g >> 6u], 1ULL << (g & 63u));
        }
    }
    (void)d_flags;
}

template <bool kScatter>
__global__ void BmRadixPartKernel(const BmPlanDev *d_plan, uint64_t row_count, uint32_t num_parts,
                                  uint32_t *d_hist_or_boff, uint32_t *d_part_rows, uint32_t *d_flags) {
    const BmPlanDev &p = *d_plan;
    __shared__ uint32_t s_bins[kBmMaxParts];
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_parts; b += kBlockThreads) {
        s_bins[b] = kScatter ? d_hist_or_boff[static_cast<size_t>(b) * gridDim.x + blockIdx.x] : 0u;
    }
    __syncthreads();

    const uint64_t per_blk = (row_count + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * per_blk;
    const uint64_t r_end = (r_beg + per_blk < row_count) ? (r_beg + per_blk) : row_count;
    const uint32_t pmask = num_parts - 1u;

    for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
        if (p.global_filter != nullptr && !RowIsValid(p.global_filter, r)) continue;
        uint64_t k0 = 0ULL, k1 = 0ULL, h64 = 0ULL; uint8_t nm = 0u;
        if (!BmExtractRowKey(p, r, k0, k1, nm, h64, &d_flags[1], &d_flags[2], &d_flags[3])) continue;
        const uint32_t pos = atomicAdd(&s_bins[static_cast<uint32_t>(h64) & pmask], 1u);
        if constexpr (kScatter) d_part_rows[pos] = static_cast<uint32_t>(r);
    }
    if constexpr (!kScatter) {
        __syncthreads();
        for (uint32_t b = tid; b < num_parts; b += kBlockThreads) {
            d_hist_or_boff[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = s_bins[b];
        }
    }
}

__global__ void BmExtractPartOffKernel(const uint32_t *d_boff, uint32_t num_parts,
                                       uint32_t hist_blocks, uint32_t *d_part_off) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p <= num_parts) d_part_off[p] = d_boff[static_cast<size_t>(p) * hist_blocks];
}

__device__ __forceinline__ bool BmKeysEqualByRep(const BmPlanDev &p, uint64_t k0, uint64_t k1,
                                                 uint8_t nmask, uint32_t rep_row, uint32_t *d_comp_fb,
                                                 uint32_t *d_expr_ovf, uint32_t *d_str_ovf) {
    uint64_t rk0 = 0ULL, rk1 = 0ULL, rh = 0ULL; uint8_t rnm = 0u;
    if (!BmExtractRowKey(p, rep_row, rk0, rk1, rnm, rh, d_comp_fb, d_expr_ovf, d_str_ovf)) return false;
    return (rnm == nmask) && (rk0 == k0) && (p.key_mode == 1 || rk1 == k1);
}

__global__ void BmGroupedInsertKernel(const BmPlanDev *d_plan, const uint32_t *d_part_rows_or_null,
                                      const uint32_t *d_part_off_or_null, uint32_t part_base,
                                      uint32_t batch_cnt, uint64_t single_row_count, uint64_t ht_cap,
                                      uint64_t slot_stride, uint64_t *d_ht_main, uint32_t *d_ht_rep,
                                      BmAggSlot *d_std_slots, uint64_t *d_bm_words, uint32_t *d_flags) {
    const BmPlanDev &p = *d_plan;
    const uint32_t bp = blockIdx.y;
    if (bp >= batch_cnt) return;
    const uint64_t r_beg = (d_part_off_or_null != nullptr) ? static_cast<uint64_t>(d_part_off_or_null[part_base + bp]) : 0ULL;
    const uint64_t r_end = (d_part_off_or_null != nullptr) ? static_cast<uint64_t>(d_part_off_or_null[part_base + bp + 1u]) : single_row_count;
    if (r_beg >= r_end) return;

    uint64_t *ht_main = d_ht_main + static_cast<size_t>(bp) * ht_cap;
    uint32_t *ht_rep = d_ht_rep + static_cast<size_t>(bp) * slot_stride;
    BmAggSlot *std_base = d_std_slots + static_cast<size_t>(bp) * slot_stride * p.num_std_aggs;
    uint64_t *bm_base = d_bm_words + static_cast<size_t>(bp) * slot_stride * p.total_bm_words;

    const uint64_t cap_mask = ht_cap - 1ULL;
    const uint64_t max_probe = (ht_cap < 1024ULL) ? ht_cap : 1024ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t cnt = r_end - r_beg;

    const bool track_min_rep =
        (p.key_mode >= 1 && IsFloatKeyDType(p.fkeys[0].dtype)) ||
        (p.key_mode == 2 && IsFloatKeyDType(p.fkeys[1].dtype));
    bool has_prev = false;
    uint64_t prev_k0 = 0ULL, prev_k1 = 0ULL, prev_slot = 0ULL;
    uint8_t prev_nm = 0u;

    for (uint64_t off = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; off < cnt; off += stride) {
        const uint32_t r = (d_part_rows_or_null != nullptr) ? d_part_rows_or_null[r_beg + off] : static_cast<uint32_t>(r_beg + off);
        if (d_part_rows_or_null == nullptr && p.global_filter != nullptr && !RowIsValid(p.global_filter, r)) continue;
        uint64_t k0 = 0ULL, k1 = 0ULL, h64 = 0ULL; uint8_t nm = 0u;
        if (!BmExtractRowKey(p, r, k0, k1, nm, h64, &d_flags[1], &d_flags[2], &d_flags[3])) continue;

        uint64_t slot = 0ULL;
        bool found = false;
        if (has_prev && nm == prev_nm && k0 == prev_k0 && (p.key_mode == 1 || k1 == prev_k1)) {
            slot = prev_slot; found = true;
            if (track_min_rep) AtomicMinInlineRep(&ht_rep[slot], r);
        } else if (p.key_mode == 1) {
            if (nm != 0u) {
                slot = ht_cap + 1ULL;
                tenzza::runtime::semantics::AtomicMinRepRow(&ht_rep[slot], r);
                found = true;
            } else if (k0 == kEmptyInlineKey) {
                slot = ht_cap;
                tenzza::runtime::semantics::AtomicMinRepRow(&ht_rep[slot], r);
                found = true;
            } else {
                uint64_t pos = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    uint64_t cur = AtomicLoadU64(&ht_main[pos]);
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev = AtomicCasU64(&ht_main[pos], kEmptyInlineKey, k0);
                        if (prev == kEmptyInlineKey || prev == k0) {
                            tenzza::runtime::semantics::AtomicMinRepRow(&ht_rep[pos], r);
                            slot = pos;
                            found = true;
                            break;
                        }
                        cur = prev;
                    }
                    if (cur == k0) {
                        if (track_min_rep) AtomicMinInlineRep(&ht_rep[pos], r);
                        slot = pos; found = true; break;
                    }
                    pos = (pos + 1ULL) & cap_mask;
                }
            }
        } else {
            const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
            const uint64_t cand = (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(r);
            uint64_t pos = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t ent = AtomicLoadAcquireU64(&ht_main[pos]);
                if (ent == kEmptyEntryU64) {
                    const uint64_t prev = AtomicCasU64(&ht_main[pos], kEmptyEntryU64, cand);
                    if (prev == kEmptyEntryU64) {
                        if (track_min_rep) AtomicMinInlineRep(&ht_rep[pos], r);
                        else ht_rep[pos] = r;
                        slot = pos; found = true; break;
                    }
                    ent = prev;
                }
                if (static_cast<uint32_t>(ent >> 33u) == tag31) {
                    const uint32_t rep_r = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
                    if (rep_r == r || BmKeysEqualByRep(p, k0, k1, nm, rep_r, &d_flags[1], &d_flags[2], &d_flags[3])) {
                        if (track_min_rep) AtomicMinInlineRep(&ht_rep[pos], r);
                        slot = pos; found = true; break;
                    }
                }
                pos = (pos + 1ULL) & cap_mask;
            }
        }

        if (!found) { atomicOr(&d_flags[4], 1u); return; }
        has_prev = true; prev_k0 = k0; prev_k1 = k1; prev_nm = nm; prev_slot = slot;
        if (p.num_std_aggs > 0u) BmAccumStdToSlotAtomic(p, r, std_base + slot * p.num_std_aggs, &d_flags[1], &d_flags[2]);
        if (p.num_hints > 0u) BmAccumDistinctToSlot(p, r, bm_base + slot * p.total_bm_words, &d_flags[0], &d_flags[1], &d_flags[2]);
    }
}

__device__ __forceinline__ void BmFinalizeOneGroup(const BmPlanDev &p, const BmOutViewsDev &ov, uint32_t g,
                                                   uint32_t rep_row, const BmAggSlot *std_slots,
                                                   const uint64_t *bm_words, uint32_t *d_meta, uint32_t *d_flags) {
    if (ov.d_rep_out != nullptr) ov.d_rep_out[g] = rep_row;
    if (ov.has_out_keys != 0u && (p.key_mode == 1 || p.key_mode == 2)) {
        for (uint32_t k = 0u; k < p.num_keys && k < 2u; ++k) {
            uint64_t raw = 0ULL; bool ok = false;
            (void)BmLoadVal64(p.fkeys[k].has_expr, p.fkeys[k].tiny_expr, p.fkeys[k].col, rep_row,
                              raw, ok, &d_flags[1], &d_flags[2]);
            if (ok) {
                if (p.fkeys[k].dtype == TENZZA_DTYPE_F32) {
                    raw = static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(
                        tenzza::runtime::semantics::CanonicalizeNaNF32(
                            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw)))));
                } else if (p.fkeys[k].dtype == TENZZA_DTYPE_F64) {
                    raw = tenzza::runtime::semantics::DoubleToBits(
                        tenzza::runtime::semantics::CanonicalizeNaNF64(
                            tenzza::runtime::semantics::BitsToDouble(raw)));
                }
                BmStoreScalarOut(ov.out_key_data[k], p.fkeys[k].dtype, g, raw);
                if (ov.out_key_valid[k] != nullptr) AtomicOrU64(&ov.out_key_valid[k][g >> 6u], 1ULL << (g & 63u));
            } else {
                BmStoreScalarOut(ov.out_key_data[k], p.fkeys[k].dtype, g, 0ULL);
                atomicOr(&d_meta[2u + k], 1u);
            }
        }
    }
    for (uint32_t s = 0u; s < p.num_std_aggs; ++s) {
        const BmStdAggDev &sa = p.std_aggs[s];
        const uint32_t ai = sa.agg_index;
        const BmAggSlot st = std_slots[s];
        void *dst = ov.out_agg_data[ai];
        uint64_t *vb = ov.out_agg_valid[ai];
        const uint8_t odt = sa.out_dtype;
        if (sa.agg_op == TENZZA_AGG_OP_COUNT_STAR || sa.agg_op == TENZZA_AGG_OP_COUNT) {
            if (odt == TENZZA_DTYPE_U64) static_cast<uint64_t *>(dst)[g] = st.count;
            else static_cast<int64_t *>(dst)[g] = static_cast<int64_t>(st.count);
            if (vb != nullptr) AtomicOrU64(&vb[g >> 6u], 1ULL << (g & 63u));
            continue;
        }
        if (st.count == 0ULL) {
            if (odt == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(dst)[g] = TenzzaI128{0ULL, 0LL};
            else BmStoreScalarOut(dst, odt, g, 0ULL);
            atomicOr(&d_meta[4u + ai], 1u);
            continue;
        }
        if (sa.agg_op == TENZZA_AGG_OP_SUM_I128) {
            if (odt == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(dst)[g] = TenzzaI128{st.lo, st.hi};
            else {
                const int64_t sv = static_cast<int64_t>(st.lo);
                if (st.hi != (sv >> 63)) atomicOr(&d_meta[1], 1u);
                static_cast<int64_t *>(dst)[g] = sv;
            }
        } else if (sa.agg_op == TENZZA_AGG_OP_SUM_F64) {
            const double dv = tenzza::runtime::semantics::BitsToDouble(st.lo);
            if (odt == TENZZA_DTYPE_F32) static_cast<float *>(dst)[g] = tenzza::runtime::semantics::CanonicalizeF32(static_cast<float>(dv));
            else static_cast<double *>(dst)[g] = tenzza::runtime::semantics::CanonicalizeF64(dv);
        } else if (sa.agg_op == TENZZA_AGG_OP_AVG) {
            const double dv = (sa.is_int_avg != 0u)
                ? DivI128ByU64ToDoubleExact(tenzza::runtime::semantics::SignedI128{st.lo, st.hi}, st.count)
                : (tenzza::runtime::semantics::BitsToDouble(st.lo) / static_cast<double>(st.count));
            if (odt == TENZZA_DTYPE_F32) static_cast<float *>(dst)[g] = tenzza::runtime::semantics::CanonicalizeF32(static_cast<float>(dv));
            else static_cast<double *>(dst)[g] = tenzza::runtime::semantics::CanonicalizeF64(dv);
        } else {
            BmStoreScalarOut(dst, odt, g, BmMinMaxOrderKey64ToScalar(sa.in_dtype, st.lo, static_cast<uint64_t>(st.hi)));
        }
        if (vb != nullptr) AtomicOrU64(&vb[g >> 6u], 1ULL << (g & 63u));
    }
    for (uint32_t h = 0u; h < p.num_hints; ++h) {
        const BmDistinctHintDev &hd = p.hints[h];
        const uint32_t ai = hd.agg_index;
        const uint64_t cnt = (hd.max_span == 64u)
            ? tenzza::common::fusion::BitmaskDistinctCount64(bm_words[hd.word_offset])
            : tenzza::common::fusion::BitmaskDistinctCount256(bm_words + hd.word_offset);
        void *dst = ov.out_agg_data[ai];
        uint64_t *vb = ov.out_agg_valid[ai];
        if (ov.out_agg_dtype[ai] == TENZZA_DTYPE_U64) static_cast<uint64_t *>(dst)[g] = cnt;
        else static_cast<int64_t *>(dst)[g] = static_cast<int64_t>(cnt);
        if (vb != nullptr) AtomicOrU64(&vb[g >> 6u], 1ULL << (g & 63u));
    }
}

__global__ void BmFinalizeUngroupedKernel(const BmPlanDev *d_plan, BmOutViewsDev ov,
                                          const BmAggSlot *d_std_in, const uint64_t *d_bm_in,
                                          uint32_t *d_meta, uint32_t *d_flags) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_meta[0] = 1u;
        BmFinalizeOneGroup(*d_plan, ov, 0u, 0u, d_std_in, d_bm_in, d_meta, d_flags);
    }
}

__global__ void BmCompactBatchKernel(const BmPlanDev *d_plan, BmOutViewsDev ov, uint32_t batch_cnt,
                                     uint64_t ht_cap, uint64_t slot_stride, const uint64_t *d_ht_main,
                                     const uint32_t *d_ht_rep, const BmAggSlot *d_std_slots,
                                     const uint64_t *d_bm_words, uint32_t *d_meta, uint32_t *d_flags) {
    if (d_flags[4] != 0u) return;
    const BmPlanDev &p = *d_plan;
    const uint32_t bp = blockIdx.y;
    if (bp >= batch_cnt) return;
    const uint64_t *ht_main = d_ht_main + static_cast<size_t>(bp) * ht_cap;
    const uint32_t *ht_rep = d_ht_rep + static_cast<size_t>(bp) * slot_stride;
    const BmAggSlot *std_base = d_std_slots + static_cast<size_t>(bp) * slot_stride * p.num_std_aggs;
    const uint64_t *bm_base = d_bm_words + static_cast<size_t>(bp) * slot_stride * p.total_bm_words;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < slot_stride; sl += stride) {
        bool occ = false; uint32_t rep = kEmptyRowId;
        if (p.key_mode == 1) {
            if (sl < ht_cap) { occ = (ht_main[sl] != kEmptyInlineKey); if (occ) rep = ht_rep[sl]; }
            else { rep = ht_rep[sl]; occ = (rep != kEmptyRowId); }
        } else {
            const uint64_t ent = ht_main[sl];
            occ = (ent != kEmptyEntryU64);
            if (occ) rep = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
        if (!occ) continue;
        const uint32_t g = atomicAdd(&d_meta[0], 1u);
        if (static_cast<uint64_t>(g) >= ov.capacity_groups) continue;
        BmFinalizeOneGroup(p, ov, g, rep, std_base + sl * p.num_std_aggs,
                           bm_base + sl * p.total_bm_words, d_meta, d_flags);
    }
}

__global__ void BmShortStrLenKernel(GaggDeviceCol str_col, const uint32_t *d_rep_rows, uint64_t num_groups,
                                    uint32_t *d_lens, uint64_t *d_valid, uint32_t *d_any_null,
                                    uint64_t *d_tot_bytes, uint32_t *d_str_ovf) {
    const uint64_t num_words = NumBitmaskWords(num_groups);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words; w += stride) {
        uint64_t vm = 0ULL, wb = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < num_groups) ? (b + 64ULL) : num_groups;
        for (uint64_t g = b; g < lim; ++g) {
            tenzza::common::fusion::ShortStrKey128 sk{};
            (void)BmTryPackGaggVarcharShort128(str_col, d_rep_rows[g], sk, d_str_ovf);
            if (tenzza::common::fusion::ShortStrKey128IsNull(sk)) { d_lens[g] = 0u; hn = true; }
            else { const uint32_t len = tenzza::common::fusion::ShortStrKey128Len(sk); d_lens[g] = len; wb += len; vm |= (1ULL << (g - b)); }
        }
        if (d_valid != nullptr) d_valid[w] = vm;
        if (hn && d_any_null != nullptr) atomicOr(d_any_null, 1u);
        if (wb > 0ULL) AtomicAddU64(d_tot_bytes, wb);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_lens[num_groups] = 0u;
}

__global__ void BmShortStrUnpackKernel(GaggDeviceCol str_col, const uint32_t *d_rep_rows, uint64_t num_groups,
                                       const uint32_t *d_offs, uint8_t *d_chars, uint32_t *d_str_ovf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups; g += stride) {
        tenzza::common::fusion::ShortStrKey128 sk{};
        (void)BmTryPackGaggVarcharShort128(str_col, d_rep_rows[g], sk, d_str_ovf);
        if (tenzza::common::fusion::ShortStrKey128IsNull(sk)) continue;
        const uint32_t len = tenzza::common::fusion::ShortStrKey128Len(sk);
        uint8_t buf[15];
        tenzza::common::fusion::UnpackShortStrKey128(sk, buf);
        uint8_t *dst = d_chars + d_offs[g];
        for (uint32_t i = 0u; i < len; ++i) dst[i] = buf[i];
    }
}

// ---------------------------------------------------------------------------
// L2-Radix Distinct, ShortStrKey128 & Inline-Filter Helper Kernels
// ---------------------------------------------------------------------------

template <bool kScatter>
__global__ void L2DistPartKernel(GaggKeySet keys, InlineKeyPackPlan kp, int key_mode,
                                 const uint64_t *global_filter, const uint32_t *d_active_rows,
                                 uint64_t n, uint32_t num_parts, uint32_t *d_hist_or_boff,
                                 uint64_t *d_part_k0, uint64_t *d_part_k1, uint32_t *d_part_rows,
                                 uint32_t *d_str_ovf) {
    __shared__ uint32_t s_bins[kBmMaxParts];
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_parts; b += kBlockThreads) {
        s_bins[b] = kScatter ? d_hist_or_boff[static_cast<size_t>(b) * gridDim.x + blockIdx.x] : 0u;
    }
    __syncthreads();
    const uint64_t per_blk = (n + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * per_blk;
    const uint64_t r_end = (r_beg + per_blk < n) ? (r_beg + per_blk) : n;
    const uint32_t pmask = num_parts - 1u;

    for (uint64_t i = r_beg + tid; i < r_end; i += kBlockThreads) {
        const uint32_t r = d_active_rows ? d_active_rows[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t h64 = 0ULL, k0 = 0ULL, k1 = 0ULL;
        if (key_mode == 1) {
            k0 = LoadInlineFixed64KeyWithPlan(keys, kp, r);
            h64 = SplitMix64(k0);
        } else if (key_mode == 2) {
            LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
            h64 = CombineHash64(CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0)), SplitMix64(k1));
        } else if (key_mode == 3) {
            tenzza::common::fusion::ShortStrKey128 sk{};
            if (!BmTryPackGaggVarcharShort128(keys.cols[0], r, sk, d_str_ovf)) continue;
            k0 = sk.hi; k1 = sk.lo;
            h64 = tenzza::common::fusion::ShortStrKey128Hash(sk);
        } else {
            h64 = HashKeyTuple(keys, r);
        }
        const uint32_t pos = atomicAdd(&s_bins[static_cast<uint32_t>(h64) & pmask], 1u);
        if constexpr (kScatter) {
            if (d_part_k0 != nullptr) d_part_k0[pos] = k0;
            if (d_part_k1 != nullptr) d_part_k1[pos] = k1;
            if (d_part_rows != nullptr) d_part_rows[pos] = r;
        }
    }
    if constexpr (!kScatter) {
        __syncthreads();
        for (uint32_t b = tid; b < num_parts; b += kBlockThreads) {
            d_hist_or_boff[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = s_bins[b];
        }
    }
}

__global__ void L2DistBatchPartInsertKernel(GaggKeySet keys, InlineKeyPackPlan kp, int key_mode,
                                            const uint32_t *d_part_rows, const uint32_t *d_part_off,
                                            uint32_t part_base, uint32_t batch_row_base,
                                            uint64_t ht_cap, uint64_t *d_batch_entries,
                                            uint32_t *d_batch_row_slots, uint32_t *d_need_grow) {
    const uint32_t b = blockIdx.y;
    const uint32_t p = part_base + b;
    const uint32_t p_start = d_part_off[p];
    const uint32_t p_cnt = d_part_off[p + 1u] - p_start;
    if (p_cnt == 0u) return;

    uint64_t *d_entries = d_batch_entries + static_cast<size_t>(b) * ht_cap;
    uint32_t *d_row_slots = d_batch_row_slots + static_cast<size_t>(p_start - batch_row_base);
    const uint64_t cap_mask = ht_cap - 1ULL;
    const uint64_t max_probe = (ht_cap < 2048ULL) ? ht_cap : 2048ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < p_cnt;
         i += stride, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            return;
        }
        const uint32_t r = d_part_rows[p_start + i];
        uint64_t h64 = 0ULL, k0 = 0ULL, k1 = 0ULL;
        tenzza::common::fusion::ShortStrKey128 sk{};
        if (key_mode == 1) { k0 = LoadInlineFixed64KeyWithPlan(keys, kp, r); h64 = SplitMix64(k0); }
        else if (key_mode == 2) { LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1); h64 = CombineHash64(CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0)), SplitMix64(k1)); }
        else if (key_mode == 3) { (void)BmTryPackGaggVarcharShort128(keys.cols[0], r, sk, nullptr); h64 = tenzza::common::fusion::ShortStrKey128Hash(sk); }
        else { h64 = HashKeyTuple(keys, r); }
        if (h64 == 0ULL) h64 = 1ULL;
        const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
        const uint64_t cand = (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(r);
        uint64_t pos = h64 & cap_mask;
        bool placed = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            uint64_t ent = AtomicLoadAcquireU64(&d_entries[pos]);
            if (ent == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[pos], kEmptyEntryU64, cand);
                if (prev == kEmptyEntryU64) { d_row_slots[i] = static_cast<uint32_t>(pos); placed = true; break; }
                ent = prev;
            }
            if (static_cast<uint32_t>(ent >> 33u) == tag31) {
                const uint32_t rep = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
                bool eq = (rep == r);
                if (!eq) {
                    if (key_mode == 1) eq = (LoadInlineFixed64KeyWithPlan(keys, kp, rep) == k0);
                    else if (key_mode == 2) { uint64_t rk0 = 0ULL, rk1 = 0ULL; LoadInlineFixed128KeyWithPlan(keys, kp, rep, rk0, rk1); eq = (rk0 == k0 && rk1 == k1); }
                    else if (key_mode == 3) { tenzza::common::fusion::ShortStrKey128 rsk{}; (void)BmTryPackGaggVarcharShort128(keys.cols[0], rep, rsk, nullptr); eq = tenzza::common::fusion::ShortStrKey128Equal(sk, rsk); }
                    else eq = KeyTuplesEqual(keys, rep, r);
                }
                if (eq) {
                    if (r < rep && KeysHaveFloatDType(keys)) AtomicMinEntryRowU64(&d_entries[pos], r);
                    d_row_slots[i] = static_cast<uint32_t>(pos); placed = true; break;
                }
            }
            pos = (pos + 1ULL) & cap_mask;
        }
        if (!placed) { atomicOr(d_need_grow, 1u); return; }
    }
}

__global__ void L2DistBatchCompactSlotsKernel(const uint64_t *d_batch_entries, uint64_t ht_cap,
                                              uint32_t max_batch_rep, const uint32_t *d_need_grow,
                                              uint32_t *d_batch_slot_gid, uint32_t *d_batch_rep,
                                              uint32_t *d_batch_ng) {
    // Uniform early exit across the entire block before any __syncthreads().
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;

    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;

    const uint32_t b = blockIdx.y;
    const uint64_t *d_entries = d_batch_entries + static_cast<size_t>(b) * ht_cap;
    uint32_t *d_slot_gid = d_batch_slot_gid + static_cast<size_t>(b) * ht_cap;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    // ht_cap is always a power of 2 >= kBlockThreads (256), so all threads execute uniform iters.
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < ht_cap;
         base += stride) {
        const uint64_t sl = base + threadIdx.x;
        const uint64_t ent = d_entries[sl];
        const bool occ = (ent != kEmptyEntryU64);
        const uint32_t gid =
            BlockCompactAlloc256(occ ? 1u : 0u, d_batch_ng, s_scan, s_chunk, s_base);
        if (occ) {
            d_slot_gid[sl] = gid;
            if (gid < max_batch_rep) d_batch_rep[gid] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        } else {
            d_slot_gid[sl] = kInvalidGroupId;
        }
    }
}

__global__ void L2DistBatchMapRowGidsKernel(const uint32_t *d_part_off, uint32_t part_base,
                                            uint32_t batch_row_base, uint64_t ht_cap,
                                            const uint32_t *d_batch_row_slots,
                                            const uint32_t *d_batch_slot_gid,
                                            uint32_t *d_batch_row_gids) {
    const uint32_t b = blockIdx.y;
    const uint32_t p = part_base + b;
    const uint32_t p_start = d_part_off[p];
    const uint32_t p_cnt = d_part_off[p + 1u] - p_start;
    if (p_cnt == 0u) return;

    const uint32_t local_off = p_start - batch_row_base;
    const uint32_t *d_slot_gid = d_batch_slot_gid + static_cast<size_t>(b) * ht_cap;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < p_cnt;
         i += stride) {
        d_batch_row_gids[local_off + i] = d_slot_gid[d_batch_row_slots[local_off + i]];
    }
}

__global__ void L2DistAccumNonDistinctKernel(GaggAggSet aggs, const uint32_t *d_part_rows, uint32_t part_start,
                                             const uint32_t *d_row_gids, uint32_t count, AggSoaSet dst_soa,
                                             uint32_t g_base) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const uint32_t r = d_part_rows[part_start + i];
        const uint32_t gid = g_base + d_row_gids[i];
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            if (aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) {
                AtomicAccumulateSingleAggToSoa(aggs.aggs[a], dst_soa.ptrs[a], gid, r);
            }
        }
    }
}

__global__ void L2DistVarPass2Kernel(GaggAggSet aggs, const uint32_t *d_part_rows, uint32_t part_start,
                                     const uint32_t *d_row_gids, uint32_t count, AggSoaSet dst_soa,
                                     uint32_t g_base) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const uint32_t r = d_part_rows[part_start + i];
        const uint32_t gid = g_base + d_row_gids[i];
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (!IsVarOrStdOp(ad.agg_op) || (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r))) continue;
            double xv = 0.0;
            if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                uint32_t sh = 0xFFFFFFFFu;
                const int64_t vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, sh);
                if (vlen < 0LL) continue;
                xv = static_cast<double>(vlen);
            } else {
                if (!ColRowValidFixed(ad.val_col, r)) continue;
                xv = LoadNumericAsDoubleFixed(ad.val_col, r);
            }
            const AggSoaPtrs &p = dst_soa.ptrs[a];
            const uint64_t cnt = p.u64_b[gid];
            if (cnt < 2ULL) continue;
            const double mean = p.f64_a[gid] / static_cast<double>(cnt);
            if (ObserveVarianceAnchor(p, gid, mean, xv)) continue;
            const double d = xv - mean;
            AtomicAddF64(&p.f64_b[gid], d * d);
            AtomicAddF64(&p.f64_c[gid], d);
        }
    }
}

__global__ void L2CopyRepSliceKernel(const uint32_t *d_src, uint32_t count, uint32_t *d_dst, uint32_t g_base) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        d_dst[g_base + i] = d_src[i];
    }
}

template <bool kCompact>
__global__ void L2InlineFilterKernel(const GaggInlineAggExprSet *d_ie, const uint64_t *global_filter,
                                     const uint32_t *d_active_rows, uint64_t n, uint32_t *d_blk_cnt_or_off,
                                     uint32_t *d_out_rows, uint32_t *d_ovf) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_cur;
    const uint32_t tid = threadIdx.x;
    if constexpr (kCompact) {
        if (tid == 0u) s_cur = d_blk_cnt_or_off[blockIdx.x];
        __syncthreads();
    }
    const auto &fp = d_ie->filter_prog;
    const uint64_t per_blk = (n + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t beg = static_cast<uint64_t>(blockIdx.x) * per_blk;
    const uint64_t end = (beg + per_blk < n) ? (beg + per_blk) : n;
    uint32_t local = 0u;
    for (uint64_t i = beg + tid; i < end; i += kBlockThreads) {
        const uint32_t r = d_active_rows ? d_active_rows[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        bool ovf = false;
        const bool pass = tenzza::expr::inlined::EvalInlineFilterRow(*fp.d_prog, *fp.d_meta, fp.d_inputs, r, ovf);
        if (ovf) atomicOr(d_ovf, 1u);
        else if (pass) {
            if constexpr (kCompact) d_out_rows[atomicAdd(&s_cur, 1u)] = r;
            else ++local;
        }
    }
    if constexpr (!kCompact) {
        s_cnt[tid] = local;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0u) d_blk_cnt_or_off[blockIdx.x] = s_cnt[0];
    }
}

inline bool IsBmDistinctInputDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL;
}
inline bool IsBmFixedScalarDType(int32_t dt) {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL;
}

inline int32_t FinalizeBmEmptyGrouped(hipStream_t stream, const TenzzaAggPlanDesc *plan, TenzzaAggResultDesc *res) {
    res->out_num_groups = 0ULL;
    res->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
    res->spill_triggered = 0u;
    res->partitions_processed = 0u;
    if (res->out_key_cols != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            res->out_key_cols[k].row_count = 0ULL;
            res->out_key_cols[k].has_nulls = 0u;
            if (res->out_key_cols[k].dtype == TENZZA_DTYPE_VARCHAR) {
                res->out_key_cols[k].byte_count = 0ULL;
                if (res->out_key_cols[k].d_offs != nullptr &&
                    HipFail(hipMemsetAsync(res->out_key_cols[k].d_offs, 0, sizeof(uint32_t), stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        res->out_agg_cols[a].row_count = 0ULL;
        res->out_agg_cols[a].has_nulls = 0u;
    }
    return SyncStream(stream) ? TENZZA_AGG_OK : TENZZA_AGG_ERR_KERNEL_LAUNCH;
}

} // namespace

} // namespace tenzza::agg
