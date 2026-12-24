// SPDX-License-Identifier: Apache-2.0
// Single-Pass L2-Radix Partitioned Grouped/Ungrouped Aggregation fused with
// 64-bit / 256-bit Per-Group Bitmask COUNT(DISTINCT) + L2-Radix Distinct /
// ShortStrKey128 / Inline-Filter Helpers.
// Hardware-agnostic sizing via DeviceContext::Profile().l2_cache_bytes.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).

#include "tenzza_agg_api.h"
#include "expr/tiny_alu_device.hpp"
#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/fusion_axes.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/device_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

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
                                                             tenzza::fusion::ShortStrKey128 &out,
                                                             uint32_t *d_str_overflow) {
    if (col.is_flex_varchar == 0u) {
        if (col.has_nulls != 0u && !RowIsValid(col.valid_bits, row)) {
            out = tenzza::fusion::MakeShortStrNull();
            return true;
        }
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        GetVarcharSpan(col, row, ptr, len);
        if (!tenzza::fusion::PackShortStrKey128(ptr, len, true, out)) {
            if (d_str_overflow) atomicOr(d_str_overflow, 1u);
            return false;
        }
        return true;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = ReadGaggFlexStrRowDev(*col.d_flex, row, sym, slen);
    if (sp.is_null != 0u) { out = tenzza::fusion::MakeShortStrNull(); return true; }
    if (sp.is_fsst == 0u) {
        if (!tenzza::fusion::PackShortStrKey128(sp.ptr, sp.len, true, out)) {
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
            if (filled >= tenzza::fusion::kShortStrMaxBytes) { if (d_str_overflow) atomicOr(d_str_overflow, 1u); return false; }
            buf[filled++] = sp.ptr[i + 1u];
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L; ++k) {
                if (filled >= tenzza::fusion::kShortStrMaxBytes) { if (d_str_overflow) atomicOr(d_str_overflow, 1u); return false; }
                buf[filled++] = static_cast<uint8_t>(w & 0xFFULL);
                w >>= 8u;
            }
            i += 1u;
        }
    }
    (void)tenzza::fusion::PackShortStrKey128(buf, filled, true, out);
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
        tenzza::fusion::ShortStrKey128 sk{};
        if (!BmTryPackGaggVarcharShort128(p.str_key_col, row, sk, d_str_ovf)) return false;
        k0 = sk.hi; k1 = sk.lo;
        nmask = tenzza::fusion::ShortStrKey128IsNull(sk) ? 1u : 0u;
        h64 = tenzza::fusion::ShortStrKey128Hash(sk);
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
        if (hd.max_span == 64u) tenzza::fusion::BitmaskDistinctSet64(bm_base + hd.word_offset, off);
        else tenzza::fusion::BitmaskDistinctSet256(bm_base + hd.word_offset, off);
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
            else tenzza::fusion::AtomicOrU64(d_bm_out + widx, 1ULL << (off & 63u));
        }
    }
    for (uint32_t w = 0u; w < p.total_bm_words && w < kBmMaxWordsPerGroup; ++w) {
        if (loc_bm[w] != 0ULL) tenzza::fusion::AtomicOrU64(&s_bm[w], loc_bm[w]);
    }
    __syncthreads();
    for (uint32_t w = tid; w < p.total_bm_words && w < kBmMaxWordsPerGroup; w += kBlockThreads) {
        if (s_bm[w] != 0ULL) tenzza::fusion::AtomicOrU64(&d_bm_out[w], s_bm[w]);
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
            tenzza::fusion::BitmaskDistinctSet64(&bm_base[slot], bm_off);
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
        const uint64_t cnt = tenzza::fusion::BitmaskDistinctCount64(bm_base[s]);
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
                ? (SignedI128ToDouble(tenzza::runtime::semantics::SignedI128{st.lo, st.hi}) / static_cast<double>(st.count))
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
            ? tenzza::fusion::BitmaskDistinctCount64(bm_words[hd.word_offset])
            : tenzza::fusion::BitmaskDistinctCount256(bm_words + hd.word_offset);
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
            tenzza::fusion::ShortStrKey128 sk{};
            (void)BmTryPackGaggVarcharShort128(str_col, d_rep_rows[g], sk, d_str_ovf);
            if (tenzza::fusion::ShortStrKey128IsNull(sk)) { d_lens[g] = 0u; hn = true; }
            else { const uint32_t len = tenzza::fusion::ShortStrKey128Len(sk); d_lens[g] = len; wb += len; vm |= (1ULL << (g - b)); }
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
        tenzza::fusion::ShortStrKey128 sk{};
        (void)BmTryPackGaggVarcharShort128(str_col, d_rep_rows[g], sk, d_str_ovf);
        if (tenzza::fusion::ShortStrKey128IsNull(sk)) continue;
        const uint32_t len = tenzza::fusion::ShortStrKey128Len(sk);
        uint8_t buf[15];
        tenzza::fusion::UnpackShortStrKey128(sk, buf);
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
            tenzza::fusion::ShortStrKey128 sk{};
            if (!BmTryPackGaggVarcharShort128(keys.cols[0], r, sk, d_str_ovf)) continue;
            k0 = sk.hi; k1 = sk.lo;
            h64 = tenzza::fusion::ShortStrKey128Hash(sk);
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
        tenzza::fusion::ShortStrKey128 sk{};
        if (key_mode == 1) { k0 = LoadInlineFixed64KeyWithPlan(keys, kp, r); h64 = SplitMix64(k0); }
        else if (key_mode == 2) { LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1); h64 = CombineHash64(CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0)), SplitMix64(k1)); }
        else if (key_mode == 3) { (void)BmTryPackGaggVarcharShort128(keys.cols[0], r, sk, nullptr); h64 = tenzza::fusion::ShortStrKey128Hash(sk); }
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
                    else if (key_mode == 3) { tenzza::fusion::ShortStrKey128 rsk{}; (void)BmTryPackGaggVarcharShort128(keys.cols[0], rep, rsk, nullptr); eq = tenzza::fusion::ShortStrKey128Equal(sk, rsk); }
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

// ---------------------------------------------------------------------------
// Cross-TU L2-Radix ShortStrKey128, Inline-Filter & Per-Partition Distinct API
// ---------------------------------------------------------------------------

bool LaunchL2ShortStrHist(hipStream_t stream, uint32_t blocks, const GaggKeySet &keys,
                          const uint64_t *global_filter, const uint32_t *d_active_rows, uint64_t n,
                          uint32_t num_parts, uint32_t *d_hist, uint32_t *d_str_ovf) {
    InlineKeyPackPlan kp{};
    L2DistPartKernel<false><<<blocks, kBlockThreads, 0, stream>>>(
        keys, kp, 3, global_filter, d_active_rows, n, num_parts, d_hist, nullptr, nullptr, nullptr, d_str_ovf);
    return !HipFail(hipGetLastError());
}

bool LaunchL2ShortStrScatter(hipStream_t stream, uint32_t blocks, const GaggKeySet &keys,
                             const uint64_t *global_filter, const uint32_t *d_active_rows, uint64_t n,
                             uint32_t num_parts, uint32_t *d_boff, uint64_t *d_part_k0, uint64_t *d_part_k1,
                             uint32_t *d_part_rows, uint32_t *d_str_ovf) {
    InlineKeyPackPlan kp{};
    L2DistPartKernel<true><<<blocks, kBlockThreads, 0, stream>>>(
        keys, kp, 3, global_filter, d_active_rows, n, num_parts, d_boff, d_part_k0, d_part_k1, d_part_rows, d_str_ovf);
    return !HipFail(hipGetLastError());
}

int32_t CompactL2InlineFilteredRows(hipStream_t stream, const GaggResolvedContext &ctx,
                                    ScratchBudgetTracker &tracker, DeviceBuf &d_filtered_rows_out,
                                    uint64_t &filtered_count_out) {
    filtered_count_out = 0ULL;
    if (!ctx.has_inline_filter || ctx.d_inline_exprs == nullptr || ctx.active_row_count == 0ULL) return TENZZA_AGG_OK;
    const uint64_t n = ctx.active_row_count;
    const uint32_t blocks = std::min<uint32_t>(kBmMaxHistBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
    size_t stb = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, stb, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(blocks) + 1u, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_cnt, d_off, d_tmp, d_ovf;
    if (!d_cnt.Alloc((static_cast<size_t>(blocks) + 1u) * sizeof(uint32_t), &tracker) ||
        !d_off.Alloc((static_cast<size_t>(blocks) + 1u) * sizeof(uint32_t), &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, stb), &tracker) ||
        !d_ovf.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_cnt.As<uint32_t>() + blocks, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_ovf.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    L2InlineFilterKernel<false><<<blocks, kBlockThreads, 0, stream>>>(
        ctx.d_inline_exprs, ctx.aggs.global_filter, ctx.d_active_rows, n, d_cnt.As<uint32_t>(), nullptr, d_ovf.As<uint32_t>());
    size_t ex_tb = d_tmp.bytes;
    uint32_t h_tot = 0u, h_ovf = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            d_tmp.ptr, ex_tb, d_cnt.As<uint32_t>(), d_off.As<uint32_t>(), static_cast<size_t>(blocks) + 1u, stream)) ||
        HipFail(hipMemcpyAsync(&h_tot, d_off.As<uint32_t>() + blocks, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_ovf, d_ovf.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (h_ovf != 0u) { PropagateExternalOverflow(stream, ctx); return TENZZA_AGG_ERR_OVERFLOW; }
    filtered_count_out = static_cast<uint64_t>(h_tot);
    if (h_tot == 0u) return TENZZA_AGG_OK;
    if (!d_filtered_rows_out.Alloc(static_cast<size_t>(h_tot) * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    L2InlineFilterKernel<true><<<blocks, kBlockThreads, 0, stream>>>(
        ctx.d_inline_exprs, ctx.aggs.global_filter, ctx.d_active_rows, n, d_off.As<uint32_t>(),
        d_filtered_rows_out.As<uint32_t>(), d_ovf.As<uint32_t>());
    return (HipFail(hipGetLastError()) || !SyncStream(stream)) ? TENZZA_AGG_ERR_KERNEL_LAUNCH : TENZZA_AGG_OK;
}

int32_t TryRunL2RadixDistinctGroupBy(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                     TenzzaAggResultDesc *result, int32_t device_id,
                                     ScratchBudgetTracker &tracker, uint64_t est_ndv_hint,
                                     bool &handled_out) {
    handled_out = false;
    if (ctx.active_row_count == 0ULL || !ctx.has_any_distinct || ctx.keys.num_keys == 0u ||
        ctx.has_inline_key_expr || ctx.has_inline_agg_expr || result->capacity_groups == 0ULL) {
        return TENZZA_AGG_OK;
    }
    const auto &prof = tenzza::runtime::GetDeviceContext(device_id).Profile();
    const uint64_t l2_target = std::max<uint64_t>(prof.l2_cache_bytes / 2ULL, 1ULL << 20);

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 8192u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    DeviceBuf d_inline_filtered;
    StreamSyncGuard outer_guard;
    outer_guard.Arm(stream);
    uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    const uint64_t *eff_gfilter = ctx.aggs.global_filter;
    if (ctx.has_inline_filter) {
        uint64_t fcnt = 0ULL;
        const int32_t frc = CompactL2InlineFilteredRows(stream, ctx, tracker, d_inline_filtered, fcnt);
        if (frc != TENZZA_AGG_OK) return frc;
        if (fcnt == 0ULL) {
            handled_out = true;
            const int32_t ev = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                                   ? TENZZA_AGG_VARIANT_L2_RADIX
                                   : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
            return FinalizeEmptyResult(stream, ctx, ev, result);
        }
        n = fcnt;
        d_act_rows = d_inline_filtered.As<uint32_t>();
        eff_gfilter = nullptr;
    }

    const InlineKeyPackPlan kp = BuildInlineKeyPackPlan(ctx.keys);
    int key_mode = (kp.mode == 1u) ? 1 : ((kp.mode == 2u) ? 2
                   : ((ctx.keys.num_keys == 1u && ctx.keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR) ? 3 : 0));
    const uint64_t est_ndv = std::min<uint64_t>(
        n, est_ndv_hint > 0ULL ? est_ndv_hint : (plan->ndv_hint > 0ULL ? plan->ndv_hint : 262144ULL));

    uint32_t num_parts = kBmMinParts;
    if (plan->partition_bits >= 4u && plan->partition_bits <= 9u) {
        num_parts = 1u << plan->partition_bits;
    } else {
        while (num_parts < kBmMaxParts) {
            const uint64_t p_ndv = std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts);
            const uint64_t p_rows = std::max<uint64_t>(256ULL, (n + num_parts - 1ULL) / num_parts);
            if (NextPow2(p_ndv * 2ULL) * 12ULL <= l2_target && p_rows * 16ULL <= l2_target * 4ULL) break;
            num_parts <<= 1u;
        }
    }

    const uint32_t hist_blocks = std::min<uint32_t>(
        kBmMaxHistBlocks, std::min<uint32_t>(std::max<uint32_t>(1u, prof.multiprocessor_count) * 8u,
                                             std::max<uint32_t>(1u, GridBlocksFor(n))));
    const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);
    size_t scan_tmp = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), hist_len + 1u, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_hist, d_boff, d_scan_tmp, d_part_off, d_str_ovf;
    StreamSyncGuard hist_guard;
    if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
        !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
        !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker) ||
        !d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker) ||
        !d_str_ovf.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }
    hist_guard.Arm(stream);

    std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
    uint32_t total_passing = 0u;
    for (int retry = 0; retry < 2; ++retry) {
        if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_str_ovf.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        L2DistPartKernel<false><<<hist_blocks, kBlockThreads, 0, stream>>>(
            ctx.keys, kp, key_mode, eff_gfilter, d_act_rows, n, num_parts, d_hist.As<uint32_t>(),
            nullptr, nullptr, nullptr, d_str_ovf.As<uint32_t>());
        size_t st = d_scan_tmp.bytes;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(
                d_scan_tmp.ptr, st, d_hist.As<uint32_t>(), d_boff.As<uint32_t>(), hist_len + 1u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        BmExtractPartOffKernel<<<(num_parts + 256u) / 256u, 256u, 0, stream>>>(
            d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
        uint32_t h_ovf = 0u;
        const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&h_ovf, d_str_ovf.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (h_ovf != 0u && key_mode == 3) { key_mode = 0; continue; }
        std::memcpy(h_part_off.data(), sc.h_meta(), poff_bytes);
        total_passing = h_part_off[num_parts];
        break;
    }
    if (total_passing == 0u) {
        handled_out = true;
        const int32_t ev = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                               ? TENZZA_AGG_VARIANT_L2_RADIX : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        return FinalizeEmptyResult(stream, ctx, ev, result);
    }

    d_hist.Reset(); d_scan_tmp.Reset();
    DeviceBuf d_part_rows;
    StreamSyncGuard scatter_guard;
    if (!d_part_rows.Alloc(static_cast<size_t>(total_passing) * sizeof(uint32_t), &tracker)) return TENZZA_AGG_OK;
    scatter_guard.Arm(stream);
    L2DistPartKernel<true><<<hist_blocks, kBlockThreads, 0, stream>>>(
        ctx.keys, kp, key_mode, eff_gfilter, d_act_rows, n, num_parts, d_boff.As<uint32_t>(),
        nullptr, nullptr, d_part_rows.As<uint32_t>(), d_str_ovf.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    scatter_guard.Disarm();
    hist_guard.Disarm();
    d_boff.Reset(); d_str_ovf.Reset(); d_inline_filtered.Reset();

    const uint64_t out_cap = std::min<uint64_t>(static_cast<uint64_t>(total_passing), result->capacity_groups);
    DeviceBuf d_rep_rows, d_soa_buf;
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_cap) * sizeof(uint32_t), &tracker) ||
        !d_soa_buf.Alloc(EstimateAggSoaBytes(ctx.aggs, out_cap, false, false), &tracker)) {
        return TENZZA_AGG_OK;
    }
    BumpAlloc soa_ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet dst_soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_cap, soa_ba, stream, dst_soa, false, false)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    uint32_t max_part_rows = 0u;
    for (uint32_t p = 0u; p < num_parts; ++p) max_part_rows = std::max(max_part_rows, h_part_off[p + 1u] - h_part_off[p]);
    if (max_part_rows == 0u) return TENZZA_AGG_OK;

    // Batched multi-partition L2 processing: eliminates up to 512 serial SyncStream loops by
    // launching 1 grid of cur_b partitions (insert + compact in 1 sync) and batching
    // ComputeCountDistinctForGroups across the whole wave.
    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);
    const uint64_t est_p_ndv = std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts);
    uint64_t part_ht_cap = NextPow2(std::max<uint64_t>(256ULL, est_p_ndv * 2ULL));
    const uint64_t max_batch_ht_bytes = std::max<uint64_t>(l2_target * 2ULL, 16ULL << 20);
    const uint32_t target_batch_rows = std::max<uint32_t>(
        max_part_rows,
        static_cast<uint32_t>(std::min<uint64_t>(4194304ULL, std::max<uint64_t>(262144ULL, total_passing / 8u))));

    DeviceBuf d_p_row_slots, d_p_row_gids, d_p_rep, d_p_ctrl, d_p_entries, d_p_slot_gid;
    StreamSyncGuard part_guard;
    part_guard.Arm(stream);
    if (!d_p_ctrl.Alloc(2u * sizeof(uint32_t), &tracker)) return TENZZA_AGG_OK;

    uint32_t global_groups = 0u;
    GaggAggSet part_aggs = ctx.aggs;
    part_aggs.global_filter = nullptr;
    const bool has_non_dist = HasAnyNonDistinctAgg(part_aggs);

    for (uint32_t p_base = 0u; p_base < num_parts;) {
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        while (p_base < num_parts && h_part_off[p_base + 1u] == h_part_off[p_base]) ++p_base;
        if (p_base >= num_parts) break;
        // Pick a wave [p_base .. p_base + cur_b - 1] whose total HT fits inside L2 target
        // and whose combined row slice stays within target_batch_rows.
        uint32_t max_b_for_ht = static_cast<uint32_t>(
            std::max<uint64_t>(1ULL, max_batch_ht_bytes / std::max<uint64_t>(1ULL, part_ht_cap * 12ULL)));
        max_b_for_ht = std::min<uint32_t>(max_b_for_ht, std::min<uint32_t>(32u, num_parts - p_base));
        uint32_t cur_b = 0u;
        uint32_t batch_rows = 0u;
        uint32_t batch_max_p_rows = 0u;
        while (cur_b < max_b_for_ht) {
            const uint32_t p = p_base + cur_b;
            const uint32_t p_cnt = h_part_off[p + 1u] - h_part_off[p];
            if (cur_b > 0u && batch_rows + p_cnt > target_batch_rows) break;
            batch_rows += p_cnt;
            if (p_cnt > batch_max_p_rows) batch_max_p_rows = p_cnt;
            ++cur_b;
        }
        if (cur_b == 0u) cur_b = 1u;
        if (batch_rows == 0u) {
            p_base += cur_b;
            continue;
        }

        const uint32_t batch_row_base = h_part_off[p_base];
        const size_t row_buf_bytes = static_cast<size_t>(batch_rows) * sizeof(uint32_t);
        if (d_p_row_slots.bytes < row_buf_bytes) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            d_p_row_slots.Reset();
            d_p_row_gids.Reset();
            d_p_rep.Reset();
            if (!d_p_row_slots.Alloc(row_buf_bytes, &tracker) ||
                !d_p_row_gids.Alloc(row_buf_bytes, &tracker) ||
                !d_p_rep.Alloc(row_buf_bytes, &tracker)) {
                return TENZZA_AGG_OK;
            }
        }

        uint64_t max_p_cap =
            NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(batch_max_p_rows) * 2ULL));
        uint64_t cur_ht_cap = std::min<uint64_t>(max_p_cap, std::max<uint64_t>(256ULL, part_ht_cap));
        uint32_t batch_ng = 0u;
        bool batch_ok = false;

        for (uint32_t attempt = 0u; attempt < 16u; ++attempt) {
            const size_t need_entries =
                static_cast<size_t>(cur_b) * static_cast<size_t>(cur_ht_cap) * sizeof(uint64_t);
            const size_t need_sgid =
                static_cast<size_t>(cur_b) * static_cast<size_t>(cur_ht_cap) * sizeof(uint32_t);
            if (d_p_entries.bytes < need_entries || d_p_slot_gid.bytes < need_sgid) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                d_p_entries.Reset();
                d_p_slot_gid.Reset();
                if (!d_p_entries.Alloc(need_entries, &tracker) ||
                    !d_p_slot_gid.Alloc(need_sgid, &tracker)) {
                    if (cur_b > 1u) {
                        // Retry from the same p_base with a smaller single-partition batch.
                        cur_b = 1u;
                        batch_rows = h_part_off[p_base + 1u] - batch_row_base;
                        batch_max_p_rows = batch_rows;
                        max_p_cap = NextPow2(
                            std::max<uint64_t>(256ULL, static_cast<uint64_t>(batch_max_p_rows) * 2ULL));
                        cur_ht_cap = std::min<uint64_t>(cur_ht_cap, max_p_cap);
                        const size_t single_e = static_cast<size_t>(cur_ht_cap) * sizeof(uint64_t);
                        const size_t single_s = static_cast<size_t>(cur_ht_cap) * sizeof(uint32_t);
                        if (!d_p_entries.Alloc(single_e, &tracker) ||
                            !d_p_slot_gid.Alloc(single_s, &tracker)) {
                            return TENZZA_AGG_OK;
                        }
                    } else {
                        return TENZZA_AGG_OK;
                    }
                }
            }
            const size_t cur_e_bytes =
                static_cast<size_t>(cur_b) * static_cast<size_t>(cur_ht_cap) * sizeof(uint64_t);
            if (HipFail(hipMemsetAsync(d_p_entries.ptr, 0xFF, cur_e_bytes, stream)) ||
                HipFail(hipMemsetAsync(d_p_ctrl.ptr, 0, 2u * sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t iblocks = std::max<uint32_t>(
                1u, std::min<uint32_t>((sm_cnt * 4u + cur_b - 1u) / cur_b,
                                       std::max<uint32_t>(1u, GridBlocksFor(batch_max_p_rows))));
            const uint32_t cblocks = std::max<uint32_t>(
                1u, std::min<uint32_t>((sm_cnt * 4u + cur_b - 1u) / cur_b,
                                       std::max<uint32_t>(1u, GridBlocksFor(cur_ht_cap))));
            L2DistBatchPartInsertKernel<<<dim3(iblocks, cur_b, 1u), kBlockThreads, 0, stream>>>(
                ctx.keys, kp, key_mode, d_part_rows.As<uint32_t>(), d_part_off.As<uint32_t>(),
                p_base, batch_row_base, cur_ht_cap, d_p_entries.As<uint64_t>(),
                d_p_row_slots.As<uint32_t>(), d_p_ctrl.As<uint32_t>());
            L2DistBatchCompactSlotsKernel<<<dim3(cblocks, cur_b, 1u), kBlockThreads, 0, stream>>>(
                d_p_entries.As<uint64_t>(), cur_ht_cap, batch_rows, d_p_ctrl.As<uint32_t>(),
                d_p_slot_gid.As<uint32_t>(), d_p_rep.As<uint32_t>(),
                d_p_ctrl.As<uint32_t>() + 1u);
            uint32_t h_ctrl[2] = {0u, 0u};
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(sc.h_meta(), d_p_ctrl.ptr, sizeof(h_ctrl),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(h_ctrl, sc.h_meta(), sizeof(h_ctrl));
            if (h_ctrl[0] == 0u) {
                batch_ng = h_ctrl[1];
                if (cur_ht_cap > part_ht_cap) part_ht_cap = cur_ht_cap;
                batch_ok = true;
                break;
            }
            if (cur_ht_cap >= max_p_cap) break;
            cur_ht_cap = std::min<uint64_t>(max_p_cap, cur_ht_cap << 1u);
        }
        if (!batch_ok) return TENZZA_AGG_OK;
        if (batch_ng == 0u) {
            p_base += cur_b;
            continue;
        }
        if (static_cast<uint64_t>(global_groups) + static_cast<uint64_t>(batch_ng) > out_cap) {
            result->out_num_groups =
                static_cast<uint64_t>(global_groups) + static_cast<uint64_t>(batch_ng);
            handled_out = true;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }

        const uint32_t mblocks = std::max<uint32_t>(
            1u, std::min<uint32_t>((sm_cnt * 4u + cur_b - 1u) / cur_b,
                                   std::max<uint32_t>(1u, GridBlocksFor(batch_max_p_rows))));
        L2DistBatchMapRowGidsKernel<<<dim3(mblocks, cur_b, 1u), kBlockThreads, 0, stream>>>(
            d_part_off.As<uint32_t>(), p_base, batch_row_base, cur_ht_cap,
            d_p_row_slots.As<uint32_t>(), d_p_slot_gid.As<uint32_t>(), d_p_row_gids.As<uint32_t>());
        L2CopyRepSliceKernel<<<std::max<uint32_t>(1u, GridBlocksFor(batch_ng)), kBlockThreads, 0,
                               stream>>>(
            d_p_rep.As<uint32_t>(), batch_ng, d_rep_rows.As<uint32_t>(), global_groups);
        if (has_non_dist) {
            const uint32_t bgrid = std::max<uint32_t>(1u, GridBlocksFor(batch_rows));
            L2DistAccumNonDistinctKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                part_aggs, d_part_rows.As<uint32_t>(), batch_row_base,
                d_p_row_gids.As<uint32_t>(), batch_rows, dst_soa, global_groups);
            if (ctx.has_any_var) {
                L2DistVarPass2Kernel<<<bgrid, kBlockThreads, 0, stream>>>(
                    part_aggs, d_part_rows.As<uint32_t>(), batch_row_base,
                    d_p_row_gids.As<uint32_t>(), batch_rows, dst_soa, global_groups);
            }
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < part_aggs.num_aggs; ++a) {
            if (part_aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), part_aggs.aggs[a], nullptr,
                d_part_rows.As<uint32_t>() + batch_row_base, d_p_row_gids.As<uint32_t>(),
                batch_rows, batch_ng, dst_soa.ptrs[a].u64_a + global_groups, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }
        global_groups += batch_ng;
        p_base += cur_b;
    }

    if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    d_p_entries.Reset(); d_p_slot_gid.Reset(); d_p_row_slots.Reset();
    d_p_row_gids.Reset(); d_p_rep.Reset(); d_p_ctrl.Reset(); d_part_off.Reset(); d_part_rows.Reset();
    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, global_groups,
                                                d_rep_rows.As<uint32_t>(), dst_soa, nullptr, false, result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    result->out_num_groups = global_groups;
    result->executed_variant = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                                   ? TENZZA_AGG_VARIANT_L2_RADIX : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    result->spill_triggered = 0u;
    result->partitions_processed = num_parts;
    part_guard.Disarm();
    outer_guard.Disarm();
    handled_out = true;
    return TENZZA_AGG_OK;
}

} // namespace tenzza::agg

// ============================================================================
// Public C ABI: Single-Pass L2-Radix + 64b/256b Bitmask Distinct Aggregation
// ============================================================================

extern "C" int32_t tenzza_agg_l2_radix_bitmask_eval(const TenzzaTableDesc *table,
                                                    const TenzzaAggPlanDesc *plan,
                                                    const TenzzaBitmaskDistinctHint *hints,
                                                    uint32_t num_hints,
                                                    TenzzaAggResultDesc *result_inout,
                                                    int32_t device_id) {
    using namespace tenzza::agg;

    if (!table || !plan || !result_inout) return TENZZA_AGG_ERR_INVALID_ARG;
    if (num_hints > 0u && !hints) return TENZZA_AGG_ERR_INVALID_ARG;
    if (num_hints == 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
    if (plan->num_aggs == 0u || plan->num_aggs > TENZZA_AGG_MAX_AGGS || !plan->aggs ||
        !result_inout->out_agg_cols || plan->num_keys > TENZZA_AGG_MAX_KEYS ||
        (plan->num_keys > 0u && !plan->keys) || (table->num_cols > 0u && !table->cols)) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (plan->has_limit != 0u || table->row_count > static_cast<uint64_t>(UINT32_MAX - 1u)) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const int32_t vrc = ValidateDevice(device_id);
    if (vrc != TENZZA_AGG_OK) return vrc;

    int32_t agg_hint_map[TENZZA_AGG_MAX_AGGS];
    for (uint32_t a = 0u; a < TENZZA_AGG_MAX_AGGS; ++a) agg_hint_map[a] = -1;
    uint32_t total_bm_words = 0u;
    for (uint32_t i = 0u; i < num_hints; ++i) {
        const TenzzaBitmaskDistinctHint &h = hints[i];
        if (h.agg_index >= plan->num_aggs || agg_hint_map[h.agg_index] >= 0) return TENZZA_AGG_ERR_INVALID_ARG;
        if (h.stats_verified == 0u || plan->aggs[h.agg_index].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT ||
            (h.max_span != 64u && h.max_span != 256u)) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (h.is_signed != 0u) {
            if (h.max_val < h.min_val ||
                (static_cast<uint64_t>(h.max_val) - static_cast<uint64_t>(h.min_val)) >= static_cast<uint64_t>(h.max_span)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
        } else {
            const uint64_t umin = static_cast<uint64_t>(h.min_val), umax = static_cast<uint64_t>(h.max_val);
            if (umax < umin || (umax - umin) >= static_cast<uint64_t>(h.max_span)) return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        agg_hint_map[h.agg_index] = static_cast<int32_t>(i);
        total_bm_words += (h.max_span == 64u) ? 1u : 4u;
    }
    if (total_bm_words == 0u || total_bm_words > kBmMaxWordsPerGroup) return TENZZA_AGG_ERR_UNSUPPORTED;

    BmPlanDev hplan{};
    hplan.num_keys = plan->num_keys;
    hplan.num_aggs = plan->num_aggs;
    hplan.total_bm_words = total_bm_words;
    hplan.global_filter = plan->d_global_filter_bitmask_or_null;

    std::vector<std::shared_ptr<void>> pins;
    std::vector<tenzza::expr::tiny::TinyAluProgV2> h_tiny_progs;
    int32_t key_tiny_idx[2] = {-1, -1};
    int32_t std_tiny_idx[TENZZA_AGG_MAX_AGGS], hint_tiny_idx[TENZZA_AGG_MAX_AGGS];
    for (uint32_t i = 0u; i < TENZZA_AGG_MAX_AGGS; ++i) { std_tiny_idx[i] = -1; hint_tiny_idx[i] = -1; }

    auto resolve_scalar = [&](uint8_t is_expr, const TenzzaExprProgramDesc *prog, uint32_t col_idx,
                              bool distinct_only, tenzza::expr::CompressedFixedColDev &col_out,
                              uint8_t &dtype_out, int32_t &tiny_idx_out) -> int32_t {
        if (is_expr != 0u) {
            if (!prog) return TENZZA_AGG_ERR_INVALID_ARG;
            if (distinct_only ? !IsBmDistinctInputDType(prog->output_dtype) : !IsBmFixedScalarDType(prog->output_dtype)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            tenzza::expr::tiny::TinyAluProgV2 tp{};
            bool used_comp = false;
            if (!tenzza::expr::tiny::TryCompileTinyAluProgV2(
                    *prog, table->cols, table->num_cols, table->row_count, device_id, pins, tp, used_comp)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            dtype_out = tp.output_dtype;
            tiny_idx_out = static_cast<int32_t>(h_tiny_progs.size());
            h_tiny_progs.push_back(tp);
            return TENZZA_AGG_OK;
        }
        if (col_idx >= table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
        const TenzzaColumnView &cv = table->cols[col_idx];
        if (cv.d_indexed_row_ids != nullptr) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (distinct_only ? !IsBmDistinctInputDType(cv.dtype) : !IsBmFixedScalarDType(cv.dtype)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        bool used_comp = false;
        if (tenzza::expr::ResolveCompressedOrFlatCol(cv, table->row_count, device_id, pins, col_out, used_comp) != TENZZA_EXPR_OK) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        dtype_out = static_cast<uint8_t>(cv.dtype);
        tiny_idx_out = -1;
        return TENZZA_AGG_OK;
    };

    GaggResolvedContext str_ctx;
    std::vector<GaggFlexVarcharRef> h_flex;
    std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> h_vnative;
    std::vector<uint8_t> h_need_ephem;
    DeviceBuf d_flex_buf;

    if (plan->num_keys == 0u) {
        hplan.key_mode = 0;
    } else if (plan->num_keys <= 2u) {
        bool all_fixed = true;
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            const TenzzaAggKeySpec &ks = plan->keys[k];
            if (ks.collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            if (ks.is_expr == 0u) {
                if (ks.col_idx >= table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
                if (!IsBmFixedScalarDType(table->cols[ks.col_idx].dtype)) all_fixed = false;
            }
        }
        if (all_fixed) {
            hplan.key_mode = (plan->num_keys == 1u) ? 1 : 2;
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                const TenzzaAggKeySpec &ks = plan->keys[k];
                const int32_t krc = resolve_scalar(ks.is_expr, ks.expr_program_or_null, ks.col_idx, false,
                                                   hplan.fkeys[k].col, hplan.fkeys[k].dtype, key_tiny_idx[k]);
                if (krc != TENZZA_AGG_OK) return krc;
                if (hplan.fkeys[k].dtype == TENZZA_DTYPE_F32 || hplan.fkeys[k].dtype == TENZZA_DTYPE_F64) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                hplan.fkeys[k].has_expr = (key_tiny_idx[k] >= 0) ? 1u : 0u;
                if (result_inout->out_key_cols != nullptr &&
                    result_inout->out_key_cols[k].dtype != static_cast<int32_t>(hplan.fkeys[k].dtype)) {
                    return TENZZA_AGG_ERR_INVALID_ARG;
                }
            }
        } else if (plan->num_keys == 1u && plan->keys[0].is_expr == 0u &&
                   table->cols[plan->keys[0].col_idx].dtype == TENZZA_DTYPE_VARCHAR) {
            hplan.key_mode = 3;
            int32_t flex_idx = -1;
            const int32_t rrc = ResolveInputColumn(
                table->cols[plan->keys[0].col_idx], table->row_count, device_id, str_ctx, h_flex,
                h_vnative, h_need_ephem, false, flex_idx, hplan.str_key_col, nullptr);
            if (rrc != TENZZA_AGG_OK) return rrc;
            if (result_inout->out_key_cols != nullptr &&
                result_inout->out_key_cols[0].dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_INVALID_ARG;
        } else {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
    } else {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    uint16_t cur_bm_woff = 0u;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (as.val_transform != TENZZA_AGG_VAL_IDENTITY) return TENZZA_AGG_ERR_UNSUPPORTED;
        const int32_t odt = result_inout->out_agg_cols[a].dtype;

        if (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            const int32_t hi = agg_hint_map[a];
            if (hi < 0) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (odt != TENZZA_DTYPE_I64 && odt != TENZZA_DTYPE_U64) return TENZZA_AGG_ERR_INVALID_ARG;
            const TenzzaBitmaskDistinctHint &h = hints[hi];
            BmDistinctHintDev hd{};
            hd.min_val = h.min_val; hd.max_val = h.max_val; hd.agg_index = a;
            hd.max_span = h.max_span; hd.word_offset = cur_bm_woff;
            cur_bm_woff += (h.max_span == 64u) ? 1u : 4u;
            hd.is_signed = h.is_signed;
            hd.has_filter = as.has_filter_mask ? 1u : 0u;
            hd.filter_bits = as.d_filter_bitmask_or_null;
            uint8_t dummy_dt = 0u;
            const int32_t drc = resolve_scalar(as.has_expr_input, as.expr_input_or_null, as.value_col_idx, true,
                                               hd.col, dummy_dt, hint_tiny_idx[hplan.num_hints]);
            if (drc != TENZZA_AGG_OK) return drc;
            hd.has_expr = (hint_tiny_idx[hplan.num_hints] >= 0) ? 1u : 0u;
            hplan.hints[hplan.num_hints++] = hd;
            continue;
        }
        if (as.agg_op < TENZZA_AGG_OP_COUNT_STAR || as.agg_op > TENZZA_AGG_OP_MAX) return TENZZA_AGG_ERR_UNSUPPORTED;

        BmStdAggDev sa{};
        sa.agg_op = as.agg_op; sa.agg_index = a; sa.out_dtype = static_cast<uint8_t>(odt);
        sa.has_filter = as.has_filter_mask ? 1u : 0u; sa.filter_bits = as.d_filter_bitmask_or_null;
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            const int32_t arc = resolve_scalar(as.has_expr_input, as.expr_input_or_null, as.value_col_idx, false,
                                               sa.col, sa.in_dtype, std_tiny_idx[hplan.num_std_aggs]);
            if (arc != TENZZA_AGG_OK) return arc;
            sa.has_expr = (std_tiny_idx[hplan.num_std_aggs] >= 0) ? 1u : 0u;
            if (as.agg_op == TENZZA_AGG_OP_SUM_I128 &&
                (sa.in_dtype == TENZZA_DTYPE_F32 || sa.in_dtype == TENZZA_DTYPE_F64)) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (as.agg_op == TENZZA_AGG_OP_AVG &&
                (tenzza::expr::IsSignedIntDType(sa.in_dtype) || tenzza::expr::IsUnsignedIntDType(sa.in_dtype))) {
                sa.is_int_avg = 1u;
            }
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR || as.agg_op == TENZZA_AGG_OP_COUNT) {
            if (odt != TENZZA_DTYPE_I64 && odt != TENZZA_DTYPE_U64) return TENZZA_AGG_ERR_INVALID_ARG;
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
            if (odt != TENZZA_DTYPE_I128 && odt != TENZZA_DTYPE_I64) return TENZZA_AGG_ERR_UNSUPPORTED;
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
            if (odt != TENZZA_DTYPE_F64 && odt != TENZZA_DTYPE_F32) return TENZZA_AGG_ERR_UNSUPPORTED;
        } else if (odt != static_cast<int32_t>(sa.in_dtype)) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        hplan.std_aggs[hplan.num_std_aggs++] = sa;
    }

    ScratchBudgetTracker tracker(plan->vram_budget_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 8192u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, nullptr)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (!h_flex.empty()) {
        if (!d_flex_buf.Alloc(h_flex.size() * sizeof(GaggFlexVarcharRef), &tracker) ||
            HipFail(hipMemcpyAsync(d_flex_buf.ptr, h_flex.data(), h_flex.size() * sizeof(GaggFlexVarcharRef),
                                   hipMemcpyHostToDevice, stream))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        hplan.str_key_col.d_flex = d_flex_buf.As<GaggFlexVarcharRef>();
    }
    DeviceBuf d_tiny_buf;
    if (!h_tiny_progs.empty()) {
        const size_t tb = h_tiny_progs.size() * sizeof(tenzza::expr::tiny::TinyAluProgV2);
        if (!d_tiny_buf.Alloc(tb, &tracker) ||
            HipFail(hipMemcpyAsync(d_tiny_buf.ptr, h_tiny_progs.data(), tb, hipMemcpyHostToDevice, stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        const auto *d_tp = d_tiny_buf.As<tenzza::expr::tiny::TinyAluProgV2>();
        for (uint32_t k = 0u; k < 2u; ++k) if (key_tiny_idx[k] >= 0) hplan.fkeys[k].tiny_expr = d_tp + key_tiny_idx[k];
        for (uint32_t s = 0u; s < hplan.num_std_aggs; ++s) if (std_tiny_idx[s] >= 0) hplan.std_aggs[s].tiny_expr = d_tp + std_tiny_idx[s];
        for (uint32_t h = 0u; h < hplan.num_hints; ++h) if (hint_tiny_idx[h] >= 0) hplan.hints[h].tiny_expr = d_tp + hint_tiny_idx[h];
    }

    DeviceBuf d_plan_buf;
    if (!d_plan_buf.Alloc(sizeof(BmPlanDev), &tracker) ||
        HipFail(hipMemcpyAsync(d_plan_buf.ptr, &hplan, sizeof(BmPlanDev), hipMemcpyHostToDevice, stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const BmPlanDev *d_plan_ptr = d_plan_buf.As<BmPlanDev>();

    if (hplan.key_mode == 0 && result_inout->capacity_groups < 1ULL) {
        result_inout->out_num_groups = 1ULL;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }
    if (hplan.key_mode != 0 && table->row_count == 0ULL) return FinalizeBmEmptyGrouped(stream, plan, result_inout);

    DeviceBuf d_owned_rep;
    uint32_t *d_rep_out = result_inout->d_rep_row_ids_out;
    if (hplan.key_mode == 3 && d_rep_out == nullptr && result_inout->capacity_groups > 0ULL) {
        if (!d_owned_rep.Alloc(static_cast<size_t>(result_inout->capacity_groups) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        d_rep_out = d_owned_rep.As<uint32_t>();
    }

    BmOutViewsDev ov{};
    ov.capacity_groups = result_inout->capacity_groups;
    ov.d_rep_out = d_rep_out;
    ov.has_out_keys = (result_inout->out_key_cols != nullptr && plan->num_keys > 0u) ? 1u : 0u;
    if (ov.has_out_keys != 0u && (hplan.key_mode == 1 || hplan.key_mode == 2)) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (result_inout->capacity_groups > 0ULL && !result_inout->out_key_cols[k].d_data) return TENZZA_AGG_ERR_INVALID_ARG;
            ov.out_key_data[k] = result_inout->out_key_cols[k].d_data;
            ov.out_key_valid[k] = result_inout->out_key_cols[k].d_valid_bits;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (result_inout->capacity_groups > 0ULL && !result_inout->out_agg_cols[a].d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        ov.out_agg_data[a] = result_inout->out_agg_cols[a].d_data;
        ov.out_agg_valid[a] = result_inout->out_agg_cols[a].d_valid_bits;
        ov.out_agg_dtype[a] = static_cast<uint8_t>(result_inout->out_agg_cols[a].dtype);
    }

    const size_t meta_cnt = 4u + TENZZA_AGG_MAX_AGGS;
    DeviceBuf d_meta, d_flags;
    StreamSyncGuard eval_guard;
    eval_guard.Arm(stream);
    if (!d_meta.Alloc(meta_cnt * sizeof(uint32_t), &tracker) || !d_flags.Alloc(8u * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_cnt * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_DEVICE_ALLOC;

    auto clear_out_valid_bits = [&](uint64_t cap_rows) -> bool {
        const uint64_t vw = NumBitmaskWords(cap_rows);
        if (vw == 0ULL) return true;
        const size_t vb = static_cast<size_t>(vw) * sizeof(uint64_t);
        if (ov.has_out_keys != 0u && (hplan.key_mode == 1 || hplan.key_mode == 2)) {
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                if (ov.out_key_valid[k] != nullptr && HipFail(hipMemsetAsync(ov.out_key_valid[k], 0, vb, stream))) return false;
            }
        }
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (ov.out_agg_valid[a] != nullptr && HipFail(hipMemsetAsync(ov.out_agg_valid[a], 0, vb, stream))) return false;
        }
        return true;
    };

    uint32_t h_flags[8]{}, h_meta[4u + TENZZA_AGG_MAX_AGGS]{};

    // --- Path A: Ungrouped (num_keys == 0) ---
    if (hplan.key_mode == 0) {
        if (!clear_out_valid_bits(1ULL)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        DeviceBuf d_std_one, d_bm_one;
        const size_t std_b = std::max<size_t>(1u, hplan.num_std_aggs) * sizeof(BmAggSlot);
        const size_t bm_b = static_cast<size_t>(hplan.total_bm_words) * sizeof(uint64_t);
        if (!d_std_one.Alloc(std_b, &tracker) || !d_bm_one.Alloc(bm_b, &tracker) ||
            HipFail(hipMemsetAsync(d_bm_one.ptr, 0, bm_b, stream))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        BmInitSlotsKernel<<<1u, 1u, 0, stream>>>(d_plan_ptr, 1ULL, d_std_one.As<BmAggSlot>());
        if (table->row_count > 0ULL) {
            const uint32_t grid = std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(table->row_count)));
            BmUngroupedKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_plan_ptr, table->row_count, d_std_one.As<BmAggSlot>(), d_bm_one.As<uint64_t>(), d_flags.As<uint32_t>());
        }
        BmFinalizeUngroupedKernel<<<1u, 1u, 0, stream>>>(
            d_plan_ptr, ov, d_std_one.As<BmAggSlot>(), d_bm_one.As<uint64_t>(), d_meta.As<uint32_t>(), d_flags.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_meta, d_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (h_flags[2] != 0u || h_meta[1] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
        if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            result_inout->out_agg_cols[a].row_count = 1ULL;
            result_inout->out_agg_cols[a].has_nulls = (h_meta[4u + a] != 0u) ? 1u : 0u;
        }
        result_inout->out_num_groups = 1ULL;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 1u;
        result_inout->peak_scratch_bytes = tracker.peak_bytes;
        eval_guard.Disarm();
        return TENZZA_AGG_OK;
    }

    // --- Hardware-Agnostic L2 Sizing from DeviceContext ---
    const auto &prof = tenzza::runtime::GetDeviceContext(device_id).Profile();
    const uint64_t l2_bytes = prof.l2_cache_bytes;
    const uint64_t l2_half = std::max<uint64_t>(l2_bytes / 2ULL, 1ULL << 20);
    const uint64_t n = table->row_count;

    uint64_t est_ndv = (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n) : std::min<uint64_t>(n, 65536ULL);
    if (plan->ndv_hint == 0ULL && n >= 262144ULL) {
        DeviceBuf d_samp;
        const size_t sb = AlignUp(static_cast<size_t>(kBmSampleCap) * sizeof(uint64_t)) +
                          AlignUp(static_cast<size_t>(kBmSampleCap) * sizeof(uint32_t)) + AlignUp(3u * sizeof(uint32_t));
        if (d_samp.Alloc(sb, &tracker) && !HipFail(hipMemsetAsync(d_samp.ptr, 0, d_samp.bytes, stream))) {
            BumpAlloc sba(d_samp.As<uint8_t>(), d_samp.bytes);
            auto *d_sht = sba.Alloc<uint64_t>(kBmSampleCap);
            auto *d_scnt = sba.Alloc<uint32_t>(kBmSampleCap);
            auto *d_sstat = sba.Alloc<uint32_t>(3u);
            uint64_t step = n / kBmSampleRows;
            if (step > 1ULL && (step & 1ULL) == 0ULL) --step;
            BmSampleNdvKernel<<<kBmSampleRows / kBlockThreads, kBlockThreads, 0, stream>>>(
                d_plan_ptr, n, step, d_sht, d_scnt, d_sstat, d_flags.As<uint32_t>());
            uint32_t h_st[3]{};
            if (!HipFail(hipGetLastError()) &&
                !HipFail(hipMemcpyAsync(h_st, d_sstat, sizeof(h_st), hipMemcpyDeviceToHost, stream)) &&
                !HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) &&
                SyncStream(stream)) {
                if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
                if (h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
                const uint64_t s_dist = h_st[1], s_ge2 = h_st[2];
                if (s_dist > 0ULL) {
                    const uint64_t sing = (s_dist > s_ge2) ? (s_dist - s_ge2) : 0ULL;
                    const uint64_t est = (s_ge2 == 0ULL) ? n : (s_dist + (sing * sing) / (2ULL * s_ge2));
                    est_ndv = std::min<uint64_t>(n, std::max<uint64_t>(s_dist, est));
                }
            }
        }
    }

    const uint64_t slot_bytes = sizeof(uint64_t) + sizeof(uint32_t) +
                                static_cast<uint64_t>(hplan.num_std_aggs) * sizeof(BmAggSlot) +
                                static_cast<uint64_t>(hplan.total_bm_words) * sizeof(uint64_t);
    uint32_t parts_processed = 1u;
    bool finished = false;

    // --- Path B: Single-Pass L2-Resident Hash + Bitmask ---
    const uint64_t single_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
    if (single_cap <= (1ULL << 20u) && single_cap * slot_bytes <= l2_half) {
        uint64_t ht_cap = single_cap;
        for (uint32_t attempt = 0u; attempt < 2u && ht_cap * slot_bytes <= l2_bytes; ++attempt) {
            const uint64_t slot_stride = (hplan.key_mode == 1) ? (ht_cap + 2ULL) : ht_cap;
            DeviceBuf d_ht_main, d_ht_rep, d_std, d_bm;
            StreamSyncGuard b_guard;
            b_guard.Arm(stream);
            const size_t std_b = std::max<size_t>(1u, static_cast<size_t>(slot_stride) * hplan.num_std_aggs) * sizeof(BmAggSlot);
            const size_t bm_b = static_cast<size_t>(slot_stride) * hplan.total_bm_words * sizeof(uint64_t);
            if (!d_ht_main.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                !d_ht_rep.Alloc(static_cast<size_t>(slot_stride) * sizeof(uint32_t), &tracker) ||
                !d_std.Alloc(std_b, &tracker) || !d_bm.Alloc(bm_b, &tracker)) break;
            if (HipFail(hipMemsetAsync(d_ht_main.ptr, 0xFF, d_ht_main.bytes, stream)) ||
                HipFail(hipMemsetAsync(d_ht_rep.ptr, 0xFF, d_ht_rep.bytes, stream)) ||
                HipFail(hipMemsetAsync(d_bm.ptr, 0, d_bm.bytes, stream)) ||
                HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_cnt * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (hplan.num_std_aggs > 0u) {
                BmInitSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(slot_stride)), kBlockThreads, 0, stream>>>(
                    d_plan_ptr, slot_stride, d_std.As<BmAggSlot>());
            }
            const uint32_t igrid = std::min<uint32_t>(2048u, std::max<uint32_t>(1u, GridBlocksFor(n)));
            BmGroupedInsertKernel<<<dim3(igrid, 1u, 1u), kBlockThreads, 0, stream>>>(
                d_plan_ptr, nullptr, nullptr, 0u, 1u, n, ht_cap, slot_stride, d_ht_main.As<uint64_t>(),
                d_ht_rep.As<uint32_t>(), d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_flags.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
            if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (h_flags[4] != 0u) { ht_cap <<= 1u; continue; }
            if (!clear_out_valid_bits(result_inout->capacity_groups)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            BmCompactBatchKernel<<<dim3(std::max<uint32_t>(1u, GridBlocksFor(slot_stride)), 1u, 1u), kBlockThreads, 0, stream>>>(
                d_plan_ptr, ov, 1u, ht_cap, slot_stride, d_ht_main.As<uint64_t>(), d_ht_rep.As<uint32_t>(),
                d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_meta.As<uint32_t>(), d_flags.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            parts_processed = 1u; finished = true; b_guard.Disarm(); break;
        }
    }

    // --- Path C: High-Cardinality L2-Radix Partitioned Execution ---
    if (!finished) {
        uint32_t num_parts = kBmMinParts;
        if (plan->partition_bits >= 4u && plan->partition_bits <= 9u) num_parts = 1u << plan->partition_bits;
        else {
            while (num_parts < kBmMaxParts) {
                const uint64_t p_ndv = std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts);
                if (NextPow2(p_ndv * 2ULL) * slot_bytes <= l2_half) break;
                num_parts <<= 1u;
            }
        }
        const uint32_t hist_blocks = std::min<uint32_t>(
            kBmMaxHistBlocks, std::min<uint32_t>(std::max<uint32_t>(1u, prof.multiprocessor_count) * 8u,
                                                 std::max<uint32_t>(1u, GridBlocksFor(n))));
        const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);
        size_t scan_tmp = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), hist_len + 1u, nullptr))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        DeviceBuf d_hist, d_boff, d_scan_tmp, d_part_off;
        if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
            !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
            !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker) ||
            !d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        BmRadixPartKernel<false><<<hist_blocks, kBlockThreads, 0, stream>>>(
            d_plan_ptr, n, num_parts, d_hist.As<uint32_t>(), nullptr, d_flags.As<uint32_t>());
        size_t st = d_scan_tmp.bytes;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(
                d_scan_tmp.ptr, st, d_hist.As<uint32_t>(), d_boff.As<uint32_t>(), hist_len + 1u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        BmExtractPartOffKernel<<<(num_parts + 256u) / 256u, 256u, 0, stream>>>(
            d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
        std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
        const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
        if (h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
        std::memcpy(h_part_off.data(), sc.h_meta(), poff_bytes);
        const uint32_t total_passing = h_part_off[num_parts];
        if (total_passing == 0u) return FinalizeBmEmptyGrouped(stream, plan, result_inout);

        d_hist.Reset(); d_scan_tmp.Reset();
        bool use_packed16 =
            (hplan.key_mode == 1 && !IsFloatKeyDType(hplan.fkeys[0].dtype) &&
             hplan.fkeys[0].has_expr == 0u && hplan.hints[0].has_expr == 0u &&
             hplan.num_hints == 1u && hplan.hints[0].max_span <= 64u && hplan.hints[0].has_filter == 0u &&
             hplan.num_std_aggs <= 1u && result_inout->d_rep_row_ids_out == nullptr);
        if (use_packed16 && hplan.num_std_aggs == 1u) {
            const auto &sa0 = hplan.std_aggs[0];
            const bool ok_op = (sa0.agg_op == TENZZA_AGG_OP_COUNT_STAR || sa0.agg_op == TENZZA_AGG_OP_COUNT ||
                                sa0.agg_op == TENZZA_AGG_OP_MIN || sa0.agg_op == TENZZA_AGG_OP_MAX ||
                                sa0.agg_op == TENZZA_AGG_OP_SUM_I128);
            const bool ok_dt = (sa0.agg_op == TENZZA_AGG_OP_COUNT_STAR || sa0.agg_op == TENZZA_AGG_OP_COUNT ||
                                (sa0.in_dtype != TENZZA_DTYPE_F32 && sa0.in_dtype != TENZZA_DTYPE_F64 &&
                                 sa0.in_dtype <= TENZZA_DTYPE_BOOL));
            if (sa0.has_filter != 0u || !ok_op || !ok_dt) use_packed16 = false;
        }
        DeviceBuf d_part_packed;
        DeviceBuf d_part_rows;
        if (use_packed16 && d_part_packed.Alloc(static_cast<size_t>(total_passing) * sizeof(BmPackedRow16), &tracker)) {
            if (HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            BmRadixPartPackedKernel<true><<<hist_blocks, kBlockThreads, 0, stream>>>(
                d_plan_ptr, n, num_parts, d_boff.As<uint32_t>(), d_part_packed.As<BmPackedRow16>(), d_flags.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
            if (h_flags[0] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (h_flags[1] != 0u) {
                d_part_packed.Reset();
                use_packed16 = false;
            }
        } else {
            use_packed16 = false;
        }
        if (!use_packed16) {
            if (!d_part_rows.Alloc(static_cast<size_t>(total_passing) * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            BmRadixPartKernel<true><<<hist_blocks, kBlockThreads, 0, stream>>>(
                d_plan_ptr, n, num_parts, d_boff.As<uint32_t>(), d_part_rows.As<uint32_t>(), d_flags.As<uint32_t>());
            if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        d_boff.Reset();

        uint32_t max_np = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) max_np = std::max(max_np, h_part_off[p + 1u] - h_part_off[p]);
        const uint64_t max_p_cap = NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(max_np) * 2ULL));
        uint64_t part_ht_cap = std::min<uint64_t>(max_p_cap, NextPow2(std::max<uint64_t>(256ULL, ((est_ndv + num_parts - 1ULL) / num_parts) * 2ULL)));

        for (uint32_t attempt = 0u; attempt < 4u; ++attempt) {
            const uint64_t slot_stride = (hplan.key_mode == 1) ? (part_ht_cap + 2ULL) : part_ht_cap;
            const uint64_t ws_per_part = std::max<uint64_t>(4096ULL, slot_stride * slot_bytes);
            uint32_t batch_cnt = 1u;
            const uint32_t max_b = std::min<uint32_t>(num_parts, 16u);
            while ((batch_cnt << 1u) <= max_b && static_cast<uint64_t>(batch_cnt << 1u) * ws_per_part <= l2_bytes * 2ULL) batch_cnt <<= 1u;
            DeviceBuf d_ht_main, d_ht_rep, d_std, d_bm;
            StreamSyncGuard c_guard;
            c_guard.Arm(stream);
            bool alloc_ok = false;
            while (batch_cnt >= 1u) {
                const uint64_t tot_ht = static_cast<uint64_t>(batch_cnt) * part_ht_cap;
                const uint64_t tot_sl = static_cast<uint64_t>(batch_cnt) * slot_stride;
                const size_t std_b = std::max<size_t>(1u, static_cast<size_t>(tot_sl) * hplan.num_std_aggs) * sizeof(BmAggSlot);
                const size_t bm_b = static_cast<size_t>(tot_sl) * hplan.total_bm_words * sizeof(uint64_t);
                if (d_ht_main.Alloc(static_cast<size_t>(tot_ht) * sizeof(uint64_t), &tracker) &&
                    d_ht_rep.Alloc(static_cast<size_t>(tot_sl) * sizeof(uint32_t), &tracker) &&
                    d_std.Alloc(std_b, &tracker) && d_bm.Alloc(bm_b, &tracker)) { alloc_ok = true; break; }
                d_ht_main.Reset(); d_ht_rep.Reset(); d_std.Reset(); d_bm.Reset();
                if (batch_cnt == 1u) break;
                batch_cnt >>= 1u;
            }
            if (!alloc_ok) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_cnt * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream)) ||
                !clear_out_valid_bits(result_inout->capacity_groups)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

            for (uint32_t p0 = 0u; p0 < num_parts; p0 += batch_cnt) {
                if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
                const uint32_t bc = std::min<uint32_t>(batch_cnt, num_parts - p0);
                uint32_t b_max_np = 0u;
                for (uint32_t b = 0u; b < bc; ++b) b_max_np = std::max(b_max_np, h_part_off[p0 + b + 1u] - h_part_off[p0 + b]);
                if (b_max_np == 0u) continue;
                const uint64_t act_ht = static_cast<uint64_t>(bc) * part_ht_cap;
                const uint64_t act_sl = static_cast<uint64_t>(bc) * slot_stride;
                if (HipFail(hipMemsetAsync(d_ht_main.ptr, 0xFF, static_cast<size_t>(act_ht) * sizeof(uint64_t), stream)) ||
                    HipFail(hipMemsetAsync(d_ht_rep.ptr, 0xFF, static_cast<size_t>(act_sl) * sizeof(uint32_t), stream)) ||
                    HipFail(hipMemsetAsync(d_bm.ptr, 0, static_cast<size_t>(act_sl) * hplan.total_bm_words * sizeof(uint64_t), stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                if (hplan.num_std_aggs > 0u) {
                    BmInitSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(act_sl)), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, act_sl, d_std.As<BmAggSlot>());
                }
                const uint32_t igrid = std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(b_max_np)));
                if (use_packed16) {
                    BmGroupedInsertPackedKernel<<<dim3(igrid, bc, 1u), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, d_part_packed.As<BmPackedRow16>(), d_part_off.As<uint32_t>(), p0, bc,
                        part_ht_cap, slot_stride, d_ht_main.As<uint64_t>(), d_std.As<BmAggSlot>(),
                        d_bm.As<uint64_t>(), d_flags.As<uint32_t>());
                    BmCompactBatchPackedKernel<<<dim3(std::max<uint32_t>(1u, GridBlocksFor(part_ht_cap)), bc, 1u), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, ov, bc, part_ht_cap, slot_stride, d_ht_main.As<uint64_t>(),
                        d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_meta.As<uint32_t>(), d_flags.As<uint32_t>());
                } else {
                    BmGroupedInsertKernel<<<dim3(igrid, bc, 1u), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, d_part_rows.As<uint32_t>(), d_part_off.As<uint32_t>(), p0, bc, 0ULL, part_ht_cap, slot_stride,
                        d_ht_main.As<uint64_t>(), d_ht_rep.As<uint32_t>(), d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_flags.As<uint32_t>());
                    BmCompactBatchKernel<<<dim3(std::max<uint32_t>(1u, GridBlocksFor(slot_stride)), bc, 1u), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, ov, bc, part_ht_cap, slot_stride, d_ht_main.As<uint64_t>(), d_ht_rep.As<uint32_t>(),
                        d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_meta.As<uint32_t>(), d_flags.As<uint32_t>());
                }
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (HipFail(hipMemcpyAsync(h_meta, d_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
            if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (h_flags[4] != 0u) {
                if (part_ht_cap >= max_p_cap) return TENZZA_AGG_ERR_UNSUPPORTED;
                part_ht_cap = std::min<uint64_t>(max_p_cap, part_ht_cap << 1u);
                continue;
            }
            parts_processed = num_parts; finished = true; c_guard.Disarm(); break;
        }
    }

    if (!finished) return TENZZA_AGG_ERR_UNSUPPORTED;
    if (h_flags[2] != 0u || h_meta[1] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
    if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;

    const uint64_t out_groups = static_cast<uint64_t>(h_meta[0]);
    if (out_groups == 0ULL) return FinalizeBmEmptyGrouped(stream, plan, result_inout);
    if (out_groups > result_inout->capacity_groups) {
        result_inout->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    if (hplan.key_mode == 3 && ov.has_out_keys != 0u) {
        TenzzaColumnView &okc = result_inout->out_key_cols[0];
        if (!okc.d_offs) return TENZZA_AGG_ERR_INVALID_ARG;
        DeviceBuf d_slen, d_stot, d_sany;
        if (!d_slen.Alloc(static_cast<size_t>(out_groups + 1ULL) * sizeof(uint32_t), &tracker) ||
            !d_stot.Alloc(sizeof(uint64_t), &tracker) || !d_sany.Alloc(sizeof(uint32_t), &tracker) ||
            HipFail(hipMemsetAsync(d_stot.ptr, 0, sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_sany.ptr, 0, sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        BmShortStrLenKernel<<<std::max<uint32_t>(1u, GridBlocksFor(NumBitmaskWords(out_groups))), kBlockThreads, 0, stream>>>(
            hplan.str_key_col, d_rep_out, out_groups, d_slen.As<uint32_t>(), okc.d_valid_bits,
            d_sany.As<uint32_t>(), d_stot.As<uint64_t>(), d_flags.As<uint32_t>() + 3u);
        uint64_t htot = 0ULL; uint32_t hany = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&htot, d_stot.ptr, sizeof(htot), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&hany, d_sany.ptr, sizeof(hany), hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (htot > 0ULL && ((okc.byte_count > 0ULL && htot > okc.byte_count) || !okc.d_data)) {
            okc.byte_count = htot; result_inout->out_num_groups = out_groups; return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }
        size_t stb = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                nullptr, stb, d_slen.As<uint32_t>(), okc.d_offs, static_cast<size_t>(out_groups + 1ULL), nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_stmp;
        if (!d_stmp.Alloc(std::max<size_t>(kScratchAlign, stb), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        size_t ex_tb = d_stmp.bytes;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                d_stmp.ptr, ex_tb, d_slen.As<uint32_t>(), okc.d_offs, static_cast<size_t>(out_groups + 1ULL), stream)) ||
            (okc.d_lens != nullptr && HipFail(hipMemcpyAsync(okc.d_lens, d_slen.ptr, static_cast<size_t>(out_groups) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream)))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (htot > 0ULL) {
            BmShortStrUnpackKernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)), kBlockThreads, 0, stream>>>(
                hplan.str_key_col, d_rep_out, out_groups, okc.d_offs, static_cast<uint8_t *>(okc.d_data), d_flags.As<uint32_t>() + 3u);
        }
        if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        okc.row_count = out_groups; okc.byte_count = htot; okc.has_nulls = (hany != 0u) ? 1u : 0u;
    } else if (ov.has_out_keys != 0u) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            result_inout->out_key_cols[k].row_count = out_groups;
            result_inout->out_key_cols[k].has_nulls = (h_meta[2u + k] != 0u) ? 1u : 0u;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        result_inout->out_agg_cols[a].row_count = out_groups;
        result_inout->out_agg_cols[a].has_nulls = (h_meta[4u + a] != 0u) ? 1u : 0u;
    }
    result_inout->out_num_groups = out_groups;
    result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = parts_processed;
    result_inout->peak_scratch_bytes = tracker.peak_bytes;
    eval_guard.Disarm();
    return TENZZA_AGG_OK;
}
