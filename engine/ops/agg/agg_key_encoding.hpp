// SPDX-License-Identifier: Apache-2.0
// Inline key packing, key tuple hashing/equality/comparison, and VNative segment cursors.
#pragma once

#include "common/hash_and_keys/hash_primitives.hpp"
#include "common/hash_and_keys/key_encoding.hpp"
#include "ops/agg/agg_value_access.hpp"

namespace tenzza::agg {

__host__ __device__ inline uint64_t HashSingleValue(const GaggDeviceCol &col, uint64_t row) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        return tenzza::common::hash::SplitMix64(EncodeTotalOrderKey64(col, row));
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_BOOL:
    case TENZZA_DTYPE_F32:
    case TENZZA_DTYPE_F64:
        return tenzza::common::hash::SplitMix64(EncodeTotalOrderKey64(col, row));
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(col.data)[row];
        return tenzza::common::hash::CombineHash64(tenzza::common::hash::SplitMix64(v.lo), tenzza::common::hash::SplitMix64(static_cast<uint64_t>(v.hi)));
    }
    case TENZZA_DTYPE_VARCHAR:
        return HashVarcharRow(col, row);
    default:
        return 0ULL;
    }
}

__host__ __device__ inline bool SingleValuesEqual(const GaggDeviceCol &col, uint64_t row_a,
                                                  uint64_t row_b) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        return EncodeTotalOrderKey64(col, row_a) == EncodeTotalOrderKey64(col, row_b);
    }
    if (col.dtype == TENZZA_DTYPE_VARCHAR) return VarcharRowsEqual(col, row_a, row_b);
    if (col.dtype == TENZZA_DTYPE_I128) {
        const TenzzaI128 a = static_cast<const TenzzaI128 *>(col.data)[row_a];
        const TenzzaI128 b = static_cast<const TenzzaI128 *>(col.data)[row_b];
        return a.lo == b.lo && a.hi == b.hi;
    }
    return EncodeTotalOrderKey64(col, row_a) == EncodeTotalOrderKey64(col, row_b);
}

__host__ __device__ inline int CompareSingleValuesNonNull(const GaggDeviceCol &col, uint64_t row_a,
                                                          uint64_t row_b) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        const uint64_t ka = EncodeTotalOrderKey64(col, row_a);
        const uint64_t kb = EncodeTotalOrderKey64(col, row_b);
        return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    }
    if (col.dtype == TENZZA_DTYPE_VARCHAR) return CompareVarcharRows(col, row_a, row_b);
    if (col.dtype == TENZZA_DTYPE_I128) {
        return tenzza::runtime::semantics::CmpI128(LoadNumericAsI128(col, row_a),
                                       LoadNumericAsI128(col, row_b));
    }
    const uint64_t ka = EncodeTotalOrderKey64(col, row_a);
    const uint64_t kb = EncodeTotalOrderKey64(col, row_b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

// Inline fixed-width / dictionary-code 64-bit & 128-bit key packing helpers.
// 100% injective across all bit patterns (including signed/unsigned extremes, narrowed storage
// widths, -0.0, NaN, nullable columns via explicit validity bits, TENZZA_COL_VARCHAR_DICT uint32_t global
// dictionary codes, and 3-4 narrow fixed columns packed into 64 or 128 bits).
__host__ __device__ inline bool CanPackDistinctValAsU32(const GaggDeviceCol &col) {
    if (col.is_flex_varchar != 0u || col.data == nullptr) return false;
    if (Is32BitOrNarrowerDType(col.dtype)) return true;
    if ((col.dtype == TENZZA_DTYPE_I64 || col.dtype == TENZZA_DTYPE_U64) &&
        (col.fixed_width == 1u || col.fixed_width == 2u || col.fixed_width == 4u)) {
        return true;
    }
    return false;
}

__host__ __device__ inline bool CanPackKeyAsU32(const GaggDeviceCol &col) {
    return col.has_nulls == 0u && col.dtype != TENZZA_DTYPE_F32 && CanPackDistinctValAsU32(col);
}

__host__ __device__ inline uint32_t InlineKeyColValBits(const GaggDeviceCol &col) {
    tenzza::common::keys::CompositeKeyColumnDesc desc{};
    if (col.is_flex_varchar == 2u) {
        if (col.d_flex == nullptr || col.byte_count >= 0xFFFFFFFFULL) return 0u;
        desc.is_dict_u32 = 1u;
        desc.has_dict_card = 1u;
        desc.dict_inclusive_max = 1u;
        desc.has_nulls = col.has_nulls;
        desc.dict_cardinality = col.byte_count;
        return tenzza::common::keys::CompositeColBitWidth(desc, /*allow_float_inline=*/false);
    }
    if (col.is_flex_varchar != 0u || col.data == nullptr || !IsFixed64EncodableDType(col.dtype)) {
        return 0u;
    }
    desc.dtype = static_cast<uint8_t>(col.dtype);
    desc.fixed_width = col.fixed_width;
    desc.has_nulls = col.has_nulls;
    return tenzza::common::keys::CompositeColBitWidth(desc, /*allow_float_inline=*/false);
}

struct InlineKeyPackPlan {
    uint8_t mode = 0u;      // 0 = unsupported, 1 = inline64, 2 = inline128
    uint8_t num_keys = 0u;
    uint8_t fast_kind = 0u; // 1 = 1x non-null fixed64, 2 = 2x non-null fixed<=32b, 3 = 2x non-null fixed64 (128b), 0 = general
    uint8_t has_vdict = 0u;
    uint8_t word_idx[TENZZA_AGG_MAX_KEYS]{};
    uint8_t val_shift[TENZZA_AGG_MAX_KEYS]{};
    uint8_t val_bits[TENZZA_AGG_MAX_KEYS]{};
    uint8_t valid_word[TENZZA_AGG_MAX_KEYS]{};
    uint8_t valid_bit[TENZZA_AGG_MAX_KEYS]{};
};

struct InlineKeyMaterializeView {
    InlineKeyPackPlan plan{};
    const uint64_t *d_k0 = nullptr;
    const uint64_t *d_k1 = nullptr;
};

static_assert(TENZZA_AGG_MAX_KEYS == tenzza::common::keys::kCompositeMaxKeys,
              "TENZZA_AGG_MAX_KEYS must match kCompositeMaxKeys");

__host__ __device__ inline InlineKeyPackPlan BuildInlineKeyPackPlan(const GaggKeySet &keys) {
    InlineKeyPackPlan p{};
    if (keys.num_keys == 0u || keys.num_keys > TENZZA_AGG_MAX_KEYS) return p;
    p.num_keys = static_cast<uint8_t>(keys.num_keys);
    for (uint32_t k = 0u; k < TENZZA_AGG_MAX_KEYS; ++k) p.valid_word[k] = 0xFFu;

    tenzza::common::keys::CompositeKeyColumnDesc descs[TENZZA_AGG_MAX_KEYS]{};
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &c = keys.cols[k];
        if (c.is_flex_varchar == 2u) {
            if (c.d_flex == nullptr || c.byte_count >= 0xFFFFFFFFULL) return p;
            descs[k].is_dict_u32 = 1u;
            descs[k].has_dict_card = 1u;
            descs[k].dict_inclusive_max = 1u;
            descs[k].has_nulls = c.has_nulls;
            descs[k].dict_cardinality = c.byte_count;
        } else {
            if (c.is_flex_varchar != 0u || c.data == nullptr || !IsFixed64EncodableDType(c.dtype)) {
                return p;
            }
            descs[k].dtype = static_cast<uint8_t>(c.dtype);
            descs[k].fixed_width = c.fixed_width;
            descs[k].has_nulls = c.has_nulls;
            descs[k].is_dict_u32 = 0u;
        }
    }

    const auto cp = tenzza::common::keys::BuildCompositeKeyPackPlan(
        descs, keys.num_keys, /*allow_float_inline=*/false);
    if (cp.mode == 0u) return p;
    // Device-side BuildInlineKeyPackPlanInPlace (in agg_smem_preagg.hpp) handles arbitrary
    // bit-tight widths for mode == 1 (<= 64b), and {1, 8, 16, 32, 64} widths for mode == 2.
    if (cp.mode == 2u) {
        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
            const uint8_t vb = cp.val_bits[k];
            if (vb != 1u && vb != 8u && vb != 16u && vb != 32u && vb != 64u) {
                return InlineKeyPackPlan{};
            }
        }
    }
    p.mode = cp.mode;
    p.num_keys = cp.num_keys;
    p.fast_kind = cp.fast_kind;
    p.has_vdict = cp.has_dict;
    for (uint32_t k = 0u; k < TENZZA_AGG_MAX_KEYS; ++k) {
        p.word_idx[k] = cp.word_idx[k];
        p.val_shift[k] = cp.val_shift[k];
        p.val_bits[k] = cp.val_bits[k];
        p.valid_word[k] = cp.valid_word[k];
        p.valid_bit[k] = cp.valid_bit[k];
    }
    return p;
}

__host__ __device__ inline uint64_t EncodeInlineKeyFieldRaw(const GaggDeviceCol &col, uint64_t row,
                                                            uint32_t val_bits, bool &valid_out) {
    if (col.is_flex_varchar == 2u) {
        valid_out = true;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const uint32_t code = NormGaggDictCode(*col.d_flex, row);
        const uint64_t mask = tenzza::common::keys::DictNullSentinelForBits(val_bits);
        return (code == 0xFFFFFFFFu) ? mask : (static_cast<uint64_t>(code) & mask);
#else
        (void)row;
        (void)val_bits;
        return 0ULL;
#endif
    }
    valid_out = ColRowValidFixed(col, row);
    if (!valid_out) return 0ULL;
    const uint64_t ord = EncodeTotalOrderKey64Fixed(col, row);
    if (val_bits >= 64u) return ord;
    return ord & ((1ULL << val_bits) - 1ULL);
}

// Strict non-null 1-key / 2-key fixed inline checks (used by specialized CMS/Bloom kernels
// that read s_kcol0 / s_kcol1 directly without null bitmasks or dict-code indirection).
__host__ __device__ inline bool CanUseSimpleFixedInline64Key(const GaggKeySet &keys,
                                                             bool &is_pair32_out) {
    is_pair32_out = false;
    if (keys.num_keys == 1u) {
        const GaggDeviceCol &c0 = keys.cols[0];
        return c0.has_nulls == 0u && c0.is_flex_varchar == 0u && c0.data != nullptr &&
               IsFixed64EncodableDType(c0.dtype) && c0.dtype != TENZZA_DTYPE_F32 &&
               c0.dtype != TENZZA_DTYPE_F64;
    }
    if (keys.num_keys == 2u && CanPackKeyAsU32(keys.cols[0]) && CanPackKeyAsU32(keys.cols[1])) {
        is_pair32_out = true;
        return true;
    }
    return false;
}

__host__ __device__ inline bool CanUseSimpleFixed2Key128(const GaggKeySet &keys) {
    if (keys.num_keys != 2u) return false;
    for (uint32_t k = 0u; k < 2u; ++k) {
        const GaggDeviceCol &c = keys.cols[k];
        if (c.has_nulls != 0u || c.is_flex_varchar != 0u || c.data == nullptr ||
            !IsFixed64EncodableDType(c.dtype) || c.dtype == TENZZA_DTYPE_F32 ||
            c.dtype == TENZZA_DTYPE_F64) {
            return false;
        }
    }
    return true;
}

__host__ __device__ inline bool CanUseInlineFixed64Key(const GaggKeySet &keys,
                                                       bool &is_pair32_out) {
    const InlineKeyPackPlan plan = BuildInlineKeyPackPlan(keys);
    is_pair32_out = (plan.mode == 1u && plan.fast_kind != 1u);
    return plan.mode == 1u;
}

__host__ __device__ inline uint64_t LoadInlineFixed64KeyWithPlan(const GaggKeySet &keys,
                                                                 const InlineKeyPackPlan &plan,
                                                                 uint64_t row) {
    if (plan.fast_kind == 1u) return EncodeTotalOrderKey64Fixed(keys.cols[0], row);
    if (plan.fast_kind == 2u) {
        return tenzza::common::keys::PackPairU32ToU64(
            static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(keys.cols[0], row)),
            static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(keys.cols[1], row)));
    }
    uint64_t packed = 0ULL;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        bool valid = true;
        const uint64_t raw = EncodeInlineKeyFieldRaw(keys.cols[k], row, plan.val_bits[k], valid);
        packed |= (raw << plan.val_shift[k]);
        if (plan.valid_word[k] != 0xFFu && valid) {
            packed |= (1ULL << plan.valid_bit[k]);
        }
    }
    return packed;
}

__host__ __device__ inline uint64_t LoadInlineFixed64Key(const GaggKeySet &keys, uint64_t row,
                                                         bool is_pair32) {
    if (!is_pair32) {
        return EncodeTotalOrderKey64Fixed(keys.cols[0], row);
    }
    if (keys.num_keys == 2u && keys.cols[0].has_nulls == 0u && keys.cols[1].has_nulls == 0u &&
        keys.cols[0].is_flex_varchar == 0u && keys.cols[1].is_flex_varchar == 0u) {
        return tenzza::common::keys::PackPairU32ToU64(
            static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(keys.cols[0], row)),
            static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(keys.cols[1], row)));
    }
    uint64_t packed = 0ULL;
    uint32_t bit = 0u;
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &c = keys.cols[k];
        const uint32_t vb = InlineKeyColValBits(c);
        bool valid = true;
        const uint64_t raw = EncodeInlineKeyFieldRaw(c, row, vb, valid);
        packed |= (raw << bit);
        bit += vb;
        if (c.is_flex_varchar == 0u && c.has_nulls != 0u) {
            if (valid) packed |= (1ULL << bit);
            ++bit;
        }
    }
    return packed;
}

__host__ __device__ inline bool CanUseInlineFixed2Key128(const GaggKeySet &keys) {
    return BuildInlineKeyPackPlan(keys).mode == 2u;
}

__host__ __device__ inline void LoadInlineFixed128KeyWithPlan(const GaggKeySet &keys,
                                                              const InlineKeyPackPlan &plan,
                                                              uint64_t row, uint64_t &k0_out,
                                                              uint64_t &k1_out) {
    if (plan.fast_kind == 3u) {
        k0_out = EncodeTotalOrderKey64Fixed(keys.cols[0], row);
        k1_out = EncodeTotalOrderKey64Fixed(keys.cols[1], row);
        return;
    }
    uint64_t w[2] = {0ULL, 0ULL};
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        bool valid = true;
        const uint64_t raw = EncodeInlineKeyFieldRaw(keys.cols[k], row, plan.val_bits[k], valid);
        w[plan.word_idx[k]] |= (raw << plan.val_shift[k]);
        if (plan.valid_word[k] != 0xFFu && valid) {
            w[plan.valid_word[k]] |= (1ULL << plan.valid_bit[k]);
        }
    }
    k0_out = w[0];
    k1_out = w[1];
}

__host__ __device__ inline void LoadInlineFixed128Key(const GaggKeySet &keys, uint64_t row,
                                                      uint64_t &k0_out, uint64_t &k1_out) {
    if (keys.num_keys == 2u && keys.cols[0].has_nulls == 0u && keys.cols[1].has_nulls == 0u &&
        keys.cols[0].is_flex_varchar == 0u && keys.cols[1].is_flex_varchar == 0u) {
        k0_out = EncodeTotalOrderKey64Fixed(keys.cols[0], row);
        k1_out = EncodeTotalOrderKey64Fixed(keys.cols[1], row);
        return;
    }
    const InlineKeyPackPlan plan = BuildInlineKeyPackPlan(keys);
    LoadInlineFixed128KeyWithPlan(keys, plan, row, k0_out, k1_out);
}

__host__ __device__ inline uint64_t HashInlineFixed2Key128(const GaggKeySet &keys, uint64_t row) {
    tenzza::common::keys::CompositeKey128 ck{};
    LoadInlineFixed128Key(keys, row, ck.w0, ck.w1);
    const uint64_t h = tenzza::common::keys::HashCompositeKey128(ck);
    return (h == 0ULL) ? 1ULL : h;
}

// Generalized SSOT ShortStrKey128 (tenzza::common::keys::ShortStrKey128) composite pack plan:
//   mode 1: 1 short binary-collation VARCHAR (<= 15B) packed directly into ShortStrKey128 (hi, lo)
//   mode 2: 1 short binary-collation VARCHAR (<= 11B) + narrow fixed/dict keys (total <= 32b)
//           packed into unused lo[39:8], preserving lo[7:0] = len (0..11) vs 0xFF (NULL) and
//           exact NULL vs "" distinction.
struct ShortStrCompositePlan {
    uint8_t mode = 0u;          // 0 = unsupported, 1 = 1x str<=15B, 2 = 1x str<=11B + fixed<=32b
    uint8_t str_key_idx = 0xFFu;
    uint8_t max_str_bytes = 0u; // 15u or 11u
    uint8_t num_keys = 0u;
    uint8_t val_shift[TENZZA_AGG_MAX_KEYS]{};
    uint8_t val_bits[TENZZA_AGG_MAX_KEYS]{};
    uint8_t valid_bit[TENZZA_AGG_MAX_KEYS]{}; // 0xFFu = no validity bit
};

__host__ __device__ inline ShortStrCompositePlan BuildShortStrCompositePlan(
    const GaggKeySet &keys, bool binary_collation_verified = true) {
    ShortStrCompositePlan sp{};
    if (!binary_collation_verified || keys.num_keys == 0u || keys.num_keys > TENZZA_AGG_MAX_KEYS) {
        return sp;
    }
    sp.num_keys = static_cast<uint8_t>(keys.num_keys);
    for (uint32_t k = 0u; k < TENZZA_AGG_MAX_KEYS; ++k) sp.valid_bit[k] = 0xFFu;

    uint32_t str_idx = 0xFFFFFFFFu;
    uint32_t fixed_bits = 0u;
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &c = keys.cols[k];
        if (c.dtype == TENZZA_DTYPE_VARCHAR && c.is_flex_varchar != 2u) {
            if (str_idx != 0xFFFFFFFFu) return ShortStrCompositePlan{};
            if (c.is_flex_varchar == 1u && c.d_flex == nullptr) return ShortStrCompositePlan{};
            if (c.is_flex_varchar == 0u && c.offsets == nullptr) return ShortStrCompositePlan{};
            str_idx = k;
        } else {
            const uint32_t vb = InlineKeyColValBits(c);
            if (vb == 0u) return ShortStrCompositePlan{};
            const uint32_t nv = (c.is_flex_varchar == 0u && c.has_nulls != 0u) ? 1u : 0u;
            if (fixed_bits + vb + nv > 32u) return ShortStrCompositePlan{};
            sp.val_shift[k] = static_cast<uint8_t>(fixed_bits);
            sp.val_bits[k] = static_cast<uint8_t>(vb);
            fixed_bits += vb;
            if (nv != 0u) {
                sp.valid_bit[k] = static_cast<uint8_t>(fixed_bits);
                ++fixed_bits;
            }
        }
    }
    if (str_idx == 0xFFFFFFFFu) return ShortStrCompositePlan{};
    sp.str_key_idx = static_cast<uint8_t>(str_idx);
    if (keys.num_keys == 1u) {
        sp.mode = 1u;
        sp.max_str_bytes = static_cast<uint8_t>(tenzza::common::keys::kShortStrMaxBytes);
    } else {
        sp.mode = 2u;
        sp.max_str_bytes = 11u;
    }
    return sp;
}

inline bool CanSpeculativelyUseShortStr128(const GaggKeySet &keys,
                                           const ShortStrCompositePlan &sp) {
    if (sp.mode == 0u || sp.str_key_idx >= keys.num_keys) return false;
    const GaggDeviceCol &sc = keys.cols[sp.str_key_idx];
    // Pigeonhole skip for flat columns whose total byte_count > row_count * max_str_bytes.
    if (sc.is_flex_varchar == 0u && sc.row_count > 0ULL &&
        sc.byte_count > sc.row_count * static_cast<uint64_t>(sp.max_str_bytes)) {
        return false;
    }
    return true;
}

__host__ __device__ inline uint8_t DecodeInlineKeyColValue(const GaggDeviceCol &col,
                                                           const InlineKeyPackPlan &plan,
                                                           uint32_t key_idx, uint64_t k0,
                                                           uint64_t k1, void *dst_data,
                                                           uint64_t dst_idx) {
    bool valid = true;
    if (plan.valid_word[key_idx] != 0xFFu) {
        const uint64_t vw = (plan.valid_word[key_idx] == 0u) ? k0 : k1;
        valid = ((vw >> plan.valid_bit[key_idx]) & 1ULL) != 0ULL;
    }
    if (!valid) {
        switch (col.dtype) {
        case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst_data)[dst_idx] = 0; break;
        case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst_data)[dst_idx] = 0; break;
        case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst_data)[dst_idx] = 0; break;
        case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst_data)[dst_idx] = 0; break;
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst_data)[dst_idx] = 0u; break;
        case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst_data)[dst_idx] = 0u; break;
        case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst_data)[dst_idx] = 0u; break;
        case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst_data)[dst_idx] = 0ULL; break;
        case TENZZA_DTYPE_F32:  static_cast<float *>(dst_data)[dst_idx] = 0.0f; break;
        case TENZZA_DTYPE_F64:  static_cast<double *>(dst_data)[dst_idx] = 0.0; break;
        default: break;
        }
        return 0u;
    }
    const uint64_t w = (plan.word_idx[key_idx] == 0u) ? k0 : k1;
    const uint32_t vb = plan.val_bits[key_idx];
    const uint64_t raw = (vb >= 64u) ? w : ((w >> plan.val_shift[key_idx]) & ((1ULL << vb) - 1ULL));
    const uint32_t nat_bits =
        (col.dtype == TENZZA_DTYPE_BOOL)
            ? 1u
            : ((col.dtype == TENZZA_DTYPE_I8 || col.dtype == TENZZA_DTYPE_U8)
                   ? 8u
                   : ((col.dtype == TENZZA_DTYPE_I16 || col.dtype == TENZZA_DTYPE_U16)
                          ? 16u
                          : ((col.dtype == TENZZA_DTYPE_I32 || col.dtype == TENZZA_DTYPE_U32)
                                 ? 32u
                                 : 64u)));
    if (vb < nat_bits &&
        (col.dtype == TENZZA_DTYPE_I16 || col.dtype == TENZZA_DTYPE_U16 ||
         col.dtype == TENZZA_DTYPE_I32 || col.dtype == TENZZA_DTYPE_U32 ||
         col.dtype == TENZZA_DTYPE_I64 || col.dtype == TENZZA_DTYPE_U64)) {
        int64_t sv = 0LL;
        if (vb == 8u) sv = static_cast<int64_t>(static_cast<int8_t>(raw));
        else if (vb == 16u) sv = static_cast<int64_t>(static_cast<int16_t>(raw));
        else sv = static_cast<int64_t>(static_cast<int32_t>(raw));
        switch (col.dtype) {
        case TENZZA_DTYPE_I16: static_cast<int16_t *>(dst_data)[dst_idx] = static_cast<int16_t>(sv); break;
        case TENZZA_DTYPE_U16: static_cast<uint16_t *>(dst_data)[dst_idx] = static_cast<uint16_t>(sv); break;
        case TENZZA_DTYPE_I32: static_cast<int32_t *>(dst_data)[dst_idx] = static_cast<int32_t>(sv); break;
        case TENZZA_DTYPE_U32: static_cast<uint32_t *>(dst_data)[dst_idx] = static_cast<uint32_t>(sv); break;
        case TENZZA_DTYPE_I64: static_cast<int64_t *>(dst_data)[dst_idx] = sv; break;
        case TENZZA_DTYPE_U64: static_cast<uint64_t *>(dst_data)[dst_idx] = static_cast<uint64_t>(sv); break;
        default: break;
        }
        return 1u;
    }
    DecodeTotalOrderKey64(dst_data, col.dtype, dst_idx, raw);
    return 1u;
}

inline __host__ __device__ __noinline__ uint64_t HashKeyTuple(const GaggKeySet &keys, uint64_t row) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &col = keys.cols[k];
        if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const auto &fref = *col.d_flex;
            const auto &fc = fref.flex;
            if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
                const uint32_t code = NormGaggDictCode(fref, row);
                if (code == 0xFFFFFFFFu) {
                    h = tenzza::common::hash::CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    h = tenzza::common::hash::CombineHash64(h, tenzza::common::hash::SplitMix64(static_cast<uint64_t>(code)));
                }
            } else if (fc.kind == 1 && IsSingleSegUniqueDictFsstDev(fc.vn, 0u)) {
                uint64_t r_vn = row;
                bool is_null = !RemapFlexStrRow(fc, r_vn);
                uint32_t code = 0u;
                if (!is_null) {
                    const auto &seg0 = fc.vn.d_segs[0];
                    if (r_vn < seg0.row_start ||
                        r_vn >= seg0.row_start + static_cast<uint64_t>(seg0.row_count)) {
                        is_null = true;
                    } else {
                        TryReadVNativeLocalDictFromSeg(
                            fc.vn, 0u, static_cast<uint32_t>(r_vn - seg0.row_start), code, is_null);
                    }
                }
                if (is_null) {
                    h = tenzza::common::hash::CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    h = tenzza::common::hash::CombineHash64(h, tenzza::common::hash::SplitMix64(static_cast<uint64_t>(code)));
                }
            } else if (fc.kind == 1 && fc.d_row_ids == nullptr) {
                uint32_t r_in_seg = 0u;
                const uint32_t seg_idx =
                    tenzza::storage::internal::FindVNativeSegDev(fc.vn, row, r_in_seg);
                if (seg_idx == 0xFFFFFFFFu) {
                    h = tenzza::common::hash::CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    bool hashed_fast = false;
                    if (fref.d_ephemeral_dict_h64 != nullptr &&
                        seg_idx < fref.ephemeral_num_segs) {
                        const uint32_t seg_base = fref.d_ephemeral_seg_dict_base[seg_idx];
                        if (seg_base != 0xFFFFFFFFu) {
                            uint32_t code = 0u;
                            bool is_null = false;
                            if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_idx, r_in_seg, code,
                                                               is_null)) {
                                if (is_null) {
                                    h = tenzza::common::hash::CombineHash64(
                                        h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                                } else {
                                    h = tenzza::common::hash::CombineHash64(h, fref.d_ephemeral_dict_h64[seg_base + code]);
                                }
                                hashed_fast = true;
                            }
                        }
                    }
                    if (!hashed_fast) {
                        const uint64_t *sym = nullptr;
                        const uint8_t *slen = nullptr;
                        const auto sp = tenzza::storage::internal::ReadVNativeSegRowDev(
                            fc.vn, seg_idx, r_in_seg, sym, slen);
                        if (sp.is_null != 0u) {
                            h = tenzza::common::hash::CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                        } else {
                            h = tenzza::common::hash::CombineHash64(h, FastVNativeRowHash64Dev(sp, sym, slen));
                        }
                    }
                }
            } else {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const auto sp = ReadGaggFlexStrRowDev(fref, row, sym, slen);
                if (sp.is_null != 0u) {
                    h = tenzza::common::hash::CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    h = tenzza::common::hash::CombineHash64(h, FastVNativeRowHash64Dev(sp, sym, slen));
                }
            }
#endif
            continue;
        }
        if (!ColRowValid(col, row)) {
            h = tenzza::common::hash::CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
        } else {
            h = tenzza::common::hash::CombineHash64(h, HashSingleValue(col, row));
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

inline __host__ __device__ __noinline__ bool KeyTuplesEqual(const GaggKeySet &keys, uint64_t row_a,
                                               uint64_t row_b) {
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        if (keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR) continue;
        const bool va = ColRowValid(keys.cols[k], row_a);
        const bool vb = ColRowValid(keys.cols[k], row_b);
        if (va != vb) return false;
        if (!va) continue;
        if (!SingleValuesEqual(keys.cols[k], row_a, row_b)) return false;
    }
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &col = keys.cols[k];
        if (col.dtype != TENZZA_DTYPE_VARCHAR) continue;
        if (col.is_flex_varchar != 0u) {
            if (!VarcharRowsEqual(col, row_a, row_b)) return false;
            continue;
        }
        const bool va = ColRowValid(col, row_a);
        const bool vb = ColRowValid(col, row_b);
        if (va != vb) return false;
        if (!va) continue;
        if (!VarcharRowsEqual(col, row_a, row_b)) return false;
    }
    return true;
}

// Canonical total order on multi-key tuples (NULLS FIRST, -Inf < finite < +Inf < NaN, -0 == +0).
inline __host__ __device__ __noinline__ int CompareKeyTuples(const GaggKeySet &keys, uint64_t row_a,
                                                uint64_t row_b) {
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &col = keys.cols[k];
        if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const auto &fref = *col.d_flex;
            const auto &fc = fref.flex;
            if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
                const uint32_t ca = NormGaggDictCode(fref, row_a);
                const uint32_t cb = NormGaggDictCode(fref, row_b);
                if (ca == cb) continue;
                if (ca == 0xFFFFFFFFu) return -1;
                if (cb == 0xFFFFFFFFu) return 1;
            }
            if (fc.kind == 1 && fc.d_row_ids == nullptr) {
                uint32_t ra = 0u;
                uint32_t rb = 0u;
                const uint32_t seg_a = tenzza::storage::internal::FindVNativeSegDev(fc.vn, row_a, ra);
                const uint32_t seg_b = tenzza::storage::internal::FindVNativeSegDev(fc.vn, row_b, rb);
                if (seg_a == seg_b && seg_a != 0xFFFFFFFFu) {
                    uint32_t ca = 0u;
                    uint32_t cb = 0u;
                    bool na = false;
                    bool nb = false;
                    if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_a, ra, ca, na) &&
                        TryReadVNativeLocalDictFromSeg(fc.vn, seg_b, rb, cb, nb)) {
                        if (na != nb) return na ? -1 : 1;
                        if (na || ca == cb) continue;
                        const uint64_t *sym_a = nullptr;
                        const uint8_t *slen_a = nullptr;
                        const uint64_t *sym_b = nullptr;
                        const uint8_t *slen_b = nullptr;
                        const auto sp_a =
                            ReadVNativeDictSpanByCodeWithSym(fc.vn, seg_a, ca, sym_a, slen_a);
                        const auto sp_b =
                            ReadVNativeDictSpanByCodeWithSym(fc.vn, seg_b, cb, sym_b, slen_b);
                        const int cmp = tenzza::tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b,
                                                                   slen_b);
                        if (cmp != 0) return cmp;
                        continue;
                    }
                }
                const uint64_t *sym_a = nullptr;
                const uint8_t *slen_a = nullptr;
                const uint64_t *sym_b = nullptr;
                const uint8_t *slen_b = nullptr;
                tenzza::tl::VarcharNativeRowSpan sp_a{};
                tenzza::tl::VarcharNativeRowSpan sp_b{};
                if (seg_a == 0xFFFFFFFFu) sp_a.is_null = 1u;
                else sp_a = tenzza::storage::internal::ReadVNativeSegRowDev(fc.vn, seg_a, ra, sym_a, slen_a);
                if (seg_b == 0xFFFFFFFFu) sp_b.is_null = 1u;
                else sp_b = tenzza::storage::internal::ReadVNativeSegRowDev(fc.vn, seg_b, rb, sym_b, slen_b);
                if (sp_a.is_null != sp_b.is_null) return (sp_a.is_null != 0u) ? -1 : 1;
                if (sp_a.is_null != 0u) continue;
                const int cmp = tenzza::tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
                if (cmp != 0) return cmp;
                continue;
            }
            const uint64_t *sym_a = nullptr;
            const uint8_t *slen_a = nullptr;
            const uint64_t *sym_b = nullptr;
            const uint8_t *slen_b = nullptr;
            const auto sp_a = ReadGaggFlexStrRowDev(fref, row_a, sym_a, slen_a);
            const auto sp_b = ReadGaggFlexStrRowDev(fref, row_b, sym_b, slen_b);
            if (sp_a.is_null != sp_b.is_null) return (sp_a.is_null != 0u) ? -1 : 1;
            if (sp_a.is_null != 0u) continue;
            const int cmp = tenzza::tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
            if (cmp != 0) return cmp;
#endif
            continue;
        }
        const bool va = ColRowValid(col, row_a);
        const bool vb = ColRowValid(col, row_b);
        if (!va && !vb) continue;
        if (!va) return -1;
        if (!vb) return 1;
        const int cmp = CompareSingleValuesNonNull(col, row_a, row_b);
        if (cmp != 0) return cmp;
    }
    return 0;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// Per-thread segment cursor eliminating repeated FindVNativeSegDev binary searches across
// contiguous block row chunks for all-fixed/VDict tuples and multi-key tuples with up to 2
// resident VNative VARCHAR columns (both LocalDict ephemeral-hashed and FSST/RAW segments).
// Uses explicit scalar slots (s0, s1) and bit-packed flags with zero dynamic array indexing
// so the compiler promotes every field to scalar registers (zero local-memory stack frame).
struct VNativeSegSlot {
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint32_t seg_base = 0xFFFFFFFFu;
    uint64_t row_start = 0ULL;
    uint64_t row_end = 0ULL;
    uint32_t num_entries = 0u;
    // bits 0..7 = key_idx, 8..15 = bit_width, 16..23 = valid_kind,
    // bit 24 = is_local_dict, bit 25 = is_unique_dict_fsst
    uint32_t flags = 0xFFu;
    const uint8_t *packed = nullptr;
    const uint64_t *vwords = nullptr;

    __device__ inline uint32_t KeyIdx() const { return flags & 0xFFu; }
    __device__ inline uint8_t BitWidth() const { return static_cast<uint8_t>((flags >> 8u) & 0xFFu); }
    __device__ inline uint8_t ValidKind() const { return static_cast<uint8_t>((flags >> 16u) & 0xFFu); }
    __device__ inline uint8_t IsLocalDict() const { return static_cast<uint8_t>((flags >> 24u) & 1u); }
    __device__ inline uint8_t IsUniqueDictFsst() const {
        return static_cast<uint8_t>((flags >> 25u) & 1u);
    }
    __device__ inline void SetKeyIdx(uint32_t k) {
        flags = (flags & ~0xFFu) | (k & 0xFFu);
    }
    __device__ inline void SetSegFlags(uint8_t bw, uint8_t vk, uint8_t is_ld,
                                       uint8_t is_udf = 0u) {
        flags = (flags & 0xFFu) | (static_cast<uint32_t>(bw) << 8u) |
                (static_cast<uint32_t>(vk) << 16u) | (static_cast<uint32_t>(is_ld & 1u) << 24u) |
                (static_cast<uint32_t>(is_udf & 1u) << 25u);
    }
};

struct VNativeSegCursor {
    // 0 = uninit, 1 = all fixed64/VDict inline, 2 = 1 VNative + fixed64/VDict,
    // 0xFF = generic fallback (HashKeyTuple)
    uint8_t mode = 0u;
    VNativeSegSlot s0{};
};

static __device__ __noinline__ uint64_t HashVNativeSegRowSlowDev(
    const tenzza::storage::internal::VNativeColView &vn, uint32_t seg_idx, uint32_t row_in_seg,
    uint32_t key_k) {
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp =
        tenzza::storage::internal::ReadVNativeSegRowDev(vn, seg_idx, row_in_seg, sym, slen);
    if (sp.is_null != 0u) {
        return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
    }
    return FastVNativeRowHash64Dev(sp, sym, slen);
}

__device__ inline bool ReloadVNativeSegSlotDev(const GaggFlexVarcharRef &fref,
                                               uint64_t row, VNativeSegSlot &slot) {
    const auto &fc = fref.flex;
    uint32_t sidx = 0xFFFFFFFFu;
    if (slot.seg_idx != 0xFFFFFFFFu && row >= slot.row_end && slot.seg_idx + 1u < fc.vn.num_segs) {
        const auto &nxt = fc.vn.d_segs[slot.seg_idx + 1u];
        if (row >= nxt.row_start && row < nxt.row_start + static_cast<uint64_t>(nxt.row_count)) {
            sidx = slot.seg_idx + 1u;
        }
    }
    if (sidx == 0xFFFFFFFFu) {
        sidx = FindVNativeSegBinaryDev(fc.vn.d_segs, fc.vn.num_segs, row);
    }
    if (sidx == 0xFFFFFFFFu) return false;
    const auto &seg = fc.vn.d_segs[sidx];
    slot.seg_idx = sidx;
    slot.row_start = seg.row_start;
    slot.row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
    slot.seg_base = (fref.d_ephemeral_dict_h64 != nullptr &&
                     fref.d_ephemeral_seg_dict_base != nullptr && sidx < fref.ephemeral_num_segs)
                        ? fref.d_ephemeral_seg_dict_base[sidx]
                        : 0xFFFFFFFFu;
    const uint8_t is_ld = tenzza::storage::IsDictSeg(seg) ? 1u : 0u;
    const uint8_t is_udf = tenzza::storage::IsSingleSegDictFsst(fc.vn.num_segs, seg) ? 1u : 0u;
    slot.SetSegFlags(seg.bit_width, seg.valid_kind, is_ld, is_udf);
    slot.num_entries = seg.num_entries;
    slot.packed = fc.vn.d_packed ? (fc.vn.d_packed + seg.packed_off) : nullptr;
    slot.vwords =
        (seg.valid_kind == TENZZA_VALID_BITMASK && fc.vn.d_valid_bits != nullptr)
            ? (fc.vn.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;
    return true;
}

__device__ inline uint64_t HashVNativeKeyWithSlot(const GaggFlexVarcharRef &fref, uint32_t key_k,
                                                  uint64_t row, VNativeSegSlot &slot) {
    if (!RemapFlexStrRow(fref.flex, row)) {
        return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
    }
    if (slot.seg_idx == 0xFFFFFFFFu || row < slot.row_start || row >= slot.row_end) {
        if (!ReloadVNativeSegSlotDev(fref, row, slot)) {
            return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
        }
    }
    const uint32_t row_in_seg = static_cast<uint32_t>(row - slot.row_start);
    if (slot.IsUniqueDictFsst() != 0u) {
        if (!tenzza::tl::ValidityBitIsValid(slot.ValidKind(), slot.vwords, row_in_seg)) {
            return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
        }
        const uint32_t code = tenzza::tl::UnpackBitpackedU32(slot.packed, row_in_seg, slot.BitWidth());
        if (code == 0u || code >= slot.num_entries) {
            return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
        }
        return tenzza::common::hash::SplitMix64(static_cast<uint64_t>(code));
    }
    if (slot.IsLocalDict() != 0u && slot.seg_base != 0xFFFFFFFFu) {
        if (!tenzza::tl::ValidityBitIsValid(slot.ValidKind(), slot.vwords, row_in_seg)) {
            return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
        }
        const uint32_t code = tenzza::tl::UnpackBitpackedU32(slot.packed, row_in_seg, slot.BitWidth());
        if (code == 0u || code >= slot.num_entries) {
            return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
        }
        return ReadOnlyLoadU64(&fref.d_ephemeral_dict_h64[slot.seg_base + code]);
    }
    return HashVNativeSegRowSlowDev(fref.flex.vn, slot.seg_idx, row_in_seg, key_k);
}

__device__ inline uint64_t FastHashKeyWithCursor(const GaggKeySet &keys, uint64_t row,
                                                 VNativeSegCursor &cur) {
    if (cur.mode == 0u) {
        uint8_t vn_cnt = 0u;
        bool eligible = (keys.num_keys >= 1u && keys.num_keys <= TENZZA_AGG_MAX_KEYS);
        for (uint32_t k = 0u; k < keys.num_keys && eligible; ++k) {
            const GaggDeviceCol &col = keys.cols[k];
            if (col.is_flex_varchar != 0u) {
                if (col.d_flex == nullptr) {
                    eligible = false;
                    break;
                }
                const auto &fref = *col.d_flex;
                if (fref.flex.d_row_ids != nullptr) {
                    eligible = false;
                    break;
                }
                if (fref.flex.kind == 2 && fref.flex.d_dict_codes != nullptr) {
                    continue;
                }
                if (fref.flex.kind == 1 && vn_cnt == 0u) {
                    cur.s0.SetKeyIdx(k);
                    ++vn_cnt;
                } else {
                    eligible = false;
                    break;
                }
            } else if (!IsFixed64EncodableDType(col.dtype)) {
                eligible = false;
                break;
            }
        }
        if (!eligible) {
            cur.mode = 0xFFu;
        } else {
            cur.mode = static_cast<uint8_t>(1u + vn_cnt); // 1=fixed/vdict, 2=1 VNative + fixed/vdict
        }
    }

    if (cur.mode != 0xFFu) {
        uint64_t h = 0x243F6A8885A308D3ULL;
        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
            const GaggDeviceCol &col = keys.cols[k];
            if (col.is_flex_varchar != 0u) {
                const auto &fref = *col.d_flex;
                if (fref.flex.kind == 2) {
                    const uint32_t code = NormGaggDictCode(fref, row);
                    const uint64_t term =
                        (code == 0xFFFFFFFFu)
                            ? (0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k))
                            : tenzza::common::hash::SplitMix64(static_cast<uint64_t>(code));
                    h = tenzza::common::hash::CombineHash64(h, term);
                } else {
                    h = tenzza::common::hash::CombineHash64(h, HashVNativeKeyWithSlot(fref, k, row, cur.s0));
                }
            } else {
                const bool valid =
                    (col.has_nulls == 0u)
                        ? true
                        : ((col.valid_is_u8 != 0u)
                               ? ((col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u))
                               : RowIsValid(col.valid_bits, row));
                if (!valid) {
                    h = tenzza::common::hash::CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    h = tenzza::common::hash::CombineHash64(h, tenzza::common::hash::SplitMix64(EncodeTotalOrderKey64Fixed(col, row)));
                }
            }
        }
        return (h == 0ULL) ? 1ULL : h;
    }
    return HashKeyTuple(keys, row);
}

__device__ inline bool VNativeSegSlotRowsEqualDev(const GaggDeviceCol &col, uint64_t row_a,
                                                  uint64_t row_b, const VNativeSegSlot &sl) {
    if (sl.IsLocalDict() != 0u && sl.seg_idx != 0xFFFFFFFFu &&
        row_a >= sl.row_start && row_a < sl.row_end &&
        row_b >= sl.row_start && row_b < sl.row_end) {
        const uint32_t ra = static_cast<uint32_t>(row_a - sl.row_start);
        const uint32_t rb = static_cast<uint32_t>(row_b - sl.row_start);
        bool na = !tenzza::tl::ValidityBitIsValid(sl.ValidKind(), sl.vwords, ra);
        bool nb = !tenzza::tl::ValidityBitIsValid(sl.ValidKind(), sl.vwords, rb);
        uint32_t ca = 0u;
        uint32_t cb = 0u;
        if (!na) {
            ca = tenzza::tl::UnpackBitpackedU32(sl.packed, ra, sl.BitWidth());
            if (ca == 0u || ca >= sl.num_entries) na = true;
        }
        if (!nb) {
            cb = tenzza::tl::UnpackBitpackedU32(sl.packed, rb, sl.BitWidth());
            if (cb == 0u || cb >= sl.num_entries) nb = true;
        }
        if (na != nb) return false;
        if (na || ca == cb) return true;
        if (sl.IsUniqueDictFsst() != 0u) return false;
        // TZDB VARCHAR_RAW segments are uploaded as LOCAL_DICT with identity codes (1..N), so
        // distinct codes ca != cb can represent identical strings (e.g. "" or repeated URLs).
        const auto &fref = *col.d_flex;
        const auto &fc = fref.flex;
        if (sl.seg_base != 0xFFFFFFFFu && fref.d_ephemeral_dict_h64 != nullptr &&
            ReadOnlyLoadU64(&fref.d_ephemeral_dict_h64[sl.seg_base + ca]) !=
                ReadOnlyLoadU64(&fref.d_ephemeral_dict_h64[sl.seg_base + cb])) {
            return false;
        }
        const uint64_t *sym_a = nullptr;
        const uint8_t *slen_a = nullptr;
        const uint64_t *sym_b = nullptr;
        const uint8_t *slen_b = nullptr;
        const auto sp_a = ReadVNativeDictSpanByCodeWithSym(fc.vn, sl.seg_idx, ca, sym_a, slen_a);
        const auto sp_b = ReadVNativeDictSpanByCodeWithSym(fc.vn, sl.seg_idx, cb, sym_b, slen_b);
        return tenzza::storage::internal::VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp_b, sym_b,
                                                               slen_b);
    }
    return VarcharRowsEqual(col, row_a, row_b);
}

// Fast inline exact tuple equality for consecutive rows sharing the same hash, avoiding
// __noinline__ KeyTuplesEqual + FindVNativeSegDev binary searches on cached segments.
__device__ inline bool FastKeyTuplesEqualWithCursor(const GaggKeySet &keys, uint64_t row_a,
                                                    uint64_t row_b, const VNativeSegCursor &cur) {
    if (cur.mode == 0xFFu || cur.mode == 0u) {
        return KeyTuplesEqual(keys, row_a, row_b);
    }
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &col = keys.cols[k];
        if (col.is_flex_varchar == 0u) {
            const bool va = ColRowValidFixed(col, row_a);
            const bool vb = ColRowValidFixed(col, row_b);
            if (va != vb) return false;
            if (va &&
                EncodeTotalOrderKey64Fixed(col, row_a) != EncodeTotalOrderKey64Fixed(col, row_b)) {
                return false;
            }
        } else {
            const auto &fref = *col.d_flex;
            if (fref.flex.kind == 2 && fref.flex.d_dict_codes != nullptr) {
                if (NormGaggDictCode(fref, row_a) != NormGaggDictCode(fref, row_b)) {
                    return false;
                }
            } else {
                if (!VNativeSegSlotRowsEqualDev(col, row_a, row_b, cur.s0)) return false;
            }
        }
    }
    return true;
}

// Packs a binary-collation short VARCHAR (<= 15B alone, or <= 11B + <= 32b fixed/dict keys)
// into SSOT tenzza::common::keys::ShortStrKey128 (k0=hi, k1=lo). Returns false iff the row's
// decoded byte length exceeds sp.max_str_bytes (caller sets overflow flag and falls back).
__device__ inline bool TryPackShortStrComposite128Dev(const GaggKeySet &keys,
                                                      const ShortStrCompositePlan &sp,
                                                      uint64_t row, VNativeSegSlot *seg_slot,
                                                      uint64_t &k0_out, uint64_t &k1_out) {
    const GaggDeviceCol &sc = keys.cols[sp.str_key_idx];
    const uint32_t max_len = static_cast<uint32_t>(sp.max_str_bytes);
    tenzza::common::keys::ShortStrKey128 sk{};

    if (sc.is_flex_varchar == 0u) {
        if (!ColRowValidFixed(sc, row)) {
            sk = tenzza::common::keys::MakeShortStrNull();
        } else {
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            GetVarcharSpan(sc, row, ptr, len);
            if (len > max_len) return false;
            if (!tenzza::common::keys::PackShortStrKey128(ptr, len, true, sk)) return false;
        }
    } else {
        const auto &fref = *sc.d_flex;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        tenzza::tl::VarcharNativeRowSpan vsp{};
        if (seg_slot != nullptr && fref.flex.kind == 1 && fref.flex.d_row_ids == nullptr) {
            if (seg_slot->seg_idx == 0xFFFFFFFFu || row < seg_slot->row_start ||
                row >= seg_slot->row_end) {
                if (!ReloadVNativeSegSlotDev(fref, row, *seg_slot)) {
                    vsp.is_null = 1u;
                } else {
                    const uint32_t r_in_seg = static_cast<uint32_t>(row - seg_slot->row_start);
                    vsp = tenzza::storage::internal::ReadVNativeSegRowDev(
                        fref.flex.vn, seg_slot->seg_idx, r_in_seg, sym, slen);
                }
            } else {
                const uint32_t r_in_seg = static_cast<uint32_t>(row - seg_slot->row_start);
                vsp = tenzza::storage::internal::ReadVNativeSegRowDev(
                    fref.flex.vn, seg_slot->seg_idx, r_in_seg, sym, slen);
            }
        } else {
            vsp = ReadGaggFlexStrRowDev(fref, row, sym, slen);
        }
        if (vsp.is_null != 0u) {
            sk = tenzza::common::keys::MakeShortStrNull();
        } else if (vsp.is_fsst == 0u) {
            if (vsp.len > max_len) return false;
            if (!tenzza::common::keys::PackShortStrKey128(vsp.ptr, vsp.len, true, sk)) return false;
        } else {
            uint8_t buf[16];
            uint32_t filled = 0u;
            for (uint32_t i = 0u; i < vsp.len;) {
                const uint8_t c = vsp.ptr[i];
                if (c == 0xFFu) {
                    if (i + 1u >= vsp.len) break;
                    if (filled >= max_len) return false;
                    buf[filled++] = vsp.ptr[i + 1u];
                    i += 2u;
                } else {
                    const uint32_t L = static_cast<uint32_t>(slen[c]);
                    if (filled + L > max_len) return false;
                    uint64_t w = sym[c];
                    for (uint32_t b = 0u; b < L; ++b) {
                        buf[filled++] = static_cast<uint8_t>(w & 0xFFULL);
                        w >>= 8u;
                    }
                    i += 1u;
                }
            }
            if (!tenzza::common::keys::PackShortStrKey128(buf, filled, true, sk)) return false;
        }
    }

    if (sp.mode == 2u) {
        uint32_t fixed32 = 0u;
        for (uint32_t k = 0u; k < sp.num_keys; ++k) {
            if (k == sp.str_key_idx) continue;
            bool valid = true;
            const uint64_t raw = EncodeInlineKeyFieldRaw(keys.cols[k], row, sp.val_bits[k], valid);
            fixed32 |= static_cast<uint32_t>(raw) << sp.val_shift[k];
            if (sp.valid_bit[k] != 0xFFu && valid) {
                fixed32 |= (1u << sp.valid_bit[k]);
            }
        }
        sk.lo = (sk.lo & 0xFFFFFF00000000FFULL) | (static_cast<uint64_t>(fixed32) << 8u);
    }

    k0_out = sk.hi;
    k1_out = sk.lo;
    return true;
}

__device__ inline bool GetVarcharRowLenAndValid(const GaggDeviceCol &col, uint64_t row,
                                                uint32_t &len_out) {
    if (col.is_flex_varchar != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = ReadGaggFlexStrRowDev(*col.d_flex, row, sym, slen);
        if (sp.is_null != 0u) {
            len_out = 0u;
            return false;
        }
        len_out = tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen);
        return true;
    }
    if (!ColRowValid(col, row)) {
        len_out = 0u;
        return false;
    }
    const uint8_t *p = nullptr;
    GetVarcharSpan(col, row, p, len_out);
    return true;
}

__device__ inline void CopyVarcharRowBytes(const GaggDeviceCol &col, uint64_t row, uint8_t *dst,
                                           uint32_t dst_off, uint32_t expected_len) {
    if (col.is_flex_varchar != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = ReadGaggFlexStrRowDev(*col.d_flex, row, sym, slen);
        (void)tenzza::storage::internal::VNativeRowCopyBytesDev(sp, sym, slen, dst, dst_off);
        return;
    }
    const uint8_t *sp = nullptr;
    uint32_t slen = 0u;
    GetVarcharSpan(col, row, sp, slen);
    uint8_t *dp = dst + dst_off;
    for (uint32_t k = 0u; k < expected_len; ++k) dp[k] = sp[k];
}

__device__ __forceinline__ uint32_t ResolveInlineKeyGid(const InlineKeyGidLookup &lk,
                                                        uint64_t key) {
    if (key == kEmptyInlineKey) {
        return ReadOnlyLoadU32(&lk.d_slot_gid[lk.ht_cap]);
    }
    const uint64_t cap_mask = lk.ht_cap - 1ULL;
    uint64_t sl = tenzza::common::hash::SplitMix64(key) & cap_mask;
    for (uint64_t step = 0ULL; step < lk.ht_cap; ++step) {
        const uint64_t cur = ReadOnlyLoadU64(&lk.d_inline_keys[sl]);
        if (cur == key) return ReadOnlyLoadU32(&lk.d_slot_gid[sl]);
        if (cur == kEmptyInlineKey) return kInvalidGroupId;
        sl = (sl + 1ULL) & cap_mask;
    }
    return kInvalidGroupId;
}

// Streaming non-L2-polluting key encoder for 4B/8B non-null integer columns (keeps L2-hot
// Bloom/CMS arrays resident in L2 while scanning large input columns).
__device__ __forceinline__ uint64_t FastStreamEncodeKey64(const GaggDeviceCol &col, uint32_t r) {
    if (col.fixed_width == 0u || col.fixed_width == 8u) {
        if (col.dtype == TENZZA_DTYPE_I64) {
            return StreamLoadU64(static_cast<const uint64_t *>(col.data) + r) ^
                   0x8000000000000000ULL;
        }
        if (col.dtype == TENZZA_DTYPE_U64) {
            return StreamLoadU64(static_cast<const uint64_t *>(col.data) + r);
        }
    }
    if (col.fixed_width == 0u || col.fixed_width == 4u) {
        if (col.dtype == TENZZA_DTYPE_I32) {
            return static_cast<uint64_t>(
                StreamLoadU32(static_cast<const uint32_t *>(col.data) + r) ^ 0x80000000u);
        }
        if (col.dtype == TENZZA_DTYPE_U32) {
            return static_cast<uint64_t>(
                StreamLoadU32(static_cast<const uint32_t *>(col.data) + r));
        }
    }
    return EncodeTotalOrderKey64Fixed(col, r);
}

#endif // __CUDACC__ || __HIPCC__

} // namespace tenzza::agg
