// SPDX-License-Identifier: Apache-2.0
// Unified backend-agnostic key encoding: order-preserving 15-byte ShortStrKey128,
// PackedNarrowKey32 bias/pair codecs, big-endian string prefixes, composite 64/128-bit
// inline key packing/unpacking, and portable bitmask distinct popcount helpers.
// Portable across pure C++20 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code.
#pragma once

#include "common/hash_and_keys/hash_primitives.hpp"
#include "common/port/gpu_qualifiers.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "tenzza_primitives_api.h"

#include <cstdint>

namespace tenzza::common::keys {

// ============================================================================
// Order-Preserving 15-Byte ShortStrKey128
// ============================================================================
// Layout:
//   hi[63:0]  = bytes[0..7]  in big-endian order (zero-padded past len)
//   lo[63:8]  = bytes[8..14] in big-endian order (zero-padded past len)
//   lo[7:0]   = len (0..15) for non-NULL; 0xFF for NULL sentinel

inline constexpr uint32_t kShortStrMaxBytes = 15u;
inline constexpr uint8_t kShortStrNullTag = 0xFFu;

struct ShortStrKey128 {
    uint64_t hi;
    uint64_t lo;
};
static_assert(sizeof(ShortStrKey128) == 16u, "ShortStrKey128 must be 16 bytes");

TENZZA_HD TENZZA_FORCEINLINE ShortStrKey128 MakeShortStrNull() {
    return ShortStrKey128{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
}

TENZZA_HD TENZZA_FORCEINLINE bool ShortStrKey128IsNull(const ShortStrKey128 &k) {
    return static_cast<uint8_t>(k.lo & 0xFFULL) == kShortStrNullTag;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t ShortStrKey128Len(const ShortStrKey128 &k) {
    return static_cast<uint32_t>(k.lo & 0xFFULL);
}

TENZZA_HD TENZZA_FORCEINLINE bool PackShortStrKey128(const uint8_t *bytes, uint32_t len,
                                                     bool is_valid, ShortStrKey128 &out) {
    if (!is_valid) {
        out = MakeShortStrNull();
        return true;
    }
    if (len > kShortStrMaxBytes) {
        out = ShortStrKey128{0ULL, 0ULL};
        return false;
    }
    uint64_t hi = 0ULL;
    uint64_t lo = static_cast<uint64_t>(len);
    const uint32_t n_hi = (len < 8u) ? len : 8u;
    for (uint32_t i = 0u; i < n_hi; ++i) {
        hi |= static_cast<uint64_t>(bytes[i]) << (56u - (i * 8u));
    }
    for (uint32_t i = 8u; i < len; ++i) {
        lo |= static_cast<uint64_t>(bytes[i]) << (56u - ((i - 8u) * 8u));
    }
    out.hi = hi;
    out.lo = lo;
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE void UnpackShortStrKey128(const ShortStrKey128 &k,
                                                       uint8_t out_bytes[15]) {
    const uint32_t len = ShortStrKey128IsNull(k) ? 0u : ShortStrKey128Len(k);
    const uint32_t n_hi = (len < 8u) ? len : 8u;
    for (uint32_t i = 0u; i < n_hi; ++i) {
        out_bytes[i] = static_cast<uint8_t>((k.hi >> (56u - (i * 8u))) & 0xFFULL);
    }
    for (uint32_t i = 8u; i < len && i < kShortStrMaxBytes; ++i) {
        out_bytes[i] = static_cast<uint8_t>((k.lo >> (56u - ((i - 8u) * 8u))) & 0xFFULL);
    }
}

TENZZA_HD TENZZA_FORCEINLINE bool ShortStrKey128Equal(const ShortStrKey128 &a,
                                                      const ShortStrKey128 &b) {
    return a.hi == b.hi && a.lo == b.lo;
}

TENZZA_HD TENZZA_FORCEINLINE bool ShortStrKey128Less(const ShortStrKey128 &a,
                                                     const ShortStrKey128 &b) {
    return (a.hi != b.hi) ? (a.hi < b.hi) : (a.lo < b.lo);
}

TENZZA_HD TENZZA_FORCEINLINE int ShortStrKey128Compare(const ShortStrKey128 &a,
                                                       const ShortStrKey128 &b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t ShortStrKey128Hash(const ShortStrKey128 &k) {
    return tenzza::common::hash::SplitMix64(k.hi ^ tenzza::common::hash::SplitMix64(k.lo));
}

// ============================================================================
// Order- & Equality-Preserving 32-Bit / 64-Bit Narrow & Pair Codecs
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE uint32_t PackBiasI8ToU32(int8_t v) {
    return static_cast<uint32_t>(tenzza::common::semantics::CanonicalKeyCodec<int8_t>::Encode(v));
}

TENZZA_HD TENZZA_FORCEINLINE int8_t UnpackBiasI8FromU32(uint32_t k) {
    return tenzza::common::semantics::CanonicalKeyCodec<int8_t>::Decode(static_cast<uint8_t>(k));
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t PackBiasI16ToU32(int16_t v) {
    return static_cast<uint32_t>(tenzza::common::semantics::CanonicalKeyCodec<int16_t>::Encode(v));
}

TENZZA_HD TENZZA_FORCEINLINE int16_t UnpackBiasI16FromU32(uint32_t k) {
    return tenzza::common::semantics::CanonicalKeyCodec<int16_t>::Decode(static_cast<uint16_t>(k));
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t PackBiasI32ToU32(int32_t v) {
    return tenzza::common::semantics::CanonicalKeyCodec<int32_t>::Encode(v);
}

TENZZA_HD TENZZA_FORCEINLINE int32_t UnpackBiasI32FromU32(uint32_t k) {
    return tenzza::common::semantics::CanonicalKeyCodec<int32_t>::Decode(k);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t PackPairU16ToU32(uint16_t hi16, uint16_t lo16) {
    return (static_cast<uint32_t>(hi16) << 16u) | static_cast<uint32_t>(lo16);
}

TENZZA_HD TENZZA_FORCEINLINE uint16_t UnpackPairU16Hi(uint32_t packed) {
    return static_cast<uint16_t>(packed >> 16u);
}

TENZZA_HD TENZZA_FORCEINLINE uint16_t UnpackPairU16Lo(uint32_t packed) {
    return static_cast<uint16_t>(packed & 0xFFFFu);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t PackPairU32ToU64(uint32_t hi32, uint32_t lo32) {
    return (static_cast<uint64_t>(hi32) << 32u) | static_cast<uint64_t>(lo32);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t UnpackPairU32Hi(uint64_t packed) {
    return static_cast<uint32_t>(packed >> 32u);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t UnpackPairU32Lo(uint64_t packed) {
    return static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
}

// Big-endian zero-right-padded lexicographical prefixes (exact for embedded NULs).
TENZZA_HD TENZZA_FORCEINLINE uint64_t LoadBe64Prefix(const uint8_t *ptr, uint32_t len) {
    if (len == 0u || ptr == nullptr) return 0ULL;
    if (len >= 8u) {
        return (static_cast<uint64_t>(ptr[0]) << 56u) | (static_cast<uint64_t>(ptr[1]) << 48u) |
               (static_cast<uint64_t>(ptr[2]) << 40u) | (static_cast<uint64_t>(ptr[3]) << 32u) |
               (static_cast<uint64_t>(ptr[4]) << 24u) | (static_cast<uint64_t>(ptr[5]) << 16u) |
               (static_cast<uint64_t>(ptr[6]) << 8u) | static_cast<uint64_t>(ptr[7]);
    }
    uint64_t out = 0ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        out |= static_cast<uint64_t>(ptr[i]) << ((7u - i) * 8u);
    }
    return out;
}

TENZZA_HD TENZZA_FORCEINLINE void LoadBe128Prefix(const uint8_t *ptr, uint32_t len,
                                                  uint64_t &p0_out, uint64_t &p1_out) {
    if (len == 0u || ptr == nullptr) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return;
    }
    p0_out = LoadBe64Prefix(ptr, len);
    p1_out = (len > 8u) ? LoadBe64Prefix(ptr + 8u, len - 8u) : 0ULL;
}

// ============================================================================
// Unified Composite 64-Bit / 128-Bit Inline Key Pack Plan & Codecs
// ============================================================================

inline constexpr uint32_t kCompositeMaxKeys = 16u;

// Exact minimum bit-width b in [0..64] such that 2^b >= states.
TENZZA_HD TENZZA_FORCEINLINE uint32_t CeilLog2U64(uint64_t states) {
    if (states <= 1ULL) return 0u;
    uint64_t x = states - 1ULL;
    uint32_t bits = 0u;
    while (x != 0ULL) {
        x >>= 1u;
        ++bits;
    }
    return bits;
}

// Bitmask sentinel for NULL dictionary codes packed into `val_bits` bits (all-ones).
TENZZA_HD TENZZA_FORCEINLINE uint64_t DictNullSentinelForBits(uint32_t val_bits) {
    return (val_bits >= 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << val_bits) - 1ULL);
}

// Tight bit-width for dictionary codes:
//   inclusive_max == false: valid codes in [0 .. dict_cardinality - 1]
//   inclusive_max == true:  valid codes in [0 .. dict_cardinality] (e.g., VDict 0="" + 1..U)
// When has_nulls is true, reserves 1 extra state (all-ones sentinel) for NULL.
// Returns 0u only if required states exceed 2^32.
TENZZA_HD TENZZA_FORCEINLINE uint32_t TightDictBitWidth(uint64_t dict_cardinality, bool has_nulls,
                                                        bool inclusive_max = false) {
    constexpr uint64_t kMaxStates32 = 1ULL << 32u;
    uint64_t states = dict_cardinality;
    if (inclusive_max) {
        if (states >= kMaxStates32) return 0u;
        ++states;
    }
    if (has_nulls) {
        if (states >= kMaxStates32) return 0u;
        ++states;
    }
    if (states > kMaxStates32) return 0u;
    const uint32_t b = CeilLog2U64(states);
    return (b == 0u) ? 1u : b;
}

// Tight bit-width for a signed integer domain [min_val, max_val] (bias-encoded as val - min_val).
TENZZA_HD TENZZA_FORCEINLINE uint32_t TightIntDomainBitWidth(int64_t min_val, int64_t max_val) {
    if (min_val > max_val) return 0u;
    const uint64_t span = static_cast<uint64_t>(max_val) - static_cast<uint64_t>(min_val);
    if (span == 0xFFFFFFFFFFFFFFFFULL) return 64u;
    const uint32_t b = CeilLog2U64(span + 1ULL);
    return (b == 0u) ? 1u : b;
}

// Tight bit-width for an unsigned integer domain [min_val, max_val].
TENZZA_HD TENZZA_FORCEINLINE uint32_t TightU64DomainBitWidth(uint64_t min_val, uint64_t max_val) {
    if (min_val > max_val) return 0u;
    const uint64_t span = max_val - min_val;
    if (span == 0xFFFFFFFFFFFFFFFFULL) return 64u;
    const uint32_t b = CeilLog2U64(span + 1ULL);
    return (b == 0u) ? 1u : b;
}

struct CompositeKeyColumnDesc {
    uint8_t dtype = 0u;
    uint8_t fixed_width = 0u;        // 0 = natural width, or narrowed byte width (1, 2, 4, 8)
    uint8_t has_nulls = 0u;
    uint8_t is_dict_u32 = 0u;        // 1 = dictionary code column (0xFFFFFFFF sentinel for NULL)
    uint8_t dict_inclusive_max = 0u; // 1 = codes in [0..dict_cardinality], 0 = [0..dict_cardinality-1]
    uint8_t has_dict_card = 0u;      // 1 = dict_cardinality is known (else 32-bit fallback)
    uint8_t domain_bit_width = 0u;   // optional explicit FOR_BP bit-width (1..64; 0 = unspecified)
    uint8_t has_domain_range = 0u;   // 1 = signed [domain_min_i64, domain_max_i64], 2 = unsigned u64
    uint64_t dict_cardinality = 0ULL;
    int64_t domain_min_i64 = 0LL;
    int64_t domain_max_i64 = 0LL;
};

struct CompositeKeyPackPlan {
    uint8_t mode = 0u;      // 0 = unsupported, 1 = inline64, 2 = inline128
    uint8_t num_keys = 0u;
    uint8_t fast_kind = 0u; // 1 = 1x64b, 2 = 2x<=32b, 3 = 2x64b (128b), 0 = general
    uint8_t has_dict = 0u;
    uint8_t total_bits = 0u;
    uint16_t dict_key_mask = 0u;
    uint16_t dict_null_mask = 0u;
    uint8_t word_idx[kCompositeMaxKeys]{};
    uint8_t val_shift[kCompositeMaxKeys]{};
    uint8_t val_bits[kCompositeMaxKeys]{};
    uint8_t valid_word[kCompositeMaxKeys]{};
    uint8_t valid_bit[kCompositeMaxKeys]{};
};

struct CompositeKey128 {
    uint64_t w0 = 0ULL;
    uint64_t w1 = 0ULL;
};
static_assert(sizeof(CompositeKey128) == 16u, "CompositeKey128 must be 16 bytes");

TENZZA_HD TENZZA_FORCEINLINE uint32_t CompositeColBitWidth(const CompositeKeyColumnDesc &col,
                                                           bool allow_float_inline = false) {
    if (col.is_dict_u32 != 0u) {
        if (col.has_dict_card != 0u) {
            return TightDictBitWidth(col.dict_cardinality, col.has_nulls != 0u,
                                     col.dict_inclusive_max != 0u);
        }
        return 32u;
    }
    uint32_t bits = 0u;
    bool is_int = false;
    switch (col.dtype) {
    case TENZZA_DTYPE_BOOL:
        return 1u;
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
        bits = 8u;
        is_int = true;
        break;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        bits = 16u;
        is_int = true;
        break;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
        bits = 32u;
        is_int = true;
        break;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
        bits = 64u;
        is_int = true;
        break;
    case TENZZA_DTYPE_F32:
        return allow_float_inline ? 32u : 0u;
    case TENZZA_DTYPE_F64:
        return allow_float_inline ? 64u : 0u;
    default:
        return 0u;
    }
    if (is_int) {
        if (col.fixed_width == 1u && bits > 8u) bits = 8u;
        else if (col.fixed_width == 2u && bits > 16u) bits = 16u;
        else if (col.fixed_width == 4u && bits > 32u) bits = 32u;
        if (col.has_domain_range == 1u) {
            const uint32_t db = TightIntDomainBitWidth(col.domain_min_i64, col.domain_max_i64);
            if (db == 0u) return 0u;
            if (db < bits) bits = db;
        } else if (col.has_domain_range == 2u) {
            const uint32_t db =
                TightU64DomainBitWidth(static_cast<uint64_t>(col.domain_min_i64),
                                       static_cast<uint64_t>(col.domain_max_i64));
            if (db == 0u) return 0u;
            if (db < bits) bits = db;
        }
        if (col.domain_bit_width > 0u && col.domain_bit_width < bits) {
            bits = static_cast<uint32_t>(col.domain_bit_width);
        }
    }
    return bits;
}

TENZZA_HD TENZZA_FORCEINLINE CompositeKeyPackPlan
BuildCompositeKeyPackPlan(const CompositeKeyColumnDesc *cols, uint32_t num_keys,
                          bool allow_float_inline = false) {
    CompositeKeyPackPlan p{};
    if (cols == nullptr || num_keys == 0u || num_keys > kCompositeMaxKeys) return p;
    p.num_keys = static_cast<uint8_t>(num_keys);
    for (uint32_t k = 0u; k < kCompositeMaxKeys; ++k) p.valid_word[k] = 0xFFu;

    uint32_t vbits[kCompositeMaxKeys]{};
    uint8_t needs_vb[kCompositeMaxKeys]{};
    uint32_t total_bits = 0u;
    uint8_t any_dict = 0u;
    bool any_domain_tight = false;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const uint32_t vb = CompositeColBitWidth(cols[k], allow_float_inline);
        if (vb == 0u) return p;
        if (cols[k].is_dict_u32 != 0u) {
            any_dict = 1u;
            p.dict_key_mask |= static_cast<uint16_t>(1u << k);
            if (cols[k].has_nulls != 0u) {
                p.dict_null_mask |= static_cast<uint16_t>(1u << k);
            }
        } else if (cols[k].has_domain_range != 0u || cols[k].domain_bit_width != 0u) {
            any_domain_tight = true;
        }
        const uint8_t nv = (cols[k].is_dict_u32 == 0u && cols[k].has_nulls != 0u) ? 1u : 0u;
        vbits[k] = vb;
        needs_vb[k] = nv;
        total_bits += vb + static_cast<uint32_t>(nv);
    }
    p.has_dict = any_dict;
    p.total_bits = (total_bits <= 255u) ? static_cast<uint8_t>(total_bits) : 255u;

    if (num_keys == 1u && needs_vb[0] == 0u && any_dict == 0u && !any_domain_tight) {
        p.mode = 1u;
        p.fast_kind = 1u;
        p.word_idx[0] = 0u;
        p.val_shift[0] = 0u;
        p.val_bits[0] = 64u;
        return p;
    }
    if (num_keys == 2u && needs_vb[0] == 0u && needs_vb[1] == 0u && any_dict == 0u &&
        !any_domain_tight && vbits[0] <= 32u && vbits[1] <= 32u) {
        p.mode = 1u;
        p.fast_kind = 2u;
        p.word_idx[0] = 0u;
        p.val_shift[0] = 32u;
        p.val_bits[0] = 32u;
        p.word_idx[1] = 0u;
        p.val_shift[1] = 0u;
        p.val_bits[1] = 32u;
        return p;
    }
    if (total_bits <= 64u) {
        uint32_t bit = 0u;
        for (uint32_t k = 0u; k < num_keys; ++k) {
            p.word_idx[k] = 0u;
            p.val_shift[k] = static_cast<uint8_t>(bit);
            p.val_bits[k] = static_cast<uint8_t>(vbits[k]);
            bit += vbits[k];
            if (needs_vb[k] != 0u) {
                p.valid_word[k] = 0u;
                p.valid_bit[k] = static_cast<uint8_t>(bit);
                ++bit;
            }
        }
        p.mode = 1u;
        p.fast_kind = 0u;
        return p;
    }
    if (num_keys == 2u && any_dict == 0u && !any_domain_tight && needs_vb[0] == 0u &&
        needs_vb[1] == 0u) {
        p.mode = 2u;
        p.fast_kind = 3u;
        p.word_idx[0] = 0u;
        p.val_shift[0] = 0u;
        p.val_bits[0] = 64u;
        p.word_idx[1] = 1u;
        p.val_shift[1] = 0u;
        p.val_bits[1] = 64u;
        return p;
    }
    if (total_bits <= 128u) {
        uint32_t used[2] = {0u, 0u};
        for (uint32_t sz = 64u; sz >= 1u; --sz) {
            for (uint32_t k = 0u; k < num_keys; ++k) {
                if (vbits[k] != sz) continue;
                const uint8_t w = (used[0] + sz <= 64u) ? 0u : ((used[1] + sz <= 64u) ? 1u : 0xFFu);
                if (w == 0xFFu) return p;
                p.word_idx[k] = w;
                p.val_shift[k] = static_cast<uint8_t>(used[w]);
                p.val_bits[k] = static_cast<uint8_t>(sz);
                used[w] += sz;
            }
        }
        for (uint32_t k = 0u; k < num_keys; ++k) {
            if (needs_vb[k] == 0u) continue;
            const uint8_t w = (used[0] < 64u) ? 0u : ((used[1] < 64u) ? 1u : 0xFFu);
            if (w == 0xFFu) return p;
            p.valid_word[k] = w;
            p.valid_bit[k] = static_cast<uint8_t>(used[w]);
            ++used[w];
        }
        p.mode = 2u;
        p.fast_kind = 0u;
        return p;
    }
    return p;
}

TENZZA_HD TENZZA_FORCEINLINE void PackCompositeKeyField(const CompositeKeyPackPlan &plan,
                                                        uint32_t key_idx, uint64_t field_bits,
                                                        bool valid, CompositeKey128 &dst) {
    const uint32_t vb = static_cast<uint32_t>(plan.val_bits[key_idx]);
    const uint64_t masked =
        valid ? ((vb >= 64u) ? field_bits : (field_bits & ((1ULL << vb) - 1ULL))) : 0ULL;
    const uint64_t shifted = masked << static_cast<uint32_t>(plan.val_shift[key_idx]);
    if (plan.word_idx[key_idx] == 0u) {
        dst.w0 |= shifted;
    } else {
        dst.w1 |= shifted;
    }
    if (valid && plan.valid_word[key_idx] != 0xFFu) {
        const uint64_t vmask = 1ULL << static_cast<uint32_t>(plan.valid_bit[key_idx]);
        if (plan.valid_word[key_idx] == 0u) {
            dst.w0 |= vmask;
        } else {
            dst.w1 |= vmask;
        }
    }
}

TENZZA_HD TENZZA_FORCEINLINE void UnpackCompositeKeyField(const CompositeKeyPackPlan &plan,
                                                          uint32_t key_idx,
                                                          const CompositeKey128 &src,
                                                          uint64_t &field_bits_out,
                                                          bool &valid_out) {
    if (plan.valid_word[key_idx] != 0xFFu) {
        const uint64_t vw = (plan.valid_word[key_idx] == 0u) ? src.w0 : src.w1;
        valid_out = ((vw >> static_cast<uint32_t>(plan.valid_bit[key_idx])) & 1ULL) != 0ULL;
    } else {
        valid_out = true;
    }
    const uint64_t raw = (plan.word_idx[key_idx] == 0u) ? src.w0 : src.w1;
    const uint32_t vb = static_cast<uint32_t>(plan.val_bits[key_idx]);
    const uint64_t shifted = raw >> static_cast<uint32_t>(plan.val_shift[key_idx]);
    field_bits_out = (vb >= 64u) ? shifted : (shifted & ((1ULL << vb) - 1ULL));
}

// Lossless bit-tight dictionary-code pack/unpack (encodes NULL as DictNullSentinelForBits(vb)).
TENZZA_HD TENZZA_FORCEINLINE void PackCompositeKeyDictField(const CompositeKeyPackPlan &plan,
                                                            uint32_t key_idx, uint32_t code,
                                                            bool valid, CompositeKey128 &dst) {
    const uint32_t vb = static_cast<uint32_t>(plan.val_bits[key_idx]);
    const uint64_t sentinel = DictNullSentinelForBits(vb);
    const uint64_t encoded =
        (!valid || code == 0xFFFFFFFFu) ? sentinel : (static_cast<uint64_t>(code) & sentinel);
    PackCompositeKeyField(plan, key_idx, encoded, true, dst);
}

TENZZA_HD TENZZA_FORCEINLINE void UnpackCompositeKeyDictField(const CompositeKeyPackPlan &plan,
                                                              uint32_t key_idx,
                                                              const CompositeKey128 &src,
                                                              uint32_t &code_out,
                                                              bool &valid_out) {
    uint64_t raw = 0ULL;
    bool vbit = true;
    UnpackCompositeKeyField(plan, key_idx, src, raw, vbit);
    const uint32_t vb = static_cast<uint32_t>(plan.val_bits[key_idx]);
    const bool nullable = ((plan.dict_null_mask >> key_idx) & 1u) != 0u;
    if (!vbit || (nullable && raw == DictNullSentinelForBits(vb))) {
        code_out = 0xFFFFFFFFu;
        valid_out = false;
        return;
    }
    code_out = static_cast<uint32_t>(raw);
    valid_out = true;
}

// Lossless bit-tight FOR_BP / domain-biased signed integer pack/unpack (offset = val - domain_min).
TENZZA_HD TENZZA_FORCEINLINE void PackCompositeKeyIntDomainField(
    const CompositeKeyPackPlan &plan, uint32_t key_idx, int64_t val, int64_t domain_min_i64,
    bool valid, CompositeKey128 &dst) {
    const uint64_t biased =
        valid ? (static_cast<uint64_t>(val) - static_cast<uint64_t>(domain_min_i64)) : 0ULL;
    PackCompositeKeyField(plan, key_idx, biased, valid, dst);
}

TENZZA_HD TENZZA_FORCEINLINE void UnpackCompositeKeyIntDomainField(
    const CompositeKeyPackPlan &plan, uint32_t key_idx, const CompositeKey128 &src,
    int64_t domain_min_i64, int64_t &val_out, bool &valid_out) {
    uint64_t raw = 0ULL;
    UnpackCompositeKeyField(plan, key_idx, src, raw, valid_out);
    val_out = valid_out ? static_cast<int64_t>(static_cast<uint64_t>(domain_min_i64) + raw) : 0LL;
}

TENZZA_HD TENZZA_FORCEINLINE bool CompositeKey128Equal(const CompositeKey128 &a,
                                                       const CompositeKey128 &b) {
    return a.w0 == b.w0 && a.w1 == b.w1;
}

TENZZA_HD TENZZA_FORCEINLINE bool CompositeKey128Less(const CompositeKey128 &a,
                                                      const CompositeKey128 &b) {
    return (a.w0 != b.w0) ? (a.w0 < b.w0) : (a.w1 < b.w1);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t HashCompositeKey64(uint64_t w0) {
    return tenzza::common::hash::SplitMix64(w0);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t HashCompositeKey128(const CompositeKey128 &k) {
    using tenzza::common::hash::CombineHash64;
    using tenzza::common::hash::SplitMix64;
    return CombineHash64(CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k.w0)), SplitMix64(k.w1));
}

// ============================================================================
// Portable Bitmask Distinct Popcount Primitives
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE uint32_t PopcountU64(uint64_t x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(x)));
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcountll(x));
#else
    x = x - ((x >> 1u) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2u) & 0x3333333333333333ULL);
    return static_cast<uint32_t>((((x + (x >> 4u)) & 0x0F0F0F0F0F0F0F0FULL) *
                                  0x0101010101010101ULL) >>
                                 56u);
#endif
}

struct BitmaskDistinct256 {
    uint64_t words[4];
};
static_assert(sizeof(BitmaskDistinct256) == 32u, "BitmaskDistinct256 must be 32 bytes");

TENZZA_HD TENZZA_FORCEINLINE uint64_t BitmaskDistinctCount64(uint64_t word) {
    return static_cast<uint64_t>(PopcountU64(word));
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t BitmaskDistinctCount256(const uint64_t words4[4]) {
    return static_cast<uint64_t>(PopcountU64(words4[0]) + PopcountU64(words4[1]) +
                                 PopcountU64(words4[2]) + PopcountU64(words4[3]));
}

} // namespace tenzza::common::keys
