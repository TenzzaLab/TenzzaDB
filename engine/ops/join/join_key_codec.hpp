// SPDX-License-Identifier: Apache-2.0
// Frozen cross-module hash join key codec, 16-byte hash slot layout, Blocked Bloom helpers,
// and 3-stage exact verification (hash64 -> fixed keys -> len+Prefix64 -> exact byte eq).
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and host C++20/C++23 compilers.
#pragma once

#include "tenzza_join_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "string/german_string.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "storage/column_store_internal.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TENZZA_JCODEC_HD __host__ __device__
#define TENZZA_JCODEC_DEV __device__
#else
#define TENZZA_JCODEC_HD
#define TENZZA_JCODEC_DEV
#endif

namespace tenzza::join::codec {

constexpr uint32_t kEmptyRowId = 0xFFFFFFFFu;
constexpr uint32_t kNoNextDup = 0xFFFFFFFFu;
constexpr uint32_t kBloomBlockWords = 16u; /* 512 bits = 64-byte L2 cache line */

// Exact 16-byte fixed hash slot enabling 128-bit coalesced device loads.
struct alignas(16) JoinHashSlot16 {
    uint64_t hash64;
    uint32_t build_row_id;
    uint32_t next_dup;
};

static_assert(sizeof(JoinHashSlot16) == 16u, "JoinHashSlot16 must be exactly 16 bytes");
static_assert(alignof(JoinHashSlot16) == 16u, "JoinHashSlot16 must be 16-byte aligned");

// Device-copyable hash table descriptor shared across join core and specialized modules.
struct JoinHashTableDesc {
    JoinHashSlot16 *d_slots;
    uint32_t *d_dup_next;
    uint32_t *d_build_matched_bits;
    uint64_t capacity_mask;
    uint64_t build_rows;
};

// Lightweight encoding-agnostic string accessor supporting Flat, Dictionary, FSST, and
// multi-segment resident GpuColumnStore FlexStrColDev encodings so heterogeneous VARCHAR columns
// hash and compare byte-identically without forcing full-column decompression.
struct JoinStringAccessor {
    const uint8_t *char_arr;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint32_t *dict_codes;     // non-null when storage is dict-encoded (row -> dict entry)
    const uint64_t *fsst_symbols;   // non-null when char_arr holds FSST byte codes (<= 255)
    const uint8_t *fsst_sym_lens;   // 256-entry symbol byte lengths for FSST
    const uint64_t *dict_valid_bits; // optional dict-entry validity bitmask for encoding_kind == 5u
    const uint64_t *row_valid_bits;  // optional row validity bitmask for encoding_kind == 5u
    const int32_t *indexed_row_ids;  // optional row-ID indirection for encoding_kind == 5u
    const tenzza::string::german::TenzzaGermanStr16 *german_view; // optional 16B German String view
    uint32_t dict_cardinality;       // M for encoding_kind == 5u (0-based codes 0..M-1)
    uint8_t encoding_kind;          // 0=flat, 1=dict_flat, 2=fsst_flat, 3=dict_fsst, 4=flex_store_ref, 5=transient_dict
    uint8_t _pad[3];
#if defined(__CUDACC__) || defined(__HIPCC__)
    tenzza::storage::internal::FlexStrColDev flex; // active when encoding_kind == 4u
#endif
};

TENZZA_JCODEC_HD inline bool IsSelfValidatingJoinString(uint8_t encoding_kind) {
    return encoding_kind == 4u || encoding_kind == 5u;
}

// Device-copyable single key column view (supports flat, zero-copy narrow GpuFixedCol, and FlexStr).
struct JoinKeyColumnDevice {
    const void *data;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;        // non-null when valid_is_u8 == 1u (zero-copy GpuFixedCol)
    uint64_t row_count;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t is_not_distinct_from;
    uint8_t fixed_width;            // 0 = native flat dtype width, else 1/2/4/8 for GpuFixedCol
    uint8_t valid_is_u8;            // 1 iff valid_u8 is used instead of valid_bits
    JoinStringAccessor str;
};

// ---------------------------------------------------------------------------
// Bitmask & Hash Mixing Primitives
// ---------------------------------------------------------------------------

TENZZA_JCODEC_HD inline bool RowIsValid(const uint64_t *valid_bits, uint64_t row) {
    if (!valid_bits) {
        return true;
    }
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

TENZZA_JCODEC_HD inline bool ResolveTransientDictCodeJoin(const JoinStringAccessor &acc,
                                                          uint64_t row, uint32_t &code_out) {
    if (acc.row_valid_bits != nullptr && !RowIsValid(acc.row_valid_bits, row)) return false;
    uint64_t eff_row = row;
    if (acc.indexed_row_ids != nullptr) {
        const int32_t mapped = acc.indexed_row_ids[row];
        if (mapped < 0) return false;
        eff_row = static_cast<uint64_t>(mapped);
    }
    if (acc.dict_codes == nullptr) return false;
    const uint32_t code = acc.dict_codes[eff_row];
    if (code == 0xFFFFFFFFu || code >= acc.dict_cardinality) return false;
    if (acc.dict_valid_bits != nullptr && !RowIsValid(acc.dict_valid_bits, code)) return false;
    code_out = code;
    return true;
}

TENZZA_JCODEC_HD inline bool KeyRowIsValid(const JoinKeyColumnDevice &col, uint64_t row) {
    if (col.dtype == TENZZA_DTYPE_VARCHAR && col.str.encoding_kind == 5u) {
        uint32_t tmp = 0u;
        return ResolveTransientDictCodeJoin(col.str, row, tmp);
    }
    if (!col.has_nulls) {
        return true;
    }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (col.dtype == TENZZA_DTYPE_VARCHAR && col.str.encoding_kind == 4u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        return tenzza::storage::internal::ReadFlexStrRowDev(col.str.flex, row, sym, slen).is_null == 0u;
    }
#endif
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return RowIsValid(col.valid_bits, row);
}

TENZZA_JCODEC_HD inline bool IsNotDistinctFromBit(uint32_t mask, uint32_t key_idx) {
    if (key_idx >= 32u) {
        return false;
    }
    return ((mask >> key_idx) & 1u) != 0u;
}

// Preserve the order of the referenced columns so the build/probe boundary
// stays contiguous. Projection-only columns do not consume expression slots.
inline bool CompactJoinProgramInputs(const TenzzaExprProgramDesc &src, uint64_t column_count,
                                     TenzzaExprProgramDesc &compact, uint8_t *original) {
    static_assert(TENZZA_EXPR_MAX_INSTRUCTIONS <= UINT8_MAX, "Expression input index too narrow");
    if (!src.num_instructions || src.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        src.num_inputs > column_count) return false;
    uint8_t map[UINT8_MAX + 1u]{};
    for (uint16_t pc = 0; pc < src.num_instructions; ++pc) {
        const auto &ins = src.instructions[pc];
        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
        if (ins.src0_reg >= column_count || (src.num_inputs && ins.src0_reg >= src.num_inputs)) return false;
        map[ins.src0_reg] = 1u;
    }
    compact = src;
    compact.num_inputs = 0u;
    for (uint32_t i = 0; i <= UINT8_MAX; ++i) {
        if (!map[i]) continue;
        original[compact.num_inputs] = static_cast<uint8_t>(i);
        map[i] = compact.num_inputs++;
    }
    for (uint16_t pc = 0; pc < compact.num_instructions; ++pc) {
        auto &ins = compact.instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN) ins.src0_reg = map[ins.src0_reg];
    }
    return true;
}

TENZZA_JCODEC_HD inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

TENZZA_JCODEC_HD inline uint64_t CombineHash64(uint64_t seed, uint64_t v) {
    return SplitMix64(seed ^ (v + 0x9E3779B97F4A7C15ULL + (seed << 6u) + (seed >> 2u)));
}

// ---------------------------------------------------------------------------
// Heterogeneous String Decoding, Prefix64, Hashing & Exact Byte Comparison
// ---------------------------------------------------------------------------

TENZZA_JCODEC_HD inline uint32_t ResolveStringSlotRow(const JoinStringAccessor &acc, uint64_t row) {
    if (acc.dict_codes) {
        return acc.dict_codes[row];
    }
    return static_cast<uint32_t>(row);
}

TENZZA_JCODEC_HD inline void GetEncodedStringSpan(const JoinStringAccessor &acc, uint64_t row,
                                                const uint8_t *&ptr_out, uint32_t &len_out) {
    const uint32_t slot = ResolveStringSlotRow(acc, row);
    const uint32_t off = acc.offsets ? acc.offsets[slot] : 0u;
    const uint32_t len =
        acc.lengths ? acc.lengths[slot] : (acc.offsets ? (acc.offsets[slot + 1u] - off) : 0u);
    ptr_out = acc.char_arr ? (acc.char_arr + off) : nullptr;
    len_out = len;
}

TENZZA_JCODEC_HD inline void ResolveJoinStringSpan(const JoinStringAccessor &acc, uint64_t row,
                                                 const uint8_t *&ptr_out, uint32_t &len_out,
                                                 const uint64_t *&fsst_syms_out,
                                                 const uint8_t *&fsst_lens_out,
                                                 bool &is_fsst_out, bool &is_null_out) {
    if (acc.encoding_kind == 5u) {
        fsst_syms_out = nullptr;
        fsst_lens_out = nullptr;
        is_fsst_out = false;
        uint32_t code = 0u;
        if (!ResolveTransientDictCodeJoin(acc, row, code)) {
            is_null_out = true;
            ptr_out = nullptr;
            len_out = 0u;
            return;
        }
        is_null_out = false;
        const uint32_t off = acc.offsets ? acc.offsets[code] : 0u;
        const uint32_t len =
            acc.lengths ? acc.lengths[code] : (acc.offsets ? (acc.offsets[code + 1u] - off) : 0u);
        ptr_out = (len > 0u && acc.char_arr != nullptr) ? (acc.char_arr + off) : nullptr;
        len_out = len;
        return;
    }
    if (acc.encoding_kind == 4u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        fsst_syms_out = nullptr;
        fsst_lens_out = nullptr;
        const auto sp =
            tenzza::storage::internal::ReadFlexStrRowDev(acc.flex, row, fsst_syms_out, fsst_lens_out);
        is_null_out = (sp.is_null != 0u);
        ptr_out = is_null_out ? nullptr : sp.ptr;
        len_out = is_null_out ? 0u : sp.len;
        is_fsst_out = !is_null_out && (sp.is_fsst != 0u) &&
                      (fsst_syms_out != nullptr) && (fsst_lens_out != nullptr);
#else
        (void)row;
        ptr_out = nullptr;
        len_out = 0u;
        fsst_syms_out = nullptr;
        fsst_lens_out = nullptr;
        is_fsst_out = false;
        is_null_out = true;
#endif
        return;
    }
    is_null_out = false;
    GetEncodedStringSpan(acc, row, ptr_out, len_out);
    fsst_syms_out = acc.fsst_symbols;
    fsst_lens_out = acc.fsst_sym_lens;
    is_fsst_out = (acc.encoding_kind == 2u || acc.encoding_kind == 3u) &&
                  (fsst_syms_out != nullptr) && (fsst_lens_out != nullptr);
}

// Streaming byte iterator over either flat bytes or FSST-compressed bytes.
struct JoinStringByteCursor {
    const uint8_t *src;
    uint32_t src_len;
    uint32_t src_pos;
    const uint64_t *fsst_syms;
    const uint8_t *fsst_lens;
    uint64_t cur_sym_word;
    uint8_t cur_sym_rem;
    uint8_t cur_sym_idx;
    bool is_fsst;

    TENZZA_JCODEC_HD inline void InitFromSpan(const uint8_t *ptr, uint32_t len,
                                            const uint64_t *syms, const uint8_t *lens,
                                            bool fsst) {
        src = ptr;
        src_len = len;
        src_pos = 0u;
        fsst_syms = syms;
        fsst_lens = lens;
        cur_sym_word = 0ULL;
        cur_sym_rem = 0u;
        cur_sym_idx = 0u;
        is_fsst = fsst && (syms != nullptr) && (lens != nullptr);
    }

    TENZZA_JCODEC_HD inline void Init(const JoinStringAccessor &acc, uint64_t row) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        const uint64_t *syms = nullptr;
        const uint8_t *lens = nullptr;
        bool fsst = false;
        bool is_null = false;
        ResolveJoinStringSpan(acc, row, ptr, len, syms, lens, fsst, is_null);
        InitFromSpan(is_null ? nullptr : ptr, is_null ? 0u : len, syms, lens, fsst);
    }

    TENZZA_JCODEC_HD inline bool NextByte(uint8_t &byte_out) {
        if (!is_fsst) {
            if (src_pos >= src_len) {
                return false;
            }
            byte_out = src[src_pos++];
            return true;
        }
        if (cur_sym_rem > 0u) {
            byte_out = static_cast<uint8_t>((cur_sym_word >> (cur_sym_idx * 8u)) & 0xFFu);
            ++cur_sym_idx;
            --cur_sym_rem;
            return true;
        }
        if (src_pos >= src_len) {
            return false;
        }
        const uint8_t code = src[src_pos++];
        if (code == 255u) {
            if (src_pos >= src_len) {
                return false;
            }
            byte_out = src[src_pos++];
            return true;
        }
        const uint8_t slen = fsst_lens[code];
        if (slen == 0u) {
            return false;
        }
        cur_sym_word = fsst_syms[code];
        byte_out = static_cast<uint8_t>(cur_sym_word & 0xFFu);
        cur_sym_idx = 1u;
        cur_sym_rem = static_cast<uint8_t>(slen - 1u);
        return true;
    }
};

TENZZA_JCODEC_HD inline uint64_t HashAndPrefixStringSpan(const uint8_t *ptr, uint32_t len,
                                                       const uint64_t *fsst_syms,
                                                       const uint8_t *fsst_lens, bool is_fsst,
                                                       uint32_t &decoded_len_out,
                                                       uint64_t &prefix64_out) {
    uint64_t h = 0xCBF29CE484222325ULL;
    uint64_t prefix = 0ULL;
    if (!is_fsst) {
        for (uint32_t i = 0u; i < len; ++i) {
            const uint8_t b = ptr[i];
            h ^= static_cast<uint64_t>(b);
            h *= 0x100000001B3ULL;
            if (i < 8u) {
                prefix |= static_cast<uint64_t>(b) << ((7u - i) * 8u);
            }
        }
        decoded_len_out = len;
        prefix64_out = prefix;
        return SplitMix64(h ^ (static_cast<uint64_t>(len) << 32u));
    }
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < len;) {
        const uint8_t code = ptr[i++];
        if (code == 255u) {
            if (i < len) {
                const uint8_t b = ptr[i++];
                h ^= static_cast<uint64_t>(b);
                h *= 0x100000001B3ULL;
                if (n < 8u) {
                    prefix |= static_cast<uint64_t>(b) << ((7u - n) * 8u);
                }
                ++n;
            }
        } else {
            const uint8_t slen = fsst_lens[code];
            if (slen == 0u) {
                break;
            }
            uint64_t w = fsst_syms[code];
            for (uint8_t j = 0u; j < slen; ++j) {
                const uint8_t b = static_cast<uint8_t>(w & 0xFFu);
                h ^= static_cast<uint64_t>(b);
                h *= 0x100000001B3ULL;
                if (n < 8u) {
                    prefix |= static_cast<uint64_t>(b) << ((7u - n) * 8u);
                }
                w >>= 8u;
                ++n;
            }
        }
    }
    decoded_len_out = n;
    prefix64_out = prefix;
    return SplitMix64(h ^ (static_cast<uint64_t>(n) << 32u));
}

// Computes exact decoded byte length, 8-byte big-endian Prefix64, and canonical 64-bit hash
// identically across Flat, LocalDict, GlobalDict, FSST, and multi-segment VNative encodings.
TENZZA_JCODEC_HD inline uint64_t HashAndPrefixString(const JoinStringAccessor &acc, uint64_t row,
                                                   uint32_t &decoded_len_out,
                                                   uint64_t &prefix64_out) {
    const uint8_t *ptr = nullptr;
    uint32_t len = 0u;
    const uint64_t *syms = nullptr;
    const uint8_t *lens = nullptr;
    bool is_fsst = false;
    bool is_null = false;
    ResolveJoinStringSpan(acc, row, ptr, len, syms, lens, is_fsst, is_null);
    if (is_null) {
        decoded_len_out = 0u;
        prefix64_out = 0ULL;
        return SplitMix64(0xCBF29CE484222325ULL);
    }
    return HashAndPrefixStringSpan(ptr, len, syms, lens, is_fsst, decoded_len_out, prefix64_out);
}

TENZZA_JCODEC_HD inline bool StringSpansEqualExact(const uint8_t *lp, uint32_t ll,
                                                 const uint64_t *lsym, const uint8_t *llen,
                                                 bool l_fsst, const uint8_t *rp, uint32_t rl,
                                                 const uint64_t *rsym, const uint8_t *rlen,
                                                 bool r_fsst) {
    if (!l_fsst && !r_fsst) {
        if (ll != rl) {
            return false;
        }
        uint64_t lp64 = 0ULL;
        uint64_t rp64 = 0ULL;
        const uint32_t pbytes = (ll < 8u) ? ll : 8u;
        for (uint32_t i = 0u; i < pbytes; ++i) {
            lp64 |= static_cast<uint64_t>(lp[i]) << ((7u - i) * 8u);
            rp64 |= static_cast<uint64_t>(rp[i]) << ((7u - i) * 8u);
        }
        if (lp64 != rp64) {
            return false;
        }
        for (uint32_t i = pbytes; i < ll; ++i) {
            if (lp[i] != rp[i]) {
                return false;
            }
        }
        return true;
    }
    JoinStringByteCursor lc;
    JoinStringByteCursor rc;
    lc.InitFromSpan(lp, ll, lsym, llen, l_fsst);
    rc.InitFromSpan(rp, rl, rsym, rlen, r_fsst);
    uint8_t lb = 0u;
    uint8_t rb = 0u;
    for (;;) {
        const bool l_ok = lc.NextByte(lb);
        const bool r_ok = rc.NextByte(rb);
        if (l_ok != r_ok) {
            return false;
        }
        if (!l_ok) {
            return true;
        }
        if (lb != rb) {
            return false;
        }
    }
}

// Fast 3-stage string equality: (len + Prefix64) short-circuit -> exact byte verification,
// with 128-bit TenzzaGermanStr16 fast path (0 build pointer chases for len <= 12,
// 4B prefix register reject for len > 12) whenever german_view is populated.
TENZZA_JCODEC_HD inline bool GermanStrEqualsResolvedSpan(
    const tenzza::string::german::TenzzaGermanStr16 &g, const uint8_t *rp, uint32_t rl,
    const uint64_t *rsym, const uint8_t *rlen, bool r_fsst) {
    if (tenzza::string::german::GermanStrIsNull(g)) return false;
    if (!r_fsst) {
        return tenzza::string::german::GermanStrEqualsSpan(g, rp, rl);
    }
    if (g.len <= tenzza::string::german::kGermanStrInlineMax) {
        uint8_t buf[tenzza::string::german::kGermanStrInlineMax];
        const uint32_t p = (g.len < 4u) ? g.len : 4u;
        for (uint32_t i = 0u; i < p; ++i) buf[i] = g.prefix[i];
        for (uint32_t i = 4u; i < g.len; ++i) buf[i] = g.u.inl_tail[i - 4u];
        return StringSpansEqualExact(buf, g.len, nullptr, nullptr, false, rp, rl, rsym, rlen, true);
    }
    return StringSpansEqualExact(g.u.ptr, g.len, nullptr, nullptr, false, rp, rl, rsym, rlen, true);
}

TENZZA_JCODEC_HD inline bool StringsEqualExact(const JoinStringAccessor &lhs, uint64_t lhs_row,
                                             const JoinStringAccessor &rhs, uint64_t rhs_row) {
    if (lhs.german_view != nullptr && rhs.german_view != nullptr) {
        const auto ga = tenzza::string::german::LoadGermanStr16(lhs.german_view, lhs_row);
        const auto gb = tenzza::string::german::LoadGermanStr16(rhs.german_view, rhs_row);
        const bool l_null = tenzza::string::german::GermanStrIsNull(ga);
        const bool r_null = tenzza::string::german::GermanStrIsNull(gb);
        if (l_null || r_null) return l_null && r_null;
        return tenzza::string::german::GermanStrEqual(ga, gb);
    }
    if (lhs.german_view != nullptr) {
        const auto ga = tenzza::string::german::LoadGermanStr16(lhs.german_view, lhs_row);
        const bool l_null = tenzza::string::german::GermanStrIsNull(ga);
        const uint8_t *rp = nullptr;
        uint32_t rl = 0u;
        const uint64_t *rsym = nullptr;
        const uint8_t *rlen = nullptr;
        bool r_fsst = false;
        bool r_null = false;
        ResolveJoinStringSpan(rhs, rhs_row, rp, rl, rsym, rlen, r_fsst, r_null);
        if (l_null || r_null) return l_null && r_null;
        return GermanStrEqualsResolvedSpan(ga, rp, rl, rsym, rlen, r_fsst);
    }
    if (rhs.german_view != nullptr) {
        const auto gb = tenzza::string::german::LoadGermanStr16(rhs.german_view, rhs_row);
        const bool r_null = tenzza::string::german::GermanStrIsNull(gb);
        const uint8_t *lp = nullptr;
        uint32_t ll = 0u;
        const uint64_t *lsym = nullptr;
        const uint8_t *llen = nullptr;
        bool l_fsst = false;
        bool l_null = false;
        ResolveJoinStringSpan(lhs, lhs_row, lp, ll, lsym, llen, l_fsst, l_null);
        if (l_null || r_null) return l_null && r_null;
        return GermanStrEqualsResolvedSpan(gb, lp, ll, lsym, llen, l_fsst);
    }
    const uint8_t *lp = nullptr;
    const uint8_t *rp = nullptr;
    uint32_t ll = 0u;
    uint32_t rl = 0u;
    const uint64_t *lsym = nullptr;
    const uint64_t *rsym = nullptr;
    const uint8_t *llen = nullptr;
    const uint8_t *rlen = nullptr;
    bool l_fsst = false;
    bool r_fsst = false;
    bool l_null = false;
    bool r_null = false;
    ResolveJoinStringSpan(lhs, lhs_row, lp, ll, lsym, llen, l_fsst, l_null);
    ResolveJoinStringSpan(rhs, rhs_row, rp, rl, rsym, rlen, r_fsst, r_null);
    if (l_null || r_null) {
        return l_null && r_null;
    }
    return StringSpansEqualExact(lp, ll, lsym, llen, l_fsst, rp, rl, rsym, rlen, r_fsst);
}

// ---------------------------------------------------------------------------
// Narrow/Flat Fixed-Width Loaders, Canonical Multi-Key Hash Encoder & Exact Verifier
//   - Canonical float/double hashing: NaN == NaN, -0.0 == +0.0
//   - IS NOT DISTINCT FROM: NULL hashes to fixed sentinel & matches NULL
//   - Standard equi-join: any NULL key marks row non-matchable (has_null_reject=true)
// ---------------------------------------------------------------------------

TENZZA_JCODEC_HD inline int64_t ReadSignedNarrowI64(const void *data, uint8_t width, uint64_t row) {
    if (width == 1u) return static_cast<int64_t>(static_cast<const int8_t *>(data)[row]);
    if (width == 2u) return static_cast<int64_t>(static_cast<const int16_t *>(data)[row]);
    if (width == 4u) return static_cast<int64_t>(static_cast<const int32_t *>(data)[row]);
    return static_cast<const int64_t *>(data)[row];
}

TENZZA_JCODEC_HD inline int64_t LoadSignedI64(const JoinKeyColumnDevice &col, uint64_t row) {
    if (col.fixed_width != 0u) {
        return ReadSignedNarrowI64(col.data, col.fixed_width, row);
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:  return static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
    case TENZZA_DTYPE_I16: return static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
    case TENZZA_DTYPE_I32: return static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
    case TENZZA_DTYPE_I64: return static_cast<const int64_t *>(col.data)[row];
    default: return 0LL;
    }
}

TENZZA_JCODEC_HD inline uint64_t LoadUnsignedU64(const JoinKeyColumnDevice &col, uint64_t row) {
    if (col.fixed_width != 0u) {
        const int64_t sv = ReadSignedNarrowI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(sv) & 0xFFULL;
        case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(sv) & 0xFFFFULL;
        case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
        case TENZZA_DTYPE_U64:  return static_cast<uint64_t>(sv);
        case TENZZA_DTYPE_BOOL: return (sv != 0LL) ? 1ULL : 0ULL;
        default: return static_cast<uint64_t>(sv);
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<const uint64_t *>(col.data)[row];
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    default: return 0ULL;
    }
}

TENZZA_JCODEC_HD inline uint64_t HashSingleKeyValue(const JoinKeyColumnDevice &col, uint64_t row) {
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        return SplitMix64(static_cast<uint64_t>(LoadSignedI64(col, row)));
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_BOOL:
        return SplitMix64(LoadUnsignedU64(col, row));
    case TENZZA_DTYPE_F32:
        return SplitMix64(static_cast<uint64_t>(
            tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row])));
    case TENZZA_DTYPE_F64:
        return SplitMix64(
            tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]));
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(col.data)[row];
        return CombineHash64(SplitMix64(v.lo), SplitMix64(static_cast<uint64_t>(v.hi)));
    }
    case TENZZA_DTYPE_VARCHAR: {
        if (col.str.german_view != nullptr) {
            return tenzza::string::german::GermanStrHash64(
                tenzza::string::german::LoadGermanStr16(col.str.german_view, row));
        }
        uint32_t dlen = 0u;
        uint64_t pref = 0ULL;
        return HashAndPrefixString(col.str, row, dlen, pref);
    }
    default:
        return 0ULL;
    }
}

TENZZA_JCODEC_HD inline uint64_t HashMultiKeyRow(const JoinKeyColumnDevice *keys, uint32_t num_keys,
                                               uint32_t is_ndf_mask, uint64_t row,
                                               bool &has_null_reject_out) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    has_null_reject_out = false;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const bool ndf = keys[k].is_not_distinct_from != 0u || IsNotDistinctFromBit(is_ndf_mask, k);
        if (keys[k].dtype == TENZZA_DTYPE_VARCHAR && keys[k].str.german_view != nullptr) {
            const auto g = tenzza::string::german::LoadGermanStr16(keys[k].str.german_view, row);
            if (tenzza::string::german::GermanStrIsNull(g)) {
                if (!ndf) {
                    has_null_reject_out = true;
                    return 0ULL;
                }
                h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
            } else {
                h = CombineHash64(h, tenzza::string::german::GermanStrHash64(g));
            }
            continue;
        }
        if (keys[k].dtype == TENZZA_DTYPE_VARCHAR &&
            IsSelfValidatingJoinString(keys[k].str.encoding_kind)) {
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            const uint64_t *syms = nullptr;
            const uint8_t *lens = nullptr;
            bool is_fsst = false;
            bool is_null = false;
            ResolveJoinStringSpan(keys[k].str, row, ptr, len, syms, lens, is_fsst, is_null);
            if (is_null) {
                if (!ndf) {
                    has_null_reject_out = true;
                    return 0ULL;
                }
                h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
            } else {
                uint32_t dlen = 0u;
                uint64_t pref = 0ULL;
                h = CombineHash64(
                    h, HashAndPrefixStringSpan(ptr, len, syms, lens, is_fsst, dlen, pref));
            }
            continue;
        }
        const bool valid = KeyRowIsValid(keys[k], row);
        if (!valid) {
            if (!ndf) {
                has_null_reject_out = true;
                return 0ULL;
            }
            h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
        } else {
            h = CombineHash64(h, HashSingleKeyValue(keys[k], row));
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

// ---------------------------------------------------------------------------
// Small-Build Single-VARCHAR Fast Pre-Filter & Dict-Domain Pre-Probe Helpers
// ---------------------------------------------------------------------------

struct SmallVarcharBuildFilter {
    uint64_t len_mask;  // bit L set iff build contains a non-null string of decoded length L < 64
    uint32_t min_len;   // minimum decoded length among non-null build strings
    uint32_t max_len;   // maximum decoded length among non-null build strings
    uint8_t has_empty;  // 1 iff build contains a non-null empty string ""
    uint8_t has_valid;  // 1 iff build contains at least one non-null string
    uint8_t enabled;    // 1 iff active for small single-VARCHAR build
    uint8_t _pad[5];
};

struct VarcharDictPreprobeDesc {
    const int32_t *d_dict_head;   // -1 = no match, >= 0 = unique build row (kDedup) or HT chain head
    const uint32_t *d_dict_snext; // chain snext for first node (!kDedup)
    const uint64_t *d_dict_h64;   // exact single-VARCHAR join hash (!kDedup)
    const uint32_t *d_ld_prefix;  // [num_segs + 1] for VNative LOCAL_DICT (dict_mode == 4)
    uint32_t dict_len;            // number of entries in d_dict_head
    uint8_t dict_mode;            // 0=off, 1=enc1 VDict, 2=enc4 flex VDict, 3=enc5 transient dict, 4=enc4 VNative LOCAL_DICT
    uint8_t _pad[3];
};

TENZZA_JCODEC_HD inline uint64_t HashSingleVarcharSpanJoin(const uint8_t *ptr, uint32_t len,
                                                           const uint64_t *syms,
                                                           const uint8_t *lens, bool is_fsst) {
    uint32_t dlen = 0u;
    uint64_t pref = 0ULL;
    const uint64_t h = CombineHash64(
        0x243F6A8885A308D3ULL,
        HashAndPrefixStringSpan(ptr, len, syms, lens, is_fsst, dlen, pref));
    return (h == 0ULL) ? 1ULL : h;
}

TENZZA_JCODEC_HD inline bool SmallVarcharFilterRejects(const SmallVarcharBuildFilter &svf,
                                                       uint32_t len, bool is_fsst) {
    if (svf.has_valid == 0u) return true;
    if (len == 0u) return svf.has_empty == 0u;
    if (!is_fsst) {
        if (len < svf.min_len || len > svf.max_len) return true;
        if (len < 64u && ((svf.len_mask >> len) & 1ULL) == 0ULL) return true;
    }
    return false;
}

TENZZA_JCODEC_HD inline bool FixedKeyValuesEqual(const JoinKeyColumnDevice &bcol, uint64_t brow,
                                               const JoinKeyColumnDevice &pcol, uint64_t prow) {
    if (bcol.dtype != pcol.dtype) {
        return false;
    }
    switch (bcol.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        return LoadSignedI64(bcol, brow) == LoadSignedI64(pcol, prow);
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_BOOL:
        return LoadUnsignedU64(bcol, brow) == LoadUnsignedU64(pcol, prow);
    case TENZZA_DTYPE_F32:
        return tenzza::runtime::semantics::FloatEqDuckDB(static_cast<const float *>(bcol.data)[brow],
                                             static_cast<const float *>(pcol.data)[prow]);
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::DoubleEqDuckDB(static_cast<const double *>(bcol.data)[brow],
                                              static_cast<const double *>(pcol.data)[prow]);
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 bv = static_cast<const TenzzaI128 *>(bcol.data)[brow];
        const TenzzaI128 pv = static_cast<const TenzzaI128 *>(pcol.data)[prow];
        return bv.lo == pv.lo && bv.hi == pv.hi;
    }
    default:
        return false;
    }
}

// 3-Stage Exact Row Verification:
//   Stage 1: caller already verified hash match
//   Stage 2: check NULL/IS NOT DISTINCT FROM and fixed-width keys first (cheap register ops)
//   Stage 3: check VARCHAR keys via single span resolve + (len + Prefix64 -> exact byte eq)
TENZZA_JCODEC_HD inline bool VerifyJoinRowPairExact(const JoinKeyColumnDevice *build_keys,
                                                  uint64_t build_row,
                                                  const JoinKeyColumnDevice *probe_keys,
                                                  uint64_t probe_row, uint32_t num_keys,
                                                  uint32_t is_ndf_mask) {
    // Stage 2: NULL checks & fixed-width keys (defer flex_store_ref / German VARCHAR to Stage 3).
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (build_keys[k].dtype == TENZZA_DTYPE_VARCHAR &&
            (build_keys[k].str.german_view != nullptr ||
             probe_keys[k].str.german_view != nullptr ||
             IsSelfValidatingJoinString(build_keys[k].str.encoding_kind) ||
             IsSelfValidatingJoinString(probe_keys[k].str.encoding_kind))) {
            continue;
        }
        const bool b_valid = KeyRowIsValid(build_keys[k], build_row);
        const bool p_valid = KeyRowIsValid(probe_keys[k], probe_row);
        const bool ndf = build_keys[k].is_not_distinct_from != 0u ||
                         probe_keys[k].is_not_distinct_from != 0u ||
                         IsNotDistinctFromBit(is_ndf_mask, k);
        if (!b_valid || !p_valid) {
            if (ndf && !b_valid && !p_valid) {
                continue;
            }
            return false;
        }
        if (build_keys[k].dtype != TENZZA_DTYPE_VARCHAR) {
            if (!FixedKeyValuesEqual(build_keys[k], build_row, probe_keys[k], probe_row)) {
                return false;
            }
        }
    }
    // Stage 3: variable-length VARCHAR keys (single span decode for flex + Prefix64 -> exact eq).
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (build_keys[k].dtype != TENZZA_DTYPE_VARCHAR) {
            continue;
        }
        const bool ndf = build_keys[k].is_not_distinct_from != 0u ||
                         probe_keys[k].is_not_distinct_from != 0u ||
                         IsNotDistinctFromBit(is_ndf_mask, k);
        if (build_keys[k].str.german_view != nullptr) {
            const auto bg = tenzza::string::german::LoadGermanStr16(
                build_keys[k].str.german_view, build_row);
            const bool b_null = tenzza::string::german::GermanStrIsNull(bg);
            if (probe_keys[k].str.german_view != nullptr) {
                const auto pg = tenzza::string::german::LoadGermanStr16(
                    probe_keys[k].str.german_view, probe_row);
                const bool p_null = tenzza::string::german::GermanStrIsNull(pg);
                if (b_null || p_null) {
                    if (ndf && b_null && p_null) continue;
                    return false;
                }
                if (!tenzza::string::german::GermanStrEqual(bg, pg)) return false;
                continue;
            }
            const bool p_flex = IsSelfValidatingJoinString(probe_keys[k].str.encoding_kind);
            bool p_null = p_flex ? false : !KeyRowIsValid(probe_keys[k], probe_row);
            const uint8_t *pp = nullptr;
            uint32_t pl = 0u;
            const uint64_t *psym = nullptr;
            const uint8_t *plen = nullptr;
            bool p_fsst = false;
            if (!p_null) {
                ResolveJoinStringSpan(probe_keys[k].str, probe_row, pp, pl, psym, plen, p_fsst,
                                      p_null);
            }
            if (b_null || p_null) {
                if (ndf && b_null && p_null) continue;
                return false;
            }
            if (!GermanStrEqualsResolvedSpan(bg, pp, pl, psym, plen, p_fsst)) return false;
            continue;
        }
        const bool b_flex = IsSelfValidatingJoinString(build_keys[k].str.encoding_kind);
        const bool p_flex = IsSelfValidatingJoinString(probe_keys[k].str.encoding_kind);
        if (b_flex || p_flex) {
            const uint8_t *bp = nullptr;
            const uint8_t *pp = nullptr;
            uint32_t bl = 0u;
            uint32_t pl = 0u;
            const uint64_t *bsym = nullptr;
            const uint64_t *psym = nullptr;
            const uint8_t *blen = nullptr;
            const uint8_t *plen = nullptr;
            bool b_fsst = false;
            bool p_fsst = false;
            bool b_null = b_flex ? false : !KeyRowIsValid(build_keys[k], build_row);
            bool p_null = p_flex ? false : !KeyRowIsValid(probe_keys[k], probe_row);
            if (!b_null) {
                ResolveJoinStringSpan(build_keys[k].str, build_row, bp, bl, bsym, blen, b_fsst,
                                      b_null);
            }
            if (!p_null) {
                ResolveJoinStringSpan(probe_keys[k].str, probe_row, pp, pl, psym, plen, p_fsst,
                                      p_null);
            }
            if (b_null || p_null) {
                if (ndf && b_null && p_null) {
                    continue;
                }
                return false;
            }
            if (!StringSpansEqualExact(bp, bl, bsym, blen, b_fsst, pp, pl, psym, plen, p_fsst)) {
                return false;
            }
            continue;
        }
        const bool b_valid = KeyRowIsValid(build_keys[k], build_row);
        const bool p_valid = KeyRowIsValid(probe_keys[k], probe_row);
        if (!b_valid && !p_valid) {
            continue; // Already validated as ndf in Stage 2.
        }
        if (!StringsEqualExact(build_keys[k].str, build_row, probe_keys[k].str, probe_row)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Key-Level 3-Valued Comparisons & Canonical Sort-Range Encoders
// ---------------------------------------------------------------------------

TENZZA_JCODEC_HD inline uint64_t EncodeSortableU64(const JoinKeyColumnDevice &col, uint64_t row) {
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        return static_cast<uint64_t>(LoadSignedI64(col, row)) ^ 0x8000000000000000ULL;
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_BOOL:
        return LoadUnsignedU64(col, row);
    case TENZZA_DTYPE_F32:
        return tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]);
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
    default:
        return 0ULL;
    }
}

// 3-valued comparison: 1 (TRUE), 0 (FALSE), -1 (UNKNOWN) for probe[prow] <cmp_op> build[brow].
TENZZA_JCODEC_HD inline int8_t CompareKeyPair3Val(const JoinKeyColumnDevice &bcol, uint64_t brow,
                                                     const JoinKeyColumnDevice &pcol, uint64_t prow,
                                                     uint8_t cmp_op, bool is_ndf) {
    const bool bv = KeyRowIsValid(bcol, brow);
    const bool pv = KeyRowIsValid(pcol, prow);
    if (!bv || !pv) {
        if (is_ndf && cmp_op == TENZZA_JOIN_CMP_EQ) return (!bv && !pv) ? int8_t{1} : int8_t{0};
        if (is_ndf && cmp_op == TENZZA_JOIN_CMP_NEQ) return (!bv && !pv) ? int8_t{0} : int8_t{1};
        return int8_t{-1};
    }

    int cmp = 0;
    if (pcol.dtype == TENZZA_DTYPE_VARCHAR) {
        if (pcol.str.german_view != nullptr && bcol.str.german_view != nullptr) {
            const auto pg = tenzza::string::german::LoadGermanStr16(pcol.str.german_view, prow);
            const auto bg = tenzza::string::german::LoadGermanStr16(bcol.str.german_view, brow);
            cmp = tenzza::string::german::GermanStrCompare(pg, bg);
        } else {
            tenzza::join::codec::JoinStringByteCursor pc, bc;
            pc.Init(pcol.str, prow);
            bc.Init(bcol.str, brow);
            uint8_t pb = 0u, bb = 0u;
            for (;;) {
                const bool pok = pc.NextByte(pb), bok = bc.NextByte(bb);
                if (!pok && !bok) { cmp = 0; break; }
                if (!pok) { cmp = -1; break; }
                if (!bok) { cmp = 1; break; }
                if (pb != bb) { cmp = (pb < bb) ? -1 : 1; break; }
            }
        }
    } else if (pcol.dtype == TENZZA_DTYPE_I128) {
        const TenzzaI128 p128 = static_cast<const TenzzaI128 *>(pcol.data)[prow];
        const TenzzaI128 b128 = static_cast<const TenzzaI128 *>(bcol.data)[brow];
        cmp = tenzza::runtime::semantics::CmpI128(tenzza::runtime::semantics::SignedI128{p128.lo, p128.hi},
                                      tenzza::runtime::semantics::SignedI128{b128.lo, b128.hi});
    } else {
        const uint64_t pk = EncodeSortableU64(pcol, prow);
        const uint64_t bk = EncodeSortableU64(bcol, brow);
        cmp = (pk < bk) ? -1 : ((pk > bk) ? 1 : 0);
    }

    switch (cmp_op) {
    case TENZZA_JOIN_CMP_EQ:  return (cmp == 0) ? int8_t{1} : int8_t{0};
    case TENZZA_JOIN_CMP_LT:  return (cmp < 0)  ? int8_t{1} : int8_t{0};
    case TENZZA_JOIN_CMP_LE:  return (cmp <= 0) ? int8_t{1} : int8_t{0};
    case TENZZA_JOIN_CMP_GT:  return (cmp > 0)  ? int8_t{1} : int8_t{0};
    case TENZZA_JOIN_CMP_GE:  return (cmp >= 0) ? int8_t{1} : int8_t{0};
    case TENZZA_JOIN_CMP_NEQ: return (cmp != 0) ? int8_t{1} : int8_t{0};
    default: return int8_t{0};
    }
}

// ---------------------------------------------------------------------------
// L2 Cache-Line Blocked Bloom Filter Helpers (512-bit blocks, 4-probe)
// ---------------------------------------------------------------------------

TENZZA_JCODEC_HD inline uint64_t BloomBlockIndex(uint64_t hash64, uint64_t num_blocks) {
    return (num_blocks > 0ULL) ? (hash64 % num_blocks) : 0ULL;
}

TENZZA_JCODEC_HD inline bool BloomBlockTest(const uint32_t *bloom_words, uint64_t num_blocks,
                                          uint64_t hash64) {
    if (!bloom_words || num_blocks == 0ULL) {
        return true;
    }
    const uint64_t blk = BloomBlockIndex(hash64, num_blocks);
    const uint32_t *base = bloom_words + blk * kBloomBlockWords;
    const uint64_t h2 = SplitMix64(hash64 ^ 0xA24BAED4963EE407ULL);
    const uint32_t b0 = static_cast<uint32_t>(hash64 & 511u);
    const uint32_t b1 = static_cast<uint32_t>((hash64 >> 16u) & 511u);
    const uint32_t b2 = static_cast<uint32_t>(h2 & 511u);
    const uint32_t b3 = static_cast<uint32_t>((h2 >> 16u) & 511u);
    return ((base[b0 >> 5u] >> (b0 & 31u)) & 1u) != 0u &&
           ((base[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u &&
           ((base[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u &&
           ((base[b3 >> 5u] >> (b3 & 31u)) & 1u) != 0u;
}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
TENZZA_JCODEC_DEV inline void BloomBlockInsertDevice(uint32_t *bloom_words, uint64_t num_blocks,
                                                   uint64_t hash64) {
    if (!bloom_words || num_blocks == 0ULL) {
        return;
    }
    const uint64_t blk = BloomBlockIndex(hash64, num_blocks);
    uint32_t *base = bloom_words + blk * kBloomBlockWords;
    const uint64_t h2 = SplitMix64(hash64 ^ 0xA24BAED4963EE407ULL);
    const uint32_t b0 = static_cast<uint32_t>(hash64 & 511u);
    const uint32_t b1 = static_cast<uint32_t>((hash64 >> 16u) & 511u);
    const uint32_t b2 = static_cast<uint32_t>(h2 & 511u);
    const uint32_t b3 = static_cast<uint32_t>((h2 >> 16u) & 511u);
    atomicOr(&base[b0 >> 5u], 1u << (b0 & 31u));
    atomicOr(&base[b1 >> 5u], 1u << (b1 & 31u));
    atomicOr(&base[b2 >> 5u], 1u << (b2 & 31u));
    atomicOr(&base[b3 >> 5u], 1u << (b3 & 31u));
}
#endif

} // namespace tenzza::join::codec
