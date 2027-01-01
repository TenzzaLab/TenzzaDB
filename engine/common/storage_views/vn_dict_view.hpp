// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic VarcharNative POD descriptors, segment predicates, bitpack/validity/
// backwards-pool readers, host dictionary eligibility analyzer, and zero-overhead VNativeDictSegView.
// Depends ONLY on tenzza_storage_api.h + common/port/gpu_qualifiers.hpp +
// common/storage_views/fsst_decode_core.hpp (zero CUDA/HIP/Metal runtime headers, zero upward deps).
#pragma once

#include "tenzza_storage_api.h"
#include "common/port/gpu_qualifiers.hpp"
#include "common/storage_views/fsst_decode_core.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace tenzza::common::storage_views {

// ============================================================================
// 1. Canonical VarcharNative POD Descriptors & Row Span
// ============================================================================

struct VarcharNativeSegDesc {
    uint64_t row_start = 0;
    uint32_t row_count = 0;
    int32_t encoding = TENZZA_VNATIVE_SEG_LOCAL_DICT;
    uint8_t bit_width = 0;
    uint8_t has_symtable = 0;
    uint8_t seg_has_null = 0;
    uint8_t valid_kind = TENZZA_VALID_ALL_VALID;
    uint32_t num_entries = 0;
    uint32_t empty_code = 0xFFFFFFFFu;
    uint32_t fsst_seg_id = 0xFFFFFFFFu;
    uint8_t is_sorted_lex = 0;
    uint8_t _pad0[3] = {0, 0, 0};
    uint64_t packed_off = 0;
    uint32_t packed_bytes = 0;
    uint32_t _pad1 = 0;
    uint64_t idx_off = 0;      // element offset in d_idx (uint32_t)
    uint32_t idx_count = 0;
    uint32_t _pad2 = 0;
    uint64_t bytes_off = 0;    // byte offset in d_bytes (backwards for LOCAL_DICT/FSST/UNCOMP, forward for FLAT)
    uint32_t bytes_len = 0;
    uint32_t _pad3 = 0;
    uint64_t weights_off = 0;  // element offset in d_local_weights (uint32_t[num_entries])
    uint64_t fsst_row_off = 0; // element offset in d_fsst_coffs / d_fsst_clens
    uint64_t valid_off = 0;    // byte offset in d_valid_bits (8B aligned)
    uint32_t valid_bytes = 0;
    uint32_t _pad4 = 0;
};


// Pure host/device column metadata POD (backend-specific GPU destructors derive from this).
struct GpuVarcharNativeCompCol {
    uint64_t total_rows = 0;
    uint64_t empty_rows = 0;
    uint64_t null_rows = 0;
    bool has_null = false;
    bool all_segs_sorted_lex = false;

    uint32_t num_segs = 0;
    uint32_t num_fsst_segs = 0;
    uint64_t total_local_entries = 0;
    uint64_t total_fsst_rows = 0;

    VarcharNativeSegDesc *d_segs = nullptr;
    uint8_t *d_packed = nullptr;
    size_t packed_bytes = 0;
    uint32_t *d_idx = nullptr;
    size_t idx_count = 0;
    uint8_t *d_bytes = nullptr;
    size_t bytes_len = 0;
    uint32_t *d_local_weights = nullptr;
    size_t local_weights_bytes = 0;
    uint32_t *d_fsst_coffs = nullptr;
    uint32_t *d_fsst_clens = nullptr;
    uint64_t *d_fsst_syms = nullptr;     // [num_fsst_segs * 256]
    uint8_t *d_fsst_slens = nullptr;     // [num_fsst_segs * 256]
    uint8_t *d_fsst_utf8_lens = nullptr; // [num_fsst_segs * 256]
    uint64_t *d_fsst_has_nl = nullptr;   // [num_fsst_segs * 4]
    uint64_t *d_valid_bits = nullptr;
    size_t valid_bytes = 0;

    std::vector<VarcharNativeSegDesc> h_segs;
    size_t vram_bytes = 0;
};

struct VNativeColView {
    const VarcharNativeSegDesc *d_segs = nullptr;
    const uint8_t *d_packed = nullptr;
    const uint32_t *d_idx = nullptr;
    const uint8_t *d_bytes = nullptr;
    const uint32_t *d_fsst_coffs = nullptr;
    const uint32_t *d_fsst_clens = nullptr;
    const uint64_t *d_fsst_syms = nullptr;
    const uint8_t *d_fsst_slens = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    const uint32_t *d_local_weights = nullptr;
    uint32_t num_segs = 0u;
    uint8_t all_segs_sorted_lex = 0u;
    uint8_t _pad[3] = {0u, 0u, 0u};
};

inline VNativeColView MakeVNativeColView(const GpuVarcharNativeCompCol &col) {
    VNativeColView v{};
    v.d_segs = col.d_segs;
    v.d_packed = col.d_packed;
    v.d_idx = col.d_idx;
    v.d_bytes = col.d_bytes;
    v.d_fsst_coffs = col.d_fsst_coffs;
    v.d_fsst_clens = col.d_fsst_clens;
    v.d_fsst_syms = col.d_fsst_syms;
    v.d_fsst_slens = col.d_fsst_slens;
    v.d_valid_bits = col.d_valid_bits;
    v.d_local_weights = col.d_local_weights;
    v.num_segs = col.num_segs;
    v.all_segs_sorted_lex = col.all_segs_sorted_lex ? 1u : 0u;
    return v;
}

struct VarcharNativeRowSpan {
    const uint8_t *ptr; // raw flat bytes (is_fsst == 0) or FSST compressed bytes (is_fsst == 1)
    uint32_t len;       // raw byte length (is_fsst == 0) or compressed length (is_fsst == 1)
    uint8_t is_null;    // 1 if SQL NULL, 0 otherwise
    uint8_t is_fsst;    // 1 if FSST compressed payload, 0 if uncompressed bytes
    uint16_t _pad;

    // Seamless layout-identical interoperability with legacy tenzza::tl::VarcharNativeRowSpan.
    template <typename OtherSpan,
              std::enable_if_t<!std::is_same_v<OtherSpan, VarcharNativeRowSpan>, int> = 0,
              typename = decltype(
                  static_cast<const uint8_t *>(static_cast<const OtherSpan *>(nullptr)->ptr),
                  static_cast<uint32_t>(static_cast<const OtherSpan *>(nullptr)->len),
                  static_cast<uint8_t>(static_cast<const OtherSpan *>(nullptr)->is_null),
                  static_cast<uint8_t>(static_cast<const OtherSpan *>(nullptr)->is_fsst),
                  static_cast<uint16_t>(static_cast<const OtherSpan *>(nullptr)->_pad))>
    TENZZA_HD TENZZA_FORCEINLINE operator OtherSpan() const {
        OtherSpan o{};
        o.ptr = ptr;
        o.len = len;
        o.is_null = is_null;
        o.is_fsst = is_fsst;
        o._pad = _pad;
        return o;
    }
};
static_assert(std::is_trivially_copyable_v<VarcharNativeRowSpan>,
              "VarcharNativeRowSpan must remain trivially copyable");

// ============================================================================
// 2. Pure Bitpack, Validity & Backwards-Pool Readers
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE uint32_t ReadVNativeU32Unaligned(const uint8_t *p) {
    uint32_t w = 0u;
    std::memcpy(&w, p, 4u);
    return w;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t UnpackBitpackedU32(const uint8_t *packed,
                                                         uint32_t row_in_seg, uint8_t bit_width) {
    if (bit_width == 0u) return 0u;
    const uint32_t w = static_cast<uint32_t>(bit_width);
    if (w >= 32u) {
        return ReadVNativeU32Unaligned(packed + static_cast<uint64_t>(row_in_seg) * 4ULL);
    }
    const uint64_t bit_pos = static_cast<uint64_t>(row_in_seg) * static_cast<uint64_t>(w);
    const uint64_t word_idx = bit_pos >> 5u;
    const uint32_t bit_in_word = static_cast<uint32_t>(bit_pos & 31ULL);
    const uint32_t w0 = ReadVNativeU32Unaligned(packed + (word_idx << 2u));
    const uint32_t mask = (1u << w) - 1u;
    if (bit_in_word + w <= 32u) {
        return (w0 >> bit_in_word) & mask;
    }
    const uint32_t w1 = ReadVNativeU32Unaligned(packed + ((word_idx + 1ULL) << 2u));
    return ((w0 >> bit_in_word) | (w1 << (32u - bit_in_word))) & mask;
}

TENZZA_HD TENZZA_FORCEINLINE bool ValidityBitIsValid(uint8_t valid_kind,
                                                     const uint64_t *valid_words,
                                                     uint32_t row_in_seg) {
    if (valid_kind == TENZZA_VALID_ALL_VALID) return true;
    if (valid_kind == TENZZA_VALID_ALL_NULL) return false;
    if (!valid_words) return true;
    const uint64_t word = valid_words[row_in_seg >> 6u];
    return ((word >> (row_in_seg & 63u)) & 1ULL) != 0ULL;
}

TENZZA_HD TENZZA_FORCEINLINE VarcharNativeRowSpan VarcharNativeReadLocalDictEntry(
    uint32_t entry_code, uint32_t num_entries, uint32_t empty_code, uint32_t bytes_len,
    const uint32_t *idx_buf, const uint8_t *seg_bytes) {
    VarcharNativeRowSpan out{};
    if (entry_code == 0u || entry_code >= num_entries) {
        out.is_null = 1u;
        return out;
    }
    if (entry_code == empty_code) {
        return out;
    }
    if (!idx_buf) {
        out.is_null = 1u;
        return out;
    }
    const uint32_t end_off = idx_buf[entry_code];
    const uint32_t prev_off = idx_buf[entry_code - 1u];
    const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
    out.len = len;
    out.ptr = (len > 0u && seg_bytes != nullptr && end_off <= bytes_len)
                  ? (seg_bytes + (bytes_len - end_off))
                  : nullptr;
    return out;
}

TENZZA_HD TENZZA_FORCEINLINE VarcharNativeRowSpan VarcharNativeReadBackwards(
    int32_t encoding, uint8_t bit_width, uint8_t has_symtable, uint8_t valid_kind,
    uint32_t num_entries, uint32_t empty_code, uint32_t bytes_len, const uint8_t *packed,
    const uint32_t *idx_buf, const uint8_t *seg_bytes, const uint32_t *fsst_coffs,
    const uint32_t *fsst_clens, const uint64_t *valid_words, uint32_t row_in_seg) {
    VarcharNativeRowSpan out{};
    if (!ValidityBitIsValid(valid_kind, valid_words, row_in_seg)) {
        out.is_null = 1u;
        return out;
    }
    if (encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT || encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
        const uint32_t code = UnpackBitpackedU32(packed, row_in_seg, bit_width);
        VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
            code, num_entries, empty_code, bytes_len, idx_buf, seg_bytes);
        if (encoding == TENZZA_VNATIVE_SEG_DICT_FSST && sp.is_null == 0u && sp.len > 0u &&
            has_symtable != 0u) {
            sp.is_fsst = 1u;
        }
        return sp;
    }
    if (encoding == TENZZA_VNATIVE_SEG_FSST) {
        if (!has_symtable || !fsst_coffs || !fsst_clens) return out;
        const uint32_t clen = fsst_clens[row_in_seg];
        if (clen == 0u) return out;
        const uint32_t coff = fsst_coffs[row_in_seg];
        out.ptr = seg_bytes + coff;
        out.len = clen;
        out.is_fsst = 1u;
        return out;
    }
    if (encoding == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
        const uint32_t end_off = idx_buf[row_in_seg];
        const uint32_t prev_off = (row_in_seg > 0u) ? idx_buf[row_in_seg - 1u] : 0u;
        const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
        out.len = len;
        out.ptr = (len > 0u && end_off <= bytes_len) ? (seg_bytes + (bytes_len - end_off)) : nullptr;
        return out;
    }
    const uint32_t b0 = idx_buf[row_in_seg];
    const uint32_t b1 = idx_buf[row_in_seg + 1u];
    const uint32_t len = (b1 >= b0) ? (b1 - b0) : 0u;
    out.len = len;
    out.ptr = (len > 0u && b1 <= bytes_len) ? (seg_bytes + b0) : nullptr;
    return out;
}

// ============================================================================
// 3. Host & Device VarcharNative Segment Encoding Predicates
// ============================================================================

inline namespace vn_dict_api {

using VNativeSegDesc = ::tenzza::common::storage_views::VarcharNativeSegDesc;
using ::tenzza::common::storage_views::FsstDecompressBounded;

TENZZA_HD TENZZA_FORCEINLINE bool IsValidSegKind(int32_t enc) {
    return enc >= TENZZA_VNATIVE_SEG_LOCAL_DICT && enc <= TENZZA_VNATIVE_SEG_DICT_FSST;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsValidSegKind(const VNativeSegDesc &s) {
    return IsValidSegKind(s.encoding);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsLocalDictSeg(int32_t enc) {
    return enc == TENZZA_VNATIVE_SEG_LOCAL_DICT;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsLocalDictSeg(const VNativeSegDesc &s) {
    return IsLocalDictSeg(s.encoding);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsSortedLexDictSeg(const VNativeSegDesc &s) {
    return IsLocalDictSeg(s.encoding) && s.is_sorted_lex != 0u && s.has_symtable == 0u &&
           s.num_entries > 0u;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsDictFsstSeg(int32_t enc) {
    return enc == TENZZA_VNATIVE_SEG_DICT_FSST;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsDictFsstSeg(const VNativeSegDesc &s) {
    return IsDictFsstSeg(s.encoding);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsDictSeg(int32_t enc) {
    return enc == TENZZA_VNATIVE_SEG_LOCAL_DICT || enc == TENZZA_VNATIVE_SEG_DICT_FSST;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsDictSeg(const VNativeSegDesc &s) {
    return IsDictSeg(s.encoding);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsFsstFlatSeg(int32_t enc) {
    return enc == TENZZA_VNATIVE_SEG_FSST;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsFsstFlatSeg(const VNativeSegDesc &s) {
    return IsFsstFlatSeg(s.encoding);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsFsstEncodedSeg(int32_t enc) {
    return enc == TENZZA_VNATIVE_SEG_FSST || enc == TENZZA_VNATIVE_SEG_DICT_FSST;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsFsstEncodedSeg(const VNativeSegDesc &s) {
    return IsFsstEncodedSeg(s.encoding);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsUncompInblockSeg(int32_t enc) {
    return enc == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsUncompInblockSeg(const VNativeSegDesc &s) {
    return IsUncompInblockSeg(s.encoding);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsFallbackFlatSeg(int32_t enc) {
    return enc == TENZZA_VNATIVE_SEG_FALLBACK_FLAT;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsFallbackFlatSeg(const VNativeSegDesc &s) {
    return IsFallbackFlatSeg(s.encoding);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsFlatSeg(int32_t enc) {
    return enc == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK ||
           enc == TENZZA_VNATIVE_SEG_FALLBACK_FLAT;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsFlatSeg(const VNativeSegDesc &s) {
    return IsFlatSeg(s.encoding);
}

TENZZA_HD TENZZA_FORCEINLINE bool HasFsstSymtable(const VNativeSegDesc &s) {
    return IsFsstEncodedSeg(s) && s.has_symtable != 0u && s.fsst_seg_id != 0xFFFFFFFFu;
}
TENZZA_HD TENZZA_FORCEINLINE bool HasFsstSymtable(const VNativeSegDesc &s, const uint64_t *d_syms,
                                                  const uint8_t *d_slens) {
    return HasFsstSymtable(s) && d_syms != nullptr && d_slens != nullptr;
}
TENZZA_HD TENZZA_FORCEINLINE bool HasDictFsstSymtable(const VNativeSegDesc &s) {
    return IsDictFsstSeg(s) && s.has_symtable != 0u && s.fsst_seg_id != 0xFFFFFFFFu;
}
TENZZA_HD TENZZA_FORCEINLINE bool HasDictFsstSymtable(const VNativeSegDesc &s,
                                                      const uint64_t *d_syms,
                                                      const uint8_t *d_slens) {
    return HasDictFsstSymtable(s) && d_syms != nullptr && d_slens != nullptr;
}
TENZZA_HD TENZZA_FORCEINLINE bool HasDictFsstSlenTable(const VNativeSegDesc &s,
                                                       const uint8_t *d_slens) {
    return HasDictFsstSymtable(s) && d_slens != nullptr;
}
TENZZA_HD TENZZA_FORCEINLINE bool IsDecodableDictSeg(const VNativeSegDesc &s,
                                                     const uint64_t *d_syms,
                                                     const uint8_t *d_slens,
                                                     bool allow_df = true) {
    return IsLocalDictSeg(s) ||
           (allow_df && IsDictFsstSeg(s) &&
            (s.has_symtable == 0u || HasDictFsstSymtable(s, d_syms, d_slens)));
}
TENZZA_HD TENZZA_FORCEINLINE bool IsStrictDictSeg(const VNativeSegDesc &s, const uint64_t *d_syms,
                                                  const uint8_t *d_slens, bool allow_df = true) {
    return IsLocalDictSeg(s) || (allow_df && HasDictFsstSymtable(s, d_syms, d_slens));
}

TENZZA_HD TENZZA_FORCEINLINE bool IsSingleSegDictFsst(uint32_t num_segs, const VNativeSegDesc &s) {
    return num_segs == 1u && IsDictFsstSeg(s);
}
inline bool IsSingleSegDictFsst(const GpuVarcharNativeCompCol &col) {
    return col.num_segs == 1u && col.h_segs.size() >= 1u && IsDictFsstSeg(col.h_segs[0]);
}
inline bool IsSingleSegDictFsst(const GpuVarcharNativeCompCol *vn) {
    return vn != nullptr && IsSingleSegDictFsst(*vn);
}
TENZZA_HD TENZZA_FORCEINLINE bool IsSingleSegDictFsst(const VNativeColView &vn) {
    return vn.num_segs == 1u && vn.d_segs != nullptr && IsDictFsstSeg(vn.d_segs[0]);
}

// ============================================================================
// 4. Host Dictionary Eligibility & Mixed-Column Segment Summary
// ============================================================================

struct VNativeDictEligibility {
    bool eligible = false;
    bool all_segs_dict = true;
    bool has_any_local_dict = false;
    bool has_plain_local_dict = false;
    bool has_any_dict_fsst = false;
    bool is_single_seg_dict_fsst = false;
    bool weights_dense = true;
    bool has_all_null_local_dict = false;
    bool dict_fsst_lut_ok = false;
    uint32_t dict_seg_count = 0u;
    uint64_t total_dict_entries = 0ULL;
    uint64_t non_dict_rows = 0ULL;
    uint64_t extra_all_null_rows = 0ULL;
    uint64_t plain_local_dict_bytes = 0ULL;
};

inline VNativeDictEligibility CheckVNativeDictEligibility(const GpuVarcharNativeCompCol &col,
                                                          bool allow_dict_fsst = true) {
    VNativeDictEligibility out{};
    if (col.h_segs.size() < col.num_segs) {
        out.all_segs_dict = false;
        out.weights_dense = false;
        return out;
    }
    out.is_single_seg_dict_fsst = IsSingleSegDictFsst(col);
    bool segs_ok = true;
    bool dict_fsst_ok = (col.total_local_entries > 0ULL);
    uint64_t expected_w_off = 0ULL;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (IsDictSeg(seg)) {
            out.has_any_local_dict = true;
            ++out.dict_seg_count;
            const uint64_t nent = static_cast<uint64_t>(seg.num_entries);
            out.total_dict_entries += nent;
            const bool bounds_ok = (nent <= col.total_local_entries) &&
                                   (seg.weights_off <= col.total_local_entries - nent);
            if (!bounds_ok) segs_ok = false;
            if (IsLocalDictSeg(seg)) {
                out.has_plain_local_dict = true;
                if (seg.num_entries > 1u) {
                    out.plain_local_dict_bytes += static_cast<uint64_t>(seg.bytes_len);
                }
            } else {
                out.has_any_dict_fsst = true;
                const bool sym_ok =
                    allow_dict_fsst && HasDictFsstSymtable(seg, col.d_fsst_syms, col.d_fsst_slens);
                if (!sym_ok) segs_ok = false;
                if (!sym_ok || !bounds_ok) dict_fsst_ok = false;
            }
            if (seg.valid_kind == TENZZA_VALID_ALL_NULL) out.has_all_null_local_dict = true;
            if (seg.weights_off != expected_w_off) out.weights_dense = false;
            expected_w_off = seg.weights_off + nent;
        } else {
            out.all_segs_dict = false;
            out.non_dict_rows += static_cast<uint64_t>(seg.row_count);
            if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
                out.extra_all_null_rows += static_cast<uint64_t>(seg.row_count);
            } else {
                segs_ok = false;
            }
        }
    }
    if (expected_w_off != col.total_local_entries) out.weights_dense = false;
    out.dict_fsst_lut_ok = dict_fsst_ok;
    out.eligible =
        segs_ok && !(out.has_any_local_dict && col.total_local_entries > 0ULL && !col.d_local_weights);
    return out;
}

// ============================================================================
// 5. Zero-Overhead POD Dictionary Segment View (VNativeDictSegView / VNativeDictView)
// ============================================================================

struct VNativeDictSegView {
    const uint8_t *packed;
    const uint32_t *idx_buf;
    const uint8_t *seg_bytes;
    const uint32_t *weights;
    const uint64_t *valid_words;
    const uint64_t *fsst_syms;
    const uint8_t *fsst_slens;
    uint32_t num_entries, empty_code, bytes_len, fsst_seg_id;
    uint8_t bit_width, valid_kind, is_dict_fsst, _pad;

    TENZZA_HD TENZZA_FORCEINLINE static VNativeDictSegView FromSeg(
        const VNativeSegDesc &seg, const uint8_t *d_packed, const uint32_t *d_idx,
        const uint8_t *d_bytes, const uint32_t *d_local_weights = nullptr,
        const uint64_t *d_valid_bits = nullptr, const uint64_t *d_fsst_syms = nullptr,
        const uint8_t *d_fsst_slens = nullptr) {
        VNativeDictSegView v{};
        v.packed = d_packed ? (d_packed + seg.packed_off) : nullptr;
        v.idx_buf = d_idx ? (d_idx + seg.idx_off) : nullptr;
        v.seg_bytes = d_bytes ? (d_bytes + seg.bytes_off) : nullptr;
        v.weights = d_local_weights ? (d_local_weights + seg.weights_off) : nullptr;
        v.valid_words = (seg.valid_kind == TENZZA_VALID_BITMASK && d_valid_bits)
                            ? (d_valid_bits + (seg.valid_off >> 3u))
                            : nullptr;
        const bool has_df = HasDictFsstSymtable(seg);
        const uint64_t fbase = has_df ? (static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL) : 0ULL;
        v.fsst_syms = (has_df && d_fsst_syms) ? (d_fsst_syms + fbase) : nullptr;
        v.fsst_slens = (has_df && d_fsst_slens) ? (d_fsst_slens + fbase) : nullptr;
        v.num_entries = seg.num_entries;
        v.empty_code = seg.empty_code;
        v.bytes_len = (v.idx_buf && v.seg_bytes) ? seg.bytes_len : 0u;
        v.fsst_seg_id = seg.fsst_seg_id;
        v.bit_width = seg.bit_width;
        v.valid_kind = seg.valid_kind;
        v.is_dict_fsst = has_df ? 1u : 0u;
        v._pad = 0u;
        return v;
    }

    TENZZA_HD TENZZA_FORCEINLINE static VNativeDictSegView FromColView(
        const VNativeColView &col, const VNativeSegDesc &seg,
        const uint32_t *d_local_weights = nullptr) {
        return FromSeg(seg, col.d_packed, col.d_idx, col.d_bytes, d_local_weights, col.d_valid_bits,
                       col.d_fsst_syms, col.d_fsst_slens);
    }

    TENZZA_HD TENZZA_FORCEINLINE static VarcharNativeRowSpan ReadEntryFromBuffers(
        uint32_t code, uint32_t num_entries, uint32_t empty_code, uint32_t bytes_len,
        const uint32_t *idx_buf, const uint8_t *seg_bytes, bool is_dict_fsst = false,
        uint8_t valid_kind = TENZZA_VALID_ALL_VALID) {
        VarcharNativeRowSpan out{};
        if (valid_kind == TENZZA_VALID_ALL_NULL || code == 0u || code >= num_entries) {
            out.is_null = 1u;
            return out;
        }
        if (code == empty_code) return out;
        if (!idx_buf) {
            out.is_null = 1u;
            return out;
        }
        const uint32_t end_off = idx_buf[code];
        const uint32_t prev_off = idx_buf[code - 1u];
        const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
        out.len = len;
        if (len > 0u && seg_bytes != nullptr && end_off <= bytes_len) {
            out.ptr = seg_bytes + (bytes_len - end_off);
            out.is_fsst = is_dict_fsst ? 1u : 0u;
        }
        return out;
    }

    TENZZA_HD TENZZA_FORCEINLINE uint32_t ReadCodeUnchecked(uint32_t row_in_seg) const {
        if (bit_width == 8u) return static_cast<uint32_t>(packed[row_in_seg]);
        if (bit_width == 16u) {
            uint16_t u = 0u;
            std::memcpy(&u, packed + (static_cast<uint64_t>(row_in_seg) << 1u), 2u);
            return static_cast<uint32_t>(u);
        }
        return UnpackBitpackedU32(packed, row_in_seg, bit_width);
    }

    TENZZA_HD TENZZA_FORCEINLINE uint32_t ReadCode(uint32_t row_in_seg) const {
        if (!packed || !ValidityBitIsValid(valid_kind, valid_words, row_in_seg)) return 0u;
        const uint32_t c = ReadCodeUnchecked(row_in_seg);
        return (c < num_entries) ? c : 0u;
    }

    TENZZA_HD TENZZA_FORCEINLINE bool ReadCode(uint32_t row_in_seg, uint32_t &code_out) const {
        const uint32_t c = ReadCode(row_in_seg);
        code_out = c;
        return c != 0u;
    }

    TENZZA_HD TENZZA_FORCEINLINE bool IsNullCode(uint32_t code) const {
        return valid_kind == TENZZA_VALID_ALL_NULL || code == 0u || code >= num_entries;
    }
    TENZZA_HD TENZZA_FORCEINLINE bool IsEmptyCode(uint32_t code) const {
        return empty_code != 0xFFFFFFFFu && code == empty_code;
    }
    TENZZA_HD TENZZA_FORCEINLINE bool HasWeights() const { return weights != nullptr; }
    TENZZA_HD TENZZA_FORCEINLINE uint32_t Weight(uint32_t code) const {
        return (weights && code < num_entries) ? weights[code] : 0u;
    }
    TENZZA_HD TENZZA_FORCEINLINE bool IsUnreferenced(uint32_t code) const {
        return weights != nullptr && (code >= num_entries || weights[code] == 0u);
    }
    TENZZA_HD TENZZA_FORCEINLINE bool IsFsst() const { return is_dict_fsst != 0u; }
    TENZZA_HD TENZZA_FORCEINLINE bool HasGlobalFsstTables() const {
        return is_dict_fsst != 0u && fsst_syms != nullptr && fsst_slens != nullptr;
    }
    TENZZA_HD TENZZA_FORCEINLINE bool HasGlobalFsstSlens() const {
        return is_dict_fsst != 0u && fsst_slens != nullptr;
    }
    TENZZA_HD TENZZA_FORCEINLINE const uint64_t *FsstSyms(const FsstSymTablePod *c = nullptr) const {
        return c ? c->sym : fsst_syms;
    }
    TENZZA_HD TENZZA_FORCEINLINE const uint8_t *FsstSlens(const FsstSymTablePod *c = nullptr) const {
        return c ? c->slen : fsst_slens;
    }
    TENZZA_HD TENZZA_FORCEINLINE VarcharNativeRowSpan ReadEntryRaw(uint32_t code) const {
        return ReadEntryFromBuffers(code, num_entries, empty_code, bytes_len, idx_buf, seg_bytes,
                                    is_dict_fsst != 0u, valid_kind);
    }

    template <uint32_t kStackBytes>
    TENZZA_HD TENZZA_FORCEINLINE bool DecodeEntry(uint32_t code, uint8_t *stack_buf,
                                                  const uint8_t *&ptr_out, uint32_t &len_out,
                                                  bool &overflow_out,
                                                  const FsstSymTablePod *cache = nullptr) const {
        static_assert(kStackBytes > 0u, "DecodeEntry requires non-zero stack capacity");
        ptr_out = nullptr;
        len_out = 0u;
        overflow_out = false;
        const auto sp = ReadEntryRaw(code);
        if (sp.is_null != 0u) return false;
        if (sp.is_fsst == 0u || sp.len == 0u || sp.ptr == nullptr) {
            ptr_out = sp.ptr;
            len_out = sp.len;
            return true;
        }
        const uint64_t *sym = FsstSyms(cache);
        const uint8_t *slen = FsstSlens(cache);
        uint32_t dl = 0u;
        if (sym && slen && FsstDecompressBounded(sp.ptr, sp.len, sym, slen, stack_buf, kStackBytes, dl)) {
            ptr_out = stack_buf;
            len_out = dl;
            return true;
        }
        ptr_out = sp.ptr;
        len_out = sp.len;
        overflow_out = true;
        return true;
    }
};

using VNativeDictView = VNativeDictSegView;

} // namespace vn_dict_api

} // namespace tenzza::common::storage_views
