// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic fixed-width compressed column (TENZZA_COL_FIXED_COMP) POD descriptors,
// unaligned/aligned scalar loads, FastPFor bitpacking header & word extractors, and TZDB fixed
// logical-type metadata helpers.
// Excludes backend stream warmup declarations, device-pool hooks, and block-barrier SMEM loaders.
// Portable across pure C++20/C++23 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code.
#pragma once

#include "tenzza_storage_api.h"
#include "common/port/gpu_qualifiers.hpp"

#include <cstdint>
#include <cstring>
#include <limits>

namespace tenzza::common::storage_views::fixed_comp {

inline constexpr uint32_t kBpGroupSize = 2048u;

// Canonical POD descriptor matching TENZZA_COL_FIXED_COMP segment metadata.
struct FixedCompSegDesc {
    uint64_t row_start = 0;
    uint32_t row_count = 0;
    int32_t encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
    uint8_t src_width = 8;
    uint8_t is_signed = 1;
    uint8_t seg_has_null = 0;
    uint8_t valid_kind = TENZZA_VALID_ALL_VALID;
    int64_t const_val = 0;
    int64_t min_val = 0;
    int64_t max_val = 0;
    uint64_t payload_off = 0; // byte offset in payload buffer (256B aligned)
    uint32_t payload_bytes = 0;
    uint32_t aux_off = 0;     // RLE run_lengths offset or BitPacking meta_end_off
    uint32_t entry_count = 0; // RLE entry count or BitPacking group count
    uint32_t rle_prefix_off = 0;
    uint64_t valid_off = 0;   // byte offset in valid_bits (8B aligned)
    uint32_t valid_bytes = 0;
    uint32_t has_minmax = 0;
};

struct BpGroupHeader {
    uint8_t mode = 0u;
    uint8_t bit_width = 0u;
    uint16_t _pad = 0u;
    uint32_t payload_off = 0u;
    uint64_t frame_raw = 0ULL;
    uint64_t const_raw = 0ULL;
    uint64_t delta_raw = 0ULL;
};

struct TzdbDecodedSegMeta {
    uint64_t payload_off;
    uint64_t valid_off;
    uint32_t row_count;
    uint8_t valid_kind;
    uint8_t _pad[3];
};

// ============================================================================
// 1. Unaligned-Safe Readers, Sign/Zero Extension & Validity Check
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE uint16_t ReadUnalignedU16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t ReadUnalignedU32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t ReadUnalignedU64(const uint8_t *p) {
    return static_cast<uint64_t>(ReadUnalignedU32(p)) |
           (static_cast<uint64_t>(ReadUnalignedU32(p + 4u)) << 32u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t ReadUnalignedRawU(const uint8_t *p, uint8_t width) {
    if (width == 1u) return static_cast<uint64_t>(p[0]);
    if (width == 2u) return static_cast<uint64_t>(ReadUnalignedU16(p));
    if (width == 4u) return static_cast<uint64_t>(ReadUnalignedU32(p));
    return ReadUnalignedU64(p);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t ReadAlignedRawU(const uint8_t *p, uint8_t width) {
    if (width == 1u) return static_cast<uint64_t>(p[0]);
    if (width == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<uint64_t>(v);
    }
    if (width == 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<uint64_t>(v);
    }
    uint64_t v = 0ULL;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtendFixedRaw(uint64_t raw, uint8_t width,
                                                    uint8_t is_signed) {
    if (width == 1u) {
        return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw))
                         : static_cast<int64_t>(static_cast<uint8_t>(raw));
    }
    if (width == 2u) {
        return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw))
                         : static_cast<int64_t>(static_cast<uint16_t>(raw));
    }
    if (width == 4u) {
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw))
                         : static_cast<int64_t>(static_cast<uint32_t>(raw));
    }
    return static_cast<int64_t>(raw);
}

template <typename SegDesc = FixedCompSegDesc>
TENZZA_HD TENZZA_FORCEINLINE bool SegRowValid(const SegDesc &seg, const uint64_t *valid_bits,
                                              uint32_t local_row) {
    if (seg.valid_kind == TENZZA_VALID_ALL_VALID) return true;
    if (seg.valid_kind == TENZZA_VALID_ALL_NULL) return false;
    if (!valid_bits) return true;
    const uint64_t *words = valid_bits + (seg.valid_off >> 3u);
    return ((words[local_row >> 6u] >> (local_row & 63u)) & 1ULL) != 0ULL;
}

// ============================================================================
// 2. FastPFor BitPacking Group Header & Word-Level Element Extraction
// ============================================================================

template <typename SegDesc = FixedCompSegDesc>
TENZZA_HD TENZZA_FORCEINLINE BpGroupHeader DecodeBpGroupHeader(const uint8_t *seg_base,
                                                               const SegDesc &seg,
                                                               uint32_t group_idx) {
    BpGroupHeader h{};
    const uint32_t meta_pos = seg.aux_off - (group_idx + 1u) * 4u;
    const uint32_t enc = ReadUnalignedU32(seg_base + meta_pos);
    h.mode = static_cast<uint8_t>(enc >> 24u);
    const uint32_t off = enc & 0x00FFFFFFu;
    const uint8_t *gptr = seg_base + off;
    const uint8_t w = seg.src_width;
    const uint8_t max_bits = static_cast<uint8_t>(w * 8u);

    if (h.mode == TENZZA_BP_CONSTANT) {
        h.const_raw = ReadUnalignedRawU(gptr, w);
        h.payload_off = off + w;
    } else if (h.mode == TENZZA_BP_CONSTANT_DELTA) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        h.const_raw = ReadUnalignedRawU(gptr + w, w);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TENZZA_BP_FOR) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(ReadUnalignedRawU(gptr + w, w));
        if (bw > max_bits) bw = max_bits;
        h.bit_width = static_cast<uint8_t>(bw);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TENZZA_BP_DELTA_FOR) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(ReadUnalignedRawU(gptr + w, w));
        if (bw > max_bits) bw = max_bits;
        h.bit_width = static_cast<uint8_t>(bw);
        h.delta_raw = ReadUnalignedRawU(gptr + 2u * w, w);
        h.payload_off = off + 3u * w;
    } else {
        h.payload_off = off;
    }
    return h;
}

// Extracts element `lane` (0..31) of sub-block `sb` from 4-byte-aligned bitpacked words.
// Exact LSB-first FastPFor bit order across 1B/2B/4B/8B and all bit widths 0..64.
TENZZA_HD TENZZA_FORCEINLINE uint64_t ExtractBpU64FromWords(const uint32_t *bp_words, uint32_t sb,
                                                            uint32_t lane, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint32_t *words = bp_words + static_cast<uint64_t>(sb) * static_cast<uint64_t>(bw);
    const uint32_t bit_pos = lane * bw;
    const uint32_t widx = bit_pos >> 5u;
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(words[widx]) >> shift;
    if (shift + bw > 32u) {
        val |= static_cast<uint64_t>(words[widx + 1u]) << (32u - shift);
    }
    if (shift + bw > 64u) {
        val |= static_cast<uint64_t>(words[widx + 2u]) << (64u - shift);
    }
    if (bw < 64u) {
        val &= (1ULL << bw) - 1ULL;
    }
    return val;
}

// Unaligned byte-stream counterpart for host or register-only sub-block extraction.
TENZZA_HD TENZZA_FORCEINLINE uint64_t ExtractBpU64FromBytes(const uint8_t *src_packed, uint32_t sb,
                                                            uint32_t lane, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint8_t *sub = src_packed + static_cast<uint64_t>(sb) * 4ULL * static_cast<uint64_t>(bw);
    const uint32_t bit_pos = lane * bw;
    const uint32_t widx = bit_pos >> 5u;
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(ReadUnalignedU32(sub + static_cast<uint64_t>(widx) * 4ULL)) >>
                   shift;
    if (shift + bw > 32u) {
        val |= static_cast<uint64_t>(
                   ReadUnalignedU32(sub + static_cast<uint64_t>(widx + 1u) * 4ULL))
               << (32u - shift);
    }
    if (shift + bw > 64u) {
        val |= static_cast<uint64_t>(
                   ReadUnalignedU32(sub + static_cast<uint64_t>(widx + 2u) * 4ULL))
               << (64u - shift);
    }
    if (bw < 64u) {
        val &= (1ULL << bw) - 1ULL;
    }
    return val;
}

// ============================================================================
// 3. TZDB Fixed Logical-Type Resolution & Dense-Flat Segment Validation
// ============================================================================

inline bool ResolveTzdbFixedType(int32_t col_type, uint8_t &src_width_out, bool &is_signed_out,
                                 bool &is_floating_out) {
    is_floating_out = false;
    switch (static_cast<::TzdbLogicalType>(col_type)) {
    case TZDB_TYPE_BOOL:
    case TZDB_TYPE_UINT8:
        src_width_out = 1u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT8:
        src_width_out = 1u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT16:
        src_width_out = 2u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT16:
    case TZDB_TYPE_DECIMAL_16:
        src_width_out = 2u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT32:
        src_width_out = 4u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE:
    case TZDB_TYPE_DECIMAL_32:
        src_width_out = 4u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT64:
        src_width_out = 8u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
    case TZDB_TYPE_DECIMAL_64:
        src_width_out = 8u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_FLOAT:
        src_width_out = 4u;
        is_signed_out = true;
        is_floating_out = true;
        return true;
    case TZDB_TYPE_DOUBLE:
        src_width_out = 8u;
        is_signed_out = true;
        is_floating_out = true;
        return true;
    default:
        return false;
    }
}

template <typename SegDesc = FixedCompSegDesc>
inline bool IsExactDenseFlatSegs(const SegDesc *segs, uint32_t num_segs, uint64_t total_rows,
                                 uint8_t src_width, bool is_signed, bool has_null, bool has_minmax,
                                 int64_t min_val, int64_t max_val, uint8_t dst_w) {
    if (total_rows == 0ULL || num_segs == 0u || segs == nullptr || has_null) {
        return false;
    }
    if (dst_w != src_width) return false;
    if (!is_signed) {
        if (!has_minmax || min_val < 0LL) return false;
        if (dst_w == 1u && max_val > 127LL) return false;
        if (dst_w == 2u && max_val > 32767LL) return false;
        if (dst_w == 4u && max_val > std::numeric_limits<int32_t>::max()) return false;
    }
    for (uint32_t s = 0u; s < num_segs; ++s) {
        const SegDesc &seg = segs[s];
        if (seg.encoding != TENZZA_FIXED_SEG_UNCOMPRESSED ||
            seg.valid_kind != TENZZA_VALID_ALL_VALID || seg.src_width != dst_w ||
            seg.payload_off != seg.row_start * static_cast<uint64_t>(dst_w)) {
            return false;
        }
    }
    return true;
}

} // namespace tenzza::common::storage_views::fixed_comp
