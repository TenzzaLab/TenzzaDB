// SPDX-License-Identifier: Apache-2.0
// Device/host-shared `.tzdb` Sub-Page decoders (12 inner codecs across all 6
// TzdbSubPageLayoutKind layouts), host preprocessing & slot sizing helpers,
// HostIoProxy extended-assembly registration, and DuckDB-exact Top-N sorting.
// Portable across pure C++20 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal.
#pragma once

#include "common/port/gpu_qualifiers.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "common/storage_views/tzdb_format_helpers.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && (defined(__linux__) || defined(__APPLE__))
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#endif

namespace tenzza::pipeline::gpu_sched {

class HostIoProxy;

// ============================================================================
// Shared Assembly Flags, Sentinels & Unified Sub-Page Slot Prefix (32 bytes)
// ============================================================================

inline constexpr uint32_t kAssembledSpMagic = 0x50535A54u;         // "TZSP"
inline constexpr uint32_t kRlePrefixSumMagic = 0x5053554Du;        // "PSUM"
inline constexpr uint32_t kDeltaHasCheckpointsFlag = 0x80000000u;
inline constexpr uint32_t kBsHasCheckpointsFlag = 0x80000000u;

// Extended GpuIoSqEntry::flags bits (bits 0..2 live in ring_protocol.hpp).
inline constexpr uint32_t kSqFlagAssembleExtended = 1u << 3u;
inline constexpr uint32_t kSqFlagCoalesceOuterBlock = 1u << 4u;

// Predicate flags in TenzzaGpuSchedPredSpec::flags.
inline constexpr uint32_t kPredFlagIsFloat = 1u << 0u;
inline constexpr uint32_t kPredFlagIsUnsigned = 1u << 1u;
inline constexpr uint32_t kPredFlagVarcharPrefix8 = 1u << 2u;

inline constexpr uint64_t kUnusedF64Sentinel = 0xFFF8000000000001ULL;
inline constexpr uint32_t kNoE3Idx = 0xFFFFFFFFu;
inline constexpr uint64_t kSlotPadBytes = 16ULL;

struct AssembledSubPageHeader {
    uint32_t magic;        /* kAssembledSpMagic */
    uint32_t header_bytes; /* Codec header/dict bytes starting at offset 32 */
    uint32_t data_offset;  /* Byte offset from slot col_base to sub-page data/planes */
    uint32_t data_bytes;   /* Byte length of sub-page data/planes (or offsets for VARCHAR_RAW_SPLIT) */
    uint32_t valid_offset; /* Byte offset from slot col_base to sub-page validity (0 if none) */
    uint32_t aux_offset;   /* VARCHAR_RAW_SPLIT: offset to string bytes; else 0 */
    uint32_t aux_bytes;    /* VARCHAR_RAW_SPLIT: string bytes length; planar: stride (sp_rows) */
    uint32_t sp_rows;      /* Exact row count in this sub-page */
};
static_assert(sizeof(AssembledSubPageHeader) == 32u, "AssembledSubPageHeader must be 32 bytes");

struct DecodedVarcharSlice {
    const uint8_t *prefix_ptr;
    uint32_t prefix_len;
    const uint8_t *suffix_ptr;
    uint32_t suffix_len;
    uint32_t total_len;
    uint64_t hash64;
    uint64_t prefix8_be;
};

struct CodecDecodeMeta {
    uint32_t row_count;
    uint8_t  inner_codec;
    uint8_t  validity_mode;
    uint8_t  elem_bytes;
    uint8_t  is_signed;
    uint8_t  is_floating;
    uint8_t  layout_kind;
    uint16_t _pad;
};

// Host-side extended chunk assembly metadata registered with HostIoProxy per query session.
struct ProxyChunkAssemblyMeta {
    int32_t  fd = -1;
    uint64_t file_offset = 0ULL;
    uint32_t compressed_bytes = 0u;
    uint32_t uncompressed_bytes = 0u;
    uint32_t row_count = 0u;
    uint8_t  inner_codec = 0u;
    uint8_t  outer_codec = 0u;
    uint8_t  validity_mode = 0u;
    uint8_t  elem_bytes = 0u;
    uint8_t  eff_layout_kind = 0u;
    uint8_t  _pad[3] = {0u, 0u, 0u};
    TzdbRgSubPageEntry subpage_entry{};
};

struct ProxyExtendedMeta {
    uint32_t num_rgs = 0u;
    uint32_t num_filter_cols = 0u;
    uint32_t num_payload_cols = 0u;
    std::vector<ProxyChunkAssemblyMeta> filter_chunks;   // [fc * num_rgs + rg]
    std::vector<ProxyChunkAssemblyMeta> payload_chunks;  // [pc * num_rgs + rg]
    std::vector<uint64_t> filter_col_slot_caps;          // [fc]
    std::vector<uint64_t> payload_col_slot_caps;         // [pc]
    std::vector<uint32_t> sp_to_rg;
    std::vector<uint32_t> sp_to_local;
    std::vector<uint32_t> sp_to_rows;
    std::vector<uint32_t> sp_to_row_start;
};

// Defined in host_io_proxy.hip; safe no-op if never called (Metal uses host decode directly).
void SetProxyExtendedMeta(const HostIoProxy *proxy, ProxyExtendedMeta meta);
void ClearProxyExtendedMeta(const HostIoProxy *proxy);

// ============================================================================
// Portable Endian, Bitpack, Validity & Two-Piece VARCHAR Hash Helpers
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE uint32_t SpAlignUp4(uint32_t v) {
    return (v + 3u) & ~3u;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t SpAlignUp8(uint32_t v) {
    return (v + 7u) & ~7u;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t SpAlignUp4U64(uint64_t v) {
    return (v + 3ULL) & ~3ULL;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t SpAlignUp8U64(uint64_t v) {
    return (v + 7ULL) & ~7ULL;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t SpBitpackBytesU64Wide(uint64_t count, uint32_t bit_width) {
    if (count == 0ULL || bit_width == 0u) return 0ULL;
    if (bit_width <= 32u) return (((count * static_cast<uint64_t>(bit_width)) + 31ULL) / 32ULL) * 4ULL;
    return (((count * static_cast<uint64_t>(bit_width)) + 63ULL) / 64ULL) * 8ULL;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t SpValidBitmaskBytes(uint32_t row_count) {
    return ((row_count + 63u) / 64u) * 8u;
}

TENZZA_HD TENZZA_FORCEINLINE uint16_t SpReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) |
                                 (static_cast<uint32_t>(p[1]) << 8u));
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t SpReadU32Le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t SpReadU64Le(const uint8_t *p) {
    return static_cast<uint64_t>(SpReadU32Le(p)) |
           (static_cast<uint64_t>(SpReadU32Le(p + 4u)) << 32u);
}

inline void SpWriteU32Le(uint8_t *p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void SpWriteU64Le(uint8_t *p, uint64_t v) noexcept {
    SpWriteU32Le(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    SpWriteU32Le(p + 4u, static_cast<uint32_t>(v >> 32u));
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t SpBitpackBytesU32(uint32_t count, uint32_t bit_width) {
    if (count == 0u || bit_width == 0u) return 0u;
    return static_cast<uint32_t>(
        (((static_cast<uint64_t>(count) * static_cast<uint64_t>(bit_width)) + 31ULL) / 32ULL) *
        4ULL);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t SpBitpackBytesU64(uint32_t count, uint32_t bit_width) {
    if (count == 0u || bit_width == 0u) return 0u;
    if (bit_width <= 32u) return SpBitpackBytesU32(count, bit_width);
    return static_cast<uint32_t>(
        (((static_cast<uint64_t>(count) * static_cast<uint64_t>(bit_width)) + 63ULL) / 64ULL) *
        8ULL);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t SpUnpackU32(const uint8_t *packed, uint32_t idx,
                                                  uint32_t bit_width) {
    if (bit_width == 0u) return 0u;
    if (bit_width >= 32u) {
        return SpReadU32Le(packed + static_cast<uint64_t>(idx) * 4ULL);
    }
    const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(bit_width);
    const uint64_t widx = bit_pos >> 5u;
    const uint32_t boff = static_cast<uint32_t>(bit_pos & 31ULL);
    const uint32_t w0 = SpReadU32Le(packed + (widx << 2u));
    const uint32_t mask = (1u << bit_width) - 1u;
    if (boff + bit_width <= 32u) return (w0 >> boff) & mask;
    const uint32_t w1 = SpReadU32Le(packed + ((widx + 1ULL) << 2u));
    return ((w0 >> boff) | (w1 << (32u - boff))) & mask;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t SpUnpackU64(const uint8_t *packed, uint32_t idx,
                                                  uint32_t bit_width) {
    if (bit_width == 0u) return 0ULL;
    if (bit_width <= 32u) return static_cast<uint64_t>(SpUnpackU32(packed, idx, bit_width));
    if (bit_width >= 64u) {
        return SpReadU64Le(packed + static_cast<uint64_t>(idx) * 8ULL);
    }
    const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(bit_width);
    const uint64_t widx = bit_pos >> 6u;
    const uint32_t boff = static_cast<uint32_t>(bit_pos & 63ULL);
    const uint64_t w0 = SpReadU64Le(packed + (widx << 3u));
    const uint64_t mask = (1ULL << bit_width) - 1ULL;
    if (boff + bit_width <= 64u) return (w0 >> boff) & mask;
    const uint64_t w1 = SpReadU64Le(packed + ((widx + 1ULL) << 3u));
    return ((w0 >> boff) | (w1 << (64u - boff))) & mask;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t SpLoadElemU64(const uint8_t *p, uint8_t elem_bytes) {
    if (elem_bytes == 1u) return static_cast<uint64_t>(p[0]);
    if (elem_bytes == 2u) return static_cast<uint64_t>(SpReadU16Le(p));
    if (elem_bytes == 4u) return static_cast<uint64_t>(SpReadU32Le(p));
    return SpReadU64Le(p);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t SpNarrowSignExtend(uint64_t raw, uint8_t elem_bytes,
                                                        uint8_t is_signed) {
    if (elem_bytes == 1u) {
        return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw & 0xFFULL))
                         : static_cast<int64_t>(raw & 0xFFULL);
    }
    if (elem_bytes == 2u) {
        return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw & 0xFFFFULL))
                         : static_cast<int64_t>(raw & 0xFFFFULL);
    }
    if (elem_bytes == 4u) {
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw & 0xFFFFFFFFULL))
                         : static_cast<int64_t>(raw & 0xFFFFFFFFULL);
    }
    return static_cast<int64_t>(raw);
}

TENZZA_HD TENZZA_FORCEINLINE bool SpCheckValidBit(const uint8_t *valid_ptr, uint32_t row) {
    if (valid_ptr == nullptr) return true;
    const uint64_t word = SpReadU64Le(valid_ptr + (static_cast<uint64_t>(row >> 6u) * 8ULL));
    return ((word >> (row & 63u)) & 1ULL) != 0ULL;
}

TENZZA_HD TENZZA_FORCEINLINE uint8_t SpSliceByteAt(const uint8_t *p0, uint32_t n0,
                                                   const uint8_t *p1, uint32_t idx) {
    return (idx < n0) ? p0[idx] : p1[idx - n0];
}

// Bit-exact match with tzdb_hash_bytes64(concat(p0[0..n0), p1[0..n1)), n0 + n1).
TENZZA_HD TENZZA_FORCEINLINE uint64_t SpHashTwoPieceBytes64(const uint8_t *p0, uint32_t n0,
                                                            const uint8_t *p1, uint32_t n1) {
    const uint32_t total = n0 + n1;
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(total) * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = 0u;
    if (n1 == 0u) {
        while (pos + 8u <= n0) {
            const uint64_t w = SpReadU64Le(p0 + pos);
            h ^= w;
            h *= 0x9E3779B185EBCA87ULL;
            h ^= h >> 31u;
            pos += 8u;
        }
        uint64_t tail = 0ULL;
        for (uint32_t shift = 0u; pos < n0; ++pos, shift += 8u) {
            tail |= static_cast<uint64_t>(p0[pos]) << shift;
        }
        h ^= tail;
    } else {
        while (pos + 8u <= total) {
            uint64_t w = 0ULL;
            if (pos + 8u <= n0) {
                w = SpReadU64Le(p0 + pos);
            } else if (pos >= n0) {
                w = SpReadU64Le(p1 + (pos - n0));
            } else {
                for (uint32_t b = 0u; b < 8u; ++b) {
                    w |= static_cast<uint64_t>(SpSliceByteAt(p0, n0, p1, pos + b)) << (b * 8u);
                }
            }
            h ^= w;
            h *= 0x9E3779B185EBCA87ULL;
            h ^= h >> 31u;
            pos += 8u;
        }
        uint64_t tail = 0ULL;
        for (uint32_t shift = 0u; pos < total; ++pos, shift += 8u) {
            tail |= static_cast<uint64_t>(SpSliceByteAt(p0, n0, p1, pos)) << shift;
        }
        h ^= tail;
    }
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t SpPrefix8TwoPieceBe(const uint8_t *p0, uint32_t n0,
                                                          const uint8_t *p1, uint32_t n1) {
    const uint32_t total = n0 + n1;
    const uint32_t n = (total < 8u) ? total : 8u;
    uint64_t out = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        out |= static_cast<uint64_t>(SpSliceByteAt(p0, n0, p1, i)) << (56u - (i * 8u));
    }
    return out;
}

TENZZA_HD TENZZA_FORCEINLINE bool VarcharSliceEq(const DecodedVarcharSlice &a,
                                                 const DecodedVarcharSlice &b) {
    if (a.total_len != b.total_len) return false;
    for (uint32_t i = 0u; i < a.total_len; ++i) {
        const uint8_t ca = SpSliceByteAt(a.prefix_ptr, a.prefix_len, a.suffix_ptr, i);
        const uint8_t cb = SpSliceByteAt(b.prefix_ptr, b.prefix_len, b.suffix_ptr, i);
        if (ca != cb) return false;
    }
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE int VarcharSliceCmp(const DecodedVarcharSlice &a,
                                                 const DecodedVarcharSlice &b) {
    const uint32_t n = (a.total_len < b.total_len) ? a.total_len : b.total_len;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint8_t ca = SpSliceByteAt(a.prefix_ptr, a.prefix_len, a.suffix_ptr, i);
        const uint8_t cb = SpSliceByteAt(b.prefix_ptr, b.prefix_len, b.suffix_ptr, i);
        if (ca != cb) return (ca < cb) ? -1 : 1;
    }
    if (a.total_len != b.total_len) return (a.total_len < b.total_len) ? -1 : 1;
    return 0;
}

TENZZA_HD TENZZA_FORCEINLINE bool VarcharSliceEqBytes(const DecodedVarcharSlice &a,
                                                      const uint8_t *b, uint32_t blen) {
    if (a.total_len != blen) return false;
    for (uint32_t i = 0u; i < blen; ++i) {
        if (SpSliceByteAt(a.prefix_ptr, a.prefix_len, a.suffix_ptr, i) != b[i]) return false;
    }
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool IsVarcharInnerCodec(uint8_t inner_codec) {
    return inner_codec == TZDB_INNER_VARCHAR_CONSTANT ||
           inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
           inner_codec == TZDB_INNER_VARCHAR_RAW ||
           inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM;
}

TENZZA_HD TENZZA_FORCEINLINE bool CodecHasTrailingValidityBitmask(
    uint8_t inner_codec, uint8_t validity_mode) noexcept {
    return validity_mode == TZDB_VAL_BITMASK &&
           inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT &&
           inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM;
}

inline bool IsSupportedScanAggInnerCodec(uint8_t inner_codec, uint8_t elem_bytes) noexcept {
    switch (inner_codec) {
        case TZDB_INNER_CONSTANT:
        case TZDB_INNER_RLE:
        case TZDB_INNER_FOR_BP:
        case TZDB_INNER_DELTA_FOR_BP:
        case TZDB_INNER_DICT_BP:
        case TZDB_INNER_RAW_FIXED:
        case TZDB_INNER_BYTE_SPLIT:
        case TZDB_INNER_DICT_BYTE_SPLIT:
            return elem_bytes == 1u || elem_bytes == 2u || elem_bytes == 4u || elem_bytes == 8u;
        case TZDB_INNER_ALP:
            return elem_bytes == 4u || elem_bytes == 8u;
        case TZDB_INNER_VARCHAR_CONSTANT:
        case TZDB_INNER_VARCHAR_SORTED_FC_DICT:
        case TZDB_INNER_VARCHAR_RAW:
        case TZDB_INNER_VARCHAR_DICT_SUBSTREAM:
            return true;
        default:
            return false;
    }
}

inline bool IsSupportedScanAggOuterCodec(uint8_t outer_codec) noexcept {
    return outer_codec == TENZZA_CODEC_NONE ||
           outer_codec == TENZZA_CODEC_SNAPPY ||
           outer_codec == TENZZA_CODEC_LZ4_RAW ||
           outer_codec == TENZZA_CODEC_ZSTD ||
           outer_codec == TENZZA_CODEC_RANS_32 ||
           outer_codec == TENZZA_CODEC_LZ4_RANS;
}

inline bool IsSupportedScanAggChunk(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (m.validity_mode == TZDB_VAL_ALL_NULL) return true;
    return IsSupportedScanAggOuterCodec(m.outer_codec) &&
           IsSupportedScanAggInnerCodec(m.inner_codec, m.elem_bytes);
}

// ============================================================================
// Device & Host Shared Decoders: All 8 Fixed + All 4 VARCHAR Inner Codecs
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE bool DecodeFcDictEntry(
    const uint8_t *ro_bytes, const uint8_t *fc_stream, uint32_t fc_stream_bytes,
    uint32_t dict_entries, uint32_t restart_interval, uint32_t target_code,
    uint8_t prefix_buf[256], DecodedVarcharSlice &out) {
    if (target_code == 0u || target_code >= dict_entries || restart_interval == 0u) {
        return false;
    }
    const uint32_t g = target_code / restart_interval;
    const uint32_t e_begin = g * restart_interval;
    uint32_t fpos = SpReadU32Le(ro_bytes + static_cast<uint64_t>(g) * 4ULL);
    if (fpos > fc_stream_bytes) return false;

    uint32_t prev_prefix_len = 0u;
    for (uint32_t e = e_begin; e <= target_code; ++e) {
        if (fpos + 2u > fc_stream_bytes) return false;
        const uint32_t lcp = static_cast<uint32_t>(fc_stream[fpos++]);
        uint32_t suf_len = static_cast<uint32_t>(fc_stream[fpos++]);
        if (suf_len == 255u) {
            if (fpos + 4u > fc_stream_bytes) return false;
            suf_len = SpReadU32Le(fc_stream + fpos);
            fpos += 4u;
        }
        if (lcp > prev_prefix_len || suf_len > fc_stream_bytes - fpos) return false;
        if (e == target_code) {
            out.prefix_ptr = prefix_buf;
            out.prefix_len = lcp;
            out.suffix_ptr = fc_stream + fpos;
            out.suffix_len = suf_len;
            out.total_len = lcp + suf_len;
            out.hash64 = SpHashTwoPieceBytes64(prefix_buf, lcp, fc_stream + fpos, suf_len);
            out.prefix8_be = SpPrefix8TwoPieceBe(prefix_buf, lcp, fc_stream + fpos, suf_len);
            return true;
        }
        const uint32_t room = (lcp < 255u) ? (255u - lcp) : 0u;
        const uint32_t copy_n = (suf_len < room) ? suf_len : room;
        for (uint32_t k = 0u; k < copy_n; ++k) {
            prefix_buf[lcp + k] = fc_stream[fpos + k];
        }
        prev_prefix_len = lcp + copy_n;
        fpos += suf_len;
    }
    return false;
}

TENZZA_HD TENZZA_FORCEINLINE bool DecodeVarcharSlotRow(
    const uint8_t *col_base, const CodecDecodeMeta &meta,
    uint32_t row_in_rg, uint32_t row_in_sp,
    uint8_t prefix_buf[256], DecodedVarcharSlice &out) {
    if (meta.validity_mode == TZDB_VAL_ALL_NULL || col_base == nullptr) return false;

    const bool is_assembled =
        (meta.layout_kind != TZDB_SP_LAYOUT_WHOLE_RG) &&
        (SpReadU32Le(col_base) == kAssembledSpMagic);

    switch (meta.inner_codec) {
        case TZDB_INNER_VARCHAR_CONSTANT: {
            const uint32_t str_len = SpReadU32Le(col_base + 4u);
            if (meta.validity_mode == TZDB_VAL_BITMASK) {
                const uint32_t val_off = SpAlignUp8(16u + str_len);
                if (!SpCheckValidBit(col_base + val_off, row_in_rg)) return false;
            }
            const uint8_t *sp = col_base + 16u;
            out.prefix_ptr = sp;
            out.prefix_len = str_len;
            out.suffix_ptr = nullptr;
            out.suffix_len = 0u;
            out.total_len = str_len;
            out.hash64 = SpHashTwoPieceBytes64(sp, str_len, nullptr, 0u);
            out.prefix8_be = SpPrefix8TwoPieceBe(sp, str_len, nullptr, 0u);
            return true;
        }
        case TZDB_INNER_VARCHAR_RAW: {
            const uint8_t *offs_p = nullptr;
            const uint8_t *bytes_p = nullptr;
            const uint8_t *val_p = nullptr;
            uint32_t idx = row_in_rg;
            uint32_t base_off = 0u;
            uint32_t bytes_avail = 0u;
            if (is_assembled) {
                const uint32_t data_off = SpReadU32Le(col_base + 8u);
                const uint32_t valid_off = SpReadU32Le(col_base + 16u);
                const uint32_t aux_off = SpReadU32Le(col_base + 20u);
                bytes_avail = SpReadU32Le(col_base + 24u);
                offs_p = col_base + data_off;
                bytes_p = col_base + aux_off;
                val_p = (meta.validity_mode == TZDB_VAL_BITMASK && valid_off != 0u)
                            ? (col_base + valid_off)
                            : nullptr;
                idx = row_in_sp;
                base_off = SpReadU32Le(offs_p);
            } else {
                const uint32_t n_rows = SpReadU32Le(col_base);
                const uint32_t total_bytes = SpReadU32Le(col_base + 4u);
                bytes_avail = total_bytes;
                const uint32_t bytes_off = 16u + (n_rows + 1u) * 4u;
                offs_p = col_base + 16u;
                bytes_p = col_base + bytes_off;
                if (meta.validity_mode == TZDB_VAL_BITMASK) {
                    val_p = col_base + SpAlignUp8(bytes_off + total_bytes);
                }
            }
            if (val_p != nullptr && !SpCheckValidBit(val_p, idx)) return false;
            const uint32_t o0 = SpReadU32Le(offs_p + static_cast<uint64_t>(idx) * 4ULL);
            const uint32_t o1 = SpReadU32Le(offs_p + static_cast<uint64_t>(idx + 1u) * 4ULL);
            if (o1 < o0 || o0 < base_off) return false;
            const uint32_t rel0 = o0 - base_off;
            const uint32_t len = o1 - o0;
            if (rel0 > bytes_avail || len > bytes_avail - rel0) return false;
            const uint8_t *sp = bytes_p + rel0;
            out.prefix_ptr = sp;
            out.prefix_len = len;
            out.suffix_ptr = nullptr;
            out.suffix_len = 0u;
            out.total_len = len;
            out.hash64 = SpHashTwoPieceBytes64(sp, len, nullptr, 0u);
            out.prefix8_be = SpPrefix8TwoPieceBe(sp, len, nullptr, 0u);
            return true;
        }
        case TZDB_INNER_VARCHAR_SORTED_FC_DICT: {
            const uint8_t *hdr_p = is_assembled ? (col_base + 32u) : col_base;
            const uint32_t dict_entries = SpReadU32Le(hdr_p + 0u);
            const uint32_t fc_stream_bytes = SpReadU32Le(hdr_p + 16u);
            const uint32_t bit_width = SpReadU32Le(hdr_p + 20u);
            const uint32_t restart_interval = SpReadU32Le(hdr_p + 28u);
            if (dict_entries == 0u || restart_interval == 0u) return false;
            const uint32_t ng = (dict_entries + restart_interval - 1u) / restart_interval;
            const uint32_t off_ro = 32u;
            const uint32_t off_fc = 32u + ng * 8u;
            const uint8_t *packed_codes = nullptr;
            uint32_t idx = row_in_rg;
            if (is_assembled) {
                packed_codes = col_base + SpReadU32Le(col_base + 8u);
                idx = row_in_sp;
            } else {
                packed_codes = hdr_p + off_fc + SpAlignUp4(fc_stream_bytes);
            }
            const uint32_t code = SpUnpackU32(packed_codes, idx, bit_width);
            return DecodeFcDictEntry(hdr_p + off_ro, hdr_p + off_fc, fc_stream_bytes,
                                     dict_entries, restart_interval, code, prefix_buf, out);
        }
        case TZDB_INNER_VARCHAR_DICT_SUBSTREAM: {
            const uint8_t *hdr_p = is_assembled ? (col_base + 32u) : col_base;
            const uint32_t n_rows = SpReadU32Le(hdr_p + 0u);
            const uint32_t dict_entries = SpReadU32Le(hdr_p + 4u);
            const uint32_t total_dict_bytes = SpReadU32Le(hdr_p + 8u);
            const uint32_t code_bytes = SpReadU32Le(hdr_p + 16u);
            const uint32_t ends_bytes = SpReadU32Le(hdr_p + 20u);
            const uint8_t bytes_backwards = hdr_p[25u];
            const uint8_t ends_mode = hdr_p[26u];
            const uint32_t fc_stream_bytes = SpReadU32Le(hdr_p + 28u);
            if (dict_entries == 0u || code_bytes < 1u || code_bytes > 3u) return false;

            const uint32_t ends_padded = SpAlignUp8(ends_bytes);
            const uint8_t *cplanes = nullptr;
            uint32_t stride = n_rows;
            uint32_t idx = row_in_rg;
            if (is_assembled) {
                cplanes = col_base + SpReadU32Le(col_base + 8u);
                stride = SpReadU32Le(col_base + 28u);
                idx = row_in_sp;
            } else {
                const uint32_t mid_padded =
                    (ends_mode == 2u) ? SpAlignUp8(fc_stream_bytes) : SpAlignUp8(total_dict_bytes);
                cplanes = hdr_p + 32u + ends_padded + mid_padded;
            }

            uint32_t code = static_cast<uint32_t>(cplanes[idx]);
            if (code_bytes >= 2u) {
                code |= static_cast<uint32_t>(cplanes[static_cast<uint64_t>(stride) + idx]) << 8u;
            }
            if (code_bytes >= 3u) {
                code |= static_cast<uint32_t>(cplanes[static_cast<uint64_t>(stride) * 2ULL + idx])
                        << 16u;
            }
            if (code == 0u || code >= dict_entries) return false;

            if (ends_mode == 2u) {
                return DecodeFcDictEntry(hdr_p + 32u, hdr_p + 32u + ends_padded, fc_stream_bytes,
                                         dict_entries, TZDB_FC_RESTART_INTERVAL, code, prefix_buf,
                                         out);
            }
            uint32_t e0 = 0u;
            uint32_t e1 = 0u;
            if (ends_mode == 0u) {
                e0 = SpReadU32Le(hdr_p + 32u + static_cast<uint64_t>(code - 1u) * 4ULL);
                e1 = SpReadU32Le(hdr_p + 32u + static_cast<uint64_t>(code) * 4ULL);
            } else {
                uint32_t acc = 0u;
                for (uint32_t k = 0u; k <= code; ++k) {
                    const uint32_t ln =
                        static_cast<uint32_t>(SpReadU16Le(hdr_p + 32u + static_cast<uint64_t>(k) * 2ULL));
                    if (k == code) {
                        e0 = acc;
                        e1 = acc + ln;
                    }
                    acc += ln;
                }
            }
            if (e1 < e0 || e1 > total_dict_bytes) return false;
            const uint32_t len = e1 - e0;
            const uint8_t *db = hdr_p + 32u + ends_padded;
            const uint8_t *sp = (bytes_backwards != 0u) ? (db + (total_dict_bytes - e1)) : (db + e0);
            out.prefix_ptr = sp;
            out.prefix_len = len;
            out.suffix_ptr = nullptr;
            out.suffix_len = 0u;
            out.total_len = len;
            out.hash64 = SpHashTwoPieceBytes64(sp, len, nullptr, 0u);
            out.prefix8_be = SpPrefix8TwoPieceBe(sp, len, nullptr, 0u);
            return true;
        }
        default:
            return false;
    }
}

TENZZA_HD TENZZA_FORCEINLINE bool DecodeFixedRawRow(
    const uint8_t *col_base, const CodecDecodeMeta &meta,
    uint32_t row_in_rg, uint32_t row_in_sp, uint64_t &raw_out,
    const TzdbSubPageResetEntry *sp_reset = nullptr) {
    if (meta.validity_mode == TZDB_VAL_ALL_NULL || col_base == nullptr) return false;

    const bool is_assembled =
        (meta.layout_kind != TZDB_SP_LAYOUT_WHOLE_RG) &&
        (SpReadU32Le(col_base) == kAssembledSpMagic);

    switch (meta.inner_codec) {
        case TZDB_INNER_CONSTANT: {
            if (meta.validity_mode == TZDB_VAL_BITMASK) {
                const uint32_t val_off = (meta.elem_bytes == 16u) ? 16u : 8u;
                if (!SpCheckValidBit(col_base + val_off, row_in_rg)) return false;
            }
            raw_out = SpLoadElemU64(col_base, meta.elem_bytes);
            return true;
        }
        case TZDB_INNER_RLE: {
            const uint32_t num_runs = SpReadU32Le(col_base + 0u);
            const uint32_t elem_b = SpReadU32Le(col_base + 4u);
            const uint32_t reserved = SpReadU32Le(col_base + 12u);
            if (num_runs == 0u) return false;
            const uint32_t vals_padded = SpAlignUp4(num_runs * elem_b);
            const uint32_t lens_off = 16u + vals_padded;
            if (meta.validity_mode == TZDB_VAL_BITMASK) {
                const uint32_t val_off = SpAlignUp8(lens_off + num_runs * 4u);
                if (!SpCheckValidBit(col_base + val_off, row_in_rg)) return false;
            }
            const uint8_t *lens_p = col_base + lens_off;
            uint32_t run_idx = 0u;
            if (reserved == kRlePrefixSumMagic) {
                uint32_t lo = 0u;
                uint32_t hi = num_runs;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (SpReadU32Le(lens_p + static_cast<uint64_t>(mid) * 4ULL) <= row_in_rg) {
                        lo = mid + 1u;
                    } else {
                        hi = mid;
                    }
                }
                run_idx = (lo < num_runs) ? lo : (num_runs - 1u);
            } else if (sp_reset != nullptr && sp_reset->reset_kind == TZDB_SP_RESET_RLE &&
                       sp_reset->aux_u32_0 < num_runs && row_in_rg >= sp_reset->sp_row_start) {
                uint32_t rem_rel = row_in_rg - sp_reset->sp_row_start;
                uint32_t ri = sp_reset->aux_u32_0;
                uint32_t ioff = sp_reset->aux_u32_1;
                run_idx = num_runs - 1u;
                for (; ri < num_runs; ++ri) {
                    const uint32_t rl = SpReadU32Le(lens_p + static_cast<uint64_t>(ri) * 4ULL);
                    const uint32_t avail = (rl > ioff) ? (rl - ioff) : 0u;
                    if (rem_rel < avail) {
                        run_idx = ri;
                        break;
                    }
                    rem_rel -= avail;
                    ioff = 0u;
                }
            } else {
                uint32_t acc = 0u;
                run_idx = num_runs - 1u;
                for (uint32_t i = 0u; i < num_runs; ++i) {
                    acc += SpReadU32Le(lens_p + static_cast<uint64_t>(i) * 4ULL);
                    if (row_in_rg < acc) {
                        run_idx = i;
                        break;
                    }
                }
            }
            raw_out = SpLoadElemU64(col_base + 16u + static_cast<uint64_t>(run_idx) * elem_b,
                                    meta.elem_bytes);
            return true;
        }
        case TZDB_INNER_ALP:
        case TZDB_INNER_RAW_FIXED: {
            const uint8_t *data = nullptr;
            const uint8_t *val_p = nullptr;
            uint32_t idx = row_in_rg;
            if (is_assembled) {
                data = col_base + SpReadU32Le(col_base + 8u);
                const uint32_t valid_off = SpReadU32Le(col_base + 16u);
                val_p = (meta.validity_mode == TZDB_VAL_BITMASK && valid_off != 0u)
                            ? (col_base + valid_off)
                            : nullptr;
                idx = row_in_sp;
            } else {
                data = col_base + 16u;
                if (meta.validity_mode == TZDB_VAL_BITMASK) {
                    const uint64_t data_bytes =
                        static_cast<uint64_t>(meta.row_count) * meta.elem_bytes;
                    val_p = col_base + SpAlignUp8U64(16ULL + data_bytes);
                }
            }
            if (val_p != nullptr && !SpCheckValidBit(val_p, idx)) return false;
            raw_out = SpLoadElemU64(data + static_cast<uint64_t>(idx) * meta.elem_bytes,
                                    meta.elem_bytes);
            return true;
        }
        case TZDB_INNER_FOR_BP: {
            const uint8_t *hdr_p = is_assembled ? (col_base + 32u) : col_base;
            const uint64_t base_val = SpReadU64Le(hdr_p + 0u);
            const uint32_t bit_width = SpReadU32Le(hdr_p + 8u);
            const uint32_t n_rows = SpReadU32Le(hdr_p + 12u);
            const uint8_t *packed = nullptr;
            const uint8_t *val_p = nullptr;
            uint32_t idx = row_in_rg;
            if (is_assembled) {
                packed = col_base + SpReadU32Le(col_base + 8u);
                const uint32_t valid_off = SpReadU32Le(col_base + 16u);
                val_p = (meta.validity_mode == TZDB_VAL_BITMASK && valid_off != 0u)
                            ? (col_base + valid_off)
                            : nullptr;
                idx = row_in_sp;
            } else {
                packed = col_base + 24u;
                if (meta.validity_mode == TZDB_VAL_BITMASK) {
                    val_p = col_base + SpAlignUp8(24u + SpBitpackBytesU64(n_rows, bit_width));
                }
            }
            if (val_p != nullptr && !SpCheckValidBit(val_p, idx)) return false;
            raw_out = base_val + SpUnpackU64(packed, idx, bit_width);
            return true;
        }
        case TZDB_INNER_DELTA_FOR_BP: {
            const uint8_t *hdr_p = is_assembled ? (col_base + 32u) : col_base;
            const uint64_t first_val = SpReadU64Le(hdr_p + 0u);
            const uint64_t min_delta = SpReadU64Le(hdr_p + 8u);
            const uint32_t bit_width = SpReadU32Le(hdr_p + 16u);
            const uint32_t n_rows = SpReadU32Le(hdr_p + 20u);
            const uint32_t flags = SpReadU32Le(hdr_p + 28u);
            if (is_assembled) {
                if (sp_reset == nullptr || sp_reset->reset_kind != TZDB_SP_RESET_DELTA_FOR_BP) {
                    return false;
                }
                const uint32_t valid_off = SpReadU32Le(col_base + 16u);
                if (meta.validity_mode == TZDB_VAL_BITMASK && valid_off != 0u &&
                    !SpCheckValidBit(col_base + valid_off, row_in_sp)) {
                    return false;
                }
                const uint8_t *packed = col_base + SpReadU32Le(col_base + 8u);
                uint64_t sum = 0ULL;
                for (uint32_t k = 0u; k < row_in_sp; ++k) {
                    sum += SpUnpackU64(packed, k, bit_width);
                }
                raw_out = sp_reset->seed_u64 + static_cast<uint64_t>(row_in_sp) * min_delta + sum;
                return true;
            }
            const uint32_t ndeltas = (n_rows > 1u) ? (n_rows - 1u) : 0u;
            const uint32_t val_off = SpAlignUp8(32u + SpBitpackBytesU64(ndeltas, bit_width));
            if (meta.validity_mode == TZDB_VAL_BITMASK) {
                if (!SpCheckValidBit(col_base + val_off, row_in_rg)) return false;
            }
            const uint8_t *packed = col_base + 32u;
            uint64_t sum = 0ULL;
            uint32_t k_start = 0u;
            if ((flags & kDeltaHasCheckpointsFlag) != 0u) {
                const uint32_t vbytes =
                    (meta.validity_mode == TZDB_VAL_BITMASK) ? SpValidBitmaskBytes(n_rows) : 0u;
                const uint32_t cp_off = SpAlignUp8(val_off + vbytes);
                sum = SpReadU64Le(col_base + cp_off +
                                  static_cast<uint64_t>(row_in_rg >> 6u) * 8ULL);
                k_start = row_in_rg & ~63u;
            }
            for (uint32_t k = k_start; k < row_in_rg; ++k) {
                sum += SpUnpackU64(packed, k, bit_width);
            }
            raw_out = first_val + static_cast<uint64_t>(row_in_rg) * min_delta + sum;
            return true;
        }
        case TZDB_INNER_DICT_BP: {
            const uint8_t *hdr_p = is_assembled ? (col_base + 32u) : col_base;
            const uint32_t num_dict = SpReadU32Le(hdr_p + 0u);
            const uint32_t elem_b = SpReadU32Le(hdr_p + 4u);
            const uint32_t bit_width = SpReadU32Le(hdr_p + 8u);
            const uint32_t n_rows = SpReadU32Le(hdr_p + 12u);
            if (num_dict == 0u) return false;
            const uint32_t dict_padded = SpAlignUp4(num_dict * elem_b);
            const uint8_t *dict_vals = hdr_p + 24u;
            const uint8_t *packed = nullptr;
            const uint8_t *val_p = nullptr;
            uint32_t idx = row_in_rg;
            if (is_assembled) {
                packed = col_base + SpReadU32Le(col_base + 8u);
                const uint32_t valid_off = SpReadU32Le(col_base + 16u);
                val_p = (meta.validity_mode == TZDB_VAL_BITMASK && valid_off != 0u)
                            ? (col_base + valid_off)
                            : nullptr;
                idx = row_in_sp;
            } else {
                packed = dict_vals + dict_padded;
                if (meta.validity_mode == TZDB_VAL_BITMASK) {
                    val_p = col_base +
                            SpAlignUp8(24u + dict_padded + SpBitpackBytesU32(n_rows, bit_width));
                }
            }
            if (val_p != nullptr && !SpCheckValidBit(val_p, idx)) return false;
            const uint32_t code = SpUnpackU32(packed, idx, bit_width);
            if (code >= num_dict) return false;
            raw_out = SpLoadElemU64(dict_vals + static_cast<uint64_t>(code) * elem_b,
                                    meta.elem_bytes);
            return true;
        }
        case TZDB_INNER_BYTE_SPLIT: {
            const uint8_t *hdr_p = is_assembled ? (col_base + 32u) : col_base;
            const uint64_t base_val = SpReadU64Le(hdr_p + 0u);
            const uint32_t n_rows = SpReadU32Le(hdr_p + 8u);
            const uint32_t active_bytes = SpReadU32Le(hdr_p + 16u);
            const uint32_t flags = SpReadU32Le(hdr_p + 20u);
            const uint64_t raw_scale = SpReadU64Le(hdr_p + 24u);
            const uint64_t scale =
                ((flags & TZDB_BS_FLAG_SCALED) != 0u && raw_scale > 1ULL) ? raw_scale : 1ULL;
            if (active_bytes == 0u || active_bytes > 8u) return false;

            const uint8_t *planes = nullptr;
            const uint8_t *val_p = nullptr;
            uint32_t stride = n_rows;
            uint32_t idx = row_in_rg;
            uint32_t val_off = 0u;
            if (is_assembled) {
                planes = col_base + SpReadU32Le(col_base + 8u);
                const uint32_t voff = SpReadU32Le(col_base + 16u);
                val_p = (meta.validity_mode == TZDB_VAL_BITMASK && voff != 0u)
                            ? (col_base + voff)
                            : nullptr;
                stride = SpReadU32Le(col_base + 28u);
                idx = row_in_sp;
            } else {
                planes = col_base + 32u;
                val_off = SpAlignUp8(32u + active_bytes * n_rows);
                if (meta.validity_mode == TZDB_VAL_BITMASK) {
                    val_p = col_base + val_off;
                }
            }
            if (val_p != nullptr && !SpCheckValidBit(val_p, idx)) return false;

            if ((flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
                uint64_t acc = base_val;
                uint32_t r_start = 1u;
                if (is_assembled) {
                    if (sp_reset == nullptr || sp_reset->reset_kind != TZDB_SP_RESET_ZIGZAG_BS) {
                        return false;
                    }
                    acc = sp_reset->seed_u64;
                } else if ((flags & kBsHasCheckpointsFlag) != 0u) {
                    const uint32_t vbytes =
                        (meta.validity_mode == TZDB_VAL_BITMASK) ? SpValidBitmaskBytes(n_rows) : 0u;
                    const uint32_t cp_off = SpAlignUp8(val_off + vbytes);
                    acc = SpReadU64Le(col_base + cp_off +
                                      static_cast<uint64_t>(idx >> 6u) * 8ULL);
                    r_start = (idx & ~63u) + 1u;
                }
                for (uint32_t r = r_start; r <= idx; ++r) {
                    uint64_t zz = 0ULL;
                    for (uint32_t b = 0u; b < active_bytes; ++b) {
                        zz |= static_cast<uint64_t>(
                                  planes[static_cast<uint64_t>(b) * stride + r])
                              << (b * 8u);
                    }
                    const uint64_t sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    acc += sdelta * scale;
                }
                raw_out = acc;
            } else {
                uint64_t delta = 0ULL;
                for (uint32_t b = 0u; b < active_bytes; ++b) {
                    delta |= static_cast<uint64_t>(
                                 planes[static_cast<uint64_t>(b) * stride + idx])
                             << (b * 8u);
                }
                raw_out = base_val + delta * scale;
            }
            return true;
        }
        case TZDB_INNER_DICT_BYTE_SPLIT: {
            const uint8_t *hdr_p = is_assembled ? (col_base + 32u) : col_base;
            const uint32_t num_dict = SpReadU32Le(hdr_p + 0u);
            const uint32_t elem_b = SpReadU32Le(hdr_p + 4u);
            const uint32_t code_bytes = SpReadU32Le(hdr_p + 8u);
            const uint32_t n_rows = SpReadU32Le(hdr_p + 12u);
            if (num_dict == 0u || (code_bytes != 1u && code_bytes != 2u)) return false;
            const uint32_t dict_padded = SpAlignUp8(num_dict * elem_b);
            const uint8_t *dict_vals = hdr_p + 32u;
            const uint8_t *cplanes = nullptr;
            const uint8_t *val_p = nullptr;
            uint32_t stride = n_rows;
            uint32_t idx = row_in_rg;
            if (is_assembled) {
                cplanes = col_base + SpReadU32Le(col_base + 8u);
                const uint32_t voff = SpReadU32Le(col_base + 16u);
                val_p = (meta.validity_mode == TZDB_VAL_BITMASK && voff != 0u)
                            ? (col_base + voff)
                            : nullptr;
                stride = SpReadU32Le(col_base + 28u);
                idx = row_in_sp;
            } else {
                cplanes = dict_vals + dict_padded;
                if (meta.validity_mode == TZDB_VAL_BITMASK) {
                    val_p = col_base + SpAlignUp8(32u + dict_padded + code_bytes * n_rows);
                }
            }
            if (val_p != nullptr && !SpCheckValidBit(val_p, idx)) return false;
            uint32_t code = static_cast<uint32_t>(cplanes[idx]);
            if (code_bytes >= 2u) {
                code |= static_cast<uint32_t>(cplanes[static_cast<uint64_t>(stride) + idx]) << 8u;
            }
            if (code >= num_dict) return false;
            raw_out = SpLoadElemU64(dict_vals + static_cast<uint64_t>(code) * elem_b,
                                    meta.elem_bytes);
            return true;
        }
        default:
            return false;
    }
}

// Unified slot decoder returning DuckDB-canonicalized (i64_out, f64_out) plus optional raw
// uncanonicalized bits (for E3 arithmetic) and VARCHAR prefix8_be (for prefix8 predicates).
TENZZA_HD TENZZA_FORCEINLINE bool DecodeSlotValue(
    const uint8_t *col_base, const CodecDecodeMeta &meta,
    uint32_t row_in_rg, uint32_t row_in_sp,
    int64_t &i64_out, double &f64_out,
    uint64_t *raw_bits_out = nullptr, uint64_t *varchar_prefix8_out = nullptr,
    const TzdbSubPageResetEntry *sp_reset = nullptr) {
    if (IsVarcharInnerCodec(meta.inner_codec)) {
        uint8_t prefix_buf[256];
        DecodedVarcharSlice sl{};
        if (!DecodeVarcharSlotRow(col_base, meta, row_in_rg, row_in_sp, prefix_buf, sl)) {
            return false;
        }
        i64_out = static_cast<int64_t>(sl.hash64);
        f64_out = 0.0;
        if (raw_bits_out != nullptr) *raw_bits_out = sl.hash64;
        if (varchar_prefix8_out != nullptr) *varchar_prefix8_out = sl.prefix8_be;
        return true;
    }

    uint64_t raw = 0ULL;
    if (!DecodeFixedRawRow(col_base, meta, row_in_rg, row_in_sp, raw, sp_reset)) {
        return false;
    }
    if (meta.is_floating != 0u) {
        if (meta.elem_bytes == 4u) {
            const uint32_t b32 = static_cast<uint32_t>(raw);
            const float fv32 = tenzza::common::semantics::BitsToFloat(b32);
            const float cf32 = tenzza::common::semantics::CanonicalizeF32(fv32);
            f64_out = static_cast<double>(fv32);
            i64_out = static_cast<int64_t>(
                static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(cf32)));
            if (raw_bits_out != nullptr) *raw_bits_out = static_cast<uint64_t>(b32);
        } else {
            const double fv64 = tenzza::common::semantics::BitsToDouble(raw);
            const double cf64 = tenzza::common::semantics::CanonicalizeF64(fv64);
            f64_out = fv64;
            i64_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(cf64));
            if (raw_bits_out != nullptr) *raw_bits_out = raw;
        }
    } else {
        i64_out = SpNarrowSignExtend(raw, meta.elem_bytes, meta.is_signed);
        f64_out = (meta.is_signed == 0u && meta.elem_bytes == 8u)
                      ? static_cast<double>(static_cast<uint64_t>(i64_out))
                      : static_cast<double>(i64_out);
        if (raw_bits_out != nullptr) *raw_bits_out = static_cast<uint64_t>(i64_out);
    }
    if (varchar_prefix8_out != nullptr) *varchar_prefix8_out = 0ULL;
    return true;
}

// ============================================================================
// Host-Side Codec Preprocessing, Layout Validation & Slot Upper Bounds
// ============================================================================

inline bool ExpandVarcharDictSubstreamHeaderIfNeeded(std::vector<uint8_t> &buf) {
    if (buf.size() < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
    TzdbInnerVarcharDictSubstreamHeader sh{};
    std::memcpy(&sh, buf.data(), sizeof(sh));
    if (sh.ends_mode != 1u) return true;
    if (sh.dict_entries == 0u || sh.dict_entries > (1u << 28) ||
        static_cast<uint64_t>(sh.dict_entries) * 2ULL != sh.ends_bytes) {
        return false;
    }

    const size_t old_ends_padded = SpAlignUp8(sh.ends_bytes);
    const size_t tail_off = sizeof(sh) + old_ends_padded;
    if (tail_off > buf.size()) return false;

    const uint32_t new_ends_bytes = sh.dict_entries * 4u;
    const size_t new_ends_padded = SpAlignUp8(new_ends_bytes);
    const size_t tail_bytes = buf.size() - tail_off;

    std::vector<uint8_t> out(sizeof(sh) + new_ends_padded + tail_bytes, 0u);
    TzdbInnerVarcharDictSubstreamHeader new_sh = sh;
    new_sh.ends_mode = 0u;
    new_sh.ends_bytes = new_ends_bytes;
    std::memcpy(out.data(), &new_sh, sizeof(new_sh));

    uint32_t acc = 0u;
    for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
        const uint32_t ln = SpReadU16Le(buf.data() + sizeof(sh) + static_cast<size_t>(e) * 2u);
        if (ln > sh.total_dict_bytes - acc) return false;
        acc += ln;
        SpWriteU32Le(out.data() + sizeof(sh) + static_cast<size_t>(e) * 4u, acc);
    }
    if (tail_bytes > 0u) {
        std::memcpy(out.data() + sizeof(sh) + new_ends_padded, buf.data() + tail_off, tail_bytes);
    }
    buf.swap(out);
    return true;
}

inline bool ValidateOuterFrameBlocks(const TzdbOuterFrameHeader &fhdr,
                                     const std::vector<TzdbOuterBlockDesc> &blocks,
                                     uint64_t compressed_bytes, uint32_t expected_chunk_uncomp,
                                     uint64_t hdr_total) noexcept {
    if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
        blocks.size() != fhdr.num_blocks || hdr_total > compressed_bytes) {
        return false;
    }
    const uint64_t pay_avail = compressed_bytes - hdr_total;
    uint64_t sum_uncomp = 0ULL;
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        const TzdbOuterBlockDesc &bd = blocks[b];
        if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
            static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset) {
            return false;
        }
        sum_uncomp += static_cast<uint64_t>(bd.uncompressed_bytes);
        if (sum_uncomp > 0xFFFFFFFFULL) return false;
    }
    if (sum_uncomp != fhdr.uncompressed_bytes) return false;
    if (expected_chunk_uncomp > 0u && sum_uncomp > expected_chunk_uncomp) return false;
    return true;
}

inline bool ValidateAssembledSubPage(uint8_t inner_codec, uint8_t elem_bytes,
                                     uint32_t rg_row_count, uint32_t sp_rows,
                                     const uint8_t *hdr_ptr, uint32_t hdr_len,
                                     uint32_t data_bytes, uint32_t /*aux_bytes*/) noexcept {
    switch (inner_codec) {
        case TZDB_INNER_RAW_FIXED:
            return (elem_bytes == 1u || elem_bytes == 2u || elem_bytes == 4u || elem_bytes == 8u) &&
                   static_cast<uint64_t>(data_bytes) >= static_cast<uint64_t>(sp_rows) * elem_bytes;
        case TZDB_INNER_FOR_BP: {
            if (!hdr_ptr || hdr_len < sizeof(TzdbInnerForBpHeader)) return false;
            TzdbInnerForBpHeader h{};
            std::memcpy(&h, hdr_ptr, sizeof(h));
            return h.num_rows == rg_row_count && h.elem_bytes == elem_bytes && h.bit_width <= 64u &&
                   static_cast<uint64_t>(data_bytes) >= SpBitpackBytesU64Wide(sp_rows, h.bit_width);
        }
        case TZDB_INNER_DELTA_FOR_BP: {
            if (!hdr_ptr || hdr_len < sizeof(TzdbInnerDeltaForBpHeader)) return false;
            TzdbInnerDeltaForBpHeader h{};
            std::memcpy(&h, hdr_ptr, sizeof(h));
            const uint32_t nd = (sp_rows > 1u) ? (sp_rows - 1u) : 0u;
            return h.num_rows == rg_row_count && h.elem_bytes == elem_bytes && h.bit_width <= 64u &&
                   (h.flags & kDeltaHasCheckpointsFlag) == 0u &&
                   static_cast<uint64_t>(data_bytes) >= SpBitpackBytesU64Wide(nd, h.bit_width);
        }
        case TZDB_INNER_DICT_BP: {
            if (!hdr_ptr || hdr_len < sizeof(TzdbInnerDictBpHeader)) return false;
            TzdbInnerDictBpHeader h{};
            std::memcpy(&h, hdr_ptr, sizeof(h));
            if (h.num_dict == 0u || h.elem_bytes != elem_bytes || h.bit_width > 32u ||
                h.num_rows != rg_row_count) return false;
            const uint64_t need_hdr = 24ULL + SpAlignUp4U64(static_cast<uint64_t>(h.num_dict) * elem_bytes);
            return need_hdr <= hdr_len &&
                   static_cast<uint64_t>(data_bytes) >= SpBitpackBytesU64Wide(sp_rows, h.bit_width);
        }
        case TZDB_INNER_BYTE_SPLIT: {
            if (!hdr_ptr || hdr_len < sizeof(TzdbInnerByteSplitHeader)) return false;
            TzdbInnerByteSplitHeader h{};
            std::memcpy(&h, hdr_ptr, sizeof(h));
            return h.num_rows == rg_row_count && h.elem_bytes == elem_bytes &&
                   h.active_bytes >= 1u && h.active_bytes <= 8u &&
                   (h.flags & kBsHasCheckpointsFlag) == 0u &&
                   static_cast<uint64_t>(data_bytes) >= static_cast<uint64_t>(h.active_bytes) * sp_rows;
        }
        case TZDB_INNER_DICT_BYTE_SPLIT: {
            if (!hdr_ptr || hdr_len < sizeof(TzdbInnerDictBsHeader)) return false;
            TzdbInnerDictBsHeader h{};
            std::memcpy(&h, hdr_ptr, sizeof(h));
            if (h.num_dict == 0u || h.elem_bytes != elem_bytes ||
                (h.code_bytes != 1u && h.code_bytes != 2u) || h.num_rows != rg_row_count) return false;
            const uint64_t need_hdr = 32ULL + SpAlignUp8U64(static_cast<uint64_t>(h.num_dict) * elem_bytes);
            return need_hdr <= hdr_len &&
                   static_cast<uint64_t>(data_bytes) >= static_cast<uint64_t>(h.code_bytes) * sp_rows;
        }
        case TZDB_INNER_VARCHAR_RAW:
            return static_cast<uint64_t>(data_bytes) >= (static_cast<uint64_t>(sp_rows) + 1ULL) * 4ULL;
        case TZDB_INNER_VARCHAR_SORTED_FC_DICT: {
            if (!hdr_ptr || hdr_len < sizeof(TzdbInnerVarcharFcDictHeader)) return false;
            TzdbInnerVarcharFcDictHeader h{};
            std::memcpy(&h, hdr_ptr, sizeof(h));
            if (h.dict_entries == 0u || h.restart_interval == 0u || h.bit_width > 32u) return false;
            const uint64_t ng =
                (static_cast<uint64_t>(h.dict_entries) + h.restart_interval - 1ULL) / h.restart_interval;
            const uint64_t need_hdr = 32ULL + ng * 8ULL + static_cast<uint64_t>(h.fc_stream_bytes);
            return need_hdr <= hdr_len &&
                   static_cast<uint64_t>(data_bytes) >= SpBitpackBytesU64Wide(sp_rows, h.bit_width);
        }
        case TZDB_INNER_VARCHAR_DICT_SUBSTREAM: {
            if (!hdr_ptr || hdr_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
            TzdbInnerVarcharDictSubstreamHeader sh{};
            std::memcpy(&sh, hdr_ptr, sizeof(sh));
            if (sh.num_rows != rg_row_count || sh.dict_entries == 0u ||
                sh.code_bytes < 1u || sh.code_bytes > 3u ||
                (sh.ends_mode != 0u && sh.ends_mode != 2u)) return false;
            const uint64_t ng = (static_cast<uint64_t>(sh.dict_entries) + TZDB_FC_RESTART_INTERVAL - 1ULL) /
                                TZDB_FC_RESTART_INTERVAL;
            const uint64_t exp_ends = (sh.ends_mode == 2u) ? (ng * 8ULL) : (static_cast<uint64_t>(sh.dict_entries) * 4ULL);
            const uint64_t mid = (sh.ends_mode == 2u) ? static_cast<uint64_t>(sh.fc_stream_bytes)
                                                      : static_cast<uint64_t>(sh.total_dict_bytes);
            if (sh.ends_bytes != exp_ends) return false;
            const uint64_t need_hdr = 32ULL + SpAlignUp8U64(sh.ends_bytes) + mid;
            return need_hdr <= hdr_len &&
                   static_cast<uint64_t>(data_bytes) >= static_cast<uint64_t>(sh.code_bytes) * sp_rows;
        }
        default:
            return false;
    }
}

inline bool PreprocessWholeRgInPlace(std::vector<uint8_t> &buf, uint8_t inner_codec,
                                     uint8_t validity_mode, uint32_t row_count,
                                     uint8_t elem_bytes) {
    if (validity_mode == TZDB_VAL_ALL_NULL || row_count == 0u) return true;
    const uint64_t vbytes = CodecHasTrailingValidityBitmask(inner_codec, validity_mode)
                                ? static_cast<uint64_t>(SpValidBitmaskBytes(row_count))
                                : 0ULL;
    auto span_ok = [&](uint64_t data_end) noexcept -> bool {
        if (data_end > buf.size()) return false;
        if (vbytes == 0ULL) return true;
        const uint64_t voff = SpAlignUp8U64(data_end);
        return voff >= data_end && voff <= buf.size() && vbytes <= buf.size() - voff;
    };

    switch (inner_codec) {
        case TZDB_INNER_CONSTANT:
            return span_ok((elem_bytes == 16u) ? 16ULL : 8ULL);
        case TZDB_INNER_RAW_FIXED: {
            if (buf.size() < sizeof(TzdbInnerRawFixedHeader)) return false;
            TzdbInnerRawFixedHeader h{};
            std::memcpy(&h, buf.data(), sizeof(h));
            return h.num_rows == row_count && h.elem_bytes == elem_bytes &&
                   span_ok(16ULL + static_cast<uint64_t>(row_count) * elem_bytes);
        }
        case TZDB_INNER_FOR_BP: {
            if (buf.size() < sizeof(TzdbInnerForBpHeader)) return false;
            TzdbInnerForBpHeader h{};
            std::memcpy(&h, buf.data(), sizeof(h));
            return h.num_rows == row_count && h.elem_bytes == elem_bytes && h.bit_width <= 64u &&
                   span_ok(24ULL + SpBitpackBytesU64Wide(row_count, h.bit_width));
        }
        case TZDB_INNER_DICT_BP: {
            if (buf.size() < sizeof(TzdbInnerDictBpHeader)) return false;
            TzdbInnerDictBpHeader h{};
            std::memcpy(&h, buf.data(), sizeof(h));
            if (h.num_dict == 0u || h.elem_bytes != elem_bytes || h.bit_width > 32u ||
                h.num_rows != row_count) return false;
            const uint64_t dp = SpAlignUp4U64(static_cast<uint64_t>(h.num_dict) * elem_bytes);
            return span_ok(24ULL + dp + SpBitpackBytesU64Wide(row_count, h.bit_width));
        }
        case TZDB_INNER_DICT_BYTE_SPLIT: {
            if (buf.size() < sizeof(TzdbInnerDictBsHeader)) return false;
            TzdbInnerDictBsHeader h{};
            std::memcpy(&h, buf.data(), sizeof(h));
            if (h.num_dict == 0u || h.elem_bytes != elem_bytes ||
                (h.code_bytes != 1u && h.code_bytes != 2u) || h.num_rows != row_count) return false;
            const uint64_t dp = SpAlignUp8U64(static_cast<uint64_t>(h.num_dict) * elem_bytes);
            return span_ok(32ULL + dp + static_cast<uint64_t>(h.code_bytes) * row_count);
        }
        case TZDB_INNER_ALP: {
            if ((elem_bytes != 4u && elem_bytes != 8u) || buf.size() < sizeof(TzdbInnerAlpHeader)) return false;
            TzdbInnerAlpHeader h{};
            std::memcpy(&h, buf.data(), sizeof(h));
            if (h.num_rows != row_count || h.elem_bytes != elem_bytes || h.bit_width > 64u ||
                h.exp_e > TZDB_ALP_MAX_EXP || h.fac_f > TZDB_ALP_MAX_EXP ||
                h.num_exceptions > row_count || h.sub_mode > TZDB_ALP_SUBMODE_DELTA_FOR_BP) return false;
            const uint32_t cnt = (h.sub_mode == TZDB_ALP_SUBMODE_FOR_BP) ? row_count : ((row_count > 1u) ? (row_count - 1u) : 0u);
            if (h.packed_bytes != tzdb_bitpack_bytes_u64(cnt, h.bit_width)) return false;
            const uint64_t off_p = sizeof(h), off_ep = off_p + SpAlignUp8U64(h.packed_bytes);
            const uint64_t off_ev = off_ep + SpAlignUp8U64(static_cast<uint64_t>(h.num_exceptions) * 4ULL);
            const uint64_t data_end = off_ev + static_cast<uint64_t>(h.num_exceptions) * elem_bytes;
            if (!span_ok(data_end)) return false;
            const uint64_t raw_end = 16ULL + static_cast<uint64_t>(row_count) * elem_bytes;
            const uint64_t out_sz = (vbytes > 0ULL) ? (SpAlignUp8U64(raw_end) + vbytes) : raw_end;
            std::vector<uint8_t> raw_out(static_cast<size_t>(out_sz), 0u);
            TzdbInnerRawFixedHeader rh{row_count, elem_bytes, 0u, 0u};
            std::memcpy(raw_out.data(), &rh, sizeof(rh));
            uint8_t *dst = raw_out.data() + 16u;
            const uint8_t *packed = buf.data() + off_p;
            uint64_t base_u = 0ULL;
            std::memcpy(&base_u, &h.base_val, 8u);
            auto put_alp = [&](uint32_t r, int64_t enc) {
                if (elem_bytes == 4u) { const float fv = tzdb_alp_decode_f32(enc, h.exp_e, h.fac_f); std::memcpy(dst + static_cast<size_t>(r) * 4u, &fv, 4u); }
                else { const double dv = tzdb_alp_decode_f64(enc, h.exp_e, h.fac_f); std::memcpy(dst + static_cast<size_t>(r) * 8u, &dv, 8u); }
            };
            if (h.sub_mode == TZDB_ALP_SUBMODE_FOR_BP) {
                for (uint32_t r = 0u; r < row_count; ++r) put_alp(r, static_cast<int64_t>(base_u + tzdb_unpack_u64(packed, r, h.bit_width)));
            } else {
                uint64_t min_du = 0ULL; std::memcpy(&min_du, &h.min_delta, 8u);
                uint64_t acc = base_u; put_alp(0u, static_cast<int64_t>(acc));
                for (uint32_t r = 1u; r < row_count; ++r) { acc += min_du + tzdb_unpack_u64(packed, r - 1u, h.bit_width); put_alp(r, static_cast<int64_t>(acc)); }
            }
            const uint8_t *ep = buf.data() + off_ep, *ev = buf.data() + off_ev;
            for (uint32_t e = 0u; e < h.num_exceptions; ++e) {
                const uint32_t pos = tzdb_read_u32_le(ep + static_cast<size_t>(e) * 4u);
                if (pos >= row_count) return false;
                std::memcpy(dst + static_cast<size_t>(pos) * elem_bytes, ev + static_cast<size_t>(e) * elem_bytes, elem_bytes);
            }
            if (vbytes > 0ULL) std::memcpy(raw_out.data() + SpAlignUp8U64(raw_end), buf.data() + SpAlignUp8U64(data_end), static_cast<size_t>(vbytes));
            buf.swap(raw_out);
            return true;
        }
        case TZDB_INNER_VARCHAR_CONSTANT: {
            if (buf.size() < sizeof(TzdbInnerVarcharConstHeader)) return false;
            TzdbInnerVarcharConstHeader h{};
            std::memcpy(&h, buf.data(), sizeof(h));
            return h.num_rows == row_count && span_ok(16ULL + static_cast<uint64_t>(h.str_len));
        }
        case TZDB_INNER_VARCHAR_RAW: {
            if (buf.size() < sizeof(TzdbInnerVarcharRawHeader)) return false;
            TzdbInnerVarcharRawHeader h{};
            std::memcpy(&h, buf.data(), sizeof(h));
            if (h.num_rows != row_count) return false;
            const uint64_t boff = 16ULL + (static_cast<uint64_t>(row_count) + 1ULL) * 4ULL;
            return span_ok(boff + static_cast<uint64_t>(h.total_bytes));
        }
        case TZDB_INNER_VARCHAR_SORTED_FC_DICT: {
            if (buf.size() < sizeof(TzdbInnerVarcharFcDictHeader)) return false;
            TzdbInnerVarcharFcDictHeader h{};
            std::memcpy(&h, buf.data(), sizeof(h));
            if (h.dict_entries == 0u || h.restart_interval == 0u || h.bit_width > 32u) return false;
            const uint64_t ng =
                (static_cast<uint64_t>(h.dict_entries) + h.restart_interval - 1ULL) / h.restart_interval;
            const uint64_t off_codes = 32ULL + ng * 8ULL + SpAlignUp4U64(h.fc_stream_bytes);
            const uint64_t cbytes = SpBitpackBytesU64Wide(row_count, h.bit_width);
            return off_codes <= buf.size() && cbytes <= buf.size() - off_codes;
        }
        case TZDB_INNER_RLE: {
            if (buf.size() < sizeof(TzdbInnerRleHeader)) return false;
            TzdbInnerRleHeader hdr{};
            std::memcpy(&hdr, buf.data(), sizeof(hdr));
            if (hdr.reserved != 0u || hdr.num_runs == 0u || hdr.num_rows != row_count ||
                hdr.elem_bytes != elem_bytes) return false;
            const uint64_t vals_padded = SpAlignUp4U64(static_cast<uint64_t>(hdr.num_runs) * hdr.elem_bytes);
            const uint64_t lens_off = 16ULL + vals_padded;
            const uint64_t data_end = lens_off + static_cast<uint64_t>(hdr.num_runs) * 4ULL;
            if (!span_ok(data_end)) return false;
            uint64_t acc = 0ULL;
            uint8_t *lens_p = buf.data() + lens_off;
            for (uint32_t i = 0u; i < hdr.num_runs; ++i) {
                acc += SpReadU32Le(lens_p + static_cast<size_t>(i) * 4u);
                if (acc > 0xFFFFFFFFULL) return false;
                SpWriteU32Le(lens_p + static_cast<size_t>(i) * 4u, static_cast<uint32_t>(acc));
            }
            if (acc < row_count) return false;
            hdr.reserved = kRlePrefixSumMagic;
            std::memcpy(buf.data(), &hdr, sizeof(hdr));
            return true;
        }
        case TZDB_INNER_DELTA_FOR_BP: {
            if (buf.size() < sizeof(TzdbInnerDeltaForBpHeader)) return false;
            TzdbInnerDeltaForBpHeader hdr{};
            std::memcpy(&hdr, buf.data(), sizeof(hdr));
            if ((hdr.flags & kDeltaHasCheckpointsFlag) != 0u || hdr.num_rows != row_count ||
                hdr.elem_bytes != elem_bytes || hdr.bit_width > 64u) return false;
            const uint32_t ndeltas = (row_count > 1u) ? (row_count - 1u) : 0u;
            const uint64_t pbytes = SpBitpackBytesU64Wide(ndeltas, hdr.bit_width);
            if (!span_ok(32ULL + pbytes)) return false;
            if (hdr.num_rows <= 64u) return true;
            const uint64_t val_off = SpAlignUp8U64(32ULL + pbytes);
            const size_t cp_off = static_cast<size_t>(SpAlignUp8U64(val_off + vbytes));
            const uint32_t num_cp = (hdr.num_rows + 63u) / 64u;
            buf.resize(cp_off + static_cast<size_t>(num_cp) * 8u, 0u);
            const uint8_t *packed = buf.data() + sizeof(hdr);
            uint64_t sum = 0ULL;
            SpWriteU64Le(buf.data() + cp_off, 0ULL);
            for (uint32_t k = 0u; k < ndeltas; ++k) {
                sum += SpUnpackU64(packed, k, hdr.bit_width);
                if (((k + 1u) & 63u) == 0u) {
                    SpWriteU64Le(buf.data() + cp_off + static_cast<size_t>((k + 1u) >> 6u) * 8u, sum);
                }
            }
            hdr.flags |= kDeltaHasCheckpointsFlag;
            std::memcpy(buf.data(), &hdr, sizeof(hdr));
            return true;
        }
        case TZDB_INNER_BYTE_SPLIT: {
            if (buf.size() < sizeof(TzdbInnerByteSplitHeader)) return false;
            TzdbInnerByteSplitHeader hdr{};
            std::memcpy(&hdr, buf.data(), sizeof(hdr));
            if ((hdr.flags & kBsHasCheckpointsFlag) != 0u || hdr.num_rows != row_count ||
                hdr.elem_bytes != elem_bytes || hdr.active_bytes == 0u || hdr.active_bytes > 8u) {
                return false;
            }
            const uint64_t planes_bytes = static_cast<uint64_t>(hdr.active_bytes) * hdr.num_rows;
            if (!span_ok(32ULL + planes_bytes)) return false;
            if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) == 0u || hdr.num_rows <= 64u) return true;
            const uint64_t val_off = SpAlignUp8U64(32ULL + planes_bytes);
            const size_t cp_off = static_cast<size_t>(SpAlignUp8U64(val_off + vbytes));
            const uint32_t num_cp = (hdr.num_rows + 63u) / 64u;
            buf.resize(cp_off + static_cast<size_t>(num_cp) * 8u, 0u);
            const uint8_t *planes = buf.data() + sizeof(hdr);
            const uint64_t scale =
                ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor : 1ULL;
            uint64_t acc = hdr.base_val;
            SpWriteU64Le(buf.data() + cp_off, acc);
            for (uint32_t r = 1u; r < hdr.num_rows; ++r) {
                uint64_t zz = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * hdr.num_rows + r]) << (b * 8u);
                }
                acc += ((zz >> 1u) ^ (0ULL - (zz & 1ULL))) * scale;
                if ((r & 63u) == 0u) {
                    SpWriteU64Le(buf.data() + cp_off + static_cast<size_t>(r >> 6u) * 8u, acc);
                }
            }
            hdr.flags |= kBsHasCheckpointsFlag;
            std::memcpy(buf.data(), &hdr, sizeof(hdr));
            return true;
        }
        case TZDB_INNER_VARCHAR_DICT_SUBSTREAM: {
            if (!ExpandVarcharDictSubstreamHeaderIfNeeded(buf)) return false;
            TzdbInnerVarcharDictSubstreamHeader sh{};
            std::memcpy(&sh, buf.data(), sizeof(sh));
            if (sh.num_rows != row_count || sh.dict_entries == 0u ||
                sh.code_bytes < 1u || sh.code_bytes > 3u ||
                (sh.ends_mode != 0u && sh.ends_mode != 2u)) return false;
            const uint64_t ng = (static_cast<uint64_t>(sh.dict_entries) + TZDB_FC_RESTART_INTERVAL - 1ULL) /
                                TZDB_FC_RESTART_INTERVAL;
            const uint64_t exp_ends = (sh.ends_mode == 2u) ? (ng * 8ULL) : (static_cast<uint64_t>(sh.dict_entries) * 4ULL);
            if (sh.ends_bytes != exp_ends) return false;
            const uint64_t mid = (sh.ends_mode == 2u) ? SpAlignUp8U64(sh.fc_stream_bytes)
                                                      : SpAlignUp8U64(sh.total_dict_bytes);
            const uint64_t off_codes = 32ULL + SpAlignUp8U64(sh.ends_bytes) + mid;
            const uint64_t cbytes = static_cast<uint64_t>(sh.code_bytes) * row_count;
            return off_codes <= buf.size() && cbytes <= buf.size() - off_codes;
        }
        default:
            return false;
    }
}

inline uint8_t ResolveEffectivePayloadLayout(const TenzzaGpuSchedColChunkMeta &src,
                                             uint32_t rg_nsp,
                                             uint32_t rg_rows_per_sp,
                                             bool has_reset_points = false) noexcept {
    if (src.validity_mode == TZDB_VAL_ALL_NULL) return TZDB_SP_LAYOUT_WHOLE_RG;
    const TzdbRgSubPageEntry &sp = src.subpage_entry;
    if ((sp.flags & TZDB_SP_FLAG_HAS_RESET_POINTS) != 0u && !has_reset_points) {
        return TZDB_SP_LAYOUT_WHOLE_RG;
    }
    if (sp.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG ||
        sp.num_subpages != rg_nsp ||
        sp.rows_per_sp != rg_rows_per_sp ||
        rg_nsp == 0u || rg_nsp > TZDB_SUBPAGES_PER_RG ||
        (rg_rows_per_sp % 64u) != 0u) {
        return TZDB_SP_LAYOUT_WHOLE_RG;
    }

    const bool has_bitmask = CodecHasTrailingValidityBitmask(src.inner_codec, src.validity_mode);
    auto valid_inner_span_ok = [&]() noexcept -> bool {
        return !has_bitmask ||
               (sp.valid_bytes > 0u && sp.valid_offset > 0u &&
                static_cast<uint64_t>(sp.valid_offset) + static_cast<uint64_t>(sp.valid_bytes) <=
                    src.compressed_bytes);
    };
    auto sp_offsets_monotonic = [&]() noexcept -> bool {
        for (uint32_t s = 0u; s < rg_nsp; ++s) {
            if (sp.sp_offsets[s + 1u] < sp.sp_offsets[s] ||
                sp.sp_offsets[s + 1u] > src.compressed_bytes) {
                return false;
            }
        }
        return true;
    };

    if (sp.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
        if (src.outer_codec != TENZZA_CODEC_NONE || !valid_inner_span_ok() ||
            !sp_offsets_monotonic()) {
            return TZDB_SP_LAYOUT_WHOLE_RG;
        }
        switch (src.inner_codec) {
            case TZDB_INNER_RAW_FIXED:
            case TZDB_INNER_FOR_BP:
            case TZDB_INNER_DICT_BP:
            case TZDB_INNER_BYTE_SPLIT:
            case TZDB_INNER_DICT_BYTE_SPLIT:
            case TZDB_INNER_VARCHAR_SORTED_FC_DICT:
            case TZDB_INNER_VARCHAR_DICT_SUBSTREAM:
                return TZDB_SP_LAYOUT_CONTIGUOUS_INNER;
            case TZDB_INNER_DELTA_FOR_BP:
                return has_reset_points ? static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER)
                                        : static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG);
            default:
                return TZDB_SP_LAYOUT_WHOLE_RG;
        }
    }

    if (sp.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
        if (src.outer_codec == TENZZA_CODEC_NONE || !sp_offsets_monotonic()) {
            return TZDB_SP_LAYOUT_WHOLE_RG;
        }
        if (has_bitmask && (sp.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) == 0u) {
            return TZDB_SP_LAYOUT_WHOLE_RG;
        }
        switch (src.inner_codec) {
            case TZDB_INNER_RAW_FIXED:
            case TZDB_INNER_FOR_BP:
            case TZDB_INNER_DICT_BP:
            case TZDB_INNER_BYTE_SPLIT:
            case TZDB_INNER_DICT_BYTE_SPLIT:
            case TZDB_INNER_VARCHAR_SORTED_FC_DICT:
            case TZDB_INNER_VARCHAR_DICT_SUBSTREAM:
                return TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS;
            case TZDB_INNER_DELTA_FOR_BP:
                return has_reset_points ? static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS)
                                        : static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG);
            default:
                return TZDB_SP_LAYOUT_WHOLE_RG;
        }
    }

    if (sp.layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER) {
        const uint32_t planes = (sp.flags >> 8u) & 0xFFu;
        if (src.outer_codec != TENZZA_CODEC_NONE || planes == 0u || planes > 8u ||
            !valid_inner_span_ok() ||
            static_cast<uint64_t>(sp.sp_offsets[0]) +
                    static_cast<uint64_t>(planes) * static_cast<uint64_t>(src.row_count) >
                src.compressed_bytes) {
            return TZDB_SP_LAYOUT_WHOLE_RG;
        }
        if (src.inner_codec == TZDB_INNER_BYTE_SPLIT ||
            src.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
            src.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            return TZDB_SP_LAYOUT_PLANAR_INNER;
        }
        return TZDB_SP_LAYOUT_WHOLE_RG;
    }

    if (sp.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
        const uint32_t planes = (sp.flags >> 8u) & 0xFFu;
        if (src.outer_codec == TENZZA_CODEC_NONE || planes == 0u || planes > 8u ||
            sp.sp_offsets[0] > src.compressed_bytes) {
            return TZDB_SP_LAYOUT_WHOLE_RG;
        }
        if (has_bitmask && (sp.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) == 0u) {
            return TZDB_SP_LAYOUT_WHOLE_RG;
        }
        if (src.inner_codec == TZDB_INNER_BYTE_SPLIT ||
            src.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
            src.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            return TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR;
        }
        return TZDB_SP_LAYOUT_WHOLE_RG;
    }

    if (sp.layout_kind == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
        if (src.inner_codec != TZDB_INNER_VARCHAR_RAW) return TZDB_SP_LAYOUT_WHOLE_RG;
        if (src.outer_codec == TENZZA_CODEC_NONE) {
            const uint64_t min_off_end =
                16ULL + (static_cast<uint64_t>(src.row_count) + 1ULL) * 4ULL;
            if (!valid_inner_span_ok() || !sp_offsets_monotonic() ||
                min_off_end > src.compressed_bytes) {
                return TZDB_SP_LAYOUT_WHOLE_RG;
            }
            return TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT;
        }
        if (has_bitmask && (sp.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) == 0u) {
            return TZDB_SP_LAYOUT_WHOLE_RG;
        }
        if (sp.sp_offsets[0] > src.compressed_bytes) return TZDB_SP_LAYOUT_WHOLE_RG;
        return TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT;
    }

    return TZDB_SP_LAYOUT_WHOLE_RG;
}

inline uint64_t ComputeWholeRgSlotUpperBound(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (m.validity_mode == TZDB_VAL_ALL_NULL) return 16ULL;
    uint64_t base = std::max<uint64_t>(m.compressed_bytes, m.uncompressed_bytes);
    if (m.inner_codec == TZDB_INNER_DELTA_FOR_BP || m.inner_codec == TZDB_INNER_BYTE_SPLIT) {
        base = SpAlignUp8U64(base) +
               static_cast<uint64_t>((m.row_count + 63u) / 64u) * 8ULL + 16ULL;
    } else if (m.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        // Reserve worst-case expansion when ends_mode == 1 (uint16 lens -> uint32 ends).
        const uint64_t max_expand =
            std::min<uint64_t>(base, (static_cast<uint64_t>(m.row_count) + 2ULL) * 2ULL) + 16ULL;
        base += max_expand;
    } else if (m.inner_codec == TZDB_INNER_ALP) {
        const uint64_t raw_end = 16ULL + static_cast<uint64_t>(m.row_count) * m.elem_bytes;
        const uint64_t raw_need = CodecHasTrailingValidityBitmask(m.inner_codec, m.validity_mode)
                                      ? (SpAlignUp8U64(raw_end) + SpValidBitmaskBytes(m.row_count)) : raw_end;
        if (raw_need > base) base = raw_need;
    }
    return (base + kSlotPadBytes + 15ULL) & ~15ULL;
}

inline uint64_t ComputeSubPageSlotUpperBound(const TenzzaGpuSchedColChunkMeta &m,
                                             uint8_t eff_layout,
                                             uint32_t rg_nsp,
                                             uint32_t max_sp_rows) noexcept {
    if (eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) {
        return ComputeWholeRgSlotUpperBound(m);
    }
    const uint64_t vlen = CodecHasTrailingValidityBitmask(m.inner_codec, m.validity_mode)
                              ? SpValidBitmaskBytes(max_sp_rows)
                              : 0ULL;
    const uint64_t dict_sub_extra =
        (m.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM)
            ? (std::min<uint64_t>(std::max<uint64_t>(m.uncompressed_bytes, m.compressed_bytes),
                                  (static_cast<uint64_t>(m.row_count) + 2ULL) * 2ULL) +
               16ULL)
            : 0ULL;

    if (eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
        const uint64_t hdr_len =
            (m.inner_codec == TZDB_INNER_RAW_FIXED) ? 0ULL : m.subpage_entry.header_bytes;
        uint64_t max_dlen = 0ULL;
        for (uint32_t s = 0u; s < rg_nsp; ++s) {
            const uint64_t d = static_cast<uint64_t>(
                m.subpage_entry.sp_offsets[s + 1u] - m.subpage_entry.sp_offsets[s]);
            if (d > max_dlen) max_dlen = d;
        }
        const uint64_t need = 32ULL + SpAlignUp8U64(hdr_len + dict_sub_extra) +
                              SpAlignUp8U64(max_dlen) + vlen + kSlotPadBytes;
        return (need + 15ULL) & ~15ULL;
    }

    if (eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER ||
        eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
        const uint32_t planes = (m.subpage_entry.flags >> 8u) & 0xFFu;
        uint64_t hdr_len = m.subpage_entry.header_bytes;
        if (hdr_len == 0u) {
            hdr_len = (m.inner_codec == TZDB_INNER_BYTE_SPLIT)
                          ? 32ULL
                          : std::max<uint64_t>(m.uncompressed_bytes, m.compressed_bytes);
        }
        const uint64_t data_len = static_cast<uint64_t>(planes) * static_cast<uint64_t>(max_sp_rows);
        const uint64_t need = 32ULL + SpAlignUp8U64(hdr_len + dict_sub_extra) +
                              SpAlignUp8U64(data_len) + vlen + kSlotPadBytes;
        return (need + 15ULL) & ~15ULL;
    }

    if (eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
        const uint64_t offs_bytes = (static_cast<uint64_t>(max_sp_rows) + 1ULL) * 4ULL;
        uint64_t max_str = 0ULL;
        if (m.outer_codec == TENZZA_CODEC_NONE) {
            for (uint32_t s = 0u; s < rg_nsp; ++s) {
                const uint64_t d = static_cast<uint64_t>(
                    m.subpage_entry.sp_offsets[s + 1u] - m.subpage_entry.sp_offsets[s]);
                if (d > max_str) max_str = d;
            }
        } else {
            max_str = std::max<uint64_t>(m.uncompressed_bytes, m.compressed_bytes);
        }
        const uint64_t need =
            32ULL + SpAlignUp8U64(offs_bytes) + SpAlignUp8U64(max_str) + vlen + kSlotPadBytes;
        return (need + 15ULL) & ~15ULL;
    }

    // TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS: compute tight upper bound for fixed codecs,
    // full uncompressed RG bound for dict/varchar codecs.
    uint64_t hdr_len = m.subpage_entry.header_bytes;
    uint64_t data_bound = std::max<uint64_t>(m.uncompressed_bytes, m.compressed_bytes);
    if (m.inner_codec == TZDB_INNER_RAW_FIXED) {
        hdr_len = 16ULL;
        data_bound = static_cast<uint64_t>(max_sp_rows) * std::max<uint32_t>(1u, m.elem_bytes);
    } else if (m.inner_codec == TZDB_INNER_FOR_BP) {
        hdr_len = 24ULL;
        data_bound = static_cast<uint64_t>(max_sp_rows) * std::max<uint32_t>(1u, m.elem_bytes);
    } else if (m.inner_codec == TZDB_INNER_DELTA_FOR_BP || m.inner_codec == TZDB_INNER_BYTE_SPLIT) {
        hdr_len = 32ULL;
        data_bound = static_cast<uint64_t>(max_sp_rows) * std::max<uint32_t>(1u, m.elem_bytes);
    } else if (hdr_len > 0u) {
        if (m.inner_codec == TZDB_INNER_DICT_BP) {
            data_bound = static_cast<uint64_t>(max_sp_rows) * 4ULL;
        } else if (m.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
                   m.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            data_bound = static_cast<uint64_t>(max_sp_rows);
        }
    }
    const uint64_t total_uncomp = std::max<uint64_t>(m.uncompressed_bytes, m.compressed_bytes);
    const uint64_t capped = std::min<uint64_t>(total_uncomp + 32ULL, hdr_len + data_bound);
    const uint64_t need = 32ULL + SpAlignUp8U64(capped + dict_sub_extra) + vlen + kSlotPadBytes;
    return (need + 15ULL) & ~15ULL;
}

// ============================================================================
// Shared Host DuckDB 1.3.0 Exact Top-N Group Sorter (CUDA/ROCm & Metal Parity)
// ============================================================================

struct TopNGroupRow {
    uint32_t orig_index = 0u;
    uint32_t key_valid_mask = 0u;
    int64_t  keys[4] = {0LL, 0LL, 0LL, 0LL};
    uint64_t order_lo = 0ULL;
    int64_t  order_hi = 0LL;
    uint8_t  order_valid = 0u;
};

struct TopNKeyTypeInfo {
    uint8_t is_signed = 1u;
    uint8_t is_floating = 0u;
    uint8_t elem_bytes = 8u;
};

inline int CompareTopNOrderVal(const TopNGroupRow &a, const TopNGroupRow &b,
                               uint32_t agg_op, bool agg_col_is_signed,
                               bool agg_col_is_u64) noexcept {
    switch (agg_op) {
        case TENZZA_GPUSCHED_AGG_COUNT_STAR:
        case TENZZA_GPUSCHED_AGG_COUNT_COL:
            return (a.order_lo < b.order_lo) ? -1 : ((a.order_lo > b.order_lo) ? 1 : 0);
        case TENZZA_GPUSCHED_AGG_SUM_I128: {
            if (agg_col_is_signed) {
                return tenzza::common::semantics::CmpI128(
                    tenzza::common::semantics::SignedI128{a.order_lo, a.order_hi},
                    tenzza::common::semantics::SignedI128{b.order_lo, b.order_hi});
            }
            const uint64_t ahi = static_cast<uint64_t>(a.order_hi);
            const uint64_t bhi = static_cast<uint64_t>(b.order_hi);
            if (ahi != bhi) return (ahi < bhi) ? -1 : 1;
            return (a.order_lo < b.order_lo) ? -1 : ((a.order_lo > b.order_lo) ? 1 : 0);
        }
        case TENZZA_GPUSCHED_AGG_MIN_I64:
        case TENZZA_GPUSCHED_AGG_MAX_I64: {
            if (agg_col_is_u64) {
                return (a.order_lo < b.order_lo) ? -1 : ((a.order_lo > b.order_lo) ? 1 : 0);
            }
            const int64_t sa = static_cast<int64_t>(a.order_lo);
            const int64_t sb = static_cast<int64_t>(b.order_lo);
            return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
        }
        case TENZZA_GPUSCHED_AGG_SUM_F64:
        case TENZZA_GPUSCHED_AGG_MIN_F64:
        case TENZZA_GPUSCHED_AGG_MAX_F64: {
            const uint64_t ka = tenzza::common::semantics::DoubleTotalOrderKey(
                tenzza::common::semantics::BitsToDouble(a.order_lo));
            const uint64_t kb = tenzza::common::semantics::DoubleTotalOrderKey(
                tenzza::common::semantics::BitsToDouble(b.order_lo));
            return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
        }
        default:
            return (a.order_lo < b.order_lo) ? -1 : ((a.order_lo > b.order_lo) ? 1 : 0);
    }
}

inline int CompareTopNTieBreakKeys(const TopNGroupRow &a, const TopNGroupRow &b,
                                   uint32_t num_group_keys,
                                   const TopNKeyTypeInfo key_types[4]) noexcept {
    for (uint32_t k = 0u; k < num_group_keys; ++k) {
        const bool va = ((a.key_valid_mask >> k) & 1u) != 0u;
        const bool vb = ((b.key_valid_mask >> k) & 1u) != 0u;
        if (va != vb) return va ? -1 : 1; // Non-null before NULL (NULLS LAST)
        if (!va) continue;
        if (key_types[k].is_floating != 0u) {
            if (key_types[k].elem_bytes == 4u) {
                const uint32_t ka = tenzza::common::semantics::FloatTotalOrderKey(
                    tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(a.keys[k])));
                const uint32_t kb = tenzza::common::semantics::FloatTotalOrderKey(
                    tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(b.keys[k])));
                if (ka != kb) return (ka < kb) ? -1 : 1;
            } else {
                const uint64_t ka = tenzza::common::semantics::DoubleTotalOrderKey(
                    tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(a.keys[k])));
                const uint64_t kb = tenzza::common::semantics::DoubleTotalOrderKey(
                    tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(b.keys[k])));
                if (ka != kb) return (ka < kb) ? -1 : 1;
            }
        } else if (key_types[k].is_signed == 0u) {
            const uint64_t ua = static_cast<uint64_t>(a.keys[k]);
            const uint64_t ub = static_cast<uint64_t>(b.keys[k]);
            if (ua != ub) return (ua < ub) ? -1 : 1;
        } else {
            if (a.keys[k] != b.keys[k]) return (a.keys[k] < b.keys[k]) ? -1 : 1;
        }
    }
    return 0;
}

inline void SortAndTruncateTopN(std::vector<TopNGroupRow> &rows,
                                uint32_t limit_k,
                                bool order_desc,
                                uint32_t agg_op,
                                bool agg_col_is_signed,
                                bool agg_col_is_u64,
                                uint32_t num_group_keys,
                                const TopNKeyTypeInfo key_types[4]) {
    auto cmp = [&](const TopNGroupRow &a, const TopNGroupRow &b) noexcept -> bool {
        // DuckDB 1.3.0 default NULL ordering: NULLS LAST for both ASC and DESC.
        if (a.order_valid != b.order_valid) return a.order_valid > b.order_valid;
        if (a.order_valid != 0u) {
            const int c =
                CompareTopNOrderVal(a, b, agg_op, agg_col_is_signed, agg_col_is_u64);
            if (c != 0) return order_desc ? (c > 0) : (c < 0);
        }
        return CompareTopNTieBreakKeys(a, b, num_group_keys, key_types) < 0;
    };

    const size_t keep = std::min<size_t>(rows.size(), static_cast<size_t>(limit_k));
    if (keep < rows.size()) {
        std::partial_sort(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(keep),
                          rows.end(), cmp);
        rows.resize(keep);
    } else {
        std::sort(rows.begin(), rows.end(), cmp);
    }
}

// ============================================================================
// Shared Device/Host ZoneMap, Bloom64, SkipIndex, IN_SET, NE & Sub-Page Pruning
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE bool EvalRgPredZoneMapBloomSkipMayMatch(
    uint32_t op, uint32_t pred_flags, int64_t lo_i64, int64_t hi_i64,
    double lo_f64, double hi_f64, uint32_t in_set_off, uint32_t in_set_cnt,
    const int64_t *in_set_pool, uint32_t row_count, uint8_t inner_codec,
    uint8_t validity_mode, uint8_t has_zone_map, int64_t min_i64, int64_t max_i64,
    double min_f64, double max_f64, uint64_t null_count,
    uint64_t bloom64, uint8_t has_bloom64, uint8_t skip_pruned) {
    if (skip_pruned != 0u) return false;
    if (op == TENZZA_GPUSCHED_PRED_IS_NULL) {
        if (validity_mode == TZDB_VAL_ALL_VALID) return false;
        if (has_zone_map != 0u && null_count == 0ULL) return false;
        return true;
    }
    if (validity_mode == TZDB_VAL_ALL_NULL) return false;
    if (has_zone_map != 0u && null_count >= row_count) return false;
    if (op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return true;

    const bool is_vc = IsVarcharInnerCodec(inner_codec);
    const bool is_flt = (pred_flags & kPredFlagIsFloat) != 0u;
    const bool is_uns = (pred_flags & kPredFlagIsUnsigned) != 0u;
    const bool is_pfx8 = is_vc && ((pred_flags & kPredFlagVarcharPrefix8) != 0u);

    if (op == TENZZA_GPUSCHED_PRED_IN_SET) {
        if (in_set_cnt == 0u) return false;
        if (is_flt && !is_vc) return true;
        for (uint32_t i = 0u; i < in_set_cnt; ++i) {
            const int64_t v = in_set_pool[in_set_off + i];
            const uint64_t uv = static_cast<uint64_t>(v);
            if (is_vc) {
                if (is_pfx8 && has_zone_map != 0u) {
                    const uint64_t mn = static_cast<uint64_t>(min_i64);
                    const uint64_t mx = static_cast<uint64_t>(max_i64);
                    if (uv < mn || uv > mx) continue;
                }
                if (!is_pfx8 && has_bloom64 != 0u &&
                    !tenzza::common::storage_views::tzdb::Bloom64MayMatchVarcharHash(bloom64, uv)) {
                    continue;
                }
                return true;
            }
            if (has_zone_map != 0u) {
                if (is_uns) {
                    if (uv < static_cast<uint64_t>(min_i64) || uv > static_cast<uint64_t>(max_i64)) continue;
                } else if (v < min_i64 || v > max_i64) {
                    continue;
                }
            }
            if (has_bloom64 != 0u &&
                !tenzza::common::storage_views::tzdb::Bloom64MayMatchIntVal(bloom64, uv)) {
                continue;
            }
            return true;
        }
        return false;
    }

    if (op == TENZZA_GPUSCHED_PRED_EQ && has_bloom64 != 0u) {
        if (is_vc) {
            if (!is_pfx8 &&
                !tenzza::common::storage_views::tzdb::Bloom64MayMatchVarcharHash(
                    bloom64, static_cast<uint64_t>(lo_i64))) {
                return false;
            }
        } else if (!is_flt) {
            if (!tenzza::common::storage_views::tzdb::Bloom64MayMatchIntVal(
                    bloom64, static_cast<uint64_t>(lo_i64))) {
                return false;
            }
        }
    }

    if (has_zone_map == 0u) return true;

    if (is_vc) {
        if (!is_pfx8) return true;
        const uint64_t mn = static_cast<uint64_t>(min_i64), mx = static_cast<uint64_t>(max_i64);
        const uint64_t lo = static_cast<uint64_t>(lo_i64), hi = static_cast<uint64_t>(hi_i64);
        if (op == TENZZA_GPUSCHED_PRED_EQ && (lo < mn || lo > mx)) return false;
        if (op == TENZZA_GPUSCHED_PRED_LT && mn >= lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_LE && mn > lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_GT && mx <= lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_GE && mx < lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_BETWEEN && (mx < lo || mn > hi)) return false;
        return true;
    }

    if (is_flt) {
        if (tenzza::common::semantics::IsNaNF64(min_f64) ||
            tenzza::common::semantics::IsNaNF64(max_f64) ||
            tenzza::common::semantics::IsNaNF64(lo_f64) ||
            (op == TENZZA_GPUSCHED_PRED_BETWEEN && tenzza::common::semantics::IsNaNF64(hi_f64))) {
            return true;
        }
        const uint64_t mnk = tenzza::common::semantics::DoubleTotalOrderKey(min_f64);
        const uint64_t mxk = tenzza::common::semantics::DoubleTotalOrderKey(max_f64);
        const uint64_t lok = tenzza::common::semantics::DoubleTotalOrderKey(lo_f64);
        const uint64_t hik = tenzza::common::semantics::DoubleTotalOrderKey(hi_f64);
        if (op == TENZZA_GPUSCHED_PRED_EQ && (lok < mnk || lok > mxk)) return false;
        if (op == TENZZA_GPUSCHED_PRED_LT && mnk >= lok) return false;
        if (op == TENZZA_GPUSCHED_PRED_LE && mnk > lok) return false;
        if (op == TENZZA_GPUSCHED_PRED_BETWEEN && (mxk < lok || mnk > hik)) return false;
        return true;
    }

    if (is_uns) {
        const uint64_t mn = static_cast<uint64_t>(min_i64), mx = static_cast<uint64_t>(max_i64);
        const uint64_t lo = static_cast<uint64_t>(lo_i64), hi = static_cast<uint64_t>(hi_i64);
        if (op == TENZZA_GPUSCHED_PRED_EQ && (lo < mn || lo > mx)) return false;
        if (op == TENZZA_GPUSCHED_PRED_NE && null_count == 0ULL && mn == mx && mn == lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_LT && mn >= lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_LE && mn > lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_GT && mx <= lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_GE && mx < lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_BETWEEN && (mx < lo || mn > hi)) return false;
        return true;
    }

    if (op == TENZZA_GPUSCHED_PRED_EQ && (lo_i64 < min_i64 || lo_i64 > max_i64)) return false;
    if (op == TENZZA_GPUSCHED_PRED_NE && null_count == 0ULL && min_i64 == max_i64 && min_i64 == lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_LT && min_i64 >= lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_LE && min_i64 > lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_GT && max_i64 <= lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_GE && max_i64 < lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_BETWEEN && (max_i64 < lo_i64 || min_i64 > hi_i64)) return false;
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool EvalSubPageStatsPredMayMatch(
    const TzdbSubPageStatsEntry &se, uint32_t sp_rows, uint32_t op, uint32_t pred_flags,
    int64_t lo_i64, int64_t hi_i64, double lo_f64, double hi_f64,
    uint32_t in_set_off, uint32_t in_set_cnt, const int64_t *in_set_pool) {
    if (sp_rows == 0u) return false;
    if (se.flags == 0u && se.null_count == 0u) return true; // Unpopulated stats -> fail open
    if (op == TENZZA_GPUSCHED_PRED_IS_NULL) {
        if ((se.flags & TZDB_SPS_FLAG_ALL_VALID) != 0u || se.null_count == 0u) return false;
        return true;
    }
    if ((se.flags & TZDB_SPS_FLAG_ALL_NULL) != 0u || se.null_count >= sp_rows) return false;
    if (op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return true;
    if ((se.flags & TZDB_SPS_FLAG_HAS_MIN_MAX) == 0u) return true;

    const bool is_vc = (se.flags & TZDB_SPS_FLAG_VARCHAR_PREFIX8) != 0u;
    const bool is_flt = (se.flags & TZDB_SPS_FLAG_IS_FLOATING) != 0u;
    const bool is_uns = (se.flags & TZDB_SPS_FLAG_IS_UNSIGNED) != 0u;

    if (is_vc) {
        if ((pred_flags & kPredFlagVarcharPrefix8) == 0u) return true;
        const uint64_t mn = static_cast<uint64_t>(se.min_val), mx = static_cast<uint64_t>(se.max_val);
        const uint64_t lo = static_cast<uint64_t>(lo_i64), hi = static_cast<uint64_t>(hi_i64);
        if (op == TENZZA_GPUSCHED_PRED_IN_SET) {
            if (in_set_cnt == 0u) return false;
            for (uint32_t i = 0u; i < in_set_cnt; ++i) {
                const uint64_t uv = static_cast<uint64_t>(in_set_pool[in_set_off + i]);
                if (uv >= mn && uv <= mx) return true;
            }
            return false;
        }
        if (op == TENZZA_GPUSCHED_PRED_EQ && (lo < mn || lo > mx)) return false;
        if (op == TENZZA_GPUSCHED_PRED_LT && mn >= lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_LE && mn > lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_GT && mx <= lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_GE && mx < lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_BETWEEN && (mx < lo || mn > hi)) return false;
        return true;
    }

    if (is_flt) {
        if ((pred_flags & kPredFlagIsFloat) == 0u) return true;
        const double mn_d = tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(se.min_val));
        const double mx_d = tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(se.max_val));
        if (tenzza::common::semantics::IsNaNF64(mn_d) || tenzza::common::semantics::IsNaNF64(mx_d) ||
            tenzza::common::semantics::IsNaNF64(lo_f64) ||
            (op == TENZZA_GPUSCHED_PRED_BETWEEN && tenzza::common::semantics::IsNaNF64(hi_f64))) {
            return true;
        }
        const bool has_nan = (se.flags & TZDB_SPS_FLAG_HAS_NAN) != 0u;
        const uint64_t mnk = tenzza::common::semantics::DoubleTotalOrderKey(mn_d);
        const uint64_t mxk = tenzza::common::semantics::DoubleTotalOrderKey(mx_d);
        const uint64_t lok = tenzza::common::semantics::DoubleTotalOrderKey(lo_f64);
        const uint64_t hik = tenzza::common::semantics::DoubleTotalOrderKey(hi_f64);
        if (op == TENZZA_GPUSCHED_PRED_EQ && (lok < mnk || lok > mxk)) return false;
        if (op == TENZZA_GPUSCHED_PRED_NE && !has_nan && se.null_count == 0u && mnk == mxk && mnk == lok) return false;
        if (op == TENZZA_GPUSCHED_PRED_LT && mnk >= lok) return false;
        if (op == TENZZA_GPUSCHED_PRED_LE && mnk > lok) return false;
        if (op == TENZZA_GPUSCHED_PRED_GT && !has_nan && mxk <= lok) return false;
        if (op == TENZZA_GPUSCHED_PRED_GE && !has_nan && mxk < lok) return false;
        if (op == TENZZA_GPUSCHED_PRED_BETWEEN && (mxk < lok || mnk > hik)) return false;
        return true;
    }

    if ((pred_flags & kPredFlagIsFloat) != 0u) return true;
    const bool pred_uns = (pred_flags & kPredFlagIsUnsigned) != 0u;
    if (pred_uns != is_uns) return true;

    if (is_uns) {
        const uint64_t mn = static_cast<uint64_t>(se.min_val), mx = static_cast<uint64_t>(se.max_val);
        const uint64_t lo = static_cast<uint64_t>(lo_i64), hi = static_cast<uint64_t>(hi_i64);
        if (op == TENZZA_GPUSCHED_PRED_IN_SET) {
            if (in_set_cnt == 0u) return false;
            for (uint32_t i = 0u; i < in_set_cnt; ++i) {
                const uint64_t uv = static_cast<uint64_t>(in_set_pool[in_set_off + i]);
                if (uv >= mn && uv <= mx) return true;
            }
            return false;
        }
        if (op == TENZZA_GPUSCHED_PRED_EQ && (lo < mn || lo > mx)) return false;
        if (op == TENZZA_GPUSCHED_PRED_NE && se.null_count == 0u && mn == mx && mn == lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_LT && mn >= lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_LE && mn > lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_GT && mx <= lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_GE && mx < lo) return false;
        if (op == TENZZA_GPUSCHED_PRED_BETWEEN && (mx < lo || mn > hi)) return false;
        return true;
    }

    if (op == TENZZA_GPUSCHED_PRED_IN_SET) {
        if (in_set_cnt == 0u) return false;
        for (uint32_t i = 0u; i < in_set_cnt; ++i) {
            const int64_t v = in_set_pool[in_set_off + i];
            if (v >= se.min_val && v <= se.max_val) return true;
        }
        return false;
    }
    if (op == TENZZA_GPUSCHED_PRED_EQ && (lo_i64 < se.min_val || lo_i64 > se.max_val)) return false;
    if (op == TENZZA_GPUSCHED_PRED_NE && se.null_count == 0u && se.min_val == se.max_val && se.min_val == lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_LT && se.min_val >= lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_LE && se.min_val > lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_GT && se.max_val <= lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_GE && se.max_val < lo_i64) return false;
    if (op == TENZZA_GPUSCHED_PRED_BETWEEN && (se.max_val < lo_i64 || se.min_val > hi_i64)) return false;
    return true;
}

// ============================================================================
// Host-Side `.tzdb` Metadata Hydrator (bloom64, SkipIndex, TZDB_SEC_SUBPAGE_STATS)
// ============================================================================

struct TzdbHydratedSessionMeta {
    bool has_filter_sp_stats = false;
    std::vector<uint64_t> filter_bloom64;            // [F * num_rgs]
    std::vector<uint8_t>  filter_has_bloom64;        // [F * num_rgs]
    std::vector<uint8_t>  filter_skip_pruned;        // [F * num_rgs]
    std::vector<uint64_t> filter_vc_min_str8;        // [F * num_rgs]
    std::vector<uint64_t> filter_vc_max_str8;        // [F * num_rgs]
    std::vector<uint8_t>  filter_vc_has_minmax;      // [F * num_rgs]
    std::vector<TzdbSubPageStatsEntry> filter_sp_stats;   // [F * num_rgs * 16]
    std::vector<TzdbSubPageResetEntry> filter_sp_resets;  // [F * num_rgs * 16]
    std::vector<uint8_t>  filter_has_resets;         // [F * num_rgs]
    std::vector<TzdbSubPageResetEntry> payload_sp_resets; // [P * num_rgs * 16]
    std::vector<uint8_t>  payload_has_resets;        // [P * num_rgs]
};

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && (defined(__linux__) || defined(__APPLE__))

namespace detail_tzdb_meta {

inline bool ReadFdExactAligned(int fd, uint64_t file_size, uint64_t off, void *dst, size_t len) noexcept {
    if (len == 0u) return true;
    if (fd < 0 || off > file_size || len > file_size - off) return false;
    const uint64_t aoff = off & ~4095ULL;
    const size_t pfx = static_cast<size_t>(off - aoff);
    const size_t alen = ((pfx + len + 4095u) & ~static_cast<size_t>(4095u));
    void *raw = nullptr;
    if (::posix_memalign(&raw, 4096u, alen) != 0 || raw == nullptr) return false;
    uint8_t *buf = static_cast<uint8_t *>(raw);
    size_t got = 0u;
    bool ok = true;
    int cur_fd = fd;
    int bfd = -1;
    uint64_t cur_off = aoff;
    size_t cur_len = alen;
    size_t need_min = pfx + len;
    while (got < need_min) {
        ssize_t n = 0;
        do {
            n = ::pread(cur_fd, buf + got, cur_len - got, static_cast<off_t>(cur_off + got));
        } while (n < 0 && errno == EINTR);
        if (n > 0) {
            got += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINVAL && bfd < 0) {
#if defined(__linux__)
            char ppath[64];
            std::snprintf(ppath, sizeof(ppath), "/proc/self/fd/%d", fd);
            bfd = ::open(ppath, O_RDONLY | O_CLOEXEC);
            if (bfd >= 0) {
                cur_fd = bfd;
                cur_off = off;
                cur_len = len;
                need_min = len;
                got = 0u;
                continue;
            }
#endif
        }
        ok = false;
        break;
    }
    if (ok) std::memcpy(dst, buf + ((bfd >= 0) ? 0u : pfx), len);
    if (bfd >= 0) ::close(bfd);
    std::free(raw);
    return ok;
}

struct CachedTzdbColMeta {
    bool chunks_loaded = false;
    bool sp_stats_loaded = false;
    bool skip_loaded = false;
    std::vector<TzdbChunkDesc> chunks;
    std::vector<TzdbSubPageStatsEntry> sp_stats;
    std::vector<TzdbSubPageResetEntry> sp_resets;
    bool has_resets = false;
    std::vector<uint32_t> skip_bloom_offs;
    std::vector<uint8_t>  skip_bloom_data;
};

struct CachedTzdbFileIndex {
    uint64_t dev = 0ULL, ino = 0ULL, size = 0ULL;
    int64_t mtime_sec = 0LL, mtime_nsec = 0LL;
    bool valid = false;
    bool has_skip = false;
    bool has_sp_stats = false;
    uint32_t num_cols = 0u, total_rgs = 0u;
    std::vector<TzdbColSchema> schemas;
    std::vector<TzdbColFooterEntry> col_entries;
    std::vector<TzdbColSkipIndexEntry> skip_entries;
    std::vector<TzdbSubPageStatsColDirEntry> sp_stats_dirs;
    std::vector<CachedTzdbColMeta> cols;
};

struct TzdbFileIndexCacheStore {
    std::mutex mu;
    std::vector<std::shared_ptr<CachedTzdbFileIndex>> entries;
};

inline TzdbFileIndexCacheStore &GetTzdbFileIndexCache() {
    static auto *s = new TzdbFileIndexCacheStore();
    return *s;
}

inline std::shared_ptr<CachedTzdbFileIndex> LoadOrGetTzdbIndex(int fd) {
    struct stat st{};
    if (fd < 0 || ::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        static_cast<uint64_t>(st.st_size) < TZDB_SUPERBLOCK_BYTES) {
        return nullptr;
    }
    const uint64_t dev = static_cast<uint64_t>(st.st_dev), ino = static_cast<uint64_t>(st.st_ino);
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    const int64_t msec = static_cast<int64_t>(st.st_mtimespec.tv_sec), mnsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    const int64_t msec = static_cast<int64_t>(st.st_mtim.tv_sec), mnsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    auto &cache = GetTzdbFileIndexCache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const auto &e : cache.entries) {
            if (e && e->dev == dev && e->ino == ino && e->size == fsz &&
                e->mtime_sec == msec && e->mtime_nsec == mnsec) {
                return e->valid ? e : nullptr;
            }
        }
    }

    auto idx = std::make_shared<CachedTzdbFileIndex>();
    idx->dev = dev; idx->ino = ino; idx->size = fsz; idx->mtime_sec = msec; idx->mtime_nsec = mnsec;

    TzdbSuperblock sb{};
    if (ReadFdExactAligned(fd, fsz, 0ULL, &sb, sizeof(sb)) &&
        std::memcmp(sb.magic, TZDB_MAGIC_STR, TZDB_MAGIC_BYTES) == 0 &&
        tzdb_crc64(&sb, 64u) == sb.superblock_crc64 &&
        sb.footer_offset >= TZDB_SUPERBLOCK_BYTES && sb.footer_offset < fsz &&
        sb.footer_compressed_bytes <= fsz - sb.footer_offset &&
        sb.footer_uncompressed_bytes >= sizeof(TzdbFooterHeader) &&
        sb.footer_uncompressed_bytes <= (64ULL << 20)) {
        const uint64_t tail_read = std::min<uint64_t>(fsz - sb.footer_offset, sb.footer_compressed_bytes + 65536ULL);
        std::vector<uint8_t> fbuf(static_cast<size_t>(tail_read));
        if (ReadFdExactAligned(fd, fsz, sb.footer_offset, fbuf.data(), fbuf.size())) {
            std::vector<uint8_t> raw_f(static_cast<size_t>(sb.footer_uncompressed_bytes));
            if (tenzza::common::storage_views::tzdb::DecompressTzmbMetadataHost(
                    static_cast<uint8_t>(sb.footer_outer_codec), fbuf.data(),
                    static_cast<size_t>(sb.footer_compressed_bytes), raw_f.data(), raw_f.size())) {
                TzdbFooterHeader fh{};
                std::memcpy(&fh, raw_f.data(), sizeof(fh));
                if (fh.magic == TZDB_FOOTER_MAGIC && (fh.flags & TZDB_FOOTER_FLAG_COL_INDEXED) != 0u &&
                    fh.num_cols == sb.num_cols && fh.num_stripes == sb.num_stripes) {
                    size_t pos = sizeof(TzdbFooterHeader);
                    const size_t sc_b = static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema);
                    const size_t st_b = static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc);
                    const size_t ce_b = static_cast<size_t>(fh.num_cols) * sizeof(TzdbColFooterEntry);
                    if (pos + sc_b + st_b + ce_b <= raw_f.size()) {
                        idx->num_cols = fh.num_cols;
                        idx->schemas.resize(fh.num_cols);
                        if (sc_b > 0u) std::memcpy(idx->schemas.data(), raw_f.data() + pos, sc_b);
                        pos += sc_b;
                        uint64_t trgs = 0ULL;
                        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
                            TzdbStripeDesc sd{};
                            std::memcpy(&sd, raw_f.data() + pos + static_cast<size_t>(s) * sizeof(sd), sizeof(sd));
                            trgs += sd.num_rgs_in_stripe;
                        }
                        pos += st_b;
                        idx->total_rgs = static_cast<uint32_t>(trgs);
                        idx->col_entries.resize(fh.num_cols);
                        if (ce_b > 0u) std::memcpy(idx->col_entries.data(), raw_f.data() + pos, ce_b);
                        pos += ce_b + static_cast<size_t>(idx->total_rgs) * sizeof(uint32_t);
                        if ((fh.flags & TZDB_FOOTER_FLAG_SKIP_INDEX) != 0u &&
                            pos + static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSkipIndexEntry) <= raw_f.size()) {
                            idx->skip_entries.resize(fh.num_cols);
                            std::memcpy(idx->skip_entries.data(), raw_f.data() + pos,
                                        static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSkipIndexEntry));
                            idx->has_skip = true;
                            pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSkipIndexEntry);
                        }
                        if ((fh.flags & TZDB_FOOTER_FLAG_SUBPAGE_STATS) != 0u) {
                            const uint64_t ext_off = tzdb_align_up_u64(sb.footer_offset + sb.footer_compressed_bytes, 8u);
                            const size_t pay_b = static_cast<size_t>(fh.num_cols) * sizeof(TzdbSubPageStatsColDirEntry);
                            const size_t need_ext = sizeof(TzdbExtSectionHeader) + pay_b;
                            if (ext_off <= fsz && need_ext <= fsz - ext_off) {
                                std::vector<uint8_t> eown;
                                const uint8_t *ep = nullptr;
                                const uint64_t rel = ext_off - sb.footer_offset;
                                if (rel + need_ext <= fbuf.size()) {
                                    ep = fbuf.data() + static_cast<size_t>(rel);
                                } else {
                                    eown.resize(need_ext);
                                    if (ReadFdExactAligned(fd, fsz, ext_off, eown.data(), need_ext)) ep = eown.data();
                                }
                                if (ep != nullptr) {
                                    TzdbExtSectionHeader eh{};
                                    std::memcpy(&eh, ep, sizeof(eh));
                                    if (eh.magic == TZDB_EXT_SEC_MAGIC && eh.version == TZDB_EXT_SEC_VERSION &&
                                        eh.section_id == TZDB_SEC_SUBPAGE_STATS && eh.entry_count == fh.num_cols &&
                                        eh.payload_bytes == pay_b && tzdb_crc64(ep + sizeof(eh), pay_b) == eh.crc64) {
                                        idx->sp_stats_dirs.resize(fh.num_cols);
                                        if (pay_b > 0u) std::memcpy(idx->sp_stats_dirs.data(), ep + sizeof(eh), pay_b);
                                        idx->has_sp_stats = true;
                                    }
                                }
                            }
                        }
                        idx->cols.resize(fh.num_cols);
                        idx->valid = true;
                    }
                }
            }
        }
    }

    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.entries.size() >= 16u) cache.entries.erase(cache.entries.begin());
    cache.entries.push_back(idx);
    return idx->valid ? idx : nullptr;
}

inline bool EnsureCachedColChunks(int fd, CachedTzdbFileIndex &idx, uint32_t c) {
    if (c >= idx.num_cols) return false;
    auto &cm = idx.cols[c];
    if (cm.chunks_loaded) return !cm.chunks.empty();
    const auto &ce = idx.col_entries[c];
    if (ce.chunks_compressed_bytes == 0u || ce.chunks_uncompressed_bytes != idx.total_rgs * sizeof(TzdbChunkDesc)) {
        cm.chunks_loaded = true;
        return false;
    }
    std::vector<uint8_t> comp(ce.chunks_compressed_bytes);
    std::vector<TzdbChunkDesc> out(idx.total_rgs);
    if (ReadFdExactAligned(fd, idx.size, ce.chunks_file_offset, comp.data(), comp.size()) &&
        tenzza::common::storage_views::tzdb::DecompressTzmbMetadataHost(
            ce.chunks_outer_codec, comp.data(), comp.size(),
            reinterpret_cast<uint8_t *>(out.data()), ce.chunks_uncompressed_bytes)) {
        cm.chunks.swap(out);
    }
    cm.chunks_loaded = true;
    return !cm.chunks.empty();
}

inline void EnsureCachedColSpStats(int fd, CachedTzdbFileIndex &idx, uint32_t c) {
    if (!idx.has_sp_stats || c >= idx.num_cols) return;
    auto &cm = idx.cols[c];
    if (cm.sp_stats_loaded) return;
    const auto &sd = idx.sp_stats_dirs[c];
    const size_t nslots = static_cast<size_t>(idx.total_rgs) * TZDB_SUBPAGES_PER_RG;
    if ((sd.stats_flags & TZDB_SPS_COL_FLAG_HAS_STATS) != 0u &&
        sd.stats_uncompressed_bytes == nslots * sizeof(TzdbSubPageStatsEntry)) {
        std::vector<uint8_t> comp(sd.stats_compressed_bytes);
        std::vector<TzdbSubPageStatsEntry> out(nslots);
        if (ReadFdExactAligned(fd, idx.size, sd.stats_file_offset, comp.data(), comp.size()) &&
            tenzza::common::storage_views::tzdb::DecompressTzmbMetadataHost(
                sd.outer_codec, comp.data(), comp.size(),
                reinterpret_cast<uint8_t *>(out.data()), sd.stats_uncompressed_bytes)) {
            cm.sp_stats.swap(out);
        }
    }
    if ((sd.stats_flags & TZDB_SPS_COL_FLAG_HAS_RESETS) != 0u &&
        sd.resets_uncompressed_bytes == nslots * sizeof(TzdbSubPageResetEntry)) {
        std::vector<uint8_t> comp(sd.resets_compressed_bytes);
        std::vector<TzdbSubPageResetEntry> out(nslots);
        if (ReadFdExactAligned(fd, idx.size, sd.resets_file_offset, comp.data(), comp.size()) &&
            tenzza::common::storage_views::tzdb::DecompressTzmbMetadataHost(
                sd.outer_codec, comp.data(), comp.size(),
                reinterpret_cast<uint8_t *>(out.data()), sd.resets_uncompressed_bytes)) {
            cm.sp_resets.swap(out);
            cm.has_resets = true;
        }
    }
    cm.sp_stats_loaded = true;
}

inline void EnsureCachedColSkipBloom(int fd, CachedTzdbFileIndex &idx, uint32_t c) {
    if (!idx.has_skip || c >= idx.num_cols) return;
    auto &cm = idx.cols[c];
    if (cm.skip_loaded) return;
    const auto &se = idx.skip_entries[c];
    if ((se.flags & TZDB_SKIP_FLAG_HAS_BLOOM) != 0u && se.bloom_uncompressed_bytes > 0u) {
        std::vector<uint8_t> comp(se.bloom_compressed_bytes), raw(se.bloom_uncompressed_bytes);
        const size_t ob = (static_cast<size_t>(idx.total_rgs) + 1u) * sizeof(uint32_t);
        if (raw.size() >= ob &&
            ReadFdExactAligned(fd, idx.size, se.bloom_blob_offset, comp.data(), comp.size()) &&
            tenzza::common::storage_views::tzdb::DecompressTzmbMetadataHost(
                se.outer_codec, comp.data(), comp.size(), raw.data(), raw.size())) {
            cm.skip_bloom_offs.resize(static_cast<size_t>(idx.total_rgs) + 1u);
            std::memcpy(cm.skip_bloom_offs.data(), raw.data(), ob);
            cm.skip_bloom_data.assign(raw.begin() + static_cast<std::ptrdiff_t>(ob), raw.end());
        }
    }
    cm.skip_loaded = true;
}

inline int FindMatchingTzdbCol(int fd, CachedTzdbFileIndex &idx,
                               const TenzzaGpuSchedColChunkMeta *chunks, uint32_t num_rgs) {
    if (num_rgs == 0u || idx.num_cols == 0u) return -1;
    // Pick first RG with non-zero compressed_bytes to uniquely match file_offset.
    uint32_t probe_rg = 0u;
    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        if (chunks[rg].compressed_bytes > 0u) { probe_rg = rg; break; }
    }
    const auto &ref = chunks[probe_rg];
    const bool want_vc = IsVarcharInnerCodec(ref.inner_codec);
    for (uint32_t c = 0u; c < idx.num_cols; ++c) {
        const auto &sc = idx.schemas[c];
        const bool is_vc = (sc.logical_type == TZDB_TYPE_VARCHAR);
        if (is_vc != want_vc) continue;
        if (!want_vc && ref.elem_bytes > 0u && sc.type_width != ref.elem_bytes) continue;
        if (!EnsureCachedColChunks(fd, idx, c)) continue;
        const auto &cc = idx.cols[c].chunks;
        if (probe_rg < cc.size() && cc[probe_rg].file_offset == ref.file_offset &&
            cc[probe_rg].compressed_bytes == ref.compressed_bytes &&
            cc[probe_rg].row_start == ref.row_start) {
            return static_cast<int>(c);
        }
        for (size_t g = 0u; g < cc.size(); ++g) {
            if (cc[g].file_offset == ref.file_offset &&
                cc[g].compressed_bytes == ref.compressed_bytes &&
                cc[g].row_start == ref.row_start) {
                return static_cast<int>(c);
            }
        }
    }
    return -1;
}

inline uint32_t FindChunkRgInCol(const std::vector<TzdbChunkDesc> &cc, uint32_t hint_rg,
                                 const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (hint_rg < cc.size() && cc[hint_rg].file_offset == m.file_offset &&
        cc[hint_rg].row_start == m.row_start) {
        return hint_rg;
    }
    for (uint32_t g = 0u; g < static_cast<uint32_t>(cc.size()); ++g) {
        if (cc[g].file_offset == m.file_offset && cc[g].row_start == m.row_start) return g;
    }
    return 0xFFFFFFFFu;
}

} // namespace detail_tzdb_meta

inline void HydrateTzdbSchedulerMeta(
    const TenzzaGpuSchedColChunkMeta *filter_chunks, uint32_t F,
    const TenzzaGpuSchedColChunkMeta *payload_chunks, uint32_t P,
    uint32_t num_rgs, const TenzzaGpuSchedPredSpec *preds, uint32_t num_preds,
    TzdbHydratedSessionMeta &out) {
    out = TzdbHydratedSessionMeta{};
    const size_t fn = static_cast<size_t>(F) * num_rgs;
    const size_t pn = static_cast<size_t>(P) * num_rgs;
    out.filter_bloom64.assign(fn, 0ULL);
    out.filter_has_bloom64.assign(fn, 0u);
    out.filter_skip_pruned.assign(fn, 0u);
    out.filter_vc_min_str8.assign(fn, 0ULL);
    out.filter_vc_max_str8.assign(fn, 0ULL);
    out.filter_vc_has_minmax.assign(fn, 0u);
    out.filter_sp_stats.resize(fn * TZDB_SUBPAGES_PER_RG);
    std::memset(out.filter_sp_stats.data(), 0, out.filter_sp_stats.size() * sizeof(TzdbSubPageStatsEntry));
    out.filter_sp_resets.resize(fn * TZDB_SUBPAGES_PER_RG);
    std::memset(out.filter_sp_resets.data(), 0, out.filter_sp_resets.size() * sizeof(TzdbSubPageResetEntry));
    out.filter_has_resets.assign(fn, 0u);
    out.payload_sp_resets.resize(pn * TZDB_SUBPAGES_PER_RG);
    std::memset(out.payload_sp_resets.data(), 0, out.payload_sp_resets.size() * sizeof(TzdbSubPageResetEntry));
    out.payload_has_resets.assign(pn, 0u);
    if (num_rgs == 0u) return;

    auto &cache = detail_tzdb_meta::GetTzdbFileIndexCache();
    std::unordered_map<int, std::shared_ptr<detail_tzdb_meta::CachedTzdbFileIndex>> fd_map;
    auto get_idx = [&](int fd) -> detail_tzdb_meta::CachedTzdbFileIndex * {
        if (fd < 0) return nullptr;
        auto it = fd_map.find(fd);
        if (it != fd_map.end()) return it->second.get();
        auto sp = detail_tzdb_meta::LoadOrGetTzdbIndex(fd);
        fd_map.emplace(fd, sp);
        return sp.get();
    };

    for (uint32_t fc = 0u; fc < F; ++fc) {
        const TenzzaGpuSchedColChunkMeta *col_m = filter_chunks + static_cast<size_t>(fc) * num_rgs;
        auto *idx = get_idx(col_m[0].fd);
        if (!idx) continue;
        std::lock_guard<std::mutex> lk(cache.mu);
        const int c = detail_tzdb_meta::FindMatchingTzdbCol(col_m[0].fd, *idx, col_m, num_rgs);
        if (c < 0) continue;
        const uint32_t uc = static_cast<uint32_t>(c);
        detail_tzdb_meta::EnsureCachedColSpStats(col_m[0].fd, *idx, uc);
        detail_tzdb_meta::EnsureCachedColSkipBloom(col_m[0].fd, *idx, uc);
        const auto &cm = idx->cols[uc];
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            if (col_m[rg].fd != col_m[0].fd) continue;
            const uint32_t g = detail_tzdb_meta::FindChunkRgInCol(cm.chunks, rg, col_m[rg]);
            if (g == 0xFFFFFFFFu) continue;
            const size_t slot = static_cast<size_t>(fc) * num_rgs + rg;
            const auto &cd = cm.chunks[g];
            if (cd.row_count > cd.zone_map.null_count && cd.zone_map.bloom64 != 0ULL) {
                out.filter_bloom64[slot] = cd.zone_map.bloom64;
                out.filter_has_bloom64[slot] = 1u;
            }
            if (IsVarcharInnerCodec(cd.inner_codec) && cd.zone_map.has_min_max != 0u) {
                out.filter_vc_min_str8[slot] = cd.zone_map.min_str8;
                out.filter_vc_max_str8[slot] = cd.zone_map.max_str8;
                out.filter_vc_has_minmax[slot] = 1u;
            }
            const size_t sbase = static_cast<size_t>(g) * TZDB_SUBPAGES_PER_RG;
            if (sbase + TZDB_SUBPAGES_PER_RG <= cm.sp_stats.size()) {
                std::memcpy(out.filter_sp_stats.data() + slot * TZDB_SUBPAGES_PER_RG,
                            cm.sp_stats.data() + sbase,
                            TZDB_SUBPAGES_PER_RG * sizeof(TzdbSubPageStatsEntry));
                out.has_filter_sp_stats = true;
            }
            if (cm.has_resets && sbase + TZDB_SUBPAGES_PER_RG <= cm.sp_resets.size()) {
                std::memcpy(out.filter_sp_resets.data() + slot * TZDB_SUBPAGES_PER_RG,
                            cm.sp_resets.data() + sbase,
                            TZDB_SUBPAGES_PER_RG * sizeof(TzdbSubPageResetEntry));
                for (uint32_t s = 0u; s < TZDB_SUBPAGES_PER_RG; ++s) {
                    if (cm.sp_resets[sbase + s].reset_kind != TZDB_SP_RESET_NONE) {
                        out.filter_has_resets[slot] = 1u;
                        break;
                    }
                }
            }
            // Evaluate opt-in Split-Block Bloom SkipIndex against EQ / IN_SET predicates on `fc`.
            if (g + 1u < cm.skip_bloom_offs.size() && !IsVarcharInnerCodec(cd.inner_codec)) {
                const uint32_t o0 = cm.skip_bloom_offs[g], o1 = cm.skip_bloom_offs[g + 1u];
                const uint32_t bb = o1 - o0;
                if (bb > 0u && (bb & 31u) == 0u && o1 <= cm.skip_bloom_data.size()) {
                    const uint8_t *blk = cm.skip_bloom_data.data() + o0;
                    const uint32_t nblk = bb >> 5u;
                    for (uint32_t p = 0u; p < num_preds; ++p) {
                        const auto &ps = preds[p];
                        if (ps.e3_prog_or_null != nullptr || ps.col_slot != fc) continue;
                        if (ps.op == TENZZA_GPUSCHED_PRED_EQ) {
                            uint8_t le[8]; size_t kl = 0u;
                            if (tenzza::common::storage_views::tzdb::EncodeFixedKeyForSkipBloom(
                                    ps.lo_i64, ps.lo_f64, col_m[rg].elem_bytes,
                                    col_m[rg].is_signed != 0u, col_m[rg].is_floating != 0u, le, kl)) {
                                const uint64_t h = tenzza::common::storage_views::tzdb::ParquetXxHash64Host(le, kl, 0ULL);
                                if (!tenzza::common::storage_views::tzdb::SplitBlockBloomCheckHashHost(blk, nblk, h)) {
                                    out.filter_skip_pruned[slot] = 1u;
                                    break;
                                }
                            }
                        } else if (ps.op == TENZZA_GPUSCHED_PRED_IN_SET && ps.in_set_count > 0u &&
                                   ps.in_set_vals != nullptr && col_m[rg].is_floating == 0u) {
                            bool any_hit = false;
                            for (uint32_t k = 0u; k < ps.in_set_count; ++k) {
                                uint8_t le[8]; size_t kl = 0u;
                                if (!tenzza::common::storage_views::tzdb::EncodeFixedKeyForSkipBloom(
                                        ps.in_set_vals[k], 0.0, col_m[rg].elem_bytes,
                                        col_m[rg].is_signed != 0u, false, le, kl)) {
                                    any_hit = true;
                                    break;
                                }
                                const uint64_t h = tenzza::common::storage_views::tzdb::ParquetXxHash64Host(le, kl, 0ULL);
                                if (tenzza::common::storage_views::tzdb::SplitBlockBloomCheckHashHost(blk, nblk, h)) {
                                    any_hit = true;
                                    break;
                                }
                            }
                            if (!any_hit) {
                                out.filter_skip_pruned[slot] = 1u;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    for (uint32_t pc = 0u; pc < P; ++pc) {
        const TenzzaGpuSchedColChunkMeta *col_m = payload_chunks + static_cast<size_t>(pc) * num_rgs;
        auto *idx = get_idx(col_m[0].fd);
        if (!idx || !idx->has_sp_stats) continue;
        std::lock_guard<std::mutex> lk(cache.mu);
        const int c = detail_tzdb_meta::FindMatchingTzdbCol(col_m[0].fd, *idx, col_m, num_rgs);
        if (c < 0) continue;
        const uint32_t uc = static_cast<uint32_t>(c);
        detail_tzdb_meta::EnsureCachedColSpStats(col_m[0].fd, *idx, uc);
        const auto &cm = idx->cols[uc];
        if (!cm.has_resets) continue;
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            if (col_m[rg].fd != col_m[0].fd) continue;
            const uint32_t g = detail_tzdb_meta::FindChunkRgInCol(cm.chunks, rg, col_m[rg]);
            if (g == 0xFFFFFFFFu) continue;
            const size_t sbase = static_cast<size_t>(g) * TZDB_SUBPAGES_PER_RG;
            const size_t slot = static_cast<size_t>(pc) * num_rgs + rg;
            if (sbase + TZDB_SUBPAGES_PER_RG <= cm.sp_resets.size()) {
                std::memcpy(out.payload_sp_resets.data() + slot * TZDB_SUBPAGES_PER_RG,
                            cm.sp_resets.data() + sbase,
                            TZDB_SUBPAGES_PER_RG * sizeof(TzdbSubPageResetEntry));
                for (uint32_t s = 0u; s < TZDB_SUBPAGES_PER_RG; ++s) {
                    if (cm.sp_resets[sbase + s].reset_kind != TZDB_SP_RESET_NONE) {
                        out.payload_has_resets[slot] = 1u;
                        break;
                    }
                }
            }
        }
    }
}

#else
inline void HydrateTzdbSchedulerMeta(
    const TenzzaGpuSchedColChunkMeta *, uint32_t, const TenzzaGpuSchedColChunkMeta *, uint32_t,
    uint32_t, const TenzzaGpuSchedPredSpec *, uint32_t, TzdbHydratedSessionMeta &out) {
    out = TzdbHydratedSessionMeta{};
}
#endif

} // namespace tenzza::pipeline::gpu_sched
