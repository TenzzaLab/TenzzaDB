// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic `.tzdb` (`TZDB0001`) columnar format helpers: constants, chunk/batch
// metadata descriptors, endian-safe scalar loads, bitpacking unpackers, hashing, and Bloom
// mask helpers.
// Excludes GPU workspace pools, stream/device RAII buffers, block scans, and device atomics.
// Portable across pure C++20/C++23 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code.
#pragma once

#include "tenzza_storage_api.h"
#include "common/port/gpu_qualifiers.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tenzza::common::storage_views::tzdb {

inline constexpr uint32_t kBlockThreads = 256u;
inline constexpr uint32_t kDecodeTileRows = 1024u;
inline constexpr uint32_t kCopyTileBytes = 65536u;
inline constexpr uint32_t kMaxGridBlocks = 65535u;
inline constexpr uint32_t kTzdbPoolSlots = 4u;
inline constexpr uint32_t kOuterMicroblockBytes = 16384u;
inline constexpr uint32_t kOuterAutoMinBytes = 512u;
inline constexpr uint32_t kFixedDictHashCap = 65536u;
inline constexpr uint32_t kFixedDictMaxUnique = 32768u;
inline constexpr uint32_t kMaxBatchDictSlots = 64u;
inline constexpr uint64_t kFixedDictEmptyKey = 0x9E3779B97F4A7C15ULL;
inline constexpr size_t kMaxPinnedStageBytes = 64ULL << 20;
inline constexpr uint32_t kValidIoFlags =
    static_cast<uint32_t>(TENZZA_CODEC_FLAG_SRC_DEVICE) |
    static_cast<uint32_t>(TENZZA_CODEC_FLAG_DST_DEVICE);

TENZZA_HD TENZZA_FORCEINLINE size_t AlignUp64(size_t n) {
    return (n + 63u) & ~static_cast<size_t>(63u);
}

inline size_t ComputeScanScratchElems(uint32_t n) {
    size_t total = 0u;
    uint32_t cur = n;
    while (cur > kBlockThreads) {
        const uint32_t nb = (cur + kBlockThreads - 1u) / kBlockThreads;
        total += AlignUp64(static_cast<size_t>(nb)) * 2u;
        cur = nb;
    }
    return total;
}

// ============================================================================
// Pure POD Chunk, Batch & Statistics Descriptors
// ============================================================================

struct CopyRegionDesc {
    uint64_t src_off;
    uint64_t dst_off;
    uint32_t len;
    uint32_t _pad;
};

struct U32PrefixWriteDesc {
    uint64_t byte_offset;
    uint32_t value;
    uint32_t _pad;
};

struct FixedRgStatsDev {
    int64_t min_i64;
    int64_t max_i64;
    uint64_t min_u64;
    uint64_t max_u64;
    double min_f64;
    double max_f64;
    uint64_t bloom64;
    int64_t min_delta;
    int64_t max_delta;
    uint64_t const_lo;
    uint64_t const_hi;
    uint64_t first_val;
    uint32_t null_count;
    uint32_t num_runs;
    uint32_t has_nan;
    uint32_t not_constant;
    uint32_t delta_overflow;
    uint32_t has_valid;
    uint32_t first_valid_row;
    uint32_t hugeint_fits_i64;
};

struct FixedDictMetaDev {
    uint32_t dict_unique;
    uint32_t dict_overflow;
    uint32_t has_sentinel;
    uint32_t sentinel_code;
};

struct VarcharSortItem {
    uint64_t key8;
    uint32_t rep;
    uint32_t len;
};

struct VarcharDedupMetaDev {
    uint32_t null_count;
    uint32_t num_unique;
    uint64_t bloom64;
};

struct FixedBatchJob {
    uint64_t in_off;         // Byte offset into inner buffer (0 for ALL_NULL)
    uint64_t dst_row_offset; // Row offset in dst_values / dst_valid_bits
    uint32_t row_count;
    uint32_t in_len;         // uncompressed_bytes
    uint32_t elem_bytes;     // 1, 2, 4, 8, or 16
    uint32_t vbytes;         // Trailing validity bitmask bytes
    uint32_t aux0;           // RLE: ends_off; Const/Validity: validity_mode
    uint32_t aux1;           // RLE: max_runs upper bound
    uint32_t tile_end;       // Cumulative inclusive tile count end
    uint32_t _pad;
};

struct VarcharBatchJob {
    uint64_t in_off;
    uint64_t bytes_off;
    uint64_t dict_ends_off;
    uint64_t codes_off;
    uint32_t row_count;
    uint32_t in_len;
    uint32_t dict_entries;
    uint32_t bytes_len;
    uint32_t orig_idx;
    uint32_t flags;
    uint32_t row_tile_end;
    uint32_t byte_tile_end;
    uint32_t entry_tile_end;
    uint32_t group_tile_end;
};

struct VarcharBatchMetaOut {
    uint32_t empty_code;
    uint32_t has_null;
    uint32_t bit_width;
    uint32_t _pad;
};

struct OuterChunkSlice {
    uint64_t inner_offset;
    uint32_t inner_bytes;
    uint8_t inner_codec;
};

struct OuterChunkResult {
    uint8_t outer_codec;
    uint32_t compressed_bytes;
    uint64_t dst_offset;
};

struct ChunkOuterMeta {
    uint64_t src_offset;
    uint32_t compressed_bytes;
    uint32_t uncompressed_bytes;
    uint8_t outer_codec;
    uint8_t validity_mode;
};

// ============================================================================
// Portable Endian, Validity, Hash, Bloom & Bitpack Helpers
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE bool ValidBit(const uint64_t *valid_bits, uint32_t row) {
    if (!valid_bits) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

TENZZA_HD TENZZA_FORCEINLINE bool ValidBitBytes(const uint8_t *valid_bytes, uint32_t row) {
    if (!valid_bytes) return true;
    return ((valid_bytes[row >> 3u] >> (row & 7u)) & 1u) != 0u;
}

TENZZA_HD TENZZA_FORCEINLINE uint16_t ReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) |
                                 (static_cast<uint32_t>(p[1]) << 8u));
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t ReadU32Le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t ReadU64Le(const uint8_t *p) {
    return static_cast<uint64_t>(ReadU32Le(p)) |
           (static_cast<uint64_t>(ReadU32Le(p + 4u)) << 32u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t HashBytes64(const uint8_t *bytes, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = 0u;
    while (pos + 8u <= len) {
        const uint64_t w = ReadU64Le(bytes + pos);
        h ^= w;
        h *= 0x9E3779B185EBCA87ULL;
        h ^= h >> 31u;
        pos += 8u;
    }
    uint64_t tail = 0ULL;
    for (uint32_t shift = 0u; pos < len; ++pos, shift += 8u) {
        tail |= static_cast<uint64_t>(bytes[pos]) << shift;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t Mix64(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t BloomMask(uint64_t h) {
    return (1ULL << (h & 63u)) | (1ULL << ((h >> 16u) & 63u)) | (1ULL << ((h >> 32u) & 63u));
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t StrPrefix8Be(const uint8_t *bytes, uint32_t len) {
    uint64_t out = 0ULL;
    const uint32_t n = (len < 8u) ? len : 8u;
    for (uint32_t i = 0u; i < n; ++i) {
        out |= static_cast<uint64_t>(bytes[i]) << (56u - (i * 8u));
    }
    return out;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t UnpackU32(const uint8_t *packed, uint32_t idx,
                                                uint32_t bit_width) {
    if (bit_width == 0u) return 0u;
    if (bit_width >= 32u) return ReadU32Le(packed + static_cast<uint64_t>(idx) * 4ULL);
    const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(bit_width);
    const uint64_t word_idx = bit_pos >> 5u;
    const uint32_t bit_in_word = static_cast<uint32_t>(bit_pos & 31ULL);
    const uint32_t w0 = ReadU32Le(packed + (word_idx << 2u));
    const uint32_t mask = (1u << bit_width) - 1u;
    if (bit_in_word + bit_width <= 32u) {
        return (w0 >> bit_in_word) & mask;
    }
    const uint32_t w1 = ReadU32Le(packed + ((word_idx + 1ULL) << 2u));
    return ((w0 >> bit_in_word) | (w1 << (32u - bit_in_word))) & mask;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t UnpackU64(const uint8_t *packed, uint32_t idx,
                                                uint32_t bit_width) {
    if (bit_width == 0u) return 0ULL;
    if (bit_width <= 32u) return static_cast<uint64_t>(UnpackU32(packed, idx, bit_width));
    if (bit_width >= 64u) return ReadU64Le(packed + static_cast<uint64_t>(idx) * 8ULL);
    const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(bit_width);
    const uint64_t word_idx = bit_pos >> 6u;
    const uint32_t bit_in_word = static_cast<uint32_t>(bit_pos & 63ULL);
    const uint64_t w0 = ReadU64Le(packed + (word_idx << 3u));
    const uint64_t mask = (1ULL << bit_width) - 1ULL;
    if (bit_in_word + bit_width <= 64u) {
        return (w0 >> bit_in_word) & mask;
    }
    const uint64_t w1 = ReadU64Le(packed + ((word_idx + 1ULL) << 3u));
    return ((w0 >> bit_in_word) | (w1 << (64u - bit_in_word))) & mask;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t LoadFixedRawU64(const uint8_t *data, uint32_t elem_bytes,
                                                      uint32_t idx, uint8_t is_signed) {
    const uint8_t *p = data + static_cast<uint64_t>(idx) * static_cast<uint64_t>(elem_bytes);
    if (elem_bytes == 1u) {
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(p[0])))
                         : static_cast<uint64_t>(p[0]);
    }
    if (elem_bytes == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, p, 2u);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    if (elem_bytes == 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, p, 4u);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    uint64_t v = 0ULL;
    std::memcpy(&v, p, 8u);
    return v;
}

TENZZA_HD TENZZA_FORCEINLINE void StoreFixedRawU64(uint8_t *data, uint32_t elem_bytes, uint32_t idx,
                                                   uint64_t val) {
    uint8_t *p = data + static_cast<uint64_t>(idx) * static_cast<uint64_t>(elem_bytes);
    if (elem_bytes == 1u) {
        p[0] = static_cast<uint8_t>(val & 0xFFu);
    } else if (elem_bytes == 2u) {
        const uint16_t v = static_cast<uint16_t>(val & 0xFFFFu);
        std::memcpy(p, &v, 2u);
    } else if (elem_bytes == 4u) {
        const uint32_t v = static_cast<uint32_t>(val & 0xFFFFFFFFu);
        std::memcpy(p, &v, 4u);
    } else if (elem_bytes == 8u) {
        std::memcpy(p, &val, 8u);
    }
}

TENZZA_HD TENZZA_FORCEINLINE void CopyElem(uint8_t *dst, const uint8_t *src, uint32_t elem_bytes) {
    if (elem_bytes == 1u) {
        dst[0] = src[0];
    } else if (elem_bytes == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, src, 2u);
        std::memcpy(dst, &v, 2u);
    } else if (elem_bytes == 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, src, 4u);
        std::memcpy(dst, &v, 4u);
    } else if (elem_bytes == 8u) {
        uint64_t v = 0ULL;
        std::memcpy(&v, src, 8u);
        std::memcpy(dst, &v, 8u);
    } else {
        uint64_t v0 = 0ULL;
        uint64_t v1 = 0ULL;
        std::memcpy(&v0, src, 8u);
        std::memcpy(&v1, src + 8u, 8u);
        std::memcpy(dst, &v0, 8u);
        std::memcpy(dst + 8u, &v1, 8u);
    }
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t BitpackBytesU32(uint32_t count, uint32_t bit_width) {
    if (count == 0u || bit_width == 0u) return 0u;
    return static_cast<uint32_t>(
        ((static_cast<uint64_t>(count) * static_cast<uint64_t>(bit_width) + 31ULL) / 32ULL) *
        4ULL);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t BitpackBytesU64(uint32_t count, uint32_t bit_width) {
    if (count == 0u || bit_width == 0u) return 0u;
    if (bit_width <= 32u) return BitpackBytesU32(count, bit_width);
    return static_cast<uint32_t>(
        ((static_cast<uint64_t>(count) * static_cast<uint64_t>(bit_width) + 63ULL) / 64ULL) *
        8ULL);
}

TENZZA_HD TENZZA_FORCEINLINE bool FixedRowEq(const uint8_t *data, uint32_t elem_bytes, uint32_t a,
                                             uint32_t b) {
    const uint8_t *pa = data + static_cast<uint64_t>(a) * elem_bytes;
    const uint8_t *pb = data + static_cast<uint64_t>(b) * elem_bytes;
    if (elem_bytes == 1u) return pa[0] == pb[0];
    if (elem_bytes == 2u) {
        uint16_t va = 0u, vb = 0u;
        std::memcpy(&va, pa, 2u);
        std::memcpy(&vb, pb, 2u);
        return va == vb;
    }
    if (elem_bytes == 4u) {
        uint32_t va = 0u, vb = 0u;
        std::memcpy(&va, pa, 4u);
        std::memcpy(&vb, pb, 4u);
        return va == vb;
    }
    if (elem_bytes == 8u) {
        uint64_t va = 0ULL, vb = 0ULL;
        std::memcpy(&va, pa, 8u);
        std::memcpy(&vb, pb, 8u);
        return va == vb;
    }
    uint64_t a0 = 0ULL, a1 = 0ULL, b0 = 0ULL, b1 = 0ULL;
    std::memcpy(&a0, pa, 8u);
    std::memcpy(&a1, pa + 8u, 8u);
    std::memcpy(&b0, pb, 8u);
    std::memcpy(&b1, pb + 8u, 8u);
    return a0 == b0 && a1 == b1;
}

} // namespace tenzza::common::storage_views::tzdb
