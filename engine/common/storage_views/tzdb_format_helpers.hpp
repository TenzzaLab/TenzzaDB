// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic `.tzdb` (`TZDB0001`) columnar format helpers: constants, chunk/batch
// metadata descriptors, endian-safe scalar loads, bitpacking unpackers, hashing, and Bloom
// mask helpers.
// Excludes GPU workspace pools, stream/device RAII buffers, block scans, and device atomics.
// Portable across pure C++20/C++23 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code.
#pragma once

#include "tenzza_storage_api.h"
#include "common/port/gpu_qualifiers.hpp"
#include "common/semantics/duckdb_semantics.hpp"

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

// ============================================================================
// Pure-Host Parquet Split-Block Bloom + xxHash64 & LZ4_RAW/TZMB Metadata Decode
// ============================================================================

inline uint64_t SplitBlockRotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t SplitBlockXxHash64Round(uint64_t acc, uint64_t input) noexcept {
    constexpr uint64_t kP1 = 11400714785074694791ULL;
    constexpr uint64_t kP2 = 14029467366897019727ULL;
    acc += input * kP2;
    acc = SplitBlockRotl64(acc, 31);
    acc *= kP1;
    return acc;
}

inline uint64_t SplitBlockXxHash64MergeRound(uint64_t acc, uint64_t val) noexcept {
    constexpr uint64_t kP1 = 11400714785074694791ULL;
    constexpr uint64_t kP4 = 9650029242287828579ULL;
    val = SplitBlockXxHash64Round(0ULL, val);
    acc ^= val;
    acc = acc * kP1 + kP4;
    return acc;
}

// Bit-exact match with extension/src/storage/split_block_bloom.hpp ParquetXxHash64.
inline uint64_t ParquetXxHash64Host(const uint8_t *data, size_t len, uint64_t seed = 0ULL) noexcept {
    constexpr uint64_t kP1 = 11400714785074694791ULL;
    constexpr uint64_t kP2 = 14029467366897019727ULL;
    constexpr uint64_t kP3 = 1609587929392839161ULL;
    constexpr uint64_t kP4 = 9650029242287828579ULL;
    constexpr uint64_t kP5 = 2870177450012600261ULL;
    const uint8_t *p = data;
    const uint8_t *const end = data + len;
    uint64_t h64 = 0ULL;
    if (len >= 32u) {
        const uint8_t *const limit = end - 32u;
        uint64_t v1 = seed + kP1 + kP2;
        uint64_t v2 = seed + kP2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - kP1;
        do {
            v1 = SplitBlockXxHash64Round(v1, ReadU64Le(p)); p += 8;
            v2 = SplitBlockXxHash64Round(v2, ReadU64Le(p)); p += 8;
            v3 = SplitBlockXxHash64Round(v3, ReadU64Le(p)); p += 8;
            v4 = SplitBlockXxHash64Round(v4, ReadU64Le(p)); p += 8;
        } while (p <= limit);
        h64 = SplitBlockRotl64(v1, 1) + SplitBlockRotl64(v2, 7) +
              SplitBlockRotl64(v3, 12) + SplitBlockRotl64(v4, 18);
        h64 = SplitBlockXxHash64MergeRound(h64, v1);
        h64 = SplitBlockXxHash64MergeRound(h64, v2);
        h64 = SplitBlockXxHash64MergeRound(h64, v3);
        h64 = SplitBlockXxHash64MergeRound(h64, v4);
    } else {
        h64 = seed + kP5;
    }
    h64 += static_cast<uint64_t>(len);
    while (p + 8 <= end) {
        const uint64_t k1 = SplitBlockXxHash64Round(0ULL, ReadU64Le(p));
        h64 ^= k1;
        h64 = SplitBlockRotl64(h64, 27) * kP1 + kP4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= static_cast<uint64_t>(ReadU32Le(p)) * kP1;
        h64 = SplitBlockRotl64(h64, 23) * kP2 + kP3;
        p += 4;
    }
    while (p < end) {
        h64 ^= static_cast<uint64_t>(*p) * kP5;
        h64 = SplitBlockRotl64(h64, 11) * kP1;
        ++p;
    }
    h64 ^= h64 >> 33;
    h64 *= kP2;
    h64 ^= h64 >> 29;
    h64 *= kP3;
    h64 ^= h64 >> 32;
    return h64;
}

inline bool SplitBlockBloomCheckHashHost(const uint8_t *blocks_bytes, uint32_t num_blocks,
                                         uint64_t h) noexcept {
    if (!blocks_bytes || num_blocks == 0u) return true;
    static constexpr uint32_t kSalt[8] = {
        0x47b6137bu, 0x44974d91u, 0x8824ad5bu, 0xa2b7289du,
        0x705495c7u, 0x2df1424bu, 0x9efc4947u, 0x5c6bfb31u
    };
    const uint32_t block_idx = static_cast<uint32_t>(
        ((h >> 32u) * static_cast<uint64_t>(num_blocks)) >> 32u);
    const uint32_t key = static_cast<uint32_t>(h);
    const uint8_t *blk = blocks_bytes + static_cast<size_t>(block_idx) * 32u;
    for (int i = 0; i < 8; ++i) {
        const uint32_t word = ReadU32Le(blk + static_cast<size_t>(i) * 4u);
        const uint32_t bit = 1u << ((key * kSalt[i]) >> 27u);
        if ((word & bit) == 0u) return false;
    }
    return true;
}

// Pure header-only LZ4 raw block decompressor (zero external library deps; host-portable).
inline bool DecompressLz4RawBlockHost(const uint8_t *src, size_t src_len,
                                      uint8_t *dst, size_t dst_len) noexcept {
    if (dst_len == 0u) return src_len == 0u;
    if (!src || !dst || src_len == 0u) return false;
    size_t sp = 0u;
    size_t dp = 0u;
    while (sp < src_len) {
        const uint8_t token = src[sp++];
        size_t lit_len = static_cast<size_t>(token >> 4u);
        if (lit_len == 15u) {
            while (true) {
                if (sp >= src_len) return false;
                const uint8_t s = src[sp++];
                lit_len += s;
                if (s != 255u) break;
            }
        }
        if (lit_len > src_len - sp || lit_len > dst_len - dp) return false;
        if (lit_len > 0u) {
            std::memcpy(dst + dp, src + sp, lit_len);
            sp += lit_len;
            dp += lit_len;
        }
        if (sp == src_len) break;
        if (src_len - sp < 2u) return false;
        const size_t offset = static_cast<size_t>(src[sp]) |
                              (static_cast<size_t>(src[sp + 1u]) << 8u);
        sp += 2u;
        if (offset == 0u || offset > dp) return false;
        size_t match_len = static_cast<size_t>(token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            while (true) {
                if (sp >= src_len) return false;
                const uint8_t s = src[sp++];
                match_len += s;
                if (s != 255u) break;
            }
        }
        if (match_len > dst_len - dp) return false;
        size_t mp = dp - offset;
        for (size_t k = 0u; k < match_len; ++k) {
            dst[dp++] = dst[mp++];
        }
    }
    return dp == dst_len;
}

// Pure header-only TZMB metadata blob decompressor (supports NONE and LZ4_RAW blocks).
inline bool DecompressTzmbMetadataHost(uint8_t outer_codec, const uint8_t *src, size_t src_len,
                                       uint8_t *dst, size_t dst_len) noexcept {
    if (dst_len == 0u) return true;
    if (!src || !dst) return false;
    if (outer_codec == TENZZA_CODEC_NONE) {
        if (src_len != dst_len) return false;
        std::memcpy(dst, src, dst_len);
        return true;
    }
    if (src_len < sizeof(TzdbOuterFrameHeader)) return false;
    TzdbOuterFrameHeader fh{};
    std::memcpy(&fh, src, sizeof(fh));
    if (fh.magic != TZDB_OUTER_FRAME_MAGIC || fh.num_blocks == 0u ||
        fh.uncompressed_bytes != dst_len) {
        return false;
    }
    const uint64_t hdr_bytes =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(fh.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_bytes > src_len) return false;
    const size_t pay_avail = src_len - static_cast<size_t>(hdr_bytes);
    const uint8_t *pay_base = src + hdr_bytes;
    size_t out_pos = 0u;
    for (uint32_t b = 0u; b < fh.num_blocks; ++b) {
        TzdbOuterBlockDesc bd{};
        std::memcpy(&bd, src + sizeof(TzdbOuterFrameHeader) +
                             static_cast<size_t>(b) * sizeof(TzdbOuterBlockDesc),
                    sizeof(bd));
        if (static_cast<size_t>(bd.payload_offset) > pay_avail ||
            static_cast<size_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
            static_cast<size_t>(bd.uncompressed_bytes) > dst_len - out_pos) {
            return false;
        }
        const uint8_t *bsrc = pay_base + bd.payload_offset;
        if (bd.codec == TENZZA_CODEC_NONE) {
            if (bd.compressed_bytes != bd.uncompressed_bytes) return false;
            std::memcpy(dst + out_pos, bsrc, bd.uncompressed_bytes);
        } else if (bd.codec == TENZZA_CODEC_LZ4_RAW) {
            if (!DecompressLz4RawBlockHost(bsrc, bd.compressed_bytes, dst + out_pos,
                                           bd.uncompressed_bytes)) {
                return false;
            }
        } else {
            return false;
        }
        out_pos += bd.uncompressed_bytes;
    }
    return out_pos == dst_len;
}

// ============================================================================
// Portable Bloom64 & Sub-Page Stats Predicate Pruning Helpers
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE bool Bloom64MayMatchIntVal(uint64_t bloom64, uint64_t raw_u64) {
    const uint64_t m = BloomMask(Mix64(raw_u64));
    return (bloom64 & m) == m;
}

TENZZA_HD TENZZA_FORCEINLINE bool Bloom64MayMatchVarcharHash(uint64_t bloom64, uint64_t hash64) {
    const uint64_t m = BloomMask(hash64);
    return (bloom64 & m) == m;
}

inline bool EncodeFixedKeyForSkipBloom(int64_t val_i64, double val_f64, uint8_t elem_bytes,
                                       bool is_signed, bool is_floating,
                                       uint8_t out_le[8], size_t &out_len) noexcept {
    out_len = 0u;
    std::memset(out_le, 0, 8u);
    if (is_floating) {
        if (tenzza::common::semantics::IsNaNF64(val_f64)) return false; // NaN -> fail open
        if (elem_bytes == 4u) {
            float fv = tenzza::common::semantics::CanonicalizeF32(static_cast<float>(val_f64));
            if (static_cast<double>(fv) != val_f64) return false;
            std::memcpy(out_le, &fv, 4u);
            out_len = 4u;
            return true;
        }
        if (elem_bytes == 8u) {
            double dv = tenzza::common::semantics::CanonicalizeF64(val_f64);
            std::memcpy(out_le, &dv, 8u);
            out_len = 8u;
            return true;
        }
        return false;
    }
    if (is_signed) {
        if (elem_bytes == 1u) {
            if (val_i64 < -128LL || val_i64 > 127LL) return false;
            const int8_t v = static_cast<int8_t>(val_i64);
            std::memcpy(out_le, &v, 1u);
            out_len = 1u;
            return true;
        }
        if (elem_bytes == 2u) {
            if (val_i64 < -32768LL || val_i64 > 32767LL) return false;
            const int16_t v = static_cast<int16_t>(val_i64);
            std::memcpy(out_le, &v, 2u);
            out_len = 2u;
            return true;
        }
        if (elem_bytes == 4u) {
            if (val_i64 < -2147483648LL || val_i64 > 2147483647LL) return false;
            const int32_t v = static_cast<int32_t>(val_i64);
            std::memcpy(out_le, &v, 4u);
            out_len = 4u;
            return true;
        }
        if (elem_bytes == 8u) {
            std::memcpy(out_le, &val_i64, 8u);
            out_len = 8u;
            return true;
        }
        return false;
    }
    const uint64_t uv = static_cast<uint64_t>(val_i64);
    if (elem_bytes == 1u) {
        if (uv > 0xFFULL) return false;
        out_le[0] = static_cast<uint8_t>(uv);
        out_len = 1u;
        return true;
    }
    if (elem_bytes == 2u) {
        if (uv > 0xFFFFULL) return false;
        const uint16_t v = static_cast<uint16_t>(uv);
        std::memcpy(out_le, &v, 2u);
        out_len = 2u;
        return true;
    }
    if (elem_bytes == 4u) {
        if (uv > 0xFFFFFFFFULL) return false;
        const uint32_t v = static_cast<uint32_t>(uv);
        std::memcpy(out_le, &v, 4u);
        out_len = 4u;
        return true;
    }
    if (elem_bytes == 8u) {
        std::memcpy(out_le, &uv, 8u);
        out_len = 8u;
        return true;
    }
    return false;
}

} // namespace tenzza::common::storage_views::tzdb
