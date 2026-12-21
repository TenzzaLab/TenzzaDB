// SPDX-License-Identifier: Apache-2.0
// Exact Parquet / TZDB shared 256-bit 8-salt Split-Block Bloom Filter + xxHash64 (seed=0).
// Strict -std=c++11 header-only utility.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace duckdb {
namespace tenzza {

inline uint64_t SplitBlockRotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t SplitBlockReadLE64(const uint8_t *p) {
    uint64_t v = 0ULL;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t SplitBlockReadLE32(const uint8_t *p) {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t SplitBlockXxHash64Round(uint64_t acc, uint64_t input) {
    const uint64_t P1 = 11400714785074694791ULL;
    const uint64_t P2 = 14029467366897019727ULL;
    acc += input * P2;
    acc = SplitBlockRotl64(acc, 31);
    acc *= P1;
    return acc;
}

inline uint64_t SplitBlockXxHash64MergeRound(uint64_t acc, uint64_t val) {
    const uint64_t P1 = 11400714785074694791ULL;
    const uint64_t P4 = 9650029242287828579ULL;
    val = SplitBlockXxHash64Round(0ULL, val);
    acc ^= val;
    acc = acc * P1 + P4;
    return acc;
}

// Exact XXH64(data, len, seed=0) as specified by Apache Parquet Bloom Filter spec.
inline uint64_t ParquetXxHash64(const uint8_t *data, size_t len, uint64_t seed = 0ULL) {
    const uint64_t P1 = 11400714785074694791ULL;
    const uint64_t P2 = 14029467366897019727ULL;
    const uint64_t P3 = 1609587929392839161ULL;
    const uint64_t P4 = 9650029242287828579ULL;
    const uint64_t P5 = 2870177450012600261ULL;
    const uint8_t *p = data;
    const uint8_t *const end = data + len;
    uint64_t h64 = 0ULL;
    if (len >= 32u) {
        const uint8_t *const limit = end - 32u;
        uint64_t v1 = seed + P1 + P2;
        uint64_t v2 = seed + P2;
        uint64_t v3 = seed + 0ULL;
        uint64_t v4 = seed - P1;
        do {
            v1 = SplitBlockXxHash64Round(v1, SplitBlockReadLE64(p)); p += 8;
            v2 = SplitBlockXxHash64Round(v2, SplitBlockReadLE64(p)); p += 8;
            v3 = SplitBlockXxHash64Round(v3, SplitBlockReadLE64(p)); p += 8;
            v4 = SplitBlockXxHash64Round(v4, SplitBlockReadLE64(p)); p += 8;
        } while (p <= limit);
        h64 = SplitBlockRotl64(v1, 1) + SplitBlockRotl64(v2, 7) +
              SplitBlockRotl64(v3, 12) + SplitBlockRotl64(v4, 18);
        h64 = SplitBlockXxHash64MergeRound(h64, v1);
        h64 = SplitBlockXxHash64MergeRound(h64, v2);
        h64 = SplitBlockXxHash64MergeRound(h64, v3);
        h64 = SplitBlockXxHash64MergeRound(h64, v4);
    } else {
        h64 = seed + P5;
    }
    h64 += static_cast<uint64_t>(len);
    while (p + 8 <= end) {
        const uint64_t k1 = SplitBlockXxHash64Round(0ULL, SplitBlockReadLE64(p));
        h64 ^= k1;
        h64 = SplitBlockRotl64(h64, 27) * P1 + P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= static_cast<uint64_t>(SplitBlockReadLE32(p)) * P1;
        h64 = SplitBlockRotl64(h64, 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h64 ^= static_cast<uint64_t>(*p) * P5;
        h64 = SplitBlockRotl64(h64, 11) * P1;
        ++p;
    }
    h64 ^= h64 >> 33;
    h64 *= P2;
    h64 ^= h64 >> 29;
    h64 *= P3;
    h64 ^= h64 >> 32;
    return h64;
}

inline void SplitBlockBloomMask(uint32_t key, uint32_t mask_out[8]) {
    static const uint32_t kSalt[8] = {
        0x47b6137bu, 0x44974d91u, 0x8824ad5bu, 0xa2b7289du,
        0x705495c7u, 0x2df1424bu, 0x9efc4947u, 0x5c6bfb31u
    };
    for (int i = 0; i < 8; ++i) {
        mask_out[i] = 1u << ((key * kSalt[i]) >> 27u);
    }
}

// Inserts a 64-bit hash into a Parquet-format Split-Block Bloom bitset (size = num_blocks * 32B).
inline void SplitBlockBloomInsertHash(uint32_t *blocks_u32, uint32_t num_blocks, uint64_t h) {
    if (!blocks_u32 || num_blocks == 0u) {
        return;
    }
    const uint32_t block_idx = static_cast<uint32_t>(
        ((h >> 32u) * static_cast<uint64_t>(num_blocks)) >> 32u);
    uint32_t mask[8];
    SplitBlockBloomMask(static_cast<uint32_t>(h), mask);
    uint32_t *blk = blocks_u32 + static_cast<size_t>(block_idx) * 8u;
    for (int i = 0; i < 8; ++i) {
        blk[i] |= mask[i];
    }
}

// Checks whether a 64-bit hash may exist in a Parquet-format Split-Block Bloom bitset.
inline bool SplitBlockBloomCheckHash(const uint32_t *blocks_u32, uint32_t num_blocks, uint64_t h) {
    if (!blocks_u32 || num_blocks == 0u) {
        return true;
    }
    const uint32_t block_idx = static_cast<uint32_t>(
        ((h >> 32u) * static_cast<uint64_t>(num_blocks)) >> 32u);
    uint32_t mask[8];
    SplitBlockBloomMask(static_cast<uint32_t>(h), mask);
    const uint32_t *blk = blocks_u32 + static_cast<size_t>(block_idx) * 8u;
    for (int i = 0; i < 8; ++i) {
        if ((blk[i] & mask[i]) == 0u) {
            return false;
        }
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
