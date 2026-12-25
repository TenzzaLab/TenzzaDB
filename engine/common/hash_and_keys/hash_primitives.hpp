// SPDX-License-Identifier: Apache-2.0
// Single source of truth for backend-agnostic 64-bit & 128-bit hash primitives:
// SplitMix64, CombineHash64, DuckDB Murmur64/bytes hash, xxHash64 (XXH64), FNV-1a,
// canonical storage HashBytes64/HashBytesDual64, and StreamHash128.
// Portable across pure C++20 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code.
#pragma once

#include "common/port/gpu_qualifiers.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tenzza::common::hash {

inline constexpr uint64_t kDuckDbNullHash = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t kFnv1a64Init = 0xCBF29CE484222325ULL;
inline constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

// ---------------------------------------------------------------------------
// Portable Unaligned Little-Endian Readers & Bit Rotation
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE uint32_t ReadU32Le(const uint8_t *p) {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t ReadU64Le(const uint8_t *p) {
    uint64_t v = 0ULL;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t Rotl64(uint64_t x, uint32_t r) {
    return (x << r) | (x >> (64u - r));
}

// ---------------------------------------------------------------------------
// SplitMix64 & CombineHash64 (Single Source Across Agg / Join / SetOp / Sort)
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t Mix64Avalanche(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t CombineHash64(uint64_t seed, uint64_t v) {
    return SplitMix64(seed ^ (v + 0x9E3779B97F4A7C15ULL + (seed << 6u) + (seed >> 2u)));
}

// ---------------------------------------------------------------------------
// DuckDB 1.3.0 MurmurHash64, CombineHash & Byte-Slice Hash (Bit-Exact Parity)
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE uint64_t MurmurHash64(uint64_t x) {
    x ^= x >> 32u;
    x *= 0xD6E8FEB86659FD93ULL;
    x ^= x >> 32u;
    x *= 0xD6E8FEB86659FD93ULL;
    x ^= x >> 32u;
    return x;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t DuckDbCombineHash64(uint64_t a, uint64_t b) {
    a ^= a >> 32u;
    a *= 0xD6E8FEB86659FD93ULL;
    return a ^ b;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t DuckDbHashBytes64(const uint8_t *ptr, uint32_t len) {
    uint64_t h = 0xE17A1465ULL ^ (static_cast<uint64_t>(len) * 0xC6A4A7935BD1E995ULL);
    uint32_t pos = 0u;
    for (; pos + 8u <= len; pos += 8u) {
        h ^= ReadU64Le(ptr + pos);
        h *= 0xD6E8FEB86659FD93ULL;
    }
    const uint32_t rem = len - pos;
    if (rem > 0u) {
        uint64_t hr = 0ULL;
        for (uint32_t k = 0u; k < rem; ++k) {
            hr |= static_cast<uint64_t>(ptr[pos + k]) << (k << 3u);
        }
        h ^= hr;
        h *= 0xD6E8FEB86659FD93ULL;
    }
    return MurmurHash64(h);
}

// ---------------------------------------------------------------------------
// Canonical xxHash64 (XXH64) over Byte Spans & 64-Bit Scalars
// ---------------------------------------------------------------------------

namespace detail {

inline constexpr uint64_t kXxhPrime1 = 0x9E3779B185EBCA87ULL;
inline constexpr uint64_t kXxhPrime2 = 0xC2B2AE3D27D4EB4FULL;
inline constexpr uint64_t kXxhPrime3 = 0x165667B19E3779F9ULL;
inline constexpr uint64_t kXxhPrime4 = 0x85EBCA77C2B2AE63ULL;
inline constexpr uint64_t kXxhPrime5 = 0x27D4EB2F165667C5ULL;

TENZZA_HD TENZZA_FORCEINLINE uint64_t Xxh64Round(uint64_t acc, uint64_t input) {
    acc += input * kXxhPrime2;
    acc = Rotl64(acc, 31u);
    acc *= kXxhPrime1;
    return acc;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t Xxh64MergeRound(uint64_t acc, uint64_t val) {
    val = Xxh64Round(0ULL, val);
    acc ^= val;
    acc = acc * kXxhPrime1 + kXxhPrime4;
    return acc;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t Xxh64Avalanche(uint64_t h) {
    h ^= h >> 33u;
    h *= kXxhPrime2;
    h ^= h >> 29u;
    h *= kXxhPrime3;
    h ^= h >> 32u;
    return h;
}

} // namespace detail

TENZZA_HD TENZZA_FORCEINLINE uint64_t XxHash64(const uint8_t *data, size_t len,
                                               uint64_t seed = 0ULL) {
    size_t pos = 0u;
    uint64_t h64 = 0ULL;
    if (len >= 32u) {
        uint64_t v1 = seed + detail::kXxhPrime1 + detail::kXxhPrime2;
        uint64_t v2 = seed + detail::kXxhPrime2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - detail::kXxhPrime1;
        do {
            v1 = detail::Xxh64Round(v1, ReadU64Le(data + pos));
            v2 = detail::Xxh64Round(v2, ReadU64Le(data + pos + 8u));
            v3 = detail::Xxh64Round(v3, ReadU64Le(data + pos + 16u));
            v4 = detail::Xxh64Round(v4, ReadU64Le(data + pos + 24u));
            pos += 32u;
        } while (pos + 32u <= len);
        h64 = Rotl64(v1, 1u) + Rotl64(v2, 7u) + Rotl64(v3, 12u) + Rotl64(v4, 18u);
        h64 = detail::Xxh64MergeRound(h64, v1);
        h64 = detail::Xxh64MergeRound(h64, v2);
        h64 = detail::Xxh64MergeRound(h64, v3);
        h64 = detail::Xxh64MergeRound(h64, v4);
    } else {
        h64 = seed + detail::kXxhPrime5;
    }
    h64 += static_cast<uint64_t>(len);
    while (pos + 8u <= len) {
        h64 ^= detail::Xxh64Round(0ULL, ReadU64Le(data + pos));
        h64 = Rotl64(h64, 27u) * detail::kXxhPrime1 + detail::kXxhPrime4;
        pos += 8u;
    }
    if (pos + 4u <= len) {
        h64 ^= static_cast<uint64_t>(ReadU32Le(data + pos)) * detail::kXxhPrime1;
        h64 = Rotl64(h64, 23u) * detail::kXxhPrime2 + detail::kXxhPrime3;
        pos += 4u;
    }
    while (pos < len) {
        h64 ^= static_cast<uint64_t>(data[pos]) * detail::kXxhPrime5;
        h64 = Rotl64(h64, 11u) * detail::kXxhPrime1;
        ++pos;
    }
    return detail::Xxh64Avalanche(h64);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t XxHash64U64(uint64_t x, uint64_t seed = 0ULL) {
    uint64_t h64 = seed + detail::kXxhPrime5 + 8ULL;
    h64 ^= detail::Xxh64Round(0ULL, x);
    h64 = Rotl64(h64, 27u) * detail::kXxhPrime1 + detail::kXxhPrime4;
    return detail::Xxh64Avalanche(h64);
}

// ---------------------------------------------------------------------------
// FNV-1a, Storage Canonical HashBytes64/Dual64, & StreamHash128
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE uint64_t Fnv1aMixByte(uint64_t h, uint8_t b) {
    h ^= static_cast<uint64_t>(b);
    return h * kFnv1a64Prime;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t Fnv1aHashBytes64(const uint8_t *ptr, uint32_t len) {
    uint64_t h = kFnv1a64Init;
    for (uint32_t i = 0u; i < len; ++i) {
        h = Fnv1aMixByte(h, ptr[i]);
    }
    return h;
}

// Canonical non-zero 64-bit storage/dictionary hash matching tl_runtime & tzdb_codec bit-for-bit.
TENZZA_HD TENZZA_FORCEINLINE uint64_t HashBytes64(const uint8_t *bytes, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = 0u;
    while (pos + 8u <= len) {
        h ^= ReadU64Le(bytes + pos);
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

TENZZA_HD TENZZA_FORCEINLINE void HashBytesDual64(const uint8_t *p, uint32_t len,
                                                  uint64_t &h1_out, uint64_t &h2_out) {
    uint64_t h1 = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint64_t h2 = 0xD6E8FEB86659FD93ULL ^ (static_cast<uint64_t>(len) * 0x94D049BB133111EBULL);
    uint32_t pos = 0u;
    while (pos + 8u <= len) {
        const uint64_t w = ReadU64Le(p + pos);
        h1 ^= w;
        h1 *= 0x9E3779B185EBCA87ULL;
        h1 ^= h1 >> 31u;
        h2 ^= (w + 0x517CC1B727220A95ULL);
        h2 *= 0xC2B2AE3D27D4EB4FULL;
        h2 ^= h2 >> 29u;
        pos += 8u;
    }
    uint64_t tail = 0ULL;
    for (uint32_t shift = 0u; pos < len; ++pos, shift += 8u) {
        tail |= static_cast<uint64_t>(p[pos]) << shift;
    }
    h1 ^= tail;
    h1 *= 0xFF51AFD7ED558CCDULL;
    h1 ^= h1 >> 33u;
    h1 *= 0xC4CEB9FE1A85EC53ULL;
    h1 ^= h1 >> 33u;
    h2 ^= tail * 0x165667B19E3779F9ULL;
    h2 *= 0x94D049BB133111EBULL;
    h2 ^= h2 >> 31u;
    h1_out = h1;
    h2_out = h2;
}

// Encoding-invariant 128-bit streaming VARCHAR fingerprint (matches agg_distinct_hash_helpers).
struct StreamHash128 {
    uint64_t s0 = 0x243F6A8885A308D3ULL;
    uint64_t s1 = 0x9E3779B97F4A7C15ULL;
    uint64_t pending = 0ULL;
    uint32_t pbytes = 0u;
    uint32_t total_len = 0u;

    TENZZA_HD TENZZA_FORCEINLINE void MixWord(uint64_t w) {
        s0 = SplitMix64(s0 ^ w);
        s1 = SplitMix64(s1 ^ (w * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL));
    }

    TENZZA_HD TENZZA_FORCEINLINE void PushByte(uint8_t b) {
        pending |= static_cast<uint64_t>(b) << (pbytes * 8u);
        ++pbytes;
        ++total_len;
        if (pbytes == 8u) {
            MixWord(pending);
            pending = 0ULL;
            pbytes = 0u;
        }
    }

    TENZZA_HD TENZZA_FORCEINLINE void PushBytes(const uint8_t *p, uint32_t n) {
        uint32_t i = 0u;
        while (i < n && pbytes != 0u) PushByte(p[i++]);
        while (i + 8u <= n) {
            MixWord(ReadU64Le(p + i));
            i += 8u;
            total_len += 8u;
        }
        while (i < n) PushByte(p[i++]);
    }

    TENZZA_HD TENZZA_FORCEINLINE void PushSymbol(uint64_t w, uint32_t sym_len) {
        if (sym_len == 0u) return;
        if (sym_len > 8u) sym_len = 8u;
        if (sym_len < 8u) w &= (1ULL << (sym_len << 3u)) - 1ULL;
        pending |= (w << (pbytes << 3u));
        total_len += sym_len;
        if (pbytes + sym_len >= 8u) {
            MixWord(pending);
            const uint32_t consumed = 8u - pbytes;
            pending = (consumed < 8u && consumed < sym_len) ? (w >> (consumed << 3u)) : 0ULL;
            pbytes = sym_len - consumed;
        } else {
            pbytes += sym_len;
        }
    }

    TENZZA_HD TENZZA_FORCEINLINE void Finish(uint64_t &h_a, uint64_t &h_b) const {
        uint64_t a = s0;
        uint64_t b = s1;
        if (pbytes != 0u) {
            a = SplitMix64(a ^ pending);
            b = SplitMix64(b ^ (pending * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL));
        }
        const uint64_t lmix = static_cast<uint64_t>(total_len) * 0xD1B54A32D192ED03ULL;
        h_a = SplitMix64(a ^ lmix ^ (b >> 17u));
        h_b = SplitMix64(b ^ (lmix * 0x94D049BB133111EBULL) ^ (a << 13u));
        if (h_a == 0ULL) h_a = 1ULL;
    }
};

} // namespace tenzza::common::hash
