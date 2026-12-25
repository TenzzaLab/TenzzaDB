// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic Orthogonal 4-Axis Fusion traits (Source x Filter x Transform x Sink),
// mathematically order-preserving 15-byte ShortStrKey128, 32-bit PackedNarrowKey32, and
// portable 64-bit / 256-bit bitmask distinct primitives.
// Zero backend GPU runtime headers; device atomics strictly guarded under
// __CUDA_ARCH__ || __HIP_DEVICE_COMPILE__; portable C++20/C++23 host, CUDA, HIP, Metal host.
#pragma once

#include "common/port/gpu_qualifiers.hpp"

#include <cstdint>

namespace tenzza::common::fusion {

enum class FusionSourceAxis : uint8_t {
    kFlat = 0u,
    kFixedComp = 1u,
    kVarcharDict = 2u,
    kVarcharFlat = 3u,
};

enum class FusionFilterAxis : uint8_t {
    kNone = 0u,
    kBitmask = 1u,
    kTinyAluPred = 2u,
    kBloomAndTinyAlu = 3u,
};

enum class FusionTransformAxis : uint8_t {
    kIdentity = 0u,
    kTinyAlu = 1u,
    kShortStrKey128 = 2u,
    kPackedNarrowKey32 = 3u,
};

enum class FusionSinkAxis : uint8_t {
    kMaterializeCol = 0u,
    kBitmaskOut = 1u,
    kAggA0 = 2u,
    kAggA1Smem = 3u,
    kAggA4Global = 4u,
    kAggL2Radix = 5u,
    kAggL2BitmaskDistinct = 6u,
    kAggBivariate = 7u,
    kAggQuantile = 8u,
    kSortTopN = 9u,
    kJoinZeroMat = 10u,
};

// ============================================================================
// Order-Preserving 15-Byte ShortStrKey128
// ============================================================================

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

TENZZA_HD TENZZA_FORCEINLINE uint64_t ShortStrMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t ShortStrKey128Hash(const ShortStrKey128 &k) {
    return ShortStrMix64(k.hi ^ ShortStrMix64(k.lo));
}

// ============================================================================
// Order- & Equality-Preserving 32-Bit PackedNarrowKey32
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE uint32_t PackBiasI8ToU32(int8_t v) {
    return static_cast<uint32_t>(static_cast<uint8_t>(v) ^ 0x80u);
}

TENZZA_HD TENZZA_FORCEINLINE int8_t UnpackBiasI8FromU32(uint32_t k) {
    return static_cast<int8_t>(static_cast<uint8_t>(k ^ 0x80u));
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t PackBiasI16ToU32(int16_t v) {
    return static_cast<uint32_t>(static_cast<uint16_t>(v) ^ 0x8000u);
}

TENZZA_HD TENZZA_FORCEINLINE int16_t UnpackBiasI16FromU32(uint32_t k) {
    return static_cast<int16_t>(static_cast<uint16_t>(k ^ 0x8000u));
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t PackBiasI32ToU32(int32_t v) {
    return static_cast<uint32_t>(v) ^ 0x80000000u;
}

TENZZA_HD TENZZA_FORCEINLINE int32_t UnpackBiasI32FromU32(uint32_t k) {
    return static_cast<int32_t>(k ^ 0x80000000u);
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

// ============================================================================
// Portable 64-Bit & 256-Bit Bitmask Distinct Primitives
// ============================================================================

#if defined(__CUDACC__) || defined(__HIPCC__)
TENZZA_DEV TENZZA_FORCEINLINE void AtomicOrU64(uint64_t *addr, uint64_t mask) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    atomicOr(reinterpret_cast<unsigned long long *>(addr),
             static_cast<unsigned long long>(mask));
#else
    (void)addr;
    (void)mask;
#endif
}
#endif

TENZZA_HD TENZZA_FORCEINLINE uint32_t PopcountU64(uint64_t x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(x)));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

struct BitmaskDistinct256 {
    uint64_t words[4];
};
static_assert(sizeof(BitmaskDistinct256) == 32u, "BitmaskDistinct256 must be 32 bytes");

#if defined(__CUDACC__) || defined(__HIPCC__)
TENZZA_DEV TENZZA_FORCEINLINE void BitmaskDistinctSet64(uint64_t *slot_word, uint32_t offset) {
    if (offset < 64u) {
        const uint64_t bit = 1ULL << offset;
        if ((*slot_word & bit) == 0ULL) {
            AtomicOrU64(slot_word, bit);
        }
    }
}

TENZZA_DEV TENZZA_FORCEINLINE void BitmaskDistinctSet256(uint64_t *slot_words4, uint32_t offset) {
    if (offset < 256u) {
        const uint32_t w = offset >> 6u;
        const uint64_t bit = 1ULL << (offset & 63u);
        if ((slot_words4[w] & bit) == 0ULL) {
            AtomicOrU64(slot_words4 + w, bit);
        }
    }
}
#endif

TENZZA_HD TENZZA_FORCEINLINE uint64_t BitmaskDistinctCount64(uint64_t word) {
    return static_cast<uint64_t>(PopcountU64(word));
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t BitmaskDistinctCount256(const uint64_t words4[4]) {
    return static_cast<uint64_t>(PopcountU64(words4[0]) + PopcountU64(words4[1]) +
                                 PopcountU64(words4[2]) + PopcountU64(words4[3]));
}

} // namespace tenzza::common::fusion
