// SPDX-License-Identifier: Apache-2.0
// Orthogonal 4-Axis Fusion traits (Source x Filter x Transform x Sink),
// mathematically order-preserving 15-byte ShortStrKey128, 32-bit PackedNarrowKey32,
// and portable 64-bit / 256-bit GPU bitmask distinct primitives.
// Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe, zero <cub>/<rocprim>).
#pragma once

#include "runtime/gpu_compat.hpp"
#include "runtime/duckdb_semantics.hpp"

#include <cstdint>

namespace tenzza::fusion {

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
// Layout:
//   hi[63:0]  = bytes[0..7]  in big-endian order (zero-padded past len)
//   lo[63:8]  = bytes[8..14] in big-endian order (zero-padded past len)
//   lo[7:0]   = len (0..15) for non-NULL; 0xFF for NULL sentinel
//
// Order-preservation proof for all byte sequences len in [0, 15] (incl. UTF-8 & embedded '\0'):
//   1. If A and B first differ at index k < min(|A|, |B|), the big-endian byte at k decides <
//      identically to unsigned memcmp.
//   2. If A is a proper prefix of B (|A| < |B|):
//      - If any byte B[|A|..|B|-1] > 0, the first non-zero byte compares > 0 (pad of A), so A < B.
//      - If all bytes B[|A|..|B|-1] == 0, the 15 padded bytes are equal and lo[7:0] compares
//        |A| < |B|, so A < B.
//   3. NULL sentinel has hi=0xFFFFFFFFFFFFFFFF, lo=0xFFFFFFFFFFFFFFFF (lo[7:0]=0xFF > 15),
//      which never collides with any valid string (len <= 15) and sorts strictly last.

inline constexpr uint32_t kShortStrMaxBytes = 15u;
inline constexpr uint8_t kShortStrNullTag = 0xFFu;

struct ShortStrKey128 {
    uint64_t hi;
    uint64_t lo;
};
static_assert(sizeof(ShortStrKey128) == 16u, "ShortStrKey128 must be 16 bytes");

TENZZA_SEM_HD inline ShortStrKey128 MakeShortStrNull() {
    return ShortStrKey128{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
}

TENZZA_SEM_HD inline bool ShortStrKey128IsNull(const ShortStrKey128 &k) {
    return static_cast<uint8_t>(k.lo & 0xFFULL) == kShortStrNullTag;
}

TENZZA_SEM_HD inline uint32_t ShortStrKey128Len(const ShortStrKey128 &k) {
    return static_cast<uint32_t>(k.lo & 0xFFULL);
}

TENZZA_SEM_HD inline bool PackShortStrKey128(const uint8_t *bytes, uint32_t len, bool is_valid,
                                             ShortStrKey128 &out) {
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

TENZZA_SEM_HD inline void UnpackShortStrKey128(const ShortStrKey128 &k, uint8_t out_bytes[15]) {
    const uint32_t len = ShortStrKey128IsNull(k) ? 0u : ShortStrKey128Len(k);
    const uint32_t n_hi = (len < 8u) ? len : 8u;
    for (uint32_t i = 0u; i < n_hi; ++i) {
        out_bytes[i] = static_cast<uint8_t>((k.hi >> (56u - (i * 8u))) & 0xFFULL);
    }
    for (uint32_t i = 8u; i < len && i < kShortStrMaxBytes; ++i) {
        out_bytes[i] = static_cast<uint8_t>((k.lo >> (56u - ((i - 8u) * 8u))) & 0xFFULL);
    }
}

TENZZA_SEM_HD inline bool ShortStrKey128Equal(const ShortStrKey128 &a, const ShortStrKey128 &b) {
    return a.hi == b.hi && a.lo == b.lo;
}

TENZZA_SEM_HD inline bool ShortStrKey128Less(const ShortStrKey128 &a, const ShortStrKey128 &b) {
    return (a.hi != b.hi) ? (a.hi < b.hi) : (a.lo < b.lo);
}

TENZZA_SEM_HD inline uint64_t ShortStrMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

TENZZA_SEM_HD inline uint64_t ShortStrKey128Hash(const ShortStrKey128 &k) {
    return ShortStrMix64(k.hi ^ ShortStrMix64(k.lo));
}

// ============================================================================
// Order- & Equality-Preserving 32-Bit PackedNarrowKey32
// ============================================================================

TENZZA_SEM_HD inline uint32_t PackBiasI8ToU32(int8_t v) {
    return static_cast<uint32_t>(static_cast<uint8_t>(v) ^ 0x80u);
}

TENZZA_SEM_HD inline int8_t UnpackBiasI8FromU32(uint32_t k) {
    return static_cast<int8_t>(static_cast<uint8_t>(k ^ 0x80u));
}

TENZZA_SEM_HD inline uint32_t PackBiasI16ToU32(int16_t v) {
    return static_cast<uint32_t>(static_cast<uint16_t>(v) ^ 0x8000u);
}

TENZZA_SEM_HD inline int16_t UnpackBiasI16FromU32(uint32_t k) {
    return static_cast<int16_t>(static_cast<uint16_t>(k ^ 0x8000u));
}

TENZZA_SEM_HD inline uint32_t PackBiasI32ToU32(int32_t v) {
    return static_cast<uint32_t>(v) ^ 0x80000000u;
}

TENZZA_SEM_HD inline int32_t UnpackBiasI32FromU32(uint32_t k) {
    return static_cast<int32_t>(k ^ 0x80000000u);
}

TENZZA_SEM_HD inline uint32_t PackPairU16ToU32(uint16_t hi16, uint16_t lo16) {
    return (static_cast<uint32_t>(hi16) << 16u) | static_cast<uint32_t>(lo16);
}

TENZZA_SEM_HD inline uint16_t UnpackPairU16Hi(uint32_t packed) {
    return static_cast<uint16_t>(packed >> 16u);
}

TENZZA_SEM_HD inline uint16_t UnpackPairU16Lo(uint32_t packed) {
    return static_cast<uint16_t>(packed & 0xFFFFu);
}

// ============================================================================
// Portable 64-Bit & 256-Bit Bitmask Distinct Primitives (CUDA + ROCm HIP)
// ============================================================================

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ void AtomicOrU64(uint64_t *addr, uint64_t mask) {
    atomicOr(reinterpret_cast<unsigned long long *>(addr),
             static_cast<unsigned long long>(mask));
}
#endif

TENZZA_SEM_HD inline uint32_t PopcountU64(uint64_t x) {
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
__device__ __forceinline__ void BitmaskDistinctSet64(uint64_t *slot_word, uint32_t offset) {
    if (offset < 64u) {
        const uint64_t bit = 1ULL << offset;
        if ((*slot_word & bit) == 0ULL) {
            AtomicOrU64(slot_word, bit);
        }
    }
}

__device__ __forceinline__ void BitmaskDistinctSet256(uint64_t *slot_words4, uint32_t offset) {
    if (offset < 256u) {
        const uint32_t w = offset >> 6u;
        const uint64_t bit = 1ULL << (offset & 63u);
        if ((slot_words4[w] & bit) == 0ULL) {
            AtomicOrU64(slot_words4 + w, bit);
        }
    }
}
#endif

TENZZA_SEM_HD inline uint64_t BitmaskDistinctCount64(uint64_t word) {
    return static_cast<uint64_t>(PopcountU64(word));
}

TENZZA_SEM_HD inline uint64_t BitmaskDistinctCount256(const uint64_t words4[4]) {
    return static_cast<uint64_t>(PopcountU64(words4[0]) + PopcountU64(words4[1]) +
                                 PopcountU64(words4[2]) + PopcountU64(words4[3]));
}

} // namespace tenzza::fusion
