// SPDX-License-Identifier: Apache-2.0
// Inline DuckDB 1.3.0 semantic parity library for GPU & host expression/string/aggregation engines.
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and host C++20/C++23 compilers.
#ifndef TENZZA_RUNTIME_DUCKDB_SEMANTICS_HPP
#define TENZZA_RUNTIME_DUCKDB_SEMANTICS_HPP

#include "tenzza_primitives_api.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "runtime/gpu_compat.hpp"
#define TENZZA_SEM_HD __host__ __device__
#define TENZZA_SEM_DEV __device__
#define TENZZA_SEM_INLINE __forceinline__
#else
#define TENZZA_SEM_HD
#define TENZZA_SEM_DEV
#define TENZZA_SEM_INLINE inline
#endif

namespace tenzza::runtime::semantics {

// ---------------------------------------------------------------------------
// Bit-exact IEEE-754 Float/Double Helpers (Canonical NaN > +Inf, -0.0 == +0.0)
// ---------------------------------------------------------------------------

TENZZA_SEM_HD inline uint32_t FloatToBits(float v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(v);
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

TENZZA_SEM_HD inline float BitsToFloat(uint32_t bits) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

TENZZA_SEM_HD inline uint64_t DoubleToBits(double v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint64_t>(__double_as_longlong(v));
#else
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

TENZZA_SEM_HD inline double BitsToDouble(uint64_t bits) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __longlong_as_double(static_cast<long long>(bits));
#else
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

TENZZA_SEM_HD inline bool IsNaNF32(float v) {
    const uint32_t b = FloatToBits(v);
    return ((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u);
}

TENZZA_SEM_HD inline bool IsNaNF64(double v) {
    const uint64_t b = DoubleToBits(v);
    return ((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
           ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL);
}

// Canonicalizes any NaN to quiet-NaN and -0.0 to +0.0.
TENZZA_SEM_HD inline float CanonicalizeF32(float v) {
    const uint32_t b = FloatToBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) {
        return BitsToFloat(0x7FC00000u);
    }
    if ((b & 0x7FFFFFFFu) == 0u) {
        return 0.0f;
    }
    return v;
}

TENZZA_SEM_HD inline double CanonicalizeF64(double v) {
    const uint64_t b = DoubleToBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
        ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) {
        return BitsToDouble(0x7FF8000000000000ULL);
    }
    if ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
        return 0.0;
    }
    return v;
}

// Canonicalizes any NaN to quiet-NaN while preserving IEEE-754 signed zero (-0.0 vs +0.0).
TENZZA_SEM_HD inline float CanonicalizeNaNF32(float v) {
    const uint32_t b = FloatToBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) {
        return BitsToFloat(0x7FC00000u);
    }
    return v;
}

TENZZA_SEM_HD inline double CanonicalizeNaNF64(double v) {
    const uint64_t b = DoubleToBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
        ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) {
        return BitsToDouble(0x7FF8000000000000ULL);
    }
    return v;
}

// Unsigned total-order keys matching DuckDB 1.3.0: -Inf < finite < +Inf < canonical NaN; -0.0 == +0.0.
TENZZA_SEM_HD inline uint32_t FloatTotalOrderKey(float v) {
    uint32_t b = FloatToBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) {
        return 0xFFFFFFFFu;
    }
    if ((b & 0x7FFFFFFFu) == 0u) {
        b = 0u;
    }
    const uint32_t mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

TENZZA_SEM_HD inline uint64_t DoubleTotalOrderKey(double v) {
    uint64_t b = DoubleToBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
        ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) {
        return 0xFFFFFFFFFFFFFFFFULL;
    }
    if ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
        b = 0ULL;
    }
    const uint64_t mask =
        (b & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return b ^ mask;
}

// Lossless sign-preserving total-order keys for MIN/MAX/QUANTILE:
// -Inf < negative < -0.0 (0x7FFF...) < +0.0 (0x8000...) < positive < +Inf < canonical NaN.
TENZZA_SEM_HD inline uint32_t FloatSignPreservingOrderKey(float v) {
    const uint32_t b = FloatToBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) {
        return 0xFFFFFFFFu;
    }
    const uint32_t mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

TENZZA_SEM_HD inline uint64_t DoubleSignPreservingOrderKey(double v) {
    const uint64_t b = DoubleToBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
        ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) {
        return 0xFFFFFFFFFFFFFFFFULL;
    }
    const uint64_t mask =
        (b & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return b ^ mask;
}

// Unified canonical total-order encode/decode (single source of truth across host & GPU).
TENZZA_SEM_HD TENZZA_SEM_INLINE uint32_t FloatToCanonicalOrderKey(float v) {
    return FloatTotalOrderKey(v);
}

TENZZA_SEM_HD TENZZA_SEM_INLINE uint64_t DoubleToCanonicalOrderKey(double v) {
    return DoubleTotalOrderKey(v);
}

TENZZA_SEM_HD TENZZA_SEM_INLINE float CanonicalOrderKeyToFloat(uint32_t key) {
    if (key == 0xFFFFFFFFu) {
        return BitsToFloat(0x7FC00000u);
    }
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return BitsToFloat(key ^ mask);
}

TENZZA_SEM_HD TENZZA_SEM_INLINE double CanonicalOrderKeyToDouble(uint64_t key) {
    if (key == 0xFFFFFFFFFFFFFFFFULL) {
        return BitsToDouble(0x7FF8000000000000ULL);
    }
    const uint64_t mask =
        (key & 0x8000000000000000ULL) ? 0x8000000000000000ULL : 0xFFFFFFFFFFFFFFFFULL;
    return BitsToDouble(key ^ mask);
}

// Signed-zero / hash / sign-preserving order-key bit helpers (immune to fast-math/FMA flags).
TENZZA_SEM_HD TENZZA_SEM_INLINE float NegZeroF32() {
    return BitsToFloat(0x80000000u);
}

TENZZA_SEM_HD TENZZA_SEM_INLINE double NegZeroF64() {
    return BitsToDouble(0x8000000000000000ULL);
}

TENZZA_SEM_HD TENZZA_SEM_INLINE bool IsNegZeroF32Bits(uint32_t b) {
    return b == 0x80000000u;
}

TENZZA_SEM_HD TENZZA_SEM_INLINE bool IsNegZeroF64Bits(uint64_t b) {
    return b == 0x8000000000000000ULL;
}

TENZZA_SEM_HD TENZZA_SEM_INLINE bool IsZeroF32Bits(uint32_t b) {
    return (b & 0x7FFFFFFFu) == 0u;
}

TENZZA_SEM_HD TENZZA_SEM_INLINE bool IsZeroF64Bits(uint64_t b) {
    return (b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL;
}

TENZZA_SEM_HD TENZZA_SEM_INLINE float CanonicalizeSignedZeroDev(float v) {
    return IsNegZeroF32Bits(FloatToBits(v)) ? 0.0f : v;
}

TENZZA_SEM_HD TENZZA_SEM_INLINE double CanonicalizeSignedZeroDev(double v) {
    return IsNegZeroF64Bits(DoubleToBits(v)) ? 0.0 : v;
}

TENZZA_SEM_HD TENZZA_SEM_INLINE uint32_t CanonicalizeFloatHashBits32(uint32_t b) {
    return FloatToBits(CanonicalizeF32(BitsToFloat(b)));
}

TENZZA_SEM_HD TENZZA_SEM_INLINE uint64_t CanonicalizeFloatHashBits64(uint64_t b) {
    return DoubleToBits(CanonicalizeF64(BitsToDouble(b)));
}

TENZZA_SEM_HD TENZZA_SEM_INLINE uint64_t CanonicalizeSignPreservingOrderKey64(int32_t dt,
                                                                              uint64_t k) {
    if (dt == TENZZA_DTYPE_F32 && k == 0x7FFFFFFFULL) return 0x80000000ULL;
    if (dt == TENZZA_DTYPE_F64 && k == 0x7FFFFFFFFFFFFFFFULL) return 0x8000000000000000ULL;
    return k;
}

TENZZA_SEM_HD TENZZA_SEM_INLINE bool IsZeroOrderKey64(int32_t dt, uint64_t k) {
    if (dt == TENZZA_DTYPE_F32) return k == 0x7FFFFFFFULL || k == 0x80000000ULL;
    if (dt == TENZZA_DTYPE_F64) {
        return k == 0x7FFFFFFFFFFFFFFFULL || k == 0x8000000000000000ULL;
    }
    return false;
}

TENZZA_SEM_HD TENZZA_SEM_INLINE uint64_t SignPreservingZeroOrderKey64(int32_t dt, bool is_neg0) {
    if (dt == TENZZA_DTYPE_F32) return is_neg0 ? 0x7FFFFFFFULL : 0x80000000ULL;
    return is_neg0 ? 0x7FFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
}

template <typename T>
struct CanonicalKeyCodec;

template <>
struct CanonicalKeyCodec<int8_t> {
    using KeyType = uint8_t;
    static constexpr uint8_t kSignBit = 0x80u;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint8_t Encode(int8_t v) {
        return static_cast<uint8_t>(static_cast<uint8_t>(v) ^ kSignBit);
    }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static int8_t Decode(uint8_t k) {
        return static_cast<int8_t>(static_cast<uint8_t>(k ^ kSignBit));
    }
};

template <>
struct CanonicalKeyCodec<int16_t> {
    using KeyType = uint16_t;
    static constexpr uint16_t kSignBit = 0x8000u;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint16_t Encode(int16_t v) {
        return static_cast<uint16_t>(static_cast<uint16_t>(v) ^ kSignBit);
    }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static int16_t Decode(uint16_t k) {
        return static_cast<int16_t>(static_cast<uint16_t>(k ^ kSignBit));
    }
};

template <>
struct CanonicalKeyCodec<int32_t> {
    using KeyType = uint32_t;
    static constexpr uint32_t kSignBit = 0x80000000u;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint32_t Encode(int32_t v) {
        return static_cast<uint32_t>(v) ^ kSignBit;
    }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static int32_t Decode(uint32_t k) {
        return static_cast<int32_t>(k ^ kSignBit);
    }
};

template <>
struct CanonicalKeyCodec<int64_t> {
    using KeyType = uint64_t;
    static constexpr uint64_t kSignBit = 0x8000000000000000ULL;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t Encode(int64_t v) {
        return static_cast<uint64_t>(v) ^ kSignBit;
    }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static int64_t Decode(uint64_t k) {
        return static_cast<int64_t>(k ^ kSignBit);
    }
};

template <>
struct CanonicalKeyCodec<uint8_t> {
    using KeyType = uint8_t;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint8_t Encode(uint8_t v) { return v; }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint8_t Decode(uint8_t k) { return k; }
};

template <>
struct CanonicalKeyCodec<uint16_t> {
    using KeyType = uint16_t;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint16_t Encode(uint16_t v) { return v; }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint16_t Decode(uint16_t k) { return k; }
};

template <>
struct CanonicalKeyCodec<uint32_t> {
    using KeyType = uint32_t;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint32_t Encode(uint32_t v) { return v; }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint32_t Decode(uint32_t k) { return k; }
};

template <>
struct CanonicalKeyCodec<uint64_t> {
    using KeyType = uint64_t;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t Encode(uint64_t v) { return v; }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t Decode(uint64_t k) { return k; }
};

template <>
struct CanonicalKeyCodec<bool> {
    using KeyType = uint8_t;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint8_t Encode(bool v) { return v ? 1u : 0u; }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static bool Decode(uint8_t k) { return k != 0u; }
};

template <>
struct CanonicalKeyCodec<float> {
    using KeyType = uint32_t;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint32_t Encode(float v) {
        return FloatToCanonicalOrderKey(v);
    }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static float Decode(uint32_t k) {
        return CanonicalOrderKeyToFloat(k);
    }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint32_t EncodeSignPreserving(float v) {
        return FloatSignPreservingOrderKey(v);
    }
};

template <>
struct CanonicalKeyCodec<double> {
    using KeyType = uint64_t;
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t Encode(double v) {
        return DoubleToCanonicalOrderKey(v);
    }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static double Decode(uint64_t k) {
        return CanonicalOrderKeyToDouble(k);
    }
    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t EncodeSignPreserving(double v) {
        return DoubleSignPreservingOrderKey(v);
    }
};

// Deterministic first-seen signed-zero metadata tag for MIN/MAX across agg, join, window, and RA.
struct MinMaxZeroTag {
    static constexpr uint64_t kRowMax = 0x3FFFFFFFFFFFFFFFULL;
    static constexpr uint64_t kCanonZeroF32Key = 0x80000000ULL;
    static constexpr uint64_t kCanonZeroF64Key = 0x8000000000000000ULL;

    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t Make(uint64_t row_id, bool is_neg_zero) {
        const uint64_t inv = kRowMax - (row_id & kRowMax);
        return (inv << 2u) | (is_neg_zero ? 3ULL : 2ULL);
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t FromF32(
        float v, uint64_t row_id, uint64_t non_zero_default = 1ULL) {
        const uint32_t bits = FloatToBits(v);
        if (IsZeroF32Bits(bits)) {
            return Make(row_id, IsNegZeroF32Bits(bits));
        }
        return non_zero_default;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t FromF64(
        double v, uint64_t row_id, uint64_t non_zero_default = 1ULL) {
        const uint64_t bits = DoubleToBits(v);
        if (IsZeroF64Bits(bits)) {
            return Make(row_id, IsNegZeroF64Bits(bits));
        }
        return non_zero_default;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t FromScalarBits(
        int32_t dt, uint64_t raw, uint64_t row_id, uint64_t non_zero_default = 1ULL) {
        if (dt == TENZZA_DTYPE_F32) {
            const uint32_t bits = static_cast<uint32_t>(raw);
            if (IsZeroF32Bits(bits)) {
                return Make(row_id, IsNegZeroF32Bits(bits));
            }
        } else if (dt == TENZZA_DTYPE_F64) {
            if (IsZeroF64Bits(raw)) {
                return Make(row_id, IsNegZeroF64Bits(raw));
            }
        }
        return non_zero_default;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static bool HasZero(uint64_t tag) {
        return tag >= 2ULL;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static bool IsNegZero(uint64_t tag) {
        return tag >= 2ULL && (tag & 1ULL) != 0ULL;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static bool IsFirstSeenNegZeroForKey(
        int32_t dt, uint64_t canon_key, uint64_t tag) {
        if (!IsNegZero(tag)) return false;
        if (dt == TENZZA_DTYPE_F32) return canon_key == kCanonZeroF32Key;
        if (dt == TENZZA_DTYPE_F64) return canon_key == kCanonZeroF64Key;
        return false;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t WindowStateTag(
        int32_t dt, const void *data, uint64_t row) {
        if (dt == TENZZA_DTYPE_F32 &&
            IsNegZeroF32Bits(FloatToBits(static_cast<const float *>(data)[row]))) {
            return 3ULL;
        }
        if (dt == TENZZA_DTYPE_F64 &&
            IsNegZeroF64Bits(DoubleToBits(static_cast<const double *>(data)[row]))) {
            return 3ULL;
        }
        return 1ULL;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static bool DecodeWindowNegZero(
        void *dst, int32_t dt, uint64_t row, uint64_t has_val_tag) {
        if ((has_val_tag & 2ULL) != 0ULL) {
            if (dt == TENZZA_DTYPE_F32) {
                static_cast<float *>(dst)[row] = NegZeroF32();
                return true;
            }
            if (dt == TENZZA_DTYPE_F64) {
                static_cast<double *>(dst)[row] = NegZeroF64();
                return true;
            }
        }
        return false;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static uint64_t PackWindowHashZeroRow(
        int32_t dt, const void *data, uint64_t row) {
        uint64_t is_neg0 = 0ULL;
        if (dt == TENZZA_DTYPE_F32) {
            is_neg0 =
                IsNegZeroF32Bits(FloatToBits(static_cast<const float *>(data)[row])) ? 1ULL : 0ULL;
        } else if (dt == TENZZA_DTYPE_F64) {
            is_neg0 =
                IsNegZeroF64Bits(DoubleToBits(static_cast<const double *>(data)[row])) ? 1ULL : 0ULL;
        }
        return (row << 1u) | is_neg0;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static bool IsWindowHashNegZero(
        int32_t dt, uint64_t key, uint64_t zpack) {
        if (zpack == 0xFFFFFFFFFFFFFFFFULL || (zpack & 1ULL) == 0ULL) return false;
        if (dt == TENZZA_DTYPE_F32) return key == kCanonZeroF32Key;
        if (dt == TENZZA_DTYPE_F64) return key == kCanonZeroF64Key;
        return false;
    }

    TENZZA_SEM_HD TENZZA_SEM_INLINE static void CombineLocalSignPreserving(
        bool is_min, int32_t dt, uint64_t &dst_lo, uint64_t &dst_tag,
        uint64_t cand_lo, uint64_t cand_tag) {
        if (cand_tag > dst_tag) dst_tag = cand_tag;
        if (dt != TENZZA_DTYPE_F32 && dt != TENZZA_DTYPE_F64) {
            if (is_min ? (cand_lo < dst_lo) : (cand_lo > dst_lo)) dst_lo = cand_lo;
            return;
        }
        const uint64_t ck = CanonicalizeSignPreservingOrderKey64(dt, cand_lo);
        const uint64_t dk = CanonicalizeSignPreservingOrderKey64(dt, dst_lo);
        if (is_min ? (ck < dk) : (ck > dk)) {
            dst_lo = (IsZeroOrderKey64(dt, cand_lo) && HasZero(dst_tag))
                         ? SignPreservingZeroOrderKey64(dt, IsNegZero(dst_tag))
                         : cand_lo;
        } else if (ck == dk && IsZeroOrderKey64(dt, dk) && HasZero(dst_tag)) {
            dst_lo = SignPreservingZeroOrderKey64(dt, IsNegZero(dst_tag));
        }
    }
};

// Left-biased MIN/MAX combiner preserving first-seen -0.0 vs +0.0 across scan/RMQ/segment-tree.
template <bool IsMin>
struct FirstSeenMinMaxCombiner {
    template <typename StateT>
    TENZZA_SEM_HD TENZZA_SEM_INLINE StateT operator()(const StateT &a, const StateT &b) const {
        if (a.has_val == 0ULL) return b;
        if (b.has_val == 0ULL) return a;
        if constexpr (IsMin) {
            return (a.val <= b.val) ? a : b;
        } else {
            return (a.val >= b.val) ? a : b;
        }
    }
};

// DuckDB 1.3.0 equality & comparison (NaN == NaN, -0.0 == +0.0, NaN > +Inf).
TENZZA_SEM_HD inline bool FloatEqDuckDB(float a, float b) {
    return FloatTotalOrderKey(a) == FloatTotalOrderKey(b);
}

TENZZA_SEM_HD inline bool DoubleEqDuckDB(double a, double b) {
    return DoubleTotalOrderKey(a) == DoubleTotalOrderKey(b);
}

TENZZA_SEM_HD inline bool FloatLtDuckDB(float a, float b) {
    return FloatTotalOrderKey(a) < FloatTotalOrderKey(b);
}

TENZZA_SEM_HD inline bool DoubleLtDuckDB(double a, double b) {
    return DoubleTotalOrderKey(a) < DoubleTotalOrderKey(b);
}

TENZZA_SEM_HD inline float FloatMinDuckDB(float a, float b) {
    return FloatLtDuckDB(b, a) ? CanonicalizeNaNF32(b) : CanonicalizeNaNF32(a);
}

TENZZA_SEM_HD inline float FloatMaxDuckDB(float a, float b) {
    return FloatLtDuckDB(a, b) ? CanonicalizeNaNF32(b) : CanonicalizeNaNF32(a);
}

TENZZA_SEM_HD inline double DoubleMinDuckDB(double a, double b) {
    return DoubleLtDuckDB(b, a) ? CanonicalizeNaNF64(b) : CanonicalizeNaNF64(a);
}

TENZZA_SEM_HD inline double DoubleMaxDuckDB(double a, double b) {
    return DoubleLtDuckDB(a, b) ? CanonicalizeNaNF64(b) : CanonicalizeNaNF64(a);
}

// ---------------------------------------------------------------------------
// Checked Signed Integer Arithmetic (INT32 / INT64 / INT128 + Overflow Flag)
// ---------------------------------------------------------------------------

struct SignedI128 {
    uint64_t lo;
    int64_t hi;
};

TENZZA_SEM_HD inline SignedI128 MakeI128FromI64(int64_t v) {
    SignedI128 r;
    r.lo = static_cast<uint64_t>(v);
    r.hi = (v < 0) ? -1LL : 0LL;
    return r;
}

TENZZA_SEM_HD inline bool CheckedAddI32(int32_t a, int32_t b, int32_t &out) {
    const int64_t wide = static_cast<int64_t>(a) + static_cast<int64_t>(b);
    if (wide < static_cast<int64_t>(INT32_MIN) || wide > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(wide);
    return true;
}

TENZZA_SEM_HD inline bool CheckedSubI32(int32_t a, int32_t b, int32_t &out) {
    const int64_t wide = static_cast<int64_t>(a) - static_cast<int64_t>(b);
    if (wide < static_cast<int64_t>(INT32_MIN) || wide > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(wide);
    return true;
}

TENZZA_SEM_HD inline bool CheckedMulI32(int32_t a, int32_t b, int32_t &out) {
    const int64_t wide = static_cast<int64_t>(a) * static_cast<int64_t>(b);
    if (wide < static_cast<int64_t>(INT32_MIN) || wide > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(wide);
    return true;
}

TENZZA_SEM_HD inline bool CheckedAddI64(int64_t a, int64_t b, int64_t &out) {
    if ((b > 0 && a > (INT64_MAX - b)) || (b < 0 && a < (INT64_MIN - b))) {
        return false;
    }
    out = static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
    return true;
}

TENZZA_SEM_HD inline bool CheckedSubI64(int64_t a, int64_t b, int64_t &out) {
    if ((b < 0 && a > (INT64_MAX + b)) || (b > 0 && a < (INT64_MIN + b))) {
        return false;
    }
    out = static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
    return true;
}

TENZZA_SEM_HD inline bool CheckedMulI64(int64_t a, int64_t b, int64_t &out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if ((a == INT64_MIN && b == -1) || (b == INT64_MIN && a == -1)) {
        return false;
    }
    const bool neg = (a < 0) ^ (b < 0);
    const uint64_t ua =
        (a < 0) ? (static_cast<uint64_t>(-(a + 1)) + 1ULL) : static_cast<uint64_t>(a);
    const uint64_t ub =
        (b < 0) ? (static_cast<uint64_t>(-(b + 1)) + 1ULL) : static_cast<uint64_t>(b);
    const uint64_t limit = neg ? (static_cast<uint64_t>(INT64_MAX) + 1ULL)
                               : static_cast<uint64_t>(INT64_MAX);
    if (ua > limit / ub) {
        return false;
    }
    const uint64_t prod = ua * ub;
    out = neg ? static_cast<int64_t>(0ULL - prod) : static_cast<int64_t>(prod);
    return true;
}

TENZZA_SEM_HD inline bool CheckedNegI64(int64_t a, int64_t &out) {
    if (a == INT64_MIN) {
        return false;
    }
    out = -a;
    return true;
}

TENZZA_SEM_HD inline bool CheckedAddI128(SignedI128 a, SignedI128 b, SignedI128 &out) {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
    const uint64_t hi_u = static_cast<uint64_t>(a.hi) + static_cast<uint64_t>(b.hi) + carry;
    const int64_t hi = static_cast<int64_t>(hi_u);
    const bool sa = (a.hi < 0);
    const bool sb = (b.hi < 0);
    const bool sr = (hi < 0);
    if ((sa == sb) && (sr != sa)) {
        return false;
    }
    out.lo = lo;
    out.hi = hi;
    return true;
}

TENZZA_SEM_HD inline bool CheckedNegI128(SignedI128 a, SignedI128 &out) {
    if (a.hi == INT64_MIN && a.lo == 0ULL) {
        return false;
    }
    const uint64_t lo = ~a.lo + 1ULL;
    const uint64_t carry = (lo == 0ULL) ? 1ULL : 0ULL;
    out.lo = lo;
    out.hi = static_cast<int64_t>(static_cast<uint64_t>(~a.hi) + carry);
    return true;
}

TENZZA_SEM_HD inline bool CheckedSubI128(SignedI128 a, SignedI128 b, SignedI128 &out) {
    const uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    const uint64_t lo = a.lo - b.lo;
    const uint64_t hi_u = static_cast<uint64_t>(a.hi) - static_cast<uint64_t>(b.hi) - borrow;
    const int64_t hi = static_cast<int64_t>(hi_u);
    const bool sa = (a.hi < 0);
    const bool sb = (b.hi < 0);
    const bool sr = (hi < 0);
    if ((sa != sb) && (sr != sa)) {
        return false;
    }
    out.lo = lo;
    out.hi = hi;
    return true;
}

TENZZA_SEM_HD inline void MulU64Wide(uint64_t a, uint64_t b, uint64_t &lo_out, uint64_t &hi_out) {
    const uint64_t a0 = a & 0xFFFFFFFFULL;
    const uint64_t a1 = a >> 32u;
    const uint64_t b0 = b & 0xFFFFFFFFULL;
    const uint64_t b1 = b >> 32u;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo_out = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
    hi_out = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
}

TENZZA_SEM_HD inline bool CheckedMulI128(SignedI128 a, SignedI128 b, SignedI128 &out) {
    const bool neg = (a.hi < 0) ^ (b.hi < 0);
    uint64_t a_lo = a.lo;
    uint64_t a_hi = static_cast<uint64_t>(a.hi);
    if (a.hi < 0) {
        a_lo = ~a.lo + 1ULL;
        a_hi = static_cast<uint64_t>(~a.hi) + (a_lo == 0ULL ? 1ULL : 0ULL);
    }
    uint64_t b_lo = b.lo;
    uint64_t b_hi = static_cast<uint64_t>(b.hi);
    if (b.hi < 0) {
        b_lo = ~b.lo + 1ULL;
        b_hi = static_cast<uint64_t>(~b.hi) + (b_lo == 0ULL ? 1ULL : 0ULL);
    }
    if (a_hi != 0ULL && b_hi != 0ULL) {
        return false;
    }
    uint64_t p_lo = 0ULL;
    uint64_t p_hi = 0ULL;
    MulU64Wide(a_lo, b_lo, p_lo, p_hi);
    if (a_hi != 0ULL) {
        uint64_t c_lo = 0ULL, c_hi = 0ULL;
        MulU64Wide(a_hi, b_lo, c_lo, c_hi);
        if (c_hi != 0ULL || p_hi > UINT64_MAX - c_lo) {
            return false;
        }
        p_hi += c_lo;
    } else if (b_hi != 0ULL) {
        uint64_t c_lo = 0ULL, c_hi = 0ULL;
        MulU64Wide(b_hi, a_lo, c_lo, c_hi);
        if (c_hi != 0ULL || p_hi > UINT64_MAX - c_lo) {
            return false;
        }
        p_hi += c_lo;
    }
    if (neg) {
        if (p_hi > 0x8000000000000000ULL || (p_hi == 0x8000000000000000ULL && p_lo != 0ULL)) {
            return false;
        }
        const uint64_t r_lo = ~p_lo + 1ULL;
        const uint64_t r_hi = ~p_hi + (r_lo == 0ULL ? 1ULL : 0ULL);
        out.lo = r_lo;
        out.hi = static_cast<int64_t>(r_hi);
    } else {
        if (p_hi >= 0x8000000000000000ULL) {
            return false;
        }
        out.lo = p_lo;
        out.hi = static_cast<int64_t>(p_hi);
    }
    return true;
}

TENZZA_SEM_HD inline int CmpI128(SignedI128 a, SignedI128 b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}

// Checks |v| < 10^width for DECIMAL(width, scale), width in [1..38].
TENZZA_SEM_HD inline bool Decimal128FitsWidth(SignedI128 v, uint32_t width) {
    if (width == 0u || width > 38u) return false;
    SignedI128 mag = v;
    if (mag.hi < 0) {
        if (!CheckedNegI128(mag, mag)) return false;
    }
    SignedI128 limit = MakeI128FromI64(1);
    const SignedI128 ten = MakeI128FromI64(10);
    for (uint32_t i = 0u; i < width; ++i) {
        if (!CheckedMulI128(limit, ten, limit)) {
            return false;
        }
    }
    return CmpI128(mag, limit) < 0;
}

// ---------------------------------------------------------------------------
// DuckDB 1.3.0 Division & Modulo Semantics
//   - Floating '/': IEEE 754 (/0 -> +inf / -inf / NaN, valid)
//   - Integer '//' and '%': /0 returns SQL NULL (out_is_null = true)
// ---------------------------------------------------------------------------

TENZZA_SEM_HD inline double FloatDivDuckDB(double a, double b) {
    return CanonicalizeNaNF64(a / b);
}

TENZZA_SEM_HD inline bool IntDivI64DuckDB(int64_t a, int64_t b, int64_t &out, bool &out_is_null) {
    if (b == 0) {
        out = 0;
        out_is_null = true;
        return true; // DuckDB 1.3.0: x // 0 -> NULL (not overflow)
    }
    if (a == INT64_MIN && b == -1) {
        out = 0;
        out_is_null = false;
        return false; // Overflow -> OutOfRangeException
    }
    out = a / b;
    out_is_null = false;
    return true;
}

TENZZA_SEM_HD inline bool IntModI64DuckDB(int64_t a, int64_t b, int64_t &out, bool &out_is_null) {
    if (b == 0) {
        out = 0;
        out_is_null = true;
        return true; // DuckDB 1.3.0: x % 0 -> NULL
    }
    if (a == INT64_MIN && b == -1) {
        out = 0;
        out_is_null = false;
        return true;
    }
    out = a % b;
    out_is_null = false;
    return true;
}

// ---------------------------------------------------------------------------
// 3-Valued SQL Logic & Temporal Helpers
// ---------------------------------------------------------------------------

TENZZA_SEM_HD inline void SqlAnd(bool av, bool a_valid, bool bv, bool b_valid, bool &out_v,
                               bool &out_valid) {
    if ((a_valid && !av) || (b_valid && !bv)) {
        out_v = false;
        out_valid = true;
        return;
    }
    if (a_valid && b_valid) {
        out_v = true;
        out_valid = true;
        return;
    }
    out_v = false;
    out_valid = false;
}

TENZZA_SEM_HD inline void SqlOr(bool av, bool a_valid, bool bv, bool b_valid, bool &out_v,
                              bool &out_valid) {
    if ((a_valid && av) || (b_valid && bv)) {
        out_v = true;
        out_valid = true;
        return;
    }
    if (a_valid && b_valid) {
        out_v = false;
        out_valid = true;
        return;
    }
    out_v = false;
    out_valid = false;
}

// Howard Hinnant civil-from-days algorithm: DuckDB DATE (days since 1970-01-01) -> year.
TENZZA_SEM_HD inline int64_t ExtractYearFromDateDays(int32_t days) {
    const int64_t z = static_cast<int64_t>(days) + 719468LL;
    const int64_t era = (z >= 0 ? z : z - 146096LL) / 146097LL;
    const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
    const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    const uint64_t m = mp < 10ULL ? mp + 3ULL : mp - 9ULL;
    return y + (m <= 2ULL ? 1LL : 0LL);
}

TENZZA_SEM_HD inline int64_t ExtractYearFromTimestampMicros(int64_t micros) {
    constexpr int64_t kMicrosPerDay = 86400000000LL;
    int64_t days = micros / kMicrosPerDay;
    if (micros < 0 && (micros % kMicrosPerDay) != 0) {
        --days;
    }
    return ExtractYearFromDateDays(static_cast<int32_t>(days));
}

TENZZA_SEM_HD inline int64_t DateTruncStepMicros(int64_t micros, int64_t step) {
    // DuckDB +/-infinity TIMESTAMP sentinels are +/-INT64_MAX (+/-9223372036854775807LL);
    // also guard INT64_MIN defensively so floor division never overflows signed int64.
    if (micros == INT64_MAX || micros <= -INT64_MAX) {
        return micros;
    }
    int64_t q = micros / step;
    if (micros < 0 && (micros % step) != 0) {
        --q;
    }
    return q * step;
}

TENZZA_SEM_HD inline int64_t DateTruncSecondMicros(int64_t micros) {
    return DateTruncStepMicros(micros, 1000000LL);
}

TENZZA_SEM_HD inline int64_t DateTruncMinuteMicros(int64_t micros) {
    return DateTruncStepMicros(micros, 60000000LL);
}

TENZZA_SEM_HD inline int64_t DateTruncHourMicros(int64_t micros) {
    return DateTruncStepMicros(micros, 3600000000LL);
}

TENZZA_SEM_HD inline int32_t DateTruncDayDays(int64_t micros) {
    // DuckDB TIMESTAMP +/-infinity (+/-INT64_MAX) maps to DATE +/-infinity (+/-INT32_MAX).
    // Guard INT64_MIN defensively -> INT32_MIN.
    if (micros == INT64_MAX) return INT32_MAX;
    if (micros == -INT64_MAX) return -INT32_MAX;
    if (micros == INT64_MIN) return INT32_MIN;
    constexpr int64_t kMicrosPerDay = 86400000000LL;
    int64_t q = micros / kMicrosPerDay;
    if (micros < 0 && (micros % kMicrosPerDay) != 0) {
        --q;
    }
    return static_cast<int32_t>(q);
}

TENZZA_SEM_HD inline int64_t ExtractMinuteFromTimestampMicros(int64_t micros) {
    constexpr int64_t kMicrosPerHour = 3600000000LL;
    constexpr int64_t kMicrosPerMinute = 60000000LL;
    int64_t rem = micros % kMicrosPerHour;
    if (rem < 0) rem += kMicrosPerHour;
    return rem / kMicrosPerMinute;
}

// ---------------------------------------------------------------------------
// Extended DuckDB 1.3.0 Temporal, Calendar, Decimal, & Checked TRY_CAST Helpers
// ---------------------------------------------------------------------------

constexpr int32_t kDateMinYear = -5877641;
constexpr int32_t kDateMaxYear = 5881580;
constexpr int32_t kDateMinDays = -2147483646; // -INT32_MAX + 1 (DuckDB min finite DATE)
constexpr int32_t kDateMaxDays = 2147483646;  //  INT32_MAX - 1 (DuckDB max finite DATE)
constexpr int64_t kMicrosPerDay = 86400000000LL;

struct CivilDateYMD {
    int64_t year;
    int32_t month;
    int32_t day;
};

TENZZA_SEM_HD inline int64_t FloorDivI64(int64_t a, int64_t b) {
    int64_t q = a / b;
    if (a < 0LL && (a % b) != 0LL) --q;
    return q;
}

TENZZA_SEM_HD inline int64_t FloorModI64(int64_t a, int64_t b) {
    int64_t r = a % b;
    if (r < 0LL) r += b;
    return r;
}

TENZZA_SEM_HD inline bool IsLeapYearGregorian(int64_t y) {
    return (((y % 4LL) == 0LL) && ((y % 100LL) != 0LL)) || ((y % 400LL) == 0LL);
}

TENZZA_SEM_HD inline int32_t DaysInMonthGregorian(int64_t y, int32_t m) {
    switch (m) {
    case 1:
    case 3:
    case 5:
    case 7:
    case 8:
    case 10:
    case 12:
        return 31;
    case 4:
    case 6:
    case 9:
    case 11:
        return 30;
    case 2:
        return IsLeapYearGregorian(y) ? 29 : 28;
    default:
        return 0;
    }
}

TENZZA_SEM_HD inline CivilDateYMD CivilFromDays(int64_t days) {
    const int64_t z = days + 719468LL;
    const int64_t era = (z >= 0LL ? z : z - 146096LL) / 146097LL;
    const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
    const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    const uint64_t d = doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL;
    const uint64_t m = mp < 10ULL ? (mp + 3ULL) : (mp - 9ULL);
    return CivilDateYMD{y + (m <= 2ULL ? 1LL : 0LL), static_cast<int32_t>(m),
                        static_cast<int32_t>(d)};
}

TENZZA_SEM_HD inline int64_t DaysFromCivil(int64_t y, int32_t m, int32_t d) {
    y -= (m <= 2) ? 1LL : 0LL;
    const int64_t era = (y >= 0LL ? y : y - 399LL) / 400LL;
    const uint64_t yoe = static_cast<uint64_t>(y - era * 400LL);
    const uint64_t mp = static_cast<uint64_t>(m > 2 ? (m - 3) : (m + 9));
    const uint64_t doy = (153ULL * mp + 2ULL) / 5ULL + static_cast<uint64_t>(d) - 1ULL;
    const uint64_t doe = yoe * 365ULL + yoe / 4ULL - yoe / 100ULL + doy;
    return era * 146097LL + static_cast<int64_t>(doe) - 719468LL;
}

// DuckDB 1.3.0 MAKE_DATE(year, month, day): validates Gregorian calendar and finite DATE bounds.
TENZZA_SEM_HD inline bool MakeDateChecked(int64_t year, int64_t month, int64_t day,
                                        int32_t &days_out) {
    if (year < static_cast<int64_t>(kDateMinYear) || year > static_cast<int64_t>(kDateMaxYear)) {
        days_out = 0;
        return false;
    }
    if (month < 1LL || month > 12LL) {
        days_out = 0;
        return false;
    }
    const int32_t m = static_cast<int32_t>(month);
    const int32_t max_d = DaysInMonthGregorian(year, m);
    if (day < 1LL || day > static_cast<int64_t>(max_d)) {
        days_out = 0;
        return false;
    }
    const int64_t days = DaysFromCivil(year, m, static_cast<int32_t>(day));
    if (days < static_cast<int64_t>(kDateMinDays) || days > static_cast<int64_t>(kDateMaxDays)) {
        days_out = 0;
        return false;
    }
    days_out = static_cast<int32_t>(days);
    return true;
}

// DuckDB 1.3.0 EPOCH_MS(bigint_ms) -> TIMESTAMP microseconds with checked finite bounds.
TENZZA_SEM_HD inline bool EpochMsChecked(int64_t ms, int64_t &micros_out) {
    constexpr int64_t kMaxFiniteMs = INT64_MAX / 1000LL; // 9223372036854775
    constexpr int64_t kMinFiniteMs = -kMaxFiniteMs;      // -9223372036854775
    if (ms < kMinFiniteMs || ms > kMaxFiniteMs) {
        micros_out = 0LL;
        return false;
    }
    micros_out = ms * 1000LL;
    return true;
}

// DuckDB 1.3.0 calendar month addition with end-of-month clamping (preserves +/-infinity).
TENZZA_SEM_HD inline bool AddMonthsClampDate(int32_t date_days, int64_t months, int32_t &out_days) {
    if (date_days == INT32_MAX || date_days == -INT32_MAX || date_days == INT32_MIN) {
        out_days = date_days;
        return true;
    }
    const CivilDateYMD c = CivilFromDays(static_cast<int64_t>(date_days));
    int64_t total_m = 0LL;
    if (!CheckedAddI64(static_cast<int64_t>(c.month - 1), months, total_m)) {
        out_days = 0;
        return false;
    }
    const int64_t year_delta = FloorDivI64(total_m, 12LL);
    const int32_t new_month = static_cast<int32_t>(FloorModI64(total_m, 12LL)) + 1;
    int64_t new_year = 0LL;
    if (!CheckedAddI64(c.year, year_delta, new_year)) {
        out_days = 0;
        return false;
    }
    if (new_year < static_cast<int64_t>(kDateMinYear) ||
        new_year > static_cast<int64_t>(kDateMaxYear)) {
        out_days = 0;
        return false;
    }
    const int32_t max_d = DaysInMonthGregorian(new_year, new_month);
    const int32_t new_day = (c.day > max_d) ? max_d : c.day;
    const int64_t new_days = DaysFromCivil(new_year, new_month, new_day);
    if (new_days < static_cast<int64_t>(kDateMinDays) ||
        new_days > static_cast<int64_t>(kDateMaxDays)) {
        out_days = 0;
        return false;
    }
    out_days = static_cast<int32_t>(new_days);
    return true;
}

TENZZA_SEM_HD inline bool AddMonthsClampTimestamp(int64_t ts_micros, int64_t months,
                                                int64_t &out_micros) {
    if (ts_micros == INT64_MAX || ts_micros == -INT64_MAX || ts_micros == INT64_MIN) {
        out_micros = ts_micros;
        return true;
    }
    const int64_t days = FloorDivI64(ts_micros, kMicrosPerDay);
    const int64_t tod = ts_micros - days * kMicrosPerDay;
    int32_t new_days = 0;
    if (!AddMonthsClampDate(static_cast<int32_t>(days), months, new_days)) {
        out_micros = 0LL;
        return false;
    }
    int64_t base_us = 0LL;
    int64_t total_us = 0LL;
    if (!CheckedMulI64(static_cast<int64_t>(new_days), kMicrosPerDay, base_us) ||
        !CheckedAddI64(base_us, tod, total_us) || total_us >= INT64_MAX || total_us <= -INT64_MAX) {
        out_micros = 0LL;
        return false;
    }
    out_micros = total_us;
    return true;
}

TENZZA_SEM_HD inline bool AddMonthsClampDateToTimestamp(int32_t date_days, int64_t months,
                                                      int64_t &out_micros) {
    if (date_days == INT32_MAX) {
        out_micros = INT64_MAX;
        return true;
    }
    if (date_days == -INT32_MAX || date_days == INT32_MIN) {
        out_micros = -INT64_MAX;
        return true;
    }
    int32_t new_days = 0;
    if (!AddMonthsClampDate(date_days, months, new_days)) {
        out_micros = 0LL;
        return false;
    }
    int64_t total_us = 0LL;
    if (!CheckedMulI64(static_cast<int64_t>(new_days), kMicrosPerDay, total_us) ||
        total_us >= INT64_MAX || total_us <= -INT64_MAX) {
        out_micros = 0LL;
        return false;
    }
    out_micros = total_us;
    return true;
}

// ---------------------------------------------------------------------------
// Scale-Aware Decimal ROUND (half-away-from-zero) & TRUNC (toward zero)
// ---------------------------------------------------------------------------

TENZZA_SEM_HD inline uint64_t Pow10U64(uint32_t exp) {
    uint64_t p = 1ULL;
    for (uint32_t i = 0u; i < exp; ++i) p *= 10ULL;
    return p;
}

TENZZA_SEM_HD inline void Pow10U128(uint32_t exp, uint64_t &lo_out, uint64_t &hi_out) {
    SignedI128 acc = MakeI128FromI64(1LL);
    const SignedI128 ten = MakeI128FromI64(10LL);
    for (uint32_t i = 0u; i < exp; ++i) {
        SignedI128 next{0ULL, 0LL};
        CheckedMulI128(acc, ten, next);
        acc = next;
    }
    lo_out = acc.lo;
    hi_out = static_cast<uint64_t>(acc.hi);
}

TENZZA_SEM_HD inline int CmpU128(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi) {
    if (a_hi != b_hi) return (a_hi < b_hi) ? -1 : 1;
    if (a_lo != b_lo) return (a_lo < b_lo) ? -1 : 1;
    return 0;
}

TENZZA_SEM_HD inline void DivModU128(uint64_t n_lo, uint64_t n_hi, uint64_t d_lo, uint64_t d_hi,
                                   uint64_t &q_lo, uint64_t &q_hi, uint64_t &r_lo, uint64_t &r_hi) {
    if (n_hi == 0ULL && d_hi == 0ULL) {
        q_hi = 0ULL;
        r_hi = 0ULL;
        q_lo = (d_lo != 0ULL) ? (n_lo / d_lo) : 0ULL;
        r_lo = (d_lo != 0ULL) ? (n_lo % d_lo) : 0ULL;
        return;
    }
    q_lo = 0ULL;
    q_hi = 0ULL;
    r_lo = 0ULL;
    r_hi = 0ULL;
    if (d_lo == 0ULL && d_hi == 0ULL) return;
    for (int bit = 127; bit >= 0; --bit) {
        r_hi = (r_hi << 1u) | (r_lo >> 63u);
        r_lo <<= 1u;
        const uint64_t nbit = (bit >= 64) ? ((n_hi >> static_cast<uint32_t>(bit - 64)) & 1ULL)
                                          : ((n_lo >> static_cast<uint32_t>(bit)) & 1ULL);
        r_lo |= nbit;
        if (CmpU128(r_lo, r_hi, d_lo, d_hi) >= 0) {
            const uint64_t borrow = (r_lo < d_lo) ? 1ULL : 0ULL;
            r_lo -= d_lo;
            r_hi = r_hi - d_hi - borrow;
            if (bit >= 64) {
                q_hi |= (1ULL << static_cast<uint32_t>(bit - 64));
            } else {
                q_lo |= (1ULL << static_cast<uint32_t>(bit));
            }
        }
    }
}

TENZZA_SEM_HD inline bool DecimalRoundOrTruncI64(int64_t val, uint32_t width, uint32_t in_scale,
                                               int64_t digits, uint32_t out_scale, bool is_round,
                                               int64_t &out) {
    const uint32_t eff_width = (width == 0u || width > 18u) ? 18u : width;
    if (in_scale > 18u || out_scale > 18u) {
        out = 0LL;
        return false;
    }
    if (digits < 0LL) {
        const int64_t int_digits =
            static_cast<int64_t>(eff_width) - static_cast<int64_t>(in_scale);
        if (digits <= -int_digits) {
            out = 0LL;
            return true;
        }
    }
    const int64_t eff_digits =
        (digits > static_cast<int64_t>(in_scale)) ? static_cast<int64_t>(in_scale) : digits;
    const int64_t drop = static_cast<int64_t>(in_scale) - eff_digits;
    if (drop >= 19LL) {
        out = 0LL;
        return true;
    }
    int64_t q = val;
    if (drop > 0LL) {
        const int64_t div_s = static_cast<int64_t>(Pow10U64(static_cast<uint32_t>(drop)));
        q = val / div_s;
        if (is_round) {
            const int64_t rem = val % div_s;
            const int64_t half = div_s / 2LL;
            if (val >= 0LL && rem >= half) {
                if (!CheckedAddI64(q, 1LL, q)) {
                    out = 0LL;
                    return false;
                }
            } else if (val < 0LL && rem <= -half) {
                if (!CheckedSubI64(q, 1LL, q)) {
                    out = 0LL;
                    return false;
                }
            }
        }
    }
    const int64_t shift = static_cast<int64_t>(out_scale) - eff_digits;
    if (shift > 0LL) {
        if (q == 0LL) {
            out = 0LL;
            return true;
        }
        if (shift > 18LL) {
            out = 0LL;
            return false;
        }
        const int64_t mul = static_cast<int64_t>(Pow10U64(static_cast<uint32_t>(shift)));
        if (!CheckedMulI64(q, mul, out)) {
            out = 0LL;
            return false;
        }
    } else if (shift < 0LL) {
        if (-shift >= 19LL) {
            out = 0LL;
            return true;
        }
        const int64_t div2 = static_cast<int64_t>(Pow10U64(static_cast<uint32_t>(-shift)));
        out = q / div2;
    } else {
        out = q;
    }
    return true;
}

TENZZA_SEM_HD inline bool DecimalRoundI64(int64_t val, uint32_t width, uint32_t in_scale,
                                        int64_t digits, uint32_t out_scale, int64_t &out) {
    return DecimalRoundOrTruncI64(val, width, in_scale, digits, out_scale, true, out);
}

TENZZA_SEM_HD inline bool DecimalTruncI64(int64_t val, uint32_t width, uint32_t in_scale,
                                        int64_t digits, uint32_t out_scale, int64_t &out) {
    return DecimalRoundOrTruncI64(val, width, in_scale, digits, out_scale, false, out);
}

TENZZA_SEM_HD inline bool DecimalRoundOrTruncI128(SignedI128 val, uint32_t width, uint32_t in_scale,
                                                int64_t digits, uint32_t out_scale, bool is_round,
                                                SignedI128 &out) {
    const uint32_t eff_width = (width == 0u || width > 38u) ? 38u : width;
    if (in_scale > 38u || out_scale > 38u) {
        out = SignedI128{0ULL, 0LL};
        return false;
    }
    if (digits < 0LL) {
        const int64_t int_digits =
            static_cast<int64_t>(eff_width) - static_cast<int64_t>(in_scale);
        if (digits <= -int_digits) {
            out = SignedI128{0ULL, 0LL};
            return true;
        }
    }
    const int64_t eff_digits =
        (digits > static_cast<int64_t>(in_scale)) ? static_cast<int64_t>(in_scale) : digits;
    const int64_t drop = static_cast<int64_t>(in_scale) - eff_digits;
    if (drop >= 39LL) {
        out = SignedI128{0ULL, 0LL};
        return true;
    }
    const bool neg = (val.hi < 0LL);
    uint64_t mag_lo = val.lo;
    uint64_t mag_hi = static_cast<uint64_t>(val.hi);
    if (neg) {
        mag_lo = ~val.lo + 1ULL;
        mag_hi = static_cast<uint64_t>(~val.hi) + (mag_lo == 0ULL ? 1ULL : 0ULL);
    }

    uint64_t q_lo = mag_lo;
    uint64_t q_hi = mag_hi;
    if (drop > 0LL) {
        uint64_t d_lo = 0ULL;
        uint64_t d_hi = 0ULL;
        Pow10U128(static_cast<uint32_t>(drop), d_lo, d_hi);
        uint64_t r_lo = 0ULL;
        uint64_t r_hi = 0ULL;
        DivModU128(mag_lo, mag_hi, d_lo, d_hi, q_lo, q_hi, r_lo, r_hi);
        if (is_round) {
            const uint64_t half_lo = (d_lo >> 1u) | (d_hi << 63u);
            const uint64_t half_hi = d_hi >> 1u;
            if (CmpU128(r_lo, r_hi, half_lo, half_hi) >= 0) {
                ++q_lo;
                if (q_lo == 0ULL) ++q_hi;
            }
        }
    }

    SignedI128 q_signed{0ULL, 0LL};
    if (neg) {
        if (q_hi > 0x8000000000000000ULL || (q_hi == 0x8000000000000000ULL && q_lo != 0ULL)) {
            out = SignedI128{0ULL, 0LL};
            return false;
        }
        const uint64_t s_lo = ~q_lo + 1ULL;
        const uint64_t s_hi = ~q_hi + (s_lo == 0ULL ? 1ULL : 0ULL);
        q_signed = SignedI128{s_lo, static_cast<int64_t>(s_hi)};
    } else {
        if (q_hi >= 0x8000000000000000ULL) {
            out = SignedI128{0ULL, 0LL};
            return false;
        }
        q_signed = SignedI128{q_lo, static_cast<int64_t>(q_hi)};
    }

    const int64_t shift = static_cast<int64_t>(out_scale) - eff_digits;
    if (shift > 0LL) {
        if (q_signed.lo == 0ULL && q_signed.hi == 0LL) {
            out = SignedI128{0ULL, 0LL};
            return true;
        }
        if (shift > 38LL) {
            out = SignedI128{0ULL, 0LL};
            return false;
        }
        uint64_t m_lo = 0ULL;
        uint64_t m_hi = 0ULL;
        Pow10U128(static_cast<uint32_t>(shift), m_lo, m_hi);
        if (!CheckedMulI128(q_signed, SignedI128{m_lo, static_cast<int64_t>(m_hi)}, out)) {
            out = SignedI128{0ULL, 0LL};
            return false;
        }
    } else if (shift < 0LL) {
        if (-shift >= 39LL) {
            out = SignedI128{0ULL, 0LL};
            return true;
        }
        uint64_t d2_lo = 0ULL;
        uint64_t d2_hi = 0ULL;
        Pow10U128(static_cast<uint32_t>(-shift), d2_lo, d2_hi);
        uint64_t q2_lo = 0ULL;
        uint64_t q2_hi = 0ULL;
        uint64_t r2_lo = 0ULL;
        uint64_t r2_hi = 0ULL;
        DivModU128(q_lo, q_hi, d2_lo, d2_hi, q2_lo, q2_hi, r2_lo, r2_hi);
        if (neg) {
            const uint64_t s_lo = ~q2_lo + 1ULL;
            const uint64_t s_hi = ~q2_hi + (s_lo == 0ULL ? 1ULL : 0ULL);
            out = SignedI128{s_lo, static_cast<int64_t>(s_hi)};
        } else {
            out = SignedI128{q2_lo, static_cast<int64_t>(q2_hi)};
        }
    } else {
        out = q_signed;
    }
    return true;
}

TENZZA_SEM_HD inline bool DecimalRoundI128(SignedI128 val, uint32_t width, uint32_t in_scale,
                                         int64_t digits, uint32_t out_scale, SignedI128 &out) {
    return DecimalRoundOrTruncI128(val, width, in_scale, digits, out_scale, true, out);
}

TENZZA_SEM_HD inline bool DecimalTruncI128(SignedI128 val, uint32_t width, uint32_t in_scale,
                                         int64_t digits, uint32_t out_scale, SignedI128 &out) {
    return DecimalRoundOrTruncI128(val, width, in_scale, digits, out_scale, false, out);
}

// DuckDB 1.3.0 checked TRY_CAST for 64-bit register numeric/bool/date/timestamp values.
// Returns true on valid conversion; returns false (caller emits SQL NULL) on overflow / NaN->int
// / Inf->int / double->float range overflow.
// `mode_aux`: 0 = standard numeric/bool, 1 = DATE(I32)->TIMESTAMP(I64), 2 = TIMESTAMP(I64)->DATE(I32).
TENZZA_SEM_HD inline bool TryCastNumeric64(uint8_t src_dt, uint8_t dst_dt, uint64_t src_val,
                                         uint64_t &dst_val, uint8_t mode_aux = 0u) {
    if (mode_aux == 1u) {
        const int32_t days = static_cast<int32_t>(static_cast<int64_t>(src_val));
        if (days == INT32_MAX) {
            dst_val = static_cast<uint64_t>(INT64_MAX);
            return true;
        }
        if (days == -INT32_MAX || days == INT32_MIN) {
            dst_val = static_cast<uint64_t>(-INT64_MAX);
            return true;
        }
        int64_t us = 0LL;
        if (!CheckedMulI64(static_cast<int64_t>(days), kMicrosPerDay, us) || us >= INT64_MAX ||
            us <= -INT64_MAX) {
            dst_val = 0ULL;
            return false;
        }
        dst_val = static_cast<uint64_t>(us);
        return true;
    }
    if (mode_aux == 2u) {
        const int64_t us = static_cast<int64_t>(src_val);
        const int32_t days = DateTruncDayDays(us);
        dst_val = static_cast<uint64_t>(static_cast<int64_t>(days));
        return true;
    }
    if (src_dt == dst_dt) {
        dst_val = src_val;
        return true;
    }
    auto is_signed = [](uint8_t dt) {
        return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
    };
    auto is_unsigned = [](uint8_t dt) {
        return dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64;
    };
    auto is_float = [](uint8_t dt) { return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64; };
    auto signed_min = [](uint8_t dt) -> int64_t {
        if (dt == TENZZA_DTYPE_I8) return INT8_MIN;
        if (dt == TENZZA_DTYPE_I16) return INT16_MIN;
        if (dt == TENZZA_DTYPE_I32) return INT32_MIN;
        return INT64_MIN;
    };
    auto signed_max = [](uint8_t dt) -> int64_t {
        if (dt == TENZZA_DTYPE_I8) return INT8_MAX;
        if (dt == TENZZA_DTYPE_I16) return INT16_MAX;
        if (dt == TENZZA_DTYPE_I32) return INT32_MAX;
        return INT64_MAX;
    };
    auto unsigned_max = [](uint8_t dt) -> uint64_t {
        if (dt == TENZZA_DTYPE_U8) return UINT8_MAX;
        if (dt == TENZZA_DTYPE_U16) return UINT16_MAX;
        if (dt == TENZZA_DTYPE_U32) return UINT32_MAX;
        return UINT64_MAX;
    };
    auto to_double = [&](uint8_t dt, uint64_t v) -> double {
        if (dt == TENZZA_DTYPE_F64) return BitsToDouble(v);
        if (dt == TENZZA_DTYPE_F32) return static_cast<double>(BitsToFloat(static_cast<uint32_t>(v)));
        if (is_signed(dt)) return static_cast<double>(static_cast<int64_t>(v));
        return static_cast<double>(v);
    };

    if (dst_dt == TENZZA_DTYPE_BOOL) {
        if (src_dt == TENZZA_DTYPE_F64) {
            dst_val = (BitsToDouble(src_val) != 0.0) ? 1ULL : 0ULL;
        } else if (src_dt == TENZZA_DTYPE_F32) {
            dst_val = (BitsToFloat(static_cast<uint32_t>(src_val)) != 0.0f) ? 1ULL : 0ULL;
        } else {
            dst_val = (src_val != 0ULL) ? 1ULL : 0ULL;
        }
        return true;
    }
    if (dst_dt == TENZZA_DTYPE_F64) {
        dst_val = DoubleToBits(to_double(src_dt, src_val));
        return true;
    }
    if (dst_dt == TENZZA_DTYPE_F32) {
        const double d = to_double(src_dt, src_val);
        const bool src_finite =
            (DoubleToBits(d) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
        const float f = static_cast<float>(d);
        const bool dst_finite = (FloatToBits(f) & 0x7F800000u) != 0x7F800000u;
        if (src_finite && !dst_finite) {
            dst_val = 0ULL;
            return false;
        }
        dst_val = static_cast<uint64_t>(FloatToBits(f));
        return true;
    }
    if (is_float(src_dt)) {
        const double d = to_double(src_dt, src_val);
        if ((DoubleToBits(d) & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) {
            dst_val = 0ULL;
            return false;
        }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const double r = rint(d);
#else
        const double r = std::nearbyint(d);
#endif
        if (is_signed(dst_dt)) {
            if (dst_dt == TENZZA_DTYPE_I64) {
                if (d < -9223372036854775808.0 || d >= 9223372036854775808.0 ||
                    r < -9223372036854775808.0 || r >= 9223372036854775808.0) {
                    dst_val = 0ULL;
                    return false;
                }
            } else {
                const double lo_d = static_cast<double>(signed_min(dst_dt));
                const double hi_d = static_cast<double>(signed_max(dst_dt));
                if (d < lo_d || r < lo_d || r > hi_d) {
                    dst_val = 0ULL;
                    return false;
                }
            }
            dst_val = static_cast<uint64_t>(static_cast<int64_t>(r));
            return true;
        }
        if (is_unsigned(dst_dt)) {
            if (d < 0.0 || r < 0.0 || r >= 18446744073709551616.0 ||
                static_cast<uint64_t>(r) > unsigned_max(dst_dt)) {
                dst_val = 0ULL;
                return false;
            }
            dst_val = static_cast<uint64_t>(r);
            return true;
        }
        dst_val = 0ULL;
        return false;
    }
    const bool src_signed = is_signed(src_dt);
    if (is_signed(dst_dt)) {
        const int64_t lo = signed_min(dst_dt);
        const int64_t hi = signed_max(dst_dt);
        if (src_signed) {
            const int64_t sv = static_cast<int64_t>(src_val);
            if (sv < lo || sv > hi) {
                dst_val = 0ULL;
                return false;
            }
            dst_val = static_cast<uint64_t>(sv);
            return true;
        }
        if (src_val > static_cast<uint64_t>(hi)) {
            dst_val = 0ULL;
            return false;
        }
        dst_val = src_val;
        return true;
    }
    if (is_unsigned(dst_dt)) {
        if ((src_signed && static_cast<int64_t>(src_val) < 0LL) ||
            src_val > unsigned_max(dst_dt)) {
            dst_val = 0ULL;
            return false;
        }
        dst_val = src_val;
        return true;
    }
    dst_val = 0ULL;
    return false;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
TENZZA_SEM_DEV TENZZA_SEM_INLINE void AtomicMinRepRow(uint32_t *rep_ptr, uint32_t row) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (row < *reinterpret_cast<const volatile uint32_t *>(rep_ptr)) {
        atomicMin(rep_ptr, row);
    }
#else
    (void)rep_ptr;
    (void)row;
#endif
}

TENZZA_SEM_DEV TENZZA_SEM_INLINE void AtomicCombineZeroTag(uint64_t *tag_ptr, uint64_t tag) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (tag > *reinterpret_cast<const volatile uint64_t *>(tag_ptr)) {
        atomicMax(reinterpret_cast<unsigned long long *>(tag_ptr),
                  static_cast<unsigned long long>(tag));
    }
#else
    (void)tag_ptr;
    (void)tag;
#endif
}

TENZZA_SEM_DEV TENZZA_SEM_INLINE void AtomicMergeSignPreservingMinMax(
    bool is_min, int32_t dt, uint64_t *dst_lo_ptr, int64_t *dst_hi_ptr,
    uint64_t cand_lo, uint64_t cand_tag) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    auto *u_hi = reinterpret_cast<unsigned long long *>(dst_hi_ptr);
    uint64_t best_tag =
        static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(u_hi));
    if (cand_tag > best_tag) {
        atomicMax(u_hi, static_cast<unsigned long long>(cand_tag));
        __threadfence();
        best_tag =
            static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(u_hi));
        if (cand_tag > best_tag) best_tag = cand_tag;
    }
    const uint64_t eff_cand =
        (IsZeroOrderKey64(dt, cand_lo) && MinMaxZeroTag::HasZero(best_tag))
            ? SignPreservingZeroOrderKey64(dt, MinMaxZeroTag::IsNegZero(best_tag))
            : cand_lo;
    const uint64_t ck = CanonicalizeSignPreservingOrderKey64(dt, eff_cand);
    auto *u_lo = reinterpret_cast<unsigned long long *>(dst_lo_ptr);
    uint64_t cur =
        static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(u_lo));
    for (;;) {
        const uint64_t dk = CanonicalizeSignPreservingOrderKey64(dt, cur);
        uint64_t want = cur;
        if (is_min ? (ck < dk) : (ck > dk)) {
            want = eff_cand;
        } else if (ck == dk && IsZeroOrderKey64(dt, dk)) {
            const uint64_t live_tag = static_cast<uint64_t>(
                *reinterpret_cast<const volatile unsigned long long *>(u_hi));
            if (MinMaxZeroTag::HasZero(live_tag)) {
                want = SignPreservingZeroOrderKey64(dt, MinMaxZeroTag::IsNegZero(live_tag));
            }
        }
        if (want == cur) break;
        const uint64_t prev = static_cast<uint64_t>(
            atomicCAS(u_lo, static_cast<unsigned long long>(cur),
                      static_cast<unsigned long long>(want)));
        if (prev == cur) break;
        cur = prev;
    }
#else
    (void)is_min;
    (void)dt;
    (void)dst_lo_ptr;
    (void)dst_hi_ptr;
    (void)cand_lo;
    (void)cand_tag;
#endif
}
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
TENZZA_SEM_DEV inline void RecordOverflowFlag(uint32_t *d_err_flag, uint32_t code = 1u) {
    if (d_err_flag) {
        atomicMax(d_err_flag, code);
    }
}
#endif

} // namespace tenzza::runtime::semantics

#endif // TENZZA_RUNTIME_DUCKDB_SEMANTICS_HPP
