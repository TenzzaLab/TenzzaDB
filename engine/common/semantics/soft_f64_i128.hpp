// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic software IEEE-754 binary64 (SoftF64) and 128-bit integer (SoftI128)
// arithmetic matching the Metal shader specifications (soft_f64.metal / soft_i128.metal)
// bit-for-bit across host C++20, NVIDIA CUDA, AMD ROCm HIP, and Apple Silicon.
#pragma once

#include "common/port/gpu_qualifiers.hpp"

#include <cstdint>
#include <cstring>

namespace tenzza::common::soft {

// ---------------------------------------------------------------------------
// Portable Bit-Cast & CLZ Helpers
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE uint32_t SoftFloatToU32(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

TENZZA_HD TENZZA_FORCEINLINE float SoftU32ToFloat(uint32_t bits) {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t SoftDoubleToU64(double v) {
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

TENZZA_HD TENZZA_FORCEINLINE double SoftU64ToDouble(uint64_t bits) {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

TENZZA_HD TENZZA_FORCEINLINE int SoftClz32(uint32_t x) {
    if (x == 0u) return 32;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __clz(static_cast<int>(x));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_clz(x);
#else
    int n = 0;
    if ((x & 0xFFFF0000u) == 0u) { n += 16; x <<= 16u; }
    if ((x & 0xFF000000u) == 0u) { n += 8; x <<= 8u; }
    if ((x & 0xF0000000u) == 0u) { n += 4; x <<= 4u; }
    if ((x & 0xC0000000u) == 0u) { n += 2; x <<= 2u; }
    if ((x & 0x80000000u) == 0u) { n += 1; }
    return n;
#endif
}

// ---------------------------------------------------------------------------
// Software IEEE-754 Binary64 (Exact Parity with MSL soft_f64.metal)
// ---------------------------------------------------------------------------

struct SoftF64 {
    uint64_t bits;
};

inline constexpr uint64_t kSf64Sign = 1ULL << 63u;
inline constexpr uint64_t kSf64Hidden = 1ULL << 52u;
inline constexpr uint64_t kSf64Inf = 0x7FF0000000000000ULL;
inline constexpr uint64_t kSf64Nan = 0x7FF8000000000000ULL;

TENZZA_HD TENZZA_FORCEINLINE SoftF64 f64_from_double(double value) {
    return SoftF64{SoftDoubleToU64(value)};
}

TENZZA_HD TENZZA_FORCEINLINE double f64_to_double(SoftF64 value) {
    return SoftU64ToDouble(value.bits);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t F64ToOrderedU64(uint64_t bits) {
    const uint64_t magnitude = bits & ~kSf64Sign;
    if (magnitude == 0ULL) bits = 0ULL;
    if (magnitude > kSf64Inf) bits = kSf64Nan;
    return (bits & kSf64Sign) ? ~bits : (bits ^ kSf64Sign);
}

TENZZA_HD TENZZA_FORCEINLINE int f64_cmp_total_order(SoftF64 lhs, SoftF64 rhs) {
    const uint64_t left = F64ToOrderedU64(lhs.bits);
    const uint64_t right = F64ToOrderedU64(rhs.bits);
    return static_cast<int>(left > right) - static_cast<int>(left < right);
}

TENZZA_HD TENZZA_FORCEINLINE int sf64_msb(uint64_t value) {
    const uint32_t upper = static_cast<uint32_t>(value >> 32u);
    return upper ? (63 - SoftClz32(upper)) : (31 - SoftClz32(static_cast<uint32_t>(value)));
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t sf64_jam(uint64_t value, int count) {
    if (count <= 0) return value;
    if (count >= 64) return static_cast<uint64_t>(value != 0ULL);
    return (value >> static_cast<uint32_t>(count)) |
           static_cast<uint64_t>((value << static_cast<uint32_t>(64 - count)) != 0ULL);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t sf64_round_even(uint64_t extended) {
    const uint64_t retained = extended >> 3u;
    const uint64_t tail = extended & 7ULL;
    return retained + static_cast<uint64_t>(tail > 4ULL || (tail == 4ULL && (retained & 1ULL)));
}

struct Sf64Finite {
    uint64_t sig;
    int exponent;
};

TENZZA_HD TENZZA_FORCEINLINE Sf64Finite sf64_unpack(uint64_t magnitude) {
    const int biased = static_cast<int>(magnitude >> 52u);
    const uint64_t fraction = magnitude & (kSf64Hidden - 1ULL);
    if (biased) return Sf64Finite{fraction | kSf64Hidden, biased - 1023};
    const int shift = 52 - sf64_msb(fraction);
    return Sf64Finite{fraction << static_cast<uint32_t>(shift), -1022 - shift};
}

TENZZA_HD TENZZA_FORCEINLINE SoftF64 sf64_pack(uint64_t sign, int exponent, uint64_t extended) {
    if (exponent < -1022) {
        extended = sf64_jam(extended, -1022 - exponent);
        exponent = -1022;
    }
    if (exponent > 1023) return SoftF64{sign | kSf64Inf};
    const uint64_t base = static_cast<uint64_t>(exponent + 1022) << 52u;
    return SoftF64{sign | (base + sf64_round_even(extended))};
}

TENZZA_HD TENZZA_FORCEINLINE SoftF64 f64_add(SoftF64 lhs, SoftF64 rhs) {
    const uint64_t left = lhs.bits & ~kSf64Sign;
    const uint64_t right = rhs.bits & ~kSf64Sign;
    const bool opposite = ((lhs.bits ^ rhs.bits) & kSf64Sign) != 0ULL;
    if (left > kSf64Inf || right > kSf64Inf) return SoftF64{kSf64Nan};
    if (left == kSf64Inf && right == kSf64Inf && opposite) return SoftF64{kSf64Nan};
    const SoftF64 larger = (left >= right) ? lhs : rhs;
    const uint64_t large = (left >= right) ? left : right;
    const uint64_t small = (left >= right) ? right : left;
    if (large == kSf64Inf) return larger;
    if (left == right && opposite) return SoftF64{0ULL};
    if (small == 0ULL) return larger;
    const Sf64Finite major = sf64_unpack(large);
    const Sf64Finite minor = sf64_unpack(small);
    const uint64_t high = major.sig << 3u;
    const uint64_t low = sf64_jam(minor.sig << 3u, major.exponent - minor.exponent);
    uint64_t sig = opposite ? (high - low) : (high + low);
    const int shift = 55 - sf64_msb(sig);
    sig = (shift < 0) ? sf64_jam(sig, -shift) : (sig << static_cast<uint32_t>(shift));
    return sf64_pack(larger.bits & kSf64Sign, major.exponent - shift, sig);
}

TENZZA_HD TENZZA_FORCEINLINE SoftF64 f64_sub(SoftF64 lhs, SoftF64 rhs) {
    return f64_add(lhs, SoftF64{rhs.bits ^ kSf64Sign});
}

TENZZA_HD TENZZA_FORCEINLINE SoftF64 f64_mul(SoftF64 lhs, SoftF64 rhs) {
    const uint64_t sign = (lhs.bits ^ rhs.bits) & kSf64Sign;
    const uint64_t left = lhs.bits & ~kSf64Sign;
    const uint64_t right = rhs.bits & ~kSf64Sign;
    if (left > kSf64Inf || right > kSf64Inf) return SoftF64{kSf64Nan};
    if (left == kSf64Inf || right == kSf64Inf) {
        return SoftF64{(left == 0ULL || right == 0ULL) ? kSf64Nan : (sign | kSf64Inf)};
    }
    if (left == 0ULL || right == 0ULL) return SoftF64{sign};
    const Sf64Finite first = sf64_unpack(left);
    const Sf64Finite second = sf64_unpack(right);
    const uint64_t low = first.sig * second.sig;
    const uint64_t high = tenzza::common::port::Umul64Hi(first.sig, second.sig);
    const int carry = static_cast<int>(high >> 41u);
    const int shift = 49 + carry;
    const uint64_t extended = (high << static_cast<uint32_t>(64 - shift)) | sf64_jam(low, shift);
    return sf64_pack(sign, first.exponent + second.exponent + carry, extended);
}

TENZZA_HD TENZZA_FORCEINLINE SoftF64 f64_div(SoftF64 lhs, SoftF64 rhs) {
    const uint64_t sign = (lhs.bits ^ rhs.bits) & kSf64Sign;
    const uint64_t left = lhs.bits & ~kSf64Sign;
    const uint64_t right = rhs.bits & ~kSf64Sign;
    if (left > kSf64Inf || right > kSf64Inf ||
        (left == right && (left == 0ULL || left == kSf64Inf))) {
        return SoftF64{kSf64Nan};
    }
    if (left == kSf64Inf || right == 0ULL) return SoftF64{sign | kSf64Inf};
    if (left == 0ULL || right == kSf64Inf) return SoftF64{sign};
    const Sf64Finite numerator = sf64_unpack(left);
    const Sf64Finite denominator = sf64_unpack(right);
    const int shift = static_cast<int>(numerator.sig < denominator.sig);
    uint64_t residual = (numerator.sig << static_cast<uint32_t>(shift)) - denominator.sig;
    uint64_t quotient = 1ULL;
    for (int bit = 0; bit < 54; ++bit) {
        residual <<= 1u;
        const bool take = residual >= denominator.sig;
        if (take) residual -= denominator.sig;
        quotient = (quotient << 1u) | static_cast<uint64_t>(take);
    }
    return sf64_pack(sign, numerator.exponent - denominator.exponent - shift,
                     (quotient << 1u) | static_cast<uint64_t>(residual != 0ULL));
}

TENZZA_HD TENZZA_FORCEINLINE SoftF64 f64_from_u64(uint64_t magnitude) {
    if (!magnitude) return SoftF64{0ULL};
    const int exponent = sf64_msb(magnitude);
    const uint64_t sig = (exponent > 55) ? sf64_jam(magnitude, exponent - 55)
                                         : (magnitude << static_cast<uint32_t>(55 - exponent));
    return sf64_pack(0ULL, exponent, sig);
}

TENZZA_HD TENZZA_FORCEINLINE SoftF64 f64_from_i64(int64_t value) {
    const uint64_t bits = static_cast<uint64_t>(value);
    if (value >= 0) return f64_from_u64(bits);
    return SoftF64{kSf64Sign | f64_from_u64(0ULL - bits).bits};
}

TENZZA_HD TENZZA_FORCEINLINE int64_t f64_to_i64(SoftF64 value, bool &overflow) {
    const uint64_t magnitude = value.bits & ~kSf64Sign;
    const bool negative = (value.bits & kSf64Sign) != 0ULL;
    overflow = magnitude > 0x43E0000000000000ULL ||
               (!negative && magnitude == 0x43E0000000000000ULL);
    if (overflow || magnitude < 0x3FE0000000000000ULL) return 0LL;
    const Sf64Finite finite_val = sf64_unpack(magnitude);
    const int shift = finite_val.exponent - 52;
    const uint64_t rounded = (shift >= 0)
                                 ? (finite_val.sig << static_cast<uint32_t>(shift))
                                 : sf64_round_even(sf64_jam(finite_val.sig << 3u, -shift));
    return static_cast<int64_t>(negative ? (0ULL - rounded) : rounded);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t f64_to_i64(SoftF64 value) {
    bool overflow = false;
    return f64_to_i64(value, overflow);
}

TENZZA_HD TENZZA_FORCEINLINE SoftF64 f64_from_f32(float value) {
    const uint32_t bits = SoftFloatToU32(value);
    const uint64_t sign = static_cast<uint64_t>(bits >> 31u) << 63u;
    const int biased = static_cast<int>((bits >> 23u) & 255u);
    const uint64_t fraction = bits & 0x7FFFFFu;
    if (biased == 255) return SoftF64{fraction ? kSf64Nan : (sign | kSf64Inf)};
    if (biased) return SoftF64{sign | (static_cast<uint64_t>(biased + 896) << 52u) | (fraction << 29u)};
    if (!fraction) return SoftF64{sign};
    const int top = sf64_msb(fraction);
    return sf64_pack(sign, top - 149, fraction << static_cast<uint32_t>(55 - top));
}

TENZZA_HD TENZZA_FORCEINLINE float f64_to_f32(SoftF64 value) {
    const uint32_t sign = static_cast<uint32_t>(value.bits >> 32u) & 0x80000000u;
    const uint64_t magnitude = value.bits & ~kSf64Sign;
    if (magnitude > kSf64Inf) return SoftU32ToFloat(0x7FC00000u);
    if (magnitude == 0ULL) return SoftU32ToFloat(sign);
    if (magnitude >= (1151ULL << 52u)) return SoftU32ToFloat(sign | 0x7F800000u);
    const Sf64Finite finite_val = sf64_unpack(magnitude);
    const int exponent = (finite_val.exponent > -126) ? finite_val.exponent : -126;
    const uint64_t extended = sf64_jam(finite_val.sig, 26 + exponent - finite_val.exponent);
    const uint32_t base = static_cast<uint32_t>(exponent + 126) << 23u;
    return SoftU32ToFloat(sign | (base + static_cast<uint32_t>(sf64_round_even(extended))));
}

// ---------------------------------------------------------------------------
// Software 128-Bit Integer Arithmetic (Exact Parity with MSL soft_i128.metal)
// ---------------------------------------------------------------------------

struct SoftI128 {
    uint64_t lo;
    int64_t hi;
};

TENZZA_HD TENZZA_FORCEINLINE SoftI128 u128_words(uint64_t low, uint64_t high) {
    return SoftI128{low, static_cast<int64_t>(high)};
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_from_i64(int64_t value) {
    return SoftI128{static_cast<uint64_t>(value), value < 0 ? -1LL : 0LL};
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_from_u64(uint64_t value) {
    return SoftI128{value, 0LL};
}

TENZZA_HD TENZZA_FORCEINLINE int i128_cmp(SoftI128 lhs, SoftI128 rhs) {
    if (lhs.hi != rhs.hi) return (lhs.hi < rhs.hi) ? -1 : 1;
    return static_cast<int>(lhs.lo > rhs.lo) - static_cast<int>(lhs.lo < rhs.lo);
}

TENZZA_HD TENZZA_FORCEINLINE int u128_cmp(SoftI128 lhs, SoftI128 rhs) {
    if (lhs.hi != rhs.hi) {
        return (static_cast<uint64_t>(lhs.hi) < static_cast<uint64_t>(rhs.hi)) ? -1 : 1;
    }
    return static_cast<int>(lhs.lo > rhs.lo) - static_cast<int>(lhs.lo < rhs.lo);
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_neg(SoftI128 value) {
    return u128_words(0ULL - value.lo,
                      ~static_cast<uint64_t>(value.hi) + static_cast<uint64_t>(value.lo == 0ULL));
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_magnitude(SoftI128 value) {
    return (value.hi < 0) ? i128_neg(value) : value;
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_add(SoftI128 lhs, SoftI128 rhs) {
    const uint64_t low = lhs.lo + rhs.lo;
    return u128_words(low, static_cast<uint64_t>(lhs.hi) + static_cast<uint64_t>(rhs.hi) +
                               static_cast<uint64_t>(low < lhs.lo));
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_sub(SoftI128 lhs, SoftI128 rhs) {
    return u128_words(lhs.lo - rhs.lo,
                      static_cast<uint64_t>(lhs.hi) - static_cast<uint64_t>(rhs.hi) -
                          static_cast<uint64_t>(lhs.lo < rhs.lo));
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 u128_add(SoftI128 lhs, SoftI128 rhs, bool &overflow) {
    const SoftI128 result = i128_add(lhs, rhs);
    overflow = u128_cmp(result, lhs) < 0;
    return result;
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 u128_sub(SoftI128 lhs, SoftI128 rhs, bool &overflow) {
    overflow = u128_cmp(lhs, rhs) < 0;
    return i128_sub(lhs, rhs);
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_add(SoftI128 lhs, SoftI128 rhs, bool &overflow) {
    const SoftI128 result = i128_add(lhs, rhs);
    overflow = (lhs.hi < 0) == (rhs.hi < 0) && (lhs.hi < 0) != (result.hi < 0);
    return result;
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_sub(SoftI128 lhs, SoftI128 rhs, bool &overflow) {
    const SoftI128 result = i128_sub(lhs, rhs);
    overflow = (lhs.hi < 0) != (rhs.hi < 0) && (lhs.hi < 0) != (result.hi < 0);
    return result;
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t u128_product_high(uint64_t lhs, uint64_t rhs) {
    return tenzza::common::port::Umul64Hi(lhs, rhs);
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 u128_mul(SoftI128 lhs, SoftI128 rhs, bool &overflow) {
    const uint64_t high = tenzza::common::port::Umul64Hi(lhs.lo, rhs.lo);
    const uint64_t left = static_cast<uint64_t>(lhs.hi);
    const uint64_t right = static_cast<uint64_t>(rhs.hi);
    overflow = (left != 0ULL && right != 0ULL) ||
               (left != 0ULL && tenzza::common::port::Umul64Hi(left, rhs.lo) != 0ULL) ||
               (right != 0ULL && tenzza::common::port::Umul64Hi(right, lhs.lo) != 0ULL);
    const uint64_t middle = high + left * rhs.lo;
    const uint64_t upper = middle + right * lhs.lo;
    overflow = overflow || middle < high || upper < middle;
    return u128_words(lhs.lo * rhs.lo, upper);
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_mul(SoftI128 lhs, SoftI128 rhs, bool &overflow) {
    const int64_t a = static_cast<int64_t>(lhs.lo);
    const int64_t b = static_cast<int64_t>(rhs.lo);
    if (lhs.hi == (a < 0 ? -1LL : 0LL) && rhs.hi == (b < 0 ? -1LL : 0LL)) {
        overflow = false;
        return SoftI128{static_cast<uint64_t>(a) * static_cast<uint64_t>(b),
                        tenzza::common::port::Smul64Hi(a, b)};
    }
    const bool negative = (lhs.hi < 0) != (rhs.hi < 0);
    const SoftI128 product = u128_mul(i128_magnitude(lhs), i128_magnitude(rhs), overflow);
    const SoftI128 bound = u128_words(0ULL, 1ULL << 63u);
    const int comparison = u128_cmp(product, bound);
    overflow = overflow || comparison > 0 || (comparison == 0 && !negative);
    return negative ? i128_neg(product) : product;
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_mul(SoftI128 lhs, SoftI128 rhs) {
    bool overflow = false;
    return i128_mul(lhs, rhs, overflow);
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 u128_divmod(SoftI128 numerator, SoftI128 denominator,
                                                  SoftI128 &residual, bool &overflow) {
    SoftI128 quotient = i128_from_u64(0ULL);
    residual = quotient;
    overflow = (denominator.hi == 0LL && denominator.lo == 0ULL);
    if (overflow) return quotient;
    for (int bit = 127; bit >= 0; --bit) {
        const uint64_t word = (bit >= 64) ? static_cast<uint64_t>(numerator.hi) : numerator.lo;
        const uint64_t incoming = (word >> static_cast<uint32_t>(bit & 63)) & 1ULL;
        residual = u128_words((residual.lo << 1u) | incoming,
                              (static_cast<uint64_t>(residual.hi) << 1u) | (residual.lo >> 63u));
        const bool take = u128_cmp(residual, denominator) >= 0;
        if (take) residual = i128_sub(residual, denominator);
        quotient = u128_words((quotient.lo << 1u) | static_cast<uint64_t>(take),
                              (static_cast<uint64_t>(quotient.hi) << 1u) | (quotient.lo >> 63u));
    }
    return quotient;
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_div(SoftI128 lhs, SoftI128 rhs, bool &overflow) {
    const int64_t a = static_cast<int64_t>(lhs.lo);
    const int64_t b = static_cast<int64_t>(rhs.lo);
    if (lhs.hi == (a < 0 ? -1LL : 0LL) && rhs.hi == (b < 0 ? -1LL : 0LL)) {
        if (b == 0LL) {
            overflow = true;
            return SoftI128{0ULL, 0LL};
        }
        overflow = false;
        if (a == INT64_MIN && b == -1LL) return SoftI128{1ULL << 63u, 0LL};
        return i128_from_i64(a / b);
    }
    SoftI128 residual{};
    const SoftI128 quotient = u128_divmod(i128_magnitude(lhs), i128_magnitude(rhs), residual, overflow);
    const bool negative = (lhs.hi < 0) != (rhs.hi < 0);
    overflow = overflow || (!negative && quotient.hi < 0);
    return negative ? i128_neg(quotient) : quotient;
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_mod(SoftI128 lhs, SoftI128 rhs, bool &overflow) {
    const int64_t a = static_cast<int64_t>(lhs.lo);
    const int64_t b = static_cast<int64_t>(rhs.lo);
    if (lhs.hi == (a < 0 ? -1LL : 0LL) && rhs.hi == (b < 0 ? -1LL : 0LL)) {
        if (b == 0LL) {
            overflow = true;
            return SoftI128{0ULL, 0LL};
        }
        overflow = false;
        if (a == INT64_MIN && b == -1LL) return SoftI128{0ULL, 0LL};
        return i128_from_i64(a % b);
    }
    SoftI128 residual{};
    (void)u128_divmod(i128_magnitude(lhs), i128_magnitude(rhs), residual, overflow);
    return (lhs.hi < 0) ? i128_neg(residual) : residual;
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_div(SoftI128 lhs, SoftI128 rhs) {
    bool overflow = false;
    return i128_div(lhs, rhs, overflow);
}

TENZZA_HD TENZZA_FORCEINLINE SoftI128 i128_mod(SoftI128 lhs, SoftI128 rhs) {
    bool overflow = false;
    return i128_mod(lhs, rhs, overflow);
}

} // namespace tenzza::common::soft
