// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic PRINTF / FORMAT specifier parser, Dragon4 + Grisu fixed/scientific
// float & integer formatters, logical cast-spec codec, and DuckDB 1.3.0 string-to-number /
// string-to-bool parsing rules.
// Portable across pure C++20/C++23 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code
// (zero CUDA/HIP/Metal runtime headers).
#pragma once

#include "tenzza_primitives_api.h"
#include "common/port/gpu_qualifiers.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "common/text_and_format/float_format.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace tenzza::common::text::printf_cast {

// ============================================================================
// 1. PRINTF / FORMAT Specifier Descriptor & Pure Specifier Parsers
// ============================================================================

inline constexpr uint8_t kFmtFlagZeroPad = 0x01u;
inline constexpr uint8_t kFmtFlagPlus = 0x02u;
inline constexpr uint8_t kFmtFlagSpace = 0x04u;
inline constexpr uint8_t kFmtFlagAlt = 0x08u;
inline constexpr uint8_t kFmtFlagHasPrec = 0x10u;
inline constexpr uint8_t kFmtFlagUnsignedIn = 0x20u;

inline constexpr uint8_t kFmtAlignDefault = 0u;
inline constexpr uint8_t kFmtAlignLeft = 1u;
inline constexpr uint8_t kFmtAlignRight = 2u;
inline constexpr uint8_t kFmtAlignCenter = 3u;

// Packed 8-byte descriptor matching TENZZA_STR_DYN_PRINTF_FMT ABI layout.
struct FmtSpecDesc {
    uint8_t is_fmt;  // 0 = printf (%...), 1 = format ({:...})
    uint8_t conv;    // 'd','u','x','X','o','b','f','F','e','E','g','G','s'
    uint8_t align;   // 0=default, 1='<', 2='>', 3='^'
    uint8_t fill_ch; // ASCII fill character (default ' ')
    uint8_t flags;   // bit0=zero_pad, bit1=plus, bit2=space, bit3=alt(#), bit4=has_prec, bit5=unsigned_in
    uint8_t width;   // 0..255
    uint8_t prec;    // 0..64
    uint8_t pad;
};
static_assert(sizeof(FmtSpecDesc) == 8u, "FmtSpecDesc must be 8 bytes");

TENZZA_HD TENZZA_FORCEINLINE bool IsSupportedFmtConv(uint8_t ch) {
    return ch == 'd' || ch == 'u' || ch == 'x' || ch == 'X' || ch == 'o' || ch == 'b' ||
           ch == 'f' || ch == 'F' || ch == 'e' || ch == 'E' || ch == 'g' || ch == 'G' || ch == 's';
}

// Parses a single printf conversion specifier `%[flags][width][.prec][length]conv`.
TENZZA_HD TENZZA_FORCEINLINE bool ParsePrintfSpec(const uint8_t *pat, uint32_t len,
                                                  FmtSpecDesc &out) {
    out = FmtSpecDesc{0u, 0u, kFmtAlignDefault, static_cast<uint8_t>(' '), 0u, 0u, 0u, 0u};
    if (!pat || len < 2u || pat[0] != static_cast<uint8_t>('%')) return false;
    uint32_t p = 1u;
    while (p < len) {
        const uint8_t c = pat[p];
        if (c == static_cast<uint8_t>('-')) { out.align = kFmtAlignLeft; ++p; }
        else if (c == static_cast<uint8_t>('+')) { out.flags |= kFmtFlagPlus; ++p; }
        else if (c == static_cast<uint8_t>(' ')) { out.flags |= kFmtFlagSpace; ++p; }
        else if (c == static_cast<uint8_t>('#')) { out.flags |= kFmtFlagAlt; ++p; }
        else if (c == static_cast<uint8_t>('0')) { out.flags |= kFmtFlagZeroPad; ++p; }
        else { break; }
    }
    if (out.align == kFmtAlignLeft) out.flags &= static_cast<uint8_t>(~kFmtFlagZeroPad);
    uint32_t w = 0u;
    while (p < len && pat[p] >= static_cast<uint8_t>('0') && pat[p] <= static_cast<uint8_t>('9')) {
        w = w * 10u + static_cast<uint32_t>(pat[p++] - static_cast<uint8_t>('0'));
        if (w > 255u) return false;
    }
    out.width = static_cast<uint8_t>(w);
    if (p < len && pat[p] == static_cast<uint8_t>('.')) {
        ++p;
        out.flags |= kFmtFlagHasPrec;
        uint32_t pr = 0u;
        while (p < len && pat[p] >= static_cast<uint8_t>('0') &&
               pat[p] <= static_cast<uint8_t>('9')) {
            pr = pr * 10u + static_cast<uint32_t>(pat[p++] - static_cast<uint8_t>('0'));
            if (pr > 64u) return false;
        }
        out.prec = static_cast<uint8_t>(pr);
    }
    if (p < len && (pat[p] == static_cast<uint8_t>('h') || pat[p] == static_cast<uint8_t>('l') ||
                    pat[p] == static_cast<uint8_t>('z'))) {
        const uint8_t lm = pat[p++];
        if ((lm == static_cast<uint8_t>('h') || lm == static_cast<uint8_t>('l')) && p < len &&
            pat[p] == lm) {
            ++p;
        }
    }
    if (p + 1u != len) return false;
    uint8_t conv = pat[p];
    if (conv == static_cast<uint8_t>('i')) conv = static_cast<uint8_t>('d');
    if (!IsSupportedFmtConv(conv)) return false;
    out.conv = conv;
    return true;
}

// Parses a single fmt-style format specifier `{:[fill][align][sign][#][0][width][.prec][conv]}`.
TENZZA_HD TENZZA_FORCEINLINE bool ParseFormatSpec(const uint8_t *pat, uint32_t len,
                                                  uint8_t default_conv, FmtSpecDesc &out) {
    out = FmtSpecDesc{1u, default_conv, kFmtAlignDefault, static_cast<uint8_t>(' '), 0u, 0u, 0u, 0u};
    if (!pat && len > 0u) return false;
    uint32_t p = 0u, end = len;
    if (len >= 2u && pat[0] == static_cast<uint8_t>('{') && pat[len - 1u] == static_cast<uint8_t>('}')) {
        p = 1u; end = len - 1u;
        if (p < end && pat[p] == static_cast<uint8_t>(':')) { ++p; } else if (p != end) { return false; }
    }
    auto decode_align = [](uint8_t c) -> uint8_t {
        if (c == static_cast<uint8_t>('<')) return kFmtAlignLeft;
        if (c == static_cast<uint8_t>('>')) return kFmtAlignRight;
        return (c == static_cast<uint8_t>('^')) ? kFmtAlignCenter : 0u;
    };
    if (p + 1u < end && pat[p] < 0x80u && decode_align(pat[p + 1u]) != 0u) {
        out.fill_ch = pat[p]; out.align = decode_align(pat[p + 1u]); p += 2u;
    } else if (p < end && decode_align(pat[p]) != 0u) {
        out.align = decode_align(pat[p++]);
    }
    if (p < end) {
        if (pat[p] == static_cast<uint8_t>('+')) { out.flags |= kFmtFlagPlus; ++p; }
        else if (pat[p] == static_cast<uint8_t>(' ')) { out.flags |= kFmtFlagSpace; ++p; }
        else if (pat[p] == static_cast<uint8_t>('-')) { ++p; }
    }
    if (p < end && pat[p] == static_cast<uint8_t>('#')) { out.flags |= kFmtFlagAlt; ++p; }
    if (p < end && pat[p] == static_cast<uint8_t>('0')) { out.flags |= kFmtFlagZeroPad; ++p; }
    uint32_t w = 0u;
    while (p < end && pat[p] >= static_cast<uint8_t>('0') && pat[p] <= static_cast<uint8_t>('9')) {
        w = w * 10u + static_cast<uint32_t>(pat[p++] - static_cast<uint8_t>('0'));
        if (w > 255u) return false;
    }
    out.width = static_cast<uint8_t>(w);
    if (p < end && pat[p] == static_cast<uint8_t>('.')) {
        ++p; out.flags |= kFmtFlagHasPrec;
        if (p >= end || pat[p] < static_cast<uint8_t>('0') || pat[p] > static_cast<uint8_t>('9')) return false;
        uint32_t pr = 0u;
        while (p < end && pat[p] >= static_cast<uint8_t>('0') && pat[p] <= static_cast<uint8_t>('9')) {
            pr = pr * 10u + static_cast<uint32_t>(pat[p++] - static_cast<uint8_t>('0'));
            if (pr > 64u) return false;
        }
        out.prec = static_cast<uint8_t>(pr);
    }
    if (p < end) {
        if (p + 1u != end || !IsSupportedFmtConv(pat[p])) return false;
        out.conv = pat[p];
    }
    return IsSupportedFmtConv(out.conv);
}

// ============================================================================
// 2. Portable Dragon4 BigUInt & Grisu Fixed/Scientific Formatting Core
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE int32_t Clz64(uint64_t x) {
    if (x == 0ULL) return 64;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<int32_t>(__clzll(static_cast<long long>(x)));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int32_t n = 0;
    for (int32_t b = 63; b >= 0; --b) {
        if (((x >> static_cast<uint32_t>(b)) & 1ULL) != 0ULL) break;
        ++n;
    }
    return n;
#endif
}

TENZZA_HD TENZZA_FORCEINLINE double FloorScalar(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return floor(x);
#else
    return std::floor(x);
#endif
}

// Exact compact big-unsigned integer (base 2^32, up to 40 limbs = 1280 bits, full binary64 range).
struct BigUInt {
    uint32_t w[40];
    uint32_t n;

    TENZZA_HD TENZZA_FORCEINLINE void SetU64(uint64_t v) {
        w[0] = static_cast<uint32_t>(v & 0xFFFFFFFFULL); w[1] = static_cast<uint32_t>(v >> 32u);
        n = (w[1] != 0u) ? 2u : ((w[0] != 0u) ? 1u : 0u);
    }
    TENZZA_HD TENZZA_FORCEINLINE void MulSmall(uint32_t m) {
        uint64_t carry = 0ULL;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint64_t prod = static_cast<uint64_t>(w[i]) * static_cast<uint64_t>(m) + carry;
            w[i] = static_cast<uint32_t>(prod & 0xFFFFFFFFULL); carry = prod >> 32u;
        }
        if (carry != 0ULL && n < 40u) w[n++] = static_cast<uint32_t>(carry);
    }
    TENZZA_HD TENZZA_FORCEINLINE void ShiftLeft(uint32_t bits) {
        if (n == 0u || bits == 0u) return;
        const uint32_t words = bits >> 5u, rem = bits & 31u;
        if (words > 0u) {
            const uint32_t new_n = (n + words < 40u) ? (n + words) : 40u;
            for (int32_t i = static_cast<int32_t>(new_n) - 1; i >= static_cast<int32_t>(words); --i) {
                w[i] = w[i - static_cast<int32_t>(words)];
            }
            for (uint32_t i = 0u; i < words && i < 40u; ++i) w[i] = 0u;
            n = new_n;
        }
        if (rem > 0u) {
            uint32_t carry = 0u;
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t next_c = w[i] >> (32u - rem);
                w[i] = (w[i] << rem) | carry; carry = next_c;
            }
            if (carry != 0u && n < 40u) w[n++] = carry;
        }
        while (n > 0u && w[n - 1u] == 0u) --n;
    }
    TENZZA_HD TENZZA_FORCEINLINE void MulPow5(uint32_t p) {
        while (p >= 13u) { MulSmall(1220703125u); p -= 13u; }
        uint32_t f = 1u;
        for (uint32_t i = 0u; i < p; ++i) f *= 5u;
        if (f > 1u) MulSmall(f);
    }

    TENZZA_HD TENZZA_FORCEINLINE static int32_t Cmp(const BigUInt &a, const BigUInt &b) {
        if (a.n != b.n) return (a.n < b.n) ? -1 : 1;
        for (int32_t i = static_cast<int32_t>(a.n) - 1; i >= 0; --i) {
            if (a.w[i] != b.w[i]) return (a.w[i] < b.w[i]) ? -1 : 1;
        }
        return 0;
    }

    TENZZA_HD TENZZA_FORCEINLINE void Sub(const BigUInt &b) {
        uint64_t borrow = 0ULL;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint64_t bw = (i < b.n) ? static_cast<uint64_t>(b.w[i]) : 0ULL;
            const uint64_t diff = static_cast<uint64_t>(w[i]) - bw - borrow;
            w[i] = static_cast<uint32_t>(diff & 0xFFFFFFFFULL);
            borrow = (diff >> 63u) & 1ULL;
        }
        while (n > 0u && w[n - 1u] == 0u) --n;
    }

    TENZZA_HD TENZZA_FORCEINLINE void AddSmall(uint32_t a) {
        uint64_t c = static_cast<uint64_t>(a);
        for (uint32_t i = 0u; i < n && c != 0ULL; ++i) {
            const uint64_t s = static_cast<uint64_t>(w[i]) + c;
            w[i] = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
            c = s >> 32u;
        }
        if (c != 0ULL && n < 40u) w[n++] = static_cast<uint32_t>(c);
    }

    TENZZA_HD TENZZA_FORCEINLINE int32_t BitLen() const {
        if (n == 0u) return 0;
        return static_cast<int32_t>((n - 1u) * 32u) + (64 - Clz64(static_cast<uint64_t>(w[n - 1u])));
    }

    TENZZA_HD TENZZA_FORCEINLINE uint32_t DivDigit(const BigUInt &den) {
        uint32_t q = 0u;
        while (Cmp(*this, den) >= 0) {
            Sub(den);
            ++q;
        }
        return q;
    }
};

// Exact Dragon4 decimal digit generator for finite non-zero double `v`.
// Produces rounded digits in `digs[0..nd-1]` ('0'..'9') with scientific exponent `exp10_out`.
TENZZA_HD TENZZA_FORCEINLINE int32_t ExtractExactDoubleDigits(double v, bool fixed_mode,
                                                              int32_t req_param, uint8_t *digs,
                                                              int32_t max_digs,
                                                              int32_t &exp10_out, bool &unsup) {
    const uint64_t bits = tenzza::common::semantics::DoubleToBits(v);
    const uint32_t exp_bits = static_cast<uint32_t>((bits >> 52u) & 0x7FFu);
    const uint64_t frac = bits & 0xFFFFFFFFFFFFFULL;
    uint64_t mant = 0ULL;
    int32_t e2 = 0;
    if (exp_bits == 0u) {
        mant = frac;
        e2 = -1074;
    } else {
        mant = (1ULL << 52u) | frac;
        e2 = static_cast<int32_t>(exp_bits) - 1075;
    }
    while ((mant & 1ULL) == 0ULL && e2 < 0) {
        mant >>= 1u;
        ++e2;
    }

    const int32_t msb = 63 - Clz64(mant);
    int32_t k =
        static_cast<int32_t>(FloorScalar(static_cast<double>(msb + e2) * 0.3010299956639812));

    BigUInt num{};
    BigUInt den{};
    num.SetU64(mant);
    den.SetU64(1ULL);
    if (e2 > k) num.ShiftLeft(static_cast<uint32_t>(e2 - k));
    else if (k > e2) den.ShiftLeft(static_cast<uint32_t>(k - e2));
    if (k < 0) num.MulPow5(static_cast<uint32_t>(-k));
    else if (k > 0) den.MulPow5(static_cast<uint32_t>(k));

    while (BigUInt::Cmp(num, den) < 0) {
        num.MulSmall(10u);
        --k;
    }
    BigUInt ten_den = den;
    ten_den.MulSmall(10u);
    while (BigUInt::Cmp(num, ten_den) >= 0) {
        den.MulSmall(10u);
        ten_den.MulSmall(10u);
        ++k;
    }

    int32_t nd = 0;
    if (fixed_mode) {
        nd = k + 1 + req_param;
        if (nd < 0) {
            exp10_out = k;
            return 0;
        }
        if (nd > max_digs) {
            unsup = true;
            return 0;
        }
    } else {
        nd = (req_param < 1) ? 1 : req_param;
        if (nd > max_digs) {
            unsup = true;
            return 0;
        }
    }

    for (int32_t i = 0; i < nd; ++i) {
        const uint32_t d = num.DivDigit(den);
        digs[i] = static_cast<uint8_t>('0' + d);
        num.MulSmall(10u);
    }

    BigUInt half_den = den;
    half_den.MulSmall(5u);
    const int32_t cmp_half = BigUInt::Cmp(num, half_den);
    bool round_up = false;
    if (nd == 0) {
        round_up = (cmp_half > 0);
        if (round_up) {
            digs[0] = '1';
            exp10_out = k + 1;
            return 1;
        }
        exp10_out = k;
        return 0;
    }
    if (cmp_half > 0) {
        round_up = true;
    } else if (cmp_half == 0) {
        round_up = (((digs[nd - 1] - '0') & 1) != 0);
    }
    if (round_up) {
        int32_t i = nd - 1;
        while (i >= 0 && digs[i] == '9') {
            digs[i] = '0';
            --i;
        }
        if (i < 0) {
            if (fixed_mode) {
                if (nd >= max_digs) {
                    unsup = true;
                    return 0;
                }
                for (int32_t j = nd; j > 0; --j) digs[j] = digs[j - 1];
                digs[0] = '1';
                ++nd;
                ++k;
            } else {
                digs[0] = '1';
                for (int32_t j = 1; j < nd; ++j) digs[j] = '0';
                ++k;
            }
        } else {
            ++digs[i];
        }
    }
    exp10_out = k;
    return nd;
}

TENZZA_HD TENZZA_FORCEINLINE int32_t GrisuCountDigitsU32(uint32_t n) {
    if (n >= 1000000000u) return 10;
    if (n >= 100000000u) return 9;
    if (n >= 10000000u) return 8;
    if (n >= 1000000u) return 7;
    if (n >= 100000u) return 6;
    if (n >= 10000u) return 5;
    if (n >= 1000u) return 4;
    if (n >= 100u) return 3;
    if (n >= 10u) return 2;
    return 1;
}

// Returns 0 = unknown, 1 = up, 2 = down (exact duckdb_fmt get_round_direction).
TENZZA_HD TENZZA_FORCEINLINE int32_t GrisuRoundDir(uint64_t divisor, uint64_t remainder,
                                                   uint64_t error) {
    if (remainder <= divisor - remainder && error * 2ULL <= divisor - remainder * 2ULL) {
        return 2;
    }
    if (remainder >= error && remainder - error >= divisor - (remainder - error)) {
        return 1;
    }
    return 0;
}

// Fast Grisu fixed/scientific digit generator reusing common/text_and_format/float_format.hpp.
// Returns true on exact completion; returns false when Dragon4 fallback is needed.
TENZZA_HD TENZZA_FORCEINLINE bool TryGrisuFixedDigits(double v, bool fixed_mode, int32_t req_param,
                                                      uint8_t *digs, int32_t max_digs,
                                                      int32_t &nd_out, int32_t &exp10_out) {
#if (defined(__CUDACC__) || defined(__HIPCC__)) && \
    !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    (void)v;
    (void)fixed_mode;
    (void)req_param;
    (void)digs;
    (void)max_digs;
    (void)nd_out;
    (void)exp10_out;
    return false;
#else
    if (req_param > 17) return false;
    const uint64_t bits = tenzza::common::semantics::DoubleToBits(v);
    const uint32_t biased_e_raw = static_cast<uint32_t>((bits >> 52u) & 0x7FFu);
    uint64_t f = bits & 0xFFFFFFFFFFFFFULL;
    int32_t e = 0;
    if (biased_e_raw != 0u) {
        f |= (1ULL << 52u);
        e = static_cast<int32_t>(biased_e_raw) - 1075;
    } else {
        e = -1074;
    }
    const int32_t lead_z = Clz64(f);
    f <<= static_cast<uint32_t>(lead_z);
    e -= lead_z;

    const int32_t min_exponent = -60 - (e + 64);
    const uint64_t prod = static_cast<uint64_t>(min_exponent + 63) * 0x4d104d42ULL +
                          ((1ULL << 32u) - 1ULL);
    int32_t index = static_cast<int32_t>(static_cast<int64_t>(prod) >> 32);
    index = (index + 347) / 8 + 1;
    if (index < 0 || index >= 87) return false;
    const int32_t cached_exp10 = -348 + index * 8;

    f = tenzza::common::text::flt::GrisuMul(f, tenzza::common::text::flt::kGrisuPow10Sig[index]);
    e = e + static_cast<int32_t>(tenzza::common::text::flt::kGrisuPow10Exp[index]) + 64;

    const uint32_t neg_e = static_cast<uint32_t>(-e);
    const uint64_t one_f = 1ULL << neg_e;
    uint32_t integral = static_cast<uint32_t>(f >> neg_e);
    uint64_t fractional = f & (one_f - 1ULL);
    int32_t exp = GrisuCountDigitsU32(integral);

    int32_t target_prec = req_param;
    if (fixed_mode) {
        target_prec += exp - cached_exp10;
        if (target_prec < 0) {
            nd_out = 0;
            exp10_out = -req_param - 1;
            return true;
        }
        if (target_prec == 0) {
            const uint64_t div0 = tenzza::common::text::flt::kPow10U64[exp - 1] << neg_e;
            const int32_t dir0 = GrisuRoundDir(div0, f / 10ULL, 10ULL);
            if (dir0 == 0) return false;
            if (dir0 == 1) {
                digs[0] = '1';
                nd_out = 1;
                exp10_out = exp - cached_exp10;
            } else {
                nd_out = 0;
                exp10_out = -req_param - 1;
            }
            return true;
        }
    }
    if (target_prec <= 0) target_prec = 1;
    if (target_prec > max_digs) return false;

    uint64_t error = 1ULL;
    int32_t size = 0;
    auto finish_digit = [&](uint8_t digit, uint64_t divisor, uint64_t remainder, bool is_integral,
                            int32_t &state_out) {
        digs[size++] = digit;
        if (size < target_prec) {
            state_out = 0;
            return;
        }
        if (!is_integral && (error >= divisor || error >= divisor - error)) {
            state_out = -1;
            return;
        }
        const int32_t dir = GrisuRoundDir(divisor, remainder, error);
        if (dir == 0) {
            state_out = -1;
            return;
        }
        if (dir == 1) {
            ++digs[size - 1];
            for (int32_t i = size - 1; i > 0 && digs[i] > '9'; --i) {
                digs[i] = '0';
                ++digs[i - 1];
            }
            if (digs[0] > '9') {
                if (fixed_mode) {
                    if (size >= max_digs) {
                        state_out = -1;
                        return;
                    }
                    digs[0] = '1';
                    digs[size++] = '0';
                    nd_out = size;
                    exp10_out = (exp - cached_exp10) + size - 1;
                } else {
                    digs[0] = '1';
                    nd_out = size;
                    exp10_out = (exp - cached_exp10) + size;
                }
                state_out = 1;
                return;
            }
        }
        nd_out = size;
        exp10_out = (exp - cached_exp10) + size - 1;
        state_out = 1;
    };

    do {
        uint32_t digit = 0u;
        const uint32_t div_u =
            static_cast<uint32_t>(tenzza::common::text::flt::kPow10U64[exp - 1]);
        if (exp == 1) {
            digit = integral;
            integral = 0u;
        } else {
            digit = integral / div_u;
            integral %= div_u;
        }
        --exp;
        const uint64_t rem = (static_cast<uint64_t>(integral) << neg_e) + fractional;
        int32_t st = 0;
        finish_digit(static_cast<uint8_t>('0' + digit),
                     tenzza::common::text::flt::kPow10U64[exp] << neg_e, rem, true, st);
        if (st != 0) return st > 0;
    } while (exp > 0);

    for (;;) {
        fractional *= 10ULL;
        error *= 10ULL;
        const uint8_t digit =
            static_cast<uint8_t>('0' + static_cast<uint32_t>(fractional >> neg_e));
        fractional &= (one_f - 1ULL);
        --exp;
        int32_t st = 0;
        finish_digit(digit, one_f, fractional, false, st);
        if (st != 0) return st > 0;
    }
#endif
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t WritePadded(const uint8_t *prefix, uint32_t pfx_len,
                                                  const uint8_t *body, uint32_t body_len,
                                                  uint32_t display_w, const FmtSpecDesc &sp,
                                                  bool is_num, uint8_t *dst_or_null) {
    const uint32_t total_unpadded = pfx_len + body_len;
    const uint32_t disp_total = pfx_len + display_w;
    const uint32_t min_w = static_cast<uint32_t>(sp.width);
    if (disp_total >= min_w) {
        if (dst_or_null) {
            for (uint32_t i = 0u; i < pfx_len; ++i) dst_or_null[i] = prefix[i];
            for (uint32_t i = 0u; i < body_len; ++i) dst_or_null[pfx_len + i] = body[i];
        }
        return total_unpadded;
    }
    const uint32_t pad = min_w - disp_total;
    uint8_t eff_align = sp.align;
    if (eff_align == kFmtAlignDefault) {
        eff_align = (sp.is_fmt != 0u && !is_num) ? kFmtAlignLeft : kFmtAlignRight;
    }
    const bool zero_pad = ((sp.flags & kFmtFlagZeroPad) != 0u) && is_num &&
                          (eff_align == kFmtAlignRight) && (sp.align == kFmtAlignDefault);
    const uint8_t fch = zero_pad ? static_cast<uint8_t>('0') : sp.fill_ch;
    if (!dst_or_null) return total_unpadded + pad;

    uint32_t o = 0u;
    if (zero_pad) {
        for (uint32_t i = 0u; i < pfx_len; ++i) dst_or_null[o++] = prefix[i];
        for (uint32_t i = 0u; i < pad; ++i) dst_or_null[o++] = '0';
        for (uint32_t i = 0u; i < body_len; ++i) dst_or_null[o++] = body[i];
    } else if (eff_align == kFmtAlignLeft) {
        for (uint32_t i = 0u; i < pfx_len; ++i) dst_or_null[o++] = prefix[i];
        for (uint32_t i = 0u; i < body_len; ++i) dst_or_null[o++] = body[i];
        for (uint32_t i = 0u; i < pad; ++i) dst_or_null[o++] = fch;
    } else if (eff_align == kFmtAlignCenter) {
        const uint32_t lpad = pad >> 1u;
        const uint32_t rpad = pad - lpad;
        for (uint32_t i = 0u; i < lpad; ++i) dst_or_null[o++] = fch;
        for (uint32_t i = 0u; i < pfx_len; ++i) dst_or_null[o++] = prefix[i];
        for (uint32_t i = 0u; i < body_len; ++i) dst_or_null[o++] = body[i];
        for (uint32_t i = 0u; i < rpad; ++i) dst_or_null[o++] = fch;
    } else {
        for (uint32_t i = 0u; i < pad; ++i) dst_or_null[o++] = fch;
        for (uint32_t i = 0u; i < pfx_len; ++i) dst_or_null[o++] = prefix[i];
        for (uint32_t i = 0u; i < body_len; ++i) dst_or_null[o++] = body[i];
    }
    return o;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t FormatIntArg(uint64_t raw_u64, bool is_signed_type,
                                                   const FmtSpecDesc &sp, uint8_t *dst_or_null) {
    bool neg = false;
    uint64_t mag = raw_u64;
    const uint8_t conv = sp.conv;
    const bool treat_signed = (sp.is_fmt == 0u) ? (conv == 'd') : is_signed_type;
    if (treat_signed) {
        const int64_t sv = static_cast<int64_t>(raw_u64);
        if (sv < 0LL) {
            neg = true;
            mag = static_cast<uint64_t>(-(sv + 1LL)) + 1ULL;
        } else {
            mag = static_cast<uint64_t>(sv);
        }
    }
    uint8_t pfx[4];
    uint32_t pfx_len = 0u;
    if (neg) pfx[pfx_len++] = '-';
    else if ((sp.flags & kFmtFlagPlus) != 0u) pfx[pfx_len++] = '+';
    else if ((sp.flags & kFmtFlagSpace) != 0u) pfx[pfx_len++] = ' ';

    uint64_t base = 10ULL;
    const char *alphabet = "0123456789abcdef";
    if (conv == 'x') {
        base = 16ULL;
        if ((sp.flags & kFmtFlagAlt) != 0u && (mag != 0ULL || sp.is_fmt != 0u)) {
            pfx[pfx_len++] = '0';
            pfx[pfx_len++] = 'x';
        }
    } else if (conv == 'X') {
        base = 16ULL;
        alphabet = "0123456789ABCDEF";
        if ((sp.flags & kFmtFlagAlt) != 0u && (mag != 0ULL || sp.is_fmt != 0u)) {
            pfx[pfx_len++] = '0';
            pfx[pfx_len++] = 'X';
        }
    } else if (conv == 'o') {
        base = 8ULL;
    } else if (conv == 'b') {
        base = 2ULL;
        if ((sp.flags & kFmtFlagAlt) != 0u) {
            pfx[pfx_len++] = '0';
            pfx[pfx_len++] = 'b';
        }
    }

    uint8_t rev[68];
    uint32_t nd = 0u;
    const uint64_t orig_mag = mag;
    do {
        rev[nd++] = static_cast<uint8_t>(alphabet[mag % base]);
        mag /= base;
    } while (mag > 0ULL);

    uint32_t prec_z = 0u;
    if (sp.is_fmt == 0u && (sp.flags & kFmtFlagHasPrec) != 0u) {
        const uint32_t min_d = static_cast<uint32_t>(sp.prec);
        if (min_d > nd) prec_z = min_d - nd;
    }
    if (conv == 'o' && (sp.flags & kFmtFlagAlt) != 0u && orig_mag != 0ULL && prec_z == 0u) {
        pfx[pfx_len++] = '0';
    }
    uint8_t body[136];
    for (uint32_t i = 0u; i < prec_z; ++i) body[i] = '0';
    for (uint32_t i = 0u; i < nd; ++i) body[prec_z + i] = rev[nd - 1u - i];
    const uint32_t blen = prec_z + nd;
    return WritePadded(pfx, pfx_len, body, blen, blen, sp, true, dst_or_null);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t FormatFloatArg(double v, const FmtSpecDesc &sp,
                                                     uint8_t *dst_or_null, bool &unsup) {
    const uint64_t bits = tenzza::common::semantics::DoubleToBits(v);
    const bool neg = (bits >> 63u) != 0ULL;
    const uint32_t exp_bits = static_cast<uint32_t>((bits >> 52u) & 0x7FFu);
    const uint64_t frac = bits & 0xFFFFFFFFFFFFFULL;
    const bool upper = (sp.conv == 'F' || sp.conv == 'E' || sp.conv == 'G');

    uint8_t pfx[2];
    uint32_t pfx_len = 0u;
    const bool is_nan = (exp_bits == 0x7FFu && frac != 0ULL);
    const bool is_inf = (exp_bits == 0x7FFu && frac == 0ULL);
    const bool is_zero = (exp_bits == 0u && frac == 0ULL);

    if (neg && !is_nan) {
        pfx[pfx_len++] = '-';
    } else if (!is_nan && (sp.flags & kFmtFlagPlus) != 0u) {
        pfx[pfx_len++] = '+';
    } else if (!is_nan && (sp.flags & kFmtFlagSpace) != 0u) {
        pfx[pfx_len++] = ' ';
    }

    if (is_nan || is_inf) {
        uint8_t body[3];
        if (is_nan) {
            body[0] = upper ? 'N' : 'n';
            body[1] = upper ? 'A' : 'a';
            body[2] = upper ? 'N' : 'n';
        } else {
            body[0] = upper ? 'I' : 'i';
            body[1] = upper ? 'N' : 'n';
            body[2] = upper ? 'F' : 'f';
        }
        FmtSpecDesc sp_nz = sp;
        sp_nz.flags &= static_cast<uint8_t>(~kFmtFlagZeroPad);
        return WritePadded(pfx, pfx_len, body, 3u, 3u, sp_nz, true, dst_or_null);
    }

    const int32_t prec =
        ((sp.flags & kFmtFlagHasPrec) != 0u) ? static_cast<int32_t>(sp.prec) : 6;
    const bool alt = (sp.flags & kFmtFlagAlt) != 0u;
    const uint8_t low_c =
        (sp.conv == 'F') ? 'f' : ((sp.conv == 'E') ? 'e' : ((sp.conv == 'G') ? 'g' : sp.conv));

    uint8_t body[420];
    uint32_t blen = 0u;
    auto push_b = [&](uint8_t ch) {
        if (blen < 420u) body[blen++] = ch;
        else unsup = true;
    };

    if (is_zero) {
        if (low_c == 'f') {
            push_b('0');
            if (prec > 0 || alt) {
                push_b('.');
                for (int32_t i = 0; i < prec; ++i) push_b('0');
            }
        } else if (low_c == 'e') {
            push_b('0');
            if (prec > 0 || alt) {
                push_b('.');
                for (int32_t i = 0; i < prec; ++i) push_b('0');
            }
            push_b(upper ? 'E' : 'e');
            push_b('+');
            push_b('0');
            push_b('0');
        } else {
            push_b('0');
            if (alt) {
                push_b('.');
                const int32_t p = (prec > 1) ? (prec - 1) : 0;
                for (int32_t i = 0; i < p; ++i) push_b('0');
            }
        }
        return WritePadded(pfx, pfx_len, body, blen, blen, sp, true, dst_or_null);
    }

    uint8_t digs[384];
    int32_t exp10 = 0;
    if (low_c == 'f') {
        int32_t nd = 0;
        if (prec > 17 || !TryGrisuFixedDigits(v, true, prec, digs, 380, nd, exp10)) {
            nd = ExtractExactDoubleDigits(v, true, prec, digs, 380, exp10, unsup);
            if (unsup) return 0u;
        }
        if (nd == 0) {
            push_b('0');
            if (prec > 0 || alt) {
                push_b('.');
                for (int32_t i = 0; i < prec; ++i) push_b('0');
            }
        } else if (exp10 >= 0) {
            const int32_t int_d = exp10 + 1;
            for (int32_t i = 0; i < int_d; ++i) {
                push_b((i < nd) ? digs[i] : static_cast<uint8_t>('0'));
            }
            if (prec > 0 || alt) {
                push_b('.');
                for (int32_t i = 0; i < prec; ++i) {
                    const int32_t di = int_d + i;
                    push_b((di < nd) ? digs[di] : static_cast<uint8_t>('0'));
                }
            }
        } else {
            push_b('0');
            if (prec > 0 || alt) {
                push_b('.');
                const int32_t lead_z = -exp10 - 1;
                for (int32_t i = 0; i < lead_z && i < prec; ++i) push_b('0');
                for (int32_t i = 0; i < nd && (lead_z + i) < prec; ++i) push_b(digs[i]);
                for (int32_t i = lead_z + nd; i < prec; ++i) push_b('0');
            }
        }
        return WritePadded(pfx, pfx_len, body, blen, blen, sp, true, dst_or_null);
    }

    const int32_t sig = (low_c == 'e') ? (prec + 1) : ((prec == 0) ? 1 : prec);
    int32_t nd = 0;
    if (sig > 17 || !TryGrisuFixedDigits(v, false, sig, digs, 380, nd, exp10)) {
        nd = ExtractExactDoubleDigits(v, false, sig, digs, 380, exp10, unsup);
        if (unsup) return 0u;
    }
    const bool use_exp = (low_c == 'e') || (exp10 < -4 || exp10 >= sig);
    if (low_c == 'g' && !alt) {
        while (nd > 1 && digs[nd - 1] == '0') --nd;
    }
    if (use_exp) {
        push_b(digs[0]);
        if (nd > 1 || alt) {
            push_b('.');
            for (int32_t i = 1; i < nd; ++i) push_b(digs[i]);
        }
        push_b(upper ? 'E' : 'e');
        push_b(exp10 < 0 ? '-' : '+');
        int32_t ae = (exp10 < 0) ? -exp10 : exp10;
        if (ae >= 100) {
            push_b(static_cast<uint8_t>('0' + (ae / 100)));
            ae %= 100;
        }
        push_b(static_cast<uint8_t>('0' + (ae / 10)));
        push_b(static_cast<uint8_t>('0' + (ae % 10)));
    } else if (exp10 >= 0) {
        const int32_t int_d = exp10 + 1;
        for (int32_t i = 0; i < int_d; ++i) {
            push_b((i < nd) ? digs[i] : static_cast<uint8_t>('0'));
        }
        if (nd > int_d || alt) {
            push_b('.');
            for (int32_t i = int_d; i < nd; ++i) push_b(digs[i]);
        }
    } else {
        push_b('0');
        push_b('.');
        for (int32_t i = 0; i < (-exp10 - 1); ++i) push_b('0');
        for (int32_t i = 0; i < nd; ++i) push_b(digs[i]);
    }
    return WritePadded(pfx, pfx_len, body, blen, blen, sp, true, dst_or_null);
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t FormatStrArg(const uint8_t *p, uint32_t len,
                                                   const FmtSpecDesc &sp, uint8_t *dst_or_null,
                                                   bool &unsup) {
    (void)unsup;
    uint32_t use_bytes = len;
    uint32_t disp_w = 0u;
    const bool has_prec = (sp.flags & kFmtFlagHasPrec) != 0u;
    const uint32_t max_cp = has_prec ? static_cast<uint32_t>(sp.prec) : 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) {
            if (disp_w >= max_cp) {
                use_bytes = i;
                break;
            }
            ++disp_w;
        }
    }
    return WritePadded(nullptr, 0u, p, use_bytes, disp_w, sp, false, dst_or_null);
}

// ============================================================================
// 3. Architecture-Neutral Logical Cast Specification Codec (expr_cast_spec)
// ============================================================================

inline constexpr uint8_t kLogicalCast = 0x08u;

enum CastDomain : uint8_t {
    kCastDomainNumber = 0u,
    kCastDomainDecimal = 1u,
    kCastDomainDate = 2u,
    kCastDomainTime = 3u,
    kCastDomainSeconds = 4u,
    kCastDomainMillis = 5u,
    kCastDomainMicros = 6u,
    kCastDomainNanos = 7u,
    kCastDomainTimeTzKey = 8u,
    kCastDomainIntervalKey = 9u,
};

struct CastSpec {
    CastDomain src;
    CastDomain dst;
    uint8_t src_width;
    uint8_t src_scale;
    uint8_t dst_width;
    uint8_t dst_scale;
};

TENZZA_HD TENZZA_FORCEINLINE uint64_t EncodeCastSpec(CastSpec v) {
    return static_cast<uint64_t>(v.src) | (static_cast<uint64_t>(v.dst) << 8u) |
           (static_cast<uint64_t>(v.src_width) << 16u) |
           (static_cast<uint64_t>(v.src_scale) << 24u) |
           (static_cast<uint64_t>(v.dst_width) << 32u) |
           (static_cast<uint64_t>(v.dst_scale) << 40u);
}

TENZZA_HD TENZZA_FORCEINLINE CastSpec DecodeCastSpec(uint64_t v) {
    return CastSpec{static_cast<CastDomain>(v & 255u),
                    static_cast<CastDomain>((v >> 8u) & 255u),
                    static_cast<uint8_t>(v >> 16u),
                    static_cast<uint8_t>(v >> 24u),
                    static_cast<uint8_t>(v >> 32u),
                    static_cast<uint8_t>(v >> 40u)};
}

TENZZA_HD TENZZA_FORCEINLINE bool ValidCastDomain(CastDomain kind, uint8_t width, uint8_t scale,
                                                  uint8_t dtype) {
    if (kind == kCastDomainDecimal) {
        return width != 0u && width <= 38u && scale <= width &&
               dtype == (width <= 18u ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128);
    }
    if (width != 0u || scale != 0u || kind > kCastDomainNanos) return false;
    if (kind == kCastDomainNumber) return dtype != TENZZA_DTYPE_VARCHAR;
    return dtype == (kind == kCastDomainDate ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64);
}

TENZZA_HD TENZZA_FORCEINLINE bool ValidCastSpec(uint64_t bits, uint8_t src_dt, uint8_t dst_dt) {
    const CastSpec s = DecodeCastSpec(bits);
    if (s.src == kCastDomainTimeTzKey || s.src == kCastDomainIntervalKey) {
        if ((bits >> 16u) != 0ULL || s.dst != s.src) return false;
        return s.src == kCastDomainTimeTzKey
                   ? (src_dt == TENZZA_DTYPE_I64 && dst_dt == TENZZA_DTYPE_U64)
                   : (src_dt == TENZZA_DTYPE_I128 && dst_dt == TENZZA_DTYPE_I128);
    }
    return (bits >> 48u) == 0ULL &&
           (s.src != kCastDomainNumber || s.dst != kCastDomainNumber) &&
           ValidCastDomain(s.src, s.src_width, s.src_scale, src_dt) &&
           ValidCastDomain(s.dst, s.dst_width, s.dst_scale, dst_dt);
}

// ============================================================================
// 4. DuckDB 1.3.0 Cast-to-String & String-to-Bool / Int / Decimal / Float Rules
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE bool IsAsciiSpace(uint8_t c) {
    return c == static_cast<uint8_t>(' ') ||
           (c >= static_cast<uint8_t>(0x09u) && c <= static_cast<uint8_t>(0x0Du));
}

TENZZA_HD TENZZA_FORCEINLINE bool IsAsciiDigit(uint8_t c) {
    return c >= static_cast<uint8_t>('0') && c <= static_cast<uint8_t>('9');
}

TENZZA_HD TENZZA_FORCEINLINE uint8_t AsciiLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

TENZZA_HD TENZZA_FORCEINLINE bool MatchCiLiteral(const uint8_t *s, uint32_t len, uint32_t pos,
                                                 const char *lit, uint32_t lit_len) {
    if (pos + lit_len > len) return false;
    for (uint32_t i = 0u; i < lit_len; ++i) {
        if (AsciiLower(s[pos + i]) != static_cast<uint8_t>(lit[i])) return false;
    }
    return true;
}

// Exact DuckDB 1.3.0 TryCastStringBool(data, len, result, strict=false): no whitespace trimming.
TENZZA_HD TENZZA_FORCEINLINE bool ParseBoolDuckDB(const uint8_t *s, uint32_t len, uint64_t &out) {
    if (len == 1u) {
        const uint8_t c = AsciiLower(s[0]);
        if (c == 't' || c == 'y' || c == '1') { out = 1ULL; return true; }
        if (c == 'f' || c == 'n' || c == '0') { out = 0ULL; return true; }
    } else if (len == 2u && MatchCiLiteral(s, len, 0u, "no", 2u)) { out = 0ULL; return true; }
    else if (len == 3u && MatchCiLiteral(s, len, 0u, "yes", 3u)) { out = 1ULL; return true; }
    else if (len == 4u && MatchCiLiteral(s, len, 0u, "true", 4u)) { out = 1ULL; return true; }
    else if (len == 5u && MatchCiLiteral(s, len, 0u, "false", 5u)) { out = 0ULL; return true; }
    return false;
}

TENZZA_HD TENZZA_FORCEINLINE bool IsSignedIntCastDType(uint8_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
}
TENZZA_HD TENZZA_FORCEINLINE int64_t CastSignedMinFor(uint8_t dt) {
    return (dt == TENZZA_DTYPE_I8) ? INT8_MIN : ((dt == TENZZA_DTYPE_I16) ? INT16_MIN : ((dt == TENZZA_DTYPE_I32) ? INT32_MIN : INT64_MIN));
}
TENZZA_HD TENZZA_FORCEINLINE int64_t CastSignedMaxFor(uint8_t dt) {
    return (dt == TENZZA_DTYPE_I8) ? INT8_MAX : ((dt == TENZZA_DTYPE_I16) ? INT16_MAX : ((dt == TENZZA_DTYPE_I32) ? INT32_MAX : INT64_MAX));
}
TENZZA_HD TENZZA_FORCEINLINE uint64_t CastUnsignedMaxFor(uint8_t dt) {
    return (dt == TENZZA_DTYPE_U8) ? UINT8_MAX : ((dt == TENZZA_DTYPE_U16) ? UINT16_MAX : ((dt == TENZZA_DTYPE_U32) ? UINT32_MAX : UINT64_MAX));
}

// Exact DuckDB 1.3.0 IntegerCastLoop<int16_t> for scientific exponent [-32768, 32767].
TENZZA_HD TENZZA_FORCEINLINE bool ParseExpI16DuckDB(const uint8_t *s, uint32_t len, uint32_t pos, int16_t &exp_out) {
    if (pos >= len) return false;
    const bool neg = (s[pos] == static_cast<uint8_t>('-'));
    const uint32_t start = (neg || s[pos] == static_cast<uint8_t>('+')) ? (pos + 1u) : pos;
    uint32_t p = start;
    int16_t res = 0;
    while (p < len) {
        if (IsAsciiDigit(s[p])) {
            const int16_t d = static_cast<int16_t>(s[p++] - static_cast<uint8_t>('0'));
            if (neg) { if (res < (INT16_MIN + d) / 10) return false; res = static_cast<int16_t>(res * 10 - d); }
            else { if (res > (INT16_MAX - d) / 10) return false; res = static_cast<int16_t>(res * 10 + d); }
            if (p < len && s[p] == static_cast<uint8_t>('_')) { ++p; if (p >= len || !IsAsciiDigit(s[p])) return false; }
        } else if (IsAsciiSpace(s[p])) {
            while (++p < len) { if (!IsAsciiSpace(s[p])) return false; }
            break;
        } else { return false; }
    }
    exp_out = res;
    return p > start;
}

// Shared DuckDB 1.3.0 IntegerCastLoop skeleton (integer/decimal/exponent/underscore/space rules).
template <typename OnDigit, typename OnDec, typename OnExp, typename OnFin>
TENZZA_HD TENZZA_FORCEINLINE bool RunDuckDbIntCastLoop(const uint8_t *s, uint32_t len, uint32_t start,
                                                       OnDigit on_dig, OnDec on_dec, OnExp on_exp, OnFin on_fin) {
    uint32_t pos = start;
    while (pos < len) {
        if (!IsAsciiDigit(s[pos])) {
            if (s[pos] == static_cast<uint8_t>('.')) {
                const bool before = (pos > start); ++pos; const uint32_t sd = pos;
                while (pos < len && IsAsciiDigit(s[pos])) {
                    if (!on_dec(static_cast<uint8_t>(s[pos++] - static_cast<uint8_t>('0')))) return false;
                    if (pos < len && s[pos] == static_cast<uint8_t>('_')) { ++pos; if (pos >= len || !IsAsciiDigit(s[pos])) return false; }
                }
                if (!(before || pos > sd)) return false;
                if (pos >= len) break;
            }
            if (IsAsciiSpace(s[pos])) { while (++pos < len) { if (!IsAsciiSpace(s[pos])) return false; } break; }
            if ((s[pos] == static_cast<uint8_t>('e') || s[pos] == static_cast<uint8_t>('E')) && pos > start) {
                int16_t exp16 = 0;
                return ParseExpI16DuckDB(s, len, pos + 1u, exp16) && on_exp(exp16);
            }
            return false;
        }
        if (!on_dig(static_cast<uint8_t>(s[pos++] - static_cast<uint8_t>('0')))) return false;
        if (pos < len && s[pos] == static_cast<uint8_t>('_')) { ++pos; if (pos >= len || !IsAsciiDigit(s[pos])) return false; }
    }
    return on_fin() && (pos > start);
}

template <typename StoreT, bool IsSignedStore>
TENZZA_HD TENZZA_FORCEINLINE bool ParseIntDecCore(const uint8_t *s, uint32_t len, uint32_t p, bool neg,
                                                  bool is_signed, int64_t smin, int64_t smax, uint64_t umax,
                                                  uint64_t &out) {
    const uint32_t start = (neg || s[p] == static_cast<uint8_t>('+')) ? (p + 1u) : p;
    StoreT res = 0, dec = 0;
    uint16_t dec_digs = 0u;
    constexpr StoreT kMaxStore = IsSignedStore ? static_cast<StoreT>(INT64_MAX) : static_cast<StoreT>(UINT64_MAX);
    auto on_fin = [&]() -> bool {
        if constexpr (IsSignedStore) {
            if (is_signed) { if (res < smin || res > smax) return false; }
            else if (res < 0 || static_cast<uint64_t>(res) > umax) return false;
        }
        while (dec > static_cast<StoreT>(10)) { dec = static_cast<StoreT>(dec / static_cast<StoreT>(10)); --dec_digs; }
        if (dec_digs == 1u && dec >= static_cast<StoreT>(5)) {
            if (neg) {
                if constexpr (IsSignedStore) { if (res == smin) return false; --res; } else { return false; }
            } else {
                if (static_cast<uint64_t>(res) >= (is_signed ? static_cast<uint64_t>(smax) : umax)) return false;
                ++res;
            }
        }
        out = static_cast<uint64_t>(res);
        return true;
    };
    auto on_dig = [&](uint8_t d) -> bool {
        if constexpr (IsSignedStore) {
            if (neg) { if (res < (INT64_MIN + static_cast<int64_t>(d)) / 10) return false; res = res * 10 - static_cast<int64_t>(d); }
            else { if (res > (INT64_MAX - static_cast<int64_t>(d)) / 10) return false; res = res * 10 + static_cast<int64_t>(d); }
        } else {
            if (res > (UINT64_MAX - static_cast<uint64_t>(d)) / 10ULL) { return false; }
            res = res * 10ULL + static_cast<uint64_t>(d);
        }
        return true;
    };
    auto on_dec = [&](uint8_t d) -> bool {
        if (dec <= static_cast<StoreT>((kMaxStore - static_cast<StoreT>(d)) / static_cast<StoreT>(10))) {
            ++dec_digs; dec = static_cast<StoreT>(dec * static_cast<StoreT>(10) + static_cast<StoreT>(d));
        }
        return true;
    };
    auto on_exp = [&](int16_t exp_val) -> bool {
        int16_t e = exp_val;
        if (e < 0) {
            while (res != 0 && e++ < 0) {
                const StoreT m = static_cast<StoreT>(res % static_cast<StoreT>(10));
                if constexpr (IsSignedStore) dec = (m < 0) ? static_cast<StoreT>(-m) : m; else dec = m;
                res = static_cast<StoreT>(res / static_cast<StoreT>(10));
            }
            if constexpr (IsSignedStore) { if (dec < 0) dec = static_cast<StoreT>(-dec); }
            dec_digs = 1u; return on_fin();
        }
        while (res != 0 && e-- > 0) {
            if constexpr (IsSignedStore) { if (res < INT64_MIN / 10 || res > INT64_MAX / 10) return false; }
            else { if (res > UINT64_MAX / 10ULL) return false; }
            res = static_cast<StoreT>(res * static_cast<StoreT>(10));
        }
        if (dec == 0) return on_fin();
        int16_t de = static_cast<int16_t>(exp_val - static_cast<int16_t>(dec_digs));
        StoreT rem = 0;
        if (de < 0) {
            const uint32_t ne = static_cast<uint32_t>(-static_cast<int32_t>(de));
            constexpr uint32_t kDigs = IsSignedStore ? 19u : 20u;
            if (ne < kDigs) {
                const uint64_t pw = tenzza::common::semantics::Pow10U64(ne);
                rem = static_cast<StoreT>(static_cast<uint64_t>(dec) % pw);
                dec = static_cast<StoreT>(static_cast<uint64_t>(dec) / pw);
            } else if (ne == kDigs) { rem = dec; dec = 0; } else { dec = 0; }
        } else {
            while (de-- > 0) {
                if (dec > static_cast<StoreT>(kMaxStore / static_cast<StoreT>(10))) return false;
                dec = static_cast<StoreT>(dec * static_cast<StoreT>(10));
            }
        }
        dec_digs = static_cast<uint16_t>(dec_digs - static_cast<uint16_t>(exp_val));
        if constexpr (IsSignedStore) {
            if (neg) { if (res < INT64_MIN + dec) return false; res = static_cast<StoreT>(res - dec); }
            else { if (res > INT64_MAX - dec) return false; res = static_cast<StoreT>(res + dec); }
        } else { if (res > UINT64_MAX - dec) return false; res = static_cast<StoreT>(res + dec); }
        dec = rem; return on_fin();
    };
    return RunDuckDbIntCastLoop(s, len, start, on_dig, on_dec, on_exp, on_fin);
}

TENZZA_HD TENZZA_FORCEINLINE bool ParseIntDuckDB(const uint8_t *s, uint32_t len, uint8_t dst_dt, uint64_t &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    if (p >= len) return false;
    const bool is_signed = IsSignedIntCastDType(dst_dt);
    const int64_t smin = CastSignedMinFor(dst_dt), smax = CastSignedMaxFor(dst_dt);
    const uint64_t umax = CastUnsignedMaxFor(dst_dt);
    const bool neg = (s[p] == static_cast<uint8_t>('-'));
    if (neg && !is_signed) {
        if (p + 1u >= len) return false;
        for (uint32_t q = p + 1u; q < len; ++q) { if (s[q] != static_cast<uint8_t>('0')) return false; }
        out = 0ULL; return true;
    }
    if (!neg && len - p >= 2u && s[p] == static_cast<uint8_t>('0') &&
        (AsciiLower(s[p + 1u]) == 'x' || AsciiLower(s[p + 1u]) == 'b')) {
        const bool is_hex = (AsciiLower(s[p + 1u]) == 'x');
        const uint64_t base = is_hex ? 16ULL : 2ULL, lim = is_signed ? static_cast<uint64_t>(smax) : umax;
        uint32_t q = p + 2u;
        if (q >= len) return false;
        uint64_t acc = 0ULL;
        while (q < len) {
            const uint8_t lc = AsciiLower(s[q++]);
            uint64_t d = IsAsciiDigit(lc) ? static_cast<uint64_t>(lc - '0')
                                          : ((is_hex && lc >= 'a' && lc <= 'f') ? (10ULL + static_cast<uint64_t>(lc - 'a')) : base);
            if (d >= base || acc > (lim - d) / base) return false;
            acc = acc * base + d;
            if (q < len && s[q] == static_cast<uint8_t>('_')) {
                ++q; if (q >= len) return false;
                const uint8_t nc = AsciiLower(s[q]);
                if (!(is_hex ? (IsAsciiDigit(nc) || (nc >= 'a' && nc <= 'f')) : (nc == '0' || nc == '1'))) return false;
            }
        }
        out = acc; return true;
    }
    return (dst_dt == TENZZA_DTYPE_U64)
        ? ParseIntDecCore<uint64_t, false>(s, len, p, false, false, 0, 0, umax, out)
        : ParseIntDecCore<int64_t, true>(s, len, p, neg, is_signed, smin, smax, umax, out);
}

TENZZA_HD TENZZA_FORCEINLINE bool ParseDecimal64DuckDB(const uint8_t *s, uint32_t len, int32_t width,
                                                       int32_t scale, uint8_t dst_dt, uint64_t &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    if (p >= len) return false;
    const bool neg = (s[p] == static_cast<uint8_t>('-'));
    if (!neg && len - p >= 2u && s[p] == static_cast<uint8_t>('0') &&
        (AsciiLower(s[p + 1u]) == 'x' || AsciiLower(s[p + 1u]) == 'b')) return false;
    const uint32_t start = (neg || s[p] == static_cast<uint8_t>('+')) ? (p + 1u) : p;
    int64_t res = 0LL;
    const uint8_t w8 = static_cast<uint8_t>(width), sc8 = static_cast<uint8_t>(scale);
    const uint8_t max_sw = (dst_dt == TENZZA_DTYPE_I16) ? 4u : ((dst_dt == TENZZA_DTYPE_I32) ? 9u : 18u);
    const int64_t limit = static_cast<int64_t>(tenzza::common::semantics::Pow10U64(w8));
    uint8_t dig_cnt = 0u, dec_cnt = 0u, exc_dec = 0u, exp_type = 0u;
    bool round_set = false, should_round = false;
    auto on_dig = [&](uint8_t d) -> bool {
        if (res == 0LL && d == 0u) return true;
        if (dig_cnt == static_cast<uint8_t>(w8 - sc8)) return false;
        ++dig_cnt; res = neg ? (res * 10LL - static_cast<int64_t>(d)) : (res * 10LL + static_cast<int64_t>(d));
        return true;
    };
    auto on_dec = [&](uint8_t d) -> bool {
        if (dec_cnt == sc8 && !round_set) { round_set = true; should_round = (d >= 5u); }
        if (static_cast<uint32_t>(dig_cnt) + static_cast<uint32_t>(dec_cnt) < max_sw) {
            ++dec_cnt; res = neg ? (res * 10LL - static_cast<int64_t>(d)) : (res * 10LL + static_cast<int64_t>(d));
        }
        return true;
    };
    auto on_fin = [&]() -> bool {
        if (exp_type != 1u && dec_cnt > sc8) exc_dec = static_cast<uint8_t>(dec_cnt - sc8);
        if (exc_dec != 0u) {
            bool rup = false;
            for (uint8_t i = 0u; i < exc_dec; ++i) { const int64_t m = res % 10LL; rup = neg ? (m <= -5LL) : (m >= 5LL); res /= 10LL; }
            if (exp_type == 1u && rup) res += neg ? -1LL : 1LL;
            dec_cnt = sc8;
        }
        if (exp_type == 0u && round_set && should_round) res += neg ? -1LL : 1LL;
        for (uint8_t i = dec_cnt; i < sc8; ++i) res *= 10LL;
        return neg ? (res > -limit) : (res < limit);
    };
    auto on_exp = [&](int16_t exp16) -> bool {
        int32_t e = static_cast<int32_t>(exp16), dex = (dec_cnt > sc8) ? static_cast<int32_t>(dec_cnt - sc8) : 0;
        if (e > 0) { exp_type = 1u; if (dex > e) { exc_dec = static_cast<uint8_t>(dex - e); e = 0; } else e -= dex; }
        else if (e < 0) exp_type = 2u;
        if (!on_fin()) return false;
        if (e < 0) {
            bool rup = false;
            for (int32_t i = 0; i < -e; ++i) { const int64_t m = res % 10LL; rup = neg ? (m <= -5LL) : (m >= 5LL); res /= 10LL; if (res == 0LL) break; }
            if (rup) res += neg ? -1LL : 1LL;
        } else {
            for (int32_t i = 0; i < e && res != 0LL; ++i) {
                if (dig_cnt == static_cast<uint8_t>(w8 - sc8) ||
                    (neg ? (res <= (-limit) / 10LL) : (res >= limit / 10LL))) return false;
                ++dig_cnt; res *= 10LL;
            }
        }
        return true;
    };
    if (!RunDuckDbIntCastLoop(s, len, start, on_dig, on_dec, on_exp, on_fin) ||
        res < CastSignedMinFor(dst_dt) || res > CastSignedMaxFor(dst_dt)) return false;
    out = static_cast<uint64_t>(res);
    return true;
}
TENZZA_HD TENZZA_FORCEINLINE uint64_t PackIeee754Bits(uint64_t sig, int32_t biased, bool neg, bool is_f32) {
    const uint64_t sign_bit = neg ? (1ULL << (is_f32 ? 31u : 63u)) : 0ULL;
    const int32_t p_bits = is_f32 ? 24 : 53, max_exp = is_f32 ? 255 : 2047;
    if (biased <= 0) biased = (sig == (1ULL << static_cast<uint32_t>(p_bits - 1))) ? 1 : 0;
    else if (sig == (1ULL << static_cast<uint32_t>(p_bits))) {
        sig >>= 1u;
        if (++biased >= max_exp) return sign_bit | (is_f32 ? 0x7F800000ULL : 0x7FF0000000000000ULL);
    }
    const uint32_t mb = is_f32 ? 23u : 52u;
    return sign_bit | (static_cast<uint64_t>(biased) << mb) | (sig & ((1ULL << mb) - 1ULL));
}
TENZZA_HD TENZZA_FORCEINLINE bool ComputeFloatEiselLemire(uint64_t mant, int64_t q, bool neg, bool is_f32, uint64_t &out) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || (!defined(__CUDACC__) && !defined(__HIPCC__))
    const uint64_t sign_bit = neg ? (1ULL << (is_f32 ? 31u : 63u)) : 0ULL;
    const uint64_t inf_bits = sign_bit | (is_f32 ? 0x7F800000ULL : 0x7FF0000000000000ULL);
    if (mant == 0ULL || q < -343LL) { out = sign_bit; return true; }
    if (q > 325LL) { out = inf_bits; return true; }
    if (q < -341LL) return false;
    uint64_t p_lo = 0ULL, p_hi = 0ULL; int32_t e2_p5 = 0;
    if (q >= 0LL) {
        const uint64_t lo = flt::kDoublePow5Split[q][0], hi = flt::kDoublePow5Split[q][1];
        p_hi = (hi << 3u) | (lo >> 61u); p_lo = lo << 3u; e2_p5 = flt::Pow5Bits(static_cast<int32_t>(q)) - 128;
    } else {
        const uint64_t lo = flt::kDoublePow5InvSplit[-q][0], hi = flt::kDoublePow5InvSplit[-q][1];
        const uint64_t ilo = lo - 1ULL, ihi = hi - (lo == 0ULL ? 1ULL : 0ULL);
        p_hi = (ihi << 3u) | (ilo >> 61u); p_lo = ilo << 3u; e2_p5 = -127 - flt::Pow5Bits(static_cast<int32_t>(-q));
    }
    const int32_t lz = Clz64(mant);
    const uint64_t m_norm = mant << static_cast<uint32_t>(lz);
    uint64_t mid_lo = 0ULL, hi = 0ULL, lo_lo = 0ULL, lo_hi = 0ULL;
    flt::Umul128(m_norm, p_hi, mid_lo, hi); flt::Umul128(m_norm, p_lo, lo_lo, lo_hi);
    const uint64_t mid = mid_lo + lo_hi;
    if (mid < mid_lo) ++hi;
    const int32_t up = static_cast<int32_t>(hi >> 63u), bias = is_f32 ? 127 : 1023, p_bits = is_f32 ? 24 : 53;
    const int32_t biased = static_cast<int32_t>(q) - lz + e2_p5 + 190 + up + bias;
    if (biased >= (is_f32 ? 255 : 2047)) { out = inf_bits; return true; }
    const int32_t sh = (63 + up) - p_bits + ((biased <= 0) ? (1 - biased) : 0);
    if (sh > 64) { out = sign_bit; return true; }
    if (sh == 64) return false;
    const uint64_t rem_hi = hi & ((1ULL << static_cast<uint32_t>(sh)) - 1ULL), half = 1ULL << static_cast<uint32_t>(sh - 1);
    uint64_t sig = hi >> static_cast<uint32_t>(sh);
    if (biased > 0 && q >= 0LL && q <= (is_f32 ? 10LL : 23LL)) {
        if (rem_hi > half || (rem_hi == half && (mid != 0ULL || (sig & 1ULL) != 0ULL))) ++sig;
        out = PackIeee754Bits(sig, biased, neg, is_f32); return true;
    }
    if (mid >= (~0ULL - 9ULL) || (rem_hi == half && mid == 0ULL)) {
        if (biased > 0 && q < 0LL && q >= (is_f32 ? -17LL : -4LL)) {
            if (rem_hi == half || rem_hi + 1ULL == half) {
                uint64_t p5 = 1ULL; for (int64_t k = 0LL; k < -q; ++k) p5 *= 5ULL;
                uint64_t rlo = 0ULL, rhi = 0ULL, llo = mant, lhi = 0ULL;
                flt::Umul128((sig << 1u) | 1ULL, p5, rlo, rhi);
                const int32_t s2 = (biased - bias - p_bits) - static_cast<int32_t>(q);
                if (s2 > 0 && s2 < 64) { const uint32_t u = static_cast<uint32_t>(s2); rhi = (rhi << u) | (rlo >> (64u - u)); rlo <<= u; }
                else if (s2 < 0 && -s2 < 64) { const uint32_t u = static_cast<uint32_t>(-s2); lhi = llo >> (64u - u); llo <<= u; }
                else if (s2 != 0) { return false; }
                if ((lhi > rhi) || (lhi == rhi && llo > rlo) || (lhi == rhi && llo == rlo && (sig & 1ULL) != 0ULL)) ++sig;
            } else if (rem_hi > half) { ++sig; }
            out = PackIeee754Bits(sig, biased, neg, is_f32); return true;
        }
        return false;
    }
    out = PackIeee754Bits(sig + ((rem_hi >= half) ? 1ULL : 0ULL), biased, neg, is_f32);
    return true;
#else
    (void)mant; (void)q; (void)neg; (void)is_f32; (void)out; return false;
#endif
}
TENZZA_HD TENZZA_FORCEINLINE uint64_t BigUIntRoundFloat(const uint8_t *digs, uint32_t nd,
                                                        int32_t dec_pt, bool add_one, bool neg, bool is_f32) {
    const uint64_t sign_bit = neg ? (1ULL << (is_f32 ? 31u : 63u)) : 0ULL;
    const uint64_t inf_bits = sign_bit | (is_f32 ? 0x7F800000ULL : 0x7FF0000000000000ULL);
    const int32_t q10 = dec_pt - static_cast<int32_t>(nd);
    BigUInt num{}, den{}; num.SetU64(0ULL); den.SetU64(1ULL);
    for (uint32_t i = 0u; i < nd; i += 9u) {
        uint32_t chunk = 0u, mult = 1u;
        for (uint32_t j = 0u; j < 9u && (i + j) < nd; ++j) { chunk = chunk * 10u + digs[i + j]; mult *= 10u; }
        num.MulSmall(mult); num.AddSmall(chunk);
    }
    if (add_one) num.AddSmall(1u);
    if (q10 >= 0) { num.MulPow5(static_cast<uint32_t>(q10)); } else { den.MulPow5(static_cast<uint32_t>(-q10)); }
    int32_t diff = num.BitLen() - den.BitLen();
    if (diff > 0) { den.ShiftLeft(static_cast<uint32_t>(diff)); } else if (diff < 0) { num.ShiftLeft(static_cast<uint32_t>(-diff)); }
    if (BigUInt::Cmp(num, den) < 0) { num.ShiftLeft(1u); --diff; }
    const int32_t p_bits = is_f32 ? 24 : 53, biased = diff + q10 + (is_f32 ? 127 : 1023);
    if (biased >= (is_f32 ? 255 : 2047)) return inf_bits;
    const int32_t req = (biased <= 0) ? (p_bits + biased - 1) : p_bits;
    if (req < 0) return sign_bit;
    uint64_t sig = 0ULL;
    for (int32_t i = 0; i < req; ++i) {
        sig <<= 1u;
        if (BigUInt::Cmp(num, den) >= 0) { num.Sub(den); sig |= 1ULL; }
        num.ShiftLeft(1u);
    }
    const int32_t rc = BigUInt::Cmp(num, den);
    if (rc > 0 || (rc == 0 && (sig & 1ULL) != 0ULL)) ++sig;
    return PackIeee754Bits(sig, biased, neg, is_f32);
}
TENZZA_HD TENZZA_FORCEINLINE uint64_t ParseFloatBigUIntFallback(const uint8_t *s, uint32_t start, uint32_t end,
                                                                bool neg, bool is_f32) {
    const uint64_t sign_bit = neg ? (1ULL << (is_f32 ? 31u : 63u)) : 0ULL;
    const uint64_t inf_bits = sign_bit | (is_f32 ? 0x7F800000ULL : 0x7FF0000000000000ULL);
    uint8_t digs[80]; uint32_t nd = 0u, sig_start = end, p = start;
    int64_t dec_pt = 0LL; bool seen_dot = false, trunc = false;
    for (; p < end; ++p) {
        const uint8_t c = s[p];
        if (IsAsciiDigit(c)) {
            const uint8_t d = static_cast<uint8_t>(c - static_cast<uint8_t>('0'));
            if (nd > 0u || d != 0u) {
                if (nd == 0u) sig_start = p;
                if (nd < 80u) { digs[nd++] = d; } else if (d != 0u) { trunc = true; }
                if (!seen_dot) ++dec_pt;
            } else if (seen_dot) { --dec_pt; }
        } else if (c == static_cast<uint8_t>('.') && !seen_dot) { seen_dot = true; } else { break; }
    }
    const uint32_t parse_end = p;
    if (nd == 0u) return sign_bit;
    if (p < end && (s[p] == static_cast<uint8_t>('e') || s[p] == static_cast<uint8_t>('E'))) {
        ++p; const bool eneg = (p < end && s[p] == static_cast<uint8_t>('-'));
        if (eneg || (p < end && s[p] == static_cast<uint8_t>('+'))) ++p;
        int64_t le = 0LL;
        while (p < end && IsAsciiDigit(s[p])) {
            if (le < 0x10000LL) le = le * 10LL + static_cast<int64_t>(s[p] - static_cast<uint8_t>('0'));
            ++p;
        }
        dec_pt += eneg ? -le : le;
    }
    if (dec_pt > (is_f32 ? 40LL : 310LL)) return inf_bits;
    if (dec_pt < (is_f32 ? -48LL : -326LL)) return sign_bit;
    const int32_t dp = static_cast<int32_t>(dec_pt);
    const uint64_t lo = BigUIntRoundFloat(digs, nd, dp, false, neg, is_f32);
    if (!trunc) return lo;
    const uint64_t hi = BigUIntRoundFloat(digs, nd, dp, true, neg, is_f32);
    if (lo == hi) return lo;
    const uint64_t alo = lo & ~sign_bit;
    const uint32_t mb = is_f32 ? 23u : 52u;
    const int32_t bias = is_f32 ? 127 : 1023, eb = static_cast<int32_t>(alo >> mb), k = dp - 1;
    const uint64_t frac = alo & ((1ULL << mb) - 1ULL);
    const uint64_t m = (eb == 0) ? (2ULL * frac + 1ULL) : (2ULL * ((1ULL << mb) | frac) + 1ULL);
    const int32_t p2 = ((eb == 0) ? (-bias - static_cast<int32_t>(mb)) : (eb - bias - static_cast<int32_t>(mb) - 1)) - k;
    BigUInt num{}, den{}; num.SetU64(m); den.SetU64(1ULL);
    if (p2 > 0) { num.ShiftLeft(static_cast<uint32_t>(p2)); } else if (p2 < 0) { den.ShiftLeft(static_cast<uint32_t>(-p2)); }
    if (k < 0) { num.MulPow5(static_cast<uint32_t>(-k)); } else if (k > 0) { den.MulPow5(static_cast<uint32_t>(k)); }
    int32_t cmp = 0;
    for (uint32_t q = sig_start; q < parse_end; ++q) {
        if (s[q] == static_cast<uint8_t>('.')) continue;
        const uint32_t ds = static_cast<uint32_t>(s[q] - static_cast<uint8_t>('0')), dm = num.DivDigit(den);
        if (ds != dm) { cmp = (ds > dm) ? 1 : -1; break; }
        num.MulSmall(10u);
        if (num.n == 0u) {
            for (uint32_t r = q + 1u; r < parse_end; ++r) { if (s[r] > '0' && s[r] <= '9') { cmp = 1; break; } }
            break;
        }
    }
    if (cmp == 0 && num.n != 0u) cmp = -1;
    return (cmp > 0 || (cmp == 0 && (lo & 1ULL) != 0ULL)) ? hi : lo;
}
TENZZA_HD TENZZA_FORCEINLINE bool ParseFloatDuckDB(const uint8_t *s, uint32_t len, bool is_f32, uint64_t &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    if (p >= len) return false;
    if (s[p] == static_cast<uint8_t>('+')) { ++p; if (p >= len) return false; }
    const uint32_t num_start = p;
    const bool neg = (s[p] == static_cast<uint8_t>('-'));
    if (neg) { ++p; if (p >= len) return false; }
    const uint32_t start_digits = p; uint32_t num_end = p;
    bool pns_valid = false, too_many = false; uint64_t mant = 0ULL; int64_t exp = 0LL, exp_num = 0LL;
    auto scan_digs = [&](uint32_t &q, uint32_t lim, uint64_t &acc, uint64_t stop_at, int64_t &sk_us) -> bool {
        while ((stop_at == 0ULL || acc < stop_at) && q < lim && IsAsciiDigit(s[q])) {
            acc = acc * 10ULL + static_cast<uint64_t>(s[q++] - static_cast<uint8_t>('0'));
            if (q < lim && s[q] == static_cast<uint8_t>('_')) { ++q; ++sk_us; if (q >= lim || !IsAsciiDigit(s[q])) return false; }
        }
        return true;
    };
    if (IsAsciiDigit(s[p]) || s[p] == static_cast<uint8_t>('.')) {
        int64_t sk0 = 0LL; bool ok = scan_digs(p, len, mant, 0ULL, sk0);
        const uint32_t end_int = p; int64_t dcnt = static_cast<int64_t>(end_int - start_digits);
        if (ok && p < len && s[p] == static_cast<uint8_t>('.')) {
            ++p;
            auto skip8 = [&]() -> bool {
                if (p + 8u > len) return false;
                for (uint32_t k = 0u; k < 8u; ++k) { if (!IsAsciiDigit(s[p + k])) return false; }
                for (uint32_t k = 0u; k < 8u; ++k) mant = mant * 10ULL + static_cast<uint64_t>(s[p++] - '0');
                return true;
            };
            if (skip8()) { (void)skip8(); }
            int64_t sk = 0LL; ok = scan_digs(p, len, mant, 0ULL, sk);
            exp = static_cast<int64_t>(end_int + 1u) - static_cast<int64_t>(p) + sk; dcnt -= exp;
        }
        if (ok && dcnt > 0LL) {
            if (p < len && (s[p] == static_cast<uint8_t>('e') || s[p] == static_cast<uint8_t>('E'))) {
                ++p; const bool eneg = (p < len && s[p] == static_cast<uint8_t>('-'));
                if (eneg || (p < len && s[p] == static_cast<uint8_t>('+'))) ++p;
                if (p >= len || !IsAsciiDigit(s[p])) { ok = false; } else {
                    while (p < len && IsAsciiDigit(s[p])) {
                        if (exp_num < 0x10000LL) exp_num = exp_num * 10LL + static_cast<int64_t>(s[p] - '0');
                        ++p; if (p < len && s[p] == static_cast<uint8_t>('_')) { ++p; if (p >= len || !IsAsciiDigit(s[p])) { ok = false; break; } }
                    }
                    if (eneg) { exp_num = -exp_num; }
                    exp += exp_num;
                }
            }
            num_end = p; while (p < len && IsAsciiSpace(s[p])) ++p;
            if (ok && p == len) {
                if (dcnt > 19LL) {
                    for (uint32_t st = start_digits; st < num_end && (s[st] == '0' || s[st] == '.'); ++st) { if (s[st] == '0') --dcnt; }
                    if (dcnt > 19LL) {
                        too_many = true; mant = 0ULL; uint32_t q = start_digits; int64_t sk = 0LL;
                        constexpr uint64_t kMin19 = 1000000000000000000ULL;
                        ok = scan_digs(q, num_end, mant, kMin19, sk);
                        if (ok && mant >= kMin19) { exp = static_cast<int64_t>(end_int) - static_cast<int64_t>(q) + exp_num; }
                        else if (ok && q < num_end && s[q] == static_cast<uint8_t>('.')) {
                            ++q; const uint32_t fa = q; sk = 0LL; ok = scan_digs(q, num_end, mant, kMin19, sk);
                            exp = static_cast<int64_t>(fa) - static_cast<int64_t>(q) + exp_num + sk;
                        }
                    }
                }
                if (ok) pns_valid = true;
            }
        }
    }
    if (!pns_valid) {
        uint32_t q = neg ? (num_start + 1u) : num_start; uint64_t spec = 0ULL;
        if (MatchCiLiteral(s, len, q, "nan", 3u)) {
            q += 3u;
            if (q < len && s[q] == static_cast<uint8_t>('(')) {
                for (uint32_t k = q + 1u; k < len; ++k) {
                    if (s[k] == ')') { q = k + 1u; break; }
                    const uint8_t c = s[k];
                    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || IsAsciiDigit(c) || c == '_')) break;
                }
            }
            spec = is_f32 ? (neg ? 0xFFC00000ULL : 0x7FC00000ULL) : (neg ? 0xFFF8000000000000ULL : 0x7FF8000000000000ULL);
        } else if (MatchCiLiteral(s, len, q, "inf", 3u)) {
            q += MatchCiLiteral(s, len, q + 3u, "inity", 5u) ? 8u : 3u;
            spec = is_f32 ? (neg ? 0xFF800000ULL : 0x7F800000ULL) : (neg ? 0xFFF0000000000000ULL : 0x7FF0000000000000ULL);
        } else { return false; }
        while (q < len && IsAsciiSpace(s[q])) ++q;
        if (q != len) return false;
        out = spec; return true;
    }
    if (!too_many && exp >= (is_f32 ? -10LL : -22LL) && exp <= (is_f32 ? 10LL : 22LL) && mant <= (is_f32 ? (1ULL << 24u) : (1ULL << 53u))) {
        constexpr double kP10[23] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
        if (is_f32) {
            const float f = static_cast<float>(mant), p10 = static_cast<float>(kP10[exp < 0LL ? -exp : exp]);
            out = static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(neg ? -(exp < 0LL ? f / p10 : f * p10) : (exp < 0LL ? f / p10 : f * p10)));
        } else {
            const double d = static_cast<double>(mant), p10 = kP10[exp < 0LL ? -exp : exp];
            out = tenzza::common::semantics::DoubleToBits(neg ? -(exp < 0LL ? d / p10 : d * p10) : (exp < 0LL ? d / p10 : d * p10));
        }
        return true;
    }
    uint64_t r1 = 0ULL;
    bool ok = ComputeFloatEiselLemire(mant, exp, neg, is_f32, r1);
    if (ok && too_many) { uint64_t r2 = 0ULL; ok = ComputeFloatEiselLemire(mant + 1ULL, exp, neg, is_f32, r2) && (r1 == r2); }
    out = ok ? r1 : ParseFloatBigUIntFallback(s, start_digits, num_end, neg, is_f32);
    return true;
}
TENZZA_HD TENZZA_FORCEINLINE uint32_t CastBoolToString(bool v, uint8_t *dst_or_null) {
    const char *s = v ? "true" : "false"; const uint32_t n = v ? 4u : 5u;
    if (dst_or_null) { for (uint32_t i = 0u; i < n; ++i) dst_or_null[i] = static_cast<uint8_t>(s[i]); }
    return n;
}
TENZZA_HD TENZZA_FORCEINLINE uint32_t CastIntToString(uint64_t raw_u64, bool is_signed, uint8_t *dst_or_null) {
    return FormatIntArg(raw_u64, is_signed, FmtSpecDesc{0u, static_cast<uint8_t>(is_signed ? 'd' : 'u'), kFmtAlignDefault, ' ', 0u, 0u, 0u, 0u}, dst_or_null);
}
} // namespace tenzza::common::text::printf_cast
