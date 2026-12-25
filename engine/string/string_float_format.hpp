// SPDX-License-Identifier: Apache-2.0
// Exact shortest round-trip IEEE-754 float/double to VARCHAR formatter
// matching DuckDB 1.3.0 duckdb_fmt::format("{}") bit-for-bit on GPU and CPU.
// Binary64: Ryu 128-bit; Binary32: Grisu3 + Ryu double fallback (matches DuckDB fmt).
// Portable NVIDIA CUDA + AMD ROCm HIP + Host C++20.
#pragma once

#include "common/text_and_format/float_format.hpp"
#include "runtime/duckdb_semantics.hpp"

#include <cstdint>
#include <cstring>

namespace tenzza::string::flt {

using tenzza::common::text::flt::GrisuMul;
using tenzza::common::text::flt::kDoublePow5InvSplit;
using tenzza::common::text::flt::kDoublePow5Split;
using tenzza::common::text::flt::kGrisuPow10Exp;
using tenzza::common::text::flt::kGrisuPow10Sig;
using tenzza::common::text::flt::kPow10U64;
using tenzza::common::text::flt::kPow5Bitcount;
using tenzza::common::text::flt::kPow5InvBitcount;
using tenzza::common::text::flt::Log10Pow2;
using tenzza::common::text::flt::Log10Pow5;
using tenzza::common::text::flt::MultipleOfPow2_64;
using tenzza::common::text::flt::MultipleOfPow5_64;
using tenzza::common::text::flt::MulShift64;
using tenzza::common::text::flt::MulShiftAll64;
using tenzza::common::text::flt::Pow5Bits;
using tenzza::common::text::flt::Pow5Factor64;
using tenzza::common::text::flt::ShiftRight128;
using tenzza::common::text::flt::Umul128;

TENZZA_DEV inline void ShortestDecimalDouble(uint64_t ieee_mantissa, uint32_t ieee_exponent,
                                                uint64_t &out_mantissa, int32_t &out_exponent) {
    int32_t e2;
    uint64_t m2;
    if (ieee_exponent == 0u) {
        e2 = 1 - 1023 - 52 - 2;
        m2 = ieee_mantissa;
    } else {
        e2 = static_cast<int32_t>(ieee_exponent) - 1023 - 52 - 2;
        m2 = (1ULL << 52u) | ieee_mantissa;
    }
    const bool even = (m2 & 1ULL) == 0ULL;
    const bool accept_bounds = even;
    const uint64_t mv = 4ULL * m2;
    const uint32_t mm_shift = (ieee_mantissa != 0ULL || ieee_exponent <= 1u) ? 1u : 0u;

    uint64_t vr, vp, vm;
    int32_t e10;
    bool vm_is_trailing_zeros = false;
    bool vr_is_trailing_zeros = false;

    if (e2 >= 0) {
        const uint32_t q = Log10Pow2(e2) - (e2 > 3 ? 1u : 0u);
        e10 = static_cast<int32_t>(q);
        const int32_t k = kPow5InvBitcount + Pow5Bits(static_cast<int32_t>(q)) - 1;
        const int32_t i = -e2 + static_cast<int32_t>(q) + k;
        vr = MulShiftAll64(m2, kDoublePow5InvSplit[q], i, vp, vm, mm_shift);
        if (q <= 21u) {
            if (mv % 5ULL == 0ULL) {
                vr_is_trailing_zeros = MultipleOfPow5_64(mv, q);
            } else if (accept_bounds) {
                vm_is_trailing_zeros = MultipleOfPow5_64(mv - 1ULL - mm_shift, q);
            } else {
                vp -= MultipleOfPow5_64(mv + 2ULL, q) ? 1ULL : 0ULL;
            }
        }
    } else {
        const uint32_t q = Log10Pow5(-e2) - (-e2 > 1 ? 1u : 0u);
        e10 = static_cast<int32_t>(q) + e2;
        const int32_t i = -e2 - static_cast<int32_t>(q);
        const int32_t k = Pow5Bits(i) - kPow5Bitcount;
        const int32_t j = static_cast<int32_t>(q) - k;
        vr = MulShiftAll64(m2, kDoublePow5Split[i], j, vp, vm, mm_shift);
        if (q <= 1u) {
            vr_is_trailing_zeros = true;
            if (accept_bounds) {
                vm_is_trailing_zeros = (mm_shift == 1u);
            } else {
                --vp;
            }
        } else if (q < 63u) {
            vr_is_trailing_zeros = MultipleOfPow2_64(mv, q - 1u);
        }
    }

    int32_t removed = 0;
    uint8_t last_removed_digit = 0u;
    uint64_t output;
    if (vm_is_trailing_zeros || vr_is_trailing_zeros) {
        for (;;) {
            const uint64_t vp_div10 = vp / 10ULL;
            const uint64_t vm_div10 = vm / 10ULL;
            if (vp_div10 <= vm_div10) break;
            const uint32_t vm_mod10 = static_cast<uint32_t>(vm % 10ULL);
            const uint64_t vr_div10 = vr / 10ULL;
            const uint32_t vr_mod10 = static_cast<uint32_t>(vr % 10ULL);
            vm_is_trailing_zeros &= (vm_mod10 == 0u);
            vr_is_trailing_zeros &= (last_removed_digit == 0u);
            last_removed_digit = static_cast<uint8_t>(vr_mod10);
            vr = vr_div10; vp = vp_div10; vm = vm_div10;
            ++removed;
        }
        if (vm_is_trailing_zeros) {
            for (;;) {
                const uint64_t vm_div10 = vm / 10ULL;
                const uint32_t vm_mod10 = static_cast<uint32_t>(vm % 10ULL);
                if (vm_mod10 != 0u) break;
                const uint64_t vp_div10 = vp / 10ULL;
                const uint64_t vr_div10 = vr / 10ULL;
                const uint32_t vr_mod10 = static_cast<uint32_t>(vr % 10ULL);
                vr_is_trailing_zeros &= (last_removed_digit == 0u);
                last_removed_digit = static_cast<uint8_t>(vr_mod10);
                vr = vr_div10; vp = vp_div10; vm = vm_div10;
                ++removed;
            }
        }
        if (vr_is_trailing_zeros && last_removed_digit == 5u && (vr % 2ULL) == 0ULL) {
            last_removed_digit = 4u;
        }
        output = vr + ((vr == vm && (!accept_bounds || !vm_is_trailing_zeros)) ||
                       last_removed_digit >= 5u ? 1ULL : 0ULL);
    } else {
        bool round_up = false;
        const uint64_t vp_div100 = vp / 100ULL;
        const uint64_t vm_div100 = vm / 100ULL;
        if (vp_div100 > vm_div100) {
            const uint64_t vr_div100 = vr / 100ULL;
            const uint32_t vr_mod100 = static_cast<uint32_t>(vr % 100ULL);
            round_up = (vr_mod100 >= 50u);
            vr = vr_div100; vp = vp_div100; vm = vm_div100;
            removed += 2;
        }
        for (;;) {
            const uint64_t vp_div10 = vp / 10ULL;
            const uint64_t vm_div10 = vm / 10ULL;
            if (vp_div10 <= vm_div10) break;
            const uint64_t vr_div10 = vr / 10ULL;
            const uint32_t vr_mod10 = static_cast<uint32_t>(vr % 10ULL);
            round_up = (vr_mod10 >= 5u);
            vr = vr_div10; vp = vp_div10; vm = vm_div10;
            ++removed;
        }
        output = vr + ((vr == vm || round_up) ? 1ULL : 0ULL);
    }
    out_mantissa = output;
    out_exponent = e10 + removed;
}

// Exact port of duckdb_fmt Grisu3 binary32 digit generator (returns false -> fallback to double).
TENZZA_DEV inline bool TryGrisu3Float32(double promoted, uint8_t digits_out[24],
                                           int32_t &num_digits_out, int32_t &exp_out) {
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &promoted, sizeof(bits));
    const uint64_t implicit_bit = 1ULL << 52u;
    const uint64_t sig_mask = implicit_bit - 1ULL;
    const int32_t biased_e = static_cast<int32_t>((bits & ~sig_mask) >> 52u) & 0x7FF;
    uint64_t f = bits & sig_mask;
    int32_t e = 0;
    if (biased_e != 0) {
        f += implicit_bit;
        e = biased_e - 1075;
    } else {
        e = 1 - 1075;
    }
    constexpr int32_t kMinNormalE = (-125) - 53; // FLT_MIN_EXP - DBL_MANT_DIG = -178
    uint64_t half_ulp = 1ULL << (53 - 24 - 1);   // 1 << 28
    if (kMinNormalE > e) half_ulp <<= (kMinNormalE - e);

    uint64_t upper_f = f + half_ulp;
    int32_t upper_e = e;
    while ((upper_f & (1ULL << 63u)) == 0ULL) {
        upper_f <<= 1u;
        --upper_e;
    }
    uint64_t lower_f = f - (half_ulp >> ((f == implicit_bit && e > kMinNormalE) ? 1u : 0u));
    lower_f <<= (e - upper_e);

    // Normalize value (f, e) to 64 bits.
    while ((f & (1ULL << 53u)) == 0ULL) { f <<= 1u; --e; }
    f <<= 10u;
    e -= 10;

    // Cached power of 10.
    const int32_t min_exp = -60 - (e + 64);
    const uint64_t one_over_log2_10 = 0x4d104d42ULL;
    int32_t idx = static_cast<int32_t>(
        static_cast<int64_t>((min_exp + 63) * static_cast<int64_t>(one_over_log2_10) +
                             ((1ULL << 32u) - 1ULL)) >> 32);
    idx = (idx + 347) / 8 + 1;
    const int32_t cached_exp10 = -348 + idx * 8;
    const uint64_t cp_f = kGrisuPow10Sig[idx];
    const int32_t cp_e = kGrisuPow10Exp[idx];

    const uint64_t v_f = GrisuMul(f, cp_f);
    const int32_t v_e = e + cp_e + 64;
    const uint64_t b_lo = GrisuMul(lower_f, cp_f) - 1ULL;
    const uint64_t b_hi = GrisuMul(upper_f, cp_f) + 1ULL;
    const uint64_t diff = b_hi - v_f;
    uint64_t error = b_hi - b_lo;

    const uint32_t shift = static_cast<uint32_t>(-v_e);
    const uint64_t one_f = 1ULL << shift;
    uint32_t integral = static_cast<uint32_t>(b_hi >> shift);
    uint64_t fractional = b_hi & (one_f - 1ULL);
    int32_t exp = 1;
    for (uint32_t x = integral; x >= 10u; x /= 10u) ++exp;

    int32_t size = 0;
    auto on_digit = [&](uint8_t digit, uint64_t divisor, uint64_t remainder,
                        uint64_t err, int32_t cur_exp, bool is_int) -> int32_t {
        digits_out[size++] = digit;
        if (remainder >= err) return 0; // more
        const uint64_t unit = is_int ? 1ULL : kPow10U64[-cur_exp];
        const uint64_t up = (diff - 1ULL) * unit;
        while (remainder < up && err - remainder >= divisor &&
               (remainder + divisor < up || up - remainder >= remainder + divisor - up)) {
            --digits_out[size - 1];
            remainder += divisor;
        }
        const uint64_t down = (diff + 1ULL) * unit;
        if (remainder < down && err - remainder >= divisor &&
            (remainder + divisor < down || down - remainder > remainder + divisor - down)) {
            return -1; // error
        }
        return (2ULL * unit <= remainder && remainder <= err - 4ULL * unit) ? 1 : -1;
    };

    do {
        const uint32_t div = static_cast<uint32_t>(kPow10U64[exp - 1]);
        const uint32_t d = integral / div;
        integral %= div;
        --exp;
        const uint64_t rem = (static_cast<uint64_t>(integral) << shift) + fractional;
        const int32_t rc = on_digit(static_cast<uint8_t>('0' + d), kPow10U64[exp] << shift,
                                    rem, error, exp, true);
        if (rc != 0) {
            if (rc < 0) return false;
            num_digits_out = size;
            exp_out = exp - cached_exp10;
            return true;
        }
    } while (exp > 0);

    for (;;) {
        fractional *= 10ULL;
        error *= 10ULL;
        const uint8_t d = static_cast<uint8_t>('0' + static_cast<uint8_t>(fractional >> shift));
        fractional &= (one_f - 1ULL);
        --exp;
        const int32_t rc = on_digit(d, one_f, fractional, error, exp, false);
        if (rc != 0) {
            if (rc < 0) return false;
            num_digits_out = size;
            exp_out = exp - cached_exp10;
            return true;
        }
    }
}

TENZZA_DEV inline uint32_t PrettifyDuckDbFloat(bool neg, const uint8_t *digits, int32_t num_digits,
                                                  int32_t exp, uint8_t *dst) {
    uint32_t pos = 0u;
    auto emit = [&](uint8_t c) {
        if (dst) dst[pos] = c;
        ++pos;
    };
    if (neg) emit('-');
    const int32_t full_exp = num_digits + exp;
    const int32_t exp_sci = full_exp - 1;
    if (exp_sci < -4 || exp_sci >= 16) {
        emit(digits[0]);
        if (num_digits > 1) {
            emit('.');
            for (int32_t i = 1; i < num_digits; ++i) emit(digits[i]);
        }
        emit('e');
        int32_t ae = exp_sci;
        if (ae < 0) { emit('-'); ae = -ae; } else { emit('+'); }
        if (ae >= 100) {
            emit(static_cast<uint8_t>('0' + (ae / 100)));
            ae %= 100;
            emit(static_cast<uint8_t>('0' + (ae / 10)));
            emit(static_cast<uint8_t>('0' + (ae % 10)));
        } else {
            emit(static_cast<uint8_t>('0' + (ae / 10)));
            emit(static_cast<uint8_t>('0' + (ae % 10)));
        }
        return pos;
    }
    if (num_digits <= full_exp) {
        for (int32_t i = 0; i < num_digits; ++i) emit(digits[i]);
        for (int32_t i = num_digits; i < full_exp; ++i) emit('0');
        emit('.');
        emit('0');
        return pos;
    }
    if (full_exp > 0) {
        for (int32_t i = 0; i < full_exp; ++i) emit(digits[i]);
        emit('.');
        for (int32_t i = full_exp; i < num_digits; ++i) emit(digits[i]);
        return pos;
    }
    emit('0');
    emit('.');
    for (int32_t i = 0; i < -full_exp; ++i) emit('0');
    for (int32_t i = 0; i < num_digits; ++i) emit(digits[i]);
    return pos;
}

TENZZA_DEV inline uint32_t FormatSpecialOrZero(bool neg, bool is_inf, bool is_nan, uint8_t *dst) {
    uint32_t pos = 0u;
    if (neg) { if (dst) dst[pos] = '-'; ++pos; }
    if (is_inf) {
        if (dst) { dst[pos] = 'i'; dst[pos + 1] = 'n'; dst[pos + 2] = 'f'; }
    } else if (is_nan) {
        if (dst) { dst[pos] = 'n'; dst[pos + 1] = 'a'; dst[pos + 2] = 'n'; }
    } else {
        if (dst) { dst[pos] = '0'; dst[pos + 1] = '.'; dst[pos + 2] = '0'; }
    }
    return pos + 3u;
}

TENZZA_DEV inline uint32_t FormatFloat64(double v, uint8_t *dst) {
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &v, sizeof(bits));
    const bool neg = (bits >> 63u) != 0ULL;
    const uint32_t exp_bits = static_cast<uint32_t>((bits >> 52u) & 0x7FFu);
    const uint64_t mant = bits & 0xFFFFFFFFFFFFFULL;
    if (exp_bits == 0x7FFu) return FormatSpecialOrZero(neg, mant == 0ULL, mant != 0ULL, dst);
    if (exp_bits == 0u && mant == 0ULL) return FormatSpecialOrZero(neg, false, false, dst);
    uint64_t dec_m = 0ULL;
    int32_t dec_e = 0;
    ShortestDecimalDouble(mant, exp_bits, dec_m, dec_e);
    while (dec_m >= 10ULL && (dec_m % 10ULL) == 0ULL) { dec_m /= 10ULL; ++dec_e; }
    uint8_t rev[24];
    int32_t nd = 0;
    uint64_t t = dec_m;
    do { rev[nd++] = static_cast<uint8_t>('0' + (t % 10ULL)); t /= 10ULL; } while (t > 0ULL);
    uint8_t digits[24];
    for (int32_t i = 0; i < nd; ++i) digits[i] = rev[nd - 1 - i];
    return PrettifyDuckDbFloat(neg, digits, nd, dec_e, dst);
}

TENZZA_DEV inline uint32_t FormatFloat32(float v, uint8_t *dst) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const bool neg = (bits >> 31u) != 0u;
    const uint32_t exp_bits = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp_bits == 0xFFu) return FormatSpecialOrZero(neg, mant == 0u, mant != 0u, dst);
    if (exp_bits == 0u && mant == 0u) return FormatSpecialOrZero(neg, false, false, dst);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    float abs_f = 0.0f;
    std::memcpy(&abs_f, &abs_bits, sizeof(abs_f));
    uint8_t digits[24];
    int32_t nd = 0;
    int32_t de = 0;
    if (TryGrisu3Float32(static_cast<double>(abs_f), digits, nd, de)) {
        while (nd > 1 && digits[nd - 1] == '0') { --nd; ++de; }
        return PrettifyDuckDbFloat(neg, digits, nd, de, dst);
    }
    return FormatFloat64(static_cast<double>(v), dst);
}

} // namespace tenzza::string::flt
