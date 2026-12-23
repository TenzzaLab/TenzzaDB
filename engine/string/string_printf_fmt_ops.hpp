// SPDX-License-Identifier: Apache-2.0
// GPU Single-Arg Formatted Specifier Formatter for PRINTF and FORMAT:
//   - Width, fill char, align (<, >, ^), zero-pad (0), sign (+, space), alt (#), precision (.N)
//   - Integer bases: d/i, u, x, X, o, b (exact printf unsigned-hex vs fmt signed-hex semantics)
//   - Floating point: f, F, e, E, g, G with exact IEEE-754 decimal rounding (Dragon4 bigint)
//   - String width & precision (UTF-8 codepoint width)
// Portable NVIDIA CUDA & AMD ROCm HIP.
#pragma once

#include "string/string_extended_ops_common.hpp"
#include "runtime/duckdb_semantics.hpp"

#include <cmath>

namespace tenzza::string::ext {
namespace r8_printf_fmt {

// Packed 12-byte descriptor passed via h_sep_or_null for TENZZA_STR_DYN_PRINTF_FMT.
struct FmtSpecDesc {
    uint8_t is_fmt;    // 0 = printf (%...), 1 = format ({:...})
    uint8_t conv;      // 'd','u','x','X','o','b','f','F','e','E','g','G','s'
    uint8_t align;     // 0=default, 1='<', 2='>', 3='^'
    uint8_t fill_ch;   // ASCII fill character (default ' ')
    uint8_t flags;     // bit0=zero_pad, bit1=plus, bit2=space, bit3=alt(#), bit4=has_prec, bit5=is_unsigned_in
    uint8_t width;     // 0..255
    uint8_t prec;      // 0..64
    uint8_t pad;
};

// Exact compact big-unsigned integer (base 2^32, up to 40 limbs = 1280 bits, covers full double range).
struct BigUIntDev {
    uint32_t w[40];
    uint32_t n;

    __device__ __forceinline__ void SetU64(uint64_t v) {
        w[0] = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
        w[1] = static_cast<uint32_t>(v >> 32u);
        n = (w[1] != 0u) ? 2u : ((w[0] != 0u) ? 1u : 0u);
    }

    __device__ __forceinline__ void MulSmall(uint32_t m) {
        uint64_t carry = 0ULL;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint64_t prod = static_cast<uint64_t>(w[i]) * static_cast<uint64_t>(m) + carry;
            w[i] = static_cast<uint32_t>(prod & 0xFFFFFFFFULL);
            carry = prod >> 32u;
        }
        if (carry != 0ULL && n < 40u) w[n++] = static_cast<uint32_t>(carry);
    }

    __device__ __forceinline__ void ShiftLeft(uint32_t bits) {
        if (n == 0u || bits == 0u) return;
        const uint32_t words = bits >> 5u;
        const uint32_t rem = bits & 31u;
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
                w[i] = (w[i] << rem) | carry;
                carry = next_c;
            }
            if (carry != 0u && n < 40u) w[n++] = carry;
        }
        while (n > 0u && w[n - 1u] == 0u) --n;
    }

    __device__ __forceinline__ void MulPow5(uint32_t p) {
        while (p >= 13u) { MulSmall(1220703125u); p -= 13u; } // 5^13
        uint32_t f = 1u;
        for (uint32_t i = 0u; i < p; ++i) f *= 5u;
        if (f > 1u) MulSmall(f);
    }

    __device__ __forceinline__ static int32_t Cmp(const BigUIntDev &a, const BigUIntDev &b) {
        if (a.n != b.n) return (a.n < b.n) ? -1 : 1;
        for (int32_t i = static_cast<int32_t>(a.n) - 1; i >= 0; --i) {
            if (a.w[i] != b.w[i]) return (a.w[i] < b.w[i]) ? -1 : 1;
        }
        return 0;
    }

    __device__ __forceinline__ void Sub(const BigUIntDev &b) {
        uint64_t borrow = 0ULL;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint64_t bw = (i < b.n) ? static_cast<uint64_t>(b.w[i]) : 0ULL;
            const uint64_t diff = static_cast<uint64_t>(w[i]) - bw - borrow;
            w[i] = static_cast<uint32_t>(diff & 0xFFFFFFFFULL);
            borrow = (diff >> 63u) & 1ULL;
        }
        while (n > 0u && w[n - 1u] == 0u) --n;
    }

    __device__ __forceinline__ uint32_t DivDigit(const BigUIntDev &den) {
        uint32_t q = 0u;
        while (Cmp(*this, den) >= 0) {
            Sub(den);
            ++q;
        }
        return q;
    }
};

// Exact Dragon4 decimal digit generator for finite non-zero double `abs_v`.
// Produces `req_digits` rounded digits in `digs[0..req_digits-1]` (ASCII '0'..'9')
// with base-10 scientific exponent `exp10_out` (so value ~ d[0].d[1]... * 10^exp10_out).
// If `fixed_mode`, produces digits up to `fixed_prec` fractional places (exp10_out + 1 + fixed_prec digits,
// clamped to `max_digs`). Returns exact digit count produced.
__device__ __forceinline__ int32_t ExtractExactDoubleDigitsDev(double v, bool fixed_mode,
                                                               int32_t req_param, uint8_t *digs,
                                                               int32_t max_digs, int32_t &exp10_out,
                                                               bool &unsup) {
    uint64_t bits = 0ULL;
    memcpy(&bits, &v, sizeof(bits));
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
    while ((mant & 1ULL) == 0ULL && e2 < 0) { mant >>= 1u; ++e2; }

    // Approximate log10(mant * 2^e2)
    const int32_t msb = 63 - __clzll(mant);
    int32_t k = static_cast<int32_t>(floor(static_cast<double>(msb + e2) * 0.3010299956639812));

    // Form exact ratio num / den = (mant * 2^e2) / 10^k, targeting 1 <= num/den < 10.
    // num / den = mant * 2^(e2 - k) * 5^(-k)
    BigUIntDev num{}, den{};
    num.SetU64(mant);
    den.SetU64(1ULL);
    if (e2 > k) num.ShiftLeft(static_cast<uint32_t>(e2 - k));
    else if (k > e2) den.ShiftLeft(static_cast<uint32_t>(k - e2));
    if (k < 0) num.MulPow5(static_cast<uint32_t>(-k));
    else if (k > 0) den.MulPow5(static_cast<uint32_t>(k));

    // Normalize so den <= num < 10*den
    while (BigUIntDev::Cmp(num, den) < 0) {
        num.MulSmall(10u);
        --k;
    }
    BigUIntDev ten_den = den;
    ten_den.MulSmall(10u);
    while (BigUIntDev::Cmp(num, ten_den) >= 0) {
        den.MulSmall(10u);
        ten_den.MulSmall(10u);
        ++k;
    }

    int32_t nd = 0;
    if (fixed_mode) {
        nd = k + 1 + req_param; // req_param = fractional places
        if (nd < 0) {
            exp10_out = k;
            return 0;
        }
        if (nd > max_digs) {
            unsup = true;
            return 0;
        }
    } else {
        nd = req_param; // total significant digits
        if (nd < 1) nd = 1;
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

    // Exact IEEE round-half-to-even based on remaining num / (10 * den) vs 1/2 (i.e. 2*num vs 10*den)
    // Note: after the loop, `num` was already multiplied by 10 for the next digit, so remaining
    // fraction is num / (10 * den). Wait: compare 2*num vs 10*den => num vs 5*den!
    BigUIntDev half_den = den;
    half_den.MulSmall(5u);
    const int32_t cmp_half = BigUIntDev::Cmp(num, half_den);
    bool round_up = false;
    if (nd == 0) {
        // Special case: fixed_mode where nd == 0 (value is 0.something right at rounding threshold).
        // Here `num` was NOT multiplied by 10 inside loop; value is num/den in [1, 10) * 10^k where k = -req_param - 1.
        // We compare value vs 5 * 10^k (i.e. num vs 5*den). Wait: if nd == 0, `num` hasn't been multiplied by 10!
        round_up = (cmp_half > 0); // half-to-even with leading digit 0 -> even is 0, so strictly > 0.5!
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
        round_up = (((digs[nd - 1] - '0') & 1) != 0); // ties to even
    }
    if (round_up) {
        int32_t i = nd - 1;
        while (i >= 0 && digs[i] == '9') {
            digs[i] = '0';
            --i;
        }
        if (i < 0) {
            // Carry overflowed all digits (e.g. 9.99 -> 10.0)
            if (fixed_mode) {
                if (nd >= max_digs) { unsup = true; return 0; }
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

__device__ __forceinline__ uint32_t WritePaddedDev(const uint8_t *prefix, uint32_t pfx_len,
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
    if (eff_align == 0u) {
        // Default alignment: printf right-aligns everything; format left-aligns strings, right-aligns numbers.
        eff_align = (sp.is_fmt != 0u && !is_num) ? 1u : 2u;
    }
    const bool zero_pad = ((sp.flags & 1u) != 0u) && is_num && (eff_align == 2u) && (sp.align == 0u);
    const uint8_t fch = zero_pad ? static_cast<uint8_t>('0') : sp.fill_ch;
    if (!dst_or_null) return total_unpadded + pad;

    uint32_t o = 0u;
    if (zero_pad) {
        for (uint32_t i = 0u; i < pfx_len; ++i) dst_or_null[o++] = prefix[i];
        for (uint32_t i = 0u; i < pad; ++i) dst_or_null[o++] = '0';
        for (uint32_t i = 0u; i < body_len; ++i) dst_or_null[o++] = body[i];
    } else if (eff_align == 1u) {
        for (uint32_t i = 0u; i < pfx_len; ++i) dst_or_null[o++] = prefix[i];
        for (uint32_t i = 0u; i < body_len; ++i) dst_or_null[o++] = body[i];
        for (uint32_t i = 0u; i < pad; ++i) dst_or_null[o++] = fch;
    } else if (eff_align == 3u) {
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

__device__ __forceinline__ uint32_t FormatIntArgDev(uint64_t raw_u64, bool is_signed_type,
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
    else if ((sp.flags & 2u) != 0u) pfx[pfx_len++] = '+';
    else if ((sp.flags & 4u) != 0u) pfx[pfx_len++] = ' ';

    uint64_t base = 10ULL;
    const char *alphabet = "0123456789abcdef";
    if (conv == 'x') {
        base = 16ULL;
        if ((sp.flags & 8u) != 0u && (mag != 0ULL || sp.is_fmt != 0u)) {
            pfx[pfx_len++] = '0';
            pfx[pfx_len++] = 'x';
        }
    } else if (conv == 'X') {
        base = 16ULL;
        alphabet = "0123456789ABCDEF";
        if ((sp.flags & 8u) != 0u && (mag != 0ULL || sp.is_fmt != 0u)) {
            pfx[pfx_len++] = '0';
            pfx[pfx_len++] = 'X';
        }
    } else if (conv == 'o') {
        base = 8ULL;
    } else if (conv == 'b') {
        base = 2ULL;
        if ((sp.flags & 8u) != 0u) { pfx[pfx_len++] = '0'; pfx[pfx_len++] = 'b'; }
    }

    uint8_t rev[68];
    uint32_t nd = 0u;
    const uint64_t orig_mag = mag;
    do {
        rev[nd++] = static_cast<uint8_t>(alphabet[mag % base]);
        mag /= base;
    } while (mag > 0ULL);

    uint32_t prec_z = 0u;
    if (sp.is_fmt == 0u && (sp.flags & 16u) != 0u) {
        const uint32_t min_d = static_cast<uint32_t>(sp.prec);
        if (min_d > nd) prec_z = min_d - nd;
    }
    if (conv == 'o' && (sp.flags & 8u) != 0u && orig_mag != 0ULL && prec_z == 0u) {
        pfx[pfx_len++] = '0';
    }
    uint8_t body[136];
    for (uint32_t i = 0u; i < prec_z; ++i) body[i] = '0';
    for (uint32_t i = 0u; i < nd; ++i) body[prec_z + i] = rev[nd - 1u - i];
    const uint32_t blen = prec_z + nd;
    return WritePaddedDev(pfx, pfx_len, body, blen, blen, sp, true, dst_or_null);
}

__device__ __forceinline__ uint32_t FormatFloatArgDev(double v, const FmtSpecDesc &sp,
                                                      uint8_t *dst_or_null, bool &unsup) {
    uint64_t bits = 0ULL;
    memcpy(&bits, &v, sizeof(bits));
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
    } else if (!is_nan && (sp.flags & 2u) != 0u) {
        pfx[pfx_len++] = '+';
    } else if (!is_nan && (sp.flags & 4u) != 0u) {
        pfx[pfx_len++] = ' ';
    }

    if (is_nan || is_inf) {
        uint8_t body[3];
        if (is_nan) {
            body[0] = upper ? 'N' : 'n'; body[1] = upper ? 'A' : 'a'; body[2] = upper ? 'N' : 'n';
        } else {
            body[0] = upper ? 'I' : 'i'; body[1] = upper ? 'N' : 'n'; body[2] = upper ? 'F' : 'f';
        }
        FmtSpecDesc sp_nz = sp;
        sp_nz.flags &= static_cast<uint8_t>(~1u); // Never zero-pad nan/inf
        return WritePaddedDev(pfx, pfx_len, body, 3u, 3u, sp_nz, true, dst_or_null);
    }

    const int32_t prec = ((sp.flags & 16u) != 0u) ? static_cast<int32_t>(sp.prec) : 6;
    const bool alt = (sp.flags & 8u) != 0u;
    const uint8_t low_c = (sp.conv == 'F') ? 'f' : ((sp.conv == 'E') ? 'e' : ((sp.conv == 'G') ? 'g' : sp.conv));

    uint8_t body[400];
    uint32_t blen = 0u;
    auto push_b = [&](uint8_t ch) {
        if (blen < 400u) body[blen++] = ch;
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
            push_b(upper ? 'E' : 'e'); push_b('+'); push_b('0'); push_b('0');
        } else {
            // 'g'
            push_b('0');
            if (alt) {
                push_b('.');
                const int32_t p = (prec > 1) ? (prec - 1) : 0;
                for (int32_t i = 0; i < p; ++i) push_b('0');
            }
        }
        return WritePaddedDev(pfx, pfx_len, body, blen, blen, sp, true, dst_or_null);
    }

    uint8_t digs[360];
    int32_t exp10 = 0;
    if (low_c == 'f') {
        const int32_t nd = ExtractExactDoubleDigitsDev(v, true, prec, digs, 350, exp10, unsup);
        if (unsup) return 0u;
        if (nd == 0) {
            push_b('0');
            if (prec > 0 || alt) {
                push_b('.');
                for (int32_t i = 0; i < prec; ++i) push_b('0');
            }
        } else if (exp10 >= 0) {
            const int32_t int_d = exp10 + 1;
            for (int32_t i = 0; i < int_d; ++i) push_b((i < nd) ? digs[i] : static_cast<uint8_t>('0'));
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
        return WritePaddedDev(pfx, pfx_len, body, blen, blen, sp, true, dst_or_null);
    }

    const int32_t sig = (low_c == 'e') ? (prec + 1) : ((prec == 0) ? 1 : prec);
    int32_t nd = ExtractExactDoubleDigitsDev(v, false, sig, digs, 350, exp10, unsup);
    if (unsup) return 0u;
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
        for (int32_t i = 0; i < int_d; ++i) push_b((i < nd) ? digs[i] : static_cast<uint8_t>('0'));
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
    return WritePaddedDev(pfx, pfx_len, body, blen, blen, sp, true, dst_or_null);
}

// String formatting (width + optional precision in UTF-8 codepoints)
__device__ __forceinline__ uint32_t FormatStrArgDev(const uint8_t *p, uint32_t len,
                                                    const FmtSpecDesc &sp, uint8_t *dst_or_null,
                                                    bool &unsup) {
    uint32_t use_bytes = len;
    uint32_t disp_w = 0u;
    const bool has_prec = (sp.flags & 16u) != 0u;
    const uint32_t max_cp = has_prec ? static_cast<uint32_t>(sp.prec) : 0xFFFFFFFFu;
    uint32_t i = 0u;
    while (i < len) {
        if (disp_w >= max_cp) { use_bytes = i; break; }
        uint32_t st = 0u;
        const uint32_t cp = r8_regex_uni::DecodeUtf8Step(p, i, len, st);
        // Fail closed on wide East-Asian/emoji codepoints only when explicit padding width is requested.
        if (sp.width > 0u && cp >= 0x1100u) {
            unsup = true;
            return 0u;
        }
        ++disp_w;
        i += st;
    }
    if (i >= len) use_bytes = len;
    return WritePaddedDev(nullptr, 0u, p, use_bytes, disp_w, sp, false, dst_or_null);
}

__device__ __forceinline__ uint64_t ReadNumAsU64Dev(const void *d_data, uint8_t dtype, uint64_t r,
                                                    bool &is_signed_out, bool &is_float_out,
                                                    double &fval_out) {
    is_signed_out = false;
    is_float_out = false;
    fval_out = 0.0;
    switch (dtype) {
    case TENZZA_DTYPE_I8: is_signed_out = true; return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(d_data)[r]));
    case TENZZA_DTYPE_I16: is_signed_out = true; return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(d_data)[r]));
    case TENZZA_DTYPE_I32: is_signed_out = true; return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(d_data)[r]));
    case TENZZA_DTYPE_I64: is_signed_out = true; return static_cast<uint64_t>(static_cast<const int64_t *>(d_data)[r]);
    case TENZZA_DTYPE_U8: return static_cast<uint64_t>(static_cast<const uint8_t *>(d_data)[r]);
    case TENZZA_DTYPE_U16: return static_cast<uint64_t>(static_cast<const uint16_t *>(d_data)[r]);
    case TENZZA_DTYPE_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(d_data)[r]);
    case TENZZA_DTYPE_U64: return static_cast<const uint64_t *>(d_data)[r];
    case TENZZA_DTYPE_F32: is_float_out = true; fval_out = static_cast<double>(static_cast<const float *>(d_data)[r]); return 0ULL;
    case TENZZA_DTYPE_F64: is_float_out = true; fval_out = static_cast<const double *>(d_data)[r]; return 0ULL;
    default: return 0ULL;
    }
}

__global__ void PrintfFmtNumMeasureKernel(const void *d_data, const uint64_t *d_valid,
                                          uint64_t src_rows, uint8_t dtype, FmtSpecDesc sp,
                                          const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_offsets,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const uint64_t sr = (src_rows == 1ULL) ? 0ULL : row;
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            if (!active || d_data == nullptr || !tenzza::runtime::prim::BitmaskRowValid(d_valid, sr)) {
                l_null = 1u;
            } else {
                vf = 1u;
                bool is_s = false, is_f = false, unsup = false;
                double fv = 0.0;
                const uint64_t u = ReadNumAsU64Dev(d_data, dtype, sr, is_s, is_f, fv);
                if (is_f) out_len = FormatFloatArgDev(fv, sp, nullptr, unsup);
                else out_len = FormatIntArgDev(u, is_s, sp, nullptr);
                if (unsup) l_err |= kExtFlagUnsup;
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void PrintfFmtNumWriteKernel(const void *d_data, uint64_t src_rows, uint8_t dtype,
                                        FmtSpecDesc sp, const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                        uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_row_len[row] == 0u) continue;
        const uint64_t sr = (src_rows == 1ULL) ? 0ULL : row;
        bool is_s = false, is_f = false, unsup = false;
        double fv = 0.0;
        const uint64_t u = ReadNumAsU64Dev(d_data, dtype, sr, is_s, is_f, fv);
        uint8_t *dst = dst_chars + dst_offsets[row];
        if (is_f) (void)FormatFloatArgDev(fv, sp, dst, unsup);
        else (void)FormatIntArgDev(u, is_s, sp, dst);
    }
}

template <bool SrcFsst>
__global__ void PrintfFmtStrMeasureKernel(ExtStrInputDev src, FmtSpecDesc sp_desc,
                                          const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_offsets,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                } else {
                    bool unsup = false;
                    out_len = FormatStrArgDev(ptr, slen, sp_desc, nullptr, unsup);
                    if (unsup) l_err |= kExtFlagUnsup;
                }
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst>
__global__ void PrintfFmtStrWriteKernel(ExtStrInputDev src, FmtSpecDesc sp_desc,
                                        const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                        uint8_t *__restrict__ dst_chars) {
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                            SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    bool unsup = false;
                    (void)FormatStrArgDev(ptr, slen, sp_desc, dst_chars + dst_offsets[row], unsup);
                }
            }
        }
    }
}

inline int32_t EvalPrintfFmtHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                 const char *h_desc, uint32_t desc_len, uint8_t sep_is_null,
                                 TenzzaColumnView *dst_out, int32_t device_id) {
    if (!inputs || num_inputs == 0u || !h_desc || desc_len < sizeof(FmtSpecDesc)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    FmtSpecDesc sp_desc{};
    std::memcpy(&sp_desc, h_desc, sizeof(sp_desc));
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    const TenzzaColumnView &in0 = inputs[0];
    const bool is_str = (in0.dtype == TENZZA_DTYPE_VARCHAR);
    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    ExtStrInputDev src_str{};
    uint64_t nrows = in0.row_count;
    if (is_str) {
        const int32_t src_rc = ResolveStringInput(in0, src_str, pinned);
        if (src_rc != TENZZA_STRING_OK) return src_rc;
        nrows = src_str.row_count;
    } else if (in0.storage_kind != TENZZA_STORAGE_FLAT) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (has_fv && fr > nrows) nrows = fr;
    if (in0.row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;

    const size_t scan_count = static_cast<size_t>(nrows);
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    ScopedDeviceBuf b_offs(device_id), b_lens(device_id), b_valid(device_id), b_data(device_id);
    if (!b_offs.Alloc((nrows + 1ULL) * sizeof(uint32_t)) ||
        !b_lens.Alloc(nrows * sizeof(uint32_t)) ||
        !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) +
                        AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (!d_meta || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    if (is_str) {
        if (src_str.kind == kInVNativeFsst) {
            PrintfFmtStrMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_str, sp_desc, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            PrintfFmtStrMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_str, sp_desc, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
    } else {
        PrintfFmtNumMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            in0.d_data, in0.d_valid_bits, in0.row_count, static_cast<uint8_t>(in0.dtype), sp_desc,
            d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(), b_valid.As<uint64_t>(),
            d_meta->flags, &d_meta->total_bytes);
    }
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (is_str) {
            if (src_str.kind == kInVNativeFsst) {
                PrintfFmtStrWriteKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_str, sp_desc, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                    b_data.As<uint8_t>());
            } else {
                PrintfFmtStrWriteKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_str, sp_desc, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                    b_data.As<uint8_t>());
            }
        } else {
            PrintfFmtNumWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                in0.d_data, in0.row_count, static_cast<uint8_t>(in0.dtype), sp_desc,
                b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = b_offs.As<uint32_t>(); b_offs.Release();
    dst_out->d_lens = b_lens.As<uint32_t>(); b_lens.Release();
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

} // namespace r8_printf_fmt
} // namespace tenzza::string::ext
