// SPDX-License-Identifier: Apache-2.0
// Extended Device Parsers for VARCHAR -> HUGEINT, DECIMAL128, and UTC offsets
// (CUDA & AMD ROCm HIP portable, zero UB).
#pragma once

#include "tenzza_types.h"

#include <cstdint>

namespace tenzza::expr::vcast {

__device__ __forceinline__ bool IsSpaceDev(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

__device__ __forceinline__ bool IsDigitDev(uint8_t c) { return c >= '0' && c <= '9'; }

__device__ __forceinline__ uint8_t LowerAsciiDev(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32u) : c;
}

__device__ __forceinline__ bool MatchCiDev(const uint8_t *p, uint32_t end, uint32_t pos,
                                           const char *lit, uint32_t n) {
    if (pos + n > end) return false;
    for (uint32_t i = 0u; i < n; ++i) {
        if (LowerAsciiDev(p[pos + i]) != static_cast<uint8_t>(lit[i])) return false;
    }
    return true;
}

struct ParsedDec128Dev {
    bool neg = false;
    uint32_t ndig = 0u;
    int64_t int_pos = 0LL;
    bool truncated = false;
    uint8_t digs[48]{};
};

// Parses DuckDB decimal/integer stream with optional sign, `_` digit separators, `.`, and `e`/`E`
// scientific exponent (including `_` inside exponent).
__device__ __forceinline__ bool ParseDecStream128Dev(const uint8_t *p, uint32_t len,
                                                     ParsedDec128Dev &out,
                                                     bool &unsupported_out) {
    out = ParsedDec128Dev{};
    uint32_t s = 0u, e = len;
    while (s < e && IsSpaceDev(p[s])) ++s;
    while (e > s && IsSpaceDev(p[e - 1u])) --e;
    if (s >= e) return false;

    if (p[s] == '-') { out.neg = true; ++s; }
    else if (p[s] == '+') { ++s; }
    if (s >= e) return false;

    bool seen_digit = false;
    bool seen_dot = false;
    bool prev_digit = false;
    bool prev_us = false;
    int64_t int_digits = 0LL;
    int64_t leading_frac_zeros = 0LL;

    uint32_t i = s;
    while (i < e) {
        const uint8_t c = p[i];
        if (IsDigitDev(c)) {
            seen_digit = true;
            prev_digit = true;
            prev_us = false;
            const uint8_t d = static_cast<uint8_t>(c - '0');
            if (out.ndig == 0u && d == 0u) {
                if (seen_dot) ++leading_frac_zeros;
            } else {
                if (!seen_dot) ++int_digits;
                if (out.ndig < 48u) {
                    out.digs[out.ndig++] = d;
                } else {
                    out.truncated = true;
                }
            }
            ++i;
        } else if (c == '_') {
            if (!prev_digit || prev_us) return false;
            prev_us = true;
            prev_digit = false;
            ++i;
        } else if (c == '.') {
            if (seen_dot || prev_us) return false;
            seen_dot = true;
            prev_digit = false;
            ++i;
        } else if (c == 'e' || c == 'E') {
            if (!seen_digit || prev_us) return false;
            ++i;
            break;
        } else {
            return false;
        }
    }
    if (!seen_digit || prev_us) return false;

    int64_t exp_val = 0LL;
    if (i < e) {
        bool exp_neg = false;
        if (p[i] == '-') { exp_neg = true; ++i; }
        else if (p[i] == '+') { ++i; }
        if (i >= e || !IsDigitDev(p[i])) return false;
        bool exp_prev_digit = false;
        bool exp_prev_us = false;
        while (i < e) {
            const uint8_t c = p[i];
            if (IsDigitDev(c)) {
                const int64_t d = static_cast<int64_t>(c - '0');
                if (exp_val < 1000000LL) exp_val = exp_val * 10LL + d;
                exp_prev_digit = true;
                exp_prev_us = false;
                ++i;
            } else if (c == '_') {
                if (!exp_prev_digit || exp_prev_us) return false;
                exp_prev_us = true;
                exp_prev_digit = false;
                ++i;
            } else {
                return false;
            }
        }
        if (exp_prev_us) return false;
        if (exp_neg) exp_val = -exp_val;
    } else if (p[e - 1u] == 'e' || p[e - 1u] == 'E') {
        return false;
    }

    if (out.ndig == 0u) {
        out.int_pos = 0LL;
        return true;
    }
    if (out.truncated) {
        unsupported_out = true;
        return false;
    }
    out.int_pos = (int_digits > 0LL ? int_digits : -leading_frac_zeros) + exp_val;
    return true;
}

__device__ __forceinline__ bool ParseI128Dev(const uint8_t *p, uint32_t len, TenzzaI128 &out,
                                             bool &unsupported_out) {
    ParsedDec128Dev num{};
    if (!ParseDecStream128Dev(p, len, num, unsupported_out)) return false;
    if (num.ndig == 0u || num.int_pos < 0LL) {
        out.lo = 0ULL;
        out.hi = 0LL;
        return true;
    }
    if (num.int_pos > 40LL) return false;

    const unsigned __int128 kMaxPos = (static_cast<unsigned __int128>(1) << 127u) - 1u;
    const unsigned __int128 kMaxNeg = static_cast<unsigned __int128>(1) << 127u;
    const unsigned __int128 limit = num.neg ? kMaxNeg : kMaxPos;
    unsigned __int128 acc = 0u;
    const uint32_t ku = static_cast<uint32_t>(num.int_pos);
    for (uint32_t i = 0u; i < ku; ++i) {
        const unsigned __int128 d = (i < num.ndig) ? static_cast<unsigned __int128>(num.digs[i]) : 0u;
        if (acc > (limit - d) / 10u) return false;
        acc = acc * 10u + d;
    }
    const uint8_t next_d = (ku < num.ndig) ? num.digs[ku] : 0u;
    if (next_d >= 5u) {
        if (acc >= limit) return false;
        acc += 1u;
    }
    const __int128 sv = num.neg ? (acc == kMaxNeg
                                       ? static_cast<__int128>(kMaxNeg)
                                       : -static_cast<__int128>(acc))
                                : static_cast<__int128>(acc);
    out.lo = static_cast<uint64_t>(sv);
    out.hi = static_cast<int64_t>(sv >> 64u);
    return true;
}

__device__ __forceinline__ bool ParseDecimal128Dev(const uint8_t *p, uint32_t len,
                                                   uint8_t width, uint8_t scale,
                                                   TenzzaI128 &out, bool &unsupported_out) {
    if (width == 0u || width > 38u || scale > width) return false;
    ParsedDec128Dev num{};
    if (!ParseDecStream128Dev(p, len, num, unsupported_out)) return false;
    if (num.ndig == 0u) {
        out.lo = 0ULL;
        out.hi = 0LL;
        return true;
    }
    const int64_t keep = num.int_pos + static_cast<int64_t>(scale);
    if (keep < 0LL) {
        out.lo = 0ULL;
        out.hi = 0LL;
        return true;
    }
    if (keep > static_cast<int64_t>(width) + 1LL) return false;

    unsigned __int128 limit = 1u;
    for (uint8_t i = 0u; i < width; ++i) limit *= 10u;
    limit -= 1u;

    unsigned __int128 acc = 0u;
    const uint32_t ku = static_cast<uint32_t>(keep);
    for (uint32_t i = 0u; i < ku; ++i) {
        const unsigned __int128 d = (i < num.ndig) ? static_cast<unsigned __int128>(num.digs[i]) : 0u;
        if (acc > (limit - d) / 10u) return false;
        acc = acc * 10u + d;
    }
    const uint8_t next_d = (ku < num.ndig) ? num.digs[ku] : 0u;
    if (next_d >= 5u) {
        if (acc >= limit) return false;
        acc += 1u;
    }
    const __int128 sv = num.neg ? -static_cast<__int128>(acc) : static_cast<__int128>(acc);
    out.lo = static_cast<uint64_t>(sv);
    out.hi = static_cast<int64_t>(sv >> 64u);
    return true;
}

__device__ __forceinline__ bool ParseDigits2Dev(const uint8_t *p, uint32_t pos, uint32_t end,
                                                int32_t &out) {
    if (end - pos < 2u || !IsDigitDev(p[pos]) || !IsDigitDev(p[pos + 1u])) {
        return false;
    }
    out = (p[pos] - '0') * 10 + (p[pos + 1u] - '0');
    return true;
}

__device__ __forceinline__ bool ParseUtcOffsetDev(const uint8_t *text, uint32_t len, uint32_t &pos,
                                                 int32_t &seconds) {
    if (pos >= len || (text[pos] != '+' && text[pos] != '-')) return false;
    const int sign = text[pos] == '-' ? -1 : 1;
    int32_t hours = 0, minutes = 0, secs = 0;
    if (!ParseDigits2Dev(text, pos + 1u, len, hours)) return false;
    pos += 3u;
    const bool colon = pos < len && text[pos] == ':';
    if (colon) ++pos;
    if (ParseDigits2Dev(text, pos, len, minutes)) {
        pos += 2u;
        if (colon && pos < len && text[pos] == ':') {
            ++pos;
            if (ParseDigits2Dev(text, pos, len, secs)) pos += 2u;
        }
    }
    seconds = sign * (hours * 3600 + minutes * 60 + secs);
    return true;
}

} // namespace tenzza::expr::vcast
