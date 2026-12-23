// SPDX-License-Identifier: Apache-2.0
// Extended Device Parsers for VARCHAR -> HUGEINT, DECIMAL128, and TIMESTAMPTZ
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
    if (pos + 2u > end || !IsDigitDev(p[pos]) || !IsDigitDev(p[pos + 1u])) {
        return false;
    }
    out = (p[pos] - '0') * 10 + (p[pos + 1u] - '0');
    return true;
}

__device__ __forceinline__ bool ParseDigits1Or2Dev(const uint8_t *p, uint32_t &pos, uint32_t end,
                                                   int32_t &out) {
    if (pos >= end || !IsDigitDev(p[pos])) return false;
    out = static_cast<int32_t>(p[pos++] - '0');
    if (pos < end && IsDigitDev(p[pos])) {
        out = out * 10 + static_cast<int32_t>(p[pos++] - '0');
    }
    return true;
}

__device__ __forceinline__ bool IsLeapYearCastDev(int32_t y) {
    return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

__device__ __forceinline__ int64_t CivilToDaysCastDev(int32_t y, int32_t m, int32_t d) {
    const int64_t yr = static_cast<int64_t>(y) - (m <= 2 ? 1 : 0);
    const int64_t era = (yr >= 0 ? yr : yr - 399) / 400;
    const uint64_t yoe = static_cast<uint64_t>(yr - era * 400);
    const uint64_t doy = (153ULL * static_cast<uint64_t>(m + (m > 2 ? -3 : 9)) + 2ULL) / 5ULL +
                         static_cast<uint64_t>(d) - 1ULL;
    const uint64_t doe = yoe * 365ULL + yoe / 4ULL - yoe / 100ULL + doy;
    return era * 146097LL + static_cast<int64_t>(doe) - 719468LL;
}

// Parses DuckDB TIMESTAMPTZ strings:
//   `infinity`, `-infinity`, `epoch`,
//   `YYYY-M[M]-D[D][ T]H[H]:M[M][:S[S]][.ffffff][Z|±HH[:MM[:SS]]| UTC]`
// Signals `unsupported_out = true` when a string carries valid DuckDB syntax not evaluated
// in-kernel (e.g. named IANA/POSIX timezones, BC/negative/non-4-digit years, offsets > 15h)
// so TRY_CAST delegates cleanly to DuckDB instead of returning silent NULL.
__device__ __forceinline__ bool ParseTimestampTzDev(const uint8_t *p, uint32_t len,
                                                    int32_t default_tz_off_sec,
                                                    int64_t &utc_us_out,
                                                    bool &unsupported_out) {
    uint32_t s = 0u, e = len;
    while (s < e && IsSpaceDev(p[s])) ++s;
    while (e > s && IsSpaceDev(p[e - 1u])) --e;
    const uint32_t trimmed = e - s;
    if (trimmed == 0u) return false;

    if (trimmed == 8u && MatchCiDev(p, e, s, "infinity", 8u)) {
        utc_us_out = INT64_MAX;
        return true;
    }
    if (trimmed == 9u && p[s] == '-' && MatchCiDev(p, e, s + 1u, "infinity", 8u)) {
        utc_us_out = -INT64_MAX;
        return true;
    }
    if (trimmed == 5u && MatchCiDev(p, e, s, "epoch", 5u)) {
        utc_us_out = 0LL;
        return true;
    }
    if (p[s] == '-' && s + 1u < e && IsDigitDev(p[s + 1u])) {
        // Negative year (BC) syntax -> delegate to DuckDB.
        unsupported_out = true;
        return false;
    }
    if (trimmed < 8u) {
        if (trimmed >= 5u && IsDigitDev(p[s])) {
            uint32_t k = s;
            while (k < e && IsDigitDev(p[k])) ++k;
            if (k > s && k < e && (p[k] == '-' || p[k] == '/')) {
                unsupported_out = true;
            }
        }
        return false;
    }
    // Year (4 digits; if valid non-4-digit year prefix with date sep, delegate)
    uint32_t ydigs = 0u;
    while (s + ydigs < e && IsDigitDev(p[s + ydigs])) ++ydigs;
    if (ydigs == 0u) return false;
    if (ydigs != 4u) {
        if (s + ydigs < e && (p[s + ydigs] == '-' || p[s + ydigs] == '/')) {
            unsupported_out = true;
        }
        return false;
    }
    int32_t y = (p[s] - '0') * 1000 + (p[s + 1u] - '0') * 100 + (p[s + 2u] - '0') * 10 +
                (p[s + 3u] - '0');
    uint32_t pos = s + 4u;
    if (pos >= e) return false;
    if (p[pos] == ' ' || p[pos] == '\\') {
        unsupported_out = true;
        return false;
    }
    if (p[pos] != '-' && p[pos] != '/') return false;
    const uint8_t sep = p[pos++];
    int32_t m = 0, d = 0;
    if (!ParseDigits1Or2Dev(p, pos, e, m)) return false;
    if (pos >= e || p[pos] != sep) return false;
    ++pos;
    if (!ParseDigits1Or2Dev(p, pos, e, d)) return false;
    if (m < 1 || m > 12 || d < 1) return false;
    static constexpr uint8_t kDim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const int32_t max_d = (m == 2 && IsLeapYearCastDev(y)) ? 29 : static_cast<int32_t>(kDim[m - 1]);
    if (d > max_d) return false;

    int32_t hh = 0, mm = 0, ss = 0, us = 0;
    int32_t tz_off_sec = default_tz_off_sec;
    if (pos < e) {
        if (p[pos] != ' ' && p[pos] != 'T' && p[pos] != '\t') {
            if (p[pos] == '(') unsupported_out = true;
            return false;
        }
        const uint8_t dt_sep = p[pos++];
        if (dt_sep == ' ' || dt_sep == '\t') {
            while (pos < e && IsSpaceDev(p[pos])) ++pos;
            if (pos < e && p[pos] == '(') {
                // e.g. `YYYY-MM-DD (BC)` -> delegate to DuckDB.
                unsupported_out = true;
                return false;
            }
        }
        if (!ParseDigits1Or2Dev(p, pos, e, hh)) return false;
        if (pos >= e || p[pos] != ':') return false;
        ++pos;
        if (!ParseDigits1Or2Dev(p, pos, e, mm)) return false;
        if (pos < e && p[pos] == ':') {
            ++pos;
            if (!ParseDigits1Or2Dev(p, pos, e, ss)) return false;
            if (pos < e && p[pos] == '.') {
                ++pos;
                uint32_t fdigs = 0u;
                int32_t fval = 0;
                while (pos < e && IsDigitDev(p[pos])) {
                    if (fdigs < 6u) fval = fval * 10 + (p[pos] - '0');
                    ++fdigs;
                    ++pos;
                }
                if (fdigs == 0u) return false;
                for (uint32_t k = fdigs; k < 6u; ++k) fval *= 10;
                us = fval;
            }
        }
        if (hh == 24) {
            if (mm != 0 || ss != 0 || us != 0) return false;
        } else if (hh > 23 || mm > 59 || ss > 59) {
            return false;
        }
        uint32_t tz_ws_count = 0u;
        bool tz_ws_all_space = true;
        while (pos < e && IsSpaceDev(p[pos])) {
            if (p[pos] != ' ') tz_ws_all_space = false;
            ++tz_ws_count;
            ++pos;
        }
        const bool saw_any_ws = (tz_ws_count > 0u);
        const bool saw_single_space = (tz_ws_count == 1u && tz_ws_all_space);
        if (pos < e) {
            if (p[pos] == 'Z' && pos + 1u == e && !saw_any_ws) {
                tz_off_sec = 0;
                ++pos;
            } else if (p[pos] == '+' || p[pos] == '-') {
                if (saw_any_ws) {
                    // DuckDB rejects `' +02:30'` as NULL and throws Unknown TimeZone on `' +02'`.
                    unsupported_out = true;
                    return false;
                }
                const int32_t sgn = (p[pos] == '-') ? -1 : 1;
                ++pos;
                int32_t th = 0, tm = 0, ts = 0;
                if (!ParseDigits2Dev(p, pos, e, th)) return false;
                pos += 2u;
                const bool has_c1 = (pos < e && p[pos] == ':');
                if (has_c1) ++pos;
                if (pos + 2u <= e && IsDigitDev(p[pos])) {
                    if (!ParseDigits2Dev(p, pos, e, tm)) return false;
                    pos += 2u;
                    if (has_c1 && pos < e && p[pos] == ':') {
                        ++pos;
                        if (pos + 2u <= e && IsDigitDev(p[pos])) {
                            if (!ParseDigits2Dev(p, pos, e, ts)) return false;
                            pos += 2u;
                        }
                    }
                }
                if (tm > 59 || ts > 59) return false;
                if (th > 15) {
                    if (th <= 23 && pos == e) unsupported_out = true;
                    return false;
                }
                tz_off_sec = sgn * (th * 3600 + tm * 60 + ts);
            } else if (saw_single_space && (e - pos) == 3u && MatchCiDev(p, e, pos, "utc", 3u)) {
                tz_off_sec = 0;
                pos += 3u;
            } else if (saw_single_space &&
                       ((p[pos] >= 'A' && p[pos] <= 'Z') || (p[pos] >= 'a' && p[pos] <= 'z'))) {
                // Named timezone suffix (e.g. `America/New_York`, `GMT`, `PST`, or invalid zone
                // which throws NotImplementedException in DuckDB even inside TRY_CAST): delegate!
                unsupported_out = true;
                return false;
            } else {
                return false;
            }
        }
    }
    if (pos != e) return false;
    const int64_t days = CivilToDaysCastDev(y, m, d);
    utc_us_out = days * 86400000000LL + static_cast<int64_t>(hh) * 3600000000LL +
                 static_cast<int64_t>(mm) * 60000000LL + static_cast<int64_t>(ss) * 1000000LL +
                 static_cast<int64_t>(us) - static_cast<int64_t>(tz_off_sec) * 1000000LL;
    return true;
}

} // namespace tenzza::expr::vcast
