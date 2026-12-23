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

__device__ __forceinline__ bool ParseI128Dev(const uint8_t *p, uint32_t len, TenzzaI128 &out) {
    uint32_t s = 0u, e = len;
    while (s < e && IsSpaceDev(p[s])) ++s;
    while (e > s && IsSpaceDev(p[e - 1u])) --e;
    if (s >= e) return false;
    bool neg = false;
    if (p[s] == '-') { neg = true; ++s; }
    else if (p[s] == '+') { ++s; }
    if (s >= e) return false;

    const unsigned __int128 kMaxPos = (static_cast<unsigned __int128>(1) << 127u) - 1u;
    const unsigned __int128 kMaxNeg = static_cast<unsigned __int128>(1) << 127u;
    const unsigned __int128 limit = neg ? kMaxNeg : kMaxPos;
    unsigned __int128 acc = 0u;
    for (uint32_t i = s; i < e; ++i) {
        const uint8_t c = p[i];
        if (c < '0' || c > '9') return false;
        const unsigned __int128 d = static_cast<unsigned __int128>(c - '0');
        if (acc > (limit - d) / 10u) return false;
        acc = acc * 10u + d;
    }
    const __int128 sv = neg ? (acc == kMaxNeg
                                   ? static_cast<__int128>(kMaxNeg)
                                   : -static_cast<__int128>(acc))
                            : static_cast<__int128>(acc);
    out.lo = static_cast<uint64_t>(sv);
    out.hi = static_cast<int64_t>(sv >> 64u);
    return true;
}

__device__ __forceinline__ bool ParseDecimal128Dev(const uint8_t *p, uint32_t len,
                                                   uint8_t width, uint8_t scale,
                                                   TenzzaI128 &out) {
    if (width == 0u || width > 38u || scale > width) return false;
    uint32_t s = 0u, e = len;
    while (s < e && IsSpaceDev(p[s])) ++s;
    while (e > s && IsSpaceDev(p[e - 1u])) --e;
    if (s >= e) return false;
    bool neg = false;
    if (p[s] == '-') { neg = true; ++s; }
    else if (p[s] == '+') { ++s; }
    if (s >= e) return false;

    // Reject scientific notation or exotic chars (let strict fallback handle).
    unsigned __int128 limit = 1u;
    for (uint8_t i = 0u; i < width; ++i) limit *= 10u;
    limit -= 1u;

    unsigned __int128 acc = 0u;
    uint32_t digits = 0u;
    bool seen_dot = false;
    uint32_t frac_seen = 0u;
    bool round_up = false;
    for (uint32_t i = s; i < e; ++i) {
        const uint8_t c = p[i];
        if (c == '.') {
            if (seen_dot) return false;
            seen_dot = true;
            continue;
        }
        if (c < '0' || c > '9') return false;
        ++digits;
        const unsigned __int128 d = static_cast<unsigned __int128>(c - '0');
        if (!seen_dot) {
            if (acc > (limit - d) / 10u) return false;
            acc = acc * 10u + d;
        } else if (frac_seen < static_cast<uint32_t>(scale)) {
            if (acc > (limit - d) / 10u) return false;
            acc = acc * 10u + d;
            ++frac_seen;
        } else {
            if (frac_seen == static_cast<uint32_t>(scale) && c >= '5') round_up = true;
            ++frac_seen;
        }
    }
    if (digits == 0u) return false;
    while (frac_seen < static_cast<uint32_t>(scale)) {
        if (acc > limit / 10u) return false;
        acc *= 10u;
        ++frac_seen;
    }
    if (round_up) {
        if (acc >= limit) return false;
        acc += 1u;
    }
    const __int128 sv = neg ? -static_cast<__int128>(acc) : static_cast<__int128>(acc);
    out.lo = static_cast<uint64_t>(sv);
    out.hi = static_cast<int64_t>(sv >> 64u);
    return true;
}

__device__ __forceinline__ bool ParseDigits2Dev(const uint8_t *p, uint32_t pos, uint32_t end,
                                                int32_t &out) {
    if (pos + 2u > end || p[pos] < '0' || p[pos] > '9' || p[pos + 1u] < '0' || p[pos + 1u] > '9') {
        return false;
    }
    out = (p[pos] - '0') * 10 + (p[pos + 1u] - '0');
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

// Parses ISO-8601 TIMESTAMPTZ strings: `YYYY-MM-DD[ T]HH:MM:SS[.ffffff][Z|±HH[:MM[:SS]]]`
// If no explicit offset is present, uses `default_tz_off_sec`.
__device__ __forceinline__ bool ParseTimestampTzDev(const uint8_t *p, uint32_t len,
                                                    int32_t default_tz_off_sec,
                                                    int64_t &utc_us_out) {
    uint32_t s = 0u, e = len;
    while (s < e && IsSpaceDev(p[s])) ++s;
    while (e > s && IsSpaceDev(p[e - 1u])) --e;
    if (e - s < 10u) return false;
    // Year (4 digits)
    int32_t y = 0;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (p[s + i] < '0' || p[s + i] > '9') return false;
        y = y * 10 + (p[s + i] - '0');
    }
    uint32_t pos = s + 4u;
    if (pos >= e || (p[pos] != '-' && p[pos] != '/')) return false;
    const uint8_t sep = p[pos++];
    int32_t m = 0, d = 0;
    uint32_t mdigs = 0u;
    while (pos < e && mdigs < 2u && p[pos] >= '0' && p[pos] <= '9') {
        m = m * 10 + (p[pos++] - '0'); ++mdigs;
    }
    if (mdigs == 0u || pos >= e || p[pos] != sep) return false;
    ++pos;
    uint32_t ddigs = 0u;
    while (pos < e && ddigs < 2u && p[pos] >= '0' && p[pos] <= '9') {
        d = d * 10 + (p[pos++] - '0'); ++ddigs;
    }
    if (ddigs == 0u || m < 1 || m > 12 || d < 1) return false;
    static constexpr uint8_t kDim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const int32_t max_d = (m == 2 && IsLeapYearCastDev(y)) ? 29 : static_cast<int32_t>(kDim[m - 1]);
    if (d > max_d) return false;

    int32_t hh = 0, mm = 0, ss = 0, us = 0;
    int32_t tz_off_sec = default_tz_off_sec;
    if (pos < e) {
        if (p[pos] != ' ' && p[pos] != 'T' && p[pos] != 't') return false;
        ++pos;
        if (!ParseDigits2Dev(p, pos, e, hh)) return false;
        pos += 2u;
        if (pos >= e || p[pos] != ':') return false;
        ++pos;
        if (!ParseDigits2Dev(p, pos, e, mm)) return false;
        pos += 2u;
        if (pos < e && p[pos] == ':') {
            ++pos;
            if (!ParseDigits2Dev(p, pos, e, ss)) return false;
            pos += 2u;
        }
        if (hh > 23 || mm > 59 || ss > 59) return false;
        if (pos < e && p[pos] == '.') {
            ++pos;
            uint32_t fdigs = 0u;
            int32_t fval = 0;
            while (pos < e && p[pos] >= '0' && p[pos] <= '9') {
                if (fdigs < 6u) fval = fval * 10 + (p[pos] - '0');
                ++fdigs;
                ++pos;
            }
            if (fdigs == 0u) return false;
            for (uint32_t k = fdigs; k < 6u; ++k) fval *= 10;
            us = fval;
        }
        while (pos < e && IsSpaceDev(p[pos])) ++pos;
        if (pos < e) {
            if (p[pos] == 'Z' || p[pos] == 'z') {
                tz_off_sec = 0;
                ++pos;
            } else if (p[pos] == '+' || p[pos] == '-') {
                const int32_t sgn = (p[pos] == '-') ? -1 : 1;
                ++pos;
                int32_t th = 0, tm = 0, ts = 0;
                if (!ParseDigits2Dev(p, pos, e, th)) return false;
                pos += 2u;
                if (pos < e && p[pos] == ':') ++pos;
                if (pos + 2u <= e && p[pos] >= '0' && p[pos] <= '9') {
                    if (!ParseDigits2Dev(p, pos, e, tm)) return false;
                    pos += 2u;
                    if (pos < e && p[pos] == ':') ++pos;
                    if (pos + 2u <= e && p[pos] >= '0' && p[pos] <= '9') {
                        if (!ParseDigits2Dev(p, pos, e, ts)) return false;
                        pos += 2u;
                    }
                }
                if (th > 15 || tm > 59 || ts > 59) return false;
                tz_off_sec = sgn * (th * 3600 + tm * 60 + ts);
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
