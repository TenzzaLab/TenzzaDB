// SPDX-License-Identifier: Apache-2.0
// Shared sizing / writing rules for DuckDB 1.3 FLAT scalar text conversions.
#pragma once

#include "tenzza_string_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "string/string_float_format.hpp"

namespace tenzza::string::text {

inline bool ValidFormat(TenzzaTextFormat fmt, int32_t dtype) {
    if (fmt.reserved) return false;
    if (fmt.domain == TENZZA_TEXT_DECIMAL) {
        return fmt.precision > 0u && fmt.precision <= 38u && fmt.scale <= fmt.precision &&
               dtype == (fmt.precision <= 18u ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128);
    }
    if (fmt.domain == TENZZA_TEXT_TIMESTAMPTZ_US) {
        const uint16_t enc = static_cast<uint16_t>(fmt.precision) |
                             (static_cast<uint16_t>(fmt.scale) << 8u);
        return dtype == TENZZA_DTYPE_I64 && (enc == 0u || (enc >= 100u && enc <= 1900u));
    }
    if (fmt.precision || fmt.scale) return false;
    switch (fmt.domain) {
    case TENZZA_TEXT_INT_OR_BOOL:
        return (dtype >= TENZZA_DTYPE_I8 && dtype <= TENZZA_DTYPE_U64) || dtype == TENZZA_DTYPE_BOOL;
    case TENZZA_TEXT_HUGEINT:
    case TENZZA_TEXT_BIASED_UHUGEINT:
    case TENZZA_TEXT_UUID: return dtype == TENZZA_DTYPE_I128;
    case TENZZA_TEXT_DATE_DAYS: return dtype == TENZZA_DTYPE_I32;
    case TENZZA_TEXT_TIME_US:
    case TENZZA_TEXT_TIMESTAMP_S:
    case TENZZA_TEXT_TIMESTAMP_MS:
    case TENZZA_TEXT_TIMESTAMP_US:
    case TENZZA_TEXT_TIMESTAMP_NS: return dtype == TENZZA_DTYPE_I64;
    case TENZZA_TEXT_BLOB: return dtype == TENZZA_DTYPE_VARCHAR;
    case TENZZA_TEXT_FLOAT32: return dtype == TENZZA_DTYPE_F32;
    case TENZZA_TEXT_FLOAT64: return dtype == TENZZA_DTYPE_F64;
    default: return false;
    }
}

TENZZA_SEM_HD inline uint32_t Digits(uint64_t x) {
    uint32_t n = 1u;
    if (x >= 10000000000000000ULL) { n += 16u; x /= 10000000000000000ULL; }
    if (x >= 100000000ULL) { n += 8u; x /= 100000000ULL; }
    if (x >= 10000ULL) { n += 4u; x /= 10000ULL; }
    if (x >= 100ULL) { n += 2u; x /= 100ULL; }
    return n + (x >= 10ULL);
}

// One limb at a time, keeping each intermediate below 10^9 * 2^32.
// At most three divisions reduce any unsigned 128-bit value to a uint64_t.
TENZZA_SEM_HD inline uint32_t RemoveNineDigits(uint64_t &hi, uint64_t &lo) {
    constexpr uint64_t base = 1000000000ULL;
    const uint64_t a = ((hi % base) << 32u) | (lo >> 32u);
    const uint64_t b = ((a % base) << 32u) | static_cast<uint32_t>(lo);
    hi /= base;
    lo = ((a / base) << 32u) | (b / base);
    return static_cast<uint32_t>(b % base);
}

TENZZA_SEM_HD inline uint32_t WriteDecimal(uint64_t hi, uint64_t lo, bool negative,
                                        uint8_t precision, uint8_t scale, uint8_t *dst) {
    if (negative) {
        lo = 0ULL - lo;
        hi = ~hi + (lo == 0u);
    }
    uint32_t low = 0u, middle = 0u, high = 0u, parts = 0u;
    if (hi) { low = RemoveNineDigits(hi, lo); ++parts; }
    if (hi) { middle = RemoveNineDigits(hi, lo); ++parts; }
    if (hi) { high = RemoveNineDigits(hi, lo); ++parts; }
    const uint32_t sign = negative ? 1u : 0u;
    const uint32_t digits = Digits(lo) + 9u * parts;
    // DECIMAL(p,p) omits the integral digit; DECIMAL(p,s) with p>s prints it.
    const uint32_t minimum = scale + (precision > scale ? 1u : 0u);
    const uint32_t length = sign + (digits < minimum ? minimum : digits) + (scale ? 1u : 0u);
    if (!dst) return length;
    const uint32_t point = length - scale;
    uint32_t pos = length;
    auto digit = [&](uint32_t d) {
        if (scale && pos == point) dst[--pos] = '.';
        dst[--pos] = static_cast<uint8_t>('0' + d);
    };
    for (uint32_t i = 0; i < parts; ++i) {
        uint32_t chunk = i == 0 ? low : i == 1 ? middle : high;
        for (uint32_t k = 0; k < 9u; ++k) {
            digit(chunk % 10u);
            chunk /= 10u;
        }
    }
    do {
        digit(static_cast<uint32_t>(lo % 10ULL));
        lo /= 10ULL;
    } while (lo);
    while (pos > sign) {
        const bool dot = scale && pos == point;
        dst[--pos] = dot ? '.' : '0';
    }
    if (negative) dst[0] = '-';
    return length;
}

TENZZA_SEM_HD inline uint8_t Hex(uint8_t value, bool upper) {
    return value < 10u ? static_cast<uint8_t>('0' + value)
                       : static_cast<uint8_t>((upper ? 'A' : 'a') + value - 10u);
}

TENZZA_SEM_HD inline uint32_t WriteUuid(uint64_t hi, uint64_t lo, uint8_t *dst) {
    if (dst) {
        uint32_t pos = 0;
        for (uint32_t i = 0; i < 16u; ++i) {
            if (i == 4u || i == 6u || i == 8u || i == 10u) dst[pos++] = '-';
            const uint8_t b = static_cast<uint8_t>((i < 8u ? hi : lo) >> (56u - 8u * (i & 7u)));
            dst[pos++] = Hex(b >> 4u, false);
            dst[pos++] = Hex(b & 15u, false);
        }
    }
    return 36u;
}

TENZZA_SEM_HD inline uint64_t WriteBlob(const TenzzaColumnView &src, uint64_t row, uint8_t *dst) {
    const uint64_t begin = src.d_offs[row];
    const uint64_t size = src.d_lens ? src.d_lens[row] : src.d_offs[row + 1u] - begin;
    if (begin > src.byte_count || size > src.byte_count - begin) return uint64_t(UINT32_MAX) + 1u;
    uint64_t pos = 0;
    for (uint64_t i = 0; i < size; ++i) {
        const uint8_t byte = static_cast<const uint8_t *>(src.d_data)[begin + i];
        if (byte >= 32u && byte <= 126u && byte != '\\' && byte != '\'' && byte != '"') {
            if (dst) dst[pos] = byte;
            ++pos;
        } else {
            if (dst) {
                dst[pos] = '\\';
                dst[pos + 1] = 'x';
                dst[pos + 2] = Hex(byte >> 4u, true);
                dst[pos + 3] = Hex(byte & 15u, true);
            }
            pos += 4u;
        }
    }
    return pos;
}

TENZZA_SEM_HD inline void TwoDigits(uint8_t *dst, uint32_t x) {
    dst[0] = static_cast<uint8_t>('0' + x / 10u);
    dst[1] = static_cast<uint8_t>('0' + x % 10u);
}

TENZZA_SEM_HD inline uint32_t WriteDate(int64_t days, uint8_t *dst) {
    if (!dst && days >= tenzza::runtime::semantics::DaysFromCivil(1, 1, 1) &&
        days <= tenzza::runtime::semantics::DaysFromCivil(9999, 12, 31)) return 10u;
    const auto d = tenzza::runtime::semantics::CivilFromDays(days);
    const bool bc = d.year <= 0;
    uint32_t year = static_cast<uint32_t>(bc ? 1 - d.year : d.year);
    const uint32_t n = year <= 9999u ? 4u : Digits(year);
    if (dst) {
        for (uint32_t k = n; k > 0; --k) {
            dst[k - 1] = static_cast<uint8_t>('0' + year % 10u);
            year /= 10u;
        }
        dst[n] = '-';
        TwoDigits(dst + n + 1u, d.month);
        dst[n + 3u] = '-';
        TwoDigits(dst + n + 4u, d.day);
        if (bc) {
            dst[n + 6u] = ' '; dst[n + 7u] = '('; dst[n + 8u] = 'B';
            dst[n + 9u] = 'C'; dst[n + 10u] = ')';
        }
    }
    return n + (bc ? 11u : 6u);
}

TENZZA_SEM_HD inline uint32_t WriteTime(uint64_t units, uint32_t per_second, uint32_t digits,
                                     uint8_t *dst) {
    uint32_t fraction = static_cast<uint32_t>(units % per_second);
    if (dst) {
        const uint32_t seconds = static_cast<uint32_t>(units / per_second);
        TwoDigits(dst, seconds / 3600u);
        dst[2] = ':';
        TwoDigits(dst + 3u, (seconds / 60u) % 60u);
        dst[5] = ':';
        TwoDigits(dst + 6u, seconds % 60u);
    }
    if (!fraction) return 8u;
    // DuckDB 1.3 StringFromTimestamp<true> copies its zero-initialized
    // six-byte microsecond buffer when only the nanosecond tail is nonzero.
    const bool sub_micro_only = digits == 9u && fraction < 1000u;
    while (fraction % 10u == 0u) { fraction /= 10u; --digits; }
    if (dst) {
        dst[8] = '.';
        for (uint32_t i = digits; i > 0; --i) {
            dst[8u + i] = (sub_micro_only && i <= 6u) ? 0u :
                          static_cast<uint8_t>('0' + fraction % 10u);
            fraction /= 10u;
        }
    }
    return 9u + digits;
}

TENZZA_SEM_HD inline uint64_t WriteTemporal(int64_t value, uint8_t kind, uint8_t *dst) {
    if (kind == TENZZA_TEXT_TIME_US) return WriteTime(static_cast<uint64_t>(value), 1000000u, 6u, dst);
    const int64_t infinity = kind == TENZZA_TEXT_DATE_DAYS ? INT32_MAX : INT64_MAX;
    if (value == infinity || value == -infinity) {
        const uint32_t sign = value < 0 ? 1u : 0u;
        if (dst) {
            if (sign) *dst++ = '-';
            dst[0] = 'i'; dst[1] = 'n'; dst[2] = 'f'; dst[3] = 'i';
            dst[4] = 'n'; dst[5] = 'i'; dst[6] = 't'; dst[7] = 'y';
        }
        return 8u + sign;
    }
    if (kind == TENZZA_TEXT_DATE_DAYS) return WriteDate(value, dst);
    const uint32_t per_second = kind == TENZZA_TEXT_TIMESTAMP_S ? 1u :
        kind == TENZZA_TEXT_TIMESTAMP_MS ? 1000u : kind == TENZZA_TEXT_TIMESTAMP_NS ? 1000000000u : 1000000u;
    const uint32_t digits = kind == TENZZA_TEXT_TIMESTAMP_S ? 0u :
        kind == TENZZA_TEXT_TIMESTAMP_MS ? 3u : kind == TENZZA_TEXT_TIMESTAMP_NS ? 9u : 6u;
    const int64_t day = 86400LL * per_second;
    int64_t days = value / day, time = value % day;
    if (time < 0) { --days; time += day; }
    // Respect DuckDB's checked conversion through microseconds for s/ms and
    // its checked midnight multiplication before emitting a date/time pair.
    const int64_t factor = kind == TENZZA_TEXT_TIMESTAMP_S ? 1000000LL :
                           kind == TENZZA_TEXT_TIMESTAMP_MS ? 1000LL : 1LL;
    if (value < INT64_MIN / factor || value > INT64_MAX / factor ||
        days < INT64_MIN / (kind == TENZZA_TEXT_TIMESTAMP_NS ? day : tenzza::runtime::semantics::kMicrosPerDay)) {
        return uint64_t(UINT32_MAX) + 1u;
    }
    const uint32_t n = WriteDate(days, dst);
    if (dst) dst[n] = ' ';
    return n + 1u + WriteTime(static_cast<uint64_t>(time), per_second, digits, dst ? dst + n + 1u : nullptr);
}

TENZZA_SEM_HD inline uint64_t WriteTimestampTz(int64_t utc_us, TenzzaTextFormat fmt, uint8_t *dst) {
    if (utc_us == INT64_MAX || utc_us == -INT64_MAX) {
        const uint32_t sign = utc_us < 0 ? 1u : 0u;
        if (dst) {
            if (sign) *dst++ = '-';
            dst[0] = 'i'; dst[1] = 'n'; dst[2] = 'f'; dst[3] = 'i';
            dst[4] = 'n'; dst[5] = 'i'; dst[6] = 't'; dst[7] = 'y';
        }
        return 8u + sign;
    }
    const uint16_t enc = static_cast<uint16_t>(fmt.precision) |
                         (static_cast<uint16_t>(fmt.scale) << 8u);
    const int32_t offset_min = (enc == 0u) ? 0 : (static_cast<int32_t>(enc) - 1000);
    const int64_t offset_us = static_cast<int64_t>(offset_min) * 60000000LL;
    if ((offset_us > 0LL && utc_us > INT64_MAX - offset_us) ||
        (offset_us < 0LL && utc_us < INT64_MIN - offset_us)) {
        return uint64_t(UINT32_MAX) + 1u;
    }
    const int64_t local_us = utc_us + offset_us;
    const uint64_t base_len = WriteTemporal(local_us, TENZZA_TEXT_TIMESTAMP_US, dst);
    if (base_len > UINT32_MAX) return base_len;
    const bool neg = (offset_min < 0);
    const uint32_t abs_min = static_cast<uint32_t>(neg ? -offset_min : offset_min);
    const uint32_t hh = abs_min / 60u;
    const uint32_t mm = abs_min % 60u;
    uint64_t pos = base_len;
    if (dst) {
        dst[pos] = neg ? '-' : '+';
        dst[pos + 1u] = static_cast<uint8_t>('0' + (hh / 10u));
        dst[pos + 2u] = static_cast<uint8_t>('0' + (hh % 10u));
    }
    pos += 3u;
    if (mm != 0u) {
        if (dst) {
            dst[pos] = ':';
            dst[pos + 1u] = static_cast<uint8_t>('0' + (mm / 10u));
            dst[pos + 2u] = static_cast<uint8_t>('0' + (mm % 10u));
        }
        pos += 3u;
    }
    return pos;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__
#endif
inline uint64_t FormatRow(const TenzzaColumnView &src, TenzzaTextFormat fmt,
                                     uint64_t row, uint8_t *dst) {
    if (fmt.domain == TENZZA_TEXT_FLOAT32) {
        return tenzza::string::flt::FormatFloat32(static_cast<const float *>(src.d_data)[row], dst);
    }
    if (fmt.domain == TENZZA_TEXT_FLOAT64) {
        return tenzza::string::flt::FormatFloat64(static_cast<const double *>(src.d_data)[row], dst);
    }
    if (fmt.domain == TENZZA_TEXT_TIMESTAMPTZ_US) {
        return WriteTimestampTz(static_cast<const int64_t *>(src.d_data)[row], fmt, dst);
    }
    if (fmt.domain == TENZZA_TEXT_BLOB) return WriteBlob(src, row, dst);
    if (fmt.domain >= TENZZA_TEXT_DATE_DAYS) {
        const int64_t value = src.dtype == TENZZA_DTYPE_I32 ? static_cast<const int32_t *>(src.d_data)[row]
                                                        : static_cast<const int64_t *>(src.d_data)[row];
        return WriteTemporal(value, fmt.domain, dst);
    }
    if (fmt.domain == TENZZA_TEXT_UUID && !dst) return 36u;
    if (src.dtype == TENZZA_DTYPE_I64) {
        const int64_t v = static_cast<const int64_t *>(src.d_data)[row];
        return WriteDecimal(v < 0 ? UINT64_MAX : 0ULL, static_cast<uint64_t>(v), v < 0,
                            fmt.precision, fmt.scale, dst);
    }
    const auto v = static_cast<const TenzzaI128 *>(src.d_data)[row];
    const uint64_t hi = static_cast<uint64_t>(v.hi);
    if (fmt.domain == TENZZA_TEXT_UUID) return WriteUuid(hi ^ (1ULL << 63u), v.lo, dst);
    const bool biased = fmt.domain == TENZZA_TEXT_BIASED_UHUGEINT;
    return WriteDecimal(biased ? hi ^ (1ULL << 63u) : hi, v.lo, !biased && v.hi < 0,
                        fmt.precision, fmt.scale, dst);
}
} // namespace tenzza::string::text
