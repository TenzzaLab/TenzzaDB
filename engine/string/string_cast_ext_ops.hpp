// SPDX-License-Identifier: Apache-2.0
// Extended GPU Cast, Arithmetic, and Internal Compression Operators (TENZZA_STR_DYN_CAST_EXT = 79):
//   1. CAST(INTERVAL AS VARCHAR)
//   2. (TRY_)CAST(VARCHAR AS TIME)
//   3. (TRY_)CAST(VARCHAR AS UUID)
//   4. (TRY_)CAST(VARCHAR AS BLOB)
//   5. (TRY_)CAST(VARCHAR AS UHUGEINT)
//   6. (TRY_)CAST(VARCHAR AS TIMESTAMP_S / TIMESTAMP_MS / TIMESTAMP_NS)
//   7. (TRY_)CAST(UHUGEINT <-> I8/I16/I32/I64/U8/U16/U32/U64/HUGEINT)
//   8. DECIMAL % DECIMAL (I16 / I32 / I64 / I128)
//   9. HUGEINT // HUGEINT and HUGEINT % HUGEINT
//  10. __internal_compress_string_hugeint(VARCHAR) -> HUGEINT
// Portable NVIDIA CUDA & AMD ROCm HIP.
#pragma once

#include "common/semantics/soft_f64_i128.hpp"
#include "common/text_and_format/printf_and_cast_rules.hpp"
#include "string/string_extended_ops_common.hpp"
#define TENZZA_DICT_TRANSFORMS_CORE_ONLY 1
#include "string/string_dict_transforms.hpp"
#undef TENZZA_DICT_TRANSFORMS_CORE_ONLY
#include "string/string_temporal_ext_ops.hpp"
#include "runtime/duckdb_semantics.hpp"

namespace tenzza::string::ext {
namespace r8_cast_ext {

constexpr uint32_t kCastOpIntervalToStr = 1u;
constexpr uint32_t kCastOpVarcharToTime = 2u;
constexpr uint32_t kCastOpVarcharToUuid = 3u;
constexpr uint32_t kCastOpVarcharToBlob = 4u;
constexpr uint32_t kCastOpVarcharToUhugeint = 5u;
constexpr uint32_t kCastOpVarcharToTsRes = 6u;
constexpr uint32_t kCastOpUhugeintInt = 7u;
constexpr uint32_t kCastOpDecimalMod = 8u;
constexpr uint32_t kCastOpHugeintDivMod = 9u;
constexpr uint32_t kCastOpCompressStrHugeint = 10u;
constexpr uint32_t kCastOpUhugeintMul = 11u;

constexpr uint32_t kCastFlagConvErr = 32u; // Maps to dst_out->has_nulls = 7u (ConversionException)

// ---------------------------------------------------------------------------
// 1. INTERVAL -> VARCHAR (exact DuckDB IntervalToStringCast::Format)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void AppendU64DecDev(uint64_t v, uint8_t *buf, uint32_t &len) {
    uint8_t rev[24];
    uint32_t nd = 0u;
    do { rev[nd++] = static_cast<uint8_t>('0' + (v % 10ULL)); v /= 10ULL; } while (v > 0ULL);
    for (uint32_t i = 0u; i < nd; ++i) buf[len++] = rev[nd - 1u - i];
}

__device__ __forceinline__ void AppendI64DecDev(int64_t v, uint8_t *buf, uint32_t &len) {
    if (v < 0LL) {
        buf[len++] = '-';
        const uint64_t mag = static_cast<uint64_t>(-(v + 1LL)) + 1ULL;
        AppendU64DecDev(mag, buf, len);
    } else {
        AppendU64DecDev(static_cast<uint64_t>(v), buf, len);
    }
}

__device__ __forceinline__ void AppendIvUnitDev(int32_t val, const char *word, uint32_t wlen,
                                                uint8_t *buf, uint32_t &len) {
    if (val == 0) return;
    if (len != 0u) buf[len++] = ' ';
    AppendI64DecDev(static_cast<int64_t>(val), buf, len);
    for (uint32_t i = 0u; i < wlen; ++i) buf[len++] = static_cast<uint8_t>(word[i]);
    if (val != 1 && val != -1) buf[len++] = 's';
}

__device__ __forceinline__ uint32_t FormatIntervalToBufDev(const TenzzaI128 &packed,
                                                           uint8_t buf[96]) {
    int64_t mo64 = 0LL, da64 = 0LL, micros = 0LL;
    r8_temporal::UnpackIntervalR8Dev(packed, mo64, da64, micros);
    const int32_t months_tot = static_cast<int32_t>(mo64);
    const int32_t days = static_cast<int32_t>(da64);
    uint32_t len = 0u;
    if (months_tot != 0) {
        const int32_t years = months_tot / 12;
        const int32_t months = months_tot - years * 12;
        AppendIvUnitDev(years, " year", 5u, buf, len);
        AppendIvUnitDev(months, " month", 6u, buf, len);
    }
    if (days != 0) AppendIvUnitDev(days, " day", 4u, buf, len);
    if (micros != 0LL) {
        if (len != 0u) buf[len++] = ' ';
        int64_t m = micros;
        if (m < 0LL) buf[len++] = '-';
        else m = -m;
        const int64_t hr = -(m / 3600000000LL);
        m += hr * 3600000000LL;
        const int64_t mn = -(m / 60000000LL);
        m += mn * 60000000LL;
        const int64_t sc = -(m / 1000000LL);
        m += sc * 1000000LL;
        const int64_t us = -m;
        if (hr < 10LL) buf[len++] = '0';
        AppendI64DecDev(hr, buf, len);
        buf[len++] = ':';
        buf[len++] = static_cast<uint8_t>('0' + (mn / 10LL));
        buf[len++] = static_cast<uint8_t>('0' + (mn % 10LL));
        buf[len++] = ':';
        buf[len++] = static_cast<uint8_t>('0' + (sc / 10LL));
        buf[len++] = static_cast<uint8_t>('0' + (sc % 10LL));
        if (us != 0LL) {
            buf[len++] = '.';
            uint8_t frac[6];
            int64_t u = us;
            for (int k = 5; k >= 0; --k) { frac[k] = static_cast<uint8_t>('0' + (u % 10LL)); u /= 10LL; }
            uint32_t flen = 6u;
            while (flen > 0u && frac[flen - 1u] == '0') --flen;
            for (uint32_t k = 0u; k < flen; ++k) buf[len++] = frac[k];
        }
    } else if (len == 0u) {
        static constexpr char kZero[9] = "00:00:00";
        for (uint32_t i = 0u; i < 8u; ++i) buf[len++] = static_cast<uint8_t>(kZero[i]);
    }
    return len;
}

// ---------------------------------------------------------------------------
// 2. VARCHAR -> TIME / UUID / BLOB / UHUGEINT / TIMESTAMP_S|MS|NS parsers
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t HexValR8Dev(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

__device__ __forceinline__ bool IsSpaceR8Dev(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

__device__ __forceinline__ bool ParseDoubleDigitR8Dev(const uint8_t *p, uint32_t len, uint32_t &i,
                                                      int32_t &out_v) {
    if (i >= len || p[i] < '0' || p[i] > '9') return false;
    out_v = static_cast<int32_t>(p[i++] - '0');
    if (i < len && p[i] >= '0' && p[i] <= '9') {
        out_v = out_v * 10 + static_cast<int32_t>(p[i++] - '0');
    }
    return true;
}

__device__ __forceinline__ bool MatchCiLitR8Dev(const uint8_t *p, uint32_t len, uint32_t pos,
                                                const char *lit, uint32_t ll) {
    if (pos + ll > len) return false;
    for (uint32_t k = 0u; k < ll; ++k) {
        uint8_t c = p[pos + k];
        if (c >= 'A' && c <= 'Z') c = static_cast<uint8_t>(c + 32u);
        if (c != static_cast<uint8_t>(lit[k])) return false;
    }
    return true;
}

// Mirrors DuckDB 1.3.0 Time::TryConvertInternal(buf, len, pos, result, strict=false, nanos).
__device__ __forceinline__ bool ParseTimeInternalR8Dev(const uint8_t *p, uint32_t len,
                                                       uint32_t &pos_out, int64_t &us_out,
                                                       bool want_ns, int32_t &ns_out) {
    pos_out = 0u;
    us_out = 0LL;
    ns_out = 0;
    if (len == 0u) return false;
    uint32_t pos = 0u;
    while (pos < len && IsSpaceR8Dev(p[pos])) ++pos;
    if (pos >= len || p[pos] < '0' || p[pos] > '9') return false;
    int64_t hh = 0LL;
    int32_t digits = 9;
    while (pos < len && p[pos] >= '0' && p[pos] <= '9') {
        if (digits-- > 0) hh = hh * 10LL + static_cast<int64_t>(p[pos++] - '0');
        else return false;
    }
    if (pos >= len || p[pos++] != ':') return false;
    int32_t mm = 0, ss = 0;
    if (pos < len) {
        if (!ParseDoubleDigitR8Dev(p, len, pos, mm) || mm < 0 || mm >= 60) return false;
    }
    if (pos < len) {
        if (p[pos++] != ':') return false;
        if (pos < len) {
            if (!ParseDoubleDigitR8Dev(p, len, pos, ss) || ss < 0 || ss >= 60) return false;
        }
    }
    int64_t micros = 0LL;
    if (pos < len && p[pos] == '.') {
        ++pos;
        int64_t mult = want_ns ? 100000000LL : 100000LL;
        while (pos < len && p[pos] >= '0' && p[pos] <= '9') {
            if (mult > 0LL) micros += static_cast<int64_t>(p[pos] - '0') * mult;
            ++pos;
            mult /= 10LL;
        }
        if (want_ns) {
            ns_out = static_cast<int32_t>(micros % 1000LL);
            micros /= 1000LL;
        }
    }
    pos_out = pos;
    us_out = hh * 3600000000LL + static_cast<int64_t>(mm) * 60000000LL +
             static_cast<int64_t>(ss) * 1000000LL + micros;
    return true;
}

// Mirrors DuckDB 1.3.0 Timestamp::TryConvertTimestamp (with optional nanos).
// Sets special_out: 0=finite, 1=+inf, -1=-inf.
__device__ __forceinline__ bool ParseTimestampFullR8Dev(const uint8_t *p, uint32_t len,
                                                        bool want_ns, int64_t &ts_us_out,
                                                        int32_t &ns_out, int32_t &special_out) {
    ts_us_out = 0LL;
    ns_out = 0;
    special_out = 0;
    uint32_t pos = 0u;
    while (pos < len && IsSpaceR8Dev(p[pos])) ++pos;
    if (pos >= len) return false;
    bool yearneg = false;
    if (p[pos] == '-') {
        yearneg = true;
        ++pos;
        if (pos >= len) return false;
    }
    int32_t days = 0;
    if (p[pos] < '0' || p[pos] > '9') {
        if (MatchCiLitR8Dev(p, len, pos, "infinity", 8u)) {
            pos += 8u;
            special_out = yearneg ? -1 : 1;
            ts_us_out = yearneg ? -INT64_MAX : INT64_MAX;
        } else if (MatchCiLitR8Dev(p, len, pos, "epoch", 5u)) {
            pos += 5u;
            ts_us_out = 0LL;
        } else {
            return false;
        }
        while (pos < len && IsSpaceR8Dev(p[pos])) ++pos;
        return pos == len;
    }
    int64_t year = 0LL;
    while (pos < len && p[pos] >= '0' && p[pos] <= '9') {
        if (year >= 100000000LL) return false;
        year = year * 10LL + static_cast<int64_t>(p[pos++] - '0');
    }
    if (yearneg) year = -year;
    if (pos >= len) return false;
    const uint8_t sep = p[pos++];
    if (sep != '-' && sep != '/' && sep != ' ' && sep != '\\') return false;
    int32_t mo = 0, dd = 0;
    if (!ParseDoubleDigitR8Dev(p, len, pos, mo)) return false;
    if (pos >= len || p[pos++] != sep) return false;
    if (!ParseDoubleDigitR8Dev(p, len, pos, dd)) return false;
    if (len - pos >= 5u && IsSpaceR8Dev(p[pos]) && p[pos + 1u] == '(' &&
        (p[pos + 2u] == 'b' || p[pos + 2u] == 'B') && (p[pos + 3u] == 'c' || p[pos + 3u] == 'C') &&
        p[pos + 4u] == ')') {
        if (yearneg || year == 0LL) return false;
        year = -year + 1LL;
        pos += 5u;
    }
    if (pos < len && p[pos] >= '0' && p[pos] <= '9') return false;
    if (!tenzza::runtime::semantics::MakeDateChecked(year, static_cast<int64_t>(mo),
                                                     static_cast<int64_t>(dd), days)) {
        return false;
    }
    int64_t base_us = 0LL;
    if (!tenzza::runtime::semantics::CheckedMulI64(static_cast<int64_t>(days),
                                                   tenzza::runtime::semantics::kMicrosPerDay,
                                                   base_us)) {
        return false;
    }
    if (pos == len) {
        if (base_us >= INT64_MAX || base_us <= -INT64_MAX) return false;
        ts_us_out = base_us;
        return true;
    }
    if (p[pos] == ' ' || p[pos] == 'T') ++pos;
    uint32_t tpos = 0u;
    int64_t time_us = 0LL;
    if (!ParseTimeInternalR8Dev(p + pos, len - pos, tpos, time_us, want_ns, ns_out)) return false;
    if (time_us > tenzza::runtime::semantics::kMicrosPerDay) return false;
    pos += tpos;
    int64_t total_us = 0LL;
    if (!tenzza::runtime::semantics::CheckedAddI64(base_us, time_us, total_us)) return false;
    if (pos < len) {
        if (p[pos] == 'Z') {
            ++pos;
        } else if (pos + 3u <= len && (p[pos] == '+' || p[pos] == '-') && p[pos + 1u] >= '0' &&
                   p[pos + 1u] <= '9' && p[pos + 2u] >= '0' && p[pos + 2u] <= '9') {
            // Exact mirror of DuckDB 1.3.0 Timestamp::TryParseUTCOffset
            const bool neg_o = (p[pos++] == '-');
            const int32_t oh = (p[pos] - '0') * 10 + (p[pos + 1u] - '0');
            pos += 2u;
            int32_t om = 0, os = 0;
            if (pos < len) {
                const bool colons = (p[pos] == ':');
                if (colons) ++pos;
                if (pos + 2u <= len && p[pos] >= '0' && p[pos] <= '9' && p[pos + 1u] >= '0' &&
                    p[pos + 1u] <= '9') {
                    om = (p[pos] - '0') * 10 + (p[pos + 1u] - '0');
                    pos += 2u;
                    if (pos < len && colons && p[pos] == ':') {
                        ++pos;
                        if (pos + 2u <= len && p[pos] >= '0' && p[pos] <= '9' &&
                            p[pos + 1u] >= '0' && p[pos + 1u] <= '9') {
                            os = (p[pos] - '0') * 10 + (p[pos + 1u] - '0');
                            pos += 2u;
                        }
                    }
                }
            }
            int64_t delta = (static_cast<int64_t>(oh) * 3600LL + static_cast<int64_t>(om) * 60LL +
                             static_cast<int64_t>(os)) *
                            1000000LL;
            if (neg_o) delta = -delta;
            if (!tenzza::runtime::semantics::CheckedSubI64(total_us, delta, total_us)) return false;
        } else if (p[pos] == ' ') {
            ++pos;
            const uint32_t tz_start = pos;
            while (pos < len) {
                const uint8_t c = p[pos];
                const bool ok_c = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                  (c >= '0' && c <= '9') || c == '/' || c == '_' || c == '+' ||
                                  c == '-';
                if (!ok_c) break;
                ++pos;
            }
            const uint32_t tz_len = pos - tz_start;
            if (tz_len != 0u && !(tz_len == 3u && MatchCiLitR8Dev(p, len, tz_start, "utc", 3u))) {
                return false;
            }
        } else {
            return false;
        }
        while (pos < len && IsSpaceR8Dev(p[pos])) ++pos;
        if (pos != len) return false;
    }
    if (total_us >= INT64_MAX || total_us <= -INT64_MAX) return false;
    ts_us_out = total_us;
    return true;
}

__device__ __forceinline__ bool ParseTimeStrDev(const uint8_t *p, uint32_t len, int64_t &us_out) {
    uint32_t pos = 0u;
    int32_t dummy_ns = 0;
    if (ParseTimeInternalR8Dev(p, len, pos, us_out, false, dummy_ns)) {
        return us_out <= tenzza::runtime::semantics::kMicrosPerDay;
    }
    int64_t ts_us = 0LL;
    int32_t special = 0;
    if (ParseTimestampFullR8Dev(p, len, false, ts_us, dummy_ns, special)) {
        if (special != 0) return false;
        int64_t rem = ts_us % tenzza::runtime::semantics::kMicrosPerDay;
        if (rem < 0LL) rem += tenzza::runtime::semantics::kMicrosPerDay;
        us_out = rem;
        return true;
    }
    return false;
}

__device__ __forceinline__ bool ParseUuidStrDev(const uint8_t *p, uint32_t len, TenzzaI128 &out) {
    if (len == 0u) return false;
    uint32_t start = 0u, end = len;
    if (p[0] == '{') {
        if (p[len - 1u] != '}') return false;
        start = 1u;
        end = len - 1u;
    }
    uint64_t up = 0ULL, lo = 0ULL;
    uint32_t cnt = 0u;
    for (uint32_t i = start; i < end; ++i) {
        if (p[i] == '-') continue;
        const int32_t hv = HexValR8Dev(p[i]);
        if (cnt >= 32u || hv < 0) return false;
        if (cnt < 16u) up = (up << 4u) | static_cast<uint64_t>(hv);
        else lo = (lo << 4u) | static_cast<uint64_t>(hv);
        ++cnt;
    }
    if (cnt != 32u) return false;
    out.lo = lo;
    out.hi = static_cast<int64_t>(up ^ (1ULL << 63u));
    return true;
}

__device__ __forceinline__ unsigned __int128 Pow10U128R8Dev(uint32_t e) {
    unsigned __int128 p = 1;
    for (uint32_t i = 0u; i < e; ++i) p *= 10u;
    return p;
}

__device__ __forceinline__ bool ParseUhugeintStrDev(const uint8_t *p, uint32_t len, TenzzaI128 &out) {
    uint32_t i = 0u;
    while (i < len && IsSpaceR8Dev(p[i])) ++i;
    if (i >= len) return false;
    if (p[i] == '-') {
        if (i + 1u >= len) return false;
        for (uint32_t q = i + 1u; q < len; ++q) {
            if (p[q] != '0') return false;
        }
        out.lo = 0ULL;
        out.hi = static_cast<int64_t>(1ULL << 63u);
        return true;
    }
    if (len - i >= 2u && p[i] == '0' &&
        (p[i + 1u] == 'x' || p[i + 1u] == 'X' || p[i + 1u] == 'b' || p[i + 1u] == 'B')) {
        return false;
    }
    const uint32_t start = (p[i] == '+') ? (i + 1u) : i;
    constexpr unsigned __int128 kU128Max = ~static_cast<unsigned __int128>(0);
    unsigned __int128 res = 0u, dec = 0u;
    int64_t dec_int = 0LL;
    uint32_t dec_id = 0u, dec_td = 0u;
    auto flush_dec = [&]() -> bool {
        if (dec_id == 0u) return true;
        if (dec != 0u) {
            if (dec_id > 38u) return false;
            const unsigned __int128 pw = Pow10U128R8Dev(dec_id);
            if (dec > kU128Max / pw) return false;
            dec *= pw;
            if (dec > kU128Max - static_cast<unsigned __int128>(dec_int)) return false;
            dec += static_cast<unsigned __int128>(dec_int);
        } else {
            dec = static_cast<unsigned __int128>(dec_int);
        }
        dec_td += dec_id;
        dec_int = 0LL;
        dec_id = 0u;
        return true;
    };
    auto on_fin = [&]() -> bool {
        if (!flush_dec()) return false;
        if (dec != 0u && dec_td != 0u) {
            while (dec_td > 38u) { dec /= Pow10U128R8Dev(38u); dec_td -= 38u; }
            dec /= Pow10U128R8Dev(dec_td - 1u);
            if (dec >= 5u) {
                if (res == kU128Max) return false;
                ++res;
            }
        }
        out.lo = static_cast<uint64_t>(res);
        // Tenzza stores UHUGEINT biased by (1ULL << 63) in hi.
        out.hi = static_cast<int64_t>(static_cast<uint64_t>(res >> 64u) ^ (1ULL << 63u));
        return true;
    };
    auto on_dig = [&](uint8_t d) -> bool {
        if (res > (kU128Max - static_cast<unsigned __int128>(d)) / 10u) return false;
        res = res * 10u + static_cast<unsigned __int128>(d);
        return true;
    };
    auto on_dec = [&](uint8_t d) -> bool {
        if (dec_int > (INT64_MAX - static_cast<int64_t>(d)) / 10LL && !flush_dec()) return false;
        dec_int = dec_int * 10LL + static_cast<int64_t>(d);
        ++dec_id;
        return true;
    };
    auto on_exp = [&](int16_t exp_val) -> bool {
        const int32_t e = static_cast<int32_t>(exp_val);
        if (e < -38) { res = 0u; dec = 0u; dec_int = 0LL; dec_id = 0u; dec_td = 0u; return on_fin(); }
        if (e < 0) {
            const unsigned __int128 pw = Pow10U128R8Dev(static_cast<uint32_t>(-e));
            const unsigned __int128 rem = res % pw;
            res /= pw;
            dec = rem;
            dec_td = static_cast<uint32_t>(-e);
            dec_int = 0LL;
            dec_id = 0u;
            return on_fin();
        }
        if (res != 0u) {
            if (e > 38) return false;
            const unsigned __int128 pw = Pow10U128R8Dev(static_cast<uint32_t>(e));
            if (res > kU128Max / pw) return false;
            res *= pw;
        }
        if (!flush_dec()) return false;
        if (dec == 0u) return on_fin();
        const int32_t de = e - static_cast<int32_t>(dec_td);
        unsigned __int128 rem = 0u;
        if (de < 0) {
            if (de < -38) return false;
            const unsigned __int128 pw = Pow10U128R8Dev(static_cast<uint32_t>(-de));
            rem = dec % pw;
            dec /= pw;
            dec_td -= static_cast<uint32_t>(e);
        } else {
            if (de > 38) return false;
            const unsigned __int128 pw = Pow10U128R8Dev(static_cast<uint32_t>(de));
            if (dec > kU128Max / pw) return false;
            dec *= pw;
            dec_td = 0u;
        }
        if (res > kU128Max - dec) return false;
        res += dec;
        dec = rem;
        return on_fin();
    };
    return tenzza::common::text::printf_cast::RunDuckDbIntCastLoop(
        p, len, start, on_dig, on_dec, on_exp, on_fin);
}

__device__ __forceinline__ bool ParseTsResStrDev(const uint8_t *p, uint32_t len, uint8_t res_kind,
                                                 int64_t &out_val) {
    // res_kind: 1=TS_S, 2=TS_MS, 3=TS_NS
    int64_t ts_us = 0LL;
    int32_t ns = 0;
    int32_t special = 0;
    if (!ParseTimestampFullR8Dev(p, len, res_kind == 3u, ts_us, ns, special)) return false;
    if (special != 0) {
        out_val = (special > 0) ? INT64_MAX : -INT64_MAX;
        return true;
    }
    if (res_kind == 1u || res_kind == 2u) {
        // Exact DuckDB Timestamp::GetEpochRounded half-away-from-epoch rounding.
        int64_t uv = ts_us;
        const int64_t scaling = (res_kind == 1u) ? 500000LL : 500LL;
        uv /= scaling;
        if (uv < 0LL) --uv;
        else ++uv;
        uv /= 2LL;
        out_val = uv;
        return true;
    }
    int64_t scaled = 0LL;
    if (!tenzza::runtime::semantics::CheckedMulI64(ts_us, 1000LL, scaled) ||
        !tenzza::runtime::semantics::CheckedAddI64(scaled, static_cast<int64_t>(ns), scaled)) {
        return false;
    }
    if (scaled >= INT64_MAX || scaled <= -INT64_MAX) return false;
    out_val = scaled;
    return true;
}

__device__ __forceinline__ bool MeasureBlobParseDev(const uint8_t *p, uint32_t len,
                                                    uint32_t &out_len) {
    out_len = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if (p[i] == '\\') {
            if (i + 3u >= len || p[i + 1u] != 'x' || HexValR8Dev(p[i + 2u]) < 0 ||
                HexValR8Dev(p[i + 3u]) < 0) {
                return false;
            }
            ++out_len;
            i += 3u;
        } else if (p[i] <= 127u) {
            ++out_len;
        } else {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ void WriteBlobParseDev(const uint8_t *p, uint32_t len, uint8_t *dst) {
    uint32_t o = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if (p[i] == '\\') {
            dst[o++] = static_cast<uint8_t>((HexValR8Dev(p[i + 2u]) << 4) | HexValR8Dev(p[i + 3u]));
            i += 3u;
        } else {
            dst[o++] = p[i];
        }
    }
}

// ---------------------------------------------------------------------------
// GPU Kernels for Mode 79
// ---------------------------------------------------------------------------

__global__ void IntervalToStrMeasureKernel(const TenzzaI128 *__restrict__ src,
                                           const uint64_t *__restrict__ v0, uint64_t r0,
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
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const uint64_t sr = (r0 == 1ULL) ? 0ULL : row;
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            if (!active || src == nullptr || !tenzza::runtime::prim::BitmaskRowValid(v0, sr)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint8_t tmp[96];
                out_len = FormatIntervalToBufDev(src[sr], tmp);
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

__global__ void IntervalToStrWriteKernel(const TenzzaI128 *__restrict__ src, uint64_t r0,
                                         const uint32_t *__restrict__ dst_offsets,
                                         const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                         uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        const uint64_t sr = (r0 == 1ULL) ? 0ULL : row;
        uint8_t tmp[96];
        const uint32_t n = FormatIntervalToBufDev(src[sr], tmp);
        uint8_t *dst = dst_chars + dst_offsets[row];
        for (uint32_t i = 0u; i < n; ++i) dst[i] = tmp[i];
    }
}

template <bool SrcFsst>
__global__ void VarcharToBlobMeasureKernel(ExtStrInputDev src, uint8_t try_mode,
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
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else if (MeasureBlobParseDev(ptr, slen, out_len)) {
                    vf = 1u;
                } else {
                    out_len = 0u;
                    l_null = 1u;
                    if (try_mode == 0u) l_err |= kCastFlagConvErr;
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
__global__ void VarcharToBlobWriteKernel(ExtStrInputDev src,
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
                    WriteBlobParseDev(ptr, slen, dst_chars + dst_offsets[row]);
                }
            }
        }
    }
}

template <bool SrcFsst>
__global__ void VarcharParseScalarKernel(ExtStrInputDev src, uint32_t subop, uint8_t p0, uint8_t p1,
                                         const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                         void *__restrict__ dst, uint64_t *__restrict__ dst_valid,
                                         uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
                if (subop == kCastOpVarcharToUuid || subop == kCastOpVarcharToUhugeint ||
                    subop == kCastOpCompressStrHugeint) {
                    static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{0ULL, 0LL};
                } else {
                    static_cast<int64_t *>(dst)[row] = 0LL;
                }
            } else {
                uint8_t sbuf[SrcFsst ? kDynFsstStackBuf : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kDynFsstStackBuf : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else if (subop == kCastOpCompressStrHugeint) {
                    // Inverse of DecompressStringRowDev for TENZZA_DTYPE_I128 (HUGEINT, unbiased)
                    uint8_t raw[16]{};
                    const uint32_t clen = (slen <= 15u) ? slen : 15u;
                    raw[0] = static_cast<uint8_t>(clen);
                    for (uint32_t k = 0u; k < clen; ++k) raw[15u - k] = ptr[k];
                    uint64_t lo = 0ULL, hi = 0ULL;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        lo |= (static_cast<uint64_t>(raw[k]) << (k << 3u));
                        hi |= (static_cast<uint64_t>(raw[8u + k]) << (k << 3u));
                    }
                    static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{lo, static_cast<int64_t>(hi)};
                    vf = 1u;
                } else if (subop == kCastOpVarcharToTime) {
                    int64_t v = 0LL;
                    if (ParseTimeStrDev(ptr, slen, v)) { vf = 1u; static_cast<int64_t *>(dst)[row] = v; }
                    else { static_cast<int64_t *>(dst)[row] = 0LL; l_null = 1u; if (p0 == 0u) l_err |= kCastFlagConvErr; }
                } else if (subop == kCastOpVarcharToTsRes) {
                    int64_t v = 0LL;
                    if (ParseTsResStrDev(ptr, slen, p1, v)) { vf = 1u; static_cast<int64_t *>(dst)[row] = v; }
                    else { static_cast<int64_t *>(dst)[row] = 0LL; l_null = 1u; if (p0 == 0u) l_err |= kCastFlagConvErr; }
                } else if (subop == kCastOpVarcharToUuid) {
                    TenzzaI128 v{0ULL, 0LL};
                    if (ParseUuidStrDev(ptr, slen, v)) { vf = 1u; static_cast<TenzzaI128 *>(dst)[row] = v; }
                    else { static_cast<TenzzaI128 *>(dst)[row] = v; l_null = 1u; if (p0 == 0u) l_err |= kCastFlagConvErr; }
                } else if (subop == kCastOpVarcharToUhugeint) {
                    TenzzaI128 v{0ULL, 0LL};
                    if (ParseUhugeintStrDev(ptr, slen, v)) { vf = 1u; static_cast<TenzzaI128 *>(dst)[row] = v; }
                    else { static_cast<TenzzaI128 *>(dst)[row] = v; l_null = 1u; if (p0 == 0u) l_err |= kCastFlagConvErr; }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void NumericCastArithExtKernel(uint32_t subop, uint8_t p0, uint8_t p1, uint8_t out_dt,
                                          const void *d0, const uint64_t *v0, uint64_t r0, uint8_t dt0,
                                          const void *d1, const uint64_t *v1, uint64_t r1, uint8_t dt1,
                                          const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                          void *__restrict__ dst, uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    auto read_i128 = [](const void *ptr, uint8_t dt, uint64_t idx) -> __int128 {
        switch (dt) {
        case TENZZA_DTYPE_I8: return static_cast<__int128>(static_cast<const int8_t *>(ptr)[idx]);
        case TENZZA_DTYPE_I16: return static_cast<__int128>(static_cast<const int16_t *>(ptr)[idx]);
        case TENZZA_DTYPE_I32: return static_cast<__int128>(static_cast<const int32_t *>(ptr)[idx]);
        case TENZZA_DTYPE_I64: return static_cast<__int128>(static_cast<const int64_t *>(ptr)[idx]);
        case TENZZA_DTYPE_U8: return static_cast<__int128>(static_cast<const uint8_t *>(ptr)[idx]);
        case TENZZA_DTYPE_U16: return static_cast<__int128>(static_cast<const uint16_t *>(ptr)[idx]);
        case TENZZA_DTYPE_U32: return static_cast<__int128>(static_cast<const uint32_t *>(ptr)[idx]);
        case TENZZA_DTYPE_U64: return static_cast<__int128>(static_cast<const uint64_t *>(ptr)[idx]);
        case TENZZA_DTYPE_I128: {
            const TenzzaI128 w = static_cast<const TenzzaI128 *>(ptr)[idx];
            return (static_cast<__int128>(w.hi) << 64u) | static_cast<unsigned __int128>(w.lo);
        }
        default: return 0;
        }
    };
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            const uint64_t s0 = (r0 == 1ULL) ? 0ULL : row;
            const uint64_t s1 = (r1 == 1ULL) ? 0ULL : row;
            const bool ok0 = active && (d0 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v0, s0);
            if (subop == kCastOpUhugeintInt) {
                // p0: try_mode (0/1), p1: dir (0 = UHUGEINT -> target, 1 = src -> UHUGEINT)
                if (!ok0) {
                    l_null = 1u;
                } else if (p1 == 0u) {
                    const TenzzaI128 w = static_cast<const TenzzaI128 *>(d0)[s0];
                    const uint64_t hi_u = static_cast<uint64_t>(w.hi) ^ (1ULL << 63u);
                    bool ok_c = true;
                    if (out_dt == TENZZA_DTYPE_I64) {
                        if (hi_u != 0ULL || w.lo > static_cast<uint64_t>(INT64_MAX)) ok_c = false;
                        else static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(w.lo);
                    } else if (out_dt == TENZZA_DTYPE_U64) {
                        if (hi_u != 0ULL) ok_c = false;
                        else static_cast<uint64_t *>(dst)[row] = w.lo;
                    } else if (out_dt == TENZZA_DTYPE_I32) {
                        if (hi_u != 0ULL || w.lo > static_cast<uint64_t>(INT32_MAX)) ok_c = false;
                        else static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(w.lo);
                    } else if (out_dt == TENZZA_DTYPE_U32) {
                        if (hi_u != 0ULL || w.lo > 0xFFFFFFFFULL) ok_c = false;
                        else static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(w.lo);
                    } else if (out_dt == TENZZA_DTYPE_I16) {
                        if (hi_u != 0ULL || w.lo > 32767ULL) ok_c = false;
                        else static_cast<int16_t *>(dst)[row] = static_cast<int16_t>(w.lo);
                    } else if (out_dt == TENZZA_DTYPE_U16) {
                        if (hi_u != 0ULL || w.lo > 65535ULL) ok_c = false;
                        else static_cast<uint16_t *>(dst)[row] = static_cast<uint16_t>(w.lo);
                    } else if (out_dt == TENZZA_DTYPE_I8) {
                        if (hi_u != 0ULL || w.lo > 127ULL) ok_c = false;
                        else static_cast<int8_t *>(dst)[row] = static_cast<int8_t>(w.lo);
                    } else if (out_dt == TENZZA_DTYPE_U8) {
                        if (hi_u != 0ULL || w.lo > 255ULL) ok_c = false;
                        else static_cast<uint8_t *>(dst)[row] = static_cast<uint8_t>(w.lo);
                    } else if (out_dt == TENZZA_DTYPE_I128) {
                        if ((hi_u >> 63u) != 0ULL) ok_c = false;
                        else static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{w.lo, static_cast<int64_t>(hi_u)};
                    } else if (out_dt == TENZZA_DTYPE_F64) {
                        static_cast<double *>(dst)[row] =
                            static_cast<double>(hi_u) * 18446744073709551616.0 +
                            static_cast<double>(w.lo);
                    } else if (out_dt == TENZZA_DTYPE_F32) {
                        static_cast<float *>(dst)[row] = static_cast<float>(
                            static_cast<double>(hi_u) * 18446744073709551616.0 +
                            static_cast<double>(w.lo));
                    } else if (out_dt == TENZZA_DTYPE_BOOL) {
                        static_cast<uint8_t *>(dst)[row] = (hi_u != 0ULL || w.lo != 0ULL) ? 1u : 0u;
                    } else {
                        ok_c = false;
                    }
                    if (ok_c) vf = 1u;
                    else { l_null = 1u; if (p0 == 0u) l_err |= kCastFlagConvErr; }
                } else {
                    // src -> UHUGEINT (biased)
                    bool ok_c = true;
                    unsigned __int128 uv = 0;
                    if (dt0 == TENZZA_DTYPE_BOOL) {
                        uv = static_cast<const uint8_t *>(d0)[s0] ? 1u : 0u;
                    } else if (dt0 == TENZZA_DTYPE_F32 || dt0 == TENZZA_DTYPE_F64) {
                        const double dv = (dt0 == TENZZA_DTYPE_F32)
                                              ? static_cast<double>(static_cast<const float *>(d0)[s0])
                                              : static_cast<const double *>(d0)[s0];
                        const double rv = rint(dv);
                        if (!isfinite(rv) || rv < 0.0 ||
                            rv >= 340282366920938463463374607431768211456.0) {
                            ok_c = false;
                        } else {
                            const double hi_d =
                                floor(rv * 5.42101086242752217003726400434970855712890625e-20);
                            const uint64_t hi_u = static_cast<uint64_t>(hi_d);
                            const double lo_d =
                                rv - static_cast<double>(hi_u) * 18446744073709551616.0;
                            const uint64_t lo_u =
                                (lo_d <= 0.0) ? 0ULL : static_cast<uint64_t>(lo_d);
                            uv = (static_cast<unsigned __int128>(hi_u) << 64u) |
                                 static_cast<unsigned __int128>(lo_u);
                        }
                    } else {
                        const __int128 sv = read_i128(d0, dt0, s0);
                        if (dt0 == TENZZA_DTYPE_U64) {
                            uv = static_cast<unsigned __int128>(static_cast<const uint64_t *>(d0)[s0]);
                        } else if (sv < 0) {
                            ok_c = false;
                        } else {
                            uv = static_cast<unsigned __int128>(sv);
                        }
                    }
                    if (ok_c) {
                        const uint64_t lo = static_cast<uint64_t>(uv);
                        const uint64_t hi = static_cast<uint64_t>(uv >> 64u) ^ (1ULL << 63u);
                        static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{lo, static_cast<int64_t>(hi)};
                        vf = 1u;
                    } else {
                        static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{0ULL, 0LL};
                        l_null = 1u;
                        if (p0 == 0u) l_err |= kCastFlagConvErr;
                    }
                }
            } else if (subop == kCastOpUhugeintMul) {
                if (!ok0 || !d1 || !tenzza::runtime::prim::BitmaskRowValid(v1, s1)) {
                    l_null = 1u;
                } else {
                    constexpr uint64_t bias = 1ULL << 63u;
                    const auto lhs = static_cast<const TenzzaI128 *>(d0)[s0];
                    const auto rhs = static_cast<const TenzzaI128 *>(d1)[s1];
                    bool overflow = false;
                    const auto product = tenzza::common::soft::u128_mul(
                        tenzza::common::soft::u128_words(lhs.lo, lhs.hi ^ bias),
                        tenzza::common::soft::u128_words(rhs.lo, rhs.hi ^ bias), overflow);
                    if (overflow) l_err |= kDynFlagRangeErr;
                    else {
                        static_cast<TenzzaI128 *>(dst)[row] = {product.lo, static_cast<int64_t>(product.hi ^ bias)};
                        vf = 1u;
                    }
                }
            } else if (subop == kCastOpDecimalMod || subop == kCastOpHugeintDivMod) {
                // For DecimalMod: operands already aligned to common scale by DuckDB; mod-by-0 -> NULL.
                // For HugeintDivMod: p0 == 0 -> '//', p0 == 1 -> '%'; div-by-0 -> NULL; INT128_MIN // -1 -> OutOfRange!
                const bool ok1 = (d1 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v1, s1);
                if (!ok0 || !ok1) {
                    l_null = 1u;
                } else {
                    const __int128 a = read_i128(d0, dt0, s0);
                    const __int128 b = read_i128(d1, dt1, s1);
                    if (b == 0) {
                        l_null = 1u;
                    } else {
                        const __int128 kI128Min =
                            static_cast<__int128>(static_cast<unsigned __int128>(1) << 127u);
                        __int128 res = 0;
                        if (subop == kCastOpHugeintDivMod && p0 == 0u && a == kI128Min && b == -1) {
                            l_err |= kDynFlagRangeErr;
                        } else if (!(subop == kCastOpHugeintDivMod && p0 == 0u) && a == kI128Min &&
                                   b == -1) {
                            res = 0;
                            vf = 1u;
                        } else {
                            const bool neg_a = (a < 0);
                            const bool neg_b = (b < 0);
                            const unsigned __int128 ua =
                                neg_a ? (static_cast<unsigned __int128>(-(a + 1)) + 1u)
                                      : static_cast<unsigned __int128>(a);
                            const unsigned __int128 ub =
                                neg_b ? (static_cast<unsigned __int128>(-(b + 1)) + 1u)
                                      : static_cast<unsigned __int128>(b);
                            uint64_t ql = 0ULL, qh = 0ULL, rl = 0ULL, rh = 0ULL;
                            tenzza::runtime::semantics::DivModU128(
                                static_cast<uint64_t>(ua), static_cast<uint64_t>(ua >> 64u),
                                static_cast<uint64_t>(ub), static_cast<uint64_t>(ub >> 64u), ql,
                                qh, rl, rh);
                            if (subop == kCastOpHugeintDivMod && p0 == 0u) {
                                const unsigned __int128 uq =
                                    (static_cast<unsigned __int128>(qh) << 64u) | ql;
                                res = (neg_a != neg_b)
                                          ? static_cast<__int128>(
                                                static_cast<unsigned __int128>(0) - uq)
                                          : static_cast<__int128>(uq);
                            } else {
                                const unsigned __int128 ur =
                                    (static_cast<unsigned __int128>(rh) << 64u) | rl;
                                res = neg_a ? static_cast<__int128>(
                                                  static_cast<unsigned __int128>(0) - ur)
                                            : static_cast<__int128>(ur);
                            }
                            vf = 1u;
                        }
                        if (out_dt == TENZZA_DTYPE_I16) static_cast<int16_t *>(dst)[row] = static_cast<int16_t>(res);
                        else if (out_dt == TENZZA_DTYPE_I32) static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(res);
                        else if (out_dt == TENZZA_DTYPE_I64) static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(res);
                        else static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{
                            static_cast<uint64_t>(res), static_cast<int64_t>(res >> 64u)};
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

struct CastExtDictI64Op {
    uint32_t subop;
    uint8_t p0;
    uint8_t p1;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, int64_t &out_v,
                                               uint8_t &err_m) const {
        // 1-symbol FSST leading-byte early reject for TIME / TIMESTAMP_S|MS|NS.
        if (sp.is_fsst != 0u) {
            ExtFsstCursor cur{};
            uint8_t b = 0u;
            bool got = false;
            while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
                if (!IsSpaceR8Dev(b)) { got = true; break; }
            }
            if (!got || !((b >= '0' && b <= '9') || b == '-' || b == 'i' || b == 'I' ||
                          b == 'e' || b == 'E')) {
                if (p0 == 0u) err_m |= static_cast<uint8_t>(kCastFlagConvErr);
                return false;
            }
        }
        uint8_t sbuf[512];
        const uint8_t *ptr = nullptr;
        uint32_t slen = 0u;
        if (!DecodeRawOrFsstToBufDev(sp, sbuf, 512u, ptr, slen)) {
            err_m |= kDictEntryStateOvf;
            return false;
        }
        const bool ok = (subop == kCastOpVarcharToTime) ? ParseTimeStrDev(ptr, slen, out_v)
                                                        : ParseTsResStrDev(ptr, slen, p1, out_v);
        if (!ok && p0 == 0u) err_m |= static_cast<uint8_t>(kCastFlagConvErr);
        return ok;
    }
};

struct CastExtDictI128Op {
    uint32_t subop;
    uint8_t p0;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, TenzzaI128 &out_v,
                                               uint8_t &err_m) const {
        uint8_t sbuf[512];
        const uint8_t *ptr = nullptr;
        uint32_t slen = 0u;
        if (!DecodeRawOrFsstToBufDev(sp, sbuf, 512u, ptr, slen)) {
            err_m |= kDictEntryStateOvf;
            return false;
        }
        if (subop == kCastOpCompressStrHugeint) {
            uint8_t raw[16]{};
            const uint32_t clen = (slen <= 15u) ? slen : 15u;
            raw[0] = static_cast<uint8_t>(clen);
            for (uint32_t k = 0u; k < clen; ++k) raw[15u - k] = ptr[k];
            uint64_t lo = 0ULL, hi = 0ULL;
            for (uint32_t k = 0u; k < 8u; ++k) {
                lo |= (static_cast<uint64_t>(raw[k]) << (k << 3u));
                hi |= (static_cast<uint64_t>(raw[8u + k]) << (k << 3u));
            }
            out_v = TenzzaI128{lo, static_cast<int64_t>(hi)};
            return true;
        }
        const bool ok = (subop == kCastOpVarcharToUuid) ? ParseUuidStrDev(ptr, slen, out_v)
                                                        : ParseUhugeintStrDev(ptr, slen, out_v);
        if (!ok && p0 == 0u) err_m |= static_cast<uint8_t>(kCastFlagConvErr);
        return ok;
    }
};

inline int32_t EvalCastExtOpsHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                  const char *h_params, uint32_t subop, uint8_t sep_is_null,
                                  TenzzaColumnView *dst_out, int32_t device_id) {
    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    const uint8_t p0 = (h_params != nullptr) ? static_cast<uint8_t>(h_params[0]) : 0u;
    const uint8_t p1 = (h_params != nullptr) ? static_cast<uint8_t>(h_params[1]) : 0u;
    const uint8_t p2 = (h_params != nullptr) ? static_cast<uint8_t>(h_params[2]) : 0u;

    // A. String-output ops: INTERVAL -> VARCHAR and VARCHAR -> BLOB
    if (subop == kCastOpIntervalToStr || subop == kCastOpVarcharToBlob) {
        ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
        if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        std::vector<std::shared_ptr<GpuColEntry>> pinned;
        ExtStrInputDev src_str{};
        uint64_t nrows = inputs[0].row_count;
        if (subop == kCastOpVarcharToBlob) {
            const int32_t rc = ResolveStringInput(inputs[0], src_str, pinned);
            if (rc != TENZZA_STRING_OK) return rc;
            nrows = src_str.row_count;
        } else if (inputs[0].storage_kind != TENZZA_STORAGE_FLAT ||
                   inputs[0].dtype != TENZZA_DTYPE_I128) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (has_fv && fr > nrows) nrows = fr;
        if (inputs[0].row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;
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
        if (subop == kCastOpIntervalToStr) {
            IntervalToStrMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const TenzzaI128 *>(inputs[0].d_data), inputs[0].d_valid_bits,
                inputs[0].row_count, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else if (src_str.kind == kInVNativeFsst) {
            VarcharToBlobMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src_str, p0, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            VarcharToBlobMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src_str, p0, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                    b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kCastFlagConvErr) != 0u) {
            dst_out->has_nulls = 7u;
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        if (total_bytes > 0ULL) {
            if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            guard.dirty = true;
            if (subop == kCastOpIntervalToStr) {
                IntervalToStrWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                    static_cast<const TenzzaI128 *>(inputs[0].d_data), inputs[0].row_count,
                    b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
            } else if (src_str.kind == kInVNativeFsst) {
                VarcharToBlobWriteKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src_str, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                    b_data.As<uint8_t>());
            } else {
                VarcharToBlobWriteKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src_str, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                    b_data.As<uint8_t>());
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

    // B. VARCHAR -> scalar ops: TIME, UUID, UHUGEINT, TS_S|MS|NS, compress_string_hugeint
    if (subop == kCastOpVarcharToTime || subop == kCastOpVarcharToUuid ||
        subop == kCastOpVarcharToUhugeint || subop == kCastOpVarcharToTsRes ||
        subop == kCastOpCompressStrHugeint) {
        if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        const bool is_128 = (subop == kCastOpVarcharToUuid || subop == kCastOpVarcharToUhugeint ||
                             subop == kCastOpCompressStrHugeint);
        const int32_t out_dt = is_128 ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_I64;
        ResetOutView(dst_out, out_dt);
        std::vector<std::shared_ptr<GpuColEntry>> pinned;
        std::shared_ptr<GpuVarcharNativeCompCol> vnative;
        std::shared_ptr<GpuVarcharDictCol> vdict;
        ExtStrInputDev src{};
        const int32_t rc = ResolveStringInput(inputs[0], src, pinned, &vnative, &vdict);
        if (rc != TENZZA_STRING_OK) return rc;
        uint64_t nrows = src.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        if (src.row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;
        uint32_t dict_err = 0u;
        const int32_t drc_dict =
            is_128 ? TryEvalUnaryFixedOpOnVNativeDict<TenzzaI128>(
                         src, vnative, vdict, d_fb, nrows, CastExtDictI128Op{subop, p0}, dict_err,
                         dst_out, device_id)
                   : TryEvalUnaryFixedOpOnVNativeDict<int64_t>(
                         src, vnative, vdict, d_fb, nrows, CastExtDictI64Op{subop, p0, p1},
                         dict_err, dst_out, device_id);
        if (drc_dict != kDictPushdownFallback) {
            if (drc_dict != TENZZA_STRING_OK) return drc_dict;
            if ((dict_err & kCastFlagConvErr) != 0u) {
                dst_out->has_nulls = 7u;
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            if ((dict_err & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            return TENZZA_STRING_OK;
        }
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(nrows * (is_128 ? sizeof(TenzzaI128) : sizeof(int64_t))) ||
            !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(nrows);
        if (src.kind == kInVNativeFsst) {
            VarcharParseScalarKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, subop, p0, p1, d_fb, nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta->flags);
        } else {
            VarcharParseScalarKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, subop, p0, p1, d_fb, nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta->flags);
        }
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kCastFlagConvErr) != 0u) {
            dst_out->has_nulls = 7u;
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }

    // C. Numeric Cast / Arith ops: UHUGEINT <-> int, DECIMAL %, HUGEINT // & %
    const bool is_bin = subop == kCastOpDecimalMod || subop == kCastOpHugeintDivMod || subop == kCastOpUhugeintMul;
    if ((is_bin && op_in != 2u) || (!is_bin && op_in != 1u)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (subop == kCastOpUhugeintMul && (inputs[0].dtype != TENZZA_DTYPE_I128 ||
        inputs[1].dtype != TENZZA_DTYPE_I128 || p2 != TENZZA_DTYPE_I128)) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint8_t out_dt = (subop == kCastOpHugeintDivMod) ? static_cast<uint8_t>(TENZZA_DTYPE_I128) : p2;
    size_t esz = 8u;
    switch (out_dt) {
    case TENZZA_DTYPE_BOOL: case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: esz = 1u; break;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: esz = 2u; break;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: esz = 4u; break;
    case TENZZA_DTYPE_I128: esz = 16u; break;
    default: esz = 8u; break;
    }
    ResetOutView(dst_out, static_cast<int32_t>(out_dt));
    if (inputs[0].storage_kind != TENZZA_STORAGE_FLAT ||
        (is_bin && inputs[1].storage_kind != TENZZA_STORAGE_FLAT)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    uint64_t nrows = inputs[0].row_count;
    if (is_bin && inputs[1].row_count > nrows) nrows = inputs[1].row_count;
    if (has_fv && fr > nrows) nrows = fr;
    if (inputs[0].row_count == 0ULL || (is_bin && inputs[1].row_count == 0ULL) || nrows == 0ULL) {
        return TENZZA_STRING_OK;
    }
    ScopedDeviceBuf b_data(device_id), b_valid(device_id);
    if (!b_data.Alloc(nrows * esz) || !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    NumericCastArithExtKernel<<<grid, kBlockThreads, 0, stream>>>(
        subop, p0, p1, out_dt, inputs[0].d_data, inputs[0].d_valid_bits, inputs[0].row_count,
        static_cast<uint8_t>(inputs[0].dtype), is_bin ? inputs[1].d_data : nullptr,
        is_bin ? inputs[1].d_valid_bits : nullptr, is_bin ? inputs[1].row_count : 0ULL,
        is_bin ? static_cast<uint8_t>(inputs[1].dtype) : 0u, d_fb, nrows, b_data.ptr,
        b_valid.As<uint64_t>(), d_meta->flags);
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kCastFlagConvErr) != 0u) {
        dst_out->has_nulls = 7u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((hm->flags[1] & kDynFlagRangeErr) != 0u) {
        dst_out->has_nulls = 2u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    dst_out->d_data = b_data.Release();
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    return TENZZA_STRING_OK;
}

} // namespace r8_cast_ext
} // namespace tenzza::string::ext
