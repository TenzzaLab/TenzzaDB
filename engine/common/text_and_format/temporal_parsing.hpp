// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Shared temporal parsing changes: MITNAR-1.0, TenzzaLab 2026.
// DuckDB 1.3 timestamp and time parsing for GPU kernels and Metal UMA.
#pragma once

#include "common/semantics/duckdb_semantics.hpp"
#include "common/text_and_format/utc_offset.hpp"

#include <cstdint>

namespace tenzza::common::text::temporal {

enum StrpTokKind : uint8_t {
    kSpLit = 0,
    kSpYear4 = 1,     // %Y
    kSpYear2 = 2,     // %y
    kSpMonth = 3,     // %m / %-m
    kSpDay = 4,       // %d / %-d
    kSpHour24 = 5,    // %H / %-H
    kSpHour12 = 6,    // %I / %-I
    kSpMin = 7,       // %M / %-M
    kSpSec = 8,       // %S / %-S
    kSpMicros = 9,    // %f (1..6 digits)
    kSpMillis = 10,   // %g (1..3 digits)
    kSpNanos = 11,    // %n (1..9 digits)
    kSpAmPm = 12,     // %p
    kSpMonthAbbr = 13,// %b / %h
    kSpMonthFull = 14,// %B
    kSpDoy = 15,      // %j / %-j
    kSpUtcOff = 16,   // %z
    kSpWdayAbbr = 17, // %a
    kSpWdayFull = 18, // %A
    kSpWday06 = 19,   // %w (0..6)
    kSpWday17 = 20    // %u (1..7)
};

struct StrpTok {
    uint8_t kind;
    uint8_t lit_off;
    uint8_t lit_len;
    uint8_t max_w;
};

struct StrpProg {
    uint8_t num_toks;
    uint8_t has_tz;
    uint8_t try_mode;   // 0 strict, 1 try_strptime, 2 TRY(strptime) preserves special dates
    uint8_t ns_mode;    // 1 = return TIMESTAMP_NS (nanoseconds)
    uint8_t multi_mode; // 0 single/final, 1 strict non-final, 2 TRY non-final (INT64_MIN sentinel)
    uint8_t lits[128];
    StrpTok toks[48];
};

enum StrpRowStatus : uint8_t {
    kStrpOk = 0u,
    kStrpSyntaxMismatch = 1u,
    kStrpRangeConvErr = 2u
};

enum StrpAction : uint8_t {
    kStrpActionValid = 0u,
    kStrpActionNull = 1u,
    kStrpActionInvalidInput = 2u,
    kStrpActionConvError = 3u
};

static constexpr int64_t kStrpTryRangeSentinel = (-9223372036854775807LL - 1LL);

inline bool CompileStrptimeFormat(const char *fmt, uint32_t fmt_len, uint64_t flags, StrpProg &out) {
    const uint8_t try_mode = flags & 4u ? 2u : (flags & 1u ? 1u : 0u);
    const uint8_t ns_mode = flags & 2u ? 1u : 0u;
    const uint8_t multi_mode = flags & 16u ? 2u : (flags & 8u ? 1u : 0u);
    out = StrpProg{};
    out.try_mode = try_mode;
    out.ns_mode = ns_mode;
    out.multi_mode = multi_mode;
    if (!fmt || fmt_len == 0u || fmt_len > 128u) return false;
    uint8_t lit_used = 0u;
    uint8_t ntoks = 0u;
    auto push_lit_byte = [&](uint8_t b, uint8_t &cur_start, uint8_t &cur_len) -> bool {
        if (lit_used >= 128u) return false;
        if (cur_len == 0u) cur_start = lit_used;
        out.lits[lit_used++] = b;
        ++cur_len;
        return true;
    };
    auto flush_lit = [&](uint8_t start_off, uint8_t len) -> bool {
        if (len == 0u) return true;
        if (ntoks >= 48u) return false;
        out.toks[ntoks++] = StrpTok{kSpLit, start_off, len, 0u};
        return true;
    };
    auto push_tok = [&](uint8_t kind, uint8_t mw) -> bool {
        if (ntoks >= 48u) return false;
        out.toks[ntoks++] = StrpTok{kind, 0u, 0u, mw};
        return true;
    };
    auto push_single_lit = [&](uint8_t ch) -> bool {
        if (lit_used >= 128u || ntoks >= 48u) return false;
        const uint8_t off = lit_used;
        out.lits[lit_used++] = ch;
        out.toks[ntoks++] = StrpTok{kSpLit, off, 1u, 0u};
        return true;
    };
    uint8_t cur_lit_start = 0u;
    uint8_t cur_lit_len = 0u;
    for (uint32_t i = 0u; i < fmt_len; ++i) {
        if (fmt[i] != '%') {
            if (!push_lit_byte(static_cast<uint8_t>(fmt[i]), cur_lit_start, cur_lit_len)) return false;
            continue;
        }
        if (i + 1u >= fmt_len) return false;
        char c = fmt[++i];
        if (c == '%') {
            if (!push_lit_byte('%', cur_lit_start, cur_lit_len)) return false;
            continue;
        }
        if (!flush_lit(cur_lit_start, cur_lit_len)) return false;
        cur_lit_len = 0u;
        if (c == '-') {
            if (i + 1u >= fmt_len) return false;
            c = fmt[++i];
        }
        if (c == 'T' || c == 'X') {
            if (!push_tok(kSpHour24, 2u) || !push_single_lit(':') || !push_tok(kSpMin, 2u) ||
                !push_single_lit(':') || !push_tok(kSpSec, 2u)) {
                return false;
            }
            continue;
        }
        if (c == 'x') {
            if (!push_tok(kSpYear4, 4u) || !push_single_lit('-') || !push_tok(kSpMonth, 2u) ||
                !push_single_lit('-') || !push_tok(kSpDay, 2u)) {
                return false;
            }
            continue;
        }
        if (c == 'c') {
            if (!push_tok(kSpYear4, 4u) || !push_single_lit('-') || !push_tok(kSpMonth, 2u) ||
                !push_single_lit('-') || !push_tok(kSpDay, 2u) || !push_single_lit(' ') ||
                !push_tok(kSpHour24, 2u) || !push_single_lit(':') || !push_tok(kSpMin, 2u) ||
                !push_single_lit(':') || !push_tok(kSpSec, 2u)) {
                return false;
            }
            continue;
        }
        uint8_t kind = 0u;
        uint8_t mw = 0u;
        switch (c) {
        case 'Y': kind = kSpYear4; mw = 4u; break;
        case 'y': kind = kSpYear2; mw = 2u; break;
        case 'm': kind = kSpMonth; mw = 2u; break;
        case 'd': kind = kSpDay; mw = 2u; break;
        case 'H': kind = kSpHour24; mw = 2u; break;
        case 'I': kind = kSpHour12; mw = 2u; break;
        case 'M': kind = kSpMin; mw = 2u; break;
        case 'S': kind = kSpSec; mw = 2u; break;
        case 'f': kind = kSpMicros; mw = 6u; break;
        case 'g': kind = kSpMillis; mw = 3u; break;
        case 'n': kind = kSpNanos; mw = 9u; break;
        case 'p': kind = kSpAmPm; mw = 2u; break;
        case 'b': case 'h': kind = kSpMonthAbbr; mw = 3u; break;
        case 'B': kind = kSpMonthFull; mw = 9u; break;
        case 'j': kind = kSpDoy; mw = 3u; break;
        case 'z': kind = kSpUtcOff; mw = 9u; out.has_tz = 1u; break;
        case 'a': kind = kSpWdayAbbr; mw = 3u; break;
        case 'A': kind = kSpWdayFull; mw = 9u; break;
        case 'w': kind = kSpWday06; mw = 1u; break;
        case 'u': kind = kSpWday17; mw = 1u; break;
        default: return false;
        }
        if (!push_tok(kind, mw)) return false;
    }
    if (!flush_lit(cur_lit_start, cur_lit_len)) return false;
    out.num_toks = ntoks;
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool IsAsciiSpace(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

TENZZA_HD TENZZA_FORCEINLINE uint8_t ToLowerAscii(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32u) : c;
}

TENZZA_HD TENZZA_FORCEINLINE bool MatchCiWordExact(const uint8_t *p, uint32_t pos, uint32_t len,
                                                    const char *word, uint32_t wlen) {
    if (pos > len || wlen > len - pos) return false;
    for (uint32_t i = 0u; i < wlen; ++i) {
        if (ToLowerAscii(p[pos + i]) != static_cast<uint8_t>(word[i])) return false;
    }
    uint32_t tail = pos + wlen;
    while (tail < len && IsAsciiSpace(p[tail])) ++tail;
    return tail == len;
}

TENZZA_HD TENZZA_FORCEINLINE StrpRowStatus ParseStrptimeRowStatus(const StrpProg &prog,
                                                                  const uint8_t *p, uint32_t len,
                                                                  int64_t &ts_out) {
    int32_t year = 1900, month = 1, day = 1, hour = 0, minute = 0, sec = 0, sub_ns = 0;
    int32_t ampm = 0; // 0=none, 1=AM, 2=PM
    int32_t doy_val = 0;
    bool has_numeric_md = false;
    int32_t tz_off_sec = 0;
    uint32_t pos = 0u;
    while (pos < len && IsAsciiSpace(p[pos])) ++pos;

    // DuckDB 1.3.0 StrpTimeFormat::Parse skips leading ASCII whitespace unconditionally, then
    // checks 'infinity', '-infinity', 'epoch' before format-token matching; strptime returns
    // special value while try_strptime's TryToTimestamp returns default {1900,1,1,0,0,0}.
    {
        int32_t special_kind = 0; // 1=inf, 2=-inf, 3=epoch
        if (MatchCiWordExact(p, pos, len, "infinity", 8u)) special_kind = 1;
        else if (MatchCiWordExact(p, pos, len, "-infinity", 9u)) special_kind = 2;
        else if (MatchCiWordExact(p, pos, len, "epoch", 5u)) special_kind = 3;
        if (special_kind != 0) {
            if (prog.try_mode == 1u) {
                const int64_t d1900 = calendar::DaysFromCivil(1900, 1, 1);
                ts_out = prog.ns_mode ? (d1900 * 86400000000000LL) : (d1900 * 86400000000LL);
                return kStrpOk;
            }
            if (special_kind == 1) ts_out = INT64_MAX;
            else if (special_kind == 2) ts_out = -INT64_MAX;
            else ts_out = 0LL;
            return kStrpOk;
        }
    }

    static constexpr const char *kMonAbbr[12] = {
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
    };
    static constexpr const char *kMonFull[12] = {
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december"
    };
    static constexpr uint8_t kMonFullLen[12] = {7, 8, 5, 5, 3, 4, 4, 6, 9, 7, 8, 8};
    static constexpr const char *kWdayAbbr[7] = {
        "sun", "mon", "tue", "wed", "thu", "fri", "sat"
    };
    static constexpr const char *kWdayFull[7] = {
        "sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"
    };
    static constexpr uint8_t kWdayFullLen[7] = {6, 6, 7, 9, 8, 6, 8};

    for (uint8_t t = 0u; t < prog.num_toks; ++t) {
        const StrpTok tok = prog.toks[t];
        if (tok.kind == kSpLit) {
            uint8_t l = 0u;
            while (l < tok.lit_len) {
                const uint8_t lc = prog.lits[tok.lit_off + l];
                if (IsAsciiSpace(lc)) {
                    if (pos >= len || !IsAsciiSpace(p[pos])) return kStrpSyntaxMismatch;
                    while (pos < len && IsAsciiSpace(p[pos])) ++pos;
                    while (l < tok.lit_len && IsAsciiSpace(prog.lits[tok.lit_off + l])) ++l;
                } else {
                    if (pos >= len || p[pos] != lc) return kStrpSyntaxMismatch;
                    ++pos;
                    ++l;
                }
            }
            continue;
        }
        if (tok.kind == kSpAmPm) {
            if (pos + 2u > len) return kStrpSyntaxMismatch;
            const uint8_t c0 = ToLowerAscii(p[pos]);
            const uint8_t c1 = ToLowerAscii(p[pos + 1u]);
            if (c1 != 'm' || (c0 != 'a' && c0 != 'p')) return kStrpSyntaxMismatch;
            ampm = (c0 == 'p') ? 2 : 1;
            pos += 2u;
            continue;
        }
        if (tok.kind == kSpMonthAbbr) {
            if (pos + 3u > len) return kStrpSyntaxMismatch;
            int32_t found = -1;
            for (int32_t m = 0; m < 12; ++m) {
                if (ToLowerAscii(p[pos]) == static_cast<uint8_t>(kMonAbbr[m][0]) &&
                    ToLowerAscii(p[pos + 1u]) == static_cast<uint8_t>(kMonAbbr[m][1]) &&
                    ToLowerAscii(p[pos + 2u]) == static_cast<uint8_t>(kMonAbbr[m][2])) {
                    found = m + 1;
                    break;
                }
            }
            if (found < 0) return kStrpSyntaxMismatch;
            month = found;
            pos += 3u;
            continue;
        }
        if (tok.kind == kSpMonthFull) {
            int32_t found = -1;
            for (int32_t m = 0; m < 12; ++m) {
                const uint32_t ml = kMonFullLen[m];
                if (pos + ml <= len) {
                    bool eq = true;
                    for (uint32_t k = 0u; k < ml; ++k) {
                        if (ToLowerAscii(p[pos + k]) != static_cast<uint8_t>(kMonFull[m][k])) {
                            eq = false; break;
                        }
                    }
                    if (eq) { found = m + 1; pos += ml; break; }
                }
            }
            if (found < 0) return kStrpSyntaxMismatch;
            month = found;
            continue;
        }
        if (tok.kind == kSpWdayAbbr) {
            if (pos + 3u > len) return kStrpSyntaxMismatch;
            bool ok_w = false;
            for (int32_t w = 0; w < 7; ++w) {
                if (ToLowerAscii(p[pos]) == static_cast<uint8_t>(kWdayAbbr[w][0]) &&
                    ToLowerAscii(p[pos + 1u]) == static_cast<uint8_t>(kWdayAbbr[w][1]) &&
                    ToLowerAscii(p[pos + 2u]) == static_cast<uint8_t>(kWdayAbbr[w][2])) {
                    ok_w = true;
                    break;
                }
            }
            if (!ok_w) return kStrpSyntaxMismatch;
            pos += 3u;
            continue;
        }
        if (tok.kind == kSpWdayFull) {
            bool ok_w = false;
            for (int32_t w = 0; w < 7; ++w) {
                const uint32_t wl = kWdayFullLen[w];
                if (pos + wl <= len) {
                    bool eq = true;
                    for (uint32_t k = 0u; k < wl; ++k) {
                        if (ToLowerAscii(p[pos + k]) != static_cast<uint8_t>(kWdayFull[w][k])) {
                            eq = false; break;
                        }
                    }
                    if (eq) { ok_w = true; pos += wl; break; }
                }
            }
            if (!ok_w) return kStrpSyntaxMismatch;
            continue;
        }
        if (tok.kind == kSpUtcOff) {
            if (!utc_offset::ParseUtcOffset(p, len, pos, tz_off_sec)) return kStrpSyntaxMismatch;
            continue;
        }
        // Numeric specifier
        uint64_t val = 0ULL;
        uint32_t digs = 0u;
        while (pos < len && digs < tok.max_w && p[pos] >= '0' && p[pos] <= '9') {
            val = val * 10ULL + static_cast<uint64_t>(p[pos] - '0');
            ++pos;
            ++digs;
        }
        if (digs == 0u) return kStrpSyntaxMismatch;
        switch (tok.kind) {
        case kSpYear4: year = static_cast<int32_t>(val); break;
        case kSpYear2:
            if (val >= 100ULL) return kStrpSyntaxMismatch;
            year = (val >= 69ULL) ? (1900 + static_cast<int32_t>(val)) : (2000 + static_cast<int32_t>(val));
            break;
        case kSpMonth:
            if (val < 1ULL || val > 12ULL) return kStrpSyntaxMismatch;
            month = static_cast<int32_t>(val);
            has_numeric_md = true;
            break;
        case kSpDay:
            if (val < 1ULL || val > 31ULL) return kStrpSyntaxMismatch;
            day = static_cast<int32_t>(val);
            has_numeric_md = true;
            break;
        case kSpHour24:
            if (val >= 24ULL) return kStrpSyntaxMismatch;
            hour = static_cast<int32_t>(val);
            break;
        case kSpHour12:
            if (val < 1ULL || val > 12ULL) return kStrpSyntaxMismatch;
            hour = static_cast<int32_t>(val);
            break;
        case kSpMin:
            if (val >= 60ULL) return kStrpSyntaxMismatch;
            minute = static_cast<int32_t>(val);
            break;
        case kSpSec:
            if (val >= 60ULL) return kStrpSyntaxMismatch;
            sec = static_cast<int32_t>(val);
            break;
        case kSpMicros:
            for (; digs < 6u; ++digs) val *= 10ULL;
            sub_ns = static_cast<int32_t>(val * 1000ULL);
            break;
        case kSpMillis:
            for (; digs < 3u; ++digs) val *= 10ULL;
            sub_ns = static_cast<int32_t>(val * 1000000ULL);
            break;
        case kSpNanos:
            for (; digs < 9u; ++digs) val *= 10ULL;
            sub_ns = static_cast<int32_t>(val);
            break;
        case kSpDoy:
            if (val < 1ULL || val > 366ULL) return kStrpSyntaxMismatch;
            // Numeric month/day takes precedence. Named months do not
            // suppress an ordinal day, and two active ordinals conflict.
            if (!has_numeric_md && doy_val != 0) return kStrpSyntaxMismatch;
            doy_val = static_cast<int32_t>(val);
            break;
        case kSpWday06:
            if (val > 6ULL) return kStrpSyntaxMismatch;
            break;
        case kSpWday17:
            if (val < 1ULL || val > 7ULL) return kStrpSyntaxMismatch;
            break;
        default:
            return kStrpSyntaxMismatch;
        }
    }
    while (pos < len && IsAsciiSpace(p[pos])) ++pos;
    if (pos != len) return kStrpSyntaxMismatch;
    if (ampm != 0) {
        if (hour < 0 || hour > 12) return kStrpSyntaxMismatch;
        if (ampm == 1) {
            if (hour == 12) hour = 0;
        } else {
            if (hour != 12) hour += 12;
        }
    }
    int64_t days = 0LL;
    if (!has_numeric_md && doy_val > 0) {
        // DuckDB 1.3.0 allows %j == 366 even in non-leap years (rolls over to next Jan 1).
        days = calendar::DaysFromCivil(year, 1, 1) + static_cast<int64_t>(doy_val - 1);
    } else {
        if (day > calendar::DaysInMonthGregorian(year, month)) return kStrpRangeConvErr;
        days = calendar::DaysFromCivil(year, month, day);
    }
    if (prog.ns_mode != 0u) {
        // DuckDB checks the midnight timestamp before adding the time.
        // TRY_STRPTIME also rejects a finite parse that hits an infinity sentinel.
        const int64_t seconds = hour * 3600LL + minute * 60LL + sec - tz_off_sec;
        int64_t midnight = 0LL;
        if (!semantics::CheckedMulI64(days, 86400000000000LL, midnight) ||
            !semantics::CheckedAddI64(midnight, seconds * 1000000000LL + sub_ns, ts_out)) {
            return kStrpRangeConvErr;
        }
        if (prog.try_mode == 1u && (ts_out == INT64_MAX || ts_out == -INT64_MAX)) {
            return kStrpRangeConvErr;
        }
    } else {
        ts_out = days * 86400000000LL + static_cast<int64_t>(hour) * 3600000000LL +
                 static_cast<int64_t>(minute) * 60000000LL + static_cast<int64_t>(sec) * 1000000LL +
                 static_cast<int64_t>((sub_ns + 500) / 1000) - static_cast<int64_t>(tz_off_sec) * 1000000LL;
    }
    return kStrpOk;
}

TENZZA_HD TENZZA_FORCEINLINE bool ParseStrptimeRow(const StrpProg &prog, const uint8_t *p,
                                                   uint32_t len, int64_t &ts_out) {
    return ParseStrptimeRowStatus(prog, p, len, ts_out) == kStrpOk;
}

TENZZA_HD TENZZA_FORCEINLINE StrpAction EvalStrptimeRowAction(const StrpProg &prog,
                                                              const uint8_t *p, uint32_t len,
                                                              int64_t &ts_out) {
    const StrpRowStatus st = ParseStrptimeRowStatus(prog, p, len, ts_out);
    if (st == kStrpOk) return kStrpActionValid;
    if (st == kStrpRangeConvErr) {
        if (prog.try_mode == 0u || prog.multi_mode == 1u) return kStrpActionConvError;
        if (prog.multi_mode == 2u) {
            ts_out = kStrpTryRangeSentinel;
            return kStrpActionValid;
        }
        return kStrpActionNull;
    }
    return (prog.try_mode == 0u && prog.multi_mode == 0u) ? kStrpActionInvalidInput
                                                          : kStrpActionNull;
}

TENZZA_HD TENZZA_FORCEINLINE bool ParseDoubleDigit(const uint8_t *p, uint32_t len, uint32_t &i,
                                                      int32_t &out_v) {
    if (i >= len || p[i] < '0' || p[i] > '9') return false;
    out_v = static_cast<int32_t>(p[i++] - '0');
    if (i < len && p[i] >= '0' && p[i] <= '9') {
        out_v = out_v * 10 + static_cast<int32_t>(p[i++] - '0');
    }
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool MatchCiLit(const uint8_t *p, uint32_t len, uint32_t pos,
                                                const char *lit, uint32_t ll) {
    if (pos > len || ll > len - pos) return false;
    for (uint32_t k = 0u; k < ll; ++k) {
        uint8_t c = p[pos + k];
        if (c >= 'A' && c <= 'Z') c = static_cast<uint8_t>(c + 32u);
        if (c != static_cast<uint8_t>(lit[k])) return false;
    }
    return true;
}

// Mirrors DuckDB 1.3.0 Time::TryConvertInternal(buf, len, pos, result, strict=false, nanos).
TENZZA_HD TENZZA_FORCEINLINE bool ParseTimeInternal(const uint8_t *p, uint32_t len,
                                                       uint32_t &pos_out, int64_t &us_out,
                                                       bool want_ns, int32_t &ns_out) {
    pos_out = 0u;
    us_out = 0LL;
    ns_out = 0;
    if (len == 0u) return false;
    uint32_t pos = 0u;
    while (pos < len && IsAsciiSpace(p[pos])) ++pos;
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
        if (!ParseDoubleDigit(p, len, pos, mm) || mm < 0 || mm >= 60) return false;
    }
    if (pos < len) {
        if (p[pos++] != ':') return false;
        if (pos < len) {
            if (!ParseDoubleDigit(p, len, pos, ss) || ss < 0 || ss >= 60) return false;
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
TENZZA_HD TENZZA_FORCEINLINE bool ParseTimestamp(const uint8_t *p, uint32_t len,
                                                        bool want_ns, int64_t &ts_us_out,
                                                        int32_t &ns_out, int32_t &special_out) {
    ts_us_out = 0LL;
    ns_out = 0;
    special_out = 0;
    uint32_t pos = 0u;
    while (pos < len && IsAsciiSpace(p[pos])) ++pos;
    if (pos >= len) return false;
    bool yearneg = false;
    if (p[pos] == '-') {
        yearneg = true;
        ++pos;
        if (pos >= len) return false;
    }
    int32_t days = 0;
    if (p[pos] < '0' || p[pos] > '9') {
        if (MatchCiLit(p, len, pos, "infinity", 8u)) {
            pos += 8u;
            special_out = yearneg ? -1 : 1;
            ts_us_out = yearneg ? -INT64_MAX : INT64_MAX;
        } else if (MatchCiLit(p, len, pos, "epoch", 5u)) {
            pos += 5u;
            ts_us_out = 0LL;
        } else {
            return false;
        }
        while (pos < len && IsAsciiSpace(p[pos])) ++pos;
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
    if (!ParseDoubleDigit(p, len, pos, mo)) return false;
    if (pos >= len || p[pos++] != sep) return false;
    if (!ParseDoubleDigit(p, len, pos, dd)) return false;
    if (len - pos >= 5u && IsAsciiSpace(p[pos]) && p[pos + 1u] == '(' &&
        (p[pos + 2u] == 'b' || p[pos + 2u] == 'B') && (p[pos + 3u] == 'c' || p[pos + 3u] == 'C') &&
        p[pos + 4u] == ')') {
        if (yearneg || year == 0LL) return false;
        year = -year + 1LL;
        pos += 5u;
    }
    if (pos < len && p[pos] >= '0' && p[pos] <= '9') return false;
    if (!semantics::MakeDateChecked(year, static_cast<int64_t>(mo),
                                                     static_cast<int64_t>(dd), days)) {
        return false;
    }
    int64_t base_us = 0LL;
    if (!semantics::CheckedMulI64(static_cast<int64_t>(days),
                                                   semantics::kMicrosPerDay,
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
    if (!ParseTimeInternal(p + pos, len - pos, tpos, time_us, want_ns, ns_out)) return false;
    if (time_us > semantics::kMicrosPerDay) return false;
    pos += tpos;
    int64_t total_us = 0LL;
    if (!semantics::CheckedAddI64(base_us, time_us, total_us)) return false;
    if (pos < len) {
        if (p[pos] == 'Z') {
            ++pos;
        } else if (p[pos] == '+' || p[pos] == '-') {
            int32_t seconds = 0;
            if (!utc_offset::ParseUtcOffset(p, len, pos, seconds)) return false;
            const int64_t delta = static_cast<int64_t>(seconds) * 1000000LL;
            if (!semantics::CheckedSubI64(total_us, delta, total_us)) return false;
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
            if (tz_len != 0u && !(tz_len == 3u && MatchCiLit(p, len, tz_start, "utc", 3u))) {
                return false;
            }
        } else {
            return false;
        }
        while (pos < len && IsAsciiSpace(p[pos])) ++pos;
        if (pos != len) return false;
    }
    if (total_us >= INT64_MAX || total_us <= -INT64_MAX) return false;
    ts_us_out = total_us;
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool ParseTime(const uint8_t *p, uint32_t len, int64_t &us_out) {
    uint32_t pos = 0u;
    int32_t dummy_ns = 0;
    if (ParseTimeInternal(p, len, pos, us_out, false, dummy_ns)) {
        return us_out <= semantics::kMicrosPerDay;
    }
    int64_t ts_us = 0LL;
    int32_t special = 0;
    if (ParseTimestamp(p, len, false, ts_us, dummy_ns, special)) {
        if (special != 0) return false;
        int64_t rem = ts_us % semantics::kMicrosPerDay;
        if (rem < 0LL) rem += semantics::kMicrosPerDay;
        us_out = rem;
        return true;
    }
    return false;
}

TENZZA_HD TENZZA_FORCEINLINE bool ParseTimestampResolution(const uint8_t *p, uint32_t len, uint8_t res_kind,
                                                 int64_t &out_val) {
    // res_kind: 1=TS_S, 2=TS_MS, 3=TS_NS
    int64_t ts_us = 0LL;
    int32_t ns = 0;
    int32_t special = 0;
    if (!ParseTimestamp(p, len, res_kind == 3u, ts_us, ns, special)) return false;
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
    if (!semantics::CheckedMulI64(ts_us, 1000LL, scaled) ||
        !semantics::CheckedAddI64(scaled, static_cast<int64_t>(ns), scaled)) {
        return false;
    }
    if (scaled >= INT64_MAX || scaled <= -INT64_MAX) return false;
    out_val = scaled;
    return true;
}

} // namespace tenzza::common::text::temporal
