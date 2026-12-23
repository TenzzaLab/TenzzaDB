#pragma once

#include "runtime/gpu_compat.hpp"
#include "expr/expr_bytecode_vm.hpp"
#include "expr/tzdb_zone_table.hpp"
#include "tenzza_expr_api.h"

namespace tenzza::expr::tzdb {

constexpr int64_t kSecondUs = 1000000;
constexpr int64_t kDayUs = 86400 * kSecondUs;

struct PosixDateRule {
    uint8_t kind = 0;     // 0 = none, 1 = Mm.w.d, 2 = Jn (1..365 no Feb29), 3 = n (0..365 with Feb29)
    uint8_t month = 0;    // 1..12
    uint8_t week = 0;     // 1..5 (5 = last)
    uint8_t dow = 0;      // 0..6 (0 = Sunday)
    int16_t julian = 0;   // day number for Jn / n
    int32_t time_sec = 7200; // wall-clock transition time in seconds (TZif v3 allows [-167h, +167h])
};

struct PosixTz {
    uint8_t valid = 0;
    uint8_t has_dst = 0;
    int32_t std_offset = 0; // seconds east of UTC
    int32_t dst_offset = 0; // seconds east of UTC
    PosixDateRule start{};  // std -> dst
    PosixDateRule end{};    // dst -> std
};

TENZZA_SEM_HD inline bool IsLeapYearProleptic(int64_t year) {
    return FloorModI64(year, 4) == 0 &&
           (FloorModI64(year, 100) != 0 || FloorModI64(year, 400) == 0);
}

TENZZA_SEM_HD inline int64_t PosixRuleDay(int64_t year, const PosixDateRule &rule) {
    if (rule.kind == 1u) {
        const int64_t first = DaysFromCivil(year, static_cast<int32_t>(rule.month), 1);
        const int64_t first_dow = FloorModI64(first + 4, 7); // 1970-01-01 was Thursday (4)
        const int64_t delta = FloorModI64(static_cast<int64_t>(rule.dow) - first_dow, 7);
        int64_t day = first + delta + static_cast<int64_t>(rule.week - 1u) * 7;
        if (rule.week == 5u) {
            const int64_t next_month = (rule.month == 12u)
                                           ? DaysFromCivil(year + 1, 1, 1)
                                           : DaysFromCivil(year, static_cast<int32_t>(rule.month) + 1, 1);
            if (day >= next_month) day -= 7;
        }
        return day;
    }
    const int64_t jan1 = DaysFromCivil(year, 1, 1);
    if (rule.kind == 2u) {
        return jan1 + static_cast<int64_t>(rule.julian - 1) +
               ((IsLeapYearProleptic(year) && rule.julian >= 60) ? 1 : 0);
    }
    return jan1 + static_cast<int64_t>(rule.julian);
}

struct ZoneView {
    const Transition *entries;
    uint32_t count;
    int32_t initial;
    PosixTz posix;
    uint8_t proleptic; // 1 = valid across all finite years (dynamic TZif / fixed / UTC)

    template<bool Local>
    TENZZA_SEM_HD int32_t PosixOffsetSec(int64_t seconds, int64_t floor_utc,
                                         int64_t floor_boundary, int32_t floor_offset) const {
        if (!posix.valid) return floor_offset;
        if (!posix.has_dst) return posix.std_offset;
        const int64_t approx_year = CivilFromDays(FloorDivI64(seconds, 86400)).year;
        int64_t best_boundary = floor_boundary;
        int32_t best_offset = floor_offset;
        bool has_best = (floor_utc > INT64_MIN);
        for (int64_t y = approx_year - 1; y <= approx_year + 1; ++y) {
            const int64_t start_utc =
                PosixRuleDay(y, posix.start) * 86400 + static_cast<int64_t>(posix.start.time_sec) -
                static_cast<int64_t>(posix.std_offset);
            if (start_utc > floor_utc) {
                const int64_t b = start_utc + (Local ? static_cast<int64_t>(posix.dst_offset) : 0);
                if (seconds >= b && (!has_best || b >= best_boundary)) {
                    best_boundary = b;
                    best_offset = posix.dst_offset;
                    has_best = true;
                }
            }
            const int64_t end_utc =
                PosixRuleDay(y, posix.end) * 86400 + static_cast<int64_t>(posix.end.time_sec) -
                static_cast<int64_t>(posix.dst_offset);
            if (end_utc > floor_utc) {
                const int64_t b = end_utc + (Local ? static_cast<int64_t>(posix.std_offset) : 0);
                if (seconds >= b && (!has_best || b >= best_boundary)) {
                    best_boundary = b;
                    best_offset = posix.std_offset;
                    has_best = true;
                }
            }
        }
        return has_best ? best_offset : posix.std_offset;
    }

    template<bool Local>
    TENZZA_SEM_HD int64_t OffsetUs(int64_t micros) const {
        const int64_t seconds = FloorDivI64(micros, kSecondUs);
        if (!count) {
            if (posix.valid && posix.has_dst) {
                return static_cast<int64_t>(PosixOffsetSec<Local>(seconds, INT64_MIN, INT64_MIN,
                                                                  initial)) *
                       kSecondUs;
            }
            return static_cast<int64_t>(initial) * kSecondUs;
        }
        const Transition first = entries[0];
        const int64_t first_boundary = first.utc + (Local ? static_cast<int64_t>(first.offset) : 0);
        if (seconds < first_boundary) {
            return static_cast<int64_t>(initial) * kSecondUs;
        }
        const Transition last = entries[count - 1u];
        const int64_t last_boundary = last.utc + (Local ? static_cast<int64_t>(last.offset) : 0);
        if (seconds >= last_boundary) {
            return static_cast<int64_t>(
                       PosixOffsetSec<Local>(seconds, last.utc, last_boundary, last.offset)) *
                   kSecondUs;
        }
        uint32_t lo = 0u;
        uint32_t hi = count;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + (hi - lo) / 2u;
            const Transition entry = entries[mid];
            const int64_t boundary = entry.utc + (Local ? static_cast<int64_t>(entry.offset) : 0);
            if (seconds >= boundary) lo = mid;
            else hi = mid;
        }
        return static_cast<int64_t>(entries[lo].offset) * kSecondUs;
    }

    TENZZA_SEM_HD bool ContainsUtc(int64_t micros) const {
        if (proleptic != 0u || !count || posix.valid != 0u) return true;
        return micros < kEnd * kSecondUs;
    }
};

TENZZA_SEM_HD inline int64_t Monday(int64_t days) {
    return days - FloorModI64(days + 3, 7);
}

TENZZA_SEM_HD inline int64_t ExtractLocal(int64_t local, int32_t part) {
    const int64_t days = FloorDivI64(local, kDayUs);
    const int64_t seconds = FloorModI64(local, kDayUs) / kSecondUs;
    const CivilDate date = CivilFromDays(days);
    switch (part) {
    case TENZZA_TZ_PART_SECOND: return seconds % 60;
    case TENZZA_TZ_PART_MINUTE: return seconds / 60 % 60;
    case TENZZA_TZ_PART_HOUR: return seconds / 3600;
    case TENZZA_TZ_PART_DAY: return date.day;
    case TENZZA_TZ_PART_WEEK: {
        const int64_t thursday = Monday(days) + 3;
        const int64_t year = CivilFromDays(thursday).year;
        return (thursday - DaysFromCivil(year, 1, 1)) / 7 + 1;
    }
    case TENZZA_TZ_PART_MONTH: return date.month;
    case TENZZA_TZ_PART_QUARTER: return (date.month - 1) / 3 + 1;
    case TENZZA_TZ_PART_YEAR: return date.year;
    case TENZZA_TZ_PART_DOW: return FloorModI64(days + 4, 7);
    default: return days - DaysFromCivil(date.year, 1, 1) + 1;
    }
}

TENZZA_SEM_HD inline int64_t TruncateLocal(int64_t local, int32_t part) {
    if (part <= TENZZA_TZ_PART_HOUR) {
        const int64_t unit = kSecondUs * (part == TENZZA_TZ_PART_SECOND ? 1 :
                                         part == TENZZA_TZ_PART_MINUTE ? 60 : 3600);
        return local - FloorModI64(local, unit);
    }
    const int64_t days = FloorDivI64(local, kDayUs);
    if (part == TENZZA_TZ_PART_DAY) return days * kDayUs;
    if (part == TENZZA_TZ_PART_WEEK) return Monday(days) * kDayUs;
    const CivilDate date = CivilFromDays(days);
    const int32_t month = part == TENZZA_TZ_PART_MONTH ? date.month :
                          part == TENZZA_TZ_PART_QUARTER ? (date.month - 1) / 3 * 3 + 1 : 1;
    return DaysFromCivil(date.year, month, 1) * kDayUs;
}

TENZZA_SEM_HD inline bool Evaluate(ZoneView zone, int32_t op, int32_t part,
                                   int64_t input, int64_t &result) {
    constexpr int64_t kTsPosInf = INT64_MAX;
    constexpr int64_t kTsNegInf = -INT64_MAX;
    if (input == kTsPosInf || input == kTsNegInf) {
        if (op == TENZZA_TZ_TO_LOCAL_TS || op == TENZZA_TZ_FROM_LOCAL_TS ||
            op == TENZZA_TZ_DATE_TRUNC || op == TENZZA_TZ_STRFTIME) {
            result = input;
            return true;
        }
        return false; // EXTRACT on +/-infinity yields SQL NULL via caller fallback
    }
    const int64_t min_safe = (op == TENZZA_TZ_TO_LOCAL_TS || op == TENZZA_TZ_FROM_LOCAL_TS)
                                 ? (INT64_MIN + 2 * kDayUs)
                                 : (INT64_MIN + 370 * kDayUs);
    if (input < min_safe || input > INT64_MAX - 2 * kDayUs) return false;
    if (op == TENZZA_TZ_FROM_LOCAL_TS) {
        result = input - zone.OffsetUs<true>(input);
        return zone.ContainsUtc(result);
    }
    if (!zone.ContainsUtc(input)) return false;
    const int64_t local = input + zone.OffsetUs<false>(input);
    if (op == TENZZA_TZ_EXTRACT) {
        result = ExtractLocal(local, part);
    } else if (op == TENZZA_TZ_DATE_TRUNC) {
        if (part <= TENZZA_TZ_PART_MINUTE) {
            const int64_t unit = kSecondUs * (part == TENZZA_TZ_PART_SECOND ? 1 : 60);
            result = input - FloorModI64(local, unit);
            return zone.ContainsUtc(result);
        }
        const int64_t truncated = TruncateLocal(local, part);
        result = truncated - zone.OffsetUs<true>(truncated);
        return zone.ContainsUtc(result);
    } else {
        result = local;
    }
    return true;
}

}
