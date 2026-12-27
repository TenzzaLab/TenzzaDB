// SPDX-License-Identifier: Apache-2.0
// The temporal handling and synchronization changes are licensed under LicenseRef-MITNAR-1.0.
// Pure backend-agnostic DuckDB 1.3.0 Gregorian calendar, DATE/TIME/TIMESTAMP/INTERVAL
// arithmetic, DATE_TRUNC, EXTRACT, AGE, MAKE_DATE, MAKE_TIME, and DATE_DIFF helpers.
// Portable across pure C++20 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code.
#pragma once

#include "common/port/gpu_qualifiers.hpp"
#include "tenzza_expr_api.h"

#include <cmath>
#include <cstdint>

namespace tenzza::common::calendar {

inline constexpr int32_t kDateMinYear = -5877641;
inline constexpr int32_t kDateMaxYear = 5881580;
inline constexpr int32_t kDateMinDays = -2147483646; // -INT32_MAX + 1 (DuckDB min finite DATE)
inline constexpr int32_t kDateMaxDays = 2147483646;  //  INT32_MAX - 1 (DuckDB max finite DATE)
inline constexpr int32_t kDatePosInf = INT32_MAX;
inline constexpr int32_t kDateNegInf = -INT32_MAX;

inline constexpr int64_t kTsPosInf = INT64_MAX;
inline constexpr int64_t kTsNegInf = -INT64_MAX;

inline constexpr int64_t kMicrosPerMilli = 1000LL;
inline constexpr int64_t kMicrosPerSec = 1000000LL;
inline constexpr int64_t kMicrosPerMin = 60000000LL;
inline constexpr int64_t kMicrosPerHour = 3600000000LL;
inline constexpr int64_t kMicrosPerDay = 86400000000LL;
inline constexpr int64_t kSecondsPerDay = 86400LL;
inline constexpr int64_t kNanosPerMicro = 1000LL;
inline constexpr int64_t kNanosPerSec = 1000000000LL;

struct CivilDateYMD {
    int64_t year;
    int32_t month;
    int32_t day;
};
using CivilDate = CivilDateYMD;

struct TimestampComponents {
    int64_t year;
    int32_t month;
    int32_t day;
    int32_t hour;
    int32_t minute;
    int32_t second;
    int32_t microsecond;
};

struct IntervalFields {
    int32_t months;
    int32_t days;
    int64_t micros;
};

// ---------------------------------------------------------------------------
// Local Checked Integer & Euclidean Floor Division Helpers
// ---------------------------------------------------------------------------

namespace detail {

TENZZA_HD TENZZA_FORCEINLINE bool CheckedAddI64Cal(int64_t a, int64_t b, int64_t &out) {
    if ((b > 0 && a > (INT64_MAX - b)) || (b < 0 && a < (INT64_MIN - b))) {
        return false;
    }
    out = static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool CheckedMulI64Cal(int64_t a, int64_t b, int64_t &out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if ((a == INT64_MIN && b == -1) || (b == INT64_MIN && a == -1)) {
        return false;
    }
    const bool neg = (a < 0) ^ (b < 0);
    const uint64_t ua =
        (a < 0) ? (static_cast<uint64_t>(-(a + 1)) + 1ULL) : static_cast<uint64_t>(a);
    const uint64_t ub =
        (b < 0) ? (static_cast<uint64_t>(-(b + 1)) + 1ULL) : static_cast<uint64_t>(b);
    const uint64_t limit =
        neg ? (static_cast<uint64_t>(INT64_MAX) + 1ULL) : static_cast<uint64_t>(INT64_MAX);
    if (ua > limit / ub) {
        return false;
    }
    const uint64_t prod = ua * ub;
    out = neg ? static_cast<int64_t>(0ULL - prod) : static_cast<int64_t>(prod);
    return true;
}

} // namespace detail

TENZZA_HD TENZZA_FORCEINLINE int64_t FloorDivI64(int64_t a, int64_t b) {
    int64_t q = a / b;
    if (a < 0LL && (a % b) != 0LL) --q;
    return q;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t FloorModI64(int64_t a, int64_t b) {
    int64_t r = a % b;
    if (r < 0LL) r += b;
    return r;
}

TENZZA_HD TENZZA_FORCEINLINE bool IsDateFinite(int32_t days) {
    return days != kDatePosInf && days != kDateNegInf && days != INT32_MIN;
}

TENZZA_HD TENZZA_FORCEINLINE bool IsDatePosInf(int32_t days) { return days == kDatePosInf; }

TENZZA_HD TENZZA_FORCEINLINE bool IsDateNegInf(int32_t days) {
    return days == kDateNegInf || days == INT32_MIN;
}

TENZZA_HD TENZZA_FORCEINLINE bool IsTimestampFinite(int64_t ts_us) {
    return ts_us != kTsPosInf && ts_us != kTsNegInf && ts_us != INT64_MIN;
}

TENZZA_HD TENZZA_FORCEINLINE bool IsTimestampPosInf(int64_t ts_us) { return ts_us == kTsPosInf; }

TENZZA_HD TENZZA_FORCEINLINE bool IsTimestampNegInf(int64_t ts_us) {
    return ts_us == kTsNegInf || ts_us == INT64_MIN;
}

// ---------------------------------------------------------------------------
// Proleptic Gregorian Calendar (Howard Hinnant Exact Signed Civil <-> Days)
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE bool IsLeapYearGregorian(int64_t y) {
    return (((y % 4LL) == 0LL) && ((y % 100LL) != 0LL)) || ((y % 400LL) == 0LL);
}

TENZZA_HD TENZZA_FORCEINLINE int32_t DaysInMonthGregorian(int64_t y, int32_t m) {
    switch (m) {
    case 1:
    case 3:
    case 5:
    case 7:
    case 8:
    case 10:
    case 12:
        return 31;
    case 4:
    case 6:
    case 9:
    case 11:
        return 30;
    case 2:
        return IsLeapYearGregorian(y) ? 29 : 28;
    default:
        return 0;
    }
}

TENZZA_HD TENZZA_FORCEINLINE int32_t DaysInYearGregorian(int64_t y) {
    return IsLeapYearGregorian(y) ? 366 : 365;
}

TENZZA_HD TENZZA_FORCEINLINE CivilDateYMD CivilFromDays(int64_t days) {
    const int64_t z = days + 719468LL;
    const int64_t era = (z >= 0LL ? z : z - 146096LL) / 146097LL;
    const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
    const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    const uint64_t d = doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL;
    const uint64_t m = mp < 10ULL ? (mp + 3ULL) : (mp - 9ULL);
    return CivilDateYMD{y + (m <= 2ULL ? 1LL : 0LL), static_cast<int32_t>(m),
                        static_cast<int32_t>(d)};
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DaysFromCivil(int64_t y, int32_t m, int32_t d) {
    y -= (m <= 2) ? 1LL : 0LL;
    const int64_t era = (y >= 0LL ? y : y - 399LL) / 400LL;
    const uint64_t yoe = static_cast<uint64_t>(y - era * 400LL);
    const uint64_t mp = static_cast<uint64_t>(m > 2 ? (m - 3) : (m + 9));
    const uint64_t doy = (153ULL * mp + 2ULL) / 5ULL + static_cast<uint64_t>(d) - 1ULL;
    const uint64_t doe = yoe * 365ULL + yoe / 4ULL - yoe / 100ULL + doy;
    return era * 146097LL + static_cast<int64_t>(doe) - 719468LL;
}

TENZZA_HD TENZZA_FORCEINLINE TimestampComponents TimestampToComponents(int64_t ts_us) {
    const int64_t days = FloorDivI64(ts_us, kMicrosPerDay);
    int64_t rem = ts_us - days * kMicrosPerDay;
    const CivilDateYMD c = CivilFromDays(days);
    const int32_t h = static_cast<int32_t>(rem / kMicrosPerHour);
    rem %= kMicrosPerHour;
    const int32_t mi = static_cast<int32_t>(rem / kMicrosPerMin);
    rem %= kMicrosPerMin;
    const int32_t s = static_cast<int32_t>(rem / kMicrosPerSec);
    const int32_t us = static_cast<int32_t>(rem % kMicrosPerSec);
    return TimestampComponents{c.year, c.month, c.day, h, mi, s, us};
}

// ---------------------------------------------------------------------------
// Calendar Field Extractors & ISO Week Helpers (DuckDB 1.3.0 Parity)
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtractYearFromDateDays(int32_t days) {
    return CivilFromDays(static_cast<int64_t>(days)).year;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtractYearFromTimestampMicros(int64_t micros) {
    const int64_t days = FloorDivI64(micros, kMicrosPerDay);
    return CivilFromDays(days).year;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DayOfWeekSun0(int64_t days) {
    return FloorModI64(days + 4LL, 7LL); // 1970-01-01 was Thursday (4)
}

TENZZA_HD TENZZA_FORCEINLINE int64_t IsoDayOfWeekMon1(int64_t days) {
    return FloorModI64(days + 3LL, 7LL) + 1LL; // Monday=1 .. Sunday=7
}

TENZZA_HD TENZZA_FORCEINLINE int64_t MondayOfWeekDays(int64_t days) {
    return days - FloorModI64(days + 3LL, 7LL);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DayOfYear(int64_t days) {
    const CivilDateYMD c = CivilFromDays(days);
    return days - DaysFromCivil(c.year, 1, 1) + 1LL;
}

TENZZA_HD TENZZA_FORCEINLINE int32_t QuarterOfMonth(int32_t month) {
    return (month - 1) / 3 + 1;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t IsoWeekYear(int64_t days) {
    const int64_t thursday = MondayOfWeekDays(days) + 3LL;
    return CivilFromDays(thursday).year;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t IsoWeekNumber(int64_t days) {
    const int64_t thursday = MondayOfWeekDays(days) + 3LL;
    const int64_t iso_year = CivilFromDays(thursday).year;
    return (thursday - DaysFromCivil(iso_year, 1, 1)) / 7LL + 1LL;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t YearWeek(int64_t days) {
    const int64_t thursday = MondayOfWeekDays(days) + 3LL;
    const int64_t iso_year = CivilFromDays(thursday).year;
    const int64_t iso_week = (thursday - DaysFromCivil(iso_year, 1, 1)) / 7LL + 1LL;
    return iso_year * 100LL + iso_week;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t CenturyOfYear(int64_t year) {
    return (year > 0LL) ? ((year - 1LL) / 100LL + 1LL) : ((year / 100LL) - 1LL);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t MillenniumOfYear(int64_t year) {
    return (year > 0LL) ? ((year - 1LL) / 1000LL + 1LL) : ((year / 1000LL) - 1LL);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DecadeOfYear(int64_t year) { return year / 10LL; }

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtractMinuteFromTimestampMicros(int64_t micros) {
    const int64_t rem = FloorModI64(micros, kMicrosPerHour);
    return rem / kMicrosPerMin;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtractSecondFromTimestampMicros(int64_t micros) {
    return FloorModI64(micros, kMicrosPerMin) / kMicrosPerSec;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtractHourFromTimestampMicros(int64_t micros) {
    return FloorModI64(micros, kMicrosPerDay) / kMicrosPerHour;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtractMillisecondFromTimestampMicros(int64_t micros) {
    return FloorModI64(micros, kMicrosPerMin) / kMicrosPerMilli;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtractMicrosecondFromTimestampMicros(int64_t micros) {
    return FloorModI64(micros, kMicrosPerMin);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t ExtractLocalTimestampPart(int64_t local_us, int32_t part) {
    const int64_t days = FloorDivI64(local_us, kMicrosPerDay);
    const int64_t seconds = FloorModI64(local_us, kMicrosPerDay) / kMicrosPerSec;
    const CivilDateYMD date = CivilFromDays(days);
    switch (part) {
    case TENZZA_TZ_PART_SECOND:
        return seconds % 60LL;
    case TENZZA_TZ_PART_MINUTE:
        return (seconds / 60LL) % 60LL;
    case TENZZA_TZ_PART_HOUR:
        return seconds / 3600LL;
    case TENZZA_TZ_PART_DAY:
        return static_cast<int64_t>(date.day);
    case TENZZA_TZ_PART_WEEK:
        return IsoWeekNumber(days);
    case TENZZA_TZ_PART_MONTH:
        return static_cast<int64_t>(date.month);
    case TENZZA_TZ_PART_QUARTER:
        return static_cast<int64_t>(QuarterOfMonth(date.month));
    case TENZZA_TZ_PART_YEAR:
        return date.year;
    case TENZZA_TZ_PART_DOW:
        return DayOfWeekSun0(days);
    default:
        return days - DaysFromCivil(date.year, 1, 1) + 1LL;
    }
}

// ---------------------------------------------------------------------------
// DATE_TRUNC Helpers (Preserving DuckDB +/-infinity Sentinels)
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncStepMicros(int64_t micros, int64_t step) {
    if (micros == kTsPosInf || micros <= kTsNegInf) {
        return micros;
    }
    return FloorDivI64(micros, step) * step;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncSecondMicros(int64_t micros) {
    return DateTruncStepMicros(micros, kMicrosPerSec);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncMinuteMicros(int64_t micros) {
    return DateTruncStepMicros(micros, kMicrosPerMin);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncHourMicros(int64_t micros) {
    return DateTruncStepMicros(micros, kMicrosPerHour);
}

TENZZA_HD TENZZA_FORCEINLINE int32_t DateTruncDayDays(int64_t micros) {
    if (micros == kTsPosInf) return kDatePosInf;
    if (micros == kTsNegInf) return kDateNegInf;
    if (micros == INT64_MIN) return INT32_MIN;
    return static_cast<int32_t>(FloorDivI64(micros, kMicrosPerDay));
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncDayMicros(int64_t micros) {
    return DateTruncStepMicros(micros, kMicrosPerDay);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncWeekDays(int64_t days) {
    return MondayOfWeekDays(days);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncMonthDays(int64_t days) {
    const CivilDateYMD c = CivilFromDays(days);
    return DaysFromCivil(c.year, c.month, 1);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncQuarterDays(int64_t days) {
    const CivilDateYMD c = CivilFromDays(days);
    return DaysFromCivil(c.year, ((c.month - 1) / 3) * 3 + 1, 1);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateTruncYearDays(int64_t days) {
    const CivilDateYMD c = CivilFromDays(days);
    return DaysFromCivil(c.year, 1, 1);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t TruncateLocalTimestampPart(int64_t local_us, int32_t part) {
    if (part <= TENZZA_TZ_PART_HOUR) {
        const int64_t unit =
            kMicrosPerSec *
            (part == TENZZA_TZ_PART_SECOND ? 1LL : (part == TENZZA_TZ_PART_MINUTE ? 60LL : 3600LL));
        return local_us - FloorModI64(local_us, unit);
    }
    const int64_t days = FloorDivI64(local_us, kMicrosPerDay);
    if (part == TENZZA_TZ_PART_DAY) return days * kMicrosPerDay;
    if (part == TENZZA_TZ_PART_WEEK) return MondayOfWeekDays(days) * kMicrosPerDay;
    const CivilDateYMD date = CivilFromDays(days);
    const int32_t month = (part == TENZZA_TZ_PART_MONTH)
                              ? date.month
                              : ((part == TENZZA_TZ_PART_QUARTER) ? ((date.month - 1) / 3 * 3 + 1) : 1);
    return DaysFromCivil(date.year, month, 1) * kMicrosPerDay;
}

// ---------------------------------------------------------------------------
// Checked Construction, EPOCH_MS, ADD_MONTHS, LAST_DAY, DATE_DIFF, AGE, INTERVAL
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE bool MakeDateChecked(int64_t year, int64_t month, int64_t day,
                                                  int32_t &days_out) {
    if (year < static_cast<int64_t>(kDateMinYear) || year > static_cast<int64_t>(kDateMaxYear)) {
        days_out = 0;
        return false;
    }
    if (month < 1LL || month > 12LL) {
        days_out = 0;
        return false;
    }
    const int32_t m = static_cast<int32_t>(month);
    const int32_t max_d = DaysInMonthGregorian(year, m);
    if (day < 1LL || day > static_cast<int64_t>(max_d)) {
        days_out = 0;
        return false;
    }
    const int64_t days = DaysFromCivil(year, m, static_cast<int32_t>(day));
    if (days < static_cast<int64_t>(kDateMinDays) || days > static_cast<int64_t>(kDateMaxDays)) {
        days_out = 0;
        return false;
    }
    days_out = static_cast<int32_t>(days);
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool EpochMsChecked(int64_t ms, int64_t &micros_out) {
    constexpr int64_t kMaxFiniteMs = INT64_MAX / 1000LL; // 9223372036854775
    constexpr int64_t kMinFiniteMs = -kMaxFiniteMs;      // -9223372036854775
    if (ms < kMinFiniteMs || ms > kMaxFiniteMs) {
        micros_out = 0LL;
        return false;
    }
    micros_out = ms * 1000LL;
    return true;
}

// Values correspond to the temporal error categories consumed by the scalar
// bridge. Keep the exception category even when a caller only needs validity.
enum class TemporalStatus : uint8_t { Ok = 0, Range = 2, InvalidInput = 3, Conversion = 7 };

namespace detail {
TENZZA_HD TENZZA_FORCEINLINE bool FitsInt32(int64_t v) {
    return v >= INT32_MIN && v <= INT32_MAX;
}

TENZZA_HD TENZZA_FORCEINLINE double NearestSecond(double v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return nearbyint(v);
#else
    return std::nearbyint(v);
#endif
}
TENZZA_HD TENZZA_FORCEINLINE int64_t RoundFraction(double v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return llround(v);
#else
    return std::llround(v);
#endif
}
} // namespace detail

TENZZA_HD TENZZA_FORCEINLINE TemporalStatus MakeTimeStatus(
    int64_t hour, int64_t minute, double second, int64_t &time_us_out) {
    const double rounded = detail::NearestSecond(second);
    if (!detail::FitsInt32(hour) || !detail::FitsInt32(minute) ||
        !(rounded >= INT32_MIN && rounded <= INT32_MAX)) return TemporalStatus::InvalidInput;
    // DuckDB truncates seconds in [0,60], otherwise uses a checked integer cast.
    const int64_t sec = static_cast<int64_t>((second < 0.0 || second > 60.0) ? rounded : second);
    const int64_t us = detail::RoundFraction((second - static_cast<double>(sec)) * 1000000.0);
    if (hour < 0 || hour > 24 || minute < 0 || minute >= 60 || sec < 0 || sec > 60 ||
        us < 0 || us > kMicrosPerSec || (hour == 24 && (minute || sec || us)))
        return TemporalStatus::Conversion;
    time_us_out = hour * kMicrosPerHour + minute * kMicrosPerMin + sec * kMicrosPerSec + us;
    return TemporalStatus::Ok;
}

TENZZA_HD TENZZA_FORCEINLINE bool MakeTimeChecked(int64_t hour, int64_t minute, double second,
                                                  int64_t &time_us_out) {
    return MakeTimeStatus(hour, minute, second, time_us_out) == TemporalStatus::Ok;
}

TENZZA_HD TENZZA_FORCEINLINE TemporalStatus MakeTimestampNsStatus(int64_t ns) {
    return ns == kTsPosInf || ns == kTsNegInf ? TemporalStatus::Conversion : TemporalStatus::Ok;
}

// ICU sets calendar fields leniently. Normalize the month before converting
// the first of the month, then let day and time carry across civil boundaries.
TENZZA_HD TENZZA_FORCEINLINE TemporalStatus MakeTimestampTzStatus(
    int64_t year, int64_t month, int64_t day, int64_t hour, int64_t minute,
    double seconds, int32_t offset_minutes, int64_t &utc_us) {
    if (month == INT64_MIN) return TemporalStatus::Range;
    if (year < 0) ++year;
    --month;
    const double sec = detail::NearestSecond(seconds);
    if (!detail::FitsInt32(year) || !detail::FitsInt32(month) || !detail::FitsInt32(day) ||
        !detail::FitsInt32(hour) || !detail::FitsInt32(minute) ||
        !(sec >= INT32_MIN && sec <= INT32_MAX)) return TemporalStatus::InvalidInput;
    const int64_t years = FloorDivI64(month, 12LL);
    if (!detail::FitsInt32(year + years)) return TemporalStatus::Conversion;
    const auto mo = static_cast<int32_t>(month - years * 12LL + 1LL);
    const int64_t days = DaysFromCivil(year + years, mo, 1) + day - 1LL;
    const double fraction_ms = (seconds - sec) * 1000.0;
    const int64_t ms = static_cast<int64_t>(fraction_ms);
    const int64_t us = detail::RoundFraction((fraction_ms - static_cast<double>(ms)) * 1000.0);
    // Validated 32-bit fields bound this term to fewer than 8e15 milliseconds.
    const int64_t time_ms = hour * 3600000LL + (minute - offset_minutes) * 60000LL +
                            static_cast<int64_t>(sec) * 1000LL + ms;
    int64_t midnight, millis;
    if (!detail::CheckedMulI64Cal(days, 86400000LL, midnight) ||
        !detail::CheckedAddI64Cal(midnight, time_ms, millis) ||
        millis < INT64_MIN / 1000LL || millis > INT64_MAX / 1000LL) return TemporalStatus::Conversion;
    // ICU stores milliseconds in binary64. Restore the sub-millisecond part
    // only after matching this rounding and checking the full date floor.
    const double udate = static_cast<double>(millis);
    int64_t base;
    if (!detail::CheckedMulI64Cal(static_cast<int64_t>(udate), 1000LL, base) ||
        !detail::CheckedAddI64Cal(base, us, utc_us) ||
        utc_us < (INT64_MIN / kMicrosPerDay) * kMicrosPerDay) return TemporalStatus::Conversion;
    return TemporalStatus::Ok;
}

TENZZA_HD TENZZA_FORCEINLINE bool AddMonthsClampDate(int32_t date_days, int64_t months,
                                                     int32_t &out_days) {
    if (!IsDateFinite(date_days)) {
        out_days = date_days;
        return true;
    }
    const CivilDateYMD c = CivilFromDays(static_cast<int64_t>(date_days));
    int64_t total_m = 0LL;
    if (!detail::CheckedAddI64Cal(static_cast<int64_t>(c.month - 1), months, total_m)) {
        out_days = 0;
        return false;
    }
    const int64_t year_delta = FloorDivI64(total_m, 12LL);
    const int32_t new_month = static_cast<int32_t>(FloorModI64(total_m, 12LL)) + 1;
    int64_t new_year = 0LL;
    if (!detail::CheckedAddI64Cal(c.year, year_delta, new_year)) {
        out_days = 0;
        return false;
    }
    if (new_year < static_cast<int64_t>(kDateMinYear) ||
        new_year > static_cast<int64_t>(kDateMaxYear)) {
        out_days = 0;
        return false;
    }
    const int32_t max_d = DaysInMonthGregorian(new_year, new_month);
    const int32_t new_day = (c.day > max_d) ? max_d : c.day;
    const int64_t new_days = DaysFromCivil(new_year, new_month, new_day);
    if (new_days < static_cast<int64_t>(kDateMinDays) ||
        new_days > static_cast<int64_t>(kDateMaxDays)) {
        out_days = 0;
        return false;
    }
    out_days = static_cast<int32_t>(new_days);
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool AddMonthsClampTimestamp(int64_t ts_micros, int64_t months,
                                                          int64_t &out_micros) {
    if (!IsTimestampFinite(ts_micros)) {
        out_micros = ts_micros;
        return true;
    }
    const int64_t days = FloorDivI64(ts_micros, kMicrosPerDay);
    const int64_t tod = ts_micros - days * kMicrosPerDay;
    int32_t new_days = 0;
    if (!AddMonthsClampDate(static_cast<int32_t>(days), months, new_days)) {
        out_micros = 0LL;
        return false;
    }
    int64_t base_us = 0LL;
    int64_t total_us = 0LL;
    if (!detail::CheckedMulI64Cal(static_cast<int64_t>(new_days), kMicrosPerDay, base_us) ||
        !detail::CheckedAddI64Cal(base_us, tod, total_us) || total_us >= kTsPosInf ||
        total_us <= kTsNegInf) {
        out_micros = 0LL;
        return false;
    }
    out_micros = total_us;
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE bool AddMonthsClampDateToTimestamp(int32_t date_days, int64_t months,
                                                                int64_t &out_micros) {
    if (IsDatePosInf(date_days)) {
        out_micros = kTsPosInf;
        return true;
    }
    if (IsDateNegInf(date_days)) {
        out_micros = kTsNegInf;
        return true;
    }
    int32_t new_days = 0;
    if (!AddMonthsClampDate(date_days, months, new_days)) {
        out_micros = 0LL;
        return false;
    }
    int64_t total_us = 0LL;
    if (!detail::CheckedMulI64Cal(static_cast<int64_t>(new_days), kMicrosPerDay, total_us) ||
        total_us >= kTsPosInf || total_us <= kTsNegInf) {
        out_micros = 0LL;
        return false;
    }
    out_micros = total_us;
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE int32_t LastDayOfMonthDate(int32_t date_days) {
    if (!IsDateFinite(date_days)) return date_days;
    const CivilDateYMD c = CivilFromDays(static_cast<int64_t>(date_days));
    const int32_t last_d = DaysInMonthGregorian(c.year, c.month);
    return static_cast<int32_t>(DaysFromCivil(c.year, c.month, last_d));
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateDiffYears(int64_t start_days, int64_t end_days) {
    return CivilFromDays(end_days).year - CivilFromDays(start_days).year;
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateDiffQuarters(int64_t start_days, int64_t end_days) {
    const CivilDateYMD s = CivilFromDays(start_days);
    const CivilDateYMD e = CivilFromDays(end_days);
    return (e.year - s.year) * 4LL +
           static_cast<int64_t>(QuarterOfMonth(e.month) - QuarterOfMonth(s.month));
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateDiffMonths(int64_t start_days, int64_t end_days) {
    const CivilDateYMD s = CivilFromDays(start_days);
    const CivilDateYMD e = CivilFromDays(end_days);
    return (e.year - s.year) * 12LL + static_cast<int64_t>(e.month - s.month);
}

TENZZA_HD TENZZA_FORCEINLINE int64_t DateDiffWeeks(int64_t start_days, int64_t end_days) {
    return (MondayOfWeekDays(end_days) - MondayOfWeekDays(start_days)) / 7LL;
}

// Mirrors DuckDB dtime_tz_t::sort_key().
TENZZA_HD TENZZA_FORCEINLINE uint64_t TimeTzSortKey(uint64_t bits) {
    return bits + (((bits & 0xFFFFFFULL) * 1000000ULL) << 24u);
}

TENZZA_HD TENZZA_FORCEINLINE void PackIntervalToWords(int32_t months, int32_t days, int64_t micros,
                                                      uint64_t &lo_out, int64_t &hi_out) {
    const int64_t biased_days = static_cast<int64_t>(days) + 2147483648LL;
    lo_out = static_cast<uint64_t>(micros) ^ (1ULL << 63u);
    hi_out = static_cast<int64_t>(months) * 4294967296LL + biased_days;
}

TENZZA_HD TENZZA_FORCEINLINE void UnpackIntervalFromWords(uint64_t lo, int64_t hi,
                                                          int64_t &months_out, int64_t &days_out,
                                                          int64_t &micros_out) {
    const int64_t upper = static_cast<int64_t>(static_cast<uint64_t>(hi) >> 32u);
    months_out = hi < 0 ? (upper - 4294967296LL) : upper;
    days_out = static_cast<int64_t>(static_cast<uint32_t>(hi)) - 2147483648LL;
    micros_out = lo >= (1ULL << 63u) ? static_cast<int64_t>(lo - (1ULL << 63u))
                                     : INT64_MIN + static_cast<int64_t>(lo);
}

// Exact DuckDB Interval::GetAge(ts1, ts2).
TENZZA_HD TENZZA_FORCEINLINE bool ComputeAgeInterval(int64_t ts1_us, int64_t ts2_us,
                                                     IntervalFields &out) {
    if (!IsTimestampFinite(ts1_us) || !IsTimestampFinite(ts2_us)) return false;
    const TimestampComponents c1 = TimestampToComponents(ts1_us);
    const TimestampComponents c2 = TimestampToComponents(ts2_us);
    const bool is_neg = (ts1_us < ts2_us);
    int64_t yd = c1.year - c2.year;
    int32_t mod = c1.month - c2.month;
    int32_t dd = c1.day - c2.day;
    int32_t hd = c1.hour - c2.hour;
    int32_t mid = c1.minute - c2.minute;
    int32_t sd = c1.second - c2.second;
    int32_t ud = c1.microsecond - c2.microsecond;
    if (is_neg) {
        yd = -yd;
        mod = -mod;
        dd = -dd;
        hd = -hd;
        mid = -mid;
        sd = -sd;
        ud = -ud;
    }
    while (ud < 0) { ud += 1000000; --sd; }
    while (sd < 0) { sd += 60; --mid; }
    while (mid < 0) { mid += 60; --hd; }
    while (hd < 0) { hd += 24; --dd; }
    while (dd < 0) {
        dd += is_neg ? DaysInMonthGregorian(c1.year, c1.month)
                     : DaysInMonthGregorian(c2.year, c2.month);
        --mod;
    }
    while (mod < 0) { mod += 12; --yd; }
    if (is_neg) {
        yd = -yd;
        mod = -mod;
        dd = -dd;
        hd = -hd;
        mid = -mid;
        sd = -sd;
        ud = -ud;
    }
    out.months = static_cast<int32_t>(yd * 12LL + static_cast<int64_t>(mod));
    out.days = dd;
    out.micros = static_cast<int64_t>(hd) * kMicrosPerHour +
                 static_cast<int64_t>(mid) * kMicrosPerMin +
                 static_cast<int64_t>(sd) * kMicrosPerSec + static_cast<int64_t>(ud);
    return true;
}

} // namespace tenzza::common::calendar
