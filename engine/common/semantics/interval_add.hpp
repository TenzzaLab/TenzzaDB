// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Non-zoned DATE/TIMESTAMP arithmetic in DuckDB 1.3.0. Month clamping and
// day displacement occur in DATE space before rebuilding a TIMESTAMP.
#pragma once

#include "common/semantics/datetime_calendar.hpp"
#include "common/semantics/interval_micros.hpp"

namespace tenzza::common::calendar {

// Unit zero consumes a packed interval. A nonzero unit fuses its constructor.
inline constexpr uint32_t kTempOpCalendarAdd = 12u;

inline bool IsCalendarAddSignature(int32_t base, int32_t arg, int32_t unit, bool date) {
    if (base != (date ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64)) return false;
    if (unit == 0) return arg == TENZZA_DTYPE_I128;
    return unit >= 1 && unit <= 13 &&
           (arg == TENZZA_DTYPE_I32 || arg == TENZZA_DTYPE_I64 ||
            ((unit == 8 || unit == 9) && arg == TENZZA_DTYPE_F64));
}

TENZZA_HD inline TemporalStatus MakeIntervalUnit(int32_t unit, int64_t n, IntervalFields &iv) {
    // DuckDB casts a calendar count to INTEGER before multiplying it.
    // A failed cast and a product that overflows are distinct errors.
    const bool calendar_unit = unit <= 5 || unit >= 11;
    if (calendar_unit && !detail::FitsInt32(n)) return TemporalStatus::InvalidInput;
    const int64_t scale = unit == 1 ? 12 : unit == 3 ? 3 : unit == 4 ? 7 :
                          unit == 6 ? kMicrosPerHour : unit == 7 ? kMicrosPerMin :
                          unit == 8 ? kMicrosPerSec : unit == 9 ? kMicrosPerMilli :
                          unit == 11 ? 120 : unit == 12 ? 1200 : unit == 13 ? 12000 : 1;
    int64_t value;
    if (!detail::CheckedMulI64Cal(n, scale, value) || (calendar_unit && !detail::FitsInt32(value)))
        return TemporalStatus::Range;
    iv.months = unit <= 3 || unit >= 11 ? static_cast<int32_t>(value) : 0;
    iv.days = unit == 4 || unit == 5 ? static_cast<int32_t>(value) : 0;
    iv.micros = calendar_unit ? 0 : value;
    return TemporalStatus::Ok;
}

TENZZA_HD inline TemporalStatus MakeIntervalUnit(int32_t unit, double n, IntervalFields &iv) {
    iv.months = iv.days = 0;
    return semantics::TryIntervalMicros(n, unit, iv.micros) ? TemporalStatus::Ok : TemporalStatus::Range;
}

TENZZA_HD inline IntervalFields CalendarIntervalFields(const TenzzaI128 &packed) {
    int64_t months, days, micros;
    UnpackIntervalFromWords(packed.lo, packed.hi, months, days, micros);
    return {static_cast<int32_t>(months), static_cast<int32_t>(days), micros};
}

TENZZA_HD inline TemporalStatus AddCalendarInterval(int64_t base, bool date, IntervalFields iv,
                                                    bool subtract, int64_t &result) {
    constexpr int64_t min_day = INT64_MIN / kMicrosPerDay;
    constexpr int64_t max_day = INT64_MAX / kMicrosPerDay;
    if (base == (date ? kDatePosInf : kTsPosInf) || base == (date ? kDateNegInf : kTsNegInf)) {
        result = base > 0 ? kTsPosInf : kTsNegInf;
        return TemporalStatus::Ok;
    }

    // DATE first converts to midnight. Timestamp::Convert also requires
    // the original midnight to be representable, even with a later offset.
    const int64_t day = date ? base : FloorDivI64(base, kMicrosPerDay);
    if (day < min_day || day > max_day) return TemporalStatus::Conversion;
    int64_t time = date ? 0LL : base - day * kMicrosPerDay;
    if (subtract) {
        // Interval::Invert negates at each field's width, including minima.
        iv.months = static_cast<int32_t>(0u - static_cast<uint32_t>(iv.months));
        iv.days = static_cast<int32_t>(0u - static_cast<uint32_t>(iv.days));
        iv.micros = static_cast<int64_t>(0ULL - static_cast<uint64_t>(iv.micros));
    }

    int32_t shifted = static_cast<int32_t>(day);
    if (iv.months && !AddMonthsClampDate(shifted, iv.months, shifted))
        return TemporalStatus::Conversion;
    int64_t days = static_cast<int64_t>(shifted) + iv.days;
    if (!detail::FitsInt32(days)) return TemporalStatus::Range;
    days += iv.micros / kMicrosPerDay;
    if (!detail::FitsInt32(days) || days == kDatePosInf || days == kDateNegInf)
        return TemporalStatus::Range;

    time += iv.micros % kMicrosPerDay;
    if (time >= kMicrosPerDay) { time -= kMicrosPerDay; ++days; }
    if (time < 0) { time += kMicrosPerDay; --days; }
    // Timestamp::FromDatetime checks multiplication, addition, then finiteness.
    if (days < min_day || days > max_day ||
        !detail::CheckedAddI64Cal(days * kMicrosPerDay, time, result) ||
        !IsTimestampFinite(result)) return TemporalStatus::Conversion;
    return TemporalStatus::Ok;
}

} // namespace tenzza::common::calendar
