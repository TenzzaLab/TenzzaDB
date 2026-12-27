// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// DuckDB 1.3.0 binds BIGINT * INTERVAL and INTERVAL * DOUBLE. Operand
// order selects distinct arithmetic, even for integral SQL expressions.
#pragma once

#include "common/semantics/datetime_calendar.hpp"

namespace tenzza::common::calendar {

inline constexpr uint32_t kTempOpScaleInterval = 11u;

inline bool IsIntervalScaleSignature(int32_t left, int32_t right) {
    return (left == TENZZA_DTYPE_I64 && right == TENZZA_DTYPE_I128) ||
           (left == TENZZA_DTYPE_I128 && right == TENZZA_DTYPE_F64);
}

TENZZA_HD inline TemporalStatus ScaleInterval(int64_t factor, const TenzzaI128 &interval,
                                              TenzzaI128 &out) {
    // The cast precedes all three products, including for a zero interval.
    if (!detail::FitsInt32(factor)) return TemporalStatus::InvalidInput;
    int64_t months, days, micros, scaled;
    UnpackIntervalFromWords(interval.lo, interval.hi, months, days, micros);
    months *= factor;
    days *= factor;
    if (!detail::FitsInt32(months) || !detail::FitsInt32(days) ||
        !detail::CheckedMulI64Cal(micros, factor, scaled)) return TemporalStatus::Range;
    PackIntervalToWords(static_cast<int32_t>(months), static_cast<int32_t>(days), scaled, out.lo, out.hi);
    return TemporalStatus::Ok;
}

TENZZA_HD inline TemporalStatus ScaleInterval(const TenzzaI128 &interval, double factor,
                                              TenzzaI128 &out) {
    int64_t months, days, micros;
    UnpackIntervalFromWords(interval.lo, interval.hi, months, days, micros);
    // Keep products separately rounded across backends. A fused multiply-add
    // changes the remainder when a product rounds to a whole month or day.
    const volatile double scaled_months = static_cast<double>(months) * factor;
    const volatile double scaled_days = static_cast<double>(days) * factor;
    if (!(scaled_months >= INT32_MIN && scaled_months <= INT32_MAX &&
          scaled_days >= INT32_MIN && scaled_days <= INT32_MAX)) return TemporalStatus::Range;
    const int32_t whole_months = static_cast<int32_t>(scaled_months);
    const int32_t whole_days = static_cast<int32_t>(scaled_days);

    // DuckDB cascades fractional months into 30-day months and fractional
    // days into seconds, rounding each remainder to six decimal places.
    const double month_part = detail::NearestSecond((scaled_months - whole_months) * 30.0 *
                                                    kMicrosPerSec) / kMicrosPerSec;
    const int32_t extra_days = static_cast<int32_t>(month_part);
    const double day_part = scaled_days - whole_days + month_part - extra_days;
    double seconds = detail::NearestSecond(day_part * kSecondsPerDay * kMicrosPerSec) / kMicrosPerSec;
    const int32_t carry = static_cast<int32_t>(seconds / kSecondsPerDay);
    seconds -= carry * kSecondsPerDay;

    const volatile double scaled_us = static_cast<double>(micros) * factor;
    const volatile double extra_us = seconds * kMicrosPerSec;
    const double rounded_us = detail::NearestSecond(scaled_us + extra_us);
    if (!(rounded_us >= -9223372036854775808.0 && rounded_us < 9223372036854775808.0))
        return TemporalStatus::Range;
    // DuckDB 1.3.0 checks the day product before its 32-bit carry. Use
    // a wide sum to reproduce the final field without signed overflow.
    const int64_t final_days = static_cast<int64_t>(whole_days) + extra_days + carry;
    PackIntervalToWords(whole_months, static_cast<int32_t>(final_days),
                        static_cast<int64_t>(rounded_us), out.lo, out.hi);
    return TemporalStatus::Ok;
}

} // namespace tenzza::common::calendar
