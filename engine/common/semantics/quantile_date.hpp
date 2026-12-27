// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include "common/semantics/datetime_calendar.hpp"
#include "common/semantics/quantile_rank.hpp"

#include <cmath>
#include <cstdint>

namespace tenzza::common::quantile {

TENZZA_HD inline bool DateEndpoint(int32_t days, int64_t &micros) {
    if (calendar::IsDatePosInf(days)) { micros = calendar::kTsPosInf; return true; }
    if (calendar::IsDateNegInf(days)) { micros = calendar::kTsNegInf; return true; }
    return calendar::detail::CheckedMulI64Cal(days, calendar::kMicrosPerDay, micros);
}

TENZZA_HD inline int64_t InterpolateTimestamp(int64_t lo, int64_t hi, double frac) {
    if (frac <= 0.0) return lo;
    if (frac >= 1.0) return hi;
    const double value = InterpolateFloating(static_cast<double>(lo), static_cast<double>(hi), frac, false);
    // The sentinel for +infinity rounds to 2^63 as a double. Match the
    // pinned DuckDB host's result without invoking an out-of-range llround.
    constexpr double limit = 9223372036854775808.0;
    if (!(value >= -limit && value < limit)) return INT64_MIN;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<int64_t>(llround(value));
#else
    return static_cast<int64_t>(std::llround(value));
#endif
}

// Interval interpolation rounds the distance, preserving low bits of the
// base even when its magnitude exceeds the binary64 exact integer range.
TENZZA_HD inline uint64_t InterpolateDistance(uint64_t lo, uint64_t hi, double frac) {
    const double delta = static_cast<double>(hi >= lo ? hi - lo : lo - hi) * frac;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const uint64_t step = static_cast<uint64_t>(llround(delta));
#else
    const uint64_t step = static_cast<uint64_t>(std::llround(delta));
#endif
    return hi >= lo ? lo + step : lo - step;
}

TENZZA_HD inline bool InterpolateDate(int32_t lo, int32_t hi, double frac, int64_t &micros) {
    if (frac <= 0.0) return DateEndpoint(lo, micros);
    if (frac >= 1.0) return DateEndpoint(hi, micros);
    int64_t left = 0, right = 0;
    if (!DateEndpoint(lo, left) || !DateEndpoint(hi, right)) return false;
    micros = InterpolateTimestamp(left, right, frac);
    return true;
}

} // namespace tenzza::common::quantile
