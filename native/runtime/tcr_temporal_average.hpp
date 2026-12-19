// SPDX-License-Identifier: Apache-2.0
// Discrete means shared by window frames and grouped aggregates.
#pragma once

#include "duckdb_semantics.hpp"
#include "../expr_engine/expr_temporal_key.hpp"

namespace tqex_temporal {

// The caller handles empty frames and groups. DuckDB divides the signed tick
// sum toward zero, then increments for a positive remainder strictly above
// half the count. No floating conversion is valid beyond 2^53 ticks.
TQEX_SEM_HD inline int64_t AverageTicks(uint64_t lo, uint64_t hi, uint64_t count) {
    const bool negative = static_cast<int64_t>(hi) < 0;
    if (negative) {
        lo = 0ULL - lo;
        hi = ~hi + static_cast<uint64_t>(lo == 0ULL);
    }
    uint64_t qlo, qhi, rlo, rhi;
    tqex_semantics::DivModU128(lo, hi, count, 0ULL, qlo, qhi, rlo, rhi);
    // The mean of I64 inputs fits in I64.
    return static_cast<int64_t>(negative ? 0ULL - qlo : qlo + (rlo > count / 2ULL));
}

// dtime_tz_t carries local microseconds above a reversed, biased offset.
// For AVG, DuckDB normalizes each value to UTC *before* the reduction and
// wraps at midnight. The UTC result has a zero, not an inherited, offset.
constexpr int64_t kTimeTzBias = 16LL * 60LL * 60LL - 1LL;

TQEX_SEM_HD inline int64_t NormalizeTimeTz(uint64_t bits) {
    const int64_t offset = kTimeTzBias - static_cast<int64_t>(bits & 0xFFFFFFULL);
    const int64_t utc = static_cast<int64_t>(bits >> 24u) - offset * 1000000LL;
    const int64_t time = utc % tqex_semantics::kMicrosPerDay;
    return time < 0 ? time + tqex_semantics::kMicrosPerDay : time;
}

TQEX_SEM_HD inline uint64_t EncodeTimeTzUtc(int64_t ticks) {
    return (static_cast<uint64_t>(ticks) << 24u) | static_cast<uint64_t>(kTimeTzBias);
}

struct IntervalSum {
    int32_t months;
    int32_t days;
    int64_t micros;
};

TQEX_SEM_HD inline bool AddInterval(IntervalSum &sum, tqex_semantics::SignedI128 packed) {
    int64_t months, days, micros;
    tqex_expr_cast::UnpackIntervalFields(packed, months, days, micros);
    IntervalSum next{};
    if (!tqex_semantics::CheckedAddI32(sum.months, static_cast<int32_t>(months), next.months) ||
        !tqex_semantics::CheckedAddI32(sum.days, static_cast<int32_t>(days), next.days) ||
        !tqex_semantics::CheckedAddI64(sum.micros, micros, next.micros)) return false;
    sum = next;
    return true;
}

// DuckDB 1.3.0 IntervalAverageOperation divides each original component
// independently, borrowing month remainders into days and day remainders
// into microseconds. It also retains the original microsecond remainder.
TQEX_SEM_HD inline bool AverageInterval(IntervalSum sum, uint64_t count,
                                       tqex_semantics::SignedI128 &packed) {
    if (!count || count > UINT32_MAX) return false;
    const int64_t n = static_cast<int64_t>(count);
    const int64_t month_days = (sum.months % n) * 30LL;
    const int64_t days = sum.days / n + month_days / n;
    const int64_t day_rem = sum.days % n + month_days % n;
    int64_t carry;
    if (!tqex_semantics::CheckedMulI64(day_rem, tqex_semantics::kMicrosPerDay, carry))
        return false;
    int64_t micros;
    if (!tqex_semantics::CheckedAddI64(sum.micros / n, sum.micros % n, micros) ||
        !tqex_semantics::CheckedAddI64(micros, carry / n, micros) ||
        days < INT32_MIN || days > INT32_MAX) return false;
    packed = tqex_expr_cast::PackIntervalFields(static_cast<int32_t>(sum.months / n),
                                                static_cast<int32_t>(days), micros);
    return true;
}

} // namespace tqex_temporal
