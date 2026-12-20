// SPDX-License-Identifier: Apache-2.0
// DuckDB 1.3 temporal payloads and the keys requested by its collation binder.
#pragma once

#include "runtime/duckdb_semantics.hpp"

namespace tenzza::expr::cast {

// Mirrors dtime_tz_t::sort_key(). The low 24 bits encode the reverse UTC
// offset in seconds and break ties between distinct local representations.
TENZZA_SEM_HD inline uint64_t TimeTzSortKey(uint64_t bits) {
    return bits + (((bits & 0xFFFFFFULL) * 1000000ULL) << 24u);
}

// The I128 comparator orders a signed high word, then an unsigned low word.
// Bias the lower fields so this is the raw (months, days, micros) order.
// Keep this representation reversible even when two intervals compare equal.
TENZZA_SEM_HD inline tenzza::runtime::semantics::SignedI128 PackIntervalFields(int32_t months, int32_t days,
                                                                int64_t micros) {
    const int64_t biased_days = static_cast<int64_t>(days) + 2147483648LL;
    return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(micros) ^ (1ULL << 63u),
                                     static_cast<int64_t>(months) * 4294967296LL + biased_days};
}

TENZZA_SEM_HD inline void UnpackIntervalFields(tenzza::runtime::semantics::SignedI128 v, int64_t &months,
                                             int64_t &days, int64_t &micros) {
    const int64_t upper = static_cast<int64_t>(static_cast<uint64_t>(v.hi) >> 32u);
    months = v.hi < 0 ? upper - 4294967296LL : upper;
    days = static_cast<int64_t>(static_cast<uint32_t>(v.hi)) - 2147483648LL;
    micros = v.lo >= (1ULL << 63u) ? static_cast<int64_t>(v.lo - (1ULL << 63u))
                                   : INT64_MIN + static_cast<int64_t>(v.lo);
}

// interval_t::Normalize() uses truncating division, including for mixed
// signs. Carry in 64 bits, then borrow into the less significant field when
// a normalized month/day does not fit its original signed 32-bit field.
TENZZA_SEM_HD inline tenzza::runtime::semantics::SignedI128 NormalizeInterval(tenzza::runtime::semantics::SignedI128 v) {
    int64_t months, days, micros;
    UnpackIntervalFields(v, months, days, micros);
    const int64_t day_us = tenzza::runtime::semantics::kMicrosPerDay;
    days += micros / day_us;
    micros %= day_us;
    months += days / 30;
    days %= 30;
    const int64_t m = months > INT32_MAX ? INT32_MAX : months < INT32_MIN ? INT32_MIN : months;
    days += (months - m) * 30;
    const int64_t d = days > INT32_MAX ? INT32_MAX : days < INT32_MIN ? INT32_MIN : days;
    micros += (days - d) * day_us;
    return PackIntervalFields(static_cast<int32_t>(m), static_cast<int32_t>(d), micros);
}

} // namespace tenzza::expr::cast
