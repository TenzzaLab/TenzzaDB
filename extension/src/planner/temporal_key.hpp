// SPDX-License-Identifier: Apache-2.0
// Preserve original calendar interval components through projection and gather (strict -std=c++11).
#pragma once

#include "duckdb/common/types/datetime.hpp"
#include "duckdb/common/types/interval.hpp"
#include "tenzza_types.h"

#include <climits>
#include <cstdint>

namespace duckdb {
namespace tenzza {

// Matches engine/expr/expr_temporal_key.hpp wire encoding for I128 interval keys:
// orders signed high word then unsigned low word while staying strictly reversible.
inline TenzzaI128 PackTenzzaInterval(const interval_t &value) {
    const int64_t biased_days = static_cast<int64_t>(value.days) + 2147483648LL;
    TenzzaI128 out;
    out.lo = static_cast<uint64_t>(value.micros) ^ (1ULL << 63u);
    out.hi = static_cast<int64_t>(value.months) * 4294967296LL + biased_days;
    return out;
}

inline interval_t UnpackTenzzaInterval(TenzzaI128 bits) {
    const int64_t upper = static_cast<int64_t>(static_cast<uint64_t>(bits.hi) >> 32u);
    const int64_t months = bits.hi < 0 ? upper - 4294967296LL : upper;
    const int64_t days = static_cast<int64_t>(static_cast<uint32_t>(bits.hi)) - 2147483648LL;
    const int64_t micros = bits.lo >= (1ULL << 63u)
                               ? static_cast<int64_t>(bits.lo - (1ULL << 63u))
                               : INT64_MIN + static_cast<int64_t>(bits.lo);
    interval_t result;
    result.months = static_cast<int32_t>(months);
    result.days = static_cast<int32_t>(days);
    result.micros = micros;
    return result;
}

} // namespace tenzza
} // namespace duckdb
