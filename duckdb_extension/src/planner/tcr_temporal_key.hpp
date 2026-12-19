// SPDX-License-Identifier: Apache-2.0
// Preserve the original calendar components through every projection/gather.
#pragma once

#include "duckdb/common/types/datetime.hpp"
#include "duckdb/common/types/interval.hpp"
#include "tqex_tcr_primitives_c_api.h"
#include "../../../native/expr_engine/expr_temporal_key.hpp"

namespace duckdb {
namespace tqex {

inline TqexTcrI128 PackTcrInterval(const interval_t &value) {
    const auto bits = tqex_expr_cast::PackIntervalFields(value.months, value.days, value.micros);
    return TqexTcrI128{bits.lo, bits.hi};
}

inline interval_t UnpackTcrInterval(TqexTcrI128 bits) {
    int64_t months, days, micros;
    tqex_expr_cast::UnpackIntervalFields(tqex_semantics::SignedI128{bits.lo, bits.hi},
                                         months, days, micros);
    interval_t result;
    result.months = static_cast<int32_t>(months);
    result.days = static_cast<int32_t>(days);
    result.micros = micros;
    return result;
}

} // namespace tqex
} // namespace duckdb
