// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/semantics/duckdb_semantics.hpp"

namespace tenzza::common::semantics {

// Match DuckDB's checked product, including ties to even. Binary64 represents
// -2^63 exactly, but +2^63 is one past the last signed microsecond.
TENZZA_SEM_HD inline bool TryIntervalMicros(double count, int32_t unit, int64_t &micros) {
    const double scale = unit == 8 ? 1000000.0 : (unit == 9 ? 1000.0 : 1.0);
    uint64_t bits = 0;
    if (!TryCastNumeric64(TENZZA_DTYPE_F64, TENZZA_DTYPE_I64, DoubleToBits(count * scale), bits))
        return false;
    micros = static_cast<int64_t>(bits);
    return true;
}

} // namespace tenzza::common::semantics
