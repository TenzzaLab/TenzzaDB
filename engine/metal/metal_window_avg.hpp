// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>
#include <cstdint>

namespace m8 {

// Apple Silicon long double is binary64. Match DuckDB's Hugeint conversion,
// including its special upper == -1 case for small negative sums.
inline double windowIntegerAverage(uint64_t lo, int64_t hi, uint64_t count, uint64_t scaleBits) {
    const double sum = hi == -1 ? -double(~lo) - 1.0 : double(lo) + double(hi) * 0x1p64;
    const double scale = scaleBits ? std::bit_cast<double>(scaleBits) : 1.0;
    return sum / (double(count) * scale);
}

} // namespace m8
