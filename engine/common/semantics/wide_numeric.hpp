// SPDX-License-Identifier: LicenseRef-MITNAR-1.0 AND Apache-2.0
// Conversion routines from engine/expr/expr_wide_cast.hpp retain Apache-2.0.
// The shared host/device adaptation is licensed under LicenseRef-MITNAR-1.0.
#pragma once

#include "common/semantics/duckdb_semantics.hpp"

#include <cmath>
#include <cstdint>

namespace tenzza::common::semantics {

// DuckDB Hugeint::Convert truncates each limb after splitting the magnitude.
TENZZA_HD inline bool DoubleToWide(double v, SignedI128 &out) {
    constexpr double limit = 170141183460469231731687303715884105728.0;
    constexpr double base = 18446744073709551616.0;
    if (!(v > -limit && v < limit)) return false;
    const double mag = v < 0 ? -v : v;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const double upper = floor(mag / base);
#else
    const double upper = std::floor(mag / base);
#endif
    out = SignedI128{static_cast<uint64_t>(mag - upper * base), static_cast<int64_t>(upper)};
    return v >= 0 || CheckedNegI128(out, out);
}

// Match Hugeint::Cast<double> including its special rounding for upper == -1.
TENZZA_HD inline double WideToDouble(SignedI128 x) {
    if (x.hi == -1) return -static_cast<double>(~x.lo) - 1.0;
    return static_cast<double>(x.lo) + static_cast<double>(x.hi) * 18446744073709551616.0;
}

} // namespace tenzza::common::semantics
