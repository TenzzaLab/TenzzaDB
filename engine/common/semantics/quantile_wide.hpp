// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include "common/semantics/quantile_rank.hpp"
#include "common/semantics/wide_numeric.hpp"

namespace tenzza::common::quantile {

// DuckDB's HUGEINT and wide DECIMAL interpolators share the same weighted
// binary64 expression. Only the wide DECIMAL result converts back to limbs.
TENZZA_HD inline double InterpolateWide(semantics::SignedI128 lo, semantics::SignedI128 hi, double frac) {
    return InterpolateFloating(semantics::WideToDouble(lo), semantics::WideToDouble(hi), frac, false);
}

TENZZA_HD inline bool InterpolateWideDecimal(semantics::SignedI128 lo, semantics::SignedI128 hi,
                                             double frac, semantics::SignedI128 &out) {
    // Endpoints are exact order statistics. Distinct ranks with equal
    // values still require interpolation, which can round past 2^53.
    if (frac <= 0.0) { out = lo; return true; }
    if (frac >= 1.0) { out = hi; return true; }
    return semantics::DoubleToWide(InterpolateWide(lo, hi, frac), out);
}

} // namespace tenzza::common::quantile
