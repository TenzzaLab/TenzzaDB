// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include "common/semantics/duckdb_semantics.hpp"

namespace tenzza::common::semantics {

// DuckDB starts a floating sum at +0. A partial may instead be seeded by
// the first input, so normalize a zero numerator before dividing. A nonzero
// negative numerator can round to -0 in the quotient. Preserve that sign.
// Callers handle the empty group and supply a strictly positive count.
TENZZA_HD TENZZA_FORCEINLINE double FloatingMean(double sum, uint64_t count) {
    return CanonicalizeSignedZeroDev(sum) / static_cast<double>(count);
}

} // namespace tenzza::common::semantics
