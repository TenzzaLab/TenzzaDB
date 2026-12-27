// SPDX-License-Identifier: Apache-2.0
// The quantile ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Tier-1 GPU Multi-Point QUANTILE_CONT/DISC(x, [...]) and MODE(x) Helpers.
// Exact DuckDB 1.3.0 interpolation & tie-breaking semantics.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).
#pragma once

#include "common/semantics/quantile_selection.hpp"

#include "tenzza_agg_api.h"
#include "ops/agg/agg_string_list.hpp"

#include <cmath>
#include <cstdint>

namespace tenzza::agg::t1 {

// Exact DuckDB 1.3.0 QUANTILE_CONT interpolation (quantile_sort_tree.hpp + quantile.cpp):
//   RN  = double(n - 1) * q
//   FRN = floor(RN), CRN = ceil(RN), frac = RN - FRN
//   Interpolation follows the bound floating-point type.
__device__ __forceinline__ double EvalDuckDbQuantileContDev(const AggColDev &col,
                                                            const uint32_t *__restrict__ d_sorted_rows,
                                                            uint32_t start,
                                                            uint32_t cnt,
                                                            TenzzaAggExtSpec spec) {
    const auto rank = tenzza::common::quantile::Ranks(cnt, true, spec);
    const double lo = ReadAggNumericAsDoubleDev(col, d_sorted_rows[start + rank.lo]);
    if (rank.lo == rank.hi) return lo;
    const double hi = ReadAggNumericAsDoubleDev(col, d_sorted_rows[start + rank.hi]);
    return tenzza::common::quantile::InterpolateFloating(lo, hi, rank.fraction, col.dtype == TENZZA_DTYPE_F32);
}

} // namespace tenzza::agg::t1
