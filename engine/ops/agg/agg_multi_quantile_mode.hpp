// SPDX-License-Identifier: Apache-2.0
// The quantile ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Tier-1 GPU Multi-Point QUANTILE_CONT/DISC(x, [...]) and MODE(x) Helpers.
// Exact DuckDB 1.3.0 interpolation & tie-breaking semantics.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).
#pragma once

#include "common/semantics/quantile_rank.hpp"

#include "tenzza_agg_api.h"
#include "ops/agg/agg_string_list.hpp"

#include <cmath>
#include <cstdint>

namespace tenzza::agg::t1 {

__host__ __device__ __forceinline__ uint32_t ComputeDuckDbQuantileDiscIdx(uint32_t n, double q) {
    return tenzza::common::quantile::FloatingIndex(n, q);
}

// Exact DuckDB 1.3.0 QUANTILE_CONT interpolation (quantile_sort_tree.hpp + quantile.cpp):
//   RN  = double(n - 1) * q
//   FRN = floor(RN), CRN = ceil(RN), frac = RN - FRN
//   Interpolation follows the bound floating-point type.
__device__ __forceinline__ double EvalDuckDbQuantileContDev(const AggColDev &col,
                                                            const uint32_t *__restrict__ d_sorted_rows,
                                                            uint32_t start,
                                                            uint32_t cnt,
                                                            double q) {
    if (cnt <= 1u) return ReadAggNumericAsDoubleDev(col, d_sorted_rows[start]);
    const double max_pos = static_cast<double>(cnt - 1u);
    const double rn = max_pos * q;
    const double frn_d = floor(rn);
    const double crn_d = ceil(rn);
    const uint32_t lo_off = (frn_d <= 0.0)
                                ? 0u
                                : ((frn_d >= max_pos) ? (cnt - 1u) : static_cast<uint32_t>(frn_d));
    const uint32_t hi_off = (crn_d <= 0.0)
                                ? 0u
                                : ((crn_d >= max_pos) ? (cnt - 1u) : static_cast<uint32_t>(crn_d));
    const double lo_v = ReadAggNumericAsDoubleDev(col, d_sorted_rows[start + lo_off]);
    if (lo_off == hi_off) return lo_v;
    const double hi_v = ReadAggNumericAsDoubleDev(col, d_sorted_rows[start + hi_off]);
    const double frac = rn - static_cast<double>(lo_off);
    return tenzza::common::quantile::InterpolateFloating(lo_v, hi_v, frac, col.dtype == TENZZA_DTYPE_F32);
}

} // namespace tenzza::agg::t1
