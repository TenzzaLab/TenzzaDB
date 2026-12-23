// SPDX-License-Identifier: Apache-2.0
// Tier-1 GPU Multi-Point QUANTILE_CONT/DISC(x, [...]) and MODE(x) Helpers.
// Exact DuckDB 1.3.0 interpolation & tie-breaking semantics.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).
#pragma once

#include "tenzza_agg_api.h"
#include "ops/agg/agg_string_list.hpp"

#include <cmath>
#include <cstdint>

namespace tenzza::agg::t1 {

// Exact DuckDB 1.3.0 QUANTILE_DISC index formula (quantile_sort_tree.hpp Interpolator<true>::Index):
//   scaled_q = double(n) * q
//   floored  = floor(double(n) - scaled_q)
//   idx      = max(1, n - floored) - 1
__host__ __device__ __forceinline__ uint32_t ComputeDuckDbQuantileDiscIdx(uint32_t n, double q) {
    if (n <= 1u || q <= 0.0) return 0u;
    if (q >= 1.0) return n - 1u;
    const double dn = static_cast<double>(n);
    // Prevent CUDA/HIP DFMA contraction on (dn - dn * q) so IEEE-754 rounding matches CPU DuckDB.
    volatile double scaled_q = dn * q;
    const double diff = dn - scaled_q;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const double fl_d = (diff <= 0.0) ? 0.0 : floor(diff);
#else
    const double fl_d = (diff <= 0.0) ? 0.0 : std::floor(diff);
#endif
    const uint64_t floored = (fl_d <= 0.0) ? 0ULL : static_cast<uint64_t>(fl_d);
    const uint64_t rem = (static_cast<uint64_t>(n) > floored)
                             ? (static_cast<uint64_t>(n) - floored)
                             : 1ULL;
    const uint64_t idx = rem - 1ULL;
    return (idx >= static_cast<uint64_t>(n)) ? (n - 1u) : static_cast<uint32_t>(idx);
}

// Exact DuckDB 1.3.0 QUANTILE_CONT interpolation (quantile_sort_tree.hpp + quantile.cpp):
//   RN  = double(n - 1) * q
//   FRN = floor(RN), CRN = ceil(RN), frac = RN - FRN
//   out = lo * (1.0 - frac) + hi * frac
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
    if (lo_v == 0.0 && hi_v == 0.0) {
        // Mirror WriteQuantileCont64 / DuckDB 1.3.0 CastInterpolation::Interpolate:
        //   DOUBLE uses lo*(1-frac) + hi*frac (preserves -0.0 iff both -0.0);
        //   FLOAT uses lo + frac*(hi-lo) (turns (-0.0, -0.0) -> +0.0f when 0 < frac < 1).
        if (col.dtype == TENZZA_DTYPE_F32) {
            const volatile double diff = hi_v - lo_v;
            const volatile double prod = frac * diff;
            return lo_v + prod;
        }
        const double one_m_frac = 1.0 - frac;
        const volatile double term_lo = lo_v * one_m_frac;
        const volatile double term_hi = hi_v * frac;
        return term_lo + term_hi;
    }
    if (tenzza::runtime::semantics::DoubleToBits(lo_v) ==
        tenzza::runtime::semantics::DoubleToBits(hi_v)) {
        return lo_v;
    }
    const double one_m_frac = 1.0 - frac;
    const volatile double term_lo = lo_v * one_m_frac;
    const volatile double term_hi = hi_v * frac;
    return term_lo + term_hi;
}

} // namespace tenzza::agg::t1
