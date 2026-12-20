// SPDX-License-Identifier: Apache-2.0
// Shared Welford states and two-pass variance finalization.
#pragma once

#include "tenzza_agg_api.h"
#include "runtime/duckdb_semantics.hpp"

#include <cmath>
#include <cstdint>

namespace tenzza::agg {

struct WelfordState {
    uint64_t count;
    double mean;
    double m2;
};

__host__ __device__ inline bool IsFiniteF64(double x) {
    return (tenzza::runtime::semantics::DoubleToBits(x) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

__host__ __device__ inline double SqrtF64(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return sqrt(x);
#else
    return std::sqrt(x);
#endif
}

__host__ __device__ inline void WelfordAdd(WelfordState &st, double x) {
    if (st.count == 0ULL) {
        st.count = 1ULL;
        st.mean = x;
        st.m2 = 0.0;
        return;
    }
    const uint64_t n = st.count + 1ULL;
    const double delta = x - st.mean;
    st.mean += delta / static_cast<double>(n);
    const double delta2 = x - st.mean;
    st.m2 += delta * delta2;
    st.count = n;
}

__host__ __device__ inline WelfordState WelfordMerge(WelfordState a, WelfordState b) {
    if (a.count == 0ULL) return b;
    if (b.count == 0ULL) return a;
    WelfordState out{};
    out.count = a.count + b.count;
    const double na = static_cast<double>(a.count);
    const double nb = static_cast<double>(b.count);
    const double n = static_cast<double>(out.count);
    const double delta = b.mean - a.mean;
    out.mean = a.mean + delta * (nb / n);
    // A singleton can make the merge weight smaller than one. Apply it
    // before squaring so a representable second moment stays finite.
    const double weight = na * nb / n;
    const double cross = weight < 1.0 ? (delta * weight) * delta : delta * delta * weight;
    out.m2 = a.m2 + b.m2 + cross;
    return out;
}

__host__ __device__ inline bool FinalizeVarianceOp(int32_t op, uint64_t count, double m2,
                                                   double &out_val) {
    const bool sample = op == TENZZA_AGG_OP_VAR_SAMP || op == TENZZA_AGG_OP_STDDEV_SAMP;
    if (count <= 1ULL) {
        out_val = 0.0;
        return count == 1ULL && !sample;
    }
    const bool stddev = op == TENZZA_AGG_OP_STDDEV_POP || op == TENZZA_AGG_OP_STDDEV_SAMP;
    double v = m2 / static_cast<double>(count - (sample ? 1ULL : 0ULL));
    if (IsFiniteF64(v) && v < 0.0) v = 0.0;
    out_val = stddev ? SqrtF64(v) : v;
    return true;
}

// At this scale even one binary64 spacing squared overflows. A group
// whose sum overflows can still have zero variance when every value is the
// same finite number. NaN and infinity also require inspection of the rows.
__host__ __device__ inline bool NeedsVarianceAnchor(double mean) {
    return !(mean > -0x1p566 && mean < 0x1p566);
}

__host__ __device__ inline WelfordState FinishTwoPassVariance(
    uint64_t count, double sum, double raw_m2, double correction) {
    if (count <= 1ULL) return {count, sum, 0.0};
    const double n = static_cast<double>(count);
    const double mean = sum / n;
    if (NeedsVarianceAnchor(mean)) return {count, correction, raw_m2};
    const double m2 = IsFiniteF64(raw_m2) && IsFiniteF64(correction)
                        ? raw_m2 - (correction / n) * correction : raw_m2;
    return {count, mean, IsFiniteF64(m2) && m2 < 0.0 ? 0.0 : m2};
}

} // namespace tenzza::agg
