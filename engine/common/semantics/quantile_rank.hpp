// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// DuckDB 1.3.0 quantile_sort_tree.hpp, Interpolator<true>::Index.
// Also consumed by the C++11 planner. Keep this header independent of DuckDB.
#pragma once

#include <cstdint>
#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
#include "../port/gpu_qualifiers.hpp"
#define TENZZA_RANK_HD TENZZA_HD
#else
#define TENZZA_RANK_HD
#endif

namespace tenzza {
namespace common {
namespace quantile {

// Equal order statistics at different positions are still interpolated.
// In particular FLOAT computes a float delta (Inf - Inf is NaN), whereas
// DOUBLE computes two separately rounded, weighted endpoints.
TENZZA_RANK_HD inline double InterpolateFloating(double lo, double hi, double frac, bool single) {
    if (frac <= 0.0) return lo;
    if (frac >= 1.0) return hi;
    if (single) {
        const float left = static_cast<float>(lo);
        const volatile float delta = static_cast<float>(hi) - left;
        const volatile double product = static_cast<double>(delta) * frac;
        return static_cast<float>(static_cast<double>(left) + product);
    }
    const volatile double left = lo * (1.0 - frac);
    const volatile double right = hi * frac;
    return left + right;
}

// Keep DATE comparisons in the native day domain. TIMESTAMP is the
// result type, and only selected order statistics require conversion.
template <class Spec>
inline void BindDate(Spec &s) {
    s._pad[0] = 3u;
}

template <class Spec>
TENZZA_RANK_HD inline bool IsDate(const Spec &s) {
    return s._pad[0] == 3u;
}

// A continuous quantile over DECIMAL(1..18,s) and a temporal quantile
// can both have an I64 physical result. Preserve the bound interpolation
// rule in the private descriptor rather than inferring it from the width.
template <class Spec>
inline void BindNarrowDecimal(Spec &s) {
    s._pad[0] = 2u;
}

template <class Spec>
TENZZA_RANK_HD inline bool IsNarrowDecimal(const Spec &s) {
    return s._pad[0] == 2u;
}

// DuckDB returns an exact order statistic at integer ranks. Between ranks,
// it subtracts the two unscaled integers before conversion to binary64,
// multiplies, adds the lower endpoint and truncates toward zero. Even equal
// values at two distinct ranks must go through the interpolation step.
TENZZA_RANK_HD inline int64_t InterpolateDecimal(int64_t lo, int64_t hi, double frac) {
    if (frac <= 0.0) return lo;
    if (frac >= 1.0) return hi;
    const auto a = static_cast<uint64_t>(lo), b = static_cast<uint64_t>(hi);
    const double delta = hi >= lo ? static_cast<double>(b - a) : -static_cast<double>(a - b);
    const volatile double product = delta * frac;
    return static_cast<int64_t>(static_cast<double>(lo) + product);
}

TENZZA_RANK_HD inline uint32_t FloatingIndex(uint32_t n, double q) {
    if (n <= 1 || q <= 0) return 0;
    if (q >= 1) return n - 1;
    // Round the product before subtracting. ceil(n*q) is NOT equivalent at
    // binary boundaries; for instance n=100, q=0.07 has rank seven.
    const volatile double product = static_cast<double>(n) * q;
    const uint32_t skipped = static_cast<uint32_t>(static_cast<double>(n) - product);
    return skipped >= n ? 0 : n - skipped - 1;
}

// DuckDB's window index orders frames by the SQL sort key and row
// position. Whole-partition aggregation still uses the aggregate selector.
// Keep the frame bit separate from the decimal rank tag and scale.
constexpr uint8_t kWindowFrame = 0x80u;

template <class Spec>
inline void BindWindowFrame(Spec &s) {
    s._pad[0] |= kWindowFrame;
}

template <class Spec>
TENZZA_RANK_HD inline bool IsWindowFrame(const Spec &s) {
    return (s._pad[0] & kWindowFrame) != 0u;
}

// QUANTILE_DISC has no order column. The internal tagged variant of its
// descriptor uses that slot for an exact rank denominator and keeps q in
// [0,1]. Ordinary untagged C callers retain the binary64 convention.
template <class Spec>
TENZZA_RANK_HD inline bool IsDecimal(const Spec &s) {
    return (s._pad[0] & ~kWindowFrame) == 1u && s._pad[1] <= 38u && s.order_col_idx != 0u;
}

template <class Spec>
TENZZA_RANK_HD inline uint32_t Index(uint32_t n, const Spec &s, bool presorted = false) {
    if (!n) return 0;
    uint32_t index;
    if (IsDecimal(s)) {
        const uint32_t denominator = s.order_col_idx;
        // The normalized numerator fits in 32 bits, so the quotient round
        // trip through binary64 recovers it exactly with nearest rounding.
        const uint64_t numerator = static_cast<uint64_t>(s.quantile_q * denominator + 0.5);
        index = numerator ? static_cast<uint32_t>((numerator * n - 1u) / denominator) : 0u;
    } else {
        index = FloatingIndex(n, s.quantile_q);
    }
    return (!presorted && s.quantile_desc) ? n - 1u - index : index;
}

// DuckDB computes n*10^scale in DECIMAL(38). Preserve its overflow threshold
// independently of any reduction of the rational used for selection.
template <class Spec>
inline uint64_t FirstOverflowCount(const Spec &s) {
    if (!IsDecimal(s) || s._pad[1] <= 28u) return uint64_t(1) << 32u;
    uint64_t limit = 1;
    for (unsigned i = s._pad[1]; i < 38u; ++i) limit *= 10u;
    return limit;
}

// A rank changes only when q crosses j/n. With 32-bit row IDs, the smallest
// fraction >= q with denominator <= UINT32_MAX therefore gives exactly the
// same ceil(n*q) for every possible group size. Walk adjacent Stern-Brocot
// bounds, batching consecutive steps by the Euclidean quotient. Each distance
// below is a residual in [0,10^scale], so no 128-bit cross product is needed.
template <class Spec>
inline void BindDecimal(Spec &s, uint64_t upper, uint64_t lower, uint8_t scale) {
    __extension__ typedef unsigned __int128 Wide;
    Wide base = 1;
    for (unsigned i = 0; i < scale; ++i) base *= 10;
    Wide left = (static_cast<Wide>(upper) << 64u) | lower, right = base - left;
    uint64_t a = 0, b = 1, c = 1, d = 1;
    while (left && right && b + d <= UINT32_MAX) {
        if (left >= right) {
            const uint64_t room = (UINT32_MAX - b) / d;
            const Wide run = left / right;
            const uint64_t k = run < room ? static_cast<uint64_t>(run) : room;
            a += k * c;
            b += k * d;
            left -= k * right;
        } else {
            const uint64_t room = (UINT32_MAX - d) / b;
            const Wide run = right / left;
            const uint64_t k = run < room ? static_cast<uint64_t>(run) : room;
            c += k * a;
            d += k * b;
            right -= k * left;
        }
    }
    if (!left) { c = a; d = b; }
    s.quantile_q = static_cast<double>(c) / static_cast<double>(d);
    // A small power-of-two denominator keeps both n*q and n-n*q exact
    // in binary64. Those fractions can use the ordinary multi-point kernel.
    if (scale <= 28u && d <= (1u << 21u) && (d & (d - 1u)) == 0) return;
    s.order_col_idx = static_cast<uint32_t>(d);
    s._pad[0] = 1u;
    s._pad[1] = scale;
}

} // namespace quantile
} // namespace common
} // namespace tenzza
#undef TENZZA_RANK_HD
