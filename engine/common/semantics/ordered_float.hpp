// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// DuckDB 1.3.0 sum_helpers.hpp, sum.cpp, avg.cpp and product.cpp.
// The sorted aggregate updates a single state in ORDER BY order, then
// finalizes it directly. An ordinary parallel Kahan aggregate combines
// partial states first, which can change even a one-partial result.
#pragma once

#include <cstdint>
#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
#include "../port/gpu_qualifiers.hpp"
#endif

namespace tenzza {
namespace common {
namespace ordered_float {

// Private TenzzaAggSpec::agg_op values for already sorted inputs.
enum Kind : int32_t { None = 0, Sum = 0x4f460001, Avg, FSum, FAvg, Product };

#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
TENZZA_HD inline bool Supported(int32_t op) { return op >= Sum && op <= Product; }

struct State {
    double value, error;

    TENZZA_HD void Add(double x) {
        const double diff = x - error;
        const double next = value + diff;
        error = (next - value) - diff;
        value = next;
    }

    TENZZA_HD void Update(int32_t op, double x) {
        if (op == Sum || op == Avg) value += x;
        else if (op == Product) value *= x;
        else Add(x);
    }

    // n > 0. Preserve IEEE signed zero in the quotient and the product.
    TENZZA_HD double FinalizeOrdered(int32_t op, double n) const {
        if (op == Avg) return value / n;
        if (op == FAvg) return value / n + error / n;
        return value;
    }

    TENZZA_HD double Finalize(bool average, double n) const {
        State merged{};
        merged.Add(value);
        merged.Add(error);
        return merged.FinalizeOrdered(average ? FAvg : FSum, n);
    }
};
#endif

} // namespace ordered_float
} // namespace common
} // namespace tenzza
