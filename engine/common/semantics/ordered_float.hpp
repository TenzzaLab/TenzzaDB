// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// DuckDB 1.3.0 sum_helpers.hpp, sum.cpp, avg.cpp and product.cpp.
// The sorted aggregate updates a single state in ORDER BY order, then
// finalizes it directly. An ordinary parallel Kahan aggregate combines
// partial states first, which can change even a one-partial result.
#pragma once

#include <cstdint>
#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
#include "../port/gpu_qualifiers.hpp"
#include <cfloat>
#include <cmath>
#endif

namespace tenzza {
namespace common {
namespace ordered_float {

// Private TenzzaAggSpec::agg_op values for already sorted inputs.
enum Kind : int32_t {
    None = 0, Sum = 0x4f460001, Avg, FSum, FAvg, Product,
    VarSamp, VarPop, StddevSamp, StddevPop,
    CovarSamp, CovarPop, Corr, AvgX, AvgY, Sxx, Syy, Sxy, Slope, Intercept, R2
};

#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
TENZZA_HD
#endif
inline constexpr bool Paired(int32_t op) { return op >= CovarSamp && op <= R2; }

#if __cplusplus >= 201703L || defined(__CUDACC__) || defined(__HIPCC__)
TENZZA_HD inline bool Supported(int32_t op) { return op >= Sum && op <= R2; }
TENZZA_HD inline bool Statistical(int32_t op) { return op >= VarSamp && op <= R2; }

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

// DuckDB 1.3.0 STDDevBaseOperation, CovarOperation and REGR_*. Preserve
// the two separate roundings of a product followed by addition.
struct Statistics {
    double mx, my, xx, yy, xy, sx, sy;

    TENZZA_HD static double Multiply(double a, double b) {
        const volatile double p = a * b;
        return p;
    }

    // Arguments follow SQL order (y, x). n counts accepted rows including
    // this one. The covariance uses the old X mean and the new Y mean.
    TENZZA_HD void Update(int32_t op, double n, double y, double x) {
        const double dy = y - my;
        my += dy / n;
        yy += Multiply(y - my, dy);
        if (!Paired(op)) return;
        const double dx = x - mx;
        mx += dx / n;
        xx += Multiply(x - mx, dx);
        xy += Multiply(dx, y - my);
        sx += x;
        sy += y;
    }

    struct Result {
        double value;
        bool valid, overflow;
    };
    TENZZA_HD static bool Finite(double x) { return x >= -DBL_MAX && x <= DBL_MAX; }

    TENZZA_HD Result Finalize(int32_t op, double n) const {
        const Result null_result{0.0, false, false}, error{0.0, false, true};
        const bool sample = op == VarSamp || op == StddevSamp || op == CovarSamp;
        if (n == 0 || (sample && n == 1)) return null_result;
        if (!Paired(op)) {
            const double var = n > 1 ? yy / (sample ? n - 1 : n) : 0;
            const double value = op == StddevSamp || op == StddevPop ? ::sqrt(var) : var;
            return {value, true, !Finite(value)};
        }
        if (op == AvgX || op == AvgY) return {(op == AvgX ? sx : sy) / n, true, false};
        const double cov = xy / (sample ? n - 1 : n);
        if (op == CovarPop || op == CovarSamp) return {cov, true, false};
        if (op == Sxy) return {n * cov, true, false};
        const double vx = n > 1 ? xx / n : 0;
        const double vy = n > 1 ? yy / n : 0;
        if (op == Sxx || op == Syy) {
            const double var = op == Sxx ? vx : vy;
            return {n * var, true, !Finite(var)};
        }
        if (!Finite(vx)) return error;
        if (op == Slope || op == Intercept) {
            const double slope = vx != 0 ? cov / vx : NAN;
            if (op == Slope) return {slope, true, false};
            if (slope != slope) return null_result;
            return {sy / n - Multiply(slope, sx / n), true, false};
        }
        if (op == R2) {
            if (vx == 0) return null_result;
            if (!Finite(vy)) return error;
            if (vy == 0) return {1.0, true, false};
        }
        const double dx = ::sqrt(vx), dy = ::sqrt(vy);
        if (!Finite(dx) || !Finite(dy)) return error;
        const double denom = dx * dy;
        const double corr = denom != 0 ? cov / denom : NAN;
        return {op == R2 ? corr * corr : corr, true, false};
    }
};
#endif

} // namespace ordered_float
} // namespace common
} // namespace tenzza
