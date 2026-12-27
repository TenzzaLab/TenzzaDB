// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original CASE checks: Apache-2.0. Selection policy: MITNAR-1.0, TenzzaLab 2026.
#pragma once

#include "plan/func_alias_canonical.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

namespace duckdb {
namespace tenzza {
namespace condition_policy {

// Some DuckDB 1.3 functions can still fail on device even when their bound
// expression omits the error annotation. Keep that knowledge in the planner.
inline bool NeedsDeviceCheck(const Expression &expr) {
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const std::string n = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
        static const char *const checked[] = {
            "error", "like_escape", "not_like_escape", "ilike_escape", "not_ilike_escape", "chr", "lpad",
            "rpad", "log2", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "degrees", "radians", "epoch_ms"};
        for (const auto *name : checked) if (n == name) return true;
        const auto type = expr.return_type.id();
        if (n == "-" && (type == LogicalTypeId::INTERVAL || type == LogicalTypeId::TIMESTAMP ||
                         type == LogicalTypeId::TIMESTAMP_TZ)) return true;
        if ((n == "+" || n == "-" || n == "*" || n == "abs") &&
            (expr.return_type.IsIntegral() || type == LogicalTypeId::DECIMAL)) return true;
    } else if (cls == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr.Cast<BoundCastExpression>();
        if (!cast.try_cast && cast.child && (cast.child->return_type.id() == LogicalTypeId::VARCHAR ||
                                             cast.return_type.id() == LogicalTypeId::DECIMAL)) return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found) found = NeedsDeviceCheck(child);
    });
    return found;
}

inline bool NeedsActiveRows(const Expression &expr) {
    return expr.IsVolatile() || expr.CanThrow() || NeedsDeviceCheck(expr);
}

} // namespace condition_policy
} // namespace tenzza
} // namespace duckdb
