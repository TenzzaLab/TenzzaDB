// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Dynamic temporal unit changes are licensed under LicenseRef-MITNAR-1.0.
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// Original CASE checks: Apache-2.0. Selection policy: MITNAR-1.0, TenzzaLab 2026.
#pragma once

#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

namespace duckdb {
namespace tenzza {
namespace condition_policy {

inline bool IsConstPatternRegexpPred(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = expr.Cast<BoundFunctionExpression>();
    const std::string n = CanonicalFuncName(fn);
    if (n != "regexp_matches" && n != "regexp_full_match") return false;
    if (fn.children.size() < 2u || fn.children.size() > 3u || !fn.children[0] || !fn.children[1]) {
        return false;
    }
    if (fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    if (fn.children.size() == 3u &&
        (!fn.children[2] || fn.children[2]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT)) {
        return false;
    }
    return true;
}

inline bool ExprCanThrowIgnoringConstRegexp(const Expression &expr) {
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (IsConstPatternRegexpPred(expr)) {
            return ExprCanThrowIgnoringConstRegexp(*fn.children[0]);
        }
        if (fn.function.errors == FunctionErrors::CAN_THROW_RUNTIME_ERROR) return true;
    } else if (cls == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr.Cast<BoundCastExpression>();
        if (!cast.child) return true;
        const auto &child_type = cast.child->return_type;
        if (cast.return_type.id() != child_type.id() &&
            LogicalType::ForceMaxLogicalType(cast.return_type, child_type) == child_type.id()) {
            return true;
        }
    }
    bool can_throw = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!can_throw && ExprCanThrowIgnoringConstRegexp(child)) can_throw = true;
    });
    return can_throw;
}

// Some DuckDB 1.3 functions can still fail on device even when their bound
// expression omits the error annotation. Keep that knowledge in the planner.
inline bool NeedsDeviceCheck(const Expression &expr) {
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string n = CanonicalFuncName(fn);
        if ((n == "regexp_matches" || n == "regexp_full_match") &&
            !IsConstPatternRegexpPred(expr)) {
            return true;
        }
        static const char *const checked[] = {
            "error", "like_escape", "not_like_escape", "ilike_escape", "not_ilike_escape", "chr", "lpad",
            "rpad", "hamming", "jaccard", "damerau_levenshtein", "decode", "from_hex", "from_base64",
            "unbin", "url_decode", "to_base", "repeat", "log2", "sin", "cos", "tan", "asin", "acos",
            "atan", "atan2", "degrees", "radians", "acosh", "atanh", "cot", "gamma", "lgamma",
            "factorial", "gcd", "lcm", "make_date", "make_time", "make_timestamp", "make_timestamp_ns",
            "make_timestamptz", "strptime", "epoch_ms", "date_diff", "datediff", "date_sub", "datesub"};
        for (const auto *name : checked) if (n == name) return true;
        if ((plan::detail::IsDatePartFuncName(n) || n == "date_trunc" || n == "datetrunc") &&
            (fn.children.empty() || !fn.children[0] ||
             !plan::detail::IsConstVarcharUnitExpr(*fn.children[0]))) {
            return true;
        }
        const auto type = expr.return_type.id();
        if (n == "-" && (type == LogicalTypeId::INTERVAL || type == LogicalTypeId::TIMESTAMP ||
                         type == LogicalTypeId::TIMESTAMP_TZ)) return true;
        if ((n == "+" || n == "-" || n == "*" || n == "abs") &&
            (expr.return_type.IsIntegral() || type == LogicalTypeId::DECIMAL)) return true;
    } else if (cls == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr.Cast<BoundCastExpression>();
        if (!cast.child) return true;
        const auto &src = cast.child->return_type;
        const auto &dst = cast.return_type;
        if (TryCastMayThrow(src, dst)) return true;
        if (!cast.try_cast && src != dst) {
            // A common supertype need not be either operand, notably for
            // signed and unsigned integers with the same physical width.
            if (src.id() == LogicalTypeId::VARCHAR || dst.id() == LogicalTypeId::DECIMAL ||
                (dst.IsIntegral() && !ast_analysis::IsLosslessIntWidening(src, dst, true))) return true;
            expr_cast::Domain domain;
            if (src.id() == LogicalTypeId::DATE && GpuCastDomain(dst, domain) &&
                domain >= expr_cast::SECONDS && domain <= expr_cast::NANOS) return true;
        }
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found) found = NeedsDeviceCheck(child);
    });
    return found;
}

inline bool NeedsActiveRows(const Expression &expr) {
    return expr.IsVolatile() || ExprCanThrowIgnoringConstRegexp(expr) || NeedsDeviceCheck(expr);
}

} // namespace condition_policy
} // namespace tenzza
} // namespace duckdb
