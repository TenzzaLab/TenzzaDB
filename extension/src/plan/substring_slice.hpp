// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/function/scalar/string_functions.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

namespace duckdb {
namespace tenzza {

// DuckDB 1.3 replaces the built-in callback when statistics prove ASCII.
// That implementation clamps the starting point *before* applying length.
// Preserve the bound semantics even for ASCII rows in a Unicode column.
inline bool SubstringClampsStart(const BoundFunctionExpression &fn) {
    typedef void (*Callback)(DataChunk &, ExpressionState &, Vector &);
    static const auto builtins = SubstringFun::GetFunctions();
    const auto bound = fn.function.function.target<Callback>();
    if (!bound) return false;
    for (const auto &builtin : builtins.functions) {
        if (fn.function.statistics == builtin.statistics && fn.function.Equal(builtin)) {
            const auto unicode = builtin.function.target<Callback>();
            return unicode && *bound != *unicode;
        }
    }
    return false;
}

// The slice descriptor reserves negative lengths for the two-argument form.
// Translate a backward Unicode slice to its equivalent forward interval.
// For row-dependent clamping or errors use the checked dynamic GPU operator.
inline bool NormalizeSubstringSlice(const BoundFunctionExpression &fn, int64_t &pos, int64_t &len) {
    const int64_t lo = -4294967296LL, hi = 4294967295LL;
    if (pos < lo || pos > hi) return false;
    if (fn.children.size() == 2u) {
        if (pos == lo) return false; // The implicit UINT32_MAX length may end before the last character.
        len = -1;
        return true;
    }
    if (len < lo || len > hi) return false;
    const bool clamp_changes_slice = (pos < 0 && len > 0 && len < -pos) || (pos > 1 && len < 0);
    if (clamp_changes_slice && SubstringClampsStart(fn)) return false;
    if (len < 0) {
        const int64_t end = pos;
        if (pos >= 0) {
            pos = end + len > 1 ? end + len : 1;
            len = end > pos ? end - pos : 0;
        } else {
            if (pos + len < lo || -len > hi) return false;
            pos += len;
            len = -len;
        }
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
