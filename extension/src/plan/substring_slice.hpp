// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor_state.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

namespace duckdb {
namespace tenzza {

// DuckDB 1.3 replaces the built-in callback when statistics prove ASCII.
// That implementation clamps the starting point *before* applying length.
// Probe the bound std::function directly via operator() (zero RTTI / zero cross-DSO
// typeid comparison) after guarding against stateful or non-builtin UDFs:
//   - 3-arg ('a', -2, 1):         SubstringASCII -> "a", SubstringUnicode -> ""
//   - 2-arg ('a', -4294967296LL): SubstringASCII -> "a", SubstringUnicode -> ""
inline bool SubstringClampsStart(const BoundFunctionExpression &fn) {
    const size_t arity = fn.children.size();
    if ((arity != 2u && arity != 3u) || !fn.function.function ||
        fn.function.init_local_state || fn.bind_info ||
        fn.function.bind || fn.function.bind_extended ||
        fn.function.function_info || fn.function.statistics == nullptr ||
        fn.function.stability != FunctionStability::CONSISTENT ||
        fn.function.varargs.id() != LogicalTypeId::INVALID ||
        fn.function.arguments.size() != arity ||
        fn.function.return_type.id() != LogicalTypeId::VARCHAR ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    for (size_t i = 0u; i < arity; ++i) {
        const LogicalTypeId expected_type =
            (i == 0u) ? LogicalTypeId::VARCHAR : LogicalTypeId::BIGINT;
        if (!fn.children[i] || fn.children[i]->return_type.id() != expected_type ||
            fn.function.arguments[i].id() != expected_type) {
            return false;
        }
    }
    try {
        DataChunk chunk;
        vector<LogicalType> arg_types;
        arg_types.reserve(arity);
        arg_types.push_back(LogicalType::VARCHAR);
        arg_types.push_back(LogicalType::BIGINT);
        if (arity == 3u) {
            arg_types.push_back(LogicalType::BIGINT);
        }
        chunk.Initialize(Allocator::DefaultAllocator(), arg_types, 1u);
        FlatVector::GetData<string_t>(chunk.data[0])[0] = string_t("a", 1u);
        if (arity == 3u) {
            FlatVector::GetData<int64_t>(chunk.data[1])[0] = -2LL;
            FlatVector::GetData<int64_t>(chunk.data[2])[0] = 1LL;
        } else {
            FlatVector::GetData<int64_t>(chunk.data[1])[0] = -4294967296LL;
        }
        chunk.SetCardinality(1u);

        Vector result(LogicalType::VARCHAR, 1u);
        ExpressionExecutorState root_state;
        ExpressionState expr_state(fn, root_state);
        fn.function.function(chunk, expr_state, result);

        const Value val = result.GetValue(0u);
        return !val.IsNull() && val.type().id() == LogicalTypeId::VARCHAR &&
               StringValue::Get(val) == "a";
    } catch (...) {
        return false;
    }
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
