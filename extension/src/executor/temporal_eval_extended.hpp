// SPDX-License-Identifier: Apache-2.0
// Extended temporal expression validation and recursive GPU evaluation helpers.
// Strict -std=c++11.
#pragma once

#include "executor/expr_eval.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Validates DATE_TRUNC(unit, temporal) consistently across planner and executor,
// including microsecond/millisecond/decade/century/millennium and TIMESTAMPTZ TZDB availability.
bool ValidateDateTruncForExec(const BoundFunctionExpression &fn, std::string &fail_reason);

// Checks whether `fn` is a supported TIME_BUCKET(const_interval, date|ts[, origin|const_offset]).
// If `matched` is set true, the caller should validate only the non-constant-interval children
// (whose indices are returned in `child_indices_to_validate`).
bool ValidateTimeBucketForExec(const BoundFunctionExpression &fn, bool &matched,
                               std::vector<size_t> &child_indices_to_validate,
                               std::string &fail_reason);

// Evaluates extended temporal functions (DATE - DATE, DATE +/- INT, extended EXTRACT/DATE_PART,
// extended DATE_TRUNC, generalized DATE_DIFF, LAST_DAY, TIME_BUCKET) when recursive GPU evaluation
// is triggered by a child expression.
bool TryEvalExtendedTemporalFunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const BoundFunctionExpression &fn,
                                          const std::string &lname, ExprLoweringSite site,
                                          DeviceColumn &out_col);

} // namespace tenzza
} // namespace duckdb
