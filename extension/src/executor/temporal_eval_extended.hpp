// SPDX-License-Identifier: Apache-2.0
// Extended temporal expression validation and deterministic GPU evaluation helpers.
// Strict -std=c++11.
#pragma once

#include "executor/expr_eval.hpp"
#include "plan/expr_exec_plan.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

bool ValidateDateTruncForExec(const BoundFunctionExpression &fn, std::string &fail_reason);
bool ValidateTimeBucketForExec(const BoundFunctionExpression &fn, bool &matched,
                               std::vector<size_t> &child_indices_to_validate, std::string &fail_reason);
bool EvalExtendedTemporalFunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                       const BoundFunctionExpression &fn, const std::string &lname,
                                       ExprLoweringSite site, DeviceColumn &out_col,
                                       const CompiledExprNode *compiled_opt = nullptr);
bool EvalKeyEncodedTemporalExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundFunctionExpression &fn, const std::string &lname,
                                    ExprLoweringSite site, DeviceColumn &out_col,
                                    const CompiledExprNode &node);

} // namespace tenzza
} // namespace duckdb
