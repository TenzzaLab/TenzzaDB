#pragma once

#include "executor/expr_eval.hpp"
#include "plan/expr_exec_plan.hpp"
#include "tenzza_setop_api.h"

namespace duckdb {
class Connection;
class BoundFunctionExpression;

namespace tenzza {

void RegisterM6LongTailFunctions(const Connection &con);
bool EvalM6JsonOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out, const CompiledExprNode *compiled_opt = nullptr);
bool EvalM6TzdbOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out, const CompiledExprNode *compiled_opt = nullptr);
bool EvalM6VectorOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out, const CompiledExprNode *compiled_opt = nullptr);

struct M6VectorMatches { DeviceBuffer row_ids; DeviceBuffer scores; uint64_t count = 0; };

bool ExecuteM6VectorSearchOnGpu(const DeviceColumn &vectors, const TenzzaVectorSearchSpec &spec,
                                const TenzzaIvfPqParams *ann, M6VectorMatches &matches);

}
}
