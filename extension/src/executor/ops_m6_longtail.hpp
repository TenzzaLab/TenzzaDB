#pragma once

#include "executor/expr_eval.hpp"
#include "tenzza_setop_api.h"

namespace duckdb {
class Connection;
class BoundFunctionExpression;

namespace tenzza {

void RegisterM6LongTailFunctions(const Connection &con);

bool TryEvalM6JsonOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                        const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out);
bool TryEvalM6TzdbOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                        const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out);
bool TryEvalM6VectorOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                          const BoundFunctionExpression &fn, ExprLoweringSite site, DeviceColumn &out);

struct M6VectorMatches {
    DeviceBuffer row_ids;
    DeviceBuffer scores;
    uint64_t count = 0;
};

bool TryM6VectorSearchOnGpu(const DeviceColumn &vectors, const TenzzaVectorSearchSpec &spec,
                            const TenzzaIvfPqParams *ann, M6VectorMatches &matches);

}
}
