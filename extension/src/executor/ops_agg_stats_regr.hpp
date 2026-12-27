// SPDX-License-Identifier: Apache-2.0
// Internal GPU statistical & regression aggregate executors (SKEWNESS, KURTOSIS,
// KURTOSIS_POP, MAD, REGR_COUNT/AVGX/AVGY/SXX/SYY/SXY/SLOPE/INTERCEPT/R2) (strict -std=c++11).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_sort_api.h"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

DeviceColumn RunSkewOrKurtosisOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const DeviceColumn &dense_gid, uint64_t total_groups,
                                    bool is_ungrouped, const BoundAggregateExpression &ba,
                                    const std::string &lname);
DeviceColumn RunMadOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                         const DeviceColumn &dense_gid, uint64_t total_groups, bool is_ungrouped,
                         const BoundAggregateExpression &ba);
DeviceColumn RunRegressionAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const DeviceColumn &dense_gid, uint64_t total_groups,
                                   bool is_ungrouped, const BoundAggregateExpression &ba,
                                   const std::string &lname);

} // namespace tenzza
} // namespace duckdb
