// SPDX-License-Identifier: Apache-2.0
// Native GPU Extended Window Execution (F9):
//   - Bounded ROWS frames, FIRST_VALUE / LAST_VALUE, and mixed bounded/unbounded windows
//   - Memory-bounded partitioned QUALIFY filter (`FILTER -> [PROJ*] -> WINDOW`)
// Strict -std=c++11; ZERO static estimates (SC-19b); ZERO non-alias Try* decls (SC-19a).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "tenzza_window_api.h"

namespace duckdb {
namespace tenzza {

void BindWindowAverageScale(const DeviceTable &work, const TenzzaWindowSpec &spec,
                            std::vector<TenzzaColumnView> &views);

DeviceTable ExecuteWindowExtNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                                          const PhysicalNodePlan *plan_opt = nullptr, bool force_partitioned = false);

// Memory-bounded partitioned QUALIFY filter (`FILTER -> [PROJ*] -> WINDOW`).
bool ExecutePartitionedQualifyFilterNode(ExecRuntimeState &state, const ExecNode &filter_node,
                                         DeviceTable &out_table,
                                         const PhysicalNodePlan *plan_opt = nullptr);

} // namespace tenzza
} // namespace duckdb
