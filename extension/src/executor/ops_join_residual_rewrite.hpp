// SPDX-License-Identifier: Apache-2.0
// Algebraic join rewrites for skewed residual SEMI/ANTI/MARK joins and
// disjunctive OR equi-joins (eliminating O(P * chain_len) and O(P * B) scans).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO Try* decls (SC-19a).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"

namespace duckdb {
namespace tenzza {

// Exact inclusion-exclusion zero-materialization 64-bit COUNT(*) over disjunctive
// INNER ANY_JOIN (`E_0 OR ... OR E_{m-1}`, m in [2..4] pure equi-branches).
bool ExecuteDisjunctiveInnerCountStarOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                           DeviceTable &out_table);

} // namespace tenzza
} // namespace duckdb
