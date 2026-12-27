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

// Executes algebraic join rewrites dispatched from JoinSinkProbeOperator:
//   1. Disjunctive OR equi-join decomposition (O(P + B) hash branches).
//   2. Extremal / Distinct-2 build reduction for residual SEMI/ANTI/MARK joins.
//   3. Build-tuple deduplication for multi-term residual SEMI/ANTI/MARK joins.
bool ExecuteJoinAlgebraicRewrite(ExecRuntimeState &state, const ExecNode &node,
                                 const DeviceTable &lhs_table,
                                 const DeviceTable &rhs_table,
                                 const LateProbePayloadOverride *late_override,
                                 DeviceTable &out_table);

// Exact inclusion-exclusion zero-materialization 64-bit COUNT(*) over disjunctive
// INNER ANY_JOIN (`E_0 OR ... OR E_{m-1}`, m in [2..4] pure equi-branches).
bool ExecuteDisjunctiveInnerCountStarOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                           DeviceTable &out_table);

} // namespace tenzza
} // namespace duckdb
