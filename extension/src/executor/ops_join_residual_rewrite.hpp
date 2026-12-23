// SPDX-License-Identifier: Apache-2.0
// Algebraic join rewrites for skewed residual SEMI/ANTI/MARK joins and
// disjunctive OR equi-joins (eliminating O(P * chain_len) and O(P * B) scans).
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"

namespace duckdb {
namespace tenzza {

// Attempts algebraic join rewrites before core/spec hash-join dispatch:
//   1. Extremal / Distinct-2 build reduction for SEMI/ANTI/RIGHT_SEMI/RIGHT_ANTI/MARK
//      joins with >=1 equi-key and a single comparison residual (<, <=, >, >=, <>),
//      collapsing build chain length to <= 1 via single-pass GPU GROUP BY MIN/MAX
//      (with exact 3-valued NULL preservation for MARK).
//   2. General build-tuple deduplication for multi-term residual SEMI/ANTI/MARK joins
//      on large skewed builds.
//   3. Disjunctive OR equi-join decomposition (p.k1 = b.k1 OR p.k2 = b.k2 [OR ...])
//      for SEMI/ANTI/RIGHT_SEMI/RIGHT_ANTI/MARK/INNER/LEFT/RIGHT joins into O(P + B)
//      hash-join branches with exact duplicate-free and 3-valued NULL semantics.
//
// Returns true and populates `out_table` iff a rewrite handled the join completely.
// Returns false cleanly (without modifying inputs) to proceed with standard execution.
bool TryExecuteJoinAlgebraicRewrite(ExecRuntimeState &state, const ExecNode &node,
                                    const DeviceTable &lhs_table,
                                    const DeviceTable &rhs_table,
                                    const LateProbePayloadOverride *late_override,
                                    DeviceTable &out_table);

// Exact inclusion-exclusion zero-materialization 64-bit COUNT(*) over disjunctive
// INNER ANY_JOIN (`E_0 OR ... OR E_{m-1}`, m in [2..4] pure equi-branches).
// Evaluates LHS and RHS once and runs `2^m - 1` zero-mat equi-join COUNT(*) probes.
bool TryExecuteDisjunctiveInnerCountStarOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                              DeviceTable &out_table);

} // namespace tenzza
} // namespace duckdb
