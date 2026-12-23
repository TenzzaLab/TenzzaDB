// SPDX-License-Identifier: Apache-2.0
// Native GPU executors for extended relational operators and statistical/regression/top-k
// aggregates (strict -std=c++11):
//   1. POSITIONAL JOIN (`LOGICAL_POSITIONAL_JOIN`)
//   2. LIMIT ... PERCENT (exact DuckDB 1.3.0 truncation + range validation)
//   3. ASOF JOIN residual predicate filtering (INNER / LEFT / RIGHT / FULL)
//   4. Statistical & regression aggregates: SKEWNESS, KURTOSIS, KURTOSIS_POP, MAD,
//      REGR_COUNT, REGR_AVGX, REGR_AVGY, REGR_SXX, REGR_SYY, REGR_SXY, REGR_SLOPE,
//      REGR_INTERCEPT, REGR_R2
//   5. Top-k LIST aggregates: MIN(x, k), MAX(x, k), ARG_MIN(v, o, k), ARG_MAX(v, o, k)
//   6. Ordered ARG_MIN/ARG_MAX(v, o ORDER BY ...), descending multi-point QUANTILE_CONT /
//      QUANTILE_DISC, and MODE(INTERVAL).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "tenzza_join_api.h"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

// Executes LOGICAL_POSITIONAL_JOIN 100% on GPU by padding the shorter side with NULLs.
DeviceTable ExecutePositionalJoinNode(ExecRuntimeState &state, const ExecNode &node);

// Executes percentage / expression LIMIT (+ optional OFFSET) 100% on GPU with exact
// DuckDB 1.3.0 `PhysicalLimitPercent` truncation and out-of-range semantics.
DeviceTable ExecuteLimitPercentNode(ExecRuntimeState &state, const ExecNode &node);

// Executes ASOF JOIN (INNER / LEFT / RIGHT / FULL) with a residual predicate on GPU,
// matching DuckDB 1.3.0 `PhysicalAsOfJoin::ResolveComplexJoin` semantics exactly.
DeviceTable ExecuteAsofJoinWithResidualOnGpu(ExecRuntimeState &state, const ExecNode &node,
                                             const DeviceTable &lhs_table,
                                             const DeviceTable &rhs_table,
                                             TenzzaJoinKind join_kind,
                                             const TenzzaTableDesc &build_desc,
                                             const TenzzaTableDesc &probe_desc,
                                             TenzzaAsofJoinPlanDesc &aplan);

// Returns true iff `ba` is handled by `RunSingleRelationalExtAggOnGpu` (SKEWNESS, KURTOSIS,
// KURTOSIS_POP, MAD, REGR_*, 2-arg MIN/MAX(x, k), 3-arg ARG_MIN/MAX(v, o, k),
// ARG_MIN/MAX(v, o ORDER BY ...), descending multi-point QUANTILE_*, or MODE(INTERVAL)).
bool IsRelationalExtAggregate(const BoundAggregateExpression &ba);

// Executes a single `IsRelationalExtAggregate` expression over compacted `input` grouped by
// 0-based `dense_gid` in `[0 .. total_groups - 1]` (or ungrouped when `is_ungrouped`).
DeviceColumn RunSingleRelationalExtAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                            const DeviceColumn &dense_gid, uint64_t total_groups,
                                            bool is_ungrouped,
                                            const BoundAggregateExpression &ba);

} // namespace tenzza
} // namespace duckdb
