// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU expression evaluator (E1..E4 + S1..S5) and shared internal
// runtime state / operator dispatch declarations for TcrFragmentExecutor.
// Strict -std=c++11.
#pragma once

#include "planner/expr_program_lowerer.hpp"
#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_fragment_executor.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tqex {

// Shared per-execution runtime context passed across modular operator executors.
struct TcrExecRuntimeState {
    ExecutionContext &exec_ctx;
    int32_t device_id;
    std::string forced_variant;
    TcrExecutionStats &stats;
    TqexClientContextState *hook_state;
    std::vector<const TcrDeviceTable *> delim_stack;
    std::unordered_map<idx_t, TcrDeviceTable> cte_tables;

    TcrExecRuntimeState(ExecutionContext &ctx, int32_t dev_id, const std::string &forced,
                        TcrExecutionStats &st, TqexClientContextState *hs)
        : exec_ctx(ctx),
          device_id(dev_id),
          forced_variant(forced),
          stats(st),
          hook_state(hs) {}

    void RecordVariant(const std::string &variant_id, const std::string &operator_family);
    void RecordKernelLaunch(uint64_t count = 1ULL);
};

// Mandatory fail-closed non-binary VARCHAR collation guards.
void CheckNonBinaryCollationInTypeOrThrow(const LogicalType &type);
void CheckNonBinaryCollationOrThrow(const Expression &expr);

// Returns true iff `expr` contains a DuckDB scalar `error(...)` call anywhere in its subtree.
bool ExprContainsErrorFunction(const Expression &expr);

// Evaluates a single DuckDB bound expression on a GPU TcrDeviceTable, returning a GPU column.
TcrDeviceColumn EvaluateExprOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                  const Expression &expr,
                                  ExprLoweringSite site = ExprLoweringSite::PROJECTION);

// Evaluates a conjunction of predicates (empty list -> all-true BOOL column) on GPU.
TcrDeviceColumn EvaluateConjunctionOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates,
                                         ExprLoweringSite site = ExprLoweringSite::WHERE_FILTER);

// Casts a GPU column to `target_type` (including exact DECIMAL scale rescaling on GPU).
TcrDeviceColumn CastColumnOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src,
                                const LogicalType &target_type);

// Divides a GPU F64 column by 10.0^scale (used for DECIMAL AVG/SUM_F64 outputs).
TcrDeviceColumn ScaleDecimalF64OnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src_f64,
                                     uint8_t scale);

// Executes a pre-built TqexExprProgramDesc on GPU via E3 (VM) or E4 (Microtile).
TcrDeviceColumn RunCompiledProgramOnGpu(TcrExecRuntimeState &state,
                                        const TqexExprProgramDesc &prog,
                                        const std::vector<const TcrDeviceColumn *> &inputs,
                                        const LogicalType &out_logical_type,
                                        TqexExprVariantHint hint = TQEX_EXPR_VARIANT_AUTO);

// Attempts to lower a join residual predicate into an inline TqexExprProgramDesc over
// combined inputs [0..B-1] = build_table, [B..B+P-1] = probe_table.
bool TryLowerJoinResidualProgram(const Expression &predicate, const TcrDeviceTable &build_table,
                                 const TcrDeviceTable &probe_table,
                                 TqexExprProgramDesc &prog_out);

// Recursive tree entrypoint (implemented in tcr_fragment_executor.cpp).
TcrDeviceTable ExecuteTcrExecNode(TcrExecRuntimeState &state, const TcrExecNode &node);

// Core unary/scan/agg/sort operators (implemented in tcr_fragment_ops_a.cpp).
TcrDeviceTable ExecuteScanNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteFilterNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteProjectionNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteAggregateNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteSortOrTopNNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteLimitNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteDistinctNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable DeduplicateTableOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                     const std::vector<idx_t> &key_col_indices);

// Join, correlated delim, CTE, window, and set-op operators (implemented in tcr_fragment_ops_b.cpp).
TcrDeviceTable ExecuteJoinNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteDelimJoinNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteDelimGetNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteMaterializedCteNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteCteRefNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteWindowNode(TcrExecRuntimeState &state, const TcrExecNode &node);
TcrDeviceTable ExecuteSetOpNode(TcrExecRuntimeState &state, const TcrExecNode &node);

} // namespace tqex
} // namespace duckdb
