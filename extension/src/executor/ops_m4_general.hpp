// SPDX-License-Identifier: Apache-2.0
// M4 Tier-1 General GPU Operator Executors (strict -std=c++11).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "plan/expr_exec_plan.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_join_api.h"
#include "tenzza_string_api.h"
#include "tenzza_window_api.h"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// 1. 2-Pass Variable-Length Unicode Case & 2. Unified GPU NFA Regex
bool EvalUnicodeCase2PassOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col, bool to_upper,
                               const LogicalType &out_ltype, DeviceColumn &out_col);
bool ValidateRegexNfaWithEngine(const std::string &pattern, const std::string *rewrite_or_null,
                                const std::string &options, TenzzaRegexNfaMode mode, int32_t group_idx);
bool EvalM4RegexNfaOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                         ExprLoweringSite site, DeviceColumn &out_col, const CompiledExprNode *compiled_opt = nullptr);
inline bool TryEvalRegexNfaOnGpu(ExecRuntimeState &s, const DeviceTable &in, const BoundFunctionExpression &fn, ExprLoweringSite si, DeviceColumn &out) { return EvalM4RegexNfaOnGpu(s, in, fn, si, out); } // ZT-TEMP-ALIAS

// 3. Standard SQL Window & 4. General Aggregate
DeviceColumn ExecuteM4GeneralWindowExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const BoundWindowExpression &wexpr, TenzzaWindowFunc func_kind,
                                             TenzzaWindowFrameKind frame_kind, const TenzzaWindowExtFrameSpec &ext_frame_in);
bool IsM4GeneralAggOp(TenzzaAggOpKind op);
bool NodeHasM4GeneralAggregates(const ExecNode &node);
DeviceTable ExecuteM4GeneralAggregateOnInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input);
DeviceTable ExecuteM4GeneralAggregateNode(ExecRuntimeState &state, const ExecNode &node, DeviceTable *precomputed_input_or_null = nullptr);

// 5. Sort-Merge Range Join (J7) & ASOF JOIN (J8)
bool ExecuteRangeSortMergeJoinOnGpu(ExecRuntimeState &state, const DeviceTable &build_src, const DeviceTable &probe_src,
                                    const TenzzaTableDesc &build_desc, const TenzzaTableDesc &probe_desc,
                                    const TenzzaJoinPlanDesc &plan, uint64_t init_cap_pairs,
                                    DeviceBuffer &d_probe_ids, DeviceBuffer &d_build_ids, TenzzaJoinResultDesc &res_out);
inline bool TryExecuteRangeSortMergeJoinOnGpu(ExecRuntimeState &s, const DeviceTable &b, const DeviceTable &p, const TenzzaTableDesc &bd, const TenzzaTableDesc &pd, const TenzzaJoinPlanDesc &pl, uint64_t cap, DeviceBuffer &pi, DeviceBuffer &bi, TenzzaJoinResultDesc &res) { return ExecuteRangeSortMergeJoinOnGpu(s, b, p, bd, pd, pl, cap, pi, bi, res); } // ZT-TEMP-ALIAS
DeviceTable ExecuteAsofJoinNode(ExecRuntimeState &state, const ExecNode &node);

} // namespace tenzza
} // namespace duckdb
