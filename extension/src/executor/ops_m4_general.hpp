// SPDX-License-Identifier: Apache-2.0
// M4 Tier-1 General GPU Operator Executors (strict -std=c++11):
//   1. 2-Pass Variable-Length Unicode UPPER / LOWER (`tenzza_string_unicode_case_2pass`)
//   2. Unified PikeVM / Thompson NFA Regex (`tenzza_string_regex_nfa_{validate,eval}`)
//   3. 100% Standard SQL Window (`tenzza_window_eval_general`: bounded RANGE/GROUPS,
//      EXCLUDE {CURRENT ROW, GROUP, TIES}, IGNORE NULLS, Window FILTER (WHERE ...))
//   4. STRING_AGG / LIST_AGG / ARRAY_AGG (ORDER BY / DISTINCT) & Multi-Point QUANTILE / MODE
//      (`tenzza_agg_string_list_eval`, `tenzza_agg_multi_quantile_mode_eval`,
//       `tenzza_agg_free_nested_output`)
//   5. O(N log N + K) Sort-Merge Range Join J7 (`tenzza_join_range_sort_merge`) &
//      DuckDB-exact ASOF JOIN J8 (`tenzza_join_asof_eval`)
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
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

// ---------------------------------------------------------------------------
// 1. 2-Pass Variable-Length Unicode Case (UPPER / LOWER)
// ---------------------------------------------------------------------------

bool TryEvalUnicodeCase2PassOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                                  bool to_upper, const LogicalType &out_ltype,
                                  DeviceColumn &out_col);

// ---------------------------------------------------------------------------
// 2. Unified GPU NFA Regex (MATCHES / FULL_MATCH / EXTRACT / REPLACE)
// ---------------------------------------------------------------------------

bool ValidateRegexNfaWithEngine(const std::string &pattern,
                                const std::string *rewrite_or_null,
                                const std::string &options,
                                TenzzaRegexNfaMode mode,
                                int32_t group_idx);

bool TryEvalRegexNfaOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                          DeviceColumn &out_col);

// ---------------------------------------------------------------------------
// 3. 100% Standard SQL Window (Bounded RANGE / GROUPS / EXCLUDE / IGNORE NULLS / FILTER)
// ---------------------------------------------------------------------------

bool NeedsM4GeneralWindow(const BoundWindowExpression &wexpr);

bool ClassifyM4GeneralWindowFrame(const BoundWindowExpression &wexpr,
                                  TenzzaWindowFrameKind &frame_kind_out,
                                  TenzzaWindowExtFrameSpec &ext_frame_out,
                                  std::string &fail_reason_out);

DeviceColumn ExecuteM4GeneralWindowExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const BoundWindowExpression &wexpr,
                                             TenzzaWindowFunc func_kind,
                                             TenzzaWindowFrameKind frame_kind,
                                             const TenzzaWindowExtFrameSpec &ext_frame_in);

// ---------------------------------------------------------------------------
// 4. STRING_AGG / LIST_AGG / ARRAY_AGG & Multi-Point QUANTILE / MODE
// ---------------------------------------------------------------------------

bool TryExtractStringAggSeparator(const BoundAggregateExpression &agg_expr,
                                  std::string &sep_out, bool &sep_is_null_out);

bool TryExtractMultiQuantileParams(const BoundAggregateExpression &agg_expr,
                                   std::vector<double> &quantiles_out, bool &desc_out,
                                   std::string &fail_reason_out);

bool IsM4GeneralAggOp(TenzzaAggOpKind op);

bool NodeHasM4GeneralAggregates(const ExecNode &node);

DeviceTable ExecuteM4GeneralAggregateNode(ExecRuntimeState &state, const ExecNode &node,
                                          DeviceTable *precomputed_input_or_null = nullptr);

// ---------------------------------------------------------------------------
// 5. Sort-Merge Range Join (J7) & ASOF JOIN (J8)
// ---------------------------------------------------------------------------

bool TryExecuteRangeSortMergeJoinOnGpu(ExecRuntimeState &state, const DeviceTable &build_src,
                                       const DeviceTable &probe_src,
                                       const TenzzaTableDesc &build_desc,
                                       const TenzzaTableDesc &probe_desc,
                                       const TenzzaJoinPlanDesc &plan,
                                       uint64_t init_cap_pairs, DeviceBuffer &d_probe_ids,
                                       DeviceBuffer &d_build_ids,
                                       TenzzaJoinResultDesc &res_out);

DeviceTable ExecuteAsofJoinNode(ExecRuntimeState &state, const ExecNode &node);

} // namespace tenzza
} // namespace duckdb
