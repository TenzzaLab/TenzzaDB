// SPDX-License-Identifier: Apache-2.0
// Extended Native GPU expression & string operators:
//   - Large constant IN / NOT IN (`tenzza_expr_eval_in_list`)
//   - STRFTIME (`tenzza_expr_eval_strftime`)
//   - TRY_CAST(VARCHAR -> numeric/bool/date/timestamp/decimal64) (`tenzza_expr_eval_try_cast_varchar`)
//   - UTF-8 BMP LOWER/UPPER, 2-arg TRIM/LTRIM/RTRIM, signed LEFT/RIGHT (ops 24..30)
//   - CONCAT / || / CONCAT_WS (`tenzza_string_concat`)
//   - REPLACE / SPLIT_PART (`tenzza_string_replace_split`)
//   - REGEXP_MATCHES / REGEXP_FULL_MATCH / REGEXP_EXTRACT (`tenzza_string_regexp`)
//   - Multi-branch VARCHAR CASE WHEN (`tenzza_string_case_when`)
// Strict -std=c++11.
#pragma once

#include "executor/expr_eval.hpp"

#include "duckdb/common/types/interval.hpp"

#include <string>

namespace duckdb {

class BoundCaseExpression;
class BoundFunctionExpression;
class BoundOperatorExpression;

namespace tenzza {

// Plan-time helper: returns true iff `expr` matches DuckDB 1.3.0's SQL macro expansion for
// `split_part(src, delim, idx)`:
//   COALESCE(array_extract/list_extract(string_split/str_split/string_to_array/split(src, delim), idx), '')
bool IsSplitPartCoalescePattern(const Expression &expr, const Expression **src_out = nullptr,
                                const Expression **delim_out = nullptr,
                                const Expression **idx_out = nullptr);

// Plan-time helper: returns true iff `fmt` uses only GPU-supported STRFTIME specifiers
// (%Y, %m, %d, %H, %M, %S, %j, %w, %u, %V, %a, %A, %b, %B, %%) and length <= 256.
bool ValidateExtendedStrftimeFormat(const std::string &fmt, std::string &fail_reason);

// Plan-time helper: returns true iff `pat` and `opts` avoid statically unsupported regex
// constructs (lookarounds, backreferences, Unicode property classes, unsupported flags).
bool ValidateExtendedRegexpPatternAndOptions(const std::string &pat, const std::string &opts,
                                             std::string &fail_reason);

// Same bound-argument and RE2 literal checks used during execution.
bool CanEvalLiteralRegexpReplace(const BoundFunctionExpression &fn);

// Plan-time helper: returns true iff `expr` is a supported constant INTERVAL expression
// (bound constant, cast from constant VARCHAR, or constant to_months/to_days/etc.).
bool IsSupportedConstantIntervalExpr(const Expression &expr);

// Runtime fail-closed helper: throws NotImplementedException("NATIVE_PLAN_UNAVAILABLE: ...")
// when `require_native` (tenzza_required) is active; otherwise returns false for clean CPU fallback.
bool HandleExtendedOpUnsupportedOrThrow(ExecRuntimeState &state, const char *op_name,
                                        const std::string &detail);

// Evaluates extended GPU string transforms (ops 24..30: LOWER_UTF8_BMP, UPPER_UTF8_BMP,
// TRIM/LTRIM/RTRIM_CHARS, LEFT_UTF8, RIGHT_UTF8) via S1/S2 v2 entrypoints.
// Returns true on GPU execution; throws NATIVE_PLAN_UNAVAILABLE under require_native when the
// native kernel reports TENZZA_STRING_ERR_UNSUPPORTED_OP, or returns false under mode='auto'.
bool TryEvalExtendedStringTransformOnGpu(ExecRuntimeState &state, int32_t op_code,
                                         const char *op_name, const DeviceColumn &src_col,
                                         const TenzzaLikePatternDesc *pat_ptr,
                                         const TenzzaStringSliceDesc *slice_ptr,
                                         const LogicalType &out_ltype, DeviceColumn &out_col);

// Evaluates constant-RHS `COMPARE_IN` / `COMPARE_NOT_IN` on GPU via `tenzza_expr_eval_in_list`.
bool TryEvalInListOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                        const BoundOperatorExpression &op, ExprLoweringSite site,
                        DeviceColumn &out_col);

// Evaluates `STRFTIME(DATE|TIMESTAMP, const_fmt)` or `STRFTIME(const_fmt, DATE|TIMESTAMP)` on GPU.
bool TryEvalStrftimeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                          DeviceColumn &out_col);

// Evaluates `TRY_CAST(varchar_col AS target_type)` on GPU via `tenzza_expr_eval_try_cast_varchar`.
bool TryEvalTryCastVarcharOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                                const LogicalType &target_type, DeviceColumn &out_col);

// Evaluates `concat`, `||`, or `concat_ws` on GPU via `tenzza_string_concat`.
bool TryEvalStringConcatOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundFunctionExpression &fn, ExprLoweringSite site,
                              DeviceColumn &out_col);

// Evaluates REPLACE and literal REGEXP_REPLACE via tenzza_string_replace_split.
bool TryEvalStringReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               DeviceColumn &out_col);

// Evaluates direct `split_part(s, const_delim, const_idx)` on GPU via
// `tenzza_string_replace_split(mode=1)`.
bool TryEvalSplitPartFuncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               DeviceColumn &out_col);

// Evaluates DuckDB 1.3.0's `COALESCE(array_extract(string_split(s, delim), idx), '')` macro
// expansion on GPU via `tenzza_string_replace_split(mode=1)`.
bool TryEvalSplitPartCoalesceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundOperatorExpression &op, ExprLoweringSite site,
                                   DeviceColumn &out_col);

// Evaluates `regexp_matches`, `regexp_full_match`, and `regexp_extract` on GPU via
// `tenzza_string_regexp`.
bool TryEvalStringRegexpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundFunctionExpression &fn, ExprLoweringSite site,
                              DeviceColumn &out_col);

// Evaluates generic multi-branch VARCHAR `CASE WHEN ... THEN ... ELSE ... END` on GPU via
// `tenzza_string_case_when` (supports 1..256+ branches, scalar broadcasts, and compressed inputs).
bool TryEvalVarcharCaseWhenOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                 const BoundCaseExpression &ce, ExprLoweringSite site,
                                 DeviceColumn &out_col);

// Evaluates general GPU Thompson-NFA `REGEXP_REPLACE(s, pat, rew[, opts])` via
// `tenzza_string_regexp_replace` with O(|dict|) pushdown and \0..\9 capture rewrites.
bool TryEvalGeneralRegexpReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, ExprLoweringSite site,
                                      DeviceColumn &out_col);

// Evaluates fused zero-intermediate string chains (`LENGTH/STRLEN(TRIM/REPLACE/SUBSTR/LOWER/UPPER)`,
// `LOWER/UPPER(TRIM)`, `TRIM(LOWER/UPPER)`, `LEFT(TRIM)`, `LOWER/UPPER [NOT] LIKE`) in 1 pass
// via `tenzza_string_fused_chain` (with O(|dict|) LocalDict/GlobalDict pushdown).
bool TryEvalFusedStringChainOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const BoundFunctionExpression &fn, ExprLoweringSite site,
                                  DeviceColumn &out_col);
bool TryEvalFusedStringComparisonOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                       const BoundComparisonExpression &cmp, ExprLoweringSite site,
                                       DeviceColumn &out_col);

// Returns true iff `expr` is a fused zero-intermediate string chain (I64/BOOL output or shrinking
// LEFT(TRIM(s), k)) that needs zero full-width VARCHAR intermediate and should not trigger chunking.
bool IsZeroIntermediateFusedVarcharExpr(const Expression &expr);

// Low-level zero-copy StoreRef slice runners (used by chunked_varchar_ops.cpp & expr_eval.cpp).
bool TryRunFusedChainDescOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                               const TenzzaFusedStringChainDesc &desc, const LogicalType &out_ltype,
                               TenzzaDType out_dtype, const char *variant_tag,
                               DeviceColumn &out_col);
bool TryRunGeneralRegexpReplaceSliceOnGpu(ExecRuntimeState &state,
                                          const DeviceColumn &src_col,
                                          const std::string &pat, const std::string &rew,
                                          const std::string &opts, uint64_t row_offset,
                                          uint64_t row_count, const LogicalType &out_ltype,
                                          DeviceColumn &out_col);
bool TryEvalFusedStringChainSliceOnGpu(ExecRuntimeState &state, const DeviceTable &base_table,
                                       const BoundFunctionExpression &fn, uint64_t row_offset,
                                       uint64_t row_count, DeviceColumn &out_col);
bool CanEvalFusedStringChainOnStoreRef(const DeviceTable &base_table,
                                       const BoundFunctionExpression &fn,
                                       size_t &src_col_idx_out);

// Single-pass E3 VM helpers eliminating multi-pass 400-800 MB constant-column allocations.
DeviceColumn EvalFusedScaleDecimalF64OnGpu(ExecRuntimeState &state,
                                              const DeviceColumn &src_f64, uint8_t scale);
DeviceColumn EvalFusedDateTruncDayToTsOnGpu(ExecRuntimeState &state,
                                               const DeviceColumn &child,
                                               const LogicalType &out_type);
DeviceColumn EvalFusedDateIntervalOnGpu(ExecRuntimeState &state,
                                           const DeviceColumn &tcol, const interval_t &iv,
                                           bool is_add, const LogicalType &out_type);
DeviceColumn EvalFusedSelectedBranchIndexOnGpu(ExecRuntimeState &state,
                                                  const DeviceColumn &mask,
                                                  const DeviceColumn &rank);

} // namespace tenzza
} // namespace duckdb
