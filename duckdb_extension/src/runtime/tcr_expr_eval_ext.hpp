// SPDX-License-Identifier: Apache-2.0
// Extended Zero-LibTorch GPU expression & string operators:
//   - Large constant IN / NOT IN (`tqex_expr_eval_in_list_v1`)
//   - STRFTIME (`tqex_expr_eval_strftime_v1`)
//   - TRY_CAST(VARCHAR -> numeric/bool/date/timestamp/decimal64) (`tqex_expr_eval_try_cast_varchar_v1`)
//   - UTF-8 BMP LOWER/UPPER, 2-arg TRIM/LTRIM/RTRIM, signed LEFT/RIGHT (ops 24..30)
//   - CONCAT / || / CONCAT_WS (`tqex_string_concat_v1`)
//   - REPLACE / SPLIT_PART (`tqex_string_replace_split_v1`)
//   - REGEXP_MATCHES / REGEXP_FULL_MATCH / REGEXP_EXTRACT (`tqex_string_regexp_v1`)
//   - Multi-branch VARCHAR CASE WHEN (`tqex_string_case_when_v1`)
// Strict -std=c++11.
#pragma once

#include "runtime/tcr_expr_eval.hpp"

#include <string>

namespace duckdb {

class BoundCaseExpression;
class BoundFunctionExpression;
class BoundOperatorExpression;

namespace tqex {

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
// when `require_native` (tqex_required) is active; otherwise returns false for clean CPU fallback.
bool HandleExtendedOpUnsupportedOrThrow(TcrExecRuntimeState &state, const char *op_name,
                                        const std::string &detail);

// Evaluates extended GPU string transforms (ops 24..30: LOWER_UTF8_BMP, UPPER_UTF8_BMP,
// TRIM/LTRIM/RTRIM_CHARS, LEFT_UTF8, RIGHT_UTF8) via S1/S2 v2 entrypoints.
// Returns true on GPU execution; throws NATIVE_PLAN_UNAVAILABLE under require_native when the
// native kernel reports TQEX_STRING_ERR_UNSUPPORTED_OP, or returns false under mode='auto'.
bool TryEvalExtendedStringTransformOnGpu(TcrExecRuntimeState &state, int32_t op_code,
                                         const char *op_name, const TcrDeviceColumn &src_col,
                                         const TqexLikePatternDesc *pat_ptr,
                                         const TqexStringSliceDesc *slice_ptr,
                                         const LogicalType &out_ltype, TcrDeviceColumn &out_col);

// Evaluates constant-RHS `COMPARE_IN` / `COMPARE_NOT_IN` on GPU via `tqex_expr_eval_in_list_v1`.
bool TryEvalInListOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                        const BoundOperatorExpression &op, ExprLoweringSite site,
                        TcrDeviceColumn &out_col);

// Evaluates `STRFTIME(DATE|TIMESTAMP, const_fmt)` or `STRFTIME(const_fmt, DATE|TIMESTAMP)` on GPU.
bool TryEvalStrftimeOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                          TcrDeviceColumn &out_col);

// Evaluates `TRY_CAST(varchar_col AS target_type)` on GPU via `tqex_expr_eval_try_cast_varchar_v1`.
bool TryEvalTryCastVarcharOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src_col,
                                const LogicalType &target_type, TcrDeviceColumn &out_col);

// Evaluates `concat`, `||`, or `concat_ws` on GPU via `tqex_string_concat_v1`.
bool TryEvalStringConcatOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                              const BoundFunctionExpression &fn, ExprLoweringSite site,
                              TcrDeviceColumn &out_col);

// Evaluates REPLACE and literal REGEXP_REPLACE via tqex_string_replace_split_v1.
bool TryEvalStringReplaceOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               TcrDeviceColumn &out_col);

// Evaluates direct `split_part(s, const_delim, const_idx)` on GPU via
// `tqex_string_replace_split_v1(mode=1)`.
bool TryEvalSplitPartFuncOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               TcrDeviceColumn &out_col);

// Evaluates DuckDB 1.3.0's `COALESCE(array_extract(string_split(s, delim), idx), '')` macro
// expansion on GPU via `tqex_string_replace_split_v1(mode=1)`.
bool TryEvalSplitPartCoalesceOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                   const BoundOperatorExpression &op, ExprLoweringSite site,
                                   TcrDeviceColumn &out_col);

// Evaluates `regexp_matches`, `regexp_full_match`, and `regexp_extract` on GPU via
// `tqex_string_regexp_v1`.
bool TryEvalStringRegexpOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                              const BoundFunctionExpression &fn, ExprLoweringSite site,
                              TcrDeviceColumn &out_col);

// Evaluates generic multi-branch VARCHAR `CASE WHEN ... THEN ... ELSE ... END` on GPU via
// `tqex_string_case_when_v1` (supports 1..256+ branches, scalar broadcasts, and compressed inputs).
bool TryEvalVarcharCaseWhenOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                 const BoundCaseExpression &ce, ExprLoweringSite site,
                                 TcrDeviceColumn &out_col);

} // namespace tqex
} // namespace duckdb
