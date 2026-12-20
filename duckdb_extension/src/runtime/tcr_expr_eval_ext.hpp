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

#include "duckdb/common/types/interval.hpp"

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

// Evaluates general GPU Thompson-NFA `REGEXP_REPLACE(s, pat, rew[, opts])` via
// `tqex_string_regexp_replace_v1` with O(|dict|) pushdown and \0..\9 capture rewrites.
bool TryEvalGeneralRegexpReplaceOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                      const BoundFunctionExpression &fn, ExprLoweringSite site,
                                      TcrDeviceColumn &out_col);

// Evaluates fused zero-intermediate string chains (`LENGTH/STRLEN(TRIM/REPLACE/SUBSTR/LOWER/UPPER)`,
// `LOWER/UPPER(TRIM)`, `TRIM(LOWER/UPPER)`, `LEFT(TRIM)`, `LOWER/UPPER [NOT] LIKE`) in 1 pass
// via `tqex_string_fused_chain_v1` (with O(|dict|) LocalDict/GlobalDict pushdown).
bool TryEvalFusedStringChainOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                  const BoundFunctionExpression &fn, ExprLoweringSite site,
                                  TcrDeviceColumn &out_col);

// Returns true iff `expr` is a fused zero-intermediate string chain (I64/BOOL output or shrinking
// LEFT(TRIM(s), k)) that needs zero full-width VARCHAR intermediate and should not trigger chunking.
bool IsZeroIntermediateFusedVarcharExpr(const Expression &expr);

// Low-level zero-copy StoreRef slice runners (used by tcr_chunked_varchar_ops.cpp & tcr_expr_eval.cpp).
bool TryRunFusedChainDescOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src_col,
                               const TqexFusedStringChainDesc &desc, const LogicalType &out_ltype,
                               TqexTcrDType out_dtype, const char *variant_tag,
                               TcrDeviceColumn &out_col);
bool TryRunGeneralRegexpReplaceSliceOnGpu(TcrExecRuntimeState &state,
                                          const TcrDeviceColumn &src_col,
                                          const std::string &pat, const std::string &rew,
                                          const std::string &opts, uint64_t row_offset,
                                          uint64_t row_count, const LogicalType &out_ltype,
                                          TcrDeviceColumn &out_col);
bool TryEvalFusedStringChainSliceOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &base_table,
                                       const BoundFunctionExpression &fn, uint64_t row_offset,
                                       uint64_t row_count, TcrDeviceColumn &out_col);
bool CanEvalFusedStringChainOnStoreRef(const TcrDeviceTable &base_table,
                                       const BoundFunctionExpression &fn,
                                       size_t &src_col_idx_out);

// Single-pass E3 VM helpers eliminating multi-pass 400-800 MB constant-column allocations.
TcrDeviceColumn EvalFusedScaleDecimalF64OnGpu(TcrExecRuntimeState &state,
                                              const TcrDeviceColumn &src_f64, uint8_t scale);
TcrDeviceColumn EvalFusedDateTruncDayToTsOnGpu(TcrExecRuntimeState &state,
                                               const TcrDeviceColumn &child,
                                               const LogicalType &out_type);
TcrDeviceColumn EvalFusedDateIntervalOnGpu(TcrExecRuntimeState &state,
                                           const TcrDeviceColumn &tcol, const interval_t &iv,
                                           bool is_add, const LogicalType &out_type);
TcrDeviceColumn EvalFusedSelectedBranchIndexOnGpu(TcrExecRuntimeState &state,
                                                  const TcrDeviceColumn &mask,
                                                  const TcrDeviceColumn &rank);

} // namespace tqex
} // namespace duckdb
