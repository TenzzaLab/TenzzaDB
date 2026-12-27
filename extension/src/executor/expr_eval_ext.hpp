// SPDX-License-Identifier: Apache-2.0
// Extended Native GPU expression & string operators:
//   - Constant IN / NOT IN (`tenzza_expr_eval_in_list`)
//   - STRFTIME (`tenzza_expr_eval_strftime`)
//   - Safe VARCHAR cast (`tenzza_expr_eval_try_cast_varchar`)
//   - UTF-8 BMP LOWER/UPPER, 2-arg TRIM/LTRIM/RTRIM, signed LEFT/RIGHT (ops 24..30)
//   - CONCAT / || / CONCAT_WS (`tenzza_string_concat`)
//   - REPLACE / SPLIT_PART (`tenzza_string_replace_split`)
//   - REGEXP_MATCHES / REGEXP_FULL_MATCH / REGEXP_EXTRACT (`tenzza_string_regexp`)
//   - Multi-branch VARCHAR CASE WHEN (`tenzza_string_case_when`)
// Strict -std=c++11.
#pragma once

#include "executor/expr_eval.hpp"
#include "plan/expr_exec_plan.hpp"
#include "plan/gpu_capability_contract.hpp"

#include "duckdb/common/types/interval.hpp"

#include <string>

namespace duckdb {

class BoundCaseExpression;
class BoundComparisonExpression;
class BoundFunctionExpression;
class BoundOperatorExpression;

namespace tenzza {

// Plan-time helper: returns true iff `fmt` uses only GPU-supported STRFTIME specifiers.
bool ValidateExtendedStrftimeFormat(const std::string &fmt, std::string &fail_reason);

// Plan-time helper: returns true iff `pat` and `opts` avoid statically unsupported regex constructs.
bool ValidateExtendedRegexpPatternAndOptions(const std::string &pat, const std::string &opts,
                                             std::string &fail_reason);

// Same bound-argument and RE2 literal checks used during execution.
bool CanEvalLiteralRegexpReplace(const BoundFunctionExpression &fn);

// Plan-time helper: returns true iff `expr` is a supported constant INTERVAL expression.
bool IsSupportedConstantIntervalExpr(const Expression &expr);

// Runtime fail-closed helper: throws NotImplementedException("NATIVE_PLAN_UNAVAILABLE: ...")
// when `require_native` (tenzza_required) is active; otherwise returns false for clean CPU fallback.
bool HandleExtendedOpUnsupportedOrThrow(ExecRuntimeState &state, const char *op_name,
                                        const std::string &detail);

// Extended GPU string transforms (ops 24..30: LOWER/UPPER_UTF8_BMP, TRIM/LTRIM/RTRIM_CHARS, LEFT/RIGHT_UTF8).
bool EvalExtendedStringTransformOnGpu(ExecRuntimeState &state, int32_t op_code,
                                      const char *op_name, const DeviceColumn &src_col,
                                      const TenzzaLikePatternDesc *pat_ptr,
                                      const TenzzaStringSliceDesc *slice_ptr,
                                      const LogicalType &out_ltype, DeviceColumn &out_col);

// Constant-RHS `COMPARE_IN` / `COMPARE_NOT_IN` via `tenzza_expr_eval_in_list`.
bool EvalInListOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundOperatorExpression &op,
                     ExprLoweringSite site, DeviceColumn &out_col, DeviceColumn *case_dict = nullptr,
                     const CompiledExprNode *compiled_opt = nullptr);
bool EvalDictCaseIn(ExecRuntimeState &state, const DeviceTable &input, const Expression &expr,
                    ExprLoweringSite site, DeviceColumn &out);
inline bool TryEvalDictCaseIn(ExecRuntimeState &s, const DeviceTable &in, const Expression &e, ExprLoweringSite si, DeviceColumn &o) { return EvalDictCaseIn(s, in, e, si, o); } // ZT-TEMP-ALIAS

// `STRFTIME(temporal, fmt)` on GPU.
bool EvalStrftimeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                       const BoundFunctionExpression &fn, ExprLoweringSite site,
                       DeviceColumn &out_col);

// Safe VARCHAR cast (`TRY_CAST(varchar_col AS target_type)`) via `tenzza_expr_eval_try_cast_varchar`.
bool EvalSafeCastVarcharOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                              const LogicalType &target_type, DeviceColumn &out_col);

// `concat`, `||`, or `concat_ws` via `tenzza_string_concat`.
bool EvalStringConcatOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                           const BoundFunctionExpression &fn, ExprLoweringSite site,
                           DeviceColumn &out_col);

// `REPLACE` and literal `REGEXP_REPLACE` via `tenzza_string_replace_split`.
bool EvalStringReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                            const BoundFunctionExpression &fn, ExprLoweringSite site,
                            DeviceColumn &out_col);

// Direct `split_part(s, delim, idx)` and pre-unwrapped `COALESCE(array_extract(string_split(...)))`.
bool EvalSplitPartArgsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                            const Expression &src_e, const Expression &delim_e,
                            const Expression &idx_e, const LogicalType &out_lt,
                            bool coalesce_empty, ExprLoweringSite site, DeviceColumn &out_col);
bool EvalSplitPartFuncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                            const BoundFunctionExpression &fn, ExprLoweringSite site,
                            DeviceColumn &out_col);
bool EvalSplitPartCoalesceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                const BoundOperatorExpression &op, ExprLoweringSite site,
                                DeviceColumn &out_col);

// `regexp_matches`, `regexp_full_match`, and `regexp_extract` via `tenzza_string_regexp`.
bool EvalStringRegexpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                           const BoundFunctionExpression &fn, ExprLoweringSite site,
                           DeviceColumn &out_col, const CompiledExprNode *compiled_opt = nullptr,
                           bool allow_unicode_fallback = true);

// Multi-branch VARCHAR `CASE WHEN ... THEN ... ELSE ... END` via `tenzza_string_case_when`.
bool EvalVarcharCaseWhenOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundCaseExpression &ce, ExprLoweringSite site,
                              DeviceColumn &out_col, const CompiledExprNode *compiled_opt = nullptr);

// General GPU Thompson-NFA `REGEXP_REPLACE(s, pat, rew[, opts])`.
bool EvalGeneralRegexpReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundFunctionExpression &fn, ExprLoweringSite site,
                                   DeviceColumn &out_col, bool allow_unicode_fallback = true);

// Fused zero-intermediate string chains and comparisons via `tenzza_string_fused_chain`.
bool EvalFusedStringChainOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               DeviceColumn &out_col);
bool EvalFusedStringComparisonOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundComparisonExpression &cmp, ExprLoweringSite site,
                                    DeviceColumn &out_col);
bool IsZeroIntermediateFusedVarcharExpr(const Expression &expr);

// Low-level zero-copy StoreRef slice runners (used by chunked_varchar_ops.cpp & expr_eval).
bool RunFusedChainDescOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                            const TenzzaFusedStringChainDesc &desc, const LogicalType &out_ltype,
                            TenzzaDType out_dtype, const char *variant_tag,
                            DeviceColumn &out_col);
bool RunGeneralRegexpReplaceSliceOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                                       const std::string &pat, const std::string &rew,
                                       const std::string &opts, uint64_t row_offset,
                                       uint64_t row_count, const LogicalType &out_ltype,
                                       DeviceColumn &out_col);
bool EvalFusedStringChainSliceOnGpu(ExecRuntimeState &state, const DeviceTable &base_table,
                                    const BoundFunctionExpression &fn, uint64_t row_offset,
                                    uint64_t row_count, DeviceColumn &out_col);
bool CanEvalFusedStringChainOnStoreRef(const DeviceTable &base_table,
                                       const BoundFunctionExpression &fn,
                                       size_t &src_col_idx_out);

inline bool TryRunFusedChainDescOnGpu(ExecRuntimeState &s, const DeviceColumn &sc, const TenzzaFusedStringChainDesc &d, const LogicalType &ol, TenzzaDType od, const char *vt, DeviceColumn &o) { return RunFusedChainDescOnGpu(s, sc, d, ol, od, vt, o); } // ZT-TEMP-ALIAS
inline bool TryRunGeneralRegexpReplaceSliceOnGpu(ExecRuntimeState &s, const DeviceColumn &sc, const std::string &p, const std::string &r, const std::string &op, uint64_t ro, uint64_t rc, const LogicalType &ol, DeviceColumn &o) { return RunGeneralRegexpReplaceSliceOnGpu(s, sc, p, r, op, ro, rc, ol, o); } // ZT-TEMP-ALIAS
inline bool TryEvalFusedStringChainSliceOnGpu(ExecRuntimeState &s, const DeviceTable &bt, const BoundFunctionExpression &fn, uint64_t ro, uint64_t rc, DeviceColumn &o) { return EvalFusedStringChainSliceOnGpu(s, bt, fn, ro, rc, o); } // ZT-TEMP-ALIAS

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

namespace expr_eval_detail {
bool FormatTextOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                     const LogicalType &target, DeviceColumn &out);
inline bool TryFormatTextOnGpu(ExecRuntimeState &s, const DeviceColumn &src, const LogicalType &t, DeviceColumn &o) { return FormatTextOnGpu(s, src, t, o); } // ZT-TEMP-ALIAS
} // namespace expr_eval_detail

} // namespace tenzza
} // namespace duckdb
