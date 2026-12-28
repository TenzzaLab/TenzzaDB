// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0.
// Plan-time expression validators and pure static constant / direct-predicate
// AST extractors:
//   - Plan-time STRFTIME / REGEXP / REGEXP_REPLACE / SPLIT_PART / INTERVAL Validators
//   - Pure Static Constant & Direct-Predicate AST Extractors
// Strict -std=c++11; SC-12 pure planner/ header (ZERO executor/ includes).
#pragma once

#include "planner/expr_program_lowerer.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {

class BoundFunctionExpression;
class ClientContext;

namespace tenzza {

// ---------------------------------------------------------------------------
// 4. Plan-Time Expression Validators (STRFTIME, REGEXP, SPLIT_PART, INTERVAL)
// ---------------------------------------------------------------------------

bool IsSplitPartCoalescePattern(const Expression &expr, const Expression **src_out,
                                const Expression **delim_out, const Expression **idx_out);

bool ValidateExtendedStrftimeFormat(const std::string &fmt, std::string &fail_reason);

bool ValidateExtendedRegexpPatternAndOptions(const std::string &pat, const std::string &opts,
                                             std::string &fail_reason);

bool IsSupportedConstantIntervalExpr(const Expression &expr);

bool ExtractRegexpReplaceConstArgs(ClientContext *client_opt, const BoundFunctionExpression &fn,
                                   bool throw_nb, std::string &pat, std::string &rew,
                                   std::string &opts, bool &null_res);

bool PlanLiteralRegexpReplace(const BoundFunctionExpression &fn, std::string &pat,
                              std::string &rew, uint8_t &mode, bool &nr);

bool PlanGeneralRegexpReplace(const BoundFunctionExpression &fn, std::string &pat,
                              std::string &rew, std::string &opts, bool &nr);

bool CanEvalLiteralRegexpReplace(const BoundFunctionExpression &fn);

// ---------------------------------------------------------------------------
// 5. Pure Static Constant & Direct-Predicate AST Extractors (ZT-02)
// ---------------------------------------------------------------------------

// Extracts a constant or foldable INT64 value (unwrapping non-try integral casts).
// When `client_opt` is non-null, also folds scalar non-volatile foldable subexpressions.
bool ExtractConstInt64Value(const Expression &expr, bool &is_null, int64_t &out_val,
                            ClientContext *client_opt = nullptr);

// Extracts a constant or foldable VARCHAR value (or NULL).
// When `client_opt` is non-null, also folds scalar non-volatile foldable subexpressions.
bool ExtractConstVarcharValue(const Expression &expr, bool &is_null, std::string &out_str,
                              ClientContext *client_opt = nullptr);

// Pure planner-side direct masked string predicate extractor (SC-12: zero DeviceTable dependency).
bool ExtractDirectStringPredOp(const Expression &expr,
                               const std::vector<LogicalType> &input_types,
                               const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                               size_t &slot_out, LoweredStringOp &op_out,
                               const std::vector<uint8_t> *is_host_source_opt = nullptr);

// Returns true iff casting `src -> dst` is strictly lossless widening.
bool IsLosslessWideningCastType(const LogicalType &src, const LogicalType &dst,
                                bool int_only = false);

// Extracts the underlying fixed-width (non-VARCHAR) column LogicalType through up to 4
// non-try casts (optionally requiring lossless integer widening).
bool ExtractSimpleFixedColType(const Expression &expr, LogicalType &col_type_out,
                               bool require_safe_widening = false);

} // namespace tenzza
} // namespace duckdb
