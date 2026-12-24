// SPDX-License-Identifier: Apache-2.0
// Extended planner admission & pattern recognition for unified GPU FragmentPushdown:
//   - Extended aggregates (ARG_MIN/ARG_MAX, BOOL_AND/BOOL_OR, BIT_AND/BIT_OR/BIT_XOR,
//     SUM/AVG(DISTINCT), scalar QUANTILE_CONT/QUANTILE_DISC/MEDIAN, CORR/COVAR_POP/COVAR_SAMP;
//     fail-closed list quantile)
//   - GROUPING SETS / ROLLUP / CUBE and GROUPING(...) bitmask computation
//   - Universal per-aggregate FILTER (WHERE ...) GPU expression validation & lowering
//   - Post-optimizer scalar-subquery RHS recognition (error-guarded first+count_star &
//     ungrouped 1-row scalar aggregate subtrees)
//   - Two-stage GPU aggregation handoff across DuckDB CompressedMaterialization wrappers
// Strict -std=c++11.

#include "planner/fragment_pushdown.hpp"

#include "executor/expr_eval_ext.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_text_format.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

// Each native input has fewer than 2^32 rows. Every possible partial sum of
// DECIMAL(28,s) is bounded by 2^32 * 10^28 < 2^127 in unscaled integer units.
// Beyond this proof the addition order matters, even if the final value fits.
bool NeedsCheckedWideAccumulation(const LogicalType &type) {
    return type.id() == LogicalTypeId::HUGEINT ||
           (type.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(type) > 28u);
}

const Expression *UnwrapSafeCasts(const Expression *expr);
bool TryExtractConstInt64Value(const Expression &expr, int64_t &out_val);

bool IsConstVarcharOrNullForFilter(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    return v.IsNull() || v.type().id() == LogicalTypeId::VARCHAR;
}

bool IsConstFirstOrLastStrForFilter(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    if (v.IsNull() || v.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const std::string s = StringUtil::Lower(StringValue::Get(v));
    return s == "first" || s == "last";
}

bool IsDynamicIntArgTypeForFilter(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        return true;
    default:
        return false;
    }
}

// A FILTER may be a tree of native operations even if it cannot be encoded
// in one expression program. Every leaf still needs a valid lowering.
bool CanEvaluateAggregateFilterTree(const Expression &expr, const ExprLoweringOptions &opts) {
    if (expr.IsVolatile() || expr.HasSubquery() || expr.HasParameter()) return false;
    std::string bad_coll;
    if (HasNonBinaryVarcharCollationInType(expr.return_type, bad_coll)) return false;
    if (ExprProgramLowerer::LowerExpression(expr, opts).ok) return true;
    const Expression *sp_src = nullptr;
    const Expression *sp_delim = nullptr;
    const Expression *sp_idx = nullptr;
    if (IsSplitPartCoalescePattern(expr, &sp_src, &sp_delim, &sp_idx)) {
        return sp_src && sp_delim && sp_idx &&
               CanEvaluateAggregateFilterTree(*sp_src, opts) &&
               CanEvaluateAggregateFilterTree(*sp_delim, opts) &&
               CanEvaluateAggregateFilterTree(*sp_idx, opts);
    }
    const Expression *md5_arg = nullptr;
    bool md5_is_lower = false;
    if (MatchMd5NumberHalfBitMacro(expr, md5_arg, md5_is_lower)) {
        (void)md5_is_lower;
        return md5_arg && CanEvaluateAggregateFilterTree(*md5_arg, opts);
    }
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CASE: {
        // The recursive projection evaluator guards unselected arms. Validate
        // every branch here without flattening it into an eager expression.
        const auto &ce = expr.Cast<BoundCaseExpression>();
        if (ce.case_checks.empty() || !ResolveColumnType(ce.return_type).Supported() ||
            !ce.else_expr || ce.else_expr->return_type != ce.return_type) return false;
        for (const auto &arm : ce.case_checks) {
            if (!arm.when_expr || arm.when_expr->return_type.id() != LogicalTypeId::BOOLEAN ||
                !arm.then_expr || arm.then_expr->return_type != ce.return_type) return false;
        }
        break;
    }
    case ExpressionClass::BOUND_CAST: {
        // A device cast may need its own kernel even when the surrounding
        // predicate cannot fit in a single expression program.
        const auto &cast = expr.Cast<BoundCastExpression>();
        if (!cast.child) return false;
        const auto &src = cast.child->return_type;
        const auto &dst = cast.return_type;
        if (!ResolveColumnType(src).Supported() || !ResolveColumnType(dst).Supported()) return false;
        uint64_t metadata = 0u;
        TenzzaTextFormat format = {};
        if (src != dst && src.id() != LogicalTypeId::SQLNULL &&
            !PlanGpuCast(src, dst, metadata) &&
            !(dst.id() == LogicalTypeId::VARCHAR && ResolveTextFormat(src, format))) return false;
        break;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right || cmp.left->return_type != cmp.right->return_type) return false;
        switch (cmp.GetExpressionType()) {
        case ExpressionType::COMPARE_EQUAL:
        case ExpressionType::COMPARE_NOTEQUAL:
        case ExpressionType::COMPARE_LESSTHAN:
        case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        case ExpressionType::COMPARE_GREATERTHAN:
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        case ExpressionType::COMPARE_DISTINCT_FROM:
        case ExpressionType::COMPARE_NOT_DISTINCT_FROM:
            break;
        default:
            return false;
        }
        break;
    }
    case ExpressionClass::BOUND_CONJUNCTION:
        break;
    case ExpressionClass::BOUND_BETWEEN: {
        const auto &bw = expr.Cast<BoundBetweenExpression>();
        if (!bw.input || !bw.lower || !bw.upper ||
            !ResolveColumnType(bw.input->return_type).Supported()) return false;
        break;
    }
    case ExpressionClass::BOUND_OPERATOR:
        if (expr.GetExpressionType() != ExpressionType::OPERATOR_NOT &&
            expr.GetExpressionType() != ExpressionType::OPERATOR_IS_NULL &&
            expr.GetExpressionType() != ExpressionType::OPERATOR_IS_NOT_NULL &&
            expr.GetExpressionType() != ExpressionType::OPERATOR_COALESCE &&
            expr.GetExpressionType() != ExpressionType::COMPARE_IN &&
            expr.GetExpressionType() != ExpressionType::COMPARE_NOT_IN &&
            expr.GetExpressionType() != ExpressionType::OPERATOR_NULLIF &&
            expr.GetExpressionType() != ExpressionType::OPERATOR_TRY) return false;
        break;
    case ExpressionClass::BOUND_FUNCTION: {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (!ResolveColumnType(fn.return_type).Supported()) return false;
        if (IsCompressedMaterializationFunctionName(fn.function.name)) {
            break;
        }
        const std::string name = CanonicalizeDuckDbFuncName(fn.function.name);
        // Fused scalar list consumers over zero-materialization LIST(VARCHAR) producers.
        // Mirrors gpu_post_optimizer_cse.hpp and expr_eval_r7_ops.hpp / expr_eval_r8_ops.hpp.
        if (!fn.children.empty() && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::LIST &&
            fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &prod = fn.children[0]->Cast<BoundFunctionExpression>();
            if (prod.IsVolatile() || prod.HasSubquery() || prod.HasParameter()) return false;
            std::string prod_coll;
            if (HasNonBinaryVarcharCollationInType(prod.return_type, prod_coll)) return false;
            for (size_t i = 0u; i < prod.children.size(); ++i) {
                if (!prod.children[i] ||
                    HasNonBinaryVarcharCollationInType(prod.children[i]->return_type, prod_coll)) {
                    return false;
                }
            }
            const std::string prod_name = CanonicalizeDuckDbFuncName(prod.function.name);
            const bool is_string_split =
                (prod_name == "string_split" || prod_name == "str_split" ||
                 prod_name == "split" || prod_name == "string_to_array");
            const bool is_split_regex =
                (prod_name == "string_split_regex" || prod_name == "str_split_regex" ||
                 prod_name == "regexp_split_to_array");
            const bool is_regexp_extract_all = (prod_name == "regexp_extract_all");
            const bool is_parse_path = (prod_name == "parse_path");

            if (is_string_split) {
                if (prod.children.size() != 2u ||
                    prod.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
                    prod.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
                    return false;
                }
            } else if (is_parse_path) {
                if ((prod.children.size() != 1u && prod.children.size() != 2u) ||
                    prod.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
                    return false;
                }
                if (prod.children.size() == 2u &&
                    !IsConstVarcharOrNullForFilter(*prod.children[1])) {
                    return false;
                }
            } else if (is_split_regex) {
                if ((prod.children.size() != 2u && prod.children.size() != 3u) ||
                    prod.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
                    prod.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
                    !IsConstVarcharOrNullForFilter(*prod.children[1])) {
                    return false;
                }
                if (prod.children.size() == 3u &&
                    (prod.children[2]->return_type.id() != LogicalTypeId::VARCHAR ||
                     !IsConstVarcharOrNullForFilter(*prod.children[2]))) {
                    return false;
                }
            } else if (is_regexp_extract_all) {
                if (prod.children.size() < 2u || prod.children.size() > 4u ||
                    prod.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
                    prod.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
                    !IsConstVarcharOrNullForFilter(*prod.children[1])) {
                    return false;
                }
                if (prod.children.size() >= 3u) {
                    if (!prod.children[2]->return_type.IsIntegral()) {
                        return false;
                    }
                    const Expression *gu = UnwrapSafeCasts(prod.children[2].get());
                    if (!gu || gu->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                        return false;
                    }
                    const Value &gv = gu->Cast<BoundConstantExpression>().value;
                    if (!gv.IsNull()) {
                        int64_t grp = -1LL;
                        if (!TryExtractConstInt64Value(*prod.children[2], grp) ||
                            grp < 0LL || grp > 9LL) {
                            return false;
                        }
                    }
                }
                if (prod.children.size() == 4u &&
                    (prod.children[3]->return_type.id() != LogicalTypeId::VARCHAR ||
                     !IsConstVarcharOrNullForFilter(*prod.children[3]))) {
                    return false;
                }
            } else {
                return false;
            }

            bool consumer_ok = false;
            if ((name == "length" || name == "array_length" || name == "list_count") &&
                (fn.children.size() == 1u || fn.children.size() == 2u) &&
                fn.return_type.IsIntegral()) {
                consumer_ok = true;
                if (fn.children.size() == 2u) {
                    int64_t dim_val = 0LL;
                    if (!fn.children[1] || !TryExtractConstInt64Value(*fn.children[1], dim_val) ||
                        dim_val != 1LL) {
                        consumer_ok = false;
                    }
                }
            } else if ((name == "list_extract" || name == "array_extract") &&
                       fn.children.size() == 2u && fn.children[1] &&
                       fn.return_type.id() == LogicalTypeId::VARCHAR &&
                       (is_string_split ? fn.children[1]->return_type.IsIntegral()
                                        : IsDynamicIntArgTypeForFilter(fn.children[1]->return_type))) {
                consumer_ok = true;
            } else if ((name == "list_first" || name == "list_last") &&
                       fn.children.size() == 1u &&
                       fn.return_type.id() == LogicalTypeId::VARCHAR) {
                consumer_ok = true;
            } else if ((name == "list_aggr" || name == "list_aggregate" ||
                        name == "array_aggr" || name == "array_aggregate") &&
                       fn.children.size() == 2u && fn.children[1] &&
                       IsConstFirstOrLastStrForFilter(*fn.children[1]) &&
                       fn.return_type.id() == LogicalTypeId::VARCHAR) {
                consumer_ok = true;
            } else if (is_string_split) {
                if ((name == "list_contains" || name == "array_contains" || name == "list_has") &&
                    fn.children.size() == 2u && fn.children[1] &&
                    fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                    fn.return_type.id() == LogicalTypeId::BOOLEAN) {
                    consumer_ok = true;
                } else if ((name == "list_position" || name == "array_position" ||
                            name == "list_indexof" || name == "array_indexof") &&
                           fn.children.size() == 2u && fn.children[1] &&
                           (fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR ||
                            fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL) &&
                           fn.return_type.IsIntegral()) {
                    consumer_ok = true;
                }
            }
            if (!consumer_ok) return false;

            if (!CanEvaluateAggregateFilterTree(*prod.children[0], opts)) {
                return false;
            }
            if (is_string_split && !CanEvaluateAggregateFilterTree(*prod.children[1], opts)) {
                return false;
            }
            for (size_t i = 1u; i < fn.children.size(); ++i) {
                if (!fn.children[i]) return false;
                if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) continue;
                if (!CanEvaluateAggregateFilterTree(*fn.children[i], opts)) {
                    return false;
                }
            }
            return true;
        }
        if (name == "concat" || name == "concat_ws" || name == "||" || name == "nullif" ||
            name == "least" || name == "greatest" || name == "date_part" ||
            name == "datepart" || name == "extract" || name == "date_trunc" ||
            name == "datetrunc" || name == "year" || name == "quarter" ||
            name == "month" || name == "day" || name == "dayofmonth" ||
            name == "hour" || name == "minute" || name == "second" ||
            name == "millisecond" || name == "microsecond" || name == "nanosecond" ||
            name == "dow" || name == "dayofweek" || name == "isodow" ||
            name == "doy" || name == "dayofyear" || name == "week" ||
            name == "weekday" || name == "weekofyear" || name == "isoyear" ||
            name == "yearweek" || name == "decade" || name == "century" ||
            name == "millennium" || name == "era" || name == "julian" ||
            name == "epoch" || name == "epoch_ms" || name == "epoch_us" ||
            name == "epoch_ns" || name == "date_diff" || name == "datediff" ||
            name == "date_sub" || name == "datesub" || name == "strftime" ||
            name == "strptime" || name == "try_strptime" || name == "make_date" ||
            name == "make_timestamp" || name == "make_timestamp_ns" ||
            name == "make_timestamptz" || name == "make_time" ||
            name == "to_timestamp" || name == "last_day" || name == "time_bucket" ||
            name == "age" || name == "timezone" || name == "dayname" ||
            name == "monthname" || name == "normalized_interval" ||
            name == "timetz_byte_comparable" || name == "to_years" ||
            name == "to_months" || name == "to_days" || name == "to_hours" ||
            name == "to_minutes" || name == "to_seconds" ||
            name == "to_milliseconds" || name == "to_microseconds" ||
            name == "to_weeks" || name == "to_quarters" || name == "to_decades" ||
            name == "to_centuries" || name == "to_millennia" ||
            name == "+" || name == "-" || name == "*" || name == "/" || name == "//" ||
            name == "%" || name == "&" || name == "|" || name == "^" || name == "**" ||
            name == "#" || name == "<<" || name == ">>" || name == "~" ||
            name == "xor" || name == "bit_count" ||
            name == "mod" || name == "negate" || name == "abs" || name == "sign" ||
            name == "ceil" || name == "floor" ||
            name == "round" || name == "trunc" || name == "sqrt" || name == "ln" ||
            name == "log" || name == "log10" || name == "log2" || name == "exp" ||
            name == "pow" || name == "power" || name == "isfinite" || name == "isinf" ||
            name == "isnan" || name == "ascii" ||
            name == "unicode" || name == "split_part" ||
            name == "strpos" || name == "glob" || name == "~~~" || name == "!~~~" ||
            name == "similar_to" || name == "not_similar_to" || name == "regexp_escape" ||
            name == "strip_accents" || name == "translate" || name == "repeat" ||
            name == "chr" || name == "length_grapheme" || name == "left_grapheme" ||
            name == "right_grapheme" || name == "substring_grapheme" ||
            name == "substr_grapheme" || name == "parse_dirname" || name == "parse_dirpath" ||
            name == "parse_filename" || name == "printf" || name == "format" ||
            name == "bit_length" || name == "hash" || name == "md5" || name == "md5_number" ||
            name == "md5_number_lower" || name == "md5_number_upper" || name == "sha1" ||
            name == "sha256" || name == "hex" || name == "to_hex" || name == "from_hex" ||
            name == "base64" || name == "from_base64" || name == "bin" || name == "unbin" ||
            name == "to_base" || name == "url_encode" || name == "url_decode" ||
            name == "encode" || name == "decode" || name == "jaccard" ||
            name == "jaro_similarity" || name == "jaro_winkler_similarity" ||
            name == "hamming" || name == "sin" || name == "cos" || name == "tan" ||
            name == "asin" || name == "acos" || name == "atan" || name == "atan2" ||
            name == "degrees" || name == "radians" || name == "pi" || name == "sinh" ||
            name == "cosh" || name == "tanh" || name == "asinh" || name == "acosh" ||
            name == "atanh" || name == "cot" || name == "even" || name == "factorial" ||
            name == "gamma" || name == "lgamma" || name == "gcd" || name == "lcm" ||
            name == "nextafter" || name == "signbit" || name == "fdiv") {
            if (name == "time_bucket" && (fn.children.size() == 2u || fn.children.size() == 3u) &&
                fn.children[0] && fn.children[1] &&
                fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
                if (!CanEvaluateAggregateFilterTree(*fn.children[1], opts)) return false;
                if (fn.children.size() == 3u && fn.children[2] &&
                    !(fn.children[2]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                      fn.children[2]->return_type.id() == LogicalTypeId::INTERVAL)) {
                    return CanEvaluateAggregateFilterTree(*fn.children[2], opts);
                }
                return true;
            }
            if ((name == "+" || name == "-") && fn.children.size() == 2u && fn.children[0] &&
                fn.children[1] &&
                (fn.return_type.id() == LogicalTypeId::DATE ||
                 fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
                 fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ)) {
                if (fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                    fn.children[1]->return_type.id() == LogicalTypeId::INTERVAL) {
                    return CanEvaluateAggregateFilterTree(*fn.children[0], opts);
                }
                if (name == "+" &&
                    fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                    fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
                    return CanEvaluateAggregateFilterTree(*fn.children[1], opts);
                }
            }
            break;
        }
        if (name == "octet_length" && fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::BLOB &&
            fn.return_type.id() == LogicalTypeId::BIGINT) {
            break;
        }
        if (fn.children.empty() || !fn.children[0] ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) return false;
        if (fn.children.size() == 1u) {
            if (name != "lower" && name != "upper" &&
                name != "trim" && name != "ltrim" && name != "rtrim" &&
                name != "length" && name != "strlen" &&
                name != "octet_length" && name != "reverse") return false;
        } else if (fn.children.size() == 2u && fn.children[1] &&
                   fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                   (name == "prefix" || name == "suffix" || name == "contains" ||
                    name == "~~" || name == "~~*" || name == "!~~" || name == "!~~*" ||
                    ((fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) &&
                     (name == "regexp_matches" || name == "regexp_full_match")))) {
            break;
        } else if (fn.children.size() == 3u && fn.children[1] && fn.children[2] &&
                   fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                   fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR &&
                   (name == "like_escape" || name == "not_like_escape" ||
                    name == "ilike_escape" || name == "not_ilike_escape")) {
            break;
        } else if (name == "left" || name == "right" || name == "substring" ||
                   name == "replace" || name == "lpad" || name == "rpad" ||
                   name == "regexp_replace" || name == "regexp_matches" ||
                   name == "regexp_full_match" || name == "regexp_extract" ||
                   name == "array_slice" || name == "list_slice" ||
                   name == "trim" || name == "ltrim" || name == "rtrim") {
            break;
        } else {
            return false;
        }
        break;
    }
    default:
        return false;
    }
    bool supported = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (supported) supported = CanEvaluateAggregateFilterTree(child, opts);
    });
    return supported;
}

bool ExtractDirectColIndex(const Expression &expr, uint32_t &out_idx) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        out_idx = static_cast<uint32_t>(expr.Cast<BoundReferenceExpression>().index);
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        out_idx = static_cast<uint32_t>(expr.Cast<BoundColumnRefExpression>().binding.column_index);
        return true;
    }
    return false;
}

const Expression *UnwrapSafeCasts(const Expression *expr) {
    int depth = 0;
    while (expr != nullptr && depth < 8 &&
           expr->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) {
            break;
        }
        expr = cast.child.get();
        ++depth;
    }
    return expr;
}

bool TryExtractConstInt64Value(const Expression &expr, int64_t &out_val) {
    const Expression *unwrapped = UnwrapSafeCasts(&expr);
    if (!unwrapped || unwrapped->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = unwrapped->Cast<BoundConstantExpression>().value;
    if (v.IsNull() || !v.type().IsIntegral()) {
        return false;
    }
    try {
        out_val = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        return true;
    } catch (...) {
        return false;
    }
}

bool TryExtractConstDoubleValue(const Expression &expr, double &out_val) {
    const Expression *unwrapped = UnwrapSafeCasts(&expr);
    if (!unwrapped || unwrapped->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = unwrapped->Cast<BoundConstantExpression>().value;
    if (v.IsNull()) {
        return false;
    }
    const LogicalTypeId tid = v.type().id();
    if (tid == LogicalTypeId::LIST || tid == LogicalTypeId::ARRAY ||
        tid == LogicalTypeId::STRUCT || tid == LogicalTypeId::MAP ||
        tid == LogicalTypeId::VARCHAR || tid == LogicalTypeId::BOOLEAN) {
        return false;
    }
    try {
        out_val = v.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
        return std::isfinite(out_val);
    } catch (...) {
        return false;
    }
}

bool CanInterpolateMedianType(const LogicalType &type) {
    if (type.HasAlias()) {
        return false;
    }
    switch (type.id()) {
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::SQLNULL:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIME_TZ:
        return true;
    default:
        return false;
    }
}

bool IsSupportedBitwiseAggIntegralType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        return true;
    default:
        return false;
    }
}

bool IsSupportedBivariateAggNumericType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::DECIMAL:
        return true;
    default:
        return false;
    }
}

bool IsCountStarBoundAggregate(const BoundAggregateExpression &ba) {
    if (ba.IsDistinct() || ba.filter != nullptr) {
        return false;
    }
    const std::string lname = StringUtil::Lower(ba.function.name);
    return lname == "count_star" || (lname == "count" && ba.children.empty());
}

bool IsFirstLikeBoundAggregate(const BoundAggregateExpression &ba) {
    if (ba.IsDistinct() || ba.children.size() != 1u) {
        return false;
    }
    const std::string lname = StringUtil::Lower(ba.function.name);
    return lname == "first" || lname == "any_value" || lname == "arbitrary";
}

bool ExtractColumnBindingFromExpr(const Expression &expr, ColumnBinding &out_binding) {
    const Expression *unwrapped = UnwrapSafeCasts(&expr);
    if (!unwrapped || unwrapped->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    const auto &colref = unwrapped->Cast<BoundColumnRefExpression>();
    if (colref.depth != 0) {
        return false;
    }
    out_binding = colref.binding;
    return true;
}

bool MatchCountGreaterThanOne(const Expression &when_expr, idx_t expected_agg_table_idx,
                              idx_t &out_count_col_idx) {
    if (when_expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        return false;
    }
    const auto &cmp = when_expr.Cast<BoundComparisonExpression>();
    if (!cmp.left || !cmp.right) {
        return false;
    }

    ColumnBinding binding(0, 0);
    int64_t rhs_val = 0;
    if (ExtractColumnBindingFromExpr(*cmp.left, binding) &&
        TryExtractConstInt64Value(*cmp.right, rhs_val)) {
        if (binding.table_index != expected_agg_table_idx) {
            return false;
        }
        if ((cmp.type == ExpressionType::COMPARE_GREATERTHAN && rhs_val == 1) ||
            (cmp.type == ExpressionType::COMPARE_GREATERTHANOREQUALTO && rhs_val == 2)) {
            out_count_col_idx = binding.column_index;
            return true;
        }
        return false;
    }

    int64_t lhs_val = 0;
    if (TryExtractConstInt64Value(*cmp.left, lhs_val) &&
        ExtractColumnBindingFromExpr(*cmp.right, binding)) {
        if (binding.table_index != expected_agg_table_idx) {
            return false;
        }
        if ((cmp.type == ExpressionType::COMPARE_LESSTHAN && lhs_val == 1) ||
            (cmp.type == ExpressionType::COMPARE_LESSTHANOREQUALTO && lhs_val == 2)) {
            out_count_col_idx = binding.column_index;
            return true;
        }
        return false;
    }
    return false;
}

bool MatchErrorScalarCall(const Expression &then_expr, std::string &out_msg) {
    const Expression *unwrapped = UnwrapSafeCasts(&then_expr);
    if (!unwrapped || unwrapped->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const auto &fn = unwrapped->Cast<BoundFunctionExpression>();
    if (StringUtil::Lower(fn.function.name) != "error") {
        return false;
    }
    if (fn.children.size() == 1u && fn.children[0]) {
        const Expression *arg = UnwrapSafeCasts(fn.children[0].get());
        if (arg && arg->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const Value &v = arg->Cast<BoundConstantExpression>().value;
            if (!v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR) {
                out_msg = StringValue::Get(v);
                return true;
            }
        }
    }
    out_msg.clear();
    return true;
}

void InspectExprForCompressedMaterialization(const Expression &expr,
                                             bool &has_integral_compress,
                                             bool &has_integral_decompress,
                                             bool &has_string_compress,
                                             bool &has_string_decompress) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname.rfind("__internal_compress_integral_", 0u) == 0u) {
            has_integral_compress = true;
        } else if (lname.rfind("__internal_decompress_integral_", 0u) == 0u) {
            has_integral_decompress = true;
        } else if (lname.rfind("__internal_compress_string_", 0u) == 0u) {
            has_string_compress = true;
        } else if (lname == "__internal_decompress_string") {
            has_string_decompress = true;
        }
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        InspectExprForCompressedMaterialization(child, has_integral_compress,
                                                has_integral_decompress, has_string_compress,
                                                has_string_decompress);
    });
}

bool ValidateIntermediateProjectionExpr(const Expression &expr, std::string &fail_reason_out) {
    std::string bad_col;
    if (HasNonBinaryVarcharCollationInExpr(expr, bad_col)) {
        fail_reason_out = "non-binary VARCHAR collation in intermediate projection: " + bad_col;
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
        expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        uint8_t dw = 0, ds = 0;
        if (!ExprProgramLowerer::TryMapLogicalTypeToDType(expr.return_type, dt, dw, ds)) {
            fail_reason_out =
                "unsupported column type in intermediate projection: " + expr.return_type.ToString();
            return false;
        }
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (IsCompressedMaterializationFunctionName(fn.function.name)) {
            // CompressedMaterialization integral & string wrappers are handled natively on GPU.
            for (size_t i = 0; i < fn.children.size(); ++i) {
                if (fn.children[i] &&
                    HasNonBinaryVarcharCollationInExpr(*fn.children[i], bad_col)) {
                    fail_reason_out =
                        "non-binary VARCHAR collation in CompressedMaterialization wrapper: " +
                        bad_col;
                    return false;
                }
            }
            return true;
        }
    }
    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::PROJECTION;
    LoweredExprProgram prog = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!prog.ok) {
        fail_reason_out = "unsupported expression in intermediate projection: " + prog.error;
        return false;
    }
    return true;
}

bool TryMatchScalarSubquerySide(const LogicalOperator &candidate,
                                ScalarSubqueryJoinRhsDesc &out_desc) {
    const LogicalOperator *cur = &candidate;
    std::vector<const LogicalProjection *> outer_projs;

    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        ScalarSubqueryErrorGuardDesc guard;
        if (MatchScalarSubqueryErrorGuard(*cur, guard)) {
            // Validate outer wrapper projections above the error guard have binary collation.
            for (size_t p = 0; p < outer_projs.size(); ++p) {
                const LogicalProjection &proj = *outer_projs[p];
                for (size_t e = 0; e < proj.expressions.size(); ++e) {
                    std::string bad_col;
                    if (proj.expressions[e] &&
                        HasNonBinaryVarcharCollationInExpr(*proj.expressions[e], bad_col)) {
                        return false;
                    }
                }
            }
            out_desc.matched = true;
            out_desc.kind = ScalarSubqueryRhsKind::FIRST_WITH_ERROR_GUARD;
            out_desc.scalar_subtree_root = &candidate;
            out_desc.scalar_aggregate = guard.scalar_aggregate;
            out_desc.error_guard = guard;
            out_desc.outer_projection_count = static_cast<uint32_t>(outer_projs.size());
            out_desc.outer_projections = outer_projs;
            return true;
        }

        if (cur->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
            const auto &agg = cur->Cast<LogicalAggregate>();
            if (!agg.groups.empty() || agg.grouping_sets.size() > 1u ||
                !agg.grouping_functions.empty()) {
                return false;
            }
            ExtendedAggregateLoweringDesc agg_desc;
            if (!LowerExtendedAggregateOperator(agg, agg_desc)) {
                return false;
            }
            for (size_t p = 0; p < outer_projs.size(); ++p) {
                const LogicalProjection &proj = *outer_projs[p];
                for (size_t e = 0; e < proj.expressions.size(); ++e) {
                    std::string proj_fail;
                    if (proj.expressions[e] &&
                        !ValidateIntermediateProjectionExpr(*proj.expressions[e], proj_fail)) {
                        return false;
                    }
                }
            }
            out_desc.matched = true;
            out_desc.kind = ScalarSubqueryRhsKind::UNGROUPED_SCALAR_AGGREGATE;
            out_desc.scalar_subtree_root = &candidate;
            out_desc.scalar_aggregate = &agg;
            out_desc.outer_projection_count = static_cast<uint32_t>(outer_projs.size());
            out_desc.outer_projections = outer_projs;
            return true;
        }

        if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION && cur->children.size() == 1u &&
            cur->children[0]) {
            outer_projs.push_back(&cur->Cast<LogicalProjection>());
            cur = cur->children[0].get();
            continue;
        }
        break;
    }

    return false;
}

} // namespace

// ============================================================================
// Extended Aggregate Admission, Scalar Quantile Extraction & GROUPING SETS
// ============================================================================

bool TryExtractScalarQuantileParams(const BoundAggregateExpression &agg_expr,
                                    double &out_q, bool &out_desc,
                                    std::string &fail_reason_out) {
    out_q = 0.5;
    out_desc = false;
    fail_reason_out.clear();

    const LogicalTypeId ret_id = agg_expr.return_type.id();
    if (ret_id == LogicalTypeId::LIST || ret_id == LogicalTypeId::ARRAY) {
        fail_reason_out = "list-returning quantile aggregate is unsupported on GPU";
        return false;
    }

    const std::string lname = StringUtil::Lower(agg_expr.function.name);
    if (lname == "median") {
        if (agg_expr.children.size() != 1u) {
            fail_reason_out = "MEDIAN requires exactly 1 argument";
            return false;
        }
        out_q = 0.5;
        out_desc = false;
        return true;
    }

    if (lname != "quantile_cont" && lname != "quantile_disc" && lname != "quantile") {
        fail_reason_out = "not a quantile aggregate function: " + agg_expr.function.name;
        return false;
    }

    // Standard bound DuckDB quantile: BindQuantile erases the 2nd argument and stores
    // QuantileBindData inside bind_info, serializable via AggregateFunction::serialize.
    if (agg_expr.bind_info && agg_expr.function.serialize) {
        try {
            MemoryStream stream;
            {
                BinarySerializer serializer(stream);
                serializer.Begin();
                agg_expr.function.serialize(serializer, agg_expr.bind_info, agg_expr.function);
                serializer.End();
            }
            stream.Rewind();
            BinaryDeserializer deserializer(stream);
            deserializer.Begin();
            vector<Value> raw_quantiles;
            vector<idx_t> order;
            bool desc = false;
            deserializer.ReadProperty(100, "quantiles", raw_quantiles);
            deserializer.ReadProperty(101, "order", order);
            deserializer.ReadProperty(102, "desc", desc);
            deserializer.End();

            if (raw_quantiles.size() != 1u) {
                fail_reason_out = "multi-quantile / list-returning quantile is unsupported on GPU";
                return false;
            }
            if (raw_quantiles[0].IsNull()) {
                fail_reason_out = "NULL quantile fraction is unsupported on GPU";
                return false;
            }
            const double q = raw_quantiles[0].DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
            if (!std::isfinite(q) || q < 0.0 || q > 1.0) {
                fail_reason_out = "quantile fraction out of [0.0, 1.0] bounds";
                return false;
            }
            out_q = q;
            out_desc = desc;
            return true;
        } catch (...) {
            fail_reason_out = "failed to decode scalar quantile bind_info";
            return false;
        }
    }

    // Fallback for synthetic BoundAggregateExpression carrying the quantile literal in children[1].
    if (agg_expr.children.size() == 2u && agg_expr.children[1]) {
        double raw_q = 0.0;
        if (!TryExtractConstDoubleValue(*agg_expr.children[1], raw_q)) {
            fail_reason_out = "non-scalar or non-constant quantile argument is unsupported on GPU";
            return false;
        }
        const bool desc = (raw_q < 0.0);
        const double abs_q = desc ? -raw_q : raw_q;
        if (!std::isfinite(abs_q) || abs_q < 0.0 || abs_q > 1.0) {
            fail_reason_out = "quantile fraction out of [0.0, 1.0] bounds";
            return false;
        }
        out_q = abs_q;
        out_desc = desc;
        return true;
    }

    fail_reason_out = "missing scalar quantile parameter metadata";
    return false;
}

bool TryClassifyExtendedAggregate(const BoundAggregateExpression &agg_expr,
                                  ExtendedAggItemDesc &out_item,
                                  bool allow_validated_recursive_filter) {
    out_item = ExtendedAggItemDesc();
    out_item.func_name = StringUtil::Lower(agg_expr.function.name);
    out_item.is_distinct = agg_expr.IsDistinct();
    out_item.has_filter = (agg_expr.filter != nullptr);

    const std::string &lname_pre = out_item.func_name;
    const bool allow_m4_order_by =
        (lname_pre == "string_agg" || lname_pre == "group_concat" || lname_pre == "listagg" ||
         lname_pre == "list" || lname_pre == "array_agg" || lname_pre == "list_agg");
    const bool allow_sort_order_by =
        (lname_pre == "mode" || lname_pre == "any_value" || lname_pre == "arbitrary" ||
         lname_pre == "first" || lname_pre == "last" || lname_pre == "arg_min" ||
         lname_pre == "argmin" || lname_pre == "min_by" || lname_pre == "arg_max" ||
         lname_pre == "argmax" || lname_pre == "max_by" || lname_pre == "arg_min_null" ||
         lname_pre == "arg_max_null");
    const bool allow_order_by = allow_m4_order_by || allow_sort_order_by;
    const bool allow_noop_order_by =
        (lname_pre == "count" || lname_pre == "count_star" || lname_pre == "sum" ||
         lname_pre == "sum_no_overflow" || lname_pre == "fsum" || lname_pre == "kahan_sum" ||
         lname_pre == "sumkahan" || lname_pre == "avg" || lname_pre == "favg" ||
         lname_pre == "min" || lname_pre == "max" || lname_pre == "var_samp" ||
         lname_pre == "variance" ||
         lname_pre == "var_pop" || lname_pre == "stddev_samp" || lname_pre == "stddev" ||
         lname_pre == "stddev_pop" || lname_pre == "corr" || lname_pre == "covar_pop" ||
         lname_pre == "covar_samp" || lname_pre == "bool_and" || lname_pre == "every" ||
         lname_pre == "bool_or" || lname_pre == "bit_and" || lname_pre == "bit_or" ||
         lname_pre == "bit_xor" || lname_pre == "median" || lname_pre == "quantile_cont" ||
         lname_pre == "quantile_disc" || lname_pre == "quantile" ||
         lname_pre == "approx_count_distinct" || lname_pre == "hll" ||
         lname_pre == "product" || lname_pre == "entropy" || lname_pre == "skewness" ||
         lname_pre == "kurtosis" || lname_pre == "kurtosis_pop" || lname_pre == "mad" ||
         lname_pre == "regr_count" || lname_pre == "regr_avgx" || lname_pre == "regr_avgy" ||
         lname_pre == "regr_sxx" || lname_pre == "regr_syy" || lname_pre == "regr_sxy" ||
         lname_pre == "regr_slope" || lname_pre == "regr_intercept" || lname_pre == "regr_r2");
    bool has_noop_order_by = false;
    if (agg_expr.order_bys && !agg_expr.order_bys->orders.empty()) {
        if (!allow_order_by && !allow_noop_order_by) {
            out_item.fail_reason =
                "ordered aggregates (ORDER BY inside aggregate) are unsupported on GPU for " +
                agg_expr.function.name;
            return false;
        }
        if (allow_m4_order_by && agg_expr.order_bys->orders.size() > TENZZA_AGG_MAX_ORDER_KEYS) {
            out_item.fail_reason =
                "ordered aggregate ORDER BY exceeds 4 keys on GPU";
            return false;
        }
        // >16 ORDER BY keys are ranked via CompositeKeyLayout / RankCompositeKeys in both
        // ops_agg_distinct_ext.cpp and ops_agg_hll_ext.cpp.
        (void)allow_sort_order_by;
        std::string ord_bad_col;
        for (size_t o = 0u; o < agg_expr.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = agg_expr.order_bys->orders[o];
            if (!ob.expression || !ResolveColumnType(ob.expression->return_type).Supported()) {
                out_item.fail_reason = "unsupported ORDER BY expression type in aggregate";
                return false;
            }
            if (HasNonBinaryVarcharCollationInExpr(*ob.expression, ord_bad_col)) {
                out_item.collation_is_non_binary = true;
                out_item.fail_reason =
                    "NON_BINARY_COLLATION: aggregate ORDER BY uses collation '" + ord_bad_col + "'";
                return false;
            }
        }
        if (allow_noop_order_by) {
            has_noop_order_by = true;
        }
    }

    // Mandatory binary-collation validation across return type and all child arguments.
    std::string bad_col;
    if (HasNonBinaryVarcharCollationInType(agg_expr.return_type, bad_col)) {
        out_item.collation_is_non_binary = true;
        out_item.fail_reason =
            "NON_BINARY_COLLATION: aggregate return type uses collation '" + bad_col + "'";
        return false;
    }
    for (size_t i = 0; i < agg_expr.children.size(); ++i) {
        if (agg_expr.children[i] &&
            HasNonBinaryVarcharCollationInExpr(*agg_expr.children[i], bad_col)) {
            out_item.collation_is_non_binary = true;
            if (i == 1u) {
                out_item.order_col_is_non_binary_collation = true;
                out_item.ext_spec.order_col_is_non_binary_collation = 1u;
            }
            out_item.fail_reason =
                "NON_BINARY_COLLATION: aggregate argument uses collation '" + bad_col + "'";
            return false;
        }
    }

    // Transport is necessary for every operand. Arithmetic below also
    // requires an appropriate logical domain, not just a matching width.
    {
        if (!ResolveColumnType(agg_expr.return_type).Supported()) {
            out_item.fail_reason =
                "unsupported aggregate return type: " + agg_expr.return_type.ToString();
            return false;
        }
        for (size_t i = 0; i < agg_expr.children.size(); ++i) {
            if (!agg_expr.children[i]) {
                out_item.fail_reason = "null aggregate argument expression";
                return false;
            }
            if (!ResolveColumnType(agg_expr.children[i]->return_type).Supported()) {
                out_item.fail_reason = "unsupported aggregate input type: " +
                                       agg_expr.children[i]->return_type.ToString();
                return false;
            }
        }
    }

    // Validate & lower universal per-aggregate FILTER (WHERE ...) predicate when present.
    if (agg_expr.filter) {
        if (HasNonBinaryVarcharCollationInExpr(*agg_expr.filter, bad_col)) {
            out_item.collation_is_non_binary = true;
            out_item.fail_reason =
                "NON_BINARY_COLLATION: aggregate FILTER predicate uses collation '" + bad_col +
                "'";
            return false;
        }
        ExprLoweringOptions filter_opts;
        filter_opts.site = ExprLoweringSite::AGG_FILTER;
        out_item.filter_program = ExprProgramLowerer::LowerExpression(*agg_expr.filter, filter_opts);
        if (!out_item.filter_program.ok &&
            (!allow_validated_recursive_filter ||
             agg_expr.filter->return_type.id() != LogicalTypeId::BOOLEAN ||
             !CanEvaluateAggregateFilterTree(*agg_expr.filter, filter_opts))) {
            out_item.fail_reason =
                "unsupported aggregate FILTER predicate: " + out_item.filter_program.error;
            return false;
        }
    }

    const std::string &lname = out_item.func_name;
    const bool is_distinct = out_item.is_distinct;

    // 1. COUNT(*) / COUNT(x) / COUNT(DISTINCT x) / multi-arg COUNT(DISTINCT a, b, ...)
    if (lname == "count_star" || (lname == "count" && agg_expr.children.empty())) {
        if (is_distinct) {
            out_item.fail_reason = "COUNT(DISTINCT *) is invalid";
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_COUNT_STAR;
        out_item.is_extended_op = has_noop_order_by;
        out_item.supported = true;
        return true;
    }
    if (lname == "count") {
        if (agg_expr.children.size() != 1u) {
            if (!is_distinct || agg_expr.children.size() < 2u) {
                out_item.fail_reason = "multi-argument non-DISTINCT COUNT is unsupported on GPU";
                return false;
            }
            out_item.agg_op = TENZZA_AGG_OP_COUNT_DISTINCT;
            out_item.is_extended_op = true;
            out_item.supported = true;
            return true;
        }
        out_item.agg_op = is_distinct ? TENZZA_AGG_OP_COUNT_DISTINCT : TENZZA_AGG_OP_COUNT;
        out_item.is_extended_op =
            has_noop_order_by ||
            (is_distinct && agg_expr.children[0]->return_type.id() == LogicalTypeId::INTERVAL);
        out_item.supported = true;
        return true;
    }

    // 2. SUM / SUM(DISTINCT ...) / FSUM / FAVG (with optional DISTINCT)
    if (lname == "fsum" || lname == "kahan_sum" || lname == "sumkahan" || lname == "favg") {
        if (agg_expr.children.size() != 1u ||
            agg_expr.children[0]->return_type.id() != LogicalTypeId::DOUBLE ||
            agg_expr.return_type.id() != LogicalTypeId::DOUBLE) {
            out_item.fail_reason = lname + " requires one DOUBLE argument";
            return false;
        }
        out_item.agg_op = lname == "favg" ? TENZZA_AGG_OP_FAVG : TENZZA_AGG_OP_FSUM;
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }
    if (lname == "sum" || lname == "sum_no_overflow") {
        if (agg_expr.children.size() != 1u) {
            out_item.fail_reason = "SUM requires exactly 1 argument";
            return false;
        }
        if (ResolveColumnType(agg_expr.children[0]->return_type).UsesKeyEncoding()) {
            out_item.fail_reason = "SUM requires a numeric input";
            return false;
        }
        if (is_distinct) {
            out_item.agg_op = TENZZA_AGG_OP_SUM_DISTINCT;
            out_item.is_extended_op = true;
        } else if (NeedsCheckedWideAccumulation(agg_expr.children[0]->return_type)) {
            out_item.agg_op = TENZZA_AGG_OP_SUM_CHECKED_I128;
            out_item.is_extended_op = true;
        } else {
            const LogicalTypeId rid = agg_expr.return_type.id();
            out_item.agg_op = (rid == LogicalTypeId::FLOAT || rid == LogicalTypeId::DOUBLE)
                                  ? TENZZA_AGG_OP_SUM_F64
                                  : TENZZA_AGG_OP_SUM_I128;
            if (has_noop_order_by) {
                out_item.is_extended_op = true;
            }
        }
        out_item.supported = true;
        return true;
    }

    // 3. AVG / AVG(DISTINCT ...)
    if (lname == "avg") {
        if (agg_expr.children.size() != 1u) {
            out_item.fail_reason = "AVG requires exactly 1 argument";
            return false;
        }
        const LogicalType &input = agg_expr.children[0]->return_type;
        const LogicalTypeId result_id = agg_expr.return_type.id();
        if (result_id == LogicalTypeId::TIME || result_id == LogicalTypeId::TIMESTAMP ||
            result_id == LogicalTypeId::TIMESTAMP_TZ) {
            const bool ok_ts_unit =
                (input.id() == result_id) ||
                (result_id == LogicalTypeId::TIMESTAMP &&
                 (input.id() == LogicalTypeId::TIMESTAMP_SEC ||
                  input.id() == LogicalTypeId::TIMESTAMP_MS ||
                  input.id() == LogicalTypeId::TIMESTAMP_NS));
            if (!ok_ts_unit) {
                out_item.fail_reason = "temporal AVG requires an input bound to the output time unit";
                return false;
            }
            out_item.agg_op = is_distinct ? TENZZA_AGG_OP_AVG_DISTINCT_DISCRETE
                                          : TENZZA_AGG_OP_AVG_DISCRETE;
            out_item.is_extended_op = true;
        } else if ((result_id == LogicalTypeId::TIME_TZ || result_id == LogicalTypeId::INTERVAL) &&
                   input.id() == result_id) {
            out_item.agg_op = result_id == LogicalTypeId::TIME_TZ ? TENZZA_AGG_OP_AVG_TIMETZ
                                                                  : TENZZA_AGG_OP_AVG_INTERVAL;
            out_item.is_extended_op = true;
        } else if (result_id != LogicalTypeId::DOUBLE || ResolveColumnType(input).UsesKeyEncoding()) {
            out_item.fail_reason = "unsupported AVG domain: " + input.ToString();
            return false;
        } else if (is_distinct) {
            out_item.agg_op = TENZZA_AGG_OP_AVG_DISTINCT;
            out_item.is_extended_op = true;
        } else if (NeedsCheckedWideAccumulation(input)) {
            out_item.agg_op = TENZZA_AGG_OP_AVG_CHECKED_I128;
            out_item.is_extended_op = true;
        } else {
            out_item.agg_op = TENZZA_AGG_OP_AVG;
            if (has_noop_order_by) {
                out_item.is_extended_op = true;
            }
        }
        out_item.supported = true;
        return true;
    }

    // 4. MIN / MAX (1-arg scalar with idempotent DISTINCT, or 2-arg top-k returning LIST)
    if (lname == "min" || lname == "max") {
        if (agg_expr.children.size() == 2u && agg_expr.return_type.id() == LogicalTypeId::LIST) {
            const LogicalType &child_t = ListType::GetChildType(agg_expr.return_type);
            if (child_t.IsNested() || !ResolveColumnType(child_t).Supported() ||
                !agg_expr.children[1]->IsFoldable() || !agg_expr.children[1]->IsScalar() ||
                agg_expr.children[1]->IsVolatile() || agg_expr.children[1]->HasParameter() ||
                agg_expr.children[1]->HasSubquery() || !agg_expr.children[1]->return_type.IsIntegral()) {
                out_item.fail_reason = lname + "(x, k) requires non-nested element type and scalar k";
                return false;
            }
            out_item.agg_op = (lname == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
            out_item.is_extended_op = true;
            out_item.supported = true;
            return true;
        }
        if (agg_expr.children.size() != 1u) {
            out_item.fail_reason = lname + " requires 1 or 2 arguments";
            return false;
        }
        out_item.agg_op = (lname == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
        out_item.is_extended_op =
            is_distinct || has_noop_order_by ||
            agg_expr.children[0]->return_type.id() == LogicalTypeId::INTERVAL;
        out_item.supported = true;
        return true;
    }

    // A representative-row rewrite is sound only with proof of functional
    // dependency. The general operator selects the qualifying input row.
    // DISTINCT is idempotent for ANY_VALUE / ARBITRARY.
    if (lname == "first" || lname == "any_value" || lname == "arbitrary" || lname == "last") {
        const bool has_explicit_order =
            (agg_expr.order_bys && !agg_expr.order_bys->orders.empty());
        const bool allow_dist = (lname == "any_value" || lname == "arbitrary" || has_explicit_order);
        if ((is_distinct && !allow_dist) || agg_expr.children.size() != 1u) {
            out_item.fail_reason = "unsupported DISTINCT or arity for " + lname;
            return false;
        }
        out_item.agg_op = lname == "any_value" ? TENZZA_AGG_OP_ANY_VALUE :
                          (lname == "last" ? TENZZA_AGG_OP_LAST : TENZZA_AGG_OP_FIRST);
        out_item.is_first_any_value = (lname != "last" && !has_explicit_order);
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    // 6. Statistical variance / stddev (with optional DISTINCT)
    if (lname == "var_samp" || lname == "variance" || lname == "var_pop" ||
        lname == "stddev_samp" || lname == "stddev" || lname == "stddev_pop") {
        if (agg_expr.children.size() != 1u) {
            out_item.fail_reason = "multi-arg statistical aggregate is unsupported";
            return false;
        }
        if (lname == "var_samp" || lname == "variance") {
            out_item.agg_op = TENZZA_AGG_OP_VAR_SAMP;
        } else if (lname == "var_pop") {
            out_item.agg_op = TENZZA_AGG_OP_VAR_POP;
        } else if (lname == "stddev_samp" || lname == "stddev") {
            out_item.agg_op = TENZZA_AGG_OP_STDDEV_SAMP;
        } else {
            out_item.agg_op = TENZZA_AGG_OP_STDDEV_POP;
        }
        if (is_distinct || has_noop_order_by) {
            out_item.is_extended_op = true;
        }
        out_item.supported = true;
        return true;
    }

    // 6b. Bivariate correlation / covariance: CORR(y, x), COVAR_POP(y, x), COVAR_SAMP(y, x)
    //     (with optional DISTINCT)
    if (lname == "corr" || lname == "covar_pop" || lname == "covar_samp") {
        if (agg_expr.children.size() != 2u) {
            out_item.fail_reason = lname + " requires exactly 2 arguments";
            return false;
        }
        if (!IsSupportedBivariateAggNumericType(agg_expr.children[0]->return_type) ||
            !IsSupportedBivariateAggNumericType(agg_expr.children[1]->return_type) ||
            (agg_expr.return_type.id() != LogicalTypeId::DOUBLE &&
             agg_expr.return_type.id() != LogicalTypeId::FLOAT)) {
            out_item.fail_reason = lname + " requires numeric arguments and floating-point output";
            return false;
        }
        if (lname == "corr") {
            out_item.agg_op = TENZZA_AGG_OP_CORR;
        } else if (lname == "covar_pop") {
            out_item.agg_op = TENZZA_AGG_OP_COVAR_POP;
        } else {
            out_item.agg_op = TENZZA_AGG_OP_COVAR_SAMP;
        }
        out_item.is_extended_op = true;
        out_item.has_order_arg = true;
        uint32_t order_idx = std::numeric_limits<uint32_t>::max();
        if (ExtractDirectColIndex(*agg_expr.children[1], order_idx)) {
            out_item.ext_spec.order_col_idx = order_idx;
        }
        out_item.supported = true;
        return true;
    }

    // 7. ARG_MIN / ARGMIN / MIN_BY & ARG_MAX / ARGMAX / MAX_BY (2-arg scalar with optional
    //    DISTINCT / ORDER BY / create_sort_key, or 3-arg top-k returning LIST)
    if (lname == "arg_min" || lname == "argmin" || lname == "min_by" ||
        lname == "arg_max" || lname == "argmax" || lname == "max_by" ||
        lname == "arg_min_null" || lname == "arg_max_null") {
        if (agg_expr.children.size() == 3u && agg_expr.return_type.id() == LogicalTypeId::LIST) {
            const LogicalType &child_t = ListType::GetChildType(agg_expr.return_type);
            if (child_t.IsNested() || !ResolveColumnType(child_t).Supported() ||
                !agg_expr.children[2]->IsFoldable() || !agg_expr.children[2]->IsScalar() ||
                agg_expr.children[2]->IsVolatile() || agg_expr.children[2]->HasParameter() ||
                agg_expr.children[2]->HasSubquery() || !agg_expr.children[2]->return_type.IsIntegral()) {
                out_item.fail_reason =
                    lname + "(v, o, k) requires non-nested element type and scalar k";
                return false;
            }
            out_item.agg_op = (lname == "arg_min" || lname == "argmin" || lname == "min_by")
                                  ? TENZZA_AGG_OP_ARG_MIN
                                  : TENZZA_AGG_OP_ARG_MAX;
            if (lname == "arg_min_null") out_item.agg_op = TENZZA_AGG_OP_ARG_MIN_NULL;
            if (lname == "arg_max_null") out_item.agg_op = TENZZA_AGG_OP_ARG_MAX_NULL;
            out_item.is_extended_op = true;
            out_item.supported = true;
            return true;
        }
        if (agg_expr.children.size() != 2u) {
            out_item.fail_reason = lname + " requires 2 or 3 arguments";
            return false;
        }
        out_item.agg_op = (lname == "arg_min" || lname == "argmin" || lname == "min_by")
                              ? TENZZA_AGG_OP_ARG_MIN
                              : TENZZA_AGG_OP_ARG_MAX;
        if (lname == "arg_min_null") out_item.agg_op = TENZZA_AGG_OP_ARG_MIN_NULL;
        if (lname == "arg_max_null") out_item.agg_op = TENZZA_AGG_OP_ARG_MAX_NULL;
        out_item.is_extended_op = true;
        out_item.has_order_arg = true;
        uint32_t order_idx = std::numeric_limits<uint32_t>::max();
        if (ExtractDirectColIndex(*agg_expr.children[1], order_idx)) {
            out_item.ext_spec.order_col_idx = order_idx;
        }
        out_item.supported = true;
        return true;
    }

    // 8. BOOL_AND / EVERY & BOOL_OR
    if (lname == "bool_and" || lname == "every" || lname == "bool_or") {
        if (agg_expr.children.size() != 1u ||
            agg_expr.children[0]->return_type.id() != LogicalTypeId::BOOLEAN) {
            out_item.fail_reason = lname + " requires 1 BOOLEAN argument";
            return false;
        }
        out_item.agg_op = (lname == "bool_or") ? TENZZA_AGG_OP_BOOL_OR : TENZZA_AGG_OP_BOOL_AND;
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    // 9. BIT_AND / BIT_OR / BIT_XOR (integral only; BIT bitstring rejected fail-closed)
    if (lname == "bit_and" || lname == "bit_or" || lname == "bit_xor") {
        if (agg_expr.children.size() != 1u) {
            out_item.fail_reason = lname + " requires exactly 1 argument";
            return false;
        }
        if (!IsSupportedBitwiseAggIntegralType(agg_expr.children[0]->return_type) ||
            !IsSupportedBitwiseAggIntegralType(agg_expr.return_type)) {
            out_item.fail_reason = lname + " only supports integral types on GPU";
            return false;
        }
        if (lname == "bit_and") {
            out_item.agg_op = TENZZA_AGG_OP_BIT_AND;
        } else if (lname == "bit_or") {
            out_item.agg_op = TENZZA_AGG_OP_BIT_OR;
        } else {
            out_item.agg_op = TENZZA_AGG_OP_BIT_XOR;
        }
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    // 10. QUANTILE_CONT / QUANTILE_DISC / QUANTILE / MEDIAN (scalar + M4 multi-point list, optional DISTINCT)
    if (lname == "quantile_cont" || lname == "quantile_disc" || lname == "quantile" ||
        lname == "median") {
        if (agg_expr.children.empty()) {
            out_item.fail_reason = "quantile/median aggregate missing input expression";
            return false;
        }
        const LogicalTypeId q_in_id = agg_expr.children[0]->return_type.id();
        const bool allow_temporal_q_key =
            (lname != "quantile_cont") &&
            (q_in_id == LogicalTypeId::INTERVAL || q_in_id == LogicalTypeId::TIME_TZ);
        if (ResolveColumnType(agg_expr.children[0]->return_type).UsesKeyEncoding() &&
            !allow_temporal_q_key) {
            out_item.fail_reason = "quantile requires a supported native value domain";
            return false;
        }
        if (agg_expr.return_type.id() == LogicalTypeId::LIST && lname != "median") {
            const LogicalType &child_ret = ListType::GetChildType(agg_expr.return_type);
            const LogicalType &in_t = agg_expr.children[0]->return_type;
            if (lname == "quantile_cont") {
                const bool ok_f64_list =
                    (child_ret.id() == LogicalTypeId::DOUBLE &&
                     ((in_t.IsIntegral() && in_t.id() != LogicalTypeId::HUGEINT &&
                       in_t.id() != LogicalTypeId::UHUGEINT) ||
                      in_t.id() == LogicalTypeId::DOUBLE));
                const bool is_sub_ts = (in_t.id() == LogicalTypeId::TIMESTAMP_SEC ||
                                        in_t.id() == LogicalTypeId::TIMESTAMP_MS ||
                                        in_t.id() == LogicalTypeId::TIMESTAMP_NS);
                const bool ok_typed_list =
                    (child_ret == in_t &&
                     (in_t.id() == LogicalTypeId::DECIMAL || in_t.id() == LogicalTypeId::FLOAT ||
                      in_t.id() == LogicalTypeId::DATE || in_t.id() == LogicalTypeId::TIME ||
                      in_t.id() == LogicalTypeId::TIMESTAMP ||
                      in_t.id() == LogicalTypeId::TIMESTAMP_TZ || is_sub_ts ||
                      in_t.id() == LogicalTypeId::HUGEINT)) ||
                    ((in_t.id() == LogicalTypeId::DATE || is_sub_ts) &&
                     child_ret.id() == LogicalTypeId::TIMESTAMP);
                if (!ok_f64_list && !ok_typed_list) {
                    out_item.fail_reason =
                        "multi-point quantile_cont unsupported for " + in_t.ToString() +
                        " -> " + agg_expr.return_type.ToString();
                    return false;
                }
            } else {
                if (child_ret != in_t) {
                    out_item.fail_reason =
                        "multi-point quantile_disc requires output child type matching input type";
                    return false;
                }
            }
            std::vector<double> qs;
            bool q_desc = false;
            if (!TryExtractMultiQuantileParams(agg_expr, qs, q_desc, out_item.fail_reason)) {
                return false;
            }
            bool has_null_q = false;
            for (size_t qi = 0u; qi < qs.size(); ++qi) {
                if (std::isnan(qs[qi])) {
                    has_null_q = true;
                    break;
                }
            }
            out_item.agg_op = (lname == "quantile_cont") ? TENZZA_AGG_OP_MULTI_QUANTILE_CONT
                                                         : TENZZA_AGG_OP_MULTI_QUANTILE_DISC;
            out_item.is_extended_op = true;
            out_item.is_m4_general_agg = (!q_desc && !has_null_q);
            out_item.is_quantile = true;
            out_item.multi_quantiles = std::move(qs);
            out_item.multi_quantile_desc = q_desc;
            out_item.supported = true;
            return true;
        }
        double q = 0.5;
        bool q_desc = false;
        if (!TryExtractScalarQuantileParams(agg_expr, q, q_desc, out_item.fail_reason)) {
            return false;
        }
        if (lname == "quantile_cont") {
            out_item.agg_op = TENZZA_AGG_OP_QUANTILE_CONT;
        } else if (lname == "median") {
            out_item.agg_op = CanInterpolateMedianType(agg_expr.children[0]->return_type)
                                  ? TENZZA_AGG_OP_QUANTILE_CONT
                                  : TENZZA_AGG_OP_QUANTILE_DISC;
        } else {
            out_item.agg_op = TENZZA_AGG_OP_QUANTILE_DISC;
        }
        out_item.is_extended_op = true;
        out_item.is_quantile = true;
        out_item.quantile_q = q;
        out_item.quantile_desc = q_desc;
        out_item.ext_spec.quantile_q = q;
        out_item.ext_spec.quantile_desc = q_desc ? 1u : 0u;
        out_item.supported = true;
        return true;
    }

    // 11. M4 Tier-1 STRING_AGG / GROUP_CONCAT / LISTAGG (with optional ORDER BY / DISTINCT / FILTER)
    if (lname == "string_agg" || lname == "group_concat" || lname == "listagg") {
        if (agg_expr.children.empty() || agg_expr.children.size() > 2u ||
            agg_expr.return_type.id() != LogicalTypeId::VARCHAR) {
            out_item.fail_reason = lname + " requires 1..2 arguments and VARCHAR return type";
            return false;
        }
        std::string sep;
        bool sep_null = false;
        if (!TryExtractStringAggSeparator(agg_expr, sep, sep_null)) {
            out_item.fail_reason = lname + " separator must be a constant VARCHAR";
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_STRING_AGG;
        out_item.is_extended_op = true;
        out_item.is_m4_general_agg = true;
        out_item.string_agg_sep = sep;
        out_item.string_agg_sep_is_null = sep_null;
        out_item.preserve_null_elements = false;
        out_item.supported = true;
        return true;
    }

    // 12. M4 Tier-1 LIST / ARRAY_AGG / LIST_AGG (with optional ORDER BY / DISTINCT / FILTER)
    if (lname == "list" || lname == "array_agg" || lname == "list_agg") {
        if (agg_expr.children.size() != 1u ||
            agg_expr.return_type.id() != LogicalTypeId::LIST) {
            out_item.fail_reason = lname + " requires 1 argument and LIST return type";
            return false;
        }
        const LogicalType &child_t = ListType::GetChildType(agg_expr.return_type);
        if (child_t.id() == LogicalTypeId::LIST || child_t.id() == LogicalTypeId::STRUCT ||
            child_t.id() == LogicalTypeId::MAP || child_t.id() == LogicalTypeId::ARRAY ||
            !ResolveColumnType(child_t).Supported()) {
            out_item.fail_reason = lname + " nested element type unsupported on GPU: " +
                                   child_t.ToString();
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_LIST_AGG;
        out_item.is_extended_op = true;
        out_item.is_m4_general_agg = true;
        out_item.preserve_null_elements = true;
        out_item.supported = true;
        return true;
    }

    // 13. M4 Tier-1 MODE(x) (with optional DISTINCT, ORDER BY, and INTERVAL)
    if (lname == "mode") {
        if (agg_expr.children.size() != 1u) {
            out_item.fail_reason = "MODE requires 1 argument";
            return false;
        }
        const LogicalTypeId cid = agg_expr.children[0]->return_type.id();
        const bool is_interval = (cid == LogicalTypeId::INTERVAL);
        if (cid == LogicalTypeId::LIST || cid == LogicalTypeId::STRUCT ||
            cid == LogicalTypeId::MAP || cid == LogicalTypeId::ARRAY ||
            (!is_interval && ResolveColumnType(agg_expr.children[0]->return_type).UsesKeyEncoding())) {
            out_item.fail_reason = "MODE input type unsupported on GPU: " +
                                   agg_expr.children[0]->return_type.ToString();
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_MODE;
        out_item.is_extended_op = true;
        out_item.is_m4_general_agg = !is_interval;
        out_item.supported = true;
        return true;
    }

    // 14. Bit-exact DuckDB 1.3.0 GPU HyperLogLog: APPROX_COUNT_DISTINCT / HLL
    if (lname == "approx_count_distinct" || lname == "hll") {
        if (agg_expr.children.size() != 1u ||
            agg_expr.return_type.id() != LogicalTypeId::BIGINT) {
            out_item.fail_reason = lname + " requires 1 argument and BIGINT return type";
            return false;
        }
        if (!IsSupportedHllInputType(agg_expr.children[0]->return_type)) {
            out_item.fail_reason = "APPROX_COUNT_DISTINCT input type unsupported for bit-exact GPU HLL: " +
                                   agg_expr.children[0]->return_type.ToString();
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_APPROX_COUNT_DISTINCT;
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    // 15. PRODUCT(x) (with optional DISTINCT)
    if (lname == "product") {
        if (agg_expr.children.size() != 1u) {
            out_item.fail_reason = "PRODUCT requires exactly 1 argument";
            return false;
        }
        if (!IsSupportedBivariateAggNumericType(agg_expr.children[0]->return_type) ||
            (agg_expr.return_type.id() != LogicalTypeId::DOUBLE &&
             agg_expr.return_type.id() != LogicalTypeId::FLOAT)) {
            out_item.fail_reason = "PRODUCT requires numeric input and floating-point output";
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_PRODUCT;
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    // 16. ENTROPY(x) (with optional DISTINCT)
    if (lname == "entropy") {
        if (agg_expr.children.size() != 1u ||
            agg_expr.return_type.id() != LogicalTypeId::DOUBLE) {
            out_item.fail_reason = "ENTROPY requires 1 argument and DOUBLE return type";
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_ENTROPY;
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    // 17. SKEWNESS / KURTOSIS / KURTOSIS_POP (with optional DISTINCT / FILTER)
    if (lname == "skewness" || lname == "kurtosis" || lname == "kurtosis_pop") {
        if (agg_expr.children.size() != 1u ||
            !IsSupportedBivariateAggNumericType(agg_expr.children[0]->return_type) ||
            agg_expr.return_type.id() != LogicalTypeId::DOUBLE) {
            out_item.fail_reason = lname + " requires 1 numeric argument and DOUBLE return type";
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_STDDEV_SAMP;
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    // 18. MAD(x) = MEDIAN(ABS(x - MEDIAN(x))) (numeric, DECIMAL, DATE/TIMESTAMP/TIMESTAMPTZ/TIME)
    if (lname == "mad") {
        if (agg_expr.children.size() != 1u) {
            out_item.fail_reason = "MAD requires exactly 1 argument";
            return false;
        }
        const LogicalType &it = agg_expr.children[0]->return_type;
        const LogicalTypeId iid = it.id();
        const LogicalTypeId rid = agg_expr.return_type.id();
        const bool ok_num =
            (IsSupportedBivariateAggNumericType(it) &&
             (rid == LogicalTypeId::DOUBLE || rid == LogicalTypeId::FLOAT ||
              rid == LogicalTypeId::DECIMAL));
        const bool ok_temp =
            ((iid == LogicalTypeId::DATE || iid == LogicalTypeId::TIMESTAMP ||
              iid == LogicalTypeId::TIMESTAMP_TZ || iid == LogicalTypeId::TIME) &&
             rid == LogicalTypeId::INTERVAL);
        if (!ok_num && !ok_temp) {
            out_item.fail_reason = "MAD unsupported for " + it.ToString() + " -> " +
                                   agg_expr.return_type.ToString();
            return false;
        }
        out_item.agg_op = TENZZA_AGG_OP_QUANTILE_CONT;
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    // 19. All 9 SQL Regression Aggregates: REGR_COUNT/AVGX/AVGY/SXX/SYY/SXY/SLOPE/INTERCEPT/R2
    if (lname == "regr_count" || lname == "regr_avgx" || lname == "regr_avgy" ||
        lname == "regr_sxx" || lname == "regr_syy" || lname == "regr_sxy" ||
        lname == "regr_slope" || lname == "regr_intercept" || lname == "regr_r2") {
        if (agg_expr.children.size() != 2u ||
            !IsSupportedBivariateAggNumericType(agg_expr.children[0]->return_type) ||
            !IsSupportedBivariateAggNumericType(agg_expr.children[1]->return_type)) {
            out_item.fail_reason = lname + " requires 2 numeric arguments";
            return false;
        }
        if (lname == "regr_count") {
            if (!agg_expr.return_type.IsIntegral()) {
                out_item.fail_reason = "REGR_COUNT requires integral return type";
                return false;
            }
            out_item.agg_op = TENZZA_AGG_OP_COUNT_STAR;
        } else {
            if (agg_expr.return_type.id() != LogicalTypeId::DOUBLE &&
                agg_expr.return_type.id() != LogicalTypeId::FLOAT) {
                out_item.fail_reason = lname + " requires floating-point return type";
                return false;
            }
            out_item.agg_op = TENZZA_AGG_OP_CORR;
        }
        out_item.is_extended_op = true;
        out_item.supported = true;
        return true;
    }

    out_item.fail_reason = "Unsupported aggregate function: " + agg_expr.function.name;
    return false;
}

bool IsExtendedAggregateFunctionSupported(const BoundAggregateExpression &agg_expr,
                                          std::string &fail_reason_out) {
    ExtendedAggItemDesc item;
    if (TryClassifyExtendedAggregate(agg_expr, item, true)) {
        fail_reason_out.clear();
        return true;
    }
    fail_reason_out = item.fail_reason;
    return false;
}

int64_t ComputeGroupingFunctionValue(const GroupingSet &grouping_set,
                                     const unsafe_vector<idx_t> &grouping_func_args) {
    int64_t grouping_value = 0;
    const idx_t n = grouping_func_args.size();
    for (idx_t i = 0; i < n; ++i) {
        if (grouping_set.find(grouping_func_args[i]) == grouping_set.end()) {
            grouping_value += (static_cast<int64_t>(1) << (n - (i + 1)));
        }
    }
    return grouping_value;
}

bool LowerExtendedAggregateOperator(const LogicalAggregate &agg,
                                    ExtendedAggregateLoweringDesc &out_desc) {
    out_desc = ExtendedAggregateLoweringDesc();
    out_desc.group_index = agg.group_index;
    out_desc.aggregate_index = agg.aggregate_index;
    out_desc.groupings_index = agg.groupings_index;
    out_desc.num_groups = static_cast<uint32_t>(agg.groups.size());
    out_desc.num_aggregates = static_cast<uint32_t>(agg.expressions.size());
    out_desc.num_grouping_functions = static_cast<uint32_t>(agg.grouping_functions.size());
    out_desc.has_grouping_sets =
        (agg.grouping_sets.size() > 1u || !agg.grouping_functions.empty() ||
         (agg.grouping_sets.size() == 1u && agg.grouping_sets[0].size() != agg.groups.size()));

    // Wider logical tuples are ranked exactly in bounded physical key blocks.
    // 1. Validate group expressions (binary collation + native-compatible type).
    std::string bad_col;
    for (size_t g = 0; g < agg.groups.size(); ++g) {
        if (!agg.groups[g]) {
            out_desc.ok = false;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.fail_reason = "null GROUP BY expression";
            return false;
        }
        if (HasNonBinaryVarcharCollationInExpr(*agg.groups[g], bad_col)) {
            out_desc.ok = false;
            out_desc.collation_is_non_binary = true;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.fail_reason =
                "NON_BINARY_COLLATION: GROUP BY key uses collation '" + bad_col + "'";
            return false;
        }
        if (!ResolveColumnType(agg.groups[g]->return_type).Supported()) {
            out_desc.ok = false;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.fail_reason =
                "unsupported GROUP BY key type: " + agg.groups[g]->return_type.ToString();
            return false;
        }
    }

    // 2. Validate GROUPING(...) function argument lists.
    for (size_t f = 0; f < agg.grouping_functions.size(); ++f) {
        const unsafe_vector<idx_t> &gargs = agg.grouping_functions[f];
        if (gargs.size() >= 63u) {
            out_desc.ok = false;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.fail_reason = "GROUPING(...) exceeds 62-bit BIGINT bitmask capacity";
            return false;
        }
        for (idx_t k = 0; k < gargs.size(); ++k) {
            if (gargs[k] >= agg.groups.size()) {
                out_desc.ok = false;
                out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                out_desc.fail_reason = "GROUPING(...) references out-of-range group index";
                return false;
            }
        }
    }

    // 3. Materialize grouping sets (single implicit set or explicit GROUPING SETS/ROLLUP/CUBE).
    if (agg.grouping_sets.empty()) {
        GroupingSet implicit_set;
        GroupingSetPlanEntry entry;
        entry.active_group_indices.reserve(agg.groups.size());
        for (idx_t g = 0; g < agg.groups.size(); ++g) {
            implicit_set.insert(g);
            entry.active_group_indices.push_back(g);
        }
        entry.is_empty_set = agg.groups.empty();
        entry.grouping_function_values.reserve(agg.grouping_functions.size());
        for (size_t f = 0; f < agg.grouping_functions.size(); ++f) {
            entry.grouping_function_values.push_back(
                ComputeGroupingFunctionValue(implicit_set, agg.grouping_functions[f]));
        }
        out_desc.grouping_sets.push_back(entry);
    } else {
        out_desc.grouping_sets.reserve(agg.grouping_sets.size());
        for (size_t s = 0; s < agg.grouping_sets.size(); ++s) {
            const GroupingSet &gset = agg.grouping_sets[s];
            GroupingSetPlanEntry entry;
            entry.is_empty_set = gset.empty();
            for (GroupingSet::const_iterator it = gset.begin(); it != gset.end(); ++it) {
                if (*it >= agg.groups.size()) {
                    out_desc.ok = false;
                    out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                    out_desc.fail_reason = "GROUPING SET contains out-of-range group index";
                    return false;
                }
                entry.active_group_indices.push_back(*it);
            }
            for (idx_t g = 0; g < agg.groups.size(); ++g) {
                if (gset.find(g) == gset.end()) {
                    entry.null_group_indices.push_back(g);
                }
            }
            entry.grouping_function_values.reserve(agg.grouping_functions.size());
            for (size_t f = 0; f < agg.grouping_functions.size(); ++f) {
                entry.grouping_function_values.push_back(
                    ComputeGroupingFunctionValue(gset, agg.grouping_functions[f]));
            }
            out_desc.grouping_sets.push_back(entry);
        }
    }

    // 4. Validate and classify every aggregate expression (including extended ops & FILTER).
    out_desc.aggs.reserve(agg.expressions.size());
    for (size_t a = 0; a < agg.expressions.size(); ++a) {
        if (!agg.expressions[a] ||
            agg.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            out_desc.ok = false;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.fail_reason = "non-aggregate expression inside LogicalAggregate";
            return false;
        }
        const auto &ba = agg.expressions[a]->Cast<BoundAggregateExpression>();
        ExtendedAggItemDesc item;
        if (!TryClassifyExtendedAggregate(ba, item, true)) {
            out_desc.ok = false;
            out_desc.collation_is_non_binary = item.collation_is_non_binary;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.fail_reason = item.fail_reason;
            out_desc.aggs.push_back(item);
            return false;
        }
        if (item.is_extended_op) {
            out_desc.has_extended_agg = true;
        }
        if (item.has_filter) {
            out_desc.has_agg_filter = true;
        }
        out_desc.aggs.push_back(item);
    }

    out_desc.ok = true;
    out_desc.support_code = TenzzaSupportCode::SUPPORTED;
    return true;
}

// ============================================================================
// Post-Optimizer Scalar-Subquery RHS Recognition
// ============================================================================

bool MatchScalarSubqueryErrorGuard(const LogicalOperator &op,
                                   ScalarSubqueryErrorGuardDesc &out_desc) {
    out_desc = ScalarSubqueryErrorGuardDesc();
    if (op.type != LogicalOperatorType::LOGICAL_PROJECTION || op.children.size() != 1u ||
        !op.children[0] ||
        op.children[0]->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return false;
    }

    const auto &proj = op.Cast<LogicalProjection>();
    const auto &agg = op.children[0]->Cast<LogicalAggregate>();
    if (!agg.groups.empty() || agg.grouping_sets.size() > 1u || !agg.grouping_functions.empty() ||
        agg.expressions.size() < 2u) {
        return false;
    }

    for (size_t e = 0; e < proj.expressions.size(); ++e) {
        if (!proj.expressions[e]) {
            continue;
        }
        const Expression *expr = UnwrapSafeCasts(proj.expressions[e].get());
        if (!expr || expr->GetExpressionClass() != ExpressionClass::BOUND_CASE) {
            continue;
        }
        const auto &ce = expr->Cast<BoundCaseExpression>();
        if (ce.case_checks.size() != 1u || !ce.case_checks[0].when_expr ||
            !ce.case_checks[0].then_expr || !ce.else_expr) {
            continue;
        }

        idx_t count_col_idx = 0;
        if (!MatchCountGreaterThanOne(*ce.case_checks[0].when_expr, agg.aggregate_index,
                                      count_col_idx)) {
            continue;
        }
        if (count_col_idx >= agg.expressions.size() || !agg.expressions[count_col_idx] ||
            agg.expressions[count_col_idx]->GetExpressionClass() !=
                ExpressionClass::BOUND_AGGREGATE) {
            continue;
        }
        const auto &count_ba = agg.expressions[count_col_idx]->Cast<BoundAggregateExpression>();
        if (!IsCountStarBoundAggregate(count_ba)) {
            continue;
        }

        std::string err_msg;
        if (!MatchErrorScalarCall(*ce.case_checks[0].then_expr, err_msg)) {
            continue;
        }

        ColumnBinding first_binding(0, 0);
        if (!ExtractColumnBindingFromExpr(*ce.else_expr, first_binding) ||
            first_binding.table_index != agg.aggregate_index ||
            first_binding.column_index >= agg.expressions.size()) {
            continue;
        }
        const idx_t first_col_idx = first_binding.column_index;
        if (!agg.expressions[first_col_idx] ||
            agg.expressions[first_col_idx]->GetExpressionClass() !=
                ExpressionClass::BOUND_AGGREGATE) {
            continue;
        }
        const auto &first_ba = agg.expressions[first_col_idx]->Cast<BoundAggregateExpression>();
        if (!IsFirstLikeBoundAggregate(first_ba)) {
            continue;
        }

        // Verify the underlying ungrouped aggregate itself is GPU-admissible.
        ExtendedAggregateLoweringDesc agg_desc;
        if (!LowerExtendedAggregateOperator(agg, agg_desc)) {
            return false;
        }

        out_desc.matched = true;
        out_desc.guard_projection = &proj;
        out_desc.scalar_aggregate = &agg;
        out_desc.first_agg_expr_idx = first_col_idx;
        out_desc.count_agg_expr_idx = count_col_idx;
        out_desc.guard_output_expr_idx = static_cast<idx_t>(e);
        out_desc.output_binding = ColumnBinding(proj.table_index, static_cast<idx_t>(e));
        out_desc.value_type = proj.expressions[e]->return_type;
        out_desc.error_message = err_msg;
        return true;
    }

    return false;
}

bool MatchScalarSubqueryJoinRhs(const LogicalOperator &join_op,
                                ScalarSubqueryJoinRhsDesc &out_desc) {
    out_desc = ScalarSubqueryJoinRhsDesc();
    if (join_op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
        join_op.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
        join_op.type != LogicalOperatorType::LOGICAL_ANY_JOIN) {
        return false;
    }
    if (join_op.children.size() != 2u || !join_op.children[0] || !join_op.children[1]) {
        return false;
    }

    // Prefer canonical RHS (children[1]); also check LHS (children[0]) when JoinOrderOptimizer
    // flipped the single-row scalar build side.
    if (TryMatchScalarSubquerySide(*join_op.children[1], out_desc)) {
        out_desc.scalar_child_idx = 1u;
        out_desc.probe_child_idx = 0u;
        return true;
    }
    if (TryMatchScalarSubquerySide(*join_op.children[0], out_desc)) {
        out_desc.scalar_child_idx = 0u;
        out_desc.probe_child_idx = 1u;
        return true;
    }
    return false;
}

// ============================================================================
// Two-Stage GPU Aggregation Across CompressedMaterialization Wrappers
// ============================================================================

bool IsCompressedMaterializationFunctionName(const std::string &raw_name) {
    const std::string lname = StringUtil::Lower(raw_name);
    return lname.rfind("__internal_compress_integral_", 0u) == 0u ||
           lname.rfind("__internal_decompress_integral_", 0u) == 0u ||
           lname.rfind("__internal_compress_string_", 0u) == 0u ||
           lname == "__internal_decompress_string";
}

bool IsCompressedMaterializationProjection(const LogicalProjection &proj,
                                           bool *out_has_integral_compress,
                                           bool *out_has_integral_decompress,
                                           bool *out_has_string_compress) {
    bool has_ic = false;
    bool has_id = false;
    bool has_sc = false;
    bool has_sd = false;
    for (size_t i = 0; i < proj.expressions.size(); ++i) {
        if (proj.expressions[i]) {
            InspectExprForCompressedMaterialization(*proj.expressions[i], has_ic, has_id, has_sc,
                                                    has_sd);
        }
    }
    if (out_has_integral_compress) {
        *out_has_integral_compress = has_ic;
    }
    if (out_has_integral_decompress) {
        *out_has_integral_decompress = has_id;
    }
    if (out_has_string_compress) {
        *out_has_string_compress = has_sc;
    }
    return has_ic || has_id || has_sc || has_sd;
}

bool MatchTwoStageGpuAggregate(const LogicalOperator &op, TwoStageGpuAggDesc &out_desc) {
    out_desc = TwoStageGpuAggDesc();
    if (op.type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        op.children.size() != 1u || !op.children[0]) {
        return false;
    }

    const auto &outer_agg = op.Cast<LogicalAggregate>();
    const LogicalOperator *cur = op.children[0].get();
    std::vector<const LogicalProjection *> mid_projs;
    bool any_cm = false;
    bool any_ic = false;
    bool any_id = false;
    bool any_sc = false;

    for (int depth = 0; depth < 6 && cur != nullptr; ++depth) {
        if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION && cur->children.size() == 1u &&
            cur->children[0]) {
            const auto &proj = cur->Cast<LogicalProjection>();
            bool ic = false, id = false, sc = false;
            if (IsCompressedMaterializationProjection(proj, &ic, &id, &sc)) {
                any_cm = true;
                any_ic = any_ic || ic;
                any_id = any_id || id;
                any_sc = any_sc || sc;
            }
            for (size_t e = 0; e < proj.expressions.size(); ++e) {
                if (proj.expressions[e] &&
                    !ValidateIntermediateProjectionExpr(*proj.expressions[e],
                                                        out_desc.fail_reason)) {
                    return false;
                }
            }
            mid_projs.push_back(&proj);
            cur = cur->children[0].get();
            continue;
        }
        break;
    }

    if (!cur || cur->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return false;
    }

    const auto &inner_agg = cur->Cast<LogicalAggregate>();
    if (!LowerExtendedAggregateOperator(outer_agg, out_desc.outer_agg_desc)) {
        out_desc.fail_reason = out_desc.outer_agg_desc.fail_reason;
        return false;
    }
    if (!LowerExtendedAggregateOperator(inner_agg, out_desc.inner_agg_desc)) {
        out_desc.fail_reason = out_desc.inner_agg_desc.fail_reason;
        return false;
    }

    out_desc.matched = true;
    out_desc.has_compressed_materialization_wrapper = any_cm;
    out_desc.has_integral_compress_wrapper = any_ic;
    out_desc.has_integral_decompress_wrapper = any_id;
    out_desc.has_string_compress_wrapper = any_sc;
    out_desc.outer_aggregate = &outer_agg;
    out_desc.inner_aggregate = &inner_agg;
    out_desc.intermediate_projections = mid_projs;
    return true;
}

} // namespace tenzza
} // namespace duckdb
