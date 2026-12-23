// SPDX-License-Identifier: Apache-2.0
// Single canonical DuckDB 1.3.0 scalar function alias resolver & fixed-offset TZ helper
// shared across planner lowerers, fusion boundary planner, and GPU expression executors.
// Strict -std=c++11 compliant.
#pragma once

#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>

namespace duckdb {
namespace tenzza {

// Canonicalizes DuckDB 1.3.0 scalar function alias names preserved verbatim in
// BoundFunctionExpression::function.name so planner & executor share one table.
inline std::string CanonicalizeDuckDbFuncName(const std::string &raw_name) {
    const std::string s = StringUtil::Lower(raw_name);
    if (s == "len" || s == "char_length" || s == "character_length") return "length";
    if (s == "ord") return "unicode";
    if (s == "@") return "abs";
    if (s == "add") return "+";
    if (s == "subtract") return "-";
    if (s == "multiply") return "*";
    if (s == "divide") return "//";
    if (s == "list_element") return "list_extract";
    if (s == "substr") return "substring";
    if (s == "instr" || s == "position") return "strpos";
    if (s == "btrim") return "trim";
    if (s == "lcase") return "lower";
    if (s == "ucase") return "upper";
    if (s == "starts_with") return "prefix";
    if (s == "ends_with") return "suffix";
    if (s == "ceiling") return "ceil";
    if (s == "to_base64") return "base64";
    if (s == "to_binary") return "bin";
    if (s == "unhex") return "from_hex";
    return s;
}

// Encodes fixed UTC offset in minutes into uint16_t bias representation used by
// engine text formatter, TRY_CAST(VARCHAR AS TIMESTAMPTZ), and STRFTIME metadata.
// Valid range: [-999, +999] minutes (+1000 bias -> non-zero; 0 maps to +00:00).
inline uint16_t EncodeFixedTzOffsetMin(int32_t offset_min) {
    return static_cast<uint16_t>(offset_min + 1000);
}

// Resolves fixed-offset (non-DST) IANA/POSIX session timezone names to exact UTC offset
// in minutes and engine tz_id (matching kTzNames[] in engine/expr/expr_in_list.hip).
// Returns false for DST-varying zones (e.g. America/New_York) so callers fail closed.
inline bool TryResolveFixedTzName(const std::string &tz_name, int32_t &offset_min_out,
                                  uint8_t &tz_id_out) {
    offset_min_out = 0;
    tz_id_out = 0u;
    if (tz_name == "UTC") { offset_min_out = 0; tz_id_out = 1u; return true; }
    if (tz_name == "GMT") { offset_min_out = 0; tz_id_out = 2u; return true; }
    if (tz_name == "Etc/UTC" || tz_name == "Etc/UCT" || tz_name == "Etc/Universal") {
        offset_min_out = 0; tz_id_out = 3u; return true;
    }
    if (tz_name == "Etc/GMT" || tz_name == "Etc/GMT+0" || tz_name == "Etc/GMT-0" ||
        tz_name == "Etc/GMT0") {
        offset_min_out = 0; tz_id_out = 4u; return true;
    }
    if (tz_name == "Asia/Shanghai" || tz_name == "PRC") {
        offset_min_out = 480; tz_id_out = 5u; return true;
    }
    if (tz_name == "Asia/Tokyo" || tz_name == "Japan") {
        offset_min_out = 540; tz_id_out = 6u; return true;
    }
    if (tz_name == "Asia/Singapore" || tz_name == "Singapore") {
        offset_min_out = 480; tz_id_out = 7u; return true;
    }
    if (tz_name == "Asia/Kolkata" || tz_name == "Asia/Calcutta") {
        offset_min_out = 330; tz_id_out = 8u; return true;
    }
    if (tz_name == "Asia/Hong_Kong" || tz_name == "Hongkong") {
        offset_min_out = 480; tz_id_out = 9u; return true;
    }
    if (tz_name == "Asia/Seoul" || tz_name == "ROK") {
        offset_min_out = 540; tz_id_out = 10u; return true;
    }
    if (tz_name == "Asia/Taipei") {
        offset_min_out = 480; tz_id_out = 11u; return true;
    }
    if (tz_name == "Asia/Dubai") {
        offset_min_out = 240; tz_id_out = 12u; return true;
    }
    if (tz_name == "Asia/Bangkok") {
        offset_min_out = 420; tz_id_out = 13u; return true;
    }
    // Support Etc/GMT+N (UTC-N) and Etc/GMT-N (UTC+N) for CAST(TIMESTAMPTZ);
    // tz_id stays 0 so %Z in STRFTIME falls back unless tz_name is in kTzNames.
    if (tz_name.size() >= 9u && tz_name.compare(0u, 7u, "Etc/GMT") == 0) {
        const char sign = tz_name[7];
        if (sign == '+' || sign == '-') {
            bool all_digits = true;
            for (size_t i = 8u; i < tz_name.size(); ++i) {
                if (tz_name[i] < '0' || tz_name[i] > '9') {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) {
                const int hrs = std::atoi(tz_name.c_str() + 8);
                if (hrs >= 0 && hrs <= 14) {
                    // POSIX Etc/GMT sign convention is inverted vs ISO-8601!
                    offset_min_out = (sign == '+') ? (-hrs * 60) : (hrs * 60);
                    tz_id_out = 0u;
                    return true;
                }
            }
        }
    }
    return false;
}

// Recognizes DuckDB 1.3.0's default SQL macro expansions for md5_number_lower / md5_number_upper:
//   lower: CAST(CAST(array_slice(CAST(CAST(md5_number(x) AS BIT) AS VARCHAR), [], 64) AS BIT) AS UBIGINT)
//   upper: CAST(CAST(array_slice(CAST(CAST(md5_number(x) AS BIT) AS VARCHAR), 65, []) AS BIT) AS UBIGINT)
inline bool MatchMd5NumberHalfBitMacro(const Expression &expr, const Expression *&arg_out,
                                       bool &is_lower_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CAST ||
        expr.return_type.id() != LogicalTypeId::UBIGINT) {
        return false;
    }
    const BoundCastExpression &c_u64 = expr.Cast<BoundCastExpression>();
    if (c_u64.try_cast || !c_u64.child ||
        c_u64.child->GetExpressionClass() != ExpressionClass::BOUND_CAST ||
        c_u64.child->return_type.id() != LogicalTypeId::BIT) {
        return false;
    }
    const BoundCastExpression &c_bit2 = c_u64.child->Cast<BoundCastExpression>();
    if (c_bit2.try_cast || !c_bit2.child ||
        c_bit2.child->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &sl = c_bit2.child->Cast<BoundFunctionExpression>();
    const std::string sl_name = StringUtil::Lower(sl.function.name);
    if (sl_name != "array_slice" || sl.children.size() != 3u ||
        !sl.children[0] || !sl.children[1] || !sl.children[2]) {
        return false;
    }
    auto is_empty_bound = [](const Expression &e) -> bool {
        if (e.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &v = e.Cast<BoundConstantExpression>().value;
        if (v.IsNull()) return true;
        if (v.type().id() == LogicalTypeId::LIST) {
            return ListValue::GetChildren(v).empty();
        }
        return false;
    };
    auto is_const_i64 = [](const Expression &e, int64_t target) -> bool {
        if (e.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &v = e.Cast<BoundConstantExpression>().value;
        if (v.IsNull() || !v.type().IsIntegral()) return false;
        return v.GetValue<int64_t>() == target;
    };
    bool is_lower = false;
    if (is_empty_bound(*sl.children[1]) && is_const_i64(*sl.children[2], 64LL)) {
        is_lower = true;
    } else if (is_const_i64(*sl.children[1], 65LL) && is_empty_bound(*sl.children[2])) {
        is_lower = false;
    } else {
        return false;
    }
    // Unwrap CAST(CAST(md5_number(x) AS BIT) AS VARCHAR)
    if (sl.children[0]->GetExpressionClass() != ExpressionClass::BOUND_CAST ||
        sl.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const BoundCastExpression &c_vchar = sl.children[0]->Cast<BoundCastExpression>();
    if (c_vchar.try_cast || !c_vchar.child ||
        c_vchar.child->GetExpressionClass() != ExpressionClass::BOUND_CAST ||
        c_vchar.child->return_type.id() != LogicalTypeId::BIT) {
        return false;
    }
    const BoundCastExpression &c_bit1 = c_vchar.child->Cast<BoundCastExpression>();
    if (c_bit1.try_cast || !c_bit1.child ||
        c_bit1.child->return_type.id() != LogicalTypeId::UHUGEINT) {
        return false;
    }
    if (c_bit1.child->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &md5fn = c_bit1.child->Cast<BoundFunctionExpression>();
        if (StringUtil::Lower(md5fn.function.name) == "md5_number" &&
            md5fn.children.size() == 1u && md5fn.children[0]) {
            const LogicalTypeId aid = md5fn.children[0]->return_type.id();
            if (aid == LogicalTypeId::VARCHAR || aid == LogicalTypeId::BLOB) {
                arg_out = md5fn.children[0].get();
                is_lower_out = is_lower;
                return true;
            }
        }
    }
    arg_out = c_bit1.child.get();
    is_lower_out = is_lower;
    return true;
}

} // namespace tenzza
} // namespace duckdb
