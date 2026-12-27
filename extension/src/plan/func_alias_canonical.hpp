// SPDX-License-Identifier: Apache-2.0
// Single canonical DuckDB 1.3.0 scalar/aggregate/table function alias resolver &
// fixed-offset TZ helper shared across planner lowerers, optimizer passes, fusion
// boundary planner, and GPU expression executors.
// Strict -std=c++11 compliant; pure plan/ leaf (zero planner/, optimizer/, executor/ includes).
#pragma once

#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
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
    if (s == "starts_with" || s == "^@") return "prefix";
    if (s == "ends_with") return "suffix";
    if (s == "ceiling") return "ceil";
    if (s == "to_base64") return "base64";
    if (s == "to_binary") return "bin";
    if (s == "unhex") return "from_hex";
    if (s == "!__postfix" || s == "!") return "factorial";
    if (s == "greatest_common_divisor") return "gcd";
    if (s == "least_common_multiple") return "lcm";
    if (s == "array_has") return "list_contains";
    if (s == "mismatches") return "hamming";
    if (s == "from_binary") return "unbin";
    if (s == "mean") return "avg";
    if (s == "editdist3") return "levenshtein";
    return s;
}

inline std::string CanonicalFuncName(const BoundFunctionExpression &fn) {
    return CanonicalizeDuckDbFuncName(fn.function.name);
}

inline std::string CanonicalFuncName(const BoundAggregateExpression &agg) {
    return CanonicalizeDuckDbFuncName(agg.function.name);
}

inline bool IsTableFunctionName(const TableFunction &tf, const char *expected) {
    return expected != nullptr && StringUtil::CIEquals(tf.name, expected);
}

// Encodes fixed UTC offset in minutes into uint16_t bias representation used by
// engine text formatter, TRY_CAST(VARCHAR AS TIMESTAMPTZ), and STRFTIME metadata.
// Valid range: [-999, +999] minutes (+1000 bias -> non-zero; 0 maps to +00:00).
inline uint16_t EncodeFixedTzOffsetMin(int32_t offset_min) {
    return static_cast<uint16_t>(offset_min + 1000);
}

// Resolves strictly constant-offset (never-DST, never-LMT) IANA/POSIX session timezone names
// to exact UTC offset in minutes and engine tz_id (matching kTzNames[] in expr_in_list.hip).
// Non-Etc IANA regional zones (e.g. Asia/Shanghai, Asia/Tokyo, America/New_York) return false
// so callers route through the full GPU TZDB transition table (`eval_tzdb_zone`) or DuckDB ICU.
inline bool TryResolveFixedTzName(const std::string &tz_name, int32_t &offset_min_out,
                                  uint8_t &tz_id_out) {
    offset_min_out = 0;
    tz_id_out = 0u;
    if (tz_name == "UTC") { offset_min_out = 0; tz_id_out = 1u; return true; }
    if (tz_name == "GMT") { offset_min_out = 0; tz_id_out = 2u; return true; }
    if (tz_name == "Etc/UTC") { offset_min_out = 0; tz_id_out = 3u; return true; }
    if (tz_name == "Etc/GMT") { offset_min_out = 0; tz_id_out = 4u; return true; }
    // Constant UTC+0 aliases whose %Z prints the literal zone name (keep tz_id = 0 so %Z fails closed).
    if (tz_name == "Etc/UCT" || tz_name == "Etc/Universal" ||
        tz_name == "Etc/GMT+0" || tz_name == "Etc/GMT-0" || tz_name == "Etc/GMT0") {
        offset_min_out = 0;
        tz_id_out = 0u;
        return true;
    }
    // Support valid IANA Etc/GMT+N (UTC-N, N in 1..12) and Etc/GMT-N (UTC+N, N in 1..14)
    // without leading zeros (matching DuckDB 1.3.0 / IANA tzdb exactly).
    // tz_id stays 0 so %Z in STRFTIME fails closed unless tz_name is in kTzNames.
    if (tz_name.size() >= 9u && tz_name.size() <= 10u &&
        tz_name.compare(0u, 7u, "Etc/GMT") == 0) {
        const char sign = tz_name[7];
        if (sign == '+' || sign == '-') {
            const size_t nlen = tz_name.size() - 8u;
            bool valid_digits = (nlen == 1u || (nlen == 2u && tz_name[8] != '0'));
            for (size_t i = 8u; valid_digits && i < tz_name.size(); ++i) {
                if (tz_name[i] < '0' || tz_name[i] > '9') {
                    valid_digits = false;
                }
            }
            if (valid_digits) {
                const int hrs = std::atoi(tz_name.c_str() + 8);
                // IANA POSIX Etc/GMT sign convention is inverted vs ISO-8601:
                // Etc/GMT+1..+12 == UTC-1..-12; Etc/GMT-1..-14 == UTC+1..+14.
                const int max_hrs = (sign == '+') ? 12 : 14;
                if (hrs >= 1 && hrs <= max_hrs) {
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
    return false;
}

} // namespace tenzza
} // namespace duckdb
