// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Dynamic temporal unit changes are licensed under LicenseRef-MITNAR-1.0.
// Interval division changes are licensed under LicenseRef-MITNAR-1.0.
// Nullable interval parsing changes are licensed under LicenseRef-MITNAR-1.0.
// Interval operand planning changes are licensed under LicenseRef-MITNAR-1.0.
// Interval multiplication changes are licensed under LicenseRef-MITNAR-1.0.
// Native struct construction changes are licensed under MITNAR-1.0. Original terms are preserved.
// Original code: Apache-2.0. Format plan and integer conversion changes: MITNAR-1.0, TenzzaLab 2026.
// The quantile ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Single source of truth for GPU expression capability classification shared across
// planner aggregate-filter validation, fragment expression admission, and fail-loud
// zero-unexpected-host-scalar runtime enforcement (SC-08).
// Strict -std=c++11 compliant; pure plan/ leaf (zero planner/, optimizer/, or executor/ includes).
#pragma once

#include "plan/column_type.hpp"
#include "plan/dynamic_scalar_specs.hpp"
#include "plan/exec_ir.hpp"
#include "plan/expr_cast_policy.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/regex_unicode_policy.hpp"
#include "tenzza_window_api.h"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class BoundAggregateExpression;
class BoundWindowExpression;
class ClientContext;
class LogicalOperator;

namespace tenzza {
namespace plan {

struct GpuBackendCapability {
    bool supports_e5_jit;
    bool supports_aot;
    bool supports_compressed_vnative;
    bool supports_tzdb_zone;
    int32_t device_count;

    GpuBackendCapability()
        : supports_e5_jit(false),
          supports_aot(false),
          supports_compressed_vnative(false),
          supports_tzdb_zone(false),
          device_count(0) {}
};

enum class ExprGpuCapability : uint8_t {
    UNSUPPORTED = 0,
    NATIVE_GPU = 1,
    ALLOWED_MASKED_HOST = 2
};

struct ExprCapabilityOptions {
    bool reject_volatile;
    ExprCapabilityOptions() : reject_volatile(true) {}
};

namespace detail {

inline void SetReason(std::string *reason_out, const std::string &msg) {
    if (reason_out != nullptr && reason_out->empty()) {
        *reason_out = msg;
    }
}

inline ExprGpuCapability CombineCapability(ExprGpuCapability a, ExprGpuCapability b) {
    if (a == ExprGpuCapability::UNSUPPORTED || b == ExprGpuCapability::UNSUPPORTED) {
        return ExprGpuCapability::UNSUPPORTED;
    }
    if (a == ExprGpuCapability::ALLOWED_MASKED_HOST ||
        b == ExprGpuCapability::ALLOWED_MASKED_HOST) {
        return ExprGpuCapability::ALLOWED_MASKED_HOST;
    }
    return ExprGpuCapability::NATIVE_GPU;
}

inline bool HasNonBinaryCollationRecursive(const LogicalType &type, std::string &coll_out) {
    switch (type.id()) {
    case LogicalTypeId::VARCHAR: {
        const std::string raw = StringType::GetCollation(type);
        const std::string lowered = StringUtil::Lower(raw);
        if (!lowered.empty() && lowered != "binary" && lowered != "posix" && lowered != "c") {
            coll_out = raw;
            return true;
        }
        return false;
    }
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return HasNonBinaryCollationRecursive(ListType::GetChildType(type), coll_out);
    case LogicalTypeId::ARRAY:
        return HasNonBinaryCollationRecursive(ArrayType::GetChildType(type), coll_out);
    case LogicalTypeId::STRUCT: {
        const auto &fields = StructType::GetChildTypes(type);
        for (size_t i = 0u; i < fields.size(); ++i) {
            if (HasNonBinaryCollationRecursive(fields[i].second, coll_out)) {
                return true;
            }
        }
        return false;
    }
    default:
        return false;
    }
}

inline bool IsCompressedMatName(const std::string &raw_name) {
    const std::string s = StringUtil::Lower(raw_name);
    return s.rfind("__internal_compress_integral_", 0u) == 0u ||
           s.rfind("__internal_decompress_integral_", 0u) == 0u ||
           s.rfind("__internal_compress_string_", 0u) == 0u ||
           s == "__internal_decompress_string";
}

inline bool IsConstVarcharOrNull(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    return v.IsNull() || v.type().id() == LogicalTypeId::VARCHAR;
}

inline bool IsConstVarcharUnitExpr(const Expression &expr, int depth = 0) {
    if (depth >= 8) {
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &c = expr.Cast<BoundCastExpression>();
        return !c.try_cast && c.child &&
               expr.return_type.id() == LogicalTypeId::VARCHAR &&
               c.child->return_type.id() == LogicalTypeId::VARCHAR &&
               IsConstVarcharUnitExpr(*c.child, depth + 1);
    }
    if (expr.return_type.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &c = expr.Cast<BoundConstantExpression>();
    return (c.return_type.id() == LogicalTypeId::VARCHAR ||
            c.return_type.id() == LogicalTypeId::SQLNULL) &&
           (c.value.IsNull() || c.value.type().id() == LogicalTypeId::VARCHAR);
}

inline bool IsDatePartFuncName(const std::string &name) {
    return name == "date_part" || name == "datepart" || name == "extract";
}

inline bool IsDateDiffOrSubFuncName(const std::string &name) {
    return name == "date_diff" || name == "datediff" ||
           name == "date_sub" || name == "datesub";
}

inline bool IsDynamicDateUnitNativeGpu(const BoundFunctionExpression &fn,
                                       const std::string &name) {
#ifdef __APPLE__
    (void)fn;
    (void)name;
    return false;
#else
    const bool is_dp = IsDatePartFuncName(name);
    const bool is_dd = !is_dp && IsDateDiffOrSubFuncName(name);
    if (!is_dp && !is_dd) {
        return false;
    }
    const size_t expected_arity = is_dp ? 2u : 3u;
    if (fn.children.size() != expected_arity || !fn.children[0] || !fn.children[1] ||
        (is_dd && !fn.children[2])) {
        return false;
    }
    if (fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        IsConstVarcharUnitExpr(*fn.children[0])) {
        return false;
    }
    const LogicalTypeId rid = fn.return_type.id();
    if (!fn.return_type.IsIntegral() || rid == LogicalTypeId::HUGEINT ||
        rid == LogicalTypeId::UHUGEINT) {
        return false;
    }
    const LogicalTypeId id1 = fn.children[1]->return_type.id();
    if (id1 != LogicalTypeId::DATE && id1 != LogicalTypeId::TIMESTAMP) {
        return false;
    }
    if (is_dd && fn.children[2]->return_type.id() != id1) {
        return false;
    }
    return true;
#endif
}

inline bool IsConstEmptyVarchar(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        expr.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    return !v.IsNull() && StringValue::Get(v).empty();
}

inline bool IsConstEmptyListBound(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    return !v.IsNull() && v.type().id() == LogicalTypeId::LIST &&
           ListValue::GetChildren(v).empty();
}

inline bool IsDynamicIntArgType(const LogicalType &t) {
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

inline const Expression *UnwrapNonTryCasts(const Expression *expr) {
    int depth = 0;
    while (expr != nullptr && depth < 8 &&
           expr->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &c = expr->Cast<BoundCastExpression>();
        if (c.try_cast || !c.child) {
            break;
        }
        expr = c.child.get();
        ++depth;
    }
    return expr;
}

inline bool TryReadConstInt64(const Expression &expr, int64_t &out_val) {
    const Expression *u = UnwrapNonTryCasts(&expr);
    if (!u || u->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = u->Cast<BoundConstantExpression>().value;
    if (v.IsNull() || !v.type().IsIntegral()) {
        return false;
    }
    out_val = v.GetValue<int64_t>();
    return true;
}

inline bool MatchSplitPartCoalesce(const Expression &expr, const Expression **src_out,
                                   const Expression **delim_out, const Expression **idx_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        expr.GetExpressionType() != ExpressionType::OPERATOR_COALESCE ||
        expr.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const auto &op = expr.Cast<BoundOperatorExpression>();
    if (op.children.size() != 2u || !op.children[0] || !op.children[1] ||
        !IsConstEmptyVarchar(*op.children[1]) ||
        op.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const auto &ext_fn = op.children[0]->Cast<BoundFunctionExpression>();
    const std::string ext_name = CanonicalizeDuckDbFuncName(ext_fn.function.name);
    if ((ext_name != "array_extract" && ext_name != "list_extract") ||
        ext_fn.children.size() != 2u || !ext_fn.children[0] || !ext_fn.children[1] ||
        ext_fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !ext_fn.children[1]->return_type.IsIntegral() ||
        ext_fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const auto &sp_fn = ext_fn.children[0]->Cast<BoundFunctionExpression>();
    const std::string sp_name = CanonicalizeDuckDbFuncName(sp_fn.function.name);
    if ((sp_name != "string_split" && sp_name != "str_split" &&
         sp_name != "string_to_array" && sp_name != "split") ||
        sp_fn.children.size() != 2u || !sp_fn.children[0] || !sp_fn.children[1] ||
        sp_fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        sp_fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    if (src_out) *src_out = sp_fn.children[0].get();
    if (delim_out) *delim_out = sp_fn.children[1].get();
    if (idx_out) *idx_out = ext_fn.children[1].get();
    return true;
}

inline bool IsSupportedBoundOperator(const BoundOperatorExpression &op) {
    const ExpressionType et = op.GetExpressionType();
    return (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1u) ||
           (et == ExpressionType::OPERATOR_NULLIF && op.children.size() == 2u) ||
           ((et == ExpressionType::OPERATOR_IS_NULL ||
             et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1u) ||
           (et == ExpressionType::OPERATOR_COALESCE && !op.children.empty()) ||
           ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
            !op.children.empty()) ||
           (et == ExpressionType::OPERATOR_TRY && op.children.size() == 1u);
}

inline bool IsNestedTextLeaf(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::VARCHAR:
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
        return true;
    default: return false;
    }
}

inline bool IsNativeNestedText(const LogicalType &type) {
    if (type.id() == LogicalTypeId::LIST) return IsNestedTextLeaf(ListType::GetChildType(type));
    if (type.id() == LogicalTypeId::MAP)
        return IsNestedTextLeaf(MapType::KeyType(type)) && IsNestedTextLeaf(MapType::ValueType(type));
    if (type.id() != LogicalTypeId::STRUCT) return false;
    const auto &fields = StructType::GetChildTypes(type);
    for (const auto &field : fields) if (!IsNestedTextLeaf(field.second)) return false;
    return !fields.empty();
}

// Constructor arguments are positional even when STRUCT_PACK binds field names.
// The parent is always valid, including tuples whose fields are all NULL.
inline bool IsNativeStructConstructor(const BoundFunctionExpression &fn, const std::string &name) {
    if ((name != "row" && name != "struct_pack") || fn.return_type.id() != LogicalTypeId::STRUCT ||
        !ResolveColumnType(fn.return_type).IsNativeNested()) return false;
    const auto &fields = StructType::GetChildTypes(fn.return_type);
    if (fields.empty() || fields.size() != fn.children.size()) return false;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (!fn.children[i] || fn.children[i]->return_type != fields[i].second) return false;
    }
    return true;
}

inline bool NativeNestedExtract(const BoundFunctionExpression &fn, const std::string &name, idx_t &field) {
    if (name != "struct_extract" && name != "map_extract_value") return false;
    if (fn.children.size() != 2 || !fn.children[0] || !fn.children[1]) return false;
    const auto &type = fn.children[0]->return_type;
    const auto &key = *fn.children[1];
    std::string coll;
    if (!IsNestedTextLeaf(fn.return_type) || HasNonBinaryCollationRecursive(type, coll) ||
        HasNonBinaryCollationRecursive(key.return_type, coll)) return false;
    if (name == "map_extract_value" && type.id() == LogicalTypeId::MAP)
        return MapType::KeyType(type).id() == LogicalTypeId::VARCHAR &&
               key.return_type.id() == LogicalTypeId::VARCHAR && MapType::ValueType(type) == fn.return_type;
    if (name != "struct_extract" || type.id() != LogicalTypeId::STRUCT ||
        key.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const auto &value = key.Cast<BoundConstantExpression>().value;
    if (value.IsNull() || value.type().id() != LogicalTypeId::VARCHAR) return false;
    const auto &fields = StructType::GetChildTypes(type);
    for (field = 0; field < fields.size(); ++field) {
        if (StringUtil::CIEquals(fields[field].first, StringValue::Get(value)))
            return fields[field].second == fn.return_type;
    }
    return false;
}

inline bool IsNativeGpuCastPair(const LogicalType &src, const LogicalType &dst) {
    if (!ResolveColumnType(src).Supported() || !ResolveColumnType(dst).Supported()) {
        return false;
    }
    if (src == dst || src.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    uint64_t meta = 0u;
    if (PlanGpuCast(src, dst, meta)) {
        return true;
    }
    const LogicalTypeId sid = src.id();
    const LogicalTypeId did = dst.id();
    if (sid == LogicalTypeId::ARRAY && did == LogicalTypeId::LIST) {
        const idx_t dim = ArrayType::GetSize(src);
        const LogicalType &elem_t = ArrayType::GetChildType(src);
        return dim >= 1u && !elem_t.IsNested() && elem_t == ListType::GetChildType(dst);
    }
    if (did == LogicalTypeId::VARCHAR) {
        if (IsNativeNestedText(src)) return true;
        if (sid == LogicalTypeId::ARRAY) {
            const idx_t dim = ArrayType::GetSize(src);
            const LogicalType &elem_t = ArrayType::GetChildType(src);
            return dim >= 1u && dim <= 16u && !elem_t.IsNested() &&
                   elem_t.id() != LogicalTypeId::VARCHAR &&
                   elem_t.id() != LogicalTypeId::BLOB &&
                   elem_t.id() != LogicalTypeId::INTERVAL &&
                   IsNativeGpuCastPair(elem_t, dst);
        }
        switch (sid) {
        case LogicalTypeId::BOOLEAN:
        case LogicalTypeId::TINYINT:
        case LogicalTypeId::SMALLINT:
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::BIGINT:
        case LogicalTypeId::UTINYINT:
        case LogicalTypeId::USMALLINT:
        case LogicalTypeId::UINTEGER:
        case LogicalTypeId::UBIGINT:
        case LogicalTypeId::DECIMAL:
        case LogicalTypeId::FLOAT:
        case LogicalTypeId::DOUBLE:
        case LogicalTypeId::HUGEINT:
        case LogicalTypeId::UHUGEINT:
        case LogicalTypeId::UUID:
        case LogicalTypeId::DATE:
        case LogicalTypeId::TIME:
        case LogicalTypeId::TIME_TZ:
        case LogicalTypeId::TIMESTAMP_SEC:
        case LogicalTypeId::TIMESTAMP_MS:
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_NS:
        case LogicalTypeId::TIMESTAMP_TZ:
        case LogicalTypeId::BLOB:
        case LogicalTypeId::INTERVAL:
            return true;
        default:
            return false;
        }
    }
    if (sid == LogicalTypeId::VARCHAR) {
        switch (did) {
        case LogicalTypeId::TINYINT:
        case LogicalTypeId::SMALLINT:
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::BIGINT:
        case LogicalTypeId::UTINYINT:
        case LogicalTypeId::USMALLINT:
        case LogicalTypeId::UINTEGER:
        case LogicalTypeId::UBIGINT:
        case LogicalTypeId::FLOAT:
        case LogicalTypeId::DOUBLE:
        case LogicalTypeId::BOOLEAN:
        case LogicalTypeId::DATE:
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_TZ:
        case LogicalTypeId::TIMESTAMP_SEC:
        case LogicalTypeId::TIMESTAMP_MS:
        case LogicalTypeId::TIMESTAMP_NS:
        case LogicalTypeId::TIME:
#ifndef __APPLE__
        case LogicalTypeId::TIME_TZ:
#endif
        case LogicalTypeId::HUGEINT:
        case LogicalTypeId::UHUGEINT:
        case LogicalTypeId::UUID:
        case LogicalTypeId::BLOB:
            return true;
        case LogicalTypeId::DECIMAL: {
            const uint8_t w = DecimalType::GetWidth(dst);
            return w >= 1u && w <= 38u;
        }
        default:
            return false;
        }
    }
    if (sid == LogicalTypeId::TIMESTAMP_TZ || did == LogicalTypeId::TIMESTAMP_TZ) {
        const LogicalTypeId other = (sid == LogicalTypeId::TIMESTAMP_TZ) ? did : sid;
        if (other == LogicalTypeId::TIMESTAMP || other == LogicalTypeId::DATE) {
            return true;
        }
        return did == LogicalTypeId::TIMESTAMP_TZ &&
               (sid == LogicalTypeId::TIMESTAMP_SEC || sid == LogicalTypeId::TIMESTAMP_MS ||
                sid == LogicalTypeId::TIMESTAMP_NS);
    }
    if ((sid == LogicalTypeId::TIME_TZ && did == LogicalTypeId::TIME) ||
        (sid == LogicalTypeId::TIME && did == LogicalTypeId::TIME_TZ)) {
        return true;
    }
    if (sid == LogicalTypeId::UHUGEINT || did == LogicalTypeId::UHUGEINT) {
        const LogicalType &other = (sid == LogicalTypeId::UHUGEINT) ? dst : src;
        return other.IsIntegral() || other.id() == LogicalTypeId::FLOAT ||
               other.id() == LogicalTypeId::DOUBLE || other.id() == LogicalTypeId::BOOLEAN;
    }
    return false;
}

inline uint8_t IntervalConstructorUnit(const std::string &name) {
    static const char *const names[] = {
        "to_years", "to_months", "to_quarters", "to_weeks", "to_days", "to_hours", "to_minutes",
        "to_seconds", "to_milliseconds", "to_microseconds", "to_decades", "to_centuries", "to_millennia"
    };
    for (uint8_t i = 0u; i < sizeof(names) / sizeof(names[0]); ++i)
        if (name == names[i]) return static_cast<uint8_t>(i + 1u);
    return 0u;
}

inline bool IsToIntervalFuncName(const std::string &name) {
    return IntervalConstructorUnit(name) != 0u;
}

inline bool IsIntervalExtractUnitFuncName(const std::string &name) {
    return name == "extract" || name == "date_part" || name == "datepart" ||
           name == "year" || name == "quarter" || name == "month" || name == "day" ||
           name == "dayofmonth" || name == "hour" || name == "minute" || name == "second" ||
           name == "millisecond" || name == "milliseconds" || name == "microsecond" ||
           name == "microseconds" || name == "nanosecond" || name == "nanoseconds" ||
           name == "decade" || name == "century" || name == "millennium" ||
           name == "epoch" || name == "epoch_ms" || name == "epoch_us" || name == "epoch_ns";
}

inline bool IsM6VectorFuncName(const std::string &name) {
    return name == "array_distance" || name == "<->" || name == "array_cosine_similarity" ||
           name == "array_cosine_distance" || name == "<=>" ||
           name == "array_inner_product" || name == "array_dot_product";
}

inline bool IsNativeGpuScalarFuncName(const std::string &name) {
    // Arithmetic, Bitwise, Math, Utility
    if (name == "+" || name == "-" || name == "*" || name == "/" || name == "//" ||
        name == "%" || name == "mod" || name == "negate" || name == "abs" || name == "sign" ||
        name == "ceil" || name == "floor" || name == "round" || name == "trunc" ||
        name == "sqrt" || name == "cbrt" || name == "ln" || name == "log" || name == "log10" ||
        name == "log2" || name == "exp" || name == "pow" || name == "power" || name == "**" ||
        name == "^" || name == "&" || name == "|" || name == "#" || name == "<<" ||
        name == ">>" || name == "~" || name == "xor" || name == "bit_count" ||
        name == "isfinite" || name == "isinf" || name == "isnan" || name == "signbit" ||
        name == "fdiv" || name == "even" || name == "factorial" || name == "gamma" ||
        name == "lgamma" || name == "gcd" || name == "lcm" || name == "nextafter" ||
        name == "pi" || name == "sin" || name == "cos" || name == "tan" || name == "asin" ||
        name == "acos" || name == "atan" || name == "atan2" || name == "sinh" ||
        name == "cosh" || name == "tanh" || name == "asinh" || name == "acosh" ||
        name == "atanh" || name == "cot" || name == "degrees" || name == "radians" ||
        name == "greatest" || name == "least" || name == "nullif" ||
        name == "constant_or_null" || name == "error") {
        return true;
    }
    // String, Regex, Hash, Encode, Similarity
    if (name == "concat" || name == "concat_ws" || name == "||" || name == "length" ||
        name == "strlen" || name == "octet_length" || name == "bit_length" ||
        name == "lower" || name == "upper" || name == "trim" || name == "ltrim" ||
        name == "rtrim" || name == "left" || name == "right" || name == "substring" ||
        name == "reverse" || name == "repeat" || name == "replace" || name == "translate" ||
        name == "lpad" || name == "rpad" || name == "chr" || name == "ascii" ||
        name == "unicode" || name == "strpos" || name == "prefix" || name == "suffix" ||
        name == "contains" || name == "split_part" || name == "~~" || name == "~~*" ||
        name == "!~~" || name == "!~~*" || name == "like_escape" ||
        name == "not_like_escape" || name == "ilike_escape" || name == "not_ilike_escape" ||
        name == "glob" || name == "~~~" || name == "!~~~" || name == "similar_to" ||
        name == "not_similar_to" || name == "regexp_matches" ||
        name == "regexp_full_match" || name == "regexp_extract" ||
        name == "regexp_replace" || name == "regexp_escape" || name == "strip_accents" ||
        name == "length_grapheme" || name == "left_grapheme" || name == "right_grapheme" ||
        name == "substring_grapheme" || name == "substr_grapheme" ||
        name == "parse_dirname" || name == "parse_dirpath" || name == "parse_filename" ||
        name == "printf" || name == "format" || name == "hash" || name == "md5" ||
        name == "md5_number" || name == "md5_number_lower" || name == "md5_number_upper" ||
        name == "sha1" || name == "sha256" || name == "hex" || name == "to_hex" ||
        name == "from_hex" || name == "base64" || name == "from_base64" || name == "bin" ||
        name == "unbin" || name == "to_base" || name == "url_encode" || name == "url_decode" ||
        name == "encode" || name == "decode" || name == "hamming" || name == "jaccard" ||
        name == "jaro_similarity" || name == "jaro_winkler_similarity") {
        return true;
    }
    // Temporal & TZDB
    if (IsIntervalExtractUnitFuncName(name) || IsToIntervalFuncName(name) ||
        name == "date_trunc" || name == "datetrunc" || name == "dow" || name == "dayofweek" ||
        name == "isodow" || name == "doy" || name == "dayofyear" || name == "week" ||
        name == "weekday" || name == "weekofyear" || name == "isoyear" || name == "yearweek" ||
        name == "era" || name == "julian" || name == "date_diff" || name == "datediff" ||
        name == "date_sub" || name == "datesub" || name == "strftime" || name == "strptime" ||
        name == "try_strptime" || name == "__tenzza_try_op_strptime" || name == "make_date" ||
        name == "make_timestamp" ||
        name == "make_timestamp_ns" || name == "make_timestamptz" || name == "make_time" ||
        name == "to_timestamp" || name == "last_day" || name == "time_bucket" ||
        name == "age" || name == "timezone" || name == "timezone_hour" ||
        name == "timezone_minute" || name == "dayname" || name == "monthname" ||
        name == "normalized_interval" || name == "timetz_byte_comparable") {
        return true;
    }
    // M6 JSON & Vector
    if (name == "json_extract" || name == "json_extract_path" || name == "->" ||
        name == "json_extract_string" || name == "json_extract_path_text" || name == "->>" ||
        name == "json_type" || name == "json_array_length" || name == "json_exists" ||
        IsM6VectorFuncName(name)) {
        return true;
    }
    return false;
}

inline bool IsGpuStrptimeFormatSupported(const std::string &fmt) {
    if (fmt.empty() || fmt.size() > 128u) {
        return false;
    }
    uint8_t lit_used = 0u;
    uint8_t ntoks = 0u;
    uint8_t cur_lit_len = 0u;
    for (size_t i = 0u; i < fmt.size(); ++i) {
        if (fmt[i] != '%') {
            if (lit_used >= 128u) return false;
            ++lit_used;
            ++cur_lit_len;
            continue;
        }
        if (i + 1u >= fmt.size()) return false;
        char c = fmt[++i];
        if (c == '%') {
            if (lit_used >= 128u) return false;
            ++lit_used;
            ++cur_lit_len;
            continue;
        }
        if (cur_lit_len > 0u) {
            if (ntoks >= 48u) return false;
            ++ntoks;
            cur_lit_len = 0u;
        }
        if (c == '-') {
            if (i + 1u >= fmt.size()) return false;
            c = fmt[++i];
        }
        if (c == 'T' || c == 'X' || c == 'x') {
            if (ntoks + 5u > 48u || lit_used + 2u > 128u) return false;
            ntoks = static_cast<uint8_t>(ntoks + 5u);
            lit_used = static_cast<uint8_t>(lit_used + 2u);
            continue;
        }
        if (c == 'c') {
            if (ntoks + 11u > 48u || lit_used + 5u > 128u) return false;
            ntoks = static_cast<uint8_t>(ntoks + 11u);
            lit_used = static_cast<uint8_t>(lit_used + 5u);
            continue;
        }
        switch (c) {
        case 'Y': case 'y': case 'm': case 'd': case 'H': case 'I': case 'M':
        case 'S': case 'f': case 'g': case 'n': case 'p': case 'b': case 'h':
        case 'B': case 'j': case 'z': case 'a': case 'A': case 'w': case 'u':
            if (ntoks >= 48u) return false;
            ++ntoks;
            break;
        default:
            return false;
        }
    }
    if (cur_lit_len > 0u) {
        if (ntoks >= 48u) return false;
        ++ntoks;
    }
    return true;
}

inline bool ExtractGpuStrptimeFormats(const Expression &expr, bool &all_null_out,
                                      std::vector<std::string> *fmts_out = nullptr) {
    all_null_out = false;
    if (fmts_out) fmts_out->clear();
    const LogicalType &rt = expr.return_type;
    if (rt.id() == LogicalTypeId::SQLNULL) {
        all_null_out = true;
        return true;
    }
    const bool is_str = (rt.id() == LogicalTypeId::VARCHAR);
    const bool is_list = (rt.id() == LogicalTypeId::LIST &&
                          ListType::GetChildType(rt).id() == LogicalTypeId::VARCHAR);
    if (!is_str && !is_list) {
        return false;
    }
    const Expression *cur = &expr;
    for (int depth = 0; depth < 8 && cur &&
                        cur->GetExpressionClass() == ExpressionClass::BOUND_CAST;
         ++depth) {
        const auto &ce = cur->Cast<BoundCastExpression>();
        if (ce.try_cast || !ce.child) return false;
        if (ce.child->return_type.id() == LogicalTypeId::SQLNULL) {
            all_null_out = true;
            return true;
        }
        if (ce.child->return_type != ce.return_type) return false;
        cur = ce.child.get();
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = cur->Cast<BoundConstantExpression>().value;
    if (v.IsNull()) {
        all_null_out = true;
        return true;
    }
    if (is_str) {
        if (v.type().id() != LogicalTypeId::VARCHAR) return false;
        const std::string s = StringValue::Get(v);
        if (!IsGpuStrptimeFormatSupported(s)) return false;
        if (fmts_out) fmts_out->push_back(s);
        return true;
    }
    if (v.type().id() != LogicalTypeId::LIST) return false;
    const auto &elems = ListValue::GetChildren(v);
    if (elems.empty() || elems.size() > 32u) return false;
    for (size_t i = 0u; i < elems.size(); ++i) {
        if (!elems[i].IsNull() && elems[i].type().id() != LogicalTypeId::VARCHAR) return false;
        const std::string s = elems[i].IsNull() ? std::string("NULL") : StringValue::Get(elems[i]);
        if (!IsGpuStrptimeFormatSupported(s)) return false;
        if (fmts_out) fmts_out->push_back(s);
    }
    return true;
}

inline bool IsGpuStrptimeSupported(const BoundFunctionExpression &fn, const std::string &name) {
    if (name != "strptime" && name != "try_strptime" && name != "__tenzza_try_op_strptime") {
        return false;
    }
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) {
        return false;
    }
    const LogicalTypeId c0 = fn.children[0]->return_type.id();
    if (c0 != LogicalTypeId::VARCHAR && c0 != LogicalTypeId::SQLNULL) {
        return false;
    }
    const LogicalTypeId rid = fn.return_type.id();
    if (rid != LogicalTypeId::TIMESTAMP && rid != LogicalTypeId::TIMESTAMP_TZ &&
        rid != LogicalTypeId::TIMESTAMP_NS) {
        return false;
    }
    bool all_null = false;
    return ExtractGpuStrptimeFormats(*fn.children[1], all_null, nullptr);
}

inline bool IsGpuJsonFuncName(const std::string &name) {
    return name == "json_extract" || name == "json_extract_path" || name == "->" ||
           name == "json_extract_string" || name == "json_extract_path_text" || name == "->>" ||
           name == "json_type" || name == "json_array_length" || name == "json_exists";
}

// Mirrors engine/expr/json_eval.hpp::compilePath + ops_m6_longtail.cpp::ConstantText.
// Rejects RFC-6901 JSON Pointers ("", "/..."), wildcards, negative/slice/end-relative
// indices, recursive descent, depth > 16, unrooted quoted keys, and invalid UTF-8/escapes.
inline bool IsGpuJsonPathSupported(const std::string &path) {
    if (path.empty() || path[0] == '/' || path.size() > UINT32_MAX ||
        path.find('\0') != std::string::npos) {
        return false;
    }
    const uint8_t *bytes = reinterpret_cast<const uint8_t *>(path.data());
    const size_t n = path.size();
    size_t pos = 0u;
    auto peek = [&]() -> int { return pos < n ? static_cast<int>(bytes[pos]) : -1; };
    auto take = [&]() -> int { return pos < n ? static_cast<int>(bytes[pos++]) : -1; };
    auto eat = [&](int v) -> bool { if (peek() != v) return false; ++pos; return true; };
    auto is_digit = [&]() -> bool { const int c = peek(); return c >= '0' && c <= '9'; };
    auto hex4 = [&]() -> int {
        int val = 0;
        for (int part = 0; part < 4; ++part) {
            const int ch = take();
            if (ch >= '0' && ch <= '9') val = val * 16 + ch - '0';
            else if ((ch | 32) >= 'a' && (ch | 32) <= 'f') val = val * 16 + (ch | 32) - 'a' + 10;
            else return -1;
        }
        return val;
    };
    auto literal_byte = [&]() -> bool {
        const int lead = take();
        if (lead < 0x20) return false;
        if (lead < 128) return true;
        if (lead < 0xc2 || lead > 0xf4) return false;
        int tail = lead < 0xe0 ? 1 : (lead < 0xf0 ? 2 : 3);
        const int nxt = peek();
        if ((lead == 0xe0 && nxt < 0xa0) || (lead == 0xed && nxt >= 0xa0) ||
            (lead == 0xf0 && nxt < 0x90) || (lead == 0xf4 && nxt >= 0x90)) {
            return false;
        }
        while (tail--) {
            const int b = take();
            if (b < 128 || b > 191) return false;
        }
        return true;
    };
    auto read_quoted = [&](int quote) -> bool {
        if (!eat(quote)) return false;
        while (!eat(quote)) {
            if (!eat('\\')) {
                if (!literal_byte()) return false;
                continue;
            }
            const int esc = take();
            switch (esc) {
            case '\'': if (quote != '\'') return false; break;
            case '"': case '/': case '\\':
            case 'b': case 'f': case 'n': case 'r': case 't': break;
            case 'u': {
                const int scalar = hex4();
                if (scalar < 0 || (scalar >= 0xdc00 && scalar <= 0xdfff)) return false;
                if (scalar >= 0xd800 && scalar < 0xdc00) {
                    if (!eat('\\') || !eat('u')) return false;
                    const int low = hex4();
                    if (low < 0xdc00 || low > 0xdfff) return false;
                }
                break;
            }
            default: return false;
            }
        }
        return true;
    };
    const bool rooted = eat('$');
    uint32_t steps = 0u;
    while (peek() >= 0) {
        if (steps == 16u) return false;
        ++steps;
        const bool bracket = rooted && eat('[');
        if (bracket && is_digit()) {
            uint32_t idx = 0u;
            do {
                const uint32_t d = static_cast<uint32_t>(take() - '0');
                if (idx > (UINT32_MAX - d) / 10u) return false;
                idx = idx * 10u + d;
            } while (is_digit());
        } else {
            if (rooted && !bracket && !eat('.')) return false;
            const int c = peek();
            if (c == '"') {
                if (!rooted || !read_quoted(c)) return false;
            } else if (c == '\'') {
                return false;
            } else {
                if (bracket) return false;
                const size_t start = pos;
                while (peek() >= 0 && (!rooted || (peek() != '.' && peek() != '['))) {
                    const int cur = peek();
                    if (cur == '*' || (rooted && (cur == ']' || cur == '\\' ||
                                                  cur == '"' || cur == '?'))) {
                        return false;
                    }
                    if (!literal_byte()) return false;
                }
                if (pos == start) return false;
            }
        }
        if (bracket && !eat(']')) return false;
        if (!rooted && peek() >= 0) return false;
    }
    return true;
}

inline bool IsGpuJsonFuncSupported(const BoundFunctionExpression &fn, const std::string &name) {
    if (!IsGpuJsonFuncName(name) || fn.children.empty() || fn.children.size() > 2u ||
        !fn.children[0] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const LogicalTypeId rid = fn.return_type.id();
    if (name == "json_array_length") {
        if (rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::UBIGINT) return false;
    } else if (name == "json_exists") {
        if (rid != LogicalTypeId::BOOLEAN) return false;
    } else {
        if (rid != LogicalTypeId::VARCHAR) return false;
    }
    if (fn.children.size() == 1u) {
        return name == "json_type" || name == "json_array_length";
    }
    if (!fn.children[1] || fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const Expression *pexpr = fn.children[1].get();
    for (int depth = 0; depth < 8 && pexpr &&
                        pexpr->GetExpressionClass() == ExpressionClass::BOUND_CAST;
         ++depth) {
        const auto &ce = pexpr->Cast<BoundCastExpression>();
        if (ce.try_cast || !ce.child || ce.child->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        pexpr = ce.child.get();
    }
    if (!pexpr || pexpr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &pv = pexpr->Cast<BoundConstantExpression>().value;
    if (pv.IsNull() || pv.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    return IsGpuJsonPathSupported(StringValue::Get(pv));
}

inline bool IsVarcharBracketSliceOrExtract(const BoundFunctionExpression &fn,
                                           const std::string &name) {
    if ((name == "array_slice" || name == "list_slice") && fn.children.size() == 3u &&
        fn.children[0] && fn.children[1] && fn.children[2] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        const bool b1 = IsConstEmptyListBound(*fn.children[1]) ||
                        fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL ||
                        IsDynamicIntArgType(fn.children[1]->return_type);
        const bool b2 = IsConstEmptyListBound(*fn.children[2]) ||
                        fn.children[2]->return_type.id() == LogicalTypeId::SQLNULL ||
                        IsDynamicIntArgType(fn.children[2]->return_type);
        return b1 && b2;
    }
    if ((name == "array_extract" || name == "list_extract") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        return fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL ||
               IsDynamicIntArgType(fn.children[1]->return_type);
    }
    return false;
}

inline bool IsConstIntegralOrNull(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &ce = expr.Cast<BoundCastExpression>();
        return ce.child && !ce.try_cast && ce.return_type.IsIntegral() &&
               IsConstIntegralOrNull(*ce.child);
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    if (v.IsNull()) {
        return true;
    }
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
        return true;
    default:
        return false;
    }
}

inline const Expression *UnwrapFixedArrayArg(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::ARRAY) {
        return &expr;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST &&
        expr.return_type.id() == LogicalTypeId::LIST) {
        const auto &ce = expr.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child && ce.child->return_type.id() == LogicalTypeId::ARRAY &&
            ArrayType::GetChildType(ce.child->return_type) ==
                ListType::GetChildType(ce.return_type)) {
            return ce.child.get();
        }
    }
    return nullptr;
}

inline bool IsNativeListSort(const BoundFunctionExpression &fn, const std::string &name) {
    if (name != "list_sort" || !fn.bind_info || !fn.function.bind || fn.children.empty() ||
        fn.children.size() > 3u || !fn.children[0] || fn.return_type.id() != LogicalTypeId::LIST ||
        fn.children[0]->return_type != fn.return_type) return false;
    const auto &elem = ListType::GetChildType(fn.return_type);
    const auto type = ResolveColumnType(elem);
    if (elem.IsNested() || !type.Supported() || type.UsesKeyEncoding()) return false;
    for (size_t idx = 1; idx < fn.children.size(); ++idx) {
        if (!fn.children[idx] || fn.children[idx]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
            fn.children[idx]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[idx]->Cast<BoundConstantExpression>().value.IsNull()) return false;
    }
    return true;
}

inline bool IsListOrFixedArrayConstExtract(const BoundFunctionExpression &fn,
                                           const std::string &name) {
    if ((name != "array_extract" && name != "list_extract") || fn.children.size() != 2u ||
        !fn.children[0] || !fn.children[1]) {
        return false;
    }
    const LogicalType &arg_t = fn.children[0]->return_type;
    LogicalType elem_t;
    if (arg_t.id() == LogicalTypeId::ARRAY) {
        if (ArrayType::GetSize(arg_t) == 0u) {
            return false;
        }
        elem_t = ArrayType::GetChildType(arg_t);
    } else if (arg_t.id() == LogicalTypeId::LIST) {
        elem_t = ListType::GetChildType(arg_t);
    } else {
        return false;
    }
    if (elem_t.IsNested() || fn.return_type != elem_t ||
        !ResolveColumnType(arg_t).Supported() || !ResolveColumnType(elem_t).Supported()) {
        return false;
    }
    std::string coll;
    if (HasNonBinaryCollationRecursive(arg_t, coll)) {
        return false;
    }
    return IsConstIntegralOrNull(*fn.children[1]);
}

// A fused consumer must preserve both parent validity and element validity.
// DuckDB 1.3 expands list_count(x) to list_aggr(x, 'count'), which ignores
// NULL elements. Only the full regex match (group zero) is always present.
enum class ListConsumer : uint8_t { Unsupported, Length, Extract, First, Last, Contains, Position, CountValid, FirstValid };

struct ListVarcharFusion {
    const BoundFunctionExpression *producer;
    bool is_string_split;
    ListConsumer consumer;
};

inline ListConsumer ClassifyListConsumer(const BoundFunctionExpression &fn, const std::string &name,
                                          bool is_string_split, bool nullable_elements) {
    const size_t n = fn.children.size();
    const bool text = fn.return_type.id() == LogicalTypeId::VARCHAR;
    if (n == 1u) {
        if ((name == "length" || name == "array_length") && fn.return_type.IsIntegral()) return ListConsumer::Length;
        if (name == "list_count" && fn.return_type.IsIntegral())
            return nullable_elements ? ListConsumer::CountValid : ListConsumer::Length;
        if (name == "list_first" && text) return ListConsumer::First;
        if (name == "list_last" && text) return ListConsumer::Last;
        return ListConsumer::Unsupported;
    }
    if (n != 2u || !fn.children[1]) return ListConsumer::Unsupported;
    const Expression &arg = *fn.children[1];
    if ((name == "list_aggr" || name == "list_aggregate" || name == "array_aggr" ||
         name == "array_aggregate") && arg.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const auto &value = arg.Cast<BoundConstantExpression>().value;
        if (value.IsNull() || value.type().id() != LogicalTypeId::VARCHAR) return ListConsumer::Unsupported;
        const auto aggregate = StringUtil::Lower(StringValue::Get(value));
        if (aggregate == "count" && fn.return_type.id() == LogicalTypeId::BIGINT)
            return nullable_elements ? ListConsumer::CountValid : ListConsumer::Length;
        if (text && aggregate == "any_value")
            return nullable_elements ? ListConsumer::FirstValid : ListConsumer::First;
        if (text && (aggregate == "first" || aggregate == "arbitrary")) return ListConsumer::First;
        if (text && aggregate == "last") return ListConsumer::Last;
    }
    int64_t dim = 0;
    if ((name == "length" || name == "array_length") && fn.return_type.IsIntegral() &&
        TryReadConstInt64(arg, dim) && dim == 1) return ListConsumer::Length;
    if ((name == "list_extract" || name == "array_extract") && text &&
        IsDynamicIntArgType(arg.return_type)) return ListConsumer::Extract;
    if (!is_string_split) return ListConsumer::Unsupported;
    if ((name == "list_contains" || name == "array_contains" || name == "list_has") &&
        arg.return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::BOOLEAN)
        return ListConsumer::Contains;
    if ((name == "list_position" || name == "array_position" || name == "list_indexof" ||
         name == "array_indexof") && fn.return_type.IsIntegral() &&
        (arg.return_type.id() == LogicalTypeId::VARCHAR || arg.return_type.id() == LogicalTypeId::SQLNULL))
        return ListConsumer::Position;
    return ListConsumer::Unsupported;
}

// CSE supplies the producer behind its projected column before inlining it.
// Both admission and execution use the very same producer-consumer contract.
inline bool MatchZeroMatListVarcharFusion(const BoundFunctionExpression &fn,
                                          const std::string &name, ListVarcharFusion &match,
                                          const Expression *source = nullptr) {
    if (fn.children.empty() || !fn.children[0] || fn.children[0]->return_type.id() != LogicalTypeId::LIST)
        return false;
    if (!source) source = fn.children[0].get();
    if (source->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        source->return_type != fn.children[0]->return_type ||
        ListType::GetChildType(source->return_type).id() != LogicalTypeId::VARCHAR) return false;
    const auto &prod = source->Cast<BoundFunctionExpression>();
    if (prod.HasSubquery() || prod.HasParameter()) {
        return false;
    }
    std::string coll;
    if (HasNonBinaryCollationRecursive(prod.return_type, coll)) {
        return false;
    }
    for (size_t i = 0u; i < prod.children.size(); ++i) {
        if (!prod.children[i] ||
            HasNonBinaryCollationRecursive(prod.children[i]->return_type, coll)) {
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
    bool nullable_elements = false;

    if (is_string_split) {
        if (prod.children.size() != 2u ||
            prod.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            prod.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
    } else if (!(is_parse_path || is_split_regex || is_regexp_extract_all) ||
               !IsInfallibleRegexOrPathConfig(prod, &nullable_elements)) {
        return false;
    }

    const auto consumer = ClassifyListConsumer(fn, name, is_string_split, nullable_elements);
    if (consumer == ListConsumer::Unsupported) return false;
    // A NULL regex delimiter produces the single token [source], just like string_split.
    const bool null_delimiter = is_split_regex &&
        prod.children[1]->Cast<BoundConstantExpression>().value.IsNull();
    match = ListVarcharFusion{&prod, is_string_split || null_delimiter, consumer};
    return true;
}

inline bool IsKeyEncodedPrintfOrFormatHandledNatively(const BoundFunctionExpression &fn,
                                                      const std::string &name,
                                                      CompiledFormatPlan *out = nullptr) {
    namespace fmt_rules = ::tenzza::common::text::printf_cast;
    if ((name != "printf" && name != "format") || fn.children.empty() || !fn.children[0] ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const LogicalTypeId f0_id = fn.children[0]->return_type.id();
    if (f0_id != LogicalTypeId::VARCHAR && f0_id != LogicalTypeId::SQLNULL) {
        return false;
    }
    if (!IsConstVarcharOrNull(*fn.children[0])) {
        return false;
    }
    for (size_t i = 1u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        const LogicalType &ct = fn.children[i]->return_type;
        if (ResolveColumnType(ct).UsesKeyEncoding() &&
            ct.id() != LogicalTypeId::UUID && ct.id() != LogicalTypeId::BLOB) {
            return false;
        }
    }
    if (f0_id == LogicalTypeId::SQLNULL || fn.children[0]->Cast<BoundConstantExpression>().value.IsNull()) {
        if (out) out->always_null = true;
        return true;
    }
    const auto &fmt = StringValue::Get(fn.children[0]->Cast<BoundConstantExpression>().value);
    const size_t num_args = fn.children.size() - 1u;
    std::vector<bool> used(num_args, false);
    auto literal = [&](char c) {
        if (!out) return;
        if (out->pieces.empty() || out->pieces.back().arg_idx) out->pieces.emplace_back();
        out->pieces.back().literal.push_back(c);
    };
    auto field = [&](size_t idx, const fmt_rules::FmtSpecDesc &spec, bool plain, bool signed_view) {
        used[idx] = true;
        if (!out) return;
        out->pieces.emplace_back();
        auto &piece = out->pieces.back();
        piece.arg_idx = idx + 1u;
        piece.has_spec = !plain;
        piece.reinterpret_signed = signed_view;
        piece.spec = spec;
    };
    auto is_sint = [](const LogicalType &t) {
        return t.IsIntegral() && t.id() != LogicalTypeId::HUGEINT &&
               t.id() != LogicalTypeId::UHUGEINT;
    };
    auto is_fdec = [](const LogicalType &t) {
        return t.id() == LogicalTypeId::FLOAT || t.id() == LogicalTypeId::DOUBLE ||
               t.id() == LogicalTypeId::DECIMAL;
    };
    auto is_str_arg = [](LogicalTypeId id) {
        return id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BOOLEAN ||
               id == LogicalTypeId::DATE || id == LogicalTypeId::TIME ||
               id == LogicalTypeId::TIME_TZ || id == LogicalTypeId::TIMESTAMP ||
               id == LogicalTypeId::TIMESTAMP_SEC || id == LogicalTypeId::TIMESTAMP_MS ||
               id == LogicalTypeId::TIMESTAMP_NS || id == LogicalTypeId::TIMESTAMP_TZ ||
               id == LogicalTypeId::HUGEINT || id == LogicalTypeId::UHUGEINT ||
               id == LogicalTypeId::INTERVAL || id == LogicalTypeId::UUID ||
               id == LogicalTypeId::BLOB;
    };
    if (name == "printf") {
        if (fmt.size() > UINT32_MAX) return false;
        size_t next = 0u;
        const auto *bytes = reinterpret_cast<const uint8_t *>(fmt.data());
        for (uint32_t i = 0u; i < fmt.size();) {
            if (fmt[i] != '%') { literal(fmt[i++]); continue; }
            if (i + 1u < fmt.size() && fmt[i + 1u] == '%') { literal('%'); i += 2u; continue; }
            fmt_rules::FmtSpecDesc spec{};
            if (next >= num_args || !fmt_rules::ReadPrintfSpec(bytes, static_cast<uint32_t>(fmt.size()), i, spec))
                return false;
            const LogicalType &at = fn.children[1u + next]->return_type;
            if (at.id() == LogicalTypeId::SQLNULL) {
                if (out) out->always_null = true;
                return true;
            }
            if (spec.conv == 's' ? !is_str_arg(at.id()) :
                (fmt_rules::IsFloatConv(spec.conv) ? !is_fdec(at) : !is_sint(at))) return false;
            const auto id = at.id();
            const bool is_u = id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
                              id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
            const bool plain = !spec.int_bits && !spec.flags && !spec.width && !spec.align &&
                               (spec.conv == 's' || spec.conv == 'd' || (spec.conv == 'u' && is_u));
            field(next++, spec, plain, plain && spec.conv == 'd' && id == LogicalTypeId::UBIGINT);
        }
    } else {
        size_t auto_idx = 0u;
        bool saw_auto = false, saw_man = false;
        for (size_t i = 0u; i < fmt.size(); ++i) {
            const char c = fmt[i];
            if (c == '{') {
                if (i + 1u < fmt.size() && fmt[i + 1u] == '{') { literal('{'); ++i; continue; }
                const size_t close = fmt.find('}', i + 1u);
                if (close == std::string::npos) return false;
                const std::string in = fmt.substr(i + 1u, close - i - 1u);
                const size_t col = in.find(':');
                const std::string ip = (col == std::string::npos) ? in : in.substr(0u, col);
                const std::string sp = (col == std::string::npos) ? std::string() : in.substr(col + 1u);
                size_t idx = 0u;
                if (ip.empty()) {
                    if (saw_man) return false;
                    saw_auto = true;
                    idx = auto_idx++;
                } else {
                    if (saw_auto) return false;
                    saw_man = true;
                    idx = 0u;
                    for (size_t k = 0u; k < ip.size(); ++k) {
                        if (ip[k] < '0' || ip[k] > '9') return false;
                        idx = idx * 10u + static_cast<size_t>(ip[k] - '0');
                        if (idx >= num_args) return false;
                    }
                }
                if (idx >= num_args || !fn.children[1u + idx]) return false;
                const LogicalType &at = fn.children[1u + idx]->return_type;
                if (at.id() == LogicalTypeId::SQLNULL) {
                    if (out) out->always_null = true;
                    return true;
                }
                fmt_rules::FmtSpecDesc spec{};
                if (!sp.empty()) {
                    const uint8_t fallback = is_sint(at) ? 'd' : (is_fdec(at) ? 0u : 's');
                    if (sp.size() > UINT32_MAX || !fmt_rules::ParseFormatSpec(
                            reinterpret_cast<const uint8_t *>(sp.data()), static_cast<uint32_t>(sp.size()),
                            fallback, spec)) return false;
                    const uint8_t cv = spec.conv;
                    if (cv == 's') {
                        if (!is_str_arg(at.id())) return false;
                    } else if (fmt_rules::IsFloatConv(cv)) {
                        if (!is_fdec(at)) return false;
                    } else if (cv == 'u' || !is_sint(at) || (spec.flags & fmt_rules::kFmtFlagHasPrec)) {
                        return false;
                    }
                }
                field(idx, spec, sp.empty(), false);
                i = close;
            } else if (c == '}') {
                if (i + 1u < fmt.size() && fmt[i + 1u] == '}') { literal('}'); ++i; continue; }
                return false;
            } else literal(c);
        }
    }
    for (size_t a = 0u; a < num_args; ++a) {
        if (used[a]) continue;
        const auto &arg = *fn.children[1u + a];
        if (arg.return_type.IsNested() || !ResolveColumnType(arg.return_type).Supported()) return false;
        if (out && arg.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            arg.Cast<BoundConstantExpression>().value.IsNull()) out->always_null = true;
    }
    if (out) out->arg_used = std::move(used);
    return true;
}

inline bool HasUnsupportedPrintfOrFormatArgs(const BoundFunctionExpression &fn,
                                             const std::string &name) {
    return !IsKeyEncodedPrintfOrFormatHandledNatively(fn, name);
}

// Mirrors expr_eval_recursive.cpp pre-UsesKeyEncoding() GPU dispatch handlers.
inline bool IsKeyEncodedFuncHandledNatively(const BoundFunctionExpression &fn,
                                            const std::string &name) {
    if (name == "error") {
        return true;
    }
    if (name == "constant_or_null" && fn.children.size() >= 2u) {
        return true;
    }
    if (name == "nullif" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        !fn.return_type.IsNested() && !fn.children[0]->return_type.IsNested() &&
        !fn.children[1]->return_type.IsNested()) {
        return true;
    }
    if (name == "normalized_interval" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        return true;
    }
    if (name == "timetz_byte_comparable" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::TIME_TZ &&
        fn.return_type.id() == LogicalTypeId::UBIGINT) {
        return true;
    }
    if (name == "octet_length" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::BLOB &&
        fn.return_type.id() == LogicalTypeId::BIGINT) {
        return true;
    }
    if (IsM6VectorFuncName(name) && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::FLOAT &&
        fn.children[0]->return_type.id() == LogicalTypeId::ARRAY &&
        fn.children[0]->return_type == fn.children[1]->return_type &&
        ArrayType::GetChildType(fn.children[0]->return_type).id() == LogicalTypeId::FLOAT) {
        return true;
    }
    if (name == "hash" && !fn.children.empty() && fn.children.size() <= 32u &&
        fn.return_type.id() == LogicalTypeId::UBIGINT) {
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i] || fn.children[i]->return_type.IsNested() ||
                !ResolveColumnType(fn.children[i]->return_type).Supported()) {
                return false;
            }
        }
        return true;
    }
    if (name == "bit_length" || name == "encode" || name == "decode" || name == "md5" ||
        name == "md5_number" || name == "md5_number_lower" || name == "md5_number_upper" ||
        name == "sha1" || name == "sha256" || name == "hex" || name == "to_hex" ||
        name == "from_hex" || name == "base64" || name == "from_base64" || name == "bin" ||
        name == "unbin") {
        return fn.children.size() == 1u && fn.children[0] &&
               !fn.children[0]->return_type.IsNested() && !fn.return_type.IsNested();
    }
    if (IsToIntervalFuncName(name) && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        return true;
    }
    if (name == "age" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        const LogicalTypeId id0 = fn.children[0]->return_type.id();
        const LogicalTypeId id1 = fn.children[1]->return_type.id();
        return (id0 == LogicalTypeId::TIMESTAMP || id0 == LogicalTypeId::TIMESTAMP_TZ) &&
               id0 == id1;
    }
    if ((name == "*" || name == "/") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        const LogicalType args[] = {fn.children[0]->return_type, fn.children[1]->return_type};
        return dyn_dispatch::LookupDynamicScalarSpecTyped(name.c_str(), fn.return_type, args, 2u) != nullptr;
    }
    if (name == "*" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::UHUGEINT && fn.children[0]->return_type == fn.return_type &&
        fn.children[1]->return_type == fn.return_type) return true;
    if (name == "sign" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::UHUGEINT &&
        fn.return_type.id() == LogicalTypeId::TINYINT) {
        return true;
    }
    if (name == "abs" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::UHUGEINT &&
        fn.return_type.id() == LogicalTypeId::UHUGEINT) {
        return true;
    }
    if ((name == "-" || name == "negate") && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        return true;
    }
    if ((name == "+" || name == "-") && fn.children.size() == 2u && fn.children[0] &&
        fn.children[1]) {
        const LogicalTypeId rid = fn.return_type.id();
        const LogicalTypeId id0 = fn.children[0]->return_type.id();
        const LogicalTypeId id1 = fn.children[1]->return_type.id();
        if (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP ||
            rid == LogicalTypeId::TIMESTAMP_TZ) {
            if (id1 == LogicalTypeId::INTERVAL || (name == "+" && id0 == LogicalTypeId::INTERVAL)) {
                return true;
            }
        }
        if (rid == LogicalTypeId::TIME || rid == LogicalTypeId::TIME_TZ) {
            if ((id0 == rid && id1 == LogicalTypeId::INTERVAL) ||
                (name == "+" && id0 == LogicalTypeId::INTERVAL && id1 == rid)) {
                return true;
            }
        }
        if (rid == LogicalTypeId::INTERVAL && id0 == LogicalTypeId::INTERVAL &&
            id1 == LogicalTypeId::INTERVAL) {
            return true;
        }
        if (name == "+" && rid == LogicalTypeId::TIMESTAMP_TZ &&
            ((id0 == LogicalTypeId::DATE && id1 == LogicalTypeId::TIME_TZ) ||
             (id0 == LogicalTypeId::TIME_TZ && id1 == LogicalTypeId::DATE))) {
            return true;
        }
        if (name == "-" && rid == LogicalTypeId::INTERVAL && id0 == id1 &&
            (id0 == LogicalTypeId::TIMESTAMP || id0 == LogicalTypeId::TIMESTAMP_TZ ||
             id0 == LogicalTypeId::TIMESTAMP_SEC || id0 == LogicalTypeId::TIMESTAMP_MS ||
             id0 == LogicalTypeId::TIMESTAMP_NS)) {
            return true;
        }
    }
    if ((name == "date_trunc" || name == "datetrunc") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::INTERVAL &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        return true;
    }
    if (name == "time_bucket" && (fn.children.size() == 2u || fn.children.size() == 3u) &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
        const LogicalTypeId sid = fn.children[1]->return_type.id();
        if ((sid == LogicalTypeId::DATE || sid == LogicalTypeId::TIMESTAMP ||
             sid == LogicalTypeId::TIMESTAMP_TZ) &&
            fn.return_type.id() == sid) {
            if (fn.children.size() == 2u) {
                return true;
            }
            if (fn.children[2]) {
                const LogicalTypeId id2 = fn.children[2]->return_type.id();
                return id2 == LogicalTypeId::INTERVAL || id2 == sid ||
                       (id2 == LogicalTypeId::VARCHAR && sid == LogicalTypeId::TIMESTAMP_TZ);
            }
        }
        return false;
    }
    if (IsKeyEncodedPrintfOrFormatHandledNatively(fn, name)) {
        return true;
    }
    if ((name == "strptime" || name == "try_strptime" || name == "__tenzza_try_op_strptime") &&
        IsGpuStrptimeSupported(fn, name)) {
        return true;
    }
    if ((name == "concat" || name == "||" || name == "concat_ws") && !fn.children.empty() &&
        fn.children.size() <= 255u && fn.return_type.id() == LogicalTypeId::VARCHAR) {
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            const LogicalType &ct = fn.children[i]->return_type;
            if (ResolveColumnType(ct).UsesKeyEncoding() &&
                ct.id() != LogicalTypeId::INTERVAL && ct.id() != LogicalTypeId::UUID &&
                ct.id() != LogicalTypeId::BLOB && ct.id() != LogicalTypeId::UHUGEINT) {
                return false;
            }
        }
        return true;
    }
    if ((name == "greatest" || name == "least") && fn.children.size() >= 2u &&
        fn.children.size() <= 255u) {
        const LogicalTypeId rid = fn.return_type.id();
        if (rid == LogicalTypeId::UHUGEINT || rid == LogicalTypeId::UUID ||
            rid == LogicalTypeId::BLOB || rid == LogicalTypeId::TIME_TZ ||
            rid == LogicalTypeId::INTERVAL) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i]) return false;
                const LogicalTypeId cid = fn.children[i]->return_type.id();
                if (cid != rid && cid != LogicalTypeId::SQLNULL) return false;
            }
            return true;
        }
    }
    if (IsIntervalExtractUnitFuncName(name) && !fn.return_type.IsNested()) {
        if (fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
            return true;
        }
        if ((name == "extract" || name == "date_part" || name == "datepart") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            fn.children[1]->return_type.id() == LogicalTypeId::INTERVAL &&
            IsConstVarcharUnitExpr(*fn.children[0])) {
            return true;
        }
    }
    if (!fn.return_type.IsNested()) {
        auto is_timetz_unit = [](const std::string &u) -> bool {
            return u == "hour" || u == "minute" || u == "second" || u == "millisecond" ||
                   u == "milliseconds" || u == "microsecond" || u == "microseconds" ||
                   u == "epoch" || u == "timezone" || u == "timezone_hour" ||
                   u == "timezone_minute";
        };
        if (fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::TIME_TZ && is_timetz_unit(name)) {
            return true;
        }
        if ((name == "extract" || name == "date_part" || name == "datepart") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::TIME_TZ &&
            IsConstVarcharOrNull(*fn.children[0])) {
            if (fn.children[0]->return_type.id() == LogicalTypeId::SQLNULL) return true;
            const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
            if (uv.IsNull()) return true;
            std::string lu = StringUtil::Lower(StringValue::Get(uv));
            if (lu == "hours") lu = "hour";
            else if (lu == "minutes") lu = "minute";
            else if (lu == "seconds") lu = "second";
            else if (lu == "msecs" || lu == "msec") lu = "millisecond";
            else if (lu == "usecs" || lu == "usec") lu = "microsecond";
            return is_timetz_unit(lu);
        }
    }
    return false;
}

inline bool CheckCommonHeader(const Expression &expr, std::string *reason_out,
                              const ExprCapabilityOptions &opts) {
    if (expr.HasSubquery() || expr.HasParameter()) {
        SetReason(reason_out, "UNSUPPORTED_EXPR: subquery or parameter in " + expr.ToString());
        return false;
    }
    if (opts.reject_volatile && expr.IsVolatile()) {
        bool allow_error_fn = false;
        if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = expr.Cast<BoundFunctionExpression>();
            if (CanonicalizeDuckDbFuncName(fn.function.name) == "error") {
                allow_error_fn = true;
            }
        }
        if (!allow_error_fn) {
            SetReason(reason_out, "UNSUPPORTED_VOLATILE_EXPR: " + expr.ToString());
            return false;
        }
    }
    std::string bad_coll;
    if (HasNonBinaryCollationRecursive(expr.return_type, bad_coll)) {
        SetReason(reason_out, "NON_BINARY_COLLATION: " + bad_coll);
        return false;
    }
    return true;
}

inline bool AllSubtreeTypesBridgeSupportedBinary(const Expression &expr,
                                                 const ExprCapabilityOptions &opts,
                                                 std::string *reason_out) {
    if (!CheckCommonHeader(expr, reason_out, opts)) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        if (!IsSupportedBoundOperator(expr.Cast<BoundOperatorExpression>())) {
            SetReason(reason_out, "Unsupported BoundOperatorExpression: " + expr.ToString());
            return false;
        }
    } else if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF &&
               cls != ExpressionClass::BOUND_CONSTANT && cls != ExpressionClass::BOUND_CAST &&
               cls != ExpressionClass::BOUND_CONJUNCTION &&
               cls != ExpressionClass::BOUND_COMPARISON &&
               cls != ExpressionClass::BOUND_BETWEEN && cls != ExpressionClass::BOUND_CASE &&
               cls != ExpressionClass::BOUND_FUNCTION &&
               cls != ExpressionClass::BOUND_AGGREGATE &&
               cls != ExpressionClass::BOUND_WINDOW) {
        SetReason(reason_out, "Unsupported expression class: " + expr.ToString());
        return false;
    }
    if (!ResolveColumnType(expr.return_type).Supported()) {
        SetReason(reason_out, "Unsupported expression return type: " + expr.return_type.ToString());
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !AllSubtreeTypesBridgeSupportedBinary(child, opts, reason_out)) {
            ok = false;
        }
    });
    return ok;
}

inline bool IsAllowedMaskedHostFuncName(const std::string &canon_name) {
    return canon_name == "levenshtein";
}

inline bool IsAllowedMaskedHostFunction(const BoundFunctionExpression &fn,
                                        const std::string &canon_name,
                                        const ExprCapabilityOptions &opts) {
    if (IsAllowedMaskedHostFuncName(canon_name)) {
        return true;
    }
    if (!opts.reject_volatile && fn.children.empty() && fn.function.init_local_state &&
        fn.function.stability == FunctionStability::VOLATILE &&
        ((fn.return_type.id() == LogicalTypeId::DOUBLE && canon_name == "random") ||
         (fn.return_type.id() == LogicalTypeId::UUID &&
          (canon_name == "uuid" || canon_name == "gen_random_uuid" ||
           canon_name == "uuidv4" || canon_name == "uuidv7")))) {
        return true;
    }
    return false;
}

// The text interval parser returns row validity. A strict CAST outside
// TRY still requires DuckDB's detailed, type-specific parse exception.
inline bool IsIntervalTextCast(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CAST ||
        expr.return_type.id() != LogicalTypeId::INTERVAL) return false;
    const auto &ce = expr.Cast<BoundCastExpression>();
    std::string collation;
    return ce.child && ce.child->return_type.id() == LogicalTypeId::VARCHAR &&
           !HasNonBinaryCollationRecursive(ce.child->return_type, collation);
}

inline ExprGpuCapability ClassifyNodeOnly(const Expression &expr, std::string *reason_out,
                                          const ExprCapabilityOptions &opts) {
    if (!CheckCommonHeader(expr, reason_out, opts)) {
        return ExprGpuCapability::UNSUPPORTED;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    switch (cls) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF:
    case ExpressionClass::BOUND_CONSTANT:
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_AGGREGATE:
    case ExpressionClass::BOUND_WINDOW:
        if (!ResolveColumnType(expr.return_type).Supported()) {
            SetReason(reason_out,
                      "Unsupported expression return type: " + expr.return_type.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        return ExprGpuCapability::NATIVE_GPU;

    case ExpressionClass::BOUND_COMPARISON: {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right || cmp.left->return_type != cmp.right->return_type ||
            !ResolveColumnType(cmp.return_type).Supported()) {
            SetReason(reason_out, "Unsupported BOUND_COMPARISON: " + expr.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        switch (cmp.GetExpressionType()) {
        case ExpressionType::COMPARE_EQUAL:
        case ExpressionType::COMPARE_NOTEQUAL:
        case ExpressionType::COMPARE_LESSTHAN:
        case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        case ExpressionType::COMPARE_GREATERTHAN:
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        case ExpressionType::COMPARE_DISTINCT_FROM:
        case ExpressionType::COMPARE_NOT_DISTINCT_FROM:
            return ExprGpuCapability::NATIVE_GPU;
        default:
            SetReason(reason_out, "Unsupported comparison type: " + expr.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
    }

    case ExpressionClass::BOUND_BETWEEN: {
        const auto &bw = expr.Cast<BoundBetweenExpression>();
        if (!bw.input || !bw.lower || !bw.upper ||
            !ResolveColumnType(bw.input->return_type).Supported() ||
            !ResolveColumnType(bw.return_type).Supported()) {
            SetReason(reason_out, "Unsupported BOUND_BETWEEN: " + expr.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        return ExprGpuCapability::NATIVE_GPU;
    }

    case ExpressionClass::BOUND_CASE: {
        const auto &ce = expr.Cast<BoundCaseExpression>();
        if (ce.case_checks.empty() || !ResolveColumnType(ce.return_type).Supported() ||
            !ce.else_expr || ce.else_expr->return_type != ce.return_type) {
            SetReason(reason_out, "Unsupported BOUND_CASE: " + expr.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (!ce.case_checks[i].when_expr ||
                ce.case_checks[i].when_expr->return_type.id() != LogicalTypeId::BOOLEAN ||
                !ce.case_checks[i].then_expr ||
                ce.case_checks[i].then_expr->return_type != ce.return_type) {
                SetReason(reason_out, "Unsupported BOUND_CASE arm: " + expr.ToString());
                return ExprGpuCapability::UNSUPPORTED;
            }
        }
        return ExprGpuCapability::NATIVE_GPU;
    }

    case ExpressionClass::BOUND_OPERATOR: {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if (!IsSupportedBoundOperator(op) || !ResolveColumnType(op.return_type).Supported()) {
            SetReason(reason_out, "Unsupported BoundOperatorExpression: " + op.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        return ExprGpuCapability::NATIVE_GPU;
    }

    case ExpressionClass::BOUND_CAST: {
        const Expression *md5_arg = nullptr;
        bool md5_is_lower = false;
        if (MatchMd5NumberHalfBitMacro(expr, md5_arg, md5_is_lower)) {
            (void)md5_is_lower;
            return ExprGpuCapability::NATIVE_GPU;
        }
        const auto &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) {
            SetReason(reason_out, "BOUND_CAST missing child");
            return ExprGpuCapability::UNSUPPORTED;
        }
        std::string child_coll;
        if (HasNonBinaryCollationRecursive(ce.child->return_type, child_coll)) {
            SetReason(reason_out, "NON_BINARY_COLLATION: " + child_coll);
            return ExprGpuCapability::UNSUPPORTED;
        }
        if (ce.try_cast && IsIntervalTextCast(expr)) return ExprGpuCapability::NATIVE_GPU;
        if (!IsNativeGpuCastPair(ce.child->return_type, ce.return_type)) {
            SetReason(reason_out, "UNSUPPORTED_GPU_CAST: " + ce.child->return_type.ToString() +
                                      " -> " + ce.return_type.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        return ExprGpuCapability::NATIVE_GPU;
    }

    case ExpressionClass::BOUND_FUNCTION: {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (!ResolveColumnType(fn.return_type).Supported()) {
            SetReason(reason_out,
                      "Unsupported function return type: " + fn.return_type.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        if (IsCompressedMatName(fn.function.name)) {
            return ExprGpuCapability::NATIVE_GPU;
        }
        const std::string name = CanonicalizeDuckDbFuncName(fn.function.name);
        // Allowed masked-host functions (`levenshtein`/`editdist3`, plus zero-input volatile
        // RNG generators when `!opts.reject_volatile`).
        if (IsAllowedMaskedHostFunction(fn, name, opts)) {
            if (IsAllowedMaskedHostFuncName(name)) {
                for (size_t i = 0u; i < fn.children.size(); ++i) {
                    std::string ccoll;
                    if (!fn.children[i] ||
                        HasNonBinaryCollationRecursive(fn.children[i]->return_type, ccoll) ||
                        !ResolveColumnType(fn.children[i]->return_type).Supported()) {
                        SetReason(reason_out, "Unsupported levenshtein argument type/collation");
                        return ExprGpuCapability::UNSUPPORTED;
                    }
                }
            }
            return ExprGpuCapability::ALLOWED_MASKED_HOST;
        }
        ListVarcharFusion fusion;
        if (MatchZeroMatListVarcharFusion(fn, name, fusion)) {
            return ExprGpuCapability::NATIVE_GPU;
        }
        idx_t nested_field = 0;
        if (IsNativeStructConstructor(fn, name) || NativeNestedExtract(fn, name, nested_field) ||
            IsVarcharBracketSliceOrExtract(fn, name) ||
            IsListOrFixedArrayConstExtract(fn, name) || IsNativeListSort(fn, name)) {
            return ExprGpuCapability::NATIVE_GPU;
        }
        if (!IsNativeGpuScalarFuncName(name)) {
            SetReason(reason_out, "UNSUPPORTED_GPU_FUNCTION: " + fn.function.name);
            return ExprGpuCapability::UNSUPPORTED;
        }
        if (IsDatePartFuncName(name)) {
            if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
                (!IsConstVarcharUnitExpr(*fn.children[0]) &&
                 !IsDynamicDateUnitNativeGpu(fn, name))) {
                SetReason(reason_out, "UNSUPPORTED_DYNAMIC_TEMPORAL_UNIT: " + fn.function.name);
                return ExprGpuCapability::UNSUPPORTED;
            }
        }
        if (IsDateDiffOrSubFuncName(name)) {
            if (fn.children.size() != 3u || !fn.children[0] || !fn.children[1] ||
                !fn.children[2] ||
                (!IsConstVarcharUnitExpr(*fn.children[0]) &&
                 !IsDynamicDateUnitNativeGpu(fn, name))) {
                SetReason(reason_out, "UNSUPPORTED_DYNAMIC_TEMPORAL_UNIT: " + fn.function.name);
                return ExprGpuCapability::UNSUPPORTED;
            }
        }
        if ((name == "timezone_hour" || name == "timezone_minute") &&
            !(fn.children.size() == 1u && fn.children[0] &&
              (fn.children[0]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
               fn.children[0]->return_type.id() == LogicalTypeId::TIME_TZ) &&
              fn.return_type.IsIntegral())) {
            SetReason(reason_out, "UNSUPPORTED_GPU_FUNCTION: " + fn.function.name);
            return ExprGpuCapability::UNSUPPORTED;
        }
        if ((name == "printf" || name == "format") &&
            HasUnsupportedPrintfOrFormatArgs(fn, name)) {
            SetReason(reason_out, "UNSUPPORTED_GPU_PRINTF_FORMAT: " + fn.function.name);
            return ExprGpuCapability::UNSUPPORTED;
        }
        if ((name == "strptime" || name == "try_strptime" || name == "__tenzza_try_op_strptime") &&
            !IsGpuStrptimeSupported(fn, name)) {
            SetReason(reason_out, "UNSUPPORTED_GPU_STRPTIME: " + fn.function.name);
            return ExprGpuCapability::UNSUPPORTED;
        }
        if (IsGpuJsonFuncName(name) && !IsGpuJsonFuncSupported(fn, name)) {
            SetReason(reason_out, "UNSUPPORTED_GPU_JSON: " + fn.function.name);
            return ExprGpuCapability::UNSUPPORTED;
        }
        bool any_hugeint = (fn.return_type.id() == LogicalTypeId::HUGEINT);
        bool any_key_enc = ResolveColumnType(fn.return_type).UsesKeyEncoding();
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) {
                SetReason(reason_out, "Null child in BOUND_FUNCTION: " + fn.function.name);
                return ExprGpuCapability::UNSUPPORTED;
            }
            std::string ccoll;
            if (HasNonBinaryCollationRecursive(fn.children[i]->return_type, ccoll)) {
                SetReason(reason_out, "NON_BINARY_COLLATION: " + ccoll);
                return ExprGpuCapability::UNSUPPORTED;
            }
            if (fn.children[i]->return_type.id() == LogicalTypeId::HUGEINT) {
                any_hugeint = true;
            }
            if (ResolveColumnType(fn.children[i]->return_type).UsesKeyEncoding()) {
                any_key_enc = true;
            }
        }
        if (any_hugeint) {
            const bool huge_bit_bin =
                (name == "&" || name == "|" || name == "#" || name == "xor" || name == "<<" ||
                 name == ">>");
            const bool huge_bit_ok =
                huge_bit_bin && fn.return_type.id() == LogicalTypeId::HUGEINT &&
                fn.children.size() == 2u &&
                (fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT ||
                 fn.children[0]->return_type.id() == LogicalTypeId::SQLNULL) &&
                (fn.children[1]->return_type.id() == LogicalTypeId::HUGEINT ||
                 fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL);
            const bool huge_not_ok =
                (name == "~") && fn.return_type.id() == LogicalTypeId::HUGEINT &&
                fn.children.size() == 1u &&
                (fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT ||
                 fn.children[0]->return_type.id() == LogicalTypeId::SQLNULL);
            const bool huge_round_ok =
                (name == "round") && fn.return_type.id() == LogicalTypeId::HUGEINT &&
                (fn.children.size() == 1u || fn.children.size() == 2u) &&
                (fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT ||
                 fn.children[0]->return_type.id() == LogicalTypeId::SQLNULL) &&
                (fn.children.size() == 1u ||
                 fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL ||
                 (fn.children[1]->return_type.IsIntegral() &&
                  fn.children[1]->return_type.id() != LogicalTypeId::UHUGEINT));
            if ((huge_bit_bin && !huge_bit_ok) || (name == "~" && !huge_not_ok) ||
                (name == "round" && fn.return_type.id() == LogicalTypeId::HUGEINT &&
                 !huge_round_ok) ||
                name == "bit_count" || name == "gcd" || name == "lcm") {
                SetReason(reason_out, "UNSUPPORTED_HUGEINT_FUNCTION: " + fn.function.name);
                return ExprGpuCapability::UNSUPPORTED;
            }
        }
        if (any_key_enc && !IsKeyEncodedFuncHandledNatively(fn, name)) {
            SetReason(reason_out, "UNSUPPORTED_KEY_ENCODED_FUNCTION: " + fn.function.name);
            return ExprGpuCapability::UNSUPPORTED;
        }
        return ExprGpuCapability::NATIVE_GPU;
    }

    default:
        SetReason(reason_out, "Unsupported expression class: " + expr.ToString());
        return ExprGpuCapability::UNSUPPORTED;
    }
}

} // namespace detail

inline bool HasNonBinaryVarcharCollationInType(const LogicalType &type, std::string &coll_out) {
    return detail::HasNonBinaryCollationRecursive(type, coll_out);
}

inline bool IsCompressedMaterializationName(const std::string &raw_name) {
    return detail::IsCompressedMatName(raw_name);
}

inline bool IsSplitPartCoalesceMacro(const Expression &expr, const Expression **src_out = nullptr,
                                     const Expression **delim_out = nullptr,
                                     const Expression **idx_out = nullptr) {
    return detail::MatchSplitPartCoalesce(expr, src_out, delim_out, idx_out);
}

// Non-recursive single-node capability check used by EvaluateLeafNodeViaDuckDB.
inline ExprGpuCapability ClassifyExprLeafCapability(
    const Expression &expr, std::string *reason_out = nullptr,
    const ExprCapabilityOptions &opts = ExprCapabilityOptions()) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
        expr.GetExpressionType() == ExpressionType::OPERATOR_TRY) {
        if (!detail::CheckCommonHeader(expr, reason_out, opts) ||
            !ResolveColumnType(expr.return_type).Supported()) {
            return ExprGpuCapability::UNSUPPORTED;
        }
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if (op.children.size() != 1u || !op.children[0]) {
            detail::SetReason(reason_out, "Malformed OPERATOR_TRY");
            return ExprGpuCapability::UNSUPPORTED;
        }
        if (detail::IsIntervalTextCast(*op.children[0])) return ExprGpuCapability::NATIVE_GPU;
        const ExprGpuCapability child_cap = detail::ClassifyNodeOnly(*op.children[0], nullptr, opts);
        if (child_cap != ExprGpuCapability::UNSUPPORTED) return child_cap;
        return detail::AllSubtreeTypesBridgeSupportedBinary(*op.children[0], opts, reason_out)
                   ? ExprGpuCapability::ALLOWED_MASKED_HOST : ExprGpuCapability::UNSUPPORTED;
    }
    return detail::ClassifyNodeOnly(expr, reason_out, opts);
}

// Recursive expression-tree capability check used by planner and fragment validator.
inline ExprGpuCapability ClassifyExprGpuCapability(
    const Expression &expr, std::string *reason_out = nullptr,
    const ExprCapabilityOptions &opts = ExprCapabilityOptions()) {
    if (!detail::CheckCommonHeader(expr, reason_out, opts)) {
        return ExprGpuCapability::UNSUPPORTED;
    }
    // 1. DuckDB 1.3.0 split_part macro: COALESCE(array_extract(string_split(s, d), idx), '')
    const Expression *sp_src = nullptr;
    const Expression *sp_delim = nullptr;
    const Expression *sp_idx = nullptr;
    if (detail::MatchSplitPartCoalesce(expr, &sp_src, &sp_delim, &sp_idx)) {
        ExprGpuCapability cap = ClassifyExprGpuCapability(*sp_src, reason_out, opts);
        cap = detail::CombineCapability(cap, ClassifyExprGpuCapability(*sp_delim, reason_out, opts));
        cap = detail::CombineCapability(cap, ClassifyExprGpuCapability(*sp_idx, reason_out, opts));
        return cap;
    }
    // 2. md5_number_lower / md5_number_upper BIT macro
    const Expression *md5_arg = nullptr;
    bool md5_is_lower = false;
    if (MatchMd5NumberHalfBitMacro(expr, md5_arg, md5_is_lower)) {
        (void)md5_is_lower;
        return ClassifyExprGpuCapability(*md5_arg, reason_out, opts);
    }
    // 3. OPERATOR_TRY: NATIVE_GPU child -> NATIVE_GPU; else bridge-supported binary -> ALLOWED_MASKED_HOST
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
        expr.GetExpressionType() == ExpressionType::OPERATOR_TRY) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if (op.children.size() != 1u || !op.children[0] ||
            !ResolveColumnType(op.return_type).Supported()) {
            detail::SetReason(reason_out, "Unsupported OPERATOR_TRY: " + op.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        std::string child_reason;
        const auto &child = *op.children[0];
        const auto &input = detail::IsIntervalTextCast(child)
                                ? *child.Cast<BoundCastExpression>().child : child;
        const ExprGpuCapability child_cap = ClassifyExprGpuCapability(input, &child_reason, opts);
        if (child_cap == ExprGpuCapability::NATIVE_GPU ||
            child_cap == ExprGpuCapability::ALLOWED_MASKED_HOST) {
            return child_cap;
        }
        if (detail::AllSubtreeTypesBridgeSupportedBinary(*op.children[0], opts, reason_out)) {
            return ExprGpuCapability::ALLOWED_MASKED_HOST;
        }
        if (!child_reason.empty()) {
            detail::SetReason(reason_out, child_reason);
        }
        return ExprGpuCapability::UNSUPPORTED;
    }
    // 4. Zero-materialization LIST(VARCHAR) producer + consumer fusions
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string name = CanonicalizeDuckDbFuncName(fn.function.name);
        detail::ListVarcharFusion fusion;
        if (ResolveColumnType(fn.return_type).Supported() &&
            detail::MatchZeroMatListVarcharFusion(fn, name, fusion)) {
            const auto *prod = fusion.producer;
            if (opts.reject_volatile && prod->IsVolatile()) {
                detail::SetReason(reason_out, "UNSUPPORTED_VOLATILE_EXPR: " + prod->ToString());
                return ExprGpuCapability::UNSUPPORTED;
            }
            ExprGpuCapability cap = ClassifyExprGpuCapability(*prod->children[0], reason_out, opts);
            if (fusion.is_string_split) {
                cap = detail::CombineCapability(
                    cap, ClassifyExprGpuCapability(*prod->children[1], reason_out, opts));
            }
            for (size_t i = 1u; i < fn.children.size(); ++i) {
                if (!fn.children[i]) {
                    detail::SetReason(reason_out, "Null child in list fusion: " + fn.ToString());
                    return ExprGpuCapability::UNSUPPORTED;
                }
                cap = detail::CombineCapability(
                    cap, ClassifyExprGpuCapability(*fn.children[i], reason_out, opts));
            }
            return cap;
        }
    }

    // 5. BOUND_AGGREGATE may carry DuckDB's internal create_sort_key(k0, mod0, ...) arg
    //    for ordered ARG_MIN/ARG_MAX/ANY_VALUE/ARBITRARY (natively lowered on GPU).
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
        if (!ResolveColumnType(expr.return_type).Supported()) {
            detail::SetReason(reason_out,
                              "Unsupported expression return type: " + expr.return_type.ToString());
            return ExprGpuCapability::UNSUPPORTED;
        }
        ExprGpuCapability cap = ExprGpuCapability::NATIVE_GPU;
        ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
            if (cap == ExprGpuCapability::UNSUPPORTED) {
                return;
            }
            if (child.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const auto &fn = child.Cast<BoundFunctionExpression>();
                if (CanonicalizeDuckDbFuncName(fn.function.name) == "create_sort_key" &&
                    fn.children.size() >= 2u && (fn.children.size() & 1u) == 0u &&
                    detail::CheckCommonHeader(fn, reason_out, opts) &&
                    ResolveColumnType(fn.return_type).Supported()) {
                    bool sort_key_ok = true;
                    for (size_t k = 0u; sort_key_ok && k < fn.children.size(); k += 2u) {
                        if (!fn.children[k] || !fn.children[k + 1u] ||
                            fn.children[k + 1u]->GetExpressionClass() !=
                                ExpressionClass::BOUND_CONSTANT ||
                            fn.children[k + 1u]->return_type.id() != LogicalTypeId::VARCHAR ||
                            fn.children[k + 1u]->Cast<BoundConstantExpression>().value.IsNull()) {
                            sort_key_ok = false;
                        }
                    }
                    if (sort_key_ok) {
                        for (size_t k = 0u; k < fn.children.size(); k += 2u) {
                            cap = detail::CombineCapability(
                                cap, ClassifyExprGpuCapability(*fn.children[k], reason_out, opts));
                        }
                        return;
                    }
                }
            }
            cap = detail::CombineCapability(cap, ClassifyExprGpuCapability(child, reason_out, opts));
        });
        return cap;
    }

    // 6. Generic single-node classification + child recursion.
    ExprGpuCapability cap = detail::ClassifyNodeOnly(expr, reason_out, opts);
    if (cap == ExprGpuCapability::UNSUPPORTED) {
        return ExprGpuCapability::UNSUPPORTED;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (cap == ExprGpuCapability::UNSUPPORTED) {
            return;
        }
        cap = detail::CombineCapability(cap, ClassifyExprGpuCapability(child, reason_out, opts));
    });
    return cap;
}

} // namespace plan

// ============================================================================
// Plan-time admission & matcher declarations (canonical duckdb::tenzza API)
// ============================================================================

// Inspects `op` to determine if it is an eligible read-only leaf multi-agg or Top-N subtree
// meeting the configured row-count threshold (`TENZZA_GPU_SUBTREE_MIN_ROWS`).
bool TryMatchLeafSubtreeMultiAgg(ClientContext &context, LogicalOperator &op,
                                 shared_ptr<const FragmentSubtreeMultiAggSpec> &spec_out,
                                 vector<ColumnBinding> &bindings_out,
                                 vector<LogicalType> &types_out,
                                 idx_t &estimated_rows_out);

// Plan-time helper: returns true iff `expr` matches DuckDB 1.3.0's SQL macro expansion for
// `split_part(src, delim, idx)`:
//   COALESCE(array_extract/list_extract(string_split/str_split/string_to_array/split(src, delim), idx), '')
bool IsSplitPartCoalescePattern(const Expression &expr, const Expression **src_out = nullptr,
                                const Expression **delim_out = nullptr,
                                const Expression **idx_out = nullptr);

// Returns true iff `type` has a 100% bit-exact DuckDB 1.3.0 GPU HLL hash implementation.
bool IsSupportedHllInputType(const LogicalType &type);

// Plan-time helpers for M4 general aggregates & standard SQL windows.
void LowerDiscreteQuantileRank(const Value &value, TenzzaAggExtSpec &spec);
bool LowerMultiQuantileParams(const BoundAggregateExpression &agg_expr,
                              std::vector<double> &quantiles_out, bool &desc_out,
                              std::string &fail_reason_out,
                              std::vector<TenzzaAggExtSpec> *ranks = nullptr,
                              std::vector<double> *bound_list = nullptr);

bool TryExtractStringAggSeparator(const BoundAggregateExpression &agg_expr,
                                  std::string &sep_out, bool &sep_is_null_out);

bool ClassifyM4GeneralWindowFrame(const BoundWindowExpression &wexpr,
                                  TenzzaWindowFrameKind &frame_kind_out,
                                  TenzzaWindowExtFrameSpec &ext_frame_out,
                                  std::string &fail_reason_out);

bool NeedsM4GeneralWindow(const BoundWindowExpression &wexpr);

// Returns true iff `wexpr` is a whole-partition WINDOW_AGGREGATE that should execute via
// dense partition IDs + native GPU grouped aggregation + per-row gather.
bool IsWholePartitionAggViaGroupedExec(const BoundWindowExpression &wexpr,
                                       std::string &fail_reason_out);

// Returns true iff `wexpr` should execute through `ExecuteFramedWindowOnGpu`.
bool ShouldExecuteViaFramedWindowOnGpu(const BoundWindowExpression &wexpr,
                                       std::string &fail_reason_out);

} // namespace tenzza
} // namespace duckdb
