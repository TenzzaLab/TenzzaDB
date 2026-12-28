// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// Nullable interval parsing changes are licensed under LicenseRef-MITNAR-1.0.
// Interval operand planning changes are licensed under LicenseRef-MITNAR-1.0.
// Selection-mask changes: MITNAR-1.0, TenzzaLab 2026. Original terms retained.
// Byte regex planning and native struct construction changes are licensed under MITNAR-1.0. Original terms are preserved.
// Original code: Apache-2.0. Format plan and integer conversion changes: MITNAR-1.0, TenzzaLab 2026.
// Deterministic single-pass O(N) planner pre-compiler for `PhysicalExprPlan`.
// Strict -std=c++11; ZERO includes of executor/ or optimizer/; ZERO regex compilation;
// ZERO SC-07 policy-flag references; SC-08 CanonicalFuncName throughout.

#include "planner/expr_compiler/physical_expr_planner.hpp"
#include "planner/expr_compiler/condition_policy.hpp"
#include "planner/expr_compiler/nullable_operands.hpp"

#include "plan/dynamic_scalar_specs.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"

#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/filter/struct_filter.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxExprCompileDepth = 256;
static const int kMaxTreeWalkDepth = 128;

inline bool IsInt128OrWideDecimalType(const LogicalType &t) {
    if (t.id() == LogicalTypeId::HUGEINT) {
        return true;
    }
    return t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(t) > 18u;
}

inline bool IsTemporalOrIntervalTypeId(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIME_TZ:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::INTERVAL:
        return true;
    default:
        return false;
    }
}

inline bool IsNonNullConstVarcharExpr(const Expression &expr, std::string *str_out = nullptr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    if (v.IsNull() || v.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    if (str_out != nullptr) {
        *str_out = StringValue::Get(v);
    }
    return true;
}

inline bool IsConstVarcharOrNullArm(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    return v.IsNull() || v.type().id() == LogicalTypeId::VARCHAR;
}

inline bool BytesContainNonAscii(const std::string &s) {
    for (size_t i = 0u; i < s.size(); ++i) {
        if (static_cast<unsigned char>(s[i]) >= 0x80u) {
            return true;
        }
    }
    return false;
}

// Both \C and \B can match inside a multibyte codepoint, even when
// the pattern is entirely ASCII. Stamp the byte-aware VM during lowering.
bool NeedsByteRegexVm(const std::string &pat, const std::string *rewrite, const std::string &opts) {
    if (opts.find('l') != std::string::npos) return false;
    for (size_t i = 0; i + 1u < pat.size(); ++i) {
        if (pat[i] != '\\') continue;
        const char escape = pat[++i];
        if (escape == 'B' || escape == 'C') return plan::CanCompileUnicodeRegex(pat, rewrite, opts);
    }
    return false;
}

// Fast O(len) regex classification without constructing any RE2 engine.
bool PatternOrOptionsRequireUnicodeRegex(const std::string &pat, const std::string &opts,
                                         bool &has_non_ascii_out, bool &case_insensitive_out) {
    has_non_ascii_out = BytesContainNonAscii(pat) || BytesContainNonAscii(opts);
    case_insensitive_out = false;
    bool has_unicode_opt = false;
    for (size_t i = 0u; i < opts.size(); ++i) {
        const char c = opts[i];
        if (c == 'i') {
            case_insensitive_out = true;
        } else if (c == 'l' || c == 'm' || c == 'n' || c == 'p') {
            has_unicode_opt = true;
        }
    }
    if (has_non_ascii_out || has_unicode_opt) {
        return true;
    }
    for (size_t i = 0u; i < pat.size(); ++i) {
        const char c = pat[i];
        if (c == '\\' && i + 1u < pat.size()) {
            const char nx = pat[i + 1u];
            if (nx == 'b' || nx == 'B' || nx == 'C' || nx == 'A' || nx == 'z' || nx == 'p' || nx == 'P') {
                return true;
            }
            ++i;
        } else if (c == '(' && i + 1u < pat.size() && pat[i + 1u] == '?') {
            return true;
        } else if (c == '[' && i + 1u < pat.size() && pat[i + 1u] == ':') {
            return true;
        }
    }
    return false;
}

// Fast pure-AST check matching `gpu_capability_contract.hpp::MatchZeroMatListVarcharFusion`
// shape without invoking RE2 compilation (SC-05 < 300 us).
bool MatchesListVarcharFusionShapeFast(const BoundFunctionExpression &fn,
                                       const std::string &canon_name) {
    if (fn.children.empty() || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::LIST ||
        fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        ListType::GetChildType(fn.children[0]->return_type).id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const BoundFunctionExpression &prod = fn.children[0]->Cast<BoundFunctionExpression>();
    const std::string prod_name = CanonicalFuncName(prod);
    const bool is_prod = (prod_name == "string_split" || prod_name == "str_split" ||
                          prod_name == "split" || prod_name == "string_to_array" ||
                          prod_name == "string_split_regex" || prod_name == "str_split_regex" ||
                          prod_name == "regexp_split_to_array" ||
                          prod_name == "regexp_extract_all" || prod_name == "parse_path");
    if (!is_prod) {
        return false;
    }
    return canon_name == "length" || canon_name == "array_length" || canon_name == "list_count" ||
           canon_name == "list_first" || canon_name == "list_last" || canon_name == "list_aggr" ||
           canon_name == "list_aggregate" || canon_name == "array_aggr" ||
           canon_name == "array_aggregate" || canon_name == "list_extract" ||
           canon_name == "array_extract" || canon_name == "list_contains" ||
           canon_name == "array_contains" || canon_name == "list_has" ||
           canon_name == "list_position" || canon_name == "array_position" ||
           canon_name == "list_indexof" || canon_name == "array_indexof";
}

bool IsM6LongtailFuncName(const std::string &canon_name) {
    if (canon_name == "->" || canon_name == "->>" ||
        canon_name == "json_extract" || canon_name == "json_extract_path" ||
        canon_name == "json_extract_string" || canon_name == "json_extract_path_text" ||
        canon_name == "json_type" || canon_name == "json_array_length" ||
        canon_name == "json_exists") {
        return true;
    }
    if (canon_name.size() >= 5u &&
        (canon_name.compare(0u, 5u, "json_") == 0 || canon_name.compare(0u, 5u, "tzdb_") == 0)) {
        return true;
    }
    if (plan::detail::IsM6VectorFuncName(canon_name)) {
        return true;
    }
    return canon_name == "list_cosine_distance" || canon_name == "list_distance" ||
           canon_name == "list_cosine_similarity" || canon_name == "list_inner_product" ||
           canon_name == "list_dot_product";
}

bool IsNestedListStructMapFunc(const BoundFunctionExpression &fn, const std::string &canon_name,
                               bool &is_fusion_out) {
    is_fusion_out = false;
    if (MatchesListVarcharFusionShapeFast(fn, canon_name)) {
        is_fusion_out = true;
        return true;
    }
    if (canon_name == "struct_extract" || canon_name == "map_extract_value" ||
        canon_name == "map_extract" || canon_name == "list_sort" || canon_name == "list_value" ||
        canon_name == "row" || canon_name == "struct_pack" || canon_name == "list_contains" ||
        canon_name == "array_contains" || canon_name == "list_has" ||
        canon_name == "list_position" || canon_name == "array_position" ||
        canon_name == "list_indexof" || canon_name == "array_indexof" ||
        canon_name == "list_first" || canon_name == "list_last" || canon_name == "list_count" ||
        canon_name == "list_aggr" || canon_name == "list_aggregate" ||
        canon_name == "array_aggr" || canon_name == "array_aggregate" ||
        canon_name == "array_length") {
        return true;
    }
    if (!fn.children.empty() && fn.children[0]) {
        const LogicalTypeId c0_id = fn.children[0]->return_type.id();
        if ((c0_id == LogicalTypeId::LIST || c0_id == LogicalTypeId::ARRAY) &&
            (canon_name == "list_extract" || canon_name == "array_extract" ||
             canon_name == "list_slice" || canon_name == "array_slice" ||
             canon_name == "length")) {
            return true;
        }
    }
    const LogicalTypeId ret_id = fn.return_type.id();
    if (ret_id == LogicalTypeId::LIST || ret_id == LogicalTypeId::STRUCT ||
        ret_id == LogicalTypeId::MAP) {
        return true;
    }
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (fn.children[i]) {
            const LogicalTypeId cid = fn.children[i]->return_type.id();
            if (cid == LogicalTypeId::LIST || cid == LogicalTypeId::STRUCT ||
                cid == LogicalTypeId::MAP) {
                return true;
            }
        }
    }
    return false;
}

// A fallible calendar constructor must finish before its parent checks
// timestamps. Only a total conversion can consume a bare count in that pass.
uint8_t FusedIntervalUnit(const CompiledExprNode &node) {
    if ((node.canonical_name != "+" && node.canonical_name != "-") || node.children.size() != 2u)
        return 0u;
    const size_t index = node.children[0]->return_type.id() == LogicalTypeId::INTERVAL ? 0u : 1u;
    const auto &ctor = *node.children[index];
    if (ctor.return_type.id() != LogicalTypeId::INTERVAL || ctor.children.size() != 1u ||
        (index == 0u && node.canonical_name != "+")) return 0u;
    const auto unit = plan::detail::IntervalConstructorUnit(ctor.canonical_name);
    const auto base = node.children[1u - index]->return_type.id();
    if (base == LogicalTypeId::TIMESTAMP_TZ)
        return unit >= 6u && unit <= 10u ? unit : 0u;
    if ((base != LogicalTypeId::DATE && base != LogicalTypeId::TIMESTAMP) ||
        node.return_type.id() != LogicalTypeId::TIMESTAMP) return 0u;
    if (unit == 10u || ((unit == 2u || unit == 5u) &&
                       ctor.children[0]->return_type.id() == LogicalTypeId::INTEGER)) return unit;
    return 0u;
}

bool IsTemporalExtFuncName(const BoundFunctionExpression &fn, const std::string &canon_name) {
    if (plan::detail::IsIntervalExtractUnitFuncName(canon_name) ||
        plan::detail::IsToIntervalFuncName(canon_name)) {
        return true;
    }
    if (canon_name == "time_bucket" || canon_name == "date_trunc" || canon_name == "datetrunc" ||
        canon_name == "date_diff" || canon_name == "datediff" || canon_name == "date_sub" ||
        canon_name == "datesub" || canon_name == "timezone" || canon_name == "timezone_hour" ||
        canon_name == "timezone_minute" || canon_name == "make_date" ||
        canon_name == "make_timestamp" || canon_name == "make_timestamp_ns" ||
        canon_name == "make_timestamptz" || canon_name == "make_time" ||
        canon_name == "to_timestamp" || canon_name == "last_day" || canon_name == "age" ||
        canon_name == "normalized_interval" || canon_name == "timetz_byte_comparable" ||
        canon_name == "dow" || canon_name == "dayofweek" || canon_name == "isodow" ||
        canon_name == "doy" || canon_name == "dayofyear" || canon_name == "week" ||
        canon_name == "weekday" || canon_name == "weekofyear" || canon_name == "isoyear" ||
        canon_name == "yearweek" || canon_name == "era" || canon_name == "julian" ||
        canon_name == "dayname" || canon_name == "monthname") {
        return true;
    }
    if ((canon_name == "+" || canon_name == "-" || canon_name == "negate") &&
        (IsTemporalOrIntervalTypeId(fn.return_type.id()) ||
         (!fn.children.empty() && fn.children[0] &&
          IsTemporalOrIntervalTypeId(fn.children[0]->return_type.id())) ||
         (fn.children.size() >= 2u && fn.children[1] &&
          IsTemporalOrIntervalTypeId(fn.children[1]->return_type.id())))) {
        return true;
    }
    if ((canon_name == "isfinite" || canon_name == "isinf") && fn.children.size() == 1u &&
        fn.children[0]) {
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP ||
            cid == LogicalTypeId::TIMESTAMP_TZ) {
            return true;
        }
    }
    return false;
}

const dyn_dispatch::DynScalarOpSpec *LookupDynSpecForBoundFn(
    const BoundFunctionExpression &fn, const std::string &cname, uint32_t &spec_id_out,
    bool &is_post_out) {
    spec_id_out = 0u;
    is_post_out = false;
    const size_t arity = fn.children.size();
    if (arity > 3u) {
        return nullptr;
    }
    LogicalType arg_types[3];
    for (size_t i = 0u; i < arity; ++i) {
        if (!fn.children[i]) {
            return nullptr;
        }
        arg_types[i] = fn.children[i]->return_type;
    }
    return dyn_dispatch::LookupDynamicScalarSpecTyped(
        cname.c_str(), fn.return_type, arity > 0u ? arg_types : nullptr, arity, &spec_id_out,
        &is_post_out);
}

bool IsDirectDynamicStringFuncName(const BoundFunctionExpression &fn,
                                   const std::string &canon_name) {
    if (canon_name == "concat" || canon_name == "concat_ws" || canon_name == "||" ||
        canon_name == "split_part" || canon_name == "parse_path" ||
        canon_name == "parse_dirname" || canon_name == "parse_dirpath" ||
        canon_name == "parse_filename" || canon_name == "substring" || canon_name == "left" ||
        canon_name == "right" || canon_name == "trim" || canon_name == "ltrim" ||
        canon_name == "rtrim" || canon_name == "lpad" || canon_name == "rpad" ||
        canon_name == "replace" || canon_name == "translate" || canon_name == "reverse" ||
        canon_name == "repeat" || canon_name == "strpos" || canon_name == "prefix" ||
        canon_name == "suffix" || canon_name == "contains" || canon_name == "~~" ||
        canon_name == "~~*" || canon_name == "!~~" || canon_name == "!~~*" ||
        canon_name == "like_escape" || canon_name == "not_like_escape" ||
        canon_name == "ilike_escape" || canon_name == "not_ilike_escape" ||
        canon_name == "length" || canon_name == "strlen" || canon_name == "octet_length" ||
        canon_name == "bit_length" || canon_name == "encode" || canon_name == "strptime" ||
        canon_name == "try_strptime" || canon_name == "strftime" ||
        canon_name == "string_split" || canon_name == "str_split" || canon_name == "split" ||
        canon_name == "string_to_array") {
        return true;
    }
    if (canon_name.rfind("__internal_compress_string_", 0u) == 0u ||
        canon_name == "__internal_decompress_string") {
        return true;
    }
    if ((canon_name == "array_slice" || canon_name == "list_slice" ||
         canon_name == "array_extract" || canon_name == "list_extract") &&
        !fn.children.empty() && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    return false;
}

bool IsCheckedOverflowVmFuncName(const std::string &canon_name) {
    return canon_name == "+" || canon_name == "-" || canon_name == "*" || canon_name == "/" ||
           canon_name == "//" || canon_name == "%" || canon_name == "mod" ||
           canon_name == "negate" || canon_name == "abs" || canon_name == "round" ||
           canon_name == "trunc";
}

uint32_t ComputeCastFlags(const BoundCastExpression &ce) {
    uint32_t flags = ce.try_cast ? expr_plan_flags::kTryCast : expr_plan_flags::kNone;
    const LogicalType &dst = ce.return_type;
    const LogicalTypeId did = dst.id();
    const LogicalTypeId sid = ce.child ? ce.child->return_type.id() : LogicalTypeId::INVALID;
    if (sid == LogicalTypeId::TIME_TZ || did == LogicalTypeId::TIME_TZ) {
        flags |= expr_plan_flags::kCastInvolvesTimeTz;
    }
    if (sid == LogicalTypeId::INTERVAL || did == LogicalTypeId::INTERVAL) {
        flags |= expr_plan_flags::kCastInvolvesInterval;
    }
    if (sid == LogicalTypeId::HUGEINT || did == LogicalTypeId::HUGEINT) {
        flags |= expr_plan_flags::kCastInvolvesHugeInt;
    }
    if (sid == LogicalTypeId::UHUGEINT || did == LogicalTypeId::UHUGEINT) {
        flags |= expr_plan_flags::kCastInvolvesUHugeInt;
    }
    if (did == LogicalTypeId::VARCHAR) {
        flags |= expr_plan_flags::kCastTargetVarchar;
    }
    if (sid == LogicalTypeId::VARCHAR) {
        flags |= expr_plan_flags::kCastSourceVarchar;
    }
    if (dst.IsNested() || did == LogicalTypeId::ARRAY ||
        (ce.child && (ce.child->return_type.IsNested() || sid == LogicalTypeId::ARRAY))) {
        flags |= expr_plan_flags::kCastInvolvesNested;
    }
    return flags;
}

// The filter executor can flatten AND into its operands. Only roots and
// those operands are candidates for reordering. No stamp means no proof.
void StampPredicateOrder(CompiledExprNode &node) {
    if (!node.source_expr || node.kind == ExprOpDispatchKind::Unset ||
        node.return_type.id() != LogicalTypeId::BOOLEAN || node.source_expr->HasSubquery()) return;
    const bool checked = node.kind == ExprOpDispatchKind::Conjunction || node.kind == ExprOpDispatchKind::CaseWhen;
    const bool sensitive = checked ? (node.flags & expr_plan_flags::kNeedsActiveRows) != 0u
                                   : condition_policy::NeedsActiveRows(*node.source_expr);
    if (!sensitive) node.flags |= expr_plan_flags::kPredicateReorderSafe;
}

std::shared_ptr<CompiledExprNode> CompileExprRecursive(const Expression &expr,
                                                       bool inside_sql_try,
                                                       int depth,
                                                       std::string *error_out) {
    auto node = std::make_shared<CompiledExprNode>();
    node->source_expr = &expr;
    node->return_type = expr.return_type;

    if (depth > kMaxExprCompileDepth) {
        if (error_out != nullptr && error_out->empty()) {
            *error_out = "[OWNER:PLANNER_LOWER] Expression depth exceeded maximum limit";
        }
        return node;
    }

    const ExpressionClass cls = expr.GetExpressionClass();
    switch (cls) {
    case ExpressionClass::BOUND_REF:
    case ExpressionClass::BOUND_COLUMN_REF:
        node->kind = ExprOpDispatchKind::ColumnRef;
        return node;

    case ExpressionClass::BOUND_CONSTANT:
        node->kind = ExprOpDispatchKind::Constant;
        return node;

    case ExpressionClass::BOUND_CAST: {
        const Expression *md5_arg = nullptr;
        bool md5_is_lower = false;
        if (MatchMd5NumberHalfBitMacro(expr, md5_arg, md5_is_lower) && md5_arg != nullptr) {
            node->kind = ExprOpDispatchKind::DynamicString;
            node->canonical_name = md5_is_lower ? "md5_number_lower" : "md5_number_upper";
            uint32_t spec_id = 0u;
            bool is_post = false;
            const LogicalType md5_arg_t = md5_arg->return_type;
            if (dyn_dispatch::LookupDynamicScalarSpecTyped(
                    node->canonical_name.c_str(), expr.return_type, &md5_arg_t, 1u, &spec_id,
                    &is_post) != nullptr) {
                node->spec_id = spec_id;
                if (is_post) {
                    node->flags |= expr_plan_flags::kDynSpecPostKey;
                }
            }
            node->flags |= expr_plan_flags::kMd5HalfBitMacro;
            node->children.reserve(1u);
            node->children.push_back(
                CompileExprRecursive(*md5_arg, inside_sql_try, depth + 1, error_out));
            return node;
        }
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        node->kind = ce.try_cast ? ExprOpDispatchKind::TryCast : ExprOpDispatchKind::Cast;
        node->flags = ComputeCastFlags(ce);
        if (ce.child) {
            node->children.reserve(1u);
            node->children.push_back(
                CompileExprRecursive(*ce.child, inside_sql_try, depth + 1, error_out));
        }
        return node;
    }

    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        node->kind = ExprOpDispatchKind::Conjunction;
        if (condition_policy::NeedsActiveRows(expr)) node->flags |= expr_plan_flags::kNeedsActiveRows;
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_OR) {
            node->flags |= expr_plan_flags::kConjunctionOr;
        }
        node->children.reserve(conj.children.size());
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                node->children.push_back(
                    CompileExprRecursive(*conj.children[i], inside_sql_try, depth + 1, error_out));
                if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND)
                    StampPredicateOrder(*node->children.back());
            }
        }
        return node;
    }

    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        node->kind = ExprOpDispatchKind::Comparison;
        node->children.reserve(2u);
        if (cmp.left) {
            if (IsInt128OrWideDecimalType(cmp.left->return_type)) {
                node->flags |= expr_plan_flags::kVmUsesInt128;
            }
            if (cmp.left->return_type.id() == LogicalTypeId::UHUGEINT) {
                node->flags |= expr_plan_flags::kVmUsesUHugeInt;
            }
            node->children.push_back(
                CompileExprRecursive(*cmp.left, inside_sql_try, depth + 1, error_out));
        }
        if (cmp.right) {
            if (IsInt128OrWideDecimalType(cmp.right->return_type)) {
                node->flags |= expr_plan_flags::kVmUsesInt128;
            }
            if (cmp.right->return_type.id() == LogicalTypeId::UHUGEINT) {
                node->flags |= expr_plan_flags::kVmUsesUHugeInt;
            }
            node->children.push_back(
                CompileExprRecursive(*cmp.right, inside_sql_try, depth + 1, error_out));
        }
        return node;
    }

    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &bw = expr.Cast<BoundBetweenExpression>();
        node->kind = ExprOpDispatchKind::Between;
        node->children.reserve(3u);
        if (bw.input) {
            node->children.push_back(
                CompileExprRecursive(*bw.input, inside_sql_try, depth + 1, error_out));
        }
        if (bw.lower) {
            node->children.push_back(
                CompileExprRecursive(*bw.lower, inside_sql_try, depth + 1, error_out));
        }
        if (bw.upper) {
            node->children.push_back(
                CompileExprRecursive(*bw.upper, inside_sql_try, depth + 1, error_out));
        }
        return node;
    }

    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        node->kind = ExprOpDispatchKind::CaseWhen;
        if (condition_policy::NeedsActiveRows(expr)) node->flags |= expr_plan_flags::kNeedsActiveRows;
        bool all_lit_varchar = (ce.return_type.id() == LogicalTypeId::VARCHAR &&
                                !ce.case_checks.empty());
        node->children.reserve(ce.case_checks.size() * 2u + (ce.else_expr ? 1u : 0u));
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (ce.case_checks[i].when_expr) {
                node->children.push_back(CompileExprRecursive(*ce.case_checks[i].when_expr,
                                                              inside_sql_try, depth + 1,
                                                              error_out));
            }
            if (ce.case_checks[i].then_expr) {
                if (all_lit_varchar && !IsConstVarcharOrNullArm(*ce.case_checks[i].then_expr)) {
                    all_lit_varchar = false;
                }
                node->children.push_back(CompileExprRecursive(*ce.case_checks[i].then_expr,
                                                              inside_sql_try, depth + 1,
                                                              error_out));
            } else {
                all_lit_varchar = false;
            }
        }
        if (ce.else_expr) {
            if (all_lit_varchar && !IsConstVarcharOrNullArm(*ce.else_expr)) {
                all_lit_varchar = false;
            }
            node->children.push_back(
                CompileExprRecursive(*ce.else_expr, inside_sql_try, depth + 1, error_out));
        }
        if (all_lit_varchar) {
            node->flags |= expr_plan_flags::kCaseLiteralStringEnum;
        }
        return node;
    }

    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_TRY) {
            node->kind = ExprOpDispatchKind::SqlTryOperator;
            if (op.children.size() == 1u && op.children[0]) {
                auto text = nullable_operands::PlanIntervalParse(*op.children[0], node->interval_parse);
                if (text) {
                    node->nullable_retry.reset(text.release());
                    node->children.push_back(CompileExprRecursive(*node->nullable_retry, true, depth + 1, error_out));
                    return node;
                }
                auto retry = nullable_operands::PlanRetry(*op.children[0], node->nullable_first, node->nullable_cast_spec);
                if (retry) {
                    node->nullable_input = !node->nullable_cast_spec &&
                        nullable_operands::UseNullableInput(*op.children[0], *retry);
                    node->nullable_retry.reset(retry.release());
                }
            }
            node->children.reserve(op.children.size());
            for (size_t i = 0u; i < op.children.size(); ++i) {
                if (op.children[i]) {
                    node->children.push_back(
                        CompileExprRecursive(node->nullable_input ? *node->nullable_retry : *op.children[i],
                                             true, depth + 1, error_out));
                }
            }
            return node;
        }
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            node->kind = ExprOpDispatchKind::InList;
            if (et == ExpressionType::COMPARE_NOT_IN) {
                node->flags |= expr_plan_flags::kOpNotIn;
            }
        } else if (et == ExpressionType::OPERATOR_COALESCE) {
            const Expression *sp_src = nullptr;
            const Expression *sp_delim = nullptr;
            const Expression *sp_idx = nullptr;
            if (plan::IsSplitPartCoalesceMacro(expr, &sp_src, &sp_delim, &sp_idx) &&
                sp_src != nullptr && sp_delim != nullptr && sp_idx != nullptr) {
                node->kind = ExprOpDispatchKind::DynamicString;
                node->canonical_name = "split_part";
                node->flags |= (expr_plan_flags::kSplitPartCoalesceMacro |
                                expr_plan_flags::kDynSpecDirectString);
                node->children.reserve(3u);
                node->children.push_back(
                    CompileExprRecursive(*sp_src, inside_sql_try, depth + 1, error_out));
                node->children.push_back(
                    CompileExprRecursive(*sp_delim, inside_sql_try, depth + 1, error_out));
                node->children.push_back(
                    CompileExprRecursive(*sp_idx, inside_sql_try, depth + 1, error_out));
                return node;
            }
            node->kind = ExprOpDispatchKind::Coalesce;
        } else if (et == ExpressionType::OPERATOR_NULLIF) {
            node->kind = ExprOpDispatchKind::NullIf;
            node->canonical_name = "nullif";
        } else if (et == ExpressionType::OPERATOR_IS_NULL) {
            node->kind = ExprOpDispatchKind::VmProgram;
            node->flags |= expr_plan_flags::kOpIsNull;
        } else if (et == ExpressionType::OPERATOR_IS_NOT_NULL) {
            node->kind = ExprOpDispatchKind::VmProgram;
            node->flags |= expr_plan_flags::kOpIsNotNull;
        } else if (et == ExpressionType::OPERATOR_NOT) {
            node->kind = ExprOpDispatchKind::VmProgram;
            node->flags |= expr_plan_flags::kOpNot;
        } else {
            if (inside_sql_try) {
                node->kind = ExprOpDispatchKind::AllowedMaskedHost;
            } else if (error_out != nullptr && error_out->empty()) {
                *error_out = "[OWNER:PLANNER_LOWER] Unsupported BoundOperatorExpression: " +
                             op.ToString();
            }
        }
        node->children.reserve(op.children.size());
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (op.children[i]) {
                node->children.push_back(
                    CompileExprRecursive(*op.children[i], inside_sql_try, depth + 1, error_out));
            }
        }
        return node;
    }

    case ExpressionClass::BOUND_AGGREGATE: {
        const BoundAggregateExpression &agg = expr.Cast<BoundAggregateExpression>();
        node->kind = ExprOpDispatchKind::VmProgram;
        node->flags |= expr_plan_flags::kAggOrWindowContainer;
        node->canonical_name = CanonicalFuncName(agg);
        const size_t n_ord = agg.order_bys ? agg.order_bys->orders.size() : 0u;
        node->children.reserve(agg.children.size() + (agg.filter ? 1u : 0u) + n_ord);
        for (size_t i = 0u; i < agg.children.size(); ++i) {
            if (agg.children[i]) {
                node->children.push_back(
                    CompileExprRecursive(*agg.children[i], inside_sql_try, depth + 1, error_out));
            }
        }
        if (agg.filter) {
            node->children.push_back(
                CompileExprRecursive(*agg.filter, inside_sql_try, depth + 1, error_out));
        }
        if (agg.order_bys) {
            for (size_t i = 0u; i < agg.order_bys->orders.size(); ++i) {
                if (agg.order_bys->orders[i].expression) {
                    node->children.push_back(CompileExprRecursive(
                        *agg.order_bys->orders[i].expression, inside_sql_try, depth + 1,
                        error_out));
                }
            }
        }
        return node;
    }

    case ExpressionClass::BOUND_WINDOW: {
        const BoundWindowExpression &win = expr.Cast<BoundWindowExpression>();
        node->kind = ExprOpDispatchKind::VmProgram;
        node->flags |= expr_plan_flags::kAggOrWindowContainer;
        node->canonical_name =
            win.aggregate ? CanonicalizeDuckDbFuncName(win.aggregate->name)
                          : ExpressionTypeToString(win.type);
        const size_t est_children = win.partitions.size() + win.orders.size() +
                                    win.children.size() + win.arg_orders.size() + 5u;
        node->children.reserve(est_children);
        for (size_t i = 0u; i < win.partitions.size(); ++i) {
            if (win.partitions[i]) {
                node->children.push_back(
                    CompileExprRecursive(*win.partitions[i], inside_sql_try, depth + 1, error_out));
            }
        }
        for (size_t i = 0u; i < win.orders.size(); ++i) {
            if (win.orders[i].expression) {
                node->children.push_back(CompileExprRecursive(*win.orders[i].expression,
                                                              inside_sql_try, depth + 1,
                                                              error_out));
            }
        }
        for (size_t i = 0u; i < win.children.size(); ++i) {
            if (win.children[i]) {
                node->children.push_back(
                    CompileExprRecursive(*win.children[i], inside_sql_try, depth + 1, error_out));
            }
        }
        for (size_t i = 0u; i < win.arg_orders.size(); ++i) {
            if (win.arg_orders[i].expression) {
                node->children.push_back(CompileExprRecursive(*win.arg_orders[i].expression,
                                                              inside_sql_try, depth + 1,
                                                              error_out));
            }
        }
        if (win.start_expr) {
            node->children.push_back(
                CompileExprRecursive(*win.start_expr, inside_sql_try, depth + 1, error_out));
        }
        if (win.end_expr) {
            node->children.push_back(
                CompileExprRecursive(*win.end_expr, inside_sql_try, depth + 1, error_out));
        }
        if (win.offset_expr) {
            node->children.push_back(
                CompileExprRecursive(*win.offset_expr, inside_sql_try, depth + 1, error_out));
        }
        if (win.default_expr) {
            node->children.push_back(
                CompileExprRecursive(*win.default_expr, inside_sql_try, depth + 1, error_out));
        }
        if (win.filter_expr) {
            node->children.push_back(
                CompileExprRecursive(*win.filter_expr, inside_sql_try, depth + 1, error_out));
        }
        return node;
    }

    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string cname = CanonicalFuncName(fn);
        node->canonical_name = cname;

        // Compile all children first so every descendant is pre-lowered in one pass.
        node->children.reserve(fn.children.size());
        bool any_i128 = IsInt128OrWideDecimalType(fn.return_type);
        bool any_u128 = (fn.return_type.id() == LogicalTypeId::UHUGEINT);
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (fn.children[i]) {
                if (IsInt128OrWideDecimalType(fn.children[i]->return_type)) {
                    any_i128 = true;
                }
                if (fn.children[i]->return_type.id() == LogicalTypeId::UHUGEINT) {
                    any_u128 = true;
                }
                node->children.push_back(
                    CompileExprRecursive(*fn.children[i], inside_sql_try, depth + 1, error_out));
            }
        }

        // 1. AllowedMaskedHost (levenshtein/editdist3 & volatile zero-arg RNGs).
        plan::ExprCapabilityOptions cap_opts;
        cap_opts.reject_volatile = false;
        if (plan::detail::IsAllowedMaskedHostFunction(fn, cname, cap_opts)) {
            node->kind = ExprOpDispatchKind::AllowedMaskedHost;
            return node;
        }

        // 2. NullIf & GreatestLeast.
        if (cname == "nullif") {
            node->kind = ExprOpDispatchKind::NullIf;
            return node;
        }
        if (cname == "greatest" || cname == "least") {
            node->kind = ExprOpDispatchKind::GreatestLeast;
            return node;
        }

        // 3. UnicodeCase (`lower`, `upper`, `casefold`).
        if (cname == "lower" || cname == "upper" || cname == "casefold") {
            node->kind = ExprOpDispatchKind::UnicodeCase;
            return node;
        }

        // 4. StripAccents (with typed `spec_id` stamped from dynamic_scalar_specs).
        if (cname == "strip_accents") {
            node->kind = ExprOpDispatchKind::StripAccents;
            uint32_t spec_id = 0u;
            bool is_post = false;
            if (LookupDynSpecForBoundFn(fn, cname, spec_id, is_post) != nullptr) {
                node->spec_id = spec_id;
                if (is_post) {
                    node->flags |= expr_plan_flags::kDynSpecPostKey;
                }
            }
            return node;
        }

        // 5. PrintfFormat (`printf`, `format`).
        if (cname == "printf" || cname == "format") {
            node->kind = ExprOpDispatchKind::PrintfFormat;
            auto pieces = std::make_shared<CompiledFormatPlan>();
            if (plan::detail::IsKeyEncodedPrintfOrFormatHandledNatively(fn, cname, pieces.get()))
                node->format_plan = std::move(pieces);
            if (!fn.children.empty() && fn.children[0] &&
                IsNonNullConstVarcharExpr(*fn.children[0])) {
                node->const_arg_idx = 0;
                node->flags |= expr_plan_flags::kHasConstArg;
            }
            return node;
        }

        // 6. StringSimilarity (`jaro_similarity`, `jaro_winkler_similarity`, `hamming`, `jaccard`).
        // Matches executor broadcast contract `sc[0] != sc[1]`, 3-arg const cutoff `sc[2]`,
        // and NULL-constant short-circuit detection across `children[0..arity-1]`.
        if (cname == "jaro_similarity" || cname == "jaro_winkler_similarity" ||
            cname == "hamming" || cname == "jaccard") {
            node->kind = ExprOpDispatchKind::StringSimilarity;
            uint32_t spec_id = 0u;
            bool is_post = false;
            if (LookupDynSpecForBoundFn(fn, cname, spec_id, is_post) != nullptr) {
                node->spec_id = spec_id;
                if (is_post) {
                    node->flags |= expr_plan_flags::kDynSpecPostKey;
                }
            }
            bool sn[3] = {false, false, false};
            bool sc[3] = {false, false, false};
            const size_t sim_arity = fn.children.size();
            for (size_t a = 0u; a < sim_arity && a < 3u; ++a) {
                if (!fn.children[a]) {
                    continue;
                }
                if (fn.children[a]->return_type.id() == LogicalTypeId::SQLNULL) {
                    sn[a] = true;
                    continue;
                }
                if (fn.children[a]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    continue;
                }
                const BoundConstantExpression &ce =
                    fn.children[a]->Cast<BoundConstantExpression>();
                if (ce.value.IsNull()) {
                    sn[a] = true;
                } else {
                    sc[a] = (a >= 2u || ce.return_type.id() == LogicalTypeId::VARCHAR);
                }
            }
            if (sn[0] || sn[1] || sn[2]) {
                node->flags |= expr_plan_flags::kSimHasNullConst;
            }
            if (sc[0] && !sc[1]) {
                node->const_arg_idx = 0;
                node->flags |= expr_plan_flags::kHasConstArg;
            } else if (sc[1] && !sc[0]) {
                node->const_arg_idx = 1;
                node->flags |= expr_plan_flags::kHasConstArg;
            } else {
                node->const_arg_idx = -1;
            }
            if (sc[2] && !(sc[0] && sc[1])) {
                node->flags |= expr_plan_flags::kSimConstCutoff;
            }
            return node;
        }

        // 7. RegexReplace (`regexp_replace`).
        if (cname == "regexp_replace") {
            node->kind = ExprOpDispatchKind::RegexReplace;
            std::string pat, rew, opts;
            if (fn.children.size() >= 2u && fn.children[1] &&
                IsNonNullConstVarcharExpr(*fn.children[1], &pat)) {
                node->const_arg_idx = 1;
                node->flags |= expr_plan_flags::kHasConstArg;
            }
            if (fn.children.size() >= 3u && fn.children[2]) {
                (void)IsNonNullConstVarcharExpr(*fn.children[2], &rew);
            }
            if (fn.children.size() >= 4u && fn.children[3]) {
                (void)IsNonNullConstVarcharExpr(*fn.children[3], &opts);
            }
            bool has_non_ascii = false;
            bool ci = false;
            (void)PatternOrOptionsRequireUnicodeRegex(pat, opts, has_non_ascii, ci);
            if (NeedsByteRegexVm(pat, &rew, opts)) {
                node->regex_byte_program = true;
                node->kind = ExprOpDispatchKind::RegexUnicode;
            }
            if (has_non_ascii || BytesContainNonAscii(rew)) {
                node->flags |= expr_plan_flags::kRegexHasNonAscii;
            }
            if (ci) {
                node->flags |= expr_plan_flags::kRegexCaseInsensitive;
            }
            return node;
        }

        // 8. RegexNfa / RegexUnicode.
        if (cname == "regexp_extract_all" || cname == "regexp_split_to_array" ||
            cname == "string_split_regex" || cname == "str_split_regex") {
            node->kind = ExprOpDispatchKind::RegexUnicode;
            std::string pat;
            if (fn.children.size() >= 2u && fn.children[1] &&
                IsNonNullConstVarcharExpr(*fn.children[1], &pat)) {
                node->const_arg_idx = 1;
                node->flags |= expr_plan_flags::kHasConstArg;
                if (BytesContainNonAscii(pat)) {
                    node->flags |= expr_plan_flags::kRegexHasNonAscii;
                }
            }
            return node;
        }
        if (cname == "regexp_matches" || cname == "regexp_full_match" ||
            cname == "regexp_extract" || cname == "similar_to" || cname == "not_similar_to") {
            const bool is_similar_to = (cname == "similar_to" || cname == "not_similar_to");
            std::string pat, opts;
            if (fn.children.size() >= 2u && fn.children[1] &&
                IsNonNullConstVarcharExpr(*fn.children[1], &pat)) {
                node->const_arg_idx = 1;
                node->flags |= expr_plan_flags::kHasConstArg;
            }
            const size_t opts_idx = (cname == "regexp_extract") ? 3u : 2u;
            if (!is_similar_to &&
                fn.children.size() > opts_idx && fn.children[opts_idx]) {
                (void)IsNonNullConstVarcharExpr(*fn.children[opts_idx], &opts);
            }
            bool has_non_ascii = false;
            bool ci = false;
            const bool need_unicode =
                PatternOrOptionsRequireUnicodeRegex(pat, opts, has_non_ascii, ci);
            // `similar_to` / `not_similar_to` ALWAYS route through RegexNfa (Unicode PikeVM
            // does not accept SQL SIMILAR TO syntax).
            node->kind = (!is_similar_to && need_unicode) ? ExprOpDispatchKind::RegexUnicode
                                                          : ExprOpDispatchKind::RegexNfa;
            if (!is_similar_to && need_unicode && NeedsByteRegexVm(pat, nullptr, opts)) {
                node->regex_byte_program = true;
            }
            if (cname == "not_similar_to") {
                node->flags |= expr_plan_flags::kRegexNegated;
            }
            if (has_non_ascii) {
                node->flags |= expr_plan_flags::kRegexHasNonAscii;
            }
            if (ci) {
                node->flags |= expr_plan_flags::kRegexCaseInsensitive;
            }
            return node;
        }

        // 9. M6Longtail (`json_*`, `tzdb_*`, vector distance/similarity).
        if (IsM6LongtailFuncName(cname)) {
            node->kind = ExprOpDispatchKind::M6Longtail;
            return node;
        }

        // 10. NestedListStructMap (`list_extract`/`array_extract` on LIST/ARRAY, `list_value`,
        //     `list_sort`, `struct_extract`, `map_extract*`, zero-mat LIST(VARCHAR) fusion, etc.).
        bool is_list_fusion = false;
        if (IsNestedListStructMapFunc(fn, cname, is_list_fusion)) {
            node->kind = ExprOpDispatchKind::NestedListStructMap;
            if (plan::detail::IsNativeStructConstructor(fn, cname)) {
                node->flags |= expr_plan_flags::kStructConstructor;
            } else if (is_list_fusion) {
                node->flags |= expr_plan_flags::kListVarcharFusion;
            }
            return node;
        }

        // 11. TemporalExt (`time_bucket`, `date_trunc`, `date_diff`, `date_part`, `extract`,
        //     `timezone*`, `to_*` interval constructors, `make_date`/`make_timestamp`/`make_time`,
        //     temporal +/-, etc.).
        if (IsTemporalExtFuncName(fn, cname)) {
            node->kind = ExprOpDispatchKind::TemporalExt;
            node->interval_unit = FusedIntervalUnit(*node);
            uint32_t spec_id = 0u;
            bool is_post = false;
            if (LookupDynSpecForBoundFn(fn, cname, spec_id, is_post) != nullptr) {
                node->spec_id = spec_id;
                if (is_post) {
                    node->flags |= expr_plan_flags::kDynSpecPostKey;
                }
            }
            return node;
        }

        // 12. DynamicString (type-checked table-driven dynamic scalar specs + direct string ops).
        uint32_t dyn_spec_id = 0u;
        bool dyn_is_post = false;
        if (LookupDynSpecForBoundFn(fn, cname, dyn_spec_id, dyn_is_post) != nullptr) {
            node->kind = ExprOpDispatchKind::DynamicString;
            node->spec_id = dyn_spec_id;
            if (dyn_is_post) {
                node->flags |= expr_plan_flags::kDynSpecPostKey;
            }
            return node;
        }
        if (IsDirectDynamicStringFuncName(fn, cname)) {
            node->kind = ExprOpDispatchKind::DynamicString;
            node->flags |= expr_plan_flags::kDynSpecDirectString;
            return node;
        }

        // 13. Native VM arithmetic/math/bitwise/HUGEINT/UHUGEINT/comparison/hash/utility ops.
        if (plan::detail::IsNativeGpuScalarFuncName(cname) ||
            plan::IsCompressedMaterializationName(fn.function.name) ||
            cname == "create_sort_key") {
            node->kind = ExprOpDispatchKind::VmProgram;
            if (any_i128) {
                node->flags |= expr_plan_flags::kVmUsesInt128;
            }
            if (any_u128) {
                node->flags |= expr_plan_flags::kVmUsesUHugeInt;
            }
            if (IsCheckedOverflowVmFuncName(cname)) {
                node->flags |= expr_plan_flags::kVmCheckedOverflow;
            }
            return node;
        }

        // 14. Unrecognized function inside OPERATOR_TRY maps to AllowedMaskedHost.
        if (inside_sql_try) {
            node->kind = ExprOpDispatchKind::AllowedMaskedHost;
            return node;
        }

        if (error_out != nullptr && error_out->empty()) {
            *error_out = "[OWNER:PLANNER_LOWER] Unclassified expression function: " +
                         fn.function.name;
        }
        return node;
    }

    default:
        if (inside_sql_try) {
            node->kind = ExprOpDispatchKind::AllowedMaskedHost;
        } else if (error_out != nullptr && error_out->empty()) {
            *error_out = "[OWNER:PLANNER_LOWER] Unsupported expression class: " + expr.ToString();
        }
        return node;
    }
}

const CompiledExprNode *FindInSubtree(const CompiledExprNode &node, const Expression *expr) {
    if (node.source_expr == expr) {
        return &node;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i]) {
            const CompiledExprNode *hit = FindInSubtree(*node.children[i], expr);
            if (hit != nullptr) {
                return hit;
            }
        }
    }
    return nullptr;
}

void AppendTableFilterRecursive(const TableFilter &tf,
                                std::vector<std::shared_ptr<CompiledExprNode>> &out,
                                bool &all_ok,
                                std::string *error_out,
                                int depth) {
    if (depth > kMaxExprCompileDepth) {
        return;
    }
    switch (tf.filter_type) {
    case TableFilterType::EXPRESSION_FILTER: {
        const ExpressionFilter &ef = tf.Cast<ExpressionFilter>();
        if (ef.expr) {
            auto cn = CompilePhysicalExprNode(*ef.expr, error_out);
            if (!cn || CompiledExprTreeHasUnset(*cn)) {
                all_ok = false;
            }
            out.push_back(std::move(cn));
        }
        break;
    }
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &cf = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < cf.child_filters.size(); ++i) {
            if (cf.child_filters[i]) {
                AppendTableFilterRecursive(*cf.child_filters[i], out, all_ok, error_out, depth + 1);
            }
        }
        break;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &cf = tf.Cast<ConjunctionOrFilter>();
        for (size_t i = 0u; i < cf.child_filters.size(); ++i) {
            if (cf.child_filters[i]) {
                AppendTableFilterRecursive(*cf.child_filters[i], out, all_ok, error_out, depth + 1);
            }
        }
        break;
    }
    case TableFilterType::OPTIONAL_FILTER: {
        const OptionalFilter &of = tf.Cast<OptionalFilter>();
        if (of.child_filter) {
            AppendTableFilterRecursive(*of.child_filter, out, all_ok, error_out, depth + 1);
        }
        break;
    }
    case TableFilterType::STRUCT_EXTRACT: {
        const StructFilter &sf = tf.Cast<StructFilter>();
        if (sf.child_filter) {
            AppendTableFilterRecursive(*sf.child_filter, out, all_ok, error_out, depth + 1);
        }
        break;
    }
    default:
        break;
    }
}

void AppendTableFilterExprs(const TableFilterSet *filters,
                            std::vector<std::shared_ptr<CompiledExprNode>> &out,
                            bool &all_ok,
                            std::string *error_out) {
    if (filters == nullptr || filters->filters.empty()) {
        return;
    }
    // Sort column keys deterministically so root_exprs order is identical across runs.
    std::vector<idx_t> col_keys;
    col_keys.reserve(filters->filters.size());
    for (const auto &entry : filters->filters) {
        if (entry.second) {
            col_keys.push_back(entry.first);
        }
    }
    if (col_keys.empty()) {
        return;
    }
    std::sort(col_keys.begin(), col_keys.end());
    for (size_t i = 0u; i < col_keys.size(); ++i) {
        const auto it = filters->filters.find(col_keys[i]);
        if (it != filters->filters.end() && it->second) {
            AppendTableFilterRecursive(*it->second, out, all_ok, error_out, 0);
        }
    }
}

bool CompileTreePostOrder(ExecNode &node, int depth, std::string *error_out) {
    if (depth > kMaxTreeWalkDepth) {
        return true;
    }
    bool all_ok = true;
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && !CompileTreePostOrder(*node.children[i], depth + 1, error_out)) {
            all_ok = false;
        }
    }
    if (!CompilePhysicalExprPlanForNode(node, error_out)) {
        all_ok = false;
    }
    return all_ok;
}

bool VerifyTreeRecursive(const ExecNode &node, int depth, std::string *error_out) {
    if (depth > kMaxTreeWalkDepth) {
        return true;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && !VerifyTreeRecursive(*node.children[i], depth + 1, error_out)) {
            return false;
        }
    }
    if (!node.phys_plan.expr_plan) {
        if (error_out != nullptr && error_out->empty()) {
            *error_out = "[OWNER:PLANNER_LOWER] Missing PhysicalExprPlan on ExecNode";
        }
        return false;
    }
    return VerifyPhysicalExprPlanComplete(*node.phys_plan.expr_plan, error_out);
}

} // namespace

std::shared_ptr<CompiledExprNode> CompilePhysicalExprNode(const Expression &expr,
                                                          std::string *error_out) {
    auto node = CompileExprRecursive(expr, false, 0, error_out);
    StampPredicateOrder(*node);
    return node;
}

bool CompiledExprTreeHasUnset(const CompiledExprNode &node) {
    if (node.kind == ExprOpDispatchKind::Unset) {
        return true;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && CompiledExprTreeHasUnset(*node.children[i])) {
            return true;
        }
    }
    return false;
}

bool CompilePhysicalExprPlanForNode(ExecNode &node, std::string *error_out) {
    auto plan = std::make_shared<PhysicalExprPlan>();

    const size_t approx_roots = node.expressions.size() + node.groups.size() +
                                (node.join_conditions.size() * 2u) +
                                (node.join_predicate ? 1u : 0u) + node.orders.size() +
                                node.duplicate_eliminated_columns.size();
    if (approx_roots > 0u) {
        plan->root_exprs.reserve(approx_roots);
    }

    bool all_ok = true;
    auto push_expr = [&](const Expression *e) {
        if (e == nullptr) {
            return;
        }
        auto cn = CompilePhysicalExprNode(*e, error_out);
        if (!cn || CompiledExprTreeHasUnset(*cn)) {
            all_ok = false;
        }
        plan->root_exprs.push_back(std::move(cn));
    };

    // Deterministic root ordering: expressions -> groups -> join_conditions (+ predicate)
    // -> orders -> duplicate_eliminated_columns -> expression_rows -> table_filters.
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        push_expr(node.expressions[i].get());
    }
    for (size_t i = 0u; i < node.groups.size(); ++i) {
        push_expr(node.groups[i].get());
    }
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        push_expr(node.join_conditions[i].left.get());
        push_expr(node.join_conditions[i].right.get());
    }
    if (node.join_predicate) {
        push_expr(node.join_predicate.get());
    }
    for (size_t i = 0u; i < node.orders.size(); ++i) {
        push_expr(node.orders[i].expression.get());
    }
    for (size_t i = 0u; i < node.duplicate_eliminated_columns.size(); ++i) {
        push_expr(node.duplicate_eliminated_columns[i].get());
    }
    for (size_t r = 0u; r < node.expression_rows.size(); ++r) {
        for (size_t c = 0u; c < node.expression_rows[r].size(); ++c) {
            push_expr(node.expression_rows[r][c].get());
        }
    }
    AppendTableFilterExprs(node.table_filters.get(), plan->root_exprs, all_ok, error_out);
    AppendTableFilterExprs(node.direct_storage.table_filters.get(), plan->root_exprs, all_ok,
                           error_out);

    plan->compiled = all_ok;
    node.phys_plan.expr_plan = std::move(plan);
    if (!all_ok) {
        node.phys_plan.owner_component = OwnerComponent::PlannerLower;
        if (error_out != nullptr && error_out->empty()) {
            *error_out = "[OWNER:PLANNER_LOWER] Failed to pre-compile PhysicalExprPlan node";
        }
    }
    return all_ok;
}

bool CompilePhysicalExprPlansForTree(ExecNode &root, std::string *error_out) {
    return CompileTreePostOrder(root, 0, error_out);
}

const CompiledExprNode *GetCompiledExprAt(const PhysicalExprPlan &plan, size_t root_index) {
    if (root_index >= plan.root_exprs.size()) {
        return nullptr;
    }
    return plan.root_exprs[root_index].get();
}

const CompiledExprNode *FindCompiledExpr(const PhysicalExprPlan &plan, const Expression *expr) {
    if (expr == nullptr) {
        return nullptr;
    }
    // Fast path: check root slots directly first (covers >90% of operator-level lookups).
    for (size_t i = 0u; i < plan.root_exprs.size(); ++i) {
        if (plan.root_exprs[i] && plan.root_exprs[i]->source_expr == expr) {
            return plan.root_exprs[i].get();
        }
    }
    // Fallback: DFS into compiled child subtrees.
    for (size_t i = 0u; i < plan.root_exprs.size(); ++i) {
        if (plan.root_exprs[i]) {
            const CompiledExprNode *hit = FindInSubtree(*plan.root_exprs[i], expr);
            if (hit != nullptr) {
                return hit;
            }
        }
    }
    return nullptr;
}

const CompiledExprNode *FindCompiledExprInNode(const ExecNode &node, const Expression *expr) {
    if (!node.phys_plan.expr_plan) {
        return nullptr;
    }
    return FindCompiledExpr(*node.phys_plan.expr_plan, expr);
}

bool VerifyPhysicalExprPlanComplete(const PhysicalExprPlan &plan, std::string *error_out) {
    if (!plan.compiled) {
        if (error_out != nullptr && error_out->empty()) {
            *error_out = "[OWNER:PLANNER_LOWER] PhysicalExprPlan::compiled is false";
        }
        return false;
    }
    for (size_t i = 0u; i < plan.root_exprs.size(); ++i) {
        if (!plan.root_exprs[i] || CompiledExprTreeHasUnset(*plan.root_exprs[i])) {
            if (error_out != nullptr && error_out->empty()) {
                *error_out =
                    "[OWNER:PLANNER_LOWER] PhysicalExprPlan contains ExprOpDispatchKind::Unset";
            }
            return false;
        }
    }
    return true;
}

bool VerifyExecTreePhysicalExprPlans(const ExecNode &root, std::string *error_out) {
    return VerifyTreeRecursive(root, 0, error_out);
}

} // namespace tenzza
} // namespace duckdb
