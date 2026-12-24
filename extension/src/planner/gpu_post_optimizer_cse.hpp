// SPDX-License-Identifier: Apache-2.0
// General GPU CSE-hoisted expression inliner for LogicalOperator plans:
//   1. Inlines CSE-hoisted BIT / UHUGEINT->BIT->VARCHAR wrappers (and md5_number inside BIT casts)
//      into parent PROJECTION / AGGREGATE / FILTER / ORDER_BY / TOP_N nodes so BIT columns never
//      leak into child plans and MatchMd5NumberHalfBitMacro fires cleanly.
//   2. Inlines CSE-hoisted zero-materialization LIST(VARCHAR) producers (string_split,
//      regexp_split_to_array, string_split_regex, regexp_extract_all, parse_path) into parent
//      PROJECTION / AGGREGATE / FILTER / ORDER_BY / TOP_N chains whenever every consumer is a
//      fusable scalar extractor (array_extract/list_extract/len/length/array_length/list_contains/
//      array_has/list_position/list_first/list_last/list_aggr('first'|'last')).
//   3. Inlines CSE-hoisted create_sort_key(k0, mod0, ...) into parent supported ordered
//      BOUND_AGGREGATE children (arg_min/arg_max/arg_min_null/arg_max_null and aliases)
//      so create_sort_key never remains in a child PROJECTION while preserving strict
//      fail-closed throw safety across row-reducing operators and conditional/dead refs.
// Strict -std=c++11 compliant.
#pragma once

#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "re2/re2.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace gpu_cse_detail {

enum CseCandidateKind : uint8_t {
    kCseNone = 0u,
    kCseBitWrapper = 1u,          // CAST(... AS BIT) or CAST(CAST(... AS BIT) AS VARCHAR)
    kCseMd5NumberOnlyInBit = 2u,  // md5_number(...) when consumed inside CAST(... AS BIT)
    kCseStringSplitList = 3u,     // string_split / str_split / string_to_array / split
    kCseRegexOrPathList = 4u,     // regexp_extract_all / string_split_regex / regexp_split_to_array / parse_path
    kCseCreateSortKey = 5u        // create_sort_key(k0, mod0, ...) for supported ordered aggregates
};

inline bool IsValidCreateSortKeyModifier(const std::string &val) {
    const std::string lcase = StringUtil::Replace(StringUtil::Lower(val), "_", " ");
    const bool ok_dir =
        StringUtil::StartsWith(lcase, "asc") || StringUtil::StartsWith(lcase, "desc");
    const bool ok_nulls = StringUtil::EndsWith(lcase, "nulls first") ||
                          StringUtil::EndsWith(lcase, "nulls last");
    return ok_dir && ok_nulls;
}

inline bool IsValidCreateSortKeyExpr(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (CanonicalFuncName(fn) != "create_sort_key") return false;
    if (fn.children.size() < 2u || (fn.children.size() & 1u) != 0u) return false;
    if (fn.return_type.id() == LogicalTypeId::INVALID) return false;
    for (size_t k = 0u; k < fn.children.size(); k += 2u) {
        if (!fn.children[k] || !fn.children[k + 1u]) return false;
        if (fn.children[k + 1u]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
            fn.children[k + 1u]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        const Value &mv = fn.children[k + 1u]->Cast<BoundConstantExpression>().value;
        if (mv.IsNull() || !IsValidCreateSortKeyModifier(StringValue::Get(mv))) {
            return false;
        }
    }
    return true;
}

inline bool IsSupportedCreateSortKeyAggConsumer(const BoundAggregateExpression &ba,
                                                size_t child_pos) {
    if (child_pos != 1u || ba.children.size() != 2u || !ba.children[0] || !ba.children[1]) {
        return false;
    }
    if (ba.order_bys && !ba.order_bys->orders.empty()) {
        return false;
    }
    const std::string lname = CanonicalFuncName(ba);
    return lname == "arg_min" || lname == "argmin" || lname == "min_by" ||
           lname == "arg_max" || lname == "argmax" || lname == "max_by" ||
           lname == "arg_min_null" || lname == "arg_max_null";
}

inline unique_ptr<Expression> MakeCseDeadSlotReplacement(CseCandidateKind kind,
                                                         const LogicalType &slot_type) {
    if (kind == kCseCreateSortKey && slot_type.id() != LogicalTypeId::INVALID) {
        return make_uniq<BoundConstantExpression>(Value(slot_type));
    }
    return make_uniq<BoundConstantExpression>(Value::INTEGER(0));
}

inline bool IsConstFirstOrLastStr(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    if (v.IsNull() || v.type().id() != LogicalTypeId::VARCHAR) return false;
    const std::string s = StringUtil::Lower(StringValue::Get(v));
    return s == "first" || s == "last";
}

inline bool ExprSafeForCseInline(const Expression &expr) {
    if (expr.IsVolatile() || expr.HasSubquery() || expr.HasParameter()) return false;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().depth == 0;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !ExprSafeForCseInline(child)) ok = false;
    });
    return ok;
}

// Conservative infallible-cast check used by ExprMayThrowForCse.
inline bool IsInfallibleCastForCse(const LogicalType &src, const LogicalType &dst) {
    if (src == dst || src.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    const LogicalTypeId s = src.id();
    const LogicalTypeId d = dst.id();
    // UHUGEINT -> BIT and BIT -> VARCHAR (used by md5_number_lower/upper macros) never throw.
    if (d == LogicalTypeId::BIT && s == LogicalTypeId::UHUGEINT) {
        return true;
    }
    if (d == LogicalTypeId::VARCHAR) {
        switch (s) {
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
        case LogicalTypeId::UHUGEINT:
        case LogicalTypeId::FLOAT:
        case LogicalTypeId::DOUBLE:
        case LogicalTypeId::DECIMAL:
        case LogicalTypeId::DATE:
        case LogicalTypeId::TIME:
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_SEC:
        case LogicalTypeId::TIMESTAMP_MS:
        case LogicalTypeId::TIMESTAMP_NS:
        case LogicalTypeId::TIMESTAMP_TZ:
        case LogicalTypeId::INTERVAL:
        case LogicalTypeId::UUID:
        case LogicalTypeId::BIT:
            return true;
        default:
            return false;
        }
    }
    if (d == LogicalTypeId::DOUBLE) {
        return s == LogicalTypeId::FLOAT || s == LogicalTypeId::TINYINT ||
               s == LogicalTypeId::SMALLINT || s == LogicalTypeId::INTEGER ||
               s == LogicalTypeId::BIGINT || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER ||
               s == LogicalTypeId::UBIGINT;
    }
    if (d == LogicalTypeId::HUGEINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::INTEGER || s == LogicalTypeId::BIGINT ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER || s == LogicalTypeId::UBIGINT;
    }
    if (d == LogicalTypeId::UHUGEINT) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER || s == LogicalTypeId::UBIGINT;
    }
    if (d == LogicalTypeId::BIGINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::INTEGER || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::INTEGER) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::SMALLINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::UTINYINT;
    }
    if (d == LogicalTypeId::UBIGINT) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::UINTEGER) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::USMALLINT) {
        return s == LogicalTypeId::UTINYINT;
    }
    return false;
}

// Strict fail-closed allowlist of audited genuinely infallible scalar functions for CSE hoisting.
inline bool IsInfallibleFuncForCse(const BoundFunctionExpression &fn) {
    const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
    if (lname == "md5" || lname == "md5_number" || lname == "md5_number_lower" ||
        lname == "md5_number_upper" || lname == "sha256" || lname == "string_split" ||
        lname == "str_split" || lname == "string_to_array" || lname == "split" ||
        lname == "lower" || lname == "upper" || lname == "trim" || lname == "ltrim" ||
        lname == "rtrim" || lname == "concat" || lname == "concat_ws" || lname == "||" ||
        lname == "replace" || lname == "reverse" || lname == "prefix" || lname == "suffix" ||
        lname == "contains" || lname == "strpos" || lname == "ascii" || lname == "unicode" ||
        lname == "strlen" || lname == "octet_length" || lname == "bit_length") {
        return true;
    }
    if (lname == "length" && fn.children.size() == 1u && fn.children[0]) {
        const LogicalTypeId arg_id = fn.children[0]->return_type.id();
        return arg_id == LogicalTypeId::VARCHAR || arg_id == LogicalTypeId::BLOB ||
               arg_id == LogicalTypeId::BIT;
    }
    return false;
}

// Strict fail-closed SQL runtime-exception detector for CSE hoisting & dead-slot elimination.
// Any unlisted BOUND_FUNCTION or unhandled ExpressionClass conservatively returns true.
inline bool ExprMayThrowForCse(const Expression &expr) {
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_CONSTANT:
        return false;
    case ExpressionClass::BOUND_OPERATOR: {
        const ExpressionType et = expr.GetExpressionType();
        if (et == ExpressionType::OPERATOR_TRY) {
            return false;
        }
        if (et != ExpressionType::OPERATOR_NOT && et != ExpressionType::OPERATOR_IS_NULL &&
            et != ExpressionType::OPERATOR_IS_NOT_NULL &&
            et != ExpressionType::OPERATOR_COALESCE && et != ExpressionType::OPERATOR_NULLIF &&
            et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) {
            return true;
        }
        if (expr.CanThrow()) {
            return true;
        }
        break;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &bc = expr.Cast<BoundCastExpression>();
        if (!bc.child) {
            return true;
        }
        if (!bc.try_cast && !IsInfallibleCastForCse(bc.child->return_type, bc.return_type)) {
            return true;
        }
        return ExprMayThrowForCse(*bc.child);
    }
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CASE:
    case ExpressionClass::BOUND_BETWEEN:
        if (expr.CanThrow()) {
            return true;
        }
        break;
    case ExpressionClass::BOUND_FUNCTION: {
        if (expr.CanThrow()) {
            return true;
        }
        if (!IsInfallibleFuncForCse(expr.Cast<BoundFunctionExpression>())) {
            return true;
        }
        break;
    }
    default:
        return true;
    }
    bool risky = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!risky && ExprMayThrowForCse(child)) {
            risky = true;
        }
    });
    return risky;
}

inline CseCandidateKind ClassifyCseInnerExpr(const Expression &expr) {
    if (!ExprSafeForCseInline(expr)) return kCseNone;

    // 1. CAST(md5_number(...) AS BIT) or CAST(uhugeint_ref AS BIT)
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST &&
        expr.return_type.id() == LogicalTypeId::BIT) {
        const BoundCastExpression &cb = expr.Cast<BoundCastExpression>();
        if (!cb.try_cast && cb.child && cb.child->return_type.id() == LogicalTypeId::UHUGEINT) {
            return kCseBitWrapper;
        }
        return kCseNone;
    }

    // 2. CAST(CAST(md5_number(...) AS BIT) AS VARCHAR) or CAST(CAST(uhugeint_ref AS BIT) AS VARCHAR)
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST &&
        expr.return_type.id() == LogicalTypeId::VARCHAR) {
        const BoundCastExpression &cv = expr.Cast<BoundCastExpression>();
        if (!cv.try_cast && cv.child &&
            cv.child->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
            cv.child->return_type.id() == LogicalTypeId::BIT) {
            const BoundCastExpression &cb = cv.child->Cast<BoundCastExpression>();
            if (!cb.try_cast && cb.child && cb.child->return_type.id() == LogicalTypeId::UHUGEINT) {
                return kCseBitWrapper;
            }
        }
        return kCseNone;
    }

    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return kCseNone;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);

    // 3. md5_number(x) -> UHUGEINT
    if (lname == "md5_number" && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::UHUGEINT &&
        (fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR ||
         fn.children[0]->return_type.id() == LogicalTypeId::BLOB)) {
        return kCseMd5NumberOnlyInBit;
    }

    // 4. create_sort_key(k0, mod0, ...) -> BIGINT/BLOB/... consumed by supported aggregates
    if (IsValidCreateSortKeyExpr(expr)) {
        return kCseCreateSortKey;
    }

    // 5. LIST(VARCHAR) producers fusable without materializing LIST
    if (fn.return_type.id() != LogicalTypeId::LIST) return kCseNone;
    if ((lname == "string_split" || lname == "str_split" || lname == "string_to_array" ||
         lname == "split") &&
        fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        return kCseStringSplitList;
    }
    if ((lname == "string_split_regex" || lname == "str_split_regex" ||
         lname == "regexp_split_to_array") &&
        (fn.children.size() == 2u || fn.children.size() == 3u) &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        return kCseRegexOrPathList;
    }
    if (lname == "regexp_extract_all" &&
        fn.children.size() >= 2u && fn.children.size() <= 4u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        return kCseRegexOrPathList;
    }
    if (lname == "parse_path" &&
        (fn.children.size() == 1u || fn.children.size() == 2u) &&
        fn.children[0] && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        return kCseRegexOrPathList;
    }
    return kCseNone;
}

inline bool IsFusableScalarConsumerOfList(const BoundFunctionExpression &parent_fn,
                                          CseCandidateKind kind) {
    const std::string lname = CanonicalizeDuckDbFuncName(parent_fn.function.name);
    // Extract / indexing: array_extract / list_extract / list_element(list, idx)
    if ((lname == "list_extract" || lname == "array_extract") &&
        parent_fn.children.size() == 2u && parent_fn.children[1] &&
        parent_fn.children[1]->return_type.IsIntegral() &&
        parent_fn.return_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    // Length: len / length / array_length / list_count(list[, 1])
    if ((lname == "length" || lname == "array_length" || lname == "list_count") &&
        (parent_fn.children.size() == 1u || parent_fn.children.size() == 2u) &&
        parent_fn.return_type.IsIntegral()) {
        return true;
    }
    // First / last: list_first(list), list_last(list), or DuckDB's list_aggr(list, 'first'|'last')
    if ((lname == "list_first" || lname == "list_last") && parent_fn.children.size() == 1u &&
        parent_fn.return_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    if ((lname == "list_aggr" || lname == "list_aggregate" || lname == "array_aggr" ||
         lname == "array_aggregate") &&
        parent_fn.children.size() == 2u && parent_fn.children[1] &&
        IsConstFirstOrLastStr(*parent_fn.children[1]) &&
        parent_fn.return_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    if (kind == kCseStringSplitList) {
        // Contains / has: list_contains / array_contains / list_has / array_has
        if ((lname == "list_contains" || lname == "array_contains" || lname == "list_has") &&
            parent_fn.children.size() == 2u && parent_fn.children[1] &&
            parent_fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            parent_fn.return_type.id() == LogicalTypeId::BOOLEAN) {
            return true;
        }
        // Position: list_position / array_position / list_indexof / array_indexof
        if ((lname == "list_position" || lname == "array_position" || lname == "list_indexof" ||
             lname == "array_indexof") &&
            parent_fn.children.size() == 2u && parent_fn.children[1] &&
            parent_fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            parent_fn.return_type.IsIntegral()) {
            return true;
        }
    }
    return false;
}

inline bool IsBindingRefToSlot(const Expression &e, idx_t tbl_idx, idx_t col_idx) {
    if (e.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
    const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
    return cr.depth == 0 && cr.binding.table_index == tbl_idx && cr.binding.column_index == col_idx;
}

struct SlotConsumerAnalysis {
    uint32_t total_refs;
    uint32_t unconditional_refs;
    uint32_t bit_cast_refs;
    bool all_fusable_list_consumers;
    bool all_create_sort_key_agg_consumers;
    bool any_unsafe_depth;
    SlotConsumerAnalysis()
        : total_refs(0u),
          unconditional_refs(0u),
          bit_cast_refs(0u),
          all_fusable_list_consumers(true),
          all_create_sort_key_agg_consumers(true),
          any_unsafe_depth(false) {}
};

inline void AnalyzeSlotConsumersInExpr(const Expression &expr, idx_t inner_tbl, idx_t slot_idx,
                                       CseCandidateKind kind, const Expression *parent,
                                       size_t child_pos, bool in_cond_branch,
                                       SlotConsumerAnalysis &out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.binding.table_index == inner_tbl && cr.binding.column_index == slot_idx) {
            if (cr.depth != 0) {
                out.any_unsafe_depth = true;
                return;
            }
            ++out.total_refs;
            if (!in_cond_branch) {
                ++out.unconditional_refs;
            }
            if (parent != nullptr && parent->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
                parent->return_type.id() == LogicalTypeId::BIT) {
                ++out.bit_cast_refs;
            }
            if (kind == kCseStringSplitList || kind == kCseRegexOrPathList) {
                bool fusable = false;
                if (child_pos == 0u && parent != nullptr &&
                    parent->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                    fusable = IsFusableScalarConsumerOfList(
                        parent->Cast<BoundFunctionExpression>(), kind);
                }
                if (!fusable) out.all_fusable_list_consumers = false;
            }
            if (kind == kCseCreateSortKey) {
                bool valid_agg_consumer = false;
                if (parent != nullptr &&
                    parent->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                    valid_agg_consumer = IsSupportedCreateSortKeyAggConsumer(
                        parent->Cast<BoundAggregateExpression>(), child_pos);
                }
                if (!valid_agg_consumer) out.all_create_sort_key_agg_consumers = false;
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_AGGREGATE) {
        const BoundAggregateExpression &ba = expr.Cast<BoundAggregateExpression>();
        const bool agg_child_cond = in_cond_branch || (ba.filter != nullptr);
        for (size_t i = 0u; i < ba.children.size(); ++i) {
            if (ba.children[i]) {
                AnalyzeSlotConsumersInExpr(*ba.children[i], inner_tbl, slot_idx, kind, &expr, i,
                                           agg_child_cond, out);
            }
        }
        if (ba.filter) {
            AnalyzeSlotConsumersInExpr(*ba.filter, inner_tbl, slot_idx, kind, &expr,
                                       ba.children.size(), in_cond_branch, out);
        }
        if (ba.order_bys) {
            for (size_t i = 0u; i < ba.order_bys->orders.size(); ++i) {
                if (ba.order_bys->orders[i].expression) {
                    AnalyzeSlotConsumersInExpr(*ba.order_bys->orders[i].expression, inner_tbl,
                                               slot_idx, kind, &expr,
                                               ba.children.size() + 1u + i, agg_child_cond, out);
                }
            }
        }
        return;
    }
    const bool child_cond =
        in_cond_branch || cls == ExpressionClass::BOUND_CASE ||
        cls == ExpressionClass::BOUND_CONJUNCTION ||
        (cls == ExpressionClass::BOUND_OPERATOR &&
         (expr.GetExpressionType() == ExpressionType::OPERATOR_COALESCE ||
          expr.GetExpressionType() == ExpressionType::OPERATOR_NULLIF ||
          expr.GetExpressionType() == ExpressionType::OPERATOR_TRY));
    size_t idx = 0u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        AnalyzeSlotConsumersInExpr(child, inner_tbl, slot_idx, kind, &expr, idx, child_cond, out);
        ++idx;
    });
}

template <typename Fn>
inline void VisitOperatorExpressionsConst(const LogicalOperator &op, Fn &&fn) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_FILTER: {
        for (size_t i = 0u; i < op.expressions.size(); ++i) {
            if (op.expressions[i]) fn(*op.expressions[i]);
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t i = 0u; i < agg.groups.size(); ++i) {
            if (agg.groups[i]) fn(*agg.groups[i]);
        }
        for (size_t i = 0u; i < agg.expressions.size(); ++i) {
            if (agg.expressions[i]) fn(*agg.expressions[i]);
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        for (size_t i = 0u; i < ord.orders.size(); ++i) {
            if (ord.orders[i].expression) fn(*ord.orders[i].expression);
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_TOP_N: {
        const LogicalTopN &tn = op.Cast<LogicalTopN>();
        for (size_t i = 0u; i < tn.orders.size(); ++i) {
            if (tn.orders[i].expression) fn(*tn.orders[i].expression);
        }
        break;
    }
    default:
        break;
    }
}

template <typename Fn>
inline void VisitOperatorExpressionsMut(LogicalOperator &op, Fn &&fn) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_FILTER: {
        for (size_t i = 0u; i < op.expressions.size(); ++i) {
            if (op.expressions[i]) fn(op.expressions[i]);
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t i = 0u; i < agg.groups.size(); ++i) {
            if (agg.groups[i]) fn(agg.groups[i]);
        }
        for (size_t i = 0u; i < agg.expressions.size(); ++i) {
            if (agg.expressions[i]) fn(agg.expressions[i]);
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        LogicalOrder &ord = op.Cast<LogicalOrder>();
        for (size_t i = 0u; i < ord.orders.size(); ++i) {
            if (ord.orders[i].expression) fn(ord.orders[i].expression);
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_TOP_N: {
        LogicalTopN &tn = op.Cast<LogicalTopN>();
        for (size_t i = 0u; i < tn.orders.size(); ++i) {
            if (tn.orders[i].expression) fn(tn.orders[i].expression);
        }
        break;
    }
    default:
        break;
    }
}

inline bool ParseRegexOptionsForCse(const std::string &opts,
                                     duckdb_re2::RE2::Options &re_opts_out) {
    for (size_t i = 0u; i < opts.size(); ++i) {
        switch (opts[i]) {
        case 'c':
            re_opts_out.set_case_sensitive(true);
            break;
        case 'i':
            re_opts_out.set_case_sensitive(false);
            break;
        case 'l':
            re_opts_out.set_literal(true);
            break;
        case 'm':
        case 'n':
        case 'p':
            re_opts_out.set_dot_nl(false);
            break;
        case 's':
            re_opts_out.set_dot_nl(true);
            break;
        case ' ':
        case '\t':
        case '\n':
            break;
        default:
            return false;
        }
    }
    return true;
}

// Validates that all config arguments children[1..N-1] of a kCseRegexOrPathList expression are
// compile-time constants AND valid/infallible (valid RE2 pattern, valid options, in-bounds group).
inline bool IsInfallibleRegexOrPathConfigForCse(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
    for (size_t i = 1u; i < fn.children.size(); ++i) {
        if (!fn.children[i] ||
            fn.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
    }
    if (lname == "parse_path") {
        if (fn.children.size() == 1u) return true;
        if (fn.children.size() != 2u) return false;
        const Value &sv = fn.children[1]->Cast<BoundConstantExpression>().value;
        return sv.IsNull() || sv.type().id() == LogicalTypeId::VARCHAR;
    }

    duckdb_re2::RE2::Options re_opts;
    re_opts.set_log_errors(false);
    const bool is_split_re = (lname == "string_split_regex" || lname == "str_split_regex" ||
                              lname == "regexp_split_to_array");
    const bool is_ext_all = (lname == "regexp_extract_all");
    if (!is_split_re && !is_ext_all) return false;

    if (is_split_re) {
        if (fn.children.size() != 2u && fn.children.size() != 3u) return false;
        if (fn.children.size() == 3u) {
            const Value &ov = fn.children[2]->Cast<BoundConstantExpression>().value;
            if (ov.IsNull() || ov.type().id() != LogicalTypeId::VARCHAR) return false;
            if (!ParseRegexOptionsForCse(StringValue::Get(ov), re_opts)) return false;
        }
        const Value &pv = fn.children[1]->Cast<BoundConstantExpression>().value;
        if (pv.IsNull()) return true;
        if (pv.type().id() != LogicalTypeId::VARCHAR) return false;
        const std::string pat = StringValue::Get(pv);
        duckdb_re2::RE2 re(duckdb_re2::StringPiece(pat.data(), pat.size()), re_opts);
        return re.ok() && re.NumberOfCapturingGroups() >= 0;
    }

    // regexp_extract_all(s, pattern[, group[, options]])
    if (fn.children.size() < 2u || fn.children.size() > 4u) return false;
    if (fn.children.size() == 4u) {
        const Value &ov = fn.children[3]->Cast<BoundConstantExpression>().value;
        if (ov.IsNull() || ov.type().id() != LogicalTypeId::VARCHAR) return false;
        if (!ParseRegexOptionsForCse(StringValue::Get(ov), re_opts)) return false;
    }
    bool has_grp = false;
    int64_t grp_val = 0LL;
    if (fn.children.size() >= 3u) {
        const Value &gv = fn.children[2]->Cast<BoundConstantExpression>().value;
        if (!gv.IsNull()) {
            if (!gv.type().IsIntegral()) return false;
            try {
                grp_val = gv.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            } catch (...) {
                return false;
            }
            if (grp_val < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
                grp_val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                return false;
            }
            has_grp = true;
        }
    }
    const Value &pv = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (pv.IsNull()) return true;
    if (pv.type().id() != LogicalTypeId::VARCHAR) return false;
    const std::string pat = StringValue::Get(pv);
    duckdb_re2::RE2 re(duckdb_re2::StringPiece(pat.data(), pat.size()), re_opts);
    const int ngroups = re.NumberOfCapturingGroups();
    if (!re.ok() || ngroups < 0) return false;
    if (has_grp && grp_val > static_cast<int64_t>(ngroups)) return false;
    return true;
}

inline bool CseInnerExprMayThrow(const Expression &expr, CseCandidateKind kind) {
    if (kind == kCseBitWrapper) {
        return ExprMayThrowForCse(expr);
    }
    if (kind == kCseCreateSortKey) {
        if (!IsValidCreateSortKeyExpr(expr)) {
            return true;
        }
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        for (size_t k = 0u; k < fn.children.size(); k += 2u) {
            if (!fn.children[k] || ExprMayThrowForCse(*fn.children[k])) {
                return true;
            }
        }
        return false;
    }
    bool child_may_throw = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!child_may_throw && ExprMayThrowForCse(child)) {
            child_may_throw = true;
        }
    });
    if (child_may_throw) {
        return true;
    }
    if (kind == kCseRegexOrPathList) {
        return !IsInfallibleRegexOrPathConfigForCse(expr);
    }
    return false;
}

struct CseChainHop {
    LogicalOperator *op;
    std::vector<ColumnBinding> in_live;
    std::vector<size_t> fwd_slots;

    explicit CseChainHop(LogicalOperator *op_in) : op(op_in) {}

    bool IsForwardSlot(size_t idx) const {
        for (size_t i = 0u; i < fwd_slots.size(); ++i) {
            if (fwd_slots[i] == idx) return true;
        }
        return false;
    }
};

inline bool IsBindingInList(const ColumnBinding &b, const std::vector<ColumnBinding> &list) {
    for (size_t i = 0u; i < list.size(); ++i) {
        if (list[i] == b) return true;
    }
    return false;
}

inline idx_t EnsureSlotInSingleProjectionMap(LogicalOperator *pt, idx_t cur_pos) {
    vector<idx_t> *pmap = nullptr;
    if (pt->type == LogicalOperatorType::LOGICAL_FILTER) {
        pmap = &pt->Cast<LogicalFilter>().projection_map;
    } else if (pt->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        pmap = &pt->Cast<LogicalOrder>().projection_map;
    }
    if (pmap == nullptr || pmap->empty()) {
        return cur_pos;
    }
    for (size_t k = 0u; k < pmap->size(); ++k) {
        if ((*pmap)[k] == cur_pos) {
            return static_cast<idx_t>(k);
        }
    }
    pmap->push_back(cur_pos);
    return static_cast<idx_t>(pmap->size() - 1u);
}

inline ColumnBinding ThreadLeafRefAlongChain(LogicalProjection &inner, size_t inner_skip_slot,
                                             const BoundColumnRefExpression &leaf_ref,
                                             std::vector<CseChainHop> &chain,
                                             size_t target_hop_idx) {
    idx_t cur_tbl = inner.table_index;
    idx_t cur_col = 0;
    idx_t cur_pos = 0;
    bool found_in_inner = false;
    for (size_t j = 0u; j < inner.expressions.size(); ++j) {
        if (j == inner_skip_slot || !inner.expressions[j]) continue;
        if (inner.expressions[j]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &jr =
                inner.expressions[j]->Cast<BoundColumnRefExpression>();
            if (jr.depth == 0 && jr.binding == leaf_ref.binding &&
                jr.return_type == leaf_ref.return_type) {
                cur_col = static_cast<idx_t>(j);
                cur_pos = static_cast<idx_t>(j);
                found_in_inner = true;
                break;
            }
        }
    }
    if (!found_in_inner) {
        cur_col = static_cast<idx_t>(inner.expressions.size());
        cur_pos = cur_col;
        inner.expressions.push_back(leaf_ref.Copy());
    }

    for (size_t step = 0u; step < target_hop_idx; ++step) {
        LogicalOperator *hop = chain[step].op;
        if (hop->type == LogicalOperatorType::LOGICAL_FILTER ||
            hop->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            cur_pos = EnsureSlotInSingleProjectionMap(hop, cur_pos);
        } else if (hop->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            LogicalProjection &mp = hop->Cast<LogicalProjection>();
            const ColumnBinding want(cur_tbl, cur_col);
            bool found_in_mp = false;
            for (size_t j = 0u; j < mp.expressions.size(); ++j) {
                if (chain[step].IsForwardSlot(j) || !mp.expressions[j]) continue;
                if (mp.expressions[j]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                    const BoundColumnRefExpression &jr =
                        mp.expressions[j]->Cast<BoundColumnRefExpression>();
                    if (jr.depth == 0 && jr.binding == want &&
                        jr.return_type == leaf_ref.return_type) {
                        cur_tbl = mp.table_index;
                        cur_col = static_cast<idx_t>(j);
                        cur_pos = static_cast<idx_t>(j);
                        found_in_mp = true;
                        break;
                    }
                }
            }
            if (!found_in_mp) {
                const idx_t new_idx = static_cast<idx_t>(mp.expressions.size());
                mp.expressions.push_back(
                    make_uniq<BoundColumnRefExpression>(leaf_ref.return_type, want));
                cur_tbl = mp.table_index;
                cur_col = new_idx;
                cur_pos = new_idx;
            }
        }
    }
    return ColumnBinding(cur_tbl, cur_col);
}

inline void RewriteLeafRefsForHop(unique_ptr<Expression> &expr_ptr, LogicalProjection &inner,
                                  size_t inner_skip_slot, std::vector<CseChainHop> &chain,
                                  size_t target_hop_idx) {
    if (!expr_ptr) return;
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        const ColumnBinding exported =
            ThreadLeafRefAlongChain(inner, inner_skip_slot, cr, chain, target_hop_idx);
        unique_ptr<Expression> mapped =
            make_uniq<BoundColumnRefExpression>(cr.return_type, exported);
        mapped->alias = cr.alias;
        expr_ptr = std::move(mapped);
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        RewriteLeafRefsForHop(child, inner, inner_skip_slot, chain, target_hop_idx);
    });
}

inline bool ExprContainsAnyBinding(const Expression &expr,
                                   const std::vector<ColumnBinding> &targets,
                                   bool only_inside_bit_cast, bool in_bit_cast) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0 && IsBindingInList(cr.binding, targets)) {
            return !only_inside_bit_cast || in_bit_cast;
        }
        return false;
    }
    const bool child_in_bit =
        (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST &&
         expr.return_type.id() == LogicalTypeId::BIT);
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found &&
            ExprContainsAnyBinding(child, targets, only_inside_bit_cast, child_in_bit)) {
            found = true;
        }
    });
    return found;
}

inline void ReplaceBindingsInExpr(unique_ptr<Expression> &expr_ptr,
                                  const std::vector<ColumnBinding> &targets,
                                  const Expression &replacement, bool only_inside_bit_cast,
                                  bool in_bit_cast, bool preserve_alias) {
    if (!expr_ptr) return;
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth == 0 && IsBindingInList(cr.binding, targets)) {
            if (!only_inside_bit_cast || in_bit_cast) {
                const std::string saved_alias = expr_ptr->alias;
                expr_ptr = replacement.Copy();
                if (preserve_alias && !saved_alias.empty()) {
                    expr_ptr->alias = saved_alias;
                }
            }
            return;
        }
    }
    const bool child_in_bit =
        (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
         expr_ptr->return_type.id() == LogicalTypeId::BIT);
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        ReplaceBindingsInExpr(child, targets, replacement, only_inside_bit_cast, child_in_bit,
                              false);
    });
}

inline bool IsSafePassThroughOp(const LogicalOperator &op) {
    if (op.children.size() != 1u || !op.children[0]) return false;
    return op.type == LogicalOperatorType::LOGICAL_FILTER ||
           op.type == LogicalOperatorType::LOGICAL_ORDER_BY ||
           op.type == LogicalOperatorType::LOGICAL_TOP_N ||
           op.type == LogicalOperatorType::LOGICAL_LIMIT;
}

inline void InlineGpuCseHoistedExprsImpl(unique_ptr<LogicalOperator> &op,
                                         std::vector<LogicalOperator *> &ancestors, int depth,
                                         uint32_t *inlined_count_out) {
    if (!op || depth > 128) return;
    ancestors.push_back(op.get());
    for (size_t c = 0u; c < op->children.size(); ++c) {
        InlineGpuCseHoistedExprsImpl(op->children[c], ancestors, depth + 1, inlined_count_out);
    }
    ancestors.pop_back();

    if (op->type != LogicalOperatorType::LOGICAL_PROJECTION || ancestors.empty()) {
        return;
    }

    LogicalProjection &inner = op->Cast<LogicalProjection>();
    const size_t orig_slots = inner.expressions.size();
    for (size_t s = 0u; s < orig_slots; ++s) {
        if (!inner.expressions[s]) continue;
        const CseCandidateKind kind = ClassifyCseInnerExpr(*inner.expressions[s]);
        if (kind == kCseNone) continue;

        std::vector<CseChainHop> chain;
        std::vector<ColumnBinding> live;
        live.push_back(ColumnBinding(inner.table_index, static_cast<idx_t>(s)));
        SlotConsumerAnalysis analysis;
        bool found_closing_barrier = false;
        bool crossed_row_reducing = false;
        LogicalOperator *prev = op.get();

        for (size_t ai = ancestors.size(); ai > 0u; --ai) {
            LogicalOperator *hop = ancestors[ai - 1u];
            if (!hop || hop->children.size() != 1u || hop->children[0].get() != prev) {
                break;
            }
            if (hop->type == LogicalOperatorType::LOGICAL_PROJECTION) {
                LogicalProjection &proj = hop->Cast<LogicalProjection>();
                CseChainHop entry(hop);
                entry.in_live = live;
                std::vector<ColumnBinding> next_live;
                for (size_t j = 0u; j < proj.expressions.size(); ++j) {
                    if (!proj.expressions[j]) continue;
                    bool is_fwd = false;
                    if (proj.expressions[j]->GetExpressionClass() ==
                        ExpressionClass::BOUND_COLUMN_REF) {
                        const BoundColumnRefExpression &cr =
                            proj.expressions[j]->Cast<BoundColumnRefExpression>();
                        if (cr.depth == 0 && IsBindingInList(cr.binding, live)) {
                            entry.fwd_slots.push_back(j);
                            next_live.push_back(
                                ColumnBinding(proj.table_index, static_cast<idx_t>(j)));
                            is_fwd = true;
                        }
                    }
                    if (!is_fwd) {
                        for (size_t bi = 0u; bi < live.size(); ++bi) {
                            AnalyzeSlotConsumersInExpr(*proj.expressions[j], live[bi].table_index,
                                                       live[bi].column_index, kind, nullptr, 0u,
                                                       false, analysis);
                        }
                    }
                }
                chain.push_back(entry);
                if (next_live.empty()) {
                    found_closing_barrier = true;
                    break;
                }
                live.swap(next_live);
                prev = hop;
            } else if (hop->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
                CseChainHop entry(hop);
                entry.in_live = live;
                VisitOperatorExpressionsConst(*hop, [&](const Expression &e) {
                    for (size_t bi = 0u; bi < live.size(); ++bi) {
                        AnalyzeSlotConsumersInExpr(e, live[bi].table_index, live[bi].column_index,
                                                   kind, nullptr, 0u, false, analysis);
                    }
                });
                chain.push_back(entry);
                found_closing_barrier = true;
                break;
            } else if (IsSafePassThroughOp(*hop)) {
                if (hop->type == LogicalOperatorType::LOGICAL_FILTER ||
                    hop->type == LogicalOperatorType::LOGICAL_LIMIT ||
                    hop->type == LogicalOperatorType::LOGICAL_TOP_N) {
                    crossed_row_reducing = true;
                }
                CseChainHop entry(hop);
                entry.in_live = live;
                VisitOperatorExpressionsConst(*hop, [&](const Expression &e) {
                    for (size_t bi = 0u; bi < live.size(); ++bi) {
                        AnalyzeSlotConsumersInExpr(e, live[bi].table_index, live[bi].column_index,
                                                   kind, nullptr, 0u, false, analysis);
                    }
                });
                chain.push_back(entry);
                if (hop->type == LogicalOperatorType::LOGICAL_FILTER ||
                    hop->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
                    const vector<ColumnBinding> out_bindings = hop->GetColumnBindings();
                    std::vector<ColumnBinding> remaining;
                    for (size_t bi = 0u; bi < live.size(); ++bi) {
                        for (size_t oi = 0u; oi < out_bindings.size(); ++oi) {
                            if (out_bindings[oi] == live[bi]) {
                                remaining.push_back(live[bi]);
                                break;
                            }
                        }
                    }
                    live.swap(remaining);
                    if (live.empty()) {
                        found_closing_barrier = true;
                        break;
                    }
                }
                prev = hop;
            } else {
                break;
            }
        }

        if (!found_closing_barrier || analysis.any_unsafe_depth) continue;
        const bool inner_may_throw = CseInnerExprMayThrow(*inner.expressions[s], kind);
        if (crossed_row_reducing && inner_may_throw) {
            continue;
        }

        bool do_inline = false;
        bool only_in_bit = false;
        bool replace_slot_with_zero = false;
        if (kind == kCseBitWrapper) {
            if (analysis.total_refs > 0u || !inner_may_throw) {
                do_inline = true;
                replace_slot_with_zero = true;
            }
        } else if (kind == kCseMd5NumberOnlyInBit) {
            if (analysis.bit_cast_refs > 0u) {
                do_inline = true;
                only_in_bit = true;
                replace_slot_with_zero = (analysis.bit_cast_refs == analysis.total_refs);
            }
        } else if (kind == kCseCreateSortKey) {
            if ((analysis.total_refs > 0u || !inner_may_throw) &&
                analysis.all_create_sort_key_agg_consumers) {
                do_inline = true;
                replace_slot_with_zero = true;
            }
        } else {
            if (analysis.total_refs > 0u && analysis.all_fusable_list_consumers) {
                do_inline = true;
                replace_slot_with_zero = true;
            }
        }
        if (!do_inline) continue;
        if (replace_slot_with_zero && inner_may_throw && analysis.unconditional_refs == 0u) {
            continue;
        }

        const LogicalType orig_slot_type = inner.expressions[s]->return_type;
        unique_ptr<Expression> orig_expr_copy = inner.expressions[s]->Copy();
        bool any_hop_rewritten = false;
        for (size_t hi = 0u; hi < chain.size(); ++hi) {
            LogicalOperator *hop = chain[hi].op;
            bool hop_needs_rewrite = false;
            if (hop->type == LogicalOperatorType::LOGICAL_PROJECTION) {
                const LogicalProjection &proj = hop->Cast<LogicalProjection>();
                for (size_t j = 0u; j < proj.expressions.size(); ++j) {
                    if (chain[hi].IsForwardSlot(j) || !proj.expressions[j]) continue;
                    if (ExprContainsAnyBinding(*proj.expressions[j], chain[hi].in_live, only_in_bit,
                                               false)) {
                        hop_needs_rewrite = true;
                        break;
                    }
                }
            } else {
                VisitOperatorExpressionsConst(*hop, [&](const Expression &e) {
                    if (!hop_needs_rewrite &&
                        ExprContainsAnyBinding(e, chain[hi].in_live, only_in_bit, false)) {
                        hop_needs_rewrite = true;
                    }
                });
            }
            if (!hop_needs_rewrite) continue;
            any_hop_rewritten = true;

            unique_ptr<Expression> hop_repl = orig_expr_copy->Copy();
            RewriteLeafRefsForHop(hop_repl, inner, s, chain, hi);
            const bool is_closing = (hi + 1u == chain.size());
            if (hop->type == LogicalOperatorType::LOGICAL_PROJECTION) {
                LogicalProjection &proj = hop->Cast<LogicalProjection>();
                for (size_t j = 0u; j < proj.expressions.size(); ++j) {
                    if (chain[hi].IsForwardSlot(j) || !proj.expressions[j]) continue;
                    ReplaceBindingsInExpr(proj.expressions[j], chain[hi].in_live, *hop_repl,
                                          only_in_bit, false, is_closing);
                }
            } else {
                VisitOperatorExpressionsMut(*hop, [&](unique_ptr<Expression> &e) {
                    ReplaceBindingsInExpr(e, chain[hi].in_live, *hop_repl, only_in_bit, false,
                                          is_closing);
                });
            }
        }

        if (replace_slot_with_zero) {
            inner.expressions[s] = MakeCseDeadSlotReplacement(kind, orig_slot_type);
            for (size_t hi = 0u; hi < chain.size(); ++hi) {
                if (chain[hi].op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
                    LogicalProjection &proj = chain[hi].op->Cast<LogicalProjection>();
                    for (size_t fi = 0u; fi < chain[hi].fwd_slots.size(); ++fi) {
                        proj.expressions[chain[hi].fwd_slots[fi]] =
                            MakeCseDeadSlotReplacement(kind, orig_slot_type);
                    }
                }
            }
        }

        inner.types.clear();
        inner.ResolveOperatorTypes();
        for (size_t hi = 0u; hi < chain.size(); ++hi) {
            chain[hi].op->types.clear();
            chain[hi].op->ResolveOperatorTypes();
        }
        if ((any_hop_rewritten || replace_slot_with_zero) && inlined_count_out != nullptr) {
            ++(*inlined_count_out);
        }
    }
}

inline void InlineGpuCseHoistedExprs(unique_ptr<LogicalOperator> &op, int depth,
                                     uint32_t *inlined_count_out = nullptr) {
    std::vector<LogicalOperator *> ancestors;
    InlineGpuCseHoistedExprsImpl(op, ancestors, depth, inlined_count_out);
}

} // namespace gpu_cse_detail
} // namespace tenzza
} // namespace duckdb
