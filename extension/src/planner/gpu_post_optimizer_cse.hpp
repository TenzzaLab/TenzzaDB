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
// Strict -std=c++11 compliant.
#pragma once

#include "planner/func_alias_canonical.hpp"

#include "duckdb/common/string_util.hpp"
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

#include <cstdint>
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
    kCseRegexOrPathList = 4u      // regexp_extract_all / string_split_regex / regexp_split_to_array / parse_path
};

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

    // 4. LIST(VARCHAR) producers fusable without materializing LIST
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
    uint32_t bit_cast_refs;
    bool all_fusable_list_consumers;
    bool any_unsafe_depth;
    SlotConsumerAnalysis()
        : total_refs(0u),
          bit_cast_refs(0u),
          all_fusable_list_consumers(true),
          any_unsafe_depth(false) {}
};

inline void AnalyzeSlotConsumersInExpr(const Expression &expr, idx_t inner_tbl, idx_t slot_idx,
                                       CseCandidateKind kind, const Expression *parent,
                                       size_t child_pos, SlotConsumerAnalysis &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.binding.table_index == inner_tbl && cr.binding.column_index == slot_idx) {
            if (cr.depth != 0) {
                out.any_unsafe_depth = true;
                return;
            }
            ++out.total_refs;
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
        }
        return;
    }
    size_t idx = 0u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        AnalyzeSlotConsumersInExpr(child, inner_tbl, slot_idx, kind, &expr, idx, out);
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

inline void EnsureSlotInProjectionMaps(std::vector<LogicalOperator *> &pass_throughs,
                                       idx_t inner_slot_idx) {
    idx_t cur_pos = inner_slot_idx;
    for (size_t i = pass_throughs.size(); i > 0u; --i) {
        LogicalOperator *pt = pass_throughs[i - 1u];
        vector<idx_t> *pmap = nullptr;
        if (pt->type == LogicalOperatorType::LOGICAL_FILTER) {
            pmap = &pt->Cast<LogicalFilter>().projection_map;
        } else if (pt->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            pmap = &pt->Cast<LogicalOrder>().projection_map;
        }
        if (pmap != nullptr && !pmap->empty()) {
            bool found = false;
            for (size_t k = 0u; k < pmap->size(); ++k) {
                if ((*pmap)[k] == cur_pos) {
                    cur_pos = static_cast<idx_t>(k);
                    found = true;
                    break;
                }
            }
            if (!found) {
                pmap->push_back(cur_pos);
                cur_pos = static_cast<idx_t>(pmap->size() - 1u);
            }
        }
    }
}

inline idx_t ExportLeafRefFromInnerProj(LogicalProjection &inner, size_t skip_slot,
                                        const BoundColumnRefExpression &leaf_ref,
                                        std::vector<LogicalOperator *> &pass_throughs) {
    for (size_t j = 0u; j < inner.expressions.size(); ++j) {
        if (j == skip_slot || !inner.expressions[j]) continue;
        if (inner.expressions[j]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &jr =
                inner.expressions[j]->Cast<BoundColumnRefExpression>();
            if (jr.depth == 0 && jr.binding == leaf_ref.binding &&
                jr.return_type == leaf_ref.return_type) {
                EnsureSlotInProjectionMaps(pass_throughs, static_cast<idx_t>(j));
                return static_cast<idx_t>(j);
            }
        }
    }
    const idx_t new_idx = static_cast<idx_t>(inner.expressions.size());
    inner.expressions.push_back(leaf_ref.Copy());
    EnsureSlotInProjectionMaps(pass_throughs, new_idx);
    return new_idx;
}

inline void RewriteLeafRefsToInnerExports(unique_ptr<Expression> &expr_ptr,
                                          LogicalProjection &inner, size_t skip_slot,
                                          std::vector<LogicalOperator *> &pass_throughs) {
    if (!expr_ptr) return;
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        const idx_t exported_idx = ExportLeafRefFromInnerProj(inner, skip_slot, cr, pass_throughs);
        unique_ptr<Expression> mapped = make_uniq<BoundColumnRefExpression>(
            cr.return_type, ColumnBinding(inner.table_index, exported_idx));
        mapped->alias = cr.alias;
        expr_ptr = std::move(mapped);
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        RewriteLeafRefsToInnerExports(child, inner, skip_slot, pass_throughs);
    });
}

inline void ReplaceBindingInExpr(unique_ptr<Expression> &expr_ptr, idx_t inner_tbl, idx_t slot_idx,
                                 const Expression &replacement, bool only_inside_bit_cast,
                                 bool in_bit_cast, bool preserve_alias) {
    if (!expr_ptr) return;
    if (IsBindingRefToSlot(*expr_ptr, inner_tbl, slot_idx)) {
        if (!only_inside_bit_cast || in_bit_cast) {
            const std::string saved_alias = expr_ptr->alias;
            expr_ptr = replacement.Copy();
            if (preserve_alias && !saved_alias.empty()) {
                expr_ptr->alias = saved_alias;
            }
        }
        return;
    }
    const bool child_in_bit =
        (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
         expr_ptr->return_type.id() == LogicalTypeId::BIT);
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        ReplaceBindingInExpr(child, inner_tbl, slot_idx, replacement, only_inside_bit_cast,
                             child_in_bit, false);
    });
}

inline bool IsSafePassThroughOp(const LogicalOperator &op) {
    if (op.children.size() != 1u || !op.children[0]) return false;
    return op.type == LogicalOperatorType::LOGICAL_FILTER ||
           op.type == LogicalOperatorType::LOGICAL_ORDER_BY ||
           op.type == LogicalOperatorType::LOGICAL_TOP_N ||
           op.type == LogicalOperatorType::LOGICAL_LIMIT;
}

inline void InlineGpuCseHoistedExprs(unique_ptr<LogicalOperator> &op, int depth) {
    if (!op || depth > 128) return;
    for (size_t c = 0u; c < op->children.size(); ++c) {
        InlineGpuCseHoistedExprs(op->children[c], depth + 1);
    }

    // Trigger ONLY at binding barriers (PROJECTION or AGGREGATE) so NO ancestor above `op` can
    // reference `inner.table_index`. All consumers of `inner` live in {op} U pass_throughs.
    if (op->type != LogicalOperatorType::LOGICAL_PROJECTION &&
        op->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return;
    }
    if (op->children.size() != 1u || !op->children[0]) return;

    std::vector<LogicalOperator *> pass_throughs;
    LogicalOperator *cur = op->children[0].get();
    while (cur != nullptr && IsSafePassThroughOp(*cur)) {
        pass_throughs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->type != LogicalOperatorType::LOGICAL_PROJECTION) return;

    LogicalProjection &inner = cur->Cast<LogicalProjection>();
    bool changed = false;
    const size_t orig_slots = inner.expressions.size();
    for (size_t s = 0u; s < orig_slots; ++s) {
        if (!inner.expressions[s]) continue;
        const CseCandidateKind kind = ClassifyCseInnerExpr(*inner.expressions[s]);
        if (kind == kCseNone) continue;

        SlotConsumerAnalysis analysis;
        VisitOperatorExpressionsConst(*op, [&](const Expression &e) {
            AnalyzeSlotConsumersInExpr(e, inner.table_index, static_cast<idx_t>(s), kind, nullptr,
                                       0u, analysis);
        });
        for (size_t p = 0u; p < pass_throughs.size(); ++p) {
            VisitOperatorExpressionsConst(*pass_throughs[p], [&](const Expression &e) {
                AnalyzeSlotConsumersInExpr(e, inner.table_index, static_cast<idx_t>(s), kind,
                                           nullptr, 0u, analysis);
            });
        }
        if (analysis.any_unsafe_depth) continue;

        bool do_inline = false;
        bool only_in_bit = false;
        bool replace_slot_with_zero = false;
        if (kind == kCseBitWrapper) {
            do_inline = true;
            replace_slot_with_zero = true;
        } else if (kind == kCseMd5NumberOnlyInBit) {
            if (analysis.bit_cast_refs > 0u) {
                do_inline = true;
                only_in_bit = true;
                replace_slot_with_zero = (analysis.bit_cast_refs == analysis.total_refs);
            }
        } else {
            // LIST(VARCHAR) producer: inline iff >= 1 consumer and ALL consumers are fusable.
            if (analysis.total_refs > 0u && analysis.all_fusable_list_consumers) {
                do_inline = true;
                replace_slot_with_zero = true;
            }
        }
        if (!do_inline) continue;

        unique_ptr<Expression> replacement = inner.expressions[s]->Copy();
        RewriteLeafRefsToInnerExports(replacement, inner, s, pass_throughs);

        VisitOperatorExpressionsMut(*op, [&](unique_ptr<Expression> &e) {
            ReplaceBindingInExpr(e, inner.table_index, static_cast<idx_t>(s), *replacement,
                                 only_in_bit, false, true);
        });
        for (size_t p = 0u; p < pass_throughs.size(); ++p) {
            VisitOperatorExpressionsMut(*pass_throughs[p], [&](unique_ptr<Expression> &e) {
                ReplaceBindingInExpr(e, inner.table_index, static_cast<idx_t>(s), *replacement,
                                     only_in_bit, false, false);
            });
        }
        if (replace_slot_with_zero) {
            inner.expressions[s] = make_uniq<BoundConstantExpression>(Value::INTEGER(0));
        }
        changed = true;
    }

    if (changed) {
        inner.types.clear();
        inner.ResolveOperatorTypes();
        for (size_t p = pass_throughs.size(); p > 0u; --p) {
            pass_throughs[p - 1u]->types.clear();
            pass_throughs[p - 1u]->ResolveOperatorTypes();
        }
        op->types.clear();
        op->ResolveOperatorTypes();
    }
}

} // namespace gpu_cse_detail
} // namespace tenzza
} // namespace duckdb
