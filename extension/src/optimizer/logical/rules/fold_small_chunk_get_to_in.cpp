// SPDX-License-Identifier: Apache-2.0
// Logical Rule 4: FoldSmallChunkGetToIn
// Folds small LOGICAL_CHUNK_GET (<= 64 rows) MARK/SEMI/ANTI equi-joins into
// direct COMPARE_IN / COMPARE_NOT_IN filter or projection expressions,
// preserving exact SQL 3-valued NULL semantics. Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const idx_t kMaxSmallChunkGetInRows = 64u;
static const size_t kMaxSmallInVarcharBytes = 64u;

uint64_t PackBindingIn(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

bool ExprHasUnsafeRefIn(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().depth != 0;
    }
    bool bad = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!bad && ExprHasUnsafeRefIn(child)) {
            bad = true;
        }
    });
    return bad;
}

bool OperatorHasUnsafeRefsIn(LogicalOperator &op) {
    bool bad = false;
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (!bad && expr_ptr != nullptr && *expr_ptr && ExprHasUnsafeRefIn(**expr_ptr)) {
            bad = true;
        }
    });
    return bad;
}

bool ExprReferencesBindingIn(const Expression &expr, const ColumnBinding &target) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().binding == target;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprReferencesBindingIn(child, target)) {
            found = true;
        }
    });
    return found;
}

bool IsEligibleSmallInValueType(const LogicalType &t) {
    if (!t.IsValid()) {
        return false;
    }
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIME:
        return true;
    case LogicalTypeId::DECIMAL:
        return t.InternalType() != PhysicalType::INT128;
    case LogicalTypeId::VARCHAR:
        return StringType::GetCollation(t).empty();
    default:
        return false;
    }
}

bool ExprAllBindingsInSet(const Expression &expr, const std::unordered_set<uint64_t> &allowed) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        return cr.depth == 0 && allowed.find(PackBindingIn(cr.binding)) != allowed.end();
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !ExprAllBindingsInSet(child, allowed)) {
            ok = false;
        }
    });
    return ok;
}

uint32_t CountBindingRefsIn(const Expression &expr, const ColumnBinding &target) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        return (cr.depth == 0 && cr.binding == target) ? 1u : 0u;
    }
    uint32_t cnt = 0u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        cnt += CountBindingRefsIn(child, target);
    });
    return cnt;
}

void ReplaceBindingWithExprCopyIn(unique_ptr<Expression> &expr_ptr,
                                  const ColumnBinding &target,
                                  const Expression &replacement) {
    if (!expr_ptr) {
        return;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth == 0 && cr.binding == target) {
            const string saved_alias = expr_ptr->alias;
            expr_ptr = replacement.Copy();
            if (!saved_alias.empty()) {
                expr_ptr->alias = saved_alias;
            }
            return;
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        ReplaceBindingWithExprCopyIn(child, target, replacement);
    });
}

struct ExtractedSmallChunkIn {
    JoinType join_type;
    idx_t mark_index;
    unique_ptr<Expression> lhs_expr;
    std::vector<Value> non_null_values;
    bool has_null;
    bool lhs_is_simple;

    ExtractedSmallChunkIn()
        : join_type(JoinType::INVALID), mark_index(0), has_null(false), lhs_is_simple(false) {}
};

bool TryExtractSmallChunkGetJoin(LogicalComparisonJoin &join, ExtractedSmallChunkIn &out) {
    out = ExtractedSmallChunkIn();
    if (join.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        join.children.size() != 2u || !join.children[0] || !join.children[1]) {
        return false;
    }
    if (join.join_type != JoinType::MARK && join.join_type != JoinType::SEMI &&
        join.join_type != JoinType::ANTI) {
        return false;
    }
    if (join.conditions.size() != 1u ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        !join.conditions[0].left || !join.conditions[0].right ||
        join.predicate != nullptr || !join.duplicate_eliminated_columns.empty() ||
        join.delim_flipped || !join.mark_types.empty() || OperatorHasUnsafeRefsIn(join)) {
        return false;
    }

    const LogicalColumnDataGet *chunk_ptr = nullptr;
    const LogicalProjection *rproj_ptr = nullptr;
    idx_t rhs_table_idx = 0;
    if (join.children[1]->type == LogicalOperatorType::LOGICAL_CHUNK_GET) {
        chunk_ptr = &join.children[1]->Cast<LogicalColumnDataGet>();
        rhs_table_idx = chunk_ptr->table_index;
    } else if (join.children[1]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               join.children[1]->children.size() == 1u && join.children[1]->children[0] &&
               join.children[1]->children[0]->type == LogicalOperatorType::LOGICAL_CHUNK_GET) {
        rproj_ptr = &join.children[1]->Cast<LogicalProjection>();
        chunk_ptr = &rproj_ptr->children[0]->Cast<LogicalColumnDataGet>();
        rhs_table_idx = rproj_ptr->table_index;
    } else {
        return false;
    }
    if (!chunk_ptr || !chunk_ptr->collection || chunk_ptr->collection->Count() == 0u ||
        chunk_ptr->collection->Count() > kMaxSmallChunkGetInRows) {
        return false;
    }

    const Expression *lhs_ptr = nullptr;
    idx_t rhs_col_idx = 0;
    const JoinCondition &cond = join.conditions[0];
    if (cond.right->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
        cond.right->Cast<BoundColumnRefExpression>().depth == 0 &&
        cond.right->Cast<BoundColumnRefExpression>().binding.table_index == rhs_table_idx) {
        rhs_col_idx = cond.right->Cast<BoundColumnRefExpression>().binding.column_index;
        lhs_ptr = cond.left.get();
    } else if (cond.left->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
               cond.left->Cast<BoundColumnRefExpression>().depth == 0 &&
               cond.left->Cast<BoundColumnRefExpression>().binding.table_index == rhs_table_idx) {
        rhs_col_idx = cond.left->Cast<BoundColumnRefExpression>().binding.column_index;
        lhs_ptr = cond.right.get();
    } else {
        return false;
    }

    if (!lhs_ptr || lhs_ptr->IsVolatile() || lhs_ptr->HasSubquery() ||
        ExprHasUnsafeRefIn(*lhs_ptr)) {
        return false;
    }

    bool use_const_proj = false;
    Value proj_const_val;
    idx_t chunk_col_idx = rhs_col_idx;
    LogicalType rhs_type = LogicalType::INVALID;
    if (rproj_ptr != nullptr) {
        if (rhs_col_idx >= rproj_ptr->expressions.size() || !rproj_ptr->expressions[rhs_col_idx]) {
            return false;
        }
        const Expression &pe = *rproj_ptr->expressions[rhs_col_idx];
        if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &pcr = pe.Cast<BoundColumnRefExpression>();
            if (pcr.depth != 0 || pcr.binding.table_index != chunk_ptr->table_index ||
                pcr.binding.column_index >= chunk_ptr->chunk_types.size() ||
                pcr.binding.column_index >= chunk_ptr->collection->ColumnCount() ||
                pcr.return_type != chunk_ptr->chunk_types[pcr.binding.column_index]) {
                return false;
            }
            chunk_col_idx = pcr.binding.column_index;
            rhs_type = chunk_ptr->chunk_types[chunk_col_idx];
        } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            use_const_proj = true;
            proj_const_val = pe.Cast<BoundConstantExpression>().value;
            rhs_type = pe.return_type;
        } else {
            return false;
        }
    } else {
        if (rhs_col_idx >= chunk_ptr->chunk_types.size() ||
            rhs_col_idx >= chunk_ptr->collection->ColumnCount()) {
            return false;
        }
        rhs_type = chunk_ptr->chunk_types[rhs_col_idx];
    }

    if (!IsEligibleSmallInValueType(rhs_type) || lhs_ptr->return_type != rhs_type) {
        return false;
    }

    join.children[0]->ResolveOperatorTypes();
    const vector<ColumnBinding> lhs_bindings = join.children[0]->GetColumnBindings();
    std::unordered_set<uint64_t> lhs_bset;
    lhs_bset.reserve(lhs_bindings.size());
    for (size_t i = 0u; i < lhs_bindings.size(); ++i) {
        lhs_bset.insert(PackBindingIn(lhs_bindings[i]));
    }
    if (!ExprAllBindingsInSet(*lhs_ptr, lhs_bset)) {
        return false;
    }

    auto push_val = [&](const Value &v) -> bool {
        if (v.IsNull()) {
            out.has_null = true;
            return true;
        }
        if (v.type() != rhs_type) {
            return false;
        }
        if (rhs_type.id() == LogicalTypeId::VARCHAR &&
            StringValue::Get(v).size() > kMaxSmallInVarcharBytes) {
            return false;
        }
        for (size_t k = 0u; k < out.non_null_values.size(); ++k) {
            if (Value::NotDistinctFrom(out.non_null_values[k], v)) {
                return true;
            }
        }
        out.non_null_values.push_back(v);
        return true;
    };

    if (use_const_proj) {
        if (!push_val(proj_const_val)) {
            return false;
        }
    } else {
        auto rows = chunk_ptr->collection->GetRows();
        if (rows.size() != chunk_ptr->collection->Count()) {
            return false;
        }
        out.non_null_values.reserve(static_cast<size_t>(rows.size()));
        for (idx_t r = 0; r < rows.size(); ++r) {
            if (!push_val(rows.GetValue(chunk_col_idx, r))) {
                return false;
            }
        }
    }

    out.join_type = join.join_type;
    out.mark_index = join.mark_index;
    out.lhs_is_simple = (lhs_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF);

    if (join.join_type == JoinType::MARK) {
        if (out.has_null || out.non_null_values.empty()) {
            return false;
        }
    } else if (join.join_type == JoinType::ANTI) {
        if (!out.non_null_values.empty() && !out.lhs_is_simple) {
            return false;
        }
    }

    out.lhs_expr = lhs_ptr->Copy();
    return true;
}

unique_ptr<Expression> BuildSmallInOperatorExpr(const Expression &lhs_expr,
                                                const std::vector<Value> &vals,
                                                ExpressionType op_type) {
    unique_ptr<BoundOperatorExpression> op =
        make_uniq<BoundOperatorExpression>(op_type, LogicalType::BOOLEAN);
    op->children.reserve(vals.size() + 1u);
    op->children.push_back(lhs_expr.Copy());
    for (size_t i = 0u; i < vals.size(); ++i) {
        op->children.push_back(make_uniq<BoundConstantExpression>(vals[i]));
    }
    unique_ptr<Expression> out(op.release());
    return out;
}

bool AggOrProjReferencesBinding(const LogicalOperator &op, const ColumnBinding &target) {
    for (size_t i = 0u; i < op.expressions.size(); ++i) {
        if (!op.expressions[i]) {
            continue;
        }
        if (ExprReferencesBindingIn(*op.expressions[i], target)) {
            return true;
        }
        if (op.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const BoundAggregateExpression &ba =
                op.expressions[i]->Cast<BoundAggregateExpression>();
            if (ba.filter && ExprReferencesBindingIn(*ba.filter, target)) {
                return true;
            }
            if (ba.order_bys) {
                for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
                    if (ba.order_bys->orders[o].expression &&
                        ExprReferencesBindingIn(*ba.order_bys->orders[o].expression, target)) {
                        return true;
                    }
                }
            }
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t g = 0u; g < agg.groups.size(); ++g) {
            if (agg.groups[g] && ExprReferencesBindingIn(*agg.groups[g], target)) {
                return true;
            }
        }
    }
    return false;
}

void FoldSmallChunkGetMarkSemiToInExpr(unique_ptr<LogicalOperator> &op,
                                       uint32_t &folded_out,
                                       bool &became_filter_out,
                                       int depth) {
    became_filter_out = false;
    if (!op || depth > 128) {
        return;
    }

    if ((op->type == LogicalOperatorType::LOGICAL_PROJECTION ||
         op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) &&
        op->children.size() == 1u && op->children[0] &&
        op->children[0]->type == LogicalOperatorType::LOGICAL_FILTER &&
        !OperatorHasUnsafeRefsIn(*op)) {
        LogicalFilter &cflt = op->children[0]->Cast<LogicalFilter>();
        if (cflt.projection_map.empty() && cflt.children.size() == 1u && cflt.children[0] &&
            cflt.children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
            LogicalComparisonJoin &cjoin = cflt.children[0]->Cast<LogicalComparisonJoin>();
            ExtractedSmallChunkIn pre_ex;
            if (cjoin.join_type == JoinType::MARK &&
                !AggOrProjReferencesBinding(*op, ColumnBinding(cjoin.mark_index, 0)) &&
                TryExtractSmallChunkGetJoin(cjoin, pre_ex)) {
                const idx_t lhs_out_cnt =
                    cjoin.left_projection_map.empty()
                        ? static_cast<idx_t>(cjoin.children[0]->GetColumnBindings().size())
                        : static_cast<idx_t>(cjoin.left_projection_map.size());
                if (lhs_out_cnt > 0u) {
                    cflt.projection_map.reserve(static_cast<size_t>(lhs_out_cnt));
                    for (idx_t p = 0; p < lhs_out_cnt; ++p) {
                        cflt.projection_map.push_back(p);
                    }
                    cflt.types.clear();
                    cflt.ResolveOperatorTypes();
                }
            }
        }
    }

    bool child0_became_filter = false;
    for (size_t i = 0u; i < op->children.size(); ++i) {
        bool cbf = false;
        FoldSmallChunkGetMarkSemiToInExpr(op->children[i], folded_out, cbf, depth + 1);
        if (i == 0u) {
            child0_became_filter = cbf;
        }
    }

    // Case 1: LOGICAL_FILTER above MARK join(s) where the mark column is not projected above.
    if (op->type == LogicalOperatorType::LOGICAL_FILTER && op->children.size() == 1u &&
        op->children[0] && !OperatorHasUnsafeRefsIn(*op)) {
        LogicalFilter &flt = op->Cast<LogicalFilter>();
        while (flt.children[0] &&
               flt.children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
            LogicalComparisonJoin &join = flt.children[0]->Cast<LogicalComparisonJoin>();
            if (join.join_type != JoinType::MARK || flt.projection_map.empty()) {
                break;
            }
            ExtractedSmallChunkIn ex;
            if (!TryExtractSmallChunkGetJoin(join, ex)) {
                break;
            }
            const idx_t lhs_out_cnt =
                join.left_projection_map.empty()
                    ? static_cast<idx_t>(join.children[0]->GetColumnBindings().size())
                    : static_cast<idx_t>(join.left_projection_map.size());
            bool projects_mark_or_oob = false;
            for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                if (flt.projection_map[p] >= lhs_out_cnt) {
                    projects_mark_or_oob = true;
                    break;
                }
            }
            if (projects_mark_or_oob) {
                break;
            }
            const ColumnBinding mark_binding(join.mark_index, 0);
            uint32_t mark_refs = 0u;
            for (size_t e = 0u; e < flt.expressions.size(); ++e) {
                if (flt.expressions[e]) {
                    mark_refs += CountBindingRefsIn(*flt.expressions[e], mark_binding);
                }
            }
            if (mark_refs == 0u || (mark_refs > 1u && !ex.lhs_is_simple)) {
                break;
            }
            unique_ptr<Expression> in_expr = BuildSmallInOperatorExpr(
                *ex.lhs_expr, ex.non_null_values, ExpressionType::COMPARE_IN);
            for (size_t e = 0u; e < flt.expressions.size(); ++e) {
                ReplaceBindingWithExprCopyIn(flt.expressions[e], mark_binding, *in_expr);
            }
            if (!join.left_projection_map.empty()) {
                for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                    flt.projection_map[p] = join.left_projection_map[flt.projection_map[p]];
                }
            }
            unique_ptr<LogicalOperator> lhs_owner = std::move(join.children[0]);
            flt.children[0] = std::move(lhs_owner);
            flt.SplitPredicates();
            flt.types.clear();
            flt.ResolveOperatorTypes();
            ++folded_out;
        }

        if (child0_became_filter && flt.children[0] &&
            flt.children[0]->type == LogicalOperatorType::LOGICAL_FILTER &&
            !OperatorHasUnsafeRefsIn(*flt.children[0])) {
            LogicalFilter &cflt = flt.children[0]->Cast<LogicalFilter>();
            if (cflt.children.size() == 1u && cflt.children[0]) {
                bool map_ok = true;
                vector<idx_t> merged_map = flt.projection_map;
                if (merged_map.empty()) {
                    merged_map = cflt.projection_map;
                } else if (!cflt.projection_map.empty()) {
                    for (size_t p = 0u; p < merged_map.size(); ++p) {
                        if (merged_map[p] >= cflt.projection_map.size()) {
                            map_ok = false;
                            break;
                        }
                        merged_map[p] = cflt.projection_map[merged_map[p]];
                    }
                }
                if (map_ok) {
                    vector<unique_ptr<Expression>> merged_exprs;
                    merged_exprs.reserve(cflt.expressions.size() + flt.expressions.size());
                    for (size_t e = 0u; e < cflt.expressions.size(); ++e) {
                        merged_exprs.push_back(std::move(cflt.expressions[e]));
                    }
                    for (size_t e = 0u; e < flt.expressions.size(); ++e) {
                        merged_exprs.push_back(std::move(flt.expressions[e]));
                    }
                    flt.expressions = std::move(merged_exprs);
                    flt.projection_map = std::move(merged_map);
                    unique_ptr<LogicalOperator> gc_owner = std::move(cflt.children[0]);
                    flt.children[0] = std::move(gc_owner);
                    flt.SplitPredicates();
                    flt.types.clear();
                    flt.ResolveOperatorTypes();
                }
            }
        }
        return;
    }

    // Case 2: LOGICAL_PROJECTION above MARK join(s).
    if (op->type == LogicalOperatorType::LOGICAL_PROJECTION && op->children.size() == 1u &&
        op->children[0] && !OperatorHasUnsafeRefsIn(*op)) {
        LogicalProjection &proj = op->Cast<LogicalProjection>();
        while (proj.children[0] &&
               proj.children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
            LogicalComparisonJoin &join = proj.children[0]->Cast<LogicalComparisonJoin>();
            if (join.join_type != JoinType::MARK) {
                break;
            }
            ExtractedSmallChunkIn ex;
            if (!TryExtractSmallChunkGetJoin(join, ex)) {
                break;
            }
            const ColumnBinding mark_binding(join.mark_index, 0);
            uint32_t mark_refs = 0u;
            for (size_t e = 0u; e < proj.expressions.size(); ++e) {
                if (proj.expressions[e]) {
                    mark_refs += CountBindingRefsIn(*proj.expressions[e], mark_binding);
                }
            }
            if (mark_refs == 0u || (mark_refs > 1u && !ex.lhs_is_simple)) {
                break;
            }
            unique_ptr<Expression> in_expr = BuildSmallInOperatorExpr(
                *ex.lhs_expr, ex.non_null_values, ExpressionType::COMPARE_IN);
            for (size_t e = 0u; e < proj.expressions.size(); ++e) {
                ReplaceBindingWithExprCopyIn(proj.expressions[e], mark_binding, *in_expr);
            }
            unique_ptr<LogicalOperator> lhs_owner = std::move(join.children[0]);
            proj.children[0] = std::move(lhs_owner);
            proj.types.clear();
            proj.ResolveOperatorTypes();
            ++folded_out;
        }
        return;
    }

    // Case 3: In-place replacement of SEMI / ANTI join over small CHUNK_GET with LogicalFilter.
    if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        LogicalComparisonJoin &join = op->Cast<LogicalComparisonJoin>();
        if (join.join_type != JoinType::SEMI && join.join_type != JoinType::ANTI) {
            return;
        }
        ExtractedSmallChunkIn ex;
        if (!TryExtractSmallChunkGetJoin(join, ex)) {
            return;
        }
        unique_ptr<Expression> pred;
        if (ex.join_type == JoinType::SEMI) {
            if (ex.non_null_values.empty()) {
                pred = make_uniq<BoundConstantExpression>(Value::BOOLEAN(false));
            } else {
                pred = BuildSmallInOperatorExpr(*ex.lhs_expr, ex.non_null_values,
                                                ExpressionType::COMPARE_IN);
            }
        } else {
            if (ex.non_null_values.empty()) {
                pred = make_uniq<BoundConstantExpression>(Value::BOOLEAN(true));
            } else {
                unique_ptr<BoundOperatorExpression> is_null_expr =
                    make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL,
                                                       LogicalType::BOOLEAN);
                is_null_expr->children.push_back(ex.lhs_expr->Copy());
                unique_ptr<Expression> not_in_expr = BuildSmallInOperatorExpr(
                    *ex.lhs_expr, ex.non_null_values, ExpressionType::COMPARE_NOT_IN);
                pred = make_uniq<BoundConjunctionExpression>(
                    ExpressionType::CONJUNCTION_OR, std::move(is_null_expr),
                    std::move(not_in_expr));
            }
        }
        unique_ptr<LogicalFilter> flt = make_uniq<LogicalFilter>(std::move(pred));
        flt->projection_map = join.left_projection_map;
        flt->children.push_back(std::move(join.children[0]));
        flt->ResolveOperatorTypes();
        op = std::move(flt);
        became_filter_out = true;
        ++folded_out;
    }
}

class FoldSmallChunkGetToInRule : public LogicalRule {
public:
    explicit FoldSmallChunkGetToInRule(uint32_t *folded_out) : folded_out_(folded_out) {}

    const char *Name() const override {
        return "FoldSmallChunkGetToIn";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_folded = 0u;
        bool root_became_filter = false;
        FoldSmallChunkGetMarkSemiToInExpr(plan, local_folded, root_became_filter, 0);
        if (folded_out_ != nullptr) {
            *folded_out_ += local_folded;
        }
        if (local_folded > 0u && plan) {
            plan->ResolveOperatorTypes();
        }
        return local_folded > 0u;
    }

private:
    uint32_t *folded_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeFoldSmallChunkGetToInRule(uint32_t *folded_out) {
    return make_uniq<FoldSmallChunkGetToInRule>(folded_out);
}

} // namespace tenzza
} // namespace duckdb
