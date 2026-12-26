// SPDX-License-Identifier: Apache-2.0
// Logical Rule 3: StripCompressShells
// Strips DuckDB CPU-only `__internal_compress_*` / `__internal_decompress_*`
// shells around ORDER_BY, TOP_N, DISTINCT, COMPARISON_JOIN, and AGGREGATE,
// eliding both inner `comp_proj` (identity & subset composed into projection_map)
// and outer `decomp_proj` (bottom-up ancestor remapping) so zero orphan identity
// LOGICAL_PROJECTION operators remain. Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

uint64_t PackBindingShell(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

bool ExprHasUnsafeRef(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().depth != 0;
    }
    bool bad = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!bad && ExprHasUnsafeRef(child)) {
            bad = true;
        }
    });
    return bad;
}

bool OperatorExprsHaveUnsafeRefs(LogicalOperator &op) {
    bool bad = false;
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (!bad && expr_ptr != nullptr && *expr_ptr && ExprHasUnsafeRef(**expr_ptr)) {
            bad = true;
        }
    });
    return bad;
}

bool ExprReferencesBinding(const Expression &expr, const ColumnBinding &target) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().binding == target;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprReferencesBinding(child, target)) {
            found = true;
        }
    });
    return found;
}

enum class CompressShellKind : uint8_t {
    NONE = 0,
    INTEGRAL = 1,
    STRING = 2,
};

struct ParsedCompressShell {
    CompressShellKind kind;
    LogicalType orig_type;
    LogicalType comp_type;
    Value min_val;

    ParsedCompressShell() : kind(CompressShellKind::NONE) {}
};

bool IsIntegralCompressName(const std::string &lname) {
    return lname == "__internal_compress_integral_utinyint" ||
           lname == "__internal_compress_integral_usmallint" ||
           lname == "__internal_compress_integral_uinteger" ||
           lname == "__internal_compress_integral_ubigint";
}

bool IsIntegralDecompressName(const std::string &lname) {
    return lname == "__internal_decompress_integral_smallint" ||
           lname == "__internal_decompress_integral_integer" ||
           lname == "__internal_decompress_integral_bigint" ||
           lname == "__internal_decompress_integral_hugeint" ||
           lname == "__internal_decompress_integral_usmallint" ||
           lname == "__internal_decompress_integral_uinteger" ||
           lname == "__internal_decompress_integral_ubigint" ||
           lname == "__internal_decompress_integral_uhugeint";
}

bool IsStringCompressName(const std::string &lname) {
    return lname == "__internal_compress_string_utinyint" ||
           lname == "__internal_compress_string_usmallint" ||
           lname == "__internal_compress_string_uinteger" ||
           lname == "__internal_compress_string_ubigint" ||
           lname == "__internal_compress_string_hugeint";
}

bool TryParseCompressExpr(const Expression &expr, ParsedCompressShell &out) {
    out = ParsedCompressShell();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const std::string lname = CanonicalFuncName(fn);

    if (IsIntegralCompressName(lname)) {
        if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) {
            return false;
        }
        if (fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const Value &mv = fn.children[1]->Cast<BoundConstantExpression>().value;
        if (mv.IsNull() || !fn.children[0]->return_type.IsIntegral() ||
            mv.type() != fn.children[0]->return_type ||
            fn.children[0]->IsVolatile() || fn.children[0]->HasSubquery() ||
            ExprHasUnsafeRef(*fn.children[0])) {
            return false;
        }
        out.kind = CompressShellKind::INTEGRAL;
        out.orig_type = fn.children[0]->return_type;
        out.comp_type = fn.return_type;
        out.min_val = mv;
        return true;
    }

    if (IsStringCompressName(lname)) {
        if (fn.children.size() != 1u || !fn.children[0]) {
            return false;
        }
        if (fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(fn.children[0]->return_type).empty() ||
            fn.children[0]->IsVolatile() || fn.children[0]->HasSubquery() ||
            ExprHasUnsafeRef(*fn.children[0])) {
            return false;
        }
        out.kind = CompressShellKind::STRING;
        out.orig_type = fn.children[0]->return_type;
        out.comp_type = fn.return_type;
        return true;
    }

    return false;
}

bool IsMatchingInverseDecompress(const Expression &expr,
                                 const ColumnBinding &target,
                                 const ParsedCompressShell &comp) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const std::string lname = CanonicalFuncName(fn);

    if (comp.kind == CompressShellKind::INTEGRAL) {
        if (!IsIntegralDecompressName(lname) || fn.children.size() != 2u || !fn.children[0] ||
            !fn.children[1]) {
            return false;
        }
        if (fn.return_type != comp.orig_type ||
            fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
            fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const BoundColumnRefExpression &cr = fn.children[0]->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || cr.binding != target || cr.return_type != comp.comp_type) {
            return false;
        }
        const Value &dv = fn.children[1]->Cast<BoundConstantExpression>().value;
        return !dv.IsNull() && dv.type() == comp.min_val.type() &&
               Value::NotDistinctFrom(dv, comp.min_val);
    }

    if (comp.kind == CompressShellKind::STRING) {
        if (lname != "__internal_decompress_string" || fn.children.size() != 1u ||
            !fn.children[0]) {
            return false;
        }
        if (fn.return_type != comp.orig_type ||
            !StringType::GetCollation(fn.return_type).empty() ||
            fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        const BoundColumnRefExpression &cr = fn.children[0]->Cast<BoundColumnRefExpression>();
        return cr.depth == 0 && cr.binding == target && cr.return_type == comp.comp_type;
    }

    return false;
}

void ScanDecompressUsageInExpr(const Expression &expr,
                               const ColumnBinding &target,
                               const ParsedCompressShell &comp,
                               uint32_t &match_count,
                               bool &has_unmatched) {
    if (IsMatchingInverseDecompress(expr, target, comp)) {
        ++match_count;
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        for (size_t i = 1u; i < fn.children.size(); ++i) {
            if (fn.children[i]) {
                ScanDecompressUsageInExpr(*fn.children[i], target, comp, match_count,
                                          has_unmatched);
            }
        }
        return;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        if (expr.Cast<BoundColumnRefExpression>().binding == target) {
            has_unmatched = true;
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        ScanDecompressUsageInExpr(child, target, comp, match_count, has_unmatched);
    });
}

void RewriteMatchingDecompressInExpr(unique_ptr<Expression> &expr_ptr,
                                     const ColumnBinding &target,
                                     const ParsedCompressShell &comp) {
    if (!expr_ptr) {
        return;
    }
    if (IsMatchingInverseDecompress(*expr_ptr, target, comp)) {
        const string saved_alias = expr_ptr->alias;
        expr_ptr = make_uniq<BoundColumnRefExpression>(saved_alias, comp.orig_type, target);
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        RewriteMatchingDecompressInExpr(child, target, comp);
    });
}

unique_ptr<Expression> UnwrapCompressExprChild(unique_ptr<Expression> &compress_expr) {
    const string saved_alias = compress_expr->alias;
    BoundFunctionExpression &fn = compress_expr->Cast<BoundFunctionExpression>();
    unique_ptr<Expression> inner = std::move(fn.children[0]);
    if (!saved_alias.empty() && inner->alias.empty()) {
        inner->alias = saved_alias;
    }
    return inner;
}

void RemapBindingsInExpr(Expression &expr,
                         const std::unordered_map<uint64_t, ColumnBinding> &repl_map) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            std::unordered_map<uint64_t, ColumnBinding>::const_iterator it =
                repl_map.find(PackBindingShell(cr.binding));
            if (it != repl_map.end()) {
                cr.binding = it->second;
            }
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
        RemapBindingsInExpr(child, repl_map);
    });
}

void RemapBindingsInOperatorLocal(LogicalOperator &op,
                                  const std::unordered_map<uint64_t, ColumnBinding> &repl_map) {
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (expr_ptr != nullptr && *expr_ptr) {
            RemapBindingsInExpr(**expr_ptr, repl_map);
        }
    });
}

bool IsIdentityProjectionMap(const vector<idx_t> &pmap, size_t child_cols) {
    if (pmap.size() != child_cols) {
        return false;
    }
    for (size_t i = 0u; i < child_cols; ++i) {
        if (pmap[i] != static_cast<idx_t>(i)) {
            return false;
        }
    }
    return true;
}

bool ComposeProjectionMap(const vector<idx_t> &existing_map,
                          const vector<idx_t> &child_positions,
                          size_t grandchild_cols,
                          vector<idx_t> &composed_out) {
    composed_out.clear();
    if (existing_map.empty()) {
        if (child_positions.empty()) {
            return false;
        }
        composed_out = child_positions;
    } else {
        composed_out.reserve(existing_map.size());
        for (size_t i = 0u; i < existing_map.size(); ++i) {
            const idx_t p = existing_map[i];
            if (p >= child_positions.size()) {
                return false;
            }
            composed_out.push_back(child_positions[p]);
        }
    }
    if (IsIdentityProjectionMap(composed_out, grandchild_cols)) {
        composed_out.clear();
    }
    return true;
}

bool TryElideChildProjection(LogicalProjection &decomp_proj,
                             LogicalOperator &mid_op,
                             size_t child_idx) {
    if (child_idx >= mid_op.children.size() || !mid_op.children[child_idx] ||
        mid_op.children[child_idx]->type != LogicalOperatorType::LOGICAL_PROJECTION) {
        return false;
    }
    if (OperatorExprsHaveUnsafeRefs(mid_op) || OperatorExprsHaveUnsafeRefs(decomp_proj)) {
        return false;
    }
    if (mid_op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        const LogicalComparisonJoin &join = mid_op.Cast<LogicalComparisonJoin>();
        if (join.filter_pushdown != nullptr || !join.duplicate_eliminated_columns.empty()) {
            return false;
        }
    }
    LogicalProjection &comp_proj = mid_op.children[child_idx]->Cast<LogicalProjection>();
    if (comp_proj.children.size() != 1u || !comp_proj.children[0] ||
        comp_proj.expressions.empty()) {
        return false;
    }

    LogicalOperator &grandchild = *comp_proj.children[0];
    grandchild.ResolveOperatorTypes();
    const vector<ColumnBinding> gc_bindings = grandchild.GetColumnBindings();
    if (grandchild.types.size() != gc_bindings.size() || gc_bindings.empty()) {
        return false;
    }

    std::unordered_map<uint64_t, idx_t> gc_pos_by_binding;
    gc_pos_by_binding.reserve(gc_bindings.size());
    for (size_t g = 0u; g < gc_bindings.size(); ++g) {
        gc_pos_by_binding[PackBindingShell(gc_bindings[g])] = static_cast<idx_t>(g);
    }

    vector<idx_t> gc_positions;
    gc_positions.reserve(comp_proj.expressions.size());
    std::unordered_set<idx_t> seen_gc_pos;
    bool all_distinct = true;
    bool is_exact_identity = (comp_proj.expressions.size() == gc_bindings.size());
    std::unordered_map<uint64_t, ColumnBinding> repl_map;
    repl_map.reserve(comp_proj.expressions.size());

    for (size_t i = 0u; i < comp_proj.expressions.size(); ++i) {
        if (!comp_proj.expressions[i] ||
            comp_proj.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        const BoundColumnRefExpression &cr =
            comp_proj.expressions[i]->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, idx_t>::const_iterator it =
            gc_pos_by_binding.find(PackBindingShell(cr.binding));
        if (it == gc_pos_by_binding.end()) {
            return false;
        }
        const idx_t pos = it->second;
        if (cr.return_type != grandchild.types[pos]) {
            return false;
        }
        gc_positions.push_back(pos);
        if (!seen_gc_pos.insert(pos).second) {
            all_distinct = false;
        }
        if (pos != static_cast<idx_t>(i)) {
            is_exact_identity = false;
        }
        repl_map[PackBindingShell(ColumnBinding(comp_proj.table_index, static_cast<idx_t>(i)))] =
            gc_bindings[pos];
    }

    if (!is_exact_identity) {
        if (mid_op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
            // LogicalAggregate closes bindings and resolves purely by ColumnBinding.
        } else if (mid_op.type == LogicalOperatorType::LOGICAL_ORDER_BY && all_distinct) {
            LogicalOrder &ord = mid_op.Cast<LogicalOrder>();
            vector<idx_t> new_map;
            if (!ComposeProjectionMap(ord.projection_map, gc_positions, gc_bindings.size(),
                                      new_map)) {
                return false;
            }
            ord.projection_map = std::move(new_map);
        } else if (mid_op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN && all_distinct) {
            LogicalComparisonJoin &join = mid_op.Cast<LogicalComparisonJoin>();
            const bool side_is_output =
                (child_idx == 0u)
                    ? (join.join_type != JoinType::RIGHT_SEMI &&
                       join.join_type != JoinType::RIGHT_ANTI)
                    : (join.join_type != JoinType::SEMI && join.join_type != JoinType::ANTI &&
                       join.join_type != JoinType::MARK);
            if (side_is_output) {
                vector<idx_t> &target_map =
                    (child_idx == 0u) ? join.left_projection_map : join.right_projection_map;
                vector<idx_t> new_map;
                if (!ComposeProjectionMap(target_map, gc_positions, gc_bindings.size(), new_map)) {
                    return false;
                }
                target_map = std::move(new_map);
            }
        } else {
            return false;
        }
    }

    RemapBindingsInOperatorLocal(mid_op, repl_map);
    RemapBindingsInOperatorLocal(decomp_proj, repl_map);
    unique_ptr<LogicalOperator> grandchild_owner = std::move(comp_proj.children[0]);
    mid_op.children[child_idx] = std::move(grandchild_owner);
    mid_op.types.clear();
    mid_op.ResolveOperatorTypes();
    decomp_proj.types.clear();
    decomp_proj.ResolveOperatorTypes();
    return true;
}

bool TryElideOuterDecompProjection(unique_ptr<LogicalOperator> &op,
                                   std::vector<LogicalOperator *> &ancestors) {
    if (!op || op->type != LogicalOperatorType::LOGICAL_PROJECTION || op->children.size() != 1u ||
        !op->children[0]) {
        return false;
    }
    LogicalProjection &decomp_proj = op->Cast<LogicalProjection>();
    LogicalOperator &mid_op = *op->children[0];
    if (decomp_proj.expressions.empty() || OperatorExprsHaveUnsafeRefs(decomp_proj) ||
        OperatorExprsHaveUnsafeRefs(mid_op)) {
        return false;
    }

    mid_op.ResolveOperatorTypes();
    const vector<ColumnBinding> mid_bindings = mid_op.GetColumnBindings();
    if (mid_op.types.size() != mid_bindings.size() || mid_bindings.empty()) {
        return false;
    }

    std::unordered_map<uint64_t, idx_t> mid_pos_by_binding;
    mid_pos_by_binding.reserve(mid_bindings.size());
    for (size_t m = 0u; m < mid_bindings.size(); ++m) {
        mid_pos_by_binding[PackBindingShell(mid_bindings[m])] = static_cast<idx_t>(m);
    }

    vector<idx_t> selected_pos;
    selected_pos.reserve(decomp_proj.expressions.size());
    std::unordered_set<idx_t> seen_pos;
    bool is_exact_identity = (decomp_proj.expressions.size() == mid_bindings.size());
    std::unordered_map<uint64_t, ColumnBinding> repl_map;
    repl_map.reserve(decomp_proj.expressions.size());

    for (size_t k = 0u; k < decomp_proj.expressions.size(); ++k) {
        if (!decomp_proj.expressions[k] ||
            decomp_proj.expressions[k]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        const BoundColumnRefExpression &cr =
            decomp_proj.expressions[k]->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, idx_t>::const_iterator it =
            mid_pos_by_binding.find(PackBindingShell(cr.binding));
        if (it == mid_pos_by_binding.end()) {
            return false;
        }
        const idx_t pos = it->second;
        if (cr.return_type != mid_op.types[pos] || !seen_pos.insert(pos).second) {
            return false;
        }
        selected_pos.push_back(pos);
        if (pos != static_cast<idx_t>(k)) {
            is_exact_identity = false;
        }
        repl_map[PackBindingShell(ColumnBinding(decomp_proj.table_index, static_cast<idx_t>(k)))] =
            mid_bindings[pos];
    }

    vector<idx_t> new_order_proj_map;
    bool update_order_proj_map = false;
    if (!is_exact_identity) {
        if (mid_op.type != LogicalOperatorType::LOGICAL_ORDER_BY || mid_op.children.size() != 1u ||
            !mid_op.children[0]) {
            return false;
        }
        const LogicalOrder &ord = mid_op.Cast<LogicalOrder>();
        const size_t child_cols = ord.children[0]->GetColumnBindings().size();
        if (ord.projection_map.empty()) {
            new_order_proj_map = selected_pos;
        } else {
            new_order_proj_map.reserve(selected_pos.size());
            for (size_t k = 0u; k < selected_pos.size(); ++k) {
                if (selected_pos[k] >= ord.projection_map.size()) {
                    return false;
                }
                new_order_proj_map.push_back(ord.projection_map[selected_pos[k]]);
            }
        }
        if (IsIdentityProjectionMap(new_order_proj_map, child_cols)) {
            new_order_proj_map.clear();
        }
        update_order_proj_map = true;
    }

    std::vector<LogicalOperator *> to_remap;
    std::vector<LogicalOperator *> to_resolve;
    for (size_t rev = ancestors.size(); rev > 0u; --rev) {
        LogicalOperator *anc = ancestors[rev - 1u];
        if (anc == nullptr || OperatorExprsHaveUnsafeRefs(*anc)) {
            return false;
        }
        switch (anc->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
            to_remap.push_back(anc);
            to_resolve.push_back(anc);
            rev = 1u;
            break;
        case LogicalOperatorType::LOGICAL_UNION:
        case LogicalOperatorType::LOGICAL_EXCEPT:
        case LogicalOperatorType::LOGICAL_INTERSECT:
        case LogicalOperatorType::LOGICAL_PREPARE:
        case LogicalOperatorType::LOGICAL_EXPLAIN:
        case LogicalOperatorType::LOGICAL_EXECUTE:
            to_resolve.push_back(anc);
            rev = 1u;
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_ORDER_BY:
        case LogicalOperatorType::LOGICAL_TOP_N:
        case LogicalOperatorType::LOGICAL_WINDOW:
            to_remap.push_back(anc);
            to_resolve.push_back(anc);
            break;
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            to_resolve.push_back(anc);
            break;
        case LogicalOperatorType::LOGICAL_LIMIT: {
            LogicalLimit &lim = anc->Cast<LogicalLimit>();
            if (lim.limit_val.GetExpression() != nullptr ||
                lim.offset_val.GetExpression() != nullptr) {
                return false;
            }
            to_resolve.push_back(anc);
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            const LogicalDistinct &dist = anc->Cast<LogicalDistinct>();
            if (dist.order_by != nullptr) {
                return false;
            }
            to_remap.push_back(anc);
            to_resolve.push_back(anc);
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            const LogicalComparisonJoin &join = anc->Cast<LogicalComparisonJoin>();
            if (join.filter_pushdown != nullptr || !join.duplicate_eliminated_columns.empty()) {
                return false;
            }
            to_remap.push_back(anc);
            to_resolve.push_back(anc);
            break;
        }
        default:
            return false;
        }
    }

    if (update_order_proj_map) {
        mid_op.Cast<LogicalOrder>().projection_map = std::move(new_order_proj_map);
    }
    for (size_t i = 0u; i < to_remap.size(); ++i) {
        RemapBindingsInOperatorLocal(*to_remap[i], repl_map);
    }

    unique_ptr<LogicalOperator> mid_owner = std::move(decomp_proj.children[0]);
    op = std::move(mid_owner);
    op->types.clear();
    op->ResolveOperatorTypes();
    for (size_t i = 0u; i < to_resolve.size(); ++i) {
        to_resolve[i]->types.clear();
        to_resolve[i]->ResolveOperatorTypes();
    }
    return true;
}

bool StripCompressShellsOrderTopNDistinct(LogicalProjection &decomp_proj,
                                          LogicalOperator &mid_op,
                                          uint32_t &stripped_out) {
    if (mid_op.children.size() != 1u || !mid_op.children[0] ||
        mid_op.children[0]->type != LogicalOperatorType::LOGICAL_PROJECTION) {
        return false;
    }
    if (mid_op.type == LogicalOperatorType::LOGICAL_DISTINCT &&
        mid_op.Cast<LogicalDistinct>().order_by != nullptr) {
        return false;
    }

    LogicalProjection &comp_proj = mid_op.children[0]->Cast<LogicalProjection>();
    bool any_stripped = false;

    for (size_t i = 0u; i < comp_proj.expressions.size(); ++i) {
        if (!comp_proj.expressions[i]) {
            continue;
        }
        ParsedCompressShell comp;
        if (!TryParseCompressExpr(*comp_proj.expressions[i], comp)) {
            continue;
        }
        const ColumnBinding b_comp(comp_proj.table_index, static_cast<idx_t>(i));

        bool mid_ok = true;
        // DuckDB 1.3.0 encodes <=15B VARCHAR via signed HUGEINT where leading UTF-8 bytes >= 0x80
        // are negative and sort before ASCII. Keep __internal_compress_string_hugeint intact around
        // LOGICAL_ORDER_BY / LOGICAL_TOP_N so GPU sort order matches DuckDB 1.3.0 CPU exactly,
        // while keeping unsigned string widths (utinyint..ubigint) and equality ops stripped.
        if (comp.kind == CompressShellKind::STRING &&
            comp.comp_type.id() == LogicalTypeId::HUGEINT &&
            (mid_op.type == LogicalOperatorType::LOGICAL_ORDER_BY ||
             mid_op.type == LogicalOperatorType::LOGICAL_TOP_N)) {
            continue;
        }
        if (mid_op.type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            LogicalOrder &ord = mid_op.Cast<LogicalOrder>();
            for (size_t k = 0u; k < ord.orders.size(); ++k) {
                if (!ord.orders[k].expression) {
                    continue;
                }
                const Expression &oe = *ord.orders[k].expression;
                if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                    oe.Cast<BoundColumnRefExpression>().depth == 0 &&
                    oe.Cast<BoundColumnRefExpression>().binding == b_comp) {
                    if (comp.kind != CompressShellKind::INTEGRAL &&
                        !(comp.kind == CompressShellKind::STRING &&
                          StringType::GetCollation(comp.orig_type).empty())) {
                        mid_ok = false;
                        break;
                    }
                } else if (ExprReferencesBinding(oe, b_comp)) {
                    mid_ok = false;
                    break;
                }
            }
        } else if (mid_op.type == LogicalOperatorType::LOGICAL_TOP_N) {
            LogicalTopN &tn = mid_op.Cast<LogicalTopN>();
            for (size_t k = 0u; k < tn.orders.size(); ++k) {
                if (!tn.orders[k].expression) {
                    continue;
                }
                const Expression &oe = *tn.orders[k].expression;
                if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                    oe.Cast<BoundColumnRefExpression>().depth == 0 &&
                    oe.Cast<BoundColumnRefExpression>().binding == b_comp) {
                    if (comp.kind != CompressShellKind::INTEGRAL &&
                        !(comp.kind == CompressShellKind::STRING &&
                          StringType::GetCollation(comp.orig_type).empty())) {
                        mid_ok = false;
                        break;
                    }
                } else if (ExprReferencesBinding(oe, b_comp)) {
                    mid_ok = false;
                    break;
                }
            }
        } else if (mid_op.type == LogicalOperatorType::LOGICAL_DISTINCT) {
            LogicalDistinct &dist = mid_op.Cast<LogicalDistinct>();
            for (size_t k = 0u; k < dist.distinct_targets.size(); ++k) {
                if (!dist.distinct_targets[k]) {
                    continue;
                }
                const Expression &de = *dist.distinct_targets[k];
                if (de.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                    de.Cast<BoundColumnRefExpression>().depth == 0 &&
                    de.Cast<BoundColumnRefExpression>().binding == b_comp) {
                    continue;
                }
                if (ExprReferencesBinding(de, b_comp)) {
                    mid_ok = false;
                    break;
                }
            }
        }
        if (!mid_ok) {
            continue;
        }

        uint32_t match_count = 0u;
        bool has_unmatched = false;
        for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
            if (decomp_proj.expressions[j]) {
                ScanDecompressUsageInExpr(*decomp_proj.expressions[j], b_comp, comp, match_count,
                                          has_unmatched);
            }
        }
        if (match_count == 0u || has_unmatched) {
            continue;
        }

        comp_proj.expressions[i] = UnwrapCompressExprChild(comp_proj.expressions[i]);
        if (mid_op.type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            LogicalOrder &ord = mid_op.Cast<LogicalOrder>();
            for (size_t k = 0u; k < ord.orders.size(); ++k) {
                if (ord.orders[k].expression &&
                    ord.orders[k].expression->GetExpressionClass() ==
                        ExpressionClass::BOUND_COLUMN_REF &&
                    ord.orders[k].expression->Cast<BoundColumnRefExpression>().binding == b_comp) {
                    ord.orders[k].expression->return_type = comp.orig_type;
                    ord.orders[k].stats.reset();
                }
            }
        } else if (mid_op.type == LogicalOperatorType::LOGICAL_TOP_N) {
            LogicalTopN &tn = mid_op.Cast<LogicalTopN>();
            for (size_t k = 0u; k < tn.orders.size(); ++k) {
                if (tn.orders[k].expression &&
                    tn.orders[k].expression->GetExpressionClass() ==
                        ExpressionClass::BOUND_COLUMN_REF &&
                    tn.orders[k].expression->Cast<BoundColumnRefExpression>().binding == b_comp) {
                    tn.orders[k].expression->return_type = comp.orig_type;
                    tn.orders[k].stats.reset();
                }
            }
        } else if (mid_op.type == LogicalOperatorType::LOGICAL_DISTINCT) {
            LogicalDistinct &dist = mid_op.Cast<LogicalDistinct>();
            for (size_t k = 0u; k < dist.distinct_targets.size(); ++k) {
                if (dist.distinct_targets[k] &&
                    dist.distinct_targets[k]->GetExpressionClass() ==
                        ExpressionClass::BOUND_COLUMN_REF &&
                    dist.distinct_targets[k]->Cast<BoundColumnRefExpression>().binding == b_comp) {
                    dist.distinct_targets[k]->return_type = comp.orig_type;
                }
            }
        }
        for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
            RewriteMatchingDecompressInExpr(decomp_proj.expressions[j], b_comp, comp);
        }
        any_stripped = true;
        ++stripped_out;
    }

    if (any_stripped) {
        comp_proj.types.clear();
        comp_proj.ResolveOperatorTypes();
        mid_op.types.clear();
        mid_op.ResolveOperatorTypes();
        decomp_proj.types.clear();
        decomp_proj.ResolveOperatorTypes();
        TryElideChildProjection(decomp_proj, mid_op, 0u);
    }
    return any_stripped;
}

bool StripCompressShellsComparisonJoin(LogicalProjection &decomp_proj,
                                       LogicalComparisonJoin &join,
                                       uint32_t &stripped_out) {
    if (join.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        join.join_type == JoinType::MARK || join.children.size() != 2u ||
        !join.children[0] || !join.children[1]) {
        return false;
    }

    bool any_stripped[2] = {false, false};

    for (size_t side = 0u; side < 2u; ++side) {
        if (join.children[side]->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            continue;
        }
        LogicalProjection &comp_proj = join.children[side]->Cast<LogicalProjection>();
        for (size_t i = 0u; i < comp_proj.expressions.size(); ++i) {
            if (!comp_proj.expressions[i]) {
                continue;
            }
            ParsedCompressShell comp;
            if (!TryParseCompressExpr(*comp_proj.expressions[i], comp)) {
                continue;
            }
            const ColumnBinding b_comp(comp_proj.table_index, static_cast<idx_t>(i));

            bool referenced_in_join = false;
            for (size_t k = 0u; k < join.conditions.size(); ++k) {
                if ((join.conditions[k].left &&
                     ExprReferencesBinding(*join.conditions[k].left, b_comp)) ||
                    (join.conditions[k].right &&
                     ExprReferencesBinding(*join.conditions[k].right, b_comp))) {
                    referenced_in_join = true;
                    break;
                }
            }
            if (!referenced_in_join && join.predicate &&
                ExprReferencesBinding(*join.predicate, b_comp)) {
                referenced_in_join = true;
            }
            if (!referenced_in_join) {
                for (size_t d = 0u; d < join.duplicate_eliminated_columns.size(); ++d) {
                    if (join.duplicate_eliminated_columns[d] &&
                        ExprReferencesBinding(*join.duplicate_eliminated_columns[d], b_comp)) {
                        referenced_in_join = true;
                        break;
                    }
                }
            }
            if (referenced_in_join) {
                continue;
            }

            uint32_t match_count = 0u;
            bool has_unmatched = false;
            for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
                if (decomp_proj.expressions[j]) {
                    ScanDecompressUsageInExpr(*decomp_proj.expressions[j], b_comp, comp,
                                              match_count, has_unmatched);
                }
            }
            if (match_count == 0u || has_unmatched) {
                continue;
            }

            comp_proj.expressions[i] = UnwrapCompressExprChild(comp_proj.expressions[i]);
            for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
                RewriteMatchingDecompressInExpr(decomp_proj.expressions[j], b_comp, comp);
            }
            any_stripped[side] = true;
            ++stripped_out;
        }
    }

    if (join.conditions.size() == 1u && join.duplicate_eliminated_columns.empty() &&
        join.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        join.children[1]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        join.conditions[0].left && join.conditions[0].right &&
        join.conditions[0].left->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
        join.conditions[0].right->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &lcr =
            join.conditions[0].left->Cast<BoundColumnRefExpression>();
        const BoundColumnRefExpression &rcr =
            join.conditions[0].right->Cast<BoundColumnRefExpression>();
        LogicalProjection &l_proj = join.children[0]->Cast<LogicalProjection>();
        LogicalProjection &r_proj = join.children[1]->Cast<LogicalProjection>();

        if (lcr.depth == 0 && rcr.depth == 0 &&
            lcr.binding.table_index == l_proj.table_index &&
            rcr.binding.table_index == r_proj.table_index &&
            lcr.binding.column_index < l_proj.expressions.size() &&
            rcr.binding.column_index < r_proj.expressions.size() &&
            (!join.predicate || (!ExprReferencesBinding(*join.predicate, lcr.binding) &&
                                 !ExprReferencesBinding(*join.predicate, rcr.binding)))) {
            ParsedCompressShell comp_l;
            ParsedCompressShell comp_r;
            if (l_proj.expressions[lcr.binding.column_index] &&
                r_proj.expressions[rcr.binding.column_index] &&
                TryParseCompressExpr(*l_proj.expressions[lcr.binding.column_index], comp_l) &&
                TryParseCompressExpr(*r_proj.expressions[rcr.binding.column_index], comp_r) &&
                comp_l.kind == comp_r.kind && comp_l.orig_type == comp_r.orig_type &&
                comp_l.comp_type == comp_r.comp_type) {
                const bool params_match =
                    (comp_l.kind == CompressShellKind::STRING) ||
                    (comp_l.min_val.type() == comp_r.min_val.type() &&
                     Value::NotDistinctFrom(comp_l.min_val, comp_r.min_val));
                const ExpressionType cmp = join.conditions[0].comparison;
                const bool cmp_preserves =
                    (cmp == ExpressionType::COMPARE_EQUAL ||
                     cmp == ExpressionType::COMPARE_NOTEQUAL ||
                     cmp == ExpressionType::COMPARE_DISTINCT_FROM ||
                     cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
                     comp_l.kind == CompressShellKind::INTEGRAL);
                if (params_match && cmp_preserves) {
                    uint32_t match_l = 0u, match_r = 0u;
                    bool unm_l = false, unm_r = false;
                    for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
                        if (decomp_proj.expressions[j]) {
                            ScanDecompressUsageInExpr(*decomp_proj.expressions[j], lcr.binding,
                                                      comp_l, match_l, unm_l);
                            ScanDecompressUsageInExpr(*decomp_proj.expressions[j], rcr.binding,
                                                      comp_r, match_r, unm_r);
                        }
                    }
                    if (!unm_l && !unm_r && (match_l + match_r >= 1u)) {
                        l_proj.expressions[lcr.binding.column_index] =
                            UnwrapCompressExprChild(l_proj.expressions[lcr.binding.column_index]);
                        r_proj.expressions[rcr.binding.column_index] =
                            UnwrapCompressExprChild(r_proj.expressions[rcr.binding.column_index]);
                        join.conditions[0].left->return_type = comp_l.orig_type;
                        join.conditions[0].right->return_type = comp_r.orig_type;
                        join.join_stats.clear();
                        join.filter_pushdown.reset();
                        for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
                            RewriteMatchingDecompressInExpr(decomp_proj.expressions[j], lcr.binding,
                                                            comp_l);
                            RewriteMatchingDecompressInExpr(decomp_proj.expressions[j], rcr.binding,
                                                            comp_r);
                        }
                        any_stripped[0] = true;
                        any_stripped[1] = true;
                        stripped_out += 2u;
                    }
                }
            }
        }
    }

    if (any_stripped[0] || any_stripped[1]) {
        for (size_t side = 0u; side < 2u; ++side) {
            if (any_stripped[side]) {
                join.children[side]->types.clear();
                join.children[side]->ResolveOperatorTypes();
            }
        }
        join.types.clear();
        join.ResolveOperatorTypes();
        decomp_proj.types.clear();
        decomp_proj.ResolveOperatorTypes();
        for (size_t side = 0u; side < 2u; ++side) {
            if (any_stripped[side]) {
                TryElideChildProjection(decomp_proj, join, side);
            }
        }
        return true;
    }
    return false;
}

bool StripCompressShellsAggregate(LogicalProjection &decomp_proj,
                                  LogicalAggregate &agg,
                                  uint32_t &stripped_out) {
    if (agg.children.size() != 1u || !agg.children[0] || agg.grouping_sets.size() > 1u ||
        !agg.grouping_functions.empty()) {
        return false;
    }

    bool any_agg_changed = false;

    for (size_t g = 0u; g < agg.groups.size(); ++g) {
        if (!agg.groups[g]) {
            continue;
        }
        ParsedCompressShell comp;
        if (!TryParseCompressExpr(*agg.groups[g], comp)) {
            continue;
        }
        const ColumnBinding b_grp(agg.group_index, static_cast<idx_t>(g));
        uint32_t match_count = 0u;
        bool has_unmatched = false;
        for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
            if (decomp_proj.expressions[j]) {
                ScanDecompressUsageInExpr(*decomp_proj.expressions[j], b_grp, comp, match_count,
                                          has_unmatched);
            }
        }
        if (match_count == 0u || has_unmatched) {
            continue;
        }

        agg.groups[g] = UnwrapCompressExprChild(agg.groups[g]);
        if (g < agg.group_stats.size()) {
            agg.group_stats[g].reset();
        }
        for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
            RewriteMatchingDecompressInExpr(decomp_proj.expressions[j], b_grp, comp);
        }
        any_agg_changed = true;
        ++stripped_out;
    }

    bool any_child_stripped = false;
    if (agg.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        LogicalProjection &comp_proj = agg.children[0]->Cast<LogicalProjection>();
        for (size_t i = 0u; i < comp_proj.expressions.size(); ++i) {
            if (!comp_proj.expressions[i]) {
                continue;
            }
            ParsedCompressShell comp;
            if (!TryParseCompressExpr(*comp_proj.expressions[i], comp)) {
                continue;
            }
            const ColumnBinding b_comp(comp_proj.table_index, static_cast<idx_t>(i));

            bool used_in_agg_fn = false;
            for (size_t a = 0u; a < agg.expressions.size(); ++a) {
                if (!agg.expressions[a]) {
                    continue;
                }
                if (ExprReferencesBinding(*agg.expressions[a], b_comp)) {
                    used_in_agg_fn = true;
                    break;
                }
                if (agg.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                    const BoundAggregateExpression &ba =
                        agg.expressions[a]->Cast<BoundAggregateExpression>();
                    if (ba.filter && ExprReferencesBinding(*ba.filter, b_comp)) {
                        used_in_agg_fn = true;
                        break;
                    }
                    if (ba.order_bys) {
                        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
                            if (ba.order_bys->orders[o].expression &&
                                ExprReferencesBinding(*ba.order_bys->orders[o].expression,
                                                      b_comp)) {
                                used_in_agg_fn = true;
                                break;
                            }
                        }
                    }
                }
                if (used_in_agg_fn) {
                    break;
                }
            }
            if (used_in_agg_fn) {
                continue;
            }

            std::vector<size_t> matched_groups;
            bool nested_in_group = false;
            for (size_t g = 0u; g < agg.groups.size(); ++g) {
                if (!agg.groups[g]) {
                    continue;
                }
                if (agg.groups[g]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                    agg.groups[g]->Cast<BoundColumnRefExpression>().depth == 0 &&
                    agg.groups[g]->Cast<BoundColumnRefExpression>().binding == b_comp) {
                    matched_groups.push_back(g);
                } else if (ExprReferencesBinding(*agg.groups[g], b_comp)) {
                    nested_in_group = true;
                    break;
                }
            }
            if (matched_groups.empty() || nested_in_group) {
                continue;
            }

            uint32_t total_matches = 0u;
            bool any_unmatched = false;
            for (size_t mg = 0u; mg < matched_groups.size() && !any_unmatched; ++mg) {
                const ColumnBinding b_grp(agg.group_index,
                                          static_cast<idx_t>(matched_groups[mg]));
                uint32_t mcnt = 0u;
                bool unm = false;
                for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
                    if (decomp_proj.expressions[j]) {
                        ScanDecompressUsageInExpr(*decomp_proj.expressions[j], b_grp, comp, mcnt,
                                                  unm);
                    }
                }
                total_matches += mcnt;
                any_unmatched = any_unmatched || unm;
            }
            if (total_matches == 0u || any_unmatched) {
                continue;
            }

            comp_proj.expressions[i] = UnwrapCompressExprChild(comp_proj.expressions[i]);
            for (size_t mg = 0u; mg < matched_groups.size(); ++mg) {
                const size_t g = matched_groups[mg];
                agg.groups[g]->return_type = comp.orig_type;
                if (g < agg.group_stats.size()) {
                    agg.group_stats[g].reset();
                }
                const ColumnBinding b_grp(agg.group_index, static_cast<idx_t>(g));
                for (size_t j = 0u; j < decomp_proj.expressions.size(); ++j) {
                    RewriteMatchingDecompressInExpr(decomp_proj.expressions[j], b_grp, comp);
                }
            }
            any_child_stripped = true;
            any_agg_changed = true;
            ++stripped_out;
        }
    }

    if (any_agg_changed) {
        if (any_child_stripped && agg.children[0]) {
            agg.children[0]->types.clear();
            agg.children[0]->ResolveOperatorTypes();
        }
        agg.types.clear();
        agg.ResolveOperatorTypes();
        decomp_proj.types.clear();
        decomp_proj.ResolveOperatorTypes();
        if (any_child_stripped) {
            TryElideChildProjection(decomp_proj, agg, 0u);
        }
        return true;
    }
    return false;
}

bool RunStripCompressShellsPass(unique_ptr<LogicalOperator> &op,
                                std::vector<LogicalOperator *> &ancestors,
                                uint32_t &stripped_out,
                                int depth) {
    if (!op || depth > 128) {
        return false;
    }
    bool changed = false;
    ancestors.push_back(op.get());
    for (size_t i = 0u; i < op->children.size(); ++i) {
        if (RunStripCompressShellsPass(op->children[i], ancestors, stripped_out, depth + 1)) {
            changed = true;
        }
    }
    ancestors.pop_back();

    if (op->type != LogicalOperatorType::LOGICAL_PROJECTION || op->children.size() != 1u ||
        !op->children[0]) {
        return changed;
    }

    LogicalProjection &decomp_proj = op->Cast<LogicalProjection>();
    LogicalOperator &mid_op = *op->children[0];
    bool stripped_here = false;
    switch (mid_op.type) {
    case LogicalOperatorType::LOGICAL_ORDER_BY:
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_DISTINCT:
        stripped_here = StripCompressShellsOrderTopNDistinct(decomp_proj, mid_op, stripped_out);
        break;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        stripped_here = StripCompressShellsComparisonJoin(
            decomp_proj, mid_op.Cast<LogicalComparisonJoin>(), stripped_out);
        break;
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
        stripped_here =
            StripCompressShellsAggregate(decomp_proj, mid_op.Cast<LogicalAggregate>(), stripped_out);
        break;
    default:
        break;
    }

    if (stripped_here) {
        changed = true;
        TryElideOuterDecompProjection(op, ancestors);
    }
    return changed;
}

class StripCompressShellsRule : public LogicalRule {
public:
    explicit StripCompressShellsRule(uint32_t *stripped_out) : stripped_out_(stripped_out) {}

    const char *Name() const override {
        return "StripCompressShells";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_stripped = 0u;
        std::vector<LogicalOperator *> ancestors;
        const bool changed = RunStripCompressShellsPass(plan, ancestors, local_stripped, 0);
        if (stripped_out_ != nullptr) {
            *stripped_out_ += local_stripped;
        }
        if (changed && plan) {
            plan->ResolveOperatorTypes();
        }
        return changed;
    }

private:
    uint32_t *stripped_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeStripCompressShellsRule(uint32_t *stripped_out) {
    return make_uniq<StripCompressShellsRule>(stripped_out);
}

} // namespace tenzza
} // namespace duckdb
