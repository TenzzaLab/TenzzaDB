// SPDX-License-Identifier: Apache-2.0
// Post-DuckDB GPU Optimizer Pass:
//   1. Strips DuckDB CPU-only __internal_compress_* / __internal_decompress_* shells when safe.
//   2. Performs GPU-cost-guided join reordering (smaller build side on right for INNER joins).
//   3. Detects multi-way Star-Join ZeroMat & build-side SIP pushdown opportunities.
//   4. Annotates ExecNode trees for DagCteCache (duplicated/subsumed subtrees) & Plan-Scoped CSE.
// Zero table/column/query hardcoding — 100% general relational & hardware-cost grounded.
// Strict -std=c++11.

#include "planner/gpu_post_optimizer.hpp"

#include "executor/dag_cte_cache.hpp"
#include "executor/fragment_executor.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/gpu_fusion_boundary_planner.hpp"
#include "planner/gpu_post_optimizer_cse.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "abi/primitives_loader.hpp"
#include "tenzza_execution_mode.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool IsPostOptDisabledByEnv() {
    const char *raw = std::getenv("TENZZA_DISABLE_POST_OPT");
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

uint64_t PackBindingPostOpt(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

bool ExprHasBoundRefOrCorrelatedOrSubquery(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        if (expr.Cast<BoundColumnRefExpression>().depth != 0) {
            return true;
        }
        return false;
    }
    bool bad = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!bad && ExprHasBoundRefOrCorrelatedOrSubquery(child)) {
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

bool OperatorExprsHaveUnsafeRefs(const LogicalOperator &op) {
    for (size_t i = 0u; i < op.expressions.size(); ++i) {
        if (op.expressions[i] && ExprHasBoundRefOrCorrelatedOrSubquery(*op.expressions[i])) {
            return true;
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t g = 0u; g < agg.groups.size(); ++g) {
            if (agg.groups[g] && ExprHasBoundRefOrCorrelatedOrSubquery(*agg.groups[g])) {
                return true;
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        for (size_t i = 0u; i < ord.orders.size(); ++i) {
            if (ord.orders[i].expression &&
                ExprHasBoundRefOrCorrelatedOrSubquery(*ord.orders[i].expression)) {
                return true;
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_TOP_N) {
        const LogicalTopN &tn = op.Cast<LogicalTopN>();
        for (size_t i = 0u; i < tn.orders.size(); ++i) {
            if (tn.orders[i].expression &&
                ExprHasBoundRefOrCorrelatedOrSubquery(*tn.orders[i].expression)) {
                return true;
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_DISTINCT) {
        const LogicalDistinct &dist = op.Cast<LogicalDistinct>();
        for (size_t i = 0u; i < dist.distinct_targets.size(); ++i) {
            if (dist.distinct_targets[i] &&
                ExprHasBoundRefOrCorrelatedOrSubquery(*dist.distinct_targets[i])) {
                return true;
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
               op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        const LogicalComparisonJoin &join = static_cast<const LogicalComparisonJoin &>(op);
        for (size_t k = 0u; k < join.conditions.size(); ++k) {
            if ((join.conditions[k].left &&
                 ExprHasBoundRefOrCorrelatedOrSubquery(*join.conditions[k].left)) ||
                (join.conditions[k].right &&
                 ExprHasBoundRefOrCorrelatedOrSubquery(*join.conditions[k].right))) {
                return true;
            }
        }
        if (join.predicate && ExprHasBoundRefOrCorrelatedOrSubquery(*join.predicate)) {
            return true;
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_ANY_JOIN) {
        const LogicalAnyJoin &aj = op.Cast<LogicalAnyJoin>();
        if (aj.condition && ExprHasBoundRefOrCorrelatedOrSubquery(*aj.condition)) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Pass 1: Strip CPU-Only __internal_compress_* / __internal_decompress_* Shells
// ============================================================================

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
    const std::string lname = StringUtil::Lower(fn.function.name);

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
            ExprHasBoundRefOrCorrelatedOrSubquery(*fn.children[0])) {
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
            ExprHasBoundRefOrCorrelatedOrSubquery(*fn.children[0])) {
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
    const std::string lname = StringUtil::Lower(fn.function.name);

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
                repl_map.find(PackBindingPostOpt(cr.binding));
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
    for (size_t i = 0u; i < op.expressions.size(); ++i) {
        if (op.expressions[i]) {
            RemapBindingsInExpr(*op.expressions[i], repl_map);
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t g = 0u; g < agg.groups.size(); ++g) {
            if (agg.groups[g]) {
                RemapBindingsInExpr(*agg.groups[g], repl_map);
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        LogicalOrder &ord = op.Cast<LogicalOrder>();
        for (size_t i = 0u; i < ord.orders.size(); ++i) {
            if (ord.orders[i].expression) {
                RemapBindingsInExpr(*ord.orders[i].expression, repl_map);
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_TOP_N) {
        LogicalTopN &tn = op.Cast<LogicalTopN>();
        for (size_t i = 0u; i < tn.orders.size(); ++i) {
            if (tn.orders[i].expression) {
                RemapBindingsInExpr(*tn.orders[i].expression, repl_map);
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_DISTINCT) {
        LogicalDistinct &dist = op.Cast<LogicalDistinct>();
        for (size_t i = 0u; i < dist.distinct_targets.size(); ++i) {
            if (dist.distinct_targets[i]) {
                RemapBindingsInExpr(*dist.distinct_targets[i], repl_map);
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        LogicalComparisonJoin &join = op.Cast<LogicalComparisonJoin>();
        for (size_t k = 0u; k < join.conditions.size(); ++k) {
            if (join.conditions[k].left) {
                RemapBindingsInExpr(*join.conditions[k].left, repl_map);
            }
            if (join.conditions[k].right) {
                RemapBindingsInExpr(*join.conditions[k].right, repl_map);
            }
        }
        if (join.predicate) {
            RemapBindingsInExpr(*join.predicate, repl_map);
        }
    }
}

void TryElideIdentityChildProjection(LogicalProjection &decomp_proj,
                                     LogicalOperator &mid_op,
                                     size_t child_idx) {
    if (child_idx >= mid_op.children.size() || !mid_op.children[child_idx] ||
        mid_op.children[child_idx]->type != LogicalOperatorType::LOGICAL_PROJECTION) {
        return;
    }
    if (OperatorExprsHaveUnsafeRefs(mid_op) || OperatorExprsHaveUnsafeRefs(decomp_proj)) {
        return;
    }
    if (mid_op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
        mid_op.Cast<LogicalComparisonJoin>().filter_pushdown != nullptr) {
        return;
    }
    LogicalProjection &comp_proj = mid_op.children[child_idx]->Cast<LogicalProjection>();
    if (comp_proj.children.size() != 1u || !comp_proj.children[0]) {
        return;
    }
    LogicalOperator &grandchild = *comp_proj.children[0];
    grandchild.ResolveOperatorTypes();
    const vector<ColumnBinding> gc_bindings = grandchild.GetColumnBindings();
    if (comp_proj.expressions.size() != gc_bindings.size() ||
        grandchild.types.size() != gc_bindings.size()) {
        return;
    }

    std::unordered_map<uint64_t, ColumnBinding> repl_map;
    for (size_t i = 0u; i < gc_bindings.size(); ++i) {
        if (!comp_proj.expressions[i] ||
            comp_proj.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return;
        }
        const BoundColumnRefExpression &cr =
            comp_proj.expressions[i]->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || cr.binding != gc_bindings[i] ||
            cr.return_type != grandchild.types[i]) {
            return;
        }
        repl_map[PackBindingPostOpt(ColumnBinding(comp_proj.table_index, static_cast<idx_t>(i)))] =
            gc_bindings[i];
    }

    RemapBindingsInOperatorLocal(mid_op, repl_map);
    RemapBindingsInOperatorLocal(decomp_proj, repl_map);
    unique_ptr<LogicalOperator> grandchild_owner = std::move(comp_proj.children[0]);
    mid_op.children[child_idx] = std::move(grandchild_owner);
    mid_op.types.clear();
    mid_op.ResolveOperatorTypes();
    decomp_proj.types.clear();
    decomp_proj.ResolveOperatorTypes();
}

void StripCompressShellsOrderTopNDistinct(LogicalProjection &decomp_proj,
                                         LogicalOperator &mid_op,
                                         uint32_t &stripped_out) {
    if (mid_op.children.size() != 1u || !mid_op.children[0] ||
        mid_op.children[0]->type != LogicalOperatorType::LOGICAL_PROJECTION) {
        return;
    }
    if (mid_op.type == LogicalOperatorType::LOGICAL_DISTINCT &&
        mid_op.Cast<LogicalDistinct>().order_by != nullptr) {
        return;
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

        // Verify mid_op preserves exact value & semantics for `b_comp`.
        bool mid_ok = true;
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
                    // Integral and binary-collation string compression are strictly order-preserving.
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
                    // Both integral and binary-collation string compress are bijective on equality.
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

        // Unwrap compress call, update mid_op column ref types, and strip decompress calls.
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
        TryElideIdentityChildProjection(decomp_proj, mid_op, 0u);
    }
}

void StripCompressShellsComparisonJoin(LogicalProjection &decomp_proj,
                                       LogicalComparisonJoin &join,
                                       uint32_t &stripped_out) {
    if (join.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        join.join_type == JoinType::MARK || join.children.size() != 2u ||
        !join.children[0] || !join.children[1]) {
        return;
    }

    bool any_stripped[2] = {false, false};

    // 1. Strip non-key payload compress->join->decompress columns independently on either side.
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

    // 2. Strip symmetrically compressed single-condition join keys when both sides use identical
    // compression parameters and types.
    if (join.conditions.size() == 1u &&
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
                TryElideIdentityChildProjection(decomp_proj, join, side);
            }
        }
    }
}

void StripCompressShellsAggregate(LogicalProjection &decomp_proj,
                                  LogicalAggregate &agg,
                                  uint32_t &stripped_out) {
    if (agg.children.size() != 1u || !agg.children[0] || agg.grouping_sets.size() > 1u ||
        !agg.grouping_functions.empty()) {
        return;
    }

    bool any_agg_changed = false;

    // Subcase C1: Direct compression inside `agg.groups[g]` matched by decompress above `agg`.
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

    // Subcase C2: Child `compress_proj` below `agg` feeding bare group keys (never mutating
    // BoundAggregateExpression input types).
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

            // Must NOT be referenced by any aggregate function (or its filter / order_bys).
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

            // Must appear ONLY as bare top-level group key reference(s).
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

            // Every resulting group binding must only appear inside matching inverse decompress.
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
            TryElideIdentityChildProjection(decomp_proj, agg, 0u);
        }
    }
}

void RunStripCompressShellsPass(unique_ptr<LogicalOperator> &op, uint32_t &stripped_out, int depth) {
    if (!op || depth > 128) {
        return;
    }
    for (size_t i = 0u; i < op->children.size(); ++i) {
        RunStripCompressShellsPass(op->children[i], stripped_out, depth + 1);
    }

    if (op->type != LogicalOperatorType::LOGICAL_PROJECTION || op->children.size() != 1u ||
        !op->children[0]) {
        return;
    }

    LogicalProjection &decomp_proj = op->Cast<LogicalProjection>();
    LogicalOperator &mid_op = *op->children[0];
    switch (mid_op.type) {
    case LogicalOperatorType::LOGICAL_ORDER_BY:
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_DISTINCT:
        StripCompressShellsOrderTopNDistinct(decomp_proj, mid_op, stripped_out);
        break;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        StripCompressShellsComparisonJoin(decomp_proj, mid_op.Cast<LogicalComparisonJoin>(),
                                          stripped_out);
        break;
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
        StripCompressShellsAggregate(decomp_proj, mid_op.Cast<LogicalAggregate>(), stripped_out);
        break;
    default:
        break;
    }
}

// ============================================================================
// Pass 1.5: Fold Small CHUNK_GET (<= 64 rows) MARK/SEMI/ANTI Joins into IN Exprs
// ============================================================================

static const idx_t kMaxSmallChunkGetInRows = 64u;
static const size_t kMaxSmallInVarcharBytes = 64u;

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
        return cr.depth == 0 && allowed.find(PackBindingPostOpt(cr.binding)) != allowed.end();
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !ExprAllBindingsInSet(child, allowed)) {
            ok = false;
        }
    });
    return ok;
}

uint32_t CountBindingRefsPostOpt(const Expression &expr, const ColumnBinding &target) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        return (cr.depth == 0 && cr.binding == target) ? 1u : 0u;
    }
    uint32_t cnt = 0u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        cnt += CountBindingRefsPostOpt(child, target);
    });
    return cnt;
}

void ReplaceBindingWithExprCopyPostOpt(unique_ptr<Expression> &expr_ptr,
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
        ReplaceBindingWithExprCopyPostOpt(child, target, replacement);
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
        join.delim_flipped || !join.mark_types.empty() || OperatorExprsHaveUnsafeRefs(join)) {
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
        ExprHasBoundRefOrCorrelatedOrSubquery(*lhs_ptr)) {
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
        lhs_bset.insert(PackBindingPostOpt(lhs_bindings[i]));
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
        // Preserve exact SQL 3-valued MARK logic: require zero NULLs on RHS.
        if (out.has_null || out.non_null_values.empty()) {
            return false;
        }
    } else if (join.join_type == JoinType::ANTI) {
        // ANTI keeps LHS NULLs via (lhs IS NULL OR lhs NOT IN (...)); avoid duplicating complex LHS.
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
        if (ExprReferencesBinding(*op.expressions[i], target)) {
            return true;
        }
        if (op.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const BoundAggregateExpression &ba =
                op.expressions[i]->Cast<BoundAggregateExpression>();
            if (ba.filter && ExprReferencesBinding(*ba.filter, target)) {
                return true;
            }
            if (ba.order_bys) {
                for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
                    if (ba.order_bys->orders[o].expression &&
                        ExprReferencesBinding(*ba.order_bys->orders[o].expression, target)) {
                        return true;
                    }
                }
            }
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t g = 0u; g < agg.groups.size(); ++g) {
            if (agg.groups[g] && ExprReferencesBinding(*agg.groups[g], target)) {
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

    // If a PROJECTION or AGGREGATE sits directly over a LogicalFilter (with empty projection_map)
    // over a MARK join whose mark column is dead above the filter, populate the filter's
    // projection_map to drop the dead mark column so Case 1 can fold it cleanly.
    if ((op->type == LogicalOperatorType::LOGICAL_PROJECTION ||
         op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) &&
        op->children.size() == 1u && op->children[0] &&
        op->children[0]->type == LogicalOperatorType::LOGICAL_FILTER &&
        !OperatorExprsHaveUnsafeRefs(*op)) {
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
        op->children[0] && !OperatorExprsHaveUnsafeRefs(*op)) {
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
                    mark_refs += CountBindingRefsPostOpt(*flt.expressions[e], mark_binding);
                }
            }
            if (mark_refs == 0u || (mark_refs > 1u && !ex.lhs_is_simple)) {
                break;
            }
            unique_ptr<Expression> in_expr = BuildSmallInOperatorExpr(
                *ex.lhs_expr, ex.non_null_values, ExpressionType::COMPARE_IN);
            for (size_t e = 0u; e < flt.expressions.size(); ++e) {
                ReplaceBindingWithExprCopyPostOpt(flt.expressions[e], mark_binding, *in_expr);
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

        // Merge a newly folded child SEMI/ANTI LogicalFilter into parent LogicalFilter so
        // store-scan fusion evaluates all conjuncts in a single GPU scan pass.
        if (child0_became_filter && flt.children[0] &&
            flt.children[0]->type == LogicalOperatorType::LOGICAL_FILTER &&
            !OperatorExprsHaveUnsafeRefs(*flt.children[0])) {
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

    // Case 2: LOGICAL_PROJECTION above MARK join(s) (inlines COMPARE_IN directly into select list).
    if (op->type == LogicalOperatorType::LOGICAL_PROJECTION && op->children.size() == 1u &&
        op->children[0] && !OperatorExprsHaveUnsafeRefs(*op)) {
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
                    mark_refs += CountBindingRefsPostOpt(*proj.expressions[e], mark_binding);
                }
            }
            if (mark_refs == 0u || (mark_refs > 1u && !ex.lhs_is_simple)) {
                break;
            }
            unique_ptr<Expression> in_expr = BuildSmallInOperatorExpr(
                *ex.lhs_expr, ex.non_null_values, ExpressionType::COMPARE_IN);
            for (size_t e = 0u; e < proj.expressions.size(); ++e) {
                ReplaceBindingWithExprCopyPostOpt(proj.expressions[e], mark_binding, *in_expr);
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

// ============================================================================
// Pass 2: GPU-Cost-Guided Join Reordering (Smaller Build Side on Right)
// ============================================================================

bool TryFlipJoinComparison(ExpressionType cmp, ExpressionType &out_flipped) {
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOTEQUAL:
    case ExpressionType::COMPARE_DISTINCT_FROM:
    case ExpressionType::COMPARE_NOT_DISTINCT_FROM:
        out_flipped = cmp;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        out_flipped = ExpressionType::COMPARE_GREATERTHAN;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        out_flipped = ExpressionType::COMPARE_GREATERTHANOREQUALTO;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        out_flipped = ExpressionType::COMPARE_LESSTHAN;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        out_flipped = ExpressionType::COMPARE_LESSTHANOREQUALTO;
        return true;
    default:
        return false;
    }
}

uint64_t EstimateLogicalCardForJoin(ClientContext &context, LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        const LogicalGet &get = op.Cast<LogicalGet>();
        if (get.has_estimated_cardinality && get.estimated_cardinality > 0u) {
            return static_cast<uint64_t>(get.estimated_cardinality);
        }
        if (get.bind_data) {
            std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(get.bind_data.get());
            if (tz) {
                return tz->total_rows();
            }
        }
    }
    if (op.has_estimated_cardinality) {
        return static_cast<uint64_t>(op.estimated_cardinality);
    }
    return static_cast<uint64_t>(op.EstimateCardinality(context));
}

uint32_t EstimateLogicalRowWidthBytes(LogicalOperator &op) {
    op.ResolveOperatorTypes();
    if (op.types.empty()) {
        return 8u;
    }
    uint64_t bytes = 0ULL;
    for (size_t i = 0u; i < op.types.size(); ++i) {
        const LogicalType &lt = op.types[i];
        if (lt.id() == LogicalTypeId::VARCHAR || lt.id() == LogicalTypeId::BLOB) {
            bytes += 24ULL;
        } else {
            const idx_t sz = GetTypeIdSize(lt.InternalType());
            bytes += (sz > 0) ? static_cast<uint64_t>(sz) : 8ULL;
        }
    }
    return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(4ULL, bytes), 65536ULL));
}

void RunGpuJoinReorderingPass(ClientContext &context,
                              LogicalOperator &op,
                              const GpuHardwareCostProfile &hw,
                              bool order_matters,
                              uint32_t &joins_reordered_out,
                              int depth) {
    if (depth > 128) {
        return;
    }

    // Determine whether each child's positional output column order matters to `op` or ancestors.
    const bool has_unsafe_refs = OperatorExprsHaveUnsafeRefs(op);
    std::vector<bool> child_order_matters(op.children.size(), true);

    switch (op.type) {
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
        // PROJECTION and AGGREGATE resolve inputs purely by ColumnBinding when free of BOUND_REF.
        if (!has_unsafe_refs && !child_order_matters.empty()) {
            child_order_matters[0] = false;
        }
        break;
    case LogicalOperatorType::LOGICAL_FILTER: {
        const LogicalFilter &flt = op.Cast<LogicalFilter>();
        if (!has_unsafe_refs && flt.projection_map.empty() && !child_order_matters.empty()) {
            child_order_matters[0] = order_matters;
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        if (!has_unsafe_refs && ord.projection_map.empty() && !child_order_matters.empty()) {
            child_order_matters[0] = order_matters;
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_LIMIT:
        if (!has_unsafe_refs && !child_order_matters.empty()) {
            child_order_matters[0] = order_matters;
        }
        break;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN: {
        const LogicalJoin &lj = static_cast<const LogicalJoin &>(op);
        if (!has_unsafe_refs && child_order_matters.size() == 2u) {
            child_order_matters[0] = lj.left_projection_map.empty() ? order_matters : true;
            child_order_matters[1] = lj.right_projection_map.empty() ? order_matters : true;
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        if (!has_unsafe_refs && child_order_matters.size() == 2u) {
            child_order_matters[0] = order_matters;
            child_order_matters[1] = order_matters;
        }
        break;
    default:
        // Set operations, CTEs, Window, Distinct, Root: keep child positional order intact.
        break;
    }

    for (size_t i = 0u; i < op.children.size(); ++i) {
        if (op.children[i]) {
            RunGpuJoinReorderingPass(context, *op.children[i], hw, child_order_matters[i],
                                     joins_reordered_out, depth + 1);
        }
    }

    if (order_matters || op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return;
    }

    LogicalComparisonJoin &join = op.Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.delim_flipped ||
        !join.duplicate_eliminated_columns.empty() || join.children.size() != 2u ||
        !join.children[0] || !join.children[1] || join.conditions.empty() || has_unsafe_refs) {
        return;
    }

    std::vector<ExpressionType> flipped_cmps;
    flipped_cmps.reserve(join.conditions.size());
    for (size_t k = 0u; k < join.conditions.size(); ++k) {
        if (!join.conditions[k].left || !join.conditions[k].right) {
            return;
        }
        ExpressionType flipped = ExpressionType::COMPARE_EQUAL;
        if (!TryFlipJoinComparison(join.conditions[k].comparison, flipped)) {
            return;
        }
        flipped_cmps.push_back(flipped);
    }

    const uint64_t left_rows = EstimateLogicalCardForJoin(context, *join.children[0]);
    const uint64_t right_rows = EstimateLogicalCardForJoin(context, *join.children[1]);
    const uint32_t left_width = EstimateLogicalRowWidthBytes(*join.children[0]);
    const uint32_t right_width = EstimateLogicalRowWidthBytes(*join.children[1]);

    if (!ShouldSwapJoinBuildSideForGpu(hw, left_rows, right_rows, left_width, right_width,
                                       static_cast<uint32_t>(join.conditions.size()))) {
        return;
    }

    // Swap children, projection maps, condition sides + operators, and join_stats; clear stale pushdown.
    std::swap(join.children[0], join.children[1]);
    std::swap(join.left_projection_map, join.right_projection_map);
    for (size_t k = 0u; k < join.conditions.size(); ++k) {
        std::swap(join.conditions[k].left, join.conditions[k].right);
        join.conditions[k].comparison = flipped_cmps[k];
    }
    if (join.join_stats.size() == join.conditions.size() * 2u) {
        for (size_t k = 0u; k < join.conditions.size(); ++k) {
            std::swap(join.join_stats[k * 2u], join.join_stats[k * 2u + 1u]);
        }
    } else {
        join.join_stats.clear();
    }
    join.filter_pushdown.reset();
    join.types.clear();
    join.ResolveOperatorTypes();
    ++joins_reordered_out;
}

// ============================================================================
// ExecNode Tree Annotation Pass (VRAM, Star ZeroMat, SIP, DAG CTE, Plan CSE)
// ============================================================================

bool IsStarEquiJoinNode(const ExecNode &node) {
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty() ||
        node.join_predicate != nullptr) {
        return false;
    }
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const ExpressionType cmp = node.join_conditions[i].comparison;
        if (cmp != ExpressionType::COMPARE_EQUAL &&
            cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return false;
        }
    }
    switch (node.join_type) {
    case JoinType::INNER:
    case JoinType::SEMI:
    case JoinType::RIGHT_SEMI:
    case JoinType::ANTI:
    case JoinType::RIGHT_ANTI:
    case JoinType::LEFT:
    case JoinType::RIGHT:
    case JoinType::MARK:
        return true;
    default:
        return false;
    }
}

uint64_t QuickExecRows(const ExecNode &node, int depth) {
    if (depth > 32) {
        return 65536ULL;
    }
    if (node.kind == ExecNodeKind::EMPTY_RESULT) {
        return 0ULL;
    }
    if (node.kind == ExecNodeKind::DUMMY_SCAN) {
        return 1ULL;
    }
    if (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL) {
        return node.estimated_cardinality;
    }
    if (node.kind == ExecNodeKind::SEQ_SCAN && node.bind_data) {
        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(node.bind_data.get());
        if (tz) {
            return tz->total_rows();
        }
    }
    if (node.kind == ExecNodeKind::AGGREGATE && node.groups.empty() && !node.has_grouping_sets) {
        return 1ULL;
    }
    if (!node.children.empty() && node.children[0]) {
        return QuickExecRows(*node.children[0], depth + 1);
    }
    return 65536ULL;
}

bool ShouldMarkStarZeroMatOnAgg(const GpuHardwareCostProfile &hw, const ExecNode &agg_node) {
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0]) {
        return false;
    }
    const ExecNode *cur = agg_node.children[0].get();
    for (int hop = 0; hop < 4 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                      cur->children.size() == 1u && cur->children[0];
         ++hop) {
        cur = cur->children[0].get();
    }
    if (!cur || !IsStarEquiJoinNode(*cur)) {
        return false;
    }

    uint32_t dim_joins = 0u;
    uint64_t total_build_rows = 0ULL;
    const ExecNode *probe_leaf = nullptr;
    while (cur != nullptr && dim_joins < 8u && IsStarEquiJoinNode(*cur)) {
        const ExecNode *lhs = cur->children[0].get();
        const ExecNode *rhs = cur->children[1].get();
        const uint64_t l_rows = QuickExecRows(*lhs, 0);
        const uint64_t r_rows = QuickExecRows(*rhs, 0);

        bool build_is_left = false;
        if (cur->join_type == JoinType::RIGHT_SEMI || cur->join_type == JoinType::RIGHT_ANTI ||
            cur->join_type == JoinType::RIGHT) {
            build_is_left = true;
        } else if (cur->join_type == JoinType::INNER) {
            const bool lhs_join = IsStarEquiJoinNode(*lhs);
            const bool rhs_join = IsStarEquiJoinNode(*rhs);
            if (rhs_join && !lhs_join) {
                build_is_left = true;
            } else if (!lhs_join && !rhs_join && l_rows < r_rows) {
                build_is_left = true;
            }
        }

        const uint64_t b_rows = build_is_left ? l_rows : r_rows;
        total_build_rows += b_rows;
        ++dim_joins;
        probe_leaf = build_is_left ? rhs : lhs;

        const ExecNode *next = probe_leaf;
        while (next != nullptr && next->kind == ExecNodeKind::PROJECTION &&
               next->children.size() == 1u && next->children[0]) {
            next = next->children[0].get();
        }
        cur = next;
    }
    if (dim_joins == 0u || probe_leaf == nullptr) {
        return false;
    }
    return EvaluateStarZeroMatBenefit(hw, QuickExecRows(*probe_leaf, 0), total_build_rows,
                                      dim_joins);
}

bool ShouldMarkSipOnJoin(const GpuHardwareCostProfile &hw, const ExecNode &join_node) {
    if (join_node.kind != ExecNodeKind::COMPARISON_JOIN || join_node.children.size() != 2u ||
        !join_node.children[0] || !join_node.children[1] || join_node.join_conditions.empty()) {
        return false;
    }
    if (join_node.join_type != JoinType::INNER && join_node.join_type != JoinType::SEMI &&
        join_node.join_type != JoinType::RIGHT_SEMI && join_node.join_type != JoinType::RIGHT) {
        return false;
    }
    bool has_equi = false;
    for (size_t i = 0u; i < join_node.join_conditions.size(); ++i) {
        const ExpressionType cmp = join_node.join_conditions[i].comparison;
        if (cmp == ExpressionType::COMPARE_EQUAL ||
            cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            has_equi = true;
            break;
        }
    }
    if (!has_equi) {
        return false;
    }
    const uint64_t l_rows = QuickExecRows(*join_node.children[0], 0);
    const uint64_t r_rows = QuickExecRows(*join_node.children[1], 0);
    uint64_t build_rows = r_rows;
    uint64_t probe_rows = l_rows;
    if (join_node.join_type == JoinType::RIGHT || join_node.join_type == JoinType::RIGHT_SEMI) {
        build_rows = l_rows;
        probe_rows = r_rows;
    } else if (join_node.join_type == JoinType::INNER && l_rows < r_rows) {
        build_rows = l_rows;
        probe_rows = r_rows;
    }
    return EvaluateSipPushdownBenefit(hw, build_rows, probe_rows);
}

void CollectCseKeysInExprList(const vector<unique_ptr<Expression>> &exprs,
                              std::unordered_map<uint64_t, uint32_t> &key_counts) {
    for (size_t i = 0u; i < exprs.size(); ++i) {
        if (!exprs[i]) {
            continue;
        }
        const uint64_t k = ComputePlanScopedExprCseKey(*exprs[i]);
        if (k != 0ULL) {
            ++key_counts[k];
        }
    }
}

void AnnotateExecTreeRecursive(ExecNode &node,
                               int32_t device_id,
                               const GpuHardwareCostProfile &hw,
                               const DagCtePlanSummary &dag_summary,
                               bool spec_disabled,
                               GpuPostOptStats &stats,
                               int depth) {
    if (depth > 128) {
        return;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            AnnotateExecTreeRecursive(*node.children[c], device_id, hw, dag_summary,
                                      spec_disabled, stats, depth + 1);
        }
    }

    const GpuCostEstimate est = EstimateExecTreeGpuCost(node, device_id);
    node.opt_estimated_vram_bytes = est.estimated_vram_bytes;

    node.opt_prefer_zeromat_star = false;
    if (!spec_disabled && node.kind == ExecNodeKind::AGGREGATE &&
        ShouldMarkStarZeroMatOnAgg(hw, node)) {
        node.opt_prefer_zeromat_star = true;
        ++stats.star_zeromat_marked;
    }
    node.opt_prefer_sip_pushdown = false;
    if (!spec_disabled && node.kind == ExecNodeKind::COMPARISON_JOIN &&
        ShouldMarkSipOnJoin(hw, node)) {
        node.opt_prefer_sip_pushdown = true;
        ++stats.sip_pushdowns_marked;
    }

    std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator dit =
        dag_summary.bindings.find(&node);
    if (dit != dag_summary.bindings.end() && dit->second.group_key != 0ULL) {
        node.opt_dag_cte_key = dit->second.group_key;
        ++stats.dag_cte_shared_nodes;
    }

    // Count intra-operator & cross-expression CSE duplicates on this node's input scope.
    if (node.kind == ExecNodeKind::PROJECTION || node.kind == ExecNodeKind::FILTER ||
        node.kind == ExecNodeKind::AGGREGATE || node.kind == ExecNodeKind::WINDOW) {
        std::unordered_map<uint64_t, uint32_t> counts;
        if (node.kind == ExecNodeKind::AGGREGATE) {
            CollectCseKeysInExprList(node.groups, counts);
            for (size_t a = 0u; a < node.expressions.size(); ++a) {
                if (node.expressions[a] &&
                    node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                    const BoundAggregateExpression &ba =
                        node.expressions[a]->Cast<BoundAggregateExpression>();
                    CollectCseKeysInExprList(ba.children, counts);
                }
            }
        } else if (node.kind == ExecNodeKind::WINDOW) {
            for (size_t w = 0u; w < node.expressions.size(); ++w) {
                if (node.expressions[w] &&
                    node.expressions[w]->GetExpressionClass() == ExpressionClass::BOUND_WINDOW) {
                    const BoundWindowExpression &bw =
                        node.expressions[w]->Cast<BoundWindowExpression>();
                    CollectCseKeysInExprList(bw.partitions, counts);
                    CollectCseKeysInExprList(bw.children, counts);
                }
            }
        } else {
            CollectCseKeysInExprList(node.expressions, counts);
        }
        for (std::unordered_map<uint64_t, uint32_t>::const_iterator it = counts.begin();
             it != counts.end(); ++it) {
            if (it->second >= 2u) {
                stats.cse_subexprs_deduped += (it->second - 1u);
            }
        }
    }
}

bool ExprMayThrowForProjCollapse(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = expr.Cast<BoundCastExpression>();
        if (!bc.try_cast && bc.child && bc.return_type != bc.child->return_type) {
            if (bc.CanThrow()) {
                return true;
            }
        }
        return bc.child && ExprMayThrowForProjCollapse(*bc.child);
    }
    if (expr.CanThrow()) {
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const std::string lname =
            StringUtil::Lower(expr.Cast<BoundFunctionExpression>().function.name);
        if (lname == "/" || lname == "//" || lname == "%" || lname == "div" || lname == "mod" ||
            lname == "fdiv" || lname == "fmod" || lname == "pow" || lname == "power" ||
            lname == "sqrt" || lname == "ln" || lname == "log" || lname == "log2" ||
            lname == "log10" || lname == "error" || lname == "strptime") {
            return true;
        }
    }
    bool risky = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!risky && ExprMayThrowForProjCollapse(child)) {
            risky = true;
        }
    });
    return risky;
}

bool IsTrivialZeroCostProjExpr(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().depth == 0;
    }
    return false;
}

bool AnalyzeOuterProjRefsToInner(const Expression &expr, idx_t inner_tbl_idx,
                                 const vector<unique_ptr<Expression>> &inner_exprs,
                                 bool in_cond_branch, std::vector<uint32_t> &ref_counts,
                                 std::vector<uint8_t> &ref_in_cond) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_REF) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || cr.binding.table_index != inner_tbl_idx ||
            cr.binding.column_index >= inner_exprs.size() ||
            !inner_exprs[cr.binding.column_index] ||
            cr.return_type != inner_exprs[cr.binding.column_index]->return_type) {
            return false;
        }
        const size_t s = static_cast<size_t>(cr.binding.column_index);
        ++ref_counts[s];
        if (in_cond_branch) {
            ref_in_cond[s] = 1u;
        }
        return true;
    }
    const bool child_cond =
        in_cond_branch || cls == ExpressionClass::BOUND_CASE ||
        cls == ExpressionClass::BOUND_CONJUNCTION ||
        (cls == ExpressionClass::BOUND_OPERATOR &&
         (expr.GetExpressionType() == ExpressionType::OPERATOR_COALESCE ||
          expr.GetExpressionType() == ExpressionType::OPERATOR_NULLIF));
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !AnalyzeOuterProjRefsToInner(child, inner_tbl_idx, inner_exprs, child_cond,
                                               ref_counts, ref_in_cond)) {
            ok = false;
        }
    });
    return ok;
}

void SubstituteInnerProjIntoOuterExpr(unique_ptr<Expression> &expr_ptr, idx_t inner_tbl_idx,
                                      const vector<unique_ptr<Expression>> &inner_exprs,
                                      bool preserve_alias) {
    if (!expr_ptr) {
        return;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth == 0 && cr.binding.table_index == inner_tbl_idx &&
            cr.binding.column_index < inner_exprs.size() &&
            inner_exprs[cr.binding.column_index]) {
            const std::string saved_alias = expr_ptr->alias;
            expr_ptr = inner_exprs[cr.binding.column_index]->Copy();
            if (preserve_alias && !saved_alias.empty()) {
                expr_ptr->alias = saved_alias;
            }
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        SubstituteInnerProjIntoOuterExpr(child, inner_tbl_idx, inner_exprs, false);
    });
}

void ReplaceSingleInnerBindingInExpr(unique_ptr<Expression> &expr_ptr, idx_t inner_tbl,
                                     idx_t target_col, const Expression &replacement,
                                     bool preserve_alias) {
    if (!expr_ptr) return;
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth == 0 && cr.binding.table_index == inner_tbl &&
            cr.binding.column_index == target_col) {
            const std::string saved_alias = expr_ptr->alias;
            expr_ptr = replacement.Copy();
            if (preserve_alias && !saved_alias.empty()) {
                expr_ptr->alias = saved_alias;
            }
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        ReplaceSingleInnerBindingInExpr(child, inner_tbl, target_col, replacement, false);
    });
}

void InlineHoistedUhugeintBitCastWrappers(unique_ptr<LogicalOperator> &op, int depth) {
    if (!op || depth > 128) return;
    for (size_t c = 0u; c < op->children.size(); ++c) {
        InlineHoistedUhugeintBitCastWrappers(op->children[c], depth + 1);
    }
    if (op->type != LogicalOperatorType::LOGICAL_PROJECTION || op->children.size() != 1u ||
        !op->children[0] || op->children[0]->type != LogicalOperatorType::LOGICAL_PROJECTION) {
        return;
    }
    LogicalProjection &outer = op->Cast<LogicalProjection>();
    LogicalProjection &inner = outer.children[0]->Cast<LogicalProjection>();
    bool changed = false;
    for (size_t s = 0u; s < inner.expressions.size(); ++s) {
        const Expression *e = inner.expressions[s].get();
        if (!e || e->GetExpressionClass() != ExpressionClass::BOUND_CAST ||
            e->return_type.id() != LogicalTypeId::VARCHAR) {
            continue;
        }
        const BoundCastExpression &cv = e->Cast<BoundCastExpression>();
        if (cv.try_cast || !cv.child ||
            cv.child->GetExpressionClass() != ExpressionClass::BOUND_CAST ||
            cv.child->return_type.id() != LogicalTypeId::BIT) {
            continue;
        }
        const BoundCastExpression &cb = cv.child->Cast<BoundCastExpression>();
        if (cb.try_cast || !cb.child || cb.child->return_type.id() != LogicalTypeId::UHUGEINT ||
            cb.child->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        const BoundColumnRefExpression &u_ref = cb.child->Cast<BoundColumnRefExpression>();
        if (u_ref.depth != 0) continue;

        // Find or append u_ref in `inner` so outer can reference it without shifting indices.
        idx_t inner_u_idx = DConstants::INVALID_INDEX;
        for (size_t j = 0u; j < inner.expressions.size(); ++j) {
            if (j == s || !inner.expressions[j]) continue;
            if (inner.expressions[j]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &jr =
                    inner.expressions[j]->Cast<BoundColumnRefExpression>();
                if (jr.depth == 0 && jr.binding == u_ref.binding &&
                    jr.return_type == u_ref.return_type) {
                    inner_u_idx = static_cast<idx_t>(j);
                    break;
                }
            }
        }
        if (inner_u_idx == DConstants::INVALID_INDEX) {
            inner_u_idx = static_cast<idx_t>(inner.expressions.size());
            inner.expressions.push_back(u_ref.Copy());
        }
        unique_ptr<Expression> to_vchar = inner.expressions[s]->Copy();
        to_vchar->Cast<BoundCastExpression>().child->Cast<BoundCastExpression>().child =
            make_uniq<BoundColumnRefExpression>(
                u_ref.return_type, ColumnBinding(inner.table_index, inner_u_idx));

        for (size_t i = 0u; i < outer.expressions.size(); ++i) {
            ReplaceSingleInnerBindingInExpr(outer.expressions[i], inner.table_index,
                                            static_cast<idx_t>(s), *to_vchar, true);
        }
        inner.expressions[s] = make_uniq<BoundConstantExpression>(Value::INTEGER(0));
        changed = true;
    }
    if (changed) {
        inner.types.clear();
        inner.ResolveOperatorTypes();
        outer.types.clear();
        outer.ResolveOperatorTypes();
    }
}

// Collapses consecutive LOGICAL_PROJECTION -> LOGICAL_PROJECTION chains into a single projection
// whenever doing so preserves exact SQL evaluation, volatility, error semantics, and avoids
// duplicating non-trivial inner expressions. Keeps AGGREGATE -> PROJECTION* -> SEQ_SCAN fusible.
void CollapseTrivialStackedProjections(unique_ptr<LogicalOperator> &op, uint32_t &collapsed_out,
                                       int depth) {
    if (!op || depth > 128) {
        return;
    }
    for (size_t c = 0u; c < op->children.size(); ++c) {
        CollapseTrivialStackedProjections(op->children[c], collapsed_out, depth + 1);
    }

    while (op->type == LogicalOperatorType::LOGICAL_PROJECTION && op->children.size() == 1u &&
           op->children[0] && op->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        LogicalProjection &outer = op->Cast<LogicalProjection>();
        LogicalProjection &inner = outer.children[0]->Cast<LogicalProjection>();
        if (inner.children.size() != 1u || !inner.children[0] ||
            OperatorExprsHaveUnsafeRefs(outer) || OperatorExprsHaveUnsafeRefs(inner)) {
            break;
        }
        const size_t n_inner = inner.expressions.size();
        std::vector<uint32_t> ref_counts(n_inner, 0u);
        std::vector<uint8_t> ref_in_cond(n_inner, 0u);
        bool can_collapse = true;
        for (size_t i = 0u; i < outer.expressions.size(); ++i) {
            if (!outer.expressions[i] ||
                !AnalyzeOuterProjRefsToInner(*outer.expressions[i], inner.table_index,
                                             inner.expressions, false, ref_counts, ref_in_cond)) {
                can_collapse = false;
                break;
            }
        }
        for (size_t s = 0u; can_collapse && s < n_inner; ++s) {
            if (!inner.expressions[s] || inner.expressions[s]->IsVolatile() ||
                inner.expressions[s]->HasSubquery()) {
                can_collapse = false;
                break;
            }
            if (ref_counts[s] == 0u) {
                if (ExprMayThrowForProjCollapse(*inner.expressions[s])) {
                    can_collapse = false;
                    break;
                }
            } else if (ref_counts[s] >= 2u) {
                bool allow_dup = IsTrivialZeroCostProjExpr(*inner.expressions[s]);
                if (!allow_dup && inner.expressions[s]->GetExpressionClass() ==
                                      ExpressionClass::BOUND_FUNCTION &&
                    inner.expressions[s]->return_type.id() == LogicalTypeId::LIST &&
                    !ExprMayThrowForProjCollapse(*inner.expressions[s])) {
                    const BoundFunctionExpression &bf =
                        inner.expressions[s]->Cast<BoundFunctionExpression>();
                    const std::string fn_l = StringUtil::Lower(bf.function.name);
                    if ((fn_l == "string_split" || fn_l == "str_split" ||
                         fn_l == "string_to_array" || fn_l == "split" ||
                         fn_l == "string_split_regex" || fn_l == "str_split_regex" ||
                         fn_l == "regexp_split_to_array" || fn_l == "regexp_extract_all" ||
                         fn_l == "parse_path") &&
                        !bf.children.empty() && bf.children[0] &&
                        bf.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
                        allow_dup = true;
                    }
                }
                if (!allow_dup &&
                    inner.expressions[s]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
                    !ExprMayThrowForProjCollapse(*inner.expressions[s])) {
                    const BoundFunctionExpression &bf =
                        inner.expressions[s]->Cast<BoundFunctionExpression>();
                    if (StringUtil::Lower(bf.function.name) == "md5_number" &&
                        bf.children.size() == 1u && bf.children[0]) {
                        allow_dup = true;
                    }
                }
                if (!allow_dup &&
                    inner.expressions[s]->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
                    inner.expressions[s]->return_type.id() == LogicalTypeId::VARCHAR) {
                    const BoundCastExpression &cv =
                        inner.expressions[s]->Cast<BoundCastExpression>();
                    if (!cv.try_cast && cv.child &&
                        cv.child->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
                        cv.child->return_type.id() == LogicalTypeId::BIT) {
                        const BoundCastExpression &cb = cv.child->Cast<BoundCastExpression>();
                        if (!cb.try_cast && cb.child &&
                            cb.child->return_type.id() == LogicalTypeId::UHUGEINT) {
                            allow_dup = true;
                        }
                    }
                }
                if (!allow_dup) {
                    can_collapse = false;
                    break;
                }
            } else if (ref_in_cond[s] != 0u &&
                       ExprMayThrowForProjCollapse(*inner.expressions[s])) {
                can_collapse = false;
                break;
            }
        }
        if (!can_collapse) {
            break;
        }
        for (size_t i = 0u; i < outer.expressions.size(); ++i) {
            SubstituteInnerProjIntoOuterExpr(outer.expressions[i], inner.table_index,
                                             inner.expressions, true);
        }
        unique_ptr<LogicalOperator> grand_child = std::move(inner.children[0]);
        outer.children[0] = std::move(grand_child);
        outer.types.clear();
        outer.ResolveOperatorTypes();
        ++collapsed_out;
    }
}

} // namespace

void RunGpuPostOptimizer(ClientContext &context,
                         unique_ptr<LogicalOperator> &plan,
                         int32_t device_id,
                         GpuPostOptStats *stats_out) {
    GpuPostOptStats local_stats;
    if (!plan || IsPostOptDisabledByEnv()) {
        if (stats_out != nullptr) {
            *stats_out = local_stats;
        }
        return;
    }

    plan->ResolveOperatorTypes();

    // Pass 1: Strip CPU-only DuckDB __internal_compress_* / __internal_decompress_* shells.
    RunStripCompressShellsPass(plan, local_stats.compress_shells_stripped, 0);

    // Pass 1.5: Fold small CHUNK_GET (<= 64 rows) MARK/SEMI/ANTI equi-joins into IN/NOT IN exprs.
    bool root_became_filter = false;
    FoldSmallChunkGetMarkSemiToInExpr(plan, local_stats.small_in_joins_folded, root_became_filter,
                                      0);

    // Pass 1.7: Selectively inline CSE-hoisted BIT / UHUGEINT->BIT->VARCHAR wrappers (from
    // md5_number_lower/upper) and zero-mat LIST(VARCHAR) producers (string_split, regex split,
    // regexp_extract_all, parse_path) across PROJECTION / AGGREGATE / FILTER / ORDER_BY / TOP_N.
    gpu_cse_detail::InlineGpuCseHoistedExprs(plan, 0);
    InlineHoistedUhugeintBitCastWrappers(plan, 0);

    // Pass 1.75: Collapse safe stacked PROJECTION chains so GPU pipeline fusion stays intact.
    CollapseTrivialStackedProjections(plan, local_stats.projections_collapsed, 0);
    gpu_cse_detail::InlineGpuCseHoistedExprs(plan, 0);

    // Pass 2: GPU-cost-guided join reordering (place smaller/cheaper build side on RHS).
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(device_id);
    RunGpuJoinReorderingPass(context, *plan, hw, true, local_stats.joins_reordered, 0);

    plan->ResolveOperatorTypes();

    if (stats_out != nullptr) {
        *stats_out = local_stats;
    }
}

void RunExecTreePostOptimizer(ExecNode &root,
                              int32_t device_id,
                              GpuPostOptStats *stats_out,
                              bool disable_specializations,
                              const std::string &forced_variant) {
    GpuPostOptStats local_stats;
    if (IsPostOptDisabledByEnv()) {
        if (stats_out != nullptr) {
            *stats_out = local_stats;
        }
        return;
    }

    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(device_id);
    const DagCtePlanSummary dag_summary = AnalyzeExecTreeForDagCte(root);
    const bool eff_disable_spec = disable_specializations ||
                                  IsTenzzaSpecializationsDisabledEnv() ||
                                  IsNativeDisableSpecializationsThreadActive();
    AnnotateExecTreeRecursive(root, device_id, hw, dag_summary, eff_disable_spec, local_stats, 0);

    GpuFusionBoundaryStats fb_stats;
    RunGpuFusionBoundaryPlanner(root, hw, dag_summary, eff_disable_spec, forced_variant, &fb_stats);
    local_stats.pipeline_stages_sliced = fb_stats.pipeline_stages_sliced;
    local_stats.fusion_boundaries_classified =
        fb_stats.fusion_join_probe_agg + fb_stats.fusion_scan_expr_topn +
        fb_stats.fusion_whole_stage_e5_jit + fb_stats.fusion_lean_aot;
    local_stats.dict_demand_nodes_annotated = fb_stats.dict_demand_nodes_annotated;

    if (stats_out != nullptr) {
        *stats_out = local_stats;
    }
}

} // namespace tenzza
} // namespace duckdb
