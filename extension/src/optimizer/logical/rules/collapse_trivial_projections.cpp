// SPDX-License-Identifier: Apache-2.0
// Logical Rule 6: CollapseTrivialProjections
// Collapses consecutive LOGICAL_PROJECTION -> LOGICAL_PROJECTION chains whenever
// doing so preserves exact SQL evaluation, volatility, and fail-closed throw safety
// (never dropping dead throwing inner slots or sinking throwing slots into
// conditional / OPERATOR_TRY branches). Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "plan/func_alias_canonical.hpp"
#include "planner/gpu_post_optimizer_cse.hpp"

#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool ExprHasUnsafeRefProj(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().depth != 0;
    }
    bool bad = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!bad && ExprHasUnsafeRefProj(child)) {
            bad = true;
        }
    });
    return bad;
}

bool OperatorHasUnsafeRefsProj(LogicalOperator &op) {
    bool bad = false;
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (!bad && expr_ptr != nullptr && *expr_ptr && ExprHasUnsafeRefProj(**expr_ptr)) {
            bad = true;
        }
    });
    return bad;
}

bool IsTrivialZeroCostProjExpr(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().depth == 0;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR &&
        (expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
         expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL)) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        return op.children.size() == 1u && op.children[0] &&
               IsTrivialZeroCostProjExpr(*op.children[0]);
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
          expr.GetExpressionType() == ExpressionType::OPERATOR_NULLIF ||
          expr.GetExpressionType() == ExpressionType::OPERATOR_TRY));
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

void CollapseTrivialStackedProjections(unique_ptr<LogicalOperator> &op,
                                       uint32_t &collapsed_out,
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
            OperatorHasUnsafeRefsProj(outer) || OperatorHasUnsafeRefsProj(inner)) {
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
                if (gpu_cse_detail::ExprMayThrowForCse(*inner.expressions[s])) {
                    can_collapse = false;
                    break;
                }
            } else if (ref_counts[s] >= 2u) {
                bool allow_dup = IsTrivialZeroCostProjExpr(*inner.expressions[s]);
                if (!allow_dup &&
                    inner.expressions[s]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
                    inner.expressions[s]->return_type.id() == LogicalTypeId::LIST &&
                    !gpu_cse_detail::ExprMayThrowForCse(*inner.expressions[s])) {
                    const BoundFunctionExpression &bf =
                        inner.expressions[s]->Cast<BoundFunctionExpression>();
                    const std::string fn_l = CanonicalFuncName(bf);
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
                    !gpu_cse_detail::ExprMayThrowForCse(*inner.expressions[s])) {
                    const BoundFunctionExpression &bf =
                        inner.expressions[s]->Cast<BoundFunctionExpression>();
                    if (CanonicalFuncName(bf) == "md5_number" &&
                        bf.children.size() == 1u && bf.children[0]) {
                        allow_dup = true;
                    }
                }
                if (!allow_dup &&
                    inner.expressions[s]->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
                    inner.expressions[s]->return_type.id() == LogicalTypeId::VARCHAR &&
                    !gpu_cse_detail::ExprMayThrowForCse(*inner.expressions[s])) {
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
                       gpu_cse_detail::ExprMayThrowForCse(*inner.expressions[s])) {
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

class CollapseTrivialProjectionsRule : public LogicalRule {
public:
    explicit CollapseTrivialProjectionsRule(uint32_t *collapsed_out)
        : collapsed_out_(collapsed_out) {}

    const char *Name() const override {
        return "CollapseTrivialProjections";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_collapsed = 0u;
        CollapseTrivialStackedProjections(plan, local_collapsed, 0);
        if (collapsed_out_ != nullptr) {
            *collapsed_out_ += local_collapsed;
        }
        if (local_collapsed > 0u && plan) {
            plan->ResolveOperatorTypes();
        }
        return local_collapsed > 0u;
    }

private:
    uint32_t *collapsed_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeCollapseTrivialProjectionsRule(uint32_t *collapsed_out) {
    return make_uniq<CollapseTrivialProjectionsRule>(collapsed_out);
}

} // namespace tenzza
} // namespace duckdb
