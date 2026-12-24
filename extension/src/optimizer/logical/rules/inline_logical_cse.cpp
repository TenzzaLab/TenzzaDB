// SPDX-License-Identifier: Apache-2.0
// Logical Rule 5: InlineLogicalCse
// Inlines CSE-hoisted BIT / UHUGEINT->BIT->VARCHAR wrappers and zero-mat
// LIST(VARCHAR) producers across PROJECTION / AGGREGATE / FILTER / ORDER_BY / TOP_N
// chains while preserving 100% of fail-closed throw-safety invariants.
// Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "planner/gpu_post_optimizer_cse.hpp"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

namespace {

void ReplaceSingleInnerBindingInExpr(unique_ptr<Expression> &expr_ptr, idx_t inner_tbl,
                                     idx_t target_col, const Expression &replacement,
                                     bool preserve_alias) {
    if (!expr_ptr) {
        return;
    }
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

void InlineHoistedUhugeintBitCastWrappers(unique_ptr<LogicalOperator> &op,
                                          uint32_t &inlined_out,
                                          int depth) {
    if (!op || depth > 128) {
        return;
    }
    for (size_t c = 0u; c < op->children.size(); ++c) {
        InlineHoistedUhugeintBitCastWrappers(op->children[c], inlined_out, depth + 1);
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
        if (u_ref.depth != 0) {
            continue;
        }

        idx_t inner_u_idx = DConstants::INVALID_INDEX;
        for (size_t j = 0u; j < inner.expressions.size(); ++j) {
            if (j == s || !inner.expressions[j]) {
                continue;
            }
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
        ++inlined_out;
    }
    if (changed) {
        inner.types.clear();
        inner.ResolveOperatorTypes();
        outer.types.clear();
        outer.ResolveOperatorTypes();
    }
}

class InlineLogicalCseRule : public LogicalRule {
public:
    explicit InlineLogicalCseRule(uint32_t *inlined_out) : inlined_out_(inlined_out) {}

    const char *Name() const override {
        return "InlineLogicalCse";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_inlined = 0u;
        gpu_cse_detail::InlineGpuCseHoistedExprs(plan, 0, &local_inlined);
        InlineHoistedUhugeintBitCastWrappers(plan, local_inlined, 0);
        if (inlined_out_ != nullptr) {
            *inlined_out_ += local_inlined;
        }
        if (local_inlined > 0u && plan) {
            plan->ResolveOperatorTypes();
        }
        return local_inlined > 0u;
    }

private:
    uint32_t *inlined_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeInlineLogicalCseRule(uint32_t *inlined_out) {
    return make_uniq<InlineLogicalCseRule>(inlined_out);
}

} // namespace tenzza
} // namespace duckdb
