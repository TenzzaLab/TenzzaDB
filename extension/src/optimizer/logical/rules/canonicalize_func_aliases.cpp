// SPDX-License-Identifier: Apache-2.0
// Logical Rule 1: CanonicalizeFuncAliases
// Normalizes DuckDB scalar, aggregate, and window function aliases in-place
// using `plan/func_alias_canonical.hpp` (e.g. len->length, substr->substring,
// starts_with->prefix) while preserving `count_star` != `count`,
// `sum_no_overflow` != `sum`, and NEVER mutating `LogicalGet::function.name`.
// Strictly idempotent. Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "plan/func_alias_canonical.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

namespace {

bool CanonicalizeExprRecursive(Expression &expr, uint32_t &rewritten_count) {
    bool changed = false;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string canonical = CanonicalFuncName(fn);
        if (fn.function.name != canonical) {
            fn.function.name = canonical;
            changed = true;
            ++rewritten_count;
        }
    } else if (cls == ExpressionClass::BOUND_AGGREGATE) {
        BoundAggregateExpression &agg = expr.Cast<BoundAggregateExpression>();
        const std::string canonical = CanonicalFuncName(agg);
        if (agg.function.name != canonical) {
            agg.function.name = canonical;
            changed = true;
            ++rewritten_count;
        }
    } else if (cls == ExpressionClass::BOUND_WINDOW) {
        BoundWindowExpression &win = expr.Cast<BoundWindowExpression>();
        if (win.aggregate) {
            const std::string canonical = CanonicalizeDuckDbFuncName(win.aggregate->name);
            if (win.aggregate->name != canonical) {
                win.aggregate->name = canonical;
                changed = true;
                ++rewritten_count;
            }
        }
    }

    ExpressionIterator::EnumerateChildren(expr, [&](unique_ptr<Expression> &child) {
        if (child && CanonicalizeExprRecursive(*child, rewritten_count)) {
            changed = true;
        }
    });
    return changed;
}

bool CanonicalizeOperatorRecursive(LogicalOperator &op, uint32_t &rewritten_count, int depth) {
    if (depth > 128) {
        return false;
    }
    bool changed = false;
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c] &&
            CanonicalizeOperatorRecursive(*op.children[c], rewritten_count, depth + 1)) {
            changed = true;
        }
    }

    // EnumerateExpressions visits all operator expression slots (expressions, groups,
    // orders, distinct_targets, join conditions/predicates, limit exprs) without ever
    // touching `LogicalGet::function.name`.
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (expr_ptr != nullptr && *expr_ptr &&
            CanonicalizeExprRecursive(**expr_ptr, rewritten_count)) {
            changed = true;
        }
    });
    return changed;
}

class CanonicalizeFuncAliasesRule : public LogicalRule {
public:
    explicit CanonicalizeFuncAliasesRule(uint32_t *rewritten_out)
        : rewritten_out_(rewritten_out) {}

    const char *Name() const override {
        return "CanonicalizeFuncAliases";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_count = 0u;
        const bool changed = CanonicalizeOperatorRecursive(*plan, local_count, 0);
        if (rewritten_out_ != nullptr) {
            *rewritten_out_ += local_count;
        }
        return changed;
    }

private:
    uint32_t *rewritten_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeCanonicalizeFuncAliasesRule(uint32_t *rewritten_out) {
    return make_uniq<CanonicalizeFuncAliasesRule>(rewritten_out);
}

} // namespace tenzza
} // namespace duckdb
