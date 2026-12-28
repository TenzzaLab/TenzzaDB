// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// Interval division changes are licensed under LicenseRef-MITNAR-1.0.
// Nullable interval parsing changes are licensed under LicenseRef-MITNAR-1.0.
// Original cast lowering from expr_eval_try_op.hpp: Apache-2.0.
// Interval operand planning and null-consumer changes: LicenseRef-MITNAR-1.0.
// Lower retry copies only. Ordinary expressions keep strict error reporting.
#pragma once

#include "plan/func_alias_canonical.hpp"
#include "plan/expr_exec_plan.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_compiler/condition_policy.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"

namespace duckdb {
namespace tenzza {
namespace nullable_operands {

inline unique_ptr<Expression> Unary(ExpressionType op, unique_ptr<Expression> input) {
    auto result = make_uniq<BoundOperatorExpression>(op, op == ExpressionType::OPERATOR_TRY
                                                        ? input->return_type : LogicalType::BOOLEAN);
    result->children.push_back(std::move(input));
    return result;
}

// Treat a NULL test on TRY_CAST as a parser result in its own right:
// missing input or invalid syntax is true, numeric failure is SQL NULL.
inline unique_ptr<Expression> PlanIntervalParse(const Expression &expr, IntervalParseOp &op) {
    const Expression *input = &expr;
    const auto type = expr.GetExpressionType();
    const bool test = type == ExpressionType::OPERATOR_IS_NULL ||
                      type == ExpressionType::OPERATOR_IS_NOT_NULL;
    if (test) {
        if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR) return nullptr;
        const auto &args = expr.Cast<BoundOperatorExpression>().children;
        if (args.size() != 1u || !args[0]) return nullptr;
        input = args[0].get();
    }
    if (!plan::detail::IsIntervalTextCast(*input)) return nullptr;
    const auto &cast = input->Cast<BoundCastExpression>();
    if (test && !cast.try_cast) return nullptr;
    const bool isolate = cast.child->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
                         condition_policy::NeedsActiveRows(*cast.child);
    if (test && isolate) return nullptr;
    op = !test ? IntervalParseOp::Value :
         type == ExpressionType::OPERATOR_IS_NULL ? IntervalParseOp::IsNull : IntervalParseOp::IsNotNull;
    auto source = cast.child->Copy();
    if (isolate) return Unary(ExpressionType::OPERATOR_TRY, std::move(source));
    return source;
}

inline bool HasIntervalOperand(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::INTERVAL) return true;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        for (const auto &arg : expr.Cast<BoundFunctionExpression>().children)
            if (arg->return_type.id() == LogicalTypeId::INTERVAL) return true;
    }
    return false;
}

// An interval crosses a program boundary (the value is encoded in two
// words). At a strict edge the child's row error can safely become NULL.
// Each new TRY owns the whole child, preserving its internal null consumers.
inline bool LowerStrictConversions(Expression &expr) {
    bool changed = false;
    const bool interval = HasIntervalOperand(expr);
    auto lower = [&](unique_ptr<Expression> &child) {
        // Isolate the whole input at a strict interval boundary, including
        // a selected CASE arm or COALESCE tail. Splitting a failed vector
        // into single rows would repeat the selection for every input.
        if ((interval || HasIntervalOperand(*child)) &&
            child->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
            condition_policy::NeedsActiveRows(*child)) {
            child = Unary(ExpressionType::OPERATOR_TRY, std::move(child));
            changed = true;
        } else {
            if (LowerStrictConversions(*child)) changed = true;
        }
    };
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        auto &cast = expr.Cast<BoundCastExpression>();
        cast.try_cast = true;
        changed = true;
        lower(cast.child);
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        auto &fn = expr.Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(fn) == "strptime" && fn.children.size() == 2u &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            (fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS)) {
            fn.function.name = "__tenzza_try_op_strptime";
            changed = true;
        }
        if (fn.function.null_handling == FunctionNullHandling::DEFAULT_NULL_HANDLING)
            for (auto &child : fn.children) lower(child);
    }
    return changed;
}

// The same extraction overload can be fallible on INTERVAL and total
// on TIMESTAMP. Scaling a timestamp to nanoseconds can still overflow.
inline bool InfallibleWrapper(const BoundFunctionExpression &fn, const std::string &name) {
    if (fn.children.size() != 1u) return false;
    if (plan::detail::IsIntervalExtractUnitFuncName(name)) {
        const auto src = fn.children[0]->return_type.id();
        if (src == LogicalTypeId::TIMESTAMP) return name != "epoch_ns";
        // Component extraction is bounded. Epoch units can overflow when
        // converting large day or month fields to one fixed-width count.
        return src == LogicalTypeId::INTERVAL && name != "epoch_ns" && name != "epoch_us" &&
               name != "epoch_ms" && name != "epoch";
    }
    return fn.function.errors == FunctionErrors::CANNOT_ERROR && !condition_policy::NeedsDeviceCheck(fn);
}

inline unique_ptr<Expression> NullableTest(const Expression &expr, ExpressionType test) {
    return Unary(test, Unary(ExpressionType::OPERATOR_TRY, expr.Copy()));
}

// For strict arithmetic, NULL can originate at a leaf or at a failed
// operation. A NULL sibling must not hide an error in another operand.
// Check every inner operation against the NULLs in its own subtree.
inline unique_ptr<Expression> InputNulls(const Expression &expr, vector<unique_ptr<Expression>> &guards,
                                         bool root, bool &has_interval) {
    const auto cls = expr.GetExpressionClass();
    if (expr.return_type.id() == LogicalTypeId::INTERVAL) has_interval = true;
    if ((!root || has_interval) && !condition_policy::NeedsActiveRows(expr))
        return Unary(ExpressionType::OPERATOR_IS_NULL, expr.Copy());
    unique_ptr<Expression> nulls;
    bool nullable_result = false;
    if (expr.GetExpressionType() == ExpressionType::OPERATOR_COALESCE) {
        // COALESCE is genuinely NULL only if every operand is genuinely
        // NULL. These probes contain their own error guards, so an unused
        // tail cannot raise an exception.
        for (const auto &arg : expr.Cast<BoundOperatorExpression>().children) {
            vector<unique_ptr<Expression>> inner;
            auto arg_null = InputNulls(*arg, inner, false, has_interval);
            if (!arg_null) return nullptr;
            for (auto &guard : inner)
                arg_null = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                                                std::move(arg_null), std::move(guard));
            if (!nulls) nulls = std::move(arg_null);
            else nulls = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                                              std::move(nulls), std::move(arg_null));
        }
        // A non-NULL result proves success even if an unselected tail
        // could have failed. Never export the tail's guards on their own.
        if (!root && nulls)
            guards.push_back(make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                nulls->Copy(), NullableTest(expr, ExpressionType::OPERATOR_IS_NOT_NULL)));
        return nulls;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr.Cast<BoundCastExpression>();
        nullable_result = cast.try_cast && !TimestampCastMayThrow(cast.child->return_type, cast.return_type);
        nulls = InputNulls(*cast.child, guards, false, has_interval);
        if (nulls && cast.try_cast && plan::detail::IsIntervalTextCast(cast)) {
            auto check = expr.Copy();
            auto &arg = check->Cast<BoundCastExpression>().child;
            if (arg->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
                condition_policy::NeedsActiveRows(*arg)) {
                arg = Unary(ExpressionType::OPERATOR_TRY, std::move(arg));
            }
            auto test = Unary(ExpressionType::OPERATOR_TRY, Unary(ExpressionType::OPERATOR_IS_NULL, std::move(check)));
            if (!root) guards.push_back(Unary(ExpressionType::OPERATOR_IS_NOT_NULL, test->Copy()));
            return test;
        }
    } else if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.null_handling != FunctionNullHandling::DEFAULT_NULL_HANDLING) return nullptr;
        const auto name = CanonicalFuncName(fn);
        const bool interval_division = name == "/" && fn.children.size() == 2u &&
            fn.return_type.id() == LogicalTypeId::INTERVAL &&
            fn.children[1]->return_type.id() == LogicalTypeId::DOUBLE;
        if (name != "+" && name != "-" && name != "*" && !interval_division &&
            !plan::detail::IsToIntervalFuncName(name)) {
            if (!InfallibleWrapper(fn, name)) return nullptr;
            nullable_result = true;
        }
        for (const auto &arg : fn.children) {
            auto arg_null = InputNulls(*arg, guards, false, has_interval);
            if (!arg_null) return nullptr;
            if (!nulls) nulls = std::move(arg_null);
            else nulls = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                                                              std::move(nulls), std::move(arg_null));
        }
        if (interval_division) {
            // Zero is a normal NULL even under a consumer such as COALESCE.
            // Errors while producing the denominator retain their own guards.
            auto zero = make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_EQUAL,
                Unary(ExpressionType::OPERATOR_TRY, fn.children[1]->Copy()),
                make_uniq<BoundConstantExpression>(Value::DOUBLE(0.0)));
            nulls = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                                                          std::move(nulls), std::move(zero));
        }
    }
    if (!nulls) return nullptr;
    // A total wrapper can produce a genuine NULL on valid input, e.g.
    // YEAR(infinity). Descendant guards still reject every failed child.
    if (nullable_result) return NullableTest(expr, ExpressionType::OPERATOR_IS_NULL);
    if (!root) {
        auto valid = NullableTest(expr, ExpressionType::OPERATOR_IS_NOT_NULL);
        guards.push_back(make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                                                              nulls->Copy(), std::move(valid)));
    }
    return nulls;
}

inline unique_ptr<Expression> GenuineIntervalNull(const Expression &expr) {
    if (expr.IsVolatile()) return nullptr;
    vector<unique_ptr<Expression>> guards;
    bool has_interval = false;
    auto nulls = InputNulls(expr, guards, true, has_interval);
    if (!nulls || !has_interval) return nullptr;
    for (auto &guard : guards)
        nulls = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                                     std::move(nulls), std::move(guard));
    return nulls;
}

// Preserve a failed operand as NULL even when the parent consumes an
// ordinary input NULL. Evaluate the COALESCE tail only for a genuine NULL.
inline unique_ptr<Expression> LowerSqlTryNullConsumer(const Expression &expr) {
    const auto type = expr.GetExpressionType();
    const bool coalesce = type == ExpressionType::OPERATOR_COALESCE;
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        (!coalesce && type != ExpressionType::OPERATOR_IS_NULL && type != ExpressionType::OPERATOR_IS_NOT_NULL))
        return nullptr;
    const auto &args = expr.Cast<BoundOperatorExpression>().children;
    if (args.size() < (coalesce ? 2u : 1u)) return nullptr;
    auto is_null = [](unique_ptr<Expression> arg) {
        return Unary(ExpressionType::OPERATOR_IS_NULL, std::move(arg));
    };
    unique_ptr<Expression> result;
    auto original_null = GenuineIntervalNull(*args[0]);
    if (original_null) {
        result = Unary(ExpressionType::OPERATOR_TRY, args[0]->Copy());
    } else {
        if (args[0]->GetExpressionClass() != ExpressionClass::BOUND_CAST) return nullptr;
        result = args[0]->Copy();
        Expression *source = result.get();
        while (source->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            auto &cast = source->Cast<BoundCastExpression>();
            if (cast.try_cast || plan::ClassifyExprLeafCapability(cast) != plan::ExprGpuCapability::NATIVE_GPU) return nullptr;
            cast.try_cast = true;
            source = cast.child.get();
        }
        if (source->IsVolatile() || source->return_type.id() != LogicalTypeId::VARCHAR) return nullptr;
        original_null = is_null(source->Copy());
    }
    unique_ptr<Expression> on_null;
    if (coalesce) {
        auto tail = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY, expr.return_type);
        auto rest = expr.Copy();
        auto &children = rest->Cast<BoundOperatorExpression>().children;
        children.erase(children.begin());
        tail->children.push_back(children.size() == 1u ? std::move(children[0]) : std::move(rest));
        on_null = std::move(tail);
    } else {
        const bool want_null = type == ExpressionType::OPERATOR_IS_NULL;
        on_null = make_uniq<BoundConstantExpression>(Value::BOOLEAN(want_null));
        result = make_uniq<BoundCaseExpression>(is_null(std::move(result)),
            make_uniq<BoundConstantExpression>(Value(LogicalType::BOOLEAN)),
            make_uniq<BoundConstantExpression>(Value::BOOLEAN(!want_null)));
    }
    return make_uniq<BoundCaseExpression>(std::move(original_null), std::move(on_null), std::move(result));
}

// A strict comparison propagates SQL NULL. DISTINCT and boolean
// conjunctions can consume one, so require the operand to have succeeded
// before using its nullable value in an eager predicate.
inline bool IsolatePredicate(unique_ptr<Expression> &expr, vector<unique_ptr<Expression>> &guards,
                             bool consumes_null) {
    const auto cls = expr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        bool changed = false;
        for (auto &arg : expr->Cast<BoundConjunctionExpression>().children)
            if (IsolatePredicate(arg, guards, true)) changed = true;
        return changed;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        auto &cmp = expr->Cast<BoundComparisonExpression>();
        const auto type = cmp.GetExpressionType();
        const bool guard = consumes_null || type == ExpressionType::COMPARE_DISTINCT_FROM ||
                           type == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
        const bool left = IsolatePredicate(cmp.left, guards, guard);
        const bool right = IsolatePredicate(cmp.right, guards, guard);
        return left || right;
    }
    if (!condition_policy::NeedsActiveRows(*expr) || expr->IsVolatile()) return false;
    if (consumes_null) {
        auto genuine = GenuineIntervalNull(*expr);
        if (!genuine) return false;
        guards.push_back(make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
            std::move(genuine), NullableTest(*expr, ExpressionType::OPERATOR_IS_NOT_NULL)));
    }
    expr = Unary(ExpressionType::OPERATOR_TRY, std::move(expr));
    return true;
}

inline unique_ptr<Expression> PlanPredicate(const Expression &child) {
    auto retry = child.Copy();
    vector<unique_ptr<Expression>> guards;
    if (!IsolatePredicate(retry, guards, false)) return nullptr;
    for (auto &ok : guards) {
        retry = make_uniq<BoundCaseExpression>(std::move(ok), std::move(retry),
                                             make_uniq<BoundConstantExpression>(Value(LogicalType::BOOLEAN)));
    }
    return retry;
}

inline unique_ptr<Expression> PlanCaseResults(const Expression &child) {
    auto retry = child.Copy();
    auto &selection = retry->Cast<BoundCaseExpression>();
    // Leave predicates strict. An erroneous condition must never select
    // the ELSE arm. Each selected result has its own error boundary.
    auto wrap = [](unique_ptr<Expression> &arm) {
        if (condition_policy::NeedsActiveRows(*arm))
            arm = Unary(ExpressionType::OPERATOR_TRY, std::move(arm));
    };
    for (auto &check : selection.case_checks) wrap(check.then_expr);
    wrap(selection.else_expr);
    return retry;
}

inline bool HasStrictIntervalTextCast(const Expression &expr) {
    if (plan::detail::IsIntervalTextCast(expr)) return !expr.Cast<BoundCastExpression>().try_cast;
    if (expr.GetExpressionType() == ExpressionType::OPERATOR_TRY) return false;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found) found = HasStrictIntervalTextCast(child);
    });
    return found;
}

// Replaying the original operand would invoke a strict, host-only text
// cast before the parser gets to produce its validity bitmap. Bind the
// null-preserving tree as the primary program when it replaces that cast.
inline bool UseNullableInput(const Expression &original, const Expression &retry) {
    return original.return_type == retry.return_type && HasStrictIntervalTextCast(original) &&
           !HasStrictIntervalTextCast(retry) &&
           plan::ClassifyExprGpuCapability(retry) != plan::ExprGpuCapability::UNSUPPORTED;
}

// Store the alternate tree once. Compiling it recursively here would
// plan every nested TRY even when the ordinary expression always succeeds.
inline unique_ptr<Expression> PlanRetry(const Expression &child, bool &nullable_first, uint64_t &cast_spec) {
    const auto cls = child.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &cast = child.Cast<BoundCastExpression>();
        // Some timestamp conversions throw even with TRY_CAST. A SQL
        // TRY around such a conversion isolates the entire checked result.
        if (cast.child && TimestampCastMayThrow(cast.child->return_type, child.return_type) &&
            PlanGpuCast(cast.child->return_type, child.return_type, cast_spec))
            return Unary(ExpressionType::OPERATOR_TRY, cast.child->Copy());
    }
    if (cls == ExpressionClass::BOUND_COMPARISON || cls == ExpressionClass::BOUND_CONJUNCTION)
        return PlanPredicate(child);
    if (cls == ExpressionClass::BOUND_CASE) return PlanCaseResults(child);
    if (cls == ExpressionClass::BOUND_OPERATOR) return LowerSqlTryNullConsumer(child);
    if (cls != ExpressionClass::BOUND_CAST && cls != ExpressionClass::BOUND_FUNCTION) return nullptr;
    auto retry = child.Copy();
    if (!LowerStrictConversions(*retry)) return nullptr;
    nullable_first = cls == ExpressionClass::BOUND_CAST ||
                     CanonicalFuncName(child.Cast<BoundFunctionExpression>()) == "strptime";
    return retry;
}

} // namespace nullable_operands
} // namespace tenzza
} // namespace duckdb
