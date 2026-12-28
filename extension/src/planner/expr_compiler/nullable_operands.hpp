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
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"

namespace duckdb {
namespace tenzza {
namespace nullable_operands {

inline size_t CountExprNodesBounded(const Expression &expr, size_t limit) {
    if (limit == 0u) return 1u;
    size_t count = 1u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (count <= limit) count += CountExprNodesBounded(child, limit - count);
    });
    return count;
}

inline bool ConsumeBudget(size_t &budget, size_t cost) {
    if (cost > budget) {
        budget = 0u;
        return false;
    }
    budget -= cost;
    return true;
}

inline bool ChargeSubtreeAndExtra(const Expression &expr, size_t extra_nodes, size_t &budget) {
    if (extra_nodes > budget) {
        budget = 0u;
        return false;
    }
    const size_t avail = budget - extra_nodes;
    const size_t n = CountExprNodesBounded(expr, avail);
    if (n > avail) {
        budget = 0u;
        return false;
    }
    budget = avail - n;
    return true;
}

inline unique_ptr<Expression> Unary(ExpressionType op, unique_ptr<Expression> input) {
    auto result = make_uniq<BoundOperatorExpression>(op, op == ExpressionType::OPERATOR_TRY
                                                        ? input->return_type : LogicalType::BOOLEAN);
    result->children.push_back(std::move(input));
    return result;
}

// Treat a NULL test on TRY_CAST as a parser result in its own right:
// missing input or invalid syntax is true, numeric failure is SQL NULL.
inline unique_ptr<Expression> PlanIntervalParse(const Expression &expr, IntervalParseOp &op) {
    op = IntervalParseOp::None;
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
    if (!cast.child) return nullptr;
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

// Some timestamp conversions throw even with TRY_CAST. A SQL TRY around such
// a conversion isolates the source if fallible and runs the checked cast with
// kExprNullOnError.
inline unique_ptr<Expression> PlanCheckedTimestampCast(const Expression &child,
                                                       uint64_t &cast_spec_out) {
    cast_spec_out = 0u;
    if (child.GetExpressionClass() != ExpressionClass::BOUND_CAST) return nullptr;
    const auto &cast = child.Cast<BoundCastExpression>();
    if (!cast.child || !TimestampCastMayThrow(cast.child->return_type, child.return_type) ||
        !PlanGpuCast(cast.child->return_type, child.return_type, cast_spec_out) ||
        cast_spec_out == 0u) {
        cast_spec_out = 0u;
        return nullptr;
    }
    auto source = cast.child->Copy();
    if (cast.child->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
        condition_policy::NeedsActiveRows(*cast.child)) {
        return Unary(ExpressionType::OPERATOR_TRY, std::move(source));
    }
    return source;
}

inline bool HasIntervalOperand(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::INTERVAL) return true;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        for (const auto &arg : expr.Cast<BoundFunctionExpression>().children)
            if (arg && arg->return_type.id() == LogicalTypeId::INTERVAL) return true;
    }
    return false;
}

inline bool NeedsStrictConversionLowering(const Expression &expr) {
    const bool interval = HasIntervalOperand(expr);
    auto child_needs = [&](const unique_ptr<Expression> &child) -> bool {
        if (!child) return false;
        if ((interval || HasIntervalOperand(*child)) &&
            child->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
            condition_policy::NeedsActiveRows(*child)) {
            return true;
        }
        return NeedsStrictConversionLowering(*child);
    };
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr.Cast<BoundCastExpression>();
        return !cast.try_cast || child_needs(cast.child);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(fn) == "strptime" && fn.children.size() == 2u &&
            fn.children[0] && fn.children[1] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            (fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS)) {
            return true;
        }
        if (fn.function.null_handling == FunctionNullHandling::DEFAULT_NULL_HANDLING) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (child_needs(fn.children[i])) return true;
            }
        }
    }
    return false;
}

// An interval crosses a program boundary (the value is encoded in two
// words). At a strict edge the child's row error can safely become NULL.
// Each new TRY owns the whole child, preserving its internal null consumers.
inline bool LowerStrictConversions(Expression &expr, size_t &budget, bool &exhausted) {
    if (exhausted) return false;
    bool changed = false;
    const bool interval = HasIntervalOperand(expr);
    auto lower = [&](unique_ptr<Expression> &child) {
        if (!child || exhausted) return;
        // Isolate the whole input at a strict interval boundary, including
        // a selected CASE arm or COALESCE tail. Splitting a failed vector
        // into single rows would repeat the selection for every input.
        if ((interval || HasIntervalOperand(*child)) &&
            child->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
            condition_policy::NeedsActiveRows(*child)) {
            if (!ConsumeBudget(budget, 1u)) {
                exhausted = true;
                return;
            }
            child = Unary(ExpressionType::OPERATOR_TRY, std::move(child));
            changed = true;
        } else {
            if (LowerStrictConversions(*child, budget, exhausted)) changed = true;
        }
    };
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        auto &cast = expr.Cast<BoundCastExpression>();
        if (!cast.try_cast) {
            cast.try_cast = true;
            changed = true;
        }
        lower(cast.child);
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        auto &fn = expr.Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(fn) == "strptime" && fn.children.size() == 2u &&
            fn.children[0] && fn.children[1] &&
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
    return changed && !exhausted;
}

// The same extraction overload can be fallible on INTERVAL and total
// on TIMESTAMP. Scaling a timestamp to nanoseconds can still overflow.
inline bool InfallibleWrapper(const BoundFunctionExpression &fn, const std::string &name) {
    if (fn.children.size() != 1u || !fn.children[0]) return false;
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

inline unique_ptr<Expression> NullableTest(const Expression &expr, ExpressionType test,
                                           size_t &budget) {
    const bool wrap_try = expr.GetExpressionType() != ExpressionType::OPERATOR_TRY &&
                          condition_policy::NeedsActiveRows(expr);
    if (!ChargeSubtreeAndExtra(expr, wrap_try ? 2u : 1u, budget)) return nullptr;
    unique_ptr<Expression> operand = expr.Copy();
    if (wrap_try) operand = Unary(ExpressionType::OPERATOR_TRY, std::move(operand));
    return Unary(test, std::move(operand));
}

// For strict arithmetic, NULL can originate at a leaf or at a failed
// operation. A NULL sibling must not hide an error in another operand.
// Check every inner operation against the NULLs in its own subtree.
inline unique_ptr<Expression> InputNulls(const Expression &expr, vector<unique_ptr<Expression>> &guards,
                                         bool root, bool &has_interval, size_t &budget) {
    if (budget == 0u) return nullptr;
    const auto cls = expr.GetExpressionClass();
    if (expr.return_type.id() == LogicalTypeId::INTERVAL) has_interval = true;
    if ((!root || has_interval) && !condition_policy::NeedsActiveRows(expr)) {
        if (!ChargeSubtreeAndExtra(expr, 1u, budget)) return nullptr;
        return Unary(ExpressionType::OPERATOR_IS_NULL, expr.Copy());
    }
    unique_ptr<Expression> nulls;
    bool nullable_result = false;
    if (expr.GetExpressionType() == ExpressionType::OPERATOR_COALESCE) {
        // COALESCE is genuinely NULL only if every operand is genuinely
        // NULL. These probes contain their own error guards, so an unused
        // tail cannot raise an exception.
        for (const auto &arg : expr.Cast<BoundOperatorExpression>().children) {
            if (!arg) return nullptr;
            vector<unique_ptr<Expression>> inner;
            auto arg_null = InputNulls(*arg, inner, false, has_interval, budget);
            if (!arg_null) return nullptr;
            if (!ConsumeBudget(budget, inner.size())) return nullptr;
            for (auto &guard : inner)
                arg_null = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                                                std::move(arg_null), std::move(guard));
            if (!nulls) {
                nulls = std::move(arg_null);
            } else {
                if (!ConsumeBudget(budget, 1u)) return nullptr;
                nulls = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                                              std::move(nulls), std::move(arg_null));
            }
        }
        // A non-NULL result proves success even if an unselected tail
        // could have failed. Never export the tail's guards on their own.
        if (!root && nulls) {
            if (!ChargeSubtreeAndExtra(*nulls, 1u, budget)) return nullptr;
            auto ok_test = NullableTest(expr, ExpressionType::OPERATOR_IS_NOT_NULL, budget);
            if (!ok_test) return nullptr;
            guards.push_back(make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                nulls->Copy(), std::move(ok_test)));
        }
        return nulls;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr.Cast<BoundCastExpression>();
        if (!cast.child) return nullptr;
        nullable_result = cast.try_cast && !TimestampCastMayThrow(cast.child->return_type, cast.return_type);
        nulls = InputNulls(*cast.child, guards, false, has_interval, budget);
        if (nulls && cast.try_cast && plan::detail::IsIntervalTextCast(cast)) {
            const bool wrap_arg = cast.child->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
                                  condition_policy::NeedsActiveRows(*cast.child);
            if (!ChargeSubtreeAndExtra(expr, wrap_arg ? 3u : 2u, budget)) return nullptr;
            auto check = expr.Copy();
            auto &arg = check->Cast<BoundCastExpression>().child;
            if (wrap_arg) arg = Unary(ExpressionType::OPERATOR_TRY, std::move(arg));
            auto test = Unary(ExpressionType::OPERATOR_TRY, Unary(ExpressionType::OPERATOR_IS_NULL, std::move(check)));
            if (!root) {
                if (!ChargeSubtreeAndExtra(*test, 1u, budget)) return nullptr;
                guards.push_back(Unary(ExpressionType::OPERATOR_IS_NOT_NULL, test->Copy()));
            }
            return test;
        }
    } else if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.null_handling != FunctionNullHandling::DEFAULT_NULL_HANDLING) return nullptr;
        const auto name = CanonicalFuncName(fn);
        const bool interval_division = name == "/" && fn.children.size() == 2u &&
            fn.children[0] && fn.children[1] &&
            fn.return_type.id() == LogicalTypeId::INTERVAL &&
            fn.children[1]->return_type.id() == LogicalTypeId::DOUBLE;
        if (name != "+" && name != "-" && name != "*" && !interval_division &&
            !plan::detail::IsToIntervalFuncName(name)) {
            if (!InfallibleWrapper(fn, name)) return nullptr;
            nullable_result = true;
        }
        for (const auto &arg : fn.children) {
            if (!arg) return nullptr;
            auto arg_null = InputNulls(*arg, guards, false, has_interval, budget);
            if (!arg_null) return nullptr;
            if (!nulls) {
                nulls = std::move(arg_null);
            } else {
                if (!ConsumeBudget(budget, 1u)) return nullptr;
                nulls = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                                                              std::move(nulls), std::move(arg_null));
            }
        }
        if (interval_division) {
            // Zero is a normal NULL even under a consumer such as COALESCE.
            // Errors while producing the denominator retain their own guards.
            const bool wrap_denom = fn.children[1]->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
                                    condition_policy::NeedsActiveRows(*fn.children[1]);
            if (!ChargeSubtreeAndExtra(*fn.children[1], wrap_denom ? 4u : 3u, budget)) return nullptr;
            unique_ptr<Expression> denom = fn.children[1]->Copy();
            if (wrap_denom) denom = Unary(ExpressionType::OPERATOR_TRY, std::move(denom));
            auto zero = make_uniq<BoundComparisonExpression>(ExpressionType::COMPARE_EQUAL,
                std::move(denom),
                make_uniq<BoundConstantExpression>(Value::DOUBLE(0.0)));
            nulls = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                                                          std::move(nulls), std::move(zero));
        }
    }
    if (!nulls) return nullptr;
    // A total wrapper can produce a genuine NULL on valid input, e.g.
    // YEAR(infinity). Descendant guards still reject every failed child.
    if (nullable_result) return NullableTest(expr, ExpressionType::OPERATOR_IS_NULL, budget);
    if (!root) {
        if (!ChargeSubtreeAndExtra(*nulls, 1u, budget)) return nullptr;
        auto valid = NullableTest(expr, ExpressionType::OPERATOR_IS_NOT_NULL, budget);
        if (!valid) return nullptr;
        guards.push_back(make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                                                              nulls->Copy(), std::move(valid)));
    }
    return nulls;
}

inline unique_ptr<Expression> GenuineIntervalNull(const Expression &expr, size_t &budget) {
    if (expr.IsVolatile() || budget == 0u) return nullptr;
    vector<unique_ptr<Expression>> guards;
    bool has_interval = false;
    auto nulls = InputNulls(expr, guards, true, has_interval, budget);
    if (!nulls || !has_interval) return nullptr;
    if (!ConsumeBudget(budget, guards.size())) return nullptr;
    for (auto &guard : guards)
        nulls = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                                     std::move(nulls), std::move(guard));
    return nulls;
}

// Preserve a failed operand as NULL even when the parent consumes an
// ordinary input NULL. Evaluate the COALESCE tail only for a genuine NULL.
inline unique_ptr<Expression> LowerSqlTryNullConsumer(const Expression &expr, size_t &budget) {
    const auto type = expr.GetExpressionType();
    const bool coalesce = type == ExpressionType::OPERATOR_COALESCE;
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        (!coalesce && type != ExpressionType::OPERATOR_IS_NULL && type != ExpressionType::OPERATOR_IS_NOT_NULL))
        return nullptr;
    const auto &args = expr.Cast<BoundOperatorExpression>().children;
    if (args.size() < (coalesce ? 2u : 1u) || !args[0]) return nullptr;
    auto is_null = [](unique_ptr<Expression> arg) {
        return Unary(ExpressionType::OPERATOR_IS_NULL, std::move(arg));
    };
    unique_ptr<Expression> result;
    auto original_null = GenuineIntervalNull(*args[0], budget);
    if (original_null) {
        const bool wrap_res = args[0]->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
                              condition_policy::NeedsActiveRows(*args[0]);
        if (!ChargeSubtreeAndExtra(*args[0], wrap_res ? 1u : 0u, budget)) return nullptr;
        result = args[0]->Copy();
        if (wrap_res) result = Unary(ExpressionType::OPERATOR_TRY, std::move(result));
    } else {
        if (args[0]->GetExpressionClass() != ExpressionClass::BOUND_CAST) return nullptr;
        const Expression *src_chk = args[0].get();
        while (src_chk->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = src_chk->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child ||
                plan::ClassifyExprLeafCapability(cast) != plan::ExprGpuCapability::NATIVE_GPU)
                return nullptr;
            src_chk = cast.child.get();
        }
        if (src_chk->IsVolatile() || src_chk->return_type.id() != LogicalTypeId::VARCHAR)
            return nullptr;
        if (!ChargeSubtreeAndExtra(*args[0], 0u, budget)) return nullptr;
        if (!ChargeSubtreeAndExtra(*src_chk, 1u, budget)) return nullptr;
        result = args[0]->Copy();
        Expression *source = result.get();
        while (source->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            auto &cast = source->Cast<BoundCastExpression>();
            cast.try_cast = true;
            source = cast.child.get();
        }
        original_null = is_null(source->Copy());
    }
    unique_ptr<Expression> on_null;
    if (coalesce) {
        if (!ChargeSubtreeAndExtra(expr, 2u, budget)) return nullptr;
        auto rest = expr.Copy();
        auto &children = rest->Cast<BoundOperatorExpression>().children;
        children.erase(children.begin());
        unique_ptr<Expression> tail_body =
            children.size() == 1u ? std::move(children[0]) : std::move(rest);
        if (tail_body->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
            condition_policy::NeedsActiveRows(*tail_body)) {
            on_null = Unary(ExpressionType::OPERATOR_TRY, std::move(tail_body));
        } else {
            on_null = std::move(tail_body);
        }
    } else {
        if (!ConsumeBudget(budget, 6u)) return nullptr;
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
                             bool consumes_null, size_t &budget) {
    if (!expr || budget == 0u) return false;
    const auto cls = expr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        bool changed = false;
        for (auto &arg : expr->Cast<BoundConjunctionExpression>().children)
            if (IsolatePredicate(arg, guards, true, budget)) changed = true;
        return changed;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        auto &cmp = expr->Cast<BoundComparisonExpression>();
        const auto type = cmp.GetExpressionType();
        const bool guard = consumes_null || type == ExpressionType::COMPARE_DISTINCT_FROM ||
                           type == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
        const bool left = IsolatePredicate(cmp.left, guards, guard, budget);
        const bool right = IsolatePredicate(cmp.right, guards, guard, budget);
        return left || right;
    }
    if (expr->GetExpressionType() == ExpressionType::OPERATOR_TRY ||
        !condition_policy::NeedsActiveRows(*expr) || expr->IsVolatile()) return false;
    if (consumes_null) {
        auto genuine = GenuineIntervalNull(*expr, budget);
        if (!genuine) return false;
        auto ok_test = NullableTest(*expr, ExpressionType::OPERATOR_IS_NOT_NULL, budget);
        if (!ok_test) return false;
        if (!ConsumeBudget(budget, 1u)) return false;
        guards.push_back(make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
            std::move(genuine), std::move(ok_test)));
    }
    if (!ConsumeBudget(budget, 1u)) return false;
    expr = Unary(ExpressionType::OPERATOR_TRY, std::move(expr));
    return true;
}

inline unique_ptr<Expression> PlanPredicate(const Expression &child, size_t &budget) {
    if (!ChargeSubtreeAndExtra(child, 0u, budget)) return nullptr;
    auto retry = child.Copy();
    vector<unique_ptr<Expression>> guards;
    if (!IsolatePredicate(retry, guards, false, budget)) return nullptr;
    if (!ConsumeBudget(budget, guards.size() * 2u)) return nullptr;
    for (auto &ok : guards) {
        retry = make_uniq<BoundCaseExpression>(std::move(ok), std::move(retry),
                                             make_uniq<BoundConstantExpression>(Value(LogicalType::BOOLEAN)));
    }
    return retry;
}

inline unique_ptr<Expression> PlanCaseResults(const Expression &child, size_t &budget) {
    const auto &orig = child.Cast<BoundCaseExpression>();
    auto needs_wrap = [](const unique_ptr<Expression> &arm) -> bool {
        return arm && arm->GetExpressionType() != ExpressionType::OPERATOR_TRY &&
               condition_policy::NeedsActiveRows(*arm);
    };
    auto can_lower_to_try_cast = [](const unique_ptr<Expression> &arm) -> bool {
        if (!arm || arm->GetExpressionClass() != ExpressionClass::BOUND_CAST) return false;
        const auto &cast = arm->Cast<BoundCastExpression>();
        return !cast.try_cast && cast.child &&
               !condition_policy::NeedsActiveRows(*cast.child) &&
               !TryCastMayThrow(cast.child->return_type, cast.return_type) &&
               plan::ClassifyExprLeafCapability(cast) == plan::ExprGpuCapability::NATIVE_GPU;
    };
    bool any_change = false;
    size_t wrap_count = 0u;
    auto tally = [&](const unique_ptr<Expression> &arm) {
        if (!needs_wrap(arm)) return;
        any_change = true;
        if (!can_lower_to_try_cast(arm)) ++wrap_count;
    };
    for (size_t i = 0u; i < orig.case_checks.size(); ++i) {
        tally(orig.case_checks[i].then_expr);
    }
    tally(orig.else_expr);
    if (!any_change) return nullptr;
    if (!ChargeSubtreeAndExtra(child, wrap_count, budget)) return nullptr;
    auto retry = child.Copy();
    auto &selection = retry->Cast<BoundCaseExpression>();
    // Leave predicates strict. An erroneous condition must never select
    // the ELSE arm. Lower direct infallible-source casts to TRY_CAST without
    // adding redundant OPERATOR_TRY wrappers; isolate other fallible arms.
    auto wrap = [&](unique_ptr<Expression> &arm) {
        if (!needs_wrap(arm)) return;
        if (can_lower_to_try_cast(arm)) {
            arm->Cast<BoundCastExpression>().try_cast = true;
            return;
        }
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

// Plans a bounded single-tree lowering for SQL TRY when needed. Interval parsing
// and checked timestamp casts are planned ahead of this step.
inline unique_ptr<Expression> PlanAlternate(const Expression &child, size_t &budget) {
    if (budget == 0u) return nullptr;
    const auto cls = child.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON || cls == ExpressionClass::BOUND_CONJUNCTION)
        return PlanPredicate(child, budget);
    if (cls == ExpressionClass::BOUND_CASE) return PlanCaseResults(child, budget);
    if (cls == ExpressionClass::BOUND_OPERATOR) return LowerSqlTryNullConsumer(child, budget);
    if (cls != ExpressionClass::BOUND_CAST && cls != ExpressionClass::BOUND_FUNCTION) return nullptr;
    if (!NeedsStrictConversionLowering(child)) return nullptr;
    if (!ChargeSubtreeAndExtra(child, 0u, budget)) return nullptr;
    auto retry = child.Copy();
    bool exhausted = false;
    if (!LowerStrictConversions(*retry, budget, exhausted) || exhausted) return nullptr;
    return retry;
}

static const size_t kMaxCheckedTextSlots = 32u;
static const size_t kMaxCheckedTextGuardsPerSlot = 16u;

inline idx_t CheckedTextSynthTableBase() {
    return static_cast<idx_t>(0x4000000000000000ULL);
}

inline idx_t CheckedTextSynthColBase() {
    return static_cast<idx_t>(0x40000000ULL);
}

inline CheckedTextCastKind ClassifyVarcharCastTarget(const LogicalType &dst, bool try_cast) {
    switch (dst.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
        return try_cast ? CheckedTextCastKind::TryVarcharTryCast
                        : CheckedTextCastKind::StrictVarcharTryCast;
    case LogicalTypeId::DECIMAL: {
        const uint8_t w = DecimalType::GetWidth(dst);
#ifndef __APPLE__
        const bool ok = (w >= 1u && w <= 38u);
#else
        const bool ok = (w >= 1u && w <= 18u);
#endif
        if (!ok) return CheckedTextCastKind::None;
        return try_cast ? CheckedTextCastKind::TryVarcharTryCast
                        : CheckedTextCastKind::StrictVarcharTryCast;
    }
#ifndef __APPLE__
    case LogicalTypeId::HUGEINT:
        return try_cast ? CheckedTextCastKind::TryVarcharTryCast
                        : CheckedTextCastKind::StrictVarcharTryCast;
#endif
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
        return try_cast ? CheckedTextCastKind::TryVarcharExtCast
                        : CheckedTextCastKind::StrictVarcharExtCast;
    case LogicalTypeId::UUID:
    case LogicalTypeId::BLOB:
    case LogicalTypeId::UHUGEINT:
        return try_cast ? CheckedTextCastKind::None : CheckedTextCastKind::StrictVarcharExtCast;
    default:
        return CheckedTextCastKind::None;
    }
}

// Stamped deterministic native GPU parser kind for strict/throwing VARCHAR casts.
// Excludes non-binary collations and timezone-dependent targets (TIMESTAMP_TZ /
// TIME_TZ) whose runtime parser eligibility depends on session TZ / IANA names.
inline CheckedTextCastKind ClassifyCheckedTextCast(const BoundCastExpression &ce) {
    if (!ce.child || ce.child->return_type.id() != LogicalTypeId::VARCHAR ||
        ce.child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        return CheckedTextCastKind::None;
    }
    const LogicalType &dst = ce.return_type;
    const LogicalTypeId did = dst.id();
    if (did == LogicalTypeId::VARCHAR) {
        return CheckedTextCastKind::None;
    }
    std::string coll;
    if (plan::HasNonBinaryVarcharCollationInType(ce.child->return_type, coll) ||
        plan::HasNonBinaryVarcharCollationInType(dst, coll)) {
        return CheckedTextCastKind::None;
    }
    if (did == LogicalTypeId::INTERVAL) {
        return ce.try_cast ? CheckedTextCastKind::TryIntervalText
                           : CheckedTextCastKind::StrictIntervalText;
    }
    return ce.try_cast ? CheckedTextCastKind::None : ClassifyVarcharCastTarget(dst, false);
}

inline CheckedTextCastKind ClassifyTryTextCast(const BoundCastExpression &ce) {
    if (!ce.try_cast || !ce.child || ce.child->return_type.id() != LogicalTypeId::VARCHAR ||
        ce.child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        return CheckedTextCastKind::None;
    }
    const LogicalType &dst = ce.return_type;
    const LogicalTypeId did = dst.id();
    if (did == LogicalTypeId::VARCHAR || did == LogicalTypeId::INTERVAL) {
        return CheckedTextCastKind::None;
    }
    std::string coll;
    if (plan::HasNonBinaryVarcharCollationInType(ce.child->return_type, coll) ||
        plan::HasNonBinaryVarcharCollationInType(dst, coll)) {
        return CheckedTextCastKind::None;
    }
    return ClassifyVarcharCastTarget(dst, true);
}

// Structural check: a checked VARCHAR cast needs CheckedText extraction under
// a NULL-consuming parent (where genuine NULL and cast error diverge) or in any
// arm of a multi-argument COALESCE (so later/final arms keep their prefix-null
// active guard and native checked handling). Strict NULL-propagating parents
// (arithmetic, pass-through casts, strict scalar functions, CASE result arms,
// single-argument COALESCE) keep the existing single nullable/guarded route.
inline bool HasNeededCheckedTextCast(const Expression &expr, bool under_null_consumer) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_TRY) {
            return false;
        }
        if (et == ExpressionType::OPERATOR_COALESCE) {
            const size_t n = op.children.size();
            const bool child_unc = (n > 1u) ? true : under_null_consumer;
            for (size_t i = 0u; i < n; ++i) {
                if (op.children[i] && HasNeededCheckedTextCast(*op.children[i], child_unc)) {
                    return true;
                }
            }
            return false;
        }
        if (et == ExpressionType::OPERATOR_IS_NULL ||
            et == ExpressionType::OPERATOR_IS_NOT_NULL) {
            for (size_t i = 0u; i < op.children.size(); ++i) {
                if (op.children[i] && HasNeededCheckedTextCast(*op.children[i], true)) {
                    return true;
                }
            }
            return false;
        }
        if (et == ExpressionType::OPERATOR_NULLIF) {
            if (!op.children.empty() && op.children[0] &&
                HasNeededCheckedTextCast(*op.children[0], under_null_consumer)) {
                return true;
            }
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (op.children[i] && HasNeededCheckedTextCast(*op.children[i], true)) {
                    return true;
                }
            }
            return false;
        }
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            const bool lhs_unc = under_null_consumer || op.children.size() < 2u;
            if (!op.children.empty() && op.children[0] &&
                HasNeededCheckedTextCast(*op.children[0], lhs_unc)) {
                return true;
            }
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (op.children[i] && HasNeededCheckedTextCast(*op.children[i], true)) {
                    return true;
                }
            }
            return false;
        }
        const bool child_unc = (et == ExpressionType::OPERATOR_NOT) ? under_null_consumer : true;
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (op.children[i] && HasNeededCheckedTextCast(*op.children[i], child_unc)) {
                return true;
            }
        }
        return false;
    }

    if (cls == ExpressionClass::BOUND_CASE) {
        const auto &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (ce.case_checks[i].when_expr &&
                HasNeededCheckedTextCast(*ce.case_checks[i].when_expr, true)) {
                return true;
            }
            if (ce.case_checks[i].then_expr &&
                HasNeededCheckedTextCast(*ce.case_checks[i].then_expr, under_null_consumer)) {
                return true;
            }
        }
        return ce.else_expr && HasNeededCheckedTextCast(*ce.else_expr, under_null_consumer);
    }

    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i] && HasNeededCheckedTextCast(*conj.children[i], true)) {
                return true;
            }
        }
        return false;
    }

    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        const bool child_unc = under_null_consumer ||
                               et == ExpressionType::COMPARE_DISTINCT_FROM ||
                               et == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
        return (cmp.left && HasNeededCheckedTextCast(*cmp.left, child_unc)) ||
               (cmp.right && HasNeededCheckedTextCast(*cmp.right, child_unc));
    }

    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const auto &bw = expr.Cast<BoundBetweenExpression>();
        return (bw.input && HasNeededCheckedTextCast(*bw.input, under_null_consumer)) ||
               (bw.lower && HasNeededCheckedTextCast(*bw.lower, true)) ||
               (bw.upper && HasNeededCheckedTextCast(*bw.upper, true));
    }

    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const bool child_unc =
            under_null_consumer ||
            (fn.function.null_handling != FunctionNullHandling::DEFAULT_NULL_HANDLING);
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (fn.children[i] && HasNeededCheckedTextCast(*fn.children[i], child_unc)) {
                return true;
            }
        }
        return false;
    }

    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &ce = expr.Cast<BoundCastExpression>();
        if (under_null_consumer && ClassifyCheckedTextCast(ce) != CheckedTextCastKind::None) {
            return true;
        }
        return ce.child && HasNeededCheckedTextCast(*ce.child, under_null_consumer);
    }

    return false;
}

inline bool CanUseAsCheckedTextSource(const Expression &expr) {
    if (expr.HasSubquery() || expr.HasParameter()) return false;
    plan::ExprCapabilityOptions cap_opts;
    cap_opts.reject_volatile = true;
    return plan::ClassifyExprGpuCapability(expr, nullptr, cap_opts) ==
           plan::ExprGpuCapability::NATIVE_GPU;
}

inline bool CanUseAsCheckedTextGuard(const Expression &expr, size_t active_guards,
                                     size_t budget) {
    if (active_guards >= kMaxCheckedTextGuardsPerSlot || budget == 0u) return false;
    if (expr.IsVolatile() || expr.HasSubquery() || expr.HasParameter()) return false;
    if (CountExprNodesBounded(expr, budget) > budget) return false;
    plan::ExprCapabilityOptions cap_opts;
    cap_opts.reject_volatile = true;
    return plan::ClassifyExprGpuCapability(expr, nullptr, cap_opts) ==
           plan::ExprGpuCapability::NATIVE_GPU;
}

struct RawCheckedTextGuard {
    CheckedTextGuardKind kind;
    const Expression *expr;
};

struct CheckedTextExtractState {
    idx_t synth_table_index;
    size_t &budget;
    bool budget_exhausted;
    bool incomplete;
    std::vector<CheckedTextCastSlot> slots;
    std::vector<RawCheckedTextGuard> active_guards;

    CheckedTextExtractState(idx_t tbl_idx, size_t &b)
        : synth_table_index(tbl_idx), budget(b), budget_exhausted(false), incomplete(false) {}
};

// Post-order extraction of checked VARCHAR casts under NULL-consuming parents
// with prebound native active-branch guards for lazy SQL constructs (COALESCE
// tails, CASE arms/subsequent WHENs, Select AND/OR). Stops at inner
// OPERATOR_TRY so nested TRY turns its own errors into genuine NULL. Marks
// `st.incomplete` whenever any needed cast cannot be extracted safely so the
// caller never publishes an unsafe partial plan.
inline void ExtractCheckedTextCastsRecursive(unique_ptr<Expression> &expr_ptr,
                                             bool select_mode,
                                             bool under_null_consumer,
                                             CheckedTextExtractState &st) {
    if (!expr_ptr || st.incomplete) {
        return;
    }
    if (st.budget_exhausted || st.slots.size() >= kMaxCheckedTextSlots) {
        if (HasNeededCheckedTextCast(*expr_ptr, under_null_consumer)) {
            st.incomplete = true;
        }
        return;
    }
    Expression &expr = *expr_ptr;
    const ExpressionClass cls = expr.GetExpressionClass();

    if (cls == ExpressionClass::BOUND_OPERATOR) {
        auto &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_TRY) {
            return;
        }
        if (et == ExpressionType::OPERATOR_COALESCE) {
            if (op.children.empty()) return;
            const size_t n = op.children.size();
            const bool child_unc = (n > 1u) ? true : under_null_consumer;
            size_t last_needed = 0u;
            bool any_later_needed = false;
            for (size_t k = 1u; k < n; ++k) {
                if (op.children[k] && HasNeededCheckedTextCast(*op.children[k], child_unc)) {
                    last_needed = k;
                    any_later_needed = true;
                }
            }
            ExtractCheckedTextCastsRecursive(op.children[0], false, child_unc, st);
            if (st.incomplete || !any_later_needed) {
                return;
            }
            const size_t saved_guards = st.active_guards.size();
            if (saved_guards >= kMaxCheckedTextGuardsPerSlot) {
                st.incomplete = true;
                return;
            }
            // Collapse multi-argument native COALESCE prefixes into a single
            // lazy COALESCE IsNull guard term so wide native COALESCE stays
            // within the per-slot guard limit while preserving short-circuiting.
            std::vector<unique_ptr<Expression>> owned_prefix_guards;
            for (size_t i = 1u; i <= last_needed; ++i) {
                if (st.incomplete) break;
                if (!op.children[i - 1u] ||
                    !CanUseAsCheckedTextGuard(*op.children[i - 1u], saved_guards, st.budget)) {
                    st.incomplete = true;
                    break;
                }
                if (!op.children[i] || !HasNeededCheckedTextCast(*op.children[i], child_unc)) {
                    continue;
                }
                const Expression *guard_expr = nullptr;
                if (i == 1u) {
                    guard_expr = op.children[0].get();
                } else {
                    auto prefix_coal = make_uniq<BoundOperatorExpression>(
                        ExpressionType::OPERATOR_COALESCE, op.return_type);
                    prefix_coal->children.reserve(i);
                    for (size_t p = 0u; p < i; ++p) {
                        prefix_coal->children.push_back(op.children[p]->Copy());
                    }
                    if (!CanUseAsCheckedTextGuard(*prefix_coal, saved_guards, st.budget)) {
                        st.incomplete = true;
                        break;
                    }
                    guard_expr = prefix_coal.get();
                    owned_prefix_guards.push_back(std::move(prefix_coal));
                }
                st.active_guards.resize(saved_guards);
                RawCheckedTextGuard g;
                g.kind = CheckedTextGuardKind::IsNull;
                g.expr = guard_expr;
                st.active_guards.push_back(g);
                ExtractCheckedTextCastsRecursive(op.children[i], false, child_unc, st);
            }
            st.active_guards.resize(saved_guards);
            return;
        }
        if (et == ExpressionType::OPERATOR_IS_NULL ||
            et == ExpressionType::OPERATOR_IS_NOT_NULL) {
            for (size_t i = 0u; i < op.children.size() && !st.incomplete; ++i) {
                ExtractCheckedTextCastsRecursive(op.children[i], false, true, st);
            }
            return;
        }
        if (et == ExpressionType::OPERATOR_NULLIF) {
            if (!op.children.empty()) {
                ExtractCheckedTextCastsRecursive(op.children[0], false, under_null_consumer, st);
            }
            for (size_t i = 1u; i < op.children.size() && !st.incomplete; ++i) {
                ExtractCheckedTextCastsRecursive(op.children[i], false, true, st);
            }
            return;
        }
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            const bool lhs_unc = under_null_consumer || op.children.size() < 2u;
            if (!op.children.empty()) {
                ExtractCheckedTextCastsRecursive(op.children[0], false, lhs_unc, st);
            }
            for (size_t i = 1u; i < op.children.size() && !st.incomplete; ++i) {
                ExtractCheckedTextCastsRecursive(op.children[i], false, true, st);
            }
            return;
        }
        const bool child_unc = (et == ExpressionType::OPERATOR_NOT) ? under_null_consumer : true;
        for (size_t i = 0u; i < op.children.size() && !st.incomplete; ++i) {
            ExtractCheckedTextCastsRecursive(op.children[i], false, child_unc, st);
        }
        return;
    }

    if (cls == ExpressionClass::BOUND_CASE) {
        auto &ce = expr.Cast<BoundCaseExpression>();
        auto later_arms_need_extract = [&](size_t from_idx) -> bool {
            for (size_t j = from_idx + 1u; j < ce.case_checks.size(); ++j) {
                if (ce.case_checks[j].when_expr &&
                    HasNeededCheckedTextCast(*ce.case_checks[j].when_expr, true)) {
                    return true;
                }
                if (ce.case_checks[j].then_expr &&
                    HasNeededCheckedTextCast(*ce.case_checks[j].then_expr, under_null_consumer)) {
                    return true;
                }
            }
            return ce.else_expr && HasNeededCheckedTextCast(*ce.else_expr, under_null_consumer);
        };
        const size_t saved_guards = st.active_guards.size();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            BoundCaseCheck &chk = ce.case_checks[i];
            ExtractCheckedTextCastsRecursive(chk.when_expr, true, true, st);
            if (st.incomplete) break;
            const bool then_needs =
                chk.then_expr && HasNeededCheckedTextCast(*chk.then_expr, under_null_consumer);
            const bool later_needs = later_arms_need_extract(i);
            if (!then_needs && !later_needs) {
                break;
            }
            if (!chk.when_expr ||
                !CanUseAsCheckedTextGuard(*chk.when_expr, st.active_guards.size(), st.budget)) {
                st.incomplete = true;
                break;
            }
            if (then_needs) {
                RawCheckedTextGuard then_g;
                then_g.kind = CheckedTextGuardKind::IsTrue;
                then_g.expr = chk.when_expr.get();
                st.active_guards.push_back(then_g);
                ExtractCheckedTextCastsRecursive(chk.then_expr, false, under_null_consumer, st);
                st.active_guards.pop_back();
                if (st.incomplete) break;
            }
            if (!later_needs) {
                break;
            }
            RawCheckedTextGuard next_g;
            next_g.kind = CheckedTextGuardKind::IsNotTrue;
            next_g.expr = chk.when_expr.get();
            st.active_guards.push_back(next_g);
        }
        if (!st.incomplete && ce.else_expr &&
            HasNeededCheckedTextCast(*ce.else_expr, under_null_consumer)) {
            ExtractCheckedTextCastsRecursive(ce.else_expr, false, under_null_consumer, st);
        }
        st.active_guards.resize(saved_guards);
        return;
    }

    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (!select_mode) {
            for (size_t i = 0u; i < conj.children.size() && !st.incomplete; ++i) {
                ExtractCheckedTextCastsRecursive(conj.children[i], false, true, st);
            }
            return;
        }
        if (conj.children.empty()) return;
        ExtractCheckedTextCastsRecursive(conj.children[0], true, true, st);
        if (st.incomplete) return;
        const size_t saved_guards = st.active_guards.size();
        const CheckedTextGuardKind gkind =
            (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND)
                ? CheckedTextGuardKind::IsTrue
                : CheckedTextGuardKind::IsNotTrue;
        for (size_t i = 1u; i < conj.children.size(); ++i) {
            bool any_later_needed = false;
            for (size_t j = i; j < conj.children.size(); ++j) {
                if (conj.children[j] && HasNeededCheckedTextCast(*conj.children[j], true)) {
                    any_later_needed = true;
                    break;
                }
            }
            if (!any_later_needed) {
                break;
            }
            if (!conj.children[i - 1u] ||
                !CanUseAsCheckedTextGuard(*conj.children[i - 1u], st.active_guards.size(),
                                          st.budget)) {
                st.incomplete = true;
                break;
            }
            RawCheckedTextGuard g;
            g.kind = gkind;
            g.expr = conj.children[i - 1u].get();
            st.active_guards.push_back(g);
            ExtractCheckedTextCastsRecursive(conj.children[i], true, true, st);
            if (st.incomplete) break;
        }
        st.active_guards.resize(saved_guards);
        return;
    }

    if (cls == ExpressionClass::BOUND_COMPARISON) {
        auto &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        const bool child_unc = under_null_consumer ||
                               et == ExpressionType::COMPARE_DISTINCT_FROM ||
                               et == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
        ExtractCheckedTextCastsRecursive(cmp.left, false, child_unc, st);
        if (!st.incomplete) {
            ExtractCheckedTextCastsRecursive(cmp.right, false, child_unc, st);
        }
        return;
    }

    if (cls == ExpressionClass::BOUND_BETWEEN) {
        auto &bw = expr.Cast<BoundBetweenExpression>();
        ExtractCheckedTextCastsRecursive(bw.input, false, under_null_consumer, st);
        if (!st.incomplete) {
            ExtractCheckedTextCastsRecursive(bw.lower, false, true, st);
        }
        if (!st.incomplete) {
            ExtractCheckedTextCastsRecursive(bw.upper, false, true, st);
        }
        return;
    }

    if (cls == ExpressionClass::BOUND_FUNCTION) {
        auto &fn = expr.Cast<BoundFunctionExpression>();
        const bool child_unc =
            under_null_consumer ||
            (fn.function.null_handling != FunctionNullHandling::DEFAULT_NULL_HANDLING);
        for (size_t i = 0u; i < fn.children.size() && !st.incomplete; ++i) {
            ExtractCheckedTextCastsRecursive(fn.children[i], false, child_unc, st);
        }
        return;
    }

    if (cls == ExpressionClass::BOUND_CAST) {
        auto &ce = expr.Cast<BoundCastExpression>();
        ExtractCheckedTextCastsRecursive(ce.child, false, under_null_consumer, st);
        if (st.incomplete || !under_null_consumer) {
            return;
        }
        const CheckedTextCastKind kind = ClassifyCheckedTextCast(ce);
        if (kind == CheckedTextCastKind::None || !ce.child) {
            return;
        }
        if (st.budget_exhausted || st.slots.size() >= kMaxCheckedTextSlots ||
            st.active_guards.size() > kMaxCheckedTextGuardsPerSlot ||
            !CanUseAsCheckedTextSource(*ce.child)) {
            st.incomplete = true;
            return;
        }
        std::vector<CheckedTextGuardTerm> copied_guards;
        copied_guards.reserve(st.active_guards.size());
        size_t temp_budget = st.budget;
        if (!ConsumeBudget(temp_budget, 2u)) {
            st.budget = 0u;
            st.budget_exhausted = true;
            st.incomplete = true;
            return;
        }
        for (size_t g = 0u; g < st.active_guards.size(); ++g) {
            const RawCheckedTextGuard &rg = st.active_guards[g];
            if (!rg.expr || !ChargeSubtreeAndExtra(*rg.expr, 1u, temp_budget)) {
                st.budget = 0u;
                st.budget_exhausted = true;
                st.incomplete = true;
                return;
            }
            CheckedTextGuardTerm term;
            term.kind = rg.kind;
            term.needs_active_rows = condition_policy::NeedsActiveRows(*rg.expr);
            term.expr.reset(rg.expr->Copy().release());
            copied_guards.push_back(std::move(term));
        }
        st.budget = temp_budget;

        CheckedTextCastSlot slot;
        slot.cast_kind = kind;
        slot.binding = ColumnBinding(
            st.synth_table_index,
            CheckedTextSynthColBase() + static_cast<idx_t>(st.slots.size()));
        slot.target_type = ce.return_type;
        slot.source_needs_active_rows = condition_policy::NeedsActiveRows(*ce.child);
        slot.source_expr.reset(ce.child.release());
        slot.guards = std::move(copied_guards);

        const LogicalType ret_type = slot.target_type;
        const ColumnBinding bind = slot.binding;
        st.slots.push_back(std::move(slot));
        expr_ptr = make_uniq<BoundColumnRefExpression>(ret_type, bind);
        return;
    }
}

// Extracts strict/throwing VARCHAR casts under NULL-consuming parents inside
// SQL TRY(...) into bounded pre-bound native slots replaced by synthetic column
// references in the returned body tree. Refuses to publish partial extractions
// so unsupported/allowed-host sources or guard/slot/budget limits preserve the
// existing pre-extraction plan cleanly.
inline unique_ptr<Expression> PlanCheckedTextExtraction(
    const Expression &orig_child, idx_t synth_table_index, size_t &budget,
    std::vector<CheckedTextCastSlot> &slots_out) {
    slots_out.clear();
    if (budget == 0u || !HasNeededCheckedTextCast(orig_child, false)) {
        return nullptr;
    }
    size_t work_budget = budget;
    if (!ChargeSubtreeAndExtra(orig_child, 0u, work_budget)) {
        return nullptr;
    }
    unique_ptr<Expression> body = orig_child.Copy();
    CheckedTextExtractState st(synth_table_index, work_budget);
    ExtractCheckedTextCastsRecursive(body, false, false, st);
    if (st.incomplete || st.slots.empty() || HasNeededCheckedTextCast(*body, false)) {
        return nullptr;
    }
    budget = work_budget;
    slots_out = std::move(st.slots);
    return body;
}

// Structural scan for non-throwing TRY_CAST(VARCHAR -> VM-compatible scalar)
// leaves in unconditionally evaluated positions (never enters lazy CASE arms,
// COALESCE tails, or short-circuiting WHEN right-hand conjunction operands).
inline bool HasUnconditionalTryTextCast(const Expression &expr, bool select_mode) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &ce = expr.Cast<BoundCastExpression>();
        if (ClassifyTryTextCast(ce) != CheckedTextCastKind::None) {
            return true;
        }
        return ce.child && HasUnconditionalTryTextCast(*ce.child, false);
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (fn.children[i] && HasUnconditionalTryTextCast(*fn.children[i], false)) {
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        return (cmp.left && HasUnconditionalTryTextCast(*cmp.left, false)) ||
               (cmp.right && HasUnconditionalTryTextCast(*cmp.right, false));
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const auto &bw = expr.Cast<BoundBetweenExpression>();
        return (bw.input && HasUnconditionalTryTextCast(*bw.input, false)) ||
               (bw.lower && HasUnconditionalTryTextCast(*bw.lower, false)) ||
               (bw.upper && HasUnconditionalTryTextCast(*bw.upper, false));
    }
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.children.empty()) return false;
        if (select_mode) {
            return conj.children[0] && HasUnconditionalTryTextCast(*conj.children[0], true);
        }
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i] && HasUnconditionalTryTextCast(*conj.children[i], false)) {
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_CASE) {
        const auto &ce = expr.Cast<BoundCaseExpression>();
        return !ce.case_checks.empty() && ce.case_checks[0].when_expr &&
               HasUnconditionalTryTextCast(*ce.case_checks[0].when_expr, true);
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_TRY) return false;
        if (et == ExpressionType::OPERATOR_COALESCE) {
            return !op.children.empty() && op.children[0] &&
                   HasUnconditionalTryTextCast(*op.children[0], false);
        }
        if (et == ExpressionType::OPERATOR_IS_NULL ||
            et == ExpressionType::OPERATOR_IS_NOT_NULL ||
            et == ExpressionType::OPERATOR_NOT || et == ExpressionType::OPERATOR_NULLIF ||
            et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            for (size_t i = 0u; i < op.children.size(); ++i) {
                if (op.children[i] && HasUnconditionalTryTextCast(*op.children[i], false)) {
                    return true;
                }
            }
        }
        return false;
    }
    return false;
}

inline void ExtractUnconditionalTryTextCastsRecursive(unique_ptr<Expression> &expr_ptr,
                                                      bool select_mode,
                                                      idx_t synth_table_index,
                                                      size_t &budget,
                                                      bool &aborted,
                                                      std::vector<CheckedTextCastSlot> &slots) {
    if (!expr_ptr || aborted) return;
    Expression &expr = *expr_ptr;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CAST) {
        auto &ce = expr.Cast<BoundCastExpression>();
        ExtractUnconditionalTryTextCastsRecursive(ce.child, false, synth_table_index, budget,
                                                  aborted, slots);
        if (aborted) return;
        const CheckedTextCastKind kind = ClassifyTryTextCast(ce);
        if (kind == CheckedTextCastKind::None || !ce.child) return;
        if (slots.size() >= kMaxCheckedTextSlots || !CanUseAsCheckedTextSource(*ce.child) ||
            !ConsumeBudget(budget, 2u)) {
            aborted = true;
            return;
        }
        CheckedTextCastSlot slot;
        slot.cast_kind = kind;
        slot.binding = ColumnBinding(
            synth_table_index, CheckedTextSynthColBase() + static_cast<idx_t>(slots.size()));
        slot.target_type = ce.return_type;
        slot.source_needs_active_rows = condition_policy::NeedsActiveRows(*ce.child);
        slot.source_expr.reset(ce.child.release());
        const LogicalType ret_type = slot.target_type;
        const ColumnBinding bind = slot.binding;
        slots.push_back(std::move(slot));
        expr_ptr = make_uniq<BoundColumnRefExpression>(ret_type, bind);
        return;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        auto &fn = expr.Cast<BoundFunctionExpression>();
        for (size_t i = 0u; i < fn.children.size() && !aborted; ++i) {
            ExtractUnconditionalTryTextCastsRecursive(fn.children[i], false, synth_table_index,
                                                      budget, aborted, slots);
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        auto &cmp = expr.Cast<BoundComparisonExpression>();
        ExtractUnconditionalTryTextCastsRecursive(cmp.left, false, synth_table_index, budget,
                                                  aborted, slots);
        if (!aborted) {
            ExtractUnconditionalTryTextCastsRecursive(cmp.right, false, synth_table_index, budget,
                                                      aborted, slots);
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        auto &bw = expr.Cast<BoundBetweenExpression>();
        ExtractUnconditionalTryTextCastsRecursive(bw.input, false, synth_table_index, budget,
                                                  aborted, slots);
        if (!aborted) {
            ExtractUnconditionalTryTextCastsRecursive(bw.lower, false, synth_table_index, budget,
                                                      aborted, slots);
        }
        if (!aborted) {
            ExtractUnconditionalTryTextCastsRecursive(bw.upper, false, synth_table_index, budget,
                                                      aborted, slots);
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.children.empty()) return;
        if (select_mode) {
            ExtractUnconditionalTryTextCastsRecursive(conj.children[0], true, synth_table_index,
                                                      budget, aborted, slots);
            return;
        }
        for (size_t i = 0u; i < conj.children.size() && !aborted; ++i) {
            ExtractUnconditionalTryTextCastsRecursive(conj.children[i], false, synth_table_index,
                                                      budget, aborted, slots);
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_CASE) {
        auto &ce = expr.Cast<BoundCaseExpression>();
        if (!ce.case_checks.empty()) {
            ExtractUnconditionalTryTextCastsRecursive(ce.case_checks[0].when_expr, true,
                                                      synth_table_index, budget, aborted, slots);
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        auto &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_TRY) return;
        if (et == ExpressionType::OPERATOR_COALESCE) {
            if (!op.children.empty()) {
                ExtractUnconditionalTryTextCastsRecursive(op.children[0], false, synth_table_index,
                                                          budget, aborted, slots);
            }
            return;
        }
        if (et == ExpressionType::OPERATOR_IS_NULL ||
            et == ExpressionType::OPERATOR_IS_NOT_NULL ||
            et == ExpressionType::OPERATOR_NOT || et == ExpressionType::OPERATOR_NULLIF ||
            et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            for (size_t i = 0u; i < op.children.size() && !aborted; ++i) {
                ExtractUnconditionalTryTextCastsRecursive(op.children[i], false, synth_table_index,
                                                          budget, aborted, slots);
            }
        }
    }
}

// Extracts unconditionally evaluated TRY_CAST(VARCHAR -> scalar) leaves into
// synthetic column bindings so an enclosing VM-lowerable SQL TRY body (e.g.
// TRY_CAST(s AS INTEGER) + 1) can execute with kExprNullOnError in one pass.
inline unique_ptr<Expression> PlanUnconditionalTryTextExtraction(
    const Expression &expr, idx_t synth_table_index, size_t &budget,
    std::vector<CheckedTextCastSlot> &slots_out) {
    slots_out.clear();
    if (budget == 0u || !HasUnconditionalTryTextCast(expr, false)) {
        return nullptr;
    }
    size_t work_budget = budget;
    if (!ChargeSubtreeAndExtra(expr, 0u, work_budget)) {
        return nullptr;
    }
    unique_ptr<Expression> body = expr.Copy();
    bool aborted = false;
    std::vector<CheckedTextCastSlot> slots;
    ExtractUnconditionalTryTextCastsRecursive(body, false, synth_table_index, work_budget, aborted,
                                              slots);
    if (aborted || slots.empty() || body->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        return nullptr;
    }
    budget = work_budget;
    slots_out = std::move(slots);
    return body;
}

} // namespace nullable_operands
} // namespace tenzza
} // namespace duckdb
