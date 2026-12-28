// SPDX-License-Identifier: Apache-2.0
// Strict -std=c++11 unit tests for planner-owned SQL TRY (`CompiledSqlTryPlan`)
// dispatch mode, deterministic temporal handler binding, input bindings,
// monotonic bounded lowering, and fail-fast static diagnostics.
#pragma once

#include "../../engine/common/try_evaluation.hpp"
#include "plan/exec_ir.hpp"
#include "plan/expr_exec_plan.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"
#include "planner/expr_program_lowerer.hpp"

#include "duckdb/common/types/interval.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/planner.hpp"

#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace try_plan_test_detail {

struct CompiledSqlProbe {
    unique_ptr<LogicalOperator> logical_plan;
    const Expression *root_expr;
    std::shared_ptr<CompiledExprNode> compiled;
    std::string error;

    CompiledSqlProbe() : root_expr(nullptr) {}
};

inline const LogicalOperator *FindFirstProjOp(const LogicalOperator *op) {
    if (!op) return nullptr;
    if (op->type == LogicalOperatorType::LOGICAL_PROJECTION) return op;
    for (size_t i = 0u; i < op->children.size(); ++i) {
        const LogicalOperator *hit = FindFirstProjOp(op->children[i].get());
        if (hit != nullptr) return hit;
    }
    return nullptr;
}

inline CompiledSqlProbe CompileSqlTryQuery(Connection &con, const std::string &sql) {
    CompiledSqlProbe out;
    Parser parser;
    parser.ParseQuery(sql);
    if (parser.statements.empty()) {
        out.error = "Parser produced no statement";
        return out;
    }
    Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    out.logical_plan = std::move(planner.plan);
    if (out.logical_plan) {
        out.logical_plan->ResolveOperatorTypes();
    }
    const LogicalOperator *proj = FindFirstProjOp(out.logical_plan.get());
    if (proj != nullptr && !proj->expressions.empty() && proj->expressions[0]) {
        out.root_expr = proj->expressions[0].get();
        out.compiled = CompilePhysicalExprNode(*out.root_expr, &out.error);
    }
    return out;
}

inline unique_ptr<BoundFunctionExpression> MakeTrySyntheticFn(
    const std::string &name, const LogicalType &ret_type,
    vector<unique_ptr<Expression>> &&children) {
    vector<LogicalType> arg_types;
    arg_types.reserve(children.size());
    for (size_t i = 0u; i < children.size(); ++i) {
        arg_types.push_back(children[i] ? children[i]->return_type : LogicalType::SQLNULL);
    }
    ScalarFunction sf(name, arg_types, ret_type, nullptr);
    return make_uniq<BoundFunctionExpression>(ret_type, sf, std::move(children), nullptr);
}

inline bool ExprHasDoubleTryWrapper(const Expression &expr) {
    if (expr.GetExpressionType() == ExpressionType::OPERATOR_TRY) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if (!op.children.empty() && op.children[0] &&
            op.children[0]->GetExpressionType() == ExpressionType::OPERATOR_TRY) {
            return true;
        }
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        if (!found && ExprHasDoubleTryWrapper(ch)) found = true;
    });
    return found;
}

inline size_t CountAstExprNodes(const Expression &expr) {
    size_t count = 1u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        count += CountAstExprNodes(ch);
    });
    return count;
}

inline size_t CountCompiledExprNodes(const CompiledExprNode &node) {
    size_t count = 1u;
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i]) {
            count += CountCompiledExprNodes(*node.children[i]);
        }
    }
    return count;
}

inline bool CompiledTreeHasDoubleTry(const CompiledExprNode &node) {
    if (node.kind == ExprOpDispatchKind::SqlTryOperator && !node.children.empty() &&
        node.children[0] && node.children[0]->kind == ExprOpDispatchKind::SqlTryOperator) {
        return true;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && CompiledTreeHasDoubleTry(*node.children[i])) {
            return true;
        }
    }
    return false;
}

} // namespace try_plan_test_detail

inline void TestSqlTryPlanCompilation(void (*check)(bool, const std::string &, int)) {
    using namespace try_plan_test_detail;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    auto seed = con.Query(
        "CREATE TABLE t_try ("
        "  id INTEGER, a BIGINT, s VARCHAR, d DATE, ts TIMESTAMP,"
        "  iv INTERVAL, n BIGINT, h BIGINT, y BIGINT, z DOUBLE, u UUID, b BOOLEAN"
        ");");
    check(!seed->HasError(), "seed t_try table", __LINE__);

    con.BeginTransaction();

    // 1. IntervalParse modes (Value, IsNull, IsNotNull)
    {
        auto p_val = CompileSqlTryQuery(con, "SELECT TRY(s::INTERVAL) FROM t_try");
        check(p_val.compiled && p_val.compiled->kind == ExprOpDispatchKind::SqlTryOperator &&
                  p_val.compiled->sql_try_plan &&
                  p_val.compiled->sql_try_plan->exec_mode == SqlTryExecMode::IntervalParse &&
                  p_val.compiled->sql_try_plan->interval_parse == IntervalParseOp::Value &&
                  !p_val.compiled->sql_try_plan->allow_masked_host &&
                  !p_val.compiled->sql_try_plan->host_op_expr &&
                  p_val.compiled->sql_try_plan->bound_primary_expr != nullptr &&
                  p_val.compiled->children.size() == 1u &&
                  p_val.compiled->children[0]->source_expr ==
                      p_val.compiled->sql_try_plan->bound_primary_expr &&
                  p_val.compiled->sql_try_plan->inputs.size() == 1u &&
                  !p_val.compiled->sql_try_plan->inputs[0].is_bound_ref &&
                  !CompiledExprTreeHasUnset(*p_val.compiled),
              "TRY(s::INTERVAL) stamps IntervalParse(Value) with pre-bound input", __LINE__);

        auto p_isn = CompileSqlTryQuery(con, "SELECT TRY(TRY_CAST(s AS INTERVAL) IS NULL) FROM t_try");
        check(p_isn.compiled && p_isn.compiled->sql_try_plan &&
                  p_isn.compiled->sql_try_plan->exec_mode == SqlTryExecMode::IntervalParse &&
                  p_isn.compiled->sql_try_plan->interval_parse == IntervalParseOp::IsNull &&
                  !p_isn.compiled->sql_try_plan->allow_masked_host &&
                  !CompiledExprTreeHasUnset(*p_isn.compiled),
              "TRY(TRY_CAST(s AS INTERVAL) IS NULL) stamps IntervalParse(IsNull)", __LINE__);

        auto p_isnn =
            CompileSqlTryQuery(con, "SELECT TRY(TRY_CAST(s AS INTERVAL) IS NOT NULL) FROM t_try");
        check(p_isnn.compiled && p_isnn.compiled->sql_try_plan &&
                  p_isnn.compiled->sql_try_plan->exec_mode == SqlTryExecMode::IntervalParse &&
                  p_isnn.compiled->sql_try_plan->interval_parse == IntervalParseOp::IsNotNull &&
                  !p_isnn.compiled->sql_try_plan->allow_masked_host &&
                  !CompiledExprTreeHasUnset(*p_isnn.compiled),
              "TRY(TRY_CAST(s AS INTERVAL) IS NOT NULL) stamps IntervalParse(IsNotNull)", __LINE__);
    }

    // 2. CheckedCast (no spurious TRY wrapper around infallible leaf; isolates fallible source)
    {
        auto p_plain = CompileSqlTryQuery(con, "SELECT TRY(CAST(ts AS TIME)) FROM t_try");
        check(p_plain.compiled && p_plain.compiled->sql_try_plan &&
                  p_plain.compiled->sql_try_plan->exec_mode == SqlTryExecMode::CheckedCast &&
                  p_plain.compiled->sql_try_plan->checked_cast_spec != 0u &&
                  !p_plain.compiled->sql_try_plan->allow_masked_host &&
                  p_plain.compiled->sql_try_plan->primary_expr &&
                  p_plain.compiled->sql_try_plan->primary_expr->GetExpressionType() !=
                      ExpressionType::OPERATOR_TRY &&
                  !CompiledExprTreeHasUnset(*p_plain.compiled),
              "TRY(CAST(ts AS TIME)) stamps CheckedCast without spurious TRY wrapper", __LINE__);

        auto p_fall =
            CompileSqlTryQuery(con, "SELECT TRY(TRY_CAST(d + n * iv AS TIMESTAMP_NS)) FROM t_try");
        check(p_fall.compiled && p_fall.compiled->sql_try_plan &&
                  p_fall.compiled->sql_try_plan->exec_mode == SqlTryExecMode::CheckedCast &&
                  p_fall.compiled->sql_try_plan->checked_cast_spec != 0u &&
                  p_fall.compiled->sql_try_plan->primary_expr &&
                  p_fall.compiled->sql_try_plan->primary_expr->GetExpressionType() ==
                      ExpressionType::OPERATOR_TRY &&
                  !CompiledExprTreeHasUnset(*p_fall.compiled),
              "TRY(TRY_CAST(d + n * iv AS TIMESTAMP_NS)) isolates fallible source", __LINE__);
    }

    // 3. Direct VmNullOnError (zero strict-then-switch, zero AST duplication)
    {
        const char *const kVmQueries[] = {
            "SELECT TRY(a + 1) FROM t_try",
            "SELECT TRY(coalesce(a + 1, -7)) FROM t_try",
            "SELECT TRY((a + 1) IS NULL) FROM t_try",
            "SELECT TRY(CASE WHEN id % 2 = 0 THEN 3 ELSE a + 1 END) FROM t_try",
            "SELECT TRY((a + 1) > 0 AND id > 0) FROM t_try",
            "SELECT TRY(TRY(a + 1)) FROM t_try",
        };
        for (size_t i = 0u; i < sizeof(kVmQueries) / sizeof(kVmQueries[0]); ++i) {
            auto p = CompileSqlTryQuery(con, kVmQueries[i]);
            check(p.compiled && p.compiled->sql_try_plan &&
                      !p.compiled->sql_try_plan->allow_masked_host &&
                      !p.compiled->sql_try_plan->host_op_expr &&
                      !CompiledTreeHasDoubleTry(*p.compiled) &&
                      !CompiledExprTreeHasUnset(*p.compiled),
                  std::string("VM TRY compiles cleanly without double-TRY: ") + kVmQueries[i],
                  __LINE__);
#ifndef __APPLE__
            check(p.compiled && p.compiled->sql_try_plan &&
                      p.compiled->sql_try_plan->exec_mode == SqlTryExecMode::VmNullOnError &&
                      p.compiled->sql_try_plan->error_isolation_mode ==
                          SqlTryErrorIsolationMode::None &&
                      p.compiled->sql_try_plan->vm_null_on_error_prog &&
                      (p.compiled->sql_try_plan->vm_null_on_error_prog->program.flags &
                       ::tenzza::try_evaluation::kExprNullOnError) != 0u &&
                      !p.compiled->sql_try_plan->primary_expr,
                  std::string("VM TRY stamps direct VmNullOnError without AST rewrite: ") +
                      kVmQueries[i],
                  __LINE__);
#endif
        }
    }

    // 4. Direct TemporalNullOnError with unique planner-bound handler (core DuckDB functions only;
    //    ICU make_timestamptz SQL coverage lives in tests/test_try_plan_dispatch.py).
    {
        auto p_cal = CompileSqlTryQuery(con, "SELECT TRY(d + n * iv) FROM t_try");
        const bool ok_cal =
            p_cal.compiled && p_cal.compiled->sql_try_plan &&
            p_cal.compiled->sql_try_plan->exec_mode == SqlTryExecMode::TemporalNullOnError &&
            p_cal.compiled->sql_try_plan->temporal_handler == SqlTryTemporalHandler::TemporalExt &&
            !p_cal.compiled->sql_try_plan->allow_masked_host &&
            p_cal.compiled->sql_try_plan->primary_expr &&
            p_cal.compiled->children.size() == 1u &&
            p_cal.compiled->children[0]->source_expr ==
                p_cal.compiled->sql_try_plan->primary_expr.get() &&
            !CompiledExprTreeHasUnset(*p_cal.compiled);
        check(ok_cal, "TRY(d + n * iv) binds direct TemporalNullOnError(TemporalExt)", __LINE__);
        if (ok_cal) {
            PhysicalExprPlan plan;
            plan.compiled = true;
            plan.root_exprs.push_back(p_cal.compiled);
            const auto &prim_fn =
                p_cal.compiled->sql_try_plan->primary_expr->Cast<BoundFunctionExpression>();
            const Expression *nested_try = nullptr;
            for (size_t i = 0u; i < prim_fn.children.size(); ++i) {
                if (prim_fn.children[i] &&
                    prim_fn.children[i]->GetExpressionType() == ExpressionType::OPERATOR_TRY) {
                    nested_try = prim_fn.children[i].get();
                }
            }
            const CompiledExprNode *found = FindCompiledExpr(plan, nested_try);
            check(nested_try != nullptr && found != nullptr &&
                      found->kind == ExprOpDispatchKind::SqlTryOperator && found->sql_try_plan &&
                      found->sql_try_plan->exec_mode == SqlTryExecMode::TemporalNullOnError &&
                      found->sql_try_plan->temporal_handler ==
                          SqlTryTemporalHandler::DynScalarSpec,
                  "FindCompiledExpr discovers nested TRY(n * iv) bound to DynScalarSpec", __LINE__);
        }

        const char *const kDynSpecTemporalQueries[] = {
            "SELECT TRY(make_time(h, 0, 0)) FROM t_try",
            "SELECT TRY(make_time(a + 1, 0, 0)) FROM t_try",
            "SELECT TRY(make_timestamp_ns(a)) FROM t_try",
            "SELECT TRY(n * iv) FROM t_try",
            "SELECT TRY(iv / z) FROM t_try",
        };
        for (size_t i = 0u; i < sizeof(kDynSpecTemporalQueries) / sizeof(kDynSpecTemporalQueries[0]);
             ++i) {
            auto pt = CompileSqlTryQuery(con, kDynSpecTemporalQueries[i]);
            check(pt.compiled && pt.compiled->sql_try_plan &&
                      pt.compiled->sql_try_plan->exec_mode == SqlTryExecMode::TemporalNullOnError &&
                      pt.compiled->sql_try_plan->temporal_handler ==
                          SqlTryTemporalHandler::DynScalarSpec &&
                      pt.compiled->sql_try_plan->error_isolation_mode ==
                          SqlTryErrorIsolationMode::BinarySplit &&
                      !pt.compiled->sql_try_plan->allow_masked_host &&
                      pt.compiled->children.size() == 1u &&
                      pt.compiled->children[0]->source_expr ==
                          pt.compiled->sql_try_plan->bound_primary_expr &&
                      pt.compiled->children[0]->spec_id != 0u &&
                      (pt.compiled->children[0]->flags & expr_plan_flags::kDynSpecPostKey) == 0u &&
                      !CompiledExprTreeHasUnset(*pt.compiled),
                  std::string("Core temporal TRY binds DynScalarSpec + spec_id: ") +
                      kDynSpecTemporalQueries[i],
                  __LINE__);
        }

        const char *const kTemporalExtQueries[] = {
            "SELECT TRY(to_seconds(z)) FROM t_try",
            "SELECT TRY(age(ts, ts)) FROM t_try",
            "SELECT TRY(d + iv) FROM t_try",
        };
        for (size_t i = 0u; i < sizeof(kTemporalExtQueries) / sizeof(kTemporalExtQueries[0]); ++i) {
            auto pt = CompileSqlTryQuery(con, kTemporalExtQueries[i]);
            check(pt.compiled && pt.compiled->sql_try_plan &&
                      pt.compiled->sql_try_plan->exec_mode == SqlTryExecMode::TemporalNullOnError &&
                      pt.compiled->sql_try_plan->temporal_handler ==
                          SqlTryTemporalHandler::TemporalExt &&
                      pt.compiled->sql_try_plan->error_isolation_mode ==
                          SqlTryErrorIsolationMode::BinarySplit &&
                      !pt.compiled->sql_try_plan->allow_masked_host &&
                      pt.compiled->children.size() == 1u &&
                      pt.compiled->children[0]->source_expr ==
                          pt.compiled->sql_try_plan->bound_primary_expr &&
                      !CompiledExprTreeHasUnset(*pt.compiled),
                  std::string("Core temporal TRY binds TemporalExt: ") + kTemporalExtQueries[i],
                  __LINE__);
        }
    }

    // 5. Single-plan nullable primary expressions (CAST, strptime, interval consumer, null consumer)
    {
        auto p_cast = CompileSqlTryQuery(con, "SELECT TRY(CAST(s AS INTEGER)) FROM t_try");
        check(p_cast.compiled && p_cast.compiled->sql_try_plan &&
                  p_cast.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
                  !p_cast.compiled->sql_try_plan->allow_masked_host &&
                  p_cast.compiled->sql_try_plan->primary_expr &&
                  p_cast.compiled->children.size() == 1u &&
                  p_cast.compiled->children[0]->kind == ExprOpDispatchKind::TryCast &&
                  !CompiledExprTreeHasUnset(*p_cast.compiled),
              "TRY(CAST(s AS INTEGER)) binds TryCast primary directly", __LINE__);

        auto p_strp =
            CompileSqlTryQuery(con, "SELECT TRY(strptime(s, '%Y-%m-%d')) FROM t_try");
        check(p_strp.compiled && p_strp.compiled->sql_try_plan &&
                  p_strp.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
                  !p_strp.compiled->sql_try_plan->allow_masked_host &&
                  p_strp.compiled->sql_try_plan->primary_expr &&
                  p_strp.compiled->children.size() == 1u &&
                  p_strp.compiled->children[0]->kind == ExprOpDispatchKind::DynamicString &&
                  p_strp.compiled->children[0]->canonical_name == "__tenzza_try_op_strptime" &&
                  !CompiledExprTreeHasUnset(*p_strp.compiled),
              "TRY(strptime) binds DynamicString(__tenzza_try_op_strptime) primary directly",
              __LINE__);

        auto p_day = CompileSqlTryQuery(con, "SELECT TRY(day(s::INTERVAL)) FROM t_try");
        check(p_day.compiled && p_day.compiled->sql_try_plan &&
                  p_day.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
                  !p_day.compiled->sql_try_plan->allow_masked_host &&
                  p_day.compiled->sql_try_plan->primary_expr &&
                  !CompiledExprTreeHasUnset(*p_day.compiled),
              "TRY(day(s::INTERVAL)) binds nullable primary and denies host fallback", __LINE__);

        auto p_add = CompileSqlTryQuery(con, "SELECT TRY(s::INTEGER + 10) FROM t_try");
        check(p_add.compiled && p_add.compiled->sql_try_plan &&
                  p_add.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
                  p_add.compiled->sql_try_plan->error_isolation_mode ==
                      SqlTryErrorIsolationMode::BinarySplit &&
                  p_add.compiled->sql_try_plan->primary_expr &&
                  p_add.compiled->children.size() == 1u &&
                  p_add.compiled->children[0]->source_expr ==
                      p_add.compiled->sql_try_plan->primary_expr.get() &&
                  !p_add.compiled->sql_try_plan->allow_masked_host &&
                  !CompiledExprTreeHasUnset(*p_add.compiled),
              "TRY(s::INTEGER + 10) lowers single primary TRY_CAST + 10 without duplicate AST",
              __LINE__);

        // 5a. Genuinely infallible INTERVAL column tail (`iv`): guarded CASE without spurious
        //     OPERATOR_TRY wrapper around the tail.
        auto p_coal_col =
            CompileSqlTryQuery(con, "SELECT TRY(coalesce(n * iv, iv)) FROM t_try");
        const bool ok_coal_col =
            p_coal_col.compiled && p_coal_col.compiled->sql_try_plan &&
            p_coal_col.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
            !p_coal_col.compiled->sql_try_plan->allow_masked_host &&
            p_coal_col.compiled->sql_try_plan->primary_expr &&
            p_coal_col.compiled->sql_try_plan->primary_expr->GetExpressionClass() ==
                ExpressionClass::BOUND_CASE &&
            !CompiledTreeHasDoubleTry(*p_coal_col.compiled) &&
            !CompiledExprTreeHasUnset(*p_coal_col.compiled);
        check(ok_coal_col, "TRY(coalesce(n * iv, iv)) lowers single guarded CASE", __LINE__);
        if (ok_coal_col) {
            const auto &cs =
                p_coal_col.compiled->sql_try_plan->primary_expr->Cast<BoundCaseExpression>();
            const bool compiled_tail_plain =
                p_coal_col.compiled->children.size() == 1u && p_coal_col.compiled->children[0] &&
                p_coal_col.compiled->children[0]->kind == ExprOpDispatchKind::CaseWhen &&
                p_coal_col.compiled->children[0]->children.size() == 3u &&
                p_coal_col.compiled->children[0]->children[1] &&
                p_coal_col.compiled->children[0]->children[1]->kind ==
                    ExprOpDispatchKind::ColumnRef;
            check(!cs.case_checks.empty() && cs.case_checks[0].when_expr &&
                      cs.case_checks[0].then_expr &&
                      cs.case_checks[0].then_expr->GetExpressionClass() ==
                          ExpressionClass::BOUND_COLUMN_REF &&
                      cs.case_checks[0].then_expr->GetExpressionType() !=
                          ExpressionType::OPERATOR_TRY &&
                      cs.else_expr &&
                      cs.else_expr->GetExpressionType() == ExpressionType::OPERATOR_TRY &&
                      compiled_tail_plain,
                  "Infallible INTERVAL column COALESCE tail is not wrapped in spurious OPERATOR_TRY",
                  __LINE__);
        }

        // 5b. Genuinely infallible typed INTERVAL constant tail (`BoundConstantExpression`
        //     holding `Value::INTERVAL`): guarded CASE without spurious OPERATOR_TRY wrapper.
        unique_ptr<Expression> const_try_expr;
        std::shared_ptr<CompiledExprNode> p_coal_const;
        if (p_coal_col.root_expr != nullptr &&
            p_coal_col.root_expr->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            p_coal_col.root_expr->GetExpressionType() == ExpressionType::OPERATOR_TRY) {
            const auto &try_op = p_coal_col.root_expr->Cast<BoundOperatorExpression>();
            if (try_op.children.size() == 1u && try_op.children[0] &&
                try_op.children[0]->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
                try_op.children[0]->GetExpressionType() == ExpressionType::OPERATOR_COALESCE) {
                const auto &coal_op = try_op.children[0]->Cast<BoundOperatorExpression>();
                if (coal_op.children.size() == 2u && coal_op.children[0]) {
                    interval_t iv_12h;
                    iv_12h.months = 0;
                    iv_12h.days = 0;
                    iv_12h.micros = 12LL * 3600LL * 1000000LL;
                    auto const_coal = make_uniq<BoundOperatorExpression>(
                        ExpressionType::OPERATOR_COALESCE, LogicalType::INTERVAL);
                    const_coal->children.push_back(coal_op.children[0]->Copy());
                    const_coal->children.push_back(
                        make_uniq<BoundConstantExpression>(Value::INTERVAL(iv_12h)));
                    const_try_expr = make_uniq<BoundOperatorExpression>(
                        ExpressionType::OPERATOR_TRY, LogicalType::INTERVAL);
                    const_try_expr->Cast<BoundOperatorExpression>().children.push_back(
                        std::move(const_coal));
                    p_coal_const = CompilePhysicalExprNode(*const_try_expr);
                }
            }
        }
        const bool ok_coal_const =
            p_coal_const && p_coal_const->sql_try_plan &&
            p_coal_const->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
            !p_coal_const->sql_try_plan->allow_masked_host &&
            p_coal_const->sql_try_plan->primary_expr &&
            p_coal_const->sql_try_plan->primary_expr->GetExpressionClass() ==
                ExpressionClass::BOUND_CASE &&
            !CompiledTreeHasDoubleTry(*p_coal_const) &&
            !CompiledExprTreeHasUnset(*p_coal_const);
        check(ok_coal_const,
              "TRY(coalesce(n * iv, Value::INTERVAL(12h))) lowers single guarded CASE", __LINE__);
        if (ok_coal_const) {
            const auto &cs =
                p_coal_const->sql_try_plan->primary_expr->Cast<BoundCaseExpression>();
            const bool compiled_tail_const =
                p_coal_const->children.size() == 1u && p_coal_const->children[0] &&
                p_coal_const->children[0]->kind == ExprOpDispatchKind::CaseWhen &&
                p_coal_const->children[0]->children.size() == 3u &&
                p_coal_const->children[0]->children[1] &&
                p_coal_const->children[0]->children[1]->kind == ExprOpDispatchKind::Constant;
            check(!cs.case_checks.empty() && cs.case_checks[0].when_expr &&
                      cs.case_checks[0].then_expr &&
                      cs.case_checks[0].then_expr->GetExpressionClass() ==
                          ExpressionClass::BOUND_CONSTANT &&
                      cs.case_checks[0].then_expr->GetExpressionType() !=
                          ExpressionType::OPERATOR_TRY &&
                      cs.else_expr &&
                      cs.else_expr->GetExpressionType() == ExpressionType::OPERATOR_TRY &&
                      compiled_tail_const,
                  "Infallible typed INTERVAL constant COALESCE tail is not wrapped in spurious "
                  "OPERATOR_TRY",
                  __LINE__);
        }

        // 5c. Unoptimized SQL literal `INTERVAL '12 hours'` (bound as fallible VARCHAR->INTERVAL
        //     BoundCastExpression before optimizer constant folding): lowers to a single guarded
        //     lazy CASE whose genuine-NULL THEN arm isolates the cast via IntervalParse(Value) and
        //     whose ELSE arm isolates `n * iv` via TemporalNullOnError(DynScalarSpec).
        auto p_coal =
            CompileSqlTryQuery(con, "SELECT TRY(coalesce(n * iv, INTERVAL '12 hours')) FROM t_try");
        const bool ok_coal =
            p_coal.compiled && p_coal.compiled->sql_try_plan &&
            p_coal.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
            !p_coal.compiled->sql_try_plan->allow_masked_host &&
            p_coal.compiled->sql_try_plan->primary_expr &&
            p_coal.compiled->sql_try_plan->primary_expr->GetExpressionClass() ==
                ExpressionClass::BOUND_CASE &&
            !CompiledTreeHasDoubleTry(*p_coal.compiled) &&
            !CompiledExprTreeHasUnset(*p_coal.compiled);
        check(ok_coal, "TRY(coalesce(n * iv, INTERVAL '12 hours')) lowers single guarded CASE",
              __LINE__);
        if (ok_coal) {
            const auto &cs =
                p_coal.compiled->sql_try_plan->primary_expr->Cast<BoundCaseExpression>();
            const bool lazy_arms_ok =
                p_coal.compiled->children.size() == 1u && p_coal.compiled->children[0] &&
                p_coal.compiled->children[0]->kind == ExprOpDispatchKind::CaseWhen &&
                p_coal.compiled->children[0]->children.size() == 3u &&
                p_coal.compiled->children[0]->children[1] &&
                p_coal.compiled->children[0]->children[1]->kind ==
                    ExprOpDispatchKind::SqlTryOperator &&
                p_coal.compiled->children[0]->children[1]->sql_try_plan &&
                p_coal.compiled->children[0]->children[1]->sql_try_plan->exec_mode ==
                    SqlTryExecMode::IntervalParse &&
                p_coal.compiled->children[0]->children[1]->sql_try_plan->interval_parse ==
                    IntervalParseOp::Value &&
                !p_coal.compiled->children[0]->children[1]->sql_try_plan->allow_masked_host &&
                p_coal.compiled->children[0]->children[2] &&
                p_coal.compiled->children[0]->children[2]->kind ==
                    ExprOpDispatchKind::SqlTryOperator &&
                p_coal.compiled->children[0]->children[2]->sql_try_plan &&
                p_coal.compiled->children[0]->children[2]->sql_try_plan->exec_mode ==
                    SqlTryExecMode::TemporalNullOnError &&
                p_coal.compiled->children[0]->children[2]->sql_try_plan->temporal_handler ==
                    SqlTryTemporalHandler::DynScalarSpec;
            check(!cs.case_checks.empty() && cs.case_checks[0].when_expr &&
                      cs.case_checks[0].then_expr &&
                      cs.case_checks[0].then_expr->GetExpressionType() ==
                          ExpressionType::OPERATOR_TRY &&
                      cs.else_expr &&
                      cs.else_expr->GetExpressionType() == ExpressionType::OPERATOR_TRY &&
                      !ExprHasDoubleTryWrapper(*p_coal.compiled->sql_try_plan->primary_expr) &&
                      lazy_arms_ok,
                  "Unoptimized INTERVAL literal COALESCE tail stays lazily guarded under CASE with "
                  "IntervalParse(Value) THEN arm and TemporalNullOnError ELSE arm",
                  __LINE__);
        }
    }

    // 6. ConstantNullOnError, levenshtein sentinel (including inside lazy CASE), & nested TRY
    {
        auto p_const =
            CompileSqlTryQuery(con, "SELECT TRY(9223372036854775807::BIGINT + 1) FROM t_try");
        check(p_const.compiled && p_const.compiled->sql_try_plan &&
                  p_const.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
                  p_const.compiled->sql_try_plan->inputs.empty() &&
                  p_const.compiled->sql_try_plan->error_isolation_mode ==
                      SqlTryErrorIsolationMode::ConstantNullOnError &&
                  !CompiledExprTreeHasUnset(*p_const.compiled),
              "Constant-only TRY expression stamps ConstantNullOnError", __LINE__);

        auto p_lev = CompileSqlTryQuery(con, "SELECT TRY(levenshtein(s, 'abc')) FROM t_try");
        check(p_lev.compiled && p_lev.compiled->sql_try_plan &&
                  p_lev.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
                  !p_lev.compiled->sql_try_plan->allow_masked_host &&
                  !p_lev.compiled->sql_try_plan->host_op_expr &&
                  p_lev.compiled->children.size() == 1u &&
                  p_lev.compiled->children[0]->kind == ExprOpDispatchKind::AllowedMaskedHost &&
                  !CompiledExprTreeHasUnset(*p_lev.compiled),
              "TRY(levenshtein) preserves AllowedMaskedHost sentinel without broadening host scope",
              __LINE__);

        auto p_lev_case = CompileSqlTryQuery(
            con, "SELECT TRY(CASE WHEN id % 2 = 3 THEN levenshtein(s, 'abc') ELSE 4 END) FROM t_try");
        check(p_lev_case.compiled && p_lev_case.compiled->sql_try_plan &&
                  p_lev_case.compiled->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
                  !p_lev_case.compiled->sql_try_plan->allow_masked_host &&
                  !p_lev_case.compiled->sql_try_plan->primary_expr &&
                  !CompiledExprTreeHasUnset(*p_lev_case.compiled),
              "TRY(CASE ... THEN levenshtein ...) preserves lazy CASE without rewriting sentinel",
              __LINE__);

        auto p_case_try = CompileSqlTryQuery(
            con, "SELECT TRY(CASE WHEN id % 2 = 0 THEN TRY(a + 1) ELSE 0 END) FROM t_try");
        check(p_case_try.compiled && p_case_try.compiled->sql_try_plan &&
                  !CompiledTreeHasDoubleTry(*p_case_try.compiled) &&
                  !CompiledExprTreeHasUnset(*p_case_try.compiled),
              "TRY(CASE ... THEN TRY(...) ELSE 0) does not double-wrap OPERATOR_TRY", __LINE__);
    }

    con.Rollback();

    // 7. Synthetic MaskedHostSlab vs lazy CASE host permission + synthetic make_timestamptz(7)
    {
        auto uuid_ref = make_uniq<BoundReferenceExpression>(LogicalType::UUID, 4);
        auto bad_cast = make_uniq<BoundCastExpression>(std::move(uuid_ref), LogicalType::INTEGER,
                                                       BoundCastInfo(nullptr), false);
        auto try_cast =
            make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY, LogicalType::INTEGER);
        try_cast->children.push_back(std::move(bad_cast));
        auto p_slab = CompilePhysicalExprNode(*try_cast);
        const bool ok_slab = p_slab && p_slab->sql_try_plan &&
                             p_slab->sql_try_plan->exec_mode == SqlTryExecMode::MaskedHostSlab &&
                             p_slab->sql_try_plan->allow_masked_host &&
                             p_slab->sql_try_plan->inputs.size() == 1u &&
                             p_slab->sql_try_plan->inputs[0].is_bound_ref &&
                             p_slab->sql_try_plan->inputs[0].ref_index == 4u &&
                             p_slab->sql_try_plan->host_op_expr != nullptr &&
                             !CompiledExprTreeHasUnset(*p_slab);
        check(ok_slab, "Unsupported TRY(CAST(ref(4) AS INT)) pre-binds MaskedHostSlab + ref(4)",
              __LINE__);
        if (ok_slab) {
            const auto &hop =
                p_slab->sql_try_plan->host_op_expr->Cast<BoundOperatorExpression>();
            const auto &hcast = hop.children[0]->Cast<BoundCastExpression>();
            check(hcast.child && hcast.child->GetExpressionClass() == ExpressionClass::BOUND_REF &&
                      hcast.child->Cast<BoundReferenceExpression>().index == 0u,
                  "MaskedHostSlab host_op_expr rebinds positional ref(4) -> dense ref(0)", __LINE__);
        }

        vector<unique_ptr<Expression>> mixed_args;
        mixed_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(10, 2)));
        mixed_args.push_back(make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, 5));
        mixed_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(10, 2)));
        auto host_fn =
            MakeTrySyntheticFn("unknown_host_fn", LogicalType::INTEGER, std::move(mixed_args));
        auto try_mixed =
            make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY, LogicalType::INTEGER);
        try_mixed->children.push_back(std::move(host_fn));
        auto p_mixed = CompilePhysicalExprNode(*try_mixed);
        const bool ok_mixed =
            p_mixed && p_mixed->sql_try_plan &&
            p_mixed->sql_try_plan->exec_mode == SqlTryExecMode::MaskedHostSlab &&
            p_mixed->sql_try_plan->allow_masked_host &&
            p_mixed->sql_try_plan->error_isolation_mode == SqlTryErrorIsolationMode::None &&
            p_mixed->sql_try_plan->inputs.size() == 2u &&
            !p_mixed->sql_try_plan->inputs[0].is_bound_ref &&
            p_mixed->sql_try_plan->inputs[0].binding == ColumnBinding(10, 2) &&
            p_mixed->sql_try_plan->inputs[1].is_bound_ref &&
            p_mixed->sql_try_plan->inputs[1].ref_index == 5u &&
            p_mixed->sql_try_plan->host_op_expr != nullptr &&
            !CompiledExprTreeHasUnset(*p_mixed);
        check(ok_mixed, "TRY(unknown_host_fn) selects MaskedHostSlab with deduplicated mixed refs",
              __LINE__);
        if (ok_mixed) {
            const auto &hfn = p_mixed->sql_try_plan->host_op_expr->Cast<BoundOperatorExpression>()
                                  .children[0]
                                  ->Cast<BoundFunctionExpression>();
            check(hfn.children.size() == 3u &&
                      hfn.children[0]->Cast<BoundReferenceExpression>().index == 0u &&
                      hfn.children[1]->Cast<BoundReferenceExpression>().index == 1u &&
                      hfn.children[2]->Cast<BoundReferenceExpression>().index == 0u,
                  "TRY(unknown_host_fn) host_op_expr maps mixed refs to dense positional 0, 1, 0",
                  __LINE__);
        }

        // Host permission inside lazy CASE must NOT select MaskedHostSlab.
        vector<unique_ptr<Expression>> arm_args;
        arm_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(11, 0)));
        auto arm_host =
            MakeTrySyntheticFn("unknown_host_fn", LogicalType::INTEGER, std::move(arm_args));
        auto lazy_case = make_uniq<BoundCaseExpression>(
            make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, ColumnBinding(11, 1)),
            std::move(arm_host), make_uniq<BoundConstantExpression>(Value::INTEGER(4)));
        auto try_lazy_host =
            make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY, LogicalType::INTEGER);
        try_lazy_host->children.push_back(std::move(lazy_case));
        auto p_lazy = CompilePhysicalExprNode(*try_lazy_host);
        check(p_lazy && p_lazy->sql_try_plan &&
                  p_lazy->sql_try_plan->exec_mode == SqlTryExecMode::Evaluate &&
                  p_lazy->sql_try_plan->allow_masked_host &&
                  !p_lazy->sql_try_plan->host_op_expr &&
                  !CompiledExprTreeHasUnset(*p_lazy),
              "TRY(CASE ... THEN unknown_host_fn ELSE 4) keeps Evaluate + host permission, no slab",
              __LINE__);

        // Synthetic 7-arg make_timestamptz(..., 'UTC') verifies TemporalExt without ICU catalog.
        vector<unique_ptr<Expression>> tz_args;
        for (idx_t c = 0u; c < 5u; ++c) {
            tz_args.push_back(
                make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(12, c)));
        }
        tz_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::DOUBLE, ColumnBinding(12, 5u)));
        tz_args.push_back(make_uniq<BoundConstantExpression>(Value("UTC")));
        auto tz_fn = MakeTrySyntheticFn("make_timestamptz", LogicalType::TIMESTAMP_TZ,
                                        std::move(tz_args));
        auto try_tz = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY,
                                                         LogicalType::TIMESTAMP_TZ);
        try_tz->children.push_back(std::move(tz_fn));
        auto p_tz = CompilePhysicalExprNode(*try_tz);
        check(p_tz && p_tz->sql_try_plan &&
                  p_tz->sql_try_plan->exec_mode == SqlTryExecMode::TemporalNullOnError &&
                  p_tz->sql_try_plan->temporal_handler == SqlTryTemporalHandler::TemporalExt &&
                  !p_tz->sql_try_plan->allow_masked_host &&
                  !CompiledExprTreeHasUnset(*p_tz),
              "Synthetic make_timestamptz(7, 'UTC') binds TemporalNullOnError(TemporalExt)",
              __LINE__);
    }

    // 8. Bounded growth & monotonic budget tests (no exponential blowup or redundant TRY wrappers)
    {
        // 8a. E0 = x, E(n+1) = TRY(CASE WHEN b_n THEN E(n) ELSE CAST(s_n AS INT) END) for n = 24.
        unique_ptr<Expression> chain =
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(20, 0));
        for (idx_t lv = 0u; lv < 24u; ++lv) {
            auto cond = make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN,
                                                            ColumnBinding(20, 1u + lv * 2u));
            auto s_col = make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR,
                                                             ColumnBinding(20, 2u + lv * 2u));
            auto strict_cast = make_uniq<BoundCastExpression>(
                std::move(s_col), LogicalType::INTEGER, BoundCastInfo(nullptr), false);
            auto cs = make_uniq<BoundCaseExpression>(std::move(cond), std::move(chain),
                                                     std::move(strict_cast));
            auto wrap = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY,
                                                           LogicalType::INTEGER);
            wrap->children.push_back(std::move(cs));
            chain = std::move(wrap);
        }
        const size_t chain_ast_nodes = CountAstExprNodes(*chain);
        std::string chain_err;
        auto p_chain = CompilePhysicalExprNode(*chain, &chain_err);
        const size_t chain_compiled_nodes = p_chain ? CountCompiledExprNodes(*p_chain) : 0u;
        const bool else_is_try_cast =
            p_chain && p_chain->children.size() == 1u && p_chain->children[0] &&
            p_chain->children[0]->kind == ExprOpDispatchKind::CaseWhen &&
            p_chain->children[0]->children.size() == 3u &&
            p_chain->children[0]->children[2] &&
            p_chain->children[0]->children[2]->kind == ExprOpDispatchKind::TryCast;
        check(p_chain && p_chain->kind == ExprOpDispatchKind::SqlTryOperator &&
                  p_chain->sql_try_plan && !CompiledExprTreeHasUnset(*p_chain) &&
                  !CompiledTreeHasDoubleTry(*p_chain) &&
                  (!p_chain->sql_try_plan->primary_expr ||
                   !ExprHasDoubleTryWrapper(*p_chain->sql_try_plan->primary_expr)) &&
                  chain_compiled_nodes <= chain_ast_nodes && else_is_try_cast,
              "24-level TRY(CASE WHEN b THEN E(n) ELSE CAST(s AS INT)) has linear growth and no redundant TRY wrapper",
              __LINE__);

        // 8b. E0 = x, E(n+1) = TRY(CASE WHEN b_n THEN E(n) ELSE (CAST(s_n AS INT) + 10) END) for n = 24
        //     where ELSE arms add OPERATOR_TRY wrappers: monotonic budget strictly bounds growth.
        unique_ptr<Expression> wrap_chain =
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(21, 0));
        for (idx_t lv = 0u; lv < 24u; ++lv) {
            auto cond = make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN,
                                                            ColumnBinding(21, 1u + lv * 2u));
            auto s_col = make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR,
                                                             ColumnBinding(21, 2u + lv * 2u));
            auto strict_cast = make_uniq<BoundCastExpression>(
                std::move(s_col), LogicalType::INTEGER, BoundCastInfo(nullptr), false);
            vector<unique_ptr<Expression>> add_args;
            add_args.push_back(std::move(strict_cast));
            add_args.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(10)));
            auto add_expr =
                MakeTrySyntheticFn("+", LogicalType::INTEGER, std::move(add_args));
            auto cs = make_uniq<BoundCaseExpression>(std::move(cond), std::move(wrap_chain),
                                                     std::move(add_expr));
            auto wrap = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY,
                                                           LogicalType::INTEGER);
            wrap->children.push_back(std::move(cs));
            wrap_chain = std::move(wrap);
        }
        const size_t wrap_ast_nodes = CountAstExprNodes(*wrap_chain);
        std::string wrap_err;
        auto p_wrap = CompilePhysicalExprNode(*wrap_chain, &wrap_err);
        const size_t wrap_compiled_nodes = p_wrap ? CountCompiledExprNodes(*p_wrap) : 0u;
        check(p_wrap && p_wrap->kind == ExprOpDispatchKind::SqlTryOperator &&
                  p_wrap->sql_try_plan && !CompiledExprTreeHasUnset(*p_wrap) &&
                  !CompiledTreeHasDoubleTry(*p_wrap) &&
                  (!p_wrap->sql_try_plan->primary_expr ||
                   !ExprHasDoubleTryWrapper(*p_wrap->sql_try_plan->primary_expr)) &&
                  wrap_compiled_nodes <= wrap_ast_nodes + 32u,
              "24-level nested TRY(CASE ... ELSE s::INT + 10) stays strictly linearly bounded",
              __LINE__);

        // 8c. Deep nested COALESCE inside TRY terminates cleanly within monotonic budget.
        vector<unique_ptr<Expression>> mul_args;
        mul_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(3, 0)));
        mul_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTERVAL, ColumnBinding(3, 1)));
        unique_ptr<Expression> deep =
            MakeTrySyntheticFn("*", LogicalType::INTERVAL, std::move(mul_args));
        for (int lv = 0; lv < 18; ++lv) {
            auto coal = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_COALESCE,
                                                           LogicalType::INTERVAL);
            coal->children.push_back(std::move(deep));
            coal->children.push_back(
                make_uniq<BoundColumnRefExpression>(LogicalType::INTERVAL, ColumnBinding(3, 1)));
            deep = std::move(coal);
        }
        auto deep_try =
            make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY, LogicalType::INTERVAL);
        deep_try->children.push_back(std::move(deep));
        std::string deep_err;
        auto p_deep = CompilePhysicalExprNode(*deep_try, &deep_err);
        check(p_deep && p_deep->kind == ExprOpDispatchKind::SqlTryOperator &&
                  p_deep->sql_try_plan && !CompiledExprTreeHasUnset(*p_deep),
              "18-level nested COALESCE inside TRY terminates cleanly within budget", __LINE__);

        // 8d. Malformed 0-child OPERATOR_TRY raises attributed [OWNER:PLANNER_LOWER] diagnostic.
        auto bad_try =
            make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY, LogicalType::INTEGER);
        std::string bad_err;
        auto p_bad = CompilePhysicalExprNode(*bad_try, &bad_err);
        check(p_bad && CompiledExprTreeHasUnset(*p_bad) &&
                  bad_err.find("[OWNER:PLANNER_LOWER]") != std::string::npos,
              "Malformed 0-child OPERATOR_TRY raises attributed [OWNER:PLANNER_LOWER] diagnostic",
              __LINE__);
    }

    std::cout << "[PASS] CompiledSqlTryPlan planner dispatch, bindings, budget & diagnostics"
              << std::endl;
}

} // namespace tenzza
} // namespace duckdb
