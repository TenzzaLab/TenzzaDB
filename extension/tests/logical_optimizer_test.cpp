// SPDX-License-Identifier: Apache-2.0
// Standalone strict C++11 unit tests for Rule-Based LogicalPassManager,
// release-active VerifyLogicalPlanInvariants, white-box telemetry,
// tenzza_disable_rule option enforcement, and all 7 logical rewrite rules
// (including fail-closed throw-safety regression tests).
// Strict -std=c++11.

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "optimizer/logical/logical_pass_manager.hpp"
#include "tenzza_extension.hpp"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/planner.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace duckdb;
using namespace duckdb::tenzza;

namespace {

int g_failures = 0;

void CheckTrue(bool cond, const std::string &msg, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << msg << std::endl;
        ++g_failures;
    }
}

#define CHECK_TRUE(cond, msg) CheckTrue((cond), (msg), __LINE__)

struct ScopedEnvVar {
    std::string name;
    bool had_prev;
    std::string prev_val;

    ScopedEnvVar(const char *name_p, const char *new_val)
        : name(name_p), had_prev(false) {
        const char *old = std::getenv(name.c_str());
        if (old != nullptr) {
            had_prev = true;
            prev_val = old;
        }
        if (new_val != nullptr) {
            ::setenv(name.c_str(), new_val, 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            ::setenv(name.c_str(), prev_val.c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
};

void LoadTenzzaStatic(DuckDB &db) {
    TenzzaExtension ext;
    ext.Load(db);
}

unique_ptr<LogicalOperator> MakeBaseChunkScan(ClientContext &ctx,
                                              idx_t table_index,
                                              const vector<LogicalType> &types) {
    auto col_data = make_uniq<ColumnDataCollection>(ctx, types);
    auto scan = make_uniq<LogicalColumnDataGet>(table_index, types, std::move(col_data));
    scan->ResolveOperatorTypes();
    return unique_ptr<LogicalOperator>(scan.release());
}

void DummyScalarFn(DataChunk & /*args*/, ExpressionState & /*state*/, Vector & /*result*/) {}

unique_ptr<BoundFunctionExpression> MakeFuncExpr(const std::string &name,
                                                 const LogicalType &ret_type,
                                                 vector<unique_ptr<Expression>> args) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < args.size(); ++i) {
        arg_types.push_back(args[i]->return_type);
    }
    ScalarFunction sf(name, std::move(arg_types), ret_type, DummyScalarFn);
    return make_uniq<BoundFunctionExpression>(ret_type, std::move(sf), std::move(args), nullptr);
}

unique_ptr<BoundAggregateExpression> MakeAggExpr(const std::string &name,
                                                 const LogicalType &ret_type,
                                                 vector<unique_ptr<Expression>> args,
                                                 unique_ptr<Expression> filter = nullptr) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < args.size(); ++i) {
        arg_types.push_back(args[i]->return_type);
    }
    AggregateFunction af(name, std::move(arg_types), ret_type, nullptr, nullptr, nullptr, nullptr,
                         nullptr, FunctionNullHandling::DEFAULT_NULL_HANDLING);
    return make_uniq<BoundAggregateExpression>(std::move(af), std::move(args), std::move(filter),
                                               nullptr, AggregateType::NON_DISTINCT);
}

unique_ptr<LogicalOperator> PlanSql(Connection &con, const std::string &sql, bool run_duckdb_opt) {
    con.BeginTransaction();
    Parser parser;
    parser.ParseQuery(sql);
    Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    unique_ptr<LogicalOperator> plan = std::move(planner.plan);
    if (run_duckdb_opt) {
        Optimizer optimizer(*planner.binder, *con.context);
        plan = optimizer.Optimize(std::move(plan));
    }
    plan->ResolveOperatorTypes();
    con.Commit();
    return plan;
}

size_t CountOperatorsOfType(const LogicalOperator &op, LogicalOperatorType target) {
    size_t cnt = (op.type == target) ? 1u : 0u;
    for (size_t i = 0u; i < op.children.size(); ++i) {
        if (op.children[i]) {
            cnt += CountOperatorsOfType(*op.children[i], target);
        }
    }
    return cnt;
}

void CollectFuncNames(const Expression &expr, std::vector<std::string> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        out.push_back(expr.Cast<BoundFunctionExpression>().function.name);
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        CollectFuncNames(child, out);
    });
}

void CollectPlanFuncNames(const LogicalOperator &op, std::vector<std::string> &out) {
    for (size_t i = 0u; i < op.expressions.size(); ++i) {
        if (op.expressions[i]) {
            CollectFuncNames(*op.expressions[i], out);
        }
    }
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c]) {
            CollectPlanFuncNames(*op.children[c], out);
        }
    }
}

bool ContainsStr(const std::vector<std::string> &v, const std::string &target) {
    for (size_t i = 0u; i < v.size(); ++i) {
        if (v[i] == target) {
            return true;
        }
    }
    return false;
}

bool PlanProjectionContainsFunc(const LogicalOperator &op, const std::string &func_name) {
    if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
        std::vector<std::string> names;
        for (size_t i = 0u; i < op.expressions.size(); ++i) {
            if (op.expressions[i]) {
                CollectFuncNames(*op.expressions[i], names);
            }
        }
        if (ContainsStr(names, func_name)) {
            return true;
        }
    }
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c] && PlanProjectionContainsFunc(*op.children[c], func_name)) {
            return true;
        }
    }
    return false;
}

size_t CountAggsWithDirectCreateSortKey(const LogicalOperator &op) {
    size_t cnt = 0u;
    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        for (size_t i = 0u; i < op.expressions.size(); ++i) {
            if (op.expressions[i] &&
                op.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &ba =
                    op.expressions[i]->Cast<BoundAggregateExpression>();
                if (ba.children.size() == 2u && ba.children[1] &&
                    ba.children[1]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
                    ba.children[1]->Cast<BoundFunctionExpression>().function.name ==
                        "create_sort_key") {
                    ++cnt;
                }
            }
        }
    }
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c]) {
            cnt += CountAggsWithDirectCreateSortKey(*op.children[c]);
        }
    }
    return cnt;
}

// ============================================================================
// Test 1: Once vs FixedPoint(4) convergence & max_iters cap
// ============================================================================
class SyntheticCountingRule : public LogicalRule {
public:
    SyntheticCountingRule(const char *name, uint32_t change_budget, uint32_t *calls_out)
        : name_(name), change_budget_(change_budget), calls_out_(calls_out) {}

    const char *Name() const override {
        return name_;
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> & /*plan*/) const override {
        const uint32_t cur = (*calls_out_)++;
        return cur < change_budget_;
    }

private:
    const char *name_;
    uint32_t change_budget_;
    uint32_t *calls_out_;
};

void TestPassManagerOnceAndFixedPoint() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);
    unique_ptr<LogicalOperator> plan = MakeBaseChunkScan(*con.context, 1u, {LogicalType::INTEGER});

    // 1a. Once runs strictly once even when returning true.
    {
        uint32_t calls = 0u;
        LogicalPassManager pm;
        std::vector<unique_ptr<LogicalRule>> batch;
        batch.push_back(make_uniq<SyntheticCountingRule>("CanonicalizeFuncAliases", 99u, &calls));
        pm.AddOnceBatch("OnceTest", std::move(batch));
        PlanningTelemetry tel;
        const bool changed = pm.Run(*con.context, plan, &tel);
        CHECK_TRUE(changed, "Once batch should report changed");
        CHECK_TRUE(calls == 1u, "Once batch must execute strictly once");
        CHECK_TRUE(tel.fired_rules.size() == 1u && tel.fired_rules[0] == "CanonicalizeFuncAliases",
                   "Once batch telemetry should record fired rule");
        CHECK_TRUE(tel.planning_us > 0ULL, "planning_us must be positive");
    }

    // 1b. FixedPoint(4) converges early when rule stops returning true after 2 changes.
    {
        uint32_t calls = 0u;
        LogicalPassManager pm;
        std::vector<unique_ptr<LogicalRule>> batch;
        batch.push_back(make_uniq<SyntheticCountingRule>("StripCompressShells", 2u, &calls));
        pm.AddFixedPointBatch("EarlyConverge", std::move(batch), 4u);
        PlanningTelemetry tel;
        const bool changed = pm.Run(*con.context, plan, &tel);
        CHECK_TRUE(changed, "FixedPoint early converge should report changed");
        CHECK_TRUE(calls == 3u, "FixedPoint(4) with 2 changes must run 2 + 1 convergence = 3 calls");
        CHECK_TRUE(tel.fired_rules.size() == 1u, "Fired rules should be deduplicated across iterations");
    }

    // 1c. FixedPoint(4) stops strictly at max_iters=4 on an always-true rule.
    {
        uint32_t calls = 0u;
        LogicalPassManager pm;
        std::vector<unique_ptr<LogicalRule>> batch;
        batch.push_back(make_uniq<SyntheticCountingRule>("ExpandScalarMacros", 100u, &calls));
        pm.AddFixedPointBatch("CapAt4", std::move(batch), 4u);
        PlanningTelemetry tel;
        const bool changed = pm.Run(*con.context, plan, &tel);
        CHECK_TRUE(changed, "Always-true FixedPoint should report changed");
        CHECK_TRUE(calls == 4u, "FixedPoint(4) must cap strictly at 4 iterations");
    }
}

// ============================================================================
// Test 2: SET tenzza_disable_rule validation, selective skip, and reset
// ============================================================================
void TestDisableRuleOptionAndTelemetry() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);
    unique_ptr<LogicalOperator> plan = MakeBaseChunkScan(*con.context, 1u, {LogicalType::INTEGER});

    // Invalid rule name throws InvalidInputException listing all 11 valid rules.
    auto bad_res = con.Query("SET tenzza_disable_rule = 'NonExistentRule'");
    CHECK_TRUE(bad_res->HasError(), "Invalid tenzza_disable_rule must fail");
    const std::string err = bad_res->GetError();
    const char *kAll11Rules[11] = {
        "CanonicalizeFuncAliases", "ExpandScalarMacros", "StripCompressShells",
        "FoldSmallChunkGetToIn",   "InlineLogicalCse",   "CollapseTrivialProjections",
        "FilterProvenance",        "DagCteAndRollupShare", "FunctionalDependencyStrip",
        "DictPropagation",         "SubtreeMultiAggRecognize",
    };
    for (size_t i = 0u; i < 11u; ++i) {
        CHECK_TRUE(err.find(kAll11Rules[i]) != std::string::npos,
                   std::string("Invalid rule error missing valid rule: ") + kAll11Rules[i]);
    }

    // Disable InlineLogicalCse only; other rules still run.
    auto ok_set = con.Query("SET tenzza_disable_rule = 'InlineLogicalCse'");
    CHECK_TRUE(!ok_set->HasError(), "Valid tenzza_disable_rule must succeed");

    uint32_t cse_calls = 0u;
    uint32_t canon_calls = 0u;
    LogicalPassManager pm;
    std::vector<unique_ptr<LogicalRule>> batch;
    batch.push_back(make_uniq<SyntheticCountingRule>("CanonicalizeFuncAliases", 1u, &canon_calls));
    batch.push_back(make_uniq<SyntheticCountingRule>("InlineLogicalCse", 1u, &cse_calls));
    pm.AddOnceBatch("SelectiveDisable", std::move(batch));

    PlanningTelemetry tel;
    pm.Run(*con.context, plan, &tel);
    CHECK_TRUE(cse_calls == 0u, "Disabled InlineLogicalCse must be skipped");
    CHECK_TRUE(canon_calls == 1u, "Non-disabled CanonicalizeFuncAliases must still run");
    CHECK_TRUE(tel.disabled_rules == "InlineLogicalCse",
               "Telemetry disabled_rules must record InlineLogicalCse");
    CHECK_TRUE(ContainsStr(tel.fired_rules, "CanonicalizeFuncAliases") &&
                   !ContainsStr(tel.fired_rules, "InlineLogicalCse"),
               "Telemetry fired_rules must include only executed rules");

    // Empty string resets cleanly.
    auto ok_reset = con.Query("SET tenzza_disable_rule = ''");
    CHECK_TRUE(!ok_reset->HasError(), "Resetting tenzza_disable_rule='' must succeed");
    CHECK_TRUE(GetCanonicalDisabledRules(*con.context).empty(),
               "Disabled rules list must be empty after reset");
}

// ============================================================================
// Test 3: Release-active VerifyLogicalPlanInvariants catches broken plans
// ============================================================================
class SyntheticCorruptingRule : public LogicalRule {
public:
    const char *Name() const override {
        return "StripCompressShells";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        vector<unique_ptr<Expression>> exprs;
        exprs.push_back(make_uniq<BoundColumnRefExpression>(
            LogicalType::INTEGER, ColumnBinding(9999u, 0u)));
        auto bad_proj = make_uniq<LogicalProjection>(55u, std::move(exprs));
        bad_proj->children.push_back(std::move(plan));
        plan = std::move(bad_proj);
        return true;
    }
};

void TestVerifyLogicalPlanInvariants() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);

    // 3a. Broken ColumnBinding (table_index=9999)
    {
        auto scan = MakeBaseChunkScan(*con.context, 1u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> exprs;
        exprs.push_back(make_uniq<BoundColumnRefExpression>(
            LogicalType::INTEGER, ColumnBinding(9999u, 0u)));
        auto proj = make_uniq<LogicalProjection>(2u, std::move(exprs));
        proj->children.push_back(std::move(scan));

        bool caught = false;
        try {
            VerifyLogicalPlanInvariants(*proj, "SyntheticBrokenBinding");
        } catch (const InternalException &ex) {
            const std::string msg = ex.what();
            caught = (msg.find("[VerifyLogicalPlanInvariants] rule=SyntheticBrokenBinding:") !=
                      std::string::npos);
        }
        CHECK_TRUE(caught, "VerifyLogicalPlanInvariants must catch broken ColumnBinding 9999");
    }

    // 3b. Mismatched BoundColumnRefExpression::return_type (VARCHAR referencing INTEGER)
    {
        auto scan = MakeBaseChunkScan(*con.context, 1u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> exprs;
        exprs.push_back(make_uniq<BoundColumnRefExpression>(
            LogicalType::VARCHAR, ColumnBinding(1u, 0u)));
        auto proj = make_uniq<LogicalProjection>(2u, std::move(exprs));
        proj->children.push_back(std::move(scan));

        bool caught = false;
        try {
            VerifyLogicalPlanInvariants(*proj, "SyntheticTypeMismatch");
        } catch (const InternalException &ex) {
            const std::string msg = ex.what();
            caught = (msg.find("[VerifyLogicalPlanInvariants] rule=SyntheticTypeMismatch:") !=
                      std::string::npos);
        }
        CHECK_TRUE(caught, "VerifyLogicalPlanInvariants must catch BoundColumnRef return_type mismatch");
    }

    // 3c. LogicalTypeId::INVALID return_type
    {
        auto scan = MakeBaseChunkScan(*con.context, 1u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> exprs;
        exprs.push_back(make_uniq<BoundColumnRefExpression>(
            LogicalType::INVALID, ColumnBinding(1u, 0u)));
        auto proj = make_uniq<LogicalProjection>(2u, std::move(exprs));
        proj->children.push_back(std::move(scan));

        bool caught = false;
        try {
            VerifyLogicalPlanInvariants(*proj, "SyntheticInvalidType");
        } catch (const InternalException &ex) {
            const std::string msg = ex.what();
            caught = (msg.find("[VerifyLogicalPlanInvariants] rule=SyntheticInvalidType:") !=
                      std::string::npos);
        }
        CHECK_TRUE(caught, "VerifyLogicalPlanInvariants must catch LogicalTypeId::INVALID");
    }

    // 3d. PassManager immediately invokes VerifyLogicalPlanInvariants when enabled.
    {
        auto ok = con.Query("SET tenzza_verify_plan_invariants = true");
        CHECK_TRUE(!ok->HasError(), "SET tenzza_verify_plan_invariants=true must succeed");
        auto plan = MakeBaseChunkScan(*con.context, 1u, {LogicalType::INTEGER});
        LogicalPassManager pm;
        std::vector<unique_ptr<LogicalRule>> batch;
        batch.push_back(make_uniq<SyntheticCorruptingRule>());
        pm.AddOnceBatch("CorruptCheck", std::move(batch));
        bool caught = false;
        try {
            pm.Run(*con.context, plan, nullptr);
        } catch (const InternalException &ex) {
            const std::string msg = ex.what();
            caught = (msg.find("[VerifyLogicalPlanInvariants] rule=StripCompressShells:") !=
                      std::string::npos);
        }
        CHECK_TRUE(caught, "LogicalPassManager must fail loud on invariant violation");
    }
}

// ============================================================================
// Test 4: StripCompressShells leaves ZERO orphan identity LOGICAL_PROJECTIONs
// ============================================================================
void TestStripCompressShellsZeroOrphanProjections() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);
    con.Query("SET tenzza_verify_plan_invariants = true");

    auto make_int_compress = [](unique_ptr<Expression> inner, int64_t min_val) {
        vector<unique_ptr<Expression>> args;
        args.push_back(std::move(inner));
        args.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(min_val)));
        return MakeFuncExpr("__internal_compress_integral_utinyint", LogicalType::UTINYINT,
                            std::move(args));
    };
    auto make_int_decompress = [](unique_ptr<Expression> inner, int64_t min_val) {
        vector<unique_ptr<Expression>> args;
        args.push_back(std::move(inner));
        args.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(min_val)));
        return MakeFuncExpr("__internal_decompress_integral_bigint", LogicalType::BIGINT,
                            std::move(args));
    };

    // 4a. Compress -> ORDER_BY -> Decompress (root): both comp_proj and decomp_proj elided!
    {
        auto scan = MakeBaseChunkScan(*con.context, 1u, {LogicalType::BIGINT, LogicalType::INTEGER});
        vector<unique_ptr<Expression>> cexprs;
        cexprs.push_back(make_int_compress(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(1u, 0u)), 100));
        cexprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1u, 1u)));
        auto comp_proj = make_uniq<LogicalProjection>(2u, std::move(cexprs));
        comp_proj->children.push_back(std::move(scan));

        vector<BoundOrderByNode> orders;
        orders.emplace_back(
            OrderType::ASCENDING, OrderByNullType::NULLS_LAST,
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(2u, 0u)));
        auto ord = make_uniq<LogicalOrder>(std::move(orders));
        ord->children.push_back(std::move(comp_proj));

        vector<unique_ptr<Expression>> dexprs;
        dexprs.push_back(make_int_decompress(
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(2u, 0u)), 100));
        dexprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(2u, 1u)));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalProjection>(3u, std::move(dexprs));
        plan->children.push_back(std::move(ord));
        plan->ResolveOperatorTypes();

        uint32_t stripped = 0u;
        LogicalPassManager pm;
        std::vector<unique_ptr<LogicalRule>> batch;
        batch.push_back(MakeStripCompressShellsRule(&stripped));
        pm.AddOnceBatch("StripOrder", std::move(batch));
        const bool changed = pm.Run(*con.context, plan, nullptr);
        CHECK_TRUE(changed && stripped == 1u, "StripCompressShells should strip ORDER_BY shell");
        CHECK_TRUE(CountOperatorsOfType(*plan, LogicalOperatorType::LOGICAL_PROJECTION) == 0u,
                   "Zero orphan LOGICAL_PROJECTIONs should remain on ORDER_BY plan");
        CHECK_TRUE(plan->type == LogicalOperatorType::LOGICAL_ORDER_BY,
                   "Root should be LOGICAL_ORDER_BY after elision");
        VerifyLogicalPlanInvariants(*plan, "StripOrderCheck");
    }

    // 4b. Outer Filter -> Decompress -> AGGREGATE -> Compress -> Scan
    {
        auto scan = MakeBaseChunkScan(*con.context, 10u, {LogicalType::BIGINT});
        vector<unique_ptr<Expression>> cexprs;
        cexprs.push_back(make_int_compress(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(10u, 0u)), 5));
        auto comp_proj = make_uniq<LogicalProjection>(11u, std::move(cexprs));
        comp_proj->children.push_back(std::move(scan));

        vector<unique_ptr<Expression>> aggs;
        auto agg = make_uniq<LogicalAggregate>(12u, 13u, std::move(aggs));
        agg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(11u, 0u)));
        agg->children.push_back(std::move(comp_proj));

        vector<unique_ptr<Expression>> dexprs;
        dexprs.push_back(make_int_decompress(
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(12u, 0u)), 5));
        auto decomp_proj = make_uniq<LogicalProjection>(14u, std::move(dexprs));
        decomp_proj->children.push_back(std::move(agg));

        auto pred = make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(14u, 0u)),
            make_uniq<BoundConstantExpression>(Value::BIGINT(10)));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalFilter>(std::move(pred));
        plan->children.push_back(std::move(decomp_proj));
        plan->ResolveOperatorTypes();

        uint32_t stripped = 0u;
        LogicalPassManager pm;
        std::vector<unique_ptr<LogicalRule>> batch;
        batch.push_back(MakeStripCompressShellsRule(&stripped));
        pm.AddOnceBatch("StripAgg", std::move(batch));
        const bool changed = pm.Run(*con.context, plan, nullptr);
        CHECK_TRUE(changed && stripped == 1u, "StripCompressShells should strip AGGREGATE shell");
        CHECK_TRUE(CountOperatorsOfType(*plan, LogicalOperatorType::LOGICAL_PROJECTION) == 0u,
                   "Zero orphan LOGICAL_PROJECTIONs should remain under FILTER -> AGGREGATE");
        VerifyLogicalPlanInvariants(*plan, "StripAggCheck");
    }

    // 4c. Decompress -> COMPARISON_JOIN(left_comp, right_comp)
    {
        auto lscan = MakeBaseChunkScan(*con.context, 20u, {LogicalType::BIGINT});
        auto rscan = MakeBaseChunkScan(*con.context, 21u, {LogicalType::BIGINT});

        vector<unique_ptr<Expression>> lcexprs;
        lcexprs.push_back(make_int_compress(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(20u, 0u)), 0));
        auto lcomp = make_uniq<LogicalProjection>(22u, std::move(lcexprs));
        lcomp->children.push_back(std::move(lscan));

        vector<unique_ptr<Expression>> rcexprs;
        rcexprs.push_back(make_int_compress(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(21u, 0u)), 0));
        auto rcomp = make_uniq<LogicalProjection>(23u, std::move(rcexprs));
        rcomp->children.push_back(std::move(rscan));

        auto join = make_uniq<LogicalComparisonJoin>(JoinType::INNER);
        JoinCondition jc;
        jc.comparison = ExpressionType::COMPARE_EQUAL;
        jc.left =
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(22u, 0u));
        jc.right =
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(23u, 0u));
        join->conditions.push_back(std::move(jc));
        join->children.push_back(std::move(lcomp));
        join->children.push_back(std::move(rcomp));

        vector<unique_ptr<Expression>> dexprs;
        dexprs.push_back(make_int_decompress(
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(22u, 0u)), 0));
        dexprs.push_back(make_int_decompress(
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(23u, 0u)), 0));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalProjection>(24u, std::move(dexprs));
        plan->children.push_back(std::move(join));
        plan->ResolveOperatorTypes();

        uint32_t stripped = 0u;
        LogicalPassManager pm;
        std::vector<unique_ptr<LogicalRule>> batch;
        batch.push_back(MakeStripCompressShellsRule(&stripped));
        pm.AddOnceBatch("StripJoin", std::move(batch));
        const bool changed = pm.Run(*con.context, plan, nullptr);
        CHECK_TRUE(changed && stripped == 2u, "StripCompressShells should strip both JOIN keys");
        CHECK_TRUE(CountOperatorsOfType(*plan, LogicalOperatorType::LOGICAL_PROJECTION) == 0u,
                   "Zero orphan LOGICAL_PROJECTIONs should remain on COMPARISON_JOIN plan");
        VerifyLogicalPlanInvariants(*plan, "StripJoinCheck");
    }
}

// ============================================================================
// Test 5: CanonicalizeFuncAliases idempotence & LogicalGet safety
// ============================================================================
void TestCanonicalizeFuncAliasesIdempotent() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);
    con.Query("CREATE TABLE s_tbl (s VARCHAR, x INTEGER)");
    con.Query("INSERT INTO s_tbl VALUES ('alpha', 1), ('beta', 2)");
    con.Query("SET tenzza_execution_mode = 'duckdb'");
    con.Query("SET tenzza_verify_plan_invariants = true");

    unique_ptr<LogicalOperator> plan = PlanSql(
        con,
        "SELECT len(s), substr(s, 1, 2), starts_with(s, 'a'), COUNT(*), COUNT(x) FROM s_tbl "
        "GROUP BY s",
        false);

    uint32_t rewritten1 = 0u;
    auto rule = MakeCanonicalizeFuncAliasesRule(&rewritten1);
    const bool c1 = rule->Apply(*con.context, plan);
    CHECK_TRUE(c1 && rewritten1 >= 3u, "1st CanonicalizeFuncAliases pass must rewrite aliases");
    VerifyLogicalPlanInvariants(*plan, "CanonicalizeFuncAliases");

    std::vector<std::string> names;
    CollectPlanFuncNames(*plan, names);
    CHECK_TRUE(ContainsStr(names, "length"), "len must canonicalize to length");
    CHECK_TRUE(ContainsStr(names, "substring"), "substr must canonicalize to substring");
    CHECK_TRUE(ContainsStr(names, "prefix"), "starts_with must canonicalize to prefix");
    CHECK_TRUE(!ContainsStr(names, "len") && !ContainsStr(names, "substr") &&
                   !ContainsStr(names, "starts_with"),
               "Original aliases must be eliminated");

    // Verify LogicalGet::function.name was NOT mutated.
    bool found_get = false;
    std::function<void(const LogicalOperator &)> check_get = [&](const LogicalOperator &op) {
        if (op.type == LogicalOperatorType::LOGICAL_GET) {
            found_get = true;
            CHECK_TRUE(op.Cast<LogicalGet>().function.name == "seq_scan",
                       "LogicalGet::function.name must never be mutated");
        }
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (op.children[i]) {
                check_get(*op.children[i]);
            }
        }
    };
    check_get(*plan);
    CHECK_TRUE(found_get, "Plan must contain LogicalGet seq_scan");

    // 2nd Apply must be strictly idempotent (returns false).
    uint32_t rewritten2 = 0u;
    auto rule2 = MakeCanonicalizeFuncAliasesRule(&rewritten2);
    const bool c2 = rule2->Apply(*con.context, plan);
    CHECK_TRUE(!c2 && rewritten2 == 0u, "CanonicalizeFuncAliases must be strictly idempotent");
}

// ============================================================================
// Test 6: ExpandScalarMacros bit-exact CPU execution & NULL-semantics guard
// ============================================================================
void TestExpandScalarMacrosBitExactAndNullGuard() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);
    con.Query("CREATE TABLE m_tbl (s VARCHAR, d VARCHAR, k INTEGER)");
    con.Query(
        "INSERT INTO m_tbl VALUES "
        "('a-b-c', '-', 1), "
        "('a-b-c', '-', 2), "
        "('a-b-c', '-', -1), "
        "('a-b-c', '-', 0), "
        "('a-b-c', '-', 9), "
        "('hello', '', 2), "
        "('αβγ', '', 2), "
        "('', ',', 1), "
        "(NULL, '-', 1), "
        "('x-y', NULL, 1), "
        "('x-y', '-', NULL)");
    con.Query("SET tenzza_execution_mode = 'duckdb'");
    con.Query("SET tenzza_verify_plan_invariants = true");

    // 6a. md5_number_lower / md5_number_upper + split_part SQL macro normalization
    const std::string sql =
        "SELECT md5_number_lower(s), md5_number_upper(s), "
        "split_part(s, '-', 2), split_part(s, d, k) FROM m_tbl";
    unique_ptr<LogicalOperator> plan = PlanSql(con, sql, true);

    uint32_t expanded = 0u;
    LogicalPassManager pm;
    std::vector<unique_ptr<LogicalRule>> batch;
    batch.push_back(MakeCanonicalizeFuncAliasesRule());
    batch.push_back(MakeInlineLogicalCseRule());
    batch.push_back(MakeExpandScalarMacrosRule(&expanded));
    batch.push_back(MakeCollapseTrivialProjectionsRule());
    pm.AddFixedPointBatch("MacroExpand", std::move(batch), 4u);
    const bool changed = pm.Run(*con.context, plan, nullptr);
    CHECK_TRUE(changed && expanded >= 4u, "ExpandScalarMacros must expand md5 and split_part macros");
    VerifyLogicalPlanInvariants(*plan, "ExpandScalarMacros");

    // Find top projection and verify all 4 rewritten BoundFunctionExpressions carry real callbacks.
    CHECK_TRUE(plan->type == LogicalOperatorType::LOGICAL_PROJECTION &&
                   plan->expressions.size() == 4u,
               "Expected 4-column root projection for macro expansion test");
    const char *expected_names[4] = {
        "md5_number_lower", "md5_number_upper", "split_part", "split_part"
    };
    for (size_t i = 0u; i < 4u; ++i) {
        CHECK_TRUE(plan->expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION,
                   "Rewritten macro expression must be BoundFunctionExpression");
        const BoundFunctionExpression &fn = plan->expressions[i]->Cast<BoundFunctionExpression>();
        CHECK_TRUE(fn.function.name == expected_names[i],
                   std::string("Unexpected rewritten func name: ") + fn.function.name);
        CHECK_TRUE(static_cast<bool>(fn.function.function),
                   "Synthesized BoundFunctionExpression must carry non-null CPU callback");
    }

    // Execute the rewritten expressions via DuckDB ExpressionExecutor and verify bit-exact parity!
    auto expected_res = con.Query(sql);
    CHECK_TRUE(!expected_res->HasError(), "DuckDB oracle query must succeed");
    auto src_rows = con.Query("SELECT s, d, k FROM m_tbl");
    CHECK_TRUE(!src_rows->HasError(), "Source rows query must succeed");

    DataChunk input_chunk;
    input_chunk.Initialize(*con.context,
                           {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::INTEGER});
    const idx_t nrows = src_rows->RowCount();
    input_chunk.SetCardinality(nrows);
    for (idx_t r = 0; r < nrows; ++r) {
        input_chunk.SetValue(0, r, src_rows->GetValue(0, r));
        input_chunk.SetValue(1, r, src_rows->GetValue(1, r));
        input_chunk.SetValue(2, r, src_rows->GetValue(2, r));
    }

    // Resolve BoundColumnRefs in plan->expressions to BoundReferenceExpressions against input_chunk.
    std::function<void(unique_ptr<Expression> &)> bind_to_chunk = [&](unique_ptr<Expression> &e) {
        if (!e) return;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e->Cast<BoundColumnRefExpression>();
            e = make_uniq<BoundReferenceExpression>(cr.return_type, cr.binding.column_index);
            return;
        }
        ExpressionIterator::EnumerateChildren(*e, bind_to_chunk);
    };

    for (size_t col = 0u; col < 4u; ++col) {
        unique_ptr<Expression> eval_expr = plan->expressions[col]->Copy();
        bind_to_chunk(eval_expr);
        ExpressionExecutor exec(*con.context, *eval_expr);
        Vector out_vec(eval_expr->return_type, nrows);
        exec.ExecuteExpression(input_chunk, out_vec);
        for (idx_t r = 0; r < nrows; ++r) {
            const Value got = out_vec.GetValue(r);
            const Value want = expected_res->GetValue(col, r);
            CHECK_TRUE(Value::NotDistinctFrom(got, want),
                       "Bit-exact mismatch at col=" + std::to_string(col) +
                           " row=" + std::to_string(r) + " got=" + got.ToString() +
                           " want=" + want.ToString());
        }
    }

    // 6b. Bare COALESCE(list_extract(string_split(s, '-'), 1), '') MUST NOT be rewritten!
    {
        unique_ptr<LogicalOperator> bare_plan = PlanSql(
            con, "SELECT COALESCE(list_extract(string_split(s, '-'), 1), '') FROM m_tbl", true);
        uint32_t bare_expanded = 0u;
        auto rule = MakeExpandScalarMacrosRule(&bare_expanded);
        const bool bare_changed = rule->Apply(*con.context, bare_plan);
        CHECK_TRUE(!bare_changed && bare_expanded == 0u,
                   "Bare COALESCE(list_extract(string_split(...)), '') must NOT be rewritten");
    }

    // 6c. Self-canceling decompress(compress(x, min), min) intra-expression fold
    {
        auto scan = MakeBaseChunkScan(*con.context, 40u, {LogicalType::BIGINT});
        vector<unique_ptr<Expression>> cargs;
        cargs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(40u, 0u)));
        cargs.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(7)));
        auto comp = MakeFuncExpr("__internal_compress_integral_utinyint", LogicalType::UTINYINT,
                                 std::move(cargs));
        vector<unique_ptr<Expression>> dargs;
        dargs.push_back(std::move(comp));
        dargs.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(7)));
        auto decomp = MakeFuncExpr("__internal_decompress_integral_bigint", LogicalType::BIGINT,
                                   std::move(dargs));
        decomp->alias = "keep_alias";

        vector<unique_ptr<Expression>> pexprs;
        pexprs.push_back(std::move(decomp));
        unique_ptr<LogicalOperator> plan_sc = make_uniq<LogicalProjection>(41u, std::move(pexprs));
        plan_sc->children.push_back(std::move(scan));
        plan_sc->ResolveOperatorTypes();

        uint32_t sc_expanded = 0u;
        auto rule = MakeExpandScalarMacrosRule(&sc_expanded);
        const bool sc_changed = rule->Apply(*con.context, plan_sc);
        CHECK_TRUE(sc_changed && sc_expanded == 1u,
                   "Self-canceling compress/decompress must fold in-place");
        CHECK_TRUE(plan_sc->expressions[0]->GetExpressionClass() ==
                       ExpressionClass::BOUND_COLUMN_REF,
                   "Folded self-canceling compress/decompress must yield BoundColumnRef");
        CHECK_TRUE(plan_sc->expressions[0]->alias == "keep_alias",
                   "Folded expression must preserve alias");
        VerifyLogicalPlanInvariants(*plan_sc, "ExpandSelfCancel");
    }

    // 6d. Short-circuit throw-safety guard: split_part with multi-guard potentially throwing
    //     arguments (CAST(b AS BIGINT), chr(code)) MUST NOT be eagerly rewritten.
    {
        con.Query("CREATE TABLE tp_throw (a VARCHAR, b VARCHAR, code INTEGER)");
        con.Query("INSERT INTO tp_throw VALUES (NULL, 'bad', -1), ('x/y', '2', 47)");

        unique_ptr<LogicalOperator> cast_plan =
            PlanSql(con, "SELECT split_part(a, '/', CAST(b AS BIGINT)) FROM tp_throw", true);
        uint32_t cast_expanded = 0u;
        auto rule_cast = MakeExpandScalarMacrosRule(&cast_expanded);
        const bool cast_changed = rule_cast->Apply(*con.context, cast_plan);
        CHECK_TRUE(!cast_changed && cast_expanded == 0u,
                   "ExpandScalarMacros must refuse split_part with throwing CAST(b AS BIGINT)");
        VerifyLogicalPlanInvariants(*cast_plan, "ExpandShortCircuitCast");

        unique_ptr<LogicalOperator> chr_plan =
            PlanSql(con, "SELECT split_part(a, chr(code), 1) FROM tp_throw", true);
        uint32_t chr_expanded = 0u;
        auto rule_chr = MakeExpandScalarMacrosRule(&chr_expanded);
        const bool chr_changed = rule_chr->Apply(*con.context, chr_plan);
        CHECK_TRUE(!chr_changed && chr_expanded == 0u,
                   "ExpandScalarMacros must refuse split_part with throwing chr(code)");
        VerifyLogicalPlanInvariants(*chr_plan, "ExpandShortCircuitChr");
    }
}

// ============================================================================
// Test 7: Fail-closed throw safety (InlineLogicalCse & CollapseTrivialProjections)
// ============================================================================
void TestFailClosedThrowSafetyRegressions() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);
    con.Query("SET tenzza_verify_plan_invariants = true");

    // 7a. InlineLogicalCse refuses to inline throwing regexp_extract_all across LOGICAL_FILTER.
    {
        auto scan = MakeBaseChunkScan(*con.context, 50u, {LogicalType::VARCHAR, LogicalType::INTEGER});
        vector<unique_ptr<Expression>> rx_args;
        rx_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(50u, 0u)));
        rx_args.push_back(make_uniq<BoundConstantExpression>(Value("[invalid_unclosed")));
        auto rx_call =
            MakeFuncExpr("regexp_extract_all", LogicalType::LIST(LogicalType::VARCHAR),
                         std::move(rx_args));

        vector<unique_ptr<Expression>> inner_exprs;
        inner_exprs.push_back(std::move(rx_call));
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(50u, 1u)));
        auto inner_proj = make_uniq<LogicalProjection>(51u, std::move(inner_exprs));
        inner_proj->children.push_back(std::move(scan));

        auto flt_pred = make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(51u, 1u)),
            make_uniq<BoundConstantExpression>(Value::INTEGER(10)));
        auto flt = make_uniq<LogicalFilter>(std::move(flt_pred));
        flt->children.push_back(std::move(inner_proj));

        vector<unique_ptr<Expression>> ext_args;
        ext_args.push_back(make_uniq<BoundColumnRefExpression>(
            LogicalType::LIST(LogicalType::VARCHAR), ColumnBinding(51u, 0u)));
        ext_args.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(1)));
        auto ext_call = MakeFuncExpr("list_extract", LogicalType::VARCHAR, std::move(ext_args));

        vector<unique_ptr<Expression>> outer_exprs;
        outer_exprs.push_back(std::move(ext_call));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalProjection>(52u, std::move(outer_exprs));
        plan->children.push_back(std::move(flt));
        plan->ResolveOperatorTypes();

        uint32_t inlined = 0u;
        auto rule = MakeInlineLogicalCseRule(&inlined);
        const bool changed = rule->Apply(*con.context, plan);
        CHECK_TRUE(!changed && inlined == 0u,
                   "InlineLogicalCse must refuse to inline throwing regex across FILTER");
        VerifyLogicalPlanInvariants(*plan, "CseThrowAcrossFilter");
    }

    // 7b. InlineLogicalCse refuses to drop a dead throwing BIT-wrapped expression.
    {
        auto scan = MakeBaseChunkScan(*con.context, 60u, {LogicalType::VARCHAR, LogicalType::INTEGER});
        auto strict_cast = BoundCastExpression::AddCastToType(
            *con.context,
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(60u, 0u)),
            LogicalType::UHUGEINT, false);
        auto bit_cast = BoundCastExpression::AddCastToType(
            *con.context, std::move(strict_cast), LogicalType::BIT, false);

        vector<unique_ptr<Expression>> inner_exprs;
        inner_exprs.push_back(std::move(bit_cast));
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(60u, 1u)));
        auto inner_proj = make_uniq<LogicalProjection>(61u, std::move(inner_exprs));
        inner_proj->children.push_back(std::move(scan));

        // Outer projection drops slot 0 (dead throwing slot) and only outputs slot 1.
        vector<unique_ptr<Expression>> outer_exprs;
        outer_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(61u, 1u)));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalProjection>(62u, std::move(outer_exprs));
        plan->children.push_back(std::move(inner_proj));
        plan->ResolveOperatorTypes();

        uint32_t inlined = 0u;
        auto cse_rule = MakeInlineLogicalCseRule(&inlined);
        CHECK_TRUE(!cse_rule->Apply(*con.context, plan) && inlined == 0u,
                   "InlineLogicalCse must refuse to zero dead throwing BIT wrapper");

        uint32_t collapsed = 0u;
        auto proj_rule = MakeCollapseTrivialProjectionsRule(&collapsed);
        CHECK_TRUE(!proj_rule->Apply(*con.context, plan) && collapsed == 0u,
                   "CollapseTrivialProjections must refuse to drop dead throwing inner slot");
        VerifyLogicalPlanInvariants(*plan, "DeadThrowingSlot");
    }

    // 7c. CollapseTrivialProjections refuses to sink throwing slot into OPERATOR_TRY or CASE.
    {
        auto scan = MakeBaseChunkScan(*con.context, 70u, {LogicalType::VARCHAR});
        auto strict_cast = BoundCastExpression::AddCastToType(
            *con.context,
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(70u, 0u)),
            LogicalType::INTEGER, false);

        vector<unique_ptr<Expression>> inner_exprs;
        inner_exprs.push_back(std::move(strict_cast));
        auto inner_proj = make_uniq<LogicalProjection>(71u, std::move(inner_exprs));
        inner_proj->children.push_back(std::move(scan));

        auto try_op = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY,
                                                         LogicalType::INTEGER);
        try_op->children.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(71u, 0u)));

        vector<unique_ptr<Expression>> outer_exprs;
        outer_exprs.push_back(std::move(try_op));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalProjection>(72u, std::move(outer_exprs));
        plan->children.push_back(std::move(inner_proj));
        plan->ResolveOperatorTypes();

        uint32_t collapsed = 0u;
        auto proj_rule = MakeCollapseTrivialProjectionsRule(&collapsed);
        CHECK_TRUE(!proj_rule->Apply(*con.context, plan) && collapsed == 0u,
                   "CollapseTrivialProjections must refuse to sink throwing slot into OPERATOR_TRY");
        VerifyLogicalPlanInvariants(*plan, "TryThrowingSlot");
    }

    // 7d. CollapseTrivialProjections DOES collapse infallible stacked projections cleanly.
    {
        auto scan = MakeBaseChunkScan(*con.context, 80u, {LogicalType::VARCHAR});
        auto try_cast = BoundCastExpression::AddCastToType(
            *con.context,
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(80u, 0u)),
            LogicalType::INTEGER, true);

        vector<unique_ptr<Expression>> inner_exprs;
        inner_exprs.push_back(std::move(try_cast));
        auto inner_proj = make_uniq<LogicalProjection>(81u, std::move(inner_exprs));
        inner_proj->children.push_back(std::move(scan));

        vector<unique_ptr<Expression>> outer_exprs;
        outer_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(81u, 0u)));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalProjection>(82u, std::move(outer_exprs));
        plan->children.push_back(std::move(inner_proj));
        plan->ResolveOperatorTypes();

        uint32_t collapsed = 0u;
        auto proj_rule = MakeCollapseTrivialProjectionsRule(&collapsed);
        CHECK_TRUE(proj_rule->Apply(*con.context, plan) && collapsed == 1u,
                   "CollapseTrivialProjections should collapse infallible TRY_CAST projection");
        CHECK_TRUE(CountOperatorsOfType(*plan, LogicalOperatorType::LOGICAL_PROJECTION) == 1u,
                   "Collapsed stacked projections must leave 1 projection");
        VerifyLogicalPlanInvariants(*plan, "SafeProjCollapse");
    }
}

// ============================================================================
// Test 8: InlineLogicalCse create_sort_key inlining & fail-closed throw safety
// ============================================================================
void TestInlineCseCreateSortKeyAndThrowSafety() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);
    con.Query("CREATE TABLE t_sk (g INTEGER, k INTEGER, v INTEGER, sv VARCHAR)");
    con.Query(
        "INSERT INTO t_sk VALUES "
        "(1, 10, 100, 'a1'), (1, 20, 200, 'a2'), (2, 5, 50, 'b1'), (2, 15, 150, 'b2')");
    con.Query("SET tenzza_execution_mode = 'duckdb'");
    con.Query("SET tenzza_verify_plan_invariants = true");

    // 8a. Real DuckDB SQL: CSE-hoisted create_sort_key (both BIGINT single-key and BLOB multi-key)
    //     must be inlined directly into parent arg_min_null / arg_max_null aggregates, removed
    //     from all child LOGICAL_PROJECTION nodes, pass VerifyLogicalPlanInvariants, and be
    //     strictly idempotent on a second Apply.
    {
        const std::string queries[2] = {
            "SELECT g, LAST(v ORDER BY k ASC), LAST(sv ORDER BY k ASC) "
            "FROM t_sk GROUP BY g",
            "SELECT g, FIRST(v ORDER BY k ASC, sv DESC), LAST(sv ORDER BY k ASC, sv DESC) "
            "FROM t_sk GROUP BY g",
        };
        for (size_t qi = 0u; qi < 2u; ++qi) {
            unique_ptr<LogicalOperator> plan = PlanSql(con, queries[qi], true);
            CHECK_TRUE(PlanProjectionContainsFunc(*plan, "create_sort_key"),
                       "Expected DuckDB CSE to hoist create_sort_key into child projection");

            auto strip_rule = MakeStripCompressShellsRule();
            strip_rule->Apply(*con.context, plan);

            uint32_t inlined = 0u;
            auto cse_rule = MakeInlineLogicalCseRule(&inlined);
            const bool changed = cse_rule->Apply(*con.context, plan);
            CHECK_TRUE(changed && inlined >= 1u,
                       "InlineLogicalCse must inline CSE-hoisted create_sort_key");
            CHECK_TRUE(!PlanProjectionContainsFunc(*plan, "create_sort_key"),
                       "Child LOGICAL_PROJECTION must no longer contain create_sort_key");
            CHECK_TRUE(CountAggsWithDirectCreateSortKey(*plan) == 2u,
                       "Both parent ordered aggregates must carry direct create_sort_key arg");
            VerifyLogicalPlanInvariants(*plan, "InlineCseCreateSortKey");

            // Second Apply must be strictly idempotent.
            uint32_t inlined2 = 0u;
            auto cse_rule2 = MakeInlineLogicalCseRule(&inlined2);
            const bool changed2 = cse_rule2->Apply(*con.context, plan);
            CHECK_TRUE(!changed2 && inlined2 == 0u,
                       "InlineLogicalCse create_sort_key inlining must be idempotent");
        }
    }

    // 8b. Fail-closed throw safety: CSE-hoisted create_sort_key(CAST(s AS BIGINT), 'ASC NULLS LAST')
    //     crossing a LOGICAL_FILTER (crossed_row_reducing) MUST NOT be inlined.
    {
        auto scan = MakeBaseChunkScan(
            *con.context, 100u,
            {LogicalType::INTEGER, LogicalType::INTEGER, LogicalType::VARCHAR, LogicalType::VARCHAR});
        auto strict_cast = BoundCastExpression::AddCastToType(
            *con.context,
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(100u, 3u)),
            LogicalType::BIGINT, false);
        vector<unique_ptr<Expression>> sk_args;
        sk_args.push_back(std::move(strict_cast));
        sk_args.push_back(make_uniq<BoundConstantExpression>(Value("ASC NULLS LAST")));
        auto sk_call = MakeFuncExpr("create_sort_key", LogicalType::BLOB, std::move(sk_args));

        vector<unique_ptr<Expression>> inner_exprs;
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(100u, 0u)));
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(100u, 1u)));
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(100u, 2u)));
        inner_exprs.push_back(std::move(sk_call));
        auto inner_proj = make_uniq<LogicalProjection>(101u, std::move(inner_exprs));
        inner_proj->children.push_back(std::move(scan));

        auto flt_pred = make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(101u, 0u)),
            make_uniq<BoundConstantExpression>(Value::INTEGER(0)));
        auto flt = make_uniq<LogicalFilter>(std::move(flt_pred));
        flt->children.push_back(std::move(inner_proj));

        vector<unique_ptr<Expression>> a1_args;
        a1_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(101u, 1u)));
        a1_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BLOB, ColumnBinding(101u, 3u)));
        vector<unique_ptr<Expression>> a2_args;
        a2_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(101u, 2u)));
        a2_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BLOB, ColumnBinding(101u, 3u)));

        vector<unique_ptr<Expression>> agg_exprs;
        agg_exprs.push_back(MakeAggExpr("arg_max_null", LogicalType::INTEGER, std::move(a1_args)));
        agg_exprs.push_back(MakeAggExpr("arg_max_null", LogicalType::VARCHAR, std::move(a2_args)));
        auto agg = make_uniq<LogicalAggregate>(102u, 103u, std::move(agg_exprs));
        agg->children.push_back(std::move(flt));

        unique_ptr<LogicalOperator> plan(agg.release());
        plan->ResolveOperatorTypes();

        uint32_t inlined = 0u;
        auto cse_rule = MakeInlineLogicalCseRule(&inlined);
        const bool changed = cse_rule->Apply(*con.context, plan);
        CHECK_TRUE(!changed && inlined == 0u,
                   "InlineLogicalCse must refuse to inline throwing create_sort_key across FILTER");
        CHECK_TRUE(PlanProjectionContainsFunc(*plan, "create_sort_key"),
                   "Throwing create_sort_key below FILTER must remain uninlined");
        VerifyLogicalPlanInvariants(*plan, "CreateSortKeyThrowAcrossFilter");
    }

    // 8c. Fail-closed throw safety: CSE-hoisted create_sort_key(CAST(s AS BIGINT), 'ASC NULLS LAST')
    //     referenced ONLY inside FILTER-ed aggregates (unconditional_refs == 0) MUST NOT be inlined.
    {
        auto scan = MakeBaseChunkScan(
            *con.context, 110u,
            {LogicalType::BOOLEAN, LogicalType::INTEGER, LogicalType::VARCHAR, LogicalType::VARCHAR});
        auto strict_cast = BoundCastExpression::AddCastToType(
            *con.context,
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(110u, 3u)),
            LogicalType::BIGINT, false);
        vector<unique_ptr<Expression>> sk_args;
        sk_args.push_back(std::move(strict_cast));
        sk_args.push_back(make_uniq<BoundConstantExpression>(Value("ASC NULLS LAST")));
        auto sk_call = MakeFuncExpr("create_sort_key", LogicalType::BLOB, std::move(sk_args));

        vector<unique_ptr<Expression>> inner_exprs;
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, ColumnBinding(110u, 0u)));
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(110u, 1u)));
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(110u, 2u)));
        inner_exprs.push_back(std::move(sk_call));
        auto inner_proj = make_uniq<LogicalProjection>(111u, std::move(inner_exprs));
        inner_proj->children.push_back(std::move(scan));

        vector<unique_ptr<Expression>> a1_args;
        a1_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(111u, 1u)));
        a1_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BLOB, ColumnBinding(111u, 3u)));
        vector<unique_ptr<Expression>> a2_args;
        a2_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(111u, 2u)));
        a2_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BLOB, ColumnBinding(111u, 3u)));

        vector<unique_ptr<Expression>> agg_exprs;
        agg_exprs.push_back(MakeAggExpr(
            "arg_max_null", LogicalType::INTEGER, std::move(a1_args),
            make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, ColumnBinding(111u, 0u))));
        agg_exprs.push_back(MakeAggExpr(
            "arg_max_null", LogicalType::VARCHAR, std::move(a2_args),
            make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, ColumnBinding(111u, 0u))));
        auto agg = make_uniq<LogicalAggregate>(112u, 113u, std::move(agg_exprs));
        agg->children.push_back(std::move(inner_proj));

        unique_ptr<LogicalOperator> plan(agg.release());
        plan->ResolveOperatorTypes();

        uint32_t inlined = 0u;
        auto cse_rule = MakeInlineLogicalCseRule(&inlined);
        const bool changed = cse_rule->Apply(*con.context, plan);
        CHECK_TRUE(!changed && inlined == 0u,
                   "InlineLogicalCse must refuse to inline throwing create_sort_key with only conditional agg FILTER refs");
        VerifyLogicalPlanInvariants(*plan, "CreateSortKeyCondAggRef");
    }

    // 8d. Fail-closed throw safety: dead throwing create_sort_key(CAST(s AS BIGINT), 'ASC NULLS LAST')
    //     slot (total_refs == 0) MUST NOT be replaced with a placeholder.
    {
        auto scan = MakeBaseChunkScan(*con.context, 120u,
                                      {LogicalType::VARCHAR, LogicalType::INTEGER});
        auto strict_cast = BoundCastExpression::AddCastToType(
            *con.context,
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(120u, 0u)),
            LogicalType::BIGINT, false);
        vector<unique_ptr<Expression>> sk_args;
        sk_args.push_back(std::move(strict_cast));
        sk_args.push_back(make_uniq<BoundConstantExpression>(Value("ASC NULLS LAST")));
        auto sk_call = MakeFuncExpr("create_sort_key", LogicalType::BLOB, std::move(sk_args));

        vector<unique_ptr<Expression>> inner_exprs;
        inner_exprs.push_back(std::move(sk_call));
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(120u, 1u)));
        auto inner_proj = make_uniq<LogicalProjection>(121u, std::move(inner_exprs));
        inner_proj->children.push_back(std::move(scan));

        vector<unique_ptr<Expression>> outer_exprs;
        outer_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(121u, 1u)));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalProjection>(122u, std::move(outer_exprs));
        plan->children.push_back(std::move(inner_proj));
        plan->ResolveOperatorTypes();

        uint32_t inlined = 0u;
        auto cse_rule = MakeInlineLogicalCseRule(&inlined);
        const bool changed = cse_rule->Apply(*con.context, plan);
        CHECK_TRUE(!changed && inlined == 0u,
                   "InlineLogicalCse must refuse to drop dead throwing create_sort_key slot");
        VerifyLogicalPlanInvariants(*plan, "CreateSortKeyDeadThrowing");
    }

    // 8e. Consumer allowlist: create_sort_key referenced in child_pos==0 (value arg of arg_max_null)
    //     or plain projection MUST NOT be inlined.
    {
        auto scan = MakeBaseChunkScan(*con.context, 130u,
                                      {LogicalType::INTEGER, LogicalType::INTEGER});
        vector<unique_ptr<Expression>> sk_args;
        sk_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(130u, 0u)));
        sk_args.push_back(make_uniq<BoundConstantExpression>(Value("ASC NULLS LAST")));
        auto sk_call = MakeFuncExpr("create_sort_key", LogicalType::BIGINT, std::move(sk_args));

        vector<unique_ptr<Expression>> inner_exprs;
        inner_exprs.push_back(std::move(sk_call));
        inner_exprs.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(130u, 1u)));
        auto inner_proj = make_uniq<LogicalProjection>(131u, std::move(inner_exprs));
        inner_proj->children.push_back(std::move(scan));

        vector<unique_ptr<Expression>> bad_agg_args;
        bad_agg_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(131u, 0u)));
        bad_agg_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(131u, 1u)));
        vector<unique_ptr<Expression>> agg_exprs;
        agg_exprs.push_back(
            MakeAggExpr("arg_max_null", LogicalType::BIGINT, std::move(bad_agg_args)));
        auto agg = make_uniq<LogicalAggregate>(132u, 133u, std::move(agg_exprs));
        agg->children.push_back(std::move(inner_proj));

        unique_ptr<LogicalOperator> plan(agg.release());
        plan->ResolveOperatorTypes();

        uint32_t inlined = 0u;
        auto cse_rule = MakeInlineLogicalCseRule(&inlined);
        const bool changed = cse_rule->Apply(*con.context, plan);
        CHECK_TRUE(!changed && inlined == 0u,
                   "InlineLogicalCse must refuse to inline create_sort_key into value arg (pos 0)");
        VerifyLogicalPlanInvariants(*plan, "CreateSortKeyBadConsumerPos");
    }
}

} // namespace

int main() {
    ScopedEnvVar clear_verify("TENZZA_VERIFY_PLAN_INVARIANTS", nullptr);
    ScopedEnvVar clear_disable("TENZZA_DISABLE_POST_OPT", nullptr);

    TestPassManagerOnceAndFixedPoint();
    TestDisableRuleOptionAndTelemetry();
    TestVerifyLogicalPlanInvariants();
    TestStripCompressShellsZeroOrphanProjections();
    TestCanonicalizeFuncAliasesIdempotent();
    TestExpandScalarMacrosBitExactAndNullGuard();
    TestFailClosedThrowSafetyRegressions();
    TestInlineCseCreateSortKeyAndThrowSafety();

    if (g_failures != 0) {
        std::cerr << "tenzza_logical_optimizer_test FAILED (" << g_failures << " failures)"
                  << std::endl;
        return 1;
    }
    std::cout << "tenzza_logical_optimizer_test PASSED (all 8 suites)" << std::endl;
    return 0;
}
