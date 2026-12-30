// SPDX-License-Identifier: Apache-2.0
// Unit tests for Logical Rule 10: FunctionalDependencyStrip & ZoneMap Overflow Proof.
// Included inside anonymous namespace of tests/logical_optimizer_test.cpp (strict -std=c++11).
#pragma once

} // namespace
#include "planner/expr_ast_analysis.hpp"
#include <limits>
#include <unordered_map>
namespace {

const LogicalAggregate *FindFirstLogicalAgg(const LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return &op.Cast<LogicalAggregate>();
    }
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c]) {
            const LogicalAggregate *found = FindFirstLogicalAgg(*op.children[c]);
            if (found != nullptr) {
                return found;
            }
        }
    }
    return nullptr;
}

void TestLogicalFdAggregateStripRule() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);

    // 11a. Inline GROUP BY k, k + 1, error(k) -> strips k + 1, keeps k and error(k),
    //      preserves exact output arity/order/types, passes VerifyLogicalPlanInvariants,
    //      and is idempotent on second application.
    {
        auto scan = MakeBaseChunkScan(*con.context, 10u, {LogicalType::BIGINT, LogicalType::INTEGER});
        vector<unique_ptr<Expression>> aggs;
        aggs.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        auto agg = make_uniq<LogicalAggregate>(11u, 12u, std::move(aggs));
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(10u, 0u)));
        vector<unique_ptr<Expression>> add_args;
        add_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(10u, 0u)));
        add_args.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(1)));
        agg->groups.push_back(MakeFuncExpr("+", LogicalType::BIGINT, std::move(add_args)));
        vector<unique_ptr<Expression>> err_args;
        err_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(10u, 0u)));
        agg->groups.push_back(MakeFuncExpr("error", LogicalType::BIGINT, std::move(err_args)));
        agg->children.push_back(std::move(scan));

        // Add an ancestor LogicalProjection referencing all 4 outputs of agg.
        vector<unique_ptr<Expression>> top_exprs;
        top_exprs.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(11u, 0u)));
        top_exprs.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(11u, 1u)));
        top_exprs.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(11u, 2u)));
        top_exprs.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(12u, 0u)));
        unique_ptr<LogicalOperator> plan = make_uniq<LogicalProjection>(13u, std::move(top_exprs));
        plan->children.push_back(std::move(agg));
        plan->ResolveOperatorTypes();

        uint32_t stripped = 0u;
        auto rule = MakeFunctionalDependencyStripRule(&stripped);
        CHECK_TRUE(rule->Apply(*con.context, plan), "11a: inline FD strip must fire");
        CHECK_TRUE(stripped == 1u, "11a: exactly k + 1 stripped; error(k) preserved");
        VerifyLogicalPlanInvariants(*plan, "FdStrip_11a");

        const LogicalAggregate *agg_after = FindFirstLogicalAgg(*plan);
        CHECK_TRUE(agg_after != nullptr && agg_after->groups.size() == 2u,
                   "11a: agg.groups shrunk from 3 to 2");
        CHECK_TRUE(plan->types.size() == 4u && plan->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
                       plan->children[0]->types.size() == 4u,
                   "11a: wrapper LogicalProjection preserves exact 4-column output arity");

        // Idempotency check: second application must be a no-op.
        CHECK_TRUE(!rule->Apply(*con.context, plan), "11a: second application must be idempotent no-op");
        CHECK_TRUE(stripped == 1u, "11a: stripped count unchanged on re-run");
    }

    // 11b. Child LogicalProjection unwrapping + dead-slot pruning!
    //      cproj has [k, k - 1, k - 2, v]; agg groups by [cproj.0, cproj.1, cproj.2] with SUM(cproj.3).
    //      Derived slots (k - 1, k - 2) must be pruned from cproj; k and v must stay & remap cleanly.
    {
        auto scan = MakeBaseChunkScan(*con.context, 20u, {LogicalType::INTEGER, LogicalType::BIGINT});
        vector<unique_ptr<Expression>> cproj_exprs;
        cproj_exprs.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(20u, 0u)));
        {
            vector<unique_ptr<Expression>> a1;
            a1.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(20u, 0u)));
            a1.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
            cproj_exprs.push_back(MakeFuncExpr("-", LogicalType::INTEGER, std::move(a1)));
        }
        {
            vector<unique_ptr<Expression>> a2;
            a2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(20u, 0u)));
            a2.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(2)));
            cproj_exprs.push_back(MakeFuncExpr("-", LogicalType::INTEGER, std::move(a2)));
        }
        cproj_exprs.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(20u, 1u)));
        auto cproj = make_uniq<LogicalProjection>(21u, std::move(cproj_exprs));
        cproj->children.push_back(std::move(scan));

        vector<unique_ptr<Expression>> aggs;
        vector<unique_ptr<Expression>> sum_args;
        sum_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(21u, 3u)));
        aggs.push_back(MakeAggExpr("sum", LogicalType::HUGEINT, std::move(sum_args)));
        auto agg = make_uniq<LogicalAggregate>(22u, 23u, std::move(aggs));
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(21u, 0u)));
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(21u, 1u)));
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(21u, 2u)));
        GroupingSet gs;
        gs.insert(0u);
        gs.insert(1u);
        gs.insert(2u);
        agg->grouping_sets.push_back(std::move(gs));
        agg->children.push_back(std::move(cproj));

        unique_ptr<LogicalOperator> plan = std::move(agg);
        plan->ResolveOperatorTypes();

        uint32_t stripped = 0u;
        auto rule = MakeFunctionalDependencyStripRule(&stripped);
        CHECK_TRUE(rule->Apply(*con.context, plan), "11b: child-projection FD strip must fire");
        CHECK_TRUE(stripped == 2u, "11b: 2 derived keys stripped");
        VerifyLogicalPlanInvariants(*plan, "FdStrip_11b");

        const LogicalAggregate *agg_after = FindFirstLogicalAgg(*plan);
        CHECK_TRUE(agg_after != nullptr && agg_after->groups.size() == 1u,
                   "11b: agg.groups shrunk from 3 to 1");
        CHECK_TRUE(agg_after != nullptr && agg_after->grouping_sets.size() == 1u &&
                       agg_after->grouping_sets[0].size() == 1u &&
                       agg_after->grouping_sets[0].count(0u) == 1u,
                   "11b: single grouping_set synced to {0}");
        CHECK_TRUE(agg_after != nullptr && agg_after->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
                       agg_after->children[0]->expressions.size() == 2u,
                   "11b: dead derived slots pruned from child LogicalProjection (4 -> 2)");
    }

    // 11c. Child-projection slot referenced by BOTH a stripped group key AND an aggregate
    //      argument (SUM(k - 1)) MUST NOT be pruned from cproj; duplicate bare key still stripped.
    {
        auto scan = MakeBaseChunkScan(*con.context, 30u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> cproj_exprs;
        cproj_exprs.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(30u, 0u)));
        cproj_exprs.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(30u, 0u)));
        {
            vector<unique_ptr<Expression>> a1;
            a1.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(30u, 0u)));
            a1.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
            cproj_exprs.push_back(MakeFuncExpr("-", LogicalType::INTEGER, std::move(a1)));
        }
        auto cproj = make_uniq<LogicalProjection>(31u, std::move(cproj_exprs));
        cproj->children.push_back(std::move(scan));

        vector<unique_ptr<Expression>> aggs;
        vector<unique_ptr<Expression>> sum_args;
        sum_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(31u, 2u)));
        aggs.push_back(MakeAggExpr("sum", LogicalType::HUGEINT, std::move(sum_args)));
        auto agg = make_uniq<LogicalAggregate>(32u, 33u, std::move(aggs));
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(31u, 2u)));
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(31u, 0u)));
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(31u, 1u)));
        agg->children.push_back(std::move(cproj));

        unique_ptr<LogicalOperator> plan = std::move(agg);
        plan->ResolveOperatorTypes();

        uint32_t stripped = 0u;
        auto rule = MakeFunctionalDependencyStripRule(&stripped);
        CHECK_TRUE(rule->Apply(*con.context, plan), "11c: dependent-before-base + dup key must fire");
        CHECK_TRUE(stripped == 2u, "11c: both k - 1 (idx 0) and duplicate k (idx 2) stripped");
        VerifyLogicalPlanInvariants(*plan, "FdStrip_11c");

        const LogicalAggregate *agg_after = FindFirstLogicalAgg(*plan);
        CHECK_TRUE(agg_after != nullptr && agg_after->groups.size() == 1u, "11c: 1 base key kept");
        // Slot 1 (duplicate k) pruned, slot 2 (k - 1) kept because SUM(cproj.2) still references it!
        CHECK_TRUE(agg_after != nullptr && agg_after->children[0]->expressions.size() == 2u,
                   "11c: dup-only slot pruned while agg-used slot preserved (3 -> 2)");
    }

    // 11d. Unsound base types MUST decline: FLOAT, DOUBLE, TIME_TZ, INTERVAL, NOCASE VARCHAR.
    {
        const LogicalType unsound_types[5] = {
            LogicalType::FLOAT,
            LogicalType::DOUBLE,
            LogicalType::TIME_TZ,
            LogicalType::INTERVAL,
            LogicalType::VARCHAR_COLLATION("NOCASE"),
        };
        for (size_t i = 0u; i < 5u; ++i) {
            const idx_t base_t = static_cast<idx_t>(40u + i * 3u);
            auto scan = MakeBaseChunkScan(*con.context, base_t, {unsound_types[i]});
            vector<unique_ptr<Expression>> aggs;
            aggs.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
            auto agg = make_uniq<LogicalAggregate>(base_t + 1u, base_t + 2u, std::move(aggs));
            agg->groups.push_back(make_uniq<BoundColumnRefExpression>(unsound_types[i], ColumnBinding(base_t, 0u)));
            vector<unique_ptr<Expression>> fn_args;
            fn_args.push_back(make_uniq<BoundColumnRefExpression>(unsound_types[i], ColumnBinding(base_t, 0u)));
            agg->groups.push_back(MakeFuncExpr("lower", LogicalType::VARCHAR, std::move(fn_args)));
            agg->children.push_back(std::move(scan));
            unique_ptr<LogicalOperator> plan = std::move(agg);
            plan->ResolveOperatorTypes();

            uint32_t stripped = 0u;
            auto rule = MakeFunctionalDependencyStripRule(&stripped);
            CHECK_TRUE(!rule->Apply(*con.context, plan) && stripped == 0u,
                       std::string("11d: unsound base type must decline: ") + unsound_types[i].ToString());
        }
    }

    // 11e. GROUPING SETS (>1 sets) and constant-only extra group key MUST decline;
    //      sound discrete types (UHUGEINT, UUID, binary VARCHAR) MUST accept.
    {
        auto scan = MakeBaseChunkScan(*con.context, 60u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> aggs;
        aggs.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        auto agg = make_uniq<LogicalAggregate>(61u, 62u, std::move(aggs));
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(60u, 0u)));
        vector<unique_ptr<Expression>> add_args;
        add_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(60u, 0u)));
        add_args.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        agg->groups.push_back(MakeFuncExpr("+", LogicalType::INTEGER, std::move(add_args)));
        GroupingSet gs0;
        gs0.insert(0u);
        gs0.insert(1u);
        GroupingSet gs1;
        gs1.insert(0u);
        agg->grouping_sets.push_back(std::move(gs0));
        agg->grouping_sets.push_back(std::move(gs1));
        agg->children.push_back(std::move(scan));
        unique_ptr<LogicalOperator> plan = std::move(agg);
        plan->ResolveOperatorTypes();

        auto rule = MakeFunctionalDependencyStripRule();
        CHECK_TRUE(!rule->Apply(*con.context, plan), "11e: multi-GROUPING-SETS aggregate must decline");
    }
    {
        const LogicalType sound_types[3] = {
            LogicalType::UHUGEINT,
            LogicalType::UUID,
            LogicalType::VARCHAR,
        };
        for (size_t i = 0u; i < 3u; ++i) {
            const idx_t base_t = static_cast<idx_t>(70u + i * 3u);
            auto scan = MakeBaseChunkScan(*con.context, base_t, {sound_types[i]});
            vector<unique_ptr<Expression>> aggs;
            aggs.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
            auto agg = make_uniq<LogicalAggregate>(base_t + 1u, base_t + 2u, std::move(aggs));
            agg->groups.push_back(make_uniq<BoundColumnRefExpression>(sound_types[i], ColumnBinding(base_t, 0u)));
            vector<unique_ptr<Expression>> fn_args;
            fn_args.push_back(make_uniq<BoundColumnRefExpression>(sound_types[i], ColumnBinding(base_t, 0u)));
            agg->groups.push_back(MakeFuncExpr("lower", LogicalType::VARCHAR, std::move(fn_args)));
            agg->children.push_back(std::move(scan));
            unique_ptr<LogicalOperator> plan = std::move(agg);
            plan->ResolveOperatorTypes();

            auto rule = MakeFunctionalDependencyStripRule();
            CHECK_TRUE(rule->Apply(*con.context, plan),
                       std::string("11e: sound base type must accept: ") + sound_types[i].ToString());
            VerifyLogicalPlanInvariants(*plan, "FdStrip_11e_sound");
        }
    }

    // 11f. End-to-end SQL via LogicalPassManager("LogicalRewrites") + tenzza_disable_rule toggle.
    {
        CHECK_TRUE(!con.Query("CREATE TABLE fd_sql_t(k INT, v BIGINT)")->HasError(), "11f: create table");
        CHECK_TRUE(!con.Query("INSERT INTO fd_sql_t SELECT (i % 16)::INT, i::BIGINT FROM range(100) t(i)")->HasError(),
                   "11f: insert rows");
        const std::string sql =
            "SELECT k, k - 1, k - 2, COUNT(*) AS c FROM fd_sql_t GROUP BY 1, 2, 3 ORDER BY c DESC LIMIT 5";

        // Enabled: auto-registered in LogicalRewrites batch -> fires and shrinks agg.groups to 1.
        unique_ptr<LogicalOperator> plan = PlanSql(con, sql, false);
        const LogicalAggregate *agg_before = FindFirstLogicalAgg(*plan);
        CHECK_TRUE(agg_before != nullptr && agg_before->groups.size() == 3u,
                   "11f: initial SQL plan starts with 3 group keys");
        LogicalPassManager pm;
        std::vector<unique_ptr<LogicalRule>> fp_batch;
        pm.AddFixedPointBatch("LogicalRewrites", std::move(fp_batch), 4u);
        PlanningTelemetry tel;
        CHECK_TRUE(pm.Run(*con.context, plan, &tel), "11f: LogicalRewrites must fire FunctionalDependencyStrip");
        CHECK_TRUE(ContainsStr(tel.fired_rules, "FunctionalDependencyStrip"),
                   "11f: fired_rules contains FunctionalDependencyStrip");
        VerifyLogicalPlanInvariants(*plan, "FdStrip_11f_enabled");
        const LogicalAggregate *agg_after = FindFirstLogicalAgg(*plan);
        CHECK_TRUE(agg_after != nullptr && agg_after->groups.size() == 1u,
                   "11f: SQL plan shrunk to 1 group key");

        // Disabled via SET tenzza_disable_rule = 'FunctionalDependencyStrip'.
        CHECK_TRUE(!con.Query("SET tenzza_disable_rule = 'FunctionalDependencyStrip'")->HasError(),
                   "11f: SET tenzza_disable_rule must succeed");
        unique_ptr<LogicalOperator> plan_dis = PlanSql(con, sql, false);
        PlanningTelemetry tel_dis;
        pm.Run(*con.context, plan_dis, &tel_dis);
        CHECK_TRUE(!ContainsStr(tel_dis.fired_rules, "FunctionalDependencyStrip"),
                   "11f: disabled FunctionalDependencyStrip must not fire");
        CHECK_TRUE(tel_dis.disabled_rules == "FunctionalDependencyStrip",
                   "11f: telemetry disabled_rules records FunctionalDependencyStrip");
        const LogicalAggregate *agg_dis = FindFirstLogicalAgg(*plan_dis);
        CHECK_TRUE(agg_dis != nullptr && agg_dis->groups.size() == 3u,
                   "11f: disabled plan keeps all 3 group keys");
        CHECK_TRUE(!con.Query("SET tenzza_disable_rule = ''")->HasError(), "11f: reset disable_rule");
    }

    // 11g. P0-1 regression: short-circuiting LogicalLimit declines Pass-2 derived-key
    //      hoisting (preserving Pass-1 duplicate bare-key stripping), while full pipeline
    //      breakers (LogicalTopN / LogicalOrder) still allow derived-key stripping.
    {
        // (1) LogicalLimit(1) directly above LogicalAggregate(GROUP BY k, k - 1): must decline.
        auto scan1 = MakeBaseChunkScan(*con.context, 90u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> aggs1;
        aggs1.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        auto agg1 = make_uniq<LogicalAggregate>(91u, 92u, std::move(aggs1));
        agg1->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(90u, 0u)));
        vector<unique_ptr<Expression>> sub1;
        sub1.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(90u, 0u)));
        sub1.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        agg1->groups.push_back(MakeFuncExpr("-", LogicalType::INTEGER, std::move(sub1)));
        agg1->children.push_back(std::move(scan1));

        unique_ptr<LogicalOperator> lim1 =
            make_uniq<LogicalLimit>(BoundLimitNode::ConstantValue(1), BoundLimitNode());
        lim1->children.push_back(std::move(agg1));
        lim1->ResolveOperatorTypes();

        uint32_t stripped1 = 0u;
        auto rule1 = MakeFunctionalDependencyStripRule(&stripped1);
        CHECK_TRUE(!rule1->Apply(*con.context, lim1) && stripped1 == 0u,
                   "11g(1): LogicalLimit above LogicalAggregate must decline Pass-2 derived key");
        const LogicalAggregate *a1 = FindFirstLogicalAgg(*lim1);
        CHECK_TRUE(a1 != nullptr && a1->groups.size() == 2u,
                   "11g(1): both k and k - 1 remain inside agg.groups under LogicalLimit");

        // (2) LogicalLimit(1) -> LogicalProjection -> LogicalAggregate(GROUP BY k, k, k - 1):
        //     Pass-1 strips duplicate bare k; Pass-2 declines derived k - 1.
        auto scan2 = MakeBaseChunkScan(*con.context, 95u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> aggs2;
        aggs2.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        auto agg2 = make_uniq<LogicalAggregate>(96u, 97u, std::move(aggs2));
        agg2->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(95u, 0u)));
        agg2->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(95u, 0u)));
        vector<unique_ptr<Expression>> sub2;
        sub2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(95u, 0u)));
        sub2.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        agg2->groups.push_back(MakeFuncExpr("-", LogicalType::INTEGER, std::move(sub2)));
        agg2->children.push_back(std::move(scan2));

        vector<unique_ptr<Expression>> mid_exprs2;
        mid_exprs2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(96u, 0u)));
        mid_exprs2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(96u, 2u)));
        mid_exprs2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(97u, 0u)));
        auto proj2 = make_uniq<LogicalProjection>(98u, std::move(mid_exprs2));
        proj2->children.push_back(std::move(agg2));

        unique_ptr<LogicalOperator> lim2 =
            make_uniq<LogicalLimit>(BoundLimitNode::ConstantValue(1), BoundLimitNode());
        lim2->children.push_back(std::move(proj2));
        lim2->ResolveOperatorTypes();

        uint32_t stripped2 = 0u;
        auto rule2 = MakeFunctionalDependencyStripRule(&stripped2);
        CHECK_TRUE(rule2->Apply(*con.context, lim2) && stripped2 == 1u,
                   "11g(2): Pass-1 duplicate bare k stripped while Pass-2 k - 1 declined under Limit");
        VerifyLogicalPlanInvariants(*lim2, "FdStrip_11g_limit_dup");
        const LogicalAggregate *a2 = FindFirstLogicalAgg(*lim2);
        CHECK_TRUE(a2 != nullptr && a2->groups.size() == 2u,
                   "11g(2): agg.groups shrinks 3 -> 2 (keeping k and k - 1)");

        // (3) LogicalTopN above LogicalAggregate(GROUP BY k, k - 1): full breaker -> strips k - 1.
        auto scan3 = MakeBaseChunkScan(*con.context, 100u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> aggs3;
        aggs3.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        auto agg3 = make_uniq<LogicalAggregate>(101u, 102u, std::move(aggs3));
        agg3->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(100u, 0u)));
        vector<unique_ptr<Expression>> sub3;
        sub3.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(100u, 0u)));
        sub3.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        agg3->groups.push_back(MakeFuncExpr("-", LogicalType::INTEGER, std::move(sub3)));
        agg3->children.push_back(std::move(scan3));

        vector<BoundOrderByNode> orders3;
        orders3.emplace_back(
            OrderType::DESCENDING, OrderByNullType::NULLS_LAST,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(102u, 0u)));
        unique_ptr<LogicalOperator> topn3 = make_uniq<LogicalTopN>(std::move(orders3), 1u, 0u);
        topn3->children.push_back(std::move(agg3));
        topn3->ResolveOperatorTypes();

        uint32_t stripped3 = 0u;
        auto rule3 = MakeFunctionalDependencyStripRule(&stripped3);
        CHECK_TRUE(rule3->Apply(*con.context, topn3) && stripped3 == 1u,
                   "11g(3): LogicalTopN above LogicalAggregate must still strip derived k - 1");
        VerifyLogicalPlanInvariants(*topn3, "FdStrip_11g_topn");
        const LogicalAggregate *a3 = FindFirstLogicalAgg(*topn3);
        CHECK_TRUE(a3 != nullptr && a3->groups.size() == 1u,
                   "11g(3): LogicalTopN plan shrunk to 1 group key");

        // (4) LogicalLimit -> LogicalOrder -> LogicalAggregate(GROUP BY k, k - 1):
        //     intervening LogicalOrder is a full breaker -> strips k - 1.
        auto scan4 = MakeBaseChunkScan(*con.context, 105u, {LogicalType::INTEGER});
        vector<unique_ptr<Expression>> aggs4;
        aggs4.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        auto agg4 = make_uniq<LogicalAggregate>(106u, 107u, std::move(aggs4));
        agg4->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(105u, 0u)));
        vector<unique_ptr<Expression>> sub4;
        sub4.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(105u, 0u)));
        sub4.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        agg4->groups.push_back(MakeFuncExpr("-", LogicalType::INTEGER, std::move(sub4)));
        agg4->children.push_back(std::move(scan4));

        vector<BoundOrderByNode> orders4;
        orders4.emplace_back(
            OrderType::DESCENDING, OrderByNullType::NULLS_LAST,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(107u, 0u)));
        auto ord4 = make_uniq<LogicalOrder>(std::move(orders4));
        ord4->children.push_back(std::move(agg4));
        unique_ptr<LogicalOperator> lim4 =
            make_uniq<LogicalLimit>(BoundLimitNode::ConstantValue(1), BoundLimitNode());
        lim4->children.push_back(std::move(ord4));
        lim4->ResolveOperatorTypes();

        uint32_t stripped4 = 0u;
        auto rule4 = MakeFunctionalDependencyStripRule(&stripped4);
        CHECK_TRUE(rule4->Apply(*con.context, lim4) && stripped4 == 1u,
                   "11g(4): LogicalLimit over LogicalOrder must still strip derived k - 1");
        VerifyLogicalPlanInvariants(*lim4, "FdStrip_11g_limit_order");
        const LogicalAggregate *a4 = FindFirstLogicalAgg(*lim4);
        CHECK_TRUE(a4 != nullptr && a4->groups.size() == 1u,
                   "11g(4): LogicalLimit over LogicalOrder shrunk to 1 group key");
    }

    // 11h. Universal interval-arithmetic signed-integer overflow-freedom proof
    //      (`ast_analysis::ExprMayThrowAtRuntimeWithBoundsAst`).
    {
        using ast_analysis::ExactSignedIntBounds;
        using ast_analysis::ExprMayThrowAtRuntimeWithBoundsAst;

        auto make_bin = [&](const std::string &op, const LogicalType &lt,
                            unique_ptr<Expression> lhs, unique_ptr<Expression> rhs) {
            vector<unique_ptr<Expression>> args;
            args.push_back(std::move(lhs));
            args.push_back(std::move(rhs));
            return MakeFuncExpr(op, lt, std::move(args));
        };
        auto make_un = [&](const std::string &op, const LogicalType &lt,
                           unique_ptr<Expression> arg) {
            vector<unique_ptr<Expression>> args;
            args.push_back(std::move(arg));
            return MakeFuncExpr(op, lt, std::move(args));
        };

        const int64_t i32_min = std::numeric_limits<int32_t>::min();
        const int64_t i32_max = std::numeric_limits<int32_t>::max();
        const int64_t i64_min = std::numeric_limits<int64_t>::min();
        const int64_t i64_max = std::numeric_limits<int64_t>::max();

        std::unordered_map<size_t, ExactSignedIntBounds> safe_i32;
        safe_i32[0u] = ExactSignedIntBounds(i32_min + 10LL, i32_max - 10LL);

        // Safe [INT32_MIN + 10, INT32_MAX - 10] for k - 1, k - 3, k + 5, (k - 1) - 2, COALESCE(k - 1, 0).
        auto e_sub1 = make_bin("-", LogicalType::INTEGER,
                               make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                               make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        auto e_sub3 = make_bin("-", LogicalType::INTEGER,
                               make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                               make_uniq<BoundConstantExpression>(Value::INTEGER(3)));
        auto e_add5 = make_bin("+", LogicalType::INTEGER,
                               make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                               make_uniq<BoundConstantExpression>(Value::INTEGER(5)));
        auto e_nested = make_bin("-", LogicalType::INTEGER, e_sub1->Copy(),
                                 make_uniq<BoundConstantExpression>(Value::INTEGER(2)));
        auto e_coal = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_COALESCE,
                                                         LogicalType::INTEGER);
        e_coal->children.push_back(e_sub1->Copy());
        e_coal->children.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(0)));

        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_sub1, safe_i32), "11h: safe k - 1");
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_sub3, safe_i32), "11h: safe k - 3");
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_add5, safe_i32), "11h: safe k + 5");
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_nested, safe_i32), "11h: safe (k - 1) - 2");
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_coal, safe_i32), "11h: safe COALESCE(k - 1, 0)");

        // Unsafe [INT32_MIN, 100] for k - 1 -> true; safe for k + 1 -> false.
        std::unordered_map<size_t, ExactSignedIntBounds> lo_edge_i32;
        lo_edge_i32[0u] = ExactSignedIntBounds(i32_min, 100LL);
        auto e_add1 = make_bin("+", LogicalType::INTEGER,
                               make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                               make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_sub1, lo_edge_i32),
                   "11h: [INT32_MIN, 100] k - 1 must fail closed");
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_add1, lo_edge_i32),
                   "11h: [INT32_MIN, 100] k + 1 is provably safe");

        // Unsafe [-100, INT32_MAX] for k + 1 -> true.
        std::unordered_map<size_t, ExactSignedIntBounds> hi_edge_i32;
        hi_edge_i32[0u] = ExactSignedIntBounds(-100LL, i32_max);
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_add1, hi_edge_i32),
                   "11h: [-100, INT32_MAX] k + 1 must fail closed");

        // INT64_MIN unary negation (`-k` and `negate(k)`) -> true; [INT64_MIN + 1, INT64_MAX] -> false.
        std::unordered_map<size_t, ExactSignedIntBounds> edge_i64, safe_i64;
        edge_i64[0u] = ExactSignedIntBounds(i64_min, 0LL);
        safe_i64[0u] = ExactSignedIntBounds(i64_min + 1LL, i64_max);
        auto e_neg_i64 = make_un("-", LogicalType::BIGINT,
                                 make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, 0u));
        auto e_negate_i64 = make_un("negate", LogicalType::BIGINT,
                                    make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, 0u));
        auto e_abs_i64 = make_un("abs", LogicalType::BIGINT,
                                 make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, 0u));
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_neg_i64, edge_i64),
                   "11h: -INT64_MIN must fail closed");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_negate_i64, edge_i64),
                   "11h: negate(INT64_MIN) must fail closed");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_abs_i64, edge_i64),
                   "11h: abs(INT64_MIN) must fail closed");
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_neg_i64, safe_i64),
                   "11h: -[INT64_MIN + 1, INT64_MAX] is safe");
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_abs_i64, safe_i64),
                   "11h: abs([INT64_MIN + 1, INT64_MAX]) is safe");

        // Safe / unsafe multiplication `*` (all 4 interval corners).
        std::unordered_map<size_t, ExactSignedIntBounds> mul_safe, mul_unsafe;
        mul_safe[0u] = ExactSignedIntBounds(-1000LL, 1000LL);
        mul_unsafe[0u] = ExactSignedIntBounds(-50000LL, 50000LL);
        auto e_mul_c = make_bin("*", LogicalType::INTEGER,
                                make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                                make_uniq<BoundConstantExpression>(Value::INTEGER(-1000)));
        auto e_mul_sq = make_bin("*", LogicalType::INTEGER,
                                 make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                                 make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u));
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_mul_c, mul_safe),
                   "11h: [-1000, 1000] * -1000 is safe in INT32");
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_mul_sq, mul_safe),
                   "11h: [-1000, 1000]^2 is safe in INT32");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_mul_sq, mul_unsafe),
                   "11h: [-50000, 50000]^2 overflows INT32 -> must fail closed");

        // TINYINT exact boundary checks.
        std::unordered_map<size_t, ExactSignedIntBounds> i8_b;
        i8_b[0u] = ExactSignedIntBounds(-120LL, 120LL);
        auto e_i8_ok = make_bin("+", LogicalType::TINYINT,
                                make_uniq<BoundReferenceExpression>(LogicalType::TINYINT, 0u),
                                make_uniq<BoundConstantExpression>(Value::TINYINT(7)));
        auto e_i8_bad = make_bin("+", LogicalType::TINYINT,
                                 make_uniq<BoundReferenceExpression>(LogicalType::TINYINT, 0u),
                                 make_uniq<BoundConstantExpression>(Value::TINYINT(8)));
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_i8_ok, i8_b), "11h: TINYINT 120 + 7 safe");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_i8_bad, i8_b), "11h: TINYINT 120 + 8 overflows");

        // Missing bounds, malformed bounds, division, error(), and BoundColumnRefExpression.
        std::unordered_map<size_t, ExactSignedIntBounds> empty_b, inv_b;
        inv_b[0u] = ExactSignedIntBounds(10LL, -10LL);
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_sub1, empty_b), "11h: missing bounds -> true");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_sub1, inv_b), "11h: inverted bounds -> true");
        auto e_div = make_bin("/", LogicalType::INTEGER,
                              make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                              make_uniq<BoundConstantExpression>(Value::INTEGER(2)));
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_div, safe_i32), "11h: division -> true");
        auto e_err = make_un("error", LogicalType::INTEGER,
                             make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u));
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_err, safe_i32), "11h: error() -> true");

        vector<ColumnBinding> binds;
        binds.push_back(ColumnBinding(77u, 0u));
        auto e_colref_sub1 = make_bin(
            "-", LogicalType::INTEGER,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(77u, 0u)),
            make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_colref_sub1, safe_i32, &binds),
                   "11h: BoundColumnRef safe with input_bindings");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_colref_sub1, safe_i32, nullptr),
                   "11h: BoundColumnRef without input_bindings -> fail closed");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_colref_sub1, lo_edge_i32, &binds),
                   "11h: BoundColumnRef unsafe with input_bindings -> fail closed");

        // P1-1(1): Intermediate-node overflow cancellation: (k - 10) + 10 on [INT32_MIN, 0] MUST fail closed.
        auto e_cancel_inner = make_bin("-", LogicalType::INTEGER,
                                       make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                                       make_uniq<BoundConstantExpression>(Value::INTEGER(10)));
        auto e_cancel = make_bin("+", LogicalType::INTEGER, std::move(e_cancel_inner),
                                 make_uniq<BoundConstantExpression>(Value::INTEGER(10)));
        std::unordered_map<size_t, ExactSignedIntBounds> neg_edge_i32;
        neg_edge_i32[0u] = ExactSignedIntBounds(i32_min, 0LL);
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_cancel, neg_edge_i32),
                   "11h: intermediate overflow (k - 10) + 10 on [INT32_MIN, 0] must fail closed");

        // P1-1(2): Unsigned types (UINTEGER, UBIGINT) MUST fail closed.
        std::unordered_map<size_t, ExactSignedIntBounds> small_pos;
        small_pos[0u] = ExactSignedIntBounds(0LL, 100LL);
        auto e_u32 = make_bin("+", LogicalType::UINTEGER,
                              make_uniq<BoundReferenceExpression>(LogicalType::UINTEGER, 0u),
                              make_uniq<BoundConstantExpression>(Value::UINTEGER(1)));
        auto e_u64 = make_bin("-", LogicalType::UBIGINT,
                              make_uniq<BoundReferenceExpression>(LogicalType::UBIGINT, 0u),
                              make_uniq<BoundConstantExpression>(Value::UBIGINT(1)));
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_u32, small_pos), "11h: UINTEGER must fail closed");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_u64, small_pos), "11h: UBIGINT must fail closed");

        // P1-1(3): NULL BOUND_CONSTANT (k - NULL::INTEGER) fails closed cleanly without crashing.
        auto e_null_sub = make_bin("-", LogicalType::INTEGER,
                                   make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                                   make_uniq<BoundConstantExpression>(Value(LogicalType::INTEGER)));
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_null_sub, safe_i32),
                   "11h: k - NULL::INTEGER fails closed without crashing");

        // P1-1(4): HUGEINT safe vs unsafe multiplication + lossless widening BOUND_CAST(INT32 -> BIGINT).
        std::unordered_map<size_t, ExactSignedIntBounds> h_safe, h_unsafe;
        h_safe[0u] = ExactSignedIntBounds(-1000000000000LL, 1000000000000LL);
        h_unsafe[0u] = ExactSignedIntBounds(i64_max / 2LL + 1LL, i64_max);
        auto e_hmul = make_bin("*", LogicalType::HUGEINT,
                               make_uniq<BoundReferenceExpression>(LogicalType::HUGEINT, 0u),
                               make_uniq<BoundConstantExpression>(Value::HUGEINT(hugeint_t(2))));
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_hmul, h_safe),
                   "11h: HUGEINT [-1e12, 1e12] * 2 is safe");
        CHECK_TRUE(ExprMayThrowAtRuntimeWithBoundsAst(*e_hmul, h_unsafe),
                   "11h: HUGEINT [INT64_MAX/2 + 1, INT64_MAX] * 2 fails closed");

        std::unordered_map<size_t, ExactSignedIntBounds> wide_i32;
        wide_i32[0u] = ExactSignedIntBounds(0LL, 1000000LL);
        auto e_widen_mul = make_bin(
            "*", LogicalType::BIGINT,
            BoundCastExpression::AddCastToType(
                *con.context, make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u),
                LogicalType::BIGINT, false),
            make_uniq<BoundConstantExpression>(Value::BIGINT(3000)));
        CHECK_TRUE(!ExprMayThrowAtRuntimeWithBoundsAst(*e_widen_mul, wide_i32),
                   "11h: lossless widening CAST(k_i32 AS BIGINT) * 3000 is safe");

        // P1-1(5): BoundAggregateExpression throw-safety allowlist (P0-1 regression).
        auto make_arg_vec = [](const LogicalType &lt) {
            vector<unique_ptr<Expression>> v;
            v.push_back(make_uniq<BoundReferenceExpression>(lt, 0u));
            return v;
        };
        auto agg_kurt = MakeAggExpr("kurtosis", LogicalType::DOUBLE, make_arg_vec(LogicalType::DOUBLE));
        auto agg_skew = MakeAggExpr("skewness", LogicalType::DOUBLE, make_arg_vec(LogicalType::DOUBLE));
        auto agg_sum_h = MakeAggExpr("sum", LogicalType::HUGEINT, make_arg_vec(LogicalType::HUGEINT));
        auto agg_sno_i64 = MakeAggExpr("sum_no_overflow", LogicalType::BIGINT, make_arg_vec(LogicalType::BIGINT));
        auto agg_err_flag = MakeAggExpr("count", LogicalType::BIGINT, make_arg_vec(LogicalType::INTEGER));
        agg_err_flag->function.errors = FunctionErrors::CAN_THROW_RUNTIME_ERROR;
        auto agg_throw_flt = MakeAggExpr("count", LogicalType::BIGINT, make_arg_vec(LogicalType::INTEGER),
                                         e_sub1->Copy());
        auto agg_cstar = MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>());
        auto agg_cnt = MakeAggExpr("count", LogicalType::BIGINT, make_arg_vec(LogicalType::INTEGER));
        auto agg_sum_i32 = MakeAggExpr("sum", LogicalType::HUGEINT, make_arg_vec(LogicalType::INTEGER));

        CHECK_TRUE(ast_analysis::ExprMayThrowAtRuntimeAst(*agg_kurt), "11h: kurtosis must be may-throw");
        CHECK_TRUE(ast_analysis::ExprMayThrowAtRuntimeAst(*agg_skew), "11h: skewness must be may-throw");
        CHECK_TRUE(ast_analysis::ExprMayThrowAtRuntimeAst(*agg_sum_h), "11h: sum(HUGEINT) must be may-throw");
        CHECK_TRUE(ast_analysis::ExprMayThrowAtRuntimeAst(*agg_sno_i64), "11h: sum_no_overflow(BIGINT)->BIGINT must be may-throw");
        CHECK_TRUE(ast_analysis::ExprMayThrowAtRuntimeAst(*agg_err_flag), "11h: CAN_THROW_RUNTIME_ERROR agg must be may-throw");
        CHECK_TRUE(ast_analysis::ExprMayThrowAtRuntimeAst(*agg_throw_flt), "11h: agg with throwing FILTER must be may-throw");
        CHECK_TRUE(!ast_analysis::ExprMayThrowAtRuntimeAst(*agg_cstar), "11h: count_star is safe");
        CHECK_TRUE(!ast_analysis::ExprMayThrowAtRuntimeAst(*agg_cnt), "11h: count(INTEGER) is safe");
        CHECK_TRUE(!ast_analysis::ExprMayThrowAtRuntimeAst(*agg_sum_i32), "11h: sum(INTEGER) is safe");
    }
}
