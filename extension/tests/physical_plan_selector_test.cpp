// SPDX-License-Identifier: Apache-2.0
// 11th CTest `tenzza_physical_plan_selector` (Part 1):
// Standalone strict C++11 unit tests for:
//   1. ColumnStatsProvider (live DuckDB BaseStatistics O(1) + fallback defaults + gpu_cost_profile)
//   2. O(N) bottom-up PropagatePlanStats across all relational operators
//   3. RuntimeStatsCache bounded LRU, epoch invalidation, IRuntimeStatsSink, & AQE override
//   4. PhysicalPassManager (4 rules, fired/skipped telemetry, tenzza_disable_rule, Tier1Base gate)
//   5. Release-active VerifyPhysicalPlanInvariants catching all 4 broken ExecNode invariants
// Strict -std=c++11.

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "optimizer/cost/column_stats_provider.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "optimizer/physical/physical_pass_manager.hpp"
#include "plan/exec_ir.hpp"
#include "tenzza_extension.hpp"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <iostream>
#include <string>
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

void LoadTenzzaStatic(DuckDB &db) {
    TenzzaExtension ext;
    ext.Load(db);
}

void DummyScalarFn(DataChunk & /*args*/, ExpressionState & /*state*/, Vector & /*result*/) {}

unique_ptr<BoundFunctionExpression> MakeFuncExpr(const std::string &name,
                                                 const LogicalType &ret_type,
                                                 vector<unique_ptr<Expression>> args) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < args.size(); ++i) {
        arg_types.push_back(args[i]->return_type);
    }
    ScalarFunction sf(name, arg_types, ret_type, DummyScalarFn);
    return make_uniq<BoundFunctionExpression>(ret_type, sf, std::move(args), nullptr);
}

unique_ptr<BoundAggregateExpression> MakeAggExpr(const std::string &name,
                                                 const LogicalType &ret_type,
                                                 vector<unique_ptr<Expression>> args) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < args.size(); ++i) {
        arg_types.push_back(args[i]->return_type);
    }
    AggregateFunction af(name, std::move(arg_types), ret_type, nullptr, nullptr, nullptr, nullptr, nullptr, FunctionNullHandling::DEFAULT_NULL_HANDLING);
    return make_uniq<BoundAggregateExpression>(
        af, std::move(args), nullptr, nullptr, AggregateType::NON_DISTINCT);
}

shared_ptr<ExecNode> LowerSqlToExecTree(Connection &con, const std::string &sql) {
    con.BeginTransaction();
    Parser parser;
    parser.ParseQuery(sql);
    CHECK_TRUE(!parser.statements.empty(), "parsed SQL statement: " + sql);
    Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    unique_ptr<LogicalOperator> plan = std::move(planner.plan);
    Optimizer optimizer(*planner.binder, *con.context);
    plan = optimizer.Optimize(std::move(plan));
    std::string fail_reason;
    shared_ptr<ExecNode> root = LowerLogicalPlanToExecTree(*con.context, *plan, fail_reason);
    con.Commit();
    if (!root) {
        std::cerr << "[INFO] LowerLogicalPlanToExecTree failed for SQL (" << sql
                  << "): " << fail_reason << std::endl;
    }
    return root;
}

const ExecNode *FindFirstNodeOfKind(const ExecNode &node, ExecNodeKind kind) {
    if (node.kind == kind) {
        return &node;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            const ExecNode *found = FindFirstNodeOfKind(*node.children[c], kind);
            if (found != nullptr) {
                return found;
            }
        }
    }
    return nullptr;
}

shared_ptr<ExecNode> MakeSyntheticScan(idx_t table_idx,
                                       uint64_t est_rows,
                                       const vector<LogicalType> &types,
                                       const std::vector<ColumnStatSummary> *preset_stats = nullptr) {
    shared_ptr<ExecNode> scan = make_shared_ptr<ExecNode>();
    scan->kind = ExecNodeKind::SEQ_SCAN;
    scan->original_type = LogicalOperatorType::LOGICAL_GET;
    scan->table_index = table_idx;
    scan->estimated_cardinality = est_rows;
    scan->has_estimated_cardinality = true;
    scan->output_types = types;
    for (size_t i = 0u; i < types.size(); ++i) {
        scan->output_bindings.push_back(ColumnBinding(table_idx, static_cast<idx_t>(i)));
    }
    if (preset_stats != nullptr) {
        scan->est_stats.populated = true;
        scan->est_stats.est_rows = est_rows;
        scan->est_stats.est_ndv = est_rows;
        scan->est_stats.col_stats = *preset_stats;
    }
    return scan;
}

bool ContainsRule(const std::vector<std::string> &rules, const std::string &target) {
    return std::find(rules.begin(), rules.end(), target) != rules.end();
}

// ============================================================================
// Test 1: ColumnStatsProvider O(1) DuckDB BaseStatistics + Fallbacks + Cost Helpers
// ============================================================================

void TestColumnStatsProviderAndCostHelpers() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);

    CHECK_TRUE(!con.Query(
                       "CREATE TABLE stats_tbl("
                       "id BIGINT NOT NULL, "
                       "val INTEGER, "
                       "tag VARCHAR)")
                    ->HasError(),
               "create stats_tbl");
    CHECK_TRUE(!con.Query(
                       "INSERT INTO stats_tbl "
                       "SELECT i AS id, "
                       "       CASE WHEN i % 10 = 0 THEN NULL ELSE (i - 200)::INTEGER END AS val, "
                       "       CASE WHEN i = 1 THEN 'abcdefghijklmnopqrstuvwx' ELSE 'short' END AS tag "
                       "FROM range(1, 501) t(i)")
                    ->HasError(),
               "insert 500 rows into stats_tbl");

    shared_ptr<ExecNode> root = LowerSqlToExecTree(con, "SELECT id, val, tag FROM stats_tbl");
    CHECK_TRUE(root != nullptr, "lower SELECT id, val, tag FROM stats_tbl");
    if (!root) {
        return;
    }
    const ExecNode *scan = FindFirstNodeOfKind(*root, ExecNodeKind::SEQ_SCAN);
    CHECK_TRUE(scan != nullptr, "found SEQ_SCAN in lowered tree");
    if (!scan) {
        return;
    }

    ColumnStatsProvider provider;
    con.BeginTransaction();
    const uint64_t rows = provider.EstimateScanRowCount(con.context.get(), *scan);
    CHECK_TRUE(rows == 500ULL, "EstimateScanRowCount == 500");

    ColumnStatSummary s_id;
    ColumnStatSummary s_val;
    ColumnStatSummary s_tag;
    CHECK_TRUE(provider.QueryScanColumnStats(con.context.get(), *scan, 0u, s_id),
               "QueryScanColumnStats(id) hit DuckDB BaseStatistics");
    CHECK_TRUE(provider.QueryScanColumnStats(con.context.get(), *scan, 1u, s_val),
               "QueryScanColumnStats(val) hit DuckDB BaseStatistics");
    CHECK_TRUE(provider.QueryScanColumnStats(con.context.get(), *scan, 2u, s_tag),
               "QueryScanColumnStats(tag) hit DuckDB BaseStatistics");
    con.Commit();

    CHECK_TRUE(s_id.has_stats && s_id.has_min_max, "id has numeric min/max");
    CHECK_TRUE(s_id.min_i64 == 1 && s_id.max_i64 == 500, "id min==1 max==500");
    CHECK_TRUE(!s_id.can_have_null && s_id.null_ratio == 0.0, "id has no nulls");
    CHECK_TRUE(s_id.distinct_count > 0ULL && s_id.distinct_count <= 500ULL, "id NDV in (0, 500]");

    CHECK_TRUE(s_val.has_stats && s_val.has_min_max, "val has numeric min/max");
    CHECK_TRUE(s_val.min_i64 == -199 && s_val.max_i64 == 299, "val min==-199 max==299");
    CHECK_TRUE(s_val.can_have_null && s_val.can_have_no_null, "val has both nulls and non-nulls");

    CHECK_TRUE(s_tag.has_stats && s_tag.has_max_str_len, "tag has max_str_len");
    CHECK_TRUE(s_tag.max_str_len == 24u, "tag max_str_len == 24");
    CHECK_TRUE(s_tag.avg_str_len == 12u, "tag avg_str_len == Clamp(24/2, 4, 64) == 12");

    // O(1) fallback defaults when scan has no bind_data.
    vector<LogicalType> syn_types;
    syn_types.push_back(LogicalType::INTEGER);
    syn_types.push_back(LogicalType::VARCHAR);
    shared_ptr<ExecNode> syn_scan = MakeSyntheticScan(99, 2000ULL, syn_types);
    ColumnStatSummary fallback_s;
    CHECK_TRUE(!provider.QueryScanColumnStats(nullptr, *syn_scan, 1u, fallback_s),
               "synthetic scan without bind_data falls back cleanly");
    CHECK_TRUE(!fallback_s.has_stats, "fallback has_stats == false");
    CHECK_TRUE(std::fabs(fallback_s.null_ratio - 0.05) < 1e-9, "fallback null_ratio == 0.05");
    CHECK_TRUE(fallback_s.avg_str_len == 16u && fallback_s.max_str_len == 64u,
               "fallback string lengths == (16, 64)");
    CHECK_TRUE(fallback_s.distinct_count == 200ULL, "fallback NDV == 2000/10 == 200");

    // Verify gpu_cost_profile.hpp pure C++11 helpers.
    GpuHardwareCostProfile hw;
    hw.total_vram_bytes = 10ULL << 30; // 10 GiB
    hw.sm_count = 64u;
    hw.est_hbm_bw_gbps = 800.0;
    CHECK_TRUE(EffectiveQueryVramBudgetBytes(hw, 0ULL) == (8ULL << 30),
               "EffectiveQueryVramBudgetBytes defaults to 80% VRAM");
    CHECK_TRUE(EffectiveQueryVramBudgetBytes(hw, 3ULL << 30) == (3ULL << 30),
               "EffectiveQueryVramBudgetBytes honors arbitrator budget");

    const double aot_small =
        EstimateExprTierCostUs(hw, ExprExecTier::AotCompiled, 10000ULL, 8u, true);
    const double vm_small =
        EstimateExprTierCostUs(hw, ExprExecTier::E3BytecodeVM, 10000ULL, 8u, true);
    const double jit_cold_small =
        EstimateExprTierCostUs(hw, ExprExecTier::E5WholeStageJit, 10000ULL, 8u, false);
    const double jit_hot_large =
        EstimateExprTierCostUs(hw, ExprExecTier::E5WholeStageJit, 20000000ULL, 16u, true);
    const double vm_large =
        EstimateExprTierCostUs(hw, ExprExecTier::E3BytecodeVM, 20000000ULL, 16u, true);
    CHECK_TRUE(aot_small < vm_small && vm_small < jit_cold_small,
               "small rows: AOT < VM < cold E5 JIT");
    CHECK_TRUE(jit_hot_large < vm_large, "large rows cached E5 JIT beats E3 VM");

    // P2-4: NaN / +Inf factor safety in ScaleBytesU64
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    CHECK_TRUE(cost_detail::ScaleBytesU64(4096ULL, qnan) == 0ULL,
               "ScaleBytesU64(NaN) safely returns 0");
    CHECK_TRUE(cost_detail::ScaleBytesU64(4096ULL, pinf) == 0ULL,
               "ScaleBytesU64(+Inf) safely returns 0");

    // P1-2: INT64_MIN..INT64_MAX span in DuckDB BaseStatistics has no signed overflow UB
    CHECK_TRUE(!con.Query("CREATE TABLE extrem_t(x BIGINT NOT NULL)")->HasError(),
               "create extrem_t");
    CHECK_TRUE(!con.Query(
                       "INSERT INTO extrem_t VALUES (-9223372036854775807 - 1), (9223372036854775807)")
                    ->HasError(),
               "insert INT64_MIN and INT64_MAX");
    shared_ptr<ExecNode> ext_root = LowerSqlToExecTree(con, "SELECT x FROM extrem_t");
    CHECK_TRUE(ext_root != nullptr, "lower extrem_t");
    if (ext_root) {
        const ExecNode *ext_scan = FindFirstNodeOfKind(*ext_root, ExecNodeKind::SEQ_SCAN);
        CHECK_TRUE(ext_scan != nullptr, "found extrem_t SEQ_SCAN");
        if (ext_scan) {
            ColumnStatSummary s_ext;
            con.BeginTransaction();
            CHECK_TRUE(provider.QueryScanColumnStats(con.context.get(), *ext_scan, 0u, s_ext),
                       "QueryScanColumnStats on INT64_MIN..INT64_MAX succeeds");
            con.Commit();
            CHECK_TRUE(s_ext.has_min_max && s_ext.distinct_count <= 2ULL,
                       "INT64_MIN..INT64_MAX span saturates cleanly without UB");
        }
    }
}

// ============================================================================
// Test 2: O(N) Bottom-Up PropagatePlanStats Across All Operator Kinds
// ============================================================================

void TestPropagatePlanStatsAllOperators() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);

    CHECK_TRUE(!con.Query(
                       "CREATE TABLE fact_t(k INT NOT NULL, grp INT NOT NULL, x INT, s VARCHAR)")
                    ->HasError(),
               "create fact_t");
    CHECK_TRUE(!con.Query(
                       "INSERT INTO fact_t "
                       "SELECT i::INT, (i % 100)::INT, "
                       "       CASE WHEN i % 5 = 0 THEN NULL ELSE i::INT END, "
                       "       'val_' || (i % 50)::VARCHAR "
                       "FROM range(0, 10000) t(i)")
                    ->HasError(),
               "insert 10000 rows into fact_t");

    ColumnStatsProvider provider;
    RuntimeStatsCache empty_rt;

    // 2a. Scan -> Filter (range + equality + BETWEEN + IS NULL + IN + LIKE + AND/OR)
    {
        shared_ptr<ExecNode> scan = LowerSqlToExecTree(con, "SELECT k, grp, x, s FROM fact_t");
        CHECK_TRUE(scan != nullptr, "lower fact_t scan");
        if (!scan) return;

        con.BeginTransaction();
        PropagatePlanStats(con.context.get(), *scan, provider, empty_rt);
        con.Commit();
        CHECK_TRUE(scan->est_stats.populated && scan->est_stats.est_rows == 10000ULL,
                   "base scan est_rows == 10000");

        auto make_filter = [&](unique_ptr<Expression> pred) -> shared_ptr<ExecNode> {
            shared_ptr<ExecNode> f = make_shared_ptr<ExecNode>();
            f->kind = ExecNodeKind::FILTER;
            f->original_type = LogicalOperatorType::LOGICAL_FILTER;
            f->output_bindings = scan->output_bindings;
            f->output_types = scan->output_types;
            f->children.push_back(scan);
            f->expressions.push_back(std::move(pred));
            con.BeginTransaction();
            PropagatePlanStats(con.context.get(), *f, provider, empty_rt);
            con.Commit();
            return f;
        };

        // Equality: grp = 7 (NDV ~ 100 -> ~100 rows)
        auto eq_f = make_filter(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_EQUAL,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[1]),
            make_uniq<BoundConstantExpression>(Value::INTEGER(7))));
        CHECK_TRUE(eq_f->est_stats.est_rows >= 50ULL && eq_f->est_stats.est_rows <= 250ULL,
                   "equality filter est_rows ~ 100");
        CHECK_TRUE(eq_f->est_stats.col_stats[0].distinct_count <= eq_f->est_stats.est_rows,
                   "Yao NDV scaled <= est_rows");

        // Linear range: k < 2500 on [0, 9999] -> ~2500 rows
        auto rng_f = make_filter(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_LESSTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]),
            make_uniq<BoundConstantExpression>(Value::INTEGER(2500))));
        CHECK_TRUE(rng_f->est_stats.est_rows >= 2300ULL && rng_f->est_stats.est_rows <= 2700ULL,
                   "range filter k < 2500 est_rows ~ 2500");

        // BETWEEN: k BETWEEN 2000 AND 3999 -> ~2000 rows
        auto btw_f = make_filter(make_uniq<BoundBetweenExpression>(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]),
            make_uniq<BoundConstantExpression>(Value::INTEGER(2000)),
            make_uniq<BoundConstantExpression>(Value::INTEGER(3999)),
            true, true));
        CHECK_TRUE(btw_f->est_stats.est_rows >= 1800ULL && btw_f->est_stats.est_rows <= 2200ULL,
                   "BETWEEN filter est_rows ~ 2000");

        // IS NULL on x (nullable)
        auto isnull_op = make_uniq<BoundOperatorExpression>(
            ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
        isnull_op->children.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[2]));
        auto isnull_f = make_filter(std::move(isnull_op));
        CHECK_TRUE(isnull_f->est_stats.est_rows > 0ULL && isnull_f->est_stats.est_rows < 2000ULL,
                   "IS NULL filter est_rows selective");

        // IN list (5 items on grp NDV~100 -> ~500 rows)
        auto in_op = make_uniq<BoundOperatorExpression>(
            ExpressionType::COMPARE_IN, LogicalType::BOOLEAN);
        in_op->children.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[1]));
        for (int v = 0; v < 5; ++v) {
            in_op->children.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(v)));
        }
        auto in_f = make_filter(std::move(in_op));
        CHECK_TRUE(in_f->est_stats.est_rows >= 200ULL && in_f->est_stats.est_rows <= 1000ULL,
                   "IN filter est_rows ~ 500");

        // LIKE predicate (via CanonicalFuncName)
        vector<unique_ptr<Expression>> like_args;
        like_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, scan->output_bindings[3]));
        like_args.push_back(make_uniq<BoundConstantExpression>(Value("val_1%")));
        auto like_f = make_filter(MakeFuncExpr("~~", LogicalType::BOOLEAN, std::move(like_args)));
        CHECK_TRUE(like_f->est_stats.est_rows == 1000ULL, "LIKE filter est_rows == 1000 (10%)");

        // AND / OR conjunction
        auto conj_or = make_uniq<BoundConjunctionExpression>(
            ExpressionType::CONJUNCTION_OR,
            make_uniq<BoundComparisonExpression>(
                ExpressionType::COMPARE_LESSTHAN,
                make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]),
                make_uniq<BoundConstantExpression>(Value::INTEGER(1000))),
            make_uniq<BoundComparisonExpression>(
                ExpressionType::COMPARE_GREATERTHAN,
                make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]),
                make_uniq<BoundConstantExpression>(Value::INTEGER(9000))));
        auto or_f = make_filter(std::move(conj_or));
        CHECK_TRUE(or_f->est_stats.est_rows >= 1700ULL && or_f->est_stats.est_rows <= 2100ULL,
                   "OR filter combines disjoint ranges ~ 1900 rows");

        // Projection passthrough + constant
        shared_ptr<ExecNode> proj = make_shared_ptr<ExecNode>();
        proj->kind = ExecNodeKind::PROJECTION;
        proj->original_type = LogicalOperatorType::LOGICAL_PROJECTION;
        proj->table_index = 50;
        proj->output_bindings.push_back(ColumnBinding(50, 0));
        proj->output_bindings.push_back(ColumnBinding(50, 1));
        proj->output_types.push_back(LogicalType::INTEGER);
        proj->output_types.push_back(LogicalType::INTEGER);
        proj->expressions.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[1]));
        proj->expressions.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(42)));
        proj->children.push_back(scan);
        con.BeginTransaction();
        PropagatePlanStats(con.context.get(), *proj, provider, empty_rt);
        con.Commit();
        CHECK_TRUE(proj->est_stats.est_rows == 10000ULL, "projection preserves est_rows");
        CHECK_TRUE(proj->est_stats.col_stats[1].distinct_count == 1ULL,
                   "constant projected column has NDV == 1");
    }

    // 2b. Joins (INNER, LEFT, SEMI, ANTI, CROSS_PRODUCT)
    {
        vector<LogicalType> jtypes;
        jtypes.push_back(LogicalType::INTEGER);
        shared_ptr<ExecNode> lhs = MakeSyntheticScan(10, 10000ULL, jtypes);
        shared_ptr<ExecNode> rhs = MakeSyntheticScan(11, 500ULL, jtypes);

        auto run_join = [&](ExecNodeKind kind, JoinType jt) -> uint64_t {
            shared_ptr<ExecNode> j = make_shared_ptr<ExecNode>();
            j->kind = kind;
            j->original_type = (kind == ExecNodeKind::CROSS_PRODUCT)
                                   ? LogicalOperatorType::LOGICAL_CROSS_PRODUCT
                                   : LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
            j->join_type = jt;
            j->children.push_back(lhs);
            j->children.push_back(rhs);
            j->output_bindings.push_back(lhs->output_bindings[0]);
            j->output_types.push_back(LogicalType::INTEGER);
            if (jt != JoinType::SEMI && jt != JoinType::ANTI) {
                j->output_bindings.push_back(rhs->output_bindings[0]);
                j->output_types.push_back(LogicalType::INTEGER);
            }
            if (kind == ExecNodeKind::COMPARISON_JOIN) {
                ExecJoinCondSpec jc;
                jc.comparison = ExpressionType::COMPARE_EQUAL;
                jc.left = make_uniq<BoundColumnRefExpression>(
                    LogicalType::INTEGER, lhs->output_bindings[0]);
                jc.right = make_uniq<BoundColumnRefExpression>(
                    LogicalType::INTEGER, rhs->output_bindings[0]);
                j->join_conditions.push_back(std::move(jc));
            }
            PropagatePlanStats(nullptr, *j, provider, empty_rt);
            return j->est_stats.est_rows;
        };

        const uint64_t r_inner = run_join(ExecNodeKind::COMPARISON_JOIN, JoinType::INNER);
        const uint64_t r_left = run_join(ExecNodeKind::COMPARISON_JOIN, JoinType::LEFT);
        const uint64_t r_semi = run_join(ExecNodeKind::COMPARISON_JOIN, JoinType::SEMI);
        const uint64_t r_anti = run_join(ExecNodeKind::COMPARISON_JOIN, JoinType::ANTI);
        const uint64_t r_cross = run_join(ExecNodeKind::CROSS_PRODUCT, JoinType::INNER);

        CHECK_TRUE(r_inner == 5000ULL, "INNER join est_rows == 10000*500/1000 == 5000");
        CHECK_TRUE(r_left == 10000ULL, "LEFT join est_rows >= lhs (10000)");
        CHECK_TRUE(r_semi > 0ULL && r_semi < 10000ULL, "SEMI join selective vs lhs");
        CHECK_TRUE(r_anti == 10000ULL - r_semi, "ANTI join complements SEMI join");
        CHECK_TRUE(r_cross == 5000000ULL, "CROSS_PRODUCT est_rows == 10000 * 500");
    }

    // 2c. Aggregate (ungrouped, grouped, grouping_sets), Distinct, Limit/TopN, SetOp, Window
    {
        vector<LogicalType> stypes;
        stypes.push_back(LogicalType::INTEGER);
        stypes.push_back(LogicalType::INTEGER);
        shared_ptr<ExecNode> scan = MakeSyntheticScan(20, 4000ULL, stypes);

        // Ungrouped aggregate -> 1 row
        shared_ptr<ExecNode> uagg = make_shared_ptr<ExecNode>();
        uagg->kind = ExecNodeKind::AGGREGATE;
        uagg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        uagg->children.push_back(scan);
        uagg->output_bindings.push_back(ColumnBinding(21, 0));
        uagg->output_types.push_back(LogicalType::BIGINT);
        uagg->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        PropagatePlanStats(nullptr, *uagg, provider, empty_rt);
        CHECK_TRUE(uagg->est_stats.est_rows == 1ULL, "ungrouped AGGREGATE est_rows == 1");

        // Grouped aggregate (default NDV = 400)
        shared_ptr<ExecNode> gagg = make_shared_ptr<ExecNode>();
        gagg->kind = ExecNodeKind::AGGREGATE;
        gagg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        gagg->children.push_back(scan);
        gagg->output_bindings.push_back(ColumnBinding(22, 0));
        gagg->output_bindings.push_back(ColumnBinding(23, 0));
        gagg->output_types.push_back(LogicalType::INTEGER);
        gagg->output_types.push_back(LogicalType::BIGINT);
        gagg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]));
        gagg->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        PropagatePlanStats(nullptr, *gagg, provider, empty_rt);
        CHECK_TRUE(gagg->est_stats.est_rows == 400ULL && gagg->est_stats.est_ndv == 400ULL,
                   "grouped AGGREGATE est_rows == 400");

        // Grouping sets ({0}, {1}, {}) -> 400 + 400 + 1 == 801
        shared_ptr<ExecNode> gsagg = make_shared_ptr<ExecNode>();
        gsagg->kind = ExecNodeKind::AGGREGATE;
        gsagg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        gsagg->has_grouping_sets = true;
        gsagg->children.push_back(scan);
        gsagg->output_bindings.push_back(ColumnBinding(24, 0));
        gsagg->output_bindings.push_back(ColumnBinding(24, 1));
        gsagg->output_bindings.push_back(ColumnBinding(25, 0));
        gsagg->output_types.push_back(LogicalType::INTEGER);
        gsagg->output_types.push_back(LogicalType::INTEGER);
        gsagg->output_types.push_back(LogicalType::BIGINT);
        gsagg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]));
        gsagg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[1]));
        gsagg->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        GroupingSet s0;
        s0.insert(0);
        GroupingSet s1;
        s1.insert(1);
        GroupingSet sempty;
        gsagg->grouping_sets.push_back(s0);
        gsagg->grouping_sets.push_back(s1);
        gsagg->grouping_sets.push_back(sempty);
        PropagatePlanStats(nullptr, *gsagg, provider, empty_rt);
        CHECK_TRUE(gsagg->est_stats.est_rows == 801ULL,
                   "grouping_sets AGGREGATE sums sets (400+400+1 == 801)");

        // Distinct
        shared_ptr<ExecNode> dist = make_shared_ptr<ExecNode>();
        dist->kind = ExecNodeKind::DISTINCT;
        dist->original_type = LogicalOperatorType::LOGICAL_DISTINCT;
        dist->children.push_back(scan);
        dist->output_bindings = scan->output_bindings;
        dist->output_types = scan->output_types;
        dist->expressions.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]));
        PropagatePlanStats(nullptr, *dist, provider, empty_rt);
        CHECK_TRUE(dist->est_stats.est_rows == 400ULL, "DISTINCT est_rows == 400");

        // TopN (limit 25, offset 5)
        shared_ptr<ExecNode> topn = make_shared_ptr<ExecNode>();
        topn->kind = ExecNodeKind::TOP_N;
        topn->original_type = LogicalOperatorType::LOGICAL_TOP_N;
        topn->children.push_back(scan);
        topn->output_bindings = scan->output_bindings;
        topn->output_types = scan->output_types;
        topn->has_limit = true;
        topn->limit_val = 25;
        topn->has_offset = true;
        topn->offset_val = 5;
        PropagatePlanStats(nullptr, *topn, provider, empty_rt);
        CHECK_TRUE(topn->est_stats.est_rows == 25ULL, "TOP_N est_rows == 25");

        // SetOp (UNION ALL vs UNION vs INTERSECT vs EXCEPT)
        shared_ptr<ExecNode> scan2 = MakeSyntheticScan(29, 1000ULL, stypes);
        auto run_setop = [&](LogicalOperatorType lt, bool all) -> uint64_t {
            shared_ptr<ExecNode> so = make_shared_ptr<ExecNode>();
            so->kind = ExecNodeKind::SET_OP;
            so->original_type = lt;
            so->setop_all = all;
            so->children.push_back(scan);
            so->children.push_back(scan2);
            so->output_bindings = scan->output_bindings;
            so->output_types = scan->output_types;
            PropagatePlanStats(nullptr, *so, provider, empty_rt);
            return so->est_stats.est_rows;
        };
        CHECK_TRUE(run_setop(LogicalOperatorType::LOGICAL_UNION, true) == 5000ULL,
                   "UNION ALL == 4000 + 1000");
        CHECK_TRUE(run_setop(LogicalOperatorType::LOGICAL_UNION, false) == 4000ULL,
                   "UNION deduplicates <= 5000, >= max(4000, 1000)");
        CHECK_TRUE(run_setop(LogicalOperatorType::LOGICAL_INTERSECT, false) == 500ULL,
                   "INTERSECT <= min(4000, 1000)");
        CHECK_TRUE(run_setop(LogicalOperatorType::LOGICAL_EXCEPT, false) == 3500ULL,
                   "EXCEPT subtracts estimated overlap");

        // Window (with qualify_topk)
        shared_ptr<ExecNode> win = make_shared_ptr<ExecNode>();
        win->kind = ExecNodeKind::WINDOW;
        win->original_type = LogicalOperatorType::LOGICAL_WINDOW;
        win->children.push_back(scan);
        win->output_bindings = scan->output_bindings;
        win->output_bindings.push_back(ColumnBinding(30, 0));
        win->output_types = scan->output_types;
        win->output_types.push_back(LogicalType::BIGINT);
        auto wexpr = make_uniq<BoundWindowExpression>(
            ExpressionType::WINDOW_ROW_NUMBER, LogicalType::BIGINT, nullptr, nullptr);
        wexpr->partitions.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]));
        win->expressions.push_back(std::move(wexpr));
        win->has_qualify_topk = true;
        win->qualify_window_expr_idx = 0u;
        win->qualify_k = 2;
        PropagatePlanStats(nullptr, *win, provider, empty_rt);
        CHECK_TRUE(win->est_stats.est_rows == 800ULL,
                   "WINDOW qualify_topk est_rows == 400 partitions * k=2 == 800");
    }

    // 2d. P1-3: Projected scan with pushed-down table_filter on pruned column
    //     (`SELECT SUM(b) FROM proj_filter_tbl WHERE a = 5` -> projection_ids prunes `a`,
    //      table_filters filters on `a` (NDV=100), NOT `b` (constant, NDV=1)!)
    {
        CHECK_TRUE(!con.Query("CREATE TABLE proj_filter_tbl(a INT NOT NULL, b INT NOT NULL)")
                        ->HasError(),
                   "create proj_filter_tbl");
        CHECK_TRUE(!con.Query(
                           "INSERT INTO proj_filter_tbl "
                           "SELECT (i % 100)::INT, 1::INT FROM range(0, 2000) t(i)")
                        ->HasError(),
                   "insert 2000 rows into proj_filter_tbl");
        shared_ptr<ExecNode> pf_root =
            LowerSqlToExecTree(con, "SELECT SUM(b) FROM proj_filter_tbl WHERE a = 5");
        CHECK_TRUE(pf_root != nullptr, "lower SELECT SUM(b) FROM proj_filter_tbl WHERE a = 5");
        if (pf_root) {
            con.BeginTransaction();
            PropagatePlanStats(con.context.get(), *pf_root, provider, empty_rt);
            con.Commit();
            const ExecNode *pf_scan = FindFirstNodeOfKind(*pf_root, ExecNodeKind::SEQ_SCAN);
            CHECK_TRUE(pf_scan != nullptr, "found proj_filter_tbl SEQ_SCAN");
            if (pf_scan) {
                // With a's NDV ~ 100 on 2000 rows, a = 5 yields ~20 rows (strictly <= 80).
                // Indexing b's stats (NDV=1) would have erroneously estimated 2000 rows!
                CHECK_TRUE(pf_scan->est_stats.est_rows >= 5ULL &&
                               pf_scan->est_stats.est_rows <= 80ULL,
                           "P1-3: pruned table_filter on col `a` uses `a` stats (~20 rows, not `b` NDV=1)");
            }
        }
    }

    // 2e. P1-4: ComputeNodeStageFingerprint distinguishes filter constants, table_filters,
    //     and different projected/grouped columns of the same LogicalType.
    {
        CHECK_TRUE(!con.Query("CREATE TABLE fp_t(a INT NOT NULL, b INT NOT NULL)")->HasError(),
                   "create fp_t");
        CHECK_TRUE(!con.Query("INSERT INTO fp_t SELECT i::INT, (i * 2)::INT FROM range(0, 200) t(i)")
                        ->HasError(),
                   "insert fp_t");
        auto fp_of = [&](const std::string &sql) -> uint64_t {
            shared_ptr<ExecNode> r = LowerSqlToExecTree(con, sql);
            CHECK_TRUE(r != nullptr, "lower fp sql: " + sql);
            if (!r) return 0ULL;
            con.BeginTransaction();
            PropagatePlanStats(con.context.get(), *r, provider, empty_rt);
            con.Commit();
            return r->est_stats.stage_fingerprint;
        };
        const uint64_t fp_eq1 = fp_of("SELECT a FROM fp_t WHERE a = 1");
        const uint64_t fp_eq2 = fp_of("SELECT a FROM fp_t WHERE a = 2");
        const uint64_t fp_unfilt = fp_of("SELECT a FROM fp_t");
        const uint64_t fp_proj_b = fp_of("SELECT b FROM fp_t");
        const uint64_t fp_grp_a = fp_of("SELECT a, COUNT(*) FROM fp_t GROUP BY a");
        const uint64_t fp_grp_b = fp_of("SELECT b, COUNT(*) FROM fp_t GROUP BY b");
        CHECK_TRUE(fp_eq1 != 0ULL && fp_eq2 != 0ULL && fp_eq1 != fp_eq2,
                   "P1-4: different filter constants (a=1 vs a=2) have distinct stage_fingerprints");
        CHECK_TRUE(fp_eq1 != fp_unfilt,
                   "P1-4: filtered vs unfiltered table_filters have distinct stage_fingerprints");
        CHECK_TRUE(fp_unfilt != fp_proj_b,
                   "P1-4: different projected same-typed columns (a vs b) have distinct stage_fingerprints");
        CHECK_TRUE(fp_grp_a != fp_grp_b,
                   "P1-4: different grouped same-typed columns (GROUP BY a vs b) have distinct stage_fingerprints");
    }

    // 2f. P1-2: NaN / Inf filter constant comparison does not trigger UB
    {
        vector<LogicalType> dtypes;
        dtypes.push_back(LogicalType::DOUBLE);
        std::vector<ColumnStatSummary> dstats(1u);
        dstats[0].has_stats = true;
        dstats[0].has_min_max = true;
        dstats[0].is_floating_min_max = true;
        dstats[0].min_f64 = 0.0;
        dstats[0].max_f64 = 100.0;
        dstats[0].distinct_count = 100ULL;
        shared_ptr<ExecNode> dscan = MakeSyntheticScan(35, 1000ULL, dtypes, &dstats);
        shared_ptr<ExecNode> nan_filt = make_shared_ptr<ExecNode>();
        nan_filt->kind = ExecNodeKind::FILTER;
        nan_filt->original_type = LogicalOperatorType::LOGICAL_FILTER;
        nan_filt->children.push_back(dscan);
        nan_filt->output_bindings = dscan->output_bindings;
        nan_filt->output_types = dscan->output_types;
        nan_filt->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_LESSTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::DOUBLE, dscan->output_bindings[0]),
            make_uniq<BoundConstantExpression>(
                Value::DOUBLE(std::numeric_limits<double>::quiet_NaN()))));
        PropagatePlanStats(nullptr, *nan_filt, provider, empty_rt);
        CHECK_TRUE(nan_filt->est_stats.populated && nan_filt->est_stats.est_rows <= 1000ULL,
                   "P1-2: NaN constant comparison propagates cleanly without UB");
    }
}

// ============================================================================
// Test 3: RuntimeStatsCache Bounded LRU, Epoch Invalidation, & AQE Override
// ============================================================================

void TestRuntimeStatsCacheAndAqeOverride() {
    RuntimeStatsCache cache(4u);
    CHECK_TRUE(cache.MaxEntries() == 4u && cache.Size() == 0u, "initial cache empty with cap 4");

    IRuntimeStatsSink &sink = cache;
    for (uint64_t i = 1ULL; i <= 5ULL; ++i) {
        ObservedBreakerStats obs;
        obs.actual_rows = i * 100ULL;
        obs.actual_ndv = i * 50ULL;
        sink.RecordObservedBreakerStats(BreakerStatsKey(0x100ULL, 1ULL, i), obs);
    }
    CHECK_TRUE(cache.Size() == 4u, "LRU cache bounded at 4 entries after 5 inserts");

    ObservedBreakerStats out;
    CHECK_TRUE(!cache.Lookup(BreakerStatsKey(0x100ULL, 1ULL, 1ULL), out),
               "oldest key (fp=1) evicted by LRU");
    CHECK_TRUE(cache.Lookup(BreakerStatsKey(0x100ULL, 1ULL, 2ULL), out) &&
                   out.actual_rows == 200ULL,
               "touching fp=2 promotes it in LRU");

    // Inserting fp=6 should evict fp=3 (now LRU tail), keeping touched fp=2!
    ObservedBreakerStats obs6;
    obs6.actual_rows = 600ULL;
    sink.RecordObservedBreakerStats(BreakerStatsKey(0x100ULL, 1ULL, 6ULL), obs6);
    CHECK_TRUE(cache.Lookup(BreakerStatsKey(0x100ULL, 1ULL, 2ULL), out),
               "touched fp=2 survived eviction");
    CHECK_TRUE(!cache.Lookup(BreakerStatsKey(0x100ULL, 1ULL, 3ULL), out),
               "untouched fp=3 evicted");

    // InvalidateTable removes only matching table_hash entries.
    ObservedBreakerStats other_tbl;
    other_tbl.actual_rows = 999ULL;
    sink.RecordObservedBreakerStats(BreakerStatsKey(0x200ULL, 1ULL, 99ULL), other_tbl);
    const size_t removed = cache.InvalidateTable(0x100ULL);
    CHECK_TRUE(removed == 3u && cache.Size() == 1u, "InvalidateTable(0x100) leaves 0x200 intact");
    CHECK_TRUE(cache.Lookup(BreakerStatsKey(0x200ULL, 1ULL, 99ULL), out) &&
                   out.actual_rows == 999ULL,
               "unrelated table entry preserved");

    // PropagatePlanStats prefers fresh observed AQE actuals & invalidates on epoch bump.
    cache.Clear();
    vector<LogicalType> stypes;
    stypes.push_back(LogicalType::INTEGER);
    shared_ptr<ExecNode> scan = MakeSyntheticScan(40, 10000ULL, stypes);
    scan->est_stats.source_table_hash = 0xCAFEULL;
    scan->est_stats.source_committed_epoch = 1ULL;

    shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
    agg->kind = ExecNodeKind::AGGREGATE;
    agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    agg->children.push_back(scan);
    agg->output_bindings.push_back(ColumnBinding(41, 0));
    agg->output_bindings.push_back(ColumnBinding(42, 0));
    agg->output_types.push_back(LogicalType::INTEGER);
    agg->output_types.push_back(LogicalType::BIGINT);
    agg->groups.push_back(
        make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]));
    agg->expressions.push_back(
        MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));

    ColumnStatsProvider provider;
    PropagatePlanStats(nullptr, *agg, provider, cache);
    CHECK_TRUE(!agg->est_stats.from_runtime_aqe && agg->est_stats.est_rows == 1000ULL,
               "initial static grouped agg est_rows == 1000");

    const uint64_t fp = agg->est_stats.stage_fingerprint;
    CHECK_TRUE(fp != 0ULL, "stage_fingerprint non-zero");

    ObservedBreakerStats fresh;
    fresh.actual_rows = 777ULL;
    fresh.actual_ndv = 777ULL;
    fresh.actual_vram_bytes = 123456ULL;
    cache.RecordObservedBreakerStats(BreakerStatsKey(0xCAFEULL, 1ULL, fp), fresh);

    PropagatePlanStats(nullptr, *agg, provider, cache);
    CHECK_TRUE(agg->est_stats.from_runtime_aqe, "breaker hit RuntimeStatsCache");
    CHECK_TRUE(agg->est_stats.est_rows == 777ULL && agg->est_stats.est_ndv == 777ULL,
               "breaker est_rows & est_ndv overridden by observed AQE actuals");
    CHECK_TRUE(agg->est_stats.est_vram_bytes == 123456ULL,
               "breaker VRAM overridden by observed AQE actuals");

    // Advance committed_epoch -> automatic invalidation!
    scan->est_stats.source_committed_epoch = 2ULL;
    PropagatePlanStats(nullptr, *agg, provider, cache);
    CHECK_TRUE(!agg->est_stats.from_runtime_aqe && agg->est_stats.est_rows == 1000ULL,
               "incremented committed_epoch invalidates stale AQE stats");
}

// ============================================================================
// Test 4: PhysicalPassManager (4 Rules, Disable List, Tier1Base Gate, Telemetry)
// ============================================================================

void TestPhysicalPassManagerAndFourRules() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);

    GpuHardwareCostProfile hw;
    hw.total_vram_bytes = 16ULL << 30;
    hw.sm_count = 64u;
    hw.est_hbm_bw_gbps = 900.0;

    const PhysicalPassManager pm = PhysicalPassManager::CreateDefault();
    CHECK_TRUE(pm.RuleCount() == 4u, "default PhysicalPassManager registers 4 rules");

    // 4a. DagCteAndRollupShare on lowered self-join of identical grouped aggregates
    CHECK_TRUE(!con.Query("CREATE TABLE dag_t(k INT, v BIGINT)")->HasError(), "create dag_t");
    CHECK_TRUE(!con.Query(
                       "INSERT INTO dag_t SELECT (i % 32)::INT, i::BIGINT FROM range(0, 1000) t(i)")
                    ->HasError(),
               "insert dag_t");
    {
        shared_ptr<ExecNode> dag_root = LowerSqlToExecTree(
            con,
            "SELECT a.k, a.s, b.s AS s2 "
            "FROM (SELECT k, SUM(v) AS s FROM dag_t GROUP BY k) a "
            "JOIN (SELECT k, SUM(v) AS s FROM dag_t GROUP BY k) b ON a.k = b.k");
        CHECK_TRUE(dag_root != nullptr, "lower DAG CTE self-join");
        if (dag_root) {
            DagCtePlanSummary summary;
            PhysicalOptContext ctx(hw);
            ctx.verify_plan_invariants = true;
            ctx.dag_summary_out = &summary;
            PlanningTelemetry telemetry;
            CHECK_TRUE(pm.Run(*dag_root, ctx, &telemetry), "DagCteAndRollupShare fired");
            CHECK_TRUE(ContainsRule(ctx.fired_rules, "DagCteAndRollupShare"),
                       "fired_rules contains DagCteAndRollupShare");
            CHECK_TRUE(summary.shared_groups >= 1u && !summary.bindings.empty(),
                       "dag_summary populated with shared CTE group");
            CHECK_TRUE(ctx.planning_us >= 1ULL && telemetry.planning_us >= 1ULL,
                       "planning_us recorded in ctx and telemetry");
        }
    }

    // 4b. P1-1: Sound FunctionalDependencyStrip (rejects approximate NDV / nullable / DOUBLE /
    //     NOCASE VARCHAR / error(); strips sound deterministic derivations f(discrete/binary key))
    {
        // Case 1: Near-unique NDV (995/1000 = 0.995) and nullable distinct=1000 MUST NOT strip!
        vector<LogicalType> fd_types;
        fd_types.push_back(LogicalType::BIGINT);
        fd_types.push_back(LogicalType::INTEGER);
        std::vector<ColumnStatSummary> near_uniq_stats(2u);
        near_uniq_stats[0].has_stats = true;
        near_uniq_stats[0].has_distinct_count = true;
        near_uniq_stats[0].distinct_count = 995ULL; // 0.995 * est_rows
        near_uniq_stats[0].null_ratio = 0.0;
        near_uniq_stats[0].can_have_null = false;
        near_uniq_stats[1].has_stats = true;
        near_uniq_stats[1].has_distinct_count = true;
        near_uniq_stats[1].distinct_count = 10ULL;

        shared_ptr<ExecNode> scan_nu = MakeSyntheticScan(60, 1000ULL, fd_types, &near_uniq_stats);
        shared_ptr<ExecNode> agg_nu = make_shared_ptr<ExecNode>();
        agg_nu->kind = ExecNodeKind::AGGREGATE;
        agg_nu->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg_nu->children.push_back(scan_nu);
        agg_nu->output_bindings.push_back(ColumnBinding(61, 0));
        agg_nu->output_bindings.push_back(ColumnBinding(61, 1));
        agg_nu->output_bindings.push_back(ColumnBinding(62, 0));
        agg_nu->output_types.push_back(LogicalType::BIGINT);
        agg_nu->output_types.push_back(LogicalType::INTEGER);
        agg_nu->output_types.push_back(LogicalType::BIGINT);
        agg_nu->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, scan_nu->output_bindings[0]));
        agg_nu->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan_nu->output_bindings[1]));
        agg_nu->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));

        PhysicalOptContext ctx_nu(hw);
        ctx_nu.verify_plan_invariants = true;
        pm.Run(*agg_nu, ctx_nu);
        CHECK_TRUE(!ContainsRule(ctx_nu.fired_rules, "FunctionalDependencyStrip") &&
                       agg_nu->phys_plan.fd_stripped_group_indices.empty(),
                   "P1-1: near-unique ndv=0.995*rows MUST NOT strip unrelated group key");

        // Nullable key with distinct == est_rows MUST NOT strip either!
        near_uniq_stats[0].distinct_count = 1000ULL;
        near_uniq_stats[0].can_have_null = true;
        near_uniq_stats[0].null_ratio = 0.01;
        scan_nu->est_stats.col_stats = near_uniq_stats;
        PhysicalOptContext ctx_null(hw);
        ctx_null.verify_plan_invariants = true;
        pm.Run(*agg_nu, ctx_null);
        CHECK_TRUE(!ContainsRule(ctx_null.fired_rules, "FunctionalDependencyStrip") &&
                       agg_nu->phys_plan.fd_stripped_group_indices.empty(),
                   "P1-1: nullable key MUST NOT strip unrelated group key");

        // Case 2: DOUBLE base key (`GROUP BY d, d + 1.0`) MUST NOT strip (-0.0/+0.0 divergence)!
        vector<LogicalType> dbl_types;
        dbl_types.push_back(LogicalType::DOUBLE);
        shared_ptr<ExecNode> scan_d = MakeSyntheticScan(66, 1000ULL, dbl_types);
        shared_ptr<ExecNode> agg_d = make_shared_ptr<ExecNode>();
        agg_d->kind = ExecNodeKind::AGGREGATE;
        agg_d->children.push_back(scan_d);
        agg_d->output_bindings.push_back(ColumnBinding(67, 0));
        agg_d->output_bindings.push_back(ColumnBinding(67, 1));
        agg_d->output_bindings.push_back(ColumnBinding(68, 0));
        agg_d->output_types.push_back(LogicalType::DOUBLE);
        agg_d->output_types.push_back(LogicalType::DOUBLE);
        agg_d->output_types.push_back(LogicalType::BIGINT);
        agg_d->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::DOUBLE, scan_d->output_bindings[0]));
        vector<unique_ptr<Expression>> dbl_args;
        dbl_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::DOUBLE, scan_d->output_bindings[0]));
        dbl_args.push_back(make_uniq<BoundConstantExpression>(Value::DOUBLE(1.0)));
        agg_d->groups.push_back(MakeFuncExpr("+", LogicalType::DOUBLE, std::move(dbl_args)));
        agg_d->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        PhysicalOptContext ctx_d(hw);
        ctx_d.verify_plan_invariants = true;
        pm.Run(*agg_d, ctx_d);
        CHECK_TRUE(agg_d->phys_plan.fd_stripped_group_indices.empty(),
                   "P1-1: DOUBLE base key derivation MUST NOT strip");

        // Case 3: NOCASE VARCHAR base key (`GROUP BY s, lower(s)`) MUST NOT strip!
        vector<LogicalType> nc_types;
        nc_types.push_back(LogicalType::VARCHAR_COLLATION("NOCASE"));
        shared_ptr<ExecNode> scan_nc = MakeSyntheticScan(69, 1000ULL, nc_types);
        shared_ptr<ExecNode> agg_nc = make_shared_ptr<ExecNode>();
        agg_nc->kind = ExecNodeKind::AGGREGATE;
        agg_nc->children.push_back(scan_nc);
        agg_nc->output_bindings.push_back(ColumnBinding(690, 0));
        agg_nc->output_bindings.push_back(ColumnBinding(690, 1));
        agg_nc->output_bindings.push_back(ColumnBinding(691, 0));
        agg_nc->output_types.push_back(nc_types[0]);
        agg_nc->output_types.push_back(LogicalType::VARCHAR);
        agg_nc->output_types.push_back(LogicalType::BIGINT);
        agg_nc->groups.push_back(
            make_uniq<BoundColumnRefExpression>(nc_types[0], scan_nc->output_bindings[0]));
        vector<unique_ptr<Expression>> low_args;
        low_args.push_back(
            make_uniq<BoundColumnRefExpression>(nc_types[0], scan_nc->output_bindings[0]));
        agg_nc->groups.push_back(MakeFuncExpr("lower", LogicalType::VARCHAR, std::move(low_args)));
        agg_nc->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        PhysicalOptContext ctx_nc(hw);
        ctx_nc.verify_plan_invariants = true;
        pm.Run(*agg_nc, ctx_nc);
        CHECK_TRUE(agg_nc->phys_plan.fd_stripped_group_indices.empty(),
                   "P1-1: NOCASE VARCHAR base key derivation MUST NOT strip");

        // Case 4: Sound deterministic f(discrete BIGINT key) (`GROUP BY k, k + 1`) &
        //         `error(...)` rejection (`GROUP BY k, error('x')`)!
        shared_ptr<ExecNode> scan_b = MakeSyntheticScan(63, 1000ULL, fd_types);
        shared_ptr<ExecNode> agg_b = make_shared_ptr<ExecNode>();
        agg_b->kind = ExecNodeKind::AGGREGATE;
        agg_b->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg_b->children.push_back(scan_b);
        agg_b->output_bindings.push_back(ColumnBinding(64, 0));
        agg_b->output_bindings.push_back(ColumnBinding(64, 1));
        agg_b->output_bindings.push_back(ColumnBinding(64, 2));
        agg_b->output_bindings.push_back(ColumnBinding(65, 0));
        agg_b->output_types.push_back(LogicalType::BIGINT);
        agg_b->output_types.push_back(LogicalType::BIGINT);
        agg_b->output_types.push_back(LogicalType::BIGINT);
        agg_b->output_types.push_back(LogicalType::BIGINT);
        agg_b->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, scan_b->output_bindings[0]));
        vector<unique_ptr<Expression>> add_args;
        add_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, scan_b->output_bindings[0]));
        add_args.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(1)));
        agg_b->groups.push_back(MakeFuncExpr("+", LogicalType::BIGINT, std::move(add_args)));
        vector<unique_ptr<Expression>> err_args;
        err_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, scan_b->output_bindings[0]));
        agg_b->groups.push_back(MakeFuncExpr("error", LogicalType::BIGINT, std::move(err_args)));
        agg_b->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));

        PhysicalOptContext ctx_b(hw);
        ctx_b.verify_plan_invariants = true;
        pm.Run(*agg_b, ctx_b);
        CHECK_TRUE(ContainsRule(ctx_b.fired_rules, "FunctionalDependencyStrip"),
                   "P1-1: FD strip fired on sound deterministic f(discrete key)");
        CHECK_TRUE(agg_b->phys_plan.fd_stripped_group_indices.size() == 1u &&
                       agg_b->phys_plan.fd_stripped_group_indices[0] == 1u,
                   "P1-1: k+1 (idx 1) stripped; k (idx 0) and error(k) (idx 2) preserved");
        CHECK_TRUE(agg_b->output_bindings.size() == 4u && agg_b->output_types.size() == 4u,
                   "output_bindings and output_types untouched by FD strip");
    }

    // 4c. DictPropagation + Tier1Base suppression + tenzza_disable_rule
    {
        vector<LogicalType> dtypes;
        dtypes.push_back(LogicalType::VARCHAR);
        dtypes.push_back(LogicalType::INTEGER);
        shared_ptr<ExecNode> scan = MakeSyntheticScan(70, 50000ULL, dtypes);

        shared_ptr<ExecNode> filt = make_shared_ptr<ExecNode>();
        filt->kind = ExecNodeKind::FILTER;
        filt->original_type = LogicalOperatorType::LOGICAL_FILTER;
        filt->children.push_back(scan);
        filt->output_bindings = scan->output_bindings;
        filt->output_types = scan->output_types;
        filt->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_EQUAL,
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, scan->output_bindings[0]),
            make_uniq<BoundConstantExpression>(Value("alpha"))));

        shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
        agg->kind = ExecNodeKind::AGGREGATE;
        agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg->children.push_back(filt);
        agg->output_bindings.push_back(ColumnBinding(71, 0));
        agg->output_bindings.push_back(ColumnBinding(72, 0));
        agg->output_types.push_back(LogicalType::VARCHAR);
        agg->output_types.push_back(LogicalType::BIGINT);
        agg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, filt->output_bindings[0]));
        agg->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));

        // Tier2Spec -> DictPropagation fires and marks binary VARCHAR column 0
        PhysicalOptContext ctx_t2(hw);
        ctx_t2.execution_tier = ExecutionTier::Tier2Spec;
        ctx_t2.verify_plan_invariants = true;
        pm.Run(*agg, ctx_t2);
        CHECK_TRUE(ContainsRule(ctx_t2.fired_rules, "DictPropagation"),
                   "DictPropagation fires under Tier2Spec");
        CHECK_TRUE((filt->opt_dict_output_mask & 1ULL) != 0ULL &&
                       (scan->opt_dict_output_mask & 1ULL) != 0ULL,
                   "DictPropagation stamps binary VARCHAR bit 0 on filter & scan");
        CHECK_TRUE((scan->opt_dict_output_mask & 2ULL) == 0ULL,
                   "DictPropagation never sets bit on INTEGER column 1");

        // Tier1Base -> DictPropagation suppressed & cleared
        PhysicalOptContext ctx_t1(hw);
        ctx_t1.execution_tier = ExecutionTier::Tier1Base;
        ctx_t1.verify_plan_invariants = true;
        pm.Run(*agg, ctx_t1);
        CHECK_TRUE(!ContainsRule(ctx_t1.fired_rules, "DictPropagation"),
                   "DictPropagation suppressed under Tier1Base");
        CHECK_TRUE(filt->opt_dict_output_mask == 0ULL && scan->opt_dict_output_mask == 0ULL,
                   "Tier1Base clears opt_dict_output_mask");

        // tenzza_disable_rule via live ClientContext skips DictPropagation cleanly
        CHECK_TRUE(!con.Query("SET tenzza_disable_rule = 'DictPropagation'")->HasError(),
                   "SET tenzza_disable_rule = 'DictPropagation'");
        PhysicalOptContext ctx_dis(hw);
        ctx_dis.client_ctx = con.context.get();
        ctx_dis.execution_tier = ExecutionTier::Tier2Spec;
        ctx_dis.verify_plan_invariants = true;
        pm.Run(*agg, ctx_dis);
        CHECK_TRUE(!ContainsRule(ctx_dis.fired_rules, "DictPropagation"),
                   "disabled DictPropagation not in fired_rules");
        CHECK_TRUE(ContainsRule(ctx_dis.skipped_disabled_rules, "DictPropagation"),
                   "disabled DictPropagation recorded in skipped_disabled_rules");
        CHECK_TRUE(scan->opt_dict_output_mask == 0ULL, "disabled DictPropagation did not mutate");
        CHECK_TRUE(!con.Query("SET tenzza_disable_rule = ''")->HasError(),
                   "reset tenzza_disable_rule");
    }

    // 4d. SubtreeMultiAggRecognize + Tier1Base suppression
    {
        vector<LogicalType> mtypes;
        mtypes.push_back(LogicalType::INTEGER);
        mtypes.push_back(LogicalType::BIGINT);
        shared_ptr<ExecNode> scan = MakeSyntheticScan(80, 250000ULL, mtypes);

        shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
        agg->kind = ExecNodeKind::AGGREGATE;
        agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg->children.push_back(scan);
        agg->output_bindings.push_back(ColumnBinding(81, 0));
        agg->output_bindings.push_back(ColumnBinding(82, 0));
        agg->output_bindings.push_back(ColumnBinding(82, 1));
        agg->output_types.push_back(LogicalType::INTEGER);
        agg->output_types.push_back(LogicalType::BIGINT);
        agg->output_types.push_back(LogicalType::HUGEINT);
        agg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]));
        agg->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        vector<unique_ptr<Expression>> sum_args;
        sum_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, scan->output_bindings[1]));
        agg->expressions.push_back(
            MakeAggExpr("sum", LogicalType::HUGEINT, std::move(sum_args)));

        PhysicalOptContext ctx_t2(hw);
        ctx_t2.execution_tier = ExecutionTier::Tier2Spec;
        ctx_t2.verify_plan_invariants = true;
        pm.Run(*agg, ctx_t2);
        CHECK_TRUE(ContainsRule(ctx_t2.fired_rules, "SubtreeMultiAggRecognize"),
                   "SubtreeMultiAggRecognize fires under Tier2Spec");
        CHECK_TRUE(agg->phys_plan.subtree_multi_agg_matched &&
                       agg->phys_plan.agg_strategy == AggStrategy::SubtreeMultiAgg,
                   "subtree_multi_agg_matched & SubtreeMultiAgg stamped");

        PhysicalOptContext ctx_t1(hw);
        ctx_t1.execution_tier = ExecutionTier::Tier1Base;
        ctx_t1.verify_plan_invariants = true;
        pm.Run(*agg, ctx_t1);
        CHECK_TRUE(!ContainsRule(ctx_t1.fired_rules, "SubtreeMultiAggRecognize"),
                   "SubtreeMultiAggRecognize suppressed under Tier1Base");
        CHECK_TRUE(!agg->phys_plan.subtree_multi_agg_matched &&
                       agg->phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg,
                   "Tier1Base clears subtree_multi_agg_matched and SubtreeMultiAgg strategy");

        // P2-5: Stale match resets cleanly when scan drops below threshold on re-run under Tier2Spec
        {
            PhysicalOptContext ctx_re1(hw);
            ctx_re1.execution_tier = ExecutionTier::Tier2Spec;
            pm.Run(*agg, ctx_re1);
            CHECK_TRUE(agg->phys_plan.subtree_multi_agg_matched, "matched before drop");
            scan->estimated_cardinality = 10ULL;
            PhysicalOptContext ctx_re2(hw);
            ctx_re2.execution_tier = ExecutionTier::Tier2Spec;
            pm.Run(*agg, ctx_re2);
            CHECK_TRUE(!agg->phys_plan.subtree_multi_agg_matched &&
                           agg->phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg,
                       "P2-5: stale SubtreeMultiAgg resets cleanly when no longer eligible");
            scan->estimated_cardinality = 250000ULL;
        }

        // P1-6: ALLOWED_MASKED_HOST expression (OPERATOR_TRY over non-native scalar fn) MUST NOT match!
        {
            shared_ptr<ExecNode> agg_masked = make_shared_ptr<ExecNode>();
            agg_masked->kind = ExecNodeKind::AGGREGATE;
            agg_masked->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
            agg_masked->children.push_back(scan);
            agg_masked->output_bindings.push_back(ColumnBinding(83, 0));
            agg_masked->output_bindings.push_back(ColumnBinding(84, 0));
            agg_masked->output_types.push_back(LogicalType::INTEGER);
            agg_masked->output_types.push_back(LogicalType::BIGINT);
            vector<unique_ptr<Expression>> unk_args;
            unk_args.push_back(make_uniq<BoundColumnRefExpression>(
                LogicalType::INTEGER, scan->output_bindings[0]));
            auto try_op = make_uniq<BoundOperatorExpression>(
                ExpressionType::OPERATOR_TRY, LogicalType::INTEGER);
            try_op->children.push_back(
                MakeFuncExpr("non_native_custom_fn", LogicalType::INTEGER, std::move(unk_args)));
            agg_masked->groups.push_back(std::move(try_op));
            agg_masked->expressions.push_back(
                MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));

            PhysicalOptContext ctx_m(hw);
            ctx_m.execution_tier = ExecutionTier::Tier2Spec;
            ctx_m.verify_plan_invariants = true;
            pm.Run(*agg_masked, ctx_m);
            CHECK_TRUE(!agg_masked->phys_plan.subtree_multi_agg_matched &&
                           !ContainsRule(ctx_m.fired_rules, "SubtreeMultiAggRecognize"),
                       "P1-6: ALLOWED_MASKED_HOST (OPERATOR_TRY) rejected by SubtreeMultiAggRecognize");
        }
    }
}

// ============================================================================
// Test 5: Release-Active VerifyPhysicalPlanInvariants Catches All 4 Violations
// ============================================================================

void ExpectInvariantThrow(const ExecNode &node,
                          const char *rule_name,
                          const std::string &label) {
    const std::string expected_prefix =
        std::string("[VerifyPhysicalPlanInvariants] rule=") + rule_name + ":";
    bool caught_expected = false;
    try {
        VerifyPhysicalPlanInvariants(node, rule_name);
    } catch (const InternalException &ex) {
        const std::string msg(ex.what());
        if (msg.find(expected_prefix) != std::string::npos) {
            caught_expected = true;
        } else {
            std::cerr << "[FAIL] " << label << ": wrong InternalException message: " << msg
                      << std::endl;
        }
    } catch (const std::exception &ex) {
        std::cerr << "[FAIL] " << label << ": unexpected exception type: " << ex.what()
                  << std::endl;
    }
    CHECK_TRUE(caught_expected, label + " threw expected InternalException (" + expected_prefix + ")");
}

void TestVerifyPhysicalPlanInvariants() {
    vector<LogicalType> base_types;
    base_types.push_back(LogicalType::INTEGER);
    base_types.push_back(LogicalType::VARCHAR);

    // Baseline valid plan passes cleanly.
    {
        shared_ptr<ExecNode> scan = MakeSyntheticScan(100, 100ULL, base_types);
        bool ok = true;
        try {
            VerifyPhysicalPlanInvariants(*scan, "BaselineValid");
        } catch (...) {
            ok = false;
        }
        CHECK_TRUE(ok, "valid baseline ExecNode passes VerifyPhysicalPlanInvariants");
    }

    // (a) output_bindings.size() != output_types.size()
    {
        shared_ptr<ExecNode> bad = MakeSyntheticScan(101, 100ULL, base_types);
        bad->output_bindings.pop_back();
        ExpectInvariantThrow(*bad, "TestRuleA", "(a) output_bindings/output_types size mismatch");
    }

    // (b) unresolved BoundColumnRefExpression binding (+ LogicalTypeId mismatch)
    {
        shared_ptr<ExecNode> scan = MakeSyntheticScan(102, 100ULL, base_types);
        shared_ptr<ExecNode> bad_filt = make_shared_ptr<ExecNode>();
        bad_filt->kind = ExecNodeKind::FILTER;
        bad_filt->children.push_back(scan);
        bad_filt->output_bindings = scan->output_bindings;
        bad_filt->output_types = scan->output_types;
        bad_filt->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_EQUAL,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(999, 7)),
            make_uniq<BoundConstantExpression>(Value::INTEGER(1))));
        ExpectInvariantThrow(*bad_filt, "TestRuleB", "(b1) unresolved BoundColumnRefExpression");

        shared_ptr<ExecNode> bad_type = make_shared_ptr<ExecNode>();
        bad_type->kind = ExecNodeKind::FILTER;
        bad_type->children.push_back(scan);
        bad_type->output_bindings = scan->output_bindings;
        bad_type->output_types = scan->output_types;
        bad_type->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_EQUAL,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, scan->output_bindings[0]),
            make_uniq<BoundConstantExpression>(Value::BIGINT(1))));
        ExpectInvariantThrow(*bad_type, "TestRuleB2",
                             "(b2) BoundColumnRefExpression LogicalTypeId mismatch");
    }

    // (c) opt_dict_output_mask set on non-VARCHAR and on non-binary-collated VARCHAR
    {
        shared_ptr<ExecNode> bad_int_mask = MakeSyntheticScan(103, 100ULL, base_types);
        bad_int_mask->opt_dict_output_mask = 1ULL; // col 0 is INTEGER!
        ExpectInvariantThrow(*bad_int_mask, "TestRuleC1",
                             "(c1) opt_dict_output_mask set on INTEGER column");

        vector<LogicalType> nocase_types;
        nocase_types.push_back(LogicalType::VARCHAR_COLLATION("NOCASE"));
        shared_ptr<ExecNode> bad_coll = MakeSyntheticScan(104, 100ULL, nocase_types);
        bad_coll->opt_dict_output_mask = 1ULL; // col 0 is NOCASE VARCHAR!
        ExpectInvariantThrow(*bad_coll, "TestRuleC2",
                             "(c2) opt_dict_output_mask set on non-binary VARCHAR column");
    }

    // (d) out-of-bounds fd_stripped_group_indices & stripping all group keys
    {
        shared_ptr<ExecNode> scan = MakeSyntheticScan(105, 100ULL, base_types);
        shared_ptr<ExecNode> bad_oob = make_shared_ptr<ExecNode>();
        bad_oob->kind = ExecNodeKind::AGGREGATE;
        bad_oob->children.push_back(scan);
        bad_oob->output_bindings.push_back(ColumnBinding(106, 0));
        bad_oob->output_types.push_back(LogicalType::INTEGER);
        bad_oob->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]));
        bad_oob->phys_plan.fd_stripped_group_indices.push_back(5u); // OOB (>= 1)
        ExpectInvariantThrow(*bad_oob, "TestRuleD1", "(d1) OOB fd_stripped_group_indices");

        shared_ptr<ExecNode> bad_all = make_shared_ptr<ExecNode>();
        bad_all->kind = ExecNodeKind::AGGREGATE;
        bad_all->children.push_back(scan);
        bad_all->output_bindings.push_back(ColumnBinding(107, 0));
        bad_all->output_types.push_back(LogicalType::INTEGER);
        bad_all->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[0]));
        bad_all->phys_plan.fd_stripped_group_indices.push_back(0u); // strips all 1 keys!
        ExpectInvariantThrow(*bad_all, "TestRuleD2",
                             "(d2) fd_stripped_group_indices strips all keys");
    }

    // (e) P1-5: Valid LIMIT ... OFFSET <expr> sentinel (`expressions = [nullptr, offset_expr]`) passes,
    //     while single null expression on LIMIT or null expression on FILTER still throws.
    {
        shared_ptr<ExecNode> scan = MakeSyntheticScan(108, 100ULL, base_types);
        shared_ptr<ExecNode> valid_lim = make_shared_ptr<ExecNode>();
        valid_lim->kind = ExecNodeKind::LIMIT;
        valid_lim->children.push_back(scan);
        valid_lim->output_bindings = scan->output_bindings;
        valid_lim->output_types = scan->output_types;
        valid_lim->expressions.push_back(nullptr);
        valid_lim->expressions.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(10)));
        bool lim_ok = true;
        try {
            VerifyPhysicalPlanInvariants(*valid_lim, "LimitOffsetSentinel");
        } catch (...) {
            lim_ok = false;
        }
        CHECK_TRUE(lim_ok, "P1-5: LIMIT with [nullptr, offset_expr] passes VerifyPhysicalPlanInvariants");

        shared_ptr<ExecNode> bad_lim = make_shared_ptr<ExecNode>();
        bad_lim->kind = ExecNodeKind::LIMIT;
        bad_lim->children.push_back(scan);
        bad_lim->output_bindings = scan->output_bindings;
        bad_lim->output_types = scan->output_types;
        bad_lim->expressions.push_back(nullptr);
        ExpectInvariantThrow(*bad_lim, "TestRuleE",
                             "(e) LIMIT with single nullptr expression still rejected");
    }
}

} // namespace

int main() {
    TestColumnStatsProviderAndCostHelpers();
    TestPropagatePlanStatsAllOperators();
    TestRuntimeStatsCacheAndAqeOverride();
    TestPhysicalPassManagerAndFourRules();
    TestVerifyPhysicalPlanInvariants();

    if (g_failures == 0) {
        std::cout << "[PASS] tenzza_physical_plan_selector_test (Part 1: all 5 suites passed)"
                  << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] tenzza_physical_plan_selector_test: " << g_failures << " failure(s)"
              << std::endl;
    return 1;
}
