// SPDX-License-Identifier: Apache-2.0
// 11th CTest `tenzza_physical_plan_selector` (Part 1):
// Standalone strict C++11 unit tests for:
//   1. ColumnStatsProvider (live DuckDB BaseStatistics O(1) + fallback defaults + gpu_cost_profile)
//   2. O(N) bottom-up PropagatePlanStats across all relational operators
//   3. RuntimeStatsCache bounded LRU, epoch invalidation, IRuntimeStatsSink, & AQE override
//   4. PhysicalPassManager (3 rules, fired/skipped telemetry, tenzza_disable_rule, Tier1Base gate)
//   5. Release-active VerifyPhysicalPlanInvariants catching all 4 broken ExecNode invariants
// Strict -std=c++11.

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "optimizer/cost/column_stats_provider.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "abi/explain_analyze.hpp"
#include "optimizer/optimizer_pipeline.hpp"
#include "optimizer/physical/gpu_scheduler_eligibility.hpp"
#include "optimizer/physical/physical_pass_manager.hpp"
#include "optimizer/physical/physical_plan_selector.hpp"
#include "plan/exec_ir.hpp"
#include "plan/expr_exec_plan.hpp"
#include "plan/pipeline_ir.hpp"
#include "plan/plan_json_serializer.hpp"
#include "tenzza_extension.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "scan_stats_test.hpp"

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
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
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

void LoadTenzzaStatic(DuckDB &db) { TenzzaExtension ext; ext.Load(db); }
void DummyScalarFn(DataChunk & /*args*/, ExpressionState & /*state*/, Vector & /*result*/) {}

unique_ptr<BoundFunctionExpression> MakeFuncExpr(const std::string &name, const LogicalType &ret_type,
                                                 vector<unique_ptr<Expression>> args) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < args.size(); ++i) arg_types.push_back(args[i]->return_type);
    ScalarFunction sf(name, arg_types, ret_type, DummyScalarFn);
    return make_uniq<BoundFunctionExpression>(ret_type, sf, std::move(args), nullptr);
}

unique_ptr<BoundAggregateExpression> MakeAggExpr(const std::string &name, const LogicalType &ret_type,
                                                 vector<unique_ptr<Expression>> args) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < args.size(); ++i) arg_types.push_back(args[i]->return_type);
    AggregateFunction af(name, std::move(arg_types), ret_type, nullptr, nullptr, nullptr, nullptr, nullptr, FunctionNullHandling::DEFAULT_NULL_HANDLING);
    return make_uniq<BoundAggregateExpression>(af, std::move(args), nullptr, nullptr, AggregateType::NON_DISTINCT);
}

shared_ptr<ExecNode> LowerSqlToExecTree(Connection &con, const std::string &sql) {
    TenzzaInternalPlanningGuard internal_planning(GetOrCreateTenzzaState(*con.context));
    con.BeginTransaction();
    Parser parser; parser.ParseQuery(sql);
    CHECK_TRUE(!parser.statements.empty(), "parsed SQL statement: " + sql);
    Planner planner(*con.context); planner.CreatePlan(std::move(parser.statements[0]));
    unique_ptr<LogicalOperator> plan = std::move(planner.plan);
    Optimizer optimizer(*planner.binder, *con.context); plan = optimizer.Optimize(std::move(plan));
    std::string fail_reason;
    shared_ptr<ExecNode> root = LowerLogicalPlanToExecTree(*con.context, *plan, fail_reason);
    con.Commit();
    if (!root) std::cerr << "[INFO] LowerLogicalPlanToExecTree failed for SQL (" << sql << "): " << fail_reason << std::endl;
    return root;
}

const ExecNode *FindFirstNodeOfKind(const ExecNode &node, ExecNodeKind kind) {
    if (node.kind == kind) return &node;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            const ExecNode *found = FindFirstNodeOfKind(*node.children[c], kind);
            if (found != nullptr) return found;
        }
    }
    return nullptr;
}

shared_ptr<ExecNode> MakeSyntheticScan(idx_t table_idx, uint64_t est_rows, const vector<LogicalType> &types,
                                       const std::vector<ColumnStatSummary> *preset_stats = nullptr) {
    shared_ptr<ExecNode> scan = make_shared_ptr<ExecNode>();
    scan->kind = ExecNodeKind::SEQ_SCAN; scan->original_type = LogicalOperatorType::LOGICAL_GET;
    scan->table_index = table_idx; scan->estimated_cardinality = est_rows;
    scan->has_estimated_cardinality = true; scan->output_types = types;
    for (size_t i = 0u; i < types.size(); ++i) scan->output_bindings.push_back(ColumnBinding(table_idx, static_cast<idx_t>(i)));
    if (preset_stats != nullptr) {
        scan->est_stats.populated = true; scan->est_stats.est_rows = est_rows;
        scan->est_stats.est_ndv = est_rows; scan->est_stats.col_stats = *preset_stats;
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
    Connection con(db); con.Query("SET tenzza_execution_mode = 'duckdb'");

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

    TestBoundScanStatistics(con, *scan, provider, CheckTrue);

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
    Connection con(db); con.Query("SET tenzza_execution_mode = 'duckdb'");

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
// Test 4: PhysicalPassManager (3 Rules, Disable List, Tier1Base Gate, Telemetry)
// ============================================================================

void TestPhysicalPassManagerAndThreeRules() {
    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db); con.Query("SET tenzza_execution_mode = 'duckdb'");

    GpuHardwareCostProfile hw;
    hw.total_vram_bytes = 16ULL << 30;
    hw.sm_count = 64u;
    hw.est_hbm_bw_gbps = 900.0;

    const PhysicalPassManager pm = PhysicalPassManager::CreateDefault();
    CHECK_TRUE(pm.RuleCount() == 2u, "default PhysicalPassManager registers 2 rules");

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

    // 4b. DictPropagation + Tier1Base suppression + tenzza_disable_rule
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

        // Tier1Base -> format-native DictPropagation fires cleanly without Tier-2 tags
        filt->opt_dict_output_mask = 0ULL;
        scan->opt_dict_output_mask = 0ULL;
        PhysicalOptContext ctx_t1(hw);
        ctx_t1.execution_tier = ExecutionTier::Tier1Base;
        ctx_t1.verify_plan_invariants = true;
        pm.Run(*agg, ctx_t1);
        CHECK_TRUE(ContainsRule(ctx_t1.fired_rules, "DictPropagation"),
                   "DictPropagation fires format-natively under Tier1Base");
        CHECK_TRUE((filt->opt_dict_output_mask & 1ULL) != 0ULL &&
                       (scan->opt_dict_output_mask & 1ULL) != 0ULL,
                   "Tier1Base propagates binary VARCHAR dict mask bit 0");
        filt->opt_dict_output_mask = 0ULL;
        scan->opt_dict_output_mask = 0ULL;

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

    // 4d. Retired SubtreeMultiAgg rule never fires; general HashGroupedGlobal / FusedExprAgg selected
    {
        vector<LogicalType> mtypes = {LogicalType::INTEGER, LogicalType::BIGINT};
        shared_ptr<ExecNode> scan = MakeSyntheticScan(80, 250000ULL, mtypes);

        shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
        agg->kind = ExecNodeKind::AGGREGATE;
        agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg->group_index = 81;
        agg->aggregate_index = 82;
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
        CHECK_TRUE(ctx_t2.fired_rules.empty() && !agg->phys_plan.subtree_multi_agg_matched &&
                       agg->phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg,
                   "Retired SubtreeMultiAgg never fires under Tier2Spec");

        PhysicalOptContext ctx_t1(hw);
        ctx_t1.execution_tier = ExecutionTier::Tier1Base;
        ctx_t1.verify_plan_invariants = true;
        pm.Run(*agg, ctx_t1);
        CHECK_TRUE(ctx_t1.fired_rules.empty() && !agg->phys_plan.subtree_multi_agg_matched &&
                       agg->phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg,
                   "Retired SubtreeMultiAgg never fires under Tier1Base");

        PhysicalSelectorInput sel_in;
        sel_in.hw = hw;
        sel_in.hw_explicit = true;
        sel_in.execution_tier = ExecutionTier::Tier2Spec;
        PhysicalPlanSelectionReport sel_rep_t2;
        CHECK_TRUE(PhysicalPlanSelector::Select(*agg, sel_in, sel_rep_t2) && sel_rep_t2.ok &&
                       !agg->phys_plan.subtree_multi_agg_matched &&
                       agg->phys_plan.agg_strategy == AggStrategy::HashGroupedGlobal &&
                       agg->phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg &&
                       agg->phys_plan.agg_dispatch == AggDispatchKind::FusedExprAgg &&
                       agg->phys_plan.selected_variant == "agg.a4_global_hash",
                   "Tier2Spec selects general HashGroupedGlobal / FusedExprAgg plan");

        sel_in.execution_tier = ExecutionTier::Tier1Base;
        PhysicalPlanSelectionReport sel_rep_t1;
        CHECK_TRUE(PhysicalPlanSelector::Select(*agg, sel_in, sel_rep_t1) && sel_rep_t1.ok &&
                       !agg->phys_plan.subtree_multi_agg_matched &&
                       agg->phys_plan.agg_strategy == AggStrategy::HashGroupedGlobal &&
                       agg->phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg &&
                       agg->phys_plan.agg_dispatch == AggDispatchKind::StandardAgg &&
                       agg->phys_plan.selected_variant == "agg.a4_global_hash",
                   "Tier1Base selects general HashGroupedGlobal / StandardAgg plan");

        // P1-6: ALLOWED_MASKED_HOST expression (OPERATOR_TRY over non-native scalar fn) never matches.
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
                           agg_masked->phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg &&
                           ctx_m.fired_rules.empty(),
                       "P1-6: ALLOWED_MASKED_HOST (OPERATOR_TRY) does not set SubtreeMultiAgg");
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

// ============================================================================
// Part 2 Helpers (Selectors 1..6, Tier1Base/Tier2Spec, AOT, Latency, VRAM, JSON)
// ============================================================================

GpuHardwareCostProfile MakeTestDiscreteGpuHw(uint64_t total_vram_gb = 8ULL) {
    GpuHardwareCostProfile hw;
    hw.device_id = 0;
    hw.total_vram_bytes = total_vram_gb * (1ULL << 30);
    hw.l2_cache_bytes = 6ULL << 20; // 6 MiB L2
    hw.sm_count = 64u;
    hw.warp_size = 32u;
    hw.max_shared_mem_bytes = 49152u;
    hw.unified_memory = false;
    hw.est_hbm_bw_gbps = 900.0;
    hw.est_pcie_bw_gbps = 28.0;
    return hw;
}

shared_ptr<ExecNode> MakeSyntheticEquiJoin(JoinType jt,
                                           shared_ptr<ExecNode> lhs,
                                           shared_ptr<ExecNode> rhs,
                                           size_t lhs_key_col = 0u,
                                           size_t rhs_key_col = 0u,
                                           unique_ptr<Expression> residual_pred = nullptr) {
    shared_ptr<ExecNode> j = make_shared_ptr<ExecNode>();
    j->kind = ExecNodeKind::COMPARISON_JOIN;
    j->original_type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
    j->join_type = jt;
    j->children.push_back(lhs);
    j->children.push_back(rhs);

    ExecJoinCondSpec cond;
    cond.comparison = ExpressionType::COMPARE_EQUAL;
    cond.left = make_uniq<BoundColumnRefExpression>(lhs->output_types[lhs_key_col],
                                                    lhs->output_bindings[lhs_key_col]);
    cond.right = make_uniq<BoundColumnRefExpression>(rhs->output_types[rhs_key_col],
                                                     rhs->output_bindings[rhs_key_col]);
    j->join_conditions.push_back(std::move(cond));
    j->join_predicate = std::move(residual_pred);

    for (size_t i = 0u; i < lhs->output_bindings.size(); ++i) {
        j->output_bindings.push_back(lhs->output_bindings[i]);
        j->output_types.push_back(lhs->output_types[i]);
    }
    if (jt != JoinType::SEMI && jt != JoinType::ANTI && jt != JoinType::MARK) {
        for (size_t i = 0u; i < rhs->output_bindings.size(); ++i) {
            j->output_bindings.push_back(rhs->output_bindings[i]);
            j->output_types.push_back(rhs->output_types[i]);
        }
    }
    return j;
}

shared_ptr<ExecNode> MakeSyntheticGroupedAgg(idx_t grp_tbl_idx,
                                             idx_t agg_tbl_idx,
                                             shared_ptr<ExecNode> child,
                                             size_t grp_col,
                                             size_t val_col,
                                             uint64_t est_groups = 0ULL) {
    shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
    agg->kind = ExecNodeKind::AGGREGATE;
    agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    agg->group_index = grp_tbl_idx;
    agg->aggregate_index = agg_tbl_idx;
    agg->children.push_back(child);

    const LogicalType gtype = child->output_types[grp_col];
    agg->groups.push_back(make_uniq<BoundColumnRefExpression>(gtype, child->output_bindings[grp_col]));

    vector<unique_ptr<Expression>> sum_args;
    sum_args.push_back(make_uniq<BoundColumnRefExpression>(child->output_types[val_col],
                                                           child->output_bindings[val_col]));
    agg->expressions.push_back(MakeAggExpr("sum", LogicalType::BIGINT, std::move(sum_args)));

    agg->output_bindings.push_back(ColumnBinding(grp_tbl_idx, 0));
    agg->output_types.push_back(gtype);
    agg->output_bindings.push_back(ColumnBinding(agg_tbl_idx, 0));
    agg->output_types.push_back(LogicalType::BIGINT);

    if (est_groups > 0ULL) {
        agg->has_estimated_cardinality = true;
        agg->estimated_cardinality = est_groups;
    }
    return agg;
}

shared_ptr<ExecNode> MakeSyntheticTopN(shared_ptr<ExecNode> child,
                                       size_t order_col,
                                       int64_t limit_k) {
    shared_ptr<ExecNode> tn = make_shared_ptr<ExecNode>();
    tn->kind = ExecNodeKind::TOP_N;
    tn->original_type = LogicalOperatorType::LOGICAL_TOP_N;
    tn->children.push_back(child);
    tn->output_bindings = child->output_bindings;
    tn->output_types = child->output_types;
    tn->has_limit = true;
    tn->limit_val = limit_k;
    tn->offset_val = 0;

    ExecOrderSpec ord;
    ord.type = OrderType::DESCENDING;
    ord.null_order = OrderByNullType::NULLS_LAST;
    ord.expression = make_uniq<BoundColumnRefExpression>(child->output_types[order_col],
                                                         child->output_bindings[order_col]);
    tn->orders.push_back(std::move(ord));
    return tn;
}

void AssertAllNodesTier1Clean(const ExecNode &node, int depth) {
    if (depth > 128) {
        return;
    }
    CHECK_TRUE(node.phys_plan.execution_tier == ExecutionTier::Tier1Base,
               "Tier1Base stamped on every node");
    CHECK_TRUE(node.phys_plan.set_disable_spec_expr_flag,
               "set_disable_spec_expr_flag == true under Tier1Base");
    CHECK_TRUE(node.phys_plan.expr_tier == ExprExecTier::E3BytecodeVM,
               "expr_tier == E3BytecodeVM under Tier1Base");
    CHECK_TRUE(node.phys_plan.aot_template == AotTemplateId::None,
               "aot_template == None under Tier1Base");
    CHECK_TRUE(node.phys_plan.fallback_expr_tier == ExprExecTier::E3BytecodeVM,
               "fallback_expr_tier == E3BytecodeVM");
    CHECK_TRUE(node.phys_plan.fusion_kind == FusionBoundaryPlanKind::None,
               "fusion_kind == None under Tier1Base");
    CHECK_TRUE(node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_NONE,
               "opt_fusion_boundary == FUSION_NONE under Tier1Base");
    CHECK_TRUE(!node.phys_plan.use_sip_bloom && !node.opt_prefer_sip_pushdown,
               "SIP bloom disabled under Tier1Base");
    CHECK_TRUE(!node.opt_prefer_zeromat_star,
               "Star ZeroMat disabled under Tier1Base");
    CHECK_TRUE(node.phys_plan.selected_variant != "join.j1_broadcast" &&
                   node.phys_plan.selected_variant != "agg.a1_smem_direct" &&
                   node.phys_plan.selected_variant != "agg.a0_tree_rle" &&
                   node.phys_plan.selected_variant != "expr.tiny_alu" &&
                   node.phys_plan.selected_variant != "expr.e5_jit" &&
                   node.phys_plan.selected_variant != "sort.tiny_alu_topn",
               "Zero Tier-2 selected_variant leakage under Tier1Base: got " +
                   node.phys_plan.selected_variant);

    if (node.kind == ExecNodeKind::AGGREGATE) {
        CHECK_TRUE(node.phys_plan.agg_strategy != AggStrategy::DictLiftedGrouped &&
                       node.phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg &&
                       node.phys_plan.agg_strategy != AggStrategy::TwoStageCompressed &&
                       node.phys_plan.agg_strategy != AggStrategy::RollupFromCachedProducer,
                   "Zero Tier-2 AggStrategy leakage under Tier1Base");
    }
    if (node.kind == ExecNodeKind::COMPARISON_JOIN) {
        CHECK_TRUE(node.phys_plan.join_strategy != JoinStrategy::HashJoinZeroMatStar &&
                       node.phys_plan.join_strategy != JoinStrategy::HashJoinSipPushdown,
                   "Zero Tier-2 JoinStrategy leakage under Tier1Base");
    }
    if (node.kind == ExecNodeKind::TOP_N) {
        CHECK_TRUE(node.phys_plan.sort_strategy != SortStrategy::TinyAluFusedTopN,
                   "Zero TinyAluFusedTopN leakage under Tier1Base");
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            AssertAllNodesTier1Clean(*node.children[c], depth + 1);
        }
    }
}

// ============================================================================
// Suite 6: Tier1Base vs Tier2Spec Strategy Separation Across All Selectors
// ============================================================================

void TestTier1BaseVsTier2SpecSeparation() {
    const GpuHardwareCostProfile hw = MakeTestDiscreteGpuHw(8ULL);

    vector<LogicalType> fact_types;
    fact_types.push_back(LogicalType::BIGINT);  // join key
    fact_types.push_back(LogicalType::INTEGER); // group key
    fact_types.push_back(LogicalType::BIGINT);  // measure

    vector<LogicalType> dim_types;
    dim_types.push_back(LogicalType::BIGINT);  // join key
    dim_types.push_back(LogicalType::INTEGER); // payload

    // Tree A: Small build (512 rows) on LHS joined to large probe (500,000 rows) on RHS
    // -> Selector 1 swaps sides; Selector 2 chooses J1 broadcast / SIP under Tier2Spec vs J2 under Tier1Base.
    {
        std::vector<ColumnStatSummary> fact_stats(3u);
        fact_stats[1].has_stats = true;
        fact_stats[1].has_distinct_count = true;
        fact_stats[1].distinct_count = 64ULL;

        shared_ptr<ExecNode> small_lhs = MakeSyntheticScan(201, 512ULL, dim_types);
        shared_ptr<ExecNode> large_rhs = MakeSyntheticScan(202, 500000ULL, fact_types, &fact_stats);
        shared_ptr<ExecNode> join = MakeSyntheticEquiJoin(JoinType::INNER, small_lhs, large_rhs);

        // Add arithmetic FILTER (col > 10)
        shared_ptr<ExecNode> filt = make_shared_ptr<ExecNode>();
        filt->kind = ExecNodeKind::FILTER;
        filt->children.push_back(join);
        filt->output_bindings = join->output_bindings;
        filt->output_types = join->output_types;
        filt->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, join->output_bindings[4]),
            make_uniq<BoundConstantExpression>(Value::BIGINT(10))));

        // Low-NDV grouped AGG (64 groups) + TOP_N(50)
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(203, 204, filt, 3u, 4u, 64ULL);
        shared_ptr<ExecNode> topn = MakeSyntheticTopN(agg, 1u, 50);

        // Run under Tier2Spec
        PhysicalSelectorInput in_t2;
        in_t2.hw = hw;
        in_t2.hw_explicit = true;
        in_t2.execution_tier = ExecutionTier::Tier2Spec;
        PhysicalPlanSelectionReport rep_t2;
        CHECK_TRUE(PhysicalPlanSelector::Select(*topn, in_t2, rep_t2), "Tier2Spec Select ok");
        CHECK_TRUE(rep_t2.ok && rep_t2.effective_tier == ExecutionTier::Tier2Spec,
                   "Tier2Spec report ok");
        CHECK_TRUE(join->phys_plan.swap_join_sides,
                   "Selector 1 swaps build side when LHS (512) << RHS (500K)");
        CHECK_TRUE(rep_t2.joins_swapped == 1u, "joins_swapped == 1");
        CHECK_TRUE(join->phys_plan.selected_variant == "join.j1_broadcast" ||
                       join->phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar ||
                       join->phys_plan.join_strategy == JoinStrategy::HashJoinSipPushdown,
                   "Tier2Spec picks specialized join strategy/variant");
        // Law 3 Conservative Gate: unverified JOIN -> FILTER -> 64-group AGG MUST NOT fire A1 SMEM!
        CHECK_TRUE(agg->phys_plan.selected_variant == "agg.a4_global_hash" &&
                       agg->phys_plan.data_feature_trust == DataFeatureTrust::UnverifiedEstimate,
                   "Tier2Spec falls back conservatively to agg.a4_global_hash on UnverifiedEstimate");
        CHECK_TRUE(topn->phys_plan.sort_strategy == SortStrategy::TinyAluFusedTopN &&
                       topn->phys_plan.aot_gate_class == AotGateClass::ShapeOrEncodingOnly,
                   "Tier2Spec picks Class-A TinyAluFusedTopN for TOP_N(50) fixed key");
        CHECK_TRUE(!topn->phys_plan.set_disable_spec_expr_flag,
                   "Tier2Spec keeps set_disable_spec_expr_flag == false");
        CHECK_TRUE(topn->phys_plan.fusion_kind != FusionBoundaryPlanKind::None,
                   "Tier2Spec classifies non-None fusion boundary on TOP_N");

        // Re-run SAME tree under Tier1Base -> ZERO Tier-2 leakage anywhere!
        PhysicalSelectorInput in_t1;
        in_t1.hw = hw;
        in_t1.hw_explicit = true;
        in_t1.execution_tier = ExecutionTier::Tier1Base;
        PhysicalPlanSelectionReport rep_t1;
        CHECK_TRUE(PhysicalPlanSelector::Select(*topn, in_t1, rep_t1), "Tier1Base Select ok");
        CHECK_TRUE(rep_t1.ok && rep_t1.effective_tier == ExecutionTier::Tier1Base,
                   "Tier1Base report ok");
        AssertAllNodesTier1Clean(*topn, 0);
        CHECK_TRUE(agg->phys_plan.distribution_policy == "tier1_general" &&
                       topn->phys_plan.distribution_policy == "tier1_general",
                   "Tier1Base records distribution_policy=tier1_general");
        CHECK_TRUE(agg->phys_plan.selected_variant == "agg.a4_global_hash",
                   "Tier1Base routes low-NDV grouped agg to general agg.a4_global_hash");
        CHECK_TRUE(topn->phys_plan.sort_strategy == SortStrategy::TopNHeapOrPartial,
                   "Tier1Base routes TOP_N to TopNHeapOrPartial");
        CHECK_TRUE(join->phys_plan.selected_variant == "join.j2_chained" ||
                       join->phys_plan.selected_variant == "join.j3_radix_partitioned",
                   "Tier1Base routes equi join strictly to J2/J3");
    }

    // Tree B: Chained residual non-equi joins along star spine -> ResidualBuildGroup assigned
    {
        shared_ptr<ExecNode> fact = MakeSyntheticScan(210, 400000ULL, fact_types);
        shared_ptr<ExecNode> dim1 = MakeSyntheticScan(211, 2000ULL, dim_types);
        shared_ptr<ExecNode> dim2 = MakeSyntheticScan(212, 3000ULL, dim_types);

        unique_ptr<Expression> res1 = make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, fact->output_bindings[1]),
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, dim1->output_bindings[1]));
        shared_ptr<ExecNode> j1 =
            MakeSyntheticEquiJoin(JoinType::INNER, fact, dim1, 0u, 0u, std::move(res1));

        unique_ptr<Expression> res2 = make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_LESSTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, j1->output_bindings[1]),
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, dim2->output_bindings[1]));
        shared_ptr<ExecNode> j2 =
            MakeSyntheticEquiJoin(JoinType::INNER, j1, dim2, 0u, 0u, std::move(res2));

        PhysicalSelectorInput in;
        in.hw = hw;
        in.hw_explicit = true;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*j2, in, rep), "Chained residual join Select ok");
        CHECK_TRUE(j1->phys_plan.residual_build_group_id > 0u,
                   "j1 assigned residual_build_group_id > 0");
        CHECK_TRUE(j2->phys_plan.residual_build_group_id == j1->phys_plan.residual_build_group_id,
                   "chained residual join j2 shares residual_build_group_id on star spine");
        CHECK_TRUE(rep.residual_build_groups == 1u, "single shared residual build group counted");
    }
}

// ============================================================================
// Suite 7: Planner-Selected AOT (Active + E1/E2) & Fail-Closed forced_variant
// ============================================================================

void TestPlannerSelectedAotAndFailClosedForcedVariant() {
    const GpuHardwareCostProfile hw = MakeTestDiscreteGpuHw(8ULL);

    vector<LogicalType> base_types;
    base_types.push_back(LogicalType::BIGINT);    // col 0
    base_types.push_back(LogicalType::BIGINT);    // col 1
    base_types.push_back(LogicalType::DATE);      // col 2
    base_types.push_back(LogicalType::TIMESTAMP); // col 3
    base_types.push_back(LogicalType::DECIMAL(15, 2)); // col 4
    base_types.push_back(LogicalType::DECIMAL(15, 2)); // col 5
    base_types.push_back(LogicalType::VARCHAR);        // col 6 (binary collation)
    base_types.push_back(LogicalType::DECIMAL(38, 2)); // col 7 (I128)

    auto run_proj_aot = [&](unique_ptr<Expression> expr, uint64_t rows,
                            AotTemplateId expected_tpl, ExprExecTier expected_tier,
                            const std::string &label) {
        shared_ptr<ExecNode> scan = MakeSyntheticScan(300, rows, base_types);
        shared_ptr<ExecNode> proj = make_shared_ptr<ExecNode>();
        proj->kind = ExecNodeKind::PROJECTION;
        proj->children.push_back(scan);
        proj->output_bindings.push_back(ColumnBinding(301, 0));
        proj->output_types.push_back(expr->return_type);
        proj->expressions.push_back(std::move(expr));

        PhysicalSelectorInput in;
        in.hw = hw;
        in.hw_explicit = true;
        in.execution_tier = ExecutionTier::Tier2Spec;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*proj, in, rep), label + ": Select ok");
        CHECK_TRUE(proj->phys_plan.expr_tier == expected_tier,
                   label + ": expected expr_tier");
        CHECK_TRUE(proj->phys_plan.aot_template == expected_tpl,
                   label + ": expected aot_template=" +
                       std::string(AotTemplateIdToName(expected_tpl)) + " got=" +
                       std::string(AotTemplateIdToName(proj->phys_plan.aot_template)));
        CHECK_TRUE(proj->phys_plan.fallback_expr_tier == ExprExecTier::E3BytecodeVM,
                   label + ": fallback_expr_tier MUST always be E3BytecodeVM");
        return proj->phys_plan;
    };

    // 1. Active SQL AOT: TinyAlu (`col0 + col1 * 2`)
    {
        vector<unique_ptr<Expression>> mul_args;
        mul_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(300, 1)));
        mul_args.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(2)));
        vector<unique_ptr<Expression>> add_args;
        add_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(300, 0)));
        add_args.push_back(MakeFuncExpr("+", LogicalType::BIGINT, std::move(mul_args)));
        const PhysicalNodePlan pp =
            run_proj_aot(MakeFuncExpr("+", LogicalType::BIGINT, std::move(add_args)),
                         50000ULL, AotTemplateId::TinyAlu, ExprExecTier::AotCompiled, "TinyAlu");
        CHECK_TRUE(pp.shape_encoding_policy == "tiny_alu" &&
                       pp.distribution_policy == "tier1_general",
                   "TinyAlu records shape_encoding_policy=tiny_alu & distribution_policy=tier1_general");
    }

    // 2. Preserved C ABI E2 AOT: CondAffineSum (`CASE WHEN col0 > 0 THEN col1 ELSE 0 END`)
    {
        unique_ptr<BoundCaseExpression> ce = make_uniq<BoundCaseExpression>(LogicalType::BIGINT);
        BoundCaseCheck chk;
        chk.when_expr = make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(300, 0)),
            make_uniq<BoundConstantExpression>(Value::BIGINT(0)));
        chk.then_expr = make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(300, 1));
        ce->case_checks.push_back(std::move(chk));
        ce->else_expr = make_uniq<BoundConstantExpression>(Value::BIGINT(0));
        run_proj_aot(std::move(ce), 50000ULL, AotTemplateId::CondAffineSum,
                     ExprExecTier::AotCompiled, "CondAffineSum");
    }

    // 3. Preserved C ABI E2 AOT: ExtractYear (`extract('year', date_col)`)
    {
        vector<unique_ptr<Expression>> args;
        args.push_back(make_uniq<BoundConstantExpression>(Value("year")));
        args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::DATE, ColumnBinding(300, 2)));
        run_proj_aot(MakeFuncExpr("date_part", LogicalType::BIGINT, std::move(args)),
                     50000ULL, AotTemplateId::ExtractYear, ExprExecTier::AotCompiled, "ExtractYear");
    }

    // 4. Preserved C ABI E2 AOT: DateTruncMin (`date_trunc('minute', ts_col)`)
    {
        vector<unique_ptr<Expression>> args;
        args.push_back(make_uniq<BoundConstantExpression>(Value("minute")));
        args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::TIMESTAMP, ColumnBinding(300, 3)));
        run_proj_aot(MakeFuncExpr("date_trunc", LogicalType::TIMESTAMP, std::move(args)),
                     50000ULL, AotTemplateId::DateTruncMin, ExprExecTier::AotCompiled, "DateTruncMin");
    }

    // 5. Preserved C ABI E2 AOT: DecimalDiscountRevenue (`dec1 * dec2`)
    {
        vector<unique_ptr<Expression>> args;
        args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::DECIMAL(15, 2), ColumnBinding(300, 4)));
        args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::DECIMAL(15, 2), ColumnBinding(300, 5)));
        run_proj_aot(MakeFuncExpr("*", LogicalType::DECIMAL(15, 2), std::move(args)),
                     50000ULL, AotTemplateId::DecimalDiscountRevenue, ExprExecTier::AotCompiled,
                     "DecimalDiscountRevenue");
    }

    // 6. Preserved C ABI E1 Lift: RleEvalLift requires verified RLE input (Class A encoding gate)
    {
        std::vector<ColumnStatSummary> rle_stats(base_types.size());
        rle_stats[0].has_stats = true; rle_stats[0].is_rle_encoded_verified = true;
        shared_ptr<ExecNode> scan = MakeSyntheticScan(302, 100000ULL, base_types, &rle_stats);
        shared_ptr<ExecNode> filt = make_shared_ptr<ExecNode>();
        filt->kind = ExecNodeKind::FILTER; filt->children.push_back(scan);
        filt->output_bindings = scan->output_bindings; filt->output_types = scan->output_types;
        filt->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(302, 0)),
            make_uniq<BoundConstantExpression>(Value::BIGINT(42))));
        PhysicalSelectorInput in; in.hw = hw; in.hw_explicit = true;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*filt, in, rep), "RleEvalLift Select ok");
        CHECK_TRUE(filt->phys_plan.expr_tier == ExprExecTier::AotCompiled &&
                       filt->phys_plan.aot_template == AotTemplateId::RleEvalLift &&
                       filt->phys_plan.aot_gate_class == AotGateClass::ShapeOrEncodingOnly &&
                       filt->phys_plan.fallback_expr_tier == ExprExecTier::E3BytecodeVM,
                   "RleEvalLift selected on verified RLE with ShapeOrEncodingOnly & E3 fallback");
    }

    // 7. Preserved C ABI E1 Lift: LinearSumLift + Active SQL AggTinyAlu + DictDomainLift
    {
        std::vector<ColumnStatSummary> dict_stats(base_types.size());
        dict_stats[6].has_stats = true; dict_stats[6].is_dict_encoded_hint = true;
        dict_stats[6].has_exact_storage_dict_bound = true; dict_stats[6].exact_storage_dict_size = 32ULL;
        dict_stats[6].has_distinct_count = true; dict_stats[6].distinct_count = 32ULL;
        dict_stats[6].exact_ndv_upper_bound = 32ULL;
        dict_stats[6].ndv_trust = DataFeatureTrust::StorageMetadataExact;
        shared_ptr<ExecNode> scan = MakeSyntheticScan(303, 100000ULL, base_types, &dict_stats);
        shared_ptr<ExecNode> agg_lin = make_shared_ptr<ExecNode>();
        agg_lin->kind = ExecNodeKind::AGGREGATE; agg_lin->children.push_back(scan);
        agg_lin->aggregate_index = 304; agg_lin->output_bindings.push_back(ColumnBinding(304, 0));
        agg_lin->output_types.push_back(LogicalType::BIGINT);
        vector<unique_ptr<Expression>> add_args, sum_args;
        add_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(303, 0)));
        add_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(303, 1)));
        sum_args.push_back(MakeFuncExpr("+", LogicalType::BIGINT, std::move(add_args)));
        agg_lin->expressions.push_back(MakeAggExpr("sum", LogicalType::BIGINT, std::move(sum_args)));
        PhysicalSelectorInput in; in.hw = hw; in.hw_explicit = true;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*agg_lin, in, rep), "LinearSumLift Select ok");
        CHECK_TRUE(agg_lin->phys_plan.expr_tier == ExprExecTier::AotCompiled &&
                       agg_lin->phys_plan.aot_template == AotTemplateId::LinearSumLift &&
                       agg_lin->phys_plan.fallback_expr_tier == ExprExecTier::E3BytecodeVM,
                   "LinearSumLift selected with E3BytecodeVM fallback");
        shared_ptr<ExecNode> agg_tiny = MakeSyntheticGroupedAgg(305, 306, scan, 0u, 1u, 128ULL);
        PhysicalPlanSelectionReport rep_tiny;
        CHECK_TRUE(PhysicalPlanSelector::Select(*agg_tiny, in, rep_tiny), "AggTinyAlu Select ok");
        CHECK_TRUE(agg_tiny->phys_plan.expr_tier == ExprExecTier::AotCompiled &&
                       agg_tiny->phys_plan.aot_template == AotTemplateId::AggTinyAlu &&
                       agg_tiny->phys_plan.aot_gate_class == AotGateClass::ShapeOrEncodingOnly &&
                       agg_tiny->phys_plan.fallback_expr_tier == ExprExecTier::E3BytecodeVM,
                   "AggTinyAlu (Class A) selected even on UnverifiedEstimate");
        shared_ptr<ExecNode> agg_dict = MakeSyntheticGroupedAgg(307, 308, scan, 6u, 0u, 32ULL);
        PhysicalPlanSelectionReport rep_dict;
        CHECK_TRUE(PhysicalPlanSelector::Select(*agg_dict, in, rep_dict), "DictDomainLift Select ok");
        CHECK_TRUE(agg_dict->phys_plan.agg_strategy == AggStrategy::DictLiftedGrouped &&
                       agg_dict->phys_plan.expr_tier == ExprExecTier::AotCompiled &&
                       agg_dict->phys_plan.aot_template == AotTemplateId::DictDomainLift &&
                       agg_dict->phys_plan.data_feature_trust == DataFeatureTrust::StorageMetadataExact &&
                       agg_dict->phys_plan.fallback_expr_tier == ExprExecTier::E3BytecodeVM,
                   "DictDomainLift selected on StorageMetadataExact dict with E3 fallback");
    }

    // 8. E4 Microtile on I128 DECIMAL(38,2) >= 65536 rows
    {
        vector<unique_ptr<Expression>> args;
        args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::DECIMAL(38, 2), ColumnBinding(300, 7)));
        args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::DECIMAL(38, 2), ColumnBinding(300, 7)));
        const PhysicalNodePlan pp =
            run_proj_aot(MakeFuncExpr("+", LogicalType::DECIMAL(38, 2), std::move(args)),
                         100000ULL, AotTemplateId::None, ExprExecTier::E3BytecodeVM, "E4Microtile");
        CHECK_TRUE(pp.selected_variant == "expr.e4_microtile",
                   "DECIMAL(38,2) >= 65536 rows selects expr.e4_microtile");
    }

    // 9. Fail-closed forced_variant validation:
    //    - Unknown variant => UNKNOWN_PHYSICAL_VARIANT
    //    - Tier-2 specialization under Tier1Base => INELIGIBLE_FORCED_VARIANT
    //    - General Tier-1 variant under Tier1Base => succeeds
    {
        shared_ptr<ExecNode> scan = MakeSyntheticScan(310, 10000ULL, base_types);
        shared_ptr<ExecNode> topn = MakeSyntheticTopN(scan, 0u, 20);
        PhysicalSelectorInput in_unk; in_unk.hw = hw; in_unk.hw_explicit = true;
        in_unk.forced_variant = "nonexistent.variant_xyz";
        PhysicalPlanSelectionReport rep_unk;
        CHECK_TRUE(!PhysicalPlanSelector::Select(*topn, in_unk, rep_unk) && !rep_unk.ok &&
                       rep_unk.error == "UNKNOWN_PHYSICAL_VARIANT: nonexistent.variant_xyz",
                   "Unknown forced_variant fails closed: " + rep_unk.error);
        const char *kSpecVariants[4] = {"expr.tiny_alu", "sort.tiny_alu_topn", "expr.e5_jit", "agg.a0_tree_rle"};
        for (size_t i = 0u; i < 4u; ++i) {
            PhysicalSelectorInput in_bad; in_bad.hw = hw; in_bad.hw_explicit = true;
            in_bad.execution_tier = ExecutionTier::Tier1Base; in_bad.forced_variant = kSpecVariants[i];
            PhysicalPlanSelectionReport rep_bad;
            const std::string expected_err =
                std::string("INELIGIBLE_FORCED_VARIANT: ") + kSpecVariants[i] + " (disabled under Tier1Base)";
            CHECK_TRUE(!PhysicalPlanSelector::Select(*topn, in_bad, rep_bad) && !rep_bad.ok &&
                           rep_bad.error == expected_err,
                       "Forced spec under Tier1Base fails closed: got '" + rep_bad.error + "'");
        }
        PhysicalSelectorInput in_ok; in_ok.hw = hw; in_ok.hw_explicit = true;
        in_ok.execution_tier = ExecutionTier::Tier1Base; in_ok.forced_variant = "expr.e3_bytecode_vm";
        PhysicalPlanSelectionReport rep_ok;
        CHECK_TRUE(PhysicalPlanSelector::Select(*topn, in_ok, rep_ok) && rep_ok.ok,
                   "General Tier-1 forced_variant succeeds under Tier1Base");
    }
}

// ============================================================================
// Suite 8: <300 us Median Planning Latency, <0.5 ms VRAM Pre-Check Skip, & Morsel Sizing
// ============================================================================

void TestPlanningLatencyAndVramPrecheckAndMorselSizing() {
    const GpuHardwareCostProfile hw8 = MakeTestDiscreteGpuHw(8ULL);
    // 1. 100-iteration latency benchmark on realistic multi-join + filter + proj + agg + topn tree
    {
        vector<LogicalType> fact_types = {LogicalType::BIGINT, LogicalType::BIGINT, LogicalType::INTEGER, LogicalType::DOUBLE};
        vector<LogicalType> dim_types = {LogicalType::BIGINT, LogicalType::INTEGER};
        shared_ptr<ExecNode> fact = MakeSyntheticScan(400, 1000000ULL, fact_types);
        shared_ptr<ExecNode> dim1 = MakeSyntheticScan(401, 4096ULL, dim_types);
        shared_ptr<ExecNode> dim2 = MakeSyntheticScan(402, 8192ULL, dim_types);
        shared_ptr<ExecNode> f1 = make_shared_ptr<ExecNode>();
        f1->kind = ExecNodeKind::FILTER; f1->children.push_back(fact);
        f1->output_bindings = fact->output_bindings; f1->output_types = fact->output_types;
        f1->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::DOUBLE, fact->output_bindings[3]),
            make_uniq<BoundConstantExpression>(Value::DOUBLE(10.0))));
        shared_ptr<ExecNode> j1 = MakeSyntheticEquiJoin(JoinType::INNER, f1, dim1, 0u, 0u);
        shared_ptr<ExecNode> j2 = MakeSyntheticEquiJoin(JoinType::INNER, j1, dim2, 1u, 0u);
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(403, 404, j2, 2u, 0u, 1024ULL);
        shared_ptr<ExecNode> topn = MakeSyntheticTopN(agg, 1u, 25);
        PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true; in.execution_tier = ExecutionTier::Tier2Spec;
        for (int w = 0; w < 3; ++w) { PhysicalPlanSelectionReport warm; CHECK_TRUE(PhysicalPlanSelector::Select(*topn, in, warm), "warmup Select ok"); }
        std::vector<uint64_t> samples_us; samples_us.reserve(100u);
        for (int iter = 0; iter < 100; ++iter) {
            PhysicalPlanSelectionReport rep; CHECK_TRUE(PhysicalPlanSelector::Select(*topn, in, rep), "bench Select ok");
            samples_us.push_back(rep.total_planning_us);
        }
        std::sort(samples_us.begin(), samples_us.end());
        const uint64_t median_us = samples_us[samples_us.size() / 2u], p95_us = samples_us[(samples_us.size() * 95u) / 100u];
        std::cout << "[METRIC] physical_plan_selector_100x: median_planning_us=" << median_us << " p95_planning_us=" << p95_us << std::endl;
        CHECK_TRUE(median_us < 300ULL, "median planning_us < 300 us (got " + std::to_string(median_us) + " us)");
    }
    // 2. Giant Indivisible 1B-group Agg Breaker -> <0.5 ms VRAM pre-check skip!
    {
        vector<LogicalType> giant_types = {LogicalType::BIGINT, LogicalType::BIGINT};
        std::vector<ColumnStatSummary> giant_stats(2u);
        giant_stats[0].has_stats = true; giant_stats[0].has_distinct_count = true; giant_stats[0].distinct_count = 1000000000ULL;
        shared_ptr<ExecNode> giant_scan = MakeSyntheticScan(410, 1000000000ULL, giant_types, &giant_stats);
        shared_ptr<ExecNode> giant_agg = MakeSyntheticGroupedAgg(411, 412, giant_scan, 0u, 1u, 1000000000ULL);
        PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true; PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*giant_agg, in, rep), "Giant breaker Select ok");
        std::cout << "[METRIC] giant_1B_breaker_vram_precheck_us=" << rep.vram_precheck_us << std::endl;
        CHECK_TRUE(rep.skip_gpu_over_vram && giant_agg->phys_plan.skip_gpu_over_vram &&
                       rep.host_fallback_reason == "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET" &&
                       rep.telemetry.vram_precheck_skipped &&
                       rep.telemetry.host_fallback_reason == "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET" &&
                       rep.vram_precheck_us < 500ULL,
                   "Giant 1B-group Agg skips GPU < 500 us (got " + std::to_string(rep.vram_precheck_us) + " us)");
    }

    // 3. 1-Morsel Natural Degeneration vs RowGroup-Aligned Streaming Morsel Sizing
    {
        vector<LogicalType> scan_types;
        scan_types.push_back(LogicalType::BIGINT);
        scan_types.push_back(LogicalType::BIGINT);
        scan_types.push_back(LogicalType::DOUBLE);
        scan_types.push_back(LogicalType::DOUBLE);

        // Small plan (500K rows, ~16 MB << 65% of 6.4 GiB budget) => 1-morsel degeneration
        shared_ptr<ExecNode> small_scan = MakeSyntheticScan(420, 500000ULL, scan_types);
        PhysicalSelectorInput in_small;
        in_small.hw = hw8;
        in_small.hw_explicit = true;
        PhysicalPlanSelectionReport rep_small;
        CHECK_TRUE(PhysicalPlanSelector::Select(*small_scan, in_small, rep_small),
                   "Small scan Select ok");
        CHECK_TRUE(!rep_small.use_morsel_streaming && !small_scan->phys_plan.use_morsel_streaming,
                   "1-morsel natural degeneration: use_morsel_streaming == false");
        CHECK_TRUE(rep_small.recommended_initial_morsel_rows == 500000ULL &&
                       small_scan->phys_plan.initial_morsel_rows == 500000ULL,
                   "1-morsel natural degeneration: initial_morsel_rows == est_rows (500,000)");

        // Large plan (200M rows * 32 B = 6.4 GB > 65% of 4 GiB live budget) => streaming morsels
        shared_ptr<ExecNode> big_scan = MakeSyntheticScan(421, 200000000ULL, scan_types);
        PhysicalSelectorInput in_big;
        in_big.hw = hw8;
        in_big.hw_explicit = true;
        in_big.live_vram_budget_bytes = 4ULL << 30; // 4 GiB budget
        PhysicalPlanSelectionReport rep_big;
        CHECK_TRUE(PhysicalPlanSelector::Select(*big_scan, in_big, rep_big),
                   "Large scan Select ok");
        CHECK_TRUE(!rep_big.skip_gpu_over_vram,
                   "Pure streaming scan does not skip GPU");
        CHECK_TRUE(rep_big.use_morsel_streaming && big_scan->phys_plan.use_morsel_streaming,
                   "Large scan enables morsel streaming");
        CHECK_TRUE(rep_big.recommended_initial_morsel_rows >= 2097152ULL &&
                       rep_big.recommended_initial_morsel_rows <= 8388608ULL,
                   "Streaming morsel rows in [2M..8M] (got " +
                       std::to_string(rep_big.recommended_initial_morsel_rows) + ")");
        CHECK_TRUE((rep_big.recommended_initial_morsel_rows % 122880ULL) == 0ULL,
                   "Streaming morsel rows aligned to 122,880 RowGroup multiple");
    }
}

// ============================================================================
// Suite 9: AqeFallbackPolicy, OptimizerPipeline End-to-End, & White-Box JSON
// ============================================================================

void TestAqePolicyOptimizerPipelineAndWhiteBoxJson() {
    const GpuHardwareCostProfile hw = MakeTestDiscreteGpuHw(8ULL);
    // 1. AqeFallbackPolicy validation: allow_side_swap true ONLY for INNER / CROSS; Tier1Base vs Tier2Spec.
    {
        vector<LogicalType> t = {LogicalType::BIGINT, LogicalType::INTEGER};
        const JoinType join_types[6] = {JoinType::INNER, JoinType::OUTER, JoinType::LEFT, JoinType::RIGHT, JoinType::SEMI, JoinType::ANTI};
        for (size_t i = 0u; i < 6u; ++i) {
            auto l = MakeSyntheticScan(500, 100000ULL, t), r = MakeSyntheticScan(501, 5000ULL, t);
            auto j = MakeSyntheticEquiJoin(join_types[i], l, r);
            PhysicalSelectorInput in_t2; in_t2.hw = hw; in_t2.hw_explicit = true; in_t2.execution_tier = ExecutionTier::Tier2Spec;
            PhysicalPlanSelectionReport rep_t2;
            CHECK_TRUE(PhysicalPlanSelector::Select(*j, in_t2, rep_t2), "Join AQE T2 Select ok");
            const bool expect_swap = (join_types[i] == JoinType::INNER);
            CHECK_TRUE(j->phys_plan.aqe_fallback.allow_side_swap == expect_swap, "allow_side_swap true ONLY for INNER/CROSS");
            PhysicalSelectorInput in_t1; in_t1.hw = hw; in_t1.hw_explicit = true; in_t1.execution_tier = ExecutionTier::Tier1Base;
            PhysicalPlanSelectionReport rep_t1;
            CHECK_TRUE(PhysicalPlanSelector::Select(*j, in_t1, rep_t1), "Join AQE T1 Select ok");
            CHECK_TRUE(j->phys_plan.aqe_fallback.allow_side_swap == expect_swap && !j->phys_plan.aqe_fallback.allow_runtime_sip,
                       "Tier1Base swap invariant & unfiltered L2 build suppresses runtime SIP");
            for (size_t s = 0u; s < j->phys_plan.aqe_fallback.allowed_join_strategies.size(); ++s) {
                const JoinStrategy js = j->phys_plan.aqe_fallback.allowed_join_strategies[s];
                CHECK_TRUE(js != JoinStrategy::HashJoinZeroMatStar,
                           "Tier1Base allowed_join_strategies excludes HashJoinZeroMatStar");
            }
        }
        auto l = MakeSyntheticScan(502, 100000ULL, t), r = MakeSyntheticScan(503, 500ULL, t), cp = make_shared_ptr<ExecNode>();
        cp->kind = ExecNodeKind::CROSS_PRODUCT; cp->children.push_back(l); cp->children.push_back(r);
        cp->output_bindings = l->output_bindings; cp->output_types = l->output_types;
        for (size_t i = 0u; i < r->output_bindings.size(); ++i) {
            cp->output_bindings.push_back(r->output_bindings[i]); cp->output_types.push_back(r->output_types[i]);
        }
        PhysicalSelectorInput in_cp; in_cp.hw = hw; in_cp.hw_explicit = true; PhysicalPlanSelectionReport rep_cp;
        CHECK_TRUE(PhysicalPlanSelector::Select(*cp, in_cp, rep_cp) && cp->phys_plan.aqe_fallback.allow_side_swap,
                   "CROSS_PRODUCT sets allow_side_swap == true");
    }
    // 2. OptimizerPipeline::RunFull end-to-end orchestration + RuntimeStatsCache feedback sink
    {
        DuckDB db(nullptr); LoadTenzzaStatic(db); Connection con(db); con.Query("SET tenzza_execution_mode = 'duckdb'");
        CHECK_TRUE(!con.Query("CREATE TABLE pipe_tbl AS SELECT i::BIGINT AS id, (i % 16)::INTEGER AS grp, "
                              "(i * 3)::BIGINT AS val, 'tag_' || (i % 8)::VARCHAR AS lbl FROM range(2000) t(i)")->HasError(),
                   "create pipe_tbl");
        con.BeginTransaction();
        Parser parser; parser.ParseQuery("SELECT grp, COUNT(*) AS cnt, SUM(val) AS s_val "
                                         "FROM pipe_tbl WHERE len(lbl) > 2 GROUP BY grp ORDER BY s_val DESC LIMIT 5");
        Planner planner(*con.context); planner.CreatePlan(std::move(parser.statements[0]));
        unique_ptr<LogicalOperator> plan = std::move(planner.plan);
        Optimizer optimizer(*planner.binder, *con.context); plan = optimizer.Optimize(std::move(plan));
        RuntimeStatsCache rt_cache(64u);
        OptimizerPipelineConfig cfg; cfg.hw = hw; cfg.hw_explicit = true; cfg.execution_tier = ExecutionTier::Tier2Spec;
        cfg.runtime_stats_cache = &rt_cache; cfg.stats_feedback_sink = &rt_cache;
        shared_ptr<ExecNode> exec_root; OptimizerPipelineResult pipe_res;
        const bool ok = OptimizerPipeline::RunFull(*con.context, plan, cfg, exec_root, pipe_res);
        con.Commit();
        CHECK_TRUE(ok && pipe_res.ok && exec_root != nullptr, "OptimizerPipeline::RunFull succeeded end-to-end");
        CHECK_TRUE(pipe_res.physical_report.pipeline_graph.stats_feedback_sink == &rt_cache &&
                       pipe_res.combined_telemetry.planning_us > 0ULL && !pipe_res.combined_telemetry.stages.empty(),
                   "GpuPipelineGraph sink + telemetry planning_us & stages populated");
        InsertionOrderPreservingMap<string> explain_params;
        FormatLogicalFragmentExplainParams(pipe_res.combined_telemetry, explain_params);
        CHECK_TRUE(explain_params["execution_tier"] == "Tier2Spec" && !explain_params["planning_us"].empty() &&
                       !explain_params["stages"].empty(), "FormatLogicalFragmentExplainParams emits required fields");
        // 3. FormatGpuProfileJson() emits ALL AC-M2.3 fields + ALL white-box keys!
        GpuProfileSnapshot snap; snap.valid = true; snap.schema_version = 1u; snap.total_ms = 1.25;
        snap.peak_scratch_bytes = 65536ULL; snap.spill_bytes = 0ULL;
        TenzzaProfilerNodeRecord nrec; std::memset(&nrec, 0, sizeof(nrec));
        nrec.node_id = 1u; nrec.parent_node_id = 0u;
        std::snprintf(nrec.op_name, sizeof(nrec.op_name), "AGGREGATE");
        std::snprintf(nrec.chosen_variant, sizeof(nrec.chosen_variant), "agg.a1_smem_direct");
        nrec.rows_in = 2000ULL; nrec.rows_out = 16ULL; nrec.est_ndv = 16ULL; nrec.actual_ndv = 16ULL;
        snap.nodes.push_back(nrec);
        snap.plan_telemetry = pipe_res.combined_telemetry; snap.plan_telemetry.disabled_rules = "DictPropagation";
        AqeTriggerRecord trig; trig.stage_id = 1u; trig.trigger_kind = "card_misest";
        trig.from_strategy = "HashGroupedGlobal"; trig.to_strategy = "HashGroupedPartitioned";
        trig.estimated_rows = 16ULL; trig.actual_rows = 200000ULL; trig.reason = "ndv_exceeded_l2_threshold";
        snap.aqe_triggers.push_back(trig); snap.host_fallback_reasons.push_back("NONE_TEST_MARKER");
        const std::string json = FormatGpuProfileJson(snap);
        const char *kRequiredKeys[14] = {
            "\"schema_version\":1", "\"total_ms\":", "\"peak_scratch_bytes\":65536", "\"spill_bytes\":0",
            "\"nodes\":[", "\"execution_tier\":\"Tier2Spec\"", "\"planning_us\":", "\"disabled_rules\":[\"DictPropagation\"]",
            "\"fired_rules\":[", "\"vram_precheck_skipped\":false", "\"vram_precheck_us\":", "\"stages\":[",
            "\"aqe_triggers\":[", "\"host_fallback_reasons\":[\"NONE_TEST_MARKER\"]",
        };
        for (size_t k = 0u; k < 14u; ++k) {
            CHECK_TRUE(json.find(kRequiredKeys[k]) != std::string::npos,
                       std::string("FormatGpuProfileJson missing required key: ") + kRequiredKeys[k]);
        }
        const std::string compact = FormatGpuProfileCompactSummary(snap);
        CHECK_TRUE(compact.find("tier=Tier2Spec") != std::string::npos && compact.find("aqe=1") != std::string::npos &&
                       compact.find("AGGREGATE") != std::string::npos,
                   "FormatGpuProfileCompactSummary includes white-box & node summary: " + compact);
    }
}


// ============================================================================
// Suite 10: Review Regression Suite (P1-1..P1-5 + P2-2/P2-3/P2-5)
// ============================================================================

void TestReviewRegressionsP1AndP2() {
    const GpuHardwareCostProfile hw8 = MakeTestDiscreteGpuHw(8ULL);

    vector<LogicalType> kv_types;
    kv_types.push_back(LogicalType::BIGINT);
    kv_types.push_back(LogicalType::INTEGER);

    // P1-1: Explicit ExecutionTier::Tier1Base preserved even when client_ctx has DS=false
    {
        DuckDB db(nullptr); LoadTenzzaStatic(db); Connection con(db); con.Query("SET tenzza_execution_mode = 'duckdb'");
        CHECK_TRUE(!con.Query("SET tenzza_disable_specializations = false")->HasError(), "P1-1: set DS=false");
        shared_ptr<ExecNode> scan = MakeSyntheticScan(600, 10000ULL, kv_types);
        shared_ptr<ExecNode> tn = MakeSyntheticTopN(scan, 0u, 20);
        PhysicalSelectorInput in; in.client_ctx = con.context.get(); in.hw = hw8; in.hw_explicit = true;
        in.execution_tier = ExecutionTier::Tier1Base;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*tn, in, rep) && rep.ok, "P1-1: Select ok");
        CHECK_TRUE(rep.effective_tier == ExecutionTier::Tier1Base, "P1-1: Tier1Base preserved");
        CHECK_TRUE(tn->phys_plan.set_disable_spec_expr_flag &&
                       tn->phys_plan.sort_strategy == SortStrategy::TopNHeapOrPartial,
                   "P1-1: Tier1Base enforced on TopN");
    }

    // P1-2: JoinType::SEMI NEVER sets swap_join_sides = true
    {
        shared_ptr<ExecNode> small_lhs = MakeSyntheticScan(601, 500ULL, kv_types), large_rhs = MakeSyntheticScan(602, 500000ULL, kv_types);
        shared_ptr<ExecNode> semi = MakeSyntheticEquiJoin(JoinType::SEMI, small_lhs, large_rhs);
        PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true; PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*semi, in, rep) && rep.ok, "P1-2: SEMI Select ok");
        CHECK_TRUE(!semi->phys_plan.swap_join_sides && rep.joins_swapped == 0u, "P1-2: SEMI never swaps");
    }
    // P1-3: disabled_rules = {"DictPropagation"} zeroes opt_dict_output_mask & dict_meta
    {
        vector<LogicalType> str_types; str_types.push_back(LogicalType::VARCHAR); str_types.push_back(LogicalType::BIGINT);
        shared_ptr<ExecNode> scan = MakeSyntheticScan(603, 50000ULL, str_types), agg = MakeSyntheticGroupedAgg(604, 605, scan, 0u, 1u, 32ULL);
        PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true; in.execution_tier = ExecutionTier::Tier2Spec;
        in.disabled_rules.push_back("DictPropagation");
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*agg, in, rep) && rep.ok, "P1-3: Select ok");
        CHECK_TRUE(scan->opt_dict_output_mask == 0ULL && scan->phys_plan.dict_meta.dict_output_mask == 0ULL &&
                       agg->opt_dict_output_mask == 0ULL && agg->phys_plan.dict_meta.dict_output_mask == 0ULL &&
                       !agg->phys_plan.dict_meta.can_lift_agg_on_codes && rep.dict_demand_nodes_annotated == 0u,
                   "P1-3: DictPropagation disabled zeroes all dict masks & annotations");
    }

    // P1-4 + P2-3: Valid forced_variant steering across agg, sort, join, and expr-on-agg
    {
        shared_ptr<ExecNode> fact = MakeSyntheticScan(610, 500000ULL, kv_types), dim = MakeSyntheticScan(611, 2000ULL, kv_types);
        shared_ptr<ExecNode> j = MakeSyntheticEquiJoin(JoinType::INNER, fact, dim);
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(612, 613, j, 1u, 0u, 64ULL);
        shared_ptr<ExecNode> tn = MakeSyntheticTopN(agg, 1u, 50);
        auto run_forced = [&](const std::string &fv) {
            PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true;
            in.execution_tier = ExecutionTier::Tier2Spec; in.forced_variant = fv;
            PhysicalPlanSelectionReport rep;
            CHECK_TRUE(PhysicalPlanSelector::Select(*tn, in, rep) && rep.ok, "P1-4: fv=" + fv);
        };
        run_forced("agg.a4_global_hash");
        CHECK_TRUE(agg->phys_plan.selected_variant == "agg.a4_global_hash" && agg->phys_plan.agg_strategy == AggStrategy::HashGroupedGlobal, "P1-4: a4");
        run_forced("agg.a5_radix_partitioned");
        CHECK_TRUE(agg->phys_plan.selected_variant == "agg.a5_radix_partitioned" && agg->phys_plan.agg_strategy == AggStrategy::HashGroupedPartitioned, "P1-4: a5");
        run_forced("sort.v2_topn_gpu");
        CHECK_TRUE(tn->phys_plan.selected_variant == "sort.v2_topn_gpu" && tn->phys_plan.sort_strategy == SortStrategy::TopNHeapOrPartial && tn->phys_plan.aot_template == AotTemplateId::None, "P1-4: topn");
        run_forced("join.j2_chained");
        CHECK_TRUE(j->phys_plan.selected_variant == "join.j2_chained" && !j->phys_plan.use_sip_bloom && !j->opt_prefer_sip_pushdown, "P1-4: j2");
        run_forced("expr.e3_bytecode_vm");
        CHECK_TRUE(agg->phys_plan.expr_tier == ExprExecTier::E3BytecodeVM && agg->phys_plan.aot_template == AotTemplateId::None, "P1-4: e3");
    }
    // P1-5a: 10K-build x 100M-probe RIGHT join MUST NOT be falsely skipped
    {
        shared_ptr<ExecNode> sb = MakeSyntheticScan(620, 10000ULL, kv_types), hp = MakeSyntheticScan(621, 100000000ULL, kv_types);
        shared_ptr<ExecNode> rj = MakeSyntheticEquiJoin(JoinType::RIGHT, sb, hp);
        PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true; PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*rj, in, rep) && rep.ok && !rep.skip_gpu_over_vram && !rj->phys_plan.skip_gpu_over_vram, "P1-5a: RIGHT join not skipped");
    }
    // P1-5b: Partitioned WINDOW -> ScratchPartitioned (not skipped); global WINDOW -> skipped
    {
        shared_ptr<ExecNode> scan = MakeSyntheticScan(622, 25000000ULL, kv_types);
        shared_ptr<ExecNode> win_part = make_shared_ptr<ExecNode>();
        win_part->kind = ExecNodeKind::WINDOW; win_part->children.push_back(scan);
        win_part->output_bindings = scan->output_bindings; win_part->output_bindings.push_back(ColumnBinding(623, 0));
        win_part->output_types = scan->output_types; win_part->output_types.push_back(LogicalType::BIGINT);
        unique_ptr<BoundWindowExpression> bw_part = make_uniq<BoundWindowExpression>(ExpressionType::WINDOW_ROW_NUMBER, LogicalType::BIGINT, nullptr, nullptr);
        bw_part->partitions.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, scan->output_bindings[1]));
        win_part->expressions.push_back(std::move(bw_part));
        PhysicalSelectorInput in_w; in_w.hw = hw8; in_w.hw_explicit = true; in_w.live_vram_budget_bytes = 1ULL << 30;
        PhysicalPlanSelectionReport rep_wp;
        CHECK_TRUE(PhysicalPlanSelector::Select(*win_part, in_w, rep_wp) && rep_wp.ok &&
                       win_part->phys_plan.window_strategy == WindowStrategy::ScratchPartitioned && !rep_wp.skip_gpu_over_vram, "P1-5b: partitioned WINDOW ok");
        shared_ptr<ExecNode> win_glob = make_shared_ptr<ExecNode>();
        win_glob->kind = ExecNodeKind::WINDOW; win_glob->children.push_back(scan);
        win_glob->output_bindings = win_part->output_bindings; win_glob->output_types = win_part->output_types;
        win_glob->expressions.push_back(make_uniq<BoundWindowExpression>(ExpressionType::WINDOW_ROW_NUMBER, LogicalType::BIGINT, nullptr, nullptr));
        PhysicalPlanSelectionReport rep_wg;
        CHECK_TRUE(PhysicalPlanSelector::Select(*win_glob, in_w, rep_wg) && rep_wg.ok &&
                       rep_wg.skip_gpu_over_vram && rep_wg.host_fallback_reason == "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET", "P1-5b: global WINDOW skipped");
    }
    // P1-5c: Tight 512 MiB budget on wide-row scan (256 B/row) NOT clamped up above budget_rows
    {
        vector<LogicalType> wide_types(32u, LogicalType::BIGINT);
        shared_ptr<ExecNode> wide_scan = MakeSyntheticScan(625, 20000000ULL, wide_types);
        PhysicalSelectorInput in_tight; in_tight.hw = hw8; in_tight.hw_explicit = true; in_tight.live_vram_budget_bytes = 512ULL << 20;
        PhysicalPlanSelectionReport rep_tight;
        const uint64_t expected_budget_rows = (512ULL << 20) / (4ULL * 256ULL);
        CHECK_TRUE(PhysicalPlanSelector::Select(*wide_scan, in_tight, rep_tight) && rep_tight.ok &&
                       rep_tight.use_morsel_streaming && rep_tight.recommended_initial_morsel_rows >= 122880ULL &&
                       rep_tight.recommended_initial_morsel_rows <= expected_budget_rows &&
                       (rep_tight.recommended_initial_morsel_rows % 122880ULL) == 0ULL, "P1-5c: tight-VRAM morsel aligned");
    }
    // P2-5: FormatLogicalFragmentExplainParams emits host_fallback_reason even without vram skip
    {
        PlanningTelemetry pt; pt.vram_precheck_skipped = false; pt.host_fallback_reason = "UNSUPPORTED_OP_FALLBACK";
        InsertionOrderPreservingMap<string> m; FormatLogicalFragmentExplainParams(pt, m);
        CHECK_TRUE(m["host_fallback_reason"] == "UNSUPPORTED_OP_FALLBACK", "P2-5: host_fallback_reason emitted");
    }

    // S-4F1b-1: Default OptimizerPipeline wires RuntimeStatsCache::Instance() for BOTH write & read
    {
        RuntimeStatsCache::Instance().Clear();
        DuckDB db(nullptr); LoadTenzzaStatic(db); Connection con(db); con.Query("SET tenzza_execution_mode = 'duckdb'");
        CHECK_TRUE(!con.Query("CREATE TABLE aqe_fb_t(k INT, v BIGINT)")->HasError(), "aqe_fb create");
        CHECK_TRUE(!con.Query("INSERT INTO aqe_fb_t SELECT (i % 16)::INT, i::BIGINT FROM range(0, 2000) t(i)")->HasError(), "aqe_fb insert");
        auto run_once = [&](shared_ptr<ExecNode> &out_root, OptimizerPipelineResult &out_res) {
            con.BeginTransaction(); Parser parser; parser.ParseQuery("SELECT k, SUM(v) FROM aqe_fb_t GROUP BY k");
            Planner planner(*con.context); planner.CreatePlan(std::move(parser.statements[0]));
            unique_ptr<LogicalOperator> plan = std::move(planner.plan);
            OptimizerPipelineConfig cfg; cfg.hw = hw8; cfg.hw_explicit = true;
            const bool ok = OptimizerPipeline::RunFull(*con.context, plan, cfg, out_root, out_res);
            con.Commit(); CHECK_TRUE(ok && out_res.ok && out_root != nullptr, "aqe_fb RunFull ok");
        };
        shared_ptr<ExecNode> r1, r2; OptimizerPipelineResult p1, p2; run_once(r1, p1);
        const ExecNode *a1 = (r1->kind == ExecNodeKind::PROJECTION && !r1->children.empty()) ? r1->children[0].get() : r1.get();
        CHECK_TRUE(a1 && a1->kind == ExecNodeKind::AGGREGATE && !a1->est_stats.from_runtime_aqe, "aqe_fb run1 static");
        CHECK_TRUE(p1.physical_report.pipeline_graph.stats_feedback_sink == &RuntimeStatsCache::Instance(), "aqe_fb default sink");
        ObservedBreakerStats obs; obs.actual_rows = 600000ULL; obs.actual_ndv = 600000ULL;
        p1.physical_report.pipeline_graph.stats_feedback_sink->RecordObservedBreakerStats(
            BreakerStatsKey(a1->est_stats.source_table_hash, a1->est_stats.source_committed_epoch, a1->est_stats.stage_fingerprint), obs);
        run_once(r2, p2);
        const ExecNode *a2 = (r2->kind == ExecNodeKind::PROJECTION && !r2->children.empty()) ? r2->children[0].get() : r2.get();
        CHECK_TRUE(a2 && a2->est_stats.from_runtime_aqe && a2->est_stats.est_ndv == 600000ULL &&
                       a2->phys_plan.agg_strategy == AggStrategy::HashGroupedPartitioned &&
                       a2->phys_plan.distribution_policy == "radix_partitioned_a5" &&
                       a2->phys_plan.unified_cost_selected_ms > 0.0,
                   "aqe_fb run2 escalates A5 with unified cost & distribution_policy");
        RuntimeStatsCache::Instance().Clear();
    }
    // S-4F1b-2 + Wave 2: Retired StarJoinAgg/ZeroMatStar always stays materialized with valid unified cost & taxonomy
    {
        vector<LogicalType> f_types(2u, LogicalType::BIGINT), d_str_types;
        d_str_types.push_back(LogicalType::BIGINT); d_str_types.push_back(LogicalType::VARCHAR);
        auto check_star = [&](const vector<LogicalType> &d_types, size_t grp_idx, bool exact_dim_rows, const char *lbl) {
            shared_ptr<ExecNode> fact = MakeSyntheticScan(640, 2000000ULL, f_types), dim = MakeSyntheticScan(641, 365ULL, d_types);
            if (exact_dim_rows) { dim->est_stats.populated = true; dim->est_stats.row_count_trust = DataFeatureTrust::StorageMetadataExact; dim->est_stats.exact_row_upper_bound = 365ULL; }
            shared_ptr<ExecNode> j = MakeSyntheticEquiJoin(JoinType::INNER, fact, dim);
            shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(642, 643, j, grp_idx, 1u, 100ULL);
            PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true; PhysicalPlanSelectionReport rep;
            CHECK_TRUE(PhysicalPlanSelector::Select(*agg, in, rep) && rep.ok, std::string(lbl) + " ok");
            CHECK_TRUE(!agg->opt_prefer_zeromat_star &&
                           j->phys_plan.join_strategy != JoinStrategy::HashJoinZeroMatStar &&
                           j->phys_plan.join_dispatch != JoinDispatchKind::ZeroMatStar &&
                           agg->phys_plan.agg_dispatch != AggDispatchKind::StarJoinAgg &&
                           agg->phys_plan.fusion_kind != FusionBoundaryPlanKind::JoinProbeExprAgg,
                       std::string(lbl) + " retired ZeroMat/StarJoinAgg never selected");
            CHECK_TRUE(agg->phys_plan.unified_cost_selected_ms > 0.0 &&
                           agg->phys_plan.unified_cost_selected_ms < agg->phys_plan.unified_cost_alt_ms &&
                           !agg->phys_plan.shape_encoding_policy.empty() &&
                           !agg->phys_plan.distribution_policy.empty(),
                       std::string(lbl) + " Wave2 unified cost & taxonomy");
        };
        check_star(f_types, 1u, true, "S-4F1b: fact-table GROUP BY stays materialized");
        check_star(f_types, 3u, false, "ZT-01: unverified dim-key GROUP BY stays materialized");
        check_star(f_types, 3u, true, "S-4F1b: bounded fixed dim-key stays materialized (ZeroMat retired)");
        check_star(d_str_types, 3u, true, "S-4F1b: VARCHAR dim-key GROUP BY stays materialized");
    }
    // S-4F1b-3 + Wave 2: DIRECT_STORAGE_SCAN SIP unified latency-cost comparison & conservative gating
    {
        auto check_ds_sip = [&](bool with_ds_filter, bool exact_build_rows, bool expect_sip, const char *lbl) {
            vector<LogicalType> t2(2u, LogicalType::BIGINT);
            shared_ptr<ExecNode> probe = MakeSyntheticScan(644, 2000000ULL, t2), build = MakeSyntheticScan(645, 10000ULL, t2);
            build->kind = ExecNodeKind::DIRECT_STORAGE_SCAN; build->table_filters.reset();
            if (exact_build_rows) { build->est_stats.populated = true; build->est_stats.row_count_trust = DataFeatureTrust::StorageMetadataExact; build->est_stats.exact_row_upper_bound = 10000ULL; }
            if (with_ds_filter) {
                build->direct_storage.table_filters = make_uniq<TableFilterSet>();
                build->direct_storage.table_filters->PushFilter(
                    ColumnIndex(0), make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, Value::BIGINT(7)));
            }
            shared_ptr<ExecNode> j = MakeSyntheticEquiJoin(JoinType::INNER, probe, build);
            PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true; PhysicalPlanSelectionReport rep;
            CHECK_TRUE(PhysicalPlanSelector::Select(*j, in, rep) && rep.ok, std::string(lbl) + " ok");
            CHECK_TRUE(j->phys_plan.use_sip_bloom == expect_sip &&
                           j->phys_plan.unified_cost_selected_ms > 0.0, lbl);
            if (exact_build_rows) {
                CHECK_TRUE(j->phys_plan.aqe_fallback.allow_runtime_sip == expect_sip &&
                               j->phys_plan.unified_cost_selected_ms < j->phys_plan.unified_cost_alt_ms &&
                               j->phys_plan.distribution_policy == (expect_sip ? "sip_bloom_filtered" : "sip_suppressed_unfiltered_l2"), lbl);
            }
        };
        check_ds_sip(true, false, false, "ZT-01: unverified DIRECT_STORAGE_SCAN refuses static SIP");
        check_ds_sip(true, true, true, "S-4F1b: StorageMetadataExact filtered DIRECT_STORAGE_SCAN enables SIP");
        check_ds_sip(false, true, false, "S-4F1b: unfiltered L2 DIRECT_STORAGE_SCAN suppresses SIP");
    }
}

// ============================================================================
// Suite 11: ZT-01 IR Dispatch Enums, Conservative AOT Gate, & 6-Layer Attribution
// ============================================================================

void TestZt01ConservativeAotGateAndAttribution() {
    const GpuHardwareCostProfile hw8 = MakeTestDiscreteGpuHw(8ULL);
    PhysicalSelectorInput in; in.hw = hw8; in.hw_explicit = true; in.execution_tier = ExecutionTier::Tier2Spec;
    auto mk_flt = [](const shared_ptr<ExecNode> &ch, size_t ci, ExpressionType cmp, int64_t v) {
        auto f = make_shared_ptr<ExecNode>(); f->kind = ExecNodeKind::FILTER; f->children.push_back(ch);
        f->output_bindings = ch->output_bindings; f->output_types = ch->output_types;
        f->expressions.push_back(make_uniq<BoundComparisonExpression>(cmp,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ch->output_bindings[ci]),
            make_uniq<BoundConstantExpression>(Value::BIGINT(v))));
        return f;
    };

    // 1. Class-A ShapeOrEncodingOnly AOT (AggTinyAlu) activates on UnverifiedEstimate; A1 refuses.
    {
        vector<LogicalType> t2 = {LogicalType::INTEGER, LogicalType::BIGINT};
        auto scan = MakeSyntheticScan(700, 100000ULL, t2), agg = MakeSyntheticGroupedAgg(701, 702, scan, 0u, 1u, 32ULL);
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(*agg, in, rep) && rep.ok &&
                       agg->phys_plan.aot_template == AotTemplateId::AggTinyAlu &&
                       agg->phys_plan.aot_gate_class == AotGateClass::ShapeOrEncodingOnly &&
                       agg->phys_plan.data_feature_trust == DataFeatureTrust::UnverifiedEstimate &&
                       agg->phys_plan.selected_variant == "agg.a4_global_hash" &&
                       agg->phys_plan.agg_dispatch == AggDispatchKind::FusedExprAgg,
                   "ZT-01: AggTinyAlu activates on UnverifiedEstimate while A1 refuses");
    }
    // 2. Class-B A1 SMEM activates on HardDomainBound (TINYINT post-FILTER / BOOL), StorageMetadataExact dict, & BuildSideMeasured.
    {
        vector<LogicalType> tiny_t = {LogicalType::TINYINT, LogicalType::BIGINT}, bool_t = {LogicalType::BOOLEAN, LogicalType::BIGINT},
                            v_t = {LogicalType::VARCHAR, LogicalType::BIGINT}, i_t = {LogicalType::INTEGER, LogicalType::BIGINT};
        auto s_tiny = MakeSyntheticScan(710, 500000ULL, tiny_t), f_tiny = mk_flt(s_tiny, 1u, ExpressionType::COMPARE_GREATERTHAN, 0);
        auto a_tiny = MakeSyntheticGroupedAgg(711, 712, f_tiny, 0u, 1u, 128ULL);
        PhysicalPlanSelectionReport r_tiny, r_bool, r_dict, r_aqe;
        CHECK_TRUE(PhysicalPlanSelector::Select(*a_tiny, in, r_tiny) && r_tiny.ok &&
                       a_tiny->phys_plan.selected_variant == "agg.a1_smem_direct" &&
                       a_tiny->phys_plan.aot_gate_class == AotGateClass::DataFeatureDependent &&
                       a_tiny->phys_plan.data_feature_trust == DataFeatureTrust::HardDomainBound,
                   "ZT-01: HardDomainBound TINYINT post-FILTER enables A1");
        auto s_bool = MakeSyntheticScan(713, 500000ULL, bool_t), a_bool = MakeSyntheticGroupedAgg(714, 715, s_bool, 0u, 1u, 2ULL);
        CHECK_TRUE(PhysicalPlanSelector::Select(*a_bool, in, r_bool) && r_bool.ok &&
                       a_bool->phys_plan.selected_variant == "agg.a1_smem_direct" &&
                       a_bool->phys_plan.data_feature_trust == DataFeatureTrust::HardDomainBound,
                   "ZT-01: HardDomainBound BOOL enables A1");
        std::vector<ColumnStatSummary> ds(2u);
        ds[0].has_stats = true; ds[0].is_dict_encoded_hint = true; ds[0].has_exact_storage_dict_bound = true;
        ds[0].exact_storage_dict_size = 64ULL; ds[0].has_distinct_count = true; ds[0].distinct_count = 64ULL;
        ds[0].exact_ndv_upper_bound = 64ULL; ds[0].ndv_trust = DataFeatureTrust::StorageMetadataExact;
        auto s_dict = MakeSyntheticScan(716, 500000ULL, v_t, &ds), a_dict = MakeSyntheticGroupedAgg(717, 718, s_dict, 0u, 1u, 64ULL);
        CHECK_TRUE(PhysicalPlanSelector::Select(*a_dict, in, r_dict) && r_dict.ok &&
                       a_dict->phys_plan.selected_variant == "agg.a1_smem_direct" &&
                       a_dict->phys_plan.agg_dispatch == AggDispatchKind::DictLiftedAgg &&
                       a_dict->phys_plan.aot_gate_class == AotGateClass::DataFeatureDependent &&
                       a_dict->phys_plan.data_feature_trust == DataFeatureTrust::StorageMetadataExact,
                   "ZT-01: StorageMetadataExact dict enables DictLiftedAgg + A1");
        auto s_aqe = MakeSyntheticScan(719, 500000ULL, i_t);
        s_aqe->est_stats.source_table_hash = 0x7777ULL; s_aqe->est_stats.source_committed_epoch = 1ULL;
        auto a_aqe = MakeSyntheticGroupedAgg(720, 721, s_aqe, 0u, 1u, 32ULL);
        RuntimeStatsCache rt(16u); ColumnStatsProvider prov; PropagatePlanStats(nullptr, *a_aqe, prov, rt);
        ObservedBreakerStats obs; obs.actual_rows = 32ULL; obs.actual_ndv = 32ULL;
        rt.RecordObservedBreakerStats(BreakerStatsKey(0x7777ULL, 1ULL, a_aqe->est_stats.stage_fingerprint), obs);
        PhysicalSelectorInput in_aqe = in; in_aqe.runtime_stats_cache = &rt;
        CHECK_TRUE(PhysicalPlanSelector::Select(*a_aqe, in_aqe, r_aqe) && r_aqe.ok &&
                       a_aqe->phys_plan.selected_variant == "agg.a1_smem_direct" &&
                       a_aqe->phys_plan.aot_gate_class == AotGateClass::DataFeatureDependent &&
                       a_aqe->phys_plan.data_feature_trust == DataFeatureTrust::BuildSideMeasured,
                   "ZT-01: BuildSideMeasured enables A1");
    }
    // 3. Serialization, OwnerTag, PhysicalExprPlan IR, & P2-1 empty-JSON/escaping fix.
    {
        vector<LogicalType> tiny_t = {LogicalType::TINYINT, LogicalType::BIGINT};
        auto sc = MakeSyntheticScan(730, 500000ULL, tiny_t), ag = MakeSyntheticGroupedAgg(731, 732, sc, 0u, 1u, 64ULL);
        PhysicalPlanSelectionReport rep; CHECK_TRUE(PhysicalPlanSelector::Select(*ag, in, rep) && rep.ok, "ZT-01 JSON ok");
        const std::string ej = SerializeExecNodePlanJson(*ag);
        CHECK_TRUE(ej.find("\"agg_dispatch\":") != std::string::npos &&
                       ej.find("\"aot_gate_class\":\"DataFeatureDependent\"") != std::string::npos &&
                       ej.find("\"data_feature_trust\":\"HardDomainBound\"") != std::string::npos &&
                       ej.find("\"owner_component\":\"[OWNER:OPTIMIZER_ROUTE]\"") != std::string::npos,
                   "ZT-01: SerializeExecNodePlanJson fields ok");
        PlanAttributionMeta am; MergePlanAttributionFromNode(am, *ag);
        const std::string pj = AugmentProfileJsonWithAttribution(EmptyGpuProfileJson(), am);
        CHECK_TRUE(pj.find("\"aot_gate_class\":\"DataFeatureDependent\"") != std::string::npos &&
                       pj.find("\"aqe_triggers\":[") != std::string::npos &&
                       std::string(OwnerTag(OwnerComponent::PlanAdmit)) == "[OWNER:PLAN_ADMIT]" &&
                       std::string(OwnerTag(OwnerComponent::EngineKernel)) == "[OWNER:ENGINE_KERNEL]",
                   "ZT-01: profile attribution & OwnerTag ok");
        PlanAttributionMeta em; em.dispatch_name = "A\"B\\C";
        const std::string ej0 = AugmentProfileJsonWithAttribution("{}", em);
        CHECK_TRUE(ej0.find("{\"aot_gate_class\":") == 0u && ej0.find("\"dispatch\":\"A\\\"B\\\\C\"") != std::string::npos,
                   "ZT-01 P2-1: empty JSON has no leading comma & escapes dispatch_name");
        PhysicalExprPlan ep; auto cn = std::make_shared<CompiledExprNode>();
        cn->kind = ExprOpDispatchKind::VmProgram; ep.root_exprs.push_back(cn); ep.compiled = true;
        CHECK_TRUE(std::string(ToString(ep.root_exprs[0]->kind)) == "VmProgram", "ZT-01: PhysicalExprPlan IR ok");
    }
    // 4. Review regressions: P0-1 (filtered 10M SIP), P0-2 (ZeroMat upper bound), P1-2..P1-5, P2-2.
    {
        vector<LogicalType> b2(2u, LogicalType::BIGINT);
        // P0-1: 10M-row StorageMetadataExact table filtered to 5K MUST NOT trigger static SIP or J1 broadcast.
        auto probe = MakeSyntheticScan(740, 2000000ULL, b2), build_s = MakeSyntheticScan(741, 10000000ULL, b2);
        build_s->est_stats.populated = true; build_s->est_stats.row_count_trust = DataFeatureTrust::StorageMetadataExact;
        build_s->est_stats.exact_row_upper_bound = 10000000ULL;
        auto bf = mk_flt(build_s, 1u, ExpressionType::COMPARE_EQUAL, 7);
        bf->est_stats.populated = true; bf->est_stats.est_rows = 2000ULL;
        bf->est_stats.row_count_trust = DataFeatureTrust::StorageMetadataExact; bf->est_stats.exact_row_upper_bound = 10000000ULL;
        auto j_p01 = MakeSyntheticEquiJoin(JoinType::INNER, probe, bf);
        PhysicalPlanSelectionReport r_p01;
        CHECK_TRUE(PhysicalPlanSelector::Select(*j_p01, in, r_p01) && r_p01.ok &&
                       !j_p01->phys_plan.use_sip_bloom && j_p01->phys_plan.join_strategy != JoinStrategy::HashJoinSipPushdown &&
                       j_p01->phys_plan.selected_variant != "join.j1_broadcast",
                   "ZT-01 P0-1: filtered 10M StorageMetadataExact build refuses static SIP & J1");
        // P0-2: 2M-row & 100K-row StorageMetadataExact dim with heuristic low est_rows/est_ndv refuse ZeroMat.
        for (uint64_t dim_ub : {2000000ULL, 100000ULL}) {
            auto f2 = MakeSyntheticScan(742, 2000000ULL, b2), d2 = MakeSyntheticScan(743, 100ULL, b2);
            d2->est_stats.populated = true; d2->est_stats.row_count_trust = DataFeatureTrust::StorageMetadataExact;
            d2->est_stats.exact_row_upper_bound = dim_ub;
            auto j2 = MakeSyntheticEquiJoin(JoinType::INNER, f2, d2), a2 = MakeSyntheticGroupedAgg(744, 745, j2, 3u, 1u, 100ULL);
            PhysicalPlanSelectionReport r2;
            CHECK_TRUE(PhysicalPlanSelector::Select(*a2, in, r2) && r2.ok && !a2->opt_prefer_zeromat_star &&
                           j2->phys_plan.join_strategy != JoinStrategy::HashJoinZeroMatStar,
                       "ZT-01 P0-2: high exact_row_upper_bound dim refuses ZeroMat despite heuristic est_ndv=100");
        }
        // P1-2: hour(TIME) -> HardDomainBound 26; hour(INTERVAL) / wrong arity -> UnverifiedEstimate.
        vector<unique_ptr<Expression>> a_tm, a_iv, a_ar2;
        a_tm.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::TIME, ColumnBinding(746, 0)));
        a_iv.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTERVAL, ColumnBinding(746, 0)));
        a_ar2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::TIME, ColumnBinding(746, 0)));
        a_ar2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::TIME, ColumnBinding(746, 0)));
        uint64_t b_tm = 0ULL, b_iv = 0ULL, b_ar2 = 0ULL;
        auto e_tm = MakeFuncExpr("hour", LogicalType::BIGINT, std::move(a_tm));
        auto e_iv = MakeFuncExpr("hour", LogicalType::BIGINT, std::move(a_iv));
        auto e_ar2 = MakeFuncExpr("hour", LogicalType::BIGINT, std::move(a_ar2));
        CHECK_TRUE(ResolveExprDataFeatureTrust(*e_tm, nullptr, &b_tm) == DataFeatureTrust::HardDomainBound && b_tm == 26ULL &&
                       ResolveExprDataFeatureTrust(*e_iv, nullptr, &b_iv) == DataFeatureTrust::UnverifiedEstimate &&
                       ResolveExprDataFeatureTrust(*e_ar2, nullptr, &b_ar2) == DataFeatureTrust::UnverifiedEstimate,
                   "ZT-01 P1-2: hour(TIME)=26 bounded; hour(INTERVAL) & wrong arity UnverifiedEstimate");
        // P1-3: NULL-inclusive domain bounds (3/257) & 12 nullable BOOLEAN keys (3^12=531441 > 4096) refuse A1.
        uint64_t db_bool = 0ULL, db_tiny = 0ULL;
        CHECK_TRUE(TryResolveHardDomainTypeBound(LogicalType::BOOLEAN, db_bool) && db_bool == 3ULL &&
                       TryResolveHardDomainTypeBound(LogicalType::TINYINT, db_tiny) && db_tiny == 257ULL,
                   "ZT-01 P1-3: BOOLEAN=3, TINYINT=257");
        vector<LogicalType> b12(13u, LogicalType::BOOLEAN); b12[12] = LogicalType::BIGINT;
        auto s12 = MakeSyntheticScan(747, 500000ULL, b12), a12 = make_shared_ptr<ExecNode>();
        a12->kind = ExecNodeKind::AGGREGATE; a12->children.push_back(s12); a12->group_index = 748; a12->aggregate_index = 749;
        for (size_t k = 0u; k < 12u; ++k) {
            a12->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, s12->output_bindings[k]));
            a12->output_bindings.push_back(ColumnBinding(748, k)); a12->output_types.push_back(LogicalType::BOOLEAN);
        }
        vector<unique_ptr<Expression>> sa12; sa12.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, s12->output_bindings[12]));
        a12->expressions.push_back(MakeAggExpr("sum", LogicalType::BIGINT, std::move(sa12)));
        a12->output_bindings.push_back(ColumnBinding(749, 0)); a12->output_types.push_back(LogicalType::BIGINT);
        PhysicalPlanSelectionReport r12;
        CHECK_TRUE(PhysicalPlanSelector::Select(*a12, in, r12) && r12.ok && a12->phys_plan.selected_variant != "agg.a1_smem_direct",
                   "ZT-01 P1-3: 12 nullable BOOLEAN keys (3^12=531441) refuse A1 SMEM");
        // P1-4: Cross-column isolation for DictDomainLift & RleEvalLift + propagation clearing (ORDER_BY/try_cast).
        vector<LogicalType> vv = {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BIGINT};
        std::vector<ColumnStatSummary> cs_iso(3u);
        cs_iso[1].has_stats = true; cs_iso[1].is_dict_encoded_hint = true; cs_iso[1].has_exact_storage_dict_bound = true;
        cs_iso[1].exact_storage_dict_size = 16ULL; cs_iso[1].exact_ndv_upper_bound = 16ULL;
        cs_iso[1].ndv_trust = DataFeatureTrust::StorageMetadataExact; cs_iso[1].is_rle_encoded_verified = true;
        auto s_iso = MakeSyntheticScan(750, 200000ULL, vv, &cs_iso);
        auto a_iso = MakeSyntheticGroupedAgg(751, 752, s_iso, 0u, 2u, 32ULL);
        auto f_iso = mk_flt(s_iso, 2u, ExpressionType::COMPARE_GREATERTHAN, 5);
        PhysicalPlanSelectionReport r_iso_a, r_iso_f;
        CHECK_TRUE(PhysicalPlanSelector::Select(*a_iso, in, r_iso_a) && r_iso_a.ok &&
                       a_iso->phys_plan.aot_template != AotTemplateId::DictDomainLift &&
                       PhysicalPlanSelector::Select(*f_iso, in, r_iso_f) && r_iso_f.ok &&
                       f_iso->phys_plan.aot_template != AotTemplateId::RleEvalLift,
                   "ZT-01 P1-4: zero cross-column leakage for DictDomainLift & RleEvalLift");
        auto ob = make_shared_ptr<ExecNode>(); ob->kind = ExecNodeKind::ORDER_BY; ob->children.push_back(s_iso);
        ob->output_bindings = s_iso->output_bindings; ob->output_types = s_iso->output_types;
        auto pj_tc = make_shared_ptr<ExecNode>(); pj_tc->kind = ExecNodeKind::PROJECTION; pj_tc->children.push_back(s_iso);
        pj_tc->output_bindings.push_back(ColumnBinding(753, 0)); pj_tc->output_types.push_back(LogicalType::BIGINT);
        pj_tc->expressions.push_back(make_uniq<BoundCastExpression>(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, s_iso->output_bindings[1]),
            LogicalType::BIGINT, BoundCastInfo(DefaultCasts::NopCast), true));
        RuntimeStatsCache rt0(4u); ColumnStatsProvider prov0;
        PropagatePlanStats(nullptr, *ob, prov0, rt0); PropagatePlanStats(nullptr, *pj_tc, prov0, rt0);
        CHECK_TRUE(!ob->est_stats.col_stats[1].is_rle_encoded_verified && !ob->est_stats.col_stats[1].has_exact_storage_dict_bound &&
                       !pj_tc->est_stats.col_stats[0].is_rle_encoded_verified && !pj_tc->est_stats.col_stats[0].has_exact_storage_dict_bound &&
                       !pj_tc->est_stats.col_stats[0].is_dict_encoded_hint && pj_tc->est_stats.col_stats[0].can_have_null &&
                       pj_tc->est_stats.col_stats[0].exact_ndv_upper_bound == 17ULL,
                   "ZT-01 P1-4: ORDER_BY & PROJECTION try_cast clear RLE/dict & +1 NDV bound");
        // P1-5: Plain DuckDB SEQ_SCAN COUNT(*) != TzdbMetadataCountStar; peeled-filter StarJoin stays materialized (ZeroMat retired).
        auto s_cnt = MakeSyntheticScan(754, 100000ULL, b2), a_cnt = make_shared_ptr<ExecNode>();
        a_cnt->kind = ExecNodeKind::AGGREGATE; a_cnt->children.push_back(s_cnt); a_cnt->aggregate_index = 755;
        a_cnt->output_bindings.push_back(ColumnBinding(755, 0)); a_cnt->output_types.push_back(LogicalType::BIGINT);
        a_cnt->expressions.push_back(MakeAggExpr("count_star", LogicalType::BIGINT, vector<unique_ptr<Expression>>()));
        PhysicalPlanSelectionReport r_cnt;
        CHECK_TRUE(PhysicalPlanSelector::Select(*a_cnt, in, r_cnt) && r_cnt.ok &&
                       a_cnt->phys_plan.agg_dispatch != AggDispatchKind::TzdbMetadataCountStar,
                   "ZT-01 P1-5: plain SEQ_SCAN COUNT(*) does not stamp TzdbMetadataCountStar");
        auto fp = MakeSyntheticScan(756, 2000000ULL, b2), dp = MakeSyntheticScan(757, 365ULL, b2);
        dp->est_stats.populated = true; dp->est_stats.row_count_trust = DataFeatureTrust::StorageMetadataExact;
        dp->est_stats.exact_row_upper_bound = 365ULL;
        auto jp = MakeSyntheticEquiJoin(JoinType::INNER, fp, dp), fltp = mk_flt(jp, 1u, ExpressionType::COMPARE_GREATERTHAN, 0);
        auto ap = MakeSyntheticGroupedAgg(758, 759, fltp, 3u, 1u, 100ULL);
        PhysicalPlanSelectionReport rp;
        CHECK_TRUE(PhysicalPlanSelector::Select(*ap, in, rp) && rp.ok && !ap->opt_prefer_zeromat_star &&
                       ap->phys_plan.agg_dispatch != AggDispatchKind::StarJoinAgg &&
                       ap->phys_plan.fusion_kind != FusionBoundaryPlanKind::JoinProbeExprAgg &&
                       jp->phys_plan.join_strategy != JoinStrategy::HashJoinZeroMatStar &&
                       jp->phys_plan.join_dispatch != JoinDispatchKind::ZeroMatStar &&
                       !ap->phys_plan.shape_encoding_policy.empty() &&
                       !ap->phys_plan.distribution_policy.empty() &&
                       ap->phys_plan.unified_cost_selected_ms > 0.0,
                   "ZT-01 P1-5: peeled-filter StarJoin stays materialized (ZeroMat retired)");
        // P2-2: JoinType::SINGLE sets can_have_null & +1 exact_ndv_upper_bound on RHS.
        auto sl = MakeSyntheticScan(760, 1000ULL, b2), sr = MakeSyntheticScan(761, 1000ULL, vv, &cs_iso);
        auto js = MakeSyntheticEquiJoin(JoinType::SINGLE, sl, sr);
        PropagatePlanStats(nullptr, *js, prov0, rt0);
        CHECK_TRUE(js->est_stats.col_stats.size() >= 4u && js->est_stats.col_stats[3].can_have_null &&
                       js->est_stats.col_stats[3].exact_ndv_upper_bound == 17ULL,
                   "ZT-01 P2-2: JoinType::SINGLE nullable RHS & +1 exact_ndv_upper_bound");
    }
}

void TestZt09DispatchEnumsAndConservativeGateInvariants() {
    PhysicalNodePlan p;
    p.scan_dispatch = ScanDispatchKind::TopNStoreScan; p.agg_dispatch = AggDispatchKind::FusedExprAgg;
    p.join_dispatch = JoinDispatchKind::PartitionedHash; p.window_dispatch = WindowDispatchKind::QualifyTopK;
    p.sort_dispatch = SortTopNDispatchKind::StreamingChunkedTopK; p.distinct_dispatch = DistinctDispatchKind::OrderedDistinctOn;
    p.setop_dispatch = SetOpDispatchKind::ZeroUnpackVNativeSetOp;
    CHECK_TRUE(std::string(ActiveDispatchName(ExecNodeKind::SEQ_SCAN, p)) == "TopNStoreScan" &&
                   std::string(ActiveDispatchFieldKey(ExecNodeKind::SEQ_SCAN)) == "scan_dispatch" &&
                   std::string(ActiveDispatchName(ExecNodeKind::AGGREGATE, p)) == "FusedExprAgg" &&
                   std::string(ActiveDispatchFieldKey(ExecNodeKind::AGGREGATE)) == "agg_dispatch" &&
                   std::string(ActiveDispatchName(ExecNodeKind::COMPARISON_JOIN, p)) == "PartitionedHash" &&
                   std::string(ActiveDispatchFieldKey(ExecNodeKind::COMPARISON_JOIN)) == "join_dispatch" &&
                   std::string(ActiveDispatchName(ExecNodeKind::WINDOW, p)) == "QualifyTopK" &&
                   std::string(ActiveDispatchFieldKey(ExecNodeKind::WINDOW)) == "window_dispatch" &&
                   std::string(ActiveDispatchName(ExecNodeKind::TOP_N, p)) == "StreamingChunkedTopK" &&
                   std::string(ActiveDispatchFieldKey(ExecNodeKind::TOP_N)) == "sort_dispatch" &&
                   std::string(ActiveDispatchName(ExecNodeKind::DISTINCT, p)) == "OrderedDistinctOn" &&
                   std::string(ActiveDispatchFieldKey(ExecNodeKind::DISTINCT)) == "distinct_dispatch" &&
                   std::string(ActiveDispatchName(ExecNodeKind::SET_OP, p)) == "ZeroUnpackVNativeSetOp" &&
                   std::string(ActiveDispatchFieldKey(ExecNodeKind::SET_OP)) == "setop_dispatch",
               "ZT-09: all 7 concrete dispatch enums + ActiveDispatchName/FieldKey");
    CHECK_TRUE(std::string(ToString(AotGateClass::None)) == "None" &&
                   std::string(ToString(AotGateClass::ShapeOrEncodingOnly)) == "ShapeOrEncodingOnly" &&
                   std::string(ToString(AotGateClass::DataFeatureDependent)) == "DataFeatureDependent" &&
                   std::string(ToString(DataFeatureTrust::UnverifiedEstimate)) == "UnverifiedEstimate" &&
                   std::string(ToString(DataFeatureTrust::HardDomainBound)) == "HardDomainBound" &&
                   std::string(ToString(DataFeatureTrust::StorageMetadataExact)) == "StorageMetadataExact" &&
                   std::string(ToString(DataFeatureTrust::BuildSideMeasured)) == "BuildSideMeasured",
               "ZT-09: AotGateClass & DataFeatureTrust ToString coverage");
    PhysicalSelectorInput in; in.hw = MakeTestDiscreteGpuHw(8ULL); in.hw_explicit = true;
    vector<LogicalType> t2 = {LogicalType::BIGINT, LogicalType::BIGINT};
    auto s1 = MakeSyntheticScan(780, 50000ULL, t2), s2 = MakeSyntheticScan(781, 50000ULL, t2);
    auto mk_op = [&](ExecNodeKind k, const shared_ptr<ExecNode> &c1, const shared_ptr<ExecNode> &c2) {
        auto n = make_shared_ptr<ExecNode>(); n->kind = k; n->children.push_back(c1);
        if (c2) n->children.push_back(c2);
        n->output_bindings = c1->output_bindings; n->output_types = c1->output_types;
        return n;
    };
    auto wn = mk_op(ExecNodeKind::WINDOW, s1, nullptr), tn = mk_op(ExecNodeKind::TOP_N, s1, nullptr);
    auto dn = mk_op(ExecNodeKind::DISTINCT, s1, nullptr), sn = mk_op(ExecNodeKind::SET_OP, s1, s2);
    tn->limit_val = 32LL; tn->has_limit = true; sn->original_type = LogicalOperatorType::LOGICAL_UNION;
    PhysicalPlanSelectionReport rw, rt, rd, rs;
    CHECK_TRUE(PhysicalPlanSelector::Select(*wn, in, rw) && rw.ok && wn->phys_plan.owner_component == OwnerComponent::OptimizerRoute &&
                   PhysicalPlanSelector::Select(*tn, in, rt) && rt.ok && tn->phys_plan.sort_dispatch == SortTopNDispatchKind::RadixTopK &&
                   PhysicalPlanSelector::Select(*dn, in, rd) && rd.ok && dn->phys_plan.distinct_dispatch == DistinctDispatchKind::StandardDistinct &&
                   PhysicalPlanSelector::Select(*sn, in, rs) && rs.ok && sn->phys_plan.setop_dispatch == SetOpDispatchKind::ZeroUnpackVNativeSetOp &&
                   wn->phys_plan.aot_gate_class != AotGateClass::DataFeatureDependent &&
                   tn->phys_plan.aot_gate_class != AotGateClass::DataFeatureDependent,
               "ZT-09: selector stamps Window/TopN/Distinct/SetOp dispatch & refuses Class-B on UnverifiedEstimate");
}

void TestPostOptStampAndSignatureInvalidation() {
    vector<LogicalType> t2 = {LogicalType::INTEGER, LogicalType::BIGINT};
    auto scan = MakeSyntheticScan(810, 50000ULL, t2);
    CHECK_TRUE(!scan->post_opt_completed && scan->post_opt_signature == 0ULL && scan->post_opt_invocations == 0u,
               "P0-5: fresh ExecNode starts unstamped with 0 post_opt_invocations");
    std::vector<std::string> no_rules;
    std::vector<std::string> dis_dict = {"DictPropagation"};
    const uint64_t base_sig = ComputeExecPostOptSignature(
        0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, 0ULL, 0ULL, 0u, "", no_rules);
    CHECK_TRUE(base_sig != 0ULL && base_sig == ComputeExecPostOptSignature(
                   0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, 0ULL, 0ULL, 0u, "", no_rules),
               "P0-5: ComputeExecPostOptSignature is non-zero and deterministic");
    CHECK_TRUE(base_sig != ComputeExecPostOptSignature(1, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, 0ULL, 0ULL, 0u, "", no_rules) &&
               base_sig != ComputeExecPostOptSignature(0, ExecutionTier::Tier1Base, TenzzaSchedulerPolicy::AUTO, 0ULL, 0ULL, 0u, "", no_rules) &&
               base_sig != ComputeExecPostOptSignature(0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::CPU, 0ULL, 0ULL, 0u, "", no_rules) &&
               base_sig != ComputeExecPostOptSignature(0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::GPU, 0ULL, 0ULL, 0u, "", no_rules) &&
               base_sig != ComputeExecPostOptSignature(0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, 65536ULL, 0ULL, 0u, "", no_rules) &&
               base_sig != ComputeExecPostOptSignature(0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, 0ULL, 512ULL << 20, 0u, "", no_rules) &&
               base_sig != ComputeExecPostOptSignature(0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, 0ULL, 0ULL, 1u, "", no_rules) &&
               base_sig != ComputeExecPostOptSignature(0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, 0ULL, 0ULL, 0u, "expr.e3_bytecode_vm", no_rules) &&
               base_sig != ComputeExecPostOptSignature(0, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, 0ULL, 0ULL, 0u, "", dis_dict),
               "P0-5: post_opt_signature changes on every dynamic policy/setting input");

    // Simulate hook -> executor skip when unchanged, and re-run when tier or policy changes.
    auto run_guarded = [&](ExecNode &n, ExecutionTier tier, TenzzaSchedulerPolicy sched,
                           const std::vector<std::string> &rules) {
        const uint64_t sig = ComputeExecPostOptSignature(0, tier, sched, 0ULL, 0ULL, 0u, "", rules);
        if (n.post_opt_completed && n.post_opt_signature == sig) return;
        PhysicalSelectorInput in; in.hw = MakeTestDiscreteGpuHw(8ULL); in.hw_explicit = true;
        in.execution_tier = tier; in.disabled_rules = rules;
        PhysicalPlanSelectionReport rep;
        const bool ok = PhysicalPlanSelector::Select(n, in, rep) && rep.ok;
        n.post_opt_invocations++;
        n.post_opt_completed = ok;
        n.post_opt_signature = ok ? sig : 0ULL;
        if (ok) {
            n.post_opt_telemetry = rep.telemetry;
            n.post_opt_telemetry.execution_tier = tier;
            n.post_opt_telemetry.disabled_rules = FormatCanonicalDisabledRules(rules);
        }
    };
    run_guarded(*scan, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, no_rules);
    CHECK_TRUE(scan->post_opt_completed && scan->post_opt_invocations == 1u &&
                   scan->phys_plan.execution_tier == ExecutionTier::Tier2Spec &&
                   scan->post_opt_telemetry.disabled_rules.empty(),
               "P0-5: initial guarded post-opt stamps node with 1 invocation and clean telemetry");
    run_guarded(*scan, ExecutionTier::Tier2Spec, TenzzaSchedulerPolicy::AUTO, no_rules);
    CHECK_TRUE(scan->post_opt_invocations == 1u && scan->post_opt_telemetry.disabled_rules.empty(),
               "P0-5: matching signature skips redundant 2nd post-opt pass and preserves node telemetry");
    run_guarded(*scan, ExecutionTier::Tier1Base, TenzzaSchedulerPolicy::AUTO, no_rules);
    CHECK_TRUE(scan->post_opt_invocations == 2u &&
                   scan->phys_plan.execution_tier == ExecutionTier::Tier1Base,
               "P0-5: tier change invalidates signature and re-runs post-opt");
    run_guarded(*scan, ExecutionTier::Tier1Base, TenzzaSchedulerPolicy::CPU, no_rules);
    CHECK_TRUE(scan->post_opt_invocations == 3u,
               "P0-5: scheduler policy change invalidates signature and re-runs post-opt");
    run_guarded(*scan, ExecutionTier::Tier1Base, TenzzaSchedulerPolicy::CPU, dis_dict);
    CHECK_TRUE(scan->post_opt_invocations == 4u &&
                   scan->post_opt_telemetry.disabled_rules == "DictPropagation",
               "P0-5: disabled_rules change invalidates signature and re-runs post-opt");
    run_guarded(*scan, ExecutionTier::Tier1Base, TenzzaSchedulerPolicy::CPU, dis_dict);
    CHECK_TRUE(scan->post_opt_invocations == 4u &&
                   scan->post_opt_telemetry.disabled_rules == "DictPropagation",
               "P0-5: re-execution under unchanged updated policy skips duplicate post-opt");
    run_guarded(*scan, ExecutionTier::Tier1Base, TenzzaSchedulerPolicy::CPU, no_rules);
    CHECK_TRUE(scan->post_opt_invocations == 5u && scan->post_opt_telemetry.disabled_rules.empty(),
               "P0-5: resetting disabled_rules clears node telemetry cleanly");

    // Multi-breaker working-set accumulation parity with Selector 6 (`JOIN -> AGG -> ORDER_BY`
    // plus `RowIdPointLookup` join) so admission_vram_bytes & prefer_morsel never under-report.
    auto s_fact = MakeSyntheticScan(820, 4000000ULL, {LogicalType::INTEGER, LogicalType::BIGINT});
    auto s_dim = MakeSyntheticScan(821, 100000ULL, {LogicalType::INTEGER, LogicalType::BIGINT});
    auto join = make_shared_ptr<ExecNode>();
    join->kind = ExecNodeKind::COMPARISON_JOIN; join->original_type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
    join->join_type = JoinType::INNER; join->children = {s_fact, s_dim};
    join->output_types = {LogicalType::INTEGER, LogicalType::BIGINT, LogicalType::INTEGER, LogicalType::BIGINT};
    join->output_bindings = {ColumnBinding(820, 0), ColumnBinding(820, 1), ColumnBinding(821, 0), ColumnBinding(821, 1)};
    ExecJoinCondSpec jc; jc.comparison = ExpressionType::COMPARE_EQUAL;
    jc.left = make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(820, 0));
    jc.right = make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(821, 0));
    join->join_conditions.push_back(std::move(jc));
    auto agg = make_shared_ptr<ExecNode>();
    agg->kind = ExecNodeKind::AGGREGATE; agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    agg->children = {join}; agg->group_index = 822; agg->aggregate_index = 823;
    agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(820, 0)));
    vector<unique_ptr<Expression>> sum_args;
    sum_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(820, 1)));
    agg->expressions.push_back(MakeAggExpr("sum", LogicalType::HUGEINT, std::move(sum_args)));
    agg->output_types = {LogicalType::INTEGER, LogicalType::HUGEINT};
    agg->output_bindings = {ColumnBinding(822, 0), ColumnBinding(823, 0)};
    auto ord = make_shared_ptr<ExecNode>();
    ord->kind = ExecNodeKind::ORDER_BY; ord->original_type = LogicalOperatorType::LOGICAL_ORDER_BY;
    ord->children = {agg}; ord->output_types = agg->output_types; ord->output_bindings = agg->output_bindings;
    PhysicalSelectorInput mb_in; mb_in.hw = MakeTestDiscreteGpuHw(16ULL); mb_in.hw_explicit = true;
    PhysicalPlanSelectionReport mb_rep;
    CHECK_TRUE(PhysicalPlanSelector::Select(*ord, mb_in, mb_rep) && mb_rep.ok,
               "P0-5: multi-breaker JOIN->AGG->ORDER_BY selection succeeded");
    const uint64_t collected_mb = CollectStampedWorkingSetBytes(*ord);
    const uint64_t single_max_mb = std::max<uint64_t>(
        std::max<uint64_t>(s_fact->phys_plan.estimated_vram_bytes, s_dim->phys_plan.estimated_vram_bytes),
        std::max<uint64_t>(join->phys_plan.estimated_vram_bytes,
                           std::max<uint64_t>(agg->phys_plan.estimated_vram_bytes, ord->phys_plan.estimated_vram_bytes)));
    CHECK_TRUE(collected_mb == mb_rep.total_working_set_bytes && collected_mb > single_max_mb,
               "P0-5: CollectStampedWorkingSetBytes accumulates multi-breaker VRAM matching Selector 6");

    // RowIdPointLookup join branch: active point fetch (build_rows <= 65536) avoids recursing
    // into probe child and saturating-adds node_vram + probe_child.estimated_vram_bytes.
    auto rp_probe = MakeSyntheticScan(830, 10000000ULL, {LogicalType::BIGINT, LogicalType::BIGINT});
    auto rp_build = MakeSyntheticScan(831, 1024ULL, {LogicalType::BIGINT});
    auto rp_join = make_shared_ptr<ExecNode>();
    rp_join->kind = ExecNodeKind::COMPARISON_JOIN; rp_join->original_type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
    rp_join->join_type = JoinType::INNER; rp_join->children = {rp_probe, rp_build};
    rp_join->phys_plan.join_dispatch = JoinDispatchKind::RowIdPointLookup;
    rp_join->phys_plan.row_id_lookup.probe_side = 0u;
    rp_build->est_stats.populated = true; rp_build->est_stats.est_rows = 1024ULL;
    rp_build->phys_plan.estimated_vram_bytes = 8192ULL;
    rp_probe->phys_plan.estimated_vram_bytes = 16384ULL;
    rp_join->phys_plan.estimated_vram_bytes = 32768ULL;
    auto rp_probe_heavy_child = MakeSyntheticScan(832, 10000000ULL, {LogicalType::BIGINT});
    rp_probe_heavy_child->phys_plan.estimated_vram_bytes = 1ULL << 30;
    rp_probe->children.push_back(rp_probe_heavy_child);
    CHECK_TRUE(CollectStampedWorkingSetBytes(*rp_join) == (8192ULL + 32768ULL + 16384ULL),
               "P0-5: CollectStampedWorkingSetBytes mirrors Selector 6 RowIdPointLookup point-fetch branch");

    // P3-5 AC-8.1: Unclamped >64 MiB L2 scaling in SelectAdaptiveL2RadixPartBits (B200 128 MiB / MI300X 256 MiB).
    GpuHardwareCostProfile hw64 = MakeTestDiscreteGpuHw(80ULL); hw64.l2_cache_bytes = 64ULL << 20;
    GpuHardwareCostProfile hw128 = MakeTestDiscreteGpuHw(192ULL); hw128.l2_cache_bytes = 128ULL << 20;
    GpuHardwareCostProfile hw256 = MakeTestDiscreteGpuHw(192ULL); hw256.l2_cache_bytes = 256ULL << 20;
    const uint32_t b64 = SelectAdaptiveL2RadixPartBits(hw64, 4000000ULL, 64u, 2u, 10u);
    const uint32_t b128 = SelectAdaptiveL2RadixPartBits(hw128, 4000000ULL, 64u, 2u, 10u);
    const uint32_t b256 = SelectAdaptiveL2RadixPartBits(hw256, 4000000ULL, 64u, 2u, 10u);
    CHECK_TRUE(b128 < b64 && b256 < b128,
               "P3-5 AC-8.1: SelectAdaptiveL2RadixPartBits scales linearly past 64 MiB L2 (b256 < b128 < b64)");

    // P4-4 AC-9.2: StageIR eligibility fails closed on non-.tzdb scans identically to baseline classifier.
    auto p4_scan = MakeSyntheticScan(840, 1024ULL, {LogicalType::BIGINT});
    const auto p4_base = ClassifyGpuSchedulerEligibility(nullptr, *p4_scan, 4ULL << 30);
    const auto p4_stage = ClassifyGpuSchedulerStageIrEligibility(nullptr, *p4_scan, 4ULL << 30);
    CHECK_TRUE(p4_base == GpuSchedulerRouteKind::CpuOnly && p4_stage == GpuSchedulerRouteKind::CpuOnly &&
               !p4_scan->phys_plan.gpu_sched_ineligible_reason.empty(),
               "P4-4 AC-9.2: ClassifyGpuSchedulerStageIrEligibility fails closed with [OWNER:OPTIMIZER_ROUTE]");
}

} // namespace

int main() {
    TestColumnStatsProviderAndCostHelpers(); TestPropagatePlanStatsAllOperators();
    TestRuntimeStatsCacheAndAqeOverride(); TestPhysicalPassManagerAndThreeRules();
    TestVerifyPhysicalPlanInvariants(); TestTier1BaseVsTier2SpecSeparation();
    TestPlannerSelectedAotAndFailClosedForcedVariant(); TestPlanningLatencyAndVramPrecheckAndMorselSizing();
    TestAqePolicyOptimizerPipelineAndWhiteBoxJson(); TestReviewRegressionsP1AndP2();
    TestZt01ConservativeAotGateAndAttribution(); TestZt09DispatchEnumsAndConservativeGateInvariants();
    TestPostOptStampAndSignatureInvalidation();
    if (g_failures == 0) {
        std::cout << "[PASS] tenzza_physical_plan_selector_test (Part 1 + Part 2 + ZT-01 + ZT-09 + P0-5: all 13 suites passed)" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] tenzza_physical_plan_selector_test: " << g_failures << " failure(s)" << std::endl;
    return 1;
}
