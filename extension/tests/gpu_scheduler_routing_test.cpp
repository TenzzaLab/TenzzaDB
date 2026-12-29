// SPDX-License-Identifier: Apache-2.0
// Strict -std=c++11 unit tests for GPU-Based Scheduler static routing (`S5a`):
//   1. GpuScanAgg + gpu_sched_supports_spill on .tzdb Scan+Filter+GroupBy+Agg (+ optional TOP_N)
//   2. GpuSpillAgg on unfiltered high-NDV / tight-VRAM grouped .tzdb agg (limit_k == 0)
//   3. GpuSipProbe on .tzdb equi-join (INNER/SEMI/ANTI/LEFT) + optional top Agg & build payload
//   4. CpuOnly + exact [OWNER:OPTIMIZER_ROUTE] reasons on WINDOW, ASOF_JOIN, SET_OP,
//      DISTINCT, ORDER_BY, VARCHAR GROUP BY keys, COUNT(DISTINCT), unsupported aggs, non-.tzdb
//   5. P1/P2 hardening: virtual/ROWID & .tzdb ref-codec rejection, computed key/agg/join rejection,
//      NULLS FIRST / ORDER BY AVG / dynamic OFFSET / >UINT32_MAX limit rejection, build payload
//      validation, HAVING, FLOAT IN, unsupported temporal parts, TIME/TIMESTAMP_TZ, env CPU policy
//   6. Identical classification under Tier1Base (DS=1) and Tier2Spec (DS=0)
//   7. Tight-VRAM skip_gpu_over_vram suppression vs preservation
//   8. BuildGpuPipelineGraph propagation of gpu_sched_route, supports_spill, & reason.

#include "common/config_flags.hpp"
#include "optimizer/cost/column_stats_provider.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "optimizer/physical/gpu_scheduler_eligibility.hpp"
#include "optimizer/physical/physical_plan_selector.hpp"
#include "plan/exec_ir.hpp"
#include "plan/pipeline_ir.hpp"
#include "planner/gpu_post_optimizer.hpp"
#include "planner/pipeline_builder/pipeline_builder.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tenzza_extension.hpp"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/planner.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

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

bool StartsWith(const std::string &s, const std::string &prefix) {
    return s.size() >= prefix.size() && s.compare(0u, prefix.size(), prefix) == 0;
}

struct ScopedEnvOverride {
    std::string key;
    bool had_old;
    std::string old_val;

    ScopedEnvOverride(const char *k, const char *new_val) : key(k), had_old(false) {
        const char *prev = std::getenv(key.c_str());
        if (prev != nullptr) {
            had_old = true;
            old_val = prev;
        }
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (new_val != nullptr) {
            ::setenv(key.c_str(), new_val, 1);
        } else {
            ::unsetenv(key.c_str());
        }
#endif
    }

    ~ScopedEnvOverride() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (had_old) {
            ::setenv(key.c_str(), old_val.c_str(), 1);
        } else {
            ::unsetenv(key.c_str());
        }
#endif
    }
};

shared_ptr<ExecNode> LowerSqlToExecTree(Connection &con,
                                        const std::string &sql,
                                        bool run_post_opt = true) {
    con.BeginTransaction();
    Parser parser;
    parser.ParseQuery(sql);
    CHECK_TRUE(!parser.statements.empty(), "parsed SQL: " + sql);
    if (parser.statements.empty()) {
        con.Rollback();
        return nullptr;
    }
    Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    unique_ptr<LogicalOperator> plan = std::move(planner.plan);
    Optimizer optimizer(*planner.binder, *con.context);
    plan = optimizer.Optimize(std::move(plan));
    if (run_post_opt) {
        RunGpuPostOptimizer(*con.context, plan, 0);
    }
    std::string fail_reason;
    shared_ptr<ExecNode> root = LowerLogicalPlanToExecTree(*con.context, *plan, fail_reason);
    con.Commit();
    if (!root) {
        std::cerr << "[INFO] LowerLogicalPlanToExecTree failed for (" << sql
                  << "): " << fail_reason << std::endl;
    }
    return root;
}

unique_ptr<BoundFunctionExpression> MakeFuncExpr(const std::string &name,
                                                 const LogicalType &ret_type,
                                                 vector<unique_ptr<Expression>> args) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < args.size(); ++i) {
        arg_types.push_back(args[i]->return_type);
    }
    ScalarFunction sf(name, std::move(arg_types), ret_type, DummyScalarFn);
    return make_uniq<BoundFunctionExpression>(ret_type, sf, std::move(args), nullptr);
}

unique_ptr<BoundAggregateExpression> MakeAggExpr(const std::string &name,
                                                 const LogicalType &ret_type,
                                                 vector<unique_ptr<Expression>> args,
                                                 AggregateType agg_type = AggregateType::NON_DISTINCT) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < args.size(); ++i) {
        arg_types.push_back(args[i]->return_type);
    }
    AggregateFunction af(name, std::move(arg_types), ret_type, nullptr, nullptr, nullptr, nullptr,
                         nullptr, FunctionNullHandling::DEFAULT_NULL_HANDLING);
    return make_uniq<BoundAggregateExpression>(af, std::move(args), nullptr, nullptr, agg_type);
}

shared_ptr<ExecNode> MakeSyntheticTzdbScan(const std::shared_ptr<TzdbTableHandle> &tz,
                                           idx_t table_idx,
                                           uint64_t est_rows) {
    shared_ptr<ExecNode> scan = make_shared_ptr<ExecNode>();
    scan->kind = ExecNodeKind::SEQ_SCAN;
    scan->original_type = LogicalOperatorType::LOGICAL_GET;
    scan->table_index = table_idx;
    scan->table_function = MakeTzdbScanTableFunction(false);
    scan->bind_data = MakeTzdbScanBindData(tz);
    scan->estimated_cardinality = est_rows;
    scan->has_estimated_cardinality = true;
    scan->scan_returned_types.assign(tz->duckdb_types().begin(), tz->duckdb_types().end());
    scan->output_types.assign(tz->duckdb_types().begin(), tz->duckdb_types().end());
    for (size_t i = 0u; i < tz->duckdb_types().size(); ++i) {
        scan->column_ids.push_back(ColumnIndex(static_cast<idx_t>(i)));
        scan->output_bindings.push_back(ColumnBinding(table_idx, static_cast<idx_t>(i)));
    }
    return scan;
}

shared_ptr<ExecNode> MakeSyntheticMemScan(idx_t table_idx,
                                          uint64_t est_rows,
                                          const vector<LogicalType> &types) {
    shared_ptr<ExecNode> scan = make_shared_ptr<ExecNode>();
    scan->kind = ExecNodeKind::SEQ_SCAN;
    scan->original_type = LogicalOperatorType::LOGICAL_GET;
    scan->table_index = table_idx;
    scan->estimated_cardinality = est_rows;
    scan->has_estimated_cardinality = true;
    scan->scan_returned_types = types;
    scan->output_types = types;
    for (size_t i = 0u; i < types.size(); ++i) {
        scan->column_ids.push_back(ColumnIndex(static_cast<idx_t>(i)));
        scan->output_bindings.push_back(ColumnBinding(table_idx, static_cast<idx_t>(i)));
    }
    return scan;
}

shared_ptr<ExecNode> MakeSyntheticGroupedAgg(shared_ptr<ExecNode> child,
                                             idx_t group_idx,
                                             idx_t agg_idx,
                                             idx_t key_table_idx,
                                             idx_t key_col_idx,
                                             const LogicalType &key_type,
                                             idx_t val_table_idx,
                                             idx_t val_col_idx,
                                             const LogicalType &val_type,
                                             uint64_t est_groups) {
    shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
    agg->kind = ExecNodeKind::AGGREGATE;
    agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    agg->group_index = group_idx;
    agg->aggregate_index = agg_idx;
    agg->estimated_cardinality = est_groups;
    agg->has_estimated_cardinality = true;
    agg->groups.push_back(
        make_uniq<BoundColumnRefExpression>(key_type, ColumnBinding(key_table_idx, key_col_idx)));
    vector<unique_ptr<Expression>> sum_args;
    sum_args.push_back(
        make_uniq<BoundColumnRefExpression>(val_type, ColumnBinding(val_table_idx, val_col_idx)));
    agg->expressions.push_back(MakeAggExpr("sum", LogicalType::HUGEINT, std::move(sum_args)));
    agg->output_bindings.push_back(ColumnBinding(group_idx, 0));
    agg->output_bindings.push_back(ColumnBinding(agg_idx, 0));
    agg->output_types.push_back(key_type);
    agg->output_types.push_back(LogicalType::HUGEINT);
    agg->children.push_back(std::move(child));
    return agg;
}

shared_ptr<ExecNode> MakeSyntheticJoin(JoinType jt,
                                       shared_ptr<ExecNode> lhs,
                                       shared_ptr<ExecNode> rhs,
                                       idx_t lhs_tbl,
                                       idx_t lhs_col,
                                       const LogicalType &lhs_type,
                                       idx_t rhs_tbl,
                                       idx_t rhs_col,
                                       const LogicalType &rhs_type,
                                       ExpressionType cmp = ExpressionType::COMPARE_EQUAL) {
    shared_ptr<ExecNode> join = make_shared_ptr<ExecNode>();
    join->kind = ExecNodeKind::COMPARISON_JOIN;
    join->original_type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
    join->join_type = jt;
    ExecJoinCondSpec cond;
    cond.comparison = cmp;
    cond.left = make_uniq<BoundColumnRefExpression>(lhs_type, ColumnBinding(lhs_tbl, lhs_col));
    cond.right = make_uniq<BoundColumnRefExpression>(rhs_type, ColumnBinding(rhs_tbl, rhs_col));
    join->join_conditions.push_back(std::move(cond));
    for (size_t i = 0u; i < lhs->output_types.size(); ++i) {
        join->output_bindings.push_back(lhs->output_bindings[i]);
        join->output_types.push_back(lhs->output_types[i]);
    }
    if (jt != JoinType::SEMI && jt != JoinType::ANTI) {
        for (size_t i = 0u; i < rhs->output_types.size(); ++i) {
            join->output_bindings.push_back(rhs->output_bindings[i]);
            join->output_types.push_back(rhs->output_types[i]);
        }
    }
    join->children.push_back(std::move(lhs));
    join->children.push_back(std::move(rhs));
    return join;
}

std::string MakeTempTzdbPath(const char *suffix) {
    unsigned long pid = 0UL;
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    pid = static_cast<unsigned long>(::getpid());
#endif
    return std::string("/tmp/tenzza_s5a_") + suffix + "_" + std::to_string(pid) + ".tzdb";
}

PhysicalPlanSelectionReport RunSelectorWithTier(ClientContext *ctx,
                                                ExecNode &root,
                                                ExecutionTier tier,
                                                uint64_t live_vram_budget = 0ULL,
                                                const RuntimeStatsCache *rt_cache = nullptr) {
    PhysicalSelectorInput in;
    in.client_ctx = ctx;
    in.execution_tier = tier;
    in.hw_explicit = true;
    in.hw.total_vram_bytes = 8ULL << 30;
    in.hw.sm_count = 64u;
    in.hw.est_hbm_bw_gbps = 800.0;
    in.live_vram_budget_bytes = live_vram_budget;
    in.runtime_stats_cache = rt_cache;
    PhysicalPlanSelectionReport report;
    const bool ok = PhysicalPlanSelector::Select(root, in, report);
    CHECK_TRUE(ok && report.ok, "PhysicalPlanSelector::Select succeeded: " + report.error);
    return report;
}

PhysicalPlanSelectionReport RunSelectorInTx(Connection &con,
                                            ExecNode &root,
                                            ExecutionTier tier,
                                            uint64_t live_vram_budget = 0ULL,
                                            const RuntimeStatsCache *rt_cache = nullptr) {
    con.BeginTransaction();
    PhysicalPlanSelectionReport report =
        RunSelectorWithTier(con.context.get(), root, tier, live_vram_budget, rt_cache);
    con.Commit();
    return report;
}

void TestRouteKindNames() {
    CHECK_TRUE(std::string(GpuSchedulerRouteKindName(GpuSchedulerRouteKind::CpuOnly)) == "CpuOnly",
               "CpuOnly name");
    CHECK_TRUE(std::string(GpuSchedulerRouteKindName(GpuSchedulerRouteKind::GpuScanAgg)) ==
                   "GpuScanAgg",
               "GpuScanAgg name");
    CHECK_TRUE(std::string(GpuSchedulerRouteKindName(GpuSchedulerRouteKind::GpuSipProbe)) ==
                   "GpuSipProbe",
               "GpuSipProbe name");
    CHECK_TRUE(std::string(GpuSchedulerRouteKindName(GpuSchedulerRouteKind::GpuSpillAgg)) ==
                   "GpuSpillAgg",
               "GpuSpillAgg name");
}

void TestScanAggAndTopN(Connection &con, const std::string &tzdb_path) {
    const std::string scan_fn = "tenzza_scan_tzdb('" + tzdb_path + "')";

    // 0. Pure COUNT(*) (uses IsEmptyColumn()) -> GpuScanAgg.
    {
        const std::string sql = "SELECT COUNT(*) FROM " + scan_fn;
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower pure COUNT(*)");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "pure COUNT(*) -> GpuScanAgg (reason=" +
                           root->phys_plan.gpu_sched_ineligible_reason + ")");
            CHECK_TRUE(!root->phys_plan.gpu_sched_supports_spill,
                       "pure COUNT(*) has supports_spill == false");
        }
    }

    // 1. Ungrouped scalar agg with COUNT(*), COUNT(varchar), SUM, MIN, MAX, AVG + filters.
    {
        const std::string sql =
            "SELECT COUNT(*), COUNT(s_str), SUM(v_int), MIN(v_int), MAX(v_dbl), AVG(v_int) "
            "FROM " + scan_fn +
            " WHERE k_int BETWEEN 10 AND 150 AND v_int IN (1, 2, 3, 10, 20) AND s_str IS NOT NULL";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower ungrouped scan_agg");
        if (root) {
            const PhysicalPlanSelectionReport rep =
                RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "ungrouped tzdb scan+filter+agg -> GpuScanAgg (reason=" +
                           root->phys_plan.gpu_sched_ineligible_reason + ")");
            CHECK_TRUE(!root->phys_plan.gpu_sched_supports_spill,
                       "ungrouped agg has supports_spill == false");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason.empty(),
                       "eligible route has empty ineligible reason");
            CHECK_TRUE(rep.pipeline_graph.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "selector pipeline_graph carries GpuScanAgg");
        }
    }

    // 2a. Filtered grouped 4-key agg -> GpuScanAgg with supports_spill == false (P1-2).
    {
        const std::string sql =
            "SELECT k_int, k_date, k_dec, k_bool, COUNT(*), SUM(v_int), MIN(v_int), MAX(v_dbl), AVG(v_int) "
            "FROM " + scan_fn +
            " WHERE (v_int * 2) > 10 AND k_small != 0 "
            "GROUP BY k_int, k_date, k_dec, k_bool";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql, true);
        CHECK_TRUE(root != nullptr, "lower filtered grouped 4-key scan_agg");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "filtered grouped 4-key tzdb scan+filter+agg -> GpuScanAgg (reason=" +
                           root->phys_plan.gpu_sched_ineligible_reason + ")");
            CHECK_TRUE(!root->phys_plan.gpu_sched_supports_spill,
                       "filtered grouped tzdb agg has supports_spill == false (P1-2)");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason.empty(),
                       "grouped eligible route has empty reason");
        }
        // Also verify without StripCompressShells (__internal_decompress_integral_* present).
        shared_ptr<ExecNode> root_raw = LowerSqlToExecTree(con, sql, false);
        CHECK_TRUE(root_raw != nullptr, "lower grouped 4-key scan_agg (raw)");
        if (root_raw) {
            (void)RunSelectorInTx(con, *root_raw, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root_raw->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "raw grouped 4-key tzdb scan+filter+agg -> GpuScanAgg (reason=" +
                           root_raw->phys_plan.gpu_sched_ineligible_reason + ")");
        }
    }

    // 2b. Unfiltered grouped 4-key agg -> GpuScanAgg with supports_spill == true (P1-2).
    {
        const std::string sql =
            "SELECT k_int, k_date, k_dec, k_bool, COUNT(*), SUM(v_int) "
            "FROM " + scan_fn +
            " GROUP BY k_int, k_date, k_dec, k_bool";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower unfiltered grouped 4-key scan_agg");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "unfiltered grouped 4-key tzdb agg -> GpuScanAgg (reason=" +
                           root->phys_plan.gpu_sched_ineligible_reason + ")");
            CHECK_TRUE(root->phys_plan.gpu_sched_supports_spill,
                       "unfiltered grouped tzdb agg with limit_k == 0 has supports_spill == true");
        }
    }

    // 3. Companion `.tzdb` DuckDB table (unfiltered -> supports_spill=true; filtered -> false).
    {
        const std::string sql_unfiltered =
            "SELECT k_int, SUM(v_int) FROM fact_companion GROUP BY k_int";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql_unfiltered);
        CHECK_TRUE(root != nullptr, "lower companion tzdb table unfiltered grouped agg");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "companion tzdb table -> GpuScanAgg (reason=" +
                           root->phys_plan.gpu_sched_ineligible_reason + ")");
            CHECK_TRUE(root->phys_plan.gpu_sched_supports_spill,
                       "unfiltered companion tzdb grouped agg supports spill");
        }

        const std::string sql_filtered =
            "SELECT k_int, SUM(v_int) FROM fact_companion WHERE v_int >= 5 GROUP BY k_int";
        shared_ptr<ExecNode> root_flt = LowerSqlToExecTree(con, sql_filtered);
        CHECK_TRUE(root_flt != nullptr, "lower companion tzdb table filtered grouped agg");
        if (root_flt) {
            (void)RunSelectorInTx(con, *root_flt, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root_flt->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "filtered companion tzdb table -> GpuScanAgg");
            CHECK_TRUE(!root_flt->phys_plan.gpu_sched_supports_spill,
                       "filtered companion tzdb grouped agg has supports_spill == false");
        }
    }

    // 4. Optional TOP_N over grouped agg (ORDER BY single agg column DESC LIMIT 5, OFFSET 0).
    {
        const std::string sql =
            "SELECT k_int, SUM(v_int) AS total_v FROM " + scan_fn +
            " GROUP BY k_int ORDER BY total_v DESC LIMIT 5";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower TOP_N grouped agg");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "TOP_N single-agg-order -> GpuScanAgg (reason=" +
                           root->phys_plan.gpu_sched_ineligible_reason + ")");
            CHECK_TRUE(!root->phys_plan.gpu_sched_supports_spill,
                       "TOP_N (limit_k > 0) has supports_spill == false");
        }
    }

    // 5. TOP_N with non-zero OFFSET -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int, SUM(v_int) AS total_v FROM " + scan_fn +
            " GROUP BY k_int ORDER BY total_v DESC LIMIT 5 OFFSET 2";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower TOP_N with OFFSET");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "TOP_N with OFFSET > 0 -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "TOP_N OFFSET reason tagged [OWNER:OPTIMIZER_ROUTE]");
        }
    }

    // 6. TOP_N ordering by group key instead of agg -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int, SUM(v_int) AS total_v FROM " + scan_fn +
            " GROUP BY k_int ORDER BY k_int DESC LIMIT 5";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower TOP_N ordered by group key");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "TOP_N ordered by group key -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "TOP_N group-key order reason tagged [OWNER:OPTIMIZER_ROUTE]");
        }
    }

    // 7. > 4 group keys -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int, k_small, k_bool, k_date, k_ts, COUNT(*) FROM " + scan_fn +
            " GROUP BY k_int, k_small, k_bool, k_date, k_ts";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower 5-key grouped agg");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       ">4 group keys -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       ">4 group keys reason tagged [OWNER:OPTIMIZER_ROUTE]");
        }
    }
}

void TestSpillAggClassification(const std::shared_ptr<TzdbTableHandle> &tz) {
    // 1. Unfiltered high-NDV under tight 256 MiB VRAM -> GpuSpillAgg + supports_spill == true.
    {
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 10000000ULL);
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
            scan, 2, 3, 1, 0, LogicalType::BIGINT, 1, 6, LogicalType::INTEGER, 6000000ULL);
        agg->est_stats.populated = true;
        agg->est_stats.est_rows = 6000000ULL;
        agg->est_stats.est_ndv = 6000000ULL;
        agg->est_stats.est_vram_bytes = 384ULL << 20;

        const GpuSchedulerRouteKind route =
            ClassifyGpuSchedulerEligibility(nullptr, *agg, 256ULL << 20);
        CHECK_TRUE(route == GpuSchedulerRouteKind::GpuSpillAgg,
                   "tight-VRAM high-NDV unfiltered grouped tzdb agg -> GpuSpillAgg");
        CHECK_TRUE(agg->phys_plan.gpu_sched_supports_spill,
                   "GpuSpillAgg sets gpu_sched_supports_spill == true");
        CHECK_TRUE(agg->phys_plan.gpu_sched_ineligible_reason.empty(),
                   "GpuSpillAgg has empty ineligible reason");

        // 2. P1-2: Same 6M-NDV agg under large 8 GiB VRAM stays GpuScanAgg (supports_spill=true).
        const GpuSchedulerRouteKind route_large_vram =
            ClassifyGpuSchedulerEligibility(nullptr, *agg, 8ULL << 30);
        CHECK_TRUE(route_large_vram == GpuSchedulerRouteKind::GpuScanAgg,
                   "6M-NDV grouped agg under large 8 GiB VRAM stays GpuScanAgg (P1-2)");
        CHECK_TRUE(agg->phys_plan.gpu_sched_supports_spill,
                   "large-VRAM unfiltered grouped agg still sets supports_spill == true");

        // 3. With vram_budget == 0 (unspecified), 6M >= 4M heuristic selects GpuSpillAgg.
        const GpuSchedulerRouteKind route_unbounded =
            ClassifyGpuSchedulerEligibility(nullptr, *agg, 0ULL);
        CHECK_TRUE(route_unbounded == GpuSchedulerRouteKind::GpuSpillAgg,
                   "unspecified budget + 6M NDV -> GpuSpillAgg");
    }

    // 4. P1-2: Filtered high-NDV grouped agg under tight VRAM stays GpuScanAgg (supports_spill=false).
    {
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 10000000ULL);
        shared_ptr<ExecNode> flt = make_shared_ptr<ExecNode>();
        flt->kind = ExecNodeKind::FILTER;
        flt->original_type = LogicalOperatorType::LOGICAL_FILTER;
        flt->output_bindings = scan->output_bindings;
        flt->output_types = scan->output_types;
        flt->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1, 6)),
            make_uniq<BoundConstantExpression>(Value::INTEGER(5))));
        flt->children.push_back(scan);
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
            flt, 2, 3, 1, 0, LogicalType::BIGINT, 1, 6, LogicalType::INTEGER, 6000000ULL);
        agg->est_stats.populated = true;
        agg->est_stats.est_rows = 6000000ULL;
        agg->est_stats.est_ndv = 6000000ULL;
        agg->est_stats.est_vram_bytes = 384ULL << 20;

        const GpuSchedulerRouteKind route =
            ClassifyGpuSchedulerEligibility(nullptr, *agg, 256ULL << 20);
        CHECK_TRUE(route == GpuSchedulerRouteKind::GpuScanAgg,
                   "filtered high-NDV grouped agg stays GpuScanAgg, NOT GpuSpillAgg (P1-2)");
        CHECK_TRUE(!agg->phys_plan.gpu_sched_supports_spill,
                   "filtered grouped agg has supports_spill == false (P1-2)");
    }
}

void TestP1VirtualRowIdAndRefCodec(Connection &con) {
    // 1. Real SQL ROWID queries on companion `.tzdb` table -> CpuOnly.
    {
        const std::string sql = "SELECT SUM(rowid) FROM fact_companion";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower SUM(rowid) on fact_companion");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "SUM(rowid) -> CpuOnly (P1-1)");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] virtual_or_rowid_column_not_supported",
                       "SUM(rowid) exact reason, got: " +
                           root->phys_plan.gpu_sched_ineligible_reason);
        }
    }
    {
        const std::string sql = "SELECT COUNT(*) FROM fact_companion WHERE rowid > 0";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower WHERE rowid > 0 on fact_companion");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "WHERE rowid > 0 -> CpuOnly (P1-1)");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "WHERE rowid > 0 tagged [OWNER:OPTIMIZER_ROUTE]");
        }
    }

    // 2. Real `.tzdb` file triggering TZDB_INNER_FIXED_REF_DELTA -> ColumnHasRefChunks rejected!
    const std::string ref_tzdb_path = MakeTempTzdbPath("ref_codec");
    std::remove(ref_tzdb_path.c_str());

    CHECK_TRUE(!con.Query(
                       "CREATE TABLE src_ref_tbl(base_id BIGINT, corr_id BIGINT)")
                    ->HasError(),
               "create src_ref_tbl");
    CHECK_TRUE(!con.Query(
                       "INSERT INTO src_ref_tbl "
                       "SELECT ((i * 1000000007) % 1000000000000)::BIGINT AS base_id, "
                       "       (((i * 1000000007) % 1000000000000) + 42)::BIGINT AS corr_id "
                       "FROM range(1, 4097) t(i)")
                    ->HasError(),
               "insert 4096 correlated rows into src_ref_tbl");
    CHECK_TRUE(!con.Query("COPY src_ref_tbl TO '" + ref_tzdb_path + "' (FORMAT TENZZA)")
                    ->HasError(),
               "export src_ref_tbl to .tzdb");

    std::string ref_err;
    std::shared_ptr<TzdbTableHandle> tz_ref = TzdbTableHandle::Open(ref_tzdb_path, ref_err);
    CHECK_TRUE(tz_ref != nullptr, "open ref .tzdb: " + ref_err);
    if (tz_ref) {
        CHECK_TRUE(tz_ref->ColumnHasRefChunks(1u),
                   "corr_id column encoded with FIXED_REF_DELTA (ColumnHasRefChunks == true)");
        CHECK_TRUE(!tz_ref->ColumnHasRefChunks(0u),
                   "base_id column not ref-encoded");

        const std::string ref_scan = "tenzza_scan_tzdb('" + ref_tzdb_path + "')";
        shared_ptr<ExecNode> root_ref =
            LowerSqlToExecTree(con, "SELECT SUM(corr_id) FROM " + ref_scan);
        CHECK_TRUE(root_ref != nullptr, "lower SUM(corr_id) on ref tzdb");
        if (root_ref) {
            (void)RunSelectorInTx(con, *root_ref, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root_ref->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "ref-codec column -> CpuOnly (P1-1)");
            CHECK_TRUE(root_ref->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] tzdb_ref_codec_not_supported",
                       "ref-codec exact reason, got: " +
                           root_ref->phys_plan.gpu_sched_ineligible_reason);
        }

        shared_ptr<ExecNode> root_base =
            LowerSqlToExecTree(con, "SELECT SUM(base_id) FROM " + ref_scan);
        CHECK_TRUE(root_base != nullptr, "lower SUM(base_id) on ref tzdb");
        if (root_base) {
            (void)RunSelectorInTx(con, *root_base, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root_base->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "non-ref column on same tzdb still routes to GpuScanAgg");
        }

        // 3. Synthetic pushed TableFilter on unresolvable / ROWID filter column -> CpuOnly.
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz_ref, 1, 4096ULL);
        scan->column_ids.push_back(ColumnIndex(COLUMN_IDENTIFIER_ROW_ID));
        scan->table_filters = make_uniq<TableFilterSet>();
        scan->table_filters->filters[2] =
            make_uniq<ConstantFilter>(ExpressionType::COMPARE_GREATERTHAN, Value::BIGINT(0));
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
            scan, 2, 3, 1, 0, LogicalType::BIGINT, 1, 0, LogicalType::BIGINT, 100ULL);
        const GpuSchedulerRouteKind r = ClassifyGpuSchedulerEligibility(nullptr, *agg);
        CHECK_TRUE(r == GpuSchedulerRouteKind::CpuOnly, "pushed ROWID table filter -> CpuOnly");
        CHECK_TRUE(agg->phys_plan.gpu_sched_ineligible_reason ==
                       "[OWNER:OPTIMIZER_ROUTE] virtual_or_unresolvable_filter_col",
                   "pushed ROWID filter exact reason, got: " +
                       agg->phys_plan.gpu_sched_ineligible_reason);
    }

    TzdbRegistry::Instance().Invalidate(ref_tzdb_path);
    std::remove(ref_tzdb_path.c_str());
}

void TestP1ComputedExprRejections(Connection &con,
                                  const std::string &tzdb_path,
                                  const std::shared_ptr<TzdbTableHandle> &tz) {
    const std::string scan_fn = "tenzza_scan_tzdb('" + tzdb_path + "')";

    // 1. SQL computed group key (GROUP BY k_int + 1) -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int + 1 AS g, COUNT(*) FROM " + scan_fn + " GROUP BY k_int + 1";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower computed group key");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "GROUP BY k_int + 1 -> CpuOnly (P1-3)");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "computed group key tagged");
        }
    }

    // 2. SQL computed agg input (SUM(v_int * 2)) -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int, SUM(v_int * 2) FROM " + scan_fn + " GROUP BY k_int";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower SUM(v_int * 2)");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "SUM(v_int * 2) -> CpuOnly (P1-3)");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "computed agg input tagged");
        }
    }

    // 3. Synthetic computed group key directly inside agg->groups[0] -> CpuOnly.
    {
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
        shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
        agg->kind = ExecNodeKind::AGGREGATE;
        agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg->group_index = 2;
        agg->aggregate_index = 3;
        vector<unique_ptr<Expression>> add_args;
        add_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(1, 0)));
        add_args.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(1)));
        agg->groups.push_back(MakeFuncExpr("+", LogicalType::BIGINT, std::move(add_args)));
        vector<unique_ptr<Expression>> cnt_args;
        agg->expressions.push_back(
            MakeAggExpr("count_star", LogicalType::BIGINT, std::move(cnt_args)));
        agg->output_bindings.push_back(ColumnBinding(2, 0));
        agg->output_bindings.push_back(ColumnBinding(3, 0));
        agg->output_types.push_back(LogicalType::BIGINT);
        agg->output_types.push_back(LogicalType::BIGINT);
        agg->children.push_back(scan);
        const GpuSchedulerRouteKind r = ClassifyGpuSchedulerEligibility(nullptr, *agg);
        CHECK_TRUE(r == GpuSchedulerRouteKind::CpuOnly, "direct computed group key -> CpuOnly");
        CHECK_TRUE(agg->phys_plan.gpu_sched_ineligible_reason ==
                       "[OWNER:OPTIMIZER_ROUTE] computed_group_key_not_supported",
                   "direct computed group key exact reason");
    }

    // 4. Synthetic computed agg input directly inside ba.children[0] -> CpuOnly.
    {
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
        shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
        agg->kind = ExecNodeKind::AGGREGATE;
        agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg->aggregate_index = 3;
        vector<unique_ptr<Expression>> mul_args;
        mul_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1, 6)));
        mul_args.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(2)));
        vector<unique_ptr<Expression>> sum_args;
        sum_args.push_back(MakeFuncExpr("*", LogicalType::INTEGER, std::move(mul_args)));
        agg->expressions.push_back(MakeAggExpr("sum", LogicalType::HUGEINT, std::move(sum_args)));
        agg->output_bindings.push_back(ColumnBinding(3, 0));
        agg->output_types.push_back(LogicalType::HUGEINT);
        agg->children.push_back(scan);
        const GpuSchedulerRouteKind r = ClassifyGpuSchedulerEligibility(nullptr, *agg);
        CHECK_TRUE(r == GpuSchedulerRouteKind::CpuOnly, "direct computed agg input -> CpuOnly");
        CHECK_TRUE(agg->phys_plan.gpu_sched_ineligible_reason ==
                       "[OWNER:OPTIMIZER_ROUTE] computed_agg_input_not_supported",
                   "direct computed agg input exact reason");
    }

    // 5. Computed join key and mismatched join key types -> CpuOnly.
    {
        const std::string sql_comp_join =
            "SELECT f.k_small, COUNT(*) FROM " + scan_fn +
            " f INNER JOIN dim_mem d ON (f.k_int + 1) = d.k_int GROUP BY f.k_small";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql_comp_join);
        CHECK_TRUE(root != nullptr, "lower computed join key");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "computed join key (f.k_int + 1) = d.k_int -> CpuOnly (P1-3)");
        }

        const std::string sql_cast_join =
            "SELECT f.k_small, COUNT(*) FROM " + scan_fn +
            " f INNER JOIN dim_mem d ON f.k_small = d.k_int GROUP BY f.k_small";
        shared_ptr<ExecNode> root_cast = LowerSqlToExecTree(con, sql_cast_join);
        CHECK_TRUE(root_cast != nullptr, "lower mismatched join key types");
        if (root_cast) {
            (void)RunSelectorInTx(con, *root_cast, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root_cast->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "mismatched SMALLINT=BIGINT cast join key -> CpuOnly (P1-3)");
        }
    }
}

void TestP1TopNAndLimitHardening(Connection &con,
                                 const std::string &tzdb_path,
                                 const std::shared_ptr<TzdbTableHandle> &tz) {
    const std::string scan_fn = "tenzza_scan_tzdb('" + tzdb_path + "')";

    // 1. Explicit NULLS FIRST -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int, SUM(v_int) AS s FROM " + scan_fn +
            " GROUP BY k_int ORDER BY s DESC NULLS FIRST LIMIT 5";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower TOP_N NULLS FIRST");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "TOP_N NULLS FIRST -> CpuOnly (P1-4)");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] topn_nulls_first_not_supported",
                       "TOP_N NULLS FIRST exact reason, got: " +
                           root->phys_plan.gpu_sched_ineligible_reason);
        }
    }

    // 2. Session default_null_order = 'NULLS_FIRST' with ORDER_DEFAULT -> CpuOnly.
    {
        CHECK_TRUE(!con.Query("SET default_null_order = 'NULLS_FIRST'")->HasError(),
                   "SET default_null_order NULLS_FIRST");
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
            scan, 2, 3, 1, 0, LogicalType::BIGINT, 1, 6, LogicalType::INTEGER, 50ULL);
        shared_ptr<ExecNode> topn = make_shared_ptr<ExecNode>();
        topn->kind = ExecNodeKind::TOP_N;
        topn->original_type = LogicalOperatorType::LOGICAL_TOP_N;
        topn->has_limit = true;
        topn->limit_val = 5;
        ExecOrderSpec ord;
        ord.type = OrderType::DESCENDING;
        ord.null_order = OrderByNullType::ORDER_DEFAULT;
        ord.expression =
            make_uniq<BoundColumnRefExpression>(LogicalType::HUGEINT, ColumnBinding(3, 0));
        topn->orders.push_back(std::move(ord));
        topn->output_bindings = agg->output_bindings;
        topn->output_types = agg->output_types;
        topn->children.push_back(agg);

        const GpuSchedulerRouteKind r = ClassifyGpuSchedulerEligibility(con.context.get(), *topn);
        CHECK_TRUE(r == GpuSchedulerRouteKind::CpuOnly,
                   "ORDER_DEFAULT under session NULLS_FIRST -> CpuOnly (P1-4)");
        CHECK_TRUE(topn->phys_plan.gpu_sched_ineligible_reason ==
                       "[OWNER:OPTIMIZER_ROUTE] topn_nulls_first_not_supported",
                   "session NULLS_FIRST exact reason");
        CHECK_TRUE(!con.Query("SET default_null_order = 'NULLS_LAST'")->HasError(),
                   "reset default_null_order NULLS_LAST");
    }

    // 3. ORDER BY AVG(v_int) DESC LIMIT 5 -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int, AVG(v_int) AS a FROM " + scan_fn +
            " GROUP BY k_int ORDER BY a DESC LIMIT 5";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower TOP_N ORDER BY AVG");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "TOP_N ORDER BY AVG -> CpuOnly (P1-4)");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] topn_order_by_avg_not_supported",
                       "TOP_N ORDER BY AVG exact reason, got: " +
                           root->phys_plan.gpu_sched_ineligible_reason);
        }
    }

    // 4. LIMIT with dynamic OFFSET expression -> CpuOnly.
    {
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
            scan, 2, 3, 1, 0, LogicalType::BIGINT, 1, 6, LogicalType::INTEGER, 50ULL);
        shared_ptr<ExecNode> lim = make_shared_ptr<ExecNode>();
        lim->kind = ExecNodeKind::LIMIT;
        lim->original_type = LogicalOperatorType::LOGICAL_LIMIT;
        lim->has_limit = true;
        lim->limit_val = 5;
        lim->expressions.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(2)));
        lim->output_bindings = agg->output_bindings;
        lim->output_types = agg->output_types;
        lim->children.push_back(agg);

        const GpuSchedulerRouteKind r = ClassifyGpuSchedulerEligibility(nullptr, *lim);
        CHECK_TRUE(r == GpuSchedulerRouteKind::CpuOnly,
                   "LIMIT with dynamic expression -> CpuOnly (P1-4)");
        CHECK_TRUE(lim->phys_plan.gpu_sched_ineligible_reason ==
                       "[OWNER:OPTIMIZER_ROUTE] limit_dynamic_expr_not_supported",
                   "LIMIT dynamic expr exact reason");
    }

    // 5. LIMIT 4294967296 (> UINT32_MAX) on both TOP_N and LIMIT -> CpuOnly.
    {
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
            scan, 2, 3, 1, 0, LogicalType::BIGINT, 1, 6, LogicalType::INTEGER, 50ULL);
        shared_ptr<ExecNode> topn = make_shared_ptr<ExecNode>();
        topn->kind = ExecNodeKind::TOP_N;
        topn->original_type = LogicalOperatorType::LOGICAL_TOP_N;
        topn->has_limit = true;
        topn->limit_val = 4294967296LL;
        ExecOrderSpec ord;
        ord.type = OrderType::DESCENDING;
        ord.null_order = OrderByNullType::NULLS_LAST;
        ord.expression =
            make_uniq<BoundColumnRefExpression>(LogicalType::HUGEINT, ColumnBinding(3, 0));
        topn->orders.push_back(std::move(ord));
        topn->output_bindings = agg->output_bindings;
        topn->output_types = agg->output_types;
        topn->children.push_back(agg);
        CHECK_TRUE(ClassifyGpuSchedulerEligibility(nullptr, *topn) ==
                       GpuSchedulerRouteKind::CpuOnly,
                   "TOP_N limit > UINT32_MAX -> CpuOnly (P1-4)");

        shared_ptr<ExecNode> lim = make_shared_ptr<ExecNode>();
        lim->kind = ExecNodeKind::LIMIT;
        lim->original_type = LogicalOperatorType::LOGICAL_LIMIT;
        lim->has_limit = true;
        lim->limit_val = 4294967296LL;
        lim->output_bindings = agg->output_bindings;
        lim->output_types = agg->output_types;
        lim->children.push_back(agg);
        CHECK_TRUE(ClassifyGpuSchedulerEligibility(nullptr, *lim) ==
                       GpuSchedulerRouteKind::CpuOnly,
                   "LIMIT > UINT32_MAX -> CpuOnly (P1-4)");
    }
}

void TestSipProbeClassification(Connection &con,
                                const std::string &tzdb_path,
                                const std::shared_ptr<TzdbTableHandle> &tz) {
    const std::string scan_fn = "tenzza_scan_tzdb('" + tzdb_path + "')";

    // 1. SQL INNER JOIN + top grouped AGGREGATE (0 build payload cols) -> GpuSipProbe.
    {
        const std::string sql =
            "SELECT f.k_small, SUM(f.v_int), COUNT(*) "
            "FROM " + scan_fn + " f INNER JOIN dim_mem d ON f.k_int = d.k_int "
            "WHERE f.v_int > 0 GROUP BY f.k_small";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower INNER JOIN + Agg");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuSipProbe,
                       "tzdb INNER JOIN + Agg -> GpuSipProbe (reason=" +
                           root->phys_plan.gpu_sched_ineligible_reason + ")");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason.empty(),
                       "INNER JOIN GpuSipProbe empty reason");
        }
    }

    // 2. P1-5: Single signed-int build column -> GpuSipProbe.
    {
        const std::string sql =
            "SELECT d.v_int, SUM(f.v_int) "
            "FROM " + scan_fn + " f INNER JOIN dim_mem d ON f.k_int = d.k_int "
            "GROUP BY d.v_int";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower SIP join agg with 1 signed-int build col");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuSipProbe,
                       "SIP join agg with 1 signed-int build col -> GpuSipProbe (reason=" +
                           root->phys_plan.gpu_sched_ineligible_reason + ")");
        }
    }

    // 3. P1-5: 2 build-side columns -> CpuOnly (sip_agg_build_payload_not_supported).
    {
        const std::string sql =
            "SELECT d.v_int, SUM(d.v_int2) "
            "FROM " + scan_fn + " f INNER JOIN dim_mem d ON f.k_int = d.k_int "
            "GROUP BY d.v_int";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower SIP join agg with 2 build cols");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "SIP join agg with 2 build cols -> CpuOnly (P1-5)");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] sip_agg_build_payload_not_supported",
                       "2 build cols exact reason, got: " +
                           root->phys_plan.gpu_sched_ineligible_reason);
        }
    }

    // 4. P1-5: DOUBLE, UBIGINT, VARCHAR build-side payloads -> CpuOnly with exact reason.
    // Note: MIN(d.v_u64) avoids DuckDB's implicit CAST(UBIGINT->HUGEINT) on SUM(UBIGINT),
    // and dim_mem.s_str has >16B strings to avoid DuckDB string compressed-materialization.
    const char *bad_build_aggs[3] = {
        "SUM(d.v_dbl)",
        "MIN(d.v_u64)",
        "COUNT(d.s_str)"
    };
    for (size_t i = 0u; i < 3u; ++i) {
        const std::string sql =
            std::string("SELECT f.k_small, ") + bad_build_aggs[i] +
            " FROM " + scan_fn + " f INNER JOIN dim_mem d ON f.k_int = d.k_int "
            "GROUP BY f.k_small";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, std::string("lower bad build payload ") + bad_build_aggs[i]);
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       std::string("SIP join agg with ") + bad_build_aggs[i] + " -> CpuOnly (P1-5)");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] sip_agg_build_payload_not_supported",
                       std::string("bad build payload exact reason for ") + bad_build_aggs[i] +
                           ", got: " + root->phys_plan.gpu_sched_ineligible_reason);
        }
    }

    // Also verify SUM(d.v_u64) (which DuckDB casts to HUGEINT) is CpuOnly, and verify
    // synthetic VARCHAR build payload hits exact sip_agg_build_payload_not_supported.
    {
        const std::string sql =
            "SELECT f.k_small, SUM(d.v_u64) FROM " + scan_fn +
            " f INNER JOIN dim_mem d ON f.k_int = d.k_int GROUP BY f.k_small";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower SUM(d.v_u64)");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "SIP join agg SUM(d.v_u64) -> CpuOnly (P1-5)");
        }

        vector<LogicalType> str_dim_types;
        str_dim_types.push_back(LogicalType::BIGINT);
        str_dim_types.push_back(LogicalType::VARCHAR);
        shared_ptr<ExecNode> probe = MakeSyntheticTzdbScan(tz, 10, 10000ULL);
        shared_ptr<ExecNode> build = MakeSyntheticMemScan(20, 100ULL, str_dim_types);
        shared_ptr<ExecNode> join = MakeSyntheticJoin(
            JoinType::INNER, probe, build, 10, 0, LogicalType::BIGINT, 20, 0,
            LogicalType::BIGINT);
        shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
        agg->kind = ExecNodeKind::AGGREGATE;
        agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg->group_index = 30;
        agg->aggregate_index = 31;
        agg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(10, 0)));
        vector<unique_ptr<Expression>> cnt_args;
        cnt_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(20, 1)));
        agg->expressions.push_back(
            MakeAggExpr("count", LogicalType::BIGINT, std::move(cnt_args)));
        agg->output_bindings.push_back(ColumnBinding(30, 0));
        agg->output_bindings.push_back(ColumnBinding(31, 0));
        agg->output_types.push_back(LogicalType::BIGINT);
        agg->output_types.push_back(LogicalType::BIGINT);
        agg->children.push_back(join);
        const GpuSchedulerRouteKind r = ClassifyGpuSchedulerEligibility(nullptr, *agg);
        CHECK_TRUE(r == GpuSchedulerRouteKind::CpuOnly,
                   "synthetic VARCHAR build payload -> CpuOnly (P1-5)");
        CHECK_TRUE(agg->phys_plan.gpu_sched_ineligible_reason ==
                       "[OWNER:OPTIMIZER_ROUTE] sip_agg_build_payload_not_supported",
                   "synthetic VARCHAR build payload exact reason, got: " +
                       agg->phys_plan.gpu_sched_ineligible_reason);
    }

    // 5. Synthetic INNER, SEMI, ANTI, LEFT + top Agg.
    vector<LogicalType> dim_types;
    dim_types.push_back(LogicalType::BIGINT);
    dim_types.push_back(LogicalType::INTEGER);
    dim_types.push_back(LogicalType::VARCHAR);

    const JoinType supported_types[4] = {
        JoinType::INNER, JoinType::SEMI, JoinType::ANTI, JoinType::LEFT
    };
    for (size_t i = 0u; i < 4u; ++i) {
        shared_ptr<ExecNode> probe = MakeSyntheticTzdbScan(tz, 10, 10000ULL);
        shared_ptr<ExecNode> build = MakeSyntheticMemScan(20, 100ULL, dim_types);
        shared_ptr<ExecNode> join = MakeSyntheticJoin(
            supported_types[i], probe, build, 10, 0, LogicalType::BIGINT, 20, 0,
            LogicalType::BIGINT);
        shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
            join, 30, 31, 10, 0, LogicalType::BIGINT, 10, 6, LogicalType::INTEGER, 50ULL);
        const GpuSchedulerRouteKind route = ClassifyGpuSchedulerEligibility(nullptr, *agg);
        CHECK_TRUE(route == GpuSchedulerRouteKind::GpuSipProbe,
                   "synthetic SIP join type idx " + std::to_string(i) + " + Agg -> GpuSipProbe");
    }

    // 6. INNER JOIN with .tzdb on RIGHT side -> GpuSipProbe.
    {
        shared_ptr<ExecNode> build_left = MakeSyntheticMemScan(20, 100ULL, dim_types);
        shared_ptr<ExecNode> probe_right = MakeSyntheticTzdbScan(tz, 10, 10000ULL);
        shared_ptr<ExecNode> join = MakeSyntheticJoin(
            JoinType::INNER, build_left, probe_right, 20, 0, LogicalType::BIGINT, 10, 0,
            LogicalType::BIGINT);
        const GpuSchedulerRouteKind route = ClassifyGpuSchedulerEligibility(nullptr, *join);
        CHECK_TRUE(route == GpuSchedulerRouteKind::GpuSipProbe,
                   "INNER JOIN with tzdb on right -> GpuSipProbe");
    }

    // 7. LEFT JOIN with non-.tzdb on LEFT and .tzdb on RIGHT -> CpuOnly.
    {
        shared_ptr<ExecNode> mem_left = MakeSyntheticMemScan(20, 100ULL, dim_types);
        shared_ptr<ExecNode> tz_right = MakeSyntheticTzdbScan(tz, 10, 10000ULL);
        shared_ptr<ExecNode> join = MakeSyntheticJoin(
            JoinType::LEFT, mem_left, tz_right, 20, 0, LogicalType::BIGINT, 10, 0,
            LogicalType::BIGINT);
        const GpuSchedulerRouteKind route = ClassifyGpuSchedulerEligibility(nullptr, *join);
        CHECK_TRUE(route == GpuSchedulerRouteKind::CpuOnly,
                   "LEFT JOIN with non-tzdb left side -> CpuOnly");
        CHECK_TRUE(StartsWith(join->phys_plan.gpu_sched_ineligible_reason,
                              "[OWNER:OPTIMIZER_ROUTE]"),
                   "LEFT JOIN non-tzdb left reason tagged");
    }

    // 8. VARCHAR equi-join key -> CpuOnly.
    {
        shared_ptr<ExecNode> probe = MakeSyntheticTzdbScan(tz, 10, 10000ULL);
        shared_ptr<ExecNode> build = MakeSyntheticMemScan(20, 100ULL, dim_types);
        shared_ptr<ExecNode> join = MakeSyntheticJoin(
            JoinType::INNER, probe, build, 10, 8, LogicalType::VARCHAR, 20, 2,
            LogicalType::VARCHAR);
        const GpuSchedulerRouteKind route = ClassifyGpuSchedulerEligibility(nullptr, *join);
        CHECK_TRUE(route == GpuSchedulerRouteKind::CpuOnly, "VARCHAR join key -> CpuOnly");
        CHECK_TRUE(StartsWith(join->phys_plan.gpu_sched_ineligible_reason,
                              "[OWNER:OPTIMIZER_ROUTE]"),
                   "VARCHAR join key reason tagged");
    }

    // 9. Non-equi join (<) -> CpuOnly.
    {
        shared_ptr<ExecNode> probe = MakeSyntheticTzdbScan(tz, 10, 10000ULL);
        shared_ptr<ExecNode> build = MakeSyntheticMemScan(20, 100ULL, dim_types);
        shared_ptr<ExecNode> join = MakeSyntheticJoin(
            JoinType::INNER, probe, build, 10, 0, LogicalType::BIGINT, 20, 0,
            LogicalType::BIGINT, ExpressionType::COMPARE_LESSTHAN);
        const GpuSchedulerRouteKind route = ClassifyGpuSchedulerEligibility(nullptr, *join);
        CHECK_TRUE(route == GpuSchedulerRouteKind::CpuOnly, "non-equi join -> CpuOnly");
        CHECK_TRUE(StartsWith(join->phys_plan.gpu_sched_ineligible_reason,
                              "[OWNER:OPTIMIZER_ROUTE]"),
                   "non-equi join reason tagged");
    }
}

void TestCpuOnlyAndP2Filters(Connection &con,
                             const std::string &tzdb_path,
                             const std::shared_ptr<TzdbTableHandle> &tz) {
    const std::string scan_fn = "tenzza_scan_tzdb('" + tzdb_path + "')";

    // 1. WINDOW -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int, ROW_NUMBER() OVER (PARTITION BY k_small ORDER BY k_int) FROM " + scan_fn;
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower WINDOW");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "WINDOW -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "WINDOW reason tagged [OWNER:OPTIMIZER_ROUTE]");
        }
    }

    // 2. ASOF_JOIN -> CpuOnly.
    {
        shared_ptr<ExecNode> asof = make_shared_ptr<ExecNode>();
        asof->kind = ExecNodeKind::ASOF_JOIN;
        asof->original_type = LogicalOperatorType::LOGICAL_ASOF_JOIN;
        asof->children.push_back(MakeSyntheticTzdbScan(tz, 1, 200ULL));
        asof->children.push_back(MakeSyntheticTzdbScan(tz, 2, 200ULL));
        const GpuSchedulerRouteKind route = ClassifyGpuSchedulerEligibility(nullptr, *asof);
        CHECK_TRUE(route == GpuSchedulerRouteKind::CpuOnly, "ASOF_JOIN -> CpuOnly");
        CHECK_TRUE(asof->phys_plan.gpu_sched_ineligible_reason ==
                       "[OWNER:OPTIMIZER_ROUTE] unsupported_operator_asof_join",
                   "ASOF_JOIN exact reason");
    }

    // 3. SET_OP (UNION ALL) -> CpuOnly.
    {
        const std::string sql =
            "SELECT k_int FROM " + scan_fn + " UNION ALL SELECT k_int FROM dim_mem";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower SET_OP");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "SET_OP -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "SET_OP reason tagged [OWNER:OPTIMIZER_ROUTE]");
        }
    }

    // 4. DISTINCT -> CpuOnly.
    {
        const std::string sql = "SELECT DISTINCT k_int FROM " + scan_fn;
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower SELECT DISTINCT");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "SELECT DISTINCT -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "SELECT DISTINCT reason tagged");
        }

        shared_ptr<ExecNode> dist = make_shared_ptr<ExecNode>();
        dist->kind = ExecNodeKind::DISTINCT;
        dist->original_type = LogicalOperatorType::LOGICAL_DISTINCT;
        dist->children.push_back(MakeSyntheticTzdbScan(tz, 1, 200ULL));
        const GpuSchedulerRouteKind route = ClassifyGpuSchedulerEligibility(nullptr, *dist);
        CHECK_TRUE(route == GpuSchedulerRouteKind::CpuOnly, "ExecNodeKind::DISTINCT -> CpuOnly");
        CHECK_TRUE(dist->phys_plan.gpu_sched_ineligible_reason ==
                       "[OWNER:OPTIMIZER_ROUTE] unsupported_operator_distinct",
                   "DISTINCT exact reason");
    }

    // 5. ORDER_BY (non-agg) -> CpuOnly.
    {
        const std::string sql = "SELECT k_int, v_int FROM " + scan_fn + " ORDER BY k_int";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower ORDER_BY");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "ORDER_BY -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "ORDER_BY reason tagged");
        }
    }

    // 6. VARCHAR GROUP BY key -> CpuOnly with EXACT reason!
    {
        const std::string sql = "SELECT s_str, COUNT(*) FROM " + scan_fn + " GROUP BY s_str";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower VARCHAR GROUP BY");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "VARCHAR GROUP BY -> CpuOnly");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] varchar_group_key_requires_string_output",
                       "VARCHAR GROUP BY exact reason, got: " +
                           root->phys_plan.gpu_sched_ineligible_reason);
        }
    }

    // 7. COUNT(DISTINCT) -> CpuOnly.
    {
        const std::string sql = "SELECT COUNT(DISTINCT v_int) FROM " + scan_fn;
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower COUNT(DISTINCT)");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "COUNT(DISTINCT) -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "COUNT(DISTINCT) reason tagged");
        }
    }

    // 8. Unsupported aggregates (MEDIAN, QUANTILE_CONT, STRING_AGG, LIST) -> CpuOnly.
    const char *unsupported_agg_names[4] = {"median", "quantile_cont", "string_agg", "list"};
    for (size_t i = 0u; i < 4u; ++i) {
        shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
        shared_ptr<ExecNode> agg = make_shared_ptr<ExecNode>();
        agg->kind = ExecNodeKind::AGGREGATE;
        agg->original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
        agg->aggregate_index = 2;
        vector<unique_ptr<Expression>> args;
        args.push_back(make_uniq<BoundColumnRefExpression>(
            LogicalType::INTEGER, ColumnBinding(1, 6)));
        agg->expressions.push_back(
            MakeAggExpr(unsupported_agg_names[i], LogicalType::DOUBLE, std::move(args)));
        agg->output_bindings.push_back(ColumnBinding(2, 0));
        agg->output_types.push_back(LogicalType::DOUBLE);
        agg->children.push_back(std::move(scan));
        const GpuSchedulerRouteKind route = ClassifyGpuSchedulerEligibility(nullptr, *agg);
        CHECK_TRUE(route == GpuSchedulerRouteKind::CpuOnly,
                   std::string("synthetic unsupported agg ") + unsupported_agg_names[i] +
                       " -> CpuOnly");
        CHECK_TRUE(StartsWith(agg->phys_plan.gpu_sched_ineligible_reason,
                              "[OWNER:OPTIMIZER_ROUTE]"),
                   std::string("synthetic unsupported agg ") + unsupported_agg_names[i] +
                       " tagged");
    }

    // 9. Non-.tzdb in-memory table -> CpuOnly.
    {
        const std::string sql = "SELECT k_int, SUM(v_int) FROM dim_mem GROUP BY k_int";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower non-tzdb in-memory agg");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "non-tzdb in-memory table -> CpuOnly");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "non-tzdb reason tagged");
        }
    }

    // 10. P2-4: HAVING (post-aggregate filter) -> exact reason.
    {
        const std::string sql =
            "SELECT k_int, SUM(v_int) FROM " + scan_fn +
            " GROUP BY k_int HAVING SUM(v_int) > 10";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower HAVING");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "HAVING -> CpuOnly (P2-4)");
            CHECK_TRUE(root->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] post_aggregate_filter_having_not_supported",
                       "HAVING exact reason, got: " +
                           root->phys_plan.gpu_sched_ineligible_reason);
        }
    }

    // 11. P2-2: FLOAT/DOUBLE IN_FILTER & COMPARE_IN -> CpuOnly.
    {
        // SQL with 6-item DOUBLE IN list (avoids small-IN OR rewrite).
        const std::string sql =
            "SELECT COUNT(*) FROM " + scan_fn +
            " WHERE v_dbl IN (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower DOUBLE 6-item IN filter");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "DOUBLE 6-item IN SQL -> CpuOnly (P2-2)");
            CHECK_TRUE(StartsWith(root->phys_plan.gpu_sched_ineligible_reason,
                                  "[OWNER:OPTIMIZER_ROUTE]"),
                       "DOUBLE 6-item IN SQL reason tagged");
        }

        // Direct synthetic TableFilterType::IN_FILTER on DOUBLE column -> exact reason.
        {
            shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
            scan->table_filters = make_uniq<TableFilterSet>();
            vector<Value> dbl_vals;
            dbl_vals.push_back(Value::DOUBLE(1.0));
            dbl_vals.push_back(Value::DOUBLE(2.0));
            scan->table_filters->filters[7] = make_uniq<InFilter>(std::move(dbl_vals));
            shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
                scan, 2, 3, 1, 0, LogicalType::BIGINT, 1, 6, LogicalType::INTEGER, 50ULL);
            const GpuSchedulerRouteKind r = ClassifyGpuSchedulerEligibility(nullptr, *agg);
            CHECK_TRUE(r == GpuSchedulerRouteKind::CpuOnly,
                       "synthetic DOUBLE InFilter -> CpuOnly (P2-2)");
            CHECK_TRUE(agg->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] floating_in_filter_not_supported",
                       "synthetic DOUBLE InFilter exact reason, got: " +
                           agg->phys_plan.gpu_sched_ineligible_reason);
        }

        // Direct synthetic FILTER with ExpressionType::COMPARE_IN on DOUBLE -> exact reason.
        {
            shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
            shared_ptr<ExecNode> filt = make_shared_ptr<ExecNode>();
            filt->kind = ExecNodeKind::FILTER;
            filt->original_type = LogicalOperatorType::LOGICAL_FILTER;
            unique_ptr<BoundOperatorExpression> in_op = make_uniq<BoundOperatorExpression>(
                ExpressionType::COMPARE_IN, LogicalType::BOOLEAN);
            in_op->children.push_back(
                make_uniq<BoundColumnRefExpression>(LogicalType::DOUBLE, ColumnBinding(1, 7)));
            in_op->children.push_back(make_uniq<BoundConstantExpression>(Value::DOUBLE(1.0)));
            in_op->children.push_back(make_uniq<BoundConstantExpression>(Value::DOUBLE(2.0)));
            filt->expressions.push_back(std::move(in_op));
            filt->output_bindings = scan->output_bindings;
            filt->output_types = scan->output_types;
            filt->children.push_back(scan);
            shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
                filt, 2, 3, 1, 0, LogicalType::BIGINT, 1, 6, LogicalType::INTEGER, 50ULL);
            const GpuSchedulerRouteKind r = ClassifyGpuSchedulerEligibility(nullptr, *agg);
            CHECK_TRUE(r == GpuSchedulerRouteKind::CpuOnly,
                       "synthetic DOUBLE COMPARE_IN -> CpuOnly (P2-2)");
            CHECK_TRUE(agg->phys_plan.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] floating_in_predicate_not_supported",
                       "synthetic DOUBLE COMPARE_IN exact reason, got: " +
                           agg->phys_plan.gpu_sched_ineligible_reason);
        }
    }

    // 12. P2-2: Unsupported temporal part (isodow, millennium) & TIME/TIMESTAMP_TZ -> CpuOnly.
    {
        const std::string sql_iso =
            "SELECT COUNT(*) FROM " + scan_fn + " WHERE EXTRACT('isodow' FROM k_date) = 1";
        shared_ptr<ExecNode> root_iso = LowerSqlToExecTree(con, sql_iso);
        if (root_iso) {
            (void)RunSelectorInTx(con, *root_iso, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root_iso->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "EXTRACT('isodow') -> CpuOnly (P2-2)");
        }

        const std::string sql_trunc =
            "SELECT COUNT(*) FROM " + scan_fn +
            " WHERE DATE_TRUNC('millennium', k_ts) > TIMESTAMP '2000-01-01 00:00:00'";
        shared_ptr<ExecNode> root_tr = LowerSqlToExecTree(con, sql_trunc);
        if (root_tr) {
            (void)RunSelectorInTx(con, *root_tr, ExecutionTier::Tier2Spec);
            CHECK_TRUE(root_tr->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "DATE_TRUNC('millennium') -> CpuOnly (P2-2)");
        }

        // TIME / TIMESTAMP_TZ group keys rejected.
        const LogicalType bad_time_types[2] = {LogicalType::TIME, LogicalType::TIMESTAMP_TZ};
        for (size_t i = 0u; i < 2u; ++i) {
            shared_ptr<ExecNode> scan = MakeSyntheticTzdbScan(tz, 1, 200ULL);
            shared_ptr<ExecNode> agg = MakeSyntheticGroupedAgg(
                scan, 2, 3, 1, 0, bad_time_types[i], 1, 6, LogicalType::INTEGER, 50ULL);
            CHECK_TRUE(ClassifyGpuSchedulerEligibility(nullptr, *agg) ==
                           GpuSchedulerRouteKind::CpuOnly,
                       "TIME/TIMESTAMP_TZ group key -> CpuOnly (P2-2)");
        }
    }
}

void TestTierSymmetry(Connection &con, const std::string &tzdb_path) {
    const std::string scan_fn = "tenzza_scan_tzdb('" + tzdb_path + "')";
    const std::string queries[4] = {
        "SELECT k_int, SUM(v_int), COUNT(*) FROM " + scan_fn + " GROUP BY k_int",
        "SELECT f.k_small, SUM(f.v_int) FROM " + scan_fn +
            " f INNER JOIN dim_mem d ON f.k_int = d.k_int GROUP BY f.k_small",
        "SELECT s_str, COUNT(*) FROM " + scan_fn + " GROUP BY s_str",
        "SELECT k_int, ROW_NUMBER() OVER (PARTITION BY k_small ORDER BY k_int) FROM " + scan_fn
    };
    const GpuSchedulerRouteKind expected[4] = {
        GpuSchedulerRouteKind::GpuScanAgg,
        GpuSchedulerRouteKind::GpuSipProbe,
        GpuSchedulerRouteKind::CpuOnly,
        GpuSchedulerRouteKind::CpuOnly
    };

    for (size_t i = 0u; i < 4u; ++i) {
        shared_ptr<ExecNode> root_t2 = LowerSqlToExecTree(con, queries[i]);
        shared_ptr<ExecNode> root_t1 = LowerSqlToExecTree(con, queries[i]);
        CHECK_TRUE(root_t2 != nullptr && root_t1 != nullptr,
                   "lower symmetry query " + std::to_string(i));
        if (!root_t2 || !root_t1) continue;
        (void)RunSelectorInTx(con, *root_t2, ExecutionTier::Tier2Spec);
        (void)RunSelectorInTx(con, *root_t1, ExecutionTier::Tier1Base);

        CHECK_TRUE(root_t2->phys_plan.gpu_sched_route == expected[i],
                   "Tier2Spec expected route on query " + std::to_string(i));
        CHECK_TRUE(root_t1->phys_plan.gpu_sched_route == root_t2->phys_plan.gpu_sched_route,
                   "Tier1Base == Tier2Spec gpu_sched_route on query " + std::to_string(i));
        CHECK_TRUE(root_t1->phys_plan.gpu_sched_supports_spill ==
                       root_t2->phys_plan.gpu_sched_supports_spill,
                   "Tier1Base == Tier2Spec gpu_sched_supports_spill on query " + std::to_string(i));
        CHECK_TRUE(root_t1->phys_plan.gpu_sched_ineligible_reason ==
                       root_t2->phys_plan.gpu_sched_ineligible_reason,
                   "Tier1Base == Tier2Spec gpu_sched_ineligible_reason on query " +
                       std::to_string(i));
    }
}

void TestTightVramPrecheckSuppression(Connection &con, const std::string &tzdb_path) {
    const std::string scan_fn = "tenzza_scan_tzdb('" + tzdb_path + "')";
    const std::string eligible_sql =
        "SELECT k_int, SUM(v_int) FROM " + scan_fn + " GROUP BY k_int";
    const std::string ineligible_sql =
        "SELECT s_str, COUNT(*) FROM " + scan_fn + " GROUP BY s_str";

    // Use a 128-byte budget so even small 10-200 group breakers exceed VRAM in Selector 6.
    const uint64_t tight_budget = 128ULL;

    // 1. Policy == CPU -> skip_gpu_over_vram MUST be preserved!
    CHECK_TRUE(!con.Query("SET tenzza_scheduler = 'cpu'")->HasError(), "SET scheduler cpu");
    {
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, eligible_sql);
        CHECK_TRUE(root != nullptr, "lower eligible under cpu policy");
        if (root) {
            const PhysicalPlanSelectionReport rep =
                RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec, tight_budget);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuSpillAgg,
                       "tight-VRAM unfiltered grouped tzdb agg classified as GpuSpillAgg");
            CHECK_TRUE(root->phys_plan.skip_gpu_over_vram && rep.skip_gpu_over_vram,
                       "policy == CPU preserves skip_gpu_over_vram under tight VRAM");
        }
    }

    // 2. Policy == AUTO -> skip_gpu_over_vram MUST be suppressed on eligible route!
    CHECK_TRUE(!con.Query("SET tenzza_scheduler = 'auto'")->HasError(), "SET scheduler auto");
    {
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, eligible_sql);
        CHECK_TRUE(root != nullptr, "lower eligible under auto policy");
        if (root) {
            const PhysicalPlanSelectionReport rep =
                RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec, tight_budget);
            CHECK_TRUE(root->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::GpuSpillAgg,
                       "AUTO tight-VRAM grouped tzdb agg classified as GpuSpillAgg");
            CHECK_TRUE(!root->phys_plan.skip_gpu_over_vram && !rep.skip_gpu_over_vram,
                       "policy == AUTO suppresses skip_gpu_over_vram on GpuScheduler route");
            CHECK_TRUE(!rep.telemetry.vram_precheck_skipped,
                       "policy == AUTO clears telemetry.vram_precheck_skipped");
        }
    }

    // 3. Policy == GPU -> skip_gpu_over_vram suppressed on eligible route, preserved on CpuOnly!
    CHECK_TRUE(!con.Query("SET tenzza_scheduler = 'gpu'")->HasError(), "SET scheduler gpu");
    {
        shared_ptr<ExecNode> root_ok = LowerSqlToExecTree(con, eligible_sql);
        CHECK_TRUE(root_ok != nullptr, "lower eligible under gpu policy");
        if (root_ok) {
            const PhysicalPlanSelectionReport rep =
                RunSelectorInTx(con, *root_ok, ExecutionTier::Tier2Spec, tight_budget);
            CHECK_TRUE(!root_ok->phys_plan.skip_gpu_over_vram && !rep.skip_gpu_over_vram,
                       "policy == GPU suppresses skip_gpu_over_vram on eligible route");
        }

        shared_ptr<ExecNode> root_bad = LowerSqlToExecTree(con, ineligible_sql);
        CHECK_TRUE(root_bad != nullptr, "lower ineligible under gpu policy");
        if (root_bad) {
            const PhysicalPlanSelectionReport rep =
                RunSelectorInTx(con, *root_bad, ExecutionTier::Tier2Spec, tight_budget);
            CHECK_TRUE(root_bad->phys_plan.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "VARCHAR GROUP BY stays CpuOnly");
            CHECK_TRUE(root_bad->phys_plan.skip_gpu_over_vram && rep.skip_gpu_over_vram,
                       "CpuOnly route preserves skip_gpu_over_vram even under policy == GPU");
        }
    }

    // 4. P2-1: client_ctx == nullptr honors TENZZA_SCHEDULER env (unset -> suppress; cpu -> preserve).
    {
        ScopedEnvOverride clear_env("TENZZA_SCHEDULER", nullptr);
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, eligible_sql);
        CHECK_TRUE(root != nullptr, "lower eligible with null client_ctx (env unset)");
        if (root) {
            const PhysicalPlanSelectionReport rep =
                RunSelectorWithTier(nullptr, *root, ExecutionTier::Tier2Spec, tight_budget);
            CHECK_TRUE(!root->phys_plan.skip_gpu_over_vram && !rep.skip_gpu_over_vram,
                       "null client_ctx + unset env suppresses skip_gpu_over_vram");
        }
    }
    {
        ScopedEnvOverride cpu_env("TENZZA_SCHEDULER", "cpu");
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, eligible_sql);
        CHECK_TRUE(root != nullptr, "lower eligible with null client_ctx (TENZZA_SCHEDULER=cpu)");
        if (root) {
            const PhysicalPlanSelectionReport rep =
                RunSelectorWithTier(nullptr, *root, ExecutionTier::Tier2Spec, tight_budget);
            CHECK_TRUE(root->phys_plan.skip_gpu_over_vram && rep.skip_gpu_over_vram,
                       "null client_ctx + TENZZA_SCHEDULER=cpu preserves skip_gpu_over_vram (P2-1)");
        }
    }

    CHECK_TRUE(!con.Query("SET tenzza_scheduler = 'auto'")->HasError(), "reset scheduler auto");
}

void TestPipelineGraphPropagation(Connection &con, const std::string &tzdb_path) {
    const std::string scan_fn = "tenzza_scan_tzdb('" + tzdb_path + "')";

    // 1. Unfiltered grouped agg -> BuildGpuPipelineGraph propagates GpuScanAgg + supports_spill=true.
    {
        const std::string sql =
            "SELECT k_int, SUM(v_int) FROM " + scan_fn + " GROUP BY k_int";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower graph propagation unfiltered eligible");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            GpuPipelineGraph graph;
            PipelineBuildMetadata meta;
            CHECK_TRUE(BuildGpuPipelineGraph(*root, graph, &meta), "BuildGpuPipelineGraph ok");
            CHECK_TRUE(graph.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "graph.gpu_sched_route == GpuScanAgg");
            CHECK_TRUE(graph.gpu_sched_supports_spill,
                       "unfiltered graph.gpu_sched_supports_spill == true");
            CHECK_TRUE(graph.gpu_sched_ineligible_reason.empty(),
                       "graph.gpu_sched_ineligible_reason empty");
            bool found_routed_stage = false;
            for (size_t i = 0u; i < graph.stages.size(); ++i) {
                if (graph.stages[i].gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg) {
                    found_routed_stage = true;
                }
            }
            CHECK_TRUE(found_routed_stage, "at least one GpuPipelineStage stamped GpuScanAgg");
        }
    }

    // 2. Filtered grouped agg -> BuildGpuPipelineGraph propagates GpuScanAgg + supports_spill=false.
    {
        const std::string sql =
            "SELECT k_int, SUM(v_int) FROM " + scan_fn + " WHERE v_int > 0 GROUP BY k_int";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower graph propagation filtered eligible");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            GpuPipelineGraph graph;
            CHECK_TRUE(BuildGpuPipelineGraph(*root, graph), "BuildGpuPipelineGraph filtered ok");
            CHECK_TRUE(graph.gpu_sched_route == GpuSchedulerRouteKind::GpuScanAgg,
                       "filtered graph.gpu_sched_route == GpuScanAgg");
            CHECK_TRUE(!graph.gpu_sched_supports_spill,
                       "filtered graph.gpu_sched_supports_spill == false (P1-2)");
        }
    }

    // 3. Ineligible VARCHAR group key -> BuildGpuPipelineGraph propagates CpuOnly + exact reason.
    {
        const std::string sql = "SELECT s_str, COUNT(*) FROM " + scan_fn + " GROUP BY s_str";
        shared_ptr<ExecNode> root = LowerSqlToExecTree(con, sql);
        CHECK_TRUE(root != nullptr, "lower graph propagation ineligible");
        if (root) {
            (void)RunSelectorInTx(con, *root, ExecutionTier::Tier2Spec);
            GpuPipelineGraph graph;
            CHECK_TRUE(BuildGpuPipelineGraph(*root, graph), "BuildGpuPipelineGraph ineligible ok");
            CHECK_TRUE(graph.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly,
                       "graph.gpu_sched_route == CpuOnly");
            CHECK_TRUE(!graph.gpu_sched_supports_spill,
                       "graph.gpu_sched_supports_spill == false");
            CHECK_TRUE(graph.gpu_sched_ineligible_reason ==
                           "[OWNER:OPTIMIZER_ROUTE] varchar_group_key_requires_string_output",
                       "graph carries exact ineligible reason");
        }
    }
}

} // namespace

int main() {
    TestRouteKindNames();

    const std::string tzdb_path = MakeTempTzdbPath("routing_test");
    std::remove(tzdb_path.c_str());

    DuckDB db(nullptr);
    LoadTenzzaStatic(db);
    Connection con(db);

    CHECK_TRUE(!con.Query(
                       "CREATE TABLE src_fact("
                       "k_int BIGINT, "
                       "k_small SMALLINT, "
                       "k_bool BOOLEAN, "
                       "k_date DATE, "
                       "k_ts TIMESTAMP, "
                       "k_dec DECIMAL(10, 2), "
                       "v_int INTEGER, "
                       "v_dbl DOUBLE, "
                       "s_str VARCHAR)")
                    ->HasError(),
               "create src_fact");
    CHECK_TRUE(!con.Query(
                       "INSERT INTO src_fact "
                       "SELECT i::BIGINT, "
                       "       (i % 7)::SMALLINT, "
                       "       (i % 2 = 0), "
                       "       DATE '2024-01-01' + INTERVAL (i % 30) DAY, "
                       "       TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i) MINUTE, "
                       "       (i * 1.25)::DECIMAL(10, 2), "
                       "       (i % 50)::INTEGER, "
                       "       (i * 0.5)::DOUBLE, "
                       "       'grp_' || (i % 10)::VARCHAR "
                       "FROM range(1, 201) t(i)")
                    ->HasError(),
               "insert 200 rows into src_fact");
    CHECK_TRUE(!con.Query("COPY src_fact TO '" + tzdb_path + "' (FORMAT TENZZA)")->HasError(),
               "export src_fact to temp .tzdb");

    CHECK_TRUE(
        !con.Query("CREATE TABLE fact_companion AS SELECT * FROM src_fact WHERE 1 = 0")->HasError(),
        "create fact_companion metadata stub");
    TzdbRegistry::Instance().RegisterTablePath(":memory:", "fact_companion", tzdb_path);

    CHECK_TRUE(!con.Query(
                       "CREATE TABLE dim_mem("
                       "k_int BIGINT, "
                       "v_int INTEGER, "
                       "v_int2 INTEGER, "
                       "v_dbl DOUBLE, "
                       "v_u64 UBIGINT, "
                       "s_str VARCHAR)")
                    ->HasError(),
               "create dim_mem");
    CHECK_TRUE(!con.Query(
                       "INSERT INTO dim_mem "
                       "SELECT i::BIGINT, "
                       "       (i * 3)::INTEGER, "
                       "       (i * 5)::INTEGER, "
                       "       (i * 0.25)::DOUBLE, "
                       "       (i * 7)::UBIGINT, "
                       "       CASE WHEN i % 10 = 0 THEN NULL "
                       "            ELSE 'long_dim_payload_string_' || i::VARCHAR END "
                       "FROM range(1, 51) t(i)")
                    ->HasError(),
               "insert 50 rows into dim_mem");

    std::string open_err;
    std::shared_ptr<TzdbTableHandle> tz = TzdbTableHandle::Open(tzdb_path, open_err);
    CHECK_TRUE(tz != nullptr, "open temp .tzdb handle: " + open_err);

    if (tz) {
        TestScanAggAndTopN(con, tzdb_path);
        TestSpillAggClassification(tz);
        TestP1VirtualRowIdAndRefCodec(con);
        TestP1ComputedExprRejections(con, tzdb_path, tz);
        TestP1TopNAndLimitHardening(con, tzdb_path, tz);
        TestSipProbeClassification(con, tzdb_path, tz);
        TestCpuOnlyAndP2Filters(con, tzdb_path, tz);
        TestTierSymmetry(con, tzdb_path);
        TestTightVramPrecheckSuppression(con, tzdb_path);
        TestPipelineGraphPropagation(con, tzdb_path);
    }

    TzdbRegistry::Instance().Invalidate(tzdb_path);
    TzdbRegistry::Instance().UnregisterTablePath(":memory:", "fact_companion");
    std::remove(tzdb_path.c_str());

    if (g_failures > 0) {
        std::cerr << "tenzza_gpu_scheduler_routing_test FAILED with " << g_failures
                  << " failure(s)." << std::endl;
        return 1;
    }
    std::cout << "tenzza_gpu_scheduler_routing_test PASSED (all S5a routing + P1/P2 hardening checks)."
              << std::endl;
    return 0;
}
