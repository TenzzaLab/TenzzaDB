// SPDX-License-Identifier: Apache-2.0
// Standalone C++11 unit tests for unified Fragment IR, bottom-up FragmentPushdown,
// PhysicalGpuFragmentSource, PhysicalGpuFragmentOperator, and compatibility bridge.
// Strict -std=c++11.

#include "planner/fragment_ir.hpp"
#include "planner/fragment_pushdown.hpp"
#include "runtime/physical_gpu_fragment.hpp"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/planner.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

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

duckdb::unique_ptr<duckdb::LogicalOperator> PlanOptimized(duckdb::Connection &con,
                                                          const std::string &sql,
                                                          bool run_optimizer) {
    duckdb::Parser parser;
    parser.ParseQuery(sql);
    CHECK_TRUE(!parser.statements.empty(), "Parser produced statement for: " + sql);
    duckdb::Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    duckdb::unique_ptr<duckdb::LogicalOperator> plan = std::move(planner.plan);
    if (run_optimizer && plan) {
        duckdb::Optimizer optimizer(*planner.binder, *con.context);
        plan = optimizer.Optimize(std::move(plan));
    }
    if (plan) {
        plan->ResolveOperatorTypes();
    }
    return plan;
}

bool GraphContainsKind(const duckdb::tqex::FragmentNode *node,
                       duckdb::tqex::FragmentOpKind target) {
    if (!node) {
        return false;
    }
    if (node->op_kind == target) {
        return true;
    }
    for (size_t i = 0; i < node->children.size(); ++i) {
        if (GraphContainsKind(node->children[i].get(), target)) {
            return true;
        }
    }
    return false;
}

const duckdb::tqex::FragmentNode *FindFirstNodeOfKind(const duckdb::tqex::FragmentNode *node,
                                                      duckdb::tqex::FragmentOpKind target) {
    if (!node) {
        return nullptr;
    }
    if (node->op_kind == target) {
        return node;
    }
    for (size_t i = 0; i < node->children.size(); ++i) {
        const duckdb::tqex::FragmentNode *found = FindFirstNodeOfKind(node->children[i].get(), target);
        if (found) {
            return found;
        }
    }
    return nullptr;
}

std::string SerializeQueryResult(duckdb::MaterializedQueryResult &res) {
    if (res.HasError()) {
        return std::string("ERROR:") + res.GetError();
    }
    std::ostringstream oss;
    oss << "rows=" << res.RowCount() << ";cols=" << res.ColumnCount() << "|";
    for (duckdb::idx_t r = 0; r < res.RowCount(); ++r) {
        for (duckdb::idx_t c = 0; c < res.ColumnCount(); ++c) {
            if (c > 0) {
                oss << ",";
            }
            const duckdb::Value val = res.GetValue(c, r);
            oss << (val.IsNull() ? "NULL" : val.ToString());
        }
        oss << ";";
    }
    return oss.str();
}

void SeedStandardTables(duckdb::Connection &con) {
    CHECK_TRUE(!con.Query("CREATE TABLE t_metrics ("
                          "  id INTEGER, grp INTEGER, val BIGINT, label VARCHAR);"
                          "INSERT INTO t_metrics VALUES"
                          "  (1, 10, 100, 'alpha'),"
                          "  (2, 10, 200, 'beta'),"
                          "  (3, 20, 300, 'alpha'),"
                          "  (4, 20, NULL, 'gamma'),"
                          "  (5, 30, 500, 'delta'),"
                          "  (6, 30, 50, 'alpha'),"
                          "  (7, NULL, 75, 'omega'),"
                          "  (8, 10, 100, 'alpha');"
                          "CREATE TABLE t_dims (id INTEGER, weight BIGINT, tag VARCHAR);"
                          "INSERT INTO t_dims VALUES"
                          "  (1, 2, 'x'),"
                          "  (2, 3, 'y'),"
                          "  (3, 4, 'x'),"
                          "  (5, 5, 'z'),"
                          "  (6, 1, 'y'),"
                          "  (8, 2, 'x');")
                    ->HasError(),
               "seed t_metrics and t_dims");
}

// ============================================================================
// Test 1: All 14 FragmentOpKind Classifications & <= 10 LogicalOpClass Mapping
// ============================================================================

void TestAll14FragmentOpKindsAndLogicalClassMapping() {
    using namespace duckdb;
    using namespace duckdb::tqex;

    // 1a. Verify exhaustive FragmentOpToLogicalClass over all 14 FragmentOpKinds.
    std::set<uint8_t> mapped_classes;
    for (uint8_t k = 0; k < static_cast<uint8_t>(TQEX_FRAGMENT_OP_KIND_COUNT); ++k) {
        const FragmentOpKind kind = static_cast<FragmentOpKind>(k);
        const char *kname = FragmentOpKindToName(kind);
        CHECK_TRUE(kname != nullptr && std::strcmp(kname, "UNKNOWN") != 0,
                   "FragmentOpKindToName valid for kind " + std::to_string(k));

        const LogicalOpClass cls = FragmentOpToLogicalClass(kind);
        const uint8_t cls_u8 = static_cast<uint8_t>(cls);
        CHECK_TRUE(cls_u8 < static_cast<uint8_t>(TQEX_LOGICAL_OP_CLASS_COUNT),
                   "FragmentOpToLogicalClass within <= 10 LogicalOpClass bounds");
        const char *cname = LogicalOpClassToName(cls);
        CHECK_TRUE(cname != nullptr && std::strcmp(cname, "UNKNOWN") != 0,
                   "LogicalOpClassToName valid for class " + std::to_string(cls_u8));
        mapped_classes.insert(cls_u8);
    }
    CHECK_TRUE(mapped_classes.size() <= static_cast<size_t>(TQEX_LOGICAL_OP_CLASS_COUNT),
               "Total mapped LogicalOpClass count <= 10");
    CHECK_TRUE(mapped_classes.size() >= 7u,
               "FragmentOpToLogicalClass covers distinct relational classes");

    // 1b. Verify real DuckDB logical trees classify all 14 FragmentOpKinds bottom-up
    // and tag SCAN nodes via StorageSourceFactory::ClassifyLogicalGet.
    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedStandardTables(con);

    std::set<uint8_t> observed_kinds;
    auto inspect_sql = [&](const std::string &sql, bool optimize,
                           FragmentOpKind expected_kind, const std::string &desc) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanOptimized(con, sql, optimize);
        TqexSupportDecision dec;
        unique_ptr<FragmentNode> root = FragmentPushdown::BuildFragmentGraph(*plan, dec);
        CHECK_TRUE(root != nullptr && dec.supported, "BuildFragmentGraph succeeded for " + desc);
        if (root) {
            const bool has_kind = GraphContainsKind(root.get(), expected_kind);
            CHECK_TRUE(has_kind, "Graph contains expected FragmentOpKind for " + desc);
            if (has_kind) {
                observed_kinds.insert(static_cast<uint8_t>(expected_kind));
            }
            // Verify post-order bottom-up IDs: root node_id == NodeCount - 1
            FragmentPlan fp;
            fp.root = std::move(root);
            const size_t n = fp.NodeCount();
            CHECK_TRUE(n >= 1u && fp.root->node_id == static_cast<uint32_t>(n - 1),
                       "Bottom-up post-order node_id assignment for " + desc);
            const std::string json = fp.ToSummaryJson();
            CHECK_TRUE(json.find("\"node_count\":") != std::string::npos &&
                           json.find(FragmentOpKindToName(expected_kind)) != std::string::npos,
                       "ToSummaryJson serializes " + desc);
        }
        con.Rollback();
    };

    // SCAN, FILTER, PROJECTION, AGGREGATE, HASH_JOIN, ORDER, TOP_N, LIMIT, DISTINCT,
    // WINDOW, SET_OP, CTE_REF, DELIM_JOIN, NESTED_LOOP_JOIN
    inspect_sql("SELECT id, val FROM t_metrics", true, FragmentOpKind::SCAN, "SCAN");
    inspect_sql("SELECT id, val FROM t_metrics WHERE val > 150", false, FragmentOpKind::FILTER,
                "FILTER");
    inspect_sql("SELECT id, val + 1 FROM t_metrics", true, FragmentOpKind::PROJECTION,
                "PROJECTION");
    inspect_sql("SELECT grp, SUM(val) FROM t_metrics GROUP BY grp", true, FragmentOpKind::AGGREGATE,
                "AGGREGATE");
    inspect_sql("SELECT a.id, b.weight FROM t_metrics a JOIN t_dims b ON a.id = b.id", true,
                FragmentOpKind::HASH_JOIN, "HASH_JOIN");
    inspect_sql("SELECT id, val FROM t_metrics ORDER BY val DESC", true, FragmentOpKind::ORDER,
                "ORDER");
    inspect_sql("SELECT id, val FROM t_metrics ORDER BY val DESC LIMIT 3", true,
                FragmentOpKind::TOP_N, "TOP_N");
    inspect_sql("SELECT id, val FROM t_metrics LIMIT 3 OFFSET 1", true, FragmentOpKind::LIMIT,
                "LIMIT");
    inspect_sql("SELECT DISTINCT grp FROM t_metrics", false, FragmentOpKind::DISTINCT, "DISTINCT");
    inspect_sql("SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM t_metrics", true,
                FragmentOpKind::WINDOW, "WINDOW");
    inspect_sql("SELECT id FROM t_metrics UNION ALL SELECT id FROM t_dims", true,
                FragmentOpKind::SET_OP, "SET_OP(UNION)");
    inspect_sql("SELECT id FROM t_metrics INTERSECT SELECT id FROM t_dims", true,
                FragmentOpKind::SET_OP, "SET_OP(INTERSECT)");
    inspect_sql("SELECT id FROM t_metrics EXCEPT SELECT id FROM t_dims", true,
                FragmentOpKind::SET_OP, "SET_OP(EXCEPT)");
    inspect_sql("WITH cte AS MATERIALIZED (SELECT id, val FROM t_metrics WHERE val > 0) "
                "SELECT a.id, b.val FROM cte a JOIN cte b ON a.id = b.id",
                true, FragmentOpKind::CTE_REF, "CTE_REF");
    inspect_sql("SELECT a.id FROM t_metrics a CROSS JOIN t_dims b", true,
                FragmentOpKind::NESTED_LOOP_JOIN, "NESTED_LOOP_JOIN(CROSS_PRODUCT)");
    inspect_sql("SELECT m.id FROM t_metrics m WHERE m.val > "
                "(SELECT d.weight FROM t_dims d WHERE d.id < m.id ORDER BY d.weight DESC LIMIT 1)",
                false, FragmentOpKind::DELIM_JOIN, "DELIM_JOIN(correlated)");

    // Also explicitly verify LogicalAnyJoin -> HASH_JOIN, flipped DELIM_JOIN -> DELIM_JOIN,
    // and StorageSourceFactory::ClassifyLogicalGet tagging for DUCKDB / PARQUET / VORTEX!
    {
        LogicalAnyJoin any_join(JoinType::INNER);
        FragmentOpKind k = FragmentOpKind::SCAN;
        CHECK_TRUE(FragmentPushdown::ClassifyLogicalOperator(any_join, k) &&
                       k == FragmentOpKind::HASH_JOIN,
                   "LOGICAL_ANY_JOIN classifies as HASH_JOIN");

        LogicalComparisonJoin right_delim(JoinType::INNER, LogicalOperatorType::LOGICAL_DELIM_JOIN);
        right_delim.delim_flipped = true;
        right_delim.children.push_back(make_uniq<LogicalDummyScan>(0));
        right_delim.children.push_back(make_uniq<LogicalDummyScan>(1));
        TqexSupportDecision dec;
        unique_ptr<FragmentNode> delim_node =
            FragmentPushdown::BuildFragmentGraph(right_delim, dec);
        CHECK_TRUE(delim_node != nullptr && delim_node->op_kind == FragmentOpKind::DELIM_JOIN &&
                       delim_node->op_summary == "RIGHT_DELIM_JOIN",
                   "Flipped LOGICAL_DELIM_JOIN classifies as DELIM_JOIN (RIGHT_DELIM_JOIN)");

        // StorageBackendKind tagging on SCAN nodes via StorageSourceFactory::ClassifyLogicalGet.
        const char *fn_names[3] = {"seq_scan", "read_parquet", "read_vortex"};
        const StorageBackendKind expected_backends[3] = {
            StorageBackendKind::DUCKDB, StorageBackendKind::PARQUET, StorageBackendKind::VORTEX};
        for (int i = 0; i < 3; ++i) {
            TableFunction tf(fn_names[i], {}, nullptr, nullptr);
            vector<LogicalType> ts;
            ts.push_back(LogicalType::INTEGER);
            vector<string> ns;
            ns.push_back("c0");
            LogicalGet get(static_cast<idx_t>(i), tf, nullptr, ts, ns);
            TqexSupportDecision sdec;
            unique_ptr<FragmentNode> scan_node = FragmentPushdown::BuildFragmentGraph(get, sdec);
            CHECK_TRUE(scan_node != nullptr && scan_node->op_kind == FragmentOpKind::SCAN &&
                           scan_node->storage_backend == expected_backends[i],
                       std::string("SCAN node tagged with expected StorageBackendKind for ") +
                           fn_names[i]);
        }

        // Unsupported DDL operator fails closed with UNSUPPORTED_LOGICAL_OPERATOR.
        con.BeginTransaction();
        unique_ptr<LogicalOperator> bad_ddl =
            PlanOptimized(con, "CREATE TABLE t_ddl_check (x INTEGER)", false);
        FragmentOpKind bad_k = FragmentOpKind::SCAN;
        CHECK_TRUE(bad_ddl != nullptr && !FragmentPushdown::ClassifyLogicalOperator(*bad_ddl, bad_k),
                   "DDL operator rejected by ClassifyLogicalOperator");
        TqexSupportDecision bad_dec;
        unique_ptr<FragmentNode> bad_node = FragmentPushdown::BuildFragmentGraph(*bad_ddl, bad_dec);
        CHECK_TRUE(!bad_node && bad_dec.code == TqexSupportCode::UNSUPPORTED_LOGICAL_OPERATOR,
                   "BuildFragmentGraph fails closed on DDL with UNSUPPORTED_LOGICAL_OPERATOR");
        con.Rollback();
    }

    CHECK_TRUE(observed_kinds.size() == static_cast<size_t>(TQEX_FRAGMENT_OP_KIND_COUNT),
               "All 14 FragmentOpKinds observed from real DuckDB SQL plans (got " +
                   std::to_string(observed_kinds.size()) + ")");

    // Verify ungrouped vs grouped AGGREGATE op_class specialization.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> ungrouped =
            PlanOptimized(con, "SELECT COUNT(*), SUM(val) FROM t_metrics", true);
        TqexSupportDecision dec;
        unique_ptr<FragmentNode> root = FragmentPushdown::BuildFragmentGraph(*ungrouped, dec);
        const FragmentNode *agg = FindFirstNodeOfKind(root.get(), FragmentOpKind::AGGREGATE);
        CHECK_TRUE(agg != nullptr && agg->op_class == LogicalOpClass::UNGROUPED_AGG,
                   "Ungrouped aggregate maps to LogicalOpClass::UNGROUPED_AGG");
    }
    {
        unique_ptr<LogicalOperator> grouped =
            PlanOptimized(con, "SELECT grp, COUNT(*) FROM t_metrics GROUP BY grp", true);
        TqexSupportDecision dec;
        unique_ptr<FragmentNode> root = FragmentPushdown::BuildFragmentGraph(*grouped, dec);
        const FragmentNode *agg = FindFirstNodeOfKind(root.get(), FragmentOpKind::AGGREGATE);
        CHECK_TRUE(agg != nullptr && agg->op_class == LogicalOpClass::GROUPED_AGG,
                   "Grouped aggregate maps to LogicalOpClass::GROUPED_AGG");
    }
    con.Rollback();

    std::cout << "[PASS] All 14 FragmentOpKinds & <= 10 LogicalOpClass mapping" << std::endl;
}

// ============================================================================
// Test 2: WHOLE_QUERY_ROOT Childless Contract & Fail-Closed Behavior
// ============================================================================

void TestWholeQueryRootContractAndFailClosed() {
    using namespace duckdb;
    using namespace duckdb::tqex;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedStandardTables(con);

    // 2a. Supported whole-query plan under TQEX_GPU & require_native: strictly childless (0).
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan =
            PlanOptimized(con, "SELECT COUNT(*), SUM(val) FROM t_metrics", true);
        FragmentPushdownOptions opts;
        opts.mode = TqexExecutionMode::TQEX_GPU;
        opts.require_native = true;
        opts.device = "auto";
        opts.prepare_bridged_native_plan = false;

        FragmentPushdownResult res = FragmentPushdown::Run(*con.context, plan, opts);
        CHECK_TRUE(res.pushed_down, "WHOLE_QUERY_ROOT pushes down supported aggregate query");
        CHECK_TRUE(res.ownership_mode == FragmentOwnershipMode::WHOLE_QUERY_ROOT,
                   "ownership_mode == WHOLE_QUERY_ROOT");
        CHECK_TRUE(res.total_native_physical_children == 0,
                   "WHOLE_QUERY_ROOT has native_physical_children == 0");
        CHECK_TRUE(res.plan != nullptr && res.plan->IsWholeQuery() &&
                       res.plan->native_physical_children == 0 &&
                       res.plan->support_code == TqexSupportCode::SUPPORTED &&
                       res.plan->bridged_native_plan != nullptr,
                   "WHOLE_QUERY_ROOT FragmentPlan carries childless bridged NativePlan");

        // Verify PhysicalPlanGenerator creates a strictly childless PhysicalGpuFragmentSource.
        ColumnBindingResolver resolver;
        resolver.VisitOperator(*plan);
        PhysicalPlanGenerator ppg(*con.context);
        unique_ptr<PhysicalPlan> phys = ppg.Plan(std::move(plan));
        CHECK_TRUE(phys != nullptr, "PhysicalPlanGenerator succeeded on WHOLE_QUERY_ROOT");
        if (phys) {
            const PhysicalOperator &phys_root = phys->Root();
            const auto *src = dynamic_cast<const PhysicalGpuFragmentSource *>(&phys_root);
            CHECK_TRUE(src != nullptr, "Physical root is PhysicalGpuFragmentSource");
            CHECK_TRUE(phys_root.IsSource() && !phys_root.IsSink(),
                       "PhysicalGpuFragmentSource is source-only");
            CHECK_TRUE(phys_root.children.empty() && src->NativePhysicalChildren() == 0,
                       "WHOLE_QUERY_ROOT PhysicalGpuFragmentSource is strictly childless");
        }
    }
    con.Rollback();

    // 2b. Unsupported query under require_native MUST fail closed with non-SUPPORTED code and
    // must NEVER splice mixed-mode operators.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanOptimized(
            con, "SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t_metrics", true);
        FragmentPushdownOptions opts;
        opts.mode = TqexExecutionMode::AUTO;
        opts.require_native = true;

        FragmentPushdownResult res = FragmentPushdown::Run(*con.context, plan, opts);
        CHECK_TRUE(!res.pushed_down, "Unsupported --require-native query fails closed");
        CHECK_TRUE(res.decision.code != TqexSupportCode::SUPPORTED &&
                       res.decision.code != TqexSupportCode::NOT_EVALUATED,
                   "Fail-closed decision has stable non-SUPPORTED TqexSupportCode");
        CHECK_TRUE(res.total_native_physical_children == 0,
                   "Fail-closed plan has 0 native_physical_children");
        CHECK_TRUE(plan->type != LogicalOperatorType::LOGICAL_EXTENSION_OPERATOR,
                   "Original logical plan left unmodified on fail-closed decline");

        // Direct RewriteMixedMode call also rejects require_native=true!
        FragmentPushdownResult mixed_rejected =
            FragmentPushdown::RewriteMixedMode(*con.context, plan, opts);
        CHECK_TRUE(!mixed_rejected.pushed_down,
                   "RewriteMixedMode refuses when require_native == true");
    }
    con.Rollback();

    // 2c. MODE_DUCKDB returns MODE_DUCKDB and performs no rewrite.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan =
            PlanOptimized(con, "SELECT COUNT(*) FROM t_metrics", true);
        FragmentPushdownOptions opts;
        opts.mode = TqexExecutionMode::DUCKDB;
        FragmentPushdownResult res = FragmentPushdown::Run(*con.context, plan, opts);
        CHECK_TRUE(!res.pushed_down && res.decision.code == TqexSupportCode::MODE_DUCKDB,
                   "MODE_DUCKDB declines cleanly with TqexSupportCode::MODE_DUCKDB");
    }
    con.Rollback();

    std::cout << "[PASS] WHOLE_QUERY_ROOT childless contract & fail-closed behavior" << std::endl;
}

// ============================================================================
// Test 3: LEAF_SOURCE (PhysicalGpuFragmentSource) Env Controls & End-to-End Exec
// ============================================================================

struct TestOptimizerHookState : public duckdb::OptimizerExtensionInfo {
    duckdb::tqex::FragmentPushdownOptions options;
    duckdb::tqex::FragmentPushdownResult last_result;
    duckdb::shared_ptr<duckdb::tqex::TqexClientContextState> hook_state;
    bool active;

    TestOptimizerHookState() : active(false) {}
};

void RunTestMixedOptimizer(duckdb::OptimizerExtensionInput &input,
                           duckdb::unique_ptr<duckdb::LogicalOperator> &plan) {
    if (!input.info || !plan) {
        return;
    }
    auto *state = static_cast<TestOptimizerHookState *>(input.info.get());
    if (!state->active) {
        return;
    }
    state->last_result = duckdb::tqex::FragmentPushdown::RewriteMixedMode(
        input.context, plan, state->options, state->hook_state);
}

void TestLeafSourcePushdownAndEnvControls() {
    using namespace duckdb;
    using namespace duckdb::tqex;

    // Reference baseline DuckDB instance (no fragment pushdown).
    DBConfig base_cfg;
    base_cfg.options.maximum_threads = 2;
    DuckDB base_db(nullptr, &base_cfg);
    Connection base_con(base_db);
    SeedStandardTables(base_con);

    // Target DuckDB instance with mixed-mode FragmentPushdown optimizer extension.
    shared_ptr<TestOptimizerHookState> test_state(new TestOptimizerHookState());
    DBConfig frag_cfg;
    frag_cfg.options.maximum_threads = 2;
    DuckDB frag_db(nullptr, &frag_cfg);
    Connection frag_con(frag_db);
    SeedStandardTables(frag_con);
    test_state->hook_state = GetOrCreateTqexState(*frag_con.context);
    OptimizerExtension ext;
    ext.optimizer_info = test_state;
    ext.optimize_function = RunTestMixedOptimizer;
    DBConfig::GetConfig(*frag_con.context).optimizer_extensions.push_back(std::move(ext));

    const std::string leaf_sql =
        "SELECT grp, COUNT(*), SUM(val), MIN(val), MAX(val), COUNT(DISTINCT label) "
        "FROM t_metrics WHERE id >= 1 GROUP BY grp ORDER BY grp NULLS LAST";

    auto expected_res = base_con.Query(leaf_sql);
    const std::string expected_str = SerializeQueryResult(*expected_res);
    CHECK_TRUE(!expected_res->HasError() && expected_res->RowCount() == 4,
               "Baseline leaf query succeeded with 4 groups");

    // 3a. TQEX_GPU_SUBTREE_PUSHDOWN=0 must disable LEAF_SOURCE pushdown cleanly.
    {
        ScopedEnvVar disable_guard("TQEX_GPU_SUBTREE_PUSHDOWN", "0");
        ScopedEnvVar fb_clear("FORCE_CPU_FALLBACK", nullptr);
        CHECK_TRUE(!FragmentPushdown::IsSubtreePushdownEnabled(),
                   "IsSubtreePushdownEnabled() == false when TQEX_GPU_SUBTREE_PUSHDOWN=0");

        test_state->options = FragmentPushdownOptions();
        test_state->options.mode = TqexExecutionMode::AUTO;
        test_state->options.require_native = false;
        test_state->options.allow_leaf_source = true;
        test_state->options.allow_streaming_operator = true;
        test_state->options.leaf_min_rows = 0;
        test_state->active = true;
        auto res = frag_con.Query(leaf_sql);
        test_state->active = false;

        CHECK_TRUE(!res->HasError(), "Query succeeds with TQEX_GPU_SUBTREE_PUSHDOWN=0");
        CHECK_TRUE(SerializeQueryResult(*res) == expected_str,
                   "Exact result parity with TQEX_GPU_SUBTREE_PUSHDOWN=0");
        CHECK_TRUE(test_state->last_result.leaf_sources_pushed == 0 &&
                       !test_state->last_result.pushed_down,
                   "TQEX_GPU_SUBTREE_PUSHDOWN=0 prevents LEAF_SOURCE pushdown");
    }

    // 3b. Enabled LEAF_SOURCE executes end-to-end through PhysicalGpuFragmentSource (children==0).
    {
        ScopedEnvVar enable_guard("TQEX_GPU_SUBTREE_PUSHDOWN", "1");
        ScopedEnvVar fb_clear("FORCE_CPU_FALLBACK", nullptr);
        ScopedEnvVar sub_fb_clear("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK", nullptr);
        CHECK_TRUE(FragmentPushdown::IsSubtreePushdownEnabled(),
                   "IsSubtreePushdownEnabled() == true when TQEX_GPU_SUBTREE_PUSHDOWN=1");
        CHECK_TRUE(!FragmentPushdown::IsForceCpuFallbackEnabled(),
                   "IsForceCpuFallbackEnabled() == false by default");

        test_state->options = FragmentPushdownOptions();
        test_state->options.mode = TqexExecutionMode::AUTO;
        test_state->options.require_native = false;
        test_state->options.allow_leaf_source = true;
        test_state->options.allow_streaming_operator = false;
        test_state->options.leaf_min_rows = 0;
        test_state->active = true;
        auto res = frag_con.Query(leaf_sql);
        test_state->active = false;

        CHECK_TRUE(!res->HasError(),
                   "LEAF_SOURCE query succeeded end-to-end: " +
                       (res->HasError() ? res->GetError() : std::string("ok")));
        CHECK_TRUE(test_state->last_result.pushed_down &&
                       test_state->last_result.leaf_sources_pushed == 1 &&
                       test_state->last_result.total_native_physical_children == 0,
                   "LEAF_SOURCE pushed 1 childless PhysicalGpuFragmentSource");
        CHECK_TRUE(SerializeQueryResult(*res) == expected_str,
                   "LEAF_SOURCE end-to-end output matches DuckDB oracle exactly (" +
                       SerializeQueryResult(*res) + " vs " + expected_str + ")");
        const TqexHookSnapshot snap = test_state->hook_state->Snapshot();
        CHECK_TRUE(snap.native_physical_children == 0 && snap.selected_engine == "tqex",
                   "LEAF_SOURCE records native_physical_children == 0 in hook snapshot");
    }

    // 3c. FORCE_CPU_FALLBACK=1 respected by PhysicalGpuFragmentSource while producing exact output.
    {
        ScopedEnvVar enable_guard("TQEX_GPU_SUBTREE_PUSHDOWN", "1");
        ScopedEnvVar fb_guard("FORCE_CPU_FALLBACK", "1");
        CHECK_TRUE(FragmentPushdown::IsForceCpuFallbackEnabled(),
                   "IsForceCpuFallbackEnabled() == true when FORCE_CPU_FALLBACK=1");

        const idx_t before_fb = test_state->hook_state->Snapshot().cpu_fallback_executions;
        test_state->active = true;
        auto res = frag_con.Query(leaf_sql);
        test_state->active = false;

        CHECK_TRUE(!res->HasError(), "LEAF_SOURCE succeeds with FORCE_CPU_FALLBACK=1");
        CHECK_TRUE(test_state->last_result.leaf_sources_pushed == 1,
                   "LEAF_SOURCE still planned when FORCE_CPU_FALLBACK=1");
        CHECK_TRUE(SerializeQueryResult(*res) == expected_str,
                   "LEAF_SOURCE FORCE_CPU_FALLBACK=1 output matches DuckDB oracle exactly");
        const TqexHookSnapshot after_snap = test_state->hook_state->Snapshot();
        CHECK_TRUE(after_snap.cpu_fallback_executions > before_fb,
                   "FORCE_CPU_FALLBACK=1 incremented cpu_fallback_executions");
        CHECK_TRUE(after_snap.kernel_tier == "duckdb_fallback" &&
                       after_snap.operator_family == "subtree_cpu_fallback",
                   "FORCE_CPU_FALLBACK=1 recorded duckdb_fallback / subtree_cpu_fallback");
    }

    std::cout << "[PASS] LEAF_SOURCE env controls & end-to-end DuckDB table execution" << std::endl;
}

// ============================================================================
// Test 4: STREAMING_OPERATOR (PhysicalGpuFragmentOperator) Non-Leaf Execution
// ============================================================================

void TestStreamingOperatorIngestionAndOutput() {
    using namespace duckdb;
    using namespace duckdb::tqex;

    DBConfig base_cfg;
    base_cfg.options.maximum_threads = 2;
    DuckDB base_db(nullptr, &base_cfg);
    Connection base_con(base_db);
    SeedStandardTables(base_con);

    shared_ptr<TestOptimizerHookState> test_state(new TestOptimizerHookState());
    DBConfig frag_cfg;
    frag_cfg.options.maximum_threads = 2;
    DuckDB frag_db(nullptr, &frag_cfg);
    Connection frag_con(frag_db);
    SeedStandardTables(frag_con);
    test_state->hook_state = GetOrCreateTqexState(*frag_con.context);
    OptimizerExtension ext;
    ext.optimizer_info = test_state;
    ext.optimize_function = RunTestMixedOptimizer;
    DBConfig::GetConfig(*frag_con.context).optimizer_extensions.push_back(std::move(ext));

    // 4a. Multi-table join with streaming non-leaf filter + grouped aggregate + order above JOIN.
    {
        ScopedEnvVar enable_guard("TQEX_GPU_SUBTREE_PUSHDOWN", "1");
        ScopedEnvVar fb_clear("FORCE_CPU_FALLBACK", nullptr);
        ScopedEnvVar sub_fb_clear("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK", nullptr);

        const std::string join_stream_sql =
            "SELECT m.grp, COUNT(*), SUM(m.val * d.weight), AVG(m.val) "
            "FROM t_metrics m JOIN t_dims d ON m.id = d.id "
            "WHERE d.weight >= 2 "
            "GROUP BY m.grp "
            "ORDER BY m.grp ASC";

        auto expected_res = base_con.Query(join_stream_sql);
        const std::string expected_str = SerializeQueryResult(*expected_res);
        CHECK_TRUE(!expected_res->HasError() && expected_res->RowCount() == 3,
                   "Baseline join+agg query returned 3 rows");

        test_state->options = FragmentPushdownOptions();
        test_state->options.mode = TqexExecutionMode::AUTO;
        test_state->options.require_native = false;
        test_state->options.allow_leaf_source = true;
        test_state->options.allow_streaming_operator = true;
        test_state->options.leaf_min_rows = 0;

        // First verify the physical plan explicitly contains PhysicalGpuFragmentOperator with
        // native_physical_children >= 1!
        frag_con.BeginTransaction();
        {
            unique_ptr<LogicalOperator> plan = PlanOptimized(frag_con, join_stream_sql, true);
            FragmentPushdownResult mix = FragmentPushdown::RewriteMixedMode(
                *frag_con.context, plan, test_state->options, test_state->hook_state);
            CHECK_TRUE(mix.pushed_down && mix.streaming_operators_pushed >= 1 &&
                           mix.total_native_physical_children >= 1,
                       "Mixed mode pushed >= 1 STREAMING_OPERATOR above JOIN");

            ColumnBindingResolver resolver;
            resolver.VisitOperator(*plan);
            PhysicalPlanGenerator ppg(*frag_con.context);
            unique_ptr<PhysicalPlan> phys = ppg.Plan(std::move(plan));
            CHECK_TRUE(phys != nullptr, "PhysicalPlanGenerator succeeded on mixed plan");
            if (phys) {
                CHECK_TRUE(PhysicalPlanContainsGpuFragmentOperator(phys->Root()),
                           "Physical plan contains PhysicalGpuFragmentOperator");
                CHECK_TRUE(PhysicalPlanContainsGpuFragmentSource(phys->Root()),
                           "Physical plan also contains childless PhysicalGpuFragmentSource leaves");
                CHECK_TRUE(CountGpuFragmentPhysicalChildren(phys->Root()) >= 1,
                           "PhysicalGpuFragmentOperator reports native_physical_children >= 1");
            }
        }
        frag_con.Rollback();

        // Execute end-to-end through DuckDB Executor (Sink -> Combine -> Finalize -> GetData).
        test_state->active = true;
        auto res = frag_con.Query(join_stream_sql);
        test_state->active = false;

        CHECK_TRUE(!res->HasError(),
                   "STREAMING_OPERATOR join+agg executed cleanly: " +
                       (res->HasError() ? res->GetError() : std::string("ok")));
        CHECK_TRUE(test_state->last_result.streaming_operators_pushed >= 1 &&
                       test_state->last_result.total_native_physical_children >= 1,
                   "STREAMING_OPERATOR pushed with native_physical_children >= 1");
        CHECK_TRUE(SerializeQueryResult(*res) == expected_str,
                   "STREAMING_OPERATOR output matches DuckDB oracle exactly (" +
                       SerializeQueryResult(*res) + " vs " + expected_str + ")");
        CHECK_TRUE(test_state->hook_state->Snapshot().native_physical_children >= 1,
                   "Hook snapshot records exact native_physical_children >= 1");
    }

    // 4b. Unary STREAMING_OPERATOR directly ingesting DuckDB PhysicalTableScan DataChunks
    // (TOP_N, LIMIT, DISTINCT, FILTER+PROJECTION).
    {
        const char *stream_queries[3] = {
            "SELECT id, val FROM t_metrics WHERE val IS NOT NULL ORDER BY val DESC, id ASC LIMIT 3 OFFSET 1",
            "SELECT DISTINCT grp, label FROM t_metrics ORDER BY grp NULLS LAST, label ASC",
            "SELECT id, val + 10 AS v2 FROM t_metrics WHERE grp = 10 ORDER BY id ASC",
        };
        test_state->options = FragmentPushdownOptions();
        test_state->options.mode = TqexExecutionMode::AUTO;
        test_state->options.require_native = false;
        test_state->options.allow_leaf_source = false;
        test_state->options.allow_streaming_operator = true;

        for (int q = 0; q < 3; ++q) {
            auto expected_res = base_con.Query(stream_queries[q]);
            const std::string expected_str = SerializeQueryResult(*expected_res);
            CHECK_TRUE(!expected_res->HasError(), "Baseline streaming query succeeded");

            test_state->active = true;
            auto res = frag_con.Query(stream_queries[q]);
            test_state->active = false;

            CHECK_TRUE(!res->HasError(),
                       std::string("Streaming query ") + std::to_string(q) + " succeeded: " +
                           (res->HasError() ? res->GetError() : std::string("ok")));
            CHECK_TRUE(test_state->last_result.streaming_operators_pushed >= 1 &&
                           test_state->last_result.total_native_physical_children >= 1,
                       std::string("Streaming query ") + std::to_string(q) +
                           " pushed PhysicalGpuFragmentOperator with native_physical_children >= 1");
            CHECK_TRUE(SerializeQueryResult(*res) == expected_str,
                       std::string("Streaming query ") + std::to_string(q) +
                           " matches oracle (" + SerializeQueryResult(*res) + " vs " +
                           expected_str + ")");
        }
    }

    std::cout << "[PASS] STREAMING_OPERATOR DataChunk ingestion & exact output" << std::endl;
}

// ============================================================================
// Test 5: Compatibility Bridge Detection (STAGE_GRAPH_BRIDGE)
// ============================================================================

void TestCompatibilityBridgeDetection() {
    using namespace duckdb;
    using namespace duckdb::tqex;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedStandardTables(con);

    // 5a. Multi-stage join + aggregate tree detected as STAGE_GRAPH_BRIDGE.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> join_agg_plan = PlanOptimized(
            con,
            "SELECT m.grp, SUM(m.val + d.weight) "
            "FROM t_metrics m JOIN t_dims d ON m.id = d.id GROUP BY m.grp",
            true);
        FragmentPushdownOptions opts;
        opts.mode = TqexExecutionMode::AUTO;
        opts.require_native = false;
        shared_ptr<FragmentPlan> fp = FragmentPushdown::AnalyzeWholeQuery(*join_agg_plan, opts);
        CHECK_TRUE(fp != nullptr && fp->root != nullptr,
                   "AnalyzeWholeQuery built FragmentNode graph for join+aggregate");
        if (fp && fp->root) {
            CHECK_TRUE(FragmentPushdown::RequiresStageGraphBridge(*fp->root),
                       "RequiresStageGraphBridge == true for join+aggregate");
            CHECK_TRUE(fp->backend == FragmentExecutionBackend::STAGE_GRAPH_BRIDGE &&
                           fp->has_stage_graph_bridge,
                       "Join+aggregate FragmentPlan tagged STAGE_GRAPH_BRIDGE");
            const std::string json = fp->ToSummaryJson();
            CHECK_TRUE(json.find("\"STAGE_GRAPH_BRIDGE\"") != std::string::npos &&
                           json.find("\"has_stage_graph_bridge\":true") != std::string::npos,
                       "ToSummaryJson exposes STAGE_GRAPH_BRIDGE metadata");
        }
    }
    con.Rollback();

    // 5b. Two-level stacked aggregate tree detected as STAGE_GRAPH_BRIDGE.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> stacked_agg = PlanOptimized(
            con,
            "SELECT COUNT(*), MAX(s) FROM (SELECT grp, SUM(val) AS s FROM t_metrics GROUP BY grp)",
            true);
        FragmentPushdownOptions opts;
        opts.mode = TqexExecutionMode::AUTO;
        shared_ptr<FragmentPlan> fp = FragmentPushdown::AnalyzeWholeQuery(*stacked_agg, opts);
        CHECK_TRUE(fp != nullptr && fp->root != nullptr &&
                       FragmentPushdown::RequiresStageGraphBridge(*fp->root) &&
                       fp->backend == FragmentExecutionBackend::STAGE_GRAPH_BRIDGE &&
                       fp->has_stage_graph_bridge,
                   "Stacked multi-stage aggregate tagged STAGE_GRAPH_BRIDGE");
    }
    con.Rollback();

    // 5c. Supported join ungrouped aggregate & CPU-only hybrid mode carry bridged_native_plan
    // with STAGE_GRAPH_BRIDGE.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> ungrouped_join = PlanOptimized(
            con,
            "SELECT SUM(m.val) FROM t_metrics m JOIN t_dims d ON m.id = d.id",
            true);
        FragmentPushdownOptions opts;
        opts.mode = TqexExecutionMode::TQEX_HYBRID;
        opts.device = "cpu";
        shared_ptr<FragmentPlan> fp = FragmentPushdown::AnalyzeWholeQuery(*ungrouped_join, opts);
        CHECK_TRUE(fp != nullptr && fp->backend == FragmentExecutionBackend::STAGE_GRAPH_BRIDGE &&
                       fp->has_stage_graph_bridge,
                   "CPU-hybrid join aggregate tagged STAGE_GRAPH_BRIDGE");
    }
    con.Rollback();

    // 5d. Single-stage query under TQEX_HYBRID+cpu uses compatibility bridge with bridged_native_plan,
    // while under TQEX_GPU single-stage does NOT claim RequiresStageGraphBridge.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> single_stage =
            PlanOptimized(con, "SELECT COUNT(*), SUM(val) FROM t_metrics", true);
        FragmentPushdownOptions gpu_opts;
        gpu_opts.mode = TqexExecutionMode::TQEX_GPU;
        gpu_opts.device = "cuda:0";
        shared_ptr<FragmentPlan> gpu_fp =
            FragmentPushdown::AnalyzeWholeQuery(*single_stage, gpu_opts);
        CHECK_TRUE(gpu_fp != nullptr && gpu_fp->root != nullptr &&
                       !FragmentPushdown::RequiresStageGraphBridge(*gpu_fp->root) &&
                       gpu_fp->support_code == TqexSupportCode::SUPPORTED &&
                       gpu_fp->bridged_native_plan != nullptr &&
                       gpu_fp->backend == FragmentExecutionBackend::LEGACY_NATIVE_PLAN &&
                       !gpu_fp->has_stage_graph_bridge,
                   "Single-stage GPU query delegates via LEGACY_NATIVE_PLAN (not stage bridge)");

        FragmentPushdownOptions cpu_opts;
        cpu_opts.mode = TqexExecutionMode::TQEX_HYBRID;
        cpu_opts.device = "cpu";
        shared_ptr<FragmentPlan> cpu_fp =
            FragmentPushdown::AnalyzeWholeQuery(*single_stage, cpu_opts);
        CHECK_TRUE(cpu_fp != nullptr && cpu_fp->support_code == TqexSupportCode::SUPPORTED &&
                       cpu_fp->bridged_native_plan != nullptr &&
                       cpu_fp->backend == FragmentExecutionBackend::STAGE_GRAPH_BRIDGE &&
                       cpu_fp->has_stage_graph_bridge,
                   "CPU-only hybrid query bridges cleanly via STAGE_GRAPH_BRIDGE");
    }
    con.Rollback();

    std::cout << "[PASS] Compatibility bridge detection (STAGE_GRAPH_BRIDGE)" << std::endl;
}

} // namespace

int main() {
    TestAll14FragmentOpKindsAndLogicalClassMapping();
    TestWholeQueryRootContractAndFailClosed();
    TestLeafSourcePushdownAndEnvControls();
    TestStreamingOperatorIngestionAndOutput();
    TestCompatibilityBridgeDetection();

    if (g_failures > 0) {
        std::cerr << "FAILED: " << g_failures << " test assertion(s) failed." << std::endl;
        return 1;
    }
    std::cout << "ALL FRAGMENT PUSHDOWN TESTS PASSED." << std::endl;
    return 0;
}
