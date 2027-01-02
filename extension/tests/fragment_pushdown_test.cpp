// SPDX-License-Identifier: Apache-2.0
// Standalone C++11 unit tests for unified Fragment IR, bottom-up FragmentPushdown,
// PhysicalGpuFragmentSource, PhysicalGpuFragmentOperator, and compatibility bridge.
// Strict -std=c++11.

#include "planner/fragment_ir.hpp"
#include "planner/fragment_pushdown.hpp"
#include "executor/physical_gpu_fragment.hpp"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/planner.hpp"

#include <cmath>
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

bool GraphContainsKind(const duckdb::tenzza::FragmentNode *node,
                       duckdb::tenzza::FragmentOpKind target) {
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

const duckdb::tenzza::FragmentNode *FindFirstNodeOfKind(const duckdb::tenzza::FragmentNode *node,
                                                      duckdb::tenzza::FragmentOpKind target) {
    if (!node) {
        return nullptr;
    }
    if (node->op_kind == target) {
        return node;
    }
    for (size_t i = 0; i < node->children.size(); ++i) {
        const duckdb::tenzza::FragmentNode *found = FindFirstNodeOfKind(node->children[i].get(), target);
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
    using namespace duckdb::tenzza;

    // 1a. Verify exhaustive FragmentOpToLogicalClass over all 14 FragmentOpKinds.
    std::set<uint8_t> mapped_classes;
    for (uint8_t k = 0; k < static_cast<uint8_t>(TENZZA_FRAGMENT_OP_KIND_COUNT); ++k) {
        const FragmentOpKind kind = static_cast<FragmentOpKind>(k);
        const char *kname = FragmentOpKindToName(kind);
        CHECK_TRUE(kname != nullptr && std::strcmp(kname, "UNKNOWN") != 0,
                   "FragmentOpKindToName valid for kind " + std::to_string(k));

        const LogicalOpClass cls = FragmentOpToLogicalClass(kind);
        const uint8_t cls_u8 = static_cast<uint8_t>(cls);
        CHECK_TRUE(cls_u8 < static_cast<uint8_t>(TENZZA_LOGICAL_OP_CLASS_COUNT),
                   "FragmentOpToLogicalClass within <= 10 LogicalOpClass bounds");
        const char *cname = LogicalOpClassToName(cls);
        CHECK_TRUE(cname != nullptr && std::strcmp(cname, "UNKNOWN") != 0,
                   "LogicalOpClassToName valid for class " + std::to_string(cls_u8));
        mapped_classes.insert(cls_u8);
    }
    CHECK_TRUE(mapped_classes.size() <= static_cast<size_t>(TENZZA_LOGICAL_OP_CLASS_COUNT),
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
        TenzzaSupportDecision dec;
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
        TenzzaSupportDecision dec;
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
            TenzzaSupportDecision sdec;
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
        TenzzaSupportDecision bad_dec;
        unique_ptr<FragmentNode> bad_node = FragmentPushdown::BuildFragmentGraph(*bad_ddl, bad_dec);
        CHECK_TRUE(!bad_node && bad_dec.code == TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR,
                   "BuildFragmentGraph fails closed on DDL with UNSUPPORTED_LOGICAL_OPERATOR");
        con.Rollback();
    }

    CHECK_TRUE(observed_kinds.size() == static_cast<size_t>(TENZZA_FRAGMENT_OP_KIND_COUNT),
               "All 14 FragmentOpKinds observed from real DuckDB SQL plans (got " +
                   std::to_string(observed_kinds.size()) + ")");

    // Verify ungrouped vs grouped AGGREGATE op_class specialization.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> ungrouped =
            PlanOptimized(con, "SELECT COUNT(*), SUM(val) FROM t_metrics", true);
        TenzzaSupportDecision dec;
        unique_ptr<FragmentNode> root = FragmentPushdown::BuildFragmentGraph(*ungrouped, dec);
        const FragmentNode *agg = FindFirstNodeOfKind(root.get(), FragmentOpKind::AGGREGATE);
        CHECK_TRUE(agg != nullptr && agg->op_class == LogicalOpClass::UNGROUPED_AGG,
                   "Ungrouped aggregate maps to LogicalOpClass::UNGROUPED_AGG");
    }
    {
        unique_ptr<LogicalOperator> grouped =
            PlanOptimized(con, "SELECT grp, COUNT(*) FROM t_metrics GROUP BY grp", true);
        TenzzaSupportDecision dec;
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
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedStandardTables(con);

    // 2a. Supported whole-query plan under GPU & require_native: strictly childless (0).
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan =
            PlanOptimized(con, "SELECT COUNT(*), SUM(val) FROM t_metrics", true);
        FragmentPushdownOptions opts;
        opts.mode = TenzzaExecutionMode::GPU;
        opts.require_native = true;
        opts.device = "auto";
        opts.allow_gpu_fragment_executor = true;
        opts.require_gpu_runtime_ready = false;

        FragmentPushdownResult res = FragmentPushdown::Run(*con.context, plan, opts);
        CHECK_TRUE(res.pushed_down, "WHOLE_QUERY_ROOT pushes down supported aggregate query");
        CHECK_TRUE(res.ownership_mode == FragmentOwnershipMode::WHOLE_QUERY_ROOT,
                   "ownership_mode == WHOLE_QUERY_ROOT");
        CHECK_TRUE(res.total_native_physical_children == 0,
                   "WHOLE_QUERY_ROOT has native_physical_children == 0");
        CHECK_TRUE(res.plan != nullptr && res.plan->IsWholeQuery() &&
                       res.plan->native_physical_children == 0 &&
                       res.plan->backend == FragmentExecutionBackend::FAST_GPU_NATIVE &&
                       res.plan->support_code == TenzzaSupportCode::SUPPORTED &&
                       res.plan->exec_root != nullptr,
                   "WHOLE_QUERY_ROOT FragmentPlan carries childless GPU-native ExecNode");

        // Verify PhysicalPlanGenerator creates a strictly childless PhysicalGpuFragmentSource.
        ColumnBindingResolver resolver;
        resolver.VisitOperator(*plan);
        PhysicalPlanGenerator ppg(*con.context);
        unique_ptr<PhysicalPlan> phys = ppg.Plan(std::move(plan));
        CHECK_TRUE(phys != nullptr, "PhysicalPlanGenerator succeeded on WHOLE_QUERY_ROOT");
        if (phys) {
            const PhysicalOperator &phys_root = phys->Root();
            const auto *src = dynamic_cast<const PhysicalGpuFragmentSource *>(&phys_root);
            const auto frag_plan = GetGpuFragmentPlanIfSource(phys_root);
            CHECK_TRUE(PhysicalPlanContainsGpuFragmentSource(phys_root) && frag_plan != nullptr,
                       "Physical root is PhysicalGpuFragmentSource");
            CHECK_TRUE(phys_root.IsSource() && !phys_root.IsSink(),
                       "PhysicalGpuFragmentSource is source-only");
            CHECK_TRUE(phys_root.children.empty() &&
                           CountGpuFragmentPhysicalChildren(phys_root) == 0 &&
                           (!src || src->NativePhysicalChildren() == 0),
                       "WHOLE_QUERY_ROOT PhysicalGpuFragmentSource is strictly childless");
            CHECK_TRUE(!src || frag_plan == src->GetFragmentPlan(),
                       "GetGpuFragmentPlanIfSource returns source FragmentPlan");
            CHECK_TRUE(!PhysicalPlanContainsGpuSubtreeMultiAgg(phys_root),
                       "WHOLE_QUERY_ROOT does not report subtree multi-agg");
            CHECK_TRUE(PhysicalPlanMatchesFragmentPolicy(phys_root, ExecutionTier::Tier2Spec, ""),
                       "Compiled policy matches Tier2Spec with no disabled rules");
            CHECK_TRUE(!PhysicalPlanMatchesFragmentPolicy(phys_root, ExecutionTier::Tier1Base, ""),
                       "Compiled policy detects execution tier drift");
            CHECK_TRUE(!PhysicalPlanMatchesFragmentPolicy(phys_root, ExecutionTier::Tier2Spec,
                                                          "DictPropagation"),
                       "Compiled policy detects disabled-rule drift");
        }
    }
    con.Rollback();

    // 2b. Unsupported query (non-binary collation) under require_native MUST fail closed with
    // non-SUPPORTED code and must NEVER splice mixed-mode operators.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanOptimized(
            con, "SELECT id, label FROM t_metrics WHERE label COLLATE NOCASE = 'alpha'", true);
        FragmentPushdownOptions opts;
        opts.mode = TenzzaExecutionMode::AUTO;
        opts.require_native = true;
        opts.allow_gpu_fragment_executor = true;
        opts.require_gpu_runtime_ready = false;

        FragmentPushdownResult res = FragmentPushdown::Run(*con.context, plan, opts);
        CHECK_TRUE(!res.pushed_down, "Unsupported --require-native query fails closed");
        CHECK_TRUE(res.decision.code != TenzzaSupportCode::SUPPORTED &&
                       res.decision.code != TenzzaSupportCode::NOT_EVALUATED,
                   "Fail-closed decision has stable non-SUPPORTED TenzzaSupportCode");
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
        opts.mode = TenzzaExecutionMode::DUCKDB;
        FragmentPushdownResult res = FragmentPushdown::Run(*con.context, plan, opts);
        CHECK_TRUE(!res.pushed_down && res.decision.code == TenzzaSupportCode::MODE_DUCKDB,
                   "MODE_DUCKDB declines cleanly with TenzzaSupportCode::MODE_DUCKDB");
    }
    con.Rollback();

    std::cout << "[PASS] WHOLE_QUERY_ROOT childless contract & fail-closed behavior" << std::endl;
}

// ============================================================================
// Test 3: LEAF_SOURCE (PhysicalGpuFragmentSource) Env Controls & End-to-End Exec
// ============================================================================

struct TestOptimizerHookState : public duckdb::OptimizerExtensionInfo {
    duckdb::tenzza::FragmentPushdownOptions options;
    duckdb::tenzza::FragmentPushdownResult last_result;
    duckdb::shared_ptr<duckdb::tenzza::TenzzaClientContextState> hook_state;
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
    state->last_result = duckdb::tenzza::FragmentPushdown::RewriteMixedMode(
        input.context, plan, state->options, state->hook_state);
}

void TestLeafSourcePushdownAndEnvControls() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    // Reference baseline DuckDB instance (no fragment pushdown).
    DBConfig base_cfg;
    base_cfg.options.maximum_threads = 2;
    DuckDB base_db(nullptr, &base_cfg);
    Connection base_con(base_db);
    base_con.Query("SET tenzza_execution_mode = 'duckdb'");
    SeedStandardTables(base_con);

    // Target DuckDB instance with mixed-mode FragmentPushdown optimizer extension.
    shared_ptr<TestOptimizerHookState> test_state(new TestOptimizerHookState());
    DBConfig frag_cfg;
    frag_cfg.options.maximum_threads = 2;
    DuckDB frag_db(nullptr, &frag_cfg);
    Connection frag_con(frag_db);
    frag_con.Query("SET tenzza_execution_mode = 'duckdb'");
    SeedStandardTables(frag_con);
    test_state->hook_state = GetOrCreateTenzzaState(*frag_con.context);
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

    // 3a. TENZZA_GPU_SUBTREE_PUSHDOWN=0 must disable LEAF_SOURCE pushdown cleanly.
    {
        ScopedEnvVar disable_guard("TENZZA_GPU_SUBTREE_PUSHDOWN", "0");
        ScopedEnvVar fb_clear("FORCE_CPU_FALLBACK", nullptr);
        CHECK_TRUE(!FragmentPushdown::IsSubtreePushdownEnabled(),
                   "IsSubtreePushdownEnabled() == false when TENZZA_GPU_SUBTREE_PUSHDOWN=0");

        test_state->options = FragmentPushdownOptions();
        test_state->options.mode = TenzzaExecutionMode::AUTO;
        test_state->options.require_native = false;
        test_state->options.allow_leaf_source = true;
        test_state->options.allow_streaming_operator = true;
        test_state->options.leaf_min_rows = 0;
        test_state->active = true;
        auto res = frag_con.Query(leaf_sql);
        test_state->active = false;

        CHECK_TRUE(!res->HasError(), "Query succeeds with TENZZA_GPU_SUBTREE_PUSHDOWN=0");
        CHECK_TRUE(SerializeQueryResult(*res) == expected_str,
                   "Exact result parity with TENZZA_GPU_SUBTREE_PUSHDOWN=0");
        CHECK_TRUE(test_state->last_result.leaf_sources_pushed == 0 &&
                       !test_state->last_result.pushed_down,
                   "TENZZA_GPU_SUBTREE_PUSHDOWN=0 prevents LEAF_SOURCE pushdown");
    }

    // 3b. Enabled LEAF_SOURCE executes end-to-end through PhysicalGpuFragmentSource (children==0).
    {
        ScopedEnvVar enable_guard("TENZZA_GPU_SUBTREE_PUSHDOWN", "1");
        ScopedEnvVar fb_clear("FORCE_CPU_FALLBACK", nullptr);
        ScopedEnvVar sub_fb_clear("TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK", nullptr);
        CHECK_TRUE(FragmentPushdown::IsSubtreePushdownEnabled(),
                   "IsSubtreePushdownEnabled() == true when TENZZA_GPU_SUBTREE_PUSHDOWN=1");
        CHECK_TRUE(!FragmentPushdown::IsForceCpuFallbackEnabled(),
                   "IsForceCpuFallbackEnabled() == false by default");

        test_state->options = FragmentPushdownOptions();
        test_state->options.mode = TenzzaExecutionMode::AUTO;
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
        const TenzzaHookSnapshot snap = test_state->hook_state->Snapshot();
        CHECK_TRUE(snap.native_physical_children == 0 && snap.selected_engine == "tenzza",
                   "LEAF_SOURCE records native_physical_children == 0 in hook snapshot");
    }

    // 3c. FORCE_CPU_FALLBACK=1 respected by PhysicalGpuFragmentSource while producing exact output.
    {
        ScopedEnvVar enable_guard("TENZZA_GPU_SUBTREE_PUSHDOWN", "1");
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
        const TenzzaHookSnapshot after_snap = test_state->hook_state->Snapshot();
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
    using namespace duckdb::tenzza;

    DBConfig base_cfg;
    base_cfg.options.maximum_threads = 2;
    DuckDB base_db(nullptr, &base_cfg);
    Connection base_con(base_db);
    base_con.Query("SET tenzza_execution_mode = 'duckdb'");
    SeedStandardTables(base_con);

    shared_ptr<TestOptimizerHookState> test_state(new TestOptimizerHookState());
    DBConfig frag_cfg;
    frag_cfg.options.maximum_threads = 2;
    DuckDB frag_db(nullptr, &frag_cfg);
    Connection frag_con(frag_db);
    frag_con.Query("SET tenzza_execution_mode = 'duckdb'");
    SeedStandardTables(frag_con);
    test_state->hook_state = GetOrCreateTenzzaState(*frag_con.context);
    OptimizerExtension ext;
    ext.optimizer_info = test_state;
    ext.optimize_function = RunTestMixedOptimizer;
    DBConfig::GetConfig(*frag_con.context).optimizer_extensions.push_back(std::move(ext));

    // 4a. Multi-table join with streaming non-leaf filter + grouped aggregate + order above JOIN.
    {
        ScopedEnvVar enable_guard("TENZZA_GPU_SUBTREE_PUSHDOWN", "1");
        ScopedEnvVar fb_clear("FORCE_CPU_FALLBACK", nullptr);
        ScopedEnvVar sub_fb_clear("TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK", nullptr);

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
        test_state->options.mode = TenzzaExecutionMode::AUTO;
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
        test_state->options.mode = TenzzaExecutionMode::AUTO;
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
// Test 5: Whole-Query GPU-Native Fragment Analysis & Multi-Stage Detection
// ============================================================================

void TestWholeQueryGpuNativeAnalysis() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedStandardTables(con);

    // 5a. Multi-stage join + aggregate tree analyzed directly as FAST_GPU_NATIVE multi-stage.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> join_agg_plan = PlanOptimized(
            con,
            "SELECT d.tag, COUNT(*), SUM(m.val) FROM t_metrics m JOIN t_dims d ON m.id = d.id "
            "GROUP BY d.tag",
            true);
        FragmentPushdownOptions opts;
        opts.mode = TenzzaExecutionMode::GPU;
        opts.device = "cuda:0";
        shared_ptr<FragmentPlan> fp =
            FragmentPushdown::AnalyzeWholeQuery(*con.context, *join_agg_plan, opts);
        CHECK_TRUE(fp != nullptr && fp->root != nullptr,
                   "AnalyzeWholeQuery built FragmentNode graph for join+aggregate");
        if (fp && fp->root) {
            CHECK_TRUE(FragmentPushdown::IsMultiStageFragmentGraph(*fp->root),
                       "IsMultiStageFragmentGraph == true for join+aggregate");
            CHECK_TRUE(fp->backend == FragmentExecutionBackend::FAST_GPU_NATIVE &&
                           fp->is_multi_stage &&
                           fp->support_code == TenzzaSupportCode::SUPPORTED &&
                           fp->exec_root != nullptr,
                       "Join+aggregate FragmentPlan lowers directly to FAST_GPU_NATIVE ExecNode");
            const std::string json = fp->ToSummaryJson();
            CHECK_TRUE(json.find("\"FAST_GPU_NATIVE\"") != std::string::npos &&
                           json.find("\"is_multi_stage\":true") != std::string::npos &&
                           json.find("\"has_exec_root\":true") != std::string::npos,
                       "ToSummaryJson exposes FAST_GPU_NATIVE multi-stage metadata");
        }
    }
    con.Rollback();

    // 5b. Two-level stacked aggregate tree lowers directly as FAST_GPU_NATIVE multi-stage.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> stacked_agg = PlanOptimized(
            con,
            "SELECT COUNT(*), MAX(s) FROM (SELECT grp, SUM(val) AS s FROM t_metrics GROUP BY grp)",
            true);
        FragmentPushdownOptions opts;
        opts.mode = TenzzaExecutionMode::AUTO;
        shared_ptr<FragmentPlan> fp =
            FragmentPushdown::AnalyzeWholeQuery(*con.context, *stacked_agg, opts);
        CHECK_TRUE(fp != nullptr && fp->root != nullptr &&
                       FragmentPushdown::IsMultiStageFragmentGraph(*fp->root) &&
                       fp->backend == FragmentExecutionBackend::FAST_GPU_NATIVE &&
                       fp->is_multi_stage &&
                       fp->support_code == TenzzaSupportCode::SUPPORTED &&
                       fp->exec_root != nullptr,
                   "Stacked multi-stage aggregate lowers to FAST_GPU_NATIVE");
    }
    con.Rollback();

    // 5c. Single-stage GPU query lowers to FAST_GPU_NATIVE with is_multi_stage == false.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> single_stage =
            PlanOptimized(con, "SELECT COUNT(*), SUM(val) FROM t_metrics", true);
        FragmentPushdownOptions gpu_opts;
        gpu_opts.mode = TenzzaExecutionMode::GPU;
        gpu_opts.device = "cuda:0";
        shared_ptr<FragmentPlan> gpu_fp =
            FragmentPushdown::AnalyzeWholeQuery(*con.context, *single_stage, gpu_opts);
        CHECK_TRUE(gpu_fp != nullptr && gpu_fp->root != nullptr &&
                       !FragmentPushdown::IsMultiStageFragmentGraph(*gpu_fp->root) &&
                       gpu_fp->support_code == TenzzaSupportCode::SUPPORTED &&
                       gpu_fp->exec_root != nullptr &&
                       gpu_fp->backend == FragmentExecutionBackend::FAST_GPU_NATIVE &&
                       !gpu_fp->is_multi_stage,
                   "Single-stage GPU query lowers directly via FAST_GPU_NATIVE");

        // 5d. CPU-only device fails closed with BACKEND_UNAVAILABLE (GPU-only clean cut).
        FragmentPushdownOptions cpu_opts;
        cpu_opts.mode = TenzzaExecutionMode::GPU;
        cpu_opts.device = "cpu";
        shared_ptr<FragmentPlan> cpu_fp =
            FragmentPushdown::AnalyzeWholeQuery(*con.context, *single_stage, cpu_opts);
        CHECK_TRUE(cpu_fp != nullptr &&
                       cpu_fp->support_code == TenzzaSupportCode::BACKEND_UNAVAILABLE &&
                       cpu_fp->exec_root == nullptr,
                   "CPU-only device declines GPU-native FragmentPlan with BACKEND_UNAVAILABLE");
    }
    con.Rollback();

    std::cout << "[PASS] Whole-query GPU-native FragmentPlan analysis" << std::endl;
}

// ============================================================================
// Helpers for Extended Planner Admission Unit Tests
// ============================================================================

const duckdb::LogicalOperator *FindFirstLogicalOp(const duckdb::LogicalOperator *op,
                                                  duckdb::LogicalOperatorType target) {
    if (!op) {
        return nullptr;
    }
    if (op->type == target) {
        return op;
    }
    for (size_t i = 0; i < op->children.size(); ++i) {
        const duckdb::LogicalOperator *found = FindFirstLogicalOp(op->children[i].get(), target);
        if (found) {
            return found;
        }
    }
    return nullptr;
}

void SeedExtendedAggTable(duckdb::Connection &con) {
    auto res = con.Query(
        "CREATE TABLE t_ext_agg ("
        "  id INTEGER, grp INTEGER, val BIGINT, flag BOOLEAN, mask INTEGER,"
        "  label VARCHAR, label_nc VARCHAR COLLATE NOCASE);"
        "INSERT INTO t_ext_agg VALUES"
        "  (1, 10, 100, TRUE, 7, 'a', 'A'),"
        "  (2, 10, 200, FALSE, 3, 'b', 'B'),"
        "  (3, 20, 300, TRUE, 5, 'c', 'C'),"
        "  (4, 20, 300, TRUE, 6, 'd', 'D'),"
        "  (5, 30, 500, FALSE, 1, 'e', 'E');");
    CHECK_TRUE(!res->HasError(),
               "seed t_ext_agg: " + (res->HasError() ? res->GetError() : std::string("ok")));
}

// ============================================================================
// Test 6: Extended Aggregates Admission & Fail-Closed List Quantiles
// ============================================================================

void TestExtendedAggregatesAndFailClosedQuantile() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedExtendedAggTable(con);

    struct ExtAggCase {
        const char *sql;
        TenzzaAggOpKind expected_op;
        bool expect_order_arg;
        bool expect_quantile;
        double expected_q;
        bool expected_desc;
        const char *label;
    };
    const ExtAggCase ok_cases[] = {
        {"SELECT grp, arg_min(label, val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_ARG_MIN, true, false, 0.5, false, "arg_min"},
        {"SELECT grp, argmin(label, val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_ARG_MIN, true, false, 0.5, false, "argmin"},
        {"SELECT grp, min_by(label, val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_ARG_MIN, true, false, 0.5, false, "min_by"},
        {"SELECT grp, arg_max(label, val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_ARG_MAX, true, false, 0.5, false, "arg_max"},
        {"SELECT grp, argmax(label, val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_ARG_MAX, true, false, 0.5, false, "argmax"},
        {"SELECT grp, max_by(label, val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_ARG_MAX, true, false, 0.5, false, "max_by"},
        {"SELECT grp, bool_and(flag) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_BOOL_AND, false, false, 0.5, false, "bool_and"},
        {"SELECT grp, bool_or(flag) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_BOOL_OR, false, false, 0.5, false, "bool_or"},
        {"SELECT grp, bit_and(mask) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_BIT_AND, false, false, 0.5, false, "bit_and"},
        {"SELECT grp, bit_or(mask) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_BIT_OR, false, false, 0.5, false, "bit_or"},
        {"SELECT grp, bit_xor(mask) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_BIT_XOR, false, false, 0.5, false, "bit_xor"},
        {"SELECT grp, sum(DISTINCT val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_SUM_DISTINCT, false, false, 0.5, false, "sum_distinct"},
        {"SELECT grp, avg(DISTINCT val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_AVG_DISTINCT, false, false, 0.5, false, "avg_distinct"},
        {"SELECT grp, quantile_cont(val, 0.9) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_QUANTILE_CONT, false, true, 0.9, false, "quantile_cont"},
        {"SELECT grp, quantile_disc(val, 0.25) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_QUANTILE_DISC, false, true, 0.25, false, "quantile_disc"},
        {"SELECT grp, median(val) FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_QUANTILE_CONT, false, true, 0.5, false, "median"},
        {"SELECT grp, PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY val DESC) "
         "FROM t_ext_agg GROUP BY grp",
         TENZZA_AGG_OP_QUANTILE_CONT, false, true, 0.75, true, "percentile_cont_desc"},
    };

    for (size_t i = 0; i < sizeof(ok_cases) / sizeof(ok_cases[0]); ++i) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanOptimized(con, ok_cases[i].sql, true);
        const LogicalOperator *agg_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        CHECK_TRUE(agg_op != nullptr,
                   std::string("found LOGICAL_AGGREGATE for ") + ok_cases[i].label);
        if (agg_op) {
            ExtendedAggregateLoweringDesc desc;
            CHECK_TRUE(LowerExtendedAggregateOperator(agg_op->Cast<LogicalAggregate>(), desc) &&
                           desc.ok && desc.has_extended_agg && desc.aggs.size() == 1u &&
                           desc.aggs[0].agg_op == ok_cases[i].expected_op &&
                           desc.aggs[0].has_order_arg == ok_cases[i].expect_order_arg &&
                           desc.aggs[0].is_quantile == ok_cases[i].expect_quantile,
                       std::string("extended agg lowered cleanly: ") + ok_cases[i].label + " (" +
                           desc.fail_reason + ")");
            if (ok_cases[i].expect_quantile && !desc.aggs.empty()) {
                CHECK_TRUE(std::fabs(desc.aggs[0].quantile_q - ok_cases[i].expected_q) < 1e-9 &&
                               desc.aggs[0].quantile_desc == ok_cases[i].expected_desc &&
                               std::fabs(desc.aggs[0].ext_spec.quantile_q -
                                         ok_cases[i].expected_q) < 1e-9 &&
                               (desc.aggs[0].ext_spec.quantile_desc != 0u) ==
                                   ok_cases[i].expected_desc,
                           std::string("scalar quantile params extracted accurately for ") +
                               ok_cases[i].label);
            }
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   std::string("BuildFragmentGraph admitted extended agg: ") + ok_cases[i].label);
        con.Rollback();
    }

    // M4 multi-point list quantiles must now be admitted natively on GPU.
    const char *m4_list_q_sqls[] = {
        "SELECT quantile(val, [0.25, 0.75]) FROM t_ext_agg",
        "SELECT quantile_cont(val, [0.1, 0.9]) FROM t_ext_agg",
        "SELECT quantile_disc(val, [0.25, 0.75]) FROM t_ext_agg",
    };
    for (size_t i = 0; i < sizeof(m4_list_q_sqls) / sizeof(m4_list_q_sqls[0]); ++i) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanOptimized(con, m4_list_q_sqls[i], true);
        const LogicalOperator *agg_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        CHECK_TRUE(agg_op != nullptr, std::string("found LOGICAL_AGGREGATE for M4 list quantile ") +
                                          std::to_string(i));
        if (agg_op) {
            ExtendedAggregateLoweringDesc desc;
            CHECK_TRUE(LowerExtendedAggregateOperator(agg_op->Cast<LogicalAggregate>(), desc) &&
                           desc.ok,
                       std::string("LowerExtendedAggregateOperator admitted M4 list quantile ") +
                           m4_list_q_sqls[i]);
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   std::string("BuildFragmentGraph admitted M4 list quantile ") +
                       m4_list_q_sqls[i]);
        con.Rollback();
    }

    // Positive admission for R6 3-arg Top-K LIST arg_min(v, o, k):
    {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan =
            PlanOptimized(con, "SELECT arg_min(label, val, 2) FROM t_ext_agg", true);
        const LogicalOperator *agg_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        CHECK_TRUE(agg_op != nullptr, "found LOGICAL_AGGREGATE for 3-arg arg_min");
        if (agg_op) {
            ExtendedAggregateLoweringDesc desc;
            CHECK_TRUE(LowerExtendedAggregateOperator(agg_op->Cast<LogicalAggregate>(), desc) &&
                           desc.ok,
                       "LowerExtendedAggregateOperator admitted 3-arg arg_min");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted 3-arg arg_min");
        con.Rollback();
    }

    // Fail-closed negative cases: non-scalar k in 3-arg arg_min, non-binary collation.
    const char *fail_sqls[] = {
        "SELECT arg_min(label, val, CAST(val AS BIGINT)) FROM t_ext_agg",
        "SELECT arg_min(val, label_nc) FROM t_ext_agg",
    };
    for (size_t i = 0; i < sizeof(fail_sqls) / sizeof(fail_sqls[0]); ++i) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanOptimized(con, fail_sqls[i], true);
        const LogicalOperator *agg_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        CHECK_TRUE(agg_op != nullptr,
                   std::string("found LOGICAL_AGGREGATE for fail-closed case ") +
                       std::to_string(i));
        if (agg_op) {
            ExtendedAggregateLoweringDesc desc;
            CHECK_TRUE(!LowerExtendedAggregateOperator(agg_op->Cast<LogicalAggregate>(), desc) &&
                           !desc.ok && desc.support_code == TenzzaSupportCode::UNSUPPORTED_EXPRESSION,
                       std::string("LowerExtendedAggregateOperator failed closed for ") +
                           fail_sqls[i]);
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph == nullptr && !gdec.supported &&
                       gdec.code == TenzzaSupportCode::UNSUPPORTED_EXPRESSION,
                   std::string("BuildFragmentGraph failed closed for ") + fail_sqls[i]);
        con.Rollback();
    }

    std::cout << "[PASS] Extended aggregates admission & fail-closed list quantile" << std::endl;
}

// ============================================================================
// Test 7: GROUPING SETS / ROLLUP / CUBE / GROUPING(...) & agg FILTER Admission
// ============================================================================

void TestGroupingSetsAndAggFilterAdmission() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedExtendedAggTable(con);

    // 7a. GROUPING SETS with GROUPING(grp, label)
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanOptimized(
            con,
            "SELECT grp, label, GROUPING(grp, label), SUM(val), COUNT(*) "
            "FROM t_ext_agg GROUP BY GROUPING SETS ((grp, label), (grp), ())",
            true);
        const LogicalOperator *agg_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        CHECK_TRUE(agg_op != nullptr, "found LOGICAL_AGGREGATE for GROUPING SETS");
        if (agg_op) {
            ExtendedAggregateLoweringDesc desc;
            CHECK_TRUE(LowerExtendedAggregateOperator(agg_op->Cast<LogicalAggregate>(), desc) &&
                           desc.ok && desc.has_grouping_sets && desc.grouping_sets.size() == 3u &&
                           desc.num_grouping_functions == 1u,
                       "GROUPING SETS lowered cleanly with 3 sets and 1 GROUPING() function");
            if (desc.ok && desc.grouping_sets.size() == 3u) {
                std::set<int64_t> observed_masks;
                bool saw_empty = false;
                for (size_t s = 0; s < desc.grouping_sets.size(); ++s) {
                    if (desc.grouping_sets[s].is_empty_set) {
                        saw_empty = true;
                    }
                    CHECK_TRUE(desc.grouping_sets[s].grouping_function_values.size() == 1u,
                               "each grouping set carries computed GROUPING() value");
                    if (!desc.grouping_sets[s].grouping_function_values.empty()) {
                        observed_masks.insert(desc.grouping_sets[s].grouping_function_values[0]);
                    }
                }
                CHECK_TRUE(saw_empty && observed_masks.count(0) == 1u &&
                               observed_masks.count(1) == 1u && observed_masks.count(3) == 1u,
                           "GROUPING(grp, label) masks match {0, 1, 3} with grand-total () set");
            }
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted GROUPING SETS + GROUPING(...)");
    }
    con.Rollback();

    // 7b. ROLLUP & CUBE
    const char *rollup_cube_sqls[2] = {
        "SELECT grp, label, GROUPING(grp), GROUPING(label), SUM(val) "
        "FROM t_ext_agg GROUP BY ROLLUP(grp, label)",
        "SELECT grp, label, GROUPING(grp, label), COUNT(*), SUM(val) "
        "FROM t_ext_agg GROUP BY CUBE(grp, label)",
    };
    const size_t expected_set_counts[2] = {3u, 4u};
    for (int i = 0; i < 2; ++i) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanOptimized(con, rollup_cube_sqls[i], true);
        const LogicalOperator *agg_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        CHECK_TRUE(agg_op != nullptr, "found LOGICAL_AGGREGATE for ROLLUP/CUBE");
        if (agg_op) {
            ExtendedAggregateLoweringDesc desc;
            CHECK_TRUE(LowerExtendedAggregateOperator(agg_op->Cast<LogicalAggregate>(), desc) &&
                           desc.ok && desc.has_grouping_sets &&
                           desc.grouping_sets.size() == expected_set_counts[i],
                       "ROLLUP/CUBE lowered with exact grouping set count");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted ROLLUP/CUBE");
        con.Rollback();
    }

    // 7c. Universal agg FILTER (WHERE ...) across standard and extended aggregates
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanOptimized(
            con,
            "SELECT grp, "
            "  COUNT(*) FILTER (WHERE id > 1), "
            "  SUM(val) FILTER (WHERE flag), "
            "  AVG(DISTINCT val) FILTER (WHERE mask > 0), "
            "  ARG_MAX(label, val) FILTER (WHERE id >= 2), "
            "  MEDIAN(val) FILTER (WHERE val >= 100) "
            "FROM t_ext_agg GROUP BY grp",
            true);
        const LogicalOperator *agg_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        CHECK_TRUE(agg_op != nullptr, "found LOGICAL_AGGREGATE for universal agg FILTER");
        if (agg_op) {
            ExtendedAggregateLoweringDesc desc;
            CHECK_TRUE(LowerExtendedAggregateOperator(agg_op->Cast<LogicalAggregate>(), desc) &&
                           desc.ok && desc.has_agg_filter && desc.has_extended_agg &&
                           desc.aggs.size() == 5u,
                       "universal agg FILTER lowered across 5 standard+extended aggregates (" +
                           desc.fail_reason + ")");
            for (size_t a = 0; a < desc.aggs.size(); ++a) {
                CHECK_TRUE(desc.aggs[a].has_filter && desc.aggs[a].filter_program.ok,
                           "per-aggregate FILTER lowered cleanly for agg index " +
                               std::to_string(a));
            }
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted universal agg FILTER");
    }
    con.Rollback();

    // 7d. Non-binary collation inside agg FILTER must fail closed.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> bad_plan = PlanOptimized(
            con, "SELECT SUM(val) FILTER (WHERE label_nc = 'Alpha') FROM t_ext_agg", true);
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*bad_plan, gdec);
        CHECK_TRUE(graph == nullptr && !gdec.supported &&
                       gdec.code == TenzzaSupportCode::UNSUPPORTED_EXPRESSION,
                   "BuildFragmentGraph failed closed on non-binary collation in agg FILTER");
    }
    con.Rollback();

    std::cout << "[PASS] GROUPING SETS / ROLLUP / CUBE / GROUPING(...) & universal agg FILTER"
              << std::endl;
}

// ============================================================================
// Test 8: F13 Scalar-Subquery RHS Recognition & Two-Stage GPU Agg Handoff
// ============================================================================

void TestScalarSubqueryRhsAndTwoStageAgg() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedStandardTables(con);

    // 8a. Post-optimizer scalar-subquery RHS with CASE WHEN count_star > 1 THEN error(...) ELSE first(...)
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanOptimized(
            con,
            "SELECT id FROM t_metrics WHERE val > (SELECT weight FROM t_dims WHERE id = 1)",
            true);
        const LogicalOperator *join_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
        if (!join_op) {
            join_op = FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
        }
        CHECK_TRUE(join_op != nullptr, "found join for scalar-subquery WHERE comparison");
        if (join_op) {
            ScalarSubqueryJoinRhsDesc sq_desc;
            CHECK_TRUE(MatchScalarSubqueryJoinRhs(*join_op, sq_desc) && sq_desc.matched &&
                           sq_desc.kind == ScalarSubqueryRhsKind::FIRST_WITH_ERROR_GUARD &&
                           sq_desc.error_guard.matched &&
                           sq_desc.scalar_aggregate != nullptr &&
                           sq_desc.error_guard.error_message.find(
                               "More than one row returned by a subquery") != std::string::npos,
                       "MatchScalarSubqueryJoinRhs recognized post-optimizer FIRST_WITH_ERROR_GUARD");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted scalar-subquery error-guard plan");
    }
    con.Rollback();

    // 8b. Scalar subquery in SELECT list (CROSS_PRODUCT + FIRST_WITH_ERROR_GUARD)
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanOptimized(
            con, "SELECT id, (SELECT weight FROM t_dims WHERE id = 1) AS w FROM t_metrics", true);
        const LogicalOperator *cp_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
        CHECK_TRUE(cp_op != nullptr, "found LOGICAL_CROSS_PRODUCT for scalar SELECT subquery");
        if (cp_op) {
            ScalarSubqueryJoinRhsDesc sq_desc;
            CHECK_TRUE(MatchScalarSubqueryJoinRhs(*cp_op, sq_desc) && sq_desc.matched &&
                           sq_desc.kind == ScalarSubqueryRhsKind::FIRST_WITH_ERROR_GUARD,
                       "MatchScalarSubqueryJoinRhs recognized CROSS_PRODUCT scalar subquery");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted CROSS_PRODUCT scalar subquery");
    }
    con.Rollback();

    // 8c. Scalar subquery returning guaranteed 1-row ungrouped aggregate (both real SQL & direct tree)
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanOptimized(
            con, "SELECT id FROM t_metrics WHERE val > (SELECT AVG(weight) FROM t_dims)", true);
        const LogicalOperator *join_op =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
        if (!join_op) {
            join_op = FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
        }
        CHECK_TRUE(join_op != nullptr, "found join for ungrouped scalar-agg subquery");
        if (join_op) {
            ScalarSubqueryJoinRhsDesc sq_desc;
            CHECK_TRUE(MatchScalarSubqueryJoinRhs(*join_op, sq_desc) && sq_desc.matched &&
                           sq_desc.scalar_aggregate != nullptr,
                       "MatchScalarSubqueryJoinRhs matched AVG() scalar subquery RHS");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted AVG() scalar subquery");
    }
    con.Rollback();

    // Direct 1-row ungrouped aggregate RHS (no error-guard wrapper)
    {
        vector<unique_ptr<Expression>> empty_aggs;
        unique_ptr<LogicalAggregate> scalar_agg =
            make_uniq<LogicalAggregate>(10, 11, std::move(empty_aggs));
        scalar_agg->children.push_back(make_uniq<LogicalDummyScan>(9));
        unique_ptr<LogicalCrossProduct> cp = make_uniq<LogicalCrossProduct>(
            make_uniq<LogicalDummyScan>(8), std::move(scalar_agg));
        ScalarSubqueryJoinRhsDesc sq_desc;
        CHECK_TRUE(MatchScalarSubqueryJoinRhs(*cp, sq_desc) && sq_desc.matched &&
                       sq_desc.kind == ScalarSubqueryRhsKind::UNGROUPED_SCALAR_AGGREGATE &&
                       sq_desc.scalar_child_idx == 1u && sq_desc.probe_child_idx == 0u,
                   "MatchScalarSubqueryJoinRhs recognized UNGROUPED_SCALAR_AGGREGATE RHS");
    }

    // 8d. Two-stage GPU aggregation handoff (real DuckDB SQL + explicit CompressedMaterialization)
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanOptimized(
            con,
            "SELECT grp, SUM(s) FROM (SELECT id, grp, SUM(val) AS s "
            "FROM t_metrics GROUP BY id, grp) GROUP BY grp",
            true);
        const LogicalOperator *outer_agg =
            FindFirstLogicalOp(plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        CHECK_TRUE(outer_agg != nullptr, "found outer LOGICAL_AGGREGATE for 2-stage SQL agg");
        if (outer_agg) {
            TwoStageGpuAggDesc ts_desc;
            CHECK_TRUE(MatchTwoStageGpuAggregate(*outer_agg, ts_desc) && ts_desc.matched &&
                           ts_desc.outer_aggregate != nullptr &&
                           ts_desc.inner_aggregate != nullptr &&
                           ts_desc.outer_agg_desc.ok && ts_desc.inner_agg_desc.ok,
                       "MatchTwoStageGpuAggregate matched 2-stage SQL aggregation (" +
                           ts_desc.fail_reason + ")");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted 2-stage SQL aggregation in one fragment");
    }
    con.Rollback();

    // Explicit LOGICAL_AGGREGATE -> LOGICAL_PROJECTION(__internal_compress_integral_utinyint) -> LOGICAL_AGGREGATE
    {
        vector<unique_ptr<Expression>> inner_aggs;
        unique_ptr<LogicalAggregate> inner_agg =
            make_uniq<LogicalAggregate>(20, 21, std::move(inner_aggs));
        inner_agg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1, 0)));
        inner_agg->children.push_back(make_uniq<LogicalDummyScan>(1));
        inner_agg->ResolveOperatorTypes();

        ScalarFunction cm_fn("__internal_compress_integral_utinyint",
                             {LogicalType::INTEGER, LogicalType::INTEGER}, LogicalType::UTINYINT,
                             nullptr);
        vector<unique_ptr<Expression>> cm_args;
        cm_args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(20, 0)));
        cm_args.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(0)));
        vector<unique_ptr<Expression>> proj_exprs;
        proj_exprs.push_back(make_uniq<BoundFunctionExpression>(
            LogicalType::UTINYINT, cm_fn, std::move(cm_args), nullptr));
        unique_ptr<LogicalProjection> cm_proj =
            make_uniq<LogicalProjection>(30, std::move(proj_exprs));
        cm_proj->children.push_back(std::move(inner_agg));
        cm_proj->ResolveOperatorTypes();

        bool has_ic = false;
        CHECK_TRUE(IsCompressedMaterializationProjection(*cm_proj, &has_ic) && has_ic,
                   "IsCompressedMaterializationProjection detected __internal_compress_integral_*");

        vector<unique_ptr<Expression>> outer_aggs;
        unique_ptr<LogicalAggregate> outer_agg =
            make_uniq<LogicalAggregate>(40, 41, std::move(outer_aggs));
        outer_agg->groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::UTINYINT, ColumnBinding(30, 0)));
        outer_agg->children.push_back(std::move(cm_proj));
        outer_agg->ResolveOperatorTypes();

        TwoStageGpuAggDesc ts_desc;
        CHECK_TRUE(MatchTwoStageGpuAggregate(*outer_agg, ts_desc) && ts_desc.matched &&
                       ts_desc.has_compressed_materialization_wrapper &&
                       ts_desc.has_integral_compress_wrapper &&
                       ts_desc.intermediate_projections.size() == 1u,
                   "MatchTwoStageGpuAggregate recognized 2-stage agg across "
                   "__internal_compress_integral_* wrapper");

        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*outer_agg, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported &&
                       graph->op_summary.find("two_stage_cm") != std::string::npos,
                   "BuildFragmentGraph admitted 2-stage agg across CompressedMaterialization");
    }

    std::cout << "[PASS] F13 scalar-subquery RHS recognition & 2-stage GPU agg handoff"
              << std::endl;
}

} // namespace

int main() {
    duckdb::tenzza::RegisterDefaultPhysicalFragmentFactory();
    TestAll14FragmentOpKindsAndLogicalClassMapping();
    TestWholeQueryRootContractAndFailClosed();
    TestLeafSourcePushdownAndEnvControls();
    TestStreamingOperatorIngestionAndOutput();
    TestWholeQueryGpuNativeAnalysis();
    TestExtendedAggregatesAndFailClosedQuantile();
    TestGroupingSetsAndAggFilterAdmission();
    TestScalarSubqueryRhsAndTwoStageAgg();

    if (g_failures > 0) {
        std::cerr << "FAILED: " << g_failures << " test assertion(s) failed." << std::endl;
        return 1;
    }
    std::cout << "ALL FRAGMENT PUSHDOWN TESTS PASSED." << std::endl;
    return 0;
}
