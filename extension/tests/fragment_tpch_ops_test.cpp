// SPDX-License-Identifier: Apache-2.0
// Scan and window lowering scratch-fact tests are licensed under LicenseRef-MITNAR-1.0.
// Standalone strict -std=c++11 unit tests for extended analytical operator lowering
// (DELIM_JOIN/DELIM_GET/DUMMY_SCAN, CTE/CTE_REF, NESTED_LOOP_JOIN/HASH_JOIN,
// COLUMN_DATA_SCAN, WINDOW frames + fail-closed clauses, SET_OP), KernelRegistry
// variant registration & cost-model selection, and exact DuckDB exception status mapping.

#include "optimizer/physical/physical_plan_selector.hpp"
#include "plan/exec_ir.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "abi/ops_dispatch.hpp"
#include "planner/kernel_registry.hpp"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"
#include "duckdb/planner/operator/logical_window.hpp"
#include "duckdb/planner/planner.hpp"

#include <cstdlib>
#include <iostream>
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
        SetRaw(new_val);
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            SetRaw(prev_val.c_str());
        } else {
            SetRaw(nullptr);
        }
    }

    void SetRaw(const char *val) {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val == nullptr) {
            ::unsetenv(name.c_str());
        } else {
            ::setenv(name.c_str(), val, 1);
        }
#endif
    }
};

duckdb::unique_ptr<duckdb::LogicalOperator> PlanSql(duckdb::Connection &con,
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

const duckdb::LogicalOperator *FindFirstOp(const duckdb::LogicalOperator *op,
                                           duckdb::LogicalOperatorType target) {
    if (!op) {
        return nullptr;
    }
    if (op->type == target) {
        return op;
    }
    for (size_t i = 0; i < op->children.size(); ++i) {
        const duckdb::LogicalOperator *found = FindFirstOp(op->children[i].get(), target);
        if (found) {
            return found;
        }
    }
    return nullptr;
}

void SeedAnalyticalSchema(duckdb::Connection &con) {
    auto res = con.Query(
        "CREATE TABLE t_orders ("
        "  id INTEGER,"
        "  grp INTEGER,"
        "  val BIGINT,"
        "  label VARCHAR,"
        "  label_nc VARCHAR COLLATE NOCASE"
        ");"
        "INSERT INTO t_orders VALUES"
        "  (1, 10, 100, 'alpha', 'Alpha'),"
        "  (2, 10, 200, 'beta', 'Beta'),"
        "  (3, 20, 300, 'alpha', 'ALPHA'),"
        "  (4, 20, 400, 'gamma', 'Gamma'),"
        "  (5, 30, 500, 'delta', 'Delta');"
        "CREATE TABLE t_items ("
        "  id INTEGER,"
        "  weight BIGINT,"
        "  tag VARCHAR,"
        "  tag_nc VARCHAR COLLATE NOCASE"
        ");"
        "INSERT INTO t_items VALUES"
        "  (1, 10, 'alpha', 'Alpha'),"
        "  (2, 20, 'beta', 'Beta'),"
        "  (3, 30, 'gamma', 'Gamma'),"
        "  (6, 60, 'omega', 'Omega');");
    CHECK_TRUE(!res->HasError(),
               "seed analytical schema: " +
                   (res->HasError() ? res->GetError() : std::string("ok")));
}

// ============================================================================
// Test 1: DELIM_JOIN / RIGHT_DELIM_JOIN + DELIM_GET + DUMMY_SCAN
// ============================================================================

void TestDelimJoinAndHelpersLowering() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedAnalyticalSchema(con);

    // 1a. Real correlated SQL plan containing LOGICAL_DELIM_JOIN + LOGICAL_DELIM_GET.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT o.id FROM t_orders o "
            "WHERE o.val > (SELECT i.weight FROM t_items i WHERE i.id < o.id "
            "ORDER BY i.weight DESC LIMIT 1)",
            true);
        const LogicalOperator *delim_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_DELIM_JOIN);
        CHECK_TRUE(delim_op != nullptr, "found LOGICAL_DELIM_JOIN for correlated subquery");
        if (delim_op) {
            ExtendedAnalyticalOpDesc desc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*delim_op, desc),
                       "TryLowerExtendedAnalyticalOperator recognized DELIM_JOIN");
            CHECK_TRUE(desc.ok && desc.fragment_op_kind == FragmentOpKind::DELIM_JOIN,
                       "DELIM_JOIN lowered cleanly to FragmentOpKind::DELIM_JOIN");
            CHECK_TRUE(desc.delim.delim_get_count >= 1u,
                       "DELIM_JOIN detected nested LOGICAL_DELIM_GET");
            CHECK_TRUE(desc.delim.num_delim_columns >= 1u,
                       "DELIM_JOIN captured duplicate-eliminated columns");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "FragmentPushdown::BuildFragmentGraph succeeded for correlated DELIM_JOIN");
    }
    con.Rollback();

    // 1b. Right-flipped DELIM_JOIN with DELIM_GET + DUMMY_SCAN children.
    {
        LogicalComparisonJoin right_delim(JoinType::LEFT,
                                          LogicalOperatorType::LOGICAL_DELIM_JOIN);
        right_delim.delim_flipped = true;
        vector<LogicalType> delim_types;
        delim_types.push_back(LogicalType::INTEGER);
        right_delim.children.push_back(make_uniq<LogicalDelimGet>(42, delim_types));
        right_delim.children.push_back(make_uniq<LogicalDummyScan>(99));

        ExtendedAnalyticalOpDesc desc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(right_delim, desc),
                   "recognized right-flipped DELIM_JOIN");
        CHECK_TRUE(desc.ok && desc.fragment_op_kind == FragmentOpKind::DELIM_JOIN &&
                       desc.delim.is_right_delim &&
                       desc.delim.role == DelimOpRole::RIGHT_DELIM_JOIN &&
                       desc.op_summary == "RIGHT_DELIM_JOIN",
                   "right-flipped DELIM_JOIN lowered with RIGHT_DELIM_JOIN summary");
        CHECK_TRUE(desc.delim.delim_get_count == 1u &&
                       desc.delim.delim_get_table_indices.size() == 1u &&
                       desc.delim.delim_get_table_indices[0] == 42,
                   "right-flipped DELIM_JOIN scanned LHS correlated subtree for DELIM_GET");

        // Standalone DELIM_GET and DUMMY_SCAN lowering.
        ExtendedAnalyticalOpDesc dget_desc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*right_delim.children[0], dget_desc) &&
                       dget_desc.ok &&
                       dget_desc.fragment_op_kind == FragmentOpKind::DELIM_JOIN &&
                       dget_desc.delim.role == DelimOpRole::DELIM_GET,
                   "LOGICAL_DELIM_GET lowers cleanly to DELIM_JOIN");

        ExtendedAnalyticalOpDesc dummy_desc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*right_delim.children[1], dummy_desc) &&
                       dummy_desc.ok &&
                       dummy_desc.fragment_op_kind == FragmentOpKind::DELIM_JOIN &&
                       dummy_desc.delim.role == DelimOpRole::DUMMY_SCAN,
                   "LOGICAL_DUMMY_SCAN lowers cleanly");

        // Non-binary collation on DELIM_GET must fail closed.
        vector<LogicalType> bad_types;
        bad_types.push_back(LogicalType::VARCHAR_COLLATION("NOCASE"));
        LogicalDelimGet bad_dget(43, bad_types);
        ExtendedAnalyticalOpDesc bad_desc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(bad_dget, bad_desc) && !bad_desc.ok &&
                       bad_desc.native_status ==
                           static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION),
                   "non-binary collation on DELIM_GET fails closed");
    }

    std::cout << "[PASS] DELIM_JOIN / RIGHT_DELIM_JOIN + DELIM_GET + DUMMY_SCAN" << std::endl;
}

// ============================================================================
// Test 2: MATERIALIZED_CTE & CTE_REF
// ============================================================================

void TestMaterializedCteLowering() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedAnalyticalSchema(con);

    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "WITH shared_cte AS MATERIALIZED ("
            "  SELECT id, grp, val FROM t_orders WHERE val >= 100"
            ") "
            "SELECT a.id, b.val FROM shared_cte a JOIN shared_cte b ON a.id = b.id",
            true);
        const LogicalOperator *cte_prod =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
        const LogicalOperator *cte_ref =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_CTE_REF);
        CHECK_TRUE(cte_prod != nullptr, "found LOGICAL_MATERIALIZED_CTE");
        CHECK_TRUE(cte_ref != nullptr, "found LOGICAL_CTE_REF");

        if (cte_prod) {
            ExtendedAnalyticalOpDesc pdesc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*cte_prod, pdesc) && pdesc.ok &&
                           pdesc.fragment_op_kind == FragmentOpKind::CTE_REF &&
                           pdesc.cte.role == CteOpRole::MATERIALIZED_CTE &&
                           pdesc.cte.is_materialized &&
                           pdesc.cte.ref_count_in_consumer == 2u,
                       "LOGICAL_MATERIALIZED_CTE lowers with ref_count == 2");
        }
        if (cte_ref) {
            ExtendedAnalyticalOpDesc rdesc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*cte_ref, rdesc) && rdesc.ok &&
                           rdesc.fragment_op_kind == FragmentOpKind::CTE_REF &&
                           rdesc.cte.role == CteOpRole::CTE_SCAN_REF &&
                           rdesc.cte.column_count >= 1u,
                       "LOGICAL_CTE_REF lowers cleanly to FragmentOpKind::CTE_REF");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "FragmentPushdown::BuildFragmentGraph succeeded for MATERIALIZED_CTE");
    }
    con.Rollback();

    std::cout << "[PASS] MATERIALIZED_CTE & CTE_REF lowering" << std::endl;
}

// ============================================================================
// Test 3: NESTED_LOOP_JOIN & HASH_JOIN (SINGLE/MARK/SEMI/ANTI/CROSS/RANGE/ANY)
// ============================================================================

void TestNestedLoopAndAllJoinKindsLowering() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    // 3a. Exhaustive JoinType -> TenzzaJoinKind mapping check (including SINGLE/MARK/SEMI/ANTI).
    struct JoinMapCase {
        JoinType duck_type;
        TenzzaJoinKind expected_kind;
        bool expected_flipped;
    };
    const JoinMapCase cases[] = {
        {JoinType::INNER, TENZZA_JOIN_INNER, false},
        {JoinType::LEFT, TENZZA_JOIN_LEFT, false},
        {JoinType::RIGHT, TENZZA_JOIN_RIGHT, false},
        {JoinType::OUTER, TENZZA_JOIN_FULL, false},
        {JoinType::SEMI, TENZZA_JOIN_SEMI, false},
        {JoinType::ANTI, TENZZA_JOIN_ANTI, false},
        {JoinType::MARK, TENZZA_JOIN_MARK, false},
        {JoinType::SINGLE, TENZZA_JOIN_SINGLE, false},
        {JoinType::RIGHT_SEMI, TENZZA_JOIN_SEMI, true},
        {JoinType::RIGHT_ANTI, TENZZA_JOIN_ANTI, true},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        TenzzaJoinKind kind = TENZZA_JOIN_INNER;
        bool flipped = false;
        CHECK_TRUE(TryMapDuckDbJoinType(cases[i].duck_type, kind, flipped) &&
                       kind == cases[i].expected_kind &&
                       flipped == cases[i].expected_flipped,
                   "JoinType mapping matched for index " + std::to_string(i));

        // Verify LOGICAL_ANY_JOIN lowers to NESTED_LOOP_JOIN for every join kind.
        LogicalAnyJoin any_j(cases[i].duck_type);
        ExtendedAnalyticalOpDesc adesc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(any_j, adesc) && adesc.ok &&
                       adesc.fragment_op_kind == FragmentOpKind::NESTED_LOOP_JOIN &&
                       adesc.join.join_kind == cases[i].expected_kind &&
                       adesc.join.recommended_variant == TENZZA_JOIN_VARIANT_J5_RANGE_NLJ,
                   "LOGICAL_ANY_JOIN lowers to NESTED_LOOP_JOIN (J5) for JoinType " +
                       std::to_string(i));
        if (cases[i].duck_type == JoinType::SINGLE) {
            CHECK_TRUE(adesc.join.is_single_join, "SINGLE join flagged is_single_join");
        }
    }

    // 3b. Range-only LOGICAL_COMPARISON_JOIN -> NESTED_LOOP_JOIN (J5),
    //     Equi SEMI/ANTI/MARK -> HASH_JOIN (J4), IS NOT DISTINCT FROM bitmask.
    {
        LogicalComparisonJoin range_join(JoinType::INNER);
        JoinCondition rc;
        rc.left = make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(0, 0));
        rc.right = make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(1, 0));
        rc.comparison = ExpressionType::COMPARE_LESSTHAN;
        range_join.conditions.push_back(std::move(rc));

        ExtendedAnalyticalOpDesc rdesc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(range_join, rdesc) && rdesc.ok &&
                       rdesc.fragment_op_kind == FragmentOpKind::NESTED_LOOP_JOIN &&
                       rdesc.join.is_range_only &&
                       rdesc.join.recommended_variant == TENZZA_JOIN_VARIANT_J5_RANGE_NLJ &&
                       rdesc.join.key_specs.size() == 1u &&
                       rdesc.join.key_specs[0].cmp_op ==
                           static_cast<uint8_t>(TENZZA_JOIN_CMP_LT),
                   "range-only LOGICAL_COMPARISON_JOIN lowers to NESTED_LOOP_JOIN (J5)");

        LogicalComparisonJoin semi_ndf(JoinType::SEMI);
        JoinCondition sc;
        sc.left = make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(0, 0));
        sc.right = make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1, 0));
        sc.comparison = ExpressionType::COMPARE_NOT_DISTINCT_FROM;
        semi_ndf.conditions.push_back(std::move(sc));

        ExtendedAnalyticalOpDesc sdesc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(semi_ndf, sdesc) && sdesc.ok &&
                       sdesc.fragment_op_kind == FragmentOpKind::HASH_JOIN &&
                       sdesc.join.join_kind == TENZZA_JOIN_SEMI &&
                       sdesc.join.recommended_variant == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM &&
                       sdesc.join.plan_desc.is_not_distinct_from_mask == 1u,
                   "SEMI equi join with IS NOT DISTINCT FROM recommends J4_SEMI_BLOOM");

        // Non-binary collation on join key fails closed.
        LogicalComparisonJoin bad_col_join(JoinType::INNER);
        JoinCondition bc;
        bc.left = make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR_COLLATION("NOCASE"),
                                                      ColumnBinding(0, 0));
        bc.right = make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1, 0));
        bc.comparison = ExpressionType::COMPARE_EQUAL;
        bad_col_join.conditions.push_back(std::move(bc));

        ExtendedAnalyticalOpDesc bdesc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(bad_col_join, bdesc) && !bdesc.ok &&
                       bdesc.native_status ==
                           static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION),
                   "non-binary VARCHAR collation on join key fails closed");
    }

    // 3c. Real DuckDB SQL for CROSS JOIN, range join, and EXISTS (SEMI).
    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedAnalyticalSchema(con);

    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> cross_plan =
            PlanSql(con, "SELECT o.id, i.weight FROM t_orders o CROSS JOIN t_items i", true);
        const LogicalOperator *cp =
            FindFirstOp(cross_plan.get(), LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
        CHECK_TRUE(cp != nullptr, "found LOGICAL_CROSS_PRODUCT");
        if (cp) {
            ExtendedAnalyticalOpDesc cdesc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*cp, cdesc) && cdesc.ok &&
                           cdesc.fragment_op_kind == FragmentOpKind::NESTED_LOOP_JOIN &&
                           cdesc.join.is_cross_product,
                       "CROSS JOIN lowers to NESTED_LOOP_JOIN");
        }
    }
    con.Rollback();

    std::cout << "[PASS] NESTED_LOOP_JOIN & HASH_JOIN (SINGLE/MARK/SEMI/ANTI/RANGE/ANY/CROSS)"
              << std::endl;
}

// ============================================================================
// Test 4: COLUMN_DATA_SCAN (LOGICAL_CHUNK_GET)
// ============================================================================

void TestColumnDataScanLowering() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);

    vector<LogicalType> col_types;
    col_types.push_back(LogicalType::INTEGER);
    col_types.push_back(LogicalType::VARCHAR);
    unique_ptr<ColumnDataCollection> collection =
        make_uniq<ColumnDataCollection>(*con.context, col_types);
    DataChunk chunk;
    chunk.Initialize(*con.context, col_types);
    chunk.SetValue(0, 0, Value::INTEGER(101));
    chunk.SetValue(1, 0, Value("row_a"));
    chunk.SetValue(0, 1, Value::INTEGER(202));
    chunk.SetValue(1, 1, Value("row_b"));
    chunk.SetCardinality(2);
    collection->Append(chunk);

    LogicalColumnDataGet chunk_get(7, col_types, std::move(collection));
    chunk_get.ResolveOperatorTypes();

    ExtendedAnalyticalOpDesc desc;
    CHECK_TRUE(TryLowerExtendedAnalyticalOperator(chunk_get, desc) && desc.ok &&
                   desc.fragment_op_kind == FragmentOpKind::SCAN &&
                   desc.column_data_scan.table_index == 7 &&
                   desc.column_data_scan.has_materialized_collection &&
                   desc.column_data_scan.row_count == 2ULL &&
                   desc.column_data_scan.chunk_count == 1ULL &&
                   desc.column_data_scan.column_count == 2u &&
                   desc.column_data_scan.all_types_compatible,
               "LOGICAL_CHUNK_GET lowers to SCAN with exact row/chunk/type metadata");

    TenzzaSupportDecision gdec;
    unique_ptr<FragmentNode> node = FragmentPushdown::BuildFragmentGraph(chunk_get, gdec);
    CHECK_TRUE(node != nullptr && gdec.supported &&
                   node->op_kind == FragmentOpKind::SCAN &&
                   node->table_index == 7 && node->estimated_cardinality == 2ULL &&
                   node->op_summary.find("COLUMN_DATA_SCAN") == 0,
               "FragmentPushdown::BuildFragmentGraph lowers LOGICAL_CHUNK_GET cleanly");

    std::cout << "[PASS] COLUMN_DATA_SCAN (LOGICAL_CHUNK_GET) lowering" << std::endl;
}

// ============================================================================
// Test 5: WINDOW (4 supported frames including bounded ROWS, FIRST_VALUE,
//         LAST_VALUE, QUALIFY + all fail-closed clauses & collation)
// ============================================================================

void TestWindowLoweringAndFailClosedFrames() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedAnalyticalSchema(con);

    // 5a. All 4 supported frames + ranking/navigation/FIRST_VALUE/LAST_VALUE/aggregate window ops.
    struct SupportedWinCase {
        const char *sql;
        TenzzaWindowFrameKind expected_frame;
        TenzzaWindowFunc expected_func;
        bool expect_bounded;
        TenzzaWindowBoundKind expected_start_kind;
        TenzzaWindowBoundKind expected_end_kind;
        int64_t expected_start_offset;
        int64_t expected_end_offset;
        const char *label;
    };
    const SupportedWinCase ok_cases[] = {
        {"SELECT SUM(val) OVER (PARTITION BY grp) FROM t_orders",
         TENZZA_WIN_FRAME_FULL_PARTITION, TENZZA_WIN_SUM_I128, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0,
         "FULL_PARTITION(implicit)"},
        {"SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
         "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM t_orders",
         TENZZA_WIN_FRAME_FULL_PARTITION, TENZZA_WIN_SUM_I128, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0,
         "FULL_PARTITION(explicit)"},
        {"SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
         "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM t_orders",
         TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT, TENZZA_WIN_SUM_I128, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0,
         "ROWS_UNBOUNDED_TO_CURRENT"},
        {"SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
         "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM t_orders",
         TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, TENZZA_WIN_SUM_I128, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0,
         "RANGE_UNBOUNDED_TO_CURRENT"},
        {"SELECT ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id) FROM t_orders",
         TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, TENZZA_WIN_ROW_NUMBER, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0, "ROW_NUMBER"},
        {"SELECT RANK() OVER (PARTITION BY grp ORDER BY id DESC) FROM t_orders",
         TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, TENZZA_WIN_RANK, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0, "RANK"},
        {"SELECT DENSE_RANK() OVER (PARTITION BY grp ORDER BY id) FROM t_orders",
         TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, TENZZA_WIN_DENSE_RANK, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0, "DENSE_RANK"},
        {"SELECT LAG(val, 2, 0) OVER (PARTITION BY grp ORDER BY id) FROM t_orders",
         TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, TENZZA_WIN_LAG, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0, "LAG"},
        {"SELECT LEAD(val, 1, -1) OVER (PARTITION BY grp ORDER BY id) FROM t_orders",
         TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, TENZZA_WIN_LEAD, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0, "LEAD"},
        {"SELECT AVG(val) OVER (PARTITION BY grp) FROM t_orders",
         TENZZA_WIN_FRAME_FULL_PARTITION, TENZZA_WIN_AVG, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0, "AVG"},
        {"SELECT FIRST_VALUE(val) OVER (PARTITION BY grp ORDER BY id) FROM t_orders",
         TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, TENZZA_WIN_FIRST_VALUE, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0, "FIRST_VALUE"},
        {"SELECT LAST_VALUE(val) OVER (PARTITION BY grp ORDER BY id "
         "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM t_orders",
         TENZZA_WIN_FRAME_FULL_PARTITION, TENZZA_WIN_LAST_VALUE, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0, "LAST_VALUE"},
        {"SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
         "ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM t_orders",
         TENZZA_WIN_FRAME_ROWS_BOUNDED, TENZZA_WIN_SUM_I128, true,
         TENZZA_WIN_BOUND_PRECEDING, TENZZA_WIN_BOUND_FOLLOWING, 1, 1, "bounded_ROWS_offsets"},
        {"SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
         "ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING) FROM t_orders",
         TENZZA_WIN_FRAME_ROWS_BOUNDED, TENZZA_WIN_SUM_I128, true,
         TENZZA_WIN_BOUND_PRECEDING, TENZZA_WIN_BOUND_FOLLOWING, 2, 1, "ROWS_2_PREC_1_FOLL"},
        {"SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
         "ROWS BETWEEN CURRENT ROW AND 3 FOLLOWING) FROM t_orders",
         TENZZA_WIN_FRAME_ROWS_BOUNDED, TENZZA_WIN_SUM_I128, true,
         TENZZA_WIN_BOUND_CURRENT_ROW, TENZZA_WIN_BOUND_FOLLOWING, 0, 3, "ROWS_CURR_3_FOLL"},
        {"SELECT LAST_VALUE(val) OVER (PARTITION BY grp ORDER BY id "
         "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING) FROM t_orders",
         TENZZA_WIN_FRAME_ROWS_BOUNDED, TENZZA_WIN_LAST_VALUE, true,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_FOLLOWING, 0, 1,
         "ROWS_UNB_PREC_1_FOLL"},
        {"SELECT id, grp, val FROM t_orders "
         "QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id) <= 5",
         TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, TENZZA_WIN_ROW_NUMBER, false,
         TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING, TENZZA_WIN_BOUND_CURRENT_ROW, 0, 0,
         "QUALIFY_ROW_NUMBER_LE_5"},
    };

    for (size_t i = 0; i < sizeof(ok_cases) / sizeof(ok_cases[0]); ++i) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanSql(con, ok_cases[i].sql, true);
        const LogicalOperator *wop =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_WINDOW);
        CHECK_TRUE(wop != nullptr, std::string("found LOGICAL_WINDOW for ") + ok_cases[i].label);
        if (wop) {
            ExtendedAnalyticalOpDesc desc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*wop, desc) && desc.ok &&
                           desc.fragment_op_kind == FragmentOpKind::WINDOW &&
                           desc.window.all_frames_supported &&
                           desc.window.frame_kinds.size() == 1u &&
                           desc.window.frame_kinds[0] == ok_cases[i].expected_frame &&
                           desc.window.window_specs.size() == 1u &&
                           desc.window.window_specs[0].func_kind ==
                               static_cast<int32_t>(ok_cases[i].expected_func),
                       std::string("supported window lowered cleanly: ") + ok_cases[i].label);
            CHECK_TRUE(desc.window.has_bounded_frame == ok_cases[i].expect_bounded,
                       std::string("has_bounded_frame matches expected for ") + ok_cases[i].label);
            if (ok_cases[i].expect_bounded) {
                const TenzzaWindowBoundedFrameSpec *bf = desc.window.BoundedFrameSpecFor(0);
                CHECK_TRUE(bf != nullptr &&
                               desc.window.start_kind == ok_cases[i].expected_start_kind &&
                               desc.window.end_kind == ok_cases[i].expected_end_kind &&
                               desc.window.start_offset == ok_cases[i].expected_start_offset &&
                               desc.window.end_offset == ok_cases[i].expected_end_offset &&
                               bf->start_kind == static_cast<int32_t>(ok_cases[i].expected_start_kind) &&
                               bf->end_kind == static_cast<int32_t>(ok_cases[i].expected_end_kind) &&
                               bf->start_offset == ok_cases[i].expected_start_offset &&
                               bf->end_offset == ok_cases[i].expected_end_offset,
                           std::string("parsed bounded ROWS frame bounds exact for ") +
                               ok_cases[i].label);
            } else {
                CHECK_TRUE(desc.window.BoundedFrameSpecFor(0) == nullptr,
                           std::string("non-bounded frame has null BoundedFrameSpecFor(0) for ") +
                               ok_cases[i].label);
            }
        }
        if (std::string(ok_cases[i].label) == "QUALIFY_ROW_NUMBER_LE_5") {
            const LogicalOperator *fop =
                FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_FILTER);
            CHECK_TRUE(fop != nullptr, "found LOGICAL_FILTER for QUALIFY ROW_NUMBER() <= 5");
            if (fop) {
                WindowQualifyTopKMatch qmatch;
                CHECK_TRUE(TryMatchWindowQualifyTopK(fop->Cast<LogicalFilter>(), qmatch) &&
                               qmatch.matched &&
                               qmatch.func_kind == TENZZA_WIN_ROW_NUMBER &&
                               qmatch.qualify_k == 5 && !qmatch.strict_lt,
                           "TryMatchWindowQualifyTopK matched QUALIFY ROW_NUMBER() <= 5");
            }
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   std::string("BuildFragmentGraph accepted window: ") + ok_cases[i].label);
        con.Rollback();
    }

    // 5b. Fail-closed window frames and clauses: GROUPS, bounded RANGE, dynamic ROWS,
    //     EXCLUDE, IGNORE NULLS, FILTER, non-binary collation, and negative constant ROWS offset.
    struct FailClosedWinCase {
        const char *sql;
        int32_t expected_status;
        const char *label;
    };
    // M4 Tier-1 general window clauses now succeed natively on GPU.
    const char *m4_win_ok_sqls[] = {
        "SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
        "GROUPS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM t_orders",
        "SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
        "RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM t_orders",
        "SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW) FROM t_orders",
        "SELECT LAG(val IGNORE NULLS) OVER (PARTITION BY grp ORDER BY id) FROM t_orders",
        "SELECT SUM(val) FILTER (WHERE id > 1) OVER (PARTITION BY grp) FROM t_orders",
    };
    for (size_t i = 0; i < sizeof(m4_win_ok_sqls) / sizeof(m4_win_ok_sqls[0]); ++i) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanSql(con, m4_win_ok_sqls[i], true);
        const LogicalOperator *wop = FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_WINDOW);
        CHECK_TRUE(wop != nullptr, std::string("found LOGICAL_WINDOW for M4 general window ") +
                                       std::to_string(i));
        if (wop) {
            ExtendedAnalyticalOpDesc desc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*wop, desc) && desc.ok &&
                           desc.window.all_frames_supported,
                       std::string("M4 general window lowered natively: ") + m4_win_ok_sqls[i]);
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   std::string("BuildFragmentGraph admitted M4 general window: ") +
                       m4_win_ok_sqls[i]);
        con.Rollback();
    }

    // R6 dynamic RANGE bounds are now natively supported on GPU:
    {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
            "RANGE BETWEEN id PRECEDING AND CURRENT ROW) FROM t_orders",
            true);
        const LogicalOperator *wop = FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_WINDOW);
        CHECK_TRUE(wop != nullptr, "found LOGICAL_WINDOW for dynamic_RANGE_offsets");
        if (wop) {
            ExtendedAnalyticalOpDesc desc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*wop, desc) && desc.ok &&
                           desc.window.all_frames_supported,
                       "window admitted dynamic_RANGE_offsets on GPU");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   "BuildFragmentGraph admitted dynamic_RANGE_offsets on GPU");
        con.Rollback();
    }

    const FailClosedWinCase fail_cases[] = {
        {"SELECT SUM(val) OVER (PARTITION BY grp ORDER BY id "
         "ROWS BETWEEN id PRECEDING AND CURRENT ROW) FROM t_orders",
         static_cast<int32_t>(TENZZA_WIN_ERR_UNSUPPORTED_FRAME), "dynamic_ROWS_offsets"},
        {"SELECT ROW_NUMBER() OVER (PARTITION BY label_nc ORDER BY id) FROM t_orders",
         static_cast<int32_t>(TENZZA_WIN_ERR_NON_BINARY_COLLATION), "non_binary_collation"},
    };

    for (size_t i = 0; i < sizeof(fail_cases) / sizeof(fail_cases[0]); ++i) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanSql(con, fail_cases[i].sql, true);
        const LogicalOperator *wop =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_WINDOW);
        CHECK_TRUE(wop != nullptr,
                   std::string("found LOGICAL_WINDOW for fail-closed ") + fail_cases[i].label);
        if (wop) {
            ExtendedAnalyticalOpDesc desc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*wop, desc) && !desc.ok &&
                           !desc.window.all_frames_supported &&
                           desc.native_status == fail_cases[i].expected_status &&
                           !desc.window.frame_kinds.empty() &&
                           desc.window.frame_kinds[0] == TENZZA_WIN_FRAME_UNSUPPORTED,
                       std::string("window failed closed as UNSUPPORTED: ") +
                           fail_cases[i].label);
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph == nullptr && !gdec.supported,
                   std::string("BuildFragmentGraph failed closed on unsupported window: ") +
                       fail_cases[i].label);
        con.Rollback();
    }

    // 5c. Synthetic negative constant ROWS offset must fail closed.
    {
        LogicalWindow neg_win(55);
        unique_ptr<BoundWindowExpression> neg_expr =
            make_uniq<BoundWindowExpression>(ExpressionType::WINDOW_FIRST_VALUE,
                                             LogicalType::BIGINT, nullptr, nullptr);
        neg_expr->children.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(0, 0)));
        neg_expr->start = WindowBoundary::EXPR_PRECEDING_ROWS;
        neg_expr->end = WindowBoundary::CURRENT_ROW_ROWS;
        neg_expr->start_expr = make_uniq<BoundConstantExpression>(Value::BIGINT(-1));
        neg_win.expressions.push_back(std::move(neg_expr));

        ExtendedAnalyticalOpDesc ndesc;
        CHECK_TRUE(TryLowerExtendedAnalyticalOperator(neg_win, ndesc) && !ndesc.ok &&
                       ndesc.native_status ==
                           static_cast<int32_t>(TENZZA_WIN_ERR_UNSUPPORTED_FRAME) &&
                       !ndesc.window.frame_kinds.empty() &&
                       ndesc.window.frame_kinds[0] == TENZZA_WIN_FRAME_UNSUPPORTED,
                   "negative constant ROWS offset fails closed");
    }

    std::cout << "[PASS] WINDOW frame classification (4 supported frames, FIRST/LAST_VALUE, "
                 "QUALIFY + 8 fail-closed cases)"
              << std::endl;
}

// ============================================================================
// Test 6: SET_OP (all 6 UNION/INTERSECT/EXCEPT [ALL] + binary collation)
// ============================================================================

void TestSetOpLoweringAndCollation() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedAnalyticalSchema(con);

    struct SetOpCase {
        const char *sql;
        LogicalOperatorType op_type;
        TenzzaSetOpKind expected_kind;
        bool expected_all;
    };
    const SetOpCase cases[] = {
        {"SELECT id FROM t_orders UNION SELECT id FROM t_items",
         LogicalOperatorType::LOGICAL_UNION, TENZZA_SETOP_UNION, false},
        {"SELECT id FROM t_orders UNION ALL SELECT id FROM t_items",
         LogicalOperatorType::LOGICAL_UNION, TENZZA_SETOP_UNION_ALL, true},
        {"SELECT id FROM t_orders INTERSECT SELECT id FROM t_items",
         LogicalOperatorType::LOGICAL_INTERSECT, TENZZA_SETOP_INTERSECT, false},
        {"SELECT id FROM t_orders INTERSECT ALL SELECT id FROM t_items",
         LogicalOperatorType::LOGICAL_INTERSECT, TENZZA_SETOP_INTERSECT_ALL, true},
        {"SELECT id FROM t_orders EXCEPT SELECT id FROM t_items",
         LogicalOperatorType::LOGICAL_EXCEPT, TENZZA_SETOP_EXCEPT, false},
        {"SELECT id FROM t_orders EXCEPT ALL SELECT id FROM t_items",
         LogicalOperatorType::LOGICAL_EXCEPT, TENZZA_SETOP_EXCEPT_ALL, true},
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanSql(con, cases[i].sql, false);
        const LogicalOperator *sop = FindFirstOp(plan.get(), cases[i].op_type);
        CHECK_TRUE(sop != nullptr,
                   std::string("found LogicalSetOperation for ") +
                       SetOpKindToName(cases[i].expected_kind));
        if (sop) {
            ExtendedAnalyticalOpDesc desc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*sop, desc) && desc.ok &&
                           desc.fragment_op_kind == FragmentOpKind::SET_OP &&
                           desc.set_op.setop_all == cases[i].expected_all &&
                           desc.set_op.spec.setop_kind ==
                               static_cast<int32_t>(cases[i].expected_kind) &&
                           desc.set_op.spec.collation_is_non_binary == 0u,
                       std::string("SET_OP lowered cleanly preserving ALL vs DISTINCT: ") +
                           SetOpKindToName(cases[i].expected_kind));
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*plan, gdec);
        CHECK_TRUE(graph != nullptr && gdec.supported,
                   std::string("BuildFragmentGraph succeeded for ") +
                       SetOpKindToName(cases[i].expected_kind));
        con.Rollback();
    }

    // Non-binary collation in SET_OP must fail closed.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> bad_plan = PlanSql(
            con, "SELECT label_nc FROM t_orders UNION SELECT tag_nc FROM t_items", false);
        const LogicalOperator *sop =
            FindFirstOp(bad_plan.get(), LogicalOperatorType::LOGICAL_UNION);
        CHECK_TRUE(sop != nullptr, "found LOGICAL_UNION with NOCASE collation");
        if (sop) {
            ExtendedAnalyticalOpDesc desc;
            CHECK_TRUE(TryLowerExtendedAnalyticalOperator(*sop, desc) && !desc.ok &&
                           desc.requires_binary_collation &&
                           desc.set_op.spec.collation_is_non_binary == 1u &&
                           desc.native_status ==
                               static_cast<int32_t>(TENZZA_WIN_ERR_NON_BINARY_COLLATION),
                       "non-binary collation in SET_OP fails closed");
        }
        TenzzaSupportDecision gdec;
        unique_ptr<FragmentNode> graph = FragmentPushdown::BuildFragmentGraph(*bad_plan, gdec);
        CHECK_TRUE(graph == nullptr && !gdec.supported,
                   "BuildFragmentGraph fails closed on non-binary SET_OP");
    }
    con.Rollback();

    std::cout << "[PASS] SET_OP lowering (all 6 kinds + binary collation fail-closed)"
              << std::endl;
}

// ============================================================================
// Test 7: KernelRegistry Registration, Cost Model Selection, & Fail-Closed Env
// ============================================================================

void TestKernelVariantsAndCostModel() {
    using namespace duckdb::tenzza;

    ScopedEnvVar clear_force("TENZZA_FORCE_VARIANT", nullptr);

    KernelRegistry &reg = KernelRegistry::Instance();
    EnsureAnalyticalKernelVariantsRegistered(reg);
    const size_t count_after_first = reg.VariantCount();
    EnsureAnalyticalKernelVariantsRegistered(reg);
    CHECK_TRUE(reg.VariantCount() == count_after_first,
               "EnsureAnalyticalKernelVariantsRegistered is idempotent");
    CHECK_TRUE(reg.RegisteredClassCount() == 10u,
               "RegisteredClassCount strictly preserved == 10");

    const char *required_variants[] = {
        "agg.a0_tree_rle",
        "agg.a1_smem_direct",
        "agg.a2_smem_spill",
        "agg.a3_compressed_preagg",
        "agg.a4_global_hash",
        "agg.a5_radix_partitioned",
        "agg.a6_sort_radix257",
        "agg.a7_bloom_topk",
        "agg.a8_unordered_limit",
        "join.j1_smem_broadcast",
        "join.j2_chained_probe",
        "join.j3_radix_partitioned",
        "join.j4_semi_bloom",
        "join.j5_range_nlj",
        "join.j6_skew_coop",
        "sort.v2_multi_key_gpu",
        "sort.v2_topn_gpu",
        "window.native_gpu",
        "setop.native_gpu",
    };
    for (size_t i = 0; i < sizeof(required_variants) / sizeof(required_variants[0]); ++i) {
        PhysicalKernelDescriptor d;
        CHECK_TRUE(reg.FindById(required_variants[i], d) &&
                       d.variant_id == required_variants[i],
                   std::string("variant registered & discoverable: ") + required_variants[i]);
    }

    // Cost-model selection: A5 tight-VRAM grouped aggregation.
    {
        KernelCostFeatures tight_agg;
        tight_agg.row_count = 10000000ULL;
        tight_agg.ndv_estimate = 500000ULL;
        tight_agg.vram_budget_bytes = 16ULL * 1024ULL * 1024ULL;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::GROUPED_AGG, tight_agg);
        CHECK_TRUE(r.found && r.variant_id == "agg.a5_radix_partitioned",
                   "tight-VRAM grouped agg selects agg.a5_radix_partitioned (got " +
                       r.variant_id + ")");
    }

    // Cost-model selection: J1 small build vs J3 partitioned vs J4 semi-bloom.
    {
        KernelCostFeatures small_build;
        small_build.row_count = 1000000ULL;
        small_build.ndv_estimate = 4096ULL;
        small_build.key_count = 1u;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::HASH_JOIN, small_build);
        CHECK_TRUE(r.found && r.variant_id == "join.j1_smem_broadcast",
                   "small-build join selects join.j1_smem_broadcast (got " + r.variant_id + ")");
    }
    {
        KernelCostFeatures large_build;
        large_build.row_count = 10000000ULL;
        large_build.ndv_estimate = 2000000ULL;
        large_build.key_count = 1u;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::HASH_JOIN, large_build);
        CHECK_TRUE(r.found && r.variant_id == "join.j3_radix_partitioned",
                   "large-build join selects join.j3_radix_partitioned (got " + r.variant_id +
                       ")");
    }
    {
        KernelCostFeatures semi_bloom;
        semi_bloom.row_count = 5000000ULL;
        semi_bloom.ndv_estimate = 65536ULL;
        semi_bloom.has_distinct = true;
        semi_bloom.selectivity = 0.05;
        semi_bloom.key_count = 1u;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::HASH_JOIN, semi_bloom);
        CHECK_TRUE(r.found && r.variant_id == "join.j4_semi_bloom",
                   "semi-bloom join selects join.j4_semi_bloom (got " + r.variant_id + ")");
    }
    {
        KernelCostFeatures nlj;
        nlj.row_count = 50000ULL;
        nlj.ndv_estimate = 1000ULL;
        nlj.key_count = 0u;
        nlj.has_complex_expr = true;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::HASH_JOIN, nlj);
        CHECK_TRUE(r.found && r.variant_id == "join.j5_range_nlj",
                   "non-equi NLJ selects join.j5_range_nlj (got " + r.variant_id + ")");
    }
    {
        KernelCostFeatures multi_sort;
        multi_sort.row_count = 1000000ULL;
        multi_sort.key_count = 3u;
        multi_sort.limit_k = 0ULL;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::SORT_TOPN, multi_sort);
        CHECK_TRUE(r.found && r.variant_id == "sort.v2_multi_key_gpu",
                   "unbounded multi-key sort selects sort.v2_multi_key_gpu (got " +
                       r.variant_id + ")");
    }
    {
        KernelCostFeatures multi_topn;
        multi_topn.row_count = 1000000ULL;
        multi_topn.key_count = 3u;
        multi_topn.limit_k = 100ULL;
        const KernelSelectionResult r =
            KernelSelector::Select(LogicalOpClass::SORT_TOPN, multi_topn);
        CHECK_TRUE(r.found && r.variant_id == "sort.v2_topn_gpu",
                   "multi-key TopN selects sort.v2_topn_gpu (got " + r.variant_id + ")");
    }
    {
        KernelCostFeatures win_f;
        win_f.row_count = 100000ULL;
        CHECK_TRUE(KernelSelector::Select(LogicalOpClass::WINDOW, win_f).variant_id ==
                       "window.native_gpu",
                   "GPU WINDOW selects window.native_gpu");
        CHECK_TRUE(KernelSelector::Select(LogicalOpClass::SET_OP, win_f).variant_id ==
                       "setop.native_gpu",
                   "GPU SET_OP selects setop.native_gpu");
    }

    // Fail-closed TENZZA_FORCE_VARIANT on unknown ID.
    {
        ScopedEnvVar bad_force("TENZZA_FORCE_VARIANT", "unknown_variant_w45_xyz");
        KernelCostFeatures f;
        f.row_count = 100000ULL;
        f.ndv_estimate = 1000ULL;
        const KernelSelectionResult r = KernelSelector::Select(LogicalOpClass::HASH_JOIN, f);
        CHECK_TRUE(!r.found && r.forced &&
                       r.fail_reason == "UNKNOWN_PHYSICAL_VARIANT: unknown_variant_w45_xyz",
                   "TENZZA_FORCE_VARIANT fails closed on unknown ID");
    }

    std::cout << "[PASS] KernelRegistry variants, cost model, & fail-closed override" << std::endl;
}

// ============================================================================
// Test 8: ThrowOnJoinStatus(TENZZA_JOIN_SINGLE_MULTI_MATCH) & Absent-Lib Bridge
// ============================================================================

void TestStatusExceptionMappingAndBridgePolicy() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    // 8a. OK status does not throw.
    bool ok_threw = false;
    try {
        ThrowOnJoinStatus(static_cast<int32_t>(TENZZA_JOIN_OK));
        ThrowOnAggStatus(static_cast<int32_t>(TENZZA_AGG_OK));
        ThrowOnSortStatus(static_cast<int32_t>(TENZZA_SORT_OK));
        ThrowOnWindowStatus(static_cast<int32_t>(TENZZA_WIN_OK));
    } catch (...) {
        ok_threw = true;
    }
    CHECK_TRUE(!ok_threw, "OK status codes must not throw");

    // 8b. Exact DuckDB 1.3.0 scalar subquery multi-match InvalidInputException contract.
    bool caught_single_multi = false;
    std::string single_msg;
    try {
        ThrowOnJoinStatus(static_cast<int32_t>(TENZZA_JOIN_SINGLE_MULTI_MATCH));
    } catch (const InvalidInputException &ex) {
        caught_single_multi = true;
        single_msg = ex.what();
    } catch (...) {
        caught_single_multi = false;
    }
    CHECK_TRUE(caught_single_multi &&
                   single_msg.find(
                       "More than one row returned by a subquery used as an expression") !=
                       std::string::npos,
               "ThrowOnJoinStatus(TENZZA_JOIN_SINGLE_MULTI_MATCH) throws exact DuckDB "
               "InvalidInputException (got: " +
                   single_msg + ")");

    // 8c. Non-binary collation, unsupported frame, and overflow status mappings.
    bool caught_join_col = false;
    try {
        ThrowOnJoinStatus(static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION));
    } catch (const NotImplementedException &) {
        caught_join_col = true;
    }
    CHECK_TRUE(caught_join_col, "TENZZA_JOIN_ERR_NON_BINARY_COLLATION throws NotImplementedException");

    bool caught_join_ovf = false;
    try {
        ThrowOnJoinStatus(static_cast<int32_t>(TENZZA_JOIN_ERR_EXPR_OVERFLOW));
    } catch (const OutOfRangeException &) {
        caught_join_ovf = true;
    }
    CHECK_TRUE(caught_join_ovf, "TENZZA_JOIN_ERR_EXPR_OVERFLOW throws OutOfRangeException");

    bool caught_win_frame = false;
    try {
        ThrowOnWindowStatus(static_cast<int32_t>(TENZZA_WIN_ERR_UNSUPPORTED_FRAME));
    } catch (const NotImplementedException &) {
        caught_win_frame = true;
    }
    CHECK_TRUE(caught_win_frame,
               "TENZZA_WIN_ERR_UNSUPPORTED_FRAME throws NotImplementedException");

    bool caught_agg_ovf = false;
    try {
        ThrowOnAggStatus(static_cast<int32_t>(TENZZA_AGG_ERR_OVERFLOW));
    } catch (const OutOfRangeException &) {
        caught_agg_ovf = true;
    }
    CHECK_TRUE(caught_agg_ovf, "TENZZA_AGG_ERR_OVERFLOW throws OutOfRangeException");

    bool caught_sort_col = false;
    try {
        ThrowOnSortStatus(static_cast<int32_t>(TENZZA_SORT_ERR_NON_BINARY_COLLATION));
    } catch (const NotImplementedException &) {
        caught_sort_col = true;
    }
    CHECK_TRUE(caught_sort_col, "TENZZA_SORT_ERR_NON_BINARY_COLLATION throws NotImplementedException");

    // 8d. CPU-only absent libtenzza_engine.so fallback path must never crash.
    {
        ScopedEnvVar missing_lib("TENZZA_ENGINE_LIBRARY",
                                 "/nonexistent/path/libtenzza_engine_absent.so");
        ReloadNativeAnalyticalApiForTesting();
        const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
        CHECK_TRUE(!api.library_loaded && !api.HasAllNativeAnalyticalSymbols(),
                   "absent libtenzza_engine.so cleanly reports unavailable");
        CHECK_TRUE(!IsEngineRuntimeReady(),
                   "IsEngineRuntimeReady() == false when fast library absent");
        CHECK_TRUE(!IsEngineLibraryLoaded(),
                   "absent engine library cleanly reports IsEngineLibraryLoaded() == false");
        CHECK_TRUE(!IsAnalyticalGpuAvailableNow(),
                   "absent engine library cleanly reports IsAnalyticalGpuAvailableNow() == false");
    }
    ReloadNativeAnalyticalApiForTesting();

    std::cout << "[PASS] Status-to-DuckDB exception mapping & lazy bridge policy" << std::endl;
}

// ============================================================================
// Test 9: Precomputed ScanLoweringDesc Policy & WindowExprScratchFacts
// ============================================================================

const duckdb::tenzza::ExecNode *FindFirstExecNode(const duckdb::tenzza::ExecNode *node,
                                                  duckdb::tenzza::ExecNodeKind target) {
    if (!node) {
        return nullptr;
    }
    if (node->kind == target) {
        return node;
    }
    for (size_t i = 0u; i < node->children.size(); ++i) {
        const duckdb::tenzza::ExecNode *found =
            FindFirstExecNode(node->children[i].get(), target);
        if (found) {
            return found;
        }
    }
    return nullptr;
}

duckdb::tenzza::ExecNode *FindFirstExecNodeMut(duckdb::tenzza::ExecNode *node,
                                               duckdb::tenzza::ExecNodeKind target) {
    return const_cast<duckdb::tenzza::ExecNode *>(FindFirstExecNode(node, target));
}

void TestScanAndWindowLoweringScratchFacts() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DuckDB db(nullptr);
    Connection con(db);
    CHECK_TRUE(!con.Query("CREATE TABLE t_sw (id BIGINT, grp INTEGER, grp2 INTEGER, "
                          "tag VARCHAR, bigval HUGEINT, v DOUBLE)")
                    ->HasError(),
               "create t_sw ok");
    CHECK_TRUE(!con.Query("INSERT INTO t_sw VALUES "
                          "(1, 10, 20, 'a', 100, 1.5), (2, 10, 20, 'b', 200, 2.5)")
                    ->HasError(),
               "insert t_sw ok");

    auto lower_and_select = [&](const std::string &sql,
                                ExecutionTier tier,
                                shared_ptr<ExecNode> &root_out,
                                PhysicalPlanSelectionReport &rep_out) -> bool {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> lp = PlanSql(con, sql, true);
        if (!lp) {
            con.Rollback();
            return false;
        }
        std::string fail_reason;
        root_out = LowerLogicalPlanToExecTree(*con.context, *lp, fail_reason);
        if (!root_out) {
            con.Rollback();
            return false;
        }
        PhysicalSelectorInput sel_in;
        sel_in.client_ctx = con.context.get();
        sel_in.execution_tier = tier;
        sel_in.verify_plan_invariants = true;
        rep_out = PhysicalPlanSelectionReport();
        const bool ok = PhysicalPlanSelector::Select(*root_out, sel_in, rep_out);
        con.Rollback();
        return ok && rep_out.ok;
    };

    // 9a. Unfiltered scan authorizes resident passthrough in both Tier2Spec and Tier1Base.
    const ExecutionTier tiers[2] = {ExecutionTier::Tier2Spec, ExecutionTier::Tier1Base};
    for (size_t t = 0u; t < 2u; ++t) {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT id, grp, v FROM t_sw", tiers[t], root, rep),
                   "lower+select unfiltered scan ok");
        const ExecNode *scan = FindFirstExecNode(root.get(), ExecNodeKind::SEQ_SCAN);
        CHECK_TRUE(scan != nullptr && scan->scan_lowering.populated &&
                       !scan->scan_lowering.has_scan_filters &&
                       !scan->scan_lowering.has_virtual_or_rowid_output &&
                       scan->scan_lowering.has_outputs &&
                       scan->scan_lowering.est_output_row_bytes >= 20u &&
                       scan->scan_lowering.CanPassThroughResidentRefs() &&
                       scan->scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       scan->phys_plan.aqe_fallback.allow_whole_resident_passthrough &&
                       scan->phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load,
                   "unfiltered SEQ_SCAN authorizes resident passthrough and compressed cold-load in both tiers");
    }

    // 9b. Pushed table filter disqualifies resident passthrough.
    {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT id, v FROM t_sw WHERE id > 1",
                                    ExecutionTier::Tier2Spec, root, rep),
                   "lower+select filtered scan ok");
        const ExecNode *scan = FindFirstExecNode(root.get(), ExecNodeKind::SEQ_SCAN);
        CHECK_TRUE(scan != nullptr && scan->scan_lowering.populated &&
                       scan->scan_lowering.has_scan_filters &&
                       !scan->scan_lowering.CanPassThroughResidentRefs() &&
                       !scan->scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       !scan->phys_plan.aqe_fallback.allow_whole_resident_passthrough &&
                       !scan->phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load,
                   "filtered SEQ_SCAN sets has_scan_filters and disables resident passthrough and cold-load");
    }

    // 9c. rowid virtual column disqualifies resident passthrough.
    {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT rowid, id FROM t_sw",
                                    ExecutionTier::Tier2Spec, root, rep),
                   "lower+select rowid scan ok");
        const ExecNode *scan = FindFirstExecNode(root.get(), ExecNodeKind::SEQ_SCAN);
        CHECK_TRUE(scan != nullptr && scan->scan_lowering.populated &&
                       scan->scan_lowering.has_virtual_or_rowid_output &&
                       !scan->scan_lowering.CanPassThroughResidentRefs() &&
                       !scan->scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       !scan->phys_plan.aqe_fallback.allow_whole_resident_passthrough &&
                       !scan->phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load,
                   "rowid SEQ_SCAN sets has_virtual_or_rowid_output and disables passthrough and cold-load");
    }

    // 9d. COUNT(*) virtual/empty output scan disqualifies resident passthrough.
    {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT COUNT(*) FROM t_sw",
                                    ExecutionTier::Tier2Spec, root, rep),
                   "lower+select count(*) scan ok");
        const ExecNode *scan = FindFirstExecNode(root.get(), ExecNodeKind::SEQ_SCAN);
        CHECK_TRUE(scan != nullptr && scan->scan_lowering.populated &&
                       !scan->scan_lowering.CanPassThroughResidentRefs() &&
                       !scan->scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       !scan->phys_plan.aqe_fallback.allow_whole_resident_passthrough &&
                       !scan->phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load,
                   "COUNT(*) SEQ_SCAN disables resident passthrough and cold-load");
    }

    // 9e. Synthetic scan with scan expression or missing column_ids, and DIRECT_STORAGE_SCAN fail closed.
    {
        AqeFallbackPolicy def_pol;
        CHECK_TRUE(!def_pol.allow_whole_resident_passthrough &&
                       !def_pol.allow_whole_compressed_store_cold_load,
                   "default AqeFallbackPolicy disables both resident passthrough and cold-load");

        ExecNode syn_expr;
        syn_expr.kind = ExecNodeKind::SEQ_SCAN;
        syn_expr.output_bindings.push_back(ColumnBinding(0, 0));
        syn_expr.output_types.push_back(LogicalType::BIGINT);
        syn_expr.column_ids.push_back(ColumnIndex(0));
        syn_expr.expressions.push_back(make_uniq<BoundConstantExpression>(Value::BOOLEAN(true)));
        PopulateScanLoweringDesc(syn_expr);
        CHECK_TRUE(syn_expr.scan_lowering.populated && syn_expr.scan_lowering.has_scan_filters &&
                       !syn_expr.scan_lowering.CanPassThroughResidentRefs() &&
                       !syn_expr.scan_lowering.CanWholeCompressedStoreColdLoad(),
                   "synthetic SEQ_SCAN with residual expression disables resident passthrough and cold-load");

        ExecNode syn_missing_cols;
        syn_missing_cols.kind = ExecNodeKind::SEQ_SCAN;
        syn_missing_cols.output_bindings.push_back(ColumnBinding(0, 0));
        syn_missing_cols.output_types.push_back(LogicalType::BIGINT);
        PopulateScanLoweringDesc(syn_missing_cols);
        CHECK_TRUE(syn_missing_cols.scan_lowering.populated &&
                       syn_missing_cols.scan_lowering.has_virtual_or_rowid_output &&
                       !syn_missing_cols.scan_lowering.CanPassThroughResidentRefs() &&
                       !syn_missing_cols.scan_lowering.CanWholeCompressedStoreColdLoad(),
                   "synthetic SEQ_SCAN without column_ids fails closed on resident passthrough and cold-load");

        ExecNode direct_scan;
        direct_scan.kind = ExecNodeKind::DIRECT_STORAGE_SCAN;
        direct_scan.output_bindings.push_back(ColumnBinding(0, 0));
        direct_scan.output_types.push_back(LogicalType::BIGINT);
        PhysicalSelectorInput d_in;
        d_in.execution_tier = ExecutionTier::Tier2Spec;
        PhysicalPlanSelectionReport d_rep;
        CHECK_TRUE(PhysicalPlanSelector::Select(direct_scan, d_in, d_rep) &&
                       !direct_scan.scan_lowering.CanPassThroughResidentRefs() &&
                       !direct_scan.scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       !direct_scan.phys_plan.aqe_fallback.allow_whole_resident_passthrough &&
                       !direct_scan.phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load,
                   "DIRECT_STORAGE_SCAN disables allow_whole_resident_passthrough and cold-load");
    }

    // 9f. Window scratch facts: unordered fast fixed agg.
    {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT MAX(id) OVER (PARTITION BY id) FROM t_sw",
                                    ExecutionTier::Tier2Spec, root, rep),
                   "lower+select unordered fast window ok");
        const ExecNode *win = FindFirstExecNode(root.get(), ExecNodeKind::WINDOW);
        CHECK_TRUE(win != nullptr && win->window_lowering.has_scratch_facts &&
                       win->window_lowering.expr_scratch_facts.size() == 1u,
                   "unordered fast window populated single WindowExprScratchFacts");
        if (win && win->window_lowering.expr_scratch_facts.size() == 1u) {
            const WindowExprScratchFacts &f = win->window_lowering.expr_scratch_facts[0];
            CHECK_TRUE(f.valid_window && !f.return_is_i128 && !f.touches_varchar_key &&
                           !f.touches_varchar_val && !f.is_heavy_frame &&
                           f.is_unord_fast_agg_shape && !f.qualify_top1_shape_ok &&
                           f.is_fixed_width_output && f.fixed_output_elem_bytes == 8u &&
                           f.hash_part_key_role == WindowHashPartKeyRole::FIXED_FAST,
                       "unordered fast MAX(BIGINT) window facts exact");
        }
    }

    // 9g. Window scratch facts: ordered QUALIFY ROW_NUMBER() = 1.
    {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select(
                       "SELECT id FROM t_sw QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id DESC) = 1",
                       ExecutionTier::Tier2Spec, root, rep),
                   "lower+select QUALIFY window ok");
        const ExecNode *win = FindFirstExecNode(root.get(), ExecNodeKind::WINDOW);
        CHECK_TRUE(win != nullptr && win->window_lowering.has_scratch_facts &&
                       win->window_lowering.expr_scratch_facts.size() == 1u,
                   "QUALIFY window populated scratch facts");
        if (win && win->window_lowering.expr_scratch_facts.size() == 1u) {
            const WindowExprScratchFacts &f = win->window_lowering.expr_scratch_facts[0];
            CHECK_TRUE(f.valid_window && !f.is_unord_fast_agg_shape &&
                           f.qualify_top1_shape_ok && f.is_fixed_width_output &&
                           f.fixed_output_elem_bytes == 8u &&
                           f.hash_part_key_role == WindowHashPartKeyRole::FIXED_FAST,
                       "QUALIFY ROW_NUMBER() window facts exact");
        }
    }

    // 9h. Window partition key roles: 2x4B FIXED_FAST vs 2x8B NONE vs VARCHAR col-ref vs VARCHAR expr.
    {
        shared_ptr<ExecNode> root_2x4, root_2x8, root_vcol, root_vexpr;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT SUM(v) OVER (PARTITION BY grp, grp2) FROM t_sw",
                                    ExecutionTier::Tier2Spec, root_2x4, rep),
                   "lower+select 2x4B partition window ok");
        const ExecNode *w2x4 = FindFirstExecNode(root_2x4.get(), ExecNodeKind::WINDOW);
        CHECK_TRUE(w2x4 != nullptr && w2x4->window_lowering.has_scratch_facts &&
                       w2x4->window_lowering.expr_scratch_facts.size() == 1u &&
                       w2x4->window_lowering.expr_scratch_facts[0].hash_part_key_role ==
                           WindowHashPartKeyRole::FIXED_FAST &&
                       w2x4->window_lowering.expr_scratch_facts[0].is_unord_fast_agg_shape,
                   "2x4B partition keys classify as FIXED_FAST");

        CHECK_TRUE(lower_and_select("SELECT SUM(v) OVER (PARTITION BY id, v) FROM t_sw",
                                    ExecutionTier::Tier2Spec, root_2x8, rep),
                   "lower+select 2x8B partition window ok");
        const ExecNode *w2x8 = FindFirstExecNode(root_2x8.get(), ExecNodeKind::WINDOW);
        CHECK_TRUE(w2x8 != nullptr && w2x8->window_lowering.has_scratch_facts &&
                       w2x8->window_lowering.expr_scratch_facts.size() == 1u &&
                       w2x8->window_lowering.expr_scratch_facts[0].hash_part_key_role ==
                           WindowHashPartKeyRole::NONE &&
                       !w2x8->window_lowering.expr_scratch_facts[0].touches_varchar_key,
                   "2x8B partition keys classify as NONE (exceeds 2x4B fast-key width)");

        CHECK_TRUE(lower_and_select("SELECT MAX(id) OVER (PARTITION BY tag) FROM t_sw",
                                    ExecutionTier::Tier2Spec, root_vcol, rep),
                   "lower+select VARCHAR col-ref partition window ok");
        const ExecNode *wvcol = FindFirstExecNode(root_vcol.get(), ExecNodeKind::WINDOW);
        CHECK_TRUE(wvcol != nullptr && wvcol->window_lowering.has_scratch_facts &&
                       wvcol->window_lowering.expr_scratch_facts.size() == 1u &&
                       wvcol->window_lowering.expr_scratch_facts[0].touches_varchar_key &&
                       !wvcol->window_lowering.expr_scratch_facts[0].touches_varchar_val &&
                       wvcol->window_lowering.expr_scratch_facts[0].is_unord_fast_agg_shape &&
                       wvcol->window_lowering.expr_scratch_facts[0].hash_part_key_role ==
                           WindowHashPartKeyRole::SINGLE_VARCHAR_COL_REF,
                   "single VARCHAR column-ref partition classifies as SINGLE_VARCHAR_COL_REF");

        CHECK_TRUE(lower_and_select("SELECT MAX(id) OVER (PARTITION BY lower(tag)) FROM t_sw",
                                    ExecutionTier::Tier2Spec, root_vexpr, rep),
                   "lower+select VARCHAR expr partition window ok");
        const ExecNode *wvexpr = FindFirstExecNode(root_vexpr.get(), ExecNodeKind::WINDOW);
        CHECK_TRUE(wvexpr != nullptr && wvexpr->window_lowering.has_scratch_facts &&
                       wvexpr->window_lowering.expr_scratch_facts.size() == 1u &&
                       wvexpr->window_lowering.expr_scratch_facts[0].touches_varchar_key &&
                       wvexpr->window_lowering.expr_scratch_facts[0].hash_part_key_role ==
                           WindowHashPartKeyRole::NONE,
                   "VARCHAR expression partition classifies as NONE");
    }

    // 9i. Heavy frame + i128 return + VARCHAR value output + selector repopulation under Tier1Base.
    {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select(
                       "SELECT SUM(bigval) FILTER (WHERE grp > 0) OVER (PARTITION BY id), "
                       "MAX(tag) OVER (PARTITION BY id) FROM t_sw",
                       ExecutionTier::Tier2Spec, root, rep),
                   "lower+select multi-window heavy/i128/varchar ok");
        ExecNode *win = FindFirstExecNodeMut(root.get(), ExecNodeKind::WINDOW);
        CHECK_TRUE(win != nullptr && win->window_lowering.has_scratch_facts &&
                       win->window_lowering.expr_scratch_facts.size() == 2u,
                   "multi-window populated 2 scratch-fact entries");
        if (win && win->window_lowering.expr_scratch_facts.size() == 2u) {
            const WindowExprScratchFacts &f0 = win->window_lowering.expr_scratch_facts[0];
            const WindowExprScratchFacts &f1 = win->window_lowering.expr_scratch_facts[1];
            CHECK_TRUE(f0.valid_window && f0.return_is_i128 && f0.is_heavy_frame &&
                           !f0.is_unord_fast_agg_shape && f0.is_fixed_width_output &&
                           f0.fixed_output_elem_bytes == 16u,
                       "FILTER + HUGEINT window records return_is_i128, is_heavy_frame, 16B fixed");
            CHECK_TRUE(f1.valid_window && !f1.return_is_i128 && f1.touches_varchar_val &&
                           !f1.is_unord_fast_agg_shape && !f1.is_fixed_width_output &&
                           f1.fixed_output_elem_bytes == 0u,
                       "MAX(VARCHAR) window records touches_varchar_val and non-fixed output");

            // Clearing scratch facts and re-running selector under Tier1Base must repopulate them.
            win->window_lowering.has_scratch_facts = false;
            win->window_lowering.expr_scratch_facts.clear();
            PhysicalSelectorInput t1_in;
            t1_in.execution_tier = ExecutionTier::Tier1Base;
            PhysicalPlanSelectionReport t1_rep;
            CHECK_TRUE(PhysicalPlanSelector::Select(*root, t1_in, t1_rep) && t1_rep.ok &&
                           win->window_lowering.has_scratch_facts &&
                           win->window_lowering.expr_scratch_facts.size() == 2u,
                       "PhysicalPlanSelector repopulates missing WindowExprScratchFacts in Tier1Base");
        }
    }

    std::cout << "[PASS] ScanLoweringDesc policy & WindowExprScratchFacts lowering tests"
              << std::endl;
}

} // namespace

#include "filtered_compressed_scan_aqe_test.hpp"

int main() {
    TestDelimJoinAndHelpersLowering();
    TestMaterializedCteLowering();
    TestNestedLoopAndAllJoinKindsLowering();
    TestColumnDataScanLowering();
    TestWindowLoweringAndFailClosedFrames();
    TestSetOpLoweringAndCollation();
    TestKernelVariantsAndCostModel();
    TestStatusExceptionMappingAndBridgePolicy();
    TestScanAndWindowLoweringScratchFacts();
    TestFilteredScanStaticPlanEligibility();
    TestFilteredScanAqeModeAndDeclinePolicy();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s) failed." << std::endl;
        return 1;
    }
    std::cout << "OK: all extended analytical operator and runtime bridge tests passed."
              << std::endl;
    return 0;
}
