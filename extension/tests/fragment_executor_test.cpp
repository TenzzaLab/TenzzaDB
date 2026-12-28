// SPDX-License-Identifier: Apache-2.0
// Distinct slice sizing tests are licensed under LicenseRef-MITNAR-1.0.
// End-to-end strict -std=c++11 test suite for native GPU FragmentExecutor:
//   - All 22 canonical TPC-H queries (Q01..Q22) on SF1 DuckDB with exact Oracle parity
//   - Window functions (ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, SUM/AVG/MIN/MAX/COUNT
//     across FULL_PARTITION / ROWS / RANGE frames + fail-closed bounded frame check)
//   - Set operations (UNION [ALL], INTERSECT [ALL], EXCEPT [ALL])
//   - SINGLE subquery multi-match -> duckdb::InvalidInputException
//   - Mandatory non-binary VARCHAR collation fail-closed check
//   - Honest forced-variant execution (A2, A5, J1, J3, J4, SortV2, Window, SetOp) +
//     ineligible forced variant -> NotImplementedException
//   - Native GPU proof via /proc/self/maps (libtenzza_engine.so present,
//     libtenzza_engine.so absent).

#include "abi/ops_dispatch.hpp"
#include "executor/fragment_executor.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/aqe_runtime.hpp"
#include "plan/exec_ir.hpp"
#include "plan/expr_exec_plan.hpp"
#include "plan/plan_json_serializer.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/gpu_post_optimizer.hpp"
#include "duckdb/function/cast/default_casts.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/parallel/thread_context.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/materialized_query_result.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

// Scalar dictionary plan-once, contract, and live AQE tests are licensed under
// LicenseRef-MITNAR-1.0, TenzzaLab 2026.
#include "abi/column_bridge.hpp"
#include "executor/operators/agg_sink.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_extension.hpp"

namespace {

int g_failures = 0;

void CheckTrue(bool cond, const std::string &msg, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << msg << std::endl;
        ++g_failures;
    }
}

#define CHECK_TRUE(cond, msg) CheckTrue((cond), (msg), __LINE__)

bool FileExists(const std::string &path) {
    std::ifstream f(path.c_str());
    return f.good();
}

std::string ReadWholeFile(const std::string &path) {
    std::ifstream f(path.c_str());
    if (!f.good()) {
        return std::string();
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool HasExecutedVariant(const duckdb::tenzza::ExecutionStats &stats, const std::string &vid) {
    for (size_t i = 0; i < stats.executed_variants.size(); ++i) {
        if (stats.executed_variants[i] == vid) {
            return true;
        }
    }
    return false;
}

std::string JoinVariantList(const std::vector<std::string> &v) {
    std::ostringstream ss;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) {
            ss << ",";
        }
        ss << v[i];
    }
    return ss.str();
}

struct RowValue {
    std::vector<duckdb::Value> cols;
};

std::vector<RowValue> CollectionToRows(const duckdb::ColumnDataCollection &coll) {
    std::vector<RowValue> rows;
    rows.reserve(static_cast<size_t>(coll.Count()));
    duckdb::ColumnDataScanState scan_state;
    coll.InitializeScan(scan_state);
    duckdb::DataChunk chunk;
    coll.InitializeScanChunk(chunk);
    while (coll.Scan(scan_state, chunk)) {
        for (duckdb::idx_t r = 0; r < chunk.size(); ++r) {
            RowValue rv;
            rv.cols.reserve(chunk.ColumnCount());
            for (duckdb::idx_t c = 0; c < chunk.ColumnCount(); ++c) {
                rv.cols.push_back(chunk.GetValue(c, r));
            }
            rows.push_back(std::move(rv));
        }
    }
    return rows;
}

bool NestedValuesExactBitMatch(const duckdb::Value &a, const duckdb::Value &b) {
    if (a.IsNull() && b.IsNull()) {
        return true;
    }
    if (a.IsNull() != b.IsNull()) {
        return false;
    }
    const duckdb::LogicalTypeId ta = a.type().id();
    const duckdb::LogicalTypeId tb = b.type().id();
    if (ta != tb) {
        return false;
    }
    if (ta == duckdb::LogicalTypeId::FLOAT) {
        const float fa = duckdb::FloatValue::Get(a);
        const float fb = duckdb::FloatValue::Get(b);
        if (std::isnan(fa) && std::isnan(fb)) {
            return true;
        }
        return std::memcmp(&fa, &fb, sizeof(float)) == 0;
    }
    if (ta == duckdb::LogicalTypeId::DOUBLE) {
        const double da = duckdb::DoubleValue::Get(a);
        const double db = duckdb::DoubleValue::Get(b);
        if (std::isnan(da) && std::isnan(db)) {
            return true;
        }
        return std::memcmp(&da, &db, sizeof(double)) == 0;
    }
    if (ta == duckdb::LogicalTypeId::LIST || ta == duckdb::LogicalTypeId::MAP) {
        const auto &ca = (ta == duckdb::LogicalTypeId::MAP) ? duckdb::MapValue::GetChildren(a)
                                                            : duckdb::ListValue::GetChildren(a);
        const auto &cb = (tb == duckdb::LogicalTypeId::MAP) ? duckdb::MapValue::GetChildren(b)
                                                            : duckdb::ListValue::GetChildren(b);
        if (ca.size() != cb.size()) {
            return false;
        }
        for (size_t i = 0; i < ca.size(); ++i) {
            if (!NestedValuesExactBitMatch(ca[i], cb[i])) {
                return false;
            }
        }
        return true;
    }
    if (ta == duckdb::LogicalTypeId::STRUCT) {
        const auto &ca = duckdb::StructValue::GetChildren(a);
        const auto &cb = duckdb::StructValue::GetChildren(b);
        if (ca.size() != cb.size()) {
            return false;
        }
        for (size_t i = 0; i < ca.size(); ++i) {
            if (!NestedValuesExactBitMatch(ca[i], cb[i])) {
                return false;
            }
        }
        return true;
    }
    if (ta == duckdb::LogicalTypeId::ARRAY) {
        const auto &ca = duckdb::ArrayValue::GetChildren(a);
        const auto &cb = duckdb::ArrayValue::GetChildren(b);
        if (ca.size() != cb.size()) {
            return false;
        }
        for (size_t i = 0; i < ca.size(); ++i) {
            if (!NestedValuesExactBitMatch(ca[i], cb[i])) {
                return false;
            }
        }
        return true;
    }
    return a == b;
}

bool ValuesMatch(const duckdb::Value &a, const duckdb::Value &b) {
    if (a.IsNull() && b.IsNull()) {
        return true;
    }
    if (a.IsNull() != b.IsNull()) {
        return false;
    }
    if (a.type().IsNested() && b.type().IsNested()) {
        return NestedValuesExactBitMatch(a, b);
    }
    const duckdb::LogicalTypeId ta = a.type().id();
    const duckdb::LogicalTypeId tb = b.type().id();
    if (ta == duckdb::LogicalTypeId::DOUBLE || tb == duckdb::LogicalTypeId::DOUBLE ||
        ta == duckdb::LogicalTypeId::FLOAT || tb == duckdb::LogicalTypeId::FLOAT) {
        const double da = a.GetValue<double>();
        const double db = b.GetValue<double>();
        if (std::isnan(da) && std::isnan(db)) {
            return true;
        }
        if (std::isinf(da) && std::isinf(db) && ((da > 0) == (db > 0))) {
            return true;
        }
        const double diff = std::fabs(da - db);
        const double scale = std::max(1.0, std::max(std::fabs(da), std::fabs(db)));
        return diff <= 1e-6 * scale;
    }
    if (ta == duckdb::LogicalTypeId::DECIMAL && tb == duckdb::LogicalTypeId::DECIMAL) {
        return a.ToString() == b.ToString();
    }
    return a == b;
}

std::string ValueSortKey(const duckdb::Value &v) {
    if (v.IsNull()) {
        return "\x01NULL";
    }
    const duckdb::LogicalTypeId tid = v.type().id();
    if (tid == duckdb::LogicalTypeId::DOUBLE || tid == duckdb::LogicalTypeId::FLOAT) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4) << v.GetValue<double>();
        return "\x02" + ss.str();
    }
    return "\x02" + v.ToString();
}

std::string RowSortKey(const RowValue &r) {
    std::ostringstream ss;
    for (size_t c = 0; c < r.cols.size(); ++c) {
        if (c > 0) {
            ss << "\x1f";
        }
        ss << ValueSortKey(r.cols[c]);
    }
    return ss.str();
}

std::string FormatRow(const RowValue &r) {
    std::ostringstream ss;
    ss << "(";
    for (size_t c = 0; c < r.cols.size(); ++c) {
        if (c > 0) {
            ss << ", ";
        }
        ss << (r.cols[c].IsNull() ? "NULL" : r.cols[c].ToString());
    }
    ss << ")";
    return ss.str();
}

bool CompareRows(std::vector<RowValue> gpu_rows, std::vector<RowValue> oracle_rows,
                 bool order_sensitive, std::string &diff_out) {
    if (gpu_rows.size() != oracle_rows.size()) {
        std::ostringstream ss;
        ss << "row count mismatch: gpu=" << gpu_rows.size()
           << " oracle=" << oracle_rows.size();
        diff_out = ss.str();
        return false;
    }
    if (!order_sensitive) {
        std::sort(gpu_rows.begin(), gpu_rows.end(),
                  [](const RowValue &a, const RowValue &b) {
                      return RowSortKey(a) < RowSortKey(b);
                  });
        std::sort(oracle_rows.begin(), oracle_rows.end(),
                  [](const RowValue &a, const RowValue &b) {
                      return RowSortKey(a) < RowSortKey(b);
                  });
    }
    for (size_t r = 0; r < gpu_rows.size(); ++r) {
        if (gpu_rows[r].cols.size() != oracle_rows[r].cols.size()) {
            diff_out = "column count mismatch at row " + std::to_string(r);
            return false;
        }
        for (size_t c = 0; c < gpu_rows[r].cols.size(); ++c) {
            if (!ValuesMatch(gpu_rows[r].cols[c], oracle_rows[r].cols[c])) {
                std::ostringstream ss;
                ss << "mismatch at row " << r << " col " << c
                   << ": gpu=" << FormatRow(gpu_rows[r])
                   << " oracle=" << FormatRow(oracle_rows[r]);
                diff_out = ss.str();
                return false;
            }
        }
    }
    return true;
}

bool ExecuteGpuAndCompareOracle(duckdb::Connection &con, const std::string &label,
                                const std::string &sql, const std::string &forced_variant,
                                duckdb::tenzza::ExecutionStats &stats_out,
                                bool expect_order_sensitive,
                                size_t *row_count_out = nullptr) {
    // 1. Run DuckDB Oracle query first.
    duckdb::unique_ptr<duckdb::MaterializedQueryResult> oracle_res = con.Query(sql);
    if (oracle_res->HasError()) {
        std::cerr << "[FAIL] " << label << " Oracle query failed: " << oracle_res->GetError()
                  << std::endl;
        ++g_failures;
        return false;
    }
    std::vector<RowValue> oracle_rows = CollectionToRows(oracle_res->Collection());

    // 2. Parse, plan, optimize, lower, and execute on GPU inside a read transaction.
    con.context->transaction.BeginTransaction();
    bool tx_active = true;
    try {
        duckdb::Parser parser;
        parser.ParseQuery(sql);
        if (parser.statements.empty()) {
            throw duckdb::InternalException("Parser produced no statements");
        }
        duckdb::Planner planner(*con.context);
        planner.CreatePlan(std::move(parser.statements[0]));
        duckdb::unique_ptr<duckdb::LogicalOperator> plan = std::move(planner.plan);
        duckdb::Optimizer optimizer(*planner.binder, *con.context);
        plan = optimizer.Optimize(std::move(plan));
        plan->ResolveOperatorTypes();

        std::string fail_reason;
        const bool can_lower =
            duckdb::tenzza::CanLowerLogicalPlanToExec(*con.context, *plan, fail_reason);
        if (!can_lower) {
            con.context->transaction.Rollback(nullptr);
            tx_active = false;
            std::cerr << "[FAIL] " << label
                      << " CanLowerLogicalPlanToExec=false: " << fail_reason << std::endl;
            ++g_failures;
            return false;
        }

        duckdb::shared_ptr<duckdb::tenzza::ExecNode> lowered =
            duckdb::tenzza::LowerLogicalPlanToExecTree(*con.context, *plan, fail_reason);
        if (!lowered) {
            con.context->transaction.Rollback(nullptr);
            tx_active = false;
            std::cerr << "[FAIL] " << label
                      << " LowerLogicalPlanToExecTree=nullptr: " << fail_reason << std::endl;
            ++g_failures;
            return false;
        }

        duckdb::ColumnDataCollection gpu_coll(*con.context, lowered->output_types);
        duckdb::ThreadContext thread_ctx(*con.context);
        duckdb::ExecutionContext exec_ctx(*con.context, thread_ctx, nullptr);

        duckdb::tenzza::ExecuteExecTreeOnGpu(exec_ctx, *lowered, forced_variant, 0, gpu_coll,
                                              stats_out, nullptr);

        con.context->transaction.Commit();
        tx_active = false;

        std::vector<RowValue> gpu_rows = CollectionToRows(gpu_coll);
        std::string diff;
        if (!CompareRows(gpu_rows, oracle_rows, expect_order_sensitive, diff)) {
            std::cerr << "[FAIL] " << label << " parity mismatch: " << diff << std::endl;
            ++g_failures;
            return false;
        }
        if (row_count_out != nullptr) {
            *row_count_out = gpu_rows.size();
        }
        std::cout << "[PASS] " << label << " rows=" << gpu_rows.size()
                  << " primary=" << stats_out.primary_variant
                  << " kernels=" << stats_out.gpu_kernel_launches
                  << " variants=[" << JoinVariantList(stats_out.executed_variants) << "]"
                  << std::endl;
        return true;
    } catch (const std::exception &ex) {
        if (tx_active) {
            con.context->transaction.Rollback(nullptr);
        }
        std::cerr << "[FAIL] " << label << " exception: " << ex.what() << std::endl;
        ++g_failures;
        return false;
    }
}

// Helper for negative tests where GPU execution is expected to throw a specific exception type.
template <typename ExceptionT>
bool ExpectGpuThrows(duckdb::Connection &con, const std::string &label, const std::string &sql,
                     const std::string &forced_variant, const std::string &expected_substr) {
    con.context->transaction.BeginTransaction();
    bool tx_active = true;
    try {
        duckdb::Parser parser;
        parser.ParseQuery(sql);
        duckdb::Planner planner(*con.context);
        planner.CreatePlan(std::move(parser.statements[0]));
        duckdb::unique_ptr<duckdb::LogicalOperator> plan = std::move(planner.plan);
        duckdb::Optimizer optimizer(*planner.binder, *con.context);
        plan = optimizer.Optimize(std::move(plan));
        plan->ResolveOperatorTypes();

        std::string fail_reason;
        duckdb::shared_ptr<duckdb::tenzza::ExecNode> lowered =
            duckdb::tenzza::LowerLogicalPlanToExecTree(*con.context, *plan, fail_reason);
        if (!lowered) {
            con.context->transaction.Rollback(nullptr);
            tx_active = false;
            std::cerr << "[FAIL] " << label << " failed to lower before throw test: " << fail_reason
                      << std::endl;
            ++g_failures;
            return false;
        }
        duckdb::ColumnDataCollection gpu_coll(*con.context, lowered->output_types);
        duckdb::ThreadContext thread_ctx(*con.context);
        duckdb::ExecutionContext exec_ctx(*con.context, thread_ctx, nullptr);
        duckdb::tenzza::ExecutionStats stats;
        duckdb::tenzza::ExecuteExecTreeOnGpu(exec_ctx, *lowered, forced_variant, 0, gpu_coll,
                                              stats, nullptr);
        con.context->transaction.Commit();
        tx_active = false;
        std::cerr << "[FAIL] " << label << " did NOT throw expected exception!" << std::endl;
        ++g_failures;
        return false;
    } catch (const ExceptionT &ex) {
        if (tx_active) {
            con.context->transaction.Rollback(nullptr);
        }
        const std::string msg(ex.what());
        if (!expected_substr.empty() && msg.find(expected_substr) == std::string::npos) {
            std::cerr << "[FAIL] " << label << " threw expected type but msg='" << msg
                      << "' missing '" << expected_substr << "'" << std::endl;
            ++g_failures;
            return false;
        }
        std::cout << "[PASS] " << label << " threw expected exception: " << msg << std::endl;
        return true;
    } catch (const std::exception &ex) {
        if (tx_active) {
            con.context->transaction.Rollback(nullptr);
        }
        std::cerr << "[FAIL] " << label << " threw unexpected exception type: " << ex.what()
                  << std::endl;
        ++g_failures;
        return false;
    }
}

void RunTpch22Suite() {
    std::vector<std::string> db_candidates;
    if (const char *env_db = std::getenv("TENZZA_TPCH_SF1_DB")) {
        if (*env_db) {
            db_candidates.push_back(env_db);
        }
    }
#ifdef TENZZA_REPO_ROOT
    db_candidates.push_back(std::string(TENZZA_REPO_ROOT) + "/verification/workloads/tpch/tpch-sf1.duckdb");
#endif
    db_candidates.push_back("verification/workloads/tpch/tpch-sf1.duckdb");
    db_candidates.push_back("../../../../../verification/workloads/tpch/tpch-sf1.duckdb");
    std::string db_path;
    for (size_t i = 0; i < db_candidates.size(); ++i) {
        if (FileExists(db_candidates[i])) {
            db_path = db_candidates[i];
            break;
        }
    }
    if (db_path.empty()) {
        std::cout << "[SKIP] TPC-H SF1 database not generated (set TENZZA_TPCH_SF1_DB to enable)"
                  << std::endl;
        return;
    }

    std::vector<std::string> qdir_candidates;
#ifdef TENZZA_REPO_ROOT
    qdir_candidates.push_back(std::string(TENZZA_REPO_ROOT) +
                              "/third_party/duckdb/extension/tpch/dbgen/queries");
#endif
    qdir_candidates.push_back("third_party/duckdb/extension/tpch/dbgen/queries");
    qdir_candidates.push_back("../../../../../third_party/duckdb/extension/tpch/dbgen/queries");
    std::string qdir;
    for (size_t i = 0; i < qdir_candidates.size(); ++i) {
        if (FileExists(qdir_candidates[i] + "/q01.sql")) {
            qdir = qdir_candidates[i];
            break;
        }
    }
    CHECK_TRUE(!qdir.empty(), "Could not locate DuckDB canonical TPC-H queries directory");
    if (qdir.empty()) {
        return;
    }

    duckdb::DBConfig config;
    config.options.maximum_threads = 4;
    config.options.access_mode = duckdb::AccessMode::READ_ONLY;
    duckdb::DuckDB db(db_path, &config);
    duckdb::Connection con(db);

    int passed_count = 0;
    for (int q = 1; q <= 22; ++q) {
        std::ostringstream fname;
        fname << qdir << "/q" << std::setw(2) << std::setfill('0') << q << ".sql";
        const std::string sql = ReadWholeFile(fname.str());
        CHECK_TRUE(!sql.empty(), "Failed to read " + fname.str());
        if (sql.empty()) {
            continue;
        }

        std::ostringstream label;
        label << "TPCH-SF1-Q" << std::setw(2) << std::setfill('0') << q;
        const bool ordered = (q != 6 && q != 14 && q != 17 && q != 19);
        duckdb::tenzza::ExecutionStats stats;
        if (ExecuteGpuAndCompareOracle(con, label.str(), sql, std::string(), stats, ordered)) {
            CHECK_TRUE(stats.executed_on_gpu, label.str() + " executed_on_gpu must be true");
            CHECK_TRUE(stats.gpu_kernel_launches > 0ULL,
                       label.str() + " must launch GPU kernels");
            ++passed_count;
        }
    }
    std::cout << "=== TPC-H SF1 Summary: " << passed_count << "/22 passed ===" << std::endl;
    CHECK_TRUE(passed_count == 22, "All 22 TPC-H SF1 queries must achieve exact Oracle parity");
}

void RunWindowSetOpSingleAndForcedSuite() {
    duckdb::DBConfig config;
    config.options.maximum_threads = 4;
    duckdb::DuckDB db(nullptr, &config);
    duckdb::Connection con(db);

    con.Query("CREATE TABLE wtab(p INT, k INT, v BIGINT, dv DECIMAL(10, 2), s VARCHAR)");
    con.Query(
        "INSERT INTO wtab VALUES "
        "(1, 10, 100, 10.50, 'a'), (1, 10, 200, 20.25, 'b'), (1, 20, NULL, NULL, 'c'), "
        "(1, 30, 300, 30.00, 'd'), (2, 5, 50, 5.50, 'e'), (2, 15, 150, 15.75, 'f'), "
        "(2, 15, 250, 25.00, 'g'), (NULL, 1, 7, 1.25, 'h'), (NULL, 2, 9, 2.75, 'i')");

    con.Query("CREATE TABLE set_a(id INT, tag VARCHAR, amt DECIMAL(10, 2))");
    con.Query(
        "INSERT INTO set_a VALUES "
        "(1, 'x', 1.50), (1, 'x', 1.50), (2, 'y', 2.00), (3, NULL, NULL), (4, 'z', 4.25)");
    con.Query("CREATE TABLE set_b(id INT, tag VARCHAR, amt DECIMAL(10, 2))");
    con.Query(
        "INSERT INTO set_b VALUES "
        "(1, 'x', 1.50), (2, 'y', 2.00), (2, 'y', 2.00), (3, NULL, NULL), (5, 'w', 5.00)");

    con.Query("CREATE TABLE s_lhs(k INT, x INT)");
    con.Query("INSERT INTO s_lhs VALUES (1, 10), (2, 20)");
    con.Query("CREATE TABLE s_rhs(k INT, y INT)");
    con.Query("INSERT INTO s_rhs VALUES (1, 100), (1, 101), (2, 200)");

    con.Query("CREATE TABLE j_small(k INT, sv BIGINT)");
    con.Query("INSERT INTO j_small VALUES (1, 10), (2, 20), (3, 30), (4, 40)");
    con.Query("CREATE TABLE j_big(k INT, bv BIGINT, g INT)");
    con.Query(
        "INSERT INTO j_big SELECT (i % 5) + 1, i * 3, i % 17 FROM range(1, 2000) t(i)");

    // 1. Window functions across FULL_PARTITION / ROWS / RANGE + DECIMAL AVG + LAG/LEAD
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string wsql =
            "SELECT p, k, v, "
            "  ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, v) AS rn, "
            "  RANK() OVER (PARTITION BY p ORDER BY k) AS rnk, "
            "  DENSE_RANK() OVER (PARTITION BY p ORDER BY k) AS drnk, "
            "  LAG(v, 1, -1) OVER (PARTITION BY p ORDER BY k, v) AS prev_v, "
            "  LEAD(v, 1, -2) OVER (PARTITION BY p ORDER BY k, v) AS next_v, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_rows, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_range, "
            "  AVG(dv) OVER (PARTITION BY p) AS part_avg_dv, "
            "  MIN(v) OVER (PARTITION BY p) AS part_min_v, "
            "  MAX(v) OVER (PARTITION BY p) AS part_max_v, "
            "  COUNT(v) OVER (PARTITION BY p) AS part_cnt_v, "
            "  COUNT(*) OVER (PARTITION BY p) AS part_cnt_star "
            "FROM wtab ORDER BY p NULLS LAST, k, v NULLS LAST";
        if (ExecuteGpuAndCompareOracle(con, "WINDOW-ALL", wsql, "window.native_gpu", stats,
                                       true)) {
            CHECK_TRUE(HasExecutedVariant(stats, "window.native_gpu"),
                       "WINDOW-ALL must record window.native_gpu");
        }
    }

    // 1b. Wave 3 F9: Bounded ROWS frames, FIRST_VALUE/LAST_VALUE (numeric + VARCHAR + peer ties),
    //     and Fused QUALIFY Top-K (ROW_NUMBER / RANK / DENSE_RANK <= K, K=0)
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string bounded_sql =
            "SELECT p, k, v, "
            "  SUM(v) OVER (PARTITION BY p ORDER BY k, v ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS s_win, "
            "  COUNT(v) OVER (PARTITION BY p ORDER BY k, v ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING) AS c_prev, "
            "  AVG(v) OVER (PARTITION BY p ORDER BY k, v ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS a_suf, "
            "  MIN(v) OVER (PARTITION BY p ORDER BY k, v ROWS BETWEEN 2 FOLLOWING AND 1 FOLLOWING) AS m_empty, "
            "  FIRST_VALUE(v) OVER (PARTITION BY p ORDER BY k, v ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS fv_b, "
            "  LAST_VALUE(v) OVER (PARTITION BY p ORDER BY k) AS lv_range_ties "
            "FROM wtab ORDER BY p NULLS LAST, k, v NULLS LAST";
        if (ExecuteGpuAndCompareOracle(con, "WINDOW-F9-BOUNDED", bounded_sql,
                                       "window.native_gpu", stats, true)) {
            CHECK_TRUE(HasExecutedVariant(stats, "window.native_gpu"),
                       "WINDOW-F9-BOUNDED must record window.native_gpu");
        }
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string q_rn =
            "SELECT p, k, v FROM wtab QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, v) <= 2 "
            "ORDER BY p NULLS LAST, k, v NULLS LAST";
        ExecuteGpuAndCompareOracle(con, "QUALIFY-RN-LE2", q_rn, std::string(), stats, true);
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string q_rk =
            "SELECT p, k, v, RANK() OVER (PARTITION BY p ORDER BY k) AS rk "
            "FROM wtab QUALIFY RANK() OVER (PARTITION BY p ORDER BY k) <= 2 "
            "ORDER BY p NULLS LAST, k, v NULLS LAST";
        ExecuteGpuAndCompareOracle(con, "QUALIFY-RANK-TIES", q_rk, std::string(), stats, true);
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string q_dr =
            "SELECT p, k, v FROM wtab QUALIFY DENSE_RANK() OVER (PARTITION BY p ORDER BY k DESC NULLS FIRST) <= 1 "
            "ORDER BY p NULLS LAST, k, v NULLS LAST";
        ExecuteGpuAndCompareOracle(con, "QUALIFY-DENSE-RANK", q_dr, std::string(), stats, true);
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string q_zero =
            "SELECT p, k, v FROM wtab QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k) <= 0";
        ExecuteGpuAndCompareOracle(con, "QUALIFY-K-ZERO", q_zero, std::string(), stats, false);
    }

    // 1c. Fail-closed on unsupported window frames: GROUPS and bounded RANGE (n PRECEDING/FOLLOWING).
    {
        duckdb::tenzza::ExecutionStats stats;
        ExecuteGpuAndCompareOracle(
            con, "WINDOW-M4-GROUPS",
            "SELECT p, k, SUM(v) OVER (PARTITION BY p ORDER BY k GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING) "
            "FROM wtab ORDER BY p, k, v",
            std::string(), stats, true);
        ExecuteGpuAndCompareOracle(
            con, "WINDOW-M4-BOUNDED-RANGE",
            "SELECT p, k, SUM(v) OVER (PARTITION BY p ORDER BY k RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING) "
            "FROM wtab ORDER BY p, k, v",
            std::string(), stats, true);
        ExecuteGpuAndCompareOracle(
            con, "WINDOW-DYNAMIC-RANGE-GPU",
            "SELECT p, k, SUM(v) OVER (PARTITION BY p ORDER BY k RANGE BETWEEN k PRECEDING AND CURRENT ROW) "
            "FROM wtab ORDER BY p, k, v",
            std::string(), stats, true);
        {
            con.context->transaction.BeginTransaction();
            duckdb::Parser parser;
            parser.ParseQuery(
                "SELECT SUM(v) OVER (PARTITION BY p ORDER BY k ROWS BETWEEN k PRECEDING AND CURRENT ROW) FROM wtab");
            duckdb::Planner planner(*con.context);
            planner.CreatePlan(std::move(parser.statements[0]));
            duckdb::Optimizer optimizer(*planner.binder, *con.context);
            duckdb::unique_ptr<duckdb::LogicalOperator> plan =
                optimizer.Optimize(std::move(planner.plan));
            plan->ResolveOperatorTypes();
            std::string reason;
            const bool ok =
                duckdb::tenzza::CanLowerLogicalPlanToExec(*con.context, *plan, reason);
            con.context->transaction.Rollback(nullptr);
            CHECK_TRUE(!ok, "WINDOW-DYNAMIC-ROWS-FAIL-CLOSED must fail closed in CanLowerLogicalPlanToExec");
            std::cout << "[PASS] WINDOW-DYNAMIC-ROWS-FAIL-CLOSED: " << reason << std::endl;
        }
    }

    // 1d. Wave 3 F5 SIP, F6 Star-Join Probe->Agg (2-way + 3-way + empty build), and F13
    //     (Scalar Subquery 0/1/>1 rows + 2-Stage GPU Agg)
    con.Query("CREATE TABLE j_dim2(g INT, dlabel VARCHAR, mult BIGINT)");
    con.Query("INSERT INTO j_dim2 VALUES (0, 'z', 2), (1, 'a', 3), (2, 'b', 5), (3, 'c', 7)");
    con.Query("CREATE TABLE j_empty(k INT, ev BIGINT)");
    con.Query("CREATE TABLE sq_empty(x BIGINT)");
    con.Query("CREATE TABLE sq_one(x BIGINT)");
    con.Query("INSERT INTO sq_one VALUES (25)");
    con.Query("CREATE TABLE sq_two(x BIGINT)");
    con.Query("INSERT INTO sq_two VALUES (10), (20)");
    {
        duckdb::tenzza::ExecutionStats stats;
        ExecuteGpuAndCompareOracle(
            con, "F6-STAR-3WAY-GROUPED",
            "SELECT d2.dlabel, COUNT(*), SUM(b.bv * d2.mult), AVG(b.bv), MIN(s.sv), MAX(s.sv) "
            "FROM j_big b JOIN j_small s ON b.k = s.k JOIN j_dim2 d2 ON b.g = d2.g "
            "GROUP BY d2.dlabel ORDER BY d2.dlabel",
            std::string(), stats, true);
        ExecuteGpuAndCompareOracle(
            con, "F6-STAR-EMPTY-UNGROUPED",
            "SELECT COUNT(*), SUM(b.bv), AVG(b.bv), MIN(b.bv), MAX(b.bv) "
            "FROM j_big b JOIN j_empty e ON b.k = e.k",
            std::string(), stats, true);
        ExecuteGpuAndCompareOracle(
            con, "F6-STAR-EMPTY-GROUPED",
            "SELECT b.g, COUNT(*), SUM(b.bv) FROM j_big b JOIN j_empty e ON b.k = e.k GROUP BY b.g",
            std::string(), stats, false);
        ExecuteGpuAndCompareOracle(
            con, "F13-SCALAR-SUBQ-0ROW",
            "SELECT k, sv, (SELECT x FROM sq_empty) AS sx FROM j_small ORDER BY k",
            std::string(), stats, true);
        ExecuteGpuAndCompareOracle(
            con, "F13-SCALAR-SUBQ-1ROW-WHERE",
            "SELECT k, sv FROM j_small WHERE sv >= (SELECT x FROM sq_one) ORDER BY k",
            std::string(), stats, true);
        ExecuteGpuAndCompareOracle(
            con, "F13-TWO-STAGE-AGG",
            "SELECT k, SUM(sub_sum), COUNT(*) FROM "
            "  (SELECT k, g, SUM(bv) AS sub_sum FROM j_big GROUP BY k, g) t "
            "GROUP BY k ORDER BY k",
            std::string(), stats, true);
    }
    ExpectGpuThrows<duckdb::InvalidInputException>(
        con, "F13-SCALAR-SUBQ-MULTIROW",
        "SELECT k, (SELECT x FROM sq_two) FROM j_small",
        std::string(), "More than one row returned by a subquery used as an expression");

    // 2. All 6 Set Operations (UNION / INTERSECT / EXCEPT with & without ALL)
    const char *setop_names[6] = {
        "UNION", "UNION ALL", "INTERSECT", "INTERSECT ALL", "EXCEPT", "EXCEPT ALL"};
    for (int i = 0; i < 6; ++i) {
        const std::string sql = std::string("SELECT id, tag, amt FROM set_a ") + setop_names[i] +
                                " SELECT id, tag, amt FROM set_b";
        duckdb::tenzza::ExecutionStats stats;
        const std::string label = std::string("SETOP-") + setop_names[i];
        if (ExecuteGpuAndCompareOracle(con, label, sql, "setop.native_gpu", stats, false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "setop.native_gpu"),
                       label + " must record setop.native_gpu");
        }
    }

    // 3. SINGLE join multi-match -> duckdb::InvalidInputException
    ExpectGpuThrows<duckdb::InvalidInputException>(
        con, "SINGLE-MULTI-MATCH",
        "SELECT s_lhs.k, (SELECT s_rhs.y FROM s_rhs WHERE s_rhs.k = s_lhs.k) FROM s_lhs",
        std::string(), "More than one row returned by a subquery used as an expression");

    // 4. Non-binary VARCHAR collation fail-closed
    con.Query("CREATE TABLE wtab_nc(p INT, s_nc VARCHAR COLLATE NOCASE)");
    con.Query("INSERT INTO wtab_nc VALUES (1, 'Alpha'), (2, 'Beta')");
    {
        con.context->transaction.BeginTransaction();
        duckdb::Parser parser;
        parser.ParseQuery("SELECT p FROM wtab_nc WHERE s_nc = 'alpha'");
        duckdb::Planner planner(*con.context);
        planner.CreatePlan(std::move(parser.statements[0]));
        duckdb::Optimizer optimizer(*planner.binder, *con.context);
        duckdb::unique_ptr<duckdb::LogicalOperator> plan =
            optimizer.Optimize(std::move(planner.plan));
        plan->ResolveOperatorTypes();
        std::string reason;
        const bool ok =
            duckdb::tenzza::CanLowerLogicalPlanToExec(*con.context, *plan, reason);
        con.context->transaction.Rollback(nullptr);
        CHECK_TRUE(!ok && reason.find("NON_BINARY_COLLATION") != std::string::npos,
                   "Non-binary collation must fail closed with NON_BINARY_COLLATION, got: " +
                       reason);
        if (!ok && reason.find("NON_BINARY_COLLATION") != std::string::npos) {
            std::cout << "[PASS] NON-BINARY-COLLATION-FAIL-CLOSED: " << reason << std::endl;
        }
    }

    // 4b. Native Arrow-style nested types (LIST, MAP, STRUCT, fixed-size ARRAY) including
    // FLOAT and DOUBLE elements (preserving exact IEEE-754 -0.0, +0.0, NaN, and NULL bit
    // patterns) execute natively on GPU with exact Oracle parity, while nested non-binary
    // VARCHAR collation remains fail-closed during planning.
    CHECK_TRUE(
        !con.Query(
            "CREATE TABLE wtab_mixed(id INT, label VARCHAR, meta MAP(VARCHAR, VARCHAR), tags VARCHAR[])")
             ->HasError(),
        "CREATE TABLE wtab_mixed failed");
    CHECK_TRUE(
        !con.Query("INSERT INTO wtab_mixed VALUES (1, 'a', MAP {'k': 'v'}, ['x', 'y'])")
             ->HasError(),
        "INSERT INTO wtab_mixed failed");
    CHECK_TRUE(
        !con.Query(
            "CREATE TABLE wtab_nonrev(id INT, label VARCHAR, dlist DOUBLE[], "
            "dmap MAP(VARCHAR, DOUBLE), fstruct STRUCT(f FLOAT), fvec DOUBLE[2])")
             ->HasError(),
        "CREATE TABLE wtab_nonrev failed");
    CHECK_TRUE(
        !con.Query(
            "INSERT INTO wtab_nonrev VALUES "
            "(1, 'a', [1.5, 2.5], MAP {'k': 3.5}, {'f': CAST(1.25 AS FLOAT)}, [1.0, 2.0]), "
            "(2, 'b', [CAST(-0.0 AS DOUBLE), CAST(0.0 AS DOUBLE), CAST('nan' AS DOUBLE), NULL], "
            "MAP {'negz': CAST(-0.0 AS DOUBLE), 'nan': CAST('nan' AS DOUBLE), 'nil': NULL}, "
            "{'f': CAST(-0.0 AS FLOAT)}, [CAST(-0.0 AS DOUBLE), CAST('nan' AS DOUBLE)]), "
            "(3, 'c', NULL, NULL, {'f': CAST('nan' AS FLOAT)}, NULL), "
            "(4, 'd', [], MAP {}, NULL, [3.25, -4.5])")
             ->HasError(),
        "INSERT INTO wtab_nonrev failed");
    {
        struct TypeGuardCase {
            const char *label;
            const char *sql;
            bool expect_ok;
            bool verify_gpu_parity;
            bool require_non_empty;
        };
        const TypeGuardCase cases[] = {
            // Reversible nested probes: lower cleanly and match DuckDB Oracle on GPU.
            // Note: bare DuckDB(nullptr) has no loaded extension catalog functions, so query
            // built-in DuckDB catalog functions via `list_%` (guaranteed non-empty).
            {"TABLE-FN-MAP-REVERSIBLE-OK",
             "SELECT function_name FROM duckdb_functions() WHERE function_name LIKE 'list_%' GROUP BY 1",
             true, true, true},
            {"WIDE-TABLE-MAP-PROJ-REVERSIBLE-OK",
             "SELECT id, meta FROM wtab_mixed",
             true, true, true},
            {"WIDE-TABLE-MAP-FILTER-REVERSIBLE-OK",
             "SELECT id FROM wtab_mixed WHERE meta IS NOT NULL",
             true, true, true},
            {"WIDE-TABLE-LIST-PROJ-REVERSIBLE-OK",
             "SELECT id, tags FROM wtab_mixed",
             true, true, true},
            {"INTERMEDIATE-LIST-EXPR-REVERSIBLE-OK",
             "SELECT id, list_extract(list_value(id, id + 1), 1) FROM wtab_mixed",
             true, true, true},
            // Supported wide-table projections & SQLNULL.
            {"WIDE-TABLE-SUPPORTED-PROJ-OK",
             "SELECT id, label FROM wtab_mixed",
             true, true, true},
            {"WIDE-TABLE-NONREV-UNREFERENCED-PROJ-OK",
             "SELECT id, label FROM wtab_nonrev",
             true, true, true},
            {"WIDE-TABLE-SQLNULL-OK",
             "SELECT id, NULL FROM wtab_mixed",
             true, true, true},
            // Native Arrow-style GPU execution for FLOAT/DOUBLE nested types (-0.0, +0.0, NaN, NULL).
            {"NATIVE-LIST-DOUBLE-OK",
             "SELECT id, dlist FROM wtab_nonrev",
             true, true, true},
            {"NATIVE-MAP-DOUBLE-OK",
             "SELECT id, dmap FROM wtab_nonrev",
             true, true, true},
            {"NATIVE-STRUCT-FLOAT-OK",
             "SELECT id, fstruct FROM wtab_nonrev",
             true, true, true},
            {"NATIVE-FIXED-VECTOR-DOUBLE-OK",
             "SELECT id, fvec FROM wtab_nonrev",
             true, true, true},
            {"NATIVE-INTERMEDIATE-LIST-DOUBLE-OK",
             "SELECT id, list_extract(list_value(CAST(id AS DOUBLE), CAST(id + 1 AS DOUBLE)), 1) "
             "FROM wtab_nonrev",
             true, true, true},
            {"NATIVE-NESTED-FILTER-ORDER-OK",
             "SELECT id, dlist, fstruct FROM wtab_nonrev WHERE dlist IS NOT NULL ORDER BY id DESC",
             true, true, true},
            {"NATIVE-NESTED-GROUP-BY-OK",
             "SELECT fstruct, COUNT(*) FROM wtab_nonrev GROUP BY fstruct",
             true, true, true},
            // Nested non-binary collation remains strictly fail-closed.
            {"NONREV-NESTED-COLLATION-FAIL-CLOSED",
             "SELECT id, list_value(label COLLATE NOCASE) FROM wtab_mixed",
             false, false, false},
        };
        const size_t ncases = sizeof(cases) / sizeof(cases[0]);
        for (size_t i = 0; i < ncases; ++i) {
            con.context->transaction.BeginTransaction();
            duckdb::Parser parser;
            parser.ParseQuery(cases[i].sql);
            duckdb::Planner planner(*con.context);
            planner.CreatePlan(std::move(parser.statements[0]));
            duckdb::Optimizer optimizer(*planner.binder, *con.context);
            duckdb::unique_ptr<duckdb::LogicalOperator> plan =
                optimizer.Optimize(std::move(planner.plan));
            plan->ResolveOperatorTypes();
            std::string reason;
            const bool ok =
                duckdb::tenzza::CanLowerLogicalPlanToExec(*con.context, *plan, reason);
            con.context->transaction.Rollback(nullptr);
            CHECK_TRUE(ok == cases[i].expect_ok,
                       std::string(cases[i].label) + " expected CanLower=" +
                           (cases[i].expect_ok ? "true" : "false") + ", got " +
                           (ok ? "true" : "false") + " (" + reason + ")");
            if (ok == cases[i].expect_ok) {
                if (cases[i].expect_ok && cases[i].verify_gpu_parity) {
                    duckdb::tenzza::ExecutionStats stats;
                    size_t row_count = 0u;
                    if (ExecuteGpuAndCompareOracle(con, cases[i].label, cases[i].sql,
                                                   std::string(), stats, false, &row_count)) {
                        if (cases[i].require_non_empty) {
                            CHECK_TRUE(row_count > 0u,
                                       std::string(cases[i].label) +
                                           " expected non-empty result rows");
                        }
                    }
                } else {
                    std::cout << "[PASS] " << cases[i].label
                              << (reason.empty() ? std::string() : (" (" + reason + ")"))
                              << std::endl;
                }
            }
        }
    }

    // 5. Honest Forced-Variant Tests (A2, A5, J1, J3, J4, SortV2)
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string sql = "SELECT g, COUNT(*), SUM(bv) FROM j_big GROUP BY g";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-AGG-A2", sql, "agg.a2_smem_spill", stats,
                                       false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "agg.a2_smem_spill"),
                       "FORCE-AGG-A2 must execute agg.a2_smem_spill");
        }
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string sql = "SELECT g, COUNT(*), SUM(bv) FROM j_big GROUP BY g";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-AGG-A5", sql, "agg.a5_radix_partitioned", stats,
                                       false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "agg.a5_radix_partitioned"),
                       "FORCE-AGG-A5 must execute agg.a5_radix_partitioned");
        }
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string sql =
            "SELECT j_big.k, j_big.bv, j_small.sv FROM j_big JOIN j_small ON j_big.k = j_small.k";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-JOIN-J1", sql, "join.j1_smem_broadcast", stats,
                                       false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "join.j1_smem_broadcast"),
                       "FORCE-JOIN-J1 must execute join.j1_smem_broadcast");
        }
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string sql =
            "SELECT j_big.k, j_big.bv, j_small.sv FROM j_big JOIN j_small ON j_big.k = j_small.k";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-JOIN-J3", sql, "join.j3_radix_partitioned",
                                       stats, false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "join.j3_radix_partitioned"),
                       "FORCE-JOIN-J3 must execute join.j3_radix_partitioned");
        }
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string sql =
            "SELECT j_big.k, j_big.bv, j_small.sv FROM j_big JOIN j_small ON j_big.k = j_small.k";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-JOIN-J4", sql, "join.j4_semi_bloom", stats,
                                       false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "join.j4_semi_bloom"),
                       "FORCE-JOIN-J4 must execute join.j4_semi_bloom");
        }
    }
    {
        duckdb::tenzza::ExecutionStats stats;
        const std::string sql = "SELECT k, bv, g FROM j_big ORDER BY g DESC, bv ASC";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-SORT-V2", sql, "sort.v2_multi_key_gpu", stats,
                                       true)) {
            CHECK_TRUE(HasExecutedVariant(stats, "sort.v2_multi_key_gpu"),
                       "FORCE-SORT-V2 must execute sort.v2_multi_key_gpu");
        }
    }

    // 6. Ineligible Forced Variant -> NotImplementedException
    ExpectGpuThrows<duckdb::NotImplementedException>(
        con, "INELIGIBLE-FORCED-A0-ON-GROUPED",
        "SELECT g, COUNT(*) FROM j_big GROUP BY g", "agg.a0_tree_rle",
        "INELIGIBLE_FORCED_VARIANT");
    ExpectGpuThrows<duckdb::NotImplementedException>(
        con, "INELIGIBLE-FORCED-JOIN-ON-SCAN",
        "SELECT k, sv FROM j_small", "join.j1_smem_broadcast",
        "INELIGIBLE_FORCED_VARIANT");
    ExpectGpuThrows<duckdb::NotImplementedException>(
        con, "INELIGIBLE-FORCED-UNKNOWN",
        "SELECT k, sv FROM j_small", "unknown.nonexistent_variant",
        "INELIGIBLE_FORCED_VARIANT");

    // 7. Built-in GPU EXPLAIN ANALYZE Profiler Verification (JSON + Hierarchical Text + Off Zero-Cost)
    {
        const duckdb::tenzza::PrimitivesApiTable &papi = duckdb::tenzza::GetPrimitivesApi();
        CHECK_TRUE(papi.HasProfilerApi(),
                   "GpuProfiler C ABI symbols must be loaded in libtenzza_engine.so");
        if (papi.HasProfilerApi()) {
            const int32_t prev_en = papi.profiler_is_enabled();
            CHECK_TRUE(papi.profiler_set_enabled(1) == TENZZA_OK,
                       "tenzza_profiler_set_enabled(1) failed");
            CHECK_TRUE(papi.profiler_is_enabled() == 1,
                       "tenzza_profiler_is_enabled() expected 1 after enabling");

            duckdb::tenzza::ExecutionStats prof_stats;
            const std::string prof_sql =
                "SELECT g, COUNT(*), SUM(bv) FROM j_big WHERE bv > 10 GROUP BY g ORDER BY g DESC";
            if (ExecuteGpuAndCompareOracle(con, "EXPLAIN-ANALYZE-GPU-PROFILE", prof_sql,
                                           std::string(), prof_stats, true)) {
                const std::string &pj = prof_stats.profile_json;
                const std::string &pt = prof_stats.profile_text;
                CHECK_TRUE(!pj.empty(), "EXPLAIN-ANALYZE profile_json must be non-empty");
                CHECK_TRUE(!pt.empty(), "EXPLAIN-ANALYZE profile_text must be non-empty");
                CHECK_TRUE(!prof_stats.profile_compact_tree.empty(),
                           "EXPLAIN-ANALYZE profile_compact_tree must be non-empty");
                const char *required_keys[] = {
                    "\"schema_version\":1", "\"total_ms\":", "\"peak_scratch_bytes\":",
                    "\"spill_bytes\":", "\"nodes\":[", "\"node_id\":", "\"parent_node_id\":",
                    "\"op_name\":", "\"gpu_kernel_ms\":", "\"h2d_ms\":", "\"d2h_ms\":",
                    "\"alloc_ms\":", "\"sync_wait_ms\":", "\"host_ms\":", "\"rows_in\":",
                    "\"rows_out\":", "\"est_ndv\":", "\"actual_ndv\":", "\"rg_pruned\":",
                    "\"rg_total\":", "\"chosen_variant\":", "\"fallback_or_miss_reason\":"};
                for (size_t k = 0; k < sizeof(required_keys) / sizeof(required_keys[0]); ++k) {
                    CHECK_TRUE(pj.find(required_keys[k]) != std::string::npos,
                               std::string("EXPLAIN-ANALYZE profile_json missing key: ") +
                                   required_keys[k]);
                }
                CHECK_TRUE(pt.find("AGGREGATE") != std::string::npos &&
                               pt.find("ORDER_BY") != std::string::npos,
                           "EXPLAIN-ANALYZE profile_text missing operator tree nodes");
            }

            CHECK_TRUE(papi.profiler_set_enabled(prev_en) == TENZZA_OK,
                       "tenzza_profiler_set_enabled(restore) failed");
            if (prev_en == 0) {
                CHECK_TRUE(papi.profiler_is_enabled() == 0,
                           "tenzza_profiler_is_enabled() expected 0 after restore");
                duckdb::tenzza::ExecutionStats off_stats;
                if (ExecuteGpuAndCompareOracle(con, "EXPLAIN-ANALYZE-OFF-ZERO-OVERHEAD",
                                               "SELECT k, sv FROM j_small", std::string(),
                                               off_stats, false)) {
                    CHECK_TRUE(off_stats.profile_json.empty(),
                               "profile_json must remain empty when profiler is disabled");
                }
            }
        }
    }
}

void VerifyEngineProcessMaps() {
#ifdef __linux__
    const std::string maps = ReadWholeFile("/proc/self/maps");
    CHECK_TRUE(!maps.empty(), "Failed to read /proc/self/maps");
    const bool has_engine = (maps.find("libtenzza_engine.so") != std::string::npos);
    CHECK_TRUE(has_engine, "libtenzza_engine.so MUST be loaded in /proc/self/maps");
    if (has_engine) {
        std::cout << "[PASS] NATIVE ENGINE /proc/self/maps PROOF: "
                  << "libtenzza_engine.so=PRESENT" << std::endl;
    }
#endif
}


void RunZt09OwnerTagAqeAndExprPlanUnitTests() {
    using namespace duckdb::tenzza;

    // 1. All 6 Law-4 OwnerComponent layers & OwnerTag(...) formatting.
    CHECK_TRUE(std::string(OwnerTag(OwnerComponent::PlanAdmit)) == "[OWNER:PLAN_ADMIT]", "OwnerTag PlanAdmit");
    CHECK_TRUE(std::string(OwnerTag(OwnerComponent::OptimizerRoute)) == "[OWNER:OPTIMIZER_ROUTE]", "OwnerTag OptimizerRoute");
    CHECK_TRUE(std::string(OwnerTag(OwnerComponent::PlannerLower)) == "[OWNER:PLANNER_LOWER]", "OwnerTag PlannerLower");
    CHECK_TRUE(std::string(OwnerTag(OwnerComponent::AqeRuntime)) == "[OWNER:AQE_RUNTIME]", "OwnerTag AqeRuntime");
    CHECK_TRUE(std::string(OwnerTag(OwnerComponent::ExecutorExec)) == "[OWNER:EXECUTOR_EXEC]", "OwnerTag ExecutorExec");
    CHECK_TRUE(std::string(OwnerTag(OwnerComponent::EngineKernel)) == "[OWNER:ENGINE_KERNEL]", "OwnerTag EngineKernel");
    CHECK_TRUE(std::string(ToString(OwnerComponent::AqeRuntime)) == "[OWNER:AQE_RUNTIME]", "ToString(OwnerComponent)");

    // 2. AqeRuntimeDriver fail-closed behavior at exhausted headroom (live_hr == 0ULL & 1ULL).
    const auto small_distinct = AqeRuntimeDriver::SelectAqeDistinctPartitions(
        16ULL << 20, 768ULL << 20, 96ULL << 20, true, false, false);
    CHECK_TRUE(small_distinct.should_partition && small_distinct.num_partitions == 32u,
               "Distinct partition size respects measured room below the nominal slice floor");
    const auto unknown_distinct = AqeRuntimeDriver::SelectAqeDistinctPartitions(
        16ULL << 20, 768ULL << 20, std::numeric_limits<uint64_t>::max(), false, false, false);
    CHECK_TRUE(!unknown_distinct.should_partition, "Unknown headroom does not imply memory exhaustion");
    const uint64_t exhausted_hrs[2] = {0ULL, 1ULL};
    for (size_t i = 0u; i < 2u; ++i) {
        const uint64_t hr = exhausted_hrs[i];
        const AqeAggModeDecision agg_d =
            AqeRuntimeDriver::SelectAqeAggMode(100000ULL, 32ULL, hr, true, 3200000ULL);
        CHECK_TRUE(agg_d.use_radix_partition && agg_d.use_hash_partition_slices &&
                       agg_d.num_partitions == 64u,
                   "SelectAqeAggMode fail-closed partitioning at exhausted headroom");

        const AqeDistinctPartitionDecision dist_d =
            AqeRuntimeDriver::SelectAqeDistinctPartitions(100000ULL, 16ULL << 20, hr, true, false, false);
        CHECK_TRUE(dist_d.should_partition && dist_d.num_partitions >= 4u && dist_d.num_partitions <= 32u &&
                       dist_d.chunk_cap_rows == 524288ULL && dist_d.merge_cap_bytes == (48ULL << 20),
                   "SelectAqeDistinctPartitions fail-closed partitioning at exhausted headroom");

        const AqeMadModeDecision mad_d =
            AqeRuntimeDriver::SelectAqeMadMode(100000ULL, 16ULL << 20, hr, 1u, false, false);
        CHECK_TRUE(mad_d.use_weighted_chunked_mad,
                   "SelectAqeMadMode switches to WeightedChunkedMad at exhausted headroom");

        const AqePartitionModeDecision win_d =
            AqeRuntimeDriver::SelectAqeWindowMode(100000ULL, 16ULL << 20, hr, 1ULL << 20, false, false, false);
        CHECK_TRUE(win_d.use_partitioned && win_d.num_partitions == 64u,
                   "SelectAqeWindowMode zero-underflow partitioning at exhausted headroom");

        const AqePartitionModeDecision set_d =
            AqeRuntimeDriver::SelectAqeSetOpMode(100000ULL, 16ULL << 20, hr);
        CHECK_TRUE(set_d.use_partitioned && set_d.num_partitions >= 4u && set_d.num_partitions <= 32u,
                   "SelectAqeSetOpMode fail-closed partitioning at exhausted headroom");

        const AqePartitionModeDecision sort_d =
            AqeRuntimeDriver::SelectAqeSortTopKMode(100000ULL, 64ULL, 16ULL << 20, hr, true, true);
        CHECK_TRUE(sort_d.use_partitioned && sort_d.num_partitions >= 4u &&
                       sort_d.num_partitions <= 32u && sort_d.chunk_rows > 0ULL,
                   "SelectAqeSortTopKMode fail-closed streaming TopK at exhausted headroom");
    }

    // 3. AqeRuntimeDriver unauthorized transition fail-closed + [OWNER:AQE_RUNTIME] trigger attribution.
    {
        AqeRuntimeDriver drv(nullptr, nullptr, ExecutionTier::Tier1Base);
        PipelineBreaker br;
        br.breaker_id = 1u;
        br.producer_stage_id = 2u;
        br.kind = PipelineBreakerKind::HashJoinBuild;
        AqeFallbackPolicy pol;
        pol.allow_side_swap = false;
        pol.allowed_join_strategies.push_back(JoinStrategy::HashJoinMaterialized);
        AqeBreakerObservation obs;
        obs.base.actual_rows = 50000ULL;
        obs.current_join_strategy = JoinStrategy::HashJoinMaterialized;
        obs.has_proposed_join_strategy = true;
        obs.proposed_join_strategy = JoinStrategy::HashJoinZeroMatStar;
        obs.strict_invariant_check = false;
        AqeReplanOutcome out;
        CHECK_TRUE(!drv.EvaluateBreakerReplan(br, pol, obs, out) && out.authorization_rejected &&
                       !out.triggers.empty() &&
                       out.triggers[0].reason.find("[OWNER:AQE_RUNTIME]") == 0u,
                   "AqeRuntimeDriver rejects unauthorized Tier-2 transition with [OWNER:AQE_RUNTIME]");

        obs.strict_invariant_check = true;
        bool threw_strict = false;
        try {
            (void)drv.EvaluateBreakerReplan(br, pol, obs, out);
        } catch (const duckdb::InternalException &) {
            threw_strict = true;
        }
        CHECK_TRUE(threw_strict, "AqeRuntimeDriver strict_invariant_check throws InternalException");

        // Under Tier1Base, misconfigured allow_runtime_sip=true must NOT inject unauthorized SIP-enable
        // or block co-occurring valid join_side_swap; with allow_side_swap=false, 0 triggers are emitted.
        {
            AqeRuntimeDriver t1_drv(nullptr, nullptr, ExecutionTier::Tier1Base);
            AqeFallbackPolicy t1_pol;
            t1_pol.allow_side_swap = true;
            t1_pol.allow_runtime_sip = true;
            t1_pol.allow_hash_partition_fallback = false;
            t1_pol.allow_morsel_chunking = false;
            AqeBreakerObservation t1_obs;
            t1_obs.base.actual_rows = 100000ULL;
            t1_obs.current_join_strategy = JoinStrategy::HashJoinMaterialized;
            t1_obs.current_use_sip_bloom = false;
            t1_obs.current_swap_join_sides = false;
            t1_obs.measured_bloom_pass_ratio = 0.2;
            AqeReplanOutcome t1_out;
            CHECK_TRUE(t1_drv.EvaluateBreakerReplan(br, t1_pol, t1_obs, t1_out) &&
                           !t1_out.authorization_rejected && !t1_out.toggle_runtime_sip &&
                           !t1_out.target_use_sip_bloom && t1_out.decision.swap_join_build_side &&
                           t1_out.triggers.size() == 1u &&
                           t1_out.triggers[0].trigger_kind == "join_side_swap" &&
                           t1_out.triggers[0].from_strategy == "HashJoinMaterialized:rhs_build" &&
                           t1_out.triggers[0].to_strategy == "HashJoinMaterialized:lhs_build",
                       "Tier1Base Step-2 skips SIP-enable and preserves valid join_side_swap");

            AqeRuntimeDriver t1_noswap_drv(nullptr, nullptr, ExecutionTier::Tier1Base);
            t1_pol.allow_side_swap = false;
            AqeReplanOutcome t1_noswap_out;
            CHECK_TRUE(!t1_noswap_drv.EvaluateBreakerReplan(br, t1_pol, t1_obs, t1_noswap_out) &&
                           !t1_noswap_out.toggle_runtime_sip && t1_noswap_out.triggers.empty() &&
                           t1_noswap_drv.RecordedTriggers().empty(),
                       "Tier1Base Step-2 without side swap leaks 0 triggers when SIP-enable is gated");
        }

        // Step-1 SIP-only authorized toggle emits directional sip_disabled->sip_enabled labels.
        {
            AqeRuntimeDriver sip_drv(nullptr, nullptr, ExecutionTier::Tier2Spec);
            AqeFallbackPolicy sip_pol;
            sip_pol.allow_runtime_sip = true;
            AqeBreakerObservation sip_obs;
            sip_obs.base.actual_rows = 4096ULL;
            sip_obs.current_join_strategy = JoinStrategy::HashJoinMaterialized;
            sip_obs.current_use_sip_bloom = false;
            sip_obs.propose_runtime_sip_toggle = true;
            AqeReplanOutcome sip_out;
            CHECK_TRUE(sip_drv.EvaluateBreakerReplan(br, sip_pol, sip_obs, sip_out) &&
                           sip_out.toggle_runtime_sip && sip_out.target_use_sip_bloom &&
                           sip_out.triggers.size() == 1u &&
                           sip_out.triggers[0].from_strategy == "sip_disabled" &&
                           sip_out.triggers[0].to_strategy == "sip_enabled",
                       "Step-1 SIP-only toggle emits directional sip_disabled->sip_enabled");
        }

        // Authorized Step-2 join_side_swap emits directional from_strategy != to_strategy.
        {
            AqeRuntimeDriver step2_ok_drv(nullptr, nullptr, ExecutionTier::Tier2Spec);
            AqeFallbackPolicy ok_pol;
            ok_pol.allow_side_swap = true;
            ok_pol.allow_runtime_sip = false;
            ok_pol.allow_hash_partition_fallback = false;
            ok_pol.allow_morsel_chunking = false;
            AqeBreakerObservation ok_obs;
            ok_obs.base.actual_rows = 100000ULL;
            ok_obs.current_join_strategy = JoinStrategy::HashJoinMaterialized;
            ok_obs.current_swap_join_sides = false;
            AqeReplanOutcome ok_out;
            CHECK_TRUE(step2_ok_drv.EvaluateBreakerReplan(br, ok_pol, ok_obs, ok_out) &&
                           !ok_out.authorization_rejected && ok_out.decision.swap_join_build_side &&
                           ok_out.triggers.size() == 1u &&
                           step2_ok_drv.RecordedTriggers().size() == 1u &&
                           ok_out.triggers[0].trigger_kind == "join_side_swap" &&
                           ok_out.triggers[0].from_strategy == "HashJoinMaterialized:rhs_build" &&
                           ok_out.triggers[0].to_strategy == "HashJoinMaterialized:lhs_build" &&
                           ok_out.triggers[0].from_strategy != ok_out.triggers[0].to_strategy,
                       "Authorized Step-2 join_side_swap emits directional rhs_build->lhs_build trigger");
        }

        // PlanJsonSerializer::OverlayExecAttribution + SSOT PlanAttributionMeta checks.
        {
            auto join = duckdb::make_shared_ptr<ExecNode>();
            join->kind = ExecNodeKind::COMPARISON_JOIN;
            join->original_type = duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
            join->phys_plan.cost_selected = true;
            join->phys_plan.join_dispatch = JoinDispatchKind::StandardHashJoin;
            join->phys_plan.aot_gate_class = AotGateClass::None;
            join->phys_plan.data_feature_trust = DataFeatureTrust::UnverifiedEstimate;
            join->phys_plan.owner_component = OwnerComponent::OptimizerRoute;

            auto agg = duckdb::make_shared_ptr<ExecNode>();
            agg->kind = ExecNodeKind::AGGREGATE;
            agg->original_type = duckdb::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
            agg->phys_plan.cost_selected = true;
            agg->phys_plan.agg_dispatch = AggDispatchKind::FusedExprAgg;
            agg->phys_plan.aot_gate_class = AotGateClass::DataFeatureDependent;
            agg->phys_plan.data_feature_trust = DataFeatureTrust::HardDomainBound;
            agg->phys_plan.owner_component = OwnerComponent::OptimizerRoute;
            agg->children.push_back(join);

            auto proj = duckdb::make_shared_ptr<ExecNode>();
            proj->kind = ExecNodeKind::PROJECTION;
            proj->original_type = duckdb::LogicalOperatorType::LOGICAL_PROJECTION;
            proj->phys_plan.cost_selected = true;
            proj->children.push_back(agg);

            // Seeded primary AGGREGATE must not be overwritten by descendant COMPARISON_JOIN,
            // and AugmentProfileJsonWithAttribution must emit both "dispatch" and "agg_dispatch".
            PlanAttributionMeta meta;
            MergePlanAttributionFromNode(meta, *SelectPrimaryExecNodeInTree(*proj));
            MergePlanAttributionFromNode(meta, *join);
            const std::string pjson = AugmentProfileJsonWithAttribution("{\"nodes\":[]}", meta);
            CHECK_TRUE(pjson.find("\"dispatch\":\"FusedExprAgg\"") != std::string::npos &&
                           pjson.find("\"agg_dispatch\":\"FusedExprAgg\"") != std::string::npos &&
                           pjson.find("\"aot_gate_class\":\"DataFeatureDependent\"") != std::string::npos &&
                           pjson.find("\"data_feature_trust\":\"HardDomainBound\"") != std::string::npos,
                       "MergePlanAttributionFromNode keeps primary AGGREGATE over descendant JOIN & emits agg_dispatch");

            const std::string raw =
                "{\"op\":\"PROJECTION\",\"params\":{\"lit\":\"{\\\"aot_gate_class\\\":\\\"None\\\"}\"},"
                "\"aot_gate_class\":\"None\",\"data_feature_trust\":\"UnverifiedEstimate\","
                "\"owner_component\":\"[OWNER:PLAN_ADMIT]\",\"dispatch\":\"Standard\","
                "\"children\":[{\"op\":\"HASH_GROUP_BY\",\"params\":{\"groups\":[]},"
                "\"aot_gate_class\":\"None\",\"data_feature_trust\":\"UnverifiedEstimate\","
                "\"owner_component\":\"[OWNER:PLAN_ADMIT]\",\"dispatch\":\"StandardAgg\",\"children\":[]}]}";
            const std::string out_json = PlanJsonSerializer::OverlayExecAttribution(raw, *proj);
            CHECK_TRUE(out_json.find("\"lit\":\"{\\\"aot_gate_class\\\":\\\"None\\\"}\"") != std::string::npos &&
                           out_json.find("\"agg_dispatch\":\"FusedExprAgg\"") != std::string::npos &&
                           out_json.find("\"aot_gate_class\":\"DataFeatureDependent\"") != std::string::npos &&
                           out_json.find("\"data_feature_trust\":\"HardDomainBound\"") != std::string::npos &&
                           out_json.find("\"owner_component\":\"[OWNER:OPTIMIZER_ROUTE]\"") != std::string::npos &&
                           out_json.find("[OWNER:PLAN_ADMIT]") == std::string::npos,
                       "OverlayExecAttribution preserves params literals and overlays root+child Law 4 fields");

            // Truncated/malformed JSON must fall back safely to input unchanged.
            CHECK_TRUE(PlanJsonSerializer::OverlayExecAttribution("{", *proj) == "{" &&
                           PlanJsonSerializer::OverlayExecAttribution("{\"op\":\"PROJECTION\",", *proj) ==
                               "{\"op\":\"PROJECTION\"," &&
                           PlanJsonSerializer::OverlayExecAttribution("{\"op\":\"PROJECTION\",\"b\":\"\\x\"}", *proj) ==
                               "{\"op\":\"PROJECTION\",\"b\":\"\\x\"}",
                       "OverlayExecAttribution returns malformed/truncated JSON unchanged");
        }

        // Overflow retry halves morsel rows aligned to RowGroup and cleans up on every unwind.
        AqeOverflowRetryConfig rcfg;
        rcfg.initial_morsel_rows = kAqeRowGroupRows * 4ULL;
        rcfg.min_morsel_rows = kAqeRowGroupRows;
        rcfg.max_retries = 3u;
        uint32_t cleanups = 0u;
        std::vector<uint64_t> observed_morsels;
        bool exhausted_rethrow = false;
        try {
            (void)drv.ExecuteWithOverflowRetry(
                rcfg,
                [&](uint64_t morsel_rows, uint32_t) {
                    observed_morsels.push_back(morsel_rows);
                    throw GpuVramBudgetExceeded(64ULL << 20, 1ULL, "exhausted");
                },
                [&]() { ++cleanups; });
        } catch (const GpuVramBudgetExceeded &) {
            exhausted_rethrow = true;
        }
        CHECK_TRUE(exhausted_rethrow && cleanups == 3u && observed_morsels.size() == 3u &&
                       observed_morsels[0] == kAqeRowGroupRows * 4ULL &&
                       observed_morsels[1] == kAqeRowGroupRows * 2ULL &&
                       observed_morsels[2] == kAqeRowGroupRows &&
                       !drv.RecordedTriggers().empty(),
                   "ExecuteWithOverflowRetry halves morsels (4*RG->2*RG->1*RG), cleans up temp buffers, and fails closed");
    }

    // 4. Zero-Try* dispatch enums + PhysicalExprPlan compilation & fail-closed completeness sanity.
    {
        auto no_try_prefix = [](const char *s) {
            return s != nullptr && s[0] != '\0' && std::strncmp(s, "Try", 3u) != 0;
        };
        CHECK_TRUE(no_try_prefix(ToString(ScanDispatchKind::FusedStoreScanFilterProj)) &&
                       no_try_prefix(ToString(AggDispatchKind::FusedExprAgg)) &&
                       no_try_prefix(ToString(JoinDispatchKind::StandardHashJoin)) &&
                       no_try_prefix(ToString(WindowDispatchKind::HashFastWindow)) &&
                       no_try_prefix(ToString(SortTopNDispatchKind::RadixTopK)) &&
                       no_try_prefix(ToString(DistinctDispatchKind::ArgMaxDistinctOn)) &&
                       no_try_prefix(ToString(SetOpDispatchKind::PartitionedSetOp)),
                   "All 7 dispatch enum labels are non-empty and free of Try* prefixes");

        auto scan = duckdb::make_shared_ptr<ExecNode>();
        scan->kind = ExecNodeKind::SEQ_SCAN;
        scan->output_bindings.push_back(duckdb::ColumnBinding(10, 0));
        scan->output_types.push_back(duckdb::LogicalType::BIGINT);

        auto flt = duckdb::make_shared_ptr<ExecNode>();
        flt->kind = ExecNodeKind::FILTER;
        flt->children.push_back(scan);
        flt->output_bindings = scan->output_bindings;
        flt->output_types = scan->output_types;
        flt->expressions.push_back(duckdb::make_uniq<duckdb::BoundComparisonExpression>(
            duckdb::ExpressionType::COMPARE_GREATERTHAN,
            duckdb::make_uniq<duckdb::BoundColumnRefExpression>(duckdb::LogicalType::BIGINT,
                                                                scan->output_bindings[0]),
            duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(42))));

        auto proj = duckdb::make_shared_ptr<ExecNode>();
        proj->kind = ExecNodeKind::PROJECTION;
        proj->children.push_back(flt);
        proj->output_bindings.push_back(duckdb::ColumnBinding(11, 0));
        proj->output_bindings.push_back(duckdb::ColumnBinding(11, 1));
        proj->output_types.push_back(duckdb::LogicalType::DOUBLE);
        proj->output_types.push_back(duckdb::LogicalType::INTEGER);
        proj->expressions.push_back(duckdb::make_uniq<duckdb::BoundCastExpression>(
            duckdb::make_uniq<duckdb::BoundColumnRefExpression>(duckdb::LogicalType::BIGINT,
                                                                scan->output_bindings[0]),
            duckdb::LogicalType::DOUBLE, duckdb::BoundCastInfo(duckdb::DefaultCasts::NopCast), false));
        proj->expressions.push_back(duckdb::make_uniq<duckdb::BoundCastExpression>(
            duckdb::make_uniq<duckdb::BoundColumnRefExpression>(duckdb::LogicalType::BIGINT,
                                                                scan->output_bindings[0]),
            duckdb::LogicalType::INTEGER, duckdb::BoundCastInfo(duckdb::DefaultCasts::NopCast), true));

        std::string err;
        CHECK_TRUE(CompilePhysicalExprPlansForTree(*proj, &err) && err.empty(),
                   "CompilePhysicalExprPlansForTree succeeded: " + err);
        CHECK_TRUE(VerifyExecTreePhysicalExprPlans(*proj, &err) && err.empty(),
                   "VerifyExecTreePhysicalExprPlans succeeded: " + err);
        const CompiledExprNode *cmp_cn = FindCompiledExprInNode(*flt, flt->expressions[0].get());
        const CompiledExprNode *cast_cn = FindCompiledExprInNode(*proj, proj->expressions[0].get());
        const CompiledExprNode *tcast_cn = FindCompiledExprInNode(*proj, proj->expressions[1].get());
        CHECK_TRUE(cmp_cn != nullptr && cmp_cn->kind == ExprOpDispatchKind::Comparison &&
                       cmp_cn->children.size() == 2u &&
                       cmp_cn->children[0]->kind == ExprOpDispatchKind::ColumnRef &&
                       cmp_cn->children[1]->kind == ExprOpDispatchKind::Constant &&
                       cast_cn != nullptr && cast_cn->kind == ExprOpDispatchKind::Cast &&
                       tcast_cn != nullptr && tcast_cn->kind == ExprOpDispatchKind::TryCast,
                   "PhysicalExprPlan deterministically compiles Comparison/ColumnRef/Constant/Cast/TryCast");

        // Fail-closed completeness check on uncompiled / Unset plan.
        PhysicalExprPlan bad_plan;
        auto unset_node = std::make_shared<CompiledExprNode>();
        unset_node->kind = ExprOpDispatchKind::Unset;
        bad_plan.compiled = true;
        bad_plan.root_exprs.push_back(unset_node);
        std::string bad_err;
        CHECK_TRUE(!VerifyPhysicalExprPlanComplete(bad_plan, &bad_err) &&
                       bad_err.find("[OWNER:PLANNER_LOWER]") == 0u,
                   "VerifyPhysicalExprPlanComplete fails closed with [OWNER:PLANNER_LOWER]");
    }
    std::cout << "[PASS] ZT-09 OwnerTag + AqeRuntimeDriver + PhysicalExprPlan unit tests" << std::endl;
}

void RunPrebuiltFdStripOverSubtreeTopNTest() {
    using namespace duckdb::tenzza;
    const std::string tmp_db = "/tmp/tenzza_cl_x5b_fd_test.duckdb";
    struct TmpDbCleaner {
        std::string path;
        ~TmpDbCleaner() {
            std::remove(path.c_str());
            std::remove((path + ".wal").c_str());
        }
    } cleaner{tmp_db};
    std::remove(tmp_db.c_str());
    std::remove((tmp_db + ".wal").c_str());

    {
        duckdb::DuckDB setup_db(tmp_db);
        duckdb::Connection setup_con(setup_db);
        CHECK_TRUE(!setup_con.Query("CREATE TABLE t_fd_topn AS "
                                    "SELECT (100000 + (i % 100000))::INTEGER AS k "
                                    "FROM range(200000) tbl(i)")
                        ->HasError(),
                   "CL-X5b: create 200K-row t_fd_topn ok");
        CHECK_TRUE(!setup_con.Query("CREATE TABLE t_fd_ovf AS "
                                    "SELECT CASE WHEN i = 0 THEN -2147483648 ELSE (i % 64)::INTEGER END AS k "
                                    "FROM range(200000) tbl(i)")
                        ->HasError(),
                   "CL-X5b: create 200K-row t_fd_ovf ok");
        CHECK_TRUE(!setup_con.Query("FORCE CHECKPOINT")->HasError(),
                   "CL-X5b: force checkpoint temp db ok");
    }

    duckdb::DuckDB db(tmp_db);
    duckdb::Connection con(db);

    auto find_agg = [](const ExecNode &n) -> const ExecNode * {
        const ExecNode *cur = &n;
        for (int h = 0; h < 8 && cur != nullptr; ++h) {
            if (cur->kind == ExecNodeKind::AGGREGATE) return cur;
            cur = (!cur->children.empty() && cur->children[0]) ? cur->children[0].get() : nullptr;
        }
        return nullptr;
    };

    auto lower_and_opt = [&](const std::string &sql,
                             duckdb::shared_ptr<ExecNode> &root_out) -> bool {
        con.context->transaction.BeginTransaction();
        duckdb::Parser parser;
        parser.ParseQuery(sql);
        duckdb::Planner planner(*con.context);
        planner.CreatePlan(std::move(parser.statements[0]));
        duckdb::Optimizer opt(*planner.binder, *con.context);
        duckdb::unique_ptr<duckdb::LogicalOperator> lp = opt.Optimize(std::move(planner.plan));
        RunGpuPostOptimizer(*con.context, lp, 0, nullptr);
        std::string fail_reason;
        root_out = LowerLogicalPlanToExecTree(*con.context, *lp, fail_reason);
        if (!root_out) {
            con.context->transaction.Rollback(nullptr);
            return false;
        }
        std::vector<std::string> no_disabled;
        std::string opt_err;
        const bool ok = RunExecTreePostOptimizerWithTelemetry(
            con.context.get(), *root_out, 0, ExecutionTier::Tier2Spec, "", no_disabled, nullptr,
            nullptr, &opt_err);
        con.context->transaction.Commit();
        return ok;
    };

    // 1. Safe ZoneMap 200K-row TOP_N -> AGGREGATE(GROUP BY k, k-1, k-2, k-3):
    //    SubtreeMultiAggRecognize fires, yet PrebuiltFdStrippedAggPlan (unpruned + pruned) MUST
    //    attach and promote agg_dispatch = FdStrippedAgg so single-key A7 Bloom Top-K runs.
    {
        const std::string sql =
            "SELECT k, k - 1, k - 2, k - 3, COUNT(*) AS c FROM t_fd_topn "
            "GROUP BY k, k - 1, k - 2, k - 3 ORDER BY c DESC LIMIT 10";
        duckdb::shared_ptr<ExecNode> root;
        CHECK_TRUE(lower_and_opt(sql, root), "CL-X5b: lower_and_opt safe 200K TopN FD-strip ok");
        const ExecNode *agg = find_agg(*root);
        CHECK_TRUE(agg != nullptr, "CL-X5b: found AGGREGATE node");
        const std::shared_ptr<const PrebuiltFdStrippedAggPlan> fd =
            GetPrebuiltFdStrippedAggPlan(agg->phys_plan);
        CHECK_TRUE(agg->phys_plan.subtree_multi_agg_matched,
                   "CL-X5b: SubtreeMultiAggRecognize fired on safe 200K TopN agg");
        CHECK_TRUE(fd != nullptr, "CL-X5b: PrebuiltFdStrippedAggPlan attached on safe 200K TopN");
        CHECK_TRUE(fd != nullptr && fd->unpruned != nullptr,
                   "CL-X5b: unpruned FD-strip plan built on safe 200K TopN");
        CHECK_TRUE(fd != nullptr && fd->pruned != nullptr,
                   "CL-X5b: pruned FD-strip plan built on safe 200K TopN");
        CHECK_TRUE(fd != nullptr && fd->pruned != nullptr &&
                       fd->pruned->reduced_agg.groups.size() == 1u,
                   "CL-X5b: pruned FD-strip reduced 4 keys to 1 base key");
        CHECK_TRUE(agg->phys_plan.agg_dispatch == AggDispatchKind::FdStrippedAgg,
                   "CL-X5b: safe 200K TopN promotes agg_dispatch = FdStrippedAgg over SubtreeMultiAgg");
    }

    // 2. Overflow-capable INT32_MIN 200K-row TOP_N -> AGGREGATE(GROUP BY k, k - 1):
    //    pruned FD-strip MUST be rejected (fd->pruned == nullptr) so INT32_MIN - 1 still throws.
    {
        const std::string sql =
            "SELECT k, k - 1, COUNT(*) AS c FROM t_fd_ovf "
            "GROUP BY k, k - 1 ORDER BY c DESC LIMIT 5";
        duckdb::shared_ptr<ExecNode> root;
        CHECK_TRUE(lower_and_opt(sql, root), "CL-X5b: lower_and_opt ovf 200K TopN ok");
        const ExecNode *agg = find_agg(*root);
        CHECK_TRUE(agg != nullptr, "CL-X5b: found ovf AGGREGATE node");
        const std::shared_ptr<const PrebuiltFdStrippedAggPlan> fd =
            GetPrebuiltFdStrippedAggPlan(agg->phys_plan);
        CHECK_TRUE(fd != nullptr && fd->unpruned != nullptr && fd->pruned == nullptr &&
                       agg->phys_plan.agg_dispatch != AggDispatchKind::FdStrippedAgg,
                   "CL-X5b: INT32_MIN under TopN keeps pruned=nullptr and refuses FdStrippedAgg");
    }

    // 3. Unpruned 200K-row AGGREGATE(GROUP BY k, k - 1):
    //    unpruned FD-strip promotes FdStrippedAgg over SubtreeMultiAgg (post-agg reconstruction
    //    still evaluates k - 1 on every group, preserving overflow exceptions).
    {
        const std::string sql =
            "SELECT k, k - 1, COUNT(*) AS c FROM t_fd_topn GROUP BY k, k - 1";
        duckdb::shared_ptr<ExecNode> root;
        CHECK_TRUE(lower_and_opt(sql, root), "CL-X5b: lower_and_opt unpruned 200K FD-strip ok");
        const ExecNode *agg = find_agg(*root);
        CHECK_TRUE(agg != nullptr, "CL-X5b: found unpruned AGGREGATE node");
        const std::shared_ptr<const PrebuiltFdStrippedAggPlan> fd =
            GetPrebuiltFdStrippedAggPlan(agg->phys_plan);
        CHECK_TRUE(fd != nullptr && fd->unpruned != nullptr &&
                       fd->unpruned->reduced_agg.groups.size() == 1u &&
                       agg->phys_plan.agg_dispatch == AggDispatchKind::FdStrippedAgg,
                   "CL-X5b: unpruned 200K agg promotes FdStrippedAgg over SubtreeMultiAgg");
    }

    std::cout << "[PASS] CL-X5b PrebuiltFdStrippedAgg over SubtreeMultiAgg & pruned overflow safety"
              << std::endl;
}

} // namespace

#include "scalar_dictionary_plan_test.hpp"

int main() {
    if (!duckdb::tenzza::GetPrimitivesApi().HasCorePrimitives() ||
        !duckdb::tenzza::GetNativeAnalyticalApi().HasAllNativeAnalyticalSymbols()) {
        std::cerr << "[FAIL] libtenzza_engine.so runtime not available!" << std::endl;
        return 1;
    }

    {
        using duckdb::tenzza::GpuHardwareCostProfile;
        using duckdb::tenzza::ShouldUseResidualJoinBuildGroupRewrite;

        GpuHardwareCostProfile discrete_high_cu;
        discrete_high_cu.unified_memory = false;
        discrete_high_cu.sm_count = 128u;
        discrete_high_cu.l2_cache_bytes = 72ULL << 20;
        CHECK_TRUE(ShouldUseResidualJoinBuildGroupRewrite(discrete_high_cu, 6001215ULL, 100000ULL),
                   "Discrete high-CU GPU must enable residual join build-side GROUP BY at 6M rows");
        CHECK_TRUE(ShouldUseResidualJoinBuildGroupRewrite(discrete_high_cu, 40000ULL, 10000ULL),
                   "Discrete high-CU GPU must enable residual join build-side GROUP BY at 40K rows");
        CHECK_TRUE(!ShouldUseResidualJoinBuildGroupRewrite(discrete_high_cu, 1ULL, 10000ULL),
                   "Degenerate build_rows < 2 must disable residual join build-side GROUP BY");

        GpuHardwareCostProfile low_cu_uma;
        low_cu_uma.unified_memory = true;
        low_cu_uma.sm_count = 10u;
        low_cu_uma.l2_cache_bytes = 4ULL << 20;
        CHECK_TRUE(!ShouldUseResidualJoinBuildGroupRewrite(low_cu_uma, 6001215ULL, 100000ULL),
                   "Low-CU UMA GPU must skip large L2-spilling 6M build-side GROUP BY rewrite");
        CHECK_TRUE(!ShouldUseResidualJoinBuildGroupRewrite(low_cu_uma, 500000ULL, 100000ULL),
                   "Low-CU UMA GPU must skip L2-spilling 500K build-side GROUP BY rewrite");
        CHECK_TRUE(ShouldUseResidualJoinBuildGroupRewrite(low_cu_uma, 40000ULL, 10000ULL),
                   "Low-CU UMA GPU may still run L2-resident 40K skewed build-side GROUP BY");

        GpuHardwareCostProfile low_cu_discrete;
        low_cu_discrete.unified_memory = false;
        low_cu_discrete.sm_count = 16u;
        low_cu_discrete.l2_cache_bytes = 4ULL << 20;
        CHECK_TRUE(!ShouldUseResidualJoinBuildGroupRewrite(low_cu_discrete, 6001215ULL, 100000ULL),
                   "Low-CU discrete GPU (<24 SMs) must skip L2-spilling 6M build-side GROUP BY");
    }

    RunZt09OwnerTagAqeAndExprPlanUnitTests();
    RunPrebuiltFdStripOverSubtreeTopNTest();
    RunScalarDictPlanOnceAndContractTests();
    RunWindowSetOpSingleAndForcedSuite();
    RunTpch22Suite();
    VerifyEngineProcessMaps();

    if (g_failures > 0) {
        std::cerr << "\n=== FAILED: " << g_failures << " test check(s) failed ===" << std::endl;
        return 1;
    }
    std::cout << "\n=== ALL W5-3 NATIVE GPU EXECUTOR TESTS PASSED ===" << std::endl;
    return 0;
}
