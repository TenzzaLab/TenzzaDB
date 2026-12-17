// SPDX-License-Identifier: Apache-2.0
// End-to-end strict -std=c++11 test suite for zero-LibTorch GPU TcrFragmentExecutor:
//   - All 22 canonical TPC-H queries (Q01..Q22) on SF1 DuckDB with exact Oracle parity
//   - Window functions (ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, SUM/AVG/MIN/MAX/COUNT
//     across FULL_PARTITION / ROWS / RANGE frames + fail-closed bounded frame check)
//   - Set operations (UNION [ALL], INTERSECT [ALL], EXCEPT [ALL])
//   - SINGLE subquery multi-match -> duckdb::InvalidInputException
//   - Mandatory non-binary VARCHAR collation fail-closed check
//   - Honest forced-variant execution (A2, A5, J1, J3, J4, SortV2, Window, SetOp) +
//     ineligible forced variant -> NotImplementedException
//   - Zero-LibTorch proof via /proc/self/maps (libtqex_rocm_fast.so present,
//     libtqex_libtorch.so absent).

#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/tcr_fragment_executor.hpp"
#include "runtime/tcr_primitives_api.hpp"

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
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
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

bool HasExecutedVariant(const duckdb::tqex::TcrExecutionStats &stats, const std::string &vid) {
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

bool ValuesMatch(const duckdb::Value &a, const duckdb::Value &b) {
    if (a.IsNull() && b.IsNull()) {
        return true;
    }
    if (a.IsNull() != b.IsNull()) {
        return false;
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
                                duckdb::tqex::TcrExecutionStats &stats_out,
                                bool expect_order_sensitive) {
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
            duckdb::tqex::CanLowerLogicalPlanToTcrExec(*con.context, *plan, fail_reason);
        if (!can_lower) {
            con.context->transaction.Rollback(nullptr);
            tx_active = false;
            std::cerr << "[FAIL] " << label
                      << " CanLowerLogicalPlanToTcrExec=false: " << fail_reason << std::endl;
            ++g_failures;
            return false;
        }

        duckdb::shared_ptr<duckdb::tqex::TcrExecNode> lowered =
            duckdb::tqex::LowerLogicalPlanToTcrExecTree(*con.context, *plan, fail_reason);
        if (!lowered) {
            con.context->transaction.Rollback(nullptr);
            tx_active = false;
            std::cerr << "[FAIL] " << label
                      << " LowerLogicalPlanToTcrExecTree=nullptr: " << fail_reason << std::endl;
            ++g_failures;
            return false;
        }

        duckdb::ColumnDataCollection gpu_coll(*con.context, lowered->output_types);
        duckdb::ThreadContext thread_ctx(*con.context);
        duckdb::ExecutionContext exec_ctx(*con.context, thread_ctx, nullptr);

        duckdb::tqex::ExecuteTcrExecTreeOnGpu(exec_ctx, *lowered, forced_variant, 0, gpu_coll,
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
        duckdb::shared_ptr<duckdb::tqex::TcrExecNode> lowered =
            duckdb::tqex::LowerLogicalPlanToTcrExecTree(*con.context, *plan, fail_reason);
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
        duckdb::tqex::TcrExecutionStats stats;
        duckdb::tqex::ExecuteTcrExecTreeOnGpu(exec_ctx, *lowered, forced_variant, 0, gpu_coll,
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
    if (const char *env_db = std::getenv("TQEX_TPCH_SF1_DB")) {
        if (*env_db) {
            db_candidates.push_back(env_db);
        }
    }
#ifdef TQEX_REPO_ROOT
    db_candidates.push_back(std::string(TQEX_REPO_ROOT) + "/test_workloads/tpch/tpch-sf1.duckdb");
#endif
    db_candidates.push_back("test_workloads/tpch/tpch-sf1.duckdb");
    db_candidates.push_back("../../../../../test_workloads/tpch/tpch-sf1.duckdb");
    std::string db_path;
    for (size_t i = 0; i < db_candidates.size(); ++i) {
        if (FileExists(db_candidates[i])) {
            db_path = db_candidates[i];
            break;
        }
    }
    if (db_path.empty()) {
        std::cout << "[SKIP] TPC-H SF1 database not generated (set TQEX_TPCH_SF1_DB to enable)"
                  << std::endl;
        return;
    }

    std::vector<std::string> qdir_candidates;
#ifdef TQEX_REPO_ROOT
    qdir_candidates.push_back(std::string(TQEX_REPO_ROOT) +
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
        duckdb::tqex::TcrExecutionStats stats;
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
        duckdb::tqex::TcrExecutionStats stats;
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
        if (ExecuteGpuAndCompareOracle(con, "WINDOW-ALL", wsql, "window.tcr_native_gpu", stats,
                                       true)) {
            CHECK_TRUE(HasExecutedVariant(stats, "window.tcr_native_gpu"),
                       "WINDOW-ALL must record window.tcr_native_gpu");
        }
    }

    // 1b. Wave 3 F9: Bounded ROWS frames, FIRST_VALUE/LAST_VALUE (numeric + VARCHAR + peer ties),
    //     and Fused QUALIFY Top-K (ROW_NUMBER / RANK / DENSE_RANK <= K, K=0)
    {
        duckdb::tqex::TcrExecutionStats stats;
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
                                       "window.tcr_native_gpu", stats, true)) {
            CHECK_TRUE(HasExecutedVariant(stats, "window.tcr_native_gpu"),
                       "WINDOW-F9-BOUNDED must record window.tcr_native_gpu");
        }
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string q_rn =
            "SELECT p, k, v FROM wtab QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k, v) <= 2 "
            "ORDER BY p NULLS LAST, k, v NULLS LAST";
        ExecuteGpuAndCompareOracle(con, "QUALIFY-RN-LE2", q_rn, std::string(), stats, true);
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string q_rk =
            "SELECT p, k, v, RANK() OVER (PARTITION BY p ORDER BY k) AS rk "
            "FROM wtab QUALIFY RANK() OVER (PARTITION BY p ORDER BY k) <= 2 "
            "ORDER BY p NULLS LAST, k, v NULLS LAST";
        ExecuteGpuAndCompareOracle(con, "QUALIFY-RANK-TIES", q_rk, std::string(), stats, true);
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string q_dr =
            "SELECT p, k, v FROM wtab QUALIFY DENSE_RANK() OVER (PARTITION BY p ORDER BY k DESC NULLS FIRST) <= 1 "
            "ORDER BY p NULLS LAST, k, v NULLS LAST";
        ExecuteGpuAndCompareOracle(con, "QUALIFY-DENSE-RANK", q_dr, std::string(), stats, true);
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string q_zero =
            "SELECT p, k, v FROM wtab QUALIFY ROW_NUMBER() OVER (PARTITION BY p ORDER BY k) <= 0";
        ExecuteGpuAndCompareOracle(con, "QUALIFY-K-ZERO", q_zero, std::string(), stats, false);
    }

    // 1c. Fail-closed on unsupported window frames: GROUPS and bounded RANGE (n PRECEDING/FOLLOWING).
    {
        const char *fail_sqls[2] = {
            "SELECT SUM(v) OVER (PARTITION BY p ORDER BY k GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM wtab",
            "SELECT SUM(v) OVER (PARTITION BY p ORDER BY k RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM wtab"};
        const char *fail_labels[2] = {"WINDOW-GROUPS-FAIL-CLOSED", "WINDOW-BOUNDED-RANGE-FAIL-CLOSED"};
        for (int i = 0; i < 2; ++i) {
            con.context->transaction.BeginTransaction();
            duckdb::Parser parser;
            parser.ParseQuery(fail_sqls[i]);
            duckdb::Planner planner(*con.context);
            planner.CreatePlan(std::move(parser.statements[0]));
            duckdb::Optimizer optimizer(*planner.binder, *con.context);
            duckdb::unique_ptr<duckdb::LogicalOperator> plan =
                optimizer.Optimize(std::move(planner.plan));
            plan->ResolveOperatorTypes();
            std::string reason;
            const bool ok =
                duckdb::tqex::CanLowerLogicalPlanToTcrExec(*con.context, *plan, reason);
            con.context->transaction.Rollback(nullptr);
            CHECK_TRUE(!ok, std::string(fail_labels[i]) + " must fail closed in CanLowerLogicalPlanToTcrExec");
            std::cout << "[PASS] " << fail_labels[i] << ": " << reason << std::endl;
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
        duckdb::tqex::TcrExecutionStats stats;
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
        duckdb::tqex::TcrExecutionStats stats;
        const std::string label = std::string("SETOP-") + setop_names[i];
        if (ExecuteGpuAndCompareOracle(con, label, sql, "setop.tcr_native_gpu", stats, false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "setop.tcr_native_gpu"),
                       label + " must record setop.tcr_native_gpu");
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
            duckdb::tqex::CanLowerLogicalPlanToTcrExec(*con.context, *plan, reason);
        con.context->transaction.Rollback(nullptr);
        CHECK_TRUE(!ok && reason.find("NON_BINARY_COLLATION") != std::string::npos,
                   "Non-binary collation must fail closed with NON_BINARY_COLLATION, got: " +
                       reason);
        if (!ok && reason.find("NON_BINARY_COLLATION") != std::string::npos) {
            std::cout << "[PASS] NON-BINARY-COLLATION-FAIL-CLOSED: " << reason << std::endl;
        }
    }

    // 4b. Unsupported column/expression types (MAP/LIST/STRUCT) fail closed during planning,
    // while wide tables with unreferenced unsupported columns and SQLNULL constants stay eligible.
    con.Query(
        "CREATE TABLE wtab_mixed(id INT, label VARCHAR, meta MAP(VARCHAR, VARCHAR), tags VARCHAR[])");
    con.Query("INSERT INTO wtab_mixed VALUES (1, 'a', MAP {'k': 'v'}, ['x', 'y'])");
    {
        struct TypeGuardCase {
            const char *label;
            const char *sql;
            bool expect_ok;
        };
        const TypeGuardCase cases[] = {
            {"TABLE-FN-MAP-FAIL-CLOSED",
             "SELECT function_name FROM duckdb_functions() WHERE function_name LIKE 'tqex%' GROUP BY 1",
             false},
            {"WIDE-TABLE-SUPPORTED-PROJ-OK", "SELECT id, label FROM wtab_mixed", true},
            {"WIDE-TABLE-MAP-PROJ-FAIL-CLOSED", "SELECT id, meta FROM wtab_mixed", false},
            {"WIDE-TABLE-MAP-FILTER-FAIL-CLOSED",
             "SELECT id FROM wtab_mixed WHERE meta IS NOT NULL", false},
            {"WIDE-TABLE-LIST-PROJ-FAIL-CLOSED", "SELECT id, tags FROM wtab_mixed", false},
            {"WIDE-TABLE-SQLNULL-OK", "SELECT id, NULL FROM wtab_mixed", true},
            {"INTERMEDIATE-LIST-EXPR-FAIL-CLOSED",
             "SELECT id, list_extract(list_value(id, id + 1), 1) FROM wtab_mixed", false},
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
                duckdb::tqex::CanLowerLogicalPlanToTcrExec(*con.context, *plan, reason);
            con.context->transaction.Rollback(nullptr);
            CHECK_TRUE(ok == cases[i].expect_ok,
                       std::string(cases[i].label) + " expected CanLower=" +
                           (cases[i].expect_ok ? "true" : "false") + ", got " +
                           (ok ? "true" : "false") + " (" + reason + ")");
            if (ok == cases[i].expect_ok) {
                std::cout << "[PASS] " << cases[i].label << std::endl;
            }
        }
    }

    // 5. Honest Forced-Variant Tests (A2, A5, J1, J3, J4, SortV2)
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string sql = "SELECT g, COUNT(*), SUM(bv) FROM j_big GROUP BY g";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-AGG-A2", sql, "agg.a2_smem_spill", stats,
                                       false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "agg.a2_smem_spill"),
                       "FORCE-AGG-A2 must execute agg.a2_smem_spill");
        }
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string sql = "SELECT g, COUNT(*), SUM(bv) FROM j_big GROUP BY g";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-AGG-A5", sql, "agg.a5_radix_partitioned", stats,
                                       false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "agg.a5_radix_partitioned"),
                       "FORCE-AGG-A5 must execute agg.a5_radix_partitioned");
        }
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string sql =
            "SELECT j_big.k, j_big.bv, j_small.sv FROM j_big JOIN j_small ON j_big.k = j_small.k";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-JOIN-J1", sql, "join.j1_smem_broadcast", stats,
                                       false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "join.j1_smem_broadcast"),
                       "FORCE-JOIN-J1 must execute join.j1_smem_broadcast");
        }
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string sql =
            "SELECT j_big.k, j_big.bv, j_small.sv FROM j_big JOIN j_small ON j_big.k = j_small.k";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-JOIN-J3", sql, "join.j3_radix_partitioned",
                                       stats, false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "join.j3_radix_partitioned"),
                       "FORCE-JOIN-J3 must execute join.j3_radix_partitioned");
        }
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
        const std::string sql =
            "SELECT j_big.k, j_big.bv, j_small.sv FROM j_big JOIN j_small ON j_big.k = j_small.k";
        if (ExecuteGpuAndCompareOracle(con, "FORCE-JOIN-J4", sql, "join.j4_semi_bloom", stats,
                                       false)) {
            CHECK_TRUE(HasExecutedVariant(stats, "join.j4_semi_bloom"),
                       "FORCE-JOIN-J4 must execute join.j4_semi_bloom");
        }
    }
    {
        duckdb::tqex::TcrExecutionStats stats;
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
}

void VerifyZeroLibTorchMaps() {
    const std::string maps = ReadWholeFile("/proc/self/maps");
    CHECK_TRUE(!maps.empty(), "Failed to read /proc/self/maps");
    const bool has_fast = (maps.find("libtqex_rocm_fast.so") != std::string::npos);
    const bool has_libtorch = (maps.find("libtqex_libtorch.so") != std::string::npos);
    CHECK_TRUE(has_fast, "libtqex_rocm_fast.so MUST be loaded in /proc/self/maps");
    CHECK_TRUE(!has_libtorch, "libtqex_libtorch.so MUST NOT appear in /proc/self/maps");
    if (has_fast && !has_libtorch) {
        std::cout << "[PASS] ZERO-LIBTORCH /proc/self/maps PROOF: "
                  << "libtqex_rocm_fast.so=PRESENT, libtqex_libtorch.so=ABSENT" << std::endl;
    }
}

} // namespace

int main() {
    if (!duckdb::tqex::GetTcrPrimitivesApi().HasCorePrimitives() ||
        !duckdb::tqex::GetNativeAnalyticalApi().HasAllNativeAnalyticalSymbols()) {
        std::cerr << "[FAIL] libtqex_rocm_fast.so runtime not available!" << std::endl;
        return 1;
    }

    RunWindowSetOpSingleAndForcedSuite();
    RunTpch22Suite();
    VerifyZeroLibTorchMaps();

    if (g_failures > 0) {
        std::cerr << "\n=== FAILED: " << g_failures << " test check(s) failed ===" << std::endl;
        return 1;
    }
    std::cout << "\n=== ALL W5-3 ZERO-LIBTORCH GPU TCR EXECUTOR TESTS PASSED ===" << std::endl;
    return 0;
}
