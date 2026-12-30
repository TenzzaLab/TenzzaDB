// SPDX-License-Identifier: Apache-2.0
// End-to-end GPU tests for direct Parquet & Vortex scanning via StorageSourceFactory,
// ZoneMap row-group pruning, gpu_codec.hip (tenzza_codec_decompress_batch), and
// ScopedStorageStatsContext telemetry with pure native dependency (strict -std=c++11).

#include "executor/direct_storage_gpu_scan.hpp"
#include "abi/column_bridge.hpp"
#include "abi/lakehouse_gpu_loader.hpp"
#include "abi/native_backend.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/storage_source_factory.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/vortex_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/parallel/thread_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

void CheckTrue(bool cond, const std::string &msg, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << msg << std::endl;
        ++g_failures;
    }
}

#define CHECK_TRUE(cond, msg) CheckTrue((cond), (msg), __LINE__)

std::string MakeTempDir() {
    char tmpl[] = "/tmp/tenzza_direct_gpu_scan_test_XXXXXX";
    char *dir = ::mkdtemp(tmpl);
    return dir ? std::string(dir) : std::string();
}

bool FileExists(const std::string &path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string ResolveVortexFixturePath() {
    std::vector<std::string> candidates;
#ifdef TENZZA_REPO_ROOT
    candidates.push_back(std::string(TENZZA_REPO_ROOT) +
                         "/tests/fixtures/sample_fastlanes_fsst.vortex");
#endif
    candidates.push_back("tests/fixtures/sample_fastlanes_fsst.vortex");
    candidates.push_back("../tests/fixtures/sample_fastlanes_fsst.vortex");
    candidates.push_back("../../tests/fixtures/sample_fastlanes_fsst.vortex");
    candidates.push_back("../../../../../tests/fixtures/sample_fastlanes_fsst.vortex");
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (FileExists(candidates[i])) {
            return candidates[i];
        }
    }
    return candidates[0];
}

void EnsureExtensionFunctionsRegistered(duckdb::Connection &con) {
    auto res_vx = con.Query("SELECT count(*) FROM duckdb_functions() WHERE function_name = 'read_vortex'");
    if (!res_vx->HasError() && res_vx->GetValue(0, 0).GetValue<int64_t>() == 0) {
        duckdb::tenzza::RegisterReadVortexTableFunction(con);
    }
    auto res_st = con.Query("SELECT count(*) FROM duckdb_functions() WHERE function_name = 'tenzza_storage_stats'");
    if (!res_st->HasError() && res_st->GetValue(0, 0).GetValue<int64_t>() == 0) {
        duckdb::tenzza::RegisterTenzzaStorageStatsFunction(con);
    }
}

duckdb::LogicalGet *FindFirstLogicalGet(duckdb::LogicalOperator *op) {
    if (!op) {
        return nullptr;
    }
    if (op->type == duckdb::LogicalOperatorType::LOGICAL_GET) {
        return &op->Cast<duckdb::LogicalGet>();
    }
    for (duckdb::idx_t i = 0; i < op->children.size(); ++i) {
        duckdb::LogicalGet *found = FindFirstLogicalGet(op->children[i].get());
        if (found) {
            return found;
        }
    }
    return nullptr;
}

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

// Captures a DirectStorageScanSpec from the optimized LogicalGet of `sql`, then releases the
// LogicalOperator tree before returning so execution proves post-release self-containment.
bool CaptureSpecFromSql(duckdb::Connection &con, const std::string &sql, bool run_optimizer,
                        duckdb::tenzza::DirectStorageScanSpec &spec_out,
                        duckdb::tenzza::StorageBackendKind &probe_backend_out,
                        std::string &fail_reason, bool skip_open_probe = false) {
    con.BeginTransaction();
    bool ok = false;
    try {
        duckdb::unique_ptr<duckdb::LogicalOperator> plan = PlanSql(con, sql, run_optimizer);
        duckdb::LogicalGet *get = FindFirstLogicalGet(plan.get());
        if (!get) {
            fail_reason = "no LogicalGet found in plan for: " + sql;
        } else if (!duckdb::tenzza::IsDirectExternalStorageGet(*get)) {
            fail_reason = "IsDirectExternalStorageGet returned false for: " + sql;
        } else if (!skip_open_probe &&
                   !duckdb::tenzza::CanOpenDirectExternalStorage(*con.context, *get,
                                                               probe_backend_out, fail_reason)) {
            ok = false;
        } else {
            ok = duckdb::tenzza::CaptureDirectStorageScanSpec(*get, spec_out, fail_reason);
        }
    } catch (const std::exception &ex) {
        fail_reason = ex.what();
        ok = false;
    }
    con.Rollback();
    return ok;
}

// Exact bit-for-bit Oracle comparison between ColumnDataCollection and DuckDB SQL query result.
bool ValuesBitExactEqual(const duckdb::Value &a, const duckdb::Value &b) {
    if (a.IsNull() && b.IsNull()) {
        return true;
    }
    if (a.IsNull() || b.IsNull()) {
        return false;
    }
    if (a.type() != b.type()) {
        return false;
    }
    if (a.type().InternalType() == duckdb::PhysicalType::FLOAT) {
        const float fa = duckdb::FloatValue::Get(a);
        const float fb = duckdb::FloatValue::Get(b);
        uint32_t ba = 0u, bb = 0u;
        std::memcpy(&ba, &fa, sizeof(ba));
        std::memcpy(&bb, &fb, sizeof(bb));
        return ba == bb;
    }
    if (a.type().InternalType() == duckdb::PhysicalType::DOUBLE) {
        const double da = duckdb::DoubleValue::Get(a);
        const double db = duckdb::DoubleValue::Get(b);
        uint64_t ba = 0ULL, bb = 0ULL;
        std::memcpy(&ba, &da, sizeof(ba));
        std::memcpy(&bb, &db, sizeof(bb));
        return ba == bb;
    }
    return a == b;
}

void AssertOracleParity(duckdb::Connection &con, const std::string &oracle_sql,
                        const duckdb::ColumnDataCollection &actual, const std::string &label) {
    auto oracle = con.Query(oracle_sql);
    CHECK_TRUE(!oracle->HasError(),
               label + ": oracle query error: " + (oracle->HasError() ? oracle->GetError() : ""));
    if (oracle->HasError()) {
        return;
    }
    const duckdb::idx_t expected_rows = oracle->RowCount();
    const duckdb::idx_t expected_cols = oracle->ColumnCount();
    CHECK_TRUE(actual.Count() == expected_rows,
               label + ": row count mismatch actual=" + std::to_string(actual.Count()) +
                   " expected=" + std::to_string(expected_rows));
    CHECK_TRUE(actual.ColumnCount() == expected_cols,
               label + ": col count mismatch actual=" + std::to_string(actual.ColumnCount()) +
                   " expected=" + std::to_string(expected_cols));
    if (actual.Count() != expected_rows || actual.ColumnCount() != expected_cols) {
        return;
    }

    duckdb::ColumnDataScanState scan_state;
    actual.InitializeScan(scan_state);
    duckdb::DataChunk chunk;
    actual.InitializeScanChunk(chunk);

    duckdb::idx_t global_row = 0;
    int mismatch_reported = 0;
    while (actual.Scan(scan_state, chunk)) {
        for (duckdb::idx_t r = 0; r < chunk.size(); ++r, ++global_row) {
            for (duckdb::idx_t c = 0; c < expected_cols; ++c) {
                const duckdb::Value av = chunk.GetValue(c, r);
                const duckdb::Value ev = oracle->GetValue(c, global_row);
                if (!ValuesBitExactEqual(av, ev)) {
                    if (mismatch_reported < 5) {
                        CHECK_TRUE(false,
                                   label + ": mismatch at row=" + std::to_string(global_row) +
                                       " col=" + std::to_string(c) + " actual=" + av.ToString() +
                                       " expected=" + ev.ToString());
                        ++mismatch_reported;
                    }
                }
            }
        }
    }
    CHECK_TRUE(global_row == expected_rows, label + ": scanned all rows");
}

void TestParquetCodecsAndZoneMapPruning(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    EnsureExtensionFunctionsRegistered(con);

    struct CodecCase {
        const char *name;
        const char *copy_opts;
        bool expect_gpu_codec;
    };
    const CodecCase cases[] = {
        {"SNAPPY_V1", "COMPRESSION SNAPPY, ROW_GROUP_SIZE 2048", true},
        {"LZ4_V1", "COMPRESSION LZ4, ROW_GROUP_SIZE 2048", true},
        {"UNCOMPRESSED_V1", "COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048", false},
    };

    const size_t num_cases = sizeof(cases) / sizeof(cases[0]);
    for (size_t ci = 0; ci < num_cases; ++ci) {
        const std::string pq_path = tmp_dir + "/direct_" + cases[ci].name + ".parquet";
        std::ostringstream gen;
        gen << "COPY ("
            << "  SELECT CAST(i AS INTEGER) AS c_id,"
            << "         CASE WHEN i % 17 = 0 THEN NULL ELSE CAST(i * 100000 - 500000 AS BIGINT) END AS c_i64,"
            << "         CASE WHEN i % 19 = 0 THEN NULL ELSE CAST((i % 500) * 0.125 - 12.5 AS DOUBLE) END AS c_f64,"
            << "         CASE WHEN i % 23 = 0 THEN NULL ELSE DATE '2020-01-01' + CAST(i % 1500 AS INTEGER) END AS c_dt,"
            << "         CASE WHEN i % 29 = 0 THEN NULL ELSE CAST((i - 3000) AS DECIMAL(12, 2)) / 100 END AS c_dec64,"
            << "         CASE WHEN i % 31 = 0 THEN NULL ELSE CAST((i - 2500) AS DECIMAL(24, 4)) / 10000 END AS c_dec128,"
            << "         CASE WHEN i % 13 = 0 THEN NULL WHEN i % 37 = 0 THEN '' ELSE 'val_' || CAST(i % 40 AS VARCHAR) || '_' || CAST(i AS VARCHAR) END AS c_str,"
            << "         CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 2 = 0) END AS c_bool,"
            << "         CASE WHEN i % 41 = 0 THEN NULL ELSE CAST(i % 100 AS FLOAT) * 0.5::FLOAT END AS c_f32,"
            << "         CASE WHEN i % 43 = 0 THEN NULL ELSE TIMESTAMP '2024-01-01 00:00:00' + to_seconds(i) END AS c_ts"
            << "  FROM range(0, 6144) AS t(i)"
            << ") TO '" << pq_path << "' (FORMAT PARQUET, " << cases[ci].copy_opts << ");";
        auto gen_res = con.Query(gen.str());
        CHECK_TRUE(!gen_res->HasError(),
                   std::string("generate ") + cases[ci].name + ": " +
                       (gen_res->HasError() ? gen_res->GetError() : ""));

        // 1. Full scan parity + GPU codec check
        {
            const std::string fn = (ci == 1u) ? "parquet_scan" : "read_parquet";
            const std::string sql = "SELECT * FROM " + fn + "('" + pq_path + "')";
            DirectStorageScanSpec spec;
            StorageBackendKind probe_backend = StorageBackendKind::DUCKDB;
            std::string err;
            CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, probe_backend, err),
                       std::string(cases[ci].name) + " full CaptureSpec failed: " + err);
            CHECK_TRUE(probe_backend == StorageBackendKind::PARQUET, "probe backend == PARQUET");

            TenzzaStorageStatsState stats_state;
            ScopedStorageStatsContext scoped(&stats_state);
            ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
            DirectStorageScanTelemetry tel;
            CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
                       std::string(cases[ci].name) + " full ScanDirect failed: " + err);

            CHECK_TRUE(tel.backend == StorageBackendKind::PARQUET, "telemetry backend == PARQUET");
            CHECK_TRUE(tel.rg_pruned == 0ULL, "full scan rg_pruned == 0");
            CHECK_TRUE(tel.rg_loaded == 3ULL, "full scan rg_loaded == 3");
            CHECK_TRUE(tel.compressed_segs_loaded >= 30ULL, "full scan compressed_segs_loaded >= 30");
            CHECK_TRUE(tel.rows_emitted == 6144ULL, "full scan rows_emitted == 6144");
            CHECK_TRUE(tel.used_gpu_codec == cases[ci].expect_gpu_codec,
                       std::string(cases[ci].name) + " used_gpu_codec mismatch");
            if (cases[ci].expect_gpu_codec) {
                CHECK_TRUE(tel.gpu_decompressed_pages > 0ULL,
                           std::string(cases[ci].name) + " gpu_decompressed_pages > 0");
            } else {
                CHECK_TRUE(tel.gpu_decompressed_pages == 0ULL,
                           std::string(cases[ci].name) + " gpu_decompressed_pages == 0");
            }

            const StorageStatsSnapshot snap = GetStorageStatsSnapshotForState(&stats_state);
            CHECK_TRUE(snap.storage_backend == "parquet", "stats storage_backend == parquet");
            CHECK_TRUE(snap.rg_loaded == 3, "stats rg_loaded == 3");
            CHECK_TRUE(snap.rg_pruned == 0, "stats rg_pruned == 0");
            CHECK_TRUE(snap.compressed_segs_loaded >= 30, "stats compressed_segs_loaded >= 30");

            AssertOracleParity(con, sql, out_coll, std::string("ParquetFull_") + cases[ci].name);
        }

        // 2. ZoneMap Row-Group Pruning + Projection Pushdown (filter col c_id NOT projected!)
        {
            const std::string sql =
                "SELECT c_dec64, c_str, c_dt, c_f64 FROM read_parquet('" + pq_path +
                "') WHERE c_id >= 4500 AND c_id < 5500";
            DirectStorageScanSpec spec;
            StorageBackendKind probe_backend = StorageBackendKind::DUCKDB;
            std::string err;
            CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, probe_backend, err),
                       std::string(cases[ci].name) + " pruned CaptureSpec failed: " + err);
            CHECK_TRUE(spec.table_filters && !spec.table_filters->filters.empty(),
                       std::string(cases[ci].name) + " Optimizer pushed table_filters onto LogicalGet");

            TenzzaStorageStatsState stats_state;
            ScopedStorageStatsContext scoped(&stats_state);
            ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
            DirectStorageScanTelemetry tel;
            CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
                       std::string(cases[ci].name) + " pruned ScanDirect failed: " + err);

            CHECK_TRUE(tel.rg_pruned == 2ULL,
                       std::string(cases[ci].name) + " expected rg_pruned==2, got " +
                           std::to_string(tel.rg_pruned));
            CHECK_TRUE(tel.rg_loaded == 1ULL,
                       std::string(cases[ci].name) + " expected rg_loaded==1, got " +
                           std::to_string(tel.rg_loaded));
            CHECK_TRUE(tel.rows_emitted == 1000ULL,
                       std::string(cases[ci].name) + " expected 1000 surviving rows, got " +
                           std::to_string(tel.rows_emitted));
            CHECK_TRUE(tel.used_gpu_codec == cases[ci].expect_gpu_codec,
                       std::string(cases[ci].name) + " pruned used_gpu_codec mismatch");

            const StorageStatsSnapshot snap = GetStorageStatsSnapshotForState(&stats_state);
            CHECK_TRUE(snap.storage_backend == "parquet", "pruned stats backend == parquet");
            CHECK_TRUE(snap.rg_pruned == 2, "pruned stats rg_pruned == 2");
            CHECK_TRUE(snap.rg_loaded == 1, "pruned stats rg_loaded == 1");

            AssertOracleParity(con, sql, out_coll, std::string("ParquetPruned_") + cases[ci].name);
        }

        // 3. Compound filters: IN + IS NOT NULL + OR (verifying sound pruning & row semantics)
        {
            const std::string sql =
                "SELECT c_id, c_i64, c_str FROM read_parquet('" + pq_path +
                "') WHERE (c_id IN (4100, 4200, 5000, 6000)) AND c_i64 IS NOT NULL";
            DirectStorageScanSpec spec;
            StorageBackendKind probe_backend = StorageBackendKind::DUCKDB;
            std::string err;
            CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, probe_backend, err),
                       std::string(cases[ci].name) + " IN CaptureSpec failed: " + err);

            ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
            DirectStorageScanTelemetry tel;
            CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
                       std::string(cases[ci].name) + " IN ScanDirect failed: " + err);
            CHECK_TRUE(tel.rg_pruned >= 2ULL,
                       std::string(cases[ci].name) + " IN filter should prune RG 0 and RG 1");
            AssertOracleParity(con, sql, out_coll, std::string("ParquetIn_") + cases[ci].name);
        }

        // 4. Verify connection-level tenzza_storage_stats() SQL view when caller does not bind a scope
        if (ci == 0u) {
            const std::string sql =
                "SELECT c_id FROM read_parquet('" + pq_path + "') WHERE c_id >= 4096";
            DirectStorageScanSpec spec;
            StorageBackendKind probe_backend = StorageBackendKind::DUCKDB;
            std::string err;
            CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, probe_backend, err),
                       "tenzza_storage_stats capture failed: " + err);
            auto hook_state = GetOrCreateTenzzaState(*con.context);
            hook_state->GetOrCreateStorageStatsState()->ResetPerQuery();

            ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
            DirectStorageScanTelemetry tel;
            CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
                       "tenzza_storage_stats scan failed: " + err);
            auto st_res = con.Query("SELECT rg_pruned, rg_loaded, compressed_segs_loaded, "
                                    "storage_backend, io_transport FROM tenzza_storage_stats()");
            CHECK_TRUE(!st_res->HasError(), "tenzza_storage_stats() SQL query succeeded");
            if (!st_res->HasError()) {
                CHECK_TRUE(st_res->GetValue(0, 0).GetValue<int64_t>() == 2,
                           "tenzza_storage_stats rg_pruned == 2");
                CHECK_TRUE(st_res->GetValue(1, 0).GetValue<int64_t>() == 1,
                           "tenzza_storage_stats rg_loaded == 1");
                CHECK_TRUE(st_res->GetValue(2, 0).GetValue<int64_t>() >= 1,
                           "tenzza_storage_stats compressed_segs_loaded >= 1");
                CHECK_TRUE(st_res->GetValue(3, 0).ToString() == "parquet",
                           "tenzza_storage_stats storage_backend == parquet");
                CHECK_TRUE(!st_res->GetValue(4, 0).ToString().empty(),
                           "tenzza_storage_stats io_transport non-empty");
            }
        }
    }

    // 4b. Parquet V2 (DATA_PAGE_V2 + DELTA_BINARY_PACKED + SNAPPY GPU decompression)
    {
        const std::string v2_path = tmp_dir + "/direct_SNAPPY_V2_int.parquet";
        std::ostringstream gen_v2;
        gen_v2 << "COPY ("
               << "  SELECT CAST(i AS INTEGER) AS c_id,"
               << "         CASE WHEN i % 17 = 0 THEN NULL ELSE CAST(i * 1000 - 50000 AS BIGINT) END AS c_i64,"
               << "         CASE WHEN i % 23 = 0 THEN NULL ELSE DATE '2020-01-01' + CAST(i % 1500 AS INTEGER) END AS c_dt,"
               << "         CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 2 = 0) END AS c_bool"
               << "  FROM range(0, 6144) AS t(i)"
               << ") TO '" << v2_path
               << "' (FORMAT PARQUET, COMPRESSION SNAPPY, PARQUET_VERSION V2, ROW_GROUP_SIZE 2048);";
        auto r = con.Query(gen_v2.str());
        CHECK_TRUE(!r->HasError(), "generate SNAPPY_V2_int: " + (r->HasError() ? r->GetError() : ""));

        const std::string sql = "SELECT * FROM read_parquet('" + v2_path + "')";
        DirectStorageScanSpec spec;
        StorageBackendKind bk = StorageBackendKind::DUCKDB;
        std::string err;
        CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, bk, err), "V2 CaptureSpec: " + err);
        ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
        DirectStorageScanTelemetry tel;
        CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
                   "V2 ScanDirect: " + err);
        CHECK_TRUE(tel.used_gpu_codec && tel.gpu_decompressed_pages > 0ULL,
                   "V2 used GPU codec decompression");
        AssertOracleParity(con, sql, out_coll, "ParquetFull_SNAPPY_V2");
    }

    // 5. SELECT COUNT(*) / SELECT 1 on Parquet (COLUMN_IDENTIFIER_EMPTY + COLUMN_IDENTIFIER_ROW_ID + 0-col)
    {
        const std::string pq_path = tmp_dir + "/direct_SNAPPY_V1.parquet";
        // Note: DuckDB's Optimizer folds unfiltered `SELECT COUNT(*) FROM read_parquet(...)` into a
        // constant LogicalExpressionGet, whereas `SELECT 1 FROM read_parquet(...)` keeps LogicalGet
        // with `COLUMN_IDENTIFIER_EMPTY` (and `SELECT COUNT(*) ...` before CountStar folding also
        // uses LogicalGet with `COLUMN_IDENTIFIER_EMPTY`). Test BOTH!
        const std::string sql_const_proj = "SELECT 1 FROM read_parquet('" + pq_path + "')";
        DirectStorageScanSpec spec;
        StorageBackendKind probe_backend = StorageBackendKind::DUCKDB;
        std::string err;
        CHECK_TRUE(CaptureSpecFromSql(con, sql_const_proj, true, spec, probe_backend, err),
                   "COLUMN_IDENTIFIER_EMPTY CaptureSpec failed: " + err);
        CHECK_TRUE(!spec.column_ids.empty() && spec.column_ids[0].IsEmptyColumn(),
                   "Optimizer emitted COLUMN_IDENTIFIER_EMPTY for projection-free scan");

        ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
        DirectStorageScanTelemetry tel;
        CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
                   "COLUMN_IDENTIFIER_EMPTY ScanDirect failed: " + err);
        CHECK_TRUE(out_coll.Count() == 6144ULL,
                   "COLUMN_IDENTIFIER_EMPTY emitted exact 6144 rows, got " +
                       std::to_string(out_coll.Count()));
        CHECK_TRUE(tel.rows_emitted == 6144ULL, "telemetry rows_emitted == 6144");
        CHECK_TRUE(tel.compressed_segs_loaded == 0ULL,
                   "COUNT(*)/EMPTY decoded ZERO compressed segments (metadata-only!)");
        CHECK_TRUE(!tel.used_gpu_codec, "COUNT(*)/EMPTY avoided unnecessary page decompression");

        // Also test unoptimized SELECT COUNT(*) FROM read_parquet(...) directly
        DirectStorageScanSpec cnt_spec;
        CHECK_TRUE(CaptureSpecFromSql(con, "SELECT COUNT(*) FROM read_parquet('" + pq_path + "')",
                                      false, cnt_spec, probe_backend, err),
                   "COUNT(*) unoptimized CaptureSpec failed: " + err);
        ColumnDataCollection cnt_coll(Allocator::DefaultAllocator(), cnt_spec.output_types);
        DirectStorageScanTelemetry cnt_tel;
        CHECK_TRUE(ScanDirectExternalStorage(*con.context, cnt_spec, cnt_coll, cnt_tel, err),
                   "COUNT(*) unoptimized ScanDirect failed: " + err);
        CHECK_TRUE(cnt_coll.Count() == 6144ULL && cnt_tel.rows_emitted == 6144ULL,
                   "COUNT(*) unoptimized emitted exact 6144 rows");

        // Also verify COLUMN_IDENTIFIER_ROW_ID synthetic row-index emission (zero column reads)
        DirectStorageScanSpec rid_spec;
        rid_spec.function_name = spec.function_name;
        rid_spec.expected_backend = StorageBackendKind::PARQUET;
        rid_spec.bind_data = spec.bind_data->Copy();
        rid_spec.returned_types = spec.returned_types;
        rid_spec.names = spec.names;
        rid_spec.column_ids.push_back(ColumnIndex(COLUMN_IDENTIFIER_ROW_ID));
        rid_spec.output_types.push_back(LogicalType::BIGINT);
        ColumnDataCollection rid_coll(Allocator::DefaultAllocator(), rid_spec.output_types);
        DirectStorageScanTelemetry rid_tel;
        CHECK_TRUE(ScanDirectExternalStorage(*con.context, rid_spec, rid_coll, rid_tel, err),
                   "ROW_ID ScanDirect failed: " + err);
        CHECK_TRUE(rid_coll.Count() == 6144ULL && rid_tel.compressed_segs_loaded == 0ULL,
                   "ROW_ID emitted 6144 rows with 0 compressed segments decoded");

        // Also verify 0-column output collection with empty column_ids
        spec.column_ids.clear();
        spec.projection_ids.clear();
        spec.output_types.clear();
        vector<LogicalType> empty_types;
        ColumnDataCollection empty_coll(Allocator::DefaultAllocator(), empty_types);
        DirectStorageScanTelemetry tel0;
        CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, empty_coll, tel0, err),
                   "0-column COUNT(*) ScanDirect failed: " + err);
        CHECK_TRUE(empty_coll.Count() == 6144ULL, "0-column COUNT(*) emitted exact 6144 rows");
        CHECK_TRUE(tel0.compressed_segs_loaded == 0ULL, "0-column COUNT(*) loaded 0 segments");
    }

    std::cout << "[PASS] Parquet SNAPPY/LZ4/UNCOMPRESSED/V2 GPU decompression, ZoneMap pruning, COUNT(*)"
              << std::endl;
}

void TestVortexDirectScanParity() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    const std::string fixture = ResolveVortexFixturePath();
    CHECK_TRUE(FileExists(fixture), "Vortex fixture exists at: " + fixture);
    if (!FileExists(fixture)) {
        return;
    }

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    EnsureExtensionFunctionsRegistered(con);

    // 1. Full scan of sample_fastlanes_fsst.vortex -> exact Oracle parity vs read_vortex()
    const std::string sql = "SELECT * FROM read_vortex('" + fixture + "')";
    DirectStorageScanSpec spec;
    StorageBackendKind probe_backend = StorageBackendKind::DUCKDB;
    std::string err;
    CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, probe_backend, err),
               "Vortex CaptureSpec failed: " + err);
    CHECK_TRUE(probe_backend == StorageBackendKind::VORTEX, "Vortex probe backend == VORTEX");

    TenzzaStorageStatsState stats_state;
    ScopedStorageStatsContext scoped(&stats_state);
    ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
    DirectStorageScanTelemetry tel;
    CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
               "Vortex ScanDirect failed: " + err);

    CHECK_TRUE(tel.backend == StorageBackendKind::VORTEX, "Vortex telemetry backend == VORTEX");
    CHECK_TRUE(tel.rg_loaded >= 1ULL, "Vortex rg_loaded >= 1");
    CHECK_TRUE(tel.compressed_segs_loaded >= 8ULL, "Vortex compressed_segs_loaded >= 8");
    CHECK_TRUE(tel.rows_emitted == 4096ULL, "Vortex rows_emitted == 4096");

    const StorageStatsSnapshot snap = GetStorageStatsSnapshotForState(&stats_state);
    CHECK_TRUE(snap.storage_backend == "vortex", "Vortex stats storage_backend == vortex");
    CHECK_TRUE(snap.rg_loaded >= 1, "Vortex stats rg_loaded >= 1");
    CHECK_TRUE(snap.compressed_segs_loaded >= 8, "Vortex stats compressed_segs_loaded >= 8");

    AssertOracleParity(con, sql, out_coll, "VortexFull");

    // 2. Filtered + projected scan on Vortex (manual table_filters + projection_ids + vortex_scan alias)
    {
        DirectStorageScanSpec fspec;
        fspec.function_name = "vortex_scan";
        fspec.expected_backend = StorageBackendKind::VORTEX;
        fspec.bind_data = spec.bind_data->Copy(); // tests CapturedDirectStorageBindData::Copy()!
        fspec.returned_types = spec.returned_types;
        fspec.names = spec.names;
        fspec.column_ids.push_back(ColumnIndex(0)); // row_id
        fspec.column_ids.push_back(ColumnIndex(3)); // url (FSST)
        fspec.column_ids.push_back(ColumnIndex(4)); // tag (Dict+FSST)
        fspec.column_ids.push_back(ColumnIndex(7)); // is_active (Bool)
        fspec.projection_ids.push_back(0);
        fspec.projection_ids.push_back(1);
        fspec.projection_ids.push_back(2);
        fspec.output_types.push_back(spec.returned_types[0]);
        fspec.output_types.push_back(spec.returned_types[3]);
        fspec.output_types.push_back(spec.returned_types[4]);
        fspec.table_filters = make_uniq<TableFilterSet>();
        fspec.table_filters->PushFilter(
            ColumnIndex(0), make_uniq<ConstantFilter>(ExpressionType::COMPARE_GREATERTHANOREQUALTO,
                                                      Value::INTEGER(3000)));
        fspec.table_filters->PushFilter(
            ColumnIndex(7),
            make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, Value::BOOLEAN(true)));

        ColumnDataCollection fcoll(Allocator::DefaultAllocator(), fspec.output_types);
        DirectStorageScanTelemetry ftel;
        CHECK_TRUE(ScanDirectExternalStorage(*con.context, fspec, fcoll, ftel, err),
                   "Vortex filtered/vortex_scan ScanDirect failed: " + err);
        CHECK_TRUE(ftel.backend == StorageBackendKind::VORTEX, "vortex_scan backend == VORTEX");
        AssertOracleParity(con,
                           "SELECT row_id, url, tag FROM read_vortex('" + fixture +
                               "') WHERE row_id >= 3000 AND is_active = true",
                           fcoll, "VortexFiltered");
    }

    std::cout << "[PASS] Vortex FastLanes+FSST+Dict+ALP+RunEnd+Bool exact Oracle parity & telemetry"
              << std::endl;
}

void TestFailClosedGuards(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    EnsureExtensionFunctionsRegistered(con);

    // 1. IsDirectExternalStorageGet rejects non-external scans and disallowed LogicalGet options
    {
        con.BeginTransaction();
        auto plan = PlanSql(con, "SELECT * FROM range(0, 10)", true);
        LogicalGet *get = FindFirstLogicalGet(plan.get());
        CHECK_TRUE(get != nullptr && !IsDirectExternalStorageGet(*get),
                   "IsDirectExternalStorageGet rejects range()");
        con.Rollback();
    }
    {
        TableFunction pq_fn("read_parquet", {LogicalType::VARCHAR}, nullptr, nullptr);
        vector<LogicalType> types(1, LogicalType::INTEGER);
        vector<string> names(1, "id");
        LogicalGet g(0, pq_fn, nullptr, types, names);
        CHECK_TRUE(IsDirectExternalStorageGet(g), "baseline read_parquet LogicalGet accepted");

        g.dynamic_filters = make_shared_ptr<DynamicTableFilterSet>();
        CHECK_TRUE(!IsDirectExternalStorageGet(g), "rejects dynamic_filters != nullptr");
        g.dynamic_filters.reset();

        g.extra_info.file_filters = "k = 1";
        CHECK_TRUE(!IsDirectExternalStorageGet(g), "rejects non-empty file_filters");
        g.extra_info.file_filters.clear();

        g.projected_input.push_back(0);
        CHECK_TRUE(!IsDirectExternalStorageGet(g), "rejects non-empty projected_input");
        g.projected_input.clear();
    }

    // 2. Encrypted Parquet (PARE magic) & corrupt Parquet fail closed
    {
        const std::string pare_path = tmp_dir + "/encrypted_pare.parquet";
        std::ofstream ofs(pare_path.c_str(), std::ios::binary);
        const char pare[16] = {'P', 'A', 'R', 'E', 0, 0, 0, 0, 0, 0, 0, 0, 'P', 'A', 'R', 'E'};
        ofs.write(pare, sizeof(pare));
        ofs.close();

        // Synthetic encrypted Parquet (encryption_config named parameter) fails closed
        {
            TableFunction pq_fn("read_parquet", {LogicalType::VARCHAR}, nullptr, nullptr);
            vector<LogicalType> pq_types(1, LogicalType::INTEGER);
            vector<string> pq_names(1, "id");
            LogicalGet enc_get(0, pq_fn, nullptr, pq_types, pq_names);
            enc_get.named_parameters["encryption_config"] = Value("dummy_key");
            enc_get.AddColumnId(0);
            StorageBackendKind enc_bk = StorageBackendKind::DUCKDB;
            std::string enc_reason;
            CHECK_TRUE(!CanOpenDirectExternalStorage(*con.context, enc_get, enc_bk, enc_reason) &&
                           !enc_reason.empty(),
                       "encrypted parquet (encryption_config) fails closed with reason");
        }

        // Also verify PARE magic file fails closed directly via StorageSourceFactory
        {
            std::string pare_err;
            auto pare_src = StorageSourceFactory::CreateFromFilePath(*con.context, pare_path, &pare_err);
            CHECK_TRUE(!pare_src && !pare_err.empty(),
                       "encrypted PARE parquet file fails closed with reason");
        }
        const std::string bad_vx = tmp_dir + "/corrupt.vortex";
        std::ofstream vofs(bad_vx.c_str(), std::ios::binary);
        const char bad_bytes[24] = "NOT_A_VALID_VORTEX_FILE";
        vofs.write(bad_bytes, sizeof(bad_bytes));
        vofs.close();

        TableFunction vx_fn("read_vortex", {LogicalType::VARCHAR}, nullptr, nullptr);
        vector<LogicalType> types(1, LogicalType::INTEGER);
        vector<string> names(1, "id");
        LogicalGet bad_get(0, vx_fn, nullptr, types, names);
        bad_get.parameters.push_back(Value(bad_vx));
        bad_get.AddColumnId(0);

        StorageBackendKind bk = StorageBackendKind::DUCKDB;
        std::string reason;
        CHECK_TRUE(!CanOpenDirectExternalStorage(*con.context, bad_get, bk, reason) && !reason.empty(),
                   "corrupt .vortex fails closed in CanOpenDirectExternalStorage");

        DirectStorageScanSpec bad_spec;
        CHECK_TRUE(CaptureDirectStorageScanSpec(bad_get, bad_spec, reason),
                   "CaptureDirectStorageScanSpec captures path for deferred fail-closed check");
        ColumnDataCollection out_coll(Allocator::DefaultAllocator(), types);
        DirectStorageScanTelemetry tel;
        reason.clear();
        CHECK_TRUE(!ScanDirectExternalStorage(*con.context, bad_spec, out_coll, tel, reason) &&
                       !reason.empty(),
                   "corrupt .vortex fails closed in ScanDirectExternalStorage with reason");

        // Remote s3:// URI fails closed
        LogicalGet s3_get(0, vx_fn, nullptr, types, names);
        s3_get.parameters.push_back(Value("s3://bucket/data.vortex"));
        s3_get.AddColumnId(0);
        reason.clear();
        CHECK_TRUE(!CanOpenDirectExternalStorage(*con.context, s3_get, bk, reason) && !reason.empty(),
                   "remote s3:// .vortex fails closed");
    }

    // 3. Nested Parquet column, multi-file Parquet, virtual filename=true, and unsupported ZSTD codec
    {
        const std::string nested_pq = tmp_dir + "/nested.parquet";
        CHECK_TRUE(!con.Query("COPY (SELECT [1, 2, 3] AS arr FROM range(0, 64)) TO '" + nested_pq +
                              "' (FORMAT PARQUET);")
                        ->HasError(),
                   "generate nested parquet");
        DirectStorageScanSpec spec;
        StorageBackendKind bk = StorageBackendKind::DUCKDB;
        std::string reason;
        CHECK_TRUE(!CaptureSpecFromSql(con, "SELECT * FROM read_parquet('" + nested_pq + "')",
                                       true, spec, bk, reason) &&
                       !reason.empty(),
                   "nested LIST parquet fails closed with reason");

        const std::string flat_pq = tmp_dir + "/direct_SNAPPY_V1.parquet";
        reason.clear();
        CHECK_TRUE(!CaptureSpecFromSql(con,
                                       "SELECT c_id, filename FROM read_parquet('" + flat_pq +
                                           "', filename=true)",
                                       true, spec, bk, reason) &&
                       !reason.empty(),
                   "filename=true parquet fails closed with reason");

        // ZSTD fails closed cleanly when active GPU codec probe does not expose TENZZA_CODEC_CAP_ZSTD
        const PrimitivesApiTable &api = GetPrimitivesApi();
        const bool gpu_has_zstd =
            api.HasGpuCodecApi() &&
            ((api.gpu_codec_probe() & static_cast<uint32_t>(TENZZA_CODEC_CAP_ZSTD)) != 0u);
        if (!gpu_has_zstd) {
            const std::string zstd_pq = tmp_dir + "/zstd_unsupported.parquet";
            CHECK_TRUE(!con.Query("COPY (SELECT CAST(i AS INTEGER) AS c_id FROM range(0, 512) AS t(i)) TO '" +
                                  zstd_pq + "' (FORMAT PARQUET, COMPRESSION ZSTD);")
                            ->HasError(),
                       "generate zstd parquet");
            DirectStorageScanSpec zspec;
            reason.clear();
            CHECK_TRUE(!CaptureSpecFromSql(con, "SELECT * FROM read_parquet('" + zstd_pq + "')",
                                           true, zspec, bk, reason) &&
                           !reason.empty(),
                       "ZSTD fails closed at plan-time codec probe without GPU ZSTD support");
            reason.clear();
            CHECK_TRUE(CaptureSpecFromSql(con, "SELECT * FROM read_parquet('" + zstd_pq + "')",
                                          true, zspec, bk, reason, true),
                       "ZSTD scan spec captures metadata cleanly for scan-time guard check");
            ColumnDataCollection zcoll(Allocator::DefaultAllocator(), zspec.output_types);
            DirectStorageScanTelemetry ztel;
            reason.clear();
            CHECK_TRUE(!ScanDirectExternalStorage(*con.context, zspec, zcoll, ztel, reason) &&
                           !reason.empty(),
                       "ZSTD fails closed cleanly without GPU ZSTD codec support");
        }
    }

    std::cout << "[PASS] Fail-closed guards (corrupt/remote/nested/virtual/unsupported codec)"
              << std::endl;
}

void TestEngineLoadedProcessMaps() {
#ifdef __linux__
    std::ifstream maps("/proc/self/maps");
    CHECK_TRUE(maps.good(), "opened /proc/self/maps");
    std::string line;
    bool found_engine = false;
    while (std::getline(maps, line)) {
        if (line.find("libtenzza_engine.so") != std::string::npos) {
            found_engine = true;
        }
    }
    CHECK_TRUE(found_engine, "libtenzza_engine.so MUST be loaded in /proc/self/maps");
    std::cout << "[PASS] Native engine isolation verified in /proc/self/maps "
                 "(libtenzza_engine.so=LOADED)"
              << std::endl;
#endif
}

} // namespace

void TestZeroBounceGpuResidentScanAndMultiFile(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    EnsureExtensionFunctionsRegistered(con);

    // 1. Multi-file + Hive + union_by_name direct scans
    const std::string hdir1 = tmp_dir + "/mf_hive/region=us";
    const std::string hdir2 = tmp_dir + "/mf_hive/region=eu";
    CHECK_TRUE(::mkdir((tmp_dir + "/mf_hive").c_str(), 0755) == 0, "mkdir mf_hive");
    CHECK_TRUE(::mkdir(hdir1.c_str(), 0755) == 0, "mkdir mf_hive/region=us");
    CHECK_TRUE(::mkdir(hdir2.c_str(), 0755) == 0, "mkdir mf_hive/region=eu");

    const std::string f_us = hdir1 + "/part0.parquet";
    const std::string f_eu = hdir2 + "/part1.parquet";
    CHECK_TRUE(!con.Query("COPY (SELECT CAST(i AS BIGINT) AS id, "
                          "'cat_' || CAST(i % 7 AS VARCHAR) AS cat, "
                          "CASE WHEN i % 5 = 0 THEN NULL ELSE CAST(i * 1.5 AS DOUBLE) END AS amt, "
                          "'payload_' || repeat('x', 40) || '_' || CAST(i AS VARCHAR) AS wide_txt "
                          "FROM range(0, 4096) t(i)) TO '" + f_us +
                          "' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 2048);")
                    ->HasError(),
               "generate f_us parquet");
    CHECK_TRUE(!con.Query("COPY (SELECT CAST(4096 + i AS BIGINT) AS id, "
                          "'cat_' || CAST(i % 5 AS VARCHAR) AS cat, "
                          "CAST(i * 2.0 AS DOUBLE) AS amt, "
                          "CAST(i AS INTEGER) AS extra_col "
                          "FROM range(0, 2048) t(i)) TO '" + f_eu +
                          "' (FORMAT PARQUET, COMPRESSION LZ4, ROW_GROUP_SIZE 1024);")
                    ->HasError(),
               "generate f_eu parquet");

    // 1a. Multi-file + union_by_name + hive_partitioning via ScanDirectExternalStorage
    {
        const std::string sql =
            "SELECT id, cat, amt, extra_col, region FROM read_parquet(['" + f_us + "', '" + f_eu +
            "'], hive_partitioning=true, union_by_name=true) WHERE id >= 3000 AND id < 5000";
        DirectStorageScanSpec spec;
        StorageBackendKind bk = StorageBackendKind::DUCKDB;
        std::string err;
        CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, bk, err),
                   "multi-file hive+union CaptureSpec failed: " + err);
        CHECK_TRUE(bk == StorageBackendKind::PARQUET, "multi-file backend == PARQUET");

        ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
        DirectStorageScanTelemetry tel;
        CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
                   "multi-file hive+union ScanDirect failed: " + err);
        CHECK_TRUE(tel.rg_pruned >= 1ULL, "multi-file ZoneMap pruned >= 1 RG");
        CHECK_TRUE(tel.rows_emitted == 2000ULL, "multi-file emitted 2000 rows");
        AssertOracleParity(con, sql, out_coll, "MultiFileHiveUnion");
    }

    // 2. End-to-end Zero-Bounce GPU-Resident Scan (ScanDirectExternalStorageToDeviceTable)
    const LakehouseGpuApiTable &lapi = GetLakehouseGpuApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.HasCorePrimitives() && lapi.HasParquetDecodeApi()) {
        // 2a. Single-RG RLE_DICTIONARY VARCHAR preserves TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT
        //     and matches DuckDB CPU row-for-row with zero host decode bounce!
        const std::string sql =
            "SELECT id, cat, amt, wide_txt FROM read_parquet('" + f_us + "') WHERE id >= 2048";
        DirectStorageScanSpec spec;
        StorageBackendKind bk = StorageBackendKind::DUCKDB;
        std::string err;
        CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, bk, err),
                   "GPU-resident CaptureSpec failed: " + err);

        ExecNode scan_node;
        scan_node.kind = ExecNodeKind::DIRECT_STORAGE_SCAN;
        scan_node.direct_storage = std::move(spec);
        scan_node.output_types = scan_node.direct_storage.output_types;
        for (idx_t c = 0; c < scan_node.output_types.size(); ++c) {
            scan_node.output_bindings.push_back(ColumnBinding(0, c));
        }

        ThreadContext thread_ctx(*con.context);
        ExecutionContext exec_ctx(*con.context, thread_ctx, nullptr);
        ExecutionStats exec_stats;
        ExecRuntimeState rt(exec_ctx, 0, std::string(), exec_stats, nullptr);

        DeviceTable dev_tbl;
        DirectStorageScanTelemetry gpu_tel;
        std::string gpu_err;
        CHECK_TRUE(ScanDirectExternalStorageToDeviceTable(rt, scan_node, dev_tbl, &gpu_tel,
                                                          &gpu_err),
                   "ScanDirectExternalStorageToDeviceTable failed: " + gpu_err);
        CHECK_TRUE(gpu_tel.used_gpu_resident_decode, "used_gpu_resident_decode == true");
        CHECK_TRUE(gpu_tel.rg_pruned == 1ULL && gpu_tel.rg_loaded == 1ULL,
                   "GPU-resident pruned RG0 and loaded RG1");
        CHECK_TRUE(dev_tbl.row_count == 2048ULL, "GPU-resident row_count == 2048");
        CHECK_TRUE(dev_tbl.columns.size() == 4u, "GPU-resident columns == 4");
        if (dev_tbl.columns.size() >= 2u) {
            CHECK_TRUE(dev_tbl.columns[1].IsTransientDict() && dev_tbl.columns[1].dict_is_canonical,
                       "RLE_DICTIONARY VARCHAR emitted canonical VARCHAR_DICT_TRANSIENT on GPU");
        }
        ColumnDataCollection gpu_coll(Allocator::DefaultAllocator(), scan_node.output_types);
        DownloadTableToCollection(*con.context, dev_tbl, 0, gpu_coll);
        AssertOracleParity(con, sql, gpu_coll, "GpuResidentZeroBounceDict");

        // 2b. Filter-First two-phase RG skipping: selective filter skips Stage-2 wide_txt
        //     on 0-survivor RG where ZoneMap did not prune!
        const std::string ff_sql =
            "SELECT id, wide_txt FROM read_parquet('" + f_us +
            "') WHERE id >= 100 AND id <= 3000 AND amt = 2.25";
        DirectStorageScanSpec ff_spec;
        CHECK_TRUE(CaptureSpecFromSql(con, ff_sql, true, ff_spec, bk, err),
                   "Filter-first CaptureSpec failed: " + err);
        ExecNode ff_node;
        ff_node.kind = ExecNodeKind::DIRECT_STORAGE_SCAN;
        ff_node.direct_storage = std::move(ff_spec);
        ff_node.output_types = ff_node.direct_storage.output_types;
        for (idx_t c = 0; c < ff_node.output_types.size(); ++c) {
            ff_node.output_bindings.push_back(ColumnBinding(0, c));
        }
        DeviceTable ff_tbl;
        DirectStorageScanTelemetry ff_tel;
        CHECK_TRUE(ScanDirectExternalStorageToDeviceTable(rt, ff_node, ff_tbl, &ff_tel, &gpu_err),
                   "Filter-first GPU-resident scan failed: " + gpu_err);
        CHECK_TRUE(ff_tbl.row_count == 0ULL, "Filter-first 0 surviving rows");
        CHECK_TRUE(ff_tel.compressed_segs_loaded <= 4ULL,
                   "Filter-first skipped Stage-2 wide_txt segments on 0-survivor RGs");
    }

    // 3. Vortex ZoneMap pruning via direct table_filters
    {
        const std::string fixture = ResolveVortexFixturePath();
        if (FileExists(fixture)) {
            DirectStorageScanSpec vspec;
            StorageBackendKind vbk = StorageBackendKind::DUCKDB;
            std::string verr;
            CHECK_TRUE(CaptureSpecFromSql(con, "SELECT row_id FROM read_vortex('" + fixture + "')",
                                          true, vspec, vbk, verr),
                       "Vortex ZoneMap CaptureSpec failed: " + verr);
            vspec.table_filters = make_uniq<TableFilterSet>();
            vspec.table_filters->PushFilter(
                ColumnIndex(0),
                make_uniq<ConstantFilter>(ExpressionType::COMPARE_GREATERTHAN,
                                          Value::INTEGER(999999)));
            TenzzaStorageStatsState vst;
            ScopedStorageStatsContext vscoped(&vst);
            ColumnDataCollection vcoll(Allocator::DefaultAllocator(), vspec.output_types);
            DirectStorageScanTelemetry vtel;
            CHECK_TRUE(ScanDirectExternalStorage(*con.context, vspec, vcoll, vtel, verr),
                       "Vortex ZoneMap pruned ScanDirect failed: " + verr);
            CHECK_TRUE(vtel.rg_pruned >= 1ULL && vtel.rg_loaded == 0ULL && vcoll.Count() == 0ULL,
                       "Vortex ZoneMap pruned out-of-range block with 0 loads");
        }
    }

    std::cout << "[PASS] Zero-bounce GPU-resident Parquet scan, Filter-First RG skip, "
                 "multi-file/Hive/union & Vortex ZoneMap pruning"
              << std::endl;
}

void TestTzdbFilteredNotNullAndSpanBitmask(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    // 1. Direct GPU verification of BuildCompactSpanBitmaskOnGpu across all boundary shapes
    //    plus sequential calls verifying bounded thread_local buffer reuse leaves 0 stale bits.
    {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CHECK_TRUE(papi.HasDeviceMemoryApi(), "P0-5 bitmask test requires GPU device memory API");
        if (papi.HasDeviceMemoryApi()) {
            auto check_bitmask = [&](const std::string &label,
                                     const std::vector<std::pair<uint64_t, uint64_t>> &spans,
                                     uint64_t total_rows) {
                DeviceBuffer d_bits =
                    pruner_helpers::BuildCompactSpanBitmaskOnGpu(spans, total_rows, 0);
                const uint64_t words = BitmaskWordCount(total_rows);
                if (total_rows == 0ULL || words == 0ULL) {
                    CHECK_TRUE(d_bits.Empty(), label + ": empty bitmask for 0 rows");
                    return;
                }
                std::vector<uint64_t> expected(static_cast<size_t>(words), 0ULL);
                for (size_t s = 0u; s < spans.size(); ++s) {
                    const uint64_t lo = spans[s].first;
                    const uint64_t len = spans[s].second;
                    if (len == 0ULL || lo >= total_rows) continue;
                    const uint64_t hi = (len > total_rows - lo) ? total_rows : (lo + len);
                    for (uint64_t r = lo; r < hi; ++r) {
                        expected[static_cast<size_t>(r >> 6u)] |= (1ULL << (r & 63ULL));
                    }
                }
                std::vector<uint64_t> actual(static_cast<size_t>(words), 0xAAAAAAAAAAAAAAAAULL);
                CheckPrimStatus(
                    papi.memcpy_d2h(actual.data(), d_bits.Data(), words * sizeof(uint64_t), 0),
                    "TestSpanBitmask:d2h");
                bool match = (actual == expected);
                if (!match) {
                    for (size_t w = 0u; w < expected.size(); ++w) {
                        if (actual[w] != expected[w]) {
                            std::ostringstream oss;
                            oss << label << ": word[" << w << "] mismatch actual=0x" << std::hex
                                << actual[w] << " expected=0x" << expected[w];
                            CHECK_TRUE(false, oss.str());
                            break;
                        }
                    }
                } else {
                    CHECK_TRUE(true, label);
                }
            };

            const uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            check_bitmask("zero_rows_empty", {}, 0ULL);
            check_bitmask("zero_rows_nonempty_span", {{0ULL, 10ULL}}, 0ULL);
            check_bitmask("empty_spans_130", {}, 130ULL);
            check_bitmask("zero_len_and_oob_spans", {{0ULL, 0ULL}, {130ULL, 10ULL}, {999ULL, 5ULL}}, 130ULL);
            check_bitmask("w64_exact_single_word", {{0ULL, 64ULL}}, 64ULL);
            check_bitmask("w64_inside_100", {{0ULL, 64ULL}}, 100ULL);
            check_bitmask("b_hi_63_partial_and_second_word", {{5ULL, 59ULL}, {64ULL, 64ULL}}, 130ULL);
            check_bitmask("overflow_u64_max_clamp", {{60ULL, kMaxU64}}, 130ULL);
            check_bitmask("cross_word_63_65", {{63ULL, 2ULL}}, 130ULL);
            check_bitmask("multi_word_63_193", {{63ULL, 130ULL}}, 250ULL);
            check_bitmask("overlapping_unsorted_tail_zero",
                          {{190ULL, 20ULL}, {10ULL, 100ULL}, {50ULL, 90ULL}, {0ULL, 1ULL},
                           {195ULL, 500ULL}, {10ULL, 0ULL}},
                          205ULL);
            // Hammer sequential thread_local buffer reuse: all-ones large -> sparse -> smaller.
            check_bitmask("tl_reuse_dense_4099", {{0ULL, 4099ULL}}, 4099ULL);
            check_bitmask("tl_reuse_sparse_after_dense", {{2048ULL, 1ULL}}, 4099ULL);
            check_bitmask("tl_reuse_smaller_after_large", {{3ULL, 2ULL}}, 70ULL);
        }
    }

    // 2. Direct GPU verification of EnsureGpuTzdbFixedCompColumnFiltered across NOT-NULL
    //    (INT32, INT64, UINT64, FLOAT, DOUBLE) and nullable (mixed-NULL RG + all-NULL RG)
    //    .tzdb fixed columns, plus full-column cache isolation.
    {
        const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
        CHECK_TRUE(store != nullptr, "P0-5 filtered loader test requires GpuColumnStore API");
        if (!store) return;

        DBConfig cfg;
        cfg.options.maximum_threads = 1;
        DuckDB db(nullptr, &cfg);
        Connection con(db);

        const std::string tzdb_path = tmp_dir + "/p05_filtered_fixed.tzdb";
        const uint32_t kRgRows = 4096u;
        const uint64_t kTotalRows = 4ULL * kRgRows;

        std::ostringstream copy_sql;
        copy_sql << "COPY (SELECT "
                 << "CAST(1000 + (i // 4096) * 500 + ((i % 4096) % 97) AS INTEGER) AS nn_i32, "
                 << "CAST(500000 + i AS BIGINT) AS nn_i64, "
                 << "CAST(9000000000000000000 + i AS UBIGINT) AS nn_u64, "
                 << "CAST(((i % 4096) % 127) * 0.5 + (i // 4096) + 0.25 AS FLOAT) AS nn_f32, "
                 << "CAST(((i % 4096) % 251) * 0.125 + (i // 4096) + 0.5 AS DOUBLE) AS nn_f64, "
                 << "CASE WHEN (i // 4096) = 2 THEN CAST(NULL AS INTEGER) "
                 << "     WHEN (i // 4096) = 1 AND (i % 4096) % 5 = 0 THEN CAST(NULL AS INTEGER) "
                 << "     WHEN (i // 4096) = 1 THEN CAST(200 + ((i % 4096) % 73) AS INTEGER) "
                 << "     ELSE CAST(100 + (i // 4096) * 100 + ((i % 4096) % 31) AS INTEGER) "
                 << "END AS nullable_i32 "
                 << "FROM range(" << kTotalRows << ") t(i)) TO '" << tzdb_path
                 << "' (FORMAT TENZZA, CODEC 'zstd', RG_SIZE " << kRgRows << ")";
        auto wr = con.Query(copy_sql.str());
        CHECK_TRUE(wr && !wr->HasError(),
                   "COPY FORMAT TENZZA 4-RG fixture failed: " + (wr ? wr->GetError() : "null"));

        std::string err;
        std::shared_ptr<TzdbTableHandle> tz = TzdbRegistry::Instance().OpenOrGet(tzdb_path, err);
        CHECK_TRUE(tz && tz->rg_count() == 4u && tz->total_rows() == kTotalRows,
                   "Opened 4-RG .tzdb fixture (rg_count=" +
                       std::to_string(tz ? tz->rg_count() : 0u) + ", total_rows=" +
                       std::to_string(tz ? tz->total_rows() : 0ULL) + "): " + err);
        if (!tz || tz->rg_count() != 4u) return;

        struct ColInfo {
            uint32_t cidx;
            LogicalType lt;
            TenzzaDType dt;
            bool is_nullable;
            const char *name;
        };
        const ColInfo cols[] = {
            {0u, LogicalType::INTEGER, TENZZA_DTYPE_I32, false, "nn_i32"},
            {1u, LogicalType::BIGINT, TENZZA_DTYPE_I64, false, "nn_i64"},
            {2u, LogicalType::UBIGINT, TENZZA_DTYPE_U64, false, "nn_u64"},
            {3u, LogicalType::FLOAT, TENZZA_DTYPE_F32, false, "nn_f32"},
            {4u, LogicalType::DOUBLE, TENZZA_DTYPE_F64, false, "nn_f64"},
            {5u, LogicalType::INTEGER, TENZZA_DTYPE_I32, true, "nullable_i32"},
        };

        auto expected_val_valid = [&](uint32_t cidx, uint32_t rg, uint32_t i, uint64_t &raw_out,
                                      bool &valid_out) {
            const uint64_t base = static_cast<uint64_t>(rg) * kRgRows;
            valid_out = true;
            raw_out = 0ULL;
            if (cidx == 0u) {
                int32_t v = static_cast<int32_t>(1000u + rg * 500u + (i % 97u));
                std::memcpy(&raw_out, &v, sizeof(v));
            } else if (cidx == 1u) {
                int64_t v = static_cast<int64_t>(500000ULL + base + i);
                std::memcpy(&raw_out, &v, sizeof(v));
            } else if (cidx == 2u) {
                uint64_t v = 9000000000000000000ULL + base + i;
                std::memcpy(&raw_out, &v, sizeof(v));
            } else if (cidx == 3u) {
                float v = static_cast<float>((i % 127u) * 0.5 + static_cast<double>(rg) + 0.25);
                std::memcpy(&raw_out, &v, sizeof(v));
            } else if (cidx == 4u) {
                double v = static_cast<double>(i % 251u) * 0.125 + static_cast<double>(rg) + 0.5;
                std::memcpy(&raw_out, &v, sizeof(v));
            } else {
                if (rg == 2u || (rg == 1u && (i % 5u) == 0u)) {
                    valid_out = false;
                } else {
                    int32_t v = (rg == 1u)
                                    ? static_cast<int32_t>(200u + (i % 73u))
                                    : static_cast<int32_t>(100u + rg * 100u + (i % 31u));
                    std::memcpy(&raw_out, &v, sizeof(v));
                }
            }
        };

        const uint64_t kFilteredHash = 0x5050F11700000001ULL;
        const uint64_t kAllNullSurvHash = 0x5050F11700000002ULL;
        const uint64_t kFullHash = 0x5050F01100000003ULL;
        const std::vector<bool> active_rgs = {false, true, false, true};

        // 2a. Filtered upload (RG0 & RG2 pruned, RG1 & RG3 active): NOT-NULL cols keep
        //     has_nulls == false; nullable col keeps has_nulls == true & pruned RGs remain NULL.
        for (size_t ci = 0u; ci < sizeof(cols) / sizeof(cols[0]); ++ci) {
            const ColInfo &c = cols[ci];
            const TenzzaColKey fk{kFilteredHash, kTotalRows, c.cidx, 0u};
            CHECK_TRUE(EnsureGpuTzdbFixedCompColumnFiltered(*tz, fk, c.cidx, &active_rgs, store),
                       std::string("EnsureGpuTzdbFixedCompColumnFiltered failed for ") + c.name);
            DeviceColumn ref = MakeStoreRefColumn(c.lt, c.dt, TENZZA_STORAGE_FIXED_COMP_REF,
                                                  kFilteredHash, kTotalRows, c.cidx, true, 0);
            DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(ref, 0);
            if (!c.is_nullable) {
                CHECK_TRUE(!flat.has_nulls,
                           std::string("NOT-NULL filtered column poisoned has_nulls=true: ") + c.name);
            } else {
                CHECK_TRUE(flat.has_nulls,
                           std::string("Nullable filtered column must report has_nulls=true: ") + c.name);
            }
            HostColumnSlab slab;
            DownloadColumnSlabToHost(flat, 0ULL, kTotalRows, 0, slab);
            const uint64_t elem_b = DTypeElementBytes(c.dt);
            bool all_ok = true;
            for (uint32_t rg = 0u; rg < 4u && all_ok; ++rg) {
                for (uint32_t i = 0u; i < kRgRows; ++i) {
                    const uint64_t row = static_cast<uint64_t>(rg) * kRgRows + i;
                    const bool is_valid =
                        !slab.check_valid ||
                        ((slab.valid_bits[static_cast<size_t>(row >> 6u)] >> (row & 63ULL)) & 1ULL) != 0ULL;
                    if (!active_rgs[rg]) {
                        if (c.is_nullable && is_valid) {
                            CHECK_TRUE(false, std::string("P2 nullable pruned RG must stay NULL: ") + c.name);
                            all_ok = false;
                            break;
                        }
                        continue;
                    }
                    uint64_t exp_raw = 0ULL;
                    bool exp_valid = true;
                    expected_val_valid(c.cidx, rg, i, exp_raw, exp_valid);
                    if (is_valid != exp_valid) {
                        CHECK_TRUE(false, std::string("Filtered validity mismatch on ") + c.name);
                        all_ok = false;
                        break;
                    }
                    if (exp_valid) {
                        uint64_t got_raw = 0ULL;
                        std::memcpy(&got_raw, slab.raw_bytes.data() + row * elem_b,
                                    static_cast<size_t>(elem_b));
                        if (got_raw != exp_raw) {
                            CHECK_TRUE(false, std::string("Filtered value mismatch on ") + c.name);
                            all_ok = false;
                            break;
                        }
                    }
                }
            }
            CHECK_TRUE(all_ok, std::string("Filtered surviving-RG bit-exact parity for ") + c.name);
        }

        // 2b. P2 polish: nullable column with ONLY an all-NULL surviving RG (RG2) keeps pruned
        //     RGs as TZDB_VAL_ALL_NULL (all 16,384 rows NULL, zero synthesized valid 0s).
        {
            const std::vector<bool> only_allnull_rg = {false, false, true, false};
            const TenzzaColKey fk2{kAllNullSurvHash, kTotalRows, 5u, 0u};
            CHECK_TRUE(EnsureGpuTzdbFixedCompColumnFiltered(*tz, fk2, 5u, &only_allnull_rg, store),
                       "EnsureGpuTzdbFixedCompColumnFiltered all-NULL surviving RG failed");
            DeviceColumn ref = MakeStoreRefColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32,
                                                  TENZZA_STORAGE_FIXED_COMP_REF, kAllNullSurvHash,
                                                  kTotalRows, 5u, true, 0);
            DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(ref, 0);
            CHECK_TRUE(flat.has_nulls, "All-NULL surviving RG column must have has_nulls=true");
            HostColumnSlab slab;
            DownloadColumnSlabToHost(flat, 0ULL, kTotalRows, 0, slab);
            CHECK_TRUE(slab.check_valid, "All-NULL surviving RG slab must carry validity bits");
            uint64_t any_valid_bits = 0ULL;
            for (size_t w = 0u; w < slab.valid_bits.size(); ++w) any_valid_bits |= slab.valid_bits[w];
            CHECK_TRUE(any_valid_bits == 0ULL,
                       "P2: all-NULL surviving RG keeps pruned RGs TZDB_VAL_ALL_NULL (0 valid bits)");
        }

        // 2c. Full-column EnsureGpuTzdbFixedCompColumn on distinct table_hash returns complete
        //     unpruned 4-RG data with zero cache aliasing from filtered loads.
        for (size_t ci = 0u; ci < sizeof(cols) / sizeof(cols[0]); ++ci) {
            const ColInfo &c = cols[ci];
            CHECK_TRUE(EnsureGpuTzdbFixedCompColumn(*tz, kFullHash, c.cidx, store),
                       std::string("EnsureGpuTzdbFixedCompColumn failed for ") + c.name);
            DeviceColumn ref = MakeStoreRefColumn(c.lt, c.dt, TENZZA_STORAGE_FIXED_COMP_REF,
                                                  kFullHash, kTotalRows, c.cidx, true, 0);
            DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(ref, 0);
            CHECK_TRUE(flat.has_nulls == c.is_nullable,
                       std::string("Full-column has_nulls mismatch for ") + c.name);
            HostColumnSlab slab;
            DownloadColumnSlabToHost(flat, 0ULL, kTotalRows, 0, slab);
            const uint64_t elem_b = DTypeElementBytes(c.dt);
            bool all_ok = true;
            for (uint32_t rg = 0u; rg < 4u && all_ok; ++rg) {
                for (uint32_t i = 0u; i < kRgRows; ++i) {
                    const uint64_t row = static_cast<uint64_t>(rg) * kRgRows + i;
                    const bool is_valid =
                        !slab.check_valid ||
                        ((slab.valid_bits[static_cast<size_t>(row >> 6u)] >> (row & 63ULL)) & 1ULL) != 0ULL;
                    uint64_t exp_raw = 0ULL;
                    bool exp_valid = true;
                    expected_val_valid(c.cidx, rg, i, exp_raw, exp_valid);
                    if (is_valid != exp_valid) {
                        CHECK_TRUE(false, std::string("Full-column validity mismatch on ") + c.name);
                        all_ok = false;
                        break;
                    }
                    if (exp_valid) {
                        uint64_t got_raw = 0ULL;
                        std::memcpy(&got_raw, slab.raw_bytes.data() + row * elem_b,
                                    static_cast<size_t>(elem_b));
                        if (got_raw != exp_raw) {
                            CHECK_TRUE(false, std::string("Full-column value mismatch on ") + c.name);
                            all_ok = false;
                            break;
                        }
                    }
                }
            }
            CHECK_TRUE(all_ok, std::string("Full-column 4-RG unpruned bit-exact parity for ") + c.name);
        }
        TzdbRegistry::Instance().Invalidate(tzdb_path);
    }

    std::cout << "[PASS] P0-5 EnsureGpuTzdbFixedCompColumnFiltered (NOT-NULL & nullable/all-NULL) "
                 "& BuildCompactSpanBitmaskOnGpu boundary/reuse tests"
              << std::endl;
}

int main() {
    const std::string tmp_dir = MakeTempDir();
    CHECK_TRUE(!tmp_dir.empty(), "created temp directory");
    if (tmp_dir.empty()) {
        return 1;
    }

    TestParquetCodecsAndZoneMapPruning(tmp_dir);
    TestVortexDirectScanParity();
    TestZeroBounceGpuResidentScanAndMultiFile(tmp_dir);
    TestTzdbFilteredNotNullAndSpanBitmask(tmp_dir);
    TestFailClosedGuards(tmp_dir);
    TestEngineLoadedProcessMaps();

    if (g_failures > 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "ALL DIRECT STORAGE GPU SCAN TESTS PASSED!" << std::endl;
    return 0;
}
