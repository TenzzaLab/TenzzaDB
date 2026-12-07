// SPDX-License-Identifier: Apache-2.0
// End-to-end GPU tests for direct Parquet & Vortex scanning via StorageSourceFactory,
// ZoneMap row-group pruning, gpu_codec.hip (tqex_gpu_decompress_batch_v1), and
// ScopedStorageStatsContext telemetry with zero LibTorch dependency (strict -std=c++11).

#include "runtime/direct_storage_gpu_scan.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/storage_source_factory.hpp"
#include "storage/vortex_table_function.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "tqex_optimizer_hook.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/config.hpp"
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
    char tmpl[] = "/tmp/tqex_direct_gpu_scan_test_XXXXXX";
    char *dir = ::mkdtemp(tmpl);
    return dir ? std::string(dir) : std::string();
}

bool FileExists(const std::string &path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string ResolveVortexFixturePath() {
    std::vector<std::string> candidates;
#ifdef TQEX_REPO_ROOT
    candidates.push_back(std::string(TQEX_REPO_ROOT) +
                         "/test/fixtures/sample_fastlanes_fsst.vortex");
#endif
    candidates.push_back("test/fixtures/sample_fastlanes_fsst.vortex");
    candidates.push_back("../test/fixtures/sample_fastlanes_fsst.vortex");
    candidates.push_back("../../test/fixtures/sample_fastlanes_fsst.vortex");
    candidates.push_back("/home/hzhang/code/TQEX/test/fixtures/sample_fastlanes_fsst.vortex");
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
        duckdb::tqex::RegisterReadVortexTableFunction(con);
    }
    auto res_st = con.Query("SELECT count(*) FROM duckdb_functions() WHERE function_name = 'tqex_storage_stats'");
    if (!res_st->HasError() && res_st->GetValue(0, 0).GetValue<int64_t>() == 0) {
        duckdb::tqex::RegisterTqexStorageStatsFunction(con);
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
                        duckdb::tqex::DirectStorageScanSpec &spec_out,
                        duckdb::tqex::StorageBackendKind &probe_backend_out,
                        std::string &fail_reason, bool skip_open_probe = false) {
    con.BeginTransaction();
    bool ok = false;
    try {
        duckdb::unique_ptr<duckdb::LogicalOperator> plan = PlanSql(con, sql, run_optimizer);
        duckdb::LogicalGet *get = FindFirstLogicalGet(plan.get());
        if (!get) {
            fail_reason = "no LogicalGet found in plan for: " + sql;
        } else if (!duckdb::tqex::IsDirectExternalStorageGet(*get)) {
            fail_reason = "IsDirectExternalStorageGet returned false for: " + sql;
        } else if (!skip_open_probe &&
                   !duckdb::tqex::CanOpenDirectExternalStorage(*con.context, *get,
                                                               probe_backend_out, fail_reason)) {
            ok = false;
        } else {
            ok = duckdb::tqex::CaptureDirectStorageScanSpec(*get, spec_out, fail_reason);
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
    using namespace duckdb::tqex;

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

            TqexStorageStatsState stats_state;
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

            TqexStorageStatsState stats_state;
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

        // 4. Verify connection-level tqex_storage_stats() SQL view when caller does not bind a scope
        if (ci == 0u) {
            const std::string sql =
                "SELECT c_id FROM read_parquet('" + pq_path + "') WHERE c_id >= 4096";
            DirectStorageScanSpec spec;
            StorageBackendKind probe_backend = StorageBackendKind::DUCKDB;
            std::string err;
            CHECK_TRUE(CaptureSpecFromSql(con, sql, true, spec, probe_backend, err),
                       "tqex_storage_stats capture failed: " + err);
            auto hook_state = GetOrCreateTqexState(*con.context);
            hook_state->GetOrCreateStorageStatsState()->ResetPerQuery();

            ColumnDataCollection out_coll(Allocator::DefaultAllocator(), spec.output_types);
            DirectStorageScanTelemetry tel;
            CHECK_TRUE(ScanDirectExternalStorage(*con.context, spec, out_coll, tel, err),
                       "tqex_storage_stats scan failed: " + err);
            auto st_res = con.Query("SELECT rg_pruned, rg_loaded, compressed_segs_loaded, "
                                    "storage_backend, io_transport FROM tqex_storage_stats()");
            CHECK_TRUE(!st_res->HasError(), "tqex_storage_stats() SQL query succeeded");
            if (!st_res->HasError()) {
                CHECK_TRUE(st_res->GetValue(0, 0).GetValue<int64_t>() == 2,
                           "tqex_storage_stats rg_pruned == 2");
                CHECK_TRUE(st_res->GetValue(1, 0).GetValue<int64_t>() == 1,
                           "tqex_storage_stats rg_loaded == 1");
                CHECK_TRUE(st_res->GetValue(2, 0).GetValue<int64_t>() >= 1,
                           "tqex_storage_stats compressed_segs_loaded >= 1");
                CHECK_TRUE(st_res->GetValue(3, 0).ToString() == "parquet",
                           "tqex_storage_stats storage_backend == parquet");
                CHECK_TRUE(!st_res->GetValue(4, 0).ToString().empty(),
                           "tqex_storage_stats io_transport non-empty");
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
    using namespace duckdb::tqex;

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

    TqexStorageStatsState stats_state;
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
    using namespace duckdb::tqex;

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

        // ZSTD fails closed cleanly when active GPU codec probe does not expose TQEX_CODEC_CAP_ZSTD
        const TcrPrimitivesApiTable &api = GetTcrPrimitivesApi();
        const bool gpu_has_zstd =
            api.HasGpuCodecApi() &&
            ((api.gpu_codec_probe() & static_cast<uint32_t>(TQEX_CODEC_CAP_ZSTD)) != 0u);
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

void TestZeroLibTorchProcessMaps() {
    std::ifstream maps("/proc/self/maps");
    CHECK_TRUE(maps.good(), "opened /proc/self/maps");
    std::string line;
    bool found_rocm_fast = false;
    bool found_libtorch = false;
    while (std::getline(maps, line)) {
        if (line.find("libtqex_rocm_fast.so") != std::string::npos) {
            found_rocm_fast = true;
        }
        if (line.find("libtqex_libtorch.so") != std::string::npos) {
            found_libtorch = true;
        }
    }
    CHECK_TRUE(found_rocm_fast, "libtqex_rocm_fast.so MUST be loaded in /proc/self/maps");
    CHECK_TRUE(!found_libtorch, "libtqex_libtorch.so MUST NOT be loaded in /proc/self/maps");
    std::cout << "[PASS] Zero-LibTorch isolation verified in /proc/self/maps "
                 "(libtqex_rocm_fast.so=LOADED, libtqex_libtorch.so=ABSENT)"
              << std::endl;
}

} // namespace

int main() {
    const std::string tmp_dir = MakeTempDir();
    CHECK_TRUE(!tmp_dir.empty(), "created temp directory");
    if (tmp_dir.empty()) {
        return 1;
    }

    TestParquetCodecsAndZoneMapPruning(tmp_dir);
    TestVortexDirectScanParity();
    TestFailClosedGuards(tmp_dir);
    TestZeroLibTorchProcessMaps();

    if (g_failures > 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed." << std::endl;
        return 1;
    }
    std::cout << "ALL DIRECT STORAGE GPU SCAN TESTS PASSED!" << std::endl;
    return 0;
}
