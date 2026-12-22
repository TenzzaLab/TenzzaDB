// SPDX-License-Identifier: Apache-2.0
// Standalone C++ unit tests for StorageSourceFactory covering DuckDBSegmentAdapter,
// ParquetDirectAdapter, VortexDirectAdapter, and strict fail-closed guards.
// Strict -std=c++11.

#include "storage/storage_source_factory.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/planner.hpp"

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
    char tmpl[] = "/tmp/tenzza_storage_factory_test_XXXXXX";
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
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (FileExists(candidates[i])) {
            return candidates[i];
        }
    }
    return candidates[0];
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

// Plans `sql` inside an open transaction on `con` and passes the first LogicalGet to `fn`.
template <typename Fn>
void WithPlannedLogicalGet(duckdb::Connection &con, const std::string &sql, Fn fn) {
    con.BeginTransaction();
    try {
        duckdb::Parser parser;
        parser.ParseQuery(sql);
        CHECK_TRUE(!parser.statements.empty(), "Parser produced statement for: " + sql);
        duckdb::Planner planner(*con.context);
        planner.CreatePlan(std::move(parser.statements[0]));
        duckdb::LogicalGet *get = FindFirstLogicalGet(planner.plan.get());
        CHECK_TRUE(get != nullptr, "Planner produced LogicalGet for: " + sql);
        if (get) {
            fn(*con.context, *get);
        }
    } catch (const std::exception &ex) {
        con.Rollback();
        CHECK_TRUE(false, std::string("Unexpected exception planning [") + sql + "]: " + ex.what());
        return;
    }
    con.Rollback();
}

// Helper to ensure read_vortex is registered (linked tenzza already registers it).
void EnsureReadVortexRegistered(duckdb::Connection &con) {
    (void)con;
}

void TestDuckDBLogicalGetDispatch(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    const std::string db_path = tmp_dir + "/factory_duckdb.db";
    {
        DBConfig rw_cfg;
        rw_cfg.options.maximum_threads = 2;
        DuckDB rw_db(db_path, &rw_cfg);
        Connection rw_con(rw_db);
        CHECK_TRUE(!rw_con.Query("CREATE TABLE t_items (id INTEGER, grp INTEGER, label VARCHAR);"
                                 "INSERT INTO t_items "
                                 "SELECT CAST(i AS INTEGER), CAST(i % 16 AS INTEGER), "
                                 "'item_' || CAST(i % 8 AS VARCHAR) "
                                 "FROM range(0, 4096) AS t(i);"
                                 "CHECKPOINT;")
                        ->HasError(),
                   "create and checkpoint t_items");

        // Writable DuckDB table must fail closed!
        WithPlannedLogicalGet(
            rw_con, "SELECT id, label FROM t_items",
            [](ClientContext &ctx, const LogicalGet &get) {
                CHECK_TRUE(StorageSourceFactory::ClassifyLogicalGet(get) ==
                               StorageBackendKind::DUCKDB,
                           "seq_scan classifies as DUCKDB");
                StorageBackendKind kind = StorageBackendKind::PARQUET;
                CHECK_TRUE(StorageSourceFactory::TryClassifyLogicalGet(get, kind) &&
                               kind == StorageBackendKind::DUCKDB,
                           "TryClassifyLogicalGet succeeds for seq_scan");
                std::string reason;
                unique_ptr<CompressedStorageSource> src =
                    StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
                CHECK_TRUE(!src, "writable DuckDB seq_scan must fail closed");
                CHECK_TRUE(!reason.empty(), "writable DuckDB fail_reason must be non-empty");
            });
    }

    // Read-only checkpointed DuckDB database succeeds via DuckDBSegmentAdapter!
    DBConfig ro_cfg;
    ro_cfg.options.maximum_threads = 2;
    ro_cfg.options.access_mode = AccessMode::READ_ONLY;
    DuckDB ro_db(db_path, &ro_cfg);
    Connection ro_con(ro_db);

    WithPlannedLogicalGet(
        ro_con, "SELECT id, grp, label FROM t_items",
        [](ClientContext &ctx, const LogicalGet &get) {
            CHECK_TRUE(StorageSourceFactory::ClassifyLogicalGet(get) == StorageBackendKind::DUCKDB,
                       "read-only seq_scan classifies as DUCKDB");
            std::string reason;
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(src != nullptr,
                       "CreateForLogicalGet failed on read-only seq_scan: " + reason);
            if (!src) {
                return;
            }
            CHECK_TRUE(src->BackendKind() == StorageBackendKind::DUCKDB,
                       "backend must be DUCKDB");
            CHECK_TRUE(src->GetTotalRowCount() == 4096ULL, "total_row_count == 4096");
            CHECK_TRUE(src->GetColumnCount() == 3u, "column_count == 3");
            CHECK_TRUE(src->GetBlockCount() >= 1u, "block_count >= 1");

            StorageBlockStats st;
            CHECK_TRUE(src->GetBlockStats(0u, 0u, st) && st.has_min_max && st.min_i64 == 0 &&
                           st.max_i64 == 4095,
                       "DuckDBSegmentAdapter GetBlockStats exact");
            std::vector<StorageChunkView> chunks;
            std::string pin_err;
            CHECK_TRUE(src->PinCompressedSegment(0u, 0u, chunks, &pin_err) && !chunks.empty(),
                       "DuckDBSegmentAdapter PinCompressedSegment succeeds: " + pin_err);
        });

    // Unsupported table function (`range`) must fail closed!
    WithPlannedLogicalGet(
        ro_con, "SELECT * FROM range(0, 10)", [](ClientContext &ctx, const LogicalGet &get) {
            StorageBackendKind kind = StorageBackendKind::DUCKDB;
            std::string reason;
            CHECK_TRUE(!StorageSourceFactory::TryClassifyLogicalGet(get, kind, &reason),
                       "range() must be rejected by TryClassifyLogicalGet");
            CHECK_TRUE(!reason.empty(), "unsupported function must set fail_reason");
            reason.clear();
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(!src && !reason.empty(),
                       "CreateForLogicalGet must fail closed on range()");
        });

    std::cout << "[PASS] StorageSourceFactory DuckDBSegmentAdapter dispatch & guards" << std::endl;
}

void TestParquetDispatchAndGuards(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);

    const std::string pq1 = tmp_dir + "/factory_part1.parquet";
    const std::string pq2 = tmp_dir + "/factory_part2.parquet";
    const std::string hive_dir = tmp_dir + "/k=1";
    CHECK_TRUE(::mkdir(hive_dir.c_str(), 0755) == 0, "mkdir hive_dir");
    const std::string pq_hive = hive_dir + "/data.parquet";

    std::ostringstream gen_sql;
    gen_sql << "COPY ("
            << "  SELECT CAST(i AS INTEGER) AS c_id,"
            << "         CAST(i * 10 AS BIGINT) AS c_val,"
            << "         'lbl_' || CAST(i % 5 AS VARCHAR) AS c_lbl"
            << "  FROM range(0, 4096) AS t(i)"
            << ") TO '" << pq1 << "' (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048);";
    CHECK_TRUE(!con.Query(gen_sql.str())->HasError(), "generate pq1");

    std::ostringstream gen_sql2;
    gen_sql2 << "COPY (SELECT CAST(i AS INTEGER) AS c_id FROM range(0, 128) AS t(i)) TO '" << pq2
             << "' (FORMAT PARQUET);";
    CHECK_TRUE(!con.Query(gen_sql2.str())->HasError(), "generate pq2");

    std::ostringstream gen_hive;
    gen_hive << "COPY (SELECT CAST(i AS INTEGER) AS c_id FROM range(0, 128) AS t(i)) TO '"
             << pq_hive << "' (FORMAT PARQUET);";
    CHECK_TRUE(!con.Query(gen_hive.str())->HasError(), "generate pq_hive");

    // 1. CreateFromFilePath(.parquet) + file:// URI
    {
        std::string reason;
        unique_ptr<CompressedStorageSource> src =
            StorageSourceFactory::CreateFromFilePath(*con.context, pq1, &reason);
        CHECK_TRUE(src != nullptr, "CreateFromFilePath(.parquet) failed: " + reason);
        if (src) {
            CHECK_TRUE(src->BackendKind() == StorageBackendKind::PARQUET, "backend == PARQUET");
            CHECK_TRUE(src->GetTotalRowCount() == 4096ULL, "parquet total_row_count == 4096");
            CHECK_TRUE(src->GetColumnCount() == 3u, "parquet column_count == 3");
            CHECK_TRUE(src->GetBlockCount() == 2u, "parquet block_count == 2");
            StorageBlockStats st;
            CHECK_TRUE(src->GetBlockStats(0u, 0u, st) && st.has_min_max && st.min_i64 == 0 &&
                           st.max_i64 == 2047,
                       "parquet RG 0 stats exact");
            std::vector<StorageChunkView> chunks;
            std::string pin_err;
            CHECK_TRUE(src->PinCompressedSegment(0u, 0u, chunks, &pin_err) && !chunks.empty(),
                       "parquet PinCompressedSegment succeeds: " + pin_err);
        }

        unique_ptr<CompressedStorageSource> src_file_uri = StorageSourceFactory::CreateFromFilePath(
            *con.context, std::string("file://") + pq1, &reason);
        CHECK_TRUE(src_file_uri != nullptr &&
                       src_file_uri->BackendKind() == StorageBackendKind::PARQUET,
                   "CreateFromFilePath(file://...parquet) succeeds: " + reason);
    }

    // 2. CreateForLogicalGet for read_parquet() and parquet_scan()
    const char *fn_names[2] = {"read_parquet", "parquet_scan"};
    for (int f = 0; f < 2; ++f) {
        const std::string sql =
            std::string("SELECT c_id, c_val FROM ") + fn_names[f] + "('" + pq1 + "')";
        WithPlannedLogicalGet(
            con, sql, [&](ClientContext &ctx, const LogicalGet &get) {
                CHECK_TRUE(StorageSourceFactory::ClassifyLogicalGet(get) ==
                               StorageBackendKind::PARQUET,
                           std::string(fn_names[f]) + " classifies as PARQUET");
                std::string reason;
                unique_ptr<CompressedStorageSource> src =
                    StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
                CHECK_TRUE(src != nullptr,
                           std::string("CreateForLogicalGet failed for ") + fn_names[f] + ": " +
                               reason);
                if (src) {
                    CHECK_TRUE(src->BackendKind() == StorageBackendKind::PARQUET,
                               "LogicalGet parquet backend == PARQUET");
                    CHECK_TRUE(src->GetTotalRowCount() == 4096ULL, "LogicalGet parquet rows");
                    CHECK_TRUE(src->GetBlockCount() == 2u, "LogicalGet parquet RGs");
                }
            });
    }

    // 3. Local multi-file parquet scan succeeds via ParquetMultiFileAdapter
    WithPlannedLogicalGet(
        con, "SELECT c_id FROM read_parquet(['" + pq1 + "', '" + pq2 + "'])",
        [](ClientContext &ctx, const LogicalGet &get) {
            std::string reason;
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(src != nullptr,
                       "local multi-file read_parquet should succeed: " + reason);
            if (src) {
                CHECK_TRUE(src->BackendKind() == StorageBackendKind::PARQUET,
                           "multi-file backend == PARQUET");
                CHECK_TRUE(src->GetTotalRowCount() == 4224ULL,
                           "multi-file total rows == 4096 + 128");
                CHECK_TRUE(src->GetBlockCount() == 3u, "multi-file block count == 3");
            }
        });

    // 4. Fail-closed on virtual column filename (both explicit filename=true and implicit virtual)
    WithPlannedLogicalGet(
        con, "SELECT c_id, filename FROM read_parquet('" + pq1 + "', filename=true)",
        [](ClientContext &ctx, const LogicalGet &get) {
            std::string reason;
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(!src && !reason.empty(),
                       "filename=true read_parquet must fail closed with reason");
        });
    WithPlannedLogicalGet(
        con, "SELECT c_id, filename FROM read_parquet('" + pq1 + "')",
        [](ClientContext &ctx, const LogicalGet &get) {
            std::string reason;
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(!src && !reason.empty(),
                       "implicit virtual filename read_parquet must fail closed with reason");
        });

    // 4b. Fail-closed on synthetic encrypted Parquet (PARE magic) via CreateFromFilePath
    {
        const std::string pare_path = tmp_dir + "/encrypted.parquet";
        std::ofstream ofs(pare_path.c_str(), std::ios::binary);
        const char pare_bytes[16] = {'P', 'A', 'R', 'E', 0, 0, 0, 0,
                                     0,   0,   0,   0,   'P', 'A', 'R', 'E'};
        ofs.write(pare_bytes, sizeof(pare_bytes));
        ofs.close();
        std::string reason;
        unique_ptr<CompressedStorageSource> src =
            StorageSourceFactory::CreateFromFilePath(*con.context, pare_path, &reason);
        CHECK_TRUE(!src && !reason.empty(),
                   "encrypted PARE parquet must fail closed with reason");
    }

    // 5. Fail-closed on virtual column file_row_number=true
    WithPlannedLogicalGet(
        con, "SELECT c_id, file_row_number FROM read_parquet('" + pq1 + "', file_row_number=true)",
        [](ClientContext &ctx, const LogicalGet &get) {
            std::string reason;
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(!src && !reason.empty(),
                       "file_row_number=true read_parquet must fail closed with reason");
        });

    // 6. Local hive_partitioning=true succeeds via ParquetMultiFileAdapter
    WithPlannedLogicalGet(
        con, "SELECT * FROM read_parquet('" + pq_hive + "', hive_partitioning=true)",
        [](ClientContext &ctx, const LogicalGet &get) {
            std::string reason;
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(src != nullptr,
                       "local hive_partitioning=true read_parquet should succeed: " + reason);
            if (src) {
                CHECK_TRUE(src->BackendKind() == StorageBackendKind::PARQUET,
                           "hive_partitioning backend == PARQUET");
                CHECK_TRUE(src->GetTotalRowCount() == 128ULL, "hive_partitioning rows == 128");
                CHECK_TRUE(src->GetColumnCount() == 2u, "hive_partitioning cols == 2 (c_id, k)");
            }
        });

    // 7. Local union_by_name=true succeeds via ParquetMultiFileAdapter
    WithPlannedLogicalGet(
        con, "SELECT * FROM read_parquet(['" + pq1 + "', '" + pq2 + "'], union_by_name=true)",
        [](ClientContext &ctx, const LogicalGet &get) {
            std::string reason;
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(src != nullptr,
                       "local union_by_name=true read_parquet should succeed: " + reason);
            if (src) {
                CHECK_TRUE(src->BackendKind() == StorageBackendKind::PARQUET,
                           "union_by_name backend == PARQUET");
                CHECK_TRUE(src->GetTotalRowCount() == 4224ULL, "union_by_name rows == 4224");
                CHECK_TRUE(src->GetColumnCount() == 3u, "union_by_name cols == 3");
            }
        });

    std::cout << "[PASS] StorageSourceFactory ParquetDirectAdapter dispatch & guards" << std::endl;
}

void TestVortexDispatchAndGuards() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    const std::string fixture = ResolveVortexFixturePath();
    CHECK_TRUE(FileExists(fixture), "Vortex golden fixture exists at: " + fixture);

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    EnsureReadVortexRegistered(con);

    // 1. CreateFromFilePath(.vortex) on golden fixture
    {
        std::string reason;
        unique_ptr<CompressedStorageSource> src =
            StorageSourceFactory::CreateFromFilePath(*con.context, fixture, &reason);
        CHECK_TRUE(src != nullptr, "CreateFromFilePath(.vortex) failed: " + reason);
        if (src) {
            CHECK_TRUE(src->BackendKind() == StorageBackendKind::VORTEX, "backend == VORTEX");
            CHECK_TRUE(src->GetTotalRowCount() > 0ULL, "vortex total_row_count > 0");
            CHECK_TRUE(src->GetColumnCount() > 0u, "vortex column_count > 0");
            CHECK_TRUE(src->GetBlockCount() > 0u, "vortex block_count > 0");
            StorageBlockStats st;
            CHECK_TRUE(src->GetBlockStats(0u, 0u, st) && st.row_count > 0u,
                       "vortex GetBlockStats succeeds");
            std::vector<StorageChunkView> chunks;
            std::string pin_err;
            CHECK_TRUE(src->PinCompressedSegment(0u, 0u, chunks, &pin_err) && !chunks.empty(),
                       "vortex PinCompressedSegment succeeds: " + pin_err);
        }
    }

    // 2. CreateForLogicalGet for read_vortex('<fixture>')
    WithPlannedLogicalGet(
        con, "SELECT * FROM read_vortex('" + fixture + "')",
        [](ClientContext &ctx, const LogicalGet &get) {
            CHECK_TRUE(StorageSourceFactory::ClassifyLogicalGet(get) == StorageBackendKind::VORTEX,
                       "read_vortex classifies as VORTEX");
            StorageBackendKind kind = StorageBackendKind::DUCKDB;
            CHECK_TRUE(StorageSourceFactory::TryClassifyLogicalGet(get, kind) &&
                           kind == StorageBackendKind::VORTEX,
                       "TryClassifyLogicalGet succeeds for read_vortex");
            std::string reason;
            unique_ptr<CompressedStorageSource> src =
                StorageSourceFactory::CreateForLogicalGet(ctx, get, &reason);
            CHECK_TRUE(src != nullptr, "CreateForLogicalGet(read_vortex) failed: " + reason);
            if (src) {
                CHECK_TRUE(src->BackendKind() == StorageBackendKind::VORTEX,
                           "LogicalGet read_vortex backend == VORTEX");
                CHECK_TRUE(src->GetTotalRowCount() > 0ULL, "LogicalGet read_vortex rows > 0");
            }
        });

    // 3. Fail-closed on remote s3:// URL in read_vortex() LogicalGet
    {
        TableFunction vx_fn("read_vortex", {LogicalType::VARCHAR}, nullptr, nullptr);
        vector<LogicalType> types;
        types.push_back(LogicalType::INTEGER);
        vector<string> names;
        names.push_back("id");
        LogicalGet remote_get(0, vx_fn, nullptr, types, names);
        remote_get.parameters.push_back(Value("s3://bucket/data.vortex"));

        std::string reason;
        unique_ptr<CompressedStorageSource> src =
            StorageSourceFactory::CreateForLogicalGet(*con.context, remote_get, &reason);
        CHECK_TRUE(!src && !reason.empty(),
                   "read_vortex(s3://...) LogicalGet must fail closed with reason");
    }

    std::cout << "[PASS] StorageSourceFactory VortexDirectAdapter dispatch & guards" << std::endl;
}

void TestFilePathFailClosedGuards(const std::string &tmp_dir) {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 2;
    DuckDB db(nullptr, &cfg);
    Connection con(db);

    const char *rejected_paths[] = {
        "",
        "s3://bucket/data.parquet",
        "s3://bucket/data.vortex",
        "http://example.com/data.parquet",
        "https://example.com/data.vortex",
        "gs://bucket/data.parquet",
        "hf://datasets/org/data.parquet",
        "abfs://container/data.parquet",
        "file://remotehost/data.parquet",
        "/tmp/dir/*.parquet",
        "/tmp/dir/file?.vortex",
        "/tmp/data.csv",
        "/tmp/data.json",
        "/tmp/data.txt",
        "/tmp/no_extension",
    };

    for (size_t i = 0; i < sizeof(rejected_paths) / sizeof(rejected_paths[0]); ++i) {
        std::string reason;
        StorageBackendKind kind = StorageBackendKind::DUCKDB;
        CHECK_TRUE(!StorageSourceFactory::TryClassifyFilePath(rejected_paths[i], kind, &reason),
                   std::string("TryClassifyFilePath must reject: ") + rejected_paths[i]);
        CHECK_TRUE(!reason.empty(), "rejected path must provide fail_reason");

        reason.clear();
        unique_ptr<CompressedStorageSource> src =
            StorageSourceFactory::CreateFromFilePath(*con.context, rejected_paths[i], &reason);
        CHECK_TRUE(!src && !reason.empty(),
                   std::string("CreateFromFilePath must fail closed for: ") + rejected_paths[i]);
    }

    // Non-existent local .parquet / .vortex files also fail closed cleanly
    {
        std::string reason;
        const std::string missing_pq = tmp_dir + "/does_not_exist.parquet";
        unique_ptr<CompressedStorageSource> s1 =
            StorageSourceFactory::CreateFromFilePath(*con.context, missing_pq, &reason);
        CHECK_TRUE(!s1 && !reason.empty(), "missing .parquet fails closed");

        reason.clear();
        const std::string missing_vx = tmp_dir + "/does_not_exist.vortex";
        unique_ptr<CompressedStorageSource> s2 =
            StorageSourceFactory::CreateFromFilePath(*con.context, missing_vx, &reason);
        CHECK_TRUE(!s2 && !reason.empty(), "missing .vortex fails closed");
    }

    std::cout << "[PASS] StorageSourceFactory remote URL & unknown extension fail-closed guards"
              << std::endl;
}

} // namespace

int main() {
    const std::string tmp_dir = MakeTempDir();
    if (tmp_dir.empty()) {
        std::cerr << "[FAIL] mkdtemp failed" << std::endl;
        return 1;
    }

    TestDuckDBLogicalGetDispatch(tmp_dir);
    TestParquetDispatchAndGuards(tmp_dir);
    TestVortexDispatchAndGuards();
    TestFilePathFailClosedGuards(tmp_dir);

    if (g_failures > 0) {
        std::cerr << "FAILED: " << g_failures << " test assertion(s) failed." << std::endl;
        return 1;
    }
    std::cout << "ALL STORAGE SOURCE FACTORY TESTS PASSED." << std::endl;
    return 0;
}
