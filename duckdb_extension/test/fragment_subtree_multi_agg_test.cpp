// SPDX-License-Identifier: Apache-2.0
// Standalone strict -std=c++11 unit tests for modular resident GPU leaf multi-aggregate
// & Top-N subtree matcher/executor (`fragment_subtree_multi_agg_{match,exec}.cpp`).
// Verifies Pattern A, ungrouped COUNT(DISTINCT), Pattern B Top-N, CASE_MAP NULL semantics,
// GPU vs CPU-fallback parity, policy gates, and zero LibTorch loading.

#include "runtime/fragment_subtree_multi_agg.hpp"
#include "tqex_optimizer_hook.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/parallel/thread_context.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "duckdb/planner/planner.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>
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

struct TestPushdownTelemetry {
    bool active;
    size_t matched_count;
    bool executed;
    bool used_cpu_fallback;
    duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> last_spec;
    duckdb::shared_ptr<duckdb::tqex::TqexClientContextState> hook_state;

    TestPushdownTelemetry()
        : active(false), matched_count(0), executed(false), used_cpu_fallback(false) {}

    void ResetForQuery(bool enable) {
        active = enable;
        matched_count = 0;
        executed = false;
        used_cpu_fallback = false;
        last_spec.reset();
    }
};

struct TestSubtreeGlobalState : public duckdb::GlobalSourceState {
    TestSubtreeGlobalState(duckdb::ClientContext &ctx, const duckdb::vector<duckdb::LogicalType> &types)
        : initialized(false), output(ctx, types) {}

    duckdb::idx_t MaxThreads() override {
        return 1;
    }

    bool initialized;
    duckdb::ColumnDataCollection output;
    duckdb::ColumnDataScanState scan_state;
};

class TestSubtreePhysicalOp : public duckdb::PhysicalOperator {
public:
    TestSubtreePhysicalOp(duckdb::vector<duckdb::LogicalType> types_p,
                          duckdb::idx_t est_rows,
                          duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec_p,
                          TestPushdownTelemetry *telemetry_p)
        : PhysicalOperator(duckdb::PhysicalOperatorType::EXTENSION, std::move(types_p), est_rows),
          spec(std::move(spec_p)),
          telemetry(telemetry_p) {}

    duckdb::string GetName() const override {
        return "TEST_SUBTREE_MULTI_AGG";
    }

    bool IsSource() const override {
        return true;
    }

    duckdb::unique_ptr<duckdb::GlobalSourceState>
    GetGlobalSourceState(duckdb::ClientContext &context) const override {
        return duckdb::make_uniq<TestSubtreeGlobalState>(context, types);
    }

    duckdb::SourceResultType GetData(duckdb::ExecutionContext &context,
                                     duckdb::DataChunk &chunk,
                                     duckdb::OperatorSourceInput &input) const override {
        auto &gstate = input.global_state.Cast<TestSubtreeGlobalState>();
        if (!gstate.initialized) {
            bool cpu_fb = false;
            duckdb::tqex::TqexClientContextState *hs =
                (telemetry && telemetry->hook_state) ? telemetry->hook_state.get() : nullptr;
            duckdb::tqex::ExecuteFragmentSubtreeMultiAgg(context, *spec, gstate.output, cpu_fb, hs);
            gstate.output.InitializeScan(gstate.scan_state);
            gstate.initialized = true;
            if (telemetry) {
                telemetry->executed = true;
                telemetry->used_cpu_fallback = cpu_fb;
            }
        }
        if (!gstate.output.Scan(gstate.scan_state, chunk) || chunk.size() == 0) {
            chunk.SetCardinality(0);
            return duckdb::SourceResultType::FINISHED;
        }
        return duckdb::SourceResultType::HAVE_MORE_OUTPUT;
    }

private:
    duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
    TestPushdownTelemetry *telemetry;
};

class TestSubtreeLogicalOp : public duckdb::LogicalExtensionOperator {
public:
    TestSubtreeLogicalOp(duckdb::vector<duckdb::ColumnBinding> bindings_p,
                         duckdb::vector<duckdb::LogicalType> types_p,
                         duckdb::idx_t est_rows_p,
                         duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec_p,
                         TestPushdownTelemetry *telemetry_p)
        : output_bindings(std::move(bindings_p)),
          output_types(std::move(types_p)),
          estimated_rows(est_rows_p),
          spec(std::move(spec_p)),
          telemetry(telemetry_p) {
        types = output_types;
        has_estimated_cardinality = true;
        estimated_cardinality = estimated_rows;
    }

    duckdb::PhysicalOperator &CreatePlan(duckdb::ClientContext & /*context*/,
                                         duckdb::PhysicalPlanGenerator &planner) override {
        return planner.Make<TestSubtreePhysicalOp>(output_types, estimated_rows, spec, telemetry);
    }

    duckdb::vector<duckdb::ColumnBinding> GetColumnBindings() override {
        return output_bindings;
    }

    void ResolveColumnBindings(duckdb::ColumnBindingResolver & /*res*/,
                               duckdb::vector<duckdb::ColumnBinding> &bindings) override {
        bindings = output_bindings;
    }

    duckdb::vector<duckdb::idx_t> GetTableIndex() const override {
        duckdb::vector<duckdb::idx_t> result;
        for (size_t i = 0; i < output_bindings.size(); ++i) {
            bool found = false;
            for (size_t j = 0; j < result.size(); ++j) {
                if (result[j] == output_bindings[i].table_index) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                result.push_back(output_bindings[i].table_index);
            }
        }
        return result;
    }

    duckdb::idx_t EstimateCardinality(duckdb::ClientContext & /*context*/) override {
        return estimated_rows;
    }

    duckdb::string GetName() const override {
        return "TEST_SUBTREE_MULTI_AGG";
    }

    duckdb::string GetExtensionName() const override {
        return "test_subtree";
    }

    bool SupportSerialization() const override {
        return false;
    }

protected:
    void ResolveTypes() override {
        types = output_types;
    }

private:
    duckdb::vector<duckdb::ColumnBinding> output_bindings;
    duckdb::vector<duckdb::LogicalType> output_types;
    duckdb::idx_t estimated_rows;
    duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
    TestPushdownTelemetry *telemetry;
};

struct TestOptimizerInfo : public duckdb::OptimizerExtensionInfo {
    explicit TestOptimizerInfo(TestPushdownTelemetry *t) : telemetry(t) {}
    TestPushdownTelemetry *telemetry;
};

size_t WalkAndReplaceSubtree(duckdb::ClientContext &context,
                             duckdb::unique_ptr<duckdb::LogicalOperator> &node,
                             TestPushdownTelemetry *telemetry) {
    if (!node) {
        return 0;
    }
    duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
    duckdb::vector<duckdb::ColumnBinding> bindings;
    duckdb::vector<duckdb::LogicalType> out_types;
    duckdb::idx_t est_rows = 0;
    if (duckdb::tqex::TryMatchLeafSubtreeMultiAgg(context, *node, spec, bindings, out_types,
                                                  est_rows)) {
        telemetry->matched_count++;
        telemetry->last_spec = spec;
        node = duckdb::make_uniq<TestSubtreeLogicalOp>(std::move(bindings), std::move(out_types),
                                                       est_rows, std::move(spec), telemetry);
        return 1;
    }
    size_t count = 0;
    for (size_t i = 0; i < node->children.size(); ++i) {
        count += WalkAndReplaceSubtree(context, node->children[i], telemetry);
    }
    return count;
}

void TestOptimizeHook(duckdb::OptimizerExtensionInput &input,
                      duckdb::unique_ptr<duckdb::LogicalOperator> &plan) {
    auto *info = dynamic_cast<TestOptimizerInfo *>(input.info.get());
    if (!info || !info->telemetry || !info->telemetry->active) {
        return;
    }
    WalkAndReplaceSubtree(input.context, plan, info->telemetry);
}

bool ValuesEqualApprox(const duckdb::Value &a, const duckdb::Value &b) {
    if (a.IsNull() && b.IsNull()) {
        return true;
    }
    if (a.IsNull() != b.IsNull()) {
        return false;
    }
    if (a.type().id() == duckdb::LogicalTypeId::DOUBLE &&
        b.type().id() == duckdb::LogicalTypeId::DOUBLE) {
        const double da = a.GetValue<double>();
        const double db = b.GetValue<double>();
        if (std::isnan(da) && std::isnan(db)) {
            return true;
        }
        const double diff = std::fabs(da - db);
        const double scale = std::max<double>(1.0, std::max<double>(std::fabs(da), std::fabs(db)));
        return diff <= 1e-9 * scale;
    }
    return a == b;
}

bool ResultsMatchExact(duckdb::MaterializedQueryResult &expected,
                       duckdb::MaterializedQueryResult &actual,
                       std::string &diff_out) {
    if (expected.HasError() || actual.HasError()) {
        std::ostringstream oss;
        oss << "query error: expected='" << (expected.HasError() ? expected.GetError() : "OK")
            << "' actual='" << (actual.HasError() ? actual.GetError() : "OK") << "'";
        diff_out = oss.str();
        return false;
    }
    if (expected.RowCount() != actual.RowCount() ||
        expected.ColumnCount() != actual.ColumnCount()) {
        std::ostringstream oss;
        oss << "shape mismatch: expected (" << expected.RowCount() << "x" << expected.ColumnCount()
            << ") vs actual (" << actual.RowCount() << "x" << actual.ColumnCount() << ")";
        diff_out = oss.str();
        return false;
    }
    for (duckdb::idx_t r = 0; r < expected.RowCount(); ++r) {
        for (duckdb::idx_t c = 0; c < expected.ColumnCount(); ++c) {
            const duckdb::Value ev = expected.GetValue(c, r);
            const duckdb::Value av = actual.GetValue(c, r);
            if (!ValuesEqualApprox(ev, av)) {
                std::ostringstream oss;
                oss << "mismatch at row " << r << " col " << c << ": expected="
                    << (ev.IsNull() ? "NULL" : ev.ToString()) << " actual="
                    << (av.IsNull() ? "NULL" : av.ToString());
                diff_out = oss.str();
                return false;
            }
        }
    }
    return true;
}

std::string CreateCheckpointedTestDb() {
    std::ostringstream path_ss;
    path_ss << "/tmp/tqex_w52_subtree_test_" << static_cast<long>(::getpid()) << ".duckdb";
    const std::string db_path = path_ss.str();
    std::remove(db_path.c_str());
    std::remove((db_path + ".wal").c_str());

    {
        duckdb::DuckDB db(db_path);
        duckdb::Connection con(db);
        auto res = con.Query(
            "CREATE TABLE metrics_events ("
            "  id INTEGER,"
            "  grp_key INTEGER,"
            "  wide_key BIGINT,"
            "  val_i64 BIGINT,"
            "  dist_col INTEGER,"
            "  flag_col SMALLINT,"
            "  ev_date DATE,"
            "  ev_ts TIMESTAMP,"
            "  flt_col INTEGER,"
            "  u8_col UTINYINT"
            ");"
            "INSERT INTO metrics_events "
            "SELECT "
            "  i::INTEGER AS id,"
            "  CASE WHEN i % 11 = 0 THEN NULL ELSE ((i % 15) - 5)::INTEGER END AS grp_key,"
            "  CASE WHEN i % 19 = 0 THEN NULL "
            "       WHEN i % 7 = 0 THEN 5::BIGINT "
            "       WHEN i % 5 = 0 THEN 100::BIGINT "
            "       WHEN i % 3 = 0 THEN -200::BIGINT "
            "       ELSE ((i % 250) + 1000)::BIGINT END AS wide_key,"
            "  CASE WHEN i % 9 = 0 THEN NULL "
            "       ELSE (((i % 201) - 100)::BIGINT * 1000000000::BIGINT + i::BIGINT) END AS val_i64,"
            "  CASE WHEN i % 13 = 0 THEN NULL ELSE ((i * 37) % 128)::INTEGER END AS dist_col,"
            "  CASE WHEN i % 7 = 0 THEN NULL ELSE (i % 4)::SMALLINT END AS flag_col,"
            "  CASE WHEN i % 23 = 0 THEN NULL "
            "       ELSE (DATE '2022-01-01' + ((i % 400)::INTEGER)) END AS ev_date,"
            "  CASE WHEN i % 29 = 0 THEN NULL "
            "       ELSE (TIMESTAMP '2023-06-01 00:00:00' + INTERVAL (i % 1440) MINUTE) END AS ev_ts,"
            "  CASE WHEN i % 20 = 0 THEN NULL ELSE (i % 100)::INTEGER END AS flt_col,"
            "  (i % 200)::UTINYINT AS u8_col "
            "FROM range(0, 8192) t(i);"
            "CHECKPOINT;");
        CHECK_TRUE(!res->HasError(), "seed & checkpoint metrics_events: " +
                                         (res->HasError() ? res->GetError() : "ok"));
    }
    return db_path;
}

void RunParityQuery(duckdb::Connection &con, TestPushdownTelemetry &telemetry,
                    const std::string &label, const std::string &sql,
                    bool expect_gpu_path,
                    duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> *spec_capture) {
    // 1. Native DuckDB ground-truth baseline.
    telemetry.ResetForQuery(false);
    auto expected = con.Query(sql);
    CHECK_TRUE(!expected->HasError(), label + " baseline DuckDB query failed: " +
                                          (expected->HasError() ? expected->GetError() : ""));

    // 2. Subtree pushdown execution on GPU (unless force-fallback is active or query forces fallback).
    {
        ScopedEnvVar no_fb1("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK", nullptr);
        ScopedEnvVar no_fb2("FORCE_CPU_FALLBACK", nullptr);
        telemetry.ResetForQuery(true);
        auto actual_gpu = con.Query(sql);
        CHECK_TRUE(telemetry.matched_count >= 1u, label + " matched leaf subtree");
        CHECK_TRUE(telemetry.executed, label + " executed matched subtree");
        if (expect_gpu_path) {
            CHECK_TRUE(!telemetry.used_cpu_fallback, label + " executed on GPU (used_cpu_fallback == false)");
        } else {
            CHECK_TRUE(telemetry.used_cpu_fallback, label + " gracefully fell back to CPU");
        }
        std::string diff;
        CHECK_TRUE(ResultsMatchExact(*expected, *actual_gpu, diff),
                   label + " GPU parity: " + diff);
        if (spec_capture) {
            *spec_capture = telemetry.last_spec;
        }
    }

    // 3. Forced CPU fallback via TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK=1.
    {
        ScopedEnvVar fb1("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK", "1");
        ScopedEnvVar no_fb2("FORCE_CPU_FALLBACK", nullptr);
        telemetry.ResetForQuery(true);
        auto actual_cpu = con.Query(sql);
        CHECK_TRUE(telemetry.matched_count >= 1u, label + " matched under TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK=1");
        CHECK_TRUE(telemetry.executed, label + " executed under TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK=1");
        CHECK_TRUE(telemetry.used_cpu_fallback, label + " used_cpu_fallback == true under TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK=1");
        std::string diff;
        CHECK_TRUE(ResultsMatchExact(*expected, *actual_cpu, diff),
                   label + " CPU-fallback parity: " + diff);
    }
}

void TestDirectStandaloneApi(duckdb::Connection &con) {
    using namespace duckdb;
    using namespace duckdb::tqex;

    con.BeginTransaction();
    const std::string sql = "SELECT COUNT(DISTINCT dist_col) FROM metrics_events";
    Parser parser;
    parser.ParseQuery(sql);
    CHECK_TRUE(!parser.statements.empty(), "direct API parser produced statement");
    Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    Optimizer optimizer(*planner.binder, *con.context);
    unique_ptr<LogicalOperator> plan = optimizer.Optimize(std::move(planner.plan));
    CHECK_TRUE(plan != nullptr, "direct API optimizer produced plan");

    LogicalOperator *agg_node = plan.get();
    while (agg_node && agg_node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
           !agg_node->children.empty()) {
        agg_node = agg_node->children[0].get();
    }
    CHECK_TRUE(agg_node && agg_node->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY,
               "direct API located LOGICAL_AGGREGATE_AND_GROUP_BY");

    shared_ptr<const FragmentSubtreeMultiAggSpec> spec;
    vector<ColumnBinding> bindings;
    vector<LogicalType> types;
    idx_t est_rows = 0;
    const bool matched = TryMatchLeafSubtreeMultiAgg(*con.context, *agg_node, spec, bindings,
                                                     types, est_rows);
    CHECK_TRUE(matched && spec != nullptr, "direct API TryMatchLeafSubtreeMultiAgg matched");
    CHECK_TRUE(bindings.size() == 1 && types.size() == 1 && types[0].id() == LogicalTypeId::BIGINT,
               "direct API bindings & types match single BIGINT COUNT(DISTINCT)");

    // Execute directly into ColumnDataCollection on GPU and verify hook_state.
    auto hook_state = make_shared_ptr<TqexClientContextState>();
    ThreadContext thread_ctx(*con.context);
    ExecutionContext exec_ctx(*con.context, thread_ctx, nullptr);

    {
        ScopedEnvVar no_fb1("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK", nullptr);
        ScopedEnvVar no_fb2("FORCE_CPU_FALLBACK", nullptr);
        ColumnDataCollection gpu_out(*con.context, types);
        bool used_fb = true;
        ExecuteFragmentSubtreeMultiAgg(exec_ctx, *spec, gpu_out, used_fb, hook_state.get());
        CHECK_TRUE(!used_fb, "direct API GPU execution used_cpu_fallback == false");
        CHECK_TRUE(gpu_out.Count() == 1, "direct API GPU output row count == 1");
        auto snap = hook_state->Snapshot();
        CHECK_TRUE(snap.kernel_tier == "fused", "direct API hook_state recorded kernel_tier == fused");
        CHECK_TRUE(snap.operator_family == "subtree_grouped_fixed_multi_agg",
                   "direct API hook_state recorded operator_family");

        // Compare against FORCE_CPU_FALLBACK=1.
        ScopedEnvVar fb("FORCE_CPU_FALLBACK", "1");
        ColumnDataCollection cpu_out(*con.context, types);
        bool used_fb_cpu = false;
        ExecuteFragmentSubtreeMultiAgg(exec_ctx, *spec, cpu_out, used_fb_cpu, hook_state.get());
        CHECK_TRUE(used_fb_cpu, "direct API FORCE_CPU_FALLBACK=1 set used_cpu_fallback == true");
        CHECK_TRUE(cpu_out.Count() == 1, "direct API CPU fallback output row count == 1");

        ColumnDataScanState s1, s2;
        DataChunk c1, c2;
        gpu_out.InitializeScan(s1);
        gpu_out.InitializeScanChunk(c1);
        cpu_out.InitializeScan(s2);
        cpu_out.InitializeScanChunk(c2);
        CHECK_TRUE(gpu_out.Scan(s1, c1) && cpu_out.Scan(s2, c2), "direct API scan succeeded");
        CHECK_TRUE(c1.GetValue(0, 0) == c2.GetValue(0, 0) &&
                       c1.GetValue(0, 0).GetValue<int64_t>() == 128LL,
                   "direct API COUNT(DISTINCT dist_col) == 128 on GPU and CPU");
        auto snap2 = hook_state->Snapshot();
        CHECK_TRUE(snap2.cpu_fallback_executions >= 1,
                   "direct API hook_state recorded cpu_fallback_executions");
    }
    con.Commit();
}

void TestPolicyGatesAndRejection(duckdb::Connection &ro_con) {
    using namespace duckdb;
    using namespace duckdb::tqex;

    auto plan_agg = [](Connection &con, const std::string &sql,
                       unique_ptr<LogicalOperator> &plan_owner) -> LogicalOperator * {
        Parser parser;
        parser.ParseQuery(sql);
        Planner planner(*con.context);
        planner.CreatePlan(std::move(parser.statements[0]));
        Optimizer optimizer(*planner.binder, *con.context);
        plan_owner = optimizer.Optimize(std::move(planner.plan));
        LogicalOperator *n = plan_owner.get();
        while (n && n->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
               !n->children.empty()) {
            n = n->children[0].get();
        }
        return n;
    };

    const std::string sql = "SELECT grp_key, COUNT(*) FROM metrics_events GROUP BY grp_key";

    ro_con.BeginTransaction();
    // 1. Threshold gate: TQEX_GPU_SUBTREE_MIN_ROWS > 8192 must reject.
    {
        ScopedEnvVar high_min("TQEX_GPU_SUBTREE_MIN_ROWS", "999999");
        unique_ptr<LogicalOperator> owner;
        LogicalOperator *agg = plan_agg(ro_con, sql, owner);
        shared_ptr<const FragmentSubtreeMultiAggSpec> spec;
        vector<ColumnBinding> bindings;
        vector<LogicalType> types;
        idx_t est = 0;
        CHECK_TRUE(!TryMatchLeafSubtreeMultiAgg(*ro_con.context, *agg, spec, bindings, types, est),
                   "MIN_ROWS=999999 rejects 8192-row table");
    }

    // 2. TQEX_GPU_SUBTREE_PUSHDOWN=0 disables matching.
    {
        ScopedEnvVar off("TQEX_GPU_SUBTREE_PUSHDOWN", "0");
        unique_ptr<LogicalOperator> owner;
        LogicalOperator *agg = plan_agg(ro_con, sql, owner);
        shared_ptr<const FragmentSubtreeMultiAggSpec> spec;
        vector<ColumnBinding> bindings;
        vector<LogicalType> types;
        idx_t est = 0;
        CHECK_TRUE(!TryMatchLeafSubtreeMultiAgg(*ro_con.context, *agg, spec, bindings, types, est),
                   "TQEX_GPU_SUBTREE_PUSHDOWN=0 disables matching");
    }

    // 3. TQEX_GPU_COLUMN_STORE=0 disables matching.
    {
        ScopedEnvVar off("TQEX_GPU_COLUMN_STORE", "0");
        unique_ptr<LogicalOperator> owner;
        LogicalOperator *agg = plan_agg(ro_con, sql, owner);
        shared_ptr<const FragmentSubtreeMultiAggSpec> spec;
        vector<ColumnBinding> bindings;
        vector<LogicalType> types;
        idx_t est = 0;
        CHECK_TRUE(!TryMatchLeafSubtreeMultiAgg(*ro_con.context, *agg, spec, bindings, types, est),
                   "TQEX_GPU_COLUMN_STORE=0 disables matching");
    }
    ro_con.Commit();

    // 4. In-memory read-write table must be rejected.
    {
        DuckDB mem_db(nullptr);
        Connection mem_con(mem_db);
        auto res = mem_con.Query(
            "CREATE TABLE mem_tbl AS SELECT (i % 10)::INTEGER AS k, i::BIGINT AS v "
            "FROM range(0, 2048) t(i);");
        CHECK_TRUE(!res->HasError(), "create in-memory table");
        mem_con.BeginTransaction();
        unique_ptr<LogicalOperator> owner;
        LogicalOperator *agg = plan_agg(mem_con, "SELECT k, COUNT(*) FROM mem_tbl GROUP BY k", owner);
        shared_ptr<const FragmentSubtreeMultiAggSpec> spec;
        vector<ColumnBinding> bindings;
        vector<LogicalType> types;
        idx_t est = 0;
        CHECK_TRUE(!TryMatchLeafSubtreeMultiAgg(*mem_con.context, *agg, spec, bindings, types, est),
                   "in-memory table rejected by read-only checkpoint check");
        mem_con.Commit();
    }
}

void TestZeroLibTorchLoaded() {
    std::ifstream maps("/proc/self/maps");
    CHECK_TRUE(maps.is_open(), "open /proc/self/maps");
    std::string line;
    bool saw_libtorch = false;
    bool saw_rocm_fast = false;
    while (std::getline(maps, line)) {
        if (line.find("libtqex_libtorch.so") != std::string::npos) {
            saw_libtorch = true;
        }
        if (line.find("libtqex_rocm_fast.so") != std::string::npos) {
            saw_rocm_fast = true;
        }
    }
    CHECK_TRUE(!saw_libtorch, "libtqex_libtorch.so MUST NOT be present in /proc/self/maps");
    CHECK_TRUE(saw_rocm_fast, "libtqex_rocm_fast.so WAS loaded for resident GPU execution");
}

} // namespace

int main() {
    ScopedEnvVar min_rows_env("TQEX_GPU_SUBTREE_MIN_ROWS", "1024");
    ScopedEnvVar enable_env("TQEX_GPU_SUBTREE_PUSHDOWN", "1");
    ScopedEnvVar store_env("TQEX_GPU_COLUMN_STORE", "1");

    const std::string db_path = CreateCheckpointedTestDb();

    {
        TestPushdownTelemetry telemetry;
        telemetry.hook_state = duckdb::make_shared_ptr<duckdb::tqex::TqexClientContextState>();

        duckdb::DBConfig cfg;
        cfg.options.access_mode = duckdb::AccessMode::READ_ONLY;

        duckdb::DuckDB ro_db(db_path, &cfg);
        duckdb::Connection con(ro_db);
        duckdb::OptimizerExtension ext;
        ext.optimize_function = TestOptimizeHook;
        ext.optimizer_info = duckdb::make_shared_ptr<TestOptimizerInfo>(&telemetry);
        duckdb::DBConfig::GetConfig(*con.context).optimizer_extensions.push_back(std::move(ext));

        // 1a. Pattern A grouped multi-agg with filters + COUNT/SUM/AVG/MIN/MAX/COUNT(DISTINCT).
        {
            duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
            RunParityQuery(
                con, telemetry, "PatternA_grouped_multi_agg_with_filters",
                "SELECT grp_key, COUNT(*), COUNT(val_i64), SUM(val_i64), AVG(val_i64), "
                "       MIN(val_i64), MAX(val_i64), COUNT(DISTINCT dist_col) "
                "FROM metrics_events "
                "WHERE flt_col >= 10 AND flt_col < 85 AND flt_col <> 42 AND id IS NOT NULL "
                "GROUP BY grp_key "
                "ORDER BY grp_key NULLS LAST",
                true, &spec);
            CHECK_TRUE(spec && !spec->is_topn_count && spec->keys.size() == 1 &&
                           spec->aggs.size() == 7 && spec->filters.size() >= 3,
                       "PatternA_grouped_multi_agg spec structure verified");
        }

        // 1b. Pattern A with temporal HOUR + DAY 2-key group-by + SUM(CASE) + COUNT FILTER.
        {
            duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
            RunParityQuery(
                con, telemetry, "PatternA_temporal_hour_day_and_cond_aggs",
                "SELECT EXTRACT(HOUR FROM ev_ts) AS h, EXTRACT(DAY FROM ev_date) AS d, "
                "       COUNT(*), SUM(val_i64), AVG(val_i64), "
                "       SUM(CASE WHEN flag_col = 2 THEN 1 ELSE 0 END), "
                "       COUNT(*) FILTER (WHERE flt_col > 50) "
                "FROM metrics_events "
                "WHERE ev_ts IS NOT NULL AND ev_date IS NOT NULL "
                "GROUP BY h, d "
                "ORDER BY h, d",
                true, &spec);
            CHECK_TRUE(spec && !spec->is_topn_count && spec->keys.size() == 2 &&
                           spec->aggs.size() == 5,
                       "PatternA_temporal spec has 2 temporal keys and 5 aggs");
        }

        // 1c. Pattern A with CASE_MAP key containing SQL NULLs (FixupCaseMapNullGroups on GPU).
        {
            duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
            RunParityQuery(
                con, telemetry, "PatternA_case_key_with_nulls_gpu",
                "SELECT CASE WHEN flag_col > 1 THEN 'high' ELSE 'low' END AS bucket, "
                "       COUNT(*), SUM(val_i64), AVG(val_i64), MIN(val_i64), MAX(val_i64) "
                "FROM metrics_events "
                "GROUP BY bucket "
                "ORDER BY bucket",
                true, &spec);
            CHECK_TRUE(spec && spec->keys.size() == 1 &&
                           spec->keys[0].wrapper_kind ==
                               duckdb::tqex::SubtreeMultiAggKeyWrapperKind::CASE_MAP,
                       "PatternA_case_key_with_nulls matched CASE_MAP wrapper");
        }

        // 1d. Pattern A with CASE_MAP key containing SQL NULLs + COUNT(DISTINCT) -> exact CPU fallback.
        {
            duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
            RunParityQuery(
                con, telemetry, "PatternA_case_key_nulls_with_count_distinct",
                "SELECT CASE WHEN flag_col > 1 THEN 'high' ELSE 'low' END AS bucket, "
                "       COUNT(*), COUNT(DISTINCT dist_col) "
                "FROM metrics_events "
                "GROUP BY bucket "
                "ORDER BY bucket",
                false, &spec);
            CHECK_TRUE(spec && spec->keys.size() == 1 &&
                           spec->keys[0].wrapper_kind ==
                               duckdb::tqex::SubtreeMultiAggKeyWrapperKind::CASE_MAP,
                       "PatternA_case_key_nulls_with_count_distinct matched CASE_MAP");
        }

        // 1e. Ungrouped empty-match aggregate (passes stats propagation: even flt_col=2 & odd flag_col=1 -> 0 rows)
        //     + IS NULL filter + UTINYINT widening.
        RunParityQuery(
            con, telemetry, "PatternA_ungrouped_empty_match",
            "SELECT COUNT(*), COUNT(val_i64), SUM(val_i64), AVG(val_i64), "
            "       MIN(val_i64), MAX(val_i64), "
            "       SUM(CASE WHEN flag_col = 1 THEN 1 ELSE 0 END) "
            "FROM metrics_events "
            "WHERE flt_col = 2 AND flag_col = 1",
            true, nullptr);

        RunParityQuery(
            con, telemetry, "PatternA_is_null_filter_and_utinyint",
            "SELECT u8_col, COUNT(*), SUM(u8_col), MIN(u8_col), MAX(u8_col) "
            "FROM metrics_events "
            "WHERE flt_col IS NULL "
            "GROUP BY u8_col "
            "ORDER BY u8_col",
            true, nullptr);

        // 2. Ungrouped COUNT(DISTINCT) fast path (`res_distinct_i64`).
        {
            duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
            RunParityQuery(
                con, telemetry, "Ungrouped_count_distinct_fast_path",
                "SELECT COUNT(DISTINCT dist_col) FROM metrics_events",
                true, &spec);
            CHECK_TRUE(spec && !spec->is_topn_count && spec->keys.empty() &&
                           spec->filters.empty() && spec->aggs.size() == 1 &&
                           spec->aggs[0].gpu_agg.kind ==
                               tqex_gpu_store::MA_AGG_COUNT_DISTINCT_I64,
                       "Ungrouped_count_distinct_fast_path matched res_distinct_i64 shape");
        }

        // 3a. Pattern B TOP_N over GROUP BY k ORDER BY COUNT(*) DESC, k ASC LIMIT K OFFSET O.
        {
            duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
            RunParityQuery(
                con, telemetry, "PatternB_topn_count_limit_offset",
                "SELECT wide_key, COUNT(*) AS cnt "
                "FROM metrics_events "
                "GROUP BY wide_key "
                "ORDER BY cnt DESC, wide_key ASC NULLS LAST "
                "LIMIT 7 OFFSET 3",
                true, &spec);
            CHECK_TRUE(spec && spec->is_topn_count && spec->topn_limit == 7 &&
                           spec->topn_offset == 3 && !spec->topn_has_filter_ne,
                       "PatternB_topn_count_limit_offset matched Pattern B");
        }

        // 3b. Pattern B TOP_N with `wide_key <> 5` filter.
        {
            duckdb::shared_ptr<const duckdb::tqex::FragmentSubtreeMultiAggSpec> spec;
            RunParityQuery(
                con, telemetry, "PatternB_topn_count_with_ne_filter",
                "SELECT wide_key, COUNT(*) AS cnt "
                "FROM metrics_events "
                "WHERE wide_key <> 5 "
                "GROUP BY wide_key "
                "ORDER BY cnt DESC, wide_key ASC NULLS LAST "
                "LIMIT 10 OFFSET 2",
                true, &spec);
            CHECK_TRUE(spec && spec->is_topn_count && spec->topn_has_filter_ne &&
                           spec->topn_filter_ne_val == 5LL &&
                           spec->topn_limit == 10 && spec->topn_offset == 2,
                       "PatternB_topn_count_with_ne_filter matched Pattern B with NE filter");
        }

        // 4. Direct standalone API & policy gate checks.
        telemetry.ResetForQuery(false);
        TestDirectStandaloneApi(con);
        TestPolicyGatesAndRejection(con);

        // 5. Zero-LibTorch check.
        TestZeroLibTorchLoaded();
    }

    std::remove(db_path.c_str());
    std::remove((db_path + ".wal").c_str());

    if (g_failures == 0) {
        std::cout << "ALL fragment_subtree_multi_agg tests PASSED (0 failures)." << std::endl;
        return 0;
    }
    std::cerr << "FAILED: " << g_failures << " check(s) failed." << std::endl;
    return 1;
}
