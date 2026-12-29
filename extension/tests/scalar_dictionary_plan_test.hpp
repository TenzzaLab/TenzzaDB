// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Copyright 2026 TenzzaLab
// Retired scalar dictionary (LocalDictPreAgg / agg.a3_compressed_preagg) fail-closed & parity tests.
// Included into extension/tests/fragment_executor_test.cpp (strict -std=c++11).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/operators/agg_sink.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_extension.hpp"

namespace {

void RunScalarDictPlanOnceAndContractTests() {
#ifdef TENZZA_PACKED_VARCHAR_130
    using namespace duckdb::tenzza;
    const std::string p_elig = "/tmp/tenzza_r12_sd_elig.tzdb";
    struct TmpTzdbCleaner {
        std::string path;
        ~TmpTzdbCleaner() { std::remove(path.c_str()); }
    } cleaner{p_elig};
    std::remove(p_elig.c_str());

    duckdb::DuckDB db(nullptr);
    duckdb::TenzzaExtension ext;
    ext.Load(db);
    duckdb::Connection con(db);
    CHECK_TRUE(!con.Query("SET threads=1")->HasError(), "R12-SD: SET threads=1 ok");
    CHECK_TRUE(!con.Query("SET tenzza_execution_mode='duckdb'")->HasError(),
               "R12-SD: SET tenzza_execution_mode='duckdb' ok");
    CHECK_TRUE(!con.Query("COPY (SELECT CASE WHEN i%17=0 THEN NULL WHEN i%11=0 THEN '' "
                          "ELSE 'e_' || CAST(i%41 AS VARCHAR) END AS v FROM range(131072) t(i)) "
                          "TO '" + p_elig + "' (FORMAT tenzza, RG_SIZE 16384)")
                    ->HasError(),
               "R12-SD: write eligible tzdb ok");

    auto find_agg = [](ExecNode &n) -> ExecNode * {
        ExecNode *cur = &n;
        for (int h = 0; h < 8 && cur != nullptr; ++h) {
            if (cur->kind == ExecNodeKind::AGGREGATE) return cur;
            cur = (!cur->children.empty() && cur->children[0]) ? cur->children[0].get() : nullptr;
        }
        return nullptr;
    };

    auto lower_and_opt = [&](const std::string &sql, ExecutionTier tier, const std::string &fv,
                             duckdb::shared_ptr<ExecNode> &root_out, std::string &opt_err_out) -> bool {
        opt_err_out.clear();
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
        const bool ok = RunExecTreePostOptimizerWithTelemetry(
            con.context.get(), *root_out, 0, tier, fv, no_disabled, nullptr, nullptr, &opt_err_out);
        con.context->transaction.Commit();
        return ok;
    };

    const std::string sql_elig =
        "SELECT count(DISTINCT lower(v)), sum(length(trim(v))), "
        "count(*) FILTER (WHERE starts_with(v, 'absent')) "
        "FROM tenzza_scan_tzdb('" + p_elig + "')";

    // 1. TZDB scalar aggregate under Tier2Spec never stamps retired LocalDictPreAgg/A3 and executes with exact parity.
    std::vector<RowValue> elig_expected;
    {
        auto oracle_res = con.Query(sql_elig);
        CHECK_TRUE(oracle_res && !oracle_res->HasError(), "R12-SD: CPU oracle for scalar query ok");
        if (oracle_res && !oracle_res->HasError()) {
            elig_expected = CollectionToRows(oracle_res->Collection());
        }
        duckdb::shared_ptr<ExecNode> root;
        std::string opt_err;
        CHECK_TRUE(lower_and_opt(sql_elig, ExecutionTier::Tier2Spec, "", root, opt_err),
                   "R12-SD: plan scalar query ok: " + opt_err);
        ExecNode *agg = root ? find_agg(*root) : nullptr;
        CHECK_TRUE(agg != nullptr &&
                       agg->phys_plan.agg_dispatch != AggDispatchKind::LocalDictPreAgg &&
                       agg->phys_plan.agg_strategy != AggStrategy::TwoStageCompressed &&
                       agg->phys_plan.selected_variant != "agg.a3_compressed_preagg" &&
                       agg->phys_plan.prebuilt_scalar_dict_plan == nullptr,
                   "R12-SD: retired LocalDictPreAgg is never stamped under Tier2Spec");
        if (agg) {
            con.context->transaction.BeginTransaction();
            duckdb::ColumnDataCollection gpu_coll(*con.context, root->output_types);
            duckdb::ThreadContext tctx(*con.context);
            duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
            ExecutionStats exec_stats;
            ExecuteExecTreeOnGpu(ectx, *root, "", 0, gpu_coll, exec_stats, nullptr);
            con.context->transaction.Commit();
            std::string diff;
            CHECK_TRUE(!HasExecutedVariant(exec_stats, "agg.a3_compressed_preagg") &&
                           CompareRows(CollectionToRows(gpu_coll), elig_expected, false, diff),
                       "R12-SD: scalar query executes natively without A3 with exact parity: " + diff);
        }
    }

    // 2. Forcing retired variants fails closed with INELIGIBLE_FORCED_VARIANT in optimizer and executor.
    {
        const char *retired_vars[] = {
            "agg.a3_compressed_preagg",
            "agg.l2_radix_bitmask_distinct",
            "str.short_key128",
        };
        for (size_t i = 0u; i < sizeof(retired_vars) / sizeof(retired_vars[0]); ++i) {
            duckdb::shared_ptr<ExecNode> root;
            std::string opt_err;
            const bool opt_ok =
                lower_and_opt(sql_elig, ExecutionTier::Tier2Spec, retired_vars[i], root, opt_err);
            CHECK_TRUE(!opt_ok && opt_err.find("INELIGIBLE_FORCED_VARIANT") != std::string::npos,
                       std::string("R12-SD: optimizer fails closed on retired ") + retired_vars[i] + ": " + opt_err);
            ExecNode *agg = root ? find_agg(*root) : nullptr;
            if (agg) {
                con.context->transaction.BeginTransaction();
                duckdb::ThreadContext tctx(*con.context);
                duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
                ExecutionStats st;
                ExecRuntimeState rstate(ectx, 0, retired_vars[i], st, nullptr);
                bool threw_inelig = false;
                try {
                    GpuAggSink sink(rstate, *agg, agg->phys_plan, static_cast<DeviceId>(0));
                    (void)sink.ExecuteDirect(nullptr, nullptr);
                } catch (const duckdb::NotImplementedException &ex) {
                    threw_inelig = (std::string(ex.what()).find("INELIGIBLE_FORCED_VARIANT") != std::string::npos);
                }
                con.context->transaction.Rollback(nullptr);
                CHECK_TRUE(threw_inelig,
                           std::string("R12-SD: executor fails closed on retired ") + retired_vars[i]);
            }
        }
    }

    // 3. Stale LocalDictPreAgg dispatch enum routes cleanly via GpuAggSink directly with exact parity.
    {
        duckdb::shared_ptr<ExecNode> root;
        std::string opt_err;
        CHECK_TRUE(lower_and_opt(sql_elig, ExecutionTier::Tier2Spec, "", root, opt_err),
                   "R12-SD: plan query for stale dispatch fallback ok");
        ExecNode *agg = root ? find_agg(*root) : nullptr;
        CHECK_TRUE(agg != nullptr, "R12-SD: found AGGREGATE for stale dispatch test");
        if (agg) {
            agg->phys_plan.agg_dispatch = AggDispatchKind::LocalDictPreAgg;
            agg->phys_plan.prebuilt_scalar_dict_plan.reset();
            con.context->transaction.BeginTransaction();
            duckdb::ThreadContext tctx(*con.context);
            duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
            ExecutionStats st;
            ExecRuntimeState rstate(ectx, 0, "", st, nullptr);
            GpuAggSink sink(rstate, *agg, agg->phys_plan, static_cast<DeviceId>(0));
            DeviceTable dt = sink.ExecuteDirect(nullptr, nullptr);
            duckdb::ColumnDataCollection out_coll(*con.context, agg->output_types);
            DownloadTableToCollection(*con.context, dt, 0, out_coll);
            con.context->transaction.Commit();
            std::string diff;
            CHECK_TRUE(agg->phys_plan.agg_dispatch == AggDispatchKind::LocalDictPreAgg &&
                           !HasExecutedVariant(st, "agg.a3_compressed_preagg") &&
                           out_coll.Count() == 1u &&
                           ((root.get() != agg) ||
                            CompareRows(CollectionToRows(out_coll), elig_expected, false, diff)),
                       "R12-SD: stale LocalDictPreAgg dispatch routes cleanly via GpuAggSink: " + diff);
        }
    }

    std::cout << "[PASS] R12-SD Retired LocalDictPreAgg fail-closed & parity tests" << std::endl;
#endif
}

} // namespace
