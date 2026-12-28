// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Copyright 2026 TenzzaLab
// Scalar dictionary plan-once, contract, live VRAM preflight, and AQE tests.
// Included into extension/tests/fragment_executor_test.cpp (strict -std=c++11).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/operators/agg_sink.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_extension.hpp"

namespace {

void RunScalarDictLiveVramPreflightUnitTests() {
    using namespace duckdb::tenzza;
    static const uint64_t kSafetyMargin = 2560ULL << 20;
    static const uint64_t kLowHeadroomFloor = 256ULL << 20;
    static const uint64_t kLowHeadroomFlatCap = 16ULL << 20;

    ast_analysis::LocalDictPreAggPlanAst synth;
    synth.total_rewritten_aggs = 1u;
    synth.bound_total_rows = 4000000ULL;
    synth.bound_rg_count = 256u;
    synth.bound_upper_entries = 1000000ULL;
    synth.bound_upper_dict_bytes = 10000000ULL;
    synth.bound_hard_flat_cap = 1536ULL << 20;

    // 1. Tight low headroom (270 MiB): conservative prepare peak drops remaining headroom
    //    below the 256 MiB flat-capacity floor and flags pressure.
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_tight =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, 270ULL << 20, 0ULL);
    CHECK_TRUE(pf_tight.prepare_peak_bytes >= 36000000ULL &&
                   pf_tight.avail_at_prepare_check < kLowHeadroomFloor &&
                   pf_tight.prep_max_flat_bytes == 0ULL &&
                   pf_tight.under_live_pressure,
               "R12-SD: warm 270MiB/1M-entry/10MB-dict/1-agg preflight accounts for prepare peak and flags pressure");

    // 2. Lower safe side strictly below the 2560 MiB margin (2048 MiB): whole interval stays
    //    within [256 MiB, 2560 MiB], admitting up to 16 MiB.
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_low_safe =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, 2048ULL << 20, 0ULL);
    CHECK_TRUE(pf_low_safe.avail_at_prepare_check >= kLowHeadroomFloor &&
                   pf_low_safe.avail_at_prepare_check <= kSafetyMargin &&
                   pf_low_safe.prep_max_flat_bytes == kLowHeadroomFlatCap &&
                   !pf_low_safe.under_live_pressure,
               "R12-SD: lower safe side 2048MiB stays below margin and passes preflight");

    // 3. Exact 2560 MiB threshold (lower safe boundary): remaining headroom cannot exceed
    //    margin, so minimum flat capacity across [avail_at_prepare_check, 2560 MiB] is 16 MiB.
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_exact_margin =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, kSafetyMargin, 0ULL);
    CHECK_TRUE(pf_exact_margin.avail_at_prepare_check >= kLowHeadroomFloor &&
                   pf_exact_margin.avail_at_prepare_check <= kSafetyMargin &&
                   pf_exact_margin.prep_max_flat_bytes == kLowHeadroomFlatCap &&
                   !pf_exact_margin.under_live_pressure,
               "R12-SD: exact 2560MiB threshold stays on safe 16MiB branch and passes preflight");

    // 4. Crossing 1 byte above exact margin (2560 MiB + 1): interval crosses discontinuity
    //    (lower <= margin < upper), minimum flat capacity drops to 0 B and flags pressure.
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_just_above_margin =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, kSafetyMargin + 1ULL, 0ULL);
    CHECK_TRUE(pf_just_above_margin.avail_at_prepare_check <= kSafetyMargin &&
                   pf_just_above_margin.prep_max_flat_bytes == 0ULL &&
                   pf_just_above_margin.under_live_pressure,
               "R12-SD: 2560MiB+1 crossing hits discontinuity and flags pressure for non-empty dict");

    // 5. 2610 MiB discontinuity crossing: conservative lower bound (~2533 MiB) is <= 2560 MiB
    //    while actual allocation (~40 MiB) can leave ~2570 MiB (~3.33 MiB flat cap). Interval
    //    minimum across [avail_at_prepare_check, 2610 MiB] hits 0 B so AQE routes pre-scan.
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_cross_2610 =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, 2610ULL << 20, 0ULL);
    CHECK_TRUE(pf_cross_2610.avail_at_prepare_check >= kLowHeadroomFloor &&
                   pf_cross_2610.avail_at_prepare_check <= kSafetyMargin &&
                   pf_cross_2610.prep_max_flat_bytes == 0ULL &&
                   pf_cross_2610.under_live_pressure,
               "R12-SD: 2610MiB crossing discontinuity sets min flat cap to 0 and flags pressure");

    // 5b. Empty dictionary (0 B) crossing 2610 MiB still has 0 B min flat cap without pressure.
    ast_analysis::LocalDictPreAggPlanAst synth_empty = synth;
    synth_empty.bound_upper_dict_bytes = 0ULL;
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_cross_2610_empty =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth_empty, 2610ULL << 20, 0ULL);
    CHECK_TRUE(pf_cross_2610_empty.prep_max_flat_bytes == 0ULL &&
                   !pf_cross_2610_empty.under_live_pressure,
               "R12-SD: empty 0B dict at 2610MiB crossing does not falsely flag pressure");

    // 6. Strictly above margin on both ends (2650 MiB) where (lower - margin) / 3 < 10 MB:
    //    still rejected before scan.
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_above_tight =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, 2650ULL << 20, 0ULL);
    CHECK_TRUE(pf_above_tight.avail_at_prepare_check > kSafetyMargin &&
                   pf_above_tight.prep_max_flat_bytes < synth.bound_upper_dict_bytes &&
                   pf_above_tight.under_live_pressure,
               "R12-SD: 2650MiB above margin but below 3x dict capacity flags pressure");

    // 7. Upper safe side exact threshold and comfortably above margin (2700 MiB & 4 GiB).
    const uint64_t exact_upper_safe_hr =
        kSafetyMargin + pf_exact_margin.prepare_peak_bytes + 3ULL * synth.bound_upper_dict_bytes;
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_upper_just_below =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, exact_upper_safe_hr - 1ULL, 0ULL);
    CHECK_TRUE(pf_upper_just_below.avail_at_prepare_check > kSafetyMargin &&
                   pf_upper_just_below.prep_max_flat_bytes < synth.bound_upper_dict_bytes &&
                   pf_upper_just_below.under_live_pressure,
               "R12-SD: 1B below exact upper safe threshold flags pressure");
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_upper_exact =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, exact_upper_safe_hr, 0ULL);
    CHECK_TRUE(pf_upper_exact.avail_at_prepare_check > kSafetyMargin &&
                   pf_upper_exact.prep_max_flat_bytes == synth.bound_upper_dict_bytes &&
                   !pf_upper_exact.under_live_pressure,
               "R12-SD: exact upper safe threshold passes preflight");
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_upper_safe =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, 2700ULL << 20, 0ULL);
    CHECK_TRUE(pf_upper_safe.avail_at_prepare_check > kSafetyMargin &&
                   pf_upper_safe.prep_max_flat_bytes >= synth.bound_upper_dict_bytes &&
                   !pf_upper_safe.under_live_pressure,
               "R12-SD: upper safe side 2700MiB above margin passes preflight");
    const agg_sink_detail::ScalarDictLiveVramPreflight pf_ample =
        agg_sink_detail::EvaluateScalarDictLiveVramPreflight(synth, 4ULL << 30, 0ULL);
    CHECK_TRUE(!pf_ample.under_live_pressure,
               "R12-SD: ample 4GiB headroom passes preflight");
}

void RunScalarDictPlanOnceAndContractTests() {
    RunScalarDictLiveVramPreflightUnitTests();
#ifdef TENZZA_PACKED_VARCHAR_130
    using namespace duckdb::tenzza;
    const std::string p_elig = "/tmp/tenzza_r12_sd_elig.tzdb";
    const std::string p_small = "/tmp/tenzza_r12_sd_small.tzdb";
    const std::string p_mixed = "/tmp/tenzza_r12_sd_mixed.tzdb";
    const std::string p_cap = "/tmp/tenzza_r12_sd_cap.tzdb";
    struct TmpTzdbCleaner {
        std::vector<std::string> paths;
        ~TmpTzdbCleaner() {
            for (size_t i = 0u; i < paths.size(); ++i) {
                std::remove(paths[i].c_str());
            }
        }
    } cleaner{{p_elig, p_small, p_mixed, p_cap}};
    for (size_t i = 0u; i < cleaner.paths.size(); ++i) {
        std::remove(cleaner.paths[i].c_str());
    }

    duckdb::DuckDB db(nullptr);
    duckdb::TenzzaExtension ext;
    ext.Load(db);
    duckdb::Connection con(db);
    CHECK_TRUE(!con.Query("SET threads=1")->HasError(), "R12-SD: SET threads=1 ok");
    CHECK_TRUE(!con.Query("SET tenzza_execution_mode='duckdb'")->HasError(),
               "R12-SD: SET tenzza_execution_mode='duckdb' ok");
    CHECK_TRUE(!con.Query("CREATE TABLE plain_tbl AS "
                          "SELECT CASE WHEN i%17=0 THEN NULL ELSE 'p_' || CAST(i%37 AS VARCHAR) END AS v "
                          "FROM range(131072) t(i)")
                    ->HasError(),
               "R12-SD: create plain_tbl ok");
    CHECK_TRUE(!con.Query("COPY (SELECT CASE WHEN i%17=0 THEN NULL WHEN i%11=0 THEN '' "
                          "ELSE 'e_' || CAST(i%41 AS VARCHAR) END AS v FROM range(131072) t(i)) "
                          "TO '" + p_elig + "' (FORMAT tenzza, RG_SIZE 16384)")
                    ->HasError(),
               "R12-SD: write eligible tzdb ok");
    CHECK_TRUE(!con.Query("COPY (SELECT CASE WHEN i%13=0 THEN NULL "
                          "ELSE 's_' || CAST(i%29 AS VARCHAR) END AS v FROM range(50000) t(i)) "
                          "TO '" + p_small + "' (FORMAT tenzza, RG_SIZE 16384)")
                    ->HasError(),
               "R12-SD: write <100k tzdb ok");
    CHECK_TRUE(!con.Query("COPY (SELECT CASE WHEN i < 65536 THEN 'd_' || CAST(i%19 AS VARCHAR) "
                          "ELSE 'u_' || CAST(i AS VARCHAR) END AS v FROM range(114688) t(i)) "
                          "TO '" + p_mixed + "' (FORMAT tenzza, RG_SIZE 16384)")
                    ->HasError(),
               "R12-SD: write mixed dict+raw tzdb ok");
    CHECK_TRUE(!con.Query("COPY (SELECT CASE WHEN (i % 16384) = 0 THEN NULL "
                          "ELSE 'b_' || CAST(i % 4096 AS VARCHAR) END AS v FROM range(131072) t(i)) "
                          "TO '" + p_cap + "' (FORMAT tenzza, RG_SIZE 16384)")
                    ->HasError(),
               "R12-SD: write rows/4+NULL boundary tzdb ok");

    // Verify physical TZDB codecs actually exercise mixed dict+raw and all-dict rows/4+NULL.
    {
        std::string oerr;
        std::shared_ptr<TzdbTableHandle> tz_mix = TzdbTableHandle::Open(p_mixed, oerr);
        CHECK_TRUE(tz_mix != nullptr, "R12-SD: open mixed tzdb ok: " + oerr);
        bool saw_dict = false, saw_raw = false;
        if (tz_mix) {
            for (uint32_t rg = 0u; rg < tz_mix->rg_count(); ++rg) {
                const uint8_t ic = tz_mix->chunk(0u, rg).inner_codec;
                if (ic == TZDB_INNER_VARCHAR_DICT_SUBSTREAM || ic == TZDB_INNER_VARCHAR_SORTED_FC_DICT) saw_dict = true;
                if (ic == TZDB_INNER_VARCHAR_RAW) saw_raw = true;
            }
        }
        CHECK_TRUE(saw_dict && saw_raw, "R12-SD: mixed tzdb contains both dict and raw RGs");

        std::shared_ptr<TzdbTableHandle> tz_cap = TzdbTableHandle::Open(p_cap, oerr);
        CHECK_TRUE(tz_cap != nullptr && tz_cap->total_rows() == 131072ULL,
                   "R12-SD: open cap boundary tzdb ok");
        uint64_t sum_slots = 0ULL;
        bool all_dict = true, saw_null = false;
        if (tz_cap) {
            for (uint32_t rg = 0u; rg < tz_cap->rg_count(); ++rg) {
                const TzdbChunkDesc &cd = tz_cap->chunk(0u, rg);
                if (cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
                    cd.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
                    all_dict = false;
                }
                if (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.null_count > 0ULL) {
                    saw_null = true;
                }
                if (cd.extra_u32_0 > 0u) sum_slots += static_cast<uint64_t>(cd.extra_u32_0 - 1u);
            }
        }
        CHECK_TRUE(all_dict && saw_null && sum_slots == 32768ULL,
                   "R12-SD: cap boundary tzdb is all-dict with sum_slots == rows/4 (32768) + NULL");
    }

    auto find_agg = [](ExecNode &n) -> ExecNode * {
        ExecNode *cur = &n;
        for (int h = 0; h < 8 && cur != nullptr; ++h) {
            if (cur->kind == ExecNodeKind::AGGREGATE) return cur;
            cur = (!cur->children.empty() && cur->children[0]) ? cur->children[0].get() : nullptr;
        }
        return nullptr;
    };

    auto lower_and_opt = [&](const std::string &sql, ExecutionTier tier, const std::string &fv,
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
            con.context.get(), *root_out, 0, tier, fv, no_disabled, nullptr, nullptr, &opt_err);
        con.context->transaction.Commit();
        return ok;
    };

    const std::string sql_elig =
        "SELECT count(DISTINCT lower(v)), sum(length(trim(v))), "
        "count(*) FILTER (WHERE starts_with(v, 'absent')) "
        "FROM tenzza_scan_tzdb('" + p_elig + "')";
    const std::string sql_small =
        "SELECT count(DISTINCT lower(v)), sum(length(trim(v))) "
        "FROM tenzza_scan_tzdb('" + p_small + "')";
    const std::string sql_mixed =
        "SELECT count(DISTINCT lower(v)), sum(length(trim(v))) "
        "FROM tenzza_scan_tzdb('" + p_mixed + "')";
    const std::string sql_cap =
        "SELECT count(DISTINCT lower(v)), sum(length(trim(v))) "
        "FROM tenzza_scan_tzdb('" + p_cap + "')";
    const std::string sql_filtered =
        "SELECT count(DISTINCT lower(v)), sum(length(trim(v))) "
        "FROM tenzza_scan_tzdb('" + p_elig + "') WHERE v IS NOT NULL";
    const std::string sql_plain =
        "SELECT count(DISTINCT lower(v)), sum(length(trim(v))) FROM plain_tbl";

    // 1. Eligible TZDB query under Tier2Spec stamps explicit bound LocalDictPreAgg once and executes on A3.
    std::vector<RowValue> elig_expected;
    {
        auto oracle_res = con.Query(sql_elig);
        CHECK_TRUE(oracle_res && !oracle_res->HasError(), "R12-SD: CPU oracle for eligible query ok");
        if (oracle_res && !oracle_res->HasError()) {
            elig_expected = CollectionToRows(oracle_res->Collection());
        }
        duckdb::shared_ptr<ExecNode> root;
        CHECK_TRUE(lower_and_opt(sql_elig, ExecutionTier::Tier2Spec, "", root),
                   "R12-SD: plan eligible scalar dict ok");
        ExecNode *agg = root ? find_agg(*root) : nullptr;
        CHECK_TRUE(agg != nullptr, "R12-SD: found eligible AGGREGATE node");
        if (agg) {
            const auto compiled =
                std::static_pointer_cast<const ast_analysis::LocalDictPreAggPlanAst>(
                    agg->phys_plan.prebuilt_scalar_dict_plan);
            CHECK_TRUE(agg->phys_plan.agg_dispatch == AggDispatchKind::LocalDictPreAgg &&
                           agg->phys_plan.agg_strategy == AggStrategy::TwoStageCompressed &&
                           agg->phys_plan.selected_variant == "agg.a3_compressed_preagg" &&
                           agg->phys_plan.aot_gate_class == AotGateClass::DataFeatureDependent &&
                           agg->phys_plan.data_feature_trust == DataFeatureTrust::StorageMetadataExact &&
                           compiled != nullptr && compiled->scalar_bound_verified &&
                           agg->phys_plan.expr_plan != nullptr && agg->phys_plan.expr_plan->compiled,
                       "R12-SD: eligible TZDB stamps LocalDictPreAgg + StorageMetadataExact + expr_plan");
            con.context->transaction.BeginTransaction();
            duckdb::ColumnDataCollection gpu_coll(*con.context, root->output_types);
            duckdb::ThreadContext tctx(*con.context);
            duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
            ExecutionStats exec_stats;
            ExecuteExecTreeOnGpu(ectx, *root, "", 0, gpu_coll, exec_stats, nullptr);
            con.context->transaction.Commit();
            std::string diff;
            CHECK_TRUE(HasExecutedVariant(exec_stats, "agg.a3_compressed_preagg") &&
                           CompareRows(CollectionToRows(gpu_coll), elig_expected, false, diff),
                       "R12-SD: eligible TZDB executes on agg.a3_compressed_preagg with exact parity: " + diff);
        }
    }

    // 2. Unfit capabilities, Tier1Base, forced non-A3 variant, scan filter, plain table -> ordinary plan.
    {
        struct UnfitCase {
            const char *name;
            std::string sql;
            ExecutionTier tier;
            std::string fv;
        };
        std::vector<UnfitCase> cases;
        cases.push_back(UnfitCase{"tier1_disable", sql_elig, ExecutionTier::Tier1Base, ""});
        cases.push_back(UnfitCase{"forced_u4", sql_elig, ExecutionTier::Tier2Spec, "agg.u4_ungrouped"});
        cases.push_back(UnfitCase{"forced_unicode_case", sql_elig, ExecutionTier::Tier2Spec, "str.unicode_case_2pass"});
        cases.push_back(UnfitCase{"below_100k", sql_small, ExecutionTier::Tier2Spec, ""});
        cases.push_back(UnfitCase{"mixed_dict_raw", sql_mixed, ExecutionTier::Tier2Spec, ""});
        cases.push_back(UnfitCase{"rows_div_4_plus_null", sql_cap, ExecutionTier::Tier2Spec, ""});
        cases.push_back(UnfitCase{"scan_filter", sql_filtered, ExecutionTier::Tier2Spec, ""});
        cases.push_back(UnfitCase{"non_tzdb_table", sql_plain, ExecutionTier::Tier2Spec, ""});
        cases.push_back(UnfitCase{"forced_a3_failed_mixed", sql_mixed, ExecutionTier::Tier2Spec, "agg.a3_compressed_preagg"});
        cases.push_back(UnfitCase{"forced_a3_failed_filtered", sql_filtered, ExecutionTier::Tier2Spec, "agg.a3_compressed_preagg"});
        for (size_t i = 0u; i < cases.size(); ++i) {
            duckdb::shared_ptr<ExecNode> root;
            CHECK_TRUE(lower_and_opt(cases[i].sql, cases[i].tier, cases[i].fv, root),
                       std::string("R12-SD: plan unfit case ok: ") + cases[i].name);
            ExecNode *agg = root ? find_agg(*root) : nullptr;
            CHECK_TRUE(agg != nullptr &&
                           agg->phys_plan.agg_dispatch != AggDispatchKind::LocalDictPreAgg &&
                           agg->phys_plan.agg_strategy != AggStrategy::TwoStageCompressed &&
                           agg->phys_plan.selected_variant != "agg.a3_compressed_preagg" &&
                           agg->phys_plan.prebuilt_scalar_dict_plan == nullptr,
                       std::string("R12-SD: unfit case gets ordinary plan from start: ") + cases[i].name);
        }

        // Non-A3 forced variant executes end-to-end on eligible TZDB without A3 and preserves parity.
        {
            duckdb::shared_ptr<ExecNode> root;
            CHECK_TRUE(lower_and_opt(sql_elig, ExecutionTier::Tier2Spec, "str.unicode_case_2pass", root),
                       "R12-SD: plan non-A3 forced variant override ok");
            CHECK_TRUE(root != nullptr &&
                           !IsForcedVariantEligibleForExecTree(*root, "agg.a3_compressed_preagg") &&
                           !IsForcedVariantEligibleForExecTree(*root, "agg.u4_ungrouped") &&
                           IsForcedVariantEligibleForExecTree(*root, "str.unicode_case_2pass"),
                       "R12-SD: whole-tree forced variant eligibility rejects pure scalar a3/u4 and allows str.unicode_case_2pass");
            if (root) {
                con.context->transaction.BeginTransaction();
                duckdb::ColumnDataCollection gpu_coll(*con.context, root->output_types);
                duckdb::ThreadContext tctx(*con.context);
                duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
                ExecutionStats exec_stats;
                ExecuteExecTreeOnGpu(ectx, *root, "str.unicode_case_2pass", 0, gpu_coll, exec_stats, nullptr);
                con.context->transaction.Commit();
                std::string diff;
                CHECK_TRUE(HasExecutedVariant(exec_stats, "str.unicode_case_2pass") &&
                               !HasExecutedVariant(exec_stats, "agg.a3_compressed_preagg") &&
                               CompareRows(CollectionToRows(gpu_coll), elig_expected, false, diff),
                           "R12-SD: non-A3 forced override executes str.unicode_case_2pass without A3: " + diff);
            }
        }

        // Legacy AnalyzeLocalDictPreAggPlan rejects ALL scalar nodes (including below_filter scalars)
        // before running AnalyzeLocalDictPreAggPlanAst.
        {
            const std::string sql_below_filter_scalar =
                "SELECT count(*), count(v) FROM tenzza_scan_tzdb('" + p_elig + "') WHERE length(v) > 1";
            duckdb::shared_ptr<ExecNode> root;
            CHECK_TRUE(lower_and_opt(sql_below_filter_scalar, ExecutionTier::Tier2Spec, "", root),
                       "R12-SD: plan below_filter scalar query ok");
            ExecNode *agg = root ? find_agg(*root) : nullptr;
            CHECK_TRUE(agg != nullptr && agg->children.size() == 1u && agg->children[0],
                       "R12-SD: found below_filter scalar AGGREGATE");
            if (agg && agg->children.size() == 1u && agg->children[0]) {
                // If DuckDB pushed the filter into SEQ_SCAN::table_filters, lift it to an explicit
                // FILTER node so AnalyzeLocalDictPreAggPlanAst genuinely sees below_filter != nullptr.
                ExecNode *parent = agg;
                while (parent->children.size() == 1u && parent->children[0] &&
                       parent->children[0]->kind == ExecNodeKind::PROJECTION) {
                    parent = parent->children[0].get();
                }
                ExecNode *ch = (parent->children.size() == 1u) ? parent->children[0].get() : nullptr;
                const bool has_scan_tf =
                    ch && ch->kind == ExecNodeKind::SEQ_SCAN && ch->table_filters &&
                    !ch->table_filters->filters.empty();
                const bool has_scan_exprs =
                    ch && ch->kind == ExecNodeKind::SEQ_SCAN && !ch->expressions.empty();
                if (ch && (has_scan_tf || has_scan_exprs) && !ch->output_bindings.empty() &&
                    !ch->output_types.empty()) {
                    auto flt = duckdb::make_shared_ptr<ExecNode>();
                    flt->kind = ExecNodeKind::FILTER;
                    flt->original_type = duckdb::LogicalOperatorType::LOGICAL_FILTER;
                    flt->output_bindings = ch->output_bindings;
                    flt->output_types = ch->output_types;
                    if (has_scan_tf) {
                        for (auto it = ch->table_filters->filters.begin();
                             it != ch->table_filters->filters.end(); ++it) {
                            if (it->second) {
                                duckdb::BoundColumnRefExpression col_ref(
                                    ch->output_types[0], ch->output_bindings[0]);
                                flt->expressions.push_back(it->second->ToExpression(col_ref));
                            }
                        }
                        ch->table_filters.reset();
                    }
                    for (size_t ei = 0u; ei < ch->expressions.size(); ++ei) {
                        if (ch->expressions[ei]) {
                            flt->expressions.push_back(std::move(ch->expressions[ei]));
                        }
                    }
                    ch->expressions.clear();
                    flt->children.push_back(parent->children[0]);
                    parent->children[0] = flt;
                }
                ast_analysis::LocalDictPreAggPlanAst ast_chk;
                const bool ast_has_bf =
                    ast_analysis::AnalyzeLocalDictPreAggPlanAst(*agg, false, ast_chk) &&
                    ast_chk.below_filter != nullptr;
                con.context->transaction.BeginTransaction();
                duckdb::ThreadContext tctx(*con.context);
                duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
                ExecutionStats st;
                ExecRuntimeState rstate(ectx, 0, "", st, nullptr);
                ops_detail::LocalDictPreAggPlan ld_plan;
                const bool matched = ops_detail::AnalyzeLocalDictPreAggPlan(rstate, *agg, ld_plan);
                con.context->transaction.Rollback(nullptr);
                CHECK_TRUE(ast_has_bf && !matched,
                           "R12-SD: legacy AnalyzeLocalDictPreAggPlan rejects below_filter scalar node");
            }
        }
    }

    // 3. Forced agg.a3_compressed_preagg locks AQE strategies to TwoStageCompressed only.
    {
        duckdb::shared_ptr<ExecNode> root;
        CHECK_TRUE(lower_and_opt(sql_elig, ExecutionTier::Tier2Spec, "agg.a3_compressed_preagg", root),
                   "R12-SD: plan forced A3 scalar dict ok");
        ExecNode *agg = root ? find_agg(*root) : nullptr;
        CHECK_TRUE(agg != nullptr &&
                       agg->phys_plan.agg_dispatch == AggDispatchKind::LocalDictPreAgg &&
                       agg->phys_plan.prebuilt_scalar_dict_plan != nullptr &&
                       agg->phys_plan.aqe_fallback.allowed_agg_strategies.size() == 1u &&
                       agg->phys_plan.aqe_fallback.allowed_agg_strategies[0] ==
                           AggStrategy::TwoStageCompressed,
                   "R12-SD: forced A3 pins allowed_agg_strategies={TwoStageCompressed}");
    }

    // 4. Impossible static plan mismatches & missing precompiled expr_plan throw owner-tagged contract errors (ZERO silent retry!).
    {
        duckdb::shared_ptr<ExecNode> root;
        CHECK_TRUE(lower_and_opt(sql_small, ExecutionTier::Tier2Spec, "", root),
                   "R12-SD: plan small query for tamper test ok");
        ExecNode *agg = root ? find_agg(*root) : nullptr;
        CHECK_TRUE(agg != nullptr, "R12-SD: found small AGGREGATE for tamper test");
        if (agg) {
            agg->phys_plan.agg_dispatch = AggDispatchKind::LocalDictPreAgg;
            agg->phys_plan.prebuilt_scalar_dict_plan.reset();
            con.context->transaction.BeginTransaction();
            duckdb::ThreadContext tctx(*con.context);
            duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
            ExecutionStats st;
            ExecRuntimeState rstate(ectx, 0, "", st, nullptr);
            GpuAggSink sink(rstate, *agg, agg->phys_plan, 0, nullptr, nullptr, nullptr, 0);
            bool threw_owner = false;
            try {
                (void)sink.ExecuteDirect(nullptr, nullptr);
            } catch (const duckdb::InternalException &ex) {
                threw_owner = (std::string(ex.what()).find("[OWNER:PLANNER_LOWER]") != std::string::npos);
            }
            con.context->transaction.Rollback(nullptr);
            CHECK_TRUE(threw_owner,
                       "R12-SD: missing prebuilt_scalar_dict_plan throws [OWNER:PLANNER_LOWER] with zero retry");

            auto unverified = std::make_shared<ast_analysis::LocalDictPreAggPlanAst>();
            unverified->scalar_bound_verified = false;
            agg->phys_plan.prebuilt_scalar_dict_plan = unverified;
            con.context->transaction.BeginTransaction();
            duckdb::ThreadContext tctx2(*con.context);
            duckdb::ExecutionContext ectx2(*con.context, tctx2, nullptr);
            ExecutionStats st2;
            ExecRuntimeState rstate2(ectx2, 0, "", st2, nullptr);
            GpuAggSink sink2(rstate2, *agg, agg->phys_plan, 0, nullptr, nullptr, nullptr, 0);
            bool threw_unverified = false;
            try {
                (void)sink2.ExecuteDirect(nullptr, nullptr);
            } catch (const duckdb::InternalException &ex) {
                threw_unverified = (std::string(ex.what()).find("[OWNER:OPTIMIZER_ROUTE]") != std::string::npos);
            }
            con.context->transaction.Rollback(nullptr);
            CHECK_TRUE(threw_unverified,
                       "R12-SD: unverified prebuilt_scalar_dict_plan throws [OWNER:OPTIMIZER_ROUTE] with zero retry");
        }

        // Missing precompiled PhysicalExprPlan on stamped scalar agg must fail fast with [OWNER:PLANNER_LOWER]
        // (zero silent runtime expression compilation).
        duckdb::shared_ptr<ExecNode> eroot;
        CHECK_TRUE(lower_and_opt(sql_elig, ExecutionTier::Tier2Spec, "", eroot),
                   "R12-SD: plan eligible query for expr_plan contract test ok");
        ExecNode *eagg = eroot ? find_agg(*eroot) : nullptr;
        CHECK_TRUE(eagg != nullptr && eagg->phys_plan.prebuilt_scalar_dict_plan != nullptr,
                   "R12-SD: found stamped eligible AGGREGATE for expr_plan test");
        if (eagg) {
            eagg->phys_plan.expr_plan.reset();
            con.context->transaction.BeginTransaction();
            duckdb::ThreadContext tctx3(*con.context);
            duckdb::ExecutionContext ectx3(*con.context, tctx3, nullptr);
            ExecutionStats st3;
            ExecRuntimeState rstate3(ectx3, 0, "", st3, nullptr);
            GpuAggSink sink3(rstate3, *eagg, eagg->phys_plan, 0, nullptr, nullptr, nullptr, 0);
            bool threw_uncompiled = false;
            try {
                (void)sink3.ExecuteDirect(nullptr, nullptr);
            } catch (const duckdb::InternalException &ex) {
                threw_uncompiled = (std::string(ex.what()).find("[OWNER:PLANNER_LOWER]") != std::string::npos);
            }
            con.context->transaction.Rollback(nullptr);
            CHECK_TRUE(threw_uncompiled,
                       "R12-SD: missing compiled PhysicalExprPlan throws [OWNER:PLANNER_LOWER] with zero runtime compile");
        }
    }

    // 5. Sibling cold preservation, accurate AQE telemetry (obs.is_measured_actual=false),
    //    and policy-disallowed fail-fast without double scanning.
    {
        struct RecordingStatsSink : public IRuntimeStatsSink {
            std::vector<ObservedBreakerStats> seen;
            void RecordObservedBreakerStats(const BreakerStatsKey &,
                                            const ObservedBreakerStats &stats) override {
                seen.push_back(stats);
            }
        };

        duckdb::shared_ptr<ExecNode> root;
        CHECK_TRUE(lower_and_opt(sql_elig, ExecutionTier::Tier2Spec, "", root),
                   "R12-SD: plan eligible query for AQE pressure test ok");
        ExecNode *agg = root ? find_agg(*root) : nullptr;
        CHECK_TRUE(agg != nullptr && agg->phys_plan.prebuilt_scalar_dict_plan != nullptr,
                   "R12-SD: eligible query has bound scalar dict plan");
        if (agg && agg->phys_plan.prebuilt_scalar_dict_plan) {
            const auto orig_compiled =
                std::static_pointer_cast<const ast_analysis::LocalDictPreAggPlanAst>(
                    agg->phys_plan.prebuilt_scalar_dict_plan);
            // 5a. Warm target col (uploaded in test 1) + cold sibling column preserves sibling cold
            //     cost, triggers authorized AQE switch, and never emits upper-bound actuals.
            {
                CHECK_TRUE(orig_compiled->bound_scan_cols.size() == 1u &&
                               orig_compiled->bound_scan_cols[0].est_gpu_bytes > 0ULL &&
                               orig_compiled->bound_rg_count > 0u,
                           "R12-SD: bound scalar dict plan records projected scan column cost and RG count");
                auto sibling_cold_compiled =
                    std::make_shared<ast_analysis::LocalDictPreAggPlanAst>(*orig_compiled);
                sibling_cold_compiled->bound_scan_cols.push_back(
                    ast_analysis::BoundScalarDictScanCol(999u, 1ULL << 50, false));
                agg->phys_plan.prebuilt_scalar_dict_plan = sibling_cold_compiled;
                agg->est_stats.populated = true;
                agg->est_stats.source_table_hash = orig_compiled->bound_table_hash;
                agg->est_stats.stage_fingerprint = 0x51A7ULL;

                RecordingStatsSink stats_sink;
                con.context->transaction.BeginTransaction();
                duckdb::ThreadContext tctx(*con.context);
                duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
                ExecutionStats st;
                ExecRuntimeState rstate(ectx, 0, "", st, nullptr);
                AqeRuntimeDriver aqe_drv(&stats_sink, nullptr, ExecutionTier::Tier2Spec);
                GpuAggSink sink(rstate, *agg, agg->phys_plan, 0, nullptr, nullptr, &aqe_drv, 0);
                DeviceTable dt = sink.ExecuteDirect(nullptr, nullptr);
                duckdb::ColumnDataCollection out_coll(*con.context, agg->output_types);
                DownloadTableToCollection(*con.context, dt, 0, out_coll);
                con.context->transaction.Commit();

                bool saw_aqe_switch = false;
                bool trigger_rows_zero = true;
                for (size_t i = 0u; i < aqe_drv.RecordedTriggers().size(); ++i) {
                    const AqeTriggerRecord &tr = aqe_drv.RecordedTriggers()[i];
                    if (tr.from_strategy == "TwoStageCompressed" &&
                        (tr.to_strategy == "UngroupedFast" || tr.to_strategy == "HashGroupedGlobal") &&
                        tr.reason.find("[OWNER:AQE_RUNTIME]") != std::string::npos) {
                        saw_aqe_switch = true;
                        if (tr.actual_rows != 0ULL) trigger_rows_zero = false;
                    }
                }
                bool no_upper_bound_stats = true;
                for (size_t i = 0u; i < stats_sink.seen.size(); ++i) {
                    if (stats_sink.seen[i].actual_rows > 1ULL ||
                        stats_sink.seen[i].actual_ndv > 1ULL ||
                        stats_sink.seen[i].actual_vram_bytes >= (1ULL << 30)) {
                        no_upper_bound_stats = false;
                    }
                }
                std::string aqe_diff;
                const bool rows_ok = (root.get() != agg) ||
                                     CompareRows(CollectionToRows(out_coll), elig_expected, false, aqe_diff);
                CHECK_TRUE(out_coll.Count() == 1u && saw_aqe_switch && trigger_rows_zero &&
                               no_upper_bound_stats &&
                               !HasExecutedVariant(st, "agg.a3_compressed_preagg") && rows_ok,
                           "R12-SD: warm target + cold sibling triggers authorized [OWNER:AQE_RUNTIME] fallback with accurate non-measured telemetry: " + aqe_diff);
            }

            // 5b. Disallowed AQE fallback throws GpuVramBudgetExceeded with [OWNER:AQE_RUNTIME]
            //     and records zero fabricated stats.
            {
                auto high_mem_compiled =
                    std::make_shared<ast_analysis::LocalDictPreAggPlanAst>(*orig_compiled);
                high_mem_compiled->bound_upper_dict_bytes = (1ULL << 50);
                agg->phys_plan.prebuilt_scalar_dict_plan = high_mem_compiled;
                agg->phys_plan.aqe_fallback.allowed_agg_strategies.clear();
                agg->phys_plan.aqe_fallback.allowed_agg_strategies.push_back(
                    AggStrategy::TwoStageCompressed);
                RecordingStatsSink stats_sink;
                con.context->transaction.BeginTransaction();
                duckdb::ThreadContext tctx(*con.context);
                duckdb::ExecutionContext ectx(*con.context, tctx, nullptr);
                ExecutionStats st;
                ExecRuntimeState rstate(ectx, 0, "", st, nullptr);
                AqeRuntimeDriver aqe_drv(&stats_sink, nullptr, ExecutionTier::Tier2Spec);
                GpuAggSink sink(rstate, *agg, agg->phys_plan, 0, nullptr, nullptr, &aqe_drv, 0);
                bool threw_vram = false;
                try {
                    (void)sink.ExecuteDirect(nullptr, nullptr);
                } catch (const GpuVramBudgetExceeded &ex) {
                    threw_vram = (std::string(ex.what()).find("[OWNER:AQE_RUNTIME]") != std::string::npos);
                }
                con.context->transaction.Rollback(nullptr);
                CHECK_TRUE(threw_vram && stats_sink.seen.empty() &&
                               !HasExecutedVariant(st, "agg.a3_compressed_preagg"),
                           "R12-SD: disallowed AQE fallback fails clearly with [OWNER:AQE_RUNTIME] GpuVramBudgetExceeded and zero fabricated stats");
            }
        }
    }

    std::cout << "[PASS] R12-SD Scalar dictionary plan-once, unfit rejection, contract & AQE tests"
              << std::endl;
#endif
}

} // namespace
