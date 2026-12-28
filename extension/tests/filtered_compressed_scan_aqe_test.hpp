// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Copyright 2026 TenzzaLab
// Strict -std=c++11 unit tests for policy-authorized WholeFilteredCompressedScan:
//   1. Plan-time ScanLoweringDesc static eligibility (real physical projections, bound pushed
//      predicates including filter-only columns, virtual/rowid/empty/unbound/optional rejection,
//      both Tier2Spec and Tier1Base, semi-join over two distinct filtered scans of the same table,
//      and mixed fixed + VARCHAR pushed predicates).
//   2. AqeRuntimeDriver::SelectAqeScanMode & AuthorizeScanSingleShotDecline for
//      WholeFilteredCompressedScan (warm-all, partial/cold TZDB, filtered_scan_cold_load_authorized,
//      full denial matrix, explicit morsel override, zero-row shell, and single-shot decline).
// Included into extension/tests/fragment_tpch_ops_test.cpp.
#pragma once

#include "executor/aqe_runtime.hpp"
#include "plan/memory_bounded_policy.hpp"

#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <cstdint>
#include <limits>

namespace {

void CollectExecNodesByKind(const duckdb::tenzza::ExecNode *node,
                            duckdb::tenzza::ExecNodeKind target,
                            std::vector<const duckdb::tenzza::ExecNode *> &out) {
    if (!node) {
        return;
    }
    if (node->kind == target) {
        out.push_back(node);
    }
    for (size_t i = 0u; i < node->children.size(); ++i) {
        CollectExecNodesByKind(node->children[i].get(), target, out);
    }
}

bool HasFilterPrimaryCol(const duckdb::tenzza::ScanLoweringDesc &desc, duckdb::idx_t prim) {
    for (size_t i = 0u; i < desc.filter_column_ids.size(); ++i) {
        if (desc.filter_column_ids[i].GetPrimaryIndex() == prim) {
            return true;
        }
    }
    return false;
}

void TestFilteredScanStaticPlanEligibility() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DuckDB db(nullptr);
    Connection con(db);
    CHECK_TRUE(!con.Query("CREATE TABLE t_flt ("
                          "  entity_id BIGINT,"
                          "  day_id DATE,"
                          "  flag_a INTEGER,"
                          "  flag_b INTEGER,"
                          "  val DOUBLE,"
                          "  tag VARCHAR"
                          ")")
                    ->HasError(),
               "create t_flt ok");
    // Ensure both flag_a = 1 and flag_b >= 1 (and tag = 'x') have both true and false rows so
    // DuckDB's statistics propagator never constant-folds either pushed predicate away.
    CHECK_TRUE(!con.Query("INSERT INTO t_flt VALUES "
                          "(10, DATE '2024-01-01', 1, 2, 1.5, 'x'), "
                          "(20, DATE '2024-01-02', 0, 0, 2.5, 'y'), "
                          "(30, DATE '2024-01-03', 1, 0, 3.5, 'y'), "
                          "(40, DATE '2024-01-04', 0, 1, 4.5, 'x')")
                    ->HasError(),
               "insert t_flt ok");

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

    const ExecutionTier tiers[2] = {ExecutionTier::Tier2Spec, ExecutionTier::Tier1Base};

    // 1a. Unfiltered scan keeps original warm/cold policy and never authorizes filtered scan.
    for (size_t t = 0u; t < 2u; ++t) {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT entity_id, day_id, val FROM t_flt", tiers[t], root, rep),
                   "lower+select unfiltered scan ok");
        std::vector<const ExecNode *> scans;
        CollectExecNodesByKind(root.get(), ExecNodeKind::SEQ_SCAN, scans);
        CHECK_TRUE(scans.size() == 1u &&
                       scans[0]->scan_lowering.CanPassThroughResidentRefs() &&
                       scans[0]->scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       !scans[0]->scan_lowering.CanWholeFilteredCompressedScan() &&
                       scans[0]->scan_lowering.filter_column_ids.empty() &&
                       scans[0]->phys_plan.aqe_fallback.allow_whole_resident_passthrough &&
                       scans[0]->phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load &&
                       !scans[0]->phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan,
                   "unfiltered scan preserves warm/cold policy and disables filtered scan flag");
    }

    // 1b. Pushed table filter on filter-only column missing from output authorizes filtered scan
    //     in both Tier2Spec and Tier1Base, records filter-only column, and forbids passthrough.
    for (size_t t = 0u; t < 2u; ++t) {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT entity_id, day_id FROM t_flt WHERE flag_a = 1",
                                    tiers[t], root, rep),
                   "lower+select filter-only scan ok");
        std::vector<const ExecNode *> scans;
        CollectExecNodesByKind(root.get(), ExecNodeKind::SEQ_SCAN, scans);
        CHECK_TRUE(scans.size() == 1u &&
                       scans[0]->scan_lowering.populated &&
                       scans[0]->scan_lowering.has_scan_filters &&
                       scans[0]->scan_lowering.has_bound_pushed_predicates &&
                       scans[0]->scan_lowering.scan_filters_gpu_eligible &&
                       !scans[0]->scan_lowering.has_virtual_or_rowid_output &&
                       !scans[0]->scan_lowering.has_virtual_or_rowid_filter &&
                       !scans[0]->scan_lowering.CanPassThroughResidentRefs() &&
                       !scans[0]->scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       scans[0]->scan_lowering.CanWholeFilteredCompressedScan() &&
                       scans[0]->scan_lowering.filter_column_ids.size() == 1u &&
                       HasFilterPrimaryCol(scans[0]->scan_lowering, 2u) &&
                       !scans[0]->phys_plan.aqe_fallback.allow_whole_resident_passthrough &&
                       !scans[0]->phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load &&
                       scans[0]->phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan,
                   "filter-only pushed predicate authorizes WholeFilteredCompressedScan in both tiers");
    }

    // 1c. Semi-join of two filtered scans on the same table (distinct filter-only equality +
    //     inequality), projecting (entity_id, day_id), per-day COUNT(DISTINCT entity_id), COUNT(*).
    const std::string semi_sql =
        "SELECT a.day_id, count(DISTINCT a.entity_id) AS uniq_e, count(*) AS cnt "
        "FROM (SELECT entity_id, day_id FROM t_flt WHERE flag_a = 1) a "
        "WHERE EXISTS ("
        "    SELECT 1 FROM t_flt b "
        "    WHERE b.entity_id = a.entity_id AND b.day_id = a.day_id AND b.flag_b >= 1"
        ") "
        "GROUP BY a.day_id";
    for (size_t t = 0u; t < 2u; ++t) {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select(semi_sql, tiers[t], root, rep),
                   "lower+select semi-join of two filtered scans ok");
        std::vector<const ExecNode *> scans;
        CollectExecNodesByKind(root.get(), ExecNodeKind::SEQ_SCAN, scans);
        CHECK_TRUE(scans.size() == 2u, "semi-join lowers two SEQ_SCAN branches");
        size_t flag_a_scans = 0u;
        size_t flag_b_scans = 0u;
        for (size_t i = 0u; i < scans.size(); ++i) {
            const ScanLoweringDesc &sl = scans[i]->scan_lowering;
            const AqeFallbackPolicy &pol = scans[i]->phys_plan.aqe_fallback;
            CHECK_TRUE(sl.CanWholeFilteredCompressedScan() &&
                           !sl.CanPassThroughResidentRefs() &&
                           !sl.CanWholeCompressedStoreColdLoad() &&
                           pol.allow_whole_filtered_compressed_scan &&
                           !pol.allow_whole_resident_passthrough &&
                           !pol.allow_whole_compressed_store_cold_load &&
                           sl.filter_column_ids.size() == 1u,
                       "both semi-join filtered SEQ_SCAN branches authorize filtered scan only");
            if (HasFilterPrimaryCol(sl, 2u) && !HasFilterPrimaryCol(sl, 3u)) ++flag_a_scans;
            if (HasFilterPrimaryCol(sl, 3u) && !HasFilterPrimaryCol(sl, 2u)) ++flag_b_scans;
        }
        CHECK_TRUE(flag_a_scans == 1u && flag_b_scans == 1u,
                   "semi-join records distinct filter-only columns (flag_a and flag_b) on separate scans");
    }

    // 1c-bis. Mixed fixed + VARCHAR filter-only pushed predicates record both distinct filter cols.
    for (size_t t = 0u; t < 2u; ++t) {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select(
                       "SELECT entity_id, val FROM t_flt WHERE flag_a = 1 AND tag = 'x'",
                       tiers[t], root, rep),
                   "lower+select mixed fixed + VARCHAR pushed scan ok");
        std::vector<const ExecNode *> scans;
        CollectExecNodesByKind(root.get(), ExecNodeKind::SEQ_SCAN, scans);
        CHECK_TRUE(scans.size() == 1u &&
                       scans[0]->scan_lowering.CanWholeFilteredCompressedScan() &&
                       scans[0]->phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan &&
                       scans[0]->scan_lowering.filter_column_ids.size() == 2u &&
                       HasFilterPrimaryCol(scans[0]->scan_lowering, 2u) &&
                       HasFilterPrimaryCol(scans[0]->scan_lowering, 5u),
                   "mixed fixed + VARCHAR pushed filter records both distinct filter-only columns");
    }

    // 1d. rowid projected output with pushed filter fails closed.
    {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT rowid, val FROM t_flt WHERE flag_a = 1",
                                    ExecutionTier::Tier2Spec, root, rep),
                   "lower+select rowid filtered scan ok");
        std::vector<const ExecNode *> scans;
        CollectExecNodesByKind(root.get(), ExecNodeKind::SEQ_SCAN, scans);
        CHECK_TRUE(scans.size() == 1u &&
                       scans[0]->scan_lowering.has_virtual_or_rowid_output &&
                       !scans[0]->scan_lowering.CanWholeFilteredCompressedScan() &&
                       !scans[0]->phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan,
                   "rowid output disqualifies WholeFilteredCompressedScan");
    }

    // 1e. Synthetic static-eligibility boundary checks (all fail closed except real bound predicates).
    {
        AqeFallbackPolicy def_pol;
        CHECK_TRUE(!def_pol.allow_whole_filtered_compressed_scan,
                   "default AqeFallbackPolicy disables allow_whole_filtered_compressed_scan");

        // Constant-only scan expression has zero bound filter column refs -> ineligible.
        ExecNode const_only;
        const_only.kind = ExecNodeKind::SEQ_SCAN;
        const_only.output_bindings.push_back(ColumnBinding(0, 0));
        const_only.output_types.push_back(LogicalType::BIGINT);
        const_only.column_ids.push_back(ColumnIndex(0));
        const_only.scan_returned_types.push_back(LogicalType::BIGINT);
        const_only.expressions.push_back(make_uniq<BoundConstantExpression>(Value::BOOLEAN(true)));
        PopulateScanLoweringDesc(const_only);
        CHECK_TRUE(const_only.scan_lowering.has_scan_filters &&
                       !const_only.scan_lowering.has_bound_pushed_predicates &&
                       !const_only.scan_lowering.CanWholeFilteredCompressedScan(),
                   "constant-only scan expression without bound column refs fails closed");

        // Bound scan expression on physical column -> eligible.
        ExecNode bound_expr;
        bound_expr.kind = ExecNodeKind::SEQ_SCAN;
        bound_expr.table_function.projection_pushdown = true;
        bound_expr.output_bindings.push_back(ColumnBinding(0, 0));
        bound_expr.output_types.push_back(LogicalType::BIGINT);
        bound_expr.column_ids.push_back(ColumnIndex(0));
        bound_expr.column_ids.push_back(ColumnIndex(2));
        bound_expr.projection_ids.push_back(0);
        bound_expr.scan_returned_types = {LogicalType::BIGINT, LogicalType::DATE,
                                          LogicalType::INTEGER};
        bound_expr.expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, 0),
            make_uniq<BoundConstantExpression>(Value::BIGINT(5))));
        PopulateScanLoweringDesc(bound_expr);
        CHECK_TRUE(bound_expr.scan_lowering.CanWholeFilteredCompressedScan() &&
                       bound_expr.scan_lowering.filter_column_ids.size() == 1u &&
                       HasFilterPrimaryCol(bound_expr.scan_lowering, 0u),
                   "bound scan expression referencing physical column authorizes filtered scan");

        // Unbound BoundColumnRef in scan expressions -> ineligible.
        ExecNode unbound_expr;
        unbound_expr.kind = ExecNodeKind::SEQ_SCAN;
        unbound_expr.table_function.projection_pushdown = true;
        unbound_expr.output_bindings.push_back(ColumnBinding(0, 0));
        unbound_expr.output_types.push_back(LogicalType::BIGINT);
        unbound_expr.column_ids.push_back(ColumnIndex(0));
        unbound_expr.scan_returned_types.push_back(LogicalType::BIGINT);
        unbound_expr.expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_EQUAL,
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(0, 0)),
            make_uniq<BoundConstantExpression>(Value::BIGINT(1))));
        PopulateScanLoweringDesc(unbound_expr);
        CHECK_TRUE(!unbound_expr.scan_lowering.CanWholeFilteredCompressedScan(),
                   "BoundColumnRef in scan expressions fails closed");

        // Virtual rowid filter column (not projected) -> has_virtual_or_rowid_filter, ineligible.
        ExecNode rowid_flt;
        rowid_flt.kind = ExecNodeKind::SEQ_SCAN;
        rowid_flt.table_function.projection_pushdown = true;
        rowid_flt.output_bindings.push_back(ColumnBinding(0, 0));
        rowid_flt.output_types.push_back(LogicalType::BIGINT);
        rowid_flt.column_ids.push_back(ColumnIndex(0));
        rowid_flt.column_ids.push_back(ColumnIndex(COLUMN_IDENTIFIER_ROW_ID));
        rowid_flt.projection_ids.push_back(0);
        rowid_flt.scan_returned_types.push_back(LogicalType::BIGINT);
        rowid_flt.table_filters = make_uniq<TableFilterSet>();
        rowid_flt.table_filters->PushFilter(
            ColumnIndex(1),
            make_uniq<ConstantFilter>(ExpressionType::COMPARE_LESSTHAN, Value::BIGINT(100)));
        PopulateScanLoweringDesc(rowid_flt);
        CHECK_TRUE(rowid_flt.scan_lowering.has_virtual_or_rowid_filter &&
                       !rowid_flt.scan_lowering.CanWholeFilteredCompressedScan(),
                   "pushed table filter on rowid fails closed");

        // Out-of-bounds table_filter relative index -> ineligible.
        ExecNode oob_flt;
        oob_flt.kind = ExecNodeKind::SEQ_SCAN;
        oob_flt.output_bindings.push_back(ColumnBinding(0, 0));
        oob_flt.output_types.push_back(LogicalType::BIGINT);
        oob_flt.column_ids.push_back(ColumnIndex(0));
        oob_flt.scan_returned_types.push_back(LogicalType::BIGINT);
        oob_flt.table_filters = make_uniq<TableFilterSet>();
        oob_flt.table_filters->PushFilter(
            ColumnIndex(5),
            make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, Value::BIGINT(1)));
        PopulateScanLoweringDesc(oob_flt);
        CHECK_TRUE(oob_flt.scan_lowering.has_virtual_or_rowid_filter &&
                       !oob_flt.scan_lowering.CanWholeFilteredCompressedScan(),
                   "out-of-bounds table_filter index fails closed");

        // Optional-only table_filter -> no active bound predicate, fails closed.
        ExecNode opt_only;
        opt_only.kind = ExecNodeKind::SEQ_SCAN;
        opt_only.output_bindings.push_back(ColumnBinding(0, 0));
        opt_only.output_types.push_back(LogicalType::BIGINT);
        opt_only.column_ids.push_back(ColumnIndex(0));
        opt_only.scan_returned_types.push_back(LogicalType::BIGINT);
        opt_only.table_filters = make_uniq<TableFilterSet>();
        opt_only.table_filters->PushFilter(
            ColumnIndex(0),
            make_uniq<OptionalFilter>(
                make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, Value::BIGINT(1))));
        PopulateScanLoweringDesc(opt_only);
        CHECK_TRUE(opt_only.scan_lowering.has_scan_filters &&
                       !opt_only.scan_lowering.has_bound_pushed_predicates &&
                       !opt_only.scan_lowering.CanWholeFilteredCompressedScan(),
                   "optional-only table filter does not authorize filtered scan");

        // Empty/virtual output with pushed filter -> ineligible.
        ExecNode empty_out;
        empty_out.kind = ExecNodeKind::SEQ_SCAN;
        empty_out.table_function.projection_pushdown = true;
        empty_out.output_bindings.push_back(ColumnBinding(0, 0));
        empty_out.output_types.push_back(LogicalType::BIGINT);
        empty_out.column_ids.push_back(ColumnIndex(COLUMN_IDENTIFIER_EMPTY));
        empty_out.column_ids.push_back(ColumnIndex(2));
        empty_out.projection_ids.push_back(0);
        empty_out.scan_returned_types = {LogicalType::BIGINT, LogicalType::DATE,
                                         LogicalType::INTEGER};
        empty_out.table_filters = make_uniq<TableFilterSet>();
        empty_out.table_filters->PushFilter(
            ColumnIndex(1),
            make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, Value::INTEGER(1)));
        PopulateScanLoweringDesc(empty_out);
        CHECK_TRUE(empty_out.scan_lowering.has_virtual_or_rowid_output &&
                       !empty_out.scan_lowering.CanWholeFilteredCompressedScan(),
                   "virtual empty output column disqualifies WholeFilteredCompressedScan");

        // ExpressionFilter and InFilter on filter-only column -> eligible.
        ExecNode expr_in_flt;
        expr_in_flt.kind = ExecNodeKind::SEQ_SCAN;
        expr_in_flt.table_function.projection_pushdown = true;
        expr_in_flt.output_bindings.push_back(ColumnBinding(0, 0));
        expr_in_flt.output_types.push_back(LogicalType::BIGINT);
        expr_in_flt.column_ids.push_back(ColumnIndex(0));
        expr_in_flt.column_ids.push_back(ColumnIndex(2));
        expr_in_flt.projection_ids.push_back(0);
        expr_in_flt.scan_returned_types = {LogicalType::BIGINT, LogicalType::DATE,
                                           LogicalType::INTEGER};
        expr_in_flt.table_filters = make_uniq<TableFilterSet>();
        expr_in_flt.table_filters->PushFilter(
            ColumnIndex(1),
            make_uniq<ExpressionFilter>(make_uniq<BoundComparisonExpression>(
                ExpressionType::COMPARE_NOTEQUAL,
                make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0),
                make_uniq<BoundConstantExpression>(Value::INTEGER(0)))));
        vector<Value> in_vals;
        in_vals.push_back(Value::BIGINT(10));
        in_vals.push_back(Value::BIGINT(20));
        expr_in_flt.table_filters->PushFilter(ColumnIndex(0), make_uniq<InFilter>(std::move(in_vals)));
        PopulateScanLoweringDesc(expr_in_flt);
        CHECK_TRUE(expr_in_flt.scan_lowering.CanWholeFilteredCompressedScan() &&
                       expr_in_flt.scan_lowering.filter_column_ids.size() == 2u &&
                       HasFilterPrimaryCol(expr_in_flt.scan_lowering, 0u) &&
                       HasFilterPrimaryCol(expr_in_flt.scan_lowering, 2u),
                   "ExpressionFilter + InFilter on projected and filter-only columns eligible");

        // DIRECT_STORAGE_SCAN must always disable allow_whole_filtered_compressed_scan.
        for (size_t t = 0u; t < 2u; ++t) {
            ExecNode direct_scan;
            direct_scan.kind = ExecNodeKind::DIRECT_STORAGE_SCAN;
            direct_scan.output_bindings.push_back(ColumnBinding(0, 0));
            direct_scan.output_types.push_back(LogicalType::BIGINT);
            PhysicalSelectorInput d_in;
            d_in.execution_tier = tiers[t];
            PhysicalPlanSelectionReport d_rep;
            CHECK_TRUE(PhysicalPlanSelector::Select(direct_scan, d_in, d_rep) &&
                           !direct_scan.phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan,
                       "DIRECT_STORAGE_SCAN disables allow_whole_filtered_compressed_scan in both tiers");
        }

        // 1f. Plan-time hot/cold split safety facts (fail closed when absent or checked).
        ScanLoweringDesc def_scan_desc;
        FilterLoweringDesc def_filter_desc;
        CHECK_TRUE(!def_scan_desc.CanSplitHotColdScanFilters() &&
                       !def_filter_desc.CanSplitHotColdFilterPredicates(),
                   "unpopulated scan/filter lowering facts fail closed for hot/cold split");

        CHECK_TRUE(bound_expr.scan_lowering.CanSplitHotColdScanFilters() &&
                       expr_in_flt.scan_lowering.CanSplitHotColdScanFilters() &&
                       opt_only.scan_lowering.CanSplitHotColdScanFilters(),
                   "safe scan predicates preserve hot/cold split eligibility");

        ExecNode checked_tf_scan;
        checked_tf_scan.kind = ExecNodeKind::SEQ_SCAN;
        checked_tf_scan.output_bindings.push_back(ColumnBinding(0, 0));
        checked_tf_scan.output_types.push_back(LogicalType::VARCHAR);
        checked_tf_scan.column_ids.push_back(ColumnIndex(0));
        checked_tf_scan.scan_returned_types.push_back(LogicalType::VARCHAR);
        checked_tf_scan.table_filters = make_uniq<TableFilterSet>();
        checked_tf_scan.table_filters->PushFilter(
            ColumnIndex(0),
            make_uniq<ExpressionFilter>(make_uniq<BoundComparisonExpression>(
                ExpressionType::COMPARE_GREATERTHAN,
                make_uniq<BoundCastExpression>(
                    make_uniq<BoundReferenceExpression>(LogicalType::VARCHAR, 0),
                    LogicalType::INTEGER, BoundCastInfo(nullptr), false),
                make_uniq<BoundConstantExpression>(Value::INTEGER(0)))));
        PopulateScanLoweringDesc(checked_tf_scan);
        CHECK_TRUE(checked_tf_scan.scan_lowering.populated &&
                       checked_tf_scan.scan_lowering.scan_filters_need_active_rows &&
                       !checked_tf_scan.scan_lowering.CanSplitHotColdScanFilters(),
                   "checked cast in SEQ_SCAN table_filters disables hot/cold split");

        ExecNode checked_expr_scan;
        checked_expr_scan.kind = ExecNodeKind::SEQ_SCAN;
        checked_expr_scan.output_bindings.push_back(ColumnBinding(0, 0));
        checked_expr_scan.output_types.push_back(LogicalType::VARCHAR);
        checked_expr_scan.column_ids.push_back(ColumnIndex(0));
        checked_expr_scan.scan_returned_types.push_back(LogicalType::VARCHAR);
        checked_expr_scan.expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundCastExpression>(
                make_uniq<BoundReferenceExpression>(LogicalType::VARCHAR, 0),
                LogicalType::INTEGER, BoundCastInfo(nullptr), false),
            make_uniq<BoundConstantExpression>(Value::INTEGER(0))));
        PopulateScanLoweringDesc(checked_expr_scan);
        CHECK_TRUE(checked_expr_scan.scan_lowering.populated &&
                       checked_expr_scan.scan_lowering.scan_filters_need_active_rows &&
                       !checked_expr_scan.scan_lowering.CanSplitHotColdScanFilters(),
                   "checked cast in SEQ_SCAN expressions disables hot/cold split");

        ExecNode safe_flt;
        safe_flt.kind = ExecNodeKind::FILTER;
        safe_flt.expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_EQUAL,
            make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(0, 0)),
            make_uniq<BoundConstantExpression>(Value("x"))));
        PopulateFilterLoweringDesc(safe_flt);
        CHECK_TRUE(safe_flt.filter_lowering.populated &&
                       !safe_flt.filter_lowering.predicates_need_active_rows &&
                       safe_flt.filter_lowering.CanSplitHotColdFilterPredicates(),
                   "safe stacked FILTER preserves hot/cold split eligibility");

        ExecNode checked_flt;
        checked_flt.kind = ExecNodeKind::FILTER;
        checked_flt.expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundCastExpression>(
                make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(0, 0)),
                LogicalType::INTEGER, BoundCastInfo(nullptr), false),
            make_uniq<BoundConstantExpression>(Value::INTEGER(0))));
        PopulateFilterLoweringDesc(checked_flt);
        CHECK_TRUE(checked_flt.filter_lowering.populated &&
                       checked_flt.filter_lowering.predicates_need_active_rows &&
                       !checked_flt.filter_lowering.CanSplitHotColdFilterPredicates(),
                   "checked cast in stacked FILTER disables hot/cold split");

        for (size_t t = 0u; t < 2u; ++t) {
            shared_ptr<ExecNode> root;
            PhysicalPlanSelectionReport rep;
            CHECK_TRUE(lower_and_select(
                           "SELECT entity_id FROM t_flt "
                           "WHERE flag_a = 1 AND CAST(tag AS INTEGER) > 0",
                           tiers[t], root, rep),
                       "lower+select checked cast over scan/filter ok");
            std::vector<const ExecNode *> scans;
            std::vector<const ExecNode *> filters;
            CollectExecNodesByKind(root.get(), ExecNodeKind::SEQ_SCAN, scans);
            CollectExecNodesByKind(root.get(), ExecNodeKind::FILTER, filters);
            CHECK_TRUE(scans.size() == 1u && scans[0]->scan_lowering.populated,
                       "checked cast query populates SEQ_SCAN lowering desc");
            bool split_allowed = scans[0]->scan_lowering.CanSplitHotColdScanFilters();
            for (size_t fi = 0u; fi < filters.size(); ++fi) {
                CHECK_TRUE(filters[fi]->filter_lowering.populated,
                           "checked cast query populates FILTER lowering desc");
                split_allowed = split_allowed &&
                                filters[fi]->filter_lowering.CanSplitHotColdFilterPredicates();
            }
            CHECK_TRUE(!split_allowed,
                       "lowered checked cast query disables hot/cold split in both tiers");
        }
    }

    std::cout << "[PASS] Filtered compressed scan static plan eligibility unit tests" << std::endl;
}

void TestFilteredScanAqeModeAndDeclinePolicy() {
    using namespace duckdb::tenzza;

    const uint64_t MiB = 1ULL << 20;
    const ExecutionTier tiers[2] = {ExecutionTier::Tier2Spec, ExecutionTier::Tier1Base};

    // 2a. Warm-all authorized WholeFilteredCompressedScan (both tiers, never claims passthrough
    //     or cold-load authorization).
    AqeScanModeInput warm_ok;
    warm_ok.streaming_requested = true;
    warm_ok.is_resident_store_source = true;
    warm_ok.is_tzdb_store_source = true;
    warm_ok.all_filtered_scan_cols_resident = true;
    warm_ok.has_cold_filtered_scan_tzdb_columns = false;
    warm_ok.filtered_eval_bytes_known = true;
    warm_ok.filtered_eval_bytes = 64ULL * MiB;
    warm_ok.has_explicit_tight_budget = true; // warm-all still allowed when headroom easily fits eval
    warm_ok.observed_rows = 4000000ULL;
    warm_ok.live_headroom_bytes = 256ULL * MiB;
    warm_ok.native_morsel_rows = kAqeRowGroupRows;
    warm_ok.fallback_morsel_rows = kAqeRowGroupRows;
    warm_ok.policy.allow_whole_resident_passthrough = false;
    warm_ok.policy.allow_whole_compressed_store_cold_load = false;
    warm_ok.policy.allow_whole_filtered_compressed_scan = true;
    warm_ok.policy.allow_morsel_chunking = true;

    for (size_t t = 0u; t < 2u; ++t) {
        AqeRuntimeDriver drv(nullptr, nullptr, tiers[t]);
        const AqeScanModeDecision dec = AqeRuntimeDriver::SelectAqeScanMode(warm_ok, nullptr, &drv);
        CHECK_TRUE(dec.mode == AqeScanMorselChoice::WholeFilteredCompressedScan &&
                       dec.morsel_rows == warm_ok.observed_rows &&
                       dec.aqe_switched_to_filtered_compressed_scan &&
                       !dec.filtered_scan_cold_load_authorized &&
                       !dec.aqe_switched_to_resident_passthrough &&
                       !dec.aqe_switched_to_compressed_cold_load &&
                       dec.has_trigger &&
                       dec.trigger.from_strategy == "StreamingRowGroup" &&
                       dec.trigger.to_strategy == "WholeFilteredCompressedScan" &&
                       dec.trigger.reason.find("[OWNER:AQE_RUNTIME]") == 0u &&
                       dec.trigger.reason.find("filtered_compressed_store_scan") != std::string::npos &&
                       dec.trigger.reason.find("all_warm=1") != std::string::npos &&
                       drv.RecordedTriggers().size() == 1u,
                   "Warm-all filtered compressed scan authorizes WholeFilteredCompressedScan cleanly");
    }

    // 2b. Partial/cold TZDB authorized WholeFilteredCompressedScan (both tiers).
    AqeScanModeInput cold_ok = warm_ok;
    cold_ok.has_explicit_tight_budget = false;
    cold_ok.all_filtered_scan_cols_resident = false;
    cold_ok.has_cold_filtered_scan_tzdb_columns = true;
    cold_ok.cold_upload_bytes_known = true;
    cold_ok.cold_upload_bytes = 32ULL * MiB;
    cold_ok.cold_upload_fits_vram = true;
    cold_ok.filtered_eval_bytes = 48ULL * MiB;
    cold_ok.live_headroom_bytes = 256ULL * MiB; // remaining 224 MiB >= 2 * 48 MiB

    for (size_t t = 0u; t < 2u; ++t) {
        AqeRuntimeDriver drv(nullptr, nullptr, tiers[t]);
        const AqeScanModeDecision dec = AqeRuntimeDriver::SelectAqeScanMode(cold_ok, nullptr, &drv);
        CHECK_TRUE(dec.mode == AqeScanMorselChoice::WholeFilteredCompressedScan &&
                       dec.morsel_rows == cold_ok.observed_rows &&
                       dec.aqe_switched_to_filtered_compressed_scan &&
                       dec.filtered_scan_cold_load_authorized &&
                       !dec.aqe_switched_to_resident_passthrough &&
                       !dec.aqe_switched_to_compressed_cold_load &&
                       dec.has_trigger &&
                       dec.trigger.from_strategy == "StreamingRowGroup" &&
                       dec.trigger.to_strategy == "WholeFilteredCompressedScan" &&
                       dec.trigger.reason.find("[OWNER:AQE_RUNTIME]") == 0u &&
                       dec.trigger.reason.find("all_warm=0") != std::string::npos &&
                       drv.RecordedTriggers().size() == 1u,
                   "Partial/cold TZDB filtered scan authorizes WholeFilteredCompressedScan cleanly");
    }

    // 2c. Comprehensive denial matrix (native_resident_fast_path alone never authorizes).
    {
        auto check_denied = [&](const AqeScanModeInput &cand, uint64_t exp_rows, const char *lbl) {
            AqeRuntimeDriver drv(nullptr, nullptr, ExecutionTier::Tier2Spec);
            const AqeScanModeDecision dec = AqeRuntimeDriver::SelectAqeScanMode(cand, nullptr, &drv);
            CHECK_TRUE(dec.mode == AqeScanMorselChoice::StreamingRowGroup &&
                           dec.morsel_rows == exp_rows && dec.morsel_rows < cand.observed_rows &&
                           dec.num_streams >= 2u && !dec.aqe_switched_to_resident_passthrough &&
                           !dec.aqe_switched_to_compressed_cold_load &&
                           !dec.aqe_switched_to_filtered_compressed_scan &&
                           !dec.filtered_scan_cold_load_authorized &&
                           !dec.has_trigger && drv.RecordedTriggers().empty(),
                       lbl);
        };

        AqeScanModeInput wneg = warm_ok;
        wneg.native_resident_fast_path = true;
        wneg.native_morsel_rows = wneg.observed_rows;
        wneg.native_num_streams = 1u;
        { AqeScanModeInput c = wneg; c.policy.allow_whole_filtered_compressed_scan = false; check_denied(c, kAqeRowGroupRows, "Policy disabled denies filtered scan"); }
        { AqeScanModeInput c = wneg; c.is_resident_store_source = false; check_denied(c, kAqeRowGroupRows, "Non-resident source denies filtered scan"); }
        { AqeScanModeInput c = wneg; c.filtered_eval_bytes_known = false; check_denied(c, kAqeRowGroupRows, "Unknown eval bytes denies filtered scan"); }
        { AqeScanModeInput c = wneg; c.filtered_eval_bytes = 0ULL; check_denied(c, kAqeRowGroupRows, "Zero eval bytes denies filtered scan"); }
        { AqeScanModeInput c = wneg; c.filtered_eval_bytes = std::numeric_limits<uint64_t>::max(); check_denied(c, kAqeRowGroupRows, "Saturated eval bytes denies filtered scan"); }
        { AqeScanModeInput c = wneg; c.live_headroom_bytes = c.filtered_eval_bytes * 2ULL - 1ULL; check_denied(c, kAqeRowGroupRows, "Tiny headroom (< 2x eval bytes) denies warm filtered scan"); }
        { AqeScanModeInput c = wneg; c.live_headroom_bytes = 0ULL; check_denied(c, kAqeRowGroupRows, "Zero headroom denies warm filtered scan"); }
        { AqeScanModeInput c = wneg; c.live_headroom_bytes = plan::MemoryBoundedPolicy::kHeadroomUnknown; check_denied(c, kAqeRowGroupRows, "Unknown headroom denies warm filtered scan"); }
        { AqeScanModeInput c = wneg; c.explicit_morsel_rows = 4096ULL; check_denied(c, 4096ULL, "Explicit morsel override suppresses filtered scan"); }
        { AqeScanModeInput c = wneg; c.all_filtered_scan_cols_resident = false; check_denied(c, kAqeRowGroupRows, "Unresolved residency denies filtered scan"); }
        { AqeScanModeInput c = wneg; c.has_cold_filtered_scan_tzdb_columns = true; check_denied(c, kAqeRowGroupRows, "Contradictory warm+cold flags deny filtered scan"); }

        AqeScanModeInput cneg = cold_ok;
        cneg.native_resident_fast_path = true;
        cneg.native_morsel_rows = cneg.observed_rows;
        { AqeScanModeInput c = cneg; c.has_explicit_tight_budget = true; check_denied(c, kAqeRowGroupRows, "Explicit tight budget denies cold filtered scan"); }
        { AqeScanModeInput c = cneg; c.is_tzdb_store_source = false; check_denied(c, kAqeRowGroupRows, "Non-TZDB cold column denies filtered scan"); }
        { AqeScanModeInput c = cneg; c.cold_upload_bytes_known = false; check_denied(c, kAqeRowGroupRows, "Unknown cold bytes denies cold filtered scan"); }
        { AqeScanModeInput c = cneg; c.cold_upload_bytes = 0ULL; check_denied(c, kAqeRowGroupRows, "Zero cold bytes denies cold filtered scan"); }
        { AqeScanModeInput c = cneg; c.cold_upload_bytes = std::numeric_limits<uint64_t>::max(); check_denied(c, kAqeRowGroupRows, "Saturated cold bytes denies cold filtered scan"); }
        { AqeScanModeInput c = cneg; c.cold_upload_fits_vram = false; check_denied(c, kAqeRowGroupRows, "Cold store cap tight denies cold filtered scan"); }
        { AqeScanModeInput c = cneg; c.live_headroom_bytes = c.cold_upload_bytes; check_denied(c, kAqeRowGroupRows, "Headroom == cold bytes denies cold filtered scan"); }
        { AqeScanModeInput c = cneg; c.live_headroom_bytes = c.cold_upload_bytes + c.filtered_eval_bytes * 2ULL - 1ULL; check_denied(c, kAqeRowGroupRows, "Insufficient post-cold headroom denies cold filtered scan"); }

        // Zero-row TZDB shell preserves WholeResident with 0 rows and 0 triggers.
        AqeScanModeInput shell = warm_ok;
        shell.is_zero_row_tzdb_shell = true;
        AqeRuntimeDriver drv_shell(nullptr, nullptr, ExecutionTier::Tier2Spec);
        const AqeScanModeDecision d_shell =
            AqeRuntimeDriver::SelectAqeScanMode(shell, nullptr, &drv_shell);
        CHECK_TRUE(d_shell.mode == AqeScanMorselChoice::WholeResident &&
                       d_shell.morsel_rows == 0ULL && !d_shell.has_trigger &&
                       drv_shell.RecordedTriggers().empty(),
                   "Zero-row TZDB shell preserves WholeResident with 0 rows");

        // Denied filtered scan + allow_morsel_chunking=false fails closed with [OWNER:AQE_RUNTIME].
        AqeScanModeInput nc = cold_ok;
        nc.cold_upload_fits_vram = false;
        nc.policy.allow_morsel_chunking = false;
        AqeRuntimeDriver drv_nc(nullptr, nullptr, ExecutionTier::Tier2Spec);
        bool caught = false;
        std::string msg;
        try {
            (void)AqeRuntimeDriver::SelectAqeScanMode(nc, nullptr, &drv_nc);
        } catch (const GpuVramBudgetExceeded &ex) {
            caught = true;
            msg = ex.what();
        }
        CHECK_TRUE(caught && msg.find("[OWNER:AQE_RUNTIME]") != std::string::npos &&
                       drv_nc.RecordedTriggers().empty(),
                   "Denied filtered scan with allow_morsel_chunking=false throws [OWNER:AQE_RUNTIME]");
    }

    // 2d. AuthorizeScanSingleShotDecline for WholeFilteredCompressedScan.
    {
        AqeRuntimeDriver drv_dec(nullptr, nullptr, ExecutionTier::Tier2Spec);
        AqeScanDeclineInput din;
        din.attempted_mode = AqeScanMorselChoice::WholeFilteredCompressedScan;
        din.decline_reason = AqeScanDeclineReason::LiveStoreRejectedBeforeRows;
        din.switched_from_streaming = true;
        din.observed_rows = cold_ok.observed_rows;
        din.live_headroom_bytes = 64ULL * MiB;
        din.fallback_morsel_rows = kAqeRowGroupRows * 2ULL;
        din.policy.allow_morsel_chunking = true;
        din.detail = "resident_filtered_scan_col_vanished_before_filter";
        const AqeScanDeclineDecision ddec =
            AqeRuntimeDriver::AuthorizeScanSingleShotDecline(din, nullptr, &drv_dec);
        CHECK_TRUE(ddec.authorized_mode == AqeScanMorselChoice::StreamingRowGroup &&
                       ddec.morsel_rows == kAqeRowGroupRows * 2ULL &&
                       ddec.has_trigger &&
                       drv_dec.RecordedTriggers().size() == 1u &&
                       drv_dec.RecordedTriggers()[0].trigger_kind == "LiveScanDecline" &&
                       drv_dec.RecordedTriggers()[0].from_strategy == "WholeFilteredCompressedScan" &&
                       drv_dec.RecordedTriggers()[0].to_strategy == "StreamingRowGroup" &&
                       drv_dec.RecordedTriggers()[0].reason.find("[OWNER:AQE_RUNTIME]") == 0u,
                   "Pre-row live decline from WholeFilteredCompressedScan emits truthful LiveScanDecline");

        auto check_throws = [&](const AqeScanDeclineInput &bad, bool expect_vram,
                                const char *owner_tag, const char *lbl) {
            AqeRuntimeDriver drv_bad(nullptr, nullptr, ExecutionTier::Tier2Spec);
            bool caught = false;
            std::string msg;
            try {
                (void)AqeRuntimeDriver::AuthorizeScanSingleShotDecline(bad, nullptr, &drv_bad);
            } catch (const GpuVramBudgetExceeded &ex) {
                caught = expect_vram;
                msg = ex.what();
            } catch (const duckdb::InternalException &ex) {
                caught = !expect_vram;
                msg = ex.what();
            }
            CHECK_TRUE(caught && msg.find(owner_tag) != std::string::npos &&
                           drv_bad.RecordedTriggers().empty(),
                       lbl);
        };
        { AqeScanDeclineInput b = din; b.decline_reason = AqeScanDeclineReason::StaticPlanViolation; check_throws(b, false, "[OWNER:PLANNER_LOWER]", "Static violation on filtered scan fails fast with [OWNER:PLANNER_LOWER]"); }
        { AqeScanDeclineInput b = din; b.scan_already_started = true; check_throws(b, false, "[OWNER:EXECUTOR_EXEC]", "Post-scan decline on filtered scan refuses double scan"); }
        { AqeScanDeclineInput b = din; b.decline_reason = AqeScanDeclineReason::FailedAfterScanStarted; check_throws(b, false, "[OWNER:EXECUTOR_EXEC]", "FailedAfterScanStarted refuses double scan"); }
        { AqeScanDeclineInput b = din; b.policy.allow_morsel_chunking = false; check_throws(b, true, "[OWNER:AQE_RUNTIME]", "Filtered scan decline with chunking disabled throws GpuVramBudgetExceeded"); }
    }

    std::cout << "[PASS] Filtered compressed scan AQE mode & decline authorization unit tests"
              << std::endl;
}

} // namespace
