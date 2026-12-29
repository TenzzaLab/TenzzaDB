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
#include "planner/expr_ast_analysis.hpp"

#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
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

    // 1d. rowid projected output with pushed filter authorizes WholeFilteredCompressedScan
    //     in both tiers while keeping passthrough and unfiltered cold-load disabled.
    for (size_t t = 0u; t < 2u; ++t) {
        shared_ptr<ExecNode> root;
        PhysicalPlanSelectionReport rep;
        CHECK_TRUE(lower_and_select("SELECT rowid, val FROM t_flt WHERE flag_a = 1",
                                    tiers[t], root, rep),
                   "lower+select rowid+val filtered scan ok");
        std::vector<const ExecNode *> scans;
        CollectExecNodesByKind(root.get(), ExecNodeKind::SEQ_SCAN, scans);
        CHECK_TRUE(scans.size() == 1u &&
                       scans[0]->scan_lowering.has_virtual_or_rowid_output &&
                       !scans[0]->scan_lowering.has_non_rowid_virtual_output &&
                       !scans[0]->scan_lowering.has_virtual_or_rowid_filter &&
                       !scans[0]->scan_lowering.CanPassThroughResidentRefs() &&
                       !scans[0]->scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       scans[0]->scan_lowering.CanWholeFilteredCompressedScan() &&
                       scans[0]->scan_lowering.filter_column_ids.size() == 1u &&
                       HasFilterPrimaryCol(scans[0]->scan_lowering, 2u) &&
                       !scans[0]->phys_plan.aqe_fallback.allow_whole_resident_passthrough &&
                       !scans[0]->phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load &&
                       scans[0]->phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan,
                   "rowid+val output with physical pushed filter authorizes WholeFilteredCompressedScan only");

        shared_ptr<ExecNode> root_only_rid;
        PhysicalPlanSelectionReport rep_only_rid;
        CHECK_TRUE(lower_and_select("SELECT rowid FROM t_flt WHERE flag_a = 1",
                                    tiers[t], root_only_rid, rep_only_rid),
                   "lower+select rowid-only filtered scan ok");
        std::vector<const ExecNode *> scans_only_rid;
        CollectExecNodesByKind(root_only_rid.get(), ExecNodeKind::SEQ_SCAN, scans_only_rid);
        CHECK_TRUE(scans_only_rid.size() == 1u &&
                       scans_only_rid[0]->scan_lowering.has_virtual_or_rowid_output &&
                       !scans_only_rid[0]->scan_lowering.has_non_rowid_virtual_output &&
                       !scans_only_rid[0]->scan_lowering.has_virtual_or_rowid_filter &&
                       !scans_only_rid[0]->scan_lowering.CanPassThroughResidentRefs() &&
                       !scans_only_rid[0]->scan_lowering.CanWholeCompressedStoreColdLoad() &&
                       scans_only_rid[0]->scan_lowering.CanWholeFilteredCompressedScan() &&
                       scans_only_rid[0]->scan_lowering.filter_column_ids.size() == 1u &&
                       HasFilterPrimaryCol(scans_only_rid[0]->scan_lowering, 2u) &&
                       scans_only_rid[0]->phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan,
                   "rowid-only output with physical pushed filter authorizes WholeFilteredCompressedScan");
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
                       empty_out.scan_lowering.has_non_rowid_virtual_output &&
                       !empty_out.scan_lowering.CanWholeFilteredCompressedScan(),
                   "virtual empty output column disqualifies WholeFilteredCompressedScan");

        // Mixed rowid + empty virtual output must NOT break early on rowid -> still fails closed.
        ExecNode rowid_plus_empty;
        rowid_plus_empty.kind = ExecNodeKind::SEQ_SCAN;
        rowid_plus_empty.table_function.projection_pushdown = true;
        rowid_plus_empty.output_bindings.push_back(ColumnBinding(0, 0));
        rowid_plus_empty.output_bindings.push_back(ColumnBinding(0, 1));
        rowid_plus_empty.output_types.push_back(LogicalType::BIGINT);
        rowid_plus_empty.output_types.push_back(LogicalType::BIGINT);
        rowid_plus_empty.column_ids.push_back(ColumnIndex(COLUMN_IDENTIFIER_ROW_ID));
        rowid_plus_empty.column_ids.push_back(ColumnIndex(COLUMN_IDENTIFIER_EMPTY));
        rowid_plus_empty.column_ids.push_back(ColumnIndex(2));
        rowid_plus_empty.projection_ids.push_back(0);
        rowid_plus_empty.projection_ids.push_back(1);
        rowid_plus_empty.scan_returned_types = {LogicalType::BIGINT, LogicalType::DATE,
                                                LogicalType::INTEGER};
        rowid_plus_empty.table_filters = make_uniq<TableFilterSet>();
        rowid_plus_empty.table_filters->PushFilter(
            ColumnIndex(2),
            make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, Value::INTEGER(1)));
        PopulateScanLoweringDesc(rowid_plus_empty);
        CHECK_TRUE(rowid_plus_empty.scan_lowering.has_virtual_or_rowid_output &&
                       rowid_plus_empty.scan_lowering.has_non_rowid_virtual_output &&
                       !rowid_plus_empty.scan_lowering.CanWholeFilteredCompressedScan(),
                   "rowid followed by non-rowid virtual output still fails closed");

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

    // 1g. RowIdPointLookup Selector 6 working-set & build-side estimation:
    //     wide RHS (100 cols x 100M rows) must NOT trigger use_morsel_streaming or inflate
    //     join breaker VRAM when LHS build_rows <= 65536; build_rows > 65536 stays conservative.
    {
        auto build_rowid_join_tree = [&](uint64_t lhs_build_rows, bool with_rhs_proj,
                                         shared_ptr<ExecNode> &rhs_scan_out,
                                         shared_ptr<ExecNode> &rhs_child_out) -> shared_ptr<ExecNode> {
            shared_ptr<ExecNode> lhs_scan = make_shared_ptr<ExecNode>();
            lhs_scan->kind = ExecNodeKind::SEQ_SCAN;
            lhs_scan->original_type = LogicalOperatorType::LOGICAL_GET;
            lhs_scan->table_index = 10;
            lhs_scan->estimated_cardinality = 10000000ULL;
            lhs_scan->has_estimated_cardinality = true;
            lhs_scan->output_bindings.push_back(ColumnBinding(10, 0));
            lhs_scan->output_bindings.push_back(ColumnBinding(10, 1));
            lhs_scan->output_types.push_back(LogicalType::BIGINT);
            lhs_scan->output_types.push_back(LogicalType::BIGINT);
            lhs_scan->column_ids.push_back(ColumnIndex(0));
            lhs_scan->column_ids.push_back(ColumnIndex(COLUMN_IDENTIFIER_ROW_ID));
            lhs_scan->scan_returned_types.push_back(LogicalType::BIGINT);
            lhs_scan->table_function.projection_pushdown = true;
            PopulateScanLoweringDesc(*lhs_scan);

            shared_ptr<ExecNode> topn = make_shared_ptr<ExecNode>();
            topn->kind = ExecNodeKind::TOP_N;
            topn->original_type = LogicalOperatorType::LOGICAL_TOP_N;
            topn->has_limit = true;
            topn->limit_val = static_cast<int64_t>(lhs_build_rows);
            topn->offset_val = 0;
            topn->estimated_cardinality = lhs_build_rows;
            topn->has_estimated_cardinality = true;
            topn->output_bindings = lhs_scan->output_bindings;
            topn->output_types = lhs_scan->output_types;
            ExecOrderSpec ord;
            ord.type = OrderType::ASCENDING;
            ord.null_order = OrderByNullType::NULLS_LAST;
            ord.expression = make_uniq<BoundColumnRefExpression>(
                LogicalType::BIGINT, ColumnBinding(10, 0));
            topn->orders.push_back(std::move(ord));
            topn->children.push_back(lhs_scan);
            shared_ptr<ExecNode> lhs_root = topn;

            shared_ptr<ExecNode> rhs_scan = make_shared_ptr<ExecNode>();
            rhs_scan->kind = ExecNodeKind::SEQ_SCAN;
            rhs_scan->original_type = LogicalOperatorType::LOGICAL_GET;
            rhs_scan->table_index = 20;
            rhs_scan->estimated_cardinality = 100000000ULL;
            rhs_scan->has_estimated_cardinality = true;
            rhs_scan->table_function.projection_pushdown = true;
            const size_t kWideCols = 100u;
            for (size_t c = 0u; c < kWideCols; ++c) {
                rhs_scan->output_bindings.push_back(ColumnBinding(20, static_cast<idx_t>(c)));
                rhs_scan->output_types.push_back(
                    (c % 4u == 0u) ? LogicalType::VARCHAR : LogicalType::BIGINT);
                rhs_scan->column_ids.push_back(ColumnIndex(static_cast<idx_t>(c)));
                rhs_scan->scan_returned_types.push_back(
                    (c % 4u == 0u) ? LogicalType::VARCHAR : LogicalType::BIGINT);
            }
            rhs_scan->output_bindings.push_back(ColumnBinding(20, static_cast<idx_t>(kWideCols)));
            rhs_scan->output_types.push_back(LogicalType::BIGINT);
            rhs_scan->column_ids.push_back(ColumnIndex(COLUMN_IDENTIFIER_ROW_ID));
            PopulateScanLoweringDesc(*rhs_scan);
            rhs_scan_out = rhs_scan;

            shared_ptr<ExecNode> rhs_child = rhs_scan;
            if (with_rhs_proj) {
                shared_ptr<ExecNode> rproj = make_shared_ptr<ExecNode>();
                rproj->kind = ExecNodeKind::PROJECTION;
                rproj->original_type = LogicalOperatorType::LOGICAL_PROJECTION;
                rproj->table_index = 21;
                rproj->estimated_cardinality = 100000000ULL;
                rproj->has_estimated_cardinality = true;
                for (size_t c = 0u; c < rhs_scan->output_bindings.size(); ++c) {
                    rproj->output_bindings.push_back(ColumnBinding(21, static_cast<idx_t>(c)));
                    rproj->output_types.push_back(rhs_scan->output_types[c]);
                    rproj->expressions.push_back(make_uniq<BoundColumnRefExpression>(
                        rhs_scan->output_types[c], rhs_scan->output_bindings[c]));
                }
                rproj->children.push_back(rhs_scan);
                rhs_child = rproj;
            }
            rhs_child_out = rhs_child;

            shared_ptr<ExecNode> join = make_shared_ptr<ExecNode>();
            join->kind = ExecNodeKind::COMPARISON_JOIN;
            join->original_type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
            join->join_type = JoinType::INNER;
            join->estimated_cardinality = lhs_build_rows;
            join->has_estimated_cardinality = true;
            join->children.push_back(lhs_root);
            join->children.push_back(rhs_child);
            for (size_t c = 0u; c < rhs_child->output_bindings.size(); ++c) {
                join->output_bindings.push_back(rhs_child->output_bindings[c]);
                join->output_types.push_back(rhs_child->output_types[c]);
            }
            ExecJoinCondSpec jc;
            jc.comparison = ExpressionType::COMPARE_EQUAL;
            jc.left = make_uniq<BoundColumnRefExpression>(
                LogicalType::BIGINT, lhs_root->output_bindings[1]);
            jc.right = make_uniq<BoundColumnRefExpression>(
                LogicalType::BIGINT, rhs_child->output_bindings[kWideCols]);
            join->join_conditions.push_back(std::move(jc));
            return join;
        };

        GpuHardwareCostProfile hw;
        hw.total_vram_bytes = 24ULL << 30;
        hw.l2_cache_bytes = 72ULL << 20;
        hw.sm_count = 128u;
        hw.est_hbm_bw_gbps = 1000.0;

        for (size_t t = 0u; t < 2u; ++t) {
            for (int proj_mode = 0; proj_mode < 2; ++proj_mode) {
                shared_ptr<ExecNode> rhs_scan, rhs_child;
                shared_ptr<ExecNode> join =
                    build_rowid_join_tree(10ULL, proj_mode == 1, rhs_scan, rhs_child);
                PhysicalSelectorInput sel_in;
                sel_in.hw = hw;
                sel_in.hw_explicit = true;
                sel_in.live_vram_budget_bytes = 8ULL << 30;
                sel_in.execution_tier = tiers[t];
                PhysicalPlanSelectionReport rep;
                CHECK_TRUE(PhysicalPlanSelector::Select(*join, sel_in, rep) && rep.ok,
                           "RowIdPointLookup small-LHS selector succeeds");
                CHECK_TRUE(join->phys_plan.join_dispatch == JoinDispatchKind::RowIdPointLookup &&
                               join->phys_plan.row_id_lookup.probe_side == 1u &&
                               !rep.skip_gpu_over_vram && !rep.use_morsel_streaming &&
                               !join->phys_plan.use_morsel_streaming &&
                               !rhs_child->phys_plan.use_morsel_streaming &&
                               !rhs_scan->phys_plan.use_morsel_streaming &&
                               rep.total_working_set_bytes < (1ULL << 30) &&
                               join->phys_plan.estimated_vram_bytes < (1ULL << 20) &&
                               rhs_child->phys_plan.estimated_vram_bytes < (1ULL << 20) &&
                               rhs_scan->phys_plan.estimated_vram_bytes < (1ULL << 20),
                           "RowIdPointLookup with build_rows<=65536 avoids 100-col RHS working-set blowup and morsel streaming");
                const GpuCostEstimate tree_est = EstimateExecTreeGpuCost(*join, 0);
                CHECK_TRUE(tree_est.estimated_vram_bytes < (1ULL << 30) &&
                               !tree_est.prefer_morsel_pipeline,
                           "EstimateExecTreeGpuCost avoids 100-col RHS blowup for RowIdPointLookup build_rows<=65536");
            }

            // Fail-safe: build_rows > 65536 conservatively recurses into wide RHS and enables streaming.
            shared_ptr<ExecNode> rhs_scan_big, rhs_child_big;
            shared_ptr<ExecNode> join_big =
                build_rowid_join_tree(100000ULL, false, rhs_scan_big, rhs_child_big);
            PhysicalSelectorInput sel_big;
            sel_big.hw = hw;
            sel_big.hw_explicit = true;
            sel_big.live_vram_budget_bytes = 8ULL << 30;
            sel_big.execution_tier = tiers[t];
            PhysicalPlanSelectionReport rep_big;
            CHECK_TRUE(PhysicalPlanSelector::Select(*join_big, sel_big, rep_big) && rep_big.ok,
                       "RowIdPointLookup large-LHS selector succeeds");
            CHECK_TRUE(join_big->phys_plan.join_dispatch == JoinDispatchKind::RowIdPointLookup &&
                           join_big->phys_plan.row_id_lookup.probe_side == 1u &&
                           rep_big.use_morsel_streaming &&
                           rep_big.total_working_set_bytes > (8ULL << 30),
                       "RowIdPointLookup with build_rows>65536 conservatively includes wide RHS and enables streaming");
            const GpuCostEstimate tree_est_big = EstimateExecTreeGpuCost(*join_big, 0);
            CHECK_TRUE(tree_est_big.estimated_vram_bytes > (8ULL << 30) &&
                           tree_est_big.prefer_morsel_pipeline,
                       "EstimateExecTreeGpuCost conservatively includes wide RHS for RowIdPointLookup build_rows>65536");

            // P1 #1: SEMI (probe_side==1) & RIGHT_SEMI (probe_side==0) with build_rows > 65536
            // must fall back to standard join build-side VRAM/cost matching ExecuteJoinOnTables.
            {
                shared_ptr<ExecNode> semi_rhs_scan, semi_rhs_child;
                shared_ptr<ExecNode> semi_join =
                    build_rowid_join_tree(100000ULL, false, semi_rhs_scan, semi_rhs_child);
                semi_join->join_type = JoinType::SEMI;
                semi_join->output_bindings = semi_join->children[0]->output_bindings;
                semi_join->output_types = semi_join->children[0]->output_types;
                PhysicalPlanSelectionReport rep_semi;
                CHECK_TRUE(PhysicalPlanSelector::Select(*semi_join, sel_big, rep_semi) && rep_semi.ok,
                           "RowIdPointLookup SEMI large-LHS selector succeeds");
                CHECK_TRUE(semi_join->phys_plan.join_dispatch == JoinDispatchKind::RowIdPointLookup &&
                               semi_join->phys_plan.row_id_lookup.probe_side == 1u &&
                               !semi_join->phys_plan.swap_join_sides &&
                               semi_join->phys_plan.estimated_vram_bytes > (8ULL << 30) &&
                               rep_semi.use_morsel_streaming,
                           "SEMI RowIdPointLookup with build_rows>65536 sizes join breaker from standard RHS build side");
                const GpuCostEstimate semi_est = EstimateExecTreeGpuCost(*semi_join, 0);
                CHECK_TRUE(semi_est.estimated_vram_bytes > (8ULL << 30) &&
                               semi_est.prefer_morsel_pipeline,
                           "EstimateExecTreeGpuCost sizes SEMI build_rows>65536 from standard RHS build side");

                shared_ptr<ExecNode> rsemi_probe_scan, rsemi_probe_child;
                shared_ptr<ExecNode> rsemi_base =
                    build_rowid_join_tree(100000ULL, false, rsemi_probe_scan, rsemi_probe_child);
                // Swap children so LHS=100M wide SEQ_SCAN (probe_side=0), RHS=100K TOP_N (build_side=1).
                std::swap(rsemi_base->children[0], rsemi_base->children[1]);
                std::swap(rsemi_base->join_conditions[0].left, rsemi_base->join_conditions[0].right);
                rsemi_base->join_type = JoinType::RIGHT_SEMI;
                rsemi_base->output_bindings = rsemi_base->children[1]->output_bindings;
                rsemi_base->output_types = rsemi_base->children[1]->output_types;
                PhysicalPlanSelectionReport rep_rsemi;
                CHECK_TRUE(PhysicalPlanSelector::Select(*rsemi_base, sel_big, rep_rsemi) && rep_rsemi.ok,
                           "RowIdPointLookup RIGHT_SEMI large-RHS selector succeeds");
                CHECK_TRUE(rsemi_base->phys_plan.join_dispatch == JoinDispatchKind::RowIdPointLookup &&
                               rsemi_base->phys_plan.row_id_lookup.probe_side == 0u &&
                               rsemi_base->phys_plan.estimated_vram_bytes > (8ULL << 30) &&
                               rep_rsemi.use_morsel_streaming,
                           "RIGHT_SEMI RowIdPointLookup with build_rows>65536 sizes join breaker from standard LHS build side");
                const GpuCostEstimate rsemi_est = EstimateExecTreeGpuCost(*rsemi_base, 0);
                CHECK_TRUE(rsemi_est.estimated_vram_bytes > (8ULL << 30) &&
                               rsemi_est.prefer_morsel_pipeline,
                           "EstimateExecTreeGpuCost sizes RIGHT_SEMI build_rows>65536 from standard LHS build side");
            }

            // P2 #7: projected==true where underlying SEQ_SCAN is wider than PROJECTION must use
            // max(proj_width, scan_width) for point_fetch_vram.
            {
                shared_ptr<ExecNode> wide_scan, narrow_proj;
                shared_ptr<ExecNode> join_np =
                    build_rowid_join_tree(1000ULL, true, wide_scan, narrow_proj);
                // Narrow PROJECTION to just 2 BIGINT columns (col 0 + rowid = 16 B/row) while
                // underlying wide_scan still reads 101 columns (>1,000 B/row).
                const idx_t rid_pos = wide_scan->output_bindings.size() - 1u;
                narrow_proj->output_bindings.clear();
                narrow_proj->output_types.clear();
                narrow_proj->expressions.clear();
                narrow_proj->output_bindings.push_back(ColumnBinding(21, 0));
                narrow_proj->output_types.push_back(wide_scan->output_types[0]);
                narrow_proj->expressions.push_back(make_uniq<BoundColumnRefExpression>(
                    wide_scan->output_types[0], wide_scan->output_bindings[0]));
                narrow_proj->output_bindings.push_back(ColumnBinding(21, 1));
                narrow_proj->output_types.push_back(LogicalType::BIGINT);
                narrow_proj->expressions.push_back(make_uniq<BoundColumnRefExpression>(
                    LogicalType::BIGINT, wide_scan->output_bindings[rid_pos]));
                join_np->output_bindings = narrow_proj->output_bindings;
                join_np->output_types = narrow_proj->output_types;
                join_np->join_conditions[0].right = make_uniq<BoundColumnRefExpression>(
                    LogicalType::BIGINT, narrow_proj->output_bindings[1]);
                PhysicalSelectorInput sel_np;
                sel_np.hw = hw;
                sel_np.hw_explicit = true;
                sel_np.live_vram_budget_bytes = 8ULL << 30;
                sel_np.execution_tier = tiers[t];
                PhysicalPlanSelectionReport rep_np;
                CHECK_TRUE(PhysicalPlanSelector::Select(*join_np, sel_np, rep_np) && rep_np.ok,
                           "RowIdPointLookup narrow-proj-over-wide-scan selector succeeds");
                CHECK_TRUE(join_np->phys_plan.join_dispatch == JoinDispatchKind::RowIdPointLookup &&
                               join_np->phys_plan.row_id_lookup.projected &&
                               narrow_proj->phys_plan.estimated_vram_bytes >= 1000ULL * 1000ULL &&
                               wide_scan->phys_plan.estimated_vram_bytes >= 1000ULL * 1000ULL &&
                               !rep_np.use_morsel_streaming,
                           "RowIdPointLookup projected==true point_fetch_vram uses max(proj_width, scan_width)");
            }
        }
    }

    // 1h. P1 #3: EstimateKeyExprsExactDomainUpperBoundAst strictly separates exact mathematical /
    //     storage-metadata upper bounds from unverified heuristics and accounts for +1 NULL.
    {
        ExecNode scan_exact;
        scan_exact.kind = ExecNodeKind::SEQ_SCAN;
        scan_exact.output_bindings.push_back(ColumnBinding(30, 0));
        scan_exact.output_bindings.push_back(ColumnBinding(30, 1));
        scan_exact.output_bindings.push_back(ColumnBinding(30, 2));
        scan_exact.output_types.push_back(LogicalType::INTEGER);
        scan_exact.output_types.push_back(LogicalType::INTEGER);
        scan_exact.output_types.push_back(LogicalType::SMALLINT);
        scan_exact.est_stats.populated = true;
        scan_exact.est_stats.col_stats.resize(3u);
        // Col 0: verified exact bound (12 distinct values including NULL).
        scan_exact.est_stats.col_stats[0].ndv_trust = DataFeatureTrust::StorageMetadataExact;
        scan_exact.est_stats.col_stats[0].exact_ndv_upper_bound = 12ULL;
        scan_exact.est_stats.col_stats[0].distinct_count = 10ULL;
        // Col 1: unverified heuristic estimate only (must NEVER produce exact bound).
        scan_exact.est_stats.col_stats[1].ndv_trust = DataFeatureTrust::UnverifiedEstimate;
        scan_exact.est_stats.col_stats[1].exact_ndv_upper_bound = 0ULL;
        scan_exact.est_stats.col_stats[1].distinct_count = 50ULL;
        // Col 2: SMALLINT hard domain (65537 with NULL).
        scan_exact.est_stats.col_stats[2].ndv_trust = DataFeatureTrust::UnverifiedEstimate;

        BoundColumnRefExpression k_exact(LogicalType::INTEGER, ColumnBinding(30, 0));
        BoundColumnRefExpression k_unverified(LogicalType::INTEGER, ColumnBinding(30, 1));
        BoundColumnRefExpression k_smallint(LogicalType::SMALLINT, ColumnBinding(30, 2));
        BoundColumnRefExpression k_bool(LogicalType::BOOLEAN, ColumnBinding(30, 99));
        BoundCastExpression k_try_bool(make_uniq<BoundColumnRefExpression>(
                                           LogicalType::BOOLEAN, ColumnBinding(30, 99)),
                                       LogicalType::INTEGER, BoundCastInfo(nullptr), true);

        const uint64_t exact_single = ast_analysis::EstimateKeyExprsExactDomainUpperBoundAst(
            *con.context, &scan_exact, {&k_exact}, 1000000ULL);
        CHECK_TRUE(exact_single == 12ULL,
                   "Exact domain bound uses StorageMetadataExact exact_ndv_upper_bound");

        const uint64_t exact_prod = ast_analysis::EstimateKeyExprsExactDomainUpperBoundAst(
            *con.context, &scan_exact, {&k_exact, &k_bool}, 1000000ULL);
        CHECK_TRUE(exact_prod == 36ULL,
                   "Exact domain bound multiplies exact column bound by BOOL (+1 NULL = 3)");

        const uint64_t exact_smallint = ast_analysis::EstimateKeyExprsExactDomainUpperBoundAst(
            *con.context, &scan_exact, {&k_smallint}, 1000000ULL);
        CHECK_TRUE(exact_smallint == 65537ULL,
                   "Exact domain bound for SMALLINT includes +1 NULL (65537)");

        const uint64_t exact_try_bool = ast_analysis::EstimateKeyExprsExactDomainUpperBoundAst(
            *con.context, &scan_exact, {&k_try_bool}, 1000000ULL);
        CHECK_TRUE(exact_try_bool == 4ULL,
                   "Exact domain bound for TRY_CAST(BOOLEAN AS INTEGER) accounts for TRY_CAST NULL");

        const uint64_t exact_mixed = ast_analysis::EstimateKeyExprsExactDomainUpperBoundAst(
            *con.context, &scan_exact, {&k_exact, &k_unverified}, 1000000ULL);
        CHECK_TRUE(exact_mixed == 0ULL,
                   "Exact domain bound returns 0 when any key lacks a verified exact bound");

        // Temporal EXTRACT(HOUR FROM TIMESTAMP) -> 26ULL; EXTRACT(HOUR FROM INTERVAL) -> 0ULL.
        CHECK_TRUE(!con.Query("CREATE TABLE t_ts_ndv (ts TIMESTAMP, iv INTERVAL)")->HasError(),
                   "create temporal ndv table");
        shared_ptr<ExecNode> ts_root, iv_root;
        PhysicalPlanSelectionReport ts_rep, iv_rep;
        CHECK_TRUE(lower_and_select(
                       "SELECT EXTRACT(HOUR FROM ts) AS h, COUNT(*) FROM t_ts_ndv GROUP BY 1",
                       ExecutionTier::Tier2Spec, ts_root, ts_rep),
                   "lower EXTRACT(HOUR FROM TIMESTAMP)");
        CHECK_TRUE(lower_and_select(
                       "SELECT EXTRACT(HOUR FROM iv) AS h, COUNT(*) FROM t_ts_ndv GROUP BY 1",
                       ExecutionTier::Tier2Spec, iv_root, iv_rep),
                   "lower EXTRACT(HOUR FROM INTERVAL)");
        std::vector<const ExecNode *> ts_aggs, iv_aggs;
        CollectExecNodesByKind(ts_root.get(), ExecNodeKind::AGGREGATE, ts_aggs);
        CollectExecNodesByKind(iv_root.get(), ExecNodeKind::AGGREGATE, iv_aggs);
        CHECK_TRUE(ts_aggs.size() == 1u && ts_aggs[0]->groups.size() == 1u &&
                       iv_aggs.size() == 1u && iv_aggs[0]->groups.size() == 1u,
                   "temporal extract queries have single-key AGGREGATE");
        con.BeginTransaction();
        const uint64_t ts_hr_ub = ast_analysis::EstimateKeyExprsExactDomainUpperBoundAst(
            *con.context, ts_aggs[0]->children[0].get(), {ts_aggs[0]->groups[0].get()}, 1000000ULL);
        const uint64_t iv_hr_ub = ast_analysis::EstimateKeyExprsExactDomainUpperBoundAst(
            *con.context, iv_aggs[0]->children[0].get(), {iv_aggs[0]->groups[0].get()}, 1000000ULL);
        con.Commit();
        CHECK_TRUE(ts_hr_ub == 26ULL && iv_hr_ub == 0ULL,
                   "EXTRACT(HOUR FROM TIMESTAMP) has exact bound 26 while INTERVAL has no static bound");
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
