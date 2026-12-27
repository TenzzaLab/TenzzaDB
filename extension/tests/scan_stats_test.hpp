// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Copyright 2026 TenzzaLab
#pragma once

#include "optimizer/cost/column_stats_provider.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/statistics/node_statistics.hpp"

#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

struct CountingScanBindData : TableFunctionData {
    idx_t rows = 1000;
    mutable size_t estimates = 0;
    mutable std::vector<column_t> columns;
};

inline void TestBoundScanStatistics(Connection &con, const ExecNode &table,
                                    const ColumnStatsProvider &provider,
                                    void (*check)(bool, const std::string &, int)) {
    RuntimeStatsCache cache;
    auto make_scan = [](bool direct) {
        auto node = make_shared_ptr<ExecNode>();
        node->kind = direct ? ExecNodeKind::DIRECT_STORAGE_SCAN : ExecNodeKind::SEQ_SCAN;
        node->original_type = LogicalOperatorType::LOGICAL_GET;
        node->output_types = {LogicalType::BOOLEAN, LogicalType::INTEGER, LogicalType::BOOLEAN};
        auto &bind = direct ? node->direct_storage.bind_data : node->bind_data;
        bind = make_uniq<CountingScanBindData>();
        node->table_function.cardinality = [](ClientContext &, const FunctionData *data) {
            const auto &counter = data->Cast<CountingScanBindData>();
            ++counter.estimates;
            return make_uniq<NodeStatistics>(counter.rows);
        };
        node->table_function.statistics = [](ClientContext &, const FunctionData *data, column_t col) {
            data->Cast<CountingScanBindData>().columns.push_back(col);
            return unique_ptr<BaseStatistics>();
        };
        auto &ids = direct ? node->direct_storage.column_ids : node->column_ids;
        auto &projection = direct ? node->direct_storage.projection_ids : node->projection_ids;
        auto &types = direct ? node->direct_storage.returned_types : node->scan_returned_types;
        ids = {ColumnIndex(3), ColumnIndex(7), ColumnIndex(1)};
        projection = {2, 0, 2};
        types.assign(8, LogicalType::INTEGER);
        types[1] = types[7] = LogicalType::BOOLEAN;
        auto &filters = direct ? node->direct_storage.table_filters : node->table_filters;
        filters = make_uniq<TableFilterSet>();
        for (idx_t relative = 1; relative <= 2; ++relative) {
            const auto key = direct ? ids[relative].GetPrimaryIndex() : relative;
            filters->PushFilter(ColumnIndex(key),
                                make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, Value::BOOLEAN(true)));
        }
        return node;
    };

    auto sequential = make_scan(false);
    auto direct = make_scan(true);
    auto &left = sequential->bind_data->Cast<CountingScanBindData>();
    auto &right = direct->direct_storage.bind_data->Cast<CountingScanBindData>();
    right.rows = 2000;
    ExecNode root;
    root.kind = ExecNodeKind::CROSS_PRODUCT;
    root.children = {sequential, direct};
    root.output_types = sequential->output_types;
    root.output_types.insert(root.output_types.end(), direct->output_types.begin(), direct->output_types.end());
    con.BeginTransaction();
    uint64_t rows = 0;
    check(!provider.HasExactScanRowCount(con.context.get(), *sequential, rows) && !left.estimates,
          "An exact-row probe skips the cardinality callback", __LINE__);
    PropagatePlanStats(con.context.get(), root, provider, cache);
    check(left.estimates == 1 && right.estimates == 1,
          "Each scan estimates base rows once across projected and hidden columns", __LINE__);
    check(left.columns == std::vector<column_t>({1, 3, 1, 7}),
          "Sequential filter keys use the relative position and include the pruned physical column", __LINE__);
    // Both predicates address Boolean columns (one projected and one pruned).
    // The default Boolean domain includes NULL, so each predicate retains one third.
    check(sequential->est_stats.est_rows == 111 && direct->est_stats.est_rows == 222,
          "Both scans estimate the two Boolean predicates using their own column numbering", __LINE__);
    check(sequential->est_stats.row_count_trust == DataFeatureTrust::UnverifiedEstimate &&
              direct->est_stats.row_count_trust == DataFeatureTrust::UnverifiedEstimate,
          "Cardinality callbacks supply estimates only", __LINE__);
    sequential->table_filters.reset();
    direct->direct_storage.table_filters.reset();
    left.rows = 3000;
    PropagatePlanStats(con.context.get(), root, provider, cache);
    check(left.estimates == 2 && right.estimates == 2 && sequential->est_stats.est_rows == 3000 &&
              direct->est_stats.est_rows == 2000 && sequential->est_stats.col_stats[1].distinct_count == 300,
          "Replanning resolves each scan independently and refreshes its default column statistics", __LINE__);
    con.Commit();

    // Use the previously queried DuckDB table to exercise visibility with a warm provider.
    con.BeginTransaction();
    check(!con.Query("INSERT INTO stats_tbl VALUES (501, 0, 'local')")->HasError(),
          "Transaction-local insert succeeded", __LINE__);
    uint64_t hash = 0, epoch = 0;
    provider.ResolveScanIdentity(con.context.get(), table, hash, epoch);
    check(hash == 0 && epoch == 0 && !provider.HasExactScanRowCount(con.context.get(), table, rows),
          "Uncommitted rows prevent reuse of committed metadata", __LINE__);
    con.Rollback();
    con.BeginTransaction();
    provider.ResolveScanIdentity(con.context.get(), table, hash, epoch);
    check(hash != 0 && provider.HasExactScanRowCount(con.context.get(), table, rows) && rows == 500,
          "Rollback restores the committed scan identity and row count", __LINE__);
    con.Commit();
}

} // namespace tenzza
} // namespace duckdb
