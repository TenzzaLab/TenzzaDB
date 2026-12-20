// SPDX-License-Identifier: Apache-2.0
// Standalone plan IR, direct LogicalOperator lowerer, predicate extractor, wide-row
// .tzdb fetcher, and zero-GPU-load LogicalTzdbCpuSource / PhysicalTzdbCpuSource operators
// for clean storage-metadata queries and small/pruned .tzdb compressed-domain CPU execution.
// Strict -std=c++11; zero NativePlan / legacy / GPU library dependencies.
#pragma once

#include "storage/tzdb_store.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_storage_api.h"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/enums/operator_result_type.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/storage/storage_index.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class TableCatalogEntry;

namespace tenzza {

class TenzzaClientContextState;

enum class TzdbCpuPlanKind : uint8_t {
    EMPTY_RESULT = 0,
    CONSTANT_ROW = 1,
    UNGROUPED_AGGREGATE_SCAN = 2,
    LINEAR_AGGREGATE_SCAN = 3,
    GROUPED_AGGREGATE_SCAN = 4,
    FILTERED_SCAN = 5,
    ORDERED_FILTERED_SCAN = 6,
};

enum class TzdbCpuAggKind : int32_t {
    COUNT_STAR = 0,
    COUNT_VALUE = 1,
    SUM = 2,
    AVG = 3,
    MIN = 4,
    MAX = 5,
};

enum class TzdbCpuFilterClauseKind : int32_t {
    COMPARE = 0,
    IN = 1,
    AND = 2,
    OR = 3,
};

enum class TzdbCpuStringPredKind : int32_t {
    NE = 0,
    LIKE_CONTAINS = 1,
};

enum class TzdbCpuTemporalOp : int32_t {
    NONE = 0,
    DATE_TRUNC_SECOND = 1,
    DATE_TRUNC_MINUTE = 2,
    DATE_TRUNC_HOUR = 3,
    DATE_TRUNC_DAY = 4,
    EXTRACT_MINUTE = 5,
};

struct TzdbCpuScanSpec {
    TableFunction function;
    unique_ptr<FunctionData> bind_data;
    vector<ColumnIndex> column_ids;
    vector<idx_t> projection_ids;
    vector<LogicalType> output_types;
    unique_ptr<TableFilterSet> table_filters;
};

struct TzdbCpuFilterClause {
    TzdbCpuFilterClauseKind kind;
    int32_t column_index; // index into TzdbCpuPlan::filter_input_indices
    int32_t compare_op;   // TenzzaPredOp (TENZZA_PRED_EQ..TENZZA_PRED_GE)
    Value constant;
    vector<Value> in_values;
    int32_t left_index;
    int32_t right_index;

    TzdbCpuFilterClause()
        : kind(TzdbCpuFilterClauseKind::COMPARE),
          column_index(-1),
          compare_op(TENZZA_PRED_EQ),
          left_index(-1),
          right_index(-1) {}
};

struct TzdbCpuStringFilterSpec {
    idx_t input_index;
    TzdbCpuStringPredKind kind;
    bool negate;
    std::vector<uint8_t> literal;

    TzdbCpuStringFilterSpec()
        : input_index(DConstants::INVALID_INDEX),
          kind(TzdbCpuStringPredKind::NE),
          negate(false) {}
};

struct TzdbCpuStringCasePredicate {
    idx_t input_index;
    int32_t op; // TenzzaPredOp
    int64_t cmp_val;

    TzdbCpuStringCasePredicate()
        : input_index(DConstants::INVALID_INDEX), op(TENZZA_PRED_EQ), cmp_val(0LL) {}
};

struct TzdbCpuStringCaseSpec {
    idx_t source_input_index;
    idx_t output_index;
    string else_literal;
    vector<TzdbCpuStringCasePredicate> predicates;

    TzdbCpuStringCaseSpec()
        : source_input_index(DConstants::INVALID_INDEX),
          output_index(DConstants::INVALID_INDEX) {}
};

struct TzdbCpuTemporalKeyExpr {
    bool active;
    idx_t output_slot;
    idx_t ts_scan_slot;
    TzdbCpuTemporalOp op;
    LogicalTypeId result_type_id;

    TzdbCpuTemporalKeyExpr()
        : active(false),
          output_slot(DConstants::INVALID_INDEX),
          ts_scan_slot(DConstants::INVALID_INDEX),
          op(TzdbCpuTemporalOp::NONE),
          result_type_id(LogicalTypeId::INVALID) {}
};

struct TzdbCpuLinearAggregateSpec {
    int64_t scale;
    int64_t offset;

    TzdbCpuLinearAggregateSpec() : scale(1LL), offset(0LL) {}
};

struct TzdbCpuAggregateSpec {
    TzdbCpuAggKind kind;
    int64_t input_index; // -1 for COUNT(*)
    LogicalType input_type;
    LogicalType result_type;

    TzdbCpuAggregateSpec()
        : kind(TzdbCpuAggKind::COUNT_STAR),
          input_index(-1),
          input_type(LogicalType::INVALID),
          result_type(LogicalType::INVALID) {}
};

struct TzdbCpuUngroupedAffineOutputSpec {
    idx_t base_sum_aggregate_index;
    idx_t count_aggregate_index;
    int64_t constant;
    bool subtract;

    TzdbCpuUngroupedAffineOutputSpec()
        : base_sum_aggregate_index(DConstants::INVALID_INDEX),
          count_aggregate_index(DConstants::INVALID_INDEX),
          constant(0LL),
          subtract(false) {}
};

struct TzdbCpuGroupedKeySpec {
    idx_t runtime_source_index;
    LogicalType logical_type;

    TzdbCpuGroupedKeySpec()
        : runtime_source_index(DConstants::INVALID_INDEX),
          logical_type(LogicalType::INVALID) {}
};

struct TzdbCpuOrderedSortKeySpec {
    idx_t source_index;
    LogicalType type;
    int32_t order_type; // 0 = ASC, 1 = DESC
    int32_t null_order; // 0 = NULLS_LAST, 1 = NULLS_FIRST

    TzdbCpuOrderedSortKeySpec()
        : source_index(DConstants::INVALID_INDEX),
          type(LogicalType::INVALID),
          order_type(0),
          null_order(0) {}
};

struct TzdbCpuPredItem {
    idx_t scan_slot;
    int32_t op; // TenzzaPredOp or local CPU IS_NULL/IS_NOT_NULL
    int32_t in_count;
    int64_t vals[8];

    TzdbCpuPredItem() : scan_slot(0), op(TENZZA_PRED_EQ), in_count(0) {
        for (int i = 0; i < 8; ++i) {
            vals[i] = 0LL;
        }
    }
};

struct TzdbCpuPredSet {
    std::vector<TzdbCpuPredItem> fixed_preds;
    bool has_nonempty_str;
    idx_t nonempty_str_slot;
    bool has_like;
    idx_t like_slot;
    int32_t like_negate;
    std::vector<uint8_t> like_lit;

    TzdbCpuPredSet()
        : has_nonempty_str(false),
          nonempty_str_slot(DConstants::INVALID_INDEX),
          has_like(false),
          like_slot(DConstants::INVALID_INDEX),
          like_negate(0) {}
};

struct TzdbCpuPlan {
    TzdbCpuPlanKind kind;
    vector<LogicalType> types;
    vector<Value> constant_values;
    unique_ptr<TzdbCpuScanSpec> scan;

    bool storage_metadata_only;
    bool cpu_small_tzdb_eligible;
    string forced_variant;

    // Filter state
    vector<idx_t> filter_input_indices;
    vector<TzdbCpuFilterClause> filter_clauses;
    int32_t filter_root_index;
    vector<TzdbCpuStringFilterSpec> string_filters;

    // Shape 1: Ungrouped aggregate scan
    vector<TzdbCpuAggregateSpec> aggregates;
    vector<idx_t> aggregate_output_indices;
    vector<TzdbCpuUngroupedAffineOutputSpec> ungrouped_affine_outputs;

    // Shape 1b: Linear aggregate scan
    idx_t linear_input_index;
    bool linear_filter_fusion_selected;
    int32_t linear_filter_op; // TenzzaPredOp
    int64_t linear_filter_int64_value;
    vector<TzdbCpuLinearAggregateSpec> linear_aggregate_specs;

    // Shape 2: Grouped aggregate scan
    TzdbCpuTemporalKeyExpr temporal_key_expr;
    unique_ptr<TzdbCpuStringCaseSpec> string_case;
    vector<TzdbCpuGroupedKeySpec> grouped_keys;
    vector<TzdbCpuAggregateSpec> grouped_aggregates;
    vector<idx_t> grouped_output_sources;
    vector<idx_t> grouped_order_sources;
    vector<bool> grouped_order_descending;
    vector<bool> grouped_order_nulls_first;
    int64_t grouped_limit;
    int64_t grouped_offset;
    int64_t grouped_having_count_greater_than;
    bool grouped_unordered_limit;
    bool grouped_filtered_topn;

    // Shape 3: Filtered scan
    vector<idx_t> filtered_output_sources;

    // Shape 4: Ordered filtered scan (Top-K)
    int64_t ordered_limit;
    int64_t ordered_offset;
    vector<TzdbCpuOrderedSortKeySpec> ordered_sort_keys;
    vector<idx_t> ordered_output_sources;
    bool ordered_late_materialized;
    unique_ptr<TzdbCpuScanSpec> ordered_fetch_scan;
    vector<idx_t> ordered_fetch_output_sources;

    TzdbCpuPlan()
        : kind(TzdbCpuPlanKind::EMPTY_RESULT),
          storage_metadata_only(false),
          cpu_small_tzdb_eligible(false),
          filter_root_index(-1),
          linear_input_index(0),
          linear_filter_fusion_selected(false),
          linear_filter_op(TENZZA_PRED_EQ),
          linear_filter_int64_value(0LL),
          grouped_limit(-1),
          grouped_offset(0),
          grouped_having_count_greater_than(-1),
          grouped_unordered_limit(false),
          grouped_filtered_topn(false),
          ordered_limit(-1),
          ordered_offset(0),
          ordered_late_materialized(false) {}

    idx_t GroupedAggregateSourceOffset() const {
        return grouped_keys.size();
    }
};

class TzdbCpuSourceState : public GlobalSourceState {
public:
    bool emitted;
    bool stage_materialized;
    vector<vector<Value>> stage_output_columns;
    idx_t stage_output_offset;
    shared_ptr<TenzzaClientContextState> hook_state_ref;

    explicit TzdbCpuSourceState(shared_ptr<TenzzaClientContextState> hook_state_p)
        : emitted(false),
          stage_materialized(false),
          stage_output_offset(0),
          hook_state_ref(std::move(hook_state_p)) {}

    idx_t MaxThreads() override {
        return 1;
    }
};

class PhysicalTzdbCpuSource : public PhysicalOperator {
public:
    PhysicalTzdbCpuSource(vector<LogicalType> types_p, idx_t estimated_cardinality_p,
                          shared_ptr<TzdbCpuPlan> cpu_plan_p,
                          shared_ptr<TenzzaClientContextState> hook_state_p);
    ~PhysicalTzdbCpuSource() override;

    bool IsSource() const override {
        return true;
    }
    bool ParallelSource() const override {
        return false;
    }

    string GetName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;

    unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
    SourceResultType GetData(ExecutionContext &context, DataChunk &chunk,
                             OperatorSourceInput &input) const override;

    const shared_ptr<TzdbCpuPlan> &GetCpuPlan() const {
        return cpu_plan;
    }

private:
    shared_ptr<TzdbCpuPlan> cpu_plan;
    shared_ptr<TenzzaClientContextState> hook_state;
};

class LogicalTzdbCpuSource : public LogicalExtensionOperator {
public:
    LogicalTzdbCpuSource(vector<ColumnBinding> output_bindings_p,
                         vector<LogicalType> output_types_p,
                         idx_t estimated_rows_p,
                         shared_ptr<TzdbCpuPlan> cpu_plan_p,
                         shared_ptr<TenzzaClientContextState> hook_state_p);

    PhysicalOperator &CreatePlan(ClientContext &context, PhysicalPlanGenerator &planner) override;
    vector<ColumnBinding> GetColumnBindings() override;
    void ResolveColumnBindings(ColumnBindingResolver &res,
                               vector<ColumnBinding> &bindings) override;
    vector<idx_t> GetTableIndex() const override;
    idx_t EstimateCardinality(ClientContext &context) override;
    string GetName() const override;
    string GetExtensionName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;

protected:
    void ResolveTypes() override;

private:
    vector<ColumnBinding> output_bindings;
    vector<LogicalType> output_types;
    idx_t estimated_rows;
    shared_ptr<TzdbCpuPlan> cpu_plan;
    shared_ptr<TenzzaClientContextState> hook_state;
};

// Direct LogicalOperator -> TzdbCpuPlan lowering (fail-closed, zero GPU library loads).
unique_ptr<TzdbCpuPlan> LowerLogicalPlanToTzdbCpuPlan(ClientContext &context,
                                                      const LogicalOperator &root);

// Evaluates clean unfiltered storage-metadata queries (EMPTY_RESULT, CONSTANT_ROW,
// or COUNT(*)/MIN/MAX over clean .tzdb / read-only DuckDB tables) with zero GPU load.
bool IsCleanStorageMetadataOnlyTzdbCpuPlan(ClientContext &context, const TzdbCpuPlan &plan,
                                           vector<Value> &out_values);

// Unified fail-closed predicate extractor across table_filters + filter_clauses + string_filters.
bool TzdbCpuExtractAllPredicates(const TzdbCpuPlan &plan, bool allow_like,
                                 size_t max_fixed_preds, TzdbCpuPredSet &out);

// Resolves a LogicalGet ColumnIndex to a DuckDB TableCatalogEntry StorageIndex.
StorageIndex TzdbCpuResolveStorageIndex(TableCatalogEntry &table, const ColumnIndex &column_id);

// Fast parallel wide-row .tzdb point fetcher (used by Shape 3/4 CPU execution).
bool FetchTzdbRowsFast(ClientContext &ctx, const TzdbTableHandle &tz,
                       const std::vector<uint64_t> &rids,
                       const std::vector<uint32_t> &col_ids,
                       const vector<LogicalType> &out_types, DataChunk &out,
                       std::string &err);

// Returns true iff a physical plan tree (including PREPARE/EXECUTE) contains PhysicalTzdbCpuSource.
bool PhysicalPlanContainsTzdbCpuSource(const PhysicalOperator &op);

} // namespace tenzza
} // namespace duckdb
