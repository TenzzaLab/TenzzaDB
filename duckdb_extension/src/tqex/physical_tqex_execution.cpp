// SPDX-License-Identifier: Apache-2.0
#include "tqex/physical_tqex_execution.hpp"
#include "tqex_compact_case_key.hpp"

#include "tqex/native_aggregate_backend.hpp"
#include "tqex/execution/host_column_buffer.hpp"
#include "tqex/execution/resident_batch.hpp"
#include "tqex/execution/grouped_window.hpp"
#include "tqex/execution/grouped_distinct_window.hpp"
#include "tqex/execution/prepared_count_window_sql.hpp"
#include "tqex/execution/prepared_multi_count_window_sql.hpp"
#include "tqex/execution/prepared_multi_distinct_window_sql.hpp"
#include "tqex/execution/prepared_avg_window_sql.hpp"
#include "tqex/execution/prepared_ungrouped_aggregate_sql.hpp"
#include "tqex/execution/prepared_temporal_count_window_sql.hpp"
#include "tqex/execution/string_case_category_cache.hpp"
#include "tqex/native_phase_scope.hpp"
#include "tqex/execution/small_grouped_window.hpp"
#include "tqex/execution/numeric_order_rank_cache.hpp"
#include "tqex/execution/exact_code_domain.hpp"
#include "tqex/execution/numeric_filter_graph_cache.hpp"
#include "tqex/execution/row_topn_window.hpp"
#include "tqex/execution/scan_lifecycle.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_optimizer_hook.hpp"
#include "execution/gpu_upload_lock.hpp"
#include "execution/duckdb_storage_stats.hpp"

#include "duckdb/function/table_function.hpp"
#include "duckdb/function/partition_stats.hpp"
#include "duckdb/function/scalar/string_common.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/execution/partition_info.hpp"
#include "duckdb/planner/filter/dynamic_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/data_table.hpp"
#ifdef TQEX_PACKED_VARCHAR_130
#include "duckdb/common/bitpacking.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/table/column_data.hpp"
#endif
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include "duckdb/parallel/task_scheduler.hpp"
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace tqex {

namespace {

int64_t NativeEnvPositiveInt64(const char *name, int64_t fallback,
                               int64_t maximum) {
    const auto *raw = std::getenv(name);
    if (!raw || !*raw) {
        return fallback;
    }
    char *end = nullptr;
    errno = 0;
    const auto parsed = std::strtoll(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || parsed <= 0) {
        return fallback;
    }
    return std::min<int64_t>(parsed, maximum);
}

int64_t NativeVarcharDictionaryMaxRows() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_VARCHAR_DICTIONARY_MAX_ROWS", 268435456, 268435456);
    return value;
}
int64_t NativeVarcharDictionaryMaxStringBytes() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_VARCHAR_DICTIONARY_MAX_STRING_BYTES",
        40LL * 1024LL * 1024LL * 1024LL, 64LL * 1024LL * 1024LL * 1024LL);
    return value;
}
idx_t NativeVarcharDictionaryReservationBytes() {
    static const auto value = static_cast<idx_t>(NativeEnvPositiveInt64(
        "TQEX_VARCHAR_DICTIONARY_RESERVATION_BYTES",
        40LL * 1024LL * 1024LL * 1024LL, 64LL * 1024LL * 1024LL * 1024LL));
    return value;
}
idx_t NativeVarcharDictionaryResidentCapBytes() {
    static const auto value = static_cast<idx_t>(NativeEnvPositiveInt64(
        "TQEX_VARCHAR_DICTIONARY_RESIDENT_CAP_BYTES",
        48LL * 1024LL * 1024LL * 1024LL, 64LL * 1024LL * 1024LL * 1024LL));
    return value;
}
idx_t NativeResidentCacheBytes() {
    static const auto value = static_cast<idx_t>(NativeEnvPositiveInt64(
        "TQEX_NATIVE_RESIDENT_CACHE_BYTES",
        64LL * 1024LL * 1024LL * 1024LL,
        64LL * 1024LL * 1024LL * 1024LL));
    return value;
}
int64_t NativeVarcharPredicateLutCacheBytes() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_VARCHAR_PREDICATE_LUT_CACHE_BYTES", 64LL * 1024LL * 1024LL,
        8LL * 1024LL * 1024LL * 1024LL);
    return value;
}
int64_t NativeVarcharTransformLutCacheBytes() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_VARCHAR_TRANSFORM_LUT_CACHE_BYTES", 64LL * 1024LL * 1024LL,
        8LL * 1024LL * 1024LL * 1024LL);
    return value;
}
int64_t NativeStringCaseDictionaryResultBytes() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_STRING_CASE_DICTIONARY_RESULT_BYTES", 1024LL * 1024LL * 1024LL,
        16LL * 1024LL * 1024LL * 1024LL);
    return value;
}
constexpr int64_t NATIVE_GROUPED_UPDATE_MANY_AUTO_MAX_CAPACITY = 4096;

bool CanUseGroupedUniqueCount(const NativePlan &plan);
bool CanUseGroupedDistinctOnce(const NativePlan &plan);
bool HasLengthOnlyCategoryTransforms(const NativePlan &plan);
bool CanUseGroupedResidentCache(const NativePlan &plan, string *reason = nullptr);
bool ScanFiltersPushed(const NativePlan &plan);
bool CanUseFilteredResidentCache(const NativePlan &plan);
bool CanUseOrderedResidentCache(const NativePlan &plan);
bool CanUseOrderedPersistentResidentCache(const NativePlan &plan);
bool CanUseOrderedBoundedNumericTopN(const NativePlan &plan);
bool CanReplayGroupedStringMin(const NativePlan &plan);

bool TryGetIntegralFilterValue(const Value &value, const LogicalType &type,
                               int64_t &result) {
    try {
        const auto cast_value = value.DefaultCastAs(type);
        switch (type.id()) {
        case LogicalTypeId::TINYINT:
            result = cast_value.GetValue<int8_t>();
            return true;
        case LogicalTypeId::SMALLINT:
            result = cast_value.GetValue<int16_t>();
            return true;
        case LogicalTypeId::INTEGER:
            result = cast_value.GetValue<int32_t>();
            return true;
        case LogicalTypeId::DATE:
            result = cast_value.GetValue<date_t>().days;
            return true;
        case LogicalTypeId::BIGINT:
            result = cast_value.GetValue<int64_t>();
            return true;
        default:
            return false;
        }
    } catch (...) {
        return false;
    }
}

bool TryGetExactFilterColumnRange(ClientContext &context, const NativePlan &plan,
                                  idx_t filter_input_index, int64_t &minimum,
                                  int64_t &maximum) {
    if (!plan.scan || !plan.scan->bind_data ||
        filter_input_index >= plan.filter_input_indices.size()) {
        return false;
    }
    const auto source = plan.filter_input_indices[filter_input_index];
    if (source >= plan.scan->column_ids.size() ||
        source >= plan.scan->output_types.size()) {
        return false;
    }
    const auto &column_id = plan.scan->column_ids[source];
    if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        return false;
    }
    auto &table = bind.table.Cast<DuckTableEntry>();
    auto stats = table.GetStatistics(
        context, NumericCast<column_t>(column_id.GetPrimaryIndex()));
    if (!stats || !NumericStats::HasMinMax(*stats) ||
        !stats->CanHaveNoNull()) {
        return false;
    }
    return TryGetIntegralFilterValue(
               NumericStats::Min(*stats), plan.scan->output_types[source],
               minimum) &&
           TryGetIntegralFilterValue(
               NumericStats::Max(*stats), plan.scan->output_types[source],
               maximum) &&
           minimum <= maximum;
}

bool NativeFilterClauseCannotMatch(ClientContext &context,
                                   const NativePlan &plan,
                                   int32_t clause_index) {
    if (clause_index < 0 ||
        NumericCast<idx_t>(clause_index) >= plan.filter_clauses.size()) {
        return false;
    }
    const auto &clause = plan.filter_clauses[NumericCast<idx_t>(clause_index)];
    if (clause.kind == TQEX_FILTER_CLAUSE_AND) {
        return NativeFilterClauseCannotMatch(context, plan,
                                             clause.left_index) ||
               NativeFilterClauseCannotMatch(context, plan,
                                             clause.right_index);
    }
    if (clause.kind == TQEX_FILTER_CLAUSE_OR) {
        return NativeFilterClauseCannotMatch(context, plan,
                                             clause.left_index) &&
               NativeFilterClauseCannotMatch(context, plan,
                                             clause.right_index);
    }
    if (clause.kind != TQEX_FILTER_CLAUSE_COMPARE) {
        return false;
    }
    if (clause.scalar_type != TQEX_FILTER_SCALAR_INT32 &&
        clause.scalar_type != TQEX_FILTER_SCALAR_INT64 &&
        clause.scalar_type != TQEX_FILTER_SCALAR_DATE) {
        return false;
    }
    if (clause.column_index < 0 ||
        NumericCast<idx_t>(clause.column_index) >=
            plan.filter_input_indices.size()) {
        return false;
    }
    const auto source =
        plan.filter_input_indices[NumericCast<idx_t>(clause.column_index)];
    if (source >= plan.scan->output_types.size()) {
        return false;
    }
    int64_t constant = 0;
    int64_t minimum = 0;
    int64_t maximum = 0;
    if (!TryGetIntegralFilterValue(
            clause.scalar_value, plan.scan->output_types[source],
            constant) ||
        !TryGetExactFilterColumnRange(
            context, plan, NumericCast<idx_t>(clause.column_index),
            minimum, maximum)) {
        return false;
    }
    switch (clause.compare_kind) {
    case TQEX_FILTER_COMPARE_EQ:
        return constant < minimum || constant > maximum;
    case TQEX_FILTER_COMPARE_LT:
        return minimum >= constant;
    case TQEX_FILTER_COMPARE_LE:
        return minimum > constant;
    case TQEX_FILTER_COMPARE_GT:
        return maximum <= constant;
    case TQEX_FILTER_COMPARE_GE:
        return maximum < constant;
    default:
        return false;
    }
}

bool FilteredScanCanPruneToEmpty(ClientContext &context,
                                 const NativePlan &plan) {
    return plan.kind == NativePlanKind::FILTERED_SCAN && plan.scan &&
           plan.filter_root_index >= 0 &&
           plan.string_filters.empty() &&
           NativeFilterClauseCannotMatch(context, plan,
                                         plan.filter_root_index);
}

// Storage metadata (appended row counts and column min/max) describes every
// row ever appended to a table, not the rows that are still visible: a row
// group that carries version information keeps the counts and bounds of the
// rows a delete removed until they are vacuumed. Answering a query from that
// metadata is only allowed when DuckDB proves every row group is exact, which
// is the same proof its own COUNT(*) rewrite requires.
bool TryGetExactTableRowCount(ClientContext &context, const NativePlan &plan,
                              idx_t &row_count) {
    if (!plan.scan || !plan.scan->bind_data) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        return false;
    }
    auto &storage = bind.table.Cast<DuckTableEntry>().GetStorage();
    idx_t exact_rows = 0;
    for (const auto &partition : storage.GetPartitionStats(context)) {
        if (partition.count_type != CountType::COUNT_EXACT) {
            return false;
        }
        exact_rows += partition.count;
    }
    if (exact_rows != storage.GetTotalRows()) {
        return false;
    }
    row_count = exact_rows;
    return true;
}

bool TryGetUngroupedMinMaxStorageValues(ClientContext &context,
                                        const NativePlan &plan,
                                        vector<Value> &values) {
    values.clear();
    if (plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN ||
        !plan.scan || !plan.scan->bind_data ||
        plan.aggregates.size() != 2 || plan.types.size() != 2 ||
        plan.aggregate_output_indices.size() != 2 ||
        !plan.filter_clauses.empty() || plan.filter_root_index >= 0 ||
        !plan.string_filters.empty() || !plan.string_transforms.empty() ||
        plan.string_case || !plan.expression_instructions.empty() ||
        !plan.varchar_dictionary_requests.empty()) {
        return false;
    }

    idx_t source = DConstants::INVALID_INDEX;
    for (idx_t aggregate_index = 0; aggregate_index < plan.aggregates.size();
         ++aggregate_index) {
        const auto &aggregate = plan.aggregates[aggregate_index];
        if ((aggregate.backend_spec.kind != TQEX_AGGREGATE_KIND_MIN &&
             aggregate.backend_spec.kind != TQEX_AGGREGATE_KIND_MAX) ||
            aggregate.backend_spec.input_index < 0 ||
            aggregate.string_distinct || aggregate.decimal_product_sum) {
            return false;
        }
        const auto aggregate_source =
            NumericCast<idx_t>(aggregate.backend_spec.input_index);
        if (aggregate_source >= plan.scan->column_ids.size() ||
            aggregate_source >= plan.scan->output_types.size() ||
            plan.scan->column_ids[aggregate_source].IsRowIdColumn() ||
            plan.scan->column_ids[aggregate_source].IsEmptyColumn() ||
            aggregate.input_type != plan.scan->output_types[aggregate_source] ||
            aggregate.result_type != aggregate.input_type ||
            (source != DConstants::INVALID_INDEX &&
             source != aggregate_source)) {
            return false;
        }
        source = aggregate_source;
    }
    for (idx_t output = 0; output < plan.aggregate_output_indices.size();
         ++output) {
        if (plan.aggregate_output_indices[output] >= plan.aggregates.size() ||
            plan.types[output] !=
                plan.aggregates[plan.aggregate_output_indices[output]].result_type) {
            return false;
        }
    }
    if (source == DConstants::INVALID_INDEX) {
        return false;
    }

    idx_t row_count = 0;
    if (!TryGetExactTableRowCount(context, plan, row_count)) {
        values.clear();
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    values.resize(plan.types.size());
    if (row_count == 0) {
        for (idx_t output = 0; output < values.size(); ++output) {
            values[output] = Value(plan.types[output]);
        }
        return true;
    }

    auto stats = bind.table.Cast<DuckTableEntry>().GetStatistics(
        context, NumericCast<column_t>(
                     plan.scan->column_ids[source].GetPrimaryIndex()));
    if (!stats || !NumericStats::HasMinMax(*stats)) {
        values.clear();
        return false;
    }
    for (idx_t output = 0; output < values.size(); ++output) {
        const auto aggregate_index = plan.aggregate_output_indices[output];
        const auto &aggregate = plan.aggregates[aggregate_index];
        const auto &stat_value =
            aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_MIN
                ? NumericStats::Min(*stats)
                : NumericStats::Max(*stats);
        try {
            values[output] = stat_value.DefaultCastAs(plan.types[output]);
        } catch (...) {
            values.clear();
            return false;
        }
    }
    return true;
}

bool IsGroupedUpdateManyKind(int32_t kind) {
    return kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_SUM ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_AVG;
}

void RecordGroupedUpdateInput(
    vector<tqex_grouped_aggregate_batch_input> &inputs,
    unordered_set<int32_t> &incompatible_inputs, int32_t input_index,
    int32_t data_slot, int32_t aggregate_kind) {
    const auto existing = std::find_if(
        inputs.begin(), inputs.end(),
        [&](const tqex_grouped_aggregate_batch_input &input) {
            return input.input_index == input_index;
        });
    if (existing == inputs.end()) {
        inputs.push_back({input_index, data_slot});
    } else if (existing->data_slot != data_slot) {
        throw InternalException(
            "native grouped aggregate input maps to inconsistent resident slots");
    }
    if (!IsGroupedUpdateManyKind(aggregate_kind)) {
        incompatible_inputs.insert(input_index);
    }
}

void ApplyGroupedUpdateInputs(
    NativeAggregateBackend &backend, NativeGroupedAggregateProgram &program,
    const tqex_batch_state *batch, int32_t group_id_slot,
    const vector<tqex_grouped_aggregate_batch_input> &inputs,
    const unordered_set<int32_t> &incompatible_inputs,
    TqexFusionPolicy policy) {
    vector<tqex_grouped_aggregate_batch_input> compatible;
    vector<tqex_grouped_aggregate_batch_input> legacy;
    compatible.reserve(inputs.size());
    legacy.reserve(inputs.size());
    for (const auto &input : inputs) {
        if (incompatible_inputs.find(input.input_index) ==
            incompatible_inputs.end()) {
            compatible.push_back(input);
        } else {
            legacy.push_back(input);
        }
    }

    const bool select_many =
        policy == TqexFusionPolicy::REQUIRED ||
        (policy == TqexFusionPolicy::AUTO && compatible.size() >= 3 &&
         backend.AllocatedGroupedAggregateCapacity(program) <=
             NATIVE_GROUPED_UPDATE_MANY_AUTO_MAX_CAPACITY);
    if (policy == TqexFusionPolicy::REQUIRED && compatible.empty()) {
        throw InvalidInputException(
            "required grouped multi-update has no compatible COUNT/SUM/AVG inputs");
    }
    if (select_many && !compatible.empty()) {
        backend.UpdateGroupedManyFromBatch(program, batch, group_id_slot,
                                           compatible);
    } else {
        legacy.insert(legacy.end(), compatible.begin(), compatible.end());
    }
    for (const auto &input : legacy) {
        backend.UpdateGroupedFromBatch(program, input.input_index, batch,
                                       group_id_slot, input.data_slot);
    }
}

bool IsExpectedVarcharDictionaryBudgetRejection(const string &message) {
    const auto contains = [&](const char *needle) {
        return message.find(needle) != string::npos;
    };
    return (contains("string dictionary live payload ") &&
            contains(" exceeds max_live_payload_bytes ")) ||
           contains("string dictionary row count exceeds max_rows") ||
           contains("string dictionary input bytes exceed max_string_bytes") ||
           contains("string dictionary FINALIZE estimate exceeds state bounds") ||
           contains("finalize expected_row_count_at_eof is outside max_rows") ||
           contains("string dictionary category count exceeds its bound") ||
           contains("string dictionary category bytes exceed max_string_bytes") ||
           contains("final string dictionary payload exceeds max_live_payload_bytes");
}

struct NativeVarcharDictionaryExecutionRequest {
    explicit NativeVarcharDictionaryExecutionRequest(
        const NativeVarcharDictionaryRequest &request_p)
        : request(request_p) {
    }

    NativeVarcharDictionaryRequest request;
    ResidentVarcharDictionaryKey key;
    ResidentVarcharDictionaryHandle handle;
    ResidentVarcharDictionaryBuildLease build_lease;
    shared_ptr<NativeStringDictionaryProgram> builder;
    int64_t scanned_rows = 0;
    bool eligible = false;
};

// Drops the optional dense replay input, returning its native batch and its
// resident ledger lease.
void ReleaseFilteredResidentInput(CachedResidentBatch &item,
                                  NativeAggregateBackend *backend) {
    if (!item.filtered_input) {
        return;
    }
    item.filtered_input->prepared_count_window.reset();
    item.filtered_input->prepared_multi_count_window.reset();
    item.filtered_input->reservation.Reset();
    if (backend && item.filtered_input->batch) {
        backend->DestroyBatch(item.filtered_input->batch);
    }
    item.filtered_input->batch = nullptr;
    item.filtered_input.reset();
}

struct ResidentUngroupedCacheEntry {
    ResidentUngroupedCacheEntry(
        string key_p, shared_ptr<NativeAggregateBackend> backend_p,
        weak_ptr<TqexClientContextState> owner_p,
        vector<ResidentVarcharDictionaryHandle> pinned_dictionaries_p)
        : key(std::move(key_p)), backend(std::move(backend_p)),
          owner(std::move(owner_p)),
          pinned_dictionaries(std::move(pinned_dictionaries_p)) {
    }

    ~ResidentUngroupedCacheEntry() {
        Clear();
    }

    void Clear() {
        grouped_topn_pipeline.reset();
        grouped_topn_pipeline_reservation.Reset();
        if (backend) {
            for (auto &item : batches) {
                ReleaseFilteredResidentInput(item, backend.get());
                item.numeric_filter_graph.reset();
                item.prepared_multi_distinct_window.reset();
                item.prepared_avg_window.reset();
                item.prepared_ungrouped_aggregate.reset();
                backend->DestroyBatch(item.batch);
                item.batch = nullptr;
            }
        }
        batches.clear();
        byte_size = 0;
        complete = false;
    }

    string key;
    shared_ptr<NativeAggregateBackend> backend;
    weak_ptr<TqexClientContextState> owner;
    // Dictionary payload is charged by its registry reservation.  Holding the
    // publication handle here only pins the immutable domain for cached
    // code-only sidecars; it must not be counted again in byte_size.
    vector<ResidentVarcharDictionaryHandle> pinned_dictionaries;
    shared_ptr<NativeGroupedTopNPipelineProgram> grouped_topn_pipeline;
    tqex_grouped_topn_pipeline_metrics grouped_topn_pipeline_metrics {};
    ResidentCacheReservation grouped_topn_pipeline_reservation;
    vector<CachedResidentBatch> batches;
    idx_t byte_size = 0;
    bool complete = false;
};

struct GroupedTopNPipelineQualification {
    bool eligible = false;
    string reason = "DISABLED";
    NativeGroupedTopNPipelineShape shape;
    tqex_grouped_topn_pipeline_spec spec {};
    string cache_suffix;
};

struct NumericPairCountWindowQualification {
    bool eligible = false;
    string reason = "DISABLED";
    NativeNumericPairCountWindowShape shape;
    tqex_numeric_pair_count_window_spec spec {};
};

struct MultiKeyCountOnceQualification {
    bool eligible = false;
    string reason = "DISABLED";
    NativeMultiKeyCountOnceShape shape;
    tqex_multi_key_count_once_spec spec {};
};

struct TemporalMinuteCountQualification {
    bool eligible = false;
    string reason = "DISABLED";
    NativeTemporalMinuteCountShape shape;
};

struct CachedJoinedAggregateBatch {
    CachedJoinedAggregateBatch(tqex_batch_state *batch_p,
                               int32_t raw_column_count_p,
                               idx_t byte_size_p,
                               ResidentCacheReservation reservation_p)
        : batch(batch_p), raw_column_count(raw_column_count_p),
          byte_size(byte_size_p), reservation(std::move(reservation_p)) {
    }

    tqex_batch_state *batch = nullptr;
    int32_t raw_column_count = 0;
    idx_t byte_size = 0;
    ResidentCacheReservation reservation;
};

struct ResidentJoinedAggregateCacheEntry {
    ResidentJoinedAggregateCacheEntry(
        string key_p, shared_ptr<NativeAggregateBackend> backend_p,
        weak_ptr<TqexClientContextState> owner_p)
        : key(std::move(key_p)), backend(std::move(backend_p)),
          owner(std::move(owner_p)) {
    }

    ~ResidentJoinedAggregateCacheEntry() {
        Clear();
    }

    void Clear() {
        if (backend) {
            for (auto &item : batches) {
                if (item.batch) {
                    backend->DestroyBatch(item.batch);
                    item.batch = nullptr;
                }
            }
        }
        batches.clear();
        byte_size = 0;
        complete = false;
    }

    string key;
    shared_ptr<NativeAggregateBackend> backend;
    weak_ptr<TqexClientContextState> owner;
    vector<CachedJoinedAggregateBatch> batches;
    idx_t byte_size = 0;
    bool complete = false;
};

idx_t OrderedWindowLimit(const NativePlan &plan) {
    if (plan.ordered_limit < 0) {
        throw InternalException("ordered filtered scan requires a LIMIT");
    }
    const auto limit = NumericCast<idx_t>(plan.ordered_limit);
    const auto offset = plan.ordered_offset < 0 ? idx_t(0) : NumericCast<idx_t>(plan.ordered_offset);
    return limit + offset;
}

bool CanUseOrderedPersistentTopN(const NativePlan &plan) {
    return plan.ordered_persistent_topn_eligible;
}

// The late-fetch planner derives every string predicate from this same scan's
// table filters. CopyNativeScanFilters copies all of them, or none. A bounded
// window therefore needs only the sort column and the original physical rowid.
bool CanUseLateFetchWindow(const NativePlan &plan) {
    if (!plan.ordered_late_materialized || !plan.ordered_fetch_scan || !ScanFiltersPushed(plan) ||
        plan.ordered_output_sources.size() != 1 || plan.ordered_sort_keys.size() != 1 ||
        plan.ordered_limit <= 0 || plan.ordered_offset < 0 || OrderedWindowLimit(plan) > 32 ||
        plan.string_filters.empty() || plan.filter_program || !plan.filter_clauses.empty()) return false;
    const auto source = plan.ordered_output_sources[0];
    const auto &key = plan.ordered_sort_keys.front();
    return !key.null_order && (key.type == LogicalType::TIMESTAMP || key.type == LogicalType::INTEGER ||
           key.type == LogicalType::BIGINT) && source < plan.scan->column_ids.size() &&
           plan.scan->column_ids[source].IsRowIdColumn();
}

Value OrderedRowTopNStringValue(const NativeRowTopNOutputColumn &column,
                                int64_t row, int64_t row_count) {
    if (column.scalar_type != TQEX_SORT_SCALAR_STRING || row < 0 ||
        row >= row_count ||
        column.validity.size() != NumericCast<idx_t>(row_count) ||
        column.offsets.size() != NumericCast<idx_t>(row_count + 1)) {
        throw InternalException(
            "persistent ordered VARCHAR Top-N output is malformed");
    }
    if (!column.validity[NumericCast<idx_t>(row)]) {
        return Value(LogicalType::VARCHAR);
    }
    const auto begin = column.offsets[NumericCast<idx_t>(row)];
    const auto end = column.offsets[NumericCast<idx_t>(row + 1)];
    if (begin < 0 || end < begin ||
        NumericCast<idx_t>(end) > column.bytes.size()) {
        throw InternalException(
            "persistent ordered VARCHAR Top-N byte range is invalid");
    }
    if (begin == end) {
        return Value(string());
    }
    return Value(string(
        reinterpret_cast<const char *>(column.bytes.data() + begin),
        NumericCast<idx_t>(end - begin)));
}

Value SelectedDictionaryStringValue(
    const NativeStringDictionarySelectedValues &values, idx_t row) {
    const auto row_count = values.validity.size();
    if (row >= row_count || values.offsets.size() != row_count + 1) {
        throw InternalException(
            "selected dictionary VARCHAR output is malformed");
    }
    if (!values.validity[row]) {
        return Value(LogicalType::VARCHAR);
    }
    const auto begin = values.offsets[row];
    const auto end = values.offsets[row + 1];
    if (begin < 0 || end < begin ||
        NumericCast<idx_t>(end) > values.bytes.size()) {
        throw InternalException(
            "selected dictionary VARCHAR byte range is invalid");
    }
    if (begin == end) {
        return Value(string());
    }
    return Value(string(
        reinterpret_cast<const char *>(values.bytes.data() + begin),
        NumericCast<idx_t>(end - begin)));
}

int32_t SortScalarTypeForLogical(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        return TQEX_SORT_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
        return TQEX_SORT_SCALAR_INT64;
    case LogicalTypeId::FLOAT:
        return TQEX_SORT_SCALAR_FLOAT32;
    case LogicalTypeId::DOUBLE:
        return TQEX_SORT_SCALAR_FLOAT64;
    case LogicalTypeId::VARCHAR:
        return TQEX_SORT_SCALAR_STRING;
    default:
        throw InternalException("unsupported ordered scan sort key type");
    }
}

mutex resident_ungrouped_cache_lock;
// Deliberately raw: CUDA tensors must be released while their owning
// connection/backend is alive. A process-static smart pointer can run after
// the CUDA caching allocator has shut down and crash on program exit.
ResidentUngroupedCacheEntry *resident_ungrouped_cache = nullptr;

mutex resident_joined_aggregate_cache_lock;
ResidentJoinedAggregateCacheEntry *resident_joined_aggregate_cache = nullptr;

struct CachedStageScanMorsel {
    CachedStageScanMorsel(tqex_batch_state *batch_p,
                          vector<int32_t> resident_slots_p,
                          idx_t byte_size_p, int32_t raw_column_count_p,
                          int64_t row_count_p,
                          ResidentCacheReservation reservation_p)
        : batch(batch_p), resident_slots(std::move(resident_slots_p)),
          byte_size(byte_size_p), raw_column_count(raw_column_count_p),
          row_count(row_count_p), reservation(std::move(reservation_p)) {
    }
    tqex_batch_state *batch = nullptr;
    vector<int32_t> resident_slots;
    idx_t byte_size = 0;
    int32_t raw_column_count = 0;
    int64_t row_count = 0;
    ResidentCacheReservation reservation;
};

struct ResidentStageGraphCacheEntry {
    ResidentStageGraphCacheEntry(
        string key_p, shared_ptr<NativeAggregateBackend> backend_p,
        weak_ptr<TqexClientContextState> owner_p)
        : key(std::move(key_p)), backend(std::move(backend_p)),
          owner(std::move(owner_p)) {
    }
    ~ResidentStageGraphCacheEntry() {
        Clear();
    }
    void Clear() {
        if (backend) {
            for (auto &stage : stages) {
                for (auto &morsel : stage.second) {
                    if (morsel.batch) {
                        backend->DestroyBatch(morsel.batch);
                        morsel.batch = nullptr;
                    }
                }
            }
        }
        stages.clear();
        completed_stages.clear();
        byte_size = 0;
        complete = false;
    }
    string key;
    shared_ptr<NativeAggregateBackend> backend;
    weak_ptr<TqexClientContextState> owner;
    std::unordered_map<NativeStageId, vector<CachedStageScanMorsel>> stages;
    std::unordered_set<NativeStageId> completed_stages;
    idx_t byte_size = 0;
    bool complete = false;
};

mutex resident_stage_graph_cache_lock;
ResidentStageGraphCacheEntry *resident_stage_graph_cache = nullptr;

void DestroyResidentStageGraphCache() {
    delete resident_stage_graph_cache;
    resident_stage_graph_cache = nullptr;
}

void DestroyResidentUngroupedCache() {
    delete resident_ungrouped_cache;
    resident_ungrouped_cache = nullptr;
}

void DestroyResidentJoinedAggregateCache() {
    delete resident_joined_aggregate_cache;
    resident_joined_aggregate_cache = nullptr;
}

// A native scan may hand DuckDB's pushed predicates back to the table scan so
// row groups are pruned and non-matching rows never reach TQEX materialization.
// Every resident replay cache stores the *input* rows and re-applies predicates
// on replay, so those caches are disabled for a filtered scan: their key does
// not encode predicate constants, and a filtered batch must never be replayed
// for a different predicate. The scan itself is then cheap enough that the
// whole-query cost stays below the cached full-input replay.
bool ScanFiltersPushed(const NativePlan &plan) {
    return plan.scan && plan.scan->table_filters &&
           !plan.scan->table_filters->filters.empty();
}

bool IsUngroupedResidentCacheShape(const NativePlan &plan) {
    const auto ungrouped =
        plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN && plan.scan &&
        plan.aggregate_backend && !plan.aggregates.empty() &&
        plan.expression_instructions.empty();
    return ungrouped || CanUseOrderedResidentCache(plan) ||
           CanUseGroupedResidentCache(plan) || CanUseFilteredResidentCache(plan);
}

bool CanUseUngroupedResidentCache(ClientContext &context,
                                  const NativePlan &plan) {
    if (ScanFiltersPushed(plan) || !IsUngroupedResidentCacheShape(plan) ||
        !context.transaction.IsAutoCommit() ||
        plan.scan->function.name != "seq_scan" || !plan.scan->bind_data) {
        return false;
    }
    auto &bind_data = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind_data.table.IsDuckTable() || bind_data.table.deleted ||
        !bind_data.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind_data.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        return false;
    }
    return bind_data.table.Cast<DuckTableEntry>().GetStorage().IsRoot();
}

void AppendResidentDictionaryDomains(
    string &key,
    const vector<unique_ptr<NativeVarcharDictionaryExecutionRequest>>
        &requests) {
    for (const auto &runtime : requests) {
        if (!runtime || !runtime->eligible || !runtime->handle.Valid()) {
            key += "|dictionary=unavailable";
            continue;
        }
        const auto &request = runtime->request;
        const auto &cache_key = runtime->key;
        key += "|dictionary_request=" +
               std::to_string(static_cast<uint32_t>(request.scan_kind));
        key += ":stage=" + std::to_string(request.stage_id);
        key += ":output=" + std::to_string(request.output_source);
        key += ":rowid=" + std::to_string(request.rowid_source);
        key += ":raw=" + std::to_string(request.requires_raw_varchar ? 1 : 0);
        key += ":selected_decode=" +
               std::to_string(request.selected_decode_only ? 1 : 0);
        key += ":category_transform=" +
               std::to_string(request.category_transform_only ? 1 : 0);
        for (auto component : cache_key.physical_column_path) {
            key += ":physical=" + std::to_string(component);
        }
        key += ":type=" + cache_key.logical_type;
        key += ":collation=" + cache_key.collation;
        key += ":dictionary_abi=" +
               std::to_string(cache_key.dictionary_abi_version);
        key += ":code_semantics=" +
               std::to_string(cache_key.code_semantics_version);
        key += ":domain_id=" +
               std::to_string(runtime->handle.DictionaryId());
        key += ":cardinality=" +
               std::to_string(runtime->handle.Cardinality());
        key += ":semantics=" +
               std::to_string(runtime->handle.Semantics());
        key += ":domain_device=" +
               std::to_string(runtime->handle.DeviceIndex());
    }
}

bool ExactIntegralColumnDomain(
    ClientContext &context, const NativePlan &plan, idx_t source,
    int32_t expected_scalar_type, int64_t &minimum, int64_t &maximum,
    int32_t &nullable, string &reason) {
    if (!plan.scan || source >= plan.scan->output_types.size() ||
        source >= plan.scan->column_ids.size()) {
        reason = "STATS_SOURCE_OUT_OF_RANGE";
        return false;
    }
    const auto &column_id = plan.scan->column_ids[source];
    if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
        reason = "STATS_SOURCE_NOT_BASE_COLUMN";
        return false;
    }
    const auto &type = plan.scan->output_types[source];
    if ((expected_scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32 &&
         type.InternalType() != PhysicalType::INT32) ||
        (expected_scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64 &&
         type.InternalType() != PhysicalType::INT64)) {
        reason = "STATS_PHYSICAL_TYPE_MISMATCH";
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    auto &table = bind.table.Cast<DuckTableEntry>();
    auto stats = table.GetStatistics(
        context, NumericCast<column_t>(column_id.GetPrimaryIndex()));
    if (!stats || !NumericStats::HasMinMax(*stats) ||
        !stats->CanHaveNoNull()) {
        reason = "STATS_NOT_EXACT_NUMERIC_DOMAIN";
        return false;
    }
    nullable = stats->CanHaveNull() ? 1 : 0;
    const auto min_value = NumericStats::Min(*stats);
    const auto max_value = NumericStats::Max(*stats);
    try {
        if (expected_scalar_type ==
            TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32) {
            minimum = min_value.GetValue<int32_t>();
            maximum = max_value.GetValue<int32_t>();
        } else {
            minimum = min_value.GetValue<int64_t>();
            maximum = max_value.GetValue<int64_t>();
        }
    } catch (...) {
        reason = "STATS_VALUE_CONVERSION";
        return false;
    }
    if (minimum > maximum) {
        reason = "STATS_RANGE_INVALID";
        return false;
    }
    return true;
}

bool ExactIntegralColumnRange(
    ClientContext &context, const NativePlan &plan, idx_t source,
    int32_t expected_scalar_type, int64_t &minimum, int64_t &maximum,
    string &reason) {
    int32_t nullable = 0;
    if (!ExactIntegralColumnDomain(
            context, plan, source, expected_scalar_type, minimum, maximum,
            nullable, reason)) {
        return false;
    }
    if (nullable != 0) {
        reason = "STATS_NOT_EXACT_NONNULL";
        return false;
    }
    return true;
}

template <class T>
int64_t CheckedGroupedAffineInteger(
    const NativeGroupedAffineOutputSpec &spec, int64_t base_value) {
    const auto base = NumericCast<T>(base_value);
    const auto constant = NumericCast<T>(spec.constant);
    T result = 0;
    const auto valid = spec.subtract
                           ? TrySubtractOperator::Operation(base, constant,
                                                            result)
                           : TryAddOperator::Operation(base, constant, result);
    if (!valid) {
        throw OutOfRangeException(
            "Overflow in grouped affine determinant %s (%s %s %s)!",
            spec.result_type.ToString(), NumericHelper::ToString(base),
            spec.subtract ? "-" : "+",
            NumericHelper::ToString(constant));
    }
    return NumericCast<int64_t>(result);
}

int64_t CheckedGroupedAffineInteger(
    const NativeGroupedAffineOutputSpec &spec, int64_t base_value) {
    switch (spec.result_type.id()) {
    case LogicalTypeId::TINYINT:
        return CheckedGroupedAffineInteger<int8_t>(spec, base_value);
    case LogicalTypeId::SMALLINT:
        return CheckedGroupedAffineInteger<int16_t>(spec, base_value);
    case LogicalTypeId::INTEGER:
        return CheckedGroupedAffineInteger<int32_t>(spec, base_value);
    case LogicalTypeId::BIGINT:
        return CheckedGroupedAffineInteger<int64_t>(spec, base_value);
    default:
        throw InternalException(
            "native grouped affine output is not a signed fixed-width integer");
    }
}

void ValidateGroupedAffineOutputRanges(ClientContext &context,
                                       const NativePlan &plan) {
    if (plan.grouped_affine_outputs.empty()) {
        return;
    }
    if (!plan.scan || !plan.scan->bind_data) {
        throw InternalException(
            "native grouped affine outputs require a bound base scan");
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        throw InvalidInputException(
            "native grouped affine determinant range cannot be proven for a non-DuckDB table");
    }
    auto &table = bind.table.Cast<DuckTableEntry>();
    const auto total_rows = table.GetStorage().GetTotalRows();
    if (total_rows == 0) {
        return;
    }
    const auto key_count =
        plan.grouped_keys.empty() ? idx_t(1) : plan.grouped_keys.size();
    for (const auto &spec : plan.grouped_affine_outputs) {
        if (spec.base_key_index >= key_count) {
            throw InternalException(
                "native grouped affine determinant base key is out of range");
        }
        const auto base_source =
            plan.grouped_keys.empty()
                ? plan.grouped_group_key_input_index
                : plan.grouped_keys[spec.base_key_index]
                      .runtime_source_index;
        const auto &base_type =
            plan.grouped_keys.empty()
                ? plan.grouped_group_key_type
                : plan.grouped_keys[spec.base_key_index].logical_type;
        if (base_type != spec.result_type ||
            base_source >= plan.scan->column_ids.size()) {
            throw InternalException(
                "native grouped affine determinant base key contract is inconsistent");
        }
        const auto &column_id =
            plan.scan->column_ids[base_source];
        if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
            throw InvalidInputException(
                "native grouped affine determinant range cannot be proven for a synthetic column");
        }
        auto stats = table.GetStatistics(
            context, NumericCast<column_t>(column_id.GetPrimaryIndex()));
        if (!stats || !NumericStats::HasMinMax(*stats)) {
            if (stats && !stats->CanHaveNoNull()) {
                continue;
            }
            throw InvalidInputException(
                "native grouped affine determinant range is unavailable; refusing unchecked key elimination");
        }
        const auto minimum = NumericStats::Min(*stats);
        const auto maximum = NumericStats::Max(*stats);
        int64_t minimum_value = 0;
        int64_t maximum_value = 0;
        switch (spec.result_type.id()) {
        case LogicalTypeId::TINYINT:
            minimum_value = minimum.GetValue<int8_t>();
            maximum_value = maximum.GetValue<int8_t>();
            break;
        case LogicalTypeId::SMALLINT:
            minimum_value = minimum.GetValue<int16_t>();
            maximum_value = maximum.GetValue<int16_t>();
            break;
        case LogicalTypeId::INTEGER:
            minimum_value = minimum.GetValue<int32_t>();
            maximum_value = maximum.GetValue<int32_t>();
            break;
        case LogicalTypeId::BIGINT:
            minimum_value = minimum.GetValue<int64_t>();
            maximum_value = maximum.GetValue<int64_t>();
            break;
        default:
            throw InternalException(
                "native grouped affine determinant type is unsupported");
        }
        bool selected_range_empty = false;
        if (plan.filter_clauses.size() == 1 &&
            plan.filter_root_index == 0) {
            const auto &clause = plan.filter_clauses[0];
            if (clause.kind == TQEX_FILTER_CLAUSE_COMPARE &&
                clause.compare_kind == TQEX_FILTER_COMPARE_NE &&
                clause.column_index >= 0 &&
                NumericCast<idx_t>(clause.column_index) <
                    plan.filter_input_indices.size() &&
                plan.filter_input_indices[NumericCast<idx_t>(
                    clause.column_index)] == base_source &&
                clause.scalar_value.type() == spec.result_type &&
                !clause.scalar_value.IsNull()) {
                int64_t excluded = 0;
                switch (spec.result_type.id()) {
                case LogicalTypeId::TINYINT:
                    excluded = clause.scalar_value.GetValue<int8_t>();
                    break;
                case LogicalTypeId::SMALLINT:
                    excluded = clause.scalar_value.GetValue<int16_t>();
                    break;
                case LogicalTypeId::INTEGER:
                    excluded = clause.scalar_value.GetValue<int32_t>();
                    break;
                case LogicalTypeId::BIGINT:
                    excluded = clause.scalar_value.GetValue<int64_t>();
                    break;
                default:
                    throw InternalException(
                        "native grouped affine determinant filter type is unsupported");
                }
                if (minimum_value == maximum_value &&
                    excluded == minimum_value) {
                    selected_range_empty = true;
                } else {
                    if (excluded == minimum_value) {
                        minimum_value++;
                    }
                    if (excluded == maximum_value) {
                        maximum_value--;
                    }
                }
            }
        }
        // Same-type add/subtract by a constant is monotonic. Checking exact
        // storage endpoints proves every row, including groups outside Top-N.
        if (!selected_range_empty) {
            (void)CheckedGroupedAffineInteger(spec, minimum_value);
            (void)CheckedGroupedAffineInteger(spec, maximum_value);
        }
    }
}

GroupedTopNPipelineQualification QualifyGroupedTopNPipeline(
    ClientContext &context, const NativePlan &plan) {
    GroupedTopNPipelineQualification result;
    if (!plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0) {
        result.reason = "DEVICE_NOT_CUDA";
        return result;
    }
    if (!TryGetNativeGroupedTopNPipelineShape(
            plan, result.shape, result.reason)) {
        return result;
    }
    if (!context.transaction.IsAutoCommit()) {
        result.reason = "SNAPSHOT_NOT_AUTOCOMMIT";
        return result;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        result.reason = "SNAPSHOT_NOT_IMMUTABLE_ROOT";
        return result;
    }

    auto &spec = result.spec;
    for (idx_t key = 0; key < 2; ++key) {
        spec.key_scalar_types[key] = result.shape.key_scalar_types[key];
        if (!ExactIntegralColumnRange(
                context, plan, result.shape.key_sources[key],
                spec.key_scalar_types[key], spec.key_min_values[key],
                spec.key_max_values[key], result.reason)) {
            return result;
        }
    }
    const auto &sum_aggregate =
        plan.grouped_aggregates[result.shape.sum_aggregate_index];
    const auto &avg_aggregate =
        plan.grouped_aggregates[result.shape.avg_aggregate_index];
    spec.sum_scalar_type = sum_aggregate.backend_spec.scalar_type;
    spec.avg_scalar_type = avg_aggregate.backend_spec.scalar_type;
    if (!ExactIntegralColumnRange(
            context, plan, result.shape.sum_source, spec.sum_scalar_type,
            spec.sum_min_value, spec.sum_max_value, result.reason) ||
        !ExactIntegralColumnRange(
            context, plan, result.shape.avg_source, spec.avg_scalar_type,
            spec.avg_min_value, spec.avg_max_value, result.reason)) {
        return result;
    }
    spec.max_input_rows = NumericCast<int64_t>(
        bind.table.GetStorage().GetTotalRows());
    spec.limit = plan.grouped_limit;
    spec.offset = plan.grouped_offset;
    spec.order_descending = 1;

    result.cache_suffix = "|grouped_topn_pipeline=v1";
    for (idx_t key = 0; key < 2; ++key) {
        result.cache_suffix +=
            ":key=" + std::to_string(result.shape.key_sources[key]) +
            ":scalar=" + std::to_string(spec.key_scalar_types[key]) +
            ":min=" + std::to_string(spec.key_min_values[key]) +
            ":max=" + std::to_string(spec.key_max_values[key]);
    }
    result.cache_suffix +=
        ":filter=" + std::to_string(result.shape.filter_source) +
        ":count=" + std::to_string(result.shape.count_aggregate_index) +
        ":sum=" + std::to_string(result.shape.sum_source) +
        ":sum_scalar=" + std::to_string(spec.sum_scalar_type) +
        ":sum_min=" + std::to_string(spec.sum_min_value) +
        ":sum_max=" + std::to_string(spec.sum_max_value) +
        ":avg=" + std::to_string(result.shape.avg_source) +
        ":avg_scalar=" + std::to_string(spec.avg_scalar_type) +
        ":avg_min=" + std::to_string(spec.avg_min_value) +
        ":avg_max=" + std::to_string(spec.avg_max_value) +
        ":limit=" + std::to_string(spec.limit) +
        ":offset=" + std::to_string(spec.offset);
    for (const auto source : plan.grouped_output_sources) {
        result.cache_suffix += ":output=" + std::to_string(source);
    }
    result.eligible = true;
    result.reason = plan.cuda_graph_policy == TqexFusionPolicy::OFF
                        ? "DISABLED"
                        : "BUILDING";
    return result;
}

NumericPairCountWindowQualification QualifyNumericPairCountWindow(
    ClientContext &context, const NativePlan &plan) {
    NumericPairCountWindowQualification result;
    if (!plan.numeric_pair_count_window_capable ||
        !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0) {
        result.reason = "CAPABILITY_OR_DEVICE_UNAVAILABLE";
        return result;
    }
    if (!TryGetNativeNumericPairCountWindowShape(
            plan, result.shape, result.reason)) {
        return result;
    }
    if (!context.transaction.IsAutoCommit()) {
        result.reason = "SNAPSHOT_NOT_AUTOCOMMIT";
        return result;
    }
    if (plan.scan->function.name != "seq_scan") {
        result.reason = "SCAN_NOT_BASE_SEQ_SCAN";
        return result;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        result.reason = "SNAPSHOT_NOT_IMMUTABLE_ROOT";
        return result;
    }
    const auto row_count = bind.table.GetStorage().GetTotalRows();
    if (row_count <= 0 ||
        row_count > TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_ROWS) {
        result.reason = "ROW_COUNT_OUT_OF_RANGE";
        return result;
    }
    for (idx_t key = 0; key < 2; ++key) {
        result.spec.key_scalar_types[key] =
            result.shape.key_scalar_types[key];
        if (!ExactIntegralColumnDomain(
                context, plan, result.shape.key_sources[key],
                result.spec.key_scalar_types[key],
                result.spec.key_min_values[key],
                result.spec.key_max_values[key],
                result.spec.key_nullable[key], result.reason)) {
            return result;
        }
    }
    result.spec.descending = plan.grouped_order_descending[0];
    result.spec.nulls_first = plan.grouped_order_nulls_first[0];
    result.spec.limit = plan.grouped_limit;
    result.spec.offset = plan.grouped_offset;
    result.eligible = true;
    result.reason = "ELIGIBLE";
    return result;
}

MultiKeyCountOnceQualification QualifyMultiKeyCountOnce(
    ClientContext &context, const NativePlan &plan) {
    MultiKeyCountOnceQualification result;
    if (!plan.multi_key_count_once_capable || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        !TryGetNativeMultiKeyCountOnceShape(
            plan, result.shape, result.reason)) {
        result.reason = "CAPABILITY_OR_SHAPE_UNAVAILABLE";
        return result;
    }
    if (!context.transaction.IsAutoCommit() ||
        plan.scan->function.name != "seq_scan") {
        result.reason = "SNAPSHOT_OR_SCAN_UNAVAILABLE";
        return result;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        result.reason = "SNAPSHOT_NOT_IMMUTABLE_ROOT";
        return result;
    }
    result.spec.key_count = NumericCast<int32_t>(result.shape.key_count);
    for (idx_t key = 0; key < result.shape.key_count; ++key) {
        result.spec.keys[key].scalar_type = result.shape.key_scalar_types[key];
        result.spec.keys[key].nulls_first = 0;
    }
    result.spec.descending = plan.grouped_unordered_limit ? 1 : plan.grouped_order_descending[0];
    result.spec.limit = plan.grouped_limit;
    result.spec.offset = plan.grouped_offset;
    result.eligible = true;
    result.reason = "ELIGIBLE";
    return result;
}

TemporalMinuteCountQualification QualifyTemporalMinuteCount(
    ClientContext &context, const NativePlan &plan) {
    TemporalMinuteCountQualification result;
    if (!plan.temporal_minute_count_capable || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0) {
        result.reason = "CAPABILITY_OR_DEVICE_UNAVAILABLE";
        return result;
    }
    if (!TryGetNativeTemporalMinuteCountShape(
            plan, result.shape, result.reason)) {
        return result;
    }
    if (!context.transaction.IsAutoCommit()) {
        result.reason = "SNAPSHOT_NOT_AUTOCOMMIT";
        return result;
    }
    if (plan.scan->function.name != "seq_scan") {
        result.reason = "SCAN_NOT_BASE_SEQ_SCAN";
        return result;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        result.reason = "SNAPSHOT_NOT_IMMUTABLE_ROOT";
        return result;
    }
    const auto row_count = bind.table.GetStorage().GetTotalRows();
    if (row_count <= 0 ||
        row_count > TQEX_TEMPORAL_COUNT_ONCE_MAX_INPUT_ROWS) {
        result.reason = "ROW_COUNT_OUT_OF_RANGE";
        return result;
    }
    result.eligible = true;
    result.reason = "ELIGIBLE";
    return result;
}

string UngroupedResidentCacheKey(
    ClientContext &context, const NativePlan &plan,
    const vector<unique_ptr<NativeVarcharDictionaryExecutionRequest>>
        &dictionary_requests,
    const GroupedTopNPipelineQualification &pipeline) {
    auto &bind_data = plan.scan->bind_data->Cast<TableScanBindData>();
    auto &table = bind_data.table;
    auto &storage = table.Cast<DuckTableEntry>().GetStorage();
    const auto catalog_version =
        table.ParentCatalog().GetCatalogVersion(context);
    string key = "catalog=" +
                 std::to_string(table.ParentCatalog().GetOid());
    key += ":version=" + std::to_string(catalog_version.GetIndex());
    key += ":table=" + std::to_string(table.oid);
    key += ":timestamp=" + std::to_string(table.timestamp.load());
    key += ":storage=" +
           std::to_string(reinterpret_cast<uintptr_t>(&storage));
    key += "|device=" + std::to_string(plan.aggregate_backend.Metadata()->DeviceIndex());
    key += "|module=" +
           std::to_string(plan.aggregate_backend.Metadata()->ModuleIdentity());
    key += "|library=" + plan.aggregate_backend.Metadata()->Path();
    key += "|kind=" + std::to_string(static_cast<int>(plan.kind));
    key += "|runtime_inputs=" + std::to_string(plan.runtime_input_count);
    for (idx_t index = 0; index < plan.scan->column_ids.size(); index++) {
        key += "|column=" +
               std::to_string(plan.scan->column_ids[index].GetPrimaryIndex());
        if (index < plan.scan->output_types.size()) {
            key += ":" + plan.scan->output_types[index].ToString();
        }
    }
    vector<int32_t> active_scalar_types(plan.scan->output_types.size(), -1);
    for (const auto &aggregate : plan.aggregates) {
        if (aggregate.backend_spec.input_index >= 0) {
            active_scalar_types[NumericCast<idx_t>(
                aggregate.backend_spec.input_index)] =
                aggregate.string_distinct
                    ? TQEX_BATCH_SCALAR_STRING
                    : aggregate.backend_spec.scalar_type;
        }
        if (aggregate.decimal_rhs_input_index >= 0) {
            active_scalar_types[NumericCast<idx_t>(
                aggregate.decimal_rhs_input_index)] =
                TQEX_BATCH_SCALAR_INT64;
        }
    }
    for (idx_t index = 0; index < plan.filter_input_indices.size(); index++) {
        active_scalar_types[plan.filter_input_indices[index]] =
            plan.filter_input_scalar_types[index];
    }
    for (idx_t index = 0; index < plan.expression_input_indices.size();
         index++) {
        active_scalar_types[plan.expression_input_indices[index]] =
            plan.expression_input_scalar_types[index];
    }
    for (const auto &filter : plan.string_filters) {
        active_scalar_types[filter.input_index] = TQEX_BATCH_SCALAR_STRING;
    }
    for (idx_t index = 0; index < active_scalar_types.size(); index++) {
        if (active_scalar_types[index] >= 0) {
            key += "|active=" + std::to_string(index) + ":" +
                   std::to_string(active_scalar_types[index]);
        }
    }
    for (const auto &transform : plan.string_transforms) {
        key += "|string_transform=" +
               std::to_string(transform.input_index) + ":" +
               std::to_string(transform.output_index) + ":" +
               std::to_string(transform.kind) + ":" +
               std::to_string(transform.output_scalar_type);
    }
    AppendResidentDictionaryDomains(key, dictionary_requests);
    // A projection may need raw columns that are not predicate inputs. Keep
    // those sources in the identity while allowing predicate constants to vary.
    if (plan.kind == NativePlanKind::FILTERED_SCAN) {
        for (auto source : plan.filtered_output_sources) {
            key += "|filtered_output=" + std::to_string(source);
        }
    }
    if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
        key += "|ordered_persistent=" +
               std::to_string(CanUseOrderedPersistentTopN(plan) ? 1 : 0);
        for (const auto &sort : plan.ordered_sort_keys) {
            key += "|ordered_source=" + std::to_string(sort.source_index) +
                   ":" + sort.type.ToString();
        }
        for (auto source : plan.ordered_output_sources) {
            key += "|ordered_output=" + std::to_string(source);
        }
    }
    if (pipeline.eligible) {
        key += pipeline.cache_suffix;
    }
    return key;
}

bool IsJoinedAggregateResidentCacheShape(const NativePlan &plan) {
    if (plan.kind !=
            NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE ||
        !plan.join || plan.join->strategy != NativeJoinStrategy::PERSISTENT ||
        !plan.join->build_scan || !plan.join->probe_scan ||
        !plan.aggregate_backend || plan.post_aggregate_ratios.size() > 1 ||
        plan.joined_decimal_aggregates.empty() ||
        (plan.post_aggregate_ratios.empty() &&
         plan.joined_decimal_aggregates.size() != 1) ||
        plan.join->build_payload_sources.empty() ||
        plan.join->probe_payload_sources.empty()) {
        return false;
    }
    for (auto build_source : plan.join->build_payload_sources) {
        if (build_source >= plan.join->build_scan->output_types.size()) {
            return false;
        }
    }
    for (auto probe_source : plan.join->probe_payload_sources) {
        if (probe_source >= plan.join->probe_scan->output_types.size()) {
            return false;
        }
    }
    return true;
}

bool CanUseJoinedAggregateResidentCache(ClientContext &context,
                                        const NativePlan &plan) {
    if (ScanFiltersPushed(plan) || !IsJoinedAggregateResidentCacheShape(plan) ||
        !context.transaction.IsAutoCommit()) {
        return false;
    }
    const NativeScanSpec *scans[] = {plan.join->build_scan.get(),
                                     plan.join->probe_scan.get()};
    for (auto scan : scans) {
        if (!scan || scan->function.name != "seq_scan" || !scan->bind_data) {
            return false;
        }
        auto &bind = scan->bind_data->Cast<TableScanBindData>();
        if (!bind.table.ParentCatalog().GetAttached().IsReadOnly()) {
            return false;
        }
    }
    return true;
}

void AppendJoinedAggregateScanCacheKey(string &key, const char *label,
                                       const NativeScanSpec &scan) {
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    key += "|" + string(label) + "_table=" +
           std::to_string(reinterpret_cast<uintptr_t>(&bind.table));
    for (idx_t index = 0; index < scan.column_ids.size(); ++index) {
        key += ":column=" +
               std::to_string(scan.column_ids[index].GetPrimaryIndex());
        if (index < scan.output_types.size()) {
            key += ":type=" + scan.output_types[index].ToString();
        }
    }
}

string JoinedAggregateResidentCacheKey(const NativePlan &plan) {
    string key = "persistent_joined_aggregate";
    key += "|device=" +
           std::to_string(plan.aggregate_backend.Metadata()->DeviceIndex());
    key += "|library=" + plan.aggregate_backend.Metadata()->Path();
    AppendJoinedAggregateScanCacheKey(key, "build", *plan.join->build_scan);
    AppendJoinedAggregateScanCacheKey(key, "probe", *plan.join->probe_scan);
    const vector<idx_t> *sources[] = {
        &plan.join->build_key_sources, &plan.join->build_payload_sources,
        &plan.join->probe_key_sources, &plan.join->probe_payload_sources};
    const char *source_labels[] = {"build_key", "build_payload",
                                   "probe_key", "probe_payload"};
    for (idx_t group = 0; group < 4; ++group) {
        for (auto source : *sources[group]) {
            key += "|" + string(source_labels[group]) + "=" +
                   std::to_string(source);
        }
    }
    key += "|filter_root=" + std::to_string(plan.filter_root_index);
    key += "|join_kind=" +
           std::to_string(static_cast<uint32_t>(plan.join->kind));
    key += "|join_strategy=" +
           std::to_string(static_cast<uint32_t>(plan.join->strategy));
    key += "|max_build_rows=" +
           std::to_string(plan.join->max_build_rows);
    for (auto scalar_type : plan.join->key_scalar_types) {
        key += "|key_scalar=" + std::to_string(scalar_type);
    }
    for (const auto &clause : plan.filter_clauses) {
        key += "|filter=" + std::to_string(clause.kind) + ":" +
               std::to_string(clause.column_index) + ":" +
               std::to_string(clause.compare_kind) + ":" +
               std::to_string(clause.scalar_type) + ":" +
               std::to_string(clause.left_index) + ":" +
               std::to_string(clause.right_index) + ":" +
               clause.scalar_value.ToString();
        for (const auto &value : clause.in_values) {
            key += ":in=" + value.ToString();
        }
    }
    for (const auto &predicate : plan.joined_string_bools) {
        key += "|joined_string=" +
               std::to_string(predicate.joined_input_index) + ":" +
               std::to_string(predicate.predicate.kind) + ":" +
               std::to_string(predicate.predicate.like_kind) + ":" +
               std::to_string(predicate.predicate.negate);
        for (auto byte : predicate.predicate.literal) {
            key += ":b" + std::to_string(byte);
        }
    }
    for (const auto &aggregate : plan.joined_decimal_aggregates) {
        key += "|joined_decimal=" +
               std::to_string(aggregate.lhs_input_index) + ":" +
               std::to_string(aggregate.rhs_input_index) + ":" +
               std::to_string(aggregate.lhs_multiplier) + ":" +
               std::to_string(aggregate.lhs_offset) + ":" +
               std::to_string(aggregate.rhs_multiplier) + ":" +
               std::to_string(aggregate.rhs_offset) + ":" +
               std::to_string(aggregate.predicate_bool_index) + ":" +
               std::to_string(aggregate.decimal_spec.lhs_scale) + ":" +
               std::to_string(aggregate.decimal_spec.rhs_scale) + ":" +
               std::to_string(aggregate.decimal_spec.product_width) + ":" +
               std::to_string(aggregate.decimal_spec.product_scale) + ":" +
               std::to_string(aggregate.decimal_spec.aggregate_width) + ":" +
               std::to_string(aggregate.decimal_spec.aggregate_scale);
    }
    for (const auto &instruction : plan.joined_expression_instructions) {
        key += "|joined_expr=" + std::to_string(instruction.opcode) + ":" +
               std::to_string(instruction.result_type) + ":" +
               std::to_string(instruction.input_index) + ":" +
               std::to_string(instruction.is_null) + ":" +
               std::to_string(instruction.int64_value) + ":" +
               std::to_string(instruction.double_value);
    }
    for (const auto &output : plan.joined_expression_outputs) {
        key += "|joined_expr_out=" +
               std::to_string(output.instruction_offset) + ":" +
               std::to_string(output.instruction_count) + ":" +
               std::to_string(output.result_type);
    }
    for (auto input : plan.joined_expression_value_inputs) {
        key += "|joined_expr_value=" + std::to_string(input);
    }
    for (auto input : plan.joined_expression_bool_inputs) {
        key += "|joined_expr_bool=" + std::to_string(input);
    }
    return key;
}

bool CanUseStageGraphResidentCache(ClientContext &context,
                                   const NativePlan &plan) {
    if (ScanFiltersPushed(plan) ||
        plan.kind != NativePlanKind::STAGE_GRAPH || !plan.stage_graph ||
        !plan.aggregate_backend ||
        !context.transaction.IsAutoCommit() ||
        plan.stage_scan_runtime_specs.empty()) {
        return false;
    }
    for (const auto &runtime : plan.stage_scan_runtime_specs) {
        if (!runtime.scan || runtime.scan->function.name != "seq_scan" ||
            !runtime.scan->bind_data) {
            return false;
        }
        auto &bind = runtime.scan->bind_data->Cast<TableScanBindData>();
        if (!bind.table.ParentCatalog().GetAttached().IsReadOnly()) {
            return false;
        }
    }
    return true;
}

string StageGraphResidentCacheKey(const NativePlan &plan) {
    string key = "nodes=" +
                 std::to_string(plan.stage_graph->Nodes().size());
    for (const auto &node : plan.stage_graph->Nodes()) {
        key += ":node=" + std::to_string(node.id) + ":" +
               std::to_string(static_cast<uint32_t>(node.kind));
        for (auto dependency : node.data_dependencies) {
            key += ":d=" + std::to_string(dependency);
        }
        for (auto state : node.state_dependencies) {
            key += ":s=" + std::to_string(state);
        }
    }
    key += "|device=" +
           std::to_string(plan.aggregate_backend.Metadata()->DeviceIndex());
    key += "|library=" + plan.aggregate_backend.Metadata()->Path();
    for (const auto &runtime : plan.stage_scan_runtime_specs) {
        auto &scan = *runtime.scan;
        auto &bind = scan.bind_data->Cast<TableScanBindData>();
        key += "|stage=" + std::to_string(runtime.stage_id);
        key += ":table=" + std::to_string(
            reinterpret_cast<uintptr_t>(&bind.table));
        key += ":outputs=" + std::to_string(runtime.output_slots.size());
        for (idx_t index = 0; index < runtime.output_sources.size(); ++index) {
            const auto source = runtime.output_sources[index];
            key += ":source=" + std::to_string(source);
            key += ":column=" + std::to_string(
                scan.column_ids[source].GetPrimaryIndex());
            key += ":type=" + scan.output_types[source].ToString();
            key += ":slot=" + std::to_string(runtime.output_slots[index]);
        }
    }
    return key;
}

bool TryMapBatchScalarType(const LogicalType &type, int32_t &scalar_type);

class TqexExecutionSourceState;
static bool CanPreferOwnedTextCount(const NativePlan &);
static bool CanDeferGroupedReductionState(const NativePlan &, const TqexExecutionSourceState &);

void ApplyPreparedScalarPrograms(const NativePlan &plan,
                                 TqexExecutionSourceState &state,
                                 tqex_batch_state *batch,
                                 vector<int32_t> &resident_slots,
                                 CachedResidentBatch *cached,
                                 bool publish_filter_graph,
                                 bool apply_row_expressions);

// The dense filtered replay input is on by default. It trades resident bytes
// for the whole-scan predicate pass and the full-input GPU scatter that every
// warm replay otherwise repeats, so a run opts out with
// TQEX_FILTERED_RESIDENT_INPUT=0 when it wants the ordinary warm path.
bool FilteredResidentInputRequested() {
    const auto *value = std::getenv("TQEX_FILTERED_RESIDENT_INPUT");
    if (!value || !*value) {
        return true;
    }
    if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 ||
        std::strcmp(value, "false") == 0) {
        return false;
    }
    return true;
}

bool PlanHasResidentPredicates(const NativePlan &plan) {
    return plan.filter_program || !plan.filter_clauses.empty() ||
        !plan.filter_input_indices.empty() || !plan.string_filters.empty() ||
        !plan.string_filter_programs.empty();
}

// Admission policy for that input. The surviving row set is materialized once
// and reused by every later replay, so it must be a pure function of the
// immutable snapshot plus this plan's literal table filters. Any query-local
// producer (row expressions, fused programs, string transforms, CASE or minute
// key producers) disqualifies the swap; NULL means admitted.
//
// ``allow_string_predicates`` splits the two families. The multi COUNT window
// admits the fixed CASE producer and string predicates because its dense
// builder gathers the same selection the ordinary warm path computes. Both
// families still reject query-local row expressions and transforms, whose
// full-input features cannot be reconstructed from a filtered copy.
const char *FilteredResidentInputRejection(
    const NativePlan &plan, bool allow_string_predicates, bool has_case_key,
    bool has_key_transforms, bool allow_case_key) {
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || plan.stage_graph) {
        return "NOT_GROUPED_AGGREGATE";
    }
    if (has_case_key && !allow_case_key) {
        return "CASE_KEY_PRODUCER";
    }
    if (has_key_transforms) {
        return "KEY_TRANSFORM_PRODUCER";
    }
    if (plan.fused_expression_program) {
        return "FUSED_EXPRESSION_PROGRAM";
    }
    if (!has_case_key &&
        (plan.expression_program || plan.joined_expression_program ||
         !plan.expression_instructions.empty() ||
         !plan.expression_outputs.empty() ||
         !plan.stage_expression_programs.empty())) {
        return "ROW_EXPRESSIONS";
    }
    if (!allow_string_predicates &&
        (!plan.string_filters.empty() || !plan.string_filter_programs.empty())) {
        return "STRING_PREDICATE";
    }
    if ((!has_case_key && plan.string_case_program) ||
        !plan.string_transforms.empty()) {
        return "STRING_TRANSFORM";
    }
    if ((!plan.filter_program || plan.filter_clauses.empty()) &&
        plan.string_filters.empty()) {
        return "NO_LITERAL_PREDICATE";
    }
    return nullptr;
}

class TqexExecutionSourceState : public GlobalSourceState {
public:
    TqexExecutionSourceState(ClientContext &context, const NativePlan &plan,
                             const shared_ptr<TqexClientContextState> &hook_state)
        : emitted(false), aggregate_backend(plan.aggregate_backend), aggregate_state(nullptr) {
        NativePhaseScope phase_scope("init");
        hook_state_ref = hook_state;
        ValidateGroupedAffineOutputRanges(context, plan);
        grouped_topn_pipeline_qualification =
            QualifyGroupedTopNPipeline(context, plan);
        numeric_pair_count_window_qualification =
            QualifyNumericPairCountWindow(context, plan);
        multi_key_count_once_qualification =
            QualifyMultiKeyCountOnce(context, plan);
        temporal_minute_count_qualification =
            QualifyTemporalMinuteCount(context, plan);
        if (plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED &&
            !grouped_topn_pipeline_qualification.eligible) {
            throw InvalidInputException(
                "required grouped Top-N CUDA Graph is unavailable: " +
                grouped_topn_pipeline_qualification.reason);
        }
        varchar_dictionary_ledger =
            hook_state_ref->GetOrCreateResidentCacheLedger();
        ResetStorageStats();
        hook_state->RecordNativeQueryExecution(plan.kind);
        hook_state->RecordCudaGraph(
            plan.cuda_graph_policy,
            plan.cuda_graph_policy != TqexFusionPolicy::OFF &&
                grouped_topn_pipeline_qualification.eligible,
            false, false, 0,
            grouped_topn_pipeline_qualification.reason);
        hook_state->RecordFusionDecision(
            plan.fusion_policy,
            static_cast<bool>(plan.fused_expression_program) ||
                plan.linear_filter_fusion_selected);
        filtered_scan_pruned_empty = FilteredScanCanPruneToEmpty(context, plan);
        fast_min_max_from_storage =
            TryGetUngroupedMinMaxStorageValues(
                context, plan, fast_min_max_values);
        if (!filtered_scan_pruned_empty && !fast_min_max_from_storage) {
            InitializeVarcharDictionaryRequests(context, plan);
        }
        const auto *plan_trace = std::getenv("TQEX_PLAN_TRACE");
        if (plan_trace && std::strcmp(plan_trace, "1") == 0) {
            idx_t stage_filters = 0;
            for (const auto &runtime : plan.stage_scan_runtime_specs) {
                if (runtime.scan && runtime.scan->table_filters) {
                    stage_filters += runtime.scan->table_filters->filters.size();
                }
            }
            idx_t join_filters = 0;
            if (plan.join) {
                if (plan.join->build_scan &&
                    plan.join->build_scan->table_filters) {
                    join_filters +=
                        plan.join->build_scan->table_filters->filters.size();
                }
                if (plan.join->probe_scan &&
                    plan.join->probe_scan->table_filters) {
                    join_filters +=
                        plan.join->probe_scan->table_filters->filters.size();
                }
            }
            std::fprintf(
                stderr,
                "TQEX_PLAN_TRACE kind=%d pushed_filters=%llu string_filters=%llu "
                "late_materialized=%d ordered_limit=%lld rows=%llu "
                "stage_scans=%llu stage_filters=%llu join_filters=%llu "
                "persistent_topn=%d ordered_outputs=%llu ordered_keys=%llu\n",
                static_cast<int>(plan.kind),
                static_cast<unsigned long long>(
                    plan.scan && plan.scan->table_filters
                        ? plan.scan->table_filters->filters.size()
                        : 0),
                static_cast<unsigned long long>(plan.string_filters.size()),
                int(plan.ordered_late_materialized),
                static_cast<long long>(plan.ordered_limit),
                static_cast<unsigned long long>(
                    plan.scan && plan.scan->bind_data &&
                            plan.scan->function.name == "seq_scan"
                        ? plan.scan->bind_data->Cast<TableScanBindData>()
                              .table.GetStorage()
                              .GetTotalRows()
                        : 0),
                static_cast<unsigned long long>(
                    plan.stage_scan_runtime_specs.size()),
                static_cast<unsigned long long>(stage_filters),
                static_cast<unsigned long long>(join_filters),
                int(plan.ordered_persistent_topn_eligible),
                static_cast<unsigned long long>(
                    plan.ordered_output_sources.size()),
                static_cast<unsigned long long>(
                    plan.ordered_sort_keys.size()));
        }
        Value execution_cache_setting;
        const bool allow_execution_cache = context.TryGetCurrentSetting("tqex_execution_cache", execution_cache_setting) &&
            !execution_cache_setting.IsNull() && execution_cache_setting.GetValue<bool>();
        const bool ungrouped_cache_eligible = allow_execution_cache &&
            !plan.aggregate_backend.full.valid() &&
            !filtered_scan_pruned_empty && !fast_min_max_from_storage &&
            CanUseUngroupedResidentCache(context, plan);
        const bool resident_dictionary_ready = allow_execution_cache &&
            !plan.aggregate_backend.full.valid() &&
            !filtered_scan_pruned_empty && !fast_min_max_from_storage &&
            CanUseResidentCacheForCurrentDictionaries(plan);
        if (ungrouped_cache_eligible && resident_dictionary_ready) {
            resident_cache_guard =
                unique_lock<mutex>(resident_ungrouped_cache_lock);
            const auto cache_key = UngroupedResidentCacheKey(
                context, plan, varchar_dictionary_requests,
                grouped_topn_pipeline_qualification);
            auto cache_owner = resident_ungrouped_cache
                                   ? resident_ungrouped_cache->owner.lock()
                                   : nullptr;
            const bool dictionary_ready =
                plan.varchar_dictionary_requests.empty() ||
                varchar_dictionary_hit_mode;
            const bool cache_matches =
                resident_ungrouped_cache &&
                resident_ungrouped_cache->complete && cache_owner &&
                cache_owner.get() == hook_state.get() &&
                resident_ungrouped_cache->key == cache_key &&
                dictionary_ready;
            if (cache_matches) {
                resident_cache_entry = resident_ungrouped_cache;
                resident_cache_hit = true;
                grouped_topn_pipeline_hit =
                    plan.cuda_graph_policy != TqexFusionPolicy::OFF &&
                    grouped_topn_pipeline_qualification.eligible &&
                    static_cast<bool>(
                        resident_cache_entry->grouped_topn_pipeline);
                hook_state_ref->RecordAggregateBatchCache(
                    true, resident_cache_entry->byte_size);
                if (grouped_topn_pipeline_hit) {
                    const auto &metrics = resident_cache_entry
                                              ->grouped_topn_pipeline_metrics;
                    hook_state_ref->RecordCudaGraph(
                        plan.cuda_graph_policy, true, metrics.captured != 0,
                        false,
                        NumericCast<idx_t>(metrics.graph_replay_count),
                        "READY");
                }
            } else {
                DestroyResidentUngroupedCache();
                resident_ungrouped_cache = new ResidentUngroupedCacheEntry(
                    cache_key, plan.aggregate_backend, hook_state,
                    PinnedVarcharDictionaries());
                resident_cache_entry = resident_ungrouped_cache;
                resident_cache_build = true;
            }
        }
        grouped_window_enabled = resident_cache_hit && resident_cache_entry &&
            resident_cache_entry->batches.size() == 1 &&
            resident_cache_entry->batches[0].dictionary_sidecars_retained &&
            resident_cache_entry->batches[0].row_count <= TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS &&
            TryGetGroupedWindowShape(plan, grouped_window_shape);
        // Prepare/capture and acquire the cache-owned lease before choosing to
        // omit the general grouped state. Failed admission leaves it available.
        grouped_distinct_window_enabled = !grouped_topn_pipeline_hit &&
            resident_cache_hit && resident_cache_entry && resident_cache_entry->complete &&
            resident_cache_entry->batches.size() == 1 &&
            TryPrepareGroupedDistinctWindow(plan, resident_cache_entry->batches[0],
                                            *varchar_dictionary_ledger);
        prepared_count_window_candidate = TryGetPreparedCountWindowShape(plan, prepared_count_window_shape);
        if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled &&
            prepared_count_window_candidate && resident_cache_hit && resident_cache_entry &&
            resident_cache_entry->complete && resident_cache_entry->batches.size() == 1) {
            auto &cached = resident_cache_entry->batches[0];
            if (plan.varchar_dictionary_requests.empty() || cached.dictionary_sidecars_retained) {
                shared_ptr<NativeStringDictionaryProgram> dictionary;
                if (prepared_count_window_shape.spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING) {
                    const auto *runtime = WarmVarcharDictionaryRequest(
                        NumericCast<idx_t>(prepared_count_window_shape.spec.key_slot));
                    if (runtime) dictionary = runtime->handle.Program();
                }
                string reason;
                prepared_count_window_enabled = TryPreparePreparedCountWindow(
                    plan, prepared_count_window_shape, cached.batch, cached.resident_slots, cached.row_count,
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), dictionary,
                    *varchar_dictionary_ledger, cached.prepared_count_window, reason);
            }
        }
        prepared_multi_count_input_candidate = TryGetPreparedMultiCountWindowShape(
            plan, prepared_multi_count_window_shape, false);
        prepared_multi_count_window_candidate = prepared_multi_count_input_candidate &&
            plan.cuda_graph_policy == TqexFusionPolicy::AUTO;
        const bool prepared_multi_filtered_input =
            PlanHasResidentPredicates(plan);
        string prepared_multi_admission_reason;
        if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled && !prepared_count_window_enabled &&
            !plan.grouped_filtered_topn &&
            prepared_multi_count_window_candidate && resident_cache_hit && resident_cache_entry &&
            resident_cache_entry->complete && resident_cache_entry->batches.size() == 1) {
            auto &cached = resident_cache_entry->batches[0];
            if (plan.varchar_dictionary_requests.empty() || cached.dictionary_sidecars_retained) {
                vector<ResidentVarcharDictionaryHandle> dictionaries(prepared_multi_count_window_shape.spec.window.key_count);
                for (idx_t key = 0; key < dictionaries.size(); ++key) {
                    const auto &spec = prepared_multi_count_window_shape.spec.window.keys[key];
                    if (spec.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                        const auto *runtime = WarmVarcharDictionaryRequest(NumericCast<idx_t>(spec.slot));
                        if (runtime) dictionaries[key] = runtime->handle;
                    }
                }
                prepared_multi_count_window_enabled = TryPreparePreparedMultiCountWindow(
                    plan, prepared_multi_count_window_shape, cached.batch, cached.resident_slots,
                    cached.raw_column_count, cached.row_count,
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), std::move(dictionaries),
                    *varchar_dictionary_ledger, cached.prepared_multi_count_window, prepared_multi_admission_reason,
                    &resident_cache_entry->pinned_dictionaries, &cached.string_case_category_cache);
            }
        }
        if (!prepared_multi_count_window_enabled &&
            prepared_multi_count_window_candidate &&
            (prepared_multi_filtered_input || plan.grouped_filtered_topn) &&
            resident_cache_hit && resident_cache_entry &&
            resident_cache_entry->complete &&
            resident_cache_entry->batches.size() == 1) {
            auto &cached = resident_cache_entry->batches[0];
            const auto signature = FilteredResidentInputSignature(plan, cached);
            prepared_multi_count_window_enabled = !signature.empty() &&
                cached.filtered_input_signature == signature && cached.filtered_input &&
                cached.filtered_input->prepared_multi_count_window;
        }
        // Optional dense replay input: without it every warm replay re-derives
        // the same literal predicate selection across the whole resident
        // morsel before a replay that only needs the surviving rows.
        // The rejection verdict used to be computed and dropped, which left a
        // failed materialization indistinguishable from an admission refusal.
        // Keep the first failing term of the conjunction so the trace names it.
        // The single COUNT window is admitted second and only when the multi
        // family did not claim this plan, so at most one family owns the dense
        // copy. Its string-predicate policy differs; see the rejection helper.
        const bool dense_count_family = prepared_count_window_enabled;
        const bool dense_multi_family = prepared_multi_count_window_enabled ||
            (prepared_multi_count_window_candidate &&
             (prepared_multi_filtered_input || plan.grouped_filtered_topn));
        const bool dense_family_enabled = dense_count_family || dense_multi_family;
        const char *dense_replay_rejection =
            dense_count_family
                ? FilteredResidentInputRejection(plan, true, false, false, false)
                : dense_multi_family
                      ? FilteredResidentInputRejection(
                            plan, false,
                            prepared_multi_count_window_shape.has_case_key,
                            prepared_multi_count_window_shape.has_key_transforms,
                            prepared_multi_count_window_shape.has_case_key)
                      : "PREPARED_WINDOW_NOT_ENABLED";
        const char *dense_replay_reason =
            !dense_family_enabled ? "PREPARED_WINDOW_NOT_ENABLED"
            : !FilteredResidentInputRequested() ? "DISABLED_BY_ENV"
            : dense_replay_rejection != nullptr    ? dense_replay_rejection
            : (!resident_cache_entry || resident_cache_entry->batches.size() != 1)
                ? "RESIDENT_BATCH_NOT_SINGLE"
                : "ADMITTED";
        filtered_resident_input_swap = dense_family_enabled &&
            !ScanFiltersPushed(plan) &&
            FilteredResidentInputRequested() &&
            dense_replay_rejection == nullptr &&
            resident_cache_entry && resident_cache_entry->batches.size() == 1;
        const auto *dense_admission_trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (dense_admission_trace && std::strcmp(dense_admission_trace, "1") == 0 &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
            // The dense input is keyed on this signature; an empty one is the
            // only refusal on the path that leaves no other trace behind, so
            // report it beside the names of the columns it needs to own.
            const auto dense_signature_bytes =
                resident_cache_entry && resident_cache_entry->batches.size() == 1
                    ? FilteredResidentInputSignature(
                          plan, resident_cache_entry->batches[0]).size()
                    : 0;
            string dense_filter_slots;
            if (resident_cache_entry && resident_cache_entry->batches.size() == 1) {
                const auto &resident_slots =
                    resident_cache_entry->batches[0].resident_slots;
                for (auto source : plan.filter_input_indices) {
                    const auto slot = source < resident_slots.size()
                                          ? resident_slots[source]
                                          : int32_t(-2);
                    dense_filter_slots +=
                        (dense_filter_slots.empty() ? "" : ",") +
                        std::to_string(source) + ":" + std::to_string(slot);
                }
            }
            std::fprintf(stderr,
                "TQEX_PREPARED_MULTI_TRACE phase=filtered-input-admission enabled=%d reason=%s "
                "prepared_multi=%d prepared_count=%d fused=%d expressions=%llu string_filters=%llu string_case=%d "
                "string_transforms=%llu filter_program=%d filter_clauses=%llu filtered_topn=%d stage_graph=%d "
                "signature_bytes=%llu filter_inputs=%llu filter_slots=%s\n",
                int(filtered_resident_input_swap), dense_replay_reason,
                int(prepared_multi_count_window_enabled),
                int(prepared_count_window_enabled),
                int(plan.fused_expression_program != nullptr),
                static_cast<unsigned long long>(plan.expression_instructions.size()),
                static_cast<unsigned long long>(plan.string_filters.size()),
                int(plan.string_case != nullptr),
                static_cast<unsigned long long>(plan.string_transforms.size()),
                int(plan.filter_program != nullptr),
                static_cast<unsigned long long>(plan.filter_clauses.size()),
                int(plan.grouped_filtered_topn),
                int(plan.stage_graph != nullptr),
                static_cast<unsigned long long>(dense_signature_bytes),
                static_cast<unsigned long long>(plan.filter_input_indices.size()),
                dense_filter_slots.empty() ? "-" : dense_filter_slots.c_str());
        }
        prepared_multi_distinct_input_candidate = TryGetPreparedMultiDistinctWindowShape(
            plan, prepared_multi_distinct_window_shape, false);
        prepared_multi_distinct_window_candidate = prepared_multi_distinct_input_candidate &&
            plan.cuda_graph_policy == TqexFusionPolicy::AUTO;
        string prepared_multi_distinct_reason = prepared_multi_distinct_window_candidate
            ? "WAITING_FOR_IMMUTABLE_RESIDENT_INPUT" :
            prepared_multi_distinct_input_candidate ? "GRAPH_POLICY_DISABLED" : "SHAPE_REJECTED";
        if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled &&
            !prepared_count_window_enabled && !prepared_multi_count_window_enabled &&
            prepared_multi_distinct_window_candidate && resident_cache_hit && resident_cache_entry &&
            resident_cache_entry->complete && resident_cache_entry->batches.size() == 1) {
            auto &cached = resident_cache_entry->batches[0];
            if (plan.varchar_dictionary_requests.empty() || cached.dictionary_sidecars_retained) {
                vector<ResidentVarcharDictionaryHandle> dictionaries(prepared_multi_distinct_window_shape.spec.window.key_count);
                for (idx_t key = 0; key < dictionaries.size(); ++key) {
                    const auto &spec = prepared_multi_distinct_window_shape.spec.window.keys[key];
                    if (spec.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                        const auto *runtime = WarmVarcharDictionaryRequest(NumericCast<idx_t>(spec.slot));
                        if (runtime) dictionaries[key] = runtime->handle;
                    }
                }
                prepared_multi_distinct_window_enabled = TryPreparePreparedMultiDistinctWindow(
                    plan, prepared_multi_distinct_window_shape, cached.batch, cached.resident_slots,
                    cached.raw_column_count, cached.row_count,
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), std::move(dictionaries),
                    *varchar_dictionary_ledger, cached.prepared_multi_distinct_window, prepared_multi_distinct_reason);
            } else {
                prepared_multi_distinct_reason = "CACHED_DICTIONARY_SIDECARS_NOT_RETAINED";
            }
        }
        const auto *multi_trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (multi_trace && std::strcmp(multi_trace, "1") == 0 && prepared_multi_distinct_input_candidate) {
            std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE family=distinct phase=admission candidate=%d enabled=%d "
                "resident=%d batches=%llu keys=%llu types=%llu sidecars=%d dictionary_requests=%llu reason=%s\n",
                int(prepared_multi_distinct_window_candidate), int(prepared_multi_distinct_window_enabled),
                int(resident_cache_hit), static_cast<unsigned long long>(resident_cache_entry ? resident_cache_entry->batches.size() : 0),
                static_cast<unsigned long long>(plan.grouped_keys.size()), static_cast<unsigned long long>(plan.types.size()),
                int(resident_cache_entry && resident_cache_entry->batches.size() == 1 &&
                    resident_cache_entry->batches[0].dictionary_sidecars_retained),
                static_cast<unsigned long long>(plan.varchar_dictionary_requests.size()),
                prepared_multi_distinct_reason.c_str());
        }
        if (multi_trace && std::strcmp(multi_trace, "1") == 0 &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
            try {
                const auto *cached = resident_cache_entry && resident_cache_entry->batches.size() == 1
                    ? &resident_cache_entry->batches[0] : nullptr;
                std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE phase=constructor candidate=%d enabled=%d cache_hit=%d "
                    "cache_build=%d complete=%d batches=%llu sidecars=%d rows=%lld raw_columns=%d requests=%llu "
                    "dict_hit=%d grouped_graph=%d distinct_window=%d single_window=%d keys=%llu aggregates=%llu "
                    "outputs=%llu expressions=%llu literals=%llu unordered=%d full_order=%d reason=%s cached_reason=%s\n",
                    int(prepared_multi_count_window_candidate), int(prepared_multi_count_window_enabled), int(resident_cache_hit),
                    int(resident_cache_build), int(resident_cache_entry && resident_cache_entry->complete),
                    static_cast<unsigned long long>(resident_cache_entry ? resident_cache_entry->batches.size() : 0),
                    int(cached && cached->dictionary_sidecars_retained), static_cast<long long>(cached ? cached->row_count : -1),
                    cached ? cached->raw_column_count : -1, static_cast<unsigned long long>(plan.varchar_dictionary_requests.size()),
                    int(varchar_dictionary_hit_mode), int(grouped_topn_pipeline_hit), int(grouped_distinct_window_enabled),
                    int(prepared_count_window_enabled), static_cast<unsigned long long>(plan.grouped_keys.size()),
                    static_cast<unsigned long long>(plan.grouped_aggregates.size()), static_cast<unsigned long long>(plan.types.size()),
                    static_cast<unsigned long long>(plan.expression_instructions.size()),
                    static_cast<unsigned long long>(plan.grouped_literal_outputs.size()), int(plan.grouped_unordered_limit),
                    int(plan.grouped_ordered_full), prepared_multi_admission_reason.c_str(),
                    cached && cached->prepared_multi_count_window ? cached->prepared_multi_count_window->reason.c_str() : "none");
                for (idx_t i = 0; i < plan.grouped_keys.size(); ++i) {
                    const auto &key = plan.grouped_keys[i];
                    const auto *runtime = WarmVarcharDictionaryRequest(key.dictionary_source_index);
                    std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE key=%llu source=%llu type=%s dictionary_kind=%d "
                        "dictionary_source=%llu slot=%d owner_valid=%d domain=%llu\n",
                        static_cast<unsigned long long>(i), static_cast<unsigned long long>(key.runtime_source_index),
                        key.logical_type.ToString().c_str(), int(key.dictionary_kind),
                        static_cast<unsigned long long>(key.dictionary_source_index),
                        cached && key.runtime_source_index < cached->resident_slots.size() ? cached->resident_slots[key.runtime_source_index] : -1,
                        int(runtime && runtime->handle.Valid()),
                        static_cast<unsigned long long>(runtime && runtime->handle.Valid() ? runtime->handle.DictionaryId() : 0));
                }
            } catch (...) { /* Optional diagnostics must not affect execution. */ }
        }
        prepared_avg_input_candidate = TryGetPreparedAvgWindowShape(plan, prepared_avg_window_shape);
        string prepared_avg_admission_reason;
        if (prepared_avg_input_candidate && plan.cuda_graph_policy == TqexFusionPolicy::AUTO &&
            !grouped_topn_pipeline_hit && !grouped_distinct_window_enabled && !prepared_count_window_enabled &&
            !prepared_multi_count_window_enabled && !prepared_multi_distinct_window_enabled &&
            resident_cache_hit && resident_cache_entry && resident_cache_entry->complete &&
            resident_cache_entry->batches.size() == 1 && varchar_dictionary_registry) {
            auto &cached = resident_cache_entry->batches[0];
            const auto *source = WarmVarcharDictionaryRequest(
                NumericCast<idx_t>(prepared_avg_window_shape.spec.value_slot));
            if (cached.dictionary_sidecars_retained && source) {
                prepared_avg_window_enabled = TryPreparePreparedAvgWindow(
                    plan, prepared_avg_window_shape, cached.batch, cached.resident_slots,
                    cached.raw_column_count, cached.row_count,
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), source->handle,
                    resident_cache_entry->pinned_dictionaries, *varchar_dictionary_registry,
                    *varchar_dictionary_ledger, cached.prepared_avg_window, prepared_avg_admission_reason);
            }
        }
        const auto *avg_trace = std::getenv("TQEX_PREPARED_AVG_TRACE");
        if (avg_trace && std::strcmp(avg_trace, "1") == 0 && plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
            try {
            string cache_reason;
            const auto grouped_cache = CanUseGroupedResidentCache(plan, &cache_reason);
            const auto snapshot_cache = allow_execution_cache && CanUseUngroupedResidentCache(context, plan);
            const auto dictionary_cache = CanUseResidentCacheForCurrentDictionaries(plan);
            const auto *cached = resident_cache_entry && resident_cache_entry->batches.size() == 1
                                     ? &resident_cache_entry->batches[0] : nullptr;
            std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE phase=constructor candidate=%d enabled=%d "
                "grouped_cache=%d cache_reason=%s snapshot_cache=%d dictionary_cache=%d dict_hit=%d "
                "cache_hit=%d cache_build=%d batches=%llu complete=%d sidecars=%d raw_columns=%d rows=%lld "
                "keys=%llu aggregates=%llu outputs=%llu filtered_topn=%d expressions=%llu transforms=%llu "
                "requests=%llu length_only=%d having_index=%llu avg_index=%llu min_activity=%lld "
                "key_source=%d value_source=%d length_output=%llu limit=%lld offset=%lld reason=%s\n",
                int(prepared_avg_input_candidate), int(prepared_avg_window_enabled), int(grouped_cache), cache_reason.c_str(),
                int(snapshot_cache), int(dictionary_cache), int(varchar_dictionary_hit_mode),
                int(resident_cache_hit), int(resident_cache_build),
                static_cast<unsigned long long>(resident_cache_entry ? resident_cache_entry->batches.size() : 0),
                int(resident_cache_entry && resident_cache_entry->complete), int(cached && cached->dictionary_sidecars_retained),
                cached ? cached->raw_column_count : -1, static_cast<long long>(cached ? cached->row_count : -1),
                static_cast<unsigned long long>(plan.grouped_keys.size()), static_cast<unsigned long long>(plan.grouped_aggregates.size()),
                static_cast<unsigned long long>(plan.types.size()), int(plan.grouped_filtered_topn),
                static_cast<unsigned long long>(plan.expression_instructions.size()), static_cast<unsigned long long>(plan.string_transforms.size()),
                static_cast<unsigned long long>(plan.varchar_dictionary_requests.size()), int(HasLengthOnlyCategoryTransforms(plan)),
                static_cast<unsigned long long>(plan.grouped_having_count_aggregate_index),
                static_cast<unsigned long long>(plan.grouped_order_avg_aggregate_index),
                static_cast<long long>(prepared_avg_window_shape.spec.min_activity_count),
                prepared_avg_window_shape.spec.key_slot, prepared_avg_window_shape.spec.value_slot,
                static_cast<unsigned long long>(prepared_avg_window_shape.length_output_source),
                static_cast<long long>(plan.grouped_limit), static_cast<long long>(plan.grouped_offset),
                prepared_avg_admission_reason.empty() ? "NOT_ATTEMPTED" : prepared_avg_admission_reason.c_str());
            if (plan.scan) for (idx_t i = 0; i < plan.scan->output_types.size(); ++i) {
                std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE scan_source=%llu type=%s slot=%d\n",
                    static_cast<unsigned long long>(i), plan.scan->output_types[i].ToString().c_str(),
                    cached && i < cached->resident_slots.size() ? cached->resident_slots[i] : -1);
            }
            for (idx_t i = 0; i < plan.grouped_aggregates.size(); ++i) {
                const auto &aggregate = plan.grouped_aggregates[i];
                std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE aggregate=%llu kind=%d input=%d runtime=%llu scalar=%d\n",
                    static_cast<unsigned long long>(i), aggregate.backend_spec.kind, aggregate.backend_spec.input_index,
                    static_cast<unsigned long long>(aggregate.runtime_input_index), aggregate.backend_spec.scalar_type);
            }
            for (const auto &transform : plan.string_transforms) {
                std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE transform=%d input=%llu output=%llu\n", transform.kind,
                    static_cast<unsigned long long>(transform.input_index), static_cast<unsigned long long>(transform.output_index));
            }
            for (const auto &request : plan.varchar_dictionary_requests) {
                const auto *runtime = WarmVarcharDictionaryRequest(request.output_source);
                std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE request_source=%llu category_only=%d raw=%d selected_decode=%d owner=%d\n",
                    static_cast<unsigned long long>(request.output_source), int(request.category_transform_only),
                    int(request.requires_raw_varchar), int(request.selected_decode_only), int(runtime && runtime->handle.Valid()));
            }
            } catch (...) { /* Optional host diagnostics must not affect execution. */ }
        }
        if (allow_execution_cache && CanUseJoinedAggregateResidentCache(context, plan)) {
            joined_cache_guard =
                unique_lock<mutex>(resident_joined_aggregate_cache_lock);
            const auto cache_key = JoinedAggregateResidentCacheKey(plan);
            auto cache_owner = resident_joined_aggregate_cache
                                   ? resident_joined_aggregate_cache->owner.lock()
                                   : nullptr;
            const bool cache_matches =
                resident_joined_aggregate_cache &&
                resident_joined_aggregate_cache->complete && cache_owner &&
                cache_owner.get() == hook_state.get() &&
                resident_joined_aggregate_cache->key == cache_key;
            if (cache_matches) {
                joined_cache_entry = resident_joined_aggregate_cache;
                joined_cache_hit = true;
                hook_state_ref->RecordJoinedResultCache(
                    true, joined_cache_entry->byte_size);
            } else {
                DestroyResidentJoinedAggregateCache();
                resident_joined_aggregate_cache =
                    new ResidentJoinedAggregateCacheEntry(
                        cache_key, plan.aggregate_backend, hook_state);
                joined_cache_entry = resident_joined_aggregate_cache;
                joined_cache_build = true;
            }
        }
        if (allow_execution_cache && CanUseStageGraphResidentCache(context, plan)) {
            stage_cache_guard =
                unique_lock<mutex>(resident_stage_graph_cache_lock);
            const auto cache_key = StageGraphResidentCacheKey(plan);
            auto cache_owner = resident_stage_graph_cache
                                   ? resident_stage_graph_cache->owner.lock()
                                   : nullptr;
            const bool cache_matches =
                resident_stage_graph_cache &&
                resident_stage_graph_cache->complete && cache_owner &&
                cache_owner.get() == hook_state.get() &&
                resident_stage_graph_cache->key == cache_key;
            if (cache_matches) {
                stage_cache_entry = resident_stage_graph_cache;
                stage_cache_hit = true;
                hook_state_ref->RecordStageScanCache(
                    true, stage_cache_entry->byte_size);
            } else {
                DestroyResidentStageGraphCache();
                resident_stage_graph_cache = new ResidentStageGraphCacheEntry(
                    cache_key, plan.aggregate_backend, hook_state);
                stage_cache_entry = resident_stage_graph_cache;
                stage_cache_build = true;
            }
        }
        if (!filtered_scan_pruned_empty && !fast_min_max_from_storage &&
            NeedsPrimaryScanInitialization(plan.kind, resident_cache_hit)) {
            auto &scan = *plan.scan;
            if (scan.function.init_global) {
                if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN &&
                    (CanUseOrderedPersistentTopN(plan) || CanUseLateFetchWindow(plan)) && ScanFiltersPushed(plan) &&
                    !resident_cache_hit && !resident_cache_build &&
                    (CanReadRawVarchar(plan) || CanPreferRawTimestampWindow(plan)) &&
                    !plan.ordered_sort_keys.empty() && !plan.ordered_sort_keys[0].null_order &&
                    (plan.ordered_sort_keys[0].type.id() == LogicalTypeId::TIMESTAMP ||
                     plan.ordered_sort_keys[0].type.id() == LogicalTypeId::INTEGER ||
                     plan.ordered_sort_keys[0].type.id() == LogicalTypeId::BIGINT) &&
                    OrderedWindowLimit(plan) <= 32 && plan.aggregate_backend.Metadata()->DeviceIndex() >= 0 &&
                    plan.aggregate_backend.Metadata()->HostWindowAPI()) {
                    const auto &key = plan.ordered_sort_keys[0];
                    window_storage_bound = make_shared_ptr<DynamicFilterData>();
                    window_scan_filters = scan.table_filters->Copy();
                    window_scan_filters->PushFilter(ColumnIndex(key.source_index),
                        make_uniq<OptionalFilter>(make_uniq<DynamicFilter>(window_storage_bound)));
                }
                TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids,
                                             scan.projection_ids, window_scan_filters ? window_scan_filters.get() : scan.table_filters.get());
                scan_global_state = scan.function.init_global(context, input);
            }
        }
        if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN) {
            D_ASSERT(plan.aggregate_backend);
            prepared_ungrouped_candidate = TryGetPreparedUngroupedAggregateShape(
                plan, prepared_ungrouped_shape, false);
            string prepared_ungrouped_reason = prepared_ungrouped_candidate ? "NO_COMPLETE_WARM_INPUT" : "SHAPE_REJECTED";
            if (prepared_ungrouped_candidate && resident_cache_hit && resident_cache_entry &&
                resident_cache_entry->complete && resident_cache_entry->batches.size() == 1) {
                auto &cached = resident_cache_entry->batches[0];
                prepared_ungrouped_enabled = TryPreparePreparedUngroupedAggregate(context, plan,
                    prepared_ungrouped_shape, cached.batch, cached.resident_slots, cached.raw_column_count,
                    cached.row_count, resident_cache_entry->batches.size(),
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), *varchar_dictionary_ledger,
                    cached.prepared_ungrouped_aggregate, prepared_ungrouped_reason);
            }
            const auto *scalar_trace = std::getenv("TQEX_PREPARED_UNGROUPED_TRACE");
            if (scalar_trace && std::strcmp(scalar_trace, "1") == 0) {
                std::fprintf(stderr, "TQEX_PREPARED_UNGROUPED_TRACE phase=constructor candidate=%d enabled=%d "
                    "cache_hit=%d batches=%llu complete=%d reason=%s\n", int(prepared_ungrouped_candidate),
                    int(prepared_ungrouped_enabled), int(resident_cache_hit),
                    static_cast<unsigned long long>(resident_cache_entry ? resident_cache_entry->batches.size() : 0),
                    int(resident_cache_entry && resident_cache_entry->complete), prepared_ungrouped_reason.c_str());
            }
            if (!prepared_ungrouped_enabled && !fast_min_max_from_storage) {
                if (plan.aggregate_backend.full.valid()) {
                    ungrouped_aggregate_deferred = true;
                } else {
                    InitializeUngroupedAggregateState(plan);
                }
            }
        } else if (plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
            D_ASSERT(plan.aggregate_backend);
            if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled && !prepared_count_window_enabled &&
                !prepared_multi_count_window_enabled && !prepared_multi_distinct_window_enabled && !prepared_avg_window_enabled) {
            const auto *warm_dictionary_count_request =
                plan.grouped_dictionary_count_once_eligible
                    ? WarmVarcharDictionaryRequest(
                          plan.grouped_group_key_input_index)
                    : nullptr;
            grouped_dictionary_count_once_enabled =
                warm_dictionary_count_request &&
                warm_dictionary_count_request->request.selected_decode_only &&
                !warm_dictionary_count_request->request.requires_raw_varchar;
            const auto *warm_dictionary_distinct_request =
                plan.grouped_dictionary_distinct_once_eligible
                    ? WarmVarcharDictionaryRequest(
                          plan.grouped_group_key_input_index)
                    : nullptr;
            grouped_dictionary_distinct_once_enabled =
                !grouped_dictionary_count_once_enabled &&
                warm_dictionary_distinct_request &&
                warm_dictionary_distinct_request->request
                    .selected_decode_only &&
                !warm_dictionary_distinct_request->request
                     .requires_raw_varchar;
            grouped_numeric_pair_count_window_enabled =
                resident_cache_hit &&
                numeric_pair_count_window_qualification.eligible;
            grouped_temporal_minute_count_enabled =
                resident_cache_hit &&
                temporal_minute_count_qualification.eligible;
            grouped_unique_count_enabled = CanUseGroupedUniqueCount(plan);
            grouped_distinct_once_enabled = CanUseGroupedDistinctOnce(plan);
            grouped_string_case_dictionary_enabled =
                CanUseStringCaseDictionary(plan);
            grouped_direct_dictionary_keys_enabled =
                CanUseDirectGroupedDictionaryKeys(plan);
            grouped_multi_key_count_once_enabled =
                multi_key_count_once_qualification.eligible &&
                (resident_cache_build || resident_cache_hit) &&
                !numeric_pair_count_window_qualification.eligible &&
                (!plan.string_case || grouped_string_case_dictionary_enabled) &&
                (grouped_direct_dictionary_keys_enabled ||
                 std::none_of(plan.grouped_keys.begin(), plan.grouped_keys.end(),
                    [](const NativeGroupedKeySpec &key) {
                        return key.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::DIRECT;
                    }));
            if (!grouped_window_enabled && !grouped_dictionary_count_once_enabled &&
                !grouped_dictionary_distinct_once_enabled &&
                !grouped_numeric_pair_count_window_enabled &&
                !grouped_multi_key_count_once_enabled &&
                !grouped_temporal_minute_count_enabled &&
                !grouped_unique_count_enabled &&
                !grouped_distinct_once_enabled) {
                generic_grouped_deferred = plan.aggregate_backend.full.valid() ||
                    CanDeferGroupedReductionState(plan, *this);
                if (!generic_grouped_deferred) InitializeGenericGroupedState(plan);
            }
            grouped_filter_program = plan.filter_program;
            grouped_string_filter_programs = plan.string_filter_programs;
            }
        } else if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
            D_ASSERT(plan.aggregate_backend);
            // Defer linear_aggregate_program initialization until fallback if the resident
            // compressed GPU linear-aggregate fast path is bypassed.
        } else if (plan.kind == NativePlanKind::FILTERED_SCAN) {
            D_ASSERT(plan.aggregate_backend);
            if (!filtered_scan_pruned_empty) {
                filtered_output_columns.resize(plan.types.size());
            }
        } else if (plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE ||
                   plan.kind == NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) {
            D_ASSERT(plan.aggregate_backend);
            D_ASSERT(plan.join);
            if (plan.kind ==
                NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) {
                if (plan.join->strategy != NativeJoinStrategy::PERSISTENT ||
                    plan.join->key_scalar_types.empty() ||
                    plan.join->initial_build_capacity < 0 ||
                    plan.join->max_build_rows <= 0 ||
                    plan.join->initial_build_capacity >
                        plan.join->max_build_rows) {
                    throw InternalException(
                        "persistent native join plan has invalid bounded state metadata");
                }
                if (!joined_cache_hit) {
                    joined_persistent_hash_program =
                        plan.aggregate_backend->CreatePersistentHashJoin(
                            plan.join->key_scalar_types,
                            TQEX_HASH_JOIN_KIND_INNER, true, false,
                            plan.join->initial_build_capacity,
                            plan.join->max_build_rows);
                }
                if (!plan.joined_expression_instructions.empty() &&
                    !plan.joined_expression_program) {
                    throw InternalException(
                        "persistent native join expression program was not prepared");
                }
            }
            joined_string_bool_programs.reserve(plan.joined_string_bools.size());
            for (auto &string_bool : plan.joined_string_bools) {
                tqex_string_predicate predicate {};
                predicate.kind = string_bool.predicate.kind;
                predicate.like_kind = string_bool.predicate.like_kind;
                predicate.negate = string_bool.predicate.negate;
                predicate.literal.bytes = string_bool.predicate.literal.data();
                predicate.literal.byte_length =
                    NumericCast<int64_t>(string_bool.predicate.literal.size());
                joined_string_bool_programs.push_back(
                    plan.aggregate_backend->CreateStringFilter(predicate));
            }
            joined_decimal_programs.reserve(plan.joined_decimal_aggregates.size());
            joined_decimal_results.resize(plan.joined_decimal_aggregates.size());
            for (auto &aggregate : plan.joined_decimal_aggregates) {
                tqex_decimal_affine_product_sum_spec affine_spec {};
                affine_spec.lhs_width = aggregate.decimal_spec.lhs_width;
                affine_spec.lhs_scale = aggregate.decimal_spec.lhs_scale;
                affine_spec.rhs_width = aggregate.decimal_spec.rhs_width;
                affine_spec.rhs_scale = aggregate.decimal_spec.rhs_scale;
                affine_spec.rhs_multiplier = aggregate.rhs_multiplier;
                affine_spec.rhs_offset = aggregate.rhs_offset;
                affine_spec.product_width = aggregate.decimal_spec.product_width;
                affine_spec.product_scale = aggregate.decimal_spec.product_scale;
                affine_spec.aggregate_width = aggregate.decimal_spec.aggregate_width;
                affine_spec.aggregate_scale = aggregate.decimal_spec.aggregate_scale;
                affine_spec.predicate_bool_slot = -1;
                joined_decimal_programs.push_back(
                    plan.aggregate_backend->CreateDecimalAffineProductSum(affine_spec));
            }
        }
    }

    static bool VarcharDictionaryHandleMatches(
        const NativePlan &plan, const ResidentVarcharDictionaryHandle &handle) {
        const auto domain = handle.Backend()->StringDictionaryDomainInfo(*handle.Program());
        return handle.Backend()->ModuleIdentity() == plan.aggregate_backend.Metadata()->ModuleIdentity() &&
               handle.Backend()->Path() == plan.aggregate_backend.Metadata()->Path() &&
               domain.id == handle.DictionaryId() &&
               domain.cardinality == handle.Cardinality() &&
               domain.semantics == handle.Semantics() &&
               domain.device_index == handle.DeviceIndex() &&
               domain.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
               domain.device_index == plan.aggregate_backend.Metadata()->DeviceIndex();
    }

    void InitializeVarcharDictionaryRequests(ClientContext &context,
                                              const NativePlan &plan) {
        varchar_dictionary_policy =
            GetResidentVarcharDictionaryPolicy(context);
        hook_state_ref->RecordResidentVarcharDictionaryPolicy(
            varchar_dictionary_policy);
        if (varchar_dictionary_policy ==
            ResidentVarcharDictionaryPolicy::OFF) {
            return;
        }
        if (plan.varchar_dictionary_requests.empty()) {
            return;
        }
        if (!plan.scan || !plan.scan->bind_data ||
            !plan.aggregate_backend) {
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT,
                    "native plan omits the direct scan/backend required by the dictionary cache");
            }
            return;
        }
        varchar_dictionary_registry =
            hook_state_ref->GetOrCreateResidentVarcharDictionaryRegistry();
        varchar_dictionary_ledger =
            hook_state_ref->GetOrCreateResidentCacheLedger();
        varchar_dictionary_registry->BeginQuery();

        auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
        bool all_hit = true;
        for (const auto &request : plan.varchar_dictionary_requests) {
            unique_ptr<NativeVarcharDictionaryExecutionRequest> runtime(
                new NativeVarcharDictionaryExecutionRequest(request));
            if (request.scan_kind !=
                    NativeVarcharDictionaryScanKind::PRIMARY_SCAN ||
                request.stage_id != NATIVE_STAGE_INVALID_ID ||
                request.output_source >= plan.scan->output_types.size() ||
                request.rowid_source >= plan.scan->output_types.size() ||
                request.output_source >= plan.scan->column_ids.size() ||
                request.rowid_source >= plan.scan->column_ids.size() ||
                plan.scan->output_types[request.output_source].id() !=
                    LogicalTypeId::VARCHAR ||
                plan.scan->output_types[request.rowid_source] !=
                    LogicalType::ROW_TYPE ||
                plan.scan->column_ids[request.output_source] !=
                    request.physical_column ||
                !plan.scan->column_ids[request.rowid_source]
                     .IsRowIdColumn()) {
                varchar_dictionary_registry->RecordAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT);
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT,
                        "dictionary request schema or physical ROWID provenance is invalid");
                }
                all_hit = false;
                varchar_dictionary_requests.push_back(std::move(runtime));
                continue;
            }
            auto key = TryMakeResidentVarcharDictionaryKey(
                context, bind.table, request.physical_column,
                plan.scan->output_types[request.output_source],
                request.bound_collation,
                plan.scan->function.name == "seq_scan",
                plan.aggregate_backend.Metadata()->DeviceIndex(),
                plan.aggregate_backend.Metadata()->ModuleIdentity(),
                plan.aggregate_backend.Metadata()->Path());
            if (!key.eligible) {
                const auto *dictionary_trace =
                    std::getenv("TQEX_VARCHAR_DICTIONARY_TRACE");
                if (dictionary_trace &&
                    std::strcmp(dictionary_trace, "1") == 0) {
                    std::fprintf(
                        stderr,
                        "TQEX_VARCHAR_DICTIONARY_TRACE phase=ineligible "
                        "source=%llu reason=%s detail=%s\n",
                        static_cast<unsigned long long>(
                            request.output_source),
                        ResidentVarcharDictionaryReasonName(key.reason),
                        key.detail.c_str());
                }
                varchar_dictionary_registry->RecordAdmissionUnavailable(
                    key.reason);
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        key.reason, key.detail);
                }
                all_hit = false;
                varchar_dictionary_requests.push_back(std::move(runtime));
                continue;
            }
            runtime->eligible = true;
            runtime->key = std::move(key.key);
            runtime->handle =
                varchar_dictionary_registry->Acquire(runtime->key, 0);
            if (!runtime->handle.Valid()) {
                all_hit = false;
            } else if (!VarcharDictionaryHandleMatches(plan, runtime->handle)) {
                varchar_dictionary_registry->RecordAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::BUILD_FAILED);
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUILD_FAILED,
                        "resident handle/domain validation failed before execution");
                }
                runtime->handle = ResidentVarcharDictionaryHandle();
                all_hit = false;
            }
            varchar_dictionary_requests.push_back(std::move(runtime));
        }
        varchar_dictionary_hit_mode =
            all_hit && !varchar_dictionary_requests.empty();
        prefer_owned_text_count = varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::AUTO &&
                                  (CanPreferOwnedTextCount(plan) || plan.aggregate_backend.full.valid());
        if (varchar_dictionary_hit_mode || prefer_owned_text_count) {
            return;
        }
        if (ScanFiltersPushed(plan)) {
            // A pushed filter narrows the rows seen by the scan. Reusing an
            // existing full-domain dictionary is still exact, but building a
            // new one here would publish a partial domain and corrupt later
            // queries, so stop after the cache lookup.
            //
            // This hit-only rule lets a filtered query reuse a VARCHAR
            // dictionary warmed by an earlier full scan without publishing a
            // partial domain. Without a hit it keeps the raw scan path.
            return;
        }

        InitializeVarcharDictionaryBuilders(plan);
    }

    void InitializeVarcharDictionaryBuilders(const NativePlan &plan) {
        auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
        const auto physical_rows = bind.table.GetStorage().GetTotalRows();
        if (physical_rows >
            NumericCast<idx_t>(NativeVarcharDictionaryMaxRows())) {
            varchar_dictionary_registry->RecordAdmissionUnavailable(
                ResidentVarcharDictionaryReason::BUDGET_REJECTED,
                NativeVarcharDictionaryReservationBytes());
            if (varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
                ThrowResidentVarcharDictionaryAdmissionUnavailable(
                    ResidentVarcharDictionaryReason::BUDGET_REJECTED,
                    "base table exceeds the 10M-row dictionary admission cap");
            }
            return;
        }
        for (auto &runtime : varchar_dictionary_requests) {
            if (!runtime->eligible || runtime->handle.Valid()) {
                continue;
            }
            runtime->build_lease = varchar_dictionary_registry->BeginBuild(
                runtime->key,
                NativeVarcharDictionaryReservationBytes(), 0);
            if (!runtime->build_lease.Valid()) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        runtime->build_lease.Reason(),
                        "per-column 512 MiB dictionary reservation was rejected");
                }
                continue;
            }
            if (!runtime->build_lease.IsOwner()) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    auto waited = runtime->build_lease.Wait();
                    const auto reason = runtime->build_lease.Reason();
                    if (!waited.Valid()) {
                        ThrowResidentVarcharDictionaryAdmissionUnavailable(
                            reason,
                            "single-flight dictionary build did not publish a handle");
                    }
                    if (!VarcharDictionaryHandleMatches(plan, waited)) {
                        varchar_dictionary_registry->RecordAdmissionUnavailable(
                            ResidentVarcharDictionaryReason::BUILD_FAILED);
                        ThrowResidentVarcharDictionaryAdmissionUnavailable(
                            ResidentVarcharDictionaryReason::BUILD_FAILED,
                            "single-flight dictionary handle/domain validation failed");
                    }
                    runtime->handle = std::move(waited);
                }
                continue;
            }
            try {
                runtime->builder =
                    plan.aggregate_backend->CreateStringDictionary(
                        NativeVarcharDictionaryMaxRows(),
                        NativeVarcharDictionaryMaxRows(),
                        NativeVarcharDictionaryMaxStringBytes(),
                        NumericCast<int64_t>(
                            runtime->build_lease.ReservedBytes()));
            } catch (const std::exception &exception) {
                HandleVarcharDictionaryBuildFailure(
                    *runtime, exception.what());
            } catch (...) {
                HandleVarcharDictionaryBuildFailure(
                    *runtime, "dictionary builder creation failed");
            }
        }
        bool all_ready = !varchar_dictionary_requests.empty();
        for (const auto &runtime : varchar_dictionary_requests) {
            all_ready = all_ready && runtime->eligible &&
                        runtime->handle.Valid();
        }
        varchar_dictionary_hit_mode = all_ready;
        const auto *dictionary_trace =
            std::getenv("TQEX_VARCHAR_DICTIONARY_TRACE");
        if (dictionary_trace && std::strcmp(dictionary_trace, "1") == 0) {
            std::fprintf(
                stderr,
                "TQEX_VARCHAR_DICTIONARY_TRACE phase=init rows=%llu "
                "requests=%llu hit=%d\n",
                static_cast<unsigned long long>(physical_rows),
                static_cast<unsigned long long>(
                    varchar_dictionary_requests.size()),
                int(varchar_dictionary_hit_mode));
            for (const auto &runtime : varchar_dictionary_requests) {
                std::fprintf(
                    stderr,
                    "TQEX_VARCHAR_DICTIONARY_TRACE request source=%llu "
                    "eligible=%d handle=%d builder=%d scanned=%lld "
                    "selected=%d raw=%d category=%d\n",
                    static_cast<unsigned long long>(runtime->request.output_source),
                    int(runtime->eligible), int(runtime->handle.Valid()),
                    int(runtime->builder != nullptr),
                    static_cast<long long>(runtime->scanned_rows),
                    int(runtime->request.selected_decode_only),
                    int(runtime->request.requires_raw_varchar),
                    int(runtime->request.category_transform_only));
            }
        }
    }

    bool CanOmitVarcharRaw(
        const NativePlan &plan,
        const NativeVarcharDictionaryRequest &request) const {
        if (!varchar_dictionary_hit_mode || request.requires_raw_varchar) {
            return false;
        }
        for (const auto &aggregate : plan.grouped_aggregates) {
            if (aggregate.string_min &&
                aggregate.runtime_input_index == request.output_source &&
                (!plan.aggregate_backend ||
                 !plan.aggregate_backend.Metadata()->SupportsGroupedStringMinDictionary())) {
                return false;
            }
        }
        if (request.category_case_only &&
            (!plan.aggregate_backend ||
             !plan.aggregate_backend
                  ->SupportsStringCaseDictionaryResult())) {
            return false;
        }
        if (request.grouped_dictionary_key &&
            !plan.grouped_dictionary_count_once_eligible &&
            !plan.grouped_dictionary_distinct_once_eligible &&
            (!plan.aggregate_backend ||
             !plan.aggregate_backend.Metadata()
                  ->SupportsCompositeDictionaryCodeExport())) {
            return false;
        }
        if (plan.ordered_persistent_topn_eligible &&
            request.selected_decode_only &&
            (!plan.aggregate_backend ||
             !plan.aggregate_backend
                  ->SupportsRowTopNDictionaryBinding())) {
            return false;
        }
        return true;
    }

    bool CanUseStringCaseDictionary(const NativePlan &plan) const {
        if (!plan.string_case || !plan.string_case_program ||
            !plan.aggregate_backend ||
            !plan.aggregate_backend
                 ->SupportsStringCaseDictionaryResult()) {
            return false;
        }
        const auto *runtime = WarmVarcharDictionaryRequest(
            plan.string_case->source_input_index);
        return runtime && runtime->request.category_case_only &&
               CanOmitVarcharRaw(plan, runtime->request);
    }

    bool CanUseDirectGroupedDictionaryKeys(const NativePlan &plan) const {
        if (!plan.aggregate_backend ||
            !plan.aggregate_backend.Metadata()
                 ->SupportsCompositeDictionaryCodeExport()) {
            return false;
        }
        bool found = false;
        for (const auto &key : plan.grouped_keys) {
            if (key.dictionary_kind !=
                NativeGroupedKeySpec::DictionaryKind::DIRECT) {
                continue;
            }
            found = true;
            const auto *runtime = WarmVarcharDictionaryRequest(
                key.dictionary_source_index);
            if (!runtime || !runtime->request.grouped_dictionary_key ||
                !CanOmitVarcharRaw(plan, runtime->request)) {
                return false;
            }
        }
        return found;
    }

    bool DictionaryCodedGroupKeysAvailable(const NativePlan &plan) const {
        if (!varchar_dictionary_hit_mode || !plan.requires_group_key_encoding) {
            return false;
        }
        bool found = false;
        for (const auto &key : plan.grouped_keys) {
            if (key.logical_type.id() != LogicalTypeId::VARCHAR) {
                continue;
            }
            found = true;
            if (key.dictionary_kind !=
                    NativeGroupedKeySpec::DictionaryKind::DIRECT ||
                !WarmVarcharDictionaryRequest(key.dictionary_source_index)) {
                return false;
            }
        }
        if (plan.grouped_keys.empty() &&
            plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
            found = true;
            if (!WarmVarcharDictionaryRequest(
                    plan.grouped_group_key_input_index)) {
                return false;
            }
        }
        return found;
    }

    bool CanUseResidentCacheForCurrentDictionaries(
        const NativePlan &plan) const {
        if (ScanFiltersPushed(plan)) {
            return false;
        }
        if (CanUseOrderedPersistentResidentCache(plan)) {
            if (!varchar_dictionary_hit_mode ||
                varchar_dictionary_requests.size() !=
                    plan.varchar_dictionary_requests.size()) {
                return false;
            }
            for (const auto &runtime : varchar_dictionary_requests) {
                if (!runtime || !runtime->eligible || !runtime->handle.Valid() ||
                    !runtime->request.selected_decode_only ||
                    runtime->request.requires_raw_varchar ||
                    runtime->handle.Semantics() !=
                        TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
                    runtime->handle.DeviceIndex() !=
                        plan.aggregate_backend.Metadata()->DeviceIndex() ||
                    !CanOmitVarcharRaw(plan, runtime->request)) {
                    return false;
                }
            }
            return true;
        }
        if (CanReplayGroupedStringMin(plan)) {
            if (!varchar_dictionary_hit_mode || varchar_dictionary_requests.empty()) {
                return false;
            }
            for (const auto &runtime : varchar_dictionary_requests) {
                if (!runtime || !runtime->eligible || !runtime->handle.Valid() ||
                    runtime->handle.Semantics() !=
                        TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
                    runtime->handle.DeviceIndex() != plan.aggregate_backend.Metadata()->DeviceIndex()) {
                    return false;
                }
            }
            return true;
        }
        if (plan.grouped_dictionary_count_once_eligible ||
            plan.grouped_dictionary_distinct_once_eligible) {
            if (!plan.aggregate_backend ||
                plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
                !varchar_dictionary_hit_mode ||
                varchar_dictionary_requests.size() != 1) {
                return false;
            }
            const auto &runtime = varchar_dictionary_requests[0];
            return runtime && runtime->eligible &&
                   runtime->handle.Valid() &&
                   runtime->request.selected_decode_only &&
                   !runtime->request.requires_raw_varchar &&
                   runtime->handle.Semantics() ==
                       TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
                   runtime->handle.DeviceIndex() ==
                       plan.aggregate_backend.Metadata()->DeviceIndex();
        }
        if (HasLengthOnlyCategoryTransforms(plan)) {
            if (!plan.aggregate_backend ||
                plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
                !varchar_dictionary_hit_mode ||
                varchar_dictionary_requests.empty()) {
                return false;
            }
            for (const auto &transform : plan.string_transforms) {
                const auto covered = std::find_if(
                    varchar_dictionary_requests.begin(),
                    varchar_dictionary_requests.end(),
                    [&](const unique_ptr<
                        NativeVarcharDictionaryExecutionRequest> &runtime) {
                        return runtime && runtime->eligible &&
                               runtime->handle.Valid() &&
                               runtime->request.output_source ==
                                   transform.input_index &&
                               runtime->request.category_transform_only &&
                               !runtime->request.requires_raw_varchar &&
                               runtime->handle.Semantics() ==
                                   TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
                               runtime->handle.DeviceIndex() ==
                                   plan.aggregate_backend.Metadata()->DeviceIndex();
                    });
                if (covered == varchar_dictionary_requests.end()) {
                    return false;
                }
            }
        }
        if (plan.string_filters.empty()) {
            return true;
        }
        if (!plan.aggregate_backend ||
            plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
            !varchar_dictionary_hit_mode ||
            varchar_dictionary_requests.empty() ||
            varchar_dictionary_requests.size() !=
                plan.varchar_dictionary_requests.size()) {
            return false;
        }
        for (const auto &runtime : varchar_dictionary_requests) {
            if (!runtime || !runtime->eligible || !runtime->handle.Valid() ||
                runtime->request.requires_raw_varchar ||
                runtime->handle.Semantics() !=
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
                runtime->handle.DeviceIndex() !=
                    plan.aggregate_backend.Metadata()->DeviceIndex()) {
                return false;
            }
            const auto covered = std::find_if(
                plan.string_filters.begin(), plan.string_filters.end(),
                [&](const NativeStringFilterSpec &filter) {
                    return filter.input_index ==
                           runtime->request.output_source;
                });
            if (covered == plan.string_filters.end()) {
                return false;
            }
        }
        for (const auto &filter : plan.string_filters) {
            const auto covered = std::find_if(
                varchar_dictionary_requests.begin(),
                varchar_dictionary_requests.end(),
                [&](const unique_ptr<
                    NativeVarcharDictionaryExecutionRequest> &runtime) {
                    return runtime && runtime->handle.Valid() &&
                           runtime->request.output_source ==
                               filter.input_index &&
                           !runtime->request.requires_raw_varchar;
                });
            if (covered == varchar_dictionary_requests.end()) {
                return false;
            }
        }
        return true;
    }

    vector<ResidentVarcharDictionaryHandle>
    PinnedVarcharDictionaries() const {
        vector<ResidentVarcharDictionaryHandle> result;
        result.reserve(varchar_dictionary_requests.size());
        for (const auto &runtime : varchar_dictionary_requests) {
            if (runtime && runtime->handle.Valid()) {
                result.push_back(runtime->handle);
            }
        }
        return result;
    }

    bool CanAdoptResidentBatch(
        bool cache_backed_dictionary_sidecars = false) const {
        return !varchar_dictionary_hit_mode ||
               cache_backed_dictionary_sidecars;
    }

    void UpdateUngroupedAggregates(
        const NativePlan &plan, const tqex_batch_state *batch,
        const vector<int32_t> &resident_slots,
        const vector<int64_t> *exact_string_distinct_cardinality = nullptr) {
        vector<tqex_aggregate_batch_input> inputs;
        unordered_set<int32_t> incompatible_inputs;
        for (const auto &aggregate : plan.aggregates) {
            const auto input_index = aggregate.backend_spec.input_index;
            const auto data_slot =
                input_index < 0
                    ? -1
                    : resident_slots[NumericCast<idx_t>(input_index)];
            const auto existing = std::find_if(
                inputs.begin(), inputs.end(),
                [&](const tqex_aggregate_batch_input &input) {
                    return input.input_index == input_index;
                });
            if (existing == inputs.end()) {
                inputs.push_back({input_index, data_slot});
            } else if (existing->data_slot != data_slot) {
                throw InternalException(
                    "native aggregate input maps to inconsistent resident slots");
            }
            const auto kind = aggregate.backend_spec.kind;
            const auto additive =
                kind == TQEX_AGGREGATE_KIND_COUNT_STAR ||
                kind == TQEX_AGGREGATE_KIND_COUNT_VALUE ||
                kind == TQEX_AGGREGATE_KIND_SUM ||
                kind == TQEX_AGGREGATE_KIND_AVG;
            if (!additive || aggregate.string_distinct ||
                aggregate.decimal_product_sum) {
                incompatible_inputs.insert(input_index);
            }
        }

        vector<tqex_aggregate_batch_input> compatible;
        vector<tqex_aggregate_batch_input> legacy;
        for (const auto &input : inputs) {
            if (incompatible_inputs.find(input.input_index) ==
                incompatible_inputs.end()) {
                compatible.push_back(input);
            } else {
                legacy.push_back(input);
            }
        }
        if (plan.aggregate_backend.Metadata()->DeviceIndex() >= 0 &&
            compatible.size() >= 2) {
            plan.aggregate_backend->UpdateManyFromBatch(
                aggregate_state, batch, compatible);
        } else {
            legacy.insert(legacy.end(), compatible.begin(),
                          compatible.end());
        }

        unordered_set<int32_t> updated_legacy_inputs;
        for (idx_t aggregate_index = 0;
             aggregate_index < plan.aggregates.size(); aggregate_index++) {
            const auto &aggregate = plan.aggregates[aggregate_index];
            const auto input_index = aggregate.backend_spec.input_index;
            if (incompatible_inputs.find(input_index) ==
                incompatible_inputs.end()) {
                continue;
            }
            if (aggregate.decimal_product_sum) {
                const auto lhs = NumericCast<idx_t>(input_index);
                const auto rhs = NumericCast<idx_t>(
                    aggregate.decimal_rhs_input_index);
                plan.aggregate_backend->UpdateDecimalProductSumFromBatch(
                    *decimal_product_sum_programs[aggregate_index], batch,
                    resident_slots[lhs], resident_slots[rhs]);
                continue;
            }
            if (aggregate.string_distinct) {
                if (exact_string_distinct_cardinality &&
                    aggregate_index <
                        exact_string_distinct_cardinality->size() &&
                    (*exact_string_distinct_cardinality)[aggregate_index] >=
                        0) {
                    continue;
                }
                const auto source = NumericCast<idx_t>(input_index);
                plan.aggregate_backend->UpdateStringDistinct(
                    *string_distinct_programs[aggregate_index], batch,
                    resident_slots[source]);
                continue;
            }
            if (updated_legacy_inputs.insert(input_index).second) {
                plan.aggregate_backend->UpdateFromBatch(
                    aggregate_state, input_index, batch,
                    input_index < 0
                        ? -1
                        : resident_slots[NumericCast<idx_t>(input_index)]);
            }
        }
        for (const auto &input : legacy) {
            if (incompatible_inputs.find(input.input_index) !=
                incompatible_inputs.end()) {
                continue;
            }
            plan.aggregate_backend->UpdateFromBatch(
                aggregate_state, input.input_index, batch, input.data_slot);
        }
    }

    const NativeVarcharDictionaryExecutionRequest *
    WarmVarcharDictionaryRequest(idx_t output_source) const {
        if (!varchar_dictionary_hit_mode) {
            return nullptr;
        }
        for (const auto &runtime : varchar_dictionary_requests) {
            if (runtime && runtime->handle.Valid() &&
                runtime->request.scan_kind ==
                    NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                runtime->request.output_source == output_source) {
                return runtime.get();
            }
        }
        return nullptr;
    }

    vector<ResidentQueryLiveReservation> PrepareVarcharDictionaryBatch(
        const NativePlan &plan, tqex_batch_state *batch,
        vector<int32_t> &resident_slots, int64_t row_count,
        const vector<int64_t> &request_string_bytes,
        idx_t current_unreserved_query_live_bytes,
        bool *all_full_range_cache_backed = nullptr) {
        vector<ResidentQueryLiveReservation> reservations;
        if (all_full_range_cache_backed) {
            *all_full_range_cache_backed =
                varchar_dictionary_hit_mode &&
                !varchar_dictionary_requests.empty();
        }
        if (varchar_dictionary_requests.empty()) {
            return reservations;
        }
        if (request_string_bytes.size() !=
            varchar_dictionary_requests.size()) {
            throw InternalException(
                "resident VARCHAR dictionary string-byte metadata arity differs");
        }
        if (!varchar_dictionary_hit_mode) {
            if (all_full_range_cache_backed) {
                *all_full_range_cache_backed = false;
            }
            for (idx_t index = 0;
                 index < varchar_dictionary_requests.size(); ++index) {
                auto &runtime = *varchar_dictionary_requests[index];
                if (!runtime.builder) {
                    continue;
                }
                const auto rowid_slot =
                    resident_slots[runtime.request.rowid_source];
                const auto string_slot =
                    resident_slots[runtime.request.output_source];
                if (rowid_slot < 0 || string_slot < 0) {
                    if (varchar_dictionary_policy ==
                        ResidentVarcharDictionaryPolicy::REQUIRED) {
                        ThrowResidentVarcharDictionaryAdmissionUnavailable(
                            ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT,
                            "dictionary build slots are unavailable");
                    }
                    throw InternalException(
                        "resident VARCHAR dictionary build slot is unavailable");
                }
                if (!varchar_dictionary_ledger->CanAdmitQueryLive(
                        current_unreserved_query_live_bytes)) {
                    runtime.build_lease.Abort(
                        ResidentVarcharDictionaryReason::BUDGET_REJECTED);
                    runtime.builder.reset();
                    if (varchar_dictionary_policy ==
                        ResidentVarcharDictionaryPolicy::REQUIRED) {
                        ThrowResidentVarcharDictionaryAdmissionUnavailable(
                            ResidentVarcharDictionaryReason::BUDGET_REJECTED,
                            "active raw morsel violates the shared 6 GiB live ledger");
                    }
                    continue;
                }
                try {
                    plan.aggregate_backend->UpdateStringDictionaryFromBatch(
                        *runtime.builder, batch, rowid_slot, string_slot);
                } catch (const std::exception &exception) {
                    HandleVarcharDictionaryBuildFailure(
                        runtime, exception.what());
                    continue;
                } catch (...) {
                    HandleVarcharDictionaryBuildFailure(
                        runtime, "dictionary update failed");
                    continue;
                }
                if (row_count >
                    std::numeric_limits<int64_t>::max() -
                        runtime.scanned_rows) {
                    throw OutOfRangeException(
                        "resident VARCHAR dictionary scanned-row count overflow");
                }
                runtime.scanned_rows += row_count;
            }
            return reservations;
        }

        for (idx_t index = 0;
             index < varchar_dictionary_requests.size(); ++index) {
            auto &runtime = *varchar_dictionary_requests[index];
            const auto rowid_slot = resident_slots[runtime.request.rowid_source];
            const auto code_only = CanOmitVarcharRaw(plan, runtime.request);
            const auto string_slot =
                code_only
                    ? -1
                    : resident_slots[runtime.request.output_source];
            if (!runtime.handle.Valid() || rowid_slot < 0 ||
                (!code_only && string_slot < 0)) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT,
                        "dictionary hit schema is invalid before batch consumption");
                }
                throw ExecutorException(
                    "resident VARCHAR dictionary hit schema validation failed before batch consumption");
            }
            const auto required = plan.aggregate_backend
                                      ->EstimateStringDictionaryLivePayload(
                                          *runtime.handle.Program(),
                                          TQEX_STRING_DICTIONARY_WORKSPACE_ATTACH,
                                          row_count,
                                          request_string_bytes[index]);
            if (required <= 0) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUILD_FAILED,
                        "attach preflight returned an invalid payload");
                }
                throw ExecutorException(
                    "resident VARCHAR dictionary attach preflight returned an invalid payload");
            }
            const auto metrics = runtime.handle.Backend()
                                     ->StringDictionaryMetrics(
                                         *runtime.handle.Program());
            if (metrics.current_live_payload_bytes <= 0 ||
                required < metrics.current_live_payload_bytes) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUILD_FAILED,
                        "attach estimate is below the ledger-owned dictionary payload");
                }
                throw ExecutorException(
                    "resident VARCHAR dictionary attach estimate is below its ledger-owned payload");
            }
            const auto workspace_and_codes =
                required - metrics.current_live_payload_bytes;
            if (workspace_and_codes <= 0) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUILD_FAILED,
                        "attach requires no materialized payload");
                }
                throw ExecutorException(
                    "resident VARCHAR dictionary attach requires no materialized payload");
            }
            auto reservation =
                varchar_dictionary_ledger->TryReserveQueryLive(
                    NumericCast<idx_t>(workspace_and_codes),
                    current_unreserved_query_live_bytes);
            if (!reservation.Valid()) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUDGET_REJECTED,
                        "dictionary attach violates the shared 6 GiB live ledger");
                }
                throw OutOfMemoryException(
                    "resident VARCHAR dictionary attach violates the shared 6 GiB live ledger");
            }
            const auto attached = plan.aggregate_backend
                                      ->AttachStringDictionaryToBatch(
                                          *runtime.handle.Program(), batch,
                                          rowid_slot, string_slot, required);
            if (all_full_range_cache_backed &&
                (metrics.row_count != row_count ||
                 attached.materialized_payload_bytes != 0 ||
                 !attached.cache_backed_views)) {
                *all_full_range_cache_backed = false;
            }
            if (attached.string_slot < 0 ||
                runtime.request.output_source >= resident_slots.size()) {
                throw ExecutorException(
                    "resident VARCHAR dictionary attach returned an invalid string slot");
            }
            resident_slots[runtime.request.output_source] =
                attached.string_slot;
            if (attached.materialized_payload_bytes < 0 ||
                NumericCast<idx_t>(attached.materialized_payload_bytes) >
                    reservation.Bytes()) {
                if (varchar_dictionary_policy ==
                    ResidentVarcharDictionaryPolicy::REQUIRED) {
                    ThrowResidentVarcharDictionaryAdmissionUnavailable(
                        ResidentVarcharDictionaryReason::BUILD_FAILED,
                        "attach payload differs from its query-live reservation");
                }
                throw ExecutorException(
                    "resident VARCHAR dictionary attach payload differs from its ledger reservation");
            }
            if (attached.materialized_payload_bytes == 0) {
                reservation.Reset();
            } else {
                if (!reservation.Shrink(NumericCast<idx_t>(
                        attached.materialized_payload_bytes))) {
                    if (varchar_dictionary_policy ==
                        ResidentVarcharDictionaryPolicy::REQUIRED) {
                        ThrowResidentVarcharDictionaryAdmissionUnavailable(
                            ResidentVarcharDictionaryReason::BUILD_FAILED,
                            "attach payload differs from its query-live reservation");
                    }
                    throw ExecutorException(
                        "resident VARCHAR dictionary attach payload differs from its ledger reservation");
                }
                reservations.push_back(std::move(reservation));
            }
        }
        return reservations;
    }

    void CompleteVarcharDictionaryBuilds(const NativePlan &plan) {
        if (varchar_dictionary_hit_mode) {
            return;
        }
        for (auto &runtime : varchar_dictionary_requests) {
            if (!runtime->builder || !runtime->build_lease.Valid() ||
                !runtime->build_lease.IsOwner()) {
                continue;
            }
            try {
                plan.aggregate_backend->FinalizeStringDictionary(
                    *runtime->builder, runtime->scanned_rows);
                const auto domain =
                    plan.aggregate_backend->StringDictionaryDomainInfo(
                        *runtime->builder);
                const auto metrics =
                    plan.aggregate_backend->StringDictionaryMetrics(
                        *runtime->builder);
                if (domain.id == 0 || domain.cardinality < 0 ||
                    domain.semantics !=
                        TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
                    domain.device_index !=
                        plan.aggregate_backend.Metadata()->DeviceIndex() ||
                    metrics.row_count != runtime->scanned_rows ||
                    metrics.current_live_payload_bytes <= 0 ||
                    NumericCast<idx_t>(
                        metrics.current_live_payload_bytes) >
                        NativeVarcharDictionaryResidentCapBytes()) {
                    throw ExecutorException(
                        "resident VARCHAR dictionary final publication metadata is invalid");
                }
                ResidentVarcharDictionaryPublication publication;
                publication.backend = plan.aggregate_backend;
                publication.program = runtime->builder;
                publication.dictionary_id = domain.id;
                publication.cardinality = domain.cardinality;
                publication.semantics = domain.semantics;
                publication.device_index = domain.device_index;
                publication.resident_bytes = NumericCast<idx_t>(
                    metrics.current_live_payload_bytes);
                if (!runtime->build_lease.Publish(std::move(publication))) {
                    throw ExecutorException(
                        "resident VARCHAR dictionary atomic publication failed");
                }
                const auto *dictionary_trace =
                    std::getenv("TQEX_VARCHAR_DICTIONARY_TRACE");
                if (dictionary_trace &&
                    std::strcmp(dictionary_trace, "1") == 0) {
                    std::fprintf(
                        stderr,
                        "TQEX_VARCHAR_DICTIONARY_TRACE phase=build source=%llu "
                        "scanned=%lld cardinality=%lld bytes=%lld\n",
                        static_cast<unsigned long long>(
                            runtime->request.output_source),
                        static_cast<long long>(runtime->scanned_rows),
                        static_cast<long long>(domain.cardinality),
                        static_cast<long long>(
                            metrics.current_live_payload_bytes));
                }
            } catch (const std::exception &exception) {
                HandleVarcharDictionaryBuildFailure(
                    *runtime, exception.what());
                continue;
            } catch (...) {
                HandleVarcharDictionaryBuildFailure(
                    *runtime,
                    "dictionary finalization or publication failed");
                continue;
            }
            runtime->builder.reset();
        }
    }

    void HandleVarcharDictionaryBuildFailure(
        NativeVarcharDictionaryExecutionRequest &runtime,
        const string &detail) {
        const auto expected_budget =
            IsExpectedVarcharDictionaryBudgetRejection(detail);
        const auto reason =
            expected_budget
                ? ResidentVarcharDictionaryReason::BUDGET_REJECTED
                : ResidentVarcharDictionaryReason::BUILD_FAILED;
        runtime.build_lease.Abort(reason);
        runtime.builder.reset();
        const auto *dictionary_trace =
            std::getenv("TQEX_VARCHAR_DICTIONARY_TRACE");
        if (dictionary_trace && std::strcmp(dictionary_trace, "1") == 0) {
            std::fprintf(
                stderr,
                "TQEX_VARCHAR_DICTIONARY_TRACE phase=failure source=%llu "
                "scanned=%lld reason=%s detail=%s\n",
                static_cast<unsigned long long>(runtime.request.output_source),
                static_cast<long long>(runtime.scanned_rows),
                ResidentVarcharDictionaryReasonName(reason), detail.c_str());
        }
        if (!expected_budget ||
            varchar_dictionary_policy ==
                ResidentVarcharDictionaryPolicy::REQUIRED) {
            ThrowResidentVarcharDictionaryAdmissionUnavailable(
                reason, detail);
        }
    }

    void EnsureDeferredProgramsPrepared(const NativePlan &plan) {
        if (!plan.expression_instructions.empty() && !plan.expression_program) {
            plan.expression_program = plan.aggregate_backend->CreateExpression(
                plan.expression_instructions, plan.expression_outputs);
        }
        if (plan.string_filter_programs.size() < plan.string_filters.size()) {
            plan.string_filter_programs.clear();
            for (const auto &string_filter : plan.string_filters) {
                tqex_string_predicate predicate {};
                predicate.kind = string_filter.kind;
                predicate.like_kind = string_filter.like_kind;
                predicate.negate = string_filter.negate;
                predicate.literal.bytes = string_filter.literal.data();
                predicate.literal.byte_length = NumericCast<int64_t>(string_filter.literal.size());
                plan.string_filter_programs.push_back(
                    plan.aggregate_backend->CreateStringFilter(predicate));
            }
        }
        if (plan.string_case && !plan.string_case_program) {
            plan.string_case_program = plan.aggregate_backend->CreateStringCase();
        }
        if (plan.string_transform_programs.size() < plan.string_transforms.size()) {
            plan.string_transform_programs.clear();
            for (const auto &transform : plan.string_transforms) {
                plan.string_transform_programs.push_back(
                    plan.aggregate_backend->CreateStringTransform(transform.kind));
            }
        }
        if (grouped_string_filter_programs.size() < plan.string_filter_programs.size()) {
            grouped_string_filter_programs = plan.string_filter_programs;
        }
    }

    void InitializeUngroupedAggregateState(const NativePlan &plan) {
        EnsureDeferredProgramsPrepared(plan);
        vector<tqex_aggregate_spec> specs;
        specs.reserve(plan.aggregates.size());
        for (auto &aggregate : plan.aggregates) {
            auto backend_spec = aggregate.backend_spec;
            if (aggregate.string_distinct || aggregate.decimal_product_sum) {
                backend_spec.kind = TQEX_AGGREGATE_KIND_COUNT_STAR;
                backend_spec.input_index = -1;
            }
            string_distinct_programs.push_back(
                aggregate.string_distinct
                    ? plan.aggregate_backend->CreateStringDistinct()
                    : nullptr);
            decimal_product_sum_programs.push_back(
                aggregate.decimal_product_sum
                    ? plan.aggregate_backend->CreateDecimalProductSum(
                          aggregate.decimal_spec)
                    : nullptr);
            specs.push_back(backend_spec);
        }
        aggregate_state = plan.aggregate_backend->Create(specs);
    }

    void InitializeGenericGroupedState(const NativePlan &plan) {
        EnsureDeferredProgramsPrepared(plan);
        vector<tqex_grouped_aggregate_spec> specs;
        specs.reserve(plan.grouped_numeric_aggregate_output_indices.size());
        for (auto output_index : plan.grouped_numeric_aggregate_output_indices) {
            if (output_index >= plan.grouped_aggregates.size() ||
                plan.grouped_aggregates[output_index].string_min) {
                throw InternalException(
                    "native grouped numeric aggregate mapping is invalid");
            }
            specs.push_back(
                plan.grouped_aggregates[output_index].backend_spec);
        }
        grouped_state = plan.requires_group_key_encoding
                            ? plan.aggregate_backend->CreateGroupedBounded(
                                  specs,
                                  std::min<int64_t>(1024,
                                                    plan.grouped_group_count),
                                  plan.grouped_group_count,
                                  plan.grouped_group_key_scalar_type)
                            : plan.aggregate_backend->CreateGroupedAggregate(
                                  specs, plan.grouped_group_count,
                                  plan.grouped_group_key_scalar_type);
        grouped_string_min_programs.resize(plan.grouped_aggregates.size());
        grouped_string_min_results.resize(plan.grouped_aggregates.size());
        for (idx_t aggregate_index = 0;
             aggregate_index < plan.grouped_aggregates.size();
             aggregate_index++) {
            if (plan.grouped_aggregates[aggregate_index].string_min) {
                grouped_string_min_programs[aggregate_index] =
                    plan.aggregate_backend->CreateGroupedStringMin(
                        plan.grouped_group_count);
            }
        }
        if (plan.requires_group_key_encoding) {
            if (plan.grouped_keys.size() > 1) {
                vector<int32_t> scalar_types;
                scalar_types.reserve(plan.grouped_keys.size());
                for (auto &key : plan.grouped_keys) {
                    scalar_types.push_back(
                        grouped_string_case_dictionary_enabled &&
                                key.dictionary_kind ==
                                    NativeGroupedKeySpec::DictionaryKind::STRING_CASE
                            ? TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32
                            : key.encoder_scalar_type);
                }
                grouped_composite_group_key_program =
                    plan.aggregate_backend->CreateCompositeGroupKey(scalar_types);
            } else {
                grouped_group_key_program = plan.aggregate_backend->CreateGroupKey(
                    grouped_string_case_dictionary_enabled &&
                            !plan.grouped_keys.empty() &&
                            plan.grouped_keys[0].dictionary_kind ==
                                NativeGroupedKeySpec::DictionaryKind::STRING_CASE
                        ? TQEX_GROUP_KEY_SCALAR_INT32
                        : plan.grouped_group_key_encoder_scalar_type);
            }
        }
    }

    ~TqexExecutionSourceState() override {
        if (aggregate_state && aggregate_backend) {
            aggregate_backend->Destroy(aggregate_state);
        }
        if (joined_build_batch && aggregate_backend) {
            aggregate_backend->DestroyBatch(joined_build_batch);
            joined_build_batch = nullptr;
        }
        if (resident_cache_build && resident_cache_entry &&
            !resident_cache_entry->complete &&
            resident_ungrouped_cache == resident_cache_entry) {
            DestroyResidentUngroupedCache();
            resident_cache_entry = nullptr;
        }
        if (stage_cache_build && stage_cache_entry &&
            !stage_cache_entry->complete &&
            resident_stage_graph_cache == stage_cache_entry) {
            DestroyResidentStageGraphCache();
            stage_cache_entry = nullptr;
        }
        if (joined_cache_build && joined_cache_entry &&
            !joined_cache_entry->complete &&
            resident_joined_aggregate_cache == joined_cache_entry) {
            DestroyResidentJoinedAggregateCache();
            joined_cache_entry = nullptr;
        }
    }

    bool AdoptResidentBatch(tqex_batch_state *batch, vector<int32_t> resident_slots,
                            idx_t byte_size, int32_t raw_column_count,
                            int64_t row_count) {
        if (!resident_cache_build || resident_cache_disabled || !resident_cache_entry ||
            !batch || raw_column_count <= 0 || row_count <= 0) {
            return false;
        }
        if (resident_cache_entry->byte_size > NativeResidentCacheBytes() ||
            byte_size > NativeResidentCacheBytes() - resident_cache_entry->byte_size) {
            resident_cache_disabled = true;
            resident_cache_entry->Clear();
            return false;
        }
        auto reservation = varchar_dictionary_ledger->TryReserve(
            ResidentCacheClass::COLUMN_PAGE, byte_size);
        if (!reservation.Valid() || !reservation.Commit()) {
            resident_cache_disabled = true;
            resident_cache_entry->Clear();
            return false;
        }
        resident_cache_entry->byte_size += byte_size;
        resident_cache_entry->batches.emplace_back(batch, std::move(resident_slots),
                                                   byte_size,
                                                   raw_column_count, row_count,
                                                   std::move(reservation));
        return true;
    }

    void MaybePrewarmPreparedMultiCountWindow(const NativePlan &plan) {
        if (!prepared_multi_count_window_candidate || !resident_cache_build || resident_cache_disabled ||
            !resident_cache_entry || resident_cache_entry->batches.size() != 1 ||
            plan.grouped_filtered_topn) return;
        auto &cached = resident_cache_entry->batches[0];
        if ((!plan.varchar_dictionary_requests.empty() && !cached.dictionary_sidecars_retained) ||
            cached.prepared_multi_count_window) return;
        // Cold execution still owns its ordinary aggregate result. Only a
        // successful input-index/Graph admission is published here; temporary
        // cold memory pressure must not become a cached warm rejection.
        shared_ptr<NativePreparedMultiCountWindowCache> prepared;
        string reason;
        try {
            vector<ResidentVarcharDictionaryHandle> dictionaries(prepared_multi_count_window_shape.spec.window.key_count);
            for (idx_t key = 0; key < dictionaries.size(); ++key) {
                const auto &spec = prepared_multi_count_window_shape.spec.window.keys[key];
                if (spec.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                    const auto *runtime = WarmVarcharDictionaryRequest(NumericCast<idx_t>(spec.slot));
                    if (!runtime || !runtime->handle.Valid()) return;
                    dictionaries[key] = runtime->handle;
                }
            }
            const auto admitted = TryPreparePreparedMultiCountWindow(
                plan, prepared_multi_count_window_shape, cached.batch, cached.resident_slots,
                cached.raw_column_count, cached.row_count,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), std::move(dictionaries),
                *varchar_dictionary_ledger, prepared, reason,
                &resident_cache_entry->pinned_dictionaries, &cached.string_case_category_cache);
            if (admitted) {
                cached.prepared_multi_count_window = std::move(prepared);
                hook_state_ref->RecordCudaGraph(plan.cuda_graph_policy, true, true, false, 0,
                    "PREPARED_MULTI_COUNT_WINDOW_PREWARM");
            }
            const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
            if (trace && std::strcmp(trace, "1") == 0) {
                std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE phase=prewarm admitted=%d rows=%lld "
                    "sidecars=%d published=%d reason=%s\n", int(admitted), static_cast<long long>(cached.row_count),
                    int(cached.dictionary_sidecars_retained), int(static_cast<bool>(cached.prepared_multi_count_window)),
                    reason.c_str());
            }
        } catch (const std::exception &) {
            // Original execution remains valid; warm preparation can retry.
        }
    }

    // Ordinary warm input boundary shared by every prepared window family: raw
    // columns only, selection reset, then this plan's predicates.
    void ReplayPreparedPredicates(const NativePlan &plan,
                                  CachedResidentBatch &cached) {
        auto *backend = plan.aggregate_backend.get();
        backend->TruncateBatchColumns(cached.batch, cached.raw_column_count);
        backend->ResetBatchSelection(cached.batch);
        // Prepared minute and CASE keys own full-input features derived
        // from pinned raw inputs. Replay current predicates; the prepared
        // producer replaces the ordinary key expression.
        const auto prepared_key_producer = prepared_multi_count_window_enabled &&
            (prepared_multi_count_window_shape.has_key_transforms ||
             prepared_multi_count_window_shape.has_case_key);
        ApplyPreparedScalarPrograms(plan, *this, cached.batch,
                                    cached.resident_slots, &cached, false,
                                    !prepared_key_producer);
    }

    // Encodes the immutable literal predicate this dense input would hold.
    // Empty when the predicate cannot be encoded or its inputs are unmapped.
    string FilteredResidentInputSignature(
        const NativePlan &plan, const CachedResidentBatch &cached) const {
        vector<int32_t> filter_slots;
        filter_slots.reserve(plan.filter_input_indices.size());
        for (auto source : plan.filter_input_indices) {
            if (source >= cached.resident_slots.size() ||
                cached.resident_slots[source] < 0) {
                return string();
            }
            filter_slots.push_back(cached.resident_slots[source]);
        }
        if (filter_slots.empty() && plan.string_filters.empty()) {
            return string();
        }
        string signature;
        if (!filter_slots.empty()) {
            signature = NativeFilterPredicateSignature(plan, filter_slots);
            if (signature.empty()) {
                return string();
            }
        } else {
            signature = "string-only";
        }
        // ``NativeFilterPredicateSignature`` encodes the numeric clauses only.
        // Resident string predicates run as a separate program, so mix their
        // specs in too; otherwise two plans over the same columns could reuse
        // a dense selection built for a different predicate.
        for (const auto &filter : plan.string_filters) {
            if (filter.input_index >= cached.resident_slots.size() ||
                cached.resident_slots[filter.input_index] < 0) {
                return string();
            }
            signature += "|s" +
                         std::to_string(cached.resident_slots[filter.input_index]) + ":" +
                         std::to_string(filter.kind) + ":" +
                         std::to_string(filter.like_kind) + ":" +
                         std::to_string(filter.negate) + ":" +
                         std::to_string(filter.literal.size()) + ":";
            signature.append(reinterpret_cast<const char *>(filter.literal.data()),
                             filter.literal.size());
        }
        return signature;
    }

    // Materializes the rows this plan's immutable literal predicates select and
    // prepares the multi COUNT program over that dense child batch. Built at
    // most once per predicate and reused by every later replay of it, so the
    // whole-scan column truncate, selection reset and predicate pass that the
    // ordinary warm path repeats disappear. The prepared programs still run on
    // every replay: this is a materialized predicate selection, not a result.
    bool TryBuildFilteredResidentInput(const NativePlan &plan,
                                       CachedResidentBatch &cached) {
        // The resident entry is shared by every query that scans the same
        // columns, so the dense copy is keyed on this plan's predicate.
        const auto signature = FilteredResidentInputSignature(plan, cached);
        if (signature.empty()) {
            const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
            if (trace && std::strcmp(trace, "1") == 0) {
                std::fprintf(stderr,
                    "TQEX_PREPARED_MULTI_TRACE phase=filtered-input rejected=1 "
                    "reason=EMPTY_PREDICATE_SIGNATURE filter_inputs=%llu clauses=%llu\n",
                    static_cast<unsigned long long>(plan.filter_input_indices.size()),
                    static_cast<unsigned long long>(plan.filter_clauses.size()));
            }
            return false;
        }
        if (cached.filtered_input_signature == signature) {
            const bool reused = cached.filtered_input &&
                (prepared_count_window_enabled
                     ? static_cast<bool>(cached.filtered_input->prepared_count_window)
                     : static_cast<bool>(cached.filtered_input->prepared_multi_count_window));
            const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
            if (trace && std::strcmp(trace, "1") == 0) {
                std::fprintf(stderr,
                    "TQEX_PREPARED_MULTI_TRACE phase=filtered-input reused=%d "
                    "rows=%lld of=%lld bytes=%llu reason=%s\n",
                    int(reused),
                    static_cast<long long>(
                        reused ? cached.filtered_input->row_count : 0),
                    static_cast<long long>(cached.row_count),
                    static_cast<unsigned long long>(
                        reused ? cached.filtered_input->reservation.Bytes() : 0),
                    reused ? "MATERIALIZED" : "PREVIOUSLY_REJECTED");
            }
            return reused;
        }
        ReleaseFilteredResidentInput(cached, plan.aggregate_backend.get());
        cached.filtered_input_signature.clear();
        cached.filtered_input_closed = false;
        if (!plan.aggregate_backend || !cached.batch || cached.row_count <= 0 ||
            !varchar_dictionary_ledger) {
            const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
            if (trace && std::strcmp(trace, "1") == 0) {
                std::fprintf(stderr,
                    "TQEX_PREPARED_MULTI_TRACE phase=filtered-input rejected=1 "
                    "reason=MISSING_INPUT_SOURCES backend=%d batch=%d rows=%lld ledger=%d\n",
                    int(plan.aggregate_backend != nullptr), int(cached.batch != nullptr),
                    static_cast<long long>(cached.row_count),
                    int(varchar_dictionary_ledger != nullptr));
            }
            return false;
        }
        auto *backend = plan.aggregate_backend.get();
        const auto source_rows = cached.row_count;
        tqex_batch_state *dense = nullptr;
        string reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_UNAVAILABLE";
        bool published = false;
        try {
            // Mirror the ordinary warm input boundary before deriving the
            // selection this plan's literal predicates define.
            ReplayPreparedPredicates(plan, cached);
            dense = backend->CompactBatch(cached.batch,
                                          TQEX_BATCH_GATHER_SELECTION, nullptr, 0);
            const auto dense_rows = backend->BatchRowCount(dense);
            if (dense_rows <= 0 || dense_rows >= source_rows) {
                reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_NOT_SELECTIVE";
            } else {
                // The dense child holds one resident column page per retained
                // column over fewer rows; charge the page class in proportion
                // to the resident entry it is derived from, rounded up.
                const auto dense_bytes = NumericCast<idx_t>(
                    (cached.byte_size * NumericCast<idx_t>(dense_rows) +
                     NumericCast<idx_t>(source_rows) - 1) /
                    NumericCast<idx_t>(source_rows));
                auto reservation = varchar_dictionary_ledger->TryReserve(
                    ResidentCacheClass::COLUMN_PAGE, dense_bytes);
                if (!reservation.Valid() || !reservation.Commit()) {
                    reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_LEASE_UNAVAILABLE";
                } else if (prepared_count_window_enabled) {
                    // The single COUNT window keys on one column, so its only
                    // dictionary owner is that key's resident program.
                    shared_ptr<NativeStringDictionaryProgram> dictionary;
                    if (prepared_count_window_shape.spec.key_scalar_type ==
                        TQEX_BATCH_SCALAR_STRING) {
                        const auto *runtime = WarmVarcharDictionaryRequest(
                            NumericCast<idx_t>(prepared_count_window_shape.spec.key_slot));
                        if (runtime) {
                            dictionary = runtime->handle.Program();
                        }
                    }
                    shared_ptr<NativePreparedCountWindowCache> prepared;
                    string admission_reason;
                    // ``complete_filtered_input`` records that this dense batch
                    // already carries the plan's immutable literal filters, so
                    // its row count deliberately differs from the table's.
                    const auto admitted = TryPreparePreparedCountWindow(
                        plan, prepared_count_window_shape, dense,
                        cached.resident_slots, dense_rows,
                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dense)),
                        std::move(dictionary), *varchar_dictionary_ledger,
                        prepared, admission_reason, true);
                    if (!admitted) {
                        reason = "PREPARED_COUNT_FILTERED_INPUT_REJECTED:" +
                                 admission_reason;
                    } else {
                        auto input = make_shared_ptr<NativeFilteredResidentInput>();
                        input->batch = dense;
                        input->row_count = dense_rows;
                        input->reservation = std::move(reservation);
                        input->prepared_count_window = std::move(prepared);
                        dense = nullptr;
                        cached.filtered_input = std::move(input);
                        published = true;
                    }
                } else {
                    shared_ptr<NativePreparedMultiCountWindowCache> prepared;
                    vector<ResidentVarcharDictionaryHandle> dictionaries(
                        prepared_multi_count_window_shape.spec.window.key_count);
                    bool owners_available = true;
                    for (idx_t key = 0; key < dictionaries.size(); ++key) {
                        const auto &spec =
                            prepared_multi_count_window_shape.spec.window.keys[key];
                        if (spec.scalar_type !=
                            TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                            continue;
                        }
                        const auto *runtime = WarmVarcharDictionaryRequest(
                            NumericCast<idx_t>(spec.slot));
                        if (!runtime || !runtime->handle.Valid()) {
                            owners_available = false;
                            break;
                        }
                        dictionaries[key] = runtime->handle;
                    }
                    if (!owners_available) {
                        reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_DICTIONARY_OWNER_UNAVAILABLE";
                    } else {
                        string admission_reason;
                        // ``complete_filtered_input`` records that this dense
                        // batch already carries the plan's immutable filters.
                        const auto admitted = TryPreparePreparedMultiCountWindow(
                            plan, prepared_multi_count_window_shape, dense,
                            cached.resident_slots, cached.raw_column_count,
                            dense_rows,
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dense)),
                            std::move(dictionaries), *varchar_dictionary_ledger,
                            prepared, admission_reason,
                            &resident_cache_entry->pinned_dictionaries,
                            &cached.string_case_category_cache, true);
                        if (!admitted) {
                            reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_REJECTED:" +
                                     admission_reason;
                        } else {
                            auto input = make_shared_ptr<NativeFilteredResidentInput>();
                            input->batch = dense;
                            input->row_count = dense_rows;
                            input->reservation = std::move(reservation);
                            input->prepared_multi_count_window = std::move(prepared);
                            dense = nullptr;
                            cached.filtered_input = std::move(input);
                            published = true;
                        }
                    }
                }
            }
        } catch (const std::exception &exception) {
            // The dense input is optional: the ordinary whole-morsel replay
            // stays available, so a failed materialization only closes the
            // swap for this snapshot instead of changing the answer.
            reason = string("PREPARED_MULTI_COUNT_FILTERED_INPUT_FAILED:") +
                     exception.what();
        }
        if (dense) {
            plan.aggregate_backend->DestroyBatch(dense);
        }
        cached.filtered_input_signature = signature;
        if (published) {
            reason = prepared_count_window_enabled
                         ? "PREPARED_COUNT_FILTERED_INPUT_READY"
                         : "PREPARED_MULTI_COUNT_FILTERED_INPUT_READY";
        } else {
            cached.filtered_input_closed = true;
        }
        const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (trace && std::strcmp(trace, "1") == 0) {
            std::fprintf(stderr,
                "TQEX_PREPARED_MULTI_TRACE phase=filtered-input published=%d "
                "rows=%lld of=%lld bytes=%llu reason=%s\n",
                int(published),
                static_cast<long long>(published ? cached.filtered_input->row_count : 0),
                static_cast<long long>(source_rows),
                static_cast<unsigned long long>(
                    published ? cached.filtered_input->reservation.Bytes() : 0),
                reason.c_str());
        }
        return published;
    }

    void MaybePrewarmPreparedMultiDistinctWindow(const NativePlan &plan) {
        if (!prepared_multi_distinct_window_candidate || !resident_cache_build || resident_cache_disabled ||
            !resident_cache_entry || resident_cache_entry->batches.size() != 1) return;
        auto &cached = resident_cache_entry->batches[0];
        if ((!plan.varchar_dictionary_requests.empty() && !cached.dictionary_sidecars_retained) ||
            cached.prepared_multi_distinct_window) return;
        // Keep the current cold result and states. Publish only a successfully
        // captured, charged input index; a cold admission miss may retry warm.
        shared_ptr<NativePreparedMultiDistinctWindowCache> prepared;
        string reason;
        try {
            vector<ResidentVarcharDictionaryHandle> dictionaries(prepared_multi_distinct_window_shape.spec.window.key_count);
            for (idx_t key = 0; key < dictionaries.size(); ++key) {
                const auto &spec = prepared_multi_distinct_window_shape.spec.window.keys[key];
                if (spec.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                    const auto *runtime = WarmVarcharDictionaryRequest(NumericCast<idx_t>(spec.slot));
                    if (!runtime || !runtime->handle.Valid()) return;
                    dictionaries[key] = runtime->handle;
                }
            }
            const auto admitted = TryPreparePreparedMultiDistinctWindow(
                plan, prepared_multi_distinct_window_shape, cached.batch, cached.resident_slots,
                cached.raw_column_count, cached.row_count,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), std::move(dictionaries),
                *varchar_dictionary_ledger, prepared, reason);
            if (admitted) {
                cached.prepared_multi_distinct_window = std::move(prepared);
                hook_state_ref->RecordCudaGraph(plan.cuda_graph_policy, true, true, false, 0,
                    "PREPARED_MULTI_DISTINCT_WINDOW_PREWARM");
            }
            const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
            if (trace && std::strcmp(trace, "1") == 0) {
                std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE family=distinct phase=prewarm admitted=%d "
                    "rows=%lld sidecars=%d published=%d reason=%s\n", int(admitted), static_cast<long long>(cached.row_count),
                    int(cached.dictionary_sidecars_retained), int(static_cast<bool>(cached.prepared_multi_distinct_window)),
                    reason.c_str());
            }
        } catch (const std::exception &) {
            // The independent cold native result remains authoritative.
        }
    }

    void MaybePrewarmPreparedAvgWindow(const NativePlan &plan) {
        if (!prepared_avg_input_candidate || plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
            !resident_cache_build || resident_cache_disabled || !resident_cache_entry ||
            resident_cache_entry->batches.size() != 1 || !varchar_dictionary_registry) return;
        auto &cached = resident_cache_entry->batches[0];
        if (!cached.dictionary_sidecars_retained || cached.prepared_avg_window) return;
        const auto *source = WarmVarcharDictionaryRequest(
            NumericCast<idx_t>(prepared_avg_window_shape.spec.value_slot));
        if (!source) return;
        // Invoked only after the ordinary cold UTF8 transform and aggregate
        // update. v2 probes an existing LUT; it cannot prime a dictionary here.
        // Keep cold states/results intact and publish only a charged capture.
        shared_ptr<NativePreparedAvgWindowCache> prepared;
        string reason;
        const auto admitted = TryPreparePreparedAvgWindow(
            plan, prepared_avg_window_shape, cached.batch, cached.resident_slots,
            cached.raw_column_count, cached.row_count,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), source->handle,
            resident_cache_entry->pinned_dictionaries, *varchar_dictionary_registry,
            *varchar_dictionary_ledger, prepared, reason);
        if (admitted) {
            cached.prepared_avg_window = std::move(prepared);
            hook_state_ref->RecordCudaGraph(plan.cuda_graph_policy, true, true, false, 0,
                "PREPARED_AVG_WINDOW_PREWARM");
        }
        // Admission misses return normally; genuine helper ownership/accounting
        // errors are not hidden behind the optional cold-prewarm path.
    }

    void MaybePrepareGroupedTopNPipeline(
        const NativePlan &plan, tqex_batch_state *batch,
        const vector<int32_t> &resident_slots, int64_t row_count,
        bool dictionary_full_range_cache_backed) {
        if (plan.cuda_graph_policy == TqexFusionPolicy::OFF ||
            !grouped_topn_pipeline_qualification.eligible ||
            resident_cache_disabled || !resident_cache_entry ||
            resident_cache_entry->grouped_topn_pipeline ||
            (!resident_cache_build && !resident_cache_hit) ||
            (resident_cache_build &&
             !resident_cache_entry->batches.empty()) ||
            (resident_cache_hit &&
             (resident_cache_entry->batches.size() != 1 ||
              resident_cache_entry->batches[0].batch != batch))) {
            return;
        }
        auto fail = [&](const string &reason) {
            grouped_topn_pipeline_qualification.reason = reason;
            if (plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED) {
                throw ExecutorException(
                    "required grouped Top-N CUDA Graph failed: " + reason);
            }
        };
        const auto needs_dictionary_filter =
            grouped_topn_pipeline_qualification.shape.filter_source !=
                DConstants::INVALID_INDEX;
        if ((needs_dictionary_filter &&
             (!dictionary_full_range_cache_backed || !varchar_dictionary_hit_mode)) ||
            row_count <= 0 ||
            row_count != grouped_topn_pipeline_qualification.spec.max_input_rows) {
            fail("BUILDING_PREREQUISITES");
            return;
        }
        auto spec = grouped_topn_pipeline_qualification.spec;
        const auto &shape = grouped_topn_pipeline_qualification.shape;
        const idx_t sources[] = {
            shape.key_sources[0], shape.key_sources[1], shape.sum_source,
            shape.avg_source};
        for (auto source : sources) {
            if (source >= resident_slots.size() ||
                resident_slots[source] < 0) {
                fail("RESIDENT_SLOT_UNAVAILABLE");
                return;
            }
        }
        spec.key_slots[0] = resident_slots[shape.key_sources[0]];
        spec.key_slots[1] = resident_slots[shape.key_sources[1]];
        spec.sum_slot = resident_slots[shape.sum_source];
        spec.avg_slot = resident_slots[shape.avg_source];
        try {
            auto program =
                plan.aggregate_backend->CreateGroupedTopNPipeline(spec);
            plan.aggregate_backend->PrepareGroupedTopNPipeline(
                *program, batch);
            plan.aggregate_backend->CaptureGroupedTopNPipeline(*program);
            const auto metrics =
                plan.aggregate_backend->GroupedTopNPipelineMetrics(*program);
            if (!metrics.captured || metrics.capture_fallback ||
                metrics.row_count != row_count ||
                metrics.output_row_count < 0 ||
                metrics.output_row_count > spec.limit) {
                fail("CAPTURE_FALLBACK");
                return;
            }
            const auto payload =
                NumericCast<idx_t>(metrics.resident_payload_bytes);
            if (resident_cache_entry->byte_size >
                    NativeResidentCacheBytes() ||
                payload > NativeResidentCacheBytes() -
                              resident_cache_entry->byte_size) {
                fail("CACHE_BUDGET_REJECTED");
                return;
            }
            auto reservation = varchar_dictionary_ledger->TryReserve(
                ResidentCacheClass::GROUPED_TOPN_PIPELINE, payload);
            if (!reservation.Valid() || !reservation.Commit()) {
                fail("SHARED_LEDGER_REJECTED");
                return;
            }
            resident_cache_entry->grouped_topn_pipeline =
                std::move(program);
            resident_cache_entry->grouped_topn_pipeline_metrics = metrics;
            resident_cache_entry->grouped_topn_pipeline_reservation =
                std::move(reservation);
            resident_cache_entry->byte_size += payload;
            grouped_topn_pipeline_qualification.reason = "CAPTURED";
            hook_state_ref->RecordCudaGraph(
                plan.cuda_graph_policy, true, true, false,
                NumericCast<idx_t>(metrics.graph_replay_count),
                "CAPTURED");
        } catch (const std::exception &exception) {
            fail("CAPTURE_FAILED: " + string(exception.what()));
            hook_state_ref->RecordCudaGraph(
                plan.cuda_graph_policy, true, false, false, 0,
                grouped_topn_pipeline_qualification.reason);
        }
    }

    void MaybePrewarmPreparedUngroupedAggregate(ClientContext &context, const NativePlan &plan) {
        if (!prepared_ungrouped_candidate || resident_cache_hit || resident_cache_disabled ||
            !resident_cache_entry || !resident_cache_entry->complete || resident_cache_entry->batches.size() != 1) {
            return;
        }
        auto &cached = resident_cache_entry->batches[0];
        if (cached.prepared_ungrouped_aggregate) return;
        string reason;
        const auto admitted = TryPreparePreparedUngroupedAggregate(context, plan, prepared_ungrouped_shape,
                cached.batch, cached.resident_slots, cached.raw_column_count, cached.row_count,
                resident_cache_entry->batches.size(), static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)),
                *varchar_dictionary_ledger, cached.prepared_ungrouped_aggregate, reason);
        const auto *scalar_trace = std::getenv("TQEX_PREPARED_UNGROUPED_TRACE");
        if (scalar_trace && std::strcmp(scalar_trace, "1") == 0) {
            std::fprintf(stderr, "TQEX_PREPARED_UNGROUPED_TRACE phase=prewarm admitted=%d rows=%lld raw=%d reason=%s\n",
                int(admitted), static_cast<long long>(cached.row_count), cached.raw_column_count, reason.c_str());
        }
        if (admitted) {
            // Cold output still comes from ordinary execution. The next query
            // can reuse the validated source/capture, never a cached result.
            hook_state_ref->RecordCudaGraph(plan.cuda_graph_policy, true, true, false, 0,
                "PREPARED_UNGROUPED_AGGREGATE_PREWARM");
        }
    }

    void CompleteResidentCacheBuild() {
        if (!resident_cache_build) {
            return;
        }
        if (resident_cache_disabled || !resident_cache_entry ||
            resident_cache_entry->batches.empty()) {
            if (resident_ungrouped_cache == resident_cache_entry) {
                DestroyResidentUngroupedCache();
            }
            resident_cache_entry = nullptr;
        } else {
            resident_cache_entry->complete = true;
            if (hook_state_ref) {
                hook_state_ref->RecordAggregateBatchCache(
                    false, resident_cache_entry->byte_size);
            }
        }
        resident_cache_build = false;
    }

    const vector<CachedStageScanMorsel> *CachedStageScan(
        NativeStageId stage_id) const {
        if (!stage_cache_hit || !stage_cache_entry) {
            return nullptr;
        }
        auto found = stage_cache_entry->stages.find(stage_id);
        if (found == stage_cache_entry->stages.end()) {
            throw InternalException(
                "resident stage cache omits a declared scan stage");
        }
        return &found->second;
    }

    bool AdoptStageScanMorsel(NativeStageId stage_id,
                              tqex_batch_state *batch,
                              vector<int32_t> resident_slots,
                              idx_t byte_size, int32_t raw_column_count,
                              int64_t row_count) {
        if (!stage_cache_build || stage_cache_disabled ||
            !stage_cache_entry || !batch) {
            return false;
        }
        if (stage_cache_entry->byte_size > NativeResidentCacheBytes() ||
            byte_size >
                NativeResidentCacheBytes() - stage_cache_entry->byte_size) {
            stage_cache_disabled = true;
            stage_cache_entry->Clear();
            return false;
        }
        auto reservation = varchar_dictionary_ledger->TryReserve(
            ResidentCacheClass::STAGE_SCAN, byte_size);
        if (!reservation.Valid() || !reservation.Commit()) {
            stage_cache_disabled = true;
            stage_cache_entry->Clear();
            return false;
        }
        stage_cache_entry->byte_size += byte_size;
        stage_cache_entry->stages[stage_id].push_back(
            {batch, std::move(resident_slots), byte_size, raw_column_count,
             row_count, std::move(reservation)});
        return true;
    }

    void CompleteStageScan(NativeStageId stage_id) {
        if (stage_cache_build && !stage_cache_disabled && stage_cache_entry) {
            (void)stage_cache_entry->stages[stage_id];
            stage_cache_entry->completed_stages.insert(stage_id);
        }
    }

    void CompleteStageCacheBuild(const NativePlan &plan) {
        if (!stage_cache_build) {
            return;
        }
        const auto expected = plan.stage_scan_runtime_specs.size();
        if (stage_cache_disabled || !stage_cache_entry ||
            stage_cache_entry->completed_stages.size() != expected) {
            if (resident_stage_graph_cache == stage_cache_entry) {
                DestroyResidentStageGraphCache();
            }
            stage_cache_entry = nullptr;
        } else {
            stage_cache_entry->complete = true;
            if (hook_state_ref) {
                hook_state_ref->RecordStageScanCache(
                    false, stage_cache_entry->byte_size);
            }
        }
        stage_cache_build = false;
    }

    idx_t StageCachePayloadBytes() const {
        return stage_cache_entry ? stage_cache_entry->byte_size : 0;
    }

    bool AdoptJoinedAggregateBatch(tqex_batch_state *batch,
                                   int32_t raw_column_count,
                                   idx_t byte_size) {
        if (!joined_cache_build || joined_cache_disabled ||
            !joined_cache_entry || !batch || raw_column_count <= 0) {
            return false;
        }
        if (joined_cache_entry->byte_size > NativeResidentCacheBytes() ||
            byte_size > NativeResidentCacheBytes() -
                            joined_cache_entry->byte_size) {
            joined_cache_disabled = true;
            joined_cache_entry->Clear();
            return false;
        }
        auto reservation = varchar_dictionary_ledger->TryReserve(
            ResidentCacheClass::JOINED_RESULT, byte_size);
        if (!reservation.Valid() || !reservation.Commit()) {
            joined_cache_disabled = true;
            joined_cache_entry->Clear();
            return false;
        }
        joined_cache_entry->byte_size += byte_size;
        joined_cache_entry->batches.emplace_back(
            batch, raw_column_count, byte_size, std::move(reservation));
        return true;
    }

    void CompleteJoinedAggregateCacheBuild() {
        if (!joined_cache_build) {
            return;
        }
        if (joined_cache_disabled || !joined_cache_entry ||
            joined_cache_entry->batches.empty()) {
            if (resident_joined_aggregate_cache == joined_cache_entry) {
                DestroyResidentJoinedAggregateCache();
            }
            joined_cache_entry = nullptr;
        } else {
            joined_cache_entry->complete = true;
            if (hook_state_ref) {
                hook_state_ref->RecordJoinedResultCache(
                    false, joined_cache_entry->byte_size);
            }
        }
        joined_cache_build = false;
    }

    bool emitted;
    bool filtered_scan_pruned_empty = false;
    bool tried_sparse_parallel_scan = false;
    bool fast_min_max_from_storage = false;
    vector<Value> fast_min_max_values;
    bool prepared_ungrouped_candidate = false;
    bool prepared_ungrouped_enabled = false;
    NativePreparedUngroupedAggregateShape prepared_ungrouped_shape;
    bool CanReadRawVarchar(const NativePlan &plan) const {
        if (varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::OFF) {
            return true;
        }
        // A pushed scan can acquire full-domain dictionaries but cannot build
        // one. Keep the dictionary path whenever any requested handle is live.
        if (varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::AUTO ||
            !ScanFiltersPushed(plan)) {
            return false;
        }
        for (const auto &request : varchar_dictionary_requests) {
            if (request->handle.Valid()) {
                return false;
            }
        }
        return true;
    }

    bool CanPreferRawTimestampWindow(const NativePlan &plan) const {
        if (varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::AUTO ||
            resident_cache_hit || resident_cache_build || !ScanFiltersPushed(plan) ||
            !CanUseOrderedPersistentTopN(plan) || plan.ordered_late_materialized ||
            !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
            !plan.scan->bind_data->Cast<TableScanBindData>().table.ParentCatalog().GetAttached().IsReadOnly() ||
            !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
            !plan.aggregate_backend.Metadata()->HostWindowAPI() ||
            plan.filter_program || !plan.filter_clauses.empty() || plan.expression_program ||
            plan.fused_expression_program || !plan.expression_instructions.empty() ||
            plan.string_case || !plan.string_transforms.empty() ||
            plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size() > 2 ||
            plan.ordered_sort_keys[0].type != LogicalType::TIMESTAMP ||
            plan.ordered_sort_keys[0].null_order || plan.ordered_output_sources.size() != 1 ||
            OrderedWindowLimit(plan) > 32)
            return false;
        // A small window can prune on the timestamp before copying string
        // payloads. Keep complete binary keys for the surviving timestamp ties.
        const auto source = plan.ordered_output_sources[0];
        const auto &type = plan.scan->output_types[source];
        return type == LogicalType::VARCHAR && StringType::GetCollation(type).empty() &&
               (plan.ordered_sort_keys.size() == 1 ||
                (plan.ordered_sort_keys[1].source_index == source &&
                 plan.ordered_sort_keys[1].type == type));
    }

    void PublishStorageBound(const Value &value, bool descending) {
        if (!window_storage_bound || value.IsNull()) return;
        lock_guard<mutex> guard(window_storage_bound->lock);
        if (!window_storage_bound->initialized) {
            window_storage_bound->filter = make_uniq<ConstantFilter>(descending
                ? ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_LESSTHANOREQUALTO, value);
            window_storage_bound->initialized = true;
        } else {
            window_storage_bound->filter->constant = value;
        }
    }
    shared_ptr<DynamicFilterData> window_storage_bound;
    unique_ptr<TableFilterSet> window_scan_filters;
    unique_ptr<GlobalTableFunctionState> scan_global_state;
    NativeQueryBackend aggregate_backend;
    shared_ptr<TqexClientContextState> hook_state_ref;
    tqex_aggregate_state *aggregate_state;
    shared_ptr<NativeGroupedAggregateProgram> grouped_state;
    bool prefer_owned_text_count = false;
    bool grouped_dictionary_count_once_enabled = false;
    bool grouped_dictionary_count_once_consumed = false;
    NativeDictionaryGroupedCountView grouped_dictionary_count_once_rows;
    NativeStringDictionarySelectedValues grouped_dictionary_count_once_keys;
    idx_t grouped_dictionary_count_once_output_end = 0;
    bool grouped_numeric_pair_count_window_enabled = false;
    bool grouped_numeric_pair_count_window_consumed = false;
    NativeNumericPairCountWindowView grouped_numeric_pair_count_window_rows;
    idx_t grouped_numeric_pair_count_window_output_end = 0;
    bool grouped_window_enabled = false;
    bool grouped_distinct_window_enabled = false;
    bool prepared_count_window_candidate = false;
    bool prepared_multi_count_input_candidate = false;
    bool prepared_multi_count_window_candidate = false;
    bool prepared_multi_count_window_enabled = false;
    NativePreparedMultiCountWindowShape prepared_multi_count_window_shape;
    // Optional dense replay input for the prepared multi COUNT warm path.
    bool filtered_resident_input_swap = false;
    bool prepared_multi_distinct_window_candidate = false;
    bool prepared_multi_distinct_input_candidate = false;
    bool prepared_multi_distinct_window_enabled = false;
    NativePreparedMultiDistinctWindowShape prepared_multi_distinct_window_shape;
    bool prepared_avg_input_candidate = false;
    bool prepared_avg_window_enabled = false;
    NativePreparedAvgWindowShape prepared_avg_window_shape;
    bool prepared_count_window_enabled = false;
    NativePreparedCountWindowShape prepared_count_window_shape;
    bool grouped_window_executed = false;
    NativeGroupedWindowShape grouped_window_shape;
    vector<vector<Value>> grouped_window_columns;
    bool grouped_multi_key_count_once_enabled = false;
    bool grouped_multi_key_count_once_consumed = false;
    NativeMultiKeyCountOnceView grouped_multi_key_count_once_rows;
    vector<NativeStringCaseSelectedValues>
        grouped_multi_key_case_values;
    vector<NativeStringDictionarySelectedValues>
        grouped_multi_key_dictionary_values;
    idx_t grouped_multi_key_count_once_output_end = 0;
    bool grouped_temporal_minute_count_enabled = false;
    bool grouped_temporal_minute_count_consumed = false;
    NativeTemporalCountOnceView grouped_temporal_minute_count_rows;
    idx_t grouped_temporal_minute_count_output_end = 0;
    bool grouped_dictionary_distinct_once_enabled = false;
    shared_ptr<NativeGroupedDictionaryDistinctOnceResult>
        grouped_dictionary_distinct_once_result;
    NativeDictionaryGroupedCountView grouped_dictionary_distinct_once_rows;
    NativeStringDictionarySelectedValues grouped_dictionary_distinct_once_keys;
    idx_t grouped_dictionary_distinct_once_output_end = 0;
    bool grouped_unique_count_enabled = false;
    shared_ptr<NativeGroupKeyUniqueCountProgram> grouped_unique_count_program;
    NativeGroupKeyUniqueCountView grouped_unique_count_rows;
    idx_t grouped_unique_count_output_end = 0;
    bool grouped_distinct_once_enabled = false;
    shared_ptr<NativeGroupedDistinctOnceResult> grouped_distinct_once_result;
    NativeGroupedDistinctOnceView grouped_distinct_once_rows;
    idx_t grouped_distinct_once_output_end = 0;
    vector<shared_ptr<NativeGroupedStringMinProgram>> grouped_string_min_programs;
    vector<NativeSelectedGroupedStrings> grouped_string_min_results;
    shared_ptr<NativeGroupKeyProgram> grouped_group_key_program;
    shared_ptr<NativeCompositeGroupKeyProgram> grouped_composite_group_key_program;
    bool grouped_string_case_dictionary_enabled = false;
    bool grouped_direct_dictionary_keys_enabled = false;
    shared_ptr<NativeStringCaseDictionaryResult>
        grouped_string_case_dictionary_result;
    shared_ptr<NativeFilterProgram> grouped_filter_program;
    vector<shared_ptr<NativeStringProgram>> grouped_string_filter_programs;
    bool grouped_prepared = false;
    bool generic_grouped_deferred = false;
    bool ungrouped_aggregate_deferred = false;
    bool grouped_finished = false;
    idx_t grouped_finalized_group_count = 0;
    vector<int64_t> grouped_group_values;
    NativeDenseStringKeys grouped_string_group_values;
    idx_t grouped_string_output_count = 0;
    vector<NativeDenseCompositeComponent> grouped_composite_group_values;
    idx_t grouped_composite_output_count = 0;
    idx_t grouped_encoded_output_count = 0;
    int64_t grouped_null_group_id = -1;
    vector<tqex_grouped_aggregate_result> grouped_results;
    vector<int64_t> grouped_sort_indices;
    idx_t grouped_output_offset = 0;
    GroupedTopNPipelineQualification grouped_topn_pipeline_qualification;
    NumericPairCountWindowQualification
        numeric_pair_count_window_qualification;
    MultiKeyCountOnceQualification multi_key_count_once_qualification;
    TemporalMinuteCountQualification temporal_minute_count_qualification;
    bool grouped_topn_pipeline_hit = false;
    vector<tqex_grouped_topn_pipeline_row> grouped_topn_pipeline_rows;
    vector<NativeHostColumnBuffer> grouped_order_candidate_columns;
    bool stage_materialized = false;
    idx_t stage_output_offset = 0;
    vector<vector<Value>> stage_output_columns;
    vector<tqex_aggregate_result> aggregate_results;
    vector<shared_ptr<NativeStringDistinctProgram>> string_distinct_programs;
    vector<shared_ptr<NativeDecimalProductSumProgram>> decimal_product_sum_programs;
    shared_ptr<NativeLinearAggregateProgram> linear_aggregate_program;
    vector<tqex_linear_aggregate_result> linear_aggregate_results;
    bool filtered_scan_exhausted = false;
    idx_t numeric_filter_graph_attempts = 0;
    idx_t numeric_filter_graph_hits = 0;
    idx_t numeric_filter_graph_replays = 0;
    idx_t filtered_output_offset = 0;
    vector<vector<Value>> filtered_output_columns;
    bool ordered_scan_exhausted = false;
    bool ordered_scan_prepared = false;
    idx_t ordered_output_offset = 0;
    vector<int64_t> ordered_sorted_indices;
    vector<NativeHostColumnBuffer> ordered_candidate_columns;
    idx_t ordered_candidate_runs = 0;
    shared_ptr<NativeRowTopNProgram> ordered_row_topn_program;
    bool ordered_row_window_used = false;
    ResidentQueryLiveReservation ordered_row_window_output_lease;
    vector<NativeRowTopNOutputColumn> ordered_row_topn_outputs;
    int64_t ordered_row_topn_count = 0;
    tqex_batch_state *joined_build_batch = nullptr;
    vector<int32_t> joined_build_slots;
    shared_ptr<NativePersistentHashJoinProgram> joined_persistent_hash_program;
    int64_t joined_persistent_build_rows = 0;
    int64_t joined_persistent_build_capacity = 0;
    int64_t joined_persistent_index_runs = 0;
    int64_t joined_persistent_probe_rows = 0;
    int64_t joined_persistent_output_rows = 0;
    vector<shared_ptr<NativeStringProgram>> joined_string_bool_programs;
    vector<shared_ptr<NativeDecimalAffineProductSumProgram>> joined_decimal_programs;
    vector<tqex_decimal_affine_product_sum_result> joined_decimal_results;
    unique_lock<mutex> resident_cache_guard;
    ResidentUngroupedCacheEntry *resident_cache_entry = nullptr;
    bool resident_cache_hit = false;
    bool resident_cache_build = false;
    bool resident_cache_disabled = false;
    unique_lock<mutex> joined_cache_guard;
    ResidentJoinedAggregateCacheEntry *joined_cache_entry = nullptr;
    bool joined_cache_hit = false;
    bool joined_cache_build = false;
    bool joined_cache_disabled = false;
    unique_lock<mutex> stage_cache_guard;
    ResidentStageGraphCacheEntry *stage_cache_entry = nullptr;
    bool stage_cache_hit = false;
    bool stage_cache_build = false;
    bool stage_cache_disabled = false;
    shared_ptr<ResidentVarcharDictionaryRegistry>
        varchar_dictionary_registry;
    shared_ptr<ResidentCacheLedger> varchar_dictionary_ledger;
    vector<unique_ptr<NativeVarcharDictionaryExecutionRequest>>
        varchar_dictionary_requests;
    bool varchar_dictionary_hit_mode = false;
    ResidentVarcharDictionaryPolicy varchar_dictionary_policy =
        ResidentVarcharDictionaryPolicy::OFF;
};

class TqexExecutionLocalSourceState : public LocalSourceState {
public:
    TqexExecutionLocalSourceState(ExecutionContext &context,
                                  TqexExecutionSourceState &global_state,
                                  const NativePlan &plan) {
        // These operators try a separate snapshot cursor before consuming the primary one.
        deferred = (plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
                    (global_state.generic_grouped_deferred || plan.string_filters.size() == 2)) ||
                   (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
                    global_state.ungrouped_aggregate_deferred);
        if (!deferred) Initialize(context, global_state, plan);
    }

    void EnsureInitialized(ExecutionContext &context, TqexExecutionSourceState &global_state, const NativePlan &plan) {
        if (deferred) Initialize(context, global_state, plan);
        deferred = false;
    }

    unique_ptr<LocalTableFunctionState> scan_local_state;
private:
    bool deferred = false;
    void Initialize(ExecutionContext &context, TqexExecutionSourceState &global_state, const NativePlan &plan) {
        if (!global_state.filtered_scan_pruned_empty &&
            !global_state.fast_min_max_from_storage &&
            NeedsPrimaryScanInitialization(plan.kind, global_state.resident_cache_hit)) {
            auto &scan = *plan.scan;
            if (scan.function.init_local) {
                TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids,
                                             scan.projection_ids, global_state.window_scan_filters ? global_state.window_scan_filters.get() : scan.table_filters.get());
                scan_local_state = scan.function.init_local(context, input,
                                                            global_state.scan_global_state.get());
            }
        }
    }

};

class NativeBatchGuard {
public:
    NativeBatchGuard(shared_ptr<NativeAggregateBackend> backend_p, idx_t row_count)
        : backend(std::move(backend_p)), batch(backend->CreateBatch(row_count)) {
    }

    ~NativeBatchGuard() {
        backend->DestroyBatch(batch);
    }

    tqex_batch_state *Get() const {
        return batch;
    }

    tqex_batch_state *Release() {
        auto result = batch;
        batch = nullptr;
        return result;
    }

private:
    shared_ptr<NativeAggregateBackend> backend;
    tqex_batch_state *batch;
};

struct NativeBatchOwnership {
    shared_ptr<NativeAggregateBackend> backend;
    tqex_batch_state *batch = nullptr;

    ~NativeBatchOwnership() {
        if (backend && batch) {
            backend->DestroyBatch(batch);
        }
    }
};

class NativeStageResidentSlots {
public:
    explicit NativeStageResidentSlots(const NativeStageGraph &graph) {
        slots.assign(NumericCast<idx_t>(graph.Budget().max_slots), -1);
    }

    void Assign(NativeSlotId logical_slot, int32_t resident_slot,
                const char *label) {
        if (logical_slot >= slots.size() || resident_slot < 0) {
            throw InternalException(
                "native stage %s slot mapping is out of range", label);
        }
        if (slots[logical_slot] >= 0) {
            throw InternalException(
                "native stage %s assigns a logical slot more than once", label);
        }
        slots[logical_slot] = resident_slot;
    }

    int32_t Require(NativeSlotId logical_slot, const char *label) const {
        if (logical_slot >= slots.size() || slots[logical_slot] < 0) {
            throw InternalException(
                "native stage %s logical slot is not resident", label);
        }
        return slots[logical_slot];
    }

    template <class SLOT_CONTAINER>
    vector<int32_t> RequireAll(const SLOT_CONTAINER &logical_slots,
                               const char *label) const {
        vector<int32_t> result;
        result.reserve(logical_slots.size());
        for (auto slot : logical_slots) {
            result.push_back(Require(slot, label));
        }
        return result;
    }

private:
    vector<int32_t> slots;
};

const NativeStageNode &RequireNativeStageNode(const NativePlan &plan,
                                              NativeStageId stage_id,
                                              NativeStageKind kind) {
    if (!plan.stage_graph) {
        throw InternalException("native stage plan has no validated graph");
    }
    const NativeStageNode *matched = nullptr;
    for (auto &node : plan.stage_graph->Nodes()) {
        if (node.id != stage_id) {
            continue;
        }
        if (matched || node.kind != kind) {
            throw InternalException(
                "native stage id is duplicated or has an unexpected kind");
        }
        matched = &node;
    }
    if (!matched) {
        throw InternalException("native stage id is not present in the graph");
    }
    return *matched;
}

const NativeStageScanRuntimeSpec &RequireNativeStageScanRuntime(
    const NativePlan &plan, NativeStageId stage_id) {
    const NativeStageScanRuntimeSpec *matched = nullptr;
    for (auto &runtime : plan.stage_scan_runtime_specs) {
        if (runtime.stage_id == stage_id) {
            if (matched) {
                throw InternalException(
                    "native stage scan runtime id is duplicated");
            }
            matched = &runtime;
        }
    }
    if (!matched || !matched->scan) {
        throw InternalException("native stage scan runtime is unavailable");
    }
    return *matched;
}

idx_t RequirePreparedNativeEvaluateIndex(const NativePlan &plan,
                                         NativeStageId stage_id) {
    optional_idx matched;
    for (idx_t index = 0;
         index < plan.stage_prepared_evaluate_stage_ids.size(); ++index) {
        if (plan.stage_prepared_evaluate_stage_ids[index] != stage_id) {
            continue;
        }
        if (matched.IsValid()) {
            throw InternalException(
                "native prepared evaluate stage id is duplicated");
        }
        matched = index;
    }
    if (!matched.IsValid() ||
        matched.GetIndex() >= plan.stage_filter_programs.size() ||
        matched.GetIndex() >=
            plan.stage_string_transform_programs.size() ||
        matched.GetIndex() >= plan.stage_string_programs.size() ||
        matched.GetIndex() >= plan.stage_expression_programs.size()) {
        throw InternalException(
            "native prepared evaluate stage programs are unavailable");
    }
    return matched.GetIndex();
}

const NativeStageEvaluateRuntimeSpec &RequireNativeStageEvaluateRuntime(
    const NativePlan &plan, NativeStageId stage_id) {
    const NativeStageEvaluateRuntimeSpec *matched = nullptr;
    for (auto &runtime : plan.stage_evaluate_runtime_specs) {
        if (runtime.stage_id == stage_id) {
            if (matched) {
                throw InternalException(
                    "native stage evaluate runtime id is duplicated");
            }
            matched = &runtime;
        }
    }
    if (!matched) {
        throw InternalException("native stage evaluate runtime is unavailable");
    }
    return *matched;
}

void ExecuteNativeEvaluateStage(const NativePlan &plan,
                                const NativeStageNode &node,
                                tqex_batch_state *batch,
                                NativeStageResidentSlots &resident_slots) {
    if (!plan.stage_graph || !plan.aggregate_backend || !batch ||
        node.kind != NativeStageKind::EVALUATE ||
        node.spec_index >= plan.stage_graph->Evaluations().size()) {
        throw InternalException("native evaluate stage contract is invalid");
    }
    const auto &graph_spec = plan.stage_graph->Evaluations()[node.spec_index];
    const auto &runtime = RequireNativeStageEvaluateRuntime(plan, node.id);
    const auto prepared_index =
        RequirePreparedNativeEvaluateIndex(plan, node.id);
    resident_slots.RequireAll(graph_spec.input_slots, "evaluate input");

    auto &transform_programs =
        plan.stage_string_transform_programs[prepared_index];
    if (transform_programs.size() != runtime.string_transforms.size()) {
        throw InternalException(
            "native evaluate string transform program arity differs from runtime");
    }
    for (idx_t index = 0; index < runtime.string_transforms.size(); ++index) {
        const auto &spec = runtime.string_transforms[index];
        const auto &program = transform_programs[index];
        if (!program || program->Kind() != spec.transform.kind) {
            throw InternalException(
                "native evaluate string transform program is unavailable");
        }
        const auto output =
            plan.aggregate_backend->EvaluateStringTransformBatch(
                *program, batch,
                resident_slots.Require(spec.input_slot,
                                       "evaluate string transform input"));
        resident_slots.Assign(spec.output_slot, output,
                              "evaluate string transform output");
    }

    auto &filter_program = plan.stage_filter_programs[prepared_index];
    if (filter_program) {
        plan.aggregate_backend->ApplyFilter(
            *filter_program, batch,
            resident_slots.RequireAll(runtime.filter_input_slots,
                                      "evaluate filter input"));
    } else if (!runtime.filter_clauses.empty()) {
        throw InternalException(
            "native evaluate filter clauses have no prepared program");
    }

    auto &string_programs = plan.stage_string_programs[prepared_index];
    if (string_programs.size() != runtime.string_bools.size()) {
        throw InternalException(
            "native evaluate string program arity differs from runtime");
    }
    for (idx_t index = 0; index < runtime.string_bools.size(); ++index) {
        if (!string_programs[index]) {
            throw InternalException(
                "native evaluate string program is unavailable");
        }
        const auto &spec = runtime.string_bools[index];
        const auto output = plan.aggregate_backend->ApplyStringFilterAppendBool(
            *string_programs[index], batch,
            resident_slots.Require(spec.input_slot, "evaluate string input"));
        resident_slots.Assign(spec.output_slot, output,
                              "evaluate string output");
    }

    auto &expression_program =
        plan.stage_expression_programs[prepared_index];
    if (expression_program) {
        auto outputs = plan.aggregate_backend->ApplyExpression(
            *expression_program, batch,
            resident_slots.RequireAll(runtime.expression_input_slots,
                                      "evaluate expression input"),
            runtime.expression_output_slots.size());
        if (outputs.size() != runtime.expression_output_slots.size()) {
            throw InternalException(
                "native evaluate expression output arity differs");
        }
        for (idx_t index = 0; index < outputs.size(); ++index) {
            resident_slots.Assign(runtime.expression_output_slots[index],
                                  outputs[index],
                                  "evaluate expression output");
        }
    } else if (!runtime.expression_instructions.empty()) {
        throw InternalException(
            "native evaluate instructions have no prepared program");
    }

    if (graph_spec.intersect_selection) {
        if (!runtime.intersect_selection ||
            runtime.predicate_slot != graph_spec.predicate_slot) {
            throw InternalException(
                "native evaluate selection contract differs from graph");
        }
        plan.aggregate_backend->IntersectBatchSelectionBool(
            batch, resident_slots.Require(graph_spec.predicate_slot,
                                          "evaluate predicate"));
    } else if (runtime.intersect_selection) {
        throw InternalException(
            "native evaluate runtime unexpectedly intersects selection");
    }
}

bool CanApplyStringPredicateLut(const NativeStringFilterSpec &filter) {
    if (filter.kind == TQEX_STRING_PREDICATE_EQ ||
        filter.kind == TQEX_STRING_PREDICATE_NE) {
        return true;
    }
    if (filter.kind != TQEX_STRING_PREDICATE_LIKE) {
        return false;
    }
    switch (filter.like_kind) {
    case TQEX_STRING_LIKE_EXACT:
    case TQEX_STRING_LIKE_PREFIX:
    case TQEX_STRING_LIKE_SUFFIX:
    case TQEX_STRING_LIKE_CONTAINS:
    case TQEX_STRING_LIKE_ORDERED_SEGMENTS:
        return true;
    default:
        return false;
    }
}

void RecordNumericFilterGraphProfile(const NativePlan &plan,
                                    TqexExecutionSourceState &state) {
    if (state.numeric_filter_graph_hits == 0) return;
    const auto all_hit = state.numeric_filter_graph_hits == state.numeric_filter_graph_attempts;
    state.hook_state_ref->RecordCudaGraph(
        plan.cuda_graph_policy, true, all_hit, all_hit, state.numeric_filter_graph_replays,
        all_hit ? "NUMERIC_FILTER_GRAPH_REPLAY" : "MIXED_NUMERIC_FILTER_GRAPH_REPLAY");
    if (state.resident_cache_entry) {
        idx_t bytes = state.resident_cache_entry->byte_size;
        for (const auto &cached : state.resident_cache_entry->batches) {
            if (cached.numeric_filter_graph) bytes += cached.numeric_filter_graph->Bytes();
        }
        state.hook_state_ref->RecordAggregateBatchCache(true, bytes);
    }
}

bool TryApplyResidentNumericFilterGraph(const NativePlan &plan,
                                       TqexExecutionSourceState &state,
                                       tqex_batch_state *batch,
                                       const vector<int32_t> &resident_slots,
                                       CachedResidentBatch *cached,
                                       bool publish_profile) {
    if (!cached || !state.resident_cache_hit || !state.resident_cache_entry ||
        cached->batch != batch || !plan.filter_program || plan.fused_expression_program ||
        plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
        state.grouped_topn_pipeline_qualification.eligible) {
        return false;
    }
    // A cached input lease bounds all raw source storage. Repeated predicate
    // mappings conservatively repeat that bound, matching native alias charges.
    idx_t multiplicity = 1;
    for (auto source : plan.filter_input_indices) {
        if (source >= resident_slots.size()) return false;
        idx_t count = 0;
        for (auto other : plan.filter_input_indices) {
            if (other < resident_slots.size() && resident_slots[other] == resident_slots[source]) ++count;
        }
        multiplicity = std::max(multiplicity, count);
    }
    if (cached->byte_size > std::numeric_limits<idx_t>::max() / multiplicity) return false;
    ++state.numeric_filter_graph_attempts;
    const auto applied = TryApplyCachedNumericFilterGraph(
        plan, batch, resident_slots, cached->raw_column_count, cached->row_count,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(batch)), cached->byte_size * multiplicity,
        *state.varchar_dictionary_ledger, cached->numeric_filter_graph);
    if (applied) {
        ++state.numeric_filter_graph_hits;
        state.numeric_filter_graph_replays = std::max(
            state.numeric_filter_graph_replays, cached->numeric_filter_graph->replay_count);
    }
    if (publish_profile) RecordNumericFilterGraphProfile(plan, state);
    return applied;
}

void ApplyPreparedScalarPrograms(const NativePlan &plan,
                                 TqexExecutionSourceState &state,
                                 tqex_batch_state *batch,
                                 vector<int32_t> &resident_slots,
                                 CachedResidentBatch *cached = nullptr,
                                 bool publish_filter_graph = true,
                                 bool apply_row_expressions = true) {
    if (!apply_row_expressions && plan.fused_expression_program) {
        throw InternalException("native prepared key producer cannot skip a fused predicate/expression program");
    }
    vector<int32_t> filter_slots;
    filter_slots.reserve(plan.filter_input_indices.size());
    for (auto index : plan.filter_input_indices) {
        if (index >= resident_slots.size() || resident_slots[index] < 0) {
            throw InternalException("native scalar program is missing filter input %llu", index);
        }
        filter_slots.push_back(resident_slots[index]);
    }

    vector<int32_t> expression_input_slots;
    if (apply_row_expressions) {
        expression_input_slots.reserve(plan.expression_input_indices.size());
        for (auto index : plan.expression_input_indices) {
            if (index >= resident_slots.size() || resident_slots[index] < 0) {
                throw InternalException("native scalar program is missing expression input %llu", index);
            }
            expression_input_slots.push_back(resident_slots[index]);
        }
    }

    if (plan.fused_expression_program) {
        auto output_slots = plan.aggregate_backend->ApplyFusedExpression(
            *plan.fused_expression_program, batch, filter_slots, expression_input_slots,
            plan.expression_output_indices.size());
        for (idx_t output = 0; output < output_slots.size(); ++output) {
            resident_slots[plan.expression_output_indices[output]] = output_slots[output];
        }
        return;
    }

    if (plan.filter_program && !TryApplyResidentNumericFilterGraph(
            plan, state, batch, resident_slots, cached, publish_filter_graph)) {
        plan.aggregate_backend->ApplyFilter(*plan.filter_program, batch, filter_slots);
    }
    // Pushed string predicates have already been executed by the table scan.
    // Re-running them would only repeat work and, when the raw column was
    // dropped above, would reference a slot that no longer exists.
    const auto apply_string_filters = !ScanFiltersPushed(plan);
    for (idx_t filter = 0;
         apply_string_filters && filter < plan.string_filter_programs.size();
         ++filter) {
        const auto &filter_spec = plan.string_filters[filter];
        const auto input_index = filter_spec.input_index;
        const auto *dictionary =
            CanApplyStringPredicateLut(filter_spec)
                ? state.WarmVarcharDictionaryRequest(input_index)
                : nullptr;
        if (dictionary) {
            (void)plan.aggregate_backend->ApplyStringFilterWithDictionary(
                *plan.string_filter_programs[filter],
                *dictionary->handle.Program(), batch,
                resident_slots[input_index],
                NativeVarcharPredicateLutCacheBytes());
        } else {
            plan.aggregate_backend->ApplyStringFilter(
                *plan.string_filter_programs[filter], batch,
                resident_slots[input_index]);
        }
    }
    if (plan.expression_program && apply_row_expressions) {
        auto output_slots = plan.aggregate_backend->ApplyExpression(
            *plan.expression_program, batch, expression_input_slots,
            plan.expression_output_indices.size());
        for (idx_t output = 0; output < output_slots.size(); ++output) {
            resident_slots[plan.expression_output_indices[output]] = output_slots[output];
        }
    }
}

void ApplyPreparedFiltersOnly(const NativePlan &plan,
                              TqexExecutionSourceState &state,
                              tqex_batch_state *batch,
                              vector<int32_t> &resident_slots,
                              CachedResidentBatch *cached = nullptr,
                              bool publish_filter_graph = true) {
    // A required fused program owns both the predicate and date_trunc output;
    // execute it for the predicate side effect, then deliberately ignore its
    // derived slot. AUTO/OFF keep the filter program independent and avoid
    // materializing the minute column before the temporal one-shot.
    if (plan.fused_expression_program) {
        ApplyPreparedScalarPrograms(plan, state, batch, resident_slots, cached, publish_filter_graph);
        return;
    }
    if (!plan.string_filters.empty() ||
        !plan.string_filter_programs.empty()) {
        throw InternalException(
            "native temporal count-once predicate replay does not accept string filters");
    }
    vector<int32_t> filter_slots;
    filter_slots.reserve(plan.filter_input_indices.size());
    for (auto index : plan.filter_input_indices) {
        if (index >= resident_slots.size() || resident_slots[index] < 0) {
            throw InternalException(
                "native temporal count-once is missing filter input %llu",
                index);
        }
        filter_slots.push_back(resident_slots[index]);
    }
    if (plan.filter_program && !TryApplyResidentNumericFilterGraph(
            plan, state, batch, resident_slots, cached, publish_filter_graph)) {
        plan.aggregate_backend->ApplyFilter(
            *plan.filter_program, batch, filter_slots);
    }
}

void ApplyPreparedStringTransforms(const NativePlan &plan,
                                   TqexExecutionSourceState &state,
                                   tqex_batch_state *batch,
                                   vector<int32_t> &resident_slots) {
    if (plan.string_transforms.size() !=
        plan.string_transform_programs.size()) {
        throw InternalException(
            "native string transform spec/program arity is inconsistent");
    }
    for (idx_t transform_index = 0;
         transform_index < plan.string_transforms.size(); transform_index++) {
        const auto &transform = plan.string_transforms[transform_index];
        const auto &program = plan.string_transform_programs[transform_index];
        if (!program || program->Kind() != transform.kind ||
            program->OutputScalarType() != transform.output_scalar_type) {
            throw InternalException(
                "native resident string transform program contract is invalid");
        }
        if (transform.input_index >= resident_slots.size() ||
            resident_slots[transform.input_index] < 0) {
            throw InternalException(
                "native resident string transform input %llu is unavailable in %llu runtime slots (slot=%d)",
                transform.input_index, resident_slots.size(),
                transform.input_index < resident_slots.size()
                    ? resident_slots[transform.input_index]
                    : -1);
        }
        if (transform.output_index >= resident_slots.size() ||
            resident_slots[transform.output_index] >= 0) {
            throw InternalException(
                "native resident string transform output slot is already occupied");
        }
        const auto *warm_dictionary =
            state.WarmVarcharDictionaryRequest(transform.input_index);
        // A request that is still building has no usable handle yet. The
        // build run keeps the raw VARCHAR payload, so evaluate the transform
        // from raw bytes; later runs attach the finished dictionary and can
        // use its category LUT.
        //
        // AVG(length(...)) and URL host-extract transforms hit this on their
        // first warmup: calling the dictionary LUT evaluator with an unfinished
        // handle failed with "LUT unavailable and raw payload unavailable".
        // The handle check keeps the build run on raw bytes and lets later
        // runs switch to the category LUT.
        const bool dictionary_ready =
            warm_dictionary && warm_dictionary->handle.Valid();
        const auto category_length =
            transform.kind ==
                TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH &&
            dictionary_ready &&
            warm_dictionary->request.category_transform_only &&
            !warm_dictionary->request.requires_raw_varchar;
        const auto dictionary_transform = dictionary_ready &&
            (transform.kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH ||
             transform.kind == TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT);
        if (dictionary_transform) {
            auto evaluated =
                plan.aggregate_backend
                    ->EvaluateStringTransformDictionaryBatch(
                        *program, *warm_dictionary->handle.Program(), batch,
                        resident_slots[transform.input_index],
                        NativeVarcharTransformLutCacheBytes());
            if (category_length && !evaluated.used_dictionary_lut) {
                throw ExecutorException(
                    "warm authoritative UTF8 length transform did not use its category LUT");
            }
            resident_slots[transform.output_index] =
                evaluated.output_slot;
        } else {
            resident_slots[transform.output_index] =
                plan.aggregate_backend->EvaluateStringTransformBatch(
                    *program, batch,
                    resident_slots[transform.input_index]);
        }
    }
}

void ApplyPreparedStringCase(const NativePlan &plan,
                             TqexExecutionSourceState &state,
                             tqex_batch_state *batch,
                             vector<int32_t> &resident_slots,
                             shared_ptr<NativeExactCodeDomain> *order_domain = nullptr,
                             CachedResidentBatch *cached = nullptr) {
    if (order_domain) {
        order_domain->reset();
    }
    if (static_cast<bool>(plan.string_case) !=
        static_cast<bool>(plan.string_case_program)) {
        throw InternalException(
            "native string CASE spec/program state is inconsistent");
    }
    if (!plan.string_case) {
        return;
    }
    const auto &spec = *plan.string_case;
    const idx_t inputs[] = {spec.cond_left_input_index,
                            spec.cond_right_input_index,
                            spec.source_input_index,
                            spec.condition_output_index};
    for (auto input : inputs) {
        if (input >= resident_slots.size() || resident_slots[input] < 0) {
            throw InternalException(
                "native string CASE logical input %llu has no resident physical slot",
                input);
        }
    }
    if (spec.output_index >= resident_slots.size() ||
        resident_slots[spec.output_index] >= 0) {
        throw InternalException(
            "native string CASE logical output slot is invalid or occupied");
    }
    if (state.grouped_string_case_dictionary_enabled) {
        const auto *runtime = state.WarmVarcharDictionaryRequest(
            spec.source_input_index);
        if (!runtime || !runtime->handle.Valid() ||
            !runtime->request.category_case_only ||
            !state.CanOmitVarcharRaw(plan, runtime->request)) {
            throw InternalException(
                "warm dictionary CASE lost its authoritative source");
        }
        if (!state.grouped_string_case_dictionary_result) {
            if (cached && state.resident_cache_hit && state.resident_cache_entry &&
                state.resident_cache_entry->complete && state.resident_cache_entry->batches.size() == 1 &&
                cached == &state.resident_cache_entry->batches[0] && cached->batch == batch) {
                string category_cache_reason;
                // The alias returned by the helper owns the payload lease and
                // matching source registry handle, not just native tensors.
                state.grouped_string_case_dictionary_result = TryGetCachedStringCaseCategoryPayload(
                    plan.aggregate_backend, *plan.string_case_program, runtime->handle,
                    state.resident_cache_entry->pinned_dictionaries, batch,
                    resident_slots[spec.source_input_index], *state.varchar_dictionary_ledger,
                    cached->string_case_category_cache, category_cache_reason);
            }
            if (!state.grouped_string_case_dictionary_result) {
                // Cold execution and an optional cache admission miss retain
                // the established query-local preparation/error behavior.
                state.grouped_string_case_dictionary_result =
                    plan.aggregate_backend->PrepareStringCaseDictionaryResult(
                        *plan.string_case_program, runtime->handle.Program(),
                        batch, resident_slots[spec.source_input_index], "",
                        NativeStringCaseDictionaryResultBytes());
            }
        }
        resident_slots[spec.output_index] =
            plan.aggregate_backend->ApplyStringCaseDictionaryCodes(
                *state.grouped_string_case_dictionary_result, batch,
                resident_slots[spec.condition_output_index],
                resident_slots[spec.source_input_index],
                state.grouped_multi_key_count_once_enabled && !plan.grouped_unordered_limit &&
                    state.multi_key_count_once_qualification.shape.distinct_value_source == DConstants::INVALID_INDEX
                    ? order_domain : nullptr);
        return;
    }
    // Cold and older-library execution retains the established exact raw
    // VARCHAR CASE. Preserve the logical-to-physical appended-slot mapping.
    resident_slots[spec.output_index] =
        plan.aggregate_backend->EvaluateStringCaseBatch(
            *plan.string_case_program, batch,
            resident_slots[spec.cond_left_input_index],
            resident_slots[spec.cond_right_input_index],
            resident_slots[spec.source_input_index]);
}

NativeMultiKeyCountOnceView ExecuteMultiKeyCountWindow(
    const NativePlan &plan, const TqexExecutionSourceState &state,
    const tqex_batch_state *batch, const vector<int32_t> &slots,
    CachedResidentBatch *cached = nullptr,
    shared_ptr<NativeExactCodeDomain> case_order_domain = nullptr) {
    auto spec = state.multi_key_count_once_qualification.spec;
    const auto &shape = state.multi_key_count_once_qualification.shape;
    const auto require_slot = [&](idx_t source) {
        if (source >= slots.size() || slots[source] < 0) {
            throw InternalException("native multi-key COUNT input slot is unavailable");
        }
        return slots[source];
    };
    for (idx_t key = 0; key < shape.key_count; ++key) {
        spec.keys[key].slot = require_slot(shape.key_sources[key]);
    }
    vector<shared_ptr<NativeExactCodeDomain>> code_domains;
    if (case_order_domain) {
        if (!plan.string_case || plan.grouped_unordered_limit ||
            shape.distinct_value_source != DConstants::INVALID_INDEX) {
            throw InternalException("CASE order domain reached an incompatible grouping");
        }
        code_domains.resize(shape.key_count);
        bool bound = false;
        for (idx_t key = 0; key < shape.key_count; ++key) {
            if (shape.key_sources[key] == plan.string_case->output_index) {
                code_domains[key] = case_order_domain;
                bound = true;
            }
        }
        if (!bound) {
            throw InternalException("CASE order domain has no matching grouping key");
        }
    }
    tqex_multi_key_count_once_key value {};
    if (shape.distinct_value_source != DConstants::INVALID_INDEX) {
        value.slot = require_slot(shape.distinct_value_source);
        value.scalar_type = shape.distinct_value_scalar_type;
        return plan.aggregate_backend->ExportMultiKeyCountOnce(
            batch, spec, &value, nullptr, plan.grouped_unordered_limit);
    }
    if (cached) {
        const auto ranks = PrepareCachedNumericOrderRanks(
            *plan.aggregate_backend, batch, cached->row_count, cached->raw_column_count,
            spec, *state.varchar_dictionary_ledger, cached->numeric_order_ranks);
        if (cached->numeric_order_ranks || cached->string_case_category_cache) {
            const auto numeric_bytes = cached->numeric_order_ranks ? cached->numeric_order_ranks->Bytes() : 0;
            // A reused category domain is a valid owned-zero cache hit. Its
            // source dictionary/mirror is already charged by the registry.
            const auto category_bytes = cached->string_case_category_cache ? cached->string_case_category_cache->OwnedBytes() : 0;
            state.hook_state_ref->RecordAggregateBatchCache(
                true, state.resident_cache_entry->byte_size + numeric_bytes + category_bytes);
        }
        return plan.aggregate_backend->ExportMultiKeyCountOnce(
            batch, spec, nullptr, &ranks, plan.grouped_unordered_limit,
            code_domains.empty() ? nullptr : &code_domains);
    }
    return plan.aggregate_backend->ExportMultiKeyCountOnce(
        batch, spec, nullptr, nullptr, plan.grouped_unordered_limit,
        code_domains.empty() ? nullptr : &code_domains);
}

constexpr idx_t NATIVE_SCAN_MORSEL_ROWS = 2ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_STAGE_SCAN_MORSEL_ROWS = 8ULL * 1024ULL * 1024ULL;
// Numeric group discovery has no string-byte guard and its resident merge is
// linear in the discovered domain, so a larger row target amortizes the merge
// and per-morsel selection work. The value is tuned so the growing domain
// still fits comfortably beside the scan's host and device buffers.
constexpr idx_t NATIVE_GROUPED_NUMERIC_MORSEL_ROWS =
    4ULL * 1024ULL * 1024ULL;
// Raw composite VARCHAR grouping can replay a multi-morsel resident input, so
// admit a bounded TPC-H-sized table instead of the single-morsel numeric cap.
constexpr idx_t NATIVE_GROUPED_RESIDENT_MAX_ROWS = 16ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_ORDERED_STRING_MORSEL_ROWS =
    2ULL * 1024ULL * 1024ULL;
// Parallel scan workers accumulate this many rows before handing a batch to
// the consumer, so a morsel can overshoot its row target by one batch.
constexpr idx_t NATIVE_PARALLEL_SCAN_BATCH_ROWS = 32ULL * 1024ULL;
constexpr idx_t NATIVE_STRING_MORSEL_BYTES = 64ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_JOIN_BUILD_MAX_ROWS = 4ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS = 4096;
constexpr idx_t NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS = 4096;

bool CanUseGroupedUniqueCount(const NativePlan &plan) {
    const auto key_count =
        plan.grouped_keys.empty() ? idx_t(1) : plan.grouped_keys.size();
    const auto aggregate_source = key_count +
                                  plan.grouped_affine_outputs.size() +
                                  plan.grouped_literal_outputs.size();
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || plan.grouped_keys.size() > 1 ||
        !plan.grouped_literal_outputs.empty() ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        plan.grouped_aggregates.size() != 1 ||
        plan.grouped_aggregates[0].backend_spec.kind !=
            TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        plan.grouped_aggregates[0].string_min ||
        plan.grouped_output_sources.size() != aggregate_source + 1 ||
        plan.grouped_order_sources.size() != 1 ||
        plan.grouped_order_sources[0] != aggregate_source ||
        plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1) {
        return false;
    }
    vector<bool> seen(aggregate_source + 1, false);
    for (const auto source : plan.grouped_output_sources) {
        if (source > aggregate_source || seen[source]) {
            return false;
        }
        seen[source] = true;
    }
    if (std::any_of(seen.begin(), seen.end(), [](bool value) {
            return !value;
        })) {
        return false;
    }
    for (const auto &output : plan.grouped_affine_outputs) {
        if (output.base_key_index != 0 ||
            output.result_type !=
                (plan.grouped_keys.empty()
                     ? plan.grouped_group_key_type
                     : plan.grouped_keys[0].logical_type)) {
            return false;
        }
    }
    const auto key_type =
        plan.grouped_keys.empty() ? plan.grouped_group_key_type.id()
                                  : plan.grouped_keys[0].logical_type.id();
    if (key_type != LogicalTypeId::TINYINT &&
        key_type != LogicalTypeId::SMALLINT &&
        key_type != LogicalTypeId::INTEGER &&
        key_type != LogicalTypeId::BIGINT && key_type != LogicalTypeId::DATE &&
        key_type != LogicalTypeId::TIMESTAMP) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
           bind.table.GetStorage().GetTotalRows() <=
               NATIVE_SCAN_MORSEL_ROWS;
}

bool CanUseGroupedDistinctOnce(const NativePlan &plan) {
    const auto aggregate_source =
        (plan.grouped_keys.empty() ? 1 : plan.grouped_keys.size()) +
        plan.grouped_literal_outputs.size();
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || plan.grouped_keys.size() > 1 ||
        !plan.grouped_affine_outputs.empty() ||
        !plan.grouped_literal_outputs.empty() ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        plan.grouped_aggregates.size() != 1 ||
        plan.grouped_aggregates[0].backend_spec.kind !=
            TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT ||
        plan.grouped_aggregates[0].string_min ||
        plan.grouped_aggregates[0].backend_spec.input_index < 0 ||
        (plan.grouped_aggregates[0].backend_spec.scalar_type !=
             TQEX_GROUPED_AGGREGATE_SCALAR_INT32 &&
         plan.grouped_aggregates[0].backend_spec.scalar_type !=
             TQEX_GROUPED_AGGREGATE_SCALAR_INT64) ||
        plan.grouped_output_sources.size() != 2 ||
        plan.grouped_output_sources[0] != 0 ||
        plan.grouped_output_sources[1] != aggregate_source ||
        plan.grouped_order_sources.size() != 1 ||
        plan.grouped_order_sources[0] != aggregate_source ||
        plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_limit <= 0 || plan.grouped_offset < 0) {
        return false;
    }
    const auto key_type =
        plan.grouped_keys.empty() ? plan.grouped_group_key_type.id()
                                  : plan.grouped_keys[0].logical_type.id();
    if (key_type != LogicalTypeId::TINYINT &&
        key_type != LogicalTypeId::SMALLINT &&
        key_type != LogicalTypeId::INTEGER &&
        key_type != LogicalTypeId::BIGINT && key_type != LogicalTypeId::DATE &&
        key_type != LogicalTypeId::TIMESTAMP) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
           bind.table.GetStorage().GetTotalRows() <=
               NATIVE_SCAN_MORSEL_ROWS;
}

bool HasLengthOnlyCategoryTransforms(const NativePlan &plan) {
    if (plan.string_transforms.empty()) {
        return false;
    }
    for (const auto &transform : plan.string_transforms) {
        if (transform.kind !=
            TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) {
            return false;
        }
        const auto request = std::find_if(
            plan.varchar_dictionary_requests.begin(),
            plan.varchar_dictionary_requests.end(),
            [&](const NativeVarcharDictionaryRequest &candidate) {
                return candidate.scan_kind ==
                           NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                       candidate.output_source == transform.input_index &&
                       candidate.category_transform_only &&
                       !candidate.requires_raw_varchar;
            });
        if (request == plan.varchar_dictionary_requests.end()) {
            return false;
        }
    }
    return true;
}

bool CanUseOrderedPersistentResidentCache(const NativePlan &plan) {
    if (ScanFiltersPushed(plan) || !CanUseOrderedPersistentTopN(plan) || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        !plan.aggregate_backend->SupportsRowTopNDictionaryBinding() ||
        !plan.expression_instructions.empty() || plan.expression_program ||
        plan.fused_expression_program || !plan.string_transforms.empty() ||
        plan.string_case || plan.varchar_dictionary_requests.empty()) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
           bind.table.GetStorage().GetTotalRows() <=
               NATIVE_ORDERED_STRING_MORSEL_ROWS;
}

bool CanUseFilteredResidentCache(const NativePlan &plan) {
    if (ScanFiltersPushed(plan) ||
        plan.kind != NativePlanKind::FILTERED_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        !plan.expression_instructions.empty() || !plan.string_filters.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        !plan.varchar_dictionary_requests.empty() ||
        plan.filtered_output_sources.empty()) {
        return false;
    }
    for (const auto &type : plan.scan->output_types) {
        int32_t scalar_type = 0;
        if (!TryMapBatchScalarType(type, scalar_type) ||
            scalar_type == TQEX_BATCH_SCALAR_STRING) {
            return false;
        }
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
           bind.table.GetStorage().GetTotalRows() <= NATIVE_SCAN_MORSEL_ROWS;
}

bool CanUseOrderedResidentCache(const NativePlan &plan) {
    if (ScanFiltersPushed(plan)) {
        return false;
    }
    if (CanUseOrderedPersistentResidentCache(plan)) {
        return true;
    }
    if (plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN ||
        !plan.ordered_late_materialized || !plan.scan || !plan.scan->bind_data ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        !plan.expression_instructions.empty() || !plan.string_transforms.empty() ||
        plan.string_case || plan.ordered_sort_keys.size() != 1 ||
        plan.ordered_output_sources.size() != 1 ||
        plan.ordered_limit <= 0 || plan.ordered_limit > 10000 ||
        plan.ordered_offset < 0 || plan.ordered_offset > 10000) {
        return false;
    }
    if (!CanUseOrderedBoundedNumericTopN(plan)) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
        bind.table.GetStorage().GetTotalRows() <= NATIVE_SCAN_MORSEL_ROWS;
}

bool CanReplayGroupedStringMin(const NativePlan &plan) {
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 || plan.string_case ||
        !plan.expression_instructions.empty() || plan.grouped_keys.size() > 1 ||
        plan.varchar_dictionary_requests.empty()) {
        return false;
    }
    bool string_min = false;
    for (const auto &aggregate : plan.grouped_aggregates) {
        string_min |= aggregate.string_min;
    }
    for (const auto &transform : plan.string_transforms) {
        if (transform.kind != TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH &&
            transform.kind != TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT) {
            return false;
        }
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return string_min && bind.table.IsDuckTable() &&
        bind.table.GetStorage().GetTotalRows() <= NATIVE_SCAN_MORSEL_ROWS;
}

bool CanUseGroupedResidentCache(const NativePlan &plan, string *reason) {
    if (ScanFiltersPushed(plan)) {
        if (reason) *reason = "SCAN_FILTER_PUSHDOWN";
        return false;
    }
    if (reason) *reason = "ELIGIBLE";
    const auto reject = [&](const char *detail) {
        if (reason) *reason = detail;
        return false;
    };
    if (CanReplayGroupedStringMin(plan)) {
        return true;
    }
    NativeMultiKeyCountOnceShape multi_shape;
    NativePreparedMultiCountWindowShape prepared_multi_shape;
    NativePreparedMultiDistinctWindowShape prepared_multi_distinct_shape;
    string multi_reason;
    // The prepared raw-key consumer also validates output permutations. Keep
    // all common storage/filter/domain admission below, including the outer
    // read-only/autocommit/root checks, instead of tying VARCHAR residency to
    // the legacy one-shot consumer's identity-output requirement.
    const auto multi_key_cache =
        (plan.multi_key_count_once_capable &&
         TryGetNativeMultiKeyCountOnceShape(plan, multi_shape, multi_reason)) ||
        TryGetPreparedMultiCountWindowShape(plan, prepared_multi_shape, false) ||
        TryGetPreparedMultiDistinctWindowShape(plan, prepared_multi_distinct_shape, false);
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        (plan.string_case && !multi_key_cache) ||
        (!plan.string_transforms.empty() &&
         !HasLengthOnlyCategoryTransforms(plan))) {
        return reject("SCAN_OR_TRANSFORM_SHAPE");
    }
    NativeTemporalMinuteCountShape temporal_shape;
    string temporal_reason;
    const auto temporal_minute_cache =
        plan.temporal_minute_count_capable &&
        TryGetNativeTemporalMinuteCountShape(
            plan, temporal_shape, temporal_reason);
    if (!plan.expression_instructions.empty() && !temporal_minute_cache &&
        !multi_key_cache && !plan.string_transforms.empty()) {
        return reject("DERIVED_EXPRESSION_WITHOUT_RESIDENT_CONSUMER");
    }
    if (plan.grouped_dictionary_count_once_eligible ||
        plan.grouped_dictionary_distinct_once_eligible) {
        if (plan.varchar_dictionary_requests.size() != 1 ||
            !plan.varchar_dictionary_requests[0].selected_decode_only ||
            plan.varchar_dictionary_requests[0].requires_raw_varchar) {
            return reject("DICTIONARY_COUNT_REQUEST_SHAPE");
        }
        for (const auto &filter : plan.string_filters) {
            if (!CanApplyStringPredicateLut(filter) ||
                filter.input_index !=
                    plan.grouped_group_key_input_index) {
                return reject("DICTIONARY_COUNT_FILTER");
            }
        }
        auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
        return bind.table.IsDuckTable() &&
               bind.table.GetStorage().GetTotalRows() <=
                   NATIVE_SCAN_MORSEL_ROWS;
    }
    for (const auto &key : plan.grouped_keys) {
        if (key.logical_type.id() == LogicalTypeId::VARCHAR &&
            !multi_key_cache && (!plan.string_transforms.empty() ||
                                 plan.string_case ||
                                 !plan.string_filters.empty())) {
            return reject("VARCHAR_KEY_WITHOUT_RESIDENT_CONSUMER");
        }
    }
    if (plan.grouped_keys.empty() &&
        plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
        return reject("LEGACY_VARCHAR_KEY");
    }
    for (const auto &aggregate : plan.grouped_aggregates) {
        if (aggregate.string_min ||
            (aggregate.backend_spec.input_index >= 0 &&
             NumericCast<idx_t>(aggregate.backend_spec.input_index) <
                 plan.scan->output_types.size() &&
             plan.scan->output_types[NumericCast<idx_t>(
                aggregate.backend_spec.input_index)].id() ==
                 LogicalTypeId::VARCHAR)) {
            return reject("RAW_VARCHAR_AGGREGATE_OR_STRING_MIN");
        }
    }
    if (!plan.string_filters.empty()) {
        if (plan.varchar_dictionary_requests.empty()) {
            return reject("STRING_FILTER_WITHOUT_DICTIONARY");
        }
        for (const auto &filter : plan.string_filters) {
            if (!CanApplyStringPredicateLut(filter)) {
                return reject("STRING_FILTER_NOT_LUT_CAPABLE");
            }
            const auto request = std::find_if(
                plan.varchar_dictionary_requests.begin(),
                plan.varchar_dictionary_requests.end(),
                [&](const NativeVarcharDictionaryRequest &candidate) {
                    return candidate.scan_kind ==
                               NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                           candidate.output_source == filter.input_index &&
                           !candidate.requires_raw_varchar;
                });
            if (request == plan.varchar_dictionary_requests.end()) {
                return reject("STRING_FILTER_DICTIONARY_COVERAGE");
            }
        }
        for (const auto &request : plan.varchar_dictionary_requests) {
            if (request.requires_raw_varchar) {
                return reject("STRING_FILTER_REQUIRES_RAW_VARCHAR");
            }
        }
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    const auto resident_row_cap =
        plan.requires_group_key_encoding && plan.grouped_keys.size() > 1 &&
                std::any_of(plan.grouped_keys.begin(), plan.grouped_keys.end(),
                            [](const NativeGroupedKeySpec &key) {
                                return key.logical_type.id() ==
                                       LogicalTypeId::VARCHAR;
                            })
            ? NATIVE_GROUPED_RESIDENT_MAX_ROWS
            : NATIVE_SCAN_MORSEL_ROWS;
    if (!bind.table.IsDuckTable() ||
        bind.table.GetStorage().GetTotalRows() > resident_row_cap) {
        return reject("BASE_TABLE_OR_ROW_CAP");
    }
    return true;
}

bool PlanRequiresStringColumns(const NativePlan &plan) {
    if (plan.string_case) {
        return true;
    }
    if (!plan.string_transforms.empty()) {
        return true;
    }
    for (auto &key : plan.grouped_keys) {
        if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    if (plan.requires_group_key_encoding &&
        plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    if (!plan.string_filters.empty()) {
        return true;
    }
    for (auto &key : plan.ordered_sort_keys) {
        if (key.type.id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    for (auto output_index : plan.ordered_output_sources) {
        if (output_index < plan.scan->output_types.size() &&
            plan.scan->output_types[output_index].id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    for (auto &aggregate : plan.aggregates) {
        if (aggregate.string_distinct) {
            return true;
        }
    }
    for (auto &aggregate : plan.grouped_aggregates) {
        if (aggregate.string_min) {
            return true;
        }
    }
    for (idx_t output_index = 0; output_index < plan.filtered_output_sources.size();
         output_index++) {
        if (output_index < plan.types.size() &&
            plan.types[output_index].id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    return false;
}

// Returns true when a scan column feeds any consumer other than the pushed
// string predicates. When every pushed predicate is already executed by the
// table scan, a VARCHAR column that only served such a predicate can be
// dropped from the host/GPU morsel instead of copying its payload.
bool ColumnNeededOutsidePushedStringFilters(const NativePlan &plan,
                                            idx_t column) {
    if (plan.grouped_group_key_input_index == column) {
        return true;
    }
    if (plan.requires_group_key_encoding) {
        for (const auto &key : plan.grouped_keys) {
            if (key.runtime_source_index == column) {
                return true;
            }
        }
    }
    for (const auto &aggregate : plan.aggregates) {
        if (aggregate.backend_spec.input_index >= 0 &&
            NumericCast<idx_t>(aggregate.backend_spec.input_index) == column) {
            return true;
        }
        if (aggregate.decimal_rhs_input_index >= 0 &&
            NumericCast<idx_t>(aggregate.decimal_rhs_input_index) == column) {
            return true;
        }
    }
    for (const auto &aggregate : plan.grouped_aggregates) {
        if (aggregate.runtime_input_index == column) {
            return true;
        }
        if (aggregate.backend_spec.input_index >= 0 &&
            NumericCast<idx_t>(aggregate.backend_spec.input_index) == column) {
            return true;
        }
    }
    for (auto input : plan.expression_input_indices) {
        if (input == column) {
            return true;
        }
    }
    for (const auto &transform : plan.string_transforms) {
        if (transform.input_index == column) {
            return true;
        }
    }
    if (plan.string_case) {
        const auto &string_case = *plan.string_case;
        if (string_case.cond_left_input_index == column ||
            string_case.cond_right_input_index == column ||
            string_case.source_input_index == column) {
            return true;
        }
    }
    for (const auto &key : plan.ordered_sort_keys) {
        if (key.source_index == column) {
            return true;
        }
    }
    for (auto source : plan.ordered_output_sources) {
        if (source == column) {
            return true;
        }
    }
    for (auto source : plan.filtered_output_sources) {
        if (source == column) {
            return true;
        }
    }
    if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.linear_input_index == column) {
        return true;
    }
    return false;
}

bool ColumnHasPushedStringFilter(const NativePlan &plan, idx_t column) {
    for (const auto &filter : plan.string_filters) {
        if (filter.input_index == column) {
            return true;
        }
    }
    return false;
}

void OmitPushedStringFilterOnlyColumns(const NativePlan &plan,
                                       vector<NativeHostColumnBuffer> &columns,
                                       vector<bool> &omit_raw_varchar) {
    if (!ScanFiltersPushed(plan)) {
        return;
    }
    for (idx_t column = 0; column < columns.size(); ++column) {
        if (!columns[column].Active() ||
            columns[column].ScalarType() != TQEX_BATCH_SCALAR_STRING) {
            continue;
        }
        if (ColumnHasPushedStringFilter(plan, column) &&
            !ColumnNeededOutsidePushedStringFilters(plan, column)) {
            omit_raw_varchar[column] = true;
        }
    }
}

idx_t GroupedScanTargetRows(const NativePlan &plan) {
    // The 64 MiB string-byte guard below already bounds a morsel, so a fixed
    // 64K-row cap only multiplies launch and merge overhead. Let larger row
    // targets reach the byte guard, which flushes earlier for wide payloads
    // such as URL and keeps grouping work amortized for short keys such as
    // SearchPhrase.
    if (plan.requires_group_key_encoding) {
        if (!plan.grouped_keys.empty()) {
            for (auto &key : plan.grouped_keys) {
                if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
                    return NATIVE_STAGE_SCAN_MORSEL_ROWS;
                }
            }
        } else if (plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
            return NATIVE_STAGE_SCAN_MORSEL_ROWS;
        }
        // Numeric group discovery merges each morsel's new codes into the
        // persistent sorted domain. A larger morsel cuts the number of merges
        // (and the total elements copied through the merge) without growing
        // the per-morsel payload beyond the numeric key and aggregate state.
        // High-cardinality 64-bit integer grouping motivates this sizing:
        // smaller morsels re-copied a growing 100M-element domain dozens of
        // times.
        return NATIVE_GROUPED_NUMERIC_MORSEL_ROWS;
    }
    return NATIVE_SCAN_MORSEL_ROWS;
}

idx_t ResidentUngroupedScanTargetRows(const NativePlan &plan) {
    if (CanUseFilteredResidentCache(plan)) {
        // Admission is bounded to one numeric morsel, including projections
        // that are not predicate inputs. Adoption accounts for host and GPU.
        return NATIVE_SCAN_MORSEL_ROWS;
    }
    if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN &&
        PlanRequiresStringColumns(plan)) {
        // Ordered VARCHAR plans retain only a bounded result window. Let the
        // existing 64 MiB string-byte guard decide whether a 2M-row morsel is
        // admissible instead of forcing sixteen 64K sorts on a 1M-row table.
        return NATIVE_ORDERED_STRING_MORSEL_ROWS;
    }
    if (!IsUngroupedResidentCacheShape(plan) ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        PlanRequiresStringColumns(plan)) {
        // String columns are bounded by WouldExceedStringBudget(), which
        // flushes on the actual UTF8 byte volume. Returning a fixed 64K-row
        // target here forced thousands of tiny native string-distinct and
        // transform batches for a 100M-row scan; the byte guard already
        // protects memory, so keep the regular morsel row target.
        return NATIVE_SCAN_MORSEL_ROWS;
    }

    vector<int32_t> scalar_types(plan.scan->output_types.size(), -1);
    for (const auto &aggregate : plan.aggregates) {
        if (aggregate.backend_spec.input_index >= 0) {
            scalar_types[NumericCast<idx_t>(
                aggregate.backend_spec.input_index)] =
                aggregate.string_distinct
                    ? TQEX_BATCH_SCALAR_STRING
                    : aggregate.backend_spec.scalar_type;
        }
        if (aggregate.decimal_rhs_input_index >= 0) {
            scalar_types[NumericCast<idx_t>(
                aggregate.decimal_rhs_input_index)] =
                TQEX_BATCH_SCALAR_INT64;
        }
    }
    for (idx_t input = 0; input < plan.filter_input_indices.size(); input++) {
        scalar_types[plan.filter_input_indices[input]] =
            plan.filter_input_scalar_types[input];
    }

    uint64_t resident_bytes_per_row = 1; // NativeBatch selection.
    for (auto scalar_type : scalar_types) {
        if (scalar_type < 0) {
            continue;
        }
        switch (scalar_type) {
        case TQEX_BATCH_SCALAR_INT32:
        case TQEX_BATCH_SCALAR_FLOAT32:
            resident_bytes_per_row += sizeof(int32_t);
            break;
        case TQEX_BATCH_SCALAR_INT64:
        case TQEX_BATCH_SCALAR_FLOAT64:
            resident_bytes_per_row += sizeof(int64_t);
            break;
        default:
            return NATIVE_SCAN_MORSEL_ROWS;
        }
        resident_bytes_per_row += 1; // Dense validity tensor.
    }

    // Eager ATen retains one boolean result per numeric filter clause. The
    // decimal update additionally materializes selection/validity masks,
    // selected operands, validation temporaries, affine RHS, product, and a
    // reduction workspace. Keep a conservative fixed allowance while still
    // letting resident numeric scans amortize launch overhead.
    const uint64_t filter_workspace_per_row = plan.filter_clauses.size() + 1;
    constexpr uint64_t DECIMAL_WORKSPACE_BYTES_PER_ROW = 128;
    const uint64_t live_bytes_per_row = resident_bytes_per_row +
                                        filter_workspace_per_row +
                                        DECIMAL_WORKSPACE_BYTES_PER_ROW;
    constexpr uint64_t ADAPTIVE_WORKING_SET_BYTES =
        2ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr idx_t MAX_RESIDENT_DECIMAL_MORSEL_ROWS = 16ULL * 1024ULL * 1024ULL;
    const auto budget_rows = NumericCast<idx_t>(
        ADAPTIVE_WORKING_SET_BYTES / std::max<uint64_t>(live_bytes_per_row, 1));
    return std::max<idx_t>(
        NATIVE_SCAN_MORSEL_ROWS,
        std::min<idx_t>(budget_rows, MAX_RESIDENT_DECIMAL_MORSEL_ROWS));
}

bool TryMapBatchScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        scalar_type = TQEX_BATCH_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        scalar_type = TQEX_BATCH_SCALAR_INT64;
        return true;
    case LogicalTypeId::FLOAT:
        scalar_type = TQEX_BATCH_SCALAR_FLOAT32;
        return true;
    case LogicalTypeId::DOUBLE:
        scalar_type = TQEX_BATCH_SCALAR_FLOAT64;
        return true;
    case LogicalTypeId::VARCHAR:
        scalar_type = TQEX_BATCH_SCALAR_STRING;
        return true;
    default:
        return false;
    }
}

struct NativeFilterClauseStorage {
    int32_t int32_value = 0;
    int64_t int64_value = 0;
    float float32_value = 0;
    double float64_value = 0;
    vector<int32_t> int32_values;
    vector<int64_t> int64_values;
    vector<float> float32_values;
    vector<double> float64_values;
};

int32_t GroupedFilterInt32Value(const Value &value, int32_t scalar_type) {
    if (scalar_type == TQEX_FILTER_SCALAR_DATE) {
        return value.GetValue<date_t>().days;
    }
    return value.DefaultCastAs(LogicalType::INTEGER).GetValue<int32_t>();
}

int64_t GroupedFilterInt64Value(const Value &value, int32_t scalar_type) {
    if (scalar_type == TQEX_FILTER_SCALAR_TIMESTAMP) {
        return value.GetValue<timestamp_t>().value;
    }
    return value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
}

vector<tqex_filter_clause> BuildGroupedFilterClauses(const NativePlan &plan,
                                                     vector<NativeFilterClauseStorage> &storage) {
    vector<tqex_filter_clause> clauses(plan.filter_clauses.size());
    storage.resize(plan.filter_clauses.size());
    for (idx_t index = 0; index < plan.filter_clauses.size(); index++) {
        const auto &source = plan.filter_clauses[index];
        auto &target = clauses[index];
        auto &values = storage[index];
        target.kind = source.kind;
        target.column_index = source.column_index;
        target.compare_kind = source.compare_kind;
        target.scalar_type = source.scalar_type;
        target.left_index = source.left_index;
        target.right_index = source.right_index;
        if (source.kind == TQEX_FILTER_CLAUSE_COMPARE) {
            switch (source.scalar_type) {
            case TQEX_FILTER_SCALAR_INT32:
            case TQEX_FILTER_SCALAR_DATE:
                values.int32_value = GroupedFilterInt32Value(source.scalar_value, source.scalar_type);
                target.scalar_value = &values.int32_value;
                break;
            case TQEX_FILTER_SCALAR_INT64:
            case TQEX_FILTER_SCALAR_TIMESTAMP:
                values.int64_value = GroupedFilterInt64Value(source.scalar_value, source.scalar_type);
                target.scalar_value = &values.int64_value;
                break;
            case TQEX_FILTER_SCALAR_FLOAT32:
                values.float32_value = source.scalar_value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>();
                target.scalar_value = &values.float32_value;
                break;
            case TQEX_FILTER_SCALAR_FLOAT64:
                values.float64_value = source.scalar_value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                target.scalar_value = &values.float64_value;
                break;
            default:
                throw InternalException("unsupported grouped native filter scalar type");
            }
        } else if (source.kind == TQEX_FILTER_CLAUSE_IN) {
            target.in_value_count = NumericCast<int64_t>(source.in_values.size());
            switch (source.scalar_type) {
            case TQEX_FILTER_SCALAR_INT32:
            case TQEX_FILTER_SCALAR_DATE:
                for (auto &value : source.in_values) {
                    values.int32_values.push_back(GroupedFilterInt32Value(value, source.scalar_type));
                }
                target.in_values = values.int32_values.data();
                break;
            case TQEX_FILTER_SCALAR_INT64:
            case TQEX_FILTER_SCALAR_TIMESTAMP:
                for (auto &value : source.in_values) {
                    values.int64_values.push_back(GroupedFilterInt64Value(value, source.scalar_type));
                }
                target.in_values = values.int64_values.data();
                break;
            case TQEX_FILTER_SCALAR_FLOAT32:
                for (auto &value : source.in_values) {
                    values.float32_values.push_back(
                        value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>());
                }
                target.in_values = values.float32_values.data();
                break;
            case TQEX_FILTER_SCALAR_FLOAT64:
                for (auto &value : source.in_values) {
                    values.float64_values.push_back(
                        value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>());
                }
                target.in_values = values.float64_values.data();
                break;
            default:
                throw InternalException("unsupported grouped native IN filter scalar type");
            }
        }
    }
    return clauses;
}


int32_t BatchScalarTypeForLogical(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        return TQEX_BATCH_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return TQEX_BATCH_SCALAR_INT64;
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() == PhysicalType::INT32) {
            return TQEX_BATCH_SCALAR_INT32;
        }
        if (type.InternalType() == PhysicalType::INT64) {
            return TQEX_BATCH_SCALAR_INT64;
        }
        throw InternalException(
            "native batch DECIMAL carrier must be INT32 or INT64");
    case LogicalTypeId::FLOAT:
        return TQEX_BATCH_SCALAR_FLOAT32;
    case LogicalTypeId::DOUBLE:
        return TQEX_BATCH_SCALAR_FLOAT64;
    case LogicalTypeId::VARCHAR:
        return TQEX_BATCH_SCALAR_STRING;
    default:
        throw InternalException("unsupported native batch logical type");
    }
}

struct NativeScanRuntimeState {
    unique_ptr<GlobalTableFunctionState> global_state;
    unique_ptr<LocalTableFunctionState> local_state;
};

NativeScanRuntimeState CreateNativeScanRuntimeState(ExecutionContext &context,
                                                    const NativeScanSpec &scan,
                                                    TableFilterSet *filters = nullptr,
                                                    bool initialize_local = true) {
    NativeScanRuntimeState result;
    auto *table_filters = filters ? filters : scan.table_filters.get();
    if (scan.function.init_global) {
        TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids, scan.projection_ids,
                                     table_filters);
        result.global_state = scan.function.init_global(context.client, input);
    }
    if (initialize_local && scan.function.init_local) {
        TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids, scan.projection_ids,
                                     table_filters);
        result.local_state = scan.function.init_local(context, input, result.global_state.get());
    }
    return result;
}

// A DuckDB table scan hands out disjoint row-group partitions to independent
// local states. TQEX currently drives one local state, so a filtered 100M-row
// scan is single-threaded even though DuckDB's own baseline uses eight. This
// producer keeps the morsel and GPU work on the calling thread but fans the
// scan function out over several local states, preserving each partition's
// scan order inside its own chunk stream while leaving aggregation commutative.
static void FoldRepeatedString(DataChunk &chunk, idx_t slot, SelectionVector &keep);

// Only used when the ordering key is the complete SQL output. A full
// window already holds enough indistinguishable copies of its boundary.
static idx_t SelectNonemptyPrefix(DataChunk &chunk, const string_t *bound,
                                  SelectionVector &keep) {
    UnifiedVectorFormat format;
    chunk.data[0].ToUnifiedFormat(chunk.size(), format);
    const auto *values = UnifiedVectorFormat::GetData<string_t>(format);
    idx_t result = 0;
    for (idx_t i = 0; i < chunk.size(); ++i) {
        const auto index = format.sel->get_index(i);
        const auto &value = values[index];
        if (format.validity.RowIsValid(index) && value.GetSize() && (!bound || value < *bound))
            keep.set_index(result++, i);
    }
    return result;
}

static bool IsSingleBinaryNonemptyWindow(const NativePlan &plan) {
    const auto &scan = *plan.scan;
    if (plan.ordered_late_materialized || plan.ordered_sort_keys.size() != 1 ||
        plan.ordered_output_sources.size() != 1 || plan.ordered_output_sources[0] != 0 ||
        scan.output_types.empty() || scan.output_types[0] != LogicalType::VARCHAR ||
        !StringType::GetCollation(scan.output_types[0]).empty() ||
        !scan.projection_ids.empty() || scan.function.name != "seq_scan" ||
        !scan.table_filters || scan.table_filters->filters.size() != 1 ||
        plan.string_filters.size() != 1) return false;
    const auto &key = plan.ordered_sort_keys[0];
    const auto &filter = plan.string_filters[0];
    const auto &entry = *scan.table_filters->filters.begin();
    if (key.source_index != 0 || key.order_type || key.null_order ||
        filter.input_index != 0 || filter.negate || !filter.literal.empty() ||
        filter.kind != TQEX_STRING_PREDICATE_NE || entry.first != 0) return false;
    const auto is_nonempty = [](const TableFilter &candidate) {
        if (candidate.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
        const auto &cmp = candidate.Cast<ConstantFilter>();
        return cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL &&
               cmp.constant.type() == LogicalType::VARCHAR && !cmp.constant.IsNull() &&
               cmp.constant.GetValue<string>().empty();
    };
    if (entry.second->filter_type != TableFilterType::CONJUNCTION_AND)
        return is_nonempty(*entry.second);
    bool saw_comparison = false;
    for (const auto &child : entry.second->Cast<ConjunctionAndFilter>().child_filters) {
        // DuckDB can attach its own optional Top-N bound. This executor
        // sources its bound from the native window.
        if (child->filter_type == TableFilterType::OPTIONAL_FILTER) continue;
        if (!is_nonempty(*child)) return false;
        saw_comparison = true;
    }
    return saw_comparison;
}

class ParallelChunkScan {
public:
    ParallelChunkScan(ExecutionContext &context, const NativeScanSpec &scan,
                      GlobalTableFunctionState *global_state,
                      idx_t thread_count,
                      LocalTableFunctionState *seed_local_state,
                      bool own_raw_strings,
                      const NativeOrderedSortKeySpec *prune_key = nullptr,
                      const Value *prune_bound = nullptr, TableFilterSet *scan_filters = nullptr,
                      idx_t fold_slot = DConstants::INVALID_INDEX, bool batch_filtered_strings = false,
                      bool binary_nonempty_window = false)
        : context_(context), scan_(scan), global_state_(global_state),
          seed_local_state_(seed_local_state), scan_filters_(scan_filters ? scan_filters : scan.table_filters.get()), prune_key_(prune_key), prune_bound_(prune_bound ? *prune_bound : Value()) {
        fold_slot_ = fold_slot;
        binary_nonempty_window_ = binary_nonempty_window;
        bound_version_.store(prune_bound ? 1 : 0);
        if (!global_state_ || !scan_.function.function || thread_count < 2) {
            thread_count = 1;
        }
        own_strings_ = own_raw_strings &&
            std::any_of(scan_.output_types.begin(), scan_.output_types.end(),
                        [](const LogicalType &type) {
                            return type.id() == LogicalTypeId::VARCHAR;
                        });
        const bool has_varchar_output =
            std::any_of(scan_.output_types.begin(), scan_.output_types.end(),
                        [](const LogicalType &type) {
                            return type.id() == LogicalTypeId::VARCHAR;
                        });
        // Handing off one 2048-row block per scan call makes the consumer pay
        // a queue wakeup and a morsel append for every block. Numeric scans can
        // accumulate a larger batch locally and hand off 32K rows at a time.
        // The same batching is safe when every VARCHAR column is dictionary
        // coded or filter-only: the morsel never reads those raw vectors, so
        // the batch copies only the fixed-width columns and leaves the string
        // vectors empty. Raw-string scans keep their zero-copy hand-off.
        // This batching lets selective filtered grouped scans use the parallel
        // schedule without losing to the serial path, and removes the same
        // per-block cost from ordered scans and dictionary-coded grouping.
        batch_mode_ = !own_strings_;
        batch_strings_ = own_strings_ && batch_filtered_strings && !prune_key_ && fold_slot_ == DConstants::INVALID_INDEX;
        skip_batch_varchar_ = has_varchar_output;
        for (idx_t index = 0; index < thread_count + 2; index++) {
            auto chunk = make_uniq<DataChunk>();
            chunk->Initialize(context_.client, scan_.output_types);
            free_chunks_.push_back(std::move(chunk));
        }
        active_workers_ = thread_count;
        workers_.reserve(thread_count);
        for (idx_t index = 0; index < thread_count; index++) {
            const bool use_seed = index == 0 && seed_local_state_ != nullptr;
            workers_.emplace_back([this, use_seed]() { Worker(use_seed); });
        }
    }

    ~ParallelChunkScan() {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            stop_ = true;
        }
        cv_free_.notify_all();
        cv_ready_.notify_all();
        for (auto &worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    void PublishBound(const Value &value) {
        if (value.IsNull()) return;
        std::lock_guard<std::mutex> guard(bound_mutex_);
        prune_bound_ = value;
        bound_version_.fetch_add(1, std::memory_order_release);
    }

    // The returned chunk stays valid until the next call.
    DataChunk *Next() {
        if (current_) {
            {
                std::lock_guard<std::mutex> guard(mutex_);
                free_chunks_.push_back(std::move(current_));
            }
            cv_free_.notify_one();
        }
        std::unique_lock<std::mutex> guard(mutex_);
        cv_ready_.wait(guard, [this]() {
            return error_ || !ready_chunks_.empty() || active_workers_ == 0;
        });
        if (error_) {
            std::rethrow_exception(error_);
        }
        if (ready_chunks_.empty()) {
            return nullptr;
        }
        current_ = std::move(ready_chunks_.front());
        ready_chunks_.pop_front();
        return current_.get();
    }

private:
    static constexpr idx_t BATCH_TARGET_ROWS =
        NATIVE_PARALLEL_SCAN_BATCH_ROWS;
    // A scan call can return a full standard vector, so leave room for the
    // final append that crosses the target.
    static constexpr idx_t BATCH_CAPACITY =
        BATCH_TARGET_ROWS + 4096;

    void AppendBatchChunk(DataChunk &batch, DataChunk &source) {
        const auto old_size = batch.size();
        const auto new_size = old_size + source.size();
        if (new_size > batch.GetCapacity()) {
            throw InternalException(
                "native parallel scan batch exceeds its capacity");
        }
        for (idx_t column = 0; column < batch.ColumnCount(); ++column) {
            if (skip_batch_varchar_ &&
                batch.data[column].GetType().id() ==
                    LogicalTypeId::VARCHAR) {
                continue;
            }
            VectorOperations::Copy(source.data[column], batch.data[column],
                                   source.size(), 0, old_size);
        }
        batch.SetCardinality(new_size);
    }

    void WorkerBatch(LocalTableFunctionState *local_state) {
        DataChunk scanned;
        scanned.Initialize(context_.client, scan_.output_types);
        const auto target_rows = prune_key_ ? idx_t(32) : BATCH_TARGET_ROWS;
        const auto capacity = prune_key_ ? target_rows + STANDARD_VECTOR_SIZE : BATCH_CAPACITY;
        auto make_batch = [&]() {
            auto batch = make_uniq<DataChunk>();
            batch->Initialize(context_.client, scan_.output_types);
            batch->SetCapacity(capacity);
            for (auto &column : batch->data) {
                if (skip_batch_varchar_ &&
                    column.GetType().id() == LogicalTypeId::VARCHAR) {
                    continue;
                }
                column.Resize(0, capacity);
            }
            return batch;
        };
        auto batch = make_batch();
        auto flush = [&]() {
            if (batch->size() == 0) {
                return;
            }
            bool wake = false;
            {
                std::lock_guard<std::mutex> guard(mutex_);
                wake = ready_chunks_.empty();
                ready_chunks_.push_back(std::move(batch));
            }
            if (wake) {
                cv_ready_.notify_one();
            }
            batch = make_batch();
        };
        while (true) {
            {
                std::lock_guard<std::mutex> guard(mutex_);
                if (stop_) {
                    return;
                }
            }
            scanned.Reset();
            TableFunctionInput input(scan_.bind_data.get(), local_state,
                                     global_state_);
            scan_.function.function(context_.client, input, scanned);
            if (scanned.size() == 0) {
                break;
            }
            AppendBatchChunk(*batch, scanned);
            // With query-local Top-N feedback, a full batch can arrive too
            // late to prune the remaining row groups of a selective scan.
            if (batch->size() >= target_rows) {
                flush();
            }
        }
        flush();
        {
            std::lock_guard<std::mutex> guard(mutex_);
            active_workers_--;
        }
        cv_ready_.notify_all();
    }

    void Worker(bool use_seed) {
        unique_ptr<LocalTableFunctionState> owned_local_state;
        LocalTableFunctionState *local_state =
            use_seed ? seed_local_state_ : nullptr;
        try {
            if (!local_state && scan_.function.init_local) {
                TableFunctionInitInput input(
                    scan_.bind_data.get(), scan_.column_ids,
                    scan_.projection_ids, scan_filters_);
                owned_local_state =
                    scan_.function.init_local(context_, input, global_state_);
                local_state = owned_local_state.get();
            }
            DataChunk scratch;
            unique_ptr<Vector> bound;
            string binary_bound_storage;
            string_t binary_bound;
            idx_t seen_bound = 0;
            SelectionVector keep(prune_key_ || fold_slot_ != DConstants::INVALID_INDEX ? STANDARD_VECTOR_SIZE : 0);
            if (own_strings_) {
                scratch.Initialize(context_.client, scan_.output_types);
            }
            if (batch_mode_) {
                WorkerBatch(local_state);
                return;
            }
            bool pending = false, exhausted = false;
            idx_t pending_bytes = 0;
            while (true) {
                unique_ptr<DataChunk> chunk;
                {
                    std::unique_lock<std::mutex> guard(mutex_);
                    cv_free_.wait(guard, [this]() {
                        return stop_ || !free_chunks_.empty();
                    });
                    if (stop_) {
                        return;
                    }
                    chunk = std::move(free_chunks_.front());
                    free_chunks_.pop_front();
                }
                chunk->Reset();
                TableFunctionInput input(scan_.bind_data.get(),
                                         local_state, global_state_);
                // VARCHAR vectors usually reference storage pages (or another
                // scan-owned buffer) that the local state may recycle as soon
                // as this call returns. Copy those payloads into the handed-off
                // chunk so the consumer always sees immutable bytes. Numeric
                // scans keep the zero-copy path.
                //
                // This guards parallel raw-string transforms (e.g.
                // AVG(length(col)) and URL host extraction): without copying
                // scan-owned string buffers, recycled buffers corrupt averages
                // while leaving COUNT(*) intact. `own_raw_strings` stays false
                // for dictionary-coded or filter-only VARCHAR columns so those
                // queries keep the zero-copy path.
                DataChunk *scanned = chunk.get();
                if (batch_strings_) {
                    constexpr idx_t byte_limit = 2 * 1024 * 1024;
                    idx_t bytes = 0;
                    while (!exhausted && chunk->size() < STANDARD_VECTOR_SIZE && bytes < byte_limit) {
                        if (!pending) {
                            scratch.Reset();
                            scan_.function.function(context_.client, input, scratch);
                            if (!scratch.size()) { exhausted = true; break; }
                            pending_bytes = 0;
                            for (auto &column : scratch.data) {
                                if (column.GetType().id() != LogicalTypeId::VARCHAR) continue;
                                UnifiedVectorFormat fmt;
                                column.ToUnifiedFormat(scratch.size(), fmt);
                                const auto strings = UnifiedVectorFormat::GetData<string_t>(fmt);
                                for (idx_t i = 0; i < scratch.size(); ++i) {
                                    const auto row = fmt.sel->get_index(i);
                                    if (fmt.validity.RowIsValid(row)) pending_bytes += strings[row].GetSize();
                                }
                            }
                        }
                        // Keep the scan vector live until its contents have been copied.
                        pending = true;
                        if (chunk->size() && (chunk->size() + scratch.size() > STANDARD_VECTOR_SIZE ||
                            bytes + pending_bytes > byte_limit)) break;
                        chunk->Append(scratch);
                        bytes += pending_bytes;
                        pending = false;
                    }
                } else if (own_strings_) {
                    for (;;) {
                        scratch.Reset();
                        scan_.function.function(context_.client, input, scratch);
                        if (!scratch.size()) break;
                        if (prune_key_ && bound_version_.load(std::memory_order_acquire) != seen_bound) {
                            std::lock_guard<std::mutex> lock(bound_mutex_);
                            if (binary_nonempty_window_) {
                                binary_bound_storage = StringValue::Get(prune_bound_);
                                binary_bound = string_t(binary_bound_storage.data(), binary_bound_storage.size());
                            } else {
                                bound = make_uniq<Vector>(prune_bound_);
                            }
                            seen_bound = bound_version_.load(std::memory_order_relaxed);
                        }
                        if (binary_nonempty_window_) {
                            const auto selected = SelectNonemptyPrefix(scratch, seen_bound ? &binary_bound : nullptr, keep);
                            if (!selected) continue;
                            scratch.Copy(*chunk, keep, selected);
                            break;
                        }
                        if (!bound) {
                            if (fold_slot_ != DConstants::INVALID_INDEX)
                                FoldRepeatedString(scratch, fold_slot_, keep);
                            scratch.Copy(*chunk);
                            break;
                        }
                        auto &key = scratch.data[prune_key_->source_index];
                        const auto n = prune_key_->order_type
                            ? VectorOperations::GreaterThanEquals(key, *bound, nullptr, scratch.size(), &keep, nullptr)
                            : VectorOperations::LessThanEquals(key, *bound, nullptr, scratch.size(), &keep, nullptr);
                        if (n) {
                            scratch.Copy(*chunk, keep, n);
                            break;
                        }
                    }
                    scanned = &scratch;
                } else {
                    scan_.function.function(context_.client, input, *chunk);
                    scanned = chunk.get();
                }
                if (scanned->size() == 0) {
                    {
                        std::lock_guard<std::mutex> guard(mutex_);
                        free_chunks_.push_back(std::move(chunk));
                        active_workers_--;
                    }
                    cv_ready_.notify_all();
                    return;
                }
                {
                    std::lock_guard<std::mutex> guard(mutex_);
                    // Waking the consumer for every 2048-row block costs a
                    // syscall and a context switch per block. When the scan
                    // outruns the consumer the queue is usually non-empty, so
                    // only the empty->non-empty transition needs a wakeup; the
                    // consumer drains the queue without sleeping in between.
                    const bool was_empty = ready_chunks_.empty();
                    ready_chunks_.push_back(std::move(chunk));
                    if (!was_empty) {
                        continue;
                    }
                }
                cv_ready_.notify_one();
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> guard(mutex_);
                if (!error_) {
                    error_ = std::current_exception();
                }
                stop_ = true;
                active_workers_--;
            }
            cv_free_.notify_all();
            cv_ready_.notify_all();
        }
    }

    ExecutionContext &context_;
    const NativeScanSpec &scan_;
    GlobalTableFunctionState *global_state_;
    LocalTableFunctionState *seed_local_state_;
    TableFilterSet *scan_filters_;
    const NativeOrderedSortKeySpec *prune_key_;
    Value prune_bound_;
    std::mutex bound_mutex_;
    std::atomic<idx_t> bound_version_{0};
    std::mutex mutex_;
    std::condition_variable cv_free_;
    std::condition_variable cv_ready_;
    std::deque<unique_ptr<DataChunk>> free_chunks_;
    std::deque<unique_ptr<DataChunk>> ready_chunks_;
    std::vector<std::thread> workers_;
    unique_ptr<DataChunk> current_;
    idx_t active_workers_ = 0;
    bool own_strings_ = false;
    bool batch_strings_ = false;
    idx_t fold_slot_ = DConstants::INVALID_INDEX;
    bool binary_nonempty_window_ = false;
    bool batch_mode_ = false;
    bool skip_batch_varchar_ = false;
    bool stop_ = false;
    std::exception_ptr error_;
};

// Parallel scan is used for commutative aggregate shapes with a pushed
// predicate, plus unfiltered grouped plans that cannot use the resident cache.
// Non-commutative aggregate and string-key cases stay on the serial path.
idx_t NativeScanParallelThreads(const NativePlan &plan,
                                GlobalTableFunctionState *global_state,
                                bool dictionary_coded_string_keys, bool raw_distinct = false) {
    if (!global_state ||
        !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan") {
        return 1;
    }
    // Only floating-point *inputs* are order sensitive: their SUM/AVG would
    // change with a parallel reduction order. Integer inputs keep exact
    // integer state (including AVG, which divides once at finalize), so a
    // floating *result* type does not force the serial path. Parallel group
    // discovery may permute equal keys at an ORDER BY ... LIMIT boundary,
    // which SQL leaves unspecified.
    //
    // Grouped queries with integer AVG payloads benefit directly because their
    // integer sums are exact; raw string transform correctness under parallel
    // scans is preserved via buffer ownership in ParallelChunkScan rather than
    // by serializing this path.
    const auto floating_type = [](const LogicalType &type) {
        return type.id() == LogicalTypeId::FLOAT ||
               type.id() == LogicalTypeId::DOUBLE;
    };
    for (const auto &aggregate : plan.aggregates) {
        if (floating_type(aggregate.input_type)) {
            return 1;
        }
    }
    for (const auto &aggregate : plan.grouped_aggregates) {
        if (floating_type(aggregate.input_type)) {
            return 1;
        }
    }
    // A selective numeric predicate used to force this scan serial because the
    // per-2048-row hand-off cost dominated. ParallelChunkScan now batches
    // numeric rows into 32K-row hand-offs, keeping selective filters fast on
    // parallel workers.
    const bool filtered = ScanFiltersPushed(plan);
    // The raw VARCHAR group-key encoder's all-selected fast path is
    // discovery-order sensitive: an unfiltered parallel scan can shift group
    // counts. Filtered batches exercise the selection path and stay exact, so
    // unfiltered string-key grouping stays serial unless every VARCHAR key is
    // bound to an authoritative dictionary. Dictionary-coded batches have
    // exact code/count pairs, so only the (SQL-unspecified) tie order at the
    // ORDER BY ... LIMIT boundary can differ.
    if (!filtered && !dictionary_coded_string_keys) {
        for (const auto &key : plan.grouped_keys) {
            if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
                return 1;
            }
        }
        if (plan.grouped_keys.empty() &&
            plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
            return 1;
        }
    }
    const bool unfiltered_grouped =
        plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN && !filtered &&
        !CanUseGroupedResidentCache(plan);
    if (!filtered && !unfiltered_grouped && !raw_distinct) {
        return 1;
    }
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN) {
        return 1;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() ||
        bind.table.GetStorage().GetTotalRows() < 4ULL * 1024ULL * 1024ULL) {
        return 1;
    }
    idx_t max_threads = global_state->MaxThreads();
    const auto *configured = std::getenv("TQEX_NATIVE_SCAN_THREADS");
    if (configured && *configured) {
        char *end = nullptr;
        errno = 0;
        const auto parsed = std::strtoull(configured, &end, 10);
        if (errno == 0 && end != configured && *end == '\0') {
            max_threads = parsed;
        }
    }
    if (max_threads > 8) {
        max_threads = 8;
    }
    return max_threads < 2 ? 1 : max_threads;
}

class NativeJoinMorsel {
public:
    NativeJoinMorsel(const NativeScanSpec &scan_p, const vector<idx_t> &active_sources_p,
                     idx_t target_rows_p,
                     idx_t string_byte_budget_p = NATIVE_STRING_MORSEL_BYTES)
        : scan(scan_p), row_count(0), target_rows(target_rows_p),
          string_byte_budget(string_byte_budget_p),
          columns(scan_p.output_types.size()) {
        if (target_rows == 0 || string_byte_budget == 0 ||
            string_byte_budget > NATIVE_STRING_MORSEL_BYTES) {
            throw InternalException(
                "native join morsel row or string budget is outside its safety envelope");
        }
        for (auto source_index : active_sources_p) {
            if (source_index >= columns.size()) {
                continue;
            }
            columns[source_index].Initialize(scan.output_types[source_index].id(),
                                             BatchScalarTypeForLogical(
                                                 scan.output_types[source_index]));
        }
    }

    void Append(DataChunk &chunk) {
        if (row_count > target_rows ||
            chunk.size() > target_rows - row_count) {
            throw InternalException(
                "native join morsel append exceeds its row bound");
        }
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active()) {
                columns[column].Append(chunk.data[column], chunk.size());
            }
        }
        row_count += chunk.size();
    }

    bool WouldExceedStringBudget(DataChunk &chunk) const {
        idx_t current_bytes = 0;
        idx_t incoming_bytes = 0;
        for (idx_t column = 0; column < columns.size(); column++) {
            if (!columns[column].Active() ||
                columns[column].ScalarType() != TQEX_BATCH_SCALAR_STRING) {
                continue;
            }
            current_bytes += columns[column].StringByteSize();
            UnifiedVectorFormat format;
            chunk.data[column].ToUnifiedFormat(chunk.size(), format);
            const auto strings = reinterpret_cast<const string_t *>(format.data);
            for (idx_t row = 0; row < chunk.size(); row++) {
                const auto source_index = format.sel->get_index(row);
                if (format.validity.RowIsValid(source_index)) {
                    incoming_bytes += strings[source_index].GetSize();
                }
            }
        }
        if (incoming_bytes > string_byte_budget) {
            throw OutOfMemoryException(
                "one DuckDB scan chunk contains %llu bytes of required strings, above the %llu-byte native morsel cap",
                incoming_bytes, string_byte_budget);
        }
        return current_bytes + incoming_bytes > string_byte_budget;
    }

    bool Full() const {
        return row_count >= target_rows;
    }

    bool Empty() const {
        return row_count == 0;
    }

    idx_t RowCount() const {
        return row_count;
    }

    idx_t TargetRows() const {
        return target_rows;
    }

    int64_t ResidentPayloadBytes() const {
        uint64_t bytes = row_count; // NativeBatch selection.
        for (const auto &column : columns) {
            if (!column.Active()) {
                continue;
            }
            const auto column_bytes =
                NumericCast<uint64_t>(column.ResidentByteSize());
            if (bytes > std::numeric_limits<uint64_t>::max() - column_bytes) {
                throw OutOfRangeException(
                    "native stage resident batch payload byte count overflow");
            }
            bytes += column_bytes;
        }
        return NumericCast<int64_t>(bytes);
    }

    idx_t MaximumStringByteLength(idx_t source_index) const {
        if (source_index >= columns.size() || !columns[source_index].Active()) {
            return 0;
        }
        return columns[source_index].MaximumStringByteLength();
    }

    vector<int32_t> PopulateBatch(tqex_batch_state *batch,
                                  const shared_ptr<NativeAggregateBackend> &backend) const {
        vector<int32_t> slots(scan.output_types.size(), -1);
        for (idx_t column = 0; column < columns.size(); column++) {
            if (!columns[column].Active()) {
                continue;
            }
            if (columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                slots[column] = backend->AddBatchStringColumn(
                    batch, columns[column].StringOffsets(), columns[column].StringBytes(),
                    columns[column].StringByteLength(), columns[column].Validity(), nullptr);
            } else {
                slots[column] = backend->AddBatchColumn(batch, columns[column].Data(),
                                                        columns[column].ScalarType(),
                                                        columns[column].Validity());
            }
        }
        return slots;
    }

    void Reset() {
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
    }

private:
    const NativeScanSpec &scan;
    idx_t row_count;
    idx_t target_rows;
    idx_t string_byte_budget;
    vector<NativeHostColumnBuffer> columns;
};

template <class FLUSH_CALLBACK>
void AppendNativeStageChunkBounded(NativeJoinMorsel &morsel,
                                   DataChunk &chunk,
                                   FLUSH_CALLBACK flush) {
    idx_t input_offset = 0;
    while (input_offset < chunk.size()) {
        const auto next_rows = NativeStageNextMorselSliceRows(
            NumericCast<uint64_t>(chunk.size() - input_offset),
            NumericCast<uint64_t>(morsel.RowCount()),
            NumericCast<uint64_t>(morsel.TargetRows()));
        if (next_rows == 0) {
            flush(morsel);
            continue;
        }
        if (input_offset == 0 &&
            next_rows == NumericCast<uint64_t>(chunk.size())) {
            if (morsel.WouldExceedStringBudget(chunk)) {
                flush(morsel);
                continue;
            }
            morsel.Append(chunk);
            if (morsel.Full()) {
                flush(morsel);
            }
            return;
        }
        DataChunk slice;
        slice.InitializeEmpty(chunk.GetTypes());
        slice.Reference(chunk);
        slice.Slice(input_offset, NumericCast<idx_t>(next_rows));
        if (morsel.WouldExceedStringBudget(slice)) {
            flush(morsel);
            continue;
        }
        morsel.Append(slice);
        input_offset += NumericCast<idx_t>(next_rows);
        if (morsel.Full()) {
            flush(morsel);
        }
    }
}

idx_t OrderedCandidateSourceIndex(const NativePlan &plan, idx_t candidate_index) {
    if (candidate_index < plan.ordered_sort_keys.size()) {
        return plan.ordered_sort_keys[candidate_index].source_index;
    }
    const auto output_index = candidate_index - plan.ordered_sort_keys.size();
    D_ASSERT(output_index < plan.ordered_output_sources.size());
    return plan.ordered_output_sources[output_index];
}

bool CanUseOrderedBoundedNumericTopN(const NativePlan &plan) {
    if (plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN ||
        plan.ordered_sort_keys.size() != 1 || plan.ordered_limit <= 0 ||
        plan.ordered_offset < 0 ||
        OrderedWindowLimit(plan) > TQEX_BOUNDED_TOPN_MAX_WINDOW) {
        return false;
    }
    switch (plan.ordered_sort_keys[0].type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
        return true;
    default:
        return false;
    }
}

vector<int64_t> OrderedSortRowIndices(
    const NativePlan &plan, const tqex_batch_state *batch,
    const vector<tqex_sort_batch_key_spec> &sort_keys) {
    const auto window_limit = NumericCast<int64_t>(OrderedWindowLimit(plan));
    if (CanUseOrderedBoundedNumericTopN(plan)) {
        return plan.aggregate_backend->BoundedSortRowIndicesBatch(
            batch, sort_keys, window_limit, 0);
    }
    return plan.aggregate_backend->SortRowIndicesBatch(
        batch, sort_keys, window_limit, 0);
}

void InitializeOrderedCandidateColumns(TqexExecutionSourceState &state,
                                       const NativePlan &plan) {
    if (!state.ordered_candidate_columns.empty()) {
        return;
    }
    const auto candidate_column_count =
        plan.ordered_sort_keys.size() + plan.ordered_output_sources.size();
    const auto reserve_rows = OrderedWindowLimit(plan);
    state.ordered_candidate_columns.resize(candidate_column_count);
    for (idx_t candidate_index = 0; candidate_index < candidate_column_count;
         candidate_index++) {
        const auto source_index = OrderedCandidateSourceIndex(plan, candidate_index);
        const auto &type = plan.scan->output_types[source_index];
        state.ordered_candidate_columns[candidate_index].Initialize(
            type.id(), BatchScalarTypeForLogical(type), reserve_rows);
    }
}

void PruneOrderedCandidates(TqexExecutionSourceState &state, const NativePlan &plan) {
    if (state.ordered_candidate_columns.empty()) {
        return;
    }
    const auto candidate_count = state.ordered_candidate_columns[0].RowCount();
    const auto window_limit = OrderedWindowLimit(plan);
    if (candidate_count <= window_limit) {
        return;
    }
    for (auto &column : state.ordered_candidate_columns) {
        D_ASSERT(column.RowCount() == candidate_count);
    }

    NativeBatchGuard sort_batch(plan.aggregate_backend, candidate_count);
    vector<tqex_sort_batch_key_spec> sort_keys;
    sort_keys.reserve(plan.ordered_sort_keys.size());
    for (idx_t index = 0; index < plan.ordered_sort_keys.size(); index++) {
        auto &candidate_column = state.ordered_candidate_columns[index];
        int32_t slot = -1;
        if (candidate_column.ScalarType() == TQEX_BATCH_SCALAR_STRING) {
            slot = plan.aggregate_backend->AddBatchStringColumn(
                sort_batch.Get(), candidate_column.StringOffsets(),
                candidate_column.StringBytes(), candidate_column.StringByteLength(),
                candidate_column.Validity(), nullptr);
        } else {
            slot = plan.aggregate_backend->AddBatchColumn(
                sort_batch.Get(), candidate_column.Data(), candidate_column.ScalarType(),
                candidate_column.Validity());
        }
        const auto &key_spec = plan.ordered_sort_keys[index];
        sort_keys.push_back({slot, SortScalarTypeForLogical(key_spec.type),
                             key_spec.order_type != 0 ? 1 : 0,
                             key_spec.null_order != 0 ? 1 : 0});
    }
    const auto retained_rows =
        OrderedSortRowIndices(plan, sort_batch.Get(), sort_keys);

    vector<NativeHostColumnBuffer> pruned_columns(state.ordered_candidate_columns.size());
    for (idx_t candidate_index = 0;
         candidate_index < state.ordered_candidate_columns.size(); candidate_index++) {
        const auto source_index = OrderedCandidateSourceIndex(plan, candidate_index);
        const auto &type = plan.scan->output_types[source_index];
        pruned_columns[candidate_index].Initialize(
            type.id(), BatchScalarTypeForLogical(type), window_limit);
        for (auto row_index : retained_rows) {
            pruned_columns[candidate_index].AppendValue(
                state.ordered_candidate_columns[candidate_index].ValueAt(
                    NumericCast<idx_t>(row_index), type));
        }
    }
    state.ordered_candidate_columns = std::move(pruned_columns);
}

StorageIndex TransformLateFetchStorageIndex(const ColumnIndex &column_id) {
    vector<StorageIndex> children;
    children.reserve(column_id.ChildIndexCount());
    for (auto &child : column_id.GetChildIndexes()) {
        children.push_back(TransformLateFetchStorageIndex(child));
    }
    return StorageIndex(column_id.GetPrimaryIndex(), std::move(children));
}

StorageIndex ResolveLateFetchStorageIndex(TableCatalogEntry &table,
                                          const ColumnIndex &column_id) {
    if (column_id.IsRowIdColumn() || column_id.IsVirtualColumn()) {
        throw InternalException(
            "late-materialized output must resolve to a stored table column");
    }
    auto result = TransformLateFetchStorageIndex(column_id);
    result.SetIndex(table.GetColumn(column_id.ToLogical()).StorageOid());
    return result;
}

void FetchLateMaterializedRows(ExecutionContext &context, DataChunk &output,
                               const NativePlan &plan,
                               const vector<int64_t> &ordered_rowids) {
    if (!plan.ordered_late_materialized || !plan.ordered_fetch_scan ||
        plan.ordered_fetch_output_sources.size() != plan.types.size()) {
        throw InternalException("late-materialized ordered fetch metadata is incomplete");
    }
    if (ordered_rowids.size() > STANDARD_VECTOR_SIZE) {
        throw InternalException(
            "late-materialized ordered fetch exceeds one output vector");
    }

    auto &scan = *plan.ordered_fetch_scan;
    if (!scan.bind_data) {
        throw InternalException("late-materialized fetch scan is not bound");
    }
    auto &bind_data = scan.bind_data->Cast<TableScanBindData>();
    if (!bind_data.table.IsDuckTable()) {
        throw InternalException("late-materialized fetch requires DuckDB table storage");
    }
    auto &duck_table = bind_data.table.Cast<DuckTableEntry>();
    auto &storage = duck_table.GetStorage();

    vector<StorageIndex> storage_columns;
    storage_columns.reserve(plan.ordered_fetch_output_sources.size());
    for (idx_t output_index = 0;
         output_index < plan.ordered_fetch_output_sources.size(); output_index++) {
        const auto source_index = plan.ordered_fetch_output_sources[output_index];
        if (source_index >= scan.column_ids.size() ||
            source_index >= scan.output_types.size() ||
            scan.output_types[source_index] != plan.types[output_index]) {
            throw InternalException(
                "late-materialized fetch output does not match its stored column");
        }
        storage_columns.push_back(
            ResolveLateFetchStorageIndex(bind_data.table, scan.column_ids[source_index]));
    }

    auto &transaction = DuckTransaction::Get(context.client, duck_table.catalog);
    auto &local_storage = LocalStorage::Get(transaction);
    ColumnFetchState persistent_fetch_state;
    ColumnFetchState local_fetch_state;
    Vector rowid_vector(LogicalType::ROW_TYPE, std::max<idx_t>(ordered_rowids.size(), 1));
    auto rowid_data = FlatVector::GetData<row_t>(rowid_vector);
    bool all_persistent = true;
    for (idx_t row = 0; row < ordered_rowids.size(); ++row) {
        if (ordered_rowids[row] < 0) {
            throw InternalException("late-materialized fetch received a negative rowid");
        }
        rowid_data[row] = NumericCast<row_t>(ordered_rowids[row]);
        all_persistent &= rowid_data[row] < MAX_ROW_ID;
    }
    if (all_persistent) {
        // Wide, sparse projections can block on independent storage pages. Fetch
        // disjoint column ranges with private pin state in the same snapshot.
        const idx_t workers = std::min<idx_t>({8, storage_columns.size() / 12,
            idx_t(TaskScheduler::GetScheduler(context.client).NumberOfThreads())});
        if (workers > 1 && !ordered_rowids.empty() && ordered_rowids.size() <= 64) {
            struct Part {
                vector<StorageIndex> columns;
                DataChunk chunk;
                ColumnFetchState pins;
                std::exception_ptr error;
            };
            std::vector<Part> parts(workers);
            for (idx_t w = 0; w < workers; ++w) {
                vector<LogicalType> types;
                for (idx_t c = w * storage_columns.size() / workers;
                     c < (w + 1) * storage_columns.size() / workers; ++c) {
                    parts[w].columns.push_back(std::move(storage_columns[c]));
                    types.push_back(plan.types[c]);
                }
                parts[w].chunk.Initialize(context.client, types);
            }
            auto fetch = [&](idx_t w) {
                try {
                    auto &p = parts[w];
                    storage.Fetch(transaction, p.chunk, p.columns, rowid_vector,
                                  ordered_rowids.size(), p.pins);
                    if (p.chunk.size() != ordered_rowids.size())
                        throw InternalException("late-materialized rowid was not visible in the query transaction");
                } catch (...) {
                    parts[w].error = std::current_exception();
                }
            };
            std::vector<std::thread> threads;
            try {
                for (idx_t w = 1; w < workers; ++w) threads.emplace_back(fetch, w);
                fetch(0);
            } catch (...) {
                for (auto &t : threads) t.join();
                throw;
            }
            for (auto &t : threads) t.join();
            idx_t col = 0;
            for (auto &p : parts) {
                if (p.error) std::rethrow_exception(p.error);
                // Deep-copy into output's owned buffers while p.pins holds storage blocks pinned
                for (auto &v : p.chunk.data) {
                    VectorOperations::Copy(v, output.data[col++], ordered_rowids.size(), 0, 0);
                }
            }
            output.SetCardinality(ordered_rowids.size());
            return;
        }
        DataChunk fetched;
        fetched.Initialize(context.client, plan.types);
        storage.Fetch(transaction, fetched, storage_columns, rowid_vector,
                      ordered_rowids.size(), persistent_fetch_state);
        if (fetched.size() != ordered_rowids.size()) {
            throw InternalException("late-materialized rowid was not visible in the query transaction");
        }
        for (idx_t col = 0; col < fetched.ColumnCount(); ++col) {
            VectorOperations::Copy(fetched.data[col], output.data[col], ordered_rowids.size(), 0, 0);
        }
        output.SetCardinality(ordered_rowids.size());
        return;
    }
    DataChunk fetched_row;
    fetched_row.Initialize(context.client, plan.types);

    output.SetCardinality(ordered_rowids.size());
    for (idx_t output_row = 0; output_row < ordered_rowids.size(); output_row++) {
        const auto rowid = NumericCast<row_t>(ordered_rowids[output_row]);
        if (rowid < 0) {
            throw InternalException("late-materialized fetch received a negative rowid");
        }
        rowid_data[0] = rowid;
        fetched_row.Reset();
        if (rowid >= MAX_ROW_ID) {
            local_storage.FetchChunk(storage, rowid_vector, 1, storage_columns,
                                     fetched_row, local_fetch_state);
        } else {
            storage.Fetch(transaction, fetched_row, storage_columns, rowid_vector, 1,
                          persistent_fetch_state);
        }
        if (fetched_row.size() != 1) {
            throw InternalException(
                "late-materialized rowid was not visible in the query transaction");
        }
        for (idx_t column = 0; column < plan.types.size(); column++) {
            output.SetValue(column, output_row, fetched_row.GetValue(column, 0));
        }
    }
}

void EnsureOrderedRowTopNProgram(
    const NativePlan &plan, TqexExecutionSourceState &state,
    const vector<int32_t> &resident_slots) {
    if (state.ordered_row_topn_program) {
        return;
    }
    vector<tqex_sort_batch_key_spec> persistent_keys;
    persistent_keys.reserve(plan.ordered_sort_keys.size());
    for (const auto &key : plan.ordered_sort_keys) {
        if (key.source_index >= resident_slots.size() ||
            resident_slots[key.source_index] < 0) {
            throw InternalException("persistent ordered Top-N sort key is unavailable");
        }
        persistent_keys.push_back(
            {resident_slots[key.source_index], SortScalarTypeForLogical(key.type),
             key.order_type != 0 ? 1 : 0, key.null_order != 0 ? 1 : 0});
    }
    const auto output_source = plan.ordered_output_sources[0];
    if (output_source >= resident_slots.size() || resident_slots[output_source] < 0) {
        throw InternalException("persistent ordered Top-N payload is unavailable");
    }
    vector<tqex_row_topn_column_spec> persistent_payloads {
        {resident_slots[output_source], SortScalarTypeForLogical(plan.types[0])}};
    state.ordered_row_topn_program = plan.aggregate_backend->CreateRowTopN(
        persistent_keys, persistent_payloads, plan.ordered_limit,
        plan.ordered_offset,
        // A scan chunk is appended whole, so a morsel that reaches its row
        // target can overshoot by up to one standard vector. Keep the
        // persistent-state cap above the morsel target instead of equal to it.
        // Ordered scans with a warm VARCHAR dictionary can reach the full
        // 2M-row target without tripping the string-byte guard, so leave
        // headroom above the target to avoid overshooting max_input_rows.
        NATIVE_ORDERED_STRING_MORSEL_ROWS +
            NATIVE_PARALLEL_SCAN_BATCH_ROWS + STANDARD_VECTOR_SIZE,
        256ULL * 1024ULL * 1024ULL);
    unordered_set<idx_t> bound_dictionary_sources;
    const auto bind_dictionary = [&](idx_t source) {
        if (!bound_dictionary_sources.insert(source).second ||
            source >= plan.scan->output_types.size() ||
            plan.scan->output_types[source].id() != LogicalTypeId::VARCHAR) {
            return;
        }
        const auto *runtime = state.WarmVarcharDictionaryRequest(source);
        if (!runtime || !runtime->request.selected_decode_only ||
            !state.CanOmitVarcharRaw(plan, runtime->request)) {
            return;
        }
        if (source >= resident_slots.size() || resident_slots[source] < 0) {
            throw InternalException("persistent ordered Top-N dictionary slot is unavailable");
        }
        plan.aggregate_backend->BindRowTopNDictionary(
            *state.ordered_row_topn_program, resident_slots[source],
            runtime->handle.Program());
    };
    for (const auto &key : plan.ordered_sort_keys) {
        bind_dictionary(key.source_index);
    }
    bind_dictionary(output_source);
}

// Only one direct DISTINCT consumes these rows. Do not fold inputs used to
// build replayable batches, evaluate predicates, or compute other aggregates.
static idx_t FoldableStringDistinctSlot(const NativePlan &p, const TqexExecutionSourceState &s) {
    if (p.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN || p.aggregates.size() != 1 ||
        !p.aggregates[0].string_distinct || p.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        s.resident_cache_hit || s.resident_cache_build || s.resident_cache_entry ||
        s.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::OFF ||
        p.filter_root_index >= 0 || !p.filter_clauses.empty() || !p.string_filters.empty() ||
        ScanFiltersPushed(p) || !p.expression_outputs.empty() || !p.string_transforms.empty() || p.string_case)
        return DConstants::INVALID_INDEX;
    const auto slot = p.aggregates[0].backend_spec.input_index;
    if (slot < 0 || idx_t(slot) >= p.scan->output_types.size() ||
        p.scan->output_types[slot].id() != LogicalTypeId::VARCHAR)
        return DConstants::INVALID_INDEX;
    return idx_t(slot);
}

static void FoldRepeatedString(DataChunk &chunk, idx_t slot, SelectionVector &keep) {
    const idx_t n = chunk.size();
    if (n < 8) return;
    UnifiedVectorFormat f;
    chunk.data[slot].ToUnifiedFormat(n, f);
    const auto *values = UnifiedVectorFormat::GetData<string_t>(f);
    const auto first = f.sel->get_index(0);
    const bool valid = f.validity.RowIsValid(first);
    auto duplicate = [&](idx_t row) {
        const auto i = f.sel->get_index(row);
        return valid ? f.validity.RowIsValid(i) && values[first] == values[i] : !f.validity.RowIsValid(i);
    };
    // Sampling decides only whether folding is worthwhile, never equality.
    if (!duplicate(n / 4) && !duplicate(n / 2) && !duplicate(3 * n / 4)) return;
    keep.set_index(0, 0);
    idx_t count = 1;
    for (idx_t row = 1; row < n; ++row) {
        if (!duplicate(row)) keep.set_index(count++, row);
    }
    chunk.Slice(keep, count);
}

class NativeScanMorsel {
public:
    NativeScanMorsel(const NativePlan &plan_p,
                     const TqexExecutionSourceState &state, bool keep_binary_window_raw = false)
        : plan(plan_p), row_count(0),
          target_rows(ResidentUngroupedScanTargetRows(plan)),
          keep_binary_window_raw(keep_binary_window_raw),
          columns(plan.scan->output_types.size()),
          omit_raw_varchar(plan.scan->output_types.size(), false) {
        for (auto &aggregate : plan.aggregates) {
            if (aggregate.backend_spec.input_index >= 0 &&
                NumericCast<idx_t>(aggregate.backend_spec.input_index) < columns.size()) {
                const auto index = NumericCast<idx_t>(aggregate.backend_spec.input_index);
                columns[index].Initialize(plan.scan->output_types[index].id(),
                                          aggregate.string_distinct
                                              ? TQEX_BATCH_SCALAR_STRING
                                              : aggregate.backend_spec.scalar_type);
            }
            if (aggregate.decimal_product_sum) {
                D_ASSERT(aggregate.decimal_rhs_input_index >= 0);
                const auto rhs_index =
                    NumericCast<idx_t>(aggregate.decimal_rhs_input_index);
                D_ASSERT(rhs_index < columns.size());
                columns[rhs_index].Initialize(plan.scan->output_types[rhs_index].id(),
                                              TQEX_BATCH_SCALAR_INT64);
            }
        }
        if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
            D_ASSERT(plan.linear_input_index < columns.size());
            int32_t batch_scalar_type = 0;
            if (plan.linear_input_scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT32) {
                batch_scalar_type = TQEX_BATCH_SCALAR_INT32;
            } else if (plan.linear_input_scalar_type ==
                       TQEX_LINEAR_AGGREGATE_SCALAR_INT64) {
                batch_scalar_type = TQEX_BATCH_SCALAR_INT64;
            } else {
                throw InternalException("unsupported linear aggregate input scalar type");
            }
            columns[plan.linear_input_index].Initialize(
                plan.scan->output_types[plan.linear_input_index].id(), batch_scalar_type);
        }
        if (plan.kind == NativePlanKind::FILTERED_SCAN) {
            D_ASSERT(plan.filtered_output_sources.size() == plan.types.size());
            for (idx_t output_index = 0; output_index < plan.filtered_output_sources.size();
                 output_index++) {
                const auto scan_index = plan.filtered_output_sources[output_index];
                D_ASSERT(scan_index < columns.size());
                columns[scan_index].Initialize(
                    plan.scan->output_types[scan_index].id(),
                    BatchScalarTypeForLogical(plan.scan->output_types[scan_index]));
            }
        } else if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
            for (auto &key : plan.ordered_sort_keys) {
                D_ASSERT(key.source_index < columns.size());
                columns[key.source_index].Initialize(
                    plan.scan->output_types[key.source_index].id(),
                    BatchScalarTypeForLogical(plan.scan->output_types[key.source_index]));
            }
            for (auto output_index : plan.ordered_output_sources) {
                D_ASSERT(output_index < columns.size());
                columns[output_index].Initialize(
                    plan.scan->output_types[output_index].id(),
                    BatchScalarTypeForLogical(plan.scan->output_types[output_index]));
            }
        }
        for (const auto &request : plan.varchar_dictionary_requests) {
            if (request.scan_kind !=
                    NativeVarcharDictionaryScanKind::PRIMARY_SCAN ||
                request.output_source >= columns.size() ||
                request.rowid_source >= columns.size()) {
                throw InternalException(
                    "resident VARCHAR dictionary primary scan request is invalid");
            }
            columns[request.output_source].Initialize(
                LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING);
            columns[request.rowid_source].Initialize(
                LogicalTypeId::BIGINT, TQEX_BATCH_SCALAR_INT64);
        }
        for (idx_t input = 0; input < plan.filter_input_indices.size(); input++) {
            const auto index = plan.filter_input_indices[input];
            columns[index].Initialize(plan.scan->output_types[index].id(),
                                      plan.filter_input_scalar_types[input]);
        }
        for (idx_t input = 0; input < plan.expression_input_indices.size(); input++) {
            const auto index = plan.expression_input_indices[input];
            columns[index].Initialize(plan.scan->output_types[index].id(),
                                      plan.expression_input_scalar_types[input]);
        }
        for (auto &string_filter : plan.string_filters) {
            columns[string_filter.input_index].Initialize(LogicalTypeId::VARCHAR,
                                                          TQEX_BATCH_SCALAR_STRING);
        }
        for (const auto &request : plan.varchar_dictionary_requests) {
            if (!keep_binary_window_raw && state.CanOmitVarcharRaw(plan, request)) {
                omit_raw_varchar[request.output_source] = true;
            }
        }
        OmitPushedStringFilterOnlyColumns(plan, columns, omit_raw_varchar);
        if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
            plan.aggregate_backend.Metadata()->DeviceIndex() >= 0 &&
            !plan.varchar_dictionary_requests.empty()) {
            bool raw_strings = false;
            for (idx_t column = 0; column < columns.size(); ++column) {
                raw_strings |= columns[column].Active() &&
                    columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING &&
                    !omit_raw_varchar[column];
            }
            if (!raw_strings) {
                target_rows = NATIVE_SCAN_MORSEL_ROWS;
            }
        }
    }

    void Append(DataChunk &chunk) {
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                columns[column].Append(chunk.data[column], chunk.size());
            }
        }
        row_count += chunk.size();
    }

    Value ValueAt(idx_t column, idx_t row) const {
        D_ASSERT(column < columns.size());
        return columns[column].ValueAt(row, plan.scan->output_types[column]);
    }

    bool WouldExceedStringBudget(DataChunk &chunk) const {
        idx_t current_bytes = 0;
        idx_t incoming_bytes = 0;
        for (idx_t column = 0; column < columns.size(); column++) {
            if (!columns[column].Active() ||
                omit_raw_varchar[column] ||
                columns[column].ScalarType() != TQEX_BATCH_SCALAR_STRING) {
                continue;
            }
            current_bytes += columns[column].StringByteSize();
            UnifiedVectorFormat format;
            chunk.data[column].ToUnifiedFormat(chunk.size(), format);
            const auto strings = reinterpret_cast<const string_t *>(format.data);
            for (idx_t row = 0; row < chunk.size(); row++) {
                const auto source_index = format.sel->get_index(row);
                if (format.validity.RowIsValid(source_index)) {
                    incoming_bytes += strings[source_index].GetSize();
                }
            }
        }
        if (incoming_bytes > NATIVE_STRING_MORSEL_BYTES) {
            throw OutOfMemoryException(
                "one DuckDB scan chunk contains %llu bytes of required strings, above the %llu-byte native morsel cap",
                incoming_bytes, NATIVE_STRING_MORSEL_BYTES);
        }
        return current_bytes + incoming_bytes > NATIVE_STRING_MORSEL_BYTES;
    }

    bool Full() const {
        return row_count >= target_rows;
    }

    bool Empty() const {
        return row_count == 0;
    }

    // Tells ParallelChunkScan whether this morsel will consume the actual
    // VARCHAR bytes. Only then must the producer deep-copy the scan chunk;
    // dictionary-coded keys and pushed filter-only columns never read them.
    bool RequiresRawStrings() const {
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active() && !omit_raw_varchar[column] &&
                columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                return true;
            }
        }
        return false;
    }

    void Flush(TqexExecutionSourceState &state) {
        if (Empty()) {
            return;
        }
        NativeBatchGuard resident_batch(plan.aggregate_backend, row_count);
        vector<int32_t> resident_slots(plan.runtime_input_count, -1);
        int32_t raw_column_count = 0;
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                if (columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                    resident_slots[column] = plan.aggregate_backend->AddBatchStringColumn(
                        resident_batch.Get(), columns[column].StringOffsets(),
                        columns[column].StringBytes(), columns[column].StringByteLength(),
                        columns[column].Validity(), nullptr);
                } else {
                    resident_slots[column] = plan.aggregate_backend->AddBatchColumn(
                        resident_batch.Get(), columns[column].Data(), columns[column].ScalarType(),
                        columns[column].Validity());
                }
                raw_column_count = std::max<int32_t>(
                    raw_column_count, resident_slots[column] + 1);
            }
        }
        vector<int64_t> dictionary_string_bytes;
        dictionary_string_bytes.reserve(
            plan.varchar_dictionary_requests.size());
        for (const auto &request : plan.varchar_dictionary_requests) {
            dictionary_string_bytes.push_back(NumericCast<int64_t>(
                omit_raw_varchar[request.output_source]
                    ? 0
                    : columns[request.output_source].StringByteSize()));
        }
        idx_t dictionary_batch_bytes = row_count;
        for (idx_t column = 0; column < columns.size(); ++column) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                dictionary_batch_bytes += columns[column].ResidentByteSize();
            }
        }
        bool dictionary_full_range_cache_backed = false;
        auto dictionary_live_reservations =
            state.PrepareVarcharDictionaryBatch(
                plan, resident_batch.Get(), resident_slots,
                NumericCast<int64_t>(row_count), dictionary_string_bytes,
                dictionary_batch_bytes, &dictionary_full_range_cache_backed);
        (void)dictionary_live_reservations;
        if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN &&
            plan.linear_filter_fusion_selected) {
            D_ASSERT(state.linear_aggregate_program);
            plan.aggregate_backend->UpdateFilteredLinearFromBatch(
                *state.linear_aggregate_program, resident_batch.Get(),
                resident_slots[plan.linear_input_index]);
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }
        ApplyPreparedScalarPrograms(
            plan, state, resident_batch.Get(), resident_slots);
        if (plan.kind == NativePlanKind::FILTERED_SCAN) {
            auto selected_rows =
                plan.aggregate_backend->ExportBatchSelection(resident_batch.Get());
            D_ASSERT(state.filtered_output_columns.size() ==
                     plan.filtered_output_sources.size());
            for (auto row_index : selected_rows) {
                const auto row = NumericCast<idx_t>(row_index);
                for (idx_t output_index = 0;
                     output_index < plan.filtered_output_sources.size(); output_index++) {
                    const auto scan_index = plan.filtered_output_sources[output_index];
                    state.filtered_output_columns[output_index].push_back(
                        columns[scan_index].ValueAt(row, plan.types[output_index]));
                }
            }
            if (state.resident_cache_build && CanUseFilteredResidentCache(plan) &&
                state.AdoptResidentBatch(
                    resident_batch.Get(), std::move(resident_slots),
                    dictionary_batch_bytes * 2, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                resident_batch.Release();
                // Retain raw host values for selected-row export; predicates
                // and their result selections are recomputed on every replay.
                state.resident_cache_entry->batches.back().ordered_host_columns =
                    make_shared_ptr<vector<NativeHostColumnBuffer>>(columns);
            }
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }
        if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
            D_ASSERT(state.linear_aggregate_program);
            plan.aggregate_backend->UpdateLinearFromBatch(
                *state.linear_aggregate_program, resident_batch.Get(),
                resident_slots[plan.linear_input_index]);
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }
        state.UpdateUngroupedAggregates(
            plan, resident_batch.Get(), resident_slots);
        idx_t resident_byte_size = row_count;
        for (idx_t column = 0; column < columns.size(); ++column) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                resident_byte_size += columns[column].ResidentByteSize();
            }
        }
        const bool resident_dictionary_hit =
            state.varchar_dictionary_hit_mode &&
            !state.varchar_dictionary_requests.empty();
        if ((state.CanAdoptResidentBatch(dictionary_full_range_cache_backed) ||
             resident_dictionary_hit) &&
            state.AdoptResidentBatch(resident_batch.Get(),
                                     std::move(resident_slots),
                                     resident_byte_size, raw_column_count,
                                     NumericCast<int64_t>(row_count))) {
            resident_batch.Release();
        }
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
    }

    void FlushOrdered(TqexExecutionSourceState &state, Value *seed_bound = nullptr) {
        if (Empty()) {
            return;
        }
        D_ASSERT(plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN);
        if (TryHostWindow(state, seed_bound)) return;
        NativeBatchGuard resident_batch(plan.aggregate_backend, row_count);
        vector<int32_t> resident_slots(plan.runtime_input_count, -1);
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                if (columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                    resident_slots[column] = plan.aggregate_backend->AddBatchStringColumn(
                        resident_batch.Get(), columns[column].StringOffsets(),
                        columns[column].StringBytes(), columns[column].StringByteLength(),
                        columns[column].Validity(), nullptr);
                } else {
                    resident_slots[column] = plan.aggregate_backend->AddBatchColumn(
                        resident_batch.Get(), columns[column].Data(), columns[column].ScalarType(),
                        columns[column].Validity());
                }
            }
        }
        vector<int64_t> dictionary_string_bytes;
        dictionary_string_bytes.reserve(
            plan.varchar_dictionary_requests.size());
        for (const auto &request : plan.varchar_dictionary_requests) {
            dictionary_string_bytes.push_back(NumericCast<int64_t>(
                omit_raw_varchar[request.output_source]
                    ? 0
                    : columns[request.output_source].StringByteSize()));
        }
        idx_t dictionary_batch_bytes = row_count;
        for (idx_t column = 0; column < columns.size(); ++column) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                dictionary_batch_bytes += columns[column].ResidentByteSize();
            }
        }
        bool dictionary_full_range_cache_backed = false;
        auto dictionary_live_reservations =
            state.PrepareVarcharDictionaryBatch(
                plan, resident_batch.Get(), resident_slots,
                NumericCast<int64_t>(row_count), dictionary_string_bytes,
                dictionary_batch_bytes, &dictionary_full_range_cache_backed);
        (void)dictionary_live_reservations;
        int32_t raw_column_count = 0;
        for (auto slot : resident_slots) {
            raw_column_count = std::max(raw_column_count, slot + 1);
        }
        ApplyPreparedScalarPrograms(
            plan, state, resident_batch.Get(), resident_slots);

        if (CanUseOrderedPersistentTopN(plan)) {
            EnsureOrderedRowTopNProgram(plan, state, resident_slots);
            plan.aggregate_backend->UpdateRowTopN(
                *state.ordered_row_topn_program, resident_batch.Get());
            // Only retain immutable full-domain views. Their dictionary owners
            // and leases are pinned by the enclosing input-cache entry; this
            // reservation covers the selection and owned numeric input columns.
            if (state.resident_cache_build &&
                CanUseOrderedPersistentResidentCache(plan) &&
                dictionary_full_range_cache_backed &&
                dictionary_live_reservations.empty() &&
                state.AdoptResidentBatch(
                    resident_batch.Get(), std::move(resident_slots),
                    dictionary_batch_bytes, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                state.resident_cache_entry->batches.back().dictionary_sidecars_retained = true;
                resident_batch.Release();
                if (state.resident_cache_entry->batches.size() == 1) {
                    (void)TryPrepareRowTopNWindow(
                        plan, state.resident_cache_entry->batches.back(),
                        *state.varchar_dictionary_ledger);
                }
            }
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }

        vector<tqex_sort_batch_key_spec> sort_keys;
        sort_keys.reserve(plan.ordered_sort_keys.size());
        for (auto &key : plan.ordered_sort_keys) {
            if (key.source_index >= resident_slots.size() || resident_slots[key.source_index] < 0) {
                throw InternalException("native ordered scan sort key is not materialized");
            }
            sort_keys.push_back({resident_slots[key.source_index], SortScalarTypeForLogical(key.type),
                                 key.order_type != 0 ? 1 : 0, key.null_order != 0 ? 1 : 0});
        }
        auto selected_rows =
            OrderedSortRowIndices(plan, resident_batch.Get(), sort_keys);
        for (auto row_index : selected_rows) {
            const auto row = NumericCast<idx_t>(row_index);
            for (idx_t index = 0; index < plan.ordered_sort_keys.size(); index++) {
                state.ordered_candidate_columns[index].AppendValue(
                    ValueAt(plan.ordered_sort_keys[index].source_index, row));
            }
            for (idx_t output = 0; output < plan.ordered_output_sources.size(); output++) {
                const auto source_index = plan.ordered_output_sources[output];
                state.ordered_candidate_columns[plan.ordered_sort_keys.size() + output]
                    .AppendValue(ValueAt(source_index, row));
            }
        }
        PruneOrderedCandidates(state, plan);
        ++state.ordered_candidate_runs;
        if (state.resident_cache_build && CanUseOrderedResidentCache(plan) &&
            (plan.varchar_dictionary_requests.empty() || dictionary_full_range_cache_backed) &&
            dictionary_live_reservations.empty()) {
            // Account for both GPU input and retained numeric host columns.
            // The dictionary views are already owned by the shared ledger.
            if (state.AdoptResidentBatch(resident_batch.Get(), std::move(resident_slots),
                    dictionary_batch_bytes * 2, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                resident_batch.Release();
                state.resident_cache_entry->batches.back().ordered_host_columns =
                    make_shared_ptr<vector<NativeHostColumnBuffer>>(columns);
            }
        }

        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
    }

    bool CanUseHostWindow(const TqexExecutionSourceState &state) const {
        if ((!CanUseOrderedPersistentTopN(plan) && !CanUseLateFetchWindow(plan)) || !ScanFiltersPushed(plan) || state.resident_cache_hit ||
            state.resident_cache_build || plan.aggregate_backend.Metadata()->DeviceIndex()<0 ||
            (!keep_binary_window_raw && !state.CanReadRawVarchar(plan)) ||
            plan.filter_program || !plan.filter_clauses.empty() || plan.expression_program || plan.fused_expression_program ||
            !plan.expression_instructions.empty() || plan.string_case || !plan.string_transforms.empty() ||
            plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size()>2 || OrderedWindowLimit(plan)>32)
            return false;
        for (const auto &key:plan.ordered_sort_keys) {
            const auto id=key.type.id();
            if (omit_raw_varchar[key.source_index] || (id!=LogicalTypeId::INTEGER && id!=LogicalTypeId::BIGINT &&
                id!=LogicalTypeId::TIMESTAMP && id!=LogicalTypeId::VARCHAR)) return false;
        }
        for (auto index:plan.ordered_output_sources) if (omit_raw_varchar[index]) return false;
        return plan.aggregate_backend.Metadata()->HostWindowAPI()!=nullptr;
    }
private:
    bool TryHostWindow(TqexExecutionSourceState &state, Value *bound) {
        if (!CanUseHostWindow(state)) return false;
        plan.aggregate_backend.Wait();
        const auto api=plan.aggregate_backend.Metadata()->HostWindowAPI();
        const auto window=OrderedWindowLimit(plan);
        auto select=[&](const vector<NativeHostColumnBuffer> &inputs, idx_t n, bool merged) {
            tqex_host_window_key keys[2]{};
            for (idx_t i=0;i<plan.ordered_sort_keys.size();++i) {
                const auto &spec=plan.ordered_sort_keys[i]; const auto &col=inputs[merged?i:spec.source_index];
                const auto type=SortScalarTypeForLogical(spec.type);
                const bool str=type==TQEX_SORT_SCALAR_STRING;
                keys[i]={type,spec.order_type,spec.null_order,str?col.StringOffsets():col.Data(),col.Validity(),
                    str?col.StringBytes():nullptr,str?col.StringByteLength():0};
            }
            vector<int64_t> rows(std::min(n,window)); char msg[256]{};
            if (api(keys,plan.ordered_sort_keys.size(),n,window,plan.aggregate_backend.Metadata()->DeviceIndex(),
                rows.data(),rows.size(),msg,sizeof(msg))) throw ExecutorException("ROCm host window failed: %s",msg);
            return rows;
        };
        auto append=[&](vector<NativeHostColumnBuffer> &target,const vector<NativeHostColumnBuffer> &inputs,
                         const vector<int64_t> &rows,bool merged) {
            for (idx_t i=0;i<target.size();++i) {
                const auto src=OrderedCandidateSourceIndex(plan,i);
                for (const auto row:rows) target[i].AppendValue(inputs[merged?i:src].ValueAt(row,plan.scan->output_types[src]));
            }
        };
        InitializeOrderedCandidateColumns(state,plan);
        const auto rows=select(columns,row_count,false);
        auto &candidates=state.ordered_candidate_columns;
        const auto prior=candidates.front().RowCount();
        append(candidates,columns,rows,false);
        if (prior) {
            const auto selected=select(candidates,prior+rows.size(),true);
            auto combined=std::move(candidates);
            candidates.clear();
            InitializeOrderedCandidateColumns(state,plan);
            append(candidates,combined,selected,true);
        }
        state.ordered_candidate_runs=1; // candidate columns always contain one merged sorted run
        if (bound && candidates.front().RowCount()==window)
            *bound=candidates.front().ValueAt(window-1,plan.ordered_sort_keys.front().type);
        for(auto &col:columns) col.Reset();
        row_count=0;
        return true;
    }
    const NativePlan &plan;
    idx_t row_count;
    idx_t target_rows;
    bool keep_binary_window_raw;
    vector<NativeHostColumnBuffer> columns;
    vector<bool> omit_raw_varchar;
};

// A range is only a guess about selectivity. It becomes a proof once its
// inclusive scan has produced a full window: all omitted keys are strictly
// worse (or NULLS LAST). A short range must leave the ordinary cursor intact.
static bool TryOrderedRangeWindow(ExecutionContext &ctx, const NativePlan &plan,
                                  TqexExecutionSourceState &state, idx_t workers) {
    if (!CanUseLateFetchWindow(plan) || workers < 2 || !state.CanReadRawVarchar(plan) ||
        state.resident_cache_hit || state.resident_cache_build || !plan.scan->projection_ids.empty()) return false;
    const auto &scan = *plan.scan;
    const auto &key = plan.ordered_sort_keys.front();
    if (key.type != LogicalType::TIMESTAMP || key.source_index >= scan.column_ids.size() ||
        scan.function.name != "seq_scan" || !scan.bind_data) return false;
    const auto &column = scan.column_ids[key.source_index];
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    if (column.IsRowIdColumn() || column.IsEmptyColumn() || !bind.table.IsDuckTable() ||
        !bind.table.ParentCatalog().GetAttached().IsReadOnly()) return false;
    auto &table = bind.table.Cast<DuckTableEntry>();
    const auto rows = table.GetStorage().GetTotalRows();
    if (rows < 1000000) return false;
    auto stats = table.GetStatistics(ctx.client, NumericCast<column_t>(column.GetPrimaryIndex()));
    if (!stats || !NumericStats::HasMinMax(*stats)) return false;
    const auto minimum = NumericStats::Min(*stats), maximum = NumericStats::Max(*stats);
    if (minimum.IsNull() || maximum.IsNull() || minimum.type() != key.type || maximum.type() != key.type) return false;
    const auto lo = minimum.GetValue<timestamp_t>().value, hi = maximum.GetValue<timestamp_t>().value;
    if (lo >= hi) return false;
    const auto window = OrderedWindowLimit(plan);
    const auto group_rows = table.GetStorage().GetRowGroupSize();
    if (!group_rows) return false;
    const auto divisor = std::max<uint64_t>(2, rows / group_rows / workers);
    const auto step = int64_t((uint64_t(hi) - uint64_t(lo)) / divisor);
    const auto pivot = Value::TIMESTAMP(timestamp_t(key.order_type ? hi - step : lo + step));
    auto filters = scan.table_filters->Copy();
    filters->PushFilter(ColumnIndex(key.source_index), make_uniq<ConstantFilter>(key.order_type ?
        ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_LESSTHANOREQUALTO, pivot));
    auto runtime = CreateNativeScanRuntimeState(ctx, scan, filters.get());
    if (!runtime.global_state || !runtime.local_state) return false;
    NativeScanMorsel probe(plan, state);
    if (!probe.CanUseHostWindow(state)) return false;
    const auto producers = plan.aggregate_backend.ready.valid() ? workers-1 : workers;
    ParallelChunkScan source(ctx, scan, runtime.global_state.get(), producers, runtime.local_state.get(),
                             probe.RequiresRawStrings(), &key, nullptr, filters.get());
    plan.aggregate_backend.Wait();
    idx_t matches = 0;
    while (auto *chunk = source.Next()) {
        probe.Append(*chunk);
        matches += chunk->size();
        if (matches >= window && probe.Full()) probe.FlushOrdered(state);
    }
    if (std::getenv("TQEX_BOUND_PROFILE")) std::fprintf(stderr,"ordered range matches=%llu window=%llu\n",
        (unsigned long long)matches, (unsigned long long)window);
    if (matches < window) return false;
    probe.FlushOrdered(state);
    return true;
}

class NativeGroupedScanMorsel {
public:
    NativeGroupedScanMorsel(const NativePlan &plan_p,
                            const TqexExecutionSourceState &state)
        : plan(plan_p), row_count(0),
          target_rows(GroupedScanTargetRows(plan)),
          columns(plan.scan->output_types.size()),
          omit_raw_varchar(plan.scan->output_types.size(), false) {
        if (plan.requires_group_key_encoding && !plan.grouped_keys.empty()) {
            for (auto &key : plan.grouped_keys) {
                D_ASSERT(key.runtime_source_index < plan.runtime_input_count);
                if (key.runtime_source_index < columns.size()) {
                    columns[key.runtime_source_index].Initialize(
                        key.logical_type.id(),
                        BatchScalarTypeForLogical(key.logical_type));
                }
            }
        } else {
            D_ASSERT(plan.grouped_group_key_input_index < columns.size());
            columns[plan.grouped_group_key_input_index].Initialize(
                plan.grouped_group_key_type.id(),
                plan.requires_group_key_encoding
                    ? BatchScalarTypeForLogical(plan.grouped_group_key_type)
                    : plan.grouped_group_key_scalar_type);
        }
        for (auto &aggregate : plan.grouped_aggregates) {
            if (aggregate.string_min) {
                if (aggregate.runtime_input_index >= columns.size() ||
                    plan.scan->output_types[aggregate.runtime_input_index]
                            .id() != LogicalTypeId::VARCHAR) {
                    throw InternalException(
                        "native grouped string MIN input is not a direct VARCHAR scan column");
                }
                columns[aggregate.runtime_input_index].Initialize(
                    LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING);
                continue;
            }
            if (aggregate.backend_spec.input_index >= 0 &&
                NumericCast<idx_t>(aggregate.backend_spec.input_index) < columns.size()) {
                const auto index = NumericCast<idx_t>(aggregate.backend_spec.input_index);
                columns[index].Initialize(plan.scan->output_types[index].id(),
                                          aggregate.backend_spec.scalar_type);
            }
        }
        for (idx_t input = 0; input < plan.filter_input_indices.size(); input++) {
            const auto index = plan.filter_input_indices[input];
            columns[index].Initialize(plan.scan->output_types[index].id(),
                                      plan.filter_input_scalar_types[input]);
        }
        for (idx_t input = 0; input < plan.expression_input_indices.size(); input++) {
            const auto index = plan.expression_input_indices[input];
            columns[index].Initialize(plan.scan->output_types[index].id(),
                                      plan.expression_input_scalar_types[input]);
        }
        for (auto &string_filter : plan.string_filters) {
            columns[string_filter.input_index].Initialize(LogicalTypeId::VARCHAR,
                                                          TQEX_BATCH_SCALAR_STRING);
        }
        for (auto &transform : plan.string_transforms) {
            if (transform.input_index >= columns.size() ||
                transform.output_index < columns.size() ||
                transform.output_index >= plan.runtime_input_count ||
                plan.scan->output_types[transform.input_index].id() !=
                    LogicalTypeId::VARCHAR) {
                throw InternalException(
                    "native grouped string transform runtime mapping is invalid");
            }
            columns[transform.input_index].Initialize(
                LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING);
        }
        if (plan.string_case) {
            const auto &string_case = *plan.string_case;
            int32_t cond_left_scalar_type = -1;
            int32_t cond_right_scalar_type = -1;
            if (string_case.cond_left_input_index >= columns.size() ||
                string_case.cond_right_input_index >= columns.size() ||
                string_case.source_input_index >= columns.size() ||
                string_case.condition_output_index < columns.size() ||
                string_case.condition_output_index >=
                    plan.runtime_input_count ||
                string_case.output_index < columns.size() ||
                string_case.output_index >= plan.runtime_input_count ||
                !TryMapBatchScalarType(
                    plan.scan
                        ->output_types[string_case.cond_left_input_index],
                    cond_left_scalar_type) ||
                (cond_left_scalar_type != TQEX_BATCH_SCALAR_INT32 &&
                 cond_left_scalar_type != TQEX_BATCH_SCALAR_INT64) ||
                !TryMapBatchScalarType(
                    plan.scan
                        ->output_types[string_case.cond_right_input_index],
                    cond_right_scalar_type) ||
                (cond_right_scalar_type != TQEX_BATCH_SCALAR_INT32 &&
                 cond_right_scalar_type != TQEX_BATCH_SCALAR_INT64) ||
                plan.scan->output_types[string_case.source_input_index]
                        .id() != LogicalTypeId::VARCHAR) {
                throw InternalException(
                    "native grouped string CASE runtime mapping is invalid");
            }
            columns[string_case.cond_left_input_index].Initialize(
                plan.scan->output_types[string_case.cond_left_input_index]
                    .id(),
                cond_left_scalar_type);
            columns[string_case.cond_right_input_index].Initialize(
                plan.scan->output_types[string_case.cond_right_input_index].id(),
                cond_right_scalar_type);
            columns[string_case.source_input_index].Initialize(
                LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING);
        }
        for (const auto &request : plan.varchar_dictionary_requests) {
            if (request.scan_kind !=
                    NativeVarcharDictionaryScanKind::PRIMARY_SCAN ||
                request.output_source >= columns.size() ||
                request.rowid_source >= columns.size()) {
                throw InternalException(
                    "resident grouped VARCHAR dictionary request is invalid");
            }
            columns[request.output_source].Initialize(
                LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING);
            columns[request.rowid_source].Initialize(
                LogicalTypeId::BIGINT, TQEX_BATCH_SCALAR_INT64);
            if (state.CanOmitVarcharRaw(plan, request)) {
                omit_raw_varchar[request.output_source] = true;
            }
        }
        OmitPushedStringFilterOnlyColumns(plan, columns, omit_raw_varchar);
        if (target_rows < NATIVE_SCAN_MORSEL_ROWS) {
            bool requires_raw_varchar = false;
            for (idx_t column = 0; column < columns.size(); ++column) {
                if (columns[column].Active() &&
                    columns[column].ScalarType() ==
                        TQEX_BATCH_SCALAR_STRING &&
                    !omit_raw_varchar[column]) {
                    requires_raw_varchar = true;
                    break;
                }
            }
            if (!requires_raw_varchar) {
                // A warm authoritative dictionary supplies category codes to
                // the predicate LUT.  With no remaining raw VARCHAR consumer,
                // this is a numeric grouped morsel and can amortize the scan,
                // H2D copies, composite-key encoding, and grouped updates over
                // the regular 2M-row target.
                target_rows = NATIVE_SCAN_MORSEL_ROWS;
            }
        }
    }

    void AppendBudgeted(DataChunk &chunk, TqexExecutionSourceState &state) {
        idx_t current_bytes = 0;
        idx_t incoming_bytes = 0;
        measured_bytes.resize(columns.size(), -1);
        for (idx_t column = 0; column < columns.size(); column++) {
            if (!columns[column].Active() ||
                omit_raw_varchar[column] ||
                columns[column].ScalarType() != TQEX_BATCH_SCALAR_STRING) {
                continue;
            }
            current_bytes += columns[column].StringByteSize();
            UnifiedVectorFormat format;
            chunk.data[column].ToUnifiedFormat(chunk.size(), format);
            const auto strings = reinterpret_cast<const string_t *>(format.data);
            idx_t bytes = 0;
            for (idx_t row = 0; row < chunk.size(); row++) {
                const auto source_index = format.sel->get_index(row);
                if (format.validity.RowIsValid(source_index)) {
                    bytes += strings[source_index].GetSize();
                }
            }
            measured_bytes[column] = NumericCast<int64_t>(bytes);
            incoming_bytes += bytes;
        }
        if (incoming_bytes > NATIVE_STRING_MORSEL_BYTES) {
            throw OutOfMemoryException(
                "one DuckDB scan chunk contains %llu bytes of required strings, above the %llu-byte native morsel cap",
                incoming_bytes, NATIVE_STRING_MORSEL_BYTES);
        }
        if (current_bytes + incoming_bytes > NATIVE_STRING_MORSEL_BYTES) {
            Flush(state);
        }
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                columns[column].Append(chunk.data[column], chunk.size(), measured_bytes[column]);
            }
        }
        row_count += chunk.size();
    }

    bool Full() const {
        return row_count >= target_rows;
    }

    bool Empty() const {
        return row_count == 0;
    }

    // Grouped string transforms need real raw VARCHAR bytes; direct
    // dictionary-coded group keys do not and stay zero-copy.
    bool RequiresRawStrings() const {
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active() && !omit_raw_varchar[column] &&
                columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                return true;
            }
        }
        return false;
    }

    void Flush(TqexExecutionSourceState &state) {
        if (Empty()) {
            return;
        }
        already_flushed = true;
        D_ASSERT(state.grouped_dictionary_count_once_enabled ||
                 state.grouped_dictionary_distinct_once_enabled ||
                 state.grouped_multi_key_count_once_enabled ||
                 state.grouped_unique_count_enabled ||
                 state.grouped_distinct_once_enabled || state.grouped_state);
        NativeBatchGuard resident_batch(plan.aggregate_backend, row_count);
        vector<int32_t> resident_slots(plan.runtime_input_count, -1);
        int32_t raw_column_count = 0;
        for (idx_t column = 0; column < columns.size(); column++) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                if (columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                    resident_slots[column] = plan.aggregate_backend->AddBatchStringColumn(
                        resident_batch.Get(), columns[column].StringOffsets(),
                        columns[column].StringBytes(), columns[column].StringByteLength(),
                        columns[column].Validity(), nullptr);
                } else {
                    resident_slots[column] = plan.aggregate_backend->AddBatchColumn(
                        resident_batch.Get(), columns[column].Data(), columns[column].ScalarType(),
                        columns[column].Validity());
                }
                raw_column_count = std::max<int32_t>(
                    raw_column_count, resident_slots[column] + 1);
            }
        }
        vector<int64_t> dictionary_string_bytes;
        dictionary_string_bytes.reserve(
            plan.varchar_dictionary_requests.size());
        for (const auto &request : plan.varchar_dictionary_requests) {
            dictionary_string_bytes.push_back(NumericCast<int64_t>(
                omit_raw_varchar[request.output_source]
                    ? 0
                    : columns[request.output_source].StringByteSize()));
        }
        idx_t dictionary_batch_bytes = row_count;
        for (idx_t column = 0; column < columns.size(); ++column) {
            if (columns[column].Active() && !omit_raw_varchar[column]) {
                dictionary_batch_bytes += columns[column].ResidentByteSize();
            }
        }
        bool dictionary_full_range_cache_backed = false;
        auto dictionary_live_reservations =
            state.PrepareVarcharDictionaryBatch(
                plan, resident_batch.Get(), resident_slots,
                NumericCast<int64_t>(row_count), dictionary_string_bytes,
                dictionary_batch_bytes,
                &dictionary_full_range_cache_backed);
        (void)dictionary_live_reservations;
        const auto retain_count_sidecars = (state.prepared_count_window_candidate || state.prepared_multi_count_input_candidate ||
                                          state.prepared_multi_distinct_input_candidate || state.prepared_avg_input_candidate) &&
                                          dictionary_full_range_cache_backed;
        const auto *sidecar_trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (sidecar_trace && std::strcmp(sidecar_trace, "1") == 0 &&
            (state.prepared_multi_count_window_candidate || state.prepared_multi_distinct_input_candidate)) {
            std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE phase=flush rows=%llu full_range=%d retain=%d "
                "live_reservations=%llu cache_build=%d multi_once=%d raw_columns=%d\n",
                static_cast<unsigned long long>(row_count), int(dictionary_full_range_cache_backed), int(retain_count_sidecars),
                static_cast<unsigned long long>(dictionary_live_reservations.size()), int(state.resident_cache_build),
                int(state.grouped_multi_key_count_once_enabled), raw_column_count);
        }
        if (CanReplayGroupedStringMin(plan) || retain_count_sidecars) {
            // Retain immutable dictionary inputs, not query-local transforms.
            // The cache key includes dictionary lineage and pins its owner.
            for (auto slot : resident_slots) {
                raw_column_count = std::max(raw_column_count, slot + 1);
            }
        }
        ApplyPreparedScalarPrograms(
            plan, state, resident_batch.Get(), resident_slots);
        shared_ptr<NativeExactCodeDomain> case_order_domain;
        ApplyPreparedStringCase(
            plan, state, resident_batch.Get(), resident_slots, &case_order_domain);
        ApplyPreparedStringTransforms(
            plan, state, resident_batch.Get(), resident_slots);
        if (state.grouped_multi_key_count_once_enabled) {
            const auto &shape = state.multi_key_count_once_qualification.shape;
            state.grouped_multi_key_count_once_rows =
                ExecuteMultiKeyCountWindow(plan, state, resident_batch.Get(), resident_slots,
                                          nullptr, case_order_domain);
            case_order_domain.reset();
            const auto selected_count =
                state.grouped_multi_key_count_once_rows.rows.size();
            state.grouped_multi_key_case_values.resize(shape.key_count);
            state.grouped_multi_key_dictionary_values.resize(shape.key_count);
            NativeSelectedVarcharByteBudget selected_budget;
            for (idx_t key = 0; key < shape.key_count; ++key) {
                const auto &key_spec = plan.grouped_keys[key];
                if (key_spec.dictionary_kind ==
                    NativeGroupedKeySpec::DictionaryKind::NONE) {
                    continue;
                }
                vector<int32_t> codes(selected_count);
                vector<uint8_t> validity(selected_count);
                for (idx_t row = 0; row < selected_count; ++row) {
                    codes[row] = NumericCast<int32_t>(
                        state.grouped_multi_key_count_once_rows.rows[row]
                            .key_values[key]);
                    validity[row] = NumericCast<uint8_t>(
                        state.grouped_multi_key_count_once_rows.rows[row]
                            .key_validity[key]);
                }
                if (key_spec.dictionary_kind ==
                    NativeGroupedKeySpec::DictionaryKind::STRING_CASE) {
                    state.grouped_multi_key_case_values[key] =
                        plan.aggregate_backend->ExportStringCaseDictionarySelected(
                            *state.grouped_string_case_dictionary_result,
                            codes, validity, selected_budget.RemainingBytes());
                    selected_budget.PreflightAndReserve(
                        NumericCast<int64_t>(state.grouped_multi_key_case_values[key].bytes.size()),
                        "multi-key CASE output");
                } else {
                    const auto *runtime = state.WarmVarcharDictionaryRequest(
                        key_spec.dictionary_source_index);
                    if (!runtime || !runtime->handle.Valid()) {
                        throw InternalException(
                            "native multi-key direct dictionary is unavailable");
                    }
                    state.grouped_multi_key_dictionary_values[key] =
                        runtime->handle.Backend()->ExportSelectedStringDictionary(
                            *runtime->handle.Program(), codes, validity,
                            selected_budget.RemainingBytes());
                    selected_budget.PreflightAndReserve(
                        NumericCast<int64_t>(state.grouped_multi_key_dictionary_values[key].bytes.size()),
                        "multi-key dictionary output");
                }
            }
            state.grouped_multi_key_count_once_consumed = true;
            state.grouped_multi_key_count_once_output_end = selected_count;
            idx_t resident_bytes = row_count;
            for (idx_t column = 0; column < columns.size(); ++column) {
                if (columns[column].Active() && !omit_raw_varchar[column]) {
                    resident_bytes += columns[column].ResidentByteSize();
                }
            }
            if (state.CanAdoptResidentBatch(dictionary_full_range_cache_backed) &&
                state.AdoptResidentBatch(
                    resident_batch.Get(), std::move(resident_slots),
                    resident_bytes, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                state.resident_cache_entry->batches.back().dictionary_sidecars_retained = retain_count_sidecars;
                resident_batch.Release();
                state.MaybePrewarmPreparedMultiCountWindow(plan);
                state.MaybePrewarmPreparedMultiDistinctWindow(plan);
            }
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }
        state.MaybePrepareGroupedTopNPipeline(
            plan, resident_batch.Get(), resident_slots,
            NumericCast<int64_t>(row_count),
            dictionary_full_range_cache_backed);
        if (plan.grouped_group_key_input_index >= resident_slots.size() ||
            resident_slots[plan.grouped_group_key_input_index] < 0) {
            throw InternalException(
                "native grouped resident group-key slot is unavailable");
        }
        int32_t group_slot = resident_slots[plan.grouped_group_key_input_index];
        if (state.grouped_dictionary_count_once_enabled) {
            if (state.grouped_dictionary_count_once_consumed) {
                throw InternalException(
                    "native grouped dictionary count-once scan exceeded one resident morsel");
            }
            if (row_count > TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS) {
                throw InternalException(
                    "native grouped dictionary count-once morsel exceeds its admitted row cap");
            }
            state.grouped_dictionary_count_once_rows =
                plan.aggregate_backend
                    ->ExportDictionaryCountOnceOrderedWindow(
                        resident_batch.Get(), group_slot,
                        plan.grouped_order_descending[0] != 0,
                        plan.grouped_order_nulls_first[0] != 0,
                        plan.grouped_limit, plan.grouped_offset);
            state.grouped_dictionary_count_once_consumed = true;
            if (!dictionary_full_range_cache_backed ||
                !dictionary_live_reservations.empty()) {
                throw ExecutorException(
                    "native grouped dictionary count-once requires a zero-materialization full-range dictionary attach (rows=%llu, full_range=%d, reservations=%llu)",
                    row_count, dictionary_full_range_cache_backed ? 1 : 0,
                    dictionary_live_reservations.size());
            }
            if (state.CanAdoptResidentBatch(
                    dictionary_full_range_cache_backed) &&
                state.AdoptResidentBatch(
                    resident_batch.Get(), std::move(resident_slots),
                    dictionary_batch_bytes, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                state.resident_cache_entry->batches.back().dictionary_sidecars_retained = retain_count_sidecars;
                resident_batch.Release();
                state.MaybePrewarmPreparedMultiDistinctWindow(plan);
            }
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }
        if (state.grouped_dictionary_distinct_once_enabled) {
            if (state.grouped_dictionary_distinct_once_result) {
                throw InternalException(
                    "native grouped dictionary distinct-once scan exceeded one resident morsel");
            }
            if (row_count > TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS) {
                throw InternalException(
                    "native grouped dictionary distinct-once morsel exceeds its admitted row cap");
            }
            const auto value_source = NumericCast<idx_t>(
                plan.grouped_aggregates[0].backend_spec.input_index);
            if (value_source >= resident_slots.size() ||
                resident_slots[value_source] < 0) {
                throw InternalException(
                    "native grouped dictionary distinct-once value slot is unavailable");
            }
            state.grouped_dictionary_distinct_once_result =
                plan.aggregate_backend->CreateGroupedDictionaryDistinctOnce(
                    resident_batch.Get(), group_slot,
                    resident_slots[value_source],
                    NumericCast<int64_t>(
                        TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS),
                    plan.grouped_order_descending[0] != 0,
                    plan.grouped_order_nulls_first[0] != 0,
                    plan.grouped_limit, plan.grouped_offset);
            if (!dictionary_full_range_cache_backed ||
                !dictionary_live_reservations.empty()) {
                throw ExecutorException(
                    "native grouped dictionary distinct-once requires a zero-materialization full-range dictionary attach");
            }
            if (state.CanAdoptResidentBatch(
                    dictionary_full_range_cache_backed) &&
                state.AdoptResidentBatch(
                    resident_batch.Get(), std::move(resident_slots),
                    dictionary_batch_bytes, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                state.resident_cache_entry->batches.back().dictionary_sidecars_retained = retain_count_sidecars;
                resident_batch.Release();
                state.MaybePrewarmPreparedMultiDistinctWindow(plan);
            }
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }
        if (state.grouped_distinct_once_enabled) {
            if (state.grouped_distinct_once_result) {
                throw InternalException(
                    "native grouped distinct-once scan exceeded one resident morsel");
            }
            const auto value_source = NumericCast<idx_t>(
                plan.grouped_aggregates[0].backend_spec.input_index);
            if (value_source >= resident_slots.size() ||
                resident_slots[value_source] < 0) {
                throw InternalException(
                    "native grouped distinct-once value slot is unavailable");
            }
            state.grouped_distinct_once_result =
                plan.aggregate_backend->CreateGroupedDistinctOnce(
                    resident_batch.Get(), group_slot,
                    resident_slots[value_source],
                    NumericCast<int64_t>(NATIVE_SCAN_MORSEL_ROWS));
            idx_t resident_byte_size = row_count;
            for (idx_t column = 0; column < columns.size(); ++column) {
                if (columns[column].Active() && !omit_raw_varchar[column]) {
                    resident_byte_size += columns[column].ResidentByteSize();
                }
            }
            if (state.CanAdoptResidentBatch(
                    dictionary_full_range_cache_backed) &&
                state.AdoptResidentBatch(
                    resident_batch.Get(), std::move(resident_slots),
                    resident_byte_size, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                resident_batch.Release();
            }
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }
        if (state.grouped_unique_count_enabled) {
            if (state.grouped_unique_count_program) {
                throw InternalException(
                    "native unique-count grouped scan exceeded one resident morsel");
            }
            state.grouped_unique_count_program =
                plan.grouped_keys.empty() &&
                        plan.grouped_group_count == 256
                    ? plan.aggregate_backend
                          ->CreateGroupKeyUniqueCountProvenZeroBasedDomain(
                              resident_batch.Get(), group_slot, 255)
                    : plan.aggregate_backend->CreateGroupKeyUniqueCount(
                          resident_batch.Get(), group_slot);
            idx_t resident_byte_size = row_count;
            for (idx_t column = 0; column < columns.size(); ++column) {
                if (columns[column].Active() && !omit_raw_varchar[column]) {
                    resident_byte_size += columns[column].ResidentByteSize();
                }
            }
            if (state.CanAdoptResidentBatch(
                    dictionary_full_range_cache_backed) &&
                state.AdoptResidentBatch(
                    resident_batch.Get(), std::move(resident_slots),
                    resident_byte_size, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                resident_batch.Release();
            }
            for (auto &column : columns) {
                column.Reset();
            }
            row_count = 0;
            return;
        }
        int64_t active_group_count = -1;
        if (plan.requires_group_key_encoding) {
            if (plan.grouped_keys.size() > 1) {
                if (!state.grouped_composite_group_key_program) {
                    throw InternalException(
                        "native grouped top-n requires a composite group key encoding program");
                }
                vector<int32_t> key_slots;
                key_slots.reserve(plan.grouped_keys.size());
                for (auto &key : plan.grouped_keys) {
                    const auto slot = resident_slots[key.runtime_source_index];
                    if (slot < 0) {
                        throw InternalException(
                            "native grouped top-n composite key slot is unavailable");
                    }
                    key_slots.push_back(slot);
                }
                group_slot = plan.aggregate_backend->EncodeCompositeGroupKeyBatch(
                    *state.grouped_composite_group_key_program,
                    resident_batch.Get(), key_slots);
                active_group_count = plan.aggregate_backend->ActiveGroupCount(
                    *state.grouped_composite_group_key_program);
            } else {
                if (!state.grouped_group_key_program) {
                    throw InternalException(
                        "native grouped top-n requires a group key encoding program");
                }
                group_slot = plan.aggregate_backend->EncodeGroupKeyBatch(
                    *state.grouped_group_key_program, resident_batch.Get(), group_slot);
                active_group_count = plan.aggregate_backend->ActiveGroupCount(
                    *state.grouped_group_key_program);
            }
            if (active_group_count < 0) {
                throw InternalException(
                    "native grouped morsel active group count is invalid");
            }
            if (active_group_count > plan.grouped_group_count) {
                if (plan.grouped_ordered_full) {
                    throw InvalidInputException(
                        "native full ordered grouped active groups exceed the 4096-group runtime capacity");
                }
                throw InternalException(
                    "native grouped morsel active group count exceeds its configured maximum");
            }
            plan.aggregate_backend->ReserveGroupedAggregate(
                *state.grouped_state, active_group_count);
            for (auto &program : state.grouped_string_min_programs) {
                if (program) {
                    plan.aggregate_backend->ReserveGroupedStringMin(
                        *program, active_group_count);
                }
            }
        }
        for (idx_t aggregate_index = 0;
             aggregate_index < plan.grouped_aggregates.size();
             aggregate_index++) {
            const auto &aggregate = plan.grouped_aggregates[aggregate_index];
            if (!aggregate.string_min) {
                continue;
            }
            if (aggregate_index >= state.grouped_string_min_programs.size() ||
                !state.grouped_string_min_programs[aggregate_index] ||
                aggregate.runtime_input_index >= resident_slots.size() ||
                resident_slots[aggregate.runtime_input_index] < 0) {
                throw InternalException(
                    "native grouped string MIN resident input is unavailable");
            }
            const auto *dictionary = state.WarmVarcharDictionaryRequest(
                aggregate.runtime_input_index);
            plan.aggregate_backend->UpdateGroupedStringMinFromBatch(
                *state.grouped_string_min_programs[aggregate_index],
                resident_batch.Get(), group_slot,
                resident_slots[aggregate.runtime_input_index],
                dictionary ? dictionary->handle.Program().get() : nullptr);
        }
        vector<tqex_grouped_aggregate_batch_input> grouped_update_inputs;
        unordered_set<int32_t> incompatible_grouped_inputs;
        for (auto output_index :
             plan.grouped_numeric_aggregate_output_indices) {
            if (output_index >= plan.grouped_aggregates.size()) {
                throw InternalException(
                    "native grouped numeric aggregate mapping is out of range");
            }
            const auto &aggregate = plan.grouped_aggregates[output_index];
            const auto input_index = aggregate.backend_spec.input_index;
            if (input_index < 0) {
                RecordGroupedUpdateInput(
                    grouped_update_inputs, incompatible_grouped_inputs, -1,
                    -1, aggregate.backend_spec.kind);
                continue;
            }
            const auto index = NumericCast<idx_t>(input_index);
            if (index >= resident_slots.size() ||
                resident_slots[index] < 0) {
                throw InternalException(
                    "native grouped numeric aggregate resident input is unavailable");
            }
            RecordGroupedUpdateInput(
                grouped_update_inputs, incompatible_grouped_inputs,
                input_index, resident_slots[index], aggregate.backend_spec.kind);
        }
        ApplyGroupedUpdateInputs(
            *plan.aggregate_backend, *state.grouped_state,
            resident_batch.Get(), group_slot, grouped_update_inputs,
            incompatible_grouped_inputs, plan.grouped_update_many_policy);
        if (CanUseGroupedResidentCache(plan)) {
            idx_t resident_byte_size = row_count;
            for (idx_t column = 0; column < columns.size(); ++column) {
                if (columns[column].Active() && !omit_raw_varchar[column]) {
                    resident_byte_size += columns[column].ResidentByteSize();
                }
            }
            const auto raw_string_replay = CanReplayGroupedStringMin(plan);
            if (raw_string_replay) {
                // Drop query-local transforms/group ids before retaining the
                // raw input. Account conservatively for attached code and
                // validity sidecars, including partial dictionary ranges.
                plan.aggregate_backend->TruncateBatchColumns(
                    resident_batch.Get(), raw_column_count);
                resident_byte_size += row_count * 32 *
                    plan.varchar_dictionary_requests.size();
            }
            if ((raw_string_replay || state.CanAdoptResidentBatch(
                    dictionary_full_range_cache_backed)) &&
                state.AdoptResidentBatch(
                    resident_batch.Get(), std::move(resident_slots),
                    resident_byte_size, raw_column_count,
                    NumericCast<int64_t>(row_count))) {
                state.resident_cache_entry->batches.back().dictionary_sidecars_retained =
                    raw_string_replay || retain_count_sidecars;
                resident_batch.Release();
                state.MaybePrewarmPreparedMultiCountWindow(plan);
                state.MaybePrewarmPreparedMultiDistinctWindow(plan);
                state.MaybePrewarmPreparedAvgWindow(plan);
            }
        }
        for (auto &column : columns) {
            column.Reset();
        }
        row_count = 0;
    }

    void AppendSmallTextMatch(idx_t key, idx_t value, const Value &group, const Value &text) {
        columns[key].AppendValue(group);
        columns[value].AppendValue(text);
        ++row_count;
    }

    static bool SmallTextWindowEligible(const NativePlan &plan, const TqexExecutionSourceState &state) {
        if (!plan.scan || !plan.aggregate_backend ||
            plan.aggregate_backend.Metadata()->DeviceIndex() != 0 || state.resident_cache_hit || state.resident_cache_build ||
            !state.CanReadRawVarchar(plan) ||
            plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
            !plan.grouped_literal_outputs.empty() || !plan.grouped_affine_outputs.empty() ||
            plan.grouped_keys.size() > 1 || plan.grouped_aggregates.size() != 2 ||
            plan.grouped_filtered_topn || plan.grouped_having_count_greater_than >= 0 ||
            plan.grouped_order_sources.size() != 1 || plan.grouped_order_descending.size() != 1 ||
            !plan.grouped_order_descending[0] || plan.grouped_limit <= 0 || plan.grouped_limit > 1024 ||
            plan.grouped_offset < 0 || plan.grouped_offset > 1024-plan.grouped_limit ||
            !plan.expression_instructions.empty() || !plan.expression_outputs.empty() || plan.string_case ||
            !plan.string_transforms.empty() || plan.filter_program || !plan.filter_clauses.empty() ||
            plan.fused_expression_program || !StorageOwnsAllStringPredicates(plan)) return false;
        const idx_t m = plan.grouped_aggregates[0].string_min ? 0 : 1;
        const auto &min = plan.grouped_aggregates[m], &count = plan.grouped_aggregates[1-m];
        if (!min.string_min || count.string_min || count.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
            plan.grouped_order_sources[0] != 2-m || min.result_type != LogicalType::VARCHAR ||
            count.result_type != LogicalType::BIGINT) return false;
        const auto key = plan.grouped_keys.empty() ? plan.grouped_group_key_input_index : plan.grouped_keys[0].runtime_source_index;
        const auto value = min.runtime_input_index;
        if (key >= plan.scan->output_types.size() || value >= plan.scan->output_types.size() ||
            plan.scan->output_types[key] != LogicalType::VARCHAR || plan.scan->output_types[value] != LogicalType::VARCHAR ||
            !StringType::GetCollation(plan.scan->output_types[key]).empty() ||
            !StringType::GetCollation(plan.scan->output_types[value]).empty() ||
            std::min(TqexResidentExecutionHeadroomBytes(), TqexResidentTotalLiveBytes()) < (32u<<20)) return false;
        for (const auto &req : plan.varchar_dictionary_requests) if (!req.bound_collation.empty()) return false;
        for (auto source : plan.grouped_output_sources) if (source > 2) return false;
        return true;
    }

    bool FinishSmallTextWindow(TqexExecutionSourceState &state, DataChunk &out) {
        if (already_flushed || !row_count || row_count > 8192 || !SmallTextWindowEligible(plan, state)) return false;
        const idx_t m = plan.grouped_aggregates[0].string_min ? 0 : 1;
        const auto key = plan.grouped_keys.empty() ? plan.grouped_group_key_input_index : plan.grouped_keys[0].runtime_source_index;
        const auto value = plan.grouped_aggregates[m].runtime_input_index;
        if (omit_raw_varchar[key] || omit_raw_varchar[value] ||
            columns[key].RowCount() != row_count || columns[value].RowCount() != row_count ||
            columns[key].StringByteSize() + columns[value].StringByteSize() > (8u<<20)) return false;
        plan.aggregate_backend.Wait();
        auto api = plan.aggregate_backend.Metadata()->SmallTextMinCountAPI();
        if (!api) return false;
        auto text = [&](idx_t i) { auto &c = columns[i]; return tqex_small_text{c.StringOffsets(), c.StringBytes(), c.Validity(), NumericCast<uint32_t>(c.StringByteSize())}; };
        vector<tqex_small_group> winners(plan.grouped_limit+plan.grouped_offset);
        unsigned n = 0;
        char error[256]{};
        auto rc = api(text(key), text(value), row_count, winners.size(), winners.data(), &n, error);
        if (rc == TQEX_COMPACT_RETRY) return false;
        if (rc != TQEX_COMPACT_OK || n > winners.size()) throw ExecutorException("small string group failed: %s", error);
        const idx_t skip = std::min<idx_t>(n,plan.grouped_offset);
        out.SetCardinality(n-skip);
        for (idx_t i = skip; i < n; ++i) {
            const auto &r = winners[i];
            if (!r.first || r.first > row_count || r.minimum > row_count || !r.count) throw InternalException("invalid small string group result");
            for (idx_t c = 0; c < plan.grouped_output_sources.size(); ++c) {
                const auto src = plan.grouped_output_sources[c];
                out.SetValue(c, i-skip, src == 0 ? columns[key].ValueAt(r.first-1, LogicalType::VARCHAR) :
                    src == 1+m ? (r.minimum ? columns[value].ValueAt(r.minimum-1, LogicalType::VARCHAR) : Value(LogicalType::VARCHAR)) : Value::BIGINT(r.count));
            }
        }
        if (std::getenv("TQEX_SMALL_GROUP_TRACE")) std::fprintf(stderr,"small string group rows=%llu returned=%u\n",(unsigned long long)row_count,n);
        state.grouped_finished = true;
        return true;
    }

private:
    const NativePlan &plan;
    idx_t row_count;
    idx_t target_rows;
    vector<NativeHostColumnBuffer> columns;
    vector<bool> omit_raw_varchar;
    vector<int64_t> measured_bytes;
    bool already_flushed = false;
};

idx_t GroupedKeyCount(const NativePlan &plan) {
    return plan.grouped_keys.empty() ? 1 : plan.grouped_keys.size();
}

idx_t GroupedAggregateSourceOffset(const NativePlan &plan) {
    return GroupedKeyCount(plan) + plan.grouped_affine_outputs.size() +
           plan.grouped_literal_outputs.size();
}

Value GroupedLiteralOutputValue(const NativePlan &plan,
                                idx_t literal_index) {
    if (literal_index >= plan.grouped_literal_outputs.size()) {
        throw InternalException(
            "native grouped literal output index is out of range");
    }
    return plan.grouped_literal_outputs[literal_index].value;
}

const LogicalType &GroupedKeyType(const NativePlan &plan, idx_t key_index) {
    if (!plan.grouped_keys.empty()) {
        if (key_index >= plan.grouped_keys.size()) {
            throw InternalException("native grouped key index is out of range");
        }
        return plan.grouped_keys[key_index].logical_type;
    }
    if (key_index != 0) {
        throw InternalException("native grouped key index is out of range");
    }
    return plan.grouped_group_key_type;
}

#include "execution/packed_varchar_reader.inc"
#include "execution/gpu_column_store_loader.inc"
#include "execution/compact_count_scan.inc"
#include "execution/streamed_text_min_scan.inc"

static bool CanDeferGroupedReductionState(const NativePlan &plan, const TqexExecutionSourceState &state) {
    if (!state.resident_cache_hit && !state.resident_cache_build && ScanFiltersPushed(plan) &&
        plan.aggregate_backend.Metadata()->DeviceIndex() == 0 &&
        plan.aggregate_backend.Metadata()->FixedScanReduceAPI()) {
        NativeTemporalMinuteCountShape shape;
        string reason;
        if (TryGetNativeTemporalMinuteCountShape(plan, shape, reason, true))
            return true;
    }
    if (!state.resident_cache_hit && !state.resident_cache_build && ScanFiltersPushed(plan) &&
        plan.scan->table_filters->filters.size() >= 3 && plan.aggregate_backend.full.valid() &&
        plan.grouped_keys.size() == 2 && plan.string_filters.empty()) {
        NativePreparedMultiCountWindowShape shape;
        if (TryGetPreparedMultiCountWindowShape(plan, shape, false) &&
            !shape.has_case_key && !shape.has_key_transforms && shape.spec.window.descending)
            return true;
    }
    CompactKeyLayout layout;
    const bool distinct = plan.grouped_aggregates.size() == 1 &&
        plan.grouped_aggregates.front().backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT;
    return CompactCountAdmitted(plan, state, layout) &&
           (layout.filtered_text || distinct || state.prefer_owned_text_count);
}
// Probe a narrow inclusive prefix using storage statistics as a hint.
// K matching rows in that prefix prove the final window is wholly inside it.
static bool TryTimestampPrefixWindow(ExecutionContext &context, const NativePlan &plan,
                                     TqexExecutionSourceState &state, idx_t workers) {
    if (!plan.scan || !plan.scan->bind_data ||
        plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size() > 2 || !state.window_storage_bound ||
        state.resident_cache_hit || state.resident_cache_build ||
        (!state.ordered_candidate_columns.empty() && state.ordered_candidate_columns.front().RowCount()) ||
        state.ordered_candidate_runs)
        return false;
    if (!plan.ordered_late_materialized) {
        if (!state.CanPreferRawTimestampWindow(plan) || plan.string_filters.size() != 1)
            return false;
        const auto &predicate = plan.string_filters.front();
        if (predicate.input_index != plan.ordered_output_sources.front() ||
            predicate.kind != TQEX_STRING_PREDICATE_NE || predicate.negate || !predicate.literal.empty())
            return false;
    }
    const auto &scan = *plan.scan;
    const auto &lead = plan.ordered_sort_keys.front();
    const auto window = OrderedWindowLimit(plan);
    if (!window || window > 32 || lead.null_order || lead.type != LogicalType::TIMESTAMP ||
        scan.function.name != "seq_scan" || !scan.table_filters || lead.source_index >= scan.column_ids.size())
        return false;
    const auto &column = scan.column_ids[lead.source_index];
    if (column.IsRowIdColumn() || column.IsEmptyColumn())
        return false;
    auto &table = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() || !table.ParentCatalog().GetAttached().IsReadOnly())
        return false;
    auto stats = table.Cast<DuckTableEntry>().GetStatistics(
        context.client, NumericCast<column_t>(column.GetPrimaryIndex()));
    if (!stats || !NumericStats::HasMinMax(*stats) || !stats->CanHaveNoNull())
        return false;
    const auto minimum = NumericStats::Min(*stats).GetValue<timestamp_t>().value;
    const auto maximum = NumericStats::Max(*stats).GetValue<timestamp_t>().value;
    if (minimum >= maximum || minimum <= -std::numeric_limits<int64_t>::max() ||
        maximum == std::numeric_limits<int64_t>::max())
        return false;

    NativeScanMorsel morsel(plan, state, state.CanPreferRawTimestampWindow(plan));
    if (!morsel.CanUseHostWindow(state))
        return false;
    const idx_t max_probe_rows = plan.ordered_late_materialized ? 32768 : 4096;
    const unsigned range_divisor = plan.ordered_late_materialized ? 128 : (1u << 21);
    const int64_t span = (static_cast<__int128>(maximum) - minimum) / range_divisor;
    const auto boundary = Value::TIMESTAMP(timestamp_t(
        lead.order_type ? maximum - span : minimum + span));
    auto filters = scan.table_filters->Copy();
    filters->PushFilter(ColumnIndex(lead.source_index), make_uniq<ConstantFilter>(
        lead.order_type ? ExpressionType::COMPARE_GREATERTHANOREQUALTO
                        : ExpressionType::COMPARE_LESSTHANOREQUALTO, boundary));
    auto runtime = CreateNativeScanRuntimeState(context, scan, filters.get());
    if (!runtime.global_state || !runtime.local_state)
        return false;
    workers = std::min<idx_t>(workers, std::max<idx_t>(1, runtime.global_state->MaxThreads()));
    ParallelChunkScan input(context, scan, runtime.global_state.get(), workers,
                            runtime.local_state.get(), morsel.RequiresRawStrings(), nullptr, nullptr,
                            filters.get(), DConstants::INVALID_INDEX, true);
    idx_t rows = 0;
    while (auto *batch = input.Next()) {
        rows += batch->size();
        if (rows > max_probe_rows)
            break;
        if (morsel.WouldExceedStringBudget(*batch))
            morsel.FlushOrdered(state);
        morsel.Append(*batch);
        if (morsel.Full())
            morsel.FlushOrdered(state);
    }
    if (rows < window || rows > max_probe_rows) {
        state.ordered_candidate_columns.clear();
        state.ordered_candidate_runs = 0;
        if (!CanUseOrderedPersistentTopN(plan))
            InitializeOrderedCandidateColumns(state, plan);
        if (std::getenv("TQEX_BOUND_PROFILE"))
            std::fprintf(stderr, "window timestamp_prefix_retry rows=%llu\n", static_cast<unsigned long long>(rows));
        return false;
    }
    morsel.FlushOrdered(state);
    if (std::getenv("TQEX_BOUND_PROFILE"))
        std::fprintf(stderr, "window timestamp_prefix rows=%llu\n", static_cast<unsigned long long>(rows));
    return true;
}

#include "execution/fused_length_avg_scan.inc"
#include "execution/numeric_count_scan.inc"
#include "execution/fixed_scan_reduce.inc"
#include "execution/gpu_grouped_distinct_pair_scan.inc"
#include "execution/int_distinct_scan.inc"
#include "execution/pair_stats_scan.inc"
#include "execution/tl_fused_scan.inc"
Value GroupedKeyValue(const LogicalType &type, int64_t group_id) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(group_id));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(group_id));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(group_id));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(group_id);
    case LogicalTypeId::UTINYINT:
        return Value::UTINYINT(NumericCast<uint8_t>(group_id));
    case LogicalTypeId::USMALLINT:
        return Value::USMALLINT(NumericCast<uint16_t>(group_id));
    case LogicalTypeId::UINTEGER:
        return Value::UINTEGER(NumericCast<uint32_t>(group_id));
    case LogicalTypeId::UBIGINT:
        return Value::UBIGINT(NumericCast<uint64_t>(group_id));
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(NumericCast<int32_t>(group_id)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(group_id));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(group_id));
    case LogicalTypeId::BOOLEAN:
        return Value::BOOLEAN(group_id != 0);
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() != PhysicalType::INT64) {
            throw InternalException(
                "native grouped DECIMAL key is not an INT64 carrier");
        }
        return Value::DECIMAL(group_id, DecimalType::GetWidth(type),
                              DecimalType::GetScale(type));
    default:
        throw InternalException("unsupported grouped key output type");
    }
}

Value GroupedPipelineIntegerValue(const LogicalType &type, int64_t value) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(value));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(value));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(value));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(value);
    case LogicalTypeId::HUGEINT:
        return Value::HUGEINT(hugeint_t(value));
    case LogicalTypeId::DECIMAL:
        return Value::DECIMAL(
            hugeint_t(value), DecimalType::GetWidth(type),
            DecimalType::GetScale(type));
    default:
        throw InternalException(
            "grouped Top-N pipeline integer output type is unsupported");
    }
}

Value GroupedCompositeKeyValue(
    const NativeGroupedKeySpec &key,
    const NativeDenseCompositeComponent &component, idx_t row_index,
    idx_t row_count) {
    if (component.dense_ids.size() != row_count ||
        component.validity.size() != row_count || row_index >= row_count ||
        component.scalar_type != key.encoder_scalar_type) {
        throw InternalException(
            "native grouped composite component does not match its output window");
    }
    const auto validity = component.validity[row_index];
    if (validity != 0 && validity != 1) {
        throw InternalException(
            "native grouped composite component validity is not boolean");
    }
    if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
        if (!component.values.empty() ||
            component.offsets.size() != row_count + 1) {
            throw InternalException(
                "native grouped composite VARCHAR component is not packed");
        }
        const auto start = component.offsets[row_index];
        const auto end = component.offsets[row_index + 1];
        if (start < 0 || end < start ||
            NumericCast<uint64_t>(end) >
                NumericCast<uint64_t>(component.bytes.size())) {
            throw InternalException(
                "native grouped composite VARCHAR offsets are out of range");
        }
        if (validity == 0) {
            if (start != end) {
                throw InternalException(
                    "native grouped composite VARCHAR NULL payload is not empty");
            }
            return Value(key.logical_type);
        }
        string value;
        if (end > start) {
            value.assign(
                reinterpret_cast<const char *>(component.bytes.data() + start),
                NumericCast<idx_t>(end - start));
        }
        return Value(std::move(value));
    }
    if (component.values.size() != row_count || !component.offsets.empty() ||
        !component.bytes.empty()) {
        throw InternalException(
            "native grouped composite numeric component is not dense");
    }
    if (validity == 0) {
        if (component.values[row_index] != 0) {
            throw InternalException(
                "native grouped composite numeric NULL is not canonical zero");
        }
        return Value(key.logical_type);
    }
    return GroupedKeyValue(key.logical_type, component.values[row_index]);
}

Value GroupedStringKeyValue(const NativeDenseStringKeys &group_values,
                            idx_t row_index, idx_t group_count) {
    if (group_values.offsets.size() != group_count + 1) {
        throw InternalException(
            "native grouped string-key offsets do not match the finalized group count");
    }
    const auto start = group_values.offsets[row_index];
    const auto end = group_values.offsets[row_index + 1];
    if (start < 0 || end < start ||
        NumericCast<uint64_t>(end) > NumericCast<uint64_t>(group_values.bytes.size())) {
        throw InternalException("native grouped string-key offsets are out of range");
    }
    string value;
    if (end > start) {
        value.assign(
            reinterpret_cast<const char *>(group_values.bytes.data() + start),
            NumericCast<idx_t>(end - start));
    }
    return Value(std::move(value));
}

NativeDenseStringKeys ExportSelectedDenseStringKeys(
    const NativeAggregateBackend &backend, const NativeGroupKeyProgram &program,
    const vector<int64_t> &selected_dense_ids, idx_t active_group_count,
    int64_t null_group_id,
    NativeSelectedVarcharByteBudget &varchar_budget) {
    NativeDenseStringKeys result;
    result.null_group_id = null_group_id;
    if (selected_dense_ids.empty()) {
        return result;
    }

    vector<pair<int64_t, idx_t>> requests;
    requests.reserve(selected_dense_ids.size());
    for (idx_t output_index = 0; output_index < selected_dense_ids.size();
         output_index++) {
        const auto dense_id = selected_dense_ids[output_index];
        if (dense_id < 0 ||
            NumericCast<uint64_t>(dense_id) >=
                NumericCast<uint64_t>(active_group_count)) {
            throw InternalException(
                "native grouped string output dense id is out of range");
        }
        requests.emplace_back(dense_id, output_index);
    }
    std::sort(requests.begin(), requests.end());
    for (idx_t index = 1; index < requests.size(); index++) {
        if (requests[index - 1].first == requests[index].first) {
            throw InternalException(
                "native grouped string output contains a duplicate dense id");
        }
    }

    struct ExportLocation {
        idx_t range_index;
        idx_t key_index;
    };
    vector<ExportLocation> locations(selected_dense_ids.size());
    vector<NativeDenseStringKeys> ranges;
    constexpr int64_t SELECTED_STRING_MAX_BYTES = 64 * 1024 * 1024;
    int64_t selected_byte_count = 0;
    idx_t request_index = 0;
    while (request_index < requests.size()) {
        const auto range_begin = request_index;
        request_index++;
        while (request_index < requests.size() &&
               requests[request_index].first ==
                   requests[request_index - 1].first + 1) {
            request_index++;
        }
        const auto range_start = requests[range_begin].first;
        const auto range_count = request_index - range_begin;
        auto exported = backend.ExportDenseStringKeys(
            program, range_start, NumericCast<int64_t>(range_count));
        if (exported.null_group_id != null_group_id ||
            exported.offsets.size() != range_count + 1) {
            throw InternalException(
                "native grouped string range export is inconsistent");
        }
        const auto range_byte_count =
            NumericCast<int64_t>(exported.bytes.size());
        if (range_byte_count >
            SELECTED_STRING_MAX_BYTES - selected_byte_count) {
            throw InternalException(
                "native grouped string selected window exceeds the 64 MiB export limit");
        }
        varchar_budget.PreflightAndReserve(
            range_byte_count, "single VARCHAR group key");
        selected_byte_count += range_byte_count;
        const auto range_index = ranges.size();
        for (idx_t index = range_begin; index < request_index; index++) {
            const auto key_index = NumericCast<idx_t>(
                requests[index].first - range_start);
            locations[requests[index].second] = {range_index, key_index};
        }
        ranges.push_back(std::move(exported));
    }

    result.offsets.reserve(selected_dense_ids.size() + 1);
    for (idx_t output_index = 0; output_index < locations.size();
         output_index++) {
        const auto &location = locations[output_index];
        if (location.range_index >= ranges.size()) {
            throw InternalException(
                "native grouped string output range is out of range");
        }
        const auto &range = ranges[location.range_index];
        if (location.key_index + 1 >= range.offsets.size()) {
            throw InternalException(
                "native grouped string output key is out of range");
        }
        const auto start = range.offsets[location.key_index];
        const auto end = range.offsets[location.key_index + 1];
        if (start < 0 || end < start ||
            NumericCast<uint64_t>(end) >
                NumericCast<uint64_t>(range.bytes.size())) {
            throw InternalException(
                "native grouped string output offsets are out of range");
        }
        const auto byte_count = NumericCast<idx_t>(end - start);
        if (byte_count > result.bytes.max_size() - result.bytes.size()) {
            throw InternalException(
                "native grouped string output exceeds host capacity");
        }
        result.bytes.insert(
            result.bytes.end(), range.bytes.begin() + NumericCast<idx_t>(start),
            range.bytes.begin() + NumericCast<idx_t>(end));
        result.offsets.push_back(NumericCast<int64_t>(result.bytes.size()));
    }
    return result;
}

NativeDenseCompositeComponent ExportSelectedDenseCompositeComponentPaged(
    const NativeAggregateBackend &backend,
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    const vector<int64_t> &selected_dense_ids,
    NativeSelectedVarcharByteBudget &varchar_budget) {
    NativeDenseCompositeComponent result;
    result.offsets.clear();
    constexpr idx_t PAGE_ROWS = 4096;
    for (idx_t offset = 0; offset < selected_dense_ids.size();
         offset += PAGE_ROWS) {
        const auto count = std::min<idx_t>(
            PAGE_ROWS, selected_dense_ids.size() - offset);
        vector<int64_t> page(selected_dense_ids.begin() + offset,
                             selected_dense_ids.begin() + offset + count);
        auto exported = backend.ExportSelectedDenseCompositeComponent(
            program, component_index, page, varchar_budget);
        if (offset == 0) {
            result.scalar_type = exported.scalar_type;
        } else if (result.scalar_type != exported.scalar_type) {
            throw InternalException(
                "native paged composite export scalar type changed between pages");
        }
        result.dense_ids.insert(result.dense_ids.end(),
                                exported.dense_ids.begin(),
                                exported.dense_ids.end());
        result.validity.insert(result.validity.end(),
                               exported.validity.begin(),
                               exported.validity.end());
        result.values.insert(result.values.end(), exported.values.begin(),
                             exported.values.end());
        const auto byte_base = NumericCast<int64_t>(result.bytes.size());
        result.bytes.insert(result.bytes.end(), exported.bytes.begin(),
                            exported.bytes.end());
        if (!exported.offsets.empty()) {
            if (result.offsets.empty()) {
                result.offsets.push_back(0);
            }
            for (idx_t index = 1; index < exported.offsets.size(); ++index) {
                result.offsets.push_back(byte_base + exported.offsets[index]);
            }
        }
    }
    return result;
}

vector<int64_t> ExportSelectedDenseNumericKeys(
    const NativeAggregateBackend &backend, const NativeGroupKeyProgram &program,
    const vector<int64_t> &selected_dense_ids, idx_t active_group_count) {
    vector<int64_t> result(selected_dense_ids.size());
    if (selected_dense_ids.empty()) {
        return result;
    }
    vector<pair<int64_t, idx_t>> requests;
    requests.reserve(selected_dense_ids.size());
    for (idx_t output_index = 0; output_index < selected_dense_ids.size();
         output_index++) {
        const auto dense_id = selected_dense_ids[output_index];
        if (dense_id < 0 ||
            NumericCast<uint64_t>(dense_id) >=
                NumericCast<uint64_t>(active_group_count)) {
            throw InternalException(
                "native grouped numeric output dense id is out of range");
        }
        requests.emplace_back(dense_id, output_index);
    }
    std::sort(requests.begin(), requests.end());
    for (idx_t index = 1; index < requests.size(); index++) {
        if (requests[index - 1].first == requests[index].first) {
            throw InternalException(
                "native grouped numeric output contains a duplicate dense id");
        }
    }
    idx_t request_index = 0;
    while (request_index < requests.size()) {
        const auto range_begin = request_index;
        request_index++;
        while (request_index < requests.size() &&
               requests[request_index].first ==
                   requests[request_index - 1].first + 1) {
            request_index++;
        }
        const auto range_start = requests[range_begin].first;
        const auto range_count = request_index - range_begin;
        const auto exported = backend.ExportDenseKeys(
            program, range_start, NumericCast<int64_t>(range_count));
        if (exported.size() != range_count) {
            throw InternalException(
                "native grouped numeric range export is incomplete");
        }
        for (idx_t index = range_begin; index < request_index; index++) {
            const auto key_index = NumericCast<idx_t>(
                requests[index].first - range_start);
            result[requests[index].second] = exported[key_index];
        }
    }
    return result;
}

vector<NativeDenseCompositeComponent> ExportSelectedDenseCompositeKeys(
    const NativeAggregateBackend &backend,
    const NativeCompositeGroupKeyProgram &program,
    const vector<NativeGroupedKeySpec> &grouped_keys,
    const vector<int64_t> &selected_dense_ids, idx_t active_group_count,
    NativeSelectedVarcharByteBudget &varchar_budget,
    const TqexExecutionSourceState *execution_state = nullptr) {
    if (selected_dense_ids.size() >
        NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS) {
        throw InternalException(
            "native grouped composite output exceeds its 4096-row safety cap");
    }
    for (auto dense_id : selected_dense_ids) {
        if (dense_id < 0 ||
            NumericCast<uint64_t>(dense_id) >=
                NumericCast<uint64_t>(active_group_count)) {
            throw InternalException(
                "native grouped composite output dense id is out of range");
        }
    }
    vector<NativeDenseCompositeComponent> result;
    result.reserve(grouped_keys.size());
    for (idx_t component_index = 0; component_index < grouped_keys.size();
         ++component_index) {
        const auto &key = grouped_keys[component_index];
        NativeDenseCompositeComponent component;
        if (execution_state &&
            execution_state->grouped_string_case_dictionary_enabled &&
            key.dictionary_kind ==
                NativeGroupedKeySpec::DictionaryKind::STRING_CASE &&
            execution_state->grouped_string_case_dictionary_result) {
            auto codes = backend.ExportSelectedDenseCompositeComponent(
                program, NumericCast<int32_t>(component_index),
                selected_dense_ids, varchar_budget);
            if (codes.values.size() != selected_dense_ids.size() ||
                codes.validity.size() != selected_dense_ids.size()) {
                throw InternalException(
                    "native dictionary CASE composite codes are incomplete");
            }
            vector<int32_t> category_codes(codes.values.size());
            for (idx_t index = 0; index < codes.values.size(); ++index) {
                category_codes[index] = codes.validity[index]
                                            ? NumericCast<int32_t>(
                                                  codes.values[index])
                                            : 0;
            }
            auto decoded = backend.ExportStringCaseDictionarySelected(
                *execution_state->grouped_string_case_dictionary_result,
                category_codes, codes.validity,
                varchar_budget.RemainingBytes());
            varchar_budget.PreflightAndReserve(
                NumericCast<int64_t>(decoded.bytes.size()),
                "derived dictionary CASE group-key component " +
                    std::to_string(component_index));
            component.scalar_type = key.encoder_scalar_type;
            component.dense_ids = selected_dense_ids;
            component.offsets = std::move(decoded.offsets);
            component.bytes = std::move(decoded.bytes);
            component.validity = std::move(decoded.validity);
        } else if (
            execution_state &&
            execution_state->grouped_direct_dictionary_keys_enabled &&
            key.dictionary_kind ==
                NativeGroupedKeySpec::DictionaryKind::DIRECT) {
            const auto *runtime =
                execution_state->WarmVarcharDictionaryRequest(
                    key.dictionary_source_index);
            if (runtime && runtime->handle.Valid() &&
                runtime->request.grouped_dictionary_key) {
                auto codes =
                    backend.ExportSelectedDenseCompositeDictionaryCodes(
                        program, NumericCast<int32_t>(component_index),
                        selected_dense_ids);
                if (codes.domain.id != runtime->handle.DictionaryId() ||
                    codes.domain.cardinality !=
                        runtime->handle.Cardinality() ||
                    codes.domain.semantics != runtime->handle.Semantics()) {
                    throw InternalException(
                        "native direct grouped dictionary lineage changed before selected decode");
                }
                auto decoded = runtime->handle.Backend()
                                   ->ExportSelectedStringDictionary(
                                       *runtime->handle.Program(),
                                       codes.codes, codes.validity,
                                       varchar_budget.RemainingBytes());
                varchar_budget.PreflightAndReserve(
                    NumericCast<int64_t>(decoded.bytes.size()),
                    "direct dictionary group-key component " +
                        std::to_string(component_index));
                component.scalar_type = key.encoder_scalar_type;
                component.dense_ids = selected_dense_ids;
                component.offsets = std::move(decoded.offsets);
                component.bytes = std::move(decoded.bytes);
                component.validity = std::move(decoded.validity);
            } else {
                component = backend.ExportSelectedDenseCompositeComponent(
                    program, NumericCast<int32_t>(component_index),
                    selected_dense_ids, varchar_budget);
            }
        } else {
            component = backend.ExportSelectedDenseCompositeComponent(
                program, NumericCast<int32_t>(component_index),
                selected_dense_ids, varchar_budget);
        }
        if (component.scalar_type !=
                key.encoder_scalar_type ||
            component.dense_ids != selected_dense_ids ||
            component.validity.size() != selected_dense_ids.size()) {
            throw InternalException(
                "native grouped composite selected export is inconsistent");
        }
        if (key.logical_type.id() ==
            LogicalTypeId::VARCHAR) {
            if (!component.values.empty() ||
                component.offsets.size() != selected_dense_ids.size() + 1 ||
                component.offsets.back() !=
                    NumericCast<int64_t>(component.bytes.size())) {
                throw InternalException(
                    "native grouped composite VARCHAR export is incomplete");
            }
        } else if (component.values.size() != selected_dense_ids.size() ||
                   !component.offsets.empty() || !component.bytes.empty()) {
            throw InternalException(
                "native grouped composite numeric export is incomplete");
        }
        result.push_back(std::move(component));
    }
    return result;
}

vector<int64_t> SelectFullOrderedCompositeGroupIds(
    const NativePlan &plan, const NativeCompositeGroupKeyProgram &program,
    idx_t active_group_count) {
    if (!plan.grouped_ordered_full ||
        plan.grouped_keys.size() < 2 ||
        plan.grouped_order_sources.empty() ||
        plan.grouped_order_sources.size() !=
            plan.grouped_order_descending.size() ||
        plan.grouped_order_sources.size() !=
            plan.grouped_order_nulls_first.size()) {
        throw InternalException(
            "native full ordered composite grouping admission is inconsistent");
    }
    if (active_group_count > NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS) {
        throw InvalidInputException(
            "native full ordered grouped active groups exceed the 4096-group runtime capacity");
    }
    vector<int64_t> dense_ids(active_group_count);
    for (idx_t dense_id = 0; dense_id < active_group_count; ++dense_id) {
        dense_ids[dense_id] = NumericCast<int64_t>(dense_id);
    }
    if (dense_ids.empty()) {
        return dense_ids;
    }

    // Sorting has an independent VARCHAR budget. The final selected export is
    // charged separately below, so temporary key material cannot consume or
    // partially publish the final-output budget.
    NativeSelectedVarcharByteBudget sort_varchar_budget;
    auto components = ExportSelectedDenseCompositeKeys(
        *plan.aggregate_backend, program, plan.grouped_keys, dense_ids,
        active_group_count, sort_varchar_budget);
    NativeBatchGuard sort_batch(plan.aggregate_backend, active_group_count);
    vector<NativeHostColumnBuffer> candidates(
        plan.grouped_order_sources.size());
    vector<tqex_sort_batch_key_spec> sort_keys;
    sort_keys.reserve(plan.grouped_order_sources.size());
    for (idx_t order_index = 0;
         order_index < plan.grouped_order_sources.size(); ++order_index) {
        const auto source = plan.grouped_order_sources[order_index];
        if (source >= plan.grouped_keys.size()) {
            throw InternalException(
                "native full ordered composite source is not a group-key component");
        }
        const auto &key = plan.grouped_keys[source];
        const auto &component = components[source];
        auto &candidate = candidates[order_index];
        candidate.Initialize(key.logical_type.id(),
                             BatchScalarTypeForLogical(key.logical_type),
                             active_group_count);
        for (idx_t row = 0; row < active_group_count; ++row) {
            candidate.AppendValue(
                GroupedCompositeKeyValue(key, component, row,
                                         active_group_count));
        }
        int32_t slot = -1;
        if (candidate.ScalarType() == TQEX_BATCH_SCALAR_STRING) {
            slot = plan.aggregate_backend->AddBatchStringColumn(
                sort_batch.Get(), candidate.StringOffsets(),
                candidate.StringBytes(), candidate.StringByteLength(),
                candidate.Validity(), nullptr);
        } else {
            slot = plan.aggregate_backend->AddBatchColumn(
                sort_batch.Get(), candidate.Data(), candidate.ScalarType(),
                candidate.Validity());
        }
        tqex_sort_batch_key_spec sort_key {};
        sort_key.slot = slot;
        sort_key.scalar_type = SortScalarTypeForLogical(key.logical_type);
        sort_key.descending = plan.grouped_order_descending[order_index];
        sort_key.nulls_first = plan.grouped_order_nulls_first[order_index];
        sort_keys.push_back(sort_key);
    }
    auto sorted_positions = plan.aggregate_backend->SortRowIndicesBatch(
        sort_batch.Get(), sort_keys, -1, 0);
    if (sorted_positions.size() != dense_ids.size()) {
        throw InternalException(
            "native full ordered composite sort result is incomplete");
    }
    vector<int64_t> sorted_dense_ids;
    sorted_dense_ids.reserve(sorted_positions.size());
    for (auto position : sorted_positions) {
        if (position < 0 ||
            NumericCast<uint64_t>(position) >= dense_ids.size()) {
            throw InternalException(
                "native full ordered composite sort position is out of range");
        }
        sorted_dense_ids.push_back(dense_ids[NumericCast<idx_t>(position)]);
    }
    return sorted_dense_ids;
}

Value AggregateResultValue(const NativeAggregateSpec &spec,
                           const tqex_aggregate_result &result) {
    if (result.is_null) {
        return Value(spec.result_type);
    }
    switch (spec.result_type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(result.int64_value));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(result.int64_value));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(result.int64_value));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(result.int64_value);
    case LogicalTypeId::HUGEINT:
        if (result.value_kind != TQEX_AGGREGATE_VALUE_KIND_INT128) {
            throw InternalException("native HUGEINT aggregate result is not INT128");
        }
        return Value::HUGEINT(hugeint_t(result.int128_upper, result.int128_lower));
    case LogicalTypeId::DECIMAL:
        if (result.value_kind != TQEX_AGGREGATE_VALUE_KIND_INT128 ||
            spec.result_type.InternalType() != PhysicalType::INT128) {
            throw InternalException("native DECIMAL aggregate result is not INT128");
        }
        return Value::DECIMAL(
            hugeint_t(result.int128_upper, result.int128_lower),
            DecimalType::GetWidth(spec.result_type),
            DecimalType::GetScale(spec.result_type));
    case LogicalTypeId::FLOAT:
        return Value::FLOAT(static_cast<float>(result.double_value));
    case LogicalTypeId::DOUBLE:
        return Value::DOUBLE(result.double_value);
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(NumericCast<int32_t>(result.int64_value)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(result.int64_value));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(result.int64_value));
    default:
        throw InternalException("unsupported native aggregate result type");
    }
}

Value UngroupedAffineAggregateOutputValue(
    const NativePlan &plan,
    const NativeUngroupedAffineAggregateOutputSpec &affine,
    const vector<tqex_aggregate_result> &results,
    const LogicalType &result_type) {
    if (result_type != LogicalType::HUGEINT ||
        affine.base_sum_aggregate_index >= results.size() ||
        affine.count_aggregate_index >= results.size()) {
        throw InternalException("native affine aggregate output descriptor is invalid");
    }
    const auto &base_spec = plan.aggregates[affine.base_sum_aggregate_index];
    const auto &count_spec = plan.aggregates[affine.count_aggregate_index];
    const auto &base = results[affine.base_sum_aggregate_index];
    const auto &count = results[affine.count_aggregate_index];
    if (base_spec.backend_spec.kind != TQEX_AGGREGATE_KIND_SUM ||
        base_spec.result_type != LogicalType::HUGEINT ||
        count_spec.backend_spec.kind != TQEX_AGGREGATE_KIND_COUNT_VALUE ||
        count_spec.result_type != LogicalType::BIGINT ||
        base_spec.backend_spec.input_index != count_spec.backend_spec.input_index ||
        base.value_kind != TQEX_AGGREGATE_VALUE_KIND_INT128 ||
        count.value_kind != TQEX_AGGREGATE_VALUE_KIND_INT64 ||
        count.is_null || count.int64_value < 0) {
        throw InternalException("native affine aggregate output source is invalid");
    }
    if (base.is_null) {
        return Value(result_type);
    }
    hugeint_t delta;
    if (!Hugeint::TryMultiply(Hugeint::Convert(affine.constant),
                              Hugeint::Convert(count.int64_value), delta)) {
        throw OutOfRangeException("native affine aggregate output overflow");
    }
    hugeint_t value;
    value = hugeint_t(base.int128_upper, base.int128_lower);
    if (!Hugeint::TryAddInPlace(value, delta)) {
        throw OutOfRangeException("native affine aggregate output overflow");
    }
    return Value::HUGEINT(value);
}

void MaterializeUngroupedAggregateResults(const NativePlan &plan,
                                          const vector<tqex_aggregate_result> &results, DataChunk &chunk) {
    if (results.size() != plan.aggregates.size() || plan.aggregate_output_indices.size() != chunk.ColumnCount() ||
        plan.types.size() != chunk.ColumnCount() ||
        (!plan.ungrouped_affine_outputs.empty() &&
         plan.ungrouped_affine_outputs.size() != chunk.ColumnCount())) {
        throw InternalException("native ungrouped aggregate output arity mismatch");
    }
    chunk.SetCardinality(1);
    for (idx_t output = 0; output < plan.aggregate_output_indices.size(); ++output) {
        const auto aggregate = plan.aggregate_output_indices[output];
        if (aggregate >= results.size()) throw InternalException("native ungrouped aggregate output source invalid");
        const bool affine_output = !plan.ungrouped_affine_outputs.empty() &&
            plan.ungrouped_affine_outputs[output].base_sum_aggregate_index != DConstants::INVALID_INDEX;
        if (affine_output) {
            chunk.SetValue(output, 0, UngroupedAffineAggregateOutputValue(
                plan, plan.ungrouped_affine_outputs[output], results, plan.types[output]));
            continue;
        }
        auto spec = plan.aggregates[aggregate];
        spec.result_type = plan.types[output];
        chunk.SetValue(output, 0, AggregateResultValue(spec, results[aggregate]));
    }
}

Value GroupedAggregateResultValue(const NativeGroupedAggregateSpec &spec,
                                  const tqex_grouped_aggregate_result &result) {
    if (result.is_null) {
        return Value(spec.result_type);
    }
    switch (spec.result_type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(result.int64_value));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(result.int64_value));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(result.int64_value));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(result.int64_value);
    case LogicalTypeId::HUGEINT:
        if (result.value_kind != TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
            throw InternalException("native HUGEINT grouped aggregate result is not INT128");
        }
        return Value::HUGEINT(hugeint_t(result.int128_upper, result.int128_lower));
    case LogicalTypeId::DECIMAL:
        if (result.value_kind != TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128 ||
            spec.result_type.InternalType() != PhysicalType::INT128) {
            throw InternalException("native DECIMAL grouped aggregate result is not INT128");
        }
        return Value::DECIMAL(hugeint_t(result.int128_upper, result.int128_lower),
                              DecimalType::GetWidth(spec.result_type),
                              DecimalType::GetScale(spec.result_type));
    case LogicalTypeId::FLOAT:
        return Value::FLOAT(static_cast<float>(result.double_value));
    case LogicalTypeId::DOUBLE: {
        auto value = result.double_value;
        if (spec.backend_spec.kind ==
                TQEX_GROUPED_AGGREGATE_KIND_AVG &&
            spec.input_type.id() == LogicalTypeId::DECIMAL) {
            int64_t scale_factor = 1;
            for (idx_t scale = 0;
                 scale < DecimalType::GetScale(spec.input_type); ++scale) {
                scale_factor *= 10;
            }
            value /= static_cast<double>(scale_factor);
        }
        return Value::DOUBLE(value);
    }
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(NumericCast<int32_t>(result.int64_value)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(result.int64_value));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(result.int64_value));
    default:
        throw InternalException("unsupported native grouped aggregate result type");
    }
}

LogicalType GroupedOutputSourceType(const NativePlan &plan, idx_t source) {
    const auto key_count = GroupedKeyCount(plan);
    if (source < key_count) {
        return GroupedKeyType(plan, source);
    }
    const auto affine_source_offset = key_count;
    const auto literal_source_offset =
        affine_source_offset + plan.grouped_affine_outputs.size();
    if (source < literal_source_offset) {
        return plan.grouped_affine_outputs[source - affine_source_offset]
            .result_type;
    }
    const auto aggregate_source_offset = GroupedAggregateSourceOffset(plan);
    if (source < aggregate_source_offset) {
        return GroupedLiteralOutputValue(
                   plan, source - literal_source_offset)
            .type();
    }
    const auto aggregate_index = source - aggregate_source_offset;
    if (aggregate_index >= plan.grouped_aggregates.size()) {
        throw InternalException("native grouped output source is out of range");
    }
    return plan.grouped_aggregates[aggregate_index].result_type;
}

idx_t GroupedNumericStateIndex(const NativePlan &plan,
                               idx_t sql_aggregate_index) {
    for (idx_t numeric_index = 0;
         numeric_index <
             plan.grouped_numeric_aggregate_output_indices.size();
         numeric_index++) {
        if (plan.grouped_numeric_aggregate_output_indices[numeric_index] ==
            sql_aggregate_index) {
            return numeric_index;
        }
    }
    throw InternalException(
        "native grouped SQL aggregate has no numeric backend mapping");
}

Value GroupedStringAggregateValue(
    const NativeSelectedGroupedStrings &result, idx_t row_index,
    int64_t expected_group_id) {
    const auto row_count = result.group_ids.size();
    if (row_index >= row_count || result.validity.size() != row_count ||
        result.offsets.size() != row_count + 1 ||
        result.group_ids[row_index] != expected_group_id) {
        throw InternalException(
            "native grouped string MIN selected result layout is invalid");
    }
    if (result.validity[row_index] == 0) {
        return Value(LogicalType::VARCHAR);
    }
    if (result.validity[row_index] != 1) {
        throw InternalException(
            "native grouped string MIN validity is not boolean");
    }
    const auto start = result.offsets[row_index];
    const auto end = result.offsets[row_index + 1];
    if (start < 0 || end < start ||
        NumericCast<uint64_t>(end) >
            NumericCast<uint64_t>(result.bytes.size())) {
        throw InternalException(
            "native grouped string MIN offsets are out of range");
    }
    string value;
    if (end > start) {
        value.assign(
            reinterpret_cast<const char *>(result.bytes.data() + start),
            NumericCast<idx_t>(end - start));
    }
    return Value(std::move(value));
}

Value GroupedRealKeyOutputValue(
    const NativePlan &plan, idx_t key_index, idx_t row_index,
    const vector<int64_t> &group_values,
    const NativeDenseStringKeys &string_group_values,
    const vector<NativeDenseCompositeComponent> &composite_group_values,
    idx_t group_count, idx_t key_output_row_index,
    idx_t key_output_row_count, int64_t null_group_id) {
    const auto key_count = GroupedKeyCount(plan);
    if (key_index >= key_count || row_index >= group_count) {
        throw InternalException(
            "native grouped real-key output index is out of range");
    }
    if (key_count > 1) {
        if (key_index >= composite_group_values.size()) {
            throw InternalException(
                "native grouped composite output component is unavailable");
        }
        return GroupedCompositeKeyValue(
            plan.grouped_keys[key_index], composite_group_values[key_index],
            key_output_row_index, key_output_row_count);
    }
    const auto &key_type = GroupedKeyType(plan, 0);
    if (key_type.id() == LogicalTypeId::VARCHAR) {
        if (key_output_row_index >= key_output_row_count) {
            throw InternalException(
                "native grouped string output row is out of range");
        }
        if (null_group_id >= 0 &&
            NumericCast<int64_t>(row_index) == null_group_id) {
            return Value(key_type);
        }
        return GroupedStringKeyValue(string_group_values,
                                     key_output_row_index,
                                     key_output_row_count);
    }
    if (null_group_id >= 0 &&
        NumericCast<int64_t>(row_index) == null_group_id) {
        return Value(key_type);
    }
    const auto group_value_index =
        plan.requires_group_key_encoding ? key_output_row_index : row_index;
    if (group_value_index >= group_values.size()) {
        throw InternalException(
            "native numeric grouped output row is out of range");
    }
    return GroupedKeyValue(key_type, group_values[group_value_index]);
}

int64_t GroupedSignedIntegerValue(const Value &value,
                                  const LogicalType &type) {
    if (value.IsNull() || value.type() != type) {
        throw InternalException(
            "native grouped affine determinant base value has an invalid type");
    }
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
        return value.GetValue<int8_t>();
    case LogicalTypeId::SMALLINT:
        return value.GetValue<int16_t>();
    case LogicalTypeId::INTEGER:
        return value.GetValue<int32_t>();
    case LogicalTypeId::BIGINT:
        return value.GetValue<int64_t>();
    default:
        throw InternalException(
            "native grouped affine determinant base is not signed integral");
    }
}

#include "execution/sparse_fixed_count_scan.inc"

Value GroupedOutputSourceValue(const NativePlan &plan, idx_t source, idx_t row_index,
                               const vector<int64_t> &group_values,
                               const NativeDenseStringKeys &string_group_values,
                               const vector<NativeDenseCompositeComponent> &composite_group_values,
                               const vector<NativeSelectedGroupedStrings> &string_aggregate_results,
                               const vector<tqex_grouped_aggregate_result> &results,
                               idx_t group_count, idx_t key_output_row_index,
                               idx_t key_output_row_count, idx_t result_row_index,
                               idx_t result_group_count, int64_t null_group_id) {
    if (row_index >= group_count) {
        throw InternalException("native grouped output row is out of range");
    }
    const auto key_count = GroupedKeyCount(plan);
    if (source < key_count) {
        return GroupedRealKeyOutputValue(
            plan, source, row_index, group_values, string_group_values,
            composite_group_values, group_count, key_output_row_index,
            key_output_row_count, null_group_id);
    }
    const auto literal_source_offset =
        key_count + plan.grouped_affine_outputs.size();
    if (source < literal_source_offset) {
        const auto &spec =
            plan.grouped_affine_outputs[source - key_count];
        auto base = GroupedRealKeyOutputValue(
            plan, spec.base_key_index, row_index, group_values,
            string_group_values, composite_group_values, group_count,
            key_output_row_index, key_output_row_count, null_group_id);
        if (base.IsNull()) {
            return Value(spec.result_type);
        }
        return GroupedKeyValue(
            spec.result_type,
            CheckedGroupedAffineInteger(
                spec, GroupedSignedIntegerValue(base, spec.result_type)));
    }
    const auto aggregate_source_offset = GroupedAggregateSourceOffset(plan);
    if (source < aggregate_source_offset) {
        return GroupedLiteralOutputValue(
            plan, source - literal_source_offset);
    }
    const auto aggregate_index = source - aggregate_source_offset;
    if (aggregate_index >= plan.grouped_aggregates.size()) {
        throw InternalException("native grouped output source is out of range");
    }
    const auto &aggregate = plan.grouped_aggregates[aggregate_index];
    if (aggregate.string_min) {
        if (aggregate_index >= string_aggregate_results.size()) {
            throw InternalException(
                "native grouped string MIN result is unavailable");
        }
        return GroupedStringAggregateValue(
            string_aggregate_results[aggregate_index], result_row_index,
            NumericCast<int64_t>(row_index));
    }
    if (result_row_index >= result_group_count) {
        throw InternalException("native grouped aggregate result row is out of range");
    }
    const auto numeric_index =
        GroupedNumericStateIndex(plan, aggregate_index);
    const auto result_index =
        numeric_index * result_group_count + result_row_index;
    if (result_index >= results.size()) {
        throw InternalException("native grouped aggregate result index is out of range");
    }
    return GroupedAggregateResultValue(aggregate, results[result_index]);
}

Value GroupedDictionaryCountOnceOutputValue(
    const NativePlan &plan, idx_t source, idx_t row_index,
    const NativeStringDictionarySelectedValues &keys,
    const NativeDictionaryGroupedCountView &rows) {
    const auto key_count = GroupedKeyCount(plan);
    if (source < key_count) {
        if (key_count != 1 || source != 0) {
            throw InternalException(
                "native dictionary count-once key mapping is invalid");
        }
        return SelectedDictionaryStringValue(keys, row_index);
    }
    const auto aggregate_source_offset = GroupedAggregateSourceOffset(plan);
    if (source < aggregate_source_offset) {
        return GroupedLiteralOutputValue(plan, source - key_count);
    }
    if (source != aggregate_source_offset ||
        plan.grouped_aggregates.size() != 1 ||
        row_index >= rows.counts.size()) {
        throw InternalException(
            "native dictionary count-once aggregate mapping is invalid");
    }
    return Value::BIGINT(rows.counts[row_index]);
}

Value GroupedNumericPairCountWindowOutputValue(
    const NativePlan &plan, idx_t source, idx_t row_index,
    const NativeNumericPairCountWindowView &rows) {
    if (row_index >= rows.counts.size() ||
        rows.key0.size() != rows.counts.size() ||
        rows.key1.size() != rows.counts.size() ||
        rows.key0_validity.size() != rows.counts.size() ||
        rows.key1_validity.size() != rows.counts.size()) {
        throw InternalException(
            "native numeric pair count window output row is invalid");
    }
    if (source < 2) {
        const auto valid = source == 0 ? rows.key0_validity[row_index]
                                       : rows.key1_validity[row_index];
        const auto value = source == 0 ? rows.key0[row_index]
                                       : rows.key1[row_index];
        const auto &type = GroupedKeyType(plan, source);
        return valid ? GroupedKeyValue(type, value) : Value(type);
    }
    if (source != GroupedAggregateSourceOffset(plan)) {
        throw InternalException(
            "native numeric pair count window output mapping is invalid");
    }
    return Value::BIGINT(rows.counts[row_index]);
}

Value GroupedTemporalMinuteCountOutputValue(
    const NativePlan &plan, idx_t source, idx_t row_index,
    const NativeTemporalCountOnceView &rows) {
    if (row_index >= rows.counts.size() ||
        rows.minute_buckets.size() != rows.counts.size() ||
        rows.key_validity.size() != rows.counts.size()) {
        throw InternalException(
            "native temporal minute count output row is invalid");
    }
    if (source == 0) {
        return rows.key_validity[row_index]
                   ? Value::TIMESTAMP(
                         timestamp_t(rows.minute_buckets[row_index]))
                   : Value(LogicalType::TIMESTAMP);
    }
    if (source != GroupedAggregateSourceOffset(plan)) {
        throw InternalException(
            "native temporal minute count output mapping is invalid");
    }
    return Value::BIGINT(rows.counts[row_index]);
}

Value GroupedUniqueCountOutputValue(
    const NativePlan &plan, idx_t source, idx_t row_index,
    const NativeGroupKeyUniqueCountView &rows) {
    if (row_index >= rows.keys.size() ||
        rows.key_validity.size() != rows.keys.size() ||
        rows.counts.size() != rows.keys.size()) {
        throw InternalException(
            "native grouped unique-count output row is out of range");
    }
    const auto key_count = GroupedKeyCount(plan);
    if (key_count != 1) {
        throw InternalException(
            "native grouped unique-count requires exactly one real key");
    }
    const auto &key_type = GroupedKeyType(plan, 0);
    const auto key_valid = rows.key_validity[row_index] != 0;
    if (source < key_count) {
        return key_valid ? GroupedKeyValue(key_type, rows.keys[row_index])
                         : Value(key_type);
    }
    const auto literal_source_offset =
        key_count + plan.grouped_affine_outputs.size();
    if (source < literal_source_offset) {
        const auto &spec =
            plan.grouped_affine_outputs[source - key_count];
        if (spec.base_key_index != 0 || spec.result_type != key_type) {
            throw InternalException(
                "native grouped unique-count affine output contract is inconsistent");
        }
        if (!key_valid) {
            return Value(spec.result_type);
        }
        return GroupedKeyValue(
            spec.result_type,
            CheckedGroupedAffineInteger(spec, rows.keys[row_index]));
    }
    const auto aggregate_source_offset = GroupedAggregateSourceOffset(plan);
    if (source < aggregate_source_offset) {
        return GroupedLiteralOutputValue(
            plan, source - literal_source_offset);
    }
    if (source != aggregate_source_offset ||
        plan.grouped_aggregates.size() != 1) {
        throw InternalException(
            "native grouped unique-count aggregate mapping is invalid");
    }
    return Value::BIGINT(rows.counts[row_index]);
}

void InitializeGroupedCandidateColumns(TqexExecutionSourceState &state, const NativePlan &plan,
                                      idx_t row_count) {
    if (!state.grouped_order_candidate_columns.empty()) {
        return;
    }
    state.grouped_order_candidate_columns.resize(plan.grouped_order_sources.size());
    for (idx_t source_index = 0; source_index < plan.grouped_order_sources.size();
         source_index++) {
        const auto source = plan.grouped_order_sources[source_index];
        const auto type = GroupedOutputSourceType(plan, source);
        int32_t scalar_type = 0;
        if (!TryMapBatchScalarType(type, scalar_type)) {
            throw InternalException("native grouped ORDER BY source type is not supported");
        }
        state.grouped_order_candidate_columns[source_index].Initialize(type.id(), scalar_type,
                                                                      row_count);
    }
}

Value LinearAggregateResultValue(const LogicalType &type,
                                 const tqex_linear_aggregate_result &result) {
    if (result.is_null) {
        return Value(type);
    }
    if (type.id() != LogicalTypeId::HUGEINT ||
        result.value_kind != TQEX_LINEAR_AGGREGATE_VALUE_KIND_INT128) {
        throw InternalException("native linear aggregate result type is not HUGEINT/INT128");
    }
    return Value::HUGEINT(hugeint_t(result.int128_upper, result.int128_lower));
}

Value DecimalAffineResultValue(const LogicalType &type,
                               const tqex_decimal_affine_product_sum_result &result) {
    if (result.is_null) {
        return Value(type);
    }
    if (type.InternalType() != PhysicalType::INT128) {
        throw InternalException("native decimal affine aggregate result is not INT128");
    }
    return Value::DECIMAL(hugeint_t(result.int128_upper, result.int128_lower),
                          DecimalType::GetWidth(type), DecimalType::GetScale(type));
}

Value PostAggregateRatioValue(const NativePostAggregateRatioSpec &spec,
                              const vector<tqex_decimal_affine_product_sum_result> &results) {
    if (spec.numerator_index >= results.size() || spec.denominator_index >= results.size()) {
        throw InternalException("native post aggregate ratio references an invalid aggregate slot");
    }
    const auto &numerator = results[spec.numerator_index];
    const auto &denominator = results[spec.denominator_index];
    if (numerator.is_null || denominator.is_null) {
        return Value(spec.result_type);
    }
    long double numerator_raw = 0;
    long double denominator_raw = 0;
    if (!Hugeint::TryCast(hugeint_t(numerator.int128_upper, numerator.int128_lower),
                          numerator_raw) ||
        !Hugeint::TryCast(hugeint_t(denominator.int128_upper, denominator.int128_lower),
                          denominator_raw)) {
        throw InternalException("native post-aggregate ratio cannot convert its DECIMAL carrier");
    }
    if (denominator_raw == 0.0L) {
        return Value(spec.result_type);
    }
    auto value = Value::DOUBLE(static_cast<double>(spec.multiplier * numerator_raw /
                                                  denominator_raw));
    if (spec.result_type.id() != LogicalTypeId::DOUBLE) {
        value = value.DefaultCastAs(spec.result_type);
    }
    return value;
}

const NativeStageNode &RequireSingleNativeStageKind(const NativePlan &plan,
                                                    NativeStageKind kind) {
    if (!plan.stage_graph) {
        throw InternalException("native stage execution requires a graph");
    }
    const NativeStageNode *matched = nullptr;
    for (auto &node : plan.stage_graph->Nodes()) {
        if (node.kind != kind) {
            continue;
        }
        if (matched) {
            throw InternalException(
                "native first-slice graph contains duplicate singleton stages");
        }
        matched = &node;
    }
    if (!matched) {
        throw InternalException(
            "native first-slice graph is missing a required stage");
    }
    return *matched;
}

const NativeStageNode &RequireNativeStageDataDependency(
    const NativePlan &plan, const NativeStageNode &node,
    NativeStageKind expected_kind) {
    if (node.data_dependencies.size() != 1) {
        throw InternalException(
            "native first-slice stage must have one data dependency");
    }
    return RequireNativeStageNode(plan, node.data_dependencies[0],
                                  expected_kind);
}

const NativeStageNode &RequireNativeStageDataDependency(
    const NativePlan &plan, const NativeStageNode &node) {
    if (!plan.stage_graph || node.data_dependencies.size() != 1) {
        throw InternalException(
            "native stage must have one data dependency");
    }
    const NativeStageNode *matched = nullptr;
    for (auto &candidate : plan.stage_graph->Nodes()) {
        if (candidate.id != node.data_dependencies[0]) {
            continue;
        }
        if (matched) {
            throw InternalException("native stage dependency id is duplicated");
        }
        matched = &candidate;
    }
    if (!matched) {
        throw InternalException("native stage dependency is unavailable");
    }
    return *matched;
}

struct NativeStageInputPipeline {
    NativeStageInputPipeline(const NativeStageNode *scan_p,
                             const NativeStageNode *evaluate_p)
        : scan(scan_p), evaluate(evaluate_p) {
    }

    const NativeStageNode *scan;
    const NativeStageNode *evaluate;
};

NativeStageInputPipeline ResolveNativeStageInputPipeline(
    const NativePlan &plan, const NativeStageNode &consumer) {
    const auto &input = RequireNativeStageDataDependency(plan, consumer);
    if (input.kind == NativeStageKind::SCAN) {
        return NativeStageInputPipeline {&input, nullptr};
    }
    if (input.kind != NativeStageKind::EVALUATE) {
        throw InternalException(
            "native hash stage input must be SCAN or EVALUATE");
    }
    const auto &scan = RequireNativeStageDataDependency(
        plan, input, NativeStageKind::SCAN);
    return NativeStageInputPipeline {&scan, &input};
}

int32_t NativeStageHashJoinKind(NativeStageJoinKind kind) {
    switch (kind) {
    case NativeStageJoinKind::INNER:
        return TQEX_HASH_JOIN_KIND_INNER;
    case NativeStageJoinKind::LEFT:
        return TQEX_HASH_JOIN_KIND_LEFT;
    case NativeStageJoinKind::SEMI:
        return TQEX_HASH_JOIN_KIND_SEMI;
    case NativeStageJoinKind::ANTI:
        return TQEX_HASH_JOIN_KIND_ANTI;
    }
    throw InternalException("native stage hash join kind is unsupported");
}

const NativeStageSlotType &RequireNativeStageSlotType(
    const NativePlan &plan, NativeSlotId slot_id) {
    if (!plan.stage_graph) {
        throw InternalException("native stage slot lookup requires a graph");
    }
    const NativeStageSlotType *matched = nullptr;
    for (auto &slot : plan.stage_graph->Slots()) {
        if (slot.id == slot_id) {
            if (matched) {
                throw InternalException("native stage slot id is duplicated");
            }
            matched = &slot.type;
        }
    }
    if (!matched) {
        throw InternalException("native stage slot type is unavailable");
    }
    return *matched;
}

int32_t NativeStageHashKeyScalar(const NativeStageSlotType &type) {
    if (type.physical_type == NativeStagePhysicalType::INT32) {
        return TQEX_HASH_JOIN_SCALAR_INT32;
    }
    if (type.physical_type == NativeStagePhysicalType::INT64) {
        return TQEX_HASH_JOIN_SCALAR_INT64;
    }
    throw InternalException(
        "native stage hash key must use an INT32 or INT64 carrier");
}

int32_t NativeStageBatchScalar(const NativeStageSlotType &type) {
    switch (type.physical_type) {
    case NativeStagePhysicalType::BOOL:
        return TQEX_BATCH_SCALAR_BOOL;
    case NativeStagePhysicalType::INT32:
        return TQEX_BATCH_SCALAR_INT32;
    case NativeStagePhysicalType::INT64:
        return TQEX_BATCH_SCALAR_INT64;
    case NativeStagePhysicalType::FLOAT32:
        return TQEX_BATCH_SCALAR_FLOAT32;
    case NativeStagePhysicalType::FLOAT64:
        return TQEX_BATCH_SCALAR_FLOAT64;
    case NativeStagePhysicalType::STRING:
        return TQEX_BATCH_SCALAR_STRING;
    case NativeStagePhysicalType::INT128_RESULT:
        break;
    }
    throw InternalException(
        "native stage batch slot uses a non-resident carrier");
}

int32_t NativeStageGroupKeyScalar(const NativeStageSlotType &type) {
    switch (type.physical_type) {
    case NativeStagePhysicalType::INT32:
        return TQEX_GROUP_KEY_SCALAR_INT32;
    case NativeStagePhysicalType::INT64:
        return TQEX_GROUP_KEY_SCALAR_INT64;
    case NativeStagePhysicalType::STRING:
        return TQEX_GROUP_KEY_SCALAR_STRING;
    default:
        throw InternalException(
            "native stage group key carrier is unsupported");
    }
}

int32_t NativeStageRepresentativeScalar(const NativeStageSlotType &type) {
    switch (type.physical_type) {
    case NativeStagePhysicalType::BOOL:
        return TQEX_REPRESENTATIVE_SCALAR_BOOL;
    case NativeStagePhysicalType::INT32:
        return TQEX_REPRESENTATIVE_SCALAR_INT32;
    case NativeStagePhysicalType::INT64:
        return TQEX_REPRESENTATIVE_SCALAR_INT64;
    case NativeStagePhysicalType::STRING:
        return TQEX_REPRESENTATIVE_SCALAR_STRING;
    default:
        throw InternalException(
            "native representative payload carrier is unsupported");
    }
}

int32_t NativeStageGroupedScalar(const NativeStageSlotType &type) {
    switch (type.physical_type) {
    case NativeStagePhysicalType::INT32:
        return TQEX_GROUPED_AGGREGATE_SCALAR_INT32;
    case NativeStagePhysicalType::INT64:
        return TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    case NativeStagePhysicalType::FLOAT32:
        return TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT32;
    case NativeStagePhysicalType::FLOAT64:
        return TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT64;
    default:
        throw InternalException(
            "native stage grouped aggregate carrier is unsupported");
    }
}

int32_t NativeStageGroupedKind(NativeStageAggregateKind kind) {
    switch (kind) {
    case NativeStageAggregateKind::COUNT_STAR:
        return TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
    case NativeStageAggregateKind::COUNT_VALUE:
        return TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE;
    case NativeStageAggregateKind::SUM:
        return TQEX_GROUPED_AGGREGATE_KIND_SUM;
    case NativeStageAggregateKind::MIN:
        return TQEX_GROUPED_AGGREGATE_KIND_MIN;
    case NativeStageAggregateKind::MAX:
        return TQEX_GROUPED_AGGREGATE_KIND_MAX;
    case NativeStageAggregateKind::AVG:
        return TQEX_GROUPED_AGGREGATE_KIND_AVG;
    case NativeStageAggregateKind::COUNT_DISTINCT:
        return TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT;
    }
    throw InternalException("native stage aggregate kind is unsupported");
}

int64_t CheckedNativeStagePayloadAdd(int64_t left, int64_t right) {
    if (left < 0 || right < 0 ||
        left > std::numeric_limits<int64_t>::max() - right) {
        throw OutOfRangeException(
            "native stage logical resident payload byte count overflow");
    }
    return left + right;
}

int64_t CheckedNativeStagePayloadMultiply(int64_t count, int64_t width) {
    if (count < 0 || width < 0 ||
        (count != 0 && width > std::numeric_limits<int64_t>::max() / count)) {
        throw OutOfRangeException(
            "native stage logical resident payload byte count overflow");
    }
    return count * width;
}

int64_t NativeStageAppendedPayloadBytes(
    const NativePlan &plan, const std::vector<NativeSlotId> &output_slots,
    int64_t row_count) {
    int64_t bytes = 0;
    for (auto slot : output_slots) {
        const auto &type = RequireNativeStageSlotType(plan, slot);
        int64_t width = 0;
        switch (type.physical_type) {
        case NativeStagePhysicalType::BOOL:
            width = 1;
            break;
        case NativeStagePhysicalType::INT32:
        case NativeStagePhysicalType::FLOAT32:
            width = 4;
            break;
        case NativeStagePhysicalType::INT64:
        case NativeStagePhysicalType::FLOAT64:
            width = 8;
            break;
        case NativeStagePhysicalType::STRING:
            throw InternalException(
                "native first-slice evaluate cannot append an unbounded VARCHAR slot");
        case NativeStagePhysicalType::INT128_RESULT:
            throw InternalException(
                "native INT128 result cannot be resident");
        }
        bytes = CheckedNativeStagePayloadAdd(
            bytes, CheckedNativeStagePayloadMultiply(row_count, width + 1));
    }
    return bytes;
}

int64_t NativeStageEvaluateAppendedPayloadBytes(
    const NativePlan &plan, const NativeStageEvaluateRuntimeSpec &runtime,
    const std::vector<NativeSlotId> &output_slots, int64_t row_count) {
    int64_t bytes = 0;
    for (auto slot : output_slots) {
        const auto &type = RequireNativeStageSlotType(plan, slot);
        if (type.physical_type != NativeStagePhysicalType::STRING) {
            bytes = CheckedNativeStagePayloadAdd(
                bytes, NativeStageAppendedPayloadBytes(plan, {slot}, row_count));
            continue;
        }
        const NativeStageStringTransformRuntimeSpec *matched = nullptr;
        for (const auto &transform : runtime.string_transforms) {
            if (transform.output_slot != slot) {
                continue;
            }
            if (matched) {
                throw InternalException(
                    "native stage evaluate VARCHAR output is produced by multiple transforms");
            }
            matched = &transform;
        }
        if (!matched ||
            matched->transform.max_output_payload_bytes <= 0) {
            throw InternalException(
                "native stage evaluate VARCHAR output requires a bounded string transform");
        }
        bytes = CheckedNativeStagePayloadAdd(
            bytes, matched->transform.max_output_payload_bytes);
    }
    return bytes;
}

int64_t NativeStageScanPayloadUpper(
    const NativePlan &plan, const std::vector<NativeSlotId> &output_slots,
    int64_t row_count, int64_t string_byte_budget) {
    auto bytes = row_count; // NativeBatch selection.
    bool has_string = false;
    for (auto slot : output_slots) {
        const auto &type = RequireNativeStageSlotType(plan, slot);
        int64_t width = 0;
        switch (type.physical_type) {
        case NativeStagePhysicalType::BOOL:
            width = 1;
            break;
        case NativeStagePhysicalType::INT32:
        case NativeStagePhysicalType::FLOAT32:
            width = 4;
            break;
        case NativeStagePhysicalType::INT64:
        case NativeStagePhysicalType::FLOAT64:
            width = 8;
            break;
        case NativeStagePhysicalType::STRING:
            has_string = true;
            bytes = CheckedNativeStagePayloadAdd(
                bytes, CheckedNativeStagePayloadMultiply(row_count, 9));
            bytes = CheckedNativeStagePayloadAdd(bytes, 8);
            continue;
        case NativeStagePhysicalType::INT128_RESULT:
            throw InternalException(
                "native scan cannot materialize an INT128 result slot");
        }
        bytes = CheckedNativeStagePayloadAdd(
            bytes, CheckedNativeStagePayloadMultiply(row_count, width + 1));
    }
    if (has_string) {
        bytes = CheckedNativeStagePayloadAdd(bytes, string_byte_budget);
    }
    return bytes;
}

int64_t NativeStageEvaluateWorkspaceUpper(
    const NativeStageEvaluateRuntimeSpec &runtime, int64_t row_count) {
    int64_t string_workspace = 0;
    for (const auto &transform : runtime.string_transforms) {
        if (transform.transform.max_temporary_payload_bytes < 0) {
            throw InternalException(
                "native stage string transform has a negative temporary payload bound");
        }
        string_workspace = std::max(
            string_workspace,
            transform.transform.max_temporary_payload_bytes);
    }
    for (const auto &string_bool : runtime.string_bools) {
        const auto literal_bytes = NumericCast<int64_t>(
            string_bool.predicate.literal.size());
        const auto byte_index_workspace =
            CheckedNativeStagePayloadMultiply(row_count, 25);
        auto literal_compare_workspace = CheckedNativeStagePayloadMultiply(
            CheckedNativeStagePayloadMultiply(row_count, literal_bytes), 10);
        literal_compare_workspace = CheckedNativeStagePayloadAdd(
            literal_compare_workspace,
            CheckedNativeStagePayloadMultiply(row_count, 18));
        literal_compare_workspace = CheckedNativeStagePayloadAdd(
            literal_compare_workspace,
            CheckedNativeStagePayloadMultiply(literal_bytes, 8));
        string_workspace = std::max(
            string_workspace,
            std::max(byte_index_workspace, literal_compare_workspace));
    }

    vector<NativeSlotId> unique_expression_inputs;
    for (auto slot : runtime.expression_input_slots) {
        if (std::find(unique_expression_inputs.begin(),
                      unique_expression_inputs.end(), slot) ==
            unique_expression_inputs.end()) {
            unique_expression_inputs.push_back(slot);
        }
    }
    int64_t max_expression_instructions = 0;
    for (const auto &output : runtime.expression_outputs) {
        max_expression_instructions = std::max(
            max_expression_instructions, output.instruction_count);
    }
    auto expression_per_row = CheckedNativeStagePayloadAdd(
        NumericCast<int64_t>(unique_expression_inputs.size()), 16);
    expression_per_row = CheckedNativeStagePayloadAdd(
        expression_per_row,
        CheckedNativeStagePayloadMultiply(max_expression_instructions, 9));
    const auto expression_workspace =
        runtime.expression_outputs.empty()
            ? int64_t(0)
            : CheckedNativeStagePayloadMultiply(row_count,
                                                expression_per_row);

    int64_t filter_workspace = 0;
    if (!runtime.filter_clauses.empty()) {
        for (const auto &clause : runtime.filter_clauses) {
            if (clause.kind == TQEX_FILTER_CLAUSE_IN) {
                filter_workspace = std::max(
                    filter_workspace,
                    CheckedNativeStagePayloadAdd(
                        CheckedNativeStagePayloadMultiply(row_count, 16),
                        CheckedNativeStagePayloadMultiply(
                            NumericCast<int64_t>(clause.in_values.size()),
                            8)));
            }
        }
        filter_workspace = std::max(
            filter_workspace,
            CheckedNativeStagePayloadMultiply(
                row_count,
                NumericCast<int64_t>(runtime.filter_clauses.size() + 1)));
    }
    const auto selection_workspace = runtime.intersect_selection
                                         ? CheckedNativeStagePayloadMultiply(
                                               row_count, 2)
                                         : int64_t(0);
    return std::max(
        std::max(string_workspace, expression_workspace),
        std::max(filter_workspace, selection_workspace));
}

int64_t NativeStagePreparedLiteralPayloadUpper(const NativePlan &plan) {
    int64_t bytes = 0;
    for (const auto &runtime : plan.stage_evaluate_runtime_specs) {
        for (const auto &string_bool : runtime.string_bools) {
            bytes = CheckedNativeStagePayloadAdd(
                bytes, NumericCast<int64_t>(
                           string_bool.predicate.literal.size()));
        }
    }
    return bytes;
}

void RequireNativeStageLivePayload(int64_t requested, int64_t budget,
                                   const char *operation) {
    if (requested < 0 || budget <= 0 || requested > budget) {
        throw OutOfMemoryException(
            "native stage %s logical tensor payload requested=%lld budget=%lld (host staging buffers, allocator metadata, and caching reserves excluded)",
            operation, requested, budget);
    }
}

struct NativeStageGroupedFirstSliceShape {
    int64_t count_specs = 0;
    int64_t integer_sum_specs = 0;
    int64_t integer_minmax_specs = 0;
    int64_t distinct_specs = 0;
};

NativeStageGroupedFirstSliceShape NativeStageGroupedShape(
    const NativePlan &plan, const NativeGroupEncodeStageSpec &group_spec,
    const NativeGroupUpdateStageSpec &update_spec) {
    if (RequireNativeStageSlotType(plan, group_spec.group_id_slot)
            .physical_type != NativeStagePhysicalType::INT64) {
        throw InvalidInputException(
            "native stage grouped workspace accounting requires INT64 group ids");
    }
    NativeStageGroupedFirstSliceShape shape;
    for (const auto &aggregate : update_spec.aggregates) {
        if (aggregate.kind == NativeStageAggregateKind::COUNT_STAR ||
            aggregate.kind == NativeStageAggregateKind::COUNT_VALUE) {
            shape.count_specs++;
            continue;
        }
        if (aggregate.kind == NativeStageAggregateKind::COUNT_DISTINCT) {
            const auto physical =
                RequireNativeStageSlotType(plan, aggregate.input_slot)
                    .physical_type;
            if (physical != NativeStagePhysicalType::INT32 &&
                physical != NativeStagePhysicalType::INT64) {
                throw InvalidInputException(
                    "native stage grouped COUNT_DISTINCT requires INT32 or INT64 input");
            }
            shape.distinct_specs++;
            continue;
        }
        if (aggregate.kind == NativeStageAggregateKind::SUM ||
            aggregate.kind == NativeStageAggregateKind::AVG) {
            const auto physical =
                RequireNativeStageSlotType(plan, aggregate.input_slot)
                    .physical_type;
            if (physical != NativeStagePhysicalType::INT32 &&
                physical != NativeStagePhysicalType::INT64) {
                throw InvalidInputException(
                    "native stage grouped integer SUM/AVG requires INT32 or INT64 input");
            }
            shape.integer_sum_specs++;
            continue;
        }
        if (aggregate.kind == NativeStageAggregateKind::MIN ||
            aggregate.kind == NativeStageAggregateKind::MAX) {
            const auto physical =
                RequireNativeStageSlotType(plan, aggregate.input_slot)
                    .physical_type;
            if (physical != NativeStagePhysicalType::INT32 &&
                physical != NativeStagePhysicalType::INT64) {
                throw InvalidInputException(
                    "native stage grouped MIN/MAX requires INT32 or INT64 input");
            }
            shape.integer_minmax_specs++;
            continue;
        }
        throw InvalidInputException(
            "native stage grouped workspace accounting only admits COUNT, COUNT_DISTINCT, integer SUM/AVG, and integer MIN/MAX");
    }
    if (shape.count_specs == 0 && shape.integer_sum_specs == 0 &&
        shape.integer_minmax_specs == 0 && shape.distinct_specs == 0) {
        throw InvalidInputException(
            "native stage grouped workspace accounting requires an aggregate");
    }
    return shape;
}

int64_t NativeStageGroupedOwnedPayloadUpper(
    const NativeStageGroupedFirstSliceShape &shape, int64_t capacity) {
    auto bytes = CheckedNativeStagePayloadMultiply(
        CheckedNativeStagePayloadMultiply(capacity, 8), shape.count_specs);
    bytes = CheckedNativeStagePayloadAdd(
        bytes, CheckedNativeStagePayloadMultiply(
                   CheckedNativeStagePayloadMultiply(capacity, 40),
                   shape.integer_sum_specs));
    bytes = CheckedNativeStagePayloadAdd(
        bytes, CheckedNativeStagePayloadMultiply(
                   CheckedNativeStagePayloadMultiply(capacity, 9),
                   shape.integer_minmax_specs));
    return CheckedNativeStagePayloadAdd(bytes, 4096);
}

int64_t NativeStageGroupedUpdateWorkspaceUpper(
    const NativeStageGroupedFirstSliceShape &shape, int64_t row_count,
    int64_t allocated_capacity) {
    const auto chunk_rows = std::min<int64_t>(row_count, 1LL << 20);
    const auto retained = CheckedNativeStagePayloadMultiply(
        row_count,
        (shape.integer_sum_specs > 0 || shape.integer_minmax_specs > 0)
            ? 10
            : 9);
    int64_t transient = 0;
    if (shape.count_specs > 0) {
        const auto count_left = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(chunk_rows, 24),
            CheckedNativeStagePayloadMultiply(allocated_capacity, 17));
        const auto count_right = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(chunk_rows, 16),
            CheckedNativeStagePayloadMultiply(allocated_capacity, 25));
        transient = std::max(count_left, count_right);
    }
    if (shape.integer_sum_specs > 0 || shape.integer_minmax_specs > 0) {
        const auto sum_left = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(chunk_rows, 69),
            CheckedNativeStagePayloadMultiply(allocated_capacity, 41));
        const auto sum_right = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(chunk_rows, 20),
            CheckedNativeStagePayloadMultiply(allocated_capacity, 89));
        transient = std::max(transient, std::max(sum_left, sum_right));
    }
    return CheckedNativeStagePayloadAdd(retained, transient);
}

int64_t NativeStageNextGroupedCapacity(int64_t allocated_capacity,
                                       int64_t required_groups,
                                       int64_t max_groups) {
    if (allocated_capacity < 0 || required_groups < 0 || max_groups < 0 ||
        allocated_capacity > max_groups || required_groups > max_groups) {
        throw InvalidInputException(
            "native stage grouped reserve capacity contract is invalid");
    }
    if (required_groups <= allocated_capacity) {
        return allocated_capacity;
    }
    auto next = std::max<int64_t>(allocated_capacity, 1);
    while (next < required_groups) {
        if (next > max_groups / 2) {
            next = max_groups;
            break;
        }
        next *= 2;
    }
    if (next < required_groups || next > max_groups) {
        throw InvalidInputException(
            "native stage grouped reserve exceeds its maximum capacity");
    }
    return next;
}

int64_t NativeStageGroupedReservePayloadUpper(
    const NativeStageGroupedFirstSliceShape &shape,
    int64_t old_capacity, int64_t new_capacity) {
    auto bytes = NativeStageGroupedOwnedPayloadUpper(shape, new_capacity);
    if (new_capacity > old_capacity) {
        bytes = CheckedNativeStagePayloadAdd(
            bytes, CheckedNativeStagePayloadMultiply(old_capacity, 8));
    }
    return bytes;
}

void AssignNativeStageScanSlots(
    const NativeStageScanRuntimeSpec &runtime,
    const vector<int32_t> &scan_resident_slots,
    NativeStageResidentSlots &stage_slots) {
    if (runtime.output_slots.size() != runtime.output_sources.size()) {
        throw InternalException(
            "native stage scan output/source arity differs");
    }
    for (idx_t index = 0; index < runtime.output_slots.size(); ++index) {
        const auto source = runtime.output_sources[index];
        if (source >= scan_resident_slots.size() ||
            scan_resident_slots[source] < 0) {
            throw InternalException(
                "native stage scan source is not resident");
        }
        stage_slots.Assign(runtime.output_slots[index],
                           scan_resident_slots[source], "scan output");
    }
}

Value NativeStageGroupedResultValue(
    const LogicalType &type,
    const tqex_grouped_aggregate_result &result) {
    if (result.is_null) {
        return Value(type);
    }
    if (type.id() == LogicalTypeId::HUGEINT &&
        result.value_kind == TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
        return Value::HUGEINT(
            hugeint_t(result.int128_upper, result.int128_lower));
    }
    if (type.id() == LogicalTypeId::DECIMAL &&
        type.InternalType() == PhysicalType::INT128 &&
        result.value_kind == TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
        return Value::DECIMAL(
            hugeint_t(result.int128_upper, result.int128_lower),
            DecimalType::GetWidth(type), DecimalType::GetScale(type));
    }
    if (type.id() == LogicalTypeId::BIGINT &&
        result.value_kind == TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64) {
        return Value::BIGINT(result.int64_value);
    }
    throw InternalException(
        "native stage grouped result type is unsupported");
}

Value NativeStageGroupedRatioValue(
    const LogicalType &type,
    const tqex_grouped_aggregate_result &numerator,
    const tqex_grouped_aggregate_result &denominator) {
    if (type.id() != LogicalTypeId::DOUBLE || numerator.is_null ||
        denominator.is_null) {
        return Value(type);
    }
    if (numerator.value_kind !=
            TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128 ||
        denominator.value_kind !=
            TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
        throw InternalException(
            "native stage grouped ratio inputs are not INT128");
    }
    const hugeint_t numerator_value(numerator.int128_upper,
                                    numerator.int128_lower);
    const hugeint_t denominator_value(denominator.int128_upper,
                                      denominator.int128_lower);
    if (denominator_value == hugeint_t(0)) {
        return Value(type);
    }
    long double numerator_raw = 0;
    long double denominator_raw = 0;
    if (!Hugeint::TryCast(numerator_value, numerator_raw) ||
        !Hugeint::TryCast(denominator_value, denominator_raw)) {
        throw InternalException(
            "native stage grouped ratio cannot convert INT128 inputs");
    }
    return Value::DOUBLE(
        static_cast<double>(numerator_raw / denominator_raw));
}

SourceResultType ExecuteNativeStageGraphSingleHash(ExecutionContext &context,
                                                   DataChunk &chunk,
                                                   const NativePlan &plan) {
    if (!plan.stage_graph || !plan.aggregate_backend) {
        throw InternalException(
            "native stage execution requires a prepared graph and backend");
    }
    const auto validation = ValidateNativeStageGraph(*plan.stage_graph);
    if (!validation.valid) {
        throw InternalException("native stage graph failed physical validation: %s",
                                validation.error);
    }
    const auto &graph = *plan.stage_graph;
    const auto &project_node =
        RequireSingleNativeStageKind(plan, NativeStageKind::FINAL_PROJECT);
    if (graph.Sink() != project_node.id) {
        throw InternalException(
            "native stage final project is not the declared sink");
    }
    const auto &order_node = RequireNativeStageDataDependency(
        plan, project_node, NativeStageKind::FINAL_ORDER);
    const auto &update_node = RequireNativeStageDataDependency(
        plan, order_node, NativeStageKind::GROUP_UPDATE);
    const auto &group_node = RequireNativeStageDataDependency(
        plan, update_node, NativeStageKind::GROUP_ENCODE);
    const auto &group_input_node =
        RequireNativeStageDataDependency(plan, group_node);
    const NativeStageNode *post_evaluate_node = nullptr;
    const NativeStageNode *probe_node = nullptr;
    if (group_input_node.kind == NativeStageKind::EVALUATE) {
        post_evaluate_node = &group_input_node;
        probe_node = &RequireNativeStageDataDependency(
            plan, group_input_node, NativeStageKind::HASH_PROBE);
    } else if (group_input_node.kind == NativeStageKind::HASH_PROBE) {
        probe_node = &group_input_node;
    } else {
        throw InternalException(
            "native stage grouping input must be HASH_PROBE or EVALUATE");
    }
    const auto &build_node =
        RequireSingleNativeStageKind(plan, NativeStageKind::HASH_BUILD);
    const auto build_pipeline =
        ResolveNativeStageInputPipeline(plan, build_node);
    const auto probe_pipeline =
        ResolveNativeStageInputPipeline(plan, *probe_node);
    const auto &build_scan_node = *build_pipeline.scan;
    const auto &probe_scan_node = *probe_pipeline.scan;
    const auto *build_evaluate_node = build_pipeline.evaluate;
    const auto *probe_evaluate_node = probe_pipeline.evaluate;
    if (build_scan_node.id == probe_scan_node.id ||
        (build_evaluate_node && post_evaluate_node &&
         build_evaluate_node->id == post_evaluate_node->id) ||
        (probe_evaluate_node && post_evaluate_node &&
         probe_evaluate_node->id == post_evaluate_node->id)) {
        throw InternalException(
            "native stage build and probe pipelines are not distinct");
    }

    if (build_scan_node.spec_index >= graph.Scans().size() ||
        probe_scan_node.spec_index >= graph.Scans().size() ||
        build_node.spec_index >= graph.HashBuilds().size() ||
        probe_node->spec_index >= graph.HashProbes().size() ||
        group_node.spec_index >= graph.GroupEncodes().size() ||
        update_node.spec_index >= graph.GroupUpdates().size() ||
        order_node.spec_index >= graph.FinalOrders().size() ||
        project_node.spec_index >= graph.FinalProjects().size()) {
        throw InternalException(
            "native stage kind-specific spec index is out of range");
    }
    const auto &build_scan_spec = graph.Scans()[build_scan_node.spec_index];
    const auto &probe_scan_spec = graph.Scans()[probe_scan_node.spec_index];
    const auto &hash_build_spec = graph.HashBuilds()[build_node.spec_index];
    const auto &hash_probe_spec = graph.HashProbes()[probe_node->spec_index];
    const auto &group_spec = graph.GroupEncodes()[group_node.spec_index];
    const auto &update_spec = graph.GroupUpdates()[update_node.spec_index];
    const auto &order_spec = graph.FinalOrders()[order_node.spec_index];
    const auto &project_spec = graph.FinalProjects()[project_node.spec_index];
    if (graph.Budget().max_final_rows > STANDARD_VECTOR_SIZE) {
        throw InvalidInputException(
            "native stage one-shot final output budget exceeds the %llu-row chunk contract",
            NumericCast<unsigned long long>(STANDARD_VECTOR_SIZE));
    }
    if (hash_probe_spec.state_id != hash_build_spec.state_id ||
        group_spec.state_id != update_spec.group_state_id ||
        order_node.state_dependencies.size() != 2 ||
        order_node.state_dependencies[0] != update_spec.group_state_id ||
        order_node.state_dependencies[1] != update_spec.state_id) {
        throw InternalException(
            "native stage persistent state dependencies are inconsistent");
    }

    const auto &build_scan_runtime =
        RequireNativeStageScanRuntime(plan, build_scan_node.id);
    const auto &probe_scan_runtime =
        RequireNativeStageScanRuntime(plan, probe_scan_node.id);
    if (build_scan_runtime.output_slots != build_scan_spec.output_slots ||
        probe_scan_runtime.output_slots != probe_scan_spec.output_slots ||
        build_scan_spec.morsel_rows > NATIVE_STAGE_SCAN_MORSEL_ROWS ||
        probe_scan_spec.morsel_rows > NATIVE_STAGE_SCAN_MORSEL_ROWS ||
        build_scan_spec.string_bytes > NATIVE_STRING_MORSEL_BYTES ||
        probe_scan_spec.string_bytes > NATIVE_STRING_MORSEL_BYTES) {
        throw InternalException(
            "native stage scan runtime differs from its bounded graph spec");
    }
    const auto native_join_kind =
        NativeStageHashJoinKind(hash_build_spec.join_kind);
    const bool joined_row_output =
        hash_probe_spec.output_mode ==
        NativeHashProbeOutputMode::JOINED_ROWS;
    const bool matched_build_output =
        hash_probe_spec.output_mode ==
        NativeHashProbeOutputMode::MATCHED_BUILD_ROWS;
    const bool joined_shape =
        native_join_kind == TQEX_HASH_JOIN_KIND_INNER &&
        joined_row_output && hash_build_spec.probe_is_left &&
        hash_probe_spec.probe_payload_slots.size() == 1 &&
        hash_probe_spec.build_payload_slots.size() == 1 &&
        hash_probe_spec.output_slots.size() == 2 && post_evaluate_node;
    const bool matched_build_shape =
        native_join_kind == TQEX_HASH_JOIN_KIND_SEMI &&
        matched_build_output && !hash_build_spec.probe_is_left &&
        hash_probe_spec.probe_payload_slots.empty() &&
        hash_probe_spec.build_payload_slots.size() == 1 &&
        hash_probe_spec.output_slots.size() == 1 && !post_evaluate_node;
    if (hash_build_spec.key_slots.empty() ||
        hash_build_spec.key_slots.size() > 8 ||
        hash_build_spec.payload_slots.size() != 1 ||
        hash_probe_spec.key_slots.size() !=
            hash_build_spec.key_slots.size() ||
        hash_probe_spec.build_payload_slots !=
            hash_build_spec.payload_slots ||
        (!joined_shape && !matched_build_shape) ||
        RequireNativeStageSlotType(plan, hash_build_spec.payload_slots[0])
                .physical_type != NativeStagePhysicalType::STRING ||
        (joined_shape &&
         RequireNativeStageSlotType(plan,
                                    hash_probe_spec.probe_payload_slots[0])
                 .physical_type != NativeStagePhysicalType::STRING) ||
        RequireNativeStageSlotType(plan, hash_probe_spec.output_slots.back())
                .physical_type != NativeStagePhysicalType::STRING) {
        throw InternalException(
            "native bounded stage hash output shape is unsupported");
    }

    const auto live_payload_budget =
        NumericCast<int64_t>(graph.Budget().max_live_resident_bytes);
    const auto max_morsel_rows =
        NumericCast<int64_t>(graph.Budget().max_morsel_rows);
    const auto grouped_shape =
        NativeStageGroupedShape(plan, group_spec, update_spec);
    const auto grouped_state_payload_upper =
        NativeStageGroupedOwnedPayloadUpper(
            grouped_shape, NumericCast<int64_t>(group_spec.max_groups));
    const auto grouped_update_workspace_upper =
        NativeStageGroupedUpdateWorkspaceUpper(
            grouped_shape, max_morsel_rows,
            NumericCast<int64_t>(group_spec.max_groups));
    const auto prepared_literal_payload_upper =
        NativeStagePreparedLiteralPayloadUpper(plan);
    const auto hash_output_payload_cap = CheckedNativeStagePayloadAdd(
        CheckedNativeStagePayloadMultiply(
            NumericCast<int64_t>(graph.Budget().max_string_bytes),
            joined_shape ? 2 : 1),
        CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(
                max_morsel_rows, joined_shape ? 32 : 10),
            joined_shape ? 0 : 8));
    const auto evaluate_appended_upper = [&](const NativeStageNode *node,
                                             int64_t row_count) {
        return node ? NativeStageEvaluateAppendedPayloadBytes(
                          plan,
                          RequireNativeStageEvaluateRuntime(plan, node->id),
                          node->outputs, row_count)
                    : int64_t(0);
    };
    const auto evaluate_workspace_upper = [&](const NativeStageNode *node,
                                              int64_t row_count) {
        return node ? NativeStageEvaluateWorkspaceUpper(
                          RequireNativeStageEvaluateRuntime(plan, node->id),
                          row_count)
                    : int64_t(0);
    };
    const auto build_batch_upper = CheckedNativeStagePayloadAdd(
        CheckedNativeStagePayloadAdd(
            NativeStageScanPayloadUpper(
                plan, build_scan_spec.output_slots,
                NumericCast<int64_t>(build_scan_spec.morsel_rows),
                NumericCast<int64_t>(build_scan_spec.string_bytes)),
            evaluate_appended_upper(
                build_evaluate_node,
                NumericCast<int64_t>(build_scan_spec.morsel_rows))),
        evaluate_workspace_upper(
            build_evaluate_node,
            NumericCast<int64_t>(build_scan_spec.morsel_rows)));
    auto probe_phase_upper = NativeStageScanPayloadUpper(
        plan, probe_scan_spec.output_slots,
        NumericCast<int64_t>(probe_scan_spec.morsel_rows),
        NumericCast<int64_t>(probe_scan_spec.string_bytes));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper,
        evaluate_appended_upper(probe_evaluate_node, max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper,
        evaluate_workspace_upper(probe_evaluate_node, max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper, hash_output_payload_cap);
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper,
        evaluate_appended_upper(post_evaluate_node, max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper,
        evaluate_workspace_upper(post_evaluate_node, max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper, NativeStageAppendedPayloadBytes(
                               plan, group_node.outputs,
                               max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper, grouped_update_workspace_upper);
    auto build_non_hash_upper = CheckedNativeStagePayloadAdd(
        build_batch_upper, prepared_literal_payload_upper);
    if (build_non_hash_upper >= live_payload_budget) {
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(build_non_hash_upper, 1),
            live_payload_budget, "build admission");
    }
    const auto hash_payload_budget =
        live_payload_budget - build_non_hash_upper;

    vector<int32_t> join_key_scalar_types;
    join_key_scalar_types.reserve(hash_build_spec.key_slots.size());
    for (auto slot : hash_build_spec.key_slots) {
        join_key_scalar_types.push_back(
            NativeStageHashKeyScalar(RequireNativeStageSlotType(plan, slot)));
    }
    shared_ptr<NativePersistentHashJoinProgram> join_program;
    if (joined_shape) {
        join_program =
            plan.aggregate_backend->CreatePersistentHashJoinBounded(
                join_key_scalar_types, native_join_kind,
                hash_build_spec.probe_is_left, false,
                NumericCast<int64_t>(hash_build_spec.initial_capacity),
                NumericCast<int64_t>(hash_build_spec.max_build_rows),
                hash_payload_budget);
    } else {
        join_program = plan.aggregate_backend
                           ->CreatePersistentHashJoinBuildOutputBounded(
                               join_key_scalar_types, native_join_kind,
                               hash_build_spec.probe_is_left,
                               NumericCast<int64_t>(
                                   hash_build_spec.initial_capacity),
                               NumericCast<int64_t>(
                                   hash_build_spec.max_build_rows),
                               hash_payload_budget);
    }

    auto &build_scan = *build_scan_runtime.scan;
    auto build_runtime = CreateNativeScanRuntimeState(context, build_scan);
    NativeJoinMorsel build_morsel(
        build_scan, build_scan_runtime.output_sources,
        NumericCast<idx_t>(build_scan_spec.morsel_rows),
        NumericCast<idx_t>(build_scan_spec.string_bytes));
    uint64_t scanned_build_rows = 0;
    bool build_schema_initialized = false;
    const auto process_build_morsel = [&](NativeJoinMorsel &morsel) {
        if (morsel.Empty()) {
            return;
        }
        const auto batch_payload = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadAdd(
                morsel.ResidentPayloadBytes(),
                evaluate_appended_upper(
                    build_evaluate_node,
                    NumericCast<int64_t>(morsel.RowCount()))),
            evaluate_workspace_upper(
                build_evaluate_node,
                NumericCast<int64_t>(morsel.RowCount())));
        const auto current_hash_payload =
            plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                *join_program);
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(current_hash_payload,
                                             batch_payload),
                prepared_literal_payload_upper),
            live_payload_budget, "build batch");
        NativeBatchGuard build_batch(plan.aggregate_backend, morsel.RowCount());
        const auto scan_slots =
            morsel.PopulateBatch(build_batch.Get(), plan.aggregate_backend);
        NativeStageResidentSlots stage_slots(graph);
        AssignNativeStageScanSlots(build_scan_runtime, scan_slots, stage_slots);
        if (build_evaluate_node) {
            ExecuteNativeEvaluateStage(plan, *build_evaluate_node,
                                       build_batch.Get(), stage_slots);
        }
        plan.aggregate_backend->BuildUpdatePersistentHashJoin(
            *join_program, build_batch.Get(),
            stage_slots.RequireAll(hash_build_spec.key_slots,
                                   "hash build key"),
            stage_slots.RequireAll(hash_build_spec.payload_slots,
                                   "hash build payload"));
        const auto peak_hash_payload =
            plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                *join_program);
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(peak_hash_payload,
                                             batch_payload),
                prepared_literal_payload_upper),
            live_payload_budget, "build update");
        build_schema_initialized = true;
        morsel.Reset();
    };
    DataChunk build_chunk;
    build_chunk.Initialize(context.client, build_scan.output_types);
    while (true) {
        build_chunk.Reset();
        TableFunctionInput function_input(
            build_scan.bind_data.get(), build_runtime.local_state.get(),
            build_runtime.global_state.get());
        build_scan.function.function(context.client, function_input,
                                     build_chunk);
        if (build_chunk.size() == 0) {
            break;
        }
        const auto incoming = NumericCast<uint64_t>(build_chunk.size());
        if (scanned_build_rows >
            std::numeric_limits<uint64_t>::max() - incoming) {
            throw OutOfRangeException(
                "native stage build scan row counter overflow");
        }
        AppendNativeStageChunkBounded(build_morsel, build_chunk,
                                      process_build_morsel);
        scanned_build_rows += incoming;
    }
    process_build_morsel(build_morsel);
    if (!build_schema_initialized) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    plan.aggregate_backend->FinalizePersistentHashJoinBuild(*join_program);
    const auto build_rows =
        plan.aggregate_backend->PersistentHashJoinBuildRowCount(*join_program);
    const auto build_capacity =
        plan.aggregate_backend->PersistentHashJoinAllocatedBuildCapacity(
            *join_program);
    const auto index_runs =
        plan.aggregate_backend->PersistentHashJoinIndexRunCount(*join_program);
    if (build_rows < 0 ||
        NumericCast<uint64_t>(build_rows) > scanned_build_rows ||
        NumericCast<uint64_t>(build_rows) > hash_build_spec.max_build_rows ||
        build_capacity < build_rows ||
        NumericCast<uint64_t>(build_capacity) > hash_build_spec.max_build_rows ||
        (build_rows > 0 && index_runs <= 0)) {
        throw InternalException(
            "native stage persistent build counters violate the graph budget");
    }
    if (build_rows == 0) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }

    if (group_spec.key_slots.size() != 1 ||
        update_spec.aggregates.empty()) {
        throw InternalException(
            "native first-slice grouping requires one key and aggregates");
    }
    const auto hash_current_after_build =
        plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
            *join_program);
    auto group_non_internal_upper = CheckedNativeStagePayloadAdd(
        hash_current_after_build, probe_phase_upper);
    group_non_internal_upper = CheckedNativeStagePayloadAdd(
        group_non_internal_upper, grouped_state_payload_upper);
    group_non_internal_upper = CheckedNativeStagePayloadAdd(
        group_non_internal_upper, prepared_literal_payload_upper);
    if (group_non_internal_upper >= live_payload_budget) {
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(group_non_internal_upper, 1),
            live_payload_budget, "bounded group-key admission");
    }
    const auto group_internal_cap =
        live_payload_budget - group_non_internal_upper;
    const auto &stage_group_type =
        RequireNativeStageSlotType(plan, group_spec.key_slots[0]);
    if (NativeStageGroupKeyScalar(stage_group_type) !=
        TQEX_GROUP_KEY_SCALAR_STRING) {
        throw InternalException(
            "native bounded stage group key must be VARCHAR");
    }
    auto group_program = plan.aggregate_backend->CreateGroupKeyBounded(
        TQEX_GROUP_KEY_SCALAR_STRING,
        NumericCast<int64_t>(group_spec.max_groups),
        NumericCast<int64_t>(graph.Budget().max_string_bytes),
        group_internal_cap);
    vector<tqex_grouped_aggregate_spec> aggregate_specs;
    aggregate_specs.reserve(update_spec.aggregates.size());
    for (auto &aggregate : update_spec.aggregates) {
        tqex_grouped_aggregate_spec spec {};
        spec.kind = NativeStageGroupedKind(aggregate.kind);
        if (aggregate.kind == NativeStageAggregateKind::COUNT_STAR) {
            spec.scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
            spec.input_index = -1;
        } else {
            spec.scalar_type = NativeStageGroupedScalar(
                RequireNativeStageSlotType(plan, aggregate.input_slot));
            spec.input_index = NumericCast<int32_t>(aggregate.input_slot);
        }
        aggregate_specs.push_back(spec);
    }
    auto grouped_program = plan.aggregate_backend->CreateGroupedBounded(
        aggregate_specs,
        std::min<int64_t>(1024, NumericCast<int64_t>(group_spec.max_groups)),
        NumericCast<int64_t>(group_spec.max_groups),
        TQEX_GROUPED_AGGREGATE_SCALAR_INT64);

    const auto reserve_and_update_grouped = [&](
        tqex_batch_state *batch, NativeStageResidentSlots &resident_slots,
        int32_t group_id_slot, int64_t active_groups, int64_t row_count,
        int64_t live_with_grouped_state, int64_t group_key_peak_delta) {
        if (live_with_grouped_state < grouped_state_payload_upper) {
            throw InternalException(
                "native stage grouped live ledger is below its owned-state reservation");
        }
        auto live_without_grouped_state =
            live_with_grouped_state - grouped_state_payload_upper;
        live_without_grouped_state = CheckedNativeStagePayloadAdd(
            live_without_grouped_state, group_key_peak_delta);

        const auto old_capacity =
            plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                *grouped_program);
        const auto next_capacity = NativeStageNextGroupedCapacity(
            old_capacity, active_groups,
            NumericCast<int64_t>(group_spec.max_groups));
        const auto reserve_payload = NativeStageGroupedReservePayloadUpper(
            grouped_shape, old_capacity, next_capacity);
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(live_without_grouped_state,
                                         reserve_payload),
            live_payload_budget, "grouped reserve overlap");
        plan.aggregate_backend->ReserveGroupedAggregate(
            *grouped_program, active_groups);
        const auto actual_capacity =
            plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                *grouped_program);
        if (actual_capacity != next_capacity) {
            throw InternalException(
                "native stage grouped reserve capacity differs from its preflight");
        }

        auto update_payload = NativeStageGroupedOwnedPayloadUpper(
            grouped_shape, actual_capacity);
        update_payload = CheckedNativeStagePayloadAdd(
            update_payload, NativeStageGroupedUpdateWorkspaceUpper(
                                grouped_shape, row_count, actual_capacity));
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(live_without_grouped_state,
                                         update_payload),
            live_payload_budget, "grouped update workspace");

        vector<tqex_grouped_aggregate_batch_input> grouped_inputs;
        unordered_set<int32_t> incompatible_inputs;
        for (auto &aggregate : update_spec.aggregates) {
            const auto input_index =
                aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                    ? -1
                    : NumericCast<int32_t>(aggregate.input_slot);
            RecordGroupedUpdateInput(
                grouped_inputs, incompatible_inputs, input_index,
                input_index < 0
                    ? -1
                    : resident_slots.Require(aggregate.input_slot,
                                             "grouped aggregate input"),
                NativeStageGroupedKind(aggregate.kind));
        }
        ApplyGroupedUpdateInputs(
            *plan.aggregate_backend, *grouped_program, batch, group_id_slot,
            grouped_inputs, incompatible_inputs,
            plan.grouped_update_many_policy);
    };

    uint64_t scanned_probe_rows = 0;
    uint64_t joined_output_rows = 0;
    const auto process_probe_morsel = [&](NativeJoinMorsel &morsel) {
        if (morsel.Empty()) {
            return;
        }
        auto probe_batch_payload = CheckedNativeStagePayloadAdd(
            morsel.ResidentPayloadBytes(),
            evaluate_appended_upper(
                probe_evaluate_node,
                NumericCast<int64_t>(morsel.RowCount())));
        const auto probe_evaluate_workspace = evaluate_workspace_upper(
            probe_evaluate_node,
            NumericCast<int64_t>(morsel.RowCount()));
        const auto group_current_before_probe =
            plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                *group_program);
        auto live_before_probe = CheckedNativeStagePayloadAdd(
            plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                *join_program),
            group_current_before_probe);
        live_before_probe = CheckedNativeStagePayloadAdd(
            live_before_probe, grouped_state_payload_upper);
        live_before_probe = CheckedNativeStagePayloadAdd(
            live_before_probe, probe_batch_payload);
        live_before_probe = CheckedNativeStagePayloadAdd(
            live_before_probe, probe_evaluate_workspace);
        live_before_probe = CheckedNativeStagePayloadAdd(
            live_before_probe, prepared_literal_payload_upper);
        RequireNativeStageLivePayload(live_before_probe,
                                      live_payload_budget,
                                      "probe batch");
        NativeBatchGuard probe_batch(plan.aggregate_backend, morsel.RowCount());
        const auto scan_slots =
            morsel.PopulateBatch(probe_batch.Get(), plan.aggregate_backend);
        NativeStageResidentSlots probe_slots(graph);
        AssignNativeStageScanSlots(probe_scan_runtime, scan_slots,
                                   probe_slots);
        if (probe_evaluate_node) {
            ExecuteNativeEvaluateStage(plan, *probe_evaluate_node,
                                       probe_batch.Get(), probe_slots);
        }
        const auto post_evaluate_payload_upper = CheckedNativeStagePayloadAdd(
            evaluate_appended_upper(post_evaluate_node, max_morsel_rows),
            evaluate_workspace_upper(post_evaluate_node, max_morsel_rows));
        const auto group_id_payload_upper =
            NativeStageAppendedPayloadBytes(
                plan, group_node.outputs, max_morsel_rows);
        auto probe_reserved = CheckedNativeStagePayloadAdd(
            group_current_before_probe, grouped_state_payload_upper);
        probe_reserved = CheckedNativeStagePayloadAdd(
            probe_reserved, post_evaluate_payload_upper);
        probe_reserved = CheckedNativeStagePayloadAdd(
            probe_reserved, group_id_payload_upper);
        probe_reserved = CheckedNativeStagePayloadAdd(
            probe_reserved, prepared_literal_payload_upper);
        if (probe_reserved >= live_payload_budget) {
            RequireNativeStageLivePayload(
                CheckedNativeStagePayloadAdd(probe_reserved, 1),
                live_payload_budget, "hash probe admission");
        }
        const auto probe_live_budget =
            live_payload_budget - probe_reserved;
        if (matched_build_shape) {
            plan.aggregate_backend->AccumulatePersistentHashJoinBuildMatches(
                *join_program, probe_batch.Get(),
                probe_slots.RequireAll(hash_probe_spec.key_slots,
                                       "hash probe key"),
                max_morsel_rows, probe_live_budget);
            auto peak_live = CheckedNativeStagePayloadAdd(
                plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                    *join_program),
                group_current_before_probe);
            peak_live = CheckedNativeStagePayloadAdd(
                peak_live, grouped_state_payload_upper);
            peak_live = CheckedNativeStagePayloadAdd(
                peak_live, prepared_literal_payload_upper);
            RequireNativeStageLivePayload(
                peak_live, live_payload_budget,
                "build-output hash probe accumulation");
            morsel.Reset();
            return;
        }
        auto probe_result = plan.aggregate_backend
                                ->ProbePersistentHashJoinBatchProjectBounded(
                *join_program, probe_batch.Get(),
                probe_slots.RequireAll(hash_probe_spec.key_slots,
                                       "hash probe key"),
                probe_slots.RequireAll(hash_probe_spec.probe_payload_slots,
                                       "hash probe payload"),
                max_morsel_rows, hash_output_payload_cap,
                probe_live_budget);
        NativeBatchOwnership joined_batch;
        joined_batch.backend = plan.aggregate_backend;
        joined_batch.batch = probe_result.batch;
        if (!joined_batch.batch || probe_result.counters.output_count < 0 ||
            NumericCast<uint64_t>(probe_result.counters.output_count) >
                graph.Budget().max_morsel_rows) {
            throw InternalException(
                "native stage hash probe result violates the morsel budget");
        }
        const auto output_rows =
            NumericCast<uint64_t>(probe_result.counters.output_count);
        if (joined_output_rows >
            std::numeric_limits<uint64_t>::max() - output_rows) {
            throw OutOfRangeException(
                "native stage joined row counter overflow");
        }
        joined_output_rows += output_rows;
        if (output_rows == 0) {
            morsel.Reset();
            return;
        }
        auto post_probe_live = CheckedNativeStagePayloadAdd(
            plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                *join_program),
            group_current_before_probe);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live, grouped_state_payload_upper);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live, probe_batch_payload);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live, prepared_literal_payload_upper);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live, hash_output_payload_cap);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live,
            evaluate_appended_upper(
                post_evaluate_node, NumericCast<int64_t>(output_rows)));
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live,
            evaluate_workspace_upper(
                post_evaluate_node, NumericCast<int64_t>(output_rows)));
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live,
            NativeStageAppendedPayloadBytes(
                plan, group_node.outputs,
                NumericCast<int64_t>(output_rows)));
        RequireNativeStageLivePayload(post_probe_live,
                                      live_payload_budget,
                                      "probe evaluate/group update");
        NativeStageResidentSlots joined_slots(graph);
        for (idx_t index = 0; index < hash_probe_spec.output_slots.size();
             ++index) {
            joined_slots.Assign(hash_probe_spec.output_slots[index],
                                NumericCast<int32_t>(index),
                                "hash probe output");
        }
        ExecuteNativeEvaluateStage(plan, *post_evaluate_node,
                                   joined_batch.batch, joined_slots);
        const auto group_id_slot = plan.aggregate_backend->EncodeGroupKeyBatch(
            *group_program, joined_batch.batch,
            joined_slots.Require(group_spec.key_slots[0], "group key"));
        const auto group_peak_after_encode =
            plan.aggregate_backend->GroupKeyPeakPayloadBytes(*group_program);
        if (group_peak_after_encode < group_current_before_probe) {
            throw InternalException(
                "native bounded group-key peak is below current payload");
        }
        const auto group_peak_delta =
            group_peak_after_encode - group_current_before_probe;
        joined_slots.Assign(group_spec.group_id_slot, group_id_slot,
                            "group id");
        const auto active_groups =
            plan.aggregate_backend->ActiveGroupCount(*group_program);
        if (active_groups < 0 ||
            NumericCast<uint64_t>(active_groups) > group_spec.max_groups) {
            throw InternalException(
                "native stage active group count exceeds its bound");
        }
        reserve_and_update_grouped(
            joined_batch.batch, joined_slots, group_id_slot, active_groups,
            NumericCast<int64_t>(output_rows), post_probe_live,
            group_peak_delta);
        morsel.Reset();
    };

    auto &probe_scan = *probe_scan_runtime.scan;
    auto probe_runtime = CreateNativeScanRuntimeState(context, probe_scan);
    NativeJoinMorsel probe_morsel(
        probe_scan, probe_scan_runtime.output_sources,
        NumericCast<idx_t>(probe_scan_spec.morsel_rows),
        NumericCast<idx_t>(probe_scan_spec.string_bytes));
    DataChunk probe_chunk;
    probe_chunk.Initialize(context.client, probe_scan.output_types);
    while (true) {
        probe_chunk.Reset();
        TableFunctionInput function_input(
            probe_scan.bind_data.get(), probe_runtime.local_state.get(),
            probe_runtime.global_state.get());
        probe_scan.function.function(context.client, function_input,
                                     probe_chunk);
        if (probe_chunk.size() == 0) {
            break;
        }
        const auto incoming = NumericCast<uint64_t>(probe_chunk.size());
        if (scanned_probe_rows >
            std::numeric_limits<uint64_t>::max() - incoming) {
            throw OutOfRangeException(
                "native stage probe row counter overflow");
        }
        AppendNativeStageChunkBounded(probe_morsel, probe_chunk,
                                      process_probe_morsel);
        scanned_probe_rows += incoming;
    }
    process_probe_morsel(probe_morsel);

    if (matched_build_shape) {
        const auto match_result =
            plan.aggregate_backend->FinalizePersistentHashJoinBuildMatches(
                *join_program);
        if (match_result.output_count < 0 ||
            NumericCast<uint64_t>(match_result.output_count) >
                hash_build_spec.max_build_rows) {
            throw InternalException(
                "native stage matched-build total violates the build bound");
        }
        auto match_finalize_live = CheckedNativeStagePayloadAdd(
            plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                *join_program),
            plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                *group_program));
        match_finalize_live = CheckedNativeStagePayloadAdd(
            match_finalize_live, grouped_state_payload_upper);
        match_finalize_live = CheckedNativeStagePayloadAdd(
            match_finalize_live, prepared_literal_payload_upper);
        RequireNativeStageLivePayload(
            match_finalize_live, live_payload_budget,
            "matched-build finalize");
        if (match_result.output_count == 0) {
            chunk.SetCardinality(0);
            return SourceResultType::FINISHED;
        }

        int64_t window_offset = 0;
        while (window_offset < match_result.output_count) {
            const auto group_current_before_window =
                plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                    *group_program);
            auto external_live = CheckedNativeStagePayloadAdd(
                group_current_before_window, grouped_state_payload_upper);
            external_live = CheckedNativeStagePayloadAdd(
                external_live, prepared_literal_payload_upper);
            if (external_live >= live_payload_budget) {
                RequireNativeStageLivePayload(
                    CheckedNativeStagePayloadAdd(external_live, 1),
                    live_payload_budget, "matched-build window admission");
            }
            auto window = plan.aggregate_backend
                              ->ProjectPersistentHashJoinMatchedBuildWindow(
                                  *join_program, window_offset,
                                  max_morsel_rows, hash_output_payload_cap,
                                  live_payload_budget - external_live);
            NativeBatchOwnership matched_batch;
            matched_batch.backend = plan.aggregate_backend;
            matched_batch.batch = window.batch;
            if (!matched_batch.batch ||
                window.matched_build_total != match_result.output_count ||
                window.window_row_count <= 0 ||
                window.next_window_offset <= window_offset ||
                window.next_window_offset > window.matched_build_total) {
                throw InternalException(
                    "native stage matched-build window made invalid progress");
            }
            auto window_peak_live = CheckedNativeStagePayloadAdd(
                plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                    *join_program),
                external_live);
            RequireNativeStageLivePayload(
                window_peak_live, live_payload_budget,
                "matched-build window peak");

            auto post_window_live = CheckedNativeStagePayloadAdd(
                plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                    *join_program),
                external_live);
            post_window_live = CheckedNativeStagePayloadAdd(
                post_window_live, hash_output_payload_cap);
            post_window_live = CheckedNativeStagePayloadAdd(
                post_window_live,
                NativeStageAppendedPayloadBytes(
                    plan, group_node.outputs, window.window_row_count));
            RequireNativeStageLivePayload(
                post_window_live, live_payload_budget,
                "matched-build group update");

            NativeStageResidentSlots matched_slots(graph);
            for (idx_t index = 0;
                 index < hash_probe_spec.output_slots.size(); ++index) {
                matched_slots.Assign(hash_probe_spec.output_slots[index],
                                     NumericCast<int32_t>(index),
                                     "matched-build output");
            }
            const auto group_id_slot =
                plan.aggregate_backend->EncodeGroupKeyBatch(
                    *group_program, matched_batch.batch,
                    matched_slots.Require(group_spec.key_slots[0],
                                          "group key"));
            const auto group_peak_after_encode =
                plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                    *group_program);
            if (group_peak_after_encode < group_current_before_window) {
                throw InternalException(
                    "native bounded group-key peak is below current payload");
            }
            const auto group_peak_delta =
                group_peak_after_encode - group_current_before_window;
            matched_slots.Assign(group_spec.group_id_slot, group_id_slot,
                                 "group id");
            const auto active_groups =
                plan.aggregate_backend->ActiveGroupCount(*group_program);
            if (active_groups < 0 ||
                NumericCast<uint64_t>(active_groups) >
                    group_spec.max_groups) {
                throw InternalException(
                    "native stage active group count exceeds its bound");
            }
            reserve_and_update_grouped(
                matched_batch.batch, matched_slots, group_id_slot,
                active_groups, window.window_row_count, post_window_live,
                group_peak_delta);
            window_offset = window.next_window_offset;
        }
    }

    const auto active_group_count =
        plan.aggregate_backend->ActiveGroupCount(*group_program);
    if (active_group_count < 0 ||
        NumericCast<uint64_t>(active_group_count) > group_spec.max_groups) {
        throw InternalException(
            "native stage finalized group count violates its bound");
    }
    if (active_group_count == 0) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    if (order_spec.keys.size() != 1 ||
        order_spec.keys[0].slot != group_spec.key_slots[0]) {
        throw InternalException(
            "native first-slice final order must use the group key");
    }
    const auto order_limit =
        order_spec.limit < 0 ? active_group_count : order_spec.limit;
    auto final_live = CheckedNativeStagePayloadAdd(
        plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
            *join_program),
        plan.aggregate_backend->GroupKeyCurrentPayloadBytes(*group_program));
    final_live = CheckedNativeStagePayloadAdd(
        final_live, grouped_state_payload_upper);
    final_live = CheckedNativeStagePayloadAdd(
        final_live, prepared_literal_payload_upper);
    RequireNativeStageLivePayload(final_live, live_payload_budget,
                                  "final order");
    auto selected_group_ids = plan.aggregate_backend->SelectGroupKeyTopN(
        *group_program, order_spec.keys[0].descending,
        order_spec.keys[0].nulls_first, order_limit,
        NumericCast<int64_t>(order_spec.offset));
    auto final_peak_live = CheckedNativeStagePayloadAdd(
        plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
            *join_program),
        plan.aggregate_backend->GroupKeyPeakPayloadBytes(*group_program));
    final_peak_live = CheckedNativeStagePayloadAdd(
        final_peak_live, grouped_state_payload_upper);
    final_peak_live = CheckedNativeStagePayloadAdd(
        final_peak_live, prepared_literal_payload_upper);
    RequireNativeStageLivePayload(final_peak_live, live_payload_budget,
                                  "final order peak");
    if (selected_group_ids.size() > graph.Budget().max_final_rows ||
        selected_group_ids.size() > STANDARD_VECTOR_SIZE) {
        throw InternalException(
            "native stage selected output exceeds its first-slice chunk bound");
    }
    auto aggregate_results = plan.aggregate_backend->FinalizeGroupedSelected(
        *grouped_program, selected_group_ids);
    const auto aggregate_count = update_spec.aggregates.size();
    const auto selected_count = selected_group_ids.size();
    if (aggregate_results.size() != aggregate_count * selected_count) {
        throw InternalException(
            "native stage selected aggregate result arity differs");
    }
    for (idx_t aggregate = 0; aggregate < aggregate_count; ++aggregate) {
        for (idx_t row = 0; row < selected_count; ++row) {
            const auto &result =
                aggregate_results[aggregate * selected_count + row];
            if (result.spec_index != NumericCast<int32_t>(aggregate) ||
                result.group_index != selected_group_ids[row]) {
                throw InternalException(
                    "native stage selected aggregate identity differs");
            }
        }
    }

    const auto &group_type =
        RequireNativeStageSlotType(plan, group_spec.key_slots[0]);
    NativeDenseStringKeys selected_string_keys;
    vector<int64_t> selected_numeric_keys;
    const auto null_group_id =
        plan.aggregate_backend->NullGroupId(*group_program);
    if (group_type.physical_type == NativeStagePhysicalType::STRING) {
        NativeSelectedVarcharByteBudget varchar_budget(
            NumericCast<int64_t>(graph.Budget().max_string_bytes));
        selected_string_keys = ExportSelectedDenseStringKeys(
            *plan.aggregate_backend, *group_program, selected_group_ids,
            NumericCast<idx_t>(active_group_count), null_group_id,
            varchar_budget);
    } else {
        selected_numeric_keys = ExportSelectedDenseNumericKeys(
            *plan.aggregate_backend, *group_program, selected_group_ids,
            NumericCast<idx_t>(active_group_count));
    }

    if (project_spec.input_slots.size() != chunk.ColumnCount() ||
        project_spec.output_slots.size() != chunk.ColumnCount() ||
        plan.types.size() != chunk.ColumnCount()) {
        throw InternalException(
            "native stage final projection arity differs from output");
    }
    chunk.SetCardinality(selected_count);
    for (idx_t output = 0; output < project_spec.input_slots.size(); ++output) {
        const auto input_slot = project_spec.input_slots[output];
        optional_idx aggregate_index;
        for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
            if (update_spec.aggregates[index].output_slot == input_slot) {
                aggregate_index = index;
                break;
            }
        }
        for (idx_t row = 0; row < selected_count; ++row) {
            if (input_slot == group_spec.key_slots[0]) {
                if (group_type.physical_type ==
                    NativeStagePhysicalType::STRING) {
                    chunk.SetValue(
                        output, row,
                        selected_group_ids[row] == null_group_id
                            ? Value(plan.types[output])
                            : GroupedStringKeyValue(selected_string_keys, row,
                                                    selected_count));
                } else {
                    chunk.SetValue(output, row,
                                   GroupedKeyValue(plan.types[output],
                                                   selected_numeric_keys[row]));
                }
            } else if (aggregate_index.IsValid()) {
                chunk.SetValue(
                    output, row,
                    NativeStageGroupedResultValue(
                        plan.types[output],
                        aggregate_results[aggregate_index.GetIndex() *
                                              selected_count +
                                          row]));
            } else {
                throw InternalException(
                    "native stage final projection input is not a key or aggregate");
            }
        }
    }
    return SourceResultType::FINISHED;
}

bool NativeStageNeedsChainedExecutor(const NativeStageGraph &graph,
                                     bool prefer_resident_replay = false) {
    for (const auto &build : graph.HashBuilds()) {
        if (build.join_kind == NativeStageJoinKind::LEFT ||
            build.join_kind == NativeStageJoinKind::ANTI) {
            return true;
        }
    }
    if (prefer_resident_replay) {
        // The single-hash fast path scans its build and probe inputs on every
        // replay. Prefer the chained executor when a resident stage cache is
        // available so an inner-join graph can replay its cached input.
        for (const auto &build : graph.HashBuilds()) {
            if (build.join_kind == NativeStageJoinKind::INNER) {
                return true;
            }
        }
    }
    if (graph.HashBuilds().size() != 1 || graph.GroupEncodes().size() != 1 ||
        graph.FinalOrders().size() != 1) {
        return true;
    }
    if (graph.GroupEncodes()[0].key_slots.size() != 1) {
        return true;
    }
    const auto group_key = graph.GroupEncodes()[0].key_slots[0];
    const auto &order = graph.FinalOrders()[0];
    return order.keys.size() != 1 || order.keys[0].slot != group_key;
}

class NativeStageChainedExecutor {
public:
    NativeStageChainedExecutor(ExecutionContext &context_p, DataChunk &chunk_p,
                               const NativePlan &plan_p,
                               vector<vector<Value>> *materialized_output_p = nullptr,
                               TqexExecutionSourceState *source_state_p = nullptr)
        : context(context_p), chunk(chunk_p), plan(plan_p),
          graph(*plan_p.stage_graph),
          materialized_output(materialized_output_p),
          source_state(source_state_p),
          live_budget(NumericCast<int64_t>(
              plan_p.stage_graph->Budget().max_live_resident_bytes)),
          prepared_literals(NativeStagePreparedLiteralPayloadUpper(plan_p)),
          max_morsel_rows(NumericCast<int64_t>(
              plan_p.stage_graph->Budget().max_morsel_rows)) {
        for (const auto &node : graph.Nodes()) {
            if (node.kind == NativeStageKind::HASH_BUILD) {
                const auto &spec = graph.HashBuilds()[node.spec_index];
                HashRuntime runtime;
                runtime.node = &node;
                runtime.spec = &spec;
                if (!hashes.emplace(spec.state_id, std::move(runtime)).second) {
                    throw InternalException(
                        "native chained stage hash state is duplicated");
                }
            }
            if (node.kind == NativeStageKind::GLOBAL_AGGREGATE) {
                const auto &spec = graph.GlobalAggregates()[node.spec_index];
                if (spec.state_id == NATIVE_STAGE_INVALID_ID) {
                    continue;
                }
                GlobalRuntime runtime;
                runtime.node = &node;
                runtime.spec = &spec;
                runtime.value.scalar_type = TQEX_BATCH_SCALAR_FLOAT64;
                runtime.value.is_null = 1;
                if (!globals.emplace(spec.state_id, std::move(runtime)).second) {
                    throw InternalException(
                        "native chained stage global state is duplicated");
                }
            }
        }
    }

    SourceResultType Execute() {
        if (Node(graph.Sink()).kind == NativeStageKind::ROW_TOP_N) {
            return ExecuteRowTopN(Node(graph.Sink()));
        }
        if (!graph.GlobalAggregates().empty() &&
            Node(graph.Sink()).kind == NativeStageKind::GLOBAL_AGGREGATE) {
            return ExecuteGlobalAggregate();
        }
        const auto &project_node =
            RequireSingleNativeStageKind(plan, NativeStageKind::FINAL_PROJECT);
        const auto &order_node = RequireNativeStageDataDependency(
            plan, project_node, NativeStageKind::FINAL_ORDER);
        const auto &update_node = RequireNativeStageDataDependency(
            plan, order_node, NativeStageKind::GROUP_UPDATE);
        const auto &update_spec = graph.GroupUpdates()[update_node.spec_index];
        const NativeStageNode *group_node = nullptr;
        for (const auto &candidate : graph.Nodes()) {
            if (candidate.kind == NativeStageKind::GROUP_ENCODE &&
                graph.GroupEncodes()[candidate.spec_index].state_id ==
                    update_spec.group_state_id) {
                if (group_node) {
                    throw InternalException(
                        "native grouped update state has multiple encoders");
                }
                group_node = &candidate;
            }
        }
        if (!group_node) {
            throw InternalException(
                "native grouped update state has no encoder");
        }
        const auto &group_input =
            RequireNativeStageDataDependency(plan, *group_node);
        const auto &update_input =
            RequireNativeStageDataDependency(plan, update_node);
        const auto &group_spec =
            graph.GroupEncodes()[group_node->spec_index];
        const auto &order_spec = graph.FinalOrders()[order_node.spec_index];
        const auto &project_spec = graph.FinalProjects()[project_node.spec_index];
        const bool propagated_group_id = update_input.id != group_node->id;

        if (!materialized_output &&
            graph.Budget().max_final_rows > STANDARD_VECTOR_SIZE) {
            throw InvalidInputException(
                "native chained stage final output exceeds one DuckDB vector");
        }
        if (!propagated_group_id &&
            group_input.kind == NativeStageKind::GROUP_UPDATE) {
            return ExecuteNestedGroups(
                group_input, *group_node, group_spec, update_node, update_spec,
                order_spec, project_spec);
        }
        bool output_groups_initialized = false;
        tqex_aggregate_state *global_sum = nullptr;
        const NativeGlobalAggregateStageSpec *global_sum_spec = nullptr;
        tqex_aggregate_spec native_global_sum {};
        if (order_spec.having_global_state_id != NATIVE_STAGE_INVALID_ID) {
            for (const auto &candidate : graph.GlobalAggregates()) {
                if (candidate.state_id == order_spec.having_global_state_id) {
                    global_sum_spec = &candidate;
                    break;
                }
            }
            if (!global_sum_spec ||
                global_sum_spec->kind != NativeStageAggregateKind::SUM) {
                throw InternalException(
                    "native dynamic SUM HAVING global state is unavailable");
            }
            native_global_sum.kind = TQEX_AGGREGATE_KIND_SUM;
            native_global_sum.scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
            native_global_sum.input_index = NumericCast<int32_t>(
                global_sum_spec->input_slot);
            global_sum = plan.aggregate_backend->Create({native_global_sum});
        }
        hugeint_t having_threshold;
        const hugeint_t *having_threshold_ptr = nullptr;
        try {
            const auto &stream_input =
                propagated_group_id ? update_input : group_input;
            StreamNode(stream_input, [&](tqex_batch_state *batch,
                                        NativeStageResidentSlots &slots,
                                        int64_t row_count, int64_t,
                                        int64_t live_batches) {
                if (!output_groups_initialized) {
                    if (propagated_group_id) {
                        if ((!single_group && !composite_group) ||
                            !grouped_program) {
                            throw InternalException(
                                "native propagated group id arrived before its encoder state");
                        }
                    } else {
                        InitializeGroups(group_spec, update_spec,
                                         group_input);
                    }
                    output_groups_initialized = true;
                }
                UpdateGroups(group_spec, update_spec, batch, slots, row_count,
                             live_batches, !propagated_group_id, true);
                if (global_sum) {
                    plan.aggregate_backend->UpdateFromBatch(
                        global_sum, native_global_sum.input_index, batch,
                        slots.Require(global_sum_spec->input_slot,
                                      "dynamic HAVING global SUM input"));
                }
            });
            if (global_sum) {
                const auto results = plan.aggregate_backend->Finalize(global_sum, 1);
                plan.aggregate_backend->Destroy(global_sum);
                global_sum = nullptr;
                if (results.size() != 1 || results[0].is_null ||
                    results[0].value_kind != TQEX_AGGREGATE_VALUE_KIND_INT128) {
                    throw InternalException(
                        "native dynamic HAVING global SUM result is invalid");
                }
                const auto total = hugeint_t(results[0].int128_upper,
                                             results[0].int128_lower);
                hugeint_t scaled;
                if (!Hugeint::TryMultiply(
                        total, Hugeint::Convert(order_spec.having_numerator),
                        scaled)) {
                    throw OutOfRangeException(
                        "native dynamic HAVING rational numerator overflow");
                }
                hugeint_t remainder;
                having_threshold = Hugeint::DivMod(
                    scaled, Hugeint::Convert(order_spec.having_denominator),
                    remainder);
                if (scaled.upper < 0 && remainder != 0) {
                    if (having_threshold.lower == 0) {
                        having_threshold.lower =
                            std::numeric_limits<uint64_t>::max();
                        having_threshold.upper--;
                    } else {
                        having_threshold.lower--;
                    }
                }
                having_threshold_ptr = &having_threshold;
            }
        } catch (...) {
            if (global_sum) {
                plan.aggregate_backend->Destroy(global_sum);
            }
            throw;
        }
        ReleaseInputHashStates(
            propagated_group_id ? update_input.id : group_input.id);
        if (empty_result || !output_groups_initialized || ActiveGroups() == 0) {
            chunk.SetCardinality(0);
            return SourceResultType::FINISHED;
        }
        FinalizeOutput(group_spec, update_spec, order_spec, project_spec,
                       having_threshold_ptr);
        return SourceResultType::FINISHED;
    }

private:
    SourceResultType ExecuteRowTopN(const NativeStageNode &node) {
        const auto &spec = graph.RowTopNs()[node.spec_index];
        const auto &input = RequireNativeStageDataDependency(plan, node);
        uint64_t selected_input_rows = 0;
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t, int64_t, int64_t live_batches) {
            if (spec.constant_output_slot != NATIVE_STAGE_INVALID_ID ||
                spec.require_full_window) {
                const auto selected =
                    plan.aggregate_backend->ExportBatchSelection(batch);
                selected_input_rows +=
                    NumericCast<uint64_t>(selected.size());
                if (selected_input_rows >
                    NumericCast<uint64_t>(spec.limit)) {
                    throw InvalidInputException(
                        "native ROW_TOP_N full result exceeds the bounded output row cap");
                }
            }
            if (!row_topn_program) {
                vector<tqex_sort_batch_key_spec> keys;
                for (const auto &key : spec.keys) {
                    const auto &type = RequireNativeStageSlotType(plan, key.slot);
                    const auto scalar = type.physical_type == NativeStagePhysicalType::STRING
                                            ? TQEX_SORT_SCALAR_STRING
                                            : TQEX_SORT_SCALAR_INT64;
                    keys.push_back({slots.Require(key.slot, "row Top-N key"), scalar,
                                    key.descending ? 1 : 0,
                                    key.nulls_first ? 1 : 0});
                }
                vector<tqex_row_topn_column_spec> payloads;
                for (auto payload : spec.payload_slots) {
                    const auto &type = RequireNativeStageSlotType(plan, payload);
                    payloads.push_back({slots.Require(payload, "row Top-N payload"),
                                        type.physical_type == NativeStagePhysicalType::STRING
                                            ? TQEX_SORT_SCALAR_STRING
                                            : TQEX_SORT_SCALAR_INT64});
                }
                auto external = CheckedNativeStagePayloadAdd(
                    CheckedNativeStagePayloadAdd(HashPayload(), GroupPayload()),
                    CheckedNativeStagePayloadAdd(GroupedPayload(),
                                                 prepared_literals));
                external = CheckedNativeStagePayloadAdd(external, live_batches);
                if (external >= live_budget) {
                    RequireLive(live_batches, 1,
                                "row Top-N state admission");
                }
                const auto row_topn_budget = std::min<int64_t>(
                    NumericCast<int64_t>(spec.max_live_payload_bytes),
                    live_budget - external);
                row_topn_program = plan.aggregate_backend->CreateRowTopN(
                    keys, payloads, spec.limit, NumericCast<int64_t>(spec.offset),
                    NumericCast<int64_t>(spec.max_input_rows),
                    row_topn_budget);
            }
            plan.aggregate_backend->UpdateRowTopN(*row_topn_program, batch);
        });
        ReleaseInputHashStates(input.id);
        if (!row_topn_program) {
            chunk.SetCardinality(0);
            return SourceResultType::FINISHED;
        }
        int64_t row_count = 0;
        auto outputs = plan.aggregate_backend->FinalizeRowTopN(
            *row_topn_program, row_count);
        const bool has_constant_output =
            spec.constant_output_slot != NATIVE_STAGE_INVALID_ID;
        if (row_count < 0 || row_count > STANDARD_VECTOR_SIZE ||
            outputs.size() != spec.payload_slots.size() ||
            chunk.ColumnCount() !=
                outputs.size() + (has_constant_output ? 1 : 0) ||
            plan.types.size() != chunk.ColumnCount()) {
            throw InternalException("native ROW_TOP_N final output is inconsistent");
        }
        chunk.SetCardinality(NumericCast<idx_t>(row_count));
        for (idx_t column = 0; column < outputs.size(); ++column) {
            const auto &output = outputs[column];
            for (idx_t row = 0; row < NumericCast<idx_t>(row_count); ++row) {
                if (!output.validity[row]) {
                    chunk.SetValue(column, row, Value(plan.types[column]));
                } else if (output.scalar_type == TQEX_SORT_SCALAR_STRING) {
                    const auto start = output.offsets[row];
                    const auto end = output.offsets[row + 1];
                    chunk.SetValue(column, row,
                                   Value(string(reinterpret_cast<const char *>(output.bytes.data() + start),
                                                NumericCast<idx_t>(end - start))));
                } else if (plan.types[column].id() == LogicalTypeId::DECIMAL) {
                    chunk.SetValue(column, row,
                                   Value::DECIMAL(output.numeric_values[row],
                                                  DecimalType::GetWidth(plan.types[column]),
                                                  DecimalType::GetScale(plan.types[column])));
                } else {
                    chunk.SetValue(column, row,
                                   Value::BIGINT(output.numeric_values[row]).DefaultCastAs(plan.types[column]));
                }
            }
        }
        if (has_constant_output) {
            auto lookup = lookup_states.find(
                spec.constant_aggregate_state_id);
            if (lookup == lookup_states.end() ||
                lookup->second.group_state_id !=
                    spec.constant_group_state_id ||
                !lookup->second.sum_max_ready ||
                lookup->second.sum_max_result.is_null ||
                lookup->second.sum_max_result.value_kind !=
                    TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128 ||
                spec.constant_aggregate_index !=
                    lookup->second.sum_max_aggregate_index) {
                throw InternalException(
                    "native ROW_TOP_N grouped MAX constant is unavailable");
            }
            const auto constant_column = outputs.size();
            if (node.outputs[constant_column] != spec.constant_output_slot) {
                throw InternalException(
                    "native ROW_TOP_N grouped MAX output slot is inconsistent");
            }
            const auto value = NativeStageGroupedResultValue(
                plan.types[constant_column],
                lookup->second.sum_max_result);
            for (idx_t row = 0; row < NumericCast<idx_t>(row_count); ++row) {
                chunk.SetValue(constant_column, row, value);
            }
        }
        return SourceResultType::FINISHED;
    }

    struct LookupRuntime {
        NativeStateId group_state_id = NATIVE_STAGE_INVALID_ID;
        NativeStateId aggregate_state_id = NATIVE_STAGE_INVALID_ID;
        shared_ptr<NativeGroupKeyProgram> group;
        shared_ptr<NativeCompositeGroupKeyProgram> composite_group;
        shared_ptr<NativeGroupedAggregateProgram> aggregates;
        NativeStageGroupedFirstSliceShape shape;
        bool building = false;
        bool finalized = false;
        tqex_grouped_aggregate_result sum_max_result {};
        uint32_t sum_max_aggregate_index = UINT32_MAX;
        uint64_t sum_max_threshold_lower = 0;
        int64_t sum_max_threshold_upper = 0;
        bool sum_max_ready = false;
    };

    void EnsureLookupSumMax(LookupRuntime &runtime,
                            uint32_t aggregate_index) {
        if (runtime.sum_max_ready) {
            if (runtime.sum_max_aggregate_index != aggregate_index) {
                throw InvalidInputException(
                    "native GROUP_LOOKUP references multiple SUM MAX aggregates");
            }
            return;
        }
        if (!runtime.finalized || !runtime.group || runtime.composite_group ||
            !runtime.aggregates) {
            throw InternalException(
                "native GROUP_LOOKUP SUM MAX requires a finalized grouped state");
        }
        const auto active =
            plan.aggregate_backend->ActiveGroupCount(*runtime.group);
        if (active <= 0) {
            throw InvalidInputException(
                "native GROUP_LOOKUP SUM MAX requires at least one active group");
        }
        tqex_grouped_order_key_spec order {};
        order.aggregate_index = NumericCast<int32_t>(aggregate_index);
        order.descending = 1;
        order.nulls_first = 0;
        const vector<tqex_grouped_order_key_spec> orders {order};
        const auto workspace =
            plan.aggregate_backend->EstimateGroupedOrderedTopNWorkspace(
                *runtime.aggregates, orders, active, 1, 0);
        RequireLive(0, workspace, "GROUP_LOOKUP exact SUM MAX");
        const auto fixed = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadAdd(HashPayload(), GroupPayload()),
            CheckedNativeStagePayloadAdd(GroupedPayload(),
                                         prepared_literals));
        auto selected = plan.aggregate_backend->SelectGroupedOrderedTopN(
            *runtime.aggregates, orders, active, 1, 0,
            live_budget - fixed);
        if (selected.size() != 1) {
            throw InternalException(
                "native GROUP_LOOKUP exact SUM MAX selection is incomplete");
        }
        auto results = plan.aggregate_backend->FinalizeGroupedSelected(
            *runtime.aggregates, selected);
        if (results.size() <= aggregate_index ||
            results[aggregate_index].spec_index !=
                NumericCast<int32_t>(aggregate_index) ||
            results[aggregate_index].group_index != selected[0] ||
            results[aggregate_index].is_null ||
            results[aggregate_index].value_kind !=
                TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
            throw InternalException(
                "native GROUP_LOOKUP exact SUM MAX result is invalid");
        }
        runtime.sum_max_result = results[aggregate_index];
        runtime.sum_max_aggregate_index = aggregate_index;
        if (runtime.sum_max_result.int128_lower == 0 &&
            runtime.sum_max_result.int128_upper ==
                std::numeric_limits<int64_t>::min()) {
            throw OutOfRangeException(
                "native GROUP_LOOKUP SUM MAX cannot form max-1 at INT128_MIN");
        }
        runtime.sum_max_threshold_lower =
            runtime.sum_max_result.int128_lower;
        runtime.sum_max_threshold_upper =
            runtime.sum_max_result.int128_upper;
        if (runtime.sum_max_threshold_lower == 0) {
            runtime.sum_max_threshold_lower =
                std::numeric_limits<uint64_t>::max();
            runtime.sum_max_threshold_upper--;
        } else {
            runtime.sum_max_threshold_lower--;
        }
        runtime.sum_max_ready = true;
    }

    LookupRuntime &EnsureLookupGroupState(
        const NativeGroupLookupStageSpec &lookup) {
        auto found = lookup_states.find(lookup.aggregate_state_id);
        if (found == lookup_states.end()) {
            LookupRuntime runtime;
            runtime.group_state_id = lookup.group_state_id;
            runtime.aggregate_state_id = lookup.aggregate_state_id;
            found = lookup_states.emplace(lookup.aggregate_state_id,
                                          std::move(runtime)).first;
        }
        auto &runtime = found->second;
        if (runtime.group_state_id != lookup.group_state_id ||
            runtime.aggregate_state_id != lookup.aggregate_state_id) {
            throw InvalidInputException(
                "native chained GROUP_LOOKUP state identity is inconsistent");
        }
        if (runtime.finalized) {
            if ((!runtime.group && !runtime.composite_group) ||
                (runtime.group && runtime.composite_group) ||
                !runtime.aggregates) {
                throw InvalidInputException(
                    "native chained GROUP_LOOKUP finalized state is incomplete");
            }
            return runtime;
        }
        if (runtime.building) {
            throw InternalException(
                "native chained GROUP_LOOKUP state schedule contains a cycle");
        }
        const NativeStageNode *group_node = nullptr;
        const NativeStageNode *update_node = nullptr;
        for (const auto &node : graph.Nodes()) {
            if (node.kind == NativeStageKind::GROUP_ENCODE &&
                graph.GroupEncodes()[node.spec_index].state_id ==
                    lookup.group_state_id) {
                group_node = &node;
            }
            if (node.kind == NativeStageKind::GROUP_UPDATE &&
                graph.GroupUpdates()[node.spec_index].state_id ==
                    lookup.aggregate_state_id) {
                update_node = &node;
            }
        }
        if (!group_node || !update_node) {
            throw InternalException(
                "native chained GROUP_LOOKUP blocking state producer is missing");
        }
        const auto &group_spec = graph.GroupEncodes()[group_node->spec_index];
        const auto &update_spec = graph.GroupUpdates()[update_node->spec_index];
        const auto &group_input = RequireNativeStageDataDependency(
            plan, *group_node);
        if (single_group || composite_group || grouped_program) {
            throw InternalException(
                "native chained GROUP_LOOKUP must build before final grouped output state");
        }
        runtime.building = true;
        InitializeGroups(group_spec, update_spec, group_input);
        StreamNode(group_input, [&](tqex_batch_state *batch,
                                    NativeStageResidentSlots &slots,
                                    int64_t row_count, int64_t,
                                    int64_t live_batches) {
            UpdateGroups(group_spec, update_spec, batch, slots, row_count,
                         live_batches);
        });
        if ((!single_group && !composite_group) ||
            (single_group && composite_group) || !grouped_program) {
            throw InternalException(
                "native chained GROUP_LOOKUP requires one finalized grouped key state");
        }
        runtime.group = std::move(single_group);
        runtime.composite_group = std::move(composite_group);
        runtime.aggregates = std::move(grouped_program);
        runtime.shape = grouped_shape;
        composite_key_scalars.clear();
        composite_group_input_payload_upper = 0;
        runtime.building = false;
        runtime.finalized = true;
        return runtime;
    }

    SourceResultType ExecuteGlobalAggregate() {
        const auto &node = RequireSingleNativeStageKind(
            plan, NativeStageKind::GLOBAL_AGGREGATE);
        if (graph.Sink() != node.id ||
            node.spec_index >= graph.GlobalAggregates().size()) {
            throw InternalException(
                "native GLOBAL_AGGREGATE is not the declared graph sink");
        }
        const auto &spec = graph.GlobalAggregates()[node.spec_index];
        const auto &input = RequireNativeStageDataDependency(plan, node);
        tqex_aggregate_spec native_spec {};
        native_spec.kind = TQEX_AGGREGATE_KIND_SUM;
        native_spec.scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
        native_spec.input_index = NumericCast<int32_t>(spec.input_slot);
        auto aggregate = plan.aggregate_backend->Create({native_spec});
        try {
            StreamNode(input, [&](tqex_batch_state *batch,
                                  NativeStageResidentSlots &slots,
                                  int64_t row_count, int64_t, int64_t) {
                (void)row_count;
                plan.aggregate_backend->UpdateFromBatch(
                    aggregate, native_spec.input_index, batch,
                    slots.Require(spec.input_slot,
                                  "global aggregate input"));
            });
            auto results = plan.aggregate_backend->Finalize(aggregate, 1);
            plan.aggregate_backend->Destroy(aggregate);
            aggregate = nullptr;
            if (results.size() != 1 || chunk.ColumnCount() != 1 ||
                plan.types.size() != 1 ||
                plan.types[0].id() != LogicalTypeId::DOUBLE) {
                throw InternalException(
                    "native GLOBAL_AGGREGATE final result shape is invalid");
            }
            chunk.SetCardinality(1);
            if (results[0].is_null) {
                chunk.SetValue(0, 0, Value(LogicalType::DOUBLE));
                return SourceResultType::FINISHED;
            }
            if (results[0].value_kind !=
                TQEX_AGGREGATE_VALUE_KIND_INT128) {
                throw InternalException(
                    "native GLOBAL_AGGREGATE SUM result is not INT128");
            }
            long double sum = 0;
            if (!Hugeint::TryCast(
                    hugeint_t(results[0].int128_upper,
                              results[0].int128_lower),
                    sum)) {
                throw InvalidInputException(
                    "native GLOBAL_AGGREGATE SUM cannot convert to DOUBLE");
            }
            long double decimal_scale = 1.0L;
            const auto &input_type =
                RequireNativeStageSlotType(plan, spec.input_slot);
            if (input_type.logical_type == NativeStageLogicalType::DECIMAL) {
                for (uint8_t digit = 0; digit < input_type.decimal_scale;
                     ++digit) {
                    decimal_scale *= 10.0L;
                }
            }
            chunk.SetValue(
                0, 0,
                Value::DOUBLE(static_cast<double>(
                    sum / decimal_scale /
                    static_cast<long double>(spec.final_divisor))));
            return SourceResultType::FINISHED;
        } catch (...) {
            if (aggregate) {
                plan.aggregate_backend->Destroy(aggregate);
            }
            throw;
        }
    }

    SourceResultType ExecuteNestedGroups(
        const NativeStageNode &inner_update_node,
        const NativeStageNode &outer_group_node,
        const NativeGroupEncodeStageSpec &outer_group_spec,
        const NativeStageNode &outer_update_node,
        const NativeGroupUpdateStageSpec &outer_update_spec,
        const NativeFinalOrderStageSpec &order_spec,
        const NativeFinalProjectStageSpec &project_spec) {
        const auto &inner_group_node = RequireNativeStageDataDependency(
            plan, inner_update_node, NativeStageKind::GROUP_ENCODE);
        const auto &inner_input =
            RequireNativeStageDataDependency(plan, inner_group_node);
        const auto &inner_group_spec =
            graph.GroupEncodes()[inner_group_node.spec_index];
        const auto &inner_update_spec =
            graph.GroupUpdates()[inner_update_node.spec_index];
        if (inner_group_spec.key_slots.size() != 1 ||
            outer_group_spec.key_slots.size() != 1 ||
            outer_group_node.data_dependencies.size() != 1 ||
            outer_group_node.data_dependencies[0] != inner_update_node.id ||
            outer_update_node.data_dependencies.size() != 1 ||
            outer_update_node.data_dependencies[0] != outer_group_node.id) {
            throw InvalidInputException(
                "native nested grouped execution requires two single-key grouped stages in one chain");
        }
        InitializeGroups(inner_group_spec, inner_update_spec, inner_input);
        StreamNode(inner_input, [&](tqex_batch_state *batch,
                                    NativeStageResidentSlots &slots,
                                    int64_t row_count, int64_t,
                                    int64_t live_batches) {
            UpdateGroups(inner_group_spec, inner_update_spec, batch, slots,
                         row_count, live_batches);
        });
        ReleaseInputHashStates(inner_input.id);
        if (empty_result || ActiveGroups() == 0) {
            chunk.SetCardinality(0);
            return SourceResultType::FINISHED;
        }
        FinalizeNestedGroups(
            inner_group_spec, inner_update_spec, outer_group_spec,
            outer_update_spec, order_spec, project_spec);
        return SourceResultType::FINISHED;
    }

    struct HashRuntime {
        const NativeStageNode *node = nullptr;
        const NativeHashBuildStageSpec *spec = nullptr;
        shared_ptr<NativePersistentHashJoinProgram> program;
        bool building = false;
        bool finalized = false;
    };

    struct GlobalRuntime {
        const NativeStageNode *node = nullptr;
        const NativeGlobalAggregateStageSpec *spec = nullptr;
        tqex_batch_scalar_value value {};
        bool building = false;
        bool finalized = false;
    };

    using BatchConsumer = std::function<void(
        tqex_batch_state *, NativeStageResidentSlots &, int64_t, int64_t,
        int64_t)>;

    const NativeStageNode &Node(NativeStageId id) const {
        for (const auto &node : graph.Nodes()) {
            if (node.id == id) {
                return node;
            }
        }
        throw InternalException("native chained stage node is unavailable");
    }

    int64_t HashPayload(bool peak = false,
                        NativeStateId peak_state = NATIVE_STAGE_INVALID_ID) const {
        int64_t payload = 0;
        for (const auto &entry : hashes) {
            if (!entry.second.program) {
                continue;
            }
            const auto current =
                peak && entry.first == peak_state
                    ? plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                          *entry.second.program)
                    : plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                          *entry.second.program);
            payload = CheckedNativeStagePayloadAdd(payload, current);
        }
        return payload;
    }

    int64_t RepresentativePayload(bool peak = false) const {
        if (!representative_payload) {
            return 0;
        }
        return peak
                   ? plan.aggregate_backend
                         ->RepresentativePayloadPeakLivePayloadBytes(
                             *representative_payload)
                   : plan.aggregate_backend
                         ->RepresentativePayloadCurrentLivePayloadBytes(
                             *representative_payload);
    }

    int64_t GroupPayload(bool peak = false) const {
        int64_t payload = 0;
        if (single_group) {
            payload = CheckedNativeStagePayloadAdd(
                payload,
                peak ? plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                           *single_group)
                     : plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                           *single_group));
        } else if (composite_group) {
            payload = CheckedNativeStagePayloadAdd(
                payload,
                peak ? plan.aggregate_backend->CompositeGroupKeyPeakPayloadBytes(
                           *composite_group)
                     : plan.aggregate_backend->CompositeGroupKeyCurrentPayloadBytes(
                           *composite_group));
        }
        for (const auto &entry : lookup_states) {
            if (entry.second.group) {
                payload = CheckedNativeStagePayloadAdd(
                    payload,
                    peak ? plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                               *entry.second.group)
                         : plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                               *entry.second.group));
            } else if (entry.second.composite_group) {
                payload = CheckedNativeStagePayloadAdd(
                    payload,
                    peak ? plan.aggregate_backend
                               ->CompositeGroupKeyPeakPayloadBytes(
                                   *entry.second.composite_group)
                         : plan.aggregate_backend
                               ->CompositeGroupKeyCurrentPayloadBytes(
                                   *entry.second.composite_group));
            }
        }
        payload = CheckedNativeStagePayloadAdd(
            payload, RepresentativePayload(peak));
        return payload;
    }

    int64_t LookupGroupedPayload() const {
        int64_t payload = 0;
        for (const auto &entry : lookup_states) {
            if (!entry.second.aggregates) {
                continue;
            }
            payload = CheckedNativeStagePayloadAdd(
                payload, NativeStageGroupedOwnedPayloadUpper(
                             entry.second.shape,
                             plan.aggregate_backend
                                 ->AllocatedGroupedAggregateCapacity(
                                     *entry.second.aggregates)));
        }
        return payload;
    }

    int64_t GroupedPayload() const {
        int64_t payload = LookupGroupedPayload();
        if (grouped_program) {
            payload = CheckedNativeStagePayloadAdd(
                payload, NativeStageGroupedOwnedPayloadUpper(
                             grouped_shape,
                             plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                                 *grouped_program)));
        }
        payload = CheckedNativeStagePayloadAdd(
            payload, grouped_distinct_payload_upper);
        return payload;
    }

    void RequireLive(int64_t live_batches, int64_t workspace,
                     const char *operation, bool group_peak = false,
                     NativeStateId hash_peak_state = NATIVE_STAGE_INVALID_ID) const {
        auto requested = CheckedNativeStagePayloadAdd(
            HashPayload(hash_peak_state != NATIVE_STAGE_INVALID_ID,
                        hash_peak_state),
            GroupPayload(group_peak));
        requested = CheckedNativeStagePayloadAdd(requested, GroupedPayload());
        requested = CheckedNativeStagePayloadAdd(requested, prepared_literals);
        if (source_state) {
            requested = CheckedNativeStagePayloadAdd(
                requested,
                NumericCast<int64_t>(source_state->StageCachePayloadBytes()));
        }
        requested = CheckedNativeStagePayloadAdd(requested, live_batches);
        requested = CheckedNativeStagePayloadAdd(requested, workspace);
        RequireNativeStageLivePayload(requested, live_budget, operation);
    }

    int64_t ProjectedBatchPayloadUpper(
        const std::vector<NativeSlotId> &slots, int64_t row_count) const {
        int64_t string_count = 0;
        for (auto slot : slots) {
            if (RequireNativeStageSlotType(plan, slot).physical_type ==
                NativeStagePhysicalType::STRING) {
                string_count++;
            }
        }
        auto bytes = NativeStageScanPayloadUpper(
            plan, slots, row_count,
            NumericCast<int64_t>(graph.Budget().max_string_bytes));
        if (string_count > 1) {
            bytes = CheckedNativeStagePayloadAdd(
                bytes, CheckedNativeStagePayloadMultiply(
                           string_count - 1,
                           NumericCast<int64_t>(
                               graph.Budget().max_string_bytes)));
        }
        return bytes;
    }

    void EnsureGlobalState(NativeStateId state_id) {
        auto found = globals.find(state_id);
        if (found == globals.end()) {
            throw InternalException(
                "native chained scalar broadcast references an unknown global state");
        }
        auto &runtime = found->second;
        if (runtime.finalized) {
            return;
        }
        if (runtime.building) {
            throw InternalException(
                "native chained global aggregate schedule contains a cycle");
        }
        runtime.building = true;
        tqex_aggregate_state *aggregate = nullptr;
        try {
            const auto &spec = *runtime.spec;
            if (spec.kind != NativeStageAggregateKind::AVG ||
                !(spec.final_divisor > 0.0)) {
                throw InternalException(
                    "native chained scalar global state requires AVG with a positive divisor");
            }
            const auto &input_type =
                RequireNativeStageSlotType(plan, spec.input_slot);
            const auto &output_type =
                RequireNativeStageSlotType(plan, spec.output_slot);
            if (input_type.physical_type != NativeStagePhysicalType::INT64 ||
                output_type.physical_type != NativeStagePhysicalType::FLOAT64 ||
                !output_type.nullable) {
                throw InternalException(
                    "native chained scalar global state requires INT64 input and nullable FLOAT64 output");
            }
            tqex_aggregate_spec native_spec {};
            native_spec.kind = TQEX_AGGREGATE_KIND_AVG;
            native_spec.scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
            native_spec.input_index = NumericCast<int32_t>(spec.input_slot);
            aggregate = plan.aggregate_backend->Create({native_spec});
            const auto &input = RequireNativeStageDataDependency(
                plan, *runtime.node);
            StreamNode(input, [&](tqex_batch_state *batch,
                                  NativeStageResidentSlots &slots,
                                  int64_t, int64_t, int64_t) {
                plan.aggregate_backend->UpdateFromBatch(
                    aggregate, native_spec.input_index, batch,
                    slots.Require(spec.input_slot,
                                  "global AVG input"));
            });
            const auto results =
                plan.aggregate_backend->Finalize(aggregate, 1);
            plan.aggregate_backend->Destroy(aggregate);
            aggregate = nullptr;
            if (results.size() != 1) {
                throw InternalException(
                    "native chained global AVG result shape is invalid");
            }
            runtime.value.scalar_type = TQEX_BATCH_SCALAR_FLOAT64;
            runtime.value.is_null = results[0].is_null ? 1 : 0;
            runtime.value.int64_value = 0;
            runtime.value.double_value = 0.0;
            if (!results[0].is_null) {
                if (results[0].value_kind !=
                    TQEX_AGGREGATE_VALUE_KIND_FLOAT64) {
                    throw InternalException(
                        "native chained global AVG result is not FLOAT64");
                }
                runtime.value.double_value =
                    results[0].double_value / spec.final_divisor;
            }
            runtime.finalized = true;
            runtime.building = false;
        } catch (...) {
            if (aggregate) {
                plan.aggregate_backend->Destroy(aggregate);
            }
            runtime.building = false;
            throw;
        }
    }

    void StreamNode(const NativeStageNode &node,
                    const BatchConsumer &consumer) {
        if (empty_result) {
            return;
        }
        switch (node.kind) {
        case NativeStageKind::SCAN:
            StreamScan(node, consumer);
            return;
        case NativeStageKind::EVALUATE: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            StreamNode(input, [&](tqex_batch_state *batch,
                                  NativeStageResidentSlots &slots,
                                  int64_t row_count,
                                  int64_t current_batch,
                                  int64_t live_batches) {
                const auto &runtime =
                    RequireNativeStageEvaluateRuntime(plan, node.id);
                const auto appended =
                    NativeStageEvaluateAppendedPayloadBytes(
                        plan, runtime, node.outputs, row_count);
                const auto workspace = NativeStageEvaluateWorkspaceUpper(
                    runtime, row_count);
                RequireLive(CheckedNativeStagePayloadAdd(live_batches, appended),
                            workspace, "chained evaluate");
                ExecuteNativeEvaluateStage(plan, node, batch, slots);
                consumer(batch, slots, row_count,
                         CheckedNativeStagePayloadAdd(current_batch,
                                                      appended),
                         CheckedNativeStagePayloadAdd(live_batches, appended));
            });
            return;
        }
        case NativeStageKind::HASH_PROBE:
            StreamProbe(node, consumer);
            return;
        case NativeStageKind::GROUP_ENCODE: {
            const auto &spec = graph.GroupEncodes()[node.spec_index];
            const NativeGroupUpdateStageSpec *update_spec = nullptr;
            for (const auto &candidate : graph.GroupUpdates()) {
                if (candidate.group_state_id == spec.state_id) {
                    if (update_spec) {
                        throw InternalException(
                            "native streaming group state has multiple update consumers");
                    }
                    update_spec = &candidate;
                }
            }
            if (!update_spec) {
                throw InternalException(
                    "native streaming group state has no update consumer");
            }
            const auto &input = RequireNativeStageDataDependency(plan, node);
            StreamNode(input, [&](tqex_batch_state *batch,
                                  NativeStageResidentSlots &slots,
                                  int64_t row_count,
                                  int64_t current_batch,
                                  int64_t live_batches) {
                if (!single_group && !composite_group && !grouped_program) {
                    InitializeGroups(spec, *update_spec, input);
                }
                UpdateGroups(spec, *update_spec, batch, slots, row_count,
                             live_batches, true, false);
                const auto appended = NativeStageAppendedPayloadBytes(
                    plan, node.outputs, row_count);
                consumer(batch, slots, row_count,
                         CheckedNativeStagePayloadAdd(current_batch,
                                                      appended),
                         CheckedNativeStagePayloadAdd(live_batches,
                                                      appended));
            });
            return;
        }
        case NativeStageKind::GROUP_LOOKUP: {
            const auto &spec = graph.GroupLookups()[node.spec_index];
            auto &lookup_runtime = EnsureLookupGroupState(spec);
            const auto &input = RequireNativeStageDataDependency(plan, node);
            StreamNode(input, [&](tqex_batch_state *batch,
                                  NativeStageResidentSlots &slots,
                                  int64_t row_count,
                                  int64_t current_batch,
                                  int64_t live_batches) {
                const auto appended = NativeStageAppendedPayloadBytes(
                    plan, node.outputs, row_count);
                RequireLive(
                    CheckedNativeStagePayloadAdd(live_batches, appended), 0,
                    "chained group lookup");
                const auto group_id_slot =
                    spec.composite_key_slots.empty()
                        ? plan.aggregate_backend->LookupGroupKeyBatch(
                              *lookup_runtime.group, batch,
                              slots.Require(spec.key_slot,
                                            "group lookup key"))
                        : plan.aggregate_backend->LookupCompositeGroupKeyBatch(
                              *lookup_runtime.composite_group, batch,
                              slots.RequireAll(spec.composite_key_slots,
                                               "composite group lookup keys"));
                slots.Assign(spec.group_id_slot, group_id_slot,
                             "group lookup dense id");
                for (idx_t index = 0;
                     index < spec.aggregate_indices.size(); ++index) {
                    const auto output_slot =
                        plan.aggregate_backend->GatherGroupedFromBatch(
                            *lookup_runtime.aggregates,
                            NumericCast<int32_t>(
                                spec.aggregate_indices[index]),
                            batch, group_id_slot);
                    slots.Assign(spec.aggregate_output_slots[index],
                                 output_slot,
                                 "group lookup aggregate result");
                }
                for (const auto &predicate : spec.sum_predicates) {
                    const auto output_slot =
                        plan.aggregate_backend
                            ->GatherGroupedSumGreaterThanFromBatch(
                                *lookup_runtime.aggregates,
                                NumericCast<int32_t>(
                                    predicate.aggregate_index),
                                predicate.constant_lower,
                                predicate.constant_upper, batch,
                                group_id_slot);
                    slots.Assign(predicate.output_slot, output_slot,
                                 "group lookup SUM predicate");
                    if (spec.intersect_selection) {
                        plan.aggregate_backend->IntersectBatchSelectionBool(
                            batch, output_slot);
                    }
                }
                for (const auto &predicate : spec.sum_max_predicates) {
                    EnsureLookupSumMax(lookup_runtime,
                                       predicate.aggregate_index);
                    const auto output_slot =
                        plan.aggregate_backend
                            ->GatherGroupedSumGreaterThanFromBatch(
                                *lookup_runtime.aggregates,
                                NumericCast<int32_t>(
                                    predicate.aggregate_index),
                                lookup_runtime.sum_max_threshold_lower,
                                lookup_runtime.sum_max_threshold_upper, batch,
                                group_id_slot);
                    slots.Assign(predicate.output_slot, output_slot,
                                 "group lookup SUM MAX tie predicate");
                    if (spec.intersect_selection) {
                        plan.aggregate_backend->IntersectBatchSelectionBool(
                            batch, output_slot);
                    }
                }
                for (const auto &predicate : spec.scaled_sum_predicates) {
                    const auto output_slot =
                        plan.aggregate_backend
                            ->GatherGroupedProbeScaledGreaterThanSumFromBatch(
                                *lookup_runtime.aggregates,
                                NumericCast<int32_t>(
                                    predicate.aggregate_index),
                                predicate.probe_multiplier,
                                predicate.sum_multiplier, batch,
                                group_id_slot,
                                slots.Require(predicate.probe_slot,
                                              "scaled SUM probe"));
                    slots.Assign(predicate.output_slot, output_slot,
                                 "group lookup scaled SUM predicate");
                    if (spec.intersect_selection) {
                        plan.aggregate_backend->IntersectBatchSelectionBool(
                            batch, output_slot);
                    }
                }
                consumer(batch, slots, row_count,
                         CheckedNativeStagePayloadAdd(current_batch,
                                                      appended),
                         CheckedNativeStagePayloadAdd(live_batches,
                                                      appended));
            });
            return;
        }
        case NativeStageKind::SCALAR_BROADCAST: {
            const auto &spec = graph.ScalarBroadcasts()[node.spec_index];
            EnsureGlobalState(spec.state_id);
            const auto &input = RequireNativeStageDataDependency(plan, node);
            StreamNode(input, [&](tqex_batch_state *batch,
                                  NativeStageResidentSlots &slots,
                                  int64_t row_count,
                                  int64_t current_batch,
                                  int64_t live_batches) {
                const auto appended = NativeStageAppendedPayloadBytes(
                    plan, node.outputs, row_count);
                RequireLive(
                    CheckedNativeStagePayloadAdd(live_batches, appended), 0,
                    "chained scalar broadcast");
                const auto slot = plan.aggregate_backend->AppendBatchScalar(
                    batch, globals.at(spec.state_id).value);
                slots.Assign(spec.output_slot, slot,
                             "scalar broadcast output");
                consumer(batch, slots, row_count,
                         CheckedNativeStagePayloadAdd(current_batch,
                                                      appended),
                         CheckedNativeStagePayloadAdd(live_batches,
                                                      appended));
            });
            return;
        }
        default:
            throw InternalException(
                "native chained streaming path reached a blocking stage");
        }
    }

    void StreamScan(const NativeStageNode &node,
                    const BatchConsumer &consumer) {
        const auto &spec = graph.Scans()[node.spec_index];
        const auto &runtime = RequireNativeStageScanRuntime(plan, node.id);
        if (runtime.output_slots != spec.output_slots ||
            spec.morsel_rows > NATIVE_STAGE_SCAN_MORSEL_ROWS ||
            spec.string_bytes > NATIVE_STRING_MORSEL_BYTES) {
            throw InternalException(
                "native chained scan runtime differs from its graph bounds");
        }
        if (source_state) {
            const auto *cached = source_state->CachedStageScan(node.id);
            if (cached) {
                for (const auto &morsel : *cached) {
                    if (empty_result) {
                        break;
                    }
                    plan.aggregate_backend->TruncateBatchColumns(
                        morsel.batch, morsel.raw_column_count);
                    NativeStageResidentSlots slots(graph);
                    AssignNativeStageScanSlots(runtime, morsel.resident_slots,
                                               slots);
                    try {
                        consumer(morsel.batch, slots,
                                 morsel.row_count,
                                 NumericCast<int64_t>(morsel.byte_size),
                                 NumericCast<int64_t>(morsel.byte_size));
                        plan.aggregate_backend->TruncateBatchColumns(
                            morsel.batch, morsel.raw_column_count);
                    } catch (...) {
                        plan.aggregate_backend->TruncateBatchColumns(
                            morsel.batch, morsel.raw_column_count);
                        throw;
                    }
                }
                return;
            }
        }
        auto &scan = *runtime.scan;
        auto scan_state = CreateNativeScanRuntimeState(context, scan);
        NativeJoinMorsel morsel(
            scan, runtime.output_sources,
            NumericCast<idx_t>(spec.morsel_rows),
            NumericCast<idx_t>(spec.string_bytes));
        const auto flush = [&](NativeJoinMorsel &current) {
            if (current.Empty()) {
                return;
            }
            const auto payload = current.ResidentPayloadBytes();
            RequireLive(payload, 0, "chained scan batch");
            NativeBatchGuard batch(plan.aggregate_backend, current.RowCount());
            const auto resident =
                current.PopulateBatch(batch.Get(), plan.aggregate_backend);
            NativeStageResidentSlots slots(graph);
            AssignNativeStageScanSlots(runtime, resident, slots);
            consumer(batch.Get(), slots,
                     NumericCast<int64_t>(current.RowCount()), payload,
                     payload);
            if (source_state && source_state->stage_cache_build &&
                !source_state->stage_cache_disabled) {
                plan.aggregate_backend->TruncateBatchColumns(
                    batch.Get(), NumericCast<int32_t>(resident.size()));
                if (source_state->AdoptStageScanMorsel(
                        node.id, batch.Get(), resident, payload,
                        NumericCast<int32_t>(resident.size()),
                        NumericCast<int64_t>(current.RowCount()))) {
                    (void)batch.Release();
                }
            }
            current.Reset();
        };
        DataChunk scan_chunk;
        scan_chunk.Initialize(context.client, scan.output_types);
        bool reached_eof = false;
        while (!empty_result) {
            scan_chunk.Reset();
            TableFunctionInput input(scan.bind_data.get(),
                                     scan_state.local_state.get(),
                                     scan_state.global_state.get());
            scan.function.function(context.client, input, scan_chunk);
            if (scan_chunk.size() == 0) {
                reached_eof = true;
                break;
            }
            AppendNativeStageChunkBounded(morsel, scan_chunk, flush);
        }
        flush(morsel);
        if (source_state && reached_eof) {
            source_state->CompleteStageScan(node.id);
        }
    }

    void EnsureHashState(NativeStateId state_id) {
        auto found = hashes.find(state_id);
        if (found == hashes.end()) {
            throw InternalException(
                "native chained probe references an unknown hash state");
        }
        auto &runtime = found->second;
        if (runtime.finalized || empty_result) {
            return;
        }
        if (runtime.building) {
            throw InternalException(
                "native chained hash build schedule contains a cycle");
        }
        runtime.building = true;
        const auto &spec = *runtime.spec;
        if ((spec.join_kind != NativeStageJoinKind::INNER &&
             spec.join_kind != NativeStageJoinKind::LEFT &&
             spec.join_kind != NativeStageJoinKind::SEMI &&
             spec.join_kind != NativeStageJoinKind::ANTI) ||
            !spec.probe_is_left) {
            throw InternalException(
                "native chained executor admits probe-left INNER/LEFT/ANTI output states only");
        }
        const auto &input = RequireNativeStageDataDependency(plan, *runtime.node);
        std::unordered_set<NativeStateId> input_hash_states;
        CollectInputHashStates(input.id, input_hash_states);
        for (auto input_state : input_hash_states) {
            EnsureHashState(input_state);
            if (empty_result) {
                runtime.building = false;
                return;
            }
        }
        vector<int32_t> key_scalars;
        for (auto slot : spec.key_slots) {
            key_scalars.push_back(NativeStageHashKeyScalar(
                RequireNativeStageSlotType(plan, slot)));
        }
        const auto other_payload = HashPayload();
        auto fixed_external = CheckedNativeStagePayloadAdd(
            other_payload, GroupPayload());
        fixed_external = CheckedNativeStagePayloadAdd(fixed_external,
                                                      GroupedPayload());
        fixed_external = CheckedNativeStagePayloadAdd(fixed_external,
                                                      prepared_literals);
        const auto input_live_upper = PipelineLivePayloadUpper(input);
        const auto input_current_upper =
            PipelineCurrentBatchPayloadUpper(input);
        if (input_current_upper > input_live_upper) {
            throw InternalException(
                "native chained build input ledger is inconsistent");
        }
        fixed_external = CheckedNativeStagePayloadAdd(
            fixed_external, input_live_upper - input_current_upper);
        if (fixed_external >= live_budget) {
            RequireLive(1, 0, "chained hash state admission");
        }
        const auto native_join_kind = NativeStageHashJoinKind(spec.join_kind);
        runtime.program =
            plan.aggregate_backend->CreatePersistentHashJoinBounded(
                key_scalars, native_join_kind, true, false,
                NumericCast<int64_t>(spec.initial_capacity),
                NumericCast<int64_t>(spec.max_build_rows),
                live_budget - fixed_external);
        bool saw_batch = false;
        uint64_t input_rows = 0;
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t row_count, int64_t,
                              int64_t live_batches) {
            saw_batch = true;
            input_rows += NumericCast<uint64_t>(row_count);
            RequireLive(live_batches, 0, "chained hash build batch");
            plan.aggregate_backend->BuildUpdatePersistentHashJoin(
                *runtime.program, batch,
                slots.RequireAll(spec.key_slots, "chained hash build key"),
                slots.RequireAll(spec.payload_slots,
                                 "chained hash build payload"));
            RequireLive(live_batches, 0, "chained hash build peak", false,
                        state_id);
        });
        if (!saw_batch) {
            if (spec.join_kind == NativeStageJoinKind::INNER ||
                spec.join_kind == NativeStageJoinKind::SEMI) {
                empty_result = true;
                runtime.building = false;
                return;
            }
            NativeBatchGuard empty_batch(plan.aggregate_backend, 0);
            vector<int32_t> empty_key_slots;
            vector<int32_t> empty_payload_slots;
            const int64_t empty_offset = 0;
            const auto add_empty = [&](NativeSlotId slot) {
                const auto &type = RequireNativeStageSlotType(plan, slot);
                if (type.physical_type == NativeStagePhysicalType::STRING) {
                    return plan.aggregate_backend->AddBatchStringColumn(
                        empty_batch.Get(), &empty_offset, nullptr, 0, nullptr,
                        nullptr);
                }
                return plan.aggregate_backend->AddBatchColumn(
                    empty_batch.Get(), nullptr, NativeStageBatchScalar(type),
                    nullptr);
            };
            for (auto slot : spec.key_slots) {
                empty_key_slots.push_back(add_empty(slot));
            }
            for (auto slot : spec.payload_slots) {
                empty_payload_slots.push_back(add_empty(slot));
            }
            plan.aggregate_backend->BuildUpdatePersistentHashJoin(
                *runtime.program, empty_batch.Get(), empty_key_slots,
                empty_payload_slots);
        }
        plan.aggregate_backend->FinalizePersistentHashJoinBuild(
            *runtime.program);
        const auto build_rows =
            plan.aggregate_backend->PersistentHashJoinBuildRowCount(
                *runtime.program);
        const auto capacity =
            plan.aggregate_backend->PersistentHashJoinAllocatedBuildCapacity(
                *runtime.program);
        if (build_rows < 0 || capacity < build_rows ||
            NumericCast<uint64_t>(build_rows) > input_rows ||
            NumericCast<uint64_t>(capacity) > spec.max_build_rows) {
            throw InternalException(
                "native chained hash build counters violate graph bounds");
        }
        runtime.finalized = true;
        runtime.building = false;
        ReleaseInputHashStates(input.id, state_id);
        if (build_rows == 0 &&
            (spec.join_kind == NativeStageJoinKind::INNER ||
             spec.join_kind == NativeStageJoinKind::SEMI)) {
            empty_result = true;
        }
    }

    void StreamProbe(const NativeStageNode &node,
                     const BatchConsumer &consumer) {
        const auto &spec = graph.HashProbes()[node.spec_index];
        EnsureHashState(spec.state_id);
        if (empty_result) {
            return;
        }
        auto &runtime = hashes.at(spec.state_id);
        if (spec.output_mode != NativeHashProbeOutputMode::JOINED_ROWS ||
            !runtime.finalized) {
            throw InternalException(
                "native chained probe is not a finalized INNER/LEFT/ANTI joined-row state");
        }
        const auto &input = RequireNativeStageDataDependency(plan, node);
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t, int64_t current_batch,
                              int64_t live_batches) {
            const auto other_hash = HashPayload() -
                plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                    *runtime.program);
            auto external = CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(other_hash, prepared_literals),
                GroupPayload());
            external = CheckedNativeStagePayloadAdd(external,
                                                    GroupedPayload());
            external = CheckedNativeStagePayloadAdd(external, live_batches);
            if (external >= live_budget) {
                RequireLive(live_batches, 1, "chained hash probe admission");
            }
            const auto available = live_budget - external;
            if (current_batch < 0 || current_batch > live_batches) {
                throw InternalException(
                    "native chained probe batch ledger is inconsistent");
            }
            const auto ancestor_batches = live_batches - current_batch;
            const auto fixed_state_payload = CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(other_hash, prepared_literals),
                CheckedNativeStagePayloadAdd(GroupPayload(), GroupedPayload()));
            if (fixed_state_payload > live_budget - ancestor_batches) {
                RequireLive(live_batches, 1,
                            "chained hash probe ancestor admission");
            }
            auto result = plan.aggregate_backend
                              ->ProbePersistentHashJoinBatchProjectBounded(
                                  *runtime.program, batch,
                                  slots.RequireAll(spec.key_slots,
                                                   "chained probe key"),
                                  slots.RequireAll(
                                      spec.probe_payload_slots,
                                      "chained probe payload"),
                                  max_morsel_rows, available,
                                  live_budget - fixed_state_payload -
                                      ancestor_batches);
            NativeBatchOwnership output;
            output.backend = plan.aggregate_backend;
            output.batch = result.batch;
            const auto output_rows = result.counters.output_count;
            if (!output.batch || output_rows < 0 ||
                output_rows > max_morsel_rows) {
                throw InternalException(
                    "native chained probe returned an invalid bounded batch");
            }
            if (output_rows == 0) {
                return;
            }
            NativeStageResidentSlots output_slots(graph);
            for (idx_t index = 0; index < spec.output_slots.size(); ++index) {
                output_slots.Assign(spec.output_slots[index],
                                    NumericCast<int32_t>(index),
                                    "chained probe output");
            }
            const auto output_payload = std::min(
                available, ProjectedBatchPayloadUpper(
                               spec.output_slots, output_rows));
            RequireLive(CheckedNativeStagePayloadAdd(live_batches,
                                                     output_payload),
                        0, "chained probe output");
            consumer(output.batch, output_slots, output_rows,
                     output_payload,
                     CheckedNativeStagePayloadAdd(live_batches,
                                                  output_payload));
        });
    }

    void CollectInputHashStates(NativeStageId stage_id,
                                std::unordered_set<NativeStateId> &states) const {
        const auto &node = Node(stage_id);
        if (node.kind == NativeStageKind::HASH_PROBE) {
            states.insert(graph.HashProbes()[node.spec_index].state_id);
        }
        if (!node.data_dependencies.empty()) {
            CollectInputHashStates(node.data_dependencies[0], states);
        }
    }

    void ReleaseInputHashStates(
        NativeStageId stage_id,
        NativeStateId preserve = NATIVE_STAGE_INVALID_ID) {
        std::unordered_set<NativeStateId> consumed;
        CollectInputHashStates(stage_id, consumed);
        for (auto state : consumed) {
            if (state != preserve) {
                auto found = hashes.find(state);
                if (found != hashes.end()) {
                    found->second.program.reset();
                }
            }
        }
    }

    int64_t PipelineLivePayloadUpper(const NativeStageNode &node) const {
        switch (node.kind) {
        case NativeStageKind::SCAN: {
            const auto &spec = graph.Scans()[node.spec_index];
            return NativeStageScanPayloadUpper(
                plan, spec.output_slots, NumericCast<int64_t>(spec.morsel_rows),
                NumericCast<int64_t>(spec.string_bytes));
        }
        case NativeStageKind::EVALUATE: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            const auto &runtime =
                RequireNativeStageEvaluateRuntime(plan, node.id);
            return CheckedNativeStagePayloadAdd(
                PipelineLivePayloadUpper(input),
                NativeStageEvaluateAppendedPayloadBytes(
                    plan, runtime, node.outputs, max_morsel_rows));
        }
        case NativeStageKind::HASH_PROBE: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            const auto &spec = graph.HashProbes()[node.spec_index];
            return CheckedNativeStagePayloadAdd(
                PipelineLivePayloadUpper(input),
                ProjectedBatchPayloadUpper(spec.output_slots,
                                           max_morsel_rows));
        }
        case NativeStageKind::GROUP_ENCODE: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            return CheckedNativeStagePayloadAdd(
                PipelineLivePayloadUpper(input),
                NativeStageAppendedPayloadBytes(plan, node.outputs,
                                                max_morsel_rows));
        }
        case NativeStageKind::GROUP_LOOKUP: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            return CheckedNativeStagePayloadAdd(
                PipelineLivePayloadUpper(input),
                NativeStageAppendedPayloadBytes(plan, node.outputs,
                                                max_morsel_rows));
        }
        case NativeStageKind::SCALAR_BROADCAST: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            return CheckedNativeStagePayloadAdd(
                PipelineLivePayloadUpper(input),
                NativeStageAppendedPayloadBytes(plan, node.outputs,
                                                max_morsel_rows));
        }
        default:
            throw InternalException(
                "native chained group input is not a streaming pipeline");
        }
    }

    int64_t PipelineCurrentBatchPayloadUpper(
        const NativeStageNode &node) const {
        switch (node.kind) {
        case NativeStageKind::SCAN: {
            const auto &spec = graph.Scans()[node.spec_index];
            return NativeStageScanPayloadUpper(
                plan, spec.output_slots, NumericCast<int64_t>(spec.morsel_rows),
                NumericCast<int64_t>(spec.string_bytes));
        }
        case NativeStageKind::EVALUATE: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            const auto &runtime =
                RequireNativeStageEvaluateRuntime(plan, node.id);
            return CheckedNativeStagePayloadAdd(
                PipelineCurrentBatchPayloadUpper(input),
                NativeStageEvaluateAppendedPayloadBytes(
                    plan, runtime, node.outputs, max_morsel_rows));
        }
        case NativeStageKind::HASH_PROBE: {
            const auto &spec = graph.HashProbes()[node.spec_index];
            return ProjectedBatchPayloadUpper(spec.output_slots,
                                              max_morsel_rows);
        }
        case NativeStageKind::GROUP_ENCODE: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            return CheckedNativeStagePayloadAdd(
                PipelineCurrentBatchPayloadUpper(input),
                NativeStageAppendedPayloadBytes(plan, node.outputs,
                                                max_morsel_rows));
        }
        case NativeStageKind::GROUP_LOOKUP: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            return CheckedNativeStagePayloadAdd(
                PipelineCurrentBatchPayloadUpper(input),
                NativeStageAppendedPayloadBytes(plan, node.outputs,
                                                max_morsel_rows));
        }
        case NativeStageKind::SCALAR_BROADCAST: {
            const auto &input = RequireNativeStageDataDependency(plan, node);
            return CheckedNativeStagePayloadAdd(
                PipelineCurrentBatchPayloadUpper(input),
                NativeStageAppendedPayloadBytes(plan, node.outputs,
                                                max_morsel_rows));
        }
        default:
            throw InternalException(
                "native chained current-batch input is not streamable");
        }
    }

    void InitializeGroups(const NativeGroupEncodeStageSpec &group_spec,
                          const NativeGroupUpdateStageSpec &update_spec,
                          const NativeStageNode &group_input) {
        grouped_shape = NativeStageGroupedShape(plan, group_spec, update_spec);
        grouped_distinct_pairs = 0;
        grouped_distinct_payload_upper = 0;
        if (group_spec.key_slots.size() == 1) {
            const auto scalar = NativeStageGroupKeyScalar(
                RequireNativeStageSlotType(plan, group_spec.key_slots[0]));
            const auto fixed = CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(
                    HashPayload(),
                    CheckedNativeStagePayloadAdd(GroupPayload(),
                                                 GroupedPayload())),
                NativeStageGroupedOwnedPayloadUpper(
                    grouped_shape,
                    NumericCast<int64_t>(group_spec.max_groups)));
            if (fixed >= live_budget - prepared_literals) {
                RequireNativeStageLivePayload(
                    CheckedNativeStagePayloadAdd(fixed, prepared_literals),
                    live_budget, "chained single-key admission");
            }
            single_group = plan.aggregate_backend->CreateGroupKeyBounded(
                scalar, NumericCast<int64_t>(group_spec.max_groups),
                NumericCast<int64_t>(graph.Budget().max_string_bytes),
                live_budget - prepared_literals - fixed);
        } else {
            for (auto slot : group_spec.key_slots) {
                const auto physical =
                    RequireNativeStageSlotType(plan, slot).physical_type;
                switch (physical) {
                case NativeStagePhysicalType::INT32:
                    composite_key_scalars.push_back(
                        TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32);
                    break;
                case NativeStagePhysicalType::INT64:
                    composite_key_scalars.push_back(
                        TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64);
                    break;
                case NativeStagePhysicalType::STRING:
                    composite_key_scalars.push_back(
                        TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING);
                    break;
                default:
                    throw InternalException(
                        "native chained composite key carrier is unsupported");
                }
            }
            composite_group_input_payload_upper =
                PipelineLivePayloadUpper(group_input);
        }

        if (!group_spec.representative_payload_slots.empty()) {
            representative_payload_scalars.clear();
            representative_payload_scalars.reserve(
                group_spec.representative_payload_slots.size());
            for (auto slot : group_spec.representative_payload_slots) {
                representative_payload_scalars.push_back(
                    NativeStageRepresentativeScalar(
                        RequireNativeStageSlotType(plan, slot)));
            }
            const auto grouped_max = NativeStageGroupedOwnedPayloadUpper(
                grouped_shape,
                NumericCast<int64_t>(group_spec.max_groups));
            auto external = CheckedNativeStagePayloadAdd(
                HashPayload(), GroupPayload());
            external = CheckedNativeStagePayloadAdd(external, grouped_max);
            external = CheckedNativeStagePayloadAdd(
                external, prepared_literals);
            external = CheckedNativeStagePayloadAdd(
                external, PipelineLivePayloadUpper(group_input));
            if (source_state) {
                external = CheckedNativeStagePayloadAdd(
                    external,
                    NumericCast<int64_t>(
                        source_state->StageCachePayloadBytes()));
            }
            if (external >= live_budget) {
                RequireNativeStageLivePayload(
                    CheckedNativeStagePayloadAdd(external, 1),
                    live_budget,
                    "representative payload state admission");
            }
            const auto validation_mode =
                group_spec.representative_mode ==
                        NativeRepresentativePayloadMode::PROVEN_DETERMINANT
                    ? TQEX_REPRESENTATIVE_PAYLOAD_PROVEN
                    : TQEX_REPRESENTATIVE_PAYLOAD_RUNTIME_EXACT;
            representative_payload =
                plan.aggregate_backend->CreateRepresentativePayload(
                    representative_payload_scalars, validation_mode,
                    NumericCast<int64_t>(group_spec.max_groups),
                    NumericCast<int64_t>(
                        graph.Budget().max_string_bytes),
                    live_budget - external);
            const auto current = RepresentativePayload();
            const auto peak = RepresentativePayload(true);
            if (peak < current ||
                plan.aggregate_backend
                        ->RepresentativePayloadActiveGroupCount(
                            *representative_payload) != 0 ||
                NumericCast<uint64_t>(
                    plan.aggregate_backend
                        ->RepresentativePayloadCurrentStringBytes(
                            *representative_payload)) >
                    graph.Budget().max_string_bytes) {
                throw InternalException(
                    "representative payload initial metrics violate graph bounds");
            }
        }

        vector<tqex_grouped_aggregate_spec> specs;
        for (const auto &aggregate : update_spec.aggregates) {
            tqex_grouped_aggregate_spec spec {};
            spec.kind = NativeStageGroupedKind(aggregate.kind);
            spec.scalar_type =
                aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                    ? TQEX_GROUPED_AGGREGATE_SCALAR_INT64
                    : NativeStageGroupedScalar(RequireNativeStageSlotType(
                          plan, aggregate.input_slot));
            spec.input_index =
                aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                    ? -1
                    : NumericCast<int32_t>(aggregate.input_slot);
            specs.push_back(spec);
        }
        grouped_program = plan.aggregate_backend->CreateGroupedBounded(
            specs,
            std::min<int64_t>(1024,
                              NumericCast<int64_t>(group_spec.max_groups)),
            NumericCast<int64_t>(group_spec.max_groups),
            TQEX_GROUPED_AGGREGATE_SCALAR_INT64);
        RequireLive(0, 0, "chained group state initialization");
    }

    void EnsureCompositeGroup(
        const NativeGroupEncodeStageSpec &group_spec,
        int64_t live_batches) {
        if (composite_group || composite_key_scalars.empty()) {
            return;
        }
        const auto grouped_max = NativeStageGroupedOwnedPayloadUpper(
            grouped_shape, NumericCast<int64_t>(group_spec.max_groups));
        auto external = CheckedNativeStagePayloadAdd(HashPayload(),
                                                     prepared_literals);
        external = CheckedNativeStagePayloadAdd(external, GroupPayload());
        external = CheckedNativeStagePayloadAdd(external,
                                                LookupGroupedPayload());
        external = CheckedNativeStagePayloadAdd(external, grouped_max);
        external = CheckedNativeStagePayloadAdd(
            external, composite_group_input_payload_upper);
        if (live_batches > composite_group_input_payload_upper) {
            external = CheckedNativeStagePayloadAdd(
                external,
                live_batches - composite_group_input_payload_upper);
        }
        if (external >= live_budget) {
            RequireNativeStageLivePayload(
                CheckedNativeStagePayloadAdd(external, 1), live_budget,
                "chained bounded composite admission");
        }
        composite_group =
            plan.aggregate_backend->CreateCompositeGroupKeyBounded(
                composite_key_scalars,
                NumericCast<int64_t>(group_spec.max_groups),
                NumericCast<int64_t>(graph.Budget().max_string_bytes),
                live_budget - external);
        const auto current =
            plan.aggregate_backend->CompositeGroupKeyCurrentPayloadBytes(
                *composite_group);
        const auto peak =
            plan.aggregate_backend->CompositeGroupKeyPeakPayloadBytes(
                *composite_group);
        const auto strings =
            plan.aggregate_backend->CompositeGroupKeyCurrentStringBytes(
                *composite_group);
        if (peak < current || strings < 0 ||
            NumericCast<uint64_t>(strings) >
                graph.Budget().max_string_bytes) {
            throw InternalException(
                "native bounded composite initial metrics violate graph bounds");
        }
        RequireLive(live_batches, 0,
                    "chained bounded composite initialization", true);
    }

    int64_t ActiveGroups() const {
        if (single_group) {
            return plan.aggregate_backend->ActiveGroupCount(*single_group);
        }
        return composite_group
                   ? plan.aggregate_backend->ActiveGroupCount(*composite_group)
                   : 0;
    }

    void UpdateGroups(const NativeGroupEncodeStageSpec &group_spec,
                      const NativeGroupUpdateStageSpec &update_spec,
                      tqex_batch_state *batch,
                      NativeStageResidentSlots &slots, int64_t row_count,
                      int64_t live_batches,
                      bool encode_group_id = true,
                      bool update_aggregates = true) {
        const auto old_group_payload = GroupPayload();
        int32_t group_id_slot = -1;
        int64_t active = 0;
        int64_t batch_with_group_id = live_batches;
        if (encode_group_id) {
            EnsureCompositeGroup(group_spec, live_batches);
            if (single_group) {
                group_id_slot = plan.aggregate_backend->EncodeGroupKeyBatch(
                    *single_group, batch,
                    slots.Require(group_spec.key_slots[0],
                                  "chained group key"));
            } else {
                group_id_slot =
                    plan.aggregate_backend->EncodeCompositeGroupKeyBatch(
                        *composite_group, batch,
                        slots.RequireAll(group_spec.key_slots,
                                         "chained composite group key"));
            }
            slots.Assign(group_spec.group_id_slot, group_id_slot,
                         "chained group id");
            active = ActiveGroups();
            batch_with_group_id = CheckedNativeStagePayloadAdd(
                live_batches, NativeStageAppendedPayloadBytes(
                                  plan, {group_spec.group_id_slot},
                                  row_count));
        } else {
            if ((!single_group && !composite_group) || !grouped_program) {
                throw InternalException(
                    "native chained propagated group update has no initialized group state");
            }
            group_id_slot = slots.Require(
                update_spec.group_id_slot,
                "chained propagated group id");
            active = ActiveGroups();
        }
        if (active < 0 ||
            NumericCast<uint64_t>(active) > group_spec.max_groups) {
            throw InternalException(
                "native chained active groups exceed graph bounds");
        }
        if (encode_group_id && representative_payload) {
            const auto representative_current = RepresentativePayload();
            const auto all_group_current = GroupPayload();
            if (all_group_current < representative_current) {
                throw InternalException(
                    "representative payload exceeds total group payload");
            }
            auto external = CheckedNativeStagePayloadAdd(
                HashPayload(), all_group_current - representative_current);
            external = CheckedNativeStagePayloadAdd(
                external, GroupedPayload());
            external = CheckedNativeStagePayloadAdd(
                external, prepared_literals);
            external = CheckedNativeStagePayloadAdd(
                external, batch_with_group_id);
            if (source_state) {
                external = CheckedNativeStagePayloadAdd(
                    external,
                    NumericCast<int64_t>(
                        source_state->StageCachePayloadBytes()));
            }
            if (external >= live_budget) {
                RequireNativeStageLivePayload(
                    CheckedNativeStagePayloadAdd(external, 1),
                    live_budget, "representative payload capture admission");
            }
            plan.aggregate_backend->CaptureRepresentativePayload(
                *representative_payload, batch, group_id_slot,
                slots.RequireAll(
                    group_spec.representative_payload_slots,
                    "representative payload input"),
                active, live_budget - external);
            const auto representative_active =
                plan.aggregate_backend->RepresentativePayloadActiveGroupCount(
                    *representative_payload);
            const auto representative_strings =
                plan.aggregate_backend
                    ->RepresentativePayloadCurrentStringBytes(
                        *representative_payload);
            if (representative_active != active ||
                representative_strings < 0 ||
                NumericCast<uint64_t>(representative_strings) >
                    graph.Budget().max_string_bytes ||
                RepresentativePayload(true) < RepresentativePayload()) {
                throw InternalException(
                    "representative payload metrics violate group bounds");
            }
        }
        if (encode_group_id && GroupPayload(true) < old_group_payload) {
            throw InternalException(
                "native chained group-key peak is below its prior payload");
        }
        if (composite_group &&
            NumericCast<uint64_t>(
                plan.aggregate_backend->CompositeGroupKeyCurrentStringBytes(
                    *composite_group)) > graph.Budget().max_string_bytes) {
            throw InternalException(
                "native chained composite VARCHAR bytes exceed graph bounds");
        }
        if (encode_group_id) {
            RequireLive(composite_group ? live_batches : batch_with_group_id,
                        0, "chained composite/group encode", true);
        }
        if (!update_aggregates) {
            return;
        }

        const auto old_capacity =
            plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                *grouped_program);
        const auto next_capacity = NativeStageNextGroupedCapacity(
            old_capacity, active,
            NumericCast<int64_t>(group_spec.max_groups));
        const auto reserve_peak = NativeStageGroupedReservePayloadUpper(
            grouped_shape, old_capacity, next_capacity);
        const auto without_grouped = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadAdd(HashPayload(), GroupPayload()),
            CheckedNativeStagePayloadAdd(prepared_literals,
                                         batch_with_group_id));
        const auto without_current_grouped = CheckedNativeStagePayloadAdd(
            without_grouped, LookupGroupedPayload());
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(without_current_grouped, reserve_peak),
            live_budget, "chained grouped reserve");
        plan.aggregate_backend->ReserveGroupedAggregate(*grouped_program,
                                                        active);
        const auto actual_capacity =
            plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                *grouped_program);
        const auto workspace = NativeStageGroupedUpdateWorkspaceUpper(
            grouped_shape, row_count, actual_capacity);
        uint64_t next_distinct_pairs = grouped_distinct_pairs;
        int64_t next_distinct_payload = grouped_distinct_payload_upper;
        if (grouped_shape.distinct_specs > 0) {
            const auto selected =
                plan.aggregate_backend->ExportBatchSelection(batch).size();
            if (selected > update_spec.max_distinct_pairs -
                               std::min<uint64_t>(grouped_distinct_pairs,
                                                  update_spec.max_distinct_pairs)) {
                throw InvalidInputException(
                    "native COUNT_DISTINCT selected-pair cap exceeded");
            }
            next_distinct_pairs += NumericCast<uint64_t>(selected);
            next_distinct_payload = CheckedNativeStagePayloadMultiply(
                NumericCast<int64_t>(next_distinct_pairs),
                CheckedNativeStagePayloadMultiply(
                    grouped_shape.distinct_specs, 64));
        }
        RequireLive(batch_with_group_id,
                    CheckedNativeStagePayloadAdd(
                        workspace,
                        next_distinct_payload -
                            grouped_distinct_payload_upper),
                    "chained grouped update workspace");
        vector<tqex_grouped_aggregate_batch_input> grouped_inputs;
        unordered_set<int32_t> incompatible_inputs;
        for (const auto &aggregate : update_spec.aggregates) {
            const auto input =
                aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                    ? -1
                    : NumericCast<int32_t>(aggregate.input_slot);
            RecordGroupedUpdateInput(
                grouped_inputs, incompatible_inputs, input,
                input < 0 ? -1
                          : slots.Require(aggregate.input_slot,
                                          "chained aggregate input"),
                NativeStageGroupedKind(aggregate.kind));
        }
        ApplyGroupedUpdateInputs(
            *plan.aggregate_backend, *grouped_program, batch, group_id_slot,
            grouped_inputs, incompatible_inputs,
            plan.grouped_update_many_policy);
        grouped_distinct_pairs = next_distinct_pairs;
        grouped_distinct_payload_upper = next_distinct_payload;
    }

    void FinalizeNestedGroups(
        const NativeGroupEncodeStageSpec &inner_group_spec,
        const NativeGroupUpdateStageSpec &inner_update_spec,
        const NativeGroupEncodeStageSpec &outer_group_spec,
        const NativeGroupUpdateStageSpec &outer_update_spec,
        const NativeFinalOrderStageSpec &order_spec,
        const NativeFinalProjectStageSpec &project_spec) {
        struct MaterializedColumn {
            NativeSlotId slot;
            idx_t aggregate_index;
            bool int32_carrier;
            vector<int32_t> int32_values;
            vector<int64_t> int64_values;
            vector<uint8_t> validity;
            bool all_valid = true;
        };

        vector<NativeSlotId> materialized_slots;
        materialized_slots.insert(materialized_slots.end(),
                                  outer_group_spec.key_slots.begin(),
                                  outer_group_spec.key_slots.end());
        for (const auto &aggregate : outer_update_spec.aggregates) {
            if (aggregate.kind != NativeStageAggregateKind::COUNT_STAR &&
                std::find(materialized_slots.begin(),
                          materialized_slots.end(), aggregate.input_slot) ==
                    materialized_slots.end()) {
                materialized_slots.push_back(aggregate.input_slot);
            }
        }
        vector<MaterializedColumn> columns;
        for (auto slot : materialized_slots) {
            optional_idx inner_aggregate_index;
            for (idx_t index = 0; index < inner_update_spec.aggregates.size();
                 ++index) {
                if (inner_update_spec.aggregates[index].output_slot == slot) {
                    inner_aggregate_index = index;
                    break;
                }
            }
            if (!inner_aggregate_index.IsValid()) {
                throw InvalidInputException(
                    "native nested grouped materialization requires outer inputs to reference inner aggregate results");
            }
            const auto &type = RequireNativeStageSlotType(plan, slot);
            if (type.physical_type != NativeStagePhysicalType::INT32 &&
                type.physical_type != NativeStagePhysicalType::INT64) {
                throw InvalidInputException(
                    "native nested grouped materialization supports INT32/INT64 results only");
            }
            MaterializedColumn column;
            column.slot = slot;
            column.aggregate_index = inner_aggregate_index.GetIndex();
            column.int32_carrier =
                type.physical_type == NativeStagePhysicalType::INT32;
            columns.push_back(std::move(column));
        }

        const auto inner_active = ActiveGroups();
        const auto outer_shape = NativeStageGroupedShape(
            plan, outer_group_spec, outer_update_spec);
        const auto outer_max_groups =
            NumericCast<int64_t>(outer_group_spec.max_groups);
        const auto window_rows = std::min<int64_t>(
            std::min<int64_t>(max_morsel_rows, STANDARD_VECTOR_SIZE),
            inner_active);
        const auto window_batch_upper = NativeStageScanPayloadUpper(
            plan, materialized_slots, window_rows, 0);
        const auto window_group_id_upper = NativeStageAppendedPayloadBytes(
            plan, {outer_group_spec.group_id_slot}, window_rows);
        const auto outer_grouped_max = NativeStageGroupedOwnedPayloadUpper(
            outer_shape, outer_max_groups);
        const auto outer_update_max = NativeStageGroupedUpdateWorkspaceUpper(
            outer_shape, window_rows, outer_max_groups);
        const auto outer_reserve_max = NativeStageGroupedReservePayloadUpper(
            outer_shape, 0, outer_max_groups);
        auto fixed_without_outer_group = CheckedNativeStagePayloadAdd(
            GroupPayload(), GroupedPayload());
        fixed_without_outer_group = CheckedNativeStagePayloadAdd(
            fixed_without_outer_group, prepared_literals);
        fixed_without_outer_group = CheckedNativeStagePayloadAdd(
            fixed_without_outer_group, outer_grouped_max);
        fixed_without_outer_group = CheckedNativeStagePayloadAdd(
            fixed_without_outer_group, window_batch_upper);
        fixed_without_outer_group = CheckedNativeStagePayloadAdd(
            fixed_without_outer_group, window_group_id_upper);
        fixed_without_outer_group = CheckedNativeStagePayloadAdd(
            fixed_without_outer_group,
            std::max(outer_update_max, outer_reserve_max));
        if (fixed_without_outer_group >= live_budget) {
            RequireNativeStageLivePayload(
                CheckedNativeStagePayloadAdd(fixed_without_outer_group, 1),
                live_budget, "nested outer group admission");
        }
        const auto &outer_key_type = RequireNativeStageSlotType(
            plan, outer_group_spec.key_slots[0]);
        if (outer_key_type.nullable) {
            throw InvalidInputException(
                "native nested grouped materialization requires a non-null outer key");
        }
        auto outer_group = plan.aggregate_backend->CreateGroupKeyBounded(
            NativeStageGroupKeyScalar(outer_key_type), outer_max_groups,
            NumericCast<int64_t>(graph.Budget().max_string_bytes),
            live_budget - fixed_without_outer_group);

        vector<tqex_grouped_aggregate_spec> outer_specs;
        for (const auto &aggregate : outer_update_spec.aggregates) {
            tqex_grouped_aggregate_spec spec {};
            spec.kind = NativeStageGroupedKind(aggregate.kind);
            spec.scalar_type =
                aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                    ? TQEX_GROUPED_AGGREGATE_SCALAR_INT64
                    : NativeStageGroupedScalar(RequireNativeStageSlotType(
                          plan, aggregate.input_slot));
            spec.input_index =
                aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                    ? -1
                    : NumericCast<int32_t>(aggregate.input_slot);
            outer_specs.push_back(spec);
        }
        auto outer_grouped = plan.aggregate_backend->CreateGroupedBounded(
            outer_specs,
            std::min<int64_t>(1024, outer_max_groups), outer_max_groups,
            TQEX_GROUPED_AGGREGATE_SCALAR_INT64);

        for (int64_t base = 0; base < inner_active;
             base += std::max<int64_t>(window_rows, 1)) {
            const auto count = std::min(window_rows, inner_active - base);
            vector<int64_t> inner_ids(NumericCast<idx_t>(count));
            std::iota(inner_ids.begin(), inner_ids.end(), base);
            auto inner_results = plan.aggregate_backend->FinalizeGroupedSelected(
                *grouped_program, inner_ids);
            if (inner_results.size() !=
                inner_update_spec.aggregates.size() * inner_ids.size()) {
                throw InternalException(
                    "native nested inner aggregate materialization arity differs");
            }
            for (auto &column : columns) {
                column.int32_values.clear();
                column.int64_values.clear();
                column.validity.assign(NumericCast<idx_t>(count), 1);
                column.all_valid = true;
                if (column.int32_carrier) {
                    column.int32_values.resize(NumericCast<idx_t>(count));
                } else {
                    column.int64_values.resize(NumericCast<idx_t>(count));
                }
                for (idx_t row = 0; row < NumericCast<idx_t>(count); ++row) {
                    const auto &result = inner_results[
                        column.aggregate_index * NumericCast<idx_t>(count) +
                        row];
                    if (result.spec_index !=
                            NumericCast<int32_t>(column.aggregate_index) ||
                        result.group_index != inner_ids[row] ||
                        result.value_kind !=
                            TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64) {
                        throw InternalException(
                            "native nested inner aggregate result identity or carrier differs");
                    }
                    if (result.is_null) {
                        column.validity[row] = 0;
                        column.all_valid = false;
                        continue;
                    }
                    if (column.int32_carrier) {
                        column.int32_values[row] =
                            NumericCast<int32_t>(result.int64_value);
                    } else {
                        column.int64_values[row] = result.int64_value;
                    }
                }
            }

            NativeBatchGuard batch(plan.aggregate_backend,
                                   NumericCast<idx_t>(count));
            NativeStageResidentSlots resident_slots(graph);
            for (auto &column : columns) {
                const auto data =
                    column.int32_carrier
                        ? static_cast<const void *>(column.int32_values.data())
                        : static_cast<const void *>(column.int64_values.data());
                const auto batch_slot = plan.aggregate_backend->AddBatchColumn(
                    batch.Get(), data,
                    column.int32_carrier ? TQEX_BATCH_SCALAR_INT32
                                         : TQEX_BATCH_SCALAR_INT64,
                    column.all_valid ? nullptr : column.validity.data());
                resident_slots.Assign(column.slot, batch_slot,
                                      "nested materialized aggregate");
            }
            const auto outer_group_id_slot =
                plan.aggregate_backend->EncodeGroupKeyBatch(
                    *outer_group, batch.Get(),
                    resident_slots.Require(outer_group_spec.key_slots[0],
                                           "nested outer group key"));
            resident_slots.Assign(outer_group_spec.group_id_slot,
                                  outer_group_id_slot,
                                  "nested outer group id");
            const auto outer_active =
                plan.aggregate_backend->ActiveGroupCount(*outer_group);
            if (outer_active < 0 || outer_active > outer_max_groups) {
                throw InternalException(
                    "native nested outer active groups exceed graph bounds");
            }
            const auto old_capacity =
                plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                    *outer_grouped);
            const auto next_capacity = NativeStageNextGroupedCapacity(
                old_capacity, outer_active, outer_max_groups);
            auto requested = CheckedNativeStagePayloadAdd(
                GroupPayload(), GroupedPayload());
            requested = CheckedNativeStagePayloadAdd(requested,
                                                      prepared_literals);
            requested = CheckedNativeStagePayloadAdd(
                requested,
                plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                    *outer_group));
            requested = CheckedNativeStagePayloadAdd(
                requested, NativeStageGroupedReservePayloadUpper(
                               outer_shape, old_capacity, next_capacity));
            requested = CheckedNativeStagePayloadAdd(
                requested, NativeStageScanPayloadUpper(
                               plan, materialized_slots, count, 0));
            requested = CheckedNativeStagePayloadAdd(
                requested, NativeStageAppendedPayloadBytes(
                               plan, {outer_group_spec.group_id_slot}, count));
            RequireNativeStageLivePayload(
                requested, live_budget, "nested outer grouped reserve");
            plan.aggregate_backend->ReserveGroupedAggregate(*outer_grouped,
                                                            outer_active);
            const auto capacity =
                plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                    *outer_grouped);
            auto update_requested = CheckedNativeStagePayloadAdd(
                GroupPayload(), GroupedPayload());
            update_requested = CheckedNativeStagePayloadAdd(
                update_requested, prepared_literals);
            update_requested = CheckedNativeStagePayloadAdd(
                update_requested,
                plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                    *outer_group));
            update_requested = CheckedNativeStagePayloadAdd(
                update_requested,
                NativeStageGroupedOwnedPayloadUpper(outer_shape, capacity));
            update_requested = CheckedNativeStagePayloadAdd(
                update_requested,
                NativeStageScanPayloadUpper(plan, materialized_slots, count,
                                            0));
            update_requested = CheckedNativeStagePayloadAdd(
                update_requested, NativeStageAppendedPayloadBytes(
                                      plan,
                                      {outer_group_spec.group_id_slot}, count));
            update_requested = CheckedNativeStagePayloadAdd(
                update_requested, NativeStageGroupedUpdateWorkspaceUpper(
                                      outer_shape, count, capacity));
            RequireNativeStageLivePayload(
                update_requested, live_budget,
                "nested outer grouped update");
            vector<tqex_grouped_aggregate_batch_input> grouped_inputs;
            unordered_set<int32_t> incompatible_inputs;
            for (const auto &aggregate : outer_update_spec.aggregates) {
                const auto input =
                    aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                        ? -1
                        : NumericCast<int32_t>(aggregate.input_slot);
                RecordGroupedUpdateInput(
                    grouped_inputs, incompatible_inputs, input,
                    input < 0
                        ? -1
                        : resident_slots.Require(
                              aggregate.input_slot,
                              "nested outer aggregate input"),
                    NativeStageGroupedKind(aggregate.kind));
            }
            ApplyGroupedUpdateInputs(
                *plan.aggregate_backend, *outer_grouped, batch.Get(),
                outer_group_id_slot, grouped_inputs, incompatible_inputs,
                plan.grouped_update_many_policy);
        }

        const auto outer_active =
            plan.aggregate_backend->ActiveGroupCount(*outer_group);
        const auto limit = order_spec.limit < 0 ? outer_active
                                                : order_spec.limit;
        vector<tqex_grouped_order_key_spec> native_order_keys;
        for (const auto &key : order_spec.keys) {
            optional_idx aggregate_index;
            for (idx_t index = 0; index < outer_update_spec.aggregates.size();
                 ++index) {
                if (outer_update_spec.aggregates[index].output_slot ==
                    key.slot) {
                    aggregate_index = index;
                    break;
                }
            }
            if (!aggregate_index.IsValid()) {
                throw InvalidInputException(
                    "native nested FINAL_ORDER keys must be aggregate-backed; planner may add hidden MIN/MAX group-key tie breaks");
            }
            tqex_grouped_order_key_spec native_key {};
            native_key.aggregate_index =
                NumericCast<int32_t>(aggregate_index.GetIndex());
            native_key.descending = key.descending ? 1 : 0;
            native_key.nulls_first = key.nulls_first ? 1 : 0;
            native_order_keys.push_back(native_key);
        }
        const auto order_workspace =
            plan.aggregate_backend->EstimateGroupedOrderedTopNWorkspace(
                *outer_grouped, native_order_keys, outer_active, limit,
                NumericCast<int64_t>(order_spec.offset));
        auto fixed_for_order = CheckedNativeStagePayloadAdd(
            GroupPayload(), GroupedPayload());
        fixed_for_order = CheckedNativeStagePayloadAdd(fixed_for_order,
                                                       prepared_literals);
        fixed_for_order = CheckedNativeStagePayloadAdd(
            fixed_for_order,
            plan.aggregate_backend->GroupKeyCurrentPayloadBytes(*outer_group));
        fixed_for_order = CheckedNativeStagePayloadAdd(
            fixed_for_order, NativeStageGroupedOwnedPayloadUpper(
                                 outer_shape,
                                 plan.aggregate_backend
                                     ->AllocatedGroupedAggregateCapacity(
                                         *outer_grouped)));
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(fixed_for_order, order_workspace),
            live_budget, "nested outer ordered Top-N");
        auto selected = plan.aggregate_backend->SelectGroupedOrderedTopN(
            *outer_grouped, native_order_keys, outer_active, limit,
            NumericCast<int64_t>(order_spec.offset),
            live_budget - fixed_for_order);
        if (selected.size() > graph.Budget().max_final_rows ||
            selected.size() > STANDARD_VECTOR_SIZE) {
            throw InternalException(
                "native nested selected output exceeds one DuckDB vector");
        }
        auto outer_results = plan.aggregate_backend->FinalizeGroupedSelected(
            *outer_grouped, selected);
        auto outer_keys = ExportSelectedDenseNumericKeys(
            *plan.aggregate_backend, *outer_group, selected,
            NumericCast<idx_t>(outer_active));
        if (project_spec.input_slots.size() != chunk.ColumnCount() ||
            plan.types.size() != chunk.ColumnCount()) {
            throw InternalException(
                "native nested final projection arity differs");
        }
        chunk.SetCardinality(selected.size());
        for (idx_t output = 0; output < project_spec.input_slots.size();
             ++output) {
            const auto slot = project_spec.input_slots[output];
            optional_idx aggregate_index;
            for (idx_t index = 0; index < outer_update_spec.aggregates.size();
                 ++index) {
                if (outer_update_spec.aggregates[index].output_slot == slot) {
                    aggregate_index = index;
                    break;
                }
            }
            for (idx_t row = 0; row < selected.size(); ++row) {
                if (slot == outer_group_spec.key_slots[0]) {
                    chunk.SetValue(output, row,
                                   GroupedKeyValue(plan.types[output],
                                                   outer_keys[row]));
                } else if (aggregate_index.IsValid()) {
                    const auto &result = outer_results[
                        aggregate_index.GetIndex() * selected.size() + row];
                    chunk.SetValue(
                        output, row,
                        NativeStageGroupedResultValue(plan.types[output],
                                                      result));
                } else {
                    throw InternalException(
                        "native nested final projection input is unavailable");
                }
            }
        }
    }

    vector<int64_t> SelectCompositeGroupComponentOrder(
        const NativeGroupEncodeStageSpec &group_spec,
        const NativeFinalOrderStageSpec &order_spec, int64_t active) {
        if (!composite_group || active < 0 ||
            NumericCast<uint64_t>(active) > graph.Budget().max_final_rows ||
            active > NumericCast<int64_t>(STANDARD_VECTOR_SIZE) ||
            order_spec.keys.empty() || order_spec.keys.size() > 8) {
            throw InvalidInputException(
                "native chained composite component ordering exceeds its bounded contract");
        }
        vector<idx_t> component_indices;
        component_indices.reserve(order_spec.keys.size());
        for (const auto &order_key : order_spec.keys) {
            optional_idx component;
            for (idx_t index = 0; index < group_spec.key_slots.size();
                 ++index) {
                if (group_spec.key_slots[index] == order_key.slot) {
                    component = index;
                    break;
                }
            }
            if (!component.IsValid()) {
                throw InvalidInputException(
                    "native chained composite component order keys must all be group-key slots");
            }
            component_indices.push_back(component.GetIndex());
        }
        vector<int64_t> dense_ids(NumericCast<idx_t>(active));
        std::iota(dense_ids.begin(), dense_ids.end(), int64_t(0));
        if (dense_ids.empty()) {
            return dense_ids;
        }

        const auto sort_payload = CheckedNativeStagePayloadAdd(
            ProjectedBatchPayloadUpper(
                [&]() {
                    vector<NativeSlotId> slots;
                    for (const auto &key : order_spec.keys) {
                        slots.push_back(key.slot);
                    }
                    return slots;
                }(),
                active),
            CheckedNativeStagePayloadMultiply(active, 256));
        RequireLive(0, sort_payload,
                    "chained composite component stable order");

        NativeSelectedVarcharByteBudget varchar_budget(
            NumericCast<int64_t>(graph.Budget().max_string_bytes));
        vector<NativeDenseCompositeComponent> components;
        components.reserve(component_indices.size());
        for (auto component_index : component_indices) {
            components.push_back(
                plan.aggregate_backend->ExportSelectedDenseCompositeComponent(
                    *composite_group,
                    NumericCast<int32_t>(component_index), dense_ids,
                    varchar_budget));
        }
        NativeBatchGuard sort_batch(plan.aggregate_backend,
                                    NumericCast<idx_t>(active));
        vector<vector<int32_t>> int32_columns;
        int32_columns.reserve(components.size());
        vector<tqex_sort_batch_key_spec> sort_keys;
        sort_keys.reserve(order_spec.keys.size());
        for (idx_t order_index = 0; order_index < order_spec.keys.size();
             ++order_index) {
            const auto component_index = component_indices[order_index];
            const auto &component = components[order_index];
            const auto &type = RequireNativeStageSlotType(
                plan, group_spec.key_slots[component_index]);
            if (component.validity.size() != dense_ids.size() ||
                component.dense_ids != dense_ids) {
                throw InternalException(
                    "native chained composite component export is inconsistent");
            }
            int32_t batch_slot = -1;
            int32_t sort_scalar = 0;
            if (type.physical_type == NativeStagePhysicalType::STRING) {
                if (component.offsets.size() != dense_ids.size() + 1 ||
                    component.offsets.back() !=
                        NumericCast<int64_t>(component.bytes.size())) {
                    throw InternalException(
                        "native chained composite VARCHAR order component is incomplete");
                }
                batch_slot = plan.aggregate_backend->AddBatchStringColumn(
                    sort_batch.Get(), component.offsets.data(),
                    component.bytes.empty() ? nullptr
                                            : component.bytes.data(),
                    NumericCast<int64_t>(component.bytes.size()),
                    component.validity.data(), nullptr);
                sort_scalar = TQEX_SORT_SCALAR_STRING;
            } else if (type.physical_type ==
                       NativeStagePhysicalType::INT64) {
                if (component.values.size() != dense_ids.size()) {
                    throw InternalException(
                        "native chained composite INT64 order component is incomplete");
                }
                batch_slot = plan.aggregate_backend->AddBatchColumn(
                    sort_batch.Get(), component.values.data(),
                    TQEX_BATCH_SCALAR_INT64, component.validity.data());
                sort_scalar = TQEX_SORT_SCALAR_INT64;
            } else if (type.physical_type ==
                       NativeStagePhysicalType::INT32) {
                if (component.values.size() != dense_ids.size()) {
                    throw InternalException(
                        "native chained composite INT32 order component is incomplete");
                }
                int32_columns.emplace_back(component.values.size());
                auto &values = int32_columns.back();
                for (idx_t row = 0; row < component.values.size(); ++row) {
                    values[row] = NumericCast<int32_t>(
                        component.values[row]);
                }
                batch_slot = plan.aggregate_backend->AddBatchColumn(
                    sort_batch.Get(), values.data(),
                    TQEX_BATCH_SCALAR_INT32, component.validity.data());
                sort_scalar = TQEX_SORT_SCALAR_INT32;
            } else {
                throw InvalidInputException(
                    "native chained composite order component type is unsupported");
            }
            tqex_sort_batch_key_spec sort_key {};
            sort_key.slot = batch_slot;
            sort_key.scalar_type = sort_scalar;
            sort_key.descending = order_spec.keys[order_index].descending;
            sort_key.nulls_first = order_spec.keys[order_index].nulls_first;
            sort_keys.push_back(sort_key);
        }
        auto positions = plan.aggregate_backend->SortRowIndicesBatch(
            sort_batch.Get(), sort_keys, -1, 0);
        if (positions.size() != dense_ids.size()) {
            throw InternalException(
                "native chained composite component sort is incomplete");
        }
        vector<int64_t> selected;
        selected.reserve(positions.size());
        for (auto position : positions) {
            if (position < 0 || position >= active) {
                throw InternalException(
                    "native chained composite component sort position is out of range");
            }
            selected.push_back(dense_ids[NumericCast<idx_t>(position)]);
        }
        return selected;
    }

    vector<int64_t> SelectSingleStringGroupMixedOrder(
        const NativeGroupEncodeStageSpec &group_spec,
        const NativeGroupUpdateStageSpec &update_spec,
        const NativeFinalOrderStageSpec &order_spec, int64_t active) {
        if (!single_group || group_spec.key_slots.size() != 1 ||
            RequireNativeStageSlotType(plan, group_spec.key_slots[0])
                    .physical_type != NativeStagePhysicalType::STRING ||
            order_spec.limit < 0 || order_spec.keys.empty()) {
            throw InvalidInputException(
                "native mixed grouped order requires one VARCHAR group key and a bounded window");
        }
        vector<int64_t> dense_ids(NumericCast<idx_t>(active));
        std::iota(dense_ids.begin(), dense_ids.end(), int64_t(0));
        auto results = plan.aggregate_backend->FinalizeGroupedSelected(
            *grouped_program, dense_ids);
        if (results.size() !=
            update_spec.aggregates.size() * dense_ids.size()) {
            throw InternalException(
                "native mixed grouped order aggregate export is incomplete");
        }
        NativeSelectedVarcharByteBudget varchar_budget(
            NumericCast<int64_t>(graph.Budget().max_string_bytes));
        const auto null_group_id =
            plan.aggregate_backend->NullGroupId(*single_group);
        auto string_keys = ExportSelectedDenseStringKeys(
            *plan.aggregate_backend, *single_group, dense_ids,
            NumericCast<idx_t>(active), null_group_id, varchar_budget);
        vector<uint8_t> string_validity(NumericCast<idx_t>(active), 1);
        if (null_group_id >= 0 && null_group_id < active) {
            string_validity[NumericCast<idx_t>(null_group_id)] = 0;
        }
        NativeBatchGuard sort_batch(plan.aggregate_backend,
                                    NumericCast<idx_t>(active));
        vector<vector<int64_t>> aggregate_values;
        vector<vector<uint8_t>> aggregate_validity;
        vector<tqex_sort_batch_key_spec> native_keys;
        aggregate_values.reserve(order_spec.keys.size());
        aggregate_validity.reserve(order_spec.keys.size());
        native_keys.reserve(order_spec.keys.size());
        for (const auto &key : order_spec.keys) {
            tqex_sort_batch_key_spec native_key {};
            if (key.slot == group_spec.key_slots[0]) {
                native_key.slot = plan.aggregate_backend->AddBatchStringColumn(
                    sort_batch.Get(), string_keys.offsets.data(),
                    string_keys.bytes.empty() ? nullptr
                                              : string_keys.bytes.data(),
                    NumericCast<int64_t>(string_keys.bytes.size()),
                    string_validity.data(), nullptr);
                native_key.scalar_type = TQEX_SORT_SCALAR_STRING;
            } else {
                optional_idx aggregate_index;
                for (idx_t index = 0;
                     index < update_spec.aggregates.size(); ++index) {
                    if (update_spec.aggregates[index].output_slot == key.slot) {
                        aggregate_index = index;
                        break;
                    }
                }
                if (!aggregate_index.IsValid()) {
                    throw InvalidInputException(
                        "native mixed grouped order key is not group- or aggregate-backed");
                }
                aggregate_values.emplace_back(NumericCast<idx_t>(active));
                aggregate_validity.emplace_back(NumericCast<idx_t>(active));
                auto &values = aggregate_values.back();
                auto &validity = aggregate_validity.back();
                for (idx_t row = 0; row < dense_ids.size(); ++row) {
                    const auto &result = results[
                        aggregate_index.GetIndex() * dense_ids.size() + row];
                    if (result.spec_index != NumericCast<int32_t>(
                                                 aggregate_index.GetIndex()) ||
                        result.group_index != dense_ids[row] ||
                        (!result.is_null &&
                         result.value_kind !=
                             TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64)) {
                        throw InternalException(
                            "native mixed grouped order aggregate result is invalid");
                    }
                    validity[row] = result.is_null ? 0 : 1;
                    values[row] = result.is_null ? 0 : result.int64_value;
                }
                native_key.slot = plan.aggregate_backend->AddBatchColumn(
                    sort_batch.Get(), values.data(),
                    TQEX_BATCH_SCALAR_INT64, validity.data());
                native_key.scalar_type = TQEX_SORT_SCALAR_INT64;
            }
            native_key.descending = key.descending ? 1 : 0;
            native_key.nulls_first = key.nulls_first ? 1 : 0;
            native_keys.push_back(native_key);
        }
        auto positions = plan.aggregate_backend->SortRowIndicesBatch(
            sort_batch.Get(), native_keys, order_spec.limit,
            NumericCast<int64_t>(order_spec.offset));
        vector<int64_t> selected;
        selected.reserve(positions.size());
        for (auto position : positions) {
            if (position < 0 || position >= active) {
                throw InternalException(
                    "native mixed grouped order returned an invalid position");
            }
            selected.push_back(dense_ids[NumericCast<idx_t>(position)]);
        }
        return selected;
    }

    vector<int64_t> SelectCompositeMixedOrder(
        const NativeGroupEncodeStageSpec &group_spec,
        const NativeGroupUpdateStageSpec &update_spec,
        const NativeFinalOrderStageSpec &order_spec, int64_t active) {
        if (!composite_group || group_spec.key_slots.size() < 2 ||
            order_spec.keys.empty()) {
            throw InvalidInputException(
                "native composite mixed order requires a composite group state");
        }
        vector<int64_t> dense_ids(NumericCast<idx_t>(active));
        std::iota(dense_ids.begin(), dense_ids.end(), int64_t(0));
        auto aggregate_results =
            plan.aggregate_backend->FinalizeGroupedSelected(
                *grouped_program, dense_ids);
        if (aggregate_results.size() !=
            update_spec.aggregates.size() * dense_ids.size()) {
            throw InternalException(
                "native composite mixed order aggregate export is incomplete");
        }
        NativeSelectedVarcharByteBudget varchar_budget(
            NumericCast<int64_t>(graph.Budget().max_string_bytes));
        NativeBatchGuard sort_batch(plan.aggregate_backend,
                                    NumericCast<idx_t>(active));
        vector<NativeDenseCompositeComponent> components;
        vector<vector<int64_t>> aggregate_values;
        vector<vector<uint8_t>> aggregate_validity;
        vector<vector<int32_t>> int32_values;
        vector<tqex_sort_batch_key_spec> native_keys;
        components.reserve(order_spec.keys.size());
        aggregate_values.reserve(order_spec.keys.size());
        aggregate_validity.reserve(order_spec.keys.size());
        int32_values.reserve(order_spec.keys.size());
        for (const auto &key : order_spec.keys) {
            optional_idx aggregate_index;
            optional_idx component_index;
            for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
                if (update_spec.aggregates[index].output_slot == key.slot) {
                    aggregate_index = index;
                    break;
                }
            }
            for (idx_t index = 0; index < group_spec.key_slots.size(); ++index) {
                if (group_spec.key_slots[index] == key.slot) {
                    component_index = index;
                    break;
                }
            }
            tqex_sort_batch_key_spec native_key {};
            if (aggregate_index.IsValid()) {
                aggregate_values.emplace_back(NumericCast<idx_t>(active));
                aggregate_validity.emplace_back(NumericCast<idx_t>(active));
                auto &values = aggregate_values.back();
                auto &validity = aggregate_validity.back();
                for (idx_t row = 0; row < dense_ids.size(); ++row) {
                    const auto &result = aggregate_results[
                        aggregate_index.GetIndex() * dense_ids.size() + row];
                    if (result.spec_index != NumericCast<int32_t>(
                                                 aggregate_index.GetIndex()) ||
                        result.group_index != dense_ids[row] ||
                        (!result.is_null &&
                         result.value_kind !=
                             TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64)) {
                        throw InternalException(
                            "native composite mixed order aggregate result is invalid");
                    }
                    validity[row] = result.is_null ? 0 : 1;
                    values[row] = result.is_null ? 0 : result.int64_value;
                }
                native_key.slot = plan.aggregate_backend->AddBatchColumn(
                    sort_batch.Get(), values.data(), TQEX_BATCH_SCALAR_INT64,
                    validity.data());
                native_key.scalar_type = TQEX_SORT_SCALAR_INT64;
            } else if (component_index.IsValid()) {
                components.push_back(
                    ExportSelectedDenseCompositeComponentPaged(
                        *plan.aggregate_backend, *composite_group,
                        NumericCast<int32_t>(component_index.GetIndex()),
                        dense_ids, varchar_budget));
                const auto &component = components.back();
                const auto &type = RequireNativeStageSlotType(
                    plan, group_spec.key_slots[component_index.GetIndex()]);
                if (component.dense_ids != dense_ids ||
                    component.validity.size() != dense_ids.size()) {
                    throw InternalException(
                        "native composite mixed order key export is inconsistent");
                }
                if (type.physical_type == NativeStagePhysicalType::STRING) {
                    native_key.slot =
                        plan.aggregate_backend->AddBatchStringColumn(
                            sort_batch.Get(), component.offsets.data(),
                            component.bytes.empty() ? nullptr
                                                    : component.bytes.data(),
                            NumericCast<int64_t>(component.bytes.size()),
                            component.validity.data(), nullptr);
                    native_key.scalar_type = TQEX_SORT_SCALAR_STRING;
                } else if (type.physical_type ==
                           NativeStagePhysicalType::INT64) {
                    native_key.slot = plan.aggregate_backend->AddBatchColumn(
                        sort_batch.Get(), component.values.data(),
                        TQEX_BATCH_SCALAR_INT64,
                        component.validity.data());
                    native_key.scalar_type = TQEX_SORT_SCALAR_INT64;
                } else if (type.physical_type ==
                           NativeStagePhysicalType::INT32) {
                    int32_values.emplace_back(component.values.size());
                    for (idx_t row = 0; row < component.values.size(); ++row) {
                        int32_values.back()[row] =
                            NumericCast<int32_t>(component.values[row]);
                    }
                    native_key.slot = plan.aggregate_backend->AddBatchColumn(
                        sort_batch.Get(), int32_values.back().data(),
                        TQEX_BATCH_SCALAR_INT32,
                        component.validity.data());
                    native_key.scalar_type = TQEX_SORT_SCALAR_INT32;
                } else {
                    throw InvalidInputException(
                        "native composite mixed order group component type is unsupported");
                }
            } else {
                throw InvalidInputException(
                    "native composite mixed order key is not group- or aggregate-backed");
            }
            native_key.descending = key.descending ? 1 : 0;
            native_key.nulls_first = key.nulls_first ? 1 : 0;
            native_keys.push_back(native_key);
        }
        auto positions = plan.aggregate_backend->SortRowIndicesBatch(
            sort_batch.Get(), native_keys, order_spec.limit,
            NumericCast<int64_t>(order_spec.offset));
        vector<int64_t> selected;
        selected.reserve(positions.size());
        for (auto position : positions) {
            if (position < 0 || position >= active) {
                throw InternalException(
                    "native composite mixed order returned an invalid position");
            }
            selected.push_back(dense_ids[NumericCast<idx_t>(position)]);
        }
        return selected;
    }

    void FinalizeOutput(const NativeGroupEncodeStageSpec &group_spec,
                        const NativeGroupUpdateStageSpec &update_spec,
                        const NativeFinalOrderStageSpec &order_spec,
                        const NativeFinalProjectStageSpec &project_spec,
                        const hugeint_t *having_threshold = nullptr) {
        if (representative_payload &&
            !representative_validation_finalized) {
            plan.aggregate_backend
                ->FinalizeRepresentativePayloadValidation(
                    *representative_payload);
            representative_validation_finalized = true;
        }
        const auto active = ActiveGroups();
        const auto limit = order_spec.limit < 0 ? active : order_spec.limit;
        vector<int64_t> selected;
        vector<tqex_grouped_order_key_spec> aggregate_order_keys;
        bool all_aggregate = true;
        optional_idx seen_count_aggregate_index;
        for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
            if (update_spec.aggregates[index].kind ==
                NativeStageAggregateKind::COUNT_STAR) {
                seen_count_aggregate_index = index;
                break;
            }
        }
        const auto filter_seen_groups = [&](const vector<int64_t> &candidates) {
            if (!seen_count_aggregate_index.IsValid() ||
                candidates.empty()) {
                return candidates;
            }
            const auto candidate_results =
                plan.aggregate_backend->FinalizeGroupedSelected(
                    *grouped_program, candidates);
            if (candidate_results.size() !=
                update_spec.aggregates.size() * candidates.size()) {
                throw InternalException(
                    "native seen-group marker result arity differs");
            }
            vector<int64_t> visible;
            visible.reserve(candidates.size());
            const auto result_base =
                seen_count_aggregate_index.GetIndex() * candidates.size();
            for (idx_t row = 0; row < candidates.size(); ++row) {
                const auto &count = candidate_results[result_base + row];
                if (count.spec_index != NumericCast<int32_t>(
                                            seen_count_aggregate_index
                                                .GetIndex()) ||
                    count.group_index != candidates[row] || count.is_null ||
                    count.value_kind !=
                        TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64 ||
                    count.int64_value < 0) {
                    throw InternalException(
                        "native seen-group COUNT marker is invalid");
                }
                if (count.int64_value > 0) {
                    visible.push_back(candidates[row]);
                }
            }
            return visible;
        };
        for (const auto &key : order_spec.keys) {
            optional_idx aggregate_index;
            for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
                if (update_spec.aggregates[index].output_slot == key.slot) {
                    aggregate_index = index;
                    break;
                }
            }
            if (!aggregate_index.IsValid()) {
                all_aggregate = false;
                break;
            }
            tqex_grouped_order_key_spec native_key {};
            native_key.aggregate_index =
                NumericCast<int32_t>(aggregate_index.GetIndex());
            native_key.descending = key.descending ? 1 : 0;
            native_key.nulls_first = key.nulls_first ? 1 : 0;
            aggregate_order_keys.push_back(native_key);
        }
        if (all_aggregate) {
            const auto ordered_limit = having_threshold ? active : limit;
            const auto ordered_offset =
                having_threshold ? 0 : NumericCast<int64_t>(order_spec.offset);
            const auto workspace =
                plan.aggregate_backend->EstimateGroupedOrderedTopNWorkspace(
                    *grouped_program, aggregate_order_keys, active,
                    ordered_limit, ordered_offset);
            RequireLive(0, workspace, "chained grouped ordered Top-N");
            const auto fixed = CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(HashPayload(), GroupPayload()),
                CheckedNativeStagePayloadAdd(GroupedPayload(),
                                             prepared_literals));
            if (seen_count_aggregate_index.IsValid() &&
                !having_threshold) {
                const auto offset = NumericCast<int64_t>(order_spec.offset);
                const auto target = order_spec.limit < 0
                                        ? active
                                        : std::min<int64_t>(
                                              active,
                                              CheckedNativeStagePayloadAdd(
                                                  offset,
                                                  order_spec.limit));
                int64_t window = std::min<int64_t>(
                    active, std::max<int64_t>(target, 1));
                vector<int64_t> visible;
                while (window > 0) {
                    const auto window_workspace =
                        plan.aggregate_backend
                            ->EstimateGroupedOrderedTopNWorkspace(
                                *grouped_program, aggregate_order_keys,
                                active, window, 0);
                    RequireLive(0, window_workspace,
                                "seen-group ordered Top-N");
                    auto candidates =
                        plan.aggregate_backend->SelectGroupedOrderedTopN(
                            *grouped_program, aggregate_order_keys, active,
                            window, 0, live_budget - fixed);
                    visible = filter_seen_groups(candidates);
                    if (visible.size() >= NumericCast<idx_t>(target) ||
                        window == active) {
                        break;
                    }
                    window = std::min<int64_t>(
                        active, std::max<int64_t>(window + 1, window * 2));
                }
                const auto begin = std::min<idx_t>(
                    NumericCast<idx_t>(order_spec.offset), visible.size());
                const auto available = visible.size() - begin;
                const auto count = order_spec.limit < 0
                                       ? available
                                       : std::min<idx_t>(
                                             NumericCast<idx_t>(
                                                 order_spec.limit),
                                             available);
                selected.assign(visible.begin() + begin,
                                visible.begin() + begin + count);
            } else {
                selected = plan.aggregate_backend->SelectGroupedOrderedTopN(
                    *grouped_program, aggregate_order_keys, active,
                    ordered_limit, ordered_offset,
                    live_budget - fixed);
            }
            if (having_threshold) {
                vector<int64_t> dense_ids(NumericCast<idx_t>(active));
                std::iota(dense_ids.begin(), dense_ids.end(), int64_t(0));
                NativeBatchGuard predicate_batch(plan.aggregate_backend,
                                                 NumericCast<idx_t>(active));
                const auto dense_slot = plan.aggregate_backend->AddBatchColumn(
                    predicate_batch.Get(), dense_ids.data(),
                    TQEX_BATCH_SCALAR_INT64, nullptr);
                const auto predicate_slot =
                    plan.aggregate_backend
                        ->GatherGroupedSumGreaterThanFromBatch(
                            *grouped_program,
                            NumericCast<int32_t>(
                                order_spec.having_sum_aggregate_index),
                            having_threshold->lower,
                            having_threshold->upper,
                            predicate_batch.Get(), dense_slot);
                plan.aggregate_backend->IntersectBatchSelectionBool(
                    predicate_batch.Get(), predicate_slot);
                const auto surviving =
                    plan.aggregate_backend->ExportBatchSelection(
                        predicate_batch.Get());
                std::unordered_set<int64_t> surviving_set(
                    surviving.begin(), surviving.end());
                vector<int64_t> filtered;
                filtered.reserve(surviving.size());
                for (auto group_id : selected) {
                    if (surviving_set.find(group_id) !=
                        surviving_set.end()) {
                        filtered.push_back(group_id);
                    }
                }
                const auto begin = std::min<idx_t>(
                    NumericCast<idx_t>(order_spec.offset), filtered.size());
                const auto available = filtered.size() - begin;
                const auto count = order_spec.limit < 0
                                       ? available
                                       : std::min<idx_t>(
                                             NumericCast<idx_t>(
                                                 order_spec.limit),
                                             available);
                selected.assign(filtered.begin() + begin,
                                filtered.begin() + begin + count);
            }
        } else if (composite_group &&
                   order_spec.limit < 0 && order_spec.offset == 0) {
            const bool has_aggregate_key = std::find_if(
                order_spec.keys.begin(), order_spec.keys.end(),
                [&](const NativeStageOrderKeySpec &key) {
                    return std::find_if(
                        update_spec.aggregates.begin(),
                        update_spec.aggregates.end(),
                        [&](const NativeStageAggregateSpec &aggregate) {
                            return aggregate.output_slot == key.slot;
                        }) != update_spec.aggregates.end();
                }) != order_spec.keys.end();
            selected = has_aggregate_key
                           ? SelectCompositeMixedOrder(
                                 group_spec, update_spec, order_spec, active)
                           : SelectCompositeGroupComponentOrder(
                                 group_spec, order_spec, active);
        } else if (single_group && order_spec.keys.size() == 1 &&
                   order_spec.keys[0].slot == group_spec.key_slots[0]) {
            selected = plan.aggregate_backend->SelectGroupKeyTopN(
                *single_group, order_spec.keys[0].descending,
                order_spec.keys[0].nulls_first, limit,
                NumericCast<int64_t>(order_spec.offset));
        } else if (single_group &&
                   RequireNativeStageSlotType(plan,
                                              group_spec.key_slots[0])
                           .physical_type ==
                       NativeStagePhysicalType::STRING &&
                   std::find_if(
                       order_spec.keys.begin(), order_spec.keys.end(),
                       [&](const NativeStageOrderKeySpec &key) {
                           return key.slot == group_spec.key_slots[0];
                       }) != order_spec.keys.end()) {
            selected = SelectSingleStringGroupMixedOrder(
                group_spec, update_spec, order_spec, active);
        } else {
            throw InvalidInputException(
                "native chained FINAL_ORDER requires aggregate-backed keys; planner may add hidden MIN/MAX for group-key tie breaks");
        }
        if (selected.size() > graph.Budget().max_final_rows ||
            (!materialized_output &&
             selected.size() > STANDARD_VECTOR_SIZE)) {
            throw InternalException(
                "native chained selected output exceeds its physical bound");
        }
        auto results = plan.aggregate_backend->FinalizeGroupedSelected(
            *grouped_program, selected);
        if (results.size() != update_spec.aggregates.size() * selected.size()) {
            throw InternalException(
                "native chained aggregate result arity differs");
        }

        vector<NativeDenseCompositeComponent> composite_values;
        vector<NativeDenseCompositeComponent> representative_values;
        NativeDenseStringKeys string_values;
        vector<int64_t> numeric_values;
        int64_t null_group_id = -1;
        NativeSelectedVarcharByteBudget varchar_budget(
            NumericCast<int64_t>(graph.Budget().max_string_bytes));
        if (composite_group) {
            for (idx_t component = 0; component < group_spec.key_slots.size();
                 ++component) {
                composite_values.push_back(
                    ExportSelectedDenseCompositeComponentPaged(
                        *plan.aggregate_backend, *composite_group,
                        NumericCast<int32_t>(component), selected,
                        varchar_budget));
            }
        } else {
            const auto &type = RequireNativeStageSlotType(
                plan, group_spec.key_slots[0]);
            null_group_id = plan.aggregate_backend->NullGroupId(*single_group);
            if (type.physical_type == NativeStagePhysicalType::STRING) {
                string_values = ExportSelectedDenseStringKeys(
                    *plan.aggregate_backend, *single_group, selected,
                    NumericCast<idx_t>(active), null_group_id,
                    varchar_budget);
            } else {
                numeric_values = ExportSelectedDenseNumericKeys(
                    *plan.aggregate_backend, *single_group, selected,
                    NumericCast<idx_t>(active));
            }
        }
        if (representative_payload) {
            const auto representative_current = RepresentativePayload();
            const auto all_group_current = GroupPayload();
            if (all_group_current < representative_current) {
                throw InternalException(
                    "representative payload exceeds total group payload at final export");
            }
            auto external = CheckedNativeStagePayloadAdd(
                HashPayload(), all_group_current - representative_current);
            external = CheckedNativeStagePayloadAdd(external,
                                                    GroupedPayload());
            external = CheckedNativeStagePayloadAdd(external,
                                                    prepared_literals);
            if (source_state) {
                external = CheckedNativeStagePayloadAdd(
                    external,
                    NumericCast<int64_t>(
                        source_state->StageCachePayloadBytes()));
            }
            if (external >= live_budget) {
                RequireNativeStageLivePayload(
                    CheckedNativeStagePayloadAdd(external, 1), live_budget,
                    "representative selected export admission");
            }
            representative_values = plan.aggregate_backend
                                        ->ExportSelectedRepresentativePayloadComponents(
                                            *representative_payload, selected,
                                            varchar_budget,
                                            live_budget - external);
            if (representative_values.size() !=
                group_spec.representative_payload_slots.size()) {
                throw InternalException(
                    "representative selected export component count differs");
            }
            for (const auto &component : representative_values) {
                if (component.dense_ids != selected) {
                    throw InternalException(
                        "representative payload selected export order differs");
                }
            }
        }

        if (project_spec.input_slots.size() != plan.types.size() ||
            (!materialized_output &&
             plan.types.size() != chunk.ColumnCount())) {
            throw InternalException(
                "native chained final projection arity differs");
        }
        if (materialized_output) {
            materialized_output->assign(plan.types.size(), {});
            for (auto &column : *materialized_output) {
                column.reserve(selected.size());
            }
        } else {
            chunk.SetCardinality(selected.size());
        }
        const auto emit = [&](idx_t output, idx_t row, Value value) {
            if (materialized_output) {
                (*materialized_output)[output].push_back(std::move(value));
            } else {
                chunk.SetValue(output, row, std::move(value));
            }
        };
        for (idx_t output = 0; output < project_spec.input_slots.size(); ++output) {
            const auto slot = project_spec.input_slots[output];
            const NativeFinalProjectRatioSpec *ratio = nullptr;
            for (const auto &candidate : project_spec.ratios) {
                if (candidate.output_index == output) {
                    ratio = &candidate;
                    break;
                }
            }
            optional_idx key_index;
            optional_idx representative_index;
            optional_idx aggregate_index;
            optional_idx denominator_aggregate_index;
            for (idx_t index = 0; index < group_spec.key_slots.size(); ++index) {
                if (group_spec.key_slots[index] == slot) {
                    key_index = index;
                    break;
                }
            }
            for (idx_t index = 0;
                 index < group_spec.representative_payload_slots.size();
                 ++index) {
                if (group_spec.representative_payload_slots[index] == slot) {
                    representative_index = index;
                    break;
                }
            }
            for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
                if (update_spec.aggregates[index].output_slot == slot) {
                    aggregate_index = index;
                }
                if (ratio &&
                    update_spec.aggregates[index].output_slot ==
                        ratio->denominator_slot) {
                    denominator_aggregate_index = index;
                }
            }
            for (idx_t row = 0; row < selected.size(); ++row) {
                if (ratio) {
                    if (!aggregate_index.IsValid() ||
                        !denominator_aggregate_index.IsValid()) {
                        throw InternalException(
                            "native chained ratio aggregate inputs are unavailable");
                    }
                    const auto &numerator = results[
                        aggregate_index.GetIndex() * selected.size() + row];
                    const auto &denominator = results[
                        denominator_aggregate_index.GetIndex() *
                            selected.size() +
                        row];
                    emit(
                        output, row,
                        NativeStageGroupedRatioValue(plan.types[output],
                                                     numerator,
                                                     denominator));
                } else if (key_index.IsValid()) {
                    if (composite_group) {
                        NativeGroupedKeySpec key;
                        key.logical_type = plan.types[output];
                        key.encoder_scalar_type =
                            composite_key_scalars[key_index.GetIndex()];
                        emit(
                            output, row,
                            GroupedCompositeKeyValue(
                                key, composite_values[key_index.GetIndex()],
                                row, selected.size()));
                    } else if (RequireNativeStageSlotType(plan, slot)
                                   .physical_type ==
                               NativeStagePhysicalType::STRING) {
                        emit(
                            output, row,
                            selected[row] == null_group_id
                                ? Value(plan.types[output])
                                : GroupedStringKeyValue(
                                      string_values, row, selected.size()));
                    } else {
                        emit(
                            output, row,
                            selected[row] == null_group_id
                                ? Value(plan.types[output])
                                : GroupedKeyValue(plan.types[output],
                                                  numeric_values[row]));
                    }
                } else if (representative_index.IsValid()) {
                    NativeGroupedKeySpec key;
                    key.logical_type = plan.types[output];
                    key.encoder_scalar_type =
                        representative_payload_scalars[
                            representative_index.GetIndex()];
                    emit(
                        output, row,
                        GroupedCompositeKeyValue(
                            key,
                            representative_values[
                                representative_index.GetIndex()],
                            row, selected.size()));
                } else if (aggregate_index.IsValid()) {
                    const auto &result =
                        results[aggregate_index.GetIndex() * selected.size() +
                                row];
                    if (result.spec_index !=
                            NumericCast<int32_t>(aggregate_index.GetIndex()) ||
                        result.group_index != selected[row]) {
                        throw InternalException(
                            "native chained aggregate result identity differs");
                    }
                    emit(output, row, NativeStageGroupedResultValue(
                                          plan.types[output], result));
                } else {
                    throw InternalException(
                        "native chained final projection input is unavailable");
                }
            }
        }
    }

    ExecutionContext &context;
    DataChunk &chunk;
    const NativePlan &plan;
    const NativeStageGraph &graph;
    vector<vector<Value>> *materialized_output;
    TqexExecutionSourceState *source_state;
    const int64_t live_budget;
    const int64_t prepared_literals;
    const int64_t max_morsel_rows;
    std::unordered_map<NativeStateId, HashRuntime> hashes;
    std::unordered_map<NativeStateId, GlobalRuntime> globals;
    shared_ptr<NativeGroupKeyProgram> single_group;
    shared_ptr<NativeCompositeGroupKeyProgram> composite_group;
    vector<int32_t> composite_key_scalars;
    shared_ptr<NativeRepresentativePayloadProgram> representative_payload;
    vector<int32_t> representative_payload_scalars;
    bool representative_validation_finalized = false;
    shared_ptr<NativeGroupedAggregateProgram> grouped_program;
    NativeStageGroupedFirstSliceShape grouped_shape;
    std::unordered_map<NativeStateId, LookupRuntime> lookup_states;
    shared_ptr<NativeRowTopNProgram> row_topn_program;
    int64_t composite_group_input_payload_upper = 0;
    uint64_t grouped_distinct_pairs = 0;
    int64_t grouped_distinct_payload_upper = 0;
    bool empty_result = false;
};

SourceResultType ExecuteNativeStageGraph(ExecutionContext &context,
                                         DataChunk &chunk,
                                         const NativePlan &plan,
                                         vector<vector<Value>> *materialized_output = nullptr,
                                         TqexExecutionSourceState *source_state = nullptr) {
    if (!plan.stage_graph || !plan.aggregate_backend) {
        throw InternalException(
            "native stage execution requires a prepared graph and backend");
    }
    const auto validation = ValidateNativeStageGraph(*plan.stage_graph);
    if (!validation.valid) {
        throw InternalException("native stage graph failed physical validation: %s",
                                validation.error);
    }
    const bool prefer_resident_replay =
        source_state != nullptr &&
        CanUseStageGraphResidentCache(context.client, plan);
    if (NativeStageNeedsChainedExecutor(*plan.stage_graph,
                                        prefer_resident_replay)) {
        NativeStageChainedExecutor executor(context, chunk, plan,
                                            materialized_output,
                                            source_state);
        auto result = executor.Execute();
        if (source_state) {
            source_state->CompleteStageCacheBuild(plan);
        }
        return result;
    }
    return ExecuteNativeStageGraphSingleHash(context, chunk, plan);
}

} // namespace

void ClearTqexResidentCache(const TqexClientContextState *owner) {
    {
        lock_guard<mutex> guard(resident_ungrouped_cache_lock);
        if (resident_ungrouped_cache) {
            auto cache_owner = resident_ungrouped_cache->owner.lock();
            if (!cache_owner || cache_owner.get() == owner) {
                DestroyResidentUngroupedCache();
            }
        }
    }
    {
        lock_guard<mutex> guard(resident_joined_aggregate_cache_lock);
        if (resident_joined_aggregate_cache) {
            auto cache_owner =
                resident_joined_aggregate_cache->owner.lock();
            if (!cache_owner || cache_owner.get() == owner) {
                DestroyResidentJoinedAggregateCache();
            }
        }
    }
    {
        lock_guard<mutex> guard(resident_stage_graph_cache_lock);
        if (resident_stage_graph_cache) {
            auto cache_owner = resident_stage_graph_cache->owner.lock();
            if (!cache_owner || cache_owner.get() == owner) {
                DestroyResidentStageGraphCache();
            }
        }
    }
}

PhysicalTqexExecution::PhysicalTqexExecution(vector<LogicalType> types,
                                             idx_t estimated_cardinality,
                                             unique_ptr<NativePlan> native_plan_p,
                                             shared_ptr<TqexClientContextState> hook_state_p)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(types), estimated_cardinality),
      native_plan(std::move(native_plan_p)), hook_state(std::move(hook_state_p)) {
}

string PhysicalTqexExecution::GetName() const {
    return "TQEX_EXECUTION";
}

unique_ptr<GlobalSourceState> PhysicalTqexExecution::GetGlobalSourceState(ClientContext &context) const {
    try {
        return make_uniq<TqexExecutionSourceState>(context, *native_plan, hook_state);
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    }
}

unique_ptr<LocalSourceState> PhysicalTqexExecution::GetLocalSourceState(
    ExecutionContext &context, GlobalSourceState &global_state) const {
    try {
        return make_uniq<TqexExecutionLocalSourceState>(
            context, global_state.Cast<TqexExecutionSourceState>(), *native_plan);
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    }
}

#include "execution/sparse_filtered_scan.inc"
#include "execution/gpu_string_grouped_scan.inc"
#include "execution/gpu_filtered_topn_grouped_scan.inc"

namespace {

bool TryGpuLinearAggregateScan(ExecutionContext &context, DataChunk &chunk,
                               const NativePlan &plan,
                               TqexClientContextState *hook_state) {
#ifdef TQEX_PACKED_VARCHAR_130
    if (!plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        !plan.aggregate_backend || !plan.aggregate_backend.Metadata() ||
        plan.aggregate_backend.Metadata()->DeviceIndex() != 0) {
        return false;
    }
    if (plan.linear_aggregate_specs.empty() ||
        plan.linear_aggregate_specs.size() != plan.types.size() ||
        plan.types.size() != chunk.ColumnCount()) {
        return false;
    }
    if (ScanFiltersPushed(plan) || !plan.filter_clauses.empty() || plan.filter_root_index >= 0 ||
        !plan.string_filters.empty() || plan.linear_filter_fusion_selected ||
        plan.filter_program ||
        (plan.scan->table_filters && !plan.scan->table_filters->filters.empty())) {
        return false;
    }
    if (plan.linear_input_scalar_type != TQEX_LINEAR_AGGREGATE_SCALAR_INT32 &&
        plan.linear_input_scalar_type != TQEX_LINEAR_AGGREGATE_SCALAR_INT64) {
        return false;
    }
    for (idx_t i = 0; i < plan.types.size(); ++i) {
        if (plan.types[i].id() != LogicalTypeId::HUGEINT) {
            return false;
        }
    }

    auto &scan = *plan.scan;
    if (plan.linear_input_index >= scan.output_types.size()) {
        return false;
    }
    const idx_t col_id_slot =
        scan.projection_ids.empty()
            ? plan.linear_input_index
            : (plan.linear_input_index < scan.projection_ids.size()
                   ? static_cast<idx_t>(scan.projection_ids[plan.linear_input_index])
                   : scan.column_ids.size());
    if (col_id_slot >= scan.column_ids.size()) {
        return false;
    }
    const auto &cid = scan.column_ids[col_id_slot];
    if (cid.IsRowIdColumn() || cid.IsVirtualColumn()) {
        return false;
    }
    const LogicalType &col_type = scan.output_types[plan.linear_input_index];
    if (col_type.id() != LogicalTypeId::TINYINT && col_type.id() != LogicalTypeId::SMALLINT &&
        col_type.id() != LogicalTypeId::INTEGER && col_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }

    auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table_entry.IsDuckTable()) {
        return false;
    }
    auto &dt = table_entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(context.client, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->res_fixed_reduce || !TqexGpuStoreEnabled()) {
        return false;
    }

    const StorageIndex si = ResolveLateFetchStorageIndex(dt, cid);
    const uint64_t th = TqexGpuTableHash(dt);
    plan.aggregate_backend.Wait();
    if (!EnsureGpuFixedCompColumn(context.client, dt, th, total_rows, si, col_type, store)) {
        return false;
    }

    tqex_tcr_fused::FixedReduceResult reduced{};
    const int rc = store->res_fixed_reduce(
        th, total_rows, static_cast<uint32_t>(si.GetPrimaryIndex()), 0u,
        tqex_gpu_store::RES_OP_REDUCE_1COL, tqex_tcr_fused::PRED_NE, 0, &reduced);
    if (rc != 0) {
        return false;
    }

    // Reconstruct exact 128-bit SUM(x) = (sum0_hi << 32) + sum0_lo and compute
    // SUM(scale * x + offset) = scale * SUM(x) + offset * COUNT(x) with overflow checking.
    const hugeint_t shift32 = Hugeint::Convert(static_cast<int64_t>(1LL << 32));
    hugeint_t base_sum = Hugeint::Convert(reduced.sum0_lo);
    hugeint_t hi_shifted;
    if (!Hugeint::TryMultiply(Hugeint::Convert(reduced.sum0_hi), shift32, hi_shifted) ||
        !Hugeint::TryAddInPlace(base_sum, hi_shifted)) {
        return false;
    }

    vector<Value> out_values;
    out_values.reserve(plan.linear_aggregate_specs.size());
    for (idx_t i = 0; i < plan.linear_aggregate_specs.size(); ++i) {
        if (reduced.count0 == 0) {
            out_values.push_back(Value(plan.types[i]));
            continue;
        }
        const auto &spec = plan.linear_aggregate_specs[i];
        hugeint_t scaled_sum;
        hugeint_t offset_term;
        if (!Hugeint::TryMultiply(Hugeint::Convert(spec.scale), base_sum, scaled_sum) ||
            !Hugeint::TryMultiply(Hugeint::Convert(spec.offset), Hugeint::Convert(reduced.count0),
                                  offset_term) ||
            !Hugeint::TryAddInPlace(scaled_sum, offset_term)) {
            return false;
        }
        out_values.push_back(Value::HUGEINT(scaled_sum));
    }

    chunk.SetCardinality(1);
    for (idx_t i = 0; i < out_values.size(); ++i) {
        chunk.SetValue(i, 0, out_values[i]);
    }
    if (hook_state != nullptr) {
        hook_state->RecordExecutionPath("fused", "ungrouped_fixed_aggregate");
    }
    return true;
#else
    (void)context;
    (void)chunk;
    (void)plan;
    (void)hook_state;
    return false;
#endif
}

} // namespace

SourceResultType PhysicalTqexExecution::GetData(ExecutionContext &context, DataChunk &chunk,
                                                OperatorSourceInput &input) const {
    const auto result = ReadNativeData(context, chunk, input);
    native_plan->aggregate_backend.Wait(); // Even empty output must observe a failed device check.
    return result;
}

SourceResultType PhysicalTqexExecution::ReadNativeData(ExecutionContext &context, DataChunk &chunk,
                                                      OperatorSourceInput &input) const {
    auto &state = input.global_state.Cast<TqexExecutionSourceState>();
    try {
        if (native_plan->kind == NativePlanKind::STAGE_GRAPH &&
            native_plan->stage_graph &&
            native_plan->stage_graph->Budget().max_final_rows >
                STANDARD_VECTOR_SIZE) {
            if (!state.stage_materialized) {
                ExecuteNativeStageGraph(context, chunk, *native_plan,
                                        &state.stage_output_columns, &state);
                state.stage_materialized = true;
                state.stage_output_offset = 0;
            }
            const auto total = state.stage_output_columns.empty()
                                   ? idx_t(0)
                                   : state.stage_output_columns[0].size();
            if (state.stage_output_offset >= total) {
                return SourceResultType::FINISHED;
            }
            if (state.stage_output_columns.size() != chunk.ColumnCount()) {
                throw InternalException(
                    "native paginated stage output arity differs");
            }
            const auto count = std::min<idx_t>(
                STANDARD_VECTOR_SIZE, total - state.stage_output_offset);
            chunk.SetCardinality(count);
            for (idx_t column = 0; column < chunk.ColumnCount(); ++column) {
                if (state.stage_output_columns[column].size() != total) {
                    throw InternalException(
                        "native paginated stage columns have inconsistent lengths");
                }
                for (idx_t row = 0; row < count; ++row) {
                    chunk.SetValue(
                        column, row,
                        state.stage_output_columns[column]
                                                  [state.stage_output_offset + row]);
                }
            }
            state.stage_output_offset += count;
            return state.stage_output_offset >= total
                       ? SourceResultType::FINISHED
                       : SourceResultType::HAVE_MORE_OUTPUT;
        }
        if (native_plan->kind != NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            native_plan->kind != NativePlanKind::FILTERED_SCAN) {
            if (state.emitted) {
                return SourceResultType::FINISHED;
            }
            state.emitted = true;
        }
        if (native_plan->kind == NativePlanKind::EMPTY_RESULT) {
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::STAGE_GRAPH) {
            return ExecuteNativeStageGraph(context, chunk, *native_plan,
                                           nullptr, &state);
        }
        if (native_plan->kind == NativePlanKind::FILTERED_SCAN) {
            if (state.filtered_scan_pruned_empty) {
                hook_state->RecordExecutionPath("fused", "storage_pruned_empty");
                state.filtered_scan_exhausted = true;
                chunk.SetCardinality(0);
                return SourceResultType::FINISHED;
            }
            if (!state.tried_sparse_parallel_scan) {
                if (TryGpuPointSelect(context, *native_plan, state, chunk)) {
                    hook_state->RecordExecutionPath("fused", "point_select_fixed");
                    state.tried_sparse_parallel_scan = true;
                    state.filtered_scan_exhausted = true;
                    return SourceResultType::FINISHED;
                }
                state.tried_sparse_parallel_scan = true;
                if (TrySparseParallelScan(context, *native_plan, state)) {
                    hook_state->RecordExecutionPath("fused", "streaming_sparse_filtered_scan");
                    state.filtered_scan_exhausted = true;
                }
            }
            if (state.resident_cache_hit && !state.filtered_scan_exhausted) {
                for (auto &cached : state.resident_cache_entry->batches) {
                    if (!cached.ordered_host_columns) {
                        throw InternalException("filtered resident input has no host columns");
                    }
                    native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                    ApplyPreparedScalarPrograms(*native_plan, state, cached.batch,
                                                cached.resident_slots, &cached);
                    const auto selected =
                        native_plan->aggregate_backend->ExportBatchSelection(cached.batch);
                    for (auto row : selected) {
                        for (idx_t output = 0;
                             output < native_plan->filtered_output_sources.size(); ++output) {
                            const auto source = native_plan->filtered_output_sources[output];
                            state.filtered_output_columns[output].push_back(
                                (*cached.ordered_host_columns)[source].ValueAt(
                                    NumericCast<idx_t>(row), native_plan->types[output]));
                        }
                    }
                }
                state.filtered_scan_exhausted = true;
            }
            auto pending_count = state.filtered_output_columns.empty()
                                     ? idx_t(0)
                                     : state.filtered_output_columns[0].size();
            while (state.filtered_output_offset >= pending_count &&
                   !state.filtered_scan_exhausted) {
                for (auto &column : state.filtered_output_columns) {
                    column.clear();
                }
                state.filtered_output_offset = 0;

                auto &local_state = input.local_state.Cast<TqexExecutionLocalSourceState>();
                auto &scan = *native_plan->scan;
                DataChunk scan_chunk;
                scan_chunk.Initialize(context.client, scan.output_types);
                NativeScanMorsel morsel(*native_plan, state);
                while (!morsel.Full()) {
                    scan_chunk.Reset();
                    TableFunctionInput function_input(
                        scan.bind_data.get(), local_state.scan_local_state.get(),
                        state.scan_global_state.get());
                    scan.function.function(context.client, function_input, scan_chunk);
                    if (scan_chunk.size() == 0) {
                        state.filtered_scan_exhausted = true;
                        break;
                    }
                    if (morsel.WouldExceedStringBudget(scan_chunk)) {
                        morsel.Flush(state);
                    }
                    morsel.Append(scan_chunk);
                }
                morsel.Flush(state);
                if (state.filtered_scan_exhausted) {
                    state.CompleteResidentCacheBuild();
                }
                pending_count = state.filtered_output_columns.empty()
                                    ? idx_t(0)
                                    : state.filtered_output_columns[0].size();
            }
            if (state.filtered_output_offset >= pending_count) {
                return SourceResultType::FINISHED;
            }

            const auto output_count = MinValue<idx_t>(
                STANDARD_VECTOR_SIZE, pending_count - state.filtered_output_offset);
            chunk.SetCardinality(output_count);
            D_ASSERT(state.filtered_output_columns.size() == chunk.ColumnCount());
            for (idx_t output_index = 0; output_index < chunk.ColumnCount(); output_index++) {
                D_ASSERT(state.filtered_output_columns[output_index].size() == pending_count);
                for (idx_t row = 0; row < output_count; row++) {
                    chunk.SetValue(
                        output_index, row,
                        state.filtered_output_columns[output_index]
                                                     [state.filtered_output_offset + row]);
                }
            }
            state.filtered_output_offset += output_count;
            if (state.filtered_output_offset >= pending_count &&
                state.filtered_scan_exhausted) {
                return SourceResultType::FINISHED;
            }
            return SourceResultType::HAVE_MORE_OUTPUT;
        }
        if (native_plan->kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN) {
            if (state.fast_min_max_from_storage) {
                if (state.fast_min_max_values.size() != chunk.ColumnCount()) {
                    throw InternalException(
                        "native storage MIN/MAX result arity differs");
                }
                chunk.SetCardinality(1);
                for (idx_t column = 0; column < chunk.ColumnCount();
                     ++column) {
                    chunk.SetValue(column, 0,
                                   state.fast_min_max_values[column]);
                }
                hook_state->RecordExecutionPath("fused", "storage_minmax");
                hook_state->RecordNativeProfile(0, 0, 0);
                return SourceResultType::FINISHED;
            }
            if (state.prepared_ungrouped_enabled) {
                auto &cached = state.resident_cache_entry->batches[0];
                // Opt-in replay phase trace; see TQEX_PREPARED_UNGROUPED_TRACE.
                // The recorded compute figure for a captured replay bundles
                // batch reset, native replay, export and admission re-checks,
                // so it cannot attribute a slow warm replay on its own.
                const auto *trace_setting =
                    std::getenv("TQEX_PREPARED_UNGROUPED_TRACE");
                const bool ungrouped_trace =
                    trace_setting && std::strcmp(trace_setting, "1") == 0;
                const auto phase_start = std::chrono::steady_clock::now();
                auto phase_truncate = phase_start;
                auto phase_reset = phase_start;
                auto phase_execute = phase_start;
                native_plan->aggregate_backend->TruncateBatchColumns(cached.batch, cached.raw_column_count);
                if (ungrouped_trace) phase_truncate = std::chrono::steady_clock::now();
                native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                if (ungrouped_trace) phase_reset = std::chrono::steady_clock::now();
                state.aggregate_results = ExecutePreparedUngroupedAggregateSQL(*native_plan,
                    state.prepared_ungrouped_shape, cached.batch, *cached.prepared_ungrouped_aggregate);
                if (ungrouped_trace) phase_execute = std::chrono::steady_clock::now();
                const auto &cache = *cached.prepared_ungrouped_aggregate;
                const auto metrics = native_plan->aggregate_backend->PreparedUngroupedAggregateMetrics(*cache.program);
                const auto phase_end = std::chrono::steady_clock::now();
                MaterializeUngroupedAggregateResults(*native_plan, state.aggregate_results, chunk);
                const auto phase_materialize = std::chrono::steady_clock::now();
                if (ungrouped_trace) {
                    const auto micros = [](const std::chrono::steady_clock::time_point &from,
                                           const std::chrono::steady_clock::time_point &to) {
                        return std::chrono::duration_cast<
                                   std::chrono::duration<double, std::micro>>(to - from)
                            .count();
                    };
                    std::fprintf(stderr,
                        "TQEX_PREPARED_UNGROUPED_TRACE phase=operator rows=%lld specs=%zu "
                        "truncate_us=%.1f selection_reset_us=%.1f execute_us=%.1f metrics_us=%.1f "
                        "materialize_us=%.1f host_total_us=%.1f\n",
                        static_cast<long long>(cached.row_count),
                        static_cast<size_t>(native_plan->aggregates.size()),
                        micros(phase_start, phase_truncate),
                        micros(phase_truncate, phase_reset),
                        micros(phase_reset, phase_execute),
                        micros(phase_execute, phase_end),
                        micros(phase_end, phase_materialize),
                        micros(phase_start, phase_materialize));
                }
                hook_state->RecordNativeProfile(0, 0, NumericCast<idx_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        phase_end - phase_start).count()));
                hook_state->RecordCudaGraph(native_plan->cuda_graph_policy, true, true,
                    metrics.last_replay_used_graph != 0, NumericCast<idx_t>(metrics.replay_count),
                    "PREPARED_UNGROUPED_AGGREGATE_REPLAY");
                hook_state->RecordAggregateBatchCache(true,
                    state.resident_cache_entry->byte_size + cache.reservation.Bytes());
                return SourceResultType::FINISHED;
            }
            const char *ungrouped_fused_family = nullptr;
            if (TryTlFixedScanReduce(context, *native_plan, state, state.aggregate_results)) {
                ungrouped_fused_family = "ungrouped_fixed_aggregate";
            } else if (TryTlDistinctI64Scan(context, *native_plan, state, state.aggregate_results)) {
                ungrouped_fused_family = "ungrouped_fixed_distinct";
            } else if (TryTlStringDistinctScan(context, *native_plan, state, state.aggregate_results)) {
                ungrouped_fused_family = "ungrouped_string_distinct";
            } else if (TryTlStringContainsCountScan(context, *native_plan, state, state.aggregate_results)) {
                ungrouped_fused_family = "filtered_string_contains_count";
            } else if (TryFixedIntegerSum(context, *native_plan, state, state.aggregate_results)) {
                ungrouped_fused_family = "streaming_fixed_integer_sum";
            }
            if (ungrouped_fused_family != nullptr) {
                hook_state->RecordExecutionPath("fused", ungrouped_fused_family);
                MaterializeUngroupedAggregateResults(*native_plan, state.aggregate_results, chunk);
                return SourceResultType::FINISHED;
            }
            input.local_state.Cast<TqexExecutionLocalSourceState>().EnsureInitialized(
                context, state, *native_plan);
            if (state.ungrouped_aggregate_deferred) {
                state.InitializeUngroupedAggregateState(*native_plan);
                state.ungrouped_aggregate_deferred = false;
            }
            idx_t scan_time_ns = 0;
            idx_t append_time_ns = 0;
            idx_t compute_time_ns = 0;
            vector<int64_t> exact_string_distinct_cardinality(
                native_plan->aggregates.size(), -1);
            bool resident_replay_required = false;
            const auto full_unfiltered_scan =
                state.resident_cache_entry &&
                native_plan->filter_root_index < 0 &&
                native_plan->filter_clauses.empty() &&
                native_plan->string_filters.empty();
            for (idx_t aggregate_index = 0;
                 aggregate_index < native_plan->aggregates.size();
                 aggregate_index++) {
                const auto &aggregate =
                    native_plan->aggregates[aggregate_index];
                if (full_unfiltered_scan && aggregate.string_distinct &&
                    aggregate.backend_spec.input_index >= 0) {
                    const auto request =
                        state.WarmVarcharDictionaryRequest(
                            NumericCast<idx_t>(
                                aggregate.backend_spec.input_index));
                    if (request &&
                        request->handle.Semantics() ==
                            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
                        request->handle.Cardinality() >= 0) {
                        exact_string_distinct_cardinality
                            [aggregate_index] =
                                request->handle.Cardinality();
                        continue;
                    }
                }
                resident_replay_required = true;
            }
            if (state.resident_cache_hit || !resident_replay_required) {
                auto phase_start = std::chrono::steady_clock::now();
                if (resident_replay_required) {
                    D_ASSERT(state.resident_cache_entry);
                    for (auto &cached : state.resident_cache_entry->batches) {
                        if (!resident_replay_required) {
                            break;
                        }
                        native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                        ApplyPreparedScalarPrograms(
                            *native_plan, state, cached.batch,
                            cached.resident_slots, &cached);
                        state.UpdateUngroupedAggregates(
                            *native_plan, cached.batch, cached.resident_slots,
                            &exact_string_distinct_cardinality);
                    }
                }
                compute_time_ns = NumericCast<idx_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - phase_start)
                        .count());
            } else {
                auto &scan = *native_plan->scan;
                const auto fold_slot = FoldableStringDistinctSlot(*native_plan, state);
                auto parallel_threads = NativeScanParallelThreads(
                    *native_plan, state.scan_global_state.get(),
                    state.DictionaryCodedGroupKeysAvailable(*native_plan), fold_slot != DConstants::INVALID_INDEX);
                if (fold_slot != DConstants::INVALID_INDEX) {
                    const auto threads = TaskScheduler::GetScheduler(context.client).NumberOfThreads();
                    parallel_threads = std::min<idx_t>(parallel_threads, threads > 1 ? threads - 1 : 1);
                }
                auto phase_start = std::chrono::steady_clock::now();
                if (parallel_threads > 1) {
                    auto &local_state =
                        input.local_state.Cast<TqexExecutionLocalSourceState>();
                    NativeScanMorsel morsel(*native_plan, state);
                    ParallelChunkScan scan_source(
                        context, scan, state.scan_global_state.get(),
                        parallel_threads, local_state.scan_local_state.get(),
                        morsel.RequiresRawStrings(), nullptr, nullptr, nullptr, fold_slot);
                    while (auto *scan_chunk = scan_source.Next()) {
                        if (morsel.WouldExceedStringBudget(*scan_chunk)) {
                            morsel.Flush(state);
                        }
                        morsel.Append(*scan_chunk);
                        if (morsel.Full()) {
                            morsel.Flush(state);
                        }
                    }
                    morsel.Flush(state);
                } else {
                    auto &local_state =
                        input.local_state.Cast<TqexExecutionLocalSourceState>();
                    DataChunk scan_chunk;
                    scan_chunk.Initialize(context.client, scan.output_types);
                    NativeScanMorsel morsel(*native_plan, state);
                    sel_t fold_indices[STANDARD_VECTOR_SIZE];
                    SelectionVector fold_selection(fold_indices);
                    while (true) {
                        scan_chunk.Reset();
                        TableFunctionInput function_input(
                            scan.bind_data.get(),
                            local_state.scan_local_state.get(),
                            state.scan_global_state.get());
                        auto chunk_start = std::chrono::steady_clock::now();
                        scan.function.function(context.client, function_input,
                                               scan_chunk);
                        scan_time_ns += NumericCast<idx_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - chunk_start)
                                .count());
                        if (scan_chunk.size() == 0) {
                            break;
                        }
                        chunk_start = std::chrono::steady_clock::now();
                        if (fold_slot != DConstants::INVALID_INDEX)
                            FoldRepeatedString(scan_chunk, fold_slot, fold_selection);
                        if (morsel.WouldExceedStringBudget(scan_chunk)) {
                            append_time_ns += NumericCast<idx_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - chunk_start)
                                    .count());
                            chunk_start = std::chrono::steady_clock::now();
                            morsel.Flush(state);
                            compute_time_ns += NumericCast<idx_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - chunk_start)
                                    .count());
                            chunk_start = std::chrono::steady_clock::now();
                        }
                        morsel.Append(scan_chunk);
                        append_time_ns += NumericCast<idx_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - chunk_start)
                                .count());
                        if (morsel.Full()) {
                            chunk_start = std::chrono::steady_clock::now();
                            morsel.Flush(state);
                            compute_time_ns += NumericCast<idx_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - chunk_start)
                                    .count());
                        }
                    }
                    morsel.Flush(state);
                }
                compute_time_ns += NumericCast<idx_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - phase_start)
                        .count());
            }
            state.CompleteVarcharDictionaryBuilds(*native_plan);
            auto phase_start = std::chrono::steady_clock::now();
            state.aggregate_results = native_plan->aggregate_backend->Finalize(
                state.aggregate_state, native_plan->aggregates.size());
            compute_time_ns += NumericCast<idx_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - phase_start)
                    .count());
            hook_state->RecordNativeProfile(scan_time_ns, append_time_ns,
                                            compute_time_ns);
            for (idx_t aggregate_index = 0;
                 aggregate_index < native_plan->aggregates.size(); aggregate_index++) {
                auto &result = state.aggregate_results[aggregate_index];
                if (native_plan->aggregates[aggregate_index].string_distinct) {
                    D_ASSERT(aggregate_index < state.string_distinct_programs.size());
                    result = {};
                    result.status = 0;
                    result.is_null = 0;
                    result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                    result.int64_value =
                        exact_string_distinct_cardinality[aggregate_index] >= 0
                            ? exact_string_distinct_cardinality[aggregate_index]
                            : native_plan->aggregate_backend
                                  ->FinalizeStringDistinct(
                                      *state.string_distinct_programs
                                           [aggregate_index]);
                } else if (native_plan->aggregates[aggregate_index].decimal_product_sum) {
                    D_ASSERT(aggregate_index < state.decimal_product_sum_programs.size());
                    const auto decimal_result =
                        native_plan->aggregate_backend->FinalizeDecimalProductSum(
                            *state.decimal_product_sum_programs[aggregate_index]);
                    result = {};
                    result.status = decimal_result.status;
                    result.is_null = decimal_result.is_null;
                    result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                    result.int128_lower = decimal_result.int128_lower;
                    result.int128_upper = decimal_result.int128_upper;
                }
            }
            MaterializeUngroupedAggregateResults(*native_plan, state.aggregate_results, chunk);
            state.CompleteResidentCacheBuild();
            state.MaybePrewarmPreparedUngroupedAggregate(context.client, *native_plan);
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
            if (TryGpuLinearAggregateScan(context, chunk, *native_plan, hook_state.get())) {
                return SourceResultType::FINISHED;
            }
            if (!state.linear_aggregate_program) {
                if (native_plan->linear_filter_fusion_selected) {
                    state.linear_aggregate_program =
                        native_plan->aggregate_backend->CreateFilteredLinearAggregate(
                            native_plan->linear_aggregate_specs,
                            native_plan->linear_input_scalar_type,
                            native_plan->linear_filter_compare_kind,
                            native_plan->linear_filter_int64_value,
                            native_plan->linear_filter_double_value);
                } else {
                    state.linear_aggregate_program =
                        native_plan->aggregate_backend->CreateLinearAggregate(
                            native_plan->linear_aggregate_specs,
                            native_plan->linear_input_scalar_type);
                }
            }
            auto &scan = *native_plan->scan;
            const auto parallel_threads = NativeScanParallelThreads(
                *native_plan, state.scan_global_state.get(),
                state.DictionaryCodedGroupKeysAvailable(*native_plan));
            if (parallel_threads > 1) {
                auto &local_state =
                    input.local_state.Cast<TqexExecutionLocalSourceState>();
                NativeScanMorsel morsel(*native_plan, state);
                ParallelChunkScan scan_source(
                    context, scan, state.scan_global_state.get(),
                    parallel_threads, local_state.scan_local_state.get(),
                    morsel.RequiresRawStrings());
                while (auto *scan_chunk = scan_source.Next()) {
                    morsel.Append(*scan_chunk);
                    if (morsel.Full()) {
                        morsel.Flush(state);
                    }
                }
                morsel.Flush(state);
            } else {
                auto &local_state =
                    input.local_state.Cast<TqexExecutionLocalSourceState>();
                DataChunk scan_chunk;
                scan_chunk.Initialize(context.client, scan.output_types);
                NativeScanMorsel morsel(*native_plan, state);
                while (true) {
                    scan_chunk.Reset();
                    TableFunctionInput function_input(
                        scan.bind_data.get(),
                        local_state.scan_local_state.get(),
                        state.scan_global_state.get());
                    scan.function.function(context.client, function_input,
                                           scan_chunk);
                    if (scan_chunk.size() == 0) {
                        break;
                    }
                    morsel.Append(scan_chunk);
                    if (morsel.Full()) {
                        morsel.Flush(state);
                    }
                }
                morsel.Flush(state);
            }
            state.linear_aggregate_results = native_plan->aggregate_backend->FinalizeLinear(
                *state.linear_aggregate_program,
                native_plan->linear_aggregate_specs.size());
            D_ASSERT(state.linear_aggregate_results.size() == chunk.ColumnCount());
            D_ASSERT(native_plan->types.size() == chunk.ColumnCount());
            chunk.SetCardinality(1);
            for (idx_t output_index = 0; output_index < chunk.ColumnCount(); output_index++) {
                chunk.SetValue(output_index, 0,
                               LinearAggregateResultValue(
                                   native_plan->types[output_index],
                                   state.linear_aggregate_results[output_index]));
            }
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind ==
            NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) {
            D_ASSERT(native_plan->join);
            D_ASSERT(native_plan->aggregate_backend);
            auto append_sources = [](vector<idx_t> &destination,
                                     const vector<idx_t> &sources) {
                for (auto source : sources) {
                    if (std::find(destination.begin(), destination.end(), source) ==
                        destination.end()) {
                        destination.push_back(source);
                    }
                }
            };
            auto slots_for_sources = [](const vector<int32_t> &resident_slots,
                                        const vector<idx_t> &sources,
                                        const char *label) {
                vector<int32_t> slots;
                slots.reserve(sources.size());
                for (auto source : sources) {
                    if (source >= resident_slots.size() ||
                        resident_slots[source] < 0) {
                        throw InternalException(
                            "persistent native join %s source is not resident",
                            label);
                    }
                    slots.push_back(resident_slots[source]);
                }
                return slots;
            };

            auto consume_joined_batch = [&](tqex_batch_state *joined_batch) {
                if (!joined_batch) {
                    throw InternalException(
                        "persistent native joined aggregate batch is unavailable");
                }
                vector<int32_t> predicate_slots;
                predicate_slots.reserve(
                    native_plan->joined_string_bools.size() +
                    native_plan->joined_expression_outputs.size());
                for (idx_t predicate_index = 0;
                     predicate_index < native_plan->joined_string_bools.size();
                     ++predicate_index) {
                    const auto joined_input =
                        native_plan->joined_string_bools[predicate_index]
                            .joined_input_index;
                    predicate_slots.push_back(
                        native_plan->aggregate_backend
                            ->ApplyStringFilterAppendBool(
                                *state.joined_string_bool_programs
                                     [predicate_index],
                                joined_batch,
                                NumericCast<int32_t>(joined_input)));
                }

                if (native_plan->joined_expression_program) {
                    vector<int32_t> expression_input_slots;
                    expression_input_slots.reserve(
                        native_plan->joined_expression_value_inputs.size() +
                        native_plan->joined_expression_bool_inputs.size());
                    for (auto joined_input :
                         native_plan->joined_expression_value_inputs) {
                        expression_input_slots.push_back(
                            NumericCast<int32_t>(joined_input));
                    }
                    for (auto bool_input :
                         native_plan->joined_expression_bool_inputs) {
                        if (bool_input >= predicate_slots.size()) {
                            throw InternalException(
                                "persistent native joined expression references an invalid string predicate");
                        }
                        expression_input_slots.push_back(
                            predicate_slots[bool_input]);
                    }
                    auto expression_outputs =
                        native_plan->aggregate_backend->ApplyExpression(
                            *native_plan->joined_expression_program,
                            joined_batch, expression_input_slots,
                            native_plan->joined_expression_outputs.size());
                    predicate_slots.insert(predicate_slots.end(),
                                           expression_outputs.begin(),
                                           expression_outputs.end());
                }

                for (idx_t aggregate_index = 0;
                     aggregate_index <
                         native_plan->joined_decimal_aggregates.size();
                     ++aggregate_index) {
                    const auto &aggregate =
                        native_plan->joined_decimal_aggregates[aggregate_index];
                    int32_t predicate_slot = -1;
                    if (aggregate.predicate_bool_index >= 0) {
                        const auto predicate_index = NumericCast<idx_t>(
                            aggregate.predicate_bool_index);
                        if (predicate_index >= predicate_slots.size()) {
                            throw InternalException(
                                "persistent native decimal aggregate predicate is unavailable");
                        }
                        predicate_slot = predicate_slots[predicate_index];
                    }
                    native_plan->aggregate_backend
                        ->UpdateDecimalAffineProductSumFromBatch(
                            *state.joined_decimal_programs[aggregate_index],
                            joined_batch,
                            NumericCast<int32_t>(aggregate.lhs_input_index),
                            NumericCast<int32_t>(aggregate.rhs_input_index),
                            predicate_slot);
                }
            };

            auto consume_cached_joined_batch =
                [&](CachedJoinedAggregateBatch &cached) {
                    native_plan->aggregate_backend->TruncateBatchColumns(
                        cached.batch, cached.raw_column_count);
                    try {
                        consume_joined_batch(cached.batch);
                    } catch (...) {
                        native_plan->aggregate_backend->TruncateBatchColumns(
                            cached.batch, cached.raw_column_count);
                        throw;
                    }
                    native_plan->aggregate_backend->TruncateBatchColumns(
                        cached.batch, cached.raw_column_count);
                };

            if (state.joined_cache_hit) {
                D_ASSERT(state.joined_cache_entry);
                for (auto &cached : state.joined_cache_entry->batches) {
                    consume_cached_joined_batch(cached);
                }
            } else {
                D_ASSERT(state.joined_persistent_hash_program);

            vector<idx_t> build_sources;
            append_sources(build_sources,
                           native_plan->join->build_key_sources);
            append_sources(build_sources,
                           native_plan->join->build_payload_sources);
            auto &build_scan = *native_plan->join->build_scan;
            auto build_runtime = CreateNativeScanRuntimeState(context, build_scan);
            NativeJoinMorsel build_morsel(
                build_scan, build_sources, NATIVE_SCAN_MORSEL_ROWS);
            int64_t scanned_build_rows = 0;
            idx_t build_max_string_byte_length = 0;
            auto update_build_morsel = [&](NativeJoinMorsel &morsel) {
                if (morsel.Empty()) {
                    return;
                }
                NativeBatchGuard build_batch(native_plan->aggregate_backend,
                                             morsel.RowCount());
                const auto build_slots = morsel.PopulateBatch(
                    build_batch.Get(), native_plan->aggregate_backend);
                const auto key_slots = slots_for_sources(
                    build_slots, native_plan->join->build_key_sources,
                    "build key");
                const auto payload_slots = slots_for_sources(
                    build_slots, native_plan->join->build_payload_sources,
                    "build payload");
                native_plan->aggregate_backend->BuildUpdatePersistentHashJoin(
                    *state.joined_persistent_hash_program, build_batch.Get(),
                    key_slots, payload_slots);
                for (auto source :
                     native_plan->join->build_payload_sources) {
                    build_max_string_byte_length = std::max<idx_t>(
                        build_max_string_byte_length,
                        morsel.MaximumStringByteLength(source));
                }
                morsel.Reset();
            };
            DataChunk build_chunk;
            build_chunk.Initialize(context.client, build_scan.output_types);
            while (true) {
                build_chunk.Reset();
                TableFunctionInput function_input(
                    build_scan.bind_data.get(), build_runtime.local_state.get(),
                    build_runtime.global_state.get());
                build_scan.function.function(context.client, function_input,
                                             build_chunk);
                if (build_chunk.size() == 0) {
                    break;
                }
                if (scanned_build_rows > native_plan->join->max_build_rows -
                                             NumericCast<int64_t>(build_chunk.size())) {
                    throw OutOfMemoryException(
                        "persistent native join build exceeds the %lld-row safety cap",
                        native_plan->join->max_build_rows);
                }
                if (build_morsel.WouldExceedStringBudget(build_chunk)) {
                    update_build_morsel(build_morsel);
                }
                build_morsel.Append(build_chunk);
                scanned_build_rows += NumericCast<int64_t>(build_chunk.size());
                if (build_morsel.Full()) {
                    update_build_morsel(build_morsel);
                }
            }
            update_build_morsel(build_morsel);

            if (scanned_build_rows > 0) {
                native_plan->aggregate_backend->FinalizePersistentHashJoinBuild(
                    *state.joined_persistent_hash_program);
                state.joined_persistent_build_rows =
                    native_plan->aggregate_backend->PersistentHashJoinBuildRowCount(
                        *state.joined_persistent_hash_program);
                state.joined_persistent_build_capacity =
                    native_plan->aggregate_backend
                        ->PersistentHashJoinAllocatedBuildCapacity(
                            *state.joined_persistent_hash_program);
                state.joined_persistent_index_runs =
                    native_plan->aggregate_backend->PersistentHashJoinIndexRunCount(
                        *state.joined_persistent_hash_program);
                if (state.joined_persistent_build_rows != scanned_build_rows ||
                    state.joined_persistent_build_capacity <
                        state.joined_persistent_build_rows ||
                    state.joined_persistent_build_capacity >
                        native_plan->join->max_build_rows ||
                    state.joined_persistent_index_runs <= 0) {
                    throw InternalException(
                        "persistent native join build counters violate the bounded state contract");
                }

                vector<idx_t> probe_sources;
                append_sources(probe_sources,
                               native_plan->join->probe_key_sources);
                append_sources(probe_sources,
                               native_plan->join->probe_payload_sources);
                append_sources(probe_sources,
                               native_plan->filter_input_indices);
                idx_t probe_max_string_byte_length = 0;
                auto process_probe_morsel = [&](NativeJoinMorsel &morsel) {
                    if (morsel.Empty()) {
                        return;
                    }
                    for (auto source :
                         native_plan->join->probe_payload_sources) {
                        probe_max_string_byte_length = std::max<idx_t>(
                            probe_max_string_byte_length,
                            morsel.MaximumStringByteLength(source));
                    }
                    NativeBatchGuard probe_batch(native_plan->aggregate_backend,
                                                 morsel.RowCount());
                    auto probe_slots = morsel.PopulateBatch(
                        probe_batch.Get(), native_plan->aggregate_backend);
                    ApplyPreparedScalarPrograms(
                        *native_plan, state, probe_batch.Get(),
                        probe_slots);
                    const auto key_slots = slots_for_sources(
                        probe_slots, native_plan->join->probe_key_sources,
                        "probe key");
                    const auto payload_slots = slots_for_sources(
                        probe_slots, native_plan->join->probe_payload_sources,
                        "probe payload");
                    auto probe_result = native_plan->aggregate_backend
                                            ->ProbePersistentHashJoinBatchProject(
                                                *state.joined_persistent_hash_program,
                                                probe_batch.Get(), key_slots,
                                                payload_slots);
                    NativeBatchOwnership joined_batch;
                    joined_batch.backend = native_plan->aggregate_backend;
                    joined_batch.batch = probe_result.batch;
                    state.joined_persistent_probe_rows +=
                        NumericCast<int64_t>(morsel.RowCount());
                    state.joined_persistent_output_rows +=
                        probe_result.counters.output_count;
                    const auto joined_raw_columns = NumericCast<int32_t>(
                        native_plan->join->probe_payload_sources.size() +
                        native_plan->join->build_payload_sources.size());
                    const auto output_rows = NumericCast<idx_t>(
                        probe_result.counters.output_count);
                    // Every joined payload column owns a value/offset carrier,
                    // a validity byte, and at most one maximum-length string.
                    // Keep the estimate conservative for both VARCHAR sides.
                    const auto payload_columns =
                        native_plan->join->probe_payload_sources.size() +
                        native_plan->join->build_payload_sources.size();
                    const auto bytes_per_row =
                        payload_columns * (sizeof(int64_t) + 1) +
                        build_max_string_byte_length +
                        probe_max_string_byte_length;
                    idx_t cache_bytes = 0;
                    if (bytes_per_row > 0 &&
                        output_rows >
                            (NativeResidentCacheBytes() - 8) /
                                bytes_per_row) {
                        cache_bytes = NativeResidentCacheBytes() + 1;
                    } else {
                        cache_bytes = 8 + output_rows * bytes_per_row;
                    }
                    if (state.AdoptJoinedAggregateBatch(
                            joined_batch.batch, joined_raw_columns,
                            cache_bytes)) {
                        joined_batch.batch = nullptr;
                        consume_cached_joined_batch(
                            state.joined_cache_entry->batches.back());
                    } else {
                        consume_joined_batch(joined_batch.batch);
                    }
                    morsel.Reset();
                };

                auto &probe_scan = *native_plan->join->probe_scan;
                auto probe_runtime = CreateNativeScanRuntimeState(context,
                                                                  probe_scan);
                NativeJoinMorsel probe_morsel(
                    probe_scan, probe_sources, NATIVE_SCAN_MORSEL_ROWS);
                DataChunk probe_chunk;
                probe_chunk.Initialize(context.client,
                                       probe_scan.output_types);
                while (true) {
                    probe_chunk.Reset();
                    TableFunctionInput function_input(
                        probe_scan.bind_data.get(),
                        probe_runtime.local_state.get(),
                        probe_runtime.global_state.get());
                    probe_scan.function.function(context.client,
                                                 function_input, probe_chunk);
                    if (probe_chunk.size() == 0) {
                        break;
                    }
                    if (probe_morsel.WouldExceedStringBudget(probe_chunk)) {
                        process_probe_morsel(probe_morsel);
                    }
                    probe_morsel.Append(probe_chunk);
                    if (probe_morsel.Full()) {
                        process_probe_morsel(probe_morsel);
                    }
                }
                process_probe_morsel(probe_morsel);
            }
            state.CompleteJoinedAggregateCacheBuild();
            }

            for (idx_t aggregate_index = 0;
                 aggregate_index < state.joined_decimal_programs.size();
                 ++aggregate_index) {
                state.joined_decimal_results[aggregate_index] =
                    native_plan->aggregate_backend
                        ->FinalizeDecimalAffineProductSum(
                            *state.joined_decimal_programs[aggregate_index]);
            }
            chunk.SetCardinality(1);
            if (!native_plan->post_aggregate_ratios.empty()) {
                if (native_plan->post_aggregate_ratios.size() !=
                        chunk.ColumnCount() ||
                    native_plan->types.size() != chunk.ColumnCount()) {
                    throw InternalException(
                        "persistent native decimal join ratio output arity differs from the physical output");
                }
                for (idx_t output_index = 0;
                     output_index < native_plan->post_aggregate_ratios.size();
                     ++output_index) {
                    chunk.SetValue(
                        output_index, 0,
                        PostAggregateRatioValue(
                            native_plan->post_aggregate_ratios[output_index],
                            state.joined_decimal_results));
                }
            } else {
                if (chunk.ColumnCount() != 1 ||
                    native_plan->types.size() != 1 ||
                    state.joined_decimal_results.size() != 1) {
                    throw InternalException(
                        "persistent native decimal join aggregate requires one output");
                }
                chunk.SetValue(
                    0, 0,
                    DecimalAffineResultValue(
                        native_plan->types[0],
                        state.joined_decimal_results[0]));
            }
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE) {
            D_ASSERT(native_plan->join);
            D_ASSERT(native_plan->aggregate_backend);
            auto append_sources = [](vector<idx_t> &destination,
                                     const vector<idx_t> &sources) {
                for (auto source : sources) {
                    if (std::find(destination.begin(), destination.end(), source) ==
                        destination.end()) {
                        destination.push_back(source);
                    }
                }
            };
            auto slots_for_sources = [](const vector<int32_t> &resident_slots,
                                        const vector<idx_t> &sources,
                                        const char *label) {
                vector<int32_t> slots;
                slots.reserve(sources.size());
                for (auto source : sources) {
                    if (source >= resident_slots.size() || resident_slots[source] < 0) {
                        throw InternalException("native join aggregate %s source is not resident", label);
                    }
                    slots.push_back(resident_slots[source]);
                }
                return slots;
            };

            vector<idx_t> build_sources;
            append_sources(build_sources, native_plan->join->build_key_sources);
            append_sources(build_sources, native_plan->join->build_payload_sources);
            auto &build_scan = *native_plan->join->build_scan;
            auto build_runtime = CreateNativeScanRuntimeState(context, build_scan);
            NativeJoinMorsel build_morsel(build_scan, build_sources,
                                          NATIVE_JOIN_BUILD_MAX_ROWS);
            DataChunk build_chunk;
            build_chunk.Initialize(context.client, build_scan.output_types);
            while (true) {
                build_chunk.Reset();
                TableFunctionInput function_input(build_scan.bind_data.get(),
                                                  build_runtime.local_state.get(),
                                                  build_runtime.global_state.get());
                build_scan.function.function(context.client, function_input, build_chunk);
                if (build_chunk.size() == 0) {
                    break;
                }
                if (build_morsel.RowCount() > NATIVE_JOIN_BUILD_MAX_ROWS - build_chunk.size()) {
                    throw OutOfMemoryException(
                        "native join aggregate build side exceeds the %llu-row safety cap",
                        NATIVE_JOIN_BUILD_MAX_ROWS);
                }
                if (build_morsel.WouldExceedStringBudget(build_chunk) &&
                    !build_morsel.Empty()) {
                    throw OutOfMemoryException(
                        "native join aggregate build side exceeds the %llu-byte string safety cap",
                        NATIVE_STRING_MORSEL_BYTES);
                }
                build_morsel.Append(build_chunk);
            }
            if (!build_morsel.Empty()) {
                NativeBatchGuard build_batch(native_plan->aggregate_backend,
                                             build_morsel.RowCount());
                state.joined_build_slots = build_morsel.PopulateBatch(
                    build_batch.Get(), native_plan->aggregate_backend);
                state.joined_build_batch = build_batch.Release();
            }

            vector<idx_t> probe_sources;
            append_sources(probe_sources, native_plan->join->probe_key_sources);
            append_sources(probe_sources, native_plan->join->probe_payload_sources);
            append_sources(probe_sources, native_plan->filter_input_indices);
            auto process_probe_morsel = [&](NativeJoinMorsel &probe_morsel) {
                if (probe_morsel.Empty() || !state.joined_build_batch) {
                    probe_morsel.Reset();
                    return;
                }
                NativeBatchGuard probe_batch(native_plan->aggregate_backend,
                                             probe_morsel.RowCount());
                auto probe_resident_slots = probe_morsel.PopulateBatch(
                    probe_batch.Get(), native_plan->aggregate_backend);
                ApplyPreparedScalarPrograms(
                    *native_plan, state, probe_batch.Get(),
                    probe_resident_slots);
                const auto build_key_slots = slots_for_sources(
                    state.joined_build_slots, native_plan->join->build_key_sources,
                    "build key");
                const auto build_payload_slots = slots_for_sources(
                    state.joined_build_slots, native_plan->join->build_payload_sources,
                    "build payload");
                const auto probe_key_slots = slots_for_sources(
                    probe_resident_slots, native_plan->join->probe_key_sources,
                    "probe key");
                const auto probe_payload_slots = slots_for_sources(
                    probe_resident_slots, native_plan->join->probe_payload_sources,
                    "probe payload");
                NativeBatchOwnership joined_batch;
                joined_batch.backend = native_plan->aggregate_backend;
                joined_batch.batch = native_plan->aggregate_backend->ExecuteHashJoinBatchProject(
                    state.joined_build_batch, build_key_slots, build_payload_slots,
                    probe_batch.Get(), probe_key_slots, probe_payload_slots);

                vector<int32_t> predicate_slots;
                predicate_slots.reserve(native_plan->joined_string_bools.size());
                for (idx_t predicate_index = 0;
                     predicate_index < native_plan->joined_string_bools.size();
                     predicate_index++) {
                    const auto joined_input =
                        native_plan->joined_string_bools[predicate_index].joined_input_index;
                    predicate_slots.push_back(
                        native_plan->aggregate_backend->ApplyStringFilterAppendBool(
                            *state.joined_string_bool_programs[predicate_index],
                            joined_batch.batch, NumericCast<int32_t>(joined_input)));
                }
                for (idx_t aggregate_index = 0;
                     aggregate_index < native_plan->joined_decimal_aggregates.size();
                     aggregate_index++) {
                    const auto &aggregate =
                        native_plan->joined_decimal_aggregates[aggregate_index];
                    int32_t predicate_slot = -1;
                    if (aggregate.predicate_bool_index >= 0) {
                        const auto predicate_index =
                            NumericCast<idx_t>(aggregate.predicate_bool_index);
                        if (predicate_index >= predicate_slots.size()) {
                            throw InternalException(
                                "native join aggregate predicate slot is out of range");
                        }
                        predicate_slot = predicate_slots[predicate_index];
                    }
                    native_plan->aggregate_backend->UpdateDecimalAffineProductSumFromBatch(
                        *state.joined_decimal_programs[aggregate_index], joined_batch.batch,
                        NumericCast<int32_t>(aggregate.lhs_input_index),
                        NumericCast<int32_t>(aggregate.rhs_input_index), predicate_slot);
                }
                probe_morsel.Reset();
            };

            if (state.joined_build_batch) {
                auto &probe_scan = *native_plan->join->probe_scan;
                auto probe_runtime = CreateNativeScanRuntimeState(context, probe_scan);
                NativeJoinMorsel probe_morsel(probe_scan, probe_sources,
                                              NATIVE_SCAN_MORSEL_ROWS);
                DataChunk probe_chunk;
                probe_chunk.Initialize(context.client, probe_scan.output_types);
                while (true) {
                    probe_chunk.Reset();
                    TableFunctionInput function_input(probe_scan.bind_data.get(),
                                                      probe_runtime.local_state.get(),
                                                      probe_runtime.global_state.get());
                    probe_scan.function.function(context.client, function_input, probe_chunk);
                    if (probe_chunk.size() == 0) {
                        break;
                    }
                    if (probe_morsel.WouldExceedStringBudget(probe_chunk)) {
                        process_probe_morsel(probe_morsel);
                    }
                    probe_morsel.Append(probe_chunk);
                    if (probe_morsel.Full()) {
                        process_probe_morsel(probe_morsel);
                    }
                }
                process_probe_morsel(probe_morsel);
            }

            for (idx_t aggregate_index = 0;
                 aggregate_index < state.joined_decimal_programs.size(); aggregate_index++) {
                state.joined_decimal_results[aggregate_index] =
                    native_plan->aggregate_backend->FinalizeDecimalAffineProductSum(
                        *state.joined_decimal_programs[aggregate_index]);
            }
            if (native_plan->post_aggregate_ratios.size() != chunk.ColumnCount()) {
                throw InternalException(
                    "native join aggregate ratio output arity differs from the physical output");
            }
            chunk.SetCardinality(1);
            for (idx_t output_index = 0;
                 output_index < native_plan->post_aggregate_ratios.size(); output_index++) {
                chunk.SetValue(output_index, 0,
                               PostAggregateRatioValue(
                                   native_plan->post_aggregate_ratios[output_index],
                                   state.joined_decimal_results));
            }
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
            if (state.ordered_scan_exhausted) {
                return SourceResultType::FINISHED;
            }
            if (!state.ordered_scan_prepared &&
                TryGpuFilteredTopN(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "filtered_order_topn");
                state.ordered_scan_prepared = true;
                state.ordered_scan_exhausted = true;
                return SourceResultType::FINISHED;
            }
            if (!CanUseOrderedPersistentTopN(*native_plan)) {
                InitializeOrderedCandidateColumns(state, *native_plan);
            }
            if (!state.ordered_scan_prepared) {
                if (state.resident_cache_hit && CanUseOrderedResidentCache(*native_plan)) {
                    for (auto &cached : state.resident_cache_entry->batches) {
                        if (CanUseOrderedPersistentTopN(*native_plan)) {
                            if (!cached.dictionary_sidecars_retained) {
                                throw InternalException(
                                    "ordered persistent resident input lost dictionary sidecars");
                            }
                            native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                            ApplyPreparedScalarPrograms(
                                *native_plan, state, cached.batch, cached.resident_slots, &cached, false);
                            if (state.resident_cache_entry->batches.size() == 1 &&
                                TryPrepareRowTopNWindow(
                                    *native_plan, cached, *state.varchar_dictionary_ledger)) {
                                const auto *dictionary = state.WarmVarcharDictionaryRequest(
                                    native_plan->ordered_output_sources[0]);
                                if (!dictionary) {
                                    throw InternalException("row Top-N window has no payload dictionary");
                                }
                                auto output = ExecuteRowTopNWindow(
                                    *native_plan, cached, dictionary->handle,
                                    *state.varchar_dictionary_ledger);
                                state.ordered_row_topn_count = NumericCast<int64_t>(output.column.validity.size());
                                state.ordered_row_topn_outputs.clear();
                                state.ordered_row_topn_outputs.push_back(std::move(output.column));
                                state.ordered_row_window_output_lease = std::move(output.reservation);
                                state.ordered_row_window_used = true;
                                const auto metrics = native_plan->aggregate_backend->RowTopNPipelineMetrics(
                                    *cached.row_topn_window->program);
                                state.hook_state_ref->RecordCudaGraph(
                                    native_plan->cuda_graph_policy, true, true, true,
                                    NumericCast<idx_t>(metrics.replay_count), "ROW_TOPN_WINDOW_REPLAY");
                                state.hook_state_ref->RecordAggregateBatchCache(
                                    true, state.resident_cache_entry->byte_size +
                                    cached.row_topn_window->reservation.Bytes() +
                                    (cached.numeric_order_ranks ? cached.numeric_order_ranks->Bytes() : 0));
                                continue;
                            }
                            EnsureOrderedRowTopNProgram(
                                *native_plan, state, cached.resident_slots);
                            native_plan->aggregate_backend->UpdateRowTopN(
                                *state.ordered_row_topn_program, cached.batch);
                            RecordNumericFilterGraphProfile(*native_plan, state);
                            continue;
                        }
                        if (!cached.ordered_host_columns) {
                            throw InternalException("ordered resident input has no host key columns");
                        }
                        native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                        ApplyPreparedScalarPrograms(*native_plan, state,
                            cached.batch, cached.resident_slots, &cached);
                        vector<tqex_sort_batch_key_spec> sort_keys;
                        for (const auto &key : native_plan->ordered_sort_keys) {
                            sort_keys.push_back({cached.resident_slots[key.source_index],
                                SortScalarTypeForLogical(key.type), key.order_type != 0 ? 1 : 0,
                                key.null_order != 0 ? 1 : 0});
                        }
                        const auto selected = OrderedSortRowIndices(
                            *native_plan, cached.batch, sort_keys);
                        for (auto row : selected) {
                            for (idx_t candidate = 0;
                                 candidate < state.ordered_candidate_columns.size(); ++candidate) {
                                const auto source = OrderedCandidateSourceIndex(*native_plan, candidate);
                                state.ordered_candidate_columns[candidate].AppendValue(
                                    (*cached.ordered_host_columns)[source].ValueAt(
                                        NumericCast<idx_t>(row), native_plan->scan->output_types[source]));
                            }
                        }
                        PruneOrderedCandidates(state, *native_plan);
                        ++state.ordered_candidate_runs;
                    }
                } else {
                auto &scan = *native_plan->scan;
                const auto parallel_threads = NativeScanParallelThreads(
                    *native_plan, state.scan_global_state.get(),
                    state.DictionaryCodedGroupKeysAvailable(*native_plan));
                const bool window_ready = (parallel_threads > 1 &&
                    TryTimestampPrefixWindow(context, *native_plan, state, parallel_threads)) ||
                    TryOrderedRangeWindow(context, *native_plan, state, parallel_threads);
                if (!window_ready && parallel_threads > 1) {
                    auto &local_state =
                        input.local_state.Cast<TqexExecutionLocalSourceState>();
                    // A single raw binary column can use the bounded scan
                    // even when a cached dictionary exists. Other windows
                    // retain their current dictionary selection.
                    const bool keep_binary_raw =
                        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::AUTO &&
                        !state.resident_cache_hit && !state.resident_cache_build &&
                        !native_plan->filter_program && native_plan->filter_clauses.empty() &&
                        !native_plan->expression_program && !native_plan->fused_expression_program &&
                        native_plan->expression_instructions.empty() && !native_plan->string_case &&
                        native_plan->string_transforms.empty() && CanUseOrderedPersistentTopN(*native_plan) &&
                        OrderedWindowLimit(*native_plan) <= 32 &&
                        native_plan->aggregate_backend.Metadata()->DeviceIndex() == 0 &&
                        IsSingleBinaryNonemptyWindow(*native_plan) &&
                        native_plan->aggregate_backend.Metadata()->HostWindowAPI();
                    NativeScanMorsel morsel(*native_plan, state,
                        keep_binary_raw || state.CanPreferRawTimestampWindow(*native_plan));
                    Value bound;
                    const auto &lead = native_plan->ordered_sort_keys.front();
                    const bool feedback = morsel.CanUseHostWindow(state) && !lead.null_order &&
                        (morsel.RequiresRawStrings() || (native_plan->ordered_late_materialized && state.window_storage_bound));
                    const bool profile_window = feedback && std::getenv("TQEX_BOUND_PROFILE");
                    auto phase = std::chrono::steady_clock::now();
                    auto log_phase = [&](const char *name, idx_t rows) {
                        if (!profile_window) return;
                        const auto now = std::chrono::steady_clock::now();
                        std::fprintf(stderr, "window phase=%s rows=%llu ms=%.3f\n", name,
                            (unsigned long long)rows, std::chrono::duration<double, std::milli>(now-phase).count());
                        phase = now;
                    };
                    const bool parallel_seed = feedback && native_plan->ordered_late_materialized;
                    TableFilterSet nonempty_scan_filters;
                    NativeScanRuntimeState nonempty_runtime;
                    if (feedback && IsSingleBinaryNonemptyWindow(*native_plan)) {
                        nonempty_runtime = CreateNativeScanRuntimeState(context, scan, &nonempty_scan_filters);
                    }
                    const bool binary_nonempty = nonempty_runtime.local_state && nonempty_runtime.global_state;
                    if (profile_window && binary_nonempty) std::fprintf(stderr, "window fused_nonempty=1\n");
                    auto *parallel_global = binary_nonempty ? nonempty_runtime.global_state.get() :
                                                              state.scan_global_state.get();
                    auto *parallel_local = binary_nonempty ? nonempty_runtime.local_state.get() :
                                                             local_state.scan_local_state.get();
                    if (feedback && !parallel_seed) {
                        DataChunk seed;
                        seed.Initialize(context.client, scan.output_types);
                        idx_t seed_rows = 0;
                        SelectionVector seed_selection(binary_nonempty ? STANDARD_VECTOR_SIZE : 0);
                        const auto seed_target = native_plan->ordered_late_materialized ? OrderedWindowLimit(*native_plan) : 4096;
                        while (seed_rows < seed_target) {
                            seed.Reset();
                            TableFunctionInput args(scan.bind_data.get(), parallel_local, parallel_global);
                            scan.function.function(context.client, args, seed);
                            if (!seed.size()) break;
                            if (binary_nonempty) {
                                const auto selected = SelectNonemptyPrefix(seed, nullptr, seed_selection);
                                if (!selected) continue;
                                seed.Slice(seed_selection, selected);
                            }
                            if (morsel.WouldExceedStringBudget(seed)) morsel.FlushOrdered(state);
                            morsel.Append(seed);
                            seed_rows += seed.size();
                        }
                        log_phase("seed", seed_rows);
                        morsel.FlushOrdered(state, &bound);
                        state.PublishStorageBound(bound, lead.order_type);
                        log_phase("select", seed_rows);
                    }
                    ParallelChunkScan scan_source(
                        context, scan, parallel_global, parallel_threads, parallel_local,
                        morsel.RequiresRawStrings(), feedback ? &lead : nullptr, bound.IsNull() ? nullptr : &bound,
                        binary_nonempty ? &nonempty_scan_filters : state.window_scan_filters.get(),
                        DConstants::INVALID_INDEX, false, binary_nonempty);
                    idx_t since_feedback = 0, forwarded = 0, updates = 0;
                    while (auto *scan_chunk = scan_source.Next()) {
                        if (morsel.WouldExceedStringBudget(*scan_chunk)) {
                            morsel.FlushOrdered(state);
                        }
                        morsel.Append(*scan_chunk);
                        since_feedback += scan_chunk->size();
                        forwarded += scan_chunk->size();
                        const auto feedback_rows = parallel_seed && !updates ? OrderedWindowLimit(*native_plan) :
                            idx_t(native_plan->ordered_late_materialized ? 32 : 4096);
                        if (feedback && since_feedback >= feedback_rows) {
                            Value next;
                            morsel.FlushOrdered(state, &next);
                            scan_source.PublishBound(next);
                            state.PublishStorageBound(next, lead.order_type);
                            since_feedback = 0;
                            ++updates;
                        } else if (morsel.Full()) {
                            morsel.FlushOrdered(state);
                        }
                    }
                    morsel.FlushOrdered(state);
                    log_phase("scan_and_merge", forwarded);
                    if (feedback && std::getenv("TQEX_BOUND_PROFILE")) std::fprintf(stderr, "feedback forwarded=%llu checkpoints=%llu\n", (unsigned long long)forwarded, (unsigned long long)updates);
                } else if (!window_ready) {
                    auto &local_state =
                        input.local_state.Cast<TqexExecutionLocalSourceState>();
                    DataChunk scan_chunk;
                    scan_chunk.Initialize(context.client, scan.output_types);
                    NativeScanMorsel morsel(*native_plan, state);
                    while (true) {
                        scan_chunk.Reset();
                        TableFunctionInput function_input(
                            scan.bind_data.get(),
                            local_state.scan_local_state.get(),
                            state.scan_global_state.get());
                        scan.function.function(context.client, function_input,
                                               scan_chunk);
                        if (scan_chunk.size() == 0) {
                            break;
                        }
                        if (morsel.WouldExceedStringBudget(scan_chunk)) {
                            morsel.FlushOrdered(state);
                        }
                        morsel.Append(scan_chunk);
                        if (morsel.Full()) {
                            morsel.FlushOrdered(state);
                        }
                    }
                    morsel.FlushOrdered(state);
                }
                }
                state.CompleteVarcharDictionaryBuilds(*native_plan);
                state.CompleteResidentCacheBuild();

                state.ordered_output_offset = 0;
                if (state.ordered_row_window_used) {
                    // The prepared window already exported this query's result.
                } else if (state.ordered_row_topn_program) {
                    state.ordered_row_topn_outputs =
                        native_plan->aggregate_backend->FinalizeRowTopN(
                            *state.ordered_row_topn_program,
                            state.ordered_row_topn_count);
                    if (state.ordered_row_topn_outputs.size() != 1 ||
                        state.ordered_row_topn_count < 0 ||
                        state.ordered_row_topn_count >
                            static_cast<int64_t>(
                                TQEX_ROW_TOPN_MAX_WINDOW)) {
                        throw InternalException(
                            "persistent ordered VARCHAR Top-N finalize contract differs");
                    }
                } else {
                    const auto candidate_count =
                        state.ordered_candidate_columns.empty()
                            ? idx_t(0)
                            : state.ordered_candidate_columns[0].RowCount();
                    for (auto &column : state.ordered_candidate_columns) {
                        D_ASSERT(column.RowCount() == candidate_count);
                    }
                    state.ordered_sorted_indices.clear();
                    if (candidate_count > 0) {
                        if (state.ordered_candidate_runs == 1) {
                            // A single run already has the query's ordering and
                            // bounded window. Only multiple runs require merging.
                            state.ordered_sorted_indices.resize(candidate_count);
                            std::iota(state.ordered_sorted_indices.begin(),
                                      state.ordered_sorted_indices.end(), int64_t(0));
                        } else {
                        NativeBatchGuard sort_batch(
                            native_plan->aggregate_backend, candidate_count);
                        vector<tqex_sort_batch_key_spec> sort_keys;
                        sort_keys.reserve(
                            native_plan->ordered_sort_keys.size());
                        for (idx_t index = 0;
                             index < native_plan->ordered_sort_keys.size();
                             index++) {
                            auto &candidate_column =
                                state.ordered_candidate_columns[index];
                            int32_t slot = -1;
                            if (candidate_column.ScalarType() ==
                                TQEX_BATCH_SCALAR_STRING) {
                                slot = native_plan->aggregate_backend
                                           ->AddBatchStringColumn(
                                               sort_batch.Get(),
                                               candidate_column.StringOffsets(),
                                               candidate_column.StringBytes(),
                                               candidate_column.StringByteLength(),
                                               candidate_column.Validity(),
                                               nullptr);
                            } else {
                                slot = native_plan->aggregate_backend
                                           ->AddBatchColumn(
                                               sort_batch.Get(),
                                               candidate_column.Data(),
                                               candidate_column.ScalarType(),
                                               candidate_column.Validity());
                            }
                            const auto &key_spec =
                                native_plan->ordered_sort_keys[index];
                            sort_keys.push_back(
                                {slot,
                                 SortScalarTypeForLogical(key_spec.type),
                                 key_spec.order_type != 0 ? 1 : 0,
                                 key_spec.null_order != 0 ? 1 : 0});
                        }
                        state.ordered_sorted_indices = OrderedSortRowIndices(
                            *native_plan, sort_batch.Get(), sort_keys);
                        }
                        state.ordered_output_offset = NumericCast<idx_t>(
                            std::min<int64_t>(
                                std::max<int64_t>(
                                    native_plan->ordered_offset, 0),
                                NumericCast<int64_t>(
                                    state.ordered_sorted_indices.size())));
                    }
                }
                state.ordered_scan_prepared = true;
            }
            if (state.ordered_row_window_used || state.ordered_row_topn_program) {
                if (state.ordered_output_offset >=
                    NumericCast<idx_t>(state.ordered_row_topn_count)) {
                    state.ordered_scan_exhausted = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(
                    STANDARD_VECTOR_SIZE,
                    NumericCast<idx_t>(state.ordered_row_topn_count) -
                        state.ordered_output_offset);
                chunk.SetCardinality(output_count);
                for (idx_t row = 0; row < output_count; ++row) {
                    chunk.SetValue(
                        0, row,
                        OrderedRowTopNStringValue(
                            state.ordered_row_topn_outputs[0],
                            NumericCast<int64_t>(
                                state.ordered_output_offset + row),
                            state.ordered_row_topn_count));
                }
                state.ordered_output_offset += output_count;
                if (state.ordered_output_offset >=
                    NumericCast<idx_t>(state.ordered_row_topn_count)) {
                    state.ordered_scan_exhausted = true;
                    return SourceResultType::FINISHED;
                }
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (state.ordered_output_offset >= state.ordered_sorted_indices.size()) {
                state.ordered_scan_exhausted = true;
                return SourceResultType::FINISHED;
            }
            const auto output_count =
                MinValue<idx_t>(STANDARD_VECTOR_SIZE,
                                state.ordered_sorted_indices.size() - state.ordered_output_offset);
            if (native_plan->ordered_late_materialized) {
                if (native_plan->ordered_output_sources.size() != 1) {
                    throw InternalException(
                        "late-materialized ordered scan must retain exactly one rowid payload");
                }
                const auto rowid_candidate_index = native_plan->ordered_sort_keys.size();
                const auto rowid_source = native_plan->ordered_output_sources[0];
                if (rowid_source >= native_plan->scan->output_types.size()) {
                    throw InternalException(
                        "late-materialized ordered rowid source is out of range");
                }
                vector<int64_t> ordered_rowids;
                ordered_rowids.reserve(output_count);
                for (idx_t row = 0; row < output_count; row++) {
                    const auto sorted_index = NumericCast<idx_t>(
                        state.ordered_sorted_indices[state.ordered_output_offset + row]);
                    auto value = state.ordered_candidate_columns[rowid_candidate_index]
                                     .ValueAt(sorted_index,
                                              native_plan->scan->output_types[rowid_source]);
                    if (value.IsNull()) {
                        throw InternalException(
                            "late-materialized ordered scan produced a NULL rowid");
                    }
                    ordered_rowids.push_back(value.GetValue<int64_t>());
                }
                FetchLateMaterializedRows(context, chunk, *native_plan, ordered_rowids);
            } else {
                chunk.SetCardinality(output_count);
                D_ASSERT(native_plan->ordered_output_sources.size() == chunk.ColumnCount());
                for (idx_t row = 0; row < output_count; row++) {
                    const auto sorted_index =
                        state.ordered_sorted_indices[state.ordered_output_offset + row];
                    for (idx_t output_index = 0;
                         output_index < native_plan->ordered_output_sources.size(); output_index++) {
                        const auto candidate_index =
                            native_plan->ordered_sort_keys.size() + output_index;
                        chunk.SetValue(
                            output_index, row,
                            state.ordered_candidate_columns[candidate_index].ValueAt(
                                sorted_index, native_plan->types[output_index]));
                    }
                }
            }
            state.ordered_output_offset += output_count;
            if (state.ordered_output_offset >= state.ordered_sorted_indices.size()) {
                state.ordered_scan_exhausted = true;
                return SourceResultType::FINISHED;
            }
            return SourceResultType::HAVE_MORE_OUTPUT;
        }
        if (native_plan->kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
            if (state.grouped_finished) {
                return SourceResultType::FINISHED;
            }
            CompactKeyLayout compact_layout;
            if (!state.grouped_prepared && TryTlPairHeavyScan(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "grouped_pair_heavy_agg");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryIntDistinctStream(context, *native_plan, state, chunk)) {
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryNumericStream(context, *native_plan, state, chunk)) {
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryTlStringKeyAggScan(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "grouped_string_key_agg");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryFusedLengths(context, *native_plan, state, chunk)) {
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryTlStringCountTopNScan(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "grouped_string_count_topn");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryGpuSelectiveGrouped(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "selective_grouped_topn");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryGpuStringGroupedScan(context, *native_plan, state, chunk)) {
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryPairStatsScan(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "streaming_pair_stats");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryFixedTemporalCount(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "streaming_temporal_count");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TrySparseFixedKeyCount(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "streaming_sparse_fixed_count");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && CompactCountAdmitted(*native_plan, state, compact_layout)) {
                if (RunCompactCount(context, *native_plan, chunk, compact_layout)) {
                    hook_state->RecordExecutionPath(
                        "fused",
                        compact_layout.case_key != DConstants::INVALID_INDEX
                            ? "streaming_compact_case"
                            : "streaming_compact_count");
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
            }
            if (!state.grouped_prepared && TryTlStreamedTextGroupedScan(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "filtered_string_contains_grouped_agg");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (!state.grouped_prepared && TryStreamedTextMinScan(context, *native_plan, state, chunk)) {
                hook_state->RecordExecutionPath("fused", "streaming_text_min");
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            if (state.prefer_owned_text_count) {
                // If fast streaming paths did not complete, resume the ordinary
                // native scan and its deferred dictionary build (unfiltered only).
                state.prefer_owned_text_count = false;
                if (!state.varchar_dictionary_hit_mode && !ScanFiltersPushed(*native_plan)) {
                    state.InitializeVarcharDictionaryBuilders(*native_plan);
                }
            }
            input.local_state.Cast<TqexExecutionLocalSourceState>().EnsureInitialized(context, state, *native_plan);
            if (native_plan->aggregate_backend.full.valid()) {
                state.EnsureDeferredProgramsPrepared(*native_plan);
            }
            if (state.generic_grouped_deferred) {
                state.InitializeGenericGroupedState(*native_plan);
                state.generic_grouped_deferred = false;
            }
            if (state.grouped_topn_pipeline_hit) {
                if (!state.grouped_prepared) {
                    if (!state.resident_cache_entry ||
                        !state.resident_cache_entry
                             ->grouped_topn_pipeline) {
                        throw InternalException(
                            "grouped Top-N CUDA Graph cache hit lost its program");
                    }
                    native_plan->aggregate_backend
                        ->ReplayGroupedTopNPipeline(
                            *state.resident_cache_entry
                                 ->grouped_topn_pipeline);
                    state.grouped_topn_pipeline_rows =
                        native_plan->aggregate_backend
                            ->ExportGroupedTopNPipeline(
                                *state.resident_cache_entry
                                     ->grouped_topn_pipeline);
                    const auto metrics =
                        native_plan->aggregate_backend
                            ->GroupedTopNPipelineMetrics(
                                *state.resident_cache_entry
                                     ->grouped_topn_pipeline);
                    if (!metrics.captured ||
                        !metrics.last_replay_used_graph ||
                        metrics.output_row_count != NumericCast<int64_t>(
                            state.grouped_topn_pipeline_rows.size())) {
                        throw InternalException(
                            "grouped Top-N CUDA Graph replay metrics are invalid");
                    }
                    state.resident_cache_entry
                        ->grouped_topn_pipeline_metrics = metrics;
                    state.hook_state_ref->RecordCudaGraph(
                        native_plan->cuda_graph_policy, true, true, true,
                        NumericCast<idx_t>(metrics.graph_replay_count),
                        "HIT");
                    state.grouped_output_offset = 0;
                    state.grouped_prepared = true;
                }
                if (state.grouped_output_offset >=
                    state.grouped_topn_pipeline_rows.size()) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(
                    STANDARD_VECTOR_SIZE,
                    state.grouped_topn_pipeline_rows.size() -
                        state.grouped_output_offset);
                chunk.SetCardinality(output_count);
                for (idx_t row = 0; row < output_count; ++row) {
                    const auto &result =
                        state.grouped_topn_pipeline_rows[
                            state.grouped_output_offset + row];
                    chunk.SetValue(
                        0, row,
                        GroupedKeyValue(
                            GroupedKeyType(*native_plan, 0), result.key0));
                    chunk.SetValue(
                        1, row,
                        GroupedKeyValue(
                            GroupedKeyType(*native_plan, 1), result.key1));
                    chunk.SetValue(
                        2, row,
                        GroupedPipelineIntegerValue(
                            native_plan->types[2], result.count));
                    chunk.SetValue(
                        3, row,
                        GroupedPipelineIntegerValue(
                            native_plan->types[3], result.sum));
                    chunk.SetValue(
                        4, row, Value::DOUBLE(result.avg_value));
                }
                state.grouped_output_offset += output_count;
                if (state.grouped_output_offset >=
                    state.grouped_topn_pipeline_rows.size()) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            // A filtered multi-key COUNT cannot run over the unfiltered
            // resident batch: the prepared program has no predicate pass.
            // Build and admit its dense filtered input first, then let the
            // normal prepared-window branch replay it. A rejected build falls
            // through to the ordinary native aggregate path.
            if (state.filtered_resident_input_swap &&
                state.prepared_multi_count_window_candidate &&
                !state.prepared_count_window_enabled &&
                !state.prepared_multi_count_window_enabled &&
                state.resident_cache_entry &&
                state.resident_cache_entry->batches.size() == 1) {
                auto &cached = state.resident_cache_entry->batches[0];
                if (state.TryBuildFilteredResidentInput(*native_plan, cached) &&
                    cached.filtered_input &&
                    cached.filtered_input->prepared_multi_count_window) {
                    state.prepared_multi_count_window_enabled = true;
                }
            }
            if (state.prepared_multi_count_window_enabled &&
                !state.prepared_count_window_enabled &&
                state.resident_cache_entry &&
                state.resident_cache_entry->batches.size() == 1) {
                auto &cached = state.resident_cache_entry->batches[0];
                const auto dense_ready = state.filtered_resident_input_swap &&
                    cached.filtered_input &&
                    cached.filtered_input->prepared_multi_count_window;
                if (!cached.prepared_multi_count_window && !dense_ready) {
                    state.prepared_multi_count_window_enabled = false;
                }
            }
            if (state.prepared_count_window_enabled || state.prepared_multi_count_window_enabled ||
                state.prepared_multi_distinct_window_enabled || state.prepared_avg_window_enabled) {
                if (!state.grouped_window_executed) {
                    auto &cached = state.resident_cache_entry->batches[0];
                    // Opt-in phase breakdown for the prepared window families;
                    // see TQEX_PREPARED_WINDOW_PHASE_TRACE. One warm replay
                    // bundles the dense-input swap, the literal predicate pass
                    // and the native call, so a single total cannot attribute
                    // the fixed cost it pays.
                    const auto *window_trace_setting =
                        std::getenv("TQEX_PREPARED_WINDOW_PHASE_TRACE");
                    const bool window_trace = window_trace_setting &&
                        std::strcmp(window_trace_setting, "1") == 0;
                    std::chrono::steady_clock::time_point window_phase_start {};
                    std::chrono::steady_clock::time_point window_phase_input {};
                    std::chrono::steady_clock::time_point window_phase_predicates {};
                    if (window_trace) {
                        window_phase_start = window_phase_input =
                            window_phase_predicates = std::chrono::steady_clock::now();
                    }
                    // The optional dense replay input already carries this
                    // plan's literal predicate selection, so repeating the
                    // whole-scan predicate pass below would only redo work it
                    // holds. It is empty unless a run asked for the swap, and
                    // a rejected materialization falls back right here.
                    const auto dense_input = state.filtered_resident_input_swap &&
                        state.TryBuildFilteredResidentInput(*native_plan, cached);
                    if (window_trace) {
                        window_phase_input = std::chrono::steady_clock::now();
                    }
                    if (!dense_input) {
                        state.ReplayPreparedPredicates(*native_plan, cached);
                    }
                    if (window_trace) {
                        window_phase_predicates = std::chrono::steady_clock::now();
                    }
                    if (state.prepared_avg_window_enabled) {
                        // Predicates are re-evaluated above. The immutable
                        // length feature belongs to the prepared AVG program;
                        // do not re-run ApplyPreparedStringTransforms here.
                        const auto &cache = *cached.prepared_avg_window;
                        if (!state.varchar_dictionary_registry || !cache.source_dictionary.Valid()) {
                            throw InternalException("prepared AVG lost its dictionary accounting owner");
                        }
                        // A preceding string predicate may have published a
                        // new dictionary-owned LUT since constructor admission.
                        // Pay that persistent growth before reporting success.
                        const auto source_metrics = cache.source_dictionary.Backend()->StringDictionaryMetrics(
                            *cache.source_dictionary.Program());
                        if (source_metrics.current_live_payload_bytes < 0) {
                            throw InternalException("prepared AVG source payload accounting is invalid");
                        }
                        string accounting_reason;
                        if (!state.varchar_dictionary_registry->EnsurePayloadAccounted(
                                cache.source_dictionary, source_metrics.current_live_payload_bytes, accounting_reason)) {
                            throw OutOfMemoryException("prepared AVG dictionary growth admission failed: " + accounting_reason);
                        }
                        state.grouped_window_columns = ExecutePreparedAvgWindowSQL(
                            *native_plan, state.prepared_avg_window_shape, cached.batch, *cached.prepared_avg_window);
                        const auto metrics = native_plan->aggregate_backend->PreparedAvgWindowMetrics(*cache.program);
                        state.hook_state_ref->RecordCudaGraph(native_plan->cuda_graph_policy, true, true,
                            metrics.last_replay_used_graph != 0, NumericCast<idx_t>(metrics.replay_count),
                            "PREPARED_AVG_WINDOW_REPLAY");
                        state.hook_state_ref->RecordAggregateBatchCache(true,
                            state.resident_cache_entry->byte_size + cache.reservation.Bytes());
                    } else if (state.prepared_multi_distinct_window_enabled) {
                        state.grouped_window_columns = ExecutePreparedMultiDistinctWindowSQL(
                            *native_plan, state.prepared_multi_distinct_window_shape, cached.batch,
                            *cached.prepared_multi_distinct_window);
                        const auto &cache = *cached.prepared_multi_distinct_window;
                        const auto metrics = native_plan->aggregate_backend->PreparedMultiDistinctWindowMetrics(*cache.program);
                        state.hook_state_ref->RecordCudaGraph(native_plan->cuda_graph_policy, true, true,
                            metrics.last_replay_used_graph != 0, NumericCast<idx_t>(metrics.replay_count),
                            "PREPARED_MULTI_DISTINCT_WINDOW_REPLAY");
                        state.hook_state_ref->RecordAggregateBatchCache(true,
                            state.resident_cache_entry->byte_size + cache.reservation.Bytes());
                    } else if (state.prepared_multi_count_window_enabled) {
                        const auto *replay_batch = cached.batch;
                        const auto *replay_cache =
                            cached.prepared_multi_count_window.get();
                        if (dense_input) {
                            replay_batch = cached.filtered_input->batch;
                            replay_cache =
                                cached.filtered_input->prepared_multi_count_window.get();
                        }
                        state.grouped_window_columns = ExecutePreparedMultiCountWindowSQL(
                            *native_plan, state.prepared_multi_count_window_shape,
                            replay_batch, *replay_cache);
                        const auto window_phase_execute =
                            window_trace ? std::chrono::steady_clock::now()
                                         : window_phase_predicates;
                        const auto &cache = *replay_cache;
                        const auto metrics = native_plan->aggregate_backend->PreparedMultiCountWindowMetrics(*cache.program);
                        state.hook_state_ref->RecordCudaGraph(native_plan->cuda_graph_policy, true, true,
                            metrics.last_replay_used_graph != 0, NumericCast<idx_t>(metrics.replay_count),
                            "PREPARED_MULTI_COUNT_WINDOW_REPLAY");
                        const auto case_category_bytes = cached.string_case_category_cache
                            ? cached.string_case_category_cache->OwnedBytes() : idx_t(0);
                        // Charge every byte this resident entry still holds
                        // for the family. The whole-morsel program stays
                        // resident even when the dense input replaces its
                        // replay, so the dense copy reports as growth.
                        auto resident_bytes =
                            state.resident_cache_entry->byte_size +
                            cache.reservation.Bytes() + case_category_bytes;
                        if (dense_input) {
                            if (cached.prepared_multi_count_window) {
                                resident_bytes += cached.prepared_multi_count_window->reservation.Bytes();
                            }
                            resident_bytes += cached.filtered_input->reservation.Bytes();
                        }
                        state.hook_state_ref->RecordAggregateBatchCache(
                            true, resident_bytes);
                        if (window_trace) {
                            const auto window_phase_end = std::chrono::steady_clock::now();
                            const auto micros = [](const std::chrono::steady_clock::time_point &from,
                                                   const std::chrono::steady_clock::time_point &to) {
                                return std::chrono::duration_cast<
                                           std::chrono::duration<double, std::micro>>(to - from)
                                    .count();
                            };
                            std::fprintf(stderr,
                                "TQEX_PREPARED_WINDOW_PHASE_TRACE phase=operator "
                                "family=multi_count dense=%d rows=%lld of=%lld "
                                "input_us=%.1f predicates_us=%.1f execute_us=%.1f "
                                "record_us=%.1f host_total_us=%.1f\n",
                                int(dense_input),
                                static_cast<long long>(dense_input
                                    ? cached.filtered_input->row_count
                                    : cached.row_count),
                                static_cast<long long>(cached.row_count),
                                micros(window_phase_start, window_phase_input),
                                micros(window_phase_input, window_phase_predicates),
                                micros(window_phase_predicates, window_phase_execute),
                                micros(window_phase_execute, window_phase_end),
                                micros(window_phase_start, window_phase_end));
                        }
                    } else {
                    // The dense predicate selection replaces the whole-morsel
                    // batch for this family too, once it was admitted.
                    const auto *replay_batch = cached.batch;
                    const auto *replay_cache = cached.prepared_count_window.get();
                    if (dense_input && cached.filtered_input->prepared_count_window) {
                        replay_batch = cached.filtered_input->batch;
                        replay_cache = cached.filtered_input->prepared_count_window.get();
                    }
                    state.grouped_window_columns = ExecutePreparedCountWindowSQL(
                        *native_plan, state.prepared_count_window_shape, replay_batch, *replay_cache);
                    const auto &cache = *replay_cache;
                    const auto metrics = native_plan->aggregate_backend->PreparedCountWindowMetrics(*cache.program);
                    state.hook_state_ref->RecordCudaGraph(native_plan->cuda_graph_policy, true, true,
                        metrics.last_replay_used_graph != 0, NumericCast<idx_t>(metrics.replay_count),
                        "PREPARED_COUNT_WINDOW_REPLAY");
                    // Charge both programs and the dense copy whenever the dense
                    // input replaced the whole-morsel one.
                    auto count_resident_bytes =
                        state.resident_cache_entry->byte_size + cache.reservation.Bytes();
                    if (replay_cache != cached.prepared_count_window.get()) {
                        count_resident_bytes +=
                            cached.prepared_count_window->reservation.Bytes() +
                            cached.filtered_input->reservation.Bytes();
                    }
                    state.hook_state_ref->RecordAggregateBatchCache(true, count_resident_bytes);
                    }
                    state.grouped_window_executed = true;
                }
                const auto rows = state.grouped_window_columns.empty() ? idx_t(0) :
                                  state.grouped_window_columns[0].size();
                const auto count = std::min<idx_t>(STANDARD_VECTOR_SIZE, rows - state.grouped_output_offset);
                chunk.SetCardinality(count);
                for (idx_t column = 0; column < state.grouped_window_columns.size(); ++column) {
                    for (idx_t row = 0; row < count; ++row) {
                        chunk.SetValue(column, row, state.grouped_window_columns[column][state.grouped_output_offset + row]);
                    }
                }
                state.grouped_output_offset += count;
                return count ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
            }
            if (state.grouped_distinct_window_enabled) {
                if (!state.grouped_window_executed) {
                    auto &cached = state.resident_cache_entry->batches[0];
                    native_plan->aggregate_backend->TruncateBatchColumns(cached.batch, cached.raw_column_count);
                    native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                    ApplyPreparedScalarPrograms(*native_plan, state, cached.batch, cached.resident_slots, &cached, false);
                    state.grouped_window_columns = ExecuteGroupedDistinctWindow(*native_plan, cached);
                    const auto &cache = *cached.grouped_distinct_window;
                    const auto metrics = native_plan->aggregate_backend->GroupedTopNV2Metrics(*cache.program);
                    state.hook_state_ref->RecordCudaGraph(native_plan->cuda_graph_policy, true, true,
                        metrics.last_replay_used_graph != 0, NumericCast<idx_t>(metrics.replay_count),
                        "GROUPED_DISTINCT_WINDOW_REPLAY");
                    state.hook_state_ref->RecordAggregateBatchCache(true,
                        state.resident_cache_entry->byte_size + cache.reservation.Bytes());
                    state.grouped_window_executed = true;
                }
                const auto rows = state.grouped_window_columns.empty() ? idx_t(0) :
                                  state.grouped_window_columns[0].size();
                const auto count = std::min<idx_t>(STANDARD_VECTOR_SIZE, rows - state.grouped_output_offset);
                chunk.SetCardinality(count);
                for (idx_t column = 0; column < state.grouped_window_columns.size(); ++column) {
                    for (idx_t row = 0; row < count; ++row) {
                        chunk.SetValue(column, row, state.grouped_window_columns[column][state.grouped_output_offset + row]);
                    }
                }
                state.grouped_output_offset += count;
                return count ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
            }
            if (state.grouped_window_enabled) {
                if (!state.grouped_window_executed) {
                    auto &cached = state.resident_cache_entry->batches[0];
                    native_plan->aggregate_backend->TruncateBatchColumns(cached.batch, cached.raw_column_count);
                    native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                    ApplyPreparedScalarPrograms(*native_plan, state, cached.batch, cached.resident_slots, &cached, false);
                    vector<shared_ptr<NativeStringDictionaryProgram>> dictionaries(native_plan->runtime_input_count);
                    for (const auto &request : native_plan->varchar_dictionary_requests) {
                        const auto *runtime = state.WarmVarcharDictionaryRequest(request.output_source);
                        if (runtime && request.output_source < dictionaries.size()) {
                            dictionaries[request.output_source] = runtime->handle.Program();
                        }
                    }
                    bool graph_replayed = false;
                    state.grouped_window_columns = ExecuteGroupedWindow(
                        *native_plan, state.grouped_window_shape, cached.batch, cached.resident_slots, dictionaries,
                        *state.varchar_dictionary_ledger, cached.small_grouped_window, graph_replayed);
                    if (cached.small_grouped_window &&
                        native_plan->cuda_graph_policy == TqexFusionPolicy::AUTO) {
                        const auto &program = *cached.small_grouped_window;
                        state.hook_state_ref->RecordCudaGraph(
                            native_plan->cuda_graph_policy, true,
                            static_cast<bool>(program.program), graph_replayed,
                            program.replay_count, program.reason);
                        state.hook_state_ref->RecordAggregateBatchCache(
                            true, state.resident_cache_entry->byte_size + program.reservation.Bytes());
                    } else {
                        RecordNumericFilterGraphProfile(*native_plan, state);
                    }
                    state.grouped_window_executed = true;
                }
                const auto rows = state.grouped_window_columns.empty() ? idx_t(0) :
                    state.grouped_window_columns[0].size();
                const auto count = std::min<idx_t>(STANDARD_VECTOR_SIZE, rows - state.grouped_output_offset);
                chunk.SetCardinality(count);
                for (idx_t column = 0; column < state.grouped_window_columns.size(); ++column) {
                    for (idx_t row = 0; row < count; ++row) {
                        chunk.SetValue(column, row, state.grouped_window_columns[column][state.grouped_output_offset + row]);
                    }
                }
                state.grouped_output_offset += count;
                state.grouped_finished = state.grouped_output_offset >= rows;
                return state.grouped_finished ? SourceResultType::FINISHED : SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (!state.grouped_prepared) {
                if (state.resident_cache_hit) {
                    if (!CanUseGroupedResidentCache(*native_plan) ||
                        !state.resident_cache_entry) {
                        throw InternalException(
                            "native grouped resident replay shape is invalid");
                    }
                    if (state.grouped_multi_key_count_once_enabled) {
                        if (state.resident_cache_entry->batches.size() != 1) {
                            throw InternalException(
                                "native multi-key count-once requires one cached morsel");
                        }
                        auto &cached = state.resident_cache_entry->batches[0];
                        native_plan->aggregate_backend->TruncateBatchColumns(
                            cached.batch, cached.raw_column_count);
                        native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                        if (cached.dictionary_sidecars_retained) {
                            // These full-range views and their owners were
                            // admitted with the raw prefix. Re-attaching would
                            // append past that prefix and replace the stable
                            // slot mapping with a slot truncated next query.
                            for (const auto &request : native_plan->varchar_dictionary_requests) {
                                if (request.output_source >= cached.resident_slots.size() ||
                                    cached.resident_slots[request.output_source] < 0 ||
                                    cached.resident_slots[request.output_source] >= cached.raw_column_count ||
                                    !state.WarmVarcharDictionaryRequest(request.output_source)) {
                                    throw InternalException(
                                        "native multi-key retained dictionary is outside its owned raw prefix");
                                }
                            }
                        } else {
                            vector<int64_t> dictionary_bytes(
                                native_plan->varchar_dictionary_requests.size(), 0);
                            bool dictionary_full_range = false;
                            auto dictionary_reservations = state.PrepareVarcharDictionaryBatch(
                                *native_plan, cached.batch, cached.resident_slots,
                                cached.row_count, dictionary_bytes, cached.byte_size,
                                &dictionary_full_range);
                            if (!native_plan->varchar_dictionary_requests.empty() &&
                                (!dictionary_full_range || !dictionary_reservations.empty())) {
                                throw ExecutorException(
                                    "native multi-key replay lost its cache-backed dictionaries");
                            }
                        }
                        for (auto output : native_plan->expression_output_indices) {
                            cached.resident_slots[output] = -1;
                        }
                        if (native_plan->string_case) {
                            cached.resident_slots[native_plan->string_case->output_index] = -1;
                        }
                        ApplyPreparedScalarPrograms(
                            *native_plan, state, cached.batch, cached.resident_slots, &cached);
                        shared_ptr<NativeExactCodeDomain> case_order_domain;
                        ApplyPreparedStringCase(
                            *native_plan, state, cached.batch, cached.resident_slots, &case_order_domain, &cached);
                        const auto &shape = state.multi_key_count_once_qualification.shape;
                        state.grouped_multi_key_count_once_rows =
                            ExecuteMultiKeyCountWindow(*native_plan, state,
                                                       cached.batch, cached.resident_slots, &cached,
                                                       case_order_domain);
                        case_order_domain.reset();
                        const auto selected_count = state.grouped_multi_key_count_once_rows.rows.size();
                        state.grouped_multi_key_case_values.resize(shape.key_count);
                        state.grouped_multi_key_dictionary_values.resize(shape.key_count);
                        NativeSelectedVarcharByteBudget selected_budget;
                        for (idx_t key = 0; key < shape.key_count; ++key) {
                            const auto &key_spec = native_plan->grouped_keys[key];
                            if (key_spec.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::NONE) {
                                continue;
                            }
                            vector<int32_t> codes(selected_count);
                            vector<uint8_t> validity(selected_count);
                            for (idx_t row = 0; row < selected_count; ++row) {
                                codes[row] = NumericCast<int32_t>(state.grouped_multi_key_count_once_rows.rows[row].key_values[key]);
                                validity[row] = NumericCast<uint8_t>(state.grouped_multi_key_count_once_rows.rows[row].key_validity[key]);
                            }
                            if (key_spec.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::STRING_CASE) {
                                state.grouped_multi_key_case_values[key] = native_plan->aggregate_backend->ExportStringCaseDictionarySelected(
                                    *state.grouped_string_case_dictionary_result, codes, validity, selected_budget.RemainingBytes());
                                selected_budget.PreflightAndReserve(NumericCast<int64_t>(state.grouped_multi_key_case_values[key].bytes.size()), "multi-key CASE replay output");
                            } else {
                                const auto *runtime = state.WarmVarcharDictionaryRequest(key_spec.dictionary_source_index);
                                state.grouped_multi_key_dictionary_values[key] = runtime->handle.Backend()->ExportSelectedStringDictionary(
                                    *runtime->handle.Program(), codes, validity, selected_budget.RemainingBytes());
                                selected_budget.PreflightAndReserve(NumericCast<int64_t>(state.grouped_multi_key_dictionary_values[key].bytes.size()), "multi-key dictionary replay output");
                            }
                        }
                        state.grouped_multi_key_count_once_consumed = true;
                        state.grouped_multi_key_count_once_output_end = selected_count;
                    } else if (state.grouped_numeric_pair_count_window_enabled) {
                        if (state.resident_cache_entry->batches.size() != 1) {
                            throw InternalException(
                                "native numeric pair count window requires one cached morsel");
                        }
                        auto &cached =
                            state.resident_cache_entry->batches[0];
                        if (cached.row_count <= 0 ||
                            cached.row_count >
                                TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_ROWS) {
                            throw InternalException(
                                "native numeric pair count window cached row count is invalid");
                        }
                        native_plan->aggregate_backend->TruncateBatchColumns(
                            cached.batch, cached.raw_column_count);
                        native_plan->aggregate_backend->ResetBatchSelection(
                            cached.batch);
                        ApplyPreparedScalarPrograms(
                            *native_plan, state, cached.batch,
                            cached.resident_slots, &cached);
                        auto spec = state
                                        .numeric_pair_count_window_qualification
                                        .spec;
                        for (idx_t key = 0; key < 2; ++key) {
                            const auto source = state
                                                    .numeric_pair_count_window_qualification
                                                    .shape.key_sources[key];
                            if (source >= cached.resident_slots.size() ||
                                cached.resident_slots[source] < 0) {
                                throw InternalException(
                                    "native numeric pair count window cached key slot is unavailable");
                            }
                            spec.key_slots[key] =
                                cached.resident_slots[source];
                        }
                        state.grouped_numeric_pair_count_window_rows =
                            native_plan->aggregate_backend
                                ->ExportNumericPairCountWindow(
                                    cached.batch, spec);
                        state.grouped_numeric_pair_count_window_consumed =
                            true;
                    } else if (
                        state.grouped_temporal_minute_count_enabled) {
                        if (state.resident_cache_entry->batches.size() != 1) {
                            throw InternalException(
                                "native temporal minute count requires one cached morsel");
                        }
                        auto &cached =
                            state.resident_cache_entry->batches[0];
                        if (cached.row_count <= 0 ||
                            cached.row_count >
                                TQEX_TEMPORAL_COUNT_ONCE_MAX_INPUT_ROWS) {
                            throw InternalException(
                                "native temporal minute count cached row count is invalid");
                        }
                        native_plan->aggregate_backend->TruncateBatchColumns(
                            cached.batch, cached.raw_column_count);
                        native_plan->aggregate_backend->ResetBatchSelection(
                            cached.batch);
                        ApplyPreparedFiltersOnly(
                            *native_plan, state, cached.batch,
                            cached.resident_slots, &cached);
                        const auto timestamp_source =
                            state.temporal_minute_count_qualification
                                .shape.timestamp_source;
                        if (timestamp_source >=
                                cached.resident_slots.size() ||
                            cached.resident_slots[timestamp_source] < 0) {
                            throw InternalException(
                                "native temporal minute count cached timestamp slot is unavailable");
                        }
                        string temporal_reason;
                        const auto prepared_temporal = TryExecutePreparedTemporalCountWindowSQL(
                            *native_plan, state.temporal_minute_count_qualification.shape,
                            cached.batch, cached.resident_slots, cached.raw_column_count, cached.row_count,
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)),
                            state.resident_cache_hit && state.resident_cache_entry->complete,
                            *state.varchar_dictionary_ledger, cached.prepared_temporal_count_window,
                            state.grouped_temporal_minute_count_rows, temporal_reason);
                        if (prepared_temporal) {
                            const auto &cache = *cached.prepared_temporal_count_window;
                            const auto metrics = native_plan->aggregate_backend->PreparedTemporalCountWindowMetrics(*cache.program);
                            state.hook_state_ref->RecordCudaGraph(native_plan->cuda_graph_policy, true, true,
                                metrics.last_replay_used_graph != 0, NumericCast<idx_t>(metrics.replay_count), temporal_reason);
                            state.hook_state_ref->RecordAggregateBatchCache(true,
                                state.resident_cache_entry->byte_size + cache.reservation.Bytes());
                        } else {
                            state.grouped_temporal_minute_count_rows =
                                native_plan->aggregate_backend
                                    ->ExportTemporalCountOnceMinuteOrderedWindow(
                                        cached.batch, cached.resident_slots[timestamp_source],
                                        native_plan->grouped_order_descending[0] != 0,
                                        native_plan->grouped_order_nulls_first[0] != 0,
                                        native_plan->grouped_limit, native_plan->grouped_offset);
                        }
                        state.grouped_temporal_minute_count_consumed = true;
                    } else {
                    for (auto &cached : state.resident_cache_entry->batches) {
                        if (state.grouped_dictionary_count_once_consumed ||
                            state.grouped_dictionary_distinct_once_result ||
                            state.grouped_unique_count_program ||
                            state.grouped_distinct_once_result) {
                            throw InternalException(
                                "native grouped unique-count cache has more than one morsel");
                        }
                        native_plan->aggregate_backend->TruncateBatchColumns(
                            cached.batch, cached.raw_column_count);
                        native_plan->aggregate_backend->ResetBatchSelection(
                            cached.batch);
                        for (const auto &transform :
                             native_plan->string_transforms) {
                            if (transform.output_index >=
                                cached.resident_slots.size()) {
                                throw InternalException(
                                    "native grouped cached string transform output is out of range");
                            }
                            cached.resident_slots[transform.output_index] = -1;
                        }
                        vector<ResidentQueryLiveReservation>
                            dictionary_live_reservations;
                        bool dictionary_full_range_cache_backed = false;
                        if (!native_plan->varchar_dictionary_requests.empty() &&
                            !cached.dictionary_sidecars_retained) {
                            vector<int64_t> dictionary_string_bytes(
                                native_plan->varchar_dictionary_requests.size(),
                                0);
                            dictionary_live_reservations =
                                state.PrepareVarcharDictionaryBatch(
                                    *native_plan, cached.batch,
                                    cached.resident_slots, cached.row_count,
                                    dictionary_string_bytes,
                                    cached.byte_size,
                                    &dictionary_full_range_cache_backed);
                            if (!CanReplayGroupedStringMin(*native_plan) &&
                                (!dictionary_full_range_cache_backed ||
                                 !dictionary_live_reservations.empty())) {
                                throw ExecutorException(
                                    "native grouped resident dictionary replay lost its full-range cache-backed view");
                            }
                        }
                        ApplyPreparedScalarPrograms(
                            *native_plan, state, cached.batch,
                            cached.resident_slots, &cached);
                        ApplyPreparedStringTransforms(
                            *native_plan, state, cached.batch,
                            cached.resident_slots);
                        state.MaybePrepareGroupedTopNPipeline(
                            *native_plan, cached.batch,
                            cached.resident_slots, cached.row_count,
                            dictionary_full_range_cache_backed);
                        const auto key_source =
                            native_plan->grouped_group_key_input_index;
                        if (key_source >= cached.resident_slots.size() ||
                            cached.resident_slots[key_source] < 0) {
                            throw InternalException(
                                "native grouped unique-count cached key slot is unavailable");
                        }
                        if (state.grouped_dictionary_count_once_enabled) {
                            state.grouped_dictionary_count_once_rows =
                                native_plan->aggregate_backend
                                    ->ExportDictionaryCountOnceOrderedWindow(
                                        cached.batch,
                                        cached.resident_slots[key_source],
                                        native_plan
                                                ->grouped_order_descending[0] !=
                                            0,
                                        native_plan
                                                ->grouped_order_nulls_first[0] !=
                                            0,
                                        native_plan->grouped_limit,
                                        native_plan->grouped_offset);
                            state.grouped_dictionary_count_once_consumed = true;
                        } else if (
                            state.grouped_dictionary_distinct_once_enabled) {
                            const auto value_source = NumericCast<idx_t>(
                                native_plan->grouped_aggregates[0]
                                    .backend_spec.input_index);
                            if (value_source >=
                                    cached.resident_slots.size() ||
                                cached.resident_slots[value_source] < 0) {
                                throw InternalException(
                                    "native grouped dictionary distinct-once cached value slot is unavailable");
                            }
                            state.grouped_dictionary_distinct_once_result =
                                native_plan->aggregate_backend
                                    ->CreateGroupedDictionaryDistinctOnce(
                                        cached.batch,
                                        cached.resident_slots[key_source],
                                        cached.resident_slots[value_source],
                                        NumericCast<int64_t>(
                                            TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS),
                                        native_plan
                                                ->grouped_order_descending[0] !=
                                            0,
                                        native_plan
                                                ->grouped_order_nulls_first[0] !=
                                            0,
                                        native_plan->grouped_limit,
                                        native_plan->grouped_offset);
                        } else if (state.grouped_distinct_once_enabled) {
                            const auto value_source = NumericCast<idx_t>(
                                native_plan->grouped_aggregates[0]
                                    .backend_spec.input_index);
                            if (value_source >=
                                    cached.resident_slots.size() ||
                                cached.resident_slots[value_source] < 0) {
                                throw InternalException(
                                    "native grouped distinct-once cached value slot is unavailable");
                            }
                            state.grouped_distinct_once_result =
                                native_plan->aggregate_backend
                                    ->CreateGroupedDistinctOnce(
                                        cached.batch,
                                        cached.resident_slots[key_source],
                                        cached.resident_slots[value_source],
                                        NumericCast<int64_t>(
                                            NATIVE_SCAN_MORSEL_ROWS));
                        } else if (state.grouped_unique_count_enabled) {
                            state.grouped_unique_count_program =
                                native_plan->grouped_keys.empty() &&
                                        native_plan->grouped_group_count == 256
                                    ? native_plan->aggregate_backend
                                          ->CreateGroupKeyUniqueCountProvenZeroBasedDomain(
                                              cached.batch,
                                              cached.resident_slots[key_source],
                                              255)
                                    : native_plan->aggregate_backend
                                          ->CreateGroupKeyUniqueCount(
                                              cached.batch,
                                              cached.resident_slots[key_source]);
                        } else {
                            int32_t group_slot =
                                cached.resident_slots[key_source];
                            int64_t active_group_count = -1;
                            if (native_plan->requires_group_key_encoding) {
                                if (native_plan->grouped_keys.size() > 1) {
                                    vector<int32_t> key_slots;
                                    for (const auto &key :
                                         native_plan->grouped_keys) {
                                        const auto slot = cached.resident_slots
                                            [key.runtime_source_index];
                                        if (slot < 0) {
                                            throw InternalException(
                                                "native grouped cached composite key slot is unavailable");
                                        }
                                        key_slots.push_back(slot);
                                    }
                                    group_slot = native_plan->aggregate_backend
                                                     ->EncodeCompositeGroupKeyBatch(
                                                         *state.grouped_composite_group_key_program,
                                                         cached.batch, key_slots);
                                    active_group_count =
                                        native_plan->aggregate_backend
                                            ->ActiveGroupCount(
                                                *state.grouped_composite_group_key_program);
                                } else {
                                    group_slot = native_plan->aggregate_backend
                                                     ->EncodeGroupKeyBatch(
                                                         *state.grouped_group_key_program,
                                                         cached.batch,
                                                         group_slot);
                                    active_group_count =
                                        native_plan->aggregate_backend
                                            ->ActiveGroupCount(
                                                *state.grouped_group_key_program);
                                }
                                if (active_group_count < 0 ||
                                    active_group_count >
                                        native_plan->grouped_group_count) {
                                    throw InternalException(
                                        "native grouped cached active group count is invalid");
                                }
                                native_plan->aggregate_backend
                                    ->ReserveGroupedAggregate(
                                        *state.grouped_state,
                                        active_group_count);
                            }
                            vector<tqex_grouped_aggregate_batch_input>
                                grouped_update_inputs;
                            unordered_set<int32_t>
                                incompatible_grouped_inputs;
                            for (auto output_index :
                                 native_plan
                                     ->grouped_numeric_aggregate_output_indices) {
                                const auto &aggregate =
                                    native_plan->grouped_aggregates
                                        [output_index];
                                const auto input_index =
                                    aggregate.backend_spec.input_index;
                                const auto data_slot =
                                    input_index < 0
                                        ? -1
                                        : cached.resident_slots
                                              [NumericCast<idx_t>(input_index)];
                                RecordGroupedUpdateInput(
                                    grouped_update_inputs,
                                    incompatible_grouped_inputs,
                                    input_index, data_slot,
                                    aggregate.backend_spec.kind);
                            }
                            for (idx_t aggregate_index = 0;
                                 aggregate_index < native_plan->grouped_aggregates.size();
                                 ++aggregate_index) {
                                const auto &aggregate =
                                    native_plan->grouped_aggregates[aggregate_index];
                                if (!aggregate.string_min) {
                                    continue;
                                }
                                auto &program = state.grouped_string_min_programs[aggregate_index];
                                if (active_group_count >= 0) {
                                    native_plan->aggregate_backend->ReserveGroupedStringMin(
                                        *program, active_group_count);
                                }
                                const auto *dictionary = state.WarmVarcharDictionaryRequest(
                                    aggregate.runtime_input_index);
                                native_plan->aggregate_backend->UpdateGroupedStringMinFromBatch(
                                    *program, cached.batch, group_slot,
                                    cached.resident_slots[aggregate.runtime_input_index],
                                    dictionary ? dictionary->handle.Program().get() : nullptr);
                            }
                            ApplyGroupedUpdateInputs(
                                *native_plan->aggregate_backend,
                                *state.grouped_state, cached.batch, group_slot,
                                grouped_update_inputs,
                                incompatible_grouped_inputs,
                                native_plan->grouped_update_many_policy);
                            if (CanReplayGroupedStringMin(*native_plan)) {
                                native_plan->aggregate_backend->TruncateBatchColumns(
                                    cached.batch, cached.raw_column_count);
                            }
                        }
                    }
                    }
                } else {
                auto &scan = *native_plan->scan;
                const auto parallel_threads = NativeScanParallelThreads(
                    *native_plan, state.scan_global_state.get(),
                    state.DictionaryCodedGroupKeysAvailable(*native_plan));
                if (parallel_threads > 1) {
                    auto &local_state =
                        input.local_state.Cast<TqexExecutionLocalSourceState>();
                    NativeGroupedScanMorsel morsel(*native_plan, state);
                    ParallelChunkScan scan_source(
                        context, scan, state.scan_global_state.get(),
                        parallel_threads, local_state.scan_local_state.get(),
                        morsel.RequiresRawStrings(), nullptr, nullptr, nullptr, DConstants::INVALID_INDEX,
                        ScanFiltersPushed(*native_plan) && state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::OFF &&
                        native_plan->grouped_aggregates.size() == 1 &&
                        native_plan->grouped_aggregates.front().backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT);
                    while (auto *scan_chunk = scan_source.Next()) {
                        morsel.AppendBudgeted(*scan_chunk, state);
                        if (morsel.Full()) {
                            morsel.Flush(state);
                        }
                    }
                    if (morsel.FinishSmallTextWindow(state, chunk)) return SourceResultType::FINISHED;
                    morsel.Flush(state);
                } else {
                    auto &local_state =
                        input.local_state.Cast<TqexExecutionLocalSourceState>();
                    DataChunk scan_chunk;
                    scan_chunk.Initialize(context.client, scan.output_types);
                    NativeGroupedScanMorsel morsel(*native_plan, state);
                    while (true) {
                        scan_chunk.Reset();
                        TableFunctionInput function_input(
                            scan.bind_data.get(),
                            local_state.scan_local_state.get(),
                            state.scan_global_state.get());
                        scan.function.function(context.client, function_input,
                                               scan_chunk);
                        if (scan_chunk.size() == 0) {
                            break;
                        }
                        morsel.AppendBudgeted(scan_chunk, state);
                        if (morsel.Full()) {
                            morsel.Flush(state);
                        }
                    }
                    if (morsel.FinishSmallTextWindow(state, chunk)) return SourceResultType::FINISHED;
                    morsel.Flush(state);
                }
                }
                state.CompleteVarcharDictionaryBuilds(*native_plan);

                if (state.grouped_multi_key_count_once_enabled) {
                    if (!state.grouped_multi_key_count_once_consumed) {
                        throw InternalException(
                            "native multi-key count-once result is unavailable");
                    }
                    state.grouped_output_offset = 0;
                    state.grouped_multi_key_count_once_output_end =
                        state.grouped_multi_key_count_once_rows.rows.size();
                } else if (state.grouped_numeric_pair_count_window_enabled) {
                    if (!state.grouped_numeric_pair_count_window_consumed) {
                        throw InternalException(
                            "native numeric pair count window result is unavailable");
                    }
                    const auto row_count =
                        state.grouped_numeric_pair_count_window_rows
                            .counts.size();
                    if (state.grouped_numeric_pair_count_window_rows
                                .key0.size() != row_count ||
                        state.grouped_numeric_pair_count_window_rows
                                .key1.size() != row_count ||
                        state.grouped_numeric_pair_count_window_rows
                                .key0_validity.size() != row_count ||
                        state.grouped_numeric_pair_count_window_rows
                                .key1_validity.size() != row_count) {
                        throw InternalException(
                            "native numeric pair count window export arity differs");
                    }
                    state.grouped_output_offset = 0;
                    state.grouped_numeric_pair_count_window_output_end =
                        row_count;
                } else if (state.grouped_temporal_minute_count_enabled) {
                    if (!state.grouped_temporal_minute_count_consumed) {
                        throw InternalException(
                            "native temporal minute count result is unavailable");
                    }
                    const auto row_count =
                        state.grouped_temporal_minute_count_rows
                            .counts.size();
                    if (state.grouped_temporal_minute_count_rows
                                .minute_buckets.size() != row_count ||
                        state.grouped_temporal_minute_count_rows
                                .key_validity.size() != row_count) {
                        throw InternalException(
                            "native temporal minute count export arity differs");
                    }
                    state.grouped_output_offset = 0;
                    state.grouped_temporal_minute_count_output_end =
                        row_count;
                } else if (state.grouped_dictionary_count_once_enabled) {
                    if (!state.grouped_dictionary_count_once_consumed) {
                        auto &bind = native_plan->scan->bind_data
                                         ->Cast<TableScanBindData>();
                        if (bind.table.GetStorage().GetTotalRows() != 0) {
                            throw InternalException(
                                "native grouped dictionary count-once result is unavailable");
                        }
                        state.grouped_dictionary_count_once_consumed = true;
                    }
                    const auto row_count = state
                                               .grouped_dictionary_count_once_rows
                                               .dictionary_codes.size();
                    if (state.grouped_dictionary_count_once_rows.counts.size() !=
                            row_count ||
                        state.grouped_dictionary_count_once_rows
                                .key_validity.size() != row_count) {
                        throw InternalException(
                            "native grouped dictionary count-once export arity differs");
                    }
                    const auto *runtime =
                        state.WarmVarcharDictionaryRequest(
                            native_plan->grouped_group_key_input_index);
                    if (!runtime || !runtime->handle.Valid() ||
                        !runtime->request.selected_decode_only ||
                        runtime->request.requires_raw_varchar) {
                        throw InternalException(
                            "native grouped dictionary count-once lost its warm selected-decode dictionary");
                    }
                    NativeSelectedVarcharByteBudget selected_varchar_budget;
                    state.grouped_dictionary_count_once_keys =
                        runtime->handle.Backend()
                            ->ExportSelectedStringDictionary(
                                *runtime->handle.Program(),
                                state.grouped_dictionary_count_once_rows
                                    .dictionary_codes,
                                state.grouped_dictionary_count_once_rows
                                    .key_validity,
                                selected_varchar_budget.RemainingBytes());
                    selected_varchar_budget.PreflightAndReserve(
                        NumericCast<int64_t>(
                            state.grouped_dictionary_count_once_keys
                                .bytes.size()),
                        "dictionary count-once keys");
                    if (state.grouped_dictionary_count_once_keys
                                .validity.size() != row_count ||
                        state.grouped_dictionary_count_once_keys.offsets.size() !=
                            row_count + 1) {
                        throw InternalException(
                            "native grouped dictionary count-once decoded key arity differs");
                    }
                    state.grouped_output_offset = 0;
                    state.grouped_dictionary_count_once_output_end = row_count;
                } else if (
                    state.grouped_dictionary_distinct_once_enabled) {
                    if (state.grouped_dictionary_distinct_once_result) {
                        state.grouped_dictionary_distinct_once_rows =
                            native_plan->aggregate_backend
                                ->ExportGroupedDictionaryDistinctOnce(
                                    *state
                                         .grouped_dictionary_distinct_once_result);
                    } else {
                        auto &bind = native_plan->scan->bind_data
                                         ->Cast<TableScanBindData>();
                        if (bind.table.GetStorage().GetTotalRows() != 0) {
                            throw InternalException(
                                "native grouped dictionary distinct-once result is unavailable");
                        }
                    }
                    const auto row_count =
                        state.grouped_dictionary_distinct_once_rows
                            .dictionary_codes.size();
                    if (state.grouped_dictionary_distinct_once_rows
                                .counts.size() != row_count ||
                        state.grouped_dictionary_distinct_once_rows
                                .key_validity.size() != row_count) {
                        throw InternalException(
                            "native grouped dictionary distinct-once export arity differs");
                    }
                    const auto *runtime =
                        state.WarmVarcharDictionaryRequest(
                            native_plan->grouped_group_key_input_index);
                    if (!runtime || !runtime->handle.Valid() ||
                        !runtime->request.selected_decode_only ||
                        runtime->request.requires_raw_varchar) {
                        throw InternalException(
                            "native grouped dictionary distinct-once lost its warm selected-decode dictionary");
                    }
                    NativeSelectedVarcharByteBudget selected_varchar_budget;
                    state.grouped_dictionary_distinct_once_keys =
                        runtime->handle.Backend()
                            ->ExportSelectedStringDictionary(
                                *runtime->handle.Program(),
                                state.grouped_dictionary_distinct_once_rows
                                    .dictionary_codes,
                                state.grouped_dictionary_distinct_once_rows
                                    .key_validity,
                                selected_varchar_budget.RemainingBytes());
                    selected_varchar_budget.PreflightAndReserve(
                        NumericCast<int64_t>(
                            state.grouped_dictionary_distinct_once_keys
                                .bytes.size()),
                        "dictionary distinct-once keys");
                    if (state.grouped_dictionary_distinct_once_keys
                                .validity.size() != row_count ||
                        state.grouped_dictionary_distinct_once_keys
                                .offsets.size() != row_count + 1) {
                        throw InternalException(
                            "native grouped dictionary distinct-once decoded key arity differs");
                    }
                    state.grouped_output_offset = 0;
                    state.grouped_dictionary_distinct_once_output_end =
                        row_count;
                } else if (state.grouped_distinct_once_enabled) {
                    if (!state.grouped_distinct_once_result) {
                        throw InternalException(
                            "native grouped distinct-once result is unavailable");
                    }
                    state.grouped_distinct_once_rows =
                        native_plan->aggregate_backend->ExportCountOrdered(
                            *state.grouped_distinct_once_result,
                            native_plan->grouped_order_descending[0] != 0,
                            native_plan->grouped_order_nulls_first[0] != 0,
                            native_plan->grouped_limit,
                            native_plan->grouped_offset);
                    const auto row_count =
                        state.grouped_distinct_once_rows.group_keys.size();
                    if (state.grouped_distinct_once_rows
                                .group_key_validity.size() != row_count ||
                        state.grouped_distinct_once_rows
                                .distinct_counts.size() != row_count) {
                        throw InternalException(
                            "native grouped distinct-once export arity differs");
                    }
                    state.grouped_output_offset = 0;
                    state.grouped_distinct_once_output_end = row_count;
                } else if (state.grouped_unique_count_enabled) {
                    if (state.grouped_unique_count_program) {
                        state.grouped_unique_count_rows =
                            native_plan->aggregate_backend
                                ->ExportOrderedGroupKeyUniqueCount(
                                    *state.grouped_unique_count_program,
                                    native_plan
                                            ->grouped_order_descending[0] != 0,
                                    native_plan
                                            ->grouped_order_nulls_first[0] != 0,
                                    native_plan->grouped_limit,
                                    native_plan->grouped_offset);
                    } else {
                        auto &bind = native_plan->scan->bind_data
                                         ->Cast<TableScanBindData>();
                        if (bind.table.GetStorage().GetTotalRows() != 0) {
                            throw InternalException(
                                "native grouped unique-count result is unavailable");
                        }
                    }
                    const auto row_count =
                        state.grouped_unique_count_rows.keys.size();
                    if (state.grouped_unique_count_rows.counts.size() !=
                            row_count ||
                        state.grouped_unique_count_rows.key_validity.size() !=
                            row_count) {
                        throw InternalException(
                            "native grouped unique-count export arity differs");
                    }
                    state.grouped_output_offset = 0;
                    state.grouped_unique_count_output_end = row_count;
                } else {
                const auto aggregate_count = native_plan->grouped_aggregates.size();
                const auto numeric_aggregate_count =
                    native_plan->grouped_numeric_aggregate_output_indices.size();
                NativeSelectedVarcharByteBudget selected_varchar_budget;
                vector<NativeSelectedGroupedStrings>
                    staged_selected_string_min_results;
                bool has_staged_selected_varchar_outputs = false;
                idx_t finalized_group_count =
                    NumericCast<idx_t>(native_plan->grouped_group_count);
                if (native_plan->requires_group_key_encoding) {
                    int64_t active_group_count = 0;
                    const bool composite_group_key =
                        native_plan->grouped_keys.size() > 1;
                    if (composite_group_key) {
                        if (!state.grouped_composite_group_key_program) {
                            throw InternalException(
                                "native grouped top-n has no composite group-key encoder");
                        }
                        active_group_count =
                            native_plan->aggregate_backend->ActiveGroupCount(
                                *state.grouped_composite_group_key_program);
                    } else {
                        if (!state.grouped_group_key_program) {
                            throw InternalException(
                                "native grouped top-n has no group-key encoder");
                        }
                        active_group_count =
                            native_plan->aggregate_backend->ActiveGroupCount(
                                *state.grouped_group_key_program);
                    }
                    if (active_group_count < 0 ||
                        active_group_count > native_plan->grouped_group_count) {
                        throw InternalException(
                            "native grouped top-n active group count exceeds its capacity");
                    }
                    finalized_group_count = NumericCast<idx_t>(active_group_count);
                    if (composite_group_key) {
                        state.grouped_group_values.clear();
                        state.grouped_string_group_values =
                            NativeDenseStringKeys();
                        state.grouped_null_group_id = -1;
                    } else if (native_plan->grouped_group_key_type.id() ==
                        LogicalTypeId::VARCHAR) {
                        state.grouped_group_values.clear();
                        state.grouped_null_group_id =
                            native_plan->aggregate_backend->NullGroupId(
                                *state.grouped_group_key_program);
                    } else {
                        state.grouped_group_values.clear();
                        state.grouped_string_group_values = NativeDenseStringKeys();
                        state.grouped_null_group_id =
                            native_plan->aggregate_backend->NullGroupId(
                                *state.grouped_group_key_program);
                    }
                    if (state.grouped_null_group_id < -1 ||
                        state.grouped_null_group_id >= active_group_count) {
                        throw InternalException(
                            "native grouped top-n NULL group id exceeds active groups");
                    }
                } else {
                    state.grouped_null_group_id = -1;
                    state.grouped_string_group_values = NativeDenseStringKeys();
                    state.grouped_string_output_count = 0;
                    state.grouped_composite_group_values.clear();
                    state.grouped_composite_output_count = 0;
                    state.grouped_group_values.resize(finalized_group_count);
                    for (idx_t group_index = 0; group_index < finalized_group_count;
                         group_index++) {
                        state.grouped_group_values[group_index] =
                            NumericCast<int64_t>(group_index);
                    }
                }
                state.grouped_sort_indices.clear();
                state.grouped_output_offset = 0;
                state.grouped_order_candidate_columns.clear();
                if (native_plan->requires_group_key_encoding) {
                    state.grouped_finalized_group_count = finalized_group_count;
                    const auto key_count = GroupedKeyCount(*native_plan);
                    const auto aggregate_source_offset =
                        GroupedAggregateSourceOffset(*native_plan);
                    const bool unordered_limit =
                        native_plan->grouped_unordered_limit;
                    const bool ordered_full =
                        native_plan->grouped_ordered_full;
                    idx_t order_source = 0;
                    if (unordered_limit) {
                        if (ordered_full ||
                            !native_plan->grouped_order_sources.empty() ||
                            !native_plan->grouped_order_descending.empty() ||
                            !native_plan->grouped_order_nulls_first.empty() ||
                            native_plan->grouped_filtered_topn) {
                            throw InternalException(
                                "native grouped unordered LIMIT admission is inconsistent");
                        }
                    } else if (ordered_full) {
                        if (native_plan->grouped_keys.size() < 2 ||
                            !state.grouped_composite_group_key_program ||
                            native_plan->grouped_filtered_topn ||
                            native_plan->grouped_limit != -1 ||
                            native_plan->grouped_offset != 0 ||
                            native_plan->grouped_order_sources.empty() ||
                            native_plan->grouped_order_sources.size() > 8 ||
                            native_plan->grouped_order_sources.size() !=
                                native_plan->grouped_order_descending.size() ||
                            native_plan->grouped_order_sources.size() !=
                                native_plan->grouped_order_nulls_first.size()) {
                            throw InternalException(
                                "native full ordered grouped admission is inconsistent");
                        }
                    } else {
                        if (native_plan->grouped_order_sources.size() != 1) {
                            throw InternalException(
                                "native encoded grouped top-n ORDER BY admission was not enforced");
                        }
                        order_source = native_plan->grouped_order_sources[0];
                    }
                    if (native_plan->grouped_limit == 0 ||
                        native_plan->grouped_offset >=
                            NumericCast<int64_t>(finalized_group_count)) {
                        state.grouped_sort_indices.clear();
                        state.grouped_results.clear();
                    } else {
                        if (ordered_full) {
                            state.grouped_sort_indices =
                                SelectFullOrderedCompositeGroupIds(
                                    *native_plan,
                                    *state.grouped_composite_group_key_program,
                                    finalized_group_count);
                        } else if (unordered_limit) {
                            const auto available =
                                NumericCast<int64_t>(finalized_group_count) -
                                native_plan->grouped_offset;
                            const auto selected_count = std::min<int64_t>(
                                native_plan->grouped_limit, available);
                            state.grouped_sort_indices.reserve(
                                NumericCast<idx_t>(selected_count));
                            for (int64_t selected = 0;
                                 selected < selected_count; selected++) {
                                state.grouped_sort_indices.push_back(
                                    native_plan->grouped_offset + selected);
                            }
                        } else if (native_plan->grouped_filtered_topn) {
                            if (order_source !=
                                aggregate_source_offset +
                                    native_plan
                                        ->grouped_order_avg_aggregate_index) {
                                throw InternalException(
                                    "native grouped filtered Top-N order mapping is inconsistent");
                            }
                            const auto having_aggregate_index =
                                NumericCast<int32_t>(GroupedNumericStateIndex(
                                    *native_plan,
                                    native_plan
                                        ->grouped_having_count_aggregate_index));
                            const auto order_aggregate_index =
                                NumericCast<int32_t>(GroupedNumericStateIndex(
                                    *native_plan,
                                    native_plan
                                        ->grouped_order_avg_aggregate_index));
                            state.grouped_sort_indices =
                                native_plan->aggregate_backend
                                    ->SelectGroupedFilteredTopN(
                                        *state.grouped_state,
                                        having_aggregate_index,
                                        order_aggregate_index,
                                        native_plan
                                                ->grouped_order_descending[0] !=
                                            0,
                                        native_plan
                                                ->grouped_order_nulls_first[0] !=
                                            0,
                                        native_plan
                                            ->grouped_having_count_greater_than,
                                        NumericCast<int64_t>(
                                            finalized_group_count),
                                        native_plan->grouped_limit,
                                        native_plan->grouped_offset);
                        } else if (order_source < key_count) {
                            if (key_count != 1 ||
                                native_plan->grouped_group_key_type.id() ==
                                    LogicalTypeId::VARCHAR ||
                                !state.grouped_group_key_program) {
                                throw InternalException(
                                    "native fixed-width group-key ordering admission was not enforced");
                            }
                            state.grouped_sort_indices =
                                native_plan->aggregate_backend->SelectGroupKeyTopN(
                                    *state.grouped_group_key_program,
                                    native_plan->grouped_order_descending[0] != 0,
                                    native_plan->grouped_order_nulls_first[0] != 0,
                                    native_plan->grouped_limit,
                                    native_plan->grouped_offset);
                        } else if (order_source < aggregate_source_offset) {
                            throw InternalException(
                                "native grouped Top-N cannot order by a literal output");
                        } else {
                            const auto order_sql_aggregate_index =
                                order_source - aggregate_source_offset;
                            const auto order_aggregate_index =
                                NumericCast<int32_t>(GroupedNumericStateIndex(
                                    *native_plan,
                                    order_sql_aggregate_index));
                            state.grouped_sort_indices =
                                native_plan->aggregate_backend->SelectGroupedTopN(
                                    *state.grouped_state, order_aggregate_index,
                                    native_plan->grouped_order_descending[0] != 0,
                                    native_plan->grouped_order_nulls_first[0] != 0,
                                    NumericCast<int64_t>(finalized_group_count),
                                    native_plan->grouped_limit,
                                    native_plan->grouped_offset);
                        }
                        if (numeric_aggregate_count > 0) {
                            state.grouped_results =
                                native_plan->aggregate_backend
                                    ->FinalizeGroupedSelected(
                                        *state.grouped_state,
                                        state.grouped_sort_indices);
                        } else {
                            state.grouped_results.clear();
                        }
                    }
                    const auto selected_count = state.grouped_sort_indices.size();
                    staged_selected_string_min_results.resize(aggregate_count);
                    for (idx_t aggregate_index = 0;
                         aggregate_index < aggregate_count;
                         aggregate_index++) {
                        if (!native_plan->grouped_aggregates[aggregate_index]
                                 .string_min) {
                            continue;
                        }
                        if (aggregate_index >=
                                state.grouped_string_min_programs.size() ||
                            !state.grouped_string_min_programs[aggregate_index]) {
                            throw InternalException(
                                "native grouped string MIN program is unavailable at finalize");
                        }
                        staged_selected_string_min_results[aggregate_index] =
                            native_plan->aggregate_backend
                                ->FinalizeGroupedStringMinSelected(
                                    *state.grouped_string_min_programs[aggregate_index],
                                    state.grouped_sort_indices,
                                    selected_varchar_budget);
                    }
                    has_staged_selected_varchar_outputs = true;
                    if (state.grouped_results.size() !=
                        selected_count * numeric_aggregate_count) {
                        throw InternalException(
                            "native selected grouped finalize result arity is inconsistent");
                    }
                    for (idx_t aggregate_index = 0;
                         aggregate_index < numeric_aggregate_count;
                         aggregate_index++) {
                        for (idx_t selected_index = 0;
                             selected_index < selected_count; selected_index++) {
                            const auto &selected_result = state.grouped_results[
                                aggregate_index * selected_count + selected_index];
                            if (selected_result.spec_index !=
                                    NumericCast<int32_t>(aggregate_index) ||
                                selected_result.group_index !=
                                    state.grouped_sort_indices[selected_index]) {
                                throw InternalException(
                                    "native selected grouped finalize identity is inconsistent");
                            }
                        }
                    }
                    state.grouped_encoded_output_count = selected_count;
                } else {
                    state.grouped_results =
                        native_plan->aggregate_backend->FinalizeGrouped(
                            *state.grouped_state,
                            finalized_group_count * numeric_aggregate_count);
                    vector<idx_t> retained_groups;
                    retained_groups.reserve(finalized_group_count);
                    for (idx_t group_index = 0; group_index < finalized_group_count;
                         group_index++) {
                        if (numeric_aggregate_count == 0) {
                            continue;
                        }
                        const auto &first_result = state.grouped_results[group_index];
                        if (!first_result.is_null && first_result.int64_value != 0) {
                            retained_groups.push_back(group_index);
                        }
                    }
                    vector<int64_t> compact_group_values;
                    compact_group_values.reserve(retained_groups.size());
                    for (auto group_index : retained_groups) {
                        compact_group_values.push_back(
                            state.grouped_group_values[group_index]);
                    }
                    vector<tqex_grouped_aggregate_result> compact_results;
                    compact_results.reserve(retained_groups.size() * numeric_aggregate_count);
                    for (idx_t aggregate_index = 0;
                         aggregate_index < numeric_aggregate_count;
                         aggregate_index++) {
                        for (auto group_index : retained_groups) {
                            compact_results.push_back(
                                state.grouped_results[aggregate_index * finalized_group_count +
                                                      group_index]);
                        }
                    }
                    state.grouped_group_values = std::move(compact_group_values);
                    state.grouped_results = std::move(compact_results);
                    finalized_group_count = state.grouped_group_values.size();
                    state.grouped_finalized_group_count = finalized_group_count;
                    state.grouped_encoded_output_count = 0;
                    if (finalized_group_count > 0) {
                        NativeBatchGuard sort_batch(native_plan->aggregate_backend,
                                                    finalized_group_count);
                        vector<tqex_sort_batch_key_spec> sort_keys;
                        sort_keys.reserve(native_plan->grouped_order_sources.size());
                        state.grouped_order_candidate_columns.resize(
                            native_plan->grouped_order_sources.size());
                        for (idx_t order_index = 0;
                             order_index < native_plan->grouped_order_sources.size();
                             order_index++) {
                            const auto source = native_plan->grouped_order_sources[order_index];
                            const auto type = GroupedOutputSourceType(*native_plan, source);
                            auto &candidate =
                                state.grouped_order_candidate_columns[order_index];
                            candidate.Initialize(type.id(), BatchScalarTypeForLogical(type),
                                                 finalized_group_count);
                            for (idx_t row_index = 0; row_index < finalized_group_count;
                                 row_index++) {
                                candidate.AppendValue(GroupedOutputSourceValue(
                                    *native_plan, source, row_index,
                                    state.grouped_group_values,
                                    state.grouped_string_group_values,
                                    state.grouped_composite_group_values,
                                    state.grouped_string_min_results,
                                    state.grouped_results,
                                    state.grouped_finalized_group_count,
                                    0, 0, row_index,
                                    state.grouped_finalized_group_count,
                                    state.grouped_null_group_id));
                            }
                            int32_t slot = -1;
                            if (candidate.ScalarType() == TQEX_BATCH_SCALAR_STRING) {
                                slot = native_plan->aggregate_backend->AddBatchStringColumn(
                                    sort_batch.Get(), candidate.StringOffsets(),
                                    candidate.StringBytes(), candidate.StringByteLength(),
                                    candidate.Validity(), nullptr);
                            } else {
                                slot = native_plan->aggregate_backend->AddBatchColumn(
                                    sort_batch.Get(), candidate.Data(), candidate.ScalarType(),
                                    candidate.Validity());
                            }
                            tqex_sort_batch_key_spec key {};
                            key.slot = slot;
                            key.scalar_type = SortScalarTypeForLogical(type);
                            key.descending =
                                native_plan->grouped_order_descending[order_index];
                            key.nulls_first =
                                native_plan->grouped_order_nulls_first[order_index];
                            sort_keys.push_back(key);
                        }
                        state.grouped_sort_indices =
                            native_plan->aggregate_backend->SortRowIndicesBatch(
                                sort_batch.Get(), sort_keys, native_plan->grouped_limit,
                                native_plan->grouped_offset);
                    }
                }
                if (native_plan->requires_group_key_encoding &&
                    native_plan->grouped_keys.size() > 1) {
                    if (state.grouped_sort_indices.size() >
                        NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS) {
                        throw InternalException(
                            "native grouped composite output exceeds its 4096-row safety cap");
                    }
                    state.grouped_composite_group_values =
                        ExportSelectedDenseCompositeKeys(
                            *native_plan->aggregate_backend,
                            *state.grouped_composite_group_key_program,
                            native_plan->grouped_keys,
                            state.grouped_sort_indices,
                            state.grouped_finalized_group_count,
                            selected_varchar_budget, &state);
                    state.grouped_composite_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_encoded_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_string_group_values =
                        NativeDenseStringKeys();
                    state.grouped_string_output_count = 0;
                } else if (native_plan->requires_group_key_encoding &&
                           native_plan->grouped_group_key_type.id() ==
                               LogicalTypeId::VARCHAR) {
                    if (state.grouped_sort_indices.size() >
                        NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS) {
                        throw InternalException(
                            "native grouped VARCHAR output exceeds its 4096-row safety cap");
                    }
                    state.grouped_string_group_values =
                        ExportSelectedDenseStringKeys(
                            *native_plan->aggregate_backend,
                            *state.grouped_group_key_program,
                            state.grouped_sort_indices,
                            state.grouped_finalized_group_count,
                            state.grouped_null_group_id,
                            selected_varchar_budget);
                    state.grouped_string_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_encoded_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_composite_group_values.clear();
                    state.grouped_composite_output_count = 0;
                } else if (native_plan->requires_group_key_encoding) {
                    state.grouped_group_values =
                        ExportSelectedDenseNumericKeys(
                            *native_plan->aggregate_backend,
                            *state.grouped_group_key_program,
                            state.grouped_sort_indices,
                            state.grouped_finalized_group_count);
                    state.grouped_encoded_output_count =
                        state.grouped_sort_indices.size();
                    state.grouped_string_group_values =
                        NativeDenseStringKeys();
                    state.grouped_string_output_count = 0;
                    state.grouped_composite_group_values.clear();
                    state.grouped_composite_output_count = 0;
                } else {
                    state.grouped_string_output_count = 0;
                    state.grouped_composite_group_values.clear();
                    state.grouped_composite_output_count = 0;
                    state.grouped_encoded_output_count = 0;
                }
                if (has_staged_selected_varchar_outputs) {
                    // All selected VARCHAR keys and string aggregate payloads have
                    // passed one cumulative byte preflight. Only now publish them
                    // to execution state, so an over-budget failure cannot expose a
                    // partially materialized output window.
                    state.grouped_string_min_results =
                        std::move(staged_selected_string_min_results);
                }
                }
                state.grouped_prepared = true;
                state.CompleteResidentCacheBuild();
            }
            if (state.grouped_multi_key_count_once_enabled) {
                if (state.grouped_output_offset >= state.grouped_multi_key_count_once_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(STANDARD_VECTOR_SIZE,
                    state.grouped_multi_key_count_once_output_end - state.grouped_output_offset);
                chunk.SetCardinality(output_count);
                const auto key_count = state.multi_key_count_once_qualification.shape.key_count;
                for (idx_t row = 0; row < output_count; ++row) {
                    const auto index = state.grouped_output_offset + row;
                    const auto &native_row = state.grouped_multi_key_count_once_rows.rows[index];
                    for (idx_t output = 0; output < key_count; ++output) {
                        const auto &key = native_plan->grouped_keys[output];
                        if (!native_row.key_validity[output]) {
                            chunk.SetValue(output, row, Value(key.logical_type));
                        } else if (key.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::NONE) {
                            chunk.SetValue(output, row, GroupedKeyValue(key.logical_type, native_row.key_values[output]));
                        } else {
                            const vector<int64_t> *offsets = nullptr;
                            const vector<uint8_t> *bytes = nullptr;
                            if (key.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::STRING_CASE) {
                                offsets = &state.grouped_multi_key_case_values[output].offsets;
                                bytes = &state.grouped_multi_key_case_values[output].bytes;
                            } else {
                                offsets = &state.grouped_multi_key_dictionary_values[output].offsets;
                                bytes = &state.grouped_multi_key_dictionary_values[output].bytes;
                            }
                            const auto begin = (*offsets)[index];
                            const auto end = (*offsets)[index + 1];
                            chunk.SetValue(output, row, Value(string(
                                reinterpret_cast<const char *>(bytes->data() + begin),
                                NumericCast<idx_t>(end - begin))));
                        }
                    }
                    chunk.SetValue(key_count, row, GroupedPipelineIntegerValue(
                        native_plan->types[key_count], native_row.count));
                }
                state.grouped_output_offset += output_count;
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (state.grouped_numeric_pair_count_window_enabled) {
                if (state.grouped_output_offset >=
                    state.grouped_numeric_pair_count_window_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(
                    STANDARD_VECTOR_SIZE,
                    state.grouped_numeric_pair_count_window_output_end -
                        state.grouped_output_offset);
                chunk.SetCardinality(output_count);
                for (idx_t row = 0; row < output_count; ++row) {
                    const auto index = state.grouped_output_offset + row;
                    for (idx_t output_index = 0;
                         output_index <
                             native_plan->grouped_output_sources.size();
                         ++output_index) {
                        chunk.SetValue(
                            output_index, row,
                            GroupedNumericPairCountWindowOutputValue(
                                *native_plan,
                                native_plan->grouped_output_sources
                                    [output_index],
                                index,
                                state
                                    .grouped_numeric_pair_count_window_rows));
                    }
                }
                state.grouped_output_offset += output_count;
                if (state.grouped_output_offset >=
                    state.grouped_numeric_pair_count_window_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (state.grouped_temporal_minute_count_enabled) {
                if (state.grouped_output_offset >=
                    state.grouped_temporal_minute_count_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(
                    STANDARD_VECTOR_SIZE,
                    state.grouped_temporal_minute_count_output_end -
                        state.grouped_output_offset);
                chunk.SetCardinality(output_count);
                for (idx_t row = 0; row < output_count; ++row) {
                    const auto index = state.grouped_output_offset + row;
                    for (idx_t output_index = 0;
                         output_index <
                             native_plan->grouped_output_sources.size();
                         ++output_index) {
                        chunk.SetValue(
                            output_index, row,
                            GroupedTemporalMinuteCountOutputValue(
                                *native_plan,
                                native_plan->grouped_output_sources
                                    [output_index],
                                index,
                                state.grouped_temporal_minute_count_rows));
                    }
                }
                state.grouped_output_offset += output_count;
                if (state.grouped_output_offset >=
                    state.grouped_temporal_minute_count_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (state.grouped_dictionary_count_once_enabled) {
                if (state.grouped_output_offset >=
                    state.grouped_dictionary_count_once_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(
                    STANDARD_VECTOR_SIZE,
                    state.grouped_dictionary_count_once_output_end -
                        state.grouped_output_offset);
                chunk.SetCardinality(output_count);
                for (idx_t row = 0; row < output_count; ++row) {
                    const auto index = state.grouped_output_offset + row;
                    for (idx_t output_index = 0;
                         output_index <
                             native_plan->grouped_output_sources.size();
                         ++output_index) {
                        chunk.SetValue(
                            output_index, row,
                            GroupedDictionaryCountOnceOutputValue(
                                *native_plan,
                                native_plan
                                    ->grouped_output_sources[output_index],
                                index,
                                state.grouped_dictionary_count_once_keys,
                                state.grouped_dictionary_count_once_rows));
                    }
                }
                state.grouped_output_offset += output_count;
                if (state.grouped_output_offset >=
                    state.grouped_dictionary_count_once_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (state.grouped_dictionary_distinct_once_enabled) {
                if (state.grouped_output_offset >=
                    state.grouped_dictionary_distinct_once_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(
                    STANDARD_VECTOR_SIZE,
                    state.grouped_dictionary_distinct_once_output_end -
                        state.grouped_output_offset);
                chunk.SetCardinality(output_count);
                for (idx_t row = 0; row < output_count; ++row) {
                    const auto index = state.grouped_output_offset + row;
                    for (idx_t output_index = 0;
                         output_index < native_plan->grouped_output_sources.size();
                         ++output_index) {
                        chunk.SetValue(output_index, row,
                            GroupedDictionaryCountOnceOutputValue(
                                *native_plan, native_plan->grouped_output_sources[output_index], index,
                                state.grouped_dictionary_distinct_once_keys,
                                state.grouped_dictionary_distinct_once_rows));
                    }
                }
                state.grouped_output_offset += output_count;
                if (state.grouped_output_offset >=
                    state.grouped_dictionary_distinct_once_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (state.grouped_distinct_once_enabled) {
                if (state.grouped_output_offset >=
                    state.grouped_distinct_once_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(
                    STANDARD_VECTOR_SIZE,
                    state.grouped_distinct_once_output_end -
                        state.grouped_output_offset);
                chunk.SetCardinality(output_count);
                for (idx_t row = 0; row < output_count; ++row) {
                    const auto index = state.grouped_output_offset + row;
                    const auto &key_type = GroupedKeyType(*native_plan, 0);
                    chunk.SetValue(
                        0, row,
                        state.grouped_distinct_once_rows
                                .group_key_validity[index]
                            ? GroupedKeyValue(
                                  key_type,
                                  state.grouped_distinct_once_rows
                                      .group_keys[index])
                            : Value(key_type));
                    chunk.SetValue(
                        1, row,
                        Value::BIGINT(
                            state.grouped_distinct_once_rows
                                .distinct_counts[index]));
                }
                state.grouped_output_offset += output_count;
                if (state.grouped_output_offset >=
                    state.grouped_distinct_once_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (state.grouped_unique_count_enabled) {
                if (state.grouped_output_offset >=
                    state.grouped_unique_count_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                const auto output_count = MinValue<idx_t>(
                    STANDARD_VECTOR_SIZE,
                    state.grouped_unique_count_output_end -
                        state.grouped_output_offset);
                chunk.SetCardinality(output_count);
                for (idx_t row = 0; row < output_count; ++row) {
                    const auto index = state.grouped_output_offset + row;
                    for (idx_t output_index = 0;
                         output_index <
                             native_plan->grouped_output_sources.size();
                         ++output_index) {
                        chunk.SetValue(
                            output_index, row,
                            GroupedUniqueCountOutputValue(
                                *native_plan,
                                native_plan
                                    ->grouped_output_sources[output_index],
                                index,
                                state.grouped_unique_count_rows));
                    }
                }
                state.grouped_output_offset += output_count;
                if (state.grouped_output_offset >=
                    state.grouped_unique_count_output_end) {
                    state.grouped_finished = true;
                    return SourceResultType::FINISHED;
                }
                return SourceResultType::HAVE_MORE_OUTPUT;
            }
            if (state.grouped_output_offset >= state.grouped_sort_indices.size()) {
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            const auto output_count =
                MinValue<idx_t>(STANDARD_VECTOR_SIZE,
                                state.grouped_sort_indices.size() - state.grouped_output_offset);
            chunk.SetCardinality(output_count);
            D_ASSERT(native_plan->grouped_output_sources.size() == chunk.ColumnCount());
            for (idx_t row = 0; row < output_count; row++) {
                const auto sorted_index =
                    state.grouped_sort_indices[state.grouped_output_offset + row];
                for (idx_t output_index = 0;
                     output_index < native_plan->grouped_output_sources.size(); output_index++) {
                    chunk.SetValue(
                        output_index, row,
                        GroupedOutputSourceValue(
                            *native_plan,
                            native_plan->grouped_output_sources[output_index],
                            NumericCast<idx_t>(sorted_index),
                            state.grouped_group_values,
                            state.grouped_string_group_values,
                            state.grouped_composite_group_values,
                            state.grouped_string_min_results,
                            state.grouped_results,
                            state.grouped_finalized_group_count,
                            state.grouped_output_offset + row,
                            state.grouped_encoded_output_count,
                            native_plan->requires_group_key_encoding
                                ? state.grouped_output_offset + row
                                : NumericCast<idx_t>(sorted_index),
                            native_plan->requires_group_key_encoding
                                ? state.grouped_encoded_output_count
                                : state.grouped_finalized_group_count,
                            state.grouped_null_group_id));
                }
            }
            state.grouped_output_offset += output_count;
            if (state.grouped_output_offset >= state.grouped_sort_indices.size()) {
                state.grouped_finished = true;
                return SourceResultType::FINISHED;
            }
            return SourceResultType::HAVE_MORE_OUTPUT;
        }
        D_ASSERT(native_plan->kind == NativePlanKind::CONSTANT_ROW);
        D_ASSERT(native_plan->values.size() == chunk.ColumnCount());
        chunk.SetCardinality(1);
        for (idx_t column = 0; column < native_plan->values.size(); column++) {
            chunk.SetValue(column, 0, native_plan->values[column]);
        }
        return SourceResultType::FINISHED;
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    } catch (...) {
        hook_state->RecordNativeError("unknown native query execution error");
        throw;
    }
}

bool PhysicalTqexExecution::IsSource() const {
    return true;
}

InsertionOrderPreservingMap<string> PhysicalTqexExecution::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    result["mode"] = "whole_query";
    result["children"] = "0";
    return result;
}

} // namespace tqex
} // namespace duckdb
