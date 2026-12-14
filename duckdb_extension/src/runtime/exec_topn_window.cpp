// SPDX-License-Identifier: Apache-2.0
// Ordered TopN windows, timestamp/range windows, and prepared window replays.
#include "runtime/exec_internal.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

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
        TqexGetTableTotalRows(bind.table));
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
    const auto row_count = TqexGetTableTotalRows(bind.table);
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
    const auto row_count = TqexGetTableTotalRows(bind.table);
    if (row_count <= 0 ||
        row_count > TQEX_TEMPORAL_COUNT_ONCE_MAX_INPUT_ROWS) {
        result.reason = "ROW_COUNT_OUT_OF_RANGE";
        return result;
    }
    result.eligible = true;
    result.reason = "ELIGIBLE";
    return result;
}

NativeMultiKeyCountOnceView ExecuteMultiKeyCountWindow(
    const NativePlan &plan, const TqexExecutionSourceState &state,
    const tqex_batch_state *batch, const vector<int32_t> &slots,
    CachedResidentBatch *cached,
    shared_ptr<NativeExactCodeDomain> case_order_domain) {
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

bool TryOrderedRangeWindow(ExecutionContext &ctx, const NativePlan &plan,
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
    if (FindTzdbForDuckTable(ctx.client, table)) return false;
    const auto rows = TqexGetTableTotalRows(ctx.client, table);
    if (rows < 1000000) return false;
    auto stats = table.GetStatistics(ctx.client, NumericCast<column_t>(column.GetPrimaryIndex()));
    if (!stats || !NumericStats::HasMinMax(*stats)) return false;
    const auto minimum = NumericStats::Min(*stats), maximum = NumericStats::Max(*stats);
    if (minimum.IsNull() || maximum.IsNull() || minimum.type() != key.type || maximum.type() != key.type) return false;
    const auto lo = minimum.GetValue<timestamp_t>().value, hi = maximum.GetValue<timestamp_t>().value;
    if (lo >= hi) return false;
    const auto window = OrderedWindowLimit(plan);
    const auto group_rows = TqexGetTableRowGroupSize(ctx.client, table);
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

bool TryTimestampPrefixWindow(ExecutionContext &context, const NativePlan &plan,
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

SourceResultType ExecuteOrderedFilteredScanPath(ExecutionContext &context, DataChunk &chunk,
                                                OperatorSourceInput &input,
                                                const NativePlan *native_plan,
                                                TqexExecutionSourceState &state,
                                                const shared_ptr<TqexClientContextState> &hook_state) {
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
        const auto &scan = state.EffectivePrimaryScan(*native_plan->scan);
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

bool TryExecuteGroupedTopNAndPreparedWindows(DataChunk &chunk, OperatorSourceInput &input,
                                             const NativePlan *native_plan,
                                             TqexExecutionSourceState &state,
                                             SourceResultType &out_result) {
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
            { out_result = SourceResultType::FINISHED; return true; }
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
            { out_result = SourceResultType::FINISHED; return true; }
        }
        { out_result = SourceResultType::HAVE_MORE_OUTPUT; return true; }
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
        { out_result = count ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED; return true; }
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
        { out_result = count ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED; return true; }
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
        { out_result = state.grouped_finished ? SourceResultType::FINISHED : SourceResultType::HAVE_MORE_OUTPUT; return true; }
    }
    return false;
}

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
