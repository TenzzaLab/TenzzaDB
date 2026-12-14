// SPDX-License-Identifier: Apache-2.0
// Grouped aggregate morsels, qualification, scan loop, and specialized grouped paths.
#include "runtime/exec_internal.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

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
    const auto total_rows = TqexGetTableTotalRows(table);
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
        int64_t minimum_value = 0;
        int64_t maximum_value = 0;
        if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, table)) {
            TableZoneMapSummary summary;
            if (!RowGroupPruner::ComputeTableZoneMapSummaryTzdb(
                    *tz, column_id.GetPrimaryIndex(), spec.result_type, summary) ||
                !summary.valid) {
                throw InvalidInputException(
                    "native grouped affine determinant range is unavailable from .tzdb; refusing unchecked key elimination");
            }
            if (!summary.can_have_no_null) {
                continue;
            }
            if (!summary.has_minmax) {
                throw InvalidInputException(
                    "native grouped affine determinant min/max is unavailable from .tzdb; refusing unchecked key elimination");
            }
            minimum_value = summary.min_val;
            maximum_value = summary.max_val;
        } else {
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
           TqexGetTableTotalRows(bind.table) <=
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
           TqexGetTableTotalRows(bind.table) <=
               NATIVE_SCAN_MORSEL_ROWS;
}

bool CanDeferGroupedReductionState(const NativePlan &plan, const TqexExecutionSourceState &state) {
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

NativeGroupedScanMorsel::NativeGroupedScanMorsel(const NativePlan &plan_p,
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

void NativeGroupedScanMorsel::AppendBudgeted(DataChunk &chunk, TqexExecutionSourceState &state) {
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

bool NativeGroupedScanMorsel::Full() const {
    return row_count >= target_rows;
}

bool NativeGroupedScanMorsel::Empty() const {
    return row_count == 0;
}

bool NativeGroupedScanMorsel::RequiresRawStrings() const {
    for (idx_t column = 0; column < columns.size(); column++) {
        if (columns[column].Active() && !omit_raw_varchar[column] &&
            columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
            return true;
        }
    }
    return false;
}

void NativeGroupedScanMorsel::Flush(TqexExecutionSourceState &state) {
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

void NativeGroupedScanMorsel::AppendSmallTextMatch(idx_t key, idx_t value, const Value &group, const Value &text) {
    columns[key].AppendValue(group);
    columns[value].AppendValue(text);
    ++row_count;
}

bool NativeGroupedScanMorsel::SmallTextWindowEligible(const NativePlan &plan, const TqexExecutionSourceState &state) {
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

bool NativeGroupedScanMorsel::FinishSmallTextWindow(TqexExecutionSourceState &state, DataChunk &out) {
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

SourceResultType ExecuteGroupedAggregateScanPath(ExecutionContext &context, DataChunk &chunk,
                                                 OperatorSourceInput &input,
                                                 const NativePlan *native_plan,
                                                 TqexExecutionSourceState &state,
                                                 const shared_ptr<TqexClientContextState> &hook_state) {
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
    SourceResultType window_result = SourceResultType::FINISHED;
    if (TryExecuteGroupedTopNAndPreparedWindows(chunk, input, native_plan, state, window_result)) {
        return window_result;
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
        const auto &scan = state.EffectivePrimaryScan(*native_plan->scan);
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
                if (TqexGetTableTotalRows(bind.table) != 0) {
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
                if (TqexGetTableTotalRows(bind.table) != 0) {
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
                if (TqexGetTableTotalRows(bind.table) != 0) {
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
            FinalizeGenericGroupedOutput(native_plan, state);
        }
        state.grouped_prepared = true;
        state.CompleteResidentCacheBuild();
    }
    return EmitGroupedAggregateOutput(chunk, native_plan, state);
}

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
