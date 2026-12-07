// SPDX-License-Identifier: Apache-2.0
// Result value materialization, dense key export, generic grouped finalization, and output emission.
#include "runtime/exec_internal.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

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
    const TqexExecutionSourceState *execution_state) {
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

void FinalizeGenericGroupedOutput(const NativePlan *native_plan,
                                  TqexExecutionSourceState &state) {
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

SourceResultType EmitGroupedAggregateOutput(DataChunk &chunk, const NativePlan *native_plan,
                                            TqexExecutionSourceState &state) {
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

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
