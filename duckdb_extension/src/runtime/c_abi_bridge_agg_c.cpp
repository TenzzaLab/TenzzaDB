// SPDX-License-Identifier: Apache-2.0
// C ABI bridge for composite group keys and representative payload capture/export.
#include "c_abi_bridge_internal.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <string>

namespace duckdb {
namespace tqex {

shared_ptr<NativeCompositeGroupKeyProgram> NativeAggregateBackend::CreateCompositeGroupKey(
    const vector<int32_t> &scalar_types) const {
    auto create_fn = RequireFeature(syms->composite_group_key_create, "composite group key",
                                    "creation");
    auto destroy_fn = RequireFeature(syms->composite_group_key_destroy, "composite group key",
                                     "destruction");
    if (scalar_types.empty()) {
        throw ExecutorException(
            "TQEX native composite group key creation failed: at least one component is required");
    }
    if (scalar_types.size() > TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS) {
        throw ExecutorException(
            "TQEX native composite group key creation failed: component count exceeds the C API limit");
    }
    for (auto scalar_type : scalar_types) {
        if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
            throw ExecutorException(
                "TQEX native composite group key creation failed: unsupported component scalar type");
        }
    }

    tqex_composite_group_key_state *state = nullptr;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    const auto component_count = NumericCast<int32_t>(scalar_types.size());
    if (create_fn(scalar_types.data(), component_count, device_index, &state, error.data(),
                  error.size()) != 0 || !state) {
        const string detail =
            error[0] ? string(error.data()) : "unknown composite group key creation failure";
        throw ExecutorException("TQEX native composite group key creation failed: " + detail);
    }
    return shared_ptr<NativeCompositeGroupKeyProgram>(
        new NativeCompositeGroupKeyProgram(destroy_fn, state, scalar_types));
}

bool NativeAggregateBackend::SupportsCompositeGroupKeyPackedMixed() const {
    return syms->composite_group_key_create_packed_mixed != nullptr;
}

shared_ptr<NativeCompositeGroupKeyProgram>
NativeAggregateBackend::CreateCompositeGroupKeyPackedMixed(
    const vector<int32_t> &scalar_types,
    const vector<tqex_composite_group_key_component_domain> &domains) const {
    auto create_fn = RequireFeature(
        syms->composite_group_key_create_packed_mixed,
        "packed mixed composite group key", "creation");
    auto destroy_fn = RequireFeature(
        syms->composite_group_key_destroy,
        "packed mixed composite group key", "destruction");
    if (scalar_types.empty() ||
        scalar_types.size() > TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS ||
        domains.size() != scalar_types.size()) {
        throw InvalidInputException(
            "TQEX packed mixed composite domains must match one to eight scalar components");
    }
    for (idx_t component = 0; component < scalar_types.size(); ++component) {
        const auto scalar_type = scalar_types[component];
        const auto &domain = domains[component];
        if ((scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
             scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 &&
             scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) ||
            (domain.nullable != 0 && domain.nullable != 1)) {
            throw InvalidInputException(
                "TQEX packed mixed composite scalar type or nullability is invalid");
        }
        if (domain.kind ==
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_NUMERIC_RANGE) {
            if (scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING ||
                domain.min_value > domain.max_value ||
                domain.dictionary_domain_id != 0 ||
                domain.dictionary_cardinality != 0) {
                throw InvalidInputException(
                    "TQEX packed mixed numeric component domain is invalid");
            }
        } else if (
            domain.kind ==
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_AUTHORITATIVE_DICTIONARY) {
            if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING ||
                domain.dictionary_domain_id == 0 ||
                domain.dictionary_cardinality < 0 ||
                domain.min_value != 0 || domain.max_value != 0) {
                throw InvalidInputException(
                    "TQEX packed mixed dictionary component domain is invalid");
            }
        } else if (
            domain.kind !=
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_UNKNOWN) {
            throw InvalidInputException(
                "TQEX packed mixed composite domain kind is invalid");
        }
    }

    tqex_composite_group_key_state *state = nullptr;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(
            scalar_types.data(), domains.data(),
            NumericCast<int32_t>(scalar_types.size()), device_index,
            &state, error.data(), error.size()) != 0 || !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail =
            error[0] ? string(error.data())
                     : "unknown packed mixed composite creation failure";
        throw ExecutorException(
            "TQEX packed mixed composite group key creation failed: " +
            detail);
    }
    return shared_ptr<NativeCompositeGroupKeyProgram>(
        new NativeCompositeGroupKeyProgram(destroy_fn, state,
                                           scalar_types));
}

shared_ptr<NativeCompositeGroupKeyProgram>
NativeAggregateBackend::CreateCompositeGroupKeyBounded(
    const vector<int32_t> &scalar_types, int64_t max_groups,
    int64_t max_string_bytes, int64_t max_live_payload_bytes) const {
    auto create_fn = RequireFeature(
        syms->composite_group_key_create_bounded, "bounded composite group key",
        "creation");
    auto destroy_fn = RequireFeature(
        syms->composite_group_key_destroy, "bounded composite group key",
        "destruction");
    if (scalar_types.empty() ||
        scalar_types.size() > TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS ||
        max_groups < 0 || max_string_bytes < 0 ||
        max_live_payload_bytes < 0) {
        throw ExecutorException(
            "TQEX bounded composite group key creation contract is invalid");
    }
    for (auto scalar_type : scalar_types) {
        if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
            throw ExecutorException(
                "TQEX bounded composite group key creation has an unsupported component type");
        }
    }
    tqex_composite_group_key_state *state = nullptr;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(scalar_types.data(),
                  NumericCast<int32_t>(scalar_types.size()), device_index,
                  max_groups, max_string_bytes, max_live_payload_bytes,
                  &state, error.data(), error.size()) != 0 || !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded composite group key creation failure";
        throw ExecutorException(
            "TQEX bounded composite group key creation failed: " + detail);
    }
    return shared_ptr<NativeCompositeGroupKeyProgram>(
        new NativeCompositeGroupKeyProgram(destroy_fn, state, scalar_types));
}

int32_t NativeAggregateBackend::EncodeCompositeGroupKeyBatch(
    const NativeCompositeGroupKeyProgram &program, tqex_batch_state *batch,
    const vector<int32_t> &key_slots) const {
    auto encode_fn = RequireFeature(syms->composite_group_key_encode_batch,
                                    "composite group key", "encoding");
    if (!batch) {
        throw ExecutorException(
            "TQEX native composite group key encoding failed: batch must not be null");
    }
    if (key_slots.size() != program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native composite group key encoding failed: key slot arity differs from component count");
    }
    for (auto key_slot : key_slots) {
        if (key_slot < 0) {
            throw ExecutorException(
                "TQEX native composite group key encoding failed: key slots must be non-negative");
        }
    }

    int32_t output_slot = -1;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (encode_fn(program.state, batch, key_slots.data(),
                  NumericCast<int32_t>(key_slots.size()), &output_slot, error.data(),
                  error.size()) != 0 || output_slot < 0) {
        const string detail =
            error[0] ? string(error.data()) : "unknown composite group key encoding failure";
        throw ExecutorException("TQEX native composite group key encoding failed: " + detail);
    }
    return output_slot;
}

int32_t NativeAggregateBackend::LookupCompositeGroupKeyBatch(
    const NativeCompositeGroupKeyProgram &program, tqex_batch_state *batch,
    const vector<int32_t> &key_slots) const {
    using LookupFn = int32_t (*)(
        const tqex_composite_group_key_state *, tqex_batch_state *,
        const int32_t *, int32_t, int32_t *, char *, size_t);
    auto lookup_fn = LoadSymbol<LookupFn>(
        handle, "tqex_composite_group_key_state_lookup_batch");
    if (!batch || key_slots.size() != program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native composite group key lookup contract is invalid");
    }
    for (auto key_slot : key_slots) {
        if (key_slot < 0) {
            throw ExecutorException(
                "TQEX native composite group key lookup slots must be non-negative");
        }
    }
    int32_t output_slot = -1;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (lookup_fn(program.state, batch, key_slots.data(),
                  NumericCast<int32_t>(key_slots.size()), &output_slot,
                  error.data(), error.size()) != 0 || output_slot < 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown composite group key lookup failure";
        throw ExecutorException(
            "TQEX native composite group key lookup failed: " + detail);
    }
    return output_slot;
}

int64_t NativeAggregateBackend::ActiveGroupCount(
    const NativeCompositeGroupKeyProgram &program) const {
    auto active_count_fn = RequireFeature(syms->composite_group_key_active_group_count,
                                          "composite group key", "active group count");
    const auto group_count = active_count_fn(program.state);
    if (group_count < 0) {
        throw ExecutorException(
            "TQEX native composite group key count failed: backend returned a negative count");
    }
    return group_count;
}

int64_t NativeAggregateBackend::CompositeGroupKeyCurrentStringBytes(
    const NativeCompositeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        syms->composite_group_key_current_string_bytes,
        "bounded composite group key", "current retained VARCHAR bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded composite group key returned invalid current VARCHAR bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::CompositeGroupKeyCurrentPayloadBytes(
    const NativeCompositeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        syms->composite_group_key_current_payload_bytes,
        "bounded composite group key", "current logical payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded composite group key returned invalid current payload bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::CompositeGroupKeyPeakPayloadBytes(
    const NativeCompositeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        syms->composite_group_key_peak_payload_bytes,
        "bounded composite group key", "peak logical payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded composite group key returned invalid peak payload bytes");
    }
    return count;
}

NativeDenseCompositeComponent NativeAggregateBackend::ExportDenseCompositeComponent(
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    int64_t start_index, int64_t key_count) const {
    auto export_fn = RequireFeature(syms->composite_group_key_export_dense_component,
                                    "composite group key", "dense component export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native composite group key export failed: component index is out of range");
    }
    const auto scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    if (scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
        throw ExecutorException(
            "TQEX native composite group key export failed: VARCHAR component requires string export");
    }
    if (start_index < 0) {
        throw ExecutorException(
            "TQEX native composite group key export failed: start_index must be non-negative");
    }
    if (key_count < 0) {
        throw ExecutorException(
            "TQEX native composite group key export failed: key_count must be non-negative");
    }
    const auto group_count = ActiveGroupCount(program);
    if (start_index > group_count || key_count > group_count - start_index) {
        throw ExecutorException(
            "TQEX native composite group key export failed: requested keys exceed the dense key range");
    }

    NativeDenseCompositeComponent result;
    result.scalar_type = scalar_type;
    result.offsets.clear();
    result.dense_ids.reserve(NumericCast<size_t>(key_count));
    for (int64_t index = 0; index < key_count; ++index) {
        result.dense_ids.push_back(start_index + index);
    }
    result.values.resize(NumericCast<size_t>(key_count));
    result.validity.resize(NumericCast<size_t>(key_count));
    if (key_count == 0) {
        return result;
    }

    int64_t written = -1;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.state, component_index, start_index, result.values.data(),
                  result.validity.data(), key_count, &written, error.data(),
                  error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data()) : "unknown composite group key export failure";
        throw ExecutorException("TQEX native composite group key export failed: " + detail);
    }
    if (written != key_count) {
        throw ExecutorException(
            "TQEX native composite group key export failed: backend returned an incomplete component");
    }
    for (int64_t index = 0; index < key_count; ++index) {
        const auto output_index = NumericCast<size_t>(index);
        const auto is_valid = result.validity[output_index] != 0;
        if (!is_valid && result.values[output_index] != 0) {
            throw ExecutorException(
                "TQEX native composite group key export failed: NULL component is not canonicalized");
        }
        result.validity[output_index] = is_valid ? 1 : 0;
    }
    return result;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportDenseCompositeStringComponent(
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    int64_t start_index, int64_t key_count) const {
    auto export_fn = RequireFeature(
        syms->composite_group_key_export_dense_string_component,
        "composite group key", "dense VARCHAR component export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: component index is out of range");
    }
    const auto scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: component is not VARCHAR");
    }
    if (start_index < 0 || key_count < 0) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: start and count must be non-negative");
    }
    const auto group_count = ActiveGroupCount(program);
    if (start_index > group_count || key_count > group_count - start_index) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: requested keys exceed the dense key range");
    }

    NativeDenseCompositeComponent result;
    result.scalar_type = scalar_type;
    result.values.clear();
    if (NumericCast<uint64_t>(key_count) >=
        NumericCast<uint64_t>(result.offsets.max_size())) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: requested key count exceeds host capacity");
    }
    result.offsets.reserve(NumericCast<size_t>(key_count + 1));
    result.validity.reserve(NumericCast<size_t>(key_count));
    result.dense_ids.reserve(NumericCast<size_t>(key_count));
    for (int64_t index = 0; index < key_count; ++index) {
        result.dense_ids.push_back(start_index + index);
    }
    if (key_count == 0) {
        return result;
    }

    int64_t current_index = start_index;
    const auto end_index = start_index + key_count;
    while (current_index < end_index) {
        const auto string_capacity = std::min<int64_t>(
            end_index - current_index, COMPOSITE_STRING_OFFSET_CHUNK);
        vector<int64_t> offsets(NumericCast<size_t>(string_capacity + 1));
        vector<uint8_t> validity(NumericCast<size_t>(string_capacity));
        int64_t byte_capacity = COMPOSITE_STRING_INITIAL_BYTES;

        while (true) {
            vector<uint8_t> bytes(NumericCast<size_t>(byte_capacity));
            int64_t offsets_written = 0;
            int64_t bytes_written = 0;
            std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
            if (export_fn(
                    program.state, component_index, current_index,
                    offsets.data(), NumericCast<int64_t>(offsets.size()),
                    bytes.data(), byte_capacity, validity.data(),
                    NumericCast<int64_t>(validity.size()), &offsets_written,
                    &bytes_written, error.data(), error.size()) != 0) {
                const string detail =
                    error[0] ? string(error.data())
                             : "unknown composite VARCHAR export failure";
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: " + detail);
            }
            if (offsets_written < 1 ||
                offsets_written > NumericCast<int64_t>(offsets.size())) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: invalid offset count");
            }
            if (bytes_written < 0 || bytes_written > byte_capacity ||
                offsets[0] != 0 ||
                offsets[NumericCast<size_t>(offsets_written - 1)] !=
                    bytes_written) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: invalid packed byte span");
            }
            for (int64_t offset_index = 1; offset_index < offsets_written;
                 ++offset_index) {
                if (offsets[NumericCast<size_t>(offset_index)] <
                        offsets[NumericCast<size_t>(offset_index - 1)] ||
                    offsets[NumericCast<size_t>(offset_index)] > bytes_written) {
                    throw ExecutorException(
                        "TQEX native composite VARCHAR export failed: invalid string offsets");
                }
            }

            const auto strings_written = offsets_written - 1;
            if (strings_written > string_capacity) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: string count exceeds capacity");
            }
            if (strings_written == 0) {
                if (byte_capacity >= COMPOSITE_STRING_MAX_BYTES) {
                    throw ExecutorException(
                        "TQEX native composite VARCHAR export failed: one string exceeds the 64 MiB export limit");
                }
                byte_capacity = std::min<int64_t>(
                    byte_capacity * 2, COMPOSITE_STRING_MAX_BYTES);
                continue;
            }

            const auto byte_base =
                NumericCast<int64_t>(result.bytes.size());
            if (bytes_written >
                COMPOSITE_STRING_MAX_BYTES - byte_base) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: selected range exceeds the 64 MiB export limit");
            }
            if (NumericCast<size_t>(bytes_written) >
                result.bytes.max_size() - result.bytes.size()) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: packed bytes exceed host capacity");
            }
            result.bytes.insert(
                result.bytes.end(), bytes.begin(),
                bytes.begin() + NumericCast<size_t>(bytes_written));
            for (int64_t string_index = 0;
                 string_index < strings_written; ++string_index) {
                const auto output_validity =
                    validity[NumericCast<size_t>(string_index)] != 0;
                const auto string_begin =
                    offsets[NumericCast<size_t>(string_index)];
                const auto string_end =
                    offsets[NumericCast<size_t>(string_index + 1)];
                if (!output_validity && string_begin != string_end) {
                    throw ExecutorException(
                        "TQEX native composite VARCHAR export failed: NULL payload is not canonical empty");
                }
                result.validity.push_back(output_validity ? 1 : 0);
            }
            for (int64_t offset_index = 1; offset_index < offsets_written;
                 ++offset_index) {
                const auto offset =
                    offsets[NumericCast<size_t>(offset_index)];
                if (offset > std::numeric_limits<int64_t>::max() - byte_base) {
                    throw ExecutorException(
                        "TQEX native composite VARCHAR export failed: packed offset overflow");
                }
                result.offsets.push_back(byte_base + offset);
            }
            current_index += strings_written;
            break;
        }
    }
    if (result.offsets.size() != NumericCast<size_t>(key_count + 1) ||
        result.validity.size() != NumericCast<size_t>(key_count) ||
        result.offsets.back() != NumericCast<int64_t>(result.bytes.size())) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: packed result is incomplete");
    }
    return result;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportSelectedDenseCompositeComponent(
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    const vector<int64_t> &selected_dense_ids) const {
    NativeSelectedVarcharByteBudget varchar_budget;
    return ExportSelectedDenseCompositeComponent(
        program, component_index, selected_dense_ids, varchar_budget);
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportSelectedDenseCompositeComponent(
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    const vector<int64_t> &selected_dense_ids,
    NativeSelectedVarcharByteBudget &varchar_budget) const {
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native selected composite export failed: component index is out of range");
    }
    if (selected_dense_ids.size() >
        NumericCast<size_t>(COMPOSITE_SELECTED_EXPORT_LIMIT)) {
        throw ExecutorException(
            "TQEX native selected composite export failed: selected window exceeds 4096 keys");
    }
    NativeDenseCompositeComponent result;
    result.scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    result.dense_ids = selected_dense_ids;
    const auto is_string =
        result.scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING;
    const auto selected_count =
        NumericCast<int64_t>(selected_dense_ids.size());
    if (!is_string) {
        result.offsets.clear();
    }
    if (selected_dense_ids.empty()) {
        return result;
    }
    result.validity.resize(selected_dense_ids.size());
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (is_string) {
        auto export_fn = RequireFeature(
            syms->composite_group_key_export_selected_dense_string_component,
            "composite group key", "selected dense VARCHAR component export");
        const auto byte_capacity = varchar_budget.RemainingBytes();
        std::unique_ptr<uint8_t[]> byte_buffer(
            byte_capacity > 0
                ? new uint8_t[NumericCast<size_t>(byte_capacity)]
                : nullptr);
        result.offsets.resize(selected_dense_ids.size() + 1);
        int64_t offsets_written = 0;
        int64_t bytes_written = 0;
        if (export_fn(
                program.state, component_index, selected_dense_ids.data(),
                selected_count, result.offsets.data(),
                NumericCast<int64_t>(result.offsets.size()),
                byte_buffer.get(), byte_capacity, result.validity.data(),
                selected_count, &offsets_written, &bytes_written,
                error.data(), error.size()) != 0) {
            const string detail =
                error[0] ? string(error.data())
                         : "unknown selected composite VARCHAR export failure";
            throw ExecutorException(
                "TQEX native selected composite export failed: " + detail);
        }
        if (offsets_written != selected_count + 1 || bytes_written < 0 ||
            bytes_written > byte_capacity || result.offsets.front() != 0 ||
            result.offsets.back() != bytes_written) {
            throw ExecutorException(
                "TQEX native selected composite export failed: VARCHAR result is incomplete");
        }
        varchar_budget.PreflightAndReserve(
            bytes_written,
            "composite VARCHAR group-key component " +
                std::to_string(component_index));
        if (bytes_written > 0) {
            result.bytes.assign(
                byte_buffer.get(),
                byte_buffer.get() + NumericCast<size_t>(bytes_written));
        }
    } else {
        auto export_fn = RequireFeature(
            syms->composite_group_key_export_selected_dense_component,
            "composite group key", "selected dense numeric component export");
        result.values.resize(selected_dense_ids.size());
        int64_t written = 0;
        if (export_fn(
                program.state, component_index, selected_dense_ids.data(),
                selected_count, result.values.data(), result.validity.data(),
                selected_count, &written, error.data(), error.size()) != 0) {
            const string detail =
                error[0] ? string(error.data())
                         : "unknown selected composite numeric export failure";
            throw ExecutorException(
                "TQEX native selected composite export failed: " + detail);
        }
        if (written != selected_count) {
            throw ExecutorException(
                "TQEX native selected composite export failed: numeric result is incomplete");
        }
    }
    return result;
}

bool NativeAggregateBackend::SupportsCompositeDictionaryCodeExport() const {
    return syms->composite_group_key_export_selected_dense_dictionary_codes !=
           nullptr;
}

NativeSelectedCompositeDictionaryCodes
NativeAggregateBackend::ExportSelectedDenseCompositeDictionaryCodes(
    const NativeCompositeGroupKeyProgram &program,
    int32_t component_index,
    const vector<int64_t> &selected_dense_ids) const {
    auto export_fn = RequireFeature(
        syms->composite_group_key_export_selected_dense_dictionary_codes,
        "composite group key", "selected dictionary-code export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >=
            program.scalar_types.size() ||
        program.scalar_types[NumericCast<size_t>(component_index)] !=
            TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
        throw InvalidInputException(
            "TQEX selected composite dictionary export requires a VARCHAR component");
    }
    if (selected_dense_ids.size() >
        NumericCast<size_t>(COMPOSITE_SELECTED_EXPORT_LIMIT)) {
        throw InvalidInputException(
            "TQEX selected composite dictionary export exceeds 4096 keys");
    }
    NativeSelectedCompositeDictionaryCodes output;
    output.codes.resize(selected_dense_ids.size());
    output.validity.resize(selected_dense_ids.size());
    int64_t written = 0;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(
            program.state, component_index,
            selected_dense_ids.empty() ? nullptr
                                       : selected_dense_ids.data(),
            NumericCast<int64_t>(selected_dense_ids.size()),
            output.codes.empty() ? nullptr : output.codes.data(),
            output.validity.empty() ? nullptr : output.validity.data(),
            NumericCast<int64_t>(output.codes.size()),
            &output.domain.id, &output.domain.cardinality,
            &output.domain.semantics, &written, error.data(),
            error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown composite dictionary-code export failure";
        throw ExecutorException(
            "TQEX native selected composite dictionary-code export failed: " +
            detail);
    }
    output.domain.device_index = device_index;
    if (written !=
            NumericCast<int64_t>(selected_dense_ids.size()) ||
        output.domain.id == 0 || output.domain.cardinality < 0 ||
        output.domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
        throw ExecutorException(
            "TQEX native selected composite dictionary-code export returned invalid metadata");
    }
    return output;
}

shared_ptr<NativeRepresentativePayloadProgram>
NativeAggregateBackend::CreateRepresentativePayload(
    const vector<int32_t> &scalar_types, int32_t validation_mode,
    int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes) const {
    auto create_fn = RequireFeature(
        syms->representative_payload_create, "representative payload", "creation");
    auto destroy_fn = RequireFeature(
        syms->representative_payload_destroy, "representative payload", "destruction");
    if (scalar_types.empty() ||
        scalar_types.size() > TQEX_REPRESENTATIVE_PAYLOAD_MAX_COMPONENTS ||
        (validation_mode != TQEX_REPRESENTATIVE_PAYLOAD_PROVEN &&
         validation_mode != TQEX_REPRESENTATIVE_PAYLOAD_RUNTIME_EXACT) ||
        max_groups < 0 || max_string_bytes < 0 ||
        max_live_payload_bytes < 0) {
        throw ExecutorException(
            "TQEX representative payload creation contract is invalid");
    }
    for (const auto scalar_type : scalar_types) {
        if (scalar_type != TQEX_REPRESENTATIVE_SCALAR_INT32 &&
            scalar_type != TQEX_REPRESENTATIVE_SCALAR_INT64 &&
            scalar_type != TQEX_REPRESENTATIVE_SCALAR_BOOL &&
            scalar_type != TQEX_REPRESENTATIVE_SCALAR_STRING) {
            throw ExecutorException(
                "TQEX representative payload creation has an unsupported component type");
        }
    }

    tqex_representative_payload_state *state = nullptr;
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (create_fn(scalar_types.data(),
                  NumericCast<int32_t>(scalar_types.size()), validation_mode,
                  device_index, max_groups, max_string_bytes,
                  max_live_payload_bytes, &state, error.data(),
                  error.size()) != 0 ||
        !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative payload creation failure";
        throw ExecutorException(
            "TQEX representative payload creation failed: " + detail);
    }
    return shared_ptr<NativeRepresentativePayloadProgram>(
        new NativeRepresentativePayloadProgram(destroy_fn, state,
                                               scalar_types));
}

void NativeAggregateBackend::CaptureRepresentativePayload(
    const NativeRepresentativePayloadProgram &program,
    const tqex_batch_state *batch, int32_t group_id_slot,
    const vector<int32_t> &payload_slots, int64_t active_group_count,
    int64_t max_call_live_payload_bytes) const {
    auto capture_fn = RequireFeature(
        syms->representative_payload_capture, "representative payload", "capture");
    if (!batch || group_id_slot < 0 ||
        payload_slots.size() != program.scalar_types.size() ||
        active_group_count < 0 || max_call_live_payload_bytes < 0) {
        throw ExecutorException(
            "TQEX representative payload capture contract is invalid");
    }
    for (const auto payload_slot : payload_slots) {
        if (payload_slot < 0) {
            throw ExecutorException(
                "TQEX representative payload capture slots must be non-negative");
        }
    }
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (capture_fn(program.state, batch, group_id_slot,
                   payload_slots.data(),
                   NumericCast<int32_t>(payload_slots.size()),
                   active_group_count, max_call_live_payload_bytes,
                   error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative payload capture failure";
        throw ExecutorException(
            "TQEX representative payload capture failed: " + detail);
    }
}

void NativeAggregateBackend::FinalizeRepresentativePayloadValidation(
    const NativeRepresentativePayloadProgram &program) const {
    auto finalize_fn = RequireFeature(
        syms->representative_payload_finalize_validation, "representative payload",
        "validation finalization");
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative payload validation failure";
        throw ExecutorException(
            "TQEX representative payload validation failed: " + detail);
    }
}

int64_t NativeAggregateBackend::RepresentativePayloadActiveGroupCount(
    const NativeRepresentativePayloadProgram &program) const {
    auto count_fn = RequireFeature(
        syms->representative_payload_active_group_count, "representative payload",
        "active group count");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX representative payload returned an invalid active group count");
    }
    return count;
}

int64_t NativeAggregateBackend::RepresentativePayloadCurrentStringBytes(
    const NativeRepresentativePayloadProgram &program) const {
    auto count_fn = RequireFeature(
        syms->representative_payload_current_string_bytes, "representative payload",
        "current retained VARCHAR bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX representative payload returned invalid current VARCHAR bytes");
    }
    return count;
}

int64_t
NativeAggregateBackend::RepresentativePayloadCurrentLivePayloadBytes(
    const NativeRepresentativePayloadProgram &program) const {
    auto count_fn = RequireFeature(
        syms->representative_payload_current_live_payload_bytes,
        "representative payload", "current live payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX representative payload returned invalid current live payload bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::RepresentativePayloadPeakLivePayloadBytes(
    const NativeRepresentativePayloadProgram &program) const {
    auto count_fn = RequireFeature(
        syms->representative_payload_peak_live_payload_bytes,
        "representative payload", "peak live payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX representative payload returned invalid peak live payload bytes");
    }
    return count;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportDenseRepresentativePayloadComponent(
    const NativeRepresentativePayloadProgram &program,
    int32_t component_index, int64_t start_index,
    int64_t group_count) const {
    auto export_fn = RequireFeature(
        syms->representative_payload_export_dense_component,
        "representative payload", "dense component export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX representative payload export component is out of range");
    }
    const auto scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    if (scalar_type == TQEX_REPRESENTATIVE_SCALAR_STRING) {
        throw ExecutorException(
            "TQEX representative payload numeric export does not accept VARCHAR");
    }
    if (start_index < 0 || group_count < 0) {
        throw ExecutorException(
            "TQEX representative payload export range must be non-negative");
    }
    const auto active_group_count =
        RepresentativePayloadActiveGroupCount(program);
    if (start_index > active_group_count ||
        group_count > active_group_count - start_index) {
        throw ExecutorException(
            "TQEX representative payload export exceeds the dense group range");
    }

    NativeDenseCompositeComponent result;
    result.scalar_type = scalar_type;
    result.offsets.clear();
    result.values.resize(NumericCast<size_t>(group_count));
    result.validity.resize(NumericCast<size_t>(group_count));
    result.dense_ids.reserve(NumericCast<size_t>(group_count));
    for (int64_t index = 0; index < group_count; ++index) {
        result.dense_ids.push_back(start_index + index);
    }
    if (group_count == 0) {
        return result;
    }
    int64_t written = -1;
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.state, component_index, start_index,
                  result.values.data(), result.validity.data(), group_count,
                  &written, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative payload numeric export failure";
        throw ExecutorException(
            "TQEX representative payload numeric export failed: " + detail);
    }
    if (written != group_count) {
        throw ExecutorException(
            "TQEX representative payload numeric export was incomplete");
    }
    for (int64_t index = 0; index < group_count; ++index) {
        const auto output_index = NumericCast<size_t>(index);
        const auto is_valid = result.validity[output_index] != 0;
        if (!is_valid && result.values[output_index] != 0) {
            throw ExecutorException(
                "TQEX representative payload NULL value was not canonicalized");
        }
        result.validity[output_index] = is_valid ? 1 : 0;
    }
    return result;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportDenseRepresentativePayloadStringComponent(
    const NativeRepresentativePayloadProgram &program,
    int32_t component_index, int64_t start_index,
    int64_t group_count) const {
    auto export_fn = RequireFeature(
        syms->representative_payload_export_dense_string_component,
        "representative payload", "dense VARCHAR component export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export component is out of range");
    }
    const auto scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    if (scalar_type != TQEX_REPRESENTATIVE_SCALAR_STRING) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export requires a VARCHAR component");
    }
    if (start_index < 0 || group_count < 0) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export range must be non-negative");
    }
    const auto active_group_count =
        RepresentativePayloadActiveGroupCount(program);
    if (start_index > active_group_count ||
        group_count > active_group_count - start_index) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export exceeds the dense group range");
    }

    NativeDenseCompositeComponent result;
    result.scalar_type = scalar_type;
    result.values.clear();
    result.dense_ids.reserve(NumericCast<size_t>(group_count));
    for (int64_t index = 0; index < group_count; ++index) {
        result.dense_ids.push_back(start_index + index);
    }
    if (group_count == 0) {
        return result;
    }
    if (NumericCast<uint64_t>(group_count) >=
        NumericCast<uint64_t>(result.offsets.max_size())) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export exceeds host capacity");
    }
    result.offsets.reserve(NumericCast<size_t>(group_count + 1));
    result.validity.reserve(NumericCast<size_t>(group_count));

    int64_t current_index = start_index;
    const auto end_index = start_index + group_count;
    while (current_index < end_index) {
        const auto string_capacity = std::min<int64_t>(
            end_index - current_index, COMPOSITE_STRING_OFFSET_CHUNK);
        vector<int64_t> offsets(NumericCast<size_t>(string_capacity + 1));
        vector<uint8_t> validity(NumericCast<size_t>(string_capacity));
        int64_t byte_capacity = COMPOSITE_STRING_INITIAL_BYTES;
        while (true) {
            vector<uint8_t> bytes(NumericCast<size_t>(byte_capacity));
            int64_t offsets_written = 0;
            int64_t bytes_written = 0;
            std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY>
                error {};
            if (export_fn(
                    program.state, component_index, current_index,
                    offsets.data(), NumericCast<int64_t>(offsets.size()),
                    bytes.data(), byte_capacity, validity.data(),
                    NumericCast<int64_t>(validity.size()), &offsets_written,
                    &bytes_written, error.data(), error.size()) != 0) {
                const string detail = error[0]
                                          ? string(error.data())
                                          : "unknown representative payload VARCHAR export failure";
                throw ExecutorException(
                    "TQEX representative payload VARCHAR export failed: " +
                    detail);
            }
            if (offsets_written < 1 ||
                offsets_written > NumericCast<int64_t>(offsets.size()) ||
                bytes_written < 0 || bytes_written > byte_capacity ||
                offsets[0] != 0 ||
                offsets[NumericCast<size_t>(offsets_written - 1)] !=
                    bytes_written) {
                throw ExecutorException(
                    "TQEX representative payload VARCHAR export returned an invalid packed span");
            }
            for (int64_t offset_index = 1;
                 offset_index < offsets_written; ++offset_index) {
                if (offsets[NumericCast<size_t>(offset_index)] <
                        offsets[NumericCast<size_t>(offset_index - 1)] ||
                    offsets[NumericCast<size_t>(offset_index)] >
                        bytes_written) {
                    throw ExecutorException(
                        "TQEX representative payload VARCHAR export returned invalid offsets");
                }
            }
            const auto strings_written = offsets_written - 1;
            if (strings_written == 0) {
                if (byte_capacity >= COMPOSITE_STRING_MAX_BYTES) {
                    throw ExecutorException(
                        "TQEX representative payload VARCHAR export has one value exceeding 64 MiB");
                }
                byte_capacity = std::min<int64_t>(
                    byte_capacity * 2, COMPOSITE_STRING_MAX_BYTES);
                continue;
            }
            const auto byte_base = NumericCast<int64_t>(result.bytes.size());
            if (bytes_written > COMPOSITE_STRING_MAX_BYTES - byte_base) {
                throw ExecutorException(
                    "TQEX representative payload VARCHAR export exceeds 64 MiB");
            }
            result.bytes.insert(
                result.bytes.end(), bytes.begin(),
                bytes.begin() + NumericCast<size_t>(bytes_written));
            for (int64_t string_index = 0;
                 string_index < strings_written; ++string_index) {
                const auto is_valid =
                    validity[NumericCast<size_t>(string_index)] != 0;
                const auto begin =
                    offsets[NumericCast<size_t>(string_index)];
                const auto end =
                    offsets[NumericCast<size_t>(string_index + 1)];
                if (!is_valid && begin != end) {
                    throw ExecutorException(
                        "TQEX representative payload NULL VARCHAR was not canonicalized");
                }
                result.validity.push_back(is_valid ? 1 : 0);
            }
            for (int64_t offset_index = 1;
                 offset_index < offsets_written; ++offset_index) {
                const auto offset =
                    offsets[NumericCast<size_t>(offset_index)];
                if (offset > std::numeric_limits<int64_t>::max() - byte_base) {
                    throw ExecutorException(
                        "TQEX representative payload VARCHAR offset overflow");
                }
                result.offsets.push_back(byte_base + offset);
            }
            current_index += strings_written;
            break;
        }
    }
    if (result.offsets.size() != NumericCast<size_t>(group_count + 1) ||
        result.validity.size() != NumericCast<size_t>(group_count) ||
        result.offsets.back() != NumericCast<int64_t>(result.bytes.size())) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export was incomplete");
    }
    return result;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportSelectedRepresentativePayloadComponent(
    const NativeRepresentativePayloadProgram &program,
    int32_t component_index,
    const vector<int64_t> &selected_dense_ids) const {
    NativeSelectedVarcharByteBudget varchar_budget;
    return ExportSelectedRepresentativePayloadComponent(
        program, component_index, selected_dense_ids, varchar_budget);
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportSelectedRepresentativePayloadComponent(
    const NativeRepresentativePayloadProgram &program,
    int32_t component_index, const vector<int64_t> &selected_dense_ids,
    NativeSelectedVarcharByteBudget &varchar_budget) const {
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX selected representative payload component is out of range");
    }
    if (selected_dense_ids.size() >
        NumericCast<size_t>(COMPOSITE_SELECTED_EXPORT_LIMIT)) {
        throw ExecutorException(
            "TQEX selected representative payload window exceeds 4096 groups");
    }
    const auto active_group_count =
        RepresentativePayloadActiveGroupCount(program);
    vector<pair<int64_t, size_t>> requests;
    requests.reserve(selected_dense_ids.size());
    for (size_t output_index = 0;
         output_index < selected_dense_ids.size(); ++output_index) {
        const auto dense_id = selected_dense_ids[output_index];
        if (dense_id < 0 || dense_id >= active_group_count) {
            throw ExecutorException(
                "TQEX selected representative payload dense id is out of range");
        }
        requests.emplace_back(dense_id, output_index);
    }
    std::sort(requests.begin(), requests.end());
    for (size_t index = 1; index < requests.size(); ++index) {
        if (requests[index - 1].first == requests[index].first) {
            throw ExecutorException(
                "TQEX selected representative payload has a duplicate dense id");
        }
    }

    NativeDenseCompositeComponent result;
    result.scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    result.dense_ids = selected_dense_ids;
    result.validity.resize(selected_dense_ids.size());
    const auto is_string =
        result.scalar_type == TQEX_REPRESENTATIVE_SCALAR_STRING;
    vector<vector<uint8_t>> selected_bytes;
    int64_t selected_string_byte_count = 0;
    if (is_string) {
        selected_bytes.resize(selected_dense_ids.size());
    } else {
        result.offsets.clear();
        result.values.resize(selected_dense_ids.size());
    }
    if (requests.empty()) {
        return result;
    }

    size_t request_index = 0;
    while (request_index < requests.size()) {
        const auto range_begin = request_index++;
        while (request_index < requests.size() &&
               requests[request_index].first ==
                   requests[request_index - 1].first + 1) {
            ++request_index;
        }
        const auto range_start = requests[range_begin].first;
        const auto range_count = request_index - range_begin;
        auto exported =
            is_string
                ? ExportDenseRepresentativePayloadStringComponent(
                      program, component_index, range_start,
                      NumericCast<int64_t>(range_count))
                : ExportDenseRepresentativePayloadComponent(
                      program, component_index, range_start,
                      NumericCast<int64_t>(range_count));
        if (exported.validity.size() != range_count ||
            exported.dense_ids.size() != range_count ||
            (!is_string && exported.values.size() != range_count) ||
            (is_string &&
             (exported.offsets.size() != range_count + 1 ||
              exported.offsets.back() !=
                  NumericCast<int64_t>(exported.bytes.size())))) {
            throw ExecutorException(
                "TQEX selected representative payload range export was incomplete");
        }
        if (is_string) {
            const auto range_bytes =
                NumericCast<int64_t>(exported.bytes.size());
            if (range_bytes >
                COMPOSITE_STRING_MAX_BYTES - selected_string_byte_count) {
                throw ExecutorException(
                    "TQEX selected representative payload VARCHAR window exceeds 64 MiB");
            }
            varchar_budget.PreflightAndReserve(
                range_bytes, "representative payload VARCHAR component " +
                                 std::to_string(component_index));
            selected_string_byte_count += range_bytes;
        }
        for (size_t index = range_begin; index < request_index; ++index) {
            const auto key_index = NumericCast<size_t>(
                requests[index].first - range_start);
            const auto output_index = requests[index].second;
            result.validity[output_index] = exported.validity[key_index];
            if (is_string) {
                const auto begin =
                    NumericCast<size_t>(exported.offsets[key_index]);
                const auto end =
                    NumericCast<size_t>(exported.offsets[key_index + 1]);
                selected_bytes[output_index].assign(
                    exported.bytes.begin() + begin,
                    exported.bytes.begin() + end);
            } else {
                result.values[output_index] = exported.values[key_index];
            }
        }
    }
    if (is_string) {
        result.offsets.clear();
        result.offsets.reserve(selected_dense_ids.size() + 1);
        result.offsets.push_back(0);
        result.bytes.reserve(NumericCast<size_t>(selected_string_byte_count));
        for (auto &bytes : selected_bytes) {
            result.bytes.insert(result.bytes.end(), bytes.begin(), bytes.end());
            result.offsets.push_back(
                NumericCast<int64_t>(result.bytes.size()));
        }
    }
    return result;
}

vector<NativeDenseCompositeComponent>
NativeAggregateBackend::ExportSelectedRepresentativePayloadComponents(
    const NativeRepresentativePayloadProgram &program,
    const vector<int64_t> &selected_dense_ids,
    NativeSelectedVarcharByteBudget &varchar_budget,
    int64_t max_call_live_payload_bytes) const {
    auto export_fn = RequireFeature(
        syms->representative_payload_export_selected,
        "representative selected payload", "export");
    auto view_fn = RequireFeature(
        syms->representative_payload_selected_export_component_view,
        "representative selected payload", "component view");
    auto destroy_fn = RequireFeature(
        syms->representative_payload_selected_export_destroy,
        "representative selected payload", "destruction");
    if (selected_dense_ids.size() >
            TQEX_REPRESENTATIVE_PAYLOAD_SELECTED_EXPORT_MAX_ROWS ||
        max_call_live_payload_bytes <= 0) {
        throw ExecutorException(
            "TQEX selected representative payload export contract is invalid");
    }

    tqex_representative_payload_selected_export *raw_result = nullptr;
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (export_fn(
            program.state,
            selected_dense_ids.empty() ? nullptr : selected_dense_ids.data(),
            NumericCast<int64_t>(selected_dense_ids.size()),
            varchar_budget.RemainingBytes(), max_call_live_payload_bytes,
            &raw_result, error.data(), error.size()) != 0 ||
        !raw_result) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative selected export failure";
        if (raw_result) {
            destroy_fn(raw_result);
        }
        throw ExecutorException(
            "TQEX selected representative payload export failed: " + detail);
    }
    std::unique_ptr<tqex_representative_payload_selected_export,
                    CAbiBridgeSymbols::RepresentativePayloadSelectedExportDestroyFunction>
        result_guard(raw_result, destroy_fn);

    vector<NativeDenseCompositeComponent> result;
    result.reserve(program.scalar_types.size());
    for (idx_t component = 0; component < program.scalar_types.size();
         ++component) {
        tqex_representative_payload_selected_component_view view {};
        error.fill(0);
        if (view_fn(raw_result, NumericCast<int32_t>(component), &view,
                    error.data(), error.size()) != 0) {
            const string detail = error[0]
                                      ? string(error.data())
                                      : "unknown representative selected component view failure";
            throw ExecutorException(
                "TQEX selected representative payload view failed: " + detail);
        }
        if (view.scalar_type != program.scalar_types[component] ||
            view.row_count !=
                NumericCast<int64_t>(selected_dense_ids.size()) ||
            view.row_count < 0 || view.byte_count < 0 ||
            (view.row_count > 0 && !view.validity)) {
            throw ExecutorException(
                "TQEX selected representative payload view metadata is inconsistent");
        }
        NativeDenseCompositeComponent output;
        output.scalar_type = view.scalar_type;
        output.dense_ids = selected_dense_ids;
        if (view.row_count > 0) {
            output.validity.assign(view.validity,
                                   view.validity + view.row_count);
        }
        if (view.scalar_type == TQEX_REPRESENTATIVE_SCALAR_STRING) {
            if (!view.offsets || (view.byte_count > 0 && !view.bytes)) {
                throw ExecutorException(
                    "TQEX selected representative VARCHAR view is incomplete");
            }
            output.offsets.assign(view.offsets,
                                  view.offsets + view.row_count + 1);
            if (view.byte_count > 0) {
                output.bytes.assign(view.bytes, view.bytes + view.byte_count);
            }
            if (output.offsets.empty() || output.offsets.front() != 0 ||
                output.offsets.back() != view.byte_count) {
                throw ExecutorException(
                    "TQEX selected representative VARCHAR offsets are inconsistent");
            }
            varchar_budget.PreflightAndReserve(
                view.byte_count,
                "representative selected payload component " +
                    std::to_string(component));
        } else {
            if (view.row_count > 0 && !view.values) {
                throw ExecutorException(
                    "TQEX selected representative numeric view is incomplete");
            }
            if (view.row_count > 0) {
                output.values.assign(view.values,
                                     view.values + view.row_count);
            }
            output.offsets.clear();
        }
        result.push_back(std::move(output));
    }
    return result;
}

} // namespace tqex
} // namespace duckdb
