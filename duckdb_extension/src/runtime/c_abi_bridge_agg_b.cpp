// SPDX-License-Identifier: Apache-2.0
// C ABI bridge for single-key group keys, grouped aggregates, grouped Top-N pipelines, and grouped string MIN.
#include "c_abi_bridge_internal.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <string>

namespace duckdb {
namespace tqex {

shared_ptr<NativeGroupKeyUniqueCountProgram>
NativeAggregateBackend::CreateGroupKeyUniqueCount(
    const tqex_batch_state *batch, int32_t key_slot) const {
    auto create_fn = RequireFeature(
        syms->group_key_unique_count_create_batch, "group key unique-count",
        "creation");
    auto destroy_fn = RequireFeature(
        syms->group_key_unique_count_destroy, "group key unique-count",
        "destruction");
    tqex_group_key_unique_count_result *result = nullptr;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(batch, key_slot, &result, error.data(), error.size()) != 0 ||
        !result) {
        if (result) {
            destroy_fn(result);
        }
        const string detail =
            error[0] ? string(error.data())
                     : "unknown group key unique-count creation failure";
        throw ExecutorException(
            "TQEX native group key unique-count creation failed: " + detail);
    }
    return shared_ptr<NativeGroupKeyUniqueCountProgram>(
        new NativeGroupKeyUniqueCountProgram(destroy_fn, result));
}

shared_ptr<NativeGroupKeyUniqueCountProgram>
NativeAggregateBackend::CreateGroupKeyUniqueCountProvenZeroBasedDomain(
    const tqex_batch_state *batch, int32_t key_slot,
    int64_t maximum_value) const {
    auto create_fn = RequireFeature(
        syms->group_key_unique_count_create_batch_proven_zero_based_domain,
        "group key unique-count proven zero-based domain", "creation");
    auto destroy_fn = RequireFeature(
        syms->group_key_unique_count_destroy,
        "group key unique-count proven zero-based domain", "destruction");
    tqex_group_key_unique_count_result *result = nullptr;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(batch, key_slot, maximum_value, &result, error.data(),
                  error.size()) != 0 ||
        !result) {
        if (result) {
            destroy_fn(result);
        }
        const string detail =
            error[0]
                ? string(error.data())
                : "unknown group key unique-count proven zero-based domain creation failure";
        throw ExecutorException(
            "TQEX native group key unique-count proven zero-based domain creation failed: " +
            detail);
    }
    return shared_ptr<NativeGroupKeyUniqueCountProgram>(
        new NativeGroupKeyUniqueCountProgram(destroy_fn, result));
}

int64_t NativeAggregateBackend::GroupKeyUniqueCountValidGroupCount(
    const NativeGroupKeyUniqueCountProgram &program) const {
    auto count_fn = RequireFeature(
        syms->group_key_unique_count_valid_group_count, "group key unique-count",
        "valid group count");
    const auto group_count = count_fn(program.result);
    if (group_count < 0) {
        throw ExecutorException(
            "TQEX native group key unique-count returned an invalid valid group count");
    }
    return group_count;
}

bool NativeAggregateBackend::GroupKeyUniqueCountHasNull(
    const NativeGroupKeyUniqueCountProgram &program) const {
    auto has_null_fn = RequireFeature(
        syms->group_key_unique_count_has_null, "group key unique-count",
        "NULL group presence");
    const auto has_null = has_null_fn(program.result);
    if (has_null != 0 && has_null != 1) {
        throw ExecutorException(
            "TQEX native group key unique-count returned invalid NULL group metadata");
    }
    return has_null != 0;
}

int64_t NativeAggregateBackend::GroupKeyUniqueCountNullCount(
    const NativeGroupKeyUniqueCountProgram &program) const {
    auto null_count_fn = RequireFeature(
        syms->group_key_unique_count_null_count, "group key unique-count",
        "NULL group count");
    const auto null_count = null_count_fn(program.result);
    if (null_count < 0) {
        throw ExecutorException(
            "TQEX native group key unique-count returned an invalid NULL count");
    }
    return null_count;
}

NativeGroupKeyUniqueCountView
NativeAggregateBackend::ExportGroupKeyUniqueCount(
    const NativeGroupKeyUniqueCountProgram &program, int64_t start_index,
    int64_t output_capacity) const {
    auto export_fn = RequireFeature(
        syms->group_key_unique_count_export, "group key unique-count", "export");
    if (start_index < 0) {
        throw ExecutorException(
            "TQEX native group key unique-count export failed: start_index must be non-negative");
    }
    if (output_capacity < 0) {
        throw ExecutorException(
            "TQEX native group key unique-count export failed: output_capacity must be non-negative");
    }
    const auto group_count = GroupKeyUniqueCountValidGroupCount(program);
    if (start_index > group_count) {
        throw ExecutorException(
            "TQEX native group key unique-count export failed: start_index is past the valid-key range");
    }
    const auto expected_count =
        std::min<int64_t>(group_count - start_index, output_capacity);
    NativeGroupKeyUniqueCountView view;
    view.keys.resize(NumericCast<size_t>(expected_count));
    view.counts.resize(NumericCast<size_t>(expected_count));
    view.key_validity.assign(NumericCast<size_t>(expected_count), 1);
    int64_t rows_written = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.result, start_index,
                  view.keys.empty() ? nullptr : view.keys.data(),
                  view.counts.empty() ? nullptr : view.counts.data(),
                  expected_count, &rows_written, error.data(), error.size()) !=
        0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown group key unique-count export failure";
        throw ExecutorException(
            "TQEX native group key unique-count export failed: " + detail);
    }
    if (rows_written != expected_count) {
        throw ExecutorException(
            "TQEX native group key unique-count export failed: backend returned an incomplete result");
    }
    return view;
}

NativeGroupKeyUniqueCountView
NativeAggregateBackend::ExportOrderedGroupKeyUniqueCount(
    const NativeGroupKeyUniqueCountProgram &program, bool descending,
    bool nulls_first, int64_t limit, int64_t offset) const {
    if (offset < 0) {
        throw ExecutorException(
            "TQEX native ordered group key unique-count export failed: offset must be non-negative");
    }
    tqex_group_key_unique_count_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;

    if (limit >= 0) {
        auto export_window_fn = RequireFeature(
            syms->group_key_unique_count_export_ordered_window,
            "group key unique-count", "bounded ordered export");
        NativeGroupKeyUniqueCountView view;
        view.keys.resize(NumericCast<size_t>(limit));
        view.counts.resize(NumericCast<size_t>(limit));
        view.key_validity.resize(NumericCast<size_t>(limit));
        int64_t rows_written = -1;
        std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
        if (export_window_fn(
                program.result, &spec, limit, offset,
                view.keys.empty() ? nullptr : view.keys.data(),
                view.key_validity.empty() ? nullptr
                                          : view.key_validity.data(),
                view.counts.empty() ? nullptr : view.counts.data(), limit,
                &rows_written, error.data(), error.size()) != 0) {
            const string detail =
                error[0]
                    ? string(error.data())
                    : "unknown bounded ordered group key unique-count export failure";
            throw ExecutorException(
                "TQEX native bounded ordered group key unique-count export failed: " +
                detail);
        }
        if (rows_written < 0 || rows_written > limit) {
            throw ExecutorException(
                "TQEX native bounded ordered group key unique-count export failed: backend returned an invalid row count");
        }
        view.keys.resize(NumericCast<size_t>(rows_written));
        view.counts.resize(NumericCast<size_t>(rows_written));
        view.key_validity.resize(NumericCast<size_t>(rows_written));
        return view;
    }

    auto export_fn = RequireFeature(
        syms->group_key_unique_count_export_ordered, "group key unique-count",
        "ordered export");
    const auto valid_group_count =
        GroupKeyUniqueCountValidGroupCount(program);
    const auto total_group_count =
        valid_group_count + (GroupKeyUniqueCountHasNull(program) ? 1 : 0);
    NativeGroupKeyUniqueCountView view;
    view.keys.resize(NumericCast<size_t>(total_group_count));
    view.counts.resize(NumericCast<size_t>(total_group_count));
    view.key_validity.resize(NumericCast<size_t>(total_group_count));
    int64_t rows_written = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.result, &spec,
                  view.keys.empty() ? nullptr : view.keys.data(),
                  view.key_validity.empty() ? nullptr : view.key_validity.data(),
                  view.counts.empty() ? nullptr : view.counts.data(),
                  total_group_count, &rows_written, error.data(), error.size()) !=
        0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown ordered group key unique-count export failure";
        throw ExecutorException(
            "TQEX native ordered group key unique-count export failed: " +
            detail);
    }
    if (rows_written != total_group_count) {
        throw ExecutorException(
            "TQEX native ordered group key unique-count export failed: backend returned an incomplete result");
    }
    if (offset > 0) {
        const auto selected_offset = std::min<int64_t>(offset, rows_written);
        view.keys.erase(view.keys.begin(),
                        view.keys.begin() + selected_offset);
        view.counts.erase(view.counts.begin(),
                          view.counts.begin() + selected_offset);
        view.key_validity.erase(
            view.key_validity.begin(),
            view.key_validity.begin() + selected_offset);
    }
    return view;
}

shared_ptr<NativeGroupKeyProgram> NativeAggregateBackend::CreateGroupKey(int32_t scalar_type) const {
    auto group_key_create_fn = RequireFeature(syms->group_key_create, "group key", "creation");
    auto group_key_destroy_fn = RequireFeature(syms->group_key_destroy, "group key", "destruction");
    tqex_group_key_state *state = nullptr;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (group_key_create_fn(scalar_type, device_index, &state, error.data(), error.size()) != 0 ||
        !state) {
        const string detail = error[0] ? string(error.data()) : "unknown group key creation failure";
        throw ExecutorException("TQEX native group key creation failed: " + detail);
    }
    return shared_ptr<NativeGroupKeyProgram>(new NativeGroupKeyProgram(group_key_destroy_fn, state));
}

shared_ptr<NativeGroupKeyProgram>
NativeAggregateBackend::CreateGroupKeyBounded(
    int32_t scalar_type, int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes) const {
    auto create_fn = RequireFeature(
        syms->group_key_create_bounded, "bounded group key", "creation");
    auto destroy_fn = RequireFeature(
        syms->group_key_destroy, "bounded group key", "destruction");
    tqex_group_key_state *state = nullptr;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(scalar_type, device_index, max_groups, max_string_bytes,
                  max_live_payload_bytes, &state, error.data(),
                  error.size()) != 0 ||
        !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded group key creation failure";
        throw ExecutorException(
            "TQEX bounded group key creation failed: " + detail);
    }
    return shared_ptr<NativeGroupKeyProgram>(
        new NativeGroupKeyProgram(destroy_fn, state));
}

int32_t NativeAggregateBackend::EncodeGroupKeyBatch(const NativeGroupKeyProgram &program,
                                                    tqex_batch_state *batch,
                                                    int32_t key_slot) const {
    auto group_key_encode_batch_fn =
        RequireFeature(syms->group_key_encode_batch, "group key", "encoding");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (group_key_encode_batch_fn(program.state, batch, key_slot, &output_slot, error.data(),
                                  error.size()) != 0 || output_slot < 0) {
        const string detail = error[0] ? string(error.data()) : "unknown group key encoding failure";
        throw ExecutorException("TQEX native group key encoding failed: " + detail);
    }
    return output_slot;
}

int32_t NativeAggregateBackend::LookupGroupKeyBatch(
    const NativeGroupKeyProgram &program, tqex_batch_state *batch,
    int32_t key_slot) const {
    auto lookup_fn = RequireFeature(syms->group_key_lookup_batch, "group key",
                                    "resident lookup");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (lookup_fn(program.state, batch, key_slot, &output_slot, error.data(),
                  error.size()) != 0 || output_slot < 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown group key lookup failure";
        throw ExecutorException(
            "TQEX native group key lookup failed: " + detail);
    }
    return output_slot;
}

int64_t NativeAggregateBackend::ActiveGroupCount(const NativeGroupKeyProgram &program) const {
    auto group_key_active_group_count_fn = RequireFeature(syms->group_key_active_group_count, "group key",
                                                          "active group count");
    return group_key_active_group_count_fn(program.state);
}

int64_t NativeAggregateBackend::NullGroupId(const NativeGroupKeyProgram &program) const {
    auto group_key_null_group_id_fn =
        RequireFeature(syms->group_key_null_group_id, "group key", "null group id");
    return group_key_null_group_id_fn(program.state);
}

int64_t NativeAggregateBackend::GroupKeyCurrentPayloadBytes(
    const NativeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        syms->group_key_current_payload_bytes, "bounded group key",
        "current logical payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded group key returned invalid current payload bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::GroupKeyPeakPayloadBytes(
    const NativeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        syms->group_key_peak_payload_bytes, "bounded group key",
        "peak logical payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded group key returned invalid peak payload bytes");
    }
    return count;
}

vector<int64_t> NativeAggregateBackend::SelectGroupKeyTopN(
    const NativeGroupKeyProgram &program, bool descending, bool nulls_first,
    int64_t limit, int64_t offset) const {
    auto active_count_fn = RequireFeature(syms->group_key_active_group_count, "group key",
                                          "Top-N group selection");
    auto select_fn = RequireFeature(syms->group_key_select_topn, "group key",
                                    "Top-N group selection");
    if (limit < 0 || offset < 0) {
        throw ExecutorException(
            "TQEX group key Top-N selection failed: limit and offset must be non-negative");
    }
    if (limit > std::numeric_limits<int64_t>::max() - offset) {
        throw ExecutorException(
            "TQEX group key Top-N selection failed: limit plus offset exceeds the C API range");
    }
    const auto active_group_count = active_count_fn(program.state);
    if (active_group_count < 0 || offset > active_group_count) {
        throw ExecutorException(
            "TQEX group key Top-N selection failed: offset is past the active group range");
    }
    const auto expected_count =
        std::min<int64_t>(limit, active_group_count - offset);
    vector<int64_t> group_ids(NumericCast<size_t>(expected_count));
    if (expected_count == 0) {
        return group_ids;
    }

    tqex_group_key_topn_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.limit = limit;
    spec.offset = offset;
    int64_t written = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (select_fn(program.state, &spec, group_ids.data(), expected_count, &written,
                  error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown group key Top-N selection failure";
        throw ExecutorException("TQEX group key Top-N selection failed: " + detail);
    }
    if (written != expected_count) {
        throw ExecutorException(
            "TQEX group key Top-N selection failed: backend returned an incomplete selection");
    }
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= active_group_count) {
            throw ExecutorException(
                "TQEX group key Top-N selection failed: backend returned an out-of-range dense id");
        }
    }
    return group_ids;
}

vector<int64_t> NativeAggregateBackend::ExportDenseKeys(const NativeGroupKeyProgram &program,
                                                        int64_t start_index,
                                                        int64_t keys_out_capacity) const {
    auto group_key_active_group_count_fn = RequireFeature(syms->group_key_active_group_count, "group key",
                                                          "dense key export");
    auto group_key_export_dense_keys_fn = RequireFeature(syms->group_key_export_dense_keys, "group key",
                                                         "dense key export");
    if (start_index < 0) {
        throw ExecutorException(
            "TQEX native group key export failed: start_index must be non-negative");
    }
    if (keys_out_capacity < 0) {
        throw ExecutorException(
            "TQEX native group key export failed: keys_out_capacity must be non-negative");
    }
    const auto group_count = group_key_active_group_count_fn(program.state);
    if (start_index > group_count) {
        throw ExecutorException(
            "TQEX native group key export failed: start_index is past the dense key range");
    }
    const auto write_count = std::min<int64_t>(group_count - start_index, keys_out_capacity);
    vector<int64_t> keys(NumericCast<size_t>(write_count));
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    int64_t keys_written = 0;
    if (group_key_export_dense_keys_fn(program.state, start_index,
                                       keys.empty() ? nullptr : keys.data(), write_count,
                                       &keys_written, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown group key export failure";
        throw ExecutorException("TQEX native group key export failed: " + detail);
    }
    keys.resize(NumericCast<size_t>(keys_written));
    return keys;
}

NativeDenseStringKeys NativeAggregateBackend::ExportDenseStringKeys(
    const NativeGroupKeyProgram &program, int64_t start_index, int64_t key_count) const {
    auto group_key_active_group_count_fn = RequireFeature(
        syms->group_key_active_group_count, "group key", "dense string export");
    auto group_key_null_group_id_fn = RequireFeature(
        syms->group_key_null_group_id, "group key", "dense string export");
    auto group_key_export_dense_strings_fn = RequireFeature(
        syms->group_key_export_dense_strings, "group key", "dense string export");
    if (start_index < 0) {
        throw ExecutorException(
            "TQEX native group key string export failed: start_index must be non-negative");
    }
    if (key_count < 0) {
        throw ExecutorException(
            "TQEX native group key string export failed: key_count must be non-negative");
    }

    const auto group_count = group_key_active_group_count_fn(program.state);
    if (start_index > group_count) {
        throw ExecutorException(
            "TQEX native group key string export failed: start_index is past the dense key range");
    }
    if (key_count > group_count - start_index) {
        throw ExecutorException(
            "TQEX native group key string export failed: requested keys exceed the dense key range");
    }

    NativeDenseStringKeys result;
    result.null_group_id = group_key_null_group_id_fn(program.state);
    if (key_count == 0) {
        return result;
    }
    if (NumericCast<uint64_t>(key_count) >= NumericCast<uint64_t>(result.offsets.max_size())) {
        throw ExecutorException(
            "TQEX native group key string export failed: requested key count exceeds host capacity");
    }
    result.offsets.reserve(NumericCast<size_t>(key_count + 1));

    constexpr int64_t OFFSET_CHUNK_STRING_COUNT = 1024;
    constexpr int64_t INITIAL_BYTE_CHUNK_CAPACITY = 64 * 1024;
    constexpr int64_t MAX_BYTE_CHUNK_CAPACITY = 64 * 1024 * 1024;
    int64_t current_index = start_index;
    const auto end_index = start_index + key_count;

    while (current_index < end_index) {
        const auto string_capacity =
            std::min<int64_t>(end_index - current_index, OFFSET_CHUNK_STRING_COUNT);
        vector<int64_t> offsets(NumericCast<size_t>(string_capacity + 1));
        int64_t byte_capacity = INITIAL_BYTE_CHUNK_CAPACITY;

        while (true) {
            vector<uint8_t> bytes(NumericCast<size_t>(byte_capacity));
            int64_t offsets_written = 0;
            int64_t bytes_written = 0;
            int64_t null_group_id = -1;
            std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
            if (group_key_export_dense_strings_fn(
                    program.state, current_index, offsets.data(),
                    NumericCast<int64_t>(offsets.size()), bytes.data(), byte_capacity,
                    &offsets_written, &bytes_written, &null_group_id, error.data(),
                    error.size()) != 0) {
                const string detail = error[0] ? string(error.data())
                                               : "unknown group key string export failure";
                throw ExecutorException("TQEX native group key string export failed: " + detail);
            }
            if (null_group_id != result.null_group_id) {
                throw ExecutorException(
                    "TQEX native group key string export failed: inconsistent null group id");
            }
            if (offsets_written < 1 ||
                offsets_written > NumericCast<int64_t>(offsets.size())) {
                throw ExecutorException(
                    "TQEX native group key string export failed: invalid offset count");
            }
            if (bytes_written < 0 || bytes_written > byte_capacity) {
                throw ExecutorException(
                    "TQEX native group key string export failed: invalid byte count");
            }
            if (offsets[0] != 0 || offsets[NumericCast<size_t>(offsets_written - 1)] !=
                                           bytes_written) {
                throw ExecutorException(
                    "TQEX native group key string export failed: offsets do not span bytes");
            }
            for (int64_t offset_index = 1; offset_index < offsets_written; ++offset_index) {
                if (offsets[NumericCast<size_t>(offset_index)] <
                        offsets[NumericCast<size_t>(offset_index - 1)] ||
                    offsets[NumericCast<size_t>(offset_index)] > bytes_written) {
                    throw ExecutorException(
                        "TQEX native group key string export failed: invalid string offsets");
                }
            }

            const auto strings_written = offsets_written - 1;
            if (strings_written > string_capacity) {
                throw ExecutorException(
                    "TQEX native group key string export failed: string count exceeds capacity");
            }
            if (strings_written == 0) {
                if (byte_capacity >= MAX_BYTE_CHUNK_CAPACITY) {
                    throw ExecutorException(
                        "TQEX native group key string export failed: one string exceeds the "
                        "64 MiB export chunk limit");
                }
                byte_capacity = std::min<int64_t>(byte_capacity * 2,
                                                  MAX_BYTE_CHUNK_CAPACITY);
                continue;
            }

            const auto byte_base = NumericCast<int64_t>(result.bytes.size());
            if (bytes_written >
                COMPOSITE_STRING_MAX_BYTES - byte_base) {
                throw ExecutorException(
                    "TQEX native group key string export failed: selected range exceeds the 64 MiB export limit");
            }
            if (bytes_written > NumericCast<int64_t>(result.bytes.max_size() - result.bytes.size())) {
                throw ExecutorException(
                    "TQEX native group key string export failed: packed bytes exceed host capacity");
            }
            result.bytes.insert(result.bytes.end(), bytes.begin(),
                                bytes.begin() + NumericCast<size_t>(bytes_written));
            for (int64_t offset_index = 1; offset_index < offsets_written; ++offset_index) {
                if (offsets[NumericCast<size_t>(offset_index)] >
                    std::numeric_limits<int64_t>::max() - byte_base) {
                    throw ExecutorException(
                        "TQEX native group key string export failed: packed offset overflow");
                }
                result.offsets.push_back(
                    byte_base + offsets[NumericCast<size_t>(offset_index)]);
            }
            current_index += strings_written;
            break;
        }
    }
    if (result.offsets.size() != NumericCast<size_t>(key_count + 1) ||
        result.offsets.back() != NumericCast<int64_t>(result.bytes.size())) {
        throw ExecutorException(
            "TQEX native group key string export failed: packed result is incomplete");
    }
    return result;
}

shared_ptr<NativeGroupedAggregateProgram> NativeAggregateBackend::CreateGroupedAggregate(
    const vector<tqex_grouped_aggregate_spec> &specs, int64_t group_count,
    int32_t group_id_scalar_type) const {
    auto grouped_create_fn = RequireFeature(syms->grouped_create, "grouped aggregate", "creation");
    auto grouped_destroy_fn = RequireFeature(syms->grouped_destroy, "grouped aggregate", "destruction");
    auto active_fn = RequireFeature(syms->grouped_active_group_count, "grouped aggregate",
                                    "active group count");
    auto allocated_fn = RequireFeature(syms->grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(syms->grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    tqex_grouped_aggregate_state *state = nullptr;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (grouped_create_fn(specs.empty() ? nullptr : specs.data(),
                          NumericCast<int64_t>(specs.size()), group_count, group_id_scalar_type,
                          device_index, &state, error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data()) : "unknown grouped state creation failure";
        throw ExecutorException("TQEX native grouped aggregate state creation failed: " + detail);
    }
    const auto active = active_fn(state);
    const auto allocated = allocated_fn(state);
    const auto maximum = max_fn(state);
    if (active != group_count || allocated != group_count ||
        maximum != group_count) {
        grouped_destroy_fn(state);
        throw ExecutorException(
            "TQEX native grouped aggregate state creation failed: backend returned inconsistent legacy capacities");
    }
    return shared_ptr<NativeGroupedAggregateProgram>(
        new NativeGroupedAggregateProgram(grouped_destroy_fn, state,
                                          NumericCast<int64_t>(specs.size()),
                                          specs,
                                          maximum, active, allocated));
}

shared_ptr<NativeGroupedAggregateProgram>
NativeAggregateBackend::CreateGroupedBounded(
    const vector<tqex_grouped_aggregate_spec> &specs,
    int64_t initial_group_capacity, int64_t max_group_count,
    int32_t group_id_scalar_type) const {
    auto create_fn = RequireFeature(syms->grouped_create_bounded, "grouped aggregate",
                                    "bounded creation");
    auto destroy_fn = RequireFeature(syms->grouped_destroy, "grouped aggregate",
                                     "destruction");
    auto active_fn = RequireFeature(syms->grouped_active_group_count, "grouped aggregate",
                                    "active group count");
    auto allocated_fn = RequireFeature(syms->grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(syms->grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    if (initial_group_capacity < 0 || max_group_count < 0 ||
        initial_group_capacity > max_group_count) {
        throw ExecutorException(
            "TQEX bounded grouped creation failed: initial capacity and maximum are invalid");
    }

    tqex_grouped_aggregate_state *state = nullptr;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(specs.empty() ? nullptr : specs.data(),
                  NumericCast<int64_t>(specs.size()), initial_group_capacity,
                  max_group_count, group_id_scalar_type, device_index, &state,
                  error.data(), error.size()) != 0 || !state) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded grouped state creation failure";
        throw ExecutorException(
            "TQEX bounded grouped aggregate state creation failed: " + detail);
    }
    const auto active = active_fn(state);
    const auto allocated = allocated_fn(state);
    const auto maximum = max_fn(state);
    if (active != 0 || allocated != initial_group_capacity ||
        maximum != max_group_count) {
        destroy_fn(state);
        throw ExecutorException(
            "TQEX bounded grouped creation failed: backend returned inconsistent capacities");
    }
    return shared_ptr<NativeGroupedAggregateProgram>(
        new NativeGroupedAggregateProgram(
            destroy_fn, state, NumericCast<int64_t>(specs.size()), specs, maximum,
            active, allocated));
}

void NativeAggregateBackend::ReserveGroupedAggregate(
    NativeGroupedAggregateProgram &program, int64_t active_group_count) const {
    auto reserve_fn = RequireFeature(syms->grouped_reserve, "grouped aggregate",
                                     "active group reserve");
    auto active_fn = RequireFeature(syms->grouped_active_group_count, "grouped aggregate",
                                    "active group count");
    auto allocated_fn = RequireFeature(syms->grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(syms->grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    if (active_group_count < program.active_group_count ||
        active_group_count > program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped reserve failed: active group count is out of range");
    }
    const auto previous_allocated = program.allocated_group_capacity;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (reserve_fn(program.state, active_group_count, error.data(),
                   error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown grouped reserve failure";
        throw ExecutorException("TQEX grouped reserve failed: " + detail);
    }
    const auto actual_active = active_fn(program.state);
    const auto actual_allocated = allocated_fn(program.state);
    const auto actual_maximum = max_fn(program.state);
    if (actual_active != active_group_count ||
        actual_allocated < actual_active ||
        actual_allocated < previous_allocated ||
        actual_allocated > program.max_group_count ||
        actual_maximum != program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped reserve failed: backend returned inconsistent capacities");
    }
    program.active_group_count = actual_active;
    program.allocated_group_capacity = actual_allocated;
}

int64_t NativeAggregateBackend::AllocatedGroupedAggregateCapacity(
    const NativeGroupedAggregateProgram &program) const {
    if (program.allocated_group_capacity < 0 ||
        program.allocated_group_capacity > program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped aggregate cached capacity is invalid");
    }
    return program.allocated_group_capacity;
}

void NativeAggregateBackend::UpdateGroupedFromBatch(NativeGroupedAggregateProgram &program,
                                                    int32_t input_index,
                                                    const tqex_batch_state *batch,
                                                    int32_t group_id_slot,
                                                    int32_t data_slot) const {
    auto grouped_update_batch_fn =
        RequireFeature(syms->grouped_update_batch, "grouped aggregate", "resident update");
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (grouped_update_batch_fn(program.state, input_index, batch, group_id_slot, data_slot,
                                error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown grouped resident update failure";
        throw ExecutorException("TQEX native grouped aggregate update failed: " + detail);
    }
    auto active_fn = RequireFeature(syms->grouped_active_group_count, "grouped aggregate",
                                    "active group count");
    auto allocated_fn = RequireFeature(syms->grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(syms->grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    const auto actual_active = active_fn(program.state);
    const auto actual_allocated = allocated_fn(program.state);
    const auto actual_maximum = max_fn(program.state);
    if (actual_active < program.active_group_count ||
        actual_active > program.max_group_count ||
        actual_allocated < program.allocated_group_capacity ||
        actual_allocated < actual_active ||
        actual_allocated > program.max_group_count ||
        actual_maximum != program.max_group_count) {
        throw ExecutorException(
            "TQEX native grouped aggregate update failed: backend returned inconsistent capacities");
    }
    program.active_group_count = actual_active;
    program.allocated_group_capacity = actual_allocated;
}

void NativeAggregateBackend::UpdateGroupedManyFromBatch(
    NativeGroupedAggregateProgram &program, const tqex_batch_state *batch,
    int32_t group_id_slot,
    const vector<tqex_grouped_aggregate_batch_input> &inputs) const {
    if (inputs.empty()) {
        throw InternalException(
            "TQEX grouped multi-update requires at least one input");
    }
    auto update_many_fn = RequireFeature(
        syms->grouped_update_many_batch, "grouped aggregate", "resident multi-update");
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_many_fn(program.state, batch, group_id_slot, inputs.data(),
                       NumericCast<int64_t>(inputs.size()), error.data(),
                       error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped resident multi-update failure";
        throw ExecutorException(
            "TQEX native grouped aggregate multi-update failed: " + detail);
    }
    auto active_fn = RequireFeature(syms->grouped_active_group_count,
                                    "grouped aggregate", "active group count");
    auto allocated_fn = RequireFeature(syms->grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(syms->grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    const auto actual_active = active_fn(program.state);
    const auto actual_allocated = allocated_fn(program.state);
    const auto actual_maximum = max_fn(program.state);
    if (actual_active < program.active_group_count ||
        actual_active > program.max_group_count ||
        actual_allocated < program.allocated_group_capacity ||
        actual_allocated < actual_active ||
        actual_allocated > program.max_group_count ||
        actual_maximum != program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped multi-update returned inconsistent capacities");
    }
    program.active_group_count = actual_active;
    program.allocated_group_capacity = actual_allocated;
}

int32_t NativeAggregateBackend::GatherGroupedFromBatch(
    const NativeGroupedAggregateProgram &program, int32_t aggregate_index,
    tqex_batch_state *batch, int32_t group_id_slot) const {
    auto gather_fn = RequireFeature(syms->grouped_gather_batch,
                                    "grouped aggregate", "resident gather");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (gather_fn(program.state, aggregate_index, batch, group_id_slot,
                  &output_slot, error.data(), error.size()) != 0 ||
        output_slot < 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped resident gather failure";
        throw ExecutorException(
            "TQEX native grouped aggregate gather failed: " + detail);
    }
    return output_slot;
}

int32_t NativeAggregateBackend::GatherGroupedSumGreaterThanFromBatch(
    const NativeGroupedAggregateProgram &program, int32_t aggregate_index,
    uint64_t constant_lower, int64_t constant_upper, tqex_batch_state *batch,
    int32_t group_id_slot) const {
    auto gather_fn = RequireFeature(syms->grouped_gather_sum_greater_than_batch,
                                    "grouped aggregate",
                                    "resident SUM predicate gather");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (gather_fn(program.state, aggregate_index, constant_lower,
                  constant_upper, batch, group_id_slot, &output_slot,
                  error.data(), error.size()) != 0 ||
        output_slot < 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown grouped SUM predicate gather failure";
        throw ExecutorException(
            "TQEX native grouped aggregate SUM predicate gather failed: " +
            detail);
    }
    return output_slot;
}

int32_t NativeAggregateBackend::
GatherGroupedProbeScaledGreaterThanSumFromBatch(
    const NativeGroupedAggregateProgram &program, int32_t aggregate_index,
    uint64_t probe_multiplier, uint64_t sum_multiplier,
    tqex_batch_state *batch, int32_t group_id_slot,
    int32_t probe_slot) const {
    using GatherFn = int32_t (*)(
        const tqex_grouped_aggregate_state *, int32_t, uint64_t, uint64_t,
        tqex_batch_state *, int32_t, int32_t, int32_t *, char *, size_t);
    auto gather_fn = LoadSymbol<GatherFn>(
        handle,
        "tqex_grouped_aggregate_state_gather_probe_scaled_greater_than_sum_batch");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (gather_fn(program.state, aggregate_index, probe_multiplier,
                  sum_multiplier, batch, group_id_slot, probe_slot,
                  &output_slot, error.data(), error.size()) != 0 ||
        output_slot < 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown grouped scaled SUM comparison failure";
        throw ExecutorException(
            "TQEX native grouped scaled SUM comparison failed: " + detail);
    }
    return output_slot;
}

vector<tqex_grouped_aggregate_result> NativeAggregateBackend::FinalizeGrouped(
    const NativeGroupedAggregateProgram &program, idx_t result_count) const {
    auto grouped_finalize_fn = RequireFeature(syms->grouped_finalize, "grouped aggregate", "finalize");
    const auto signed_result_count = NumericCast<int64_t>(result_count);
    if (program.spec_count <= 0 ||
        signed_result_count % program.spec_count != 0 ||
        signed_result_count / program.spec_count > program.active_group_count) {
        throw ExecutorException(
            "TQEX native grouped aggregate finalize failed: result count exceeds logical active groups");
    }
    vector<tqex_grouped_aggregate_result> results(result_count);
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (grouped_finalize_fn(program.state, results.data(), NumericCast<int64_t>(result_count),
                            error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown grouped finalize failure";
        throw ExecutorException("TQEX native grouped aggregate finalize failed: " + detail);
    }
    for (auto &result : results) {
        if (result.status != 0) {
            const string detail = result.error[0] ? string(result.error)
                                                  : "unknown grouped aggregate result failure";
            throw ExecutorException("TQEX native grouped aggregate result failed: " + detail);
        }
    }
    return results;
}

vector<int64_t> NativeAggregateBackend::SelectGroupedTopN(
    const NativeGroupedAggregateProgram &program, int32_t aggregate_index,
    bool descending, bool nulls_first, int64_t active_group_count,
    int64_t limit, int64_t offset) const {
    auto select_fn = RequireFeature(syms->grouped_select_topn, "grouped aggregate",
                                    "Top-N group selection");
    if (aggregate_index < 0 || aggregate_index >= program.spec_count) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: aggregate index is out of range");
    }
    if (active_group_count < 0 ||
        active_group_count > program.active_group_count) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: active group count is out of range");
    }
    if (limit < 0 || offset < 0) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: limit and offset must be non-negative");
    }
    if (offset > active_group_count) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: offset is past the active group prefix");
    }
    if (limit > std::numeric_limits<int64_t>::max() - offset) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: limit plus offset exceeds the C API range");
    }

    const auto available_count = active_group_count - offset;
    const auto expected_count = std::min<int64_t>(limit, available_count);
    vector<int64_t> group_ids(NumericCast<size_t>(expected_count));
    if (expected_count == 0) {
        return group_ids;
    }

    tqex_grouped_topn_spec spec {};
    spec.aggregate_index = aggregate_index;
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.active_group_count = active_group_count;
    spec.limit = limit;
    spec.offset = offset;
    int64_t written = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (select_fn(program.state, &spec, group_ids.data(), expected_count,
                  &written, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown grouped Top-N selection failure";
        throw ExecutorException("TQEX grouped Top-N selection failed: " + detail);
    }
    if (written != expected_count) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: backend returned an incomplete selection");
    }
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= active_group_count) {
            throw ExecutorException(
                "TQEX grouped Top-N selection failed: backend returned an out-of-range group id");
        }
    }
    return group_ids;
}

int64_t NativeAggregateBackend::EstimateGroupedOrderedTopNWorkspace(
    const NativeGroupedAggregateProgram &program,
    const vector<tqex_grouped_order_key_spec> &keys,
    int64_t active_group_count, int64_t limit, int64_t offset) const {
    auto estimate_fn = RequireFeature(
        syms->grouped_estimate_ordered_topn_workspace, "grouped aggregate",
        "ordered Top-N workspace estimation");
    if (keys.empty() || active_group_count < 0 ||
        active_group_count > program.active_group_count || limit < 0 ||
        offset < 0 || offset > active_group_count ||
        limit > std::numeric_limits<int64_t>::max() - offset) {
        throw ExecutorException(
            "TQEX grouped ordered Top-N workspace contract is invalid");
    }
    for (const auto &key : keys) {
        if (key.aggregate_index < 0 ||
            key.aggregate_index >= program.spec_count) {
            throw ExecutorException(
                "TQEX grouped ordered Top-N aggregate index is out of range");
        }
    }
    int64_t required = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (estimate_fn(program.state, keys.data(),
                    NumericCast<int64_t>(keys.size()), active_group_count,
                    limit, offset, &required, error.data(), error.size()) != 0 ||
        required < 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown ordered Top-N workspace estimation failure";
        throw ExecutorException(
            "TQEX grouped ordered Top-N workspace estimation failed: " +
            detail);
    }
    return required;
}

vector<int64_t> NativeAggregateBackend::SelectGroupedOrderedTopN(
    const NativeGroupedAggregateProgram &program,
    const vector<tqex_grouped_order_key_spec> &keys,
    int64_t active_group_count, int64_t limit, int64_t offset,
    int64_t max_workspace_payload_bytes) const {
    auto select_fn = RequireFeature(syms->grouped_select_ordered_topn,
                                    "grouped aggregate",
                                    "ordered Top-N group selection");
    const auto required = EstimateGroupedOrderedTopNWorkspace(
        program, keys, active_group_count, limit, offset);
    if (max_workspace_payload_bytes < 0 ||
        required > max_workspace_payload_bytes) {
        throw ExecutorException(
            "TQEX grouped ordered Top-N workspace exceeds its physical budget");
    }
    const auto expected_count =
        std::min<int64_t>(limit, active_group_count - offset);
    vector<int64_t> group_ids(NumericCast<size_t>(expected_count));
    int64_t written = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (select_fn(program.state, keys.data(),
                  NumericCast<int64_t>(keys.size()), active_group_count,
                  limit, offset, max_workspace_payload_bytes,
                  group_ids.empty() ? nullptr : group_ids.data(),
                  expected_count, &written, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped ordered Top-N failure";
        throw ExecutorException(
            "TQEX grouped ordered Top-N selection failed: " + detail);
    }
    if (written != expected_count) {
        throw ExecutorException(
            "TQEX grouped ordered Top-N selection returned an incomplete window");
    }
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= active_group_count) {
            throw ExecutorException(
                "TQEX grouped ordered Top-N returned an out-of-range group id");
        }
    }
    return group_ids;
}

vector<int64_t> NativeAggregateBackend::SelectGroupedFilteredTopN(
    const NativeGroupedAggregateProgram &program,
    int32_t having_count_aggregate_index,
    int32_t order_avg_aggregate_index, bool descending, bool nulls_first,
    int64_t having_count_greater_than, int64_t active_group_count,
    int64_t limit, int64_t offset) const {
    constexpr int64_t kFilteredTopNMaxOutputRows = 4096;
    auto select_fn = RequireFeature(syms->grouped_select_filtered_topn,
                                    "grouped aggregate",
                                    "filtered Top-N group selection");
    if (having_count_aggregate_index < 0 ||
        having_count_aggregate_index >= program.spec_count ||
        order_avg_aggregate_index < 0 ||
        order_avg_aggregate_index >= program.spec_count) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: aggregate index is out of range");
    }
    const auto &having_spec =
        program.specs[NumericCast<size_t>(having_count_aggregate_index)];
    const auto &order_spec =
        program.specs[NumericCast<size_t>(order_avg_aggregate_index)];
    if (having_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        order_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
        order_spec.scalar_type != TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: expected COUNT_STAR HAVING and AVG(INT64) ordering");
    }
    if (active_group_count < 0 ||
        active_group_count > program.active_group_count) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: active group count is out of range");
    }
    if (limit < 0 || limit > kFilteredTopNMaxOutputRows || offset < 0) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: limit/offset exceeds the bounded output contract");
    }
    if (limit > std::numeric_limits<int64_t>::max() - offset) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: limit plus offset exceeds the C API range");
    }

    const auto expected_capacity = std::min(limit, active_group_count);
    vector<int64_t> group_ids(NumericCast<size_t>(expected_capacity));
    tqex_grouped_filtered_topn_spec spec {};
    spec.having_count_aggregate_index = having_count_aggregate_index;
    spec.order_avg_aggregate_index = order_avg_aggregate_index;
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.having_count_greater_than = having_count_greater_than;
    spec.active_group_count = active_group_count;
    spec.limit = limit;
    spec.offset = offset;
    int64_t written = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (select_fn(program.state, &spec,
                  group_ids.empty() ? nullptr : group_ids.data(),
                  expected_capacity, &written, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped filtered Top-N failure";
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: " + detail);
    }
    if (written < 0 || written > expected_capacity ||
        (offset >= active_group_count && written != 0)) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: backend returned an invalid result count");
    }
    group_ids.resize(NumericCast<size_t>(written));
    auto sorted_ids = group_ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());
    for (idx_t index = 0; index < sorted_ids.size(); ++index) {
        if (sorted_ids[index] < 0 ||
            sorted_ids[index] >= active_group_count) {
            throw ExecutorException(
                "TQEX grouped filtered Top-N failed: backend returned an out-of-range original group id");
        }
        if (index > 0 && sorted_ids[index - 1] == sorted_ids[index]) {
            throw ExecutorException(
                "TQEX grouped filtered Top-N failed: backend returned duplicate group ids");
        }
    }
    return group_ids;
}

vector<tqex_grouped_aggregate_result> NativeAggregateBackend::FinalizeGroupedSelected(
    const NativeGroupedAggregateProgram &program,
    const vector<int64_t> &group_ids) const {
    auto finalize_fn = RequireFeature(syms->grouped_finalize_selected, "grouped aggregate",
                                      "selected finalize");
    const auto group_id_count = NumericCast<int64_t>(group_ids.size());
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= program.active_group_count) {
            throw ExecutorException(
                "TQEX grouped selected finalize failed: group id is out of range");
        }
    }
    if (group_id_count == 0) {
        return {};
    }
    if (program.spec_count <= 0 ||
        group_id_count > std::numeric_limits<int64_t>::max() / program.spec_count) {
        throw ExecutorException(
            "TQEX grouped selected finalize failed: result count exceeds the C API range");
    }
    const auto result_count = group_id_count * program.spec_count;
    vector<tqex_grouped_aggregate_result> results(
        NumericCast<size_t>(result_count));
    for (auto &result : results) {
        result.status = -1;
        result.spec_index = -1;
        result.group_index = -1;
    }

    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, group_ids.data(), group_id_count,
                    results.data(), result_count, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown grouped selected finalize failure";
        throw ExecutorException("TQEX grouped selected finalize failed: " + detail);
    }
    for (int64_t spec_index = 0; spec_index < program.spec_count; ++spec_index) {
        for (int64_t selected_index = 0; selected_index < group_id_count;
             ++selected_index) {
            const auto result_index = NumericCast<size_t>(
                spec_index * group_id_count + selected_index);
            const auto &result = results[result_index];
            if (result.status != 0) {
                const string detail = result.error[0]
                                          ? string(result.error)
                                          : "unknown grouped selected result failure";
                throw ExecutorException(
                    "TQEX grouped selected result failed: " + detail);
            }
            if (result.spec_index != spec_index ||
                result.group_index != group_ids[NumericCast<size_t>(selected_index)]) {
                throw ExecutorException(
                    "TQEX grouped selected finalize failed: backend returned an invalid result layout");
            }
        }
    }
    return results;
}

shared_ptr<NativeGroupedTopNPipelineProgram>
NativeAggregateBackend::CreateGroupedTopNPipeline(
    const tqex_grouped_topn_pipeline_spec &spec) const {
    auto create_fn = RequireFeature(syms->grouped_topn_pipeline_create,
                                    "grouped Top-N pipeline", "creation");
    auto destroy_fn = RequireFeature(syms->grouped_topn_pipeline_destroy,
                                     "grouped Top-N pipeline", "destruction");
    tqex_grouped_topn_pipeline_state *state = nullptr;
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(&spec, device_index, &state, error.data(),
                  error.size()) != 0 || !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline creation failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline creation failed: " + detail);
    }
    return shared_ptr<NativeGroupedTopNPipelineProgram>(
        new NativeGroupedTopNPipelineProgram(
            destroy_fn, state, shared_from_this()));
}

void NativeAggregateBackend::PrepareGroupedTopNPipeline(
    const NativeGroupedTopNPipelineProgram &program,
    const tqex_batch_state *batch) const {
    if (!batch || program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline prepare received a foreign or null state/batch");
    }
    auto prepare_fn = RequireFeature(syms->grouped_topn_pipeline_prepare,
                                     "grouped Top-N pipeline", "prepare");
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (prepare_fn(program.state, batch, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline prepare failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline prepare failed: " + detail);
    }
}

void NativeAggregateBackend::CaptureGroupedTopNPipeline(
    const NativeGroupedTopNPipelineProgram &program) const {
    if (program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline capture received a foreign or null state");
    }
    auto capture_fn = RequireFeature(syms->grouped_topn_pipeline_capture,
                                     "grouped Top-N pipeline", "capture");
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    // captured=false is an intentional eager fallback encoded in metrics.
    // Only a non-zero C status is a wrapper-level failure.
    if (capture_fn(program.state, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline capture failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline capture failed: " + detail);
    }
}

void NativeAggregateBackend::ReplayGroupedTopNPipeline(
    const NativeGroupedTopNPipelineProgram &program) const {
    if (program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline replay received a foreign or null state");
    }
    auto replay_fn = RequireFeature(syms->grouped_topn_pipeline_replay,
                                    "grouped Top-N pipeline", "replay");
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (replay_fn(program.state, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline replay failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline replay failed: " + detail);
    }
}

tqex_grouped_topn_pipeline_metrics
NativeAggregateBackend::GroupedTopNPipelineMetrics(
    const NativeGroupedTopNPipelineProgram &program) const {
    if (program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline metrics received a foreign or null state");
    }
    auto metrics_fn = RequireFeature(syms->grouped_topn_pipeline_metrics,
                                     "grouped Top-N pipeline", "metrics");
    tqex_grouped_topn_pipeline_metrics metrics {};
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (metrics_fn(program.state, &metrics, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline metrics failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline metrics failed: " + detail);
    }
    return metrics;
}

vector<tqex_grouped_topn_pipeline_row>
NativeAggregateBackend::ExportGroupedTopNPipeline(
    const NativeGroupedTopNPipelineProgram &program) const {
    if (program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline export received a foreign or null state");
    }
    auto export_fn = RequireFeature(syms->grouped_topn_pipeline_export,
                                    "grouped Top-N pipeline", "export");
    const auto metrics = GroupedTopNPipelineMetrics(program);
    if (metrics.output_row_count < 0 ||
        metrics.output_row_count > TQEX_GROUPED_TOPN_PIPELINE_MAX_LIMIT) {
        throw ExecutorException(
            "TQEX grouped Top-N pipeline export has an invalid bounded row count");
    }
    vector<tqex_grouped_topn_pipeline_row> rows(
        NumericCast<size_t>(metrics.output_row_count));
    int64_t written = -1;
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.state, rows.empty() ? nullptr : rows.data(),
                  metrics.output_row_count, &written, error.data(),
                  error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline export failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline export failed: " + detail);
    }
    if (written != metrics.output_row_count) {
        throw ExecutorException(
            "TQEX grouped Top-N pipeline export returned an incomplete fixed window");
    }
    return rows;
}

shared_ptr<NativeGroupedStringMinProgram>
NativeAggregateBackend::CreateGroupedStringMin(
    int64_t max_group_count, int64_t initial_active_group_count) const {
    auto create_fn = RequireFeature(syms->grouped_string_min_create,
                                    "grouped string MIN", "creation");
    auto destroy_fn = RequireFeature(syms->grouped_string_min_destroy,
                                     "grouped string MIN", "destruction");
    if (max_group_count < 0) {
        throw ExecutorException(
            "TQEX grouped string MIN creation failed: max group count must be non-negative");
    }
    if (initial_active_group_count < 0 ||
        initial_active_group_count > max_group_count) {
        throw ExecutorException(
            "TQEX grouped string MIN creation failed: initial active group count is out of range");
    }

    tqex_grouped_string_min_state *state = nullptr;
    std::array<char, TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY> error {};
    if (create_fn(max_group_count, device_index, &state, error.data(),
                  error.size()) != 0 || !state) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN creation failure";
        throw ExecutorException(
            "TQEX grouped string MIN creation failed: " + detail);
    }
    auto program = shared_ptr<NativeGroupedStringMinProgram>(
        new NativeGroupedStringMinProgram(destroy_fn, state,
                                          max_group_count));
    if (initial_active_group_count > 0) {
        ReserveGroupedStringMin(*program, initial_active_group_count);
    }
    return program;
}

void NativeAggregateBackend::ReserveGroupedStringMin(
    NativeGroupedStringMinProgram &program,
    int64_t active_group_count) const {
    auto reserve_fn = RequireFeature(syms->grouped_string_min_reserve,
                                     "grouped string MIN", "reserve");
    if (active_group_count < program.active_group_count ||
        active_group_count > program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped string MIN reserve failed: active group count must be monotonic and within the configured maximum");
    }
    std::array<char, TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY> error {};
    if (reserve_fn(program.state, active_group_count, error.data(),
                   error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN reserve failure";
        throw ExecutorException(
            "TQEX grouped string MIN reserve failed: " + detail);
    }
    program.active_group_count = active_group_count;
}

bool NativeAggregateBackend::SupportsGroupedStringMinDictionary() const {
    return LoadOptionalSymbol<decltype(&tqex_grouped_string_min_state_update_dictionary_batch)>(
        handle, true, "tqex_grouped_string_min_state_update_dictionary_batch") != nullptr;
}

void NativeAggregateBackend::UpdateGroupedStringMinFromBatch(
    const NativeGroupedStringMinProgram &program,
    const tqex_batch_state *batch, int32_t group_id_slot,
    int32_t string_slot, const NativeStringDictionaryProgram *dictionary) const {
    auto update_fn = RequireFeature(syms->grouped_string_min_update_batch,
                                    "grouped string MIN", "resident update");
    if (!batch) {
        throw ExecutorException(
            "TQEX grouped string MIN update failed: resident batch must not be null");
    }
    if (group_id_slot < 0 || string_slot < 0) {
        throw ExecutorException(
            "TQEX grouped string MIN update failed: resident slots must be non-negative");
    }
    std::array<char, TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY> error {};
    using DictionaryUpdate = int32_t (*)(tqex_grouped_string_min_state *,
        const tqex_string_dictionary_state *, const tqex_batch_state *,
        int32_t, int32_t, char *, size_t);
    auto dictionary_update = dictionary ? LoadOptionalSymbol<DictionaryUpdate>(
        handle, true, "tqex_grouped_string_min_state_update_dictionary_batch") : nullptr;
    const auto result = dictionary_update
        ? dictionary_update(program.state, dictionary->state, batch,
                            group_id_slot, string_slot, error.data(), error.size())
        : update_fn(program.state, batch, group_id_slot, string_slot,
                    error.data(), error.size());
    if (result != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN update failure";
        throw ExecutorException(
            "TQEX grouped string MIN update failed: " + detail);
    }
}

NativeSelectedGroupedStrings
NativeAggregateBackend::FinalizeGroupedStringMinSelected(
    const NativeGroupedStringMinProgram &program,
    const vector<int64_t> &group_ids) const {
    NativeSelectedVarcharByteBudget varchar_budget;
    return FinalizeGroupedStringMinSelected(program, group_ids, varchar_budget);
}

NativeSelectedGroupedStrings
NativeAggregateBackend::FinalizeGroupedStringMinSelected(
    const NativeGroupedStringMinProgram &program,
    const vector<int64_t> &group_ids,
    NativeSelectedVarcharByteBudget &varchar_budget) const {
    auto finalize_fn = RequireFeature(syms->grouped_string_min_finalize_selected,
                                      "grouped string MIN",
                                      "selected finalize");
    if (group_ids.size() >
        NumericCast<size_t>(GROUPED_STRING_MIN_SELECTED_EXPORT_LIMIT)) {
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: output exceeds the 4096-row safety cap");
    }
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= program.active_group_count) {
            throw ExecutorException(
                "TQEX grouped string MIN selected finalize failed: group id is outside the active range");
        }
    }
    auto sorted_group_ids = group_ids;
    std::sort(sorted_group_ids.begin(), sorted_group_ids.end());
    if (std::adjacent_find(sorted_group_ids.begin(), sorted_group_ids.end()) !=
        sorted_group_ids.end()) {
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: group ids must be unique");
    }

    NativeSelectedGroupedStrings result;
    result.group_ids = group_ids;
    if (group_ids.empty()) {
        return result;
    }
    const auto group_id_count = NumericCast<int64_t>(group_ids.size());
    int64_t required_bytes = -1;
    std::array<char, TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, group_ids.data(), group_id_count,
                    nullptr, 0, nullptr, 0, nullptr, 0,
                    &required_bytes, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN sizing failure";
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: " + detail);
    }
    if (required_bytes < 0 ||
        required_bytes > GROUPED_STRING_MIN_SELECTED_MAX_BYTES) {
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: selected byte payload exceeds the 64 MiB safety cap");
    }
    varchar_budget.PreflightAndReserve(required_bytes,
                                       "grouped string MIN aggregate");
    result.offsets.resize(NumericCast<size_t>(group_id_count + 1));
    result.bytes.resize(NumericCast<size_t>(required_bytes));
    result.validity.resize(NumericCast<size_t>(group_id_count));

    int64_t written = -1;
    error.fill(0);
    if (finalize_fn(program.state, group_ids.data(), group_id_count,
                    result.offsets.data(), group_id_count + 1,
                    result.bytes.empty() ? nullptr : result.bytes.data(),
                    required_bytes, result.validity.data(), group_id_count,
                    &written, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN export failure";
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: " + detail);
    }
    if (written != required_bytes || result.offsets.empty() ||
        result.offsets.front() != 0 ||
        result.offsets.back() != written) {
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: backend returned an incomplete packed result");
    }
    for (idx_t index = 0; index + 1 < result.offsets.size(); ++index) {
        if (result.offsets[index] < 0 ||
            result.offsets[index] > result.offsets[index + 1]) {
            throw ExecutorException(
                "TQEX grouped string MIN selected finalize failed: backend returned invalid offsets");
        }
    }
    for (auto &validity : result.validity) {
        if (validity > 1) {
            throw ExecutorException(
                "TQEX grouped string MIN selected finalize failed: backend returned invalid validity");
        }
        validity = validity ? 1 : 0;
    }
    return result;
}

} // namespace tqex
} // namespace duckdb
