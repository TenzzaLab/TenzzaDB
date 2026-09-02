// SPDX-License-Identifier: Apache-2.0
#include "tqex_representative_payload_c_api.h"

#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct RepresentativeStringArena {
    at::Tensor starts;
    at::Tensor lengths;
    at::Tensor bytes;
    int64_t byte_size = 0;
};

struct tqex_representative_payload_state {
    tqex_representative_payload_state(
        at::Device device_p, std::vector<int32_t> scalar_types_p,
        int32_t validation_mode_p, int64_t max_groups_p,
        int64_t max_string_bytes_p, int64_t max_live_payload_bytes_p)
        : device(std::move(device_p)),
          scalar_types(std::move(scalar_types_p)),
          validation_mode(validation_mode_p), max_groups(max_groups_p),
          max_string_bytes(max_string_bytes_p),
          max_live_payload_bytes(max_live_payload_bytes_p) {
        dense_values.resize(scalar_types.size());
        dense_validity.resize(scalar_types.size());
        dense_strings.resize(scalar_types.size());
        violation = at::zeros(
            {}, at::TensorOptions().dtype(at::kBool).device(device));
    }

    at::Device device;
    std::vector<int32_t> scalar_types;
    int32_t validation_mode;
    std::vector<at::Tensor> dense_values;
    std::vector<at::Tensor> dense_validity;
    std::vector<RepresentativeStringArena> dense_strings;
    at::Tensor violation;
    int64_t active_group_count = 0;
    int64_t group_capacity = 0;
    int64_t current_string_bytes = 0;
    int64_t max_groups;
    int64_t max_string_bytes;
    int64_t max_live_payload_bytes;
    int64_t current_live_payload_bytes = 0;
    int64_t peak_live_payload_bytes = 0;
    bool validation_finalized = false;
    bool validation_failed = false;
    bool poisoned = false;
};

struct tqex_representative_payload_selected_export {
    std::vector<int32_t> scalar_types;
    int64_t row_count = 0;
    at::Tensor values;
    at::Tensor offsets;
    at::Tensor bytes;
    at::Tensor validity;
    std::vector<int64_t> component_byte_offsets;
};

namespace {

constexpr int32_t kMaxCpuThreads = 8;

class RepresentativeBudgetExceeded : public std::runtime_error {
public:
    explicit RepresentativeBudgetExceeded(const std::string &message)
        : std::runtime_error(message) {
    }
};

int64_t CheckedAdd(int64_t left, int64_t right, const char *description) {
    if (left < 0 || right < 0 ||
        right > std::numeric_limits<int64_t>::max() - left) {
        throw std::overflow_error(description);
    }
    return left + right;
}

int64_t CheckedMultiply(int64_t left, int64_t right,
                        const char *description) {
    if (left < 0 || right < 0 ||
        (left != 0 &&
         right > std::numeric_limits<int64_t>::max() / left)) {
        throw std::overflow_error(description);
    }
    return left * right;
}

int64_t TensorPayloadBytes(const at::Tensor &tensor) {
    if (!tensor.defined()) {
        return 0;
    }
    return CheckedMultiply(
        tensor.numel(), static_cast<int64_t>(tensor.element_size()),
        "representative tensor payload exceeds signed 64-bit range");
}

void CopyError(char *destination, size_t capacity,
               const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what())
                            : std::string("unknown native exception");
}

int32_t ConfiguredCpuThreadCap() {
    const auto configured = std::getenv("TQEX_MAX_CPU_THREADS");
    if (!configured || !configured[0]) {
        return kMaxCpuThreads;
    }
    char *end = nullptr;
    const auto parsed = std::strtol(configured, &end, 10);
    if (!end || *end != '\0' || parsed < 1) {
        return kMaxCpuThreads;
    }
    return static_cast<int32_t>(
        std::min<long>(parsed, kMaxCpuThreads));
}

void EnsureCpuThreadCap() {
    const auto configured = ConfiguredCpuThreadCap();
    if (at::get_num_threads() != configured) {
        at::set_num_threads(configured);
    }
    static std::once_flag interop_cap_once;
    std::call_once(interop_cap_once, []() {
        if (at::get_num_interop_threads() > kMaxCpuThreads) {
            at::set_num_interop_threads(kMaxCpuThreads);
        }
    });
    if (at::get_num_interop_threads() > kMaxCpuThreads) {
        throw std::runtime_error(
            "ATen inter-op thread pool exceeds the 8-thread TQEX cap");
    }
}

at::Device ResolveDevice(int32_t device_index) {
    if (device_index == -1) {
        return at::Device(at::kCPU);
    }
    if (device_index < -1) {
        throw std::invalid_argument(
            "device index must be -1 for CPU or non-negative for CUDA");
    }
    return at::Device(at::kCUDA, device_index);
}

bool IsSupportedScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_REPRESENTATIVE_SCALAR_INT32 ||
           scalar_type == TQEX_REPRESENTATIVE_SCALAR_INT64 ||
           scalar_type == TQEX_REPRESENTATIVE_SCALAR_BOOL ||
           scalar_type == TQEX_REPRESENTATIVE_SCALAR_STRING;
}

bool IsStringScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_REPRESENTATIVE_SCALAR_STRING;
}

at::ScalarType ResolveAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_REPRESENTATIVE_SCALAR_INT32:
        return at::kInt;
    case TQEX_REPRESENTATIVE_SCALAR_INT64:
        return at::kLong;
    case TQEX_REPRESENTATIVE_SCALAR_BOOL:
        return at::kBool;
    default:
        throw std::invalid_argument(
            "representative numeric scalar type is unsupported");
    }
}

void EnsureStateUsable(const tqex_representative_payload_state *state) {
    if (!state) {
        throw std::invalid_argument(
            "representative payload state must not be null");
    }
    if (state->poisoned) {
        throw std::runtime_error(
            "representative payload state is poisoned by an interrupted mutation");
    }
}

void EnsureStateExportable(const tqex_representative_payload_state *state) {
    EnsureStateUsable(state);
    if (!state->validation_finalized) {
        throw std::runtime_error(
            "representative payload validation must be finalized before export");
    }
    if (state->validation_failed) {
        throw std::runtime_error(
            "representative payload runtime exact validation failed");
    }
}

bool FaultAfterPublicationEnabled() {
    const auto configured = std::getenv(
        "TQEX_TEST_REPRESENTATIVE_PAYLOAD_FAULT_AFTER_PUBLICATION");
    return configured && std::strcmp(configured, "1") == 0;
}

int64_t GeometricCapacity(int64_t current, int64_t required,
                          int64_t hard_limit, int64_t initial) {
    if (required < 0 || hard_limit < 0 || required > hard_limit) {
        throw RepresentativeBudgetExceeded(
            "representative logical capacity budget exceeded before mutation");
    }
    if (current >= required) {
        return current;
    }
    auto capacity = std::min(initial, hard_limit);
    capacity = std::max(capacity, current);
    while (capacity < required) {
        if (capacity == 0) {
            capacity = 1;
        } else if (capacity > hard_limit - capacity) {
            capacity = hard_limit;
        } else {
            capacity *= 2;
        }
    }
    return capacity;
}

int64_t CurrentPersistentPayloadBytes(
    const tqex_representative_payload_state *state) {
    int64_t total = TensorPayloadBytes(state->violation);
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        total = CheckedAdd(
            total, TensorPayloadBytes(state->dense_validity[component]),
            "representative persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total, TensorPayloadBytes(state->dense_values[component]),
            "representative persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total, TensorPayloadBytes(state->dense_strings[component].starts),
            "representative persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total,
            TensorPayloadBytes(state->dense_strings[component].lengths),
            "representative persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total, TensorPayloadBytes(state->dense_strings[component].bytes),
            "representative persistent payload exceeds signed 64-bit range");
    }
    return total;
}

struct CaptureProjection {
    int64_t group_capacity = 0;
    std::vector<int64_t> byte_capacities;
    int64_t persistent_bytes = 0;
    bool grows_arenas = false;
};

CaptureProjection ProjectCapture(
    const tqex_representative_payload_state *state,
    int64_t active_group_count,
    const std::vector<int64_t> &appended_string_bytes) {
    CaptureProjection projection;
    projection.group_capacity = GeometricCapacity(
        state->group_capacity, active_group_count, state->max_groups, 16);
    projection.grows_arenas =
        projection.group_capacity != state->group_capacity;
    projection.byte_capacities.resize(state->scalar_types.size(), 0);
    int64_t persistent = TensorPayloadBytes(state->violation);
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        persistent = CheckedAdd(
            persistent, projection.group_capacity,
            "representative projected validity exceeds signed 64-bit range");
        if (IsStringScalarType(state->scalar_types[component])) {
            persistent = CheckedAdd(
                persistent,
                CheckedMultiply(
                    projection.group_capacity,
                    2 * static_cast<int64_t>(sizeof(int64_t)),
                    "representative projected VARCHAR metadata exceeds signed 64-bit range"),
                "representative projected payload exceeds signed 64-bit range");
            const auto required_bytes = CheckedAdd(
                state->dense_strings[component].byte_size,
                appended_string_bytes[component],
                "representative projected VARCHAR bytes exceed signed 64-bit range");
            const auto current_capacity =
                state->dense_strings[component].bytes.defined()
                    ? state->dense_strings[component].bytes.numel()
                    : 0;
            const auto byte_capacity = GeometricCapacity(
                current_capacity, required_bytes, state->max_string_bytes, 64);
            projection.byte_capacities[component] = byte_capacity;
            projection.grows_arenas =
                projection.grows_arenas || byte_capacity != current_capacity;
            persistent = CheckedAdd(
                persistent, byte_capacity,
                "representative projected payload exceeds signed 64-bit range");
        } else {
            persistent = CheckedAdd(
                persistent,
                CheckedMultiply(
                    projection.group_capacity,
                    static_cast<int64_t>(sizeof(int64_t)),
                    "representative projected numeric payload exceeds signed 64-bit range"),
                "representative projected payload exceeds signed 64-bit range");
        }
    }
    projection.persistent_bytes = persistent;
    return projection;
}

int64_t CaptureWorkspaceBytes(
    const tqex_representative_payload_state *state, int64_t selected_count,
    int64_t active_group_count, int64_t selected_string_bytes,
    int64_t appended_string_bytes) {
    // Selected rows/group ids, first-position scatter, representative gathers,
    // component comparisons, and ragged byte owner/source/destination vectors.
    auto workspace = CheckedMultiply(
        selected_count, 64,
        "representative row workspace exceeds signed 64-bit range");
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            active_group_count, 2 * static_cast<int64_t>(sizeof(int64_t)),
            "representative group workspace exceeds signed 64-bit range"),
        "representative workspace exceeds signed 64-bit range");
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            selected_count,
            CheckedMultiply(
                static_cast<int64_t>(state->scalar_types.size()), 32,
                "representative component workspace exceeds signed 64-bit range"),
            "representative component workspace exceeds signed 64-bit range"),
        "representative workspace exceeds signed 64-bit range");
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            selected_string_bytes, 40,
            "representative VARCHAR validation workspace exceeds signed 64-bit range"),
        "representative workspace exceeds signed 64-bit range");
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            appended_string_bytes, 24,
            "representative VARCHAR capture workspace exceeds signed 64-bit range"),
        "representative workspace exceeds signed 64-bit range");
    return workspace;
}

void EnforceLivePayloadBudget(
    const tqex_representative_payload_state *state, int64_t projected_peak,
    int64_t max_call_live_payload_bytes) {
    if (projected_peak > state->max_live_payload_bytes ||
        projected_peak > max_call_live_payload_bytes) {
        throw RepresentativeBudgetExceeded(
            "representative max_live_payload_bytes budget exceeded before mutation");
    }
}

void ValidateBatchAndSlots(
    const tqex_representative_payload_state *state,
    const tqex_batch_state *batch, int32_t group_id_slot,
    const int32_t *payload_slots, int32_t payload_count) {
    if (!batch) {
        throw std::invalid_argument(
            "representative payload batch must not be null");
    }
    if (batch->device != state->device) {
        throw std::invalid_argument(
            "representative payload batch device differs from state");
    }
    if (payload_count !=
            static_cast<int32_t>(state->scalar_types.size()) ||
        !payload_slots) {
        throw std::invalid_argument(
            "representative payload slot count differs from state");
    }
    if (!batch->selection.defined() ||
        batch->selection.device() != state->device ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "representative payload batch selection is invalid");
    }
    if (group_id_slot < 0 ||
        static_cast<size_t>(group_id_slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "representative dense group-id slot is out of range");
    }
    const auto &group_column =
        batch->columns[static_cast<size_t>(group_id_slot)];
    if (group_column.scalar_type != TQEX_BATCH_SCALAR_INT64 ||
        !group_column.values.defined() ||
        group_column.values.device() != state->device ||
        group_column.values.scalar_type() != at::kLong ||
        group_column.values.numel() != batch->row_count ||
        !group_column.validity.defined() ||
        group_column.validity.device() != state->device ||
        group_column.validity.scalar_type() != at::kBool ||
        group_column.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "representative dense group-id column must be resident valid INT64");
    }
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        const auto slot = payload_slots[component];
        if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
            throw std::out_of_range(
                "representative payload slot is out of range");
        }
        const auto &column = batch->columns[static_cast<size_t>(slot)];
        if (column.scalar_type != state->scalar_types[component] ||
            !column.validity.defined() ||
            column.validity.device() != state->device ||
            column.validity.scalar_type() != at::kBool ||
            column.validity.numel() != batch->row_count) {
            throw std::invalid_argument(
                "representative payload type, validity, device, or row count differs from state");
        }
        if (IsStringScalarType(state->scalar_types[component])) {
            if (!column.offsets.defined() || !column.bytes.defined() ||
                column.offsets.device() != state->device ||
                column.bytes.device() != state->device ||
                column.offsets.scalar_type() != at::kLong ||
                column.bytes.scalar_type() != at::kByte ||
                column.offsets.numel() != batch->row_count + 1) {
                throw std::invalid_argument(
                    "representative VARCHAR offsets or bytes are invalid");
            }
        } else if (!column.values.defined() ||
                   column.values.device() != state->device ||
                   column.values.scalar_type() !=
                       ResolveAtenScalarType(state->scalar_types[component]) ||
                   column.values.numel() != batch->row_count) {
            throw std::invalid_argument(
                "representative numeric payload values are invalid");
        }
    }
}

void EnsureArenas(
    tqex_representative_payload_state *state,
    const CaptureProjection &projection) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (projection.group_capacity != state->group_capacity) {
            auto grown_validity =
                at::empty({projection.group_capacity}, bool_options);
            if (state->active_group_count > 0) {
                grown_validity
                    .narrow(0, 0, state->active_group_count)
                    .copy_(state->dense_validity[component].narrow(
                        0, 0, state->active_group_count));
            }
            state->dense_validity[component] = std::move(grown_validity);
            if (IsStringScalarType(state->scalar_types[component])) {
                auto grown_starts =
                    at::empty({projection.group_capacity}, long_options);
                auto grown_lengths =
                    at::empty({projection.group_capacity}, long_options);
                if (state->active_group_count > 0) {
                    grown_starts
                        .narrow(0, 0, state->active_group_count)
                        .copy_(state->dense_strings[component].starts.narrow(
                            0, 0, state->active_group_count));
                    grown_lengths
                        .narrow(0, 0, state->active_group_count)
                        .copy_(state->dense_strings[component].lengths.narrow(
                            0, 0, state->active_group_count));
                }
                state->dense_strings[component].starts =
                    std::move(grown_starts);
                state->dense_strings[component].lengths =
                    std::move(grown_lengths);
            } else {
                auto grown_values =
                    at::empty({projection.group_capacity}, long_options);
                if (state->active_group_count > 0) {
                    grown_values
                        .narrow(0, 0, state->active_group_count)
                        .copy_(state->dense_values[component].narrow(
                            0, 0, state->active_group_count));
                }
                state->dense_values[component] = std::move(grown_values);
            }
        }
        if (IsStringScalarType(state->scalar_types[component])) {
            auto &arena = state->dense_strings[component];
            const auto current_capacity =
                arena.bytes.defined() ? arena.bytes.numel() : 0;
            const auto required_capacity =
                projection.byte_capacities[component];
            if (current_capacity != required_capacity) {
                auto grown = at::empty(
                    {required_capacity},
                    at::TensorOptions().dtype(at::kByte).device(state->device));
                if (arena.byte_size > 0) {
                    grown.narrow(0, 0, arena.byte_size)
                        .copy_(arena.bytes.narrow(0, 0, arena.byte_size));
                }
                arena.bytes = std::move(grown);
            }
        }
    }
    state->group_capacity = projection.group_capacity;
}

at::Tensor ComponentValidity(const TqexBatchColumn &column,
                             const at::Tensor &rows) {
    return column.validity.index_select(0, rows).to(at::kBool);
}

struct StringRows {
    at::Tensor starts;
    at::Tensor lengths;
    at::Tensor validity;
};

StringRows LoadStringRows(const TqexBatchColumn &column,
                          const at::Tensor &rows) {
    auto validity = ComponentValidity(column, rows);
    auto starts = column.offsets.index_select(0, rows);
    auto lengths = column.offsets.index_select(0, rows + 1) - starts;
    lengths = at::where(validity, lengths, at::zeros_like(lengths));
    return {std::move(starts), std::move(lengths), std::move(validity)};
}

at::Tensor GatherRawStringBytes(const at::Tensor &source_bytes,
                                const at::Tensor &starts,
                                const at::Tensor &lengths,
                                int64_t output_byte_count = -1) {
    const auto count = lengths.numel();
    const auto options =
        at::TensorOptions().dtype(at::kLong).device(lengths.device());
    auto owners = output_byte_count < 0
                      ? at::repeat_interleave(at::arange(count, options),
                                              lengths)
                      : at::repeat_interleave(at::arange(count, options),
                                              lengths, std::nullopt,
                                              output_byte_count);
    auto prefix = at::cumsum(lengths, 0) - lengths;
    auto ordinals = at::arange(owners.numel(), options) -
                    (output_byte_count < 0
                         ? at::repeat_interleave(prefix, lengths)
                         : at::repeat_interleave(prefix, lengths,
                                                 std::nullopt,
                                                 output_byte_count));
    auto positions = starts.index_select(0, owners) + ordinals;
    return source_bytes.index_select(0, positions);
}

int64_t SelectedExportWorkspaceBytes(
    const tqex_representative_payload_state *state, int64_t selected_count,
    int64_t selected_string_bytes) {
    const auto components = static_cast<int64_t>(state->scalar_types.size());
    auto workspace = CheckedMultiply(
        CheckedMultiply(
            selected_count, components,
            "representative selected export row-component count exceeds signed 64-bit range"),
        128,
        "representative selected export row workspace exceeds signed 64-bit range");
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            selected_string_bytes, 64,
            "representative selected export VARCHAR workspace exceeds signed 64-bit range"),
        "representative selected export workspace exceeds signed 64-bit range");
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            CheckedAdd(components, 1,
                       "representative selected export component count exceeds signed 64-bit range"),
            256,
            "representative selected export metadata workspace exceeds signed 64-bit range"),
        "representative selected export workspace exceeds signed 64-bit range");
    return workspace;
}

std::unique_ptr<tqex_representative_payload_selected_export>
BuildSelectedExport(const tqex_representative_payload_state *state,
                    const int64_t *selected_dense_ids,
                    int64_t selected_count,
                    int64_t max_selected_string_bytes,
                    int64_t max_call_live_payload_bytes) {
    EnsureStateExportable(state);
    if (selected_count < 0 ||
        selected_count >
            TQEX_REPRESENTATIVE_PAYLOAD_SELECTED_EXPORT_MAX_ROWS ||
        (selected_count > 0 && !selected_dense_ids)) {
        throw std::invalid_argument(
            "representative selected dense ids are invalid or exceed 4096 rows");
    }
    if (max_selected_string_bytes < 0 ||
        max_call_live_payload_bytes <= 0) {
        throw std::invalid_argument(
            "representative selected export bounds must be non-negative");
    }
    if (selected_count > 0) {
        const auto bounds = std::minmax_element(
            selected_dense_ids, selected_dense_ids + selected_count);
        if (*bounds.first < 0 ||
            *bounds.second >= state->active_group_count) {
            throw std::out_of_range(
                "representative selected dense id is outside the active range");
        }
    }

    const auto cpu_long_options =
        at::TensorOptions().dtype(at::kLong).device(at::kCPU);
    auto selected_cpu = selected_count == 0
                            ? at::empty({0}, cpu_long_options)
                            : at::from_blob(
                                  const_cast<int64_t *>(selected_dense_ids),
                                  {selected_count}, cpu_long_options)
                                  .clone();
    auto selected = state->device.is_cpu()
                        ? selected_cpu
                        : selected_cpu.to(state->device);

    const auto component_count = state->scalar_types.size();
    const auto device_long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    std::vector<at::Tensor> selected_validity;
    std::vector<at::Tensor> selected_starts(component_count);
    std::vector<at::Tensor> selected_lengths(component_count);
    std::vector<at::Tensor> string_byte_counts;
    std::vector<size_t> string_components;
    selected_validity.reserve(component_count);
    string_byte_counts.reserve(component_count);
    string_components.reserve(component_count);
    for (size_t component = 0; component < component_count; ++component) {
        auto validity = state->dense_validity[component]
                            .index_select(0, selected)
                            .to(at::kBool);
        selected_validity.push_back(validity);
        if (!IsStringScalarType(state->scalar_types[component])) {
            continue;
        }
        const auto &arena = state->dense_strings[component];
        auto starts = arena.starts.index_select(0, selected);
        auto lengths = arena.lengths.index_select(0, selected);
        lengths = at::where(validity, lengths, at::zeros_like(lengths));
        selected_starts[component] = std::move(starts);
        selected_lengths[component] = std::move(lengths);
        string_components.push_back(component);
        string_byte_counts.push_back(selected_lengths[component].sum());
    }

    std::vector<int64_t> component_string_bytes(component_count, 0);
    int64_t total_string_bytes = 0;
    if (!string_byte_counts.empty()) {
        auto host_counts =
            at::stack(string_byte_counts).to(at::kCPU).contiguous();
        const auto *counts = host_counts.data_ptr<int64_t>();
        for (size_t index = 0; index < string_components.size(); ++index) {
            const auto count = counts[index];
            if (count < 0) {
                throw std::runtime_error(
                    "representative selected VARCHAR byte count is negative");
            }
            component_string_bytes[string_components[index]] = count;
            total_string_bytes = CheckedAdd(
                total_string_bytes, count,
                "representative selected VARCHAR bytes exceed signed 64-bit range");
        }
    }
    if (total_string_bytes > max_selected_string_bytes) {
        throw RepresentativeBudgetExceeded(
            "representative selected VARCHAR bytes exceed their bounded output budget");
    }
    const auto projected_peak = CheckedAdd(
        CurrentPersistentPayloadBytes(state),
        SelectedExportWorkspaceBytes(state, selected_count,
                                     total_string_bytes),
        "representative selected export live payload exceeds signed 64-bit range");
    EnforceLivePayloadBudget(state, projected_peak,
                             max_call_live_payload_bytes);

    std::vector<at::Tensor> values;
    std::vector<at::Tensor> offsets;
    std::vector<at::Tensor> bytes;
    values.reserve(component_count);
    offsets.reserve(component_count);
    bytes.reserve(string_components.size());
    auto created =
        std::make_unique<tqex_representative_payload_selected_export>();
    created->scalar_types = state->scalar_types;
    created->row_count = selected_count;
    created->component_byte_offsets.reserve(component_count + 1);
    created->component_byte_offsets.push_back(0);
    for (size_t component = 0; component < component_count; ++component) {
        if (IsStringScalarType(state->scalar_types[component])) {
            values.push_back(at::zeros({selected_count}, device_long_options));
            offsets.push_back(at::cat(
                {at::zeros({1}, device_long_options),
                 at::cumsum(selected_lengths[component], 0)},
                0));
            bytes.push_back(GatherRawStringBytes(
                state->dense_strings[component].bytes,
                selected_starts[component], selected_lengths[component],
                component_string_bytes[component]));
        } else {
            values.push_back(state->dense_values[component]
                                 .index_select(0, selected)
                                 .to(at::kLong));
            offsets.push_back(
                at::zeros({selected_count + 1}, device_long_options));
        }
        created->component_byte_offsets.push_back(CheckedAdd(
            created->component_byte_offsets.back(),
            component_string_bytes[component],
            "representative selected component bytes exceed signed 64-bit range"));
    }

    created->values = at::stack(values).to(at::kCPU).contiguous();
    created->offsets = at::stack(offsets).to(at::kCPU).contiguous();
    created->validity =
        at::stack(selected_validity).to(at::kByte).to(at::kCPU).contiguous();
    created->bytes = bytes.empty()
                         ? at::empty(
                               {0}, at::TensorOptions()
                                        .dtype(at::kByte)
                                        .device(at::kCPU))
                         : at::cat(bytes).to(at::kCPU).contiguous();
    if (created->bytes.numel() != total_string_bytes) {
        throw std::runtime_error(
            "representative selected VARCHAR export byte count differs");
    }
    return created;
}

void CaptureNewRepresentatives(
    tqex_representative_payload_state *state,
    const tqex_batch_state *batch, const int32_t *payload_slots,
    const at::Tensor &new_group_ids, const at::Tensor &new_rows) {
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        const auto &column =
            batch->columns[static_cast<size_t>(payload_slots[component])];
        auto validity = ComponentValidity(column, new_rows);
        state->dense_validity[component].index_copy_(
            0, new_group_ids, validity);
        if (IsStringScalarType(state->scalar_types[component])) {
            auto selected = LoadStringRows(column, new_rows);
            auto &arena = state->dense_strings[component];
            auto prefix = at::cumsum(selected.lengths, 0);
            auto exclusive = prefix - selected.lengths;
            auto starts = exclusive + arena.byte_size;
            auto bytes = GatherRawStringBytes(
                column.bytes, selected.starts, selected.lengths);
            arena.starts.index_copy_(0, new_group_ids, starts);
            arena.lengths.index_copy_(0, new_group_ids, selected.lengths);
            arena.bytes.narrow(0, arena.byte_size, bytes.numel()).copy_(bytes);
            arena.byte_size = CheckedAdd(
                arena.byte_size, bytes.numel(),
                "representative VARCHAR arena exceeds signed 64-bit range");
        } else {
            auto values = column.values.index_select(0, new_rows).to(at::kLong);
            values = at::where(validity, values, at::zeros_like(values));
            state->dense_values[component].index_copy_(
                0, new_group_ids, values);
        }
    }
}

at::Tensor ValidateSelectedPayload(
    const tqex_representative_payload_state *state,
    const tqex_batch_state *batch, const int32_t *payload_slots,
    const at::Tensor &selected_rows, const at::Tensor &group_ids) {
    auto mismatch = at::zeros(
        {selected_rows.numel()},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        const auto &column =
            batch->columns[static_cast<size_t>(payload_slots[component])];
        auto validity = ComponentValidity(column, selected_rows);
        auto representative_validity =
            state->dense_validity[component].index_select(0, group_ids);
        auto component_mismatch = validity.ne(representative_validity);
        auto both_valid = validity.logical_and(representative_validity);
        if (IsStringScalarType(state->scalar_types[component])) {
            auto selected = LoadStringRows(column, selected_rows);
            auto representative_starts =
                state->dense_strings[component].starts.index_select(
                    0, group_ids);
            auto representative_lengths =
                state->dense_strings[component].lengths.index_select(
                    0, group_ids);
            auto equal_lengths = selected.lengths.eq(representative_lengths);
            auto compared_lengths = at::where(
                both_valid.logical_and(equal_lengths), selected.lengths,
                at::zeros_like(selected.lengths));
            auto owners = at::repeat_interleave(
                at::arange(selected_rows.numel(), long_options),
                compared_lengths);
            auto prefix = at::cumsum(compared_lengths, 0) - compared_lengths;
            auto ordinals = at::arange(owners.numel(), long_options) -
                            at::repeat_interleave(prefix, compared_lengths);
            auto source_positions =
                selected.starts.index_select(0, owners) + ordinals;
            auto representative_positions =
                representative_starts.index_select(0, owners) + ordinals;
            auto byte_mismatch =
                column.bytes.index_select(0, source_positions)
                    .ne(state->dense_strings[component].bytes.index_select(
                        0, representative_positions));
            auto mismatch_counts = at::zeros(
                {selected_rows.numel()}, long_options);
            mismatch_counts.scatter_add_(
                0, owners, byte_mismatch.to(at::kLong));
            component_mismatch.logical_or_(
                both_valid.logical_and(
                    equal_lengths.logical_not().logical_or(
                        mismatch_counts.gt(0))));
        } else {
            auto values =
                column.values.index_select(0, selected_rows).to(at::kLong);
            auto representative_values =
                state->dense_values[component].index_select(0, group_ids);
            component_mismatch.logical_or_(
                both_valid.logical_and(values.ne(representative_values)));
        }
        mismatch.logical_or_(component_mismatch);
    }
    return mismatch.any();
}

void ValidateCreateArguments(const int32_t *scalar_types,
                             int32_t payload_count,
                             int32_t validation_mode, int64_t max_groups,
                             int64_t max_string_bytes,
                             int64_t max_live_payload_bytes,
                             tqex_representative_payload_state **state) {
    if (!state) {
        throw std::invalid_argument(
            "representative payload state output must not be null");
    }
    if (!scalar_types || payload_count < 1 ||
        payload_count >
            static_cast<int32_t>(
                TQEX_REPRESENTATIVE_PAYLOAD_MAX_COMPONENTS)) {
        throw std::invalid_argument(
            "representative payload requires one to eight components");
    }
    if (validation_mode != TQEX_REPRESENTATIVE_PAYLOAD_PROVEN &&
        validation_mode != TQEX_REPRESENTATIVE_PAYLOAD_RUNTIME_EXACT) {
        throw std::invalid_argument(
            "representative payload validation mode is unsupported");
    }
    if (max_groups < 0 || max_string_bytes < 0 ||
        max_live_payload_bytes < 0) {
        throw std::invalid_argument(
            "representative payload bounds must be non-negative");
    }
    for (int32_t component = 0; component < payload_count; ++component) {
        if (!IsSupportedScalarType(scalar_types[component])) {
            throw std::invalid_argument(
                "representative payload scalar type is unsupported");
        }
    }
}

} // namespace

extern "C" uint32_t tqex_representative_payload_c_api_version(void) {
    return TQEX_REPRESENTATIVE_PAYLOAD_C_API_VERSION;
}

extern "C" int32_t tqex_representative_payload_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        const auto device = ResolveDevice(device_index);
        if (!device.is_cpu()) {
            auto probe = at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(device));
            (void)probe;
        }
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native representative payload backend error");
        return 0;
    }
}

extern "C" int32_t tqex_representative_payload_state_create_bounded(
    const int32_t *scalar_types, int32_t payload_count,
    int32_t validation_mode, int32_t device_index, int64_t max_groups,
    int64_t max_string_bytes, int64_t max_live_payload_bytes,
    tqex_representative_payload_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        EnsureCpuThreadCap();
        ValidateCreateArguments(
            scalar_types, payload_count, validation_mode, max_groups,
            max_string_bytes, max_live_payload_bytes, state);
        std::vector<int32_t> types(
            scalar_types, scalar_types + payload_count);
        auto created = std::make_unique<tqex_representative_payload_state>(
            ResolveDevice(device_index), std::move(types), validation_mode,
            max_groups, max_string_bytes, max_live_payload_bytes);
        created->current_live_payload_bytes =
            CurrentPersistentPayloadBytes(created.get());
        created->peak_live_payload_bytes =
            created->current_live_payload_bytes;
        if (created->current_live_payload_bytes > max_live_payload_bytes) {
            throw RepresentativeBudgetExceeded(
                "representative max_live_payload_bytes budget is smaller than initial state");
        }
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native representative payload creation error");
        return 1;
    }
}

extern "C" int32_t tqex_representative_payload_state_capture_batch(
    tqex_representative_payload_state *state, const tqex_batch_state *batch,
    int32_t group_id_slot, const int32_t *payload_slots,
    int32_t payload_count, int64_t active_group_count,
    int64_t max_call_live_payload_bytes, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    bool mutation_started = false;
    try {
        EnsureStateUsable(state);
        if (state->validation_finalized) {
            throw std::runtime_error(
                "representative payload capture cannot follow finalization");
        }
        if (active_group_count < state->active_group_count ||
            active_group_count > state->max_groups) {
            throw RepresentativeBudgetExceeded(
                "representative active group count exceeds its monotonic bound before mutation");
        }
        if (max_call_live_payload_bytes < 0) {
            throw std::invalid_argument(
                "representative per-call live payload bound must be non-negative");
        }
        ValidateBatchAndSlots(
            state, batch, group_id_slot, payload_slots, payload_count);
        const auto &group_column =
            batch->columns[static_cast<size_t>(group_id_slot)];
        auto selected_rows =
            batch->selection.nonzero().reshape({-1}).to(at::kLong);
        auto group_ids =
            group_column.values.index_select(0, selected_rows).to(at::kLong);
        auto group_validity =
            group_column.validity.index_select(0, selected_rows).to(at::kBool);
        if (!group_validity.all().item<bool>()) {
            throw std::invalid_argument(
                "representative selected dense group ids must not be NULL");
        }
        if (group_ids.numel() > 0 &&
            (!group_ids.ge(0).all().item<bool>() ||
             !group_ids.lt(active_group_count).all().item<bool>())) {
            throw std::out_of_range(
                "representative selected dense group id is outside the active range");
        }

        const auto new_group_count =
            active_group_count - state->active_group_count;
        const auto long_options =
            at::TensorOptions().dtype(at::kLong).device(state->device);
        auto first_positions = at::full(
            {active_group_count}, batch->row_count, long_options);
        first_positions.scatter_reduce_(
            0, group_ids, selected_rows, "amin", false);
        auto new_group_ids = at::arange(
            state->active_group_count, active_group_count, long_options);
        auto new_rows = first_positions.index_select(0, new_group_ids);
        if (new_group_count > 0 &&
            !new_rows.lt(batch->row_count).all().item<bool>()) {
            throw std::invalid_argument(
                "representative morsel does not contain every newly discovered dense group id");
        }

        std::vector<int64_t> appended_string_bytes(
            state->scalar_types.size(), 0);
        std::vector<size_t> string_components;
        std::vector<at::Tensor> appended_string_byte_counts;
        int64_t appended_string_byte_total = 0;
        int64_t selected_string_byte_total = 0;
        for (size_t component = 0; component < state->scalar_types.size();
             ++component) {
            if (!IsStringScalarType(state->scalar_types[component])) {
                continue;
            }
            const auto &column = batch->columns[static_cast<size_t>(
                payload_slots[component])];
            auto appended = LoadStringRows(column, new_rows);
            string_components.push_back(component);
            appended_string_byte_counts.push_back(appended.lengths.sum());
            // The complete resident source buffer is a conservative upper
            // bound for tensorized exact comparison. numel() is host metadata
            // and avoids one CUDA synchronization per VARCHAR component.
            selected_string_byte_total = CheckedAdd(
                selected_string_byte_total, column.bytes.numel(),
                "representative selected VARCHAR bytes exceed signed 64-bit range");
        }
        // Exact authoritative arena growth needs the sum of representative
        // lengths. Transfer all (at most eight) component scalars together,
        // producing one synchronization per capture rather than one per
        // component. Runtime mismatch remains device-resident until finalize.
        if (!appended_string_byte_counts.empty()) {
            auto host_counts = at::stack(appended_string_byte_counts)
                                   .to(at::kCPU)
                                   .contiguous();
            const auto *counts = host_counts.data_ptr<int64_t>();
            for (size_t index = 0; index < string_components.size(); ++index) {
                appended_string_bytes[string_components[index]] = counts[index];
            }
        }
        for (const auto component : string_components) {
            appended_string_byte_total = CheckedAdd(
                appended_string_byte_total,
                appended_string_bytes[component],
                "representative appended VARCHAR bytes exceed signed 64-bit range");
        }
        const auto projected_string_bytes = CheckedAdd(
            state->current_string_bytes, appended_string_byte_total,
            "representative authoritative VARCHAR bytes exceed signed 64-bit range");
        if (projected_string_bytes > state->max_string_bytes) {
            throw RepresentativeBudgetExceeded(
                "representative max_string_bytes budget exceeded before mutation");
        }

        const auto projection = ProjectCapture(
            state, active_group_count, appended_string_bytes);
        const auto workspace = CaptureWorkspaceBytes(
            state, selected_rows.numel(), active_group_count,
            selected_string_byte_total, appended_string_byte_total);
        auto projected_peak = CheckedAdd(
            projection.persistent_bytes, workspace,
            "representative call payload exceeds signed 64-bit range");
        if (projection.grows_arenas) {
            projected_peak = CheckedAdd(
                projected_peak, state->current_live_payload_bytes,
                "representative arena growth overlap exceeds signed 64-bit range");
        }
        EnforceLivePayloadBudget(
            state, projected_peak, max_call_live_payload_bytes);

        if (new_group_count > 0) {
            mutation_started = true;
            EnsureArenas(state, projection);
            CaptureNewRepresentatives(
                state, batch, payload_slots, new_group_ids, new_rows);
            state->active_group_count = active_group_count;
            state->current_string_bytes = projected_string_bytes;
            state->current_live_payload_bytes =
                CurrentPersistentPayloadBytes(state);
            if (FaultAfterPublicationEnabled()) {
                throw std::runtime_error(
                    "injected representative payload fault after publication");
            }
        }
        if (state->validation_mode ==
                TQEX_REPRESENTATIVE_PAYLOAD_RUNTIME_EXACT &&
            selected_rows.numel() > 0) {
            mutation_started = true;
            auto call_violation = ValidateSelectedPayload(
                state, batch, payload_slots, selected_rows, group_ids);
            state->violation.logical_or_(call_violation);
        }
        state->peak_live_payload_bytes = std::max(
            state->peak_live_payload_bytes, projected_peak);
        return 0;
    } catch (const RepresentativeBudgetExceeded &exception) {
        if (mutation_started && state) {
            state->poisoned = true;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (const std::exception &exception) {
        if (mutation_started && state) {
            state->poisoned = true;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        if (mutation_started && state) {
            state->poisoned = true;
        }
        CopyError(error, error_capacity,
                  "unknown native representative payload capture error");
        return 1;
    }
}

extern "C" int32_t
tqex_representative_payload_state_finalize_validation(
    tqex_representative_payload_state *state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        EnsureStateUsable(state);
        const auto validation_failed =
            state->validation_mode ==
                TQEX_REPRESENTATIVE_PAYLOAD_RUNTIME_EXACT &&
            state->violation.item<bool>();
        state->validation_finalized = true;
        if (validation_failed) {
            state->validation_failed = true;
            throw std::runtime_error(
                "representative payload runtime exact validation failed: payload differs within a dense group");
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native representative payload validation error");
        return 1;
    }
}

extern "C" int64_t tqex_representative_payload_active_group_count(
    const tqex_representative_payload_state *state) {
    return !state || state->poisoned ? -1 : state->active_group_count;
}

extern "C" int64_t tqex_representative_payload_current_string_bytes(
    const tqex_representative_payload_state *state) {
    return !state || state->poisoned ? -1 : state->current_string_bytes;
}

extern "C" int64_t
tqex_representative_payload_current_live_payload_bytes(
    const tqex_representative_payload_state *state) {
    return !state || state->poisoned
               ? -1
               : state->current_live_payload_bytes;
}

extern "C" int64_t tqex_representative_payload_peak_live_payload_bytes(
    const tqex_representative_payload_state *state) {
    return !state || state->poisoned ? -1 : state->peak_live_payload_bytes;
}

extern "C" int32_t
tqex_representative_payload_state_export_dense_component(
    const tqex_representative_payload_state *state, int32_t component_index,
    int64_t start_index, int64_t *values_out, uint8_t *validity_out,
    int64_t capacity, int64_t *written, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    try {
        if (!written) {
            throw std::invalid_argument(
                "representative numeric written output must not be null");
        }
        EnsureStateExportable(state);
        if (component_index < 0 ||
            static_cast<size_t>(component_index) >=
                state->scalar_types.size()) {
            throw std::out_of_range(
                "representative numeric component is out of range");
        }
        const auto component = static_cast<size_t>(component_index);
        if (IsStringScalarType(state->scalar_types[component])) {
            throw std::invalid_argument(
                "representative numeric export does not accept VARCHAR components");
        }
        if (start_index < 0 || capacity < 0 ||
            start_index > state->active_group_count) {
            throw std::out_of_range(
                "representative numeric export range is invalid");
        }
        const auto write_count = std::min(
            capacity, state->active_group_count - start_index);
        if (write_count == 0) {
            return 0;
        }
        if (!values_out || !validity_out) {
            throw std::invalid_argument(
                "representative numeric export buffers must not be null");
        }
        auto host_values = state->dense_values[component]
                               .narrow(0, start_index, write_count)
                               .to(at::kCPU)
                               .contiguous();
        auto host_validity = state->dense_validity[component]
                                 .narrow(0, start_index, write_count)
                                 .to(at::kByte)
                                 .to(at::kCPU)
                                 .contiguous();
        std::memcpy(values_out, host_values.data_ptr<int64_t>(),
                    static_cast<size_t>(write_count) * sizeof(int64_t));
        std::memcpy(validity_out, host_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(write_count));
        *written = write_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native representative numeric export error");
        return 1;
    }
}

extern "C" int32_t
tqex_representative_payload_state_export_dense_string_component(
    const tqex_representative_payload_state *state, int32_t component_index,
    int64_t start_index, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out,
    int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *offsets_written,
    int64_t *bytes_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (offsets_written) {
        *offsets_written = 0;
    }
    if (bytes_written) {
        *bytes_written = 0;
    }
    try {
        if (!offsets_written || !bytes_written) {
            throw std::invalid_argument(
                "representative VARCHAR output counters must not be null");
        }
        EnsureStateExportable(state);
        if (component_index < 0 ||
            static_cast<size_t>(component_index) >=
                state->scalar_types.size()) {
            throw std::out_of_range(
                "representative VARCHAR component is out of range");
        }
        const auto component = static_cast<size_t>(component_index);
        if (!IsStringScalarType(state->scalar_types[component])) {
            throw std::invalid_argument(
                "representative VARCHAR export requires a string component");
        }
        if (start_index < 0 || offsets_out_capacity < 0 ||
            bytes_out_capacity < 0 || validity_out_capacity < 0 ||
            start_index > state->active_group_count) {
            throw std::out_of_range(
                "representative VARCHAR export range is invalid");
        }
        if (start_index == state->active_group_count) {
            return 0;
        }
        if (offsets_out_capacity < 2 || validity_out_capacity < 1 ||
            !offsets_out || !validity_out ||
            (bytes_out_capacity > 0 && !bytes_out)) {
            throw std::invalid_argument(
                "representative VARCHAR export buffers or capacities are invalid");
        }
        const auto candidate_count = std::min(
            state->active_group_count - start_index,
            std::min(offsets_out_capacity - 1, validity_out_capacity));
        const auto &arena = state->dense_strings[component];
        auto candidate_lengths = arena.lengths.narrow(
            0, start_index, candidate_count);
        auto cumulative = at::cumsum(candidate_lengths, 0);
        const auto write_count =
            cumulative.le(bytes_out_capacity).sum().item<int64_t>();
        auto chosen_lengths = candidate_lengths.narrow(0, 0, write_count);
        auto compact_offsets = at::cat(
            {at::zeros({1},
                       at::TensorOptions().dtype(at::kLong).device(
                           state->device)),
             at::cumsum(chosen_lengths, 0)},
            0);
        auto host_offsets = compact_offsets.to(at::kCPU).contiguous();
        const auto write_bytes =
            compact_offsets.select(0, write_count).item<int64_t>();
        std::memcpy(offsets_out, host_offsets.data_ptr<int64_t>(),
                    static_cast<size_t>(write_count + 1) * sizeof(int64_t));
        if (write_count > 0) {
            const auto long_options = at::TensorOptions()
                                          .dtype(at::kLong)
                                          .device(state->device);
            auto group_ids = at::arange(
                start_index, start_index + write_count, long_options);
            auto starts = arena.starts.index_select(0, group_ids);
            auto compact_bytes =
                GatherRawStringBytes(arena.bytes, starts, chosen_lengths);
            if (write_bytes > 0) {
                auto host_bytes = compact_bytes.to(at::kCPU).contiguous();
                std::memcpy(bytes_out, host_bytes.data_ptr<uint8_t>(),
                            static_cast<size_t>(write_bytes));
            }
            auto host_validity = state->dense_validity[component]
                                     .narrow(0, start_index, write_count)
                                     .to(at::kByte)
                                     .to(at::kCPU)
                                     .contiguous();
            std::memcpy(validity_out, host_validity.data_ptr<uint8_t>(),
                        static_cast<size_t>(write_count));
        }
        *offsets_written = write_count + 1;
        *bytes_written = write_bytes;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native representative VARCHAR export error");
        return 1;
    }
}

extern "C" int32_t tqex_representative_payload_state_export_selected(
    const tqex_representative_payload_state *state,
    const int64_t *selected_dense_ids, int64_t selected_count,
    int64_t max_selected_string_bytes,
    int64_t max_call_live_payload_bytes,
    tqex_representative_payload_selected_export **result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = nullptr;
    }
    try {
        if (!result) {
            throw std::invalid_argument(
                "representative selected export output must not be null");
        }
        auto exported = BuildSelectedExport(
            state, selected_dense_ids, selected_count,
            max_selected_string_bytes, max_call_live_payload_bytes);
        *result = exported.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native representative selected export error");
        return 1;
    }
}

extern "C" int32_t
tqex_representative_payload_selected_export_component_view(
    const tqex_representative_payload_selected_export *result,
    int32_t component_index,
    tqex_representative_payload_selected_component_view *view, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (view) {
        std::memset(view, 0, sizeof(*view));
    }
    try {
        if (!result || !view) {
            throw std::invalid_argument(
                "representative selected export view arguments are invalid");
        }
        if (component_index < 0 ||
            static_cast<size_t>(component_index) >=
                result->scalar_types.size()) {
            throw std::out_of_range(
                "representative selected export component is out of range");
        }
        const auto component = static_cast<size_t>(component_index);
        const auto string_component =
            IsStringScalarType(result->scalar_types[component]);
        view->scalar_type = result->scalar_types[component];
        view->row_count = result->row_count;
        view->validity = result->validity[component].data_ptr<uint8_t>();
        if (string_component) {
            const auto byte_begin =
                result->component_byte_offsets[component];
            const auto byte_end =
                result->component_byte_offsets[component + 1];
            view->offsets = result->offsets[component].data_ptr<int64_t>();
            view->bytes = byte_end == byte_begin
                              ? nullptr
                              : result->bytes.data_ptr<uint8_t>() + byte_begin;
            view->byte_count = byte_end - byte_begin;
        } else {
            view->values = result->values[component].data_ptr<int64_t>();
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(
            error, error_capacity,
            "unknown native representative selected export view error");
        return 1;
    }
}

extern "C" void tqex_representative_payload_selected_export_destroy(
    tqex_representative_payload_selected_export *result) {
    delete result;
}

extern "C" void tqex_representative_payload_state_destroy(
    tqex_representative_payload_state *state) {
    delete state;
}
