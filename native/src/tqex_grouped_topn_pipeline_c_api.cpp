// SPDX-License-Identifier: Apache-2.0
#include "tqex_grouped_topn_pipeline_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/ops/index_select.h>
#include <ATen/ops/topk.h>

#if defined(TQEX_HAS_CUDA_GRAPH)
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

struct tqex_grouped_topn_pipeline_state {
    tqex_grouped_topn_pipeline_state(
        tqex_grouped_topn_pipeline_spec spec_p, at::Device device_p,
        int32_t device_index_p)
        : spec(spec_p), device(std::move(device_p)),
          device_index(device_index_p) {
    }

    ~tqex_grouped_topn_pipeline_state() {
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (graph) {
            try {
                graph->reset();
            } catch (...) {
            }
            graph.reset();
        }
        graph_stream.reset();
#endif
        host_output = at::Tensor();
        output = at::Tensor();
        top_ids = at::Tensor();
        sum_state = at::Tensor();
        count_state = at::Tensor();
        scatter_ones = at::Tensor();
        value_lanes = at::Tensor();
        dense_keys = {};
        dense_group_ids = at::Tensor();
        selected_rows = at::Tensor();
        avg_input = at::Tensor();
        sum_input = at::Tensor();
        key_inputs = {};
        selection_input = at::Tensor();
    }

    tqex_grouped_topn_pipeline_spec spec {};
    at::Device device;
    int32_t device_index = -1;

    // Immutable input aliases keep their storage alive independently of the
    // borrowed tqex_batch_state descriptor used at prepare time.
    std::array<at::Tensor, TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT> key_inputs;
    at::Tensor sum_input;
    at::Tensor avg_input;
    at::Tensor selection_input;

    // Prepare-owned fixed-shape group index and replay inputs.
    at::Tensor selected_rows;
    at::Tensor dense_group_ids;
    std::array<at::Tensor, TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT> dense_keys;
    at::Tensor value_lanes;
    at::Tensor scatter_ones;

    // Replay-owned fixed-shape state and outputs.
    at::Tensor count_state;
    at::Tensor sum_state;
    at::Tensor top_ids;
    // Field-major [6,K]: key0,key1,count,sum,avg_sum,avg_count.
    at::Tensor output;
    at::Tensor host_output;

    int64_t row_count = 0;
    int64_t selected_row_count = 0;
    int64_t active_group_count = 0;
    int64_t output_row_count = 0;
    int64_t resident_payload_bytes = 0;
    uint64_t capture_key = 0;

    bool prepared = false;
    bool capture_attempted = false;
    bool captured = false;
    bool capture_fallback = false;
    bool output_ready = false;
    bool last_replay_used_graph = false;
    int64_t eager_replay_count = 0;
    int64_t graph_replay_count = 0;
    std::string capture_failure;

#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> graph_stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
#endif
};

namespace {

constexpr int32_t kMaxCpuThreads = 8;
constexpr uint64_t kFnvOffsetBasis = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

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
    const auto current = at::get_num_threads();
    if (current > configured) {
        at::set_num_threads(configured);
    }
    TqexInitializeInteropThreadCapOnce();
    if (at::get_num_interop_threads() > kMaxCpuThreads) {
        throw std::runtime_error(
            "ATen inter-op thread pool exceeds the 8-thread TQEX grouped Top-N pipeline cap");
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

bool IsIntegerScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32 ||
           scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64;
}

at::ScalarType ToAtenScalarType(int32_t scalar_type) {
    if (scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32) {
        return at::kInt;
    }
    if (scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64) {
        return at::kLong;
    }
    throw std::invalid_argument(
        "grouped Top-N pipeline supports only INT32/INT64 columns");
}

void ValidatePhysicalRange(int32_t scalar_type, int64_t minimum,
                           int64_t maximum, const char *label) {
    if (!IsIntegerScalarType(scalar_type)) {
        throw std::invalid_argument(
            std::string(label) + " scalar type must be INT32 or INT64");
    }
    if (minimum > maximum) {
        throw std::invalid_argument(
            std::string(label) + " minimum exceeds maximum");
    }
    if (scalar_type == TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32 &&
        (minimum < std::numeric_limits<int32_t>::min() ||
         maximum > std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument(
            std::string(label) + " range exceeds INT32");
    }
}

unsigned __int128 RangeWidth(int64_t minimum, int64_t maximum) {
    return static_cast<unsigned __int128>(
               static_cast<__int128>(maximum) -
               static_cast<__int128>(minimum)) +
           1;
}

void ValidateSignedAccumulationRange(int64_t minimum, int64_t maximum,
                                     int64_t max_rows,
                                     const char *label) {
    const auto low = static_cast<__int128>(minimum) * max_rows;
    const auto high = static_cast<__int128>(maximum) * max_rows;
    if (low < std::numeric_limits<int64_t>::min() ||
        high > std::numeric_limits<int64_t>::max()) {
        throw std::overflow_error(
            std::string(label) +
            " planner-proven range cannot accumulate exactly in INT64");
    }
}

void ValidateSpec(const tqex_grouped_topn_pipeline_spec &spec) {
    if (spec.max_input_rows <= 0 ||
        spec.max_input_rows > TQEX_GROUPED_TOPN_PIPELINE_MAX_ROWS) {
        throw std::invalid_argument(
            "grouped Top-N pipeline max_input_rows must be in [1, 2097152]");
    }
    if (spec.limit <= 0 ||
        spec.limit > TQEX_GROUPED_TOPN_PIPELINE_MAX_LIMIT ||
        spec.offset != 0 || spec.order_descending != 1) {
        throw std::invalid_argument(
            "grouped Top-N pipeline requires COUNT DESC, LIMIT in [1,100], OFFSET 0");
    }
    for (size_t key = 0;
         key < TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT; ++key) {
        if (spec.key_slots[key] < 0) {
            throw std::invalid_argument(
                "grouped Top-N pipeline key slots must be non-negative");
        }
        ValidatePhysicalRange(
            spec.key_scalar_types[key], spec.key_min_values[key],
            spec.key_max_values[key], "group key");
    }
    if (spec.key_slots[0] == spec.key_slots[1]) {
        throw std::invalid_argument(
            "grouped Top-N pipeline key slots must be distinct");
    }
    if (spec.sum_slot < 0 || spec.avg_slot < 0) {
        throw std::invalid_argument(
            "grouped Top-N pipeline SUM/AVG slots must be non-negative");
    }
    ValidatePhysicalRange(spec.sum_scalar_type, spec.sum_min_value,
                          spec.sum_max_value, "SUM input");
    ValidatePhysicalRange(spec.avg_scalar_type, spec.avg_min_value,
                          spec.avg_max_value, "AVG input");
    ValidateSignedAccumulationRange(
        spec.sum_min_value, spec.sum_max_value, spec.max_input_rows,
        "SUM input");
    ValidateSignedAccumulationRange(
        spec.avg_min_value, spec.avg_max_value, spec.max_input_rows,
        "AVG input");

}

bool MixedRadixProductFits(const tqex_grouped_topn_pipeline_spec &spec) {
    const auto width0 = RangeWidth(spec.key_min_values[0],
                                   spec.key_max_values[0]);
    const auto width1 = RangeWidth(spec.key_min_values[1],
                                   spec.key_max_values[1]);
    const auto maximum = static_cast<unsigned __int128>(
        std::numeric_limits<int64_t>::max());
    return width0 > 0 && width1 > 0 && width0 <= maximum &&
           width1 <= maximum && width0 <= maximum / width1;
}

at::Tensor StableArgsort(const at::Tensor &values,
                         const at::Tensor &order) {
    if (order.numel() <= 1) {
        return order;
    }
    return order.index_select(
        0, at::argsort(values.index_select(0, order), true, -1, false));
}

const TqexBatchColumn &RequireColumn(
    const tqex_batch_state *batch, int32_t slot, int32_t scalar_type,
    const at::Device &device, const char *label) {
    if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
        throw std::out_of_range(
            std::string(label) + " slot is outside the resident batch");
    }
    const auto &column = batch->columns[static_cast<size_t>(slot)];
    if (column.scalar_type != scalar_type || !column.values.defined() ||
        column.values.scalar_type() != ToAtenScalarType(scalar_type) ||
        column.values.device() != device ||
        column.values.numel() != batch->row_count ||
        !column.validity.defined() ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.device() != device ||
        column.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            std::string(label) +
            " must be a matching resident INT32/INT64 column");
    }
    return column;
}

int64_t TensorPayloadBytes(const at::Tensor &tensor) {
    if (!tensor.defined()) {
        return 0;
    }
    const auto bytes = static_cast<__int128>(tensor.numel()) *
                       tensor.element_size();
    if (bytes > std::numeric_limits<int64_t>::max()) {
        throw std::overflow_error(
            "grouped Top-N resident payload exceeds INT64_MAX");
    }
    return static_cast<int64_t>(bytes);
}

int64_t ResidentPayloadBytes(
    const tqex_grouped_topn_pipeline_state &state) {
    __int128 bytes = 0;
    const auto add = [&](const at::Tensor &tensor) {
        bytes += TensorPayloadBytes(tensor);
    };
    // These aliases keep the source allocations alive even after the batch
    // descriptor is destroyed. Charge the entire backing storage, not just a
    // potentially smaller view. Aliases may be charged more than once: this is
    // a conservative admission charge rather than deduplicated physical usage.
    for (const auto &input :
         {state.key_inputs[0], state.key_inputs[1], state.sum_input,
          state.avg_input, state.selection_input}) {
        if (input.defined()) {
            bytes += static_cast<__int128>(input.storage().nbytes());
        }
    }
    add(state.selected_rows);
    add(state.dense_group_ids);
    for (const auto &key : state.dense_keys) {
        add(key);
    }
    add(state.value_lanes);
    add(state.scatter_ones);
    add(state.count_state);
    add(state.sum_state);
    add(state.top_ids);
    add(state.output);
    add(state.host_output);
    if (bytes > std::numeric_limits<int64_t>::max()) {
        throw std::overflow_error(
            "grouped Top-N resident payload exceeds INT64_MAX");
    }
    return static_cast<int64_t>(bytes);
}

#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t CapturedResidentPayloadBytes(
    const tqex_grouped_topn_pipeline_state &state) {
    if (!state.graph || c10::cuda::CUDACachingAllocator::name() != "native") {
        throw std::runtime_error(
            "grouped Top-N graph allocator accounting unavailable");
    }
    const auto pool = state.graph->pool();
    __int128 bytes = ResidentPayloadBytes(state);
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    for (const auto &segment : snapshot.segments) {
        if (segment.device == state.device.index() &&
            segment.owner_private_pool_id == pool) {
            // Include inactive blocks and allocator slack owned by this graph.
            // Adding to tensor payload can double-charge an output allocation;
            // it must never omit the retained private-pool reservation.
            bytes += static_cast<__int128>(segment.total_size);
        }
    }
    if (bytes > std::numeric_limits<int64_t>::max()) {
        throw std::overflow_error(
            "grouped Top-N captured resident payload exceeds INT64_MAX");
    }
    return static_cast<int64_t>(bytes);
}
#endif

void HashBytes(uint64_t &hash, const void *data, size_t size) {
    const auto *bytes = static_cast<const uint8_t *>(data);
    for (size_t index = 0; index < size; ++index) {
        hash ^= bytes[index];
        hash *= kFnvPrime;
    }
}

template <class T>
void HashValue(uint64_t &hash, const T &value) {
    HashBytes(hash, &value, sizeof(value));
}

void HashSpec(uint64_t &hash,
              const tqex_grouped_topn_pipeline_spec &spec) {
    for (size_t key = 0;
         key < TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT; ++key) {
        HashValue(hash, spec.key_slots[key]);
        HashValue(hash, spec.key_scalar_types[key]);
        HashValue(hash, spec.key_min_values[key]);
        HashValue(hash, spec.key_max_values[key]);
    }
    HashValue(hash, spec.sum_slot);
    HashValue(hash, spec.sum_scalar_type);
    HashValue(hash, spec.sum_min_value);
    HashValue(hash, spec.sum_max_value);
    HashValue(hash, spec.avg_slot);
    HashValue(hash, spec.avg_scalar_type);
    HashValue(hash, spec.avg_min_value);
    HashValue(hash, spec.avg_max_value);
    HashValue(hash, spec.max_input_rows);
    HashValue(hash, spec.limit);
    HashValue(hash, spec.offset);
    HashValue(hash, spec.order_descending);
}

uint64_t CaptureKey(const tqex_grouped_topn_pipeline_state &state,
                    const tqex_batch_state *batch) {
    auto hash = kFnvOffsetBasis;
    HashSpec(hash, state.spec);
    HashValue(hash, state.device_index);
    HashValue(hash, state.row_count);
    HashValue(hash, state.selected_row_count);
    HashValue(hash, state.active_group_count);
    HashValue(hash, state.output_row_count);
    const auto batch_identity = reinterpret_cast<uintptr_t>(batch);
    HashValue(hash, batch_identity);
    for (const auto &key : state.key_inputs) {
        const auto address = reinterpret_cast<uintptr_t>(key.data_ptr());
        HashValue(hash, address);
    }
    for (const auto *tensor :
         {&state.sum_input, &state.avg_input, &state.selection_input}) {
        const auto address =
            reinterpret_cast<uintptr_t>(tensor->data_ptr());
        HashValue(hash, address);
    }
    return hash == 0 ? 1 : hash;
}

void ValidateSelectedRange(const at::Tensor &values, int64_t minimum,
                           int64_t maximum, const char *label) {
    if (values.numel() == 0) {
        return;
    }
    auto violation = values.lt(minimum).logical_or(values.gt(maximum));
    if (violation.any().item<bool>()) {
        throw std::out_of_range(
            std::string(label) +
            " selected value is outside its planner-proven range");
    }
}

void PrepareState(tqex_grouped_topn_pipeline_state *state,
                  const tqex_batch_state *batch) {
    if (state->prepared) {
        throw std::invalid_argument(
            "grouped Top-N pipeline state is already prepared");
    }
    if (!batch || batch->device != state->device || batch->row_count < 0 ||
        batch->row_count > state->spec.max_input_rows ||
        !batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != state->device ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "grouped Top-N pipeline resident batch shape/device/selection is invalid");
    }

    std::array<const TqexBatchColumn *,
               TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT>
        key_columns {};
    for (size_t key = 0;
         key < TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT; ++key) {
        key_columns[key] = &RequireColumn(
            batch, state->spec.key_slots[key],
            state->spec.key_scalar_types[key], state->device, "group key");
    }
    const auto &sum_column = RequireColumn(
        batch, state->spec.sum_slot, state->spec.sum_scalar_type,
        state->device, "SUM input");
    const auto &avg_column = RequireColumn(
        batch, state->spec.avg_slot, state->spec.avg_scalar_type,
        state->device, "AVG input");

    for (const auto *column :
         {key_columns[0], key_columns[1], &sum_column, &avg_column}) {
        if (batch->row_count > 0 &&
            !column->validity.all().item<bool>()) {
            throw std::invalid_argument(
                "grouped Top-N pipeline MVP requires non-NULL key/SUM/AVG columns");
        }
    }

    state->row_count = batch->row_count;
    state->selection_input = batch->selection;
    state->selected_rows =
        batch->selection.nonzero().reshape({-1}).to(at::kLong).contiguous();
    state->selected_row_count = state->selected_rows.numel();

    std::array<at::Tensor, TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT>
        selected_keys;
    for (size_t key = 0;
         key < TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT; ++key) {
        state->key_inputs[key] = key_columns[key]->values;
        selected_keys[key] = key_columns[key]
                                 ->values.to(at::kLong)
                                 .index_select(0, state->selected_rows)
                                 .contiguous();
        ValidateSelectedRange(
            selected_keys[key], state->spec.key_min_values[key],
            state->spec.key_max_values[key], "group key");
    }
    state->sum_input = sum_column.values;
    state->avg_input = avg_column.values;
    auto selected_sum = sum_column.values.to(at::kLong)
                            .index_select(0, state->selected_rows)
                            .contiguous();
    auto selected_avg = avg_column.values.to(at::kLong)
                            .index_select(0, state->selected_rows)
                            .contiguous();
    ValidateSelectedRange(selected_sum, state->spec.sum_min_value,
                          state->spec.sum_max_value, "SUM input");
    ValidateSelectedRange(selected_avg, state->spec.avg_min_value,
                          state->spec.avg_max_value, "AVG input");

    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (state->selected_row_count == 0) {
        state->dense_group_ids = at::empty({0}, long_options);
        state->dense_keys[0] = at::empty({0}, long_options);
        state->dense_keys[1] = at::empty({0}, long_options);
        state->active_group_count = 0;
    } else {
        auto order = at::arange(state->selected_row_count, long_options);
        at::Tensor first_ordered_key;
        at::Tensor second_ordered_key;
        if (MixedRadixProductFits(state->spec)) {
            const auto width0 = static_cast<int64_t>(RangeWidth(
                state->spec.key_min_values[0],
                state->spec.key_max_values[0]));
            auto packed =
                (selected_keys[0] - state->spec.key_min_values[0]) +
                (selected_keys[1] - state->spec.key_min_values[1]) *
                    width0;
            order = at::argsort(packed, true, -1, false);
            first_ordered_key = packed.index_select(0, order);
        } else {
            order = StableArgsort(selected_keys[1], order);
            order = StableArgsort(selected_keys[0], order);
            first_ordered_key = selected_keys[0].index_select(0, order);
            second_ordered_key = selected_keys[1].index_select(0, order);
        }
        auto boundary = at::ones(
            {state->selected_row_count},
            at::TensorOptions().dtype(at::kBool).device(state->device));
        if (state->selected_row_count > 1) {
            auto adjacent_differ =
                first_ordered_key
                    .narrow(0, 1, state->selected_row_count - 1)
                    .ne(first_ordered_key.narrow(
                        0, 0, state->selected_row_count - 1));
            if (second_ordered_key.defined()) {
                adjacent_differ |=
                    second_ordered_key
                        .narrow(0, 1, state->selected_row_count - 1)
                        .ne(second_ordered_key.narrow(
                            0, 0, state->selected_row_count - 1));
            }
            boundary.narrow(0, 1, state->selected_row_count - 1)
                .copy_(adjacent_differ);
        }
        auto sorted_group_ids =
            at::cumsum(boundary.to(at::kLong), 0) - 1;
        state->dense_group_ids = at::empty(
            {state->selected_row_count}, long_options);
        state->dense_group_ids.index_copy_(0, order, sorted_group_ids);
        auto representative_positions =
            boundary.nonzero().reshape({-1}).to(at::kLong);
        auto representatives =
            order.index_select(0, representative_positions);
        state->active_group_count = representatives.numel();
        for (size_t key = 0;
             key < TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT; ++key) {
            state->dense_keys[key] = selected_keys[key]
                                         .index_select(0, representatives)
                                         .contiguous();
        }
    }

    state->value_lanes =
        at::stack({std::move(selected_sum), std::move(selected_avg)}, 0)
            .contiguous();
    state->scatter_ones =
        at::ones({state->selected_row_count}, long_options);
    state->count_state =
        at::zeros({state->active_group_count}, long_options);
    state->sum_state =
        at::zeros({2, state->active_group_count}, long_options);
    state->output_row_count =
        std::min(state->spec.limit, state->active_group_count);
    state->top_ids = at::empty({state->output_row_count}, long_options);
    state->output = at::empty(
        {static_cast<int64_t>(
             TQEX_GROUPED_TOPN_PIPELINE_OUTPUT_FIELD_COUNT),
         state->output_row_count},
        long_options);
    if (state->device.is_cuda()) {
        state->host_output = at::empty(
            state->output.sizes(),
            at::TensorOptions()
                .dtype(at::kLong)
                .device(at::kCPU)
                .pinned_memory(true));
    }

    state->resident_payload_bytes = ResidentPayloadBytes(*state);
    state->capture_key = CaptureKey(*state, batch);
    state->prepared = true;

#if defined(TQEX_HAS_CUDA_GRAPH)
    if (state->device.is_cuda()) {
        c10::cuda::CUDAGuard device_guard(state->device_index);
        c10::cuda::getCurrentCUDAStream(state->device_index).synchronize();
        state->graph_stream =
            c10::cuda::getStreamFromPool(false, state->device_index);
    }
#endif
}

// Fixed-shape replay body. No host readback, data-dependent allocation, or
// data-dependent branch is allowed here.
void ReplayOperations(tqex_grouped_topn_pipeline_state *state) {
    state->count_state.zero_();
    state->sum_state.zero_();
    if (state->selected_row_count > 0) {
        state->count_state.scatter_add_(
            0, state->dense_group_ids, state->scatter_ones);
        auto lane_indices = state->dense_group_ids.unsqueeze(0).expand(
            {2, state->selected_row_count});
        state->sum_state.scatter_add_(
            1, lane_indices, state->value_lanes);
    }
    if (state->output_row_count == 0) {
        return;
    }

    auto output_count = state->output.select(0, 2);
    at::topk_out(output_count, state->top_ids, state->count_state,
                 state->output_row_count, 0, true, true);
    auto output_key0 = state->output.select(0, 0);
    auto output_key1 = state->output.select(0, 1);
    auto output_sum = state->output.select(0, 3);
    auto output_avg_sum = state->output.select(0, 4);
    at::index_select_out(output_key0, state->dense_keys[0], 0,
                         state->top_ids);
    at::index_select_out(output_key1, state->dense_keys[1], 0,
                         state->top_ids);
    at::index_select_out(output_sum, state->sum_state.select(0, 0), 0,
                         state->top_ids);
    at::index_select_out(output_avg_sum, state->sum_state.select(0, 1), 0,
                         state->top_ids);
    state->output.select(0, 5).copy_(output_count);
}

void ReplayEager(tqex_grouped_topn_pipeline_state *state) {
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (state->device.is_cuda() && state->graph_stream) {
        c10::cuda::CUDAGuard device_guard(state->device_index);
        c10::cuda::CUDAStreamGuard stream_guard(*state->graph_stream);
        ReplayOperations(state);
        return;
    }
#endif
    ReplayOperations(state);
}

#if defined(TQEX_HAS_CUDA_GRAPH)
void CaptureGraph(tqex_grouped_topn_pipeline_state *state) {
    if (!state->device.is_cuda() || !state->graph_stream) {
        throw std::runtime_error(
            "CUDA Graph capture requires a CUDA pipeline state");
    }
    c10::cuda::CUDAGuard device_guard(state->device_index);
    c10::cuda::CUDAStreamGuard stream_guard(*state->graph_stream);

    // Warm every ATen/CUB path and its allocator workspace before capture.
    ReplayOperations(state);
    state->graph_stream->synchronize();

    state->graph = std::make_unique<at::cuda::CUDAGraph>();
    bool capture_started = false;
    try {
        state->graph->capture_begin();
        capture_started = true;
        ReplayOperations(state);
        state->graph->capture_end();
        capture_started = false;
    } catch (...) {
        if (capture_started) {
            try {
                state->graph->capture_end();
            } catch (...) {
            }
        }
        try {
            state->graph->reset();
        } catch (...) {
        }
        state->graph.reset();
        throw;
    }
}
#endif

void ReplayState(tqex_grouped_topn_pipeline_state *state) {
    if (!state->prepared) {
        throw std::invalid_argument(
            "grouped Top-N pipeline state must be prepared before replay");
    }
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (state->captured && state->graph && state->graph_stream) {
        c10::cuda::CUDAGuard device_guard(state->device_index);
        c10::cuda::CUDAStreamGuard stream_guard(*state->graph_stream);
        state->graph->replay();
        state->last_replay_used_graph = true;
        ++state->graph_replay_count;
        state->output_ready = true;
        return;
    }
#endif
    ReplayEager(state);
    state->last_replay_used_graph = false;
    ++state->eager_replay_count;
    state->output_ready = true;
}

at::Tensor ExportToCpu(tqex_grouped_topn_pipeline_state *state) {
    if (!state->device.is_cuda()) {
        return state->output;
    }
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (!state->graph_stream || !state->host_output.defined()) {
        throw std::runtime_error(
            "CUDA grouped Top-N pipeline export storage is unavailable");
    }
    c10::cuda::CUDAGuard device_guard(state->device_index);
    c10::cuda::CUDAStreamGuard stream_guard(*state->graph_stream);
    state->host_output.copy_(state->output, true);
    state->graph_stream->synchronize();
    return state->host_output;
#else
    throw std::runtime_error(
        "CUDA grouped Top-N pipeline was built without CUDA Graph support");
#endif
}

} // namespace

extern "C" uint32_t tqex_grouped_topn_pipeline_c_api_version(void) {
    return TQEX_GROUPED_TOPN_PIPELINE_C_API_VERSION;
}

extern "C" int32_t tqex_grouped_topn_pipeline_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        EnsureCpuThreadCap();
        const auto device = ResolveDevice(device_index);
        auto probe = at::ones(
            {1}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe.sum().item<int64_t>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped Top-N pipeline backend error");
        return 0;
    }
}

extern "C" int32_t tqex_grouped_topn_pipeline_state_create(
    const tqex_grouped_topn_pipeline_spec *spec, int32_t device_index,
    tqex_grouped_topn_pipeline_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!spec || !state) {
            throw std::invalid_argument(
                "grouped Top-N pipeline spec and state output must not be null");
        }
        EnsureCpuThreadCap();
        ValidateSpec(*spec);
        auto created = std::make_unique<tqex_grouped_topn_pipeline_state>(
            *spec, ResolveDevice(device_index), device_index);
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped Top-N pipeline creation error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_topn_pipeline_state_prepare_batch(
    tqex_grouped_topn_pipeline_state *state, const tqex_batch_state *batch,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument(
                "grouped Top-N pipeline state must not be null");
        }
        EnsureCpuThreadCap();
        PrepareState(state, batch);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped Top-N pipeline prepare error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_topn_pipeline_state_capture(
    tqex_grouped_topn_pipeline_state *state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || !state->prepared) {
            throw std::invalid_argument(
                "grouped Top-N pipeline state must be prepared before capture");
        }
        if (state->capture_attempted) {
            throw std::invalid_argument(
                "grouped Top-N pipeline capture may be attempted only once");
        }
        state->capture_attempted = true;
        if (!state->device.is_cuda() || state->output_row_count == 0) {
            state->capture_fallback = true;
            state->capture_failure = state->device.is_cuda()
                                         ? "empty output window"
                                         : "CPU eager state";
            ReplayEager(state);
            state->output_ready = true;
            return 0;
        }
#if defined(TQEX_HAS_CUDA_GRAPH)
        try {
            const auto *inject_failure = std::getenv(
                "TQEX_TEST_GROUPED_TOPN_PIPELINE_CAPTURE_FAIL");
            if (inject_failure && inject_failure[0] == '1' &&
                inject_failure[1] == '\0') {
                throw std::runtime_error(
                    "injected grouped Top-N CUDA Graph capture failure");
            }
            CaptureGraph(state);
            const auto *inject_accounting_failure = std::getenv(
                "TQEX_TEST_GROUPED_TOPN_PIPELINE_ACCOUNTING_FAIL");
            if (inject_accounting_failure && inject_accounting_failure[0] == '1' &&
                inject_accounting_failure[1] == '\0') {
                throw std::runtime_error(
                    "injected grouped Top-N allocator accounting failure");
            }
            state->resident_payload_bytes = CapturedResidentPayloadBytes(*state);
            state->captured = true;
            state->capture_fallback = false;
            state->output_ready = true;
        } catch (const std::exception &exception) {
            // A successfully captured graph whose accounting failed must not
            // retain an uncharged private pool behind the eager fallback.
            if (state->graph) {
                state->graph->reset();
                state->graph.reset();
            }
            state->captured = false;
            state->capture_fallback = true;
            state->capture_failure = ExceptionMessage(exception);
            ReplayEager(state);
            state->output_ready = true;
        }
#else
        state->capture_fallback = true;
        state->capture_failure =
            "LibTorch backend was built without CUDA Graph support";
        ReplayEager(state);
        state->output_ready = true;
#endif
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped Top-N pipeline capture error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_topn_pipeline_state_replay(
    tqex_grouped_topn_pipeline_state *state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument(
                "grouped Top-N pipeline state must not be null");
        }
        EnsureCpuThreadCap();
        ReplayState(state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped Top-N pipeline replay error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_topn_pipeline_state_export(
    tqex_grouped_topn_pipeline_state *state,
    tqex_grouped_topn_pipeline_row *rows, int64_t capacity,
    int64_t *written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    try {
        if (!state || !written || !state->prepared ||
            !state->output_ready) {
            throw std::invalid_argument(
                "grouped Top-N pipeline export requires a replayed state and written output");
        }
        if (capacity < state->output_row_count ||
            (state->output_row_count > 0 && !rows)) {
            throw std::invalid_argument(
                "grouped Top-N pipeline export capacity is too small");
        }
        auto host = ExportToCpu(state).contiguous();
        const auto *values = host.data_ptr<int64_t>();
        const auto stride = state->output_row_count;
        for (int64_t row = 0; row < state->output_row_count; ++row) {
            auto &result = rows[row];
            result.key0 = values[row];
            result.key1 = values[stride + row];
            result.count = values[2 * stride + row];
            result.sum = values[3 * stride + row];
            result.avg_sum = values[4 * stride + row];
            result.avg_count = values[5 * stride + row];
            if (result.avg_count <= 0) {
                throw std::runtime_error(
                    "grouped Top-N pipeline produced an empty AVG group");
            }
            result.avg_value = static_cast<double>(
                static_cast<long double>(result.avg_sum) /
                static_cast<long double>(result.avg_count));
        }
        *written = state->output_row_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped Top-N pipeline export error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_topn_pipeline_state_metrics(
    const tqex_grouped_topn_pipeline_state *state,
    tqex_grouped_topn_pipeline_metrics *metrics, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || !metrics) {
            throw std::invalid_argument(
                "grouped Top-N pipeline state and metrics output must not be null");
        }
        *metrics = {};
        metrics->prepared = state->prepared ? 1 : 0;
        metrics->capture_attempted = state->capture_attempted ? 1 : 0;
        metrics->captured = state->captured ? 1 : 0;
        metrics->capture_fallback = state->capture_fallback ? 1 : 0;
        metrics->last_replay_used_graph =
            state->last_replay_used_graph ? 1 : 0;
        metrics->row_count = state->row_count;
        metrics->selected_row_count = state->selected_row_count;
        metrics->active_group_count = state->active_group_count;
        metrics->output_row_count = state->output_row_count;
        metrics->eager_replay_count = state->eager_replay_count;
        metrics->graph_replay_count = state->graph_replay_count;
        metrics->resident_payload_bytes = state->resident_payload_bytes;
        metrics->capture_key = state->capture_key;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped Top-N pipeline metrics error");
        return 1;
    }
}

extern "C" void tqex_grouped_topn_pipeline_state_destroy(
    tqex_grouped_topn_pipeline_state *state) {
    delete state;
}
