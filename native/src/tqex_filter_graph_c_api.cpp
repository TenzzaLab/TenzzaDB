// SPDX-License-Identifier: Apache-2.0
#include "tqex_filter_graph_c_api.h"
#include "tqex_filter_graph_internal.hpp"
#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>
#if defined(TQEX_HAS_CUDA_GRAPH)
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

static_assert(sizeof(tqex_filter_graph_metrics) == 80, "filter graph v1 metrics size differs");

namespace {

void Require(bool condition, const char *reason) {
    if (!condition) throw std::invalid_argument(reason);
}
void Admit(bool condition, const char *reason) {
    if (!condition) throw TqexFilterGraphAdmissionMiss(reason);
}
int64_t Bytes(__int128 bytes) {
    Require(bytes >= 0 && bytes <= std::numeric_limits<int64_t>::max(), "FILTER_GRAPH_BYTE_OVERFLOW");
    return static_cast<int64_t>(bytes);
}
void Error(char *output, size_t capacity, const char *message) {
    if (!output || !capacity) return;
    const auto count = std::min(capacity - 1, std::strlen(message));
    std::memcpy(output, message, count);
    output[count] = 0;
}
template <class FN> int32_t Checked(char *error, size_t capacity, FN function) {
    Error(error, capacity, "");
    try { function(); return 0; }
    catch (const TqexFilterGraphAdmissionMiss &ex) { Error(error, capacity, ex.what()); return 2; }
    catch (const std::exception &ex) { Error(error, capacity, ex.what()); return 1; }
    catch (...) { Error(error, capacity, "FILTER_GRAPH_UNKNOWN_ERROR"); return 1; }
}

int64_t BuildEstimate(const TqexFilterGraphCompiled &compiled, int64_t rows) {
    Admit(rows >= 0 && rows <= TQEX_FILTER_GRAPH_MAX_ROWS, "FILTER_GRAPH_ROW_LIMIT");
    // Includes every node mask, comparison temporaries, fixed masks and the
    // bounded IN expansion. Actual graph-pool segments are measured separately.
    return Bytes(1048576 + static_cast<__int128>(rows) *
        (2 * compiled.clause_count + 2 * compiled.in_value_count + 8) +
        compiled.literal_storage_bytes);
}

struct TensorIdentity {
    explicit TensorIdentity(const at::Tensor &tensor)
        : owner(tensor), impl(tensor.unsafeGetTensorImpl()),
          storage(tensor.storage().unsafeGetStorageImpl()), data(tensor.const_data_ptr()),
          offset(tensor.storage_offset()), sizes(tensor.sizes().vec()), strides(tensor.strides().vec()),
          dtype(tensor.scalar_type()), device(tensor.device()), layout(tensor.layout()) {}
    bool Matches(const at::Tensor &tensor) const {
        return tensor.defined() && tensor.unsafeGetTensorImpl() == impl &&
               tensor.storage().unsafeGetStorageImpl() == storage && tensor.const_data_ptr() == data &&
               tensor.storage_offset() == offset && tensor.sizes().equals(sizes) &&
               tensor.strides().equals(strides) && tensor.scalar_type() == dtype &&
               tensor.device() == device && tensor.layout() == layout;
    }
    at::Tensor owner;
    const void *impl;
    const void *storage;
    const void *data;
    int64_t offset;
    std::vector<int64_t> sizes, strides;
    at::ScalarType dtype;
    at::Device device;
    at::Layout layout;
};

void ValidateBatch(const tqex_batch_state *batch, const int32_t *slots, int64_t count) {
    Require(batch && slots && count > 0 && count <= TQEX_FILTER_GRAPH_MAX_CLAUSES,
            "FILTER_GRAPH_INVALID_BINDING");
    Require(batch->device_index == (batch->device.is_cuda() ? batch->device.index() : -1),
            "FILTER_GRAPH_INVALID_DEVICE_INDEX");
    Admit(batch->row_count > 0 && batch->row_count <= TQEX_FILTER_GRAPH_MAX_ROWS,
          "FILTER_GRAPH_ROW_LIMIT");
    const auto valid_tensor = [&](const at::Tensor &tensor) {
        return tensor.defined() && tensor.layout() == at::kStrided && tensor.dim() == 1 &&
               tensor.numel() == batch->row_count && tensor.device() == batch->device &&
               tensor.is_contiguous();
    };
    Require(valid_tensor(batch->selection) && batch->selection.scalar_type() == at::kBool,
            "FILTER_GRAPH_INVALID_SELECTION");
    for (int64_t index = 0; index < count; ++index) {
        Require(slots[index] >= 0 && static_cast<size_t>(slots[index]) < batch->columns.size(),
                "FILTER_GRAPH_INVALID_SLOT");
        const auto &column = batch->columns[slots[index]];
        Require(valid_tensor(column.values) && valid_tensor(column.validity) &&
                column.validity.scalar_type() == at::kBool, "FILTER_GRAPH_INVALID_SOURCE_LAYOUT");
        Admit(column.scalar_type == TQEX_BATCH_SCALAR_INT32 ||
              column.scalar_type == TQEX_BATCH_SCALAR_INT64 ||
              column.scalar_type == TQEX_BATCH_SCALAR_FLOAT32 ||
              column.scalar_type == TQEX_BATCH_SCALAR_FLOAT64,
              "FILTER_GRAPH_UNSUPPORTED_SOURCE_TYPE");
        const auto expected_type = column.scalar_type == TQEX_BATCH_SCALAR_INT32 ? at::kInt :
            column.scalar_type == TQEX_BATCH_SCALAR_INT64 ? at::kLong :
            column.scalar_type == TQEX_BATCH_SCALAR_FLOAT32 ? at::kFloat : at::kDouble;
        Require(column.values.scalar_type() == expected_type, "FILTER_GRAPH_SOURCE_TYPE_MISMATCH");
    }
}

} // namespace

struct tqex_filter_graph_state {
    TqexFilterGraphCompiled compiled;
    std::unique_ptr<tqex_batch_state> view;
    std::vector<int32_t> slots;
    std::vector<int32_t> scalar_types;
    std::vector<TensorIdentity> values, validity;
    at::Tensor input_mask, output_mask;
    uint64_t snapshot_id = 0;
    tqex_filter_graph_metrics metrics {};
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::unique_ptr<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
#endif
    ~tqex_filter_graph_state() {
#if defined(TQEX_HAS_CUDA_GRAPH)
        // Replay can still be reading the borrowed selection or writing the
        // caller mask. Finish before releasing graph/input/literal owners.
        if (stream) { try { stream->synchronize(); } catch (...) {} }
        // Fixed masks and view are allocated outside capture. No tensor from
        // the private graph pool is stored in caller state or this view.
        view.reset();
        output_mask = at::Tensor();
        input_mask = at::Tensor();
        graph.reset();
#endif
    }
};

namespace {

#if defined(TQEX_HAS_CUDA_GRAPH)
void Evaluate(tqex_filter_graph_state &state) {
    std::vector<at::Tensor> values, validity;
    for (const auto &column : state.view->columns) {
        values.push_back(column.values);
        validity.push_back(column.validity);
    }
    auto predicate = TqexEvaluateFilterForGraph(state.compiled, values, validity);
    at::logical_and_out(state.output_mask, state.input_mask, predicate);
}

int64_t PoolBytes(const tqex_filter_graph_state &state) {
    Admit(c10::cuda::CUDACachingAllocator::name() == "native", "FILTER_GRAPH_ALLOCATOR_UNSUPPORTED");
    const auto pool = state.graph->pool();
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    __int128 bytes = 0;
    for (const auto &segment : snapshot.segments) {
        if (segment.device == state.compiled.device.index() && segment.owner_private_pool_id == pool)
            bytes += segment.total_size;
    }
    return Bytes(bytes);
}

void Capture(tqex_filter_graph_state &state, int64_t budget) {
    c10::cuda::CUDAGuard device_guard(state.compiled.device);
    const auto caller = c10::cuda::getCurrentCUDAStream(state.compiled.device.index());
    at::cuda::CUDAEvent ready;
    ready.record(caller);
    ready.block(*state.stream);
    c10::cuda::CUDAStreamGuard stream_guard(*state.stream);
    state.input_mask.fill_(true);
    Evaluate(state);
    state.stream->synchronize();
    state.graph = std::make_unique<at::cuda::CUDAGraph>();
    bool capturing = false;
    try {
        state.graph->capture_begin();
        capturing = true;
        Evaluate(state);
        state.graph->capture_end();
        capturing = false;
        state.metrics.private_pool_bytes = PoolBytes(state);
        state.metrics.reserved_bytes = Bytes(static_cast<__int128>(state.metrics.fixed_mask_bytes) +
            state.metrics.retained_source_bytes + state.metrics.private_pool_bytes);
        Admit(state.metrics.reserved_bytes <= budget, "FILTER_GRAPH_RESIDENT_BUDGET");
        state.metrics.captured = 1;
    } catch (...) {
        // Evaluate's temporary predicate tensors have unwound before this
        // handler, so no live graph-pool tensors outlast the discarded graph.
        if (capturing) { try { state.graph->capture_end(); } catch (...) {} }
        state.graph.reset();
        throw;
    }
}
#endif

} // namespace

extern "C" uint32_t tqex_filter_graph_c_api_version(void) { return TQEX_FILTER_GRAPH_C_API_VERSION; }

extern "C" int32_t tqex_filter_graph_estimate(const tqex_filter_state *filter, int64_t rows,
    int64_t *fixed_masks, int64_t *build_bytes, char *error, size_t capacity) {
    if (fixed_masks) *fixed_masks = 0;
    if (build_bytes) *build_bytes = 0;
    return Checked(error, capacity, [&] {
        Require(fixed_masks && build_bytes, "FILTER_GRAPH_INVALID_ESTIMATE_OUTPUT");
        const auto compiled = TqexCloneFilterForGraph(filter);
        const auto estimate = BuildEstimate(compiled, rows);
        *fixed_masks = Bytes(static_cast<__int128>(rows) * 2);
        *build_bytes = estimate;
    });
}

extern "C" int32_t tqex_filter_graph_create(const tqex_filter_state *filter,
    const tqex_batch_state *batch, const int32_t *slots, int64_t count, uint64_t snapshot,
    int64_t budget, tqex_filter_graph_state **result, char *error, size_t capacity) {
    if (result) *result = nullptr;
    return Checked(error, capacity, [&] {
        Require(result && snapshot && budget >= 0, "FILTER_GRAPH_INVALID_CREATE_ARGUMENT");
        ValidateBatch(batch, slots, count);
        auto compiled = TqexCloneFilterForGraph(filter);
        Require(compiled.device == batch->device, "FILTER_GRAPH_DEVICE_MISMATCH");
        const auto estimate = BuildEstimate(compiled, batch->row_count);
        __int128 retained = compiled.literal_storage_bytes;
        for (int64_t index = 0; index < count; ++index) {
            const auto &column = batch->columns[slots[index]];
            retained += column.values.storage().nbytes();
            retained += column.validity.storage().nbytes();
        }
        // Source aliases are a conservative additional charge. Estimate does
        // not include these because it has no source batch parameter.
        const auto source_bytes = Bytes(retained);
        Admit(Bytes(static_cast<__int128>(estimate) + source_bytes) <= budget,
              "FILTER_GRAPH_BUILD_BUDGET");
        Admit(batch->device.is_cuda(), "FILTER_GRAPH_CUDA_REQUIRED");
#if !defined(TQEX_HAS_CUDA_GRAPH)
        throw TqexFilterGraphAdmissionMiss("FILTER_GRAPH_CAPABILITY_UNAVAILABLE");
#else
        c10::cuda::CUDAGuard device_guard(batch->device);
        auto state = std::make_unique<tqex_filter_graph_state>();
        state->compiled = std::move(compiled);
        state->snapshot_id = snapshot;
        state->slots.assign(slots, slots + count);
        state->view = std::make_unique<tqex_batch_state>(batch->row_count, batch->device_index, batch->device);
        for (int64_t index = 0; index < count; ++index) {
            const auto &column = batch->columns[slots[index]];
            TqexBatchColumn raw_column;
            raw_column.scalar_type = column.scalar_type;
            raw_column.values = column.values;
            raw_column.validity = column.validity;
            state->view->columns.push_back(std::move(raw_column));
            state->values.emplace_back(column.values);
            state->validity.emplace_back(column.validity);
            state->scalar_types.push_back(column.scalar_type);
        }
        state->input_mask = at::empty({batch->row_count}, batch->selection.options());
        state->output_mask = at::empty_like(state->input_mask);
        state->view->selection = state->input_mask;
        state->view->selection_pristine = false;
        state->stream = std::make_unique<c10::cuda::CUDAStream>(
            c10::cuda::getStreamFromPool(false, batch->device.index()));
        state->metrics = {sizeof(tqex_filter_graph_metrics), TQEX_FILTER_GRAPH_C_API_VERSION,
            0, 0, batch->row_count, state->compiled.clause_count, 0,
            Bytes(static_cast<__int128>(batch->row_count) * 2), source_bytes, 0, 0, estimate};
        try { Capture(*state, budget); }
        catch (const std::exception &ex) {
            throw TqexFilterGraphAdmissionMiss(std::string("FILTER_GRAPH_CAPTURE_UNAVAILABLE: ") + ex.what());
        }
        *result = state.release();
#endif
    });
}

extern "C" int32_t tqex_filter_graph_replay(tqex_filter_graph_state *state,
    const tqex_filter_state *filter, tqex_batch_state *batch, const int32_t *slots,
    int64_t count, uint64_t snapshot, char *error, size_t capacity) {
    return Checked(error, capacity, [&] {
        Require(state && state->metrics.captured && filter && snapshot, "FILTER_GRAPH_INVALID_REPLAY_ARGUMENT");
        Require(state->metrics.replay_count < std::numeric_limits<int64_t>::max(),
                "FILTER_GRAPH_REPLAY_COUNT_OVERFLOW");
        ValidateBatch(batch, slots, count);
        Admit(snapshot == state->snapshot_id && batch->row_count == state->metrics.row_count &&
              batch->device == state->compiled.device &&
              TqexFilterGraphMatchesProgram(state->compiled, filter) &&
              state->slots.size() == static_cast<size_t>(count), "FILTER_GRAPH_PROGRAM_OR_SNAPSHOT_MISMATCH");
        for (int64_t index = 0; index < count; ++index) {
            const auto &column = batch->columns[slots[index]];
            Admit(slots[index] == state->slots[index] && column.scalar_type == state->scalar_types[index] &&
                  state->values[index].Matches(column.values) && state->validity[index].Matches(column.validity),
                  "FILTER_GRAPH_SOURCE_MISMATCH");
        }
#if defined(TQEX_HAS_CUDA_GRAPH)
        c10::cuda::CUDAGuard device_guard(batch->device);
        const auto caller = c10::cuda::getCurrentCUDAStream(batch->device.index());
        at::cuda::CUDAEvent ready;
        ready.record(caller);
        ready.block(*state->stream);
        c10::cuda::CUDAStreamGuard stream_guard(*state->stream);
        state->input_mask.copy_(batch->selection);
        state->graph->replay();
        // Never hand graph-owned output storage to the caller. Its reset and
        // subsequent predicates may mutate or replace this selection freely.
        batch->selection_pristine = false;
        batch->selection.copy_(state->output_mask);
        at::cuda::CUDAEvent finished;
        finished.record(*state->stream);
        finished.block(caller);
        state->metrics.last_replay_used_graph = 1;
        ++state->metrics.replay_count;
#else
        throw TqexFilterGraphAdmissionMiss("FILTER_GRAPH_CAPABILITY_UNAVAILABLE");
#endif
    });
}

extern "C" int32_t tqex_filter_graph_get_metrics(const tqex_filter_graph_state *state,
    tqex_filter_graph_metrics *metrics, size_t metadata_capacity, char *error, size_t capacity) {
    return Checked(error, capacity, [&] {
        Require(state && metrics && metadata_capacity >= sizeof(*metrics), "FILTER_GRAPH_INVALID_METRICS_OUTPUT");
        *metrics = state->metrics;
    });
}
extern "C" void tqex_filter_graph_destroy(tqex_filter_graph_state *state) { delete state; }
