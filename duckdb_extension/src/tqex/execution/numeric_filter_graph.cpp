// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/numeric_filter_graph.hpp"

#include "duckdb/common/dl.hpp"
#include "tqex/native_aggregate_backend.hpp"

#include <array>
#include <memory>
#include <utility>

namespace duckdb {
namespace tqex {

static_assert(sizeof(tqex_filter_graph_metrics) == 80, "filter graph v1 metrics size differs");

namespace {

struct NumericFilterGraphFunctions {
    decltype(&tqex_filter_graph_estimate) estimate = nullptr;
    decltype(&tqex_filter_graph_create) create = nullptr;
    decltype(&tqex_filter_graph_replay) replay = nullptr;
    decltype(&tqex_filter_graph_get_metrics) metrics = nullptr;
    decltype(&tqex_filter_graph_destroy) destroy = nullptr;

    bool Load(void *handle, string &error) {
        const auto version = reinterpret_cast<decltype(&tqex_filter_graph_c_api_version)>(
            dlsym(handle, "tqex_filter_graph_c_api_version"));
        estimate = reinterpret_cast<decltype(estimate)>(dlsym(handle, "tqex_filter_graph_estimate"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_filter_graph_create"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_filter_graph_replay"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_filter_graph_get_metrics"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_filter_graph_destroy"));
        if (!version || version() != TQEX_FILTER_GRAPH_C_API_VERSION ||
            !estimate || !create || !replay || !metrics || !destroy) {
            error = "FILTER_GRAPH_CAPABILITY_UNAVAILABLE";
            return false;
        }
        return true;
    }
};

bool ValidMetrics(const tqex_filter_graph_metrics &metrics, int64_t budget) {
    return metrics.struct_size == sizeof(metrics) &&
           metrics.abi_version == TQEX_FILTER_GRAPH_C_API_VERSION && metrics.captured == 1 &&
           (metrics.last_replay_used_graph == 0 || metrics.last_replay_used_graph == 1) &&
           metrics.row_count > 0 && metrics.row_count <= TQEX_FILTER_GRAPH_MAX_ROWS &&
           metrics.clause_count > 0 && metrics.clause_count <= TQEX_FILTER_GRAPH_MAX_CLAUSES &&
           metrics.replay_count >= 0 &&
           (!metrics.last_replay_used_graph || metrics.replay_count > 0) &&
           metrics.fixed_mask_bytes == metrics.row_count * 2 &&
           metrics.retained_source_bytes >= 0 && metrics.private_pool_bytes >= 0 &&
           metrics.reserved_bytes >= 0 && metrics.reserved_bytes <= budget &&
           static_cast<__int128>(metrics.fixed_mask_bytes) + metrics.retained_source_bytes +
               metrics.private_pool_bytes == metrics.reserved_bytes &&
           metrics.build_estimated_tensor_bytes >= metrics.fixed_mask_bytes &&
           static_cast<__int128>(metrics.build_estimated_tensor_bytes) +
               metrics.retained_source_bytes <= budget;
}

} // namespace

NativeNumericFilterGraphProgram::NativeNumericFilterGraphProgram(
    shared_ptr<NativeAggregateBackend> backend_p, tqex_filter_graph_state *state_p,
    decltype(&tqex_filter_graph_replay) replay_p,
    decltype(&tqex_filter_graph_get_metrics) metrics_p,
    decltype(&tqex_filter_graph_destroy) destroy_p,
    const tqex_filter_graph_metrics &initial_metrics_p, int64_t budget_p)
    : backend(std::move(backend_p)), state(state_p), replay(replay_p), metrics(metrics_p),
      destroy(destroy_p), initial_metrics(initial_metrics_p), budget(budget_p) {}

NativeNumericFilterGraphProgram::~NativeNumericFilterGraphProgram() {
    destroy(state);
}

int64_t NativeNumericFilterGraphProgram::ReservedBytes() const {
    return initial_metrics.reserved_bytes;
}

int64_t NativeNumericFilterGraphProgram::BuildEstimatedBytes() const {
    return initial_metrics.build_estimated_tensor_bytes;
}

bool NativeAggregateBackend::TryEstimateNumericFilterGraph(
    const NativeFilterProgram &filter, int64_t row_count, int64_t &fixed_mask_bytes,
    int64_t &build_estimated_bytes, string &error) const {
    fixed_mask_bytes = 0;
    build_estimated_bytes = 0;
    error.clear();
    NumericFilterGraphFunctions functions;
    if (!functions.Load(handle, error)) return false;
    if (!filter.state || filter.destroy != filter_destroy) {
        error = "FILTER_GRAPH_PROGRAM_BACKEND_MISMATCH";
        return false;
    }
    int64_t fixed = 0, estimate = 0;
    std::array<char, 256> message {};
    if (functions.estimate(filter.state, row_count, &fixed, &estimate,
                           message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "FILTER_GRAPH_ESTIMATE_FAILED";
        return false;
    }
    if (row_count < 0 || row_count > TQEX_FILTER_GRAPH_MAX_ROWS ||
        fixed != row_count * 2 || estimate < fixed) {
        error = "FILTER_GRAPH_INVALID_ESTIMATE";
        return false;
    }
    fixed_mask_bytes = fixed;
    build_estimated_bytes = estimate;
    return true;
}

shared_ptr<NativeNumericFilterGraphProgram> NativeAggregateBackend::TryCreateNumericFilterGraph(
    const NativeFilterProgram &filter, const tqex_batch_state *batch,
    const vector<int32_t> &slots, uint64_t snapshot_id, int64_t budget, string &error) {
    error.clear();
    NumericFilterGraphFunctions functions;
    if (!functions.Load(handle, error)) return nullptr;
    if (!filter.state || filter.destroy != filter_destroy || !batch || !batch_row_count ||
        !batch_device_index || batch_device_index(batch) != device_index ||
        snapshot_id == 0 || budget < 0) {
        error = "FILTER_GRAPH_INVALID_SOURCE";
        return nullptr;
    }
    tqex_filter_graph_state *raw = nullptr;
    std::array<char, 256> message {};
    const auto status = functions.create(filter.state, batch,
        slots.empty() ? nullptr : slots.data(), NumericCast<int64_t>(slots.size()), snapshot_id,
        budget, &raw, message.data(), message.size());
    std::unique_ptr<tqex_filter_graph_state, decltype(functions.destroy)> guard(raw, functions.destroy);
    if (status != 0 || !raw) {
        error = message[0] ? string(message.data()) : "FILTER_GRAPH_CREATE_FAILED";
        return nullptr;
    }
    tqex_filter_graph_metrics metrics {};
    if (functions.metrics(raw, &metrics, sizeof(metrics), message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "FILTER_GRAPH_METRICS_FAILED";
        return nullptr;
    }
    if (!ValidMetrics(metrics, budget) || metrics.row_count != batch_row_count(batch) ||
        metrics.replay_count != 0 || metrics.last_replay_used_graph != 0) {
        error = "FILTER_GRAPH_INVALID_METRICS";
        return nullptr;
    }
    auto program = make_shared_ptr<NativeNumericFilterGraphProgram>(
        shared_from_this(), raw, functions.replay, functions.metrics, functions.destroy, metrics, budget);
    guard.release();
    return program;
}

tqex_filter_graph_metrics NativeAggregateBackend::NumericFilterGraphMetrics(
    const NativeNumericFilterGraphProgram &program) const {
    if (program.backend->ModuleIdentity() != ModuleIdentity() ||
        program.backend->DeviceIndex() != device_index) {
        throw InvalidInputException("FILTER_GRAPH_PROGRAM_BACKEND_MISMATCH");
    }
    tqex_filter_graph_metrics metrics {};
    std::array<char, 256> error {};
    if (program.metrics(program.state, &metrics, sizeof(metrics), error.data(), error.size()) != 0) {
        throw ExecutorException("FILTER_GRAPH_METRICS_FAILED: " + string(error.data()));
    }
    const auto &initial = program.initial_metrics;
    if (!ValidMetrics(metrics, program.budget) || metrics.row_count != initial.row_count ||
        metrics.clause_count != initial.clause_count || metrics.fixed_mask_bytes != initial.fixed_mask_bytes ||
        metrics.retained_source_bytes != initial.retained_source_bytes ||
        metrics.private_pool_bytes != initial.private_pool_bytes ||
        metrics.reserved_bytes != initial.reserved_bytes ||
        metrics.build_estimated_tensor_bytes != initial.build_estimated_tensor_bytes) {
        throw ExecutorException("FILTER_GRAPH_INVALID_METRICS");
    }
    return metrics;
}

bool NativeAggregateBackend::TryApplyNumericFilterGraph(
    const NativeNumericFilterGraphProgram &program, const NativeFilterProgram &filter,
    tqex_batch_state *batch, const vector<int32_t> &slots, uint64_t snapshot_id,
    string &reason) const {
    reason.clear();
    if (program.backend->ModuleIdentity() != ModuleIdentity() ||
        program.backend->DeviceIndex() != device_index || filter.destroy != filter_destroy) {
        throw InvalidInputException("FILTER_GRAPH_PROGRAM_BACKEND_MISMATCH");
    }
    std::array<char, 256> error {};
    // Native validation compares current semantic content (including exact
    // literals), source tensor identities, slot mapping, and snapshot before
    // copying the current mask. No SQL text or prior bitmap participates.
    const auto status = program.replay(program.state, filter.state, batch,
        slots.empty() ? nullptr : slots.data(), NumericCast<int64_t>(slots.size()), snapshot_id,
        error.data(), error.size());
    if (status == 2) {
        reason = error[0] ? string(error.data()) : "FILTER_GRAPH_ADMISSION_MISS";
        return false;
    }
    if (status != 0) {
        throw ExecutorException("FILTER_GRAPH_REPLAY_FAILED: " + string(error.data()));
    }
    const auto metrics = NumericFilterGraphMetrics(program);
    if (metrics.last_replay_used_graph != 1 || metrics.replay_count <= 0) {
        throw ExecutorException("FILTER_GRAPH_INVALID_REPLAY_FLAGS");
    }
    reason = "FILTER_GRAPH_REPLAY";
    return true;
}

} // namespace tqex
} // namespace duckdb
