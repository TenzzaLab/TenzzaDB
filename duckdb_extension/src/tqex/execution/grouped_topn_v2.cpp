// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/grouped_topn_v2.hpp"

#include "duckdb/common/dl.hpp"
#include "tqex/native_aggregate_backend.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <utility>

namespace duckdb {
namespace tqex {
namespace {

struct GroupedTopNV2Functions {
    decltype(&tqex_grouped_topn_v2_create) create = nullptr;
    decltype(&tqex_grouped_topn_v2_prepare) prepare = nullptr;
    decltype(&tqex_grouped_topn_v2_capture) capture = nullptr;
    decltype(&tqex_grouped_topn_v2_replay) replay = nullptr;
    decltype(&tqex_grouped_topn_v2_export) export_rows = nullptr;
    decltype(&tqex_grouped_topn_v2_get_metrics) metrics = nullptr;
    decltype(&tqex_grouped_topn_v2_destroy) destroy = nullptr;

    bool Load(void *handle, string &error) {
        const auto version = reinterpret_cast<decltype(&tqex_grouped_topn_v2_c_api_version)>(
            dlsym(handle, "tqex_grouped_topn_v2_c_api_version"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_grouped_topn_v2_create"));
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "tqex_grouped_topn_v2_prepare"));
        capture = reinterpret_cast<decltype(capture)>(dlsym(handle, "tqex_grouped_topn_v2_capture"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_grouped_topn_v2_replay"));
        export_rows = reinterpret_cast<decltype(export_rows)>(dlsym(handle, "tqex_grouped_topn_v2_export"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_grouped_topn_v2_get_metrics"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_grouped_topn_v2_destroy"));
        if (!version || version() != TQEX_GROUPED_TOPN_V2_C_API_VERSION ||
            !create || !prepare || !capture || !replay || !export_rows || !metrics || !destroy) {
            error = "GROUPED_TOPN_V2_CAPABILITY_UNAVAILABLE";
            return false;
        }
        return true;
    }
};

bool ValidMetrics(const tqex_grouped_topn_v2_metrics &metrics,
                  const tqex_grouped_topn_v2_spec &spec) {
    const auto flag = [](int32_t value) { return value == 0 || value == 1; };
    return metrics.prepared == 1 && flag(metrics.captured) &&
           flag(metrics.capture_fallback) && flag(metrics.last_replay_used_graph) &&
           !(metrics.captured && metrics.capture_fallback) &&
           (!metrics.last_replay_used_graph || (metrics.captured && metrics.replay_count > 0)) &&
           metrics.row_count >= 0 && metrics.row_count <= spec.max_input_rows &&
           metrics.group_count >= 0 && metrics.group_count <= metrics.row_count &&
           metrics.pair_count >= 0 && metrics.pair_count <= metrics.row_count &&
           (spec.distinct_slot >= 0 || metrics.pair_count == 0) &&
           metrics.replay_count >= 0 && metrics.resident_payload_bytes >= 0 &&
           metrics.resident_payload_bytes <= spec.max_workspace_bytes &&
           metrics.private_pool_bytes >= 0 &&
           metrics.private_pool_bytes <= metrics.resident_payload_bytes &&
           (metrics.captured || metrics.private_pool_bytes == 0);
}

} // namespace

NativeGroupedTopNV2Program::NativeGroupedTopNV2Program(
    shared_ptr<NativeAggregateBackend> backend_p, tqex_grouped_topn_v2_state *state_p,
    decltype(&tqex_grouped_topn_v2_replay) replay_p,
    decltype(&tqex_grouped_topn_v2_export) export_rows_p,
    decltype(&tqex_grouped_topn_v2_get_metrics) metrics_p,
    decltype(&tqex_grouped_topn_v2_destroy) destroy_p,
    const tqex_grouped_topn_v2_spec &spec_p, uint64_t snapshot_id_p,
    bool use_graph_p, int64_t reserved_bytes_p)
    : backend(std::move(backend_p)), state(state_p), replay(replay_p),
      export_rows(export_rows_p), metrics(metrics_p), destroy(destroy_p),
      spec(spec_p), snapshot_id(snapshot_id_p), use_graph(use_graph_p),
      reserved_bytes(reserved_bytes_p) {}

NativeGroupedTopNV2Program::~NativeGroupedTopNV2Program() {
    destroy(state);
}

int64_t NativeGroupedTopNV2Program::ReservedBytes() const {
    return reserved_bytes;
}

const tqex_grouped_topn_v2_spec &NativeGroupedTopNV2Program::Spec() const {
    return spec;
}

shared_ptr<NativeGroupedTopNV2Program> NativeAggregateBackend::TryCreateGroupedTopNV2(
    const tqex_grouped_topn_v2_spec &spec, const tqex_batch_state *batch,
    uint64_t snapshot_id, bool use_graph, string &error) {
    error.clear();
    GroupedTopNV2Functions functions;
    if (!functions.Load(handle, error)) {
        return nullptr;
    }
    if (!batch || !batch_row_count || snapshot_id == 0) {
        error = "GROUPED_TOPN_V2_INVALID_SOURCE";
        return nullptr;
    }
    std::array<char, 256> message {};
    tqex_grouped_topn_v2_state *raw = nullptr;
    const auto status = functions.create(&spec, device_index, &raw, message.data(), message.size());
    std::unique_ptr<tqex_grouped_topn_v2_state, decltype(functions.destroy)> guard(raw, functions.destroy);
    if (status != 0 || !raw) {
        error = message[0] ? string(message.data()) : "GROUPED_TOPN_V2_CREATE_FAILED";
        return nullptr;
    }
    if (functions.prepare(raw, batch, snapshot_id, message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "GROUPED_TOPN_V2_PREPARE_FAILED";
        return nullptr;
    }
    if (use_graph && functions.capture(raw, message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "GROUPED_TOPN_V2_CAPTURE_FAILED";
        return nullptr;
    }
    tqex_grouped_topn_v2_metrics metrics {};
    if (functions.metrics(raw, &metrics, message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "GROUPED_TOPN_V2_METRICS_FAILED";
        return nullptr;
    }
    if (!ValidMetrics(metrics, spec) || metrics.row_count != batch_row_count(batch)) {
        error = "GROUPED_TOPN_V2_INVALID_METRICS";
        return nullptr;
    }
    if (metrics.capture_fallback || bool(metrics.captured) != use_graph) {
        error = "GROUPED_TOPN_V2_CAPTURE_UNAVAILABLE";
        return nullptr;
    }
    auto program = make_shared_ptr<NativeGroupedTopNV2Program>(
        shared_from_this(), raw, functions.replay, functions.export_rows, functions.metrics,
        functions.destroy, spec, snapshot_id, use_graph, metrics.resident_payload_bytes);
    guard.release();
    return program;
}

tqex_grouped_topn_v2_metrics NativeAggregateBackend::GroupedTopNV2Metrics(
    const NativeGroupedTopNV2Program &program) const {
    if (program.backend->ModuleIdentity() != ModuleIdentity() ||
        program.backend->DeviceIndex() != device_index) {
        throw InvalidInputException("GROUPED_TOPN_V2_BACKEND_MISMATCH");
    }
    std::array<char, 256> error {};
    tqex_grouped_topn_v2_metrics metrics {};
    if (program.metrics(program.state, &metrics, error.data(), error.size()) != 0) {
        throw ExecutorException("GROUPED_TOPN_V2_METRICS_FAILED: " + string(error.data()));
    }
    if (!ValidMetrics(metrics, program.spec) || metrics.capture_fallback ||
        bool(metrics.captured) != program.use_graph ||
        metrics.resident_payload_bytes != program.reserved_bytes) {
        throw ExecutorException("GROUPED_TOPN_V2_INVALID_METRICS");
    }
    return metrics;
}

vector<tqex_grouped_topn_v2_row> NativeAggregateBackend::ExecuteGroupedTopNV2(
    const NativeGroupedTopNV2Program &program, const tqex_batch_state *batch,
    uint64_t snapshot_id) const {
    if (!batch || snapshot_id == 0 || snapshot_id != program.snapshot_id ||
        program.backend->ModuleIdentity() != ModuleIdentity() ||
        program.backend->DeviceIndex() != device_index) {
        throw InvalidInputException("GROUPED_TOPN_V2_SOURCE_MISMATCH");
    }
    std::array<char, 256> error {};
    if (program.replay(program.state, batch, snapshot_id, error.data(), error.size()) != 0) {
        throw ExecutorException("GROUPED_TOPN_V2_REPLAY_FAILED: " + string(error.data()));
    }
    vector<tqex_grouped_topn_v2_row> rows(NumericCast<idx_t>(program.spec.limit));
    int64_t written = 0;
    if (program.export_rows(program.state, rows.empty() ? nullptr : rows.data(),
                            program.spec.limit, &written, error.data(), error.size()) != 0) {
        throw ExecutorException("GROUPED_TOPN_V2_EXPORT_FAILED: " + string(error.data()));
    }
    const auto metrics = GroupedTopNV2Metrics(program);
    if (written < 0 || written > program.spec.limit || written > metrics.group_count ||
        metrics.replay_count <= 0 || bool(metrics.last_replay_used_graph) != program.use_graph) {
        throw ExecutorException("GROUPED_TOPN_V2_INVALID_RESULT_FLAGS");
    }
    rows.resize(NumericCast<idx_t>(written));
    int64_t previous_count = metrics.row_count;
    for (const auto &row : rows) {
        if (row.count <= 0 || row.count > previous_count || row.avg_count != row.count ||
            row.distinct_count < 0 || row.distinct_count > row.count ||
            (program.spec.distinct_slot < 0 && row.distinct_count != 0) ||
            (program.spec.key_count == 1 && row.keys[1] != 0) ||
            !std::isfinite(row.avg_value) || row.avg_value !=
                static_cast<double>(static_cast<long double>(row.avg_sum) / row.count)) {
            throw ExecutorException("GROUPED_TOPN_V2_INVALID_RESULT");
        }
        previous_count = row.count;
    }
    return rows;
}

} // namespace tqex
} // namespace duckdb
