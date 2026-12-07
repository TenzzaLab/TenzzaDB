// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_temporal_count_window.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/common/dl.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <utility>

namespace duckdb {
namespace tqex {
namespace {
struct Functions {
    decltype(&tqex_prepared_temporal_count_window_create) create = nullptr;
    decltype(&tqex_prepared_temporal_count_window_prepare) prepare = nullptr;
    decltype(&tqex_prepared_temporal_count_window_capture) capture = nullptr;
    decltype(&tqex_prepared_temporal_count_window_replay) replay = nullptr;
    decltype(&tqex_prepared_temporal_count_window_export) export_rows = nullptr;
    decltype(&tqex_prepared_temporal_count_window_get_metrics) metrics = nullptr;
    decltype(&tqex_prepared_temporal_count_window_destroy) destroy = nullptr;

    bool Load(void *handle) {
        const auto version = reinterpret_cast<decltype(&tqex_prepared_temporal_count_window_c_api_version)>(
            dlsym(handle, "tqex_prepared_temporal_count_window_c_api_version"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_prepared_temporal_count_window_create"));
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "tqex_prepared_temporal_count_window_prepare"));
        capture = reinterpret_cast<decltype(capture)>(dlsym(handle, "tqex_prepared_temporal_count_window_capture"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_prepared_temporal_count_window_replay"));
        export_rows = reinterpret_cast<decltype(export_rows)>(dlsym(handle, "tqex_prepared_temporal_count_window_export"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_prepared_temporal_count_window_get_metrics"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_prepared_temporal_count_window_destroy"));
        return version && version() == TQEX_PREPARED_TEMPORAL_COUNT_WINDOW_C_API_VERSION &&
               create && prepare && capture && replay && export_rows && metrics && destroy;
    }
};

bool ValidMetrics(const tqex_prepared_temporal_count_window_metrics &m,
                  const tqex_prepared_temporal_count_window_spec &spec) {
    const auto flag = [](int32_t value) { return value == 0 || value == 1; };
    return m.prepared == 1 && flag(m.captured) && flag(m.capture_fallback) &&
        flag(m.last_replay_used_graph) && !(m.captured && m.capture_fallback) &&
        (!m.last_replay_used_graph || (m.captured && m.replay_count > 0)) &&
        m.row_count >= 0 && m.row_count <= spec.max_input_rows &&
        m.row_count <= TQEX_PREPARED_TEMPORAL_COUNT_MAX_ROWS &&
        m.finite_bucket_count >= 0 && m.finite_bucket_count <= spec.max_finite_buckets &&
        m.finite_bucket_count <= TQEX_PREPARED_TEMPORAL_COUNT_MAX_FINITE_BUCKETS &&
        (m.row_count != 0 || m.finite_bucket_count == 0) && m.replay_count >= 0 &&
        m.resident_payload_bytes > 0 && m.resident_payload_bytes <= spec.max_workspace_bytes &&
        m.private_pool_bytes >= 0 && m.private_pool_bytes <= m.resident_payload_bytes &&
        (m.captured || m.private_pool_bytes == 0);
}

bool ValidMinute(int64_t value) {
    constexpr int64_t Minute = 60000000;
    constexpr int64_t Day = 86400000000;
    if (value == std::numeric_limits<int64_t>::max() ||
        value == -std::numeric_limits<int64_t>::max()) return true;
    if (value % Minute != 0) return false;
    auto day = static_cast<__int128>(value) / Day;
    if (value % Day < 0) --day;
    return day * Day >= std::numeric_limits<int64_t>::min();
}
} // namespace

NativePreparedTemporalCountWindowProgram::NativePreparedTemporalCountWindowProgram(
    shared_ptr<NativeAggregateBackend> backend_p, tqex_prepared_temporal_count_window_state *state_p,
    decltype(&tqex_prepared_temporal_count_window_replay) replay_p,
    decltype(&tqex_prepared_temporal_count_window_export) export_p,
    decltype(&tqex_prepared_temporal_count_window_get_metrics) metrics_p,
    decltype(&tqex_prepared_temporal_count_window_destroy) destroy_p,
    const tqex_prepared_temporal_count_window_spec &spec_p, uint64_t snapshot_p,
    const tqex_prepared_temporal_count_window_metrics &admission_p)
    : backend(std::move(backend_p)), state(state_p), replay(replay_p), export_rows(export_p),
      metrics(metrics_p), destroy(destroy_p), spec(spec_p), snapshot_id(snapshot_p), admission(admission_p) {}

NativePreparedTemporalCountWindowProgram::~NativePreparedTemporalCountWindowProgram() { destroy(state); }
int64_t NativePreparedTemporalCountWindowProgram::ReservedBytes() const { return admission.resident_payload_bytes; }
const tqex_prepared_temporal_count_window_spec &NativePreparedTemporalCountWindowProgram::Spec() const { return spec; }

shared_ptr<NativePreparedTemporalCountWindowProgram>
NativeAggregateBackend::TryCreatePreparedTemporalCountWindow(
    const tqex_prepared_temporal_count_window_spec &spec, const tqex_batch_state *batch,
    uint64_t snapshot_id, string &error) {
    error.clear();
    Functions f;
    if (!f.Load(handle)) { error = "PREPARED_TEMPORAL_CAPABILITY_UNAVAILABLE"; return nullptr; }
    if (!batch || !batch_row_count || !batch_device_index || !snapshot_id ||
        batch_device_index(batch) != device_index) {
        error = "PREPARED_TEMPORAL_INVALID_SOURCE"; return nullptr;
    }
    if (device_index < 0) { error = "PREPARED_TEMPORAL_CAPTURE_UNAVAILABLE"; return nullptr; }
    const auto row_count = batch_row_count(batch);
    std::array<char, 256> message {};
    tqex_prepared_temporal_count_window_state *raw = nullptr;
    const auto status = f.create(&spec, device_index, &raw, message.data(), message.size());
    std::unique_ptr<tqex_prepared_temporal_count_window_state, decltype(f.destroy)> guard(raw, f.destroy);
    const auto fail = [&](const char *reason) {
        error = message[0] ? string(message.data()) : reason;
        return shared_ptr<NativePreparedTemporalCountWindowProgram>();
    };
    if (status != 0 || !raw) return fail("PREPARED_TEMPORAL_CREATE_FAILED");
    if (f.prepare(raw, batch, snapshot_id, message.data(), message.size()) != 0)
        return fail("PREPARED_TEMPORAL_PREPARE_FAILED");
    tqex_prepared_temporal_count_window_metrics before {};
    if (f.metrics(raw, &before, message.data(), message.size()) != 0)
        return fail("PREPARED_TEMPORAL_METADATA_FAILED");
    if (!ValidMetrics(before, spec) || before.row_count != row_count || before.replay_count != 0 ||
        before.captured || before.capture_fallback || before.last_replay_used_graph) {
        error = "PREPARED_TEMPORAL_INVALID_METADATA"; return nullptr;
    }
    if (f.capture(raw, message.data(), message.size()) != 0)
        return fail("PREPARED_TEMPORAL_CAPTURE_FAILED");
    tqex_prepared_temporal_count_window_metrics admission {};
    if (f.metrics(raw, &admission, message.data(), message.size()) != 0)
        return fail("PREPARED_TEMPORAL_METADATA_FAILED");
    if (!ValidMetrics(admission, spec) || admission.row_count != row_count ||
        admission.finite_bucket_count != before.finite_bucket_count || admission.replay_count != 0 ||
        admission.last_replay_used_graph ||
        admission.resident_payload_bytes - admission.private_pool_bytes != before.resident_payload_bytes) {
        error = "PREPARED_TEMPORAL_INVALID_METADATA"; return nullptr;
    }
    if (admission.captured != 1 || admission.capture_fallback) {
        error = "PREPARED_TEMPORAL_CAPTURE_UNAVAILABLE"; return nullptr;
    }
    auto program = make_shared_ptr<NativePreparedTemporalCountWindowProgram>(
        shared_from_this(), raw, f.replay, f.export_rows, f.metrics, f.destroy,
        spec, snapshot_id, admission);
    guard.release();
    return program;
}

tqex_prepared_temporal_count_window_metrics NativeAggregateBackend::PreparedTemporalCountWindowMetrics(
    const NativePreparedTemporalCountWindowProgram &program) const {
    if (!program.backend || program.backend->ModuleIdentity() != ModuleIdentity() ||
        program.backend->DeviceIndex() != device_index)
        throw InvalidInputException("PREPARED_TEMPORAL_BACKEND_MISMATCH");
    std::array<char, 256> error {};
    tqex_prepared_temporal_count_window_metrics result {};
    if (program.metrics(program.state, &result, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_TEMPORAL_METADATA_FAILED: " + string(error.data()));
    if (!ValidMetrics(result, program.spec) || result.captured != 1 || result.capture_fallback ||
        result.row_count != program.admission.row_count ||
        result.finite_bucket_count != program.admission.finite_bucket_count ||
        result.private_pool_bytes != program.admission.private_pool_bytes ||
        result.resident_payload_bytes != program.admission.resident_payload_bytes)
        throw ExecutorException("PREPARED_TEMPORAL_INVALID_METADATA");
    return result;
}

vector<tqex_prepared_temporal_count_window_row> NativeAggregateBackend::ExecutePreparedTemporalCountWindow(
    const NativePreparedTemporalCountWindowProgram &program, const tqex_batch_state *batch,
    uint64_t snapshot_id) const {
    if (!batch || !snapshot_id || snapshot_id != program.snapshot_id || !program.backend ||
        program.backend->ModuleIdentity() != ModuleIdentity() || program.backend->DeviceIndex() != device_index ||
        !batch_device_index || !batch_row_count || batch_device_index(batch) != device_index ||
        batch_row_count(batch) != program.admission.row_count)
        throw InvalidInputException("PREPARED_TEMPORAL_SOURCE_MISMATCH");
    const auto before = PreparedTemporalCountWindowMetrics(program);
    if (before.replay_count == std::numeric_limits<int64_t>::max())
        throw ExecutorException("PREPARED_TEMPORAL_REPLAY_COUNT_OVERFLOW");
    std::array<char, 256> error {};
    if (program.replay(program.state, batch, snapshot_id, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_TEMPORAL_REPLAY_FAILED: " + string(error.data()));
    vector<tqex_prepared_temporal_count_window_row> rows(NumericCast<idx_t>(program.spec.limit));
    int64_t written = 0;
    if (program.export_rows(program.state, rows.empty() ? nullptr : rows.data(), program.spec.limit,
                            &written, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_TEMPORAL_EXPORT_FAILED: " + string(error.data()));
    const auto after = PreparedTemporalCountWindowMetrics(program);
    const auto maximum_groups = std::min(after.row_count, after.finite_bucket_count + 3);
    const auto maximum_rows = std::min(program.spec.limit,
        std::max<int64_t>(0, maximum_groups - program.spec.offset));
    if (written < 0 || written > maximum_rows ||
        after.replay_count != before.replay_count + 1 || after.last_replay_used_graph != 1)
        throw ExecutorException("PREPARED_TEMPORAL_INVALID_RESULT_FLAGS");
    rows.resize(NumericCast<idx_t>(written));
    const tqex_prepared_temporal_count_window_row *previous = nullptr;
    int64_t total_count = 0, finite_rows = 0;
    for (const auto &row : rows) {
        if (row.reserved != 0 || (row.key_validity != 0 && row.key_validity != 1) ||
            (!row.key_validity && row.minute_bucket != 0) || row.count <= 0 ||
            row.count > after.row_count - total_count ||
            (row.key_validity && !ValidMinute(row.minute_bucket)))
            throw ExecutorException("PREPARED_TEMPORAL_INVALID_RESULT");
        total_count += row.count;
        if (row.key_validity && row.minute_bucket != std::numeric_limits<int64_t>::max() &&
            row.minute_bucket != -std::numeric_limits<int64_t>::max()) {
            if (++finite_rows > after.finite_bucket_count)
                throw ExecutorException("PREPARED_TEMPORAL_INVALID_FINITE_DOMAIN");
        }
        if (previous) {
            bool invalid;
            if (row.key_validity != previous->key_validity) {
                invalid = program.spec.nulls_first ? !row.key_validity : bool(row.key_validity);
            } else {
                invalid = !row.key_validity || (program.spec.descending
                    ? row.minute_bucket >= previous->minute_bucket : row.minute_bucket <= previous->minute_bucket);
            }
            if (invalid) throw ExecutorException("PREPARED_TEMPORAL_INVALID_RESULT_ORDER");
        }
        previous = &row;
    }
    return rows;
}
} // namespace tqex
} // namespace duckdb
