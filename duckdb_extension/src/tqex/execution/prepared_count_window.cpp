// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_count_window.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/common/dl.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <set>
#include <utility>

namespace duckdb {
namespace tqex {
namespace {
struct Functions {
    decltype(&tqex_prepared_count_window_create) create = nullptr;
    decltype(&tqex_prepared_count_window_prepare) prepare = nullptr;
    decltype(&tqex_prepared_count_window_capture) capture = nullptr;
    decltype(&tqex_prepared_count_window_replay) replay = nullptr;
    decltype(&tqex_prepared_count_window_export) export_rows = nullptr;
    decltype(&tqex_prepared_count_window_get_domain) domain = nullptr;
    decltype(&tqex_prepared_count_window_get_metrics) metrics = nullptr;
    decltype(&tqex_prepared_count_window_destroy) destroy = nullptr;
    bool Load(void *handle) {
        const auto version = reinterpret_cast<decltype(&tqex_prepared_count_window_c_api_version)>(
            dlsym(handle, "tqex_prepared_count_window_c_api_version"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_prepared_count_window_create"));
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "tqex_prepared_count_window_prepare"));
        capture = reinterpret_cast<decltype(capture)>(dlsym(handle, "tqex_prepared_count_window_capture"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_prepared_count_window_replay"));
        export_rows = reinterpret_cast<decltype(export_rows)>(dlsym(handle, "tqex_prepared_count_window_export"));
        domain = reinterpret_cast<decltype(domain)>(dlsym(handle, "tqex_prepared_count_window_get_domain"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_prepared_count_window_get_metrics"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_prepared_count_window_destroy"));
        return version && version() == TQEX_PREPARED_COUNT_WINDOW_C_API_VERSION && create && prepare &&
               capture && replay && export_rows && domain && metrics && destroy;
    }
};
bool ValidDomain(const tqex_prepared_count_window_domain &d, const tqex_prepared_count_window_spec &s) {
    if (d.key_scalar_type != s.key_scalar_type) return false;
    if (s.key_scalar_type == TQEX_BATCH_SCALAR_STRING) {
        return d.dictionary.id != 0 && d.dictionary.cardinality >= 0 &&
               d.dictionary.cardinality <= TQEX_PREPARED_COUNT_WINDOW_MAX_CARDINALITY &&
               d.dictionary.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1;
    }
    return (s.key_scalar_type == TQEX_BATCH_SCALAR_INT32 || s.key_scalar_type == TQEX_BATCH_SCALAR_INT64) &&
           d.dictionary.id == 0 && d.dictionary.cardinality == 0 && d.dictionary.semantics == 0;
}
bool SameDomain(const tqex_prepared_count_window_domain &a, const tqex_prepared_count_window_domain &b) {
    return a.key_scalar_type == b.key_scalar_type && a.dictionary.id == b.dictionary.id &&
           a.dictionary.cardinality == b.dictionary.cardinality && a.dictionary.semantics == b.dictionary.semantics;
}
bool ValidMetrics(const tqex_prepared_count_window_metrics &m, const tqex_prepared_count_window_spec &s) {
    const auto flag = [](int32_t v) { return v == 0 || v == 1; };
    return m.prepared == 1 && flag(m.captured) && flag(m.capture_fallback) && flag(m.last_replay_used_graph) &&
           !(m.captured && m.capture_fallback) &&
           (!m.last_replay_used_graph || (m.captured && m.replay_count > 0)) &&
           m.row_count >= 0 && m.row_count <= s.max_input_rows && m.group_count >= 0 &&
           m.group_count <= m.row_count && m.pair_count >= 0 && m.pair_count <= m.row_count &&
           (s.distinct_slot >= 0 || m.pair_count == 0) && m.replay_count >= 0 &&
           m.resident_payload_bytes >= 0 && m.resident_payload_bytes <= s.max_workspace_bytes &&
           m.private_pool_bytes >= 0 && m.private_pool_bytes <= m.resident_payload_bytes &&
           (m.captured || m.private_pool_bytes == 0);
}
} // namespace

NativePreparedCountWindowProgram::NativePreparedCountWindowProgram(
    shared_ptr<NativeAggregateBackend> backend_p, tqex_prepared_count_window_state *state_p,
    decltype(&tqex_prepared_count_window_replay) replay_p,
    decltype(&tqex_prepared_count_window_export) export_p,
    decltype(&tqex_prepared_count_window_get_domain) domain_p,
    decltype(&tqex_prepared_count_window_get_metrics) metrics_p,
    decltype(&tqex_prepared_count_window_destroy) destroy_p,
    const tqex_prepared_count_window_spec &spec_p, const tqex_prepared_count_window_domain &domain_value,
    uint64_t snapshot_p, bool graph_p, int64_t bytes_p)
    : backend(std::move(backend_p)), state(state_p), replay(replay_p), export_rows(export_p),
      domain_fn(domain_p), metrics(metrics_p), destroy(destroy_p), spec(spec_p), domain(domain_value),
      snapshot_id(snapshot_p), use_graph(graph_p), reserved_bytes(bytes_p) {}
NativePreparedCountWindowProgram::~NativePreparedCountWindowProgram() { destroy(state); }
int64_t NativePreparedCountWindowProgram::ReservedBytes() const { return reserved_bytes; }
const tqex_prepared_count_window_spec &NativePreparedCountWindowProgram::Spec() const { return spec; }
const tqex_prepared_count_window_domain &NativePreparedCountWindowProgram::Domain() const { return domain; }

shared_ptr<NativePreparedCountWindowProgram> NativeAggregateBackend::TryCreatePreparedCountWindow(
    const tqex_prepared_count_window_spec &spec, const tqex_batch_state *batch,
    uint64_t snapshot_id, bool use_graph, string &error) {
    error.clear();
    Functions f;
    if (!f.Load(handle)) { error = "PREPARED_COUNT_CAPABILITY_UNAVAILABLE"; return nullptr; }
    if (!batch || !batch_row_count || !snapshot_id) { error = "PREPARED_COUNT_INVALID_SOURCE"; return nullptr; }
    std::array<char, 256> message{};
    tqex_prepared_count_window_state *raw = nullptr;
    const auto status = f.create(&spec, device_index, &raw, message.data(), message.size());
    std::unique_ptr<tqex_prepared_count_window_state, decltype(f.destroy)> guard(raw, f.destroy);
    const auto fail = [&](const char *reason) {
        error = message[0] ? string(message.data()) : reason;
        return shared_ptr<NativePreparedCountWindowProgram>();
    };
    if (status != 0 || !raw) return fail("PREPARED_COUNT_CREATE_FAILED");
    if (f.prepare(raw, batch, snapshot_id, message.data(), message.size()) != 0) return fail("PREPARED_COUNT_PREPARE_FAILED");
    if (use_graph && f.capture(raw, message.data(), message.size()) != 0) return fail("PREPARED_COUNT_CAPTURE_FAILED");
    tqex_prepared_count_window_metrics metrics{};
    tqex_prepared_count_window_domain domain{};
    if (f.metrics(raw, &metrics, message.data(), message.size()) != 0 ||
        f.domain(raw, &domain, message.data(), message.size()) != 0) return fail("PREPARED_COUNT_METADATA_FAILED");
    if (!ValidMetrics(metrics, spec) || !ValidDomain(domain, spec) || metrics.row_count != batch_row_count(batch)) {
        error = "PREPARED_COUNT_INVALID_METADATA"; return nullptr;
    }
    if (metrics.capture_fallback || bool(metrics.captured) != use_graph) {
        error = "PREPARED_COUNT_CAPTURE_UNAVAILABLE"; return nullptr;
    }
    auto program = make_shared_ptr<NativePreparedCountWindowProgram>(shared_from_this(), raw,
        f.replay, f.export_rows, f.domain, f.metrics, f.destroy, spec, domain, snapshot_id,
        use_graph, metrics.resident_payload_bytes);
    guard.release();
    return program;
}

tqex_prepared_count_window_metrics NativeAggregateBackend::PreparedCountWindowMetrics(
    const NativePreparedCountWindowProgram &program) const {
    if (program.backend->ModuleIdentity() != ModuleIdentity() || program.backend->DeviceIndex() != device_index)
        throw InvalidInputException("PREPARED_COUNT_BACKEND_MISMATCH");
    std::array<char, 256> error{};
    tqex_prepared_count_window_metrics metrics{};
    tqex_prepared_count_window_domain domain{};
    if (program.metrics(program.state, &metrics, error.data(), error.size()) != 0 ||
        program.domain_fn(program.state, &domain, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_COUNT_METADATA_FAILED: " + string(error.data()));
    if (!ValidMetrics(metrics, program.spec) || !ValidDomain(domain, program.spec) ||
        !SameDomain(domain, program.domain) || metrics.capture_fallback ||
        bool(metrics.captured) != program.use_graph || metrics.resident_payload_bytes != program.reserved_bytes)
        throw ExecutorException("PREPARED_COUNT_INVALID_METADATA");
    return metrics;
}

vector<tqex_prepared_count_window_row> NativeAggregateBackend::ExecutePreparedCountWindow(
    const NativePreparedCountWindowProgram &program, const tqex_batch_state *batch, uint64_t snapshot_id) const {
    if (!batch || !snapshot_id || snapshot_id != program.snapshot_id ||
        program.backend->ModuleIdentity() != ModuleIdentity() || program.backend->DeviceIndex() != device_index)
        throw InvalidInputException("PREPARED_COUNT_SOURCE_MISMATCH");
    std::array<char, 256> error{};
    if (program.replay(program.state, batch, snapshot_id, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_COUNT_REPLAY_FAILED: " + string(error.data()));
    vector<tqex_prepared_count_window_row> rows(NumericCast<idx_t>(program.spec.limit));
    int64_t written = 0;
    if (program.export_rows(program.state, rows.empty() ? nullptr : rows.data(), program.spec.limit,
                            &written, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_COUNT_EXPORT_FAILED: " + string(error.data()));
    const auto metrics = PreparedCountWindowMetrics(program);
    if (written < 0 || written > program.spec.limit ||
        written > std::max<int64_t>(0, metrics.group_count - program.spec.offset) ||
        metrics.replay_count <= 0 ||
        (program.use_graph && !metrics.captured) ||
        (!program.use_graph && metrics.last_replay_used_graph))
        throw ExecutorException("PREPARED_COUNT_INVALID_RESULT_FLAGS");
    rows.resize(NumericCast<idx_t>(written));
    std::set<std::pair<int32_t, int64_t>> seen;
    const tqex_prepared_count_window_row *previous = nullptr;
    for (const auto &row : rows) {
        if (row.reserved != 0 || (row.key_validity != 0 && row.key_validity != 1) ||
            (!row.key_validity && row.key_value != 0) || row.count <= 0 || row.count > metrics.row_count ||
            row.distinct_count < 0 || row.distinct_count > row.count ||
            (program.spec.distinct_slot < 0 && row.distinct_count != 0) ||
            !seen.insert({row.key_validity, row.key_value}).second)
            throw ExecutorException("PREPARED_COUNT_INVALID_RESULT");
        if (row.key_validity && program.spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING &&
            (row.key_value < 0 || row.key_value >= program.domain.dictionary.cardinality))
            throw ExecutorException("PREPARED_COUNT_INVALID_DICTIONARY_CODE");
        if (row.key_validity && program.spec.key_scalar_type == TQEX_BATCH_SCALAR_INT32 &&
            (row.key_value < std::numeric_limits<int32_t>::min() || row.key_value > std::numeric_limits<int32_t>::max()))
            throw ExecutorException("PREPARED_COUNT_INVALID_INT32_KEY");
        if (previous) {
            const auto metric = program.spec.order_kind == TQEX_PREPARED_COUNT_ORDER_COUNT ? row.count : row.distinct_count;
            const auto prior = program.spec.order_kind == TQEX_PREPARED_COUNT_ORDER_COUNT ? previous->count : previous->distinct_count;
            bool invalid = program.spec.descending ? metric > prior : metric < prior;
            if (metric == prior) {
                if (row.key_validity == previous->key_validity) invalid |= row.key_value <= previous->key_value;
                else invalid |= program.spec.nulls_first ? !row.key_validity : bool(row.key_validity);
            }
            if (invalid) throw ExecutorException("PREPARED_COUNT_INVALID_RESULT_ORDER");
        }
        previous = &row;
    }
    return rows;
}
} // namespace tqex
} // namespace duckdb
