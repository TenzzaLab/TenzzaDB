// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_multi_distinct_window.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/common/dl.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <set>
#include <utility>
static_assert(sizeof(tqex_prepared_multi_distinct_window_metrics) == 128, "multi DISTINCT metrics ABI");
namespace duckdb {
namespace tqex {
namespace {
struct Functions {
    decltype(&tqex_prepared_multi_distinct_window_create) create = nullptr;
    decltype(&tqex_prepared_multi_distinct_window_prepare) prepare = nullptr;
    decltype(&tqex_prepared_multi_distinct_window_capture) capture = nullptr;
    decltype(&tqex_prepared_multi_distinct_window_replay) replay = nullptr;
    decltype(&tqex_prepared_multi_distinct_window_export) export_rows = nullptr;
    decltype(&tqex_prepared_multi_distinct_window_get_metrics) metrics = nullptr;
    decltype(&tqex_prepared_multi_distinct_window_destroy) destroy = nullptr;
    decltype(&tqex_batch_query_dictionary_domain) domain = nullptr;
    bool Load(void *handle) {
        const auto version = reinterpret_cast<decltype(&tqex_prepared_multi_distinct_window_c_api_version)>(
            dlsym(handle, "tqex_prepared_multi_distinct_window_c_api_version"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_prepared_multi_distinct_window_create"));
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "tqex_prepared_multi_distinct_window_prepare"));
        capture = reinterpret_cast<decltype(capture)>(dlsym(handle, "tqex_prepared_multi_distinct_window_capture"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_prepared_multi_distinct_window_replay"));
        export_rows = reinterpret_cast<decltype(export_rows)>(dlsym(handle, "tqex_prepared_multi_distinct_window_export"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_prepared_multi_distinct_window_get_metrics"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_prepared_multi_distinct_window_destroy"));
        domain = reinterpret_cast<decltype(domain)>(dlsym(handle, "tqex_batch_query_dictionary_domain"));
        return version && version() == TQEX_PREPARED_MULTI_DISTINCT_WINDOW_C_API_VERSION && create && prepare &&
            capture && replay && export_rows && metrics && destroy && domain;
    }
};
bool SameDomain(const tqex_multi_key_count_once_domain &a, const tqex_multi_key_count_once_domain &b) {
    return a.id == b.id && a.cardinality == b.cardinality && a.semantics == b.semantics;
}
bool ValidMetrics(const tqex_prepared_multi_distinct_window_metrics &m, const tqex_prepared_multi_distinct_window_spec &s) {
    return m.struct_size == sizeof(m) && m.abi_version == TQEX_PREPARED_MULTI_DISTINCT_WINDOW_C_API_VERSION &&
        m.prepared == 1 && m.capture_attempted == 1 && m.captured == 1 && m.capture_fallback == 0 &&
        (m.output_ready == 0 || m.output_ready == 1) &&
        (m.last_replay_used_graph == 0 || m.last_replay_used_graph == 1) && m.replay_count >= 0 &&
        m.last_replay_used_graph == m.output_ready &&
        (!m.output_ready || m.replay_count > 0) &&
        m.row_count >= 0 && m.row_count <= s.max_input_rows && m.group_count >= 0 && m.group_count <= m.row_count &&
        m.pair_count >= 0 && m.pair_count <= m.row_count &&
        m.group_stripe_count >= m.group_count && m.group_stripe_count <= m.group_count + m.row_count / 128 &&
        (m.pair_count ? (m.pair_stripe_count >= m.pair_count &&
            m.pair_stripe_count <= m.pair_count + m.row_count / 128) : m.pair_stripe_count == 0) &&
        (m.pair_count ? (m.distinct_stripe_count >= m.group_count &&
            m.distinct_stripe_count <= m.group_count + m.pair_count / 128) : m.distinct_stripe_count == 0) &&
        m.output_capacity == std::max<int64_t>(0, std::min(m.group_count, s.window.limit + s.window.offset) - s.window.offset) &&
        m.prepare_estimated_bytes >= 0 && m.prepare_estimated_bytes <= s.max_workspace_bytes &&
        m.base_retained_bytes >= 0 && m.private_pool_bytes >= 0 && m.retained_bytes >= m.base_retained_bytes &&
        m.retained_bytes - m.base_retained_bytes == m.private_pool_bytes && m.retained_bytes <= s.max_workspace_bytes;
}
} // namespace
NativePreparedMultiDistinctWindowProgram::NativePreparedMultiDistinctWindowProgram(
    shared_ptr<NativeAggregateBackend> owner, tqex_prepared_multi_distinct_window_state *raw,
    decltype(&tqex_prepared_multi_distinct_window_replay) replay_p,
    decltype(&tqex_prepared_multi_distinct_window_export) export_p,
    decltype(&tqex_prepared_multi_distinct_window_get_metrics) metrics_p,
    decltype(&tqex_prepared_multi_distinct_window_destroy) destroy_p,
    const tqex_prepared_multi_distinct_window_spec &spec_p, uint64_t snapshot_p,
    const tqex_prepared_multi_distinct_window_metrics &admission_p, vector<tqex_multi_key_count_once_domain> domains_p)
    : backend(std::move(owner)), state(raw), replay(replay_p), export_rows(export_p), metrics(metrics_p),
      destroy(destroy_p), spec(spec_p), snapshot(snapshot_p), admission(admission_p), domains(std::move(domains_p)) {}
NativePreparedMultiDistinctWindowProgram::~NativePreparedMultiDistinctWindowProgram() { destroy(state); }
int64_t NativePreparedMultiDistinctWindowProgram::ReservedBytes() const { return admission.retained_bytes; }
const tqex_prepared_multi_distinct_window_spec &NativePreparedMultiDistinctWindowProgram::Spec() const { return spec; }
const vector<tqex_multi_key_count_once_domain> &NativePreparedMultiDistinctWindowProgram::Domains() const { return domains; }

shared_ptr<NativePreparedMultiDistinctWindowProgram> NativeAggregateBackend::TryCreatePreparedMultiDistinctWindow(
    const tqex_prepared_multi_distinct_window_spec &spec, const tqex_batch_state *batch, uint64_t snapshot, string &error) {
    error.clear(); Functions f;
    if (!f.Load(handle)) { error = "PREPARED_MULTI_DISTINCT_CAPABILITY_UNAVAILABLE"; return nullptr; }
    if (!batch || !batch_row_count || !batch_device_index || batch_device_index(batch) != device_index || !snapshot || device_index < 0) { error = "PREPARED_MULTI_DISTINCT_INVALID_SOURCE"; return nullptr; }
    std::array<char, 512> message {};
    tqex_prepared_multi_distinct_window_state *raw = nullptr;
    const auto status = f.create(&spec, device_index, &raw, message.data(), message.size());
    std::unique_ptr<tqex_prepared_multi_distinct_window_state, decltype(f.destroy)> guard(raw, f.destroy);
    const auto fail = [&](const char *fallback) {
        error = message[0] ? string(message.data()) : fallback;
        return shared_ptr<NativePreparedMultiDistinctWindowProgram>();
    };
    if (status != 0 || !raw) return fail("PREPARED_MULTI_DISTINCT_CREATE_FAILED");
    if (f.prepare(raw, batch, snapshot, message.data(), message.size()) != 0) return fail("PREPARED_MULTI_DISTINCT_PREPARE_FAILED");
    if (f.capture(raw, message.data(), message.size()) != 0) return fail("PREPARED_MULTI_DISTINCT_CAPTURE_FAILED");
    tqex_prepared_multi_distinct_window_metrics metrics {};
    if (f.metrics(raw, &metrics, sizeof(metrics), message.data(), message.size()) != 0) return fail("PREPARED_MULTI_DISTINCT_METRICS_FAILED");
    if (!metrics.captured) { error = "PREPARED_MULTI_DISTINCT_CAPTURE_UNAVAILABLE"; return nullptr; }
    if (!ValidMetrics(metrics, spec) || metrics.row_count != batch_row_count(batch) || metrics.replay_count ||
        metrics.output_ready || metrics.last_replay_used_graph) { error = "PREPARED_MULTI_DISTINCT_INVALID_METRICS"; return nullptr; }
    vector<tqex_multi_key_count_once_domain> domains(spec.window.key_count);
    for (int32_t i = 0; i < spec.window.key_count; ++i) {
        if (spec.window.keys[i].scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) continue;
        tqex_dictionary_domain domain {};
        if (f.domain(batch, spec.window.keys[i].slot, &domain, message.data(), message.size()) != 0)
            return fail("PREPARED_MULTI_DISTINCT_DOMAIN_FAILED");
        if (!domain.id || domain.cardinality < 0 || domain.cardinality > std::numeric_limits<int32_t>::max() ||
            domain.semantics != TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
            error = "PREPARED_MULTI_DISTINCT_INVALID_DOMAIN"; return nullptr;
        }
        domains[i] = {domain.id, domain.cardinality, domain.semantics};
    }
    auto program = make_shared_ptr<NativePreparedMultiDistinctWindowProgram>(shared_from_this(), raw,
        f.replay, f.export_rows, f.metrics, f.destroy, spec, snapshot, metrics, std::move(domains));
    guard.release(); return program;
}
tqex_prepared_multi_distinct_window_metrics NativeAggregateBackend::PreparedMultiDistinctWindowMetrics(
    const NativePreparedMultiDistinctWindowProgram &program) const {
    if (program.backend->ModuleIdentity() != ModuleIdentity() || program.backend->DeviceIndex() != device_index)
        throw InvalidInputException("PREPARED_MULTI_DISTINCT_BACKEND_MISMATCH");
    std::array<char, 512> error {}; tqex_prepared_multi_distinct_window_metrics m {};
    if (program.metrics(program.state, &m, sizeof(m), error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_MULTI_DISTINCT_METRICS_FAILED: " + string(error.data()));
    if (!ValidMetrics(m, program.spec) || m.row_count != program.admission.row_count ||
        m.group_count != program.admission.group_count || m.pair_count != program.admission.pair_count ||
        m.group_stripe_count != program.admission.group_stripe_count ||
        m.pair_stripe_count != program.admission.pair_stripe_count ||
        m.distinct_stripe_count != program.admission.distinct_stripe_count ||
        m.prepare_estimated_bytes != program.admission.prepare_estimated_bytes ||
        m.base_retained_bytes != program.admission.base_retained_bytes ||
        m.private_pool_bytes != program.admission.private_pool_bytes || m.retained_bytes != program.ReservedBytes())
        throw ExecutorException("PREPARED_MULTI_DISTINCT_INVALID_METRICS");
    return m;
}
vector<tqex_multi_key_count_once_row> NativeAggregateBackend::ExecutePreparedMultiDistinctWindow(
    const NativePreparedMultiDistinctWindowProgram &program, const tqex_batch_state *batch, uint64_t snapshot) const {
    if (!batch || !snapshot || snapshot != program.snapshot)
        throw InvalidInputException("PREPARED_MULTI_DISTINCT_SNAPSHOT_MISMATCH");
    const auto before = PreparedMultiDistinctWindowMetrics(program);
    if (before.replay_count == std::numeric_limits<int64_t>::max()) throw ExecutorException("multi DISTINCT replay counter overflow");
    std::array<char, 512> error {};
    if (program.replay(program.state, batch, snapshot, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_MULTI_DISTINCT_REPLAY_FAILED: " + string(error.data()));
    vector<tqex_multi_key_count_once_row> rows(NumericCast<idx_t>(before.output_capacity));
    vector<int64_t> activity(NumericCast<idx_t>(before.output_capacity));
    vector<tqex_multi_key_count_once_domain> domains(program.domains.size()); int64_t written = 0;
    if (program.export_rows(program.state, rows.empty() ? nullptr : rows.data(), before.output_capacity,
        activity.empty() ? nullptr : activity.data(), before.output_capacity, domains.data(), NumericCast<int64_t>(domains.size()), &written, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_MULTI_DISTINCT_EXPORT_FAILED: " + string(error.data()));
    const auto after = PreparedMultiDistinctWindowMetrics(program);
    if (!after.output_ready || !after.last_replay_used_graph || after.replay_count != before.replay_count + 1 ||
        written < 0 || written > before.output_capacity) throw ExecutorException("PREPARED_MULTI_DISTINCT_INVALID_OUTPUT_METADATA");
    for (idx_t i = 0; i < domains.size(); ++i)
        if (!SameDomain(domains[i], program.domains[i])) throw ExecutorException("PREPARED_MULTI_DISTINCT_OUTPUT_DOMAIN_MISMATCH");
    rows.resize(NumericCast<idx_t>(written));
    std::set<vector<int64_t>> seen;
    const tqex_multi_key_count_once_row *previous = nullptr;
    idx_t output_index = 0;
    int64_t total_activity = 0;
    for (const auto &row : rows) {
        const auto count = activity[output_index++];
        if (count <= 0 || count > after.row_count || row.count < 0 || row.count > count ||
            count > after.row_count - total_activity)
            throw ExecutorException("invalid prepared multi DISTINCT activity/count result");
        total_activity += count;
        vector<int64_t> identity;
        for (int32_t i = 0; i < 8; ++i) {
            const auto value = row.key_values[i], valid = row.key_validity[i];
            if ((valid != 0 && valid != 1) || (!valid && value != 0) ||
                (i >= program.spec.window.key_count && (valid || value))) throw ExecutorException("invalid multi DISTINCT key lane");
            if (i >= program.spec.window.key_count) continue;
            const auto type = program.spec.window.keys[i].scalar_type;
            if (valid && ((type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING &&
                           (value < 0 || value >= domains[i].cardinality)) ||
                          (type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 &&
                           (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()))))
                throw ExecutorException("invalid multi DISTINCT key value");
            identity.push_back(valid); identity.push_back(value);
        }
        if (!seen.insert(identity).second) throw ExecutorException("duplicate multi DISTINCT output key");
        if (previous) {
            bool invalid = program.spec.window.descending ? row.count > previous->count : row.count < previous->count;
            if (row.count == previous->count) {
                int comparison = 0;
                for (int32_t i = 0; !comparison && i < program.spec.window.key_count; ++i) {
                    const auto left_valid = previous->key_validity[i], right_valid = row.key_validity[i];
                    if (left_valid != right_valid) comparison =
                        (program.spec.window.keys[i].nulls_first ? !left_valid : left_valid) ? -1 : 1;
                    else if (left_valid && previous->key_values[i] != row.key_values[i])
                        comparison = previous->key_values[i] < row.key_values[i] ? -1 : 1;
                }
                invalid |= comparison >= 0;
            }
            if (invalid) throw ExecutorException("invalid multi DISTINCT result ordering");
        }
        previous = &row;
    }
    return rows;
}
} // namespace tqex
} // namespace duckdb
