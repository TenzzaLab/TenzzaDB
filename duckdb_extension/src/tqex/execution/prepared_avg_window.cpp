// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_avg_window.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/common/dl.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <utility>

static_assert(sizeof(tqex_prepared_avg_window_metrics) == 112, "prepared AVG metrics ABI");
static_assert(sizeof(tqex_prepared_avg_window_row) == 48, "prepared AVG row ABI");

namespace duckdb {
namespace tqex {
namespace {
struct Functions {
    decltype(&tqex_prepared_avg_window_create) create = nullptr;
    decltype(&tqex_prepared_avg_window_prepare) prepare = nullptr;
    decltype(&tqex_prepared_avg_window_capture) capture = nullptr;
    decltype(&tqex_prepared_avg_window_replay) replay = nullptr;
    decltype(&tqex_prepared_avg_window_export) export_rows = nullptr;
    decltype(&tqex_prepared_avg_window_get_metrics) metrics = nullptr;
    decltype(&tqex_prepared_avg_window_get_value_domain) domain = nullptr;
    decltype(&tqex_prepared_avg_window_destroy) destroy = nullptr;
    bool Load(void *handle) {
        const auto version = reinterpret_cast<decltype(&tqex_prepared_avg_window_c_api_version)>(
            dlsym(handle, "tqex_prepared_avg_window_c_api_version"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_prepared_avg_window_create"));
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "tqex_prepared_avg_window_prepare"));
        capture = reinterpret_cast<decltype(capture)>(dlsym(handle, "tqex_prepared_avg_window_capture"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_prepared_avg_window_replay"));
        export_rows = reinterpret_cast<decltype(export_rows)>(dlsym(handle, "tqex_prepared_avg_window_export"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_prepared_avg_window_get_metrics"));
        domain = reinterpret_cast<decltype(domain)>(dlsym(handle, "tqex_prepared_avg_window_get_value_domain"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_prepared_avg_window_destroy"));
        return version && version() == TQEX_PREPARED_AVG_WINDOW_C_API_VERSION && create && prepare &&
            capture && replay && export_rows && metrics && domain && destroy;
    }
};
bool SameDomain(const tqex_dictionary_domain &a, const tqex_dictionary_domain &b) {
    return a.id == b.id && a.cardinality == b.cardinality && a.semantics == b.semantics;
}
bool ValidMetrics(const tqex_prepared_avg_window_metrics &m, const tqex_prepared_avg_window_spec &s) {
    const auto magnitude = std::max(-static_cast<__int128>(m.observed_min), static_cast<__int128>(m.observed_max));
    return m.struct_size == sizeof(m) && m.abi_version == TQEX_PREPARED_AVG_WINDOW_C_API_VERSION &&
        m.prepared == 1 && m.captured == 1 && m.capture_fallback == 0 &&
        (m.last_replay_used_graph == 0 || m.last_replay_used_graph == 1) && m.replay_count >= 0 &&
        (!m.last_replay_used_graph || m.replay_count > 0) &&
        s.min_activity_count > 0 && s.max_candidates > 0 && s.max_candidates <= TQEX_PREPARED_AVG_WINDOW_MAX_CANDIDATES &&
        m.row_count >= 0 && m.row_count <= s.max_input_rows && m.row_count <= TQEX_PREPARED_AVG_WINDOW_MAX_ROWS &&
        m.group_count >= 0 && m.group_count <= m.row_count &&
        m.candidate_capacity == std::min(m.group_count, m.row_count / s.min_activity_count) &&
        m.candidate_capacity <= s.max_candidates && m.observed_min <= m.observed_max &&
        m.max_abs_value >= 0 && magnitude == m.max_abs_value &&
        magnitude * m.row_count <= (static_cast<__int128>(1) << 53) &&
        magnitude <= (static_cast<__int128>(1) << 53) &&
        m.producer_lut_bytes >= 0 && m.producer_lut_bytes <= s.max_transform_lut_cache_bytes &&
        (s.value_kind != TQEX_PREPARED_AVG_RAW_INTEGER || m.producer_lut_bytes == 0) &&
        (s.value_kind != TQEX_PREPARED_AVG_DICTIONARY_UTF8_LENGTH || m.observed_min >= 0) &&
        m.prepare_workspace_bytes >= 0 && m.prepare_workspace_bytes <= s.max_workspace_bytes &&
        m.resident_payload_bytes >= m.producer_lut_bytes && m.resident_payload_bytes <= s.max_workspace_bytes &&
        m.private_pool_bytes >= 0 && m.private_pool_bytes <= m.resident_payload_bytes;
}
bool InvalidKeyOrder(const tqex_prepared_avg_window_row &left, const tqex_prepared_avg_window_row &right) {
    if (left.key_validity != right.key_validity) return !left.key_validity;
    return left.key_validity && left.key_value >= right.key_value;
}
} // namespace

NativePreparedAvgWindowProgram::NativePreparedAvgWindowProgram(shared_ptr<NativeAggregateBackend> owner,
    shared_ptr<NativeStringDictionaryProgram> dictionary, tqex_prepared_avg_window_state *raw,
    decltype(&tqex_prepared_avg_window_replay) replay_p,
    decltype(&tqex_prepared_avg_window_export) export_p,
    decltype(&tqex_prepared_avg_window_get_metrics) metrics_p,
    decltype(&tqex_prepared_avg_window_get_value_domain) domain_p,
    decltype(&tqex_prepared_avg_window_destroy) destroy_p, const tqex_prepared_avg_window_spec &spec_p,
    uint64_t snapshot_p, const tqex_prepared_avg_window_metrics &admission_p, const tqex_dictionary_domain &source_domain)
    : backend(std::move(owner)), source_dictionary(std::move(dictionary)), state(raw), replay(replay_p),
      export_rows(export_p), metrics(metrics_p), value_domain(domain_p), destroy(destroy_p),
      spec(spec_p), snapshot(snapshot_p), admission(admission_p), domain(source_domain) {}
NativePreparedAvgWindowProgram::~NativePreparedAvgWindowProgram() { destroy(state); }
int64_t NativePreparedAvgWindowProgram::ReservedBytes() const { return admission.resident_payload_bytes; }
const tqex_prepared_avg_window_spec &NativePreparedAvgWindowProgram::Spec() const { return spec; }
const tqex_dictionary_domain &NativePreparedAvgWindowProgram::SourceDomain() const { return domain; }

shared_ptr<NativePreparedAvgWindowProgram> NativeAggregateBackend::TryCreatePreparedAvgWindow(
    const tqex_prepared_avg_window_spec &spec, const tqex_batch_state *batch,
    shared_ptr<NativeStringDictionaryProgram> dictionary, uint64_t snapshot, string &error) {
    error.clear(); Functions f;
    if (!f.Load(handle)) { error = "PREPARED_AVG_CAPABILITY_UNAVAILABLE"; return nullptr; }
    if (!batch || !batch_row_count || !batch_device_index || batch_device_index(batch) != device_index ||
        !snapshot || device_index < 0) { error = "PREPARED_AVG_INVALID_SOURCE"; return nullptr; }
    const auto length = spec.value_kind == TQEX_PREPARED_AVG_DICTIONARY_UTF8_LENGTH;
    if (bool(dictionary) != length || (dictionary && dictionary->destroy != string_dictionary_destroy)) {
        error = "PREPARED_AVG_DICTIONARY_OWNER_MISMATCH"; return nullptr;
    }
    tqex_dictionary_domain expected {};
    if (dictionary) {
        try {
            const auto source = StringDictionaryDomainInfo(*dictionary);
            if (!source.id || source.cardinality < 0 || source.device_index != device_index ||
                source.semantics != TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
                error = "PREPARED_AVG_INVALID_DICTIONARY_DOMAIN"; return nullptr;
            }
            expected = {source.id, source.cardinality, source.semantics};
        } catch (const std::exception &exception) {
            error = "PREPARED_AVG_DICTIONARY_DOMAIN_FAILED: " + string(exception.what());
            return nullptr;
        }
    }
    std::array<char, 512> message {};
    tqex_prepared_avg_window_state *raw = nullptr;
    const auto status = f.create(&spec, device_index, &raw, message.data(), message.size());
    std::unique_ptr<tqex_prepared_avg_window_state, decltype(f.destroy)> guard(raw, f.destroy);
    const auto fail = [&](const char *fallback) {
        error = message[0] ? string(message.data()) : fallback;
        return shared_ptr<NativePreparedAvgWindowProgram>();
    };
    if (status != 0 || !raw) return fail("PREPARED_AVG_CREATE_FAILED");
    if (f.prepare(raw, batch, dictionary ? dictionary->state : nullptr, snapshot, message.data(), message.size()) != 0)
        return fail("PREPARED_AVG_PREPARE_FAILED");
    if (f.capture(raw, message.data(), message.size()) != 0) return fail("PREPARED_AVG_CAPTURE_FAILED");
    tqex_prepared_avg_window_metrics metrics {};
    if (f.metrics(raw, &metrics, sizeof(metrics), message.data(), message.size()) != 0)
        return fail("PREPARED_AVG_METRICS_FAILED");
    if (!metrics.captured) { error = "PREPARED_AVG_CAPTURE_UNAVAILABLE"; return nullptr; }
    if (!ValidMetrics(metrics, spec) || metrics.row_count != batch_row_count(batch) || metrics.replay_count ||
        metrics.last_replay_used_graph) { error = "PREPARED_AVG_INVALID_METRICS"; return nullptr; }
    tqex_dictionary_domain domain {};
    if (f.domain(raw, &domain, message.data(), message.size()) != 0) return fail("PREPARED_AVG_DOMAIN_FAILED");
    if (!SameDomain(expected, domain)) { error = "PREPARED_AVG_VALUE_DOMAIN_MISMATCH"; return nullptr; }
    auto program = make_shared_ptr<NativePreparedAvgWindowProgram>(shared_from_this(), std::move(dictionary), raw,
        f.replay, f.export_rows, f.metrics, f.domain, f.destroy, spec, snapshot, metrics, domain);
    guard.release(); return program;
}

tqex_prepared_avg_window_metrics NativeAggregateBackend::PreparedAvgWindowMetrics(
    const NativePreparedAvgWindowProgram &program) const {
    if (program.backend->ModuleIdentity() != ModuleIdentity() || program.backend->DeviceIndex() != device_index)
        throw InvalidInputException("PREPARED_AVG_BACKEND_MISMATCH");
    std::array<char, 512> error {}; tqex_prepared_avg_window_metrics m {};
    if (program.metrics(program.state, &m, sizeof(m), error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_AVG_METRICS_FAILED: " + string(error.data()));
    const auto &a = program.admission;
    if (!ValidMetrics(m, program.spec) || m.row_count != a.row_count || m.group_count != a.group_count ||
        m.candidate_capacity != a.candidate_capacity || m.observed_min != a.observed_min ||
        m.observed_max != a.observed_max || m.max_abs_value != a.max_abs_value ||
        m.producer_lut_bytes != a.producer_lut_bytes || m.prepare_workspace_bytes != a.prepare_workspace_bytes ||
        m.resident_payload_bytes != a.resident_payload_bytes || m.private_pool_bytes != a.private_pool_bytes)
        throw ExecutorException("PREPARED_AVG_INVALID_METRICS");
    return m;
}

vector<tqex_prepared_avg_window_row> NativeAggregateBackend::ExecutePreparedAvgWindow(
    const NativePreparedAvgWindowProgram &program, const tqex_batch_state *batch, uint64_t snapshot) const {
    if (!batch || !snapshot || snapshot != program.snapshot)
        throw InvalidInputException("PREPARED_AVG_SNAPSHOT_MISMATCH");
    const auto before = PreparedAvgWindowMetrics(program);
    if (before.replay_count == std::numeric_limits<int64_t>::max()) throw ExecutorException("prepared AVG replay overflow");
    if (program.source_dictionary) {
        const auto current = StringDictionaryDomainInfo(*program.source_dictionary);
        if (current.device_index != device_index || current.id != program.domain.id ||
            current.cardinality != program.domain.cardinality || current.semantics != program.domain.semantics)
            throw InvalidInputException("PREPARED_AVG_DICTIONARY_OWNER_CHANGED");
    }
    std::array<char, 512> error {};
    if (program.replay(program.state, batch, snapshot, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_AVG_REPLAY_FAILED: " + string(error.data()));
    const auto capacity = std::min(program.spec.limit,
        std::max<int64_t>(0, before.candidate_capacity - program.spec.offset));
    vector<tqex_prepared_avg_window_row> rows(NumericCast<idx_t>(capacity));
    int64_t written = 0;
    if (program.export_rows(program.state, rows.empty() ? nullptr : rows.data(), capacity,
                            &written, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_AVG_EXPORT_FAILED: " + string(error.data()));
    const auto after = PreparedAvgWindowMetrics(program);
    tqex_dictionary_domain domain {};
    if (program.value_domain(program.state, &domain, error.data(), error.size()) != 0 ||
        !SameDomain(domain, program.domain)) throw ExecutorException("PREPARED_AVG_OUTPUT_DOMAIN_MISMATCH");
    if (!after.last_replay_used_graph || after.replay_count != before.replay_count + 1 ||
        written < 0 || written > capacity) throw ExecutorException("PREPARED_AVG_INVALID_OUTPUT_METADATA");
    rows.resize(NumericCast<idx_t>(written));
    std::set<std::pair<int32_t, int64_t>> seen;
    const tqex_prepared_avg_window_row *previous = nullptr;
    int64_t total_activity = 0;
    for (const auto &row : rows) {
        if ((row.key_validity != 0 && row.key_validity != 1) || (!row.key_validity && row.key_value != 0) ||
            (row.avg_validity != 0 && row.avg_validity != 1) || row.activity_count < program.spec.min_activity_count ||
            row.activity_count > after.row_count - total_activity || row.value_count < 0 || row.value_count > row.activity_count ||
            bool(row.avg_validity) != (row.value_count > 0) || !std::isfinite(row.avg_value))
            throw ExecutorException("PREPARED_AVG_INVALID_RESULT_FLAGS_COUNTS");
        total_activity += row.activity_count;
        if (row.key_validity && program.spec.key_scalar_type == TQEX_BATCH_SCALAR_INT32 &&
            (row.key_value < std::numeric_limits<int32_t>::min() || row.key_value > std::numeric_limits<int32_t>::max()))
            throw ExecutorException("PREPARED_AVG_KEY_RANGE");
        if (!seen.insert(std::make_pair(row.key_validity, row.key_value)).second)
            throw ExecutorException("PREPARED_AVG_DUPLICATE_KEY");
        if (static_cast<__int128>(row.sum_value) < static_cast<__int128>(after.observed_min) * row.value_count ||
            static_cast<__int128>(row.sum_value) > static_cast<__int128>(after.observed_max) * row.value_count)
            throw ExecutorException("PREPARED_AVG_SUM_RANGE");
        // DuckDB INTEGER and BIGINT AVG both use the HUGEINT average
        // operation's long-double division; the resident INT32 carrier must
        // not be confused with SQL SMALLINT's different registration.
        const auto expected = row.value_count == 0 ? 0.0 :
            static_cast<double>(static_cast<long double>(row.sum_value) / static_cast<long double>(row.value_count));
        if (row.avg_value != expected || (!row.avg_validity && std::signbit(row.avg_value)))
            throw ExecutorException("PREPARED_AVG_TYPED_RESULT_MISMATCH");
        if (previous) {
            bool invalid = false;
            if (previous->avg_validity != row.avg_validity)
                invalid = program.spec.nulls_first ? bool(previous->avg_validity) : !previous->avg_validity;
            else if (row.avg_validity && previous->avg_value != row.avg_value)
                invalid = program.spec.descending ? previous->avg_value < row.avg_value : previous->avg_value > row.avg_value;
            else invalid = InvalidKeyOrder(*previous, row);
            if (invalid) throw ExecutorException("PREPARED_AVG_INVALID_RESULT_ORDER");
        }
        previous = &row;
    }
    return rows;
}
} // namespace tqex
} // namespace duckdb
