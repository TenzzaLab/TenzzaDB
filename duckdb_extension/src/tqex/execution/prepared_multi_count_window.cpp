// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_multi_count_window.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/common/dl.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <utility>
namespace duckdb {
namespace tqex {
namespace {
static_assert(sizeof(tqex_prepared_multi_count_key_transform_metrics) == 32,
              "prepared multi COUNT key transform metadata must be 32 bytes");
static_assert(sizeof(tqex_prepared_multi_count_case_key_spec) == 48, "prepared multi COUNT CASE descriptor size");
static_assert(sizeof(tqex_prepared_multi_count_case_metrics) == 32, "prepared multi COUNT CASE metrics size");
struct Functions {
    decltype(&tqex_prepared_multi_count_window_create) create = nullptr;
    decltype(&tqex_prepared_multi_count_window_prepare) prepare = nullptr;
    decltype(&tqex_prepared_multi_count_window_capture) capture = nullptr;
    decltype(&tqex_prepared_multi_count_window_replay) replay = nullptr;
    decltype(&tqex_prepared_multi_count_window_export) export_rows = nullptr;
    decltype(&tqex_prepared_multi_count_window_get_metrics) metrics = nullptr;
    decltype(&tqex_prepared_multi_count_window_destroy) destroy = nullptr;
    decltype(&tqex_batch_query_dictionary_domain) domain = nullptr;
    decltype(&tqex_prepared_multi_count_window_create_with_key_transforms) create_transformed = nullptr;
    decltype(&tqex_prepared_multi_count_window_get_key_transform_metrics) transform_metrics = nullptr;
    decltype(&tqex_prepared_multi_count_window_create_with_case_key) create_case = nullptr;
    decltype(&tqex_prepared_multi_count_window_prepare_with_case_dictionary) prepare_case = nullptr;
    decltype(&tqex_prepared_multi_count_window_get_case_metrics) case_metrics = nullptr;
    bool LoadCase(void *handle) {
        create_case = reinterpret_cast<decltype(create_case)>(dlsym(handle, "tqex_prepared_multi_count_window_create_with_case_key"));
        prepare_case = reinterpret_cast<decltype(prepare_case)>(dlsym(handle, "tqex_prepared_multi_count_window_prepare_with_case_dictionary"));
        case_metrics = reinterpret_cast<decltype(case_metrics)>(dlsym(handle, "tqex_prepared_multi_count_window_get_case_metrics"));
        return create_case && prepare_case && case_metrics;
    }
    bool LoadKeyTransforms(void *handle) {
        create_transformed = reinterpret_cast<decltype(create_transformed)>(
            dlsym(handle, "tqex_prepared_multi_count_window_create_with_key_transforms"));
        transform_metrics = reinterpret_cast<decltype(transform_metrics)>(
            dlsym(handle, "tqex_prepared_multi_count_window_get_key_transform_metrics"));
        return create_transformed && transform_metrics;
    }
    bool Load(void *handle) {
        const auto version = reinterpret_cast<decltype(&tqex_prepared_multi_count_window_c_api_version)>(
            dlsym(handle, "tqex_prepared_multi_count_window_c_api_version"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_prepared_multi_count_window_create"));
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "tqex_prepared_multi_count_window_prepare"));
        capture = reinterpret_cast<decltype(capture)>(dlsym(handle, "tqex_prepared_multi_count_window_capture"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_prepared_multi_count_window_replay"));
        export_rows = reinterpret_cast<decltype(export_rows)>(dlsym(handle, "tqex_prepared_multi_count_window_export"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_prepared_multi_count_window_get_metrics"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_prepared_multi_count_window_destroy"));
        domain = reinterpret_cast<decltype(domain)>(dlsym(handle, "tqex_batch_query_dictionary_domain"));
        return version && version() == TQEX_PREPARED_MULTI_COUNT_WINDOW_C_API_VERSION && create && prepare &&
            capture && replay && export_rows && metrics && destroy && domain;
    }
};
bool SameDomain(const tqex_multi_key_count_once_domain &a, const tqex_multi_key_count_once_domain &b) {
    return a.id == b.id && a.cardinality == b.cardinality && a.semantics == b.semantics;
}
bool ValidMetrics(const tqex_prepared_multi_count_window_metrics &m, const tqex_prepared_multi_count_window_spec &s) {
    return m.prepared == 1 && m.capture_attempted == 1 && m.captured == 1 && m.capture_fallback == 0 &&
        (m.output_ready == 0 || m.output_ready == 1) &&
        (m.last_replay_used_graph == 0 || m.last_replay_used_graph == 1) && m.replay_count >= 0 &&
        (!m.output_ready || (m.last_replay_used_graph && m.replay_count > 0)) &&
        m.row_count >= 0 && m.row_count <= s.max_input_rows && m.group_count >= 0 && m.group_count <= m.row_count &&
        m.stripe_count >= m.group_count && m.stripe_count <= m.group_count + m.row_count / 128 &&
        m.output_capacity == std::max<int64_t>(0, std::min(m.group_count, s.window.limit + s.window.offset) - s.window.offset) &&
        m.prepare_estimated_bytes >= 0 && m.prepare_estimated_bytes <= s.max_workspace_bytes &&
        m.base_retained_bytes >= 0 && m.private_pool_bytes >= 0 && m.retained_bytes >= m.base_retained_bytes &&
        m.retained_bytes - m.base_retained_bytes == m.private_pool_bytes && m.retained_bytes <= s.max_workspace_bytes;
}
bool ValidTransformMetrics(const tqex_prepared_multi_count_key_transform_metrics &m,
                           const vector<int32_t> &kinds,
                           const tqex_prepared_multi_count_window_metrics &base) {
    const auto count = std::count(kinds.begin(), kinds.end(),
        TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP);
    const auto expected_estimate = static_cast<__int128>(count) *
        (static_cast<__int128>(base.row_count) * 64 + 65536);
    const auto minimum_payload = static_cast<__int128>(count) * base.row_count * 9;
    return m.struct_size == sizeof(m) &&
        m.abi_version == TQEX_PREPARED_MULTI_COUNT_KEY_TRANSFORM_METRICS_VERSION &&
        m.transformed_key_count == count && m.feature_payload_bytes >= minimum_payload &&
        m.feature_payload_bytes <= m.producer_prepare_estimated_bytes &&
        m.feature_payload_bytes <= base.base_retained_bytes &&
        m.producer_prepare_estimated_bytes == expected_estimate &&
        m.producer_prepare_estimated_bytes <= base.prepare_estimated_bytes &&
        (count != 0 || m.feature_payload_bytes == 0);
}
bool ValidCaseDescriptor(const tqex_prepared_multi_count_case_key_spec &c,
                         const tqex_prepared_multi_count_window_spec &spec) {
    return c.struct_size == sizeof(c) && c.abi_version == TQEX_PREPARED_MULTI_COUNT_CASE_KEY_VERSION &&
        c.key_index >= 0 && c.key_index < spec.window.key_count && c.left_slot >= 0 && c.right_slot >= 0 &&
        c.source_slot >= 0 && (c.predicate_kind == TQEX_PREPARED_MULTI_COUNT_CASE_INT32_EQ_AND ||
                               c.predicate_kind == TQEX_PREPARED_MULTI_COUNT_CASE_INT64_EQ_AND) && c.reserved == 0 &&
        (c.predicate_kind == TQEX_PREPARED_MULTI_COUNT_CASE_INT64_EQ_AND ||
         (c.left_constant >= std::numeric_limits<int32_t>::min() &&
          c.left_constant <= std::numeric_limits<int32_t>::max() &&
          c.right_constant >= std::numeric_limits<int32_t>::min() &&
          c.right_constant <= std::numeric_limits<int32_t>::max())) &&
        spec.window.keys[c.key_index].scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING &&
        spec.window.keys[c.key_index].slot == c.source_slot;
}
bool ValidCaseInfo(const NativeStringCaseDictionaryInfo &info,
                   const tqex_multi_key_count_once_domain &source, int32_t device) {
    const auto new_bytes = (static_cast<__int128>(source.cardinality) + 2) * 8 +
        static_cast<__int128>(source.cardinality) * 4;
    return source.id && source.cardinality >= 0 && source.cardinality <= std::numeric_limits<int32_t>::max() &&
        source.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
        info.source_domain.id == source.id && info.source_domain.cardinality == source.cardinality &&
        info.source_domain.semantics == source.semantics && info.source_domain.device_index == device &&
        info.constant_dictionary_code == 0 && info.lineage_version == TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION &&
        info.derived_domain_id != 0 && info.derived_cardinality > 0 &&
        info.derived_cardinality <= std::numeric_limits<int32_t>::max() && info.derived_string_bytes >= 0 &&
        info.derived_semantics == source.semantics &&
        (info.reused_source_domain
            ? info.derived_domain_id == source.id && info.derived_cardinality == source.cardinality && info.resident_payload_bytes == 0
            : info.derived_domain_id != source.id && info.derived_cardinality == source.cardinality + 1 &&
              info.resident_payload_bytes == new_bytes);
}
bool ValidCaseMetrics(const tqex_prepared_multi_count_case_metrics &m,
                      const tqex_prepared_multi_count_window_metrics &base) {
    return m.struct_size == sizeof(m) && m.abi_version == TQEX_PREPARED_MULTI_COUNT_CASE_KEY_VERSION &&
        m.producer_prepare_estimated_bytes == static_cast<__int128>(base.row_count) * 192 + 65536 &&
        m.producer_prepare_estimated_bytes <= base.prepare_estimated_bytes &&
        m.predicate_retained_bytes >= static_cast<__int128>(base.row_count) * 10 &&
        m.predicate_retained_bytes <= base.base_retained_bytes && m.feature_retained_bytes == 0;
}
} // namespace
NativePreparedMultiCountWindowProgram::NativePreparedMultiCountWindowProgram(
    shared_ptr<NativeAggregateBackend> owner, tqex_prepared_multi_count_window_state *raw,
    decltype(&tqex_prepared_multi_count_window_replay) replay_p,
    decltype(&tqex_prepared_multi_count_window_export) export_p,
    decltype(&tqex_prepared_multi_count_window_get_metrics) metrics_p,
    decltype(&tqex_prepared_multi_count_window_destroy) destroy_p,
    const tqex_prepared_multi_count_window_spec &spec_p, uint64_t snapshot_p,
    const tqex_prepared_multi_count_window_metrics &admission_p, vector<tqex_multi_key_count_once_domain> domains_p,
    vector<int32_t> kinds, decltype(&tqex_prepared_multi_count_window_get_key_transform_metrics) transform_metrics_p,
    const tqex_prepared_multi_count_key_transform_metrics &transform_admission_p)
    : backend(std::move(owner)), state(raw), replay(replay_p), export_rows(export_p), metrics(metrics_p),
      destroy(destroy_p), spec(spec_p), snapshot(snapshot_p), admission(admission_p), domains(std::move(domains_p)),
      key_transforms(std::move(kinds)), key_transform_metrics(transform_metrics_p),
      transform_admission(transform_admission_p) {}
NativePreparedMultiCountWindowProgram::~NativePreparedMultiCountWindowProgram() { destroy(state); }
int64_t NativePreparedMultiCountWindowProgram::ReservedBytes() const { return admission.retained_bytes; }
const tqex_prepared_multi_count_window_spec &NativePreparedMultiCountWindowProgram::Spec() const { return spec; }
const vector<tqex_multi_key_count_once_domain> &NativePreparedMultiCountWindowProgram::Domains() const { return domains; }
const vector<int32_t> &NativePreparedMultiCountWindowProgram::KeyTransforms() const { return key_transforms; }
const tqex_prepared_multi_count_key_transform_metrics &NativePreparedMultiCountWindowProgram::KeyTransformMetrics() const {
    return transform_admission;
}
const tqex_prepared_multi_count_case_key_spec *NativePreparedMultiCountWindowProgram::CaseSpec() const {
    return has_case ? &case_spec : nullptr;
}
const shared_ptr<NativeStringCaseDictionaryResult> &NativePreparedMultiCountWindowProgram::CaseDictionary() const {
    return case_dictionary;
}
const tqex_prepared_multi_count_case_metrics &NativePreparedMultiCountWindowProgram::CaseMetrics() const { return case_admission; }

shared_ptr<NativePreparedMultiCountWindowProgram> NativeAggregateBackend::TryCreatePreparedMultiCountWindow(
    const tqex_prepared_multi_count_window_spec &spec, const tqex_batch_state *batch, uint64_t snapshot, string &error,
    const vector<int32_t> *key_transforms, const tqex_prepared_multi_count_case_key_spec *case_spec,
    shared_ptr<NativeStringCaseDictionaryResult> category_payload) {
    error.clear(); Functions f;
    if (!f.Load(handle)) { error = "PREPARED_MULTI_COUNT_CAPABILITY_UNAVAILABLE"; return nullptr; }
    if (!batch || !batch_row_count || !snapshot || device_index < 0) { error = "PREPARED_MULTI_COUNT_INVALID_SOURCE"; return nullptr; }
    if (spec.window.key_count < 2 || spec.window.key_count > 8 ||
        (key_transforms && key_transforms->size() != NumericCast<idx_t>(spec.window.key_count))) {
        error = "PREPARED_MULTI_COUNT_INVALID_KEY_TRANSFORMS"; return nullptr;
    }
    vector<int32_t> kinds = key_transforms ? *key_transforms
        : vector<int32_t>(spec.window.key_count, TQEX_PREPARED_MULTI_COUNT_KEY_RAW);
    bool transformed = false;
    for (idx_t index = 0; index < kinds.size(); ++index) {
        if (kinds[index] == TQEX_PREPARED_MULTI_COUNT_KEY_RAW) continue;
        if (kinds[index] != TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP ||
            spec.window.keys[index].scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64) {
            error = "PREPARED_MULTI_COUNT_INVALID_KEY_TRANSFORMS"; return nullptr;
        }
        transformed = true;
    }
    if (transformed && !f.LoadKeyTransforms(handle)) {
        error = "PREPARED_MULTI_COUNT_KEY_TRANSFORM_CAPABILITY_UNAVAILABLE"; return nullptr;
    }
    if (bool(case_spec) != bool(category_payload) || (case_spec &&
        (transformed || !ValidCaseDescriptor(*case_spec, spec)))) {
        error = "PREPARED_MULTI_COUNT_INVALID_CASE_BINDING"; return nullptr;
    }
    tqex_multi_key_count_once_domain case_source {};
    std::array<char, 512> message {};
    if (case_spec) {
        if (!f.LoadCase(handle)) { error = "PREPARED_MULTI_COUNT_CASE_CAPABILITY_UNAVAILABLE"; return nullptr; }
        if (!category_payload->backend_anchor || category_payload->backend_anchor->ModuleIdentity() != ModuleIdentity() ||
            category_payload->backend_anchor->DeviceIndex() != device_index) {
            error = "PREPARED_MULTI_COUNT_CASE_BACKEND_MISMATCH"; return nullptr;
        }
        tqex_dictionary_domain source {};
        if (f.domain(batch, case_spec->source_slot, &source, message.data(), message.size()) != 0) {
            error = "PREPARED_MULTI_COUNT_CASE_SOURCE_DOMAIN_FAILED: " + string(message.data()); return nullptr;
        }
        case_source = {source.id, source.cardinality, source.semantics};
        if (!ValidCaseInfo(category_payload->Info(), case_source, device_index)) {
            error = "PREPARED_MULTI_COUNT_CASE_METADATA_MISMATCH"; return nullptr;
        }
    }
    tqex_prepared_multi_count_window_state *raw = nullptr;
    const auto status = case_spec
        ? f.create_case(&spec, case_spec, device_index, &raw, message.data(), message.size()) : transformed
        ? f.create_transformed(&spec, kinds.data(), NumericCast<int64_t>(kinds.size()), device_index,
                               &raw, message.data(), message.size())
        : f.create(&spec, device_index, &raw, message.data(), message.size());
    std::unique_ptr<tqex_prepared_multi_count_window_state, decltype(f.destroy)> guard(raw, f.destroy);
    const auto fail = [&](const char *fallback) {
        error = message[0] ? string(message.data()) : fallback;
        return shared_ptr<NativePreparedMultiCountWindowProgram>();
    };
    if (status != 0 || !raw) return fail("PREPARED_MULTI_COUNT_CREATE_FAILED");
    if (transformed) {
        tqex_prepared_multi_count_key_transform_metrics initial {};
        if (f.transform_metrics(raw, &initial, sizeof(initial), message.data(), message.size()) != 0)
            return fail("PREPARED_MULTI_COUNT_KEY_TRANSFORM_METRICS_FAILED");
        if (initial.abi_version != TQEX_PREPARED_MULTI_COUNT_KEY_TRANSFORM_METRICS_VERSION) {
            error = "PREPARED_MULTI_COUNT_KEY_TRANSFORM_CAPABILITY_UNAVAILABLE"; return nullptr;
        }
        if (initial.struct_size != sizeof(initial) || initial.transformed_key_count !=
            std::count(kinds.begin(), kinds.end(), TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP) ||
            initial.feature_payload_bytes != 0 || initial.producer_prepare_estimated_bytes != 0) {
            error = "PREPARED_MULTI_COUNT_INVALID_KEY_TRANSFORM_METRICS"; return nullptr;
        }
    }
    if (case_spec) {
        tqex_prepared_multi_count_case_metrics initial {};
        if (f.case_metrics(raw, &initial, sizeof(initial), message.data(), message.size()) != 0 ||
            initial.struct_size != sizeof(initial) || initial.abi_version != TQEX_PREPARED_MULTI_COUNT_CASE_KEY_VERSION ||
            initial.producer_prepare_estimated_bytes || initial.predicate_retained_bytes || initial.feature_retained_bytes)
            return fail("PREPARED_MULTI_COUNT_CASE_INITIAL_METRICS_INVALID");
    }
    const auto prepare_status = case_spec
        ? f.prepare_case(raw, batch, snapshot, category_payload->result, message.data(), message.size())
        : f.prepare(raw, batch, snapshot, message.data(), message.size());
    if (prepare_status != 0) return fail("PREPARED_MULTI_COUNT_PREPARE_FAILED");
    if (f.capture(raw, message.data(), message.size()) != 0) return fail("PREPARED_MULTI_COUNT_CAPTURE_FAILED");
    tqex_prepared_multi_count_window_metrics metrics {};
    if (f.metrics(raw, &metrics, message.data(), message.size()) != 0) return fail("PREPARED_MULTI_COUNT_METRICS_FAILED");
    if (!metrics.captured) { error = "PREPARED_MULTI_COUNT_CAPTURE_UNAVAILABLE"; return nullptr; }
    if (!ValidMetrics(metrics, spec) || metrics.row_count != batch_row_count(batch) || metrics.replay_count ||
        metrics.output_ready || metrics.last_replay_used_graph) { error = "PREPARED_MULTI_COUNT_INVALID_METRICS"; return nullptr; }
    tqex_prepared_multi_count_key_transform_metrics transform_metadata {};
    transform_metadata.struct_size = sizeof(transform_metadata);
    transform_metadata.abi_version = TQEX_PREPARED_MULTI_COUNT_KEY_TRANSFORM_METRICS_VERSION;
    if (transformed) {
        if (f.transform_metrics(raw, &transform_metadata, sizeof(transform_metadata), message.data(), message.size()) != 0)
            return fail("PREPARED_MULTI_COUNT_KEY_TRANSFORM_METRICS_FAILED");
        if (transform_metadata.abi_version != TQEX_PREPARED_MULTI_COUNT_KEY_TRANSFORM_METRICS_VERSION) {
            error = "PREPARED_MULTI_COUNT_KEY_TRANSFORM_CAPABILITY_UNAVAILABLE"; return nullptr;
        }
        if (!ValidTransformMetrics(transform_metadata, kinds, metrics)) {
            error = "PREPARED_MULTI_COUNT_INVALID_KEY_TRANSFORM_METRICS"; return nullptr;
        }
    }
    tqex_prepared_multi_count_case_metrics case_metadata {};
    if (case_spec && (f.case_metrics(raw, &case_metadata, sizeof(case_metadata), message.data(), message.size()) != 0 ||
                     !ValidCaseMetrics(case_metadata, metrics)))
        return fail("PREPARED_MULTI_COUNT_INVALID_CASE_METRICS");
    vector<tqex_multi_key_count_once_domain> domains(spec.window.key_count);
    for (int32_t i = 0; i < spec.window.key_count; ++i) {
        if (spec.window.keys[i].scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) continue;
        tqex_dictionary_domain domain {};
        if (f.domain(batch, spec.window.keys[i].slot, &domain, message.data(), message.size()) != 0)
            return fail("PREPARED_MULTI_COUNT_DOMAIN_FAILED");
        if (!domain.id || domain.cardinality < 0 || domain.cardinality > std::numeric_limits<int32_t>::max() ||
            domain.semantics != TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
            error = "PREPARED_MULTI_COUNT_INVALID_DOMAIN"; return nullptr;
        }
        domains[i] = {domain.id, domain.cardinality, domain.semantics};
        if (case_spec && i == case_spec->key_index) {
            if (!SameDomain(domains[i], case_source)) {
                error = "PREPARED_MULTI_COUNT_CASE_SOURCE_DOMAIN_CHANGED"; return nullptr;
            }
            const auto &derived = category_payload->Info();
            domains[i] = {derived.derived_domain_id, derived.derived_cardinality, derived.derived_semantics};
        }
    }
    auto program = make_shared_ptr<NativePreparedMultiCountWindowProgram>(shared_from_this(), raw,
        f.replay, f.export_rows, f.metrics, f.destroy, spec, snapshot, metrics, std::move(domains),
        std::move(kinds), f.transform_metrics, transform_metadata);
    guard.release();
    if (case_spec) {
        program->has_case = true;
        program->case_spec = *case_spec;
        program->case_source_domain = case_source;
        program->case_metrics = f.case_metrics;
        program->case_admission = case_metadata;
        // Preserve the aliasing control block returned by the category cache:
        // it owns both the metadata lease and the source registry publication.
        program->case_dictionary = std::move(category_payload);
    }
    return program;
}
tqex_prepared_multi_count_window_metrics NativeAggregateBackend::PreparedMultiCountWindowMetrics(
    const NativePreparedMultiCountWindowProgram &program) const {
    if (program.backend->ModuleIdentity() != ModuleIdentity() || program.backend->DeviceIndex() != device_index)
        throw InvalidInputException("PREPARED_MULTI_COUNT_BACKEND_MISMATCH");
    std::array<char, 512> error {}; tqex_prepared_multi_count_window_metrics m {};
    if (program.metrics(program.state, &m, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_MULTI_COUNT_METRICS_FAILED: " + string(error.data()));
    if (!ValidMetrics(m, program.spec) || m.row_count != program.admission.row_count ||
        m.group_count != program.admission.group_count || m.stripe_count != program.admission.stripe_count ||
        m.prepare_estimated_bytes != program.admission.prepare_estimated_bytes ||
        m.base_retained_bytes != program.admission.base_retained_bytes ||
        m.private_pool_bytes != program.admission.private_pool_bytes || m.retained_bytes != program.ReservedBytes())
        throw ExecutorException("PREPARED_MULTI_COUNT_INVALID_METRICS");
    if (program.key_transform_metrics) {
        tqex_prepared_multi_count_key_transform_metrics transform {};
        if (program.key_transform_metrics(program.state, &transform, sizeof(transform), error.data(), error.size()) != 0 ||
            !ValidTransformMetrics(transform, program.key_transforms, m) ||
            transform.feature_payload_bytes != program.transform_admission.feature_payload_bytes ||
            transform.producer_prepare_estimated_bytes != program.transform_admission.producer_prepare_estimated_bytes) {
            throw ExecutorException("PREPARED_MULTI_COUNT_INVALID_KEY_TRANSFORM_METRICS");
        }
    }
    if (program.has_case) {
        tqex_prepared_multi_count_case_metrics current {};
        if (!program.case_metrics || !program.case_dictionary ||
            !ValidCaseInfo(program.case_dictionary->Info(), program.case_source_domain, device_index) ||
            program.case_metrics(program.state, &current, sizeof(current), error.data(), error.size()) != 0 ||
            !ValidCaseMetrics(current, m) ||
            current.producer_prepare_estimated_bytes != program.case_admission.producer_prepare_estimated_bytes ||
            current.predicate_retained_bytes != program.case_admission.predicate_retained_bytes ||
            current.feature_retained_bytes != program.case_admission.feature_retained_bytes)
            throw ExecutorException("PREPARED_MULTI_COUNT_CASE_METADATA_CHANGED");
        const auto &info = program.case_dictionary->Info();
        const auto &domain = program.domains[NumericCast<idx_t>(program.case_spec.key_index)];
        if (domain.id != info.derived_domain_id || domain.cardinality != info.derived_cardinality ||
            domain.semantics != info.derived_semantics)
            throw ExecutorException("PREPARED_MULTI_COUNT_CASE_OUTPUT_DOMAIN_CHANGED");
    }
    return m;
}
vector<tqex_multi_key_count_once_row> NativeAggregateBackend::ExecutePreparedMultiCountWindow(
    const NativePreparedMultiCountWindowProgram &program, const tqex_batch_state *batch, uint64_t snapshot) const {
    if (!batch || !snapshot || snapshot != program.snapshot)
        throw InvalidInputException("PREPARED_MULTI_COUNT_SNAPSHOT_MISMATCH");
    // Opt-in phase trace; see TQEX_PREPARED_WINDOW_PHASE_TRACE. The export
    // call owns the device-to-host copy and the stream synchronize, so one
    // total cannot separate kernel replay from the host hand-off.
    const auto *trace_setting = std::getenv("TQEX_PREPARED_WINDOW_PHASE_TRACE");
    const bool phase_trace = trace_setting && std::strcmp(trace_setting, "1") == 0;
    const auto phase_start = std::chrono::steady_clock::now();
    auto phase_replay = phase_start;
    auto phase_export = phase_start;
    const auto before = PreparedMultiCountWindowMetrics(program);
    if (before.replay_count == std::numeric_limits<int64_t>::max()) throw ExecutorException("multi COUNT replay counter overflow");
    std::array<char, 512> error {};
    if (program.replay(program.state, batch, snapshot, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_MULTI_COUNT_REPLAY_FAILED: " + string(error.data()));
    if (phase_trace) phase_replay = std::chrono::steady_clock::now();
    vector<tqex_multi_key_count_once_row> rows(NumericCast<idx_t>(before.output_capacity));
    vector<tqex_multi_key_count_once_domain> domains(program.domains.size()); int64_t written = 0;
    if (program.export_rows(program.state, rows.empty() ? nullptr : rows.data(), before.output_capacity,
        domains.data(), NumericCast<int64_t>(domains.size()), &written, error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_MULTI_COUNT_EXPORT_FAILED: " + string(error.data()));
    if (phase_trace) phase_export = std::chrono::steady_clock::now();
    const auto after = PreparedMultiCountWindowMetrics(program);
    if (!after.output_ready || !after.last_replay_used_graph || after.replay_count != before.replay_count + 1 ||
        written < 0 || written > before.output_capacity) throw ExecutorException("PREPARED_MULTI_COUNT_INVALID_OUTPUT_METADATA");
    for (idx_t i = 0; i < domains.size(); ++i)
        if (!SameDomain(domains[i], program.domains[i])) throw ExecutorException("PREPARED_MULTI_COUNT_OUTPUT_DOMAIN_MISMATCH");
    rows.resize(NumericCast<idx_t>(written));
    std::set<vector<int64_t>> seen;
    const tqex_multi_key_count_once_row *previous = nullptr;
    for (const auto &row : rows) {
        if (row.count <= 0 || row.count > after.row_count) throw ExecutorException("invalid prepared multi COUNT result");
        vector<int64_t> identity;
        for (int32_t i = 0; i < 8; ++i) {
            const auto value = row.key_values[i], valid = row.key_validity[i];
            if ((valid != 0 && valid != 1) || (!valid && value != 0) ||
                (i >= program.spec.window.key_count && (valid || value))) throw ExecutorException("invalid multi COUNT key lane");
            if (i >= program.spec.window.key_count) continue;
            const auto type = program.spec.window.keys[i].scalar_type;
            if (valid && program.key_transforms[i] == TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP &&
                (value < 0 || value > 59)) throw ExecutorException("invalid prepared minute key value");
            if (valid && ((type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING &&
                           (value < 0 || value >= domains[i].cardinality)) ||
                          (type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 &&
                           (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()))))
                throw ExecutorException("invalid multi COUNT key value");
            identity.push_back(valid); identity.push_back(value);
        }
        if (!seen.insert(identity).second) throw ExecutorException("duplicate multi COUNT output key");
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
            if (invalid) throw ExecutorException("invalid multi COUNT result ordering");
        }
        previous = &row;
    }
    if (phase_trace) {
        const auto phase_end = std::chrono::steady_clock::now();
        const auto micros = [](const std::chrono::steady_clock::time_point &from,
                               const std::chrono::steady_clock::time_point &to) {
            return std::chrono::duration_cast<
                       std::chrono::duration<double, std::micro>>(to - from)
                .count();
        };
        std::fprintf(stderr,
            "TQEX_PREPARED_WINDOW_PHASE_TRACE phase=backend family=multi_count "
            "rows=%lld output=%lld graph=%d replay_us=%.1f export_us=%.1f "
            "validate_us=%.1f total_us=%.1f\n",
            static_cast<long long>(before.row_count),
            static_cast<long long>(written), int(after.last_replay_used_graph),
            micros(phase_start, phase_replay), micros(phase_replay, phase_export),
            micros(phase_export, phase_end), micros(phase_start, phase_end));
    }
    return rows;
}
} // namespace tqex
} // namespace duckdb
