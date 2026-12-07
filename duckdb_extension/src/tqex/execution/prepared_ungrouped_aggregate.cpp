// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_ungrouped_aggregate.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/common/dl.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <utility>

namespace duckdb {
namespace tqex {
static_assert(sizeof(tqex_prepared_ungrouped_aggregate_metrics) == 112, "ungrouped v1 metrics size differs");
static_assert(sizeof(tqex_prepared_ungrouped_aggregate_spec_v2) == 24, "ungrouped v2 spec size differs");
static_assert(sizeof(tqex_prepared_ungrouped_aggregate_sum_metrics) == 64, "ungrouped sum metrics size differs");
namespace {
struct Functions {
    decltype(&tqex_batch_row_count) row_count = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_create) create = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_prepare) prepare = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_capture) capture = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_replay) replay = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_export) export_results = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_get_metrics) metrics = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_destroy) destroy = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_create_v2) create_v2 = nullptr;
    decltype(&tqex_prepared_ungrouped_aggregate_get_sum_metrics) sum_metrics = nullptr;
    bool Load(void *handle) {
        // Scalar-only plans do not request sort/dictionary APIs, so the
        // backend's legacy feature-gated batch_row_count member may be null.
        // Resolve this family's own source-metadata capability explicitly.
        row_count = reinterpret_cast<decltype(row_count)>(dlsym(handle, "tqex_batch_row_count"));
        const auto version = reinterpret_cast<decltype(&tqex_prepared_ungrouped_aggregate_c_api_version)>(
            dlsym(handle, "tqex_prepared_ungrouped_aggregate_c_api_version"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_create"));
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_prepare"));
        capture = reinterpret_cast<decltype(capture)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_capture"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_replay"));
        export_results = reinterpret_cast<decltype(export_results)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_export"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_get_metrics"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_destroy"));
        return version && version() == TQEX_PREPARED_UNGROUPED_AGGREGATE_C_API_VERSION &&
            row_count && create && prepare && capture && replay && export_results && metrics && destroy;
    }
    bool LoadV2(void *handle) {
        if (!Load(handle)) return false;
        const auto version = reinterpret_cast<decltype(&tqex_prepared_ungrouped_aggregate_v2_c_api_version)>(
            dlsym(handle, "tqex_prepared_ungrouped_aggregate_v2_c_api_version"));
        create_v2 = reinterpret_cast<decltype(create_v2)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_create_v2"));
        sum_metrics = reinterpret_cast<decltype(sum_metrics)>(dlsym(handle, "tqex_prepared_ungrouped_aggregate_get_sum_metrics"));
        return version && version() == TQEX_PREPARED_UNGROUPED_AGGREGATE_V2_C_API_VERSION && create_v2 && sum_metrics;
    }
};
bool ValidSpecs(const vector<tqex_prepared_ungrouped_aggregate_spec> &specs) {
    if (specs.empty() || specs.size() > TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_SPECS) return false;
    std::map<int32_t, int32_t> sources;
    for (const auto &spec : specs) {
        if (spec.reserved) return false;
        if (spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            if (spec.input_slot != -1) return false;
            continue;
        }
        if ((spec.kind != TQEX_AGGREGATE_KIND_COUNT_VALUE && spec.kind != TQEX_AGGREGATE_KIND_MIN &&
             spec.kind != TQEX_AGGREGATE_KIND_MAX &&
             spec.kind != TQEX_AGGREGATE_KIND_COUNT_DISTINCT) || spec.input_slot < 0 ||
            (spec.scalar_type != TQEX_BATCH_SCALAR_INT32 && spec.scalar_type != TQEX_BATCH_SCALAR_INT64)) return false;
        const auto inserted = sources.emplace(spec.input_slot, spec.scalar_type);
        if (!inserted.second && inserted.first->second != spec.scalar_type) return false;
    }
    return true;
}
bool ValidMetrics(const tqex_prepared_ungrouped_aggregate_metrics &m,
                  const vector<tqex_prepared_ungrouped_aggregate_spec> &specs,
                  int64_t max_rows, int64_t budget, int32_t mode) {
    std::map<int32_t, int32_t> source_flags;
    for (const auto &spec : specs) {
        if (spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) continue;
        source_flags[spec.input_slot] |= spec.kind == TQEX_AGGREGATE_KIND_MIN ? 1 :
                                         spec.kind == TQEX_AGGREGATE_KIND_MAX ? 2 : 0;
    }
    int64_t pairs = 0;
    for (const auto &source : source_flags) pairs += source.second == 3;
    return m.struct_size == sizeof(m) && m.abi_version == TQEX_PREPARED_UNGROUPED_AGGREGATE_C_API_VERSION &&
        m.prepared == 1 && m.capture_attempted == 1 && m.captured == 1 && m.capture_fallback == 0 &&
        (m.last_replay_used_graph == 0 || m.last_replay_used_graph == 1) &&
        (!m.last_replay_used_graph || m.replay_count > 0) && m.selection_mode == mode &&
        m.row_count >= 0 && m.row_count <= max_rows && m.source_count == NumericCast<int64_t>(source_flags.size()) &&
        m.aggregate_count == NumericCast<int64_t>(specs.size()) && m.all_valid_source_count >= 0 &&
        m.all_valid_source_count <= m.source_count && m.aminmax_source_count >= 0 &&
        m.aminmax_source_count <= m.all_valid_source_count && m.aminmax_source_count <= pairs &&
        ((mode == TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY && m.row_count > 0) || m.aminmax_source_count == 0) &&
        m.replay_count >= 0 && m.prepare_estimated_bytes >= 0 && m.prepare_estimated_bytes <= budget &&
        m.base_retained_bytes >= 0 && m.private_pool_bytes >= 0 && m.retained_bytes >= m.base_retained_bytes &&
        m.retained_bytes - m.base_retained_bytes == m.private_pool_bytes && m.retained_bytes <= budget;
}
bool CountKind(int32_t kind) {
    // COUNT(DISTINCT) shares the count carrier contract: non-NULL, bounded by
    // the row count, and never forced to equal it.
    return kind == TQEX_AGGREGATE_KIND_COUNT_STAR || kind == TQEX_AGGREGATE_KIND_COUNT_VALUE ||
           kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT;
}
bool AdditiveKind(int32_t kind) {
    return kind == TQEX_AGGREGATE_KIND_SUM || kind == TQEX_AGGREGATE_KIND_AVG;
}
bool ValidSpecsV2(const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &specs) {
    vector<tqex_prepared_ungrouped_aggregate_spec> checked;
    for (const auto &spec : specs) {
        const auto bits = spec.logical_input_type;
        if (spec.reserved || (spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR ? bits != 0 :
            !((spec.scalar_type == TQEX_BATCH_SCALAR_INT32 && (bits == 8 || bits == 16 || bits == 32)) ||
              (spec.scalar_type == TQEX_BATCH_SCALAR_INT64 && bits == 64)))) return false;
        if (spec.kind == TQEX_AGGREGATE_KIND_AVG) {
            if (!((bits == 16 && spec.avg_finalize == TQEX_PREPARED_UNGROUPED_AVG_DOUBLE_DIVIDE) ||
                  ((bits == 32 || bits == 64) && spec.avg_finalize == TQEX_PREPARED_UNGROUPED_AVG_HUGEINT_LONG_DOUBLE_DIVIDE))) return false;
        } else if (spec.avg_finalize != TQEX_PREPARED_UNGROUPED_AVG_NONE) return false;
        checked.push_back({AdditiveKind(spec.kind) ? TQEX_AGGREGATE_KIND_COUNT_VALUE : spec.kind,
                          spec.scalar_type, spec.input_slot, spec.reserved});
    }
    return ValidSpecs(checked);
}
bool ValidSumMetrics(const tqex_prepared_ungrouped_aggregate_sum_metrics &m,
                     const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &specs, int64_t base_bytes) {
    std::map<int32_t, int32_t> sources;
    int64_t averages = 0, int32_sources = 0;
    for (const auto &spec : specs) {
        if (AdditiveKind(spec.kind)) sources.emplace(spec.input_slot, spec.scalar_type);
        averages += spec.kind == TQEX_AGGREGATE_KIND_AVG;
    }
    for (const auto &source : sources) int32_sources += source.second == TQEX_BATCH_SCALAR_INT32;
    const auto count = NumericCast<int64_t>(sources.size());
    return m.struct_size == sizeof(m) && m.abi_version == TQEX_PREPARED_UNGROUPED_AGGREGATE_V2_C_API_VERSION &&
        m.sum_source_count == count && m.int32_fast_source_count == int32_sources &&
        m.int64_fast_source_count >= 0 && m.int64_fast_source_count <= count - int32_sources &&
        m.wide_source_count == count - int32_sources - m.int64_fast_source_count &&
        m.avg_spec_count == averages && m.sum_workspace_bytes >= count * 16 && m.sum_workspace_bytes <= base_bytes &&
        m.packed_export_bytes == NumericCast<int64_t>(specs.size()) * 24 && m.packed_export_bytes <= 384;
}
void ValidateAdditiveResult(const tqex_aggregate_result &r,
                            const tqex_prepared_ungrouped_aggregate_spec_v2 &spec, int64_t rows) {
    if (r.status || r.error[0] || (r.is_null != 0 && r.is_null != 1) || r.int64_value != 0 ||
        (!rows && !r.is_null)) throw ExecutorException("PREPARED_UNGROUPED_INVALID_ADDITIVE_RESULT");
    const auto magnitude = static_cast<__int128>(1) << (spec.logical_input_type - 1);
    if (spec.kind == TQEX_AGGREGATE_KIND_SUM) {
        if (r.value_kind != TQEX_AGGREGATE_VALUE_KIND_INT128 || r.double_value != 0 ||
            (r.is_null && (r.int128_lower || r.int128_upper)))
            throw ExecutorException("PREPARED_UNGROUPED_INVALID_SUM_CARRIER");
        const auto sum = static_cast<__int128>(r.int128_upper) * (static_cast<__int128>(1) << 64) + r.int128_lower;
        if (sum < -magnitude * rows || sum > (magnitude - 1) * rows)
            throw ExecutorException("PREPARED_UNGROUPED_SUM_OUTSIDE_LOGICAL_BOUND");
    } else {
        if (r.value_kind != TQEX_AGGREGATE_VALUE_KIND_FLOAT64 || r.int128_lower || r.int128_upper ||
            !std::isfinite(r.double_value) || (r.is_null && r.double_value != 0) ||
            (!r.is_null && (r.double_value < static_cast<double>(-magnitude) ||
                            r.double_value > static_cast<double>(magnitude - 1))))
            throw ExecutorException("PREPARED_UNGROUPED_INVALID_TYPED_AVG_CARRIER");
    }
}
} // namespace

NativePreparedUngroupedAggregateProgram::NativePreparedUngroupedAggregateProgram(
    shared_ptr<NativeAggregateBackend> backend_p, tqex_prepared_ungrouped_aggregate_state *raw,
    decltype(&tqex_prepared_ungrouped_aggregate_replay) replay_p,
    decltype(&tqex_prepared_ungrouped_aggregate_export) export_p,
    decltype(&tqex_prepared_ungrouped_aggregate_get_metrics) metrics_p,
    decltype(&tqex_prepared_ungrouped_aggregate_destroy) destroy_p,
    vector<tqex_prepared_ungrouped_aggregate_spec> specs_p, uint64_t snapshot_p,
    int64_t max_rows_p, int64_t budget_p, int32_t mode,
    const tqex_prepared_ungrouped_aggregate_metrics &admission_p)
    : backend(std::move(backend_p)), state(raw), replay(replay_p), export_results(export_p),
      metrics(metrics_p), destroy(destroy_p), specs(std::move(specs_p)), snapshot(snapshot_p),
      max_rows(max_rows_p), budget(budget_p), selection_mode(mode), admission(admission_p) {}
NativePreparedUngroupedAggregateProgram::~NativePreparedUngroupedAggregateProgram() { destroy(state); }
int64_t NativePreparedUngroupedAggregateProgram::ReservedBytes() const { return admission.retained_bytes; }
uint64_t NativePreparedUngroupedAggregateProgram::SnapshotId() const { return snapshot; }
const vector<tqex_prepared_ungrouped_aggregate_spec> &NativePreparedUngroupedAggregateProgram::Specs() const { return specs; }
bool NativePreparedUngroupedAggregateProgram::IsV2() const { return !specs_v2.empty(); }
const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &NativePreparedUngroupedAggregateProgram::SpecsV2() const { return specs_v2; }

shared_ptr<NativePreparedUngroupedAggregateProgram> NativeAggregateBackend::TryCreatePreparedUngroupedAggregate(
    const vector<tqex_prepared_ungrouped_aggregate_spec> &specs, const tqex_batch_state *batch,
    uint64_t snapshot, int64_t max_rows, int64_t budget, int32_t mode, string &error) {
    error.clear(); Functions f;
    if (!f.Load(handle)) { error = "PREPARED_UNGROUPED_CAPABILITY_UNAVAILABLE"; return nullptr; }
    if (!batch || !snapshot || device_index < 0 || !ValidSpecs(specs) ||
        max_rows < 0 || max_rows > TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS || budget <= 0 ||
        (mode != TQEX_PREPARED_UNGROUPED_CURRENT_SELECTION && mode != TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY)) {
        error = "PREPARED_UNGROUPED_INVALID_SOURCE_OR_SPEC"; return nullptr;
    }
    std::array<char, 512> message {};
    tqex_prepared_ungrouped_aggregate_state *raw = nullptr;
    const auto status = f.create(specs.data(), NumericCast<int64_t>(specs.size()), device_index,
        max_rows, budget, mode, &raw, message.data(), message.size());
    std::unique_ptr<tqex_prepared_ungrouped_aggregate_state, decltype(f.destroy)> guard(raw, f.destroy);
    const auto fail = [&](const char *reason) {
        error = message[0] ? string(message.data()) : reason;
        return shared_ptr<NativePreparedUngroupedAggregateProgram>();
    };
    if (status != 0 || !raw) return fail("PREPARED_UNGROUPED_CREATE_FAILED");
    if (f.prepare(raw, batch, snapshot, message.data(), message.size()) != 0) return fail("PREPARED_UNGROUPED_PREPARE_FAILED");
    if (f.capture(raw, message.data(), message.size()) != 0) return fail("PREPARED_UNGROUPED_CAPTURE_FAILED");
    const string capture_detail(message.data());
    tqex_prepared_ungrouped_aggregate_metrics m {};
    if (f.metrics(raw, &m, sizeof(m), message.data(), message.size()) != 0) return fail("PREPARED_UNGROUPED_METRICS_FAILED");
    if (m.captured != 1) {
        error = "PREPARED_UNGROUPED_CAPTURE_UNAVAILABLE: " + capture_detail; return nullptr;
    }
    if (!ValidMetrics(m, specs, max_rows, budget, mode) || m.row_count != f.row_count(batch) ||
        m.replay_count != 0 || m.last_replay_used_graph != 0) {
        error = "PREPARED_UNGROUPED_INVALID_METRICS"; return nullptr;
    }
    auto program = make_shared_ptr<NativePreparedUngroupedAggregateProgram>(shared_from_this(), raw,
        f.replay, f.export_results, f.metrics, f.destroy, specs, snapshot, max_rows, budget, mode, m);
    guard.release(); return program;
}
shared_ptr<NativePreparedUngroupedAggregateProgram> NativeAggregateBackend::TryCreatePreparedUngroupedAggregateV2(
    const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &specs, const tqex_batch_state *batch,
    uint64_t snapshot, int64_t max_rows, int64_t budget, int32_t mode, string &error) {
    error.clear(); Functions f;
    if (!f.LoadV2(handle)) { error = "PREPARED_UNGROUPED_V2_CAPABILITY_UNAVAILABLE"; return nullptr; }
    if (!batch || !snapshot || device_index < 0 || !ValidSpecsV2(specs) ||
        max_rows < 0 || max_rows > TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS || budget <= 0 ||
        (mode != TQEX_PREPARED_UNGROUPED_CURRENT_SELECTION && mode != TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY)) {
        error = "PREPARED_UNGROUPED_V2_INVALID_SOURCE_OR_SPEC"; return nullptr;
    }
    vector<tqex_prepared_ungrouped_aggregate_spec> projected;
    for (const auto &spec : specs) projected.push_back({spec.kind, spec.scalar_type, spec.input_slot, spec.reserved});
    std::array<char, 512> message {}; tqex_prepared_ungrouped_aggregate_state *raw = nullptr;
    const auto status = f.create_v2(specs.data(), NumericCast<int64_t>(specs.size()), device_index,
        max_rows, budget, mode, &raw, message.data(), message.size());
    std::unique_ptr<tqex_prepared_ungrouped_aggregate_state, decltype(f.destroy)> guard(raw, f.destroy);
    const auto fail = [&](const char *reason) {
        error = message[0] ? string(message.data()) : reason;
        return shared_ptr<NativePreparedUngroupedAggregateProgram>();
    };
    if (status != 0 || !raw) return fail("PREPARED_UNGROUPED_V2_CREATE_FAILED");
    if (f.prepare(raw, batch, snapshot, message.data(), message.size()) != 0) return fail("PREPARED_UNGROUPED_V2_PREPARE_FAILED");
    if (f.capture(raw, message.data(), message.size()) != 0) return fail("PREPARED_UNGROUPED_V2_CAPTURE_FAILED");
    const string capture_detail(message.data());
    tqex_prepared_ungrouped_aggregate_metrics m {};
    tqex_prepared_ungrouped_aggregate_sum_metrics sums {};
    if (f.metrics(raw, &m, sizeof(m), message.data(), message.size()) != 0 ||
        f.sum_metrics(raw, &sums, sizeof(sums), message.data(), message.size()) != 0)
        return fail("PREPARED_UNGROUPED_V2_METRICS_FAILED");
    if (m.captured != 1) { error = "PREPARED_UNGROUPED_V2_CAPTURE_UNAVAILABLE: " + capture_detail; return nullptr; }
    if (!ValidMetrics(m, projected, max_rows, budget, mode) || m.row_count != f.row_count(batch) ||
        m.replay_count || m.last_replay_used_graph || !ValidSumMetrics(sums, specs, m.base_retained_bytes)) {
        error = "PREPARED_UNGROUPED_V2_INVALID_METRICS"; return nullptr;
    }
    auto program = make_shared_ptr<NativePreparedUngroupedAggregateProgram>(shared_from_this(), raw,
        f.replay, f.export_results, f.metrics, f.destroy, std::move(projected), snapshot, max_rows, budget, mode, m);
    guard.release(); // program owns raw before any potentially allocating copy
    program->specs_v2 = specs;
    program->sum_metrics = f.sum_metrics;
    program->sum_admission = sums;
    return program;
}
tqex_prepared_ungrouped_aggregate_sum_metrics NativeAggregateBackend::PreparedUngroupedAggregateSumMetrics(
    const NativePreparedUngroupedAggregateProgram &program) const {
    if (!program.IsV2() || !program.sum_metrics || program.backend->ModuleIdentity() != ModuleIdentity() ||
        program.backend->DeviceIndex() != device_index) throw InvalidInputException("PREPARED_UNGROUPED_SUM_METADATA_MISMATCH");
    std::array<char, 512> error {}; tqex_prepared_ungrouped_aggregate_sum_metrics m {};
    if (program.sum_metrics(program.state, &m, sizeof(m), error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_UNGROUPED_SUM_METRICS_FAILED: " + string(error.data()));
    const auto &admitted = program.sum_admission;
    if (!ValidSumMetrics(m, program.specs_v2, program.admission.base_retained_bytes) ||
        m.sum_source_count != admitted.sum_source_count || m.int32_fast_source_count != admitted.int32_fast_source_count ||
        m.int64_fast_source_count != admitted.int64_fast_source_count || m.wide_source_count != admitted.wide_source_count ||
        m.avg_spec_count != admitted.avg_spec_count || m.sum_workspace_bytes != admitted.sum_workspace_bytes ||
        m.packed_export_bytes != admitted.packed_export_bytes) throw ExecutorException("PREPARED_UNGROUPED_INVALID_SUM_METRICS");
    return m;
}
tqex_prepared_ungrouped_aggregate_metrics NativeAggregateBackend::PreparedUngroupedAggregateMetrics(
    const NativePreparedUngroupedAggregateProgram &program) const {
    if (program.backend->ModuleIdentity() != ModuleIdentity() || program.backend->DeviceIndex() != device_index)
        throw InvalidInputException("PREPARED_UNGROUPED_BACKEND_MISMATCH");
    std::array<char, 512> error {}; tqex_prepared_ungrouped_aggregate_metrics m {};
    if (program.metrics(program.state, &m, sizeof(m), error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_UNGROUPED_METRICS_FAILED: " + string(error.data()));
    if (!ValidMetrics(m, program.specs, program.max_rows, program.budget, program.selection_mode) ||
        m.row_count != program.admission.row_count || m.source_count != program.admission.source_count ||
        m.all_valid_source_count != program.admission.all_valid_source_count ||
        m.aminmax_source_count != program.admission.aminmax_source_count ||
        m.prepare_estimated_bytes != program.admission.prepare_estimated_bytes ||
        m.base_retained_bytes != program.admission.base_retained_bytes ||
        m.private_pool_bytes != program.admission.private_pool_bytes || m.retained_bytes != program.ReservedBytes())
        throw ExecutorException("PREPARED_UNGROUPED_INVALID_METRICS");
    if (program.IsV2()) (void)PreparedUngroupedAggregateSumMetrics(program);
    return m;
}
vector<tqex_aggregate_result> NativeAggregateBackend::ExecutePreparedUngroupedAggregate(
    const NativePreparedUngroupedAggregateProgram &program, const tqex_batch_state *batch, uint64_t snapshot) const {
    if (!batch || !snapshot || snapshot != program.snapshot)
        throw InvalidInputException("PREPARED_UNGROUPED_SNAPSHOT_MISMATCH");
    const auto before = PreparedUngroupedAggregateMetrics(program);
    if (before.replay_count == std::numeric_limits<int64_t>::max()) throw ExecutorException("PREPARED_UNGROUPED_REPLAY_OVERFLOW");
    std::array<char, 512> error {};
    const auto status = program.replay(program.state, batch, snapshot, error.data(), error.size());
    if (status == 2) {
        const auto missed = PreparedUngroupedAggregateMetrics(program);
        if (program.selection_mode != TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY ||
            missed.replay_count != before.replay_count || missed.last_replay_used_graph != 0)
            throw ExecutorException("PREPARED_UNGROUPED_INVALID_ADMISSION_STATUS");
        throw ExecutorException("PREPARED_UNGROUPED_PRISTINE_ADMISSION_MISS: " + string(error.data()));
    }
    if (status == 1) throw ExecutorException("PREPARED_UNGROUPED_REPLAY_FAILED: " + string(error.data()));
    if (status != 0) throw ExecutorException("PREPARED_UNGROUPED_INVALID_REPLAY_STATUS");
    vector<tqex_aggregate_result> results(program.specs.size());
    if (program.export_results(program.state, results.data(), NumericCast<int64_t>(results.size()), error.data(), error.size()) != 0)
        throw ExecutorException("PREPARED_UNGROUPED_EXPORT_FAILED: " + string(error.data()));
    const auto after = PreparedUngroupedAggregateMetrics(program);
    if (after.replay_count != before.replay_count + 1 || after.last_replay_used_graph != 1)
        throw ExecutorException("PREPARED_UNGROUPED_INVALID_REPLAY_METADATA");
    for (idx_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i]; const auto &spec = program.specs[i];
        if (AdditiveKind(spec.kind)) {
            if (!program.IsV2() || program.specs_v2.size() != program.specs.size())
                throw ExecutorException("PREPARED_UNGROUPED_ADDITIVE_REQUIRES_V2");
            ValidateAdditiveResult(r, program.specs_v2[i], after.row_count);
            for (idx_t j = 0; j < i; ++j) {
                const auto &other = program.specs_v2[j]; const auto &value = results[j];
                if (other.input_slot != spec.input_slot) continue;
                if (other.kind == spec.kind && (spec.kind != TQEX_AGGREGATE_KIND_AVG ||
                    other.avg_finalize == program.specs_v2[i].avg_finalize) &&
                    (r.is_null != value.is_null || r.int128_lower != value.int128_lower ||
                     r.int128_upper != value.int128_upper || r.double_value != value.double_value))
                    throw ExecutorException("PREPARED_UNGROUPED_INCONSISTENT_ADDITIVE_DUPLICATE");
                if (other.kind == TQEX_AGGREGATE_KIND_COUNT_VALUE && (r.is_null != (value.int64_value == 0)))
                    throw ExecutorException("PREPARED_UNGROUPED_INCONSISTENT_ADDITIVE_NULL");
            }
            continue;
        }
        if (r.status != 0 || r.error[0] || (r.is_null != 0 && r.is_null != 1) ||
            r.value_kind != TQEX_AGGREGATE_VALUE_KIND_INT64 || r.double_value != 0 ||
            r.int128_lower != 0 || r.int128_upper != 0 || (r.is_null && r.int64_value != 0))
            throw ExecutorException("PREPARED_UNGROUPED_INVALID_RESULT_CARRIER");
        if (CountKind(spec.kind)) {
            if (r.is_null || r.int64_value < 0 || r.int64_value > after.row_count ||
                (spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR &&
                 program.selection_mode == TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY && r.int64_value != after.row_count))
                throw ExecutorException("PREPARED_UNGROUPED_INVALID_COUNT");
        } else if ((!after.row_count && !r.is_null) || (!r.is_null && spec.scalar_type == TQEX_BATCH_SCALAR_INT32 &&
            (r.int64_value < std::numeric_limits<int32_t>::min() || r.int64_value > std::numeric_limits<int32_t>::max())))
            throw ExecutorException("PREPARED_UNGROUPED_INVALID_EXTREMUM");
        for (idx_t j = 0; j < i; ++j) {
            const auto &other = program.specs[j]; const auto &value = results[j];
            if (spec.input_slot != other.input_slot) continue;
            if (spec.kind == other.kind && (r.is_null != value.is_null || r.int64_value != value.int64_value))
                throw ExecutorException("PREPARED_UNGROUPED_INCONSISTENT_DUPLICATE");
            if ((spec.kind == TQEX_AGGREGATE_KIND_MIN && other.kind == TQEX_AGGREGATE_KIND_MAX) ||
                (spec.kind == TQEX_AGGREGATE_KIND_MAX && other.kind == TQEX_AGGREGATE_KIND_MIN)) {
                if (r.is_null != value.is_null || (!r.is_null &&
                    (spec.kind == TQEX_AGGREGATE_KIND_MIN ? r.int64_value > value.int64_value : r.int64_value < value.int64_value)))
                    throw ExecutorException("PREPARED_UNGROUPED_INCONSISTENT_EXTREMA");
            }
        }
    }
    return results;
}
} // namespace tqex
} // namespace duckdb
