// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/row_topn_pipeline.hpp"
#include "tqex/execution/numeric_order_rank.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/common/dl.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <unordered_set>
#include <utility>

namespace duckdb {
namespace tqex {
namespace {
struct Functions {
    decltype(&tqex_row_topn_pipeline_create) create = nullptr;
    decltype(&tqex_row_topn_pipeline_prepare) prepare = nullptr;
    decltype(&tqex_row_topn_pipeline_capture) capture = nullptr;
    decltype(&tqex_row_topn_pipeline_replay) replay = nullptr;
    decltype(&tqex_row_topn_pipeline_export) export_rows = nullptr;
    decltype(&tqex_row_topn_pipeline_get_metrics) metrics = nullptr;
    decltype(&tqex_row_topn_pipeline_destroy) destroy = nullptr;
    decltype(&tqex_batch_query_dictionary_domain) domain = nullptr;

    bool Load(void *handle, string &error) {
        const auto version = reinterpret_cast<decltype(&tqex_row_topn_pipeline_c_api_version)>(
            dlsym(handle, "tqex_row_topn_pipeline_c_api_version"));
        create = reinterpret_cast<decltype(create)>(dlsym(handle, "tqex_row_topn_pipeline_create"));
        prepare = reinterpret_cast<decltype(prepare)>(dlsym(handle, "tqex_row_topn_pipeline_prepare"));
        capture = reinterpret_cast<decltype(capture)>(dlsym(handle, "tqex_row_topn_pipeline_capture"));
        replay = reinterpret_cast<decltype(replay)>(dlsym(handle, "tqex_row_topn_pipeline_replay"));
        export_rows = reinterpret_cast<decltype(export_rows)>(dlsym(handle, "tqex_row_topn_pipeline_export"));
        metrics = reinterpret_cast<decltype(metrics)>(dlsym(handle, "tqex_row_topn_pipeline_get_metrics"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(handle, "tqex_row_topn_pipeline_destroy"));
        domain = reinterpret_cast<decltype(domain)>(dlsym(handle, "tqex_batch_query_dictionary_domain"));
        if (!version || version() != TQEX_ROW_TOPN_PIPELINE_C_API_VERSION ||
            !create || !prepare || !capture || !replay || !export_rows || !metrics || !destroy || !domain) {
            error = "ROW_TOPN_PIPELINE_CAPABILITY_UNAVAILABLE";
            return false;
        }
        return true;
    }
};

bool SameDomain(const tqex_dictionary_domain &a, const tqex_dictionary_domain &b) {
    return a.id == b.id && a.cardinality == b.cardinality && a.semantics == b.semantics;
}
bool ValidDomain(const tqex_dictionary_domain &domain, int32_t type) {
    if (type != TQEX_BATCH_SCALAR_STRING) {
        return domain.id == 0 && domain.cardinality == 0 &&
               domain.semantics == TQEX_DICTIONARY_SEMANTICS_NONE;
    }
    return domain.id != 0 && domain.cardinality >= 0 &&
           domain.cardinality <= std::numeric_limits<int32_t>::max() &&
           domain.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1;
}
bool ValidMetrics(const tqex_row_topn_pipeline_metrics &m,
                  const tqex_row_topn_pipeline_spec &spec) {
    const auto flag = [](int32_t value) { return value == 0 || value == 1; };
    return m.prepared == 1 && m.capture_attempted == 1 && m.captured == 1 &&
        m.capture_fallback == 0 && flag(m.output_ready) && flag(m.last_replay_used_graph) &&
        m.row_count >= 0 && m.row_count <= spec.max_input_rows &&
        m.window_rows == std::min(m.row_count, spec.limit + spec.offset) &&
        m.replay_count >= 0 && (!m.last_replay_used_graph || m.replay_count > 0) &&
        (!m.output_ready || (m.replay_count > 0 && m.last_replay_used_graph)) &&
        m.prepare_estimated_bytes >= 0 && m.prepare_estimated_bytes <= spec.max_prepare_estimated_bytes &&
        m.base_retained_bytes >= 0 && m.private_pool_bytes >= 0 &&
        m.retained_bytes >= m.base_retained_bytes && m.retained_bytes <= spec.max_retained_bytes &&
        m.retained_bytes - m.base_retained_bytes == m.private_pool_bytes;
}
} // namespace

NativeRowTopNPipelineProgram::NativeRowTopNPipelineProgram(
    shared_ptr<NativeAggregateBackend> backend_p, tqex_row_topn_pipeline_state *state_p,
    decltype(&tqex_row_topn_pipeline_replay) replay_p,
    decltype(&tqex_row_topn_pipeline_export) export_p,
    decltype(&tqex_row_topn_pipeline_get_metrics) metrics_p,
    decltype(&tqex_row_topn_pipeline_destroy) destroy_p,
    const tqex_row_topn_pipeline_spec &spec_p, uint64_t snapshot_p,
    const tqex_row_topn_pipeline_metrics &admission_p, const tqex_dictionary_domain &domain_p)
    : backend(std::move(backend_p)), state(state_p), replay(replay_p), export_rows(export_p),
      metrics(metrics_p), destroy(destroy_p), spec(spec_p), snapshot_id(snapshot_p),
      admission(admission_p), payload_domain(domain_p) {}
NativeRowTopNPipelineProgram::~NativeRowTopNPipelineProgram() { destroy(state); }
int64_t NativeRowTopNPipelineProgram::ReservedBytes() const { return admission.retained_bytes; }
const tqex_row_topn_pipeline_spec &NativeRowTopNPipelineProgram::Spec() const { return spec; }
const tqex_dictionary_domain &NativeRowTopNPipelineProgram::PayloadDomain() const { return payload_domain; }

shared_ptr<NativeRowTopNPipelineProgram> NativeAggregateBackend::TryCreateRowTopNPipeline(
    const tqex_row_topn_pipeline_spec &spec, const tqex_batch_state *batch,
    const vector<shared_ptr<NativeNumericOrderRankProgram>> &numeric_ranks,
    uint64_t snapshot_id, string &error) {
    error.clear();
    Functions functions;
    if (!functions.Load(handle, error)) return nullptr;
    if (!batch || !batch_row_count || !snapshot_id || device_index < 0 ||
        spec.key_count < 1 || spec.key_count > 2 ||
        numeric_ranks.size() != static_cast<size_t>(spec.key_count)) {
        error = "ROW_TOPN_PIPELINE_INVALID_SOURCE";
        return nullptr;
    }
    std::array<const tqex_numeric_order_rank *, 2> ranks {};
    for (int32_t i = 0; i < spec.key_count; ++i) {
        const auto &rank = numeric_ranks[NumericCast<idx_t>(i)];
        if (spec.keys[i].scalar_type == TQEX_BATCH_SCALAR_STRING) {
            if (rank) {
                error = "ROW_TOPN_PIPELINE_UNEXPECTED_NUMERIC_RANK";
                return nullptr;
            }
            continue;
        }
        if (!rank || rank->backend->ModuleIdentity() != ModuleIdentity() ||
            rank->backend->DeviceIndex() != device_index ||
            rank->Metadata().source_scalar_type != spec.keys[i].scalar_type ||
            rank->Metadata().row_count != batch_row_count(batch) ||
            !rank->Matches(batch, spec.keys[i].slot)) {
            error = "ROW_TOPN_PIPELINE_NUMERIC_RANK_MISMATCH";
            return nullptr;
        }
        ranks[NumericCast<idx_t>(i)] = rank->state;
    }
    std::array<char, 512> message {};
    tqex_dictionary_domain domain {};
    if (spec.payload_scalar_type == TQEX_BATCH_SCALAR_STRING &&
        functions.domain(batch, spec.payload_slot, &domain, message.data(), message.size()) != 0) {
        error = "ROW_TOPN_PIPELINE_PAYLOAD_DOMAIN_FAILED: " + string(message.data());
        return nullptr;
    }
    if (!ValidDomain(domain, spec.payload_scalar_type)) {
        error = "ROW_TOPN_PIPELINE_INVALID_PAYLOAD_DOMAIN";
        return nullptr;
    }
    tqex_row_topn_pipeline_state *raw = nullptr;
    const auto status = functions.create(&spec, device_index, &raw, message.data(), message.size());
    std::unique_ptr<tqex_row_topn_pipeline_state, decltype(functions.destroy)> guard(raw, functions.destroy);
    if (status != 0 || !raw) {
        error = message[0] ? string(message.data()) : "ROW_TOPN_PIPELINE_CREATE_FAILED";
        return nullptr;
    }
    if (functions.prepare(raw, batch, ranks.data(), snapshot_id, message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "ROW_TOPN_PIPELINE_PREPARE_FAILED";
        return nullptr;
    }
    if (functions.capture(raw, message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "ROW_TOPN_PIPELINE_CAPTURE_FAILED";
        return nullptr;
    }
    tqex_row_topn_pipeline_metrics metrics {};
    if (functions.metrics(raw, &metrics, message.data(), message.size()) != 0) {
        error = message[0] ? string(message.data()) : "ROW_TOPN_PIPELINE_METRICS_FAILED";
        return nullptr;
    }
    if (!metrics.captured) {
        error = "ROW_TOPN_PIPELINE_CAPTURE_UNAVAILABLE";
        return nullptr;
    }
    if (!ValidMetrics(metrics, spec) || metrics.row_count != batch_row_count(batch) ||
        metrics.output_ready || metrics.last_replay_used_graph || metrics.replay_count != 0) {
        error = "ROW_TOPN_PIPELINE_INVALID_METRICS";
        return nullptr;
    }
    auto program = make_shared_ptr<NativeRowTopNPipelineProgram>(
        shared_from_this(), raw, functions.replay, functions.export_rows, functions.metrics,
        functions.destroy, spec, snapshot_id, metrics, domain);
    guard.release();
    return program;
}

tqex_row_topn_pipeline_metrics NativeAggregateBackend::RowTopNPipelineMetrics(
    const NativeRowTopNPipelineProgram &program) const {
    if (program.backend->ModuleIdentity() != ModuleIdentity() ||
        program.backend->DeviceIndex() != device_index) {
        throw InvalidInputException("ROW_TOPN_PIPELINE_BACKEND_MISMATCH");
    }
    std::array<char, 512> error {};
    tqex_row_topn_pipeline_metrics metrics {};
    if (program.metrics(program.state, &metrics, error.data(), error.size()) != 0) {
        throw ExecutorException("ROW_TOPN_PIPELINE_METRICS_FAILED: " + string(error.data()));
    }
    if (!ValidMetrics(metrics, program.spec) || metrics.row_count != program.admission.row_count ||
        metrics.prepare_estimated_bytes != program.admission.prepare_estimated_bytes ||
        metrics.base_retained_bytes != program.admission.base_retained_bytes ||
        metrics.private_pool_bytes != program.admission.private_pool_bytes ||
        metrics.retained_bytes != program.ReservedBytes()) {
        throw ExecutorException("ROW_TOPN_PIPELINE_INVALID_METRICS");
    }
    return metrics;
}

vector<tqex_row_topn_pipeline_row> NativeAggregateBackend::ExecuteRowTopNPipeline(
    const NativeRowTopNPipelineProgram &program, const tqex_batch_state *batch,
    uint64_t snapshot_id, tqex_dictionary_domain &payload_domain) const {
    payload_domain = {};
    if (!batch || !snapshot_id || snapshot_id != program.snapshot_id ||
        program.backend->ModuleIdentity() != ModuleIdentity() ||
        program.backend->DeviceIndex() != device_index) {
        throw InvalidInputException("ROW_TOPN_PIPELINE_SOURCE_MISMATCH");
    }
    const auto before = RowTopNPipelineMetrics(program);
    if (before.replay_count == std::numeric_limits<int64_t>::max()) {
        throw ExecutorException("ROW_TOPN_PIPELINE_REPLAY_COUNT_OVERFLOW");
    }
    std::array<char, 512> error {};
    if (program.replay(program.state, batch, snapshot_id, error.data(), error.size()) != 0) {
        throw ExecutorException("ROW_TOPN_PIPELINE_REPLAY_FAILED: " + string(error.data()));
    }
    const auto bound = std::max<int64_t>(0, before.window_rows - program.spec.offset);
    vector<tqex_row_topn_pipeline_row> rows(NumericCast<idx_t>(bound));
    int64_t written = 0;
    tqex_dictionary_domain exported_domain {};
    if (program.export_rows(program.state, rows.empty() ? nullptr : rows.data(), bound,
        &written, &exported_domain, error.data(), error.size()) != 0) {
        throw ExecutorException("ROW_TOPN_PIPELINE_EXPORT_FAILED: " + string(error.data()));
    }
    const auto after = RowTopNPipelineMetrics(program);
    if (!after.output_ready || !after.last_replay_used_graph ||
        after.replay_count != before.replay_count + 1 || written < 0 || written > bound ||
        !ValidDomain(exported_domain, program.spec.payload_scalar_type) ||
        !SameDomain(exported_domain, program.payload_domain)) {
        throw ExecutorException("ROW_TOPN_PIPELINE_INVALID_OUTPUT_METADATA");
    }
    rows.resize(NumericCast<idx_t>(written));
    std::unordered_set<int64_t> seen;
    for (const auto &row : rows) {
        if (row.row_index < 0 || row.row_index >= after.row_count ||
            !seen.insert(row.row_index).second || row.reserved != 0 ||
            (row.payload_valid != 0 && row.payload_valid != 1) ||
            (!row.payload_valid && row.payload_value != 0)) {
            throw ExecutorException("ROW_TOPN_PIPELINE_INVALID_OUTPUT_ROW");
        }
        if (row.payload_valid &&
            ((program.spec.payload_scalar_type == TQEX_BATCH_SCALAR_STRING &&
              (row.payload_value < 0 || row.payload_value >= exported_domain.cardinality)) ||
             (program.spec.payload_scalar_type == TQEX_BATCH_SCALAR_INT32 &&
              (row.payload_value < std::numeric_limits<int32_t>::min() ||
               row.payload_value > std::numeric_limits<int32_t>::max())))) {
            throw ExecutorException("ROW_TOPN_PIPELINE_INVALID_OUTPUT_VALUE");
        }
    }
    payload_domain = exported_domain;
    return rows;
}
} // namespace tqex
} // namespace duckdb
