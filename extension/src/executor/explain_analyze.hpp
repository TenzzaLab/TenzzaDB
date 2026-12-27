// SPDX-License-Identifier: Apache-2.0
// Built-in GPU EXPLAIN ANALYZE profiler collector, JSON/tree formatters,
// MemoryArbitrator query lease RAII, and SQL inspection functions:
//   - tenzza_last_profile_json()
//   - tenzza_last_profile_text()
//   - tenzza_memory_stats()
// Strict -std=c++11. Zero overhead when profiling is disabled.
#pragma once

#include "common/telemetry_and_profile.hpp"
#include "plan/exec_ir.hpp"
#include "tenzza_primitives_api.h"

#include "duckdb/common/common.hpp"
#include "duckdb/main/connection.hpp"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;

namespace tenzza {

// `GpuProfileSnapshot` is canonically defined in `common/telemetry_and_profile.hpp`.

// Formats a structured profile snapshot as AC-M2.3 + white-box telemetry JSON.
std::string FormatGpuProfileJson(const GpuProfileSnapshot &snapshot);

// Formats a structured profile snapshot as a hierarchical UTF-8 operator tree report.
std::string FormatGpuProfileText(const GpuProfileSnapshot &snapshot);

// Formats a concise GPU operator tree summary suitable for DuckDB EXPLAIN ANALYZE ParamsToString.
std::string FormatGpuProfileCompactSummary(const GpuProfileSnapshot &snapshot);

// Returns a valid empty JSON profile document when no query has been profiled yet.
std::string EmptyGpuProfileJson();

// Returns true iff profiling should be active for this query execution:
// DuckDB EXPLAIN ANALYZE (QueryProfiler::IsEnabled), `SET tenzza_profile = true`,
// or `TENZZA_PROFILE=1`.
bool ShouldProfileQueryExecution(ClientContext &context);

// RAII wrapper for query-scoped MemoryArbitrator lifetime (`tenzza_mem_begin_query` /
// `tenzza_mem_end_query`). Safe no-op if symbols are unavailable.
class ScopedMemArbitratorQuery {
public:
    explicit ScopedMemArbitratorQuery(int32_t device_id, uint64_t soft_quota_bytes = 0ULL);
    ~ScopedMemArbitratorQuery();

    ScopedMemArbitratorQuery(const ScopedMemArbitratorQuery &) = delete;
    ScopedMemArbitratorQuery &operator=(const ScopedMemArbitratorQuery &) = delete;

    uint64_t QueryId() const { return query_id_; }
    bool Active() const { return active_; }

private:
    uint64_t query_id_;
    bool active_;
};

// Active per-query GPU profiler collector. Instantiated ONLY when profiling is enabled;
// callers hold a `GpuProfileCollector *` which is nullptr when off (0 overhead).
class GpuProfileCollector {
public:
    explicit GpuProfileCollector(int32_t device_id);
    ~GpuProfileCollector();

    GpuProfileCollector(const GpuProfileCollector &) = delete;
    GpuProfileCollector &operator=(const GpuProfileCollector &) = delete;

    uint32_t PushNode(const char *op_name, uint64_t est_ndv = 0ULL);
    void PopNode(uint64_t rows_out, const std::string &fallback_reason = std::string());

    void RecordVariantOnActiveNode(const std::string &variant);
    void RecordNdvOnActiveNode(uint64_t est_ndv, uint64_t actual_ndv);
    void RecordSpillOnActiveNode(uint64_t spill_bytes);
    void RecordFallbackReasonOnActiveNode(const std::string &reason);
    void RecordHostMsOnActiveNode(double extra_host_ms);

    void AttachPlanTelemetry(const GpuPlanWhiteBoxTelemetry &telemetry);
    void RecordAqeTrigger(const AqeTriggerRecord &record);
    void RecordHostFallbackReason(const std::string &reason);
    void RecordNodeAttribution(const ExecNode &node);

    uint32_t BeginGpuSpanOnActiveNode(TenzzaProfilerSpanKind kind, TenzzaStream stream = nullptr);
    void EndGpuSpan(uint32_t span_id, TenzzaStream stream = nullptr);

    GpuProfileSnapshot Finalize();

    uint64_t NativeHandle() const { return handle_; }

private:
    struct ActiveFrame {
        uint32_t node_id;
        uint32_t parent_node_id;
        std::string op_name;
        std::string chosen_variant;
        std::string fallback_reason;
        uint64_t rows_in;
        uint64_t est_ndv;
        uint64_t actual_ndv;
        uint64_t spill_bytes;
        uint64_t start_spill_total;
        uint64_t start_scratch_live;
        int64_t start_rg_pruned;
        int64_t start_rg_loaded;
        uint32_t kernel_span_id;
        double children_wall_ms;
        double extra_host_ms;
        std::chrono::steady_clock::time_point start_time;

        ActiveFrame()
            : node_id(0u),
              parent_node_id(0u),
              rows_in(0ULL),
              est_ndv(0ULL),
              actual_ndv(0ULL),
              spill_bytes(0ULL),
              start_spill_total(0ULL),
              start_scratch_live(0ULL),
              start_rg_pruned(0),
              start_rg_loaded(0),
              kernel_span_id(0u),
              children_wall_ms(0.0),
              extra_host_ms(0.0) {}
    };

    int32_t device_id_;
    uint64_t handle_;
    int32_t prev_enabled_;
    bool toggled_enabled_;
    bool finalized_;
    uint32_t next_node_id_;
    std::chrono::steady_clock::time_point query_start_;
    uint64_t query_start_spill_total_;
    mutable std::mutex mu_;
    std::vector<ActiveFrame> stack_;
    std::vector<TenzzaProfilerNodeRecord> local_nodes_;
    GpuPlanWhiteBoxTelemetry plan_telemetry_;
    std::vector<AqeTriggerRecord> aqe_triggers_;
    std::vector<std::string> host_fallback_reasons_;
    PlanAttributionMeta attr_meta_;
};

// Lightweight RAII operator node scope: single nullptr check when profiling is off.
class ScopedGpuProfileNode {
public:
    ScopedGpuProfileNode(GpuProfileCollector *collector, const char *op_name,
                         uint64_t est_ndv = 0ULL)
        : collector_(collector), rows_out_(0ULL), active_(false) {
        if (collector_ != nullptr) {
            (void)collector_->PushNode(op_name, est_ndv);
            active_ = true;
        }
    }
    ScopedGpuProfileNode(GpuProfileCollector *collector, const char *op_name, const ExecNode &node);

    void SetRowsOut(uint64_t rows) { rows_out_ = rows; }
    void SetFallbackReason(const std::string &reason) { fallback_reason_ = reason; }

    ~ScopedGpuProfileNode() {
        if (active_ && collector_ != nullptr) {
            collector_->PopNode(rows_out_, fallback_reason_);
        }
    }

    ScopedGpuProfileNode(const ScopedGpuProfileNode &) = delete;
    ScopedGpuProfileNode &operator=(const ScopedGpuProfileNode &) = delete;

private:
    GpuProfileCollector *collector_;
    uint64_t rows_out_;
    std::string fallback_reason_;
    bool active_;
};

// Lightweight RAII GPU span scope (H2D / D2H / ALLOC / SYNC): single nullptr check when off.
class ScopedGpuProfileSpan {
public:
    ScopedGpuProfileSpan(GpuProfileCollector *collector, TenzzaProfilerSpanKind kind,
                         TenzzaStream stream = nullptr)
        : collector_(collector), stream_(stream), span_id_(0u) {
        if (collector_ != nullptr) {
            span_id_ = collector_->BeginGpuSpanOnActiveNode(kind, stream_);
        }
    }

    ~ScopedGpuProfileSpan() {
        if (collector_ != nullptr && span_id_ != 0u) {
            collector_->EndGpuSpan(span_id_, stream_);
        }
    }

    ScopedGpuProfileSpan(const ScopedGpuProfileSpan &) = delete;
    ScopedGpuProfileSpan &operator=(const ScopedGpuProfileSpan &) = delete;

private:
    GpuProfileCollector *collector_;
    TenzzaStream stream_;
    uint32_t span_id_;
};

// Registers `tenzza_last_profile_json()`, `tenzza_last_profile_text()`, and `tenzza_memory_stats()`.
void RegisterTenzzaExplainAnalyzeFunctions(const Connection &connection);

} // namespace tenzza
} // namespace duckdb
