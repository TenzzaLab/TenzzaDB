// SPDX-License-Identifier: Apache-2.0
// Pure leaf runtime fragment telemetry, unified GPU profile snapshot, and
// white-box EXPLAIN / planning telemetry (strict -std=c++11).
// ZERO includes of plan/, optimizer/, planner/, executor/, storage/, or abi/.
#pragma once

#include "common/config_flags.hpp"
#include "tenzza_primitives_api.h"

#include "duckdb/common/string.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

struct GpuFragmentRuntimeTelemetry {
    bool executed;
    bool oom_cpu_fallback;
    bool used_cpu_fallback;
    uint64_t gpu_kernels;
    double gpu_time_ms;
    int64_t rg_pruned;
    int64_t rg_loaded;
    uint64_t peak_scratch_bytes;
    uint64_t spill_bytes;
    string executed_variant;
    string executed_family;
    string storage_backend;
    string profile_compact_tree;

    GpuFragmentRuntimeTelemetry()
        : executed(false),
          oom_cpu_fallback(false),
          used_cpu_fallback(false),
          gpu_kernels(0ULL),
          gpu_time_ms(0.0),
          rg_pruned(0),
          rg_loaded(0),
          peak_scratch_bytes(0ULL),
          spill_bytes(0ULL) {}
};

struct AqeTriggerRecord {
    uint32_t stage_id;
    std::string trigger_kind;
    std::string from_strategy;
    std::string to_strategy;
    uint64_t estimated_rows;
    uint64_t actual_rows;
    std::string reason;

    AqeTriggerRecord()
        : stage_id(0u),
          estimated_rows(0ULL),
          actual_rows(0ULL) {}
};

struct StageExplainTelemetry {
    uint32_t stage_id;
    std::string op_summary;
    std::string chosen_strategy;
    std::string expr_tier;
    std::string aot_template;
    std::string fusion_kind;
    std::string breaker_kind;
    uint64_t estimated_rows;
    uint64_t estimated_ndv;
    uint64_t estimated_vram_bytes;
    uint64_t actual_rows;
    double gpu_time_ms;
    bool aqe_replanned;

    StageExplainTelemetry()
        : stage_id(0u),
          estimated_rows(0ULL),
          estimated_ndv(0ULL),
          estimated_vram_bytes(0ULL),
          actual_rows(0ULL),
          gpu_time_ms(0.0),
          aqe_replanned(false) {}
};

typedef StageExplainTelemetry GpuStageTelemetry;

struct PlanningTelemetry {
    uint64_t planning_us;
    uint64_t stats_prop_us;
    uint64_t physical_rules_us;
    uint64_t selectors_us;
    ExecutionTier execution_tier;
    std::string disabled_rules;
    std::vector<std::string> fired_rules;
    std::vector<StageExplainTelemetry> stages;
    bool vram_precheck_skipped;
    uint64_t vram_precheck_us;
    std::string host_fallback_reason;
    std::vector<AqeTriggerRecord> aqe_triggers;
    std::vector<std::string> host_fallback_reasons;

    PlanningTelemetry()
        : planning_us(0ULL),
          stats_prop_us(0ULL),
          physical_rules_us(0ULL),
          selectors_us(0ULL),
          execution_tier(ExecutionTier::Tier2Spec),
          vram_precheck_skipped(false),
          vram_precheck_us(0ULL) {}
};

typedef PlanningTelemetry GpuPlanWhiteBoxTelemetry;

// Unified GPU EXPLAIN ANALYZE profile snapshot (single canonical definition).
// Preserves 100% of AC-M2.3 fields while attaching white-box planning & AQE telemetry.
struct GpuProfileSnapshot {
    bool valid;
    uint32_t schema_version;
    double total_ms;
    uint64_t peak_scratch_bytes;
    uint64_t spill_bytes;
    std::vector<TenzzaProfilerNodeRecord> nodes;
    GpuPlanWhiteBoxTelemetry plan_telemetry;
    std::vector<AqeTriggerRecord> aqe_triggers;
    std::vector<std::string> host_fallback_reasons;
    std::string json;
    std::string text;
    std::string compact_tree;

    GpuProfileSnapshot()
        : valid(false),
          schema_version(1u),
          total_ms(0.0),
          peak_scratch_bytes(0ULL),
          spill_bytes(0ULL) {}
};

} // namespace tenzza
} // namespace duckdb
