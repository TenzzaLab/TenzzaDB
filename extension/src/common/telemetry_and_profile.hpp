// SPDX-License-Identifier: Apache-2.0
// Pure leaf runtime fragment telemetry and white-box EXPLAIN planning telemetry
// (strict -std=c++11).
// ZERO includes of plan/, optimizer/, planner/, executor/, storage/, or abi/.
#pragma once

#include "common/config_flags.hpp"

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

struct StageExplainTelemetry {
    uint32_t stage_id;
    std::string op_summary;
    std::string chosen_strategy;
    std::string expr_tier;
    std::string breaker_kind;
    uint64_t estimated_rows;
    uint64_t estimated_vram_bytes;
    uint64_t actual_rows;
    double gpu_time_ms;
    bool aqe_replanned;

    StageExplainTelemetry()
        : stage_id(0u),
          estimated_rows(0ULL),
          estimated_vram_bytes(0ULL),
          actual_rows(0ULL),
          gpu_time_ms(0.0),
          aqe_replanned(false) {}
};

struct PlanningTelemetry {
    uint64_t planning_us;
    ExecutionTier execution_tier;
    std::string disabled_rules;
    std::vector<std::string> fired_rules;
    std::vector<StageExplainTelemetry> stages;

    PlanningTelemetry()
        : planning_us(0ULL),
          execution_tier(ExecutionTier::Tier2Spec) {}
};

} // namespace tenzza
} // namespace duckdb
