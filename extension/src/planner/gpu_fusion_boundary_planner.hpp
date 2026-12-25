// SPDX-License-Identifier: Apache-2.0
// Unified GPU Pipeline Fusion Boundary Planner & Cross-Operator Dict Demand Pass:
//   1. Slices ExecNode trees into explicit pipeline stages across all GPU pipeline breakers.
//   2. Classifies each stage top-down into a unified GpuFusionBoundaryKind driven by
//      GpuHardwareCostProfile (never overriding forced_variant or Tier1Base).
//   3. Propagates top-down dictionary-as-integer demand masks (opt_dict_output_mask) so
//      interior operators avoid unnecessary flat VARCHAR materialization before D2H emission.
// Strict -std=c++11.
#pragma once

#include "common/config_flags.hpp"
#include "planner/gpu_cost_model.hpp"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

struct DagCtePlanSummary;
struct ExecNode;

struct GpuFusionBoundaryStats {
    uint32_t pipeline_stages_sliced;
    uint32_t fusion_join_probe_agg;
    uint32_t fusion_scan_expr_topn;
    uint32_t fusion_whole_stage_e5_jit;
    uint32_t fusion_lean_aot;
    uint32_t dict_demand_nodes_annotated;

    GpuFusionBoundaryStats()
        : pipeline_stages_sliced(0u),
          fusion_join_probe_agg(0u),
          fusion_scan_expr_topn(0u),
          fusion_whole_stage_e5_jit(0u),
          fusion_lean_aot(0u),
          dict_demand_nodes_annotated(0u) {}
};

// Runs explicit pipeline stage slicing, top-down GPU fusion boundary classification, and
// cross-operator dictionary-as-integer demand propagation on a lowered ExecNode tree.
void RunGpuFusionBoundaryPlanner(ExecNode &root,
                                 const GpuHardwareCostProfile &hw,
                                 const DagCtePlanSummary &dag_summary,
                                 ExecutionTier execution_tier = ExecutionTier::Tier2Spec,
                                 const std::string &forced_variant = std::string(),
                                 GpuFusionBoundaryStats *stats_out = nullptr);

} // namespace tenzza
} // namespace duckdb
