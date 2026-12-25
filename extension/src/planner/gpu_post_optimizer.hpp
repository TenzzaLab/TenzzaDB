// SPDX-License-Identifier: Apache-2.0
// Post-DuckDB GPU Optimizer Pass:
//   1. Strips DuckDB CPU-only __internal_compress_* / __internal_decompress_* shells when safe.
//   2. Performs GPU-cost-guided join reordering (smaller build side on right for INNER joins).
//   3. Detects multi-way Star-Join ZeroMat & build-side SIP pushdown opportunities.
//   4. Annotates ExecNode trees for DagCteCache (duplicated/subsumed subtrees) & Plan-Scoped CSE.
// Strict -std=c++11.
#pragma once

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "duckdb/common/unique_ptr.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class LogicalOperator;

namespace tenzza {

struct ExecNode;

struct GpuPostOptStats {
    uint32_t compress_shells_stripped;
    uint32_t small_in_joins_folded;
    uint32_t projections_collapsed;
    uint32_t joins_reordered;
    uint32_t star_zeromat_marked;
    uint32_t sip_pushdowns_marked;
    uint32_t dag_cte_shared_nodes;
    uint32_t cse_subexprs_deduped;
    uint32_t pipeline_stages_sliced;
    uint32_t fusion_boundaries_classified;
    uint32_t dict_demand_nodes_annotated;

    GpuPostOptStats()
        : compress_shells_stripped(0u),
          small_in_joins_folded(0u),
          projections_collapsed(0u),
          joins_reordered(0u),
          star_zeromat_marked(0u),
          sip_pushdowns_marked(0u),
          dag_cte_shared_nodes(0u),
          cse_subexprs_deduped(0u),
          pipeline_stages_sliced(0u),
          fusion_boundaries_classified(0u),
          dict_demand_nodes_annotated(0u) {}
};

// Runs post-DuckDB logical rewrites on `plan` (strip CPU compress shells + GPU join reordering).
// Safe & semantics-preserving: never alters output schema, column bindings, or SQL semantics.
void RunGpuPostOptimizer(ClientContext &context,
                         unique_ptr<LogicalOperator> &plan,
                         int32_t device_id,
                         GpuPostOptStats *stats_out = nullptr);

// Annotates lowered ExecNode tree with hardware-cost Star-ZeroMat / SIP hints,
// structural DAG CTE sharing + plan-scoped CSE metadata, and unified fusion boundaries.
void RunExecTreePostOptimizer(ExecNode &root,
                              int32_t device_id,
                              GpuPostOptStats *stats_out = nullptr,
                              ExecutionTier execution_tier = ExecutionTier::Tier2Spec,
                              const std::string &forced_variant = std::string());

// Runs PhysicalPlanSelector::Select over `root` honoring ClientContext, ExecutionTier,
// forced_variant, and canonical disabled_rules, merging physical telemetry into `telemetry_out`.
bool RunExecTreePostOptimizerWithTelemetry(ClientContext *context,
                                           ExecNode &root,
                                           int32_t device_id,
                                           ExecutionTier execution_tier,
                                           const std::string &forced_variant,
                                           const std::vector<std::string> &disabled_rules,
                                           GpuPostOptStats *stats_out = nullptr,
                                           PlanningTelemetry *telemetry_out = nullptr,
                                           std::string *error_out = nullptr);

} // namespace tenzza
} // namespace duckdb
