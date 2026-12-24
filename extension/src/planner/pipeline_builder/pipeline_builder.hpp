// SPDX-License-Identifier: Apache-2.0
// Post-order `ExecNode` -> `GpuPipelineGraph` builder slicing strictly at Pipeline
// Breakers, packing linear non-breaker chains into single `GpuPipelineStage`s,
// computing exact per-buffer `consumer_ref_count`s, and attaching AQE breaker
// descriptors & VRAM precheck metadata.
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.
#pragma once

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "plan/exec_ir.hpp"
#include "plan/pipeline_ir.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Pure `plan/`-compatible selection hints propagated from `PhysicalPlanSelectionReport`
// without creating any planner -> optimizer include edge.
struct PipelineBuildSelectionHints {
    ExecutionTier execution_tier;
    bool vram_precheck_skipped;
    std::string host_fallback_reason;
    uint64_t total_working_set_bytes;
    uint64_t recommended_initial_morsel_rows;
    bool use_morsel_streaming;
    int32_t device_id;
    IRuntimeStatsSink *stats_feedback_sink;

    PipelineBuildSelectionHints()
        : execution_tier(ExecutionTier::Tier2Spec),
          vram_precheck_skipped(false),
          total_working_set_bytes(0ULL),
          recommended_initial_morsel_rows(0ULL),
          use_morsel_streaming(false),
          device_id(0),
          stats_feedback_sink(nullptr) {}
};

// Reference-counted intermediate / CTE / Delim / DAG-shared buffer slot descriptor.
struct PipelineBufferSlotDesc {
    uint32_t buffer_id;
    uint32_t producer_stage_id;
    std::vector<uint32_t> consumer_stage_ids;
    uint32_t consumer_ref_count;
    uint64_t dag_cte_key;
    idx_t cte_or_delim_index;
    bool is_cte_slot;
    bool is_delim_slot;
    int32_t device_id;

    PipelineBufferSlotDesc()
        : buffer_id(0u),
          producer_stage_id(0u),
          consumer_ref_count(0u),
          dag_cte_key(0ULL),
          cte_or_delim_index(0),
          is_cte_slot(false),
          is_delim_slot(false),
          device_id(0) {}
};

// Detailed breaker metadata complementing `plan/pipeline_ir.hpp::PipelineBreaker`.
struct PipelineBreakerDescriptor {
    uint32_t breaker_id;
    uint32_t producer_stage_id;
    uint32_t consumer_stage_id;
    PipelineBreakerKind kind;
    const ExecNode *breaker_node;
    uint64_t stage_fingerprint;
    uint64_t table_hash;
    uint64_t committed_epoch;
    uint64_t est_rows;
    uint64_t est_ndv;
    uint64_t est_bytes;
    uint64_t initial_morsel_rows;
    int32_t device_id;
    AqeFallbackPolicy aqe_policy;

    PipelineBreakerDescriptor()
        : breaker_id(0u),
          producer_stage_id(0u),
          consumer_stage_id(0u),
          kind(PipelineBreakerKind::None),
          breaker_node(nullptr),
          stage_fingerprint(0ULL),
          table_hash(0ULL),
          committed_epoch(0ULL),
          est_rows(0ULL),
          est_ndv(0ULL),
          est_bytes(0ULL),
          initial_morsel_rows(0ULL),
          device_id(0) {}
};

// Rich auxiliary metadata emitted alongside `GpuPipelineGraph` for executor scheduling
// and white-box diagnostics.
struct PipelineBuildMetadata {
    std::vector<PipelineBufferSlotDesc> buffer_slots;
    std::vector<PipelineBreakerDescriptor> breaker_descs;
    std::vector<uint32_t> topo_stage_order;
    bool vram_precheck_skipped;
    std::string host_fallback_reason;
    int32_t device_id;

    PipelineBuildMetadata() : vram_precheck_skipped(false), device_id(0) {}
};

// Returns the PipelineBreakerKind for an `ExecNodeKind` (`None` for linear streaming ops).
PipelineBreakerKind ClassifyPipelineBreakerKind(ExecNodeKind kind);

// Returns true iff `kind` terminates a linear GPU pipeline stage.
bool IsPipelineBreakerExecNode(ExecNodeKind kind);

// Walks `root` post-order, slices stages strictly at Pipeline Breakers, packs linear
// chains (Scan -> Filter -> Proj -> Limit) into single stages, computes exact buffer
// `consumer_ref_count`s, populates `PipelineBreaker`s, and propagates VRAM precheck &
// `stats_feedback_sink` hints into `out_graph`.
bool BuildGpuPipelineGraph(const ExecNode &root,
                           const PipelineBuildSelectionHints *hints_opt,
                           GpuPipelineGraph &out_graph,
                           PipelineBuildMetadata *meta_out = nullptr);

// Convenience overload with default hints.
bool BuildGpuPipelineGraph(const ExecNode &root,
                           GpuPipelineGraph &out_graph,
                           PipelineBuildMetadata *meta_out = nullptr);

} // namespace tenzza
} // namespace duckdb
