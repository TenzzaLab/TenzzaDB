// SPDX-License-Identifier: Apache-2.0
// Canonical Pipeline IR, LogicalGpuFragment, fragment streaming specs, and
// lock-free PhysicalFragmentFactory registration interface.
// Strict -std=c++11 compliant; ZERO includes of plan/exec_ir.hpp, planner/,
// optimizer/, executor/, or tenzza_optimizer_hook.hpp.
#pragma once

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "storage/compressed_storage_source.hpp"

#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class ColumnBindingResolver;
class PhysicalPlanGenerator;

namespace tenzza {

struct ExecNode;
struct PhysicalNodePlan;
struct FragmentPlan;
enum class GpuSchedulerRouteKind : uint8_t;
class IRuntimeStatsSink;
class TenzzaClientContextState;

// ============================================================================
// v2 Pipeline Graph & Adaptive Query Execution (AQE) IR
// ============================================================================

enum class PipelineBreakerKind : uint8_t {
    None = 0,
    HashJoinBuild = 1,
    HashAggregate = 2,
    SortOrTopN = 3,
    WindowPartition = 4,
    CteMaterialize = 5,
    SetOpMaterialize = 6,
    RootResult = 7,
};

struct GpuPipelineStage {
    uint32_t stage_id;
    std::vector<uint32_t> upstream_stage_ids;
    PipelineBreakerKind sink_breaker;
    uint64_t estimated_rows;
    uint64_t estimated_vram_bytes;
    bool supports_morsel_streaming;
    GpuSchedulerRouteKind gpu_sched_route;
    bool gpu_sched_supports_spill;
    std::string gpu_sched_ineligible_reason;
    std::string description;
    std::vector<const ExecNode *> nodes;
    std::vector<const PhysicalNodePlan *> physical_nodes;

    GpuPipelineStage()
        : stage_id(0u),
          sink_breaker(PipelineBreakerKind::None),
          estimated_rows(0ULL),
          estimated_vram_bytes(0ULL),
          supports_morsel_streaming(false),
          gpu_sched_route(static_cast<GpuSchedulerRouteKind>(0u)),
          gpu_sched_supports_spill(false) {}
};

struct PipelineBreaker {
    uint32_t breaker_id;
    uint32_t producer_stage_id;
    uint32_t consumer_stage_id;
    PipelineBreakerKind kind;
    uint64_t estimated_rows;
    uint64_t estimated_bytes;
    bool aqe_checkpoint_enabled;

    PipelineBreaker()
        : breaker_id(0u),
          producer_stage_id(0u),
          consumer_stage_id(0u),
          kind(PipelineBreakerKind::None),
          estimated_rows(0ULL),
          estimated_bytes(0ULL),
          aqe_checkpoint_enabled(false) {}
};

struct GpuPipelineGraph {
    std::vector<GpuPipelineStage> stages;
    std::vector<PipelineBreaker> breakers;
    uint32_t root_stage_id;
    uint64_t total_estimated_vram_bytes;
    ExecutionTier execution_tier;
    GpuSchedulerRouteKind gpu_sched_route;
    bool gpu_sched_supports_spill;
    std::string gpu_sched_ineligible_reason;
    // Non-owning feedback sink (implemented by optimizer::RuntimeStatsCache) so
    // executor/ can feed back breaker actuals with ZERO includes of optimizer/.
    IRuntimeStatsSink *stats_feedback_sink;

    GpuPipelineGraph()
        : root_stage_id(0u),
          total_estimated_vram_bytes(0ULL),
          execution_tier(ExecutionTier::Tier2Spec),
          gpu_sched_route(static_cast<GpuSchedulerRouteKind>(0u)),
          gpu_sched_supports_spill(false),
          stats_feedback_sink(nullptr) {}
};

struct AqeBreakerMetrics {
    uint32_t breaker_id;
    uint64_t actual_rows;
    uint64_t actual_bytes;
    uint64_t live_vram_headroom_bytes;
    double elapsed_ms;

    AqeBreakerMetrics()
        : breaker_id(0u),
          actual_rows(0ULL),
          actual_bytes(0ULL),
          live_vram_headroom_bytes(0ULL),
          elapsed_ms(0.0) {}
};

struct AqeRuntimeDecision {
    bool replan_required;
    bool switch_to_partitioned;
    bool switch_to_morsel_spill;
    bool swap_join_build_side;
    uint64_t recommended_morsel_rows;
    std::string reason;

    AqeRuntimeDecision()
        : replan_required(false),
          switch_to_partitioned(false),
          switch_to_morsel_spill(false),
          swap_join_build_side(false),
          recommended_morsel_rows(0ULL) {}
};

typedef std::function<AqeRuntimeDecision(const AqeBreakerMetrics &)> AqeReplanHook;

// ============================================================================
// Fragment Streaming Descriptors & LogicalGpuFragment
// ============================================================================

enum class StreamingStageKind : uint8_t {
    PASSTHROUGH = 0,
    FILTER = 1,
    PROJECTION = 2,
    AGGREGATE = 3,
    ORDER = 4,
    TOP_N = 5,
    LIMIT = 6,
    DISTINCT = 7,
};

enum class StreamingAggKind : uint8_t {
    COUNT_STAR = 0,
    COUNT_COL = 1,
    SUM = 2,
    AVG = 3,
    MIN = 4,
    MAX = 5,
    COUNT_DISTINCT = 6,
};

struct StreamingAggSpec {
    StreamingAggKind kind;
    unique_ptr<Expression> input_expr;
    LogicalType output_type;

    StreamingAggSpec() : kind(StreamingAggKind::COUNT_STAR) {}
};

// One unary relational stage executed over columnar DataChunks.
struct FragmentStreamingStage {
    StreamingStageKind kind;
    vector<LogicalType> output_types;

    // FILTER
    vector<unique_ptr<Expression>> predicates;
    vector<idx_t> projection_map;

    // PROJECTION
    vector<unique_ptr<Expression>> projections;

    // AGGREGATE
    vector<unique_ptr<Expression>> group_exprs;
    vector<StreamingAggSpec> aggregates;

    // ORDER / TOP_N
    vector<BoundOrderByNode> orders;
    vector<idx_t> order_projections;

    // LIMIT / TOP_N
    int64_t limit;
    int64_t offset;

    // DISTINCT
    vector<unique_ptr<Expression>> distinct_targets;

    FragmentStreamingStage()
        : kind(StreamingStageKind::PASSTHROUGH), limit(-1), offset(0) {}
};

// Childless leaf source execution descriptor backed by a DuckDB table scan plus
// zero or more resolved unary relational stages.
struct FragmentLeafSourceSpec {
    TableFunction table_function;
    unique_ptr<FunctionData> bind_data;
    vector<ColumnIndex> column_ids;
    vector<idx_t> projection_ids;
    vector<LogicalType> scan_types;
    vector<LogicalType> returned_types;
    unique_ptr<TableFilterSet> table_filters;
    StorageBackendKind storage_backend;
    string table_name;
    uint64_t estimated_rows;
    vector<FragmentStreamingStage> stages;

    FragmentLeafSourceSpec()
        : storage_backend(StorageBackendKind::DUCKDB), estimated_rows(0) {}
};

// Non-leaf streaming operator execution descriptor ingesting child DataChunks
// and applying one or more resolved unary relational stages.
struct FragmentStreamingOpSpec {
    vector<LogicalType> input_types;
    vector<FragmentStreamingStage> stages;
};

// Checks FORCE_CPU_FALLBACK / TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK environment overrides.
bool IsFragmentForceCpuFallbackEnabled();

// Unified DuckDB LogicalExtensionOperator representing whole-query root,
// childless leaf source, or non-leaf streaming GPU fragment pushdown.
class LogicalGpuFragment : public LogicalExtensionOperator {
public:
    // Childless constructor for WHOLE_QUERY_ROOT or LEAF_SOURCE.
    LogicalGpuFragment(vector<ColumnBinding> output_bindings_p,
                       vector<LogicalType> output_types_p,
                       idx_t estimated_rows_p,
                       shared_ptr<FragmentPlan> fragment_plan_p,
                       shared_ptr<FragmentLeafSourceSpec> leaf_spec_p,
                       shared_ptr<TenzzaClientContextState> hook_state_p);

    // Non-leaf constructor for STREAMING_OPERATOR ingesting child operator(s).
    LogicalGpuFragment(vector<ColumnBinding> output_bindings_p,
                       vector<LogicalType> output_types_p,
                       idx_t estimated_rows_p,
                       shared_ptr<FragmentPlan> fragment_plan_p,
                       shared_ptr<FragmentStreamingOpSpec> streaming_spec_p,
                       unique_ptr<LogicalOperator> child_p,
                       shared_ptr<TenzzaClientContextState> hook_state_p);

    PhysicalOperator &CreatePlan(ClientContext &context,
                                 PhysicalPlanGenerator &planner) override;

    vector<ColumnBinding> GetColumnBindings() override;
    void ResolveColumnBindings(ColumnBindingResolver &res,
                               vector<ColumnBinding> &bindings) override;
    vector<idx_t> GetTableIndex() const override;
    idx_t EstimateCardinality(ClientContext &context) override;
    string GetName() const override;
    string GetExtensionName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    bool SupportSerialization() const override {
        return false;
    }

    const shared_ptr<FragmentPlan> &GetFragmentPlan() const {
        return fragment_plan;
    }

    const vector<LogicalType> &GetOutputTypes() const {
        return output_types;
    }

    idx_t GetEstimatedRows() const {
        return estimated_rows;
    }

    const shared_ptr<FragmentLeafSourceSpec> &GetLeafSpec() const {
        return leaf_spec;
    }

    const shared_ptr<FragmentStreamingOpSpec> &GetStreamingSpec() const {
        return streaming_spec;
    }

    const shared_ptr<TenzzaClientContextState> &GetHookState() const {
        return hook_state;
    }

    idx_t NativePhysicalChildren() const {
        return children.size();
    }

protected:
    void ResolveTypes() override;

private:
    vector<ColumnBinding> output_bindings;
    vector<LogicalType> output_types;
    idx_t estimated_rows;
    shared_ptr<FragmentPlan> fragment_plan;
    shared_ptr<FragmentLeafSourceSpec> leaf_spec;
    shared_ptr<FragmentStreamingOpSpec> streaming_spec;
    shared_ptr<TenzzaClientContextState> hook_state;

public:
    PlanningTelemetry planning_telemetry;
};

// ============================================================================
// Decoupled PhysicalFragmentFactory registration interface
// ============================================================================

class PhysicalFragmentFactory {
public:
    virtual ~PhysicalFragmentFactory() {}
    virtual PhysicalOperator &CreatePhysicalFragment(ClientContext &context,
                                                     PhysicalPlanGenerator &planner,
                                                     LogicalGpuFragment &logical_op) const = 0;
    virtual bool PlanContainsGpuFragment(const PhysicalOperator &op) const = 0;
    virtual bool PlanContainsGpuFragmentSource(const PhysicalOperator &op) const = 0;
    virtual bool PlanContainsGpuFragmentOperator(const PhysicalOperator &op) const = 0;
    virtual idx_t CountPhysicalChildren(const PhysicalOperator &op) const = 0;
    virtual bool PlanContainsSubtreeMultiAgg(const PhysicalOperator &op) const = 0;
    virtual shared_ptr<FragmentPlan> GetSourceFragmentPlan(const PhysicalOperator &op) const = 0;
    virtual bool PlanMatchesCompiledPolicy(const PhysicalOperator &op,
                                           ExecutionTier current_tier,
                                           const std::string &current_disabled_rules) const = 0;
};

inline std::atomic<const PhysicalFragmentFactory *> &PhysicalFragmentFactorySlot() {
    static std::atomic<const PhysicalFragmentFactory *> slot(nullptr);
    return slot;
}

inline void RegisterPhysicalFragmentFactory(const PhysicalFragmentFactory *factory) {
    PhysicalFragmentFactorySlot().store(factory, std::memory_order_release);
}

inline const PhysicalFragmentFactory *GetPhysicalFragmentFactory() {
    return PhysicalFragmentFactorySlot().load(std::memory_order_acquire);
}

// Formats white-box PlanningTelemetry fields into DuckDB EXPLAIN parameter maps.
// Used by LogicalGpuFragment::ParamsToString() (single ODR-safe definition).
inline void FormatLogicalFragmentExplainParams(const PlanningTelemetry &telemetry,
                                               InsertionOrderPreservingMap<string> &result) {
    result["execution_tier"] = ExecutionTierToName(telemetry.execution_tier);
    if (!telemetry.fired_rules.empty()) {
        std::string joined;
        for (size_t i = 0u; i < telemetry.fired_rules.size(); ++i) {
            if (i > 0u) {
                joined.push_back(',');
            }
            joined += telemetry.fired_rules[i];
        }
        result["fired_rules"] = joined;
    }
    if (!telemetry.disabled_rules.empty()) {
        result["disabled_rules"] = telemetry.disabled_rules;
    }
    if (telemetry.planning_us > 0ULL) {
        result["planning_us"] = std::to_string(telemetry.planning_us);
    }
    if (telemetry.vram_precheck_skipped) {
        result["vram_precheck_skipped"] = "true";
        result["vram_precheck_us"] = std::to_string(telemetry.vram_precheck_us);
    }
    if (!telemetry.host_fallback_reason.empty()) {
        result["host_fallback_reason"] = telemetry.host_fallback_reason;
    }
    if (!telemetry.stages.empty()) {
        std::string stage_summary;
        for (size_t i = 0u; i < telemetry.stages.size(); ++i) {
            if (i > 0u) {
                stage_summary.append("; ");
            }
            const StageExplainTelemetry &st = telemetry.stages[i];
            stage_summary.append("S");
            stage_summary.append(std::to_string(st.stage_id));
            stage_summary.push_back(':');
            stage_summary.append(st.op_summary.empty() ? "OP" : st.op_summary);
            stage_summary.push_back('[');
            stage_summary.append(st.chosen_strategy.empty() ? "default" : st.chosen_strategy);
            if (!st.expr_tier.empty()) {
                stage_summary.push_back('|');
                stage_summary.append(st.expr_tier);
            }
            if (!st.aot_template.empty() && st.aot_template != "None") {
                stage_summary.push_back(':');
                stage_summary.append(st.aot_template);
            }
            stage_summary.append("|rows=");
            stage_summary.append(std::to_string(st.estimated_rows));
            if (st.estimated_ndv > 0ULL) {
                stage_summary.append("|ndv=");
                stage_summary.append(std::to_string(st.estimated_ndv));
            }
            stage_summary.push_back(']');
        }
        result["stages"] = stage_summary;
    }
}

// Physical plan inspection utilities (traversing PREPARE/EXECUTE wrappers cleanly).
bool PhysicalPlanContainsGpuFragment(const PhysicalOperator &op);
bool PhysicalPlanContainsGpuFragmentSource(const PhysicalOperator &op);
bool PhysicalPlanContainsGpuFragmentOperator(const PhysicalOperator &op);
idx_t CountGpuFragmentPhysicalChildren(const PhysicalOperator &op);
bool PhysicalPlanContainsGpuSubtreeMultiAgg(const PhysicalOperator &op);
shared_ptr<FragmentPlan> GetGpuFragmentPlanIfSource(const PhysicalOperator &op);
bool PhysicalPlanMatchesFragmentPolicy(const PhysicalOperator &op,
                                       ExecutionTier current_tier,
                                       const std::string &current_disabled_rules);

} // namespace tenzza
} // namespace duckdb
