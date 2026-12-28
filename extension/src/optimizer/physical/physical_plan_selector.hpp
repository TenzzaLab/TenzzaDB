// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Scalar dictionary route selection changes: MITNAR-1.0, TenzzaLab 2026.
// Phase-2 Single-Pass O(N) Cost-Based PhysicalPlanSelector:
//   1. Bottom-up statistics propagation (`PropagatePlanStats`)
//   2. Rule-Based PhysicalPassManager (4 canonical physical rules)
//   3. All 6 targeted O(N) cost-based selectors (JoinOrder/ResidualGroup,
//      JoinStrategy/SIP, AggStrategy/AQE, Stage ExecTier/AOT + single
//      centralized Tier1Base execution-tier planning gate,
//      FusionBoundary, and Adaptive Morsel Size + <0.5 ms VRAM pre-check skip)
// Strict -std=c++11; ZERO executor/ includes.
#pragma once

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "optimizer/cost/column_stats_provider.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "optimizer/physical/physical_pass_manager.hpp"
#include "plan/exec_ir.hpp"
#include "plan/pipeline_ir.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/kernel_registry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;

namespace tenzza {

struct PhysicalSelectorInput {
    ClientContext *client_ctx;
    int32_t device_id;
    GpuHardwareCostProfile hw;
    bool hw_explicit;
    ExecutionTier execution_tier;
    std::string forced_variant;
    std::vector<std::string> disabled_rules;
    bool verify_plan_invariants;
    uint64_t live_vram_budget_bytes;
    const ColumnStatsProvider *stats_provider;
    const RuntimeStatsCache *runtime_stats_cache;
    IRuntimeStatsSink *stats_feedback_sink;

    PhysicalSelectorInput()
        : client_ctx(nullptr),
          device_id(0),
          hw_explicit(false),
          execution_tier(ExecutionTier::Tier2Spec),
          verify_plan_invariants(false),
          live_vram_budget_bytes(0ULL),
          stats_provider(nullptr),
          runtime_stats_cache(nullptr),
          stats_feedback_sink(nullptr) {}
};

struct PhysicalPlanSelectionReport {
    bool ok;
    std::string error;
    ExecutionTier effective_tier;
    uint64_t stats_prop_us;
    uint64_t physical_rules_us;
    uint64_t selectors_us;
    uint64_t total_planning_us;
    uint64_t vram_precheck_us;
    bool skip_gpu_over_vram;
    std::string host_fallback_reason;
    uint64_t effective_vram_budget_bytes;
    uint64_t total_working_set_bytes;
    uint64_t recommended_initial_morsel_rows;
    bool use_morsel_streaming;
    uint32_t joins_swapped;
    uint32_t residual_build_groups;
    uint32_t sip_blooms_selected;
    uint32_t star_zeromat_marked;
    uint32_t pipeline_stages_sliced;
    uint32_t fusion_boundaries_classified;
    uint32_t dict_demand_nodes_annotated;
    DagCtePlanSummary dag_summary;
    GpuPipelineGraph pipeline_graph;
    PlanningTelemetry telemetry;

    PhysicalPlanSelectionReport()
        : ok(true),
          effective_tier(ExecutionTier::Tier2Spec),
          stats_prop_us(0ULL),
          physical_rules_us(0ULL),
          selectors_us(0ULL),
          total_planning_us(0ULL),
          vram_precheck_us(0ULL),
          skip_gpu_over_vram(false),
          effective_vram_budget_bytes(0ULL),
          total_working_set_bytes(0ULL),
          recommended_initial_morsel_rows(0ULL),
          use_morsel_streaming(false),
          joins_swapped(0u),
          residual_build_groups(0u),
          sip_blooms_selected(0u),
          star_zeromat_marked(0u),
          pipeline_stages_sliced(0u),
          fusion_boundaries_classified(0u),
          dict_demand_nodes_annotated(0u) {}
};

class PhysicalPlanSelector {
public:
    // Executes the complete Phase-2 physical optimization & cost-based selection pipeline
    // in O(N) time (< 300 us median), stamping `node.phys_plan` across `root`, populating
    // `out.pipeline_graph` (with optional `stats_feedback_sink`), and recording white-box
    // `out.telemetry`. Fails closed (`return false`, `out.ok = false`) on unknown or
    // Tier-1-ineligible `forced_variant`.
    static bool Select(ExecNode &root,
                       const PhysicalSelectorInput &in,
                       PhysicalPlanSelectionReport &out);
};

// ============================================================================
// Law 3 Conservative AOT Gate & DataFeatureTrust Centralization
// ============================================================================

// Returns true iff `plan` uses a Class-B (DataFeatureDependent) operator strategy
// or fixed-capacity variant (`agg.a1_smem_direct`, `agg.a2_smem_spill`, `agg.a7_bloom_topk`,
// `HashJoinZeroMatStar`, or static `HashJoinSipPushdown`).
bool IsDataFeatureDependentPlan(const PhysicalNodePlan &plan);

// Centralized Law 3 classification for any PhysicalNodePlan:
// Class-B strategies/variants -> DataFeatureDependent; else ClassifyAotTemplateGateClass().
AotGateClass ClassifyAotGateClass(const PhysicalNodePlan &plan);

// Resolves mathematical/metadata trust and optional proven upper bound for a single expression
// (`HardDomainBound` for BOOL/TINYINT/UTINYINT, literal CASE, small bounded EXTRACT, constants;
// `StorageMetadataExact` for exact `.tzdb` dict/range metadata; `BuildSideMeasured` for runtime
// AQE actuals; otherwise `UnverifiedEstimate`).
DataFeatureTrust ResolveExprDataFeatureTrust(const Expression &expr,
                                             const ExecNode *child,
                                             uint64_t *proven_bound_out = nullptr);

// Resolves node-level DataFeatureTrust and optional proven cardinality/NDV upper bound.
DataFeatureTrust ResolveDataFeatureTrust(const ExecNode &node,
                                         uint64_t *proven_bound_out = nullptr);

// ============================================================================
// White-box enum label helpers (strict -std=c++11)
// ============================================================================

inline const char *ExprExecTierToLabel(ExprExecTier tier, const std::string &selected_variant) {
    if (tier == ExprExecTier::AotCompiled) {
        return "AOT";
    }
    if (tier == ExprExecTier::E5WholeStageJit) {
        return "E5";
    }
    if (selected_variant == "expr.e4_microtile") {
        return "E4";
    }
    return "E3";
}

inline const char *AotTemplateIdToName(AotTemplateId id) {
    switch (id) {
    case AotTemplateId::None:
        return "None";
    case AotTemplateId::TinyAlu:
        return "TinyAlu";
    case AotTemplateId::SortTinyAluTopN:
        return "SortTinyAluTopN";
    case AotTemplateId::AggTinyAlu:
        return "AggTinyAlu";
    case AotTemplateId::StringDictLift:
        return "StringDictLift";
    case AotTemplateId::CondAffineSum:
        return "CondAffineSum";
    case AotTemplateId::ExtractYear:
        return "ExtractYear";
    case AotTemplateId::DateTruncMin:
        return "DateTruncMin";
    case AotTemplateId::DecimalDiscountRevenue:
        return "DecimalDiscountRevenue";
    case AotTemplateId::LinearSumLift:
        return "LinearSumLift";
    case AotTemplateId::RleEvalLift:
        return "RleEvalLift";
    case AotTemplateId::DictDomainLift:
        return "DictDomainLift";
    }
    return "None";
}

inline const char *AggStrategyToName(AggStrategy s) {
    switch (s) {
    case AggStrategy::UngroupedFast:
        return "UngroupedFast";
    case AggStrategy::HashGroupedGlobal:
        return "HashGroupedGlobal";
    case AggStrategy::HashGroupedPartitioned:
        return "HashGroupedPartitioned";
    case AggStrategy::DictLiftedGrouped:
        return "DictLiftedGrouped";
    case AggStrategy::SubtreeMultiAgg:
        return "SubtreeMultiAgg";
    case AggStrategy::TwoStageCompressed:
        return "TwoStageCompressed";
    case AggStrategy::RollupFromCachedProducer:
        return "RollupFromCachedProducer";
    case AggStrategy::ChunkedVarcharGrouped:
        return "ChunkedVarcharGrouped";
    }
    return "HashGroupedGlobal";
}

inline const char *JoinStrategyToName(JoinStrategy s) {
    switch (s) {
    case JoinStrategy::HashJoinMaterialized:
        return "HashJoinMaterialized";
    case JoinStrategy::HashJoinZeroMatStar:
        return "HashJoinZeroMatStar";
    case JoinStrategy::HashJoinPartitioned:
        return "HashJoinPartitioned";
    case JoinStrategy::HashJoinSipPushdown:
        return "HashJoinSipPushdown";
    case JoinStrategy::NestedLoopOrRangeJoin:
        return "NestedLoopOrRangeJoin";
    case JoinStrategy::AsofJoin:
        return "AsofJoin";
    case JoinStrategy::DelimJoin:
        return "DelimJoin";
    }
    return "HashJoinMaterialized";
}

inline const char *SortStrategyToName(SortStrategy s) {
    switch (s) {
    case SortStrategy::FullRadixOrMergeSort:
        return "FullRadixOrMergeSort";
    case SortStrategy::TopNHeapOrPartial:
        return "TopNHeapOrPartial";
    case SortStrategy::TinyAluFusedTopN:
        return "TinyAluFusedTopN";
    case SortStrategy::ChunkedVarcharTopN:
        return "ChunkedVarcharTopN";
    }
    return "FullRadixOrMergeSort";
}

inline const char *WindowStrategyToName(WindowStrategy s) {
    switch (s) {
    case WindowStrategy::GeneralPartitioned:
        return "GeneralPartitioned";
    case WindowStrategy::QualifyTopK:
        return "QualifyTopK";
    case WindowStrategy::BoundedRowsFrame:
        return "BoundedRowsFrame";
    case WindowStrategy::ScratchPartitioned:
        return "ScratchPartitioned";
    }
    return "GeneralPartitioned";
}

inline const char *FusionBoundaryPlanKindToName(FusionBoundaryPlanKind k) {
    switch (k) {
    case FusionBoundaryPlanKind::None:
        return "None";
    case FusionBoundaryPlanKind::LeanAot:
        return "LeanAot";
    case FusionBoundaryPlanKind::JoinProbeExprAgg:
        return "JoinProbeExprAgg";
    case FusionBoundaryPlanKind::WholeStageE5Jit:
        return "WholeStageE5Jit";
    case FusionBoundaryPlanKind::ScanExprTopN:
        return "ScanExprTopN";
    }
    return "None";
}

inline const char *PipelineBreakerKindToName(PipelineBreakerKind k) {
    switch (k) {
    case PipelineBreakerKind::None:
        return "None";
    case PipelineBreakerKind::HashJoinBuild:
        return "HashJoinBuild";
    case PipelineBreakerKind::HashAggregate:
        return "HashAggregate";
    case PipelineBreakerKind::SortOrTopN:
        return "SortOrTopN";
    case PipelineBreakerKind::WindowPartition:
        return "WindowPartition";
    case PipelineBreakerKind::CteMaterialize:
        return "CteMaterialize";
    case PipelineBreakerKind::SetOpMaterialize:
        return "SetOpMaterialize";
    case PipelineBreakerKind::RootResult:
        return "RootResult";
    }
    return "None";
}

inline const char *ExecNodeKindToShortName(ExecNodeKind k) {
    switch (k) {
    case ExecNodeKind::SEQ_SCAN:
        return "SEQ_SCAN";
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
        return "DIRECT_STORAGE_SCAN";
    case ExecNodeKind::CHUNK_GET:
        return "CHUNK_GET";
    case ExecNodeKind::DUMMY_SCAN:
        return "DUMMY_SCAN";
    case ExecNodeKind::EMPTY_RESULT:
        return "EMPTY_RESULT";
    case ExecNodeKind::FILTER:
        return "FILTER";
    case ExecNodeKind::PROJECTION:
        return "PROJECTION";
    case ExecNodeKind::AGGREGATE:
        return "AGGREGATE";
    case ExecNodeKind::COMPARISON_JOIN:
        return "COMPARISON_JOIN";
    case ExecNodeKind::ANY_JOIN:
        return "ANY_JOIN";
    case ExecNodeKind::CROSS_PRODUCT:
        return "CROSS_PRODUCT";
    case ExecNodeKind::DELIM_JOIN:
        return "DELIM_JOIN";
    case ExecNodeKind::DELIM_GET:
        return "DELIM_GET";
    case ExecNodeKind::MATERIALIZED_CTE:
        return "MATERIALIZED_CTE";
    case ExecNodeKind::CTE_REF:
        return "CTE_REF";
    case ExecNodeKind::ORDER_BY:
        return "ORDER_BY";
    case ExecNodeKind::TOP_N:
        return "TOP_N";
    case ExecNodeKind::LIMIT:
        return "LIMIT";
    case ExecNodeKind::DISTINCT:
        return "DISTINCT";
    case ExecNodeKind::WINDOW:
        return "WINDOW";
    case ExecNodeKind::SET_OP:
        return "SET_OP";
    case ExecNodeKind::EXPRESSION_GET:
        return "EXPRESSION_GET";
    case ExecNodeKind::ASOF_JOIN:
        return "ASOF_JOIN";
    }
    return "UNKNOWN";
}

// ============================================================================
// Internal Modular Cost Selector Entrypoints (Selectors 1..6)
// ============================================================================
namespace physical_selectors {

// Selector 1: Join build-side swap + residual build group assignment (O(N)).
void RunSelector1JoinOrderAndResidualGroup(ExecNode &root,
                                           const GpuHardwareCostProfile &hw,
                                           ExecutionTier tier,
                                           PhysicalPlanSelectionReport &report,
                                           ClientContext *client_ctx = nullptr);

// Selector 2: Join strategy selection, SIP Bloom pushdown, & AQE join fallback policy (O(N)).
void RunSelector2JoinStrategyAndSip(ExecNode &root,
                                    const GpuHardwareCostProfile &hw,
                                    ExecutionTier tier,
                                    const std::string &forced_variant,
                                    PhysicalPlanSelectionReport &report,
                                    ClientContext *client_ctx = nullptr);

// Selector 3: Agg/Distinct strategy selection, Star ZeroMat hint, & AQE agg policy (O(N)).
void RunSelector3AggStrategyAndAqe(ClientContext *client_ctx,
                                   int32_t device_id,
                                   ExecNode &root,
                                   const GpuHardwareCostProfile &hw,
                                   ExecutionTier tier,
                                   const std::string &forced_variant,
                                   const DagCtePlanSummary &dag_summary,
                                   PhysicalPlanSelectionReport &report);

// Single centralized fail-closed forced_variant validation gate against KernelRegistry & tier.
bool ValidateForcedVariantForTier(const std::string &forced_variant,
                                  ExecutionTier tier,
                                  std::string &error_out);

// Selector 4: Stage ExecTier (AOT first-class + E1/E2 preserved + E5/E4/E3),
// SortStrategy, WindowStrategy, ScanStrategy, & centralized Tier1Base planning gate (O(N)).
bool RunSelector4ExecTierAndAot(ExecNode &root,
                                const GpuHardwareCostProfile &hw,
                                ExecutionTier tier,
                                const std::string &forced_variant,
                                PhysicalPlanSelectionReport &report);

// Selector 5: Top-down pipeline stage slicing & FusionBoundary classification (O(N)).
void RunSelector5FusionBoundary(ExecNode &root,
                                const GpuHardwareCostProfile &hw,
                                ExecutionTier tier,
                                const std::string &forced_variant,
                                const DagCtePlanSummary &dag_summary,
                                bool dict_propagation_disabled,
                                PhysicalPlanSelectionReport &report);

// Selector 6: <0.5 ms indivisible-breaker VRAM pre-check skip & adaptive initial morsel size (O(N)).
void RunSelector6MorselAndVramPrecheck(ExecNode &root,
                                       const GpuHardwareCostProfile &hw,
                                       ExecutionTier tier,
                                       uint64_t live_budget_bytes,
                                       PhysicalPlanSelectionReport &report);

} // namespace physical_selectors

} // namespace tenzza
} // namespace duckdb
