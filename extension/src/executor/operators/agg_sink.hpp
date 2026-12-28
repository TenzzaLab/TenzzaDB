// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Scalar dictionary and composite distinct route execution changes: MITNAR-1.0, TenzzaLab 2026.
// 3-Facet Push-Based GPU Aggregate Sink (`GpuAggSink` / `GpuAggSinkOperator`) with Single
// `switch (agg_dispatch)`, `IAqeAdaptable`, zero `Try*`, and zero static estimates (ZT-05).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO mutable statics;
// ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_morsel.hpp"
#include "executor/ops_internal.hpp"
#include "executor/pipeline_executor.hpp"
#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "tenzza_expr_api.h"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Pure declarative Descriptor Facet & measured AQE decision for GpuAggSinkOperator.
struct AggOperatorDescriptor {
    AggDispatchKind dispatch = AggDispatchKind::StandardAgg;
    AggStrategy strategy = AggStrategy::HashGroupedGlobal;
    AotGateClass aot_gate_class = AotGateClass::None;
    DataFeatureTrust data_feature_trust = DataFeatureTrust::UnverifiedEstimate;
    bool supports_aqe = true;
};
struct AggAqeBreakerDecision {
    uint64_t observed_rows = 0ULL, estimated_ht_bytes = 0ULL, live_headroom_bytes = 0ULL;
    AggStrategy effective_strategy = AggStrategy::HashGroupedGlobal;
    int32_t selected_variant_hint = TENZZA_AGG_VARIANT_AUTO;
    bool aqe_replan_applied = false, use_radix_partition = false;
};

namespace ast_analysis {
struct LocalDictPreAggPlanAst;
} // namespace ast_analysis

struct CompositeCountDistinctPlan;

namespace ops_detail {
bool ExecuteTzdbMetadataCountStar(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table);
#ifdef TENZZA_PACKED_VARCHAR_130
bool ExtractSingleVarcharS1Filter(const StoreScanSource &src, const ExecNode &scan_node, const ExecNode *mid_filter_or_null, const std::vector<StoreColSpec> &scan_out_specs, const StoreColSpec *required_col_or_null, bool allow_order_ops, SingleVarcharS1FilterInfo &out);
bool ExecuteStoreFilteredCountStar(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table);
bool ExecuteZeroCopyLocalDictSliceGroupAgg(ExecRuntimeState &state, const ExecNode &agg_node, const GroupedAggExecOptions *override_opts, DeviceTable &out_table);
bool PrepareFusedCondCaseAggInput(ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &input_out, std::vector<DeviceColumn> &pre_eval_keys_out, std::vector<uint8_t> &has_pre_eval_key_out, bool &empty_result_out);
#endif
bool ExecuteLocalDictCompressedPreAgg(ExecRuntimeState &state, const ExecNode &agg_node, const LocalDictPreAggPlan &plan, const DeviceTable &base_input, const GroupedAggExecOptions *override_opts, DeviceTable &out_table);
DeviceTable ExecuteScalarDictPreAgg(ExecRuntimeState &state, const ExecNode &agg_node, const ast_analysis::LocalDictPreAggPlanAst &compiled, const DeviceTable &base_input);
bool CountSingleVarcharDictExprFilter(ExecRuntimeState &state, const DeviceColumn &base_col, const Expression &pred_expr_ref0, uint64_t &count_out);
bool ExecuteAggregateWithStrippedGroupKeys(ExecRuntimeState &state, const ExecNode &node, const GroupedAggExecOptions *override_opts, CapturedAggWorkTable *captured_work_out, DeviceTable &out_table);
bool ExecuteFusedExprAggregate(ExecRuntimeState &state, const ExecNode &node, const GroupedAggExecOptions *override_opts, CapturedAggWorkTable *captured_work_out, DeviceTable &out_table);
DeviceTable ExecuteStampedCompositeCountDistinctAgg(ExecRuntimeState &state, const ExecNode &node, const CompositeCountDistinctPlan &plan, const DeviceTable *precomputed_input_or_null);
} // namespace ops_detail

namespace agg_sink_detail {
inline uint64_t SaturatingMulU64(uint64_t a, uint64_t b) { return (a == 0ULL || b == 0ULL) ? 0ULL : ((a > std::numeric_limits<uint64_t>::max() / b) ? std::numeric_limits<uint64_t>::max() : (a * b)); }
inline uint64_t SaturatingAddU64(uint64_t a, uint64_t b) { return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max() : (a + b); }
inline bool IsHeadroomKnown(uint64_t hr) { return hr != plan::MemoryBoundedPolicy::kHeadroomUnknown; }

struct ScalarDictLiveVramPreflight {
    uint64_t cold_bytes;
    uint64_t prepare_peak_bytes;
    uint64_t expr_work_bytes;
    uint64_t required_bytes;
    uint64_t avail_at_prepare_check;
    uint64_t prep_max_flat_bytes;
    bool under_live_pressure;
    ScalarDictLiveVramPreflight()
        : cold_bytes(0ULL), prepare_peak_bytes(0ULL), expr_work_bytes(0ULL),
          required_bytes(0ULL), avail_at_prepare_check(0ULL), prep_max_flat_bytes(0ULL),
          under_live_pressure(false) {}
};
ScalarDictLiveVramPreflight EvaluateScalarDictLiveVramPreflight(
    const ast_analysis::LocalDictPreAggPlanAst &compiled,
    uint64_t live_headroom_bytes,
    uint64_t cold_col_bytes);

inline ExecutionTier EffectiveAggTier(const ExecRuntimeState &state, const PhysicalNodePlan *plan_opt = nullptr) {
    return (plan_opt != nullptr && plan_opt->execution_tier == ExecutionTier::Tier1Base) ? ExecutionTier::Tier1Base : state.EffectiveExecutionTier();
}
inline bool IsAggTier1Base(const ExecRuntimeState &state, const PhysicalNodePlan *plan_opt = nullptr) {
    return EffectiveAggTier(state, plan_opt) == ExecutionTier::Tier1Base;
}
inline bool ShouldEnableAggAotOrE5Kernel(const ExecRuntimeState &state, const PhysicalNodePlan *plan_opt = nullptr) {
    if (IsAggTier1Base(state, plan_opt) || state.forced_variant == "expr.e3_bytecode_vm" || state.forced_variant == "expr.e4_microtile") return false;
    const PhysicalNodePlan *p = (plan_opt != nullptr) ? plan_opt : state.active_node_plan;
    if (p == nullptr || !p->cost_selected) return true;
    if (p->set_disable_spec_expr_flag) return false;
    return p->aot_template == AotTemplateId::AggTinyAlu || p->aot_template == AotTemplateId::TinyAlu ||
           p->aot_template == AotTemplateId::CondAffineSum || p->aot_template == AotTemplateId::DecimalDiscountRevenue ||
           p->aot_template == AotTemplateId::LinearSumLift || p->aot_template == AotTemplateId::DictDomainLift ||
           p->expr_tier == ExprExecTier::E5WholeStageJit || p->fusion_kind == FusionBoundaryPlanKind::WholeStageE5Jit ||
           p->fusion_kind == FusionBoundaryPlanKind::JoinProbeExprAgg;
}
inline void ApplyAggExprSpecPolicyFlag(const ExecRuntimeState &state, const PhysicalNodePlan *plan_opt, TenzzaExprProgramDesc &prog) {
    if (ShouldEnableAggAotOrE5Kernel(state, plan_opt)) prog.flags &= ~static_cast<uint32_t>(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS);
    else prog.flags |= static_cast<uint32_t>(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS);
}

inline bool ResolveExprColSlot(const Expression &expr, const vector<ColumnBinding> &bindings,
                               size_t max_slots, size_t &slot_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        for (size_t i = 0u; i < bindings.size() && i < max_slots; ++i) {
            if (bindings[i] == cr.binding) { slot_out = i; return true; }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < max_slots) { slot_out = static_cast<size_t>(idx); return true; }
    }
    return false;
}

inline const Expression &PeelLosslessFloatCast(const Expression &expr) {
    const Expression *cur = &expr;
    while (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) break;
        const LogicalTypeId s = bc.child->return_type.id(), d = bc.return_type.id();
        const bool ok_f32 = (s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
                             s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT);
        const bool ok_f64 = ok_f32 || s == LogicalTypeId::INTEGER ||
                            s == LogicalTypeId::UINTEGER || s == LogicalTypeId::FLOAT;
        if (!((d == LogicalTypeId::DOUBLE && ok_f64) || (d == LogicalTypeId::FLOAT && ok_f32))) break;
        cur = bc.child.get();
    }
    return *cur;
}

inline void ClearAggLimitOptions(ops_detail::GroupedAggExecOptions &opts) {
    opts.has_limit = false;
    opts.limit_k = 0ULL;
    opts.offset_m = 0ULL;
    opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    opts.order_desc = false;
    opts.sec_tiebreak_flags = 0u;
    opts.sec_tiebreak_key_idx = 0u;
}

inline const char *AggVariantEnumToId(int32_t v) {
    switch (v) {
    case TENZZA_AGG_VARIANT_A0_TREE_RLE: return "agg.a0_tree_rle";
    case TENZZA_AGG_VARIANT_A1_SMEM_DIRECT: return "agg.a1_smem_direct";
    case TENZZA_AGG_VARIANT_A2_SMEM_SPILL: return "agg.a2_smem_spill";
    case TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG: return "agg.a3_compressed_preagg";
    case TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED: return "agg.a5_radix_partitioned";
    case TENZZA_AGG_VARIANT_A6_SORT_RADIX257: return "agg.a6_sort_radix257";
    case TENZZA_AGG_VARIANT_A7_BLOOM_TOPK: return "agg.a7_bloom_topk";
    case TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT: return "agg.a8_unordered_limit";
    case TENZZA_AGG_VARIANT_L2_RADIX: return "agg.l2_radix";
    case TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT: return "agg.l2_radix_bitmask_distinct";
    default: return "agg.a4_global_hash";
    }
}

inline const char *AggVariantEnumToFamily(int32_t v) {
    switch (v) {
    case TENZZA_AGG_VARIANT_A0_TREE_RLE: return "ungrouped_fixed_aggregate";
    case TENZZA_AGG_VARIANT_A1_SMEM_DIRECT: return "grouped_fixed_count_topn";
    case TENZZA_AGG_VARIANT_A2_SMEM_SPILL: return "grouped_agg_smem_spill";
    case TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG: return "grouped_agg_compressed_preagg";
    case TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED: return "grouped_pair_heavy_agg";
    case TENZZA_AGG_VARIANT_A6_SORT_RADIX257: return "grouped_agg_sort_radix257";
    case TENZZA_AGG_VARIANT_A7_BLOOM_TOPK: return "grouped_agg_bloom_topk";
    case TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT: return "grouped_agg_unordered_limit";
    case TENZZA_AGG_VARIANT_L2_RADIX: return "grouped_agg_l2_radix";
    case TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT: return "grouped_agg_l2_radix_bitmask";
    default: return "grouped_aggregate_scan";
    }
}

inline void RecordExecutedAggVariantCode(ExecRuntimeState &state, int32_t executed_variant) {
    state.RecordVariant(AggVariantEnumToId(executed_variant),
                        AggVariantEnumToFamily(executed_variant));
}

inline LogicalType FallbackLogicalTypeForAggDType(TenzzaDType dt, const LogicalType &return_type) {
    switch (dt) {
    case TENZZA_DTYPE_I128:
        return (return_type.id() == LogicalTypeId::DECIMAL)
                   ? LogicalType::DECIMAL(38, DecimalType::GetScale(return_type))
                   : LogicalType::HUGEINT;
    case TENZZA_DTYPE_I64: return LogicalType::BIGINT;
    case TENZZA_DTYPE_U64: return LogicalType::UBIGINT;
    case TENZZA_DTYPE_F64: return LogicalType::DOUBLE;
    case TENZZA_DTYPE_I32: return LogicalType::INTEGER;
    case TENZZA_DTYPE_U32: return LogicalType::UINTEGER;
    case TENZZA_DTYPE_F32: return LogicalType::FLOAT;
    case TENZZA_DTYPE_I16: return LogicalType::SMALLINT;
    case TENZZA_DTYPE_U16: return LogicalType::USMALLINT;
    case TENZZA_DTYPE_I8: return LogicalType::TINYINT;
    case TENZZA_DTYPE_U8: return LogicalType::UTINYINT;
    case TENZZA_DTYPE_BOOL: return LogicalType::BOOLEAN;
    default: return return_type;
    }
}

inline DeviceColumn CastAggColToReturnType(ExecRuntimeState &state, DeviceColumn col,
                                           const LogicalType &return_type) {
    TenzzaDType expected_dt = col.dtype;
    TryMapLogicalTypeToBridgeDType(return_type, expected_dt);
    if (col.dtype != expected_dt) {
        col.logical_type = FallbackLogicalTypeForAggDType(col.dtype, return_type);
        return CastColumnOnGpu(state, col, return_type);
    }
    col.logical_type = return_type;
    return col;
}

inline TenzzaSortPlanDesc BuildAscAlignSortPlan(size_t num_keys,
                                                std::vector<TenzzaSortKeySpec> &keys_out) {
    keys_out.assign(num_keys, TenzzaSortKeySpec());
    for (size_t k = 0u; k < num_keys; ++k) {
        std::memset(&keys_out[k], 0, sizeof(TenzzaSortKeySpec));
        keys_out[k].col_idx = static_cast<uint32_t>(k);
        keys_out[k].order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST;
    }
    TenzzaSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(num_keys);
    plan.stable_tiebreak = 1u;
    plan.keys = keys_out.empty() ? nullptr : &keys_out[0];
    return plan;
}

inline bool NeedsTypedAvg(const LogicalType &type) {
    return type.id() == LogicalTypeId::DECIMAL || type.id() == LogicalTypeId::SMALLINT;
}
DeviceColumn FinalizeMorselAvg(ExecRuntimeState &state, const DeviceColumn &sum_col, const DeviceColumn &cnt_col,
                               const LogicalType &input_type);
bool PrepareWorkTableViews(ExecRuntimeState &state, const DeviceTable &work_table,
                           const std::vector<TenzzaAggSpec> &agg_specs, const std::vector<TenzzaAggExtSpec> *ext_specs_opt,
                           bool allow_nested, bool force_flat_indexed, bool flat_all_dict,
                           std::vector<DeviceColumn> &mat_holders, std::vector<uint8_t> &encoded_nested_col,
                           std::vector<const DeviceColumn *> &eff_cols, std::vector<TenzzaColumnView> &work_views);
uint64_t ComputeInitialAggGroupCap(int32_t device_id, uint64_t eff_rows, uint64_t estimated_ndv,
                                   bool has_limit, uint64_t limit_k, bool force_single_group,
                                   bool materialize_keys, bool need_rep_base,
                                   const std::vector<TenzzaAggKeySpec> &eff_key_specs,
                                   const std::vector<TenzzaAggKeySpec> &orig_key_specs,
                                   const std::vector<uint8_t> &encoded_nested_col,
                                   const std::vector<const DeviceColumn *> &eff_cols,
                                   const std::vector<TenzzaDType> &eff_out_agg_dtypes,
                                   const TenzzaAggFusedExprInput *fused_or_null,
                                   const std::vector<TenzzaDType> *fused_kdtypes, uint64_t initial_floor,
                                   bool allow_6m_fixed_cap, bool &need_rep_out, uint64_t &out_bpg_out,
                                   bool limit_bounds_output = false);
void AllocateAggOutputCols(int32_t device_id, uint64_t cap_groups, uint64_t varchar_out_boost,
                           bool materialize_keys, const std::vector<TenzzaAggKeySpec> &key_specs,
                           const std::vector<TenzzaAggSpec> &agg_specs, const std::vector<const DeviceColumn *> &eff_cols,
                           const std::vector<LogicalType> &out_agg_types, const std::vector<TenzzaDType> &out_agg_dtypes,
                           const std::vector<uint64_t> &out_agg_vcaps, const TenzzaAggFusedExprInput *fused_or_null,
                           const std::vector<LogicalType> *fused_ktypes, const std::vector<TenzzaDType> *fused_kdtypes,
                           std::vector<DeviceColumn> &out_key_cols, std::vector<TenzzaColumnView> &out_key_views,
                           std::vector<DeviceColumn> &out_agg_cols, std::vector<TenzzaColumnView> &out_agg_views,
                           bool &any_out_varchar_out, uint64_t &max_vcap_out);
bool HandleAggBufferTooSmall(uint64_t out_num_groups, uint64_t max_possible_groups, bool any_out_varchar,
                             uint64_t max_vcap_alloc, bool throw_on_overflow, uint64_t &cap_groups,
                             uint64_t &varchar_out_boost, bool limit_bounds_output = false);
void FinalizeOutColsBasic(std::vector<DeviceColumn> &cols, const std::vector<TenzzaColumnView> &views,
                          uint64_t out_n, int32_t device_id);

inline void PeelProjectionsBelow(const ExecNode &parent, size_t max_depth,
                                 std::vector<const ExecNode *> &projs_out,
                                 const ExecNode *&base_out) {
    projs_out.clear();
    base_out = (!parent.children.empty() && parent.children[0]) ? parent.children[0].get() : nullptr;
    while (base_out != nullptr && base_out->kind == ExecNodeKind::PROJECTION &&
           projs_out.size() < max_depth && base_out->children.size() == 1u &&
           base_out->children[0]) {
        projs_out.push_back(base_out);
        base_out = base_out->children[0].get();
    }
}

inline DeviceTable ApplyProjChain(ExecRuntimeState &state, const std::vector<const ExecNode *> &projs,
                                  DeviceTable &&tbl) {
    DeviceTable cur = std::move(tbl);
    for (size_t p = projs.size(); p > 0u; --p) {
        ScopedActivePlanGuard proj_guard(state, &projs[p - 1u]->phys_plan);
        cur = ExecuteProjectionNodeWithInput(state, *projs[p - 1u], std::move(cur));
    }
    return cur;
}

void RunMultiBatchAggSplit(ExecRuntimeState &state, const DeviceTable &work_table,
                           const std::vector<TenzzaAggKeySpec> &key_specs,
                           const std::vector<TenzzaAggSpec> &agg_specs,
                           const std::vector<LogicalType> &out_agg_types,
                           const std::vector<TenzzaDType> &out_agg_dtypes,
                           const std::vector<uint64_t> &out_agg_vcaps,
                           int32_t variant_hint, const ops_detail::GroupedAggExecOptions &eff_opts,
                           bool *vt_ptr, std::vector<DeviceColumn> &out_key_cols,
                           std::vector<DeviceColumn> &out_agg_cols, TenzzaAggResultDesc &res_desc,
                           DeviceBuffer *d_rep_out = nullptr);
uint64_t ComputeEffectiveRowCount(ExecRuntimeState &state, DeviceTable &tbl);
bool ParseStandardAggOp(const BoundAggregateExpression &agg, bool allow_distinct, bool allow_var, ops_detail::PreparedAggItem &item_out, std::string *err_out = nullptr, bool typed_avg = false);
struct SmallDomainExtractSpec {
    bool active, is_strftime; TenzzaExprOp extract_op; const Expression *arg_expr;
    LogicalType narrow_type; TenzzaDType narrow_dtype; std::string strftime_fmt; uint64_t domain_bound;
    SmallDomainExtractSpec() : active(false), is_strftime(false), extract_op(TENZZA_EOP_EXTRACT_MINUTE), arg_expr(nullptr), narrow_type(LogicalType::UTINYINT), narrow_dtype(TENZZA_DTYPE_U8), domain_bound(0ULL) {}
};
bool MatchSmallDomainExtractExprForExec(const Expression &expr, SmallDomainExtractSpec &spec_out);
bool EvalNarrowedExtractKeyOnGpu(ExecRuntimeState &state, const DeviceTable &tbl, const SmallDomainExtractSpec &spec, ExprLoweringSite site, DeviceColumn &out_col);
DeviceColumn RestoreStrftimeKeyColumnOnGpu(ExecRuntimeState &state, const DeviceColumn &narrow_col, const std::string &fmt, const LogicalType &out_type);
bool PrepareNarrowedExtractProjAggInput(ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &input_out, std::vector<int32_t> &narrowed_slot_for_key, std::vector<std::string> &narrowed_strftime_fmt_for_key, bool &empty_result_out);
DeviceTable ExecuteAggregateViaGpuAggSink(ExecRuntimeState &state, const ExecNode &node, const ops_detail::GroupedAggExecOptions *override_opts, ops_detail::CapturedAggWorkTable *captured_work_out, DeviceTable *precomputed_input_or_null, int partition_depth = 0);
DeviceTable ExecuteAggregateNodeOnTableAtDepth(ExecRuntimeState &state, const ExecNode &node, DeviceTable input, int partition_depth);
bool ExecuteStreamingMorselAggDirect(ExecRuntimeState &state, const ExecNode &agg_node, AqeRuntimeDriver *aqe_driver_opt, const ops_detail::GroupedAggExecOptions *override_opts, DeviceTable &out_table);
bool ExecuteScanFilterAggStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node, PipelineStreamContext &stream_ctx, AqeRuntimeDriver *aqe_driver_opt, DeviceTable &out_table, uint64_t &observed_input_rows_out, uint64_t &observed_groups_out, const ops_detail::GroupedAggExecOptions *override_opts = nullptr, bool require_streaming = false);
bool ExecuteTopNAggStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node, PipelineStreamContext &stream_ctx, AqeRuntimeDriver *aqe_driver_opt, DeviceTable &out_table, uint64_t &observed_input_rows_out, uint64_t &observed_groups_out);

} // namespace agg_sink_detail

class GpuAggSink final : public GpuSink, public IAqeAdaptable {
public:
    GpuAggSink(ExecRuntimeState &state, const ExecNode &agg_node,
               const PhysicalNodePlan &phys_plan, DeviceId device_id,
               TenzzaStream stream = nullptr,
               const ops_detail::GroupedAggExecOptions *override_opts = nullptr,
               AqeRuntimeDriver *aqe_driver_opt = nullptr,
               int partition_depth = 0);
    ~GpuAggSink() override;
    GpuAggSink(const GpuAggSink &) = delete;
    GpuAggSink &operator=(const GpuAggSink &) = delete;

    void ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot,
                       GpuMorsel &&morsel) override;
    void Finalize(DeviceId device_id, TenzzaStream stream,
                  PipelineBufferRegistry &registry) override;

    // Descriptor Facet (pure declarative metadata).
    static AggOperatorDescriptor Describe(const ExecNode &node, const PhysicalNodePlan *plan_opt = nullptr);

    // Optional AQE Facet (IAqeAdaptable — strictly measured runtime observations).
    PipelineBreakerKind AqeBreakerKind() const override { return PipelineBreakerKind::HashAggregate; }
    bool ApplyAqeReplan(const AqeReplanOutcome &outcome) override;
    AqeBreakerObservation ObserveRuntime(const DeviceTable &input, uint64_t live_headroom_bytes,
                                         uint64_t measured_slot_bytes, uint64_t dom_cap) const;
    AggAqeBreakerDecision SelectNextMode(const DeviceTable &input, uint64_t domain_or_measured_ndv,
                                         bool has_limit, bool any_varchar_key, bool is_tier1, int32_t current_variant_hint);
    const AggAqeBreakerDecision &AqeDecision() const { return aqe_decision_; }

    bool CanDecomposeRollingMerge();
    void ConsumeDeviceTableMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot,
                                  DeviceTable &&morsel, bool is_whole_table);
    DeviceTable FinalizeTable(DeviceId device_id, TenzzaStream stream,
                              PipelineBufferRegistry *registry_opt = nullptr,
                              uint32_t publish_buffer_id = 0u,
                              uint32_t consumer_ref_count = 0u);
    DeviceTable ExecuteDirect(ops_detail::CapturedAggWorkTable *captured_work_out,
                              DeviceTable *precomputed_input_or_null);

    uint64_t TotalRowsSeen() const { return total_rows_seen_; }
    uint32_t MorselsConsumed() const { return morsels_consumed_; }
    void SetPublishConfig(uint32_t buffer_id, uint32_t consumer_ref_count) {
        publish_buffer_id_ = buffer_id;
        publish_ref_count_ = consumer_ref_count;
    }

private:
    enum DecompAggKind : uint8_t {
        DECOMP_COUNT = 0, DECOMP_SUM = 1, DECOMP_MIN = 2, DECOMP_MAX = 3, DECOMP_AVG = 4
    };
    struct DecompAggSpec {
        DecompAggKind kind;
        size_t col_a;
        size_t col_b;
        DecompAggSpec() : kind(DECOMP_COUNT), col_a(0u), col_b(0u) {}
    };

    void EnsureDecomposableChecked();
    void InitDecomposablePlanIfEligible();
    DeviceTable MergePartialTables(std::vector<DeviceTable> &partials);
    DeviceTable RetDirectResult(DeviceTable &&t, bool clear_cap, ops_detail::CapturedAggWorkTable *cap_out);
    DeviceTable RetEmptyResult(ops_detail::CapturedAggWorkTable *cap_out);
    DeviceTable ExecuteSingleShotCore(DeviceTable &&input, ops_detail::CapturedAggWorkTable *captured_work_out);
    DeviceTable ExecuteDirectByDispatch(uint32_t tried_mask, const ops_detail::GroupedAggExecOptions *eff_override, ops_detail::CapturedAggWorkTable *captured_work_out, DeviceTable *precomputed_input_or_null);
    DeviceTable ExecuteStandardAggDirect(const ops_detail::GroupedAggExecOptions *eff_override, ops_detail::CapturedAggWorkTable *captured_work_out, DeviceTable *precomputed_input_or_null, const CompositeCountDistinctPlan *single_pass_composite_opt = nullptr, bool direct_child_only = false);
    DeviceTable ExecuteStampedCompositeCountDistinctDirect(const ops_detail::GroupedAggExecOptions *eff_override, ops_detail::CapturedAggWorkTable *captured_work_out, DeviceTable *precomputed_input_or_null);
    DeviceTable ExecuteStampedScalarDictDirect(const ops_detail::GroupedAggExecOptions *eff_override, ops_detail::CapturedAggWorkTable *captured_work_out);
    DeviceTable ExecuteLocalDictOrFallback(const ops_detail::GroupedAggExecOptions *eff_override, ops_detail::CapturedAggWorkTable *captured_work_out);

    ExecRuntimeState &state_;
    const ExecNode &agg_node_;
    const PhysicalNodePlan &phys_plan_;
    DeviceId device_id_;
    TenzzaStream stream_;
    const ops_detail::GroupedAggExecOptions *override_opts_;
    AqeRuntimeDriver *aqe_driver_opt_;
    int partition_depth_;
    uint64_t total_rows_seen_;
    uint32_t morsels_consumed_, last_stream_slot_, publish_buffer_id_, publish_ref_count_;
    bool decomposable_checked_, decomposable_ready_, has_whole_table_result_;
    std::unique_ptr<ExecNode> partial_agg_node_, merge_agg_node_;
    std::vector<DecompAggSpec> decomp_specs_;
    std::vector<uint8_t> merge_cast_i64_;
    std::vector<DeviceTable> partial_tables_;
    uint64_t partial_rows_accum_;
    DeviceTable whole_table_result_;
    AggAqeBreakerDecision aqe_decision_;
    bool tiny_fixed_domain_active_;
};

using GpuAggSinkOperator = GpuAggSink;

} // namespace tenzza
} // namespace duckdb
