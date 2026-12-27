// SPDX-License-Identifier: Apache-2.0
// 3-Facet GPU Join Sink & Probe Operator (`JoinSinkProbeOperator`, `GpuHashBuildSink`,
// `DelimDistinctSink`, `GpuJoinProbeOp`) with Single `switch (join_dispatch)` and `IAqeAdaptable`.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO static estimates (SC-19b); ZERO SC-07/SC-08 violations.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_morsel.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/pipeline_executor.hpp"
#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

// Pure declarative Descriptor Facet for JoinSinkProbeOperator.
struct JoinOperatorDescriptor {
    JoinDispatchKind dispatch = JoinDispatchKind::StandardHashJoin;
    JoinStrategy strategy = JoinStrategy::HashJoinMaterialized;
    AotGateClass aot_gate_class = AotGateClass::None;
    DataFeatureTrust data_feature_trust = DataFeatureTrust::UnverifiedEstimate;
    bool supports_aqe = true;
};

namespace join_sink_detail {

// Stack-local RAII guard: StreamRing sync runs strictly BEFORE GPU buffer frees.
class ScopedJoinStreamSyncFirstGuard {
public:
    explicit ScopedJoinStreamSyncFirstGuard(PipelineStreamContext &ctx) : ctx_(ctx) {}
    ~ScopedJoinStreamSyncFirstGuard() noexcept { ctx_.SyncAllNoThrow(); }
    ScopedJoinStreamSyncFirstGuard(const ScopedJoinStreamSyncFirstGuard &) = delete;
    ScopedJoinStreamSyncFirstGuard &operator=(const ScopedJoinStreamSyncFirstGuard &) = delete;
private:
    PipelineStreamContext &ctx_;
};
class ScopedJoinActivePlanGuard {
public:
    ScopedJoinActivePlanGuard(ExecRuntimeState &state, const PhysicalNodePlan *plan_opt) : state_(state), prev_(state.active_node_plan) { state_.active_node_plan = plan_opt; }
    ~ScopedJoinActivePlanGuard() { state_.active_node_plan = prev_; }
    ScopedJoinActivePlanGuard(const ScopedJoinActivePlanGuard &) = delete;
    ScopedJoinActivePlanGuard &operator=(const ScopedJoinActivePlanGuard &) = delete;
private:
    ExecRuntimeState &state_; const PhysicalNodePlan *prev_;
};
inline DeviceTable ExecuteJoinChildNode(ExecRuntimeState &state, const ExecNode &child) { ScopedJoinActivePlanGuard reset_plan(state, nullptr); return ExecuteExecNode(state, child); }
inline ExecutionTier EffectiveJoinTier(const ExecRuntimeState &state, const PhysicalNodePlan *plan_opt = nullptr) {
    return (plan_opt != nullptr && plan_opt->execution_tier == ExecutionTier::Tier1Base) ? ExecutionTier::Tier1Base : state.EffectiveExecutionTier();
}
inline bool IsJoinTier1Base(const ExecRuntimeState &state, const PhysicalNodePlan *plan_opt = nullptr) { return EffectiveJoinTier(state, plan_opt) == ExecutionTier::Tier1Base; }
inline bool IsTier2OnlyJoinVariant(int32_t vh) {
    return vh == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST || vh == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM || vh == TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE;
}
inline bool IsTier2OnlyJoinForcedVariantId(const std::string &fv) {
    return fv == "join.j1_broadcast" || fv == "join.j1_smem_broadcast" || fv == "join.j4_semi_bloom" ||
           fv == "join.j7_sort_merge_range" || fv == "join.j7_range_sort_merge" || fv == "join.partitioned_zeromat";
}
inline bool IsJoinStrategyAuthorizedByPolicy(const AqeFallbackPolicy &policy, JoinStrategy cand) {
    return policy.allowed_join_strategies.empty() || AqeRuntimeDriver::IsJoinStrategyAuthorized(policy, cand);
}
struct JoinLateMatContext {
    const ExecNode *target_join_node = nullptr; std::unordered_set<uint64_t> needed_binds; bool captured = false; uint64_t out_n = 0ULL;
    bool lhs_nullable = false, rhs_nullable = false; DeviceTable lhs_src, rhs_src; DeviceBuffer d_lhs_ids, d_rhs_ids;
};
struct JoinAqeBreakerDecision {
    uint64_t actual_build_rows = 0ULL, actual_build_bytes = 0ULL, measured_build_ndv = 0ULL;
    bool swap_sides_authorized = false, use_sip_bloom = false, aqe_sip_activated = false, use_partitioned_zeromat = false; uint8_t zeromat_partition_bits = 0u;
    bool allow_residual_extremal_rewrite = false, allow_semi_anti_dedup = false; int32_t selected_variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    JoinStrategy effective_strategy = JoinStrategy::HashJoinMaterialized; bool stats_feedback_recorded = false, aqe_replan_applied = false;
};
struct JoinExecOptions {
    const LateProbePayloadOverride *late_override = nullptr; const TenzzaJoinBloomFilterHandle *sip_bloom = nullptr; bool sip_bloom_on_lhs = false;
    JoinLateMatContext *late_mat_opt = nullptr; int rewrite_depth = 0; AqeRuntimeDriver *aqe_driver_opt = nullptr;
    IRuntimeStatsSink *stats_sink_opt = nullptr; PipelineStreamContext *stream_ctx_opt = nullptr; PipelineBufferRegistry *registry_opt = nullptr;
    uint32_t stream_slot = 0u; const JoinAqeBreakerDecision *breaker_decision_opt = nullptr; uint64_t *observed_build_rows_out = nullptr;
};
inline TenzzaTableDesc BuildTableDescAllowIndexed(const DeviceTable &tbl, std::vector<TenzzaColumnView> &views_out) {
    views_out.clear(); views_out.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) views_out.push_back(tbl.columns[c].MakeViewAllowIndexed());
    TenzzaTableDesc d{}; d.num_cols = static_cast<uint32_t>(views_out.size()); d.row_count = tbl.row_count; d.cols = views_out.empty() ? nullptr : &views_out[0];
    return d;
}
bool IsTrivialProjNode(const ExecNode &pn);
bool InlineProjLayerIntoExpr(unique_ptr<Expression> &expr_ptr, const ExecNode &proj);
bool LateCompactMaskedJoinSide(ExecRuntimeState &state, const ExecNode &node, size_t side_idx, DeviceTable &orig_tbl, DeviceTable &thin_out, DeviceBuffer &d_orig_ids_out, uint64_t &surviving_out);
DeviceColumn EvalColConstOpOnGpu(ExecRuntimeState &state, const DeviceColumn &col, uint8_t opcode, int64_t imm_i64, uint8_t const_dt, uint8_t out_dt, const LogicalType &out_lt);
std::shared_ptr<TzdbTableHandle> ResolveTzdbForScanNode(ExecRuntimeState &state, const ExecNode &scan_node);
DeviceBuffer GatherI32BufferOnGpu(ExecRuntimeState &state, const int32_t *d_src_ids, uint64_t src_rows, const int32_t *d_sel_ids, uint64_t sel_rows);
DeviceBuffer MapCompactedJoinRowIdsOnGpu(ExecRuntimeState &state, const DeviceBuffer &d_orig_ids, uint64_t orig_count, const int32_t *d_match_ids, uint64_t match_count, bool allow_null_sentinel = false);
void AppendProjectedGatheredCols(const DeviceTable &src, const vector<idx_t> &proj_map, const int32_t *d_ids, uint64_t out_rows, bool allow_null_sentinel, int32_t device_id, DeviceTable &dst);
bool CaptureJoinLateMatOutput(JoinLateMatContext *ctx, const ExecNode &node, const DeviceTable &lhs_src, const DeviceTable &rhs_src, const DeviceBuffer &lhs_ids_buf, const int32_t *lhs_ids_ptr,
                              const DeviceBuffer &rhs_ids_buf, const int32_t *rhs_ids_ptr, uint64_t out_n, bool lhs_nullable, bool rhs_nullable, int32_t device_id, DeviceTable &out_key_tbl);
DeviceTable AssembleJoinOutputWithLateMat(ExecRuntimeState &state, const ExecNode &node, JoinLateMatContext *late_mat_opt, const DeviceTable &lhs_src, const DeviceTable &rhs_src,
                                          const DeviceBuffer &lhs_ids_buf, const int32_t *lhs_ids_ptr, const DeviceBuffer &rhs_ids_buf, const int32_t *rhs_ids_ptr, uint64_t out_n, bool lhs_nullable, bool rhs_nullable);
DeviceTable FinishPostFilterNonInnerJoinOnGpu(ExecRuntimeState &state, const ExecNode &node, TenzzaJoinKind join_kind, bool flipped_sides, const DeviceTable &lhs_table, const DeviceTable &rhs_table,
    const std::vector<DeviceColumn> &extra_probe_keys, const std::vector<DeviceColumn> &extra_build_keys, const std::vector<TenzzaJoinKeySpec> &key_specs,
    const LateProbePayloadOverride *late_override, JoinLateMatContext *late_mat_opt, const DeviceBuffer &d_cand_probe_ids, const DeviceBuffer &d_cand_build_ids, uint64_t cand_n);
bool ExecuteSipHashJoinWithOpts(ExecRuntimeState &state, const ExecNode &node, const JoinExecOptions *opts_opt, DeviceTable &out_table);
bool IsRowIdPointLookupCandidate(ExecRuntimeState &state, const ExecNode &node);
bool ExecuteRowIdPointLookupJoin(ExecRuntimeState &state, const ExecNode &node, const JoinExecOptions *opts_opt, DeviceTable &out_table);
bool FlattenCorrelatedSemiAntiDelimJoinWithOpts(ExecRuntimeState &state, const ExecNode &node, const JoinExecOptions *opts_opt, DeviceTable &out_table);
bool ExecuteJoinAlgebraicRewriteWithDepth(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table, const DeviceTable &rhs_table,
    const LateProbePayloadOverride *late_override, int rewrite_depth, JoinLateMatContext *late_mat_opt, DeviceTable &out_table);
bool ExecuteJoinStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node, PipelineStreamContext &stream_ctx, PipelineBufferRegistry &registry,
                                AqeRuntimeDriver *aqe_driver_opt, DeviceTable &out_table, uint64_t &observed_build_rows_out, uint64_t &observed_out_rows_out);
inline bool TryExecuteJoinStageOnPipeline(ExecRuntimeState &s, const ExecNode &r, PipelineStreamContext &sc, PipelineBufferRegistry &reg, AqeRuntimeDriver *aqe, DeviceTable &out, uint64_t &ob, uint64_t &oo) { return ExecuteJoinStageOnPipeline(s, r, sc, reg, aqe, out, ob, oo); } // ZT-TEMP-ALIAS
} // namespace join_sink_detail

bool ExecuteTopNOverJoin(ExecRuntimeState &state, const ExecNode &topn_node, DeviceTable &out_table);

// Push-Based GPU Hash Join Build Sink with VRAM budget guard and IAqeAdaptable breaker barrier.
class GpuHashBuildSink final : public GpuSink, public IAqeAdaptable {
public:
    GpuHashBuildSink(ExecRuntimeState &state, const ExecNode &join_node, const PhysicalNodePlan &phys_plan, DeviceId device_id,
                     TenzzaStream stream = nullptr, AqeRuntimeDriver *aqe_driver_opt = nullptr, IRuntimeStatsSink *stats_sink_opt = nullptr, uint64_t vram_budget_bytes = 0ULL);
    ~GpuHashBuildSink() override; GpuHashBuildSink(const GpuHashBuildSink &) = delete; GpuHashBuildSink &operator=(const GpuHashBuildSink &) = delete;
    void ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, GpuMorsel &&morsel) override;
    void Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) override;
    PipelineBreakerKind AqeBreakerKind() const override { return PipelineBreakerKind::HashJoinBuild; }
    bool ApplyAqeReplan(const AqeReplanOutcome &outcome) override;
    void ConsumeTable(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, DeviceTable &&table);
    DeviceTable FinalizeBuildTable(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry *registry_opt = nullptr, PipelineStreamContext *stream_ctx_opt = nullptr);
    void SetProbeContext(uint64_t observed_probe_rows, uint32_t probe_row_bytes, bool both_sides_materialized) { observed_probe_rows_ = observed_probe_rows; probe_row_bytes_ = probe_row_bytes; both_sides_materialized_ = both_sides_materialized; }
    void SetPublishConfig(uint32_t buffer_id, uint32_t consumer_ref_count) { publish_buffer_id_ = buffer_id; publish_ref_count_ = consumer_ref_count; }
    void SetAqeReplanHook(AqeReplanHook hook) { replan_hook_ = std::move(hook); }
    const join_sink_detail::JoinAqeBreakerDecision &Decision() const { return decision_; }
    const TenzzaJoinBloomFilterHandle *SipBloomOrNull() const { return sip_bloom_.active ? &sip_bloom_.handle : nullptr; }
    uint64_t TotalRowsConsumed() const { return total_rows_seen_; }
    uint32_t MorselsConsumed() const { return morsels_consumed_; }
    bool IsFinalized() const { return finalized_; }
private:
    void CheckVramBudgetOrThrow(); void EvaluateBreakerAqeAndFeedback(const DeviceTable &build_table);
    ExecRuntimeState &state_; const ExecNode &join_node_; const PhysicalNodePlan &phys_plan_; DeviceId device_id_; TenzzaStream stream_;
    AqeRuntimeDriver *aqe_driver_opt_; IRuntimeStatsSink *stats_sink_opt_; uint64_t vram_budget_bytes_, observed_probe_rows_, total_rows_seen_, approx_build_bytes_;
    uint32_t probe_row_bytes_, morsels_consumed_, last_stream_slot_, publish_buffer_id_, publish_ref_count_; bool both_sides_materialized_, finalized_;
    std::vector<DeviceTable> build_tables_; ScopedSipBloomFilter sip_bloom_; AqeReplanHook replan_hook_; join_sink_detail::JoinAqeBreakerDecision decision_;
};

// Correlated Delim-Distinct GPU Sink publishing deduplicated keys into PipelineBufferRegistry.
class DelimDistinctSink final : public GpuSink {
public:
    DelimDistinctSink(ExecRuntimeState &state, const ExecNode &delim_node, DeviceId device_id, TenzzaStream stream = nullptr, PipelineStreamContext *stream_ctx_opt = nullptr);
    ~DelimDistinctSink() override; DelimDistinctSink(const DelimDistinctSink &) = delete; DelimDistinctSink &operator=(const DelimDistinctSink &) = delete;
    void ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, GpuMorsel &&morsel) override;
    void Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) override;
    void ConsumeProducerTable(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, const DeviceTable &producer_table);
    void SetPublishConfig(uint32_t buffer_id, uint32_t consumer_ref_count) { publish_buffer_id_ = buffer_id; publish_ref_count_ = consumer_ref_count; }
    uint32_t BufferId() const { return publish_buffer_id_; }
    uint64_t DistinctRowCount() const { return distinct_rows_; }
    static uint32_t CountDelimGetConsumers(const ExecNode &subtree);
    static DeviceTable MaterializeDelimTableFromEntry(ExecRuntimeState &state, const ExecNode &delim_get_node, const DeviceTable &active_delim);
    static DeviceTable AcquireDelimTableFromRegistry(ExecRuntimeState &state, const ExecNode &delim_get_node, PipelineBufferRegistry &registry, uint32_t buffer_id,
                                                     const PipelineStreamContext *stream_ctx_opt, uint32_t stream_slot, bool release_consumer = true);
private:
    ExecRuntimeState &state_; const ExecNode &delim_node_; DeviceId device_id_; TenzzaStream stream_; PipelineStreamContext *stream_ctx_opt_;
    uint32_t publish_buffer_id_, publish_ref_count_, last_stream_slot_; uint64_t distinct_rows_; DeviceTable producer_table_; bool has_producer_;
};

// 3-Facet GPU Join Sink/Probe Operator (Dataflow + Descriptor + IAqeAdaptable).
class JoinSinkProbeOperator final : public IAqeAdaptable {
public:
    JoinSinkProbeOperator(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan *plan_opt = nullptr);
    ~JoinSinkProbeOperator() override {}
    static JoinOperatorDescriptor Describe(const ExecNode &node);
    PipelineBreakerKind AqeBreakerKind() const override { return PipelineBreakerKind::HashJoinBuild; }
    bool ApplyAqeReplan(const AqeReplanOutcome &outcome) override;
    AqeBreakerObservation ObserveRuntime(const DeviceTable &build_table, uint64_t live_headroom_bytes) const;
    join_sink_detail::JoinAqeBreakerDecision SelectNextMode(const DeviceTable &build_table, uint64_t measured_probe_rows, uint32_t measured_probe_row_bytes,
                                                            bool both_sides_materialized, AqeRuntimeDriver *aqe_driver_opt, IRuntimeStatsSink *stats_sink_opt, AqeReplanHook *replan_hook_opt = nullptr);
    DeviceTable Execute(const join_sink_detail::JoinExecOptions *opts_opt = nullptr);
    DeviceTable ExecuteOnTables(const DeviceTable &lhs_table, const DeviceTable &rhs_table, const join_sink_detail::JoinExecOptions &opts);
    DeviceTable ExecuteDelimJoin(const join_sink_detail::JoinExecOptions *opts_opt = nullptr);
private:
    DeviceTable ExecuteMaterializedJoin(const join_sink_detail::JoinExecOptions &base_opts, bool allow_aqe_build_first_sip);
    ExecRuntimeState &state_; const ExecNode &node_; const PhysicalNodePlan &phys_plan_; join_sink_detail::JoinAqeBreakerDecision decision_;
};

// Static facade preserving pipeline_executor / fragment_executor call sites.
class GpuJoinProbeOp {
public:
    static DeviceTable ExecuteJoinNode(ExecRuntimeState &state, const ExecNode &node, const join_sink_detail::JoinExecOptions *opts_opt = nullptr);
    static DeviceTable ExecuteJoinOnTables(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table, const DeviceTable &rhs_table, const join_sink_detail::JoinExecOptions &opts);
    static DeviceTable ExecuteDelimJoinNode(ExecRuntimeState &state, const ExecNode &node, const join_sink_detail::JoinExecOptions *opts_opt = nullptr);
};
} // namespace tenzza
} // namespace duckdb
