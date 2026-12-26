// SPDX-License-Identifier: Apache-2.0
// Unified Push-Based GPU Join Build Sink (`GpuHashBuildSink`), Correlated Delim Sink
// (`DelimDistinctSink`), and Probe Operator (`GpuJoinProbeOp`) (Slice S-4E).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/operators/join_sink_probe.hpp"

#include "abi/nested_column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_residual_rewrite.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_relational_ext.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace join_sink_detail;
DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);

namespace {

static const uint32_t kDefaultDelimBufferId = 0x70000001u;
static const uint64_t kMaxDelimCountWalkDepth = 64u;
uint8_t FlipRangeOp(uint8_t cmp_op) {
    switch (cmp_op) {
    case TENZZA_JOIN_CMP_LT: return static_cast<uint8_t>(TENZZA_JOIN_CMP_GT);
    case TENZZA_JOIN_CMP_LE: return static_cast<uint8_t>(TENZZA_JOIN_CMP_GE);
    case TENZZA_JOIN_CMP_GT: return static_cast<uint8_t>(TENZZA_JOIN_CMP_LT);
    case TENZZA_JOIN_CMP_GE: return static_cast<uint8_t>(TENZZA_JOIN_CMP_LE);
    default: return cmp_op;
    }
}
uint64_t EstimateTableApproxBytes(const DeviceTable &t) {
    const uint64_t rows = EffectiveObservedRows(t), bpr = static_cast<uint64_t>(EstimateObservedRowBytes(t));
    if (rows == 0ULL) return 0ULL;
    const uint64_t max_v = std::numeric_limits<uint64_t>::max();
    return (rows > max_v / bpr) ? max_v : (rows * bpr);
}
bool ProjectJoinInputs(const DeviceTable &source, const std::unordered_set<uint64_t> &used, DeviceTable &out) {
    out.row_count = source.row_count; out.device_id = source.device_id;
    for (size_t i = 0u; i < source.bindings.size(); ++i) {
        if (!used.count(PackBindingKey(source.bindings[i]))) continue;
        if (i >= source.columns.size()) return false;
        out.bindings.push_back(source.bindings[i]); out.columns.push_back(ShareColumn(source.columns[i]));
    }
    return true;
}
bool TryLowerWideJoinComparison(const Expression &predicate, const DeviceTable &build, const DeviceTable &probe, TenzzaExprProgramDesc &program) {
    ExprLoweringOptions opts; opts.site = ExprLoweringSite::JOIN_RESIDUAL;
    const LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(predicate, opts);
    if (!lowered.ok || !lowered.uses_int128 || !lowered.string_ops.empty() ||
        lowered.program.output_dtype != TENZZA_DTYPE_BOOL || lowered.program.collation_is_non_binary ||
        lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS || lowered.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        build.columns.size() + probe.columns.size() > 32u) { return false; }
    program = lowered.program; program.num_inputs = static_cast<uint8_t>(build.columns.size() + probe.columns.size());
    for (uint16_t pc = 0u; pc < program.num_instructions; ++pc) {
        TenzzaExprInstr &ins = program.instructions[pc];
        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN: {
            if (ins.src0_reg >= lowered.inputs.size()) return false;
            const ExprInputColumn &input = lowered.inputs[ins.src0_reg];
            if (input.is_bound_ref) return false;
            idx_t index = 0u;
            if (build.FindColumnByBinding(input.binding, index)) {
                ins.src0_reg = static_cast<uint8_t>(index);
            } else if (probe.FindColumnByBinding(input.binding, index)) {
                ins.src0_reg = static_cast<uint8_t>(build.columns.size() + index);
            } else { return false; }
            break;
        }
        case TENZZA_EOP_REFERENCE: case TENZZA_EOP_CONSTANT:
        case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN: case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
        case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
        case TENZZA_EOP_OR: case TENZZA_EOP_AND: case TENZZA_EOP_NOT:
            break;
        default: return false;
        }
    }
    return true;
}
DeviceTable ConvertMorselToDeviceTable(GpuMorsel &&morsel, DeviceId device_id) {
    const int32_t dev = static_cast<int32_t>(device_id);
    DeviceTable tbl; tbl.device_id = dev; tbl.bindings = std::move(morsel.bindings); tbl.columns.reserve(morsel.columns.size());
    if ((morsel.has_filter_bitmask || morsel.has_row_ids) && morsel.surviving_rows == 0ULL) {
        tbl.row_count = 0ULL;
        for (size_t c = 0u; c < morsel.columns.size(); ++c) {
            const DeviceColumn &src = morsel.columns[c].column;
            tbl.columns.push_back(AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, dev));
        }
        return tbl;
    }
    tbl.row_count = morsel.row_count;
    for (size_t c = 0u; c < morsel.columns.size(); ++c) tbl.columns.push_back(std::move(morsel.columns[c].column));
    if (morsel.has_filter_bitmask && !morsel.filter_bitmask.Empty()) {
        tbl.has_filter_bitmask = true; tbl.filter_bitmask = morsel.filter_bitmask.Buffer().Share();
        if (morsel.surviving_rows <= morsel.row_count) {
            tbl.has_filter_surviving_count = true; tbl.filter_surviving_count = morsel.surviving_rows;
        }
        if (morsel.has_row_ids && !morsel.row_ids.Empty()) tbl.filter_surviving_row_ids = morsel.row_ids.Buffer().Share();
    } else if (morsel.has_row_ids && !morsel.row_ids.Empty()) {
        DeviceTable compacted; compacted.row_count = morsel.surviving_rows; compacted.device_id = dev;
        compacted.bindings = std::move(tbl.bindings); compacted.columns.reserve(tbl.columns.size());
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            compacted.columns.push_back(GatherColumn(tbl.columns[c], morsel.row_ids.As<int32_t>(), morsel.surviving_rows, false, dev));
        }
        return compacted;
    }
    return tbl;
}
void ResolveJoinStatsKeyRec(const ExecNode &node, uint32_t depth, uint64_t &table_hash_out, uint64_t &committed_epoch_out, uint64_t &stage_fp_out) {
    if (depth > 8u) return;
    if (node.est_stats.populated && (node.est_stats.source_table_hash != 0ULL || node.est_stats.stage_fingerprint != 0ULL)) {
        if (table_hash_out == 0ULL) {
            table_hash_out = node.est_stats.source_table_hash; committed_epoch_out = node.est_stats.source_committed_epoch;
        }
        if (stage_fp_out == 0ULL) stage_fp_out = node.est_stats.stage_fingerprint;
        if (table_hash_out != 0ULL && stage_fp_out != 0ULL) return;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            ResolveJoinStatsKeyRec(*node.children[c], depth + 1u, table_hash_out, committed_epoch_out, stage_fp_out);
            if (table_hash_out != 0ULL && stage_fp_out != 0ULL) return;
        }
    }
}
void ResolveJoinStatsKey(const ExecNode &join_node, uint64_t &table_hash_out, uint64_t &committed_epoch_out, uint64_t &stage_fp_out) {
    table_hash_out = 0ULL; committed_epoch_out = 0ULL; stage_fp_out = 0ULL;
    ResolveJoinStatsKeyRec(join_node, 0u, table_hash_out, committed_epoch_out, stage_fp_out);
}
uint32_t CountDelimGetConsumersRecursive(const ExecNode &node, uint32_t depth) {
    if (depth > kMaxDelimCountWalkDepth) return 0u;
    if (node.kind == ExecNodeKind::DELIM_GET) return 1u;
    if (node.kind == ExecNodeKind::DELIM_JOIN) {
        // Only descend into producer child of nested DELIM_JOIN (its consumer uses its own delim).
        const size_t prod_idx = node.delim_flipped ? 1u : 0u;
        return (prod_idx < node.children.size() && node.children[prod_idx])
                   ? CountDelimGetConsumersRecursive(*node.children[prod_idx], depth + 1u) : 0u;
    }
    uint32_t total = 0u;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) total += CountDelimGetConsumersRecursive(*node.children[c], depth + 1u);
    }
    return total;
}
class ScopedDelimStackEntryGuard {
public:
    ScopedDelimStackEntryGuard(std::vector<const DeviceTable *> &st, const DeviceTable *tbl) : stack_(st) { stack_.push_back(tbl); }
    ~ScopedDelimStackEntryGuard() {
        if (!stack_.empty()) stack_.pop_back();
    }
    ScopedDelimStackEntryGuard(const ScopedDelimStackEntryGuard &) = delete;
    ScopedDelimStackEntryGuard &operator=(const ScopedDelimStackEntryGuard &) = delete;
private:
    std::vector<const DeviceTable *> &stack_;
};
bool TryBuildEquiSipBloomOnTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &build_table, int fixed_side_or_neg1,
                                 ScopedSipBloomFilter &bloom_out, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin() || api.join_bloom_build == nullptr || build_table.row_count == 0ULL ||
        node.join_conditions.empty() || node.join_conditions.size() > TENZZA_JOIN_MAX_KEYS) { return false; }
    std::vector<DeviceColumn> bkeys; std::vector<TenzzaColumnView> bviews; std::vector<TenzzaJoinKeySpec> bspecs;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        if (!cond.left || !cond.right) return false;
        if (cond.comparison != ExpressionType::COMPARE_EQUAL && cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) continue;
        if (cond.left->return_type != cond.right->return_type || cond.left->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
            cond.right->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
        const Expression *bexpr = nullptr;
        if (fixed_side_or_neg1 >= 0) {
            bexpr = (fixed_side_or_neg1 == 0) ? cond.left.get() : cond.right.get();
        } else {
            idx_t bcol_idx = 0u;
            if (build_table.FindColumnByBinding(cond.right->Cast<BoundColumnRefExpression>().binding, bcol_idx)) {
                bexpr = cond.right.get();
            } else if (build_table.FindColumnByBinding(cond.left->Cast<BoundColumnRefExpression>().binding, bcol_idx)) {
                bexpr = cond.left.get();
            } else { return false; }
        }
        DeviceColumn bk = EvaluateExprOnGpu(state, build_table, *bexpr, ExprLoweringSite::JOIN_RESIDUAL);
        if (JoinNeedsFlatKey(bk, state.device_id, false)) EnsureFlatOnGpu(bk, state.device_id);
        TenzzaJoinKeySpec ks{};
        ks.build_col_idx = static_cast<uint32_t>(bviews.size()); ks.probe_col_idx = ks.build_col_idx;
        ks.is_not_distinct_from = (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
        ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ); bspecs.push_back(ks); bviews.push_back(bk.MakeViewAllowIndexed());
        bkeys.push_back(std::move(bk));
    }
    if (bspecs.empty()) return false;
    TenzzaTableDesc bdesc{};
    bdesc.num_cols = static_cast<uint32_t>(bviews.size()); bdesc.row_count = build_table.row_count; bdesc.cols = &bviews[0];
    if (api.join_bloom_build(&bdesc, &bspecs[0], static_cast<uint32_t>(bspecs.size()), &bloom_out.handle, device_id) != TENZZA_JOIN_OK) {
        return false;
    }
    bloom_out.active = true; state.RecordKernelLaunch(1ULL);
    return true;
}
bool IsJoinRootNodeKind(ExecNodeKind k) {
    return k == ExecNodeKind::COMPARISON_JOIN || k == ExecNodeKind::ANY_JOIN ||
           k == ExecNodeKind::CROSS_PRODUCT || k == ExecNodeKind::DELIM_JOIN || k == ExecNodeKind::ASOF_JOIN;
}
bool UnwindOuterProjsToJoinOrZeroMatAgg(const ExecNode &root, std::vector<const ExecNode *> &outer_projs_out,
                                        const ExecNode *&target_out, bool &is_zeromat_agg_out) {
    outer_projs_out.clear(); target_out = nullptr; is_zeromat_agg_out = false; const ExecNode *cur = &root;
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
           cur->children.size() == 1u && cur->children[0] && outer_projs_out.size() < 8u) {
        outer_projs_out.push_back(cur); cur = cur->children[0].get();
    }
    if (cur == nullptr) return false;
    if (IsJoinRootNodeKind(cur->kind)) { target_out = cur; return true; }
    if (cur->kind == ExecNodeKind::AGGREGATE && (cur->phys_plan.fusion_kind == FusionBoundaryPlanKind::JoinProbeExprAgg ||
         cur->opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG || cur->opt_prefer_zeromat_star)) {
        target_out = cur; is_zeromat_agg_out = true;
        return true;
    }
    return false;
}
JoinStrategy VariantHintToJoinStrategy(int32_t vh, JoinStrategy fallback) {
    switch (vh) {
    case TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED: return JoinStrategy::HashJoinPartitioned;
    case TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM: return JoinStrategy::HashJoinSipPushdown;
    case TENZZA_JOIN_VARIANT_J5_RANGE_NLJ:
    case TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE: return JoinStrategy::NestedLoopOrRangeJoin;
    case TENZZA_JOIN_VARIANT_J8_ASOF: return JoinStrategy::AsofJoin;
    case TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST:
    case TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE:
    case TENZZA_JOIN_VARIANT_J6_SKEW_COOP: return JoinStrategy::HashJoinMaterialized;
    default: return fallback;
    }
}
} // namespace

// ============================================================================
// GpuHashBuildSink
// ============================================================================
GpuHashBuildSink::GpuHashBuildSink(ExecRuntimeState &state, const ExecNode &join_node, const PhysicalNodePlan &phys_plan, DeviceId device_id,
                                   TenzzaStream stream, AqeRuntimeDriver *aqe_driver_opt,
                                   IRuntimeStatsSink *stats_sink_opt, uint64_t vram_budget_bytes) : state_(state),
      join_node_(join_node), phys_plan_(phys_plan), device_id_(device_id), stream_(stream),
      aqe_driver_opt_(aqe_driver_opt), stats_sink_opt_(stats_sink_opt), vram_budget_bytes_(vram_budget_bytes),
      est_probe_rows_(0ULL), probe_row_bytes_(16u), both_sides_materialized_(false), total_rows_seen_(0ULL),
      approx_build_bytes_(0ULL), morsels_consumed_(0u), last_stream_slot_(0u), publish_buffer_id_(0u), publish_ref_count_(0u), finalized_(false) {}
GpuHashBuildSink::~GpuHashBuildSink() {}
void GpuHashBuildSink::CheckVramBudgetOrThrow() {
    if (vram_budget_bytes_ > 0ULL && approx_build_bytes_ > vram_budget_bytes_) {
        const uint64_t req = approx_build_bytes_; build_tables_.clear(); approx_build_bytes_ = 0ULL;
        throw GpuVramBudgetExceeded(req, vram_budget_bytes_, "GpuHashBuildSink build state exceeds VRAM budget");
    }
}
void GpuHashBuildSink::ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, GpuMorsel &&morsel) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot;
    if (morsel.row_count == 0ULL && !build_tables_.empty()) return;
    DeviceTable tbl = ConvertMorselToDeviceTable(std::move(morsel), device_id); ConsumeTable(device_id, stream, stream_slot, std::move(tbl));
}
void GpuHashBuildSink::ConsumeTable(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, DeviceTable &&table) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot; const uint64_t eff_rows = EffectiveObservedRows(table);
    if (table.row_count == 0ULL && !build_tables_.empty()) return;
    total_rows_seen_ += eff_rows; approx_build_bytes_ += EstimateTableApproxBytes(table);
    ++morsels_consumed_; build_tables_.push_back(std::move(table)); CheckVramBudgetOrThrow();
}
void GpuHashBuildSink::EvaluateBreakerAqeAndFeedback(const DeviceTable &build_table) {
    const ExecutionTier tier = EffectiveJoinTier(state_, &phys_plan_); const bool is_tier1 = (tier == ExecutionTier::Tier1Base);
    const AqeFallbackPolicy &policy = phys_plan_.aqe_fallback;
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(static_cast<int32_t>(device_id_));
    const uint64_t actual_rows = EffectiveObservedRows(build_table); const uint32_t build_bpr = EstimateObservedRowBytes(build_table);
    const uint64_t actual_bytes = EstimateTableApproxBytes(build_table);
    const uint64_t est_ndv = (join_node_.est_stats.populated && join_node_.est_stats.est_ndv > 0ULL)
            ? std::min<uint64_t>(actual_rows, join_node_.est_stats.est_ndv) : actual_rows;
    decision_ = JoinAqeBreakerDecision(); decision_.actual_build_rows = actual_rows; decision_.actual_build_bytes = actual_bytes;
    decision_.est_build_ndv = est_ndv; decision_.effective_strategy = phys_plan_.join_strategy;
    uint64_t table_hash = 0ULL, committed_epoch = 0ULL, stage_fp = 0ULL; ResolveJoinStatsKey(join_node_, table_hash, committed_epoch, stage_fp);
    PipelineBreaker br; br.breaker_id = phys_plan_.pipeline_stage_id; br.producer_stage_id = phys_plan_.pipeline_stage_id;
    br.kind = PipelineBreakerKind::HashJoinBuild; br.estimated_rows = phys_plan_.estimated_rows;
    br.estimated_bytes = phys_plan_.estimated_vram_bytes; br.aqe_checkpoint_enabled = true;
    // 1 & 2. Invoke AqeReplanHook / AqeRuntimeDriver (SC-18a stats cache + fail-closed policy).
    AqeBreakerObservation obs; obs.base.breaker_id = br.breaker_id; obs.base.actual_rows = actual_rows; obs.base.actual_bytes = actual_bytes;
    obs.actual_ndv = est_ndv; obs.is_measured_actual = true; obs.table_hash = table_hash;
    obs.committed_epoch = committed_epoch; obs.stage_fingerprint = stage_fp;
    obs.current_join_strategy = phys_plan_.join_strategy; obs.current_swap_join_sides = phys_plan_.swap_join_sides;
    obs.current_use_sip_bloom = phys_plan_.use_sip_bloom; AqeReplanOutcome aqe_out;
    if (aqe_driver_opt_ != nullptr) {
        (void)aqe_driver_opt_->EvaluateBreakerReplan(br, policy, obs, aqe_out); decision_.aqe_replan_applied = aqe_out.decision.replan_required;
        decision_.stats_feedback_recorded = (table_hash != 0ULL || stage_fp != 0ULL);
    } else if (stats_sink_opt_ != nullptr && (table_hash != 0ULL || stage_fp != 0ULL)) {
        ObservedBreakerStats s; s.actual_rows = actual_rows; s.actual_ndv = (est_ndv > 0ULL) ? est_ndv : actual_rows;
        s.actual_vram_bytes = actual_bytes; s.observation_count = 1ULL;
        stats_sink_opt_->RecordObservedBreakerStats(BreakerStatsKey(table_hash, committed_epoch, stage_fp), s);
        decision_.stats_feedback_recorded = true;
    }
    if (replan_hook_) {
        const AqeRuntimeDecision hook_dec = replan_hook_(obs.base);
        if (hook_dec.replan_required) {
            decision_.aqe_replan_applied = true;
            if (hook_dec.swap_join_build_side && policy.allow_side_swap && join_node_.join_type == JoinType::INNER) {
                aqe_out.decision.swap_join_build_side = true;
            }
            if (hook_dec.switch_to_partitioned && IsJoinStrategyAuthorizedByPolicy(policy, JoinStrategy::HashJoinPartitioned)) {
                aqe_out.join_strategy_changed = true; aqe_out.target_join_strategy = JoinStrategy::HashJoinPartitioned;
            }
        }
    }
    // 2. Side-swap authorization: strictly INNER only AND policy.allow_side_swap!
    decision_.swap_sides_authorized = (join_node_.join_type == JoinType::INNER) && (!phys_plan_.cost_selected || policy.allow_side_swap);
    if (aqe_out.decision.swap_join_build_side && !decision_.swap_sides_authorized) aqe_out.decision.swap_join_build_side = false;
    // 3. Variant refinement (J1/J2/J3/J4) strictly within `policy.allowed_join_strategies` + tier.
    const uint32_t num_keys = std::max<uint32_t>(1u, static_cast<uint32_t>(join_node_.join_conditions.size()));
    TenzzaJoinKind jkind = TENZZA_JOIN_INNER; bool dummy_flip = false; (void)TryMapDuckDbJoinType(join_node_.join_type, jkind, dummy_flip);
    if (aqe_out.join_strategy_changed && IsJoinStrategyAuthorizedByPolicy(policy, aqe_out.target_join_strategy)) {
        decision_.effective_strategy = aqe_out.target_join_strategy;
    }
    if (is_tier1) {
        const uint64_t min_j3 = std::max<uint64_t>(actual_rows / 4ULL, 65536ULL);
        const bool want_j3 = (decision_.effective_strategy == JoinStrategy::HashJoinPartitioned) ||
            (ExceedsHardwareL2JoinBuildThreshold(hw, actual_rows, num_keys) && est_probe_rows_ >= min_j3);
        if (want_j3 && IsJoinStrategyAuthorizedByPolicy(policy, JoinStrategy::HashJoinPartitioned)) {
            decision_.selected_variant_hint = TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
            decision_.effective_strategy = JoinStrategy::HashJoinPartitioned;
        } else {
            decision_.selected_variant_hint = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
            decision_.effective_strategy = JoinStrategy::HashJoinMaterialized;
        }
    } else {
        int32_t cand_vh = SelectJoinVariantAtRuntimeBreaker(hw, actual_rows, build_bpr, est_probe_rows_, probe_row_bytes_, num_keys, true, jkind);
        if (aqe_out.join_strategy_changed && aqe_out.target_join_strategy == JoinStrategy::HashJoinPartitioned) {
            cand_vh = TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
        }
        const JoinStrategy cand_strat = VariantHintToJoinStrategy(cand_vh, decision_.effective_strategy);
        if (IsJoinStrategyAuthorizedByPolicy(policy, cand_strat)) {
            decision_.selected_variant_hint = cand_vh; decision_.effective_strategy = cand_strat;
        } else {
            // Fail closed to J2 chained probe if candidate strategy is unauthorized!
            decision_.selected_variant_hint = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
            decision_.effective_strategy = JoinStrategy::HashJoinMaterialized;
        }
    }
    // 4. Live SIP Bloom authorization (Tier2Spec + policy.allow_runtime_sip + cost benefit).
    const bool sip_policy_ok = !is_tier1 && state_.forced_variant.empty() && (!phys_plan_.cost_selected || policy.allow_runtime_sip);
    if (sip_policy_ok && ShouldEnableRuntimeSipBloom(hw, actual_rows, est_probe_rows_)) {
        if (!(aqe_out.toggle_runtime_sip && !aqe_out.target_use_sip_bloom)) decision_.use_sip_bloom = true;
    }
    // When running build-first push pipeline (probe not yet materialized), build the live GPU
    // SIP Bloom filter right at the breaker boundary and expose it via `SipBloomHandle()`.
    if (!both_sides_materialized_ && decision_.use_sip_bloom && !sip_bloom_.active && actual_rows > 0ULL) {
        (void)TryBuildEquiSipBloomOnTable(state_, join_node_, build_table, -1, sip_bloom_, static_cast<int32_t>(device_id_));
    }
    // 5. ZeroMat Resident vs Partitioned (Tier2Spec + policy authorizes HashJoinZeroMatStar).
    if (!is_tier1 && (!phys_plan_.cost_selected || IsJoinStrategyAuthorizedByPolicy(policy, JoinStrategy::HashJoinZeroMatStar)) &&
        ShouldUsePartitionedZeroMatJoin(hw, actual_rows, build_bpr, est_probe_rows_)) {
        decision_.use_partitioned_zeromat = true;
        decision_.zeromat_partition_bits = static_cast<uint8_t>(
            SelectAdaptiveL2RadixPartBits(hw, std::max<uint64_t>(1ULL, actual_rows), build_bpr, 4u, 8u));
    }
    // 6. Residual Extremal / Semi-Anti build-group profitability (Tier2Spec, zero TLS).
    if (!is_tier1 && state_.forced_variant.empty()) {
        decision_.allow_residual_extremal_rewrite = true; decision_.allow_semi_anti_dedup = (actual_rows > 0ULL);
    }
}
DeviceTable GpuHashBuildSink::FinalizeBuildTable(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry *registry_opt,
                                                 PipelineStreamContext *stream_ctx_opt) {
    device_id_ = device_id; stream_ = stream; DeviceTable out;
    if (build_tables_.empty()) {
        out.device_id = static_cast<int32_t>(device_id); out.row_count = 0ULL;
    } else if (build_tables_.size() == 1u) {
        out = std::move(build_tables_[0]);
    } else {
        vector<LogicalType> types; types.reserve(build_tables_[0].columns.size());
        for (size_t c = 0u; c < build_tables_[0].columns.size(); ++c) types.push_back(build_tables_[0].columns[c].logical_type);
        out = ConcatDeviceTablesOnGpu(state_, build_tables_, types, build_tables_[0].bindings);
    }
    build_tables_.clear(); EvaluateBreakerAqeAndFeedback(out); finalized_ = true;
    if (registry_opt != nullptr && publish_ref_count_ > 0u) {
        DeviceTable shared_copy = ShareTable(out); std::vector<StreamScopedDeviceBuf> empty_bufs;
        registry_opt->Publish(publish_buffer_id_, std::move(shared_copy), std::move(empty_bufs),
                              publish_ref_count_, device_id_, last_stream_slot_, decision_.actual_build_bytes, stream_ctx_opt);
    }
    return out;
}
void GpuHashBuildSink::Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) {
    (void)FinalizeBuildTable(device_id, stream, &registry, nullptr);
}

// ============================================================================
// DelimDistinctSink
// ============================================================================
DelimDistinctSink::DelimDistinctSink(ExecRuntimeState &state, const ExecNode &delim_node,
                                     DeviceId device_id, TenzzaStream stream, PipelineStreamContext *stream_ctx_opt)
    : state_(state), delim_node_(delim_node), device_id_(device_id), stream_(stream),
      stream_ctx_opt_(stream_ctx_opt), publish_buffer_id_(kDefaultDelimBufferId), publish_ref_count_(1u),
      last_stream_slot_(0u), distinct_rows_(0ULL), has_producer_(false) {}
DelimDistinctSink::~DelimDistinctSink() {}
void DelimDistinctSink::ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, GpuMorsel &&morsel) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot;
    DeviceTable tbl = ConvertMorselToDeviceTable(std::move(morsel), device_id);
    if (!has_producer_) {
        producer_table_ = std::move(tbl); has_producer_ = true;
    } else if (tbl.row_count > 0ULL) {
        std::vector<DeviceTable> parts; parts.push_back(std::move(producer_table_)); parts.push_back(std::move(tbl)); vector<LogicalType> types;
        for (size_t c = 0u; c < parts[0].columns.size(); ++c) types.push_back(parts[0].columns[c].logical_type);
        producer_table_ = ConcatDeviceTablesOnGpu(state_, parts, types, parts[0].bindings);
    }
}
void DelimDistinctSink::ConsumeProducerTable(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, const DeviceTable &producer_table) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot; producer_table_ = ShareTable(producer_table); has_producer_ = true;
}
void DelimDistinctSink::Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) {
    device_id_ = device_id; stream_ = stream; DeviceTable raw_delim;
    raw_delim.row_count = producer_table_.row_count; raw_delim.device_id = static_cast<int32_t>(device_id); std::vector<idx_t> all_delim_cols;
    const size_t nd = delim_node_.duplicate_eliminated_columns.size();
    raw_delim.columns.reserve(nd); raw_delim.bindings.reserve(nd); all_delim_cols.reserve(nd);
    for (size_t i = 0u; i < nd; ++i) {
        CheckNonBinaryCollationOrThrow(*delim_node_.duplicate_eliminated_columns[i]);
        raw_delim.columns.push_back(EvaluateExprOnGpu(
            state_, producer_table_, *delim_node_.duplicate_eliminated_columns[i], ExprLoweringSite::GROUP_BY_KEY));
        raw_delim.bindings.push_back(ColumnBinding(0, i)); all_delim_cols.push_back(static_cast<idx_t>(i));
    }
    if (producer_table_.has_filter_bitmask) ShareFilterBitmaskMeta(producer_table_, raw_delim);
    DeviceTable dedup_delim = DeduplicateTableOnGpu(state_, raw_delim, all_delim_cols); distinct_rows_ = dedup_delim.row_count;
    const uint64_t approx_bytes = EstimateTableApproxBytes(dedup_delim); std::vector<StreamScopedDeviceBuf> empty_bufs;
    const uint32_t refs = std::max<uint32_t>(1u, publish_ref_count_);
    registry.Publish(publish_buffer_id_, std::move(dedup_delim), std::move(empty_bufs), refs,
                     device_id_, last_stream_slot_, approx_bytes, stream_ctx_opt_);
}
uint32_t DelimDistinctSink::CountDelimGetConsumers(const ExecNode &subtree) { return CountDelimGetConsumersRecursive(subtree, 0u); }
DeviceTable DelimDistinctSink::MaterializeDelimTableFromEntry(ExecRuntimeState &state, const ExecNode &delim_get_node,
                                                              const DeviceTable &active_delim) {
    DeviceTable out = ShareTable(active_delim);
    if (out.columns.size() != delim_get_node.output_bindings.size()) {
        throw InternalException("DELIM_GET column count mismatch with active delim table");
    }
    for (size_t c = 0u; c < out.columns.size() && c < delim_get_node.output_types.size(); ++c) {
        if (out.columns[c].logical_type != delim_get_node.output_types[c]) {
            out.columns[c] = CastColumnOnGpu(state, out.columns[c], delim_get_node.output_types[c]);
        }
    }
    out.bindings = delim_get_node.output_bindings;
    return out;
}
DeviceTable DelimDistinctSink::AcquireDelimTableFromRegistry(
    ExecRuntimeState &state, const ExecNode &delim_get_node, PipelineBufferRegistry &registry,
    uint32_t buffer_id, const PipelineStreamContext *stream_ctx_opt, uint32_t stream_slot, bool release_consumer) {
    const PipelineBufferRegistry::Entry *entry = registry.AcquireReadOnly(buffer_id);
    if (entry == nullptr) throw InternalException("DELIM_GET buffer_id missing in PipelineBufferRegistry");
    DeviceTable out = MaterializeDelimTableFromEntry(state, delim_get_node, entry->table);
    if (release_consumer && stream_ctx_opt != nullptr) (void)registry.ReleaseConsumer(buffer_id, *stream_ctx_opt, stream_slot);
    return out;
}

// ============================================================================
// GpuJoinProbeOp
// ============================================================================
DeviceTable GpuJoinProbeOp::ExecuteJoinOnTables(ExecRuntimeState &state, const ExecNode &node,
                                                const DeviceTable &lhs_table, const DeviceTable &rhs_table, const JoinExecOptions &opts) {
    CheckQueryCancelled(state.exec_ctx.client); ScopedJoinActivePlanGuard plan_guard(state, &node.phys_plan);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin()) throw NotImplementedException("Native GPU hash_join_v2 symbols unavailable in libtenzza_engine.so");
    TenzzaJoinKind join_kind = TENZZA_JOIN_INNER; bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node.join_type, join_kind, flipped_sides)) throw NotImplementedException("Unsupported SQL JoinType in GPU executor");
    const bool is_tier1 = IsJoinTier1Base(state, &node.phys_plan); int32_t forced_join_hint = TENZZA_JOIN_VARIANT_AUTO;
    const bool has_forced_join = TryParseForcedJoinVariant(state.forced_variant, forced_join_hint);
    if (is_tier1 && IsTier2OnlyJoinForcedVariantId(state.forced_variant)) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
    }
    // Algebraic rewrites (extremal / distinct-2 / build-tuple dedup / disjunctive OR), passing
    // explicit rewrite_depth + late_mat_opt (ZERO TLS!).
    if (!has_forced_join && opts.rewrite_depth == 0) {
        DeviceTable rewrite_out;
        if (TryExecuteJoinAlgebraicRewriteWithDepth(state, node, lhs_table, rhs_table, opts.late_override, opts.rewrite_depth,
                                                    opts.late_mat_opt, rewrite_out)) { return rewrite_out; }
    }
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id); const AqeFallbackPolicy &policy = node.phys_plan.aqe_fallback;
    const bool side_swap_allowed = (join_kind == TENZZA_JOIN_INNER) && (!node.phys_plan.cost_selected || policy.allow_side_swap) &&
        (opts.breaker_decision_opt == nullptr || opts.breaker_decision_opt->swap_sides_authorized);
    const TenzzaJoinBloomFilterHandle *sip_bloom = opts.sip_bloom; bool inner_swapped = false;
    if (side_swap_allowed && !flipped_sides && !lhs_table.has_filter_bitmask) {
        RuntimeJoinSideForce forced_side = RuntimeJoinSideForce::AUTO;
        if (sip_bloom != nullptr) {
            forced_side = opts.sip_bloom_on_lhs ? RuntimeJoinSideForce::FORCE_LHS_BUILD : RuntimeJoinSideForce::FORCE_RHS_BUILD;
        }
        if (ShouldSwapInnerSidesAtRuntime(hw, lhs_table, rhs_table, node.join_type, forced_side,
                                          static_cast<uint32_t>(node.join_conditions.size())) &&
            (!has_forced_join || IsCoreJoinVariant(forced_join_hint))) { inner_swapped = true; }
    }
    const bool swapped = flipped_sides || inner_swapped; const DeviceTable &probe_src = swapped ? rhs_table : lhs_table;
    const DeviceTable &build_src = swapped ? lhs_table : rhs_table;
    if (build_src.has_filter_bitmask) throw InternalException("ExecuteJoinOnTables received an uncompacted build filter bitmask");
    const size_t key_count = node.join_conditions.size();
    if (key_count > UINT32_MAX || probe_src.columns.size() > UINT32_MAX - key_count || build_src.columns.size() > UINT32_MAX - key_count) {
        throw NotImplementedException("Join key or column count exceeds the descriptor index range");
    }
    const bool wide_keys = key_count > TENZZA_JOIN_MAX_KEYS;
    if (wide_keys && has_forced_join && !IsCoreJoinVariant(forced_join_hint)) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
    }
    DeviceTable pred_probe, pred_build;
    TenzzaExprProgramDesc residual_prog{};
    bool has_inline_residual = false, post_filter_residual = false, needs_wide_registers = false;
    if (node.join_predicate) {
        const Expression &pred = *node.join_predicate; CheckNonBinaryCollationOrThrow(pred); std::unordered_set<uint64_t> used;
        if (CollectJoinColRefBindings(pred, used) && ProjectJoinInputs(build_src, used, pred_build) &&
            ProjectJoinInputs(probe_src, used, pred_probe)) {
            has_inline_residual = TryLowerJoinResidualProgram(pred, pred_build, pred_probe, residual_prog);
            if (!has_inline_residual && (!has_forced_join || !IsCoreJoinVariant(forced_join_hint))) {
                needs_wide_registers = TryLowerWideJoinComparison(pred, pred_build, pred_probe, residual_prog);
                has_inline_residual = needs_wide_registers;
            }
        }
        if (!has_inline_residual) post_filter_residual = true;
    }
    const bool post_filter_non_inner = post_filter_residual && (join_kind != TENZZA_JOIN_INNER);
    const TenzzaJoinKind exec_join_kind = post_filter_non_inner ? TENZZA_JOIN_INNER : join_kind;
    const size_t base_build_cols = has_inline_residual ? pred_build.columns.size() : 0u;
    const size_t base_probe_cols = has_inline_residual ? pred_probe.columns.size() : 0u;
    ScopedStoreRefPinGuard join_pin_l(lhs_table, nullptr), join_pin_r(rhs_table, nullptr);
    const bool ind_probe = (join_kind == TENZZA_JOIN_INNER) || (!flipped_sides && (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI));
    bool has_non_equi_cond = false;
    for (size_t k = 0u; !has_non_equi_cond && k < key_count; ++k) {
        const ExpressionType cmp = node.join_conditions[k].comparison;
        if (cmp != ExpressionType::COMPARE_EQUAL && cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) has_non_equi_cond = true;
    }
    if ((has_inline_residual || post_filter_residual || has_non_equi_cond) && ind_probe && !opts.late_override && !opts.late_mat_opt &&
        !probe_src.has_filter_bitmask && probe_src.row_count > 16777216ULL && !wide_keys) {
        const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
        bool any_pv = false;
        for (size_t c = 0u; !any_pv && c < (has_inline_residual ? base_probe_cols : probe_src.columns.size()); ++c)
            if ((has_inline_residual ? pred_probe : probe_src).columns[c].dtype == TENZZA_DTYPE_VARCHAR) any_pv = true;
        const uint64_t res_bpr = 32ULL + (any_pv ? 64ULL : 24ULL) * std::max<uint64_t>(1ULL, base_probe_cols + key_count);
        if (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && probe_src.row_count * res_bpr > hr / 3ULL) {
            const uint64_t raw_cn = (hr / 4ULL) / res_bpr;
            const uint64_t chunk_n = (raw_cn >= 16777216ULL && hr >= (6ULL << 30)) ? 16777216ULL : ((raw_cn >= 8388608ULL && hr >= (3584ULL << 20)) ? 8388608ULL : 4194304ULL);
            pred_probe = DeviceTable(); pred_build = DeviceTable(); JoinExecOptions copts = opts; copts.sip_bloom = nullptr;
            std::vector<DeviceTable> parts;
            for (uint64_t pos = 0ULL; pos < probe_src.row_count; pos += chunk_n) {
                CheckQueryCancelled(state.exec_ctx.client);
                DeviceTable ps = SliceTable(probe_src, pos, std::min<uint64_t>(chunk_n, probe_src.row_count - pos), state.device_id);
                DeviceTable co = ExecuteJoinOnTables(state, node, swapped ? ShareTable(lhs_table) : std::move(ps), swapped ? std::move(ps) : ShareTable(rhs_table), copts);
                if (co.row_count) parts.push_back(std::move(co));
            }
            return ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings);
        }
    }
    if (has_inline_residual) {
        const uint64_t count = uint64_t(base_build_cols) + base_probe_cols + 2ULL * key_count;
        if (count > UINT8_MAX) throw NotImplementedException("Join predicate exceeds expression addressing range");
        for (uint16_t pc = 0u; pc < residual_prog.num_instructions; ++pc) {
            TenzzaExprInstr &ins = residual_prog.instructions[pc];
            if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg >= base_build_cols) ins.src0_reg = static_cast<uint8_t>(ins.src0_reg + key_count);
        }
        residual_prog.num_inputs = static_cast<uint8_t>(count);
    }
    std::vector<DeviceColumn> extra_probe_keys, extra_build_keys; std::vector<TenzzaColumnView> probe_views, build_views;
    probe_views.reserve(base_probe_cols + key_count); build_views.reserve(base_build_cols + key_count);
    for (size_t c = 0u; c < base_probe_cols; ++c) {
        if (pred_probe.columns[c].IsStoreRef()) EnsureFlatOnGpu(pred_probe.columns[c], state.device_id);
        probe_views.push_back(pred_probe.columns[c].MakeView());
    }
    for (size_t c = 0u; c < base_build_cols; ++c) {
        if (pred_build.columns[c].IsStoreRef()) EnsureFlatOnGpu(pred_build.columns[c], state.device_id);
        build_views.push_back(pred_build.columns[c].MakeView());
    }
    std::vector<TenzzaJoinKeySpec> key_specs;
    key_specs.reserve(key_count); extra_probe_keys.reserve(key_count); extra_build_keys.reserve(key_count);
    uint32_t num_equi = 0u, num_non_equi = 0u, ndf_mask = 0u; bool ordinary_equality = true;
    for (size_t k = 0u; k < key_count; ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k]; CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right); TenzzaJoinRangeOp range_op = TENZZA_JOIN_CMP_EQ; bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, range_op, is_ndf)) {
            throw NotImplementedException("Unsupported join comparison operator");
        }
        DeviceColumn l_key = EvaluateExprOnGpu(state, lhs_table, *cond.left, ExprLoweringSite::JOIN_RESIDUAL);
        DeviceColumn r_key = EvaluateExprOnGpu(state, rhs_table, *cond.right, ExprLoweringSite::JOIN_RESIDUAL);
        if (l_key.dtype != r_key.dtype) r_key = CastColumnOnGpu(state, r_key, l_key.logical_type);
        uint8_t cmp_u8 = static_cast<uint8_t>(range_op);
        if (swapped) {
            cmp_u8 = FlipRangeOp(cmp_u8); extra_build_keys.push_back(std::move(l_key)); extra_probe_keys.push_back(std::move(r_key));
        } else { extra_probe_keys.push_back(std::move(l_key)); extra_build_keys.push_back(std::move(r_key)); }
        const uint32_t p_idx = static_cast<uint32_t>(probe_views.size()), b_idx = static_cast<uint32_t>(build_views.size());
        TenzzaColumnView placeholder{};
        probe_views.push_back(placeholder); build_views.push_back(placeholder);
        TenzzaJoinKeySpec ks{};
        ks.build_col_idx = b_idx; ks.probe_col_idx = p_idx; ks.is_not_distinct_from = is_ndf ? 1u : 0u; ks.cmp_op = cmp_u8; key_specs.push_back(ks);
        if (cmp_u8 == TENZZA_JOIN_CMP_EQ) ++num_equi; else ++num_non_equi;
        if (is_ndf) ndf_mask |= JoinNullSafeBit(k);
        ordinary_equality &= (cmp_u8 == TENZZA_JOIN_CMP_EQ && !is_ndf);
    }
    if (!SupportsJoinKeyLayout(exec_join_kind, key_count, num_equi != 0u, has_inline_residual, ordinary_equality)) {
        throw NotImplementedException("Unsupported comparison join predicate or key descriptor count");
    }
    const uint64_t obs_build_rows = EffectiveObservedRows(build_src), obs_probe_rows = EffectiveObservedRows(probe_src);
    const uint32_t obs_build_bytes = EstimateObservedRowBytes(build_src), obs_probe_bytes = EstimateObservedRowBytes(probe_src);
    const bool has_breaker_child = (node.children.size() >= 2u) &&
        (IsPipelineBreakerJoinChild(node.children[0].get()) || IsPipelineBreakerJoinChild(node.children[1].get()));
    bool use_spec = false; int32_t variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    if (has_forced_join) {
        if ((is_tier1 && IsTier2OnlyJoinVariant(forced_join_hint)) ||
            !JoinVariantSupportsKeys(forced_join_hint, num_equi > 0u, num_non_equi > 0u, key_count)) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
        }
        variant_hint = forced_join_hint; use_spec = !IsCoreJoinVariant(variant_hint);
    } else {
        const bool mark_needs_spec = (exec_join_kind == TENZZA_JOIN_MARK) && (!ordinary_equality || has_inline_residual);
        use_spec = !wide_keys && (needs_wide_registers || num_equi == 0u || num_non_equi > 0u || mark_needs_spec);
        if (is_tier1) {
            if (!use_spec) {
                const uint64_t min_j3 = std::max<uint64_t>(obs_build_rows / 4ULL, 65536ULL);
                const bool want_j3 = ExceedsHardwareL2JoinBuildThreshold(hw, obs_build_rows, num_equi) &&
                    obs_probe_rows >= min_j3 && (!node.phys_plan.cost_selected ||
                     IsJoinStrategyAuthorizedByPolicy(policy, JoinStrategy::HashJoinPartitioned));
                variant_hint = want_j3 ? TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
            } else { variant_hint = (num_equi == 0u) ? TENZZA_JOIN_VARIANT_J5_RANGE_NLJ : TENZZA_JOIN_VARIANT_J6_SKEW_COOP; }
        } else if (!use_spec && num_equi > 0u && !wide_keys) {
            int32_t cand_vh = SelectJoinVariantAtRuntimeBreaker(
                hw, obs_build_rows, obs_build_bytes, obs_probe_rows, obs_probe_bytes, num_equi, has_breaker_child, exec_join_kind);
            if (opts.breaker_decision_opt != nullptr && opts.breaker_decision_opt->aqe_replan_applied &&
                opts.breaker_decision_opt->selected_variant_hint != TENZZA_JOIN_VARIANT_AUTO &&
                exec_join_kind != TENZZA_JOIN_SEMI && exec_join_kind != TENZZA_JOIN_ANTI && exec_join_kind != TENZZA_JOIN_MARK) {
                cand_vh = opts.breaker_decision_opt->selected_variant_hint;
            }
            if (node.phys_plan.cost_selected) {
                const JoinStrategy cs = VariantHintToJoinStrategy(cand_vh, node.phys_plan.join_strategy);
                if (!IsJoinStrategyAuthorizedByPolicy(policy, cs)) cand_vh = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
            }
            variant_hint = cand_vh;
        }
    }
    bool lowered_shared_dict_u32 = false;
    for (size_t k = 0u; k < extra_probe_keys.size() && k < extra_build_keys.size(); ++k) {
        DeviceColumn u32_b, u32_p;
        if (TryBindSharedDictJoinKeyAsU32(state, extra_build_keys[k], extra_probe_keys[k], key_specs[k].cmp_op, u32_b, u32_p)) {
            extra_build_keys[k] = std::move(u32_b); extra_probe_keys[k] = std::move(u32_p); lowered_shared_dict_u32 = true;
        }
    }
    bool has_transient_dict_key = false;
    auto prep_key = [&](DeviceColumn &col, TenzzaColumnView &view_slot) {
        if (col.IsNativeNested()) {
            col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
        } else if (col.IsTransientDict()) {
            if (is_tier1) {
                col = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
            } else {
                if (!col.dict_is_canonical) col = CanonicalizeTransientDictOnGpu(col, state.device_id);
                if (col.IsTransientDict()) has_transient_dict_key = true;
            }
        } else if (JoinNeedsFlatKey(col, state.device_id, use_spec)) { EnsureFlatOnGpu(col, state.device_id); }
        view_slot = col.MakeViewAllowIndexed();
    };
    for (size_t k = 0u; k < extra_probe_keys.size(); ++k) prep_key(extra_probe_keys[k], probe_views[base_probe_cols + k]);
    for (size_t k = 0u; k < extra_build_keys.size(); ++k) prep_key(extra_build_keys[k], build_views[base_build_cols + k]);
    TenzzaTableDesc build_desc{}, probe_desc{};
    build_desc.num_cols = static_cast<uint32_t>(build_views.size()); build_desc.row_count = build_src.row_count;
    build_desc.cols = build_views.empty() ? nullptr : build_views.data();
    probe_desc.num_cols = static_cast<uint32_t>(probe_views.size()); probe_desc.row_count = probe_src.row_count;
    probe_desc.cols = probe_views.empty() ? nullptr : probe_views.data();
    if (is_tier1 || lowered_shared_dict_u32) sip_bloom = nullptr;
    if (sip_bloom && (sip_bloom->device_id != state.device_id ||
         sip_bloom->build_row_count != build_src.row_count || sip_bloom->bloom_fp_pct > 50u ||
         (opts.sip_bloom_on_lhs != swapped) || num_equi == 0u || wide_keys)) { sip_bloom = nullptr; }
    ScopedSipBloomFilter bloom; const bool sip_policy_ok = !is_tier1 && (!node.phys_plan.cost_selected || policy.allow_runtime_sip);
    const bool want_spec_bloom = !is_tier1 && use_spec && num_equi > 0u && !wide_keys &&
        (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM || (variant_hint == TENZZA_JOIN_VARIANT_AUTO &&
          (exec_join_kind == TENZZA_JOIN_SEMI || exec_join_kind == TENZZA_JOIN_ANTI || exec_join_kind == TENZZA_JOIN_MARK)));
    const bool want_opt_sip_bloom = sip_policy_ok && !has_forced_join && num_equi > 0u && !wide_keys &&
        variant_hint != TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST && obs_build_rows > 4096ULL &&
        api.join_bloom_build != nullptr && ShouldEnableRuntimeSipBloom(hw, obs_build_rows, obs_probe_rows) &&
        (exec_join_kind == TENZZA_JOIN_INNER || exec_join_kind == TENZZA_JOIN_SEMI ||
         exec_join_kind == TENZZA_JOIN_ANTI || exec_join_kind == TENZZA_JOIN_LEFT);
    if ((want_spec_bloom || want_opt_sip_bloom) && !sip_bloom) {
        CheckQueryCancelled(state.exec_ctx.client);
        const int32_t brc = api.join_bloom_build(
            &build_desc, &key_specs[0], static_cast<uint32_t>(key_specs.size()), &bloom.handle, state.device_id);
        if (brc == TENZZA_JOIN_OK) {
            bloom.active = true; state.RecordKernelLaunch(1ULL);
        } else if (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM) { ThrowOnJoinStatus(brc); }
    }
    const TenzzaJoinBloomFilterHandle *active_bloom = nullptr;
    if (sip_bloom != nullptr) {
        active_bloom = sip_bloom;
    } else if (bloom.active && (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM || bloom.handle.bloom_fp_pct <= 50u)) {
        active_bloom = &bloom.handle;
    }
    const bool is_mark = (exec_join_kind == TENZZA_JOIN_MARK);
    const bool is_semi_anti = (exec_join_kind == TENZZA_JOIN_SEMI || exec_join_kind == TENZZA_JOIN_ANTI);
    const bool use_probe_fmask = !use_spec && probe_src.has_filter_bitmask;
    if (probe_src.has_filter_bitmask && !use_probe_fmask) {
        throw InternalException("ExecuteJoinOnTables received an unsupported probe filter bitmask");
    }
    const bool has_probe_late_ov = (opts.late_override != nullptr) && (flipped_sides
             ? (opts.late_override->orig_rhs != nullptr && opts.late_override->d_rhs_orig_ids != nullptr)
             : (opts.late_override->orig_lhs != nullptr && opts.late_override->d_lhs_orig_ids != nullptr));
    const bool use_bitmask_out = !use_spec && is_semi_anti && !has_probe_late_ov && !post_filter_residual;
    TenzzaJoinPlanDesc plan{};
    plan.join_kind = static_cast<int32_t>(exec_join_kind); plan.variant_hint = variant_hint;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    if (variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED && obs_build_rows > 0ULL) {
        const uint32_t min_pbits = (hw.l2_cache_bytes > (32ULL << 20)) ? 6u : 4u;
        const uint32_t j3_slot_b = 20u + static_cast<uint32_t>(key_specs.size() > 1u ? (key_specs.size() - 1u) * 8u : 0u);
        plan.partition_bits = SelectAdaptiveL2RadixPartBits(hw, obs_build_rows, j3_slot_b, min_pbits, 8u);
    }
    plan.is_not_distinct_from_mask = ndf_mask; plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.residual_expr_or_null = has_inline_residual ? &residual_prog : nullptr; plan.bloom_pushdown_or_null = active_bloom;
    if (use_probe_fmask) plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
    if (use_bitmask_out) plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT;
    const bool probe_only = is_semi_anti && (!use_spec || (num_equi > 0u && (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM ||
                                            variant_hint == TENZZA_JOIN_VARIANT_AUTO)));
    const uint64_t probe_rows = probe_src.row_count, build_rows = build_src.row_count;
    if (probe_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        build_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw NotImplementedException("Join input exceeds signed row-id capacity");
    }
    const uint64_t eff_probe_rows = EffectiveObservedRows(probe_src); uint64_t cap_pairs = use_bitmask_out ? 0ULL : eff_probe_rows;
    if (!use_bitmask_out && !is_mark && !is_semi_anti && exec_join_kind != TENZZA_JOIN_SINGLE) {
        const uint64_t base_rows = std::max(eff_probe_rows, build_rows);
        const bool is_outer = (exec_join_kind == TENZZA_JOIN_LEFT || exec_join_kind == TENZZA_JOIN_RIGHT || exec_join_kind == TENZZA_JOIN_FULL);
        const uint64_t headroom = (base_rows >= 33554432ULL) ? (is_outer ? (base_rows >> 3u) : (base_rows >> 4u)) : 16777216ULL;
        cap_pairs = std::max<uint64_t>(64ULL, std::min<uint64_t>(2ULL * base_rows, base_rows + headroom));
    }
    DeviceBuffer d_probe_ids, d_build_ids, d_mark_vals, d_mark_valid, d_semi_bitmask;
    if (use_bitmask_out && probe_rows > 0ULL) {
        d_semi_bitmask = use_probe_fmask ? IntersectBitmasksOnGpu(probe_src.filter_bitmask, probe_src.filter_bitmask, probe_rows, state.device_id)
                             : DeviceBuffer(BitmaskWordCount(probe_rows) * sizeof(uint64_t), state.device_id);
    }
    TenzzaJoinResultDesc res{};
    bool all_non_equi_range = (num_non_equi > 0u);
    for (size_t k = 0u; all_non_equi_range && k < key_specs.size(); ++k) {
        const uint8_t op = key_specs[k].cmp_op;
        if (op != TENZZA_JOIN_CMP_EQ && op != TENZZA_JOIN_CMP_LT && op != TENZZA_JOIN_CMP_LE &&
            op != TENZZA_JOIN_CMP_GT && op != TENZZA_JOIN_CMP_GE) { all_non_equi_range = false; }
    }
    auto flatten_transient_dict_keys = [&]() {
        for (size_t k = 0u; k < extra_probe_keys.size(); ++k) {
            if (extra_probe_keys[k].IsTransientDict()) {
                EnsureFlatOnGpu(extra_probe_keys[k], state.device_id); probe_views[base_probe_cols + k] = extra_probe_keys[k].MakeView();
            }
        }
        for (size_t k = 0u; k < extra_build_keys.size(); ++k) {
            if (extra_build_keys[k].IsTransientDict()) {
                EnsureFlatOnGpu(extra_build_keys[k], state.device_id); build_views[base_build_cols + k] = extra_build_keys[k].MakeView();
            }
        }
        has_transient_dict_key = false;
    };
    const bool try_j7_range = !is_tier1 && api.HasJoinRangeSortMerge() && !wide_keys && !is_mark && !use_bitmask_out &&
        !has_inline_residual && !probe_src.has_filter_bitmask && all_non_equi_range &&
        (variant_hint == TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE || (!has_forced_join && num_equi == 0u));
    bool j7_ran = false;
    if (try_j7_range) {
        if (has_transient_dict_key) flatten_transient_dict_keys();
        j7_ran = TryExecuteRangeSortMergeJoinOnGpu(
            state, build_src, probe_src, build_desc, probe_desc, plan, cap_pairs, d_probe_ids, d_build_ids, res);
    }
    for (int attempt = 0; !j7_ran && attempt < 8; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client); std::memset(&res, 0, sizeof(res)); res.capacity_pairs = cap_pairs;
        if (is_mark) {
            if (probe_rows > 0ULL) {
                d_mark_vals.Allocate(probe_rows, state.device_id);
                d_mark_valid.Allocate(BitmaskWordCount(probe_rows) * sizeof(uint64_t), state.device_id);
                res.d_mark_values_out = d_mark_vals.As<uint8_t>(); res.d_mark_valid_bits_out = d_mark_valid.As<uint64_t>();
                if (use_probe_fmask) {
                    res.d_probe_row_ids_out = reinterpret_cast<int32_t *>(const_cast<uint64_t *>(probe_src.filter_bitmask.As<uint64_t>()));
                }
            }
        } else if (use_bitmask_out) {
            if (probe_rows > 0ULL) res.d_mark_valid_bits_out = d_semi_bitmask.As<uint64_t>();
        } else {
            if (use_probe_fmask && probe_rows > 0ULL) res.d_mark_valid_bits_out = const_cast<uint64_t *>(probe_src.filter_bitmask.As<uint64_t>());
            if (cap_pairs > 0ULL) {
                d_probe_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id); res.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
                if (!probe_only) {
                    d_build_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id); res.d_build_row_ids_out = d_build_ids.As<int32_t>();
                }
            }
        }
        const int32_t rc = use_spec ? api.join_spec_eval(&build_desc, &probe_desc, &plan, &res, state.device_id)
                     : api.join_core_eval(&build_desc, &probe_desc, &plan, &res, state.device_id);
        if (rc == TENZZA_JOIN_ERR_UNSUPPORTED && has_transient_dict_key) { flatten_transient_dict_keys(); continue; }
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            const uint64_t next_cap = res.out_match_count;
            if (next_cap > std::numeric_limits<uint64_t>::max() / sizeof(int32_t) || next_cap <= cap_pairs || attempt == 7) ThrowOnJoinStatus(rc);
            cap_pairs = next_cap;
            continue;
        }
        if (rc != TENZZA_JOIN_OK) ThrowOnJoinStatus(rc);
        break;
    }
    RecordExecutedJoinVariant(state, res.executed_variant); state.RecordKernelLaunch(1ULL); const uint64_t out_n = res.out_match_count;
    if (post_filter_non_inner) {
        return FinishPostFilterNonInnerJoinOnGpu(state, node, join_kind, flipped_sides, lhs_table, rhs_table, extra_probe_keys,
            extra_build_keys, key_specs, opts.late_override, opts.late_mat_opt, d_probe_ids, d_build_ids, out_n);
    }
    if (is_mark) {
        DeviceTable out; out.row_count = lhs_table.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs_table, node.left_projection_map, state.device_id, out); ShareFilterBitmaskMeta(lhs_table, out);
        DeviceColumn mark_col; mark_col.logical_type = LogicalType::BOOLEAN; mark_col.dtype = TENZZA_DTYPE_BOOL;
        mark_col.row_count = lhs_table.row_count; mark_col.has_nulls = (lhs_table.row_count > 0ULL);
        mark_col.device_id = state.device_id; mark_col.data = std::move(d_mark_vals);
        mark_col.valid_bits = std::move(d_mark_valid); out.columns.push_back(std::move(mark_col));
        return out;
    }
    if (is_semi_anti) {
        if (use_bitmask_out) {
            if (out_n == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            DeviceTable out; out.row_count = probe_src.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings;
            AppendProjectedClonedCols(probe_src, flipped_sides ? node.right_projection_map : node.left_projection_map, state.device_id, out);
            if (out_n < probe_src.row_count) {
                out.has_filter_bitmask = true; out.filter_bitmask = std::move(d_semi_bitmask);
                out.has_filter_surviving_count = true; out.filter_surviving_count = out_n;
            }
            return out;
        }
        DeviceTable out; out.row_count = out_n; out.device_id = state.device_id; out.bindings = node.output_bindings;
        const DeviceTable &base_side = flipped_sides ? rhs_table : lhs_table;
        const vector<idx_t> &pmap = flipped_sides ? node.right_projection_map : node.left_projection_map;
        const DeviceTable *ov_tbl = (opts.late_override != nullptr)
                ? (flipped_sides ? opts.late_override->orig_rhs : opts.late_override->orig_lhs) : nullptr;
        const DeviceBuffer *ov_ids = (opts.late_override != nullptr)
                ? (flipped_sides ? opts.late_override->d_rhs_orig_ids : opts.late_override->d_lhs_orig_ids) : nullptr;
        const uint64_t ov_rows = (opts.late_override != nullptr)
                ? (flipped_sides ? opts.late_override->rhs_compacted_rows : opts.late_override->lhs_compacted_rows) : 0ULL;
        if (ov_tbl != nullptr && ov_ids != nullptr) {
            DeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(state, *ov_ids, ov_rows, d_probe_ids.As<int32_t>(), out_n, false);
            AppendProjectedGatheredCols(*ov_tbl, pmap, d_mapped.As<int32_t>(), out_n, false, state.device_id, out);
        } else { AppendProjectedGatheredCols(base_side, pmap, d_probe_ids.As<int32_t>(), out_n, false, state.device_id, out); }
        return out;
    }
    const int32_t *d_lhs_ids = swapped ? d_build_ids.As<int32_t>() : d_probe_ids.As<int32_t>();
    const int32_t *d_rhs_ids = swapped ? d_probe_ids.As<int32_t>() : d_build_ids.As<int32_t>();
    const bool lhs_nullable = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    const bool rhs_nullable = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL || join_kind == TENZZA_JOIN_SINGLE);
    const DeviceTable *eff_lhs_tbl = &lhs_table; const DeviceTable *eff_rhs_tbl = &rhs_table; DeviceBuffer d_mapped_lhs_buf, d_mapped_rhs_buf;
    const int32_t *eff_lhs_ids = d_lhs_ids; const int32_t *eff_rhs_ids = d_rhs_ids;
    if (opts.late_override != nullptr && opts.late_override->orig_lhs != nullptr && opts.late_override->d_lhs_orig_ids != nullptr) {
        eff_lhs_tbl = opts.late_override->orig_lhs;
        if (!(opts.late_override->lhs_compacted_rows == 0ULL && lhs_nullable)) {
            d_mapped_lhs_buf = MapCompactedJoinRowIdsOnGpu(
                state, *opts.late_override->d_lhs_orig_ids, opts.late_override->lhs_compacted_rows, d_lhs_ids, out_n, lhs_nullable);
            eff_lhs_ids = d_mapped_lhs_buf.As<int32_t>();
        }
    }
    if (opts.late_override != nullptr && opts.late_override->orig_rhs != nullptr && opts.late_override->d_rhs_orig_ids != nullptr) {
        eff_rhs_tbl = opts.late_override->orig_rhs;
        if (!(opts.late_override->rhs_compacted_rows == 0ULL && rhs_nullable)) {
            d_mapped_rhs_buf = MapCompactedJoinRowIdsOnGpu(
                state, *opts.late_override->d_rhs_orig_ids, opts.late_override->rhs_compacted_rows, d_rhs_ids, out_n, rhs_nullable);
            eff_rhs_ids = d_mapped_rhs_buf.As<int32_t>();
        }
    }
    if (post_filter_residual && out_n > 0ULL) {
        CheckQueryCancelled(state.exec_ctx.client); std::unordered_set<uint64_t> pred_used;
        const bool have_pred_binds = CollectJoinColRefBindings(*node.join_predicate, pred_used); DeviceTable combined_pred;
        combined_pred.row_count = out_n; combined_pred.device_id = state.device_id;
        auto gather_pred_cols = [&](const DeviceTable &src, const int32_t *ids) {
            for (size_t c = 0u; c < src.columns.size(); ++c) {
                if (!have_pred_binds || (c < src.bindings.size() && pred_used.count(PackBindingKey(src.bindings[c])))) {
                    combined_pred.bindings.push_back(src.bindings[c]);
                    combined_pred.columns.push_back(GatherColumn(src.columns[c], ids, out_n, false, state.device_id));
                }
            }
        };
        gather_pred_cols(*eff_lhs_tbl, eff_lhs_ids); gather_pred_cols(*eff_rhs_tbl, eff_rhs_ids);
        DeviceColumn pred = EvaluateExprOnGpu(state, combined_pred, *node.join_predicate, ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
        DeviceBuffer d_sel_ids(out_n * sizeof(uint32_t), state.device_id); uint64_t final_n = 0ULL;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.valid_bits.As<uint64_t>(),
                                            out_n, d_sel_ids.As<uint32_t>(), &final_n, state.device_id),
                        "GpuJoinProbeOp:post_filter_select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (final_n == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        DeviceBuffer d_fl = GatherI32BufferOnGpu(state, eff_lhs_ids, out_n, d_sel_ids.As<int32_t>(), final_n);
        DeviceBuffer d_fr = GatherI32BufferOnGpu(state, eff_rhs_ids, out_n, d_sel_ids.As<int32_t>(), final_n);
        return AssembleJoinOutputWithLateMat(state, node, opts.late_mat_opt, *eff_lhs_tbl, *eff_rhs_tbl,
                                             d_fl, d_fl.As<int32_t>(), d_fr, d_fr.As<int32_t>(), final_n, false, false);
    }
    const DeviceBuffer &lhs_own = (!d_mapped_lhs_buf.Empty()) ? d_mapped_lhs_buf : (swapped ? d_build_ids : d_probe_ids);
    const DeviceBuffer &rhs_own = (!d_mapped_rhs_buf.Empty()) ? d_mapped_rhs_buf : (swapped ? d_probe_ids : d_build_ids);
    return AssembleJoinOutputWithLateMat(state, node, opts.late_mat_opt, *eff_lhs_tbl, *eff_rhs_tbl,
                                         lhs_own, eff_lhs_ids, rhs_own, eff_rhs_ids, out_n, lhs_nullable, rhs_nullable);
}
DeviceTable GpuJoinProbeOp::ExecuteJoinNode(ExecRuntimeState &state, const ExecNode &node, const JoinExecOptions *opts_opt) {
    ScopedJoinActivePlanGuard plan_guard(state, &node.phys_plan);
    const JoinExecOptions base_opts = (opts_opt != nullptr) ? *opts_opt : JoinExecOptions();
    if (node.original_type == LogicalOperatorType::LOGICAL_POSITIONAL_JOIN) { ScopedJoinActivePlanGuard rp(state, nullptr); return ExecutePositionalJoinNode(state, node); }
    if (node.kind == ExecNodeKind::ASOF_JOIN) { ScopedJoinActivePlanGuard rp(state, nullptr); return ExecuteAsofJoinNode(state, node); }
    if (node.kind == ExecNodeKind::DELIM_JOIN) return ExecuteDelimJoinNode(state, node, &base_opts);
    if (node.has_scalar_subquery_rhs) {
        DeviceTable sq_out;
        if (TryExecuteScalarSubqueryJoinRhs(state, node, sq_out)) return sq_out;
    }
    {
        DeviceTable rid_out;
        if (TryExecuteRowIdPointLookupJoin(state, node, &base_opts, rid_out)) return rid_out;
    }
    {
        DeviceTable sip_out;
        if (TryExecuteSipHashJoinWithOpts(state, node, &base_opts, sip_out)) return sip_out;
    }
    DeviceTable lhs, rhs;
    if (!TryExecuteIdenticalScanFilterPair(state, *node.children[0], *node.children[1], lhs, rhs)) {
        lhs = ExecuteJoinChildNode(state, *node.children[0]); rhs = ExecuteJoinChildNode(state, *node.children[1]);
        EnsureHostTableUploadedToGpu(state, lhs); EnsureHostTableUploadedToGpu(state, rhs);
    }
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    const bool allow_swap = (node.join_type == JoinType::INNER) && (!node.phys_plan.cost_selected || node.phys_plan.aqe_fallback.allow_side_swap);
    size_t probe_side = 0u;
    if (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI) {
        probe_side = 1u;
    } else if (allow_swap && ShouldSwapInnerSidesAtRuntime(hw, lhs, rhs, node.join_type, RuntimeJoinSideForce::AUTO,
                                             static_cast<uint32_t>(node.join_conditions.size()))) { probe_side = 1u; }
    const size_t build_side = 1u - probe_side;
    // Route build side through GpuHashBuildSink::FinalizeBuildTable() so EVERY live join fires
    // the AQE breaker barrier & RuntimeStatsCache feedback hook with zero extra data copies!
    DeviceTable &probe_cand = (probe_side == 0u) ? lhs : rhs; DeviceTable &build_cand = (build_side == 0u) ? lhs : rhs;
    GpuHashBuildSink build_sink(state, node, node.phys_plan, static_cast<DeviceId>(state.device_id),
                                state.active_stream, base_opts.aqe_driver_opt, base_opts.stats_sink_opt, 0ULL);
    build_sink.SetProbeContext(EffectiveObservedRows(probe_cand), EstimateObservedRowBytes(probe_cand), true);
    build_sink.ConsumeTable(static_cast<DeviceId>(state.device_id), state.active_stream, base_opts.stream_slot, std::move(build_cand));
    build_cand = build_sink.FinalizeBuildTable(static_cast<DeviceId>(state.device_id), state.active_stream, nullptr, base_opts.stream_ctx_opt);
    const uint64_t obs_build_rows = build_sink.Decision().actual_build_rows;
    if (base_opts.observed_build_rows_out != nullptr) *base_opts.observed_build_rows_out = obs_build_rows;
    const bool sparse_masked_probe = probe_cand.has_filter_bitmask && ((probe_cand.has_filter_surviving_count &&
          probe_cand.filter_surviving_count * 4ULL < probe_cand.row_count) || ExceedsHardwareL2JoinBuildThreshold(hw, obs_build_rows,
                                             static_cast<uint32_t>(node.join_conditions.size())));
    const bool direct_probe_mask = CanDirectCoreProbeFilterMask(node, probe_side, state.forced_variant) && !sparse_masked_probe;
    DeviceTable thin_lhs, thin_rhs; DeviceBuffer d_lhs_orig_ids, d_rhs_orig_ids; uint64_t lhs_surv = 0ULL, rhs_surv = 0ULL;
    bool use_thin_lhs = false, use_thin_rhs = false, have_ov = false; LateProbePayloadOverride ov;
    const bool lhs_emits = (node.join_type != JoinType::RIGHT_SEMI && node.join_type != JoinType::RIGHT_ANTI);
    const bool rhs_emits = (node.join_type != JoinType::SEMI && node.join_type != JoinType::ANTI && node.join_type != JoinType::MARK);
    if (lhs.has_filter_bitmask && !(probe_side == 0u && direct_probe_mask)) {
        if (node.join_type != JoinType::MARK && TryLateCompactMaskedJoinSide(state, node, 0u, lhs, thin_lhs, d_lhs_orig_ids, lhs_surv)) {
            use_thin_lhs = true;
            if (lhs_emits) { ov.orig_lhs = &lhs; ov.d_lhs_orig_ids = &d_lhs_orig_ids; ov.lhs_compacted_rows = lhs_surv; have_ov = true; }
        } else { EnsureCompactedOnGpu(lhs, state.device_id); }
    }
    if (rhs.has_filter_bitmask && !(probe_side == 1u && direct_probe_mask)) {
        if (TryLateCompactMaskedJoinSide(state, node, 1u, rhs, thin_rhs, d_rhs_orig_ids, rhs_surv)) {
            use_thin_rhs = true;
            if (rhs_emits) { ov.orig_rhs = &rhs; ov.d_rhs_orig_ids = &d_rhs_orig_ids; ov.rhs_compacted_rows = rhs_surv; have_ov = true; }
        } else { EnsureCompactedOnGpu(rhs, state.device_id); }
    }
    JoinExecOptions exec_opts = base_opts;
    exec_opts.late_override = have_ov ? &ov : nullptr; exec_opts.breaker_decision_opt = &build_sink.Decision();
    return ExecuteJoinOnTables(state, node, use_thin_lhs ? thin_lhs : lhs, use_thin_rhs ? thin_rhs : rhs, exec_opts);
}
DeviceTable GpuJoinProbeOp::ExecuteDelimJoinNode(ExecRuntimeState &state, const ExecNode &node, const JoinExecOptions *opts_opt) {
    ScopedJoinActivePlanGuard plan_guard(state, &node.phys_plan);
    const JoinExecOptions base_opts = (opts_opt != nullptr) ? *opts_opt : JoinExecOptions();
    {
        DeviceTable flat_out;
        if (TryFlattenCorrelatedSemiAntiDelimJoinWithOpts(state, node, &base_opts, flat_out)) return flat_out;
    }
    const size_t producer_idx = node.delim_flipped ? 1u : 0u, consumer_idx = node.delim_flipped ? 0u : 1u;
    DeviceTable producer_table = ExecuteJoinChildNode(state, *node.children[producer_idx]); EnsureHostTableUploadedToGpu(state, producer_table);
    bool delim_exprs_direct = true;
    for (size_t i = 0u; i < node.duplicate_eliminated_columns.size(); ++i) {
        if (!node.duplicate_eliminated_columns[i]) { delim_exprs_direct = false; break; }
        const ExpressionClass cls = node.duplicate_eliminated_columns[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF && cls != ExpressionClass::BOUND_CONSTANT) {
            delim_exprs_direct = false;
            break;
        }
    }
    if (producer_table.has_filter_bitmask && !(delim_exprs_direct && CanDirectCoreProbeFilterMask(node, producer_idx, state.forced_variant))) {
        EnsureCompactedOnGpu(producer_table, state.device_id);
    }
    // Deduplicate delim columns via DelimDistinctSink and publish into ref-counted PipelineBufferRegistry.
    std::unique_ptr<PipelineStreamContext> local_stream_ctx;
    PipelineStreamContext *eff_stream_ctx = base_opts.stream_ctx_opt;
    if (eff_stream_ctx == nullptr) {
        local_stream_ctx.reset(new PipelineStreamContext(static_cast<DeviceId>(state.device_id), 1u, state.cancel_token_handle));
        eff_stream_ctx = local_stream_ctx.get();
    }
    PipelineBufferRegistry local_registry; DeviceTable consumer_table;
    ScopedJoinStreamSyncFirstGuard delim_sync_guard(*eff_stream_ctx);
    PipelineBufferRegistry &active_reg = (base_opts.registry_opt != nullptr) ? *base_opts.registry_opt : local_registry;
    const uint32_t delim_buf_id = kDefaultDelimBufferId + static_cast<uint32_t>(state.delim_stack.size());
    const uint32_t n_consumers = std::max<uint32_t>(1u, DelimDistinctSink::CountDelimGetConsumers(*node.children[consumer_idx]));
    DelimDistinctSink delim_sink(state, node, static_cast<DeviceId>(state.device_id), state.active_stream, eff_stream_ctx);
    delim_sink.SetPublishConfig(delim_buf_id, n_consumers);
    delim_sink.ConsumeProducerTable(static_cast<DeviceId>(state.device_id), state.active_stream, base_opts.stream_slot, producer_table);
    delim_sink.Finalize(static_cast<DeviceId>(state.device_id), state.active_stream, active_reg);
    if (base_opts.observed_build_rows_out != nullptr) *base_opts.observed_build_rows_out = delim_sink.DistinctRowCount();
    {
        const PipelineBufferRegistry::Entry *entry = active_reg.AcquireReadOnly(delim_buf_id);
        if (entry == nullptr) throw InternalException("DelimDistinctSink failed to publish deduplicated delim buffer");
        struct DelimRelGuard {
            PipelineBufferRegistry &reg; PipelineStreamContext *ctx; uint32_t bid, slot, max_iters;
            ~DelimRelGuard() noexcept {
                if (!ctx) return;
                try {
                    for (uint32_t i = 0u; i < max_iters && reg.HasBuffer(bid); ++i) {
                        if (reg.ReleaseConsumer(bid, *ctx, slot)) break;
                    }
                } catch (...) { ctx->SyncAllNoThrow(); }
            }
        } rel_guard{active_reg, eff_stream_ctx, delim_buf_id, base_opts.stream_slot, n_consumers + 1u};
        ScopedDelimStackEntryGuard stack_guard(state.delim_stack, &entry->table);
        consumer_table = ExecuteJoinChildNode(state, *node.children[consumer_idx]);
    }
    EnsureHostTableUploadedToGpu(state, consumer_table); EnsureCompactedOnGpu(consumer_table, state.device_id);
    if (consumer_table.row_count == 0ULL && state.forced_variant.empty()) {
        const bool empty_out = (node.join_type == JoinType::INNER) || (node.join_type == JoinType::SEMI && !node.delim_flipped) ||
            (node.join_type == JoinType::RIGHT_SEMI && node.delim_flipped);
        if (empty_out) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        const bool pass_prod_anti = (node.join_type == JoinType::ANTI && !node.delim_flipped) ||
            (node.join_type == JoinType::RIGHT_ANTI && node.delim_flipped);
        if (pass_prod_anti) {
            DeviceTable res; res.row_count = producer_table.row_count; res.device_id = state.device_id; res.bindings = node.output_bindings;
            AppendProjectedClonedCols(producer_table,
                node.delim_flipped ? node.right_projection_map : node.left_projection_map, state.device_id, res);
            ShareFilterBitmaskMeta(producer_table, res);
            return res;
        }
    }
    ScopedSipBloomFilter delim_bloom; const TenzzaJoinBloomFilterHandle *pass_bloom = nullptr;
    const bool is_tier1 = IsJoinTier1Base(state, &node.phys_plan);
    const bool consumer_is_build = (!node.delim_flipped && (node.join_type == JoinType::INNER || node.join_type == JoinType::SEMI ||
          node.join_type == JoinType::ANTI || node.join_type == JoinType::LEFT || node.join_type == JoinType::RIGHT)) || (node.delim_flipped &&
         (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI));
    if (!is_tier1 && state.forced_variant.empty() && consumer_is_build &&
        consumer_table.row_count > 4096ULL && producer_table.row_count >= consumer_table.row_count &&
        TryBuildEquiSipBloomOnTable(state, node, consumer_table, static_cast<int>(consumer_idx),
                                    delim_bloom, state.device_id) && delim_bloom.handle.bloom_fp_pct <= 50u) { pass_bloom = &delim_bloom.handle; }
    JoinExecOptions exec_opts = base_opts; exec_opts.sip_bloom = pass_bloom; exec_opts.sip_bloom_on_lhs = node.delim_flipped;
    if (node.delim_flipped) return ExecuteJoinOnTables(state, node, consumer_table, producer_table, exec_opts);
    return ExecuteJoinOnTables(state, node, producer_table, consumer_table, exec_opts);
}

// ============================================================================
// Pipeline Stage Entrypoint for GpuPipelineExecutor
// ============================================================================

namespace join_sink_detail {
bool TryLateCompactMaskedJoinSide(ExecRuntimeState &state, const ExecNode &node, size_t side_idx, DeviceTable &orig_tbl,
                                  DeviceTable &thin_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out) {
    if (!orig_tbl.has_filter_bitmask || orig_tbl.columns.size() < 2u || node.join_conditions.empty()) return false;
    std::unordered_set<uint64_t> ref_binds;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const Expression *ex = (side_idx == 0u) ? node.join_conditions[k].left.get() : node.join_conditions[k].right.get();
        if (!ex || !CollectJoinColRefBindings(*ex, ref_binds)) return false;
    }
    if (node.join_predicate != nullptr && !CollectJoinColRefBindings(*node.join_predicate, ref_binds)) return false;
    if (ref_binds.empty()) return false;
    std::vector<size_t> ref_cols;
    for (size_t c = 0u; c < orig_tbl.bindings.size() && c < orig_tbl.columns.size(); ++c) {
        if (ref_binds.find(PackBindingKey(orig_tbl.bindings[c])) != ref_binds.end()) ref_cols.push_back(c);
    }
    if (ref_cols.empty() || ref_cols.size() >= orig_tbl.columns.size()) return false;
    surviving_out = 0ULL;
    if (orig_tbl.has_filter_surviving_count && orig_tbl.filter_surviving_count == 0ULL) {
        d_surv_ids_out.Reset();
    } else if (orig_tbl.has_filter_surviving_count && !orig_tbl.filter_surviving_row_ids.Empty()) {
        surviving_out = orig_tbl.filter_surviving_count; d_surv_ids_out = orig_tbl.filter_surviving_row_ids.Share();
    } else {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        const uint64_t alloc_n = orig_tbl.has_filter_surviving_count ? std::max<uint64_t>(1ULL, orig_tbl.filter_surviving_count)
                                     : orig_tbl.row_count;
        d_surv_ids_out.Allocate(alloc_n * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(papi.select_nonzero(nullptr, orig_tbl.filter_bitmask.As<uint64_t>(),
                                            orig_tbl.row_count, d_surv_ids_out.As<uint32_t>(), &surviving_out, state.device_id),
                        "GpuJoinProbeOp:late_compact_select_nonzero");
        state.RecordKernelLaunch(1ULL);
    }
    if (surviving_out == orig_tbl.row_count) {
        orig_tbl.has_filter_bitmask = false; orig_tbl.filter_bitmask.Reset(); orig_tbl.has_filter_surviving_count = false;
        return false;
    }
    thin_out.row_count = surviving_out; thin_out.device_id = state.device_id;
    thin_out.bindings.reserve(ref_cols.size()); thin_out.columns.reserve(ref_cols.size());
    for (size_t i = 0u; i < ref_cols.size(); ++i) {
        const size_t c = ref_cols[i]; thin_out.bindings.push_back(orig_tbl.bindings[c]);
        if (surviving_out == 0ULL) {
            thin_out.columns.push_back(AllocateDeviceColumn(
                orig_tbl.columns[c].logical_type, orig_tbl.columns[c].dtype, 0ULL, 0ULL, true, state.device_id));
        } else {
            thin_out.columns.push_back(GatherColumn(orig_tbl.columns[c], d_surv_ids_out.As<int32_t>(), surviving_out, false, state.device_id));
        }
    }
    return true;
}
void RecordJoinBreakerStatsDirect(const ExecNode &join_node, const DeviceTable &build_table, IRuntimeStatsSink *stats_sink_opt) {
    if (stats_sink_opt == nullptr) return;
    uint64_t th = 0ULL, ce = 0ULL, fp = 0ULL;
    ResolveJoinStatsKey(join_node, th, ce, fp);
    if (th == 0ULL && fp == 0ULL) return;
    ObservedBreakerStats s; s.actual_rows = EffectiveObservedRows(build_table);
    s.actual_ndv = (join_node.est_stats.populated && join_node.est_stats.est_ndv > 0ULL)
                       ? std::min<uint64_t>(s.actual_rows, join_node.est_stats.est_ndv) : s.actual_rows;
    s.actual_vram_bytes = EstimateTableApproxBytes(build_table); s.observation_count = 1ULL;
    stats_sink_opt->RecordObservedBreakerStats(BreakerStatsKey(th, ce, fp), s);
}
bool TryExecuteJoinStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                   PipelineStreamContext &stream_ctx, PipelineBufferRegistry &registry,
                                   AqeRuntimeDriver *aqe_driver_opt, DeviceTable &out_table,
                                   uint64_t &observed_build_rows_out, uint64_t &observed_out_rows_out) {
    observed_build_rows_out = 0ULL; observed_out_rows_out = 0ULL; std::vector<const ExecNode *> outer_projs; const ExecNode *target = nullptr;
    bool is_zeromat_agg = false;
    if (!UnwindOuterProjsToJoinOrZeroMatAgg(root_node, outer_projs, target, is_zeromat_agg) || target == nullptr) return false;
    // Declare GPU stage_out strictly BEFORE sync_guard so StreamRing sync runs before GPU frees.
    DeviceTable stage_out; ScopedJoinStreamSyncFirstGuard sync_guard(stream_ctx);
    {
        ScopedJoinActivePlanGuard plan_guard(state, &target->phys_plan);
        if (is_zeromat_agg) {
            if (IsJoinTier1Base(state, &target->phys_plan) || !TryExecuteStarJoinAggFusion(state, *target, stage_out)) return false;
        } else {
            JoinExecOptions opts; opts.aqe_driver_opt = aqe_driver_opt; opts.stream_ctx_opt = &stream_ctx; opts.registry_opt = &registry;
            opts.stream_slot = 0u; opts.observed_build_rows_out = &observed_build_rows_out;
            stage_out = GpuJoinProbeOp::ExecuteJoinNode(state, *target, &opts);
        }
    }
    for (size_t p = outer_projs.size(); p > 0u; --p) {
        ScopedJoinActivePlanGuard proj_guard(state, &outer_projs[p - 1u]->phys_plan);
        stage_out = ExecuteProjectionNodeWithInput(state, *outer_projs[p - 1u], std::move(stage_out));
    }
    observed_out_rows_out = EffectiveObservedRows(stage_out); out_table = std::move(stage_out);
    return true;
}
} // namespace join_sink_detail
} // namespace tenzza
} // namespace duckdb
