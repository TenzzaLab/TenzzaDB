// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Observation identity, scalar dictionary, and composite distinct changes: MITNAR-1.0, TenzzaLab 2026.
// 3-Facet Push-Based GPU Aggregate Sink (`GpuAggSink` / `GpuAggSinkOperator`) with Single
// `switch (agg_dispatch)`, `IAqeAdaptable`, zero `Try*` waterfalls, and zero static estimates (ZT-05).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO mutable statics;
// ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "executor/operators/agg_sink.hpp"

#include "abi/engine_loader.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/composite_keys.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_e5_sip_helper.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/ops_join_residual_rewrite.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/gpu_cost_model.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

bool IsInsideChunkedVarcharAgg();
bool ShouldProactivelyChunkAggInput(const ExecNode &agg_node, const DeviceTable &input, bool is_tier1 = true);
bool IsDirectCompressedUngroupedDistinctFastPath(const ExecNode &agg_node, const DeviceTable &input, bool is_tier1);

using namespace ops_detail;

namespace {

static const size_t kRollingMergeBatchCount = 8u;
static const uint64_t kOverflowRetryMinMorselRows = 65536ULL;

struct SingleShotKeyHints {
    std::vector<DeviceColumn> pre_eval_keys;
    std::vector<uint8_t> has_pre_eval_key;
    std::vector<int32_t> dict_lifted_input_slot_for_key;
    std::vector<LiftedDictKeyRestore> dict_lifted_restore_for_key;
    const CompositeCountDistinctPlan *single_pass_composite_plan;
    bool from_precomputed_input;
    SingleShotKeyHints() : single_pass_composite_plan(nullptr), from_precomputed_input(false) {}
};

bool IsPipelineBreakerAggChild(const ExecNode *cur) {
    for (int hop = 0; hop < 4 && cur &&
                      (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER) &&
                      cur->children.size() == 1u && cur->children[0];
         ++hop) {
        cur = cur->children[0].get();
    }
    return cur && cur->kind != ExecNodeKind::SEQ_SCAN &&
           cur->kind != ExecNodeKind::DIRECT_STORAGE_SCAN &&
           cur->kind != ExecNodeKind::CHUNK_GET && cur->kind != ExecNodeKind::DUMMY_SCAN &&
           cur->kind != ExecNodeKind::EXPRESSION_GET && cur->kind != ExecNodeKind::EMPTY_RESULT;
}

bool IsDisjunctiveCountStarCandidate(const ExecNode &agg_node) {
    if (!agg_node.groups.empty() || agg_node.expressions.size() != 1u ||
        agg_node.children.empty() || !agg_node.children[0]) return false;
    const ExecNode *c = agg_node.children[0].get();
    for (size_t hop = 0u; hop < 8u && c && c->kind == ExecNodeKind::PROJECTION &&
                          c->children.size() == 1u && c->children[0]; ++hop) {
        c = c->children[0].get();
    }
    return c && (c->kind == ExecNodeKind::ANY_JOIN || c->kind == ExecNodeKind::COMPARISON_JOIN) &&
           c->join_type == JoinType::INNER && c->join_conditions.empty() && c->join_predicate != nullptr;
}

bool ExecuteChunkedVarcharAggWithLimitOpts(ExecRuntimeState &state, const ExecNode &agg_node,
                                           const PhysicalNodePlan &phys_plan,
                                           const std::vector<const ExecNode *> &proj_chain,
                                           const DeviceTable &base_table,
                                           const GroupedAggExecOptions *override_opts,
                                           DeviceTable &out_table) {
    if (IsInsideChunkedVarcharAgg()) return false;
    const bool hlim = override_opts && override_opts->has_limit && !agg_sink_detail::IsAggTier1Base(state, &phys_plan);
    if (hlim && override_opts->min_group_count > 1ULL) {
        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: chunked_varchar_agg: defer TopN-over-Agg fusion");
    }
    DeviceTable co;
    if (!ExecuteChunkedVarcharAggregateOnBase(state, agg_node, proj_chain, base_table, co)) return false;
    out_table = hlim ? ApplyDeferredDictTopKOnGpu(state, std::move(co), agg_node, *override_opts,
                                                  agg_node.groups.size(), agg_node.expressions.size())
                     : std::move(co);
    return true;
}

bool ProjectBaseOrChunkedVarcharAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                    const PhysicalNodePlan &phys_plan,
                                    const std::vector<const ExecNode *> &peeled_projs,
                                    DeviceTable &base_tbl,
                                    const GroupedAggExecOptions *override_opts,
                                    bool has_limit_opt, bool chunk_elig,
                                    CapturedAggWorkTable *captured_work_out,
                                    DeviceTable &direct_out, DeviceTable &projected_out,
                                    bool &returned_direct_out) {
    returned_direct_out = false;
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state, &phys_plan);
    if (chunk_elig && (!has_limit_opt || state.forced_variant.empty()) &&
        agg_sink_detail::ComputeEffectiveRowCount(state, base_tbl) >
            plan::MemoryBoundedPolicy::ComputeVarcharAggChunkThresholdRows(
                QueryLiveArbitratorHeadroomBytes(state.device_id), !is_tier1) &&
        ExecuteChunkedVarcharAggWithLimitOpts(state, agg_node, phys_plan, peeled_projs, base_tbl,
                                              override_opts, direct_out)) {
        if (captured_work_out) captured_work_out->valid = false;
        returned_direct_out = true;
        return true;
    }
    try {
        DeviceTable stage = agg_sink_detail::ApplyProjChain(
            state, peeled_projs, chunk_elig ? ShareTable(base_tbl) : std::move(base_tbl));
        EnsureHostTableUploadedToGpu(state, stage);
        projected_out = std::move(stage);
        return true;
    } catch (const FlatVarcharOverflowException &) {
        if (chunk_elig &&
            ExecuteChunkedVarcharAggWithLimitOpts(state, agg_node, phys_plan, peeled_projs, base_tbl,
                                                  override_opts, direct_out)) {
            if (captured_work_out) captured_work_out->valid = false;
            returned_direct_out = true;
            return true;
        }
        throw;
    }
}

uint64_t MeasuredAqeGroupCount(const ExecNode &n, const PhysicalNodePlan &p) {
    if (!n.est_stats.populated || !n.est_stats.from_runtime_aqe) return 0ULL;
    return (n.est_stats.exact_row_upper_bound > 0ULL) ? n.est_stats.exact_row_upper_bound : p.estimated_rows;
}
uint64_t MeasureAggSlotBytes(const ExecNode &agg_node, bool any_varchar_key) {
    uint64_t kb = 0ULL;
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k]) continue;
        TenzzaDType dt = TENZZA_DTYPE_I64;
        const bool ok = TryMapLogicalTypeToBridgeDType(agg_node.groups[k]->return_type, dt);
        kb += (!ok || dt == TENZZA_DTYPE_VARCHAR) ? 64ULL : std::max<uint64_t>(4ULL, DTypeElementBytes(dt));
    }
    const uint64_t ab = agg_sink_detail::SaturatingMulU64(std::max<uint64_t>(1ULL, agg_node.expressions.size()), 16ULL);
    return std::max<uint64_t>(any_varchar_key ? 96ULL : 24ULL, agg_sink_detail::SaturatingAddU64(kb, ab));
}
void EmitAggAqeTrigger(GpuProfileCollector *prof, uint32_t stage_id, const char *from_l, const char *to_l, uint64_t rows, const char *detail) {
    if (prof == nullptr) return;
    AqeTriggerRecord r; r.stage_id = stage_id; r.trigger_kind = "agg_strategy_switch"; r.from_strategy = from_l;
    r.to_strategy = to_l; r.estimated_rows = rows; r.actual_rows = rows; r.reason = std::string("[OWNER:AQE_RUNTIME] ") + detail;
    prof->RecordAqeTrigger(r);
}
unique_ptr<Expression> CloneMutatedAggExpr(const BoundAggregateExpression &orig, const char *fn, const LogicalType &rt, unique_ptr<Expression> ch, bool clear_filter = true) {
    unique_ptr<Expression> cp = orig.Copy(); auto &ba = cp->Cast<BoundAggregateExpression>();
    ba.function.name = fn; ba.return_type = rt; if (clear_filter) ba.filter.reset(); ba.children.clear();
    if (ch) ba.children.push_back(std::move(ch));
    return cp;
}
GpuVramBudgetExceeded MakeVramBudgetExceededForAgg(DeviceId dev, const std::string &msg) {
    uint64_t budget = 0ULL, live = 0ULL;
    if (IsPrimitivesEngineLoadedNow() && GetPrimitivesApi().mem_arbitrator_stats) {
        TenzzaMemoryArbitratorStats st; std::memset(&st, 0, sizeof(st));
        if (GetPrimitivesApi().mem_arbitrator_stats(static_cast<int32_t>(dev), &st) == TENZZA_PRIM_OK) {
            budget = st.effective_budget_bytes; live = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
        }
    }
    return GpuVramBudgetExceeded(std::max<uint64_t>(live + 1ULL, budget + 1ULL), budget, "GpuVramBudgetExceeded / GPU_VRAM_OOM: " + msg);
}

bool IsStrategyAllowedByPolicy(const AqeFallbackPolicy &policy, AggStrategy cand) {
    if (policy.allowed_agg_strategies.empty()) return true;
    for (size_t i = 0u; i < policy.allowed_agg_strategies.size(); ++i) if (policy.allowed_agg_strategies[i] == cand) return true;
    return false;
}
const char *AggStrategyLabelLocal(AggStrategy s) {
    switch (s) {
    case AggStrategy::UngroupedFast: return "UngroupedFast";
    case AggStrategy::HashGroupedGlobal: return "HashGroupedGlobal";
    case AggStrategy::HashGroupedPartitioned: return "HashGroupedPartitioned";
    case AggStrategy::DictLiftedGrouped: return "DictLiftedGrouped";
    case AggStrategy::SubtreeMultiAgg: return "SubtreeMultiAgg";
    case AggStrategy::TwoStageCompressed: return "TwoStageCompressed";
    case AggStrategy::RollupFromCachedProducer: return "RollupFromCachedProducer";
    case AggStrategy::ChunkedVarcharGrouped: return "ChunkedVarcharGrouped";
    }
    return "HashGroupedGlobal";
}

DeviceColumn GatherRepOrEmptyCol(const DeviceColumn &src, const DeviceBuffer &rep_ids, uint64_t out_n, int32_t dev) {
    if (out_n == 0ULL) {
        return src.IsNativeNested()
                   ? MakeAllNullNativeNestedColumnOnGpu(src.logical_type, 0ULL, dev)
                   : AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, dev);
    }
    return GatherColumn(src, rep_ids.As<int32_t>(), out_n, false, dev);
}

void EvalHavingSurvIds(ExecRuntimeState &state, const DeviceTable &tbl, const vector<unique_ptr<Expression>> &exprs,
                       DeviceBuffer &d_ids_out, uint64_t &surv_out, const char *ctx) {
    DeviceColumn p = EvaluateConjunctionOnGpu(state, tbl, exprs, ExprLoweringSite::HAVING_FILTER);
    if (p.IsStoreRef()) EnsureFlatOnGpu(p, state.device_id);
    if (p.dtype != TENZZA_DTYPE_BOOL) p = CastColumnOnGpu(state, p, LogicalType::BOOLEAN);
    d_ids_out.Allocate(tbl.row_count * sizeof(uint32_t), state.device_id); surv_out = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(p.data.As<uint8_t>(), p.has_nulls ? p.valid_bits.As<uint64_t>() : nullptr, tbl.row_count, d_ids_out.As<uint32_t>(), &surv_out, state.device_id), ctx);
    state.RecordKernelLaunch(1ULL);
}
void FinalizeAggColsInPlace(ExecRuntimeState &state, const ExecNode &an, const std::vector<PreparedAggItem> &items,
                            const std::vector<size_t> &typed_avgs, uint64_t out_n, std::vector<DeviceColumn> &cols) {
    const size_t na = an.expressions.size(); size_t cs = na;
    for (size_t s : typed_avgs) cols[s] = out_n ? agg_sink_detail::FinalizeMorselAvg(state, cols[s], cols[cs++], an.expressions[s]->Cast<BoundAggregateExpression>().children[0]->return_type) : gpu_micro::MakeEmptyColumn(items[s].return_type, state.device_id);
    cols.resize(na);
    for (size_t a = 0u; a < na; ++a) cols[a] = agg_sink_detail::CastAggColToReturnType(state, std::move(cols[a]), items[a].return_type);
}
bool ShouldBypassFusedForDeferredHaving(const ExecRuntimeState &state, const ExecNode &an) {
    for (size_t k = 0u; k < an.groups.size(); ++k) if (an.groups[k] && an.groups[k]->return_type.id() == LogicalTypeId::VARCHAR) return true;
    return !an.children.empty() && IsPipelineBreakerAggChild(an.children[0].get()) && state.active_sip_blooms.empty();
}

// Pure physical hardware domain cap derived strictly from group-key column bit-widths
// (zero data-distribution / static NDV assumptions): <=16-bit fixed keys physically
// bound the hash table to <=65536 groups (~1.5 MiB) regardless of row count or skew.
uint64_t ComputeFixedKeyTypeDomainCap(const ExecNode &agg_node, uint64_t row_cap) {
    if (agg_node.groups.empty() || row_cap == 0ULL) return row_cap;
    uint64_t prod = 1ULL;
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k]) return row_cap;
        uint64_t dom = 0ULL;
        switch (agg_node.groups[k]->return_type.id()) {
        case LogicalTypeId::BOOLEAN: dom = 2ULL; break;
        case LogicalTypeId::TINYINT:
        case LogicalTypeId::UTINYINT: dom = 256ULL; break;
        case LogicalTypeId::SMALLINT:
        case LogicalTypeId::USMALLINT: dom = 65536ULL; break;
        default: return row_cap;
        }
        if (prod > 65536ULL / dom) return row_cap;
        prod *= dom;
    }
    return std::min<uint64_t>(prod, row_cap);
}

void RecordMeasuredAggBreakerStats(const ExecNode &agg_node, const PhysicalNodePlan &phys_plan,
                                   AqeRuntimeDriver *aqe_driver_opt, uint64_t actual_groups,
                                   uint64_t approx_bytes) {
    if (!agg_node.est_stats.populated) return;
    if (!agg_node.est_stats.source_table_hash || !agg_node.est_stats.stage_fingerprint) return;
    if (!aqe_driver_opt) {
        IRuntimeStatsSink *default_sink = GetDefaultRuntimeStatsSink();
        if (!default_sink) return;
        const BreakerStatsKey key(agg_node.est_stats.source_table_hash,
                                  agg_node.est_stats.source_committed_epoch,
                                  agg_node.est_stats.stage_fingerprint);
        ObservedBreakerStats obs;
        obs.actual_rows = actual_groups; obs.actual_ndv = actual_groups;
        obs.actual_vram_bytes = approx_bytes; obs.observation_count = 1ULL;
        default_sink->RecordObservedBreakerStats(key, obs);
        return;
    }
    AqeFallbackPolicy noop_policy;
    noop_policy.allow_hash_partition_fallback = noop_policy.allow_spill_to_host =
        noop_policy.allow_morsel_chunking = noop_policy.allow_tier1_downgrade =
            noop_policy.allow_side_swap = noop_policy.allow_runtime_sip = false;
    noop_policy.vram_trigger_bytes = 0ULL;
    noop_policy.row_count_trigger = std::numeric_limits<uint64_t>::max();

    AqeBreakerObservation obs;
    obs.base.breaker_id = phys_plan.pipeline_stage_id;
    obs.base.actual_rows = actual_groups; obs.base.actual_bytes = approx_bytes;
    obs.actual_ndv = actual_groups; obs.is_measured_actual = true;
    obs.table_hash = agg_node.est_stats.source_table_hash;
    obs.committed_epoch = agg_node.est_stats.source_committed_epoch;
    obs.stage_fingerprint = agg_node.est_stats.stage_fingerprint;
    obs.current_agg_strategy = phys_plan.agg_strategy;

    PipelineBreaker br;
    br.breaker_id = br.producer_stage_id = phys_plan.pipeline_stage_id;
    br.kind = PipelineBreakerKind::HashAggregate;
    br.estimated_rows = actual_groups; br.estimated_bytes = approx_bytes;
    br.aqe_checkpoint_enabled = true;
    AqeReplanOutcome unused_out;
    (void)aqe_driver_opt->EvaluateBreakerReplan(br, noop_policy, obs, unused_out);
}

// Unified single-shot execution engine shared by ExecuteSingleShotCore and ExecuteDirect.
DeviceTable ExecuteSingleShotWithHints(
    ExecRuntimeState &state, const ExecNode &agg_node, const PhysicalNodePlan &phys_plan,
    const GroupedAggExecOptions *override_opts, GpuAggSink *owner_sink,
    int partition_depth, DeviceTable &&input_in, const SingleShotKeyHints *hints_opt,
    CapturedAggWorkTable *captured_work_out, uint64_t &rows_seen_out,
    agg_sink_detail::DeferredHavingPlan *deferred_having_opt = nullptr) {
    if (state.forced_variant == "join.partitioned_zeromat" ||
        state.forced_variant == "agg.a3_compressed_preagg" ||
        state.forced_variant == "agg.l2_radix_bitmask_distinct" ||
        state.forced_variant == "str.short_key128") {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
    }
    DeviceTable input = std::move(input_in);
    EnsureHostTableUploadedToGpu(state, input);
    const size_t num_keys = agg_node.groups.size(), num_aggs = agg_node.expressions.size();
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state, &phys_plan);
    const bool has_limit_opt = (override_opts && override_opts->has_limit);
    const bool has_hints = (hints_opt != nullptr);
    const CompositeCountDistinctPlan *single_pass_cp =
        has_hints ? hints_opt->single_pass_composite_plan : nullptr;
    const bool stamped_norm_temporal_gks =
        (single_pass_cp != nullptr &&
         single_pass_cp->mode == CompositeCountDistinctMode::NormalizedDenseIdSinglePass &&
         single_pass_cp->has_temporal_group_key);
    bool has_interval_gk = false;
    for (size_t k = 0u; !has_interval_gk && k < num_keys; ++k) {
        if (agg_node.groups[k] && agg_node.groups[k]->return_type.id() == LogicalTypeId::INTERVAL) has_interval_gk = true;
    }
    const bool norm_temporal_gks = stamped_norm_temporal_gks || has_interval_gk;
    if (num_keys > TENZZA_AGG_MAX_KEYS) throw NotImplementedException("Aggregate exceeds GPU key slot limit (16)");
    auto make_empty_grouped = [&]() -> DeviceTable {
        RecordEmptyGroupedAggVariant(state, override_opts);
        return MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
    };
    if (num_keys > 0u && input.row_count == 0ULL) return make_empty_grouped();
    if (norm_temporal_gks && input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw NotImplementedException("Temporal composite group keys exceed 32-bit gather row capacity");
    }
    rows_seen_out = input.row_count;

    if (!has_hints && ShouldProactivelyChunkAggInput(agg_node, input, is_tier1) &&
        (!has_limit_opt || state.forced_variant.empty())) {
        std::vector<const ExecNode *> no_projs; DeviceTable cout;
        if (ExecuteChunkedVarcharAggWithLimitOpts(state, agg_node, phys_plan, no_projs, input, override_opts, cout)) {
            if (captured_work_out) captured_work_out->valid = false;
            return cout;
        }
    }
    if (AggNodeHasDistinctExpr(agg_node) &&
        (!agg_node.groups.empty() || !IsDirectCompressedUngroupedDistinctFastPath(agg_node, input, is_tier1))) {
        DeviceTable pout; const int next_d = partition_depth + 1;
        auto run_part = [&](DeviceTable &pin) -> DeviceTable {
            return agg_sink_detail::ExecuteAggregateViaGpuAggSink(state, agg_node, nullptr, nullptr, &pin, next_d);
        };
        if (ExecutePartitionedDistinctAggOnInput(state, agg_node, input, override_opts, run_part, pout, partition_depth)) {
            if (captured_work_out) captured_work_out->valid = false;
            return pout;
        }
    }
    std::vector<uint8_t> all_in_used(input.columns.size(), 1u);
    ScopedStoreRefPinGuard agg_pin_guard(input, all_in_used);

    if (input.has_filter_bitmask) {
        bool need_compact = false;
        if (single_pass_cp != nullptr) {
            need_compact = single_pass_cp->requires_active_rows;
        } else {
            bool has_cv = false, has_wv = false;
            auto scan_expr = [&](const Expression &e) {
                if (ExprContainsErrorFunction(e)) need_compact = true;
                else if (IsComputedVarcharExpr(e, input) || ExprHasComputedVarcharTransform(e, false)) {
                    has_cv = true; if (e.return_type.id() == LogicalTypeId::VARCHAR) has_wv = true;
                }
            };
            for (size_t k = 0u; !need_compact && k < num_keys; ++k) {
                if (has_hints && k < hints_opt->dict_lifted_input_slot_for_key.size() &&
                    hints_opt->dict_lifted_input_slot_for_key[k] >= 0) continue;
                if (agg_node.groups[k]) scan_expr(*agg_node.groups[k]);
            }
            for (size_t a = 0u; !need_compact && a < num_aggs; ++a) {
                if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
                const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
                for (size_t c = 0u; !need_compact && c < ba.children.size(); ++c) if (ba.children[c]) scan_expr(*ba.children[c]);
                if (!need_compact && ba.filter && ExprContainsErrorFunction(*ba.filter)) need_compact = true;
            }
            if (!need_compact && has_cv && input.row_count >= 262144ULL) {
                const uint64_t surv = agg_sink_detail::ComputeEffectiveRowCount(state, input);
                if (surv <= (has_wv ? 4194304ULL : 16777216ULL) && surv * 4ULL < input.row_count) need_compact = true;
            }
        }
        if (need_compact) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (num_keys > 0u && input.row_count == 0ULL) return make_empty_grouped();
        }
    }

    const bool synthetic_count = (num_aggs == 0u);
    int32_t variant_hint = TENZZA_AGG_VARIANT_AUTO, parsed_hint = TENZZA_AGG_VARIANT_AUTO;
    if (ParseForcedAggVariant(state.forced_variant, parsed_hint) &&
        ((parsed_hint == TENZZA_AGG_VARIANT_A0_TREE_RLE) ? (num_keys == 0u) : (num_keys > 0u))) {
        variant_hint = parsed_hint;
    }
    GroupedAggExecOptions eff_opts;
    if (override_opts) eff_opts = *override_opts;
    const uint64_t observed_rows =
        (input.has_filter_bitmask && input.has_filter_surviving_count &&
         input.filter_surviving_count <= input.row_count)
            ? input.filter_surviving_count : input.row_count;
    const bool is_breaker = (has_hints && hints_opt->from_precomputed_input) ||
                            (!agg_node.children.empty() && IsPipelineBreakerAggChild(agg_node.children[0].get()));
    if (eff_opts.estimated_ndv == 0ULL && num_keys > 0u) {
        const uint64_t aqe_measured = MeasuredAqeGroupCount(agg_node, phys_plan);
        if (aqe_measured > 0ULL) {
            eff_opts.estimated_ndv = aqe_measured;
        } else if (is_breaker && observed_rows >= 262144ULL) {
            std::vector<const Expression *> kexprs; kexprs.reserve(num_keys);
            for (size_t k = 0u; k < num_keys; ++k) kexprs.push_back(agg_node.groups[k].get());
            eff_opts.estimated_ndv = EstimateKeyExprsNdv(
                state, (!agg_node.children.empty() && agg_node.children[0]) ? agg_node.children[0].get() : nullptr,
                kexprs, observed_rows, 0ULL);
        } else {
            eff_opts.estimated_ndv = EstimateGroupedAggNdv(state, agg_node, observed_rows);
        }
    }
    if (eff_opts.estimated_ndv > observed_rows) eff_opts.estimated_ndv = observed_rows;

    bool any_varchar_key = false;
    for (size_t k = 0u; !any_varchar_key && k < num_keys; ++k) {
        if (agg_node.groups[k] && ExprTouchesVarcharLocal(*agg_node.groups[k])) any_varchar_key = true;
    }
    const bool tiny_fixed_domain =
        !any_varchar_key && (ComputeFixedKeyTypeDomainCap(agg_node, observed_rows) <= 65536ULL);
    AggStrategy active_strategy = phys_plan.agg_strategy;
    if (is_tier1) {
        agg_sink_detail::ClearAggLimitOptions(eff_opts);
        if (state.forced_variant.empty() && num_keys > 0u) {
            const bool p5 = !tiny_fixed_domain &&
                            ((active_strategy == AggStrategy::HashGroupedPartitioned) ||
                             (eff_opts.estimated_ndv >= 2000000ULL) ||
                             (eff_opts.estimated_ndv == 0ULL && observed_rows >= 8000000ULL && any_varchar_key));
            variant_hint = p5 ? TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        }
    }
    if (owner_sink != nullptr) {
        const AggAqeBreakerDecision aqe_dec = owner_sink->SelectNextMode(
            input, eff_opts.estimated_ndv, eff_opts.has_limit, any_varchar_key, is_tier1, variant_hint);
        active_strategy = aqe_dec.effective_strategy;
        variant_hint = aqe_dec.selected_variant_hint;
    }

    DeviceTable work_table;
    std::vector<TenzzaAggKeySpec> key_specs;
    std::vector<PreparedAggItem> items;
    std::vector<size_t> typed_avgs;
    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols, out_agg_cols;
    TenzzaAggResultDesc res_desc; std::memset(&res_desc, 0, sizeof(res_desc));
    std::vector<LiftedDictKeyRestore> lifted_dict_restore(num_keys);
    std::vector<DeviceColumn> orig_temporal_gks;
    std::vector<uint8_t> is_temporal_gk;
    bool any_val_transform = false, any_dict_lifted_key = false;
    bool defer_dict_topk = false, aggs_finalized = false;

    try {
        for (int vt_attempt = 0; vt_attempt < 2; ++vt_attempt) {
            aggs_finalized = false;
            if (deferred_having_opt) deferred_having_opt->applied = false;
            const bool allow_inline_vlen = (vt_attempt == 0) && (single_pass_cp == nullptr) && (state.forced_variant.compare(0u, 4u, "str.") != 0);
            auto eval_inputs_once = [&]() {
                work_table = DeviceTable();
                work_table.row_count = input.row_count; work_table.device_id = state.device_id;
                ShareFilterBitmaskMeta(input, work_table);
                std::vector<LogicalType> in_types(input.columns.size());
                for (size_t c = 0u; c < input.columns.size(); ++c) in_types[c] = input.columns[c].logical_type;
                key_specs.clear(); key_specs.reserve(num_keys);
                lifted_dict_restore.clear(); lifted_dict_restore.resize(num_keys);
                orig_temporal_gks.clear(); is_temporal_gk.clear();
                if (norm_temporal_gks) {
                    orig_temporal_gks.resize(num_keys);
                    is_temporal_gk.assign(num_keys, 0u);
                }
                any_val_transform = any_dict_lifted_key = false;

                std::unordered_map<const Expression *, uint32_t, CseExprKeyHash, CseExprKeyEqual> eval_cache, norm_comp_cache;
                std::unordered_map<uint32_t, uint32_t> vlen_cache;
                std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> fmask_cache;
                const bool all_v_dict_liftable = !is_tier1 && state.forced_variant.empty() && input.row_count >= 4096ULL &&
                    AreAllVarcharGroupKeysDictLiftable(state, agg_node, input, has_hints ? &hints_opt->has_pre_eval_key : nullptr,
                        has_hints ? &hints_opt->pre_eval_keys : nullptr, has_hints ? &hints_opt->dict_lifted_input_slot_for_key : nullptr);

                for (size_t k = 0u; k < num_keys; ++k) {
                    const Expression &ke = *agg_node.groups[k];
                    CheckNonBinaryCollationOrThrow(ke);
                    const bool cse_ok = IsExprEligibleForCse(ke);
                    DeviceColumn key_col;
                    bool hit_cse = false;
                    if (has_hints && k < hints_opt->has_pre_eval_key.size() && hints_opt->has_pre_eval_key[k] != 0u &&
                        k < hints_opt->pre_eval_keys.size()) {
                        key_col = ShareColumn(hints_opt->pre_eval_keys[k]); hit_cse = true;
                    } else if (has_hints && k < hints_opt->dict_lifted_input_slot_for_key.size() &&
                               hints_opt->dict_lifted_input_slot_for_key[k] >= 0 &&
                               static_cast<size_t>(hints_opt->dict_lifted_input_slot_for_key[k]) < input.columns.size()) {
                        key_col = ShareColumn(input.columns[static_cast<size_t>(hints_opt->dict_lifted_input_slot_for_key[k])]);
                        hit_cse = true;
                        if (k < hints_opt->dict_lifted_restore_for_key.size() && hints_opt->dict_lifted_restore_for_key[k].active) {
                            lifted_dict_restore[k].active = true;
                            lifted_dict_restore[k].dict_card = hints_opt->dict_lifted_restore_for_key[k].dict_card;
                            lifted_dict_restore[k].dict_values = ShareColumn(hints_opt->dict_lifted_restore_for_key[k].dict_values);
                            any_dict_lifted_key = true;
                        }
                    } else if (cse_ok) {
                        auto cit = eval_cache.find(&ke);
                        if (cit != eval_cache.end()) { key_col = ShareColumn(work_table.columns[cit->second]); hit_cse = true; }
                    }
                    const bool allow_dl = !is_tier1 && state.forced_variant.empty() && input.row_count >= 4096ULL &&
                                          k < agg_node.output_types.size() && agg_node.output_types[k] == ke.return_type &&
                                          !((eff_opts.sec_tiebreak_flags & 0x01u) != 0u &&
                                            eff_opts.sec_tiebreak_key_idx == k && num_keys > 1u);
                    const bool want_dict_out = (k < 64u) && ((agg_node.opt_dict_output_mask & (1ULL << k)) != 0ULL);
                    const bool lift_this_key = allow_dl && (all_v_dict_liftable || !IsBareColumnOrBoundRef(ke) || want_dict_out);
                    if (!hit_cse) {
                        if (lift_this_key &&
                            LiftDictGroupKeyFastOnGpu(state, agg_node, input, ke, key_col,
                                                      lifted_dict_restore[k].dict_values,
                                                      lifted_dict_restore[k].dict_card,
                                                      lifted_dict_restore[k].active)) {
                            if (lifted_dict_restore[k].active) any_dict_lifted_key = true;
                        } else {
                            key_col = EvaluateExprOnGpu(state, input, ke, ExprLoweringSite::GROUP_BY_KEY);
                        }
                    }
                    if (lift_this_key && !lifted_dict_restore[k].active && key_col.IsTransientDict() &&
                        key_col.dict_cardinality > 0u &&
                        (key_col.dict_cardinality <= 65536u ||
                         (key_col.dict_cardinality <= 262144u &&
                          static_cast<uint64_t>(key_col.dict_cardinality) * 16ULL <= key_col.row_count))) {
                        DeviceColumn lu32; LiftedDictKeyRestore tr;
                        if (LiftCanonicalTransientDictToU32Key(state, ShareColumn(key_col), lu32,
                                                               tr.dict_values, tr.dict_card, tr.active)) {
                            key_col = std::move(lu32); lifted_dict_restore[k] = std::move(tr); any_dict_lifted_key = true;
                        }
                    }
                    if (norm_temporal_gks) {
                        const LogicalTypeId gid = key_col.logical_type.id();
                        if (gid == LogicalTypeId::INTERVAL ||
                            (stamped_norm_temporal_gks && gid == LogicalTypeId::TIME_TZ)) {
                            orig_temporal_gks[k] = ShareColumn(key_col);
                            is_temporal_gk[k] = 1u;
                            key_col = MakeTemporalComparisonKey(state, key_col);
                        }
                    }
                    TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks));
                    ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(key_col));
                    const bool is_norm_tgk = (norm_temporal_gks && is_temporal_gk[k] != 0u);
                    if (cse_ok && !hit_cse && !lifted_dict_restore[k].active && !is_norm_tgk) {
                        eval_cache[&ke] = ks.col_idx;
                    }
                    key_specs.push_back(ks);
                }
                if (stamped_norm_temporal_gks) {
                    bool any_tgk = false;
                    for (size_t k = 0u; k < is_temporal_gk.size(); ++k) {
                        if (is_temporal_gk[k] != 0u) { any_tgk = true; break; }
                    }
                    if (!any_tgk) {
                        throw InternalException(
                            "[OWNER:PLANNER_LOWER] Stamped NormalizedDenseIdSinglePass temporal group key mismatch");
                    }
                }
                if (num_keys == 1u && lifted_dict_restore[0].active) {
                    const uint64_t cap = std::min<uint64_t>(observed_rows, static_cast<uint64_t>(lifted_dict_restore[0].dict_card) + 1ULL);
                    if (eff_opts.estimated_ndv == 0ULL || eff_opts.estimated_ndv > cap) eff_opts.estimated_ndv = cap;
                }

                typed_avgs.clear(); items.clear(); items.reserve(synthetic_count ? 1u : num_aggs);
                if (!synthetic_count && num_aggs >= 2u && input.row_count > 0ULL) {
                    bool any_indexed_ref = false;
                    for (size_t c = 0u; c < input.columns.size(); ++c) {
                        if (input.columns[c].IsIndexedStoreRef()) {
                            any_indexed_ref = true;
                            break;
                        }
                    }
                    if (any_indexed_ref) {
                        std::vector<uint32_t> col_agg_refs(input.columns.size(), 0u);
                        for (size_t a = 0u; a < num_aggs; ++a) {
                            if (!agg_node.expressions[a] ||
                                agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                                continue;
                            }
                            const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
                            std::vector<uint8_t> needed(input.columns.size(), 0u);
                            for (size_t ch = 0u; ch < ba.children.size(); ++ch) {
                                if (ba.children[ch]) {
                                    fused_stage_op::CollectExprColRefs(input, *ba.children[ch], needed, nullptr);
                                }
                            }
                            if (ba.filter) {
                                fused_stage_op::CollectExprColRefs(input, *ba.filter, needed, nullptr);
                            }
                            for (size_t c = 0u; c < input.columns.size(); ++c) {
                                if (needed[c] != 0u) ++col_agg_refs[c];
                            }
                        }
                        for (size_t c = 0u; c < input.columns.size(); ++c) {
                            if (col_agg_refs[c] >= 2u && input.columns[c].IsIndexedStoreRef() &&
                                !input.columns[c].CanUseIndexedFlexStr()) {
                                EnsureFlatOnGpu(input.columns[c], state.device_id);
                            }
                        }
                    }
                }
                if (synthetic_count) {
                    PreparedAggItem d; d.agg_op = TENZZA_AGG_OP_COUNT_STAR;
                    d.return_type = LogicalType::BIGINT; d.kernel_out_dtype = TENZZA_DTYPE_I64;
                    items.push_back(std::move(d));
                } else {
                    size_t norm_comp_cursor = 0u;
                    for (size_t a = 0u; a < num_aggs; ++a) {
                        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                            throw InternalException("Non-aggregate expression inside AGGREGATE");
                        }
                        const auto &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
                        CheckNonBinaryCollationOrThrow(agg);
                        if (agg.order_bys && !agg.order_bys->orders.empty()) throw NotImplementedException("Ordered aggregates unsupported");
                        PreparedAggItem item; std::string perr;
                        if (!agg_sink_detail::ParseStandardAggOp(agg, true, true, item, &perr, true)) throw NotImplementedException(perr);
                        if (item.has_value_col) {
                            if (agg.children.empty() || !agg.children[0]) throw InternalException("Aggregate missing input child");
                            bool is_bound_comp_slot = false;
                            if (single_pass_cp != nullptr) {
                                if (single_pass_cp->mode == CompositeCountDistinctMode::NormalizedDenseIdSinglePass) {
                                    while (norm_comp_cursor < single_pass_cp->normalized_comp_indices.size() &&
                                           single_pass_cp->normalized_comp_indices[norm_comp_cursor] < a) {
                                        ++norm_comp_cursor;
                                    }
                                    is_bound_comp_slot =
                                        (norm_comp_cursor < single_pass_cp->normalized_comp_indices.size() &&
                                         single_pass_cp->normalized_comp_indices[norm_comp_cursor] == a);
                                } else {
                                    is_bound_comp_slot = (a == single_pass_cp->comp_idx);
                                }
                            }
                            if (is_bound_comp_slot) {
                                if (item.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) {
                                    throw InternalException(
                                        "[OWNER:PLANNER_LOWER] Single-pass composite aggregate slot mismatch");
                                }
                                // Evaluate fields under input (WHERE bitmask only, matching DuckDB 1.3.0
                                // FILTER evaluation semantics) and keep norm_comp_cache separate from
                                // eval_cache so sibling STRUCT expressions never alias normalized keys.
                                const Expression &comp_ve = *agg.children[0];
                                const bool norm_cse =
                                    (single_pass_cp->mode == CompositeCountDistinctMode::NormalizedDenseIdSinglePass) &&
                                    IsExprEligibleForCse(comp_ve);
                                auto ncit = norm_cse ? norm_comp_cache.find(&comp_ve) : norm_comp_cache.end();
                                if (ncit != norm_comp_cache.end()) {
                                    item.value_col_idx = ncit->second;
                                } else {
                                    DeviceColumn vcol;
                                    if (single_pass_cp->mode == CompositeCountDistinctMode::PackedTwoFieldSinglePass) {
                                        if (single_pass_cp->comp_fields.size() != 2u ||
                                            !single_pass_cp->comp_fields[0] || !single_pass_cp->comp_fields[1]) {
                                            throw InternalException(
                                                "[OWNER:PLANNER_LOWER] PackedTwoFieldSinglePass aggregate slot mismatch");
                                        }
                                        DeviceColumn fc0 = EvaluateExprOnGpu(state, input, *single_pass_cp->comp_fields[0], ExprLoweringSite::AGG_INPUT);
                                        DeviceColumn fc1 = EvaluateExprOnGpu(state, input, *single_pass_cp->comp_fields[1], ExprLoweringSite::AGG_INPUT);
                                        vcol = PackTwoFieldCompositeKeyToU64OnGpu(
                                            state, fc0, fc1, single_pass_cp->pack_bits0, single_pass_cp->pack_bits1);
                                    } else if (single_pass_cp->mode == CompositeCountDistinctMode::NormalizedDenseIdSinglePass) {
                                        if (single_pass_cp->eval_struct_expr || single_pass_cp->comp_via_proj ||
                                            single_pass_cp->normalized_comp_indices.size() > 1u) {
                                            DeviceColumn scol = EvaluateExprOnGpu(state, input, comp_ve, ExprLoweringSite::AGG_INPUT);
                                            vcol = EncodeNormalizedStructDistinctKeyOnGpu(state, scol);
                                        } else {
                                            if (single_pass_cp->comp_fields.size() < 2u) {
                                                throw InternalException(
                                                    "[OWNER:PLANNER_LOWER] NormalizedDenseIdSinglePass missing field expressions");
                                            }
                                            std::vector<DeviceColumn> fcols;
                                            fcols.reserve(single_pass_cp->comp_fields.size());
                                            for (size_t fi = 0u; fi < single_pass_cp->comp_fields.size(); ++fi) {
                                                if (!single_pass_cp->comp_fields[fi]) {
                                                    throw InternalException(
                                                        "[OWNER:PLANNER_LOWER] NormalizedDenseIdSinglePass null field");
                                                }
                                                DeviceColumn fc = EvaluateExprOnGpu(state, input, *single_pass_cp->comp_fields[fi], ExprLoweringSite::AGG_INPUT);
                                                fcols.push_back(NormalizeCompositeDistinctFieldOnGpu(state, fc));
                                            }
                                            vcol = RankCompositeKeys(state, fcols, {});
                                        }
                                    } else {
                                        throw InternalException(
                                            "[OWNER:EXECUTOR_EXEC] Unexpected CompositeCountDistinctMode in single-pass agg");
                                    }
                                    item.value_col_idx = static_cast<uint32_t>(work_table.columns.size());
                                    work_table.columns.push_back(std::move(vcol));
                                    if (norm_cse) norm_comp_cache[&comp_ve] = item.value_col_idx;
                                }
                            } else {
                            const bool is_var = (item.agg_op == TENZZA_AGG_OP_VAR_SAMP || item.agg_op == TENZZA_AGG_OP_VAR_POP ||
                                                 item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP || item.agg_op == TENZZA_AGG_OP_STDDEV_POP);
                            const Expression &ve = is_var ? agg_sink_detail::PeelLosslessFloatCast(*agg.children[0]) : *agg.children[0];
                            if (item.agg_op == TENZZA_AGG_OP_AVG && agg_sink_detail::NeedsTypedAvg(ve.return_type)) typed_avgs.push_back(a);
                            const bool need_dec_f64 = (item.agg_op == TENZZA_AGG_OP_SUM_F64 || is_var) &&
                                ve.return_type.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(ve.return_type) > 0u;
                            uint32_t vsrc = 0u; uint8_t vvt = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
                            if (allow_inline_vlen && !need_dec_f64 && IsAggOpEligibleForVarcharLenTransform(item.agg_op) &&
                                ExtractVarcharLenAggInput(ve, input.bindings, in_types, vsrc, vvt)) {
                                auto vit = vlen_cache.find(vsrc);
                                uint32_t ec = (vit != vlen_cache.end()) ? vit->second : static_cast<uint32_t>(work_table.columns.size());
                                if (vit == vlen_cache.end()) { work_table.columns.push_back(ShareColumn(input.columns[vsrc])); vlen_cache[vsrc] = ec; }
                                item.value_col_idx = ec;
                                if (item.agg_op != TENZZA_AGG_OP_COUNT) {
                                    item.val_transform = vvt; any_val_transform = true;
                                    if (item.agg_op == TENZZA_AGG_OP_MIN || item.agg_op == TENZZA_AGG_OP_MAX) {
                                        item.kernel_out_dtype = TENZZA_DTYPE_I64; item.varchar_out_cap = 0ULL;
                                    }
                                }
                            } else {
                                const bool vcse = !need_dec_f64 && IsExprEligibleForCse(ve);
                                auto cit = vcse ? eval_cache.find(&ve) : eval_cache.end();
                                if (cit != eval_cache.end()) {
                                    item.value_col_idx = cit->second;
                                    if (item.kernel_out_dtype == TENZZA_DTYPE_VARCHAR) {
                                        item.varchar_out_cap = std::max<uint64_t>(4096ULL, work_table.columns[cit->second].byte_count);
                                    }
                                } else {
                                    DeviceColumn vcol = EvaluateExprOnGpu(state, input, ve, ExprLoweringSite::AGG_INPUT);
                                    if (need_dec_f64) vcol = CastColumnOnGpu(state, vcol, LogicalType::DOUBLE);
                                    if (item.kernel_out_dtype == TENZZA_DTYPE_VARCHAR) {
                                        item.varchar_out_cap = std::max<uint64_t>(4096ULL, vcol.byte_count);
                                    }
                                    item.value_col_idx = static_cast<uint32_t>(work_table.columns.size());
                                    work_table.columns.push_back(std::move(vcol));
                                    if (vcse) eval_cache[&ve] = item.value_col_idx;
                                }
                            }
                            }
                        }
                        if (agg.filter) {
                            const Expression &fe = *agg.filter;
                            const bool fcse = IsExprEligibleForCse(fe);
                            auto fit = fcse ? fmask_cache.find(&fe) : fmask_cache.end();
                            if (fit != fmask_cache.end()) {
                                item.filter_bitmask = items[fit->second].filter_bitmask.Share(); item.has_filter_mask = true;
                            } else {
                                DeviceBuffer dbits;
                                if (EvalSingleVNativeEmptyPredToBitmask(state, input, fe, dbits)) {
                                    item.filter_bitmask = std::move(dbits);
                                } else {
                                    DeviceColumn fcol = EvaluateExprOnGpu(state, input, fe, ExprLoweringSite::AGG_FILTER);
                                    if (fcol.dtype != TENZZA_DTYPE_BOOL) fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
                                    item.filter_bitmask = PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
                                }
                                item.has_filter_mask = true;
                                if (fcse) fmask_cache[&fe] = items.size();
                            }
                        }
                        items.push_back(std::move(item));
                    }
                }
            };
            if (single_pass_cp != nullptr) {
                eval_inputs_once();
            } else {
                bool compact_empty = false;
                auto retry_on_err = [&](int pass) -> bool {
                    if (pass != 0 || !input.has_filter_bitmask) return false;
                    EnsureCompactedOnGpu(input, state.device_id);
                    if (num_keys > 0u && input.row_count == 0ULL) compact_empty = true;
                    return true;
                };
                for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
                    try { eval_inputs_once(); break; }
                    catch (const OutOfRangeException &) { if (!retry_on_err(eval_pass)) throw; if (compact_empty) return make_empty_grouped(); }
                    catch (const ConversionException &) { if (!retry_on_err(eval_pass)) throw; if (compact_empty) return make_empty_grouped(); }
                }
            }

            if (work_table.columns.empty()) {
                work_table.columns.push_back(MakeConstantColumnOnGpu(Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
            }
            std::vector<TenzzaAggSpec> agg_specs; std::vector<LogicalType> out_agg_types;
            std::vector<TenzzaDType> out_agg_dtypes; std::vector<uint64_t> out_agg_vcaps;
            agg_specs.reserve(items.size()); out_agg_types.reserve(items.size());
            out_agg_dtypes.reserve(items.size()); out_agg_vcaps.reserve(items.size());
            for (size_t i = 0u; i < items.size(); ++i) {
                TenzzaAggSpec as; std::memset(&as, 0, sizeof(as));
                as.agg_op = static_cast<int32_t>(items[i].agg_op);
                as.value_col_idx = items[i].value_col_idx; as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
                as.has_filter_mask = items[i].has_filter_mask ? 1u : 0u;
                as.val_transform = items[i].val_transform;
                as.d_filter_bitmask_or_null = items[i].has_filter_mask ? items[i].filter_bitmask.As<uint64_t>() : nullptr;
                agg_specs.push_back(as);
                const bool mm_vt = (items[i].val_transform != static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY)) &&
                                   (items[i].agg_op == TENZZA_AGG_OP_MIN || items[i].agg_op == TENZZA_AGG_OP_MAX);
                out_agg_types.push_back(mm_vt ? LogicalType::BIGINT : items[i].return_type);
                out_agg_dtypes.push_back(items[i].kernel_out_dtype);
                out_agg_vcaps.push_back(items[i].varchar_out_cap);
            }
            for (size_t slot : typed_avgs) {
                auto count = agg_specs[slot]; count.agg_op = TENZZA_AGG_OP_COUNT;
                agg_specs[slot].agg_op = TENZZA_AGG_OP_SUM_I128;
                out_agg_types[slot] = LogicalType::HUGEINT; out_agg_dtypes[slot] = TENZZA_DTYPE_I128;
                agg_specs.push_back(count); out_agg_types.push_back(LogicalType::BIGINT);
                out_agg_dtypes.push_back(TENZZA_DTYPE_I64); out_agg_vcaps.push_back(0ULL);
            }

            d_rep_row_ids.Reset(); out_key_cols.clear(); out_agg_cols.clear();
            std::memset(&res_desc, 0, sizeof(res_desc));
            bool vt_unsupported = false;
            bool *vt_ptr = (allow_inline_vlen && any_val_transform) ? &vt_unsupported : nullptr;
            const bool temporal_sec_tb_key =
                ((eff_opts.sec_tiebreak_flags & 0x01u) != 0u) &&
                static_cast<size_t>(eff_opts.sec_tiebreak_key_idx) < num_keys &&
                agg_node.groups[eff_opts.sec_tiebreak_key_idx] &&
                (agg_node.groups[eff_opts.sec_tiebreak_key_idx]->return_type.id() == LogicalTypeId::TIME_TZ ||
                 agg_node.groups[eff_opts.sec_tiebreak_key_idx]->return_type.id() == LogicalTypeId::INTERVAL);
            const bool temporal_ord_agg =
                eff_opts.order_by_agg_idx < items.size() &&
                (items[eff_opts.order_by_agg_idx].return_type.id() == LogicalTypeId::TIME_TZ ||
                 items[eff_opts.order_by_agg_idx].return_type.id() == LogicalTypeId::INTERVAL);
            defer_dict_topk = eff_opts.has_limit && (norm_temporal_gks || temporal_sec_tb_key || temporal_ord_agg ||
                agg_specs.size() > TENZZA_AGG_MAX_AGGS ||
                std::find(typed_avgs.begin(), typed_avgs.end(), eff_opts.order_by_agg_idx) != typed_avgs.end() ||
                ((eff_opts.sec_tiebreak_flags & 0x01u) && eff_opts.sec_tiebreak_key_idx < lifted_dict_restore.size() &&
                 lifted_dict_restore[eff_opts.sec_tiebreak_key_idx].active));
            GroupedAggExecOptions run_opts = eff_opts;
            if (defer_dict_topk) agg_sink_detail::ClearAggLimitOptions(run_opts);

            if (stamped_norm_temporal_gks && agg_specs.size() > TENZZA_AGG_MAX_AGGS) {
                throw InternalException(
                    "[OWNER:PLANNER_LOWER] Temporal NormalizedDenseIdSinglePass exceeds single-batch agg limit");
            }
            if (agg_specs.size() > TENZZA_AGG_MAX_AGGS) {
                agg_sink_detail::RunMultiBatchAggSplit(state, work_table, key_specs, agg_specs,
                                                       out_agg_types, out_agg_dtypes, out_agg_vcaps,
                                                       variant_hint, run_opts, vt_ptr, out_key_cols,
                                                       out_agg_cols, res_desc,
                                                       norm_temporal_gks ? &d_rep_row_ids : nullptr);
                if (norm_temporal_gks && !vt_unsupported) {
                    out_key_cols.clear(); out_key_cols.reserve(key_specs.size());
                    for (size_t k = 0u; k < key_specs.size(); ++k) {
                        const DeviceColumn &src_col = (k < is_temporal_gk.size() && is_temporal_gk[k] != 0u)
                            ? orig_temporal_gks[k] : work_table.columns[key_specs[k].col_idx];
                        out_key_cols.push_back(GatherRepOrEmptyCol(src_col, d_rep_row_ids, res_desc.out_num_groups, state.device_id));
                    }
                }
            } else {
                bool has_vref = false, any_nested = false; uint64_t key_width = 0;
                for (size_t k = 0u; k < key_specs.size(); ++k) {
                    if (key_specs[k].col_idx < work_table.columns.size()) {
                        const DeviceColumn &kc = work_table.columns[key_specs[k].col_idx];
                        key_width += DTypeElementBytes(kc.dtype);
                        if (kc.IsNativeNested()) any_nested = true;
                        else if (kc.dtype == TENZZA_DTYPE_VARCHAR && kc.IsGpuColumnStoreRef()) has_vref = true;
                    }
                }
                // A pure grouping needs key values only for the actual groups.
                // Keep representative row IDs during hash-table growth instead.
                const uint64_t free_bytes = QueryLiveArbitratorHeadroomBytes(state.device_id);
                const bool wide_keys = synthetic_count && key_width > sizeof(uint32_t) &&
                    agg_sink_detail::IsHeadroomKnown(free_bytes) &&
                    work_table.row_count > (free_bytes / 2ULL) / key_width;
                const bool defer_keys =
                    (has_vref || wide_keys) && !any_nested && !run_opts.has_limit && !any_dict_lifted_key &&
                    !key_specs.empty() && !IsInsideChunkedVarcharAgg() &&
                    work_table.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
                    (synthetic_count ||
                     plan::MemoryBoundedPolicy::ShouldDeferVarcharKeyMaterialization(
                         free_bytes, eff_opts.estimated_ndv));
                const bool defer_having = deferred_having_opt && !synthetic_count && !any_nested && !run_opts.has_limit &&
                    !key_specs.empty() && !IsInsideChunkedVarcharAgg() && work_table.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
                const bool defer_rep_keys = defer_keys || norm_temporal_gks || defer_having;
                RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types,
                                       out_agg_dtypes, out_agg_vcaps,
                                       wide_keys && defer_keys && state.forced_variant.empty() ? TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED : variant_hint, !defer_rep_keys,
                                       &run_opts, d_rep_row_ids, out_key_cols, out_agg_cols,
                                       res_desc, nullptr, nullptr, nullptr, vt_ptr);
                if (defer_rep_keys && !vt_unsupported) {
                    ScopedStoreRefPinGuard work_pin(work_table, nullptr);
                    if (synthetic_count) out_agg_cols.clear();
                    if (defer_having) {
                        FinalizeAggColsInPlace(state, agg_node, items, typed_avgs, res_desc.out_num_groups, out_agg_cols);
                        aggs_finalized = true; deferred_having_opt->pre_having_groups = res_desc.out_num_groups;
                        if (res_desc.out_num_groups > 0ULL) {
                            DeviceTable h_in; h_in.row_count = res_desc.out_num_groups; h_in.device_id = state.device_id; h_in.bindings = agg_node.output_bindings; h_in.columns.resize(num_keys + num_aggs);
                            for (size_t k = 0u; k < num_keys; ++k) { h_in.columns[k].logical_type = agg_node.output_types[k]; h_in.columns[k].row_count = res_desc.out_num_groups; h_in.columns[k].device_id = state.device_id; TryMapLogicalTypeToBridgeDType(agg_node.output_types[k], h_in.columns[k].dtype); }
                            for (size_t a = 0u; a < num_aggs; ++a) h_in.columns[num_keys + a] = ShareColumn(out_agg_cols[a]);
                            DeviceBuffer d_surv; uint64_t surv = 0ULL;
                            { ScopedActivePlanGuard fg(state, deferred_having_opt->filter_plan); EvalHavingSurvIds(state, h_in, deferred_having_opt->composed_preds, d_surv, surv, "DeferredHaving:select_nonzero"); }
                            if (!surv) { res_desc.out_num_groups = 0ULL; d_rep_row_ids.Reset(); for (size_t a = 0u; a < num_aggs; ++a) out_agg_cols[a] = gpu_micro::MakeEmptyColumn(items[a].return_type, state.device_id); }
                            else if (surv < res_desc.out_num_groups) {
                                DeviceColumn rc; rc.logical_type = LogicalType::INTEGER; rc.dtype = TENZZA_DTYPE_I32; rc.row_count = res_desc.out_num_groups; rc.device_id = state.device_id; rc.storage_kind = TENZZA_STORAGE_FLAT; rc.data = d_rep_row_ids.Share();
                                d_rep_row_ids = std::move(GatherColumn(rc, d_surv.As<int32_t>(), surv, false, state.device_id).data);
                                for (size_t a = 0u; a < num_aggs; ++a) out_agg_cols[a] = GatherColumn(out_agg_cols[a], d_surv.As<int32_t>(), surv, false, state.device_id);
                                res_desc.out_num_groups = surv;
                            }
                        }
                    }
                    out_key_cols.clear(); out_key_cols.reserve(key_specs.size());
                    for (size_t k = 0u; k < key_specs.size(); ++k) {
                        const DeviceColumn &src_col =
                            (norm_temporal_gks && k < is_temporal_gk.size() && is_temporal_gk[k] != 0u)
                                ? orig_temporal_gks[k]
                                : work_table.columns[key_specs[k].col_idx];
                        out_key_cols.push_back(GatherRepOrEmptyCol(
                            src_col, d_rep_row_ids, res_desc.out_num_groups, state.device_id));
                    }
                    if (defer_having) deferred_having_opt->applied = true;
                }
            }
            if (!vt_unsupported) break;
        }
    } catch (const FlatVarcharOverflowException &) {
        if (deferred_having_opt) deferred_having_opt->applied = false;
        work_table = DeviceTable(); d_rep_row_ids.Reset(); out_key_cols.clear(); out_agg_cols.clear();
        std::vector<const ExecNode *> no_projs; DeviceTable cout;
        if (input.row_count > kOverflowRetryMinMorselRows &&
            ExecuteChunkedVarcharAggWithLimitOpts(state, agg_node, phys_plan, no_projs, input, override_opts, cout)) {
            if (captured_work_out) captured_work_out->valid = false;
            return cout;
        }
        throw;
    }

    DeviceTable out;
    out.row_count = res_desc.out_num_groups; out.device_id = state.device_id;
    out.bindings = agg_node.output_bindings; out.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < out_key_cols.size(); ++k) {
        DeviceColumn kcol = std::move(out_key_cols[k]);
        if (k < lifted_dict_restore.size() && lifted_dict_restore[k].active) {
            const bool emit_d = (k < 64u) && ((agg_node.opt_dict_output_mask & (1ULL << k)) != 0ULL);
            kcol = emit_d ? WrapLiftedDictKeyAsTransientDictOnGpu(state, std::move(kcol), lifted_dict_restore[k], res_desc.out_num_groups)
                          : RestoreLiftedDictKeyColumnOnGpu(state, std::move(kcol), lifted_dict_restore[k], res_desc.out_num_groups);
        } else if (norm_temporal_gks && k < is_temporal_gk.size() && is_temporal_gk[k] != 0u &&
                   k < agg_node.output_types.size() && kcol.logical_type != agg_node.output_types[k]) {
            kcol = CastColumnOnGpu(state, kcol, agg_node.output_types[k]);
        }
        out.columns.push_back(std::move(kcol));
    }
    if (!synthetic_count) {
        if (!aggs_finalized) FinalizeAggColsInPlace(state, agg_node, items, typed_avgs, out.row_count, out_agg_cols);
        for (size_t a = 0u; a < num_aggs; ++a) out.columns.push_back(std::move(out_agg_cols[a]));
    }
    if (defer_dict_topk) {
        out = ApplyDeferredDictTopKOnGpu(state, std::move(out), agg_node, eff_opts, num_keys, num_aggs);
    }
    if (captured_work_out) {
        if (any_val_transform || any_dict_lifted_key || norm_temporal_gks || single_pass_cp != nullptr) captured_work_out->valid = false;
        else { captured_work_out->work_table = std::move(work_table); captured_work_out->items = std::move(items); captured_work_out->valid = true; }
    }
    return out;
}

} // namespace

namespace agg_sink_detail {

uint64_t ComputeEffectiveRowCount(ExecRuntimeState &state, DeviceTable &tbl) {
    if (!tbl.has_filter_bitmask) return tbl.row_count;
    if (tbl.has_filter_surviving_count && tbl.filter_surviving_count <= tbl.row_count) return tbl.filter_surviving_count;
    uint64_t surv = tbl.row_count;
    if (CountBitmaskSetBitsOnGpu(state, tbl.filter_bitmask, tbl.row_count, surv)) {
        tbl.has_filter_surviving_count = true; tbl.filter_surviving_count = surv; return surv;
    }
    return tbl.row_count;
}

} // namespace agg_sink_detail

GpuAggSink::GpuAggSink(ExecRuntimeState &state, const ExecNode &agg_node,
                       const PhysicalNodePlan &phys_plan, DeviceId device_id,
                       TenzzaStream stream, const GroupedAggExecOptions *override_opts,
                       AqeRuntimeDriver *aqe_driver_opt, int partition_depth,
                       agg_sink_detail::DeferredHavingPlan *deferred_having_opt)
    : state_(state), agg_node_(agg_node), phys_plan_(phys_plan), device_id_(device_id),
      stream_(stream), override_opts_(override_opts), aqe_driver_opt_(aqe_driver_opt),
      deferred_having_opt_(deferred_having_opt), partition_depth_(partition_depth), total_rows_seen_(0ULL),
      morsels_consumed_(0u), last_stream_slot_(0u), publish_buffer_id_(0u), publish_ref_count_(0u),
      decomposable_checked_(false), decomposable_ready_(false), has_whole_table_result_(false),
      partial_rows_accum_(0ULL), aqe_decision_(), tiny_fixed_domain_active_(false) {}

GpuAggSink::~GpuAggSink() {}

AggOperatorDescriptor GpuAggSink::Describe(const ExecNode &node, const PhysicalNodePlan *plan_opt) {
    const PhysicalNodePlan &p = (plan_opt != nullptr) ? *plan_opt : node.phys_plan;
    AggOperatorDescriptor desc;
    desc.dispatch = p.agg_dispatch; desc.strategy = p.agg_strategy;
    desc.aot_gate_class = p.aot_gate_class; desc.data_feature_trust = p.data_feature_trust;
    desc.supports_aqe = !node.groups.empty(); return desc;
}

AqeBreakerObservation GpuAggSink::ObserveRuntime(const DeviceTable &input, uint64_t live_hr, uint64_t slot_bytes, uint64_t dom_cap) const {
    const uint64_t obs_r = (input.has_filter_bitmask && input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) ? input.filter_surviving_count : input.row_count;
    const uint64_t br = std::min<uint64_t>(obs_r, dom_cap);
    const bool hr_known = agg_sink_detail::IsHeadroomKnown(live_hr);
    const uint64_t obs_free = hr_known ? std::max<uint64_t>(live_hr, 1ULL) : 0ULL;
    AqeBreakerObservation obs; obs.base.breaker_id = phys_plan_.pipeline_stage_id;
    obs.base.actual_rows = br; obs.base.actual_bytes = agg_sink_detail::SaturatingMulU64(br, slot_bytes);
    obs.base.live_vram_headroom_bytes = obs_free; obs.live_free_vram_bytes = hr_known ? obs_free : live_hr;
    obs.is_measured_actual = false; obs.current_agg_strategy = aqe_decision_.effective_strategy;
    if (agg_node_.est_stats.populated) {
        obs.table_hash = agg_node_.est_stats.source_table_hash;
        obs.committed_epoch = agg_node_.est_stats.source_committed_epoch;
        obs.stage_fingerprint = agg_node_.est_stats.stage_fingerprint;
    }
    return obs;
}

bool GpuAggSink::ApplyAqeReplan(const AqeReplanOutcome &outcome) {
    if (!outcome.agg_strategy_changed || !IsStrategyAllowedByPolicy(phys_plan_.aqe_fallback, outcome.target_agg_strategy)) return false;
    const bool is_part_target = (outcome.target_agg_strategy == AggStrategy::HashGroupedPartitioned ||
                                 outcome.target_agg_strategy == AggStrategy::ChunkedVarcharGrouped);
    if (tiny_fixed_domain_active_ && is_part_target) return false;
    aqe_decision_.effective_strategy = outcome.target_agg_strategy; aqe_decision_.aqe_replan_applied = true;
    if (is_part_target) {
        aqe_decision_.selected_variant_hint = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED; aqe_decision_.use_radix_partition = true;
    } else if (outcome.target_agg_strategy == AggStrategy::HashGroupedGlobal && agg_sink_detail::IsAggTier1Base(state_, &phys_plan_)) {
        aqe_decision_.selected_variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    }
    return true;
}

AggAqeBreakerDecision GpuAggSink::SelectNextMode(const DeviceTable &input, uint64_t dom_or_meas_ndv, bool has_limit, bool any_varchar_key, bool is_tier1, int32_t cur_vhint) {
    const uint64_t obs_r = (input.has_filter_bitmask && input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) ? input.filter_surviving_count : input.row_count;
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state_.device_id), dom_cap = ComputeFixedKeyTypeDomainCap(agg_node_, obs_r);
    tiny_fixed_domain_active_ = (!any_varchar_key && dom_cap <= 65536ULL);
    const uint64_t bounded_r = std::min<uint64_t>(obs_r, dom_cap), slot_b = MeasureAggSlotBytes(agg_node_, any_varchar_key);
    const uint64_t eff_g = tiny_fixed_domain_active_ ? bounded_r : ((dom_or_meas_ndv > 0ULL) ? std::min<uint64_t>(dom_or_meas_ndv, bounded_r) : bounded_r);
    const uint64_t ht_b = agg_sink_detail::SaturatingMulU64(eff_g, slot_b);
    aqe_decision_ = AggAqeBreakerDecision();
    aqe_decision_.observed_rows = obs_r; aqe_decision_.estimated_ht_bytes = ht_b; aqe_decision_.live_headroom_bytes = live_hr;
    aqe_decision_.effective_strategy = phys_plan_.agg_strategy; aqe_decision_.selected_variant_hint = cur_vhint;
    aqe_decision_.use_radix_partition = (cur_vhint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED);
    if (agg_node_.groups.empty() || !state_.forced_variant.empty() || (!is_tier1 && has_limit)) return aqe_decision_;
    const AqeFallbackPolicy &policy = phys_plan_.aqe_fallback;
    const bool hr_known = agg_sink_detail::IsHeadroomKnown(live_hr);
    const bool mem_part = hr_known && !tiny_fixed_domain_active_ &&
                          (live_hr == 0ULL || ht_b > live_hr / 2ULL ||
                           (live_hr < plan::MemoryBoundedPolicy::kTightHeadroom4GiB && any_varchar_key && obs_r >= 65536ULL && ht_b > live_hr / 4ULL));
    if (aqe_decision_.effective_strategy == AggStrategy::HashGroupedPartitioned && !tiny_fixed_domain_active_ && mem_part) {
        aqe_decision_.selected_variant_hint = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        aqe_decision_.use_radix_partition = true;
    }
    const bool can_part = policy.allow_hash_partition_fallback && IsStrategyAllowedByPolicy(policy, AggStrategy::HashGroupedPartitioned);
    if (aqe_driver_opt_ != nullptr) {
        AqeBreakerObservation obs = ObserveRuntime(input, live_hr, slot_b, dom_cap); obs.base.actual_bytes = ht_b;
        const bool can_part_driver = policy.allow_hash_partition_fallback && AqeRuntimeDriver::IsAggStrategyAuthorized(policy, AggStrategy::HashGroupedPartitioned);
        if (can_part_driver && mem_part && aqe_decision_.effective_strategy != AggStrategy::HashGroupedPartitioned) {
            obs.has_proposed_agg_strategy = true; obs.proposed_agg_strategy = AggStrategy::HashGroupedPartitioned;
        }
        PipelineBreaker br; br.breaker_id = br.producer_stage_id = phys_plan_.pipeline_stage_id; br.kind = PipelineBreakerKind::HashAggregate;
        br.estimated_rows = bounded_r; br.estimated_bytes = ht_b; br.aqe_checkpoint_enabled = true;
        AqeReplanOutcome aqe_out; (void)aqe_driver_opt_->EvaluateBreakerReplan(br, policy, obs, aqe_out); (void)ApplyAqeReplan(aqe_out);
    } else if (can_part && !tiny_fixed_domain_active_ && !aqe_decision_.use_radix_partition && aqe_decision_.effective_strategy != AggStrategy::HashGroupedPartitioned) {
        const AqeAggModeDecision mode = AqeRuntimeDriver::SelectAqeAggMode(eff_g, slot_b, live_hr, false, 0ULL, phys_plan_.pipeline_stage_id, nullptr);
        if (mem_part || mode.use_radix_partition) {
            aqe_decision_.effective_strategy = AggStrategy::HashGroupedPartitioned; aqe_decision_.selected_variant_hint = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
            aqe_decision_.use_radix_partition = aqe_decision_.aqe_replan_applied = true;
            EmitAggAqeTrigger(state_.profiler, phys_plan_.pipeline_stage_id, AggStrategyLabelLocal(phys_plan_.agg_strategy), "HashGroupedPartitioned", bounded_r, "measured_headroom_partition_switch");
        }
    }
    return aqe_decision_;
}

void GpuAggSink::EnsureDecomposableChecked() {
    if (!decomposable_checked_) { decomposable_checked_ = true; InitDecomposablePlanIfEligible(); }
}

bool GpuAggSink::CanDecomposeRollingMerge() {
    EnsureDecomposableChecked(); return decomposable_ready_;
}

void GpuAggSink::InitDecomposablePlanIfEligible() {
    decomposable_ready_ = false; decomp_specs_.clear(); merge_cast_i64_.clear();
    if (agg_node_.kind != ExecNodeKind::AGGREGATE || agg_node_.has_extended_aggs ||
        agg_node_.has_grouping_sets || agg_node_.groups.size() > TENZZA_AGG_MAX_KEYS ||
        agg_node_.expressions.size() > TENZZA_AGG_MAX_AGGS ||
        agg_node_.children.size() != 1u || !agg_node_.children[0]) return;
    for (size_t k = 0u; k < agg_node_.groups.size(); ++k) {
        if (!agg_node_.groups[k] || agg_node_.groups[k]->IsVolatile() || agg_node_.groups[k]->HasSubquery()) return;
    }
    std::vector<DecompAggSpec> specs; specs.reserve(agg_node_.expressions.size());
    for (size_t a = 0u; a < agg_node_.expressions.size(); ++a) {
        if (!agg_node_.expressions[a] || agg_node_.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return;
        const auto &ba = agg_node_.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || (ba.order_bys && !ba.order_bys->orders.empty()) ||
            ba.IsVolatile() || ba.HasSubquery() ||
            (ba.filter && (ba.filter->IsVolatile() || ba.filter->HasSubquery()))) return;
        const std::string c = CanonicalFuncName(ba);
        DecompAggSpec sp;
        if (c == "count_star" || c == "count") sp.kind = DECOMP_COUNT;
        else if (c == "sum" || c == "sum_no_overflow") sp.kind = DECOMP_SUM;
        else if (c == "min") sp.kind = DECOMP_MIN;
        else if (c == "max") sp.kind = DECOMP_MAX;
        else if (c == "avg" && ba.children.size() == 1u && ba.children[0] &&
                 ba.return_type.id() == LogicalTypeId::DOUBLE) sp.kind = DECOMP_AVG;
        else return;
        specs.push_back(sp);
    }

    size_t need_pexprs = 0u;
    for (size_t a = 0u; a < specs.size(); ++a) need_pexprs += (specs[a].kind == DECOMP_AVG) ? 2u : 1u;
    if (need_pexprs > TENZZA_AGG_MAX_AGGS) return;

    partial_agg_node_.reset(new ExecNode()); merge_agg_node_.reset(new ExecNode());
    auto init_node = [&](ExecNode &n) {
        n.kind = ExecNodeKind::AGGREGATE; n.original_type = agg_node_.original_type;
        n.group_index = agg_node_.group_index; n.aggregate_index = agg_node_.aggregate_index; n.phys_plan = phys_plan_;
        n.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
        if (n.phys_plan.agg_strategy == AggStrategy::TwoStageCompressed) {
            n.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        }
        n.phys_plan.prebuilt_case_enum_plan.reset(); n.phys_plan.prebuilt_fd_stripped_plan.reset();
        n.phys_plan.prebuilt_scalar_dict_plan.reset();
        n.phys_plan.prebuilt_composite_distinct_plan.reset();
    };
    init_node(*partial_agg_node_); init_node(*merge_agg_node_);
    partial_agg_node_->has_agg_filters = agg_node_.has_agg_filters;
    const size_t nk = agg_node_.groups.size(), na = agg_node_.expressions.size();
    for (size_t k = 0u; k < nk; ++k) {
        partial_agg_node_->groups.push_back(agg_node_.groups[k]->Copy());
        partial_agg_node_->output_types.push_back(agg_node_.output_types[k]);
        partial_agg_node_->output_bindings.push_back(agg_node_.output_bindings[k]);
        merge_agg_node_->groups.push_back(make_uniq<BoundReferenceExpression>(agg_node_.output_types[k], k));
        merge_agg_node_->output_types.push_back(agg_node_.output_types[k]);
        merge_agg_node_->output_bindings.push_back(agg_node_.output_bindings[k]);
    }
    size_t pcol = nk;
    auto push_pm = [&](unique_ptr<Expression> pe, const BoundAggregateExpression &orig,
                       const char *mfn, const LogicalType &part_rt, const LogicalType &merge_rt, uint8_t cast_i64) {
        partial_agg_node_->expressions.push_back(std::move(pe));
        partial_agg_node_->output_types.push_back(part_rt);
        partial_agg_node_->output_bindings.push_back(ColumnBinding(999900u, pcol));
        merge_agg_node_->expressions.push_back(CloneMutatedAggExpr(orig, mfn, merge_rt, make_uniq<BoundReferenceExpression>(part_rt, pcol)));
        merge_agg_node_->output_types.push_back(merge_rt);
        merge_agg_node_->output_bindings.push_back(ColumnBinding(999900u, pcol));
        merge_cast_i64_.push_back(cast_i64);
        ++pcol;
    };
    for (size_t a = 0u; a < na; ++a) {
        const auto &ba = agg_node_.expressions[a]->Cast<BoundAggregateExpression>();
        specs[a].col_a = pcol;
        if (specs[a].kind == DECOMP_AVG) {
            specs[a].col_b = pcol + 1u;
            const auto &input_type = ba.children[0]->return_type;
            const bool exact_int = input_type.IsIntegral() && input_type.id() != LogicalTypeId::UHUGEINT;
            const LogicalType sum_lt = input_type.id() == LogicalTypeId::DECIMAL
                ? LogicalType::DECIMAL(38, DecimalType::GetScale(input_type))
                : (exact_int ? LogicalType::HUGEINT : LogicalType::DOUBLE);
            unique_ptr<Expression> cf = (sum_lt != LogicalType::DOUBLE || input_type == LogicalType::DOUBLE)
                                            ? ba.children[0]->Copy()
                                            : BoundCastExpression::AddCastToType(state_.exec_ctx.client, ba.children[0]->Copy(), LogicalType::DOUBLE);
            push_pm(CloneMutatedAggExpr(ba, "sum", sum_lt, std::move(cf), false), ba, "sum", sum_lt, sum_lt, 0u);
            push_pm(CloneMutatedAggExpr(ba, "count", LogicalType::BIGINT, ba.children[0]->Copy(), false), ba, "sum", LogicalType::BIGINT, LogicalType::HUGEINT, 1u);
        } else {
            specs[a].col_b = pcol;
            const bool is_cnt = (specs[a].kind == DECOMP_COUNT);
            const char *mfn = (specs[a].kind == DECOMP_MIN) ? "min" : ((specs[a].kind == DECOMP_MAX) ? "max" : "sum");
            const LogicalType &prt = agg_node_.output_types[nk + a];
            push_pm(agg_node_.expressions[a]->Copy(), ba, mfn, prt, is_cnt ? LogicalType::HUGEINT : prt, is_cnt ? 1u : 0u);
        }
    }
    decomp_specs_ = std::move(specs); decomposable_ready_ = true;
}

DeviceTable GpuAggSink::MergePartialTables(std::vector<DeviceTable> &partials) {
    DeviceTable cat = ConcatDeviceTablesOnGpu(state_, partials, partial_agg_node_->output_types,
                                              partial_agg_node_->output_bindings);
    partials.clear();
    GpuAggSink ms(state_, *merge_agg_node_, phys_plan_, device_id_, stream_, nullptr, nullptr, partition_depth_ + 1);
    DeviceTable m = ms.ExecuteSingleShotCore(std::move(cat), nullptr);
    const size_t nk = agg_node_.groups.size();
    for (size_t i = 0u; i < merge_cast_i64_.size() && (nk + i) < m.columns.size(); ++i) {
        if (merge_cast_i64_[i]) m.columns[nk + i] = CastColumnOnGpu(state_, m.columns[nk + i], LogicalType::BIGINT);
    }
    m.bindings = partial_agg_node_->output_bindings;
    return m;
}

void GpuAggSink::ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot,
                               GpuMorsel &&morsel) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot;
    if (morsel.row_count == 0ULL) return;
    const bool is_single_resident = morsel.is_single_resident_morsel;
    const vector<ColumnBinding> &fallback_bindings =
        (agg_node_.children.empty() || !agg_node_.children[0])
            ? agg_node_.output_bindings : agg_node_.children[0]->output_bindings;
    DeviceTable tbl = ConvertMorselToDeviceTable(std::move(morsel), device_id, &fallback_bindings);
    ConsumeDeviceTableMorsel(device_id, stream, stream_slot, std::move(tbl), is_single_resident);
}

void GpuAggSink::ConsumeDeviceTableMorsel(DeviceId device_id, TenzzaStream stream,
                                          uint32_t stream_slot, DeviceTable &&morsel,
                                          bool is_whole_table) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot;
    if (morsel.row_count == 0ULL) return;
    ++morsels_consumed_;
    total_rows_seen_ += morsel.row_count;
    if (is_whole_table && morsels_consumed_ == 1u && partial_tables_.empty()) {
        whole_table_result_ = ExecuteSingleShotCore(std::move(morsel), nullptr);
        has_whole_table_result_ = true;
        return;
    }
    EnsureDecomposableChecked();
    if (!decomposable_ready_) { partial_tables_.push_back(std::move(morsel)); return; }

    auto run_partial = [&](DeviceTable &slice_tbl) {
        GpuAggSink ps(state_, *partial_agg_node_, phys_plan_, device_id_, stream_, nullptr, nullptr, partition_depth_ + 1);
        DeviceTable pt = ps.ExecuteSingleShotCore(std::move(slice_tbl), nullptr);
        if (pt.row_count > 0ULL) { partial_rows_accum_ += pt.row_count; partial_tables_.push_back(std::move(pt)); }
    };
    try {
        DeviceTable sh = ShareTable(morsel);
        run_partial(sh);
    } catch (const FlatVarcharOverflowException &) {
        if (!phys_plan_.aqe_fallback.allow_morsel_chunking || morsel.row_count <= kOverflowRetryMinMorselRows) throw;
        uint64_t sub_rows = std::max<uint64_t>(kOverflowRetryMinMorselRows, morsel.row_count / 2ULL), pos = 0ULL;
        while (pos < morsel.row_count) {
            CheckQueryCancelled(state_.exec_ctx.client);
            const uint64_t want = std::min<uint64_t>(sub_rows, morsel.row_count - pos);
            DeviceTable sub = SliceTable(morsel, pos, want, static_cast<int32_t>(device_id_));
            try { run_partial(sub); pos += want; }
            catch (const FlatVarcharOverflowException &) {
                if (sub_rows <= kOverflowRetryMinMorselRows) {
                    throw MakeVramBudgetExceededForAgg(device_id_, "GpuAggSink FlatVarcharOverflow after min-morsel halving");
                }
                sub_rows = std::max<uint64_t>(kOverflowRetryMinMorselRows, sub_rows / 2ULL);
            }
        }
    }
    const uint64_t mtrig = std::max<uint64_t>(262144ULL, phys_plan_.initial_morsel_rows);
    if (partial_tables_.size() >= kRollingMergeBatchCount ||
        (partial_tables_.size() >= 2u && partial_rows_accum_ >= mtrig)) {
        DeviceTable c = MergePartialTables(partial_tables_);
        partial_rows_accum_ = c.row_count; partial_tables_.push_back(std::move(c));
    }
}

void GpuAggSink::Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) {
    (void)FinalizeTable(device_id, stream, &registry, publish_buffer_id_, publish_ref_count_);
}

DeviceTable GpuAggSink::FinalizeTable(DeviceId device_id, TenzzaStream stream,
                                      PipelineBufferRegistry *registry_opt,
                                      uint32_t publish_buffer_id, uint32_t consumer_ref_count) {
    device_id_ = device_id; stream_ = stream;
    const int32_t dev_i32 = static_cast<int32_t>(device_id_);
    DeviceTable final_tbl;
    if (has_whole_table_result_) {
        final_tbl = std::move(whole_table_result_); has_whole_table_result_ = false;
    } else if (partial_tables_.empty()) {
        EnsureDecomposableChecked();
        const bool empty_out = !agg_node_.groups.empty() ||
                               (decomposable_ready_ && override_opts_ && override_opts_->has_limit &&
                                (override_opts_->limit_k == 0ULL || override_opts_->offset_m >= 1ULL));
        if (empty_out) {
            RecordEmptyGroupedAggVariant(state_, override_opts_);
            final_tbl = MakeEmptyTableFromSchema(agg_node_.output_types, agg_node_.output_bindings, dev_i32);
        } else {
            DeviceTable ein = MakeEmptyTableFromSchema(agg_node_.children[0]->output_types,
                                                       agg_node_.children[0]->output_bindings, dev_i32);
            final_tbl = ExecuteSingleShotCore(std::move(ein), nullptr);
        }
    } else if (!decomposable_ready_) {
        DeviceTable comb = (partial_tables_.size() == 1u)
                               ? std::move(partial_tables_[0])
                               : ConcatDeviceTablesOnGpu(state_, partial_tables_,
                                                         agg_node_.children[0]->output_types,
                                                         agg_node_.children[0]->output_bindings);
        partial_tables_.clear();
        final_tbl = ExecuteSingleShotCore(std::move(comb), nullptr);
    } else {
        const size_t nk = agg_node_.groups.size(), na = agg_node_.expressions.size();
        DeviceTable merged = (partial_tables_.size() == 1u) ? std::move(partial_tables_[0])
                                                            : MergePartialTables(partial_tables_);
        partial_tables_.clear();
        final_tbl.row_count = merged.row_count; final_tbl.device_id = dev_i32;
        final_tbl.bindings = agg_node_.output_bindings; final_tbl.columns.reserve(nk + na);
        for (size_t k = 0u; k < nk; ++k) final_tbl.columns.push_back(std::move(merged.columns[k]));
        for (size_t a = 0u; a < na; ++a) {
            final_tbl.columns.push_back(
                (decomp_specs_[a].kind == DECOMP_AVG)
                    ? agg_sink_detail::FinalizeMorselAvg(state_, merged.columns[decomp_specs_[a].col_a],
                          merged.columns[decomp_specs_[a].col_b], agg_node_.expressions[a]->Cast<BoundAggregateExpression>().children[0]->return_type)
                    : std::move(merged.columns[decomp_specs_[a].col_a]));
        }
        if (override_opts_ && override_opts_->has_limit) {
            final_tbl = ApplyDeferredDictTopKOnGpu(state_, std::move(final_tbl), agg_node_, *override_opts_, nk, na);
        }
    }
    if (partition_depth_ == 0 && !(override_opts_ && override_opts_->has_limit)) {
        RecordMeasuredAggBreakerStats(agg_node_, phys_plan_, aqe_driver_opt_,
                                      final_tbl.row_count, agg_sink_detail::SaturatingMulU64(final_tbl.row_count, 24ULL));
    }
    if (registry_opt && publish_buffer_id > 0u && consumer_ref_count > 0u) {
        std::vector<StreamScopedDeviceBuf> empty_bufs;
        registry_opt->Publish(publish_buffer_id, ShareTable(final_tbl), std::move(empty_bufs),
                              consumer_ref_count, device_id_, last_stream_slot_,
                              agg_sink_detail::SaturatingMulU64(final_tbl.row_count, 16ULL), nullptr);
    }
    return final_tbl;
}

DeviceTable GpuAggSink::RetDirectResult(DeviceTable &&t, bool clear_cap, CapturedAggWorkTable *cap_out) {
    if (clear_cap && cap_out) cap_out->valid = false;
    if (partition_depth_ == 0 && !(override_opts_ && override_opts_->has_limit)) {
        const uint64_t rec_g = (deferred_having_opt_ && deferred_having_opt_->applied)
                                   ? deferred_having_opt_->pre_having_groups : t.row_count;
        RecordMeasuredAggBreakerStats(agg_node_, phys_plan_, aqe_driver_opt_, rec_g, agg_sink_detail::SaturatingMulU64(rec_g, 24ULL));
    }
    return std::move(t);
}
DeviceTable GpuAggSink::RetEmptyResult(CapturedAggWorkTable *cap_out) {
    if (!agg_node_.groups.empty()) RecordEmptyGroupedAggVariant(state_, override_opts_);
    return RetDirectResult(MakeEmptyTableFromSchema(agg_node_.output_types, agg_node_.output_bindings, state_.device_id), false, cap_out);
}
DeviceTable GpuAggSink::ExecuteSingleShotCore(DeviceTable &&input_in, CapturedAggWorkTable *captured_work_out) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    return ExecuteSingleShotWithHints(state_, agg_node_, phys_plan_, override_opts_, this, partition_depth_, std::move(input_in), nullptr, captured_work_out, total_rows_seen_);
}
DeviceTable GpuAggSink::ExecuteStandardAggDirect(const GroupedAggExecOptions *eff_ov, CapturedAggWorkTable *cap_out, DeviceTable *precomp, const CompositeCountDistinctPlan *single_pass_comp_opt, bool direct_child_only) {
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state_, &phys_plan_), has_limit = (eff_ov && eff_ov->has_limit);
    SingleShotKeyHints hints;
    hints.single_pass_composite_plan = single_pass_comp_opt;
    if (precomp) { hints.from_precomputed_input = true; return RetDirectResult(ExecuteSingleShotWithHints(state_, agg_node_, phys_plan_, eff_ov, this, partition_depth_, std::move(*precomp), &hints, cap_out, total_rows_seen_), false, cap_out); }
    DeviceTable input, fast; bool prep_sp = false, empty_sp = false;
    if (single_pass_comp_opt != nullptr || direct_child_only) {
        ScopedActivePlanGuard g(state_, nullptr);
        input = ExecuteExecNode(state_, *agg_node_.children[0]);
    } else {
        {
            ScopedActivePlanGuard g(state_, nullptr);
            if (!is_tier1 && agg_node_.is_two_stage_gpu_agg && PrepareTwoStageGpuAggInput(state_, agg_node_, input)) prep_sp = true;
#ifdef TENZZA_PACKED_VARCHAR_130
            if (!is_tier1 && !prep_sp && PrepareFusedCondCaseAggInput(state_, agg_node_, input, hints.pre_eval_keys, hints.has_pre_eval_key, empty_sp)) prep_sp = true;
#endif
        }
        if (prep_sp) { if (empty_sp) return RetEmptyResult(cap_out); }
        else {
            std::vector<const ExecNode *> projs; const ExecNode *bchild = nullptr; agg_sink_detail::PeelProjectionsBelow(agg_node_, 4u, projs, bchild);
            PreparedDictLiftedAgg dp; bool dl_ok = false;
            if (!is_tier1 && bchild) { ScopedActivePlanGuard g(state_, nullptr); dl_ok = PrepareDictLiftedAggInput(state_, agg_node_, eff_ov, projs, bchild, input, dp); }
            if (dl_ok) { if (dp.empty_result) return RetEmptyResult(cap_out); hints.dict_lifted_input_slot_for_key = std::move(dp.lifted_input_slot_for_key); hints.dict_lifted_restore_for_key = std::move(dp.lifted_restore_for_key); }
            else if (bchild && IsAggregateEligibleForChunkedVarchar(agg_node_, projs, false, is_tier1)) {
                DeviceTable btbl; if (dp.has_base_table) btbl = std::move(dp.base_table); else { ScopedActivePlanGuard g(state_, nullptr); btbl = ExecuteExecNode(state_, *bchild); }
                EnsureHostTableUploadedToGpu(state_, btbl); if (btbl.row_count == 0ULL && !agg_node_.groups.empty()) return RetEmptyResult(cap_out);
                bool ret_dir = false; ProjectBaseOrChunkedVarcharAgg(state_, agg_node_, phys_plan_, projs, btbl, eff_ov, has_limit, true, cap_out, fast, input, ret_dir);
                if (ret_dir) return RetDirectResult(std::move(fast), false, cap_out);
            } else if (dp.has_base_table) { input = agg_sink_detail::ApplyProjChain(state_, projs, std::move(dp.base_table)); }
            else { ScopedActivePlanGuard g(state_, nullptr); input = ExecuteExecNode(state_, *agg_node_.children[0]); }
        }
    }
    const bool any_h = hints.single_pass_composite_plan != nullptr || !hints.pre_eval_keys.empty() || !hints.dict_lifted_input_slot_for_key.empty();
    return RetDirectResult(ExecuteSingleShotWithHints(state_, agg_node_, phys_plan_, eff_ov, this, partition_depth_, std::move(input), any_h ? &hints : nullptr, cap_out, total_rows_seen_, deferred_having_opt_), false, cap_out);
}
DeviceTable GpuAggSink::ExecuteStampedCompositeCountDistinctDirect(const GroupedAggExecOptions *eff_ov, CapturedAggWorkTable *cap_out, DeviceTable *precomp) {
    if (phys_plan_.agg_dispatch != AggDispatchKind::CompositeCountDistinct) {
        throw InternalException(
            "[OWNER:EXECUTOR_EXEC] Unstamped aggregate routed to CompositeCountDistinct");
    }
    const std::shared_ptr<const PrebuiltCompositeCountDistinctPlan> bundle =
        GetPrebuiltCompositeCountDistinctPlan(phys_plan_);
    if (!bundle) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped CompositeCountDistinct missing prebuilt_composite_distinct_plan");
    }
    if (agg_node_.has_grouping_sets || agg_node_.has_extended_aggs ||
        agg_node_.is_two_stage_gpu_agg || agg_node_.expressions.empty() ||
        (precomp == nullptr && (agg_node_.children.size() != 1u || !agg_node_.children[0]))) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped CompositeCountDistinct invalid aggregate shape");
    }

    auto run_prebound_ordinary = [&]() -> DeviceTable {
        switch (bundle->ordinary_dispatch) {
        case AggDispatchKind::StandardAgg:
            return ExecuteStandardAggDirect(eff_ov, cap_out, precomp, nullptr, true);
        case AggDispatchKind::ExtendedOrGroupingSets: {
            if (!agg_node_.has_grouping_sets && NodeHasM4GeneralAggregates(agg_node_)) {
                ScopedActivePlanGuard g(state_, nullptr);
                DeviceTable out = ExecuteM4GeneralAggregateNode(state_, agg_node_, precomp);
                if (eff_ov && eff_ov->has_limit && !agg_sink_detail::IsAggTier1Base(state_, &phys_plan_)) {
                    out = ApplyDeferredDictTopKOnGpu(state_, std::move(out), agg_node_, *eff_ov,
                                                     agg_node_.groups.size(), agg_node_.expressions.size());
                }
                return RetDirectResult(std::move(out), true, cap_out);
            }
            DeviceTable fast;
            {
                ScopedActivePlanGuard g(state_, nullptr);
                if (!ExecuteExtendedOrGroupingSetsAggregate(state_, agg_node_, fast, precomp)) {
                    throw NotImplementedException(
                        "[OWNER:PLAN_ADMIT] Unsupported grouped aggregate contract");
                }
            }
            if (eff_ov && eff_ov->has_limit && !agg_sink_detail::IsAggTier1Base(state_, &phys_plan_)) {
                fast = ApplyDeferredDictTopKOnGpu(state_, std::move(fast), agg_node_, *eff_ov,
                                                  agg_node_.groups.size(), agg_node_.expressions.size());
            }
            return RetDirectResult(std::move(fast), true, cap_out);
        }
        default:
            throw InternalException(
                "[OWNER:PLANNER_LOWER] Stamped CompositeCountDistinct invalid prebound ordinary_dispatch");
        }
    };

    const CompositeCountDistinctPlan *cp =
        (precomp != nullptr) ? bundle->precomputed.get() : bundle->direct.get();
    if (cp == nullptr) {
        if (precomp == nullptr) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] Stamped CompositeCountDistinct missing bound direct variant");
        }
        if (!state_.forced_variant.empty() && bundle->direct != nullptr &&
            bundle->direct->requires_key_normalization) {
            throw NotImplementedException(
                "INELIGIBLE_FORCED_VARIANT: '" + state_.forced_variant +
                "' cannot bypass mandatory temporal composite key normalization");
        }
        return run_prebound_ordinary();
    }
    if (!state_.forced_variant.empty()) {
        if (!cp->requires_key_normalization) {
            throw InternalException(
                "[OWNER:OPTIMIZER_ROUTE] Stamped optional CompositeCountDistinct conflicts with forced_variant=%s",
                state_.forced_variant);
        }
        const ExecutionTier eff_tier =
            agg_sink_detail::IsAggTier1Base(state_, &phys_plan_)
                ? ExecutionTier::Tier1Base
                : ExecutionTier::Tier2Spec;
        std::string inelig_reason;
        if (!IsForcedVariantCompatibleWithMandatoryComposite(
                agg_node_, *cp, eff_tier, state_.forced_variant, &inelig_reason)) {
            throw NotImplementedException(inelig_reason);
        }
    }
    const bool is_packed = (cp->mode == CompositeCountDistinctMode::PackedTwoFieldSinglePass);
    const bool is_norm_dense = (cp->mode == CompositeCountDistinctMode::NormalizedDenseIdSinglePass);
    const bool is_norm_struct_expr =
        is_norm_dense &&
        (cp->eval_struct_expr || cp->comp_via_proj || cp->normalized_comp_indices.size() > 1u);
    if (cp->comp_idx >= agg_node_.expressions.size() ||
        (is_norm_dense && cp->normalized_comp_indices.empty()) ||
        (!is_norm_struct_expr && cp->comp_fields.size() < 2u)) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped CompositeCountDistinct invalid composite slot");
    }
    if (is_norm_dense) {
        for (size_t i = 0u; i < cp->normalized_comp_indices.size(); ++i) {
            const size_t idx = cp->normalized_comp_indices[i];
            if (idx >= agg_node_.expressions.size() ||
                (i > 0u && idx <= cp->normalized_comp_indices[i - 1u])) {
                throw InternalException(
                    "[OWNER:PLANNER_LOWER] Stamped NormalizedDenseIdSinglePass invalid index list");
            }
            if (is_norm_struct_expr) {
                const Expression *ae = agg_node_.expressions[idx].get();
                if (!ae || ae->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                    throw InternalException(
                        "[OWNER:PLANNER_LOWER] Stamped NormalizedDenseIdSinglePass non-aggregate slot");
                }
                const auto &ba = ae->Cast<BoundAggregateExpression>();
                if (ba.children.size() != 1u || !ba.children[0] ||
                    ba.children[0]->return_type.id() != LogicalTypeId::STRUCT) {
                    throw InternalException(
                        "[OWNER:PLANNER_LOWER] Stamped NormalizedDenseIdSinglePass requires STRUCT child");
                }
            }
        }
    }
    if (is_packed || is_norm_dense) {
        if (is_packed &&
            (cp->comp_via_proj || cp->eval_struct_expr || cp->comp_fields.size() != 2u ||
             !cp->pack_with_null_bits ||
             (cp->pack_bits0 != 16u && cp->pack_bits0 != 32u) ||
             (cp->pack_bits1 != 16u && cp->pack_bits1 != 32u) ||
             static_cast<uint32_t>(cp->pack_bits0) + 1u + static_cast<uint32_t>(cp->pack_bits1) + 1u > 64u)) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] Stamped PackedTwoFieldSinglePass invalid bit-pack layout");
        }
        if ((override_opts_ != nullptr || cap_out != nullptr) &&
            bundle->ordinary_dispatch == AggDispatchKind::ExtendedOrGroupingSets) {
            if (!state_.forced_variant.empty() && cp->requires_key_normalization) {
                throw NotImplementedException(
                    "INELIGIBLE_FORCED_VARIANT: '" + state_.forced_variant +
                    "' cannot bypass mandatory temporal composite key normalization");
            }
            return run_prebound_ordinary();
        }
        return ExecuteStandardAggDirect(eff_ov, cap_out, precomp, cp, true);
    }
    if (override_opts_ != nullptr || cap_out != nullptr) {
        if (!state_.forced_variant.empty() && cp->requires_key_normalization) {
            throw NotImplementedException(
                "INELIGIBLE_FORCED_VARIANT: '" + state_.forced_variant +
                "' cannot bypass mandatory temporal composite key normalization");
        }
        return run_prebound_ordinary();
    }
    DeviceTable res = ExecuteStampedCompositeCountDistinctAgg(state_, agg_node_, *cp, precomp);
    return RetDirectResult(std::move(res), true, cap_out);
}
namespace {
const PrebuiltCaseEnumAggPlan *ResolvePrebuiltCaseEnum(const PhysicalNodePlan &phys_plan, bool has_precomp) {
    const std::shared_ptr<const PrebuiltCaseEnumAggPlan> ce = GetPrebuiltCaseEnumAggPlan(phys_plan);
    if (!ce) return nullptr;
    if (!has_precomp || !ce->requires_uncomputed_child) return ce.get();
    return ce->direct_only_for_precomp.get();
}
const FdStrippedAggPlan *ResolvePrebuiltFdStrip(const PhysicalNodePlan &phys_plan, bool pruned) {
    const std::shared_ptr<const PrebuiltFdStrippedAggPlan> fd = GetPrebuiltFdStrippedAggPlan(phys_plan);
    if (!fd) return nullptr;
    return pruned ? fd->pruned.get() : fd->unpruned.get();
}
AggDispatchKind ResolveAggDispatch(ExecRuntimeState &state, const ExecNode &agg_node, const PhysicalNodePlan &phys_plan,
                                   const GroupedAggExecOptions *orig_opts, CapturedAggWorkTable *cap_out, DeviceTable *precomp,
                                   bool is_tier1, bool no_sec_tb) {
    const bool has_fv = !state.forced_variant.empty(), has_lim = (orig_opts && orig_opts->has_limit);
    const bool mandatory_ext = (!agg_node.has_grouping_sets && NodeHasM4GeneralAggregates(agg_node)) || agg_node.has_extended_aggs || agg_node.has_grouping_sets;
    const bool pure_tzdb_cs = !precomp && !has_lim && ast_analysis::IsAllCountStarAggNode(agg_node, true) && agg_node.children[0]->kind == ExecNodeKind::SEQ_SCAN && agg_node.children[0]->expressions.empty();
    if (phys_plan.agg_dispatch == AggDispatchKind::CompositeCountDistinct) {
        return AggDispatchKind::CompositeCountDistinct;
    }
    if (has_fv) {
        if (mandatory_ext || NeedsCustomDistinctAggExec(agg_node) || agg_node.groups.size() > TENZZA_AGG_MAX_KEYS) return AggDispatchKind::ExtendedOrGroupingSets;
        if (state.forced_variant == "agg.a0_tree_rle") {
            if (!is_tier1 && !precomp && !has_lim && ast_analysis::IsAllCountStarAggNode(agg_node, false))
                return pure_tzdb_cs ? AggDispatchKind::TzdbMetadataCountStar : AggDispatchKind::StoreFilteredCountStar;
            return (!is_tier1 && !precomp) ? AggDispatchKind::FusedExprAgg : AggDispatchKind::StandardAgg;
        }
        if (state.forced_variant == "agg.a4_global_hash" || state.forced_variant == "agg.a7_bloom_topk")
            return (!is_tier1 && !precomp) ? AggDispatchKind::FusedExprAgg : AggDispatchKind::StandardAgg;
        return AggDispatchKind::StandardAgg;
    }
    if (is_tier1) {
        if (mandatory_ext) return AggDispatchKind::ExtendedOrGroupingSets;
        if (NeedsCustomDistinctAggExec(agg_node) || agg_node.groups.size() > TENZZA_AGG_MAX_KEYS) return AggDispatchKind::ExtendedOrGroupingSets;
        if (!precomp && !has_lim && !cap_out && !agg_node.is_two_stage_gpu_agg && agg_node.groups.size() >= 2u && agg_node.expressions.size() >= 2u) return AggDispatchKind::ExtendedOrGroupingSets;
        return AggDispatchKind::StandardAgg;
    }
    if (phys_plan.agg_dispatch == AggDispatchKind::SubtreeMultiAgg) return AggDispatchKind::SubtreeMultiAgg;
    if (no_sec_tb && ResolvePrebuiltCaseEnum(phys_plan, precomp != nullptr) != nullptr) return AggDispatchKind::CaseEnumAgg;
    if (mandatory_ext) return AggDispatchKind::ExtendedOrGroupingSets;
    if (!precomp && !has_lim && (phys_plan.agg_dispatch == AggDispatchKind::TzdbMetadataCountStar || pure_tzdb_cs)) return AggDispatchKind::TzdbMetadataCountStar;
    const bool fd_pruned = has_lim || (orig_opts && orig_opts->min_group_count > 1ULL);
    if (!precomp && !agg_node.is_two_stage_gpu_agg && agg_node.groups.size() >= 2u && no_sec_tb &&
        ResolvePrebuiltFdStrip(phys_plan, fd_pruned) != nullptr) return AggDispatchKind::FdStrippedAgg;
    if (NeedsCustomDistinctAggExec(agg_node) || agg_node.groups.size() > TENZZA_AGG_MAX_KEYS) return AggDispatchKind::ExtendedOrGroupingSets;
    if (!precomp && !has_lim && (phys_plan.agg_dispatch == AggDispatchKind::StoreFilteredCountStar || ast_analysis::IsAllCountStarAggNode(agg_node, false))) return AggDispatchKind::StoreFilteredCountStar;
    if (!precomp && phys_plan.agg_dispatch == AggDispatchKind::DictLiftedAgg) return AggDispatchKind::DictLiftedAgg;
    if (phys_plan.agg_dispatch == AggDispatchKind::TopNAgg) return phys_plan.agg_dispatch;
    if (!precomp) return AggDispatchKind::FusedExprAgg;
    return AggDispatchKind::StandardAgg;
}
} // namespace

// Single exhaustive switch over plan::AggDispatchKind (zero Try* waterfall).
DeviceTable GpuAggSink::ExecuteDirectByDispatch(uint32_t tried_mask, const GroupedAggExecOptions *eff_ov, CapturedAggWorkTable *cap_out, DeviceTable *precomp) {
    (void)tried_mask;
    if (state_.forced_variant == "join.partitioned_zeromat" ||
        state_.forced_variant == "agg.a3_compressed_preagg" ||
        state_.forced_variant == "agg.l2_radix_bitmask_distinct" ||
        state_.forced_variant == "str.short_key128") {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant);
    }
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state_, &phys_plan_), has_lim = (override_opts_ && override_opts_->has_limit);
    const bool no_sec_tb = (!override_opts_ || (override_opts_->sec_tiebreak_flags & 0x01u) == 0u), has_fv = !state_.forced_variant.empty();
    const AggDispatchKind dispatch = ResolveAggDispatch(state_, agg_node_, phys_plan_, override_opts_, cap_out, precomp, is_tier1, no_sec_tb);
    const bool skip_fused_h = deferred_having_opt_ && ShouldBypassFusedForDeferredHaving(state_, agg_node_);
    DeviceTable fast;
    auto run_child = [&](const std::function<bool()> &fn) -> bool { ScopedActivePlanGuard g(state_, nullptr); return fn(); };
    switch (dispatch) {
    case AggDispatchKind::CaseEnumAgg: {
        const PrebuiltCaseEnumAggPlan *ce = ResolvePrebuiltCaseEnum(phys_plan_, precomp != nullptr);
        if (!ce) return ExecuteStandardAggDirect(eff_ov, cap_out, precomp);
        DeviceTable res = agg_sink_detail::ExecuteAggregateViaGpuAggSink(state_, ce->rewritten_agg, override_opts_, nullptr, precomp, partition_depth_);
        EnsureHostTableUploadedToGpu(state_, res);
        for (size_t k = 0u; k < ce->key_dicts.size() && k < res.columns.size(); ++k)
            if (ce->key_dicts[k].active) res.columns[k] = RemapCaseEnumKeyColumnToVarchar(state_, res.columns[k], ce->key_dicts[k].dict_vals, ce->key_dicts[k].orig_type);
        return RetDirectResult(std::move(res), true, cap_out);
    }
    case AggDispatchKind::ExtendedOrGroupingSets:
        if (!agg_node_.has_grouping_sets && NodeHasM4GeneralAggregates(agg_node_)) { ScopedActivePlanGuard g(state_, nullptr); return RetDirectResult(ExecuteM4GeneralAggregateNode(state_, agg_node_, precomp), true, cap_out); }
        if (agg_node_.has_extended_aggs || agg_node_.has_grouping_sets) {
            const bool brk = !agg_node_.children.empty() && IsPipelineBreakerAggChild(agg_node_.children[0].get());
            if (!is_tier1 && !precomp && !brk && IsPureCheckedWideSumAvgExtAggNode(agg_node_) && ExecuteFusedExprAggregate(state_, agg_node_, eff_ov, cap_out, fast)) return RetDirectResult(std::move(fast), false, cap_out);
            if (!run_child([&]() { return ExecuteExtendedOrGroupingSetsAggregate(state_, agg_node_, fast, precomp); })) throw NotImplementedException("[OWNER:PLAN_ADMIT] Unsupported grouped aggregate contract");
            return RetDirectResult(std::move(fast), true, cap_out);
        }
        if (run_child([&]() { return ExecuteExtendedOrGroupingSetsAggregate(state_, agg_node_, fast, precomp); })) return RetDirectResult(std::move(fast), false, cap_out);
        return ExecuteStandardAggDirect(eff_ov, cap_out, precomp);
    case AggDispatchKind::TzdbMetadataCountStar:
    case AggDispatchKind::StoreFilteredCountStar:
        if (!is_tier1 && !has_fv && !precomp && !has_lim && IsDisjunctiveCountStarCandidate(agg_node_) &&
            run_child([&]() { return ExecuteDisjunctiveInnerCountStarOnGpu(state_, agg_node_, fast); })) {
            return RetDirectResult(std::move(fast), true, cap_out);
        }
        if (ExecuteTzdbMetadataCountStar(state_, agg_node_, fast)) return RetDirectResult(std::move(fast), false, cap_out);
        if (ExecuteFusedExprAggregate(state_, agg_node_, eff_ov, cap_out, fast)) return RetDirectResult(std::move(fast), false, cap_out);
#ifdef TENZZA_PACKED_VARCHAR_130
        if (ExecuteStoreFilteredCountStar(state_, agg_node_, fast)) return RetDirectResult(std::move(fast), false, cap_out);
#endif
        return ExecuteStandardAggDirect(eff_ov, cap_out, nullptr);
    case AggDispatchKind::FdStrippedAgg:
        if (ExecuteAggregateWithStrippedGroupKeys(state_, agg_node_, override_opts_, cap_out, fast)) return RetDirectResult(std::move(fast), false, cap_out);
        return ExecuteStandardAggDirect(eff_ov, cap_out, precomp);
    case AggDispatchKind::CompositeCountDistinct:
        return ExecuteStampedCompositeCountDistinctDirect(eff_ov, cap_out, precomp);
    case AggDispatchKind::FusedExprAgg:
        if (!skip_fused_h && ExecuteFusedExprAggregate(state_, agg_node_, eff_ov, cap_out, fast)) return RetDirectResult(std::move(fast), false, cap_out);
        if (!deferred_having_opt_ && !has_lim && !cap_out && !has_fv && run_child([&]() { return ExecuteExtendedOrGroupingSetsAggregate(state_, agg_node_, fast); })) return RetDirectResult(std::move(fast), false, cap_out);
        return ExecuteStandardAggDirect(eff_ov, cap_out, nullptr);
    case AggDispatchKind::DictLiftedAgg:
        if (!precomp && !skip_fused_h && ExecuteFusedExprAggregate(state_, agg_node_, eff_ov, cap_out, fast)) return RetDirectResult(std::move(fast), false, cap_out);
        if (!deferred_having_opt_ && !has_lim && !cap_out && !has_fv && !precomp && run_child([&]() { return ExecuteExtendedOrGroupingSetsAggregate(state_, agg_node_, fast); })) return RetDirectResult(std::move(fast), false, cap_out);
        return ExecuteStandardAggDirect(eff_ov, cap_out, precomp);
    case AggDispatchKind::LocalDictPreAgg:
    case AggDispatchKind::StarJoinAgg:
    case AggDispatchKind::SubtreeMultiAgg:
    case AggDispatchKind::TopNAgg:
        if (!is_tier1 && !precomp && !skip_fused_h && ExecuteFusedExprAggregate(state_, agg_node_, eff_ov, cap_out, fast)) return RetDirectResult(std::move(fast), false, cap_out);
        return ExecuteStandardAggDirect(eff_ov, cap_out, precomp);
    case AggDispatchKind::MorselAgg:
    case AggDispatchKind::StandardAgg:
        return ExecuteStandardAggDirect(eff_ov, cap_out, precomp);
    }
    throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled AggDispatchKind in GpuAggSink");
}

DeviceTable GpuAggSink::ExecuteDirect(CapturedAggWorkTable *captured_work_out, DeviceTable *precomputed_input_or_null) {
    CheckQueryCancelled(state_.exec_ctx.client);
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    GroupedAggExecOptions aqe_override_opts;
    const GroupedAggExecOptions *eff_override = override_opts_;
    const uint64_t aqe_measured = MeasuredAqeGroupCount(agg_node_, phys_plan_);
    if (aqe_measured > 0ULL && !agg_node_.groups.empty() &&
        (!override_opts_ || override_opts_->estimated_ndv == 0ULL)) {
        if (override_opts_) aqe_override_opts = *override_opts_;
        aqe_override_opts.estimated_ndv = aqe_measured;
        eff_override = &aqe_override_opts;
    }
    return ExecuteDirectByDispatch(0u, eff_override, captured_work_out, precomputed_input_or_null);
}

namespace agg_sink_detail {

DeviceTable ExecuteAggregateViaGpuAggSink(ExecRuntimeState &state, const ExecNode &node,
                                          const GroupedAggExecOptions *override_opts,
                                          CapturedAggWorkTable *captured_work_out,
                                          DeviceTable *precomputed_input_or_null,
                                          int partition_depth) {
    ScopedActivePlanGuard plan_guard(state, &node.phys_plan);
    if (!precomputed_input_or_null && partition_depth == 0) {
        DeviceTable streamed_out;
        if (ExecuteStreamingMorselAggDirect(state, node, nullptr, override_opts, streamed_out)) {
            if (captured_work_out) captured_work_out->valid = false;
            return streamed_out;
        }
    }
    GpuAggSink sink(state, node, node.phys_plan, static_cast<DeviceId>(state.device_id),
                    state.active_stream, override_opts, nullptr, partition_depth);
    return sink.ExecuteDirect(captured_work_out, precomputed_input_or_null);
}

DeviceTable ExecuteAggregateNodeOnTableAtDepth(ExecRuntimeState &state, const ExecNode &node,
                                               DeviceTable input, int partition_depth) {
    return ExecuteAggregateViaGpuAggSink(state, node, nullptr, nullptr, &input, partition_depth);
}

bool ExecuteHavingDeferredKeyMatFilter(ExecRuntimeState &state, const ExecNode &fn, DeviceTable &out_table) {
    if (fn.kind != ExecNodeKind::FILTER || fn.children.size() != 1u || !fn.children[0] || fn.expressions.empty() || fn.has_qualify_topk) return false;
    const ExecNode *ch = fn.children[0].get();
    const ExecNode *mp = (ch->kind == ExecNodeKind::PROJECTION && ch->children.size() == 1u && ch->children[0] && ch->children[0]->kind == ExecNodeKind::AGGREGATE) ? ch : nullptr;
    const ExecNode *ac = mp ? mp->children[0].get() : (ch->kind == ExecNodeKind::AGGREGATE ? ch : nullptr);
    if (!ac || (state.dag_cte_cache && (state.dag_cte_cache->FindBinding(*ch) || state.dag_cte_cache->FindBinding(*ac)))) return false;
    const size_t nk = ac->groups.size(), na = ac->expressions.size();
    if (!nk || nk > TENZZA_AGG_MAX_KEYS || !na || na > TENZZA_AGG_MAX_AGGS || ac->output_bindings.size() != nk + na || ac->output_types.size() != nk + na ||
        ac->has_grouping_sets || ac->has_extended_aggs || NodeHasM4GeneralAggregates(*ac) || NeedsCustomDistinctAggExec(*ac) || ac->children.size() != 1u || !ac->children[0] ||
        ac->phys_plan.agg_dispatch == AggDispatchKind::CompositeCountDistinct || ac->phys_plan.agg_dispatch == AggDispatchKind::SubtreeMultiAgg ||
        ac->phys_plan.agg_dispatch == AggDispatchKind::ExtendedOrGroupingSets || (state.use_morsel_pipeline && !IsPipelineBreakerAggChild(ac->children[0].get()))) return false;
    bool any_v = false;
    for (size_t k = 0u; !any_v && k < nk; ++k) any_v = (ac->groups[k] && ac->groups[k]->return_type.id() == LogicalTypeId::VARCHAR);
    if (!any_v && (nk < 2u || !IsPipelineBreakerAggChild(ac->children[0].get()))) return false;
    if (mp) {
        if (mp->expressions.size() != mp->output_bindings.size() || mp->expressions.empty()) return false;
        for (size_t i = 0u; i < mp->expressions.size(); ++i) {
            size_t sl = 0u;
            if (!mp->expressions[i] || !IsBareColumnOrBoundRef(*mp->expressions[i]) ||
                !ResolveExprColSlot(*mp->expressions[i], ac->output_bindings, nk + na, sl) || mp->expressions[i]->return_type != ac->output_types[sl]) return false;
        }
    }
    const size_t fcols = mp ? mp->output_bindings.size() : (nk + na);
    for (size_t i = 0u; i < fn.projection_map.size(); ++i) if (fn.projection_map[i] >= fcols) return false;
    DeferredHavingPlan hp; hp.filter_plan = &fn.phys_plan; hp.composed_preds.reserve(fn.expressions.size());
    for (size_t i = 0u; i < fn.expressions.size(); ++i) {
        if (!fn.expressions[i]) return false;
        unique_ptr<Expression> cp = fn.expressions[i]->Copy(); size_t bud = 128u; std::unordered_set<size_t> slots;
        if ((mp && !ast_analysis::InlineSingleProjLayer(cp, *mp, nullptr, nullptr, nullptr, &bud, true)) || !cp || cp->IsVolatile() ||
            cp->HasSubquery() || ExprContainsErrorFunction(*cp) || !ast_analysis::CollectExprReferencedSlots(ac->output_bindings, nk + na, *cp, true, slots)) return false;
        for (auto it = slots.begin(); it != slots.end(); ++it) if (*it < nk) return false;
        hp.composed_preds.push_back(std::move(cp));
    }
    GroupedAggExecOptions opts; const uint64_t mc = ExtractHavingMinGroupCount(*ac, mp, fn.expressions); if (mc > 1ULL) opts.min_group_count = mc;
    DeviceTable in;
    { ScopedActivePlanGuard ag(state, &ac->phys_plan); ScopedGpuProfileNode ap(state.profiler, "AGGREGATE", *ac);
      GpuAggSink sink(state, *ac, ac->phys_plan, static_cast<DeviceId>(state.device_id), state.active_stream, (mc > 1ULL) ? &opts : nullptr, state.aqe_driver, 0, &hp);
      in = sink.ExecuteDirect(nullptr, nullptr); ap.SetRowsOut(in.row_count); }
    auto mk_empty = [&]() -> bool { out_table = MakeEmptyTableFromSchema(fn.output_types, fn.output_bindings, state.device_id); return true; };
    if (!in.row_count) return mk_empty();
    EnsureHostTableUploadedToGpu(state, in);
    ScopedStoreRefPinGuard in_pin(in, nullptr);
    if (in.has_filter_bitmask) { EnsureCompactedOnGpu(in, state.device_id); if (!in.row_count) return mk_empty(); }
    if (mp) { ScopedActivePlanGuard mg(state, &mp->phys_plan); ScopedGpuProfileNode pp(state.profiler, "PROJECTION", *mp); in = ApplyProjectionOnTable(state, *mp, in); pp.SetRowsOut(in.row_count); }
    if (!hp.applied) {
        DeviceBuffer d_ids; uint64_t surv = 0ULL; EvalHavingSurvIds(state, in, fn.expressions, d_ids, surv, "DeferredHavingFallback:select_nonzero");
        if (!surv) return mk_empty();
        if (surv < in.row_count) in = GatherTable(in, d_ids.As<int32_t>(), surv, false, state.device_id);
    }
    if (fn.projection_map.empty()) { in.bindings = fn.output_bindings; out_table = std::move(in); return true; }
    out_table = DeviceTable(); out_table.row_count = in.row_count; out_table.device_id = state.device_id; out_table.bindings = fn.output_bindings;
    out_table.columns.reserve(fn.projection_map.size());
    for (size_t i = 0u; i < fn.projection_map.size(); ++i) out_table.columns.push_back(ShareColumn(in.columns[fn.projection_map[i]]));
    return true;
}

namespace {

DeviceColumn ComputeAvgDivOnGpu(ExecRuntimeState &state, const DeviceColumn &sum_f64,
                                const DeviceColumn &cnt_i64) {
    DeviceColumn cnt_f64 = CastColumnOnGpu(state, cnt_i64, LogicalType::DOUBLE);
    fused_stage_op::ExprProgBuilder pb(2u, TENZZA_DTYPE_F64);
    const double dz = 0.0, d1 = 1.0;
    int64_t zb = 0LL, ob = 0LL;
    std::memcpy(&zb, &dz, 8u);
    std::memcpy(&ob, &d1, 8u);
    pb.Emit(TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    pb.Emit(TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_F64);
    pb.Emit(TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u, 0u, zb);
    pb.Emit(TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u, 0u, ob);
    pb.Emit(TENZZA_EOP_GREATER_THAN, 4u, 1u, 2u, 0u, TENZZA_DTYPE_BOOL);
    pb.Emit(TENZZA_EOP_CASE_WHEN, 5u, 4u, 1u, 3u, TENZZA_DTYPE_F64);
    pb.Emit(TENZZA_EOP_DIVIDE, 6u, 0u, 5u, 0u, TENZZA_DTYPE_F64);
    std::vector<const DeviceColumn *> ins = {&sum_f64, &cnt_f64};
    return RunCompiledProgramOnGpu(state, pb.prog, ins, LogicalType::DOUBLE);
}

DeviceColumn ComputeAvgI128DivExact(ExecRuntimeState &state, const DeviceColumn &sum_col,
                                    const DeviceColumn &cnt_col, uint8_t avg_mode,
                                    uint8_t dec_scale) {
    if (sum_col.dtype != TENZZA_DTYPE_I128 || cnt_col.dtype != TENZZA_DTYPE_I64 ||
        sum_col.row_count != cnt_col.row_count || dec_scale > 38u)
        throw InternalException("[OWNER:EXECUTOR_EXEC] Invalid integer AVG partial state");
    const double factor = dec_scale ? Hugeint::Cast<double>(Hugeint::POWERS_OF_TEN[dec_scale]) : 1.0;
    uint64_t scale_bits;
    std::memcpy(&scale_bits, &factor, sizeof(scale_bits));
    fused_stage_op::ExprProgBuilder pb(2u, TENZZA_DTYPE_F64, TENZZA_EXPR_PROG_FLAG_USES_INT128);
    pb.Col(0u, 0u, TENZZA_DTYPE_I128);
    pb.Col(1u, 1u, TENZZA_DTYPE_I64);
    pb.Emit(TENZZA_EOP_DECIMAL128_DIV, 2u, 0u, 1u, 0u, TENZZA_DTYPE_F64, 0u, avg_mode, 0LL, scale_bits);
    return RunCompiledProgramOnGpu(state, pb.prog, {&sum_col, &cnt_col}, LogicalType::DOUBLE,
                                   TENZZA_EXPR_VARIANT_E4_MICROTILE);
}

} // namespace

DeviceColumn FinalizeMorselAvg(ExecRuntimeState &state, const DeviceColumn &sum_col,
                               const DeviceColumn &cnt_col, const LogicalType &input_type) {
    if (sum_col.dtype == TENZZA_DTYPE_F64) return ComputeAvgDivOnGpu(state, sum_col, cnt_col);
    if (sum_col.dtype != TENZZA_DTYPE_I128 || sum_col.row_count != cnt_col.row_count)
        throw InternalException("[OWNER:EXECUTOR_EXEC] Invalid AVG partial state");
    const bool decimal = input_type.id() == LogicalTypeId::DECIMAL;
    const uint8_t scale = decimal ? DecimalType::GetScale(input_type) : 0u;
    const bool narrow = decimal ? DecimalType::GetWidth(input_type) <= 4u : input_type.id() == LogicalTypeId::SMALLINT;
    DeviceColumn count = cnt_col.dtype == TENZZA_DTYPE_I64 ? ShareColumn(cnt_col) : CastColumnOnGpu(state, cnt_col, LogicalType::BIGINT);
    return ComputeAvgI128DivExact(state, sum_col, count, narrow ? 2u : 1u, scale);
}

} // namespace agg_sink_detail

namespace ops_detail {

bool CountSingleVarcharDictExprFilter(ExecRuntimeState &, const DeviceColumn &, const Expression &,
                                      uint64_t &count_out) {
    count_out = 0ULL;
    return false;
}

DeviceTable ExecuteAggregateNodeImpl(ExecRuntimeState &state, const ExecNode &node,
                                     const GroupedAggExecOptions *override_opts,
                                     CapturedAggWorkTable *captured_work_out,
                                     DeviceTable *precomputed_input_or_null) {
    return agg_sink_detail::ExecuteAggregateViaGpuAggSink(
        state, node, override_opts, captured_work_out, precomputed_input_or_null, 0);
}

} // namespace ops_detail

DeviceTable ExecuteAggregateNode(ExecRuntimeState &state, const ExecNode &node) {
    return agg_sink_detail::ExecuteAggregateViaGpuAggSink(state, node, nullptr, nullptr, nullptr, 0);
}

DeviceTable ExecuteAggregateNodeOnTable(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable input) {
    return agg_sink_detail::ExecuteAggregateViaGpuAggSink(state, node, nullptr, nullptr, &input, 0);
}

} // namespace tenzza
} // namespace duckdb
