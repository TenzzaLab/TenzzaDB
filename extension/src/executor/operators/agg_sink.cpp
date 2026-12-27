// SPDX-License-Identifier: Apache-2.0
// Unified Push-Based GPU Aggregate Sink (`GpuAggSink`), shared aggregate utilities,
// and ScanFilterAgg / TopNAgg pipeline stages (Slice S-4D).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO mutable statics;
// ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "executor/operators/agg_sink.hpp"

#include "abi/nested_column_bridge.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/morsel_executor.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_dispatch_helpers.hpp"
#include "executor/ops_agg_e5_sip_helper.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "planner/column_type.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/gpu_cost_model.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

bool IsInsideChunkedVarcharAgg();
bool ShouldProactivelyChunkAggInput(const ExecNode &agg_node, const DeviceTable &input, bool is_tier1 = true);
bool IsDirectCompressedUngroupedDistinctFastPath(const ExecNode &agg_node, const DeviceTable &input, bool is_tier1);
bool TryExecuteChunkedVarcharAggWithLimitOpts(
    ExecRuntimeState &state, const ExecNode &agg_node,
    const std::vector<const ExecNode *> &proj_chain, const DeviceTable &base_table,
    const ops_detail::GroupedAggExecOptions *override_opts, DeviceTable &out_table);

namespace ops_detail {
bool TryRunL2RadixBitmaskAggWithRetry(ExecRuntimeState &state, const DeviceTable &work_table,
                                      const std::vector<TenzzaAggKeySpec> &key_specs,
                                      const std::vector<TenzzaAggSpec> &agg_specs,
                                      const std::vector<LogicalType> &out_agg_types,
                                      const std::vector<TenzzaDType> &out_agg_dtypes,
                                      const std::vector<uint64_t> &out_agg_varchar_caps,
                                      const std::vector<TenzzaBitmaskDistinctHint> &hints,
                                      const GroupedAggExecOptions &opts,
                                      DeviceBuffer &d_rep_row_ids_out,
                                      std::vector<DeviceColumn> &out_key_cols,
                                      std::vector<DeviceColumn> &out_agg_cols,
                                      TenzzaAggResultDesc &final_res);
bool TryPackShortStringKey128OnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                   const uint64_t *d_filter_bits_or_null,
                                   DeviceColumn &out_hi_col, DeviceColumn &out_lo_col);
} // namespace ops_detail

using namespace ops_detail;

namespace {

static const size_t kRollingMergeBatchCount = 8u;
static const uint64_t kOverflowRetryMinMorselRows = 65536ULL;

struct SingleShotKeyHints {
    std::vector<DeviceColumn> pre_eval_keys;
    std::vector<uint8_t> has_pre_eval_key;
    std::vector<int32_t> narrowed_input_slot_for_key;
    std::vector<std::string> narrowed_strftime_fmt_for_key;
    std::vector<int32_t> dict_lifted_input_slot_for_key;
    std::vector<LiftedDictKeyRestore> dict_lifted_restore_for_key;
    bool from_precomputed_input;
    SingleShotKeyHints() : from_precomputed_input(false) {}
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

struct ScopedAggActivePlanGuard {
    ExecRuntimeState &st;
    const PhysicalNodePlan *prev;
    ScopedAggActivePlanGuard(ExecRuntimeState &s, const PhysicalNodePlan *p)
        : st(s), prev(s.active_node_plan) {
        st.active_node_plan = p;
    }
    ~ScopedAggActivePlanGuard() { st.active_node_plan = prev; }
    ScopedAggActivePlanGuard(const ScopedAggActivePlanGuard &) = delete;
    ScopedAggActivePlanGuard &operator=(const ScopedAggActivePlanGuard &) = delete;
};

DeviceTable ApplyProjChain(ExecRuntimeState &state, const std::vector<const ExecNode *> &projs,
                           DeviceTable &&tbl) {
    DeviceTable cur = std::move(tbl);
    for (size_t p = projs.size(); p > 0u; --p) {
        ScopedAggActivePlanGuard proj_guard(state, &projs[p - 1u]->phys_plan);
        cur = ExecuteProjectionNodeWithInput(state, *projs[p - 1u], std::move(cur));
    }
    return cur;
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

bool TryProjectBaseOrChunkedVarcharAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                       const std::vector<const ExecNode *> &peeled_projs,
                                       DeviceTable &base_tbl,
                                       const GroupedAggExecOptions *override_opts,
                                       bool has_limit_opt, bool chunk_elig,
                                       CapturedAggWorkTable *captured_work_out,
                                       DeviceTable &direct_out, DeviceTable &projected_out,
                                       bool &returned_direct_out) {
    returned_direct_out = false;
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan);
    if (chunk_elig && (!has_limit_opt || state.forced_variant.empty()) &&
        agg_sink_detail::ComputeEffectiveRowCount(state, base_tbl) >
            plan::MemoryBoundedPolicy::ComputeVarcharAggChunkThresholdRows(
                QueryLiveArbitratorHeadroomBytes(state.device_id), !is_tier1) &&
        TryExecuteChunkedVarcharAggWithLimitOpts(state, agg_node, peeled_projs, base_tbl,
                                                 override_opts, direct_out)) {
        if (captured_work_out) captured_work_out->valid = false;
        returned_direct_out = true;
        return true;
    }
    try {
        DeviceTable stage = ApplyProjChain(state, peeled_projs,
                                           chunk_elig ? ShareTable(base_tbl) : std::move(base_tbl));
        EnsureHostTableUploadedToGpu(state, stage);
        projected_out = std::move(stage);
        return true;
    } catch (const FlatVarcharOverflowException &) {
        if (chunk_elig &&
            TryExecuteChunkedVarcharAggWithLimitOpts(state, agg_node, peeled_projs, base_tbl,
                                                     override_opts, direct_out)) {
            if (captured_work_out) captured_work_out->valid = false;
            returned_direct_out = true;
            return true;
        }
        throw;
    }
}

unique_ptr<Expression> CloneMutatedAggExpr(const BoundAggregateExpression &orig,
                                           const char *fn_name, const LogicalType &ret_type,
                                           unique_ptr<Expression> child_or_null) {
    unique_ptr<Expression> cp = orig.Copy();
    auto &ba = cp->Cast<BoundAggregateExpression>();
    ba.function.name = fn_name; ba.return_type = ret_type; ba.filter.reset(); ba.children.clear();
    if (child_or_null) ba.children.push_back(std::move(child_or_null));
    return cp;
}

GpuVramBudgetExceeded MakeVramBudgetExceededForAgg(DeviceId device_id, const std::string &msg) {
    uint64_t budget = 0ULL, live = 0ULL;
    if (IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.mem_arbitrator_stats) {
            TenzzaMemoryArbitratorStats st; std::memset(&st, 0, sizeof(st));
            if (papi.mem_arbitrator_stats(static_cast<int32_t>(device_id), &st) == TENZZA_PRIM_OK) {
                budget = st.effective_budget_bytes;
                live = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
            }
        }
    }
    return GpuVramBudgetExceeded(std::max<uint64_t>(live + 1ULL, budget + 1ULL), budget,
                                 "GpuVramBudgetExceeded / GPU_VRAM_OOM: " + msg);
}

bool IsStrategyAllowedByPolicy(const AqeFallbackPolicy &policy, AggStrategy cand) {
    if (policy.allowed_agg_strategies.empty()) return true;
    for (size_t i = 0u; i < policy.allowed_agg_strategies.size(); ++i) {
        if (policy.allowed_agg_strategies[i] == cand) return true;
    }
    return false;
}

const ExecNode *PeelOuterProjs(const ExecNode &root, std::vector<const ExecNode *> &outer_projs) {
    outer_projs.clear();
    const ExecNode *cur = &root;
    while (cur && cur->kind == ExecNodeKind::PROJECTION && outer_projs.size() < 4u &&
           cur->children.size() == 1u && cur->children[0]) {
        outer_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    return cur;
}

bool UnwindOuterProjsToTopNOverAgg(const ExecNode &root, std::vector<const ExecNode *> &outer_projs,
                                   const ExecNode *&topn_out, const ExecNode *&agg_out) {
    const ExecNode *cur = PeelOuterProjs(root, outer_projs);
    if (!cur || cur->kind != ExecNodeKind::TOP_N || cur->children.size() != 1u || !cur->children[0]) return false;
    topn_out = cur;
    const ExecNode *inner = cur->children[0].get();
    auto skip_projs = [](const ExecNode *n) -> const ExecNode * {
        for (int h = 0; h < 6 && n && n->kind == ExecNodeKind::PROJECTION && n->children.size() == 1u && n->children[0]; ++h) {
            n = n->children[0].get();
        }
        return n;
    };
    inner = skip_projs(inner);
    if (inner && inner->kind == ExecNodeKind::FILTER && inner->children.size() == 1u && inner->children[0]) {
        inner = skip_projs(inner->children[0].get());
    }
    if (!inner || inner->kind != ExecNodeKind::AGGREGATE) return false;
    agg_out = inner;
    return true;
}

DeviceColumn GatherRepOrEmptyCol(const DeviceColumn &src, const DeviceBuffer &rep_ids,
                                 uint64_t out_n, int32_t device_id) {
    return (out_n == 0ULL)
               ? AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id)
               : GatherColumn(src, rep_ids.As<int32_t>(), out_n, false, device_id);
}

void RunMultiBatchAggSplit(ExecRuntimeState &state, const DeviceTable &work_table,
                           const std::vector<TenzzaAggKeySpec> &key_specs,
                           const std::vector<TenzzaAggSpec> &agg_specs,
                           const std::vector<LogicalType> &out_agg_types,
                           const std::vector<TenzzaDType> &out_agg_dtypes,
                           const std::vector<uint64_t> &out_agg_vcaps,
                           int32_t variant_hint, const GroupedAggExecOptions &eff_opts,
                           bool *vt_ptr, std::vector<DeviceColumn> &out_key_cols,
                           std::vector<DeviceColumn> &out_agg_cols, TenzzaAggResultDesc &res_desc) {
    const size_t num_keys = key_specs.size();
    GroupedAggExecOptions bopts = eff_opts;
    if (num_keys > 0u) agg_sink_detail::ClearAggLimitOptions(bopts);
    std::vector<TenzzaSortKeySpec> aks;
    const TenzzaSortPlanDesc aplan = agg_sink_detail::BuildAscAlignSortPlan(num_keys, aks);

    out_agg_cols.reserve(agg_specs.size());
    uint64_t expected_g = 0ULL;
    for (size_t off = 0u; off < agg_specs.size(); off += TENZZA_AGG_MAX_AGGS) {
        CheckQueryCancelled(state.exec_ctx.client);
        const size_t end = std::min(off + static_cast<size_t>(TENZZA_AGG_MAX_AGGS), agg_specs.size());
        std::vector<TenzzaAggSpec> ss(agg_specs.begin() + off, agg_specs.begin() + end);
        std::vector<LogicalType> st(out_agg_types.begin() + off, out_agg_types.begin() + end);
        std::vector<TenzzaDType> sd(out_agg_dtypes.begin() + off, out_agg_dtypes.begin() + end);
        std::vector<uint64_t> sv(out_agg_vcaps.begin() + off, out_agg_vcaps.begin() + end);
        DeviceBuffer srep; std::vector<DeviceColumn> skc, sac; TenzzaAggResultDesc sdesc;
        RunGroupedAggWithRetry(state, work_table, key_specs, ss, st, sd, sv, variant_hint, true,
                               &bopts, srep, skc, sac, sdesc, nullptr, nullptr, nullptr, vt_ptr);
        if (vt_ptr && *vt_ptr) return;
        if (num_keys == 0u) {
            res_desc = sdesc;
            for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(std::move(sac[i]));
            continue;
        }
        if (off == 0u) {
            expected_g = sdesc.out_num_groups; res_desc = sdesc;
            bopts.estimated_ndv = std::max<uint64_t>(1ULL, expected_g);
        } else if (sdesc.out_num_groups != expected_g) {
            throw InternalException("Multi-batch grouped agg group count mismatch");
        }
        if (expected_g <= 1ULL) {
            if (off == 0u) out_key_cols = std::move(skc);
            for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(std::move(sac[i]));
            continue;
        }
        DeviceTable skt; skt.row_count = expected_g; skt.device_id = state.device_id;
        for (size_t k = 0u; k < num_keys; ++k) skt.columns.push_back(ShareColumn(skc[k]));
        std::vector<TenzzaColumnView> skv;
        const TenzzaTableDesc skd = BuildSortOrKeyTableDescFlexSafe(skt, state.device_id, skv);
        DeviceBuffer doids(expected_g * sizeof(uint32_t), state.device_id);
        uint64_t scnt = 0ULL;
        DispatchSortMultiKey(skd, aplan, doids.As<uint32_t>(), &scnt, state.device_id);
        state.RecordKernelLaunch(1ULL);
        if (scnt != expected_g) throw InternalException("Multi-batch grouped agg key alignment failed");
        if (off == 0u) {
            for (size_t k = 0u; k < num_keys; ++k) {
                out_key_cols.push_back(GatherColumn(skc[k], doids.As<int32_t>(), expected_g, false, state.device_id));
            }
        }
        for (size_t i = 0u; i < sac.size(); ++i) {
            out_agg_cols.push_back(GatherColumn(sac[i], doids.As<int32_t>(), expected_g, false, state.device_id));
        }
    }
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

void ApplyAqeBreakerReplan(ExecRuntimeState &state, const ExecNode &agg_node,
                           const PhysicalNodePlan &phys_plan, AqeRuntimeDriver *aqe_driver_opt,
                           uint64_t observed_rows, uint64_t estimated_ndv, bool has_limit,
                           bool any_varchar_key, bool is_tier1, AggStrategy &active_strategy,
                           int32_t &variant_hint) {
    (void)has_limit;
    if (!aqe_driver_opt || agg_node.groups.empty() || !state.forced_variant.empty()) return;
    const AqeFallbackPolicy &policy = phys_plan.aqe_fallback;
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t dom_cap = ComputeFixedKeyTypeDomainCap(agg_node, observed_rows);
    const bool tiny_fixed_domain = (!any_varchar_key && dom_cap <= 65536ULL);
    const uint64_t bounded_rows = std::min<uint64_t>(observed_rows, dom_cap);
    uint64_t est_ht_bytes = 0ULL;
    if (tiny_fixed_domain) {
        est_ht_bytes = bounded_rows * 24ULL;
    } else if (any_varchar_key) {
        const uint64_t eg = (estimated_ndv > 0ULL) ? std::min<uint64_t>(estimated_ndv, bounded_rows) : bounded_rows;
        est_ht_bytes = eg * 96ULL;
    } else if (phys_plan.estimated_vram_bytes > 0ULL) {
        est_ht_bytes = phys_plan.estimated_vram_bytes;
    } else {
        const uint64_t eg = (estimated_ndv > 0ULL) ? std::min<uint64_t>(estimated_ndv, bounded_rows) : bounded_rows;
        est_ht_bytes = eg * 24ULL;
    }
    AqeBreakerObservation obs;
    obs.base.breaker_id = phys_plan.pipeline_stage_id;
    obs.base.actual_rows = bounded_rows;
    obs.base.actual_bytes = est_ht_bytes;
    // Pre-agg cardinality check: do NOT pollute RuntimeStatsCache with pre-agg estimates;
    // true post-agg distinct group count is recorded once aggregation completes.
    obs.is_measured_actual = false; obs.live_free_vram_bytes = live_hr;
    obs.current_agg_strategy = active_strategy;
    if (agg_node.est_stats.populated) {
        obs.table_hash = agg_node.est_stats.source_table_hash;
        obs.committed_epoch = agg_node.est_stats.source_committed_epoch;
        obs.stage_fingerprint = agg_node.est_stats.stage_fingerprint;
    }
    const bool hr_known = (live_hr != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const bool needs_mem_bounded_part =
        hr_known && !tiny_fixed_domain &&
        live_hr < plan::MemoryBoundedPolicy::kTightHeadroom4GiB &&
        (any_varchar_key || est_ht_bytes * 2ULL > live_hr);
    if (policy.allow_hash_partition_fallback && needs_mem_bounded_part &&
        IsStrategyAllowedByPolicy(policy, AggStrategy::HashGroupedPartitioned)) {
        obs.has_proposed_agg_strategy = true;
        obs.proposed_agg_strategy = AggStrategy::HashGroupedPartitioned;
    }
    PipelineBreaker br;
    br.breaker_id = phys_plan.pipeline_stage_id; br.producer_stage_id = phys_plan.pipeline_stage_id;
    br.kind = PipelineBreakerKind::HashAggregate;
    br.estimated_rows = phys_plan.estimated_rows; br.estimated_bytes = phys_plan.estimated_vram_bytes;
    br.aqe_checkpoint_enabled = true;
    AqeReplanOutcome aqe_out;
    (void)aqe_driver_opt->EvaluateBreakerReplan(br, policy, obs, aqe_out);
    if (aqe_out.agg_strategy_changed && IsStrategyAllowedByPolicy(policy, aqe_out.target_agg_strategy)) {
        if (tiny_fixed_domain && aqe_out.target_agg_strategy == AggStrategy::HashGroupedPartitioned) return;
        active_strategy = aqe_out.target_agg_strategy;
        if (active_strategy == AggStrategy::HashGroupedPartitioned) variant_hint = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        else if (active_strategy == AggStrategy::HashGroupedGlobal && is_tier1) variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    }
}

void RecordMeasuredAggBreakerStats(const ExecNode &agg_node, const PhysicalNodePlan &phys_plan,
                                   AqeRuntimeDriver *aqe_driver_opt, uint64_t actual_groups,
                                   uint64_t approx_bytes) {
    if (!agg_node.est_stats.populated) return;
    if (agg_node.est_stats.source_table_hash == 0ULL && agg_node.est_stats.stage_fingerprint == 0ULL) return;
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
    br.estimated_rows = phys_plan.estimated_rows; br.estimated_bytes = phys_plan.estimated_vram_bytes;
    br.aqe_checkpoint_enabled = true;
    AqeReplanOutcome unused_out;
    (void)aqe_driver_opt->EvaluateBreakerReplan(br, noop_policy, obs, unused_out);
}

void ClampSmallTemporalExtractNdv(const ExecNode &agg_node, uint64_t input_rows,
                                  GroupedAggExecOptions &eff_opts) {
    if (eff_opts.has_limit || agg_node.groups.empty() || input_rows < 2000000ULL) return;
    const ExecNode *cproj = (!agg_node.children.empty() && agg_node.children[0] &&
                             agg_node.children[0]->kind == ExecNodeKind::PROJECTION)
                                ? agg_node.children[0].get() : nullptr;
    uint64_t prod = 1ULL;
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k]) continue;
        const Expression *ke = agg_node.groups[k].get();
        size_t ps = 0u;
        if (cproj && IsBareColumnOrBoundRef(*ke) &&
            agg_sink_detail::ResolveExprColSlot(*ke, cproj->output_bindings, cproj->expressions.size(), ps) &&
            cproj->expressions[ps]) {
            ke = cproj->expressions[ps].get();
        }
        agg_sink_detail::SmallDomainExtractSpec sp;
        if (!agg_sink_detail::TryMatchSmallDomainExtractExpr(*ke, sp) || sp.est_max_ndv == 0ULL ||
            sp.est_max_ndv > 10000ULL) return;
        prod *= sp.est_max_ndv;
        if (prod > 16384ULL) return;
    }
    if (eff_opts.estimated_ndv == 0ULL || eff_opts.estimated_ndv > prod) eff_opts.estimated_ndv = prod;
}

// Unified single-shot execution engine shared by ExecuteSingleShotCore and ExecuteDirect.
DeviceTable ExecuteSingleShotWithHints(
    ExecRuntimeState &state, const ExecNode &agg_node, const PhysicalNodePlan &phys_plan,
    const GroupedAggExecOptions *override_opts, AqeRuntimeDriver *aqe_driver_opt,
    int partition_depth, DeviceTable &&input_in, const SingleShotKeyHints *hints_opt,
    CapturedAggWorkTable *captured_work_out, uint64_t &rows_seen_out, uint64_t &groups_out) {
    DeviceTable input = std::move(input_in);
    EnsureHostTableUploadedToGpu(state, input);
    const size_t num_keys = agg_node.groups.size(), num_aggs = agg_node.expressions.size();
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state, &phys_plan);
    const bool has_limit_opt = (override_opts && override_opts->has_limit);
    const bool has_hints = (hints_opt != nullptr);
    if (num_keys > TENZZA_AGG_MAX_KEYS) throw NotImplementedException("Aggregate exceeds GPU key slot limit (16)");
    auto make_empty_grouped = [&]() -> DeviceTable {
        RecordEmptyGroupedAggVariant(state, override_opts);
        groups_out = 0ULL;
        return MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
    };
    if (num_keys > 0u && input.row_count == 0ULL) return make_empty_grouped();
    rows_seen_out = input.row_count;

    if (!has_hints && ShouldProactivelyChunkAggInput(agg_node, input, is_tier1) &&
        (!has_limit_opt || state.forced_variant.empty())) {
        std::vector<const ExecNode *> no_projs; DeviceTable cout;
        if (TryExecuteChunkedVarcharAggWithLimitOpts(state, agg_node, no_projs, input, override_opts, cout)) {
            if (captured_work_out) captured_work_out->valid = false;
            groups_out = cout.row_count; return cout;
        }
    }
    if (AggNodeHasDistinctExpr(agg_node) &&
        (!agg_node.groups.empty() || !IsDirectCompressedUngroupedDistinctFastPath(agg_node, input, is_tier1))) {
        DeviceTable pout; const int next_d = partition_depth + 1;
        auto run_part = [&](DeviceTable &pin) -> DeviceTable {
            return agg_sink_detail::ExecuteAggregateViaGpuAggSink(state, agg_node, nullptr, nullptr, &pin, next_d);
        };
        if (TryExecutePartitionedDistinctAggOnInput(state, agg_node, input, override_opts, run_part, pout, partition_depth)) {
            if (captured_work_out) captured_work_out->valid = false;
            groups_out = pout.row_count; return pout;
        }
    }
    std::vector<uint8_t> all_in_used(input.columns.size(), 1u);
    ScopedStoreRefPinGuard agg_pin_guard(input, all_in_used);

    if (input.has_filter_bitmask) {
        bool need_compact = false, has_cv = false, has_wv = false;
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
        if (need_compact) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (num_keys > 0u && input.row_count == 0ULL) return make_empty_grouped();
        }
    }

    const bool synthetic_count = (num_aggs == 0u);
    int32_t variant_hint = TENZZA_AGG_VARIANT_AUTO, parsed_hint = TENZZA_AGG_VARIANT_AUTO;
    if (TryParseForcedAggVariant(state.forced_variant, parsed_hint) &&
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
        if (agg_node.est_stats.populated && agg_node.est_stats.from_runtime_aqe) {
            eff_opts.estimated_ndv = std::max<uint64_t>(1ULL, agg_node.est_stats.est_ndv);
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
    ClampSmallTemporalExtractNdv(agg_node, input.row_count, eff_opts);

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
    ApplyAqeBreakerReplan(state, agg_node, phys_plan, aqe_driver_opt, observed_rows,
                          eff_opts.estimated_ndv, eff_opts.has_limit, any_varchar_key,
                          is_tier1, active_strategy, variant_hint);

    DeviceTable work_table;
    std::vector<TenzzaAggKeySpec> key_specs;
    std::vector<PreparedAggItem> items;
    std::vector<size_t> typed_avgs;
    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols, out_agg_cols;
    TenzzaAggResultDesc res_desc; std::memset(&res_desc, 0, sizeof(res_desc));
    std::vector<uint8_t> narrowed_key_restore(num_keys, 0u);
    std::vector<std::string> narrowed_key_strftime_fmt(num_keys);
    std::vector<LiftedDictKeyRestore> lifted_dict_restore(num_keys);
    bool any_val_transform = false, any_narrowed_group_key = false, any_dict_lifted_key = false;
    bool defer_dict_topk = false;

    try {
        for (int vt_attempt = 0; vt_attempt < 2; ++vt_attempt) {
            const bool allow_inline_vlen = (vt_attempt == 0) && (state.forced_variant.compare(0u, 4u, "str.") != 0);
            auto eval_inputs_once = [&]() {
                work_table = DeviceTable();
                work_table.row_count = input.row_count; work_table.device_id = state.device_id;
                ShareFilterBitmaskMeta(input, work_table);
                std::vector<LogicalType> in_types(input.columns.size());
                for (size_t c = 0u; c < input.columns.size(); ++c) in_types[c] = input.columns[c].logical_type;
                key_specs.clear(); key_specs.reserve(num_keys);
                narrowed_key_restore.assign(num_keys, 0u);
                narrowed_key_strftime_fmt.assign(num_keys, std::string());
                lifted_dict_restore.clear(); lifted_dict_restore.resize(num_keys);
                any_val_transform = any_narrowed_group_key = any_dict_lifted_key = false;

                std::unordered_map<const Expression *, uint32_t, CseExprKeyHash, CseExprKeyEqual> eval_cache, narr_cache;
                std::unordered_map<const Expression *, std::string, CseExprKeyHash, CseExprKeyEqual> narr_fmt_cache;
                std::unordered_map<uint32_t, uint32_t> vlen_cache;
                std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> fmask_cache;

                for (size_t k = 0u; k < num_keys; ++k) {
                    const Expression &ke = *agg_node.groups[k];
                    CheckNonBinaryCollationOrThrow(ke);
                    const bool cse_ok = IsExprEligibleForCse(ke);
                    DeviceColumn key_col;
                    bool hit_cse = false, is_narrowed = false;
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
                    } else if (has_hints && k < hints_opt->narrowed_input_slot_for_key.size() &&
                               hints_opt->narrowed_input_slot_for_key[k] >= 0 &&
                               static_cast<size_t>(hints_opt->narrowed_input_slot_for_key[k]) < input.columns.size()) {
                        key_col = ShareColumn(input.columns[static_cast<size_t>(hints_opt->narrowed_input_slot_for_key[k])]);
                        hit_cse = is_narrowed = true; narrowed_key_restore[k] = 1u; any_narrowed_group_key = true;
                        if (k < hints_opt->narrowed_strftime_fmt_for_key.size()) {
                            narrowed_key_strftime_fmt[k] = hints_opt->narrowed_strftime_fmt_for_key[k];
                        }
                    } else if (cse_ok) {
                        auto ncit = narr_cache.find(&ke);
                        if (ncit != narr_cache.end()) {
                            key_col = ShareColumn(work_table.columns[ncit->second]);
                            hit_cse = is_narrowed = true; narrowed_key_restore[k] = 1u; any_narrowed_group_key = true;
                            auto fit = narr_fmt_cache.find(&ke);
                            if (fit != narr_fmt_cache.end()) narrowed_key_strftime_fmt[k] = fit->second;
                        } else {
                            auto cit = eval_cache.find(&ke);
                            if (cit != eval_cache.end()) { key_col = ShareColumn(work_table.columns[cit->second]); hit_cse = true; }
                        }
                    }
                    const bool allow_dl = !is_tier1 && state.forced_variant.empty() && input.row_count >= 4096ULL &&
                                          k < agg_node.output_types.size() && agg_node.output_types[k] == ke.return_type &&
                                          !((eff_opts.sec_tiebreak_flags & 0x01u) != 0u &&
                                            eff_opts.sec_tiebreak_key_idx == k && num_keys > 1u);
                    if (!hit_cse) {
                        agg_sink_detail::SmallDomainExtractSpec sp;
                        if (!is_tier1 && state.forced_variant.empty() &&
                            agg_sink_detail::TryMatchSmallDomainExtractExpr(ke, sp) &&
                            input.row_count >= (sp.is_strftime ? 4096ULL : 262144ULL) &&
                            agg_sink_detail::TryEvalNarrowedExtractKeyOnGpu(state, input, sp, ExprLoweringSite::GROUP_BY_KEY, key_col)) {
                            is_narrowed = true; narrowed_key_restore[k] = 1u; any_narrowed_group_key = true;
                            if (sp.is_strftime) narrowed_key_strftime_fmt[k] = sp.strftime_fmt;
                        } else if (allow_dl &&
                                   TryLiftDictGroupKeyFastOnGpu(state, agg_node, input, ke, key_col,
                                                                lifted_dict_restore[k].dict_values,
                                                                lifted_dict_restore[k].dict_card,
                                                                lifted_dict_restore[k].active)) {
                            if (lifted_dict_restore[k].active) any_dict_lifted_key = true;
                        } else {
                            key_col = EvaluateExprOnGpu(state, input, ke, ExprLoweringSite::GROUP_BY_KEY);
                        }
                    }
                    if (allow_dl && !lifted_dict_restore[k].active && key_col.IsTransientDict() &&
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
                    TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks));
                    ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(key_col));
                    if (cse_ok && !hit_cse && !lifted_dict_restore[k].active) {
                        if (is_narrowed) {
                            narr_cache[&ke] = ks.col_idx;
                            if (!narrowed_key_strftime_fmt[k].empty()) narr_fmt_cache[&ke] = narrowed_key_strftime_fmt[k];
                        } else {
                            eval_cache[&ke] = ks.col_idx;
                        }
                    }
                    key_specs.push_back(ks);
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
                            const bool is_var = (item.agg_op == TENZZA_AGG_OP_VAR_SAMP || item.agg_op == TENZZA_AGG_OP_VAR_POP ||
                                                 item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP || item.agg_op == TENZZA_AGG_OP_STDDEV_POP);
                            const Expression &ve = is_var ? agg_sink_detail::PeelLosslessFloatCast(*agg.children[0]) : *agg.children[0];
                            if (item.agg_op == TENZZA_AGG_OP_AVG && agg_sink_detail::NeedsTypedAvg(ve.return_type)) typed_avgs.push_back(a);
                            const bool need_dec_f64 = (item.agg_op == TENZZA_AGG_OP_SUM_F64 || is_var) &&
                                ve.return_type.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(ve.return_type) > 0u;
                            uint32_t vsrc = 0u; uint8_t vvt = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
                            if (allow_inline_vlen && !need_dec_f64 && IsAggOpEligibleForVarcharLenTransform(item.agg_op) &&
                                TryExtractVarcharLenAggInput(ve, input.bindings, in_types, vsrc, vvt)) {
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
                        if (agg.filter) {
                            const Expression &fe = *agg.filter;
                            const bool fcse = IsExprEligibleForCse(fe);
                            auto fit = fcse ? fmask_cache.find(&fe) : fmask_cache.end();
                            if (fit != fmask_cache.end()) {
                                item.filter_bitmask = items[fit->second].filter_bitmask.Share(); item.has_filter_mask = true;
                            } else {
                                DeviceBuffer dbits;
                                if (TryEvalSingleVNativeEmptyPredToBitmask(state, input, fe, dbits)) {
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
            defer_dict_topk = eff_opts.has_limit && (agg_specs.size() > TENZZA_AGG_MAX_AGGS ||
                std::find(typed_avgs.begin(), typed_avgs.end(), eff_opts.order_by_agg_idx) != typed_avgs.end() ||
                ((eff_opts.sec_tiebreak_flags & 0x01u) && eff_opts.sec_tiebreak_key_idx < lifted_dict_restore.size() &&
                 lifted_dict_restore[eff_opts.sec_tiebreak_key_idx].active));
            GroupedAggExecOptions run_opts = eff_opts;
            if (defer_dict_topk) agg_sink_detail::ClearAggLimitOptions(run_opts);

            if (agg_specs.size() > TENZZA_AGG_MAX_AGGS) {
                RunMultiBatchAggSplit(state, work_table, key_specs, agg_specs, out_agg_types,
                                      out_agg_dtypes, out_agg_vcaps, variant_hint, run_opts, vt_ptr,
                                      out_key_cols, out_agg_cols, res_desc);
            } else {
                bool bitmask_ran = false;
                const bool forced_bm = (state.forced_variant == "agg.l2_radix_bitmask_distinct");
                const bool bm_lim_ok = !run_opts.has_limit || (eff_opts.estimated_ndv <= 524288ULL && eff_opts.min_group_count <= 1ULL);
                if (!is_tier1 && bm_lim_ok && (!key_specs.empty() || forced_bm) &&
                    (state.forced_variant.empty() || forced_bm)) {
                    std::vector<TenzzaBitmaskDistinctHint> bm_hints; DeviceTable bm_work;
                    std::vector<TenzzaAggSpec> bm_specs; bool use_bm = false;
                    if (BuildBitmaskDistinctHints(state, agg_node, work_table, agg_specs, bm_hints, bm_work, bm_specs, use_bm)) {
                        bitmask_ran = TryRunL2RadixBitmaskAggWithRetry(
                            state, use_bm ? bm_work : work_table, key_specs, use_bm ? bm_specs : agg_specs,
                            out_agg_types, out_agg_dtypes, out_agg_vcaps, bm_hints, run_opts,
                            d_rep_row_ids, out_key_cols, out_agg_cols, res_desc);
                        if (bitmask_ran && run_opts.has_limit) defer_dict_topk = true;
                    }
                    if (!bitmask_ran && forced_bm) throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: agg.l2_radix_bitmask_distinct");
                }
                bool short_str_ran = false;
                const bool forced_short_key = (state.forced_variant == "str.short_key128");
                if (!bitmask_ran && !is_tier1 && (state.forced_variant.empty() || forced_short_key) &&
                    captured_work_out == nullptr && !eff_opts.has_limit &&
                    num_keys == 1u && key_specs.size() == 1u &&
                    key_specs[0].col_idx < work_table.columns.size() &&
                    work_table.columns[key_specs[0].col_idx].dtype == TENZZA_DTYPE_VARCHAR &&
                    (work_table.row_count >= 1024ULL || forced_short_key) &&
                    work_table.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                    const uint32_t okc = key_specs[0].col_idx;
                    DeviceColumn hi, lo;
                    const uint64_t *fb = work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;
                    if (TryPackShortStringKey128OnGpu(state, work_table.columns[okc], fb, hi, lo)) {
                        DeviceTable pw = ShareTable(work_table);
                        std::vector<TenzzaAggKeySpec> pks(2u); std::memset(&pks[0], 0, 2u * sizeof(TenzzaAggKeySpec));
                        pks[0].col_idx = static_cast<uint32_t>(pw.columns.size()); pw.columns.push_back(std::move(hi));
                        pks[1].col_idx = static_cast<uint32_t>(pw.columns.size()); pw.columns.push_back(std::move(lo));
                        std::vector<DeviceColumn> pok;
                        RunGroupedAggWithRetry(state, pw, pks, agg_specs, out_agg_types, out_agg_dtypes,
                                               out_agg_vcaps, variant_hint, false, &eff_opts, d_rep_row_ids,
                                               pok, out_agg_cols, res_desc, nullptr, nullptr, nullptr, vt_ptr);
                        if (!vt_unsupported) {
                            out_key_cols.clear();
                            out_key_cols.push_back(GatherRepOrEmptyCol(work_table.columns[okc], d_rep_row_ids, res_desc.out_num_groups, state.device_id));
                            short_str_ran = true;
                        }
                    }
                }
                if (!bitmask_ran && !short_str_ran) {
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
                        work_table.row_count > free_bytes / 2 / key_width;
                    const bool defer_keys =
                        (has_vref || wide_keys) && !any_nested && !run_opts.has_limit && !any_dict_lifted_key &&
                        !any_narrowed_group_key && !key_specs.empty() && !IsInsideChunkedVarcharAgg() &&
                        work_table.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
                        (synthetic_count ||
                         plan::MemoryBoundedPolicy::ShouldDeferVarcharKeyMaterialization(
                             free_bytes, eff_opts.estimated_ndv));
                    RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types,
                                           out_agg_dtypes, out_agg_vcaps,
                                           wide_keys && defer_keys && state.forced_variant.empty() ? TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED : variant_hint, !defer_keys,
                                           &run_opts, d_rep_row_ids, out_key_cols, out_agg_cols,
                                           res_desc, nullptr, nullptr, nullptr, vt_ptr);
                    if (defer_keys && !vt_unsupported) {
                        if (synthetic_count) out_agg_cols.clear();
                        out_key_cols.clear(); out_key_cols.reserve(key_specs.size());
                        for (size_t k = 0u; k < key_specs.size(); ++k) {
                            out_key_cols.push_back(GatherRepOrEmptyCol(
                                work_table.columns[key_specs[k].col_idx], d_rep_row_ids,
                                res_desc.out_num_groups, state.device_id));
                        }
                    }
                }
            }
            if (!vt_unsupported) break;
        }
    } catch (const FlatVarcharOverflowException &) {
        work_table = DeviceTable(); d_rep_row_ids.Reset(); out_key_cols.clear(); out_agg_cols.clear();
        std::vector<const ExecNode *> no_projs; DeviceTable cout;
        if (input.row_count > kOverflowRetryMinMorselRows &&
            TryExecuteChunkedVarcharAggWithLimitOpts(state, agg_node, no_projs, input, override_opts, cout)) {
            if (captured_work_out) captured_work_out->valid = false;
            groups_out = cout.row_count; return cout;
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
        } else if (k < narrowed_key_restore.size() && narrowed_key_restore[k] != 0u && k < agg_node.output_types.size()) {
            kcol = (k < narrowed_key_strftime_fmt.size() && !narrowed_key_strftime_fmt[k].empty())
                       ? agg_sink_detail::RestoreStrftimeKeyColumnOnGpu(state, kcol, narrowed_key_strftime_fmt[k], agg_node.output_types[k])
                       : agg_sink_detail::CastAggColToReturnType(state, std::move(kcol), agg_node.output_types[k]);
        }
        out.columns.push_back(std::move(kcol));
    }
    if (!synthetic_count) {
        size_t count_slot = num_aggs;
        for (size_t slot : typed_avgs) {
            const auto &arg = agg_node.expressions[slot]->Cast<BoundAggregateExpression>().children[0];
            out_agg_cols[slot] = out.row_count ? agg_sink_detail::FinalizeMorselAvg(state, out_agg_cols[slot], out_agg_cols[count_slot++], arg->return_type)
                                              : gpu_micro::MakeEmptyColumn(items[slot].return_type, state.device_id);
        }
        for (size_t a = 0u; a < num_aggs; ++a) {
            DeviceColumn col = std::move(out_agg_cols[a]);
            out.columns.push_back(agg_sink_detail::CastAggColToReturnType(state, std::move(col), items[a].return_type));
        }
    }
    if (defer_dict_topk) out = ApplyDeferredDictTopKOnGpu(state, std::move(out), agg_node, eff_opts, num_keys, num_aggs);
    if (captured_work_out) {
        if (any_val_transform || any_narrowed_group_key || any_dict_lifted_key) captured_work_out->valid = false;
        else { captured_work_out->work_table = std::move(work_table); captured_work_out->items = std::move(items); captured_work_out->valid = true; }
    }
    groups_out = out.row_count;
    return out;
}

} // namespace

namespace agg_sink_detail {

bool SubstituteExprThroughProjInPlace(unique_ptr<Expression> &expr_ptr, const ExecNode &proj) {
    if (!expr_ptr) return true;
    size_t slot = 0u;
    if (ResolveExprColSlot(*expr_ptr, proj.output_bindings, proj.expressions.size(), slot) && proj.expressions[slot]) {
        expr_ptr = proj.expressions[slot]->Copy();
        return true;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) return false;
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && !SubstituteExprThroughProjInPlace(ch, proj)) ok = false;
    });
    return ok;
}

bool ComposeExprThroughProjections(const Expression &expr, const std::vector<const ExecNode *> &projs,
                                   unique_ptr<Expression> &out_expr) {
    out_expr = expr.Copy();
    for (size_t p = 0u; p < projs.size(); ++p) {
        if (!projs[p] || !SubstituteExprThroughProjInPlace(out_expr, *projs[p])) { out_expr.reset(); return false; }
    }
    return true;
}

uint64_t ComputeEffectiveRowCount(ExecRuntimeState &state, DeviceTable &tbl) {
    if (!tbl.has_filter_bitmask) return tbl.row_count;
    if (tbl.has_filter_surviving_count && tbl.filter_surviving_count <= tbl.row_count) return tbl.filter_surviving_count;
    uint64_t surv = tbl.row_count;
    if (TryCountBitmaskSetBitsOnGpu(state, tbl.filter_bitmask, tbl.row_count, surv)) {
        tbl.has_filter_surviving_count = true; tbl.filter_surviving_count = surv; return surv;
    }
    return tbl.row_count;
}

bool ParseStandardAggOp(const BoundAggregateExpression &agg, bool allow_distinct, bool allow_var,
                        PreparedAggItem &item_out, std::string *err_out, bool typed_avg) {
    const std::string c = CanonicalFuncName(agg);
    const bool dist = agg.IsDistinct();
    item_out = PreparedAggItem(); item_out.return_type = agg.return_type;
    if (c == "count_star" || (c == "count" && agg.children.empty())) {
        if (dist) { if (err_out) *err_out = "COUNT(*) DISTINCT unsupported"; return false; }
        item_out.agg_op = TENZZA_AGG_OP_COUNT_STAR; item_out.kernel_out_dtype = TENZZA_DTYPE_I64; return true;
    }
    if (c == "count") {
        if (dist && !allow_distinct) { if (err_out) *err_out = "COUNT(DISTINCT) unsupported on this path"; return false; }
        item_out.agg_op = dist ? TENZZA_AGG_OP_COUNT_DISTINCT : TENZZA_AGG_OP_COUNT;
        item_out.has_value_col = true; item_out.kernel_out_dtype = TENZZA_DTYPE_I64; return true;
    }
    if (c == "sum" || c == "sum_no_overflow") {
        if (dist) { if (err_out) *err_out = "SUM(DISTINCT) is unsupported on GPU"; return false; }
        const bool flt = (agg.return_type.id() == LogicalTypeId::DOUBLE || agg.return_type.id() == LogicalTypeId::FLOAT);
        item_out.has_value_col = true;
        item_out.agg_op = flt ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128;
        item_out.kernel_out_dtype = flt ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
        return true;
    }
    if (c == "avg") {
        if (!typed_avg && !agg.children.empty() && NeedsTypedAvg(agg.children[0]->return_type)) return false;
        if (dist) { if (err_out) *err_out = "AVG(DISTINCT) is unsupported on GPU"; return false; }
        item_out.agg_op = TENZZA_AGG_OP_AVG; item_out.has_value_col = true; item_out.kernel_out_dtype = TENZZA_DTYPE_F64;
        return true;
    }
    if (c == "min" || c == "max") {
        item_out.agg_op = (c == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
        item_out.has_value_col = true;
        if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item_out.kernel_out_dtype)) {
            if (err_out) *err_out = "Unsupported MIN/MAX return type: " + agg.return_type.ToString();
            return false;
        }
        return true;
    }
    if (allow_var && (c == "var_samp" || c == "variance" || c == "var_pop" ||
                      c == "stddev_samp" || c == "stddev" || c == "stddev_pop")) {
        item_out.agg_op = (c == "var_samp" || c == "variance") ? TENZZA_AGG_OP_VAR_SAMP
                          : (c == "var_pop" ? TENZZA_AGG_OP_VAR_POP
                             : ((c == "stddev_samp" || c == "stddev") ? TENZZA_AGG_OP_STDDEV_SAMP : TENZZA_AGG_OP_STDDEV_POP));
        item_out.has_value_col = true; item_out.kernel_out_dtype = TENZZA_DTYPE_F64; return true;
    }
    if (err_out) *err_out = "Unsupported GPU aggregate function: " + agg.function.name;
    return false;
}

} // namespace agg_sink_detail

GpuAggSink::GpuAggSink(ExecRuntimeState &state, const ExecNode &agg_node,
                       const PhysicalNodePlan &phys_plan, DeviceId device_id,
                       TenzzaStream stream, const GroupedAggExecOptions *override_opts,
                       AqeRuntimeDriver *aqe_driver_opt, int partition_depth)
    : state_(state), agg_node_(agg_node), phys_plan_(phys_plan), device_id_(device_id),
      stream_(stream), override_opts_(override_opts), aqe_driver_opt_(aqe_driver_opt),
      partition_depth_(partition_depth), total_rows_seen_(0ULL), total_groups_produced_(0ULL),
      morsels_consumed_(0u), last_stream_slot_(0u), publish_buffer_id_(0u), publish_ref_count_(0u),
      decomposable_checked_(false), decomposable_ready_(false), has_whole_table_result_(false),
      finalized_(false), partial_rows_accum_(0ULL) {}

GpuAggSink::~GpuAggSink() {}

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
        if (ba.IsDistinct() || ba.filter || (ba.order_bys && !ba.order_bys->orders.empty()) ||
            ba.IsVolatile() || ba.HasSubquery()) return;
        const std::string c = CanonicalFuncName(ba);
        DecompAggSpec sp;
        if (c == "count_star" || c == "count") sp.kind = DECOMP_COUNT;
        else if (c == "sum" || c == "sum_no_overflow") sp.kind = DECOMP_SUM;
        else if (c == "min") sp.kind = DECOMP_MIN;
        else if (c == "max") sp.kind = DECOMP_MAX;
        else if (c == "avg" && ba.children.size() == 1u && ba.return_type.id() == LogicalTypeId::DOUBLE) sp.kind = DECOMP_AVG;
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
            push_pm(CloneMutatedAggExpr(ba, "sum", sum_lt, std::move(cf)), ba, "sum", sum_lt, sum_lt, 0u);
            push_pm(CloneMutatedAggExpr(ba, "count", LogicalType::BIGINT, ba.children[0]->Copy()), ba, "sum", LogicalType::BIGINT, LogicalType::HUGEINT, 1u);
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
    DeviceTable tbl; tbl.row_count = morsel.row_count; tbl.device_id = static_cast<int32_t>(device_id);
    tbl.bindings = !morsel.bindings.empty()
                       ? std::move(morsel.bindings)
                       : ((agg_node_.children.empty() || !agg_node_.children[0])
                              ? agg_node_.output_bindings : agg_node_.children[0]->output_bindings);
    tbl.columns.reserve(morsel.columns.size());
    for (size_t c = 0u; c < morsel.columns.size(); ++c) tbl.columns.push_back(std::move(morsel.columns[c].column));
    if (morsel.has_filter_bitmask && !morsel.filter_bitmask.Empty()) {
        tbl.has_filter_bitmask = true;
        tbl.filter_bitmask = morsel.filter_bitmask.Buffer().Share();
        if (morsel.surviving_rows < morsel.row_count ||
            (morsel.has_row_ids && !morsel.row_ids.Empty())) {
            tbl.has_filter_surviving_count = true;
            tbl.filter_surviving_count = morsel.surviving_rows;
        }
        if (morsel.has_row_ids && !morsel.row_ids.Empty()) {
            tbl.filter_surviving_row_ids = morsel.row_ids.Buffer().Share();
        }
    } else if (morsel.has_row_ids && !morsel.row_ids.Empty()) {
        const uint64_t surv_n = morsel.surviving_rows;
        if (surv_n == 0ULL) return;
        DeviceTable compacted; compacted.row_count = surv_n; compacted.device_id = static_cast<int32_t>(device_id);
        compacted.bindings = std::move(tbl.bindings); compacted.columns.reserve(tbl.columns.size());
        const int32_t *d_ids = morsel.row_ids.As<int32_t>();
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            compacted.columns.push_back(GatherColumn(tbl.columns[c], d_ids, surv_n, false, static_cast<int32_t>(device_id)));
        }
        tbl = std::move(compacted);
    }
    ConsumeDeviceTableMorsel(device_id, stream, stream_slot, std::move(tbl), morsel.is_single_resident_morsel);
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
    device_id_ = device_id; stream_ = stream; finalized_ = true;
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
    total_groups_produced_ = final_tbl.row_count;
    if (partition_depth_ == 0 && !(override_opts_ && override_opts_->has_limit)) {
        RecordMeasuredAggBreakerStats(agg_node_, phys_plan_, aqe_driver_opt_,
                                      final_tbl.row_count, final_tbl.row_count * 24ULL);
    }
    if (registry_opt && publish_buffer_id > 0u && consumer_ref_count > 0u) {
        std::vector<StreamScopedDeviceBuf> empty_bufs;
        registry_opt->Publish(publish_buffer_id, ShareTable(final_tbl), std::move(empty_bufs),
                              consumer_ref_count, device_id_, last_stream_slot_, final_tbl.row_count * 16ULL, nullptr);
    }
    return final_tbl;
}

namespace ops_detail {

// Thin GPU executor for Functional-Dependency & Constant Group-Key Stripping;
// pure AST analysis, ZoneMap interval proofs, and reduced-plan construction live
// in `planner/fd_strip_and_rewriters.{hpp,cpp}`.
bool TryExecuteAggregateWithStrippedGroupKeys(ExecRuntimeState &state, const ExecNode &node,
                                              const GroupedAggExecOptions *override_opts,
                                              CapturedAggWorkTable *captured_work_out,
                                              DeviceTable &out_table) {
    const bool pruned = (override_opts && (override_opts->has_limit || override_opts->min_group_count > 1ULL));
    FdStrippedAggPlan plan;
    if (!TryBuildFdStrippedAggPlan(state.exec_ctx.client, node, pruned, plan)) return false;

    DeviceTable reduced_out = ExecuteAggregateNodeImpl(state, plan.reduced_agg, override_opts, nullptr);
    if (captured_work_out) captured_work_out->valid = false;
    const uint64_t g_rows = reduced_out.row_count;
    if (g_rows == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }

    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();
    const idx_t kDummy = std::numeric_limits<idx_t>::max();
    DeviceTable eval_tbl; eval_tbl.row_count = g_rows; eval_tbl.device_id = state.device_id;
    std::unordered_map<idx_t, idx_t> ref_to_slot;
    for (size_t i = 0u; i < plan.kept_orig_indices.size(); ++i) {
        const size_t ok = plan.kept_orig_indices[i];
        if (!plan.is_canonical_bare[ok]) continue;
        const Expression &ek = *plan.resolved_keys[ok];
        if (ek.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            eval_tbl.bindings.push_back(ek.Cast<BoundColumnRefExpression>().binding);
            eval_tbl.columns.push_back(ShareColumn(reduced_out.columns[i]));
        } else if (ek.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t slot = static_cast<idx_t>(eval_tbl.columns.size());
            ref_to_slot[ek.Cast<BoundReferenceExpression>().index] = slot;
            eval_tbl.bindings.push_back(ColumnBinding(kDummy, slot));
            eval_tbl.columns.push_back(ShareColumn(reduced_out.columns[i]));
        }
    }
    if (eval_tbl.columns.empty() && !reduced_out.columns.empty()) {
        eval_tbl.bindings.push_back(ColumnBinding(kDummy, 0u));
        eval_tbl.columns.push_back(ShareColumn(reduced_out.columns[0]));
    }

    DeviceTable out; out.row_count = g_rows; out.device_id = state.device_id;
    out.bindings = node.output_bindings; out.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (plan.strip_kinds[k] == FdStripKeyKind::KEEP_KEY) {
            out.columns.push_back(std::move(reduced_out.columns[plan.orig_k_to_kept_pos[k]])); continue;
        }
        const Expression &ek = *plan.resolved_keys[k];
        DeviceColumn scol;
        if (ek.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            scol = MakeConstantColumnOnGpu(ek.Cast<BoundConstantExpression>().value, node.output_types[k], g_rows, state.device_id);
        } else if (ek.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                   plan.canonical_bare_bind_to_orig_k.count(PackBindingKey(ek.Cast<BoundColumnRefExpression>().binding))) {
            const size_t bk = plan.canonical_bare_bind_to_orig_k[PackBindingKey(ek.Cast<BoundColumnRefExpression>().binding)];
            scol = ShareColumn(bk < out.columns.size() ? out.columns[bk] : reduced_out.columns[plan.orig_k_to_kept_pos[bk]]);
        } else {
            unique_ptr<Expression> ev = ek.Copy();
            if (!ref_to_slot.empty()) (void)RemapBoundRefsAllowColRefInPlace(*ev, ref_to_slot);
            scol = EvaluateExprOnGpu(state, eval_tbl, *ev, ExprLoweringSite::GROUP_BY_KEY);
        }
        if (scol.logical_type != node.output_types[k]) {
            TenzzaDType dt = scol.dtype; TryMapLogicalTypeToBridgeDType(node.output_types[k], dt);
            if (scol.dtype != dt) scol = CastColumnOnGpu(state, scol, node.output_types[k]); else scol.logical_type = node.output_types[k];
        }
        out.columns.push_back(std::move(scol));
    }
    for (size_t a = 0u; a < num_aggs; ++a) out.columns.push_back(std::move(reduced_out.columns[plan.kept_orig_indices.size() + a]));
    out_table = std::move(out);
    return true;
}

} // namespace ops_detail

DeviceTable GpuAggSink::ExecuteSingleShotCore(DeviceTable &&input_in, CapturedAggWorkTable *captured_work_out) {
    return ExecuteSingleShotWithHints(state_, agg_node_, phys_plan_, override_opts_, aqe_driver_opt_,
                                      partition_depth_, std::move(input_in), nullptr, captured_work_out,
                                      total_rows_seen_, total_groups_produced_);
}

DeviceTable GpuAggSink::ExecuteDirect(CapturedAggWorkTable *captured_work_out, DeviceTable *precomputed_input_or_null) {
    CheckQueryCancelled(state_.exec_ctx.client);
    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state_, &phys_plan_);
    const bool has_limit_opt = (override_opts_ && override_opts_->has_limit);
    const bool no_sec_tb = (!override_opts_ || (override_opts_->sec_tiebreak_flags & 0x01u) == 0u);
    GroupedAggExecOptions aqe_override_opts;
    const GroupedAggExecOptions *eff_override = override_opts_;
    if (agg_node_.est_stats.populated && agg_node_.est_stats.from_runtime_aqe &&
        !agg_node_.groups.empty() && (!override_opts_ || override_opts_->estimated_ndv == 0ULL)) {
        if (override_opts_) aqe_override_opts = *override_opts_;
        aqe_override_opts.estimated_ndv = std::max<uint64_t>(1ULL, agg_node_.est_stats.est_ndv);
        eff_override = &aqe_override_opts;
    }
    auto ret_direct = [&](DeviceTable &&t, bool clear_cap) -> DeviceTable {
        if (clear_cap && captured_work_out) captured_work_out->valid = false;
        total_groups_produced_ = t.row_count;
        if (partition_depth_ == 0 && !has_limit_opt) {
            RecordMeasuredAggBreakerStats(agg_node_, phys_plan_, aqe_driver_opt_, t.row_count, t.row_count * 24ULL);
        }
        return std::move(t);
    };
    auto ret_empty = [&]() -> DeviceTable {
        if (!agg_node_.groups.empty()) RecordEmptyGroupedAggVariant(state_, override_opts_);
        return ret_direct(MakeEmptyTableFromSchema(agg_node_.output_types, agg_node_.output_bindings, state_.device_id), false);
    };
    auto run_child = [&](const std::function<bool()> &fn) -> bool { ScopedAggActivePlanGuard g(state_, nullptr); return fn(); };
    auto exec_child_node = [&](const ExecNode &n) -> DeviceTable { ScopedAggActivePlanGuard g(state_, nullptr); return ExecuteExecNode(state_, n); };

    const bool typed_avg = std::any_of(agg_node_.expressions.begin(), agg_node_.expressions.end(), [](const unique_ptr<Expression> &expr) {
        if (!expr || expr->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = expr->Cast<BoundAggregateExpression>();
        return CanonicalFuncName(agg) == "avg" && !agg.children.empty() && agg_sink_detail::NeedsTypedAvg(agg.children[0]->return_type);
    });
    const bool pref_star = !typed_avg && !is_tier1 &&
        (phys_plan_.fusion_kind == FusionBoundaryPlanKind::JoinProbeExprAgg ||
         agg_node_.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG ||
         agg_node_.opt_prefer_zeromat_star);
    bool tried_star = false;
    DeviceTable fast;
    if (pref_star && !precomputed_input_or_null && !agg_node_.has_extended_aggs && !agg_node_.has_grouping_sets && !has_limit_opt) {
        tried_star = true;
        if (run_child([&]() { return TryExecuteStarJoinAggFusion(state_, agg_node_, fast); })) return ret_direct(std::move(fast), true);
    }
    if (state_.use_morsel_pipeline && !precomputed_input_or_null && !agg_node_.has_extended_aggs && !agg_node_.has_grouping_sets &&
        TryExecuteMorselAggregatePipeline(state_, agg_node_, fast, override_opts_)) return ret_direct(std::move(fast), true);
    if (!is_tier1 && state_.forced_variant.empty() && no_sec_tb) {
        ExecNode ce_agg; std::vector<CaseEnumKeyDict> ce_dicts;
        if (TryBuildCaseEnumRewrittenAggNode(agg_node_, precomputed_input_or_null != nullptr, ce_agg, ce_dicts, &state_.exec_ctx.client)) {
            DeviceTable res = agg_sink_detail::ExecuteAggregateViaGpuAggSink(
                state_, ce_agg, override_opts_, nullptr, precomputed_input_or_null, partition_depth_);
            EnsureHostTableUploadedToGpu(state_, res);
            for (size_t k = 0u; k < ce_dicts.size() && k < res.columns.size(); ++k)
                if (ce_dicts[k].active) res.columns[k] = RemapCaseEnumKeyColumnToVarchar(state_, res.columns[k], ce_dicts[k].dict_vals, ce_dicts[k].orig_type);
            return ret_direct(std::move(res), true);
        }
    }
    if (!agg_node_.has_grouping_sets && NodeHasM4GeneralAggregates(agg_node_)) {
        ScopedAggActivePlanGuard g(state_, nullptr);
        return ret_direct(ExecuteM4GeneralAggregateNode(state_, agg_node_, precomputed_input_or_null), true);
    }
    if (agg_node_.has_extended_aggs || agg_node_.has_grouping_sets) {
        const bool child_is_breaker = !agg_node_.children.empty() && IsPipelineBreakerAggChild(agg_node_.children[0].get());
        if (!is_tier1 && !precomputed_input_or_null && !child_is_breaker && IsPureCheckedWideSumAvgExtAggNode(agg_node_) &&
            TryExecuteFusedExprAggregate(state_, agg_node_, eff_override, captured_work_out, fast)) return ret_direct(std::move(fast), false);
        if (!run_child([&]() { return TryExecuteExtendedOrGroupingSetsAggregate(state_, agg_node_, fast, precomputed_input_or_null); }))
            throw NotImplementedException("Unsupported grouped aggregate contract");
        return ret_direct(std::move(fast), true);
    }
    if (!is_tier1 && !precomputed_input_or_null && !has_limit_opt) {
        if (TryTzdbMetadataCountStar(state_, agg_node_, fast)) return ret_direct(std::move(fast), false);
        const bool disj_cand = !tried_star && state_.forced_variant.empty() && IsDisjunctiveCountStarCandidate(agg_node_);
        if (!typed_avg && !tried_star && (!phys_plan_.cost_selected || state_.forced_variant == "join.partitioned_zeromat" || disj_cand) &&
            run_child([&]() { return TryExecuteStarJoinAggFusion(state_, agg_node_, fast); })) return ret_direct(std::move(fast), true);
    }
    if (!is_tier1 && !precomputed_input_or_null && !agg_node_.is_two_stage_gpu_agg && agg_node_.groups.size() >= 2u && no_sec_tb &&
        TryExecuteAggregateWithStrippedGroupKeys(state_, agg_node_, override_opts_, captured_work_out, fast)) return ret_direct(std::move(fast), false);
    if (!captured_work_out && run_child([&]() { return TryExecuteCompositeCountDistinctAgg(state_, agg_node_, precomputed_input_or_null, override_opts_, fast); }))
        return ret_direct(std::move(fast), false);
    if (!precomputed_input_or_null) {
        if (!is_tier1 && TryExecuteFusedExprAggregate(state_, agg_node_, eff_override, captured_work_out, fast)) return ret_direct(std::move(fast), false);
        if (!has_limit_opt && !captured_work_out && state_.forced_variant.empty() &&
            run_child([&]() { return TryExecuteExtendedOrGroupingSetsAggregate(state_, agg_node_, fast); })) return ret_direct(std::move(fast), false);
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!is_tier1 && !precomputed_input_or_null && !has_limit_opt && TryStoreFilteredCountStar(state_, agg_node_, fast)) return ret_direct(std::move(fast), false);
#endif
    const bool block_a3 = (state_.forced_variant != "agg.a3_compressed_preagg" && has_limit_opt &&
                           override_opts_->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!typed_avg && !is_tier1 && !precomputed_input_or_null && !block_a3 && agg_node_.groups.size() == 1u && no_sec_tb &&
        TryExecuteZeroCopyLocalDictSliceGroupAgg(state_, agg_node_, override_opts_, fast)) return ret_direct(std::move(fast), true);
#endif

    SingleShotKeyHints hints;
    DeviceTable input;
    if (precomputed_input_or_null) {
        hints.from_precomputed_input = true;
        return ret_direct(ExecuteSingleShotWithHints(state_, agg_node_, phys_plan_, override_opts_, aqe_driver_opt_,
                                                     partition_depth_, std::move(*precomputed_input_or_null), &hints,
                                                     captured_work_out, total_rows_seen_, total_groups_produced_), false);
    }

    auto adopt_dict_lift = [&](PreparedDictLiftedAgg &dp) -> bool {
        if (dp.empty_result) return false;
        hints.dict_lifted_input_slot_for_key = std::move(dp.lifted_input_slot_for_key);
        hints.dict_lifted_restore_for_key = std::move(dp.lifted_restore_for_key);
        return true;
    };
    LocalDictPreAggPlan ld_plan;
    if (!typed_avg && !is_tier1 && !block_a3 && AnalyzeLocalDictPreAggPlan(state_, agg_node_, ld_plan)) {
        DeviceTable base_in = exec_child_node(*ld_plan.base_child);
        EnsureHostTableUploadedToGpu(state_, base_in);
        if (base_in.row_count == 0ULL && !agg_node_.groups.empty()) return ret_empty();
        if (TryExecuteLocalDictCompressedPreAgg(state_, agg_node_, ld_plan, base_in, override_opts_, fast)) return ret_direct(std::move(fast), true);
        if (ld_plan.below_filter) {
            base_in = DeviceTable();
            input = exec_child_node(*agg_node_.children[0]);
            EnsureHostTableUploadedToGpu(state_, input);
        } else {
            PreparedDictLiftedAgg dp;
            if (run_child([&]() { return TryPrepareDictLiftedAggInputOnBase(state_, agg_node_, override_opts_, ld_plan.below_projs, base_in, input, dp); })) {
                if (!adopt_dict_lift(dp)) return ret_empty();
            } else {
                const bool celig = IsAggregateEligibleForChunkedVarchar(agg_node_, ld_plan.below_projs, false, is_tier1);
                bool ret_dir = false;
                TryProjectBaseOrChunkedVarcharAgg(state_, agg_node_, ld_plan.below_projs, base_in, override_opts_,
                                                  has_limit_opt, celig, captured_work_out, fast, input, ret_dir);
                if (ret_dir) return ret_direct(std::move(fast), false);
            }
        }
    } else {
        bool prep_sp = false, empty_sp = false;
        if (!is_tier1 && agg_node_.is_two_stage_gpu_agg &&
            run_child([&]() { return TryPrepareTwoStageGpuAggInput(state_, agg_node_, input); })) prep_sp = true;
#ifdef TENZZA_PACKED_VARCHAR_130
        if (!is_tier1 && !prep_sp &&
            run_child([&]() { return TryPrepareFusedCondCaseAggInput(state_, agg_node_, input, hints.pre_eval_keys, hints.has_pre_eval_key, empty_sp); })) prep_sp = true;
#endif
        if (!is_tier1 && !prep_sp &&
            run_child([&]() { return agg_sink_detail::TryPrepareNarrowedExtractProjAggInput(state_, agg_node_, input, hints.narrowed_input_slot_for_key, hints.narrowed_strftime_fmt_for_key, empty_sp); })) prep_sp = true;
        if (prep_sp) {
            if (empty_sp) return ret_empty();
        } else {
            std::vector<const ExecNode *> peeled_projs; const ExecNode *base_child = nullptr;
            agg_sink_detail::PeelProjectionsBelow(agg_node_, 4u, peeled_projs, base_child);
            PreparedDictLiftedAgg dp;
            if (!is_tier1 && base_child &&
                run_child([&]() { return TryPrepareDictLiftedAggInput(state_, agg_node_, override_opts_, peeled_projs, base_child, input, dp); })) {
                if (!adopt_dict_lift(dp)) return ret_empty();
            } else if (base_child && IsAggregateEligibleForChunkedVarchar(agg_node_, peeled_projs, false, is_tier1)) {
                DeviceTable btbl = dp.has_base_table ? std::move(dp.base_table) : exec_child_node(*base_child);
                EnsureHostTableUploadedToGpu(state_, btbl);
                if (btbl.row_count == 0ULL && !agg_node_.groups.empty()) return ret_empty();
                bool ret_dir = false;
                TryProjectBaseOrChunkedVarcharAgg(state_, agg_node_, peeled_projs, btbl, override_opts_,
                                                  has_limit_opt, true, captured_work_out, fast, input, ret_dir);
                if (ret_dir) return ret_direct(std::move(fast), false);
            } else if (dp.has_base_table) {
                input = ApplyProjChain(state_, peeled_projs, std::move(dp.base_table));
            } else {
                input = exec_child_node(*agg_node_.children[0]);
            }
        }
    }

    const bool any_h = !hints.pre_eval_keys.empty() || !hints.narrowed_input_slot_for_key.empty() ||
                       !hints.dict_lifted_input_slot_for_key.empty();
    return ret_direct(ExecuteSingleShotWithHints(state_, agg_node_, phys_plan_, override_opts_, aqe_driver_opt_,
                                                 partition_depth_, std::move(input), any_h ? &hints : nullptr,
                                                 captured_work_out, total_rows_seen_, total_groups_produced_), false);
}

namespace agg_sink_detail {

namespace {

struct ScopedMorselStageRecursionGuard {
    ExecRuntimeState &st; bool prev_morsel; DagCteCache *prev_dag;
    explicit ScopedMorselStageRecursionGuard(ExecRuntimeState &s)
        : st(s), prev_morsel(s.use_morsel_pipeline), prev_dag(s.dag_cte_cache) {
        st.use_morsel_pipeline = false; st.dag_cte_cache = nullptr;
    }
    ~ScopedMorselStageRecursionGuard() { st.use_morsel_pipeline = prev_morsel; st.dag_cte_cache = prev_dag; }
    ScopedMorselStageRecursionGuard(const ScopedMorselStageRecursionGuard &) = delete;
    ScopedMorselStageRecursionGuard &operator=(const ScopedMorselStageRecursionGuard &) = delete;
};

void PackDeviceTableAsGpuMorsel(DeviceTable &&tbl, uint64_t mid, DeviceId dev, TenzzaStream stream,
                                uint32_t slot, bool single_res, GpuMorsel &out) {
    out = GpuMorsel();
    out.morsel_id = mid; out.device_id = dev; out.stream = stream; out.stream_slot = slot;
    out.row_count = tbl.row_count; out.is_single_resident_morsel = single_res;
    out.bindings = std::move(tbl.bindings); out.columns.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        ColumnSlice sl; sl.column = std::move(tbl.columns[c]); sl.row_count = tbl.row_count; sl.device_id = dev;
        out.columns.push_back(std::move(sl));
    }
    if (tbl.has_filter_bitmask && !tbl.filter_bitmask.Empty()) {
        out.filter_bitmask = StreamScopedDeviceBuf(std::move(tbl.filter_bitmask), 0ULL, slot, 0ULL, dev);
        out.has_filter_bitmask = true;
        out.surviving_rows = tbl.has_filter_surviving_count ? tbl.filter_surviving_count : tbl.row_count;
    } else {
        out.surviving_rows = tbl.row_count;
    }
    if (!tbl.filter_surviving_row_ids.Empty()) {
        out.row_ids = StreamScopedDeviceBuf(std::move(tbl.filter_surviving_row_ids), 0ULL, slot, 0ULL, dev);
        out.has_row_ids = true;
    }
}

bool ShouldYieldStreamingAggToFastDirect(ExecRuntimeState &state, const ExecNode &agg_node,
                                         const std::vector<const ExecNode *> &inner_ops,
                                         const ExecNode &leaf_scan,
                                         const GroupedAggExecOptions *override_opts) {
    if (IsAggTier1Base(state, &agg_node.phys_plan) || !state.forced_variant.empty() ||
        leaf_scan.kind != ExecNodeKind::SEQ_SCAN ||
        scan_source_detail::ReadConfiguredMorselRows(state.exec_ctx.client) != 0ULL) {
        return false;
    }
    if (ShouldYieldMorselAggToDictLift(state, agg_node, inner_ops, leaf_scan, override_opts)) return true;
    // Fast ungrouped COUNT(*) / StoreFilteredCountStar / TzdbMetadataCountStar.
    if (agg_node.groups.empty() && !agg_node.expressions.empty()) {
        bool all_cs = true;
        for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
            if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                all_cs = false; break;
            }
            const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            const std::string cn = CanonicalFuncName(ba);
            if (ba.IsDistinct() || ba.filter || !(cn == "count_star" || (cn == "count" && ba.children.empty()))) {
                all_cs = false; break;
            }
        }
        if (all_cs) return true;
    }
    // Fast A3_COMPRESSED_PREAGG / S1SliceAgg.
    LocalDictPreAggPlan tmp_ld;
    if (AnalyzeLocalDictPreAggPlan(state, agg_node, tmp_ld)) return true;
    // Fast FDStrip for multi-key grouped aggs.
    const bool no_sec_tb = (!override_opts || (override_opts->sec_tiebreak_flags & 0x01u) == 0u);
    if (!agg_node.is_two_stage_gpu_agg && agg_node.groups.size() >= 2u && no_sec_tb) {
        const bool pruned = (override_opts && (override_opts->has_limit || override_opts->min_group_count > 1ULL));
        FdStrippedAggPlan tmp_fd;
        if (TryBuildFdStrippedAggPlan(state.exec_ctx.client, agg_node, pruned, tmp_fd)) return true;
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    // Fast resident compressed store scan (FusedExprAgg / AggTinyAlu / S1SliceAgg / A1-A5):
    // yield whenever no wide non-shrink computed VARCHAR transform forces row-group streaming.
    StoreScanSource tmp_src;
    if (TryResolveStoreScanSource(state, leaf_scan, tmp_src)) {
        bool has_wide_vx = false;
        for (size_t i = 0u; !has_wide_vx && i < inner_ops.size(); ++i) {
            if (!inner_ops[i]) continue;
            for (size_t e = 0u; !has_wide_vx && e < inner_ops[i]->expressions.size(); ++e) {
                if (inner_ops[i]->expressions[e] && ExprHasComputedVarcharTransform(*inner_ops[i]->expressions[e], true, false)) has_wide_vx = true;
            }
        }
        for (size_t k = 0u; !has_wide_vx && k < agg_node.groups.size(); ++k) {
            if (agg_node.groups[k] && ExprHasComputedVarcharTransform(*agg_node.groups[k], true, false)) has_wide_vx = true;
        }
        for (size_t a = 0u; !has_wide_vx && a < agg_node.expressions.size(); ++a) {
            if (agg_node.expressions[a] && ExprHasComputedVarcharTransform(*agg_node.expressions[a], true, false)) has_wide_vx = true;
        }
        if (!has_wide_vx) return true;
    }
#endif
    return false;
}

} // namespace

DeviceTable ExecuteAggregateViaGpuAggSink(ExecRuntimeState &state, const ExecNode &node,
                                          const GroupedAggExecOptions *override_opts,
                                          CapturedAggWorkTable *captured_work_out,
                                          DeviceTable *precomputed_input_or_null,
                                          int partition_depth) {
    ScopedAggActivePlanGuard plan_guard(state, &node.phys_plan);
    if (state.use_morsel_pipeline && state.forced_variant.empty() && !precomputed_input_or_null &&
        !captured_work_out && partition_depth == 0 && !node.has_extended_aggs && !node.has_grouping_sets &&
        node.kind == ExecNodeKind::AGGREGATE && node.children.size() == 1u && node.children[0]) {
        std::vector<const ExecNode *> inner_ops; const ExecNode *leaf_scan = nullptr;
        if (scan_source_detail::UnwindLinearScanFilterProjChain(*node.children[0], inner_ops, leaf_scan) && leaf_scan) {
            MorselMode mode = MorselMode::WholeResident; uint64_t mrows = 0ULL; uint32_t nstreams = 2u;
            const bool yield_fast = ShouldYieldStreamingAggToFastDirect(state, node, inner_ops, *leaf_scan, override_opts);
            if (!yield_fast &&
                scan_source_detail::ResolveUnifiedMorselPlan(state, *leaf_scan, mode, mrows, nstreams) &&
                mode == MorselMode::StreamingRowGroup) {
                PipelineStreamContext stream_ctx(static_cast<DeviceId>(state.device_id), nstreams, state.cancel_token_handle);
                DeviceTable streamed_out; uint64_t obs_in = 0ULL, obs_g = 0ULL;
                if (TryExecuteScanFilterAggStageOnPipeline(state, node, stream_ctx, nullptr, streamed_out,
                                                           obs_in, obs_g, override_opts, true)) {
                    return streamed_out;
                }
            }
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

bool TryExecuteScanFilterAggStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                            PipelineStreamContext &stream_ctx,
                                            AqeRuntimeDriver *aqe_driver_opt,
                                            DeviceTable &out_table,
                                            uint64_t &observed_input_rows_out,
                                            uint64_t &observed_groups_out,
                                            const GroupedAggExecOptions *override_opts,
                                            bool require_streaming) {
    std::vector<const ExecNode *> outer_projs;
    const ExecNode *agg_node = PeelOuterProjs(root_node, outer_projs);
    if (!agg_node || agg_node->kind != ExecNodeKind::AGGREGATE || agg_node->children.size() != 1u ||
        !agg_node->children[0]) return false;
    std::vector<const ExecNode *> inner_ops;
    const ExecNode *leaf_scan = nullptr;
    if (!scan_source_detail::UnwindLinearScanFilterProjChain(*agg_node->children[0], inner_ops, leaf_scan) ||
        !leaf_scan) return false;

    ScopedAggActivePlanGuard plan_guard(state, &agg_node->phys_plan);
    MorselMode mode = MorselMode::WholeResident; uint64_t mrows = 0ULL; uint32_t nstreams = 2u;
    (void)scan_source_detail::ResolveUnifiedMorselPlan(state, *leaf_scan, mode, mrows, nstreams);
    const DeviceId dev = static_cast<DeviceId>(state.device_id);
    const int32_t dev_i32 = static_cast<int32_t>(dev);
    // GPU locals declared strictly BEFORE sync_guard so SyncAllNoThrow runs before GPU frees.
    DeviceTable agg_out, morsel;
    GpuAggSink sink(state, *agg_node, agg_node->phys_plan, dev, stream_ctx.GetStream(0u),
                    override_opts, aqe_driver_opt, 0);
    ScopedAggStreamSyncFirstGuard sync_guard(stream_ctx);

    const bool yield_fast = !require_streaming &&
                            ShouldYieldStreamingAggToFastDirect(state, *agg_node, inner_ops, *leaf_scan, override_opts);
    const bool can_stream = (!yield_fast && mode == MorselMode::StreamingRowGroup && sink.CanDecomposeRollingMerge() &&
                             !agg_node->has_extended_aggs && !agg_node->has_grouping_sets);
    if (require_streaming && !can_stream) return false;

    if (can_stream) {
        // Construct GpuScanSource BEFORE clearing use_morsel_pipeline (keeps StreamingRowGroup);
        // pass stacked_filter_opt=nullptr and keep ALL inner_ops intact for non-SEQ_SCAN leaves too.
        GpuScanSource src(state, *leaf_scan, nullptr, &leaf_scan->phys_plan, true);
        ScopedAggStreamSyncFirstGuard scan_sync_guard(stream_ctx);
        ScopedMorselStageRecursionGuard rec_guard(state);
        const fused_stage_op::FusedStageExecContext fctx(state, &agg_node->phys_plan);
        uint64_t cur_mrows = (mrows > 0ULL) ? mrows : 1966080ULL;
        const uint64_t kAlign = 16384ULL, kFloor = 16384ULL;
        uint32_t midx = 0u; bool single_res = false;
        while (src.NextDeviceTableMorsel(dev, stream_ctx.GetStream(midx % stream_ctx.NumStreams()),
                                         midx % stream_ctx.NumStreams(), cur_mrows, morsel, single_res)) {
            CheckQueryCancelled(state.exec_ctx.client);
            const uint32_t slot = midx % stream_ctx.NumStreams();
            TenzzaStream strm = stream_ctx.GetStream(slot);
            bool overflow_consumed = false;
            if (morsel.row_count > 0ULL && !inner_ops.empty()) {
                try {
                    ScopedAggActivePlanGuard inner_plan_guard(state, nullptr);
                    DeviceTable next = scan_source_detail::ApplyLinearUnaryOpsOnMorsel(state, inner_ops, ShareTable(morsel));
                    morsel = std::move(next);
                } catch (const FlatVarcharOverflowException &) {
                    EnsureHostTableUploadedToGpu(state, morsel);
                    EnsureCompactedOnGpu(morsel, dev_i32);
                    const uint64_t total_m = morsel.row_count;
                    const uint64_t init_sub = std::max<uint64_t>(kFloor, ((total_m / 2ULL) / kAlign) * kAlign);
                    fused_stage_op::StreamChunkedRowsWithOverflowRetry(
                        fctx, total_m, init_sub, kFloor, kAlign, "scan_filter_agg_morsel",
                        [&](uint64_t pos, uint64_t chunk_n) {
                            ScopedAggActivePlanGuard inner_plan_guard(state, nullptr);
                            DeviceTable sub = scan_source_detail::ApplyLinearUnaryOpsOnMorsel(
                                state, inner_ops, SliceTable(morsel, pos, chunk_n, dev_i32));
                            if (sub.row_count > 0ULL) {
                                GpuMorsel gm;
                                PackDeviceTableAsGpuMorsel(std::move(sub), midx, dev, strm, slot, false, gm);
                                sink.ConsumeMorsel(dev, strm, slot, std::move(gm));
                            }
                        });
                    if (cur_mrows > kFloor) cur_mrows = std::max<uint64_t>(kFloor, ((cur_mrows / 2ULL) / kAlign) * kAlign);
                    morsel = DeviceTable();
                    overflow_consumed = true;
                }
            }
            if (!overflow_consumed && morsel.row_count > 0ULL) {
                GpuMorsel gm;
                PackDeviceTableAsGpuMorsel(std::move(morsel), midx, dev, strm, slot, single_res && src.IsExhausted(), gm);
                sink.ConsumeMorsel(dev, strm, slot, std::move(gm));
            }
            morsel = DeviceTable();
            stream_ctx.SyncSlot(slot);
            ++midx;
        }
        stream_ctx.SyncAll();
        agg_out = sink.FinalizeTable(dev, stream_ctx.GetStream(0u), nullptr, 0u, 0u);
    } else {
        agg_out = sink.ExecuteDirect(nullptr, nullptr);
    }
    agg_out = ApplyProjChain(state, outer_projs, std::move(agg_out));
    observed_input_rows_out = sink.TotalRowsSeen();
    observed_groups_out = agg_out.row_count;
    out_table = std::move(agg_out);
    return true;
}

bool TryExecuteTopNAggStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                      PipelineStreamContext &stream_ctx,
                                      AqeRuntimeDriver *aqe_driver_opt,
                                      DeviceTable &out_table,
                                      uint64_t &observed_input_rows_out,
                                      uint64_t &observed_groups_out) {
    (void)aqe_driver_opt;
    std::vector<const ExecNode *> outer_projs;
    const ExecNode *topn_node = nullptr, *agg_node = nullptr;
    if (!UnwindOuterProjsToTopNOverAgg(root_node, outer_projs, topn_node, agg_node)) return false;
    const bool is_tier1 = IsAggTier1Base(state, &topn_node->phys_plan) || IsAggTier1Base(state, &agg_node->phys_plan);
    DeviceTable stage_out;
    ScopedAggStreamSyncFirstGuard sync_guard(stream_ctx);
    bool handled = false;
    {
        ScopedAggActivePlanGuard clear_plan_guard(state, nullptr);
        handled = (!is_tier1 && TryExecuteTopNOverAggregate(state, *topn_node, stage_out)) ||
                  TryExecutePartitionedChunkedTopNOverAgg(state, *topn_node, stage_out) ||
                  TryExecutePartitionedTopNOverDistinctAgg(state, *topn_node, stage_out, 0);
    }
    if (!handled) return false;
    stage_out = ApplyProjChain(state, outer_projs, std::move(stage_out));
    observed_input_rows_out = agg_node->est_stats.populated ? agg_node->est_stats.est_rows : 0ULL;
    observed_groups_out = stage_out.row_count;
    out_table = std::move(stage_out);
    return true;
}

} // namespace agg_sink_detail

} // namespace tenzza
} // namespace duckdb
