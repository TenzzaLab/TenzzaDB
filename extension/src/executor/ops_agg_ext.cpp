// SPDX-License-Identifier: Apache-2.0
// Partition mask changes are licensed under LicenseRef-MITNAR-1.0.
// The quantile ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Native GPU execution for extended aggregates, exact composite grouping, mixed standard +
// extended aggregates, universal per-aggregate FILTER (WHERE ...), GROUPING SETS / ROLLUP / CUBE
// + GROUPING(...) bitmask materialization, and multi-table GPU concatenation.
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "executor/ops_agg_ext.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/agg_temporal_quantile.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "abi/table_concat_bridge.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/column_type.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fragment_pushdown.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace gpu_micro;

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace ops_detail {
DeviceColumn GatherNestedAggWinnerOnGpu(ExecRuntimeState &state, const DeviceColumn &orig_nested,
                                        const DeviceColumn &win_ids_col, uint64_t out_n);
void PrepareNestedExtAggRewrite(ExecRuntimeState &state, const DeviceTable &work_table,
                                const std::vector<uint8_t> &encoded_nested_col,
                                std::vector<TenzzaColumnView> &work_views,
                                std::vector<TenzzaAggSpec> &eff_agg_specs,
                                std::vector<TenzzaAggExtSpec> &eff_ext_specs,
                                std::vector<LogicalType> &eff_out_agg_types,
                                std::vector<TenzzaDType> &eff_out_agg_dtypes,
                                std::vector<int32_t> &nested_agg_orig_col,
                                std::vector<DeviceColumn> &nested_row_id_holders,
                                bool &eff_batch_has_ext);
} // namespace ops_detail

namespace {

inline const Expression &PeelLosslessFloatCast(const Expression &expr) { return agg_sink_detail::PeelLosslessFloatCast(expr); }
inline void ShareInputFilterBitmask(const DeviceTable &src, DeviceTable &dst) { ops_detail::ShareFilterBitmaskMeta(src, dst); }

void RecordExecutedAggVariant(ExecRuntimeState &state, int32_t executed_variant, bool ungrouped) {
    if (ungrouped) {
        const bool t1 = agg_sink_detail::IsAggTier1Base(state, state.active_node_plan);
        state.RecordVariant(t1 ? "agg.a4_global_hash" : "agg.a0_tree_rle",
                            t1 ? "grouped_aggregate_scan" : "ungrouped_fixed_aggregate");
        return;
    }
    agg_sink_detail::RecordExecutedAggVariantCode(state, executed_variant);
}

struct ExtAggSpecBatch {
    std::vector<TenzzaAggSpec> aggs;
    std::vector<TenzzaAggExtSpec> exts;
    std::vector<LogicalType> types;
    std::vector<TenzzaDType> dtypes;
    std::vector<uint64_t> vcaps;
    bool has_ext = false;
    void Clear() { aggs.clear(); exts.clear(); types.clear(); dtypes.clear(); vcaps.clear(); has_ext = false; }
    void Push(TenzzaAggOpKind op, uint32_t vcol, uint8_t hfm, uint64_t *fm_ptr, const TenzzaAggExtSpec *ext,
              bool is_ext, const LogicalType &lt, TenzzaDType dt, uint64_t vcap) {
        TenzzaAggSpec as{}; as.agg_op = static_cast<int32_t>(op); as.value_col_idx = vcol;
        as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO; as.has_filter_mask = hfm; as.d_filter_bitmask_or_null = fm_ptr;
        TenzzaAggExtSpec es{}; if (ext) es = *ext; else es.order_col_idx = std::numeric_limits<uint32_t>::max();
        has_ext = has_ext || is_ext || (op >= TENZZA_AGG_OP_ARG_MIN);
        aggs.push_back(as); exts.push_back(es); types.push_back(lt); dtypes.push_back(dt); vcaps.push_back(vcap);
    }
    ExtAggSpecBatch Slice(size_t off, size_t end, bool slice_ext) const {
        ExtAggSpecBatch sub;
        sub.aggs.assign(aggs.begin() + off, aggs.begin() + end); sub.exts.assign(exts.begin() + off, exts.begin() + end);
        sub.types.assign(types.begin() + off, types.begin() + end); sub.dtypes.assign(dtypes.begin() + off, dtypes.begin() + end);
        sub.vcaps.assign(vcaps.begin() + off, vcaps.begin() + end); sub.has_ext = slice_ext;
        return sub;
    }
};

struct PreparedExtAggItem {
    TenzzaAggOpKind agg_op = TENZZA_AGG_OP_COUNT_STAR;
    bool is_extended_op = false, has_value_col = false, has_order_col = false, has_filter_mask = false;
    uint32_t value_col_idx = 0u;
    DeviceBuffer filter_bitmask;
    TenzzaAggExtSpec ext_spec;
    LogicalType return_type = LogicalType::BIGINT, kernel_out_type = LogicalType::BIGINT;
    TenzzaDType kernel_out_dtype = TENZZA_DTYPE_I64;
    uint64_t varchar_out_cap = 0ULL;
    bool typed_avg = false;
    bool has_interval_quantile_gather = false;
    DeviceColumn interval_quantile_sorted_src;
    PreparedExtAggItem() : ext_spec() { ext_spec.order_col_idx = std::numeric_limits<uint32_t>::max(); ext_spec.quantile_q = 0.5; }
};

const DeviceColumn *DirectFilterInput(const DeviceTable &in, const Expression &expr) {
    size_t idx = 0u;
    return (fused_stage_op::ResolveBoundColSlot(in, expr, idx) && in.columns[idx].dtype == TENZZA_DTYPE_BOOL) ? &in.columns[idx] : nullptr;
}
bool SameFilterInput(const DeviceColumn *a, const DeviceColumn *b) {
    if (!a || !b || a->row_count != b->row_count || a->device_id != b->device_id ||
        a->storage_kind != b->storage_kind || a->has_nulls != b->has_nulls) return false;
    if (a->IsDeferredLineage() || b->IsDeferredLineage()) {
        return a->IsDeferredLineage() && b->IsDeferredLineage() &&
               a->deferred_source == b->deferred_source && a->deferred_col_idx == b->deferred_col_idx &&
               a->indexed_row_ids.AllocId() == b->indexed_row_ids.AllocId() &&
               a->indexed_allow_null_sentinel == b->indexed_allow_null_sentinel;
    }
    return a->IsStoreRef() ? (a->ref_table_hash == b->ref_table_hash && a->ref_col_idx == b->ref_col_idx &&
                              a->ref_table_rows == b->ref_table_rows &&
                              a->indexed_row_ids.AllocId() == b->indexed_row_ids.AllocId() &&
                              a->indexed_allow_null_sentinel == b->indexed_allow_null_sentinel)
                           : (!a->data.Empty() && a->data.Data() == b->data.Data() && a->valid_bits.Data() == b->valid_bits.Data());
}
void BuildActiveGroupMap(const GroupingSet &gs, std::vector<idx_t> &act, std::unordered_map<idx_t, size_t> &pos) {
    act.clear(); pos.clear();
    for (auto it = gs.begin(); it != gs.end(); ++it) { pos[*it] = act.size(); act.push_back(*it); }
}
void CastKeysToExpectedOutputTypes(ExecRuntimeState &st, const ExecNode &node, const std::vector<idx_t> &act, std::vector<DeviceColumn> &kcols) {
    for (size_t k = 0u; k < act.size(); ++k) {
        const idx_t gi = act[k];
        const LogicalType &et = (gi < node.output_types.size()) ? node.output_types[gi] : node.groups[gi]->return_type;
        if (kcols[k].logical_type != et) kcols[k] = CastColumnOnGpu(st, kcols[k], et);
    }
}

bool PreferSharedIntegerGroup(const ExecNode &node) {
    if (node.kind != ExecNodeKind::AGGREGATE || node.groups.size() < 2u || node.children.size() != 1u || !node.children[0] ||
        node.is_two_stage_gpu_agg || node.expressions.size() < 2u || node.extended_agg_specs.size() != node.expressions.size()) return false;
    for (const auto &g : node.groups) if (!g || !ResolveColumnType(g->return_type).InlineFixed64() || g->IsVolatile() || g->HasSubquery()) return false;
    bool arith = false, shared = false;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        const TenzzaAggOpKind op = node.extended_agg_specs[i].agg_op;
        if (op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (op != TENZZA_AGG_OP_SUM_I128 && op != TENZZA_AGG_OP_COUNT && op != TENZZA_AGG_OP_AVG) return false;
        const auto &agg = node.expressions[i]->Cast<BoundAggregateExpression>();
        if (agg.children.size() != 1u || !agg.children[0] || agg.IsDistinct() || agg.children[0]->IsVolatile() ||
            agg.children[0]->HasSubquery() || (agg.filter && agg.filter->IsVolatile())) return false;
        const ColumnTypeInfo info = ResolveColumnType(agg.children[0]->return_type);
        if (!info.InlineFixed64() || info.dtype == TENZZA_DTYPE_F32 || info.dtype == TENZZA_DTYPE_F64) return false;
        arith = arith || (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_AVG);
        for (size_t j = i - i % TENZZA_AGG_MAX_AGGS; !shared && j < i; ++j) {
            const auto &prior = node.expressions[j]->Cast<BoundAggregateExpression>();
            if (static_cast<bool>(prior.filter) == static_cast<bool>(agg.filter) && (!agg.filter || agg.filter->Equals(*prior.filter)))
                shared = prior.children.empty() || agg.children[0]->Equals(*prior.children[0]);
        }
    }
    return arith && (shared || node.expressions.size() >= 3u);
}

uint64_t ComputeKeySpecsFixedDomainCap(const DeviceTable &work_table, const std::vector<TenzzaAggKeySpec> &key_specs, uint64_t row_cap) {
    if (key_specs.empty() || !row_cap) return row_cap;
    uint64_t prod = 1ULL;
    for (size_t k = 0u; k < key_specs.size(); ++k) {
        if (key_specs[k].col_idx >= work_table.columns.size()) return row_cap;
        const DeviceColumn &col = work_table.columns[key_specs[k].col_idx];
        if (col.IsNativeNested()) return row_cap;
        const uint64_t base = (col.dtype == TENZZA_DTYPE_BOOL) ? 2ULL : ((col.dtype == TENZZA_DTYPE_I8 || col.dtype == TENZZA_DTYPE_U8) ? 256ULL : ((col.dtype == TENZZA_DTYPE_I16 || col.dtype == TENZZA_DTYPE_U16) ? 65536ULL : 0ULL));
        if (!base) return row_cap;
        const uint64_t dom = col.has_nulls ? (base + 1ULL) : base;
        if (prod > 65537ULL / dom) return row_cap;
        prod *= dom;
    }
    return std::min<uint64_t>(prod, row_cap);
}

uint64_t ComputeKeyExprsFixedDomainCap(const std::vector<const Expression *> &kexprs, uint64_t row_cap) {
    if (kexprs.empty() || !row_cap) return row_cap;
    uint64_t prod = 1ULL;
    for (size_t k = 0u; k < kexprs.size(); ++k) {
        if (!kexprs[k]) return row_cap;
        const LogicalTypeId id = kexprs[k]->return_type.id();
        const uint64_t dom = (id == LogicalTypeId::BOOLEAN) ? 3ULL : ((id == LogicalTypeId::TINYINT || id == LogicalTypeId::UTINYINT) ? 257ULL : ((id == LogicalTypeId::SMALLINT || id == LogicalTypeId::USMALLINT) ? 65537ULL : 0ULL));
        if (!dom || prod > 65537ULL / dom) return row_cap;
        prod *= dom;
    }
    return std::min<uint64_t>(prod, row_cap);
}

void RunExtendedAggBatchWithRetry(ExecRuntimeState &state, const DeviceTable &work_table, const std::vector<TenzzaAggKeySpec> &key_specs,
                                  const ExtAggSpecBatch &batch, uint64_t ndv_hint, bool materialize_keys,
                                  std::vector<DeviceColumn> &out_key_cols, std::vector<DeviceColumn> &out_agg_cols,
                                  TenzzaAggResultDesc &final_res, DeviceBuffer *reps_out = nullptr, bool shared_std_a4 = false,
                                  uint64_t exact_ndv_bound = 0ULL) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const bool batch_ext = batch.has_ext || shared_std_a4;
    if (batch_ext && !api.HasGroupedAggExt()) throw NotImplementedException("Native GPU tenzza_agg_eval_ext symbol unavailable");
    if (!batch_ext && !api.HasGroupedAgg()) throw NotImplementedException("Native GPU tenzza_agg_eval symbol unavailable");

    std::vector<DeviceColumn> mat_holders, nested_rid_holders; std::vector<uint8_t> enc_nested;
    std::vector<const DeviceColumn *> eff_cols; std::vector<TenzzaColumnView> work_views;
    agg_sink_detail::PrepareWorkTableViews(state, work_table, batch.aggs, &batch.exts, true, batch_ext, true, mat_holders, enc_nested, eff_cols, work_views);
    std::vector<TenzzaAggSpec> eff_aggs = batch.aggs; std::vector<TenzzaAggExtSpec> eff_exts = batch.exts;
    std::vector<LogicalType> eff_types = batch.types; std::vector<TenzzaDType> eff_dts = batch.dtypes;
    std::vector<int32_t> nested_orig; bool eff_ext = batch_ext;
    ops_detail::PrepareNestedExtAggRewrite(state, work_table, enc_nested, work_views, eff_aggs, eff_exts, eff_types, eff_dts, nested_orig, nested_rid_holders, eff_ext);
    const bool has_nested_ext = (eff_ext && !batch_ext) || std::any_of(nested_orig.begin(), nested_orig.end(), [](int32_t v) { return v >= 0; });
    if (eff_ext && !api.HasGroupedAggExt()) throw NotImplementedException("Native GPU tenzza_agg_eval_ext symbol unavailable");

    TenzzaTableDesc wdesc{}; wdesc.num_cols = static_cast<uint32_t>(work_views.size()); wdesc.row_count = work_table.row_count; wdesc.cols = work_views.empty() ? nullptr : work_views.data();
    const bool tier1 = agg_sink_detail::IsAggTier1Base(state, state.active_node_plan);
    TenzzaAggPlanDesc plan{};
    plan.variant_hint = (shared_std_a4 || (tier1 && !key_specs.empty())) ? TENZZA_AGG_VARIANT_A4_GLOBAL_HASH : TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = static_cast<uint32_t>(key_specs.size()); plan.num_aggs = static_cast<uint32_t>(batch.aggs.size());
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = key_specs.empty() ? nullptr : key_specs.data(); plan.aggs = eff_aggs.empty() ? nullptr : eff_aggs.data();
    plan.d_global_filter_bitmask_or_null = work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;

    const uint64_t eff_rows = (work_table.has_filter_bitmask && work_table.has_filter_surviving_count && work_table.filter_surviving_count <= work_table.row_count) ? work_table.filter_surviving_count : work_table.row_count;
    const uint64_t max_grps = (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, eff_rows);
    const uint64_t init_floor = (batch_ext && plan.num_keys > 1u) ? 256ULL : 64ULL;
    bool need_rep = false; uint64_t bytes_per_group = 0ULL;
    uint64_t cap = agg_sink_detail::ComputeInitialAggGroupCap(state.device_id, eff_rows, ndv_hint, false, 0ULL, false, materialize_keys,
        reps_out != nullptr, key_specs, key_specs, enc_nested, eff_cols, eff_dts, nullptr, nullptr, init_floor, false, need_rep, bytes_per_group);
    const uint64_t dom_cap = ComputeKeySpecsFixedDomainCap(work_table, key_specs, eff_rows);
    bool any_varchar_key = false;
    for (size_t k = 0u; k < key_specs.size() && !any_varchar_key; ++k)
        any_varchar_key = (key_specs[k].col_idx < work_table.columns.size() && work_table.columns[key_specs[k].col_idx].dtype == TENZZA_DTYPE_VARCHAR);
    const bool tiny_fixed_domain = (!any_varchar_key && dom_cap <= 65537ULL);
    const uint64_t bounded_r = std::min<uint64_t>(eff_rows, dom_cap);
    const uint64_t eff_g = tiny_fixed_domain ? bounded_r : ((exact_ndv_bound > 0ULL) ? std::min<uint64_t>(exact_ndv_bound, bounded_r) : bounded_r);
    uint64_t a4_bpg = 36ULL;
    for (size_t k = 0u; k < key_specs.size(); ++k) {
        const uint32_t ci = key_specs[k].col_idx; if (ci >= eff_cols.size() || !eff_cols[ci]) continue;
        const DeviceColumn *c = eff_cols[ci];
        uint64_t kb = 9ULL;
        if (c->dtype == TENZZA_DTYPE_VARCHAR) {
            const uint64_t avg_s = c->IsTransientDict() ? 4ULL : ((!c->IsStoreRef() && c->row_count && c->byte_count) ? std::max<uint64_t>(8ULL, std::min<uint64_t>(128ULL, (c->byte_count + c->row_count - 1ULL) / c->row_count)) : 24ULL);
            kb = avg_s + 5ULL;
        } else { const uint64_t eb = DTypeElementBytes(c->dtype); kb = (eb ? eb : 8ULL) + 1ULL; }
        a4_bpg = agg_sink_detail::SaturatingAddU64(a4_bpg, kb);
    }
    for (size_t a = 0u; a < eff_dts.size(); ++a)
        a4_bpg = agg_sink_detail::SaturatingAddU64(a4_bpg, ((eff_dts[a] == TENZZA_DTYPE_VARCHAR) ? 32ULL : std::max<uint64_t>(8ULL, DTypeElementBytes(eff_dts[a]))) + 16ULL);
    const uint64_t aqe_bpg = (bytes_per_group > 0ULL) ? std::min<uint64_t>(bytes_per_group, a4_bpg) : a4_bpg;
    const bool aqe_elig = !tiny_fixed_domain && !batch.has_ext && !has_nested_ext && plan.num_keys && state.forced_variant.empty() && aqe_bpg && api.HasGroupedAgg();
    auto maybe_a5 = [&](uint64_t g) {
        const AqeAggModeDecision d = AqeRuntimeDriver::SelectAqeAggMode(g, aqe_bpg, QueryLiveArbitratorHeadroomBytes(state.device_id), false, 0ULL, state.active_node_plan ? state.active_node_plan->pipeline_stage_id : 0u, state.profiler);
        if (d.use_radix_partition) { eff_ext = false; plan.variant_hint = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED; return true; }
        return false;
    };
    if (aqe_elig && !maybe_a5(eff_g) && plan.num_keys >= 2u && any_varchar_key && plan.variant_hint == TENZZA_AGG_VARIANT_AUTO)
        plan.variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    uint64_t vboost = 1ULL; DeviceBuffer d_rep; std::vector<uint64_t> min_kvc, min_avc;

    for (int att = 0; att < 24; ++att) {
        plan.ndv_hint = (att > 0) ? cap : ((ndv_hint > 0ULL) ? std::min<uint64_t>(max_grps, ndv_hint) : 0ULL);
        if (batch_ext && plan.num_keys > 1u && plan.ndv_hint && plan.ndv_hint < init_floor) plan.ndv_hint = std::min<uint64_t>(max_grps, init_floor);
        if (need_rep) d_rep.Allocate(cap * sizeof(uint32_t), state.device_id); else d_rep.Reset();
        bool any_vc = false; uint64_t max_vc = 0ULL; std::vector<TenzzaColumnView> okv, oav;
        agg_sink_detail::AllocateAggOutputCols(state.device_id, cap, vboost, materialize_keys, key_specs, eff_aggs, eff_cols,
            eff_types, eff_dts, batch.vcaps, nullptr, nullptr, nullptr, out_key_cols, okv, out_agg_cols, oav, any_vc, max_vc, &min_kvc, &min_avc);
        std::vector<uint64_t> alloc_kvc(okv.size(), 0ULL), alloc_avc(oav.size(), 0ULL);
        for (size_t k = 0u; k < okv.size(); ++k) alloc_kvc[k] = okv[k].byte_count;
        for (size_t a = 0u; a < oav.size(); ++a) alloc_avc[a] = oav[a].byte_count;
        final_res = TenzzaAggResultDesc{}; final_res.capacity_groups = cap; final_res.d_rep_row_ids_out = need_rep ? d_rep.As<uint32_t>() : nullptr;
        final_res.out_key_cols = okv.empty() ? nullptr : okv.data(); final_res.out_agg_cols = oav.empty() ? nullptr : oav.data();
        const int32_t rc = eff_ext ? api.agg_eval_ext(&wdesc, &plan, eff_exts.empty() ? nullptr : eff_exts.data(), &final_res, state.device_id)
                                   : api.agg_eval(&wdesc, &plan, &final_res, state.device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            if (!agg_sink_detail::HandleAggBufferTooSmall(final_res.out_num_groups, max_grps, any_vc, max_vc, false, cap, vboost, false, &okv, &oav, &alloc_kvc, &alloc_avc, &min_kvc, &min_avc)) {
                if (any_vc) throw NotImplementedException("Extended GPU grouped aggregation VARCHAR output exceeds 32-bit flat buffer limit");
                ThrowOnAggStatus(rc);
            }
            out_key_cols.clear(); out_agg_cols.clear(); d_rep.Reset();
            if (aqe_elig && plan.variant_hint != TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) maybe_a5(cap);
            continue;
        }
        ThrowOnAggStatus(rc);
        const uint64_t og = final_res.out_num_groups;
        for (size_t k = 0u; k < out_key_cols.size(); ++k) {
            if (k < key_specs.size() && key_specs[k].col_idx < enc_nested.size() && enc_nested[key_specs[k].col_idx])
                out_key_cols[k] = GatherColumn(work_table.columns[key_specs[k].col_idx], d_rep.As<int32_t>(), og, false, state.device_id);
            else { out_key_cols[k].row_count = og; out_key_cols[k].byte_count = okv[k].byte_count; out_key_cols[k].has_nulls = (okv[k].has_nulls != 0u); }
        }
        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = og; out_agg_cols[a].byte_count = oav[a].byte_count; out_agg_cols[a].has_nulls = (oav[a].has_nulls != 0u);
            if (a < nested_orig.size() && nested_orig[a] >= 0)
                out_agg_cols[a] = ops_detail::GatherNestedAggWinnerOnGpu(state, work_table.columns[static_cast<uint32_t>(nested_orig[a])], out_agg_cols[a], og);
        }
        RecordExecutedAggVariant(state, final_res.executed_variant, plan.num_keys == 0u);
        state.RecordKernelLaunch(1ULL);
        if (reps_out) *reps_out = std::move(d_rep);
        return;
    }
    throw InternalException("Extended GPU grouped aggregation exceeded buffer-growth retry limit");
}

struct AggExprEvalCache {
    struct CachedCol { const Expression *expr; DeviceColumn col; };
    struct CachedFilter { const Expression *expr; const DeviceColumn *direct_in; DeviceBuffer bm; };
    std::vector<CachedCol> cols; std::vector<CachedFilter> filters;
    void Clear() { cols.clear(); filters.clear(); }
    static bool Cacheable(const Expression &e) { return !e.IsVolatile() && !e.HasSubquery() && !e.HasParameter() && !ExprContainsErrorFunction(e); }
    DeviceColumn EvalExprCached(ExecRuntimeState &st, const DeviceTable &in, const Expression &e, ExprLoweringSite site) {
        const bool ok = Cacheable(e);
        if (ok) for (const auto &c : cols) if (c.expr->return_type == e.return_type && c.expr->Equals(e)) return ShareColumn(c.col);
        DeviceColumn ev = EvaluateExprOnGpu(st, in, e, site);
        if (ok) cols.push_back(CachedCol{&e, ShareColumn(ev)});
        return ev;
    }
    DeviceBuffer EvalFilterBitmaskCached(ExecRuntimeState &st, const DeviceTable &in, const Expression &fe) {
        const bool ok = Cacheable(fe); const DeviceColumn *src = ok ? DirectFilterInput(in, fe) : nullptr;
        if (ok) for (const auto &f : filters) if (SameFilterInput(f.direct_in, src) || f.expr->Equals(fe)) return f.bm.Share();
        DeviceColumn fc = EvaluateExprOnGpu(st, in, fe, ExprLoweringSite::AGG_FILTER);
        if (fc.dtype != TENZZA_DTYPE_BOOL) fc = CastColumnOnGpu(st, fc, LogicalType::BOOLEAN);
        DeviceBuffer mask = PackBoolColumnToBitmaskOnGpu(fc, st.device_id);
        if (ok) filters.push_back(CachedFilter{&fe, src, mask.Share()});
        return mask;
    }
};

template <typename EvalFn>
bool EvalWithLazyBitmaskCompactRetry(ExecRuntimeState &st, DeviceTable &in, AggExprEvalCache &cache, EvalFn fn) {
    for (int pass = 0; pass < 2; ++pass) {
        try { fn(); return true; }
        catch (const OutOfRangeException &) { if (pass != 0 || !in.has_filter_bitmask) throw; }
        catch (const ConversionException &) { if (pass != 0 || !in.has_filter_bitmask) throw; }
        EnsureCompactedOnGpu(in, st.device_id); cache.Clear();
        if (in.row_count == 0ULL) return false;
    }
    return true;
}

void CompactInputIfErrorExpr(ExecRuntimeState &st, const ExecNode &node, const std::vector<idx_t> &act, DeviceTable &in, AggExprEvalCache &cache) {
    if (!in.has_filter_bitmask) return;
    bool need = false;
    for (idx_t gi : act) if (node.groups[gi] && ExprContainsErrorFunction(*node.groups[gi])) { need = true; break; }
    for (size_t a = 0u; !need && a < node.expressions.size(); ++a) {
        const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        for (const auto &c : ba.children) if (c && ExprContainsErrorFunction(*c)) need = true;
        if (!need && ba.filter && ExprContainsErrorFunction(*ba.filter)) need = true;
    }
    if (need) { EnsureCompactedOnGpu(in, st.device_id); cache.Clear(); }
}

DeviceTable BuildGroupingSetOutputTable(ExecRuntimeState &st, const ExecNode &node, const GroupingSet &gs,
                                        const std::unordered_map<idx_t, size_t> &gpos, std::vector<DeviceColumn> &sk,
                                        std::vector<DeviceColumn> &sa, uint64_t sr) {
    const size_t G = node.groups.size(), A = node.expressions.size(), F = node.grouping_functions.size();
    DeviceTable t; t.row_count = sr; t.device_id = st.device_id; t.bindings = node.output_bindings; t.columns.reserve(G + A + F);
    for (idx_t g = 0; g < G; ++g) {
        const LogicalType &gt = (g < node.output_types.size()) ? node.output_types[g] : node.groups[g]->return_type;
        auto it = gpos.find(g);
        t.columns.push_back((it != gpos.end()) ? std::move(sk[it->second]) : MakeAllNullColumnOnGpu(gt, sr, st.device_id));
    }
    for (size_t a = 0u; a < A; ++a) t.columns.push_back(std::move(sa[a]));
    for (size_t f = 0u; f < F; ++f) {
        const LogicalType &ft = (G + A + f < node.output_types.size()) ? node.output_types[G + A + f] : LogicalType::BIGINT;
        t.columns.push_back(MakeConstantColumnOnGpu(Value::BIGINT(ComputeGroupingFunctionValue(gs, node.grouping_functions[f])), ft, sr, st.device_id));
    }
    return t;
}

struct RollupAggPlanItem {
    TenzzaAggOpKind orig_op = TENZZA_AGG_OP_COUNT_STAR, finest_op0 = TENZZA_AGG_OP_COUNT_STAR, rollup_op0 = TENZZA_AGG_OP_SUM_I128;
    LogicalType finest_type0 = LogicalType::BIGINT, rollup_type0 = LogicalType::HUGEINT, return_type = LogicalType::BIGINT;
    TenzzaDType finest_dtype0 = TENZZA_DTYPE_I64, rollup_dtype0 = TENZZA_DTYPE_I128;
    size_t partial_idx0 = 0u, partial_idx1 = 0u;
    bool has_second_partial = false, need_dec_f64_cast = false, cast_val_to_return = false;
    uint8_t decimal_post_scale = 0u;
};

bool ResolveExtendedAggSpecForNode(const ExecNode &node, size_t a, const BoundAggregateExpression &ba,
                                   ExecExtendedAggSpec &out, std::string *fail = nullptr) {
    if (a < node.extended_agg_specs.size()) { out = node.extended_agg_specs[a]; return true; }
    ExtendedAggItemDesc ci;
    if (!TryClassifyExtendedAggregate(ba, ci, true)) { if (fail) *fail = ci.fail_reason; return false; }
    out.agg_op = ci.agg_op; out.is_extended_op = ci.is_extended_op; out.has_order_arg = ci.has_order_arg;
    out.is_quantile = ci.is_quantile; out.quantile_q = ci.quantile_q; out.quantile_desc = ci.quantile_desc; out.ext_spec = ci.ext_spec;
    return true;
}

DeviceColumn MakeEmptyUngroupedAggCol(TenzzaAggOpKind op, const LogicalType &rt, int32_t dev) {
    return (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT || op == TENZZA_AGG_OP_COUNT_DISTINCT)
               ? MakeConstantColumnOnGpu(Value::BIGINT(0), rt, 1ULL, dev) : MakeAllNullColumnOnGpu(rt, 1ULL, dev);
}

uint64_t EstimateExprMaterializedRowBytes(const LogicalType &lt);
uint64_t EstimateSingleSetPerRowScratchBytes(const ExecNode &node, const DeviceTable &input,
                                             const std::vector<const Expression *> &kexprs, bool wide_keys);

bool ExecuteStageMultiSinkGroupingSets(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                                       const vector<GroupingSet> &eff_sets, AggExprEvalCache &cache, DeviceTable &out_table) {
    const size_t G = node.groups.size(), A = node.expressions.size(), S = eff_sets.size();
    if (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base || !state.forced_variant.empty() ||
        state.use_morsel_pipeline || !HasStageExecMultiSink() || S < 2u || S > 8u || G > 8u || !A || !input.row_count) return false;
    for (size_t g = 0u; g < G; ++g) {
        TenzzaDType gdt = TENZZA_DTYPE_I64;
        if (!node.groups[g] || node.groups[g]->return_type.id() == LogicalTypeId::INTERVAL ||
            node.groups[g]->return_type.id() == LogicalTypeId::SQLNULL ||
            !TryMapLogicalTypeToBridgeDType(node.groups[g]->return_type, gdt) || gdt == TENZZA_DTYPE_VARCHAR) return false;
    }
    struct MsPlan { TenzzaAggOpKind orig_op, k_op; LogicalType k_type, ret_type; TenzzaDType k_dt; size_t s0, s1; bool tavg, df64; };
    std::vector<MsPlan> ap; ap.reserve(A); size_t k_aggs = 0u;
    for (size_t a = 0u; a < A; ++a) {
        if (node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || (ba.order_bys && !ba.order_bys->orders.empty())) return false;
        CheckNonBinaryCollationOrThrow(ba);
        ExecExtendedAggSpec es; if (!ResolveExtendedAggSpecForNode(node, a, ba, es) || es.is_extended_op) return false;
        MsPlan mp{es.agg_op, es.agg_op, ba.return_type, ba.return_type, TENZZA_DTYPE_I64, k_aggs, 0u, false, false};
        const LogicalType *c0 = (!ba.children.empty() && ba.children[0]) ? &ba.children[0]->return_type : nullptr;
        if (c0 && (c0->id() == LogicalTypeId::SQLNULL || c0->id() == LogicalTypeId::INTERVAL)) return false;
        if (es.agg_op == TENZZA_AGG_OP_COUNT_STAR || (es.agg_op == TENZZA_AGG_OP_COUNT && c0)) { mp.k_dt = TENZZA_DTYPE_I64; ++k_aggs; }
        else if ((es.agg_op == TENZZA_AGG_OP_SUM_I128 || es.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128) && c0) { mp.k_type = LogicalType::HUGEINT; mp.k_dt = TENZZA_DTYPE_I128; ++k_aggs; }
        else if (es.agg_op == TENZZA_AGG_OP_SUM_F64 && c0) { mp.k_type = LogicalType::DOUBLE; mp.k_dt = TENZZA_DTYPE_F64; mp.df64 = (c0->id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(*c0) > 0u); ++k_aggs; }
        else if ((es.agg_op == TENZZA_AGG_OP_AVG || es.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) && c0) {
            mp.tavg = agg_sink_detail::NeedsTypedAvg(*c0);
            if (mp.tavg) { mp.k_op = (es.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) ? TENZZA_AGG_OP_SUM_CHECKED_I128 : TENZZA_AGG_OP_SUM_I128; mp.k_type = LogicalType::HUGEINT; mp.k_dt = TENZZA_DTYPE_I128; mp.s1 = k_aggs + 1u; k_aggs += 2u; }
            else { mp.k_type = LogicalType::DOUBLE; mp.k_dt = TENZZA_DTYPE_F64; ++k_aggs; }
        } else if ((es.agg_op == TENZZA_AGG_OP_MIN || es.agg_op == TENZZA_AGG_OP_MAX) && c0) {
            TenzzaDType rdt = TENZZA_DTYPE_I64; if (!TryMapLogicalTypeToBridgeDType(ba.return_type, rdt) || rdt == TENZZA_DTYPE_VARCHAR) return false;
            mp.k_dt = rdt; ++k_aggs;
        } else return false;
        ap.push_back(mp);
    }
    if (!k_aggs || k_aggs > TENZZA_AGG_MAX_AGGS) return false;
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool hr_bounded = agg_sink_detail::IsHeadroomKnown(hr);
    if (hr_bounded) {
        const uint64_t eff_n = (input.has_filter_bitmask && input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count)
                                   ? input.filter_surviving_count : input.row_count;
        std::vector<const Expression *> all_kexprs; all_kexprs.reserve(G);
        std::vector<uint8_t> ref_cols(input.columns.size(), 0u);
        for (size_t g = 0u; g < G; ++g) {
            all_kexprs.push_back(node.groups[g].get());
            fused_stage_op::CollectExprColRefs(input, *node.groups[g], ref_cols, nullptr);
        }
        for (size_t a = 0u; a < A; ++a) {
            const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            for (size_t ch = 0u; ch < ba.children.size(); ++ch) if (ba.children[ch]) fused_stage_op::CollectExprColRefs(input, *ba.children[ch], ref_cols, nullptr);
            if (ba.filter) fused_stage_op::CollectExprColRefs(input, *ba.filter, ref_cols, nullptr);
        }
        uint64_t flat_per_row = 0ULL;
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            if (ref_cols[c] && !input.columns[c].IsFlat() && !input.columns[c].IsTransientCompressedFixed())
                flat_per_row = fused_stage_op::SaturatingAddU64(flat_per_row, EstimateExprMaterializedRowBytes(input.columns[c].logical_type));
        }
        const uint64_t expr_per_row = EstimateSingleSetPerRowScratchBytes(node, input, all_kexprs, false);
        const uint64_t per_row_bytes = fused_stage_op::SaturatingAddU64(flat_per_row, expr_per_row);
        const ExecNode *child_node = (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr;
        uint64_t ht_bytes = 0ULL;
        for (size_t s = 0u; s < S; ++s) {
            if (eff_sets[s].empty()) { ht_bytes = fused_stage_op::SaturatingAddU64(ht_bytes, 64ULL); continue; }
            std::vector<const Expression *> skexprs; skexprs.reserve(eff_sets[s].size());
            for (auto it = eff_sets[s].begin(); it != eff_sets[s].end(); ++it) skexprs.push_back(node.groups[*it].get());
            uint64_t exact_dom = 0ULL;
            (void)ops_detail::EstimateKeyExprsNdv(state, child_node, skexprs, eff_n, 0ULL, &exact_dom);
            uint64_t eff_g = std::min<uint64_t>(eff_n, ComputeKeyExprsFixedDomainCap(skexprs, eff_n));
            if (exact_dom > 0ULL) eff_g = std::min<uint64_t>(eff_g, exact_dom);
            ht_bytes = fused_stage_op::SaturatingAddU64(ht_bytes, fused_stage_op::SaturatingMulU64(eff_g, 64ULL));
        }
        const uint64_t est_bytes = fused_stage_op::SaturatingAddU64(
            fused_stage_op::SaturatingMulU64(input.row_count, per_row_bytes), ht_bytes);
        if (est_bytes > hr / 2ULL) return false;
    }
    std::vector<idx_t> all_g(G); for (idx_t g = 0; g < G; ++g) all_g[g] = g;
    CompactInputIfErrorExpr(state, node, all_g, input, cache);
    if (!input.row_count) return false;

    DeviceTable work; std::vector<TenzzaAggSpec> aspecs; std::vector<LogicalType> ktypes; std::vector<TenzzaDType> kdtypes; std::vector<DeviceBuffer> fms;
    if (!EvalWithLazyBitmaskCompactRetry(state, input, cache, [&]() {
        work = DeviceTable(); work.row_count = input.row_count; work.device_id = state.device_id; ShareInputFilterBitmask(input, work);
        aspecs.clear(); ktypes.clear(); kdtypes.clear(); fms.clear();
        for (size_t g = 0u; g < G; ++g) work.columns.push_back(cache.EvalExprCached(state, input, *node.groups[g], ExprLoweringSite::GROUP_BY_KEY));
        for (size_t a = 0u; a < A; ++a) {
            const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>(); const auto &mp = ap[a]; uint32_t vc = 0u;
            if (mp.k_op != TENZZA_AGG_OP_COUNT_STAR) {
                DeviceColumn col = cache.EvalExprCached(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
                if (mp.df64) col = CastColumnOnGpu(state, col, LogicalType::DOUBLE);
                vc = static_cast<uint32_t>(work.columns.size()); work.columns.push_back(std::move(col));
            }
            uint64_t *fp = nullptr; uint8_t hf = 0u;
            if (ba.filter) { DeviceBuffer fm = cache.EvalFilterBitmaskCached(state, input, *ba.filter); fp = fm.As<uint64_t>(); hf = 1u; fms.push_back(std::move(fm)); }
            TenzzaAggSpec as; std::memset(&as, 0, sizeof(as)); as.agg_op = static_cast<int32_t>(mp.k_op); as.value_col_idx = vc; as.has_filter_mask = hf; as.d_filter_bitmask_or_null = fp;
            aspecs.push_back(as); ktypes.push_back(mp.k_type); kdtypes.push_back(mp.k_dt);
            if (mp.tavg) { as.agg_op = TENZZA_AGG_OP_COUNT; aspecs.push_back(as); ktypes.push_back(LogicalType::BIGINT); kdtypes.push_back(TENZZA_DTYPE_I64); }
        }
    })) return false;
    std::vector<const DeviceColumn *> wptrs(work.columns.size()); std::vector<TenzzaColumnView> wv; wv.reserve(work.columns.size());
    for (size_t c = 0u; c < work.columns.size(); ++c) {
        if (work.columns[c].host_source || work.columns[c].IsNativeNested() || work.columns[c].dtype == TENZZA_DTYPE_VARCHAR) return false;
        if (!work.columns[c].IsFlat() && !work.columns[c].IsTransientCompressedFixed()) EnsureFlatOnGpu(work.columns[c], state.device_id);
        wptrs[c] = &work.columns[c]; wv.push_back(work.columns[c].ToColumnView());
    }
    const uint64_t *dgf = (work.has_filter_bitmask && !work.filter_bitmask.Empty()) ? work.filter_bitmask.As<uint64_t>() : nullptr;
    std::vector<std::vector<idx_t>> acts(S); std::vector<std::unordered_map<idx_t, size_t>> poss(S);
    std::vector<std::vector<TenzzaAggKeySpec>> skeys(S); std::vector<TenzzaAggPlanDesc> splans(S);
    std::vector<uint64_t> caps(S, 1ULL), vcaps(k_aggs, 0ULL), psg(S, 0ULL);
    for (size_t s = 0u; s < S; ++s) {
        BuildActiveGroupMap(eff_sets[s], acts[s], poss[s]);
        for (size_t k = 0u; k < acts[s].size(); ++k) { TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); ks.col_idx = static_cast<uint32_t>(acts[s][k]); skeys[s].push_back(ks); }
        std::memset(&splans[s], 0, sizeof(TenzzaAggPlanDesc));
        splans[s].num_keys = static_cast<uint32_t>(skeys[s].size()); splans[s].keys = skeys[s].empty() ? nullptr : &skeys[s][0];
        splans[s].num_aggs = static_cast<uint32_t>(aspecs.size()); splans[s].aggs = &aspecs[0]; splans[s].d_global_filter_bitmask_or_null = dgf;
        if (hr_bounded) splans[s].vram_budget_bytes = hr / 2ULL;
        caps[s] = acts[s].empty() ? 1ULL : std::min<uint64_t>(work.row_count, 4096ULL);
    }
    std::vector<std::vector<DeviceColumn>> oka(S), oaa(S); std::vector<std::vector<TenzzaColumnView>> okv(S), oav(S);
    std::vector<TenzzaAggResultDesc> sres(S); std::vector<TenzzaStageMultiSinkItem> sitems(S); bool ok = false;
    for (int att = 0; att < 8; ++att) {
        CheckQueryCancelled(state.exec_ctx.client);
        for (size_t s = 0u; s < S; ++s) {
            bool dv = false; uint64_t dvc = 0ULL;
            agg_sink_detail::AllocateAggOutputCols(state.device_id, caps[s], 0ULL, !acts[s].empty(), skeys[s], aspecs, wptrs, ktypes, kdtypes, vcaps, nullptr, nullptr, nullptr, oka[s], okv[s], oaa[s], oav[s], dv, dvc);
            std::memset(&sres[s], 0, sizeof(TenzzaAggResultDesc)); sres[s].capacity_groups = caps[s];
            sres[s].out_key_cols = okv[s].empty() ? nullptr : &okv[s][0]; sres[s].out_agg_cols = &oav[s][0];
            std::memset(&sitems[s], 0, sizeof(TenzzaStageMultiSinkItem)); sitems[s].struct_size = static_cast<uint32_t>(sizeof(TenzzaStageMultiSinkItem));
            for (size_t k = 0u; k < acts[s].size(); ++k) sitems[s].grouping_key_bitmask |= (1ULL << acts[s][k]);
            sitems[s].sink_plan_desc = &splans[s]; sitems[s].sink_plan_bytes = sizeof(TenzzaAggPlanDesc);
            sitems[s].sink_out_buf = &sres[s]; sitems[s].sink_out_cap_bytes = sizeof(TenzzaAggResultDesc);
        }
        TenzzaStageMultiSinkDesc md; std::memset(&md, 0, sizeof(md));
        md.struct_size = static_cast<uint32_t>(sizeof(md)); md.flags = TENZZA_STAGE_MULTI_SINK_FLAG_ROLLUP;
        md.row_count = work.row_count; md.num_input_cols = static_cast<uint32_t>(wv.size()); md.num_sinks = static_cast<uint32_t>(S);
        md.input_cols = &wv[0]; md.d_in_filter_bits_or_null = dgf; md.sinks = &sitems[0]; md.device_id = state.device_id;
        TenzzaStageMultiSinkResult mr; std::memset(&mr, 0, sizeof(mr)); mr.per_sink_groups_out_or_null = &psg[0];
        const int32_t rc = DispatchStageMultiSink(md, mr);
        if (rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL) {
            bool grew = false; for (size_t s = 0u; s < S; ++s) if (sres[s].out_num_groups > caps[s]) { caps[s] = sres[s].out_num_groups; grew = true; }
            if (!grew) return false; else continue;
        }
        if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) throw OutOfRangeException("Overflow in StageIR MultiSink aggregate");
        if (rc != TENZZA_EXPR_OK) return false;
        ok = true; break;
    }
    if (!ok) return false;
    std::vector<DeviceTable> per_set; per_set.reserve(S);
    for (size_t s = 0u; s < S; ++s) {
        const uint64_t og = sres[s].out_num_groups; if (!og) continue;
        agg_sink_detail::FinalizeOutColsBasic(oka[s], okv[s], og, state.device_id);
        agg_sink_detail::FinalizeOutColsBasic(oaa[s], oav[s], og, state.device_id);
        CastKeysToExpectedOutputTypes(state, node, acts[s], oka[s]);
        std::vector<DeviceColumn> fa; fa.reserve(A);
        for (size_t a = 0u; a < A; ++a) {
            DeviceColumn col = ap[a].tavg ? agg_sink_detail::FinalizeMorselAvg(state, oaa[s][ap[a].s0], oaa[s][ap[a].s1], node.expressions[a]->Cast<BoundAggregateExpression>().children[0]->return_type) : std::move(oaa[s][ap[a].s0]);
            fa.push_back(agg_sink_detail::CastAggColToReturnType(state, std::move(col), ap[a].ret_type));
        }
        per_set.push_back(BuildGroupingSetOutputTable(state, node, eff_sets[s], poss[s], oka[s], fa, og));
    }
    RecordExecutedAggVariant(state, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, false); state.RecordKernelLaunch(1ULL);
    out_table = ConcatDeviceTablesOnGpu(state, per_set, node.output_types, node.output_bindings); return true;
}

bool ExecuteFinestSetRollup(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                            const vector<GroupingSet> &eff_sets, AggExprEvalCache &cache, DeviceTable &out_table) {
    if (eff_sets.size() < 2u || !input.row_count) return false;
    size_t fidx = 0u;
    for (size_t s = 1u; s < eff_sets.size(); ++s) if (eff_sets[s].size() > eff_sets[fidx].size()) fidx = s;
    const GroupingSet &fset = eff_sets[fidx];
    if (fset.empty() || fset.size() > TENZZA_AGG_MAX_KEYS) return false;
    for (const auto &gs : eff_sets) for (idx_t g : gs) if (!fset.count(g)) return false;
    for (idx_t g : fset) if (g < node.groups.size() && node.groups[g] && node.groups[g]->return_type.id() == LogicalTypeId::INTERVAL) return false;

    const size_t G = node.groups.size(), A = node.expressions.size(), F = node.grouping_functions.size();
    std::vector<RollupAggPlanItem> pitems; pitems.reserve(A); size_t total_partials = 0u;
    for (size_t a = 0u; a < A; ++a) {
        if (node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || (ba.order_bys && !ba.order_bys->orders.empty())) return false;
        CheckNonBinaryCollationOrThrow(ba);
        ExecExtendedAggSpec es; if (!ResolveExtendedAggSpecForNode(node, a, ba, es)) return false;
        const TenzzaAggOpKind op = es.agg_op; RollupAggPlanItem it; it.orig_op = op; it.return_type = ba.return_type; it.partial_idx0 = total_partials;
        const LogicalType *c0 = (!ba.children.empty() && ba.children[0]) ? &ba.children[0]->return_type : nullptr;
        if (c0 && c0->id() == LogicalTypeId::SQLNULL) return false;
        if (op == TENZZA_AGG_OP_COUNT_STAR || (op == TENZZA_AGG_OP_COUNT && c0)) { it.finest_op0 = op; it.rollup_op0 = TENZZA_AGG_OP_SUM_I128; ++total_partials; }
        else if ((op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64) && c0) {
            it.finest_op0 = it.rollup_op0 = op;
            it.finest_type0 = it.rollup_type0 = (op == TENZZA_AGG_OP_SUM_F64) ? LogicalType::DOUBLE : LogicalType::HUGEINT;
            it.finest_dtype0 = it.rollup_dtype0 = (op == TENZZA_AGG_OP_SUM_F64) ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
            it.need_dec_f64_cast = (op == TENZZA_AGG_OP_SUM_F64 && c0->id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(*c0) > 0u);
            ++total_partials;
        } else if (op == TENZZA_AGG_OP_AVG && c0) {
            TenzzaDType cdt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(*c0, cdt) || c0->id() == LogicalTypeId::INTERVAL || c0->id() == LogicalTypeId::TIME_TZ || cdt == TENZZA_DTYPE_VARCHAR || cdt == TENZZA_DTYPE_I128) return false;
            const bool is_f = (cdt == TENZZA_DTYPE_F32 || cdt == TENZZA_DTYPE_F64);
            it.finest_op0 = it.rollup_op0 = is_f ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128;
            it.finest_type0 = it.rollup_type0 = is_f ? LogicalType::DOUBLE : LogicalType::HUGEINT;
            it.finest_dtype0 = it.rollup_dtype0 = is_f ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
            if (c0->id() == LogicalTypeId::DECIMAL) it.decimal_post_scale = DecimalType::GetScale(*c0);
            it.has_second_partial = true; it.partial_idx1 = total_partials + 1u; total_partials += 2u;
        } else if (c0 && (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_BOOL_AND || op == TENZZA_AGG_OP_BOOL_OR || op == TENZZA_AGG_OP_BIT_AND || op == TENZZA_AGG_OP_BIT_OR || op == TENZZA_AGG_OP_BIT_XOR)) {
            if ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) && c0->id() == LogicalTypeId::INTERVAL) return false;
            const bool is_b = (op == TENZZA_AGG_OP_BOOL_AND || op == TENZZA_AGG_OP_BOOL_OR); TenzzaDType rdt = TENZZA_DTYPE_BOOL;
            if (!is_b && !TryMapLogicalTypeToBridgeDType(ba.return_type, rdt)) return false;
            it.finest_op0 = it.rollup_op0 = op; it.finest_type0 = it.rollup_type0 = is_b ? LogicalType::BOOLEAN : ba.return_type;
            it.finest_dtype0 = it.rollup_dtype0 = rdt; it.cast_val_to_return = (op == TENZZA_AGG_OP_BIT_AND || op == TENZZA_AGG_OP_BIT_OR || op == TENZZA_AGG_OP_BIT_XOR);
            ++total_partials;
        } else return false;
        pitems.push_back(it);
    }
    const bool synth = (A == 0u); if (!synth && total_partials > TENZZA_AGG_MAX_AGGS) return false;

    std::vector<idx_t> fgrps; std::unordered_map<idx_t, size_t> fpos; BuildActiveGroupMap(fset, fgrps, fpos);
    CompactInputIfErrorExpr(state, node, fgrps, input, cache); if (!input.row_count) return false;
    DeviceTable fwork; std::vector<TenzzaAggKeySpec> fks; ExtAggSpecBatch fbatch; std::vector<DeviceBuffer> ofilts;
    if (!EvalWithLazyBitmaskCompactRetry(state, input, cache, [&]() {
        fwork = DeviceTable(); fwork.row_count = input.row_count; fwork.device_id = state.device_id; ShareInputFilterBitmask(input, fwork);
        fks.clear(); fbatch.Clear(); ofilts.clear();
        for (idx_t gi : fgrps) { CheckNonBinaryCollationOrThrow(*node.groups[gi]); TenzzaAggKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(fwork.columns.size()); fwork.columns.push_back(cache.EvalExprCached(state, input, *node.groups[gi], ExprLoweringSite::GROUP_BY_KEY)); fks.push_back(ks); }
        if (synth) { fbatch.Push(TENZZA_AGG_OP_COUNT_STAR, 0u, 0u, nullptr, nullptr, false, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL); return; }
        for (size_t a = 0u; a < A; ++a) {
            const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>(); const auto &it = pitems[a]; uint32_t vcol = 0u; uint64_t vcap = 0ULL;
            if (it.finest_op0 != TENZZA_AGG_OP_COUNT_STAR) {
                DeviceColumn vc = cache.EvalExprCached(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
                if (it.need_dec_f64_cast) vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE);
                else if (it.cast_val_to_return && vc.dtype != it.finest_dtype0) vc = CastColumnOnGpu(state, vc, it.return_type);
                if (it.finest_dtype0 == TENZZA_DTYPE_VARCHAR && !vc.IsStoreRef()) vcap = std::max<uint64_t>(16ULL, vc.byte_count);
                vcol = static_cast<uint32_t>(fwork.columns.size()); fwork.columns.push_back(std::move(vc));
            }
            uint64_t *fp = nullptr; uint8_t hf = 0u;
            if (ba.filter) { DeviceBuffer fm = cache.EvalFilterBitmaskCached(state, input, *ba.filter); fp = fm.As<uint64_t>(); hf = 1u; ofilts.push_back(std::move(fm)); }
            fbatch.Push(it.finest_op0, vcol, hf, fp, nullptr, false, it.finest_type0, it.finest_dtype0, vcap);
            if (it.has_second_partial) fbatch.Push(TENZZA_AGG_OP_COUNT, vcol, hf, fp, nullptr, false, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL);
        }
    })) return false;

    const uint64_t f_eff_n = (input.has_filter_bitmask && input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) ? input.filter_surviving_count : input.row_count;
    std::vector<const Expression *> fkexprs; fkexprs.reserve(fgrps.size());
    for (idx_t gi : fgrps) fkexprs.push_back(node.groups[gi].get());
    uint64_t f_exact_ndv = 0ULL;
    const uint64_t f_domain_ndv = ops_detail::EstimateKeyExprsNdv(state, (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr, fkexprs, f_eff_n, 0ULL, &f_exact_ndv);
    std::vector<DeviceColumn> fk_cols, fp_cols; TenzzaAggResultDesc fres{};
    RunExtendedAggBatchWithRetry(state, fwork, fks, fbatch, (f_domain_ndv > 0ULL) ? std::min<uint64_t>(f_eff_n, f_domain_ndv) : 0ULL, true, fk_cols, fp_cols, fres, nullptr, false, f_exact_ndv);
    const uint64_t frows = fres.out_num_groups;
    if (!frows) {
        std::vector<DeviceTable> egs; std::unordered_map<idx_t, size_t> epos; std::vector<DeviceColumn> nk;
        for (const auto &gs : eff_sets) if (gs.empty()) {
            std::vector<DeviceColumn> aggs; aggs.reserve(A);
            for (size_t a = 0u; a < A; ++a) aggs.push_back(MakeEmptyUngroupedAggCol(pitems[a].orig_op, pitems[a].return_type, state.device_id));
            egs.push_back(BuildGroupingSetOutputTable(state, node, gs, epos, nk, aggs, 1ULL));
        }
        out_table = ConcatDeviceTablesOnGpu(state, egs, node.output_types, node.output_bindings); return true;
    }

    CastKeysToExpectedOutputTypes(state, node, fgrps, fk_cols);
    DeviceTable ftbl; ftbl.row_count = frows; ftbl.device_id = state.device_id;
    const size_t kf = fk_cols.size(); ftbl.columns.reserve(kf + fp_cols.size());
    for (size_t k = 0u; k < kf; ++k) ftbl.columns.push_back(ShareColumn(fk_cols[k]));
    for (size_t p = 0u; p < fp_cols.size(); ++p) ftbl.columns.push_back(ShareColumn(fp_cols[p]));
    if (frows <= 4096ULL && !synth && !fbatch.has_ext && eff_sets.size() >= 2u &&
        std::none_of(pitems.begin(), pitems.end(), [](const RollupAggPlanItem &item) { return item.has_second_partial; })) {
        std::vector<TinyHostRollupAggSpec> hspecs(A);
        for (size_t a = 0u; a < A; ++a) hspecs[a] = TinyHostRollupAggSpec{pitems[a].orig_op, pitems[a].rollup_op0, pitems[a].partial_idx0, pitems[a].partial_idx1, pitems[a].has_second_partial, pitems[a].decimal_post_scale, pitems[a].return_type};
        std::vector<std::vector<int64_t>> gvals(eff_sets.size(), std::vector<int64_t>(F, 0LL));
        for (size_t s = 0u; s < eff_sets.size(); ++s) for (size_t f = 0u; f < F; ++f) gvals[s][f] = ComputeGroupingFunctionValue(eff_sets[s], node.grouping_functions[f]);
        if (FinishTinyRollupOnHost(state, ftbl, kf, G, fpos, eff_sets, hspecs, gvals, node.output_types, node.output_bindings, out_table)) return true;
    }

    ExtAggSpecBatch rbatch;
    if (synth) rbatch.Push(TENZZA_AGG_OP_COUNT_STAR, 0u, 0u, nullptr, nullptr, false, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL);
    else for (size_t a = 0u; a < A; ++a) {
        const auto &it = pitems[a];
        const uint64_t vc = (it.rollup_dtype0 == TENZZA_DTYPE_VARCHAR) ? std::max<uint64_t>(16ULL, fp_cols[it.partial_idx0].byte_count) : 0ULL;
        rbatch.Push(it.rollup_op0, static_cast<uint32_t>(kf + it.partial_idx0), 0u, nullptr, nullptr, false, it.rollup_type0, it.rollup_dtype0, vc);
        if (it.has_second_partial) rbatch.Push(TENZZA_AGG_OP_SUM_I128, static_cast<uint32_t>(kf + it.partial_idx1), 0u, nullptr, nullptr, false, LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL);
    }
    auto finalize_partials = [&](const std::vector<DeviceColumn> &parts) -> std::vector<DeviceColumn> {
        std::vector<DeviceColumn> out_a; out_a.reserve(A);
        for (size_t a = 0u; a < A; ++a) {
            const auto &it = pitems[a];
            if (it.orig_op == TENZZA_AGG_OP_AVG) {
                const DeviceColumn &sc = parts[it.partial_idx0], &cc = parts[it.partial_idx1];
                out_a.push_back(!sc.row_count ? MakeEmptyColumn(it.return_type, state.device_id)
                    : agg_sink_detail::CastAggColToReturnType(state, agg_sink_detail::FinalizeMorselAvg(state, sc, cc, node.expressions[a]->Cast<BoundAggregateExpression>().children[0]->return_type), it.return_type));
            } else out_a.push_back(agg_sink_detail::CastAggColToReturnType(state, ShareColumn(parts[it.partial_idx0]), it.return_type));
        }
        return out_a;
    };
    std::vector<DeviceColumn> ffinal = finalize_partials(fp_cols);
    std::vector<DeviceTable> per_set; per_set.reserve(eff_sets.size());
    for (const auto &gset : eff_sets) {
        std::vector<idx_t> act; std::unordered_map<idx_t, size_t> pos; BuildActiveGroupMap(gset, act, pos);
        uint64_t sr = 0ULL; std::vector<DeviceColumn> sk, sa;
        if (gset == fset) {
            sr = frows; for (idx_t gi : act) sk.push_back(ShareColumn(fk_cols[fpos[gi]]));
            for (size_t a = 0u; a < A; ++a) sa.push_back(ShareColumn(ffinal[a]));
        } else {
            std::vector<TenzzaAggKeySpec> sks; for (idx_t gi : act) { TenzzaAggKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(fpos[gi]); sks.push_back(ks); }
            std::vector<DeviceColumn> rp; TenzzaAggResultDesc sres{};
            RunExtendedAggBatchWithRetry(state, ftbl, sks, rbatch, std::min<uint64_t>(frows, 65536ULL), true, sk, rp, sres, nullptr, false, frows);
            sr = sres.out_num_groups; if (!sr) continue;
            CastKeysToExpectedOutputTypes(state, node, act, sk); sa = finalize_partials(rp);
        }
        per_set.push_back(BuildGroupingSetOutputTable(state, node, gset, pos, sk, sa, sr));
    }
    out_table = ConcatDeviceTablesOnGpu(state, per_set, node.output_types, node.output_bindings); return true;
}

uint64_t EstimateExprMaterializedRowBytes(const LogicalType &lt) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    return TryMapLogicalTypeToBridgeDType(lt, dt) ? ((dt == TENZZA_DTYPE_VARCHAR) ? 32ULL : static_cast<uint64_t>(DTypeElementBytes(dt))) : 16ULL;
}

uint64_t EstimateSingleSetPerRowScratchBytes(const ExecNode &node, const DeviceTable &input,
                                             const std::vector<const Expression *> &kexprs, bool wide_keys) {
    uint64_t pr = wide_keys ? 8ULL : 0ULL; size_t slot = 0u;
    auto add_b = [&](uint64_t b) { pr = fused_stage_op::SaturatingAddU64(pr, b); };
    for (size_t k = 0u; k < kexprs.size(); ++k) {
        if (!kexprs[k]) continue;
        if (!fused_stage_op::ResolveBoundColSlot(input, *kexprs[k], slot)) add_b(EstimateExprMaterializedRowBytes(kexprs[k]->return_type));
        if (kexprs[k]->return_type.id() == LogicalTypeId::INTERVAL) add_b(16ULL);
    }
    const size_t na = node.expressions.size(), ic = input.columns.size();
    auto preflat = [](const DeviceColumn &c) { return (c.IsIndexedStoreRef() && !c.CanUseIndexedFlexStr()) || (c.IsDirectStoreRef() && c.dtype == TENZZA_DTYPE_I128); };
    if (na >= 2u && input.row_count > 0ULL && std::any_of(input.columns.begin(), input.columns.end(), preflat)) {
        std::vector<uint32_t> refs(ic, 0u);
        for (size_t a = 0u; a < na; ++a) {
            if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
            const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>(); std::vector<uint8_t> nd(ic, 0u);
            for (size_t ch = 0u; ch < ba.children.size(); ++ch) if (ba.children[ch]) fused_stage_op::CollectExprColRefs(input, *ba.children[ch], nd, nullptr);
            if (ba.filter) fused_stage_op::CollectExprColRefs(input, *ba.filter, nd, nullptr);
            for (size_t c = 0u; c < ic; ++c) refs[c] += nd[c] ? 1u : 0u;
        }
        for (size_t c = 0u; c < ic; ++c) if (refs[c] >= 2u && preflat(input.columns[c])) add_b(EstimateExprMaterializedRowBytes(input.columns[c].logical_type));
    }
    auto pos_dec = [](const unique_ptr<Expression> &ce) { return ce && ce->return_type.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(ce->return_type) > 0u; };
    for (size_t a = 0u; a < na; ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>(); ExecExtendedAggSpec ls;
        if (!ResolveExtendedAggSpecForNode(node, a, ba, ls)) continue;
        const TenzzaAggOpKind op = ls.agg_op;
        const bool biv = (op == TENZZA_AGG_OP_CORR || op == TENZZA_AGG_OP_COVAR_POP || op == TENZZA_AGG_OP_COVAR_SAMP);
        const bool df64 = (((op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_FSUM || op == TENZZA_AGG_OP_FAVG || op == TENZZA_AGG_OP_VAR_SAMP || op == TENZZA_AGG_OP_VAR_POP || op == TENZZA_AGG_OP_STDDEV_SAMP || op == TENZZA_AGG_OP_STDDEV_POP || (op == TENZZA_AGG_OP_SUM_DISTINCT && (ba.return_type.id() == LogicalTypeId::DOUBLE || ba.return_type.id() == LogicalTypeId::FLOAT))) && !ba.children.empty() && pos_dec(ba.children[0])) || (biv && !ba.children.empty() && ba.children[0] && ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL));
        const bool d2ts = (op == TENZZA_AGG_OP_QUANTILE_CONT && !ba.children.empty() && ba.children[0] && IsTemporalTypeCastToTsForQuantileCont(ba.children[0]->return_type.id()) && ba.return_type.id() == LogicalTypeId::TIMESTAMP);
        const bool c2r = (op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX || op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL || op == TENZZA_AGG_OP_BIT_AND || op == TENZZA_AGG_OP_BIT_OR || op == TENZZA_AGG_OP_BIT_XOR);
        if (op != TENZZA_AGG_OP_COUNT_STAR && !ba.children.empty() && ba.children[0]) {
            const bool pv = !df64 && !d2ts && !c2r && (biv || op == TENZZA_AGG_OP_VAR_SAMP || op == TENZZA_AGG_OP_VAR_POP || op == TENZZA_AGG_OP_STDDEV_SAMP || op == TENZZA_AGG_OP_STDDEV_POP || op == TENZZA_AGG_OP_QUANTILE_CONT || op == TENZZA_AGG_OP_QUANTILE_DISC);
            const Expression &ev = pv ? PeelLosslessFloatCast(*ba.children[0]) : *ba.children[0];
            if (!fused_stage_op::ResolveBoundColSlot(input, ev, slot)) add_b(EstimateExprMaterializedRowBytes(ev.return_type));
            TenzzaDType vdt = TENZZA_DTYPE_I64, rdt = TENZZA_DTYPE_I64;
            if (df64 || d2ts) add_b(8ULL);
            else if (c2r && TryMapLogicalTypeToBridgeDType(ev.return_type, vdt) && TryMapLogicalTypeToBridgeDType(ba.return_type, rdt) && vdt != rdt) add_b(EstimateExprMaterializedRowBytes(ba.return_type));
            if (ev.return_type.id() == LogicalTypeId::INTERVAL && (op == TENZZA_AGG_OP_COUNT_DISTINCT || op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_QUANTILE_DISC)) add_b(16ULL);
        }
        if ((biv || op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX || op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL) && ba.children.size() >= 2u && ba.children[1]) {
            const bool odec = (biv && ba.children[1]->return_type.id() == LogicalTypeId::DECIMAL);
            const Expression &eo = (biv && !odec) ? PeelLosslessFloatCast(*ba.children[1]) : *ba.children[1];
            if (!fused_stage_op::ResolveBoundColSlot(input, eo, slot)) add_b(EstimateExprMaterializedRowBytes(eo.return_type));
            if (odec) add_b(8ULL);
        }
        if (ba.filter) add_b(2ULL);
    }
    return pr;
}

void ExecuteSingleGroupingSetAgg(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                                 const std::vector<idx_t> &act_grps, AggExprEvalCache &cache,
                                 std::vector<DeviceColumn> &out_k_final, std::vector<DeviceColumn> &out_a_final,
                                 uint64_t &out_rows, int partition_depth = 0, uint64_t measured_group_hint = 0ULL) {
    out_k_final.clear(); out_a_final.clear(); out_rows = 0ULL;
    const size_t nk = act_grps.size(), na = node.expressions.size();
    const bool wide_keys = nk > TENZZA_AGG_MAX_KEYS;
    const bool shared_a4 = !node.has_extended_aggs && !node.has_grouping_sets && !wide_keys && nk > 1u && input.row_count > 256ULL;
    auto emit_empty = [&]() {
        if (nk > 0u) { RecordExecutedAggVariant(state, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, false); return; }
        out_rows = 1ULL; out_a_final.reserve(na);
        for (size_t a = 0u; a < na; ++a) {
            const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            out_a_final.push_back(MakeEmptyUngroupedAggCol((a < node.extended_agg_specs.size()) ? node.extended_agg_specs[a].agg_op : TENZZA_AGG_OP_COUNT_STAR, ba.return_type, state.device_id));
        }
        RecordExecutedAggVariant(state, TENZZA_AGG_VARIANT_A0_TREE_RLE, true); state.RecordKernelLaunch(1ULL);
    };
    if (input.row_count == 0ULL) { emit_empty(); return; }
    CompactInputIfErrorExpr(state, node, act_grps, input, cache);
    if (input.row_count == 0ULL) { emit_empty(); return; }

    const uint64_t eff_n = (input.has_filter_bitmask && input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count)
                               ? input.filter_surviving_count : input.row_count;
    std::vector<const Expression *> active_kexprs;
    active_kexprs.reserve(nk);
    for (size_t k = 0u; k < nk; ++k) active_kexprs.push_back(node.groups[act_grps[k]].get());
    uint64_t exact_domain_ndv = 0ULL;
    const uint64_t domain_ndv =
        (nk > 0u && measured_group_hint == 0ULL)
            ? ops_detail::EstimateKeyExprsNdv(
                  state, (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr,
                  active_kexprs, eff_n, 0ULL, &exact_domain_ndv)
            : 0ULL;

    if (partition_depth == 0 && nk > 0u && nk <= 32u && (node.has_extended_aggs || node.has_grouping_sets) &&
        input.row_count >= 4096ULL && input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) && state.forced_variant.empty()) {
        const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        bool any_vk = false, any_va = false, kvalid = (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && papi.library_loaded && papi.select_nonzero);
        std::vector<const Expression *> kexprs; kexprs.reserve(nk);
        for (size_t k = 0u; kvalid && k < nk; ++k) {
            const Expression *ge = active_kexprs[k];
            if (!ge || ge->IsVolatile() || ge->HasSubquery() || ExprContainsErrorFunction(*ge)) { kvalid = false; break; }
            CheckNonBinaryCollationOrThrow(*ge); if (ops_detail::ExprTouchesVarcharWin(*ge)) any_vk = true;
            kexprs.push_back(ge);
        }
        for (size_t a = 0u; kvalid && !any_va && a < na; ++a) if (node.expressions[a] && ops_detail::ExprTouchesVarcharWin(*node.expressions[a])) any_va = true;
        uint64_t est = eff_n * ((any_vk ? 160ULL : 64ULL) + (node.has_extended_aggs ? 48ULL : 0ULL) + (any_va ? 64ULL : 0ULL));
        if (kvalid && !node.has_extended_aggs && !any_vk && !any_va) {
            const uint64_t key_dom = ComputeKeyExprsFixedDomainCap(kexprs, eff_n);
            uint64_t eff_g = std::min<uint64_t>(eff_n, key_dom);
            const uint64_t exact_g = (measured_group_hint > 0ULL) ? measured_group_hint : exact_domain_ndv;
            if (exact_g > 0ULL) eff_g = std::min<uint64_t>(eff_g, exact_g);
            const uint64_t per_row_expr_bytes =
                EstimateSingleSetPerRowScratchBytes(node, input, kexprs, wide_keys);
            est = fused_stage_op::SaturatingAddU64(
                fused_stage_op::SaturatingMulU64(eff_g, 64ULL),
                fused_stage_op::SaturatingMulU64(input.row_count, per_row_expr_bytes));
        }
        const AqeAggModeDecision part_dec =
            kvalid ? AqeRuntimeDriver::SelectAqeAggMode(
                         eff_n, 0ULL, hr, true, est, node.phys_plan.pipeline_stage_id,
                         state.profiler, "HashGroupedGlobal", "PartitionedExtAgg")
                   : AqeAggModeDecision();
        if (part_dec.use_hash_partition_slices) {
            EnsureCompactedOnGpu(input, state.device_id); cache.Clear();
            if (!input.row_count) { emit_empty(); return; }
            const uint32_t np = part_dec.num_partitions;
            std::vector<uint8_t> used(input.columns.size(), 0u);
            for (idx_t gi : act_grps) ops_detail::CollectWinInputColsLocal(input, *node.groups[gi], used);
            for (size_t a = 0u; a < na; ++a) if (node.expressions[a]) ops_detail::CollectWinInputColsLocal(input, *node.expressions[a], used);
            ops_detail::ScopedStoreRefPinGuard pg(input, used); ops_detail::ScopedSuppressDagCseGuard nc(state);
            DeviceColumn part_u8;
            if (ops_detail::ComputeChunkedPartitionIdsU8OnGpu(state, input, kexprs, np, part_u8)) {
                DeviceBuffer d_rids;
                vector<LogicalType> stypes; vector<ColumnBinding> sbinds; stypes.reserve(nk + na); sbinds.reserve(nk + na);
                for (size_t k = 0u; k < nk; ++k) { const idx_t gi = act_grps[k]; stypes.push_back((gi < node.output_types.size()) ? node.output_types[gi] : node.groups[gi]->return_type); sbinds.push_back(ColumnBinding(0, k)); }
                for (size_t a = 0u; a < na; ++a) { stypes.push_back((node.groups.size() + a < node.output_types.size()) ? node.output_types[node.groups.size() + a] : node.expressions[a]->return_type); sbinds.push_back(ColumnBinding(0, nk + a)); }
                std::vector<DeviceTable> pouts; pouts.reserve(np);
                for (uint32_t p = 0u; p < np; ++p) {
                    CheckQueryCancelled(state.exec_ctx.client);
                    const uint64_t pn = ops_detail::SelectPartitionRowIdsReuseOnGpu(state, part_u8, p, input.row_count, d_rids, "PartitionedExtAgg:part_sel");
                    if (!pn) continue;
                    DeviceTable sl = ops_detail::GatherPartitionSliceTableOnGpu(input, used, d_rids.As<int32_t>(), pn, state.device_id);
                    d_rids.Reset();
                    AggExprEvalCache pcache; std::vector<DeviceColumn> pk, pa; uint64_t pr = 0ULL;
                    ExecuteSingleGroupingSetAgg(state, node, sl, act_grps, pcache, pk, pa, pr, 1); sl = DeviceTable();
                    if (!pr) continue;
                    DeviceTable pt; pt.row_count = pr; pt.device_id = state.device_id; pt.bindings = sbinds; pt.columns.reserve(nk + na);
                    for (auto &c : pk) pt.columns.push_back(std::move(c));
                    for (auto &c : pa) pt.columns.push_back(std::move(c));
                    ops_detail::RetainPartitionResult(state, pouts, std::move(pt));
                }
                part_u8 = DeviceColumn();
                DeviceTable cat = ConcatDeviceTablesOnGpu(state, pouts, stypes, sbinds); out_rows = cat.row_count;
                if (out_rows) {
                    out_k_final.reserve(nk); out_a_final.reserve(na);
                    for (size_t k = 0u; k < nk; ++k) out_k_final.push_back(std::move(cat.columns[k]));
                    for (size_t a = 0u; a < na; ++a) out_a_final.push_back(std::move(cat.columns[nk + a]));
                }
                return;
            }
        }
    }

    const bool synth = (na == 0u);
    DeviceTable work; std::vector<DeviceColumn> orig_keys; std::vector<TenzzaAggKeySpec> kspecs; std::vector<PreparedExtAggItem> items;
    bool has_interval_gk = false;
    if (!EvalWithLazyBitmaskCompactRetry(state, input, cache, [&]() {
        work = DeviceTable(); work.row_count = input.row_count; work.device_id = state.device_id; ShareInputFilterBitmask(input, work);
        kspecs.clear(); orig_keys.clear(); has_interval_gk = false;
        for (idx_t gi : act_grps) {
            CheckNonBinaryCollationOrThrow(*node.groups[gi]);
            DeviceColumn kc = cache.EvalExprCached(state, input, *node.groups[gi], ExprLoweringSite::GROUP_BY_KEY);
            if (kc.logical_type.id() == LogicalTypeId::INTERVAL) has_interval_gk = true;
            orig_keys.push_back(std::move(kc));
        }
        for (size_t k = 0u; k < nk; ++k) {
            TenzzaAggKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(work.columns.size());
            work.columns.push_back(orig_keys[k].logical_type.id() == LogicalTypeId::INTERVAL
                                       ? MakeTemporalComparisonKey(state, orig_keys[k]) : ShareColumn(orig_keys[k]));
            kspecs.push_back(ks);
        }
        if (wide_keys) {
            DeviceColumn cid = AssignCompositeGroupIdsHash(state, work.columns);
            work.columns.clear(); work.columns.push_back(std::move(cid)); kspecs.resize(1u);
        } else if (!has_interval_gk) { orig_keys.clear(); }
        items.clear(); items.reserve(synth ? 1u : na);
        if (synth) { items.push_back(PreparedExtAggItem()); return; }
        if (na >= 2u && input.row_count > 0ULL) {
            auto preflat = [](const DeviceColumn &c) { return (c.IsIndexedStoreRef() && !c.CanUseIndexedFlexStr()) || (c.IsDirectStoreRef() && c.dtype == TENZZA_DTYPE_I128); };
            const size_t ic = input.columns.size(); std::vector<uint32_t> refs(ic, 0u);
            if (std::any_of(input.columns.begin(), input.columns.end(), preflat)) {
                for (size_t a = 0u; a < na; ++a) if (node.expressions[a] && node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                    const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>(); std::vector<uint8_t> nd(ic, 0u);
                    for (size_t ch = 0u; ch < ba.children.size(); ++ch) if (ba.children[ch]) fused_stage_op::CollectExprColRefs(input, *ba.children[ch], nd, nullptr);
                    if (ba.filter) fused_stage_op::CollectExprColRefs(input, *ba.filter, nd, nullptr);
                    for (size_t c = 0u; c < ic; ++c) refs[c] += nd[c] ? 1u : 0u;
                }
                std::vector<uint8_t> pf_mask(ic, 0u);
                bool any_pf = false;
                for (size_t c = 0u; c < ic; ++c) {
                    if (refs[c] >= 2u && preflat(input.columns[c])) { pf_mask[c] = 1u; any_pf = true; }
                }
                if (any_pf) {
                    std::vector<DeviceColumn> flats;
                    MaterializeSelectedColsToFlatOnGpu(input, pf_mask, state.device_id, flats);
                    for (size_t c = 0u; c < ic; ++c) {
                        if (pf_mask[c] != 0u) input.columns[c] = std::move(flats[c]);
                    }
                }
            }
        }
        for (size_t a = 0u; a < na; ++a) {
            if (node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) throw InternalException("Non-aggregate expression inside AGGREGATE node");
            const auto &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            CheckNonBinaryCollationOrThrow(ba);
            if (ba.order_bys && !ba.order_bys->orders.empty() && !IsOrderInsensitiveAggName(CanonicalFuncName(ba)))
                throw NotImplementedException("Ordered aggregates are unsupported on GPU");
            ExecExtendedAggSpec lspec; std::string cerr;
            if (!ResolveExtendedAggSpecForNode(node, a, ba, lspec, &cerr)) throw NotImplementedException(cerr);
            PreparedExtAggItem it; it.agg_op = lspec.agg_op; it.is_extended_op = lspec.is_extended_op;
            it.return_type = it.kernel_out_type = ba.return_type; it.ext_spec = lspec.ext_spec;
            if (it.agg_op != TENZZA_AGG_OP_QUANTILE_DISC) it.ext_spec.order_col_idx = std::numeric_limits<uint32_t>::max();
            it.ext_spec.order_col_is_non_binary_collation = 0u;
            it.ext_spec.quantile_q = lspec.quantile_q; it.ext_spec.quantile_desc = lspec.quantile_desc ? 1u : 0u;

            bool need_dec_f64 = false, need_ord_dec_f64 = false, need_d2ts = false, cast_to_ret = false;
            auto pos_dec = [](const unique_ptr<Expression> &ce) { return ce && ce->return_type.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(ce->return_type) > 0u; };
            switch (it.agg_op) {
            case TENZZA_AGG_OP_COUNT_STAR: it.kernel_out_dtype = TENZZA_DTYPE_I64; break;
            case TENZZA_AGG_OP_COUNT: case TENZZA_AGG_OP_COUNT_DISTINCT: case TENZZA_AGG_OP_AVG_DISCRETE:
            case TENZZA_AGG_OP_AVG_DISTINCT_DISCRETE: case TENZZA_AGG_OP_AVG_TIMETZ: it.has_value_col = true; it.kernel_out_dtype = TENZZA_DTYPE_I64; break;
            case TENZZA_AGG_OP_SUM_I128: case TENZZA_AGG_OP_SUM_CHECKED_I128: case TENZZA_AGG_OP_AVG_INTERVAL: it.has_value_col = true; it.kernel_out_dtype = TENZZA_DTYPE_I128; break;
            case TENZZA_AGG_OP_SUM_F64: case TENZZA_AGG_OP_FSUM: case TENZZA_AGG_OP_FAVG: case TENZZA_AGG_OP_VAR_SAMP:
            case TENZZA_AGG_OP_VAR_POP: case TENZZA_AGG_OP_STDDEV_SAMP: case TENZZA_AGG_OP_STDDEV_POP:
                it.has_value_col = true; it.kernel_out_dtype = TENZZA_DTYPE_F64; need_dec_f64 = (!ba.children.empty() && pos_dec(ba.children[0])); break;
            case TENZZA_AGG_OP_AVG: case TENZZA_AGG_OP_AVG_CHECKED_I128: case TENZZA_AGG_OP_AVG_DISTINCT:
                it.has_value_col = true; it.kernel_out_dtype = TENZZA_DTYPE_F64;
                it.typed_avg = !ba.children.empty() && agg_sink_detail::NeedsTypedAvg(ba.children[0]->return_type);
                if (it.typed_avg) {
                    it.agg_op = it.agg_op == TENZZA_AGG_OP_AVG_DISTINCT ? TENZZA_AGG_OP_SUM_DISTINCT :
                                it.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128 ? TENZZA_AGG_OP_SUM_CHECKED_I128 : TENZZA_AGG_OP_SUM_I128;
                    it.kernel_out_type = LogicalType::HUGEINT; it.kernel_out_dtype = TENZZA_DTYPE_I128;
                }
                break;
            case TENZZA_AGG_OP_SUM_DISTINCT:
                it.has_value_col = true;
                if (ba.return_type.id() == LogicalTypeId::DOUBLE || ba.return_type.id() == LogicalTypeId::FLOAT) {
                    it.kernel_out_dtype = TENZZA_DTYPE_F64; need_dec_f64 = (!ba.children.empty() && pos_dec(ba.children[0]));
                } else {
                    it.kernel_out_dtype = TENZZA_DTYPE_I128;
                }
                break;
            case TENZZA_AGG_OP_MIN: case TENZZA_AGG_OP_MAX: case TENZZA_AGG_OP_FIRST: case TENZZA_AGG_OP_ANY_VALUE:
            case TENZZA_AGG_OP_LAST: case TENZZA_AGG_OP_QUANTILE_DISC:
                it.has_value_col = true;
                if (!TryMapLogicalTypeToBridgeDType(ba.return_type, it.kernel_out_dtype)) throw NotImplementedException("Unsupported aggregate payload type: " + ba.return_type.ToString());
                break;
            case TENZZA_AGG_OP_ARG_MIN: case TENZZA_AGG_OP_ARG_MAX: case TENZZA_AGG_OP_ARG_MIN_NULL: case TENZZA_AGG_OP_ARG_MAX_NULL:
                it.has_value_col = it.has_order_col = cast_to_ret = true;
                if (ba.children.size() != 2u || !TryMapLogicalTypeToBridgeDType(ba.return_type, it.kernel_out_dtype)) throw NotImplementedException("Unsupported ARG_MIN/ARG_MAX type");
                break;
            case TENZZA_AGG_OP_BOOL_AND: case TENZZA_AGG_OP_BOOL_OR: it.has_value_col = true; it.kernel_out_dtype = TENZZA_DTYPE_BOOL; break;
            case TENZZA_AGG_OP_BIT_AND: case TENZZA_AGG_OP_BIT_OR: case TENZZA_AGG_OP_BIT_XOR:
                it.has_value_col = cast_to_ret = true; if (!TryMapLogicalTypeToBridgeDType(ba.return_type, it.kernel_out_dtype)) throw NotImplementedException("Unsupported BIT aggregate return type"); break;
            case TENZZA_AGG_OP_QUANTILE_CONT:
                it.has_value_col = true;
                if (!ba.children.empty() && IsTemporalTypeCastToTsForQuantileCont(ba.children[0]->return_type.id()) && ba.return_type.id() == LogicalTypeId::TIMESTAMP) {
                    need_d2ts = true; it.kernel_out_type = LogicalType::TIMESTAMP; it.kernel_out_dtype = TENZZA_DTYPE_I64;
                } else if (!TryMapLogicalTypeToBridgeDType(ba.return_type, it.kernel_out_dtype)) throw NotImplementedException("Unsupported QUANTILE_CONT return type"); break;
            case TENZZA_AGG_OP_CORR: case TENZZA_AGG_OP_COVAR_POP: case TENZZA_AGG_OP_COVAR_SAMP:
                it.has_value_col = it.has_order_col = true; if (ba.children.size() != 2u) throw NotImplementedException("CORR/COVAR requires 2 args");
                it.kernel_out_type = LogicalType::DOUBLE; it.kernel_out_dtype = TENZZA_DTYPE_F64;
                need_dec_f64 = (ba.children[0] && ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL);
                need_ord_dec_f64 = (ba.children[1] && ba.children[1]->return_type.id() == LogicalTypeId::DECIMAL); break;
            default: throw NotImplementedException("Unsupported aggregate op kind");
            }

            const bool is_biv = (it.agg_op == TENZZA_AGG_OP_CORR || it.agg_op == TENZZA_AGG_OP_COVAR_POP || it.agg_op == TENZZA_AGG_OP_COVAR_SAMP);
            if (it.has_value_col) {
                if (ba.children.empty() || !ba.children[0]) throw InternalException("Aggregate missing required value child");
                const bool peel_v = !need_dec_f64 && !need_d2ts && !cast_to_ret &&
                    (is_biv || it.agg_op == TENZZA_AGG_OP_VAR_SAMP || it.agg_op == TENZZA_AGG_OP_VAR_POP || it.agg_op == TENZZA_AGG_OP_STDDEV_SAMP ||
                     it.agg_op == TENZZA_AGG_OP_STDDEV_POP || it.agg_op == TENZZA_AGG_OP_QUANTILE_CONT || it.agg_op == TENZZA_AGG_OP_QUANTILE_DISC);
                const Expression &ev = peel_v ? PeelLosslessFloatCast(*ba.children[0]) : *ba.children[0];
                DeviceColumn vc;
                if (it.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT || !EvalCompositeDistinctArgOnGpu(state, input, ev, vc))
                    vc = cache.EvalExprCached(state, input, ev, ExprLoweringSite::AGG_INPUT);
                if (need_dec_f64 || (is_biv && vc.logical_type.id() == LogicalTypeId::DECIMAL)) vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE);
                else if (need_d2ts) vc = CastColumnOnGpu(state, vc, LogicalType::TIMESTAMP);
                else if (cast_to_ret && vc.dtype != it.kernel_out_dtype) vc = CastColumnOnGpu(state, vc, ba.return_type);
                if (vc.logical_type.id() == LogicalTypeId::INTERVAL) {
                    if (it.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) vc = MakeTemporalComparisonKey(state, vc);
                    else if (it.agg_op == TENZZA_AGG_OP_MIN || it.agg_op == TENZZA_AGG_OP_MAX) {
                        it.agg_op = (it.agg_op == TENZZA_AGG_OP_MIN) ? TENZZA_AGG_OP_ARG_MIN : TENZZA_AGG_OP_ARG_MAX;
                        it.ext_spec.order_col_idx = static_cast<uint32_t>(work.columns.size());
                        work.columns.push_back(MakeTemporalComparisonKey(state, vc));
                    } else if (it.agg_op == TENZZA_AGG_OP_QUANTILE_DISC) {
                        BuildNormalizedIntervalRankColumnOnGpu(state, vc, it.interval_quantile_sorted_src, vc);
                        it.has_interval_quantile_gather = true; it.kernel_out_type = LogicalType::INTEGER; it.kernel_out_dtype = TENZZA_DTYPE_I32;
                    }
                }
                if (it.kernel_out_dtype == TENZZA_DTYPE_VARCHAR && !vc.IsStoreRef()) it.varchar_out_cap = std::max<uint64_t>(16ULL, vc.byte_count);
                it.value_col_idx = static_cast<uint32_t>(work.columns.size()); work.columns.push_back(std::move(vc));
            }
            if (it.has_order_col) {
                if (ba.children.size() < 2u || !ba.children[1]) throw InternalException("Binary aggregate missing second child");
                CheckNonBinaryCollationOrThrow(*ba.children[1]);
                const Expression &eo = (is_biv && !need_ord_dec_f64) ? PeelLosslessFloatCast(*ba.children[1]) : *ba.children[1];
                DeviceColumn oc = cache.EvalExprCached(state, input, eo, ExprLoweringSite::AGG_INPUT);
                if (need_ord_dec_f64 || (is_biv && oc.logical_type.id() == LogicalTypeId::DECIMAL)) oc = CastColumnOnGpu(state, oc, LogicalType::DOUBLE);
                it.ext_spec.order_col_idx = static_cast<uint32_t>(work.columns.size()); work.columns.push_back(std::move(oc));
            }
            if (ba.filter) { it.filter_bitmask = cache.EvalFilterBitmaskCached(state, input, *ba.filter); it.has_filter_mask = true; }
            items.push_back(std::move(it));
        }
    })) { emit_empty(); return; }

    if (work.columns.empty()) work.columns.push_back(MakeConstantColumnOnGpu(Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
    ExtAggSpecBatch full;
    for (auto &it : items) full.Push(it.agg_op, it.value_col_idx, it.has_filter_mask ? 1u : 0u,
                                     it.has_filter_mask ? it.filter_bitmask.As<uint64_t>() : nullptr, &it.ext_spec,
                                     it.is_extended_op, it.kernel_out_type, it.kernel_out_dtype, it.varchar_out_cap);
    for (auto &it : items) if (it.typed_avg) {
        const auto op = it.agg_op == TENZZA_AGG_OP_SUM_DISTINCT ? TENZZA_AGG_OP_COUNT_DISTINCT : TENZZA_AGG_OP_COUNT;
        full.Push(op, it.value_col_idx, it.has_filter_mask ? 1u : 0u,
                  it.has_filter_mask ? it.filter_bitmask.As<uint64_t>() : nullptr, nullptr, false, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL);
    }

    const bool need_rep_keys = wide_keys || has_interval_gk;
    if (need_rep_keys && input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw NotImplementedException("Temporal/wide group keys exceed 32-bit gather row capacity");
    const uint64_t ndv_hint =
        (measured_group_hint > 0ULL)
            ? std::min<uint64_t>(input.row_count, measured_group_hint)
            : ((domain_ndv > 0ULL) ? std::min<uint64_t>(input.row_count, domain_ndv) : 0ULL);
    const uint64_t exact_ndv_bound =
        (measured_group_hint > 0ULL)
            ? std::min<uint64_t>(input.row_count, measured_group_hint)
            : ((exact_domain_ndv > 0ULL) ? std::min<uint64_t>(eff_n, exact_domain_ndv) : 0ULL);
    std::vector<DeviceColumn> rk, ra; DeviceBuffer reps; uint64_t og = 0ULL;
    if (full.aggs.size() <= TENZZA_AGG_MAX_AGGS) {
        TenzzaAggResultDesc res{};
        RunExtendedAggBatchWithRetry(state, work, kspecs, full, ndv_hint, !need_rep_keys, rk, ra, res,
                                     need_rep_keys ? &reps : nullptr, shared_a4, exact_ndv_bound);
        og = res.out_num_groups;
    } else {
        std::vector<TenzzaSortKeySpec> akeys; const TenzzaSortPlanDesc aplan = agg_sink_detail::BuildAscAlignSortPlan(kspecs.size(), akeys);
        ra.reserve(full.aggs.size());
        DeviceTable gid_work; std::vector<TenzzaAggKeySpec> gid_kspecs; DeviceColumn gid_arange; bool use_gid = false;
        for (size_t off = 0u; off < full.aggs.size(); off += TENZZA_AGG_MAX_AGGS) {
            const size_t end = std::min(off + static_cast<size_t>(TENZZA_AGG_MAX_AGGS), full.aggs.size());
            bool bext = false;
            for (size_t idx = off; idx < end; ++idx)
                bext = bext || (idx < items.size() && items[idx].is_extended_op) || full.aggs[idx].agg_op >= TENZZA_AGG_OP_ARG_MIN;
            const bool tail_gid = (off > 0u && use_gid);
            std::vector<DeviceColumn> sk, sa; TenzzaAggResultDesc sres{};
            RunExtendedAggBatchWithRetry(state, tail_gid ? gid_work : work, tail_gid ? gid_kspecs : kspecs, full.Slice(off, end, bext),
                                         (nk == 0u) ? 0ULL : ((off == 0u) ? ndv_hint : og), (nk > 0u) && !(off > 0u && og == 1ULL),
                                         sk, sa, sres, (need_rep_keys && off == 0u) ? &reps : nullptr, (nk > 0u) && shared_a4,
                                         (nk == 0u) ? 0ULL : ((off == 0u) ? exact_ndv_bound : og));
            if (nk == 0u) { og = sres.out_num_groups; for (auto &c : sa) ra.push_back(std::move(c)); continue; }
            if (off == 0u) {
                og = sres.out_num_groups; if (og == 0ULL) break;
                use_gid = agg_sink_detail::PrepareDenseGidFollowupTable(state, work, kspecs, sk, og, full.aggs, &full.exts, end, gid_work, gid_kspecs);
                if (use_gid || og == 1ULL) { if (!need_rep_keys) rk = std::move(sk); for (auto &c : sa) ra.push_back(std::move(c)); continue; }
            } else {
                if (sres.out_num_groups != og) throw InternalException("Multi-batch extended grouped agg group count mismatch");
                if (og == 1ULL) { for (auto &c : sa) ra.push_back(std::move(c)); continue; }
                if (use_gid) { agg_sink_detail::AlignAndAppendDenseGidBatch(state, sk[0], og, gid_arange, sa, ra); continue; }
            }
            DeviceTable kt; kt.row_count = og; kt.device_id = state.device_id; kt.columns = std::move(sk);
            std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = kt.BuildTableDesc(kv);
            DeviceBuffer d_perm(og * sizeof(uint32_t), state.device_id); uint64_t sn = 0ULL;
            DispatchSortMultiKey(kd, aplan, d_perm.As<uint32_t>(), &sn, state.device_id); state.RecordKernelLaunch(1ULL);
            if (sn != og) throw InternalException("Extended aggregate alignment lost group rows");
            if (off == 0u && need_rep_keys) {
                DeviceColumn ids = WrapI32Buf(std::move(reps), og, state.device_id); ids.dtype = TENZZA_DTYPE_U32; ids.logical_type = LogicalType::UINTEGER;
                reps = std::move(GatherColumn(ids, d_perm.As<int32_t>(), sn, false, state.device_id).data);
            } else if (off == 0u) { rk.reserve(nk); for (size_t k = 0u; k < nk; ++k) rk.push_back(GatherColumn(kt.columns[k], d_perm.As<int32_t>(), sn, false, state.device_id)); }
            for (auto &c : sa) ra.push_back(GatherColumn(c, d_perm.As<int32_t>(), sn, false, state.device_id));
        }
    }

    out_rows = og; if (og == 0ULL) return;
    out_k_final.reserve(nk);
    for (size_t k = 0u; k < nk; ++k) out_k_final.push_back(need_rep_keys ? GatherColumn(orig_keys[k], reps.As<int32_t>(), og, false, state.device_id) : std::move(rk[k]));
    CastKeysToExpectedOutputTypes(state, node, act_grps, out_k_final);
    if (!synth) {
        out_a_final.reserve(na);
        size_t count_slot = na;
        for (size_t a = 0u; a < na; ++a) {
            DeviceColumn col = std::move(ra[a]);
            if (items[a].typed_avg) {
                const auto &arg = node.expressions[a]->Cast<BoundAggregateExpression>().children[0];
                col = agg_sink_detail::FinalizeMorselAvg(state, col, ra[count_slot++], arg->return_type);
            }
            if (items[a].has_interval_quantile_gather) col = GatherIntervalFromRankOnGpu(state, items[a].interval_quantile_sorted_src, col);
            else col = agg_sink_detail::CastAggColToReturnType(state, std::move(col), items[a].return_type);
            out_a_final.push_back(std::move(col));
        }
    }
}

} // namespace

namespace agg_sink_detail {

bool PrepareDenseGidFollowupTable(ExecRuntimeState &state, const DeviceTable &work_table, const std::vector<TenzzaAggKeySpec> &key_specs,
                                  const std::vector<DeviceColumn> &batch0_keys, uint64_t num_groups, const std::vector<TenzzaAggSpec> &all_aggs,
                                  const std::vector<TenzzaAggExtSpec> *all_exts_opt, size_t tail_off, DeviceTable &gid_work_out,
                                  std::vector<TenzzaAggKeySpec> &gid_kspecs_out) {
    const uint64_t rows = work_table.row_count, max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    const size_t K = key_specs.size(), ncols = work_table.columns.size();
    if (!K || K > TENZZA_JOIN_MAX_KEYS || !rows || !num_groups || rows > max_i32 || num_groups > max_i32) return false;
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool hr_known = IsHeadroomKnown(hr), is_t1 = (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base);
    DeviceColumn gid_col;
    if (num_groups == 1ULL) {
        if (hr_known && rows > 65536ULL && SaturatingMulU64(rows, 4ULL) > hr / 2ULL) return false;
        gid_col = MakeConstantColumnOnGpu(Value::UINTEGER(0u), LogicalType::UINTEGER, rows, state.device_id);
        gid_col.has_nulls = false; gid_col.valid_bits.Reset();
    } else {
        const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi(); const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (batch0_keys.size() != K || !api.HasHashJoin() || !papi.histogram_scatter) return false;
        const bool has_fm = work_table.has_filter_bitmask && !work_table.filter_bitmask.Empty();
        uint64_t exp_m = (has_fm && work_table.has_filter_surviving_count && work_table.filter_surviving_count <= rows) ? work_table.filter_surviving_count : rows;
        if (has_fm && !(work_table.has_filter_surviving_count && work_table.filter_surviving_count <= rows) &&
            !ops_detail::CountBitmaskSetBitsOnGpu(state, work_table.filter_bitmask, rows, exp_m)) return false;
        const uint64_t est_b = SaturatingAddU64(SaturatingAddU64(SaturatingMulU64(rows, 4ULL), SaturatingMulU64(exp_m, 8ULL)),
                                                SaturatingMulU64(num_groups, is_t1 ? 68ULL : 48ULL));
        if (exp_m < num_groups || exp_m > rows || (hr_known && rows > 65536ULL && est_b > hr / 2ULL)) return false;
        auto norm_key = [&](const DeviceColumn &src) -> DeviceColumn {
            DeviceColumn c = ShareColumn(src);
            if (c.IsNativeNested()) return EncodeNativeNestedSortKeyOnGpu(c, state.device_id);
            if ((c.IsIndexedStoreRef() && !c.CanUseIndexedFlexStr()) || (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && (c.dtype == TENZZA_DTYPE_I128 || (c.ref_table_rows && c.ref_table_rows != c.row_count)))) EnsureFlatOnGpu(c, state.device_id);
            return c;
        };
        std::vector<DeviceColumn> bcols, pcols; std::vector<TenzzaColumnView> bv, pv; std::vector<TenzzaJoinKeySpec> jk(K);
        bcols.reserve(K); pcols.reserve(K); bv.reserve(K); pv.reserve(K);
        for (size_t k = 0u; k < K; ++k) {
            if (key_specs[k].is_expr || key_specs[k].collation_is_non_binary || key_specs[k].col_idx >= ncols) return false;
            DeviceColumn pk = norm_key(work_table.columns[key_specs[k].col_idx]), bk = norm_key(batch0_keys[k]);
            if (pk.row_count != rows || bk.row_count != num_groups || pk.dtype != bk.dtype || pk.dtype < TENZZA_DTYPE_I8 || pk.dtype > TENZZA_DTYPE_I128) return false;
            bv.push_back(bk.MakeViewAllowIndexed()); pv.push_back(pk.MakeViewAllowIndexed()); bcols.push_back(std::move(bk)); pcols.push_back(std::move(pk));
            jk[k] = TenzzaJoinKeySpec{}; jk[k].build_col_idx = jk[k].probe_col_idx = static_cast<uint32_t>(k); jk[k].is_not_distinct_from = 1u; jk[k].cmp_op = TENZZA_JOIN_CMP_EQ;
        }
        TenzzaTableDesc bd{}, pd{}; bd.num_cols = pd.num_cols = static_cast<uint32_t>(K); bd.row_count = num_groups; bd.cols = bv.data(); pd.row_count = rows; pd.cols = pv.data();
        TenzzaJoinPlanDesc jp{}; jp.join_kind = TENZZA_JOIN_INNER; jp.num_keys = static_cast<uint32_t>(K); jp.max_output_pairs = exp_m; jp.keys = jk.data();
        jp.variant_hint = is_t1 ? TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE : TENZZA_JOIN_VARIANT_AUTO;
        jp.is_not_distinct_from_mask = (K < 32u) ? ((1u << K) - 1u) : 0xFFFFFFFFu;
        if (hr_known) jp.vram_budget_bytes = hr / 2ULL;
        if (has_fm) jp.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
        DeviceBuffer dp(exp_m * sizeof(int32_t), state.device_id), db(exp_m * sizeof(int32_t), state.device_id);
        TenzzaJoinResultDesc jr{}; jr.capacity_pairs = exp_m; jr.d_probe_row_ids_out = dp.As<int32_t>(); jr.d_build_row_ids_out = db.As<int32_t>();
        if (has_fm) jr.d_mark_valid_bits_out = const_cast<uint64_t *>(work_table.filter_bitmask.As<uint64_t>());
        const int32_t jrc = api.join_core_eval(&bd, &pd, &jp, &jr, state.device_id);
        if (jrc == TENZZA_ERR_CANCELLED) throw InterruptException();
        if (jrc != TENZZA_JOIN_OK || jr.out_match_count != exp_m) return false;
        state.RecordKernelLaunch(1ULL);
        gid_col = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, rows, 0ULL, false, state.device_id);
        TenzzaColumnView wv{}, dv = gid_col.MakeMutableView(); wv.d_data = db.Data(); wv.row_count = exp_m; wv.dtype = TENZZA_DTYPE_U32; wv.storage_kind = TENZZA_STORAGE_FLAT;
        if (papi.histogram_scatter(dp.As<uint32_t>(), &wv, exp_m, static_cast<uint32_t>(rows), &dv, state.device_id) != TENZZA_PRIM_OK) return false;
        state.RecordKernelLaunch(1ULL); gid_col.row_count = rows; gid_col.has_nulls = false;
    }
    std::vector<uint8_t> used(ncols, 0u);
    for (size_t a = tail_off; a < all_aggs.size(); ++a) {
        if (all_aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR && all_aggs[a].value_col_idx < ncols) used[all_aggs[a].value_col_idx] = 1u;
        if (all_exts_opt && a < all_exts_opt->size() && (*all_exts_opt)[a].order_col_idx < ncols) used[(*all_exts_opt)[a].order_col_idx] = 1u;
    }
    gid_work_out = ShareTable(work_table);
    for (size_t c = 0u; c < ncols; ++c) if (!used[c]) gid_work_out.columns[c] = ShareColumn(gid_col);
    TenzzaAggKeySpec gks{}; gks.col_idx = static_cast<uint32_t>(gid_work_out.columns.size());
    gid_work_out.columns.push_back(std::move(gid_col)); gid_kspecs_out.assign(1u, gks);
    return true;
}

void AlignAndAppendDenseGidBatch(ExecRuntimeState &state, const DeviceColumn &batch_gid_key, uint64_t num_groups,
                                 DeviceColumn &arange_cache, std::vector<DeviceColumn> &batch_aggs, std::vector<DeviceColumn> &out_aggs) {
    DeviceBuffer d_perm(num_groups * sizeof(int32_t), state.device_id); bool have_perm = false; const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.histogram_scatter && num_groups && num_groups <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
        batch_gid_key.IsFlat() && batch_gid_key.dtype == TENZZA_DTYPE_U32 && !batch_gid_key.has_nulls && batch_gid_key.row_count == num_groups) {
        if (arange_cache.row_count != num_groups || arange_cache.dtype != TENZZA_DTYPE_I32) arange_cache = MakeArangeI32(state, num_groups);
        TenzzaColumnView dst_v{}; dst_v.d_data = d_perm.Data(); dst_v.row_count = num_groups; dst_v.dtype = TENZZA_DTYPE_I32; dst_v.storage_kind = TENZZA_STORAGE_FLAT;
        const TenzzaColumnView wv = arange_cache.MakeView();
        have_perm = (papi.histogram_scatter(batch_gid_key.data.As<uint32_t>(), &wv, num_groups, static_cast<uint32_t>(num_groups), &dst_v, state.device_id) == TENZZA_PRIM_OK);
    }
    if (!have_perm) {
        std::vector<TenzzaSortKeySpec> gkeys; const TenzzaSortPlanDesc gplan = BuildAscAlignSortPlan(1u, gkeys);
        DeviceTable gt; gt.row_count = num_groups; gt.device_id = state.device_id; gt.columns.push_back(ShareColumn(batch_gid_key));
        std::vector<TenzzaColumnView> gv; const TenzzaTableDesc gd = gt.BuildTableDesc(gv); uint64_t sn = 0ULL;
        DispatchSortMultiKey(gd, gplan, d_perm.As<uint32_t>(), &sn, state.device_id);
        if (sn != num_groups) throw InternalException("Multi-batch dense group-ID alignment failed");
    }
    state.RecordKernelLaunch(1ULL);
    for (size_t i = 0u; i < batch_aggs.size(); ++i) out_aggs.push_back(GatherColumn(batch_aggs[i], d_perm.As<int32_t>(), num_groups, false, state.device_id));
}

} // namespace agg_sink_detail

DeviceTable ConcatDeviceTablesOnGpu(ExecRuntimeState &state, std::vector<DeviceTable> &tables,
                                    const vector<LogicalType> &output_types, const vector<ColumnBinding> &output_bindings) {
    for (auto &t : tables) {
        if (t.row_count > 0ULL) EnsureHostTableUploadedToGpu(state, t);
    }
    uint64_t launches = 0ULL;
    auto cast_fn = [&](const DeviceColumn &col, const LogicalType &dst_type) {
        return CastColumnOnGpu(state, col, dst_type);
    };
    DeviceTable out = table_concat_bridge::ConcatDeviceTablesOnGpu(
        state.device_id, tables, output_types, output_bindings, cast_fn, &launches);
    if (launches > 0ULL) state.RecordKernelLaunch(launches);
    return out;
}

static bool HasExplicitCustomOrNormalizedAgg(const ExecNode &node) {
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (IsCustomDistinctAggregate(ba) || IsHllExtAggregate(ba)) return true;
        const std::string l = CanonicalFuncName(ba);
        const bool is_topk = ((l == "min" || l == "max") && ba.children.size() == 2u);
        if (ba.IsDistinct() && IsIdempotentDistinctAggName(l) && !is_topk) return true;
        if (ba.order_bys && !ba.order_bys->orders.empty() && IsOrderInsensitiveAggName(l)) return true;
    }
    return false;
}

bool ExecuteExtendedOrGroupingSetsAggregate(ExecRuntimeState &state, const ExecNode &node,
                                            DeviceTable &out_table, DeviceTable *precomputed_input_or_null,
                                            uint64_t measured_group_hint) {
    const bool has_m4 = NodeHasM4GeneralAggregates(node);
    const bool direct_m4_gsets =
        node.has_grouping_sets && has_m4 && node.groups.size() <= static_cast<size_t>(TENZZA_AGG_MAX_KEYS) &&
        !HasExplicitCustomOrNormalizedAgg(node);
    if (!direct_m4_gsets && ExecuteCustomDistinctAggregateNode(state, node, out_table, precomputed_input_or_null)) return true;
    if (!node.has_extended_aggs && !node.has_grouping_sets && node.groups.size() <= TENZZA_AGG_MAX_KEYS &&
        (precomputed_input_or_null || !state.forced_variant.empty() || !PreferSharedIntegerGroup(node))) return false;

    DeviceTable input;
    if (precomputed_input_or_null) input = std::move(*precomputed_input_or_null);
    else input = ExecuteExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);
    ops_detail::ScopedStoreRefPinGuard input_pin_guard(input, nullptr);

    const size_t G = node.groups.size(); AggExprEvalCache cache;
    if (!node.has_grouping_sets) {
        std::vector<idx_t> all_g(G); for (idx_t g = 0; g < G; ++g) all_g[g] = g;
        std::vector<DeviceColumn> ok, oa; uint64_t sr = 0ULL;
        ExecuteSingleGroupingSetAgg(state, node, input, all_g, cache, ok, oa, sr, 0, measured_group_hint);
        if (sr == 0ULL) { out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        out_table = DeviceTable(); out_table.row_count = sr; out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings; out_table.columns.reserve(ok.size() + oa.size());
        for (auto &c : ok) out_table.columns.push_back(std::move(c));
        for (auto &c : oa) out_table.columns.push_back(std::move(c));
        return true;
    }

    vector<GroupingSet> eff_sets = node.grouping_sets;
    if (eff_sets.empty()) { GroupingSet full; for (idx_t g = 0; g < G; ++g) full.insert(g); eff_sets.push_back(std::move(full)); }
    if (!has_m4 && ExecuteStageMultiSinkGroupingSets(state, node, input, eff_sets, cache, out_table)) return true;
    if (!has_m4 && ExecuteFinestSetRollup(state, node, input, eff_sets, cache, out_table)) return true;
    if (has_m4) EnsureCompactedOnGpu(input, state.device_id);
    std::vector<DeviceTable> per_set; per_set.reserve(eff_sets.size());
    for (const auto &gset : eff_sets) {
        std::vector<idx_t> act; std::unordered_map<idx_t, size_t> pos; BuildActiveGroupMap(gset, act, pos);
        if (has_m4) {
            ExecNode sub; sub.kind = ExecNodeKind::AGGREGATE; sub.original_type = node.original_type;
            sub.group_index = node.group_index; sub.aggregate_index = node.aggregate_index;
            sub.groups.reserve(act.size()); sub.expressions.reserve(node.expressions.size());
            sub.output_types.reserve(act.size() + node.expressions.size());
            sub.output_bindings.reserve(act.size() + node.expressions.size());
            for (size_t k = 0u; k < act.size(); ++k) {
                const idx_t gi = act[k];
                sub.groups.push_back(node.groups[gi]->Copy());
                sub.output_types.push_back((gi < node.output_types.size()) ? node.output_types[gi] : node.groups[gi]->return_type);
                sub.output_bindings.push_back((gi < node.output_bindings.size()) ? node.output_bindings[gi] : ColumnBinding(node.group_index, gi));
            }
            for (size_t a = 0u; a < node.expressions.size(); ++a) {
                sub.expressions.push_back(node.expressions[a]->Copy());
                sub.output_types.push_back((G + a < node.output_types.size()) ? node.output_types[G + a] : node.expressions[a]->return_type);
                sub.output_bindings.push_back((G + a < node.output_bindings.size()) ? node.output_bindings[G + a] : ColumnBinding(node.aggregate_index, static_cast<idx_t>(a)));
            }
            sub.extended_agg_specs = node.extended_agg_specs; sub.has_extended_aggs = node.has_extended_aggs;
            sub.has_agg_filters = node.has_agg_filters; sub.has_grouping_sets = false;
            DeviceTable sub_out = ExecuteM4GeneralAggregateOnInput(state, sub, input);
            if (sub_out.row_count > 0ULL) {
                std::vector<DeviceColumn> sk, sa; sk.reserve(act.size()); sa.reserve(node.expressions.size());
                for (size_t k = 0u; k < act.size(); ++k) sk.push_back(std::move(sub_out.columns[k]));
                for (size_t a = 0u; a < node.expressions.size(); ++a) sa.push_back(std::move(sub_out.columns[act.size() + a]));
                per_set.push_back(BuildGroupingSetOutputTable(state, node, gset, pos, sk, sa, sub_out.row_count));
            }
            continue;
        }
        std::vector<DeviceColumn> sk, sa; uint64_t sr = 0ULL;
        ExecuteSingleGroupingSetAgg(state, node, input, act, cache, sk, sa, sr);
        if (eff_sets.size() > 1u && input.row_count > 1048576ULL) cache.Clear();
        if (sr > 0ULL) per_set.push_back(BuildGroupingSetOutputTable(state, node, gset, pos, sk, sa, sr));
    }
    out_table = ConcatDeviceTablesOnGpu(state, per_set, node.output_types, node.output_bindings);
    return true;
}

} // namespace tenzza
} // namespace duckdb
