// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for extended aggregates, exact composite grouping, mixed standard +
// extended aggregates, universal per-aggregate FILTER (WHERE ...), GROUPING SETS / ROLLUP / CUBE
// + GROUPING(...) bitmask materialization, and multi-table GPU concatenation.
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/agg_temporal_quantile.hpp"
#include "executor/ops_table_concat_detail.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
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

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);
uint64_t EstimateGroupedAggNdv(ExecRuntimeState &state, const ExecNode &agg_node,
                               uint64_t input_row_count);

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
uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows,
                                     uint64_t estimated_ndv, bool has_limit, uint32_t num_keys,
                                     uint32_t num_aggs, bool all_fixed_keys_and_aggs,
                                     uint64_t bytes_per_group, uint64_t default_cap,
                                     uint64_t initial_floor);
} // namespace ops_detail

namespace {

// Kept visible in anonymous namespace for included `executor/agg_ext_peel.hpp`.
inline const Expression &PeelLosslessFloatCast(const Expression &expr) {
    return agg_sink_detail::PeelLosslessFloatCast(expr);
}
inline void ShareInputFilterBitmask(const DeviceTable &src, DeviceTable &dst) {
    ops_detail::ShareFilterBitmaskMeta(src, dst);
}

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
    bool has_ext;
    ExtAggSpecBatch() : has_ext(false) {}

    void Clear() {
        aggs.clear(); exts.clear(); types.clear(); dtypes.clear(); vcaps.clear();
        has_ext = false;
    }
    void Push(TenzzaAggOpKind op, uint32_t vcol, uint8_t hfm, uint64_t *fm_ptr,
              const TenzzaAggExtSpec *ext_or_null, bool is_ext, const LogicalType &lt,
              TenzzaDType dt, uint64_t vcap) {
        TenzzaAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = static_cast<int32_t>(op);
        as.value_col_idx = vcol;
        as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
        as.has_filter_mask = hfm;
        as.d_filter_bitmask_or_null = fm_ptr;
        TenzzaAggExtSpec es;
        if (ext_or_null) {
            es = *ext_or_null;
        } else {
            std::memset(&es, 0, sizeof(es));
            es.order_col_idx = std::numeric_limits<uint32_t>::max();
        }
        has_ext = has_ext || is_ext || (op >= TENZZA_AGG_OP_ARG_MIN);
        aggs.push_back(as);
        exts.push_back(es);
        types.push_back(lt);
        dtypes.push_back(dt);
        vcaps.push_back(vcap);
    }
    ExtAggSpecBatch Slice(size_t off, size_t end, bool slice_ext) const {
        ExtAggSpecBatch sub;
        sub.aggs.assign(aggs.begin() + off, aggs.begin() + end);
        sub.exts.assign(exts.begin() + off, exts.begin() + end);
        sub.types.assign(types.begin() + off, types.begin() + end);
        sub.dtypes.assign(dtypes.begin() + off, dtypes.begin() + end);
        sub.vcaps.assign(vcaps.begin() + off, vcaps.begin() + end);
        sub.has_ext = slice_ext;
        return sub;
    }
};

struct PreparedExtAggItem {
    TenzzaAggOpKind agg_op;
    bool is_extended_op, has_value_col, has_order_col, has_filter_mask;
    uint32_t value_col_idx;
    DeviceBuffer filter_bitmask;
    TenzzaAggExtSpec ext_spec;
    LogicalType return_type, kernel_out_type;
    TenzzaDType kernel_out_dtype;
    uint64_t varchar_out_cap;
    uint8_t decimal_post_scale;
    bool decimal_cont_quantile_trunc, has_interval_quantile_gather;
    DeviceColumn interval_quantile_sorted_src;

    PreparedExtAggItem()
        : agg_op(TENZZA_AGG_OP_COUNT_STAR), is_extended_op(false), has_value_col(false),
          has_order_col(false), has_filter_mask(false), value_col_idx(0u),
          return_type(LogicalType::BIGINT), kernel_out_type(LogicalType::BIGINT),
          kernel_out_dtype(TENZZA_DTYPE_I64), varchar_out_cap(0ULL), decimal_post_scale(0u),
          decimal_cont_quantile_trunc(false), has_interval_quantile_gather(false) {
        std::memset(&ext_spec, 0, sizeof(ext_spec));
        ext_spec.order_col_idx = std::numeric_limits<uint32_t>::max();
        ext_spec.quantile_q = 0.5;
    }
};

const DeviceColumn *DirectFilterInput(const DeviceTable &input, const Expression &expr) {
    size_t idx = 0u;
    if (!fused_stage_op::ResolveBoundColSlot(input, expr, idx)) return nullptr;
    return (input.columns[idx].dtype == TENZZA_DTYPE_BOOL) ? &input.columns[idx] : nullptr;
}

bool SameFilterInput(const DeviceColumn *a, const DeviceColumn *b) {
    if (!a || !b || a->row_count != b->row_count || a->device_id != b->device_id ||
        a->storage_kind != b->storage_kind || a->has_nulls != b->has_nulls) {
        return false;
    }
    if (a->IsStoreRef()) {
        return a->ref_table_hash == b->ref_table_hash && a->ref_col_idx == b->ref_col_idx &&
               a->ref_table_rows == b->ref_table_rows;
    }
    return !a->data.Empty() && a->data.Data() == b->data.Data() &&
           a->valid_bits.Data() == b->valid_bits.Data();
}

void BuildActiveGroupMap(const GroupingSet &gset, std::vector<idx_t> &active_out,
                         std::unordered_map<idx_t, size_t> &pos_out) {
    active_out.clear();
    pos_out.clear();
    for (GroupingSet::const_iterator it = gset.begin(); it != gset.end(); ++it) {
        pos_out[*it] = active_out.size();
        active_out.push_back(*it);
    }
}

void CastKeysToExpectedOutputTypes(ExecRuntimeState &state, const ExecNode &node,
                                   const std::vector<idx_t> &active_groups,
                                   std::vector<DeviceColumn> &key_cols) {
    for (size_t k = 0u; k < active_groups.size(); ++k) {
        const idx_t gi = active_groups[k];
        const LogicalType &exp_t =
            (gi < node.output_types.size()) ? node.output_types[gi] : node.groups[gi]->return_type;
        if (key_cols[k].logical_type != exp_t) key_cols[k] = CastColumnOnGpu(state, key_cols[k], exp_t);
    }
}

bool PreferSharedIntegerGroup(const ExecNode &node) {
    if (node.kind != ExecNodeKind::AGGREGATE || node.groups.size() < 2u ||
        node.children.size() != 1u || !node.children[0] || node.is_two_stage_gpu_agg ||
        node.expressions.size() < 2u || node.extended_agg_specs.size() != node.expressions.size()) {
        return false;
    }
    const ExecNode &child = *node.children[0];
    if (child.has_estimated_cardinality && child.estimated_cardinality) {
        const uint64_t rows = child.estimated_cardinality;
        if (rows <= 256ULL) return false;
        const size_t slots = std::min<size_t>(node.expressions.size(), TENZZA_AGG_MAX_AGGS);
        if (node.has_estimated_cardinality && node.estimated_cardinality > 256ULL &&
            node.estimated_cardinality > rows / (slots * 12u)) {
            return false;
        }
    }
    for (size_t k = 0u; k < node.groups.size(); ++k) {
        if (!node.groups[k] || !ResolveColumnType(node.groups[k]->return_type).InlineFixed64() ||
            node.groups[k]->IsVolatile() || node.groups[k]->HasSubquery()) {
            return false;
        }
    }
    bool arithmetic = false, shared = false;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        const TenzzaAggOpKind op = node.extended_agg_specs[i].agg_op;
        if (op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (op != TENZZA_AGG_OP_SUM_I128 && op != TENZZA_AGG_OP_COUNT && op != TENZZA_AGG_OP_AVG) return false;
        const BoundAggregateExpression &agg = node.expressions[i]->Cast<BoundAggregateExpression>();
        if (agg.children.size() != 1u || !agg.children[0] || agg.IsDistinct() ||
            agg.children[0]->IsVolatile() || agg.children[0]->HasSubquery() ||
            (agg.filter && agg.filter->IsVolatile())) {
            return false;
        }
        const ColumnTypeInfo info = ResolveColumnType(agg.children[0]->return_type);
        if (!info.InlineFixed64() || info.dtype == TENZZA_DTYPE_F32 || info.dtype == TENZZA_DTYPE_F64) return false;
        arithmetic = arithmetic || (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_AVG);
        const size_t first = i - i % TENZZA_AGG_MAX_AGGS;
        for (size_t j = first; !shared && j < i; ++j) {
            const BoundAggregateExpression &prior = node.expressions[j]->Cast<BoundAggregateExpression>();
            if (static_cast<bool>(prior.filter) != static_cast<bool>(agg.filter) ||
                (agg.filter && !agg.filter->Equals(*prior.filter))) {
                continue;
            }
            shared = prior.children.empty() || agg.children[0]->Equals(*prior.children[0]);
        }
    }
    return arithmetic && (shared || node.expressions.size() >= 3u);
}

void RunExtendedAggBatchWithRetry(
    ExecRuntimeState &state, const DeviceTable &work_table,
    const std::vector<TenzzaAggKeySpec> &key_specs, const ExtAggSpecBatch &batch,
    uint64_t ndv_hint, bool materialize_keys, std::vector<DeviceColumn> &out_key_cols,
    std::vector<DeviceColumn> &out_agg_cols, TenzzaAggResultDesc &final_res,
    DeviceBuffer *representatives_out = nullptr, bool shared_standard_a4 = false) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const bool batch_has_ext = batch.has_ext || shared_standard_a4;
    if (batch_has_ext && !api.HasGroupedAggExt()) {
        throw NotImplementedException("Native GPU tenzza_agg_eval_ext symbol unavailable");
    }
    if (!batch_has_ext && !api.HasGroupedAgg()) {
        throw NotImplementedException("Native GPU tenzza_agg_eval symbol unavailable");
    }

    std::vector<DeviceColumn> mat_holders, nested_row_id_holders;
    std::vector<uint8_t> encoded_nested_col;
    std::vector<const DeviceColumn *> eff_cols;
    std::vector<TenzzaColumnView> work_views;
    agg_sink_detail::PrepareWorkTableViews(state, work_table, batch.aggs, &batch.exts, true,
                                           batch_has_ext, true, mat_holders, encoded_nested_col,
                                           eff_cols, work_views);

    std::vector<TenzzaAggSpec> eff_agg_specs = batch.aggs;
    std::vector<TenzzaAggExtSpec> eff_ext_specs = batch.exts;
    std::vector<LogicalType> eff_out_agg_types = batch.types;
    std::vector<TenzzaDType> eff_out_agg_dtypes = batch.dtypes;
    std::vector<int32_t> nested_agg_orig_col;
    bool eff_batch_has_ext = batch_has_ext;
    ops_detail::PrepareNestedExtAggRewrite(
        state, work_table, encoded_nested_col, work_views, eff_agg_specs, eff_ext_specs,
        eff_out_agg_types, eff_out_agg_dtypes, nested_agg_orig_col, nested_row_id_holders,
        eff_batch_has_ext);
    if (eff_batch_has_ext && !api.HasGroupedAggExt()) {
        throw NotImplementedException("Native GPU tenzza_agg_eval_ext symbol unavailable");
    }

    TenzzaTableDesc work_desc; std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work_table.row_count;
    work_desc.cols = work_views.empty() ? nullptr : &work_views[0];

    const bool tier1 = agg_sink_detail::IsAggTier1Base(state, state.active_node_plan);
    TenzzaAggPlanDesc plan; std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = (shared_standard_a4 || (tier1 && !key_specs.empty()))
                            ? TENZZA_AGG_VARIANT_A4_GLOBAL_HASH : TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(batch.aggs.size());
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.aggs = eff_agg_specs.empty() ? nullptr : &eff_agg_specs[0];
    plan.d_global_filter_bitmask_or_null =
        work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;

    const uint64_t eff_rows = (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
                               work_table.filter_surviving_count <= work_table.row_count)
                                  ? work_table.filter_surviving_count : work_table.row_count;
    const uint64_t max_possible_groups = (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, eff_rows);
    const uint64_t initial_floor = (batch_has_ext && plan.num_keys > 1u) ? 256ULL : 64ULL;

    bool need_rep_ids = false; uint64_t dummy_bpg = 0ULL;
    uint64_t cap_groups = agg_sink_detail::ComputeInitialAggGroupCap(
        state.device_id, eff_rows, ndv_hint, false, 0ULL, false, materialize_keys,
        representatives_out != nullptr, key_specs, key_specs, encoded_nested_col, eff_cols,
        eff_out_agg_dtypes, nullptr, nullptr, initial_floor, false, need_rep_ids, dummy_bpg);
    uint64_t varchar_out_boost = 1ULL;
    DeviceBuffer d_rep_row_ids;

    for (int attempt = 0; attempt < 24; ++attempt) {
        plan.ndv_hint = (attempt > 0)
                            ? cap_groups
                            : ((ndv_hint > 0ULL) ? std::min<uint64_t>(max_possible_groups, ndv_hint) : 0ULL);
        if (batch_has_ext && plan.num_keys > 1u && plan.ndv_hint && plan.ndv_hint < initial_floor) {
            plan.ndv_hint = std::min<uint64_t>(max_possible_groups, initial_floor);
        }
        if (need_rep_ids) d_rep_row_ids.Allocate(cap_groups * sizeof(uint32_t), state.device_id);
        else d_rep_row_ids.Reset();

        bool any_out_varchar = false; uint64_t max_vcap = 0ULL;
        std::vector<TenzzaColumnView> out_key_views, out_agg_views;
        agg_sink_detail::AllocateAggOutputCols(
            state.device_id, cap_groups, varchar_out_boost, materialize_keys, key_specs,
            eff_agg_specs, eff_cols, eff_out_agg_types, eff_out_agg_dtypes, batch.vcaps, nullptr,
            nullptr, nullptr, out_key_cols, out_key_views, out_agg_cols, out_agg_views,
            any_out_varchar, max_vcap);
        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.d_rep_row_ids_out = need_rep_ids ? d_rep_row_ids.As<uint32_t>() : nullptr;
        final_res.out_key_cols = out_key_views.empty() ? nullptr : &out_key_views[0];
        final_res.out_agg_cols = out_agg_views.empty() ? nullptr : &out_agg_views[0];

        const int32_t rc =
            eff_batch_has_ext
                ? api.agg_eval_ext(&work_desc, &plan,
                                   eff_ext_specs.empty() ? nullptr : &eff_ext_specs[0], &final_res,
                                   state.device_id)
                : api.agg_eval(&work_desc, &plan, &final_res, state.device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            if (!agg_sink_detail::HandleAggBufferTooSmall(final_res.out_num_groups,
                                                          max_possible_groups, any_out_varchar,
                                                          max_vcap, false, cap_groups,
                                                          varchar_out_boost)) {
                if (any_out_varchar) {
                    throw NotImplementedException(
                        "Extended GPU grouped aggregation VARCHAR output exceeds 32-bit flat buffer limit");
                }
                ThrowOnAggStatus(rc);
            }
            continue;
        }
        ThrowOnAggStatus(rc);

        const uint64_t out_groups = final_res.out_num_groups;
        for (size_t k = 0u; k < out_key_cols.size(); ++k) {
            if (k < key_specs.size() && key_specs[k].col_idx < encoded_nested_col.size() &&
                encoded_nested_col[key_specs[k].col_idx]) {
                out_key_cols[k] = GatherColumn(work_table.columns[key_specs[k].col_idx],
                                               d_rep_row_ids.As<int32_t>(), out_groups, false, state.device_id);
                continue;
            }
            out_key_cols[k].row_count = out_groups; out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
        }
        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = out_groups; out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
            if (a < nested_agg_orig_col.size() && nested_agg_orig_col[a] >= 0) {
                out_agg_cols[a] = ops_detail::GatherNestedAggWinnerOnGpu(
                    state, work_table.columns[static_cast<uint32_t>(nested_agg_orig_col[a])],
                    out_agg_cols[a], out_groups);
            }
        }
        RecordExecutedAggVariant(state, final_res.executed_variant, plan.num_keys == 0u);
        state.RecordKernelLaunch(1ULL);
        if (representatives_out) *representatives_out = std::move(d_rep_row_ids);
        return;
    }
    throw InternalException("Extended GPU grouped aggregation exceeded buffer-growth retry limit");
}

struct AggExprEvalCache {
    struct CachedCol { const Expression *expr; DeviceColumn col; };
    struct CachedFilter {
        const Expression *expr;
        const DeviceColumn *direct_input;
        DeviceBuffer bitmask;
    };
    std::vector<CachedCol> cols;
    std::vector<CachedFilter> filters;

    void Clear() { cols.clear(); filters.clear(); }
    static bool IsCacheableExpr(const Expression &expr) {
        return !expr.IsVolatile() && !expr.HasSubquery() && !expr.HasParameter() &&
               !ExprContainsErrorFunction(expr);
    }
    DeviceColumn EvalExprCached(ExecRuntimeState &state, const DeviceTable &input,
                                const Expression &expr, ExprLoweringSite site) {
        const bool cacheable = IsCacheableExpr(expr);
        if (cacheable) {
            for (size_t i = 0u; i < cols.size(); ++i) {
                if (cols[i].expr->return_type == expr.return_type && cols[i].expr->Equals(expr)) {
                    return ShareColumn(cols[i].col);
                }
            }
        }
        DeviceColumn evaluated = EvaluateExprOnGpu(state, input, expr, site);
        if (cacheable) {
            CachedCol entry;
            entry.expr = &expr;
            entry.col = ShareColumn(evaluated);
            cols.push_back(std::move(entry));
        }
        return evaluated;
    }
    DeviceBuffer EvalFilterBitmaskCached(ExecRuntimeState &state, const DeviceTable &input,
                                         const Expression &filter_expr) {
        const bool cacheable = IsCacheableExpr(filter_expr);
        const DeviceColumn *source = cacheable ? DirectFilterInput(input, filter_expr) : nullptr;
        if (cacheable) {
            for (size_t i = 0u; i < filters.size(); ++i) {
                if (SameFilterInput(filters[i].direct_input, source) ||
                    filters[i].expr->Equals(filter_expr)) {
                    return filters[i].bitmask.Share();
                }
            }
        }
        DeviceColumn fcol = EvaluateExprOnGpu(state, input, filter_expr, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        DeviceBuffer mask = PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
        if (cacheable) {
            CachedFilter entry;
            entry.expr = &filter_expr;
            entry.direct_input = source;
            entry.bitmask = mask.Share();
            filters.push_back(std::move(entry));
        }
        return mask;
    }
};

// Runs `eval_fn()`, compacting a lazy-bitmask input once on OutOfRange/ConversionException.
// Returns false iff compaction reduced `input.row_count` to 0.
template <typename EvalFn>
bool EvalWithLazyBitmaskCompactRetry(ExecRuntimeState &state, DeviceTable &input,
                                     AggExprEvalCache &expr_cache, EvalFn eval_fn) {
    for (int pass = 0; pass < 2; ++pass) {
        try {
            eval_fn();
            return true;
        } catch (const OutOfRangeException &) {
            if (pass != 0 || !input.has_filter_bitmask) throw;
        } catch (const ConversionException &) {
            if (pass != 0 || !input.has_filter_bitmask) throw;
        }
        EnsureCompactedOnGpu(input, state.device_id);
        expr_cache.Clear();
        if (input.row_count == 0ULL) return false;
    }
    return true;
}

void CompactInputIfErrorExpr(ExecRuntimeState &state, const ExecNode &node,
                             const std::vector<idx_t> &active_groups, DeviceTable &input,
                             AggExprEvalCache &expr_cache) {
    if (!input.has_filter_bitmask) return;
    bool need_compact = false;
    for (size_t k = 0u; !need_compact && k < active_groups.size(); ++k) {
        if (node.groups[active_groups[k]] && ExprContainsErrorFunction(*node.groups[active_groups[k]])) {
            need_compact = true;
        }
    }
    for (size_t a = 0u; !need_compact && a < node.expressions.size(); ++a) {
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; !need_compact && c < ba.children.size(); ++c) {
            if (ba.children[c] && ExprContainsErrorFunction(*ba.children[c])) need_compact = true;
        }
        if (!need_compact && ba.filter && ExprContainsErrorFunction(*ba.filter)) need_compact = true;
    }
    if (need_compact) {
        EnsureCompactedOnGpu(input, state.device_id);
        expr_cache.Clear();
    }
}

DeviceTable BuildGroupingSetOutputTable(ExecRuntimeState &state, const ExecNode &node,
                                        const GroupingSet &gset,
                                        const std::unordered_map<idx_t, size_t> &group_to_pos,
                                        std::vector<DeviceColumn> &sub_keys,
                                        std::vector<DeviceColumn> &sub_aggs, uint64_t sub_rows) {
    const size_t G = node.groups.size(), A = node.expressions.size(), F = node.grouping_functions.size();
    DeviceTable gs_tbl;
    gs_tbl.row_count = sub_rows;
    gs_tbl.device_id = state.device_id;
    gs_tbl.bindings = node.output_bindings;
    gs_tbl.columns.reserve(G + A + F);
    for (idx_t g = 0; g < G; ++g) {
        const LogicalType &gtype =
            (g < node.output_types.size()) ? node.output_types[g] : node.groups[g]->return_type;
        std::unordered_map<idx_t, size_t>::const_iterator it = group_to_pos.find(g);
        if (it != group_to_pos.end()) gs_tbl.columns.push_back(std::move(sub_keys[it->second]));
        else gs_tbl.columns.push_back(MakeAllNullColumnOnGpu(gtype, sub_rows, state.device_id));
    }
    for (size_t a = 0u; a < A; ++a) gs_tbl.columns.push_back(std::move(sub_aggs[a]));
    for (size_t f = 0u; f < F; ++f) {
        const int64_t gval = ComputeGroupingFunctionValue(gset, node.grouping_functions[f]);
        const LogicalType &ftype =
            (G + A + f < node.output_types.size()) ? node.output_types[G + A + f] : LogicalType::BIGINT;
        gs_tbl.columns.push_back(
            MakeConstantColumnOnGpu(Value::BIGINT(gval), ftype, sub_rows, state.device_id));
    }
    return gs_tbl;
}

DeviceColumn FinalizeRollupAvgOnGpu(ExecRuntimeState &state, const DeviceColumn &sum_col,
                                    const DeviceColumn &cnt_col, uint8_t decimal_post_scale,
                                    const LogicalType &return_type) {
    if (sum_col.row_count == 0ULL) {
        TenzzaDType dt = TENZZA_DTYPE_F64;
        TryMapLogicalTypeToBridgeDType(return_type, dt);
        return AllocateDeviceColumn(return_type, dt, 0ULL, 0ULL, true, state.device_id);
    }
    DeviceColumn avg_col = agg_sink_detail::ComputeSafeAvgDivF64OnGpu(state, sum_col, cnt_col);
    if (decimal_post_scale > 0u) avg_col = ScaleDecimalF64OnGpu(state, avg_col, decimal_post_scale);
    return agg_sink_detail::CastAggColToReturnType(state, std::move(avg_col), return_type);
}

struct RollupAggPlanItem {
    TenzzaAggOpKind orig_op, finest_op0, rollup_op0;
    LogicalType finest_type0, rollup_type0, return_type;
    TenzzaDType finest_dtype0, rollup_dtype0;
    size_t partial_idx0, partial_idx1;
    bool has_second_partial, need_dec_f64_cast, cast_val_to_return;
    uint8_t decimal_post_scale;
    RollupAggPlanItem()
        : orig_op(TENZZA_AGG_OP_COUNT_STAR), finest_op0(TENZZA_AGG_OP_COUNT_STAR),
          rollup_op0(TENZZA_AGG_OP_SUM_I128), finest_type0(LogicalType::BIGINT),
          rollup_type0(LogicalType::HUGEINT), return_type(LogicalType::BIGINT),
          finest_dtype0(TENZZA_DTYPE_I64), rollup_dtype0(TENZZA_DTYPE_I128), partial_idx0(0u),
          partial_idx1(0u), has_second_partial(false), need_dec_f64_cast(false),
          cast_val_to_return(false), decimal_post_scale(0u) {}
};

bool ResolveExtendedAggSpecForNode(const ExecNode &node, size_t a, const BoundAggregateExpression &ba,
                                   ExecExtendedAggSpec &spec_out, std::string *fail_out = nullptr) {
    if (a < node.extended_agg_specs.size()) { spec_out = node.extended_agg_specs[a]; return true; }
    ExtendedAggItemDesc ci;
    if (!TryClassifyExtendedAggregate(ba, ci, true)) {
        if (fail_out) *fail_out = ci.fail_reason;
        return false;
    }
    spec_out.agg_op = ci.agg_op; spec_out.is_extended_op = ci.is_extended_op;
    spec_out.has_order_arg = ci.has_order_arg; spec_out.is_quantile = ci.is_quantile;
    spec_out.quantile_q = ci.quantile_q; spec_out.quantile_desc = ci.quantile_desc;
    spec_out.ext_spec = ci.ext_spec;
    return true;
}

DeviceColumn MakeEmptyUngroupedAggCol(TenzzaAggOpKind op, const LogicalType &rt, int32_t device_id) {
    return (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT || op == TENZZA_AGG_OP_COUNT_DISTINCT)
               ? MakeConstantColumnOnGpu(Value::BIGINT(0), rt, 1ULL, device_id)
               : MakeAllNullColumnOnGpu(rt, 1ULL, device_id);
}

bool TryExecuteFinestSetRollup(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                               const vector<GroupingSet> &eff_sets, AggExprEvalCache &expr_cache,
                               DeviceTable &out_table) {
    if (eff_sets.size() < 2u || input.row_count == 0ULL) return false;
    size_t finest_idx = 0u;
    for (size_t s = 1u; s < eff_sets.size(); ++s) {
        if (eff_sets[s].size() > eff_sets[finest_idx].size()) finest_idx = s;
    }
    const GroupingSet &finest_set = eff_sets[finest_idx];
    if (finest_set.empty() || finest_set.size() > TENZZA_AGG_MAX_KEYS) return false;
    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        for (GroupingSet::const_iterator it = eff_sets[s].begin(); it != eff_sets[s].end(); ++it) {
            if (finest_set.find(*it) == finest_set.end()) return false;
        }
    }

    const size_t G = node.groups.size(), A = node.expressions.size(), F = node.grouping_functions.size();
    std::vector<RollupAggPlanItem> plan_items;
    plan_items.reserve(A);
    size_t total_partials = 0u;
    for (size_t a = 0u; a < A; ++a) {
        if (node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || (ba.order_bys && !ba.order_bys->orders.empty())) return false;
        CheckNonBinaryCollationOrThrow(ba);
        ExecExtendedAggSpec es;
        if (!ResolveExtendedAggSpecForNode(node, a, ba, es)) return false;
        const TenzzaAggOpKind op = es.agg_op;
        RollupAggPlanItem item;
        item.orig_op = op;
        item.return_type = ba.return_type;
        item.partial_idx0 = total_partials;
        const LogicalType *c0 =
            (!ba.children.empty() && ba.children[0]) ? &ba.children[0]->return_type : nullptr;
        if (c0 && c0->id() == LogicalTypeId::SQLNULL) return false;

        switch (op) {
        case TENZZA_AGG_OP_COUNT_STAR: case TENZZA_AGG_OP_COUNT:
            if (op == TENZZA_AGG_OP_COUNT && !c0) return false;
            item.finest_op0 = op; item.rollup_op0 = TENZZA_AGG_OP_SUM_I128;
            item.finest_type0 = LogicalType::BIGINT; item.finest_dtype0 = TENZZA_DTYPE_I64;
            item.rollup_type0 = LogicalType::HUGEINT; item.rollup_dtype0 = TENZZA_DTYPE_I128;
            total_partials += 1u; break;
        case TENZZA_AGG_OP_SUM_I128: case TENZZA_AGG_OP_SUM_F64:
            if (!c0) return false;
            item.finest_op0 = item.rollup_op0 = op;
            item.finest_type0 = item.rollup_type0 = (op == TENZZA_AGG_OP_SUM_F64) ? LogicalType::DOUBLE : LogicalType::HUGEINT;
            item.finest_dtype0 = item.rollup_dtype0 = (op == TENZZA_AGG_OP_SUM_F64) ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
            item.need_dec_f64_cast = (op == TENZZA_AGG_OP_SUM_F64 && c0->id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(*c0) > 0u);
            total_partials += 1u; break;
        case TENZZA_AGG_OP_AVG: {
            TenzzaDType cdt = TENZZA_DTYPE_I64;
            if (!c0 || !TryMapLogicalTypeToBridgeDType(*c0, cdt) || c0->id() == LogicalTypeId::INTERVAL ||
                c0->id() == LogicalTypeId::TIME_TZ || cdt == TENZZA_DTYPE_VARCHAR || cdt == TENZZA_DTYPE_I128) return false;
            const bool is_f = (cdt == TENZZA_DTYPE_F32 || cdt == TENZZA_DTYPE_F64);
            item.finest_op0 = item.rollup_op0 = is_f ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128;
            item.finest_type0 = item.rollup_type0 = is_f ? LogicalType::DOUBLE : LogicalType::HUGEINT;
            item.finest_dtype0 = item.rollup_dtype0 = is_f ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
            if (c0->id() == LogicalTypeId::DECIMAL) item.decimal_post_scale = DecimalType::GetScale(*c0);
            item.has_second_partial = true; item.partial_idx1 = total_partials + 1u; total_partials += 2u; break;
        }
        case TENZZA_AGG_OP_MIN: case TENZZA_AGG_OP_MAX:
        case TENZZA_AGG_OP_BOOL_AND: case TENZZA_AGG_OP_BOOL_OR:
        case TENZZA_AGG_OP_BIT_AND: case TENZZA_AGG_OP_BIT_OR: case TENZZA_AGG_OP_BIT_XOR: {
            if (!c0 || ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) && c0->id() == LogicalTypeId::INTERVAL)) return false;
            const bool is_bool = (op == TENZZA_AGG_OP_BOOL_AND || op == TENZZA_AGG_OP_BOOL_OR);
            TenzzaDType rdt = TENZZA_DTYPE_BOOL;
            if (!is_bool && !TryMapLogicalTypeToBridgeDType(ba.return_type, rdt)) return false;
            item.finest_op0 = item.rollup_op0 = op;
            item.finest_type0 = item.rollup_type0 = is_bool ? LogicalType::BOOLEAN : ba.return_type;
            item.finest_dtype0 = item.rollup_dtype0 = rdt;
            item.cast_val_to_return = (op == TENZZA_AGG_OP_BIT_AND || op == TENZZA_AGG_OP_BIT_OR || op == TENZZA_AGG_OP_BIT_XOR);
            total_partials += 1u; break;
        }
        default: return false;
        }
        plan_items.push_back(item);
    }
    const bool synthetic_count = (A == 0u);
    if (!synthetic_count && total_partials > TENZZA_AGG_MAX_AGGS) return false;

    std::vector<idx_t> finest_groups;
    std::unordered_map<idx_t, size_t> finest_group_pos;
    BuildActiveGroupMap(finest_set, finest_groups, finest_group_pos);
    CompactInputIfErrorExpr(state, node, finest_groups, input, expr_cache);
    if (input.row_count == 0ULL) return false;

    DeviceTable finest_work;
    std::vector<TenzzaAggKeySpec> finest_key_specs;
    ExtAggSpecBatch finest_batch;
    std::vector<DeviceBuffer> owned_filters;
    const bool eval_ok = EvalWithLazyBitmaskCompactRetry(state, input, expr_cache, [&]() {
        finest_work = DeviceTable();
        finest_work.row_count = input.row_count;
        finest_work.device_id = state.device_id;
        ShareInputFilterBitmask(input, finest_work);
        finest_key_specs.clear();
        finest_batch.Clear();
        owned_filters.clear();
        for (size_t k = 0u; k < finest_groups.size(); ++k) {
            const idx_t gi = finest_groups[k];
            CheckNonBinaryCollationOrThrow(*node.groups[gi]);
            TenzzaAggKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.col_idx = static_cast<uint32_t>(finest_work.columns.size());
            finest_work.columns.push_back(expr_cache.EvalExprCached(
                state, input, *node.groups[gi], ExprLoweringSite::GROUP_BY_KEY));
            finest_key_specs.push_back(ks);
        }
        if (synthetic_count) {
            finest_batch.Push(TENZZA_AGG_OP_COUNT_STAR, 0u, 0u, nullptr, nullptr, false,
                              LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL);
            return;
        }
        for (size_t a = 0u; a < A; ++a) {
            const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            const RollupAggPlanItem &it = plan_items[a];
            uint32_t vcol_idx = 0u;
            uint64_t vcap = 0ULL;
            if (it.finest_op0 != TENZZA_AGG_OP_COUNT_STAR) {
                DeviceColumn vc = expr_cache.EvalExprCached(state, input, *ba.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                if (it.need_dec_f64_cast) vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE);
                else if (it.cast_val_to_return && vc.dtype != it.finest_dtype0) {
                    vc = CastColumnOnGpu(state, vc, it.return_type);
                }
                if (it.finest_dtype0 == TENZZA_DTYPE_VARCHAR && !vc.IsStoreRef()) {
                    vcap = std::max<uint64_t>(16ULL, vc.byte_count);
                }
                vcol_idx = static_cast<uint32_t>(finest_work.columns.size());
                finest_work.columns.push_back(std::move(vc));
            }
            uint64_t *fm_ptr = nullptr;
            uint8_t hfm = 0u;
            if (ba.filter) {
                DeviceBuffer fm = expr_cache.EvalFilterBitmaskCached(state, input, *ba.filter);
                fm_ptr = fm.As<uint64_t>();
                hfm = 1u;
                owned_filters.push_back(std::move(fm));
            }
            finest_batch.Push(it.finest_op0, vcol_idx, hfm, fm_ptr, nullptr, false,
                              it.finest_type0, it.finest_dtype0, vcap);
            if (it.has_second_partial) {
                finest_batch.Push(TENZZA_AGG_OP_COUNT, vcol_idx, hfm, fm_ptr, nullptr, false,
                                  LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL);
            }
        }
    });
    if (!eval_ok) return false;

    const uint64_t ndv_hint = EstimateGroupedAggNdv(state, node, input.row_count);
    std::vector<DeviceColumn> finest_key_cols, finest_partial_cols;
    TenzzaAggResultDesc finest_res;
    RunExtendedAggBatchWithRetry(state, finest_work, finest_key_specs, finest_batch, ndv_hint,
                                 true, finest_key_cols, finest_partial_cols, finest_res);
    const uint64_t finest_rows = finest_res.out_num_groups;

    if (finest_rows == 0ULL) {
        std::vector<DeviceTable> empty_globals;
        std::unordered_map<idx_t, size_t> empty_pos;
        std::vector<DeviceColumn> no_keys;
        for (size_t s = 0u; s < eff_sets.size(); ++s) {
            if (!eff_sets[s].empty()) continue;
            std::vector<DeviceColumn> aggs;
            aggs.reserve(A);
            for (size_t a = 0u; a < A; ++a) {
                aggs.push_back(MakeEmptyUngroupedAggCol(plan_items[a].orig_op, plan_items[a].return_type, state.device_id));
            }
            empty_globals.push_back(BuildGroupingSetOutputTable(state, node, eff_sets[s], empty_pos,
                                                                no_keys, aggs, 1ULL));
        }
        out_table = ConcatDeviceTablesOnGpu(state, empty_globals, node.output_types, node.output_bindings);
        return true;
    }

    CastKeysToExpectedOutputTypes(state, node, finest_groups, finest_key_cols);
    DeviceTable finest_tbl;
    finest_tbl.row_count = finest_rows;
    finest_tbl.device_id = state.device_id;
    const size_t k_finest = finest_key_cols.size();
    finest_tbl.columns.reserve(k_finest + finest_partial_cols.size());
    for (size_t k = 0u; k < k_finest; ++k) finest_tbl.columns.push_back(ShareColumn(finest_key_cols[k]));
    for (size_t p = 0u; p < finest_partial_cols.size(); ++p) {
        finest_tbl.columns.push_back(ShareColumn(finest_partial_cols[p]));
    }

    if (finest_rows <= 4096ULL && !synthetic_count && !finest_batch.has_ext && eff_sets.size() >= 2u) {
        std::vector<TinyHostRollupAggSpec> hspecs(A);
        for (size_t a = 0u; a < A; ++a) {
            hspecs[a].orig_op = plan_items[a].orig_op;
            hspecs[a].rollup_op0 = plan_items[a].rollup_op0;
            hspecs[a].partial_idx0 = plan_items[a].partial_idx0;
            hspecs[a].partial_idx1 = plan_items[a].partial_idx1;
            hspecs[a].has_second_partial = plan_items[a].has_second_partial;
            hspecs[a].decimal_post_scale = plan_items[a].decimal_post_scale;
            hspecs[a].return_type = plan_items[a].return_type;
        }
        std::vector<std::vector<int64_t>> gvals(eff_sets.size(), std::vector<int64_t>(F, 0LL));
        for (size_t s = 0u; s < eff_sets.size(); ++s) {
            for (size_t f = 0u; f < F; ++f) {
                gvals[s][f] = ComputeGroupingFunctionValue(eff_sets[s], node.grouping_functions[f]);
            }
        }
        if (TryFinishTinyRollupOnHost(state, finest_tbl, k_finest, G, finest_group_pos, eff_sets,
                                      hspecs, gvals, node.output_types, node.output_bindings,
                                      out_table)) {
            return true;
        }
    }

    ExtAggSpecBatch rollup_batch;
    if (synthetic_count) {
        rollup_batch.Push(TENZZA_AGG_OP_COUNT_STAR, 0u, 0u, nullptr, nullptr, false,
                          LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL);
    } else {
        for (size_t a = 0u; a < A; ++a) {
            const RollupAggPlanItem &it = plan_items[a];
            const uint64_t vcap = (it.rollup_dtype0 == TENZZA_DTYPE_VARCHAR)
                                      ? std::max<uint64_t>(16ULL, finest_partial_cols[it.partial_idx0].byte_count)
                                      : 0ULL;
            rollup_batch.Push(it.rollup_op0, static_cast<uint32_t>(k_finest + it.partial_idx0),
                              0u, nullptr, nullptr, false, it.rollup_type0, it.rollup_dtype0, vcap);
            if (it.has_second_partial) {
                rollup_batch.Push(TENZZA_AGG_OP_SUM_I128,
                                  static_cast<uint32_t>(k_finest + it.partial_idx1), 0u, nullptr,
                                  nullptr, false, LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL);
            }
        }
    }

    auto finalize_partials = [&](const std::vector<DeviceColumn> &partials) -> std::vector<DeviceColumn> {
        std::vector<DeviceColumn> out_a;
        out_a.reserve(A);
        for (size_t a = 0u; a < A; ++a) {
            const RollupAggPlanItem &it = plan_items[a];
            if (it.orig_op == TENZZA_AGG_OP_AVG) {
                out_a.push_back(FinalizeRollupAvgOnGpu(state, partials[it.partial_idx0],
                                                       partials[it.partial_idx1],
                                                       it.decimal_post_scale, it.return_type));
            } else {
                out_a.push_back(agg_sink_detail::CastAggColToReturnType(
                    state, ShareColumn(partials[it.partial_idx0]), it.return_type));
            }
        }
        return out_a;
    };
    std::vector<DeviceColumn> finest_final_aggs = finalize_partials(finest_partial_cols);

    std::vector<DeviceTable> per_set_tables;
    per_set_tables.reserve(eff_sets.size());
    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        const GroupingSet &gset = eff_sets[s];
        std::vector<idx_t> active_groups;
        std::unordered_map<idx_t, size_t> group_to_active_pos;
        BuildActiveGroupMap(gset, active_groups, group_to_active_pos);
        uint64_t sub_rows = 0ULL;
        std::vector<DeviceColumn> sub_keys, sub_aggs;
        if (gset == finest_set) {
            sub_rows = finest_rows;
            for (size_t k = 0u; k < active_groups.size(); ++k) {
                sub_keys.push_back(ShareColumn(finest_key_cols[finest_group_pos[active_groups[k]]]));
            }
            for (size_t a = 0u; a < A; ++a) sub_aggs.push_back(ShareColumn(finest_final_aggs[a]));
        } else {
            std::vector<TenzzaAggKeySpec> sub_key_specs;
            for (size_t k = 0u; k < active_groups.size(); ++k) {
                TenzzaAggKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(finest_group_pos[active_groups[k]]);
                sub_key_specs.push_back(ks);
            }
            std::vector<DeviceColumn> rolled_partials;
            TenzzaAggResultDesc sub_res;
            RunExtendedAggBatchWithRetry(state, finest_tbl, sub_key_specs, rollup_batch,
                                         std::min<uint64_t>(finest_rows, 65536ULL), true, sub_keys,
                                         rolled_partials, sub_res);
            sub_rows = sub_res.out_num_groups;
            if (sub_rows == 0ULL) continue;
            CastKeysToExpectedOutputTypes(state, node, active_groups, sub_keys);
            sub_aggs = finalize_partials(rolled_partials);
        }
        per_set_tables.push_back(BuildGroupingSetOutputTable(state, node, gset, group_to_active_pos,
                                                             sub_keys, sub_aggs, sub_rows));
    }
    out_table = ConcatDeviceTablesOnGpu(state, per_set_tables, node.output_types, node.output_bindings);
    return true;
}

void ExecuteSingleGroupingSetAgg(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                                 const std::vector<idx_t> &active_group_indices,
                                 AggExprEvalCache &expr_cache,
                                 std::vector<DeviceColumn> &out_key_cols_final,
                                 std::vector<DeviceColumn> &out_agg_cols_final,
                                 uint64_t &out_row_count) {
    out_key_cols_final.clear();
    out_agg_cols_final.clear();
    out_row_count = 0ULL;
    const size_t num_keys = active_group_indices.size(), num_aggs = node.expressions.size();
    const bool wide_keys = num_keys > TENZZA_AGG_MAX_KEYS;
    const bool shared_standard_a4 =
        !node.has_extended_aggs && !node.has_grouping_sets && !wide_keys && num_keys > 1u;

    auto emit_empty_input = [&]() {
        if (num_keys > 0u) {
            RecordExecutedAggVariant(state, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, false);
            return;
        }
        out_row_count = 1ULL;
        out_agg_cols_final.reserve(num_aggs);
        for (size_t a = 0u; a < num_aggs; ++a) {
            const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            const TenzzaAggOpKind op = (a < node.extended_agg_specs.size())
                                           ? node.extended_agg_specs[a].agg_op : TENZZA_AGG_OP_COUNT_STAR;
            out_agg_cols_final.push_back(MakeEmptyUngroupedAggCol(op, ba.return_type, state.device_id));
        }
        RecordExecutedAggVariant(state, TENZZA_AGG_VARIANT_A0_TREE_RLE, true);
        state.RecordKernelLaunch(1ULL);
    };

    if (input.row_count == 0ULL) { emit_empty_input(); return; }
    CompactInputIfErrorExpr(state, node, active_group_indices, input, expr_cache);
    if (input.row_count == 0ULL) { emit_empty_input(); return; }

    const bool synthetic_count = (num_aggs == 0u);
    DeviceTable work_table;
    std::vector<DeviceColumn> original_keys;
    std::vector<TenzzaAggKeySpec> key_specs;
    std::vector<PreparedExtAggItem> items;

    const bool eval_ok = EvalWithLazyBitmaskCompactRetry(state, input, expr_cache, [&]() {
        work_table = DeviceTable();
        work_table.row_count = input.row_count;
        work_table.device_id = state.device_id;
        ShareInputFilterBitmask(input, work_table);
        key_specs.clear();
        original_keys.clear();
        for (size_t k = 0u; k < num_keys; ++k) {
            const idx_t gi = active_group_indices[k];
            CheckNonBinaryCollationOrThrow(*node.groups[gi]);
            TenzzaAggKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
            work_table.columns.push_back(expr_cache.EvalExprCached(
                state, input, *node.groups[gi], ExprLoweringSite::GROUP_BY_KEY));
            key_specs.push_back(ks);
        }
        if (wide_keys) {
            original_keys.swap(work_table.columns);
            work_table.columns.push_back(AssignCompositeGroupIdsHash(state, original_keys));
            key_specs.resize(1u);
        }

        items.clear();
        items.reserve(synthetic_count ? 1u : num_aggs);
        if (synthetic_count) { items.push_back(PreparedExtAggItem()); return; }
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                throw InternalException("Non-aggregate expression inside AGGREGATE node");
            }
            const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            CheckNonBinaryCollationOrThrow(ba);
            if (ba.order_bys && !ba.order_bys->orders.empty() &&
                !IsOrderInsensitiveAggName(CanonicalFuncName(ba))) {
                throw NotImplementedException("Ordered aggregates are unsupported on GPU");
            }
            ExecExtendedAggSpec lspec;
            std::string cls_err;
            if (!ResolveExtendedAggSpecForNode(node, a, ba, lspec, &cls_err)) throw NotImplementedException(cls_err);

            PreparedExtAggItem item;
            item.agg_op = lspec.agg_op;
            item.is_extended_op = lspec.is_extended_op;
            item.return_type = item.kernel_out_type = ba.return_type;
            item.ext_spec = lspec.ext_spec;
            item.ext_spec.order_col_idx = std::numeric_limits<uint32_t>::max();
            item.ext_spec.order_col_is_non_binary_collation = 0u;
            item.ext_spec.quantile_q = lspec.quantile_q;
            item.ext_spec.quantile_desc = lspec.quantile_desc ? 1u : 0u;

            bool need_dec_f64 = false, need_ord_dec_f64 = false, need_date_to_ts = false,
                 cast_val_to_ret = false;
            const auto has_pos_dec = [&](const unique_ptr<Expression> &ce) {
                return ce && ce->return_type.id() == LogicalTypeId::DECIMAL &&
                       DecimalType::GetScale(ce->return_type) > 0u;
            };
            switch (item.agg_op) {
            case TENZZA_AGG_OP_COUNT_STAR: item.kernel_out_dtype = TENZZA_DTYPE_I64; break;
            case TENZZA_AGG_OP_COUNT: case TENZZA_AGG_OP_COUNT_DISTINCT: case TENZZA_AGG_OP_AVG_DISCRETE:
            case TENZZA_AGG_OP_AVG_DISTINCT_DISCRETE: case TENZZA_AGG_OP_AVG_TIMETZ:
                item.has_value_col = true; item.kernel_out_dtype = TENZZA_DTYPE_I64; break;
            case TENZZA_AGG_OP_SUM_I128: case TENZZA_AGG_OP_SUM_CHECKED_I128: case TENZZA_AGG_OP_AVG_INTERVAL:
                item.has_value_col = true; item.kernel_out_dtype = TENZZA_DTYPE_I128; break;
            case TENZZA_AGG_OP_SUM_F64: case TENZZA_AGG_OP_FSUM: case TENZZA_AGG_OP_FAVG:
            case TENZZA_AGG_OP_VAR_SAMP: case TENZZA_AGG_OP_VAR_POP:
            case TENZZA_AGG_OP_STDDEV_SAMP: case TENZZA_AGG_OP_STDDEV_POP:
                item.has_value_col = true; item.kernel_out_dtype = TENZZA_DTYPE_F64;
                need_dec_f64 = (!ba.children.empty() && has_pos_dec(ba.children[0])); break;
            case TENZZA_AGG_OP_AVG: case TENZZA_AGG_OP_AVG_CHECKED_I128: case TENZZA_AGG_OP_AVG_DISTINCT:
                item.has_value_col = true; item.kernel_out_dtype = TENZZA_DTYPE_F64;
                if (!ba.children.empty() && ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL) {
                    item.decimal_post_scale = DecimalType::GetScale(ba.children[0]->return_type);
                }
                break;
            case TENZZA_AGG_OP_SUM_DISTINCT:
                item.has_value_col = true;
                if (ba.return_type.id() == LogicalTypeId::DOUBLE || ba.return_type.id() == LogicalTypeId::FLOAT) {
                    item.kernel_out_dtype = TENZZA_DTYPE_F64;
                    need_dec_f64 = (!ba.children.empty() && has_pos_dec(ba.children[0]));
                } else item.kernel_out_dtype = TENZZA_DTYPE_I128;
                break;
            case TENZZA_AGG_OP_MIN: case TENZZA_AGG_OP_MAX: case TENZZA_AGG_OP_FIRST:
            case TENZZA_AGG_OP_ANY_VALUE: case TENZZA_AGG_OP_LAST: case TENZZA_AGG_OP_QUANTILE_DISC:
                item.has_value_col = true;
                if (!TryMapLogicalTypeToBridgeDType(ba.return_type, item.kernel_out_dtype)) {
                    throw NotImplementedException("Unsupported aggregate payload type: " + ba.return_type.ToString());
                }
                break;
            case TENZZA_AGG_OP_ARG_MIN: case TENZZA_AGG_OP_ARG_MAX:
            case TENZZA_AGG_OP_ARG_MIN_NULL: case TENZZA_AGG_OP_ARG_MAX_NULL:
                item.has_value_col = item.has_order_col = cast_val_to_ret = true;
                if (ba.children.size() != 2u || !TryMapLogicalTypeToBridgeDType(ba.return_type, item.kernel_out_dtype)) {
                    throw NotImplementedException("Unsupported ARG_MIN/ARG_MAX type");
                }
                break;
            case TENZZA_AGG_OP_BOOL_AND: case TENZZA_AGG_OP_BOOL_OR:
                item.has_value_col = true; item.kernel_out_dtype = TENZZA_DTYPE_BOOL; break;
            case TENZZA_AGG_OP_BIT_AND: case TENZZA_AGG_OP_BIT_OR: case TENZZA_AGG_OP_BIT_XOR:
                item.has_value_col = cast_val_to_ret = true;
                if (!TryMapLogicalTypeToBridgeDType(ba.return_type, item.kernel_out_dtype)) {
                    throw NotImplementedException("Unsupported BIT aggregate return type");
                }
                break;
            case TENZZA_AGG_OP_QUANTILE_CONT:
                item.has_value_col = true;
                if (!ba.children.empty() && IsTemporalTypeCastToTsForQuantileCont(ba.children[0]->return_type.id()) &&
                    ba.return_type.id() == LogicalTypeId::TIMESTAMP) {
                    need_date_to_ts = true; item.kernel_out_type = LogicalType::TIMESTAMP; item.kernel_out_dtype = TENZZA_DTYPE_I64;
                } else if (ba.return_type.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(ba.return_type) <= 18u) {
                    item.kernel_out_type = LogicalType::DOUBLE; item.kernel_out_dtype = TENZZA_DTYPE_F64;
                    item.decimal_cont_quantile_trunc = true;
                } else if (!TryMapLogicalTypeToBridgeDType(ba.return_type, item.kernel_out_dtype)) {
                    throw NotImplementedException("Unsupported QUANTILE_CONT return type");
                }
                break;
            case TENZZA_AGG_OP_CORR: case TENZZA_AGG_OP_COVAR_POP: case TENZZA_AGG_OP_COVAR_SAMP:
                item.has_value_col = item.has_order_col = true;
                if (ba.children.size() != 2u) throw NotImplementedException("CORR/COVAR requires 2 args");
                item.kernel_out_type = LogicalType::DOUBLE; item.kernel_out_dtype = TENZZA_DTYPE_F64;
                need_dec_f64 = (ba.children[0] && ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL);
                need_ord_dec_f64 = (ba.children[1] && ba.children[1]->return_type.id() == LogicalTypeId::DECIMAL);
                break;
            default: throw NotImplementedException("Unsupported aggregate op kind");
            }

            const bool is_biv = (item.agg_op == TENZZA_AGG_OP_CORR ||
                                 item.agg_op == TENZZA_AGG_OP_COVAR_POP ||
                                 item.agg_op == TENZZA_AGG_OP_COVAR_SAMP);
            if (item.has_value_col) {
                if (ba.children.empty() || !ba.children[0]) {
                    throw InternalException("Aggregate missing required value child");
                }
                const bool peel_v =
                    !need_dec_f64 && !need_date_to_ts && !cast_val_to_ret &&
                    !item.decimal_cont_quantile_trunc &&
                    (is_biv || item.agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                     item.agg_op == TENZZA_AGG_OP_VAR_POP ||
                     item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP ||
                     item.agg_op == TENZZA_AGG_OP_STDDEV_POP ||
                     item.agg_op == TENZZA_AGG_OP_QUANTILE_CONT ||
                     item.agg_op == TENZZA_AGG_OP_QUANTILE_DISC);
                const Expression &eff_val =
                    peel_v ? PeelLosslessFloatCast(*ba.children[0]) : *ba.children[0];
                DeviceColumn val_col;
                if (item.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT ||
                    !TryEvalCompositeDistinctArgOnGpu(state, input, eff_val, val_col)) {
                    val_col = expr_cache.EvalExprCached(state, input, eff_val, ExprLoweringSite::AGG_INPUT);
                }
                if (need_dec_f64 || (is_biv && val_col.logical_type.id() == LogicalTypeId::DECIMAL)) {
                    val_col = CastColumnOnGpu(state, val_col, LogicalType::DOUBLE);
                } else if (need_date_to_ts) {
                    val_col = CastColumnOnGpu(state, val_col, LogicalType::TIMESTAMP);
                } else if (cast_val_to_ret && val_col.dtype != item.kernel_out_dtype) {
                    val_col = CastColumnOnGpu(state, val_col, ba.return_type);
                }
                if (val_col.logical_type.id() == LogicalTypeId::INTERVAL) {
                    if (item.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                        val_col = MakeTemporalComparisonKey(state, val_col);
                    } else if (item.agg_op == TENZZA_AGG_OP_MIN || item.agg_op == TENZZA_AGG_OP_MAX) {
                        item.agg_op = (item.agg_op == TENZZA_AGG_OP_MIN) ? TENZZA_AGG_OP_ARG_MIN
                                                                         : TENZZA_AGG_OP_ARG_MAX;
                        item.ext_spec.order_col_idx = static_cast<uint32_t>(work_table.columns.size());
                        work_table.columns.push_back(MakeTemporalComparisonKey(state, val_col));
                    } else if (item.agg_op == TENZZA_AGG_OP_QUANTILE_DISC) {
                        BuildNormalizedIntervalRankColumnOnGpu(
                            state, val_col, item.interval_quantile_sorted_src, val_col);
                        item.has_interval_quantile_gather = true;
                        item.kernel_out_type = LogicalType::INTEGER;
                        item.kernel_out_dtype = TENZZA_DTYPE_I32;
                    }
                }
                if (item.kernel_out_dtype == TENZZA_DTYPE_VARCHAR && !val_col.IsStoreRef()) {
                    item.varchar_out_cap = std::max<uint64_t>(16ULL, val_col.byte_count);
                }
                item.value_col_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(val_col));
            }
            if (item.has_order_col) {
                if (ba.children.size() < 2u || !ba.children[1]) {
                    throw InternalException("Binary aggregate missing second child");
                }
                CheckNonBinaryCollationOrThrow(*ba.children[1]);
                const Expression &eff_ord =
                    (is_biv && !need_ord_dec_f64) ? PeelLosslessFloatCast(*ba.children[1]) : *ba.children[1];
                DeviceColumn ord_col =
                    expr_cache.EvalExprCached(state, input, eff_ord, ExprLoweringSite::AGG_INPUT);
                if (need_ord_dec_f64 || (is_biv && ord_col.logical_type.id() == LogicalTypeId::DECIMAL)) {
                    ord_col = CastColumnOnGpu(state, ord_col, LogicalType::DOUBLE);
                }
                item.ext_spec.order_col_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(ord_col));
            }
            if (ba.filter) {
                item.filter_bitmask = expr_cache.EvalFilterBitmaskCached(state, input, *ba.filter);
                item.has_filter_mask = true;
            }
            items.push_back(std::move(item));
        }
    });
    if (!eval_ok) { emit_empty_input(); return; }

    if (work_table.columns.empty()) {
        work_table.columns.push_back(MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
    }

    ExtAggSpecBatch full_batch;
    for (size_t i = 0u; i < items.size(); ++i) {
        full_batch.Push(items[i].agg_op, items[i].value_col_idx, items[i].has_filter_mask ? 1u : 0u,
                        items[i].has_filter_mask ? items[i].filter_bitmask.As<uint64_t>() : nullptr,
                        &items[i].ext_spec, items[i].is_extended_op, items[i].kernel_out_type,
                        items[i].kernel_out_dtype, items[i].varchar_out_cap);
    }

    const uint64_t ndv_hint = (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL)
                                  ? std::min<uint64_t>(input.row_count, node.estimated_cardinality)
                                  : 0ULL;
    std::vector<DeviceColumn> raw_key_cols, raw_agg_cols;
    DeviceBuffer representatives;
    uint64_t out_groups = 0ULL;

    if (full_batch.aggs.size() <= TENZZA_AGG_MAX_AGGS) {
        TenzzaAggResultDesc res_desc;
        RunExtendedAggBatchWithRetry(state, work_table, key_specs, full_batch, ndv_hint, !wide_keys,
                                     raw_key_cols, raw_agg_cols, res_desc,
                                     wide_keys ? &representatives : nullptr, shared_standard_a4);
        out_groups = res_desc.out_num_groups;
    } else {
        std::vector<TenzzaSortKeySpec> align_keys;
        const TenzzaSortPlanDesc align_plan =
            agg_sink_detail::BuildAscAlignSortPlan(key_specs.size(), align_keys);

        raw_agg_cols.reserve(full_batch.aggs.size());
        for (size_t off = 0u; off < full_batch.aggs.size(); off += TENZZA_AGG_MAX_AGGS) {
            const size_t end =
                std::min(off + static_cast<size_t>(TENZZA_AGG_MAX_AGGS), full_batch.aggs.size());
            bool batch_ext = false;
            for (size_t i = off; i < end; ++i) batch_ext = batch_ext || items[i].is_extended_op || items[i].agg_op >= TENZZA_AGG_OP_ARG_MIN;
            ExtAggSpecBatch sub_batch = full_batch.Slice(off, end, batch_ext);
            std::vector<DeviceColumn> sub_keys, sub_aggs;
            TenzzaAggResultDesc sub_res;
            RunExtendedAggBatchWithRetry(
                state, work_table, key_specs, sub_batch,
                (num_keys == 0u) ? 0ULL : ((off == 0u) ? ndv_hint : out_groups), true, sub_keys,
                sub_aggs, sub_res, (wide_keys && off == 0u) ? &representatives : nullptr,
                (num_keys > 0u) && shared_standard_a4);
            if (num_keys == 0u) {
                out_groups = sub_res.out_num_groups;
                for (size_t i = 0u; i < sub_aggs.size(); ++i) raw_agg_cols.push_back(std::move(sub_aggs[i]));
                continue;
            }
            if (off == 0u) out_groups = sub_res.out_num_groups;
            else if (sub_res.out_num_groups != out_groups) {
                throw InternalException("Multi-batch extended grouped agg group count mismatch");
            }
            if (out_groups == 0ULL) break;

            DeviceTable ktbl;
            ktbl.row_count = out_groups;
            ktbl.device_id = state.device_id;
            ktbl.columns = std::move(sub_keys);
            std::vector<TenzzaColumnView> kviews;
            const TenzzaTableDesc kdesc = ktbl.BuildTableDesc(kviews);
            DeviceBuffer d_perm(out_groups * sizeof(uint32_t), state.device_id);
            uint64_t sorted_n = 0ULL;
            DispatchSortMultiKey(kdesc, align_plan, d_perm.As<uint32_t>(), &sorted_n, state.device_id);
            state.RecordKernelLaunch(1ULL);
            if (sorted_n != out_groups) throw InternalException("Extended aggregate alignment lost group rows");
            if (off == 0u && wide_keys) {
                DeviceColumn ids;
                ids.dtype = TENZZA_DTYPE_U32;
                ids.logical_type = LogicalType::UINTEGER;
                ids.device_id = state.device_id;
                ids.row_count = out_groups;
                ids.data = std::move(representatives);
                representatives = std::move(
                    GatherColumn(ids, d_perm.As<int32_t>(), sorted_n, false, state.device_id).data);
            } else if (off == 0u) {
                raw_key_cols.reserve(num_keys);
                for (size_t k = 0u; k < num_keys; ++k) {
                    raw_key_cols.push_back(GatherColumn(ktbl.columns[k], d_perm.As<int32_t>(),
                                                        sorted_n, false, state.device_id));
                }
            }
            for (size_t i = 0u; i < sub_aggs.size(); ++i) {
                raw_agg_cols.push_back(
                    GatherColumn(sub_aggs[i], d_perm.As<int32_t>(), sorted_n, false, state.device_id));
            }
        }
    }

    out_row_count = out_groups;
    if (out_groups == 0ULL) return;
    out_key_cols_final.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        out_key_cols_final.push_back(
            wide_keys ? GatherColumn(original_keys[k], representatives.As<int32_t>(), out_groups,
                                     false, state.device_id)
                      : std::move(raw_key_cols[k]));
    }
    CastKeysToExpectedOutputTypes(state, node, active_group_indices, out_key_cols_final);
    if (!synthetic_count) {
        out_agg_cols_final.reserve(num_aggs);
        for (size_t a = 0u; a < num_aggs; ++a) {
            DeviceColumn col = std::move(raw_agg_cols[a]);
            if (items[a].decimal_post_scale > 0u) col = ScaleDecimalF64OnGpu(state, col, items[a].decimal_post_scale);
            if (items[a].has_interval_quantile_gather) {
                col = GatherIntervalFromRankOnGpu(state, items[a].interval_quantile_sorted_src, col);
            } else if (items[a].decimal_cont_quantile_trunc) {
                col = TruncF64ToNarrowDecimalOnGpu(state, col, items[a].return_type);
            } else {
                col = agg_sink_detail::CastAggColToReturnType(state, std::move(col), items[a].return_type);
            }
            out_agg_cols_final.push_back(std::move(col));
        }
    }
}

} // namespace
} // namespace tenzza
} // namespace duckdb

#include "executor/agg_ext_peel.hpp"

namespace duckdb {
namespace tenzza {

DeviceTable ConcatDeviceTablesOnGpu(ExecRuntimeState &state, std::vector<DeviceTable> &tables,
                                    const vector<LogicalType> &output_types,
                                    const vector<ColumnBinding> &output_bindings) {
    std::vector<DeviceTable> non_empty;
    non_empty.reserve(tables.size());
    for (size_t i = 0u; i < tables.size(); ++i) {
        if (tables[i].row_count > 0ULL) non_empty.push_back(std::move(tables[i]));
    }
    if (non_empty.empty()) {
        return ops_detail::MakeEmptyTableFromSchema(output_types, output_bindings, state.device_id);
    }
    if (non_empty.size() == 1u) {
        DeviceTable single = std::move(non_empty[0]);
        EnsureHostTableUploadedToGpu(state, single);
        EnsureCompactedOnGpu(single, state.device_id);
        for (size_t c = 0u; c < output_types.size() && c < single.columns.size(); ++c) {
            if (single.columns[c].logical_type != output_types[c]) {
                single.columns[c] = CastColumnOnGpu(state, single.columns[c], output_types[c]);
            }
        }
        single.bindings = output_bindings;
        return single;
    }
    while (non_empty.size() > 1u) {
        std::vector<DeviceTable> next_level;
        next_level.reserve((non_empty.size() + 1u) / 2u);
        for (size_t i = 0u; i < non_empty.size(); i += 2u) {
            if (i + 1u < non_empty.size()) {
                next_level.push_back(agg_ext_concat_detail::ConcatTwoTablesOnGpu(
                    state, non_empty[i], non_empty[i + 1u], output_types, output_bindings));
            } else {
                next_level.push_back(std::move(non_empty[i]));
            }
        }
        non_empty = std::move(next_level);
    }
    non_empty[0].bindings = output_bindings;
    return std::move(non_empty[0]);
}

bool TryExecuteExtendedOrGroupingSetsAggregate(ExecRuntimeState &state, const ExecNode &node,
                                               DeviceTable &out_table,
                                               DeviceTable *precomputed_input_or_null) {
    if (TryExecuteCustomDistinctAggregateNode(state, node, out_table, precomputed_input_or_null)) return true;
    if (!node.has_extended_aggs && !node.has_grouping_sets &&
        node.groups.size() <= TENZZA_AGG_MAX_KEYS &&
        (precomputed_input_or_null || !state.forced_variant.empty() ||
         !PreferSharedIntegerGroup(node))) {
        return false;
    }

    DeviceTable input;
    if (precomputed_input_or_null) input = std::move(*precomputed_input_or_null);
    else if (!TryEvalPeeledProjInput(state, node, input)) {
        input = ExecuteExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, input);

    const size_t G = node.groups.size();
    AggExprEvalCache expr_cache;
    if (!node.has_grouping_sets) {
        std::vector<idx_t> all_groups(G);
        for (idx_t g = 0; g < G; ++g) all_groups[g] = g;
        std::vector<DeviceColumn> out_keys, out_aggs;
        uint64_t out_rows = 0ULL;
        ExecuteSingleGroupingSetAgg(state, node, input, all_groups, expr_cache, out_keys, out_aggs,
                                    out_rows);
        if (out_rows == 0ULL) {
            out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                             state.device_id);
            return true;
        }
        out_table = DeviceTable();
        out_table.row_count = out_rows;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        out_table.columns.reserve(out_keys.size() + out_aggs.size());
        for (size_t k = 0u; k < out_keys.size(); ++k) out_table.columns.push_back(std::move(out_keys[k]));
        for (size_t a = 0u; a < out_aggs.size(); ++a) out_table.columns.push_back(std::move(out_aggs[a]));
        return true;
    }

    vector<GroupingSet> eff_sets = node.grouping_sets;
    if (eff_sets.empty()) {
        GroupingSet full_set;
        for (idx_t g = 0; g < G; ++g) full_set.insert(g);
        eff_sets.push_back(std::move(full_set));
    }
    if (TryExecuteFinestSetRollup(state, node, input, eff_sets, expr_cache, out_table)) return true;

    std::vector<DeviceTable> per_set_tables;
    per_set_tables.reserve(eff_sets.size());
    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        const GroupingSet &gset = eff_sets[s];
        std::vector<idx_t> active_groups;
        std::unordered_map<idx_t, size_t> group_to_active_pos;
        BuildActiveGroupMap(gset, active_groups, group_to_active_pos);
        std::vector<DeviceColumn> sub_keys, sub_aggs;
        uint64_t sub_rows = 0ULL;
        ExecuteSingleGroupingSetAgg(state, node, input, active_groups, expr_cache, sub_keys,
                                    sub_aggs, sub_rows);
        if (sub_rows == 0ULL) continue;
        per_set_tables.push_back(BuildGroupingSetOutputTable(state, node, gset, group_to_active_pos,
                                                             sub_keys, sub_aggs, sub_rows));
    }
    out_table = ConcatDeviceTablesOnGpu(state, per_set_tables, node.output_types, node.output_bindings);
    return true;
}

} // namespace tenzza
} // namespace duckdb
