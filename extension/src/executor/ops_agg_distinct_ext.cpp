// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for general DISTINCT aggregates (STDDEV/VAR/MEDIAN/QUANTILE/
// MODE/BIT_XOR/FSUM/FAVG, multi-argument COUNT(DISTINCT a, b, ...)), idempotent DISTINCT
// normalization, and order-insensitive ORDER BY normalization.
// Strict -std=c++11.

#include "executor/ops_agg_distinct_ext.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/ops_m4_general.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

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

bool IsOrderInsensitiveAggName(const std::string &l) {
    return l == "count" || l == "count_star" || l == "sum" || l == "sum_no_overflow" || l == "fsum" ||
           l == "kahan_sum" || l == "sumkahan" || l == "avg" || l == "favg" || l == "min" || l == "max" ||
           l == "var_samp" || l == "variance" || l == "var_pop" || l == "stddev_samp" || l == "stddev" ||
           l == "stddev_pop" || l == "corr" || l == "covar_pop" || l == "covar_samp" || l == "bool_and" ||
           l == "every" || l == "bool_or" || l == "bit_and" || l == "bit_or" || l == "bit_xor" ||
           l == "median" || l == "quantile_cont" || l == "quantile_disc" || l == "quantile" ||
           l == "approx_count_distinct" || l == "hll" || l == "product" || l == "entropy" ||
           l == "skewness" || l == "kurtosis" || l == "kurtosis_pop" || l == "mad" ||
           l == "regr_count" || l == "regr_avgx" || l == "regr_avgy" || l == "regr_sxx" ||
           l == "regr_syy" || l == "regr_sxy" || l == "regr_slope" || l == "regr_intercept" || l == "regr_r2";
}

bool IsIdempotentDistinctAggName(const std::string &l) {
    return l == "min" || l == "max" || l == "bit_and" || l == "bit_or" || l == "bool_and" ||
           l == "every" || l == "bool_or" || l == "any_value" || l == "arbitrary" ||
           l == "approx_count_distinct" || l == "hll";
}

bool IsCustomDistinctAggregate(const BoundAggregateExpression &ba) {
    if (!ba.IsDistinct() || IsHllExtAggregate(ba)) return false;
    const std::string l = CanonicalFuncName(ba);
    if (l == "count" && ba.children.size() >= 2u) return true;
    if ((l == "min" || l == "max") && ba.children.size() == 2u && ba.return_type.id() == LogicalTypeId::LIST) return true;
    if (l == "avg" && (ba.return_type.id() == LogicalTypeId::INTERVAL || ba.return_type.id() == LogicalTypeId::TIME_TZ)) return true;
    return l == "var_samp" || l == "variance" || l == "var_pop" || l == "stddev_samp" || l == "stddev" ||
           l == "stddev_pop" || l == "median" || l == "quantile_cont" || l == "quantile_disc" || l == "quantile" ||
           l == "mode" || l == "bit_xor" || l == "fsum" || l == "kahan_sum" || l == "sumkahan" || l == "favg" ||
           l == "corr" || l == "covar_pop" || l == "covar_samp" || l == "arg_min" || l == "argmin" ||
           l == "min_by" || l == "arg_max" || l == "argmax" || l == "max_by" || l == "arg_min_null" ||
           l == "arg_max_null" || l == "product" || l == "entropy" || l == "skewness" || l == "kurtosis" ||
           l == "kurtosis_pop" || l == "mad" || l == "regr_count" || l == "regr_avgx" || l == "regr_avgy" ||
           l == "regr_sxx" || l == "regr_syy" || l == "regr_sxy" || l == "regr_slope" ||
           l == "regr_intercept" || l == "regr_r2";
}

bool NeedsCustomDistinctAggExec(const ExecNode &node) {
    if ((node.has_grouping_sets || node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) &&
        NodeHasM4GeneralAggregates(node)) return true;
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

namespace {

DeviceColumn NormalizeEqualityKeyCol(ExecRuntimeState &state, const DeviceColumn &col, bool flat_ref = false) {
    if (col.IsNativeNested()) return EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
    if (col.logical_type.id() == LogicalTypeId::INTERVAL || col.logical_type.id() == LogicalTypeId::TIME_TZ)
        return MakeTemporalComparisonKey(state, col);
    if (flat_ref) { DeviceColumn out = ShareColumn(col); EnsureFlatIfRef(out, state.device_id); return out; }
    if (col.IsTransientDict() && !col.dict_is_canonical) return CanonicalizeTransientDictOnGpu(col, state.device_id);
    if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) return MaterializeStoreRefToFlatOnGpu(col, state.device_id);
    return ShareColumn(col);
}

bool RunRepRowDedupInternal(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                            uint64_t num_rows, DeviceBuffer &d_rep_ids_out,
                            uint64_t &num_unique_out, DeviceColumn *min_pos_out) {
    num_unique_out = 0ULL;
    if (num_rows == 0ULL) return true;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (key_cols.empty() || num_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        !api.HasGroupedAgg()) return false;

    std::vector<DeviceColumn> norm_cols; norm_cols.reserve(key_cols.size());
    for (size_t k = 0u; k < key_cols.size(); ++k) norm_cols.push_back(NormalizeEqualityKeyCol(state, key_cols[k]));
    std::vector<DeviceColumn> agg_cols;
    if (norm_cols.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) agg_cols.push_back(AssignCompositeGroupIdsHash(state, norm_cols));
    else agg_cols = std::move(norm_cols);

    const size_t K = agg_cols.size();
    std::vector<TenzzaColumnView> work_views; work_views.reserve(K + (min_pos_out ? 1u : 0u));
    for (size_t k = 0u; k < K; ++k) work_views.push_back(agg_cols[k].MakeViewAllowIndexed());
    DeviceColumn pos_col;
    if (min_pos_out) { pos_col = MakeArangeI32(state, num_rows); work_views.push_back(pos_col.MakeView()); }

    TenzzaTableDesc wd{}; wd.num_cols = static_cast<uint32_t>(work_views.size()); wd.row_count = num_rows; wd.cols = work_views.data();
    std::vector<TenzzaAggKeySpec> kspecs(K);
    for (size_t k = 0u; k < K; ++k) { kspecs[k] = TenzzaAggKeySpec{}; kspecs[k].col_idx = static_cast<uint32_t>(k); }
    TenzzaAggSpec aspec{};
    if (min_pos_out) { aspec.agg_op = TENZZA_AGG_OP_MIN; aspec.value_col_idx = static_cast<uint32_t>(K); }
    else aspec.agg_op = TENZZA_AGG_OP_COUNT_STAR;
    TenzzaAggPlanDesc plan{}; plan.variant_hint = TENZZA_AGG_VARIANT_AUTO; plan.num_keys = static_cast<uint32_t>(K);
    plan.num_aggs = 1u; plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = kspecs.data(); plan.aggs = &aspec;

    uint64_t cap = std::min<uint64_t>(num_rows, 262144ULL);
    if (cap < 64ULL) cap = std::min<uint64_t>(num_rows, 64ULL);
    for (int att = 0; att < 12; ++att) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceColumn agg_out = min_pos_out
            ? AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, cap, 0ULL, true, state.device_id)
            : AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL, true, state.device_id);
        TenzzaColumnView av = agg_out.MakeMutableView();
        d_rep_ids_out.Allocate(cap * sizeof(uint32_t), state.device_id);
        TenzzaAggResultDesc res{}; res.capacity_groups = cap; res.d_rep_row_ids_out = d_rep_ids_out.As<uint32_t>(); res.out_agg_cols = &av;
        const int32_t rc = api.agg_eval(&wd, &plan, &res, state.device_id);
        if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && cap < num_rows) {
            const uint64_t nxt = std::min<uint64_t>(num_rows, std::max<uint64_t>(cap * 4ULL, res.out_num_groups));
            if (nxt > cap) { cap = nxt; continue; }
            return false;
        }
        if (rc != TENZZA_AGG_OK) return false;
        state.RecordKernelLaunch(1ULL); num_unique_out = res.out_num_groups;
        if (min_pos_out) { agg_out.row_count = num_unique_out; agg_out.has_nulls = false; *min_pos_out = std::move(agg_out); }
        return num_unique_out > 0ULL;
    }
    return false;
}

idx_t PickSyntheticTableIndex(const DeviceTable &tbl) {
    idx_t m = 1000000ULL;
    for (size_t i = 0u; i < tbl.bindings.size(); ++i) if (tbl.bindings[i].table_index >= m) m = tbl.bindings[i].table_index + 1ULL;
    return m + 17ULL;
}

unique_ptr<BoundAggregateExpression> CloneAggregateNormalized(
    const BoundAggregateExpression &ba, bool strip_distinct, bool strip_order_by, bool strip_filter,
    vector<unique_ptr<Expression>> *override_children) {
    vector<unique_ptr<Expression>> ch;
    if (override_children) ch = std::move(*override_children);
    else { ch.reserve(ba.children.size()); for (size_t i = 0u; i < ba.children.size(); ++i) ch.push_back(ba.children[i] ? ba.children[i]->Copy() : nullptr); }
    unique_ptr<Expression> flt = (!strip_filter && ba.filter) ? ba.filter->Copy() : nullptr;
    unique_ptr<FunctionData> bi = ba.bind_info ? ba.bind_info->Copy() : nullptr;
    auto out = make_uniq<BoundAggregateExpression>(ba.function, std::move(ch), std::move(flt), std::move(bi),
        (strip_distinct || !ba.IsDistinct()) ? AggregateType::NON_DISTINCT : AggregateType::DISTINCT);
    out->return_type = ba.return_type;
    if (!strip_order_by && ba.order_bys && !ba.order_bys->orders.empty()) out->order_bys = ba.order_bys->Copy();
    return out;
}

ExecExtendedAggSpec BuildExecExtSpecFromAgg(const BoundAggregateExpression &ba) {
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(ba, cls, true))
        throw NotImplementedException("Custom DISTINCT aggregate classification failed: " + cls.fail_reason);
    ExecExtendedAggSpec sp;
    sp.agg_op = cls.agg_op; sp.is_extended_op = cls.is_extended_op; sp.is_distinct = cls.is_distinct;
    sp.is_first_any_value = cls.is_first_any_value; sp.has_filter = cls.has_filter; sp.has_order_arg = cls.has_order_arg;
    sp.is_quantile = cls.is_quantile; sp.order_col_is_non_binary_collation = cls.order_col_is_non_binary_collation;
    sp.order_col_idx = cls.ext_spec.order_col_idx; sp.quantile_q = cls.quantile_q; sp.quantile_desc = cls.quantile_desc;
    sp.ext_spec = cls.ext_spec; sp.is_m4_general_agg = cls.is_m4_general_agg; sp.string_agg_sep = cls.string_agg_sep;
    sp.string_agg_sep_is_null = cls.string_agg_sep_is_null; sp.preserve_null_elements = cls.preserve_null_elements;
    sp.multi_quantiles = cls.multi_quantiles; sp.multi_quantile_desc = cls.multi_quantile_desc;
    return sp;
}

DeviceColumn RunSingleCustomDistinctAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const DeviceColumn &dense_gid, uint64_t total_groups,
                                             bool is_ungrouped, const BoundAggregateExpression &ba) {
    const std::string l = CanonicalFuncName(ba);
    const bool is_multi_cnt = (l == "count" && ba.children.size() >= 2u);
    const bool is_two_arg = (l == "corr" || l == "covar_pop" || l == "covar_samp" || l == "arg_min" || l == "argmin" ||
                             l == "min_by" || l == "arg_max" || l == "argmax" || l == "max_by" || l == "arg_min_null" ||
                             l == "arg_max_null" || l == "regr_count" || l == "regr_avgx" || l == "regr_avgy" ||
                             l == "regr_sxx" || l == "regr_syy" || l == "regr_sxy" || l == "regr_slope" ||
                             l == "regr_intercept" || l == "regr_r2");
    const bool allow_null0 = (l == "arg_min_null" || l == "arg_max_null");
    const size_t nval = is_multi_cnt ? ba.children.size() : (is_two_arg ? 2u : 1u);
    if (ba.children.size() < nval) throw InternalException("Custom DISTINCT aggregate missing required child expression");
    for (size_t i = 0u; i < nval; ++i) {
        if (!ba.children[i]) throw InternalException("Null child expression in custom DISTINCT aggregate");
        if (ba.children[i]->return_type.id() == LogicalTypeId::SQLNULL && !(i == 0u && allow_null0))
            return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
    }

    const bool has_ord = (ba.order_bys && !ba.order_bys->orders.empty() && !IsOrderInsensitiveAggName(l));
    std::vector<DeviceColumn> cols; cols.reserve(1u + nval); cols.push_back(ShareColumn(dense_gid));
    for (size_t i = 0u; i < nval; ++i) {
        CheckNonBinaryCollationOrThrow(*ba.children[i]);
        cols.push_back(EvaluateExprOnGpu(state, input, *ba.children[i], ExprLoweringSite::AGG_INPUT));
    }
    std::vector<DeviceColumn> ord_cols; std::vector<uint32_t> ord_flags;
    if (has_ord) {
        ord_cols.reserve(ba.order_bys->orders.size()); ord_flags.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            CheckNonBinaryCollationOrThrow(*ob.expression);
            ord_cols.push_back(EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::AGG_INPUT));
            ord_flags.push_back(EncodeOrderFlags(ob.type, ob.null_order));
        }
    }

    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> all_ptrs; all_ptrs.reserve(cols.size() + ord_cols.size());
    for (size_t c = 0u; c < cols.size(); ++c) all_ptrs.push_back(&cols[c]);
    for (size_t o = 0u; o < ord_cols.size(); ++o) all_ptrs.push_back(&ord_cols[o]);

    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), all_ptrs, cur_rows);
    for (size_t i = 0u; i < nval; ++i) {
        if (i == 0u && allow_null0) continue;
        CompactByNotNull(state, cols[1u + i], all_ptrs, cur_rows);
    }
    if (cur_rows == 0ULL) return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);

    if (has_ord && cur_rows > 1ULL) {
        std::vector<DeviceColumn> prep; prep.reserve(ord_cols.size());
        for (size_t o = 0u; o < ord_cols.size(); ++o) prep.push_back(NormalizeEqualityKeyCol(state, ord_cols[o], true));
        std::vector<DeviceColumn> scols; std::vector<uint32_t> sflags;
        if (prep.size() > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
            scols.push_back(RankCompositeKeys(state, prep, ord_flags));
            sflags.push_back(EncodeSortFlags(false, false));
        } else { scols = std::move(prep); sflags = ord_flags; }
        DeviceBuffer d_perm(cur_rows * sizeof(uint32_t), state.device_id); uint64_t sn = 0ULL;
        SortKeysToPerm(state, scols, sflags, cur_rows, d_perm.As<uint32_t>(), sn);
        ord_cols.clear();
        for (size_t c = 0u; c < cols.size(); ++c) cols[c] = GatherColumn(cols[c], d_perm.As<int32_t>(), sn, false, state.device_id);
        cur_rows = sn;
    } else ord_cols.clear();

    std::vector<DeviceColumn> dkeys; dkeys.reserve((is_ungrouped ? 0u : 1u) + nval);
    if (!is_ungrouped) dkeys.push_back(ShareColumn(cols[0]));
    for (size_t i = 0u; i < nval; ++i) dkeys.push_back(ShareColumn(cols[1u + i]));
    DeviceBuffer d_rep; DeviceColumn dedup_ord_pos; uint64_t dedup_rows = 0ULL;
    if (!RunRepRowDedupInternal(state, dkeys, cur_rows, d_rep, dedup_rows, has_ord ? &dedup_ord_pos : nullptr))
        throw NotImplementedException("GPU deduplication failed for custom DISTINCT aggregate");
    const int32_t *rep_ids = has_ord ? dedup_ord_pos.data.As<int32_t>() : d_rep.As<int32_t>();

    if (is_multi_cnt) {
        if (is_ungrouped) return MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(dedup_rows)), ba.return_type, 1ULL, state.device_id);
        DeviceColumn dgid = GatherColumn(cols[0], d_rep.As<int32_t>(), dedup_rows, false, state.device_id);
        return BatchedDenseGidAgg().Add(TENZZA_AGG_OP_COUNT_STAR, nullptr, ba.return_type, TENZZA_DTYPE_I64, true)
            .RunOne(state, dgid, total_groups, false);
    }

    const idx_t stbl = PickSyntheticTableIndex(input);
    DeviceTable dedup_tbl; dedup_tbl.row_count = dedup_rows; dedup_tbl.device_id = state.device_id;
    ExecNode sub; sub.kind = ExecNodeKind::AGGREGATE; sub.group_index = stbl + 1ULL; sub.aggregate_index = stbl + 2ULL;
    DeviceColumn dgid_hll;
    if (!is_ungrouped) {
        DeviceColumn dg = GatherColumn(cols[0], rep_ids, dedup_rows, false, state.device_id); dg.has_nulls = false;
        dgid_hll = ShareColumn(dg);
        dedup_tbl.columns.push_back(std::move(dg)); dedup_tbl.bindings.push_back(ColumnBinding(stbl, 0));
        sub.groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(stbl, 0)));
        sub.output_types.push_back(LogicalType::BIGINT); sub.output_bindings.push_back(ColumnBinding(sub.group_index, 0));
    } else dgid_hll = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, dedup_rows, state.device_id);

    vector<unique_ptr<Expression>> nch; nch.reserve(ba.children.size());
    for (size_t i = 0u; i < nval; ++i) {
        DeviceColumn dv = GatherColumn(cols[1u + i], rep_ids, dedup_rows, false, state.device_id);
        if (!(i == 0u && allow_null0)) dv.has_nulls = false;
        const idx_t slot = static_cast<idx_t>(dedup_tbl.columns.size());
        dedup_tbl.columns.push_back(std::move(dv)); dedup_tbl.bindings.push_back(ColumnBinding(stbl, slot));
        nch.push_back(make_uniq<BoundColumnRefExpression>(ba.children[i]->return_type, ColumnBinding(stbl, slot)));
    }
    for (size_t i = nval; i < ba.children.size(); ++i) nch.push_back(ba.children[i] ? ba.children[i]->Copy() : nullptr);
    auto clean_ba = CloneAggregateNormalized(ba, true, true, true, &nch);
    if (has_ord) {
        const idx_t os = static_cast<idx_t>(dedup_tbl.columns.size());
        dedup_tbl.columns.push_back(std::move(dedup_ord_pos)); dedup_tbl.bindings.push_back(ColumnBinding(stbl, os));
        auto om = make_uniq<BoundOrderModifier>();
        om->orders.push_back(BoundOrderByNode(OrderType::ASCENDING, OrderByNullType::NULLS_LAST,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(stbl, os))));
        clean_ba->order_bys = std::move(om);
    }
    if (IsHllExtAggregate(*clean_ba))
        return RunSingleHllExtAggOnGpu(state, dedup_tbl, dgid_hll, total_groups, is_ungrouped, *clean_ba);

    ExecExtendedAggSpec sp = BuildExecExtSpecFromAgg(*clean_ba); sp.is_extended_op = true;
    sub.has_extended_aggs = true; sub.extended_agg_specs.push_back(sp); sub.expressions.push_back(std::move(clean_ba));
    sub.output_types.push_back(ba.return_type); sub.output_bindings.push_back(ColumnBinding(sub.aggregate_index, 0));
    DeviceTable sub_out;
    if (NodeHasM4GeneralAggregates(sub)) sub_out = ExecuteM4GeneralAggregateNode(state, sub, &dedup_tbl);
    else if (!TryExecuteExtendedOrGroupingSetsAggregate(state, sub, sub_out, &dedup_tbl))
        throw NotImplementedException("GPU execution failed for deduplicated DISTINCT agg");
    EnsureHostTableUploadedToGpu(state, sub_out);
    if (is_ungrouped) {
        if (sub_out.row_count != 1ULL || sub_out.columns.empty()) return MakeEmptyAggDefaultColumnOnGpu(state, ba, 1ULL);
        DeviceColumn oc = std::move(sub_out.columns[0]);
        return (oc.logical_type != ba.return_type) ? CastColumnOnGpu(state, oc, ba.return_type) : std::move(oc);
    }
    if (sub_out.columns.size() < 2u) throw InternalException("Grouped deduplicated DISTINCT aggregate returned invalid schema");
    return AlignColumnByDenseGroupIdOnGpu(state, sub_out.columns[0], sub_out.columns[1], total_groups, ba.return_type, IsZeroOnEmptyAggregate(ba));
}

void ExecuteCustomDistinctGroupingSet(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input,
                                      const std::vector<idx_t> &active_groups, std::vector<DeviceColumn> &out_keys,
                                      std::vector<DeviceColumn> &out_aggs, uint64_t &out_rows) {
    out_keys.clear(); out_aggs.clear(); out_rows = 0ULL;
    const size_t K = active_groups.size(), A = node.expressions.size();
    const bool is_ungrouped = (K == 0u);
    if (input.row_count == 0ULL) {
        if (!is_ungrouped) return;
        out_rows = 1ULL; out_aggs.reserve(A);
        for (size_t a = 0u; a < A; ++a)
            out_aggs.push_back(MakeEmptyAggDefaultColumnOnGpu(state, node.expressions[a]->Cast<BoundAggregateExpression>(), 1ULL));
        return;
    }
    std::vector<DeviceColumn> key_cols; key_cols.reserve(K);
    for (size_t k = 0u; k < K; ++k) {
        CheckNonBinaryCollationOrThrow(*node.groups[active_groups[k]]);
        key_cols.push_back(EvaluateExprOnGpu(state, input, *node.groups[active_groups[k]], ExprLoweringSite::GROUP_BY_KEY));
    }
    DeviceColumn dense_gid; uint64_t total_groups = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, key_cols, input.row_count, dense_gid, out_keys, total_groups))
        throw NotImplementedException("Failed to assign dense GPU group IDs for DISTINCT agg");
    out_rows = total_groups; out_aggs.resize(A);

    std::vector<size_t> non_custom, custom, hll_ext;
    for (size_t a = 0u; a < A; ++a) {
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (IsCustomDistinctAggregate(ba)) custom.push_back(a);
        else if (IsHllExtAggregate(ba)) hll_ext.push_back(a);
        else non_custom.push_back(a);
    }

    if (!non_custom.empty()) {
        const idx_t stbl = PickSyntheticTableIndex(input);
        DeviceTable base_in = ShareTable(input);
        ExecNode base; base.kind = ExecNodeKind::AGGREGATE; base.group_index = node.group_index;
        base.aggregate_index = node.aggregate_index; base.has_estimated_cardinality = true; base.estimated_cardinality = total_groups;
        if (!is_ungrouped) {
            base_in.columns.push_back(ShareColumn(dense_gid)); base_in.bindings.push_back(ColumnBinding(stbl, 0));
            base.groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(stbl, 0)));
            base.output_types.push_back(LogicalType::BIGINT); base.output_bindings.push_back(ColumnBinding(node.group_index, 0));
        }
        bool any_flt = false;
        for (size_t i = 0u; i < non_custom.size(); ++i) {
            const BoundAggregateExpression &ba = node.expressions[non_custom[i]]->Cast<BoundAggregateExpression>();
            const std::string l = CanonicalFuncName(ba);
            const bool is_topk = ((l == "min" || l == "max") && ba.children.size() == 2u);
            auto norm_ba = CloneAggregateNormalized(ba, ba.IsDistinct() && IsIdempotentDistinctAggName(l) && !is_topk,
                ba.order_bys && !ba.order_bys->orders.empty() && IsOrderInsensitiveAggName(l), false, nullptr);
            ExecExtendedAggSpec sp = BuildExecExtSpecFromAgg(*norm_ba);
            any_flt = any_flt || sp.has_filter;
            base.extended_agg_specs.push_back(sp); base.expressions.push_back(std::move(norm_ba));
            base.output_types.push_back(ba.return_type); base.output_bindings.push_back(ColumnBinding(node.aggregate_index, static_cast<idx_t>(i)));
        }
        base.has_extended_aggs = true; base.has_agg_filters = any_flt;
        DeviceTable base_out;
        if (NodeHasM4GeneralAggregates(base)) base_out = ExecuteM4GeneralAggregateNode(state, base, &base_in);
        else if (!TryExecuteExtendedOrGroupingSetsAggregate(state, base, base_out, &base_in))
            throw NotImplementedException("GPU execution failed for sibling non-custom aggregates");
        EnsureHostTableUploadedToGpu(state, base_out);
        for (size_t i = 0u; i < non_custom.size(); ++i) {
            const size_t a = non_custom[i];
            const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            out_aggs[a] = is_ungrouped ? std::move(base_out.columns[i])
                : AlignColumnByDenseGroupIdOnGpu(state, base_out.columns[0], base_out.columns[1u + i], total_groups, ba.return_type, IsZeroOnEmptyAggregate(ba));
        }
    }
    for (size_t i = 0u; i < custom.size(); ++i)
        out_aggs[custom[i]] = RunSingleCustomDistinctAggOnGpu(state, input, dense_gid, total_groups, is_ungrouped,
                                                              node.expressions[custom[i]]->Cast<BoundAggregateExpression>());
    for (size_t i = 0u; i < hll_ext.size(); ++i)
        out_aggs[hll_ext[i]] = RunSingleHllExtAggOnGpu(state, input, dense_gid, total_groups, is_ungrouped,
                                                       node.expressions[hll_ext[i]]->Cast<BoundAggregateExpression>());
}

} // namespace

bool RunRepRowDedupOnGpu(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                         uint64_t num_rows, DeviceBuffer &d_rep_ids_out, uint64_t &num_unique_out) {
    return RunRepRowDedupInternal(state, key_cols, num_rows, d_rep_ids_out, num_unique_out, nullptr);
}

bool AssignDenseGroupIdsOnGpu(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                              uint64_t num_rows, DeviceColumn &dense_gid_out,
                              std::vector<DeviceColumn> &unique_keys_out, uint64_t &num_groups_out) {
    unique_keys_out.clear(); num_groups_out = 0ULL;
    if (num_rows == 0ULL) {
        dense_gid_out = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id);
        unique_keys_out.reserve(key_cols.size());
        for (size_t k = 0u; k < key_cols.size(); ++k) unique_keys_out.push_back(MakeEmptyColumn(key_cols[k].logical_type, state.device_id));
        return true;
    }
    if (key_cols.empty()) {
        num_groups_out = 1ULL; dense_gid_out = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, num_rows, state.device_id);
        return true;
    }
    if (num_rows == 1ULL) {
        num_groups_out = 1ULL; dense_gid_out = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, 1ULL, state.device_id);
        for (size_t k = 0u; k < key_cols.size(); ++k) unique_keys_out.push_back(ShareColumn(key_cols[k]));
        return true;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasGroupedAgg() || !api.HasHashJoin() || !papi.HasCorePrimitives() ||
        num_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    std::vector<DeviceColumn> norm; norm.reserve(key_cols.size());
    for (size_t k = 0u; k < key_cols.size(); ++k) norm.push_back(NormalizeEqualityKeyCol(state, key_cols[k]));
    std::vector<DeviceColumn> agg_cols;
    if (norm.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) agg_cols.push_back(AssignCompositeGroupIdsHash(state, norm));
    else agg_cols = std::move(norm);

    DeviceBuffer d_rep; uint64_t num_groups = 0ULL;
    if (!RunRepRowDedupOnGpu(state, agg_cols, num_rows, d_rep, num_groups)) return false;
    unique_keys_out.reserve(key_cols.size());
    for (size_t k = 0u; k < key_cols.size(); ++k)
        unique_keys_out.push_back(GatherColumn(key_cols[k], d_rep.As<int32_t>(), num_groups, false, state.device_id));
    num_groups_out = num_groups;
    if (num_groups == 1ULL) {
        dense_gid_out = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, num_rows, state.device_id);
        return true;
    }
    return HashJoinScatterGroupIds(state, agg_cols, d_rep, num_rows, num_groups, dense_gid_out);
}

DeviceColumn AlignColumnByDenseGroupIdOnGpu(ExecRuntimeState &state, const DeviceColumn &sub_gid_col,
                                            const DeviceColumn &sub_val_col, uint64_t total_groups,
                                            const LogicalType &target_type, bool fill_zero_if_missing) {
    if (total_groups == 0ULL) return MakeEmptyColumn(target_type, state.device_id);
    const uint64_t m_sub = sub_gid_col.row_count;
    if (m_sub == 0ULL) {
        return fill_zero_if_missing ? MakeZeroFillColumn(target_type, total_groups, state.device_id)
                                    : MakeAllNullColumnOnGpu(target_type, total_groups, state.device_id);
    }
    if (total_groups > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        m_sub > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw OutOfRangeException("AlignColumnByDenseGroupIdOnGpu exceeds 32-bit group limit");

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceColumn gid_u32 = CastColumnOnGpu(state, sub_gid_col, LogicalType::UINTEGER);
    EnsureFlatOnGpu(gid_u32, state.device_id);
    DeviceColumn ones = MakeConstantColumnOnGpu(Value::INTEGER(1), LogicalType::INTEGER, m_sub, state.device_id);
    DeviceColumn ar1 = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, m_sub, 0ULL, false, state.device_id);
    TenzzaColumnView ov = ones.MakeView(), a1v = ar1.MakeMutableView();
    CheckPrimStatus(papi.prefix_sum(&ov, nullptr, 0u, &a1v, state.device_id), "AlignColumnByDenseGroupIdOnGpu:prefix_sum");
    DeviceColumn slot_map = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, total_groups, 0ULL, false, state.device_id);
    CheckPrimStatus(papi.device_memset(slot_map.data.Data(), 0, total_groups * sizeof(int64_t), state.device_id),
                    "AlignColumnByDenseGroupIdOnGpu:zero_slot_map");
    TenzzaColumnView wv = ar1.MakeView(), sv = slot_map.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(gid_u32.data.As<uint32_t>(), &wv, m_sub, static_cast<uint32_t>(total_groups), &sv, state.device_id),
                    "AlignColumnByDenseGroupIdOnGpu:scatter");
    state.RecordKernelLaunch(2ULL);

    GpuProg p; const uint8_t r0 = p.In(slot_map), sub = p.Bin(TENZZA_EOP_SUBTRACT, r0, p.I64(1LL), TENZZA_DTYPE_I64);
    DeviceColumn gather_idx = p.Run(state, p.Cast(sub, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER);
    EnsureFlatOnGpu(gather_idx, state.device_id);

    DeviceColumn val_work = ShareColumn(sub_val_col); EnsureFlatNonNested(val_work, state.device_id);
    DeviceColumn aligned = GatherColumn(val_work, gather_idx.data.As<int32_t>(), total_groups, true, state.device_id);
    if (aligned.logical_type != target_type) aligned = CastColumnOnGpu(state, aligned, target_type);
    if (fill_zero_if_missing && aligned.has_nulls &&
        (aligned.dtype == TENZZA_DTYPE_I64 || aligned.dtype == TENZZA_DTYPE_F64 || aligned.dtype == TENZZA_DTYPE_U32)) {
        const uint8_t zdt = static_cast<uint8_t>(aligned.dtype);
        aligned = EvalConstOrCastOp(state, aligned, TENZZA_EOP_COALESCE, zdt, 0LL, zdt, target_type);
    }
    return aligned;
}

bool TryExecuteCustomDistinctAggregateNode(ExecRuntimeState &state, const ExecNode &node,
                                           DeviceTable &out_table, DeviceTable *precomputed_input_or_null) {
    if (!NeedsCustomDistinctAggExec(node)) return false;
    CheckQueryCancelled(state.exec_ctx.client);
    if (TryExecuteFastNativeHllExtNode(state, node, out_table, precomputed_input_or_null)) return true;

    bool needs_full = ((node.has_grouping_sets || node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) &&
                       NodeHasM4GeneralAggregates(node));
    for (size_t a = 0u; !needs_full && a < node.expressions.size(); ++a) {
        if (node.expressions[a] && node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            if (IsCustomDistinctAggregate(ba) || IsHllExtAggregate(ba)) needs_full = true;
        }
    }

    if (!needs_full) {
        ExecNode rw;
        rw.kind = node.kind; rw.original_type = node.original_type; rw.table_index = node.table_index;
        rw.group_index = node.group_index; rw.aggregate_index = node.aggregate_index; rw.groupings_index = node.groupings_index;
        rw.output_bindings = node.output_bindings; rw.output_types = node.output_types; rw.children = node.children;
        rw.grouping_sets = node.grouping_sets; rw.grouping_functions = node.grouping_functions;
        rw.has_grouping_sets = node.has_grouping_sets; rw.has_agg_filters = node.has_agg_filters;
        rw.has_estimated_cardinality = node.has_estimated_cardinality; rw.estimated_cardinality = node.estimated_cardinality;
        for (size_t g = 0u; g < node.groups.size(); ++g) rw.groups.push_back(node.groups[g]->Copy());
        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            const std::string l = CanonicalFuncName(ba);
            const bool is_topk = ((l == "min" || l == "max") && ba.children.size() == 2u);
            auto nb = CloneAggregateNormalized(ba, ba.IsDistinct() && IsIdempotentDistinctAggName(l) && !is_topk,
                ba.order_bys && !ba.order_bys->orders.empty() && IsOrderInsensitiveAggName(l), false, nullptr);
            rw.extended_agg_specs.push_back(BuildExecExtSpecFromAgg(*nb));
            rw.expressions.push_back(std::move(nb));
        }
        rw.has_extended_aggs = true;
        if (NodeHasM4GeneralAggregates(rw)) { out_table = ExecuteM4GeneralAggregateNode(state, rw, precomputed_input_or_null); return true; }
        if (!TryExecuteExtendedOrGroupingSetsAggregate(state, rw, out_table, precomputed_input_or_null))
            throw NotImplementedException("Normalized DISTINCT/ORDER BY aggregate failed on GPU");
        return true;
    }

    DeviceTable input = precomputed_input_or_null ? std::move(*precomputed_input_or_null) : ExecuteExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input); EnsureCompactedOnGpu(input, state.device_id);
    const size_t G = node.groups.size(), A = node.expressions.size(), F = node.grouping_functions.size();

    if (!node.has_grouping_sets && G > 0u) {
        auto run_part = [&](DeviceTable &part_in) -> DeviceTable {
            DeviceTable pout;
            if (!TryExecuteCustomDistinctAggregateNode(state, node, pout, &part_in))
                throw NotImplementedException("Partitioned custom DISTINCT aggregate slice failed");
            return pout;
        };
        if (ops_detail::TryExecutePartitionedDistinctAggOnInput(state, node, input, nullptr, run_part, out_table)) return true;
    }

    if (!node.has_grouping_sets) {
        std::vector<idx_t> all_g(G); for (idx_t g = 0; g < G; ++g) all_g[g] = g;
        std::vector<DeviceColumn> ok, oa; uint64_t out_rows = 0ULL;
        ExecuteCustomDistinctGroupingSet(state, node, input, all_g, ok, oa, out_rows);
        if (out_rows == 0ULL) { out_table = MakeEmptySchemaTable(node.output_types, node.output_bindings, state.device_id); return true; }
        out_table = DeviceTable(); out_table.row_count = out_rows; out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings; out_table.columns.reserve(G + A);
        for (size_t k = 0u; k < ok.size(); ++k) out_table.columns.push_back(std::move(ok[k]));
        for (size_t a = 0u; a < oa.size(); ++a) out_table.columns.push_back(std::move(oa[a]));
        return true;
    }

    vector<GroupingSet> eff_sets = node.grouping_sets;
    if (eff_sets.empty()) { GroupingSet full; for (idx_t g = 0; g < G; ++g) full.insert(g); eff_sets.push_back(std::move(full)); }
    std::vector<DeviceTable> per_set; per_set.reserve(eff_sets.size());
    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        const GroupingSet &gset = eff_sets[s];
        std::vector<idx_t> act; std::unordered_map<idx_t, size_t> pos;
        for (auto it = gset.begin(); it != gset.end(); ++it) { pos[*it] = act.size(); act.push_back(*it); }
        std::vector<DeviceColumn> sk, sa; uint64_t sr = 0ULL;
        ExecuteCustomDistinctGroupingSet(state, node, input, act, sk, sa, sr);
        if (sr == 0ULL) continue;
        DeviceTable gt; gt.row_count = sr; gt.device_id = state.device_id; gt.bindings = node.output_bindings; gt.columns.reserve(G + A + F);
        for (idx_t g = 0; g < G; ++g) {
            const LogicalType &gtype = (g < node.output_types.size()) ? node.output_types[g] : node.groups[g]->return_type;
            auto pit = pos.find(g);
            gt.columns.push_back((pit != pos.end()) ? std::move(sk[pit->second]) : MakeAllNullColumnOnGpu(gtype, sr, state.device_id));
        }
        for (size_t a = 0u; a < A; ++a) gt.columns.push_back(std::move(sa[a]));
        for (size_t f = 0u; f < F; ++f) {
            const LogicalType &ft = (G + A + f < node.output_types.size()) ? node.output_types[G + A + f] : LogicalType::BIGINT;
            gt.columns.push_back(MakeConstantColumnOnGpu(Value::BIGINT(ComputeGroupingFunctionValue(gset, node.grouping_functions[f])), ft, sr, state.device_id));
        }
        per_set.push_back(std::move(gt));
    }
    out_table = ConcatDeviceTablesOnGpu(state, per_set, node.output_types, node.output_bindings);
    return true;
}

} // namespace tenzza
} // namespace duckdb
