// SPDX-License-Identifier: Apache-2.0
// Native GPU executors for POSITIONAL JOIN, LIMIT PERCENT, ASOF JOIN residual predicate,
// top-k MIN(x, k) / MAX(x, k) / ARG_MIN(v, o, k) / ARG_MAX(v, o, k), ordered ARG_MIN/MAX,
// descending / NULL-entry multi-point QUANTILE_*, and MODE(INTERVAL).
// Strict -std=c++11.

#include "executor/ops_relational_ext.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/agg_temporal_quantile.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_agg_stats_regr.hpp"
#include "executor/ops_m4_general.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace gpu_micro;

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

inline bool IsArgMinMaxRel(const std::string &l) {
    return l == "arg_min" || l == "argmin" || l == "min_by" || l == "arg_max" || l == "argmax" ||
           l == "max_by" || l == "arg_min_null" || l == "arg_max_null";
}
inline bool IsRegrRel(const std::string &l) {
    return l == "regr_count" || l == "regr_avgx" || l == "regr_avgy" || l == "regr_sxx" ||
           l == "regr_syy" || l == "regr_sxy" || l == "regr_slope" || l == "regr_intercept" || l == "regr_r2";
}

DeviceColumn PrepareSortColRel(ExecRuntimeState &state, const DeviceColumn &raw) {
    if (raw.IsNativeNested()) return EncodeNativeNestedSortKeyOnGpu(raw, state.device_id);
    if (raw.logical_type.id() == LogicalTypeId::INTERVAL || raw.logical_type.id() == LogicalTypeId::TIME_TZ)
        return MakeTemporalComparisonKey(state, raw);
    DeviceColumn out = ShareColumn(raw); EnsureFlatIfRef(out, state.device_id);
    return out;
}

void EvalExtraOrderBys(ExecRuntimeState &state, const DeviceTable &input, const BoundOrderModifier *obm,
                       std::vector<DeviceColumn> &ords, std::vector<uint32_t> &flags) {
    if (!obm) return;
    ords.reserve(obm->orders.size()); flags.reserve(obm->orders.size());
    for (size_t o = 0u; o < obm->orders.size(); ++o) {
        const BoundOrderByNode &ob = obm->orders[o];
        CheckNonBinaryCollationOrThrow(*ob.expression);
        ords.push_back(EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::AGG_INPUT));
        flags.push_back(EncodeOrderFlags(ob.type, ob.null_order));
    }
}

void SortRelColsToPerm(ExecRuntimeState &state, std::vector<DeviceColumn> &scols, std::vector<uint32_t> &sflags,
                       uint64_t n, DeviceBuffer &d_perm, uint64_t &sorted_n) {
    if (scols.size() > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
        DeviceColumn ranked = RankCompositeKeys(state, scols, sflags);
        scols.clear(); sflags.clear();
        scols.push_back(std::move(ranked)); sflags.push_back(EncodeSortFlags(false, false));
    }
    d_perm.Allocate(n * sizeof(uint32_t), state.device_id);
    SortKeysToPerm(state, scols, sflags, n, d_perm.As<uint32_t>(), sorted_n);
}

// ============================================================================
// 4d. Top-K LIST Aggregates: MIN(x, k) / MAX(x, k) / ARG_MIN(v, o, k) / ARG_MAX(v, o, k)
// ============================================================================

DeviceColumn RunTopKListAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                 const DeviceColumn &dense_gid, uint64_t total_groups,
                                 bool is_ungrouped, const BoundAggregateExpression &ba, const std::string &lname) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasAggStringList()) throw NotImplementedException("tenzza_agg_string_list_eval unavailable for top-k LIST agg");
    const bool is_minmax = (lname == "min" || lname == "max");
    const bool is_max = (lname == "max" || lname == "arg_max" || lname == "argmax" || lname == "max_by" || lname == "arg_max_null");
    const bool allow_null_val = (lname == "arg_min_null" || lname == "arg_max_null");
    const size_t k_idx = is_minmax ? 1u : 2u;
    if (ba.children.size() <= k_idx || !ba.children[0] || !ba.children[k_idx])
        throw InternalException(lname + " top-k LIST aggregate missing required arguments");

    Value kv;
    if (!ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *ba.children[k_idx], kv))
        throw NotImplementedException(lname + " top-k requires constant/scalar k on GPU");
    if (kv.IsNull()) throw InvalidInputException("Invalid Input Error: NULL k is not supported for " + lname);
    const int64_t k_val = kv.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
    if (k_val <= 0LL) throw InvalidInputException("Invalid Input Error: k must be greater than 0");
    if (k_val >= 1000000LL) throw InvalidInputException("Invalid Input Error: k must be less than 1000000");

    if (input.row_count == 0ULL || (!allow_null_val && ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) ||
        (!is_minmax && ba.children[1]->return_type.id() == LogicalTypeId::SQLNULL))
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    DeviceColumn key_col = is_minmax ? ShareColumn(val_col) : (CheckNonBinaryCollationOrThrow(*ba.children[1]),
        EvaluateExprOnGpu(state, input, *ba.children[1], ExprLoweringSite::AGG_INPUT));
    EnsureFlatNonNested(val_col, state.device_id); EnsureFlatNonNested(key_col, state.device_id);

    std::vector<DeviceColumn> extra_ords; std::vector<uint32_t> extra_flags;
    EvalExtraOrderBys(state, input, ba.order_bys.get(), extra_ords, extra_flags);

    DeviceColumn gid_cur = ShareColumn(dense_gid); EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols{&gid_cur, &val_col};
    if (!is_minmax) cols.push_back(&key_col);
    for (size_t o = 0u; o < extra_ords.size(); ++o) cols.push_back(&extra_ords[o]);
    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), cols, cur_rows);
    if (is_minmax) { CompactByNotNull(state, val_col, cols, cur_rows); key_col = ShareColumn(val_col); }
    else { if (!allow_null_val) CompactByNotNull(state, val_col, cols, cur_rows); CompactByNotNull(state, key_col, cols, cur_rows); }
    if (cur_rows == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    std::vector<DeviceColumn> scols; std::vector<uint32_t> sflags;
    if (!is_ungrouped) { scols.push_back(ShareColumn(gid_cur)); sflags.push_back(EncodeSortFlags(false, false)); }
    scols.push_back(PrepareSortColRel(state, key_col)); sflags.push_back(EncodeSortFlags(is_max, false));
    for (size_t o = 0u; o < extra_ords.size(); ++o) { scols.push_back(PrepareSortColRel(state, extra_ords[o])); sflags.push_back(extra_flags[o]); }
    DeviceBuffer d_perm; uint64_t sn = 0ULL;
    SortRelColsToPerm(state, scols, sflags, cur_rows, d_perm, sn);

    DeviceColumn s_val = GatherColumn(val_col, d_perm.As<int32_t>(), sn, false, state.device_id);
    DeviceColumn s_gid, rank_i32;
    if (is_ungrouped) {
        const uint64_t keep_n = std::min<uint64_t>(sn, static_cast<uint64_t>(k_val));
        rank_i32 = MakeArangeI32(state, keep_n);
        s_val = GatherColumn(s_val, rank_i32.data.As<int32_t>(), keep_n, false, state.device_id);
    } else {
        s_gid = GatherColumn(gid_cur, d_perm.As<int32_t>(), sn, false, state.device_id);
        EnsureFlatOnGpu(s_gid, state.device_id); s_gid.has_nulls = false;
        DeviceColumn ukeys, lens, starts; uint64_t nruns = 0ULL;
        ComputeRleRuns(state, s_gid, ukeys, lens, starts, nruns);
        DeviceColumn grp_start = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, sn, 0ULL, false, state.device_id);
        TenzzaColumnView svr = starts.MakeView(), gsv = grp_start.MakeMutableView();
        CheckPrimStatus(GetPrimitivesApi().repeat_interleave(&svr, lens.data.As<uint32_t>(), sn, &gsv, state.device_id), "TopKList:rep_start");
        state.RecordKernelLaunch(1ULL);
        DeviceColumn ar = MakeArangeI32(state, sn);
        rank_i32 = EvalBinaryOp(state, ar, grp_start, TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I32, LogicalType::INTEGER);
        DeviceColumn keep_mask = EvalConstOrCastOp(state, rank_i32, TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_I32, k_val, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        std::vector<DeviceColumn *> kcols{&s_gid, &s_val, &rank_i32}; uint64_t kept = sn;
        CompactByMask(state, keep_mask, kcols, kept);
        if (kept == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    const LogicalType &child_ret = ListType::GetChildType(ba.return_type);
    if (s_val.logical_type != child_ret) s_val = CastColumnOnGpu(state, s_val, child_ret);
    EnsureFlatOnGpu(s_val, state.device_id); EnsureFlatOnGpu(rank_i32, state.device_id);
    DeviceColumn gid_u32;
    if (!is_ungrouped) { gid_u32 = CastColumnOnGpu(state, s_gid, LogicalType::UINTEGER); EnsureFlatOnGpu(gid_u32, state.device_id); }

    const TenzzaColumnView ord_v = rank_i32.MakeView(), val_v = s_val.MakeView();
    TenzzaStringListAggSpec sspec{};
    sspec.row_count = s_val.row_count; sspec.num_groups = total_groups;
    sspec.d_group_ids_or_null = is_ungrouped ? nullptr : gid_u32.data.As<uint32_t>();
    sspec.value_col = &val_v; sspec.num_order_cols = 1u; sspec.order_cols = &ord_v;
    sspec.order_flags[0] = EncodeSortFlags(false, false); sspec.is_list_output = 1u;
    sspec.preserve_null_elements = allow_null_val ? 1u : 0u;
    TenzzaColumnView raw_list{};
    DispatchAggStringList(sspec, raw_list, state.device_id);
    state.RecordVariant("agg.topk_list_gpu", "grouped_agg_string_list"); state.RecordKernelLaunch(1ULL);
    return AdoptNativeNestedColumn(raw_list, ba.return_type, state.device_id, api.agg_free_nested_output);
}

// ============================================================================
// 4e. 2-Arg ARG_MIN/ARG_MAX(v, o ORDER BY ...)
// ============================================================================

DeviceColumn RunOrderedArgMinMaxOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const DeviceColumn &dense_gid, uint64_t total_groups,
                                      bool is_ungrouped, const BoundAggregateExpression &ba, const std::string &lname) {
    const bool is_max = (lname == "arg_max" || lname == "argmax" || lname == "max_by" || lname == "arg_max_null");
    const bool allow_null_val = (lname == "arg_min_null" || lname == "arg_max_null");
    if (ba.children.size() != 2u || !ba.children[0] || !ba.children[1])
        throw InternalException(lname + " with ORDER BY requires 2 child expressions");
    if (input.row_count == 0ULL || (!allow_null_val && ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) ||
        ba.children[1]->return_type.id() == LogicalTypeId::SQLNULL)
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    CheckNonBinaryCollationOrThrow(*ba.children[0]); CheckNonBinaryCollationOrThrow(*ba.children[1]);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    DeviceColumn arg_ord = EvaluateExprOnGpu(state, input, *ba.children[1], ExprLoweringSite::AGG_INPUT);
    std::vector<DeviceColumn> extra_ords; std::vector<uint32_t> extra_flags;
    EvalExtraOrderBys(state, input, ba.order_bys.get(), extra_ords, extra_flags);

    DeviceColumn gid_cur = ShareColumn(dense_gid); EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols{&gid_cur, &val_col, &arg_ord};
    for (size_t o = 0u; o < extra_ords.size(); ++o) cols.push_back(&extra_ords[o]);
    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), cols, cur_rows);
    if (!allow_null_val) CompactByNotNull(state, val_col, cols, cur_rows);
    CompactByNotNull(state, arg_ord, cols, cur_rows);
    if (cur_rows == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    std::vector<DeviceColumn> scols; std::vector<uint32_t> sflags;
    if (!is_ungrouped) { scols.push_back(ShareColumn(gid_cur)); sflags.push_back(EncodeSortFlags(false, false)); }
    scols.push_back(PrepareSortColRel(state, arg_ord)); sflags.push_back(EncodeSortFlags(is_max, false));
    for (size_t o = 0u; o < extra_ords.size(); ++o) { scols.push_back(PrepareSortColRel(state, extra_ords[o])); sflags.push_back(extra_flags[o]); }
    DeviceBuffer d_perm; uint64_t sn = 0ULL;
    SortRelColsToPerm(state, scols, sflags, cur_rows, d_perm, sn);

    if (is_ungrouped) {
        DeviceColumn res = GatherColumn(val_col, d_perm.As<int32_t>(), 1ULL, false, state.device_id);
        state.RecordVariant("agg.ordered_arg_gpu", "grouped_agg_ext");
        return (res.logical_type != ba.return_type) ? CastColumnOnGpu(state, res, ba.return_type) : std::move(res);
    }
    DeviceColumn s_gid = GatherColumn(gid_cur, d_perm.As<int32_t>(), sn, false, state.device_id);
    EnsureFlatOnGpu(s_gid, state.device_id); s_gid.has_nulls = false;
    DeviceColumn u_gid, lens, starts; uint64_t nruns = 0ULL;
    ComputeRleRuns(state, s_gid, u_gid, lens, starts, nruns);
    DeviceColumn perm_col = WrapI32Buf(std::move(d_perm), sn, state.device_id);
    DeviceColumn first_orig = GatherColumn(perm_col, starts.data.As<int32_t>(), nruns, false, state.device_id);
    DeviceColumn sub_val = GatherColumn(val_col, first_orig.data.As<int32_t>(), nruns, false, state.device_id);
    state.RecordVariant("agg.ordered_arg_gpu", "grouped_agg_ext");
    return AlignColumnByDenseGroupIdOnGpu(state, u_gid, sub_val, total_groups, ba.return_type, false);
}

// ============================================================================
// 4f. Descending / NULL-Entry Multi-Point QUANTILE_CONT / QUANTILE_DISC
// ============================================================================

DeviceColumn RunDescMultiQuantileOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                       const DeviceColumn &dense_gid, uint64_t total_groups,
                                       bool is_ungrouped, const BoundAggregateExpression &ba) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt() || !api.HasAggStringList())
        throw NotImplementedException("GPU descending multi-quantile requires agg_eval_ext");
    std::vector<double> qs; bool q_desc = false; std::string fail_reason;
    if (!TryExtractMultiQuantileParams(ba, qs, q_desc, fail_reason) || qs.empty())
        throw NotImplementedException("Unsupported multi-quantile params: " + fail_reason);
    const bool is_cont = (CanonicalFuncName(ba) == "quantile_cont");
    const LogicalType &child_ret = ListType::GetChildType(ba.return_type);
    if (ba.children.empty() || !ba.children[0] || ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL || input.row_count == 0ULL)
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    if (is_cont && IsTemporalTypeCastToTsForQuantileCont(val_col.logical_type.id()) && child_ret.id() == LogicalTypeId::TIMESTAMP)
        val_col = CastColumnOnGpu(state, val_col, LogicalType::TIMESTAMP);
    EnsureFlatIfRef(val_col, state.device_id);
    DeviceColumn gid_cur = ShareColumn(dense_gid); EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols{&gid_cur, &val_col};
    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), cols, cur_rows);
    if (cur_rows == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    const bool gather_iv = (!is_cont && child_ret.id() == LogicalTypeId::INTERVAL);
    DeviceColumn sorted_iv;
    if (gather_iv) BuildNormalizedIntervalRankColumnOnGpu(state, val_col, sorted_iv, val_col);
    const bool narrow_dec = (is_cont && child_ret.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(child_ret) <= 18u);
    TenzzaDType kdt = gather_iv ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_F64;
    LogicalType klt = gather_iv ? LogicalType::INTEGER : LogicalType::DOUBLE;
    if (!gather_iv && !narrow_dec) {
        if (!TryMapLogicalTypeToBridgeDType(child_ret, kdt))
            throw NotImplementedException("Unsupported multi-quantile child type: " + child_ret.ToString());
        klt = child_ret;
    }

    bool has_null_q = false; std::vector<size_t> valid_q; valid_q.reserve(qs.size());
    for (size_t i = 0u; i < qs.size(); ++i) { if (std::isnan(qs[i])) has_null_q = true; else valid_q.push_back(i); }
    DeviceColumn grp_nonempty;
    if (has_null_q) {
        DeviceColumn cnt = BatchedDenseGidAgg().Add(TENZZA_AGG_OP_COUNT, &val_col, LogicalType::BIGINT, TENZZA_DTYPE_I64, true)
            .RunOne(state, gid_cur, total_groups, is_ungrouped);
        grp_nonempty = EvalConstOrCastOp(state, cnt, TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_I64, 0LL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    }

    std::vector<DeviceColumn> q_cols(qs.size());
    for (size_t i = 0u; i < qs.size(); ++i) if (std::isnan(qs[i])) q_cols[i] = MakeAllNullColumnOnGpu(child_ret, total_groups, state.device_id);
    for (size_t base = 0u; base < valid_q.size(); base += static_cast<size_t>(TENZZA_AGG_MAX_AGGS)) {
        const size_t chunk = std::min<size_t>(valid_q.size() - base, static_cast<size_t>(TENZZA_AGG_MAX_AGGS));
        BatchedDenseGidAgg b;
        for (size_t i = 0u; i < chunk; ++i) {
            TenzzaAggExtSpec es{}; es.quantile_q = qs[valid_q[base + i]]; es.quantile_desc = q_desc ? 1u : 0u;
            b.Add(is_cont ? TENZZA_AGG_OP_QUANTILE_CONT : TENZZA_AGG_OP_QUANTILE_DISC, &val_col, klt, kdt, false, nullptr, nullptr, &es);
        }
        std::vector<DeviceColumn> batch = b.Run(state, gid_cur, total_groups, is_ungrouped);
        for (size_t i = 0u; i < chunk; ++i) {
            DeviceColumn c = std::move(batch[i]);
            if (gather_iv) c = GatherIntervalFromRankOnGpu(state, sorted_iv, c);
            else if (narrow_dec) c = TruncF64ToNarrowDecimal(state, c, child_ret);
            q_cols[valid_q[base + i]] = std::move(c);
        }
    }

    DeviceColumn grp_u32 = CastColumnOnGpu(state, MakeArangeI32(state, total_groups), LogicalType::UINTEGER);
    EnsureFlatOnGpu(grp_u32, state.device_id);
    vector<LogicalType> ptypes{LogicalType::UINTEGER, LogicalType::INTEGER, child_ret};
    vector<ColumnBinding> pbinds{ColumnBinding(0, 0), ColumnBinding(0, 1), ColumnBinding(0, 2)};
    std::vector<DeviceTable> pieces; pieces.reserve(q_cols.size());
    for (size_t q = 0u; q < q_cols.size(); ++q) {
        DeviceColumn gp = ShareColumn(grp_u32), qo = MakeConstantColumnOnGpu(Value::INTEGER(static_cast<int32_t>(q)), LogicalType::INTEGER, total_groups, state.device_id);
        DeviceColumn vp = std::move(q_cols[q]); uint64_t pr = total_groups;
        if (has_null_q) { std::vector<DeviceColumn *> pc{&gp, &qo, &vp}; CompactByMask(state, grp_nonempty, pc, pr); if (pr == 0ULL) continue; }
        DeviceTable pt; pt.row_count = pr; pt.device_id = state.device_id; pt.bindings = pbinds;
        pt.columns.push_back(std::move(gp)); pt.columns.push_back(std::move(qo)); pt.columns.push_back(std::move(vp));
        pieces.push_back(std::move(pt));
    }
    if (pieces.empty()) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    DeviceTable stacked = ConcatDeviceTablesOnGpu(state, pieces, ptypes, pbinds);
    for (size_t c = 0u; c < 3u; ++c) EnsureFlatOnGpu(stacked.columns[c], state.device_id);

    const TenzzaColumnView ord_v = stacked.columns[1].MakeView(), val_v = stacked.columns[2].MakeView();
    TenzzaStringListAggSpec sspec{};
    sspec.row_count = stacked.row_count; sspec.num_groups = total_groups;
    sspec.d_group_ids_or_null = is_ungrouped ? nullptr : stacked.columns[0].data.As<uint32_t>();
    sspec.value_col = &val_v; sspec.num_order_cols = 1u; sspec.order_cols = &ord_v;
    sspec.order_flags[0] = EncodeSortFlags(false, false); sspec.is_list_output = 1u;
    sspec.preserve_null_elements = has_null_q ? 1u : 0u;
    TenzzaColumnView raw_list{};
    DispatchAggStringList(sspec, raw_list, state.device_id);
    state.RecordVariant("agg.multi_quantile_desc_gpu", "grouped_agg_ext"); state.RecordKernelLaunch(1ULL);
    return AdoptNativeNestedColumn(raw_list, ba.return_type, state.device_id, api.agg_free_nested_output);
}

// ============================================================================
// 4g. MODE(INTERVAL)
// ============================================================================

DeviceColumn RunModeIntervalOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const DeviceColumn &dense_gid, uint64_t total_groups,
                                  bool is_ungrouped, const BoundAggregateExpression &ba) {
    if (!GetNativeAnalyticalApi().HasGroupedAgg()) throw NotImplementedException("GPU MODE(INTERVAL) requires agg_eval");
    if (ba.children.size() != 1u || !ba.children[0] || input.row_count == 0ULL)
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    DeviceColumn raw_iv = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    EnsureFlatIfRef(raw_iv, state.device_id);
    std::vector<DeviceColumn> mords; std::vector<uint32_t> mflags;
    EvalExtraOrderBys(state, input, ba.order_bys.get(), mords, mflags);

    DeviceColumn gid_cur = ShareColumn(dense_gid); EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols{&gid_cur, &raw_iv};
    for (size_t o = 0u; o < mords.size(); ++o) cols.push_back(&mords[o]);
    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), cols, cur_rows);
    CompactByNotNull(state, raw_iv, cols, cur_rows);
    if (cur_rows == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    if (!mords.empty()) {
        std::vector<DeviceColumn> scols; scols.reserve(mords.size());
        for (size_t o = 0u; o < mords.size(); ++o) scols.push_back(PrepareSortColRel(state, mords[o]));
        DeviceBuffer d_perm; uint64_t sn = 0ULL;
        SortRelColsToPerm(state, scols, mflags, cur_rows, d_perm, sn);
        gid_cur = GatherColumn(gid_cur, d_perm.As<int32_t>(), sn, false, state.device_id);
        raw_iv = GatherColumn(raw_iv, d_perm.As<int32_t>(), sn, false, state.device_id);
    }

    std::vector<DeviceColumn> pair_keys;
    if (!is_ungrouped) pair_keys.push_back(ShareColumn(gid_cur));
    pair_keys.push_back(ShareColumn(raw_iv));
    DeviceColumn pair_gid; std::vector<DeviceColumn> uniq_pairs; uint64_t num_pairs = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, pair_keys, cur_rows, pair_gid, uniq_pairs, num_pairs))
        throw NotImplementedException("GPU MODE(INTERVAL) dense pair grouping failed");
    EnsureFlatOnGpu(pair_gid, state.device_id);

    DeviceColumn row_pos = MakeArangeI32(state, cur_rows);
    std::vector<DeviceColumn> stats =
        BatchedDenseGidAgg()
            .Add(TENZZA_AGG_OP_COUNT_STAR, nullptr, LogicalType::BIGINT, TENZZA_DTYPE_I64, true)
            .Add(TENZZA_AGG_OP_MIN, &row_pos, LogicalType::INTEGER, TENZZA_DTYPE_I32)
            .Run(state, pair_gid, num_pairs, false);
    std::vector<DeviceColumn> scols; std::vector<uint32_t> sflags;
    if (!is_ungrouped) { scols.push_back(ShareColumn(uniq_pairs[0])); sflags.push_back(EncodeSortFlags(false, false)); }
    scols.push_back(ShareColumn(stats[0])); sflags.push_back(EncodeSortFlags(true, false));
    scols.push_back(ShareColumn(stats[1])); sflags.push_back(EncodeSortFlags(false, false));
    DeviceBuffer d_perm; uint64_t sn = 0ULL;
    SortRelColsToPerm(state, scols, sflags, num_pairs, d_perm, sn);

    DeviceColumn sorted_first_pos = GatherColumn(stats[1], d_perm.As<int32_t>(), sn, false, state.device_id);
    if (is_ungrouped) {
        state.RecordVariant("agg.mode_interval_gpu", "grouped_agg_ext");
        return GatherColumn(raw_iv, sorted_first_pos.data.As<int32_t>(), 1ULL, false, state.device_id);
    }
    DeviceColumn s_ogid = GatherColumn(uniq_pairs[0], d_perm.As<int32_t>(), sn, false, state.device_id);
    EnsureFlatOnGpu(s_ogid, state.device_id); s_ogid.has_nulls = false;
    DeviceColumn u_ogid, lens, starts; uint64_t nruns = 0ULL;
    ComputeRleRuns(state, s_ogid, u_ogid, lens, starts, nruns);
    DeviceColumn win_pos = GatherColumn(sorted_first_pos, starts.data.As<int32_t>(), nruns, false, state.device_id);
    DeviceColumn sub_iv = GatherColumn(raw_iv, win_pos.data.As<int32_t>(), nruns, false, state.device_id);
    state.RecordVariant("agg.mode_interval_gpu", "grouped_agg_ext");
    return AlignColumnByDenseGroupIdOnGpu(state, u_ogid, sub_iv, total_groups, ba.return_type, false);
}

void CollectBindingsRel(const Expression &expr, std::unordered_set<uint64_t> &keys_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &r = expr.Cast<BoundColumnRefExpression>();
        keys_out.insert((static_cast<uint64_t>(r.binding.table_index) << 32u) | static_cast<uint64_t>(r.binding.column_index));
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { CollectBindingsRel(c, keys_out); });
}

} // namespace

// ============================================================================
// 1. POSITIONAL JOIN
// ============================================================================

DeviceTable ExecutePositionalJoinNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (node.children.size() != 2u || !node.children[0] || !node.children[1])
        throw InternalException("POSITIONAL JOIN node requires exactly 2 children");
    DeviceTable lhs = ExecuteExecNode(state, *node.children[0]), rhs = ExecuteExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs); EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id); EnsureCompactedOnGpu(rhs, state.device_id);

    const uint64_t out_rows = std::max<uint64_t>(lhs.row_count, rhs.row_count);
    state.RecordVariant("join.j5_range_nlj", "positional_join");
    if (out_rows == 0ULL) return MakeEmptySchemaTable(node.output_types, node.output_bindings, state.device_id);
    if (out_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw OutOfRangeException("POSITIONAL JOIN output exceeds 32-bit row-ID limit");

    DeviceTable out; out.row_count = out_rows; out.device_id = state.device_id;
    out.bindings = node.output_bindings; out.columns.reserve(node.output_bindings.size());
    auto append_side = [&](DeviceTable &src, const vector<idx_t> &pmap) {
        const size_t nc = pmap.empty() ? src.columns.size() : pmap.size();
        DeviceColumn pad_ids;
        if (src.row_count > 0ULL && src.row_count < out_rows) {
            DeviceColumn ar = MakeArangeI32(state, out_rows);
            GpuProg p; const uint8_t r0 = p.In(ar);
            const uint8_t cond = p.Bin(TENZZA_EOP_LESS_THAN, r0, p.I32(static_cast<int32_t>(src.row_count)), TENZZA_DTYPE_BOOL);
            pad_ids = p.Run(state, p.Sel(cond, r0, p.I32(-1), TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
        }
        for (size_t i = 0u; i < nc; ++i) {
            const idx_t c = pmap.empty() ? static_cast<idx_t>(i) : pmap[i];
            if (src.row_count == out_rows) out.columns.push_back(ShareColumn(src.columns[c]));
            else if (src.row_count == 0ULL) out.columns.push_back(MakeAllNullColumnOnGpu(src.columns[c].logical_type, out_rows, state.device_id));
            else {
                DeviceColumn col = ShareColumn(src.columns[c]); EnsureFlatNonNested(col, state.device_id);
                out.columns.push_back(GatherColumn(col, pad_ids.data.As<int32_t>(), out_rows, true, state.device_id));
            }
        }
    };
    append_side(lhs, node.left_projection_map); append_side(rhs, node.right_projection_map);
    return out;
}

// ============================================================================
// 2. LIMIT ... PERCENT
// ============================================================================

DeviceTable ExecuteLimitPercentNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (node.children.size() != 1u || !node.children[0]) throw InternalException("LIMIT PERCENT node requires exactly 1 child");
    bool has_pct = false, has_expr_cnt = false; double pct_val = 100.0; uint64_t expr_cnt = 0ULL;
    if (!node.expressions.empty() && node.expressions[0]) {
        Value lv;
        if (!ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *node.expressions[0], lv))
            throw NotImplementedException("Non-scalar LIMIT expression unsupported on GPU");
        const LogicalTypeId tid = node.expressions[0]->return_type.id();
        if (tid == LogicalTypeId::DOUBLE || tid == LogicalTypeId::FLOAT) {
            if (!lv.IsNull()) {
                pct_val = lv.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                if (Value::IsNan(pct_val) || pct_val < 0.0 || pct_val > 100.0)
                    throw OutOfRangeException("Limit percent out of range, should be between 0% and 100%");
                has_pct = true;
            }
        } else if (!lv.IsNull()) {
            const int64_t iv = lv.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (iv < 0LL) throw OutOfRangeException("Limit cannot be negative");
            has_expr_cnt = true; expr_cnt = static_cast<uint64_t>(iv);
        }
    }
    uint64_t offset = 0ULL;
    if (node.has_offset) {
        if (node.offset_val < 0LL) throw OutOfRangeException("Offset cannot be negative");
        offset = static_cast<uint64_t>(node.offset_val);
    } else if (node.expressions.size() >= 2u && node.expressions[1]) {
        Value ov;
        if (!ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *node.expressions[1], ov))
            throw NotImplementedException("Non-scalar OFFSET expression unsupported on GPU");
        if (!ov.IsNull()) {
            const int64_t iv = ov.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (iv < 0LL) throw OutOfRangeException("Offset cannot be negative");
            offset = static_cast<uint64_t>(iv);
        }
    }

    DeviceTable input = ExecuteExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input); EnsureCompactedOnGpu(input, state.device_id);
    state.RecordVariant("limit.slice", "limit_native_slice");
    const uint64_t total_rows = input.row_count;
    if (total_rows <= offset) return MakeEmptySchemaTable(node.output_types, node.output_bindings, state.device_id);
    const uint64_t rem = total_rows - offset;
    uint64_t eff_lim = rem;
    if (has_pct) {
        const double raw_d = (pct_val / 100.0) * static_cast<double>(total_rows);
        eff_lim = std::min<uint64_t>((raw_d <= 0.0) ? 0ULL : static_cast<uint64_t>(raw_d), rem);
    } else if (has_expr_cnt) eff_lim = std::min<uint64_t>(expr_cnt, rem);
    else if (node.has_limit) eff_lim = std::min<uint64_t>((node.limit_val < 0LL) ? 0ULL : static_cast<uint64_t>(node.limit_val), rem);

    if (eff_lim == 0ULL) return MakeEmptySchemaTable(node.output_types, node.output_bindings, state.device_id);
    if (offset == 0ULL && eff_lim == total_rows) { input.bindings = node.output_bindings; return input; }

    DeviceColumn slice_ids = MakeArangeI32(state, eff_lim, static_cast<int64_t>(offset));
    DeviceTable out; out.row_count = eff_lim; out.device_id = state.device_id;
    out.bindings = node.output_bindings; out.columns.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        DeviceColumn col = ShareColumn(input.columns[c]); EnsureFlatNonNested(col, state.device_id);
        out.columns.push_back(GatherColumn(col, slice_ids.data.As<int32_t>(), eff_lim, false, state.device_id));
    }
    return out;
}

// ============================================================================
// 3. ASOF JOIN Residual Predicate
// ============================================================================

DeviceTable ExecuteAsofJoinWithResidualOnGpu(ExecRuntimeState &state, const ExecNode &node,
                                             const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                             TenzzaJoinKind join_kind, const TenzzaTableDesc &build_desc,
                                             const TenzzaTableDesc &probe_desc, TenzzaAsofJoinPlanDesc &aplan) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    aplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_INNER);
    uint64_t cap = std::max<uint64_t>(64ULL, lhs_table.row_count);
    DeviceBuffer d_cp, d_cb; TenzzaJoinResultDesc jres{};
    for (int att = 0; att < 6; ++att) {
        CheckQueryCancelled(state.exec_ctx.client);
        jres = TenzzaJoinResultDesc{}; jres.capacity_pairs = cap;
        d_cp.Allocate(cap * sizeof(int32_t), state.device_id); d_cb.Allocate(cap * sizeof(int32_t), state.device_id);
        jres.d_probe_row_ids_out = d_cp.As<int32_t>(); jres.d_build_row_ids_out = d_cb.As<int32_t>();
        const int32_t rc = api.join_asof_eval(&build_desc, &probe_desc, &aplan, &jres, state.device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) { cap = std::max<uint64_t>(jres.out_match_count, cap * 2ULL); continue; }
        ThrowOnJoinStatus(rc); break;
    }
    state.RecordVariant("join.j8_asof", "hash_join_asof"); state.RecordKernelLaunch(1ULL);

    const uint64_t cand_n = jres.out_match_count;
    DeviceColumn pass_p = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, 0ULL, 0ULL, false, state.device_id);
    DeviceColumn pass_b = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, 0ULL, 0ULL, false, state.device_id);
    if (cand_n > 0ULL) {
        std::unordered_set<uint64_t> needed; CollectBindingsRel(*node.join_predicate, needed);
        DeviceTable cand_tbl; cand_tbl.row_count = cand_n; cand_tbl.device_id = state.device_id;
        auto gather_needed = [&](const DeviceTable &src, const int32_t *ids) {
            for (size_t c = 0u; c < src.columns.size(); ++c) {
                const uint64_t k = (static_cast<uint64_t>(src.bindings[c].table_index) << 32u) | static_cast<uint64_t>(src.bindings[c].column_index);
                if (needed.find(k) == needed.end()) continue;
                cand_tbl.columns.push_back(GatherColumn(src.columns[c], ids, cand_n, false, state.device_id));
                cand_tbl.bindings.push_back(src.bindings[c]);
            }
        };
        gather_needed(lhs_table, d_cp.As<int32_t>()); gather_needed(rhs_table, d_cb.As<int32_t>());
        CheckNonBinaryCollationOrThrow(*node.join_predicate);
        DeviceColumn pred = EvaluateExprOnGpu(state, cand_tbl, *node.join_predicate, ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        EnsureFlatIfRef(pred, state.device_id);
        DeviceBuffer d_pi(cand_n * sizeof(uint32_t), state.device_id); uint64_t pass_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                            cand_n, d_pi.As<uint32_t>(), &pass_n, state.device_id), "AsofResidual:select_pass");
        state.RecordKernelLaunch(1ULL);
        if (pass_n > 0ULL) {
            DeviceColumn cpc = WrapI32Buf(std::move(d_cp), cand_n, state.device_id), cbc = WrapI32Buf(std::move(d_cb), cand_n, state.device_id);
            pass_p = GatherColumn(cpc, d_pi.As<int32_t>(), pass_n, false, state.device_id);
            pass_b = GatherColumn(cbc, d_pi.As<int32_t>(), pass_n, false, state.device_id);
        }
    }

    const bool want_l = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL);
    const bool want_r = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    vector<LogicalType> id_types(2u, LogicalType::INTEGER);
    vector<ColumnBinding> id_binds{ColumnBinding(0, 0), ColumnBinding(0, 1)};
    std::vector<DeviceTable> id_pieces;
    auto push_piece = [&](DeviceColumn c0, DeviceColumn c1) {
        if (c0.row_count == 0ULL) return;
        DeviceTable t; t.row_count = c0.row_count; t.device_id = state.device_id; t.bindings = id_binds;
        t.columns.push_back(std::move(c0)); t.columns.push_back(std::move(c1));
        id_pieces.push_back(std::move(t));
    };
    push_piece(ShareColumn(pass_p), ShareColumn(pass_b));

    auto find_unmatched = [&](const DeviceColumn &matched, uint64_t side_n) -> DeviceColumn {
        if (side_n == 0ULL) return AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, 0ULL, 0ULL, false, state.device_id);
        if (matched.row_count == 0ULL) return MakeArangeI32(state, side_n);
        DeviceColumn hit = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, side_n, 0ULL, false, state.device_id);
        CheckPrimStatus(papi.device_memset(hit.data.Data(), 0, side_n * sizeof(int64_t), state.device_id), "AsofResidual:zero_hit");
        TenzzaColumnView hv = hit.MakeMutableView();
        CheckPrimStatus(papi.histogram_scatter(matched.data.As<uint32_t>(), nullptr, matched.row_count,
                                               static_cast<uint32_t>(side_n), &hv, state.device_id), "AsofResidual:scatter_hit");
        DeviceColumn is_unm = EvalConstOrCastOp(state, hit, TENZZA_EOP_EQUAL, TENZZA_DTYPE_I64, 0LL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        DeviceBuffer d_u(side_n * sizeof(uint32_t), state.device_id); uint64_t un = 0ULL;
        CheckPrimStatus(papi.select_nonzero(is_unm.data.As<uint8_t>(), nullptr, side_n, d_u.As<uint32_t>(), &un, state.device_id), "AsofResidual:select_unm");
        state.RecordKernelLaunch(2ULL);
        return WrapI32Buf(std::move(d_u), un, state.device_id);
    };
    if (want_l) {
        DeviceColumn u = find_unmatched(pass_p, lhs_table.row_count);
        if (u.row_count > 0ULL) { const uint64_t un = u.row_count; push_piece(std::move(u), MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, un, state.device_id)); }
    }
    if (want_r) {
        DeviceColumn u = find_unmatched(pass_b, rhs_table.row_count);
        if (u.row_count > 0ULL) { const uint64_t un = u.row_count; push_piece(MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, un, state.device_id), std::move(u)); }
    }
    if (id_pieces.empty()) return MakeEmptySchemaTable(node.output_types, node.output_bindings, state.device_id);
    DeviceTable final_ids = (id_pieces.size() == 1u) ? std::move(id_pieces[0]) : ConcatDeviceTablesOnGpu(state, id_pieces, id_types, id_binds);
    EnsureFlatOnGpu(final_ids.columns[0], state.device_id); EnsureFlatOnGpu(final_ids.columns[1], state.device_id);

    const uint64_t out_rows = final_ids.row_count;
    DeviceTable out; out.row_count = out_rows; out.device_id = state.device_id; out.bindings = node.output_bindings;
    auto append_side = [&](const DeviceTable &src, const vector<idx_t> &pmap, const int32_t *d_ids, bool allow_null) {
        const size_t nc = pmap.empty() ? src.columns.size() : pmap.size();
        for (size_t i = 0u; i < nc; ++i)
            out.columns.push_back(GatherColumn(src.columns[pmap.empty() ? static_cast<idx_t>(i) : pmap[i]], d_ids, out_rows, allow_null, state.device_id));
    };
    append_side(lhs_table, node.left_projection_map, final_ids.columns[0].data.As<int32_t>(), want_r);
    append_side(rhs_table, node.right_projection_map, final_ids.columns[1].data.As<int32_t>(), want_l);
    return out;
}

// ============================================================================
// 4. Predicate & Dispatcher for Relational Extended Aggregates
// ============================================================================

bool IsRelationalExtAggregate(const BoundAggregateExpression &ba) {
    if (ba.IsDistinct()) return false;
    const std::string l = CanonicalFuncName(ba);
    if (l == "skewness" || l == "kurtosis" || l == "kurtosis_pop" || l == "mad" || IsRegrRel(l)) return true;
    if ((l == "min" || l == "max") && ba.children.size() == 2u && ba.return_type.id() == LogicalTypeId::LIST) return true;
    if (IsArgMinMaxRel(l)) {
        if (ba.children.size() == 3u && ba.return_type.id() == LogicalTypeId::LIST) return true;
        if (ba.children.size() == 2u && ba.order_bys && !ba.order_bys->orders.empty()) return true;
    }
    if ((l == "quantile_cont" || l == "quantile_disc" || l == "quantile") && ba.return_type.id() == LogicalTypeId::LIST) {
        std::vector<double> qs; bool q_desc = false; std::string ignored;
        if (TryExtractMultiQuantileParams(ba, qs, q_desc, ignored)) {
            if (q_desc) return true;
            for (size_t i = 0u; i < qs.size(); ++i) if (std::isnan(qs[i])) return true;
        }
    }
    return l == "mode" && ba.children.size() == 1u && ba.children[0] && ba.children[0]->return_type.id() == LogicalTypeId::INTERVAL;
}

DeviceColumn RunSingleRelationalExtAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                            const DeviceColumn &dense_gid, uint64_t total_groups,
                                            bool is_ungrouped, const BoundAggregateExpression &ba) {
    const std::string l = CanonicalFuncName(ba);
    if (l == "skewness" || l == "kurtosis" || l == "kurtosis_pop")
        return RunSkewOrKurtosisOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba, l);
    if (l == "mad") return RunMadOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    if (IsRegrRel(l)) return RunRegressionAggOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba, l);
    if (((l == "min" || l == "max") && ba.children.size() == 2u) || (IsArgMinMaxRel(l) && ba.children.size() == 3u))
        return RunTopKListAggOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba, l);
    if (IsArgMinMaxRel(l) && ba.children.size() == 2u && ba.order_bys && !ba.order_bys->orders.empty())
        return RunOrderedArgMinMaxOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba, l);
    if ((l == "quantile_cont" || l == "quantile_disc" || l == "quantile") && ba.return_type.id() == LogicalTypeId::LIST)
        return RunDescMultiQuantileOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    if (l == "mode" && ba.children.size() == 1u && ba.children[0] && ba.children[0]->return_type.id() == LogicalTypeId::INTERVAL)
        return RunModeIntervalOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    throw NotImplementedException("Unsupported relational extended aggregate: " + ba.function.name);
}

} // namespace tenzza
} // namespace duckdb
