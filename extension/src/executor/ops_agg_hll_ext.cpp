// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for bit-exact DuckDB 1.3.0 HLL (APPROX_COUNT_DISTINCT),
// PRODUCT, ENTROPY, native create_sort_key ordered ARG_MIN/ARG_MAX, ordered
// ANY_VALUE/ARBITRARY/FIRST/LAST, ordered MODE / WITHIN GROUP, and non-DOUBLE
// multi-point QUANTILE_CONT (DECIMAL, DATE, TIMESTAMP, FLOAT, HUGEINT).
// Strict -std=c++11.

#include "executor/ops_agg_hll_ext.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_relational_ext.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/create_sort_key.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace gpu_micro;

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

inline bool IsArgMinMaxName(const std::string &l) {
    return l == "arg_min" || l == "argmin" || l == "min_by" || l == "arg_max" || l == "argmax" ||
           l == "max_by" || l == "arg_min_null" || l == "arg_max_null";
}
inline bool IsOrderedPickName(const std::string &l) {
    return l == "any_value" || l == "arbitrary" || l == "first" || l == "last";
}

DeviceColumn PrepareHllInputColumn(ExecRuntimeState &state, const DeviceColumn &raw_col) {
    if (raw_col.logical_type.id() == LogicalTypeId::INTERVAL) return MakeTemporalComparisonKey(state, raw_col);
    if (raw_col.logical_type.id() == LogicalTypeId::DECIMAL) {
        const uint8_t width = DecimalType::GetWidth(raw_col.logical_type);
        if (width <= 9u) {
            DeviceColumn flat = ShareColumn(raw_col); EnsureFlatIfRef(flat, state.device_id);
            flat.logical_type = LogicalType::BIGINT;
            return CastColumnOnGpu(state, flat, (width <= 4u) ? LogicalType::SMALLINT : LogicalType::INTEGER);
        }
    }
    DeviceColumn out = ShareColumn(raw_col); EnsureFlatForAgg(out, state.device_id);
    return out;
}

DeviceColumn PrepareKeyColForExtAgg(ExecRuntimeState &state, const DeviceColumn &raw_col, bool allow_flex) {
    if (raw_col.IsNativeNested()) return EncodeNativeNestedSortKeyOnGpu(raw_col, state.device_id);
    if (raw_col.logical_type.id() == LogicalTypeId::INTERVAL || raw_col.logical_type.id() == LogicalTypeId::TIME_TZ)
        return MakeTemporalComparisonKey(state, raw_col);
    DeviceColumn out = ShareColumn(raw_col);
    if (allow_flex) { if (out.IsIndexedStoreRef() && !out.CanUseIndexedFlexStr()) EnsureFlatOnGpu(out, state.device_id); }
    else EnsureFlatIfRef(out, state.device_id);
    return out;
}

const uint64_t *EvalFilterBitmaskOpt(ExecRuntimeState &state, const DeviceTable &input,
                                     const Expression *filter, DeviceBuffer &mask_out) {
    if (!filter) return nullptr;
    CheckNonBinaryCollationOrThrow(*filter);
    DeviceColumn fcol = EvaluateExprOnGpu(state, input, *filter, ExprLoweringSite::AGG_FILTER);
    if (fcol.dtype != TENZZA_DTYPE_BOOL) fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
    EnsureFlatIfRef(fcol, state.device_id);
    mask_out = PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
    return mask_out.As<uint64_t>();
}

void BuildOrderSortPerm(ExecRuntimeState &state, const DeviceColumn *gid_opt,
                        const std::vector<DeviceColumn> &ord_cols, const std::vector<uint32_t> &ord_flags,
                        uint64_t cur_rows, DeviceBuffer &d_perm_out, uint64_t &sorted_n_out) {
    std::vector<DeviceColumn> scols; std::vector<uint32_t> sflags;
    if (gid_opt) {
        DeviceColumn gf = ShareColumn(*gid_opt); EnsureFlatOnGpu(gf, state.device_id);
        scols.push_back(std::move(gf)); sflags.push_back(EncodeSortFlags(false, true));
    }
    if (scols.size() + ord_cols.size() > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
        std::vector<DeviceColumn> prep; prep.reserve(ord_cols.size());
        for (size_t k = 0u; k < ord_cols.size(); ++k) prep.push_back(PrepareKeyColForExtAgg(state, ord_cols[k], false));
        scols.push_back(RankCompositeKeys(state, prep, ord_flags));
        sflags.push_back(EncodeSortFlags(false, false));
    } else {
        for (size_t k = 0u; k < ord_cols.size(); ++k) {
            scols.push_back(PrepareKeyColForExtAgg(state, ord_cols[k], false));
            sflags.push_back(ord_flags[k]);
        }
    }
    d_perm_out.Allocate(cur_rows * sizeof(uint32_t), state.device_id);
    SortKeysToPerm(state, scols, sflags, cur_rows, d_perm_out.As<uint32_t>(), sorted_n_out);
}

DeviceColumn RunOrderedArgPickOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const DeviceColumn &dense_gid, uint64_t total_groups,
                                    bool is_ungrouped, const BoundAggregateExpression &ba,
                                    const std::vector<CreateSortKeyItem> &raw_sort_items,
                                    bool flip_direction, bool pick_last, bool keep_null_x) {
    if (ba.children.empty() || !ba.children[0]) throw InternalException("Ordered aggregate missing value child expression");
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL)
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    std::vector<CreateSortKeyItem> eff; eff.reserve(raw_sort_items.size());
    for (size_t i = 0u; i < raw_sort_items.size(); ++i) {
        CreateSortKeyItem it = raw_sort_items[i];
        if (flip_direction) { it.desc = !it.desc; it.nulls_first = !it.nulls_first; }
        eff.push_back(it);
    }
    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    std::vector<DeviceColumn> ord_cols; std::vector<uint32_t> ord_flags;
    ord_cols.reserve(eff.size()); ord_flags.reserve(eff.size());
    for (size_t i = 0u; i < eff.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*eff[i].expr);
        ord_cols.push_back(EvaluateExprOnGpu(state, input, *eff[i].expr, ExprLoweringSite::AGG_INPUT));
        ord_flags.push_back(EncodeSortFlags(eff[i].desc, eff[i].nulls_first));
    }

    // O(N) zero-sort fast path: 1 non-null non-nested fixed-output sort key, non-DISTINCT, !pick_last.
    if (!pick_last && eff.size() == 1u && !ba.IsDistinct() && !ord_cols[0].has_nulls &&
        !ord_cols[0].IsNativeNested() && !val_col.IsNativeNested() && val_col.dtype != TENZZA_DTYPE_VARCHAR &&
        ord_cols[0].logical_type.id() != LogicalTypeId::INTERVAL && ord_cols[0].logical_type.id() != LogicalTypeId::TIME_TZ) {
        TenzzaDType out_dt = TENZZA_DTYPE_I64;
        if (TryMapLogicalTypeToBridgeDType(ba.return_type, out_dt) && out_dt == val_col.dtype) {
            DeviceBuffer fmask;
            const uint64_t *fmask_ptr = EvalFilterBitmaskOpt(state, input, ba.filter.get(), fmask);
            const TenzzaAggOpKind op = eff[0].desc
                ? (keep_null_x ? TENZZA_AGG_OP_ARG_MAX_NULL : TENZZA_AGG_OP_ARG_MAX)
                : (keep_null_x ? TENZZA_AGG_OP_ARG_MIN_NULL : TENZZA_AGG_OP_ARG_MIN);
            return BatchedDenseGidAgg()
                .Add(op, &val_col, ba.return_type, out_dt, false, &ord_cols[0], fmask_ptr)
                .RunOne(state, dense_gid, total_groups, is_ungrouped, "agg.ordered_arg_fast");
        }
    }

    DeviceColumn gid_cur = ShareColumn(dense_gid);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> all_cols; all_cols.reserve(2u + ord_cols.size());
    all_cols.push_back(&gid_cur); all_cols.push_back(&val_col);
    for (size_t k = 0u; k < ord_cols.size(); ++k) all_cols.push_back(&ord_cols[k]);

    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), all_cols, cur_rows);
    if (!keep_null_x) CompactByNotNull(state, val_col, all_cols, cur_rows);
    if (cur_rows == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    if (ba.IsDistinct()) {
        std::vector<DeviceColumn> dkeys; dkeys.reserve((is_ungrouped ? 0u : 1u) + 1u + ord_cols.size());
        if (!is_ungrouped) dkeys.push_back(ShareColumn(gid_cur));
        dkeys.push_back(ShareColumn(val_col));
        for (size_t k = 0u; k < ord_cols.size(); ++k) dkeys.push_back(ShareColumn(ord_cols[k]));
        DeviceBuffer d_rep; uint64_t dedup_n = 0ULL;
        if (!RunRepRowDedupOnGpu(state, dkeys, cur_rows, d_rep, dedup_n))
            throw NotImplementedException("GPU deduplication failed for ordered DISTINCT agg");
        if (dedup_n == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
        if (dedup_n < cur_rows) {
            for (size_t i = 0u; i < all_cols.size(); ++i)
                *all_cols[i] = GatherColumn(*all_cols[i], d_rep.As<int32_t>(), dedup_n, false, state.device_id);
            cur_rows = dedup_n;
        }
    }

    DeviceBuffer d_perm; uint64_t sorted_n = 0ULL;
    BuildOrderSortPerm(state, is_ungrouped ? nullptr : &gid_cur, ord_cols, ord_flags, cur_rows, d_perm, sorted_n);
    if (sorted_n == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    DeviceColumn sorted_val = GatherColumn(val_col, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    EnsureFlatNonNested(sorted_val, state.device_id);
    state.RecordVariant("agg.ordered_arg_sort", "grouped_agg_ext");
    if (is_ungrouped) {
        if (sorted_n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
            throw NotImplementedException("Ordered aggregate exceeds signed row-id capacity");
        DeviceColumn pick_idx = MakeConstantColumnOnGpu(Value::INTEGER(pick_last ? static_cast<int32_t>(sorted_n - 1ULL) : 0),
                                                        LogicalType::INTEGER, 1ULL, state.device_id);
        DeviceColumn one = GatherColumn(sorted_val, pick_idx.data.As<int32_t>(), 1ULL, false, state.device_id);
        return (one.logical_type != ba.return_type) ? CastColumnOnGpu(state, one, ba.return_type) : std::move(one);
    }

    DeviceColumn sorted_gid = GatherColumn(gid_cur, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    DeviceColumn arange_i32 = MakeArangeI32(state, sorted_n);
    DeviceColumn win_idx = BatchedDenseGidAgg()
        .Add(pick_last ? TENZZA_AGG_OP_MAX : TENZZA_AGG_OP_MIN, &arange_i32, LogicalType::INTEGER, TENZZA_DTYPE_I32)
        .RunOne(state, sorted_gid, total_groups, false, pick_last ? "agg.ordered_arg_last_idx" : "agg.ordered_arg_first_idx");
    win_idx = CoalesceNullToNegOneI32(state, win_idx); EnsureFlatOnGpu(win_idx, state.device_id);
    DeviceColumn out = GatherColumn(sorted_val, win_idx.data.As<int32_t>(), total_groups, true, state.device_id);
    return (out.logical_type != ba.return_type) ? CastColumnOnGpu(state, out, ba.return_type) : std::move(out);
}

DeviceColumn RunOrderedModeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                 const DeviceColumn &dense_gid, uint64_t total_groups,
                                 bool is_ungrouped, const BoundAggregateExpression &ba) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasAggMultiQuantileMode()) throw NotImplementedException("tenzza_agg_multi_quantile_mode_eval unavailable");
    if (ba.children.empty() || !ba.children[0]) throw InternalException("Ordered MODE missing value child expression");
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL)
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    if (ba.IsDistinct()) {
        std::vector<CreateSortKeyItem> items; items.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            items.push_back(CreateSortKeyItem(ob.expression.get(), ob.type == OrderType::DESCENDING,
                                              ob.null_order == OrderByNullType::NULLS_FIRST));
        }
        return RunOrderedArgPickOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba, items, false, false, false);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    std::vector<DeviceColumn> ord_cols; std::vector<uint32_t> ord_flags;
    ord_cols.reserve(ba.order_bys->orders.size()); ord_flags.reserve(ba.order_bys->orders.size());
    for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
        const BoundOrderByNode &ob = ba.order_bys->orders[o];
        CheckNonBinaryCollationOrThrow(*ob.expression);
        ord_cols.push_back(EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::PROJECTION));
        ord_flags.push_back(EncodeOrderFlags(ob.type, ob.null_order));
    }

    DeviceColumn gid_cur = ShareColumn(dense_gid); uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> all_cols; all_cols.reserve(2u + ord_cols.size());
    all_cols.push_back(&gid_cur); all_cols.push_back(&val_col);
    for (size_t k = 0u; k < ord_cols.size(); ++k) all_cols.push_back(&ord_cols[k]);
    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), all_cols, cur_rows);
    if (cur_rows == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    DeviceBuffer d_perm; uint64_t sorted_n = 0ULL;
    BuildOrderSortPerm(state, nullptr, ord_cols, ord_flags, cur_rows, d_perm, sorted_n);
    if (sorted_n == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    DeviceColumn sorted_val = GatherColumn(val_col, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    EnsureFlatIfRef(sorted_val, state.device_id);
    DeviceColumn sorted_gid_u32;
    if (!is_ungrouped) {
        sorted_gid_u32 = CastColumnOnGpu(state, GatherColumn(gid_cur, d_perm.As<int32_t>(), sorted_n, false, state.device_id),
                                         LogicalType::UINTEGER);
        EnsureFlatOnGpu(sorted_gid_u32, state.device_id);
    }
    const TenzzaColumnView val_view = sorted_val.MakeView();
    TenzzaMultiQuantileModeSpec mspec{};
    mspec.row_count = sorted_n; mspec.num_groups = total_groups;
    mspec.d_group_ids_or_null = is_ungrouped ? nullptr : sorted_gid_u32.data.As<uint32_t>();
    mspec.value_col = &val_view; mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_MODE);
    TenzzaColumnView raw_out{};
    DispatchAggMultiQuantileMode(mspec, raw_out, state.device_id);
    state.RecordVariant("agg.ordered_mode", "grouped_agg_multi_quantile_mode");
    state.RecordKernelLaunch(1ULL);
    DeviceColumn adopted = AdoptNativeNestedColumn(raw_out, ba.return_type, state.device_id, api.agg_free_nested_output);
    if (!ba.return_type.IsNested()) {
        TenzzaDType want_dt = adopted.dtype;
        if (TryMapLogicalTypeToBridgeDType(ba.return_type, want_dt) && adopted.dtype != want_dt)
            adopted = CastColumnOnGpu(state, adopted, ba.return_type);
        else adopted.logical_type = ba.return_type;
    }
    return adopted;
}

DeviceColumn RunNonDoubleMultiQuantileContOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                const DeviceColumn &dense_gid, uint64_t total_groups,
                                                bool is_ungrouped, const BoundAggregateExpression &ba) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt() || !api.HasAggStringList())
        throw NotImplementedException("GPU multi-point QUANTILE_CONT requires agg_eval_ext and agg_string_list_eval");
    std::vector<double> qs; bool q_desc = false; std::string fail_reason;
    if (!TryExtractMultiQuantileParams(ba, qs, q_desc, fail_reason) || qs.empty())
        throw NotImplementedException("Unsupported multi-point QUANTILE_CONT params: " + fail_reason);
    const LogicalType &child_ret = ListType::GetChildType(ba.return_type);
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL)
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    const LogicalTypeId vid = val_col.logical_type.id();
    if ((vid == LogicalTypeId::DATE || vid == LogicalTypeId::TIMESTAMP_SEC ||
         vid == LogicalTypeId::TIMESTAMP_MS || vid == LogicalTypeId::TIMESTAMP_NS) &&
        child_ret.id() == LogicalTypeId::TIMESTAMP) {
        val_col = CastColumnOnGpu(state, val_col, LogicalType::TIMESTAMP);
    }
    EnsureFlatForAgg(val_col, state.device_id);
    DeviceBuffer fmask; const uint64_t *fmask_ptr = EvalFilterBitmaskOpt(state, input, ba.filter.get(), fmask);

    const bool narrow_dec = (child_ret.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(child_ret) <= 18u);
    TenzzaDType kernel_dt = TENZZA_DTYPE_F64; LogicalType kernel_lt = LogicalType::DOUBLE;
    if (!narrow_dec) {
        if (!TryMapLogicalTypeToBridgeDType(child_ret, kernel_dt))
            throw NotImplementedException("Unsupported multi-point QUANTILE_CONT child type: " + child_ret.ToString());
        kernel_lt = child_ret;
    }

    std::vector<DeviceColumn> q_cols; q_cols.reserve(qs.size());
    for (size_t base = 0u; base < qs.size(); base += static_cast<size_t>(TENZZA_AGG_MAX_AGGS)) {
        const size_t chunk = std::min<size_t>(qs.size() - base, static_cast<size_t>(TENZZA_AGG_MAX_AGGS));
        BatchedDenseGidAgg b;
        for (size_t i = 0u; i < chunk; ++i) {
            TenzzaAggExtSpec es{}; es.quantile_q = qs[base + i]; es.quantile_desc = q_desc ? 1u : 0u;
            b.Add(TENZZA_AGG_OP_QUANTILE_CONT, &val_col, kernel_lt, kernel_dt, false, nullptr, fmask_ptr, &es);
        }
        std::vector<DeviceColumn> batch = b.Run(state, dense_gid, total_groups, is_ungrouped);
        for (size_t i = 0u; i < chunk; ++i)
            q_cols.push_back(narrow_dec ? TruncF64ToNarrowDecimal(state, batch[i], child_ret) : std::move(batch[i]));
    }

    DeviceColumn grp_u32 = CastColumnOnGpu(state, MakeArangeI32(state, total_groups), LogicalType::UINTEGER);
    EnsureFlatOnGpu(grp_u32, state.device_id);
    vector<LogicalType> ptypes{LogicalType::UINTEGER, LogicalType::INTEGER, child_ret};
    vector<ColumnBinding> pbinds{ColumnBinding(0, 0), ColumnBinding(0, 1), ColumnBinding(0, 2)};
    std::vector<DeviceTable> pieces; pieces.reserve(q_cols.size());
    for (size_t q = 0u; q < q_cols.size(); ++q) {
        DeviceTable pt; pt.row_count = total_groups; pt.device_id = state.device_id; pt.bindings = pbinds;
        pt.columns.push_back(ShareColumn(grp_u32));
        pt.columns.push_back(MakeConstantColumnOnGpu(Value::INTEGER(static_cast<int32_t>(q)), LogicalType::INTEGER, total_groups, state.device_id));
        pt.columns.push_back(std::move(q_cols[q]));
        pieces.push_back(std::move(pt));
    }
    DeviceTable stacked = ConcatDeviceTablesOnGpu(state, pieces, ptypes, pbinds);
    for (size_t c = 0u; c < 3u; ++c) EnsureFlatOnGpu(stacked.columns[c], state.device_id);

    const TenzzaColumnView ord_v = stacked.columns[1].MakeView(), val_v = stacked.columns[2].MakeView();
    TenzzaStringListAggSpec sspec{};
    sspec.row_count = stacked.row_count; sspec.num_groups = total_groups;
    sspec.d_group_ids_or_null = is_ungrouped ? nullptr : stacked.columns[0].data.As<uint32_t>();
    sspec.value_col = &val_v; sspec.num_order_cols = 1u; sspec.order_cols = &ord_v;
    sspec.order_flags[0] = EncodeSortFlags(false, false); sspec.is_list_output = 1u;
    TenzzaColumnView raw_list{};
    DispatchAggStringList(sspec, raw_list, state.device_id);
    state.RecordVariant("agg.multi_quantile_cont_typed", "grouped_agg_ext");
    state.RecordKernelLaunch(1ULL);
    return AdoptNativeNestedColumn(raw_list, ba.return_type, state.device_id, api.agg_free_nested_output);
}

} // namespace

bool TryMatchCreateSortKeyArg(const Expression &expr, std::vector<CreateSortKeyItem> &out_items) {
    out_items.clear();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (CanonicalFuncName(fn) != "create_sort_key" || fn.children.size() < 2u || (fn.children.size() & 1u) != 0u) return false;
    const size_t num_keys = fn.children.size() / 2u;
    if (num_keys + 1u > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) return false;
    out_items.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression *ke = fn.children[2u * k].get(), *me = fn.children[2u * k + 1u].get();
        if (!ke || !me || !ResolveColumnType(ke->return_type).Supported() ||
            me->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT || me->return_type.id() != LogicalTypeId::VARCHAR) {
            out_items.clear(); return false;
        }
        const BoundConstantExpression &mc = me->Cast<BoundConstantExpression>();
        if (mc.value.IsNull()) { out_items.clear(); return false; }
        OrderModifiers mods(OrderType::ASCENDING, OrderByNullType::NULLS_LAST);
        try { mods = OrderModifiers::Parse(StringValue::Get(mc.value)); } catch (...) { out_items.clear(); return false; }
        out_items.push_back(CreateSortKeyItem(ke, mods.order_type == OrderType::DESCENDING, mods.null_type == OrderByNullType::NULLS_FIRST));
    }
    return !out_items.empty();
}

bool IsSupportedHllInputType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::SQLNULL: case LogicalTypeId::BOOLEAN: case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT: case LogicalTypeId::INTEGER: case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT: case LogicalTypeId::USMALLINT: case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT: case LogicalTypeId::HUGEINT: case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE: case LogicalTypeId::DECIMAL: case LogicalTypeId::DATE:
    case LogicalTypeId::TIME: case LogicalTypeId::TIMESTAMP: case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS: case LogicalTypeId::TIMESTAMP_NS: case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIME_TZ: case LogicalTypeId::INTERVAL: case LogicalTypeId::BLOB:
    case LogicalTypeId::UUID: return true;
    case LogicalTypeId::VARCHAR: return StringType::GetCollation(type).empty();
    default: return false;
    }
}

bool IsNonDoubleMultiQuantileCont(const BoundAggregateExpression &ba) {
    if (CanonicalFuncName(ba) != "quantile_cont" || ba.return_type.id() != LogicalTypeId::LIST ||
        ba.children.empty() || !ba.children[0]) return false;
    const LogicalTypeId cid = ListType::GetChildType(ba.return_type).id(), in_id = ba.children[0]->return_type.id();
    return cid != LogicalTypeId::DOUBLE || in_id == LogicalTypeId::DECIMAL || in_id == LogicalTypeId::DATE ||
           in_id == LogicalTypeId::TIMESTAMP || in_id == LogicalTypeId::TIMESTAMP_SEC ||
           in_id == LogicalTypeId::TIMESTAMP_MS || in_id == LogicalTypeId::TIMESTAMP_NS ||
           in_id == LogicalTypeId::TIMESTAMP_TZ || in_id == LogicalTypeId::TIME ||
           in_id == LogicalTypeId::FLOAT || in_id == LogicalTypeId::HUGEINT;
}

bool IsZeroOnEmptyAggregate(const BoundAggregateExpression &ba) {
    const std::string l = CanonicalFuncName(ba);
    return l == "count" || l == "count_star" || l == "approx_count_distinct" || l == "hll" ||
           l == "entropy" || l == "regr_count";
}

DeviceColumn MakeEmptyAggDefaultColumnOnGpu(ExecRuntimeState &state, const BoundAggregateExpression &ba, uint64_t row_count) {
    const std::string l = CanonicalFuncName(ba);
    if (l == "count" || l == "count_star" || l == "approx_count_distinct" || l == "hll")
        return MakeConstantColumnOnGpu(Value::BIGINT(0LL), ba.return_type, row_count, state.device_id);
    if (l == "regr_count") return MakeConstantColumnOnGpu(Value::UINTEGER(0u), ba.return_type, row_count, state.device_id);
    if (l == "entropy") return MakeConstantColumnOnGpu(Value::DOUBLE(0.0), ba.return_type, row_count, state.device_id);
    return MakeAllNullColumnOnGpu(ba.return_type, row_count, state.device_id);
}

bool IsHllExtAggregate(const BoundAggregateExpression &ba) {
    if (IsRelationalExtAggregate(ba)) return true;
    const std::string l = CanonicalFuncName(ba);
    if (l == "approx_count_distinct" || l == "hll") return true;
    if (l == "product" || l == "entropy") return !ba.IsDistinct();
    if (IsArgMinMaxName(l) && ba.children.size() == 2u && ba.children[1]) {
        std::vector<CreateSortKeyItem> items;
        if (TryMatchCreateSortKeyArg(*ba.children[1], items)) return true;
    }
    if (IsOrderedPickName(l) && ba.order_bys && !ba.order_bys->orders.empty()) return true;
    if (!ba.IsDistinct() && l == "mode" && ba.order_bys && !ba.order_bys->orders.empty()) return true;
    return !ba.IsDistinct() && IsNonDoubleMultiQuantileCont(ba);
}

bool TryExecuteFastNativeHllExtNode(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table,
                                    DeviceTable *precomputed_input_or_null) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (node.has_grouping_sets || node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS) ||
        node.expressions.empty() || node.expressions.size() > static_cast<size_t>(TENZZA_AGG_MAX_AGGS) ||
        !api.HasGroupedAggExt()) return false;
    for (size_t g = 0u; g < node.groups.size(); ++g) {
        if (!node.groups[g]) return false;
        const LogicalType &gt = node.groups[g]->return_type;
        if (gt.IsNested() || gt.id() == LogicalTypeId::INTERVAL || gt.id() == LogicalTypeId::TIME_TZ) return false;
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string l = CanonicalFuncName(ba);
        const bool is_hll = (l == "approx_count_distinct" || l == "hll"), is_pe = (l == "product" || l == "entropy");
        if ((!is_hll && !is_pe) || (is_pe && ba.IsDistinct()) || ba.children.size() != 1u || !ba.children[0] ||
            ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) return false;
    }

    CheckQueryCancelled(state.exec_ctx.client);
    DeviceTable input = precomputed_input_or_null ? std::move(*precomputed_input_or_null) : ExecuteExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input); EnsureCompactedOnGpu(input, state.device_id);

    const size_t K = node.groups.size(), A = node.expressions.size();
    if (input.row_count == 0ULL) {
        if (K > 0u) { out_table = MakeEmptySchemaTable(node.output_types, node.output_bindings, state.device_id); return true; }
        out_table = DeviceTable(); out_table.row_count = 1ULL; out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings; out_table.columns.reserve(A);
        for (size_t a = 0u; a < A; ++a)
            out_table.columns.push_back(MakeEmptyAggDefaultColumnOnGpu(state, node.expressions[a]->Cast<BoundAggregateExpression>(), 1ULL));
        return true;
    }

    std::vector<DeviceColumn> owned_cols; std::vector<TenzzaColumnView> work_views;
    owned_cols.reserve(K + A); work_views.reserve(K + A);
    std::vector<TenzzaAggKeySpec> key_specs(K);
    std::vector<LogicalType> key_types; std::vector<TenzzaDType> key_dtypes; std::vector<uint64_t> key_vcaps(K, 0ULL);
    for (size_t k = 0u; k < K; ++k) {
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
        DeviceColumn kc = EvaluateExprOnGpu(state, input, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY);
        EnsureFlatForAgg(kc, state.device_id);
        if (kc.dtype == TENZZA_DTYPE_VARCHAR) { EnsureFlatIfRef(kc, state.device_id); key_vcaps[k] = std::max<uint64_t>(256ULL, kc.data.SizeBytes()); }
        key_types.push_back(kc.logical_type); key_dtypes.push_back(kc.dtype);
        key_specs[k] = TenzzaAggKeySpec{}; key_specs[k].col_idx = static_cast<uint32_t>(owned_cols.size());
        owned_cols.push_back(std::move(kc)); work_views.push_back(owned_cols.back().MakeViewAllowIndexed());
    }

    std::vector<TenzzaAggSpec> agg_specs(A); std::vector<TenzzaAggExtSpec> ext_specs(A);
    std::vector<DeviceBuffer> filter_bufs(A);
    std::vector<LogicalType> out_agg_types; std::vector<TenzzaDType> out_agg_dtypes;
    for (size_t a = 0u; a < A; ++a) {
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string l = CanonicalFuncName(ba);
        CheckNonBinaryCollationOrThrow(*ba.children[0]);
        DeviceColumn vc = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        agg_specs[a] = TenzzaAggSpec{}; ext_specs[a] = TenzzaAggExtSpec{};
        if (l == "approx_count_distinct" || l == "hll") {
            vc = PrepareHllInputColumn(state, vc); agg_specs[a].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_APPROX_COUNT_DISTINCT);
            out_agg_dtypes.push_back(TENZZA_DTYPE_I64);
        } else if (l == "product") {
            if (vc.logical_type.id() != LogicalTypeId::DOUBLE) vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE);
            agg_specs[a].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_PRODUCT); out_agg_dtypes.push_back(TENZZA_DTYPE_F64);
        } else {
            vc = PrepareKeyColForExtAgg(state, vc, true); agg_specs[a].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_ENTROPY);
            out_agg_dtypes.push_back(TENZZA_DTYPE_F64);
        }
        out_agg_types.push_back(ba.return_type);
        EnsureFlatForAgg(vc, state.device_id);
        agg_specs[a].value_col_idx = static_cast<uint32_t>(owned_cols.size());
        if (const uint64_t *fm = EvalFilterBitmaskOpt(state, input, ba.filter.get(), filter_bufs[a])) {
            agg_specs[a].has_filter_mask = 1u; agg_specs[a].d_filter_bitmask_or_null = fm;
        }
        owned_cols.push_back(std::move(vc)); work_views.push_back(owned_cols.back().MakeViewAllowIndexed());
    }

    TenzzaTableDesc tdesc{}; tdesc.num_cols = static_cast<uint32_t>(work_views.size()); tdesc.row_count = input.row_count; tdesc.cols = work_views.data();
    TenzzaAggPlanDesc plan{}; plan.variant_hint = TENZZA_AGG_VARIANT_AUTO; plan.num_keys = static_cast<uint32_t>(K);
    plan.num_aggs = static_cast<uint32_t>(A); plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.ndv_hint = node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL;
    plan.keys = (K > 0u) ? key_specs.data() : nullptr; plan.aggs = agg_specs.data();

    uint64_t cap = (K == 0u) ? 1ULL : std::max<uint64_t>(1ULL, std::min<uint64_t>(input.row_count,
        (node.has_estimated_cardinality && node.estimated_cardinality > 65536ULL) ? node.estimated_cardinality : 65536ULL));
    for (int att = 0; att < 12; ++att) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::vector<DeviceColumn> out_keys, out_aggs;
        std::vector<TenzzaColumnView> okv(K), oav(A);
        for (size_t k = 0u; k < K; ++k) { out_keys.push_back(AllocateDeviceColumn(key_types[k], key_dtypes[k], cap, key_vcaps[k], true, state.device_id)); okv[k] = out_keys.back().MakeMutableView(); }
        for (size_t a = 0u; a < A; ++a) { out_aggs.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a], cap, 0ULL, true, state.device_id)); oav[a] = out_aggs.back().MakeMutableView(); }
        TenzzaAggResultDesc res{}; res.capacity_groups = cap; res.out_key_cols = (K > 0u) ? okv.data() : nullptr; res.out_agg_cols = oav.data();
        const int32_t rc = api.agg_eval_ext(&tdesc, &plan, ext_specs.data(), &res, state.device_id);
        if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            bool grew = false;
            if (res.out_num_groups > cap) { cap = res.out_num_groups; grew = true; }
            for (size_t k = 0u; k < K; ++k) if (key_dtypes[k] == TENZZA_DTYPE_VARCHAR && okv[k].byte_count > key_vcaps[k]) { key_vcaps[k] = okv[k].byte_count; grew = true; }
            if (!grew && cap < input.row_count) { cap = std::min<uint64_t>(input.row_count, cap * 4ULL); grew = true; }
            if (grew) continue;
        }
        if (rc == TENZZA_AGG_ERR_OVERFLOW) throw OutOfRangeException("GPU fast HLL/PRODUCT/ENTROPY agg out of range");
        if (rc != TENZZA_AGG_OK) throw NotImplementedException("GPU fast HLL/PRODUCT/ENTROPY agg failed (status=" + std::to_string(rc) + ")");
        state.RecordVariant("agg.hll_ext_fast", "grouped_agg_ext"); state.RecordKernelLaunch(1ULL);
        out_table = DeviceTable(); out_table.row_count = res.out_num_groups; out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings; out_table.columns.reserve(K + A);
        for (size_t k = 0u; k < K; ++k) {
            out_keys[k].row_count = res.out_num_groups; out_keys[k].has_nulls = (okv[k].has_nulls != 0u);
            if (key_dtypes[k] == TENZZA_DTYPE_VARCHAR) out_keys[k].byte_count = okv[k].byte_count;
            out_table.columns.push_back(std::move(out_keys[k]));
        }
        for (size_t a = 0u; a < A; ++a) { out_aggs[a].row_count = res.out_num_groups; out_aggs[a].has_nulls = (oav[a].has_nulls != 0u); out_table.columns.push_back(std::move(out_aggs[a])); }
        return true;
    }
    throw NotImplementedException("GPU fast HLL/PRODUCT/ENTROPY agg exceeded resize attempts");
}

DeviceColumn RunSingleHllExtAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     const DeviceColumn &dense_gid, uint64_t total_groups,
                                     bool is_ungrouped, const BoundAggregateExpression &ba) {
    if (IsRelationalExtAggregate(ba))
        return RunSingleRelationalExtAggOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    const std::string l = CanonicalFuncName(ba);

    // 1-3. Single-child scalar extended ops: HLL / PRODUCT / ENTROPY.
    if (l == "approx_count_distinct" || l == "hll" || l == "product" || l == "entropy") {
        if (ba.children.size() != 1u || !ba.children[0]) throw InternalException(l + " requires exactly 1 child");
        if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL)
            return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
        CheckNonBinaryCollationOrThrow(*ba.children[0]);
        DeviceColumn v = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        TenzzaAggOpKind op = TENZZA_AGG_OP_ENTROPY; TenzzaDType odt = TENZZA_DTYPE_F64; bool zf = true; const char *tag = "agg.entropy";
        if (l == "approx_count_distinct" || l == "hll") {
            v = PrepareHllInputColumn(state, v); op = TENZZA_AGG_OP_APPROX_COUNT_DISTINCT; odt = TENZZA_DTYPE_I64; tag = "agg.hll";
        } else if (l == "product") {
            if (v.logical_type.id() != LogicalTypeId::DOUBLE) v = CastColumnOnGpu(state, v, LogicalType::DOUBLE);
            op = TENZZA_AGG_OP_PRODUCT; zf = false; tag = "agg.product";
        } else {
            v = PrepareKeyColForExtAgg(state, v, true);
        }
        DeviceBuffer fmask; const uint64_t *fmask_ptr = EvalFilterBitmaskOpt(state, input, ba.filter.get(), fmask);
        return BatchedDenseGidAgg().Add(op, &v, ba.return_type, odt, zf, nullptr, fmask_ptr)
            .RunOne(state, dense_gid, total_groups, is_ungrouped, tag);
    }
    if (IsArgMinMaxName(l) && ba.children.size() == 2u && ba.children[1]) {
        std::vector<CreateSortKeyItem> items;
        if (TryMatchCreateSortKeyArg(*ba.children[1], items)) {
            const bool is_max = (l == "arg_max" || l == "argmax" || l == "max_by" || l == "arg_max_null");
            const bool keep_null = (l == "arg_min_null" || l == "arg_max_null");
            return RunOrderedArgPickOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba, items, is_max, false, keep_null);
        }
    }
    if (IsOrderedPickName(l) && ba.order_bys && !ba.order_bys->orders.empty()) {
        std::vector<CreateSortKeyItem> items; items.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            items.push_back(CreateSortKeyItem(ob.expression.get(), ob.type == OrderType::DESCENDING,
                                              ob.null_order == OrderByNullType::NULLS_FIRST));
        }
        return RunOrderedArgPickOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba, items, false, l == "last", l != "any_value");
    }
    if (l == "mode" && ba.order_bys && !ba.order_bys->orders.empty())
        return RunOrderedModeOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    if (IsNonDoubleMultiQuantileCont(ba))
        return RunNonDoubleMultiQuantileContOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    throw NotImplementedException("Unsupported HLL/extended aggregate: " + ba.function.name);
}

} // namespace tenzza
} // namespace duckdb
