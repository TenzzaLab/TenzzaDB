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
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_agg_stats_regr.hpp"
#include "executor/ops_m4_general.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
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

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

// ============================================================================
// 4d. Top-K LIST Aggregates: MIN(x, k) / MAX(x, k) / ARG_MIN(v, o, k) / ARG_MAX(v, o, k)
// ============================================================================

DeviceColumn PrepareSortColRel(ExecRuntimeState &state, const DeviceColumn &raw) {
    if (raw.IsNativeNested()) {
        return EncodeNativeNestedSortKeyOnGpu(raw, state.device_id);
    }
    if (raw.logical_type.id() == LogicalTypeId::INTERVAL ||
        raw.logical_type.id() == LogicalTypeId::TIME_TZ) {
        return MakeTemporalComparisonKey(state, raw);
    }
    DeviceColumn out = ShareColumn(raw);
    if (out.IsStoreRef() || out.IsTransientDict()) {
        EnsureFlatOnGpu(out, state.device_id);
    }
    return out;
}

DeviceColumn RunTopKListAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                 const DeviceColumn &dense_gid, uint64_t total_groups,
                                 bool is_ungrouped, const BoundAggregateExpression &ba,
                                 const std::string &lname) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasAggStringList()) {
        throw NotImplementedException("tenzza_agg_string_list_eval unavailable for top-k LIST agg");
    }

    const bool is_minmax = (lname == "min" || lname == "max");
    const bool is_max = (lname == "max" || lname == "arg_max" || lname == "argmax" ||
                         lname == "max_by" || lname == "arg_max_null");
    const bool allow_null_val = (lname == "arg_min_null" || lname == "arg_max_null");
    const size_t k_arg_idx = is_minmax ? 1u : 2u;
    if (ba.children.size() <= k_arg_idx || !ba.children[0] || !ba.children[k_arg_idx]) {
        throw InternalException(lname + " top-k LIST aggregate missing required arguments");
    }

    // Evaluate constant k (or foldable scalar k) and enforce exact DuckDB 1.3.0 validation.
    Value kv;
    if (!ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *ba.children[k_arg_idx], kv)) {
        throw NotImplementedException(lname + " top-k requires constant/scalar k on GPU");
    }
    if (kv.IsNull()) {
        throw InvalidInputException("Invalid Input Error: NULL k is not supported for " + lname);
    }
    const int64_t k_val = kv.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
    if (k_val <= 0LL) {
        throw InvalidInputException("Invalid Input Error: k must be greater than 0");
    }
    if (k_val >= 1000000LL) {
        throw InvalidInputException("Invalid Input Error: k must be less than 1000000");
    }

    if (input.row_count == 0ULL ||
        (!allow_null_val && ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) ||
        (!is_minmax && ba.children[1]->return_type.id() == LogicalTypeId::SQLNULL)) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    DeviceColumn key_col = is_minmax
                               ? ShareColumn(val_col)
                               : EvaluateExprOnGpu(state, input, *ba.children[1],
                                                   ExprLoweringSite::AGG_INPUT);
    if (!is_minmax) {
        CheckNonBinaryCollationOrThrow(*ba.children[1]);
    }
    if (!val_col.IsNativeNested() && (val_col.IsStoreRef() || val_col.IsTransientDict())) {
        EnsureFlatOnGpu(val_col, state.device_id);
    }
    if (!key_col.IsNativeNested() && (key_col.IsStoreRef() || key_col.IsTransientDict())) {
        EnsureFlatOnGpu(key_col, state.device_id);
    }

    // Evaluate optional ORDER BY expressions before compaction so FILTER/NULLs stay aligned.
    std::vector<DeviceColumn> extra_ords;
    std::vector<uint32_t> extra_flags;
    if (ba.order_bys) {
        extra_ords.reserve(ba.order_bys->orders.size());
        extra_flags.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            CheckNonBinaryCollationOrThrow(*ob.expression);
            extra_ords.push_back(
                EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::AGG_INPUT));
            extra_flags.push_back(EncodeRelSortFlags(
                ob.type == OrderType::DESCENDING, ob.null_order == OrderByNullType::NULLS_FIRST));
        }
    }

    DeviceColumn gid_cur = ShareColumn(dense_gid);
    EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur);
    cols.push_back(&val_col);
    if (!is_minmax) {
        cols.push_back(&key_col);
    }
    for (size_t o = 0u; o < extra_ords.size(); ++o) {
        cols.push_back(&extra_ords[o]);
    }

    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        CompactColumnsByMaskRel(state, fcol, cols, cur_rows);
    }
    if (is_minmax) {
        CompactColumnsByNotNullRel(state, val_col, cols, cur_rows);
        key_col = ShareColumn(val_col);
    } else {
        if (!allow_null_val) {
            CompactColumnsByNotNullRel(state, val_col, cols, cur_rows);
        }
        CompactColumnsByNotNullRel(state, key_col, cols, cur_rows);
    }
    if (cur_rows == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    // Sort by (dense_gid ASC, key_col ASC/DESC, [explicit order_bys...]) with stable tiebreak.
    std::vector<DeviceColumn> sort_cols;
    std::vector<uint32_t> sort_flags;
    if (!is_ungrouped) {
        sort_cols.push_back(ShareColumn(gid_cur));
        sort_flags.push_back(EncodeRelSortFlags(false, false));
    }
    sort_cols.push_back(PrepareSortColRel(state, key_col));
    sort_flags.push_back(EncodeRelSortFlags(is_max, false));
    for (size_t o = 0u; o < extra_ords.size(); ++o) {
        sort_cols.push_back(PrepareSortColRel(state, extra_ords[o]));
        sort_flags.push_back(extra_flags[o]);
    }
    if (sort_cols.size() > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
        DeviceColumn ranked = RankCompositeKeys(state, sort_cols, sort_flags);
        sort_cols.clear(); sort_flags.clear();
        sort_cols.push_back(std::move(ranked));
        sort_flags.push_back(EncodeRelSortFlags(false, false));
    }
    std::vector<TenzzaColumnView> sviews;
    std::vector<TenzzaSortKeySpec> sspecs(sort_cols.size());
    sviews.reserve(sort_cols.size());
    for (size_t i = 0u; i < sort_cols.size(); ++i) {
        sviews.push_back(sort_cols[i].MakeView());
        std::memset(&sspecs[i], 0, sizeof(TenzzaSortKeySpec));
        sspecs[i].col_idx = static_cast<uint32_t>(i);
        sspecs[i].order_flags = sort_flags[i];
    }
    TenzzaTableDesc stbl;
    std::memset(&stbl, 0, sizeof(stbl));
    stbl.num_cols = static_cast<uint32_t>(sviews.size());
    stbl.row_count = cur_rows;
    stbl.cols = sviews.data();

    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(sspecs.size());
    splan.stable_tiebreak = 1u;
    splan.keys = sspecs.data();

    DeviceBuffer d_perm(cur_rows * sizeof(uint32_t), state.device_id);
    uint64_t sorted_n = 0ULL;
    DispatchSortMultiKey(stbl, splan, d_perm.As<uint32_t>(), &sorted_n, state.device_id);
    state.RecordKernelLaunch(1ULL);

    DeviceColumn s_val =
        GatherColumn(val_col, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    DeviceColumn s_gid;
    DeviceColumn rank_i32;
    if (is_ungrouped) {
        const uint64_t keep_n = std::min<uint64_t>(sorted_n, static_cast<uint64_t>(k_val));
        DeviceColumn ar = MakeArangeI32ColRel(state, keep_n);
        s_val = GatherColumn(s_val, ar.data.As<int32_t>(), keep_n, false, state.device_id);
        rank_i32 = std::move(ar);
    } else {
        s_gid = GatherColumn(gid_cur, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
        EnsureFlatOnGpu(s_gid, state.device_id);
        s_gid.has_nulls = false;
        // Per-group 0-based rank via rle_unique(s_gid) + exclusive_prefix_sum + repeat_interleave.
        DeviceColumn ukeys = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, sorted_n,
                                                  0ULL, false, state.device_id);
        DeviceBuffer d_lens(sorted_n * sizeof(uint32_t), state.device_id);
        uint64_t num_runs = 0ULL;
        TenzzaColumnView sg_v = s_gid.MakeView();
        TenzzaColumnView uk_v = ukeys.MakeMutableView();
        CheckPrimStatus(
            papi.rle_unique(&sg_v, &uk_v, d_lens.As<uint32_t>(), &num_runs, state.device_id),
            "TopKList:rle_unique");
        state.RecordKernelLaunch(1ULL);

        DeviceColumn lens_i32;
        lens_i32.logical_type = LogicalType::INTEGER;
        lens_i32.dtype = TENZZA_DTYPE_I32;
        lens_i32.row_count = num_runs;
        lens_i32.byte_count = num_runs * sizeof(int32_t);
        lens_i32.has_nulls = false;
        lens_i32.device_id = state.device_id;
        lens_i32.data = std::move(d_lens);

        DeviceColumn starts = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, num_runs,
                                                   0ULL, false, state.device_id);
        TenzzaColumnView lv = lens_i32.MakeView();
        TenzzaColumnView sv = starts.MakeMutableView();
        CheckPrimStatus(papi.prefix_sum(&lv, nullptr, /*exclusive=*/1u, &sv, state.device_id),
                        "TopKList:starts");
        DeviceColumn grp_start = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32,
                                                      sorted_n, 0ULL, false, state.device_id);
        TenzzaColumnView sv_r = starts.MakeView();
        TenzzaColumnView gs_v = grp_start.MakeMutableView();
        CheckPrimStatus(
            papi.repeat_interleave(&sv_r, lens_i32.data.As<uint32_t>(), sorted_n, &gs_v,
                                   state.device_id),
            "TopKList:rep_start");
        state.RecordKernelLaunch(2ULL);

        DeviceColumn ar = MakeArangeI32ColRel(state, sorted_n);
        TenzzaExprProgramDesc subp;
        std::memset(&subp, 0, sizeof(subp));
        subp.num_instructions = 3u;
        subp.output_reg = 2u;
        subp.output_dtype = TENZZA_DTYPE_I32;
        subp.num_inputs = 2u;
        subp.max_live_regs = 3u;
        InitRelExprInstr(subp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        InitRelExprInstr(subp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
        InitRelExprInstr(subp.instructions[2], TENZZA_EOP_SUBTRACT, 2u, 0u, 1u, TENZZA_DTYPE_I32);
        std::vector<const DeviceColumn *> sins;
        sins.push_back(&ar);
        sins.push_back(&grp_start);
        rank_i32 = RunCompiledProgramOnGpu(state, subp, sins, LogicalType::INTEGER);

        // Filter to rank_i32 < k_val.
        TenzzaExprProgramDesc kp;
        std::memset(&kp, 0, sizeof(kp));
        kp.num_instructions = 3u;
        kp.output_reg = 2u;
        kp.output_dtype = TENZZA_DTYPE_BOOL;
        kp.num_inputs = 1u;
        kp.max_live_regs = 3u;
        InitRelExprInstr(kp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        InitRelExprInstr(kp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I32, k_val);
        InitRelExprInstr(kp.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
        DeviceColumn keep_mask = RunCompiledProgramOnGpu(
            state, kp, std::vector<const DeviceColumn *>(1u, &rank_i32), LogicalType::BOOLEAN);
        std::vector<DeviceColumn *> kcols;
        kcols.push_back(&s_gid);
        kcols.push_back(&s_val);
        kcols.push_back(&rank_i32);
        uint64_t kept = sorted_n;
        CompactColumnsByMaskRel(state, keep_mask, kcols, kept);
        if (kept == 0ULL) {
            return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
        }
    }

    const LogicalType &child_ret = ListType::GetChildType(ba.return_type);
    if (s_val.logical_type != child_ret) {
        s_val = CastColumnOnGpu(state, s_val, child_ret);
    }
    EnsureFlatOnGpu(s_val, state.device_id);
    EnsureFlatOnGpu(rank_i32, state.device_id);

    DeviceColumn gid_u32;
    if (!is_ungrouped) {
        gid_u32 = CastColumnOnGpu(state, s_gid, LogicalType::UINTEGER);
        EnsureFlatOnGpu(gid_u32, state.device_id);
    }

    const TenzzaColumnView ord_v = rank_i32.MakeView();
    const TenzzaColumnView val_v = s_val.MakeView();
    TenzzaStringListAggSpec sspec;
    std::memset(&sspec, 0, sizeof(sspec));
    sspec.row_count = s_val.row_count;
    sspec.num_groups = total_groups;
    sspec.d_group_ids_or_null = is_ungrouped ? nullptr : gid_u32.data.As<uint32_t>();
    sspec.value_col = &val_v;
    sspec.num_order_cols = 1u;
    sspec.order_cols = &ord_v;
    sspec.order_flags[0] = EncodeRelSortFlags(false, false);
    sspec.is_distinct = 0u;
    sspec.is_list_output = 1u;
    sspec.preserve_null_elements = allow_null_val ? 1u : 0u;

    TenzzaColumnView raw_list;
    std::memset(&raw_list, 0, sizeof(raw_list));
    DispatchAggStringList(sspec, raw_list, state.device_id);
    state.RecordVariant("agg.topk_list_gpu", "grouped_agg_string_list");
    state.RecordKernelLaunch(1ULL);
    return AdoptNativeNestedColumn(raw_list, ba.return_type, state.device_id,
                                   api.agg_free_nested_output);
}

// ============================================================================
// 4e. 2-Arg ARG_MIN/ARG_MAX(v, o ORDER BY ...): sort by (gid, o, order_bys...) + pick first!
// ============================================================================

DeviceColumn RunOrderedArgMinMaxOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const DeviceColumn &dense_gid, uint64_t total_groups,
                                      bool is_ungrouped, const BoundAggregateExpression &ba,
                                      const std::string &lname) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const bool is_max = (lname == "arg_max" || lname == "argmax" || lname == "max_by" ||
                         lname == "arg_max_null");
    const bool allow_null_val = (lname == "arg_min_null" || lname == "arg_max_null");
    if (ba.children.size() != 2u || !ba.children[0] || !ba.children[1]) {
        throw InternalException(lname + " with ORDER BY requires 2 child expressions");
    }
    if (input.row_count == 0ULL ||
        (!allow_null_val && ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) ||
        ba.children[1]->return_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    CheckNonBinaryCollationOrThrow(*ba.children[1]);
    DeviceColumn val_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    DeviceColumn arg_ord =
        EvaluateExprOnGpu(state, input, *ba.children[1], ExprLoweringSite::AGG_INPUT);

    std::vector<DeviceColumn> extra_ords;
    std::vector<uint32_t> extra_flags;
    if (ba.order_bys) {
        extra_ords.reserve(ba.order_bys->orders.size());
        extra_flags.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            CheckNonBinaryCollationOrThrow(*ob.expression);
            extra_ords.push_back(
                EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::AGG_INPUT));
            extra_flags.push_back(EncodeRelSortFlags(
                ob.type == OrderType::DESCENDING, ob.null_order == OrderByNullType::NULLS_FIRST));
        }
    }

    DeviceColumn gid_cur = ShareColumn(dense_gid);
    EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur);
    cols.push_back(&val_col);
    cols.push_back(&arg_ord);
    for (size_t o = 0u; o < extra_ords.size(); ++o) {
        cols.push_back(&extra_ords[o]);
    }

    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        CompactColumnsByMaskRel(state, fcol, cols, cur_rows);
    }
    if (!allow_null_val) {
        CompactColumnsByNotNullRel(state, val_col, cols, cur_rows);
    }
    CompactColumnsByNotNullRel(state, arg_ord, cols, cur_rows);
    if (cur_rows == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    std::vector<DeviceColumn> sort_cols;
    std::vector<uint32_t> sort_flags;
    if (!is_ungrouped) {
        sort_cols.push_back(ShareColumn(gid_cur));
        sort_flags.push_back(EncodeRelSortFlags(false, false));
    }
    sort_cols.push_back(PrepareSortColRel(state, arg_ord));
    sort_flags.push_back(EncodeRelSortFlags(is_max, false));
    for (size_t o = 0u; o < extra_ords.size(); ++o) {
        sort_cols.push_back(PrepareSortColRel(state, extra_ords[o]));
        sort_flags.push_back(extra_flags[o]);
    }
    if (sort_cols.size() > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
        DeviceColumn ranked = RankCompositeKeys(state, sort_cols, sort_flags);
        sort_cols.clear(); sort_flags.clear();
        sort_cols.push_back(std::move(ranked));
        sort_flags.push_back(EncodeRelSortFlags(false, false));
    }
    std::vector<TenzzaColumnView> sviews;
    std::vector<TenzzaSortKeySpec> sspecs(sort_cols.size());
    sviews.reserve(sort_cols.size());
    for (size_t k = 0u; k < sort_cols.size(); ++k) {
        sviews.push_back(sort_cols[k].MakeView());
        std::memset(&sspecs[k], 0, sizeof(TenzzaSortKeySpec));
        sspecs[k].col_idx = static_cast<uint32_t>(k);
        sspecs[k].order_flags = sort_flags[k];
    }
    TenzzaTableDesc stbl;
    std::memset(&stbl, 0, sizeof(stbl));
    stbl.num_cols = static_cast<uint32_t>(sviews.size());
    stbl.row_count = cur_rows;
    stbl.cols = sviews.data();
    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(sspecs.size());
    splan.stable_tiebreak = 1u;
    splan.keys = sspecs.data();

    DeviceBuffer d_perm(cur_rows * sizeof(uint32_t), state.device_id);
    uint64_t sorted_n = 0ULL;
    DispatchSortMultiKey(stbl, splan, d_perm.As<uint32_t>(), &sorted_n, state.device_id);
    state.RecordKernelLaunch(1ULL);

    if (is_ungrouped) {
        DeviceColumn res =
            GatherColumn(val_col, d_perm.As<int32_t>(), 1ULL, false, state.device_id);
        if (res.logical_type != ba.return_type) {
            res = CastColumnOnGpu(state, res, ba.return_type);
        }
        state.RecordVariant("agg.ordered_arg_gpu", "grouped_agg_ext");
        return res;
    }

    DeviceColumn s_gid =
        GatherColumn(gid_cur, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    EnsureFlatOnGpu(s_gid, state.device_id);
    s_gid.has_nulls = false;
    DeviceColumn u_gid = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, sorted_n, 0ULL,
                                              false, state.device_id);
    DeviceBuffer d_lens(sorted_n * sizeof(uint32_t), state.device_id);
    uint64_t num_runs = 0ULL;
    TenzzaColumnView sg_v = s_gid.MakeView();
    TenzzaColumnView ug_v = u_gid.MakeMutableView();
    CheckPrimStatus(
        papi.rle_unique(&sg_v, &ug_v, d_lens.As<uint32_t>(), &num_runs, state.device_id),
        "OrderedArg:rle_unique");
    u_gid.row_count = num_runs;

    DeviceColumn lens_i32;
    lens_i32.logical_type = LogicalType::INTEGER;
    lens_i32.dtype = TENZZA_DTYPE_I32;
    lens_i32.row_count = num_runs;
    lens_i32.byte_count = num_runs * sizeof(int32_t);
    lens_i32.has_nulls = false;
    lens_i32.device_id = state.device_id;
    lens_i32.data = std::move(d_lens);
    DeviceColumn starts = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, num_runs,
                                               0ULL, false, state.device_id);
    TenzzaColumnView lv = lens_i32.MakeView();
    TenzzaColumnView sv = starts.MakeMutableView();
    CheckPrimStatus(papi.prefix_sum(&lv, nullptr, /*exclusive=*/1u, &sv, state.device_id),
                    "OrderedArg:starts");
    state.RecordKernelLaunch(2ULL);

    DeviceColumn perm_col;
    perm_col.logical_type = LogicalType::INTEGER;
    perm_col.dtype = TENZZA_DTYPE_I32;
    perm_col.row_count = sorted_n;
    perm_col.byte_count = sorted_n * sizeof(int32_t);
    perm_col.has_nulls = false;
    perm_col.device_id = state.device_id;
    perm_col.data = std::move(d_perm);

    DeviceColumn first_orig =
        GatherColumn(perm_col, starts.data.As<int32_t>(), num_runs, false, state.device_id);
    DeviceColumn sub_val =
        GatherColumn(val_col, first_orig.data.As<int32_t>(), num_runs, false, state.device_id);
    state.RecordVariant("agg.ordered_arg_gpu", "grouped_agg_ext");
    return AlignColumnByDenseGroupIdOnGpu(state, u_gid, sub_val, total_groups, ba.return_type,
                                          false);
}

// ============================================================================
// 4f. Descending Multi-Point QUANTILE_CONT / QUANTILE_DISC (batched + LIST pack)
// ============================================================================

DeviceColumn RunDescMultiQuantileOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                       const DeviceColumn &dense_gid, uint64_t total_groups,
                                       bool is_ungrouped, const BoundAggregateExpression &ba) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt() || !api.HasAggStringList()) {
        throw NotImplementedException("GPU descending multi-quantile requires agg_eval_ext");
    }
    std::vector<double> qs;
    bool q_desc = false;
    std::string fail_reason;
    if (!TryExtractMultiQuantileParams(ba, qs, q_desc, fail_reason) || qs.empty()) {
        throw NotImplementedException("Unsupported multi-quantile params: " + fail_reason);
    }
    const std::string lname = StringUtil::Lower(ba.function.name);
    const bool is_cont = (lname == "quantile_cont");
    const LogicalType &child_ret = ListType::GetChildType(ba.return_type);
    if (ba.children.empty() || !ba.children[0] ||
        ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL || input.row_count == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn val_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    if (is_cont && IsTemporalTypeCastToTsForQuantileCont(val_col.logical_type.id()) &&
        child_ret.id() == LogicalTypeId::TIMESTAMP) {
        val_col = CastColumnOnGpu(state, val_col, LogicalType::TIMESTAMP);
    }
    if (val_col.IsStoreRef() || val_col.IsTransientDict()) {
        EnsureFlatOnGpu(val_col, state.device_id);
    }
    DeviceColumn gid_cur = ShareColumn(dense_gid);
    EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur);
    cols.push_back(&val_col);
    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        CompactColumnsByMaskRel(state, fcol, cols, cur_rows);
    }
    if (cur_rows == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    const bool gather_iv_from_rank = (!is_cont && child_ret.id() == LogicalTypeId::INTERVAL);
    DeviceColumn sorted_iv_src;
    if (gather_iv_from_rank) {
        BuildNormalizedIntervalRankColumnOnGpu(state, val_col, sorted_iv_src, val_col);
    }

    const bool narrow_dec_trunc =
        (is_cont && child_ret.id() == LogicalTypeId::DECIMAL &&
         DecimalType::GetWidth(child_ret) <= 18u);
    TenzzaDType kernel_dt = TENZZA_DTYPE_F64;
    LogicalType kernel_ltype = LogicalType::DOUBLE;
    if (gather_iv_from_rank) {
        kernel_dt = TENZZA_DTYPE_I32;
        kernel_ltype = LogicalType::INTEGER;
    } else if (!narrow_dec_trunc) {
        if (!TryMapLogicalTypeToBridgeDType(child_ret, kernel_dt)) {
            throw NotImplementedException("Unsupported multi-quantile child type: " +
                                          child_ret.ToString());
        }
        kernel_ltype = child_ret;
    }

    // Collect non-NULL quantile positions (NaN sentinel encodes SQL NULL quantile entries).
    bool has_null_q = false;
    std::vector<size_t> valid_q_slots;
    valid_q_slots.reserve(qs.size());
    for (size_t i = 0u; i < qs.size(); ++i) {
        if (std::isnan(qs[i])) {
            has_null_q = true;
        } else {
            valid_q_slots.push_back(i);
        }
    }

    // Also compute per-group non-null value count when any quantile is NULL so empty groups
    // become SQL NULL lists while non-empty groups preserve NULL elements at NULL quantile slots.
    DeviceColumn grp_nonempty_mask;
    if (has_null_q) {
        TenzzaAggExtSpec ces;
        std::memset(&ces, 0, sizeof(ces));
        std::vector<DeviceColumn> cnts = RunBatchedScalarAggsByDenseGidRel(
            state, gid_cur, total_groups, is_ungrouped,
            std::vector<const DeviceColumn *>(1u, &val_col),
            std::vector<const DeviceColumn *>(1u, nullptr),
            std::vector<TenzzaAggOpKind>(1u, TENZZA_AGG_OP_COUNT),
            std::vector<TenzzaAggExtSpec>(1u, ces),
            std::vector<LogicalType>(1u, LogicalType::BIGINT),
            std::vector<TenzzaDType>(1u, TENZZA_DTYPE_I64),
            std::vector<bool>(1u, true));
        TenzzaExprProgramDesc gtp;
        std::memset(&gtp, 0, sizeof(gtp));
        gtp.num_instructions = 3u;
        gtp.output_reg = 2u;
        gtp.output_dtype = TENZZA_DTYPE_BOOL;
        gtp.num_inputs = 1u;
        gtp.max_live_regs = 3u;
        InitRelExprInstr(gtp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitRelExprInstr(gtp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitRelExprInstr(gtp.instructions[2], TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
        grp_nonempty_mask = RunCompiledProgramOnGpu(
            state, gtp, std::vector<const DeviceColumn *>(1u, &cnts[0]), LogicalType::BOOLEAN);
    }

    std::vector<DeviceColumn> q_cols(qs.size());
    for (size_t i = 0u; i < qs.size(); ++i) {
        if (std::isnan(qs[i])) {
            q_cols[i] = MakeAllNullColumnOnGpu(child_ret, total_groups, state.device_id);
        }
    }
    for (size_t base = 0u; base < valid_q_slots.size();
         base += static_cast<size_t>(TENZZA_AGG_MAX_AGGS)) {
        const size_t chunk = std::min<size_t>(valid_q_slots.size() - base,
                                              static_cast<size_t>(TENZZA_AGG_MAX_AGGS));
        std::vector<const DeviceColumn *> vals(chunk, &val_col);
        std::vector<const DeviceColumn *> ords(chunk, nullptr);
        std::vector<TenzzaAggOpKind> ops(
            chunk, is_cont ? TENZZA_AGG_OP_QUANTILE_CONT : TENZZA_AGG_OP_QUANTILE_DISC);
        std::vector<TenzzaAggExtSpec> exts(chunk);
        for (size_t i = 0u; i < chunk; ++i) {
            std::memset(&exts[i], 0, sizeof(TenzzaAggExtSpec));
            exts[i].quantile_q = qs[valid_q_slots[base + i]];
            exts[i].quantile_desc = q_desc ? 1u : 0u;
        }
        std::vector<LogicalType> otypes(chunk, kernel_ltype);
        std::vector<TenzzaDType> odts(chunk, kernel_dt);
        std::vector<bool> zf(chunk, false);
        std::vector<DeviceColumn> batch = RunBatchedScalarAggsByDenseGidRel(
            state, gid_cur, total_groups, is_ungrouped, vals, ords, ops, exts, otypes, odts, zf);
        for (size_t i = 0u; i < chunk; ++i) {
            DeviceColumn c = std::move(batch[i]);
            if (gather_iv_from_rank) {
                c = GatherIntervalFromRankOnGpu(state, sorted_iv_src, c);
            } else if (narrow_dec_trunc) {
                c = TruncF64ToNarrowDecimalOnGpu(state, c, child_ret);
            }
            q_cols[valid_q_slots[base + i]] = std::move(c);
        }
    }

    // Pack the Q aligned columns into LIST<child_ret>.
    DeviceColumn grp_i32 = MakeArangeI32ColRel(state, total_groups);
    DeviceColumn grp_u32 = CastColumnOnGpu(state, grp_i32, LogicalType::UINTEGER);
    EnsureFlatOnGpu(grp_u32, state.device_id);
    vector<LogicalType> ptypes;
    ptypes.push_back(LogicalType::UINTEGER);
    ptypes.push_back(LogicalType::INTEGER);
    ptypes.push_back(child_ret);
    vector<ColumnBinding> pbinds;
    pbinds.push_back(ColumnBinding(0, 0));
    pbinds.push_back(ColumnBinding(0, 1));
    pbinds.push_back(ColumnBinding(0, 2));
    std::vector<DeviceTable> pieces;
    pieces.reserve(q_cols.size());
    for (size_t q = 0u; q < q_cols.size(); ++q) {
        DeviceColumn g_piece = ShareColumn(grp_u32);
        DeviceColumn q_ord = MakeConstantColumnOnGpu(Value::INTEGER(static_cast<int32_t>(q)),
                                                     LogicalType::INTEGER, total_groups,
                                                     state.device_id);
        DeviceColumn v_piece = std::move(q_cols[q]);
        uint64_t p_rows = total_groups;
        if (has_null_q) {
            std::vector<DeviceColumn *> pcols;
            pcols.push_back(&g_piece);
            pcols.push_back(&q_ord);
            pcols.push_back(&v_piece);
            CompactColumnsByMaskRel(state, grp_nonempty_mask, pcols, p_rows);
            if (p_rows == 0ULL) {
                continue;
            }
        }
        DeviceTable pt;
        pt.row_count = p_rows;
        pt.device_id = state.device_id;
        pt.bindings = pbinds;
        pt.columns.push_back(std::move(g_piece));
        pt.columns.push_back(std::move(q_ord));
        pt.columns.push_back(std::move(v_piece));
        pieces.push_back(std::move(pt));
    }
    if (pieces.empty()) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }
    DeviceTable stacked = ConcatDeviceTablesOnGpu(state, pieces, ptypes, pbinds);
    EnsureFlatOnGpu(stacked.columns[0], state.device_id);
    EnsureFlatOnGpu(stacked.columns[1], state.device_id);
    EnsureFlatOnGpu(stacked.columns[2], state.device_id);

    const TenzzaColumnView ord_v = stacked.columns[1].MakeView();
    const TenzzaColumnView val_v = stacked.columns[2].MakeView();
    TenzzaStringListAggSpec sspec;
    std::memset(&sspec, 0, sizeof(sspec));
    sspec.row_count = stacked.row_count;
    sspec.num_groups = total_groups;
    sspec.d_group_ids_or_null = is_ungrouped ? nullptr : stacked.columns[0].data.As<uint32_t>();
    sspec.value_col = &val_v;
    sspec.num_order_cols = 1u;
    sspec.order_cols = &ord_v;
    sspec.order_flags[0] = EncodeRelSortFlags(false, false);
    sspec.is_distinct = 0u;
    sspec.is_list_output = 1u;
    sspec.preserve_null_elements = has_null_q ? 1u : 0u;

    TenzzaColumnView raw_list;
    std::memset(&raw_list, 0, sizeof(raw_list));
    DispatchAggStringList(sspec, raw_list, state.device_id);
    state.RecordVariant("agg.multi_quantile_desc_gpu", "grouped_agg_ext");
    state.RecordKernelLaunch(1ULL);
    return AdoptNativeNestedColumn(raw_list, ba.return_type, state.device_id,
                                   api.agg_free_nested_output);
}

// ============================================================================
// 4g. MODE(INTERVAL) (exact normalized-key frequency argmax preserving original interval_t)
// ============================================================================

DeviceColumn RunModeIntervalOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const DeviceColumn &dense_gid, uint64_t total_groups,
                                  bool is_ungrouped, const BoundAggregateExpression &ba) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) {
        throw NotImplementedException("GPU MODE(INTERVAL) requires agg_eval");
    }
    if (ba.children.size() != 1u || !ba.children[0] || input.row_count == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }
    DeviceColumn raw_iv =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    if (raw_iv.IsStoreRef() || raw_iv.IsTransientDict()) {
        EnsureFlatOnGpu(raw_iv, state.device_id);
    }
    // Evaluate optional ORDER BY columns BEFORE compaction so FILTER/NULLs stay aligned.
    std::vector<DeviceColumn> mode_ords;
    std::vector<uint32_t> mode_ord_flags;
    if (ba.order_bys && !ba.order_bys->orders.empty()) {
        mode_ords.reserve(ba.order_bys->orders.size());
        mode_ord_flags.reserve(ba.order_bys->orders.size());
        for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
            const BoundOrderByNode &ob = ba.order_bys->orders[o];
            CheckNonBinaryCollationOrThrow(*ob.expression);
            mode_ords.push_back(
                EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::AGG_INPUT));
            mode_ord_flags.push_back(EncodeRelSortFlags(
                ob.type == OrderType::DESCENDING, ob.null_order == OrderByNullType::NULLS_FIRST));
        }
    }

    DeviceColumn gid_cur = ShareColumn(dense_gid);
    EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur);
    cols.push_back(&raw_iv);
    for (size_t o = 0u; o < mode_ords.size(); ++o) {
        cols.push_back(&mode_ords[o]);
    }
    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        CompactColumnsByMaskRel(state, fcol, cols, cur_rows);
    }
    CompactColumnsByNotNullRel(state, raw_iv, cols, cur_rows);
    if (cur_rows == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    // Optional explicit ORDER BY pre-sort so tie-breaking picks the first ordered occurrence.
    if (!mode_ords.empty()) {
        std::vector<DeviceColumn> scols;
        std::vector<TenzzaColumnView> sviews;
        std::vector<TenzzaSortKeySpec> sspecs;
        if (mode_ords.size() > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) {
            std::vector<DeviceColumn> prep_ord;
            prep_ord.reserve(mode_ords.size());
            for (size_t o = 0u; o < mode_ords.size(); ++o) {
                prep_ord.push_back(PrepareSortColRel(state, mode_ords[o]));
            }
            scols.push_back(RankCompositeKeys(state, prep_ord, mode_ord_flags));
            sviews.push_back(scols.back().MakeView());
            TenzzaSortKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.col_idx = 0u;
            ks.order_flags = EncodeRelSortFlags(false, false);
            sspecs.push_back(ks);
        } else {
            for (size_t o = 0u; o < mode_ords.size(); ++o) {
                scols.push_back(PrepareSortColRel(state, mode_ords[o]));
                sviews.push_back(scols.back().MakeView());
                TenzzaSortKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(o);
                ks.order_flags = mode_ord_flags[o];
                sspecs.push_back(ks);
            }
        }
        TenzzaTableDesc stbl;
        std::memset(&stbl, 0, sizeof(stbl));
        stbl.num_cols = static_cast<uint32_t>(sviews.size());
        stbl.row_count = cur_rows;
        stbl.cols = sviews.data();
        TenzzaSortPlanDesc splan;
        std::memset(&splan, 0, sizeof(splan));
        splan.num_keys = static_cast<uint32_t>(sspecs.size());
        splan.stable_tiebreak = 1u;
        splan.keys = sspecs.data();
        DeviceBuffer d_perm(cur_rows * sizeof(uint32_t), state.device_id);
        uint64_t sn = 0ULL;
        DispatchSortMultiKey(stbl, splan, d_perm.As<uint32_t>(), &sn, state.device_id);
        gid_cur = GatherColumn(gid_cur, d_perm.As<int32_t>(), sn, false, state.device_id);
        raw_iv = GatherColumn(raw_iv, d_perm.As<int32_t>(), sn, false, state.device_id);
    }

    // Assign dense (gid, normalized_interval) IDs, count frequency + first row index per pair.
    std::vector<DeviceColumn> pair_keys;
    if (!is_ungrouped) {
        pair_keys.push_back(ShareColumn(gid_cur));
    }
    pair_keys.push_back(ShareColumn(raw_iv));
    DeviceColumn pair_gid;
    std::vector<DeviceColumn> uniq_pairs;
    uint64_t num_pairs = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, pair_keys, cur_rows, pair_gid, uniq_pairs, num_pairs)) {
        throw NotImplementedException("GPU MODE(INTERVAL) dense pair grouping failed");
    }
    EnsureFlatOnGpu(pair_gid, state.device_id);

    DeviceColumn row_pos = MakeArangeI32ColRel(state, cur_rows);
    std::vector<const DeviceColumn *> fvals;
    fvals.push_back(nullptr);
    fvals.push_back(&row_pos);
    std::vector<const DeviceColumn *> fords(2u, nullptr);
    std::vector<TenzzaAggOpKind> fops;
    fops.push_back(TENZZA_AGG_OP_COUNT_STAR);
    fops.push_back(TENZZA_AGG_OP_MIN);
    std::vector<TenzzaAggExtSpec> fext(2u);
    std::memset(fext.data(), 0, sizeof(TenzzaAggExtSpec) * 2u);
    std::vector<LogicalType> ftypes;
    ftypes.push_back(LogicalType::BIGINT);
    ftypes.push_back(LogicalType::INTEGER);
    std::vector<TenzzaDType> fdts;
    fdts.push_back(TENZZA_DTYPE_I64);
    fdts.push_back(TENZZA_DTYPE_I32);
    std::vector<bool> fz;
    fz.push_back(true);
    fz.push_back(false);
    std::vector<DeviceColumn> stats = RunBatchedScalarAggsByDenseGidRel(
        state, pair_gid, num_pairs, /*is_ungrouped=*/false, fvals, fords, fops, fext, ftypes, fdts,
        fz);
    DeviceColumn freq_i64 = std::move(stats[0]);
    DeviceColumn first_pos_i32 = std::move(stats[1]);

    // Sort unique pairs by (orig_gid ASC, freq DESC, first_pos ASC) -> pick first per orig_gid!
    std::vector<DeviceColumn> scols;
    std::vector<uint32_t> sflags;
    if (!is_ungrouped) {
        scols.push_back(ShareColumn(uniq_pairs[0]));
        sflags.push_back(EncodeRelSortFlags(false, false));
    }
    scols.push_back(ShareColumn(freq_i64));
    sflags.push_back(EncodeRelSortFlags(true, false));
    scols.push_back(ShareColumn(first_pos_i32));
    sflags.push_back(EncodeRelSortFlags(false, false));

    std::vector<TenzzaColumnView> sviews;
    std::vector<TenzzaSortKeySpec> sspecs(scols.size());
    for (size_t i = 0u; i < scols.size(); ++i) {
        sviews.push_back(scols[i].MakeView());
        std::memset(&sspecs[i], 0, sizeof(TenzzaSortKeySpec));
        sspecs[i].col_idx = static_cast<uint32_t>(i);
        sspecs[i].order_flags = sflags[i];
    }
    TenzzaTableDesc stbl;
    std::memset(&stbl, 0, sizeof(stbl));
    stbl.num_cols = static_cast<uint32_t>(sviews.size());
    stbl.row_count = num_pairs;
    stbl.cols = sviews.data();
    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(sspecs.size());
    splan.stable_tiebreak = 1u;
    splan.keys = sspecs.data();

    DeviceBuffer d_perm(num_pairs * sizeof(uint32_t), state.device_id);
    uint64_t sn = 0ULL;
    DispatchSortMultiKey(stbl, splan, d_perm.As<uint32_t>(), &sn, state.device_id);
    state.RecordKernelLaunch(1ULL);

    DeviceColumn sorted_first_pos =
        GatherColumn(first_pos_i32, d_perm.As<int32_t>(), sn, false, state.device_id);
    if (is_ungrouped) {
        DeviceColumn res =
            GatherColumn(raw_iv, sorted_first_pos.data.As<int32_t>(), 1ULL, false, state.device_id);
        state.RecordVariant("agg.mode_interval_gpu", "grouped_agg_ext");
        return res;
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceColumn s_ogid =
        GatherColumn(uniq_pairs[0], d_perm.As<int32_t>(), sn, false, state.device_id);
    EnsureFlatOnGpu(s_ogid, state.device_id);
    s_ogid.has_nulls = false;
    DeviceColumn u_ogid = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, sn, 0ULL,
                                               false, state.device_id);
    DeviceBuffer d_lens(sn * sizeof(uint32_t), state.device_id);
    uint64_t num_runs = 0ULL;
    TenzzaColumnView so_v = s_ogid.MakeView();
    TenzzaColumnView uo_v = u_ogid.MakeMutableView();
    CheckPrimStatus(papi.rle_unique(&so_v, &uo_v, d_lens.As<uint32_t>(), &num_runs, state.device_id),
                    "ModeInterval:rle_unique");
    u_ogid.row_count = num_runs;

    DeviceColumn lens_i32;
    lens_i32.logical_type = LogicalType::INTEGER;
    lens_i32.dtype = TENZZA_DTYPE_I32;
    lens_i32.row_count = num_runs;
    lens_i32.byte_count = num_runs * sizeof(int32_t);
    lens_i32.has_nulls = false;
    lens_i32.device_id = state.device_id;
    lens_i32.data = std::move(d_lens);
    DeviceColumn starts = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, num_runs,
                                               0ULL, false, state.device_id);
    TenzzaColumnView lv = lens_i32.MakeView();
    TenzzaColumnView sv = starts.MakeMutableView();
    CheckPrimStatus(papi.prefix_sum(&lv, nullptr, /*exclusive=*/1u, &sv, state.device_id),
                    "ModeInterval:starts");
    state.RecordKernelLaunch(2ULL);

    DeviceColumn win_pos =
        GatherColumn(sorted_first_pos, starts.data.As<int32_t>(), num_runs, false, state.device_id);
    DeviceColumn sub_iv =
        GatherColumn(raw_iv, win_pos.data.As<int32_t>(), num_runs, false, state.device_id);
    state.RecordVariant("agg.mode_interval_gpu", "grouped_agg_ext");
    return AlignColumnByDenseGroupIdOnGpu(state, u_ogid, sub_iv, total_groups, ba.return_type,
                                          false);
}

void CollectBindingsRel(const Expression &expr, std::unordered_set<uint64_t> &keys_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &ref = expr.Cast<BoundColumnRefExpression>();
        const uint64_t key = (static_cast<uint64_t>(ref.binding.table_index) << 32u) |
                             static_cast<uint64_t>(ref.binding.column_index);
        keys_out.insert(key);
        return;
    }
    ExpressionIterator::EnumerateChildren(
        expr, [&](const Expression &child) { CollectBindingsRel(child, keys_out); });
}

} // namespace

// ============================================================================
// 1. POSITIONAL JOIN
// ============================================================================

DeviceTable ExecutePositionalJoinNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (node.children.size() != 2u || !node.children[0] || !node.children[1]) {
        throw InternalException("POSITIONAL JOIN node requires exactly 2 children");
    }
    DeviceTable lhs = ExecuteExecNode(state, *node.children[0]);
    DeviceTable rhs = ExecuteExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs);
    EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id);
    EnsureCompactedOnGpu(rhs, state.device_id);

    const uint64_t out_rows = std::max<uint64_t>(lhs.row_count, rhs.row_count);
    state.RecordVariant("join.j5_range_nlj", "positional_join");
    if (out_rows == 0ULL) {
        return MakeEmptyRelSchemaTable(node.output_types, node.output_bindings, state.device_id);
    }
    if (out_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw OutOfRangeException("POSITIONAL JOIN output exceeds 32-bit row-ID limit");
    }

    auto make_pad_ids = [&](uint64_t side_rows) -> DeviceColumn {
        DeviceColumn ar = MakeArangeI32ColRel(state, out_rows);
        TenzzaExprProgramDesc prog;
        std::memset(&prog, 0, sizeof(prog));
        prog.num_instructions = 5u;
        prog.output_reg = 4u;
        prog.output_dtype = TENZZA_DTYPE_I32;
        prog.num_inputs = 1u;
        prog.max_live_regs = 5u;
        InitRelExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        InitRelExprInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I32,
                     static_cast<int64_t>(side_rows));
        InitRelExprInstr(prog.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
        InitRelExprInstr(prog.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, TENZZA_DTYPE_I32, -1LL);
        InitRelExprInstr(prog.instructions[4], TENZZA_EOP_CASE_WHEN, 4u, 2u, 0u, TENZZA_DTYPE_I32, 0LL,
                     0u, 3u);
        DeviceColumn ids = RunCompiledProgramOnGpu(
            state, prog, std::vector<const DeviceColumn *>(1u, &ar), LogicalType::INTEGER);
        ids.has_nulls = false;
        return ids;
    };

    DeviceTable out;
    out.row_count = out_rows;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(node.output_bindings.size());

    auto append_side = [&](DeviceTable &src, const vector<idx_t> &pmap) {
        const size_t n_cols = pmap.empty() ? src.columns.size() : pmap.size();
        if (src.row_count == out_rows) {
            for (size_t i = 0u; i < n_cols; ++i) {
                const idx_t c = pmap.empty() ? static_cast<idx_t>(i) : pmap[i];
                out.columns.push_back(ShareColumn(src.columns[c]));
            }
            return;
        }
        if (src.row_count == 0ULL) {
            for (size_t i = 0u; i < n_cols; ++i) {
                const idx_t c = pmap.empty() ? static_cast<idx_t>(i) : pmap[i];
                out.columns.push_back(
                    MakeAllNullColumnOnGpu(src.columns[c].logical_type, out_rows, state.device_id));
            }
            return;
        }
        DeviceColumn pad_ids = make_pad_ids(src.row_count);
        for (size_t i = 0u; i < n_cols; ++i) {
            const idx_t c = pmap.empty() ? static_cast<idx_t>(i) : pmap[i];
            DeviceColumn col = ShareColumn(src.columns[c]);
            if (!col.IsNativeNested() && (col.IsStoreRef() || col.IsTransientDict())) {
                EnsureFlatOnGpu(col, state.device_id);
            }
            out.columns.push_back(GatherColumn(col, pad_ids.data.As<int32_t>(), out_rows,
                                               /*allow_null_sentinel=*/true, state.device_id));
        }
    };

    append_side(lhs, node.left_projection_map);
    append_side(rhs, node.right_projection_map);
    return out;
}

// ============================================================================
// 2. LIMIT ... PERCENT (Exact DuckDB 1.3.0 PhysicalLimitPercent semantics)
// ============================================================================

DeviceTable ExecuteLimitPercentNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (node.children.size() != 1u || !node.children[0]) {
        throw InternalException("LIMIT PERCENT node requires exactly 1 child");
    }

    // Expressions encoding:
    //   expressions[0] = limit percentage (DOUBLE) OR nullptr when limit is constant/unset
    //   expressions[1] = optional expression offset (BIGINT) when offset is expression
    // If expressions[0] is INTEGER/BIGINT (expression count limit, not percent), treat as count!
    bool has_pct = false;
    double pct_val = 100.0;
    bool has_expr_count_limit = false;
    uint64_t expr_count_limit = 0ULL;
    if (!node.expressions.empty() && node.expressions[0]) {
        Value lv;
        if (!ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *node.expressions[0],
                                                   lv)) {
            throw NotImplementedException("Non-scalar LIMIT expression unsupported on GPU");
        }
        if (node.expressions[0]->return_type.id() == LogicalTypeId::DOUBLE ||
            node.expressions[0]->return_type.id() == LogicalTypeId::FLOAT) {
            if (!lv.IsNull()) {
                pct_val = lv.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                if (Value::IsNan(pct_val) || pct_val < 0.0 || pct_val > 100.0) {
                    throw OutOfRangeException(
                        "Limit percent out of range, should be between 0% and 100%");
                }
                has_pct = true;
            }
        } else if (!lv.IsNull()) {
            const int64_t iv = lv.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (iv < 0LL) {
                throw OutOfRangeException("Limit cannot be negative");
            }
            has_expr_count_limit = true;
            expr_count_limit = static_cast<uint64_t>(iv);
        }
    }

    uint64_t offset = 0ULL;
    if (node.has_offset) {
        if (node.offset_val < 0LL) {
            throw OutOfRangeException("Offset cannot be negative");
        }
        offset = static_cast<uint64_t>(node.offset_val);
    } else if (node.expressions.size() >= 2u && node.expressions[1]) {
        Value ov;
        if (!ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *node.expressions[1],
                                                   ov)) {
            throw NotImplementedException("Non-scalar OFFSET expression unsupported on GPU");
        }
        if (!ov.IsNull()) {
            const int64_t iv = ov.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (iv < 0LL) {
                throw OutOfRangeException("Offset cannot be negative");
            }
            offset = static_cast<uint64_t>(iv);
        }
    }

    DeviceTable input = ExecuteExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);
    state.RecordVariant("limit.slice", "limit_native_slice");

    const uint64_t total_rows = input.row_count;
    if (total_rows <= offset) {
        return MakeEmptyRelSchemaTable(node.output_types, node.output_bindings, state.device_id);
    }
    const uint64_t remaining = total_rows - offset;
    uint64_t eff_limit = remaining;
    if (has_pct) {
        // Exact DuckDB 1.3.0 `physical_limit_percent.cpp:143`:
        //   count = (total_rows - offset) + offset == total_rows;
        //   limit = idx_t(limit_percent / 100.0 * double(count)) (truncation!).
        const double raw_d = (pct_val / 100.0) * static_cast<double>(total_rows);
        const uint64_t computed =
            (raw_d <= 0.0) ? 0ULL : static_cast<uint64_t>(raw_d);
        eff_limit = std::min<uint64_t>(computed, remaining);
    } else if (has_expr_count_limit) {
        eff_limit = std::min<uint64_t>(expr_count_limit, remaining);
    } else if (node.has_limit) {
        const uint64_t lim_u = (node.limit_val < 0LL) ? 0ULL : static_cast<uint64_t>(node.limit_val);
        eff_limit = std::min<uint64_t>(lim_u, remaining);
    }

    if (eff_limit == 0ULL) {
        return MakeEmptyRelSchemaTable(node.output_types, node.output_bindings, state.device_id);
    }
    if (offset == 0ULL && eff_limit == total_rows) {
        input.bindings = node.output_bindings;
        return input;
    }

    DeviceColumn slice_ids = MakeArangeI32ColRel(state, eff_limit, static_cast<int64_t>(offset));
    DeviceTable out;
    out.row_count = eff_limit;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        DeviceColumn col = ShareColumn(input.columns[c]);
        if (!col.IsNativeNested() && (col.IsStoreRef() || col.IsTransientDict())) {
            EnsureFlatOnGpu(col, state.device_id);
        }
        out.columns.push_back(
            GatherColumn(col, slice_ids.data.As<int32_t>(), eff_limit, false, state.device_id));
    }
    return out;
}

// ============================================================================
// 3. ASOF JOIN Residual Predicate (Exact DuckDB ResolveComplexJoin semantics)
// ============================================================================

DeviceTable ExecuteAsofJoinWithResidualOnGpu(ExecRuntimeState &state, const ExecNode &node,
                                             const DeviceTable &lhs_table,
                                             const DeviceTable &rhs_table,
                                             TenzzaJoinKind join_kind,
                                             const TenzzaTableDesc &build_desc,
                                             const TenzzaTableDesc &probe_desc,
                                             TenzzaAsofJoinPlanDesc &aplan) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();

    // Step 1: Run INNER ASOF join to find all unique ASOF candidate pairs (p, b).
    aplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_INNER);
    uint64_t cap_pairs = std::max<uint64_t>(64ULL, lhs_table.row_count);
    DeviceBuffer d_cand_p;
    DeviceBuffer d_cand_b;
    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));
    for (int attempt = 0; attempt < 6; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::memset(&jres, 0, sizeof(jres));
        jres.capacity_pairs = cap_pairs;
        d_cand_p.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
        d_cand_b.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
        jres.d_probe_row_ids_out = d_cand_p.As<int32_t>();
        jres.d_build_row_ids_out = d_cand_b.As<int32_t>();
        const int32_t rc =
            api.join_asof_eval(&build_desc, &probe_desc, &aplan, &jres, state.device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            cap_pairs = std::max<uint64_t>(jres.out_match_count, cap_pairs * 2ULL);
            continue;
        }
        ThrowOnJoinStatus(rc);
        break;
    }
    state.RecordVariant("join.j8_asof", "hash_join_asof");
    state.RecordKernelLaunch(1ULL);

    const uint64_t cand_n = jres.out_match_count;
    DeviceColumn pass_p = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, 0ULL, 0ULL,
                                               false, state.device_id);
    DeviceColumn pass_b = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, 0ULL, 0ULL,
                                               false, state.device_id);

    // Step 2: Evaluate residual predicate on candidate pairs (gathering ONLY referenced columns).
    if (cand_n > 0ULL) {
        std::unordered_set<uint64_t> needed;
        CollectBindingsRel(*node.join_predicate, needed);
        DeviceTable cand_tbl;
        cand_tbl.row_count = cand_n;
        cand_tbl.device_id = state.device_id;
        for (size_t c = 0u; c < lhs_table.columns.size(); ++c) {
            const uint64_t key = (static_cast<uint64_t>(lhs_table.bindings[c].table_index) << 32u) |
                                 static_cast<uint64_t>(lhs_table.bindings[c].column_index);
            if (needed.find(key) == needed.end()) continue;
            cand_tbl.columns.push_back(GatherColumn(lhs_table.columns[c], d_cand_p.As<int32_t>(),
                                                    cand_n, false, state.device_id));
            cand_tbl.bindings.push_back(lhs_table.bindings[c]);
        }
        for (size_t c = 0u; c < rhs_table.columns.size(); ++c) {
            const uint64_t key = (static_cast<uint64_t>(rhs_table.bindings[c].table_index) << 32u) |
                                 static_cast<uint64_t>(rhs_table.bindings[c].column_index);
            if (needed.find(key) == needed.end()) continue;
            cand_tbl.columns.push_back(GatherColumn(rhs_table.columns[c], d_cand_b.As<int32_t>(),
                                                    cand_n, false, state.device_id));
            cand_tbl.bindings.push_back(rhs_table.bindings[c]);
        }
        CheckNonBinaryCollationOrThrow(*node.join_predicate);
        DeviceColumn pred = EvaluateExprOnGpu(state, cand_tbl, *node.join_predicate,
                                              ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.dtype != TENZZA_DTYPE_BOOL) {
            pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        }
        if (pred.IsStoreRef() || pred.IsTransientDict()) {
            EnsureFlatOnGpu(pred, state.device_id);
        }
        DeviceBuffer d_pass_idx(cand_n * sizeof(uint32_t), state.device_id);
        uint64_t pass_n = 0ULL;
        CheckPrimStatus(
            papi.select_nonzero(pred.data.As<uint8_t>(),
                                pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, cand_n,
                                d_pass_idx.As<uint32_t>(), &pass_n, state.device_id),
            "AsofResidual:select_pass");
        state.RecordKernelLaunch(1ULL);
        if (pass_n > 0ULL) {
            DeviceColumn cp_col;
            cp_col.logical_type = LogicalType::INTEGER;
            cp_col.dtype = TENZZA_DTYPE_I32;
            cp_col.row_count = cand_n;
            cp_col.byte_count = cand_n * sizeof(int32_t);
            cp_col.has_nulls = false;
            cp_col.device_id = state.device_id;
            cp_col.data = std::move(d_cand_p);

            DeviceColumn cb_col;
            cb_col.logical_type = LogicalType::INTEGER;
            cb_col.dtype = TENZZA_DTYPE_I32;
            cb_col.row_count = cand_n;
            cb_col.byte_count = cand_n * sizeof(int32_t);
            cb_col.has_nulls = false;
            cb_col.device_id = state.device_id;
            cb_col.data = std::move(d_cand_b);

            pass_p = GatherColumn(cp_col, d_pass_idx.As<int32_t>(), pass_n, false, state.device_id);
            pass_b = GatherColumn(cb_col, d_pass_idx.As<int32_t>(), pass_n, false, state.device_id);
        }
    }

    // Step 3: Append unmatched LHS (for LEFT / FULL) and unmatched RHS (for RIGHT / FULL).
    const bool want_left_unm = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL);
    const bool want_right_unm = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    vector<LogicalType> id_types(2u, LogicalType::INTEGER);
    vector<ColumnBinding> id_binds;
    id_binds.push_back(ColumnBinding(0, 0));
    id_binds.push_back(ColumnBinding(0, 1));
    std::vector<DeviceTable> id_pieces;

    if (pass_p.row_count > 0ULL) {
        DeviceTable pt;
        pt.row_count = pass_p.row_count;
        pt.device_id = state.device_id;
        pt.bindings = id_binds;
        pt.columns.push_back(ShareColumn(pass_p));
        pt.columns.push_back(ShareColumn(pass_b));
        id_pieces.push_back(std::move(pt));
    }

    auto find_unmatched = [&](const DeviceColumn &matched_ids, uint64_t side_n,
                              DeviceColumn &unm_out) {
        if (side_n == 0ULL) {
            unm_out = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, 0ULL, 0ULL,
                                           false, state.device_id);
            return;
        }
        if (matched_ids.row_count == 0ULL) {
            unm_out = MakeArangeI32ColRel(state, side_n);
            return;
        }
        DeviceColumn hit = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, side_n, 0ULL,
                                                false, state.device_id);
        CheckPrimStatus(
            papi.device_memset(hit.data.Data(), 0, side_n * sizeof(int64_t), state.device_id),
            "AsofResidual:zero_hit");
        TenzzaColumnView hv = hit.MakeMutableView();
        CheckPrimStatus(papi.histogram_scatter(matched_ids.data.As<uint32_t>(), nullptr,
                                               matched_ids.row_count, static_cast<uint32_t>(side_n),
                                               &hv, state.device_id),
                        "AsofResidual:scatter_hit");
        TenzzaExprProgramDesc zp;
        std::memset(&zp, 0, sizeof(zp));
        zp.num_instructions = 3u;
        zp.output_reg = 2u;
        zp.output_dtype = TENZZA_DTYPE_BOOL;
        zp.num_inputs = 1u;
        zp.max_live_regs = 3u;
        InitRelExprInstr(zp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitRelExprInstr(zp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitRelExprInstr(zp.instructions[2], TENZZA_EOP_EQUAL, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
        DeviceColumn is_unm = RunCompiledProgramOnGpu(
            state, zp, std::vector<const DeviceColumn *>(1u, &hit), LogicalType::BOOLEAN);
        DeviceBuffer d_u(side_n * sizeof(uint32_t), state.device_id);
        uint64_t un = 0ULL;
        CheckPrimStatus(papi.select_nonzero(is_unm.data.As<uint8_t>(), nullptr, side_n,
                                            d_u.As<uint32_t>(), &un, state.device_id),
                        "AsofResidual:select_unm");
        state.RecordKernelLaunch(2ULL);
        unm_out.logical_type = LogicalType::INTEGER;
        unm_out.dtype = TENZZA_DTYPE_I32;
        unm_out.row_count = un;
        unm_out.byte_count = un * sizeof(int32_t);
        unm_out.has_nulls = false;
        unm_out.device_id = state.device_id;
        unm_out.data = std::move(d_u);
    };

    if (want_left_unm) {
        DeviceColumn unm_p;
        find_unmatched(pass_p, lhs_table.row_count, unm_p);
        if (unm_p.row_count > 0ULL) {
            DeviceTable ut;
            ut.row_count = unm_p.row_count;
            ut.device_id = state.device_id;
            ut.bindings = id_binds;
            ut.columns.push_back(std::move(unm_p));
            ut.columns.push_back(MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER,
                                                         ut.row_count, state.device_id));
            id_pieces.push_back(std::move(ut));
        }
    }
    if (want_right_unm) {
        DeviceColumn unm_b;
        find_unmatched(pass_b, rhs_table.row_count, unm_b);
        if (unm_b.row_count > 0ULL) {
            DeviceTable ut;
            ut.row_count = unm_b.row_count;
            ut.device_id = state.device_id;
            ut.bindings = id_binds;
            ut.columns.push_back(MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER,
                                                         unm_b.row_count, state.device_id));
            ut.columns.push_back(std::move(unm_b));
            id_pieces.push_back(std::move(ut));
        }
    }

    if (id_pieces.empty()) {
        return MakeEmptyRelSchemaTable(node.output_types, node.output_bindings, state.device_id);
    }
    DeviceTable final_ids =
        (id_pieces.size() == 1u)
            ? std::move(id_pieces[0])
            : ConcatDeviceTablesOnGpu(state, id_pieces, id_types, id_binds);
    EnsureFlatOnGpu(final_ids.columns[0], state.device_id);
    EnsureFlatOnGpu(final_ids.columns[1], state.device_id);

    const uint64_t out_rows = final_ids.row_count;
    DeviceTable out;
    out.row_count = out_rows;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    const bool lhs_nullable = want_right_unm;
    const bool rhs_nullable = want_left_unm;

    auto append_side = [&](const DeviceTable &src, const vector<idx_t> &pmap, const int32_t *d_ids,
                           bool allow_null) {
        const size_t nc = pmap.empty() ? src.columns.size() : pmap.size();
        for (size_t i = 0u; i < nc; ++i) {
            const idx_t c = pmap.empty() ? static_cast<idx_t>(i) : pmap[i];
            out.columns.push_back(
                GatherColumn(src.columns[c], d_ids, out_rows, allow_null, state.device_id));
        }
    };
    append_side(lhs_table, node.left_projection_map, final_ids.columns[0].data.As<int32_t>(),
                lhs_nullable);
    append_side(rhs_table, node.right_projection_map, final_ids.columns[1].data.As<int32_t>(),
                rhs_nullable);
    return out;
}

// ============================================================================
// 4. Predicate & Dispatcher for Relational Extended Aggregates
// ============================================================================

bool IsRelationalExtAggregate(const BoundAggregateExpression &ba) {
    if (ba.IsDistinct()) {
        // Custom DISTINCT aggregates are deduplicated in ops_agg_distinct_ext first, then
        // re-dispatched here with DISTINCT stripped!
        return false;
    }
    const std::string lname = StringUtil::Lower(ba.function.name);
    if (lname == "skewness" || lname == "kurtosis" || lname == "kurtosis_pop" || lname == "mad") {
        return true;
    }
    if (lname == "regr_count" || lname == "regr_avgx" || lname == "regr_avgy" ||
        lname == "regr_sxx" || lname == "regr_syy" || lname == "regr_sxy" ||
        lname == "regr_slope" || lname == "regr_intercept" || lname == "regr_r2") {
        return true;
    }
    if ((lname == "min" || lname == "max") && ba.children.size() == 2u &&
        ba.return_type.id() == LogicalTypeId::LIST) {
        return true;
    }
    if ((lname == "arg_min" || lname == "argmin" || lname == "min_by" || lname == "arg_max" ||
         lname == "argmax" || lname == "max_by" || lname == "arg_min_null" ||
         lname == "arg_max_null")) {
        if (ba.children.size() == 3u && ba.return_type.id() == LogicalTypeId::LIST) {
            return true;
        }
        if (ba.children.size() == 2u && ba.order_bys && !ba.order_bys->orders.empty()) {
            return true;
        }
    }
    if ((lname == "quantile_cont" || lname == "quantile_disc" || lname == "quantile") &&
        ba.return_type.id() == LogicalTypeId::LIST) {
        std::vector<double> qs;
        bool q_desc = false;
        std::string ignored;
        if (TryExtractMultiQuantileParams(ba, qs, q_desc, ignored)) {
            if (q_desc) {
                return true;
            }
            for (size_t i = 0u; i < qs.size(); ++i) {
                if (std::isnan(qs[i])) {
                    return true;
                }
            }
        }
    }
    if (lname == "mode" && ba.children.size() == 1u && ba.children[0] &&
        ba.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
        return true;
    }
    return false;
}

DeviceColumn RunSingleRelationalExtAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                            const DeviceColumn &dense_gid, uint64_t total_groups,
                                            bool is_ungrouped,
                                            const BoundAggregateExpression &ba) {
    const std::string lname = StringUtil::Lower(ba.function.name);
    if (lname == "skewness" || lname == "kurtosis" || lname == "kurtosis_pop") {
        return RunSkewOrKurtosisOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba,
                                      lname);
    }
    if (lname == "mad") {
        return RunMadOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    }
    if (lname == "regr_count" || lname == "regr_avgx" || lname == "regr_avgy" ||
        lname == "regr_sxx" || lname == "regr_syy" || lname == "regr_sxy" ||
        lname == "regr_slope" || lname == "regr_intercept" || lname == "regr_r2") {
        return RunRegressionAggOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba,
                                     lname);
    }
    if (((lname == "min" || lname == "max") && ba.children.size() == 2u) ||
        ((lname == "arg_min" || lname == "argmin" || lname == "min_by" || lname == "arg_max" ||
          lname == "argmax" || lname == "max_by" || lname == "arg_min_null" ||
          lname == "arg_max_null") &&
         ba.children.size() == 3u)) {
        return RunTopKListAggOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba, lname);
    }
    if ((lname == "arg_min" || lname == "argmin" || lname == "min_by" || lname == "arg_max" ||
         lname == "argmax" || lname == "max_by" || lname == "arg_min_null" ||
         lname == "arg_max_null") &&
        ba.children.size() == 2u && ba.order_bys && !ba.order_bys->orders.empty()) {
        return RunOrderedArgMinMaxOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba,
                                        lname);
    }
    if ((lname == "quantile_cont" || lname == "quantile_disc" || lname == "quantile") &&
        ba.return_type.id() == LogicalTypeId::LIST) {
        return RunDescMultiQuantileOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    }
    if (lname == "mode" && ba.children.size() == 1u && ba.children[0] &&
        ba.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
        return RunModeIntervalOnGpu(state, input, dense_gid, total_groups, is_ungrouped, ba);
    }
    throw NotImplementedException("Unsupported relational extended aggregate: " + ba.function.name);
}

} // namespace tenzza
} // namespace duckdb
