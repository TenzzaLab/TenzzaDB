// SPDX-License-Identifier: Apache-2.0
// Header-only GPU helpers for M4 general temporal windows & multi-quantile aggregates.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace m4_temporal_detail {

inline DeviceColumn CoalesceNullI32ToNegOne(ExecRuntimeState &state, const DeviceColumn &rids) {
    return gpu_micro::CoalesceNullToNegOneI32(state, rids);
}

inline DeviceColumn MuxLagLeadDefault(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundWindowExpression &wexpr,
                                      const DeviceColumn &eff_rids, DeviceColumn gathered) {
    const bool def_is_const_null =
        !wexpr.default_expr ||
        (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
         wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
    if (def_is_const_null) return gathered;
    DeviceColumn def_col = EvaluateExprOnGpu(state, input, *wexpr.default_expr, ExprLoweringSite::PROJECTION);
    if (def_col.logical_type != gathered.logical_type) def_col = CastColumnOnGpu(state, def_col, gathered.logical_type);
    gpu_micro::EnsureFlatNonNested(def_col, state.device_id);
    gpu_micro::EnsureFlatNonNested(gathered, state.device_id);
    // Only -1 signals out-of-bounds; -2 (NULL offset) must remain NULL even with a default.
    DeviceColumn in_bounds = gpu_micro::EvalConstOrCastOp(
        state, eff_rids, TENZZA_EOP_NOT_EQUAL, TENZZA_DTYPE_I32, -1LL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    if (gathered.IsNativeNested()) return MuxNativeNestedColumnsOnGpu(in_bounds, gathered, def_col, state.device_id);
    return gpu_micro::EvalSelectOp(state, in_bounds, gathered, def_col, gathered.logical_type);
}

inline DeviceColumn RunTemporalMultiQuantileDisc(ExecRuntimeState &state, const DeviceColumn &val_col,
                                                 const DeviceBuffer *d_group_ids_or_null, uint64_t num_groups,
                                                 const DeviceBuffer *filter_bits_or_null,
                                                 const std::vector<double> &quantiles, const LogicalType &ret_type) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t n = val_col.row_count;
    const bool grouped = (d_group_ids_or_null != nullptr);
    if (n == 0ULL) return MakeAllNullNativeNestedColumnOnGpu(ret_type, num_groups, state.device_id);

    DeviceColumn gid_col;
    if (grouped) {
        gid_col.logical_type = LogicalType::UINTEGER; gid_col.dtype = TENZZA_DTYPE_U32;
        gid_col.row_count = n; gid_col.byte_count = n * sizeof(uint32_t);
        gid_col.has_nulls = false; gid_col.device_id = state.device_id;
        gid_col.data = d_group_ids_or_null->Share();
    }
    DeviceColumn act_val = ShareColumn(val_col), act_gid = grouped ? ShareColumn(gid_col) : DeviceColumn();
    uint64_t active_n = n;
    const bool has_f = (filter_bits_or_null != nullptr && !filter_bits_or_null->Empty());
    const bool has_v = (val_col.has_nulls && !val_col.valid_bits.Empty());
    if (has_f || has_v) {
        DeviceBuffer eff_mask;
        const uint64_t *mask_ptr = (has_f && has_v)
            ? (eff_mask = IntersectBitmasksOnGpu(*filter_bits_or_null, val_col.valid_bits, n, state.device_id), eff_mask.As<uint64_t>())
            : (has_f ? filter_bits_or_null->As<uint64_t>() : val_col.valid_bits.As<uint64_t>());
        DeviceBuffer d_ids(std::max<uint64_t>(1ULL, n) * sizeof(uint32_t), state.device_id);
        uint64_t sel_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, mask_ptr, n, d_ids.As<uint32_t>(), &sel_n, state.device_id),
                        "RunTemporalMultiQuantileDisc:select");
        state.RecordKernelLaunch(1ULL);
        if (sel_n == 0ULL) return MakeAllNullNativeNestedColumnOnGpu(ret_type, num_groups, state.device_id);
        if (sel_n < n) {
            act_val = GatherColumn(val_col, d_ids.As<int32_t>(), sel_n, false, state.device_id);
            act_val.has_nulls = false;
            if (grouped) act_gid = GatherColumn(gid_col, d_ids.As<int32_t>(), sel_n, false, state.device_id);
            active_n = sel_n;
        }
    }
    if (active_n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw OutOfRangeException("Temporal QUANTILE_DISC exceeds signed 32-bit row-id limit");
    }

    DeviceColumn cmp_key = MakeTemporalComparisonKey(state, act_val);
    EnsureFlatOnGpu(cmp_key, state.device_id);
    std::vector<DeviceColumn> scols; std::vector<uint32_t> sflags;
    const uint32_t asc_nl = static_cast<uint32_t>(TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST);
    if (grouped) { scols.push_back(ShareColumn(act_gid)); sflags.push_back(asc_nl); }
    scols.push_back(std::move(cmp_key)); sflags.push_back(asc_nl);
    DeviceBuffer d_perm(active_n * sizeof(uint32_t), state.device_id); uint64_t sorted_n = 0ULL;
    gpu_micro::SortKeysToPerm(state, scols, sflags, active_n, d_perm.As<uint32_t>(), sorted_n);

    DeviceColumn sorted_val = GatherColumn(act_val, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    DeviceColumn sorted_gid = grouped ? GatherColumn(act_gid, d_perm.As<int32_t>(), sorted_n, false, state.device_id) : DeviceColumn();
    DeviceColumn arange_col = gpu_micro::MakeArangeI32(state, sorted_n);
    const TenzzaColumnView arange_view = arange_col.MakeView();

    TenzzaMultiQuantileModeSpec mspec{};
    mspec.row_count = sorted_n; mspec.num_groups = num_groups;
    mspec.d_group_ids_or_null = grouped ? sorted_gid.data.As<uint32_t>() : nullptr;
    mspec.value_col = &arange_view; mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_QUANTILE_DISC_LIST);
    mspec.num_quantiles = static_cast<uint32_t>(quantiles.size());
    mspec.h_quantiles_or_null = quantiles.empty() ? nullptr : quantiles.data();
    TenzzaColumnView raw_out{};
    DispatchAggMultiQuantileMode(mspec, raw_out, state.device_id);
    DeviceColumn out_list = AdoptNativeNestedColumn(raw_out, LogicalType::LIST(LogicalType::INTEGER),
                                                    state.device_id, api.agg_free_nested_output);
    if (out_list.nested_children.size() != 1u) throw InternalException("Invalid LIST output from temporal QUANTILE_DISC");
    const uint64_t child_n = out_list.nested_children[0].row_count;
    if (child_n == 0ULL) {
        out_list.nested_children[0] = AllocateDeviceColumn(val_col.logical_type, val_col.dtype, 0ULL, 0ULL, true, state.device_id);
    } else {
        DeviceColumn child_ids = CoalesceNullI32ToNegOne(state, out_list.nested_children[0]);
        out_list.nested_children[0] = GatherColumn(sorted_val, child_ids.data.As<int32_t>(), child_n, true, state.device_id);
    }
    out_list.logical_type = ret_type; out_list.nested_child_views_cache.clear();
    return out_list;
}

} // namespace m4_temporal_detail
} // namespace tenzza
} // namespace duckdb
