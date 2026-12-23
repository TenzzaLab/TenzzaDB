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
#include "tenzza_agg_api.h"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <cstring>
#include <limits>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace m4_temporal_detail {

inline void SetInstrLocal(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0,
                          uint8_t s1, uint8_t s2, uint8_t rtype, int64_t imm_i64 = 0LL) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = rtype;
    ins.imm_i64 = imm_i64;
}

inline DeviceColumn CoalesceNullI32ToNegOne(ExecRuntimeState &state, const DeviceColumn &rids) {
    if (!rids.has_nulls) {
        return ShareColumn(rids);
    }
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_instructions = 3u;
    p.output_reg = 2u;
    p.output_dtype = TENZZA_DTYPE_I32;
    p.num_inputs = 1u;
    p.max_live_regs = 3u;
    SetInstrLocal(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    SetInstrLocal(p.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I32, -1LL);
    SetInstrLocal(p.instructions[2], TENZZA_EOP_COALESCE, 2u, 0u, 1u, 0u, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> ins(1u, &rids);
    DeviceColumn out = RunCompiledProgramOnGpu(state, p, ins, LogicalType::INTEGER);
    out.has_nulls = false;
    return out;
}

inline DeviceColumn MuxLagLeadDefault(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundWindowExpression &wexpr,
                                      const DeviceColumn &eff_rids, DeviceColumn gathered) {
    const bool def_is_const_null =
        !wexpr.default_expr ||
        (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
         wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
    if (def_is_const_null) {
        return gathered;
    }
    DeviceColumn def_col =
        EvaluateExprOnGpu(state, input, *wexpr.default_expr, ExprLoweringSite::PROJECTION);
    if (def_col.logical_type != gathered.logical_type) {
        def_col = CastColumnOnGpu(state, def_col, gathered.logical_type);
    }
    if (!def_col.IsNativeNested() && (def_col.IsStoreRef() || def_col.IsTransientDict())) {
        EnsureFlatOnGpu(def_col, state.device_id);
    }
    if (!gathered.IsNativeNested() && (gathered.IsStoreRef() || gathered.IsTransientDict())) {
        EnsureFlatOnGpu(gathered, state.device_id);
    }

    // Only -1 signals out-of-bounds; -2 (NULL offset) must remain NULL even with a default.
    TenzzaExprProgramDesc inb;
    std::memset(&inb, 0, sizeof(inb));
    inb.num_instructions = 3u;
    inb.output_reg = 2u;
    inb.output_dtype = TENZZA_DTYPE_BOOL;
    inb.num_inputs = 1u;
    inb.max_live_regs = 3u;
    SetInstrLocal(inb.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    SetInstrLocal(inb.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I32, -1LL);
    SetInstrLocal(inb.instructions[2], TENZZA_EOP_NOT_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> inb_ins(1u, &eff_rids);
    DeviceColumn in_bounds = RunCompiledProgramOnGpu(state, inb, inb_ins, LogicalType::BOOLEAN);

    if (gathered.IsNativeNested()) {
        return MuxNativeNestedColumnsOnGpu(in_bounds, gathered, def_col, state.device_id);
    }
    TenzzaExprProgramDesc mux;
    std::memset(&mux, 0, sizeof(mux));
    mux.num_instructions = 4u;
    mux.output_reg = 3u;
    mux.output_dtype = static_cast<uint8_t>(gathered.dtype);
    mux.num_inputs = 3u;
    mux.max_live_regs = 4u;
    if (gathered.dtype == TENZZA_DTYPE_I128) {
        mux.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    if (gathered.dtype == TENZZA_DTYPE_VARCHAR) {
        mux.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    }
    SetInstrLocal(mux.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetInstrLocal(mux.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u,
                  static_cast<uint8_t>(gathered.dtype));
    SetInstrLocal(mux.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u, 0u,
                  static_cast<uint8_t>(def_col.dtype));
    SetInstrLocal(mux.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u,
                  static_cast<uint8_t>(gathered.dtype));
    std::vector<const DeviceColumn *> mux_ins(3u);
    mux_ins[0] = &in_bounds;
    mux_ins[1] = &gathered;
    mux_ins[2] = &def_col;
    return RunCompiledProgramOnGpu(state, mux, mux_ins, gathered.logical_type);
}

inline DeviceColumn RunTemporalMultiQuantileDisc(ExecRuntimeState &state,
                                                 const DeviceColumn &val_col,
                                                 const DeviceBuffer *d_group_ids_or_null,
                                                 uint64_t num_groups,
                                                 const DeviceBuffer *filter_bits_or_null,
                                                 const std::vector<double> &quantiles,
                                                 const LogicalType &ret_type) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t n = val_col.row_count;
    const bool grouped = (d_group_ids_or_null != nullptr);
    if (n == 0ULL) {
        return MakeAllNullNativeNestedColumnOnGpu(ret_type, num_groups, state.device_id);
    }

    DeviceColumn gid_col;
    if (grouped) {
        gid_col.logical_type = LogicalType::UINTEGER;
        gid_col.dtype = TENZZA_DTYPE_U32;
        gid_col.row_count = n;
        gid_col.byte_count = n * sizeof(uint32_t);
        gid_col.has_nulls = false;
        gid_col.device_id = state.device_id;
        gid_col.data = d_group_ids_or_null->Share();
    }

    DeviceColumn act_val = ShareColumn(val_col);
    DeviceColumn act_gid = grouped ? ShareColumn(gid_col) : DeviceColumn();
    uint64_t active_n = n;

    const bool has_f = (filter_bits_or_null != nullptr && !filter_bits_or_null->Empty());
    const bool has_v = (val_col.has_nulls && !val_col.valid_bits.Empty());
    if (has_f || has_v) {
        DeviceBuffer eff_mask;
        const uint64_t *mask_ptr = nullptr;
        if (has_f && has_v) {
            eff_mask =
                IntersectBitmasksOnGpu(*filter_bits_or_null, val_col.valid_bits, n, state.device_id);
            mask_ptr = eff_mask.As<uint64_t>();
        } else if (has_f) {
            mask_ptr = filter_bits_or_null->As<uint64_t>();
        } else {
            mask_ptr = val_col.valid_bits.As<uint64_t>();
        }
        DeviceBuffer d_ids(std::max<uint64_t>(1ULL, n) * sizeof(uint32_t), state.device_id);
        uint64_t sel_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, mask_ptr, n, d_ids.As<uint32_t>(), &sel_n,
                                            state.device_id),
                        "RunTemporalMultiQuantileDisc:select");
        state.RecordKernelLaunch(1ULL);
        if (sel_n == 0ULL) {
            return MakeAllNullNativeNestedColumnOnGpu(ret_type, num_groups, state.device_id);
        }
        if (sel_n < n) {
            act_val = GatherColumn(val_col, d_ids.As<int32_t>(), sel_n, false, state.device_id);
            act_val.has_nulls = false;
            if (grouped) {
                act_gid = GatherColumn(gid_col, d_ids.As<int32_t>(), sel_n, false, state.device_id);
            }
            active_n = sel_n;
        }
    }

    if (active_n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw OutOfRangeException("Temporal QUANTILE_DISC exceeds signed 32-bit row-id limit");
    }

    // Sort active rows by ([gid ASC], normalized temporal key ASC).
    DeviceColumn cmp_key = MakeTemporalComparisonKey(state, act_val);
    EnsureFlatOnGpu(cmp_key, state.device_id);
    std::vector<TenzzaColumnView> sviews;
    std::vector<TenzzaSortKeySpec> skeys;
    if (grouped) {
        sviews.push_back(act_gid.MakeView());
        TenzzaSortKeySpec gs;
        std::memset(&gs, 0, sizeof(gs));
        gs.col_idx = 0u;
        gs.order_flags = static_cast<uint32_t>(TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST);
        skeys.push_back(gs);
    }
    sviews.push_back(cmp_key.MakeView());
    TenzzaSortKeySpec ks;
    std::memset(&ks, 0, sizeof(ks));
    ks.col_idx = static_cast<uint32_t>(sviews.size() - 1u);
    ks.order_flags = static_cast<uint32_t>(TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST);
    skeys.push_back(ks);

    TenzzaTableDesc stbl;
    std::memset(&stbl, 0, sizeof(stbl));
    stbl.num_cols = static_cast<uint32_t>(sviews.size());
    stbl.row_count = active_n;
    stbl.cols = sviews.data();

    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(skeys.size());
    splan.stable_tiebreak = 1u;
    splan.keys = skeys.data();

    DeviceBuffer d_perm(active_n * sizeof(uint32_t), state.device_id);
    uint64_t sorted_n = 0ULL;
    DispatchSortMultiKey(stbl, splan, d_perm.As<uint32_t>(), &sorted_n, state.device_id);
    state.RecordKernelLaunch(1ULL);

    DeviceColumn sorted_val =
        GatherColumn(act_val, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    DeviceColumn sorted_gid;
    if (grouped) {
        sorted_gid = GatherColumn(act_gid, d_perm.As<int32_t>(), sorted_n, false, state.device_id);
    }

    DeviceColumn arange_col;
    arange_col.logical_type = LogicalType::INTEGER;
    arange_col.dtype = TENZZA_DTYPE_I32;
    arange_col.row_count = sorted_n;
    arange_col.byte_count = sorted_n * sizeof(int32_t);
    arange_col.has_nulls = false;
    arange_col.device_id = state.device_id;
    arange_col.data = MakeArangeI32OnGpu(0LL, sorted_n, state.device_id);
    const TenzzaColumnView arange_view = arange_col.MakeView();

    TenzzaMultiQuantileModeSpec mspec;
    std::memset(&mspec, 0, sizeof(mspec));
    mspec.row_count = sorted_n;
    mspec.num_groups = num_groups;
    mspec.d_group_ids_or_null = grouped ? sorted_gid.data.As<uint32_t>() : nullptr;
    mspec.d_filter_bits_or_null = nullptr;
    mspec.value_col = &arange_view;
    mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_QUANTILE_DISC_LIST);
    mspec.num_quantiles = static_cast<uint32_t>(quantiles.size());
    mspec.h_quantiles_or_null = quantiles.empty() ? nullptr : quantiles.data();

    TenzzaColumnView raw_out;
    std::memset(&raw_out, 0, sizeof(raw_out));
    DispatchAggMultiQuantileMode(mspec, raw_out, state.device_id);
    DeviceColumn out_list = AdoptNativeNestedColumn(
        raw_out, LogicalType::LIST(LogicalType::INTEGER), state.device_id,
        api.agg_free_nested_output);
    if (out_list.nested_children.size() != 1u) {
        throw InternalException("Invalid LIST output from temporal QUANTILE_DISC");
    }
    const uint64_t child_n = out_list.nested_children[0].row_count;
    if (child_n == 0ULL) {
        out_list.nested_children[0] = AllocateDeviceColumn(
            val_col.logical_type, val_col.dtype, 0ULL, 0ULL, true, state.device_id);
    } else {
        DeviceColumn child_ids = CoalesceNullI32ToNegOne(state, out_list.nested_children[0]);
        out_list.nested_children[0] = GatherColumn(
            sorted_val, child_ids.data.As<int32_t>(), child_n, true, state.device_id);
    }
    out_list.logical_type = ret_type;
    out_list.nested_child_views_cache.clear();
    return out_list;
}

} // namespace m4_temporal_detail
} // namespace tenzza
} // namespace duckdb
