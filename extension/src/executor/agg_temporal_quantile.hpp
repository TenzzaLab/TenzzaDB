// SPDX-License-Identifier: Apache-2.0
// Header-only GPU helpers for temporal QUANTILE_DISC / MEDIAN / QUANTILE_CONT
// (normalized INTERVAL rank ordering preserving original calendar components,
// DATE / TIMESTAMP_{S,MS,NS} -> TIMESTAMP widening, and narrow DECIMAL truncation).
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace duckdb {
namespace tenzza {

inline bool IsTemporalTypeCastToTsForQuantileCont(LogicalTypeId tid) {
    return tid == LogicalTypeId::DATE || tid == LogicalTypeId::TIMESTAMP_SEC ||
           tid == LogicalTypeId::TIMESTAMP_MS || tid == LogicalTypeId::TIMESTAMP_NS;
}

// Truncates an F64 GPU column toward zero and casts to the underlying signed integer storage
// of a narrow DECIMAL(width <= 18, scale), matching DuckDB 1.3.0 CastInterpolation semantics.
inline DeviceColumn TruncF64ToNarrowDecimalOnGpu(ExecRuntimeState &state,
                                                 const DeviceColumn &src_f64,
                                                 const LogicalType &decimal_type) {
    TenzzaDType target_dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(decimal_type, target_dt)) {
        throw NotImplementedException("Unsupported DECIMAL quantile_cont type: " +
                                      decimal_type.ToString());
    }
    if (src_f64.row_count == 0ULL) {
        return AllocateDeviceColumn(decimal_type, target_dt, 0ULL, 0ULL, true, state.device_id);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = static_cast<uint8_t>(target_dt);
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_F64;
    prog.instructions[1].opcode = TENZZA_EOP_TRUNC;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TENZZA_DTYPE_F64;
    prog.instructions[2].opcode = TENZZA_EOP_CAST;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = static_cast<uint8_t>(target_dt);
    std::vector<const DeviceColumn *> ins(1u, &src_f64);
    DeviceColumn out = RunCompiledProgramOnGpu(state, prog, ins, decimal_type);
    out.logical_type = decimal_type;
    return out;
}

// Builds a globally order-preserving I32 rank column for an INTERVAL column using
// normalized interval ordering (`MakeTemporalComparisonKey`) while retaining original
// `(months, days, micros)` components in `sorted_iv_out` so any per-group / filtered
// QUANTILE_DISC or MEDIAN can select exact rank indices and gather original values.
inline void BuildNormalizedIntervalRankColumnOnGpu(ExecRuntimeState &state,
                                                   const DeviceColumn &iv_col,
                                                   DeviceColumn &sorted_iv_out,
                                                   DeviceColumn &rank_col_out) {
    const uint64_t n = iv_col.row_count;
    if (n == 0ULL) {
        sorted_iv_out = AllocateDeviceColumn(LogicalType::INTERVAL, TENZZA_DTYPE_I128, 0ULL, 0ULL,
                                             true, state.device_id);
        rank_col_out = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, 0ULL, 0ULL,
                                            true, state.device_id);
        return;
    }
    if (n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw OutOfRangeException("INTERVAL QUANTILE_DISC exceeds signed 32-bit row-id limit");
    }

    DeviceColumn flat_iv = ShareColumn(iv_col);
    if (flat_iv.IsStoreRef() || flat_iv.IsTransientDict()) {
        EnsureFlatOnGpu(flat_iv, state.device_id);
    }

    DeviceColumn cmp_key = MakeTemporalComparisonKey(state, flat_iv);
    EnsureFlatOnGpu(cmp_key, state.device_id);
    const TenzzaColumnView key_v = cmp_key.MakeView();

    TenzzaSortKeySpec skey;
    std::memset(&skey, 0, sizeof(skey));
    skey.col_idx = 0u;
    skey.order_flags = static_cast<uint32_t>(TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST);

    TenzzaTableDesc stbl;
    std::memset(&stbl, 0, sizeof(stbl));
    stbl.num_cols = 1u;
    stbl.row_count = n;
    stbl.cols = &key_v;

    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = 1u;
    splan.stable_tiebreak = 1u;
    splan.keys = &skey;

    DeviceColumn perm_i32 =
        AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    uint64_t sorted_n = 0ULL;
    DispatchSortMultiKey(stbl, splan, perm_i32.data.As<uint32_t>(), &sorted_n, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (sorted_n != n) {
        throw InternalException("INTERVAL quantile normalization sort returned unexpected row count");
    }

    sorted_iv_out =
        GatherColumn(flat_iv, perm_i32.data.As<int32_t>(), n, false, state.device_id);
    state.RecordKernelLaunch(1ULL);

    // Compute inverse permutation inv_perm[orig_row] = sorted_rank via radix_sort(key=perm, val=arange).
    DeviceBuffer d_arange = MakeArangeI32OnGpu(0LL, n, state.device_id);
    state.RecordKernelLaunch(1ULL);
    DeviceColumn sorted_keys_u32 = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, n,
                                                        0ULL, false, state.device_id);
    rank_col_out = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false,
                                        state.device_id);
    TenzzaColumnView perm_u32_v = perm_i32.MakeView();
    perm_u32_v.dtype = TENZZA_DTYPE_U32;
    TenzzaColumnView sk_u32_v = sorted_keys_u32.MakeMutableView();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(
        papi.radix_sort(&perm_u32_v, d_arange.As<uint32_t>(),
                        static_cast<uint32_t>(TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
                        &sk_u32_v, rank_col_out.data.As<uint32_t>(), state.device_id),
        "BuildNormalizedIntervalRankColumnOnGpu:inv_perm");
    state.RecordKernelLaunch(1ULL);
    if (flat_iv.has_nulls && !flat_iv.valid_bits.Empty()) {
        rank_col_out.valid_bits = flat_iv.valid_bits.Share();
        rank_col_out.has_nulls = true;
    } else {
        rank_col_out.has_nulls = false;
    }
}

// Gathers original INTERVAL components from `sorted_iv` using nullable I32 `rank_col`.
inline DeviceColumn GatherIntervalFromRankOnGpu(ExecRuntimeState &state,
                                                const DeviceColumn &sorted_iv,
                                                const DeviceColumn &rank_col) {
    const uint64_t out_n = rank_col.row_count;
    if (out_n == 0ULL) {
        return AllocateDeviceColumn(LogicalType::INTERVAL, TENZZA_DTYPE_I128, 0ULL, 0ULL, true,
                                    state.device_id);
    }
    DeviceColumn eff_ranks = ShareColumn(rank_col);
    if (eff_ranks.has_nulls) {
        TenzzaExprProgramDesc p;
        std::memset(&p, 0, sizeof(p));
        p.num_instructions = 3u;
        p.output_reg = 2u;
        p.output_dtype = TENZZA_DTYPE_I32;
        p.num_inputs = 1u;
        p.max_live_regs = 3u;
        p.instructions[0].opcode = TENZZA_EOP_COLUMN;
        p.instructions[0].dst_reg = 0u;
        p.instructions[0].result_type = TENZZA_DTYPE_I32;
        p.instructions[1].opcode = TENZZA_EOP_CONSTANT;
        p.instructions[1].dst_reg = 1u;
        p.instructions[1].result_type = TENZZA_DTYPE_I32;
        p.instructions[1].imm_i64 = -1LL;
        p.instructions[2].opcode = TENZZA_EOP_COALESCE;
        p.instructions[2].dst_reg = 2u;
        p.instructions[2].src0_reg = 0u;
        p.instructions[2].src1_reg = 1u;
        p.instructions[2].result_type = TENZZA_DTYPE_I32;
        std::vector<const DeviceColumn *> ins(1u, &eff_ranks);
        eff_ranks = RunCompiledProgramOnGpu(state, p, ins, LogicalType::INTEGER);
        eff_ranks.has_nulls = false;
    }
    DeviceColumn out = GatherColumn(sorted_iv, eff_ranks.data.As<int32_t>(), out_n,
                                    /*allow_null_sentinel=*/true, state.device_id);
    state.RecordKernelLaunch(1ULL);
    out.logical_type = LogicalType::INTERVAL;
    return out;
}

} // namespace tenzza
} // namespace duckdb
