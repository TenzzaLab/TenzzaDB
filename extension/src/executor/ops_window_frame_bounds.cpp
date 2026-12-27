// SPDX-License-Identifier: Apache-2.0
// Window quantile changes are licensed under LicenseRef-MITNAR-1.0.
// Native GPU window frame-bounds engine for framed/sliding DISTINCT & extended windows,
// calendar-month/year RANGE BETWEEN INTERVAL (DATE/TIMESTAMP/TIMESTAMPTZ),
// wide DECIMAL(19..38, s) bounded RANGE, and dynamic RANGE boundary windows.
// Strict -std=c++11.

#include "executor/ops_window_frame_bounds.hpp"
#include "../../../engine/common/hash_and_keys/hash_chain.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "tenzza_string_api.h"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace gpu_micro;

DeviceColumn MakeArangeI32ColWin(ExecRuntimeState &st, uint64_t n) { return MakeArangeI32(st, n); }
DeviceColumn MakeEmptyColForWinType(const LogicalType &lt, int32_t dev) { return MakeEmptyColumn(lt, dev, true); }
DeviceColumn RunUnaryI32OpWin(ExecRuntimeState &st, const DeviceColumn &a, uint8_t op, int64_t imm) {
    return EvalConstOrCastOp(st, a, op, TENZZA_DTYPE_I32, imm, TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
}
DeviceColumn RunBinaryI32OpWin(ExecRuntimeState &st, const DeviceColumn &a, const DeviceColumn &b, uint8_t op) {
    return EvalBinaryOp(st, a, b, op, TENZZA_DTYPE_I32, LogicalType::INTEGER, 0u, true);
}
DeviceColumn RunI32SelectWin(ExecRuntimeState &st, const DeviceColumn &c, const DeviceColumn &t, const DeviceColumn &f) {
    return EvalSelectOp(st, c, t, f, LogicalType::INTEGER, true);
}

static DeviceColumn RunClampI32(ExecRuntimeState &st, const DeviceColumn &val, const DeviceColumn &lo, const DeviceColumn &hi) {
    GpuProg p; const uint8_t rv = p.In(val), rl = p.In(lo), rh = p.In(hi);
    const uint8_t g = p.Bin(TENZZA_EOP_GREATEST, rv, rl, TENZZA_DTYPE_I32);
    return p.Run(st, p.Bin(TENZZA_EOP_LEAST, g, rh, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
}

DeviceColumn ComputePaddedExclusivePrefixSumWin(ExecRuntimeState &state, const DeviceColumn &src, uint64_t *total_u64_out) {
    const PrimitivesApiTable &papi = GetPrimitivesApi(); const uint64_t n = src.row_count;
    DeviceColumn psum = AllocateDeviceColumn(src.logical_type, src.dtype, n + 1ULL, 0ULL, false, state.device_id);
    TenzzaColumnView pv = psum.MakeMutableView(); pv.row_count = n + 1ULL;
    const uint64_t elem_bytes = DTypeElementBytes(src.dtype);
    DeviceColumn padded = AllocateDeviceColumn(src.logical_type, src.dtype, n + 1ULL, 0ULL, false, state.device_id);
    if (n > 0ULL) CheckPrimStatus(DeviceMemcpyD2D(papi, padded.data.Data(), src.data.Data(), n * elem_bytes, state.device_id), "ComputePaddedExclusivePrefixSum:copy");
    uint8_t zero[16] = {0};
    CheckPrimStatus(papi.memcpy_h2d(static_cast<uint8_t *>(padded.data.Data()) + n * elem_bytes, zero, elem_bytes, state.device_id), "ComputePaddedExclusivePrefixSum:zero_tail");
    TenzzaColumnView in_v = padded.MakeView(); in_v.row_count = n + 1ULL; in_v.d_valid_bits = nullptr; in_v.has_nulls = 0u;
    CheckPrimStatus(papi.prefix_sum(&in_v, nullptr, 1u, &pv, state.device_id), "ComputePaddedExclusivePrefixSum:prefix_sum");
    state.RecordKernelLaunch(1ULL); psum.row_count = n + 1ULL; psum.has_nulls = false;
    if (total_u64_out && src.dtype == TENZZA_DTYPE_U64) {
        uint64_t tot = 0ULL; CheckPrimStatus(papi.memcpy_d2h(&tot, psum.data.As<uint64_t>() + n, sizeof(uint64_t), state.device_id), "ComputePaddedExclusivePrefixSum:d2h_total");
        *total_u64_out = tot;
    }
    return psum;
}

static DeviceColumn RunAddMonthsAndMicrosI64(ExecRuntimeState &st, const DeviceColumn &src_i64,
                                             int64_t months, int64_t add_us, const LogicalType &out_lt) {
    const uint8_t ov = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    GpuProg p; uint8_t cur = p.In(src_i64);
    if (months != 0LL) cur = p.Emit(TENZZA_EOP_ADD_MONTHS_INTERVAL, 0xFFu, cur, 0xFFu, 0u, TENZZA_DTYPE_I64, months, ov);
    if (add_us != 0LL) {
        const uint8_t delta = p.I64(add_us);
        // aux_u8=1 sentinel-preserving checked ADD matching DuckDB +/-infinity TIMESTAMPs.
        cur = p.Bin(TENZZA_EOP_ADD, cur, delta, TENZZA_DTYPE_I64, ov, 1u);
    }
    return p.Run(st, cur, TENZZA_DTYPE_I64, out_lt);
}

static bool EvalTimestamptzAddIntervalOnGpu(ExecRuntimeState &state, const DeviceColumn &tz_col,
                                               bool is_add, const interval_t &iv, DeviceColumn &out_col) {
    const int64_t sign = is_add ? 1LL : -1LL, eff_m = sign * static_cast<int64_t>(iv.months);
    const int64_t eff_d = sign * static_cast<int64_t>(iv.days), eff_us = sign * iv.micros;
    const int64_t us_per_day = 86400LL * 1000000LL;
    if (eff_d < -(std::numeric_limits<int64_t>::max() / us_per_day) || eff_d > (std::numeric_limits<int64_t>::max() / us_per_day))
        throw OutOfRangeException("TIMESTAMPTZ interval days overflow int64 microseconds");
    const int64_t day_us = eff_d * us_per_day;

    ClientContext &cli = state.exec_ctx.client; Value cal, tzv;
    if (cli.TryGetCurrentSetting("Calendar", cal) && !cal.IsNull() && StringUtil::Lower(cal.GetValue<string>()) != "gregorian") return false;
    std::string zone = (cli.TryGetCurrentSetting("TimeZone", tzv) && !tzv.IsNull()) ? tzv.GetValue<string>() : "UTC";
    if (eff_m == 0LL && eff_d == 0LL) { out_col = RunAddMonthsAndMicrosI64(state, tz_col, 0LL, eff_us, LogicalType::TIMESTAMP_TZ); return true; }
    if (IsUtcTimezoneName(zone)) {
        if ((eff_us > 0LL && day_us > std::numeric_limits<int64_t>::max() - eff_us) ||
            (eff_us < 0LL && day_us < std::numeric_limits<int64_t>::min() - eff_us))
            throw OutOfRangeException("TIMESTAMPTZ interval microseconds overflow");
        out_col = RunAddMonthsAndMicrosI64(state, tz_col, eff_m, day_us + eff_us, LogicalType::TIMESTAMP_TZ); return true;
    }

    int64_t fixed_off = 0LL; DeviceColumn back_utc;
    if (TryParseFixedOffsetTimezoneMicros(zone, fixed_off)) {
        DeviceColumn loc = RunAddMonthsAndMicrosI64(state, tz_col, 0LL, fixed_off, LogicalType::TIMESTAMP);
        DeviceColumn sh = RunAddMonthsAndMicrosI64(state, loc, eff_m, day_us, LogicalType::TIMESTAMP);
        back_utc = RunAddMonthsAndMicrosI64(state, sh, 0LL, -fixed_off, LogicalType::TIMESTAMP_TZ);
    } else {
        DeviceColumn loc;
        if (!RunTzdbConvertOnGpu(state, tz_col, zone, TENZZA_TZ_TO_LOCAL_TS, LogicalType::TIMESTAMP, loc)) return false;
        DeviceColumn sh = RunAddMonthsAndMicrosI64(state, loc, eff_m, day_us, LogicalType::TIMESTAMP);
        if (!RunTzdbConvertOnGpu(state, sh, zone, TENZZA_TZ_FROM_LOCAL_TS, LogicalType::TIMESTAMP_TZ, back_utc)) return false;
    }
    out_col = (eff_us != 0LL) ? RunAddMonthsAndMicrosI64(state, back_utc, 0LL, eff_us, LogicalType::TIMESTAMP_TZ) : std::move(back_utc);
    return true;
}

static DeviceColumn EvalRangeTargetColumnOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                               const Expression &bound_expr, const Expression &order_expr,
                                               const DeviceColumn &orig_order_col) {
    const LogicalType &tt = order_expr.return_type;
    if (tt.id() == LogicalTypeId::TIMESTAMP_TZ) {
        bool is_add = true, iv_null = false; interval_t iv;
        if (TryMatchRangeOrderArithInterval(bound_expr, &order_expr, is_add, iv, iv_null)) {
            if (iv_null) return MakeAllNullColumnOnGpu(tt, input.row_count, state.device_id);
            DeviceColumn tz_res;
            if (EvalTimestamptzAddIntervalOnGpu(state, orig_order_col, is_add, iv, tz_res)) return tz_res;
        }
    }
    DeviceColumn col = EvaluateExprOnGpu(state, input, bound_expr, ExprLoweringSite::PROJECTION);
    if (col.logical_type != tt && !(tt.id() == LogicalTypeId::DATE && col.logical_type.id() == LogicalTypeId::TIMESTAMP))
        col = CastColumnOnGpu(state, col, tt);
    EnsureFlatIfRef(col, state.device_id);
    return col;
}

static DeviceColumn ResolveRangeBoundViaAsofOnGpu(ExecRuntimeState &state, const DeviceColumn &s_pid,
                                                  const DeviceColumn &s_ord, const DeviceColumn &s_target,
                                                  const DeviceColumn &peer_lo, const DeviceColumn &peer_hi,
                                                  const DeviceColumn &nn_lo, const DeviceColumn &nn_hi,
                                                  bool is_start, bool order_desc) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinAsof()) throw NotImplementedException("tenzza_join_asof_eval unavailable for GPU RANGE window");
    const uint64_t n = s_pid.row_count;
    TenzzaColumnView bv[2] = {s_pid.MakeView(), s_ord.MakeView()}, pv[2] = {s_pid.MakeView(), s_target.MakeView()};
    TenzzaTableDesc bd{}, pd{}; bd.num_cols = pd.num_cols = 2u; bd.row_count = pd.row_count = n; bd.cols = bv; pd.cols = pv;
    TenzzaJoinKeySpec eq{}; eq.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
    TenzzaAsofJoinPlanDesc ap{}; ap.join_kind = static_cast<int32_t>(TENZZA_JOIN_LEFT); ap.num_equi_keys = 1u;
    ap.equi_keys_or_null = &eq; ap.build_asof_col_idx = ap.probe_asof_col_idx = 1u;
    ap.asof_cmp_op = (is_start != order_desc) ? static_cast<uint8_t>(TENZZA_JOIN_CMP_LE) : static_cast<uint8_t>(TENZZA_JOIN_CMP_GE);
    DeviceColumn mb = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    DeviceBuffer dp(n * sizeof(int32_t), state.device_id);
    TenzzaJoinResultDesc jr{}; jr.capacity_pairs = n; jr.d_probe_row_ids_out = dp.As<int32_t>(); jr.d_build_row_ids_out = mb.data.As<int32_t>();
    ThrowOnJoinStatus(api.join_asof_eval(&bd, &pd, &ap, &jr, state.device_id));
    if (jr.out_match_count != n) throw InternalException("GPU ASOF range bound returned unexpected row count");
    state.RecordKernelLaunch(1ULL); mb.has_nulls = false;

    const DeviceColumn &peer_edge = is_start ? peer_lo : peer_hi, &miss_edge = is_start ? nn_hi : nn_lo;
    DeviceColumn hit = GatherColumn(peer_edge, mb.data.As<int32_t>(), n, true, state.device_id);
    DeviceColumn raw = EvalBinaryOp(state, hit, miss_edge, TENZZA_EOP_COALESCE, TENZZA_DTYPE_I32, LogicalType::INTEGER, 0u, true);
    if (!s_target.has_nulls) return raw;
    DeviceColumn is_n = EvalUnaryOp(state, s_target, TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    return RunI32SelectWin(state, is_n, peer_edge, raw);
}

DeviceColumn ComputeWindowPermutation(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundWindowExpression &wexpr, const DeviceColumn &dense_pid,
                                      std::vector<DeviceColumn> &orig_ords, std::vector<DeviceColumn> &sort_ords) {
    const uint64_t n = input.row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw OutOfRangeException("GPU window exceeds 32-bit row-ID limit");
    orig_ords.reserve(wexpr.orders.size()); sort_ords.reserve(wexpr.orders.size());
    for (size_t o = 0u; o < wexpr.orders.size(); ++o) {
        CheckNonBinaryCollationOrThrow(*wexpr.orders[o].expression);
        DeviceColumn oc = EvaluateExprOnGpu(state, input, *wexpr.orders[o].expression, ExprLoweringSite::PROJECTION);
        DeviceColumn sc = ShareColumn(oc);
        if (sc.IsNativeNested()) sc = EncodeNativeNestedSortKeyOnGpu(sc, state.device_id);
        else if (sc.logical_type.id() == LogicalTypeId::INTERVAL || sc.logical_type.id() == LogicalTypeId::TIME_TZ)
            sc = MakeTemporalComparisonKey(state, sc);
        else EnsureFlatIfRef(sc, state.device_id);
        EnsureFlatIfRef(oc, state.device_id);
        orig_ords.push_back(std::move(oc)); sort_ords.push_back(std::move(sc));
    }

    std::vector<DeviceColumn> sk_cols; std::vector<uint32_t> sk_flags;
    sk_cols.push_back(ShareColumn(dense_pid)); sk_flags.push_back(EncodeSortFlags(false, false));
    if (sort_ords.size() <= 14u) {
        for (size_t o = 0u; o < sort_ords.size(); ++o) {
            sk_cols.push_back(ShareColumn(sort_ords[o]));
            sk_flags.push_back(EncodeOrderFlags(wexpr.orders[o].type, wexpr.orders[o].null_order));
        }
    } else {
        DeviceColumn r = RankCompositeSpan(state, n, 0u, sort_ords.size(),
            [&](size_t i) -> DeviceColumn { return ShareColumn(sort_ords[i]); },
            [&](size_t i) -> uint32_t { return EncodeOrderFlags(wexpr.orders[i].type, wexpr.orders[i].null_order); });
        EnsureFlatOnGpu(r, state.device_id);
        sk_cols.push_back(std::move(r)); sk_flags.push_back(EncodeSortFlags(false, false));
    }

    DeviceColumn permutation = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    uint64_t sorted_out_n = 0ULL;
    SortKeysToPerm(state, sk_cols, sk_flags, n, permutation.data.As<uint32_t>(), sorted_out_n);
    if (sorted_out_n != n) throw InternalException("GPU window multi-key sort returned unexpected row count");
    permutation.has_nulls = false;
    return permutation;
}

static DeviceColumn WindowTupleHash(ExecRuntimeState &state, const DeviceTable &input,
                                    const std::vector<DeviceColumn> &columns);

// Hash each list element independently. A MAP stores key and value columns
// at the element level, exactly the fields of DuckDB's entry STRUCT.
static DeviceColumn WindowSequenceHashes(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceTable elements;
    elements.device_id = state.device_id;
    auto result = ShareColumn(col);
    result.nested_children.clear();
    result.nested_schema_hash = 0;
    if (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const uint32_t dim = col.fixed_vec_dim;
        if (!dim || col.row_count > std::numeric_limits<uint64_t>::max() / sizeof(uint64_t) / dim)
            throw OutOfRangeException("Invalid array partition size");
        elements.row_count = col.row_count * dim;
        // Fixed vectors keep their data on the parent and optional
        // per-element validity on a flat child.
        auto child = col.nested_children.empty() ? DeviceColumn() : ShareColumn(col.nested_children[0]);
        child.logical_type = ArrayType::GetChildType(col.logical_type);
        child.dtype = col.fixed_vec_elem_dtype;
        child.data = col.data.Share();
        child.row_count = elements.row_count;
        child.device_id = state.device_id;
        elements.columns.push_back(std::move(child));
        auto hashes = WindowTupleHash(state, elements, elements.columns);
        result.logical_type = LogicalType::ARRAY(LogicalType::UBIGINT, dim);
        result.fixed_vec_elem_dtype = TENZZA_DTYPE_U64;
        result.data = std::move(hashes.data);
    } else {
        if (col.nested_children.empty() || col.offsets.Empty())
            throw InternalException("Missing list or map partition buffers");
        elements.row_count = col.nested_children[0].row_count;
        for (const auto &child : col.nested_children)
            if (child.row_count != elements.row_count) throw InternalException("Unaligned map entry columns");
        result.dtype = TENZZA_DTYPE_LIST;
        result.storage_kind = TENZZA_STORAGE_NESTED_LIST;
        result.logical_type = LogicalType::LIST(LogicalType::UBIGINT);
        result.nested_children.push_back(WindowTupleHash(state, elements, col.nested_children));
    }
    return result;
}

// Struct fields continue the outer tuple. A sequence continues it once
// per child hash, rather than once for the entire sequence.
static void AppendWindowHashFields(ExecRuntimeState &state, const DeviceColumn &col,
                                   std::vector<char> &tags, std::vector<DeviceColumn> &values) {
    if (col.logical_type.id() == LogicalTypeId::STRUCT && !col.nested_children.empty()) {
        for (const auto &field : col.nested_children) AppendWindowHashFields(state, field, tags, values);
        return;
    }
    if (col.logical_type.id() == LogicalTypeId::LIST || col.logical_type.id() == LogicalTypeId::ARRAY ||
        col.logical_type.id() == LogicalTypeId::MAP) {
        tags.push_back(static_cast<char>(::tenzza::common::hash::kTupleHashSequence));
        values.push_back(WindowSequenceHashes(state, col));
        return;
    }
    uint8_t tag = 0;
    if (!ResolveHashArgTag(col.logical_type, tag))
        throw NotImplementedException("[OWNER:PLAN_ADMIT] Unsupported window partition hash type: " + col.logical_type.ToString());
    tags.push_back(static_cast<char>(tag));
    values.push_back(ShareColumn(col));
}

static DeviceColumn WindowTupleHash(ExecRuntimeState &state, const DeviceTable &input,
                                    const std::vector<DeviceColumn> &columns) {
    if (!input.row_count)
        return AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64, 0, 0, false, state.device_id);
    CheckQueryCancelled(state.exec_ctx.client);
    std::vector<char> tags;
    std::vector<DeviceColumn> values;
    for (const auto &col : columns) AppendWindowHashFields(state, col, tags, values);
    // Continue wide tuples from the previous accumulator. A pair of
    // independently hashed tuples would have a different association.
    DeviceColumn hash;
    for (size_t first = 0; first < values.size();) {
        const size_t count = std::min<size_t>(values.size() - first,
            ::tenzza::common::hash::kTupleHashInputs - (first ? 1u : 0u));
        std::vector<const DeviceColumn *> cols;
        std::vector<char> codes;
        if (first) {
            cols.push_back(&hash);
            codes.push_back(static_cast<char>(::tenzza::common::hash::kTupleHashPrefix));
        }
        for (size_t i = first; i < first + count; ++i) {
            cols.push_back(&values[i]);
            codes.push_back(tags[i]);
        }
        DeviceColumn next;
        if (!dyn_dispatch::ExecDynOpOnGpu(state, input, TENZZA_STR_DYN_HASH_MULTI, cols, codes.data(),
                static_cast<uint32_t>(codes.size()), LogicalType::UBIGINT, TENZZA_DTYPE_U64, "expr.hash_multi", next))
            throw NotImplementedException("[OWNER:PLAN_ADMIT] Unsupported window partition hash");
        hash = std::move(next);
        first += count;
    }
    if (hash.row_count != input.row_count) throw InternalException("Window hash count mismatch");
    return hash;
}

// WindowHashGroup passes the radix bucket cardinality to every partition
// in that bucket. Use the original partition expressions, before dense IDs.
static DeviceColumn WindowPayloadRows(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundWindowExpression &w, const DeviceColumn &perm,
                                      const std::vector<DeviceColumn> &partitions) {
    auto hash = WindowTupleHash(state, input, partitions);
    const auto layout = WindowPayloadLayout(state.exec_ctx.client, w, input.row_count);
    GpuProg p;
    const auto masked = p.Bin(TENZZA_EOP_BIT_AND, p.In(hash), p.Const(TENZZA_DTYPE_U64, layout.mask), TENZZA_DTYPE_U64);
    const auto bin = p.Bin(TENZZA_EOP_BIT_SHR, masked, p.Const(TENZZA_DTYPE_U64, layout.shift), TENZZA_DTYPE_U64);
    auto ids = p.Run(state, p.Cast(bin, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
    auto counts = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, layout.bins, 0, false, state.device_id);
    auto dst = counts.MakeMutableView();
    CheckPrimStatus(GetPrimitivesApi().histogram_scatter(ids.data.As<uint32_t>(), nullptr, input.row_count,
                    layout.bins, &dst, state.device_id), "WindowFrame:payload_sizes");
    state.RecordKernelLaunch(1ULL);
    auto sorted = GatherColumn(ids, perm.data.As<int32_t>(), input.row_count, false, state.device_id);
    return GatherColumn(counts, sorted.data.As<int32_t>(), input.row_count, false, state.device_id);
}

void ComputeSortedWindowFrameBounds(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundWindowExpression &wexpr, SortedWindowFrame &out_frame) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t n = input.row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw OutOfRangeException("Framed GPU window exceeds 32-bit row-ID limit");
    out_frame.n = n;

    std::vector<DeviceColumn> part_cols; part_cols.reserve(wexpr.partitions.size());
    for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
        CheckNonBinaryCollationOrThrow(*wexpr.partitions[p]);
        part_cols.push_back(EvaluateExprOnGpu(state, input, *wexpr.partitions[p], ExprLoweringSite::GROUP_BY_KEY));
    }
    DeviceColumn dense_pid; std::vector<DeviceColumn> unused_u; uint64_t num_parts = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, part_cols, n, dense_pid, unused_u, num_parts))
        throw NotImplementedException("Failed to assign GPU partition IDs for framed window");
    EnsureFlatOnGpu(dense_pid, state.device_id);

    std::vector<DeviceColumn> orig_ords, sort_ords;
    out_frame.perm_i32 = ComputeWindowPermutation(state, input, wexpr, dense_pid, orig_ords, sort_ords);

    DeviceColumn arange_i32 = MakeArangeI32(state, n);
    DeviceColumn sk_u32 = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, n, 0ULL, false, state.device_id);
    out_frame.inv_perm_i32 = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    TenzzaColumnView perm_u32 = out_frame.perm_i32.MakeView(), skv = sk_u32.MakeMutableView(); perm_u32.dtype = TENZZA_DTYPE_U32;
    CheckPrimStatus(papi.radix_sort(&perm_u32, arange_i32.data.As<uint32_t>(), EncodeSortFlags(false, false),
                                    &skv, out_frame.inv_perm_i32.data.As<uint32_t>(), state.device_id),
                    "ComputeSortedWindowFrameBounds:inv_perm");
    state.RecordKernelLaunch(1ULL); out_frame.inv_perm_i32.has_nulls = false;

    out_frame.s_pid = GatherColumn(dense_pid, out_frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
    EnsureFlatOnGpu(out_frame.s_pid, state.device_id); out_frame.s_pid.has_nulls = false;

    auto compute_run_bounds = [&](const DeviceColumn &sorted_key, DeviceColumn &lo_out, DeviceColumn &hi_out,
                                  DeviceColumn *grp_id_out, DeviceColumn *starts_out, DeviceColumn *ends_out) {
        DeviceColumn ukeys, lens, starts, ends; uint64_t nruns = 0ULL;
        ComputeRleRuns(state, sorted_key, ukeys, lens, starts, nruns, &ends);
        auto rep_col = [&](const DeviceColumn &src, const char *tag) -> DeviceColumn {
            DeviceColumn dst = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
            TenzzaColumnView sv = src.MakeView(), dv = dst.MakeMutableView();
            CheckPrimStatus(papi.repeat_interleave(&sv, lens.data.As<uint32_t>(), n, &dv, state.device_id), tag);
            state.RecordKernelLaunch(1ULL); dst.has_nulls = false; return dst;
        };
        lo_out = rep_col(starts, "ComputeSortedWindowFrameBounds:rep_lo");
        hi_out = rep_col(ends, "ComputeSortedWindowFrameBounds:rep_hi");
        if (grp_id_out) *grp_id_out = rep_col(MakeArangeI32(state, nruns), "ComputeSortedWindowFrameBounds:rep_gid");
        if (starts_out) *starts_out = std::move(starts);
        if (ends_out) *ends_out = std::move(ends);
    };
    compute_run_bounds(out_frame.s_pid, out_frame.part_lo, out_frame.part_hi, nullptr, nullptr, nullptr);

    const auto moving = PlanMovingQuantile(wexpr, n);
    if (!part_cols.empty() && moving.max_rows) {
        // Each radix bucket contains at least the entire SQL partition and
        // at most all input rows. Hash only if that interval crosses a bound.
        bool need_hash = static_cast<uint64_t>(moving.max_rows) < n;
        if (!need_hash) {
            auto size = RunBinaryI32OpWin(state, out_frame.part_hi, out_frame.part_lo, TENZZA_EOP_SUBTRACT);
            need_hash = AnyTrueOnGpu(state, EvalConstOrCastOp(state, size, TENZZA_EOP_LESS_THAN,
                TENZZA_DTYPE_I32, moving.min_rows, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN, true));
        }
        if (need_hash)
            out_frame.payload_rows = WindowPayloadRows(state, input, wexpr, out_frame.perm_i32, part_cols);
    }

    DeviceColumn peer_gid, peer_starts, peer_ends;
    const bool need_grp = IsGroupsBoundaryWindow(wexpr.start) || IsGroupsBoundaryWindow(wexpr.end);
    if (wexpr.orders.empty()) {
        out_frame.peer_lo = ShareColumn(out_frame.part_lo); out_frame.peer_hi = ShareColumn(out_frame.part_hi);
    } else {
        std::vector<DeviceColumn> pkeys; pkeys.reserve(1u + sort_ords.size());
        pkeys.push_back(ShareColumn(out_frame.s_pid));
        for (size_t o = 0u; o < sort_ords.size(); ++o)
            pkeys.push_back(GatherColumn(sort_ords[o], out_frame.perm_i32.data.As<int32_t>(), n, false, state.device_id));
        DeviceColumn pid64; std::vector<DeviceColumn> pu; uint64_t np = 0ULL;
        if (!AssignDenseGroupIdsOnGpu(state, pkeys, n, pid64, pu, np))
            throw NotImplementedException("Failed to assign GPU peer IDs for framed window");
        EnsureFlatOnGpu(pid64, state.device_id); pid64.has_nulls = false;
        compute_run_bounds(pid64, out_frame.peer_lo, out_frame.peer_hi,
                           need_grp ? &peer_gid : nullptr, need_grp ? &peer_starts : nullptr, need_grp ? &peer_ends : nullptr);
    }

    DeviceColumn s_ord0, nn_lo, nn_hi;
    if (IsRangeOffsetBoundaryWindow(wexpr.start) || IsRangeOffsetBoundaryWindow(wexpr.end)) {
        s_ord0 = GatherColumn(orig_ords[0], out_frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        EnsureFlatOnGpu(s_ord0, state.device_id);
        if (!s_ord0.has_nulls) { nn_lo = ShareColumn(out_frame.part_lo); nn_hi = ShareColumn(out_frame.part_hi); }
        else if (wexpr.orders[0].null_order == OrderByNullType::NULLS_FIRST) {
            DeviceColumn fo = GatherColumn(s_ord0, out_frame.part_lo.data.As<int32_t>(), n, false, state.device_id);
            DeviceColumn fn = EvalUnaryOp(state, fo, TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
            nn_lo = RunI32SelectWin(state, fn, GatherColumn(out_frame.peer_hi, out_frame.part_lo.data.As<int32_t>(), n, false, state.device_id), out_frame.part_lo);
            nn_hi = ShareColumn(out_frame.part_hi);
        } else {
            DeviceColumn li = RunUnaryI32OpWin(state, out_frame.part_hi, TENZZA_EOP_SUBTRACT, 1LL);
            DeviceColumn lo = GatherColumn(s_ord0, li.data.As<int32_t>(), n, false, state.device_id);
            DeviceColumn ln = EvalUnaryOp(state, lo, TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
            nn_lo = ShareColumn(out_frame.part_lo);
            nn_hi = RunI32SelectWin(state, ln, GatherColumn(out_frame.peer_lo, li.data.As<int32_t>(), n, false, state.device_id), out_frame.part_hi);
        }
    }

    DeviceColumn p_first_peer, p_last_peer;
    if (need_grp) {
        p_first_peer = GatherColumn(peer_gid, out_frame.part_lo.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn li = RunUnaryI32OpWin(state, out_frame.part_hi, TENZZA_EOP_SUBTRACT, 1LL);
        p_last_peer = GatherColumn(peer_gid, li.data.As<int32_t>(), n, false, state.device_id);
    }

    auto eval_nonneg_off = [&](const Expression &expr, const char *err_msg) -> DeviceColumn {
        DeviceColumn orig = EvaluateExprOnGpu(state, input, expr, ExprLoweringSite::PROJECTION);
        if (orig.logical_type.id() != LogicalTypeId::BIGINT) orig = CastColumnOnGpu(state, orig, LogicalType::BIGINT);
        EnsureFlatIfRef(orig, state.device_id);
        DeviceColumn off = GatherColumn(orig, out_frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        EnsureFlatOnGpu(off, state.device_id);
        if (AnyTrueOnGpu(state, EvalConstOrCastOp(state, off, TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_I64, 0LL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN)))
            throw OutOfRangeException(err_msg);
        return off;
    };
    auto eval_rows_bound = [&](const Expression &expr, bool is_start, bool is_prec) -> DeviceColumn {
        DeviceColumn off = eval_nonneg_off(expr, is_prec ? "Invalid ROWS PRECEDING value" : "Invalid ROWS FOLLOWING value");
        DeviceColumn base = CastColumnOnGpu(state, is_start ? ShareColumn(arange_i32) : RunUnaryI32OpWin(state, arange_i32, TENZZA_EOP_ADD, 1LL), LogicalType::BIGINT);
        DeviceColumn plo = CastColumnOnGpu(state, out_frame.part_lo, LogicalType::BIGINT), phi = CastColumnOnGpu(state, out_frame.part_hi, LogicalType::BIGINT);
        GpuProg p;
        const uint8_t rb = p.In(base), ro = p.In(off), rl = p.In(plo), rh = p.In(phi);
        const uint8_t cl = p.Bin(TENZZA_EOP_LEAST, ro, p.I64(static_cast<int64_t>(n + 1ULL)), TENZZA_DTYPE_I64);
        const uint8_t mv = p.Bin(is_prec ? TENZZA_EOP_SUBTRACT : TENZZA_EOP_ADD, rb, cl, TENZZA_DTYPE_I64);
        const uint8_t r2 = p.Bin(TENZZA_EOP_LEAST, p.Bin(TENZZA_EOP_GREATEST, mv, rl, TENZZA_DTYPE_I64), rh, TENZZA_DTYPE_I64);
        DeviceColumn res = p.Run(state, p.Cast(r2, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
        if (off.has_nulls && AnyTrueOnGpu(state, EvalUnaryOp(state, off, TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN)))
            throw InvalidInputException("Frame offset cannot be NULL");
        return res;
    };
    auto eval_groups_bound = [&](const Expression &expr, bool is_start, bool is_prec) -> DeviceColumn {
        DeviceColumn off = eval_nonneg_off(expr, is_prec ? "Invalid GROUPS PRECEDING value" : "Invalid GROUPS FOLLOWING value");
        GpuProg cp; const uint8_t r0 = cp.In(off);
        const uint8_t cl = cp.Bin(TENZZA_EOP_LEAST, r0, cp.I64(static_cast<int64_t>(n + 1ULL)), TENZZA_DTYPE_I64);
        DeviceColumn off32 = cp.Run(state, cp.Cast(cl, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER);
        DeviceColumn tp = RunBinaryI32OpWin(state, peer_gid, off32, is_prec ? TENZZA_EOP_SUBTRACT : TENZZA_EOP_ADD);
        DeviceColumn clp = RunClampI32(state, tp, p_first_peer, p_last_peer);
        DeviceColumn g = GatherColumn(is_start ? peer_starts : peer_ends, clp.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn ov = EvalCmpOp(state, tp, is_start ? p_last_peer : p_first_peer, is_start ? TENZZA_EOP_GREATER_THAN : TENZZA_EOP_LESS_THAN);
        DeviceColumn pos = RunI32SelectWin(state, ov, is_start ? out_frame.part_hi : out_frame.part_lo, g);
        if (off.has_nulls)
            pos = RunI32SelectWin(state, EvalUnaryOp(state, off, TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN),
                                  is_start ? out_frame.peer_lo : out_frame.peer_hi, pos);
        return pos;
    };
    auto eval_boundary = [&](WindowBoundary b, const Expression *bexpr, bool is_start) -> DeviceColumn {
        switch (b) {
        case WindowBoundary::UNBOUNDED_PRECEDING: return ShareColumn(out_frame.part_lo);
        case WindowBoundary::UNBOUNDED_FOLLOWING: return ShareColumn(out_frame.part_hi);
        case WindowBoundary::CURRENT_ROW_ROWS: return is_start ? ShareColumn(arange_i32) : RunUnaryI32OpWin(state, arange_i32, TENZZA_EOP_ADD, 1LL);
        case WindowBoundary::CURRENT_ROW_RANGE: case WindowBoundary::CURRENT_ROW_GROUPS: return ShareColumn(is_start ? out_frame.peer_lo : out_frame.peer_hi);
        case WindowBoundary::EXPR_PRECEDING_ROWS: return eval_rows_bound(*bexpr, is_start, true);
        case WindowBoundary::EXPR_FOLLOWING_ROWS: return eval_rows_bound(*bexpr, is_start, false);
        case WindowBoundary::EXPR_PRECEDING_GROUPS: return eval_groups_bound(*bexpr, is_start, true);
        case WindowBoundary::EXPR_FOLLOWING_GROUPS: return eval_groups_bound(*bexpr, is_start, false);
        case WindowBoundary::EXPR_PRECEDING_RANGE: case WindowBoundary::EXPR_FOLLOWING_RANGE: {
            const bool is_prec = (b == WindowBoundary::EXPR_PRECEDING_RANGE), desc = (wexpr.orders[0].type == OrderType::DESCENDING);
            DeviceColumn to = EvalRangeTargetColumnOnGpu(state, input, *bexpr, *wexpr.orders[0].expression, orig_ords[0]);
            DeviceColumn st = GatherColumn(to, out_frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
            DeviceColumn co = (s_ord0.logical_type.id() == LogicalTypeId::DATE && st.logical_type.id() == LogicalTypeId::TIMESTAMP)
                ? CastColumnOnGpu(state, s_ord0, LogicalType::TIMESTAMP)
                : ((s_ord0.logical_type.id() == LogicalTypeId::INTERVAL || s_ord0.logical_type.id() == LogicalTypeId::TIME_TZ)
                    ? (st = MakeTemporalComparisonKey(state, st), MakeTemporalComparisonKey(state, s_ord0))
                    : ShareColumn(s_ord0));
            EnsureFlatOnGpu(co, state.device_id); EnsureFlatOnGpu(st, state.device_id);
            if (AnyTrueOnGpu(state, EvalCmpOp(state, st, co, (is_prec != desc) ? TENZZA_EOP_GREATER_THAN : TENZZA_EOP_LESS_THAN)))
                throw OutOfRangeException(is_prec ? "Invalid RANGE PRECEDING value" : "Invalid RANGE FOLLOWING value");
            return ResolveRangeBoundViaAsofOnGpu(state, out_frame.s_pid, co, st, out_frame.peer_lo, out_frame.peer_hi, nn_lo, nn_hi, is_start, desc);
        }
        default: throw NotImplementedException("Unsupported window frame boundary in framed GPU window");
        }
    };

    out_frame.frame_lo = eval_boundary(wexpr.start, wexpr.start_expr.get(), true);
    out_frame.frame_hi = RunBinaryI32OpWin(state, eval_boundary(wexpr.end, wexpr.end_expr.get(), false), out_frame.frame_lo, TENZZA_EOP_GREATEST);

    switch (wexpr.exclude_clause) {
    case WindowExcludeMode::NO_OTHER:
        out_frame.num_spans = 1; out_frame.span_lo[0] = ShareColumn(out_frame.frame_lo); out_frame.span_hi[0] = ShareColumn(out_frame.frame_hi); break;
    case WindowExcludeMode::CURRENT_ROW: {
        DeviceColumn sp1 = RunUnaryI32OpWin(state, arange_i32, TENZZA_EOP_ADD, 1LL);
        out_frame.num_spans = 2; out_frame.span_lo[0] = ShareColumn(out_frame.frame_lo);
        out_frame.span_hi[0] = RunClampI32(state, arange_i32, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_lo[1] = RunClampI32(state, sp1, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_hi[1] = ShareColumn(out_frame.frame_hi); break;
    }
    case WindowExcludeMode::GROUP:
        out_frame.num_spans = 2; out_frame.span_lo[0] = ShareColumn(out_frame.frame_lo);
        out_frame.span_hi[0] = RunClampI32(state, out_frame.peer_lo, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_lo[1] = RunClampI32(state, out_frame.peer_hi, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_hi[1] = ShareColumn(out_frame.frame_hi); break;
    case WindowExcludeMode::TIES: {
        DeviceColumn sp1 = RunUnaryI32OpWin(state, arange_i32, TENZZA_EOP_ADD, 1LL);
        out_frame.num_spans = 3; out_frame.span_lo[0] = ShareColumn(out_frame.frame_lo);
        out_frame.span_hi[0] = RunClampI32(state, out_frame.peer_lo, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_lo[1] = RunClampI32(state, arange_i32, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_hi[1] = RunClampI32(state, sp1, out_frame.span_lo[1], out_frame.frame_hi);
        out_frame.span_lo[2] = RunClampI32(state, out_frame.peer_hi, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_hi[2] = ShareColumn(out_frame.frame_hi); break;
    }
    default: throw NotImplementedException("Unsupported window EXCLUDE mode");
    }
}

DeviceColumn EvalSpanSumFromPrefixWin(ExecRuntimeState &state, const SortedWindowFrame &frame, const DeviceColumn &psum) {
    const uint64_t n = frame.n; const uint8_t dt = static_cast<uint8_t>(psum.dtype);
    DeviceColumn acc;
    for (int k = 0; k < frame.num_spans; ++k) {
        DeviceColumn ph = GatherColumn(psum, frame.span_hi[k].data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn pl = GatherColumn(psum, frame.span_lo[k].data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn diff = EvalBinaryOp(state, ph, pl, TENZZA_EOP_SUBTRACT, dt, psum.logical_type);
        acc = (k == 0) ? std::move(diff) : EvalBinaryOp(state, acc, diff, TENZZA_EOP_ADD, dt, psum.logical_type);
    }
    acc.has_nulls = false; return acc;
}

DeviceColumn BuildSortedActiveFlagI64Win(ExecRuntimeState &state, const DeviceTable &input,
                                         const SortedWindowFrame &frame, const DeviceColumn *s_val_or_null,
                                         const Expression *filter_or_null) {
    const uint64_t n = frame.n;
    DeviceColumn s_flag;
    if (filter_or_null) {
        CheckNonBinaryCollationOrThrow(*filter_or_null);
        DeviceColumn fc = EvaluateExprOnGpu(state, input, *filter_or_null, ExprLoweringSite::AGG_FILTER);
        if (fc.dtype != TENZZA_DTYPE_BOOL) fc = CastColumnOnGpu(state, fc, LogicalType::BOOLEAN);
        EnsureFlatIfRef(fc, state.device_id);
        DeviceColumn sf = GatherColumn(fc, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        s_flag = EvalUnaryOp(state, sf, TENZZA_EOP_IS_TRUE, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    }
    if (s_val_or_null && s_val_or_null->has_nulls) {
        DeviceColumn nn = EvalUnaryOp(state, *s_val_or_null, TENZZA_EOP_IS_NOT_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        s_flag = (s_flag.row_count == 0ULL) ? std::move(nn) : EvalBinaryOp(state, s_flag, nn, TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    }
    if (s_flag.row_count == 0ULL) return MakeConstantColumnOnGpu(Value::BIGINT(1LL), LogicalType::BIGINT, n, state.device_id);
    GpuProg b2i; const uint8_t rb = b2i.In(s_flag);
    return b2i.Run(state, b2i.Sel(rb, b2i.I64(1LL), b2i.I64(0LL), TENZZA_DTYPE_I64), TENZZA_DTYPE_I64, LogicalType::BIGINT, true);
}

} // namespace tenzza
} // namespace duckdb
