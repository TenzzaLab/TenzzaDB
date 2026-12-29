// SPDX-License-Identifier: Apache-2.0
// Window quantile and DISTINCT changes are licensed under LicenseRef-MITNAR-1.0.
// Native GPU execution for framed / cumulative / sliding window DISTINCT & extended
// window aggregates (O(N log N) zero-expansion cumulative DISTINCT, O(N) 3-limb I128
// calendar RANGE prefix sum, and general GPU frame-expansion grouped execution).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/ops_window_framed_distinct.hpp"

#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/composite_keys.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_m4_internal.hpp"
#include "executor/ops_window_distinct.hpp"
#include "executor/ops_window_frame_bounds.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <algorithm>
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

static const uint64_t kPairBatchBudget = 16000000ULL;

inline std::string CanonicalWindowAggName(const BoundWindowExpression &win) {
    return win.aggregate ? CanonicalizeDuckDbFuncName(win.aggregate->name) : std::string();
}

bool HasNonFiniteOrLargeF64Win(ExecRuntimeState &state, const DeviceColumn &col, double max_abs, bool check_mag) {
    if (col.row_count == 0ULL) return false;
    GpuProg p;
    const uint8_t x = p.In(col), d = p.Bin(TENZZA_EOP_SUBTRACT, x, x, TENZZA_DTYPE_F64);
    uint8_t r = p.Un(TENZZA_EOP_IS_NOT_TRUE, p.Bin(TENZZA_EOP_EQUAL, d, p.F64(0.0), TENZZA_DTYPE_BOOL), TENZZA_DTYPE_BOOL);
    if (check_mag) r = p.Bin(TENZZA_EOP_OR, r, p.Bin(TENZZA_EOP_GREATER_THAN, p.Un(TENZZA_EOP_ABS, x, TENZZA_DTYPE_F64), p.F64(max_abs), TENZZA_DTYPE_BOOL), TENZZA_DTYPE_BOOL);
    return AnyTrueOnGpu(state, p.Run(state, r, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN));
}

// O(N) zero-expansion core evaluator over precomputed SortedWindowFrame.
bool EvalZeroExpansionCoreWindow(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundWindowExpression &wexpr, const SortedWindowFrame &frame, DeviceColumn &out_orig) {
    const uint64_t n = frame.n;
    auto finish = [&](DeviceColumn sr) -> bool {
        if (sr.logical_type != wexpr.return_type) sr = CastColumnOnGpu(state, sr, wexpr.return_type);
        out_orig = GatherColumn(sr, frame.inv_perm_i32.data.As<int32_t>(), n, false, state.device_id);
        state.RecordVariant("window.general_t1", "window_general_t1"); return true;
    };

    if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE || wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        if (wexpr.ignore_nulls || wexpr.children.empty() || !wexpr.children[0]) return false;
        DeviceColumn vo = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::PROJECTION);
        DeviceColumn sv = GatherColumn(vo, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        vo = DeviceColumn();
        DeviceColumn pick = MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, n, state.device_id);
        if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE) {
            for (int k = frame.num_spans - 1; k >= 0; --k)
                pick = RunI32SelectWin(state, EvalCmpOp(state, frame.span_lo[k], frame.span_hi[k], TENZZA_EOP_LESS_THAN), frame.span_lo[k], pick);
        } else {
            for (int k = 0; k < frame.num_spans; ++k)
                pick = RunI32SelectWin(state, EvalCmpOp(state, frame.span_lo[k], frame.span_hi[k], TENZZA_EOP_LESS_THAN),
                                       RunUnaryI32OpWin(state, frame.span_hi[k], TENZZA_EOP_SUBTRACT, 1LL), pick);
        }
        return finish(GatherColumn(sv, pick.data.As<int32_t>(), n, true, state.device_id));
    }

    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate || wexpr.distinct ||
        !wexpr.arg_orders.empty() || wexpr.ignore_nulls) return false;
    const std::string lname = CanonicalWindowAggName(wexpr);

    if (lname == "count_star" || (lname == "count" && wexpr.children.empty())) {
        if (!wexpr.filter_expr) {
            DeviceColumn acc = MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER, n, state.device_id);
            for (int k = 0; k < frame.num_spans; ++k)
                acc = RunBinaryI32OpWin(state, acc, RunBinaryI32OpWin(state, frame.span_hi[k], frame.span_lo[k], TENZZA_EOP_SUBTRACT), TENZZA_EOP_ADD);
            return finish(std::move(acc));
        }
        return finish(EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, BuildSortedActiveFlagI64Win(state, input, frame, nullptr, wexpr.filter_expr.get()))));
    }
    if (lname == "count" && wexpr.children.size() == 1u && wexpr.children[0]) {
        if (wexpr.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
            out_orig = MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n, state.device_id);
            state.RecordVariant("window.general_t1", "window_general_t1"); return true;
        }
        DeviceColumn v = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        if (v.IsStoreRef() && !v.has_nulls) {
            return finish(EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, BuildSortedActiveFlagI64Win(state, input, frame, nullptr, wexpr.filter_expr.get()))));
        }
        DeviceColumn sv = GatherColumn(v, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        v = DeviceColumn();
        if (sv.has_nulls) EnsureFlatNonNested(sv, state.device_id);
        return finish(EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, BuildSortedActiveFlagI64Win(state, input, frame, &sv, wexpr.filter_expr.get()))));
    }

    const bool sum = lname == "sum" || lname == "sum_no_overflow";
    if ((!sum && lname != "avg") || wexpr.children.size() != 1u || !wexpr.children[0]) return false;
    const auto &in_t = wexpr.children[0]->return_type;
    const auto rt = wexpr.return_type.id();
    if (in_t.id() == LogicalTypeId::SQLNULL) { out_orig = MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id); state.RecordVariant("window.general_t1", "window_general_t1"); return true; }
    const bool exact_avg = !sum && rt == LogicalTypeId::DOUBLE && (in_t.IsIntegral() || in_t.id() == LogicalTypeId::DECIMAL);

    // Floating inputs keep a floating prefix. For scaled integers the prefix
    // difference must be taken before conversion, even for a one-row frame.
    if (!exact_avg && (rt == LogicalTypeId::DOUBLE || rt == LogicalTypeId::FLOAT)) {
        if (in_t.id() == LogicalTypeId::HUGEINT || in_t.id() == LogicalTypeId::UHUGEINT || (in_t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(in_t) > 18u)) return false;
        DeviceColumn v = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        if (v.logical_type.id() != LogicalTypeId::DOUBLE) v = CastColumnOnGpu(state, v, LogicalType::DOUBLE);
        EnsureFlatIfRef(v, state.device_id);
        DeviceColumn sv = GatherColumn(v, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn act = BuildSortedActiveFlagI64Win(state, input, frame, &sv, wexpr.filter_expr.get());
        DeviceColumn s_cnt = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, act));
        GpuProg mp; const uint8_t ra = mp.In(act), rv = mp.In(sv), c0 = mp.F64(0.0);
        DeviceColumn mv = mp.Run(state, mp.Bin(TENZZA_EOP_ADD, mp.Sel(mp.Bin(TENZZA_EOP_GREATER_THAN, ra, mp.I64(0LL), TENZZA_DTYPE_BOOL), rv, c0, TENZZA_DTYPE_F64), c0, TENZZA_DTYPE_F64),
                                 TENZZA_DTYPE_F64, LogicalType::DOUBLE, true);
        if (HasNonFiniteOrLargeF64Win(state, mv, 1e12, true)) return false;
        DeviceColumn psum = ComputePaddedExclusivePrefixSumWin(state, mv);
        if (HasNonFiniteOrLargeF64Win(state, psum, 0.0, false)) return false;
        DeviceColumn s_sum = EvalSpanSumFromPrefixWin(state, frame, psum);
        GpuProg fp; const uint8_t rc = fp.In(s_cnt), rs = fp.In(s_sum);
        const uint8_t ok = fp.Bin(TENZZA_EOP_GREATER_THAN, rc, fp.I64(0LL), TENZZA_DTYPE_BOOL);
        uint8_t vr = (lname == "avg") ? fp.Bin(TENZZA_EOP_DIVIDE, rs, fp.Cast(rc, TENZZA_DTYPE_F64), TENZZA_DTYPE_F64) : rs;
        DeviceColumn sr = fp.Run(state, fp.Sel(ok, fp.Bin(TENZZA_EOP_ADD, vr, fp.F64(0.0), TENZZA_DTYPE_F64), fp.ConstNull(TENZZA_DTYPE_F64), TENZZA_DTYPE_F64),
                                 TENZZA_DTYPE_F64, LogicalType::DOUBLE);
        if (sr.logical_type != wexpr.return_type) {
            sr = CastColumnOnGpu(state, sr, wexpr.return_type);
            if (sr.logical_type.id() == LogicalTypeId::FLOAT)
                sr = EvalConstOrCastOp(state, sr, TENZZA_EOP_ADD, TENZZA_DTYPE_F32, 0LL, TENZZA_DTYPE_F32, wexpr.return_type);
        }
        return finish(std::move(sr));
    }

    // Three signed limbs suffice for any 64-bit value over a 32-bit row domain.
    if (exact_avg || (sum && (rt == LogicalTypeId::HUGEINT ||
        (rt == LogicalTypeId::DECIMAL && wexpr.return_type.InternalType() == PhysicalType::INT128)))) {
        const bool is_dec = in_t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(in_t) <= 18u &&
            (exact_avg || (rt == LogicalTypeId::DECIMAL && DecimalType::GetScale(in_t) == DecimalType::GetScale(wexpr.return_type)));
        const bool is_i64 = (in_t.id() == LogicalTypeId::TINYINT || in_t.id() == LogicalTypeId::SMALLINT || in_t.id() == LogicalTypeId::INTEGER || in_t.id() == LogicalTypeId::BIGINT);
        if (!is_dec && !is_i64) return false;
        DeviceColumn v = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT); EnsureFlatIfRef(v, state.device_id);
        DeviceColumn vi;
        if (is_dec && v.dtype == TENZZA_DTYPE_I64) { vi = ShareColumn(v); vi.logical_type = LogicalType::BIGINT; }
        else if (is_dec) { DeviceColumn raw = ShareColumn(v); raw.logical_type = (v.dtype == TENZZA_DTYPE_I16) ? LogicalType::SMALLINT : LogicalType::INTEGER; vi = CastColumnOnGpu(state, raw, LogicalType::BIGINT); }
        else vi = (v.dtype == TENZZA_DTYPE_I64) ? ShareColumn(v) : CastColumnOnGpu(state, v, LogicalType::BIGINT);
        DeviceColumn sv = GatherColumn(vi, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn act = BuildSortedActiveFlagI64Win(state, input, frame, &sv, wexpr.filter_expr.get());
        DeviceColumn s_cnt = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, act));
        GpuProg mp; const uint8_t ra = mp.In(act), rv = mp.In(sv), c0 = mp.I64(0LL);
        DeviceColumn mv = mp.Run(state, mp.Sel(mp.Bin(TENZZA_EOP_GREATER_THAN, ra, c0, TENZZA_DTYPE_BOOL), rv, c0, TENZZA_DTYPE_I64), TENZZA_DTYPE_I64, LogicalType::BIGINT, true);

        v = DeviceColumn(); vi = DeviceColumn(); sv = DeviceColumn(); act = DeviceColumn();
        static const int64_t kB = (1LL << 21);
        auto split = [&](const DeviceColumn &x, DeviceColumn &q, DeviceColumn &r) {
            q = EvalConstOrCastOp(state, x, TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, kB, TENZZA_DTYPE_I64, LogicalType::BIGINT, true);
            GpuProg rp; const uint8_t rx = rp.In(x), rq = rp.In(q);
            r = rp.Run(state, rp.Bin(TENZZA_EOP_SUBTRACT, rx, rp.Bin(TENZZA_EOP_MULTIPLY, rq, rp.I64(kB), TENZZA_DTYPE_I64), TENZZA_DTYPE_I64), TENZZA_DTYPE_I64, LogicalType::BIGINT, true);
        };
        DeviceColumn q0, l0, l2, l1; split(mv, q0, l0); split(q0, l2, l1); mv = DeviceColumn(); q0 = DeviceColumn();
        auto span_sum = [&](const DeviceColumn &x) { return EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, x)); };
        l0 = span_sum(l0); l1 = span_sum(l1); l2 = span_sum(l2);
        GpuProg rec; const uint8_t rc = rec.In(s_cnt), r0 = rec.In(l0), r1 = rec.In(l1), r2 = rec.In(l2);
        const uint8_t b128 = rec.Cast(rec.I64(kB), TENZZA_DTYPE_I128), acc = rec.Cast(r2, TENZZA_DTYPE_I128);
        rec.Bin(TENZZA_EOP_MULTIPLY, acc, b128, TENZZA_DTYPE_I128, 0u, 0u, acc);
        rec.Bin(TENZZA_EOP_ADD, acc, rec.Cast(r1, TENZZA_DTYPE_I128), TENZZA_DTYPE_I128, 0u, 0u, acc);
        rec.Bin(TENZZA_EOP_MULTIPLY, acc, b128, TENZZA_DTYPE_I128, 0u, 0u, acc);
        rec.Bin(TENZZA_EOP_ADD, acc, rec.Cast(r0, TENZZA_DTYPE_I128), TENZZA_DTYPE_I128, 0u, 0u, acc);
        if (exact_avg) {
            auto partial = rec.Run(state, acc, TENZZA_DTYPE_I128, LogicalType::HUGEINT);
            return finish(agg_sink_detail::FinalizeMorselAvg(state, partial, s_cnt, in_t));
        }
        const uint8_t valid = rec.Bin(TENZZA_EOP_GREATER_THAN, rc, rec.I64(0LL), TENZZA_DTYPE_BOOL);
        return finish(rec.Run(state, rec.Sel(valid, acc, rec.ConstNull(TENZZA_DTYPE_I128), TENZZA_DTYPE_I128),
                              TENZZA_DTYPE_I128, wexpr.return_type));
    }
    return false;
}

// Tier-1 O(N log N) zero-expansion GPU cumulative DISTINCT for COUNT / SUM / AVG(DISTINCT x).
bool ExecuteCumulativeDistinctO_NlogN(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundWindowExpression &wexpr, DeviceColumn &out_orig) {
    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate || !wexpr.distinct ||
        wexpr.start != WindowBoundary::UNBOUNDED_PRECEDING || wexpr.start_expr ||
        wexpr.exclude_clause != WindowExcludeMode::NO_OTHER || wexpr.ignore_nulls ||
        !wexpr.arg_orders.empty() || wexpr.children.size() != 1u || !wexpr.children[0]) return false;
    const std::string lname = CanonicalWindowAggName(wexpr);
    const bool is_cnt = (lname == "count"), is_sum = (lname == "sum" || lname == "sum_no_overflow"), is_avg = (lname == "avg" && wexpr.return_type.id() == LogicalTypeId::DOUBLE);
    if (!is_cnt && !is_sum && !is_avg) return false;
    const uint64_t n = input.row_count;
    if (wexpr.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
        out_orig = is_cnt ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n, state.device_id) : MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window"); return true;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi(); const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasGroupedAgg()) return false;

    DeviceColumn val_orig;
    if (!(is_cnt && EvalCompositeDistinctArgOnGpu(state, input, *wexpr.children[0], val_orig))) {
        CheckNonBinaryCollationOrThrow(*wexpr.children[0]);
        val_orig = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
    }

    SortedWindowFrame frame; ComputeSortedWindowFrameBounds(state, input, wexpr, frame);
    DeviceColumn s_val = GatherColumn(val_orig, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
    DeviceColumn s_nn_opt;
    const bool deferred_nn = s_val.has_nulls && s_val.IsIndexedStoreRef() && val_orig.IsDirectStoreRef();
    if (deferred_nn) {
        DeviceColumn nn_orig = EvalUnaryOp(state, val_orig, TENZZA_EOP_IS_NOT_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        s_nn_opt = GatherColumn(nn_orig, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
    }
    if (is_cnt) val_orig = DeviceColumn();
    if (!deferred_nn && s_val.has_nulls && s_val.IsIndexedStoreRef()) EnsureFlatNonNested(s_val, state.device_id);
    DeviceColumn act_u8 = CastColumnOnGpu(state, BuildSortedActiveFlagI64Win(state, input, frame, deferred_nn ? nullptr : &s_val, wexpr.filter_expr.get()), LogicalType::BOOLEAN);
    if (deferred_nn) act_u8 = EvalBinaryOp(state, act_u8, s_nn_opt, TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    s_nn_opt = DeviceColumn();
    EnsureFlatOnGpu(act_u8, state.device_id);
    DeviceBuffer d_surv_s(n * sizeof(uint32_t), state.device_id); uint64_t surv_n = 0ULL;
    CheckPrimStatus(papi.select_nonzero(act_u8.data.As<uint8_t>(), nullptr, n, d_surv_s.As<uint32_t>(), &surv_n, state.device_id), "CumulativeDistinct:select_surv");
    act_u8 = DeviceColumn();
    state.RecordKernelLaunch(1ULL);
    if (surv_n == 0ULL) {
        out_orig = is_cnt ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n, state.device_id) : MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window"); return true;
    }

    // Single-pass GROUP BY (p_pid, p_val) -> MIN(surv_pos) without materializing unused keys or pair_gid.
    DeviceTable pair_tbl; pair_tbl.row_count = surv_n; pair_tbl.device_id = state.device_id;
    pair_tbl.columns.reserve(3u);
    pair_tbl.columns.push_back(GatherColumn(frame.s_pid, d_surv_s.As<int32_t>(), surv_n, false, state.device_id));
    DeviceColumn p_val = GatherColumn(s_val, d_surv_s.As<int32_t>(), surv_n, false, state.device_id);
    s_val = DeviceColumn();
    if (p_val.IsNativeNested()) p_val = EncodeNativeNestedSortKeyOnGpu(p_val, state.device_id);
    else if (p_val.logical_type.id() == LogicalTypeId::INTERVAL || p_val.logical_type.id() == LogicalTypeId::TIME_TZ)
        p_val = MakeTemporalComparisonKey(state, p_val);
    else if (p_val.IsTransientDict()) EnsureFlatOnGpu(p_val, state.device_id);
    else if (p_val.IsIndexedStoreRef() && !p_val.CanUseIndexedFlexStr()) EnsureFlatOnGpu(p_val, state.device_id);
    pair_tbl.columns.push_back(std::move(p_val));
    pair_tbl.columns.push_back(WrapI32Buf(std::move(d_surv_s), surv_n, state.device_id));

    std::vector<TenzzaAggKeySpec> ksp(2u);
    std::memset(&ksp[0], 0, 2u * sizeof(TenzzaAggKeySpec));
    ksp[0].col_idx = 0u; ksp[1].col_idx = 1u;
    std::vector<TenzzaAggSpec> asp(1u);
    std::memset(&asp[0], 0, sizeof(TenzzaAggSpec));
    asp[0].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_MIN); asp[0].value_col_idx = 2u;
    std::vector<LogicalType> olt(1u, LogicalType::INTEGER);
    std::vector<TenzzaDType> odt(1u, TENZZA_DTYPE_I32);
    std::vector<uint64_t> ovc(1u, 0ULL);
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool use_a5 = (surv_n > 4000000ULL) &&
                        (pair_tbl.columns[1].dtype == TENZZA_DTYPE_VARCHAR ||
                         (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
                          hr < plan::MemoryBoundedPolicy::kTightHeadroom5GiB));
    int32_t vhint = use_a5 ? TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED : TENZZA_AGG_VARIANT_AUTO;
    DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc ares{};
    bool unsup = false;
    ops_detail::RunGroupedAggWithRetry(state, pair_tbl, ksp, asp, olt, odt, ovc, vhint, false, nullptr,
                                       d_rep, ok, oa, ares, nullptr, nullptr, nullptr,
                                       use_a5 ? &unsup : nullptr);
    if (unsup) {
        ops_detail::RunGroupedAggWithRetry(state, pair_tbl, ksp, asp, olt, odt, ovc, TENZZA_AGG_VARIANT_AUTO,
                                           false, nullptr, d_rep, ok, oa, ares);
    }
    pair_tbl = DeviceTable(); d_rep.Reset(); ok.clear();
    if (oa.empty()) return false;
    DeviceColumn first_s = std::move(oa[0]);
    first_s.row_count = ares.out_num_groups;

    DeviceColumn is_first = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, n, 0ULL, false, state.device_id);
    CheckPrimStatus(papi.device_memset(is_first.data.Data(), 0, n * sizeof(int64_t), state.device_id), "CumulativeDistinct:zero_is_first");
    TenzzaColumnView ifv = is_first.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(first_s.data.As<uint32_t>(), nullptr, first_s.row_count, static_cast<uint32_t>(n), &ifv, state.device_id), "CumulativeDistinct:scatter_is_first");
    state.RecordKernelLaunch(1ULL); is_first.has_nulls = false;
    if (is_cnt) {
        DeviceColumn sc = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, is_first));
        if (sc.logical_type != wexpr.return_type) sc = CastColumnOnGpu(state, sc, wexpr.return_type);
        out_orig = GatherColumn(sc, frame.inv_perm_i32.data.As<int32_t>(), n, false, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window"); return true;
    }

    DeviceColumn if_orig = GatherColumn(is_first, frame.inv_perm_i32.data.As<int32_t>(), n, false, state.device_id), ar = MakeArangeI32(state, n);
    GpuProg mp; const uint8_t r0 = mp.In(if_orig), r1 = mp.In(ar);
    DeviceColumn gm = mp.Run(state, mp.Sel(mp.Bin(TENZZA_EOP_GREATER_THAN, r0, mp.I64(0LL), TENZZA_DTYPE_BOOL), r1, mp.I32(-1), TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER);
    DeviceColumn masked = GatherColumn(val_orig, gm.data.As<int32_t>(), n, true, state.device_id);

    const idx_t stbl = PickNextSyntheticTableIndex(input.bindings, 3000000ULL, 31ULL);
    DeviceTable work_in = ShareTable(input); const LogicalType vlt = masked.logical_type;
    work_in.columns.push_back(std::move(masked)); work_in.bindings.push_back(ColumnBinding(stbl, 0));
    unique_ptr<Expression> cp = wexpr.Copy(); BoundWindowExpression &wn = cp->Cast<BoundWindowExpression>();
    wn.distinct = false; wn.filter_expr.reset(); wn.children[0] = make_uniq<BoundColumnRefExpression>(vlt, ColumnBinding(stbl, 0));
    std::string m4f; TenzzaWindowFrameKind fk = TENZZA_WIN_FRAME_UNSUPPORTED; TenzzaWindowExtFrameSpec ext{}; TenzzaWindowFunc fnk = TENZZA_WIN_SUM_I128;
    if (ClassifyM4GeneralWindowFrame(wn, fk, ext, m4f) && TryMapWindowFunctionKind(wn, fnk, m4f)) {
        out_orig = ExecuteM4GeneralWindowExprOnGpu(state, work_in, wn, fnk, fk, ext); return true;
    }
    return EvalZeroExpansionCoreWindow(state, work_in, wn, frame, out_orig);
}

// The skip list appends equal keys and removes the rightmost equal key.
// The signs of zero therefore form a stack. For a trailing ROWS frame,
// each zero writes the depth it occupies when it first enters. An ASOF
// lookup recovers the most recent writer of a depth, even across batches.
struct MovingZeros {
    DeviceColumn active, depth, base, writers, positions, through, nan_rows;

    bool keep_current = false;

    // Empty frames leave DuckDB's skip list untouched. Find the last
    // nonempty frame before each peer boundary, including filtered gaps.
    static DeviceColumn PreviousFrame(ExecRuntimeState &state, const SortedWindowFrame &frame,
                                      const DeviceColumn &included) {
        const uint64_t n = frame.n;
        auto counts = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, included));
        auto present = EvalConstOrCastOp(state, counts, TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_I64, 0,
                                         TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN, true);
        DeviceBuffer ids(n * sizeof(int32_t), state.device_id);
        uint64_t kept = 0;
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(present.data.As<uint8_t>(), nullptr, n,
                        ids.As<uint32_t>(), &kept, state.device_id), "MovingQuantile:nonempty");
        state.RecordKernelLaunch(1ULL);
        if (!kept) return DeviceColumn();
        auto prefix = ComputePaddedExclusivePrefixSumWin(state, CastColumnOnGpu(state, present, LogicalType::BIGINT));
        auto end = GatherColumn(prefix, frame.peer_hi.data.As<int32_t>(), n, false, state.device_id);
        auto ordinal = RunUnaryI32OpWin(state, CastColumnOnGpu(state, end, LogicalType::INTEGER), TENZZA_EOP_SUBTRACT, 1);
        // A row that writes a zero always has a nonempty current frame.
        ordinal = RunUnaryI32OpWin(state, ordinal, TENZZA_EOP_GREATEST, 0);
        return GatherColumn(WrapI32Buf(std::move(ids), kept, state.device_id), ordinal.data.As<int32_t>(),
                            n, false, state.device_id);
    }

    // EXCLUDE TIES retains a temporary current item. At the peer boundary
    // it becomes permanent before the other peers are appended. Removing
    // an outgoing zero pops that item, preserving the older sign at its depth.
    void TieWriters(ExecRuntimeState &state, const SortedWindowFrame &frame, const DeviceColumn &included,
                    const DeviceColumn &sums, const DeviceColumn &prior, const DeviceColumn &offset,
                    const DeviceColumn &admitted) {
        auto prev = PreviousFrame(state, frame, included);
        if (!prev.row_count) return;
        const uint64_t n = frame.n;
        auto prev_zero = GatherColumn(active, prev.data.As<int32_t>(), n, false, state.device_id);
        auto prev_lo = GatherColumn(frame.frame_lo, prev.data.As<int32_t>(), n, false, state.device_id);
        auto old = GatherColumn(sums, prev_lo.data.As<int32_t>(), n, false, state.device_id);
        auto peers = GatherColumn(sums, frame.peer_lo.data.As<int32_t>(), n, false, state.device_id);
        auto same = EvalCmpOp(state, positions, prev, TENZZA_EOP_EQUAL);
        GpuProg m;
        const auto limit = m.Bin(TENZZA_EOP_LEAST, m.In(peers), m.In(prior), TENZZA_DTYPE_I32);
        const auto popped = m.Bin(TENZZA_EOP_GREATER_THAN, limit, m.In(old), TENZZA_DTYPE_BOOL);
        const auto lost = m.Bin(TENZZA_EOP_AND, popped, m.In(same), TENZZA_DTYPE_BOOL);
        const auto write = m.Bin(TENZZA_EOP_AND, m.In(admitted), m.Un(TENZZA_EOP_NOT, lost, TENZZA_DTYPE_BOOL),
                                 TENZZA_DTYPE_BOOL);
        auto valid = m.Run(state, write, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN, true);

        GpuProg p;
        const auto last = p.In(same);
        const auto extra = p.Bin(TENZZA_EOP_AND, p.In(prev_zero), p.Un(TENZZA_EOP_NOT, last, TENZZA_DTYPE_BOOL),
                                 TENZZA_DTYPE_BOOL);
        const auto appended = p.Bin(TENZZA_EOP_ADD, p.In(depth), p.Cast(extra, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32);
        const auto bottom = p.Bin(TENZZA_EOP_GREATEST, p.In(peers), p.In(prior), TENZZA_DTYPE_I32);
        const auto carried = p.Bin(TENZZA_EOP_ADD, bottom, p.I32(1), TENZZA_DTYPE_I32);
        auto levels = p.Run(state, p.Sel(last, carried, appended, TENZZA_DTYPE_I32),
                            TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
        writers = Keys(state, valid, levels, offset, -1);
    }

    void Prepare(ExecRuntimeState &state, const DeviceTable &input, const SortedWindowFrame &frame,
                 const BoundAggregateExpression &ba, const DeviceColumn &use_skip, const MovingQuantilePlan &moving) {
        const uint64_t n = frame.n;
        auto val = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        auto sorted = GatherColumn(val, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        EnsureFlatOnGpu(sorted, state.device_id);
        const bool single = sorted.dtype == TENZZA_DTYPE_F32;
        auto bits = ShareColumn(sorted);
        bits.dtype = single ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
        bits.logical_type = single ? LogicalType::INTEGER : LogicalType::BIGINT;
        const auto dt = static_cast<uint8_t>(bits.dtype);
        auto included = BuildSortedActiveFlagI64Win(state, input, frame, &sorted, ba.filter.get());
        GpuProg mask;
        const auto in_frame = mask.Bin(TENZZA_EOP_EQUAL, mask.In(included), mask.I64(1), TENZZA_DTYPE_BOOL);
        auto eligible = mask.Run(state, mask.Bin(TENZZA_EOP_AND, in_frame, mask.In(use_skip), TENZZA_DTYPE_BOOL),
                                 TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN, true);
        // The skip list rejects a NaN on insertion. A filtered row or
        // a row beyond the last frame end is never inserted.
        GpuProg check;
        const auto mag = check.Bin(TENZZA_EOP_BIT_AND, check.In(bits),
                                   check.Const(dt, single ? INT32_MAX : INT64_MAX), dt);
        const auto bad = check.Bin(TENZZA_EOP_GREATER_THAN, mag,
                                   check.Const(dt, single ? 0x7f800000 : 0x7ff0000000000000LL), TENZZA_DTYPE_BOOL);
        auto invalid = check.Run(state, check.Bin(TENZZA_EOP_AND, bad, check.In(eligible), TENZZA_DTYPE_BOOL),
                                 TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        if (AnyTrueOnGpu(state, invalid)) nan_rows = std::move(invalid);
        if (moving.trailing_width < 0) return;
        auto negzero = EvalConstOrCastOp(state, bits, TENZZA_EOP_EQUAL, dt, single ? INT32_MIN : INT64_MIN,
                                         TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        if (!AnyTrueOnGpu(state, negzero)) return;
        GpuProg p;
        const auto eq = p.Bin(TENZZA_EOP_EQUAL, p.In(sorted), p.Const(sorted.dtype, 0), TENZZA_DTYPE_BOOL);
        active = p.Run(state, p.Bin(TENZZA_EOP_AND, p.In(eligible), p.Un(TENZZA_EOP_IS_TRUE, eq, TENZZA_DTYPE_BOOL),
                                      TENZZA_DTYPE_BOOL), TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN, true);
        auto prefix = ComputePaddedExclusivePrefixSumWin(state, CastColumnOnGpu(state, active, LogicalType::BIGINT));
        auto sums = CastColumnOnGpu(state, prefix, LogicalType::INTEGER);
        positions = MakeArangeI32(state, n);
        auto after = RunUnaryI32OpWin(state, positions, TENZZA_EOP_ADD, 1);
        depth = GatherColumn(sums, after.data.As<int32_t>(), n, false, state.device_id);
        auto before = GatherColumn(sums, frame.frame_lo.data.As<int32_t>(), n, false, state.device_id);
        // Adding the partition start keeps depth keys disjoint and within INT32_MAX.
        base = RunBinaryI32OpWin(state, frame.part_lo, before, TENZZA_EOP_SUBTRACT);
        // An item s first enters when the trailing end reaches s. Bound
        // probes to the last included row, also for EXCLUDE CURRENT ROW.
        auto start = RunUnaryI32OpWin(state, positions, TENZZA_EOP_SUBTRACT, moving.trailing_width);
        auto admitted = ShareColumn(active);
        if (moving.peer_start_offset >= 0) {
            // A group-excluded source s enters at max(peer_hi[s], s + end).
            // If it has already expired at that point it never writes.
            auto release = RunUnaryI32OpWin(state, frame.peer_hi, TENZZA_EOP_SUBTRACT, moving.peer_start_offset);
            start = RunBinaryI32OpWin(state, start, release, TENZZA_EOP_GREATEST);
            auto fits = EvalCmpOp(state, start, positions, TENZZA_EOP_LESS_THAN_OR_EQUAL);
            admitted = EvalBinaryOp(state, active, fits, TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        }
        start = RunBinaryI32OpWin(state, start, frame.part_lo, TENZZA_EOP_GREATEST);
        auto prior = GatherColumn(sums, start.data.As<int32_t>(), n, false, state.device_id);
        auto offset = RunBinaryI32OpWin(state, frame.part_lo, prior, TENZZA_EOP_SUBTRACT);
        keep_current = moving.keep_current;
        if (keep_current) TieWriters(state, frame, included, sums, prior, offset, admitted);
        else writers = Keys(state, admitted, depth, offset, -1);
        through = RunUnaryI32OpWin(state, frame.span_hi[0], TENZZA_EOP_SUBTRACT, 1);
    }

    static DeviceColumn Keys(ExecRuntimeState &state, const DeviceColumn &valid, const DeviceColumn &levels,
                             const DeviceColumn &offset, int32_t missing) {
        GpuProg p;
        const auto key = p.Bin(TENZZA_EOP_ADD, p.In(levels), p.In(offset), TENZZA_DTYPE_I32);
        return p.Run(state, p.Sel(p.In(valid), key, p.I32(missing), TENZZA_DTYPE_I32),
                     TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
    }

    DeviceColumn Remap(ExecRuntimeState &state, const DeviceColumn &sources, const DeviceColumn &outputs,
                       uint64_t first) const {
        const uint64_t n = sources.row_count;
        auto rows = RunUnaryI32OpWin(state, outputs, TENZZA_EOP_ADD, static_cast<int64_t>(first));
        auto end = GatherColumn(through, rows.data.As<int32_t>(), n, false, state.device_id);
        auto valid = GatherColumn(active, sources.data.As<int32_t>(), n, false, state.device_id);
        if (keep_current) {
            auto permanent = EvalCmpOp(state, sources, rows, TENZZA_EOP_NOT_EQUAL);
            valid = EvalBinaryOp(state, valid, permanent, TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        }
        auto levels = GatherColumn(depth, sources.data.As<int32_t>(), n, false, state.device_id);
        auto offset = GatherColumn(base, rows.data.As<int32_t>(), n, false, state.device_id);
        auto keys = Keys(state, valid, levels, offset, 0);
        TenzzaColumnView build[] = {writers.MakeView(), positions.MakeView()}, probe[] = {keys.MakeView(), end.MakeView()};
        TenzzaTableDesc bd{}, pd{}; bd.num_cols = pd.num_cols = 2u; bd.cols = build; pd.cols = probe;
        bd.row_count = writers.row_count; pd.row_count = n;
        TenzzaJoinKeySpec eq{}; eq.cmp_op = TENZZA_JOIN_CMP_EQ;
        TenzzaAsofJoinPlanDesc ap{}; ap.join_kind = TENZZA_JOIN_LEFT; ap.num_equi_keys = 1u;
        ap.equi_keys_or_null = &eq; ap.build_asof_col_idx = ap.probe_asof_col_idx = 1u;
        ap.asof_cmp_op = TENZZA_JOIN_CMP_GE;
        auto match = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
        DeviceBuffer dp(n * sizeof(int32_t), state.device_id);
        TenzzaJoinResultDesc jr{}; jr.capacity_pairs = n;
        jr.d_probe_row_ids_out = dp.As<int32_t>(); jr.d_build_row_ids_out = match.data.As<int32_t>();
        const auto &api = GetNativeAnalyticalApi();
        if (!api.HasJoinAsof()) throw NotImplementedException("ASOF required by moving quantile");
        ThrowOnJoinStatus(api.join_asof_eval(&bd, &pd, &ap, &jr, state.device_id));
        if (jr.out_match_count != n) throw InternalException("Invalid moving quantile row count");
        state.RecordKernelLaunch(1ULL);
        return RunI32SelectWin(state, valid, match, sources);
    }
};

DeviceColumn ExecuteViaFrameExpansionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                           const BoundWindowExpression &wexpr, const SortedWindowFrame &frame) {
    const PrimitivesApiTable &papi = GetPrimitivesApi(); const uint64_t n = frame.n;
    DeviceColumn span_len_u32[3], row_len_i64;
    for (int k = 0; k < frame.num_spans; ++k) {
        DeviceColumn li = RunBinaryI32OpWin(state, frame.span_hi[k], frame.span_lo[k], TENZZA_EOP_SUBTRACT);
        span_len_u32[k] = CastColumnOnGpu(state, li, LogicalType::UINTEGER); EnsureFlatOnGpu(span_len_u32[k], state.device_id);
        DeviceColumn l64 = CastColumnOnGpu(state, li, LogicalType::BIGINT);
        row_len_i64 = (k == 0) ? std::move(l64) : EvalBinaryOp(state, row_len_i64, l64, TENZZA_EOP_ADD, TENZZA_DTYPE_I64, LogicalType::BIGINT);
    }
    uint64_t total_pairs = 0ULL;
    DeviceColumn row_psum = ComputePaddedExclusivePrefixSumWin(state, CastColumnOnGpu(state, row_len_i64, LogicalType::UBIGINT), &total_pairs);

    bool synthetic_fl = false;
    unique_ptr<BoundAggregateExpression> ba_proto = BuildFramedWindowAggProto(wexpr, synthetic_fl);

    const bool zero_on_empty = IsZeroOnEmptyAggregate(*ba_proto);
    if (total_pairs == 0ULL) { state.RecordVariant("window.native_gpu", "native_window"); return MakeEmptyAggDefaultColumnOnGpu(state, *ba_proto, n); }

    const auto moving = PlanMovingQuantile(wexpr, n);
    DeviceColumn use_skip, use_tree;
    MovingZeros zeros;
    unique_ptr<BoundAggregateExpression> tree_proto;
    if (moving.max_rows) {
        auto sizes = frame.payload_rows.row_count ? ShareColumn(frame.payload_rows)
                                                  : RunBinaryI32OpWin(state, frame.part_hi, frame.part_lo, TENZZA_EOP_SUBTRACT);
        GpuProg p;
        const auto m = p.In(sizes);
        const auto lower = p.Bin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, m, p.I32(moving.min_rows), TENZZA_DTYPE_BOOL);
        const auto upper = p.Bin(TENZZA_EOP_LESS_THAN_OR_EQUAL, m, p.I32(moving.max_rows), TENZZA_DTYPE_BOOL);
        use_skip = p.Run(state, p.Bin(TENZZA_EOP_AND, lower, upper, TENZZA_DTYPE_BOOL),
                          TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN, true);
        if (AnyTrueOnGpu(state, use_skip)) {
            if (moving.floating) zeros.Prepare(state, input, frame, *ba_proto, use_skip, moving);
            unique_ptr<BoundAggregateExpression> asc(static_cast<BoundAggregateExpression *>(ba_proto->Copy().release()));
            if (BindAscendingWindowQuantile(*asc)) {
                auto tree = EvalUnaryOp(state, use_skip, TENZZA_EOP_NOT, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
                if (AnyTrueOnGpu(state, tree)) { tree_proto = std::move(ba_proto); use_tree = std::move(tree); }
                ba_proto = std::move(asc);
            }
        }
    }

    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t pair_budget =
        (hr == 0ULL) ? 524288ULL : ((hr < (2ULL << 30)) ? 2000000ULL : ((hr < (4ULL << 30)) ? 4000000ULL : ((hr < (6ULL << 30)) ? 8000000ULL : kPairBatchBudget)));
    std::vector<std::pair<uint64_t, uint64_t>> batches;
    if (total_pairs <= pair_budget) batches.push_back(std::make_pair(0ULL, n));
    else {
        std::vector<uint64_t> hp(static_cast<size_t>(n + 1ULL), 0ULL);
        CheckPrimStatus(papi.memcpy_d2h(hp.data(), row_psum.data.Data(), (n + 1ULL) * sizeof(uint64_t), state.device_id), "FrameExpand:d2h_row_psum");
        for (uint64_t cur = 0ULL; cur < n; ) {
            auto it = std::upper_bound(hp.begin() + static_cast<ptrdiff_t>(cur + 1ULL), hp.end(), hp[static_cast<size_t>(cur)] + pair_budget);
            uint64_t end = std::max<uint64_t>(cur + 1ULL, static_cast<uint64_t>(it - hp.begin()) - 1ULL);
            batches.push_back(std::make_pair(cur, end)); cur = end;
        }
    }

    std::unordered_set<uint64_t> needed;
    CollectFramedAggNeededBindings(*ba_proto, needed);

    const idx_t stbl = PickNextSyntheticTableIndex(input.bindings, 2500000ULL, 29ULL);
    vector<LogicalType> pair_types(2u, LogicalType::INTEGER), out_one_type(1u, wexpr.return_type);
    vector<ColumnBinding> pair_binds{ColumnBinding(0, 0), ColumnBinding(0, 1)}, out_one_bind(1u, ColumnBinding(0, 0));
    std::vector<DeviceTable> batch_tables; DeviceColumn single_batch;

    for (size_t b = 0u; b < batches.size(); ++b) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t b_lo = batches[b].first, b_hi = batches[b].second, b_rows = b_hi - b_lo;
        const bool is_full = (b_lo == 0ULL && b_hi == n);
        DeviceBuffer b_rids; if (!is_full) { b_rids = MakeArangeI32OnGpu(static_cast<int64_t>(b_lo), b_rows, state.device_id); state.RecordKernelLaunch(1ULL); }
        DeviceColumn local_ar = MakeArangeI32(state, b_rows), b_lo_c[3], b_len_c[3], b_off_c[3];
        uint64_t b_tot[3] = {0ULL, 0ULL, 0ULL}, b_pairs = 0ULL;
        for (int k = 0; k < frame.num_spans; ++k) {
            b_lo_c[k] = is_full ? ShareColumn(frame.span_lo[k]) : GatherColumn(frame.span_lo[k], b_rids.As<int32_t>(), b_rows, false, state.device_id);
            b_len_c[k] = is_full ? ShareColumn(span_len_u32[k]) : GatherColumn(span_len_u32[k], b_rids.As<int32_t>(), b_rows, false, state.device_id);
            if (!is_full) EnsureFlatOnGpu(b_len_c[k], state.device_id);
            DeviceColumn ps = ComputePaddedExclusivePrefixSumWin(state, CastColumnOnGpu(state, b_len_c[k], LogicalType::UBIGINT), &b_tot[k]);
            b_pairs += b_tot[k];
            b_off_c[k] = GatherColumn(CastColumnOnGpu(state, ps, LogicalType::BIGINT), local_ar.data.As<int32_t>(), b_rows, false, state.device_id);
        }
        DeviceColumn batch_aligned;
        if (b_pairs == 0ULL) batch_aligned = MakeEmptyAggDefaultColumnOnGpu(state, *ba_proto, b_rows);
        else {
            std::vector<DeviceTable> stbls;
            for (int k = 0; k < frame.num_spans; ++k) {
                const uint64_t tk = b_tot[k]; if (tk == 0ULL) continue;
                DeviceColumn os = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, tk, 0ULL, false, state.device_id);
                TenzzaColumnView arv = local_ar.MakeView(), osv = os.MakeMutableView();
                CheckPrimStatus(papi.repeat_interleave(&arv, b_len_c[k].data.As<uint32_t>(), tk, &osv, state.device_id), "FrameExpand:repeat_out_s");
                state.RecordKernelLaunch(1ULL); os.has_nulls = false;
                DeviceColumn bl64 = CastColumnOnGpu(state, GatherColumn(b_lo_c[k], os.data.As<int32_t>(), tk, false, state.device_id), LogicalType::BIGINT);
                DeviceColumn soff = GatherColumn(b_off_c[k], os.data.As<int32_t>(), tk, false, state.device_id);
                DeviceColumn pi64 = CastColumnOnGpu(state, MakeArangeI32(state, tk), LogicalType::BIGINT);
                GpuProg ep; const uint8_t r0 = ep.In(bl64), r1 = ep.In(pi64), r2 = ep.In(soff);
                DeviceColumn es = ep.Run(state, ep.Cast(ep.Bin(TENZZA_EOP_ADD, r0, ep.Bin(TENZZA_EOP_SUBTRACT, r1, r2, TENZZA_DTYPE_I64), TENZZA_DTYPE_I64), TENZZA_DTYPE_I32),
                                         TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
                DeviceTable pt; pt.row_count = tk; pt.device_id = state.device_id; pt.bindings = pair_binds;
                pt.columns.push_back(std::move(os)); pt.columns.push_back(std::move(es)); stbls.push_back(std::move(pt));
            }
            DeviceTable ptbl = (stbls.size() == 1u) ? std::move(stbls[0]) : ConcatDeviceTablesOnGpu(state, stbls, pair_types, pair_binds);
            DeviceColumn os32 = std::move(ptbl.columns[0]), es32 = std::move(ptbl.columns[1]);
            EnsureFlatOnGpu(os32, state.device_id); EnsureFlatOnGpu(es32, state.device_id);
            if (zeros.nan_rows.row_count && AnyTrueOnGpu(state, GatherColumn(
                    zeros.nan_rows, es32.data.As<int32_t>(), b_pairs, false, state.device_id)))
                throw Exception(ExceptionType::EXECUTOR, "Moving quantile cannot insert a NaN into the skip list");
            if (zeros.writers.row_count) es32 = zeros.Remap(state, es32, os32, b_lo);
            DeviceColumn eorig = GatherColumn(frame.perm_i32, es32.data.As<int32_t>(), b_pairs, false, state.device_id); EnsureFlatOnGpu(eorig, state.device_id);
            DeviceTable exp_in; exp_in.row_count = b_pairs; exp_in.device_id = state.device_id;
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                const uint64_t k = (static_cast<uint64_t>(input.bindings[c].table_index) << 32u) | static_cast<uint64_t>(input.bindings[c].column_index);
                if (!needed.count(k)) continue;
                DeviceColumn gc = GatherColumn(input.columns[c], eorig.data.As<int32_t>(), b_pairs, false, state.device_id);
                if (!gc.CanUseIndexedFlexStr()) EnsureFlatNonNested(gc, state.device_id);
                exp_in.columns.push_back(std::move(gc)); exp_in.bindings.push_back(input.bindings[c]);
            }
            DeviceColumn os64 = CastColumnOnGpu(state, os32, LogicalType::BIGINT); EnsureFlatOnGpu(os64, state.device_id);
            exp_in.columns.push_back(std::move(os64)); exp_in.bindings.push_back(ColumnBinding(stbl, 0));

            unique_ptr<BoundAggregateExpression> ba(static_cast<BoundAggregateExpression *>(ba_proto->Copy().release()));
            const std::string lname = CanonicalFuncName(*ba);
            if (synthetic_fl || (!IsOrderInsensitiveAggName(lname) && (!ba->order_bys || ba->order_bys->orders.empty()))) {
                exp_in.columns.push_back(std::move(es32)); exp_in.bindings.push_back(ColumnBinding(stbl, 1));
                auto om = make_uniq<BoundOrderModifier>();
                om->orders.push_back(BoundOrderByNode((wexpr.type == ExpressionType::WINDOW_LAST_VALUE) ? OrderType::DESCENDING : OrderType::ASCENDING,
                    OrderByNullType::NULLS_LAST, make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(stbl, 1))));
                ba->order_bys = std::move(om);
            }
            if (lname == "count" && ba->IsDistinct() && ba->children.size() == 1u && ba->children[0]) {
                DeviceColumn cv;
                if (EvalCompositeDistinctArgOnGpu(state, exp_in, *ba->children[0], cv)) {
                    const LogicalType clt = cv.logical_type; exp_in.columns.push_back(std::move(cv)); exp_in.bindings.push_back(ColumnBinding(stbl, 2));
                    ba->children[0] = make_uniq<BoundColumnRefExpression>(clt, ColumnBinding(stbl, 2));
                }
            }
            auto reduce = [&](unique_ptr<BoundAggregateExpression> expr, DeviceTable &expanded) -> DeviceColumn {
                ExecNode agg_node;
                BuildWindowGroupedAggExecNode(std::move(expr), wexpr.return_type, stbl, b_rows, false,
                                              "Unsupported framed window aggregate: ", agg_node, &wexpr);
                DeviceTable agg_out;
                if (!ExecuteCustomDistinctAggregateNode(state, agg_node, agg_out, &expanded, DistinctAggSemantics::Window)) {
                    if (NodeHasM4GeneralAggregates(agg_node)) agg_out = ExecuteM4GeneralAggregateNode(state, agg_node, &expanded);
                    else if (!ExecuteExtendedOrGroupingSetsAggregate(state, agg_node, agg_out, &expanded))
                        throw NotImplementedException("GPU framed window grouped execution failed");
                }
                EnsureHostTableUploadedToGpu(state, agg_out);
                if (agg_out.columns.size() < 2u) throw InternalException("Framed window grouped aggregate returned invalid schema");
                return AlignColumnByDenseGroupIdOnGpu(state, agg_out.columns[0], agg_out.columns[1], b_rows, wexpr.return_type, zero_on_empty);
            };
            if (!tree_proto) batch_aligned = reduce(std::move(ba), exp_in);
            else {
                // Select the physical rows before evaluating either
                // aggregate. A discarded direction can otherwise convert
                // an out-of-range endpoint or evaluate a volatile input.
                auto mask = is_full ? ShareColumn(use_tree) : GatherColumn(
                    use_tree, b_rids.As<int32_t>(), b_rows, false, state.device_id);
                auto tree_rows = GatherColumn(mask, os32.data.As<int32_t>(), b_pairs, false, state.device_id);
                auto skip_rows = EvalUnaryOp(state, tree_rows, TENZZA_EOP_NOT, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
                auto select_rows = [&](DeviceTable &tbl, const DeviceColumn &selected) {
                    std::vector<DeviceColumn *> cols;
                    for (auto &col : tbl.columns) cols.push_back(&col);
                    CompactByMask(state, selected, cols, tbl.row_count);
                };
                auto other = ShareTable(exp_in);
                select_rows(exp_in, skip_rows);
                select_rows(other, tree_rows);
                auto tree = unique_ptr<BoundAggregateExpression>(static_cast<BoundAggregateExpression *>(tree_proto->Copy().release()));
                std::vector<DeviceTable> both(2);
                for (auto &t : both) { t.row_count = b_rows; t.device_id = state.device_id; t.bindings = out_one_bind; }
                if (!other.row_count) batch_aligned = reduce(std::move(ba), exp_in);
                else if (!exp_in.row_count) batch_aligned = reduce(std::move(tree), other);
                else {
                    both[0].columns.push_back(reduce(std::move(ba), exp_in));
                    both[1].columns.push_back(reduce(std::move(tree), other));
                    auto all = ConcatDeviceTablesOnGpu(state, both, out_one_type, out_one_bind);
                    auto second = RunUnaryI32OpWin(state, local_ar, TENZZA_EOP_ADD, b_rows);
                    auto ids = RunI32SelectWin(state, mask, second, local_ar);
                    batch_aligned = GatherColumn(all.columns[0], ids.data.As<int32_t>(), b_rows, false, state.device_id);
                }
            }
        }
        if (batches.size() == 1u) single_batch = std::move(batch_aligned);
        else { DeviceTable bt; bt.row_count = b_rows; bt.device_id = state.device_id; bt.bindings = out_one_bind; bt.columns.push_back(std::move(batch_aligned)); batch_tables.push_back(std::move(bt)); }
    }
    state.RecordVariant("window.native_gpu", "native_window");
    DeviceColumn aligned = (batches.size() == 1u) ? std::move(single_batch) : std::move(ConcatDeviceTablesOnGpu(state, batch_tables, out_one_type, out_one_bind).columns[0]);
    EnsureFlatNonNested(aligned, state.device_id);
    return GatherColumn(aligned, frame.inv_perm_i32.data.As<int32_t>(), n, false, state.device_id);
}

} // namespace

DeviceColumn ExecuteFramedWindowOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundWindowExpression &wexpr) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (input.row_count == 0ULL) { state.RecordVariant("window.native_gpu", "native_window"); return MakeEmptyColForWinType(wexpr.return_type, state.device_id); }
    std::vector<double> params;
    const int32_t kind = StreamingQuantileKind(wexpr, params);
    if (kind) {
        auto col = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        EnsureFlatForAgg(col, state.device_id);
        DeviceBuffer mask;
        if (wexpr.filter_expr)
            mask = m4_detail::PackFilterExprToBitmaskOnGpu(state, input, *wexpr.filter_expr, ExprLoweringSite::AGG_FILTER);
        const auto value = col.MakeView();
        const TenzzaMultiQuantileModeSpec spec{input.row_count, 1u, nullptr, mask.As<uint64_t>(),
            &value, kind, static_cast<uint32_t>(params.size()), params.data()};
        TenzzaColumnView raw{};
        DispatchAggMultiQuantileMode(spec, raw, state.device_id);
        auto result = AdoptNativeNestedColumn(raw, wexpr.return_type, state.device_id, GetNativeAnalyticalApi().agg_free_nested_output);
        state.RecordVariant("window.native_gpu", "streaming_quantile"); state.RecordKernelLaunch(1ULL);
        return result;
    }
    unique_ptr<Expression> stripped; const BoundWindowExpression *eff = &wexpr;
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE && wexpr.aggregate && !wexpr.ignore_nulls &&
        wexpr.children.size() == 1u && (wexpr.distinct || !wexpr.arg_orders.empty())) {
        const std::string l = CanonicalWindowAggName(wexpr);
        if (l == "min" || l == "max") {
            stripped = wexpr.Copy(); BoundWindowExpression &wn = stripped->Cast<BoundWindowExpression>();
            wn.distinct = false; wn.arg_orders.clear();
            TenzzaWindowFrameKind fk = TENZZA_WIN_FRAME_UNSUPPORTED; TenzzaWindowExtFrameSpec ext; std::string m4f;
            if (ClassifyM4GeneralWindowFrame(wn, fk, ext, m4f))
                return ExecuteM4GeneralWindowExprOnGpu(state, input, wn, (l == "min") ? TENZZA_WIN_MIN : TENZZA_WIN_MAX, fk, ext);
            eff = &wn;
        }
    }
    DeviceColumn fast_res;
    if (ExecuteCumulativeDistinctO_NlogN(state, input, *eff, fast_res)) return fast_res;
    SortedWindowFrame frame; ComputeSortedWindowFrameBounds(state, input, *eff, frame);
    if (EvalZeroExpansionCoreWindow(state, input, *eff, frame, fast_res)) return fast_res;
    return ExecuteViaFrameExpansionOnGpu(state, input, *eff, frame);
}

} // namespace tenzza
} // namespace duckdb
