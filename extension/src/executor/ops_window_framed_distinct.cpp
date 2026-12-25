// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for framed / cumulative / sliding window DISTINCT & extended
// window aggregates (O(N log N) zero-expansion cumulative DISTINCT, O(N) 3-limb I128
// calendar RANGE prefix sum, and general GPU frame-expansion grouped execution).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/ops_window_framed_distinct.hpp"

#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_window_distinct.hpp"
#include "executor/ops_window_frame_bounds.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

static const uint64_t kPairBatchBudget = 16000000ULL;

inline int64_t DoubleBitsWin(double v) {
    int64_t bits = 0LL;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline std::string CanonicalWindowAggName(const BoundWindowExpression &win) {
    if (!win.aggregate) return std::string();
    const AggregateFunction &af = *win.aggregate;
    return CanonicalizeDuckDbFuncName(af.name);
}

inline void EnsureFlatNonNested(DeviceColumn &col, int32_t dev) {
    if (!col.IsNativeNested() && (col.IsStoreRef() || col.IsTransientDict())) EnsureFlatOnGpu(col, dev);
}

bool HasNonFiniteOrLargeF64Win(ExecRuntimeState &state, const DeviceColumn &col,
                               double max_abs, bool check_magnitude) {
    if (col.row_count == 0ULL) return false;
    TenzzaExprProgramDesc cp{};
    cp.num_inputs = 1u; cp.output_dtype = TENZZA_DTYPE_BOOL;
    uint16_t pc = 0u;
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_SUBTRACT, 1u, 0u, 0u, TENZZA_DTYPE_F64);
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_F64, DoubleBitsWin(0.0));
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_EQUAL, 3u, 1u, 2u, TENZZA_DTYPE_BOOL);
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_IS_NOT_TRUE, 4u, 3u, 0u, TENZZA_DTYPE_BOOL);
    uint8_t out_reg = 4u;
    if (check_magnitude) {
        InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_ABS, 5u, 0u, 0u, TENZZA_DTYPE_F64);
        InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_CONSTANT, 6u, 0u, 0u, TENZZA_DTYPE_F64, DoubleBitsWin(max_abs));
        InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_GREATER_THAN, 7u, 5u, 6u, TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_OR, 8u, 4u, 7u, TENZZA_DTYPE_BOOL);
        out_reg = 8u;
    }
    cp.num_instructions = pc; cp.output_reg = out_reg; cp.max_live_regs = static_cast<uint8_t>(out_reg + 1u);
    DeviceColumn bad = RunCompiledProgramOnGpu(state, cp, std::vector<const DeviceColumn *>(1u, &col), LogicalType::BOOLEAN);
    if (bad.IsStoreRef() || bad.IsTransientDict()) EnsureFlatOnGpu(bad, state.device_id);
    DeviceBuffer d_tmp(bad.row_count * sizeof(uint32_t), state.device_id);
    uint64_t bad_cnt = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(bad.data.As<uint8_t>(), bad.has_nulls ? bad.valid_bits.As<uint64_t>() : nullptr,
                                                      bad.row_count, d_tmp.As<uint32_t>(), &bad_cnt, state.device_id),
                    "HasNonFiniteOrLargeF64Win:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    return bad_cnt > 0ULL;
}

inline DeviceColumn EvalI32LessThanWin(ExecRuntimeState &state, const DeviceColumn &a, const DeviceColumn &b) {
    TenzzaExprProgramDesc np{};
    np.num_instructions = 3u; np.output_reg = 2u; np.output_dtype = TENZZA_DTYPE_BOOL; np.num_inputs = 2u; np.max_live_regs = 3u;
    InitWindowExprInstr(np.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(np.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(np.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(2u); ins[0] = &a; ins[1] = &b;
    return RunCompiledProgramOnGpu(state, np, ins, LogicalType::BOOLEAN);
}

// O(N) zero-expansion core evaluator over precomputed SortedWindowFrame.
bool TryEvalZeroExpansionCoreWindow(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundWindowExpression &wexpr,
                                    const SortedWindowFrame &frame, DeviceColumn &out_orig) {
    const uint64_t n = frame.n;
    auto finish = [&](DeviceColumn sorted_res) -> bool {
        if (sorted_res.logical_type != wexpr.return_type) sorted_res = CastColumnOnGpu(state, sorted_res, wexpr.return_type);
        out_orig = GatherColumn(sorted_res, frame.inv_perm_i32.data.As<int32_t>(), n, false, state.device_id);
        state.RecordVariant("window.general_t1", "window_general_t1");
        return true;
    };

    if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE || wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        if (wexpr.ignore_nulls || wexpr.children.empty() || !wexpr.children[0]) return false;
        DeviceColumn v_orig = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::PROJECTION);
        EnsureFlatNonNested(v_orig, state.device_id);
        DeviceColumn s_val = GatherColumn(v_orig, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn pick = MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, n, state.device_id);
        if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE) {
            for (int k = frame.num_spans - 1; k >= 0; --k)
                pick = RunI32SelectWin(state, EvalI32LessThanWin(state, frame.span_lo[k], frame.span_hi[k]), frame.span_lo[k], pick);
        } else {
            for (int k = 0; k < frame.num_spans; ++k) {
                DeviceColumn last_idx = RunUnaryI32OpWin(state, frame.span_hi[k], TENZZA_EOP_SUBTRACT, 1LL);
                pick = RunI32SelectWin(state, EvalI32LessThanWin(state, frame.span_lo[k], frame.span_hi[k]), last_idx, pick);
            }
        }
        return finish(GatherColumn(s_val, pick.data.As<int32_t>(), n, true, state.device_id));
    }

    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate || wexpr.distinct ||
        !wexpr.arg_orders.empty() || wexpr.ignore_nulls) return false;
    const std::string lname = CanonicalWindowAggName(wexpr);

    if (lname == "count_star" || (lname == "count" && wexpr.children.empty())) {
        if (wexpr.filter_expr == nullptr) {
            DeviceColumn acc = MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER, n, state.device_id);
            for (int k = 0; k < frame.num_spans; ++k)
                acc = RunBinaryI32OpWin(state, acc, RunBinaryI32OpWin(state, frame.span_hi[k], frame.span_lo[k], TENZZA_EOP_SUBTRACT), TENZZA_EOP_ADD);
            return finish(std::move(acc));
        }
        DeviceColumn act = BuildSortedActiveFlagI64Win(state, input, frame, nullptr, wexpr.filter_expr.get());
        return finish(EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, act)));
    }

    if (lname == "count" && wexpr.children.size() == 1u && wexpr.children[0]) {
        if (wexpr.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
            out_orig = MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n, state.device_id);
            state.RecordVariant("window.general_t1", "window_general_t1"); return true;
        }
        DeviceColumn v = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        EnsureFlatNonNested(v, state.device_id);
        DeviceColumn sv = GatherColumn(v, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn act = BuildSortedActiveFlagI64Win(state, input, frame, &sv, wexpr.filter_expr.get());
        return finish(EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, act)));
    }

    // F64 SUM(x) / AVG(x)
    if ((lname == "sum" || lname == "sum_no_overflow" || lname == "avg") && wexpr.children.size() == 1u &&
        wexpr.children[0] && (wexpr.return_type.id() == LogicalTypeId::DOUBLE || wexpr.return_type.id() == LogicalTypeId::FLOAT)) {
        const LogicalType &in_t = wexpr.children[0]->return_type;
        if (in_t.id() == LogicalTypeId::SQLNULL) {
            out_orig = MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
            state.RecordVariant("window.general_t1", "window_general_t1"); return true;
        }
        if (in_t.id() == LogicalTypeId::HUGEINT || in_t.id() == LogicalTypeId::UHUGEINT ||
            (in_t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(in_t) > 18u)) return false;
        DeviceColumn v = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        if (v.logical_type.id() != LogicalTypeId::DOUBLE) v = CastColumnOnGpu(state, v, LogicalType::DOUBLE);
        if (v.IsStoreRef() || v.IsTransientDict()) EnsureFlatOnGpu(v, state.device_id);
        DeviceColumn sv = GatherColumn(v, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn act = BuildSortedActiveFlagI64Win(state, input, frame, &sv, wexpr.filter_expr.get());
        DeviceColumn s_cnt = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, act));

        TenzzaExprProgramDesc mp{}; mp.num_instructions = 7u; mp.output_reg = 6u; mp.output_dtype = TENZZA_DTYPE_F64; mp.num_inputs = 2u; mp.max_live_regs = 7u;
        InitWindowExprInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64);
        InitWindowExprInstr(mp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(mp.instructions[3], TENZZA_EOP_GREATER_THAN, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(mp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_F64, DoubleBitsWin(0.0));
        InitWindowExprInstr(mp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 3u, 1u, TENZZA_DTYPE_F64, 0LL, 0u, 4u);
        InitWindowExprInstr(mp.instructions[6], TENZZA_EOP_ADD, 6u, 5u, 4u, TENZZA_DTYPE_F64);
        std::vector<const DeviceColumn *> mins(2u); mins[0] = &act; mins[1] = &sv;
        DeviceColumn mv = RunCompiledProgramOnGpu(state, mp, mins, LogicalType::DOUBLE); mv.has_nulls = false;
        if (HasNonFiniteOrLargeF64Win(state, mv, 1e12, true)) return false;
        DeviceColumn psum_val = ComputePaddedExclusivePrefixSumWin(state, mv);
        if (HasNonFiniteOrLargeF64Win(state, psum_val, 0.0, false)) return false;
        DeviceColumn s_sum = EvalSpanSumFromPrefixWin(state, frame, psum_val);

        TenzzaExprProgramDesc fp{}; fp.num_inputs = 2u; fp.output_dtype = TENZZA_DTYPE_F64; uint16_t pc = 0u;
        InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64);
        InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_GREATER_THAN, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_F64, 0LL, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
        uint8_t vreg = 1u;
        if (lname == "avg") {
            InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_CAST, 5u, 0u, 0u, TENZZA_DTYPE_F64);
            InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_DIVIDE, 6u, 1u, 5u, TENZZA_DTYPE_F64);
            vreg = 6u;
        }
        InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_CONSTANT, 7u, 0u, 0u, TENZZA_DTYPE_F64, DoubleBitsWin(0.0));
        InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_ADD, 8u, vreg, 7u, TENZZA_DTYPE_F64);
        InitWindowExprInstr(fp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 9u, 3u, 8u, TENZZA_DTYPE_F64, 0LL, 0u, 4u);
        fp.num_instructions = pc; fp.output_reg = 9u; fp.max_live_regs = 10u;
        std::vector<const DeviceColumn *> fins(2u); fins[0] = &s_cnt; fins[1] = &s_sum;
        DeviceColumn sr = RunCompiledProgramOnGpu(state, fp, fins, LogicalType::DOUBLE);
        if (sr.logical_type != wexpr.return_type) {
            sr = CastColumnOnGpu(state, sr, wexpr.return_type);
            if (sr.logical_type.id() == LogicalTypeId::FLOAT) {
                TenzzaExprProgramDesc cf{}; cf.num_inputs = 1u; cf.num_instructions = 3u; cf.output_reg = 2u; cf.output_dtype = TENZZA_DTYPE_F32; cf.max_live_regs = 3u;
                InitWindowExprInstr(cf.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F32);
                InitWindowExprInstr(cf.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_F32, 0LL);
                InitWindowExprInstr(cf.instructions[2], TENZZA_EOP_ADD, 2u, 0u, 1u, TENZZA_DTYPE_F32);
                sr = RunCompiledProgramOnGpu(state, cf, std::vector<const DeviceColumn *>(1u, &sr), wexpr.return_type);
            }
        }
        return finish(std::move(sr));
    }

    // Exact zero-overflow O(N) 3-limb I128 prefix-sum for SUM(I8..I64 / DECIMAL(1..18, s))
    if ((lname == "sum" || lname == "sum_no_overflow") && wexpr.children.size() == 1u && wexpr.children[0] &&
        (wexpr.return_type.id() == LogicalTypeId::HUGEINT ||
         (wexpr.return_type.id() == LogicalTypeId::DECIMAL && wexpr.return_type.InternalType() == PhysicalType::INT128))) {
        const LogicalType &in_t = wexpr.children[0]->return_type;
        if (in_t.id() == LogicalTypeId::SQLNULL) {
            out_orig = MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
            state.RecordVariant("window.general_t1", "window_general_t1"); return true;
        }
        const bool is_dec = (in_t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(in_t) <= 18u &&
                             wexpr.return_type.id() == LogicalTypeId::DECIMAL &&
                             DecimalType::GetScale(in_t) == DecimalType::GetScale(wexpr.return_type));
        const bool is_i64 = (in_t.id() == LogicalTypeId::TINYINT || in_t.id() == LogicalTypeId::SMALLINT ||
                             in_t.id() == LogicalTypeId::INTEGER || in_t.id() == LogicalTypeId::BIGINT);
        if (!is_dec && !is_i64) return false;
        DeviceColumn v = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        if (v.IsStoreRef() || v.IsTransientDict()) EnsureFlatOnGpu(v, state.device_id);
        DeviceColumn vi;
        if (is_dec && v.dtype == TENZZA_DTYPE_I64) { vi = ShareColumn(v); vi.logical_type = LogicalType::BIGINT; }
        else if (is_dec) {
            DeviceColumn raw = ShareColumn(v); raw.logical_type = (v.dtype == TENZZA_DTYPE_I16) ? LogicalType::SMALLINT : LogicalType::INTEGER;
            vi = CastColumnOnGpu(state, raw, LogicalType::BIGINT);
        } else { vi = (v.dtype == TENZZA_DTYPE_I64) ? ShareColumn(v) : CastColumnOnGpu(state, v, LogicalType::BIGINT); }
        DeviceColumn sv = GatherColumn(vi, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn act = BuildSortedActiveFlagI64Win(state, input, frame, &sv, wexpr.filter_expr.get());
        DeviceColumn s_cnt = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, act));

        TenzzaExprProgramDesc mp{}; mp.num_instructions = 6u; mp.output_reg = 5u; mp.output_dtype = TENZZA_DTYPE_I64; mp.num_inputs = 2u; mp.max_live_regs = 6u;
        InitWindowExprInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(mp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(mp.instructions[3], TENZZA_EOP_GREATER_THAN, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(mp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(mp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 3u, 1u, TENZZA_DTYPE_I64, 0LL, 0u, 4u);
        std::vector<const DeviceColumn *> mins(2u); mins[0] = &act; mins[1] = &sv;
        DeviceColumn mv = RunCompiledProgramOnGpu(state, mp, mins, LogicalType::BIGINT); mv.has_nulls = false;

        static const int64_t kBase21 = (1LL << 21);
        auto split_limb = [&](const DeviceColumn &x, DeviceColumn &q_out, DeviceColumn &r_out) {
            TenzzaExprProgramDesc qp{}; qp.num_instructions = 3u; qp.output_reg = 2u; qp.output_dtype = TENZZA_DTYPE_I64; qp.num_inputs = 1u; qp.max_live_regs = 3u;
            InitWindowExprInstr(qp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(qp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64, kBase21);
            InitWindowExprInstr(qp.instructions[2], TENZZA_EOP_INT_DIV, 2u, 0u, 1u, TENZZA_DTYPE_I64);
            q_out = RunCompiledProgramOnGpu(state, qp, std::vector<const DeviceColumn *>(1u, &x), LogicalType::BIGINT); q_out.has_nulls = false;
            TenzzaExprProgramDesc rp{}; rp.num_instructions = 5u; rp.output_reg = 4u; rp.output_dtype = TENZZA_DTYPE_I64; rp.num_inputs = 2u; rp.max_live_regs = 5u;
            InitWindowExprInstr(rp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(rp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(rp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, kBase21);
            InitWindowExprInstr(rp.instructions[3], TENZZA_EOP_MULTIPLY, 3u, 1u, 2u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(rp.instructions[4], TENZZA_EOP_SUBTRACT, 4u, 0u, 3u, TENZZA_DTYPE_I64);
            std::vector<const DeviceColumn *> rins(2u); rins[0] = &x; rins[1] = &q_out;
            r_out = RunCompiledProgramOnGpu(state, rp, rins, LogicalType::BIGINT); r_out.has_nulls = false;
        };
        DeviceColumn q0, l0, l2, l1;
        split_limb(mv, q0, l0); split_limb(q0, l2, l1);
        DeviceColumn sl0 = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, l0));
        DeviceColumn sl1 = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, l1));
        DeviceColumn sl2 = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, l2));

        TenzzaExprProgramDesc rec{}; rec.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128; rec.num_inputs = 4u; rec.output_dtype = TENZZA_DTYPE_I128;
        uint16_t pc = 0u;
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_COLUMN, 3u, 3u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I64, kBase21);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CAST, 5u, 4u, 0u, TENZZA_DTYPE_I128);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CAST, 6u, 3u, 0u, TENZZA_DTYPE_I128);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CAST, 7u, 2u, 0u, TENZZA_DTYPE_I128);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CAST, 8u, 1u, 0u, TENZZA_DTYPE_I128);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_MULTIPLY, 9u, 6u, 5u, TENZZA_DTYPE_I128);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_ADD, 10u, 9u, 7u, TENZZA_DTYPE_I128);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_MULTIPLY, 11u, 10u, 5u, TENZZA_DTYPE_I128);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_ADD, 12u, 11u, 8u, TENZZA_DTYPE_I128);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CONSTANT, 13u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_GREATER_THAN, 14u, 0u, 13u, TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CONSTANT, 13u, 0u, 0u, TENZZA_DTYPE_I128, 0LL, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
        InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CASE_WHEN, 15u, 14u, 12u, TENZZA_DTYPE_I128, 0LL, 0u, 13u);
        rec.num_instructions = pc; rec.output_reg = 15u; rec.max_live_regs = 16u;
        std::vector<const DeviceColumn *> rins(4u); rins[0] = &s_cnt; rins[1] = &sl0; rins[2] = &sl1; rins[3] = &sl2;
        DeviceColumn sr = RunCompiledProgramOnGpu(state, rec, rins, wexpr.return_type);
        sr.logical_type = wexpr.return_type;
        return finish(std::move(sr));
    }
    return false;
}

// Tier-1 O(N log N) zero-expansion GPU cumulative DISTINCT for COUNT / SUM / AVG(DISTINCT x).
bool TryExecuteCumulativeDistinctO_NlogN(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundWindowExpression &wexpr, DeviceColumn &out_orig) {
    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate || !wexpr.distinct ||
        wexpr.start != WindowBoundary::UNBOUNDED_PRECEDING || wexpr.start_expr != nullptr ||
        wexpr.exclude_clause != WindowExcludeMode::NO_OTHER || wexpr.ignore_nulls ||
        !wexpr.arg_orders.empty() || wexpr.children.size() != 1u || !wexpr.children[0]) return false;
    const std::string lname = CanonicalWindowAggName(wexpr);
    const bool is_count = (lname == "count"), is_sum = (lname == "sum" || lname == "sum_no_overflow");
    const bool is_avg = (lname == "avg" && wexpr.return_type.id() == LogicalTypeId::DOUBLE);
    if (!is_count && !is_sum && !is_avg) return false;
    const uint64_t n = input.row_count;
    if (wexpr.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
        out_orig = is_count ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n, state.device_id)
                            : MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window"); return true;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasGroupedAgg()) return false;

    DeviceColumn val_orig;
    if (!(is_count && TryEvalCompositeDistinctArgOnGpu(state, input, *wexpr.children[0], val_orig))) {
        CheckNonBinaryCollationOrThrow(*wexpr.children[0]);
        val_orig = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
    }
    EnsureFlatNonNested(val_orig, state.device_id);

    SortedWindowFrame frame;
    ComputeSortedWindowFrameBounds(state, input, wexpr, frame);
    DeviceColumn s_val = GatherColumn(val_orig, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
    DeviceColumn active_u8 = CastColumnOnGpu(state, BuildSortedActiveFlagI64Win(state, input, frame, &s_val, wexpr.filter_expr.get()), LogicalType::BOOLEAN);
    EnsureFlatOnGpu(active_u8, state.device_id);

    DeviceBuffer d_surv_s(n * sizeof(uint32_t), state.device_id); uint64_t surv_n = 0ULL;
    CheckPrimStatus(papi.select_nonzero(active_u8.data.As<uint8_t>(), nullptr, n, d_surv_s.As<uint32_t>(), &surv_n, state.device_id),
                    "CumulativeDistinct:select_surv");
    state.RecordKernelLaunch(1ULL);
    if (surv_n == 0ULL) {
        out_orig = is_count ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n, state.device_id)
                            : MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window"); return true;
    }

    std::vector<DeviceColumn> pair_keys;
    pair_keys.push_back(GatherColumn(frame.s_pid, d_surv_s.As<int32_t>(), surv_n, false, state.device_id));
    pair_keys.push_back(GatherColumn(s_val, d_surv_s.As<int32_t>(), surv_n, false, state.device_id));
    DeviceColumn pair_gid; std::vector<DeviceColumn> unused_pu; uint64_t num_pairs = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, pair_keys, surv_n, pair_gid, unused_pu, num_pairs)) return false;
    EnsureFlatOnGpu(pair_gid, state.device_id);

    DeviceColumn surv_pos; surv_pos.logical_type = LogicalType::INTEGER; surv_pos.dtype = TENZZA_DTYPE_I32;
    surv_pos.row_count = surv_n; surv_pos.byte_count = surv_n * sizeof(int32_t); surv_pos.device_id = state.device_id;
    surv_pos.data = std::move(d_surv_s);
    TenzzaColumnView av[2] = {pair_gid.MakeView(), surv_pos.MakeView()};
    TenzzaTableDesc tdesc{}; tdesc.num_cols = 2u; tdesc.row_count = surv_n; tdesc.cols = av;
    TenzzaAggKeySpec kspec{}; TenzzaAggSpec aspec{}; aspec.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_MIN); aspec.value_col_idx = 1u;
    TenzzaAggPlanDesc plan{}; plan.variant_hint = TENZZA_AGG_VARIANT_AUTO; plan.num_keys = 1u; plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max(); plan.ndv_hint = num_pairs; plan.keys = &kspec; plan.aggs = &aspec;
    const uint64_t cap = std::max<uint64_t>(1ULL, num_pairs);
    DeviceColumn out_k = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL, true, state.device_id);
    DeviceColumn first_s = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, cap, 0ULL, true, state.device_id);
    TenzzaColumnView ok_v = out_k.MakeMutableView(), fs_v = first_s.MakeMutableView();
    TenzzaAggResultDesc ares{}; ares.capacity_groups = cap; ares.out_key_cols = &ok_v; ares.out_agg_cols = &fs_v;
    const int32_t arc = api.agg_eval(&tdesc, &plan, &ares, state.device_id);
    if (arc == TENZZA_ERR_CANCELLED) throw InterruptException();
    if (arc != TENZZA_AGG_OK) return false;
    state.RecordKernelLaunch(1ULL); first_s.row_count = ares.out_num_groups;

    DeviceColumn is_first = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, n, 0ULL, false, state.device_id);
    CheckPrimStatus(papi.device_memset(is_first.data.Data(), 0, n * sizeof(int64_t), state.device_id), "CumulativeDistinct:zero_is_first");
    TenzzaColumnView if_v = is_first.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(first_s.data.As<uint32_t>(), nullptr, first_s.row_count, static_cast<uint32_t>(n), &if_v, state.device_id),
                    "CumulativeDistinct:scatter_is_first");
    state.RecordKernelLaunch(1ULL); is_first.has_nulls = false;

    if (is_count) {
        DeviceColumn sc = EvalSpanSumFromPrefixWin(state, frame, ComputePaddedExclusivePrefixSumWin(state, is_first));
        if (sc.logical_type != wexpr.return_type) sc = CastColumnOnGpu(state, sc, wexpr.return_type);
        out_orig = GatherColumn(sc, frame.inv_perm_i32.data.As<int32_t>(), n, false, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window"); return true;
    }

    DeviceColumn if_orig = GatherColumn(is_first, frame.inv_perm_i32.data.As<int32_t>(), n, false, state.device_id);
    DeviceColumn ar = MakeArangeI32ColWin(state, n);
    TenzzaExprProgramDesc mp{}; mp.num_instructions = 6u; mp.output_reg = 5u; mp.output_dtype = TENZZA_DTYPE_I32; mp.num_inputs = 2u; mp.max_live_regs = 6u;
    InitWindowExprInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
    InitWindowExprInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(mp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
    InitWindowExprInstr(mp.instructions[3], TENZZA_EOP_GREATER_THAN, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
    InitWindowExprInstr(mp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I32, -1LL);
    InitWindowExprInstr(mp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 3u, 1u, TENZZA_DTYPE_I32, 0LL, 0u, 4u);
    std::vector<const DeviceColumn *> mins(2u); mins[0] = &if_orig; mins[1] = &ar;
    DeviceColumn gm = RunCompiledProgramOnGpu(state, mp, mins, LogicalType::INTEGER);
    DeviceColumn masked = GatherColumn(val_orig, gm.data.As<int32_t>(), n, true, state.device_id);

    idx_t stbl = 3000000ULL;
    for (size_t i = 0u; i < input.bindings.size(); ++i) if (input.bindings[i].table_index >= stbl) stbl = input.bindings[i].table_index + 1ULL;
    stbl += 31ULL;
    DeviceTable work_in = ShareTable(input);
    const LogicalType vlt = masked.logical_type;
    work_in.columns.push_back(std::move(masked)); work_in.bindings.push_back(ColumnBinding(stbl, 0));
    unique_ptr<Expression> cp = wexpr.Copy();
    BoundWindowExpression &wn = cp->Cast<BoundWindowExpression>();
    wn.distinct = false; wn.filter_expr.reset();
    wn.children[0] = make_uniq<BoundColumnRefExpression>(vlt, ColumnBinding(stbl, 0));

    std::string m4_fail; TenzzaWindowFrameKind fkind = TENZZA_WIN_FRAME_UNSUPPORTED; TenzzaWindowExtFrameSpec ext{};
    if (ClassifyM4GeneralWindowFrame(wn, fkind, ext, m4_fail)) {
        TenzzaWindowFunc fk = TENZZA_WIN_SUM_I128;
        if (TryMapWindowFunctionKind(wn, fk, m4_fail)) {
            out_orig = ExecuteM4GeneralWindowExprOnGpu(state, work_in, wn, fk, fkind, ext);
            return true;
        }
    }
    return TryEvalZeroExpansionCoreWindow(state, work_in, wn, frame, out_orig);
}

void CollectBindingsFromExpr(const Expression &expr, std::unordered_set<uint64_t> &keys_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &r = expr.Cast<BoundColumnRefExpression>();
        keys_out.insert((static_cast<uint64_t>(r.binding.table_index) << 32u) | static_cast<uint64_t>(r.binding.column_index));
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { CollectBindingsFromExpr(c, keys_out); });
}

// Tier-2 General GPU Frame-Expansion Executor.
DeviceColumn ExecuteViaFrameExpansionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                           const BoundWindowExpression &wexpr, const SortedWindowFrame &frame) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t n = frame.n;
    DeviceColumn span_len_u32[3], row_len_i64;
    for (int k = 0; k < frame.num_spans; ++k) {
        DeviceColumn li = RunBinaryI32OpWin(state, frame.span_hi[k], frame.span_lo[k], TENZZA_EOP_SUBTRACT);
        span_len_u32[k] = CastColumnOnGpu(state, li, LogicalType::UINTEGER); EnsureFlatOnGpu(span_len_u32[k], state.device_id);
        DeviceColumn l64 = CastColumnOnGpu(state, li, LogicalType::BIGINT);
        if (k == 0) { row_len_i64 = std::move(l64); }
        else {
            TenzzaExprProgramDesc ap{}; ap.num_instructions = 3u; ap.output_reg = 2u; ap.output_dtype = TENZZA_DTYPE_I64; ap.num_inputs = 2u; ap.max_live_regs = 3u;
            InitWindowExprInstr(ap.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(ap.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(ap.instructions[2], TENZZA_EOP_ADD, 2u, 0u, 1u, TENZZA_DTYPE_I64);
            std::vector<const DeviceColumn *> ains(2u); ains[0] = &row_len_i64; ains[1] = &l64;
            row_len_i64 = RunCompiledProgramOnGpu(state, ap, ains, LogicalType::BIGINT);
        }
    }
    uint64_t total_pairs = 0ULL;
    DeviceColumn row_psum = ComputePaddedExclusivePrefixSumWin(state, CastColumnOnGpu(state, row_len_i64, LogicalType::UBIGINT), &total_pairs);

    unique_ptr<BoundAggregateExpression> ba_proto;
    bool synthetic_fl = false;
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE && wexpr.aggregate) {
        ba_proto = BuildWindowBoundAggExpr(wexpr);
        const std::string pl = CanonicalFuncName(*ba_proto);
        if ((pl == "min" || pl == "max") && ba_proto->children.size() == 1u) {
            ba_proto->aggr_type = AggregateType::NON_DISTINCT; ba_proto->order_bys.reset();
        }
    } else if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE || wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        synthetic_fl = true;
        vector<LogicalType> fa(1u, wexpr.return_type);
        AggregateFunction fd(wexpr.ignore_nulls ? "any_value" : "first", fa, wexpr.return_type, nullptr, nullptr, nullptr,
                             nullptr, nullptr, FunctionNullHandling::DEFAULT_NULL_HANDLING);
        vector<unique_ptr<Expression>> ch; ch.push_back(wexpr.children[0]->Copy());
        ba_proto = make_uniq<BoundAggregateExpression>(fd, std::move(ch), nullptr, nullptr, AggregateType::NON_DISTINCT);
        ba_proto->return_type = wexpr.return_type;
    } else {
        throw NotImplementedException("Unsupported window function for GPU frame expansion");
    }

    const bool zero_on_empty = IsZeroOnEmptyAggregate(*ba_proto);
    if (total_pairs == 0ULL) { state.RecordVariant("window.native_gpu", "native_window"); return MakeEmptyAggDefaultColumnOnGpu(state, *ba_proto, n); }

    std::vector<std::pair<uint64_t, uint64_t>> batches;
    if (total_pairs <= kPairBatchBudget) {
        batches.push_back(std::make_pair(0ULL, n));
    } else {
        std::vector<uint64_t> hp(static_cast<size_t>(n + 1ULL), 0ULL);
        CheckPrimStatus(papi.memcpy_d2h(hp.data(), row_psum.data.Data(), (n + 1ULL) * sizeof(uint64_t), state.device_id), "FrameExpand:d2h_row_psum");
        for (uint64_t cur = 0ULL; cur < n; ) {
            auto it = std::upper_bound(hp.begin() + static_cast<ptrdiff_t>(cur + 1ULL), hp.end(), hp[static_cast<size_t>(cur)] + kPairBatchBudget);
            uint64_t end = std::max<uint64_t>(cur + 1ULL, static_cast<uint64_t>(it - hp.begin()) - 1ULL);
            batches.push_back(std::make_pair(cur, end)); cur = end;
        }
    }

    std::unordered_set<uint64_t> needed_keys;
    for (size_t i = 0u; i < ba_proto->children.size(); ++i) if (ba_proto->children[i]) CollectBindingsFromExpr(*ba_proto->children[i], needed_keys);
    if (ba_proto->filter) CollectBindingsFromExpr(*ba_proto->filter, needed_keys);
    if (ba_proto->order_bys)
        for (size_t o = 0u; o < ba_proto->order_bys->orders.size(); ++o)
            if (ba_proto->order_bys->orders[o].expression) CollectBindingsFromExpr(*ba_proto->order_bys->orders[o].expression, needed_keys);

    idx_t synth_tbl = 2500000ULL;
    for (size_t i = 0u; i < input.bindings.size(); ++i) if (input.bindings[i].table_index >= synth_tbl) synth_tbl = input.bindings[i].table_index + 1ULL;
    synth_tbl += 29ULL;
    vector<LogicalType> pair_types(2u, LogicalType::INTEGER), out_one_type(1u, wexpr.return_type);
    vector<ColumnBinding> pair_binds; pair_binds.push_back(ColumnBinding(0, 0)); pair_binds.push_back(ColumnBinding(0, 1));
    vector<ColumnBinding> out_one_bind(1u, ColumnBinding(0, 0));
    std::vector<DeviceTable> batch_tables; if (batches.size() > 1u) batch_tables.reserve(batches.size());
    DeviceColumn single_batch;

    for (size_t b = 0u; b < batches.size(); ++b) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t b_lo = batches[b].first, b_hi = batches[b].second, b_rows = b_hi - b_lo;
        const bool is_full = (b_lo == 0ULL && b_hi == n);
        DeviceBuffer b_rids; if (!is_full) { b_rids = MakeArangeI32OnGpu(static_cast<int64_t>(b_lo), b_rows, state.device_id); state.RecordKernelLaunch(1ULL); }
        DeviceColumn local_ar = MakeArangeI32ColWin(state, b_rows);
        DeviceColumn b_lo_c[3], b_len_c[3], b_off_c[3]; uint64_t b_tot[3] = {0ULL, 0ULL, 0ULL}, b_pairs = 0ULL;
        for (int k = 0; k < frame.num_spans; ++k) {
            b_lo_c[k] = is_full ? ShareColumn(frame.span_lo[k]) : GatherColumn(frame.span_lo[k], b_rids.As<int32_t>(), b_rows, false, state.device_id);
            b_len_c[k] = is_full ? ShareColumn(span_len_u32[k]) : GatherColumn(span_len_u32[k], b_rids.As<int32_t>(), b_rows, false, state.device_id);
            if (!is_full) EnsureFlatOnGpu(b_len_c[k], state.device_id);
            DeviceColumn ps = ComputePaddedExclusivePrefixSumWin(state, CastColumnOnGpu(state, b_len_c[k], LogicalType::UBIGINT), &b_tot[k]);
            b_pairs += b_tot[k];
            b_off_c[k] = GatherColumn(CastColumnOnGpu(state, ps, LogicalType::BIGINT), local_ar.data.As<int32_t>(), b_rows, false, state.device_id);
        }

        DeviceColumn batch_aligned;
        if (b_pairs == 0ULL) {
            batch_aligned = MakeEmptyAggDefaultColumnOnGpu(state, *ba_proto, b_rows);
        } else {
            std::vector<DeviceTable> stbls;
            for (int k = 0; k < frame.num_spans; ++k) {
                const uint64_t tk = b_tot[k]; if (tk == 0ULL) continue;
                DeviceColumn os = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, tk, 0ULL, false, state.device_id);
                TenzzaColumnView arv = local_ar.MakeView(), osv = os.MakeMutableView();
                CheckPrimStatus(papi.repeat_interleave(&arv, b_len_c[k].data.As<uint32_t>(), tk, &osv, state.device_id), "FrameExpand:repeat_out_s");
                state.RecordKernelLaunch(1ULL); os.has_nulls = false;
                DeviceColumn bl64 = CastColumnOnGpu(state, GatherColumn(b_lo_c[k], os.data.As<int32_t>(), tk, false, state.device_id), LogicalType::BIGINT);
                DeviceColumn soff = GatherColumn(b_off_c[k], os.data.As<int32_t>(), tk, false, state.device_id);
                DeviceColumn pi64 = CastColumnOnGpu(state, MakeArangeI32ColWin(state, tk), LogicalType::BIGINT);
                TenzzaExprProgramDesc ep{}; ep.num_instructions = 6u; ep.output_reg = 5u; ep.output_dtype = TENZZA_DTYPE_I32; ep.num_inputs = 3u; ep.max_live_regs = 6u;
                InitWindowExprInstr(ep.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[3], TENZZA_EOP_SUBTRACT, 3u, 1u, 2u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[4], TENZZA_EOP_ADD, 4u, 0u, 3u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[5], TENZZA_EOP_CAST, 5u, 4u, 0u, TENZZA_DTYPE_I32);
                std::vector<const DeviceColumn *> eins(3u); eins[0] = &bl64; eins[1] = &pi64; eins[2] = &soff;
                DeviceColumn es = RunCompiledProgramOnGpu(state, ep, eins, LogicalType::INTEGER); es.has_nulls = false;
                DeviceTable pt; pt.row_count = tk; pt.device_id = state.device_id; pt.bindings = pair_binds;
                pt.columns.push_back(std::move(os)); pt.columns.push_back(std::move(es));
                stbls.push_back(std::move(pt));
            }
            DeviceTable ptbl = (stbls.size() == 1u) ? std::move(stbls[0]) : ConcatDeviceTablesOnGpu(state, stbls, pair_types, pair_binds);
            DeviceColumn os32 = std::move(ptbl.columns[0]), es32 = std::move(ptbl.columns[1]);
            EnsureFlatOnGpu(os32, state.device_id); EnsureFlatOnGpu(es32, state.device_id);
            DeviceColumn eorig = GatherColumn(frame.perm_i32, es32.data.As<int32_t>(), b_pairs, false, state.device_id);
            EnsureFlatOnGpu(eorig, state.device_id);

            DeviceTable exp_in; exp_in.row_count = b_pairs; exp_in.device_id = state.device_id;
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                const uint64_t k = (static_cast<uint64_t>(input.bindings[c].table_index) << 32u) | static_cast<uint64_t>(input.bindings[c].column_index);
                if (needed_keys.find(k) == needed_keys.end()) continue;
                DeviceColumn sc = ShareColumn(input.columns[c]); EnsureFlatNonNested(sc, state.device_id);
                exp_in.columns.push_back(GatherColumn(sc, eorig.data.As<int32_t>(), b_pairs, false, state.device_id));
                exp_in.bindings.push_back(input.bindings[c]);
            }
            DeviceColumn os64 = CastColumnOnGpu(state, os32, LogicalType::BIGINT); EnsureFlatOnGpu(os64, state.device_id);
            exp_in.columns.push_back(std::move(os64)); exp_in.bindings.push_back(ColumnBinding(synth_tbl, 0));

            unique_ptr<Expression> bc = ba_proto->Copy();
            unique_ptr<BoundAggregateExpression> ba(static_cast<BoundAggregateExpression *>(bc.release()));
            const std::string lname = CanonicalFuncName(*ba);
            if (synthetic_fl || (!IsOrderInsensitiveAggName(lname) && (!ba->order_bys || ba->order_bys->orders.empty()))) {
                exp_in.columns.push_back(std::move(es32)); exp_in.bindings.push_back(ColumnBinding(synth_tbl, 1));
                unique_ptr<BoundOrderModifier> om = make_uniq<BoundOrderModifier>();
                om->orders.push_back(BoundOrderByNode((wexpr.type == ExpressionType::WINDOW_LAST_VALUE) ? OrderType::DESCENDING : OrderType::ASCENDING,
                                                      OrderByNullType::NULLS_LAST,
                                                      make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(synth_tbl, 1))));
                ba->order_bys = std::move(om);
            }
            if (lname == "count" && ba->IsDistinct() && ba->children.size() == 1u && ba->children[0]) {
                DeviceColumn cv;
                if (TryEvalCompositeDistinctArgOnGpu(state, exp_in, *ba->children[0], cv)) {
                    const LogicalType clt = cv.logical_type;
                    exp_in.columns.push_back(std::move(cv)); exp_in.bindings.push_back(ColumnBinding(synth_tbl, 2));
                    ba->children[0] = make_uniq<BoundColumnRefExpression>(clt, ColumnBinding(synth_tbl, 2));
                }
            }
            ExtendedAggItemDesc cls;
            if (!TryClassifyExtendedAggregate(*ba, cls, true)) throw NotImplementedException("Unsupported framed window aggregate: " + cls.fail_reason);
            ExecExtendedAggSpec espec;
            espec.agg_op = cls.agg_op; espec.is_extended_op = true; espec.is_distinct = cls.is_distinct;
            espec.is_first_any_value = cls.is_first_any_value; espec.has_filter = cls.has_filter; espec.has_order_arg = cls.has_order_arg;
            espec.is_quantile = cls.is_quantile; espec.order_col_is_non_binary_collation = cls.order_col_is_non_binary_collation;
            espec.order_col_idx = cls.ext_spec.order_col_idx; espec.quantile_q = cls.quantile_q; espec.quantile_desc = cls.quantile_desc;
            espec.ext_spec = cls.ext_spec; espec.is_m4_general_agg = cls.is_m4_general_agg; espec.string_agg_sep = cls.string_agg_sep;
            espec.string_agg_sep_is_null = cls.string_agg_sep_is_null; espec.preserve_null_elements = cls.preserve_null_elements;
            espec.multi_quantiles = cls.multi_quantiles; espec.multi_quantile_desc = cls.multi_quantile_desc;

            ExecNode agg_node; agg_node.kind = ExecNodeKind::AGGREGATE; agg_node.has_extended_aggs = true;
            agg_node.has_agg_filters = (ba->filter != nullptr); agg_node.group_index = synth_tbl + 1ULL; agg_node.aggregate_index = synth_tbl + 2ULL;
            agg_node.has_estimated_cardinality = true; agg_node.estimated_cardinality = b_rows;
            agg_node.groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(synth_tbl, 0)));
            agg_node.output_types.push_back(LogicalType::BIGINT); agg_node.output_bindings.push_back(ColumnBinding(agg_node.group_index, 0));
            agg_node.extended_agg_specs.push_back(espec); agg_node.expressions.push_back(std::move(ba));
            agg_node.output_types.push_back(wexpr.return_type); agg_node.output_bindings.push_back(ColumnBinding(agg_node.aggregate_index, 0));

            DeviceTable agg_out;
            if (!TryExecuteCustomDistinctAggregateNode(state, agg_node, agg_out, &exp_in)) {
                if (NodeHasM4GeneralAggregates(agg_node)) agg_out = ExecuteM4GeneralAggregateNode(state, agg_node, &exp_in);
                else if (!TryExecuteExtendedOrGroupingSetsAggregate(state, agg_node, agg_out, &exp_in))
                    throw NotImplementedException("GPU framed window grouped execution failed");
            }
            EnsureHostTableUploadedToGpu(state, agg_out);
            if (agg_out.columns.size() < 2u) throw InternalException("Framed window grouped aggregate returned invalid schema");
            batch_aligned = AlignColumnByDenseGroupIdOnGpu(state, agg_out.columns[0], agg_out.columns[1], b_rows, wexpr.return_type, zero_on_empty);
        }
        if (batches.size() == 1u) { single_batch = std::move(batch_aligned); }
        else {
            DeviceTable bt; bt.row_count = b_rows; bt.device_id = state.device_id; bt.bindings = out_one_bind;
            bt.columns.push_back(std::move(batch_aligned)); batch_tables.push_back(std::move(bt));
        }
    }

    state.RecordVariant("window.native_gpu", "native_window");
    DeviceColumn aligned = (batches.size() == 1u) ? std::move(single_batch)
                                                  : std::move(ConcatDeviceTablesOnGpu(state, batch_tables, out_one_type, out_one_bind).columns[0]);
    EnsureFlatNonNested(aligned, state.device_id);
    return GatherColumn(aligned, frame.inv_perm_i32.data.As<int32_t>(), n, false, state.device_id);
}

} // namespace

bool IsCalendarOrWideRangeWindow(const BoundWindowExpression &wexpr, std::string &fail_reason_out) {
    fail_reason_out.clear();
    if (!IsRangeOffsetBoundaryWindow(wexpr.start) && !IsRangeOffsetBoundaryWindow(wexpr.end)) return false;
    if (!ValidateWindowKeysAndFrameSpec(wexpr, fail_reason_out)) return false;
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE) {
        if (!wexpr.aggregate || wexpr.ignore_nulls) return false;
        unique_ptr<BoundAggregateExpression> ba = BuildWindowBoundAggExpr(wexpr);
        ExtendedAggItemDesc cls;
        if (!TryClassifyExtendedAggregate(*ba, cls, true)) { fail_reason_out = cls.fail_reason; return false; }
    } else if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE || wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        if (wexpr.children.size() != 1u || !wexpr.children[0] || !ResolveColumnType(wexpr.return_type).Supported()) return false;
    } else { return false; }

    TenzzaWindowFrameKind m4_fk = TENZZA_WIN_FRAME_UNSUPPORTED; TenzzaWindowExtFrameSpec m4_ext; std::string m4_fail;
    if (!wexpr.distinct && wexpr.arg_orders.empty() && ClassifyM4GeneralWindowFrame(wexpr, m4_fk, m4_ext, m4_fail)) return false;
    if (IsRangeOffsetBoundaryWindow(wexpr.start) && (!wexpr.start_expr || !ResolveColumnType(wexpr.start_expr->return_type).Supported())) {
        fail_reason_out = "unsupported RANGE start_expr type"; return false;
    }
    if (IsRangeOffsetBoundaryWindow(wexpr.end) && (!wexpr.end_expr || !ResolveColumnType(wexpr.end_expr->return_type).Supported())) {
        fail_reason_out = "unsupported RANGE end_expr type"; return false;
    }
    return true;
}

bool IsFramedDistinctOrExtendedWindow(const BoundWindowExpression &wexpr, std::string &fail_reason_out) {
    fail_reason_out.clear();
    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate || wexpr.ignore_nulls) return false;
    std::string wp_ignored;
    if (IsWholePartitionAggViaGroupedExec(wexpr, wp_ignored)) return false;
    const std::string lname = CanonicalWindowAggName(wexpr);
    if (!wexpr.distinct && wexpr.arg_orders.empty() && IsCoreDirectWindowAggName(lname, wexpr.children.size(), wexpr.return_type)) return false;
    if (!ValidateWindowKeysAndFrameSpec(wexpr, fail_reason_out)) return false;
    unique_ptr<BoundAggregateExpression> ba = BuildWindowBoundAggExpr(wexpr);
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*ba, cls, true)) { fail_reason_out = cls.fail_reason; return false; }
    fail_reason_out.clear();
    return true;
}

bool ShouldExecuteViaFramedWindowOnGpu(const BoundWindowExpression &wexpr, std::string &fail_reason_out) {
    std::string f1, f2;
    if (IsFramedDistinctOrExtendedWindow(wexpr, f1) || IsCalendarOrWideRangeWindow(wexpr, f2)) {
        fail_reason_out.clear(); return true;
    }
    fail_reason_out = !f1.empty() ? f1 : f2;
    return false;
}

DeviceColumn ExecuteFramedWindowOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundWindowExpression &wexpr) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (input.row_count == 0ULL) { state.RecordVariant("window.native_gpu", "native_window"); return MakeEmptyColForWinType(wexpr.return_type, state.device_id); }

    unique_ptr<Expression> stripped;
    const BoundWindowExpression *eff = &wexpr;
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE && wexpr.aggregate && !wexpr.ignore_nulls &&
        wexpr.children.size() == 1u && (wexpr.distinct || !wexpr.arg_orders.empty())) {
        const std::string lname = CanonicalWindowAggName(wexpr);
        if (lname == "min" || lname == "max") {
            stripped = wexpr.Copy();
            BoundWindowExpression &wn = stripped->Cast<BoundWindowExpression>();
            wn.distinct = false; wn.arg_orders.clear();
            TenzzaWindowFrameKind fk = TENZZA_WIN_FRAME_UNSUPPORTED; TenzzaWindowExtFrameSpec ext; std::string m4f;
            if (ClassifyM4GeneralWindowFrame(wn, fk, ext, m4f))
                return ExecuteM4GeneralWindowExprOnGpu(state, input, wn, (lname == "min") ? TENZZA_WIN_MIN : TENZZA_WIN_MAX, fk, ext);
            eff = &wn;
        }
    }
    DeviceColumn fast_res;
    if (TryExecuteCumulativeDistinctO_NlogN(state, input, *eff, fast_res)) return fast_res;
    SortedWindowFrame frame;
    ComputeSortedWindowFrameBounds(state, input, *eff, frame);
    if (TryEvalZeroExpansionCoreWindow(state, input, *eff, frame, fast_res)) return fast_res;
    return ExecuteViaFrameExpansionOnGpu(state, input, *eff, frame);
}

} // namespace tenzza
} // namespace duckdb
