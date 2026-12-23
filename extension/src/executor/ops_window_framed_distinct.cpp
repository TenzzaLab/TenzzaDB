// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for framed / cumulative / sliding window DISTINCT & extended
// window aggregates (O(N log N) zero-expansion cumulative DISTINCT, O(N) 3-limb I128
// calendar RANGE prefix sum, and general GPU frame-expansion grouped execution).
// Strict -std=c++11.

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
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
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

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

static const uint64_t kPairBatchBudget = 16000000ULL;

static inline int64_t DoubleBitsWin(double v) {
    int64_t bits = 0LL;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static bool HasNonFiniteOrLargeF64Win(ExecRuntimeState &state, const DeviceColumn &col,
                                      double max_abs, bool check_magnitude) {
    if (col.row_count == 0ULL) {
        return false;
    }
    TenzzaExprProgramDesc cp;
    std::memset(&cp, 0, sizeof(cp));
    cp.num_inputs = 1u;
    cp.output_dtype = TENZZA_DTYPE_BOOL;
    uint16_t pc = 0u;
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_SUBTRACT, 1u, 0u, 0u, TENZZA_DTYPE_F64);
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_F64,
                        DoubleBitsWin(0.0));
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_EQUAL, 3u, 1u, 2u, TENZZA_DTYPE_BOOL);
    InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_IS_NOT_TRUE, 4u, 3u, 0u,
                        TENZZA_DTYPE_BOOL);
    uint8_t out_reg = 4u;
    if (check_magnitude) {
        InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_ABS, 5u, 0u, 0u, TENZZA_DTYPE_F64);
        InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_CONSTANT, 6u, 0u, 0u,
                            TENZZA_DTYPE_F64, DoubleBitsWin(max_abs));
        InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_GREATER_THAN, 7u, 5u, 6u,
                            TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(cp.instructions[pc++], TENZZA_EOP_OR, 8u, 4u, 7u, TENZZA_DTYPE_BOOL);
        out_reg = 8u;
    }
    cp.num_instructions = pc;
    cp.output_reg = out_reg;
    cp.max_live_regs = static_cast<uint8_t>(out_reg + 1u);
    DeviceColumn bad = RunCompiledProgramOnGpu(
        state, cp, std::vector<const DeviceColumn *>(1u, &col), LogicalType::BOOLEAN);
    if (bad.IsStoreRef() || bad.IsTransientDict()) {
        EnsureFlatOnGpu(bad, state.device_id);
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceBuffer d_tmp(bad.row_count * sizeof(uint32_t), state.device_id);
    uint64_t bad_cnt = 0ULL;
    CheckPrimStatus(
        papi.select_nonzero(bad.data.As<uint8_t>(),
                            bad.has_nulls ? bad.valid_bits.As<uint64_t>() : nullptr, bad.row_count,
                            d_tmp.As<uint32_t>(), &bad_cnt, state.device_id),
        "HasNonFiniteOrLargeF64Win:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    return bad_cnt > 0ULL;
}

// O(N) zero-expansion core evaluator over precomputed SortedWindowFrame for COUNT(*), COUNT(x),
// F64/safe-I64 SUM(x), F64 AVG(x), and non-IGNORE-NULLS FIRST_VALUE / LAST_VALUE.
bool TryEvalZeroExpansionCoreWindow(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundWindowExpression &wexpr,
                                    const SortedWindowFrame &frame, DeviceColumn &out_orig) {
    const uint64_t n = frame.n;
    if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE ||
        wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        if (wexpr.ignore_nulls || wexpr.children.empty() || !wexpr.children[0]) {
            return false;
        }
        DeviceColumn v_orig =
            EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::PROJECTION);
        if (!v_orig.IsNativeNested() && (v_orig.IsStoreRef() || v_orig.IsTransientDict())) {
            EnsureFlatOnGpu(v_orig, state.device_id);
        }
        DeviceColumn s_val =
            GatherColumn(v_orig, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        const bool is_first = (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE);
        DeviceColumn pick =
            MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, n, state.device_id);
        if (is_first) {
            for (int k = frame.num_spans - 1; k >= 0; --k) {
                TenzzaExprProgramDesc np;
                std::memset(&np, 0, sizeof(np));
                np.num_instructions = 3u;
                np.output_reg = 2u;
                np.output_dtype = TENZZA_DTYPE_BOOL;
                np.num_inputs = 2u;
                np.max_live_regs = 3u;
                InitWindowExprInstr(np.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
                InitWindowExprInstr(np.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
                InitWindowExprInstr(np.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
                std::vector<const DeviceColumn *> ins;
                ins.push_back(&frame.span_lo[k]);
                ins.push_back(&frame.span_hi[k]);
                DeviceColumn non_empty =
                    RunCompiledProgramOnGpu(state, np, ins, LogicalType::BOOLEAN);
                pick = RunI32SelectWin(state, non_empty, frame.span_lo[k], pick);
            }
        } else {
            for (int k = 0; k < frame.num_spans; ++k) {
                TenzzaExprProgramDesc np;
                std::memset(&np, 0, sizeof(np));
                np.num_instructions = 3u;
                np.output_reg = 2u;
                np.output_dtype = TENZZA_DTYPE_BOOL;
                np.num_inputs = 2u;
                np.max_live_regs = 3u;
                InitWindowExprInstr(np.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
                InitWindowExprInstr(np.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
                InitWindowExprInstr(np.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
                std::vector<const DeviceColumn *> ins;
                ins.push_back(&frame.span_lo[k]);
                ins.push_back(&frame.span_hi[k]);
                DeviceColumn non_empty =
                    RunCompiledProgramOnGpu(state, np, ins, LogicalType::BOOLEAN);
                DeviceColumn last_idx =
                    RunUnaryI32OpWin(state, frame.span_hi[k], TENZZA_EOP_SUBTRACT, 1LL);
                pick = RunI32SelectWin(state, non_empty, last_idx, pick);
            }
        }
        DeviceColumn sorted_res = GatherColumn(s_val, pick.data.As<int32_t>(), n,
                                               /*allow_null_sentinel=*/true, state.device_id);
        if (sorted_res.logical_type != wexpr.return_type) {
            sorted_res = CastColumnOnGpu(state, sorted_res, wexpr.return_type);
        }
        out_orig = GatherColumn(sorted_res, frame.inv_perm_i32.data.As<int32_t>(), n, false,
                                state.device_id);
        state.RecordVariant("window.general_t1", "window_general_t1");
        return true;
    }

    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate || wexpr.distinct ||
        !wexpr.arg_orders.empty() || wexpr.ignore_nulls) {
        return false;
    }
    const std::string lname = StringUtil::Lower(wexpr.aggregate->name);

    // COUNT(*)
    if (lname == "count_star" || (lname == "count" && wexpr.children.empty())) {
        DeviceColumn sorted_cnt;
        if (wexpr.filter_expr == nullptr) {
            DeviceColumn acc_i32 =
                MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER, n, state.device_id);
            for (int k = 0; k < frame.num_spans; ++k) {
                DeviceColumn len_k = RunBinaryI32OpWin(state, frame.span_hi[k], frame.span_lo[k],
                                                    TENZZA_EOP_SUBTRACT);
                acc_i32 = RunBinaryI32OpWin(state, acc_i32, len_k, TENZZA_EOP_ADD);
            }
            sorted_cnt = CastColumnOnGpu(state, acc_i32, wexpr.return_type);
        } else {
            DeviceColumn active =
                BuildSortedActiveFlagI64Win(state, input, frame, nullptr, wexpr.filter_expr.get());
            DeviceColumn psum = ComputePaddedExclusivePrefixSumWin(state, active);
            sorted_cnt = EvalSpanSumFromPrefixWin(state, frame, psum);
            if (sorted_cnt.logical_type != wexpr.return_type) {
                sorted_cnt = CastColumnOnGpu(state, sorted_cnt, wexpr.return_type);
            }
        }
        out_orig = GatherColumn(sorted_cnt, frame.inv_perm_i32.data.As<int32_t>(), n, false,
                                state.device_id);
        state.RecordVariant("window.general_t1", "window_general_t1");
        return true;
    }

    // COUNT(x)
    if (lname == "count" && wexpr.children.size() == 1u && wexpr.children[0]) {
        if (wexpr.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
            out_orig = MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n,
                                               state.device_id);
            state.RecordVariant("window.general_t1", "window_general_t1");
            return true;
        }
        DeviceColumn v_orig =
            EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        if (!v_orig.IsNativeNested() && (v_orig.IsStoreRef() || v_orig.IsTransientDict())) {
            EnsureFlatOnGpu(v_orig, state.device_id);
        }
        DeviceColumn s_val =
            GatherColumn(v_orig, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn active =
            BuildSortedActiveFlagI64Win(state, input, frame, &s_val, wexpr.filter_expr.get());
        DeviceColumn psum = ComputePaddedExclusivePrefixSumWin(state, active);
        DeviceColumn sorted_cnt = EvalSpanSumFromPrefixWin(state, frame, psum);
        if (sorted_cnt.logical_type != wexpr.return_type) {
            sorted_cnt = CastColumnOnGpu(state, sorted_cnt, wexpr.return_type);
        }
        out_orig = GatherColumn(sorted_cnt, frame.inv_perm_i32.data.As<int32_t>(), n, false,
                                state.device_id);
        state.RecordVariant("window.general_t1", "window_general_t1");
        return true;
    }

    // F64 SUM(x) / AVG(x) (only when return_type is DOUBLE/FLOAT; exact DECIMAL/HUGEINT
    // SUM uses Tier-2 I128 when within budget so zero precision loss!).
    if ((lname == "sum" || lname == "sum_no_overflow" || lname == "avg") &&
        wexpr.children.size() == 1u && wexpr.children[0] &&
        (wexpr.return_type.id() == LogicalTypeId::DOUBLE ||
         wexpr.return_type.id() == LogicalTypeId::FLOAT)) {
        const LogicalType &in_t = wexpr.children[0]->return_type;
        if (in_t.id() == LogicalTypeId::SQLNULL) {
            out_orig = MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
            state.RecordVariant("window.general_t1", "window_general_t1");
            return true;
        }
        // For AVG(DECIMAL(19..38)) or HUGEINT let Tier-2 exact I128 handle if small enough, else F64.
        if (in_t.id() == LogicalTypeId::HUGEINT || in_t.id() == LogicalTypeId::UHUGEINT ||
            (in_t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(in_t) > 18u)) {
            return false;
        }
        DeviceColumn v_orig =
            EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        if (v_orig.logical_type.id() != LogicalTypeId::DOUBLE) {
            v_orig = CastColumnOnGpu(state, v_orig, LogicalType::DOUBLE);
        }
        if (v_orig.IsStoreRef() || v_orig.IsTransientDict()) {
            EnsureFlatOnGpu(v_orig, state.device_id);
        }
        DeviceColumn s_val =
            GatherColumn(v_orig, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn active =
            BuildSortedActiveFlagI64Win(state, input, frame, &s_val, wexpr.filter_expr.get());
        DeviceColumn psum_cnt = ComputePaddedExclusivePrefixSumWin(state, active);
        DeviceColumn s_cnt = EvalSpanSumFromPrefixWin(state, frame, psum_cnt);

        // Zero out inactive / NULL entries and canonicalize -0.0 -> +0.0 before prefix sum.
        TenzzaExprProgramDesc maskp;
        std::memset(&maskp, 0, sizeof(maskp));
        maskp.num_instructions = 7u;
        maskp.output_reg = 6u;
        maskp.output_dtype = TENZZA_DTYPE_F64;
        maskp.num_inputs = 2u;
        maskp.max_live_regs = 7u;
        InitWindowExprInstr(maskp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(maskp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64);
        InitWindowExprInstr(maskp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(maskp.instructions[3], TENZZA_EOP_GREATER_THAN, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(maskp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_F64,
                            DoubleBitsWin(0.0));
        InitWindowExprInstr(maskp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 3u, 1u, TENZZA_DTYPE_F64, 0LL,
                  0u, 4u);
        InitWindowExprInstr(maskp.instructions[6], TENZZA_EOP_ADD, 6u, 5u, 4u, TENZZA_DTYPE_F64);
        std::vector<const DeviceColumn *> mins;
        mins.push_back(&active);
        mins.push_back(&s_val);
        DeviceColumn masked_v = RunCompiledProgramOnGpu(state, maskp, mins, LogicalType::DOUBLE);
        masked_v.has_nulls = false;
        // Guard global F64 prefix sum against NaN/Inf/huge-magnitude poisoning across partitions.
        if (HasNonFiniteOrLargeF64Win(state, masked_v, 1e12, true)) {
            return false;
        }
        DeviceColumn psum_val = ComputePaddedExclusivePrefixSumWin(state, masked_v);
        if (HasNonFiniteOrLargeF64Win(state, psum_val, 0.0, false)) {
            return false;
        }
        DeviceColumn s_sum = EvalSpanSumFromPrefixWin(state, frame, psum_val);

        // Finalize: if cnt == 0 -> NULL, else canonicalized sum (or sum / cnt for AVG).
        TenzzaExprProgramDesc finp;
        std::memset(&finp, 0, sizeof(finp));
        finp.num_inputs = 2u;
        finp.output_dtype = TENZZA_DTYPE_F64;
        uint16_t pc = 0u;
        InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64); // cnt
        InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64); // sum
        InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_GREATER_THAN, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_F64, 0LL,
                  static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
        uint8_t val_reg = 1u;
        if (lname == "avg") {
            InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_CAST, 5u, 0u, 0u, TENZZA_DTYPE_F64);
            InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_DIVIDE, 6u, 1u, 5u, TENZZA_DTYPE_F64);
            val_reg = 6u;
        }
        InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_CONSTANT, 7u, 0u, 0u, TENZZA_DTYPE_F64,
                            DoubleBitsWin(0.0));
        InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_ADD, 8u, val_reg, 7u, TENZZA_DTYPE_F64);
        InitWindowExprInstr(finp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 9u, 3u, 8u, TENZZA_DTYPE_F64,
                  0LL, 0u, 4u);
        finp.num_instructions = pc;
        finp.output_reg = 9u;
        finp.max_live_regs = 10u;
        std::vector<const DeviceColumn *> fins;
        fins.push_back(&s_cnt);
        fins.push_back(&s_sum);
        DeviceColumn sorted_res = RunCompiledProgramOnGpu(state, finp, fins, LogicalType::DOUBLE);
        if (sorted_res.logical_type != wexpr.return_type) {
            sorted_res = CastColumnOnGpu(state, sorted_res, wexpr.return_type);
            if (sorted_res.logical_type.id() == LogicalTypeId::FLOAT) {
                TenzzaExprProgramDesc canf32;
                std::memset(&canf32, 0, sizeof(canf32));
                canf32.num_inputs = 1u;
                canf32.num_instructions = 3u;
                canf32.output_reg = 2u;
                canf32.output_dtype = TENZZA_DTYPE_F32;
                canf32.max_live_regs = 3u;
                InitWindowExprInstr(canf32.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u,
                                    TENZZA_DTYPE_F32);
                InitWindowExprInstr(canf32.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u,
                                    TENZZA_DTYPE_F32, 0LL);
                InitWindowExprInstr(canf32.instructions[2], TENZZA_EOP_ADD, 2u, 0u, 1u,
                                    TENZZA_DTYPE_F32);
                sorted_res = RunCompiledProgramOnGpu(
                    state, canf32, std::vector<const DeviceColumn *>(1u, &sorted_res),
                    wexpr.return_type);
            }
        }
        out_orig = GatherColumn(sorted_res, frame.inv_perm_i32.data.As<int32_t>(), n, false,
                                state.device_id);
        state.RecordVariant("window.general_t1", "window_general_t1");
        return true;
    }

    // Exact zero-overflow O(N) 3-limb I128 prefix-sum for SUM(I8..I64 / DECIMAL(1..18, s))
    // returning HUGEINT or DECIMAL(38, s) (handles million-row unpartitioned calendar RANGE!).
    if ((lname == "sum" || lname == "sum_no_overflow") && wexpr.children.size() == 1u &&
        wexpr.children[0] &&
        (wexpr.return_type.id() == LogicalTypeId::HUGEINT ||
         (wexpr.return_type.id() == LogicalTypeId::DECIMAL &&
          wexpr.return_type.InternalType() == PhysicalType::INT128))) {
        const LogicalType &in_t = wexpr.children[0]->return_type;
        const bool is_narrow_dec =
            (in_t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(in_t) <= 18u &&
             wexpr.return_type.id() == LogicalTypeId::DECIMAL &&
             DecimalType::GetScale(in_t) == DecimalType::GetScale(wexpr.return_type));
        const bool is_signed_int64 =
            (in_t.id() == LogicalTypeId::TINYINT || in_t.id() == LogicalTypeId::SMALLINT ||
             in_t.id() == LogicalTypeId::INTEGER || in_t.id() == LogicalTypeId::BIGINT);
        if (in_t.id() == LogicalTypeId::SQLNULL) {
            out_orig = MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
            state.RecordVariant("window.general_t1", "window_general_t1");
            return true;
        }
        if (is_narrow_dec || is_signed_int64) {
            DeviceColumn v_orig =
                EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
            if (v_orig.IsStoreRef() || v_orig.IsTransientDict()) {
                EnsureFlatOnGpu(v_orig, state.device_id);
            }
            // View narrow DECIMAL physical storage directly as I64 without rescaling.
            DeviceColumn v_i64;
            if (is_narrow_dec && v_orig.dtype == TENZZA_DTYPE_I64) {
                v_i64 = ShareColumn(v_orig);
                v_i64.logical_type = LogicalType::BIGINT;
            } else if (is_narrow_dec) {
                DeviceColumn raw_i = ShareColumn(v_orig);
                raw_i.logical_type = (v_orig.dtype == TENZZA_DTYPE_I16) ? LogicalType::SMALLINT
                                                                        : LogicalType::INTEGER;
                v_i64 = CastColumnOnGpu(state, raw_i, LogicalType::BIGINT);
            } else {
                v_i64 = (v_orig.dtype == TENZZA_DTYPE_I64)
                            ? ShareColumn(v_orig)
                            : CastColumnOnGpu(state, v_orig, LogicalType::BIGINT);
            }
            DeviceColumn s_val =
                GatherColumn(v_i64, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
            DeviceColumn active =
                BuildSortedActiveFlagI64Win(state, input, frame, &s_val, wexpr.filter_expr.get());
            DeviceColumn psum_cnt = ComputePaddedExclusivePrefixSumWin(state, active);
            DeviceColumn s_cnt = EvalSpanSumFromPrefixWin(state, frame, psum_cnt);

            // Mask inactive / NULL rows to 0.
            TenzzaExprProgramDesc maskp;
            std::memset(&maskp, 0, sizeof(maskp));
            maskp.num_instructions = 6u;
            maskp.output_reg = 5u;
            maskp.output_dtype = TENZZA_DTYPE_I64;
            maskp.num_inputs = 2u;
            maskp.max_live_regs = 6u;
            InitWindowExprInstr(maskp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(maskp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(maskp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
            InitWindowExprInstr(maskp.instructions[3], TENZZA_EOP_GREATER_THAN, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
            InitWindowExprInstr(maskp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
            InitWindowExprInstr(maskp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 3u, 1u, TENZZA_DTYPE_I64,
                      0LL, 0u, 4u);
            std::vector<const DeviceColumn *> mins;
            mins.push_back(&active);
            mins.push_back(&s_val);
            DeviceColumn mv = RunCompiledProgramOnGpu(state, maskp, mins, LogicalType::BIGINT);
            mv.has_nulls = false;

            // Split mv into 3 base-2^21 signed limbs (each |limb| < 2^21 -> prefix sum < 2^52).
            static const int64_t kBase21 = (1LL << 21);
            auto eval_div_mod = [&](const DeviceColumn &x, DeviceColumn &q_out,
                                    DeviceColumn &r_out) {
                TenzzaExprProgramDesc qp;
                std::memset(&qp, 0, sizeof(qp));
                qp.num_instructions = 3u;
                qp.output_reg = 2u;
                qp.output_dtype = TENZZA_DTYPE_I64;
                qp.num_inputs = 1u;
                qp.max_live_regs = 3u;
                InitWindowExprInstr(qp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(qp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64,
                          kBase21);
                InitWindowExprInstr(qp.instructions[2], TENZZA_EOP_INT_DIV, 2u, 0u, 1u, TENZZA_DTYPE_I64);
                q_out = RunCompiledProgramOnGpu(state, qp, std::vector<const DeviceColumn *>(1u, &x),
                                                LogicalType::BIGINT);
                q_out.has_nulls = false;

                TenzzaExprProgramDesc rp;
                std::memset(&rp, 0, sizeof(rp));
                rp.num_instructions = 5u;
                rp.output_reg = 4u;
                rp.output_dtype = TENZZA_DTYPE_I64;
                rp.num_inputs = 2u;
                rp.max_live_regs = 5u;
                InitWindowExprInstr(rp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(rp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(rp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64,
                          kBase21);
                InitWindowExprInstr(rp.instructions[3], TENZZA_EOP_MULTIPLY, 3u, 1u, 2u, TENZZA_DTYPE_I64);
                InitWindowExprInstr(rp.instructions[4], TENZZA_EOP_SUBTRACT, 4u, 0u, 3u, TENZZA_DTYPE_I64);
                std::vector<const DeviceColumn *> rins;
                rins.push_back(&x);
                rins.push_back(&q_out);
                r_out = RunCompiledProgramOnGpu(state, rp, rins, LogicalType::BIGINT);
                r_out.has_nulls = false;
            };

            DeviceColumn q0, limb0, limb2, limb1;
            eval_div_mod(mv, q0, limb0);
            eval_div_mod(q0, limb2, limb1);

            DeviceColumn s_l0 = EvalSpanSumFromPrefixWin(state, frame,
                                                      ComputePaddedExclusivePrefixSumWin(state, limb0));
            DeviceColumn s_l1 = EvalSpanSumFromPrefixWin(state, frame,
                                                      ComputePaddedExclusivePrefixSumWin(state, limb1));
            DeviceColumn s_l2 = EvalSpanSumFromPrefixWin(state, frame,
                                                      ComputePaddedExclusivePrefixSumWin(state, limb2));

            // Reconstruct exact I128 = ((l2 * 2^21 + l1) * 2^21 + l0), NULL when s_cnt == 0.
            TenzzaExprProgramDesc rec;
            std::memset(&rec, 0, sizeof(rec));
            rec.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
            rec.num_inputs = 4u;
            rec.output_dtype = TENZZA_DTYPE_I128;
            uint16_t pc = 0u;
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64); // cnt
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64); // l0
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_I64); // l1
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_COLUMN, 3u, 3u, 0u, TENZZA_DTYPE_I64); // l2
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I64,
                      kBase21);
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CAST, 5u, 4u, 0u, TENZZA_DTYPE_I128); // B128
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CAST, 6u, 3u, 0u, TENZZA_DTYPE_I128); // l2_128
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CAST, 7u, 2u, 0u, TENZZA_DTYPE_I128); // l1_128
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CAST, 8u, 1u, 0u, TENZZA_DTYPE_I128); // l0_128
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_MULTIPLY, 9u, 6u, 5u, TENZZA_DTYPE_I128);
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_ADD, 10u, 9u, 7u, TENZZA_DTYPE_I128);
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_MULTIPLY, 11u, 10u, 5u, TENZZA_DTYPE_I128);
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_ADD, 12u, 11u, 8u, TENZZA_DTYPE_I128);
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CONSTANT, 13u, 0u, 0u, TENZZA_DTYPE_I64,
                      0LL);
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_GREATER_THAN, 14u, 0u, 13u,
                      TENZZA_DTYPE_BOOL);
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CONSTANT, 13u, 0u, 0u, TENZZA_DTYPE_I128,
                      0LL, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
            InitWindowExprInstr(rec.instructions[pc++], TENZZA_EOP_CASE_WHEN, 15u, 14u, 12u,
                      TENZZA_DTYPE_I128, 0LL, 0u, 13u);
            rec.num_instructions = pc;
            rec.output_reg = 15u;
            rec.max_live_regs = 16u;
            std::vector<const DeviceColumn *> rec_ins;
            rec_ins.push_back(&s_cnt);
            rec_ins.push_back(&s_l0);
            rec_ins.push_back(&s_l1);
            rec_ins.push_back(&s_l2);
            DeviceColumn sorted_res =
                RunCompiledProgramOnGpu(state, rec, rec_ins, wexpr.return_type);
            sorted_res.logical_type = wexpr.return_type;
            out_orig = GatherColumn(sorted_res, frame.inv_perm_i32.data.As<int32_t>(), n, false,
                                    state.device_id);
            state.RecordVariant("window.general_t1", "window_general_t1");
            return true;
        }
    }
    return false;
}

// Tier-1 O(N log N) zero-expansion GPU cumulative DISTINCT for COUNT / SUM / AVG(DISTINCT x)
// over ANY `UNBOUNDED PRECEDING .. <end>` frame with NO_OTHER exclude and no arg ORDER BY.
bool TryExecuteCumulativeDistinctO_NlogN(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundWindowExpression &wexpr,
                                         DeviceColumn &out_orig) {
    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate || !wexpr.distinct ||
        wexpr.start != WindowBoundary::UNBOUNDED_PRECEDING || wexpr.start_expr != nullptr ||
        wexpr.exclude_clause != WindowExcludeMode::NO_OTHER || wexpr.ignore_nulls ||
        !wexpr.arg_orders.empty() || wexpr.children.size() != 1u || !wexpr.children[0]) {
        return false;
    }
    const std::string lname = StringUtil::Lower(wexpr.aggregate->name);
    const bool is_count = (lname == "count");
    const bool is_sum = (lname == "sum" || lname == "sum_no_overflow");
    const bool is_avg =
        (lname == "avg" && wexpr.return_type.id() == LogicalTypeId::DOUBLE);
    if (!is_count && !is_sum && !is_avg) {
        return false;
    }
    const uint64_t n = input.row_count;
    if (wexpr.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
        out_orig = is_count ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n,
                                                      state.device_id)
                            : MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window");
        return true;
    }

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasGroupedAgg()) {
        return false;
    }

    // 1. Evaluate value column (supporting composite STRUCT for COUNT(DISTINCT (a, b))).
    DeviceColumn val_orig;
    bool composite_count = false;
    if (is_count && TryEvalCompositeDistinctArgOnGpu(state, input, *wexpr.children[0], val_orig)) {
        composite_count = true;
    } else {
        CheckNonBinaryCollationOrThrow(*wexpr.children[0]);
        val_orig =
            EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
    }
    if (!val_orig.IsNativeNested() && (val_orig.IsStoreRef() || val_orig.IsTransientDict())) {
        EnsureFlatOnGpu(val_orig, state.device_id);
    }

    // 2. Sort input by (dense_pid, orders...) -> frame.perm_i32 & frame.s_pid.
    SortedWindowFrame frame;
    ComputeSortedWindowFrameBounds(state, input, wexpr, frame);

    // 3. Gather sorted value + active filter mask, compact to active non-null rows.
    DeviceColumn s_val =
        GatherColumn(val_orig, frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
    DeviceColumn active_i64 =
        BuildSortedActiveFlagI64Win(state, input, frame, &s_val, wexpr.filter_expr.get());
    DeviceColumn active_u8 = CastColumnOnGpu(state, active_i64, LogicalType::BOOLEAN);
    EnsureFlatOnGpu(active_u8, state.device_id);

    DeviceBuffer d_surv_s(n * sizeof(uint32_t), state.device_id);
    uint64_t surv_n = 0ULL;
    CheckPrimStatus(papi.select_nonzero(active_u8.data.As<uint8_t>(), nullptr, n,
                                        d_surv_s.As<uint32_t>(), &surv_n, state.device_id),
                    "CumulativeDistinct:select_surv");
    state.RecordKernelLaunch(1ULL);
    if (surv_n == 0ULL) {
        out_orig = is_count ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, n,
                                                      state.device_id)
                            : MakeAllNullColumnOnGpu(wexpr.return_type, n, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window");
        return true;
    }

    // 4. Assign dense (pid, val) ID over surviving rows, then compute MIN(surv_s) per unique pair!
    DeviceColumn surv_pid =
        GatherColumn(frame.s_pid, d_surv_s.As<int32_t>(), surv_n, false, state.device_id);
    DeviceColumn surv_val =
        GatherColumn(s_val, d_surv_s.As<int32_t>(), surv_n, false, state.device_id);
    std::vector<DeviceColumn> pair_keys;
    pair_keys.push_back(std::move(surv_pid));
    pair_keys.push_back(std::move(surv_val));
    DeviceColumn pair_gid;
    std::vector<DeviceColumn> unused_pu;
    uint64_t num_pairs = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, pair_keys, surv_n, pair_gid, unused_pu, num_pairs)) {
        return false;
    }
    EnsureFlatOnGpu(pair_gid, state.device_id);

    DeviceColumn surv_pos_i32;
    surv_pos_i32.logical_type = LogicalType::INTEGER;
    surv_pos_i32.dtype = TENZZA_DTYPE_I32;
    surv_pos_i32.row_count = surv_n;
    surv_pos_i32.byte_count = surv_n * sizeof(int32_t);
    surv_pos_i32.has_nulls = false;
    surv_pos_i32.device_id = state.device_id;
    surv_pos_i32.data = std::move(d_surv_s);

    TenzzaColumnView agg_views[2];
    agg_views[0] = pair_gid.MakeView();
    agg_views[1] = surv_pos_i32.MakeView();
    TenzzaTableDesc tdesc;
    std::memset(&tdesc, 0, sizeof(tdesc));
    tdesc.num_cols = 2u;
    tdesc.row_count = surv_n;
    tdesc.cols = agg_views;

    TenzzaAggKeySpec kspec;
    std::memset(&kspec, 0, sizeof(kspec));
    kspec.col_idx = 0u;
    TenzzaAggSpec aspec;
    std::memset(&aspec, 0, sizeof(aspec));
    aspec.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_MIN);
    aspec.value_col_idx = 1u;

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = 1u;
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.ndv_hint = num_pairs;
    plan.keys = &kspec;
    plan.aggs = &aspec;

    uint64_t cap = std::max<uint64_t>(1ULL, num_pairs);
    DeviceColumn out_k = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL,
                                              true, state.device_id);
    DeviceColumn first_s = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, cap, 0ULL,
                                                true, state.device_id);
    TenzzaColumnView ok_v = out_k.MakeMutableView();
    TenzzaColumnView fs_v = first_s.MakeMutableView();
    TenzzaAggResultDesc ares;
    std::memset(&ares, 0, sizeof(ares));
    ares.capacity_groups = cap;
    ares.out_key_cols = &ok_v;
    ares.out_agg_cols = &fs_v;
    const int32_t arc = api.agg_eval(&tdesc, &plan, &ares, state.device_id);
    if (arc == TENZZA_ERR_CANCELLED) {
        throw InterruptException();
    }
    if (arc != TENZZA_AGG_OK) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);
    first_s.row_count = ares.out_num_groups;

    // 5. Scatter `is_first[first_s[i]] = 1` on GPU via histogram_scatter.
    DeviceColumn is_first_i64 = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, n, 0ULL,
                                                     false, state.device_id);
    CheckPrimStatus(
        papi.device_memset(is_first_i64.data.Data(), 0, n * sizeof(int64_t), state.device_id),
        "CumulativeDistinct:zero_is_first");
    TenzzaColumnView if_v = is_first_i64.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(first_s.data.As<uint32_t>(), nullptr, first_s.row_count,
                                           static_cast<uint32_t>(n), &if_v, state.device_id),
                    "CumulativeDistinct:scatter_is_first");
    state.RecordKernelLaunch(1ULL);
    is_first_i64.has_nulls = false;

    // 6a. Fast O(N) path for COUNT(DISTINCT x): exclusive prefix sum of is_first_i64!
    if (is_count) {
        DeviceColumn psum = ComputePaddedExclusivePrefixSumWin(state, is_first_i64);
        DeviceColumn sorted_cnt = EvalSpanSumFromPrefixWin(state, frame, psum);
        if (sorted_cnt.logical_type != wexpr.return_type) {
            sorted_cnt = CastColumnOnGpu(state, sorted_cnt, wexpr.return_type);
        }
        out_orig = GatherColumn(sorted_cnt, frame.inv_perm_i32.data.As<int32_t>(), n, false,
                                state.device_id);
        state.RecordVariant("window.native_gpu", "native_window");
        return true;
    }

    // 6b. For SUM(DISTINCT x) / AVG(DISTINCT x): mask non-first rows to NULL in original row order
    //     and delegate to exact native GPU window (M4 general for standard frames, O(N) prefix sum
    //     for F64 calendar frames)!
    (void)composite_count;
    DeviceColumn is_first_orig = GatherColumn(is_first_i64, frame.inv_perm_i32.data.As<int32_t>(),
                                              n, false, state.device_id);
    DeviceColumn orig_arange = MakeArangeI32ColWin(state, n);
    TenzzaExprProgramDesc mp;
    std::memset(&mp, 0, sizeof(mp));
    mp.num_instructions = 6u;
    mp.output_reg = 5u;
    mp.output_dtype = TENZZA_DTYPE_I32;
    mp.num_inputs = 2u;
    mp.max_live_regs = 6u;
    InitWindowExprInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
    InitWindowExprInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(mp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
    InitWindowExprInstr(mp.instructions[3], TENZZA_EOP_GREATER_THAN, 3u, 0u, 2u, TENZZA_DTYPE_BOOL);
    InitWindowExprInstr(mp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I32, -1LL);
    InitWindowExprInstr(mp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 3u, 1u, TENZZA_DTYPE_I32, 0LL, 0u, 4u);
    std::vector<const DeviceColumn *> mins;
    mins.push_back(&is_first_orig);
    mins.push_back(&orig_arange);
    DeviceColumn gather_mask = RunCompiledProgramOnGpu(state, mp, mins, LogicalType::INTEGER);
    DeviceColumn masked_orig_val = GatherColumn(val_orig, gather_mask.data.As<int32_t>(), n,
                                                /*allow_null_sentinel=*/true, state.device_id);

    // Clone BoundWindowExpression without DISTINCT or FILTER, pointing child[0] to masked_orig_val.
    idx_t synth_tbl = 3000000ULL;
    for (size_t i = 0u; i < input.bindings.size(); ++i) {
        if (input.bindings[i].table_index >= synth_tbl) {
            synth_tbl = input.bindings[i].table_index + 1ULL;
        }
    }
    synth_tbl += 31ULL;
    DeviceTable work_in = ShareTable(input);
    const LogicalType val_ltype = masked_orig_val.logical_type;
    work_in.columns.push_back(std::move(masked_orig_val));
    work_in.bindings.push_back(ColumnBinding(synth_tbl, 0));

    unique_ptr<Expression> copied = wexpr.Copy();
    BoundWindowExpression &w_nodist = copied->Cast<BoundWindowExpression>();
    w_nodist.distinct = false;
    w_nodist.filter_expr.reset();
    w_nodist.children[0] = make_uniq<BoundColumnRefExpression>(val_ltype, ColumnBinding(synth_tbl, 0));

    std::string m4_fail;
    TenzzaWindowFrameKind fkind = TENZZA_WIN_FRAME_UNSUPPORTED;
    TenzzaWindowExtFrameSpec ext_spec;
    std::memset(&ext_spec, 0, sizeof(ext_spec));
    if (ClassifyM4GeneralWindowFrame(w_nodist, fkind, ext_spec, m4_fail)) {
        TenzzaWindowFunc fk = TENZZA_WIN_SUM_I128;
        if (TryMapWindowFunctionKind(w_nodist, fk, m4_fail)) {
            out_orig = ExecuteM4GeneralWindowExprOnGpu(state, work_in, w_nodist, fk, fkind, ext_spec);
            return true;
        }
    }

    // Calendar-month/wide-RANGE fallback: reuse our already-computed `frame` in O(N) if F64!
    if (TryEvalZeroExpansionCoreWindow(state, work_in, w_nodist, frame, out_orig)) {
        return true;
    }
    return false;
}

void CollectBindingsFromExpr(const Expression &expr, std::unordered_set<uint64_t> &keys_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &ref = expr.Cast<BoundColumnRefExpression>();
        const uint64_t key = (static_cast<uint64_t>(ref.binding.table_index) << 32u) |
                             static_cast<uint64_t>(ref.binding.column_index);
        keys_out.insert(key);
        return;
    }
    ExpressionIterator::EnumerateChildren(
        expr, [&](const Expression &child) { CollectBindingsFromExpr(child, keys_out); });
}

// Tier-2 General GPU Frame-Expansion Executor: expands disjoint frame spans on GPU via
// `repeat_interleave` in dynamically sized batches (<= kPairBatchBudget pairs per batch, O(1)
// bounded VRAM for arbitrarily large windows), executes the GPU grouped aggregate pipeline by
// batch-local `out_s`, concatenates batch outputs on GPU, and unpermutes!
DeviceColumn ExecuteViaFrameExpansionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                           const BoundWindowExpression &wexpr,
                                           const SortedWindowFrame &frame) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t n = frame.n;

    // 1. Compute per-span lengths and per-row cumulative pair counts on GPU.
    DeviceColumn span_len_u32[3];
    DeviceColumn row_len_i64;
    for (int k = 0; k < frame.num_spans; ++k) {
        DeviceColumn len_i32 =
            RunBinaryI32OpWin(state, frame.span_hi[k], frame.span_lo[k], TENZZA_EOP_SUBTRACT);
        span_len_u32[k] = CastColumnOnGpu(state, len_i32, LogicalType::UINTEGER);
        EnsureFlatOnGpu(span_len_u32[k], state.device_id);
        DeviceColumn len_i64 = CastColumnOnGpu(state, len_i32, LogicalType::BIGINT);
        if (k == 0) {
            row_len_i64 = std::move(len_i64);
        } else {
            TenzzaExprProgramDesc addp;
            std::memset(&addp, 0, sizeof(addp));
            addp.num_instructions = 3u;
            addp.output_reg = 2u;
            addp.output_dtype = TENZZA_DTYPE_I64;
            addp.num_inputs = 2u;
            addp.max_live_regs = 3u;
            InitWindowExprInstr(addp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(addp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(addp.instructions[2], TENZZA_EOP_ADD, 2u, 0u, 1u, TENZZA_DTYPE_I64);
            std::vector<const DeviceColumn *> ains;
            ains.push_back(&row_len_i64);
            ains.push_back(&len_i64);
            row_len_i64 = RunCompiledProgramOnGpu(state, addp, ains, LogicalType::BIGINT);
        }
    }
    DeviceColumn row_len_u64 = CastColumnOnGpu(state, row_len_i64, LogicalType::UBIGINT);
    uint64_t total_pairs = 0ULL;
    DeviceColumn row_psum_u64 = ComputePaddedExclusivePrefixSumWin(state, row_len_u64, &total_pairs);

    // Build prototype synthetic BoundAggregateExpression for the window function.
    unique_ptr<BoundAggregateExpression> ba_proto;
    bool synthetic_first_last_value = false;
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE && wexpr.aggregate) {
        ba_proto = BuildWindowBoundAggExpr(wexpr);
        const std::string proto_lname = StringUtil::Lower(ba_proto->function.name);
        if ((proto_lname == "min" || proto_lname == "max") && ba_proto->children.size() == 1u) {
            // DISTINCT and arg ORDER BY are mathematically idempotent on 1-arg MIN / MAX.
            ba_proto->aggr_type = AggregateType::NON_DISTINCT;
            ba_proto->order_bys.reset();
        }
    } else if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE ||
               wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        // Implement FIRST_VALUE / LAST_VALUE (including IGNORE NULLS!) via ordered ANY_VALUE/FIRST.
        synthetic_first_last_value = true;
        vector<LogicalType> fn_args;
        fn_args.push_back(wexpr.return_type);
        AggregateFunction fn_desc(wexpr.ignore_nulls ? "any_value" : "first", fn_args,
                                  wexpr.return_type, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  FunctionNullHandling::DEFAULT_NULL_HANDLING);
        vector<unique_ptr<Expression>> ch;
        ch.push_back(wexpr.children[0]->Copy());
        ba_proto = make_uniq<BoundAggregateExpression>(fn_desc, std::move(ch), nullptr, nullptr,
                                                       AggregateType::NON_DISTINCT);
        ba_proto->return_type = wexpr.return_type;
    } else {
        throw NotImplementedException("Unsupported window function for GPU frame expansion");
    }

    const bool zero_on_empty = IsZeroOnEmptyAggregate(*ba_proto);
    if (total_pairs == 0ULL) {
        state.RecordVariant("window.native_gpu", "native_window");
        return MakeEmptyAggDefaultColumnOnGpu(state, *ba_proto, n);
    }

    // 2. Partition sorted output rows [0..N) into dynamic batches with <= kPairBatchBudget pairs.
    std::vector<std::pair<uint64_t, uint64_t>> batches;
    if (total_pairs <= kPairBatchBudget) {
        batches.push_back(std::make_pair(0ULL, n));
    } else {
        std::vector<uint64_t> h_psum(static_cast<size_t>(n + 1ULL), 0ULL);
        CheckPrimStatus(
            papi.memcpy_d2h(h_psum.data(), row_psum_u64.data.Data(),
                            (n + 1ULL) * sizeof(uint64_t), state.device_id),
            "FrameExpand:d2h_row_psum");
        uint64_t cur = 0ULL;
        while (cur < n) {
            const uint64_t limit = h_psum[static_cast<size_t>(cur)] + kPairBatchBudget;
            std::vector<uint64_t>::const_iterator it = std::upper_bound(
                h_psum.begin() + static_cast<ptrdiff_t>(cur + 1ULL), h_psum.end(), limit);
            uint64_t end = static_cast<uint64_t>(it - h_psum.begin()) - 1ULL;
            if (end <= cur) {
                end = cur + 1ULL; // single row exceeds budget; still advance 1 row
            }
            batches.push_back(std::make_pair(cur, end));
            cur = end;
        }
    }

    // Precompute referenced input column keys & synthetic table index once across all batches.
    std::unordered_set<uint64_t> needed_keys;
    for (size_t i = 0u; i < ba_proto->children.size(); ++i) {
        if (ba_proto->children[i]) {
            CollectBindingsFromExpr(*ba_proto->children[i], needed_keys);
        }
    }
    if (ba_proto->filter) {
        CollectBindingsFromExpr(*ba_proto->filter, needed_keys);
    }
    if (ba_proto->order_bys) {
        for (size_t o = 0u; o < ba_proto->order_bys->orders.size(); ++o) {
            if (ba_proto->order_bys->orders[o].expression) {
                CollectBindingsFromExpr(*ba_proto->order_bys->orders[o].expression, needed_keys);
            }
        }
    }

    idx_t synth_tbl = 2500000ULL;
    for (size_t i = 0u; i < input.bindings.size(); ++i) {
        if (input.bindings[i].table_index >= synth_tbl) {
            synth_tbl = input.bindings[i].table_index + 1ULL;
        }
    }
    synth_tbl += 29ULL;

    vector<LogicalType> pair_types;
    pair_types.push_back(LogicalType::INTEGER);
    pair_types.push_back(LogicalType::INTEGER);
    vector<ColumnBinding> pair_bindings;
    pair_bindings.push_back(ColumnBinding(0, 0));
    pair_bindings.push_back(ColumnBinding(0, 1));

    vector<LogicalType> out_one_type;
    out_one_type.push_back(wexpr.return_type);
    vector<ColumnBinding> out_one_bind;
    out_one_bind.push_back(ColumnBinding(0, 0));

    std::vector<DeviceTable> batch_tables;
    if (batches.size() > 1u) {
        batch_tables.reserve(batches.size());
    }
    DeviceColumn single_batch_aligned;

    for (size_t b = 0u; b < batches.size(); ++b) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t b_lo = batches[b].first;
        const uint64_t b_hi = batches[b].second;
        const uint64_t b_rows = b_hi - b_lo;
        const bool is_full = (b_lo == 0ULL && b_hi == n);

        DeviceColumn b_span_lo[3];
        DeviceColumn b_span_len_u32[3];
        DeviceColumn b_span_excl_off_i64[3];
        uint64_t b_span_totals[3] = {0ULL, 0ULL, 0ULL};
        uint64_t b_total_pairs = 0ULL;

        DeviceBuffer b_row_ids;
        if (!is_full) {
            b_row_ids = MakeArangeI32OnGpu(static_cast<int64_t>(b_lo), b_rows, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }
        DeviceColumn local_arange = MakeArangeI32ColWin(state, b_rows);

        for (int k = 0; k < frame.num_spans; ++k) {
            if (is_full) {
                b_span_lo[k] = ShareColumn(frame.span_lo[k]);
                b_span_len_u32[k] = ShareColumn(span_len_u32[k]);
            } else {
                b_span_lo[k] = GatherColumn(frame.span_lo[k], b_row_ids.As<int32_t>(), b_rows,
                                            false, state.device_id);
                b_span_len_u32[k] = GatherColumn(span_len_u32[k], b_row_ids.As<int32_t>(), b_rows,
                                                 false, state.device_id);
                EnsureFlatOnGpu(b_span_len_u32[k], state.device_id);
            }
            DeviceColumn len_u64 = CastColumnOnGpu(state, b_span_len_u32[k], LogicalType::UBIGINT);
            uint64_t tk = 0ULL;
            DeviceColumn psum_u64 = ComputePaddedExclusivePrefixSumWin(state, len_u64, &tk);
            b_span_totals[k] = tk;
            b_total_pairs += tk;
            DeviceColumn psum_i64 = CastColumnOnGpu(state, psum_u64, LogicalType::BIGINT);
            b_span_excl_off_i64[k] = GatherColumn(psum_i64, local_arange.data.As<int32_t>(),
                                                  b_rows, false, state.device_id);
        }

        DeviceColumn batch_aligned;
        if (b_total_pairs == 0ULL) {
            batch_aligned = MakeEmptyAggDefaultColumnOnGpu(state, *ba_proto, b_rows);
        } else {
            // Expand (local_out_s_i32, elem_s_i32) across non-empty spans via repeat_interleave.
            std::vector<DeviceTable> span_tables;
            for (int k = 0; k < frame.num_spans; ++k) {
                const uint64_t tk = b_span_totals[k];
                if (tk == 0ULL) {
                    continue;
                }
                DeviceColumn out_s = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32,
                                                          tk, 0ULL, false, state.device_id);
                TenzzaColumnView ar_v = local_arange.MakeView();
                TenzzaColumnView os_v = out_s.MakeMutableView();
                CheckPrimStatus(
                    papi.repeat_interleave(&ar_v, b_span_len_u32[k].data.As<uint32_t>(), tk, &os_v,
                                           state.device_id),
                    "FrameExpand:repeat_out_s");
                state.RecordKernelLaunch(1ULL);
                out_s.has_nulls = false;

                DeviceColumn base_lo = GatherColumn(b_span_lo[k], out_s.data.As<int32_t>(), tk,
                                                    false, state.device_id);
                DeviceColumn span_off = GatherColumn(b_span_excl_off_i64[k],
                                                     out_s.data.As<int32_t>(), tk, false,
                                                     state.device_id);
                DeviceColumn pair_idx_i32 = MakeArangeI32ColWin(state, tk);
                DeviceColumn pair_idx_i64 =
                    CastColumnOnGpu(state, pair_idx_i32, LogicalType::BIGINT);
                DeviceColumn base_lo_i64 = CastColumnOnGpu(state, base_lo, LogicalType::BIGINT);

                // elem_s = base_lo + (pair_idx - span_off)
                TenzzaExprProgramDesc ep;
                std::memset(&ep, 0, sizeof(ep));
                ep.num_instructions = 6u;
                ep.output_reg = 5u;
                ep.output_dtype = TENZZA_DTYPE_I32;
                ep.num_inputs = 3u;
                ep.max_live_regs = 6u;
                InitWindowExprInstr(ep.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u,
                                    TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u,
                                    TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u,
                                    TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[3], TENZZA_EOP_SUBTRACT, 3u, 1u, 2u,
                                    TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[4], TENZZA_EOP_ADD, 4u, 0u, 3u,
                                    TENZZA_DTYPE_I64);
                InitWindowExprInstr(ep.instructions[5], TENZZA_EOP_CAST, 5u, 4u, 0u,
                                    TENZZA_DTYPE_I32);
                std::vector<const DeviceColumn *> eins;
                eins.push_back(&base_lo_i64);
                eins.push_back(&pair_idx_i64);
                eins.push_back(&span_off);
                DeviceColumn elem_s =
                    RunCompiledProgramOnGpu(state, ep, eins, LogicalType::INTEGER);
                elem_s.has_nulls = false;

                DeviceTable pt;
                pt.row_count = tk;
                pt.device_id = state.device_id;
                pt.bindings = pair_bindings;
                pt.columns.push_back(std::move(out_s));
                pt.columns.push_back(std::move(elem_s));
                span_tables.push_back(std::move(pt));
            }

            DeviceTable pairs_tbl;
            if (span_tables.size() == 1u) {
                pairs_tbl = std::move(span_tables[0]);
            } else {
                pairs_tbl = ConcatDeviceTablesOnGpu(state, span_tables, pair_types, pair_bindings);
            }
            DeviceColumn out_s_i32 = std::move(pairs_tbl.columns[0]);
            DeviceColumn elem_s_i32 = std::move(pairs_tbl.columns[1]);
            EnsureFlatOnGpu(out_s_i32, state.device_id);
            EnsureFlatOnGpu(elem_s_i32, state.device_id);

            DeviceColumn elem_orig_i32 = GatherColumn(
                frame.perm_i32, elem_s_i32.data.As<int32_t>(), b_total_pairs, false,
                state.device_id);
            EnsureFlatOnGpu(elem_orig_i32, state.device_id);

            DeviceTable exp_in;
            exp_in.row_count = b_total_pairs;
            exp_in.device_id = state.device_id;
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                const uint64_t key =
                    (static_cast<uint64_t>(input.bindings[c].table_index) << 32u) |
                    static_cast<uint64_t>(input.bindings[c].column_index);
                if (needed_keys.find(key) == needed_keys.end()) {
                    continue;
                }
                DeviceColumn src_c = ShareColumn(input.columns[c]);
                if (!src_c.IsNativeNested() && (src_c.IsStoreRef() || src_c.IsTransientDict())) {
                    EnsureFlatOnGpu(src_c, state.device_id);
                }
                exp_in.columns.push_back(GatherColumn(src_c, elem_orig_i32.data.As<int32_t>(),
                                                      b_total_pairs, false, state.device_id));
                exp_in.bindings.push_back(input.bindings[c]);
            }

            // Append local out_s_i64 as GROUP BY key (synth_tbl, 0), and global elem_s_i32 as order.
            DeviceColumn out_s_i64 = CastColumnOnGpu(state, out_s_i32, LogicalType::BIGINT);
            EnsureFlatOnGpu(out_s_i64, state.device_id);
            exp_in.columns.push_back(std::move(out_s_i64));
            exp_in.bindings.push_back(ColumnBinding(synth_tbl, 0));

            unique_ptr<Expression> ba_copy = ba_proto->Copy();
            unique_ptr<BoundAggregateExpression> ba(
                static_cast<BoundAggregateExpression *>(ba_copy.release()));

            const std::string lname = StringUtil::Lower(ba->function.name);
            const bool needs_window_order =
                synthetic_first_last_value ||
                (!IsOrderInsensitiveAggName(lname) &&
                 (!ba->order_bys || ba->order_bys->orders.empty()));
            if (needs_window_order) {
                exp_in.columns.push_back(std::move(elem_s_i32));
                exp_in.bindings.push_back(ColumnBinding(synth_tbl, 1));
                unique_ptr<BoundOrderModifier> om = make_uniq<BoundOrderModifier>();
                const OrderType dir = (wexpr.type == ExpressionType::WINDOW_LAST_VALUE)
                                          ? OrderType::DESCENDING
                                          : OrderType::ASCENDING;
                om->orders.push_back(BoundOrderByNode(
                    dir, OrderByNullType::NULLS_LAST,
                    make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER,
                                                        ColumnBinding(synth_tbl, 1))));
                ba->order_bys = std::move(om);
            }

            // Support composite row/struct COUNT(DISTINCT (a, b)) OVER (...).
            if (lname == "count" && ba->IsDistinct() && ba->children.size() == 1u &&
                ba->children[0]) {
                DeviceColumn comp_vcol;
                if (TryEvalCompositeDistinctArgOnGpu(state, exp_in, *ba->children[0], comp_vcol)) {
                    const LogicalType comp_ltype = comp_vcol.logical_type;
                    exp_in.columns.push_back(std::move(comp_vcol));
                    exp_in.bindings.push_back(ColumnBinding(synth_tbl, 2));
                    ba->children[0] =
                        make_uniq<BoundColumnRefExpression>(comp_ltype, ColumnBinding(synth_tbl, 2));
                }
            }

            ExtendedAggItemDesc cls;
            if (!TryClassifyExtendedAggregate(*ba, cls, true)) {
                throw NotImplementedException("Unsupported framed window aggregate: " +
                                              cls.fail_reason);
            }
            ExecExtendedAggSpec espec;
            espec.agg_op = cls.agg_op;
            espec.is_extended_op = true;
            espec.is_distinct = cls.is_distinct;
            espec.is_first_any_value = cls.is_first_any_value;
            espec.has_filter = cls.has_filter;
            espec.has_order_arg = cls.has_order_arg;
            espec.is_quantile = cls.is_quantile;
            espec.order_col_is_non_binary_collation = cls.order_col_is_non_binary_collation;
            espec.order_col_idx = cls.ext_spec.order_col_idx;
            espec.quantile_q = cls.quantile_q;
            espec.quantile_desc = cls.quantile_desc;
            espec.ext_spec = cls.ext_spec;
            espec.is_m4_general_agg = cls.is_m4_general_agg;
            espec.string_agg_sep = cls.string_agg_sep;
            espec.string_agg_sep_is_null = cls.string_agg_sep_is_null;
            espec.preserve_null_elements = cls.preserve_null_elements;
            espec.multi_quantiles = cls.multi_quantiles;
            espec.multi_quantile_desc = cls.multi_quantile_desc;

            ExecNode agg_node;
            agg_node.kind = ExecNodeKind::AGGREGATE;
            agg_node.has_extended_aggs = true;
            agg_node.has_grouping_sets = false;
            agg_node.has_agg_filters = (ba->filter != nullptr);
            agg_node.group_index = synth_tbl + 1ULL;
            agg_node.aggregate_index = synth_tbl + 2ULL;
            agg_node.has_estimated_cardinality = true;
            agg_node.estimated_cardinality = b_rows;
            agg_node.groups.push_back(make_uniq<BoundColumnRefExpression>(
                LogicalType::BIGINT, ColumnBinding(synth_tbl, 0)));
            agg_node.output_types.push_back(LogicalType::BIGINT);
            agg_node.output_bindings.push_back(ColumnBinding(agg_node.group_index, 0));
            agg_node.extended_agg_specs.push_back(espec);
            agg_node.expressions.push_back(std::move(ba));
            agg_node.output_types.push_back(wexpr.return_type);
            agg_node.output_bindings.push_back(ColumnBinding(agg_node.aggregate_index, 0));

            DeviceTable agg_out;
            if (!TryExecuteCustomDistinctAggregateNode(state, agg_node, agg_out, &exp_in)) {
                if (NodeHasM4GeneralAggregates(agg_node)) {
                    agg_out = ExecuteM4GeneralAggregateNode(state, agg_node, &exp_in);
                } else if (!TryExecuteExtendedOrGroupingSetsAggregate(state, agg_node, agg_out,
                                                                      &exp_in)) {
                    throw NotImplementedException("GPU framed window grouped execution failed");
                }
            }
            EnsureHostTableUploadedToGpu(state, agg_out);
            if (agg_out.columns.size() < 2u) {
                throw InternalException("Framed window grouped aggregate returned invalid schema");
            }
            batch_aligned = AlignColumnByDenseGroupIdOnGpu(
                state, agg_out.columns[0], agg_out.columns[1], b_rows, wexpr.return_type,
                zero_on_empty);
        }

        if (batches.size() == 1u) {
            single_batch_aligned = std::move(batch_aligned);
        } else {
            DeviceTable bt;
            bt.row_count = b_rows;
            bt.device_id = state.device_id;
            bt.bindings = out_one_bind;
            bt.columns.push_back(std::move(batch_aligned));
            batch_tables.push_back(std::move(bt));
        }
    }

    state.RecordVariant("window.native_gpu", "native_window");

    // 3. Concatenate batches onto sorted [0..N-1], then unpermute via inv_perm_i32!
    DeviceColumn aligned_sorted;
    if (batches.size() == 1u) {
        aligned_sorted = std::move(single_batch_aligned);
    } else {
        DeviceTable merged =
            ConcatDeviceTablesOnGpu(state, batch_tables, out_one_type, out_one_bind);
        aligned_sorted = std::move(merged.columns[0]);
    }
    if (!aligned_sorted.IsNativeNested() &&
        (aligned_sorted.IsStoreRef() || aligned_sorted.IsTransientDict())) {
        EnsureFlatOnGpu(aligned_sorted, state.device_id);
    }
    return GatherColumn(aligned_sorted, frame.inv_perm_i32.data.As<int32_t>(), n, false,
                        state.device_id);
}

} // namespace

bool IsCalendarOrWideRangeWindow(const BoundWindowExpression &wexpr,
                                 std::string &fail_reason_out) {
    fail_reason_out.clear();
    if (!IsRangeOffsetBoundaryWindow(wexpr.start) && !IsRangeOffsetBoundaryWindow(wexpr.end)) {
        return false;
    }
    if (!ValidateWindowKeysAndFrameSpec(wexpr, fail_reason_out)) {
        return false;
    }
    // Check function support: any extended aggregate or FIRST_VALUE / LAST_VALUE.
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE) {
        if (!wexpr.aggregate || wexpr.ignore_nulls) {
            return false;
        }
        unique_ptr<BoundAggregateExpression> ba = BuildWindowBoundAggExpr(wexpr);
        ExtendedAggItemDesc cls;
        if (!TryClassifyExtendedAggregate(*ba, cls, true)) {
            fail_reason_out = cls.fail_reason;
            return false;
        }
    } else if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE ||
               wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        if (wexpr.children.size() != 1u || !wexpr.children[0] ||
            !ResolveColumnType(wexpr.return_type).Supported()) {
            return false;
        }
    } else {
        return false;
    }

    // Only intercept bounded RANGE windows that M4's fixed-delta scalar path cannot handle
    // (e.g., calendar-month/year INTERVAL, wide INT128 > INT64_MAX DECIMAL, or dynamic bounds).
    TenzzaWindowFrameKind m4_fk = TENZZA_WIN_FRAME_UNSUPPORTED;
    TenzzaWindowExtFrameSpec m4_ext;
    std::string m4_fail;
    if (!wexpr.distinct && wexpr.arg_orders.empty() &&
        ClassifyM4GeneralWindowFrame(wexpr, m4_fk, m4_ext, m4_fail)) {
        return false;
    }

    // Verify start_expr / end_expr types are supported.
    if (IsRangeOffsetBoundaryWindow(wexpr.start) &&
        (!wexpr.start_expr || !ResolveColumnType(wexpr.start_expr->return_type).Supported())) {
        fail_reason_out = "unsupported RANGE start_expr type";
        return false;
    }
    if (IsRangeOffsetBoundaryWindow(wexpr.end) &&
        (!wexpr.end_expr || !ResolveColumnType(wexpr.end_expr->return_type).Supported())) {
        fail_reason_out = "unsupported RANGE end_expr type";
        return false;
    }
    return true;
}

bool IsFramedDistinctOrExtendedWindow(const BoundWindowExpression &wexpr,
                                      std::string &fail_reason_out) {
    fail_reason_out.clear();
    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate) {
        return false;
    }
    if (wexpr.ignore_nulls) {
        return false;
    }
    std::string wp_ignored;
    if (IsWholePartitionAggViaGroupedExec(wexpr, wp_ignored)) {
        return false;
    }

    const std::string lname = StringUtil::Lower(wexpr.aggregate->name);
    const bool needs_framed_exec =
        wexpr.distinct || !wexpr.arg_orders.empty() ||
        !IsCoreDirectWindowAggName(lname, wexpr.children.size(), wexpr.return_type);
    if (!needs_framed_exec) {
        return false;
    }
    if (!ValidateWindowKeysAndFrameSpec(wexpr, fail_reason_out)) {
        return false;
    }

    unique_ptr<BoundAggregateExpression> ba = BuildWindowBoundAggExpr(wexpr);
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*ba, cls, true)) {
        fail_reason_out = cls.fail_reason;
        return false;
    }
    fail_reason_out.clear();
    return true;
}

bool ShouldExecuteViaFramedWindowOnGpu(const BoundWindowExpression &wexpr,
                                       std::string &fail_reason_out) {
    std::string f1;
    if (IsFramedDistinctOrExtendedWindow(wexpr, f1)) {
        fail_reason_out.clear();
        return true;
    }
    std::string f2;
    if (IsCalendarOrWideRangeWindow(wexpr, f2)) {
        fail_reason_out.clear();
        return true;
    }
    fail_reason_out = !f1.empty() ? f1 : f2;
    return false;
}

DeviceColumn ExecuteFramedWindowOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundWindowExpression &wexpr) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (input.row_count == 0ULL) {
        state.RecordVariant("window.native_gpu", "native_window");
        return MakeEmptyColForWinType(wexpr.return_type, state.device_id);
    }

    // Fast path 0: Strip redundant DISTINCT / arg_orders on 1-arg MIN / MAX (idempotent!).
    unique_ptr<Expression> stripped_wexpr_owner;
    const BoundWindowExpression *eff_wexpr = &wexpr;
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE && wexpr.aggregate && !wexpr.ignore_nulls &&
        wexpr.children.size() == 1u && (wexpr.distinct || !wexpr.arg_orders.empty())) {
        const std::string lname = StringUtil::Lower(wexpr.aggregate->name);
        if (lname == "min" || lname == "max") {
            stripped_wexpr_owner = wexpr.Copy();
            BoundWindowExpression &wn = stripped_wexpr_owner->Cast<BoundWindowExpression>();
            wn.distinct = false;
            wn.arg_orders.clear();
            TenzzaWindowFrameKind fkind = TENZZA_WIN_FRAME_UNSUPPORTED;
            TenzzaWindowExtFrameSpec ext_spec;
            std::string m4_fail;
            if (ClassifyM4GeneralWindowFrame(wn, fkind, ext_spec, m4_fail)) {
                TenzzaWindowFunc fk = (lname == "min") ? TENZZA_WIN_MIN : TENZZA_WIN_MAX;
                return ExecuteM4GeneralWindowExprOnGpu(state, input, wn, fk, fkind, ext_spec);
            }
            eff_wexpr = &wn;
        }
    }

    // Fast path 1: O(N log N) zero-expansion GPU cumulative DISTINCT for COUNT / SUM / AVG!
    DeviceColumn fast_res;
    if (TryExecuteCumulativeDistinctO_NlogN(state, input, *eff_wexpr, fast_res)) {
        return fast_res;
    }

    // Compute exact sorted partition / peer / frame / EXCLUDE bounds once on GPU.
    SortedWindowFrame frame;
    ComputeSortedWindowFrameBounds(state, input, *eff_wexpr, frame);

    // Fast path 2: O(N) zero-expansion prefix-sum / endpoint evaluator for core calendar RANGE
    // windows (COUNT(*), COUNT(x), F64 SUM(x), F64 AVG(x), FIRST_VALUE, LAST_VALUE).
    if (TryEvalZeroExpansionCoreWindow(state, input, *eff_wexpr, frame, fast_res)) {
        return fast_res;
    }

    // General path 3: Tiled GPU frame-expansion + existing grouped GPU aggregate pipeline.
    return ExecuteViaFrameExpansionOnGpu(state, input, *eff_wexpr, frame);
}

} // namespace tenzza
} // namespace duckdb
