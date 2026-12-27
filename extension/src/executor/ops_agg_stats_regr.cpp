// SPDX-License-Identifier: Apache-2.0
// The decimal quantile, temporal MAD and ordered regression changes are licensed under LicenseRef-MITNAR-1.0.
// Native GPU executors for SKEWNESS / KURTOSIS / KURTOSIS_POP / MAD and all 9 REGR_*
// regression aggregates, plus shared grouped-by-dense-GID helper bridges.
// Strict -std=c++11.

#include "executor/ops_agg_stats_regr.hpp"
#include "../../../engine/common/semantics/quantile_rank.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "planner/column_type.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace gpu_micro;

DeviceTable MakeEmptyRelSchemaTable(const vector<LogicalType> &types,
                                    const vector<ColumnBinding> &bindings, int32_t device_id) {
    return MakeEmptySchemaTable(types, bindings, device_id);
}
DeviceColumn MakeArangeI32ColRel(ExecRuntimeState &state, uint64_t n, int64_t start) {
    return MakeArangeI32(state, n, start);
}
void CompactColumnsByMaskRel(ExecRuntimeState &state, const DeviceColumn &bool_mask,
                             std::vector<DeviceColumn *> &cols, uint64_t &row_count_inout) {
    CompactByMask(state, bool_mask, cols, row_count_inout);
}
void CompactColumnsByNotNullRel(ExecRuntimeState &state, DeviceColumn &check_col,
                                std::vector<DeviceColumn *> &cols, uint64_t &row_count_inout) {
    CompactByNotNull(state, check_col, cols, row_count_inout);
}
std::vector<DeviceColumn> RunBatchedScalarAggsByDenseGidRel(
    ExecRuntimeState &state, const DeviceColumn &dense_gid, uint64_t total_groups, bool is_ungrouped,
    const std::vector<const DeviceColumn *> &val_cols,
    const std::vector<const DeviceColumn *> &ord_cols_or_null,
    const std::vector<TenzzaAggOpKind> &agg_ops, const std::vector<TenzzaAggExtSpec> &ext_specs_in,
    const std::vector<LogicalType> &out_types, const std::vector<TenzzaDType> &out_dtypes,
    const std::vector<bool> &zero_fill_flags) {
    return RunBatchedScalarAggsByDenseGid(state, dense_gid, total_groups, is_ungrouped, val_cols,
                                          ord_cols_or_null, agg_ops, ext_specs_in, out_types,
                                          out_dtypes, zero_fill_flags);
}

namespace {

// Throws OutOfRangeException if any non-NULL entry in `f64_col` is +/-Inf or NaN
// (except rows where `allow_nan_mask` is true).
void ThrowIfNonFiniteF64OnGpu(ExecRuntimeState &state, const DeviceColumn &f64_col,
                              const DeviceColumn *allow_nan_mask_or_null, const char *err_msg) {
    if (f64_col.row_count == 0ULL) return;
    GpuProg p;
    const uint8_t x = p.In(f64_col);
    const uint8_t nn = p.Un(TENZZA_EOP_IS_NOT_NULL, x, TENZZA_DTYPE_BOOL);
    const uint8_t diff = p.Bin(TENZZA_EOP_SUBTRACT, x, x, TENZZA_DTYPE_F64);
    const uint8_t z = p.F64(0.0);
    const uint8_t eq0 = p.Bin(TENZZA_EOP_EQUAL, diff, z, TENZZA_DTYPE_BOOL);
    const uint8_t not_fin = p.Un(TENZZA_EOP_IS_NOT_TRUE, eq0, TENZZA_DTYPE_BOOL);
    uint8_t out_r = p.Bin(TENZZA_EOP_AND, nn, not_fin, TENZZA_DTYPE_BOOL);
    if (allow_nan_mask_or_null) {
        const uint8_t am = p.In(*allow_nan_mask_or_null);
        const uint8_t nam = p.Un(TENZZA_EOP_IS_NOT_TRUE, am, TENZZA_DTYPE_BOOL);
        out_r = p.Bin(TENZZA_EOP_AND, out_r, nam, TENZZA_DTYPE_BOOL);
    }
    DeviceColumn bad = p.Run(state, out_r, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    if (AnyTrueOnGpu(state, bad)) throw OutOfRangeException(err_msg);
}

DeviceColumn EvalDoubleInput(ExecRuntimeState &state, const DeviceTable &input, const Expression &expr) {
    CheckNonBinaryCollationOrThrow(expr);
    DeviceColumn c = EvaluateExprOnGpu(state, input, expr, ExprLoweringSite::AGG_INPUT);
    if (c.logical_type.id() != LogicalTypeId::DOUBLE) c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
    EnsureFlatIfRef(c, state.device_id);
    return c;
}

} // namespace

// ============================================================================
// 4a. SKEWNESS / KURTOSIS / KURTOSIS_POP (centered GPU moments, DuckDB-exact)
// ============================================================================

DeviceColumn RunSkewOrKurtosisOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const DeviceColumn &dense_gid, uint64_t total_groups,
                                    bool is_ungrouped, const BoundAggregateExpression &ba,
                                    const std::string &lname) {
    if (ba.children.size() != 1u || !ba.children[0]) {
        throw InternalException(lname + " requires exactly 1 child expression");
    }
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL || input.row_count == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }
    DeviceColumn x_col = EvalDoubleInput(state, input, *ba.children[0]);
    DeviceColumn gid_cur = ShareColumn(dense_gid);
    EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur); cols.push_back(&x_col);
    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), cols, cur_rows);
    CompactByNotNull(state, x_col, cols, cur_rows);
    if (cur_rows == 0ULL) return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);

    // Pass 1: COUNT(x) and AVG(x) per group.
    std::vector<DeviceColumn> p1 =
        BatchedDenseGidAgg()
            .Add(TENZZA_AGG_OP_COUNT, &x_col, LogicalType::BIGINT, TENZZA_DTYPE_I64, true)
            .Add(TENZZA_AGG_OP_AVG, &x_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64)
            .Run(state, gid_cur, total_groups, is_ungrouped);
    DeviceColumn n_i64 = std::move(p1[0]), mean_col = std::move(p1[1]);
    DeviceColumn row_mean = BroadcastGroupCol(state, mean_col, gid_cur, cur_rows, is_ungrouped);

    // Centered powers: d = x - mean, d2 = d*d, hi_pow = d^3 (skew) or d^4 (kurtosis).
    const bool is_skew = (lname == "skewness"), is_kurt_pop = (lname == "kurtosis_pop");
    DeviceColumn d_col = EvalBinaryOp(state, x_col, row_mean, TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_F64, LogicalType::DOUBLE);
    DeviceColumn d2_col = EvalBinaryOp(state, d_col, d_col, TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, LogicalType::DOUBLE);
    DeviceColumn hi_pow = EvalBinaryOp(state, d2_col, is_skew ? d_col : d2_col, TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, LogicalType::DOUBLE);

    // Pass 2: m2 = AVG(d2), m3/m4 = AVG(hi_pow).
    std::vector<DeviceColumn> p2 =
        BatchedDenseGidAgg()
            .Add(TENZZA_AGG_OP_AVG, &d2_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64)
            .Add(TENZZA_AGG_OP_AVG, &hi_pow, LogicalType::DOUBLE, TENZZA_DTYPE_F64)
            .Run(state, gid_cur, total_groups, is_ungrouped);
    DeviceColumn m2_col = std::move(p2[0]), mh_col = std::move(p2[1]);
    DeviceColumn n_f64 = CastColumnOnGpu(state, n_i64, LogicalType::DOUBLE);

    // Pass 3: Exact DuckDB finalize on GPU (<= 16 regs for E3 eligibility).
    if (is_skew) {
        GpuProg fp;
        const uint8_t n = fp.In(n_f64), m2 = fp.In(m2_col), m3 = fp.In(mh_col);
        const uint8_t c2 = fp.F64(2.0), n_gt2 = fp.Bin(TENZZA_EOP_GREATER_THAN, n, c2, TENZZA_DTYPE_BOOL);
        const uint8_t c0 = fp.F64(0.0), m2_gt0 = fp.Bin(TENZZA_EOP_GREATER_THAN, m2, c0, TENZZA_DTYPE_BOOL);
        const uint8_t c1 = fp.F64(1.0), nm1 = fp.Bin(TENZZA_EOP_SUBTRACT, n, c1, TENZZA_DTYPE_F64);
        const uint8_t t = fp.Bin(TENZZA_EOP_MULTIPLY, n, nm1, TENZZA_DTYPE_F64);
        fp.Un(TENZZA_EOP_SQRT, t, TENZZA_DTYPE_F64, 0LL, 0u, t);
        const uint8_t coef = fp.Bin(TENZZA_EOP_SUBTRACT, n, c2, TENZZA_DTYPE_F64);
        fp.Bin(TENZZA_EOP_DIVIDE, t, coef, TENZZA_DTYPE_F64, 0u, 0u, coef);
        const uint8_t div = fp.Un(TENZZA_EOP_SQRT, m2, TENZZA_DTYPE_F64);
        fp.Bin(TENZZA_EOP_MULTIPLY, m2, div, TENZZA_DTYPE_F64, 0u, 0u, div);
        const uint8_t val = fp.Bin(TENZZA_EOP_MULTIPLY, coef, m3, TENZZA_DTYPE_F64);
        fp.Bin(TENZZA_EOP_DIVIDE, val, div, TENZZA_DTYPE_F64, 0u, 0u, val);
        const uint8_t cnan = fp.F64(std::numeric_limits<double>::quiet_NaN());
        const uint8_t out_r = fp.Sel(m2_gt0, val, cnan, TENZZA_DTYPE_F64);
        const uint8_t cnull = fp.ConstNull(TENZZA_DTYPE_F64);
        fp.Sel(n_gt2, out_r, cnull, TENZZA_DTYPE_F64, out_r);
        DeviceColumn res = fp.Run(state, out_r, TENZZA_DTYPE_F64, ba.return_type);
        DeviceColumn m2_le0 = EvalConstOrCastOp(state, m2_col, TENZZA_EOP_LESS_THAN_OR_EQUAL, TENZZA_DTYPE_F64,
                                                DoubleBits(0.0), TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        ThrowIfNonFiniteF64OnGpu(state, res, &m2_le0, "SKEW is out of range!");
        state.RecordVariant("agg.skewness_gpu", "grouped_agg_ext");
        return res;
    }

    GpuProg kp;
    const uint8_t n = kp.In(n_f64), m2 = kp.In(m2_col), m4 = kp.In(mh_col);
    const uint8_t c_min = kp.F64(is_kurt_pop ? 1.0 : 3.0);
    const uint8_t valid = kp.Bin(TENZZA_EOP_GREATER_THAN, n, c_min, TENZZA_DTYPE_BOOL);
    const uint8_t c0 = kp.F64(0.0), m2_le0 = kp.Bin(TENZZA_EOP_LESS_THAN_OR_EQUAL, m2, c0, TENZZA_DTYPE_BOOL);
    kp.Un(TENZZA_EOP_IS_NOT_TRUE, m2_le0, TENZZA_DTYPE_BOOL, 0LL, 0u, m2_le0);
    kp.Bin(TENZZA_EOP_AND, valid, m2_le0, TENZZA_DTYPE_BOOL, 0u, 0u, valid);
    const uint8_t ratio = kp.Bin(TENZZA_EOP_MULTIPLY, m2, m2, TENZZA_DTYPE_F64);
    kp.Bin(TENZZA_EOP_DIVIDE, m4, ratio, TENZZA_DTYPE_F64, 0u, 0u, ratio);
    uint8_t res_reg = ratio;
    if (is_kurt_pop) {
        const uint8_t c3 = kp.F64(3.0);
        res_reg = kp.Bin(TENZZA_EOP_SUBTRACT, ratio, c3, TENZZA_DTYPE_F64);
    } else {
        const uint8_t c1 = kp.F64(1.0), acc = kp.Bin(TENZZA_EOP_ADD, n, c1, TENZZA_DTYPE_F64);
        kp.Bin(TENZZA_EOP_MULTIPLY, acc, ratio, TENZZA_DTYPE_F64, 0u, 0u, acc);
        const uint8_t nm1 = kp.Bin(TENZZA_EOP_SUBTRACT, n, c1, TENZZA_DTYPE_F64);
        const uint8_t c3 = kp.F64(3.0), t3 = kp.Bin(TENZZA_EOP_MULTIPLY, c3, nm1, TENZZA_DTYPE_F64);
        kp.Bin(TENZZA_EOP_SUBTRACT, acc, t3, TENZZA_DTYPE_F64, 0u, 0u, acc);
        kp.Bin(TENZZA_EOP_MULTIPLY, nm1, acc, TENZZA_DTYPE_F64, 0u, 0u, acc);
        kp.F64(2.0, t3);
        const uint8_t nm2 = kp.Bin(TENZZA_EOP_SUBTRACT, n, t3, TENZZA_DTYPE_F64);
        const uint8_t nm3 = kp.Bin(TENZZA_EOP_SUBTRACT, n, c3, TENZZA_DTYPE_F64);
        kp.Bin(TENZZA_EOP_MULTIPLY, nm2, nm3, TENZZA_DTYPE_F64, 0u, 0u, nm2);
        kp.Bin(TENZZA_EOP_DIVIDE, acc, nm2, TENZZA_DTYPE_F64, 0u, 0u, acc);
        res_reg = acc;
    }
    const uint8_t cnull = kp.ConstNull(TENZZA_DTYPE_F64, 15u);
    const uint8_t out_r = kp.Sel(valid, res_reg, cnull, TENZZA_DTYPE_F64, 14u);
    DeviceColumn res = kp.Run(state, out_r, TENZZA_DTYPE_F64, ba.return_type);
    ThrowIfNonFiniteF64OnGpu(state, res, nullptr, "Kurtosis is out of range!");
    state.RecordVariant("agg.kurtosis_gpu", "grouped_agg_ext");
    return res;
}

// ============================================================================
// 4b. MAD(x) = MEDIAN(ABS(x - MEDIAN(x))) (numeric + DECIMAL + DATE/TS/TIME)
// ============================================================================

DeviceColumn RunMadOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                         const DeviceColumn &dense_gid, uint64_t total_groups, bool is_ungrouped,
                         const BoundAggregateExpression &ba) {
    if (ba.children.size() != 1u || !ba.children[0]) throw InternalException("MAD requires exactly 1 child expression");
    const LogicalType &in_t = ba.children[0]->return_type, &ret_t = ba.return_type;
    if (in_t.id() == LogicalTypeId::SQLNULL || input.row_count == 0ULL) {
        return MakeAllNullColumnOnGpu(ret_t, total_groups, state.device_id);
    }
    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn x_col = EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    EnsureFlatIfRef(x_col, state.device_id);
    DeviceColumn gid_cur = ShareColumn(dense_gid); EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols; cols.push_back(&gid_cur); cols.push_back(&x_col);
    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), cols, cur_rows);
    CompactByNotNull(state, x_col, cols, cur_rows);
    if (cur_rows == 0ULL) return MakeAllNullColumnOnGpu(ret_t, total_groups, state.device_id);

    TenzzaAggExtSpec qspec{}; qspec.quantile_q = 0.5; qspec.quantile_desc = 0u;
    auto run_median = [&](const DeviceColumn &v, const LogicalType &lt, TenzzaDType dt) -> DeviceColumn {
        return BatchedDenseGidAgg()
            .Add(TENZZA_AGG_OP_QUANTILE_CONT, &v, lt, dt, false, nullptr, nullptr, &qspec)
            .RunOne(state, gid_cur, total_groups, is_ungrouped);
    };

    if (ret_t.id() == LogicalTypeId::INTERVAL) {
        // MAD measures each selected date's distance to the median.
        // DuckDB's aggregate accessor reports an invalid input when a
        // participating day cannot be represented in microseconds.
        if (x_col.logical_type.id() == LogicalTypeId::DATE) {
            try { x_col = CastColumnOnGpu(state, x_col, LogicalType::TIMESTAMP); }
            catch (const ConversionException &) {
                throw InvalidInputException("DATE value outside the timestamp range in MAD");
            }
        }
        DeviceColumn m1 = run_median(x_col, x_col.logical_type, TENZZA_DTYPE_I64);
        DeviceColumn row_med = BroadcastGroupCol(state, m1, gid_cur, cur_rows, is_ungrouped);
        GpuProg absp;
        const uint8_t a0 = absp.In(x_col), a1 = absp.In(row_med);
        const uint8_t diff = absp.Bin(TENZZA_EOP_SUBTRACT, a0, a1, TENZZA_DTYPE_I64, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        const uint8_t aval = absp.Un(TENZZA_EOP_ABS, diff, TENZZA_DTYPE_I64, 0LL, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        DeviceColumn dev_ts = absp.Run(state, aval, TENZZA_DTYPE_I64, LogicalType::TIMESTAMP);
        dev_ts.dtype = TENZZA_DTYPE_U64; dev_ts.logical_type = LogicalType::UBIGINT;
        DeviceColumn m2 = run_median(dev_ts, LogicalType::UBIGINT, TENZZA_DTYPE_U64);
        m2.dtype = TENZZA_DTYPE_I64; m2.logical_type = LogicalType::TIMESTAMP;
        DeviceColumn zero_iv = MakeConstantColumnOnGpu(Value::INTERVAL(Interval::FromMicro(0LL)), LogicalType::INTERVAL, total_groups, state.device_id);
        GpuProg packp;
        const uint8_t p0 = packp.In(zero_iv), p1 = packp.In(m2);
        // Interval::FromMicro splits whole days from the sub-day remainder.
        // The packed zero interval already contains both ordering biases.
        const uint8_t per_day = packp.I64(Interval::MICROS_PER_DAY);
        const uint8_t days = packp.Bin(TENZZA_EOP_INT_DIV, p1, per_day, TENZZA_DTYPE_I64);
        const uint8_t micros = packp.Bin(TENZZA_EOP_MOD, p1, per_day, TENZZA_DTYPE_I64);
        const uint8_t day_unit = packp.Emit(TENZZA_EOP_CONSTANT, 0xFFu, 0u, 0u, 0u, TENZZA_DTYPE_I128,
                                            0LL, 0u, 0u, 1ULL);
        const uint8_t high = packp.Bin(TENZZA_EOP_MULTIPLY, packp.Cast(days, TENZZA_DTYPE_I128),
                                       day_unit, TENZZA_DTYPE_I128);
        const uint8_t value = packp.Bin(TENZZA_EOP_ADD, high, packp.Cast(micros, TENZZA_DTYPE_I128), TENZZA_DTYPE_I128);
        DeviceColumn iv_out = packp.Run(state, packp.Bin(TENZZA_EOP_ADD, p0, value, TENZZA_DTYPE_I128),
                                        TENZZA_DTYPE_I128, LogicalType::INTERVAL);
        iv_out.logical_type = LogicalType::INTERVAL;
        state.RecordVariant("agg.mad_gpu", "grouped_agg_ext");
        return iv_out;
    }

    const bool is_dec = (ret_t.id() == LogicalTypeId::DECIMAL);
    DeviceColumn work_x = (x_col.logical_type != ret_t) ? CastColumnOnGpu(state, x_col, ret_t) : ShareColumn(x_col);
    TenzzaDType work_dt = (ret_t.id() == LogicalTypeId::FLOAT) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
    if (is_dec && !TryMapLogicalTypeToBridgeDType(ret_t, work_dt)) {
        throw NotImplementedException("Unsupported DECIMAL MAD type: " + ret_t.ToString());
    }
    if (is_dec && DecimalType::GetWidth(ret_t) <= 18u)
        ::tenzza::common::quantile::BindNarrowDecimal(qspec);
    DeviceColumn med_col = run_median(work_x, ret_t, work_dt);
    DeviceColumn row_med = BroadcastGroupCol(state, med_col, gid_cur, cur_rows, is_ungrouped);

    GpuProg dp;
    const uint8_t d0 = dp.In(work_x), d1 = dp.In(row_med), wdt = static_cast<uint8_t>(work_dt);
    const uint8_t d2 = dp.Bin(TENZZA_EOP_SUBTRACT, d0, d1, wdt);
    DeviceColumn dev_col = dp.Run(state, dp.Un(TENZZA_EOP_ABS, d2, wdt), wdt, ret_t);
    dev_col.logical_type = ret_t;

    DeviceColumn res = run_median(dev_col, ret_t, work_dt);
    state.RecordVariant("agg.mad_gpu", "grouped_agg_ext");
    return res;
}

// ============================================================================
// 4c. All 9 Regression Aggregates: REGR_COUNT/AVGX/AVGY/SXX/SYY/SXY/SLOPE/INTERCEPT/R2
// ============================================================================

DeviceColumn RunRegressionAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const DeviceColumn &dense_gid, uint64_t total_groups,
                                   bool is_ungrouped, const BoundAggregateExpression &ba,
                                   const std::string &lname) {
    if (ba.children.size() != 2u || !ba.children[0] || !ba.children[1]) {
        throw InternalException(lname + " requires exactly 2 child expressions (y, x)");
    }
    if (!input.row_count) return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
    const bool null_y = ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL;
    const bool null_x = ba.children[1]->return_type.id() == LogicalTypeId::SQLNULL;
    if (!ba.order_bys && (null_y || null_x)) return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
    DeviceColumn y_col, x_col;
    if (!null_y) y_col = EvalDoubleInput(state, input, *ba.children[0]);
    if (!null_x) x_col = EvalDoubleInput(state, input, *ba.children[1]);
    // REGR_COUNT can omit the permutation. DuckDB still evaluates every
    // retained sort expression before applying FILTER or dropping NULL pairs.
    if (ba.order_bys) {
        for (const auto &order : ba.order_bys->orders) {
            CheckNonBinaryCollationOrThrow(*order.expression);
            (void)EvaluateExprOnGpu(state, input, *order.expression, ExprLoweringSite::AGG_INPUT);
        }
    }
    if (null_y || null_x) return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
    DeviceColumn gid_cur = ShareColumn(dense_gid); EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur); cols.push_back(&y_col); cols.push_back(&x_col);
    ApplyFilterMaskIfPresent(state, input, ba.filter.get(), cols, cur_rows);
    CompactByNotNull(state, y_col, cols, cur_rows);
    CompactByNotNull(state, x_col, cols, cur_rows);
    if (cur_rows == 0ULL) return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);

    if (lname == "regr_count") {
        DeviceColumn r = BatchedDenseGidAgg()
                             .Add(TENZZA_AGG_OP_COUNT_STAR, nullptr, LogicalType::BIGINT, TENZZA_DTYPE_I64, true)
                             .RunOne(state, gid_cur, total_groups, is_ungrouped, "agg.regr_gpu");
        return (ba.return_type == r.logical_type) ? std::move(r) : CastColumnOnGpu(state, r, ba.return_type);
    }
    if (lname == "regr_avgx" || lname == "regr_avgy") {
        const DeviceColumn &t = (lname == "regr_avgx") ? x_col : y_col;
        return BatchedDenseGidAgg()
            .Add(TENZZA_AGG_OP_AVG, &t, ba.return_type, TENZZA_DTYPE_F64)
            .RunOne(state, gid_cur, total_groups, is_ungrouped, "agg.regr_gpu");
    }
    if (lname == "regr_sxx" || lname == "regr_syy" || lname == "regr_sxy") {
        BatchedDenseGidAgg b;
        b.Add(TENZZA_AGG_OP_COUNT_STAR, nullptr, LogicalType::BIGINT, TENZZA_DTYPE_I64, true);
        if (lname == "regr_sxx") b.Add(TENZZA_AGG_OP_VAR_POP, &x_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64);
        else if (lname == "regr_syy") b.Add(TENZZA_AGG_OP_VAR_POP, &y_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64);
        else b.Add(TENZZA_AGG_OP_COVAR_POP, &y_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64, false, &x_col);
        std::vector<DeviceColumn> r = b.Run(state, gid_cur, total_groups, is_ungrouped, "agg.regr_gpu");
        DeviceColumn n_f64 = CastColumnOnGpu(state, r[0], LogicalType::DOUBLE);
        return EvalBinaryOp(state, n_f64, r[1], TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, ba.return_type);
    }
    if (lname == "regr_slope" || lname == "regr_intercept") {
        const bool need_avgs = (lname == "regr_intercept");
        BatchedDenseGidAgg b;
        b.Add(TENZZA_AGG_OP_COVAR_POP, &y_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64, false, &x_col)
         .Add(TENZZA_AGG_OP_VAR_POP, &x_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64);
        if (need_avgs) {
            b.Add(TENZZA_AGG_OP_AVG, &x_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64)
             .Add(TENZZA_AGG_OP_AVG, &y_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64);
        }
        std::vector<DeviceColumn> r = b.Run(state, gid_cur, total_groups, is_ungrouped, "agg.regr_gpu");
        if (!need_avgs) {
            GpuProg sp;
            const uint8_t cov = sp.In(r[0]), vx = sp.In(r[1]);
            const uint8_t nn = sp.Un(TENZZA_EOP_IS_NOT_NULL, vx, TENZZA_DTYPE_BOOL), z = sp.F64(0.0);
            const uint8_t nz = sp.Bin(TENZZA_EOP_NOT_EQUAL, vx, z, TENZZA_DTYPE_BOOL);
            const uint8_t q = sp.Bin(TENZZA_EOP_DIVIDE, cov, vx, TENZZA_DTYPE_F64);
            const uint8_t cnan = sp.F64(std::numeric_limits<double>::quiet_NaN());
            const uint8_t s1 = sp.Sel(nz, q, cnan, TENZZA_DTYPE_F64);
            const uint8_t cnull = sp.ConstNull(TENZZA_DTYPE_F64);
            return sp.Run(state, sp.Sel(nn, s1, cnull, TENZZA_DTYPE_F64), TENZZA_DTYPE_F64, ba.return_type);
        }
        GpuProg ip;
        const uint8_t cov = ip.In(r[0]), vx = ip.In(r[1]), ax = ip.In(r[2]), ay = ip.In(r[3]);
        const uint8_t z = ip.F64(0.0), nz = ip.Bin(TENZZA_EOP_NOT_EQUAL, vx, z, TENZZA_DTYPE_BOOL);
        const uint8_t sl = ip.Bin(TENZZA_EOP_DIVIDE, cov, vx, TENZZA_DTYPE_F64);
        const uint8_t fin = ip.Bin(TENZZA_EOP_EQUAL, ip.Bin(TENZZA_EOP_SUBTRACT, sl, sl, TENZZA_DTYPE_F64), z, TENZZA_DTYPE_BOOL);
        const uint8_t ok = ip.Bin(TENZZA_EOP_AND, nz, fin, TENZZA_DTYPE_BOOL);
        const uint8_t ic = ip.Bin(TENZZA_EOP_SUBTRACT, ay, ip.Bin(TENZZA_EOP_MULTIPLY, sl, ax, TENZZA_DTYPE_F64), TENZZA_DTYPE_F64);
        return ip.Run(state, ip.Sel(ok, ic, ip.ConstNull(TENZZA_DTYPE_F64), TENZZA_DTYPE_F64), TENZZA_DTYPE_F64, ba.return_type);
    }

    // REGR_R2(y, x): match DuckDB regr_r2.cpp:42-61 exact overflow & constant-group rules.
    std::vector<DeviceColumn> r =
        BatchedDenseGidAgg()
            .Add(TENZZA_AGG_OP_COUNT_STAR, nullptr, LogicalType::BIGINT, TENZZA_DTYPE_I64)
            .Add(TENZZA_AGG_OP_COVAR_POP, &x_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64, false, &x_col)
            .Add(TENZZA_AGG_OP_COVAR_POP, &y_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64, false, &y_col)
            .Add(TENZZA_AGG_OP_COVAR_POP, &y_col, LogicalType::DOUBLE, TENZZA_DTYPE_F64, false, &x_col)
            .Run(state, gid_cur, total_groups, is_ungrouped, "agg.regr_gpu");
    auto build_var_pop = [&](const DeviceColumn &cov_col) -> DeviceColumn {
        GpuProg vp;
        const uint8_t cnt = vp.In(r[0]), cov = vp.In(cov_col);
        const uint8_t gt1 = vp.Bin(TENZZA_EOP_GREATER_THAN, cnt, vp.I64(1LL), TENZZA_DTYPE_BOOL);
        const uint8_t gt0 = vp.Bin(TENZZA_EOP_GREATER_THAN, cnt, vp.I64(0LL), TENZZA_DTYPE_BOOL);
        const uint8_t z = vp.F64(0.0), lt0 = vp.Bin(TENZZA_EOP_LESS_THAN, cov, z, TENZZA_DTYPE_BOOL);
        const uint8_t fin = vp.Bin(TENZZA_EOP_EQUAL, vp.Bin(TENZZA_EOP_SUBTRACT, cov, cov, TENZZA_DTYPE_F64), z, TENZZA_DTYPE_BOOL);
        const uint8_t clamped = vp.Sel(vp.Bin(TENZZA_EOP_AND, lt0, fin, TENZZA_DTYPE_BOOL), z, cov, TENZZA_DTYPE_F64);
        const uint8_t base = vp.Sel(gt0, z, vp.ConstNull(TENZZA_DTYPE_F64), TENZZA_DTYPE_F64);
        return vp.Run(state, vp.Sel(gt1, clamped, base, TENZZA_DTYPE_F64), TENZZA_DTYPE_F64, LogicalType::DOUBLE);
    };
    DeviceColumn vx = build_var_pop(r[1]), vy = build_var_pop(r[2]);
    ThrowIfNonFiniteF64OnGpu(state, vx, nullptr, "VARPOP(X) is out of range!");
    DeviceColumn vx_zero = EvalConstOrCastOp(state, vx, TENZZA_EOP_EQUAL, TENZZA_DTYPE_F64, DoubleBits(0.0), TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    ThrowIfNonFiniteF64OnGpu(state, vy, &vx_zero, "VARPOP(Y) is out of range!");

    GpuProg rp;
    const uint8_t rvx = rp.In(vx), rvy = rp.In(vy), rcov = rp.In(r[3]), z = rp.F64(0.0);
    const uint8_t vx_nz = rp.Bin(TENZZA_EOP_NOT_EQUAL, rvx, z, TENZZA_DTYPE_BOOL);
    const uint8_t vy_z = rp.Bin(TENZZA_EOP_EQUAL, rvy, z, TENZZA_DTYPE_BOOL);
    const uint8_t one = rp.F64(1.0), safe_vy = rp.Sel(vx_nz, rvy, z, TENZZA_DTYPE_F64);
    const uint8_t denom = rp.Bin(TENZZA_EOP_MULTIPLY, rp.Un(TENZZA_EOP_SQRT, rvx, TENZZA_DTYPE_F64),
                                 rp.Un(TENZZA_EOP_SQRT, safe_vy, TENZZA_DTYPE_F64), TENZZA_DTYPE_F64);
    const uint8_t d_nz = rp.Bin(TENZZA_EOP_NOT_EQUAL, denom, z, TENZZA_DTYPE_BOOL);
    const uint8_t q = rp.Bin(TENZZA_EOP_DIVIDE, rcov, rp.Sel(d_nz, denom, one, TENZZA_DTYPE_F64), TENZZA_DTYPE_F64);
    const uint8_t corr = rp.Sel(d_nz, q, rp.Const(TENZZA_DTYPE_F64, static_cast<int64_t>(0x7FF8000000000000ULL)), TENZZA_DTYPE_F64);
    const uint8_t r2 = rp.Sel(vy_z, one, rp.Bin(TENZZA_EOP_MULTIPLY, corr, corr, TENZZA_DTYPE_F64), TENZZA_DTYPE_F64);
    return rp.Run(state, rp.Sel(vx_nz, r2, rp.ConstNull(TENZZA_DTYPE_F64), TENZZA_DTYPE_F64), TENZZA_DTYPE_F64, ba.return_type);
}

} // namespace tenzza
} // namespace duckdb
