// SPDX-License-Identifier: Apache-2.0
// Native GPU executors for POSITIONAL JOIN, LIMIT PERCENT, ASOF JOIN residual predicate,
// SKEWNESS / KURTOSIS / KURTOSIS_POP / MAD, all 9 REGR_* regression aggregates, top-k
// MIN(x, k) / MAX(x, k) / ARG_MIN(v, o, k) / ARG_MAX(v, o, k), ARG_MIN/MAX with ORDER BY,
// descending multi-point QUANTILE_CONT/QUANTILE_DISC, and MODE(INTERVAL).
// Strict -std=c++11.

#include "executor/ops_agg_stats_regr.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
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

static inline int64_t DoubleBits(double v) {
    int64_t bits = 0LL;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

DeviceTable MakeEmptyRelSchemaTable(const vector<LogicalType> &types,
                                    const vector<ColumnBinding> &bindings, int32_t device_id) {
    DeviceTable empty;
    empty.row_count = 0ULL;
    empty.device_id = device_id;
    empty.bindings = bindings;
    empty.columns.reserve(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        if (types[c].IsNested()) {
            empty.columns.push_back(MakeAllNullColumnOnGpu(types[c], 0ULL, device_id));
            continue;
        }
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) {
            dt = TENZZA_DTYPE_I64;
        }
        empty.columns.push_back(AllocateDeviceColumn(types[c], dt, 0ULL, 0ULL, true, device_id));
    }
    return empty;
}

DeviceColumn MakeArangeI32ColRel(ExecRuntimeState &state, uint64_t n, int64_t start) {
    DeviceColumn out;
    out.logical_type = LogicalType::INTEGER;
    out.dtype = TENZZA_DTYPE_I32;
    out.row_count = n;
    out.byte_count = n * sizeof(int32_t);
    out.has_nulls = false;
    out.device_id = state.device_id;
    if (n > 0ULL) {
        out.data = MakeArangeI32OnGpu(start, n, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }
    return out;
}

static bool AnyTrueRelOnGpu(ExecRuntimeState &state, const DeviceColumn &cond_bool) {
    if (cond_bool.row_count == 0ULL) {
        return false;
    }
    DeviceColumn flat = ShareColumn(cond_bool);
    if (flat.IsStoreRef() || flat.IsTransientDict()) {
        EnsureFlatOnGpu(flat, state.device_id);
    }
    DeviceBuffer d_tmp(flat.row_count * sizeof(uint32_t), state.device_id);
    uint64_t cnt = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(
        papi.select_nonzero(flat.data.As<uint8_t>(),
                            flat.has_nulls ? flat.valid_bits.As<uint64_t>() : nullptr,
                            flat.row_count, d_tmp.As<uint32_t>(), &cnt, state.device_id),
        "AnyTrueRelOnGpu:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    return cnt > 0ULL;
}

// Throws OutOfRangeException if any non-NULL entry in `f64_col` is +/-Inf or NaN (except
// rows where `allow_nan_mask` is true).
static void ThrowIfNonFiniteF64OnGpu(ExecRuntimeState &state, const DeviceColumn &f64_col,
                              const DeviceColumn *allow_nan_mask_or_null, const char *err_msg) {
    if (f64_col.row_count == 0ULL) {
        return;
    }
    // For finite x: (x - x) == 0.0 is TRUE. For +/-Inf or NaN: (x - x) is NaN, == 0.0 is FALSE!
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = allow_nan_mask_or_null ? 2u : 1u;
    uint16_t pc = 0u;
    InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_IS_NOT_NULL, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
    InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_SUBTRACT, 2u, 0u, 0u, TENZZA_DTYPE_F64);
    InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, TENZZA_DTYPE_F64,
                 DoubleBits(0.0));
    InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_EQUAL, 4u, 2u, 3u, TENZZA_DTYPE_BOOL);
    InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_IS_NOT_TRUE, 5u, 4u, 0u, TENZZA_DTYPE_BOOL);
    InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_AND, 6u, 1u, 5u, TENZZA_DTYPE_BOOL);
    uint8_t out_reg = 6u;
    if (allow_nan_mask_or_null != nullptr) {
        InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_COLUMN, 7u, 1u, 0u, TENZZA_DTYPE_BOOL);
        InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_IS_NOT_TRUE, 8u, 7u, 0u, TENZZA_DTYPE_BOOL);
        InitRelExprInstr(prog.instructions[pc++], TENZZA_EOP_AND, 9u, 6u, 8u, TENZZA_DTYPE_BOOL);
        out_reg = 9u;
    }
    prog.num_instructions = pc;
    prog.output_reg = out_reg;
    prog.max_live_regs = static_cast<uint8_t>(out_reg + 1u);
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&f64_col);
    if (allow_nan_mask_or_null != nullptr) {
        ins.push_back(allow_nan_mask_or_null);
    }
    DeviceColumn bad = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);
    if (AnyTrueRelOnGpu(state, bad)) {
        throw OutOfRangeException(err_msg);
    }
}

void CompactColumnsByMaskRel(ExecRuntimeState &state, const DeviceColumn &bool_mask,
                          std::vector<DeviceColumn *> &cols, uint64_t &row_count_inout) {
    if (row_count_inout == 0ULL) {
        return;
    }
    DeviceColumn flat = ShareColumn(bool_mask);
    if (flat.IsStoreRef() || flat.IsTransientDict()) {
        EnsureFlatOnGpu(flat, state.device_id);
    }
    DeviceBuffer d_ids(row_count_inout * sizeof(uint32_t), state.device_id);
    uint64_t next_n = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(
        papi.select_nonzero(flat.data.As<uint8_t>(),
                            flat.has_nulls ? flat.valid_bits.As<uint64_t>() : nullptr,
                            row_count_inout, d_ids.As<uint32_t>(), &next_n, state.device_id),
        "CompactColumnsByMask:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    if (next_n < row_count_inout) {
        for (size_t i = 0u; i < cols.size(); ++i) {
            if (cols[i] != nullptr && cols[i]->row_count == row_count_inout) {
                if (next_n == 0ULL) {
                    *cols[i] = MakeAllNullColumnOnGpu(cols[i]->logical_type, 0ULL, state.device_id);
                } else {
                    *cols[i] = GatherColumn(*cols[i], d_ids.As<int32_t>(), next_n, false,
                                            state.device_id);
                }
            }
        }
        row_count_inout = next_n;
    }
}

void CompactColumnsByNotNullRel(ExecRuntimeState &state, DeviceColumn &check_col,
                             std::vector<DeviceColumn *> &cols, uint64_t &row_count_inout) {
    if (row_count_inout == 0ULL || !check_col.has_nulls) {
        return;
    }
    if (!check_col.IsNativeNested() && (check_col.IsStoreRef() || check_col.IsTransientDict())) {
        EnsureFlatOnGpu(check_col, state.device_id);
    }
    if (!check_col.has_nulls || check_col.valid_bits.Empty()) {
        return;
    }
    DeviceBuffer d_ids(row_count_inout * sizeof(uint32_t), state.device_id);
    uint64_t next_n = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(
        papi.select_nonzero(nullptr, check_col.valid_bits.As<uint64_t>(), row_count_inout,
                            d_ids.As<uint32_t>(), &next_n, state.device_id),
        "CompactColumnsByNotNull:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    if (next_n < row_count_inout) {
        for (size_t i = 0u; i < cols.size(); ++i) {
            if (cols[i] != nullptr && cols[i]->row_count == row_count_inout) {
                if (next_n == 0ULL) {
                    *cols[i] = MakeAllNullColumnOnGpu(cols[i]->logical_type, 0ULL, state.device_id);
                } else {
                    *cols[i] = GatherColumn(*cols[i], d_ids.As<int32_t>(), next_n, false,
                                            state.device_id);
                }
            }
        }
        row_count_inout = next_n;
    }
    check_col.has_nulls = false;
}

// Runs a batch of 1..N scalar extended GPU aggregates grouped by `dense_gid` (or ungrouped)
// and returns aligned columns of length `total_groups`.
std::vector<DeviceColumn> RunBatchedScalarAggsByDenseGidRel(
    ExecRuntimeState &state, const DeviceColumn &dense_gid, uint64_t total_groups,
    bool is_ungrouped, const std::vector<const DeviceColumn *> &val_cols,
    const std::vector<const DeviceColumn *> &ord_cols_or_null,
    const std::vector<TenzzaAggOpKind> &agg_ops, const std::vector<TenzzaAggExtSpec> &ext_specs_in,
    const std::vector<LogicalType> &out_types, const std::vector<TenzzaDType> &out_dtypes,
    const std::vector<bool> &zero_fill_flags) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt()) {
        throw NotImplementedException("tenzza_agg_eval_ext unavailable in libtenzza_engine");
    }
    const size_t A = agg_ops.size();
    const uint64_t cur_rows = dense_gid.row_count;
    std::vector<DeviceColumn> aligned_out;
    aligned_out.reserve(A);
    if (cur_rows == 0ULL) {
        for (size_t a = 0u; a < A; ++a) {
            if (zero_fill_flags[a]) {
                Value zv = (out_types[a].id() == LogicalTypeId::DOUBLE)
                               ? Value::DOUBLE(0.0)
                               : ((out_types[a].id() == LogicalTypeId::UINTEGER)
                                      ? Value::UINTEGER(0u)
                                      : Value::BIGINT(0LL));
                aligned_out.push_back(
                    MakeConstantColumnOnGpu(zv, out_types[a], total_groups, state.device_id));
            } else {
                aligned_out.push_back(
                    MakeAllNullColumnOnGpu(out_types[a], total_groups, state.device_id));
            }
        }
        return aligned_out;
    }

    std::vector<DeviceColumn> owned_mat;
    owned_mat.reserve(1u + A * 2u);
    std::vector<TenzzaColumnView> work_views;
    if (!is_ungrouped) {
        DeviceColumn gmat = ShareColumn(dense_gid);
        if (gmat.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || gmat.IsIndexedStoreRef() ||
            gmat.IsTransientDict()) {
            EnsureFlatOnGpu(gmat, state.device_id);
        }
        owned_mat.push_back(std::move(gmat));
        work_views.push_back(owned_mat.back().MakeView());
    }
    std::vector<TenzzaAggSpec> aspecs(A);
    std::vector<TenzzaAggExtSpec> especs = ext_specs_in;
    for (size_t a = 0u; a < A; ++a) {
        std::memset(&aspecs[a], 0, sizeof(TenzzaAggSpec));
        aspecs[a].agg_op = static_cast<int32_t>(agg_ops[a]);
        if (val_cols[a] != nullptr) {
            DeviceColumn vmat = ShareColumn(*val_cols[a]);
            if (vmat.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || vmat.IsIndexedStoreRef() ||
                vmat.IsTransientDict()) {
                EnsureFlatOnGpu(vmat, state.device_id);
            }
            owned_mat.push_back(std::move(vmat));
            aspecs[a].value_col_idx = static_cast<uint32_t>(work_views.size());
            work_views.push_back(owned_mat.back().MakeView());
        }
        if (a < ord_cols_or_null.size() && ord_cols_or_null[a] != nullptr) {
            DeviceColumn omat = ShareColumn(*ord_cols_or_null[a]);
            if (omat.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || omat.IsIndexedStoreRef() ||
                omat.IsTransientDict()) {
                EnsureFlatOnGpu(omat, state.device_id);
            }
            owned_mat.push_back(std::move(omat));
            especs[a].order_col_idx = static_cast<uint32_t>(work_views.size());
            work_views.push_back(owned_mat.back().MakeView());
        }
    }

    TenzzaTableDesc tdesc;
    std::memset(&tdesc, 0, sizeof(tdesc));
    tdesc.num_cols = static_cast<uint32_t>(work_views.size());
    tdesc.row_count = cur_rows;
    tdesc.cols = work_views.data();

    TenzzaAggKeySpec kspec;
    std::memset(&kspec, 0, sizeof(kspec));
    kspec.col_idx = 0u;

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = is_ungrouped ? 0u : 1u;
    plan.num_aggs = static_cast<uint32_t>(A);
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.ndv_hint = total_groups;
    plan.keys = is_ungrouped ? nullptr : &kspec;
    plan.aggs = aspecs.data();

    uint64_t cap = is_ungrouped ? 1ULL : std::max<uint64_t>(1ULL, total_groups);
    for (int attempt = 0; attempt < 8; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceColumn sub_gid;
        TenzzaColumnView ok_v;
        std::memset(&ok_v, 0, sizeof(ok_v));
        if (!is_ungrouped) {
            sub_gid = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL, true,
                                           state.device_id);
            ok_v = sub_gid.MakeMutableView();
        }
        std::vector<DeviceColumn> sub_vals;
        std::vector<TenzzaColumnView> oa_vs(A);
        sub_vals.reserve(A);
        for (size_t a = 0u; a < A; ++a) {
            sub_vals.push_back(
                AllocateDeviceColumn(out_types[a], out_dtypes[a], cap, 0ULL, true, state.device_id));
            oa_vs[a] = sub_vals.back().MakeMutableView();
        }
        TenzzaAggResultDesc res;
        std::memset(&res, 0, sizeof(res));
        res.capacity_groups = cap;
        res.out_key_cols = is_ungrouped ? nullptr : &ok_v;
        res.out_agg_cols = oa_vs.data();

        const int32_t rc = api.agg_eval_ext(&tdesc, &plan, especs.data(), &res, state.device_id);
        if (rc == TENZZA_ERR_CANCELLED) {
            throw InterruptException();
        }
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && res.out_num_groups > cap) {
            cap = res.out_num_groups;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_OVERFLOW) {
            throw OutOfRangeException("GPU extended aggregate out of range");
        }
        if (rc != TENZZA_AGG_OK) {
            throw NotImplementedException("GPU extended agg batch failed (status=" +
                                          std::to_string(rc) + ")");
        }
        state.RecordKernelLaunch(1ULL);
        if (!is_ungrouped) {
            sub_gid.row_count = res.out_num_groups;
            sub_gid.has_nulls = (ok_v.has_nulls != 0u);
        }
        for (size_t a = 0u; a < A; ++a) {
            sub_vals[a].row_count = res.out_num_groups;
            sub_vals[a].has_nulls = (oa_vs[a].has_nulls != 0u);
            if (is_ungrouped) {
                if (res.out_num_groups == 0ULL) {
                    if (zero_fill_flags[a]) {
                        Value zv = (out_types[a].id() == LogicalTypeId::DOUBLE)
                                       ? Value::DOUBLE(0.0)
                                       : ((out_types[a].id() == LogicalTypeId::UINTEGER)
                                              ? Value::UINTEGER(0u)
                                              : Value::BIGINT(0LL));
                        aligned_out.push_back(
                            MakeConstantColumnOnGpu(zv, out_types[a], 1ULL, state.device_id));
                    } else {
                        aligned_out.push_back(
                            MakeAllNullColumnOnGpu(out_types[a], 1ULL, state.device_id));
                    }
                } else {
                    if (sub_vals[a].logical_type != out_types[a]) {
                        sub_vals[a] = CastColumnOnGpu(state, sub_vals[a], out_types[a]);
                    }
                    aligned_out.push_back(std::move(sub_vals[a]));
                }
            } else {
                aligned_out.push_back(AlignColumnByDenseGroupIdOnGpu(
                    state, sub_gid, sub_vals[a], total_groups, out_types[a], zero_fill_flags[a]));
            }
        }
        return aligned_out;
    }
    throw NotImplementedException("GPU extended agg batch exceeded resize attempts");
}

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

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn x_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    if (x_col.logical_type.id() != LogicalTypeId::DOUBLE) {
        x_col = CastColumnOnGpu(state, x_col, LogicalType::DOUBLE);
    }
    if (x_col.IsStoreRef() || x_col.IsTransientDict()) {
        EnsureFlatOnGpu(x_col, state.device_id);
    }

    DeviceColumn gid_cur = ShareColumn(dense_gid);
    EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur);
    cols.push_back(&x_col);

    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        CompactColumnsByMaskRel(state, fcol, cols, cur_rows);
    }
    CompactColumnsByNotNullRel(state, x_col, cols, cur_rows);
    if (cur_rows == 0ULL) {
        return MakeAllNullColumnOnGpu(ba.return_type, total_groups, state.device_id);
    }

    // Pass 1: COUNT(x) and AVG(x) per group.
    std::vector<const DeviceColumn *> p1_vals;
    p1_vals.push_back(&x_col);
    p1_vals.push_back(&x_col);
    std::vector<const DeviceColumn *> p1_ords(2u, nullptr);
    std::vector<TenzzaAggOpKind> p1_ops;
    p1_ops.push_back(TENZZA_AGG_OP_COUNT);
    p1_ops.push_back(TENZZA_AGG_OP_AVG);
    std::vector<TenzzaAggExtSpec> p1_ext(2u);
    std::memset(p1_ext.data(), 0, sizeof(TenzzaAggExtSpec) * 2u);
    std::vector<LogicalType> p1_types;
    p1_types.push_back(LogicalType::BIGINT);
    p1_types.push_back(LogicalType::DOUBLE);
    std::vector<TenzzaDType> p1_dts;
    p1_dts.push_back(TENZZA_DTYPE_I64);
    p1_dts.push_back(TENZZA_DTYPE_F64);
    std::vector<bool> p1_zero;
    p1_zero.push_back(true);
    p1_zero.push_back(false);
    std::vector<DeviceColumn> p1 = RunBatchedScalarAggsByDenseGidRel(
        state, gid_cur, total_groups, is_ungrouped, p1_vals, p1_ords, p1_ops, p1_ext, p1_types,
        p1_dts, p1_zero);
    DeviceColumn n_i64 = std::move(p1[0]);
    DeviceColumn mean_col = std::move(p1[1]);

    // Broadcast group mean back to every surviving row.
    DeviceColumn row_mean;
    if (is_ungrouped) {
        DeviceColumn zeros =
            MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER, cur_rows,
                                    state.device_id);
        row_mean =
            GatherColumn(mean_col, zeros.data.As<int32_t>(), cur_rows, false, state.device_id);
    } else {
        DeviceColumn gid_i32 = CastColumnOnGpu(state, gid_cur, LogicalType::INTEGER);
        EnsureFlatOnGpu(gid_i32, state.device_id);
        row_mean =
            GatherColumn(mean_col, gid_i32.data.As<int32_t>(), cur_rows, false, state.device_id);
    }

    // Compute d = x - mean, d2 = d*d, d3 = d2*d (for skew) or d4 = d2*d2 (for kurtosis).
    const bool is_skew = (lname == "skewness");
    const bool is_kurt_pop = (lname == "kurtosis_pop");

    TenzzaExprProgramDesc dp;
    std::memset(&dp, 0, sizeof(dp));
    dp.num_instructions = 3u;
    dp.output_reg = 2u;
    dp.output_dtype = TENZZA_DTYPE_F64;
    dp.num_inputs = 2u;
    dp.max_live_regs = 3u;
    InitRelExprInstr(dp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    InitRelExprInstr(dp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64);
    InitRelExprInstr(dp.instructions[2], TENZZA_EOP_SUBTRACT, 2u, 0u, 1u, TENZZA_DTYPE_F64);
    std::vector<const DeviceColumn *> dins;
    dins.push_back(&x_col);
    dins.push_back(&row_mean);
    DeviceColumn d_col = RunCompiledProgramOnGpu(state, dp, dins, LogicalType::DOUBLE);

    TenzzaExprProgramDesc d2p;
    std::memset(&d2p, 0, sizeof(d2p));
    d2p.num_instructions = 2u;
    d2p.output_reg = 1u;
    d2p.output_dtype = TENZZA_DTYPE_F64;
    d2p.num_inputs = 1u;
    d2p.max_live_regs = 2u;
    InitRelExprInstr(d2p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    InitRelExprInstr(d2p.instructions[1], TENZZA_EOP_MULTIPLY, 1u, 0u, 0u, TENZZA_DTYPE_F64);
    DeviceColumn d2_col = RunCompiledProgramOnGpu(
        state, d2p, std::vector<const DeviceColumn *>(1u, &d_col), LogicalType::DOUBLE);

    DeviceColumn hi_pow_col;
    if (is_skew) {
        TenzzaExprProgramDesc d3p;
        std::memset(&d3p, 0, sizeof(d3p));
        d3p.num_instructions = 3u;
        d3p.output_reg = 2u;
        d3p.output_dtype = TENZZA_DTYPE_F64;
        d3p.num_inputs = 2u;
        d3p.max_live_regs = 3u;
        InitRelExprInstr(d3p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(d3p.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(d3p.instructions[2], TENZZA_EOP_MULTIPLY, 2u, 0u, 1u, TENZZA_DTYPE_F64);
        std::vector<const DeviceColumn *> i3;
        i3.push_back(&d2_col);
        i3.push_back(&d_col);
        hi_pow_col = RunCompiledProgramOnGpu(state, d3p, i3, LogicalType::DOUBLE);
    } else {
        hi_pow_col = RunCompiledProgramOnGpu(
            state, d2p, std::vector<const DeviceColumn *>(1u, &d2_col), LogicalType::DOUBLE);
    }

    // Pass 2: m2 = AVG(d2), m3/m4 = AVG(hi_pow).
    std::vector<const DeviceColumn *> p2_vals;
    p2_vals.push_back(&d2_col);
    p2_vals.push_back(&hi_pow_col);
    std::vector<const DeviceColumn *> p2_ords(2u, nullptr);
    std::vector<TenzzaAggOpKind> p2_ops(2u, TENZZA_AGG_OP_AVG);
    std::vector<TenzzaAggExtSpec> p2_ext(2u);
    std::memset(p2_ext.data(), 0, sizeof(TenzzaAggExtSpec) * 2u);
    std::vector<LogicalType> p2_types(2u, LogicalType::DOUBLE);
    std::vector<TenzzaDType> p2_dts(2u, TENZZA_DTYPE_F64);
    std::vector<bool> p2_zero(2u, false);
    std::vector<DeviceColumn> p2 = RunBatchedScalarAggsByDenseGidRel(
        state, gid_cur, total_groups, is_ungrouped, p2_vals, p2_ords, p2_ops, p2_ext, p2_types,
        p2_dts, p2_zero);
    DeviceColumn m2_col = std::move(p2[0]);
    DeviceColumn mh_col = std::move(p2[1]);
    DeviceColumn n_f64 = CastColumnOnGpu(state, n_i64, LogicalType::DOUBLE);

    // Pass 3: Exact DuckDB finalize on GPU!
    if (is_skew) {
        // SKEWNESS: n <= 2 -> NULL; else if m2 <= 0 -> NAN;
        // else sqrt(n*(n-1))/(n-2) * m3 / (m2 * sqrt(m2))
        TenzzaExprProgramDesc fp;
        std::memset(&fp, 0, sizeof(fp));
        fp.num_inputs = 3u;
        fp.output_dtype = TENZZA_DTYPE_F64;
        uint16_t pc = 0u;
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64); // n
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64); // m2
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_F64); // m3
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(2.0));
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_GREATER_THAN, 4u, 0u, 3u,
                     TENZZA_DTYPE_BOOL); // n > 2
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(0.0));
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_GREATER_THAN, 6u, 1u, 5u,
                     TENZZA_DTYPE_BOOL); // m2 > 0
        // sqrt(n*(n-1))/(n-2)
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_CONSTANT, 7u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(1.0));
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_SUBTRACT, 8u, 0u, 7u, TENZZA_DTYPE_F64); // n-1
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_MULTIPLY, 9u, 0u, 8u, TENZZA_DTYPE_F64); // n*(n-1)
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_SQRT, 9u, 9u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_SUBTRACT, 10u, 0u, 3u, TENZZA_DTYPE_F64); // n-2
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_DIVIDE, 10u, 9u, 10u, TENZZA_DTYPE_F64);  // coef
        // div = m2 * sqrt(m2)
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_SQRT, 11u, 1u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_MULTIPLY, 11u, 1u, 11u, TENZZA_DTYPE_F64);
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_MULTIPLY, 12u, 10u, 2u, TENZZA_DTYPE_F64);
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_DIVIDE, 12u, 12u, 11u, TENZZA_DTYPE_F64);
        // When m2 <= 0 -> NAN; when n <= 2 -> NULL.
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_CONSTANT, 13u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(std::numeric_limits<double>::quiet_NaN()));
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 14u, 6u, 12u, TENZZA_DTYPE_F64,
                     0LL, 0u, 13u);
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_CONSTANT, 15u, 0u, 0u, TENZZA_DTYPE_F64,
                     0LL, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
        InitRelExprInstr(fp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 14u, 4u, 14u, TENZZA_DTYPE_F64,
                     0LL, 0u, 15u);
        fp.num_instructions = pc;
        fp.output_reg = 14u;
        fp.max_live_regs = 16u;
        std::vector<const DeviceColumn *> fins;
        fins.push_back(&n_f64);
        fins.push_back(&m2_col);
        fins.push_back(&mh_col);
        DeviceColumn res = RunCompiledProgramOnGpu(state, fp, fins, ba.return_type);

        // Allow NaN when m2 <= 0 (constant group); throw OutOfRangeException if non-finite otherwise.
        TenzzaExprProgramDesc zp;
        std::memset(&zp, 0, sizeof(zp));
        zp.num_instructions = 3u;
        zp.output_reg = 2u;
        zp.output_dtype = TENZZA_DTYPE_BOOL;
        zp.num_inputs = 1u;
        zp.max_live_regs = 3u;
        InitRelExprInstr(zp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(zp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(0.0));
        InitRelExprInstr(zp.instructions[2], TENZZA_EOP_LESS_THAN_OR_EQUAL, 2u, 0u, 1u,
                     TENZZA_DTYPE_BOOL);
        DeviceColumn m2_le_zero = RunCompiledProgramOnGpu(
            state, zp, std::vector<const DeviceColumn *>(1u, &m2_col), LogicalType::BOOLEAN);
        ThrowIfNonFiniteF64OnGpu(state, res, &m2_le_zero, "SKEW is out of range!");
        state.RecordVariant("agg.skewness_gpu", "grouped_agg_ext");
        return res;
    }

    // KURTOSIS_POP (n <= 1 || m2 <= 0 -> NULL; m4/(m2*m2) - 3)
    // KURTOSIS     (n <= 3 || m2 <= 0 -> NULL; (n-1)*((n+1)*m4/(m2*m2) - 3*(n-1))/((n-2)*(n-3)))
    TenzzaExprProgramDesc kp;
    std::memset(&kp, 0, sizeof(kp));
    kp.num_inputs = 3u;
    kp.output_dtype = TENZZA_DTYPE_F64;
    uint16_t pc = 0u;
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64); // n
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64); // m2
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_F64); // m4
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, TENZZA_DTYPE_F64,
                 DoubleBits(is_kurt_pop ? 1.0 : 3.0));
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_GREATER_THAN, 4u, 0u, 3u, TENZZA_DTYPE_BOOL);
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, TENZZA_DTYPE_F64,
                 DoubleBits(0.0));
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_LESS_THAN_OR_EQUAL, 6u, 1u, 5u,
                 TENZZA_DTYPE_BOOL);
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_IS_NOT_TRUE, 6u, 6u, 0u, TENZZA_DTYPE_BOOL);
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_AND, 4u, 4u, 6u, TENZZA_DTYPE_BOOL); // valid_grp
    // ratio = m4 / (m2 * m2)
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_MULTIPLY, 7u, 1u, 1u, TENZZA_DTYPE_F64);
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_DIVIDE, 7u, 2u, 7u, TENZZA_DTYPE_F64);
    uint8_t res_reg = 7u;
    if (is_kurt_pop) {
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_CONSTANT, 8u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(3.0));
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_SUBTRACT, 9u, 7u, 8u, TENZZA_DTYPE_F64);
        res_reg = 9u;
    } else {
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_CONSTANT, 8u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(1.0));
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_ADD, 9u, 0u, 8u, TENZZA_DTYPE_F64); // n+1
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_MULTIPLY, 9u, 9u, 7u, TENZZA_DTYPE_F64);
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_SUBTRACT, 10u, 0u, 8u, TENZZA_DTYPE_F64); // n-1
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_CONSTANT, 11u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(3.0));
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_MULTIPLY, 12u, 11u, 10u, TENZZA_DTYPE_F64);
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_SUBTRACT, 9u, 9u, 12u, TENZZA_DTYPE_F64);
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_MULTIPLY, 9u, 10u, 9u, TENZZA_DTYPE_F64);
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_CONSTANT, 12u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(2.0));
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_SUBTRACT, 13u, 0u, 12u, TENZZA_DTYPE_F64); // n-2
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_SUBTRACT, 14u, 0u, 11u, TENZZA_DTYPE_F64); // n-3
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_MULTIPLY, 13u, 13u, 14u, TENZZA_DTYPE_F64);
        InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_DIVIDE, 9u, 9u, 13u, TENZZA_DTYPE_F64);
        res_reg = 9u;
    }
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_CONSTANT, 15u, 0u, 0u, TENZZA_DTYPE_F64, 0LL,
                 static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
    InitRelExprInstr(kp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 14u, 4u, res_reg, TENZZA_DTYPE_F64,
                 0LL, 0u, 15u);
    kp.num_instructions = pc;
    kp.output_reg = 14u;
    kp.max_live_regs = 16u;
    std::vector<const DeviceColumn *> kins;
    kins.push_back(&n_f64);
    kins.push_back(&m2_col);
    kins.push_back(&mh_col);
    DeviceColumn res = RunCompiledProgramOnGpu(state, kp, kins, ba.return_type);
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
    if (ba.children.size() != 1u || !ba.children[0]) {
        throw InternalException("MAD requires exactly 1 child expression");
    }
    const LogicalType &in_t = ba.children[0]->return_type;
    const LogicalType &ret_t = ba.return_type;
    if (in_t.id() == LogicalTypeId::SQLNULL || input.row_count == 0ULL) {
        return MakeAllNullColumnOnGpu(ret_t, total_groups, state.device_id);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    DeviceColumn x_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    if (x_col.IsStoreRef() || x_col.IsTransientDict()) {
        EnsureFlatOnGpu(x_col, state.device_id);
    }
    DeviceColumn gid_cur = ShareColumn(dense_gid);
    EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur);
    cols.push_back(&x_col);

    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        CompactColumnsByMaskRel(state, fcol, cols, cur_rows);
    }
    CompactColumnsByNotNullRel(state, x_col, cols, cur_rows);
    if (cur_rows == 0ULL) {
        return MakeAllNullColumnOnGpu(ret_t, total_groups, state.device_id);
    }

    const bool is_temporal_mad = (ret_t.id() == LogicalTypeId::INTERVAL);
    if (is_temporal_mad) {
        if (x_col.logical_type.id() == LogicalTypeId::DATE) {
            x_col = CastColumnOnGpu(state, x_col, LogicalType::TIMESTAMP);
        }
        const LogicalType work_ts_t = x_col.logical_type;
        TenzzaAggExtSpec qspec;
        std::memset(&qspec, 0, sizeof(qspec));
        qspec.quantile_q = 0.5;
        qspec.quantile_desc = 0u;
        std::vector<DeviceColumn> m1 = RunBatchedScalarAggsByDenseGidRel(
            state, gid_cur, total_groups, is_ungrouped,
            std::vector<const DeviceColumn *>(1u, &x_col),
            std::vector<const DeviceColumn *>(1u, nullptr),
            std::vector<TenzzaAggOpKind>(1u, TENZZA_AGG_OP_QUANTILE_CONT),
            std::vector<TenzzaAggExtSpec>(1u, qspec),
            std::vector<LogicalType>(1u, work_ts_t),
            std::vector<TenzzaDType>(1u, TENZZA_DTYPE_I64),
            std::vector<bool>(1u, false));
        DeviceColumn row_med;
        if (is_ungrouped) {
            DeviceColumn z = MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER,
                                                     cur_rows, state.device_id);
            row_med = GatherColumn(m1[0], z.data.As<int32_t>(), cur_rows, false, state.device_id);
        } else {
            DeviceColumn gid_i32 = CastColumnOnGpu(state, gid_cur, LogicalType::INTEGER);
            EnsureFlatOnGpu(gid_i32, state.device_id);
            row_med =
                GatherColumn(m1[0], gid_i32.data.As<int32_t>(), cur_rows, false, state.device_id);
        }
        // Check if x and med are both +infinity or both -infinity -> throw OutOfRangeException
        // matching DuckDB 1.3.0 (MAD(TIMESTAMP 'infinity', TIMESTAMP 'infinity') throws, while
        // MAD(TIMESTAMP '-infinity', TIMESTAMP 'infinity') has finite med == 0 and succeeds).
        {
            const int64_t kPosInf = std::numeric_limits<int64_t>::max();
            const int64_t kNegInf = -std::numeric_limits<int64_t>::max();
            TenzzaExprProgramDesc infp;
            std::memset(&infp, 0, sizeof(infp));
            infp.num_instructions = 11u;
            infp.output_reg = 10u;
            infp.output_dtype = TENZZA_DTYPE_BOOL;
            infp.num_inputs = 2u;
            infp.max_live_regs = 11u;
            InitRelExprInstr(infp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
            InitRelExprInstr(infp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
            InitRelExprInstr(infp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u,
                             TENZZA_DTYPE_I64, kPosInf);
            InitRelExprInstr(infp.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u,
                             TENZZA_DTYPE_I64, kNegInf);
            InitRelExprInstr(infp.instructions[4], TENZZA_EOP_EQUAL, 4u, 0u, 2u, TENZZA_DTYPE_BOOL);
            InitRelExprInstr(infp.instructions[5], TENZZA_EOP_EQUAL, 5u, 1u, 2u, TENZZA_DTYPE_BOOL);
            InitRelExprInstr(infp.instructions[6], TENZZA_EOP_AND, 6u, 4u, 5u, TENZZA_DTYPE_BOOL);
            InitRelExprInstr(infp.instructions[7], TENZZA_EOP_EQUAL, 7u, 0u, 3u, TENZZA_DTYPE_BOOL);
            InitRelExprInstr(infp.instructions[8], TENZZA_EOP_EQUAL, 8u, 1u, 3u, TENZZA_DTYPE_BOOL);
            InitRelExprInstr(infp.instructions[9], TENZZA_EOP_AND, 9u, 7u, 8u, TENZZA_DTYPE_BOOL);
            InitRelExprInstr(infp.instructions[10], TENZZA_EOP_OR, 10u, 6u, 9u, TENZZA_DTYPE_BOOL);
            std::vector<const DeviceColumn *> iins;
            iins.push_back(&x_col);
            iins.push_back(&row_med);
            DeviceColumn both_inf = RunCompiledProgramOnGpu(state, infp, iins, LogicalType::BOOLEAN);
            if (AnyTrueRelOnGpu(state, both_inf)) {
                throw OutOfRangeException("Overflow in timestamp subtraction");
            }
        }
        // Checked signed subtraction & ABS matching DuckDB timestamp_t::operator- and TryAbsOperator.
        TenzzaExprProgramDesc absp;
        std::memset(&absp, 0, sizeof(absp));
        absp.num_instructions = 4u;
        absp.output_reg = 3u;
        absp.output_dtype = TENZZA_DTYPE_I64;
        absp.num_inputs = 2u;
        absp.max_live_regs = 4u;
        InitRelExprInstr(absp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitRelExprInstr(absp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
        InitRelExprInstr(absp.instructions[2], TENZZA_EOP_SUBTRACT, 2u, 0u, 1u, TENZZA_DTYPE_I64,
                         0LL, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        InitRelExprInstr(absp.instructions[3], TENZZA_EOP_ABS, 3u, 2u, 0u, TENZZA_DTYPE_I64,
                         0LL, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        std::vector<const DeviceColumn *> ains;
        ains.push_back(&x_col);
        ains.push_back(&row_med);
        DeviceColumn dev_ts = RunCompiledProgramOnGpu(state, absp, ains, LogicalType::TIMESTAMP);

        std::vector<DeviceColumn> m2 = RunBatchedScalarAggsByDenseGidRel(
            state, gid_cur, total_groups, is_ungrouped,
            std::vector<const DeviceColumn *>(1u, &dev_ts),
            std::vector<const DeviceColumn *>(1u, nullptr),
            std::vector<TenzzaAggOpKind>(1u, TENZZA_AGG_OP_QUANTILE_CONT),
            std::vector<TenzzaAggExtSpec>(1u, qspec),
            std::vector<LogicalType>(1u, LogicalType::TIMESTAMP),
            std::vector<TenzzaDType>(1u, TENZZA_DTYPE_I64),
            std::vector<bool>(1u, false));

        // Pack non-negative I64 microseconds into exact PackTenzzaInterval wire format:
        // base = PackTenzzaInterval({0, 0, 0}); result = base + CAST(mad_us AS I128).
        DeviceColumn zero_iv = MakeConstantColumnOnGpu(
            Value::INTERVAL(Interval::FromMicro(0LL)), LogicalType::INTERVAL, total_groups,
            state.device_id);
        TenzzaExprProgramDesc packp;
        std::memset(&packp, 0, sizeof(packp));
        packp.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
        packp.num_instructions = 4u;
        packp.output_reg = 3u;
        packp.output_dtype = TENZZA_DTYPE_I128;
        packp.num_inputs = 2u;
        packp.max_live_regs = 4u;
        InitRelExprInstr(packp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I128);
        InitRelExprInstr(packp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64);
        InitRelExprInstr(packp.instructions[2], TENZZA_EOP_CAST, 2u, 1u, 0u, TENZZA_DTYPE_I128);
        InitRelExprInstr(packp.instructions[3], TENZZA_EOP_ADD, 3u, 0u, 2u, TENZZA_DTYPE_I128);
        std::vector<const DeviceColumn *> pins;
        pins.push_back(&zero_iv);
        pins.push_back(&m2[0]);
        DeviceColumn iv_out = RunCompiledProgramOnGpu(state, packp, pins, LogicalType::INTERVAL);
        iv_out.logical_type = LogicalType::INTERVAL;
        state.RecordVariant("agg.mad_gpu", "grouped_agg_ext");
        return iv_out;
    }

    // Numeric / DECIMAL MAD:
    // For DECIMAL(w, s): mad.cpp computes median in DECIMAL(w, s) (truncated), delta = ABS(x - med)
    // in DECIMAL(w, s), and median(delta) in DECIMAL(w, s)!
    // For FLOAT/DOUBLE/integers: median in DOUBLE (or FLOAT), delta = ABS(x - med), median(delta).
    const bool is_decimal_mad = (ret_t.id() == LogicalTypeId::DECIMAL);
    DeviceColumn work_x = ShareColumn(x_col);
    LogicalType work_t = ret_t;
    TenzzaDType work_dt = TENZZA_DTYPE_F64;
    if (is_decimal_mad) {
        if (work_x.logical_type != ret_t) {
            work_x = CastColumnOnGpu(state, work_x, ret_t);
        }
        if (!TryMapLogicalTypeToBridgeDType(ret_t, work_dt)) {
            throw NotImplementedException("Unsupported DECIMAL MAD type: " + ret_t.ToString());
        }
    } else {
        if (work_x.logical_type != ret_t) {
            work_x = CastColumnOnGpu(state, work_x, ret_t);
        }
        work_dt = (ret_t.id() == LogicalTypeId::FLOAT) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
    }

    const bool narrow_dec = (is_decimal_mad && DecimalType::GetWidth(ret_t) <= 18u);
    const LogicalType q_out_ltype = narrow_dec ? LogicalType::DOUBLE : work_t;
    const TenzzaDType q_out_dt = narrow_dec ? TENZZA_DTYPE_F64 : work_dt;

    auto trunc_f64_to_narrow_dec = [&](const DeviceColumn &f64_c) -> DeviceColumn {
        TenzzaExprProgramDesc tp;
        std::memset(&tp, 0, sizeof(tp));
        tp.num_instructions = 3u;
        tp.output_reg = 2u;
        tp.output_dtype = static_cast<uint8_t>(work_dt);
        tp.num_inputs = 1u;
        tp.max_live_regs = 3u;
        InitRelExprInstr(tp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(tp.instructions[1], TENZZA_EOP_TRUNC, 1u, 0u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(tp.instructions[2], TENZZA_EOP_CAST, 2u, 1u, 0u, static_cast<uint8_t>(work_dt));
        DeviceColumn out = RunCompiledProgramOnGpu(
            state, tp, std::vector<const DeviceColumn *>(1u, &f64_c), ret_t);
        out.logical_type = ret_t;
        return out;
    };

    TenzzaAggExtSpec qspec;
    std::memset(&qspec, 0, sizeof(qspec));
    qspec.quantile_q = 0.5;
    qspec.quantile_desc = 0u;
    std::vector<DeviceColumn> m1 = RunBatchedScalarAggsByDenseGidRel(
        state, gid_cur, total_groups, is_ungrouped,
        std::vector<const DeviceColumn *>(1u, &work_x),
        std::vector<const DeviceColumn *>(1u, nullptr),
        std::vector<TenzzaAggOpKind>(1u, TENZZA_AGG_OP_QUANTILE_CONT),
        std::vector<TenzzaAggExtSpec>(1u, qspec),
        std::vector<LogicalType>(1u, q_out_ltype),
        std::vector<TenzzaDType>(1u, q_out_dt),
        std::vector<bool>(1u, false));
    DeviceColumn med_col = narrow_dec ? trunc_f64_to_narrow_dec(m1[0]) : std::move(m1[0]);

    DeviceColumn row_med;
    if (is_ungrouped) {
        DeviceColumn z = MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER, cur_rows,
                                                 state.device_id);
        row_med = GatherColumn(med_col, z.data.As<int32_t>(), cur_rows, false, state.device_id);
    } else {
        DeviceColumn gid_i32 = CastColumnOnGpu(state, gid_cur, LogicalType::INTEGER);
        EnsureFlatOnGpu(gid_i32, state.device_id);
        row_med =
            GatherColumn(med_col, gid_i32.data.As<int32_t>(), cur_rows, false, state.device_id);
    }

    // dev = ABS(work_x - row_med)
    TenzzaExprProgramDesc dp;
    std::memset(&dp, 0, sizeof(dp));
    if (work_dt == TENZZA_DTYPE_I128) {
        dp.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    dp.num_instructions = 4u;
    dp.output_reg = 3u;
    dp.output_dtype = static_cast<uint8_t>(work_dt);
    dp.num_inputs = 2u;
    dp.max_live_regs = 4u;
    InitRelExprInstr(dp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, static_cast<uint8_t>(work_dt));
    InitRelExprInstr(dp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, static_cast<uint8_t>(work_dt));
    InitRelExprInstr(dp.instructions[2], TENZZA_EOP_SUBTRACT, 2u, 0u, 1u,
                 static_cast<uint8_t>(work_dt));
    InitRelExprInstr(dp.instructions[3], TENZZA_EOP_ABS, 3u, 2u, 0u, static_cast<uint8_t>(work_dt));
    std::vector<const DeviceColumn *> dins;
    dins.push_back(&work_x);
    dins.push_back(&row_med);
    DeviceColumn dev_col = RunCompiledProgramOnGpu(state, dp, dins, work_t);
    dev_col.logical_type = work_t;

    std::vector<DeviceColumn> m2 = RunBatchedScalarAggsByDenseGidRel(
        state, gid_cur, total_groups, is_ungrouped,
        std::vector<const DeviceColumn *>(1u, &dev_col),
        std::vector<const DeviceColumn *>(1u, nullptr),
        std::vector<TenzzaAggOpKind>(1u, TENZZA_AGG_OP_QUANTILE_CONT),
        std::vector<TenzzaAggExtSpec>(1u, qspec),
        std::vector<LogicalType>(1u, q_out_ltype),
        std::vector<TenzzaDType>(1u, q_out_dt),
        std::vector<bool>(1u, false));
    DeviceColumn res = narrow_dec ? trunc_f64_to_narrow_dec(m2[0]) : std::move(m2[0]);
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
    const bool is_count = (lname == "regr_count");
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL ||
        ba.children[1]->return_type.id() == LogicalTypeId::SQLNULL || input.row_count == 0ULL) {
        return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
    }

    CheckNonBinaryCollationOrThrow(*ba.children[0]);
    CheckNonBinaryCollationOrThrow(*ba.children[1]);
    DeviceColumn y_col =
        EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
    DeviceColumn x_col =
        EvaluateExprOnGpu(state, input, *ba.children[1], ExprLoweringSite::AGG_INPUT);
    if (y_col.logical_type.id() != LogicalTypeId::DOUBLE) {
        y_col = CastColumnOnGpu(state, y_col, LogicalType::DOUBLE);
    }
    if (x_col.logical_type.id() != LogicalTypeId::DOUBLE) {
        x_col = CastColumnOnGpu(state, x_col, LogicalType::DOUBLE);
    }
    if (y_col.IsStoreRef() || y_col.IsTransientDict()) {
        EnsureFlatOnGpu(y_col, state.device_id);
    }
    if (x_col.IsStoreRef() || x_col.IsTransientDict()) {
        EnsureFlatOnGpu(x_col, state.device_id);
    }

    DeviceColumn gid_cur = ShareColumn(dense_gid);
    EnsureFlatOnGpu(gid_cur, state.device_id);
    uint64_t cur_rows = input.row_count;
    std::vector<DeviceColumn *> cols;
    cols.push_back(&gid_cur);
    cols.push_back(&y_col);
    cols.push_back(&x_col);

    if (ba.filter != nullptr) {
        CheckNonBinaryCollationOrThrow(*ba.filter);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        CompactColumnsByMaskRel(state, fcol, cols, cur_rows);
    }
    // Exact SQL regression semantics: ignore rows where EITHER y IS NULL OR x IS NULL!
    CompactColumnsByNotNullRel(state, y_col, cols, cur_rows);
    CompactColumnsByNotNullRel(state, x_col, cols, cur_rows);

    if (cur_rows == 0ULL) {
        return MakeEmptyAggDefaultColumnOnGpu(state, ba, total_groups);
    }

    if (is_count) {
        TenzzaAggExtSpec es;
        std::memset(&es, 0, sizeof(es));
        std::vector<DeviceColumn> r = RunBatchedScalarAggsByDenseGidRel(
            state, gid_cur, total_groups, is_ungrouped,
            std::vector<const DeviceColumn *>(1u, nullptr),
            std::vector<const DeviceColumn *>(1u, nullptr),
            std::vector<TenzzaAggOpKind>(1u, TENZZA_AGG_OP_COUNT_STAR),
            std::vector<TenzzaAggExtSpec>(1u, es),
            std::vector<LogicalType>(1u, LogicalType::BIGINT),
            std::vector<TenzzaDType>(1u, TENZZA_DTYPE_I64),
            std::vector<bool>(1u, true));
        DeviceColumn out = (ba.return_type == r[0].logical_type)
                               ? std::move(r[0])
                               : CastColumnOnGpu(state, r[0], ba.return_type);
        state.RecordVariant("agg.regr_gpu", "grouped_agg_ext");
        return out;
    }

    if (lname == "regr_avgx" || lname == "regr_avgy") {
        const DeviceColumn &target = (lname == "regr_avgx") ? x_col : y_col;
        TenzzaAggExtSpec es;
        std::memset(&es, 0, sizeof(es));
        std::vector<DeviceColumn> r = RunBatchedScalarAggsByDenseGidRel(
            state, gid_cur, total_groups, is_ungrouped,
            std::vector<const DeviceColumn *>(1u, &target),
            std::vector<const DeviceColumn *>(1u, nullptr),
            std::vector<TenzzaAggOpKind>(1u, TENZZA_AGG_OP_AVG),
            std::vector<TenzzaAggExtSpec>(1u, es),
            std::vector<LogicalType>(1u, ba.return_type),
            std::vector<TenzzaDType>(1u, TENZZA_DTYPE_F64),
            std::vector<bool>(1u, false));
        state.RecordVariant("agg.regr_gpu", "grouped_agg_ext");
        return std::move(r[0]);
    }

    if (lname == "regr_sxx" || lname == "regr_syy" || lname == "regr_sxy") {
        std::vector<const DeviceColumn *> vals;
        std::vector<const DeviceColumn *> ords;
        std::vector<TenzzaAggOpKind> ops;
        vals.push_back(nullptr);
        ords.push_back(nullptr);
        ops.push_back(TENZZA_AGG_OP_COUNT_STAR);
        if (lname == "regr_sxx") {
            vals.push_back(&x_col);
            ords.push_back(nullptr);
            ops.push_back(TENZZA_AGG_OP_VAR_POP);
        } else if (lname == "regr_syy") {
            vals.push_back(&y_col);
            ords.push_back(nullptr);
            ops.push_back(TENZZA_AGG_OP_VAR_POP);
        } else {
            vals.push_back(&y_col);
            ords.push_back(&x_col);
            ops.push_back(TENZZA_AGG_OP_COVAR_POP);
        }
        std::vector<TenzzaAggExtSpec> exts(2u);
        std::memset(exts.data(), 0, sizeof(TenzzaAggExtSpec) * 2u);
        std::vector<LogicalType> types;
        types.push_back(LogicalType::BIGINT);
        types.push_back(LogicalType::DOUBLE);
        std::vector<TenzzaDType> dts;
        dts.push_back(TENZZA_DTYPE_I64);
        dts.push_back(TENZZA_DTYPE_F64);
        std::vector<bool> zf;
        zf.push_back(true);
        zf.push_back(false);
        std::vector<DeviceColumn> r = RunBatchedScalarAggsByDenseGidRel(
            state, gid_cur, total_groups, is_ungrouped, vals, ords, ops, exts, types, dts, zf);
        DeviceColumn n_f64 = CastColumnOnGpu(state, r[0], LogicalType::DOUBLE);
        TenzzaExprProgramDesc mp;
        std::memset(&mp, 0, sizeof(mp));
        mp.num_instructions = 3u;
        mp.output_reg = 2u;
        mp.output_dtype = TENZZA_DTYPE_F64;
        mp.num_inputs = 2u;
        mp.max_live_regs = 3u;
        InitRelExprInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(mp.instructions[2], TENZZA_EOP_MULTIPLY, 2u, 0u, 1u, TENZZA_DTYPE_F64);
        std::vector<const DeviceColumn *> ins;
        ins.push_back(&n_f64);
        ins.push_back(&r[1]);
        DeviceColumn out = RunCompiledProgramOnGpu(state, mp, ins, ba.return_type);
        state.RecordVariant("agg.regr_gpu", "grouped_agg_ext");
        return out;
    }

    if (lname == "regr_slope" || lname == "regr_intercept") {
        // Compute COVAR_POP(y, x), VAR_POP(x) [+ AVG(x), AVG(y) for intercept].
        const bool need_avgs = (lname == "regr_intercept");
        std::vector<const DeviceColumn *> vals;
        std::vector<const DeviceColumn *> ords;
        std::vector<TenzzaAggOpKind> ops;
        vals.push_back(&y_col);
        ords.push_back(&x_col);
        ops.push_back(TENZZA_AGG_OP_COVAR_POP);
        vals.push_back(&x_col);
        ords.push_back(nullptr);
        ops.push_back(TENZZA_AGG_OP_VAR_POP);
        if (need_avgs) {
            vals.push_back(&x_col);
            ords.push_back(nullptr);
            ops.push_back(TENZZA_AGG_OP_AVG);
            vals.push_back(&y_col);
            ords.push_back(nullptr);
            ops.push_back(TENZZA_AGG_OP_AVG);
        }
        const size_t na = ops.size();
        std::vector<TenzzaAggExtSpec> exts(na);
        std::memset(exts.data(), 0, sizeof(TenzzaAggExtSpec) * na);
        std::vector<LogicalType> types(na, LogicalType::DOUBLE);
        std::vector<TenzzaDType> dts(na, TENZZA_DTYPE_F64);
        std::vector<bool> zf(na, false);
        std::vector<DeviceColumn> r = RunBatchedScalarAggsByDenseGidRel(
            state, gid_cur, total_groups, is_ungrouped, vals, ords, ops, exts, types, dts, zf);

        if (!need_avgs) {
            // REGR_SLOPE: NULL if count==0 (var_pop is NULL); NAN if var_pop == 0; else cov / var_pop.
            TenzzaExprProgramDesc sp;
            std::memset(&sp, 0, sizeof(sp));
            sp.num_inputs = 2u;
            sp.output_dtype = TENZZA_DTYPE_F64;
            uint16_t pc = 0u;
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64); // cov
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64); // vx
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_IS_NOT_NULL, 2u, 1u, 0u,
                         TENZZA_DTYPE_BOOL);
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, TENZZA_DTYPE_F64,
                         DoubleBits(0.0));
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_NOT_EQUAL, 4u, 1u, 3u,
                         TENZZA_DTYPE_BOOL);
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_DIVIDE, 5u, 0u, 1u, TENZZA_DTYPE_F64);
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_CONSTANT, 6u, 0u, 0u, TENZZA_DTYPE_F64,
                         DoubleBits(std::numeric_limits<double>::quiet_NaN()));
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 7u, 4u, 5u, TENZZA_DTYPE_F64,
                         0LL, 0u, 6u);
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_CONSTANT, 8u, 0u, 0u, TENZZA_DTYPE_F64,
                         0LL, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
            InitRelExprInstr(sp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 9u, 2u, 7u, TENZZA_DTYPE_F64,
                         0LL, 0u, 8u);
            sp.num_instructions = pc;
            sp.output_reg = 9u;
            sp.max_live_regs = 10u;
            std::vector<const DeviceColumn *> ins;
            ins.push_back(&r[0]);
            ins.push_back(&r[1]);
            DeviceColumn out = RunCompiledProgramOnGpu(state, sp, ins, ba.return_type);
            state.RecordVariant("agg.regr_gpu", "grouped_agg_ext");
            return out;
        }

        // REGR_INTERCEPT: NULL if count==0 or var_pop(x)==0 or slope is NaN; else avgy - (cov/vx)*avgx.
        TenzzaExprProgramDesc ip;
        std::memset(&ip, 0, sizeof(ip));
        ip.num_inputs = 4u;
        ip.output_dtype = TENZZA_DTYPE_F64;
        uint16_t pc = 0u;
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64); // cov
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64); // vx
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_F64); // avgx
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_COLUMN, 3u, 3u, 0u, TENZZA_DTYPE_F64); // avgy
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_F64,
                     DoubleBits(0.0));
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_NOT_EQUAL, 5u, 1u, 4u, TENZZA_DTYPE_BOOL);
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_DIVIDE, 6u, 0u, 1u, TENZZA_DTYPE_F64); // slope
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_SUBTRACT, 7u, 6u, 6u, TENZZA_DTYPE_F64);
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_EQUAL, 8u, 7u, 4u, TENZZA_DTYPE_BOOL); // finite
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_AND, 9u, 5u, 8u, TENZZA_DTYPE_BOOL);
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_MULTIPLY, 10u, 6u, 2u, TENZZA_DTYPE_F64);
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_SUBTRACT, 11u, 3u, 10u, TENZZA_DTYPE_F64);
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_CONSTANT, 12u, 0u, 0u, TENZZA_DTYPE_F64,
                     0LL, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
        InitRelExprInstr(ip.instructions[pc++], TENZZA_EOP_CASE_WHEN, 13u, 9u, 11u, TENZZA_DTYPE_F64,
                     0LL, 0u, 12u);
        ip.num_instructions = pc;
        ip.output_reg = 13u;
        ip.max_live_regs = 14u;
        std::vector<const DeviceColumn *> ins;
        ins.push_back(&r[0]);
        ins.push_back(&r[1]);
        ins.push_back(&r[2]);
        ins.push_back(&r[3]);
        DeviceColumn out = RunCompiledProgramOnGpu(state, ip, ins, ba.return_type);
        state.RecordVariant("agg.regr_gpu", "grouped_agg_ext");
        return out;
    }

    // REGR_R2(y, x): compute COUNT(*), COVAR_POP(x,x), COVAR_POP(y,y), COVAR_POP(y,x) in one
    // batch without eager VAR_POP/CORR overflow traps, then enforce DuckDB regr_r2.cpp:42-61:
    //   cnt <= 1 -> var_pop = 0.0; reject non-finite VARPOP(X); if VARPOP(X)==0 return NULL;
    //   reject non-finite VARPOP(Y); if VARPOP(Y)==0 return 1.0; else (cov / (sqrt(vx)*sqrt(vy)))^2.
    std::vector<const DeviceColumn *> vals;
    std::vector<const DeviceColumn *> ords;
    std::vector<TenzzaAggOpKind> ops;
    vals.push_back(nullptr);
    ords.push_back(nullptr);
    ops.push_back(TENZZA_AGG_OP_COUNT_STAR);
    vals.push_back(&x_col);
    ords.push_back(&x_col);
    ops.push_back(TENZZA_AGG_OP_COVAR_POP);
    vals.push_back(&y_col);
    ords.push_back(&y_col);
    ops.push_back(TENZZA_AGG_OP_COVAR_POP);
    vals.push_back(&y_col);
    ords.push_back(&x_col);
    ops.push_back(TENZZA_AGG_OP_COVAR_POP);
    std::vector<TenzzaAggExtSpec> exts(4u);
    std::memset(exts.data(), 0, sizeof(TenzzaAggExtSpec) * 4u);
    std::vector<LogicalType> types;
    types.push_back(LogicalType::BIGINT);
    types.push_back(LogicalType::DOUBLE);
    types.push_back(LogicalType::DOUBLE);
    types.push_back(LogicalType::DOUBLE);
    std::vector<TenzzaDType> dts;
    dts.push_back(TENZZA_DTYPE_I64);
    dts.push_back(TENZZA_DTYPE_F64);
    dts.push_back(TENZZA_DTYPE_F64);
    dts.push_back(TENZZA_DTYPE_F64);
    std::vector<bool> zf(4u, false);
    std::vector<DeviceColumn> r = RunBatchedScalarAggsByDenseGidRel(
        state, gid_cur, total_groups, is_ungrouped, vals, ords, ops, exts, types, dts, zf);

    auto build_var_pop_from_cov = [&](const DeviceColumn &cov_col) -> DeviceColumn {
        TenzzaExprProgramDesc vp;
        std::memset(&vp, 0, sizeof(vp));
        vp.num_inputs = 2u;
        vp.output_dtype = TENZZA_DTYPE_F64;
        uint16_t vpc = 0u;
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64); // cnt
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64); // cov
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 1LL);
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_GREATER_THAN, 4u, 0u, 2u,
                         TENZZA_DTYPE_BOOL); // cnt > 1
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_GREATER_THAN, 5u, 0u, 3u,
                         TENZZA_DTYPE_BOOL); // cnt > 0
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_CONSTANT, 6u, 0u, 0u, TENZZA_DTYPE_F64,
                         DoubleBits(0.0));
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_LESS_THAN, 7u, 1u, 6u,
                         TENZZA_DTYPE_BOOL); // cov < 0
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_SUBTRACT, 8u, 1u, 1u, TENZZA_DTYPE_F64);
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_EQUAL, 9u, 8u, 6u,
                         TENZZA_DTYPE_BOOL); // isfinite(cov)
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_AND, 10u, 7u, 9u, TENZZA_DTYPE_BOOL);
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_CASE_WHEN, 11u, 10u, 6u,
                         TENZZA_DTYPE_F64, 0LL, 0u, 1u); // clamp finite negative rounding -> 0.0
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_CONSTANT, 12u, 0u, 0u, TENZZA_DTYPE_F64,
                         0LL, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_CASE_WHEN, 13u, 5u, 6u,
                         TENZZA_DTYPE_F64, 0LL, 0u, 12u); // cnt > 0 ? 0.0 : NULL
        InitRelExprInstr(vp.instructions[vpc++], TENZZA_EOP_CASE_WHEN, 14u, 4u, 11u,
                         TENZZA_DTYPE_F64, 0LL, 0u, 13u); // cnt > 1 ? clamped : (cnt>0 ? 0 : NULL)
        vp.num_instructions = vpc;
        vp.output_reg = 14u;
        vp.max_live_regs = 15u;
        std::vector<const DeviceColumn *> vins;
        vins.push_back(&r[0]);
        vins.push_back(&cov_col);
        return RunCompiledProgramOnGpu(state, vp, vins, LogicalType::DOUBLE);
    };

    DeviceColumn vx = build_var_pop_from_cov(r[1]);
    DeviceColumn vy = build_var_pop_from_cov(r[2]);

    // Match DuckDB regr_r2.cpp:43-54: reject non-finite VARPOP(X) first; then if VARPOP(X) != 0,
    // reject non-finite VARPOP(Y) before checking constant-y -> 1.0!
    ThrowIfNonFiniteF64OnGpu(state, vx, nullptr, "VARPOP(X) is out of range!");
    {
        TenzzaExprProgramDesc zp;
        std::memset(&zp, 0, sizeof(zp));
        zp.num_instructions = 3u;
        zp.output_reg = 2u;
        zp.output_dtype = TENZZA_DTYPE_BOOL;
        zp.num_inputs = 1u;
        zp.max_live_regs = 3u;
        InitRelExprInstr(zp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64);
        InitRelExprInstr(zp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_F64,
                         DoubleBits(0.0));
        InitRelExprInstr(zp.instructions[2], TENZZA_EOP_EQUAL, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
        DeviceColumn vx_zero = RunCompiledProgramOnGpu(
            state, zp, std::vector<const DeviceColumn *>(1u, &vx), LogicalType::BOOLEAN);
        ThrowIfNonFiniteF64OnGpu(state, vy, &vx_zero, "VARPOP(Y) is out of range!");
    }

    TenzzaExprProgramDesc rp;
    std::memset(&rp, 0, sizeof(rp));
    rp.num_inputs = 3u;
    rp.output_dtype = TENZZA_DTYPE_F64;
    uint16_t pc = 0u;
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_F64); // vx
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_F64); // vy
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_F64); // cov
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, TENZZA_DTYPE_F64,
                 DoubleBits(0.0));
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_NOT_EQUAL, 4u, 0u, 3u, TENZZA_DTYPE_BOOL); // vx!=0
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_EQUAL, 5u, 1u, 3u, TENZZA_DTYPE_BOOL);     // vy==0
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CONSTANT, 6u, 0u, 0u, TENZZA_DTYPE_F64,
                 DoubleBits(1.0));
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 7u, 4u, 1u, TENZZA_DTYPE_F64, 0LL,
                 0u, 3u); // safe_vy = vx!=0 ? vy : 0.0 (always finite >= 0)
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_SQRT, 8u, 0u, 0u, TENZZA_DTYPE_F64); // std_x
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_SQRT, 9u, 7u, 0u, TENZZA_DTYPE_F64); // std_y
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_MULTIPLY, 10u, 8u, 9u,
                 TENZZA_DTYPE_F64); // denom = std_x * std_y
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_NOT_EQUAL, 11u, 10u, 3u,
                 TENZZA_DTYPE_BOOL); // denom != 0
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 12u, 11u, 10u, TENZZA_DTYPE_F64,
                 0LL, 0u, 6u); // safe_denom
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_DIVIDE, 13u, 2u, 12u,
                 TENZZA_DTYPE_F64); // cov / safe_denom
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CONSTANT, 14u, 0u, 0u, TENZZA_DTYPE_F64,
                 static_cast<int64_t>(0x7FF8000000000000ULL)); // NaN
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 15u, 11u, 13u, TENZZA_DTYPE_F64,
                 0LL, 0u, 14u); // corr
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_MULTIPLY, 16u, 15u, 15u,
                 TENZZA_DTYPE_F64); // corr^2
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 17u, 5u, 6u, TENZZA_DTYPE_F64,
                 0LL, 0u, 16u); // vy==0 ? 1.0 : corr^2
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CONSTANT, 18u, 0u, 0u, TENZZA_DTYPE_F64, 0LL,
                 static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
    InitRelExprInstr(rp.instructions[pc++], TENZZA_EOP_CASE_WHEN, 19u, 4u, 17u, TENZZA_DTYPE_F64,
                 0LL, 0u, 18u); // vx!=0 ? (...) : NULL
    rp.num_instructions = pc;
    rp.output_reg = 19u;
    rp.max_live_regs = 20u;
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&vx);
    ins.push_back(&vy);
    ins.push_back(&r[3]);
    DeviceColumn out = RunCompiledProgramOnGpu(state, rp, ins, ba.return_type);
    state.RecordVariant("agg.regr_gpu", "grouped_agg_ext");
    return out;
}

} // namespace tenzza
} // namespace duckdb
