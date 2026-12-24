// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for:
//   1. Framed / cumulative / sliding window DISTINCT & extended window aggregates
//      (O(N log N) zero-expansion cumulative DISTINCT + general GPU frame-expansion).
//   2. Calendar-month/year RANGE BETWEEN INTERVAL (DATE / TIMESTAMP / TIMESTAMPTZ),
//      wide DECIMAL(19..38, s) bounded RANGE, and dynamic RANGE boundary windows.
// Strict -std=c++11.

#include "executor/ops_window_frame_bounds.hpp"

#include "abi/m6_longtail_loader.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_window_distinct.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

static inline uint32_t EncodeWinSortFlags(OrderType otype, OrderByNullType ntype) {
    uint32_t f = (otype == OrderType::DESCENDING) ? static_cast<uint32_t>(TENZZA_ORDER_DESC)
                                                  : static_cast<uint32_t>(TENZZA_ORDER_ASC);
    f |= (ntype == OrderByNullType::NULLS_FIRST) ? static_cast<uint32_t>(TENZZA_ORDER_NULLS_FIRST)
                                                 : static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);
    return f;
}

bool IsRangeOffsetBoundaryWindow(WindowBoundary b) {
    return b == WindowBoundary::EXPR_PRECEDING_RANGE || b == WindowBoundary::EXPR_FOLLOWING_RANGE;
}

static bool IsGroupsBoundaryLocal(WindowBoundary b) {
    return b == WindowBoundary::CURRENT_ROW_GROUPS ||
           b == WindowBoundary::EXPR_PRECEDING_GROUPS ||
           b == WindowBoundary::EXPR_FOLLOWING_GROUPS;
}

bool IsCoreDirectWindowAggName(const std::string &lname, size_t nargs,
                               const LogicalType &ret_type) {
    if (lname == "count_star" || (lname == "count" && nargs <= 1u)) {
        return true;
    }
    if (lname == "sum" || lname == "sum_no_overflow") {
        return nargs == 1u;
    }
    if (lname == "min" || lname == "max") {
        return nargs == 1u;
    }
    if (lname == "avg" && nargs == 1u) {
        const LogicalTypeId rid = ret_type.id();
        return rid != LogicalTypeId::TIME && rid != LogicalTypeId::TIMESTAMP &&
               rid != LogicalTypeId::TIMESTAMP_TZ && rid != LogicalTypeId::TIME_TZ &&
               rid != LogicalTypeId::INTERVAL;
    }
    return false;
}

static const Expression *UnwrapSimpleCast(const Expression *expr) {
    int depth = 0;
    while (expr != nullptr && expr->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
           depth < 8) {
        const BoundCastExpression &bc = expr->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) {
            break;
        }
        expr = bc.child.get();
        ++depth;
    }
    return expr;
}

static bool TryExtractConstValueLocal(const Expression &expr, Value &out_val) {
    const Expression *cur = UnwrapSimpleCast(&expr);
    if (!cur) {
        return false;
    }
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        out_val = cur->Cast<BoundConstantExpression>().value;
        return true;
    }
    return false;
}

static bool TryMatchRangeOrderArithInterval(const Expression &bound_expr, const Expression *order_expr,
                                     bool &is_add_out, interval_t &iv_out, bool &iv_is_null_out) {
    const Expression *unwrapped = UnwrapSimpleCast(&bound_expr);
    if (!unwrapped || unwrapped->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &bfn = unwrapped->Cast<BoundFunctionExpression>();
    const std::string bfn_name = CanonicalFuncName(bfn);
    if ((bfn_name != "+" && bfn_name != "-") || bfn.children.size() != 2u ||
        !bfn.children[0] || !bfn.children[1]) {
        return false;
    }
    const Expression *lhs_base = UnwrapSimpleCast(bfn.children[0].get());
    const Expression *ord_base = UnwrapSimpleCast(order_expr);
    if (!lhs_base || !ord_base || !lhs_base->Equals(*ord_base)) {
        return false;
    }
    Value v;
    if (!TryExtractConstValueLocal(*bfn.children[1], v)) {
        return false;
    }
    if (v.IsNull()) {
        is_add_out = (bfn_name == "+");
        iv_is_null_out = true;
        iv_out = interval_t();
        return true;
    }
    if (v.type().id() != LogicalTypeId::INTERVAL) {
        return false;
    }
    is_add_out = (bfn_name == "+");
    iv_is_null_out = false;
    iv_out = IntervalValue::Get(v);
    return true;
}

static bool CheckWindowBinaryCollation(const BoundWindowExpression &wexpr, std::string &fail_out) {
    std::string bad_col;
    if (HasNonBinaryVarcharCollationInType(wexpr.return_type, bad_col)) {
        fail_out = "NON_BINARY_COLLATION in window return type: " + bad_col;
        return false;
    }
    for (size_t i = 0u; i < wexpr.partitions.size(); ++i) {
        if (wexpr.partitions[i] && HasNonBinaryVarcharCollationInExpr(*wexpr.partitions[i], bad_col)) {
            fail_out = "NON_BINARY_COLLATION in window PARTITION BY: " + bad_col;
            return false;
        }
    }
    for (size_t i = 0u; i < wexpr.orders.size(); ++i) {
        if (wexpr.orders[i].expression &&
            HasNonBinaryVarcharCollationInExpr(*wexpr.orders[i].expression, bad_col)) {
            fail_out = "NON_BINARY_COLLATION in window ORDER BY: " + bad_col;
            return false;
        }
    }
    for (size_t i = 0u; i < wexpr.children.size(); ++i) {
        if (wexpr.children[i] && HasNonBinaryVarcharCollationInExpr(*wexpr.children[i], bad_col)) {
            fail_out = "NON_BINARY_COLLATION in window argument: " + bad_col;
            return false;
        }
    }
    for (size_t i = 0u; i < wexpr.arg_orders.size(); ++i) {
        if (wexpr.arg_orders[i].expression &&
            HasNonBinaryVarcharCollationInExpr(*wexpr.arg_orders[i].expression, bad_col)) {
            fail_out = "NON_BINARY_COLLATION in window arg ORDER BY: " + bad_col;
            return false;
        }
    }
    if (wexpr.filter_expr && HasNonBinaryVarcharCollationInExpr(*wexpr.filter_expr, bad_col)) {
        fail_out = "NON_BINARY_COLLATION in window FILTER: " + bad_col;
        return false;
    }
    if (wexpr.start_expr && HasNonBinaryVarcharCollationInExpr(*wexpr.start_expr, bad_col)) {
        fail_out = "NON_BINARY_COLLATION in window start_expr: " + bad_col;
        return false;
    }
    if (wexpr.end_expr && HasNonBinaryVarcharCollationInExpr(*wexpr.end_expr, bad_col)) {
        fail_out = "NON_BINARY_COLLATION in window end_expr: " + bad_col;
        return false;
    }
    return true;
}

static bool ValidateRangeOrderKeyForAsof(const BoundWindowExpression &wexpr, std::string &fail_out) {
    if (wexpr.orders.size() != 1u || !wexpr.orders[0].expression) {
        fail_out = "bounded RANGE window requires exactly 1 ORDER BY expression";
        return false;
    }
    const LogicalType &ot = wexpr.orders[0].expression->return_type;
    if (ot.IsNested() || ot.id() == LogicalTypeId::SQLNULL) {
        fail_out = "unsupported ORDER BY type for GPU RANGE window: " + ot.ToString();
        return false;
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(ot, dt)) {
        fail_out = "unsupported ORDER BY physical type for GPU RANGE window: " + ot.ToString();
        return false;
    }
    return true;
}

unique_ptr<BoundAggregateExpression> BuildWindowBoundAggExpr(const BoundWindowExpression &wexpr) {
    vector<unique_ptr<Expression>> agg_children;
    agg_children.reserve(wexpr.children.size());
    for (size_t i = 0u; i < wexpr.children.size(); ++i) {
        agg_children.push_back(wexpr.children[i] ? wexpr.children[i]->Copy() : nullptr);
    }
    unique_ptr<Expression> filter = wexpr.filter_expr ? wexpr.filter_expr->Copy() : nullptr;
    unique_ptr<FunctionData> binfo = wexpr.bind_info ? wexpr.bind_info->Copy() : nullptr;
    const AggregateType atype =
        wexpr.distinct ? AggregateType::DISTINCT : AggregateType::NON_DISTINCT;
    unique_ptr<BoundAggregateExpression> ba = make_uniq<BoundAggregateExpression>(
        *wexpr.aggregate, std::move(agg_children), std::move(filter), std::move(binfo), atype);
    ba->return_type = wexpr.return_type;
    if (!wexpr.arg_orders.empty()) {
        unique_ptr<BoundOrderModifier> om = make_uniq<BoundOrderModifier>();
        om->orders.reserve(wexpr.arg_orders.size());
        for (size_t o = 0u; o < wexpr.arg_orders.size(); ++o) {
            const BoundOrderByNode &ob = wexpr.arg_orders[o];
            om->orders.push_back(
                BoundOrderByNode(ob.type, ob.null_order,
                                 ob.expression ? ob.expression->Copy() : nullptr));
        }
        ba->order_bys = std::move(om);
    }
    return ba;
}

bool ValidateWindowKeysAndFrameSpec(const BoundWindowExpression &wexpr, std::string &fail_out) {
    if (!CheckWindowBinaryCollation(wexpr, fail_out)) {
        return false;
    }
    for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
        if (!wexpr.partitions[p] || !ResolveColumnType(wexpr.partitions[p]->return_type).Supported()) {
            fail_out = "unsupported PARTITION BY expression type in framed window";
            return false;
        }
    }
    for (size_t o = 0u; o < wexpr.orders.size(); ++o) {
        if (!wexpr.orders[o].expression ||
            !ResolveColumnType(wexpr.orders[o].expression->return_type).Supported()) {
            fail_out = "unsupported ORDER BY expression type in framed window";
            return false;
        }
    }
    if (wexpr.filter_expr != nullptr &&
        wexpr.filter_expr->return_type.id() != LogicalTypeId::BOOLEAN) {
        fail_out = "window FILTER clause must evaluate to BOOLEAN";
        return false;
    }
    if (IsGroupsBoundaryLocal(wexpr.start) || IsGroupsBoundaryLocal(wexpr.end)) {
        if (wexpr.orders.empty()) {
            fail_out = "GROUPS window frame requires ORDER BY";
            return false;
        }
    }
    if (IsRangeOffsetBoundaryWindow(wexpr.start) || IsRangeOffsetBoundaryWindow(wexpr.end)) {
        if (!ValidateRangeOrderKeyForAsof(wexpr, fail_out)) {
            return false;
        }
    }
    return true;
}

DeviceColumn MakeArangeI32ColWin(ExecRuntimeState &state, uint64_t n) {
    DeviceColumn out;
    out.logical_type = LogicalType::INTEGER;
    out.dtype = TENZZA_DTYPE_I32;
    out.row_count = n;
    out.byte_count = n * sizeof(int32_t);
    out.has_nulls = false;
    out.device_id = state.device_id;
    if (n > 0ULL) {
        out.data = MakeArangeI32OnGpu(0LL, n, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }
    return out;
}

DeviceColumn MakeEmptyColForWinType(const LogicalType &ltype, int32_t device_id) {
    if (ltype.IsNested()) {
        return MakeAllNullColumnOnGpu(ltype, 0ULL, device_id);
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(ltype, dt)) {
        throw NotImplementedException("Unsupported window output type: " + ltype.ToString());
    }
    return AllocateDeviceColumn(ltype, dt, 0ULL, 0ULL, true, device_id);
}

DeviceColumn RunUnaryI32OpWin(ExecRuntimeState &state, const DeviceColumn &a, uint8_t op,
                           int64_t imm_i64) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_I32;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    InitWindowExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I32, imm_i64);
    InitWindowExprInstr(prog.instructions[2], op, 2u, 0u, 1u, TENZZA_DTYPE_I32);
    DeviceColumn out = RunCompiledProgramOnGpu(
        state, prog, std::vector<const DeviceColumn *>(1u, &a), LogicalType::INTEGER);
    out.has_nulls = false;
    return out;
}

DeviceColumn RunBinaryI32OpWin(ExecRuntimeState &state, const DeviceColumn &a, const DeviceColumn &b,
                            uint8_t op) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_I32;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;
    InitWindowExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[2], op, 2u, 0u, 1u, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&a);
    ins.push_back(&b);
    DeviceColumn out = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::INTEGER);
    out.has_nulls = false;
    return out;
}

static DeviceColumn RunClampI32(ExecRuntimeState &state, const DeviceColumn &val, const DeviceColumn &lo,
                         const DeviceColumn &hi) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 5u;
    prog.output_reg = 4u;
    prog.output_dtype = TENZZA_DTYPE_I32;
    prog.num_inputs = 3u;
    prog.max_live_regs = 5u;
    InitWindowExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[3], TENZZA_EOP_GREATEST, 3u, 0u, 1u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[4], TENZZA_EOP_LEAST, 4u, 3u, 2u, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&val);
    ins.push_back(&lo);
    ins.push_back(&hi);
    DeviceColumn out = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::INTEGER);
    out.has_nulls = false;
    return out;
}

DeviceColumn RunI32SelectWin(ExecRuntimeState &state, const DeviceColumn &cond_bool,
                          const DeviceColumn &when_true, const DeviceColumn &when_false) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TENZZA_DTYPE_I32;
    prog.num_inputs = 3u;
    prog.max_live_regs = 4u;
    InitWindowExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    InitWindowExprInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, TENZZA_DTYPE_I32, 0LL, 0u, 2u);
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&cond_bool);
    ins.push_back(&when_true);
    ins.push_back(&when_false);
    DeviceColumn out = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::INTEGER);
    out.has_nulls = false;
    return out;
}

static bool AnyTrueOnGpu(ExecRuntimeState &state, const DeviceColumn &cond_bool) {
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
        "AnyTrueOnGpu:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    return cnt > 0ULL;
}

// Computes exclusive prefix sum of length (N + 1) on GPU by concatenating a trailing 0.
// Supports I64, U64, F64.
DeviceColumn ComputePaddedExclusivePrefixSumWin(ExecRuntimeState &state, const DeviceColumn &src,
                                             uint64_t *total_u64_out) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t n = src.row_count;
    Value zero_v = Value::BIGINT(0LL);
    if (src.dtype == TENZZA_DTYPE_U64) {
        zero_v = Value::UBIGINT(0ULL);
    } else if (src.dtype == TENZZA_DTYPE_F64) {
        zero_v = Value::DOUBLE(0.0);
    }
    DeviceColumn zero_one = MakeConstantColumnOnGpu(zero_v, src.logical_type, 1ULL, state.device_id);
    std::vector<DeviceTable> pieces(2u);
    vector<LogicalType> types(1u, src.logical_type);
    vector<ColumnBinding> bindings(1u, ColumnBinding(0, 0));
    pieces[0].row_count = n;
    pieces[0].device_id = state.device_id;
    pieces[0].bindings = bindings;
    pieces[0].columns.push_back(ShareColumn(src));
    pieces[1].row_count = 1ULL;
    pieces[1].device_id = state.device_id;
    pieces[1].bindings = bindings;
    pieces[1].columns.push_back(std::move(zero_one));
    DeviceTable padded_tbl = ConcatDeviceTablesOnGpu(state, pieces, types, bindings);
    EnsureFlatOnGpu(padded_tbl.columns[0], state.device_id);

    DeviceColumn psum = AllocateDeviceColumn(src.logical_type, src.dtype, n + 1ULL, 0ULL, false,
                                             state.device_id);
    TenzzaColumnView in_v = padded_tbl.columns[0].MakeView();
    TenzzaColumnView out_v = psum.MakeMutableView();
    CheckPrimStatus(papi.prefix_sum(&in_v, nullptr, /*exclusive=*/1u, &out_v, state.device_id),
                    "ComputePaddedExclusivePrefixSum:prefix_sum");
    state.RecordKernelLaunch(1ULL);
    psum.has_nulls = false;
    if (total_u64_out != nullptr && src.dtype == TENZZA_DTYPE_U64) {
        uint64_t tot = 0ULL;
        const uint64_t *d_last = psum.data.As<uint64_t>() + n;
        CheckPrimStatus(papi.memcpy_d2h(&tot, d_last, sizeof(uint64_t), state.device_id),
                        "ComputePaddedExclusivePrefixSum:d2h_total");
        *total_u64_out = tot;
    }
    return psum;
}

// Parses fixed-offset timezone strings like "+08:00", "-05:30", "+02", "+05:30:15" into microseconds.
static bool TryParseFixedOffsetTimezoneMicros(const std::string &zone, int64_t &offset_us_out) {
    if (zone.size() < 2u || (zone[0] != '+' && zone[0] != '-')) {
        return false;
    }
    const int64_t sign = (zone[0] == '-') ? -1LL : 1LL;
    int64_t hh = 0LL, mm = 0LL, ss = 0LL;
    const char *p = zone.c_str() + 1;
    char *end = nullptr;
    hh = std::strtoll(p, &end, 10);
    if (end == p || hh < 0LL || hh > 23LL) {
        return false;
    }
    if (*end == ':') {
        p = end + 1;
        mm = std::strtoll(p, &end, 10);
        if (end == p || mm < 0LL || mm > 59LL) {
            return false;
        }
        if (*end == ':') {
            p = end + 1;
            ss = std::strtoll(p, &end, 10);
            if (end == p || ss < 0LL || ss > 59LL) {
                return false;
            }
        }
    }
    if (*end != '\0') {
        return false;
    }
    offset_us_out = sign * ((hh * 3600LL + mm * 60LL + ss) * 1000000LL);
    return true;
}

static bool IsUtcZoneName(const std::string &z) {
    const std::string lz = StringUtil::Lower(z);
    return lz == "utc" || lz == "etc/utc" || lz == "gmt" || lz == "etc/gmt" || lz == "uct" ||
           lz == "universal" || lz == "z";
}

static bool TryRunTzdbConvertOnGpu(ExecRuntimeState &state, const DeviceColumn &src_i64,
                                   const std::string &zone, int32_t op_kind,
                                   const LogicalType &out_ltype, DeviceColumn &out_col) {
    const M6LongTailApi &m6 = GetM6LongTailApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!m6.eval_tzdb_zone || !papi.device_free) {
        return false;
    }
    DeviceColumn flat = ShareColumn(src_i64);
    if (flat.IsStoreRef() || flat.IsTransientDict()) {
        EnsureFlatOnGpu(flat, state.device_id);
    }
    TenzzaTzdbEvalSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.op_kind = op_kind;
    spec.h_tz_name = zone.c_str();
    spec.tz_name_len = static_cast<uint32_t>(zone.size());
    const TenzzaColumnView in_v = flat.MakeView();
    DeviceColumn out = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_I64, flat.row_count, 0ULL,
                                            in_v.d_valid_bits != nullptr, state.device_id);
    TenzzaColumnView out_v = out.MakeMutableView();
    const int32_t rc = m6.eval_tzdb_zone(&in_v, &spec, &out_v, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        return false;
    }
    if (rc != 0) {
        if (state.exec_ctx.client.interrupted) {
            throw InterruptException();
        }
        throw ExecutorException("GPU TZDB conversion failed for timezone '" + zone +
                                "' (status=" + std::to_string(rc) + ")");
    }
    state.RecordKernelLaunch(1ULL);
    out.has_nulls = (out_v.has_nulls != 0u);
    out_col = std::move(out);
    return true;
}

static DeviceColumn RunAddMonthsAndMicrosI64(ExecRuntimeState &state, const DeviceColumn &src_i64,
                                      int64_t months, int64_t add_micros,
                                      const LogicalType &out_ltype) {
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_inputs = 1u;
    prog.output_dtype = TENZZA_DTYPE_I64;
    uint16_t pc = 0u;
    InitWindowExprInstr(prog.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
    uint8_t cur = 0u;
    if (months != 0LL) {
        InitWindowExprInstr(prog.instructions[pc++], TENZZA_EOP_ADD_MONTHS_INTERVAL, 1u, cur, 0xFFu,
                  TENZZA_DTYPE_I64, months, ov_fl);
        cur = 1u;
    }
    if (add_micros != 0LL) {
        // Preserve DuckDB +/-infinity sentinels (+/-INT64_MAX) and reject finite collisions
        // with +/-INT64_MAX or INT64_MIN via aux_u8=1 sentinel-preserving checked ADD.
        const uint8_t r_delta = static_cast<uint8_t>(cur + 1u);
        const uint8_t r_sum = static_cast<uint8_t>(cur + 2u);
        InitWindowExprInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, r_delta, 0u, 0u,
                            TENZZA_DTYPE_I64, add_micros);
        const uint16_t add_pc = pc++;
        InitWindowExprInstr(prog.instructions[add_pc], TENZZA_EOP_ADD, r_sum, cur, r_delta,
                            TENZZA_DTYPE_I64, 0LL, ov_fl);
        prog.instructions[add_pc].aux_u8 = 1u;
        cur = r_sum;
    }
    prog.num_instructions = pc;
    prog.output_reg = cur;
    prog.max_live_regs = static_cast<uint8_t>(cur + 1u);
    return RunCompiledProgramOnGpu(state, prog, std::vector<const DeviceColumn *>(1u, &src_i64),
                                   out_ltype);
}

// Evaluates `TIMESTAMPTZ +/- const_interval` with exact DuckDB ICU calendar semantics on GPU.
// Returns false for non-Gregorian calendars or unresolvable custom zones so caller falls back
// cleanly through EvaluateExprOnGpu -> DuckDB ICU without throwing NotImplementedException.
static bool TryEvalTimestamptzAddIntervalOnGpu(ExecRuntimeState &state, const DeviceColumn &tz_col,
                                               bool is_add, const interval_t &iv,
                                               DeviceColumn &out_col) {
    const int64_t sign = is_add ? 1LL : -1LL;
    const int64_t eff_months = sign * static_cast<int64_t>(iv.months);
    const int64_t eff_days = sign * static_cast<int64_t>(iv.days);
    const int64_t eff_micros = sign * iv.micros;
    const int64_t micros_per_day = 86400LL * 1000000LL;
    const int64_t max_safe_days = std::numeric_limits<int64_t>::max() / micros_per_day;
    if (eff_days < -max_safe_days || eff_days > max_safe_days) {
        throw OutOfRangeException("TIMESTAMPTZ interval days overflow int64 microseconds");
    }
    const int64_t day_micros = eff_days * micros_per_day;

    ClientContext &client = state.exec_ctx.client;
    Value cal_val;
    if (client.TryGetCurrentSetting("Calendar", cal_val) && !cal_val.IsNull() &&
        StringUtil::Lower(cal_val.GetValue<string>()) != "gregorian") {
        return false;
    }

    std::string zone = "UTC";
    Value tz_val;
    if (client.TryGetCurrentSetting("TimeZone", tz_val) && !tz_val.IsNull()) {
        zone = tz_val.GetValue<string>();
    }

    if (eff_months == 0LL && eff_days == 0LL) {
        out_col = RunAddMonthsAndMicrosI64(state, tz_col, 0LL, eff_micros, LogicalType::TIMESTAMP_TZ);
        return true;
    }
    if (IsUtcZoneName(zone)) {
        if ((eff_micros > 0LL && day_micros > std::numeric_limits<int64_t>::max() - eff_micros) ||
            (eff_micros < 0LL && day_micros < std::numeric_limits<int64_t>::min() - eff_micros)) {
            throw OutOfRangeException("TIMESTAMPTZ interval microseconds overflow");
        }
        out_col = RunAddMonthsAndMicrosI64(state, tz_col, eff_months, day_micros + eff_micros,
                                           LogicalType::TIMESTAMP_TZ);
        return true;
    }

    int64_t fixed_off_us = 0LL;
    if (TryParseFixedOffsetTimezoneMicros(zone, fixed_off_us)) {
        DeviceColumn local_ts =
            RunAddMonthsAndMicrosI64(state, tz_col, 0LL, fixed_off_us, LogicalType::TIMESTAMP);
        DeviceColumn shifted =
            RunAddMonthsAndMicrosI64(state, local_ts, eff_months, day_micros, LogicalType::TIMESTAMP);
        DeviceColumn back_utc =
            RunAddMonthsAndMicrosI64(state, shifted, 0LL, -fixed_off_us, LogicalType::TIMESTAMP_TZ);
        if (eff_micros != 0LL) {
            out_col = RunAddMonthsAndMicrosI64(state, back_utc, 0LL, eff_micros,
                                               LogicalType::TIMESTAMP_TZ);
            return true;
        }
        out_col = std::move(back_utc);
        return true;
    }

    DeviceColumn local_ts;
    if (!TryRunTzdbConvertOnGpu(state, tz_col, zone, TENZZA_TZ_TO_LOCAL_TS,
                                LogicalType::TIMESTAMP, local_ts)) {
        return false;
    }
    DeviceColumn local_shifted =
        RunAddMonthsAndMicrosI64(state, local_ts, eff_months, day_micros, LogicalType::TIMESTAMP);
    DeviceColumn back_utc;
    if (!TryRunTzdbConvertOnGpu(state, local_shifted, zone, TENZZA_TZ_FROM_LOCAL_TS,
                                LogicalType::TIMESTAMP_TZ, back_utc)) {
        return false;
    }
    if (eff_micros != 0LL) {
        out_col = RunAddMonthsAndMicrosI64(state, back_utc, 0LL, eff_micros,
                                           LogicalType::TIMESTAMP_TZ);
        return true;
    }
    out_col = std::move(back_utc);
    return true;
}

static DeviceColumn EvalRangeTargetColumnOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const Expression &bound_expr,
                                        const Expression &order_expr,
                                        const DeviceColumn &orig_order_col) {
    const LogicalType &target_type = order_expr.return_type;
    if (target_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        bool is_add = true;
        interval_t iv;
        bool iv_null = false;
        if (TryMatchRangeOrderArithInterval(bound_expr, &order_expr, is_add, iv, iv_null)) {
            if (iv_null) {
                return MakeAllNullColumnOnGpu(target_type, input.row_count, state.device_id);
            }
            DeviceColumn tz_res;
            if (TryEvalTimestamptzAddIntervalOnGpu(state, orig_order_col, is_add, iv, tz_res)) {
                return tz_res;
            }
        }
    }
    DeviceColumn col = EvaluateExprOnGpu(state, input, bound_expr, ExprLoweringSite::PROJECTION);
    if (col.logical_type != target_type) {
        // Keep DATE +/- INTERVAL -> TIMESTAMP precision instead of truncating back to DATE;
        // the caller widens s_ord0 to TIMESTAMP via checked DATE -> TIMESTAMP cast.
        if (!(target_type.id() == LogicalTypeId::DATE &&
              col.logical_type.id() == LogicalTypeId::TIMESTAMP)) {
            col = CastColumnOnGpu(state, col, target_type);
        }
    }
    if (col.IsStoreRef() || col.IsTransientDict()) {
        EnsureFlatOnGpu(col, state.device_id);
    }
    return col;
}

// Validates that RANGE PRECEDING/FOLLOWING target does not violate monotonicity (negative offset).
static void CheckRangeTargetDirectionOnGpu(ExecRuntimeState &state, const DeviceColumn &s_ord,
                                    const DeviceColumn &s_target, bool is_preceding,
                                    bool order_desc) {
    // DuckDB window_boundaries_state.cpp:192-205:
    //   ASC: PRECEDING requires target <= cur (invalid if cur < target -> target > cur)
    //        FOLLOWING requires target >= cur (invalid if target < cur)
    //   DESC: PRECEDING requires target >= cur (invalid if target < cur)
    //         FOLLOWING requires target <= cur (invalid if target > cur)
    const bool invalid_if_target_gt_cur = (is_preceding != order_desc);
    const uint8_t cmp_op = invalid_if_target_gt_cur
                               ? static_cast<uint8_t>(TENZZA_EOP_GREATER_THAN)
                               : static_cast<uint8_t>(TENZZA_EOP_LESS_THAN);
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;
    if (s_ord.dtype == TENZZA_DTYPE_I128) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    InitWindowExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u,
              static_cast<uint8_t>(s_target.dtype));
    InitWindowExprInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u,
              static_cast<uint8_t>(s_ord.dtype));
    InitWindowExprInstr(prog.instructions[2], cmp_op, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&s_target);
    ins.push_back(&s_ord);
    DeviceColumn bad = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);
    if (AnyTrueOnGpu(state, bad)) {
        throw OutOfRangeException(is_preceding ? "Invalid RANGE PRECEDING value"
                                               : "Invalid RANGE FOLLOWING value");
    }
}

// Runs `tenzza_join_asof_eval` (LEFT join, equi = s_pid, asof = s_ord vs s_target)
// to resolve multi-partition sorted lower_bound / upper_bound in O(N log N) on GPU.
static DeviceColumn ResolveRangeBoundViaAsofOnGpu(ExecRuntimeState &state, const DeviceColumn &s_pid,
                                           const DeviceColumn &s_ord,
                                           const DeviceColumn &s_target,
                                           const DeviceColumn &peer_lo,
                                           const DeviceColumn &peer_hi,
                                           const DeviceColumn &nn_lo,
                                           const DeviceColumn &nn_hi,
                                           bool is_start, bool order_desc) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinAsof()) {
        throw NotImplementedException("tenzza_join_asof_eval unavailable for GPU RANGE window");
    }
    const uint64_t n = s_pid.row_count;
    // Build = (s_pid, s_ord), Probe = (s_pid, s_target)
    // is_start=true (lower_bound in sort order):
    //   ASC:  smallest build >= target => probe <= build (TENZZA_JOIN_CMP_LE), else nn_hi
    //   DESC: largest  build <= target => probe >= build (TENZZA_JOIN_CMP_GE), else nn_hi
    // is_start=false (upper_bound in sort order):
    //   ASC:  largest  build <= target => probe >= build (TENZZA_JOIN_CMP_GE), else nn_lo
    //   DESC: smallest build >= target => probe <= build (TENZZA_JOIN_CMP_LE), else nn_lo
    const bool use_le = (is_start != order_desc);
    const uint8_t asof_cmp = use_le ? static_cast<uint8_t>(TENZZA_JOIN_CMP_LE)
                                    : static_cast<uint8_t>(TENZZA_JOIN_CMP_GE);

    TenzzaColumnView build_views[2];
    build_views[0] = s_pid.MakeView();
    build_views[1] = s_ord.MakeView();
    TenzzaColumnView probe_views[2];
    probe_views[0] = s_pid.MakeView();
    probe_views[1] = s_target.MakeView();

    TenzzaTableDesc bdesc;
    std::memset(&bdesc, 0, sizeof(bdesc));
    bdesc.num_cols = 2u;
    bdesc.row_count = n;
    bdesc.cols = build_views;

    TenzzaTableDesc pdesc;
    std::memset(&pdesc, 0, sizeof(pdesc));
    pdesc.num_cols = 2u;
    pdesc.row_count = n;
    pdesc.cols = probe_views;

    TenzzaJoinKeySpec equi;
    std::memset(&equi, 0, sizeof(equi));
    equi.build_col_idx = 0u;
    equi.probe_col_idx = 0u;
    equi.is_not_distinct_from = 0u;
    equi.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);

    TenzzaAsofJoinPlanDesc aplan;
    std::memset(&aplan, 0, sizeof(aplan));
    aplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_LEFT);
    aplan.num_equi_keys = 1u;
    aplan.equi_keys_or_null = &equi;
    aplan.build_asof_col_idx = 1u;
    aplan.probe_asof_col_idx = 1u;
    aplan.asof_cmp_op = asof_cmp;

    DeviceColumn matched_b = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL,
                                                  false, state.device_id);
    DeviceBuffer d_probe_ids(n * sizeof(int32_t), state.device_id);
    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));
    jres.capacity_pairs = n;
    jres.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
    jres.d_build_row_ids_out = matched_b.data.As<int32_t>();

    const int32_t rc = api.join_asof_eval(&bdesc, &pdesc, &aplan, &jres, state.device_id);
    ThrowOnJoinStatus(rc);
    if (jres.out_match_count != n) {
        throw InternalException("GPU ASOF range bound returned unexpected row count");
    }
    state.RecordKernelLaunch(1ULL);
    matched_b.has_nulls = false;

    const DeviceColumn &peer_edge = is_start ? peer_lo : peer_hi;
    const DeviceColumn &miss_edge = is_start ? nn_hi : nn_lo;
    // Gather peer_edge[matched_b] with allow_null_sentinel=true so -1 becomes NULL.
    DeviceColumn hit_pos = GatherColumn(peer_edge, matched_b.data.As<int32_t>(), n,
                                        /*allow_null_sentinel=*/true, state.device_id);
    // COALESCE(hit_pos, miss_edge) -> raw_pos.
    TenzzaExprProgramDesc cprog;
    std::memset(&cprog, 0, sizeof(cprog));
    cprog.num_instructions = 3u;
    cprog.output_reg = 2u;
    cprog.output_dtype = TENZZA_DTYPE_I32;
    cprog.num_inputs = 2u;
    cprog.max_live_regs = 3u;
    InitWindowExprInstr(cprog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(cprog.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
    InitWindowExprInstr(cprog.instructions[2], TENZZA_EOP_COALESCE, 2u, 0u, 1u, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> cins;
    cins.push_back(&hit_pos);
    cins.push_back(&miss_edge);
    DeviceColumn raw_pos = RunCompiledProgramOnGpu(state, cprog, cins, LogicalType::INTEGER);
    raw_pos.has_nulls = false;

    if (!s_target.has_nulls) {
        return raw_pos;
    }
    // For NULL target (current row has NULL order key), DuckDB uses peer_lo / peer_hi.
    TenzzaExprProgramDesc nprog;
    std::memset(&nprog, 0, sizeof(nprog));
    nprog.num_instructions = 2u;
    nprog.output_reg = 1u;
    nprog.output_dtype = TENZZA_DTYPE_BOOL;
    nprog.num_inputs = 1u;
    nprog.max_live_regs = 2u;
    if (s_target.dtype == TENZZA_DTYPE_I128) {
        nprog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    InitWindowExprInstr(nprog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u,
              static_cast<uint8_t>(s_target.dtype));
    InitWindowExprInstr(nprog.instructions[1], TENZZA_EOP_IS_NULL, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
    DeviceColumn target_is_null = RunCompiledProgramOnGpu(
        state, nprog, std::vector<const DeviceColumn *>(1u, &s_target), LogicalType::BOOLEAN);
    return RunI32SelectWin(state, target_is_null, peer_edge, raw_pos);
}

void ComputeSortedWindowFrameBounds(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundWindowExpression &wexpr,
                                    SortedWindowFrame &out_frame) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t n = input.row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw OutOfRangeException("Framed GPU window exceeds 32-bit row-ID limit");
    }
    out_frame.n = n;

    // 1. Evaluate partition keys -> 0-based dense_pid (BIGINT).
    std::vector<DeviceColumn> part_cols;
    part_cols.reserve(wexpr.partitions.size());
    for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
        CheckNonBinaryCollationOrThrow(*wexpr.partitions[p]);
        part_cols.push_back(EvaluateExprOnGpu(state, input, *wexpr.partitions[p],
                                              ExprLoweringSite::GROUP_BY_KEY));
    }
    DeviceColumn dense_pid;
    std::vector<DeviceColumn> unused_u;
    uint64_t num_parts = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, part_cols, n, dense_pid, unused_u, num_parts)) {
        throw NotImplementedException("Failed to assign GPU partition IDs for framed window");
    }
    EnsureFlatOnGpu(dense_pid, state.device_id);

    // 2. Evaluate order keys.
    std::vector<DeviceColumn> orig_ord_cols;
    std::vector<DeviceColumn> sort_ord_cols;
    orig_ord_cols.reserve(wexpr.orders.size());
    sort_ord_cols.reserve(wexpr.orders.size());
    for (size_t o = 0u; o < wexpr.orders.size(); ++o) {
        CheckNonBinaryCollationOrThrow(*wexpr.orders[o].expression);
        DeviceColumn oc = EvaluateExprOnGpu(state, input, *wexpr.orders[o].expression,
                                            ExprLoweringSite::PROJECTION);
        DeviceColumn sc = ShareColumn(oc);
        if (sc.IsNativeNested()) {
            sc = EncodeNativeNestedSortKeyOnGpu(sc, state.device_id);
        } else if (sc.logical_type.id() == LogicalTypeId::INTERVAL ||
                   sc.logical_type.id() == LogicalTypeId::TIME_TZ) {
            sc = MakeTemporalComparisonKey(state, sc);
        } else if (sc.IsStoreRef() || sc.IsTransientDict()) {
            EnsureFlatOnGpu(sc, state.device_id);
        }
        if (oc.IsStoreRef() || oc.IsTransientDict()) {
            EnsureFlatOnGpu(oc, state.device_id);
        }
        orig_ord_cols.push_back(std::move(oc));
        sort_ord_cols.push_back(std::move(sc));
    }

    // 3. Sort rows by (dense_pid ASC, orders...) -> d_perm[s] = orig_row.
    std::vector<DeviceColumn> sort_key_cols;
    std::vector<uint32_t> sort_flags;
    sort_key_cols.push_back(ShareColumn(dense_pid));
    sort_flags.push_back(static_cast<uint32_t>(TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST));
    if (sort_ord_cols.size() <= 14u) {
        for (size_t o = 0u; o < sort_ord_cols.size(); ++o) {
            sort_key_cols.push_back(ShareColumn(sort_ord_cols[o]));
            sort_flags.push_back(EncodeWinSortFlags(wexpr.orders[o].type, wexpr.orders[o].null_order));
        }
    } else {
        DeviceColumn ord_rank = RankCompositeSpan(
            state, n, 0u, sort_ord_cols.size(),
            [&](size_t idx) -> DeviceColumn { return ShareColumn(sort_ord_cols[idx]); },
            [&](size_t idx) -> uint32_t {
                return EncodeWinSortFlags(wexpr.orders[idx].type, wexpr.orders[idx].null_order);
            });
        EnsureFlatOnGpu(ord_rank, state.device_id);
        sort_key_cols.push_back(std::move(ord_rank));
        sort_flags.push_back(static_cast<uint32_t>(TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST));
    }

    std::vector<TenzzaColumnView> sviews;
    sviews.reserve(sort_key_cols.size());
    std::vector<TenzzaSortKeySpec> skeys(sort_key_cols.size());
    for (size_t k = 0u; k < sort_key_cols.size(); ++k) {
        sviews.push_back(sort_key_cols[k].MakeView());
        std::memset(&skeys[k], 0, sizeof(TenzzaSortKeySpec));
        skeys[k].col_idx = static_cast<uint32_t>(k);
        skeys[k].order_flags = sort_flags[k];
    }
    TenzzaTableDesc stbl;
    std::memset(&stbl, 0, sizeof(stbl));
    stbl.num_cols = static_cast<uint32_t>(sviews.size());
    stbl.row_count = n;
    stbl.cols = sviews.data();

    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(skeys.size());
    splan.stable_tiebreak = 1u;
    splan.keys = skeys.data();

    out_frame.perm_i32 =
        AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    uint64_t sorted_out_n = 0ULL;
    DispatchSortMultiKey(stbl, splan, out_frame.perm_i32.data.As<uint32_t>(), &sorted_out_n,
                         state.device_id);
    if (sorted_out_n != n) {
        throw InternalException("GPU window multi-key sort returned unexpected row count");
    }
    state.RecordKernelLaunch(1ULL);
    out_frame.perm_i32.has_nulls = false;

    // 4. Compute inverse permutation d_inv_perm[orig_row] = s via radix_sort(key=perm, val=arange).
    DeviceColumn arange_i32 = MakeArangeI32ColWin(state, n);
    DeviceColumn sorted_keys_u32 = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, n,
                                                        0ULL, false, state.device_id);
    out_frame.inv_perm_i32 =
        AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    TenzzaColumnView perm_u32_v = out_frame.perm_i32.MakeView();
    perm_u32_v.dtype = TENZZA_DTYPE_U32;
    TenzzaColumnView sk_u32_v = sorted_keys_u32.MakeMutableView();
    CheckPrimStatus(
        papi.radix_sort(&perm_u32_v, arange_i32.data.As<uint32_t>(),
                        static_cast<uint32_t>(TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
                        &sk_u32_v, out_frame.inv_perm_i32.data.As<uint32_t>(), state.device_id),
        "ComputeSortedWindowFrameBounds:inv_perm");
    state.RecordKernelLaunch(1ULL);
    out_frame.inv_perm_i32.has_nulls = false;

    // 5. Gather sorted partition IDs & compute [part_lo, part_hi) via rle_unique + prefix_sum + repeat.
    out_frame.s_pid = GatherColumn(dense_pid, out_frame.perm_i32.data.As<int32_t>(), n, false,
                                   state.device_id);
    EnsureFlatOnGpu(out_frame.s_pid, state.device_id);
    out_frame.s_pid.has_nulls = false;

    auto compute_run_bounds = [&](const DeviceColumn &sorted_key_i64, DeviceColumn &lo_out,
                                  DeviceColumn &hi_out, DeviceColumn *grp_id_out,
                                  DeviceColumn *run_starts_out, DeviceColumn *run_ends_out) {
        DeviceColumn ukeys = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, n, 0ULL,
                                                  false, state.device_id);
        DeviceBuffer d_run_lens(n * sizeof(uint32_t), state.device_id);
        uint64_t num_runs = 0ULL;
        TenzzaColumnView in_v = sorted_key_i64.MakeView();
        TenzzaColumnView uk_v = ukeys.MakeMutableView();
        CheckPrimStatus(papi.rle_unique(&in_v, &uk_v, d_run_lens.As<uint32_t>(), &num_runs,
                                        state.device_id),
                        "ComputeSortedWindowFrameBounds:rle_unique");
        state.RecordKernelLaunch(1ULL);

        DeviceColumn lens_i32;
        lens_i32.logical_type = LogicalType::INTEGER;
        lens_i32.dtype = TENZZA_DTYPE_I32;
        lens_i32.row_count = num_runs;
        lens_i32.byte_count = num_runs * sizeof(int32_t);
        lens_i32.has_nulls = false;
        lens_i32.device_id = state.device_id;
        lens_i32.data = std::move(d_run_lens);

        DeviceColumn starts = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, num_runs,
                                                   0ULL, false, state.device_id);
        DeviceColumn ends = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, num_runs,
                                                 0ULL, false, state.device_id);
        TenzzaColumnView lv = lens_i32.MakeView();
        TenzzaColumnView sv = starts.MakeMutableView();
        TenzzaColumnView ev = ends.MakeMutableView();
        CheckPrimStatus(papi.prefix_sum(&lv, nullptr, /*exclusive=*/1u, &sv, state.device_id),
                        "ComputeSortedWindowFrameBounds:run_starts");
        CheckPrimStatus(papi.prefix_sum(&lv, nullptr, /*exclusive=*/0u, &ev, state.device_id),
                        "ComputeSortedWindowFrameBounds:run_ends");
        state.RecordKernelLaunch(2ULL);
        starts.has_nulls = false;
        ends.has_nulls = false;

        lo_out = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false,
                                      state.device_id);
        hi_out = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false,
                                      state.device_id);
        TenzzaColumnView sv_r = starts.MakeView();
        TenzzaColumnView ev_r = ends.MakeView();
        TenzzaColumnView lo_v = lo_out.MakeMutableView();
        TenzzaColumnView hi_v = hi_out.MakeMutableView();
        CheckPrimStatus(papi.repeat_interleave(&sv_r, lens_i32.data.As<uint32_t>(), n, &lo_v,
                                               state.device_id),
                        "ComputeSortedWindowFrameBounds:rep_lo");
        CheckPrimStatus(papi.repeat_interleave(&ev_r, lens_i32.data.As<uint32_t>(), n, &hi_v,
                                               state.device_id),
                        "ComputeSortedWindowFrameBounds:rep_hi");
        state.RecordKernelLaunch(2ULL);
        lo_out.has_nulls = false;
        hi_out.has_nulls = false;

        if (grp_id_out != nullptr) {
            DeviceColumn r_arange = MakeArangeI32ColWin(state, num_runs);
            *grp_id_out = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL,
                                               false, state.device_id);
            TenzzaColumnView ra_v = r_arange.MakeView();
            TenzzaColumnView g_v = grp_id_out->MakeMutableView();
            CheckPrimStatus(
                papi.repeat_interleave(&ra_v, lens_i32.data.As<uint32_t>(), n, &g_v,
                                       state.device_id),
                "ComputeSortedWindowFrameBounds:rep_gid");
            state.RecordKernelLaunch(1ULL);
            grp_id_out->has_nulls = false;
        }
        if (run_starts_out != nullptr) {
            *run_starts_out = std::move(starts);
        }
        if (run_ends_out != nullptr) {
            *run_ends_out = std::move(ends);
        }
    };

    compute_run_bounds(out_frame.s_pid, out_frame.part_lo, out_frame.part_hi, nullptr, nullptr,
                       nullptr);

    // 6. Compute [peer_lo, peer_hi) and peer group metadata (for RANGE/GROUPS/EXCLUDE).
    DeviceColumn peer_grp_id;
    DeviceColumn peer_run_starts;
    DeviceColumn peer_run_ends;
    const bool need_groups_meta =
        IsGroupsBoundaryLocal(wexpr.start) || IsGroupsBoundaryLocal(wexpr.end);
    if (wexpr.orders.empty()) {
        out_frame.peer_lo = ShareColumn(out_frame.part_lo);
        out_frame.peer_hi = ShareColumn(out_frame.part_hi);
    } else {
        std::vector<DeviceColumn> peer_keys;
        peer_keys.reserve(1u + sort_ord_cols.size());
        peer_keys.push_back(ShareColumn(out_frame.s_pid));
        for (size_t o = 0u; o < sort_ord_cols.size(); ++o) {
            peer_keys.push_back(GatherColumn(sort_ord_cols[o], out_frame.perm_i32.data.As<int32_t>(),
                                             n, false, state.device_id));
        }
        DeviceColumn peer_id_i64;
        std::vector<DeviceColumn> unused_pu;
        uint64_t num_peers = 0ULL;
        if (!AssignDenseGroupIdsOnGpu(state, peer_keys, n, peer_id_i64, unused_pu, num_peers)) {
            throw NotImplementedException("Failed to assign GPU peer IDs for framed window");
        }
        EnsureFlatOnGpu(peer_id_i64, state.device_id);
        peer_id_i64.has_nulls = false;
        compute_run_bounds(peer_id_i64, out_frame.peer_lo, out_frame.peer_hi,
                           need_groups_meta ? &peer_grp_id : nullptr,
                           need_groups_meta ? &peer_run_starts : nullptr,
                           need_groups_meta ? &peer_run_ends : nullptr);
    }

    // 7. Compute non-null partition bounds [nn_lo, nn_hi) if bounded RANGE is used.
    DeviceColumn s_ord0;
    DeviceColumn nn_lo;
    DeviceColumn nn_hi;
    const bool has_range_offset =
        IsRangeOffsetBoundaryWindow(wexpr.start) || IsRangeOffsetBoundaryWindow(wexpr.end);
    if (has_range_offset) {
        s_ord0 = GatherColumn(orig_ord_cols[0], out_frame.perm_i32.data.As<int32_t>(), n, false,
                              state.device_id);
        EnsureFlatOnGpu(s_ord0, state.device_id);
        if (!s_ord0.has_nulls) {
            nn_lo = ShareColumn(out_frame.part_lo);
            nn_hi = ShareColumn(out_frame.part_hi);
        } else {
            const bool nulls_first = (wexpr.orders[0].null_order == OrderByNullType::NULLS_FIRST);
            if (nulls_first) {
                DeviceColumn first_ord = GatherColumn(s_ord0, out_frame.part_lo.data.As<int32_t>(),
                                                      n, false, state.device_id);
                TenzzaExprProgramDesc np;
                std::memset(&np, 0, sizeof(np));
                np.num_instructions = 2u;
                np.output_reg = 1u;
                np.output_dtype = TENZZA_DTYPE_BOOL;
                np.num_inputs = 1u;
                np.max_live_regs = 2u;
                if (first_ord.dtype == TENZZA_DTYPE_I128) {
                    np.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
                }
                InitWindowExprInstr(np.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u,
                          static_cast<uint8_t>(first_ord.dtype));
                InitWindowExprInstr(np.instructions[1], TENZZA_EOP_IS_NULL, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
                DeviceColumn first_null = RunCompiledProgramOnGpu(
                    state, np, std::vector<const DeviceColumn *>(1u, &first_ord),
                    LogicalType::BOOLEAN);
                DeviceColumn skip_null = GatherColumn(
                    out_frame.peer_hi, out_frame.part_lo.data.As<int32_t>(), n, false,
                    state.device_id);
                nn_lo = RunI32SelectWin(state, first_null, skip_null, out_frame.part_lo);
                nn_hi = ShareColumn(out_frame.part_hi);
            } else {
                DeviceColumn last_idx =
                    RunUnaryI32OpWin(state, out_frame.part_hi, TENZZA_EOP_SUBTRACT, 1LL);
                DeviceColumn last_ord =
                    GatherColumn(s_ord0, last_idx.data.As<int32_t>(), n, false, state.device_id);
                TenzzaExprProgramDesc np;
                std::memset(&np, 0, sizeof(np));
                np.num_instructions = 2u;
                np.output_reg = 1u;
                np.output_dtype = TENZZA_DTYPE_BOOL;
                np.num_inputs = 1u;
                np.max_live_regs = 2u;
                if (last_ord.dtype == TENZZA_DTYPE_I128) {
                    np.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
                }
                InitWindowExprInstr(np.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u,
                          static_cast<uint8_t>(last_ord.dtype));
                InitWindowExprInstr(np.instructions[1], TENZZA_EOP_IS_NULL, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
                DeviceColumn last_null = RunCompiledProgramOnGpu(
                    state, np, std::vector<const DeviceColumn *>(1u, &last_ord),
                    LogicalType::BOOLEAN);
                DeviceColumn skip_null = GatherColumn(
                    out_frame.peer_lo, last_idx.data.As<int32_t>(), n, false, state.device_id);
                nn_lo = ShareColumn(out_frame.part_lo);
                nn_hi = RunI32SelectWin(state, last_null, skip_null, out_frame.part_hi);
            }
        }
    }

    // Helper for GROUPS boundary resolution.
    DeviceColumn part_first_peer;
    DeviceColumn part_last_peer;
    if (need_groups_meta) {
        part_first_peer = GatherColumn(peer_grp_id, out_frame.part_lo.data.As<int32_t>(), n, false,
                                       state.device_id);
        DeviceColumn last_idx = RunUnaryI32OpWin(state, out_frame.part_hi, TENZZA_EOP_SUBTRACT, 1LL);
        part_last_peer = GatherColumn(peer_grp_id, last_idx.data.As<int32_t>(), n, false,
                                      state.device_id);
    }

    auto eval_nonneg_offset_i64_sorted = [&](const Expression &expr, const char *err_msg,
                                             DeviceColumn &off_i64_out) {
        DeviceColumn orig = EvaluateExprOnGpu(state, input, expr, ExprLoweringSite::PROJECTION);
        if (orig.logical_type.id() != LogicalTypeId::BIGINT) {
            orig = CastColumnOnGpu(state, orig, LogicalType::BIGINT);
        }
        if (orig.IsStoreRef() || orig.IsTransientDict()) {
            EnsureFlatOnGpu(orig, state.device_id);
        }
        off_i64_out =
            GatherColumn(orig, out_frame.perm_i32.data.As<int32_t>(), n, false, state.device_id);
        EnsureFlatOnGpu(off_i64_out, state.device_id);
        // Check negative values -> throw OutOfRangeException.
        TenzzaExprProgramDesc negp;
        std::memset(&negp, 0, sizeof(negp));
        negp.num_instructions = 3u;
        negp.output_reg = 2u;
        negp.output_dtype = TENZZA_DTYPE_BOOL;
        negp.num_inputs = 1u;
        negp.max_live_regs = 3u;
        InitWindowExprInstr(negp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(negp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(negp.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
        DeviceColumn is_neg = RunCompiledProgramOnGpu(
            state, negp, std::vector<const DeviceColumn *>(1u, &off_i64_out), LogicalType::BOOLEAN);
        if (AnyTrueOnGpu(state, is_neg)) {
            throw OutOfRangeException(err_msg);
        }
    };

    auto eval_rows_bound = [&](const Expression &expr, bool is_start, bool is_preceding) {
        DeviceColumn off_i64;
        eval_nonneg_offset_i64_sorted(
            expr, is_preceding ? "Invalid ROWS PRECEDING value" : "Invalid ROWS FOLLOWING value",
            off_i64);
        // Compute in I64 clamped to [part_lo, part_hi] to prevent I32 overflow.
        DeviceColumn base_i64 = CastColumnOnGpu(
            state,
            is_start ? ShareColumn(arange_i32) : RunUnaryI32OpWin(state, arange_i32, TENZZA_EOP_ADD, 1LL),
            LogicalType::BIGINT);
        DeviceColumn plo_i64 = CastColumnOnGpu(state, out_frame.part_lo, LogicalType::BIGINT);
        DeviceColumn phi_i64 = CastColumnOnGpu(state, out_frame.part_hi, LogicalType::BIGINT);
        // Clamp offset to <= N so base +/- off never overflows I64.
        TenzzaExprProgramDesc prog;
        std::memset(&prog, 0, sizeof(prog));
        prog.num_instructions = 10u;
        prog.output_reg = 9u;
        prog.output_dtype = TENZZA_DTYPE_I32;
        prog.num_inputs = 4u;
        prog.max_live_regs = 10u;
        InitWindowExprInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64); // base
        InitWindowExprInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I64); // off
        InitWindowExprInstr(prog.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u, TENZZA_DTYPE_I64); // plo
        InitWindowExprInstr(prog.instructions[3], TENZZA_EOP_COLUMN, 3u, 3u, 0u, TENZZA_DTYPE_I64); // phi
        InitWindowExprInstr(prog.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, TENZZA_DTYPE_I64,
                  static_cast<int64_t>(n + 1ULL));
        InitWindowExprInstr(prog.instructions[5], TENZZA_EOP_LEAST, 5u, 1u, 4u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(prog.instructions[6], is_preceding ? TENZZA_EOP_SUBTRACT : TENZZA_EOP_ADD, 6u,
                  0u, 5u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(prog.instructions[7], TENZZA_EOP_GREATEST, 7u, 6u, 2u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(prog.instructions[8], TENZZA_EOP_LEAST, 8u, 7u, 3u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(prog.instructions[9], TENZZA_EOP_CAST, 9u, 8u, 0u, TENZZA_DTYPE_I32);
        std::vector<const DeviceColumn *> ins;
        ins.push_back(&base_i64);
        ins.push_back(&off_i64);
        ins.push_back(&plo_i64);
        ins.push_back(&phi_i64);
        DeviceColumn res = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::INTEGER);
        if (off_i64.has_nulls) {
            TenzzaExprProgramDesc np;
            std::memset(&np, 0, sizeof(np));
            np.num_instructions = 2u;
            np.output_reg = 1u;
            np.output_dtype = TENZZA_DTYPE_BOOL;
            np.num_inputs = 1u;
            np.max_live_regs = 2u;
            InitWindowExprInstr(np.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(np.instructions[1], TENZZA_EOP_IS_NULL, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
            DeviceColumn is_n = RunCompiledProgramOnGpu(
                state, np, std::vector<const DeviceColumn *>(1u, &off_i64), LogicalType::BOOLEAN);
            if (AnyTrueOnGpu(state, is_n)) {
                throw InvalidInputException("Frame offset cannot be NULL");
            }
        }
        res.has_nulls = false;
        return res;
    };

    auto eval_groups_bound = [&](const Expression &expr, bool is_start, bool is_preceding) {
        DeviceColumn off_i64;
        eval_nonneg_offset_i64_sorted(
            expr,
            is_preceding ? "Invalid GROUPS PRECEDING value" : "Invalid GROUPS FOLLOWING value",
            off_i64);
        // Clamp offset to <= N so peer_grp_id +/- off fits in I32.
        TenzzaExprProgramDesc clamp_off;
        std::memset(&clamp_off, 0, sizeof(clamp_off));
        clamp_off.num_instructions = 5u;
        clamp_off.output_reg = 4u;
        clamp_off.output_dtype = TENZZA_DTYPE_I32;
        clamp_off.num_inputs = 1u;
        clamp_off.max_live_regs = 5u;
        InitWindowExprInstr(clamp_off.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(clamp_off.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64,
                  static_cast<int64_t>(n + 1ULL));
        InitWindowExprInstr(clamp_off.instructions[2], TENZZA_EOP_LEAST, 2u, 0u, 1u, TENZZA_DTYPE_I64);
        InitWindowExprInstr(clamp_off.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
        InitWindowExprInstr(clamp_off.instructions[4], TENZZA_EOP_CAST, 4u, 2u, 0u, TENZZA_DTYPE_I32);
        DeviceColumn off_i32 = RunCompiledProgramOnGpu(
            state, clamp_off, std::vector<const DeviceColumn *>(1u, &off_i64), LogicalType::INTEGER);

        // target_peer = peer_grp_id +/- off_i32
        DeviceColumn target_peer =
            RunBinaryI32OpWin(state, peer_grp_id, off_i32,
                           is_preceding ? TENZZA_EOP_SUBTRACT : TENZZA_EOP_ADD);
        DeviceColumn clamped_peer =
            RunClampI32(state, target_peer, part_first_peer, part_last_peer);
        DeviceColumn gathered = GatherColumn(
            is_start ? peer_run_starts : peer_run_ends, clamped_peer.data.As<int32_t>(), n, false,
            state.device_id);

        // Handle out-of-partition peer overshoot:
        //   is_start && target_peer > part_last_peer => part_hi
        //   !is_start && target_peer < part_first_peer => part_lo
        TenzzaExprProgramDesc cmp_ov;
        std::memset(&cmp_ov, 0, sizeof(cmp_ov));
        cmp_ov.num_instructions = 3u;
        cmp_ov.output_reg = 2u;
        cmp_ov.output_dtype = TENZZA_DTYPE_BOOL;
        cmp_ov.num_inputs = 2u;
        cmp_ov.max_live_regs = 3u;
        InitWindowExprInstr(cmp_ov.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        InitWindowExprInstr(cmp_ov.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_I32);
        InitWindowExprInstr(cmp_ov.instructions[2],
                  is_start ? TENZZA_EOP_GREATER_THAN : TENZZA_EOP_LESS_THAN, 2u, 0u, 1u,
                  TENZZA_DTYPE_BOOL);
        std::vector<const DeviceColumn *> oins;
        oins.push_back(&target_peer);
        oins.push_back(is_start ? &part_last_peer : &part_first_peer);
        DeviceColumn over = RunCompiledProgramOnGpu(state, cmp_ov, oins, LogicalType::BOOLEAN);
        DeviceColumn pos =
            RunI32SelectWin(state, over, is_start ? out_frame.part_hi : out_frame.part_lo, gathered);

        if (off_i64.has_nulls) {
            TenzzaExprProgramDesc np;
            std::memset(&np, 0, sizeof(np));
            np.num_instructions = 2u;
            np.output_reg = 1u;
            np.output_dtype = TENZZA_DTYPE_BOOL;
            np.num_inputs = 1u;
            np.max_live_regs = 2u;
            InitWindowExprInstr(np.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_I64);
            InitWindowExprInstr(np.instructions[1], TENZZA_EOP_IS_NULL, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
            DeviceColumn is_n = RunCompiledProgramOnGpu(
                state, np, std::vector<const DeviceColumn *>(1u, &off_i64), LogicalType::BOOLEAN);
            pos = RunI32SelectWin(state, is_n, is_start ? out_frame.peer_lo : out_frame.peer_hi, pos);
        }
        return pos;
    };

    auto eval_boundary = [&](WindowBoundary b, const Expression *bexpr, bool is_start) {
        switch (b) {
        case WindowBoundary::UNBOUNDED_PRECEDING:
            return ShareColumn(out_frame.part_lo);
        case WindowBoundary::UNBOUNDED_FOLLOWING:
            return ShareColumn(out_frame.part_hi);
        case WindowBoundary::CURRENT_ROW_ROWS:
            return is_start ? ShareColumn(arange_i32)
                            : RunUnaryI32OpWin(state, arange_i32, TENZZA_EOP_ADD, 1LL);
        case WindowBoundary::CURRENT_ROW_RANGE:
        case WindowBoundary::CURRENT_ROW_GROUPS:
            return ShareColumn(is_start ? out_frame.peer_lo : out_frame.peer_hi);
        case WindowBoundary::EXPR_PRECEDING_ROWS:
            return eval_rows_bound(*bexpr, is_start, true);
        case WindowBoundary::EXPR_FOLLOWING_ROWS:
            return eval_rows_bound(*bexpr, is_start, false);
        case WindowBoundary::EXPR_PRECEDING_GROUPS:
            return eval_groups_bound(*bexpr, is_start, true);
        case WindowBoundary::EXPR_FOLLOWING_GROUPS:
            return eval_groups_bound(*bexpr, is_start, false);
        case WindowBoundary::EXPR_PRECEDING_RANGE:
        case WindowBoundary::EXPR_FOLLOWING_RANGE: {
            const bool is_prec = (b == WindowBoundary::EXPR_PRECEDING_RANGE);
            const bool order_desc = (wexpr.orders[0].type == OrderType::DESCENDING);
            DeviceColumn target_orig = EvalRangeTargetColumnOnGpu(
                state, input, *bexpr, *wexpr.orders[0].expression, orig_ord_cols[0]);
            DeviceColumn s_target = GatherColumn(target_orig, out_frame.perm_i32.data.As<int32_t>(),
                                                 n, false, state.device_id);
            EnsureFlatOnGpu(s_target, state.device_id);
            DeviceColumn cmp_ord;
            if (s_ord0.logical_type.id() == LogicalTypeId::DATE &&
                s_target.logical_type.id() == LogicalTypeId::TIMESTAMP) {
                cmp_ord = CastColumnOnGpu(state, s_ord0, LogicalType::TIMESTAMP);
            } else if (s_ord0.logical_type.id() == LogicalTypeId::INTERVAL ||
                       s_ord0.logical_type.id() == LogicalTypeId::TIME_TZ) {
                cmp_ord = MakeTemporalComparisonKey(state, s_ord0);
                s_target = MakeTemporalComparisonKey(state, s_target);
            } else {
                cmp_ord = ShareColumn(s_ord0);
            }
            EnsureFlatOnGpu(cmp_ord, state.device_id);
            EnsureFlatOnGpu(s_target, state.device_id);
            CheckRangeTargetDirectionOnGpu(state, cmp_ord, s_target, is_prec, order_desc);
            return ResolveRangeBoundViaAsofOnGpu(state, out_frame.s_pid, cmp_ord, s_target,
                                                 out_frame.peer_lo, out_frame.peer_hi, nn_lo, nn_hi,
                                                 is_start, order_desc);
        }
        default:
            throw NotImplementedException("Unsupported window frame boundary in framed GPU window");
        }
    };

    out_frame.frame_lo = eval_boundary(wexpr.start, wexpr.start_expr.get(), true);
    out_frame.frame_hi = eval_boundary(wexpr.end, wexpr.end_expr.get(), false);
    // Clamp frame_hi >= frame_lo so every span has non-negative length.
    out_frame.frame_hi =
        RunBinaryI32OpWin(state, out_frame.frame_hi, out_frame.frame_lo, TENZZA_EOP_GREATEST);

    // 8. Compute disjoint sub-spans accounting for EXCLUDE clause.
    switch (wexpr.exclude_clause) {
    case WindowExcludeMode::NO_OTHER:
        out_frame.num_spans = 1;
        out_frame.span_lo[0] = ShareColumn(out_frame.frame_lo);
        out_frame.span_hi[0] = ShareColumn(out_frame.frame_hi);
        break;
    case WindowExcludeMode::CURRENT_ROW: {
        DeviceColumn s_plus1 = RunUnaryI32OpWin(state, arange_i32, TENZZA_EOP_ADD, 1LL);
        out_frame.num_spans = 2;
        out_frame.span_lo[0] = ShareColumn(out_frame.frame_lo);
        out_frame.span_hi[0] =
            RunClampI32(state, arange_i32, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_lo[1] =
            RunClampI32(state, s_plus1, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_hi[1] = ShareColumn(out_frame.frame_hi);
        break;
    }
    case WindowExcludeMode::GROUP: {
        out_frame.num_spans = 2;
        out_frame.span_lo[0] = ShareColumn(out_frame.frame_lo);
        out_frame.span_hi[0] =
            RunClampI32(state, out_frame.peer_lo, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_lo[1] =
            RunClampI32(state, out_frame.peer_hi, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_hi[1] = ShareColumn(out_frame.frame_hi);
        break;
    }
    case WindowExcludeMode::TIES: {
        DeviceColumn s_plus1 = RunUnaryI32OpWin(state, arange_i32, TENZZA_EOP_ADD, 1LL);
        out_frame.num_spans = 3;
        out_frame.span_lo[0] = ShareColumn(out_frame.frame_lo);
        out_frame.span_hi[0] =
            RunClampI32(state, out_frame.peer_lo, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_lo[1] =
            RunClampI32(state, arange_i32, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_hi[1] =
            RunClampI32(state, s_plus1, out_frame.span_lo[1], out_frame.frame_hi);
        out_frame.span_lo[2] =
            RunClampI32(state, out_frame.peer_hi, out_frame.frame_lo, out_frame.frame_hi);
        out_frame.span_hi[2] = ShareColumn(out_frame.frame_hi);
        break;
    }
    default:
        throw NotImplementedException("Unsupported window EXCLUDE mode");
    }
}

// Evaluates sum over disjoint sorted spans [span_lo[k], span_hi[k]) using a padded exclusive
// prefix sum `psum` (length N + 1, dtype I64 or F64).
DeviceColumn EvalSpanSumFromPrefixWin(ExecRuntimeState &state, const SortedWindowFrame &frame,
                                   const DeviceColumn &psum) {
    const uint64_t n = frame.n;
    const uint8_t dt = static_cast<uint8_t>(psum.dtype);
    DeviceColumn acc;
    for (int k = 0; k < frame.num_spans; ++k) {
        DeviceColumn p_hi =
            GatherColumn(psum, frame.span_hi[k].data.As<int32_t>(), n, false, state.device_id);
        DeviceColumn p_lo =
            GatherColumn(psum, frame.span_lo[k].data.As<int32_t>(), n, false, state.device_id);
        TenzzaExprProgramDesc subp;
        std::memset(&subp, 0, sizeof(subp));
        subp.num_instructions = 3u;
        subp.output_reg = 2u;
        subp.output_dtype = dt;
        subp.num_inputs = 2u;
        subp.max_live_regs = 3u;
        InitWindowExprInstr(subp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, dt);
        InitWindowExprInstr(subp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, dt);
        InitWindowExprInstr(subp.instructions[2], TENZZA_EOP_SUBTRACT, 2u, 0u, 1u, dt);
        std::vector<const DeviceColumn *> sins;
        sins.push_back(&p_hi);
        sins.push_back(&p_lo);
        DeviceColumn diff = RunCompiledProgramOnGpu(state, subp, sins, psum.logical_type);
        if (k == 0) {
            acc = std::move(diff);
        } else {
            TenzzaExprProgramDesc addp;
            std::memset(&addp, 0, sizeof(addp));
            addp.num_instructions = 3u;
            addp.output_reg = 2u;
            addp.output_dtype = dt;
            addp.num_inputs = 2u;
            addp.max_live_regs = 3u;
            InitWindowExprInstr(addp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, dt);
            InitWindowExprInstr(addp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, dt);
            InitWindowExprInstr(addp.instructions[2], TENZZA_EOP_ADD, 2u, 0u, 1u, dt);
            std::vector<const DeviceColumn *> ains;
            ains.push_back(&acc);
            ains.push_back(&diff);
            acc = RunCompiledProgramOnGpu(state, addp, ains, psum.logical_type);
        }
    }
    acc.has_nulls = false;
    return acc;
}

// Computes 0/1 I64 validity mask in sorted order (`s_val IS NOT NULL AND s_filter == TRUE`).
DeviceColumn BuildSortedActiveFlagI64Win(ExecRuntimeState &state, const DeviceTable &input,
                                      const SortedWindowFrame &frame,
                                      const DeviceColumn *s_val_or_null,
                                      const Expression *filter_or_null) {
    const uint64_t n = frame.n;
    DeviceColumn s_flag_bool;
    if (filter_or_null != nullptr) {
        CheckNonBinaryCollationOrThrow(*filter_or_null);
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, input, *filter_or_null, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TENZZA_DTYPE_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        if (fcol.IsStoreRef() || fcol.IsTransientDict()) {
            EnsureFlatOnGpu(fcol, state.device_id);
        }
        DeviceColumn sf = GatherColumn(fcol, frame.perm_i32.data.As<int32_t>(), n, false,
                                       state.device_id);
        TenzzaExprProgramDesc tp;
        std::memset(&tp, 0, sizeof(tp));
        tp.num_instructions = 2u;
        tp.output_reg = 1u;
        tp.output_dtype = TENZZA_DTYPE_BOOL;
        tp.num_inputs = 1u;
        tp.max_live_regs = 2u;
        InitWindowExprInstr(tp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
        InitWindowExprInstr(tp.instructions[1], TENZZA_EOP_IS_TRUE, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
        s_flag_bool = RunCompiledProgramOnGpu(
            state, tp, std::vector<const DeviceColumn *>(1u, &sf), LogicalType::BOOLEAN);
    }

    if (s_val_or_null != nullptr && s_val_or_null->has_nulls) {
        TenzzaExprProgramDesc np;
        std::memset(&np, 0, sizeof(np));
        np.num_instructions = 2u;
        np.output_reg = 1u;
        np.output_dtype = TENZZA_DTYPE_BOOL;
        np.num_inputs = 1u;
        np.max_live_regs = 2u;
        if (s_val_or_null->dtype == TENZZA_DTYPE_I128) {
            np.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
        }
        InitWindowExprInstr(np.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u,
                  static_cast<uint8_t>(s_val_or_null->dtype));
        InitWindowExprInstr(np.instructions[1], TENZZA_EOP_IS_NOT_NULL, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
        DeviceColumn not_null = RunCompiledProgramOnGpu(
            state, np, std::vector<const DeviceColumn *>(1u, s_val_or_null), LogicalType::BOOLEAN);
        if (s_flag_bool.row_count == 0ULL) {
            s_flag_bool = std::move(not_null);
        } else {
            TenzzaExprProgramDesc andp;
            std::memset(&andp, 0, sizeof(andp));
            andp.num_instructions = 3u;
            andp.output_reg = 2u;
            andp.output_dtype = TENZZA_DTYPE_BOOL;
            andp.num_inputs = 2u;
            andp.max_live_regs = 3u;
            InitWindowExprInstr(andp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
            InitWindowExprInstr(andp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, TENZZA_DTYPE_BOOL);
            InitWindowExprInstr(andp.instructions[2], TENZZA_EOP_AND, 2u, 0u, 1u, TENZZA_DTYPE_BOOL);
            std::vector<const DeviceColumn *> ains;
            ains.push_back(&s_flag_bool);
            ains.push_back(&not_null);
            s_flag_bool = RunCompiledProgramOnGpu(state, andp, ains, LogicalType::BOOLEAN);
        }
    }

    if (s_flag_bool.row_count == 0ULL) {
        return MakeConstantColumnOnGpu(Value::BIGINT(1LL), LogicalType::BIGINT, n, state.device_id);
    }
    TenzzaExprProgramDesc b2i;
    std::memset(&b2i, 0, sizeof(b2i));
    b2i.num_instructions = 4u;
    b2i.output_reg = 3u;
    b2i.output_dtype = TENZZA_DTYPE_I64;
    b2i.num_inputs = 1u;
    b2i.max_live_regs = 4u;
    InitWindowExprInstr(b2i.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    InitWindowExprInstr(b2i.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, TENZZA_DTYPE_I64, 1LL);
    InitWindowExprInstr(b2i.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, TENZZA_DTYPE_I64, 0LL);
    InitWindowExprInstr(b2i.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, TENZZA_DTYPE_I64, 0LL, 0u, 2u);
    DeviceColumn flag_i64 = RunCompiledProgramOnGpu(
        state, b2i, std::vector<const DeviceColumn *>(1u, &s_flag_bool), LogicalType::BIGINT);
    flag_i64.has_nulls = false;
    return flag_i64;
}

} // namespace tenzza
} // namespace duckdb
