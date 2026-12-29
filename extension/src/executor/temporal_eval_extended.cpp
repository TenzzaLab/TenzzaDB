// SPDX-License-Identifier: Apache-2.0
// Extended temporal expression deterministic GPU evaluation helpers.
// Strict -std=c++11; zero Try* definitions.

#include "executor/temporal_eval_extended.hpp"

#include "abi/m6_longtail_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/temporal_key.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <limits>

namespace duckdb {
namespace tenzza {

namespace expr_eval_detail {
bool ResolveFilterSurvivingRowsOnGpu(ExecRuntimeState &, const DeviceTable &, DeviceBuffer &, const uint32_t *&, uint64_t &);
DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &, const DeviceColumn &, const DeviceBuffer &, uint64_t);
} // namespace expr_eval_detail

namespace {

using fused_stage_op::ExprProgBuilder;

inline const CompiledExprNode *GetChildCompiled(const CompiledExprNode &node, size_t idx, const Expression &child_expr) {
    return (idx < node.children.size() && node.children[idx] && node.children[idx]->source_expr == &child_expr)
               ? node.children[idx].get() : nullptr;
}

inline DeviceColumn MakeI32ArangeCol(uint64_t n, int32_t dev) {
    DeviceColumn c; c.logical_type = LogicalType::INTEGER; c.dtype = TENZZA_DTYPE_I32;
    c.row_count = n; c.has_nulls = false; c.device_id = dev; c.storage_kind = TENZZA_STORAGE_FLAT;
    c.data = MakeArangeI32OnGpu(0LL, n, dev);
    return c;
}

DeviceColumn MakeEmptyColumnForType(const LogicalType &type, int32_t device_id) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(type, dt)) dt = TENZZA_DTYPE_I64;
    return AllocateDeviceColumn(type, dt, 0ULL, 0ULL, false, device_id);
}

bool RunSynthTemporalFnOnGpu(ExecRuntimeState &state, const BoundFunctionExpression &orig_fn,
                             const LogicalType &out_type, vector<unique_ptr<Expression>> &&children,
                             const std::vector<const DeviceColumn *> &ref_cols,
                             ExprLoweringSite site, DeviceColumn &out_col) {
    unique_ptr<FunctionData> bind_copy = orig_fn.bind_info ? orig_fn.bind_info->Copy() : nullptr;
    BoundFunctionExpression synth_fn(out_type, orig_fn.function, std::move(children), std::move(bind_copy), orig_fn.is_operator);
    ExprLoweringOptions opts; opts.site = site;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(synth_fn, opts);
    if (!lowered.ok || !lowered.string_ops.empty()) return false;
    std::vector<const DeviceColumn *> ptrs; ptrs.reserve(lowered.inputs.size());
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        if (!lowered.inputs[i].is_bound_ref || lowered.inputs[i].ref_index >= ref_cols.size()) return false;
        ptrs.push_back(ref_cols[lowered.inputs[i].ref_index]);
    }
    out_col = RunCompiledProgramOnGpu(state, lowered.program, ptrs, out_type);
    return true;
}

template <typename T, typename AssignFn>
void DownloadDistinctGroupValues(ExecRuntimeState &state, const DeviceColumn &uniq_col,
                                 const LogicalType &ltype, uint64_t num_groups,
                                 std::vector<bool> &g_valid, AssignFn assign_fn) {
    HostColumnSlab slab; DownloadColumnSlabToHost(uniq_col, 0ULL, num_groups, state.device_id, slab);
    Vector v(ltype, static_cast<idx_t>(num_groups)); CopyHostSlabToVector(slab, 0ULL, num_groups, v);
    UnifiedVectorFormat vd; v.ToUnifiedFormat(static_cast<idx_t>(num_groups), vd);
    const T *p = UnifiedVectorFormat::GetData<T>(vd);
    for (uint64_t g = 0ULL; g < num_groups; ++g) {
        const idx_t s = vd.sel->get_index(static_cast<idx_t>(g));
        if (!vd.validity.RowIsValid(s)) g_valid[static_cast<size_t>(g)] = false;
        else assign_fn(static_cast<size_t>(g), p[s]);
    }
}

template <typename EvalGroupFn>
bool EvalGroupedTemporalMergeOnGpu(ExecRuntimeState &state, const DeviceColumn &val_col,
                                   const DeviceColumn &dense_gid, uint64_t num_groups,
                                   const std::vector<bool> &g_valid, const LogicalType &ret_type,
                                   EvalGroupFn eval_group_fn, DeviceColumn &out_col) {
    const uint64_t n = val_col.row_count;
    DeviceColumn acc = MakeAllNullColumnOnGpu(ret_type, n, state.device_id);
    DeviceColumn null_val = MakeAllNullColumnOnGpu(val_col.logical_type, n, state.device_id);
    for (uint64_t g = 0ULL; g < num_groups; ++g) {
        if (!g_valid[static_cast<size_t>(g)]) continue;
        DeviceColumn cg = MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(g)), LogicalType::BIGINT, n, state.device_id);
        DeviceColumn match = expr_eval_detail::EvalBinaryVmOp(state, TENZZA_EOP_EQUAL, dense_gid, cg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        DeviceColumn masked_val = expr_eval_detail::EvalCaseWhenVmOp(state, match, val_col, null_val, val_col.logical_type);
        DeviceColumn part_res;
        if (!eval_group_fn(static_cast<size_t>(g), masked_val, part_res)) return false;
        acc = expr_eval_detail::EvalCaseWhenVmOp(state, match, part_res, acc, ret_type);
    }
    out_col = std::move(acc);
    return true;
}

template <typename LocalOpFn>
bool EvalTimezonePartOnGpu(ExecRuntimeState &state, const DeviceColumn &src_in, const std::string &zone,
                           const LogicalType &out_type, LocalOpFn local_op_fn, DeviceColumn &out_col) {
    DeviceColumn local_ts, local_res;
    if (!dyn_dispatch::RunTzdbZoneEvalOnGpu(state, src_in, TENZZA_TZ_TO_LOCAL_TS, zone, LogicalType::TIMESTAMP, local_ts, 0, true) ||
        !local_op_fn(local_ts, local_res) ||
        !dyn_dispatch::RunTzdbZoneEvalOnGpu(state, local_res, TENZZA_TZ_FROM_LOCAL_TS, zone, out_type, out_col, 0, true)) return false;
    state.RecordVariant("tzdb_zone", "expr"); state.RecordKernelLaunch(2ULL);
    return true;
}

void UnpackIntervalFieldsOnGpu(ExecRuntimeState &state, const DeviceColumn &iv_in,
                               DeviceColumn &months_out, DeviceColumn &days_out, DeviceColumn &micros_out) {
    DeviceColumn iv = ShareColumn(iv_in); EnsureFlatOnGpu(iv, state.device_id);
    const uint64_t n = iv.row_count;
    if (n == 0ULL) {
        months_out = MakeEmptyColumnForType(LogicalType::BIGINT, state.device_id);
        days_out = MakeEmptyColumnForType(LogicalType::BIGINT, state.device_id);
        micros_out = MakeEmptyColumnForType(LogicalType::BIGINT, state.device_id);
        return;
    }
    DeviceColumn flat_i64;
    flat_i64.logical_type = LogicalType::BIGINT; flat_i64.dtype = TENZZA_DTYPE_I64;
    flat_i64.row_count = n * 2ULL; flat_i64.byte_count = n * 2ULL * sizeof(int64_t);
    flat_i64.device_id = state.device_id; flat_i64.data = iv.data.Share();

    DeviceColumn arange = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    arange.data = MakeArangeI32OnGpu(0LL, n, state.device_id);
    DeviceColumn even_ids = expr_eval_detail::EvalBinaryVmOp(
        state, TENZZA_EOP_MULTIPLY, arange, MakeConstantColumnOnGpu(Value::INTEGER(2), LogicalType::INTEGER, n, state.device_id),
        LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn odd_ids = expr_eval_detail::EvalBinaryVmOp(
        state, TENZZA_EOP_ADD, even_ids, MakeConstantColumnOnGpu(Value::INTEGER(1), LogicalType::INTEGER, n, state.device_id),
        LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn lo_col = GatherColumn(flat_i64, even_ids.data.As<int32_t>(), n, false, state.device_id);
    DeviceColumn hi_col = GatherColumn(flat_i64, odd_ids.data.As<int32_t>(), n, false, state.device_id);
    if (iv.has_nulls && !iv.valid_bits.Empty()) {
        lo_col.has_nulls = hi_col.has_nulls = true;
        lo_col.valid_bits = iv.valid_bits.Share(); hi_col.valid_bits = iv.valid_bits.Share();
    }
    { ExprProgBuilder b(1u, TENZZA_DTYPE_I64); b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, std::numeric_limits<int64_t>::min());
      b.Emit(TENZZA_EOP_BIT_XOR, 2, 0, 1, 0, TENZZA_DTYPE_I64); micros_out = RunCompiledProgramOnGpu(state, b.prog, {&lo_col}, LogicalType::BIGINT); }
    { ExprProgBuilder b(1u, TENZZA_DTYPE_I64); b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, 0xFFFFFFFFLL);
      b.Emit(TENZZA_EOP_BIT_AND, 2, 0, 1, 0, TENZZA_DTYPE_I64); b.ConstI64(3, TENZZA_DTYPE_I64, 2147483648LL);
      b.Emit(TENZZA_EOP_SUBTRACT, 4, 2, 3, 0, TENZZA_DTYPE_I64); days_out = RunCompiledProgramOnGpu(state, b.prog, {&hi_col}, LogicalType::BIGINT); }
    { ExprProgBuilder b(1u, TENZZA_DTYPE_I64); b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, 0xFFFFFFFFLL);
      b.Emit(TENZZA_EOP_BIT_AND, 2, 0, 1, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_SUBTRACT, 3, 0, 2, 0, TENZZA_DTYPE_I64);
      b.ConstI64(4, TENZZA_DTYPE_I64, 32LL); b.Emit(TENZZA_EOP_BIT_SHR, 5, 3, 4, 0, TENZZA_DTYPE_I64);
      months_out = RunCompiledProgramOnGpu(state, b.prog, {&hi_col}, LogicalType::BIGINT); }
}

DeviceColumn UnpackIntervalMicrosOnGpu(ExecRuntimeState &state, const DeviceColumn &iv_in) {
    DeviceColumn iv = ShareColumn(iv_in); EnsureFlatOnGpu(iv, state.device_id);
    const uint64_t n = iv.row_count;
    if (n == 0ULL) return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id);
    DeviceColumn flat_i64; flat_i64.logical_type = LogicalType::BIGINT; flat_i64.dtype = TENZZA_DTYPE_I64;
    flat_i64.row_count = n * 2ULL; flat_i64.byte_count = n * 2ULL * sizeof(int64_t);
    flat_i64.device_id = state.device_id; flat_i64.data = iv.data.Share();
    DeviceColumn arange = MakeI32ArangeCol(n, state.device_id);
    DeviceColumn c2 = MakeConstantColumnOnGpu(Value::INTEGER(2), LogicalType::INTEGER, n, state.device_id);
    DeviceColumn even_ids = expr_eval_detail::EvalBinaryVmOp(state, TENZZA_EOP_MULTIPLY, arange, c2, LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn lo_col = GatherColumn(flat_i64, even_ids.data.As<int32_t>(), n, false, state.device_id);
    if (iv.has_nulls && !iv.valid_bits.Empty()) { lo_col.has_nulls = true; lo_col.valid_bits = iv.valid_bits.Share(); }
    ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
    b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, std::numeric_limits<int64_t>::min());
    b.Emit(TENZZA_EOP_BIT_XOR, 2, 0, 1, 0, TENZZA_DTYPE_I64);
    return RunCompiledProgramOnGpu(state, b.prog, {&lo_col}, LogicalType::BIGINT);
}

DeviceColumn PackIntervalFieldsOnGpu(ExecRuntimeState &state, const DeviceColumn &months_col,
                                     const DeviceColumn &days_col, const DeviceColumn &micros_col) {
    if (months_col.row_count == 0ULL) return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    ExprProgBuilder b(3u, TENZZA_DTYPE_I128, TENZZA_EXPR_PROG_FLAG_USES_INT128);
    b.Col(0, 0, TENZZA_DTYPE_I64); b.Col(1, 1, TENZZA_DTYPE_I64); b.Col(2, 2, TENZZA_DTYPE_I64);
    b.ConstI64(3, TENZZA_DTYPE_I64, 4294967296LL); b.Emit(TENZZA_EOP_MULTIPLY, 4, 0, 3, 0, TENZZA_DTYPE_I64);
    b.ConstI64(5, TENZZA_DTYPE_I64, 2147483648LL); b.Emit(TENZZA_EOP_ADD, 6, 1, 5, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_ADD, 7, 4, 6, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CAST, 8, 7, 0, 0, TENZZA_DTYPE_I128, 0u, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CONSTANT, 9, 0, 0, 0, TENZZA_DTYPE_I128, 0u, 0u, 0LL, 1ULL);
    b.Emit(TENZZA_EOP_MULTIPLY, 10, 8, 9, 0, TENZZA_DTYPE_I128);
    b.Emit(TENZZA_EOP_CAST, 11, 2, 0, 0, TENZZA_DTYPE_I128, 0u, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CONSTANT, 12, 0, 0, 0, TENZZA_DTYPE_I128, 0u, 0u, std::numeric_limits<int64_t>::min(), 0ULL);
    b.Emit(TENZZA_EOP_ADD, 13, 11, 12, 0, TENZZA_DTYPE_I128); b.Emit(TENZZA_EOP_ADD, 14, 10, 13, 0, TENZZA_DTYPE_I128);
    return RunCompiledProgramOnGpu(state, b.prog, {&months_col, &days_col, &micros_col}, LogicalType::INTERVAL);
}

DeviceColumn TruncI64MultipleOnGpu(ExecRuntimeState &state, const DeviceColumn &col, int64_t div) {
    ExprProgBuilder b(1u, TENZZA_DTYPE_I64); b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, div);
    b.Emit(TENZZA_EOP_INT_DIV, 2, 0, 1, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_MULTIPLY, 3, 2, 1, 0, TENZZA_DTYPE_I64);
    return RunCompiledProgramOnGpu(state, b.prog, {&col}, LogicalType::BIGINT);
}

DeviceColumn EvalIntervalDateTruncOnGpu(ExecRuntimeState &state, const std::string &lu, const DeviceColumn &src_col) {
    if (lu == "era") throw NotImplementedException("Specifier type not implemented for DATETRUNC");
    if (!IsSupportedDateTruncUnit(lu)) throw ConversionException("extract specifier \"%s\" not recognized", lu);
    if (src_col.row_count == 0ULL) return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    if (lu == "microsecond") return ShareColumn(src_col);
    int64_t m_div = -1, d_div = -1, u_div = -1;
    DeviceColumn m_col, d_col, u_col;
    UnpackIntervalFieldsOnGpu(state, src_col, m_col, d_col, u_col);
    DeviceColumn zero_col = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, src_col.row_count, state.device_id);
    auto apply_div = [&](DeviceColumn &c, int64_t div) { if (div == 0) c = ShareColumn(zero_col); else if (div > 0) c = TruncI64MultipleOnGpu(state, c, div); };
    if (ResolveIntervalDateTruncDivisors(lu, m_div, d_div, u_div)) { apply_div(m_col, m_div); apply_div(d_col, d_div); apply_div(u_col, u_div); }
    return PackIntervalFieldsOnGpu(state, m_col, d_col, u_col);
}

DeviceColumn EvalIntervalAddSubOnGpu(ExecRuntimeState &state, const DeviceColumn &lhs, const DeviceColumn &rhs, bool is_add) {
    if (lhs.row_count == 0ULL) return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    DeviceColumn lm, ld, lu, rm, rd, ru;
    UnpackIntervalFieldsOnGpu(state, lhs, lm, ld, lu); UnpackIntervalFieldsOnGpu(state, rhs, rm, rd, ru);
    const TenzzaExprOp op = is_add ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT;
    const uint8_t ov = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    DeviceColumn m32 = expr_eval_detail::EvalBinaryVmOp(state, op, CastColumnOnGpu(state, lm, LogicalType::INTEGER), CastColumnOnGpu(state, rm, LogicalType::INTEGER), LogicalType::INTEGER, TENZZA_DTYPE_I32, ov);
    DeviceColumn d32 = expr_eval_detail::EvalBinaryVmOp(state, op, CastColumnOnGpu(state, ld, LogicalType::INTEGER), CastColumnOnGpu(state, rd, LogicalType::INTEGER), LogicalType::INTEGER, TENZZA_DTYPE_I32, ov);
    DeviceColumn u64 = expr_eval_detail::EvalBinaryVmOp(state, op, lu, ru, LogicalType::BIGINT, TENZZA_DTYPE_I64, ov);
    return PackIntervalFieldsOnGpu(state, CastColumnOnGpu(state, m32, LogicalType::BIGINT), CastColumnOnGpu(state, d32, LogicalType::BIGINT), u64);
}

DeviceColumn EvalDatePlusTimeTzOnGpu(ExecRuntimeState &state, const DeviceColumn &date_col, const DeviceColumn &timetz_col) {
    if (date_col.row_count == 0ULL) return MakeEmptyColumnForType(LogicalType::TIMESTAMP_TZ, state.device_id);
    DeviceColumn date_ts = CastColumnOnGpu(state, date_col, LogicalType::TIMESTAMP);
    const uint8_t ov = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    ExprProgBuilder b(2u, TENZZA_DTYPE_I64);
    b.Col(0, 0, TENZZA_DTYPE_I64); b.Col(1, 1, TENZZA_DTYPE_I64);
    b.ConstI64(2, TENZZA_DTYPE_I64, 24LL); b.Emit(TENZZA_EOP_BIT_SHR, 3, 1, 2, 0, TENZZA_DTYPE_I64);
    b.ConstI64(4, TENZZA_DTYPE_I64, 0xFFFFFFLL); b.Emit(TENZZA_EOP_BIT_AND, 5, 1, 4, 0, TENZZA_DTYPE_I64);
    b.ConstI64(6, TENZZA_DTYPE_I64, 57599LL); b.Emit(TENZZA_EOP_SUBTRACT, 7, 6, 5, 0, TENZZA_DTYPE_I64);
    b.ConstI64(8, TENZZA_DTYPE_I64, 1000000LL); b.Emit(TENZZA_EOP_MULTIPLY, 9, 7, 8, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_SUBTRACT, 10, 3, 9, 0, TENZZA_DTYPE_I64);
    b.ConstI64(11, TENZZA_DTYPE_I64, std::numeric_limits<int64_t>::max()); b.ConstI64(12, TENZZA_DTYPE_I64, -std::numeric_limits<int64_t>::max());
    b.Emit(TENZZA_EOP_EQUAL, 13, 0, 11, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_EQUAL, 14, 0, 12, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_OR, 15, 13, 14, 0, TENZZA_DTYPE_BOOL); b.ConstI64(16, TENZZA_DTYPE_I64, 0LL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 17, 15, 16, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_ADD, 18, 17, 10, 0, TENZZA_DTYPE_I64, ov);
    b.Emit(TENZZA_EOP_IS_NOT_NULL, 19, 1, 0, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_CASE_WHEN, 20, 15, 0, 18, TENZZA_DTYPE_I64);
    b.ConstI64(21, TENZZA_DTYPE_I64, 0LL, TENZZA_EXPR_INSTR_FLAG_CONST_NULL); b.Emit(TENZZA_EOP_CASE_WHEN, 22, 19, 20, 21, TENZZA_DTYPE_I64);
    return RunCompiledProgramOnGpu(state, b.prog, {&date_ts, &timetz_col}, LogicalType::TIMESTAMP_TZ);
}

bool ResolveSessionTzdbZone(ClientContext &client, std::string &zone_out) {
    Value setting;
    if (!client.TryGetCurrentSetting("TimeZone", setting) || setting.IsNull()) return false;
    const std::string zone = setting.GetValue<std::string>();
    if (zone.empty() || zone.size() > std::numeric_limits<uint32_t>::max() || zone.find('\0') != std::string::npos) return false;
    if (client.TryGetCurrentSetting("Calendar", setting) && !setting.IsNull() && StringUtil::Lower(setting.GetValue<std::string>()) != "gregorian") return false;
    if (!GetM6LongTailApi().eval_tzdb_zone || !GetPrimitivesApi().device_free) return false;
    zone_out = zone; return true;
}

bool EvalDateTruncConstUnitColOnGpu(ExecRuntimeState &state, const BoundFunctionExpression &orig_fn,
                                    const std::string &lu, const DeviceColumn &src_in,
                                    const LogicalType &out_type, ExprLoweringSite site, DeviceColumn &out_col) {
    if (src_in.logical_type.id() == LogicalTypeId::INTERVAL) { out_col = EvalIntervalDateTruncOnGpu(state, lu, src_in); return true; }
    if (lu == "era") throw NotImplementedException("Specifier type not implemented for DATETRUNC");
    if (!IsSupportedDateTruncUnit(lu)) throw ConversionException("extract specifier \"%s\" not recognized", lu);
    if (src_in.row_count == 0ULL) { out_col = MakeEmptyColumnForType(out_type, state.device_id); return true; }
    const LogicalTypeId sid = src_in.logical_type.id();
    if (sid == LogicalTypeId::TIMESTAMP_SEC || sid == LogicalTypeId::TIMESTAMP_MS || sid == LogicalTypeId::TIMESTAMP_NS) {
        DeviceColumn as_ts = CastColumnOnGpu(state, src_in, LogicalType::TIMESTAMP), mid_res;
        const LogicalType mid_out = (out_type.id() == LogicalTypeId::DATE) ? LogicalType::DATE : LogicalType::TIMESTAMP;
        if (!EvalDateTruncConstUnitColOnGpu(state, orig_fn, lu, as_ts, mid_out, site, mid_res)) return false;
        out_col = (mid_out.id() == out_type.id()) ? std::move(mid_res) : CastColumnOnGpu(state, mid_res, out_type);
        return true;
    }
    if (sid == LogicalTypeId::TIMESTAMP_TZ && !IsSubSecDateTruncUnit(lu)) {
        std::string zone;
        if (!ResolveSessionTzdbZone(state.exec_ctx.client, zone)) return false;
        return EvalTimezonePartOnGpu(state, src_in, zone, out_type,
            [&](const DeviceColumn &loc, DeviceColumn &res) { return EvalDateTruncConstUnitColOnGpu(state, orig_fn, lu, loc, LogicalType::TIMESTAMP, site, res); },
            out_col);
    }
    vector<unique_ptr<Expression>> ch;
    ch.push_back(make_uniq<BoundConstantExpression>(Value(lu)));
    ch.push_back(make_uniq<BoundReferenceExpression>(src_in.logical_type, 0u));
    return RunSynthTemporalFnOnGpu(state, orig_fn, out_type, std::move(ch), {&src_in}, site, out_col);
}

DeviceColumn BuildActiveValMaskOnGpu(ExecRuntimeState &state, const DeviceTable &input, const DeviceColumn &col) {
    DeviceColumn nn = expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_IS_NOT_NULL, col, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    if (!input.has_filter_bitmask || input.filter_bitmask.Empty()) return nn;
    nn.valid_bits = input.filter_bitmask.Share(); nn.has_nulls = true; return expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, nn, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
}

bool EvalDateTruncOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                        ExprLoweringSite site, DeviceColumn &out_col) {
    bool u_null = false; std::string u_str;
    if (ExtractConstVarcharValue(*fn.children[0], u_null, u_str)) {
        if (u_null) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
        const std::string lu = expr_lower_detail::NormalizeDatePartUnit(u_str);
        const LogicalTypeId arg_id = fn.children[1]->return_type.id();
        if (arg_id == LogicalTypeId::INTERVAL || arg_id == LogicalTypeId::TIMESTAMP_SEC ||
            arg_id == LogicalTypeId::TIMESTAMP_MS || arg_id == LogicalTypeId::TIMESTAMP_NS ||
            (arg_id == LogicalTypeId::TIMESTAMP_TZ && !IsSubSecDateTruncUnit(lu))) {
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            return EvalDateTruncConstUnitColOnGpu(state, fn, lu, src, fn.return_type, site, out_col);
        }
        return false;
    }
    const uint64_t n = input.row_count;
    if (n == 0ULL) { out_col = MakeEmptyColumnForType(fn.return_type, state.device_id); return true; }
    DeviceColumn unit_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    if (unit_col.logical_type.id() != LogicalTypeId::VARCHAR) return false;
    DeviceColumn val_nn = BuildActiveValMaskOnGpu(state, input, val_col);
    DeviceColumn active_unit = expr_eval_detail::EvalCaseWhenVmOp(state, val_nn, unit_col, MakeAllNullColumnOnGpu(LogicalType::VARCHAR, n, state.device_id), LogicalType::VARCHAR);
    std::vector<DeviceColumn> key_cols; key_cols.push_back(ShareColumn(active_unit));
    DeviceColumn dense_gid; std::vector<DeviceColumn> uniq_keys; uint64_t num_units = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, key_cols, n, dense_gid, uniq_keys, num_units)) return false;
    std::vector<bool> group_valid(static_cast<size_t>(num_units), true);
    std::vector<std::string> group_lu(static_cast<size_t>(num_units));
    DownloadDistinctGroupValues<string_t>(state, uniq_keys[0], LogicalType::VARCHAR, num_units, group_valid,
        [&](size_t g, const string_t &sv) {
            const std::string raw = sv.GetString(), lu = expr_lower_detail::NormalizeDatePartUnit(raw);
            if (lu == "era") throw NotImplementedException("Specifier type not implemented for DATETRUNC");
            if (!IsSupportedDateTruncUnit(lu)) throw ConversionException("extract specifier \"%s\" not recognized", raw);
            group_lu[g] = lu;
        });
    return EvalGroupedTemporalMergeOnGpu(state, val_col, dense_gid, num_units, group_valid, fn.return_type,
        [&](size_t g, const DeviceColumn &mv, DeviceColumn &pr) { return EvalDateTruncConstUnitColOnGpu(state, fn, group_lu[g], mv, fn.return_type, site, pr); },
        out_col);
}

bool EvalConstTimeBucketColsOnGpu(ExecRuntimeState &state, const BoundFunctionExpression &orig_fn,
                                  const interval_t &iv, const DeviceColumn &src_col,
                                  const DeviceColumn *origin_col_or_null, const interval_t *offset_iv_or_null,
                                  const std::string *tz_str_or_null, ExprLoweringSite site, DeviceColumn &out_col) {
    ValidateTimeBucketIntervalOrThrow(iv);
    if (tz_str_or_null != nullptr) {
        if (src_col.logical_type.id() != LogicalTypeId::TIMESTAMP_TZ) return false;
        if (tz_str_or_null->empty() || tz_str_or_null->find('\0') != std::string::npos)
            throw InvalidInputException("Invalid timezone string for time_bucket");
        return EvalTimezonePartOnGpu(state, src_col, *tz_str_or_null, orig_fn.return_type,
            [&](const DeviceColumn &loc, DeviceColumn &res) { return EvalConstTimeBucketColsOnGpu(state, orig_fn, iv, loc, nullptr, nullptr, nullptr, site, res); },
            out_col);
    }
    vector<unique_ptr<Expression>> ch;
    ch.push_back(make_uniq<BoundConstantExpression>(Value::INTERVAL(iv)));
    ch.push_back(make_uniq<BoundReferenceExpression>(src_col.logical_type, 0u));
    std::vector<const DeviceColumn *> ptrs(1u, &src_col);
    if (offset_iv_or_null != nullptr) ch.push_back(make_uniq<BoundConstantExpression>(Value::INTERVAL(*offset_iv_or_null)));
    else if (origin_col_or_null != nullptr) { ch.push_back(make_uniq<BoundReferenceExpression>(origin_col_or_null->logical_type, 1u)); ptrs.push_back(origin_col_or_null); }
    return RunSynthTemporalFnOnGpu(state, orig_fn, src_col.logical_type, std::move(ch), ptrs, site, out_col);
}

bool EvalTimeBucketOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                         ExprLoweringSite site, DeviceColumn &out_col) {
    if ((fn.children.size() != 2u && fn.children.size() != 3u) || !fn.children[0] || !fn.children[1]) return false;
    const LogicalTypeId sid = fn.children[1]->return_type.id();
    if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP && sid != LogicalTypeId::TIMESTAMP_TZ) ||
        fn.return_type.id() != sid || fn.children[0]->return_type.id() != LogicalTypeId::INTERVAL) return false;
    const uint64_t n = input.row_count;
    if (n == 0ULL) { out_col = MakeEmptyColumnForType(fn.return_type, state.device_id); return true; }

    bool iv_null = false, off_null = false, tz_null = false; interval_t const_iv, const_off; std::string const_tz;
    const bool iv_const = expr_lower_detail::TryExtractConstInterval(*fn.children[0], iv_null, const_iv);
    const bool has_arg2 = (fn.children.size() == 3u && fn.children[2] != nullptr);
    const LogicalTypeId id2 = has_arg2 ? fn.children[2]->return_type.id() : LogicalTypeId::INVALID;
    const bool arg2_iv = has_arg2 && (id2 == LogicalTypeId::INTERVAL);
    const bool arg2_tz = has_arg2 && (id2 == LogicalTypeId::VARCHAR) && (sid == LogicalTypeId::TIMESTAMP_TZ);
    const bool arg2_orig = has_arg2 && (id2 == sid);
    if (has_arg2 && !arg2_iv && !arg2_tz && !arg2_orig) return false;

    const bool off_const = arg2_iv && expr_lower_detail::TryExtractConstInterval(*fn.children[2], off_null, const_off);
    const bool tz_const = arg2_tz && ExtractConstVarcharValue(*fn.children[2], tz_null, const_tz);
    if ((iv_const && iv_null) || (arg2_iv && off_const && off_null) || (arg2_tz && tz_const && tz_null)) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id); return true;
    }
    DeviceColumn src_col = EvaluateExprOnGpu(state, input, *fn.children[1], site), orig_col;
    const DeviceColumn *orig_ptr = nullptr;
    if (arg2_orig) { orig_col = EvaluateExprOnGpu(state, input, *fn.children[2], site); orig_ptr = &orig_col; }
    if (iv_const && (!arg2_iv || off_const) && (!arg2_tz || tz_const))
        return EvalConstTimeBucketColsOnGpu(state, fn, const_iv, src_col, orig_ptr, arg2_iv ? &const_off : nullptr, arg2_tz ? &const_tz : nullptr, site, out_col);

    DeviceColumn src_nn = BuildActiveValMaskOnGpu(state, input, src_col);
    std::vector<DeviceColumn> dyn_keys;
    auto push_dyn_key = [&](const Expression &e, const LogicalType &lt) -> int {
        DeviceColumn col = EvaluateExprOnGpu(state, input, e, site);
        int idx = static_cast<int>(dyn_keys.size());
        dyn_keys.push_back(expr_eval_detail::EvalCaseWhenVmOp(state, src_nn, col, MakeAllNullColumnOnGpu(lt, n, state.device_id), lt));
        return idx;
    };
    const int idx_iv = !iv_const ? push_dyn_key(*fn.children[0], LogicalType::INTERVAL) : -1;
    const int idx_off = (arg2_iv && !off_const) ? push_dyn_key(*fn.children[2], LogicalType::INTERVAL) : -1;
    const int idx_tz = (arg2_tz && !tz_const) ? push_dyn_key(*fn.children[2], LogicalType::VARCHAR) : -1;

    DeviceColumn dense_gid; std::vector<DeviceColumn> uniq_keys; uint64_t num_groups = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, dyn_keys, n, dense_gid, uniq_keys, num_groups)) return false;
    std::vector<interval_t> g_ivs(static_cast<size_t>(num_groups), const_iv), g_offs(static_cast<size_t>(num_groups), const_off);
    std::vector<std::string> g_tzs(static_cast<size_t>(num_groups), const_tz);
    std::vector<bool> g_valid(static_cast<size_t>(num_groups), true);
    if (idx_iv >= 0) DownloadDistinctGroupValues<interval_t>(state, uniq_keys[static_cast<size_t>(idx_iv)], LogicalType::INTERVAL, num_groups, g_valid, [&](size_t g, const interval_t &v) { g_ivs[g] = v; });
    if (idx_off >= 0) DownloadDistinctGroupValues<interval_t>(state, uniq_keys[static_cast<size_t>(idx_off)], LogicalType::INTERVAL, num_groups, g_valid, [&](size_t g, const interval_t &v) { g_offs[g] = v; });
    if (idx_tz >= 0) DownloadDistinctGroupValues<string_t>(state, uniq_keys[static_cast<size_t>(idx_tz)], LogicalType::VARCHAR, num_groups, g_valid, [&](size_t g, const string_t &v) { g_tzs[g] = v.GetString(); });
    return EvalGroupedTemporalMergeOnGpu(state, src_col, dense_gid, num_groups, g_valid, fn.return_type,
        [&](size_t g, const DeviceColumn &ms, DeviceColumn &pr) {
            return EvalConstTimeBucketColsOnGpu(state, fn, g_ivs[g], ms, orig_ptr, arg2_iv ? &g_offs[g] : nullptr, arg2_tz ? &g_tzs[g] : nullptr, site, pr);
        }, out_col);
}

std::string NormalizeTimeTzUnit(const std::string &raw) {
    const std::string lu = StringUtil::Lower(raw);
    if (lu == "hours") return "hour";
    if (lu == "minutes") return "minute";
    if (lu == "seconds") return "second";
    if (lu == "msecs" || lu == "msec") return "millisecond";
    if (lu == "usecs" || lu == "usec") return "microsecond";
    return lu;
}

bool EvalTimeTzOrTstzUnitOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                               const std::string &lname, ExprLoweringSite site, DeviceColumn &out_col,
                               const CompiledExprNode *node_opt = nullptr) {
    if (fn.return_type.IsNested()) return false;
    std::string unit; const Expression *src_e = nullptr; size_t src_idx = 0u;
    if (fn.children.size() == 1u && fn.children[0]) { unit = NormalizeTimeTzUnit(lname); src_e = fn.children[0].get(); }
    else if ((lname == "extract" || lname == "date_part" || lname == "datepart") && fn.children.size() == 2u &&
             fn.children[0] && fn.children[1] && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool un = false; std::string us;
        if (!ExtractConstVarcharValue(*fn.children[0], un, us)) return false;
        if (un) {
            if (fn.children[1]->return_type.id() == LogicalTypeId::TIME_TZ) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
            return false;
        }
        unit = NormalizeTimeTzUnit(us); src_e = fn.children[1].get(); src_idx = 1u;
    } else return false;
    const CompiledExprNode *src_cc = node_opt ? GetChildCompiled(*node_opt, src_idx, *src_e) : nullptr;
    const LogicalTypeId sid = src_e->return_type.id();
    if (sid == LogicalTypeId::TIMESTAMP_TZ && (unit == "timezone" || unit == "timezone_hour" || unit == "timezone_minute")) {
        if (input.has_filter_bitmask && !input.filter_bitmask.Empty() && input.row_count > 0ULL) {
            DeviceBuffer owned_ids; const uint32_t *ids_ptr = nullptr; uint64_t surv = input.row_count;
            if (expr_eval_detail::ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr, surv) && surv < input.row_count) {
                if (surv == 0ULL) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
                DeviceTable sub; sub.row_count = surv; sub.device_id = state.device_id; sub.bindings = input.bindings;
                sub.columns.reserve(input.columns.size());
                for (size_t ci = 0u; ci < input.columns.size(); ++ci)
                    sub.columns.push_back(GatherColumn(input.columns[ci], reinterpret_cast<const int32_t *>(ids_ptr), surv, false, state.device_id));
                state.RecordKernelLaunch(1ULL); owned_ids.Reset();
                DeviceColumn sub_out;
                if (!EvalTimeTzOrTstzUnitOnGpu(state, sub, fn, lname, site, sub_out, node_opt)) return false;
                out_col = expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(state, sub_out, input.filter_bitmask, input.row_count); return true;
            }
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *src_e, site, src_cc), safe_src, local_ts;
        const int64_t kMaxInf = std::numeric_limits<int64_t>::max(), kMinInf = -kMaxInf, kShiftUs = 3LL * 86400000000LL;
        {
            ExprProgBuilder sb(1u, TENZZA_DTYPE_I64);
            sb.Col(0, 0, TENZZA_DTYPE_I64); sb.ConstI64(1, TENZZA_DTYPE_I64, kMaxInf); sb.ConstI64(2, TENZZA_DTYPE_I64, kMinInf);
            sb.Emit(TENZZA_EOP_EQUAL, 3, 0, 1, 0, TENZZA_DTYPE_BOOL); sb.Emit(TENZZA_EOP_EQUAL, 4, 0, 2, 0, TENZZA_DTYPE_BOOL);
            sb.Emit(TENZZA_EOP_OR, 5, 3, 4, 0, TENZZA_DTYPE_BOOL); sb.ConstI64(6, TENZZA_DTYPE_I64, 0LL);
            sb.Emit(TENZZA_EOP_CASE_WHEN, 7, 5, 6, 0, TENZZA_DTYPE_I64);
            sb.ConstI64(8, TENZZA_DTYPE_I64, kMaxInf - kShiftUs); sb.ConstI64(9, TENZZA_DTYPE_I64, kMinInf + kShiftUs); sb.ConstI64(10, TENZZA_DTYPE_I64, kShiftUs);
            sb.Emit(TENZZA_EOP_GREATER_THAN, 11, 7, 8, 0, TENZZA_DTYPE_BOOL); sb.Emit(TENZZA_EOP_SUBTRACT, 12, 7, 10, 0, TENZZA_DTYPE_I64);
            sb.Emit(TENZZA_EOP_CASE_WHEN, 13, 11, 12, 7, TENZZA_DTYPE_I64); sb.Emit(TENZZA_EOP_LESS_THAN, 14, 13, 9, 0, TENZZA_DTYPE_BOOL);
            sb.Emit(TENZZA_EOP_ADD, 15, 13, 10, 0, TENZZA_DTYPE_I64); sb.Emit(TENZZA_EOP_CASE_WHEN, 16, 14, 15, 13, TENZZA_DTYPE_I64);
            safe_src = RunCompiledProgramOnGpu(state, sb.prog, {&src}, LogicalType::TIMESTAMP_TZ);
        }
        if (!dyn_dispatch::EvalExtendedCastOnGpu(state, input, safe_src, LogicalType::TIMESTAMP, false, local_ts)) return false;
        ExprProgBuilder b(3u, TENZZA_DTYPE_I64);
        b.Col(0, 0, TENZZA_DTYPE_I64); b.Col(1, 1, TENZZA_DTYPE_I64); b.Col(2, 2, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, kMaxInf); b.ConstI64(4, TENZZA_DTYPE_I64, kMinInf);
        b.Emit(TENZZA_EOP_EQUAL, 5, 0, 3, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_EQUAL, 6, 0, 4, 0, TENZZA_DTYPE_BOOL);
        b.Emit(TENZZA_EOP_OR, 7, 5, 6, 0, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_SUBTRACT, 8, 2, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(9, TENZZA_DTYPE_I64, 1000000LL); b.Emit(TENZZA_EOP_DIVIDE, 10, 8, 9, 0, TENZZA_DTYPE_I64);
        uint8_t val_reg = 10u;
        if (unit == "timezone_hour") { b.ConstI64(11, TENZZA_DTYPE_I64, 3600LL); b.Emit(TENZZA_EOP_DIVIDE, 12, 10, 11, 0, TENZZA_DTYPE_I64); val_reg = 12u; }
        else if (unit == "timezone_minute") {
            b.ConstI64(11, TENZZA_DTYPE_I64, 3600LL); b.Emit(TENZZA_EOP_MOD, 12, 10, 11, 0, TENZZA_DTYPE_I64);
            b.ConstI64(13, TENZZA_DTYPE_I64, 60LL); b.Emit(TENZZA_EOP_DIVIDE, 14, 12, 13, 0, TENZZA_DTYPE_I64); val_reg = 14u;
        }
        const uint8_t nreg = static_cast<uint8_t>(val_reg + 1u), oreg = static_cast<uint8_t>(val_reg + 2u);
        b.ConstI64(nreg, TENZZA_DTYPE_I64, 0LL, TENZZA_EXPR_INSTR_FLAG_CONST_NULL); b.Emit(TENZZA_EOP_CASE_WHEN, oreg, 7, nreg, val_reg, TENZZA_DTYPE_I64);
        DeviceColumn res = RunCompiledProgramOnGpu(state, b.prog, {&src, &safe_src, &local_ts}, LogicalType::BIGINT);
        out_col = (fn.return_type == LogicalType::BIGINT) ? std::move(res) : CastColumnOnGpu(state, res, fn.return_type); return true;
    }
    if (sid != LogicalTypeId::TIME_TZ) return false;
    const bool is_tz = (unit == "timezone" || unit == "timezone_hour" || unit == "timezone_minute");
    const bool is_time = (unit == "hour" || unit == "minute" || unit == "second" || unit == "millisecond" ||
                          unit == "milliseconds" || unit == "microsecond" || unit == "microseconds" || unit == "epoch");
    if (!is_tz && !is_time) return false;
    DeviceColumn src = EvaluateExprOnGpu(state, input, *src_e, site, src_cc);
    if (unit == "epoch") {
        ExprProgBuilder b(1u, TENZZA_DTYPE_F64);
        b.Col(0, 0, TENZZA_DTYPE_I64); b.ConstI64(1, TENZZA_DTYPE_I64, 24LL); b.Emit(TENZZA_EOP_BIT_SHR, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, 0xFFFFFFFFFFLL); b.Emit(TENZZA_EOP_BIT_AND, 4, 2, 3, 0, TENZZA_DTYPE_I64);
        b.Emit(TENZZA_EOP_CAST, 5, 4, 0, 0, TENZZA_DTYPE_F64); b.ConstF64(6, 1000000.0); b.Emit(TENZZA_EOP_DIVIDE, 7, 5, 6, 0, TENZZA_DTYPE_F64);
        DeviceColumn res = RunCompiledProgramOnGpu(state, b.prog, {&src}, LogicalType::DOUBLE);
        out_col = (fn.return_type == LogicalType::DOUBLE) ? std::move(res) : CastColumnOnGpu(state, res, fn.return_type); return true;
    }
    ExprProgBuilder b(1u, TENZZA_DTYPE_I64); b.Col(0, 0, TENZZA_DTYPE_I64);
    if (is_tz) {
        b.ConstI64(1, TENZZA_DTYPE_I64, 0xFFFFFFLL); b.Emit(TENZZA_EOP_BIT_AND, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, 57599LL); b.Emit(TENZZA_EOP_SUBTRACT, 4, 3, 2, 0, TENZZA_DTYPE_I64);
        if (unit == "timezone_hour") { b.ConstI64(5, TENZZA_DTYPE_I64, 3600LL); b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64); }
        else if (unit == "timezone_minute") {
            b.ConstI64(5, TENZZA_DTYPE_I64, 3600LL); b.Emit(TENZZA_EOP_MOD, 6, 4, 5, 0, TENZZA_DTYPE_I64);
            b.ConstI64(7, TENZZA_DTYPE_I64, 60LL); b.Emit(TENZZA_EOP_DIVIDE, 8, 6, 7, 0, TENZZA_DTYPE_I64);
        }
    } else {
        b.ConstI64(1, TENZZA_DTYPE_I64, 24LL); b.Emit(TENZZA_EOP_BIT_SHR, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, 0xFFFFFFFFFFLL); b.Emit(TENZZA_EOP_BIT_AND, 4, 2, 3, 0, TENZZA_DTYPE_I64);
        if (unit == "hour") { b.ConstI64(5, TENZZA_DTYPE_I64, 3600000000LL); b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64); }
        else if (unit == "minute") { b.ConstI64(5, TENZZA_DTYPE_I64, 60000000LL); b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64); b.ConstI64(7, TENZZA_DTYPE_I64, 60LL); b.Emit(TENZZA_EOP_MOD, 8, 6, 7, 0, TENZZA_DTYPE_I64); }
        else if (unit == "second") { b.ConstI64(5, TENZZA_DTYPE_I64, 1000000LL); b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64); b.ConstI64(7, TENZZA_DTYPE_I64, 60LL); b.Emit(TENZZA_EOP_MOD, 8, 6, 7, 0, TENZZA_DTYPE_I64); }
        else if (unit == "millisecond" || unit == "milliseconds") { b.ConstI64(5, TENZZA_DTYPE_I64, 1000LL); b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64); b.ConstI64(7, TENZZA_DTYPE_I64, 60000LL); b.Emit(TENZZA_EOP_MOD, 8, 6, 7, 0, TENZZA_DTYPE_I64); }
        else { b.ConstI64(5, TENZZA_DTYPE_I64, 60000000LL); b.Emit(TENZZA_EOP_MOD, 6, 4, 5, 0, TENZZA_DTYPE_I64); }
    }
    DeviceColumn res = RunCompiledProgramOnGpu(state, b.prog, {&src}, LogicalType::BIGINT);
    out_col = (fn.return_type == LogicalType::BIGINT) ? std::move(res) : CastColumnOnGpu(state, res, fn.return_type); return true;
}

} // namespace

bool EvalKeyEncodedTemporalExtOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                                    const std::string &lname, ExprLoweringSite site, DeviceColumn &out_col, const CompiledExprNode &node) {
    if ((lname == "-" || lname == "negate") && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL && fn.return_type.id() == LogicalTypeId::INTERVAL) {
        vector<unique_ptr<Expression>> ch; interval_t zero_iv = {0, 0, 0LL};
        ch.push_back(make_uniq<BoundConstantExpression>(Value::INTERVAL(zero_iv))); ch.push_back(fn.children[0]->Copy());
        BoundFunctionExpression synth(fn.return_type, fn.function, std::move(ch), nullptr, true);
        return EvalExtendedTemporalFunctionOnGpu(state, input, synth, "-", site, out_col);
    }
    if ((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        (fn.return_type.id() == LogicalTypeId::TIME || fn.return_type.id() == LogicalTypeId::TIME_TZ)) {
        const LogicalTypeId rid = fn.return_type.id(), id0 = fn.children[0]->return_type.id(), id1 = fn.children[1]->return_type.id();
        const Expression *te = nullptr, *ive = nullptr; size_t ti = 0u, ivi = 1u;
        if (id0 == rid && id1 == LogicalTypeId::INTERVAL) { te = fn.children[0].get(); ive = fn.children[1].get(); }
        else if (lname == "+" && id0 == LogicalTypeId::INTERVAL && id1 == rid) { te = fn.children[1].get(); ive = fn.children[0].get(); ti = 1u; ivi = 0u; }
        if (te && ive) {
            DeviceColumn tcol = EvaluateExprOnGpu(state, input, *te, site, GetChildCompiled(node, ti, *te));
            DeviceColumn iv_us = UnpackIntervalMicrosOnGpu(state, EvaluateExprOnGpu(state, input, *ive, site, GetChildCompiled(node, ivi, *ive)));
            ExprProgBuilder b(2u, TENZZA_DTYPE_I64);
            b.Col(0, 0, TENZZA_DTYPE_I64); b.Col(1, 1, TENZZA_DTYPE_I64); b.ConstI64(2, TENZZA_DTYPE_I64, 86400000000LL);
            uint8_t tus_reg = 0u;
            if (rid == LogicalTypeId::TIME_TZ) {
                b.ConstI64(3, TENZZA_DTYPE_I64, 24LL); b.Emit(TENZZA_EOP_BIT_SHR, 4, 0, 3, 0, TENZZA_DTYPE_I64);
                b.ConstI64(5, TENZZA_DTYPE_I64, 0xFFFFFFFFFFLL); b.Emit(TENZZA_EOP_BIT_AND, 6, 4, 5, 0, TENZZA_DTYPE_I64); tus_reg = 6u;
            }
            b.Emit(TENZZA_EOP_MOD, 7, tus_reg, 2, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_MOD, 8, 1, 2, 0, TENZZA_DTYPE_I64);
            b.Emit(lname == "+" ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT, 9, 7, 8, 0, TENZZA_DTYPE_I64);
            b.Emit(TENZZA_EOP_ADD, 10, 9, 2, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_MOD, 11, 10, 2, 0, TENZZA_DTYPE_I64);
            if (rid == LogicalTypeId::TIME_TZ) {
                b.Emit(TENZZA_EOP_BIT_SHL, 12, 11, 3, 0, TENZZA_DTYPE_I64); b.ConstI64(13, TENZZA_DTYPE_I64, 0xFFFFFFLL);
                b.Emit(TENZZA_EOP_BIT_AND, 14, 0, 13, 0, TENZZA_DTYPE_I64); b.Emit(TENZZA_EOP_BIT_OR, 15, 12, 14, 0, TENZZA_DTYPE_I64);
            }
            out_col = RunCompiledProgramOnGpu(state, b.prog, {&tcol, &iv_us}, fn.return_type); return true;
        }
    }
    return EvalTimeTzOrTstzUnitOnGpu(state, input, fn, lname, site, out_col, &node);
}

bool EvalExtendedTemporalFunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                       const BoundFunctionExpression &fn, const std::string &lname,
                                       ExprLoweringSite site, DeviceColumn &out_col,
                                       const CompiledExprNode *compiled_opt) {
    const CompiledExprNode *cn = dyn_dispatch::ResolveCompiledExprNode(state, fn, compiled_opt);
    if (cn && cn->kind != ExprOpDispatchKind::Unset && cn->kind != ExprOpDispatchKind::TemporalExt) return false;
    const std::string &cname = (cn && !cn->canonical_name.empty()) ? cn->canonical_name : lname;
    if (!IsTemporalExtractOrTruncFuncName(cname, fn.children.size())) return false;

    if ((cname == "date_trunc" || cname == "datetrunc") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && IsDateTruncTemporalArgId(fn.children[1]->return_type.id()) &&
        EvalDateTruncOnGpu(state, input, fn, site, out_col)) return true;

    if (cname == "time_bucket") return EvalTimeBucketOnGpu(state, input, fn, site, out_col);

    if (cname == "+" || cname == "-") {
        if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
        const LogicalTypeId lid = fn.children[0]->return_type.id(), rid = fn.children[1]->return_type.id(), ret_id = fn.return_type.id();
        if (lid == LogicalTypeId::INTERVAL && rid == LogicalTypeId::INTERVAL && ret_id == LogicalTypeId::INTERVAL) {
            out_col = EvalIntervalAddSubOnGpu(state, EvaluateExprOnGpu(state, input, *fn.children[0], site),
                                              EvaluateExprOnGpu(state, input, *fn.children[1], site), cname == "+");
            return true;
        }
        if (cname == "+" && ret_id == LogicalTypeId::TIMESTAMP_TZ &&
            ((lid == LogicalTypeId::DATE && rid == LogicalTypeId::TIME_TZ) || (lid == LogicalTypeId::TIME_TZ && rid == LogicalTypeId::DATE))) {
            const Expression &de = (lid == LogicalTypeId::DATE) ? *fn.children[0] : *fn.children[1];
            const Expression &te = (lid == LogicalTypeId::TIME_TZ) ? *fn.children[0] : *fn.children[1];
            out_col = EvalDatePlusTimeTzOnGpu(state, EvaluateExprOnGpu(state, input, de, site), EvaluateExprOnGpu(state, input, te, site));
            return true;
        }
        if (!IsSupportedExtendedTemporalAddSubExpr(fn, cname)) return false;
    }

    vector<unique_ptr<Expression>> synth_ch; std::vector<DeviceColumn> eval_cols;
    synth_ch.reserve(fn.children.size()); eval_cols.reserve(fn.children.size());
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        const Expression &child = *fn.children[i];
        bool invalid_const = false;
        const bool keep_const = ShouldKeepConstTemporalChild(fn, cname, i, invalid_const);
        if (invalid_const) return false;
        if (keep_const) synth_ch.push_back(child.Copy());
        else {
            const idx_t ref_idx = static_cast<idx_t>(eval_cols.size());
            eval_cols.push_back(EvaluateExprOnGpu(state, input, child, site));
            synth_ch.push_back(make_uniq<BoundReferenceExpression>(child.return_type, ref_idx));
        }
    }
    std::vector<const DeviceColumn *> ptrs; ptrs.reserve(eval_cols.size());
    for (size_t i = 0u; i < eval_cols.size(); ++i) ptrs.push_back(&eval_cols[i]);
    return RunSynthTemporalFnOnGpu(state, fn, fn.return_type, std::move(synth_ch), ptrs, site, out_col);
}

} // namespace tenzza
} // namespace duckdb
