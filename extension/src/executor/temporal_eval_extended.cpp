// SPDX-License-Identifier: Apache-2.0
// Extended temporal expression validation and recursive GPU evaluation helpers.
// Strict -std=c++11.

#include "executor/temporal_eval_extended.hpp"

#include "abi/m6_longtail_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "planner/temporal_key.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <cstring>
#include <limits>

namespace duckdb {
namespace tenzza {

namespace {

using fused_stage_op::ExprProgBuilder;

bool IsTemporalExtractOrTruncFuncName(const std::string &lname, size_t arity) {
    if (arity == 1u) {
        const std::string nu = expr_lower_detail::NormalizeDatePartUnit(lname);
        static const char *const kUnits[] = {
            "year", "quarter", "month", "day", "hour", "minute", "second", "millisecond",
            "microsecond", "dow", "isodow", "doy", "week", "isoyear", "yearweek", "decade",
            "century", "millennium", "epoch", "julian", "era"};
        if (lname == "last_day") return true;
        for (size_t i = 0u; i < sizeof(kUnits) / sizeof(kUnits[0]); ++i) {
            if (nu == kUnits[i]) return true;
        }
        return false;
    }
    if (arity == 2u) {
        return lname == "date_part" || lname == "datepart" || lname == "extract" ||
               lname == "date_trunc" || lname == "datetrunc" || lname == "time_bucket" ||
               lname == "+" || lname == "-";
    }
    return arity == 3u && (lname == "date_diff" || lname == "datediff" || lname == "time_bucket");
}

bool IsDateTruncTemporalRetId(LogicalTypeId id) {
    return id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ || id == LogicalTypeId::TIMESTAMP_SEC ||
           id == LogicalTypeId::TIMESTAMP_MS || id == LogicalTypeId::TIMESTAMP_NS;
}

bool IsDateTruncTemporalArgId(LogicalTypeId id) {
    return IsDateTruncTemporalRetId(id) || id == LogicalTypeId::INTERVAL;
}

bool IsSubSecDateTruncUnit(const std::string &lu) {
    return lu == "microsecond" || lu == "millisecond";
}

bool IsSubDayDateTruncUnit(const std::string &lu) {
    return lu == "second" || lu == "epoch" || lu == "minute" || lu == "hour";
}

bool IsCalendarDateTruncUnit(const std::string &lu) {
    static const char *const kCal[] = {
        "day", "dow", "isodow", "doy", "julian", "week", "yearweek", "month", "quarter", "year",
        "isoyear", "decade", "century", "millennium"};
    for (size_t i = 0u; i < sizeof(kCal) / sizeof(kCal[0]); ++i) {
        if (lu == kCal[i]) return true;
    }
    return false;
}

bool IsSupportedDateTruncUnit(const std::string &lu) {
    return IsSubSecDateTruncUnit(lu) || IsSubDayDateTruncUnit(lu) || IsCalendarDateTruncUnit(lu);
}

void ValidateTimeBucketIntervalOrThrow(const interval_t &iv) {
    if (iv.months != 0 && (iv.days != 0 || iv.micros != 0)) {
        throw InvalidInputException("Month intervals cannot have day or time component");
    }
    int64_t bucket_us = 0LL;
    const bool is_micros =
        (iv.months == 0 && expr_lower_detail::TryIntervalFixedMicros(iv.days, iv.micros, bucket_us) &&
         bucket_us > 0LL);
    if (!is_micros && !(iv.months > 0 && iv.days == 0 && iv.micros == 0)) {
        throw InvalidInputException("Period must be greater than 0");
    }
}

DeviceColumn MakeEmptyColumnForType(const LogicalType &type, int32_t device_id) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(type, dt)) dt = TENZZA_DTYPE_I64;
    return AllocateDeviceColumn(type, dt, 0ULL, 0ULL, false, device_id);
}

bool TryRunSynthTemporalFnOnGpu(ExecRuntimeState &state, const BoundFunctionExpression &orig_fn,
                                const LogicalType &out_type,
                                vector<unique_ptr<Expression>> &&children,
                                const std::vector<const DeviceColumn *> &ref_cols,
                                ExprLoweringSite site, DeviceColumn &out_col) {
    unique_ptr<FunctionData> bind_copy = orig_fn.bind_info ? orig_fn.bind_info->Copy() : nullptr;
    BoundFunctionExpression synth_fn(out_type, orig_fn.function, std::move(children),
                                     std::move(bind_copy), orig_fn.is_operator);
    ExprLoweringOptions opts;
    opts.site = site;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(synth_fn, opts);
    if (!lowered.ok || !lowered.string_ops.empty()) return false;
    std::vector<const DeviceColumn *> ptrs;
    ptrs.reserve(lowered.inputs.size());
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        if (!lowered.inputs[i].is_bound_ref || lowered.inputs[i].ref_index >= ref_cols.size()) {
            return false;
        }
        ptrs.push_back(ref_cols[lowered.inputs[i].ref_index]);
    }
    out_col = RunCompiledProgramOnGpu(state, lowered.program, ptrs, out_type);
    return true;
}

template <typename T, typename AssignFn>
void DownloadDistinctGroupValues(ExecRuntimeState &state, const DeviceColumn &uniq_col,
                                 const LogicalType &ltype, uint64_t num_groups,
                                 std::vector<bool> &g_valid, AssignFn assign_fn) {
    HostColumnSlab slab;
    DownloadColumnSlabToHost(uniq_col, 0ULL, num_groups, state.device_id, slab);
    Vector v(ltype, static_cast<idx_t>(num_groups));
    CopyHostSlabToVector(slab, 0ULL, num_groups, v);
    UnifiedVectorFormat vd;
    v.ToUnifiedFormat(static_cast<idx_t>(num_groups), vd);
    const T *p = UnifiedVectorFormat::GetData<T>(vd);
    for (uint64_t g = 0ULL; g < num_groups; ++g) {
        const idx_t s = vd.sel->get_index(static_cast<idx_t>(g));
        if (!vd.validity.RowIsValid(s)) g_valid[static_cast<size_t>(g)] = false;
        else assign_fn(static_cast<size_t>(g), p[s]);
    }
}

void UnpackIntervalFieldsOnGpu(ExecRuntimeState &state, const DeviceColumn &iv_in,
                               DeviceColumn &months_out, DeviceColumn &days_out,
                               DeviceColumn &micros_out) {
    DeviceColumn iv = ShareColumn(iv_in);
    EnsureFlatOnGpu(iv, state.device_id);
    const uint64_t n = iv.row_count;
    if (n == 0ULL) {
        months_out = MakeEmptyColumnForType(LogicalType::BIGINT, state.device_id);
        days_out = MakeEmptyColumnForType(LogicalType::BIGINT, state.device_id);
        micros_out = MakeEmptyColumnForType(LogicalType::BIGINT, state.device_id);
        return;
    }

    DeviceColumn flat_i64;
    flat_i64.logical_type = LogicalType::BIGINT;
    flat_i64.dtype = TENZZA_DTYPE_I64;
    flat_i64.row_count = n * 2ULL;
    flat_i64.byte_count = n * 2ULL * sizeof(int64_t);
    flat_i64.device_id = state.device_id;
    flat_i64.data = iv.data.Share();

    DeviceColumn arange =
        AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    arange.data = MakeArangeI32OnGpu(0LL, n, state.device_id);
    DeviceColumn c2 = MakeConstantColumnOnGpu(Value::INTEGER(2), LogicalType::INTEGER, n, state.device_id);
    DeviceColumn c1 = MakeConstantColumnOnGpu(Value::INTEGER(1), LogicalType::INTEGER, n, state.device_id);
    DeviceColumn even_ids = expr_eval_detail::EvalBinaryVmOp(
        state, TENZZA_EOP_MULTIPLY, arange, c2, LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn odd_ids = expr_eval_detail::EvalBinaryVmOp(
        state, TENZZA_EOP_ADD, even_ids, c1, LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn lo_col = GatherColumn(flat_i64, even_ids.data.As<int32_t>(), n, false, state.device_id);
    DeviceColumn hi_col = GatherColumn(flat_i64, odd_ids.data.As<int32_t>(), n, false, state.device_id);
    if (iv.has_nulls && !iv.valid_bits.Empty()) {
        lo_col.has_nulls = hi_col.has_nulls = true;
        lo_col.valid_bits = iv.valid_bits.Share();
        hi_col.valid_bits = iv.valid_bits.Share();
    }

    {
        ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
        b.Col(0, 0, TENZZA_DTYPE_I64);
        b.ConstI64(1, TENZZA_DTYPE_I64, std::numeric_limits<int64_t>::min());
        b.Emit(TENZZA_EOP_BIT_XOR, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        micros_out = RunCompiledProgramOnGpu(state, b.prog, {&lo_col}, LogicalType::BIGINT);
    }
    {
        ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
        b.Col(0, 0, TENZZA_DTYPE_I64);
        b.ConstI64(1, TENZZA_DTYPE_I64, 0xFFFFFFFFLL);
        b.Emit(TENZZA_EOP_BIT_AND, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, 2147483648LL);
        b.Emit(TENZZA_EOP_SUBTRACT, 4, 2, 3, 0, TENZZA_DTYPE_I64);
        days_out = RunCompiledProgramOnGpu(state, b.prog, {&hi_col}, LogicalType::BIGINT);
    }
    {
        ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
        b.Col(0, 0, TENZZA_DTYPE_I64);
        b.ConstI64(1, TENZZA_DTYPE_I64, 0xFFFFFFFFLL);
        b.Emit(TENZZA_EOP_BIT_AND, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        b.Emit(TENZZA_EOP_SUBTRACT, 3, 0, 2, 0, TENZZA_DTYPE_I64);
        b.ConstI64(4, TENZZA_DTYPE_I64, 32LL);
        b.Emit(TENZZA_EOP_BIT_SHR, 5, 3, 4, 0, TENZZA_DTYPE_I64);
        months_out = RunCompiledProgramOnGpu(state, b.prog, {&hi_col}, LogicalType::BIGINT);
    }
}

DeviceColumn PackIntervalFieldsOnGpu(ExecRuntimeState &state, const DeviceColumn &months_col,
                                     const DeviceColumn &days_col, const DeviceColumn &micros_col) {
    if (months_col.row_count == 0ULL) {
        return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    }
    ExprProgBuilder b(3u, TENZZA_DTYPE_I128, TENZZA_EXPR_PROG_FLAG_USES_INT128);
    b.Col(0, 0, TENZZA_DTYPE_I64);
    b.Col(1, 1, TENZZA_DTYPE_I64);
    b.Col(2, 2, TENZZA_DTYPE_I64);
    b.ConstI64(3, TENZZA_DTYPE_I64, 4294967296LL);
    b.Emit(TENZZA_EOP_MULTIPLY, 4, 0, 3, 0, TENZZA_DTYPE_I64);
    b.ConstI64(5, TENZZA_DTYPE_I64, 2147483648LL);
    b.Emit(TENZZA_EOP_ADD, 6, 1, 5, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_ADD, 7, 4, 6, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CAST, 8, 7, 0, 0, TENZZA_DTYPE_I128, 0u, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CONSTANT, 9, 0, 0, 0, TENZZA_DTYPE_I128, 0u, 0u, 0LL, 1ULL);
    b.Emit(TENZZA_EOP_MULTIPLY, 10, 8, 9, 0, TENZZA_DTYPE_I128);
    b.Emit(TENZZA_EOP_CAST, 11, 2, 0, 0, TENZZA_DTYPE_I128, 0u, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CONSTANT, 12, 0, 0, 0, TENZZA_DTYPE_I128, 0u, 0u,
           std::numeric_limits<int64_t>::min(), 0ULL);
    b.Emit(TENZZA_EOP_ADD, 13, 11, 12, 0, TENZZA_DTYPE_I128);
    b.Emit(TENZZA_EOP_ADD, 14, 10, 13, 0, TENZZA_DTYPE_I128);
    return RunCompiledProgramOnGpu(state, b.prog, {&months_col, &days_col, &micros_col},
                                   LogicalType::INTERVAL);
}

DeviceColumn TruncI64MultipleOnGpu(ExecRuntimeState &state, const DeviceColumn &col, int64_t div) {
    ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
    b.Col(0, 0, TENZZA_DTYPE_I64);
    b.ConstI64(1, TENZZA_DTYPE_I64, div);
    b.Emit(TENZZA_EOP_INT_DIV, 2, 0, 1, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_MULTIPLY, 3, 2, 1, 0, TENZZA_DTYPE_I64);
    return RunCompiledProgramOnGpu(state, b.prog, {&col}, LogicalType::BIGINT);
}

DeviceColumn EvalIntervalDateTruncOnGpu(ExecRuntimeState &state, const std::string &lu,
                                        const DeviceColumn &src_col) {
    if (lu == "era") throw NotImplementedException("Specifier type not implemented for DATETRUNC");
    if (!IsSupportedDateTruncUnit(lu)) {
        throw ConversionException("extract specifier \"%s\" not recognized", lu);
    }
    if (src_col.row_count == 0ULL) return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    if (lu == "microsecond") return ShareColumn(src_col);

    // Table-driven interval field truncation: >0 truncates to multiple, 0 zeroes, -1 keeps as-is.
    struct IvTruncRule { const char *unit; int64_t m_div; int64_t d_div; int64_t u_div; };
    static const IvTruncRule kRules[] = {
        {"millisecond", -1, -1, 1000LL},
        {"second",      -1, -1, 1000000LL},
        {"epoch",       -1, -1, 1000000LL},
        {"minute",      -1, -1, 60000000LL},
        {"hour",        -1, -1, 3600000000LL},
        {"day",         -1, -1, 0}, {"dow", -1, -1, 0}, {"isodow", -1, -1, 0},
        {"doy",         -1, -1, 0}, {"julian", -1, -1, 0},
        {"week",        -1, 7LL, 0}, {"yearweek", -1, 7LL, 0},
        {"month",       -1, 0, 0},
        {"quarter",     3LL, 0, 0},
        {"year",        12LL, 0, 0}, {"isoyear", 12LL, 0, 0},
        {"decade",      120LL, 0, 0},
        {"century",     1200LL, 0, 0},
        {"millennium",  12000LL, 0, 0},
    };
    DeviceColumn m_col, d_col, u_col;
    UnpackIntervalFieldsOnGpu(state, src_col, m_col, d_col, u_col);
    DeviceColumn zero_col = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT,
                                                    src_col.row_count, state.device_id);
    auto apply_div = [&](DeviceColumn &c, int64_t div) {
        if (div == 0) c = ShareColumn(zero_col);
        else if (div > 0) c = TruncI64MultipleOnGpu(state, c, div);
    };
    for (size_t i = 0u; i < sizeof(kRules) / sizeof(kRules[0]); ++i) {
        if (lu == kRules[i].unit) {
            apply_div(m_col, kRules[i].m_div);
            apply_div(d_col, kRules[i].d_div);
            apply_div(u_col, kRules[i].u_div);
            break;
        }
    }
    return PackIntervalFieldsOnGpu(state, m_col, d_col, u_col);
}

DeviceColumn EvalIntervalAddSubOnGpu(ExecRuntimeState &state, const DeviceColumn &lhs,
                                     const DeviceColumn &rhs, bool is_add) {
    if (lhs.row_count == 0ULL) return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    DeviceColumn lm, ld, lu, rm, rd, ru;
    UnpackIntervalFieldsOnGpu(state, lhs, lm, ld, lu);
    UnpackIntervalFieldsOnGpu(state, rhs, rm, rd, ru);
    const TenzzaExprOp op = is_add ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT;
    const uint8_t ov = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);

    DeviceColumn m32 = expr_eval_detail::EvalBinaryVmOp(
        state, op, CastColumnOnGpu(state, lm, LogicalType::INTEGER),
        CastColumnOnGpu(state, rm, LogicalType::INTEGER), LogicalType::INTEGER, TENZZA_DTYPE_I32, ov);
    DeviceColumn d32 = expr_eval_detail::EvalBinaryVmOp(
        state, op, CastColumnOnGpu(state, ld, LogicalType::INTEGER),
        CastColumnOnGpu(state, rd, LogicalType::INTEGER), LogicalType::INTEGER, TENZZA_DTYPE_I32, ov);
    DeviceColumn u64 = expr_eval_detail::EvalBinaryVmOp(
        state, op, lu, ru, LogicalType::BIGINT, TENZZA_DTYPE_I64, ov);
    return PackIntervalFieldsOnGpu(state, CastColumnOnGpu(state, m32, LogicalType::BIGINT),
                                   CastColumnOnGpu(state, d32, LogicalType::BIGINT), u64);
}

DeviceColumn EvalDatePlusTimeTzOnGpu(ExecRuntimeState &state, const DeviceColumn &date_col,
                                     const DeviceColumn &timetz_col) {
    if (date_col.row_count == 0ULL) {
        return MakeEmptyColumnForType(LogicalType::TIMESTAMP_TZ, state.device_id);
    }
    DeviceColumn date_ts = CastColumnOnGpu(state, date_col, LogicalType::TIMESTAMP);
    const uint8_t ov = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    ExprProgBuilder b(2u, TENZZA_DTYPE_I64);
    b.Col(0, 0, TENZZA_DTYPE_I64);
    b.Col(1, 1, TENZZA_DTYPE_I64);
    b.ConstI64(2, TENZZA_DTYPE_I64, 24LL);
    b.Emit(TENZZA_EOP_BIT_SHR, 3, 1, 2, 0, TENZZA_DTYPE_I64);
    b.ConstI64(4, TENZZA_DTYPE_I64, 0xFFFFFFLL);
    b.Emit(TENZZA_EOP_BIT_AND, 5, 1, 4, 0, TENZZA_DTYPE_I64);
    b.ConstI64(6, TENZZA_DTYPE_I64, 57599LL);
    b.Emit(TENZZA_EOP_SUBTRACT, 7, 6, 5, 0, TENZZA_DTYPE_I64);
    b.ConstI64(8, TENZZA_DTYPE_I64, 1000000LL);
    b.Emit(TENZZA_EOP_MULTIPLY, 9, 7, 8, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_SUBTRACT, 10, 3, 9, 0, TENZZA_DTYPE_I64);
    b.ConstI64(11, TENZZA_DTYPE_I64, std::numeric_limits<int64_t>::max());
    b.ConstI64(12, TENZZA_DTYPE_I64, -std::numeric_limits<int64_t>::max());
    b.Emit(TENZZA_EOP_EQUAL, 13, 0, 11, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_EQUAL, 14, 0, 12, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_OR, 15, 13, 14, 0, TENZZA_DTYPE_BOOL);
    b.ConstI64(16, TENZZA_DTYPE_I64, 0LL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 17, 15, 16, 0, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_ADD, 18, 17, 10, 0, TENZZA_DTYPE_I64, ov);
    b.Emit(TENZZA_EOP_IS_NOT_NULL, 19, 1, 0, 0, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 20, 15, 0, 18, TENZZA_DTYPE_I64);
    b.ConstI64(21, TENZZA_DTYPE_I64, 0LL, TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 22, 19, 20, 21, TENZZA_DTYPE_I64);
    return RunCompiledProgramOnGpu(state, b.prog, {&date_ts, &timetz_col}, LogicalType::TIMESTAMP_TZ);
}

bool TryGetSessionTzdbZone(ClientContext &client, std::string &zone_out) {
    Value setting;
    if (!client.TryGetCurrentSetting("TimeZone", setting) || setting.IsNull()) return false;
    const std::string zone = setting.GetValue<std::string>();
    if (zone.empty() || zone.size() > std::numeric_limits<uint32_t>::max() ||
        zone.find('\0') != std::string::npos) {
        return false;
    }
    if (client.TryGetCurrentSetting("Calendar", setting) && !setting.IsNull() &&
        StringUtil::Lower(setting.GetValue<std::string>()) != "gregorian") {
        return false;
    }
    if (!GetM6LongTailApi().eval_tzdb_zone || !GetPrimitivesApi().device_free) return false;
    zone_out = zone;
    return true;
}

bool EvalConstUnitDateTruncColOnGpu(ExecRuntimeState &state, const BoundFunctionExpression &orig_fn,
                                    const std::string &lu, const DeviceColumn &src_in,
                                    const LogicalType &out_type, ExprLoweringSite site,
                                    DeviceColumn &out_col) {
    if (src_in.logical_type.id() == LogicalTypeId::INTERVAL) {
        out_col = EvalIntervalDateTruncOnGpu(state, lu, src_in);
        return true;
    }
    if (lu == "era") throw NotImplementedException("Specifier type not implemented for DATETRUNC");
    if (!IsSupportedDateTruncUnit(lu)) {
        throw ConversionException("extract specifier \"%s\" not recognized", lu);
    }
    if (src_in.row_count == 0ULL) { out_col = MakeEmptyColumnForType(out_type, state.device_id); return true; }

    const LogicalTypeId sid = src_in.logical_type.id();
    if (sid == LogicalTypeId::TIMESTAMP_SEC || sid == LogicalTypeId::TIMESTAMP_MS ||
        sid == LogicalTypeId::TIMESTAMP_NS) {
        DeviceColumn as_ts = CastColumnOnGpu(state, src_in, LogicalType::TIMESTAMP);
        const LogicalType mid_out =
            (out_type.id() == LogicalTypeId::DATE) ? LogicalType::DATE : LogicalType::TIMESTAMP;
        DeviceColumn mid_res;
        if (!EvalConstUnitDateTruncColOnGpu(state, orig_fn, lu, as_ts, mid_out, site, mid_res)) {
            return false;
        }
        out_col = (mid_out.id() == out_type.id()) ? std::move(mid_res)
                                                  : CastColumnOnGpu(state, mid_res, out_type);
        return true;
    }
    if (sid == LogicalTypeId::TIMESTAMP_TZ && !IsSubSecDateTruncUnit(lu)) {
        std::string zone;
        DeviceColumn local_ts, trunc_local;
        if (!TryGetSessionTzdbZone(state.exec_ctx.client, zone) ||
            !dyn_dispatch::RunTzdbZoneEvalOnGpu(state, src_in, TENZZA_TZ_TO_LOCAL_TS, zone,
                                                LogicalType::TIMESTAMP, local_ts, 0, true) ||
            !EvalConstUnitDateTruncColOnGpu(state, orig_fn, lu, local_ts, LogicalType::TIMESTAMP,
                                            site, trunc_local) ||
            !dyn_dispatch::RunTzdbZoneEvalOnGpu(state, trunc_local, TENZZA_TZ_FROM_LOCAL_TS, zone,
                                                out_type, out_col, 0, true)) {
            return false;
        }
        state.RecordVariant("tzdb_zone", "expr");
        state.RecordKernelLaunch(2ULL);
        return true;
    }
    vector<unique_ptr<Expression>> ch;
    ch.push_back(make_uniq<BoundConstantExpression>(Value(lu)));
    ch.push_back(make_uniq<BoundReferenceExpression>(src_in.logical_type, 0u));
    return TryRunSynthTemporalFnOnGpu(state, orig_fn, out_type, std::move(ch), {&src_in}, site,
                                      out_col);
}

bool TryEvalDynamicUnitDateTruncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, ExprLoweringSite site,
                                      DeviceColumn &out_col) {
    const uint64_t n = input.row_count;
    if (n == 0ULL) { out_col = MakeEmptyColumnForType(fn.return_type, state.device_id); return true; }
    DeviceColumn unit_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    if (unit_col.logical_type.id() != LogicalTypeId::VARCHAR) return false;
    DeviceColumn val_nn = expr_eval_detail::EvalUnaryVmOp(
        state, TENZZA_EOP_IS_NOT_NULL, val_col, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    DeviceColumn active_unit = expr_eval_detail::EvalCaseWhenVmOp(
        state, val_nn, unit_col, MakeAllNullColumnOnGpu(LogicalType::VARCHAR, n, state.device_id),
        LogicalType::VARCHAR);

    std::vector<DeviceColumn> key_cols;
    key_cols.push_back(ShareColumn(active_unit));
    DeviceColumn dense_gid;
    std::vector<DeviceColumn> uniq_keys;
    uint64_t num_units = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, key_cols, n, dense_gid, uniq_keys, num_units)) return false;

    std::vector<bool> group_valid(static_cast<size_t>(num_units), true);
    std::vector<std::string> group_lu(static_cast<size_t>(num_units));
    DownloadDistinctGroupValues<string_t>(
        state, uniq_keys[0], LogicalType::VARCHAR, num_units, group_valid,
        [&](size_t g, const string_t &sv) {
            const std::string raw = sv.GetString();
            const std::string lu = expr_lower_detail::NormalizeDatePartUnit(raw);
            if (lu == "era") throw NotImplementedException("Specifier type not implemented for DATETRUNC");
            if (!IsSupportedDateTruncUnit(lu)) {
                throw ConversionException("extract specifier \"%s\" not recognized", raw);
            }
            group_lu[g] = lu;
        });

    DeviceColumn acc = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id);
    DeviceColumn null_val = MakeAllNullColumnOnGpu(val_col.logical_type, n, state.device_id);
    for (uint64_t g = 0ULL; g < num_units; ++g) {
        if (!group_valid[static_cast<size_t>(g)]) continue;
        DeviceColumn cg = MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(g)),
                                                  LogicalType::BIGINT, n, state.device_id);
        DeviceColumn match = expr_eval_detail::EvalBinaryVmOp(
            state, TENZZA_EOP_EQUAL, dense_gid, cg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        DeviceColumn masked_val = expr_eval_detail::EvalCaseWhenVmOp(
            state, match, val_col, null_val, val_col.logical_type);
        DeviceColumn part_res;
        if (!EvalConstUnitDateTruncColOnGpu(state, fn, group_lu[static_cast<size_t>(g)], masked_val,
                                            fn.return_type, site, part_res)) {
            return false;
        }
        acc = expr_eval_detail::EvalCaseWhenVmOp(state, match, part_res, acc, fn.return_type);
    }
    out_col = std::move(acc);
    return true;
}

bool EvalConstTimeBucketColsOnGpu(ExecRuntimeState &state, const BoundFunctionExpression &orig_fn,
                                  const interval_t &iv, const DeviceColumn &src_col,
                                  const DeviceColumn *origin_col_or_null,
                                  const interval_t *offset_iv_or_null,
                                  const std::string *tz_str_or_null, ExprLoweringSite site,
                                  DeviceColumn &out_col) {
    ValidateTimeBucketIntervalOrThrow(iv);
    if (tz_str_or_null != nullptr) {
        if (src_col.logical_type.id() != LogicalTypeId::TIMESTAMP_TZ) return false;
        if (tz_str_or_null->empty() || tz_str_or_null->find('\0') != std::string::npos) {
            throw InvalidInputException("Invalid timezone string for time_bucket");
        }
        DeviceColumn local_ts, local_bucket;
        if (!dyn_dispatch::RunTzdbZoneEvalOnGpu(state, src_col, TENZZA_TZ_TO_LOCAL_TS,
                                                *tz_str_or_null, LogicalType::TIMESTAMP, local_ts,
                                                0, true) ||
            !EvalConstTimeBucketColsOnGpu(state, orig_fn, iv, local_ts, nullptr, nullptr, nullptr,
                                          site, local_bucket) ||
            !dyn_dispatch::RunTzdbZoneEvalOnGpu(state, local_bucket, TENZZA_TZ_FROM_LOCAL_TS,
                                                *tz_str_or_null, orig_fn.return_type, out_col, 0,
                                                true)) {
            return false;
        }
        state.RecordVariant("tzdb_zone", "expr");
        state.RecordKernelLaunch(2ULL);
        return true;
    }
    vector<unique_ptr<Expression>> ch;
    ch.push_back(make_uniq<BoundConstantExpression>(Value::INTERVAL(iv)));
    ch.push_back(make_uniq<BoundReferenceExpression>(src_col.logical_type, 0u));
    std::vector<const DeviceColumn *> ptrs(1u, &src_col);
    if (offset_iv_or_null != nullptr) {
        ch.push_back(make_uniq<BoundConstantExpression>(Value::INTERVAL(*offset_iv_or_null)));
    } else if (origin_col_or_null != nullptr) {
        ch.push_back(make_uniq<BoundReferenceExpression>(origin_col_or_null->logical_type, 1u));
        ptrs.push_back(origin_col_or_null);
    }
    return TryRunSynthTemporalFnOnGpu(state, orig_fn, src_col.logical_type, std::move(ch), ptrs,
                                      site, out_col);
}

bool TryEvalGeneralTimeBucketOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundFunctionExpression &fn, ExprLoweringSite site,
                                   DeviceColumn &out_col) {
    if ((fn.children.size() != 2u && fn.children.size() != 3u) || !fn.children[0] || !fn.children[1]) {
        return false;
    }
    const LogicalTypeId sid = fn.children[1]->return_type.id();
    if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP &&
         sid != LogicalTypeId::TIMESTAMP_TZ) ||
        fn.return_type.id() != sid || fn.children[0]->return_type.id() != LogicalTypeId::INTERVAL) {
        return false;
    }
    const uint64_t n = input.row_count;
    if (n == 0ULL) { out_col = MakeEmptyColumnForType(fn.return_type, state.device_id); return true; }

    bool iv_null = false, off_null = false, tz_null = false;
    interval_t const_iv, const_off;
    std::string const_tz;
    const bool iv_const = expr_lower_detail::TryExtractConstInterval(*fn.children[0], iv_null, const_iv);
    const bool has_arg2 = (fn.children.size() == 3u && fn.children[2] != nullptr);
    const LogicalTypeId id2 = has_arg2 ? fn.children[2]->return_type.id() : LogicalTypeId::INVALID;
    const bool arg2_iv = has_arg2 && (id2 == LogicalTypeId::INTERVAL);
    const bool arg2_tz = has_arg2 && (id2 == LogicalTypeId::VARCHAR) && (sid == LogicalTypeId::TIMESTAMP_TZ);
    const bool arg2_orig = has_arg2 && (id2 == sid);
    if (has_arg2 && !arg2_iv && !arg2_tz && !arg2_orig) return false;

    const bool off_const = arg2_iv && expr_lower_detail::TryExtractConstInterval(*fn.children[2], off_null, const_off);
    const bool tz_const = arg2_tz && expr_lower_detail::TryExtractConstVarchar(*fn.children[2], tz_null, const_tz);
    if ((iv_const && iv_null) || (arg2_iv && off_const && off_null) || (arg2_tz && tz_const && tz_null)) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id);
        return true;
    }

    DeviceColumn src_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    DeviceColumn orig_col;
    const DeviceColumn *orig_ptr = nullptr;
    if (arg2_orig) { orig_col = EvaluateExprOnGpu(state, input, *fn.children[2], site); orig_ptr = &orig_col; }

    if (iv_const && (!arg2_iv || off_const) && (!arg2_tz || tz_const)) {
        return EvalConstTimeBucketColsOnGpu(state, fn, const_iv, src_col, orig_ptr,
                                            arg2_iv ? &const_off : nullptr,
                                            arg2_tz ? &const_tz : nullptr, site, out_col);
    }

    DeviceColumn src_nn = expr_eval_detail::EvalUnaryVmOp(
        state, TENZZA_EOP_IS_NOT_NULL, src_col, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    std::vector<DeviceColumn> dyn_keys;
    auto push_dyn_key = [&](const Expression &e, const LogicalType &lt) -> int {
        DeviceColumn col = EvaluateExprOnGpu(state, input, e, site);
        int idx = static_cast<int>(dyn_keys.size());
        dyn_keys.push_back(expr_eval_detail::EvalCaseWhenVmOp(
            state, src_nn, col, MakeAllNullColumnOnGpu(lt, n, state.device_id), lt));
        return idx;
    };
    const int idx_iv = !iv_const ? push_dyn_key(*fn.children[0], LogicalType::INTERVAL) : -1;
    const int idx_off = (arg2_iv && !off_const) ? push_dyn_key(*fn.children[2], LogicalType::INTERVAL) : -1;
    const int idx_tz = (arg2_tz && !tz_const) ? push_dyn_key(*fn.children[2], LogicalType::VARCHAR) : -1;

    DeviceColumn dense_gid;
    std::vector<DeviceColumn> uniq_keys;
    uint64_t num_groups = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, dyn_keys, n, dense_gid, uniq_keys, num_groups)) return false;

    std::vector<interval_t> g_ivs(static_cast<size_t>(num_groups), const_iv);
    std::vector<interval_t> g_offs(static_cast<size_t>(num_groups), const_off);
    std::vector<std::string> g_tzs(static_cast<size_t>(num_groups), const_tz);
    std::vector<bool> g_valid(static_cast<size_t>(num_groups), true);
    if (idx_iv >= 0) {
        DownloadDistinctGroupValues<interval_t>(
            state, uniq_keys[static_cast<size_t>(idx_iv)], LogicalType::INTERVAL, num_groups,
            g_valid, [&](size_t g, const interval_t &v) { g_ivs[g] = v; });
    }
    if (idx_off >= 0) {
        DownloadDistinctGroupValues<interval_t>(
            state, uniq_keys[static_cast<size_t>(idx_off)], LogicalType::INTERVAL, num_groups,
            g_valid, [&](size_t g, const interval_t &v) { g_offs[g] = v; });
    }
    if (idx_tz >= 0) {
        DownloadDistinctGroupValues<string_t>(
            state, uniq_keys[static_cast<size_t>(idx_tz)], LogicalType::VARCHAR, num_groups,
            g_valid, [&](size_t g, const string_t &v) { g_tzs[g] = v.GetString(); });
    }

    DeviceColumn acc = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id);
    DeviceColumn null_src = MakeAllNullColumnOnGpu(src_col.logical_type, n, state.device_id);
    for (uint64_t g = 0ULL; g < num_groups; ++g) {
        if (!g_valid[static_cast<size_t>(g)]) continue;
        DeviceColumn cg = MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(g)),
                                                  LogicalType::BIGINT, n, state.device_id);
        DeviceColumn match = expr_eval_detail::EvalBinaryVmOp(
            state, TENZZA_EOP_EQUAL, dense_gid, cg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        DeviceColumn masked_src = expr_eval_detail::EvalCaseWhenVmOp(
            state, match, src_col, null_src, src_col.logical_type);
        DeviceColumn part_res;
        if (!EvalConstTimeBucketColsOnGpu(state, fn, g_ivs[static_cast<size_t>(g)], masked_src,
                                          orig_ptr,
                                          arg2_iv ? &g_offs[static_cast<size_t>(g)] : nullptr,
                                          arg2_tz ? &g_tzs[static_cast<size_t>(g)] : nullptr,
                                          site, part_res)) {
            return false;
        }
        acc = expr_eval_detail::EvalCaseWhenVmOp(state, match, part_res, acc, fn.return_type);
    }
    out_col = std::move(acc);
    return true;
}

} // namespace

bool ValidateDateTruncForExec(const BoundFunctionExpression &fn, std::string &fail_reason) {
    bool supported = false;
    if (fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        IsDateTruncTemporalArgId(fn.children[1]->return_type.id())) {
        const LogicalTypeId rid = fn.return_type.id();
        const LogicalTypeId arg_id = fn.children[1]->return_type.id();
        bool unit_null = false; std::string unit_str;
        const bool is_const =
            expr_lower_detail::TryExtractConstVarchar(*fn.children[0], unit_null, unit_str);
        const std::string lu = is_const && !unit_null ? expr_lower_detail::NormalizeDatePartUnit(unit_str)
                                                      : std::string();
        if (arg_id == LogicalTypeId::INTERVAL) {
            supported = (rid == LogicalTypeId::INTERVAL) &&
                        (!is_const || unit_null || IsSupportedDateTruncUnit(lu));
        } else if (arg_id == LogicalTypeId::TIMESTAMP_TZ) {
            const bool has_tz = (GetM6LongTailApi().eval_tzdb_zone != nullptr);
            supported = (rid == LogicalTypeId::TIMESTAMP_TZ) &&
                        (!is_const ? has_tz
                                   : (unit_null || IsSubSecDateTruncUnit(lu) ||
                                      (IsSupportedDateTruncUnit(lu) && has_tz)));
        } else if (IsDateTruncTemporalRetId(rid) && rid != LogicalTypeId::TIMESTAMP_TZ) {
            supported = !is_const || unit_null || IsSubSecDateTruncUnit(lu) ||
                        IsCalendarDateTruncUnit(lu) ||
                        (IsSubDayDateTruncUnit(lu) && rid != LogicalTypeId::DATE);
        }
    }
    if (!supported) {
        fail_reason = "UNSUPPORTED_DATE_TRUNC: unsupported DATE_TRUNC unit or argument/return type";
        return false;
    }
    return true;
}

bool ValidateTimeBucketForExec(const BoundFunctionExpression &fn, bool &matched,
                               std::vector<size_t> &child_indices_to_validate,
                               std::string &fail_reason) {
    (void)fail_reason;
    matched = false;
    child_indices_to_validate.clear();
    if ((fn.children.size() != 2u && fn.children.size() != 3u) || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->return_type.id() != LogicalTypeId::INTERVAL) {
        return true;
    }
    const LogicalTypeId sid = fn.children[1]->return_type.id();
    if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP &&
         sid != LogicalTypeId::TIMESTAMP_TZ) ||
        fn.return_type.id() != sid) {
        return true;
    }
    bool iv_null = false; interval_t iv;
    if (!expr_lower_detail::TryExtractConstInterval(*fn.children[0], iv_null, iv)) {
        child_indices_to_validate.push_back(0u);
    }
    child_indices_to_validate.push_back(1u);
    if (fn.children.size() == 3u && fn.children[2]) {
        const LogicalTypeId id2 = fn.children[2]->return_type.id();
        if (id2 == LogicalTypeId::INTERVAL) {
            bool off_null = false; interval_t off_iv;
            if (!expr_lower_detail::TryExtractConstInterval(*fn.children[2], off_null, off_iv)) {
                child_indices_to_validate.push_back(2u);
            }
        } else if (id2 == sid || (id2 == LogicalTypeId::VARCHAR &&
                                  sid == LogicalTypeId::TIMESTAMP_TZ &&
                                  GetM6LongTailApi().eval_tzdb_zone != nullptr)) {
            child_indices_to_validate.push_back(2u);
        } else {
            return true;
        }
    }
    matched = true;
    return true;
}

bool TryEvalExtendedTemporalFunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const BoundFunctionExpression &fn,
                                          const std::string &lname, ExprLoweringSite site,
                                          DeviceColumn &out_col) {
    if (!IsTemporalExtractOrTruncFuncName(lname, fn.children.size())) return false;

    if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        IsDateTruncTemporalArgId(fn.children[1]->return_type.id())) {
        bool u_null = false; std::string u_str;
        if (!expr_lower_detail::TryExtractConstVarchar(*fn.children[0], u_null, u_str)) {
            return TryEvalDynamicUnitDateTruncOnGpu(state, input, fn, site, out_col);
        }
        if (u_null) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        const std::string lu = expr_lower_detail::NormalizeDatePartUnit(u_str);
        const LogicalTypeId arg_id = fn.children[1]->return_type.id();
        if (arg_id == LogicalTypeId::INTERVAL || arg_id == LogicalTypeId::TIMESTAMP_SEC ||
            arg_id == LogicalTypeId::TIMESTAMP_MS || arg_id == LogicalTypeId::TIMESTAMP_NS ||
            (arg_id == LogicalTypeId::TIMESTAMP_TZ && !IsSubSecDateTruncUnit(lu))) {
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            return EvalConstUnitDateTruncColOnGpu(state, fn, lu, src, fn.return_type, site, out_col);
        }
    }

    if (lname == "time_bucket") return TryEvalGeneralTimeBucketOnGpu(state, input, fn, site, out_col);

    if (lname == "+" || lname == "-") {
        if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
        const LogicalTypeId lid = fn.children[0]->return_type.id();
        const LogicalTypeId rid = fn.children[1]->return_type.id();
        const LogicalTypeId ret_id = fn.return_type.id();
        if (lid == LogicalTypeId::INTERVAL && rid == LogicalTypeId::INTERVAL &&
            ret_id == LogicalTypeId::INTERVAL) {
            out_col = EvalIntervalAddSubOnGpu(
                state, EvaluateExprOnGpu(state, input, *fn.children[0], site),
                EvaluateExprOnGpu(state, input, *fn.children[1], site), lname == "+");
            return true;
        }
        if (lname == "+" && ret_id == LogicalTypeId::TIMESTAMP_TZ &&
            ((lid == LogicalTypeId::DATE && rid == LogicalTypeId::TIME_TZ) ||
             (lid == LogicalTypeId::TIME_TZ && rid == LogicalTypeId::DATE))) {
            const Expression &de = (lid == LogicalTypeId::DATE) ? *fn.children[0] : *fn.children[1];
            const Expression &te = (lid == LogicalTypeId::TIME_TZ) ? *fn.children[0] : *fn.children[1];
            out_col = EvalDatePlusTimeTzOnGpu(state, EvaluateExprOnGpu(state, input, de, site),
                                              EvaluateExprOnGpu(state, input, te, site));
            return true;
        }
        const bool is_date_sub = (lname == "-" && lid == LogicalTypeId::DATE &&
                                  rid == LogicalTypeId::DATE && ret_id == LogicalTypeId::BIGINT);
        const bool is_date_int = (ret_id == LogicalTypeId::DATE &&
                                  ((lid == LogicalTypeId::DATE && fn.children[1]->return_type.IsIntegral()) ||
                                   (lname == "+" && rid == LogicalTypeId::DATE &&
                                    fn.children[0]->return_type.IsIntegral())));
        bool is_const_iv = false;
        if (ret_id == LogicalTypeId::TIMESTAMP || ret_id == LogicalTypeId::DATE) {
            const Expression *t_arg = nullptr, *iv_arg = nullptr;
            if ((lid == LogicalTypeId::DATE || lid == LogicalTypeId::TIMESTAMP) &&
                rid == LogicalTypeId::INTERVAL) {
                t_arg = fn.children[0].get(); iv_arg = fn.children[1].get();
            } else if (lname == "+" && lid == LogicalTypeId::INTERVAL &&
                       (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                t_arg = fn.children[1].get(); iv_arg = fn.children[0].get();
            }
            bool iv_null = false; interval_t iv; int64_t total_us = 0LL;
            if (t_arg && iv_arg && expr_lower_detail::TryExtractConstInterval(*iv_arg, iv_null, iv) &&
                (iv_null || (expr_lower_detail::TryIntervalFixedMicros(iv.days, iv.micros, total_us) &&
                             (ret_id == LogicalTypeId::TIMESTAMP ||
                              (t_arg->return_type.id() == LogicalTypeId::DATE && iv.micros == 0LL))))) {
                is_const_iv = true;
            }
        }
        if (!is_date_sub && !is_date_int && !is_const_iv) return false;
    }

    vector<unique_ptr<Expression>> synth_ch;
    std::vector<DeviceColumn> eval_cols;
    synth_ch.reserve(fn.children.size());
    eval_cols.reserve(fn.children.size());
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        const Expression &child = *fn.children[i];
        bool keep_const = false;
        if (i == 0u && (lname == "date_part" || lname == "datepart" || lname == "extract" ||
                        lname == "date_trunc" || lname == "datetrunc" ||
                        lname == "date_diff" || lname == "datediff")) {
            bool u_null = false; std::string u_str;
            if (!expr_lower_detail::TryExtractConstVarchar(child, u_null, u_str)) return false;
            keep_const = true;
        } else if ((lname == "+" || lname == "-") && child.return_type.id() == LogicalTypeId::INTERVAL) {
            bool iv_null = false; interval_t iv;
            if (!expr_lower_detail::TryExtractConstInterval(child, iv_null, iv)) return false;
            keep_const = true;
        }
        if (keep_const) {
            synth_ch.push_back(child.Copy());
        } else {
            const idx_t ref_idx = static_cast<idx_t>(eval_cols.size());
            eval_cols.push_back(EvaluateExprOnGpu(state, input, child, site));
            synth_ch.push_back(make_uniq<BoundReferenceExpression>(child.return_type, ref_idx));
        }
    }
    std::vector<const DeviceColumn *> ptrs;
    ptrs.reserve(eval_cols.size());
    for (size_t i = 0u; i < eval_cols.size(); ++i) ptrs.push_back(&eval_cols[i]);
    return TryRunSynthTemporalFnOnGpu(state, fn, fn.return_type, std::move(synth_ch), ptrs, site,
                                      out_col);
}

} // namespace tenzza
} // namespace duckdb
