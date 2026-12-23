// SPDX-License-Identifier: Apache-2.0
// Extended temporal expression validation and recursive GPU evaluation helpers.
// Strict -std=c++11.

#include "executor/temporal_eval_extended.hpp"

#include "abi/m6_longtail_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval_internal.hpp"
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

bool IsTemporalExtractOrTruncFuncName(const std::string &lname, size_t arity) {
    if (arity == 1u) {
        const std::string nu = expr_lower_detail::NormalizeDatePartUnit(lname);
        return nu == "year" || nu == "quarter" || nu == "month" || nu == "day" ||
               nu == "hour" || nu == "minute" || nu == "second" || nu == "millisecond" ||
               nu == "microsecond" || nu == "dow" || nu == "isodow" || nu == "doy" ||
               nu == "week" || nu == "isoyear" || nu == "yearweek" || nu == "decade" ||
               nu == "century" || nu == "millennium" || nu == "epoch" || nu == "julian" ||
               nu == "era" || lname == "last_day";
    }
    if (arity == 2u) {
        return lname == "date_part" || lname == "datepart" || lname == "extract" ||
               lname == "date_trunc" || lname == "datetrunc" || lname == "time_bucket" ||
               lname == "+" || lname == "-";
    }
    if (arity == 3u) {
        return lname == "date_diff" || lname == "datediff" || lname == "time_bucket";
    }
    return false;
}

bool IsDateTruncTemporalArgId(LogicalTypeId id) {
    return id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ || id == LogicalTypeId::TIMESTAMP_SEC ||
           id == LogicalTypeId::TIMESTAMP_MS || id == LogicalTypeId::TIMESTAMP_NS ||
           id == LogicalTypeId::INTERVAL;
}

bool IsDateTruncTemporalRetId(LogicalTypeId id) {
    return id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ || id == LogicalTypeId::TIMESTAMP_SEC ||
           id == LogicalTypeId::TIMESTAMP_MS || id == LogicalTypeId::TIMESTAMP_NS;
}

bool IsSubSecDateTruncUnit(const std::string &lu) {
    return lu == "microsecond" || lu == "millisecond";
}

bool IsSubDayDateTruncUnit(const std::string &lu) {
    return lu == "second" || lu == "epoch" || lu == "minute" || lu == "hour";
}

bool IsCalendarDateTruncUnit(const std::string &lu) {
    return lu == "day" || lu == "dow" || lu == "isodow" || lu == "doy" || lu == "julian" ||
           lu == "week" || lu == "yearweek" || lu == "month" || lu == "quarter" || lu == "year" ||
           lu == "isoyear" || lu == "decade" || lu == "century" || lu == "millennium";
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
    const bool is_months = (iv.months > 0 && iv.days == 0 && iv.micros == 0);
    if (!is_micros && !is_months) {
        throw InvalidInputException("Period must be greater than 0");
    }
}

DeviceColumn MakeEmptyColumnForType(const LogicalType &type, int32_t device_id) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(type, dt)) {
        dt = TENZZA_DTYPE_I64;
    }
    return AllocateDeviceColumn(type, dt, 0ULL, 0ULL, false, device_id);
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
    flat_i64.has_nulls = false;
    flat_i64.device_id = state.device_id;
    flat_i64.data = iv.data.Share();

    DeviceColumn arange_col =
        AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    arange_col.data = MakeArangeI32OnGpu(0LL, n, state.device_id);
    DeviceColumn c2 = MakeConstantColumnOnGpu(Value::INTEGER(2), LogicalType::INTEGER, n, state.device_id);
    DeviceColumn c1 = MakeConstantColumnOnGpu(Value::INTEGER(1), LogicalType::INTEGER, n, state.device_id);
    DeviceColumn even_ids = expr_eval_detail::EvalBinaryVmOp(
        state, TENZZA_EOP_MULTIPLY, arange_col, c2, LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn odd_ids = expr_eval_detail::EvalBinaryVmOp(
        state, TENZZA_EOP_ADD, even_ids, c1, LogicalType::INTEGER, TENZZA_DTYPE_I32);

    DeviceColumn lo_col =
        GatherColumn(flat_i64, even_ids.data.As<int32_t>(), n, false, state.device_id);
    DeviceColumn hi_col =
        GatherColumn(flat_i64, odd_ids.data.As<int32_t>(), n, false, state.device_id);
    if (iv.has_nulls && !iv.valid_bits.Empty()) {
        lo_col.has_nulls = true;
        lo_col.valid_bits = iv.valid_bits.Share();
        hi_col.has_nulls = true;
        hi_col.valid_bits = iv.valid_bits.Share();
    }

    // micros = lo ^ INT64_MIN
    {
        TenzzaExprProgramDesc p;
        std::memset(&p, 0, sizeof(p));
        p.num_instructions = 3u;
        p.output_reg = 2u;
        p.output_dtype = static_cast<uint8_t>(TENZZA_DTYPE_I64);
        p.num_inputs = 1u;
        p.max_live_regs = 3u;
        expr_eval_detail::SetInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                                   TENZZA_DTYPE_I64);
        expr_eval_detail::SetInstr(p.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u,
                                   TENZZA_DTYPE_I64, 0u, 0u, std::numeric_limits<int64_t>::min());
        expr_eval_detail::SetInstr(p.instructions[2], TENZZA_EOP_BIT_XOR, 2u, 0u, 1u, 0u,
                                   TENZZA_DTYPE_I64);
        std::vector<const DeviceColumn *> ins(1u, &lo_col);
        micros_out = RunCompiledProgramOnGpu(state, p, ins, LogicalType::BIGINT);
    }

    // days = (hi & 0xFFFFFFFFLL) - 2147483648LL
    {
        TenzzaExprProgramDesc p;
        std::memset(&p, 0, sizeof(p));
        p.num_instructions = 5u;
        p.output_reg = 4u;
        p.output_dtype = static_cast<uint8_t>(TENZZA_DTYPE_I64);
        p.num_inputs = 1u;
        p.max_live_regs = 5u;
        expr_eval_detail::SetInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                                   TENZZA_DTYPE_I64);
        expr_eval_detail::SetInstr(p.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u,
                                   TENZZA_DTYPE_I64, 0u, 0u, 0xFFFFFFFFLL);
        expr_eval_detail::SetInstr(p.instructions[2], TENZZA_EOP_BIT_AND, 2u, 0u, 1u, 0u,
                                   TENZZA_DTYPE_I64);
        expr_eval_detail::SetInstr(p.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u,
                                   TENZZA_DTYPE_I64, 0u, 0u, 2147483648LL);
        expr_eval_detail::SetInstr(p.instructions[4], TENZZA_EOP_SUBTRACT, 4u, 2u, 3u, 0u,
                                   TENZZA_DTYPE_I64);
        std::vector<const DeviceColumn *> ins(1u, &hi_col);
        days_out = RunCompiledProgramOnGpu(state, p, ins, LogicalType::BIGINT);
    }

    // months = (hi - (hi & 0xFFFFFFFFLL)) >> 32
    {
        TenzzaExprProgramDesc p;
        std::memset(&p, 0, sizeof(p));
        p.num_instructions = 6u;
        p.output_reg = 5u;
        p.output_dtype = static_cast<uint8_t>(TENZZA_DTYPE_I64);
        p.num_inputs = 1u;
        p.max_live_regs = 6u;
        expr_eval_detail::SetInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                                   TENZZA_DTYPE_I64);
        expr_eval_detail::SetInstr(p.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u,
                                   TENZZA_DTYPE_I64, 0u, 0u, 0xFFFFFFFFLL);
        expr_eval_detail::SetInstr(p.instructions[2], TENZZA_EOP_BIT_AND, 2u, 0u, 1u, 0u,
                                   TENZZA_DTYPE_I64);
        expr_eval_detail::SetInstr(p.instructions[3], TENZZA_EOP_SUBTRACT, 3u, 0u, 2u, 0u,
                                   TENZZA_DTYPE_I64);
        expr_eval_detail::SetInstr(p.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, 0u,
                                   TENZZA_DTYPE_I64, 0u, 0u, 32LL);
        expr_eval_detail::SetInstr(p.instructions[5], TENZZA_EOP_BIT_SHR, 5u, 3u, 4u, 0u,
                                   TENZZA_DTYPE_I64);
        std::vector<const DeviceColumn *> ins(1u, &hi_col);
        months_out = RunCompiledProgramOnGpu(state, p, ins, LogicalType::BIGINT);
    }
}

DeviceColumn PackIntervalFieldsOnGpu(ExecRuntimeState &state, const DeviceColumn &months_col,
                                     const DeviceColumn &days_col,
                                     const DeviceColumn &micros_col) {
    if (months_col.row_count == 0ULL) {
        return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    }
    // Single E4 I128 program:
    //   new_hi = months * 4294967296LL + (days + 2147483648LL)
    //   out_i128 = CAST(new_hi AS I128) * 2^64 + (CAST(micros AS I128) + 2^63)
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_instructions = 15u;
    p.output_reg = 14u;
    p.output_dtype = static_cast<uint8_t>(TENZZA_DTYPE_I128);
    p.num_inputs = 3u;
    p.max_live_regs = 15u;
    p.flags = TENZZA_EXPR_PROG_FLAG_USES_INT128;

    expr_eval_detail::SetInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64);
    expr_eval_detail::SetInstr(p.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u,
                               TENZZA_DTYPE_I64);
    expr_eval_detail::SetInstr(p.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u, 0u,
                               TENZZA_DTYPE_I64);
    expr_eval_detail::SetInstr(p.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, 4294967296LL);
    expr_eval_detail::SetInstr(p.instructions[4], TENZZA_EOP_MULTIPLY, 4u, 0u, 3u, 0u,
                               TENZZA_DTYPE_I64);
    expr_eval_detail::SetInstr(p.instructions[5], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, 2147483648LL);
    expr_eval_detail::SetInstr(p.instructions[6], TENZZA_EOP_ADD, 6u, 1u, 5u, 0u,
                               TENZZA_DTYPE_I64);
    expr_eval_detail::SetInstr(p.instructions[7], TENZZA_EOP_ADD, 7u, 4u, 6u, 0u,
                               TENZZA_DTYPE_I64);
    expr_eval_detail::SetInstr(p.instructions[8], TENZZA_EOP_CAST, 8u, 7u, 0u, 0u,
                               TENZZA_DTYPE_I128, 0u, static_cast<uint8_t>(TENZZA_DTYPE_I64));
    expr_eval_detail::SetInstr(p.instructions[9], TENZZA_EOP_CONSTANT, 9u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I128, 0u, 0u, 0LL, 1ULL); // +2^64
    expr_eval_detail::SetInstr(p.instructions[10], TENZZA_EOP_MULTIPLY, 10u, 8u, 9u, 0u,
                               TENZZA_DTYPE_I128);
    expr_eval_detail::SetInstr(p.instructions[11], TENZZA_EOP_CAST, 11u, 2u, 0u, 0u,
                               TENZZA_DTYPE_I128, 0u, static_cast<uint8_t>(TENZZA_DTYPE_I64));
    expr_eval_detail::SetInstr(p.instructions[12], TENZZA_EOP_CONSTANT, 12u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I128, 0u, 0u, std::numeric_limits<int64_t>::min(),
                               0ULL); // +2^63
    expr_eval_detail::SetInstr(p.instructions[13], TENZZA_EOP_ADD, 13u, 11u, 12u, 0u,
                               TENZZA_DTYPE_I128);
    expr_eval_detail::SetInstr(p.instructions[14], TENZZA_EOP_ADD, 14u, 10u, 13u, 0u,
                               TENZZA_DTYPE_I128);

    std::vector<const DeviceColumn *> ins(3u);
    ins[0] = &months_col;
    ins[1] = &days_col;
    ins[2] = &micros_col;
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::INTERVAL);
}

DeviceColumn TruncI64MultipleOnGpu(ExecRuntimeState &state, const DeviceColumn &col, int64_t div) {
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_instructions = 4u;
    p.output_reg = 3u;
    p.output_dtype = static_cast<uint8_t>(TENZZA_DTYPE_I64);
    p.num_inputs = 1u;
    p.max_live_regs = 4u;
    expr_eval_detail::SetInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64);
    expr_eval_detail::SetInstr(p.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, div);
    expr_eval_detail::SetInstr(p.instructions[2], TENZZA_EOP_INT_DIV, 2u, 0u, 1u, 0u,
                               TENZZA_DTYPE_I64);
    expr_eval_detail::SetInstr(p.instructions[3], TENZZA_EOP_MULTIPLY, 3u, 2u, 1u, 0u,
                               TENZZA_DTYPE_I64);
    std::vector<const DeviceColumn *> ins(1u, &col);
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::BIGINT);
}

DeviceColumn EvalIntervalDateTruncOnGpu(ExecRuntimeState &state, const std::string &lu,
                                        const DeviceColumn &src_col) {
    if (lu == "era") {
        throw NotImplementedException("Specifier type not implemented for DATETRUNC");
    }
    if (!IsSupportedDateTruncUnit(lu)) {
        throw ConversionException("extract specifier \"%s\" not recognized", lu);
    }
    if (src_col.row_count == 0ULL) {
        return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    }
    if (lu == "microsecond") {
        return ShareColumn(src_col);
    }
    DeviceColumn m_col, d_col, u_col;
    UnpackIntervalFieldsOnGpu(state, src_col, m_col, d_col, u_col);
    DeviceColumn zero_col =
        MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, src_col.row_count,
                                state.device_id);

    if (lu == "millisecond") {
        u_col = TruncI64MultipleOnGpu(state, u_col, 1000LL);
    } else if (lu == "second" || lu == "epoch") {
        u_col = TruncI64MultipleOnGpu(state, u_col, 1000000LL);
    } else if (lu == "minute") {
        u_col = TruncI64MultipleOnGpu(state, u_col, 60000000LL);
    } else if (lu == "hour") {
        u_col = TruncI64MultipleOnGpu(state, u_col, 3600000000LL);
    } else if (lu == "day" || lu == "dow" || lu == "isodow" || lu == "doy" || lu == "julian") {
        u_col = ShareColumn(zero_col);
    } else if (lu == "week" || lu == "yearweek") {
        d_col = TruncI64MultipleOnGpu(state, d_col, 7LL);
        u_col = ShareColumn(zero_col);
    } else if (lu == "month") {
        d_col = ShareColumn(zero_col);
        u_col = ShareColumn(zero_col);
    } else if (lu == "quarter") {
        m_col = TruncI64MultipleOnGpu(state, m_col, 3LL);
        d_col = ShareColumn(zero_col);
        u_col = ShareColumn(zero_col);
    } else if (lu == "year" || lu == "isoyear") {
        m_col = TruncI64MultipleOnGpu(state, m_col, 12LL);
        d_col = ShareColumn(zero_col);
        u_col = ShareColumn(zero_col);
    } else if (lu == "decade") {
        m_col = TruncI64MultipleOnGpu(state, m_col, 120LL);
        d_col = ShareColumn(zero_col);
        u_col = ShareColumn(zero_col);
    } else if (lu == "century") {
        m_col = TruncI64MultipleOnGpu(state, m_col, 1200LL);
        d_col = ShareColumn(zero_col);
        u_col = ShareColumn(zero_col);
    } else if (lu == "millennium") {
        m_col = TruncI64MultipleOnGpu(state, m_col, 12000LL);
        d_col = ShareColumn(zero_col);
        u_col = ShareColumn(zero_col);
    }
    return PackIntervalFieldsOnGpu(state, m_col, d_col, u_col);
}

DeviceColumn EvalCheckedBinaryOnGpu(ExecRuntimeState &state, TenzzaExprOp op,
                                    const DeviceColumn &lhs, const DeviceColumn &rhs,
                                    const LogicalType &out_ltype, TenzzaDType out_dtype) {
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_instructions = 3u;
    p.output_reg = 2u;
    p.output_dtype = static_cast<uint8_t>(out_dtype);
    p.num_inputs = 2u;
    p.max_live_regs = 3u;
    const uint8_t ov = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    expr_eval_detail::SetInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                               static_cast<uint8_t>(lhs.dtype));
    expr_eval_detail::SetInstr(p.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u,
                               static_cast<uint8_t>(rhs.dtype));
    expr_eval_detail::SetInstr(p.instructions[2], static_cast<uint8_t>(op), 2u, 0u, 1u, 0u,
                               static_cast<uint8_t>(out_dtype), ov);
    std::vector<const DeviceColumn *> ins(2u);
    ins[0] = &lhs;
    ins[1] = &rhs;
    return RunCompiledProgramOnGpu(state, p, ins, out_ltype);
}

DeviceColumn EvalIntervalAddSubOnGpu(ExecRuntimeState &state, const DeviceColumn &lhs,
                                     const DeviceColumn &rhs, bool is_add) {
    if (lhs.row_count == 0ULL) {
        return MakeEmptyColumnForType(LogicalType::INTERVAL, state.device_id);
    }
    DeviceColumn lm, ld, lu, rm, rd, ru;
    UnpackIntervalFieldsOnGpu(state, lhs, lm, ld, lu);
    UnpackIntervalFieldsOnGpu(state, rhs, rm, rd, ru);
    const TenzzaExprOp op = is_add ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT;

    DeviceColumn lm32 = CastColumnOnGpu(state, lm, LogicalType::INTEGER);
    DeviceColumn rm32 = CastColumnOnGpu(state, rm, LogicalType::INTEGER);
    DeviceColumn m32 =
        EvalCheckedBinaryOnGpu(state, op, lm32, rm32, LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn m64 = CastColumnOnGpu(state, m32, LogicalType::BIGINT);

    DeviceColumn ld32 = CastColumnOnGpu(state, ld, LogicalType::INTEGER);
    DeviceColumn rd32 = CastColumnOnGpu(state, rd, LogicalType::INTEGER);
    DeviceColumn d32 =
        EvalCheckedBinaryOnGpu(state, op, ld32, rd32, LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn d64 = CastColumnOnGpu(state, d32, LogicalType::BIGINT);

    DeviceColumn u64 =
        EvalCheckedBinaryOnGpu(state, op, lu, ru, LogicalType::BIGINT, TENZZA_DTYPE_I64);
    return PackIntervalFieldsOnGpu(state, m64, d64, u64);
}

DeviceColumn EvalDatePlusTimeTzOnGpu(ExecRuntimeState &state, const DeviceColumn &date_col,
                                     const DeviceColumn &timetz_col) {
    if (date_col.row_count == 0ULL) {
        return MakeEmptyColumnForType(LogicalType::TIMESTAMP_TZ, state.device_id);
    }
    DeviceColumn date_ts = CastColumnOnGpu(state, date_col, LogicalType::TIMESTAMP);
    // dtime_tz_t bits layout: time_us = bits >> 24, offset_sec = 57599 - (bits & 0xFFFFFF),
    // utc_us = time_us - offset_sec * 1000000LL; preserve +/-infinity DATE sentinels.
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_inputs = 2u;
    p.output_dtype = static_cast<uint8_t>(TENZZA_DTYPE_I64);
    const uint8_t ov = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);

    uint8_t pc = 0u;
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64); // 0: date_ts
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u,
                               TENZZA_DTYPE_I64); // 1: timetz bits
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, 24LL);
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_BIT_SHR, 3u, 1u, 2u, 0u,
                               TENZZA_DTYPE_I64); // 3: time_us
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, 0xFFFFFFLL);
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_BIT_AND, 5u, 1u, 4u, 0u,
                               TENZZA_DTYPE_I64); // 5: raw_off
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CONSTANT, 6u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, 57599LL);
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_SUBTRACT, 7u, 6u, 5u, 0u,
                               TENZZA_DTYPE_I64); // 7: offset_sec
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CONSTANT, 8u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, 1000000LL);
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_MULTIPLY, 9u, 7u, 8u, 0u,
                               TENZZA_DTYPE_I64); // 9: offset_us
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_SUBTRACT, 10u, 3u, 9u, 0u,
                               TENZZA_DTYPE_I64); // 10: utc_us
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CONSTANT, 11u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, std::numeric_limits<int64_t>::max());
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CONSTANT, 12u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, -std::numeric_limits<int64_t>::max());
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_EQUAL, 13u, 0u, 11u, 0u,
                               TENZZA_DTYPE_BOOL);
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_EQUAL, 14u, 0u, 12u, 0u,
                               TENZZA_DTYPE_BOOL);
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_OR, 15u, 13u, 14u, 0u,
                               TENZZA_DTYPE_BOOL); // 15: is_inf
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CONSTANT, 16u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64, 0u, 0u, 0LL);
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CASE_WHEN, 17u, 15u, 16u, 0u,
                               TENZZA_DTYPE_I64); // 17: safe_dt
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_ADD, 18u, 17u, 10u, 0u,
                               TENZZA_DTYPE_I64, ov); // 18: sum_us (NULL if either NULL)
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_IS_NOT_NULL, 19u, 1u, 0u, 0u,
                               TENZZA_DTYPE_BOOL);
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CASE_WHEN, 20u, 15u, 0u, 18u,
                               TENZZA_DTYPE_I64); // 20: inf_or_sum
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CONSTANT, 21u, 0u, 0u, 0u,
                               TENZZA_DTYPE_I64,
                               static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
    expr_eval_detail::SetInstr(p.instructions[pc++], TENZZA_EOP_CASE_WHEN, 22u, 19u, 20u, 21u,
                               TENZZA_DTYPE_I64); // 22: out
    p.num_instructions = pc;
    p.output_reg = 22u;
    p.max_live_regs = 23u;

    std::vector<const DeviceColumn *> ins(2u);
    ins[0] = &date_ts;
    ins[1] = &timetz_col;
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::TIMESTAMP_TZ);
}

bool RunTzdbConvertOnGpu(ExecRuntimeState &state, const DeviceColumn &src, int32_t op_kind,
                         const std::string &zone, const LogicalType &out_type,
                         DeviceColumn &out_col) {
    const auto evaluate = GetM6LongTailApi().eval_tzdb_zone;
    if (!evaluate || !GetPrimitivesApi().device_free || src.host_source ||
        src.dtype != TENZZA_DTYPE_I64 || !src.IsFlat()) {
        return false;
    }
    TenzzaTzdbEvalSpec spec = {};
    spec.op_kind = op_kind;
    spec.h_tz_name = zone.c_str();
    spec.tz_name_len = static_cast<uint32_t>(zone.size());
    const TenzzaColumnView view = src.MakeView();
    DeviceColumn result = AllocateDeviceColumn(out_type, TENZZA_DTYPE_I64, src.row_count, 0ULL,
                                               view.d_valid_bits != nullptr, state.device_id);
    TenzzaColumnView dst = result.MakeMutableView();
    const int32_t status = evaluate(&view, &spec, &dst, state.device_id);
    if (status == TENZZA_EXPR_ERR_UNSUPPORTED) {
        return false;
    }
    if (status != TENZZA_EXPR_OK) {
        if (state.exec_ctx.client.interrupted) {
            throw InterruptException();
        }
        throw InvalidInputException("tzdb_zone failed (engine status %d)", status);
    }
    if (dst.row_count != src.row_count || (dst.has_nulls && !dst.d_valid_bits)) {
        throw InternalException("Invalid column returned by tzdb_zone");
    }
    result.has_nulls = (dst.has_nulls != 0);
    result.byte_count = dst.byte_count;
    out_col = std::move(result);
    return true;
}

bool TryGetSessionTzdbZone(ClientContext &client, std::string &zone_out) {
    Value setting;
    if (!client.TryGetCurrentSetting("TimeZone", setting) || setting.IsNull()) {
        return false;
    }
    const std::string zone = setting.GetValue<std::string>();
    if (zone.empty() || zone.size() > std::numeric_limits<uint32_t>::max() ||
        zone.find('\0') != std::string::npos) {
        return false;
    }
    if (client.TryGetCurrentSetting("Calendar", setting) && !setting.IsNull() &&
        StringUtil::Lower(setting.GetValue<std::string>()) != "gregorian") {
        return false;
    }
    if (!GetM6LongTailApi().eval_tzdb_zone || !GetPrimitivesApi().device_free) {
        return false;
    }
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
    if (lu == "era") {
        throw NotImplementedException("Specifier type not implemented for DATETRUNC");
    }
    if (!IsSupportedDateTruncUnit(lu)) {
        throw ConversionException("extract specifier \"%s\" not recognized", lu);
    }
    if (src_in.row_count == 0ULL) {
        out_col = MakeEmptyColumnForType(out_type, state.device_id);
        return true;
    }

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
        if (!TryGetSessionTzdbZone(state.exec_ctx.client, zone)) {
            return false;
        }
        DeviceColumn src = ShareColumn(src_in);
        if (src.IsGpuColumnStoreRef()) {
            src = MaterializeStoreRefToFlatOnGpu(src, state.device_id);
        }
        if (src.host_source || src.dtype != TENZZA_DTYPE_I64 || !src.IsFlat()) {
            return false;
        }
        DeviceColumn local_ts;
        if (!RunTzdbConvertOnGpu(state, src, TENZZA_TZ_TO_LOCAL_TS, zone, LogicalType::TIMESTAMP,
                                 local_ts)) {
            return false;
        }
        DeviceColumn trunc_local;
        if (!EvalConstUnitDateTruncColOnGpu(state, orig_fn, lu, local_ts, LogicalType::TIMESTAMP,
                                            site, trunc_local)) {
            return false;
        }
        if (trunc_local.IsGpuColumnStoreRef()) {
            trunc_local = MaterializeStoreRefToFlatOnGpu(trunc_local, state.device_id);
        }
        if (!RunTzdbConvertOnGpu(state, trunc_local, TENZZA_TZ_FROM_LOCAL_TS, zone, out_type,
                                 out_col)) {
            return false;
        }
        state.RecordVariant("tzdb_zone", "expr");
        state.RecordKernelLaunch(2ULL);
        return true;
    }

    vector<unique_ptr<Expression>> local_children;
    local_children.reserve(2u);
    local_children.push_back(make_uniq<BoundConstantExpression>(Value(lu)));
    local_children.push_back(make_uniq<BoundReferenceExpression>(src_in.logical_type, 0u));
    unique_ptr<FunctionData> bind_copy = orig_fn.bind_info ? orig_fn.bind_info->Copy() : nullptr;
    BoundFunctionExpression local_fn(out_type, orig_fn.function, std::move(local_children),
                                     std::move(bind_copy), orig_fn.is_operator);
    ExprLoweringOptions opts;
    opts.site = site;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(local_fn, opts);
    if (!lowered.ok || !lowered.string_ops.empty() || lowered.inputs.size() != 1u ||
        !lowered.inputs[0].is_bound_ref || lowered.inputs[0].ref_index != 0u) {
        return false;
    }
    std::vector<const DeviceColumn *> ptrs(1u, &src_in);
    out_col = RunCompiledProgramOnGpu(state, lowered.program, ptrs, out_type);
    return true;
}

bool TryEvalDynamicUnitDateTruncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, ExprLoweringSite site,
                                      DeviceColumn &out_col) {
    const uint64_t n = input.row_count;
    if (n == 0ULL) {
        out_col = MakeEmptyColumnForType(fn.return_type, state.device_id);
        return true;
    }
    DeviceColumn unit_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    DeviceColumn val_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    if (unit_col.logical_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    // Mask unit_col with val_col validity so NULL val rows never fail on an invalid unit string.
    DeviceColumn val_nn = expr_eval_detail::EvalUnaryVmOp(
        state, TENZZA_EOP_IS_NOT_NULL, val_col, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    DeviceColumn null_unit = MakeAllNullColumnOnGpu(LogicalType::VARCHAR, n, state.device_id);
    DeviceColumn active_unit =
        expr_eval_detail::EvalCaseWhenVmOp(state, val_nn, unit_col, null_unit, LogicalType::VARCHAR);

    std::vector<DeviceColumn> key_cols;
    key_cols.push_back(ShareColumn(active_unit));
    DeviceColumn dense_gid;
    std::vector<DeviceColumn> uniq_keys;
    uint64_t num_units = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, key_cols, n, dense_gid, uniq_keys, num_units)) {
        return false;
    }

    HostColumnSlab slab;
    DownloadColumnSlabToHost(uniq_keys[0], 0ULL, num_units, state.device_id, slab);
    Vector uvec(LogicalType::VARCHAR, static_cast<idx_t>(num_units));
    CopyHostSlabToVector(slab, 0ULL, num_units, uvec);
    UnifiedVectorFormat vdata;
    uvec.ToUnifiedFormat(static_cast<idx_t>(num_units), vdata);
    const string_t *sptr = UnifiedVectorFormat::GetData<string_t>(vdata);

    // Validate all non-NULL distinct units first.
    std::vector<bool> group_valid(static_cast<size_t>(num_units), false);
    std::vector<std::string> group_lu(static_cast<size_t>(num_units));
    for (uint64_t g = 0ULL; g < num_units; ++g) {
        const idx_t s = vdata.sel->get_index(static_cast<idx_t>(g));
        if (!vdata.validity.RowIsValid(s)) continue;
        const std::string raw = sptr[s].GetString();
        const std::string lu = expr_lower_detail::NormalizeDatePartUnit(raw);
        if (lu == "era") {
            throw NotImplementedException("Specifier type not implemented for DATETRUNC");
        }
        if (!IsSupportedDateTruncUnit(lu)) {
            throw ConversionException("extract specifier \"%s\" not recognized", raw);
        }
        group_valid[static_cast<size_t>(g)] = true;
        group_lu[static_cast<size_t>(g)] = lu;
    }

    DeviceColumn acc = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id);
    DeviceColumn null_val = MakeAllNullColumnOnGpu(val_col.logical_type, n, state.device_id);
    for (uint64_t g = 0ULL; g < num_units; ++g) {
        if (!group_valid[static_cast<size_t>(g)]) continue;
        DeviceColumn cg = MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(g)),
                                                  LogicalType::BIGINT, n, state.device_id);
        DeviceColumn match = expr_eval_detail::EvalBinaryVmOp(
            state, TENZZA_EOP_EQUAL, dense_gid, cg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        DeviceColumn masked_val = expr_eval_detail::EvalCaseWhenVmOp(state, match, val_col,
                                                                     null_val, val_col.logical_type);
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
        DeviceColumn flat_src = ShareColumn(src_col);
        if (flat_src.IsGpuColumnStoreRef()) {
            flat_src = MaterializeStoreRefToFlatOnGpu(flat_src, state.device_id);
        }
        DeviceColumn local_ts;
        if (!RunTzdbConvertOnGpu(state, flat_src, TENZZA_TZ_TO_LOCAL_TS, *tz_str_or_null,
                                 LogicalType::TIMESTAMP, local_ts)) {
            return false;
        }
        DeviceColumn local_bucket;
        if (!EvalConstTimeBucketColsOnGpu(state, orig_fn, iv, local_ts, nullptr, nullptr, nullptr,
                                          site, local_bucket)) {
            return false;
        }
        if (local_bucket.IsGpuColumnStoreRef()) {
            local_bucket = MaterializeStoreRefToFlatOnGpu(local_bucket, state.device_id);
        }
        if (!RunTzdbConvertOnGpu(state, local_bucket, TENZZA_TZ_FROM_LOCAL_TS, *tz_str_or_null,
                                 orig_fn.return_type, out_col)) {
            return false;
        }
        state.RecordVariant("tzdb_zone", "expr");
        state.RecordKernelLaunch(2ULL);
        return true;
    }

    vector<unique_ptr<Expression>> ch;
    ch.push_back(make_uniq<BoundConstantExpression>(Value::INTERVAL(iv)));
    ch.push_back(make_uniq<BoundReferenceExpression>(src_col.logical_type, 0u));
    std::vector<const DeviceColumn *> ptrs;
    ptrs.push_back(&src_col);
    if (offset_iv_or_null != nullptr) {
        ch.push_back(make_uniq<BoundConstantExpression>(Value::INTERVAL(*offset_iv_or_null)));
    } else if (origin_col_or_null != nullptr) {
        ch.push_back(make_uniq<BoundReferenceExpression>(origin_col_or_null->logical_type, 1u));
        ptrs.push_back(origin_col_or_null);
    }
    unique_ptr<FunctionData> bind_copy = orig_fn.bind_info ? orig_fn.bind_info->Copy() : nullptr;
    BoundFunctionExpression synth_fn(src_col.logical_type, orig_fn.function, std::move(ch),
                                     std::move(bind_copy), orig_fn.is_operator);
    ExprLoweringOptions opts;
    opts.site = site;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(synth_fn, opts);
    if (!lowered.ok || !lowered.string_ops.empty()) {
        return false;
    }
    std::vector<const DeviceColumn *> col_ptrs;
    col_ptrs.reserve(lowered.inputs.size());
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        if (!lowered.inputs[i].is_bound_ref || lowered.inputs[i].ref_index >= ptrs.size()) {
            return false;
        }
        col_ptrs.push_back(ptrs[lowered.inputs[i].ref_index]);
    }
    out_col = RunCompiledProgramOnGpu(state, lowered.program, col_ptrs, src_col.logical_type);
    return true;
}

bool TryEvalGeneralTimeBucketOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundFunctionExpression &fn, ExprLoweringSite site,
                                   DeviceColumn &out_col) {
    if ((fn.children.size() != 2u && fn.children.size() != 3u) || !fn.children[0] || !fn.children[1]) {
        return false;
    }
    const LogicalTypeId sid = fn.children[1]->return_type.id();
    const LogicalTypeId rid = fn.return_type.id();
    if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP &&
         sid != LogicalTypeId::TIMESTAMP_TZ) ||
        rid != sid || fn.children[0]->return_type.id() != LogicalTypeId::INTERVAL) {
        return false;
    }
    const uint64_t n = input.row_count;
    if (n == 0ULL) {
        out_col = MakeEmptyColumnForType(fn.return_type, state.device_id);
        return true;
    }

    bool iv_null = false;
    interval_t const_iv;
    const bool iv_is_const = expr_lower_detail::TryExtractConstInterval(*fn.children[0], iv_null, const_iv);
    const bool has_arg2 = (fn.children.size() == 3u && fn.children[2] != nullptr);
    const LogicalTypeId id2 = has_arg2 ? fn.children[2]->return_type.id() : LogicalTypeId::INVALID;
    const bool arg2_is_iv = has_arg2 && (id2 == LogicalTypeId::INTERVAL);
    const bool arg2_is_tz = has_arg2 && (id2 == LogicalTypeId::VARCHAR) &&
                            (sid == LogicalTypeId::TIMESTAMP_TZ);
    const bool arg2_is_origin = has_arg2 && (id2 == sid);
    if (has_arg2 && !arg2_is_iv && !arg2_is_tz && !arg2_is_origin) {
        return false;
    }

    bool off_null = false;
    interval_t const_off;
    const bool off_is_const =
        arg2_is_iv && expr_lower_detail::TryExtractConstInterval(*fn.children[2], off_null, const_off);
    bool tz_null = false;
    std::string const_tz;
    const bool tz_is_const =
        arg2_is_tz && expr_lower_detail::TryExtractConstVarchar(*fn.children[2], tz_null, const_tz);

    if (iv_is_const && (!arg2_is_iv || off_is_const) && (!arg2_is_tz || tz_is_const)) {
        if (iv_null || (arg2_is_iv && off_null) || (arg2_is_tz && tz_null)) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id);
            return true;
        }
        DeviceColumn src_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn orig_col;
        const DeviceColumn *orig_ptr = nullptr;
        if (arg2_is_origin) {
            orig_col = EvaluateExprOnGpu(state, input, *fn.children[2], site);
            orig_ptr = &orig_col;
        }
        return EvalConstTimeBucketColsOnGpu(state, fn, const_iv, src_col, orig_ptr,
                                            arg2_is_iv ? &const_off : nullptr,
                                            arg2_is_tz ? &const_tz : nullptr, site, out_col);
    }

    // Dynamic bucket interval / dynamic offset / dynamic timezone dispatch via distinct GPU groups.
    DeviceColumn src_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    DeviceColumn orig_col;
    const DeviceColumn *orig_ptr = nullptr;
    if (arg2_is_origin) {
        orig_col = EvaluateExprOnGpu(state, input, *fn.children[2], site);
        orig_ptr = &orig_col;
    }
    DeviceColumn src_nn = expr_eval_detail::EvalUnaryVmOp(
        state, TENZZA_EOP_IS_NOT_NULL, src_col, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);

    std::vector<DeviceColumn> dyn_keys;
    int idx_iv = -1, idx_off = -1, idx_tz = -1;
    if (!iv_is_const) {
        DeviceColumn iv_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn null_iv = MakeAllNullColumnOnGpu(LogicalType::INTERVAL, n, state.device_id);
        idx_iv = static_cast<int>(dyn_keys.size());
        dyn_keys.push_back(
            expr_eval_detail::EvalCaseWhenVmOp(state, src_nn, iv_col, null_iv, LogicalType::INTERVAL));
    }
    if (arg2_is_iv && !off_is_const) {
        DeviceColumn off_col = EvaluateExprOnGpu(state, input, *fn.children[2], site);
        DeviceColumn null_iv = MakeAllNullColumnOnGpu(LogicalType::INTERVAL, n, state.device_id);
        idx_off = static_cast<int>(dyn_keys.size());
        dyn_keys.push_back(
            expr_eval_detail::EvalCaseWhenVmOp(state, src_nn, off_col, null_iv, LogicalType::INTERVAL));
    }
    if (arg2_is_tz && !tz_is_const) {
        DeviceColumn tz_col = EvaluateExprOnGpu(state, input, *fn.children[2], site);
        DeviceColumn null_tz = MakeAllNullColumnOnGpu(LogicalType::VARCHAR, n, state.device_id);
        idx_tz = static_cast<int>(dyn_keys.size());
        dyn_keys.push_back(
            expr_eval_detail::EvalCaseWhenVmOp(state, src_nn, tz_col, null_tz, LogicalType::VARCHAR));
    }
    if (iv_is_const && iv_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id);
        return true;
    }
    if ((arg2_is_iv && off_is_const && off_null) || (arg2_is_tz && tz_is_const && tz_null)) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id);
        return true;
    }

    DeviceColumn dense_gid;
    std::vector<DeviceColumn> uniq_keys;
    uint64_t num_groups = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, dyn_keys, n, dense_gid, uniq_keys, num_groups)) {
        return false;
    }

    std::vector<interval_t> g_ivs(static_cast<size_t>(num_groups), const_iv);
    std::vector<interval_t> g_offs(static_cast<size_t>(num_groups), const_off);
    std::vector<std::string> g_tzs(static_cast<size_t>(num_groups), const_tz);
    std::vector<bool> g_valid(static_cast<size_t>(num_groups), true);

    if (idx_iv >= 0) {
        HostColumnSlab slab;
        DownloadColumnSlabToHost(uniq_keys[static_cast<size_t>(idx_iv)], 0ULL, num_groups,
                                 state.device_id, slab);
        Vector v(LogicalType::INTERVAL, static_cast<idx_t>(num_groups));
        CopyHostSlabToVector(slab, 0ULL, num_groups, v);
        UnifiedVectorFormat vd;
        v.ToUnifiedFormat(static_cast<idx_t>(num_groups), vd);
        const interval_t *p = UnifiedVectorFormat::GetData<interval_t>(vd);
        for (uint64_t g = 0ULL; g < num_groups; ++g) {
            const idx_t s = vd.sel->get_index(static_cast<idx_t>(g));
            if (!vd.validity.RowIsValid(s)) {
                g_valid[static_cast<size_t>(g)] = false;
            } else {
                g_ivs[static_cast<size_t>(g)] = p[s];
            }
        }
    }
    if (idx_off >= 0) {
        HostColumnSlab slab;
        DownloadColumnSlabToHost(uniq_keys[static_cast<size_t>(idx_off)], 0ULL, num_groups,
                                 state.device_id, slab);
        Vector v(LogicalType::INTERVAL, static_cast<idx_t>(num_groups));
        CopyHostSlabToVector(slab, 0ULL, num_groups, v);
        UnifiedVectorFormat vd;
        v.ToUnifiedFormat(static_cast<idx_t>(num_groups), vd);
        const interval_t *p = UnifiedVectorFormat::GetData<interval_t>(vd);
        for (uint64_t g = 0ULL; g < num_groups; ++g) {
            const idx_t s = vd.sel->get_index(static_cast<idx_t>(g));
            if (!vd.validity.RowIsValid(s)) {
                g_valid[static_cast<size_t>(g)] = false;
            } else {
                g_offs[static_cast<size_t>(g)] = p[s];
            }
        }
    }
    if (idx_tz >= 0) {
        HostColumnSlab slab;
        DownloadColumnSlabToHost(uniq_keys[static_cast<size_t>(idx_tz)], 0ULL, num_groups,
                                 state.device_id, slab);
        Vector v(LogicalType::VARCHAR, static_cast<idx_t>(num_groups));
        CopyHostSlabToVector(slab, 0ULL, num_groups, v);
        UnifiedVectorFormat vd;
        v.ToUnifiedFormat(static_cast<idx_t>(num_groups), vd);
        const string_t *p = UnifiedVectorFormat::GetData<string_t>(vd);
        for (uint64_t g = 0ULL; g < num_groups; ++g) {
            const idx_t s = vd.sel->get_index(static_cast<idx_t>(g));
            if (!vd.validity.RowIsValid(s)) {
                g_valid[static_cast<size_t>(g)] = false;
            } else {
                g_tzs[static_cast<size_t>(g)] = p[s].GetString();
            }
        }
    }

    DeviceColumn acc = MakeAllNullColumnOnGpu(fn.return_type, n, state.device_id);
    DeviceColumn null_src = MakeAllNullColumnOnGpu(src_col.logical_type, n, state.device_id);
    for (uint64_t g = 0ULL; g < num_groups; ++g) {
        if (!g_valid[static_cast<size_t>(g)]) continue;
        DeviceColumn cg = MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(g)),
                                                  LogicalType::BIGINT, n, state.device_id);
        DeviceColumn match = expr_eval_detail::EvalBinaryVmOp(
            state, TENZZA_EOP_EQUAL, dense_gid, cg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        DeviceColumn masked_src = expr_eval_detail::EvalCaseWhenVmOp(state, match, src_col,
                                                                     null_src, src_col.logical_type);
        DeviceColumn part_res;
        if (!EvalConstTimeBucketColsOnGpu(state, fn, g_ivs[static_cast<size_t>(g)], masked_src,
                                          orig_ptr,
                                          arg2_is_iv ? &g_offs[static_cast<size_t>(g)] : nullptr,
                                          arg2_is_tz ? &g_tzs[static_cast<size_t>(g)] : nullptr,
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
        bool unit_null = false;
        std::string unit_str;
        const bool is_const_unit =
            expr_lower_detail::TryExtractConstVarchar(*fn.children[0], unit_null, unit_str);
        if (arg_id == LogicalTypeId::INTERVAL) {
            if (rid == LogicalTypeId::INTERVAL) {
                if (!is_const_unit || unit_null) {
                    supported = true;
                } else {
                    const std::string lu = expr_lower_detail::NormalizeDatePartUnit(unit_str);
                    supported = IsSupportedDateTruncUnit(lu);
                }
            }
        } else if (arg_id == LogicalTypeId::TIMESTAMP_TZ) {
            if (rid == LogicalTypeId::TIMESTAMP_TZ) {
                if (!is_const_unit) {
                    supported = (GetM6LongTailApi().eval_tzdb_zone != nullptr);
                } else if (unit_null) {
                    supported = true;
                } else {
                    const std::string lu = expr_lower_detail::NormalizeDatePartUnit(unit_str);
                    if (IsSubSecDateTruncUnit(lu)) {
                        supported = true;
                    } else if (IsSupportedDateTruncUnit(lu) &&
                               GetM6LongTailApi().eval_tzdb_zone != nullptr) {
                        supported = true;
                    }
                }
            }
        } else if (IsDateTruncTemporalRetId(rid) && rid != LogicalTypeId::TIMESTAMP_TZ) {
            if (!is_const_unit || unit_null) {
                supported = true;
            } else {
                const std::string lu = expr_lower_detail::NormalizeDatePartUnit(unit_str);
                if (IsSubSecDateTruncUnit(lu)) {
                    supported = true;
                } else if (IsSubDayDateTruncUnit(lu)) {
                    supported = (rid != LogicalTypeId::DATE);
                } else if (IsCalendarDateTruncUnit(lu)) {
                    supported = true;
                }
            }
        }
    }
    if (!supported) {
        fail_reason =
            "UNSUPPORTED_DATE_TRUNC: unsupported DATE_TRUNC unit or argument/return type";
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
    if ((fn.children.size() != 2u && fn.children.size() != 3u) ||
        !fn.children[0] || !fn.children[1]) {
        return true;
    }
    if (fn.children[0]->return_type.id() != LogicalTypeId::INTERVAL) {
        return true;
    }
    const LogicalTypeId sid = fn.children[1]->return_type.id();
    const LogicalTypeId rid = fn.return_type.id();
    if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP &&
         sid != LogicalTypeId::TIMESTAMP_TZ) ||
        rid != sid) {
        return true;
    }

    bool iv_null = false;
    interval_t iv;
    const bool iv_const = expr_lower_detail::TryExtractConstInterval(*fn.children[0], iv_null, iv);
    if (!iv_const) {
        child_indices_to_validate.push_back(0u);
    }
    child_indices_to_validate.push_back(1u);

    if (fn.children.size() == 3u && fn.children[2]) {
        const LogicalTypeId id2 = fn.children[2]->return_type.id();
        if (id2 == LogicalTypeId::INTERVAL) {
            bool off_null = false;
            interval_t off_iv;
            if (!expr_lower_detail::TryExtractConstInterval(*fn.children[2], off_null, off_iv)) {
                child_indices_to_validate.push_back(2u);
            }
        } else if (id2 == sid) {
            child_indices_to_validate.push_back(2u);
        } else if (id2 == LogicalTypeId::VARCHAR && sid == LogicalTypeId::TIMESTAMP_TZ &&
                   GetM6LongTailApi().eval_tzdb_zone != nullptr) {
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
    if (!IsTemporalExtractOrTruncFuncName(lname, fn.children.size())) {
        return false;
    }

    if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        IsDateTruncTemporalArgId(fn.children[1]->return_type.id())) {
        bool u_null = false;
        std::string u_str;
        if (!expr_lower_detail::TryExtractConstVarchar(*fn.children[0], u_null, u_str)) {
            return TryEvalDynamicUnitDateTruncOnGpu(state, input, fn, site, out_col);
        }
        if (u_null) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        const std::string lu = expr_lower_detail::NormalizeDatePartUnit(u_str);
        const LogicalTypeId arg_id = fn.children[1]->return_type.id();
        if (arg_id == LogicalTypeId::INTERVAL ||
            arg_id == LogicalTypeId::TIMESTAMP_SEC ||
            arg_id == LogicalTypeId::TIMESTAMP_MS ||
            arg_id == LogicalTypeId::TIMESTAMP_NS ||
            (arg_id == LogicalTypeId::TIMESTAMP_TZ && !IsSubSecDateTruncUnit(lu))) {
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            return EvalConstUnitDateTruncColOnGpu(state, fn, lu, src, fn.return_type, site,
                                                  out_col);
        }
    }

    if (lname == "time_bucket") {
        return TryEvalGeneralTimeBucketOnGpu(state, input, fn, site, out_col);
    }

    if (lname == "+" || lname == "-") {
        if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
        const LogicalTypeId l_id = fn.children[0]->return_type.id();
        const LogicalTypeId r_id = fn.children[1]->return_type.id();
        const LogicalTypeId ret_id = fn.return_type.id();

        // INTERVAL +/- INTERVAL -> INTERVAL (also used by ORDER BY INTERVAL RANGE BETWEEN).
        if (l_id == LogicalTypeId::INTERVAL && r_id == LogicalTypeId::INTERVAL &&
            ret_id == LogicalTypeId::INTERVAL) {
            DeviceColumn lcol = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn rcol = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            out_col = EvalIntervalAddSubOnGpu(state, lcol, rcol, lname == "+");
            return true;
        }

        // DATE + TIME_TZ / TIME_TZ + DATE -> TIMESTAMP_TZ (used by ORDER BY TIMETZ RANGE BETWEEN).
        if (lname == "+" && ret_id == LogicalTypeId::TIMESTAMP_TZ &&
            ((l_id == LogicalTypeId::DATE && r_id == LogicalTypeId::TIME_TZ) ||
             (l_id == LogicalTypeId::TIME_TZ && r_id == LogicalTypeId::DATE))) {
            const Expression &date_expr =
                (l_id == LogicalTypeId::DATE) ? *fn.children[0] : *fn.children[1];
            const Expression &tmz_expr =
                (l_id == LogicalTypeId::TIME_TZ) ? *fn.children[0] : *fn.children[1];
            DeviceColumn dcol = EvaluateExprOnGpu(state, input, date_expr, site);
            DeviceColumn tcol = EvaluateExprOnGpu(state, input, tmz_expr, site);
            out_col = EvalDatePlusTimeTzOnGpu(state, dcol, tcol);
            return true;
        }

        const bool is_date_sub_date =
            (lname == "-" && l_id == LogicalTypeId::DATE && r_id == LogicalTypeId::DATE &&
             ret_id == LogicalTypeId::BIGINT);
        const bool is_date_int =
            (ret_id == LogicalTypeId::DATE &&
             ((l_id == LogicalTypeId::DATE && fn.children[1]->return_type.IsIntegral()) ||
              (lname == "+" && r_id == LogicalTypeId::DATE &&
               fn.children[0]->return_type.IsIntegral())));
        bool is_temporal_const_interval = false;
        if (ret_id == LogicalTypeId::TIMESTAMP || ret_id == LogicalTypeId::DATE) {
            const Expression *t_arg = nullptr;
            const Expression *iv_arg = nullptr;
            if ((l_id == LogicalTypeId::DATE || l_id == LogicalTypeId::TIMESTAMP) &&
                r_id == LogicalTypeId::INTERVAL) {
                t_arg = fn.children[0].get();
                iv_arg = fn.children[1].get();
            } else if (lname == "+" && l_id == LogicalTypeId::INTERVAL &&
                       (r_id == LogicalTypeId::DATE || r_id == LogicalTypeId::TIMESTAMP)) {
                t_arg = fn.children[1].get();
                iv_arg = fn.children[0].get();
            }
            if (t_arg != nullptr && iv_arg != nullptr) {
                bool iv_null = false;
                interval_t iv;
                int64_t total_us = 0LL;
                if (expr_lower_detail::TryExtractConstInterval(*iv_arg, iv_null, iv) &&
                    (iv_null ||
                     (expr_lower_detail::TryIntervalFixedMicros(iv.days, iv.micros, total_us) &&
                      (ret_id == LogicalTypeId::TIMESTAMP ||
                       (t_arg->return_type.id() == LogicalTypeId::DATE && iv.micros == 0LL))))) {
                    is_temporal_const_interval = true;
                }
            }
        }
        if (!is_date_sub_date && !is_date_int && !is_temporal_const_interval) {
            return false;
        }
    }

    // Build a 1-level synthetic BoundFunctionExpression where constant unit / INTERVAL children
    // remain copied constants and runtime children become BoundReferenceExpressions over already
    // evaluated GPU DeviceColumns.
    vector<unique_ptr<Expression>> synth_children;
    std::vector<DeviceColumn> eval_cols;
    synth_children.reserve(fn.children.size());
    eval_cols.reserve(fn.children.size());

    for (size_t i = 0; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        const Expression &child = *fn.children[i];
        bool keep_const = false;
        if (i == 0u &&
            (lname == "date_part" || lname == "datepart" || lname == "extract" ||
             lname == "date_trunc" || lname == "datetrunc" ||
             lname == "date_diff" || lname == "datediff")) {
            bool u_null = false;
            std::string u_str;
            if (!expr_lower_detail::TryExtractConstVarchar(child, u_null, u_str)) {
                return false;
            }
            keep_const = true;
        } else if ((lname == "+" || lname == "-") &&
                   child.return_type.id() == LogicalTypeId::INTERVAL) {
            bool iv_null = false;
            interval_t iv;
            if (!expr_lower_detail::TryExtractConstInterval(child, iv_null, iv)) {
                return false;
            }
            keep_const = true;
        }

        if (keep_const) {
            synth_children.push_back(child.Copy());
        } else {
            const idx_t ref_idx = static_cast<idx_t>(eval_cols.size());
            eval_cols.push_back(EvaluateExprOnGpu(state, input, child, site));
            synth_children.push_back(make_uniq<BoundReferenceExpression>(child.return_type, ref_idx));
        }
    }

    unique_ptr<FunctionData> bind_copy = fn.bind_info ? fn.bind_info->Copy() : nullptr;
    BoundFunctionExpression synth_fn(fn.return_type, fn.function, std::move(synth_children),
                                     std::move(bind_copy), fn.is_operator);

    ExprLoweringOptions opts;
    opts.site = site;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(synth_fn, opts);
    if (!lowered.ok || !lowered.string_ops.empty()) {
        return false;
    }

    std::vector<const DeviceColumn *> col_ptrs;
    col_ptrs.reserve(lowered.inputs.size());
    for (size_t i = 0; i < lowered.inputs.size(); ++i) {
        if (!lowered.inputs[i].is_bound_ref || lowered.inputs[i].ref_index >= eval_cols.size()) {
            return false;
        }
        col_ptrs.push_back(&eval_cols[lowered.inputs[i].ref_index]);
    }
    out_col = RunCompiledProgramOnGpu(state, lowered.program, col_ptrs, fn.return_type);
    return true;
}

} // namespace tenzza
} // namespace duckdb
