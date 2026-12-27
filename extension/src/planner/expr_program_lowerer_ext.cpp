// SPDX-License-Identifier: Apache-2.0
// Calendar interval arithmetic and cancellation mapping changes are licensed under LicenseRef-MITNAR-1.0.
// Extended DuckDB 1.3.0 C++11 expression lowering (temporal/interval, math,
// scale-aware DECIMAL ROUND/TRUNC, checked TRY_CAST, SQL boolean tests,
// delimited-capture parser, LIKE parser, and DuckDB status-to-exception mapping).
// Strict -std=c++11.

#include "planner/expr_program_lowerer.hpp"
#include "planner/expr_cast_policy.hpp"
#include "plan/func_alias_canonical.hpp"
#include "tenzza_version.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace duckdb {
namespace tenzza {

namespace {

bool IsSignedIntDTypeExt(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 ||
           dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
}

bool IsUnsignedIntDTypeExt(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64;
}

bool IsIntegerDTypeExt(TenzzaDType dt) {
    return IsSignedIntDTypeExt(dt) || IsUnsignedIntDTypeExt(dt);
}

bool IsFloatDTypeExt(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

bool IsNumeric64DTypeExt(TenzzaDType dt) {
    return IsIntegerDTypeExt(dt) || IsFloatDTypeExt(dt);
}

bool IsPlainNumericLogicalTypeExt(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
        return true;
    default:
        return false;
    }
}

bool IsSignedIntOrDecExt(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::HUGEINT || id == LogicalTypeId::DECIMAL;
}

bool IsAnyIntOrDecExt(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return IsSignedIntOrDecExt(t) || id == LogicalTypeId::UTINYINT ||
           id == LogicalTypeId::USMALLINT || id == LogicalTypeId::UINTEGER ||
           id == LogicalTypeId::UBIGINT;
}

bool IsFloatLogicalTypeExt(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id == LogicalTypeId::FLOAT || id == LogicalTypeId::DOUBLE;
}

bool IsSignedInt64LogicalTypeExt(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT;
}

bool IsFixedInt64LogicalTypeExt(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return IsSignedInt64LogicalTypeExt(t) || id == LogicalTypeId::UTINYINT ||
           id == LogicalTypeId::USMALLINT || id == LogicalTypeId::UINTEGER ||
           id == LogicalTypeId::UBIGINT;
}

bool IsFixedScalar64LogicalTypeExt(const LogicalType &t) {
    return ResolveColumnType(t).InlineFixed64();
}

bool IsDistinctFromSupportedTypeExt(const LogicalType &t) {
    const auto info = ResolveColumnType(t);
    return info.Supported() && info.dtype != TENZZA_DTYPE_VARCHAR;
}

bool TryExtractConstBoolExt(const Expression &expr, bool &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull() || c.return_type.id() != LogicalTypeId::BOOLEAN) {
        return false;
    }
    out_val = BooleanValue::Get(c.value);
    return true;
}

// Unwraps both plain integral constants and DuckDB's unoptimized interval wrappers
// such as `CAST(trunc(CAST(1 AS DOUBLE)) AS INTEGER)`.
bool TryExtractConstIntervalInt64(const Expression &expr, int64_t &out_val) {
    if (expr_lower_detail::TryExtractConstInt64(expr, out_val)) {
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &cast = expr.Cast<BoundCastExpression>();
        if (!cast.try_cast && cast.child) {
            return TryExtractConstIntervalInt64(*cast.child, out_val);
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalFuncName(fn);
        if (lname == "trunc" && fn.children.size() == 1 && fn.children[0]) {
            return TryExtractConstIntervalInt64(*fn.children[0], out_val);
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
        if (c.value.IsNull()) {
            return false;
        }
        if (c.return_type.id() == LogicalTypeId::DOUBLE ||
            c.return_type.id() == LogicalTypeId::FLOAT) {
            const double d = c.value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
            if (!std::isfinite(d)) {
                return false;
            }
            const double tr = std::trunc(d);
            if (tr != d || tr < -9007199254740992.0 || tr > 9007199254740992.0) {
                return false;
            }
            out_val = static_cast<int64_t>(tr);
            return true;
        }
    }
    return false;
}

bool TryExtractConstInterval(const Expression &expr, bool &is_null, interval_t &out_iv) {
    return expr_lower_detail::TryExtractConstInterval(expr, is_null, out_iv);
}

bool TryIntervalFixedMicros(int32_t days, int64_t micros, int64_t &out_micros) {
    return expr_lower_detail::TryIntervalFixedMicros(days, micros, out_micros);
}

bool IsAllowedCaptureEscapeChar(char c) {
    return c == '.' || c == '/' || c == '-' || c == '?' ||
           c == ':' || c == '\\' || c == '_' || c == '@' || c == '+' || c == '#';
}

bool ParseCaptureCharClassSet(const std::string &pat, size_t &pos, size_t limit,
                              uint8_t out_set[32], uint8_t &out_len) {
    out_len = 0u;
    while (pos < limit && pat[pos] != ']') {
        uint8_t ch = 0u;
        if (pat[pos] == '\\') {
            if (pos + 1 >= limit || !IsAllowedCaptureEscapeChar(pat[pos + 1])) return false;
            ch = static_cast<uint8_t>(pat[pos + 1]);
            pos += 2;
        } else {
            const char c = pat[pos];
            if (c == '[' || c == '^' || c == '\\') return false;
            if (c == '-' && out_len > 0u && pos + 1 < limit && pat[pos + 1] != ']') {
                return false;
            }
            ch = static_cast<uint8_t>(c);
            pos += 1;
        }
        if (ch < 0x01u || ch > 0x7Fu || ch == static_cast<uint8_t>('\n')) return false;
        bool dup = false;
        for (uint8_t i = 0u; i < out_len; ++i) {
            if (out_set[i] == ch) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            if (out_len >= 32u) return false;
            out_set[out_len++] = ch;
        }
    }
    return out_len > 0u && pos < limit && pat[pos] == ']';
}

bool IsRegexMetaChar(char c) {
    return c == '[' || c == ']' || c == '(' || c == ')' ||
           c == '*' || c == '+' || c == '{' || c == '}' ||
           c == '|' || c == '.' || c == '^' || c == '$' ||
           c == '?' || c == '\\';
}

bool ReadCaptureLiteralByte(const std::string &pat, size_t &pos, size_t limit,
                            uint8_t &out_byte) {
    if (pos >= limit) return false;
    if (pat[pos] == '\\') {
        if (pos + 1 >= limit || !IsAllowedCaptureEscapeChar(pat[pos + 1])) return false;
        out_byte = static_cast<uint8_t>(pat[pos + 1]);
        pos += 2;
        return true;
    }
    if (IsRegexMetaChar(pat[pos])) return false;
    out_byte = static_cast<uint8_t>(pat[pos]);
    pos += 1;
    return true;
}

} // namespace

namespace expr_lower_detail {

bool LowerDateSubHelper(ExprLoweringBuilder &b, const BoundFunctionExpression &fn,
                        uint8_t &out_reg, bool &handled, bool &used_checked_ovf);
bool LowerToTimestampHelper(ExprLoweringBuilder &b, const BoundFunctionExpression &fn,
                            uint8_t &out_reg, bool &handled, bool &used_checked_ovf);
bool LowerEpochUsNsHelper(ExprLoweringBuilder &b, const BoundFunctionExpression &fn,
                          bool is_ns, uint8_t &out_reg, bool &handled, bool &used_checked_ovf);
bool LowerMakeTimestampHelper(ExprLoweringBuilder &b, const BoundFunctionExpression &fn,
                              uint8_t &out_reg, bool &handled, bool &used_checked_ovf);

bool TryExtractConstInterval(const Expression &expr, bool &is_null, interval_t &out_iv) {
    out_iv.months = 0;
    out_iv.days = 0;
    out_iv.micros = 0;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &cast = expr.Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child ||
            expr.return_type.id() != LogicalTypeId::INTERVAL) {
            return false;
        }
        if (cast.child->return_type.id() == LogicalTypeId::INTERVAL) {
            return TryExtractConstInterval(*cast.child, is_null, out_iv);
        }
        bool str_null = false;
        std::string str_val;
        if (TryExtractConstVarchar(*cast.child, str_null, str_val)) {
            is_null = str_null;
            if (is_null) {
                return true;
            }
            return Interval::FromString(str_val, out_iv);
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        expr.return_type.id() == LogicalTypeId::INTERVAL) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.children.size() == 1 && fn.children[0]) {
            const std::string lname = CanonicalFuncName(fn);
            int64_t n = 0LL;
            if (TryExtractConstIntervalInt64(*fn.children[0], n)) {
                is_null = false;
                const int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
                const int64_t kMinI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
                if (lname == "to_months" && n >= kMinI32 && n <= kMaxI32) {
                    out_iv.months = static_cast<int32_t>(n);
                    return true;
                }
                if (lname == "to_quarters" && n >= (kMinI32 / 3LL) && n <= (kMaxI32 / 3LL)) {
                    out_iv.months = static_cast<int32_t>(n * 3LL);
                    return true;
                }
                if (lname == "to_years" && n >= (kMinI32 / 12LL) && n <= (kMaxI32 / 12LL)) {
                    out_iv.months = static_cast<int32_t>(n * 12LL);
                    return true;
                }
                if (lname == "to_decades" && n >= (kMinI32 / 120LL) && n <= (kMaxI32 / 120LL)) {
                    out_iv.months = static_cast<int32_t>(n * 120LL);
                    return true;
                }
                if (lname == "to_centuries" && n >= (kMinI32 / 1200LL) &&
                    n <= (kMaxI32 / 1200LL)) {
                    out_iv.months = static_cast<int32_t>(n * 1200LL);
                    return true;
                }
                if (lname == "to_millennia" && n >= (kMinI32 / 12000LL) &&
                    n <= (kMaxI32 / 12000LL)) {
                    out_iv.months = static_cast<int32_t>(n * 12000LL);
                    return true;
                }
                if (lname == "to_days" && n >= kMinI32 && n <= kMaxI32) {
                    out_iv.days = static_cast<int32_t>(n);
                    return true;
                }
                if (lname == "to_weeks" && n >= (kMinI32 / 7LL) && n <= (kMaxI32 / 7LL)) {
                    out_iv.days = static_cast<int32_t>(n * 7LL);
                    return true;
                }
                if (lname == "to_hours" &&
                    n >= (std::numeric_limits<int64_t>::min() / Interval::MICROS_PER_HOUR) &&
                    n <= (std::numeric_limits<int64_t>::max() / Interval::MICROS_PER_HOUR)) {
                    out_iv.micros = n * Interval::MICROS_PER_HOUR;
                    return true;
                }
                if (lname == "to_minutes" &&
                    n >= (std::numeric_limits<int64_t>::min() / Interval::MICROS_PER_MINUTE) &&
                    n <= (std::numeric_limits<int64_t>::max() / Interval::MICROS_PER_MINUTE)) {
                    out_iv.micros = n * Interval::MICROS_PER_MINUTE;
                    return true;
                }
                if (lname == "to_seconds" &&
                    n >= (std::numeric_limits<int64_t>::min() / Interval::MICROS_PER_SEC) &&
                    n <= (std::numeric_limits<int64_t>::max() / Interval::MICROS_PER_SEC)) {
                    out_iv.micros = n * Interval::MICROS_PER_SEC;
                    return true;
                }
                if (lname == "to_microseconds") {
                    out_iv.micros = n;
                    return true;
                }
            }
        }
        return false;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.return_type.id() != LogicalTypeId::INTERVAL) {
        return false;
    }
    is_null = c.value.IsNull();
    if (!is_null) {
        out_iv = IntervalValue::Get(c.value);
    }
    return true;
}

bool TryIntervalFixedMicros(int32_t days, int64_t micros, int64_t &out_micros) {
    const int64_t kMaxSafeDays = 106751991LL;
    const int64_t d64 = static_cast<int64_t>(days);
    if (d64 > kMaxSafeDays || d64 < -kMaxSafeDays) {
        return false;
    }
    const int64_t day_us = d64 * Interval::MICROS_PER_DAY;
    if ((micros > 0 && day_us > (std::numeric_limits<int64_t>::max() - micros)) ||
        (micros < 0 && day_us < (std::numeric_limits<int64_t>::min() - micros))) {
        return false;
    }
    out_micros = day_us + micros;
    return true;
}

namespace {

bool EmitCheckedDateToTimestampCast(ExprLoweringBuilder &b, uint8_t dreg, uint8_t &out_ts_reg) {
    uint64_t cast_meta = 0ULL;
    if (!PlanGpuCast(LogicalType::DATE, LogicalType::TIMESTAMP, cast_meta)) {
        return b.Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                      "DATE->TIMESTAMP cast metadata unavailable");
    }
    const uint8_t cflags =
        static_cast<uint8_t>(expr_cast::kLogicalCast | TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    return b.EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, dreg, 0u, 0u, cflags, 0u,
                                     0LL, cast_meta),
                       out_ts_reg);
}

// Checked finite DATE (I32) or TIMESTAMP (I64) +/- constant delta, preserving NULL and +/-infinity
// sentinels while rejecting finite sums overflowing or colliding with +/-INT_MAX or INT_MIN.
// Uses aux_u8=1 temporal sentinel-preserving mode on TENZZA_EOP_ADD / TENZZA_EOP_SUBTRACT.
bool EmitCheckedFiniteTemporalAddSub(ExprLoweringBuilder &b, TenzzaDType dt, TenzzaExprOp arith_op,
                                     uint8_t src_reg, int64_t delta, uint8_t &out_reg) {
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    const bool is_i32 = (dt == TENZZA_DTYPE_I32);
    uint8_t c_delta = 0u;
    if (!(is_i32 ? b.EmitConstI32(static_cast<int32_t>(delta), c_delta)
                 : b.EmitConstI64(delta, c_delta))) {
        return false;
    }
    return b.EmitInstr(MakeExprInstr(arith_op, dt, src_reg, c_delta, 0u, ov_fl, 1u), out_reg);
}

} // namespace

bool ExprLoweringBuilder::LowerTemporalFunction(const BoundFunctionExpression &fn,
                                                const std::string &lname, uint8_t &out_reg,
                                                bool &handled) {
    handled = false;

    if (lname == "last_day") {
        return LowerLastDay(fn, out_reg, handled);
    }
    if (lname == "time_bucket") {
        return LowerTimeBucket(fn, out_reg, handled);
    }

    // Native DATE - DATE -> BIGINT and DATE +/- INTEGER|BIGINT -> DATE (and INT + DATE -> DATE).
    if ((lname == "-" || lname == "+") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1]) {
        const LogicalTypeId l_id = fn.children[0]->return_type.id();
        const LogicalTypeId r_id = fn.children[1]->return_type.id();
        const LogicalTypeId ret_id = fn.return_type.id();
        const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);

        if (lname == "-" && l_id == LogicalTypeId::DATE && r_id == LogicalTypeId::DATE &&
            ret_id == LogicalTypeId::BIGINT) {
            handled = true;
            uint8_t lr = 0u, rr = 0u, l64 = 0u, r64 = 0u;
            if (!LowerNode(*fn.children[0], lr) || !LowerNode(*fn.children[1], rr) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, lr, 0u, 0u, 0u,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                           l64) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, rr, 0u, 0u, 0u,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                           r64)) {
                return false;
            }
            out.has_checked_overflow = true;
            return EmitInstr(
                MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, l64, r64, 0u, ov_fl), out_reg);
        }

        const Expression *date_arg = nullptr;
        const Expression *int_arg = nullptr;
        if (ret_id == LogicalTypeId::DATE && l_id == LogicalTypeId::DATE &&
            IsSignedInt64LogicalTypeExt(fn.children[1]->return_type)) {
            date_arg = fn.children[0].get();
            int_arg = fn.children[1].get();
        } else if (ret_id == LogicalTypeId::DATE && lname == "+" &&
                   r_id == LogicalTypeId::DATE &&
                   IsSignedInt64LogicalTypeExt(fn.children[0]->return_type)) {
            date_arg = fn.children[1].get();
            int_arg = fn.children[0].get();
        }
        if (date_arg != nullptr && int_arg != nullptr) {
            handled = true;
            uint8_t dreg = 0u, nreg = 0u;
            if (!LowerNode(*date_arg, dreg) || !LowerNode(*int_arg, nreg)) {
                return false;
            }
            const TenzzaExprOp aop = (lname == "+") ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT;
            const TenzzaDType ndt = RegDType(nreg);
            out.has_checked_overflow = true;
            if (ndt != TENZZA_DTYPE_I64) {
                uint8_t n32 = nreg;
                if (ndt != TENZZA_DTYPE_I32) {
                    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I32, nreg, 0u, 0u,
                                                 0u, static_cast<uint8_t>(ndt)),
                                   n32)) {
                        return false;
                    }
                }
                return EmitInstr(MakeExprInstr(aop, TENZZA_DTYPE_I32, dreg, n32, 0u, ov_fl, 1u),
                                 out_reg);
            }
            int64_t n_const_val = 0LL;
            if (TryExtractConstInt64(*int_arg, n_const_val) &&
                n_const_val >= static_cast<int64_t>(std::numeric_limits<int32_t>::min()) &&
                n_const_val <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                return EmitCheckedFiniteTemporalAddSub(*this, TENZZA_DTYPE_I32, aop, dreg,
                                                       n_const_val, out_reg);
            }
            uint8_t y = 0u, is_nf = 0u, z32 = 0u, safe_d = 0u, inf_or_null = 0u;
            uint8_t d64 = 0u, z64 = 0u, safe_n64 = 0u, s64 = 0u, sum32 = 0u;
            uint8_t has_rhs = 0u, null32 = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, dreg, 0u, 0u,
                                         0u, static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                           y) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, y), is_nf) ||
                !EmitConstI32(0, z32) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I32, is_nf, z32, dreg),
                           safe_d) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NOT_NULL, TENZZA_DTYPE_BOOL, nreg),
                           has_rhs) ||
                !EmitNullConst(LogicalType::DATE, null32) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I32, has_rhs, dreg,
                                         null32),
                           inf_or_null) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, safe_d, 0u, 0u, 0u,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                           d64) ||
                !EmitConstI64(0LL, z64) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, z64, nreg),
                           safe_n64) ||
                !EmitInstr(MakeExprInstr(aop, TENZZA_DTYPE_I64, d64, safe_n64, 0u, ov_fl), s64) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I32, s64, 0u, 0u, ov_fl,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                           sum32)) {
                return false;
            }
            uint8_t abs_s = 0u, c1 = 0u, abs_p1 = 0u, chk_z = 0u, sum32_chk = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ABS, TENZZA_DTYPE_I32, sum32, 0u, 0u, ov_fl),
                           abs_s) ||
                !EmitConstI32(1, c1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I32, abs_s, c1, 0u, ov_fl),
                           abs_p1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I32, abs_p1, abs_p1),
                           chk_z) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I32, sum32, chk_z),
                           sum32_chk)) {
                return false;
            }
            return EmitInstr(
                MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I32, is_nf, inf_or_null, sum32_chk),
                out_reg);
        }
    }

    // EPOCH_MS(int_ms) -> TIMESTAMP microseconds (opcode 81).
    if (lname == "epoch_ms" && fn.children.size() == 1 && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::TIMESTAMP &&
        IsFixedInt64LogicalTypeExt(fn.children[0]->return_type)) {
        handled = true;
        uint8_t sreg = 0u;
        if (!LowerNode(*fn.children[0], sreg)) {
            return false;
        }
        const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        out.has_checked_overflow = true;
        return EmitInstr(
            MakeExprInstr(TENZZA_EOP_EPOCH_MS, TENZZA_DTYPE_I64, sreg, 0u, 0u, ov_fl), out_reg);
    }

    // MAKE_DATE(year, month, day) -> DATE days (opcode 82).
    if (lname == "make_date" && fn.children.size() == 3 &&
        fn.children[0] && fn.children[1] && fn.children[2] &&
        fn.return_type.id() == LogicalTypeId::DATE &&
        IsFixedInt64LogicalTypeExt(fn.children[0]->return_type) &&
        IsFixedInt64LogicalTypeExt(fn.children[1]->return_type) &&
        IsFixedInt64LogicalTypeExt(fn.children[2]->return_type)) {
        handled = true;
        uint8_t yreg = 0u, mreg = 0u, dreg = 0u;
        if (!LowerNode(*fn.children[0], yreg) ||
            !LowerNode(*fn.children[1], mreg) ||
            !LowerNode(*fn.children[2], dreg)) {
            return false;
        }
        const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        out.has_checked_overflow = true;
        return EmitInstr(
            MakeExprInstr(TENZZA_EOP_MAKE_DATE, TENZZA_DTYPE_I32, yreg, mreg, dreg, ov_fl), out_reg);
    }

    // Constant INTERVAL arithmetic (including calendar months + fixed days/micros) with TIMESTAMP or DATE.
    if ((lname == "+" || lname == "-") && fn.children.size() == 2 &&
        fn.children[0] && fn.children[1]) {
        const LogicalTypeId l_id = fn.children[0]->return_type.id();
        const LogicalTypeId r_id = fn.children[1]->return_type.id();
        const Expression *temporal_arg = nullptr;
        const Expression *interval_arg = nullptr;
        if ((l_id == LogicalTypeId::TIMESTAMP || l_id == LogicalTypeId::DATE) &&
            r_id == LogicalTypeId::INTERVAL) {
            temporal_arg = fn.children[0].get();
            interval_arg = fn.children[1].get();
        } else if (lname == "+" && l_id == LogicalTypeId::INTERVAL &&
                   (r_id == LogicalTypeId::TIMESTAMP || r_id == LogicalTypeId::DATE)) {
            temporal_arg = fn.children[1].get();
            interval_arg = fn.children[0].get();
        }
        if (temporal_arg != nullptr && interval_arg != nullptr) {
            const LogicalTypeId ret_id = fn.return_type.id();
            if (ret_id != LogicalTypeId::TIMESTAMP && ret_id != LogicalTypeId::DATE) {
                return true;
            }
            bool iv_null = false;
            interval_t iv;
            if (!TryExtractConstInterval(*interval_arg, iv_null, iv)) {
                return true;
            }
            if (iv_null) {
                handled = true;
                return EmitNullConst(fn.return_type, out_reg);
            }
            // Months and a later displacement can cancel outside the
            // TIMESTAMP domain. Keep the combined calculation in DATE
            // space unless the separate shifts are monotone. Subtraction
            // also inverts each component at its original integer width.
            const bool positive = iv.months > 0 || iv.days > 0 || iv.micros > 0;
            const bool negative = iv.months < 0 || iv.days < 0 || iv.micros < 0;
            const bool invert_min = lname == "-" &&
                (iv.months == std::numeric_limits<int32_t>::min() ||
                 iv.days == std::numeric_limits<int32_t>::min() ||
                 iv.micros == std::numeric_limits<int64_t>::min());
            if (ret_id == LogicalTypeId::TIMESTAMP && ((positive && negative) || invert_min)) {
                handled = true;
                return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                            "timestamp interval arithmetic requires calendar evaluation");
            }
            int64_t total_micros = 0LL;
            if (!TryIntervalFixedMicros(iv.days, iv.micros, total_micros)) {
                return true;
            }
            const TenzzaExprOp arith_op = (lname == "+") ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT;
            const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);

            if (iv.months != 0) {
                const int64_t eff_months = (lname == "+")
                                               ? static_cast<int64_t>(iv.months)
                                               : -static_cast<int64_t>(iv.months);
                if (ret_id == LogicalTypeId::DATE) {
                    if (temporal_arg->return_type.id() != LogicalTypeId::DATE ||
                        iv.micros != 0LL) {
                        return true;
                    }
                    handled = true;
                    uint8_t dreg = 0u, mreg = 0u;
                    if (!LowerNode(*temporal_arg, dreg)) {
                        return false;
                    }
                    out.has_checked_overflow = true;
                    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD_MONTHS_INTERVAL, TENZZA_DTYPE_I32,
                                                 dreg, 0xFFu, 0u, ov_fl, 0u, eff_months, 0ULL),
                                   mreg)) {
                        return false;
                    }
                    if (iv.days == 0) {
                        out_reg = mreg;
                        return true;
                    }
                    return EmitCheckedFiniteTemporalAddSub(*this, TENZZA_DTYPE_I32, arith_op, mreg,
                                                           static_cast<int64_t>(iv.days), out_reg);
                }

                handled = true;
                uint8_t treg = 0u, mreg = 0u;
                if (!LowerNode(*temporal_arg, treg)) {
                    return false;
                }
                out.has_checked_overflow = true;
                if (temporal_arg->return_type.id() == LogicalTypeId::DATE) {
                    if (!EmitCheckedDateToTimestampCast(*this, treg, treg)) {
                        return false;
                    }
                }
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD_MONTHS_INTERVAL, TENZZA_DTYPE_I64,
                                             treg, 0xFFu, 0u, ov_fl, 0u, eff_months, 0ULL),
                               mreg)) {
                    return false;
                }
                if (total_micros == 0LL) {
                    out_reg = mreg;
                    return true;
                }
                return EmitCheckedFiniteTemporalAddSub(*this, TENZZA_DTYPE_I64, arith_op, mreg,
                                                       total_micros, out_reg);
            }

            if (ret_id == LogicalTypeId::DATE) {
                if (temporal_arg->return_type.id() != LogicalTypeId::DATE ||
                    iv.micros != 0LL) {
                    return true;
                }
                handled = true;
                uint8_t dreg = 0u;
                if (!LowerNode(*temporal_arg, dreg)) {
                    return false;
                }
                if (iv.days == 0) {
                    out_reg = dreg;
                    return true;
                }
                out.has_checked_overflow = true;
                return EmitCheckedFiniteTemporalAddSub(*this, TENZZA_DTYPE_I32, arith_op, dreg,
                                                       static_cast<int64_t>(iv.days), out_reg);
            }
            handled = true;
            uint8_t treg = 0u;
            if (!LowerNode(*temporal_arg, treg)) {
                return false;
            }
            if (temporal_arg->return_type.id() == LogicalTypeId::DATE) {
                out.has_checked_overflow = true;
                if (!EmitCheckedDateToTimestampCast(*this, treg, treg)) {
                    return false;
                }
            }
            if (total_micros == 0LL) {
                out_reg = treg;
                return true;
            }
            out.has_checked_overflow = true;
            return EmitCheckedFiniteTemporalAddSub(*this, TENZZA_DTYPE_I64, arith_op, treg,
                                                   total_micros, out_reg);
        }
    }

    // Exact boundary-crossing date_diff / datediff across all calendar and sub-day units.
    if (lname == "date_diff" || lname == "datediff") {
        return LowerDateDiff(fn, out_reg, handled);
    }

    // Complete-elapsed-unit date_sub / datesub across all calendar and sub-day units.
    if (lname == "date_sub" || lname == "datesub") {
        bool used_ovf = false;
        const bool ok = LowerDateSubHelper(*this, fn, out_reg, handled, used_ovf);
        if (used_ovf) out.has_checked_overflow = true;
        return ok;
    }

    // to_timestamp(DOUBLE epoch_sec) -> TIMESTAMPTZ.
    if (lname == "to_timestamp") {
        bool used_ovf = false;
        const bool ok = LowerToTimestampHelper(*this, fn, out_reg, handled, used_ovf);
        if (used_ovf) out.has_checked_overflow = true;
        return ok;
    }

    // epoch_us / epoch_ns over DATE / TIMESTAMP / TIMESTAMPTZ / TIME -> BIGINT.
    if (lname == "epoch_us" || lname == "epoch_ns") {
        bool used_ovf = false;
        const bool ok =
            LowerEpochUsNsHelper(*this, fn, lname == "epoch_ns", out_reg, handled, used_ovf);
        if (used_ovf) out.has_checked_overflow = true;
        return ok;
    }

    // make_timestamp(BIGINT micros) and make_timestamp(y, m, d, H, M, S_double) -> TIMESTAMP.
    if (lname == "make_timestamp") {
        bool used_ovf = false;
        const bool ok = LowerMakeTimestampHelper(*this, fn, out_reg, handled, used_ovf);
        if (used_ovf) out.has_checked_overflow = true;
        return ok;
    }

    const Expression *arg = nullptr;
    TenzzaExprOp op = TENZZA_EOP_EXTRACT_YEAR;
    bool is_date_trunc = false;
    if (fn.children.size() == 1 && fn.children[0]) {
        const std::string nu = NormalizeDatePartUnit(lname);
        bool ext_handled = false;
        if (!LowerExtendedExtract(*fn.children[0], nu, fn.return_type, out_reg, ext_handled)) {
            return false;
        }
        if (ext_handled) {
            handled = true;
            return true;
        }
        if (nu == "year") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_YEAR;
        } else if (nu == "quarter") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_QUARTER;
        } else if (nu == "month") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_MONTH;
        } else if (nu == "day") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_DAY;
        } else if (nu == "hour") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_HOUR;
        } else if (nu == "minute") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_MINUTE;
        } else if (nu == "second") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_SECOND;
        } else if (nu == "dow") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_DOW;
        } else if (nu == "doy") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_DOY;
        } else if (nu == "week") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_WEEK;
        } else if (nu == "epoch") {
            handled = true; arg = fn.children[0].get(); op = TENZZA_EOP_EXTRACT_EPOCH;
        }
    } else if ((lname == "date_part" || lname == "datepart" || lname == "extract" ||
                lname == "date_trunc" || lname == "datetrunc") &&
               fn.children.size() == 2 && fn.children[0] && fn.children[1]) {
        bool unit_null = false; std::string unit;
        if (!TryExtractConstVarchar(*fn.children[0], unit_null, unit)) return true;
        if (unit_null) {
            handled = true;
            return EmitNullConst(fn.return_type, out_reg);
        }
        const std::string lu = NormalizeDatePartUnit(unit);
        const bool is_trunc = (lname == "date_trunc" || lname == "datetrunc");
        if (!is_trunc) {
            bool ext_handled = false;
            if (!LowerExtendedExtract(*fn.children[1], lu, fn.return_type, out_reg, ext_handled)) {
                return false;
            }
            if (ext_handled) {
                handled = true;
                return true;
            }
            if (lu == "year") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_YEAR;
            } else if (lu == "quarter") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_QUARTER;
            } else if (lu == "month") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_MONTH;
            } else if (lu == "day") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_DAY;
            } else if (lu == "hour") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_HOUR;
            } else if (lu == "minute") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_MINUTE;
            } else if (lu == "second") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_SECOND;
            } else if (lu == "dow") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_DOW;
            } else if (lu == "doy") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_DOY;
            } else if (lu == "week") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_WEEK;
            } else if (lu == "epoch") {
                handled = true; arg = fn.children[1].get(); op = TENZZA_EOP_EXTRACT_EPOCH;
            }
        } else {
            bool ext_trunc_handled = false;
            if (!LowerExtendedDateTrunc(*fn.children[1], lu, fn.return_type, out_reg,
                                        ext_trunc_handled)) {
                return false;
            }
            if (ext_trunc_handled) {
                handled = true;
                return true;
            }
            if (lu == "second") {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TENZZA_EOP_DATE_TRUNC_SECOND;
            } else if (lu == "minute") {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TENZZA_EOP_DATE_TRUNC_MINUTE;
            } else if (lu == "hour") {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TENZZA_EOP_DATE_TRUNC_HOUR;
            } else if (lu == "day") {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TENZZA_EOP_DATE_TRUNC_DAY;
            } else if (lu == "week") {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TENZZA_EOP_DATE_TRUNC_WEEK;
            } else if (lu == "month") {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TENZZA_EOP_DATE_TRUNC_MONTH;
            } else if (lu == "quarter") {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TENZZA_EOP_DATE_TRUNC_QUARTER;
            } else if (lu == "year") {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TENZZA_EOP_DATE_TRUNC_YEAR;
            }
        }
    }
    if (!handled) return true;

    const LogicalTypeId sid = arg->return_type.id();
    const LogicalTypeId rid = fn.return_type.id();
    bool ok = false;
    if (is_date_trunc) {
        if (op == TENZZA_EOP_DATE_TRUNC_SECOND || op == TENZZA_EOP_DATE_TRUNC_MINUTE ||
            op == TENZZA_EOP_DATE_TRUNC_HOUR) {
            ok = (sid == LogicalTypeId::TIMESTAMP || sid == LogicalTypeId::DATE) &&
                 (rid == LogicalTypeId::TIMESTAMP);
        } else if (op == TENZZA_EOP_DATE_TRUNC_DAY) {
            ok = (sid == LogicalTypeId::TIMESTAMP || sid == LogicalTypeId::DATE) &&
                 (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP);
        } else {
            ok = (sid == LogicalTypeId::TIMESTAMP || sid == LogicalTypeId::DATE) &&
                 (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP);
        }
    } else if (op == TENZZA_EOP_EXTRACT_EPOCH) {
        ok = (sid == LogicalTypeId::DATE || sid == LogicalTypeId::TIMESTAMP ||
              sid == LogicalTypeId::TIMESTAMP_TZ) &&
             (rid == LogicalTypeId::DOUBLE || rid == LogicalTypeId::FLOAT);
    } else {
        // Calendar extraction from TIMESTAMPTZ uses the session's time zone.
        ok = (sid == LogicalTypeId::DATE || sid == LogicalTypeId::TIMESTAMP) &&
             (rid == LogicalTypeId::BIGINT || rid == LogicalTypeId::INTEGER);
    }
    if (!ok) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    "unsupported temporal argument or return type: " +
                        arg->return_type.ToString() + " -> " + fn.return_type.ToString());
    }
    uint8_t creg = 0;
    if (!LowerNode(*arg, creg)) return false;
    TenzzaDType src_dt = TENZZA_DTYPE_I64, dst_dt = TENZZA_DTYPE_I64;
    uint8_t dw = 0, ds = 0;
    ExprProgramLowerer::TryMapLogicalTypeToDType(arg->return_type, src_dt, dw, ds);
    if (is_date_trunc && rid == LogicalTypeId::TIMESTAMP &&
        (sid == LogicalTypeId::DATE || op == TENZZA_EOP_DATE_TRUNC_DAY)) {
        // Checked DATE -> TIMESTAMP widening matches DuckDB 1.3.0 ConversionException on
        // out-of-timestamp-range finite DATEs while preserving +/-infinity sentinels.
        uint8_t days_reg = creg;
        if (sid == LogicalTypeId::TIMESTAMP ||
            (op != TENZZA_EOP_DATE_TRUNC_SECOND && op != TENZZA_EOP_DATE_TRUNC_MINUTE &&
             op != TENZZA_EOP_DATE_TRUNC_HOUR && op != TENZZA_EOP_DATE_TRUNC_DAY)) {
            if (!EmitInstr(MakeExprInstr(op, TENZZA_DTYPE_I32, creg, 0u, 0u, 0u,
                                         static_cast<uint8_t>(src_dt)),
                           days_reg)) {
                return false;
            }
        }
        out.has_checked_overflow = true;
        return EmitCheckedDateToTimestampCast(*this, days_reg, out_reg);
    }
    if (is_date_trunc) {
        dst_dt = (rid == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    } else {
        ExprProgramLowerer::TryMapLogicalTypeToDType(fn.return_type, dst_dt, dw, ds);
    }
    return EmitInstr(
        MakeExprInstr(op, dst_dt, creg, 0u, 0u, 0u, static_cast<uint8_t>(src_dt)), out_reg);
}

bool ExprLoweringBuilder::LowerCompressedMaterializationIntegralFunction(
    const BoundFunctionExpression &fn, const std::string &lname,
    uint8_t &out_reg, bool &handled) {
    handled = false;
    const bool is_compress =
        (lname == "__internal_compress_integral_utinyint" ||
         lname == "__internal_compress_integral_usmallint" ||
         lname == "__internal_compress_integral_uinteger" ||
         lname == "__internal_compress_integral_ubigint");
    const bool is_decompress =
        !is_compress &&
        (lname == "__internal_decompress_integral_smallint" ||
         lname == "__internal_decompress_integral_integer" ||
         lname == "__internal_decompress_integral_bigint" ||
         lname == "__internal_decompress_integral_hugeint" ||
         lname == "__internal_decompress_integral_usmallint" ||
         lname == "__internal_decompress_integral_uinteger" ||
         lname == "__internal_decompress_integral_ubigint");
    if (!is_compress && !is_decompress) {
        return true;
    }
    handled = true;

    if (fn.children.size() != 2 || !fn.children[0] || !fn.children[1]) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    lname + " requires 2 arguments");
    }

    TenzzaDType dst_dt = TENZZA_DTYPE_I64;
    uint8_t dst_w = 0, dst_s = 0;
    if (!MapTypeOrFail(fn.return_type, dst_dt, dst_w, dst_s, "compressed integral return")) {
        return false;
    }
    TenzzaDType src_dt = TENZZA_DTYPE_I64;
    uint8_t src_w = 0, src_s = 0;
    if (!MapTypeOrFail(fn.children[0]->return_type, src_dt, src_w, src_s,
                       "compressed integral input")) {
        return false;
    }

    if (is_compress) {
        const LogicalType &in_type = fn.children[0]->return_type;
        const LogicalType &min_type = fn.children[1]->return_type;
        const LogicalType &ret_type = fn.return_type;
        const bool ret_matches =
            (lname == "__internal_compress_integral_utinyint" &&
             ret_type.id() == LogicalTypeId::UTINYINT && dst_dt == TENZZA_DTYPE_U8) ||
            (lname == "__internal_compress_integral_usmallint" &&
             ret_type.id() == LogicalTypeId::USMALLINT && dst_dt == TENZZA_DTYPE_U16) ||
            (lname == "__internal_compress_integral_uinteger" &&
             ret_type.id() == LogicalTypeId::UINTEGER && dst_dt == TENZZA_DTYPE_U32) ||
            (lname == "__internal_compress_integral_ubigint" &&
             ret_type.id() == LogicalTypeId::UBIGINT && dst_dt == TENZZA_DTYPE_U64);
        if (!ret_matches || !in_type.IsIntegral() || in_type != min_type ||
            GetTypeIdSize(ret_type.InternalType()) >= GetTypeIdSize(in_type.InternalType())) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        lname + " type signature mismatch: (" + in_type.ToString() + ", " +
                            min_type.ToString() + ") -> " + ret_type.ToString());
        }
        uint8_t lreg = 0, rreg = 0, sub_reg = 0;
        if (!LowerNode(*fn.children[0], lreg) || !LowerNode(*fn.children[1], rreg)) {
            return false;
        }
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, src_dt, lreg, rreg, 0u, 0u, 0u, 0LL, 0ULL),
                       sub_reg)) {
            return false;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, dst_dt, sub_reg, 0u, 0u, 0u,
                                       static_cast<uint8_t>(src_dt), 0LL, 0ULL),
                         out_reg);
    }

    const LogicalType &comp_type = fn.children[0]->return_type;
    const LogicalType &min_type = fn.children[1]->return_type;
    const LogicalType &ret_type = fn.return_type;
    const bool comp_is_unsigned =
        (comp_type.id() == LogicalTypeId::UTINYINT && src_dt == TENZZA_DTYPE_U8) ||
        (comp_type.id() == LogicalTypeId::USMALLINT && src_dt == TENZZA_DTYPE_U16) ||
        (comp_type.id() == LogicalTypeId::UINTEGER && src_dt == TENZZA_DTYPE_U32) ||
        (comp_type.id() == LogicalTypeId::UBIGINT && src_dt == TENZZA_DTYPE_U64);
    const bool ret_matches =
        (lname == "__internal_decompress_integral_smallint" &&
         ret_type.id() == LogicalTypeId::SMALLINT) ||
        (lname == "__internal_decompress_integral_integer" &&
         ret_type.id() == LogicalTypeId::INTEGER) ||
        (lname == "__internal_decompress_integral_bigint" &&
         ret_type.id() == LogicalTypeId::BIGINT) ||
        (lname == "__internal_decompress_integral_hugeint" &&
         ret_type.id() == LogicalTypeId::HUGEINT) ||
        (lname == "__internal_decompress_integral_usmallint" &&
         ret_type.id() == LogicalTypeId::USMALLINT) ||
        (lname == "__internal_decompress_integral_uinteger" &&
         ret_type.id() == LogicalTypeId::UINTEGER) ||
        (lname == "__internal_decompress_integral_ubigint" &&
         ret_type.id() == LogicalTypeId::UBIGINT);
    if (!comp_is_unsigned || !ret_matches || min_type != ret_type ||
        GetTypeIdSize(comp_type.InternalType()) >= GetTypeIdSize(ret_type.InternalType())) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    lname + " type signature mismatch: (" + comp_type.ToString() + ", " +
                        min_type.ToString() + ") -> " + ret_type.ToString());
    }
    uint8_t creg = 0, mreg = 0, wide_reg = 0;
    if (!LowerNode(*fn.children[0], creg) || !LowerNode(*fn.children[1], mreg)) {
        return false;
    }
    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, dst_dt, creg, 0u, 0u, 0u,
                                 static_cast<uint8_t>(src_dt), 0LL, 0ULL),
                   wide_reg)) {
        return false;
    }
    return EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, dst_dt, wide_reg, mreg, 0u, 0u, 0u, 0LL, 0ULL),
                     out_reg);
}

bool ExprLoweringBuilder::LowerDecimalRoundTrunc(const BoundFunctionExpression &fn,
                                                 const std::string &lname, uint8_t &out_reg,
                                                 bool &handled) {
    handled = false;
    if ((lname != "round" && lname != "trunc") ||
        (fn.children.size() != 1 && fn.children.size() != 2) ||
        !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::DECIMAL ||
        fn.return_type.id() != LogicalTypeId::DECIMAL) {
        return true;
    }

    TenzzaDType in_dt = TENZZA_DTYPE_I64, out_dt = TENZZA_DTYPE_I64;
    uint8_t in_w = 0u, in_s = 0u, out_w = 0u, out_s = 0u;
    if (!MapTypeOrFail(fn.children[0]->return_type, in_dt, in_w, in_s, "DECIMAL round/trunc arg") ||
        !MapTypeOrFail(fn.return_type, out_dt, out_w, out_s, "DECIMAL round/trunc return")) {
        return false;
    }
    if (in_dt != out_dt) {
        return true;
    }

    const TenzzaExprOp dop = (lname == "round") ? TENZZA_EOP_DECIMAL_ROUND : TENZZA_EOP_DECIMAL_TRUNC;
    const uint64_t scale_meta =
        static_cast<uint64_t>(in_s) | (static_cast<uint64_t>(out_s + 1u) << 32u);
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);

    if (fn.children.size() == 1) {
        handled = true;
        uint8_t sreg = 0u;
        if (!LowerNode(*fn.children[0], sreg)) {
            return false;
        }
        out.has_checked_overflow = true;
        return EmitInstr(
            MakeExprInstr(dop, out_dt, sreg, 0xFFu, 0u, ov_fl, out_w, 0LL, scale_meta), out_reg);
    }

    if (!fn.children[1]) {
        return true;
    }
    if (IsNullConstExpr(*fn.children[1])) {
        handled = true;
        return EmitNullConst(fn.return_type, out_reg);
    }
    int64_t const_digits = 0LL;
    if (TryExtractConstInt64(*fn.children[1], const_digits)) {
        handled = true;
        uint8_t sreg = 0u;
        if (!LowerNode(*fn.children[0], sreg)) {
            return false;
        }
        out.has_checked_overflow = true;
        return EmitInstr(
            MakeExprInstr(dop, out_dt, sreg, 0xFFu, 0u, ov_fl, out_w, const_digits, scale_meta),
            out_reg);
    }
    if (IsFixedInt64LogicalTypeExt(fn.children[1]->return_type)) {
        handled = true;
        uint8_t sreg = 0u, dreg = 0u;
        if (!LowerNode(*fn.children[0], sreg) || !LowerNode(*fn.children[1], dreg)) {
            return false;
        }
        out.has_checked_overflow = true;
        return EmitInstr(
            MakeExprInstr(dop, out_dt, sreg, dreg, 0u, ov_fl, out_w, 0LL, scale_meta), out_reg);
    }
    return true;
}

bool ExprLoweringBuilder::LowerFunction(const BoundFunctionExpression &fn, uint8_t &out_reg) {
    const std::string lname = CanonicalFuncName(fn);
    if (lname == "pi" && fn.children.empty() &&
        fn.return_type.id() == LogicalTypeId::DOUBLE) {
        return EmitConstF64(3.14159265358979323846, out_reg);
    }
    uint64_t key = 0u;
    if (fn.children.size() == 1u && fn.children[0] &&
        PlanTemporalKey(lname, fn.children[0]->return_type.id(), fn.return_type.id(), key)) {
        uint8_t src = 0u;
        if (!LowerNode(*fn.children[0], src)) return false;
        const TenzzaDType dt = fn.return_type.id() == LogicalTypeId::INTERVAL
                                    ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_U64;
        if (dt == TENZZA_DTYPE_I128) out.uses_int128 = true;
        return EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, dt, src, 0u, 0u,
                                       expr_cast::kLogicalCast, 0u, 0LL, key), out_reg);
    }
    if (ResolveColumnType(fn.return_type).UsesKeyEncoding()) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    "function result requires a typed payload");
    }
    bool handled = false;
    if (!LowerStringFunction(fn, lname, out_reg, handled)) return false;
    if (handled) return true;
    if (!LowerTemporalFunction(fn, lname, out_reg, handled)) return false;
    if (handled) return true;
    if (!LowerCompressedMaterializationIntegralFunction(fn, lname, out_reg, handled)) {
        return false;
    }
    if (handled) return true;
    if (!LowerDecimalRoundTrunc(fn, lname, out_reg, handled)) return false;
    if (handled) return true;

    TenzzaDType dst_dt = TENZZA_DTYPE_I64;
    uint8_t dec_w = 0, dec_s = 0;
    if (!MapTypeOrFail(fn.return_type, dst_dt, dec_w, dec_s, "function return")) return false;

    if (lname == "constant_or_null" && fn.children.size() >= 2u && fn.children[0]) {
        if (fn.return_type.IsNested() || dst_dt == TENZZA_DTYPE_VARCHAR) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "constant_or_null non-scalar return uses recursive GPU path");
        }
        uint8_t val_reg = 0u, null_reg = 0u;
        if (!LowerNodeOrTypedNull(*fn.children[0], fn.return_type, val_reg)) return false;
        if (RegDType(val_reg) != dst_dt) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "constant_or_null value dtype mismatch");
        }
        if (!EmitNullConst(fn.return_type, null_reg)) return false;
        uint8_t any_null_reg = 0u;
        bool have_any_null = false;
        for (size_t i = 1u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                out_reg = null_reg;
                return true;
            }
            if (fn.children[i]->return_type.IsNested()) {
                return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                            "constant_or_null nested guard uses recursive GPU path");
            }
            uint8_t arg_reg = 0u;
            if (!LowerNode(*fn.children[i], arg_reg)) return false;
            if (RegDType(arg_reg) == TENZZA_DTYPE_VARCHAR) {
                return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                            "constant_or_null varchar guard uses recursive GPU path");
            }
            uint8_t is_null_reg = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, arg_reg),
                           is_null_reg)) {
                return false;
            }
            if (!have_any_null) {
                any_null_reg = is_null_reg;
                have_any_null = true;
            } else {
                uint8_t next_any = 0u;
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_OR, TENZZA_DTYPE_BOOL,
                                             any_null_reg, is_null_reg),
                               next_any)) {
                    return false;
                }
                any_null_reg = next_any;
            }
        }
        if (!have_any_null) {
            out_reg = val_reg;
            return true;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, dst_dt, any_null_reg,
                                       null_reg, val_reg, 0u, dec_w, 0LL, dec_s),
                         out_reg);
    }

    if (fn.children.size() == 1 && fn.children[0] && (lname == "-" || lname == "abs")) {
        const bool is_neg = (lname == "-");
        const bool ret_num_ok =
            (IsPlainNumericLogicalTypeExt(fn.return_type) ||
             fn.return_type.id() == LogicalTypeId::DECIMAL) &&
            (IsNumeric64DTypeExt(dst_dt) || dst_dt == TENZZA_DTYPE_I128) &&
            (!is_neg || !IsUnsignedIntDTypeExt(dst_dt));
        if (!ret_num_ok) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "unsupported unary arithmetic return type: " + fn.return_type.ToString());
        }
        uint8_t sreg = 0;
        if (!LowerNodeOrTypedNull(*fn.children[0], fn.return_type, sreg)) return false;
        if (RegDType(sreg) != dst_dt ||
            (fn.children[0]->return_type.id() != LogicalTypeId::SQLNULL &&
             fn.children[0]->return_type.id() != fn.return_type.id())) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "unary arithmetic operand dtype mismatch");
        }
        const uint8_t fl = IsSignedIntOrDecExt(fn.return_type)
                               ? static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)
                               : 0u;
        if (fl != 0u) out.has_checked_overflow = true;
        return EmitInstr(
            MakeExprInstr(is_neg ? TENZZA_EOP_NEG : TENZZA_EOP_ABS, dst_dt,
                          sreg, 0u, 0u, fl, dec_w, 0LL, dec_s),
            out_reg);
    }

    // Unary math & bitwise NOT functions.
    if (fn.children.size() == 1 && fn.children[0]) {
        const LogicalType &c0_t = fn.children[0]->return_type;
        if ((lname == "floor" || lname == "ceil" || lname == "ceiling") &&
            IsFloatLogicalTypeExt(fn.return_type) && c0_t == fn.return_type) {
            uint8_t sreg = 0u;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            const TenzzaExprOp mop = (lname == "floor") ? TENZZA_EOP_FLOOR : TENZZA_EOP_CEIL;
            return EmitInstr(MakeExprInstr(mop, dst_dt, sreg), out_reg);
        }
        if (lname == "trunc" &&
            (IsFloatLogicalTypeExt(fn.return_type) || IsFixedInt64LogicalTypeExt(fn.return_type)) &&
            c0_t == fn.return_type) {
            uint8_t sreg = 0u;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            return EmitInstr(MakeExprInstr(TENZZA_EOP_TRUNC, dst_dt, sreg), out_reg);
        }
        if (lname == "round" &&
            (IsFloatLogicalTypeExt(fn.return_type) || IsSignedInt64LogicalTypeExt(fn.return_type)) &&
            c0_t == fn.return_type) {
            uint8_t sreg = 0u;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            return EmitInstr(
                MakeExprInstr(TENZZA_EOP_ROUND, dst_dt, sreg, 0xFFu, 0u, 0u, 0u, 0LL, 0ULL),
                out_reg);
        }
        if (lname == "sign" && fn.return_type.id() == LogicalTypeId::TINYINT &&
            (IsFloatLogicalTypeExt(c0_t) || IsFixedInt64LogicalTypeExt(c0_t))) {
            uint8_t sreg = 0u;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            return EmitInstr(MakeExprInstr(TENZZA_EOP_SIGN, dst_dt, sreg), out_reg);
        }
        if ((lname == "sqrt" || lname == "ln" || lname == "log10" || lname == "log" ||
             lname == "exp") &&
            IsFloatLogicalTypeExt(fn.return_type) && c0_t == fn.return_type) {
            uint8_t sreg = 0u;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            TenzzaExprOp mop = TENZZA_EOP_EXP;
            bool domain_checked = false;
            if (lname == "sqrt") {
                mop = TENZZA_EOP_SQRT; domain_checked = true;
            } else if (lname == "ln") {
                mop = TENZZA_EOP_LN; domain_checked = true;
            } else if (lname == "log10" || lname == "log") {
                mop = TENZZA_EOP_LOG10; domain_checked = true;
            }
            const uint8_t fl = domain_checked
                                   ? static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)
                                   : 0u;
            if (domain_checked) out.has_checked_overflow = true;
            return EmitInstr(MakeExprInstr(mop, dst_dt, sreg, 0u, 0u, fl), out_reg);
        }
        if (lname == "~" && IsFixedInt64LogicalTypeExt(fn.return_type) &&
            c0_t == fn.return_type) {
            uint8_t sreg = 0u;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            return EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_NOT, dst_dt, sreg), out_reg);
        }
        if (lname == "bit_count" && IsFixedInt64LogicalTypeExt(c0_t) &&
            IsFixedInt64LogicalTypeExt(fn.return_type)) {
            uint8_t sreg = 0u;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            const TenzzaDType src_dt = RegDType(sreg);
            const bool is_u64 = (src_dt == TENZZA_DTYPE_U64);
            const TenzzaDType w_dt = is_u64 ? TENZZA_DTYPE_U64 : TENZZA_DTYPE_I64;
            auto emit_w_const = [&](uint64_t uv, uint8_t &reg) -> bool {
                if (!is_u64) {
                    return EmitConstI64(static_cast<int64_t>(uv), reg);
                }
                return EmitInstr(MakeExprInstr(TENZZA_EOP_CONSTANT, TENZZA_DTYPE_U64, 0u, 0u, 0u,
                                               0u, 0u, static_cast<int64_t>(uv), uv),
                                 reg);
            };
            uint8_t v = sreg;
            uint8_t sign_r = 0u;
            bool has_sign = false;
            uint32_t bit_w = 64u;
            if (src_dt == TENZZA_DTYPE_I8 || src_dt == TENZZA_DTYPE_U8) bit_w = 8u;
            else if (src_dt == TENZZA_DTYPE_I16 || src_dt == TENZZA_DTYPE_U16) bit_w = 16u;
            else if (src_dt == TENZZA_DTYPE_I32 || src_dt == TENZZA_DTYPE_U32) bit_w = 32u;

            if (!is_u64 && src_dt != TENZZA_DTYPE_I64) {
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, sreg, 0u, 0u, 0u,
                                             static_cast<uint8_t>(src_dt)),
                               v)) {
                    return false;
                }
                if (IsSignedIntDTypeExt(src_dt)) {
                    const uint64_t wmask =
                        (bit_w == 8u) ? 0xFFULL : ((bit_w == 16u) ? 0xFFFFULL : 0xFFFFFFFFULL);
                    uint8_t cm = 0u;
                    if (!emit_w_const(wmask, cm) ||
                        !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_AND, TENZZA_DTYPE_I64, v, cm), v)) {
                        return false;
                    }
                }
            } else if (src_dt == TENZZA_DTYPE_I64) {
                // Separate sign bit so BIT_SHR on signed I64 stays a pure logical shift.
                uint8_t c0 = 0u, c1 = 0u, c_nosign = 0u, is_neg = 0u;
                if (!emit_w_const(0ULL, c0) || !emit_w_const(1ULL, c1) ||
                    !emit_w_const(0x7FFFFFFFFFFFFFFFULL, c_nosign) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, sreg, c0),
                               is_neg) ||
                    !EmitInstr(
                        MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_neg, c1, c0),
                        sign_r) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_AND, TENZZA_DTYPE_I64, sreg, c_nosign),
                               v)) {
                    return false;
                }
                has_sign = true;
            }

            uint8_t cs1 = 0u, cm1 = 0u, t1 = 0u, t2 = 0u, v1 = 0u;
            uint8_t cs2 = 0u, cm2 = 0u, a2 = 0u, s2 = 0u, b2 = 0u, v2 = 0u;
            uint8_t cs4 = 0u, cm4 = 0u, s4 = 0u, a4 = 0u, v3 = 0u;
            if (!emit_w_const(1ULL, cs1) || !emit_w_const(0x5555555555555555ULL, cm1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_SHR, w_dt, v, cs1), t1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_AND, w_dt, t1, cm1), t2) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, w_dt, v, t2), v1) ||
                !emit_w_const(2ULL, cs2) || !emit_w_const(0x3333333333333333ULL, cm2) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_AND, w_dt, v1, cm2), a2) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_SHR, w_dt, v1, cs2), s2) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_AND, w_dt, s2, cm2), b2) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, w_dt, a2, b2), v2) ||
                !emit_w_const(4ULL, cs4) || !emit_w_const(0x0F0F0F0F0F0F0F0FULL, cm4) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_SHR, w_dt, v2, cs4), s4) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, w_dt, v2, s4), a4) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_AND, w_dt, a4, cm4), v3)) {
                return false;
            }
            uint8_t cnt = v3;
            if (bit_w >= 16u) {
                uint8_t cs8 = 0u, sh8 = 0u;
                if (!emit_w_const(8ULL, cs8) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_SHR, w_dt, cnt, cs8), sh8) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, w_dt, cnt, sh8), cnt)) {
                    return false;
                }
            }
            if (bit_w >= 32u) {
                uint8_t cs16 = 0u, sh16 = 0u;
                if (!emit_w_const(16ULL, cs16) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_SHR, w_dt, cnt, cs16), sh16) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, w_dt, cnt, sh16), cnt)) {
                    return false;
                }
            }
            if (bit_w >= 64u) {
                uint8_t cs32 = 0u, sh32 = 0u;
                if (!emit_w_const(32ULL, cs32) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_SHR, w_dt, cnt, cs32), sh32) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, w_dt, cnt, sh32), cnt)) {
                    return false;
                }
            }
            if (bit_w >= 16u) {
                uint8_t cmf = 0u;
                if (!emit_w_const(0x7FULL, cmf) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_AND, w_dt, cnt, cmf), cnt)) {
                    return false;
                }
            }
            if (has_sign) {
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, cnt, sign_r), cnt)) {
                    return false;
                }
            }
            if (dst_dt == w_dt) {
                out_reg = cnt;
                return true;
            }
            return EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, dst_dt, cnt, 0u, 0u, 0u,
                                           static_cast<uint8_t>(w_dt)),
                             out_reg);
        }
    }

    // 2-arg round(x, digits) with constant immediate or dynamic register digits.
    if (lname == "round" && fn.children.size() == 2 && fn.children[0] && fn.children[1] &&
        (IsFloatLogicalTypeExt(fn.return_type) || IsSignedInt64LogicalTypeExt(fn.return_type)) &&
        fn.children[0]->return_type == fn.return_type) {
        if (IsNullConstExpr(*fn.children[1])) {
            return EmitNullConst(fn.return_type, out_reg);
        }
        int64_t const_digits = 0LL;
        if (TryExtractConstInt64(*fn.children[1], const_digits)) {
            uint8_t sreg = 0u;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            return EmitInstr(MakeExprInstr(TENZZA_EOP_ROUND, dst_dt, sreg, 0xFFu, 0u, 0u, 0u,
                                           const_digits, 0ULL),
                             out_reg);
        }
        if (IsFixedInt64LogicalTypeExt(fn.children[1]->return_type)) {
            uint8_t sreg = 0u, dreg = 0u;
            if (!LowerNode(*fn.children[0], sreg) || !LowerNode(*fn.children[1], dreg)) {
                return false;
            }
            return EmitInstr(MakeExprInstr(TENZZA_EOP_ROUND, dst_dt, sreg, dreg), out_reg);
        }
    }

    // Variadic null-skipping GREATEST / LEAST over fixed 64-bit scalar types.
    if ((lname == "greatest" || lname == "least") && !fn.children.empty() &&
        IsFixedScalar64LogicalTypeExt(fn.return_type)) {
        bool all_compat = true;
        for (size_t i = 0; i < fn.children.size(); ++i) {
            if (!fn.children[i]) {
                all_compat = false;
                break;
            }
            const LogicalType &ct = fn.children[i]->return_type;
            if (ct.id() == LogicalTypeId::SQLNULL) {
                continue;
            }
            if (!IsFixedScalar64LogicalTypeExt(ct)) {
                all_compat = false;
                break;
            }
            TenzzaDType cdt = TENZZA_DTYPE_I64;
            uint8_t cw = 0u, cs = 0u;
            if (!ExprProgramLowerer::TryMapLogicalTypeToDType(ct, cdt, cw, cs) ||
                cdt != dst_dt || ct.id() != fn.return_type.id() ||
                (fn.return_type.id() == LogicalTypeId::DECIMAL &&
                 (ct.id() != LogicalTypeId::DECIMAL || cs != dec_s))) {
                all_compat = false;
                break;
            }
        }
        if (all_compat) {
            uint8_t cur_r = 0u;
            if (fn.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
                if (!EmitNullConst(fn.return_type, cur_r)) return false;
            } else {
                if (!LowerNode(*fn.children[0], cur_r)) return false;
            }
            const TenzzaExprOp ext_op =
                (lname == "greatest") ? TENZZA_EOP_GREATEST : TENZZA_EOP_LEAST;
            for (size_t i = 1; i < fn.children.size(); ++i) {
                uint8_t rr = 0u;
                if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                    if (!EmitNullConst(fn.return_type, rr)) return false;
                } else {
                    if (!LowerNode(*fn.children[i], rr)) return false;
                }
                if (!EmitInstr(MakeExprInstr(ext_op, dst_dt, cur_r, rr, 0u, 0u, dec_w, 0LL, dec_s),
                               cur_r)) {
                    return false;
                }
            }
            out_reg = cur_r;
            return true;
        }
    }

    if (fn.children.size() == 2) {
        // Power operator & aliases: pow, power, **, ^.
        if ((lname == "pow" || lname == "power" || lname == "**" || lname == "^") &&
            IsFloatLogicalTypeExt(fn.return_type) &&
            fn.children[0]->return_type == fn.return_type &&
            fn.children[1]->return_type == fn.return_type) {
            uint8_t lreg = 0u, rreg = 0u;
            if (!LowerNode(*fn.children[0], lreg) || !LowerNode(*fn.children[1], rreg)) {
                return false;
            }
            return EmitInstr(MakeExprInstr(TENZZA_EOP_POW, dst_dt, lreg, rreg), out_reg);
        }

        // Binary bitwise ops over fixed integer types (I8..I64, U8..U64).
        if ((lname == "&" || lname == "|" || lname == "xor" || lname == "#" ||
             lname == "<<" || lname == ">>") &&
            IsFixedInt64LogicalTypeExt(fn.return_type) &&
            fn.children[0]->return_type == fn.return_type &&
            fn.children[1]->return_type == fn.return_type) {
            uint8_t lreg = 0u, rreg = 0u;
            if (!LowerNode(*fn.children[0], lreg) || !LowerNode(*fn.children[1], rreg)) {
                return false;
            }
            TenzzaExprOp bop = TENZZA_EOP_BIT_AND;
            bool checked = false;
            if (lname == "&") {
                bop = TENZZA_EOP_BIT_AND;
            } else if (lname == "|") {
                bop = TENZZA_EOP_BIT_OR;
            } else if (lname == "xor" || lname == "#") {
                bop = TENZZA_EOP_BIT_XOR;
            } else if (lname == "<<") {
                bop = TENZZA_EOP_BIT_SHL;
                checked = true;
            } else {
                bop = TENZZA_EOP_BIT_SHR;
            }
            const uint8_t fl =
                checked ? static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW) : 0u;
            if (checked) out.has_checked_overflow = true;
            return EmitInstr(MakeExprInstr(bop, dst_dt, lreg, rreg, 0u, fl), out_reg);
        }

        TenzzaExprOp op = TENZZA_EOP_ADD;
        bool matched = false, checked = false;
        int64_t dec_div_shift = 0LL;
        if (fn.return_type.id() == LogicalTypeId::DECIMAL && fn.children[0] && fn.children[1]) {
            const bool i128 = (dec_w > 18u);
            if (dec_w == 0u || dec_w > 38u) {
                return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                            "invalid DECIMAL width in arithmetic");
            }
            const LogicalType &lt = fn.children[0]->return_type;
            const LogicalType &rt = fn.children[1]->return_type;
            const bool l_sqlnull = (lt.id() == LogicalTypeId::SQLNULL);
            const bool r_sqlnull = (rt.id() == LogicalTypeId::SQLNULL);
            const bool l_dec = (lt.id() == LogicalTypeId::DECIMAL);
            const bool r_dec = (rt.id() == LogicalTypeId::DECIMAL);
            if ((l_dec || l_sqlnull) && (r_dec || r_sqlnull)) {
                const uint8_t ls = l_dec ? DecimalType::GetScale(lt) : dec_s;
                const uint8_t rs = r_dec ? DecimalType::GetScale(rt) : dec_s;
                if (lname == "+" && ls == dec_s && rs == dec_s) {
                    op = i128 ? TENZZA_EOP_DECIMAL128_ADD : TENZZA_EOP_DECIMAL_ADD;
                    matched = checked = true;
                } else if (lname == "-" && ls == dec_s && rs == dec_s) {
                    op = i128 ? TENZZA_EOP_DECIMAL128_SUB : TENZZA_EOP_DECIMAL_SUBTRACT;
                    matched = checked = true;
                } else if (lname == "*" &&
                           (l_sqlnull || r_sqlnull ||
                            static_cast<uint32_t>(ls) + static_cast<uint32_t>(rs) ==
                                static_cast<uint32_t>(dec_s))) {
                    op = i128 ? TENZZA_EOP_DECIMAL128_MUL : TENZZA_EOP_DECIMAL_MULTIPLY;
                    matched = checked = true;
                } else if (lname == "/" || lname == "//") {
                    op = i128 ? TENZZA_EOP_DECIMAL128_DIV : TENZZA_EOP_DECIMAL_DIV;
                    matched = checked = true;
                    dec_div_shift = static_cast<int64_t>(dec_s) + static_cast<int64_t>(rs) -
                                    static_cast<int64_t>(ls);
                }
            }
            if (matched) {
                uint8_t lreg = 0u, rreg = 0u;
                if (!LowerNodeOrTypedNull(*fn.children[0], fn.return_type, lreg) ||
                    !LowerNodeOrTypedNull(*fn.children[1], fn.return_type, rreg)) {
                    return false;
                }
                const TenzzaDType ldt = RegDType(lreg);
                const TenzzaDType rdt = RegDType(rreg);
                if (i128) {
                    if (dst_dt != TENZZA_DTYPE_I128 ||
                        (ldt != TENZZA_DTYPE_I64 && ldt != TENZZA_DTYPE_I128) ||
                        (rdt != TENZZA_DTYPE_I64 && rdt != TENZZA_DTYPE_I128)) {
                        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                                    "DECIMAL128 arithmetic operand dtype mismatch");
                    }
                } else {
                    if (dst_dt != TENZZA_DTYPE_I64 && dst_dt != TENZZA_DTYPE_I32 &&
                        dst_dt != TENZZA_DTYPE_I16) {
                        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                                    "DECIMAL64 arithmetic target dtype mismatch");
                    }
                    if (ldt != TENZZA_DTYPE_I64) {
                        if (ldt == TENZZA_DTYPE_I16 || ldt == TENZZA_DTYPE_I32) {
                            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, lreg,
                                                         0u, 0u, 0u, static_cast<uint8_t>(ldt)),
                                           lreg)) {
                                return false;
                            }
                        } else {
                            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                                        "DECIMAL64 arithmetic lhs dtype mismatch");
                        }
                    }
                    if (rdt != TENZZA_DTYPE_I64) {
                        if (rdt == TENZZA_DTYPE_I16 || rdt == TENZZA_DTYPE_I32) {
                            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, rreg,
                                                         0u, 0u, 0u, static_cast<uint8_t>(rdt)),
                                           rreg)) {
                                return false;
                            }
                        } else {
                            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                                        "DECIMAL64 arithmetic rhs dtype mismatch");
                        }
                    }
                }
                const uint8_t fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
                out.has_checked_overflow = true;
                if (!i128 && dst_dt != TENZZA_DTYPE_I64) {
                    uint8_t wide_reg = 0u;
                    if (!EmitInstr(MakeExprInstr(op, TENZZA_DTYPE_I64, lreg, rreg, 0u, fl, dec_w,
                                                 dec_div_shift, dec_s),
                                   wide_reg)) {
                        return false;
                    }
                    return EmitInstr(
                        MakeExprInstr(TENZZA_EOP_CAST, dst_dt, wide_reg, 0u, 0u, fl,
                                      static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                        out_reg);
                }
                return EmitInstr(
                    MakeExprInstr(op, dst_dt, lreg, rreg, 0u, fl, dec_w, dec_div_shift, dec_s),
                    out_reg);
            }
        } else if (IsPlainNumericLogicalTypeExt(fn.return_type) && fn.children[0] && fn.children[1]) {
            if (lname == "+") {
                op = TENZZA_EOP_ADD; matched = true; checked = IsAnyIntOrDecExt(fn.return_type);
            } else if (lname == "-") {
                op = TENZZA_EOP_SUBTRACT; matched = true; checked = IsAnyIntOrDecExt(fn.return_type);
            } else if (lname == "*") {
                op = TENZZA_EOP_MULTIPLY; matched = true; checked = IsAnyIntOrDecExt(fn.return_type);
            } else if (lname == "/") {
                op = TENZZA_EOP_DIVIDE; matched = true;
            } else if (lname == "//") {
                if (IsFloatLogicalTypeExt(fn.return_type)) {
                    // DuckDB float `//` and `divide(f, g)` return NULL when divisor == 0.0,
                    // otherwise IEEE-754 lhs / rhs.
                    uint8_t lreg = 0u, rreg = 0u, c0 = 0u, eq0 = 0u, quot = 0u, nreg = 0u;
                    const bool is_f32 = (fn.return_type.id() == LogicalTypeId::FLOAT);
                    if (!LowerNodeOrTypedNull(*fn.children[0], fn.return_type, lreg) ||
                        !LowerNodeOrTypedNull(*fn.children[1], fn.return_type, rreg)) {
                        return false;
                    }
                    if (RegDType(lreg) != dst_dt || RegDType(rreg) != dst_dt) {
                        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                                    "float divide operand dtype mismatch");
                    }
                    bool c0_ok = false;
                    if (is_f32) {
                        c0_ok = EmitInstr(MakeExprInstr(TENZZA_EOP_CONSTANT, TENZZA_DTYPE_F32,
                                                        0u, 0u, 0u, 0u, 0u, 0LL, 0ULL),
                                          c0);
                    } else {
                        c0_ok = EmitConstF64(0.0, c0);
                    }
                    if (!c0_ok ||
                        !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, rreg, c0),
                                   eq0) ||
                        !EmitInstr(MakeExprInstr(TENZZA_EOP_DIVIDE, dst_dt, lreg, rreg), quot) ||
                        !EmitNullConst(fn.return_type, nreg)) {
                        return false;
                    }
                    return EmitInstr(
                        MakeExprInstr(TENZZA_EOP_CASE_WHEN, dst_dt, eq0, nreg, quot), out_reg);
                }
                op = TENZZA_EOP_INT_DIV; matched = true; checked = IsSignedIntOrDecExt(fn.return_type);
            } else if (lname == "%" || lname == "mod") {
                op = TENZZA_EOP_MOD; matched = true;
            }
            if (matched) {
                const LogicalType &lt = fn.children[0]->return_type;
                const LogicalType &rt = fn.children[1]->return_type;
                const bool l_ok = (lt.id() == LogicalTypeId::SQLNULL) ||
                                  IsPlainNumericLogicalTypeExt(lt);
                const bool r_ok = (rt.id() == LogicalTypeId::SQLNULL) ||
                                  IsPlainNumericLogicalTypeExt(rt);
                if (!l_ok || !r_ok) {
                    return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                                "binary arithmetic non-numeric operand");
                }
                uint8_t lreg = 0, rreg = 0;
                if (!LowerNodeOrTypedNull(*fn.children[0], fn.return_type, lreg) ||
                    !LowerNodeOrTypedNull(*fn.children[1], fn.return_type, rreg)) {
                    return false;
                }
                const TenzzaDType ldt = RegDType(lreg);
                const TenzzaDType rdt = RegDType(rreg);
                bool dtypes_ok = false;
                if (op == TENZZA_EOP_ADD || op == TENZZA_EOP_SUBTRACT ||
                    op == TENZZA_EOP_MULTIPLY) {
                    dtypes_ok = (ldt == dst_dt && rdt == dst_dt &&
                                 (IsNumeric64DTypeExt(dst_dt) || dst_dt == TENZZA_DTYPE_I128));
                } else if (op == TENZZA_EOP_DIVIDE) {
                    dtypes_ok = IsNumeric64DTypeExt(ldt) && IsNumeric64DTypeExt(rdt) &&
                                IsNumeric64DTypeExt(dst_dt);
                } else if (op == TENZZA_EOP_INT_DIV) {
                    dtypes_ok = (ldt == dst_dt && rdt == dst_dt && IsIntegerDTypeExt(dst_dt));
                } else if (op == TENZZA_EOP_MOD) {
                    dtypes_ok = (ldt == dst_dt && rdt == dst_dt &&
                                 (IsIntegerDTypeExt(dst_dt) || IsFloatDTypeExt(dst_dt)));
                }
                if (!dtypes_ok) {
                    return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                                "binary arithmetic operand dtype contract mismatch");
                }
                const uint8_t fl =
                    checked ? static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW) : 0u;
                if (checked) out.has_checked_overflow = true;
                return EmitInstr(
                    MakeExprInstr(op, dst_dt, lreg, rreg, 0u, fl, dec_w, dec_div_shift, dec_s),
                    out_reg);
            }
        }
    }
    return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                "unsupported scalar function in expr program: " + fn.function.name);
}

bool ExprLoweringBuilder::LowerCast(const BoundCastExpression &ce, uint8_t &out_reg) {
    if (!ce.child) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "CAST missing child");
    }
    const LogicalType &src = ce.child->return_type;
    const LogicalType &dst = ce.return_type;
    if (src == dst) return LowerNode(*ce.child, out_reg);
    if (src.id() == LogicalTypeId::SQLNULL && IsNullConstExpr(*ce.child) &&
        ResolveColumnType(dst).Supported()) return EmitNullConst(dst, out_reg);
    uint64_t metadata = 0u;
    if (!PlanGpuCast(src, dst, metadata)) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    "CAST requires dedicated evaluation for " + src.ToString() + " -> " +
                        dst.ToString());
    }
    TenzzaDType dst_dt = TENZZA_DTYPE_I64;
    uint8_t dw = 0u, ds = 0u, creg = 0u;
    if (!MapTypeOrFail(dst, dst_dt, dw, ds, "CAST target") || !LowerNode(*ce.child, creg)) {
        return false;
    }
    if (!ce.try_cast && src.id() == LogicalTypeId::TIMESTAMP && dst.id() == LogicalTypeId::DATE) {
        return EmitInstr(MakeExprInstr(TENZZA_EOP_TIMESTAMP_TO_DATE, TENZZA_DTYPE_I32, creg, 0u, 0u,
                                       0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)), out_reg);
    }
    uint8_t flags = metadata ? expr_cast::kLogicalCast : 0u;
    uint8_t aux = 0u;
    if (ce.try_cast) {
        // Preserve the two existing DATE/TIMESTAMP selector values on the C ABI.
        if (src.id() == LogicalTypeId::DATE && dst.id() == LogicalTypeId::TIMESTAMP) aux = 1u;
        if (src.id() == LogicalTypeId::TIMESTAMP && dst.id() == LogicalTypeId::DATE) aux = 2u;
    } else {
        aux = static_cast<uint8_t>(ResolveColumnType(src).dtype);
    }
    if (!ce.try_cast && (metadata || IsAnyIntOrDecExt(dst) ||
        (src.id() == LogicalTypeId::DOUBLE && dst.id() == LogicalTypeId::FLOAT))) {
        flags |= TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW;
        out.has_checked_overflow = true;
    }
    return EmitInstr(MakeExprInstr(ce.try_cast ? TENZZA_EOP_TRY_CAST : TENZZA_EOP_CAST,
                                   dst_dt, creg, 0u, 0u, flags, aux, 0LL, metadata), out_reg);
}

bool ExprLoweringBuilder::LowerDistinctOrBoolTest(const BoundComparisonExpression &cmp,
                                                  uint8_t &out_reg) {
    const ExpressionType cet = cmp.GetExpressionType();
    const bool is_ndf = (cet == ExpressionType::COMPARE_NOT_DISTINCT_FROM);
    const LogicalType &lt = cmp.left->return_type;
    const LogicalType &rt = cmp.right->return_type;

    // DuckDB 1.3.0 binds SQL `x IS [NOT] TRUE/FALSE` as `x IS [NOT] DISTINCT FROM true/false`.
    // Fuse directly into unary TENZZA_EOP_IS_{TRUE,FALSE,NOT_TRUE,NOT_FALSE} (opcodes 77..80).
    if (lt.id() == LogicalTypeId::BOOLEAN && rt.id() == LogicalTypeId::BOOLEAN) {
        bool cval = false;
        const Expression *var_side = nullptr;
        if (TryExtractConstBoolExt(*cmp.right, cval)) {
            var_side = cmp.left.get();
        } else if (TryExtractConstBoolExt(*cmp.left, cval)) {
            var_side = cmp.right.get();
        }
        if (var_side != nullptr) {
            uint8_t sreg = 0u;
            if (!LowerNode(*var_side, sreg)) {
                return false;
            }
            TenzzaExprOp bop = TENZZA_EOP_IS_TRUE;
            if (is_ndf) {
                bop = cval ? TENZZA_EOP_IS_TRUE : TENZZA_EOP_IS_FALSE;
            } else {
                bop = cval ? TENZZA_EOP_IS_NOT_TRUE : TENZZA_EOP_IS_NOT_FALSE;
            }
            return EmitInstr(MakeExprInstr(bop, TENZZA_DTYPE_BOOL, sreg), out_reg);
        }
    }

    const bool l_sqlnull = (lt.id() == LogicalTypeId::SQLNULL);
    const bool r_sqlnull = (rt.id() == LogicalTypeId::SQLNULL);
    LogicalType eff_type = LogicalType::BIGINT;
    if (!l_sqlnull && !r_sqlnull) {
        if (!IsDistinctFromSupportedTypeExt(lt) || !IsDistinctFromSupportedTypeExt(rt)) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "IS [NOT] DISTINCT FROM unsupported on non-fixed types");
        }
        TenzzaDType ldt = TENZZA_DTYPE_I64, rdt = TENZZA_DTYPE_I64;
        uint8_t lw = 0u, ls = 0u, rw = 0u, rs = 0u;
        if (!ExprProgramLowerer::TryMapLogicalTypeToDType(lt, ldt, lw, ls) ||
            !ExprProgramLowerer::TryMapLogicalTypeToDType(rt, rdt, rw, rs) ||
            ldt != rdt || lt.id() != rt.id() ||
            (lt.id() == LogicalTypeId::DECIMAL &&
             (rt.id() != LogicalTypeId::DECIMAL || ls != rs))) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "IS [NOT] DISTINCT FROM operand types mismatch");
        }
        if (ldt == TENZZA_DTYPE_I128) out.uses_int128 = true;
        eff_type = lt;
    } else if (!l_sqlnull) {
        if (!IsDistinctFromSupportedTypeExt(lt)) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "IS [NOT] DISTINCT FROM unsupported on non-fixed types");
        }
        eff_type = lt;
    } else if (!r_sqlnull) {
        if (!IsDistinctFromSupportedTypeExt(rt)) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "IS [NOT] DISTINCT FROM unsupported on non-fixed types");
        }
        eff_type = rt;
    }
    uint8_t lr = 0u, rr = 0u;
    if (l_sqlnull) {
        if (!EmitNullConst(eff_type, lr)) return false;
    } else {
        if (!LowerNode(*cmp.left, lr)) return false;
    }
    if (r_sqlnull) {
        if (!EmitNullConst(eff_type, rr)) return false;
    } else {
        if (!LowerNode(*cmp.right, rr)) return false;
    }
    const TenzzaExprOp dop = (cet == ExpressionType::COMPARE_DISTINCT_FROM)
                               ? TENZZA_EOP_IS_DISTINCT_FROM
                               : TENZZA_EOP_IS_NOT_DISTINCT_FROM;
    return EmitInstr(MakeExprInstr(dop, TENZZA_DTYPE_BOOL, lr, rr), out_reg);
}

} // namespace expr_lower_detail

// ---------------------------------------------------------------------------
// Public API Implementations (Delimited Capture, LIKE, & Status Mapping)
// ---------------------------------------------------------------------------

bool ParseAnchoredDelimitedCapture(const std::string &pattern,
                                   const std::string &replacement,
                                   TenzzaDelimitedCaptureSpec &out_spec) {
    std::memset(&out_spec, 0, sizeof(out_spec));
    if (replacement != "\\1") return false;
    const size_t n = pattern.size();
    if (n < 12 || pattern[0] != '^' ||
        pattern[n - 3] != '.' || pattern[n - 2] != '*' || pattern[n - 1] != '$') {
        return false;
    }
    const size_t end = n - 3;
    size_t pos = 1;

    struct PrefixTok {
        uint8_t ch;
        bool opt;
    };
    PrefixTok toks[32];
    size_t tok_count = 0;
    size_t opt_indices[2] = {0, 0};
    size_t opt_count = 0;
    while (pos < end && pattern[pos] != '(') {
        uint8_t b = 0;
        if (!ReadCaptureLiteralByte(pattern, pos, end, b)) return false;
        if (tok_count >= 32) return false;
        bool is_opt = false;
        if (pos < end && pattern[pos] == '?') {
            if (opt_count >= 2) return false;
            is_opt = true;
            opt_indices[opt_count++] = tok_count;
            pos += 1;
        }
        toks[tok_count].ch = b;
        toks[tok_count].opt = is_opt;
        ++tok_count;
    }
    if (pos >= end || pattern[pos] != '(') return false;

    uint8_t opt_bytes[16];
    uint8_t opt_len = 0;
    if (pos + 3 <= end && pattern[pos] == '(' && pattern[pos + 1] == '?' &&
        pattern[pos + 2] == ':') {
        pos += 3;
        while (pos < end && pattern[pos] != ')') {
            uint8_t b = 0;
            if (!ReadCaptureLiteralByte(pattern, pos, end, b)) return false;
            if (opt_len >= 16) return false;
            opt_bytes[opt_len++] = b;
        }
        if (opt_len == 0 || pos + 2 > end || pattern[pos] != ')' || pattern[pos + 1] != '?') {
            return false;
        }
        pos += 2;
    }

    if (pos + 3 >= end || pattern[pos] != '(' || pattern[pos + 1] != '[' ||
        pattern[pos + 2] != '^') {
        return false;
    }
    pos += 3;
    uint8_t stop_set[32];
    uint8_t stop_count = 0u;
    if (!ParseCaptureCharClassSet(pattern, pos, end, stop_set, stop_count)) {
        return false;
    }
    if (pos + 3 > end || pattern[pos] != ']' || pattern[pos + 1] != '+' ||
        pattern[pos + 2] != ')') {
        return false;
    }
    pos += 3;

    bool delim_optional = false;
    if (pos == end) {
        delim_optional = true;
    } else if (pattern[pos] == '[') {
        pos += 1;
        uint8_t trail_set[32];
        uint8_t trail_count = 0u;
        if (!ParseCaptureCharClassSet(pattern, pos, end, trail_set, trail_count)) {
            return false;
        }
        pos += 1;
        if (pos != end || trail_count != stop_count) return false;
        for (uint8_t i = 0u; i < trail_count; ++i) {
            bool found = false;
            for (uint8_t j = 0u; j < stop_count; ++j) {
                if (trail_set[i] == stop_set[j]) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
    } else {
        if (stop_count != 1u) return false;
        uint8_t delim_byte = 0;
        if (!ReadCaptureLiteralByte(pattern, pos, end, delim_byte)) return false;
        if (delim_byte != stop_set[0] || pos != end) return false;
    }

    for (uint8_t i = 0; i < opt_len; ++i) {
        if (opt_bytes[i] == static_cast<uint8_t>('\n')) {
            return false;
        }
        for (uint8_t s = 0u; s < stop_count; ++s) {
            if (opt_bytes[i] == stop_set[s]) {
                return false;
            }
        }
    }

    const bool use_stop_set = (stop_count > 1u);
    const uint8_t max_prefixes = use_stop_set ? 3u : 4u;
    const unsigned combos = 1u << opt_count;
    uint8_t out_count = 0;
    for (int mask = static_cast<int>(combos) - 1; mask >= 0; --mask) {
        uint8_t buf[32];
        uint8_t len = 0;
        for (size_t i = 0; i < tok_count; ++i) {
            bool keep = true;
            if (toks[i].opt) {
                for (size_t k = 0; k < opt_count; ++k) {
                    if (opt_indices[k] == i) {
                        const unsigned bit = 1u << (opt_count - 1u - k);
                        keep = ((static_cast<unsigned>(mask) & bit) != 0u);
                        break;
                    }
                }
            }
            if (keep) {
                if (len >= 32) return false;
                buf[len++] = toks[i].ch;
            }
        }
        bool dup = false;
        for (uint8_t p = 0; p < out_count; ++p) {
            if (out_spec.prefix_lens[p] == len &&
                (len == 0 || std::memcmp(out_spec.prefixes[p], buf, len) == 0)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            if (out_count >= max_prefixes) return false;
            out_spec.prefix_lens[out_count] = len;
            if (len > 0) std::memcpy(out_spec.prefixes[out_count], buf, len);
            ++out_count;
        }
    }
    if (out_count == 0 || out_count > max_prefixes) return false;
    out_spec.num_prefixes = out_count;
    out_spec.opt_prefix_len = opt_len;
    if (opt_len > 0) std::memcpy(out_spec.opt_prefix, opt_bytes, opt_len);
    out_spec.stop_char = stop_set[0];
    uint8_t cap_flags = 0u;
    if (use_stop_set) {
        cap_flags |= static_cast<uint8_t>(TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3);
        out_spec.prefix_lens[3] = stop_count;
        std::memcpy(out_spec.prefixes[3], stop_set, stop_count);
    }
    if (delim_optional) {
        cap_flags |= static_cast<uint8_t>(TENZZA_CAPTURE_FLAG_DELIM_OPTIONAL);
    }
    out_spec.flags = cap_flags;
    return true;
}

bool DelimitedCaptureSpecEquals(const TenzzaDelimitedCaptureSpec &a,
                                const TenzzaDelimitedCaptureSpec &b) {
    if (a.num_prefixes != b.num_prefixes ||
        a.opt_prefix_len != b.opt_prefix_len ||
        a.stop_char != b.stop_char ||
        a.flags != b.flags) {
        return false;
    }
    if (a.opt_prefix_len > 0u &&
        std::memcmp(a.opt_prefix, b.opt_prefix, a.opt_prefix_len) != 0) {
        return false;
    }
    const bool use_stop_set = ((a.flags & TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3) != 0u);
    const uint8_t max_np = use_stop_set ? 3u : 4u;
    for (uint8_t i = 0; i < a.num_prefixes && i < max_np; ++i) {
        if (a.prefix_lens[i] != b.prefix_lens[i]) return false;
        if (a.prefix_lens[i] > 0u &&
            std::memcmp(a.prefixes[i], b.prefixes[i], a.prefix_lens[i]) != 0) {
            return false;
        }
    }
    if (use_stop_set) {
        if (a.prefix_lens[3] != b.prefix_lens[3]) return false;
        if (a.prefix_lens[3] > 0u &&
            std::memcmp(a.prefixes[3], b.prefixes[3], a.prefix_lens[3]) != 0) {
            return false;
        }
    }
    return true;
}

bool ExprProgramLowerer::ParseLikePattern(const std::string &pattern, bool negated,
                                          bool collation_is_non_binary,
                                          LoweredStringOp &out_op,
                                          int32_t &fail_code, std::string &error,
                                          bool case_insensitive) {
    out_op = LoweredStringOp();
    out_op.has_like_desc = true;
    out_op.like_desc.negated = negated ? 1u : 0u;
    out_op.like_desc.collation_is_non_binary = collation_is_non_binary ? 1u : 0u;
    out_op.like_desc.case_insensitive = case_insensitive ? 1u : 0u;
    if (collation_is_non_binary) {
        fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_NON_BINARY_COLLATION);
        error = "UNSUPPORTED_COLLATION: LIKE requires binary VARCHAR collation";
        return false;
    }
    if (case_insensitive) {
        for (size_t i = 0u; i < pattern.size(); ++i) {
            if (static_cast<unsigned char>(pattern[i]) >= 0x80u) {
                fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
                error = "non-ASCII pattern in ILIKE requires Unicode case-folding";
                return false;
            }
        }
    }

    const size_t n = pattern.size();
    out_op.like_desc.anchored_start = (n > 0 && pattern[0] == '%') ? 0u : 1u;
    out_op.like_desc.anchored_end = (n > 0 && pattern[n - 1u] == '%') ? 0u : 1u;

    uint32_t segs = 0u;
    bool has_under = false;
    for (size_t pos = 0u; pos < n;) {
        while (pos < n && pattern[pos] == '%') ++pos;
        if (pos >= n) break;
        size_t end = pos;
        while (end < n && pattern[end] != '%') {
            if (pattern[end] == '_') has_under = true;
            ++end;
        }
        if (segs >= TENZZA_STRING_LIKE_MAX_SEGMENTS) {
            fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
            error = "LIKE pattern exceeds TENZZA_STRING_LIKE_MAX_SEGMENTS (16)";
            return false;
        }
        out_op.like_desc.seg_offsets[segs] = static_cast<uint32_t>(out_op.pattern_storage.size());
        out_op.like_desc.seg_lengths[segs] = static_cast<uint32_t>(end - pos);
        for (size_t k = pos; k < end; ++k) {
            const uint8_t ch = static_cast<uint8_t>(pattern[k]);
            out_op.pattern_storage.push_back(ch);
            out_op.wildcard_storage.push_back(ch == static_cast<uint8_t>('_') ? 1u : 0u);
        }
        ++segs;
        pos = end;
    }
    out_op.like_desc.num_segments = segs;
    out_op.has_wildcard = has_under;
    out_op.SyncPointers();

    if (!has_under && segs == 1u) {
        if (out_op.like_desc.anchored_start && out_op.like_desc.anchored_end) {
            out_op.op_kind = case_insensitive ? TENZZA_STR_OP_LIKE_MULTI_PERCENT
                                              : (negated ? TENZZA_STR_OP_NEQ : TENZZA_STR_OP_EQ);
        } else if (out_op.like_desc.anchored_start) {
            out_op.op_kind = TENZZA_STR_OP_PREFIX;
        } else if (out_op.like_desc.anchored_end) {
            out_op.op_kind = TENZZA_STR_OP_SUFFIX;
        } else {
            out_op.op_kind = TENZZA_STR_OP_CONTAINS;
        }
    } else {
        out_op.op_kind = TENZZA_STR_OP_LIKE_MULTI_PERCENT;
    }
    fail_code = static_cast<int32_t>(TENZZA_STRING_OK);
    error.clear();
    return true;
}

void MapExprEngineStatusToDuckDBException(int32_t status, const std::string &context) {
    if (status == static_cast<int32_t>(TENZZA_EXPR_OK)) return;
    const std::string sfx = context.empty() ? std::string() : (" (" + context + ")");
    switch (static_cast<TenzzaExprStatus>(status)) {
    case TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE:
        throw OutOfRangeException("Tenzza expression arithmetic overflow out of range" + sfx);
    case TENZZA_EXPR_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "UNSUPPORTED_COLLATION: non-binary VARCHAR collation is fail-closed" + sfx);
    case TENZZA_EXPR_ERR_UNSUPPORTED:
        throw NotImplementedException("UNSUPPORTED_OPERATION: unsupported native expression" + sfx);
    case TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE:
        throw NotImplementedException(
            "UNSUPPORTED_OPERATION: expression program exceeds 2 KB / 64 instruction limit" + sfx);
    case TENZZA_EXPR_ERR_INVALID_ARG:
        throw InvalidInputException("Tenzza expression engine invalid argument" + sfx);
    case TENZZA_EXPR_ERR_DEVICE_ALLOC:
        throw ExecutorException("Tenzza expression engine GPU device allocation failed" + sfx);
    case TENZZA_EXPR_ERR_KERNEL_LAUNCH:
        throw ExecutorException("Tenzza expression engine GPU kernel launch failed" + sfx);
    case TENZZA_EXPR_ERR_BUFFER_TOO_SMALL:
        throw ExecutorException("Tenzza expression engine output buffer too small" + sfx);
    default:
        throw ExecutorException("Tenzza expression engine failed with status " +
                                std::to_string(status) + sfx);
    }
}

void MapStringEngineStatusToDuckDBException(int32_t status, const std::string &context) {
    if (status == static_cast<int32_t>(TENZZA_STRING_OK)) return;
    if (status == TENZZA_ERR_CANCELLED) throw InterruptException();
    const std::string sfx = context.empty() ? std::string() : (" (" + context + ")");
    switch (static_cast<TenzzaStringStatus>(status)) {
    case TENZZA_STRING_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "UNSUPPORTED_COLLATION: non-binary VARCHAR collation is fail-closed" + sfx);
    case TENZZA_STRING_ERR_UNSUPPORTED_OP:
        throw NotImplementedException("UNSUPPORTED_OPERATION: unsupported native string op" + sfx);
    case TENZZA_STRING_ERR_INVALID_ARG:
        throw InvalidInputException("Tenzza string engine invalid argument" + sfx);
    case TENZZA_STRING_ERR_DEVICE_ALLOC:
        throw ExecutorException("Tenzza string engine GPU device allocation failed" + sfx);
    case TENZZA_STRING_ERR_KERNEL_LAUNCH:
        throw ExecutorException("Tenzza string engine GPU kernel launch failed" + sfx);
    case TENZZA_STRING_ERR_BUFFER_TOO_SMALL:
        throw ExecutorException("Tenzza string engine output buffer too small" + sfx);
    default:
        throw ExecutorException("Tenzza string engine failed with status " +
                                std::to_string(status) + sfx);
    }
}

} // namespace tenzza
} // namespace duckdb
