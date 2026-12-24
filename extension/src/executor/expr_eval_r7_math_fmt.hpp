// SPDX-License-Identifier: Apache-2.0
// R7 Zero-Host-Scalar GPU Executor Helpers (Part 2):
//   - All-unit EXTRACT / DATE_PART from INTERVAL & (ts1 - ts2)
//   - Dynamic (ts|date) +/- to_{years,months,quarters,weeks,days,hours,minutes,seconds,ms,us}(col)
//   - Extended math (sinh..lgamma, cot, even, signbit, nextafter, fdiv, factorial, gcd, lcm, pi)
//   - DECIMAL / int / unsigned FLOOR, CEIL, TRUNC, SIGN, dynamic-digits ROUND
//   - Temporal ISFINITE / ISINF on DATE / TIMESTAMP / TIMESTAMP_TZ
//   - PRINTF / FORMAT (constant format -> typed VARCHAR cast + NULL-propagating concat)
//   - DAYNAME / MONTHNAME via GPU STRFTIME
//   - Fixed-offset session TIMESTAMPTZ <-> TIMESTAMP / DATE casts
//   - Hardened STRFTIME helper (StoreRef flatten, %z/%Z, TIMESTAMPTZ/TIME/TS_S|MS|NS, dynamic formats)
// Strict -std=c++11 compliant.
#pragma once

#include "abi/m6_longtail_loader.hpp"
#include "executor/expr_eval_r7_ops.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_cast_policy.hpp"

#include <cmath>
#include <cstdlib>
#include <unordered_map>

namespace duckdb {
namespace tenzza {
namespace r7_ops {

// Sub-op IDs matching engine/string/string_math_ext_ops.hpp
static const uint32_t kR7MathSinh = 1u;
static const uint32_t kR7MathCosh = 2u;
static const uint32_t kR7MathTanh = 3u;
static const uint32_t kR7MathAsinh = 4u;
static const uint32_t kR7MathAcosh = 5u;
static const uint32_t kR7MathAtanh = 6u;
static const uint32_t kR7MathCot = 7u;
static const uint32_t kR7MathEven = 8u;
static const uint32_t kR7MathGamma = 9u;
static const uint32_t kR7MathLgamma = 10u;
static const uint32_t kR7MathSignbit = 11u;
static const uint32_t kR7MathNextafter = 12u;
static const uint32_t kR7MathFdiv = 13u;
static const uint32_t kR7MathRoundFloatDyn = 14u;
static const uint32_t kR7MathFactorial = 15u;
static const uint32_t kR7MathGcd = 16u;
static const uint32_t kR7MathLcm = 17u;
static const uint32_t kR7MathRoundIntDyn = 18u;
static const uint32_t kR7MathSignAny = 19u;
static const uint32_t kR7MathDecFloor = 20u;
static const uint32_t kR7MathDecCeil = 21u;
static const uint32_t kR7MathDecTrunc = 22u;
static const uint32_t kR7MathDecRound = 23u;
static const uint32_t kR7MathTemporalIsFinite = 24u;
static const uint32_t kR7MathTemporalIsInf = 25u;
static const uint32_t kR7MathIntervalExtract = 26u;
static const uint32_t kR7MathTsAddDynInterval = 27u;

// ---------------------------------------------------------------------------
// 1. All-unit EXTRACT / DATE_PART from INTERVAL or (ts1 - ts2)
// ---------------------------------------------------------------------------

inline uint8_t MapIntervalExtractUnitR7(const std::string &u_raw) {
    const std::string u = StringUtil::Lower(u_raw);
    if (u == "year" || u == "years" || u == "y" || u == "yr" || u == "yrs") return 1u;
    if (u == "month" || u == "months" || u == "mon" || u == "mons") return 2u;
    if (u == "quarter" || u == "quarters") return 3u;
    if (u == "decade" || u == "decades") return 4u;
    if (u == "century" || u == "centuries") return 5u;
    if (u == "millennium" || u == "millennia" || u == "millenniums") return 6u;
    if (u == "day" || u == "days" || u == "d" || u == "dayofmonth") return 7u;
    if (u == "hour" || u == "hours" || u == "h" || u == "hr" || u == "hrs") return 8u;
    if (u == "minute" || u == "minutes" || u == "min" || u == "mins") return 9u;
    if (u == "second" || u == "seconds" || u == "s" || u == "sec" || u == "secs") return 10u;
    if (u == "millisecond" || u == "milliseconds" || u == "ms" || u == "msec" || u == "msecs") return 11u;
    if (u == "microsecond" || u == "microseconds" || u == "us" || u == "usec" || u == "usecs") return 12u;
    if (u == "nanosecond" || u == "nanoseconds" || u == "ns" || u == "nsec" || u == "nsecs") return 13u;
    if (u == "epoch") return 14u;
    if (u == "epoch_ms" || u == "milliseconds_since_epoch") return 15u;
    if (u == "epoch_us" || u == "microseconds_since_epoch") return 16u;
    if (u == "epoch_ns" || u == "nanoseconds_since_epoch") return 17u;
    return 0u;
}

inline bool TryEvalIntervalExtractAllUnitsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                const BoundFunctionExpression &fn,
                                                const std::string &lname, ExprLoweringSite site,
                                                DeviceColumn &out_col) {
    uint8_t unit_code = 0u;
    const Expression *iv_arg = nullptr;

    if (fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
        unit_code = MapIntervalExtractUnitR7(lname);
        iv_arg = fn.children[0].get();
    } else if ((lname == "extract" || lname == "date_part" || lname == "datepart") &&
               fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
               fn.children[1]->return_type.id() == LogicalTypeId::INTERVAL) {
        bool u_null = false;
        std::string u_str;
        if (!TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[0], u_null, u_str)) {
            return false;
        }
        if (u_null) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        unit_code = MapIntervalExtractUnitR7(u_str);
        iv_arg = fn.children[1].get();
    }
    if (unit_code == 0u || iv_arg == nullptr) return false;

    const bool is_f64 = (unit_code == 14u);
    if (is_f64 && fn.return_type.id() != LogicalTypeId::DOUBLE) return false;
    if (!is_f64 && !fn.return_type.IsIntegral()) return false;

    DeviceColumn iv_col = EvaluateExprOnGpu(state, input, *iv_arg, site);
    if (iv_col.dtype != TENZZA_DTYPE_I128) return false;
    std::vector<const DeviceColumn *> args(1u, &iv_col);
    char params[3] = {static_cast<char>(unit_code), 0, 0};
    DeviceColumn res;
    if (!TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT), args,
                            params, kR7MathIntervalExtract,
                            is_f64 ? LogicalType::DOUBLE : LogicalType::BIGINT,
                            is_f64 ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64,
                            "temporal.interval_extract", res)) {
        return false;
    }
    out_col = (res.logical_type == fn.return_type)
                  ? std::move(res)
                  : CastColumnOnGpu(state, res, fn.return_type);
    return true;
}

// ---------------------------------------------------------------------------
// 2. Dynamic (ts|date) +/- to_{years,months,...,microseconds}(dyn_col) Fusion
// ---------------------------------------------------------------------------

inline uint8_t MapToIntervalUnitR7(const std::string &fn_name) {
    const std::string s = CanonicalizeDuckDbFuncName(fn_name);
    if (s == "to_years") return 1u;
    if (s == "to_months") return 2u;
    if (s == "to_quarters") return 3u;
    if (s == "to_weeks") return 4u;
    if (s == "to_days") return 5u;
    if (s == "to_hours") return 6u;
    if (s == "to_minutes") return 7u;
    if (s == "to_seconds") return 8u;
    if (s == "to_milliseconds") return 9u;
    if (s == "to_microseconds") return 10u;
    return 0u;
}

inline bool TryEvalTsAddDynIntervalOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn,
                                         const std::string &lname, ExprLoweringSite site,
                                         DeviceColumn &out_col) {
    if ((lname != "+" && lname != "-") || fn.children.size() != 2u ||
        !fn.children[0] || !fn.children[1]) {
        return false;
    }
    const LogicalTypeId rid = fn.return_type.id();
    if (rid != LogicalTypeId::TIMESTAMP && rid != LogicalTypeId::TIMESTAMP_TZ) {
        return false;
    }

    const Expression *t_expr = nullptr;
    const Expression *iv_expr = nullptr;
    const LogicalTypeId l_id = fn.children[0]->return_type.id();
    const LogicalTypeId r_id = fn.children[1]->return_type.id();
    if ((l_id == LogicalTypeId::TIMESTAMP || l_id == LogicalTypeId::DATE ||
         l_id == LogicalTypeId::TIMESTAMP_TZ) &&
        r_id == LogicalTypeId::INTERVAL) {
        t_expr = fn.children[0].get();
        iv_expr = fn.children[1].get();
    } else if (lname == "+" && l_id == LogicalTypeId::INTERVAL &&
               (r_id == LogicalTypeId::TIMESTAMP || r_id == LogicalTypeId::DATE ||
                r_id == LogicalTypeId::TIMESTAMP_TZ)) {
        t_expr = fn.children[1].get();
        iv_expr = fn.children[0].get();
    } else {
        return false;
    }

    if (iv_expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &iv_fn = iv_expr->Cast<BoundFunctionExpression>();
    if (iv_fn.children.size() != 1u || !iv_fn.children[0]) return false;
    const uint8_t unit_code = MapToIntervalUnitR7(CanonicalFuncName(iv_fn));
    if (unit_code == 0u) return false;

    const LogicalTypeId tid = t_expr->return_type.id();
    // For TIMESTAMPTZ, only fixed-duration units (hours/minutes/seconds/ms/us) are TZ-independent.
    if (tid == LogicalTypeId::TIMESTAMP_TZ && unit_code < 6u) return false;

    const LogicalType &arg_t = iv_fn.children[0]->return_type;
    const LogicalTypeId aid = arg_t.id();
    if (aid == LogicalTypeId::SQLNULL) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        return true;
    }
    if (!arg_t.IsIntegral() && aid != LogicalTypeId::DOUBLE && aid != LogicalTypeId::FLOAT) {
        return false;
    }

    DeviceColumn t_col = EvaluateExprOnGpu(state, input, *t_expr, site);
    DeviceColumn n_col = EvaluateExprOnGpu(state, input, *iv_fn.children[0], site);
    // Normalize n_col dtype to what kMathExtTsAddDynInterval expects: I32, I64, or F64.
    if (n_col.dtype == TENZZA_DTYPE_F32) {
        n_col = CastColumnOnGpu(state, n_col, LogicalType::DOUBLE);
    } else if (n_col.dtype != TENZZA_DTYPE_I32 && n_col.dtype != TENZZA_DTYPE_I64 &&
               n_col.dtype != TENZZA_DTYPE_F64) {
        if (n_col.dtype == TENZZA_DTYPE_I8 || n_col.dtype == TENZZA_DTYPE_I16 ||
            n_col.dtype == TENZZA_DTYPE_U8 || n_col.dtype == TENZZA_DTYPE_U16 ||
            n_col.dtype == TENZZA_DTYPE_U32) {
            n_col = CastColumnOnGpu(state, n_col, LogicalType::BIGINT);
        } else {
            return false;
        }
    }

    std::vector<const DeviceColumn *> args;
    args.push_back(&t_col);
    args.push_back(&n_col);
    char params[3];
    params[0] = static_cast<char>(unit_code);
    params[1] = static_cast<char>((lname == "-") ? 1 : 0);
    params[2] = static_cast<char>((tid == LogicalTypeId::DATE) ? 1 : 0);
    return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT), args,
                              params, kR7MathTsAddDynInterval, fn.return_type, TENZZA_DTYPE_I64,
                              "temporal.ts_add_dyn_interval", out_col);
}

// ---------------------------------------------------------------------------
// 3. Extended Math, DECIMAL/Int FLOOR/CEIL/TRUNC/SIGN/ROUND, Temporal ISFINITE/ISINF
// ---------------------------------------------------------------------------

inline bool TryEvalMathExtAndDecimalOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const BoundFunctionExpression &fn,
                                          const std::string &lname, ExprLoweringSite site,
                                          DeviceColumn &out_col) {
    // 3a. pi() -> constant DOUBLE
    if (lname == "pi" && fn.children.empty() && fn.return_type.id() == LogicalTypeId::DOUBLE) {
        out_col = MakeConstantColumnOnGpu(Value::DOUBLE(3.14159265358979323846), fn.return_type,
                                          input.row_count, state.device_id);
        return true;
    }

    // 3b. Unary F64 math (sinh, cosh, tanh, asinh, acosh, atanh, cot, even, gamma, lgamma)
    if (fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::DOUBLE) {
        uint32_t sub = 0u;
        if (lname == "sinh") sub = kR7MathSinh;
        else if (lname == "cosh") sub = kR7MathCosh;
        else if (lname == "tanh") sub = kR7MathTanh;
        else if (lname == "asinh") sub = kR7MathAsinh;
        else if (lname == "acosh") sub = kR7MathAcosh;
        else if (lname == "atanh") sub = kR7MathAtanh;
        else if (lname == "cot") sub = kR7MathCot;
        else if (lname == "even") sub = kR7MathEven;
        else if (lname == "gamma") sub = kR7MathGamma;
        else if (lname == "lgamma") sub = kR7MathLgamma;
        if (sub != 0u) {
            if (fn.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(LogicalType::DOUBLE, input.row_count,
                                                 state.device_id);
                return true;
            }
            if (fn.children[0]->return_type.id() != LogicalTypeId::DOUBLE) return false;
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &x);
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, nullptr, sub, fn.return_type, TENZZA_DTYPE_F64,
                                      "math.ext_unary_f64", out_col);
        }
    }

    // 3c. signbit(FLOAT | DOUBLE) -> BOOLEAN
    if (lname == "signbit" && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::BOOLEAN) {
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count,
                                             state.device_id);
            return true;
        }
        if (cid == LogicalTypeId::FLOAT || cid == LogicalTypeId::DOUBLE) {
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &x);
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, nullptr, kR7MathSignbit, LogicalType::BOOLEAN,
                                      TENZZA_DTYPE_BOOL, "math.signbit", out_col);
        }
    }

    // 3d. factorial / ! (INTEGER | BIGINT -> HUGEINT)
    if ((lname == "factorial" || lname == "!") && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::HUGEINT) {
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (fn.children[0]->return_type.IsIntegral()) {
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            if (x.dtype != TENZZA_DTYPE_I32 && x.dtype != TENZZA_DTYPE_I64) {
                x = CastColumnOnGpu(state, x, LogicalType::BIGINT);
            }
            std::vector<const DeviceColumn *> args(1u, &x);
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, nullptr, kR7MathFactorial, fn.return_type,
                                      TENZZA_DTYPE_I128, "math.factorial", out_col);
        }
    }

    // 3e. nextafter(F32|F64, F32|F64) and fdiv(DOUBLE, DOUBLE)
    if (fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
        if (lname == "nextafter" &&
            (fn.return_type.id() == LogicalTypeId::FLOAT ||
             fn.return_type.id() == LogicalTypeId::DOUBLE) &&
            fn.children[0]->return_type == fn.return_type &&
            fn.children[1]->return_type == fn.return_type) {
            DeviceColumn a = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn b = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const DeviceColumn *> args;
            args.push_back(&a);
            args.push_back(&b);
            const TenzzaDType dt = (fn.return_type.id() == LogicalTypeId::FLOAT)
                                       ? TENZZA_DTYPE_F32
                                       : TENZZA_DTYPE_F64;
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, nullptr, kR7MathNextafter, fn.return_type, dt,
                                      "math.nextafter", out_col);
        }
        if (lname == "fdiv" && fn.return_type.id() == LogicalTypeId::DOUBLE &&
            fn.children[0]->return_type.id() == LogicalTypeId::DOUBLE &&
            fn.children[1]->return_type.id() == LogicalTypeId::DOUBLE) {
            DeviceColumn a = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn b = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const DeviceColumn *> args;
            args.push_back(&a);
            args.push_back(&b);
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, nullptr, kR7MathFdiv, fn.return_type, TENZZA_DTYPE_F64,
                                      "math.fdiv", out_col);
        }
        if ((lname == "gcd" || lname == "lcm") && fn.return_type.IsIntegral() &&
            fn.return_type.id() != LogicalTypeId::HUGEINT &&
            fn.return_type.id() != LogicalTypeId::UHUGEINT &&
            fn.children[0]->return_type.IsIntegral() &&
            fn.children[1]->return_type.IsIntegral()) {
            DeviceColumn a = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn b = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            if (a.dtype != TENZZA_DTYPE_I64) a = CastColumnOnGpu(state, a, LogicalType::BIGINT);
            if (b.dtype != TENZZA_DTYPE_I64) b = CastColumnOnGpu(state, b, LogicalType::BIGINT);
            std::vector<const DeviceColumn *> args;
            args.push_back(&a);
            args.push_back(&b);
            const uint32_t sub = (lname == "gcd") ? kR7MathGcd : kR7MathLcm;
            DeviceColumn res;
            if (!TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                    args, nullptr, sub, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                    "math.gcd_lcm", res)) {
                return false;
            }
            out_col = (res.logical_type == fn.return_type)
                          ? std::move(res)
                          : CastColumnOnGpu(state, res, fn.return_type);
            return true;
        }
    }

    // 3f. Dynamic-digits ROUND(F32|F64|INT, dyn_i32)
    if (lname == "round" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type == fn.return_type &&
        fn.children[1]->return_type.IsIntegral()) {
        const LogicalTypeId rid = fn.return_type.id();
        if (rid == LogicalTypeId::FLOAT || rid == LogicalTypeId::DOUBLE) {
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn d = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            if (d.dtype != TENZZA_DTYPE_I32) d = CastColumnOnGpu(state, d, LogicalType::INTEGER);
            std::vector<const DeviceColumn *> args;
            args.push_back(&x);
            args.push_back(&d);
            const TenzzaDType dt = (rid == LogicalTypeId::FLOAT) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, nullptr, kR7MathRoundFloatDyn, fn.return_type, dt,
                                      "math.round_float_dyn", out_col);
        }
        if (rid == LogicalTypeId::TINYINT || rid == LogicalTypeId::SMALLINT ||
            rid == LogicalTypeId::INTEGER || rid == LogicalTypeId::BIGINT) {
            TenzzaDType odt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(fn.return_type, odt)) return false;
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn d = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            if (d.dtype != TENZZA_DTYPE_I32) d = CastColumnOnGpu(state, d, LogicalType::INTEGER);
            std::vector<const DeviceColumn *> args;
            args.push_back(&x);
            args.push_back(&d);
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, nullptr, kR7MathRoundIntDyn, fn.return_type, odt,
                                      "math.round_int_dyn", out_col);
        }
    }

    // 3g. SIGN(DECIMAL | HUGEINT | UHUGEINT | INT | UINT | FLOAT | DOUBLE) -> TINYINT
    if (lname == "sign" && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::TINYINT) {
        const LogicalType &ct = fn.children[0]->return_type;
        if (ct.id() == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(LogicalType::TINYINT, input.row_count,
                                             state.device_id);
            return true;
        }
        if (ct.id() == LogicalTypeId::DECIMAL || ct.id() == LogicalTypeId::HUGEINT ||
            ct.id() == LogicalTypeId::UHUGEINT || ct.IsIntegral() ||
            ct.id() == LogicalTypeId::FLOAT || ct.id() == LogicalTypeId::DOUBLE) {
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &x);
            char params[3] = {static_cast<char>((ct.id() == LogicalTypeId::UHUGEINT) ? 1 : 0), 0, 0};
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, params, kR7MathSignAny, LogicalType::TINYINT,
                                      TENZZA_DTYPE_I8, "math.sign_any", out_col);
        }
    }

    // 3h. FLOOR / CEIL / TRUNC / ROUND on DECIMAL (both DECIMAL64 and DECIMAL128)
    if ((lname == "floor" || lname == "ceil" || lname == "trunc" || lname == "round") &&
        (fn.children.size() == 1u || (lname == "round" && fn.children.size() == 2u)) &&
        fn.children[0] && fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
        fn.return_type.id() == LogicalTypeId::DECIMAL) {
        const uint8_t in_w = DecimalType::GetWidth(fn.children[0]->return_type);
        const uint8_t in_s = DecimalType::GetScale(fn.children[0]->return_type);
        const uint8_t out_w = DecimalType::GetWidth(fn.return_type);
        const uint8_t out_s = DecimalType::GetScale(fn.return_type);
        TenzzaDType odt = (out_w <= 18u) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128;
        TenzzaDType idt = (in_w <= 18u) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128;
        if (odt == idt) {
            int64_t digits = 0LL;
            if (fn.children.size() == 2u) {
                bool d_null = false;
                if (!fn.children[1] || !TryExtractConstInt64Value(*fn.children[1], d_null, digits)) {
                    return false;
                }
                if (d_null) {
                    out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count,
                                                     state.device_id);
                    return true;
                }
                if (digits < -38LL || digits > 38LL) return false;
            }
            const uint8_t exp_out_s =
                (lname == "round" && digits > 0LL)
                    ? static_cast<uint8_t>(std::min<int64_t>(digits, static_cast<int64_t>(in_s)))
                    : 0u;
            if (out_s == exp_out_s) {
                DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
                std::vector<const DeviceColumn *> args(1u, &x);
                uint32_t sub = kR7MathDecFloor;
                if (lname == "ceil") sub = kR7MathDecCeil;
                else if (lname == "trunc") sub = kR7MathDecTrunc;
                else if (lname == "round") sub = kR7MathDecRound;
                char params[3];
                params[0] = static_cast<char>(in_s);
                params[1] = static_cast<char>(static_cast<int8_t>(digits));
                params[2] = 0;
                return TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT), args,
                                          params, sub, fn.return_type, odt, "math.dec_round_floor",
                                          out_col);
            }
        }
    }

    // 3i. FLOOR / CEIL / TRUNC / ROUND(1-arg) on integer / unsigned inputs
    if ((lname == "floor" || lname == "ceil" || lname == "trunc" || lname == "round") &&
        fn.children.size() == 1u && fn.children[0] && fn.children[0]->return_type.IsIntegral()) {
        DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        out_col = (x.logical_type == fn.return_type)
                      ? std::move(x)
                      : CastColumnOnGpu(state, x, fn.return_type);
        return true;
    }

    // 3j. Temporal ISFINITE / ISINF on DATE / TIMESTAMP / TIMESTAMP_TZ
    if ((lname == "isfinite" || lname == "isinf") && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::BOOLEAN) {
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP ||
            cid == LogicalTypeId::TIMESTAMP_TZ) {
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &x);
            const uint32_t sub = (lname == "isinf") ? kR7MathTemporalIsInf : kR7MathTemporalIsFinite;
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                      args, nullptr, sub, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                      "temporal.isfinite_isinf", out_col);
        }
    }

    return false;
}

// ---------------------------------------------------------------------------
// 4. PRINTF / FORMAT (const format string -> typed VARCHAR cast + NULL-propagating concat)
// ---------------------------------------------------------------------------

inline bool IsPrintfStringArgTypeR7(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::VARCHAR:
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::UUID:
    case LogicalTypeId::BLOB:
        return true;
    default:
        return false;
    }
}

inline bool IsUnsignedIntLogicalTypeR7(LogicalTypeId id) {
    return id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
           id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}

inline bool TryEvalPrintfOrFormatOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                       const BoundFunctionExpression &fn,
                                       const std::string &lname, ExprLoweringSite site,
                                       DeviceColumn &out_col) {
    if ((lname != "printf" && lname != "format") || fn.children.empty() || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.string_concat == nullptr) return false;

    bool fmt_null = false;
    std::string fmt;
    if (!TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[0], fmt_null, fmt)) {
        return false;
    }
    if (fmt_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        return true;
    }

    struct Piece {
        bool is_lit;
        std::string lit;
        size_t arg_idx; // 1-based index into fn.children
        bool has_fmt_spec;
        uint8_t spec_bytes[8]; // Matches r8_printf_fmt::FmtSpecDesc layout
        Piece() : is_lit(true), arg_idx(0u), has_fmt_spec(false) {
            std::memset(spec_bytes, 0, sizeof(spec_bytes));
        }
    };
    std::vector<Piece> pieces;
    const size_t num_args = fn.children.size() - 1u;
    std::vector<bool> arg_used(num_args, false);
    std::vector<bool> arg_reinterpret_i64(num_args, false);

    auto push_lit = [&](const std::string &s) {
        if (s.empty()) return;
        if (!pieces.empty() && pieces.back().is_lit) {
            pieces.back().lit.append(s);
        } else {
            Piece p;
            p.is_lit = true;
            p.lit = s;
            pieces.push_back(p);
        }
    };

    if (lname == "printf") {
        size_t next_arg = 0u;
        std::string cur_lit;
        for (size_t i = 0u; i < fmt.size(); ++i) {
            if (fmt[i] != '%') {
                cur_lit.push_back(fmt[i]);
                continue;
            }
            if (i + 1u >= fmt.size()) return false;
            if (fmt[i + 1u] == '%') {
                cur_lit.push_back('%');
                ++i;
                continue;
            }
            size_t j = i + 1u;
            uint8_t flags = 0u;
            uint8_t align = 0u;
            while (j < fmt.size()) {
                const char fc = fmt[j];
                if (fc == '-') { align = 1u; ++j; }
                else if (fc == '+') { flags |= 2u; ++j; }
                else if (fc == ' ') { flags |= 4u; ++j; }
                else if (fc == '0') { flags |= 1u; ++j; }
                else if (fc == '#') { flags |= 8u; ++j; }
                else break;
            }
            uint32_t width = 0u;
            while (j < fmt.size() && fmt[j] >= '0' && fmt[j] <= '9') {
                width = width * 10u + static_cast<uint32_t>(fmt[j++] - '0');
                if (width > 255u) return false;
            }
            uint32_t prec = 0u;
            if (j < fmt.size() && fmt[j] == '.') {
                ++j;
                flags |= 16u;
                while (j < fmt.size() && fmt[j] >= '0' && fmt[j] <= '9') {
                    prec = prec * 10u + static_cast<uint32_t>(fmt[j++] - '0');
                    if (prec > 64u) return false;
                }
            }
            const size_t len_start = j;
            while (j < fmt.size() && fmt[j] == 'l') ++j;
            if (j >= fmt.size() || j - len_start > 2u) return false;
            const char spec = fmt[j];
            if (spec != 's' && spec != 'd' && spec != 'i' && spec != 'u' &&
                spec != 'x' && spec != 'X' && spec != 'o' &&
                spec != 'f' && spec != 'F' && spec != 'e' && spec != 'E' &&
                spec != 'g' && spec != 'G') {
                return false;
            }
            if (next_arg >= num_args || !fn.children[1u + next_arg]) return false;
            const LogicalType &at = fn.children[1u + next_arg]->return_type;
            if (at.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            const bool is_int_spec = (spec == 'd' || spec == 'i' || spec == 'u' ||
                                      spec == 'x' || spec == 'X' || spec == 'o');
            const bool is_flt_spec = (spec == 'f' || spec == 'F' || spec == 'e' ||
                                      spec == 'E' || spec == 'g' || spec == 'G');
            if (spec == 's') {
                if (j != len_start || !IsPrintfStringArgTypeR7(at.id())) return false;
            } else if (is_int_spec) {
                if (!at.IsIntegral() || at.id() == LogicalTypeId::HUGEINT ||
                    at.id() == LogicalTypeId::UHUGEINT) {
                    return false;
                }
            } else if (is_flt_spec) {
                if (at.id() != LogicalTypeId::FLOAT && at.id() != LogicalTypeId::DOUBLE &&
                    at.id() != LogicalTypeId::DECIMAL) {
                    return false;
                }
            }
            const bool is_plain = (flags == 0u && align == 0u && width == 0u &&
                                   (spec == 's' || spec == 'd' || spec == 'i' ||
                                    (spec == 'u' && IsUnsignedIntLogicalTypeR7(at.id()))));
            if (is_plain && (spec == 'd' || spec == 'i') && at.id() == LogicalTypeId::UBIGINT) {
                arg_reinterpret_i64[next_arg] = true;
            }
            push_lit(cur_lit);
            cur_lit.clear();
            Piece p;
            p.is_lit = false;
            p.arg_idx = 1u + next_arg;
            if (!is_plain) {
                p.has_fmt_spec = true;
                p.spec_bytes[0] = 0u; // is_fmt = 0 (printf)
                p.spec_bytes[1] = static_cast<uint8_t>((spec == 'i') ? 'd' : spec);
                p.spec_bytes[2] = align;
                p.spec_bytes[3] = static_cast<uint8_t>(' ');
                p.spec_bytes[4] = flags;
                p.spec_bytes[5] = static_cast<uint8_t>(width);
                p.spec_bytes[6] = static_cast<uint8_t>(prec);
                p.spec_bytes[7] = 0u;
            }
            pieces.push_back(p);
            arg_used[next_arg] = true;
            ++next_arg;
            i = j;
        }
        push_lit(cur_lit);
    } else {
        // format(): {}, {0}, {{, }}, and {:spec} ([fill][align][sign][#][0][width][.prec][type])
        size_t auto_idx = 0u;
        bool saw_auto = false;
        bool saw_manual = false;
        std::string cur_lit;
        for (size_t i = 0u; i < fmt.size(); ++i) {
            const char c = fmt[i];
            if (c == '{') {
                if (i + 1u < fmt.size() && fmt[i + 1u] == '{') {
                    cur_lit.push_back('{');
                    ++i;
                    continue;
                }
                const size_t close = fmt.find('}', i + 1u);
                if (close == std::string::npos) return false;
                const std::string inside = fmt.substr(i + 1u, close - (i + 1u));
                const size_t colon = inside.find(':');
                const std::string idx_part =
                    (colon == std::string::npos) ? inside : inside.substr(0u, colon);
                const std::string spec_part =
                    (colon == std::string::npos) ? std::string() : inside.substr(colon + 1u);
                size_t idx = 0u;
                if (idx_part.empty()) {
                    if (saw_manual) return false;
                    saw_auto = true;
                    idx = auto_idx++;
                } else {
                    if (saw_auto) return false;
                    saw_manual = true;
                    for (size_t k = 0u; k < idx_part.size(); ++k) {
                        if (idx_part[k] < '0' || idx_part[k] > '9') return false;
                    }
                    idx = static_cast<size_t>(std::strtoull(idx_part.c_str(), nullptr, 10));
                }
                if (idx >= num_args || !fn.children[1u + idx]) return false;
                const LogicalType &at = fn.children[1u + idx]->return_type;
                if (at.id() == LogicalTypeId::SQLNULL) {
                    out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count,
                                                     state.device_id);
                    return true;
                }
                Piece p;
                p.is_lit = false;
                p.arg_idx = 1u + idx;
                if (colon != std::string::npos && !spec_part.empty()) {
                    size_t k = 0u;
                    uint8_t fill_ch = static_cast<uint8_t>(' ');
                    uint8_t align = 0u;
                    uint8_t flags = 0u;
                    if (spec_part.size() >= 2u &&
                        (spec_part[1] == '<' || spec_part[1] == '>' || spec_part[1] == '^')) {
                        if (static_cast<unsigned char>(spec_part[0]) >= 0x80u) return false;
                        fill_ch = static_cast<uint8_t>(spec_part[0]);
                        align = (spec_part[1] == '<') ? 1u : ((spec_part[1] == '>') ? 2u : 3u);
                        k = 2u;
                    } else if (spec_part[0] == '<' || spec_part[0] == '>' || spec_part[0] == '^') {
                        align = (spec_part[0] == '<') ? 1u : ((spec_part[0] == '>') ? 2u : 3u);
                        k = 1u;
                    }
                    if (k < spec_part.size() &&
                        (spec_part[k] == '+' || spec_part[k] == '-' || spec_part[k] == ' ')) {
                        if (spec_part[k] == '+') flags |= 2u;
                        else if (spec_part[k] == ' ') flags |= 4u;
                        ++k;
                    }
                    if (k < spec_part.size() && spec_part[k] == '#') { flags |= 8u; ++k; }
                    if (k < spec_part.size() && spec_part[k] == '0') { flags |= 1u; ++k; }
                    uint32_t width = 0u;
                    while (k < spec_part.size() && spec_part[k] >= '0' && spec_part[k] <= '9') {
                        width = width * 10u + static_cast<uint32_t>(spec_part[k++] - '0');
                        if (width > 255u) return false;
                    }
                    uint32_t prec = 0u;
                    if (k < spec_part.size() && spec_part[k] == '.') {
                        ++k;
                        flags |= 16u;
                        while (k < spec_part.size() && spec_part[k] >= '0' && spec_part[k] <= '9') {
                            prec = prec * 10u + static_cast<uint32_t>(spec_part[k++] - '0');
                            if (prec > 64u) return false;
                        }
                    }
                    char conv = 0;
                    if (k < spec_part.size()) {
                        conv = spec_part[k++];
                    }
                    if (k != spec_part.size()) return false;
                    if (conv == 0) {
                        if (at.IsIntegral() && at.id() != LogicalTypeId::HUGEINT &&
                            at.id() != LogicalTypeId::UHUGEINT) {
                            conv = 'd';
                        } else if (at.id() == LogicalTypeId::FLOAT ||
                                   at.id() == LogicalTypeId::DOUBLE ||
                                   at.id() == LogicalTypeId::DECIMAL) {
                            return false;
                        } else {
                            conv = 's';
                        }
                    }
                    if (conv != 'd' && conv != 'b' && conv != 'o' && conv != 'x' && conv != 'X' &&
                        conv != 'f' && conv != 'F' && conv != 'e' && conv != 'E' &&
                        conv != 'g' && conv != 'G' && conv != 's') {
                        return false;
                    }
                    if ((conv == 'd' || conv == 'b' || conv == 'o' || conv == 'x' || conv == 'X')) {
                        if ((flags & 16u) != 0u) return false;
                        if (!at.IsIntegral() || at.id() == LogicalTypeId::HUGEINT ||
                            at.id() == LogicalTypeId::UHUGEINT) {
                            return false;
                        }
                    }
                    if ((conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' ||
                         conv == 'g' || conv == 'G') &&
                        at.id() != LogicalTypeId::FLOAT && at.id() != LogicalTypeId::DOUBLE &&
                        at.id() != LogicalTypeId::DECIMAL) {
                        return false;
                    }
                    p.has_fmt_spec = true;
                    p.spec_bytes[0] = 1u; // is_fmt = 1 (format)
                    p.spec_bytes[1] = static_cast<uint8_t>(conv);
                    p.spec_bytes[2] = align;
                    p.spec_bytes[3] = fill_ch;
                    p.spec_bytes[4] = flags;
                    p.spec_bytes[5] = static_cast<uint8_t>(width);
                    p.spec_bytes[6] = static_cast<uint8_t>(prec);
                    p.spec_bytes[7] = 0u;
                }
                push_lit(cur_lit);
                cur_lit.clear();
                pieces.push_back(p);
                arg_used[idx] = true;
                i = close;
            } else if (c == '}') {
                if (i + 1u < fmt.size() && fmt[i + 1u] == '}') {
                    cur_lit.push_back('}');
                    ++i;
                    continue;
                }
                return false;
            } else {
                cur_lit.push_back(c);
            }
        }
        push_lit(cur_lit);
    }

    // Ensure any unreferenced extra args cannot silently drop NULL propagation.
    for (size_t a = 0u; a < num_args; ++a) {
        if (!arg_used[a]) {
            if (!fn.children[1u + a] ||
                fn.children[1u + a]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                return false;
            }
            if (fn.children[1u + a]->Cast<BoundConstantExpression>().value.IsNull()) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
        }
    }

    if (input.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }
    if (pieces.empty()) {
        out_col = MakeConstantColumnOnGpu(Value(""), fn.return_type, input.row_count,
                                          state.device_id);
        return true;
    }

    // Evaluate each distinct argument once; format each piece (either plain text or FmtSpecDesc).
    std::vector<DeviceColumn> raw_args(num_args);
    for (size_t i = 0u; i < num_args; ++i) {
        if (!arg_used[i]) continue;
        raw_args[i] = EvaluateExprOnGpu(state, input, *fn.children[1u + i], site);
    }

    std::vector<DeviceColumn> piece_cols(pieces.size());
    std::vector<const DeviceColumn *> seq;
    seq.reserve(pieces.size());
    bool any_full = false;
    for (size_t pi = 0u; pi < pieces.size(); ++pi) {
        const Piece &p = pieces[pi];
        if (p.is_lit) {
            piece_cols[pi] = MakeConstantColumnOnGpu(Value(p.lit), LogicalType::VARCHAR, 1ULL,
                                                     state.device_id);
            seq.push_back(&piece_cols[pi]);
            continue;
        }
        const size_t aidx = p.arg_idx - 1u;
        DeviceColumn c = ShareColumn(raw_args[aidx]);
        if (p.has_fmt_spec) {
            const uint8_t conv = p.spec_bytes[1];
            const bool is_flt = (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' ||
                                 conv == 'g' || conv == 'G');
            if (conv == 's') {
                if (c.logical_type.id() != LogicalTypeId::VARCHAR) {
                    DeviceColumn txt;
                    if (!TryFormatTextOnGpu(state, c, LogicalType::VARCHAR, txt)) return false;
                    c = std::move(txt);
                }
            } else if (is_flt) {
                if (c.logical_type.id() != LogicalTypeId::DOUBLE) {
                    c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
                }
            }
            if (c.IsStoreRef() || c.IsIndexedStoreRef() || c.IsTransientDict()) {
                if (c.dtype != TENZZA_DTYPE_VARCHAR) {
                    c = MaterializeStoreRefToFlatOnGpu(c, state.device_id);
                }
            }
            std::vector<const DeviceColumn *> fargs(1u, &c);
            DeviceColumn formatted;
            if (!TryRunR7DynOpOnGpu(state, input,
                                    static_cast<uint8_t>(TENZZA_STR_DYN_PRINTF_FMT), fargs,
                                    reinterpret_cast<const char *>(p.spec_bytes), 8u,
                                    LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR,
                                    "str.printf_fmt_spec", formatted)) {
                return false;
            }
            c = std::move(formatted);
        } else {
            if (lname == "format" && c.logical_type.id() == LogicalTypeId::DECIMAL) {
                c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
            }
            if (arg_reinterpret_i64[aidx]) {
                if (c.IsStoreRef() || c.IsIndexedStoreRef()) {
                    c = MaterializeStoreRefToFlatOnGpu(c, state.device_id);
                }
                if (c.dtype != TENZZA_DTYPE_U64) return false;
                c.dtype = TENZZA_DTYPE_I64;
                c.logical_type = LogicalType::BIGINT;
            }
            if (c.logical_type.id() != LogicalTypeId::VARCHAR) {
                DeviceColumn txt;
                if (!TryFormatTextOnGpu(state, c, LogicalType::VARCHAR, txt)) {
                    return false;
                }
                c = std::move(txt);
            }
            if (c.IsIndexedStoreRef() || c.IsTransientDict()) {
                EnsureFlatOnGpu(c, state.device_id);
            }
        }
        if (c.row_count == input.row_count) any_full = true;
        piece_cols[pi] = std::move(c);
        seq.push_back(&piece_cols[pi]);
    }

    if (pieces.size() == 1u) {
        if (pieces[0].is_lit) {
            out_col = MakeConstantColumnOnGpu(Value(pieces[0].lit), fn.return_type,
                                              input.row_count, state.device_id);
            return true;
        }
        out_col = std::move(piece_cols[0]);
        out_col.logical_type = fn.return_type;
        return true;
    }

    DeviceColumn first_expanded;
    if (!any_full && input.row_count > 1ULL && pieces[0].is_lit) {
        first_expanded = MakeConstantColumnOnGpu(Value(pieces[0].lit), LogicalType::VARCHAR,
                                                 input.row_count, state.device_id);
        seq[0] = &first_expanded;
    }

    // Fold via mode=1 (|| NULL-propagating concat) in batches of <= 16.
    size_t pos = 0u;
    DeviceColumn acc;
    bool have_acc = false;
    while (pos < seq.size()) {
        std::vector<TenzzaColumnView> views;
        views.reserve(16u);
        if (have_acc) views.push_back(acc.MakeView());
        while (pos < seq.size() && views.size() < 16u) {
            views.push_back(seq[pos++]->MakeView());
        }
        ScopedR7RawViewGuard rg(state.device_id);
        const int32_t rc = sapi.string_concat(
            views.data(), static_cast<uint32_t>(views.size()), 1u, nullptr, 0u, 0u, &rg.view,
            state.device_id);
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            throw FlatVarcharOverflowException(
                "NATIVE_PLAN_UNAVAILABLE: printf/format output exceeds 32-bit offset limit");
        }
        if (rc != TENZZA_STRING_OK) return false;
        acc = AdoptR7RawViewToColumn(rg, fn.return_type, TENZZA_DTYPE_VARCHAR, state.device_id);
        have_acc = true;
        state.RecordVariant("str.printf_format", "string_concat");
        state.RecordKernelLaunch(1ULL);
    }
    out_col = std::move(acc);
    return true;
}

// ---------------------------------------------------------------------------
// 5. Fixed-Offset Session TIMESTAMPTZ <-> TIMESTAMP / DATE Casts on GPU
// ---------------------------------------------------------------------------

inline bool TryShiftTimestampMicrosByMinutesOnGpu(ExecRuntimeState &state,
                                                  const DeviceColumn &src_ts,
                                                  int32_t offset_min, bool subtract,
                                                  const LogicalType &dst_type,
                                                  DeviceColumn &out_col) {
    if (offset_min == 0) {
        out_col = ShareColumn(src_ts);
        out_col.logical_type = dst_type;
        return true;
    }
    DeviceTable dummy;
    dummy.row_count = src_ts.row_count;
    dummy.device_id = state.device_id;
    DeviceColumn off_col = MakeConstantColumnOnGpu(
        Value::BIGINT(static_cast<int64_t>(offset_min)), LogicalType::BIGINT, 1ULL,
        state.device_id);
    std::vector<const DeviceColumn *> args;
    args.push_back(&src_ts);
    args.push_back(&off_col);
    char params[3] = {7 /* minutes */, static_cast<char>(subtract ? 1 : 0), 0 /* TS_US */};
    return TryRunR7DynOpOnGpu(state, dummy, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT), args,
                              params, kR7MathTsAddDynInterval, dst_type, TENZZA_DTYPE_I64,
                              "temporal.tstz_shift", out_col);
}

inline bool TryRunTzdbCastShiftOnGpuR7(ExecRuntimeState &state, const DeviceColumn &src_ts,
                                       int32_t op_kind, const LogicalType &dst_type,
                                       DeviceColumn &out_col) {
    Value cal_val;
    if (state.exec_ctx.client.TryGetCurrentSetting("Calendar", cal_val) && !cal_val.IsNull() &&
        StringUtil::Lower(cal_val.ToString()) != "gregorian") {
        return false;
    }
    Value tz_val;
    if (!state.exec_ctx.client.TryGetCurrentSetting("TimeZone", tz_val) || tz_val.IsNull()) {
        return false;
    }
    const std::string zone = tz_val.ToString();
    if (zone.empty() || zone.find('\0') != std::string::npos) return false;
    const auto eval_tz = GetM6LongTailApi().eval_tzdb_zone;
    if (eval_tz == nullptr || !GetPrimitivesApi().device_free) return false;

    DeviceColumn flat = src_ts.IsFlat() ? ShareColumn(src_ts)
                                        : MaterializeStoreRefToFlatOnGpu(src_ts, state.device_id);
    if (flat.dtype != TENZZA_DTYPE_I64) return false;
    TenzzaTzdbEvalSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.op_kind = op_kind;
    spec.h_tz_name = zone.c_str();
    spec.tz_name_len = static_cast<uint32_t>(zone.size());
    const TenzzaColumnView src_v = flat.MakeView();
    DeviceColumn dst = AllocateDeviceColumn(dst_type, TENZZA_DTYPE_I64, flat.row_count, 0ULL,
                                            src_v.d_valid_bits != nullptr, state.device_id);
    TenzzaColumnView dst_v = dst.MakeMutableView();
    const int32_t rc = eval_tz(&src_v, &spec, &dst_v, state.device_id);
    if (rc != TENZZA_EXPR_OK) return false;
    dst.row_count = dst_v.row_count;
    dst.has_nulls = (dst_v.has_nulls != 0u);
    state.RecordVariant("temporal.tzdb_cast", "expr_tzdb_zone");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

inline bool TryEvalTimestamptzCastOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                                        const LogicalType &dst_type, DeviceColumn &out_col) {
    const LogicalTypeId sid = src.logical_type.id();
    const LogicalTypeId did = dst_type.id();
    const bool s_tz = (sid == LogicalTypeId::TIMESTAMP_TZ);
    const bool d_tz = (did == LogicalTypeId::TIMESTAMP_TZ);
    if (!s_tz && !d_tz) return false;

    int32_t off_min = 0;
    uint8_t tz_id = 0u;
    std::string tz_name;
    const bool is_fixed = TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name);

    if (s_tz && did == LogicalTypeId::TIMESTAMP) {
        if (is_fixed) {
            return TryShiftTimestampMicrosByMinutesOnGpu(state, src, off_min, false, dst_type,
                                                         out_col);
        }
        return TryRunTzdbCastShiftOnGpuR7(state, src, TENZZA_TZ_TO_LOCAL_TS, dst_type, out_col);
    }
    if (sid == LogicalTypeId::TIMESTAMP && d_tz) {
        if (is_fixed) {
            return TryShiftTimestampMicrosByMinutesOnGpu(state, src, off_min, true, dst_type,
                                                         out_col);
        }
        return TryRunTzdbCastShiftOnGpuR7(state, src, TENZZA_TZ_FROM_LOCAL_TS, dst_type, out_col);
    }
    if (s_tz && did == LogicalTypeId::DATE) {
        DeviceColumn local_ts;
        const bool ok = is_fixed
                            ? TryShiftTimestampMicrosByMinutesOnGpu(state, src, off_min, false,
                                                                    LogicalType::TIMESTAMP,
                                                                    local_ts)
                            : TryRunTzdbCastShiftOnGpuR7(state, src, TENZZA_TZ_TO_LOCAL_TS,
                                                         LogicalType::TIMESTAMP, local_ts);
        if (!ok) return false;
        uint64_t meta = 0u;
        if (!PlanGpuCast(LogicalType::TIMESTAMP, LogicalType::DATE, meta)) return false;
        const uint8_t fl = TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW |
                           (meta ? expr_cast::kLogicalCast : 0u);
        out_col = EvalUnaryVmOp(state, TENZZA_EOP_CAST, local_ts, dst_type, TENZZA_DTYPE_I32, fl,
                                0u, meta);
        return true;
    }
    if (sid == LogicalTypeId::DATE && d_tz) {
        uint64_t meta = 0u;
        if (!PlanGpuCast(LogicalType::DATE, LogicalType::TIMESTAMP, meta)) return false;
        const uint8_t fl = TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW |
                           (meta ? expr_cast::kLogicalCast : 0u);
        DeviceColumn local_ts = EvalUnaryVmOp(state, TENZZA_EOP_CAST, src, LogicalType::TIMESTAMP,
                                              TENZZA_DTYPE_I64, fl, 0u, meta);
        if (is_fixed) {
            return TryShiftTimestampMicrosByMinutesOnGpu(state, local_ts, off_min, true, dst_type,
                                                         out_col);
        }
        return TryRunTzdbCastShiftOnGpuR7(state, local_ts, TENZZA_TZ_FROM_LOCAL_TS, dst_type,
                                          out_col);
    }
    return false;
}

// ---------------------------------------------------------------------------
// 6. Hardened GPU STRFTIME Runner (StoreRef flatten, %z/%Z, TIMESTAMPTZ/TIME/TS_S|MS|NS)
//    + DAYNAME / MONTHNAME + Dynamic Format Strings
// ---------------------------------------------------------------------------

inline bool TryRunSingleStrftimeOnGpuR7(ExecRuntimeState &state, const DeviceColumn &temporal_in,
                                        const std::string &fmt_str, const LogicalType &out_ltype,
                                        DeviceColumn &out_col) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_strftime == nullptr) return false;
    std::string fmt_err;
    if (!ValidateExtendedStrftimeFormat(fmt_str, fmt_err)) return false;

    const LogicalTypeId tid = temporal_in.logical_type.id();
    uint64_t meta = 0ULL;
    DeviceColumn work_col = ShareColumn(temporal_in);
    if (tid == LogicalTypeId::TIMESTAMP_TZ) {
        int32_t off_min = 0;
        uint8_t tz_id = 0u;
        std::string tz_name;
        if (TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name)) {
            // Fail closed if %Z is requested for a fixed zone whose name is not in kTzNames[].
            if (tz_id == 0u && fmt_str.find("%Z") != std::string::npos) {
                return false;
            }
            if (off_min != 0) {
                DeviceColumn shifted;
                if (!TryShiftTimestampMicrosByMinutesOnGpu(state, work_col, off_min, false,
                                                           LogicalType::TIMESTAMP, shifted)) {
                    return false;
                }
                work_col = std::move(shifted);
            }
            const uint16_t enc = EncodeFixedTzOffsetMin(off_min);
            meta = 0x10ULL | (static_cast<uint64_t>(enc) << 8u) |
                   (static_cast<uint64_t>(tz_id) << 24u);
        } else {
            // Non-fixed IANA zone (e.g. Asia/Shanghai, America/New_York): shift UTC -> local via
            // GPU TZDB transition table whenever %z/%Z (offset/abbr) are not requested.
            if (fmt_str.find("%z") != std::string::npos || fmt_str.find("%Z") != std::string::npos) {
                return false;
            }
            DeviceColumn shifted;
            if (!TryRunTzdbCastShiftOnGpuR7(state, work_col, TENZZA_TZ_TO_LOCAL_TS,
                                            LogicalType::TIMESTAMP, shifted)) {
                return false;
            }
            work_col = std::move(shifted);
        }
    } else if (tid == LogicalTypeId::TIME) {
        meta = 1ULL;
    } else if (tid == LogicalTypeId::TIMESTAMP_SEC) {
        meta = 2ULL;
    } else if (tid == LogicalTypeId::TIMESTAMP_MS) {
        meta = 3ULL;
    } else if (tid == LogicalTypeId::TIMESTAMP_NS) {
        meta = 4ULL;
    } else if (tid != LogicalTypeId::DATE && tid != LogicalTypeId::TIMESTAMP) {
        return false;
    }

    if (work_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }
    if (work_col.IsStoreRef() || work_col.IsIndexedStoreRef() || work_col.IsTransientDict()) {
        work_col = MaterializeStoreRefToFlatOnGpu(work_col, state.device_id);
    }

    uint64_t est = std::max<uint64_t>(16ULL, static_cast<uint64_t>(fmt_str.size()) + 16ULL);
    uint64_t byte_cap = std::max<uint64_t>(64ULL, work_col.row_count * est);
    const uint64_t kMaxInit = 1024ULL << 20;
    if (byte_cap > kMaxInit) byte_cap = kMaxInit;

    for (int attempt = 0; attempt < 3; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR,
                                                work_col.row_count, byte_cap, true,
                                                state.device_id);
        TenzzaColumnView src_view = work_col.MakeView();
        src_view._reserved_m2 = meta;
        TenzzaColumnView dst_view = dst.MakeMutableView();
        const int32_t rc = api.expr_eval_strftime(
            &src_view, fmt_str.data(), static_cast<uint32_t>(fmt_str.size()), &dst_view,
            state.device_id);
        if (rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL && attempt < 2) {
            uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, byte_cap * 2ULL);
            const uint64_t kMaxCap = 0xF0000000ULL;
            if (next_cap > kMaxCap && dst_view.byte_count <= kMaxCap) next_cap = dst_view.byte_count;
            if (next_cap > byte_cap) { byte_cap = next_cap; continue; }
        }
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) return false;
        if (rc != TENZZA_EXPR_OK) {
            MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_strftime");
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant("expr.strftime", "expr_strftime");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return true;
    }
    return false;
}

inline bool TryEvalDayMonthNameOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     const BoundFunctionExpression &fn, const std::string &lname,
                                     ExprLoweringSite site, DeviceColumn &out_col) {
    if ((lname != "dayname" && lname != "monthname") || fn.children.size() != 1u ||
        !fn.children[0] || fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const LogicalTypeId cid = fn.children[0]->return_type.id();
    if (cid != LogicalTypeId::DATE && cid != LogicalTypeId::TIMESTAMP &&
        cid != LogicalTypeId::TIMESTAMP_TZ) {
        return false;
    }
    DeviceColumn temporal_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    const std::string fmt = (lname == "dayname") ? "%A" : "%B";
    DeviceColumn raw_str;
    if (!TryRunSingleStrftimeOnGpuR7(state, temporal_col, fmt, fn.return_type, raw_str)) {
        return false;
    }
    if (raw_str.row_count == 0ULL) {
        out_col = std::move(raw_str);
        return true;
    }
    // DuckDB returns NULL (not 'infinity'/'-infinity') for dayname/monthname on non-finite temporals.
    DeviceColumn is_fin;
    std::vector<const DeviceColumn *> fin_args(1u, &temporal_col);
    if (!TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                            fin_args, nullptr, kR7MathTemporalIsFinite, LogicalType::BOOLEAN,
                            TENZZA_DTYPE_BOOL, "temporal.isfinite_daymonth", is_fin)) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.string_case_when == nullptr) {
        return false;
    }
    const TenzzaColumnView c_view = is_fin.MakeView();
    const TenzzaColumnView t_view = raw_str.MakeView();
    ScopedR7RawViewGuard rg(state.device_id);
    const int32_t rc = sapi.string_case_when(&c_view, &t_view, 1u, nullptr, raw_str.row_count,
                                             &rg.view, state.device_id);
    if (rc != TENZZA_STRING_OK) {
        return false;
    }
    out_col = AdoptR7RawViewToColumn(rg, fn.return_type, TENZZA_DTYPE_VARCHAR, state.device_id);
    state.RecordKernelLaunch(1ULL);
    return true;
}

// Dynamic STRFTIME format string evaluator: extracts distinct non-null format strings (up to 64),
// evaluates each format on GPU via tenzza_expr_eval_strftime, and merges via tenzza_string_case_when!
inline bool TryEvalDynamicStrftimeOnGpuR7(ExecRuntimeState &state, const DeviceColumn &temporal_col,
                                          const DeviceColumn &fmt_col, const LogicalType &out_ltype,
                                          DeviceColumn &out_col) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.string_case_when == nullptr ||
        sapi.expr_eval_strftime == nullptr) {
        return false;
    }
    const uint64_t n = temporal_col.row_count;
    if (n == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }
    if (fmt_col.row_count != n && fmt_col.row_count != 1ULL) return false;

    // For bounded dynamic format columns (<= 64 distinct formats), extract unique formats on host
    // ONLY via lightweight dictionary/value scan (zero DuckDB host_scalar_rows!).
    DeviceColumn flat_fmt =
        (fmt_col.IsStoreRef() || fmt_col.IsIndexedStoreRef() || fmt_col.IsTransientDict())
            ? MaterializeStoreRefToFlatOnGpu(fmt_col, state.device_id)
            : ShareColumn(fmt_col);

    // Limit host distinct-format scan to reasonably sized format buffers (<= 16 MiB)
    if (flat_fmt.byte_count > (16ULL << 20)) return false;

    std::vector<uint32_t> h_offs(flat_fmt.row_count + 1ULL, 0u);
    std::vector<uint8_t> h_chars(std::max<uint64_t>(1ULL, flat_fmt.byte_count), 0u);
    std::vector<uint64_t> h_valid;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.memcpy_d2h == nullptr) return false;
    if (papi.memcpy_d2h(h_offs.data(), flat_fmt.offsets.Data(),
                        (flat_fmt.row_count + 1ULL) * sizeof(uint32_t), state.device_id) != 0) {
        return false;
    }
    if (flat_fmt.byte_count > 0ULL &&
        papi.memcpy_d2h(h_chars.data(), flat_fmt.data.Data(), flat_fmt.byte_count,
                        state.device_id) != 0) {
        return false;
    }
    if (flat_fmt.has_nulls && !flat_fmt.valid_bits.Empty()) {
        h_valid.resize(BitmaskWordCount(flat_fmt.row_count), 0ULL);
        if (papi.memcpy_d2h(h_valid.data(), flat_fmt.valid_bits.Data(),
                            h_valid.size() * sizeof(uint64_t), state.device_id) != 0) {
            return false;
        }
    }

    std::vector<std::string> uniq_fmts;
    std::unordered_map<std::string, size_t> seen;
    for (uint64_t r = 0ULL; r < flat_fmt.row_count; ++r) {
        if (!h_valid.empty() && ((h_valid[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) continue;
        const uint32_t s = h_offs[r];
        const uint32_t e = h_offs[r + 1ULL];
        if (e < s || e > flat_fmt.byte_count) return false;
        std::string f(reinterpret_cast<const char *>(h_chars.data() + s), e - s);
        if (seen.find(f) == seen.end()) {
            std::string err;
            if (!ValidateExtendedStrftimeFormat(f, err)) return false;
            if (uniq_fmts.size() >= 64u) return false;
            seen[f] = uniq_fmts.size();
            uniq_fmts.push_back(f);
        }
    }

    if (uniq_fmts.empty()) {
        out_col = MakeAllNullColumnOnGpu(out_ltype, n, state.device_id);
        return true;
    }
    if (uniq_fmts.size() == 1u && !flat_fmt.has_nulls) {
        return TryRunSingleStrftimeOnGpuR7(state, temporal_col, uniq_fmts[0], out_ltype, out_col);
    }

    // Build conditions (fmt_col == uniq_fmts[k]) and branch results (strftime(temporal_col, uniq_fmts[k])) on GPU.
    std::vector<DeviceColumn> conds;
    std::vector<DeviceColumn> thens;
    conds.reserve(uniq_fmts.size());
    thens.reserve(uniq_fmts.size());
    for (size_t k = 0u; k < uniq_fmts.size(); ++k) {
        DeviceColumn res_k;
        if (!TryRunSingleStrftimeOnGpuR7(state, temporal_col, uniq_fmts[k], out_ltype, res_k)) {
            return false;
        }
        LoweredStringOp eq_op;
        eq_op.op_kind = TENZZA_STR_OP_EQ;
        eq_op.has_like_desc = true;
        eq_op.pattern_storage.assign(uniq_fmts[k].begin(), uniq_fmts[k].end());
        eq_op.like_desc.num_segments = uniq_fmts[k].empty() ? 0u : 1u;
        eq_op.like_desc.seg_offsets[0] = 0u;
        eq_op.like_desc.seg_lengths[0] = static_cast<uint32_t>(uniq_fmts[k].size());
        eq_op.like_desc.anchored_start = 1u;
        eq_op.like_desc.anchored_end = 1u;
        eq_op.SyncPointers();
        DeviceColumn cond_k = EvaluateStringOpOnGpu(state, eq_op, flat_fmt);
        if (cond_k.row_count == 1ULL && n > 1ULL) {
            // Broadcast single-row condition if fmt_col was scalar
            cond_k = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, n,
                                             state.device_id);
        }
        conds.push_back(std::move(cond_k));
        thens.push_back(std::move(res_k));
    }

    std::vector<TenzzaColumnView> c_views(uniq_fmts.size());
    std::vector<TenzzaColumnView> t_views(uniq_fmts.size());
    for (size_t k = 0u; k < uniq_fmts.size(); ++k) {
        c_views[k] = conds[k].MakeView();
        t_views[k] = thens[k].MakeView();
    }
    ScopedR7RawViewGuard rg(state.device_id);
    const int32_t rc = sapi.string_case_when(
        c_views.data(), t_views.data(), static_cast<uint32_t>(uniq_fmts.size()), nullptr, n,
        &rg.view, state.device_id);
    if (rc != TENZZA_STRING_OK) return false;
    out_col = AdoptR7RawViewToColumn(rg, out_ltype, TENZZA_DTYPE_VARCHAR, state.device_id);
    state.RecordVariant("expr.strftime_dyn", "expr_strftime");
    state.RecordKernelLaunch(1ULL);
    return true;
}

} // namespace r7_ops
} // namespace tenzza
} // namespace duckdb
