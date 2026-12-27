// SPDX-License-Identifier: Apache-2.0
// Extended DuckDB 1.3.0 temporal expression lowering (extended EXTRACT/DATE_PART,
// extended DATE_TRUNC, generalized DATE_DIFF, LAST_DAY, and TIME_BUCKET).
// Strict -std=c++11.

#include "planner/expr_program_lowerer.hpp"
#include "planner/expr_cast_policy.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <limits>

namespace duckdb {
namespace tenzza {
namespace expr_lower_detail {

namespace {

bool EmitCheckedDateToTimestampCastTemporal(ExprLoweringBuilder &b, uint8_t dreg,
                                            uint8_t &out_ts_reg) {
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

} // namespace

std::string NormalizeDatePartUnit(const std::string &raw) {
    const std::string u = StringUtil::Lower(raw);
    if (u == "year" || u == "years" || u == "yr" || u == "yrs" || u == "y") return "year";
    if (u == "quarter" || u == "quarters") return "quarter";
    if (u == "month" || u == "months" || u == "mon" || u == "mons") return "month";
    if (u == "day" || u == "days" || u == "d" || u == "dayofmonth") return "day";
    if (u == "hour" || u == "hours" || u == "hr" || u == "hrs" || u == "h") return "hour";
    if (u == "minute" || u == "minutes" || u == "min" || u == "mins" || u == "m") return "minute";
    if (u == "second" || u == "seconds" || u == "sec" || u == "secs" || u == "s") return "second";
    if (u == "millisecond" || u == "milliseconds" || u == "ms" || u == "msec" || u == "msecs" ||
        u == "msecond" || u == "mseconds") {
        return "millisecond";
    }
    if (u == "microsecond" || u == "microseconds" || u == "us" || u == "usec" || u == "usecs" ||
        u == "usecond" || u == "useconds") {
        return "microsecond";
    }
    if (u == "dow" || u == "dayofweek" || u == "weekday") return "dow";
    if (u == "isodow") return "isodow";
    if (u == "doy" || u == "dayofyear") return "doy";
    if (u == "week" || u == "weeks" || u == "w" || u == "weekofyear") return "week";
    if (u == "isoyear") return "isoyear";
    if (u == "yearweek") return "yearweek";
    if (u == "decade" || u == "decades" || u == "dec" || u == "decs") return "decade";
    if (u == "century" || u == "centuries" || u == "cent" || u == "c") return "century";
    if (u == "millennium" || u == "millennia" || u == "millenium" || u == "mil" || u == "mils") {
        return "millennium";
    }
    if (u == "epoch") return "epoch";
    if (u == "julian" || u == "jd") return "julian";
    if (u == "era") return "era";
    return u;
}

bool ExprLoweringBuilder::EmitFloorBucketI64(uint8_t val_reg, int64_t width, uint8_t orig_mod_reg,
                                             bool has_orig_reg, int64_t orig_mod_const,
                                             uint8_t &out_reg) {
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    out.has_checked_overflow = true;
    uint8_t cW = 0u, c0 = 0u;
    if (!EmitConstI64(width, cW) || !EmitConstI64(0LL, c0)) return false;

    uint8_t orig_r = 0u;
    const bool use_orig = has_orig_reg || (orig_mod_const != 0LL);
    if (has_orig_reg) {
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_MOD, TENZZA_DTYPE_I64, orig_mod_reg, cW), orig_r)) {
            return false;
        }
    } else if (orig_mod_const != 0LL) {
        if (!EmitConstI64(orig_mod_const % width, orig_r)) return false;
    }

    uint8_t d_adj = val_reg;
    if (use_orig) {
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, val_reg, orig_r, 0u,
                                     ov_fl),
                       d_adj)) {
            return false;
        }
    }

    uint8_t q_raw = 0u, q0 = 0u, rem = 0u, lt0 = 0u, rne0 = 0u, need_sub = 0u, adj = 0u, q = 0u;
    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, d_adj, cW), q_raw) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, q_raw, cW), q0) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_MOD, TENZZA_DTYPE_I64, d_adj, cW), rem) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, d_adj, c0), lt0) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_NOT_EQUAL, TENZZA_DTYPE_BOOL, rem, c0), rne0) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, lt0, rne0), need_sub) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, need_sub, cW, c0), adj) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, q0, adj, 0u, ov_fl), q)) {
        return false;
    }
    if (!use_orig) {
        out_reg = q;
        return true;
    }
    return EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, q, orig_r, 0u, ov_fl),
                     out_reg);
}

bool ExprLoweringBuilder::LowerExtendedExtract(const Expression &arg, const std::string &unit,
                                               const LogicalType &ret_type, uint8_t &out_reg,
                                               bool &handled) {
    handled = false;
    const bool is_ext_int =
        (unit == "isodow" || unit == "isoyear" || unit == "yearweek" || unit == "decade" ||
         unit == "century" || unit == "millennium" || unit == "era" ||
         unit == "millisecond" || unit == "microsecond");
    const bool is_julian = (unit == "julian");
    if (!is_ext_int && !is_julian) return true;

    const LogicalTypeId sid = arg.return_type.id();
    const LogicalTypeId rid = ret_type.id();
    if (sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP) return true;
    if (is_ext_int && rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::INTEGER) return true;
    if (is_julian && rid != LogicalTypeId::DOUBLE && rid != LogicalTypeId::FLOAT) return true;

    handled = true;
    uint8_t creg = 0u;
    if (!LowerNode(arg, creg)) return false;
    const TenzzaDType src_dt = (sid == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    const uint8_t src_aux = static_cast<uint8_t>(src_dt);
    const TenzzaDType dst_dt = (rid == LogicalTypeId::INTEGER) ? TENZZA_DTYPE_I32
                             : (rid == LogicalTypeId::FLOAT)   ? TENZZA_DTYPE_F32
                             : (rid == LogicalTypeId::DOUBLE)  ? TENZZA_DTYPE_F64
                                                               : TENZZA_DTYPE_I64;

    if (is_julian) {
        uint8_t y = 0u, is_nf = 0u, z = 0u, safe_x = 0u, c_jd = 0u, null_f64 = 0u, jd_f64 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       y) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, y), is_nf) ||
            !(sid == LogicalTypeId::DATE ? EmitConstI32(0, z) : EmitConstI64(0LL, z)) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, src_dt, is_nf, z, creg), safe_x) ||
            !EmitConstI64(2440588LL, c_jd) ||
            !EmitNullConst(LogicalType::DOUBLE, null_f64)) {
            return false;
        }
        if (sid == LogicalTypeId::DATE) {
            uint8_t d64 = 0u, d_off = 0u, d_f64 = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, safe_x, 0u, 0u, 0u,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                           d64) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d64, c_jd), d_off) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_F64, d_off, 0u, 0u, 0u,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                           d_f64) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_F64, is_nf, null_f64,
                                         d_f64),
                           jd_f64)) {
                return false;
            }
        } else {
            uint8_t d64 = 0u, c_us_day = 0u, day_us = 0u, tod_us = 0u, tod_f64 = 0u;
            uint8_t c_us_day_f = 0u, frac = 0u, d_off = 0u, d_f64 = 0u, sum_f = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_DAY, TENZZA_DTYPE_I64, safe_x, 0u,
                                         0u, 0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                           d64) ||
                !EmitConstI64(86400000000LL, c_us_day) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, d64, c_us_day),
                           day_us) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, safe_x, day_us),
                           tod_us) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_F64, tod_us, 0u, 0u, 0u,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                           tod_f64) ||
                !EmitConstF64(86400000000.0, c_us_day_f) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_DIVIDE, TENZZA_DTYPE_F64, tod_f64, c_us_day_f),
                           frac) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d64, c_jd), d_off) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_F64, d_off, 0u, 0u, 0u,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                           d_f64) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_F64, frac, d_f64), sum_f) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_F64, is_nf, null_f64,
                                         sum_f),
                           jd_f64)) {
                return false;
            }
        }
        if (dst_dt == TENZZA_DTYPE_F32) {
            return EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_F32, jd_f64, 0u, 0u, 0u,
                                           static_cast<uint8_t>(TENZZA_DTYPE_F64)),
                             out_reg);
        }
        out_reg = jd_f64;
        return true;
    }

    uint8_t res64 = 0u;
    if (unit == "isodow") {
        uint8_t dow = 0u, c0 = 0u, c7 = 0u, is0 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_DOW, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       dow) ||
            !EmitConstI64(0LL, c0) || !EmitConstI64(7LL, c7) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, dow, c0), is0) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is0, c7, dow),
                       res64)) {
            return false;
        }
    } else if (unit == "isoyear" || unit == "yearweek") {
        uint8_t y = 0u, m = 0u, w = 0u;
        uint8_t c1 = 0u, c12 = 0u, c52 = 0u, cm1 = 0u, c0 = 0u;
        uint8_t m1 = 0u, w52 = 0u, c_prev = 0u, m12 = 0u, w1 = 0u, c_next = 0u;
        uint8_t adj1 = 0u, adj = 0u, iy = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       y) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_MONTH, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       m) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_WEEK, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       w) ||
            !EmitConstI64(1LL, c1) || !EmitConstI64(12LL, c12) || !EmitConstI64(52LL, c52) ||
            !EmitConstI64(-1LL, cm1) || !EmitConstI64(0LL, c0) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, m, c1), m1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, w, c52),
                       w52) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, m1, w52), c_prev) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, m, c12), m12) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, w, c1), w1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, m12, w1), c_next) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, c_next, c1, c0),
                       adj1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, c_prev, cm1, adj1),
                       adj) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, y, adj), iy)) {
            return false;
        }
        if (unit == "isoyear") {
            res64 = iy;
        } else {
            uint8_t c100 = 0u, pos = 0u, neg_w = 0u, sw = 0u, iy100 = 0u;
            if (!EmitConstI64(100LL, c100) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, iy, c0), pos) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_NEG, TENZZA_DTYPE_I64, w), neg_w) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, pos, w, neg_w),
                           sw) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, iy, c100), iy100) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, iy100, sw), res64)) {
                return false;
            }
        }
    } else if (unit == "decade") {
        uint8_t y = 0u, c10 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       y) ||
            !EmitConstI64(10LL, c10) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, y, c10), res64)) {
            return false;
        }
    } else if (unit == "century" || unit == "millennium") {
        const int64_t div = (unit == "century") ? 100LL : 1000LL;
        uint8_t y = 0u, c0 = 0u, c1 = 0u, cD = 0u;
        uint8_t pos = 0u, ym1 = 0u, pq = 0u, pv = 0u, nq = 0u, nv = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       y) ||
            !EmitConstI64(0LL, c0) || !EmitConstI64(1LL, c1) || !EmitConstI64(div, cD) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, y, c0), pos) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, y, c1), ym1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, ym1, cD), pq) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, pq, c1), pv) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, y, cD), nq) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, nq, c1), nv) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, pos, pv, nv), res64)) {
            return false;
        }
    } else if (unit == "era") {
        uint8_t y = 0u, is_nf = 0u, c0 = 0u, c1 = 0u, pos = 0u, ev = 0u, null64 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       y) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, y), is_nf) ||
            !EmitConstI64(0LL, c0) || !EmitConstI64(1LL, c1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, y, c0), pos) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, pos, c1, c0), ev) ||
            !EmitNullConst(LogicalType::BIGINT, null64) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, null64, ev),
                       res64)) {
            return false;
        }
    } else {
        uint8_t y = 0u, is_nf = 0u, c0 = 0u, null64 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       y) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, y), is_nf) ||
            !EmitConstI64(0LL, c0) ||
            !EmitNullConst(LogicalType::BIGINT, null64)) {
            return false;
        }
        if (sid == LogicalTypeId::DATE) {
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, null64, c0),
                           res64)) {
                return false;
            }
        } else {
            uint8_t safe_x = 0u, m0 = 0u, diff = 0u, v = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, c0, creg),
                           safe_x) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_MINUTE, TENZZA_DTYPE_I64, safe_x,
                                         0u, 0u, 0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                           m0) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, safe_x, m0),
                           diff)) {
                return false;
            }
            v = diff;
            if (unit == "millisecond") {
                uint8_t c1000 = 0u;
                if (!EmitConstI64(1000LL, c1000) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, diff, c1000),
                               v)) {
                    return false;
                }
            }
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, null64, v),
                           res64)) {
                return false;
            }
        }
    }

    if (dst_dt == TENZZA_DTYPE_I32) {
        out.has_checked_overflow = true;
        return EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I32, res64, 0u, 0u,
                                       static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW),
                                       static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                         out_reg);
    }
    out_reg = res64;
    return true;
}

bool ExprLoweringBuilder::LowerExtendedDateTrunc(const Expression &arg, const std::string &unit,
                                                 const LogicalType &ret_type, uint8_t &out_reg,
                                                 bool &handled) {
    handled = false;
    const bool is_sub_sec = (unit == "microsecond" || unit == "millisecond");
    const bool is_alias_sec = (unit == "epoch");
    const bool is_alias_day =
        (unit == "dow" || unit == "isodow" || unit == "doy" || unit == "julian");
    const bool is_alias_week = (unit == "yearweek");
    const bool is_isoyear = (unit == "isoyear");
    const bool is_multi_year = (unit == "decade" || unit == "century" || unit == "millennium");
    if (!is_sub_sec && !is_alias_sec && !is_alias_day && !is_alias_week && !is_isoyear &&
        !is_multi_year) {
        return true;
    }
    const LogicalTypeId sid = arg.return_type.id();
    const LogicalTypeId rid = ret_type.id();
    if (is_sub_sec) {
        const bool same_ts =
            ((sid == LogicalTypeId::TIMESTAMP && rid == LogicalTypeId::TIMESTAMP) ||
             (sid == LogicalTypeId::TIMESTAMP_TZ && rid == LogicalTypeId::TIMESTAMP_TZ));
        const bool from_date =
            (sid == LogicalTypeId::DATE &&
             (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP));
        if (!same_ts && !from_date) return true;
        handled = true;
        uint8_t creg = 0u;
        if (!LowerNode(arg, creg)) return false;
        if (sid == LogicalTypeId::DATE) {
            if (rid == LogicalTypeId::DATE) {
                out_reg = creg;
                return true;
            }
            out.has_checked_overflow = true;
            return EmitCheckedDateToTimestampCastTemporal(*this, creg, out_reg);
        }
        if (unit == "microsecond") {
            out_reg = creg;
            return true;
        }
        uint8_t y = 0u, is_nf = 0u, c0 = 0u, c1000 = 0u, safe_x = 0u;
        uint8_t sec_ts = 0u, sub_us = 0u, q_ms = 0u, ms_us = 0u, res = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                       y) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, y), is_nf) ||
            !EmitConstI64(0LL, c0) || !EmitConstI64(1000LL, c1000) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, c0, creg),
                       safe_x) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_SECOND, TENZZA_DTYPE_I64, safe_x, 0u,
                                     0u, 0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                       sec_ts) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, safe_x, sec_ts),
                       sub_us) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, sub_us, c1000), q_ms) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, q_ms, c1000), ms_us) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, sec_ts, ms_us), res)) {
            return false;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, creg, res),
                         out_reg);
    }

    if (is_alias_sec) {
        if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP) ||
            rid != LogicalTypeId::TIMESTAMP) {
            return true;
        }
        handled = true;
        uint8_t creg = 0u;
        if (!LowerNode(arg, creg)) return false;
        if (sid == LogicalTypeId::DATE) {
            out.has_checked_overflow = true;
            return EmitCheckedDateToTimestampCastTemporal(*this, creg, out_reg);
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_SECOND, TENZZA_DTYPE_I64, creg, 0u,
                                       0u, 0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                         out_reg);
    }

    if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP) ||
        (rid != LogicalTypeId::DATE && rid != LogicalTypeId::TIMESTAMP)) {
        return true;
    }

    if (is_alias_day || is_alias_week) {
        handled = true;
        uint8_t creg = 0u;
        if (!LowerNode(arg, creg)) return false;
        const uint8_t src_aux =
            static_cast<uint8_t>((sid == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64);
        const TenzzaExprOp op =
            is_alias_week ? TENZZA_EOP_DATE_TRUNC_WEEK : TENZZA_EOP_DATE_TRUNC_DAY;
        if (rid == LogicalTypeId::DATE) {
            if (is_alias_day && sid == LogicalTypeId::DATE) {
                out_reg = creg;
                return true;
            }
            return EmitInstr(MakeExprInstr(op, TENZZA_DTYPE_I32, creg, 0u, 0u, 0u, src_aux),
                             out_reg);
        }
        uint8_t days_reg = creg;
        if (sid == LogicalTypeId::TIMESTAMP || is_alias_week) {
            if (!EmitInstr(MakeExprInstr(op, TENZZA_DTYPE_I32, creg, 0u, 0u, 0u, src_aux),
                           days_reg)) {
                return false;
            }
        }
        out.has_checked_overflow = true;
        return EmitCheckedDateToTimestampCastTemporal(*this, days_reg, out_reg);
    }

    handled = true;
    const uint8_t src_aux =
        static_cast<uint8_t>((sid == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64);
    uint8_t creg = 0u, is_nf = 0u, d_res = 0u;
    if (is_isoyear) {
        uint8_t iy = 0u, c1970 = 0u, safe_iy = 0u, c1 = 0u, c4 = 0u, jan4 = 0u;
        bool iy_handled = false;
        if (!LowerNode(arg, creg) ||
            !LowerExtendedExtract(arg, "isoyear", LogicalType::BIGINT, iy, iy_handled) ||
            !iy_handled ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, iy), is_nf) ||
            !EmitConstI64(1970LL, c1970) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, c1970, iy),
                       safe_iy) ||
            !EmitConstI64(1LL, c1) || !EmitConstI64(4LL, c4) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MAKE_DATE, TENZZA_DTYPE_I32, safe_iy, c1, c4,
                                     static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)),
                       jan4) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_WEEK, TENZZA_DTYPE_I32, jan4, 0u, 0u, 0u,
                                     static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                       d_res)) {
            return false;
        }
    } else {
        const int64_t div = (unit == "decade") ? 10LL : ((unit == "century") ? 100LL : 1000LL);
        uint8_t y = 0u, c1970 = 0u, safe_y = 0u, cD = 0u, q = 0u, ty = 0u, c1 = 0u;
        if (!LowerNode(arg, creg) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                     src_aux),
                       y) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, y), is_nf) ||
            !EmitConstI64(1970LL, c1970) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, c1970, y),
                       safe_y) ||
            !EmitConstI64(div, cD) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, safe_y, cD), q) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, q, cD), ty) ||
            !EmitConstI64(1LL, c1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MAKE_DATE, TENZZA_DTYPE_I32, ty, c1, c1,
                                     static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)),
                       d_res)) {
            return false;
        }
    }
    out.has_checked_overflow = true;
    if (rid == LogicalTypeId::DATE) {
        uint8_t orig_d = creg;
        if (sid == LogicalTypeId::TIMESTAMP) {
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_DAY, TENZZA_DTYPE_I32, creg, 0u, 0u,
                                         0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                           orig_d)) {
                return false;
            }
        }
        return EmitInstr(
            MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I32, is_nf, orig_d, d_res), out_reg);
    }
    uint8_t ts_res = 0u, orig_ts = creg;
    if (!EmitCheckedDateToTimestampCastTemporal(*this, d_res, ts_res)) {
        return false;
    }
    if (sid == LogicalTypeId::DATE) {
        uint8_t c0_32 = 0u, orig_nf = 0u;
        if (!EmitConstI32(0, c0_32) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I32, is_nf, creg, c0_32),
                       orig_nf) ||
            !EmitCheckedDateToTimestampCastTemporal(*this, orig_nf, orig_ts)) {
            return false;
        }
    }
    return EmitInstr(
        MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, orig_ts, ts_res), out_reg);
}

bool ExprLoweringBuilder::LowerLastDay(const BoundFunctionExpression &fn, uint8_t &out_reg,
                                       bool &handled) {
    handled = false;
    if (fn.children.size() != 1u || !fn.children[0] ||
        fn.return_type.id() != LogicalTypeId::DATE) {
        return true;
    }
    const LogicalTypeId sid = fn.children[0]->return_type.id();
    if (sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP) return true;
    handled = true;
    const TenzzaDType src_dt = (sid == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    const uint8_t src_aux = static_cast<uint8_t>(src_dt);
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    uint8_t creg = 0u, y = 0u, is_nf = 0u, z = 0u, safe_x = 0u;
    uint8_t m0 = 0u, m1 = 0u, c1_32 = 0u, ld = 0u, null32 = 0u;
    if (!LowerNode(*fn.children[0], creg) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                 src_aux),
                   y) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, y), is_nf) ||
        !(sid == LogicalTypeId::DATE ? EmitConstI32(0, z) : EmitConstI64(0LL, z)) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, src_dt, is_nf, z, creg), safe_x) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_MONTH, TENZZA_DTYPE_I32, safe_x, 0u, 0u, 0u,
                                 src_aux),
                   m0) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD_MONTHS_INTERVAL, TENZZA_DTYPE_I32, m0, 0xFFu, 0u,
                                 ov_fl, 0u, 1LL, 0ULL),
                   m1) ||
        !EmitConstI32(1, c1_32) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I32, m1, c1_32, 0u, ov_fl),
                   ld) ||
        !EmitNullConst(LogicalType::DATE, null32)) {
        return false;
    }
    out.has_checked_overflow = true;
    return EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I32, is_nf, null32, ld),
                     out_reg);
}

bool ExprLoweringBuilder::LowerTimeBucket(const BoundFunctionExpression &fn, uint8_t &out_reg,
                                          bool &handled) {
    handled = false;
    if ((fn.children.size() != 2u && fn.children.size() != 3u) ||
        !fn.children[0] || !fn.children[1]) {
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
    if (!TryExtractConstInterval(*fn.children[0], iv_null, iv)) {
        return true;
    }
    if (iv_null) {
        handled = true;
        return EmitNullConst(fn.return_type, out_reg);
    }

    int64_t bucket_us = 0LL;
    const bool is_micros =
        (iv.months == 0 && TryIntervalFixedMicros(iv.days, iv.micros, bucket_us) &&
         bucket_us > 0LL);
    const bool is_months = (iv.months > 0 && iv.days == 0 && iv.micros == 0);
    if (!is_micros && !is_months) {
        return true;
    }

    const bool has_arg2 = (fn.children.size() == 3u && fn.children[2] != nullptr);
    bool arg2_is_offset = false;
    bool arg2_is_origin = false;
    interval_t off_iv;
    off_iv.months = 0; off_iv.days = 0; off_iv.micros = 0;
    int64_t off_fixed_us = 0LL;
    if (has_arg2) {
        const LogicalTypeId id2 = fn.children[2]->return_type.id();
        if (id2 == LogicalTypeId::INTERVAL) {
            bool off_null = false;
            if (!TryExtractConstInterval(*fn.children[2], off_null, off_iv)) return true;
            if (off_null) {
                handled = true;
                return EmitNullConst(fn.return_type, out_reg);
            }
            if (!TryIntervalFixedMicros(off_iv.days, off_iv.micros, off_fixed_us)) return true;
            if (off_iv.months == std::numeric_limits<int32_t>::min() ||
                off_iv.days == std::numeric_limits<int32_t>::min() ||
                off_fixed_us == std::numeric_limits<int64_t>::min()) {
                handled = true;
                return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                            "TIME_BUCKET offset interval exceeds negatable range");
            }
            if (is_months && sid == LogicalTypeId::DATE && off_iv.micros != 0LL) return true;
            arg2_is_offset = true;
        } else if (id2 == sid) {
            arg2_is_origin = true;
        } else {
            return true;
        }
    }

    handled = true;
    const TenzzaDType io_dt = (sid == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    const uint8_t io_aux = static_cast<uint8_t>(io_dt);
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    out.has_checked_overflow = true;

    uint8_t creg = 0u, y_in = 0u, is_nf = 0u, z_in = 0u, safe_x = 0u;
    if (!LowerNode(*fn.children[1], creg) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, creg, 0u, 0u, 0u,
                                 io_aux),
                   y_in) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, y_in), is_nf) ||
        !(sid == LogicalTypeId::DATE ? EmitConstI32(0, z_in) : EmitConstI64(0LL, z_in)) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, io_dt, is_nf, z_in, creg), safe_x)) {
        return false;
    }

    uint8_t orig_bad = 0u;
    bool check_orig_bad = false;
    uint8_t orig_safe = 0u;
    if (arg2_is_origin) {
        uint8_t oreg = 0u, oy = 0u, safe_x_masked = 0u;
        if (!LowerNode(*fn.children[2], oreg) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, oreg, 0u, 0u, 0u,
                                     io_aux),
                       oy) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, oy), orig_bad) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, io_dt, orig_bad, z_in, oreg),
                       orig_safe) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, io_dt, orig_bad, z_in, safe_x),
                       safe_x_masked)) {
            return false;
        }
        safe_x = safe_x_masked;
        check_orig_bad = true;
    }

    auto apply_ts_offset = [&](uint8_t ts_r, int32_t m_off, int64_t us_off,
                               uint8_t &res_r) -> bool {
        uint8_t cur = ts_r;
        if (m_off != 0) {
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD_MONTHS_INTERVAL, TENZZA_DTYPE_I64, cur,
                                         0xFFu, 0u, ov_fl, 0u, static_cast<int64_t>(m_off), 0ULL),
                           cur)) {
                return false;
            }
        }
        if (us_off != 0LL) {
            uint8_t c_us = 0u;
            if (!EmitConstI64(us_off, c_us) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, cur, c_us, 0u, ov_fl),
                           cur)) {
                return false;
            }
        }
        res_r = cur;
        return true;
    };

    uint8_t bucket_io = 0u;
    if (is_micros) {
        const int64_t kDefaultOriginMicros = 10959LL * Interval::MICROS_PER_DAY;
        const bool pure_days =
            (sid == LogicalTypeId::DATE && !arg2_is_offset &&
             (bucket_us % Interval::MICROS_PER_DAY == 0LL));
        if (pure_days) {
            const int64_t width_days = bucket_us / Interval::MICROS_PER_DAY;
            uint8_t x64 = 0u, o64 = 0u, b64 = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, safe_x, 0u, 0u, 0u,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                           x64)) {
                return false;
            }
            if (arg2_is_origin) {
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, orig_safe, 0u, 0u,
                                             0u, static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                               o64) ||
                    !EmitFloorBucketI64(x64, width_days, o64, true, 0LL, b64)) {
                    return false;
                }
            } else {
                if (!EmitFloorBucketI64(x64, width_days, 0u, false, 10959LL, b64)) return false;
            }
            // Reject finite bucket underflow/overflow onto +/-INT32_MAX (DATE +/-infinity
            // sentinels) or INT32_MIN: ABS(INT32_MIN) and ABS(+/-INT32_MAX)+1 overflow I32.
            uint8_t b32 = 0u, abs_b = 0u, c1 = 0u, abs_p1 = 0u, chk_z = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I32, b64, 0u, 0u, ov_fl,
                                         static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                           b32) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ABS, TENZZA_DTYPE_I32, b32, 0u, 0u, ov_fl),
                           abs_b) ||
                !EmitConstI32(1, c1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I32, abs_b, c1, 0u, ov_fl),
                           abs_p1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I32, abs_p1, abs_p1),
                           chk_z) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I32, b32, chk_z),
                           bucket_io)) {
                return false;
            }
        } else {
            uint8_t ts_in = safe_x;
            if (sid == LogicalTypeId::DATE) {
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_SECOND, TENZZA_DTYPE_I64,
                                             safe_x, 0u, 0u, 0u,
                                             static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                               ts_in)) {
                    return false;
                }
            }
            if (arg2_is_offset) {
                if (!apply_ts_offset(ts_in, -off_iv.months, -off_fixed_us, ts_in)) return false;
            }
            uint8_t b_ts = 0u;
            const bool check_tstz_sub_ovf =
                (sid == LogicalTypeId::TIMESTAMP_TZ && iv.days == 0 && iv.micros > 0LL);
            auto emit_tstz_sub_guard = [&](uint8_t orig_full_reg) -> bool {
                // DuckDB icu-timebucket.cpp:69 checks `ts_micros - origin_micros` before
                // modulo ONLY for sub-day TIMESTAMPTZ buckets (months == 0, days == 0, micros > 0).
                uint8_t sub_chk = 0u, zero_dep = 0u, ts_chk = 0u;
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, ts_in,
                                             orig_full_reg, 0u, ov_fl),
                               sub_chk) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_XOR, TENZZA_DTYPE_I64, sub_chk,
                                             sub_chk),
                               zero_dep) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, ts_in, zero_dep),
                               ts_chk)) {
                    return false;
                }
                ts_in = ts_chk;
                return true;
            };
            if (arg2_is_origin) {
                uint8_t o_ts = orig_safe;
                if (sid == LogicalTypeId::DATE) {
                    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_SECOND, TENZZA_DTYPE_I64,
                                                 orig_safe, 0u, 0u, 0u,
                                                 static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                                   o_ts)) {
                        return false;
                    }
                }
                if (check_tstz_sub_ovf && !emit_tstz_sub_guard(o_ts)) return false;
                if (!EmitFloorBucketI64(ts_in, bucket_us, o_ts, true, 0LL, b_ts)) return false;
            } else {
                if (check_tstz_sub_ovf) {
                    uint8_t c_orig = 0u;
                    if (!EmitConstI64(kDefaultOriginMicros, c_orig) ||
                        !emit_tstz_sub_guard(c_orig)) {
                        return false;
                    }
                }
                if (!EmitFloorBucketI64(ts_in, bucket_us, 0u, false, kDefaultOriginMicros, b_ts)) {
                    return false;
                }
            }
            if (arg2_is_offset) {
                if (!apply_ts_offset(b_ts, off_iv.months, off_fixed_us, b_ts)) return false;
            }
            if (sid == LogicalTypeId::DATE) {
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_DAY, TENZZA_DTYPE_I32, b_ts, 0u,
                                             0u, 0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                               bucket_io)) {
                    return false;
                }
            } else {
                bucket_io = b_ts;
            }
        }
    } else {
        const int64_t width_months = static_cast<int64_t>(iv.months);
        const int64_t kDefaultOriginMonths = 360LL;
        uint8_t shifted = safe_x;
        if (arg2_is_offset) {
            if (sid == LogicalTypeId::DATE) {
                if (off_iv.months != 0) {
                    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD_MONTHS_INTERVAL, TENZZA_DTYPE_I32,
                                                 shifted, 0xFFu, 0u, ov_fl, 0u,
                                                 -static_cast<int64_t>(off_iv.months), 0ULL),
                                   shifted)) {
                        return false;
                    }
                }
                if (off_iv.days != 0) {
                    uint8_t c_nd = 0u;
                    if (!EmitConstI32(-off_iv.days, c_nd) ||
                        !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I32, shifted, c_nd,
                                                 0u, ov_fl),
                                   shifted)) {
                        return false;
                    }
                }
            } else {
                if (!apply_ts_offset(shifted, -off_iv.months, -off_fixed_us, shifted)) return false;
            }
        }

        auto emit_epoch_months = [&](uint8_t t_reg, uint8_t &em_reg) -> bool {
            uint8_t ty = 0u, tm = 0u, c1970 = 0u, c12 = 0u, c1 = 0u;
            uint8_t dy = 0u, y12 = 0u, m0 = 0u;
            return EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, t_reg, 0u,
                                           0u, 0u, io_aux),
                             ty) &&
                   EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_MONTH, TENZZA_DTYPE_I64, t_reg, 0u,
                                           0u, 0u, io_aux),
                             tm) &&
                   EmitConstI64(1970LL, c1970) && EmitConstI64(12LL, c12) &&
                   EmitConstI64(1LL, c1) &&
                   EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, ty, c1970), dy) &&
                   EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, dy, c12), y12) &&
                   EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, tm, c1), m0) &&
                   EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, y12, m0), em_reg);
        };

        uint8_t ts_m = 0u, b_m = 0u;
        if (!emit_epoch_months(shifted, ts_m)) return false;
        if (arg2_is_origin) {
            uint8_t o_m = 0u;
            if (!emit_epoch_months(orig_safe, o_m) ||
                !EmitFloorBucketI64(ts_m, width_months, o_m, true, 0LL, b_m)) {
                return false;
            }
        } else {
            if (!EmitFloorBucketI64(ts_m, width_months, 0u, false, kDefaultOriginMonths, b_m)) {
                return false;
            }
        }

        uint8_t c0 = 0u, c1 = 0u, c12 = 0u, c13 = 0u, c1970 = 0u;
        uint8_t q12 = 0u, r12 = 0u, lt0 = 0u, rne0 = 0u, neg_rem = 0u;
        uint8_t y_base = 0u, y_m1 = 0u, out_y = 0u, m_p1 = 0u, m_p13 = 0u, out_m = 0u, out_d = 0u;
        if (!EmitConstI64(0LL, c0) || !EmitConstI64(1LL, c1) || !EmitConstI64(12LL, c12) ||
            !EmitConstI64(13LL, c13) || !EmitConstI64(1970LL, c1970) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, b_m, c12), q12) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MOD, TENZZA_DTYPE_I64, b_m, c12), r12) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, b_m, c0), lt0) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_NOT_EQUAL, TENZZA_DTYPE_BOOL, r12, c0), rne0) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, lt0, rne0), neg_rem) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, c1970, q12), y_base) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, y_base, c1), y_m1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, neg_rem, y_m1, y_base),
                       out_y) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r12, c1), m_p1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r12, c13), m_p13) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, neg_rem, m_p13, m_p1),
                       out_m) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MAKE_DATE, TENZZA_DTYPE_I32, out_y, out_m, c1,
                                     ov_fl),
                       out_d)) {
            return false;
        }
        if (sid == LogicalTypeId::DATE) {
            bucket_io = out_d;
            if (arg2_is_offset) {
                if (off_iv.months != 0) {
                    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD_MONTHS_INTERVAL, TENZZA_DTYPE_I32,
                                                 bucket_io, 0xFFu, 0u, ov_fl, 0u,
                                                 static_cast<int64_t>(off_iv.months), 0ULL),
                                   bucket_io)) {
                        return false;
                    }
                }
                if (off_iv.days != 0) {
                    uint8_t c_d = 0u;
                    if (!EmitConstI32(off_iv.days, c_d) ||
                        !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I32, bucket_io, c_d,
                                                 0u, ov_fl),
                                   bucket_io)) {
                        return false;
                    }
                }
            }
        } else {
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_SECOND, TENZZA_DTYPE_I64, out_d, 0u,
                                         0u, 0u, static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                           bucket_io)) {
                return false;
            }
            if (arg2_is_offset) {
                if (!apply_ts_offset(bucket_io, off_iv.months, off_fixed_us, bucket_io)) {
                    return false;
                }
            }
        }
    }

    uint8_t fin = 0u;
    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, io_dt, is_nf, creg, bucket_io), fin)) {
        return false;
    }
    if (check_orig_bad) {
        uint8_t null_io = 0u;
        if (!EmitNullConst(fn.return_type, null_io)) return false;
        return EmitInstr(
            MakeExprInstr(TENZZA_EOP_CASE_WHEN, io_dt, orig_bad, null_io, fin), out_reg);
    }
    out_reg = fin;
    return true;
}

bool ExprLoweringBuilder::LowerDateDiff(const BoundFunctionExpression &fn, uint8_t &out_reg,
                                        bool &handled) {
    handled = false;
    if (fn.children.size() != 3u || !fn.children[0] || !fn.children[1] || !fn.children[2]) {
        return true;
    }
    bool unit_null = false;
    std::string unit;
    if (!TryExtractConstVarchar(*fn.children[0], unit_null, unit)) {
        return true;
    }
    if (fn.return_type.id() != LogicalTypeId::BIGINT) {
        return true;
    }
    const LogicalTypeId sid1 = fn.children[1]->return_type.id();
    const LogicalTypeId sid2 = fn.children[2]->return_type.id();
    if (sid1 != sid2 || (sid1 != LogicalTypeId::TIMESTAMP && sid1 != LogicalTypeId::DATE)) {
        return true;
    }
    if (unit_null) {
        handled = true;
        return EmitNullConst(LogicalType::BIGINT, out_reg);
    }
    const std::string lu = NormalizeDatePartUnit(unit);
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    const TenzzaDType s_dt = (sid1 == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    const uint8_t s_aux = static_cast<uint8_t>(s_dt);

    if (lu == "year" || lu == "decade" || lu == "century" || lu == "millennium" ||
        lu == "month" || lu == "quarter" || lu == "isoyear") {
        handled = true;
        uint8_t r1 = 0u, r2 = 0u;
        if (!LowerNode(*fn.children[1], r1) || !LowerNode(*fn.children[2], r2)) return false;
        out.has_checked_overflow = true;
        if (lu == "isoyear") {
            uint8_t iy1 = 0u, iy2 = 0u;
            bool h1 = false, h2 = false;
            if (!LowerExtendedExtract(*fn.children[1], "isoyear", LogicalType::BIGINT, iy1, h1) ||
                !LowerExtendedExtract(*fn.children[2], "isoyear", LogicalType::BIGINT, iy2, h2) ||
                !h1 || !h2) {
                return false;
            }
            return EmitInstr(
                MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, iy2, iy1, 0u, ov_fl), out_reg);
        }
        uint8_t y1 = 0u, y2 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u,
                                     s_aux),
                       y1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u,
                                     s_aux),
                       y2)) {
            return false;
        }
        if (lu == "year") {
            return EmitInstr(
                MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, y2, y1, 0u, ov_fl), out_reg);
        }
        if (lu == "decade" || lu == "century" || lu == "millennium") {
            const int64_t div = (lu == "decade") ? 10LL : ((lu == "century") ? 100LL : 1000LL);
            uint8_t cD = 0u, q1 = 0u, q2 = 0u;
            if (!EmitConstI64(div, cD) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, y1, cD), q1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, y2, cD), q2)) {
                return false;
            }
            return EmitInstr(
                MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, q2, q1, 0u, ov_fl), out_reg);
        }
        uint8_t m1 = 0u, m2 = 0u, c12 = 0u, c1 = 0u;
        uint8_t ym1 = 0u, ym2 = 0u, t1 = 0u, t2 = 0u, s1 = 0u, s2 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_MONTH, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u,
                                     s_aux),
                       m1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_MONTH, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u,
                                     s_aux),
                       m2) ||
            !EmitConstI64(12LL, c12) || !EmitConstI64(1LL, c1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, y1, c12), ym1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, y2, c12), ym2) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, ym1, m1), t1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, ym2, m2), t2) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, t1, c1), s1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, t2, c1), s2)) {
            return false;
        }
        if (lu == "quarter") {
            uint8_t c3 = 0u;
            if (!EmitConstI64(3LL, c3) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, s1, c3), s1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, s2, c3), s2)) {
                return false;
            }
        }
        return EmitInstr(
            MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, s2, s1, 0u, ov_fl), out_reg);
    }

    if (lu != "week" && lu != "day" && lu != "hour" && lu != "minute" &&
        lu != "second" && lu != "millisecond" && lu != "microsecond") {
        return true;
    }
    handled = true;
    uint8_t r1 = 0u, r2 = 0u;
    if (!LowerNode(*fn.children[1], r1) || !LowerNode(*fn.children[2], r2)) {
        return false;
    }
    // Compact 4-instruction infinity/NULL zero-mask z:
    // EXTRACT_YEAR returns SQL NULL for NULL or +/-infinity; BIT_XOR(yo, yo) yields
    // 0 (valid) when both inputs are finite and SQL NULL when either is NULL or +/-infinity.
    uint8_t y1 = 0u, y2 = 0u, yo = 0u, z = 0u;
    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u, s_aux),
                   y1) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u, s_aux),
                   y2) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_OR, TENZZA_DTYPE_I64, y1, y2), yo) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_XOR, TENZZA_DTYPE_I64, yo, yo), z)) {
        return false;
    }

    if (sid1 == LogicalTypeId::DATE) {
        uint8_t d1 = 0u, d2 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u,
                                     static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                       d1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u,
                                     static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                       d2)) {
            return false;
        }
        if (lu == "millisecond" || lu == "microsecond") {
            // DuckDB DateDiff calls checked Date::EpochMicroseconds on both finite DATEs
            // (returning NULL if either is +/-infinity/NULL, throwing on out-of-TS-range DATEs).
            out.has_checked_overflow = true;
            uint8_t sd1 = 0u, sd2 = 0u, c_day_us = 0u, ts1 = 0u, ts2 = 0u;
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d1, z), sd1) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d2, z), sd2) ||
                !EmitConstI64(86400000000LL, c_day_us) ||
                !EmitInstr(
                    MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, sd1, c_day_us, 0u, ov_fl),
                    ts1) ||
                !EmitInstr(
                    MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, sd2, c_day_us, 0u, ov_fl),
                    ts2)) {
                return false;
            }
            if (lu == "millisecond") {
                uint8_t c1000 = 0u, q1 = 0u, q2 = 0u;
                if (!EmitConstI64(1000LL, c1000) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, ts1, c1000),
                               q1) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, ts2, c1000),
                               q2)) {
                    return false;
                }
                return EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, q2, q1),
                                 out_reg);
            }
            return EmitInstr(
                MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, ts2, ts1, 0u, 0u, 2u),
                out_reg);
        }
        uint8_t diff = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, d2, d1), diff)) {
            return false;
        }
        if (lu == "day") {
            return EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, diff, z), out_reg);
        }
        if (lu == "week") {
            // DuckDB 1.3.0 DateDiff::WeekOperator computes (enddate.days - startdate.days) / 7
            // in 32-bit int32_t arithmetic. Replicate with UB-free 32-bit sign-extending wrap.
            uint8_t c_m32 = 0u, c_s32 = 0u, u32 = 0u, x = 0u, w32 = 0u, c7 = 0u, q = 0u;
            if (!EmitConstI64(0xFFFFFFFFLL, c_m32) ||
                !EmitConstI64(0x80000000LL, c_s32) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_AND, TENZZA_DTYPE_I64, diff, c_m32), u32) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_XOR, TENZZA_DTYPE_I64, u32, c_s32), x) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, x, c_s32), w32) ||
                !EmitConstI64(7LL, c7) ||
                !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, w32, c7), q)) {
                return false;
            }
            return EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, q, z), out_reg);
        }
        const int64_t mul = (lu == "hour") ? 24LL : ((lu == "minute") ? 1440LL : 86400LL);
        uint8_t mul_c = 0u, prod = 0u;
        if (!EmitConstI64(mul, mul_c) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, diff, mul_c), prod)) {
            return false;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, prod, z), out_reg);
    }

    if (lu == "microsecond") {
        out.has_checked_overflow = true;
        uint8_t sr1 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r1, z), sr1)) {
            return false;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, r2, sr1, 0u, ov_fl),
                         out_reg);
    }
    if (lu == "millisecond") {
        out.has_checked_overflow = true;
        uint8_t sr1 = 0u, sr2 = 0u, c1000 = 0u, s1 = 0u, s2 = 0u, rem1 = 0u, rem2 = 0u;
        uint8_t qs1 = 0u, qs2 = 0u, qr1 = 0u, qr2 = 0u, m1 = 0u, m2 = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r1, z), sr1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r2, z), sr2) ||
            !EmitConstI64(1000LL, c1000) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_SECOND, TENZZA_DTYPE_I64, sr1, 0u, 0u,
                                     0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                       s1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_SECOND, TENZZA_DTYPE_I64, sr2, 0u, 0u,
                                     0u, static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                       s2) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, sr1, s1), rem1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, sr2, s2), rem2) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, s1, c1000), qs1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, s2, c1000), qs2) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, rem1, c1000), qr1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, rem2, c1000), qr2) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, qs1, qr1), m1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, qs2, qr2), m2)) {
            return false;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, m2, m1, 0u, ov_fl),
                         out_reg);
    }
    if (lu == "day" || lu == "week") {
        out.has_checked_overflow = true;
        uint8_t d1 = 0u, d2 = 0u, sd1 = 0u, diff = 0u;
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_DAY, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u,
                                     static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                       d1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_DAY, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u,
                                     static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                       d2) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d1, z), sd1) ||
            !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, d2, sd1, 0u, ov_fl),
                       diff)) {
            return false;
        }
        if (lu == "week") {
            uint8_t c7 = 0u;
            if (!EmitConstI64(7LL, c7)) return false;
            return EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, diff, c7), out_reg);
        }
        out_reg = diff;
        return true;
    }
    const TenzzaExprOp trunc_op = (lu == "hour") ? TENZZA_EOP_DATE_TRUNC_HOUR
                                : (lu == "minute") ? TENZZA_EOP_DATE_TRUNC_MINUTE
                                                   : TENZZA_EOP_DATE_TRUNC_SECOND;
    const int64_t ts_div = (lu == "hour") ? 3600000000LL
                         : (lu == "minute") ? 60000000LL
                                            : 1000000LL;
    uint8_t t1 = 0u, t2 = 0u, div_c = 0u, q1 = 0u, q2 = 0u, diff = 0u;
    if (!EmitInstr(MakeExprInstr(trunc_op, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u,
                                 static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                   t1) ||
        !EmitInstr(MakeExprInstr(trunc_op, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u,
                                 static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                   t2) ||
        !EmitConstI64(ts_div, div_c) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, t1, div_c), q1) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, t2, div_c), q2) ||
        !EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, q2, q1), diff)) {
        return false;
    }
    return EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, diff, z), out_reg);
}

bool LowerDateSubHelper(ExprLoweringBuilder &b, const BoundFunctionExpression &fn,
                        uint8_t &out_reg, bool &handled, bool &used_checked_ovf) {
    handled = false;
    used_checked_ovf = false;
    if (fn.children.size() != 3u || !fn.children[0] || !fn.children[1] || !fn.children[2]) {
        return true;
    }
    if (fn.return_type.id() != LogicalTypeId::BIGINT) {
        return true;
    }
    bool unit_null = false;
    std::string unit;
    if (!TryExtractConstVarchar(*fn.children[0], unit_null, unit)) {
        return true;
    }
    const LogicalTypeId sid1 = fn.children[1]->return_type.id();
    const LogicalTypeId sid2 = fn.children[2]->return_type.id();
    if (sid1 != sid2 || (sid1 != LogicalTypeId::TIMESTAMP && sid1 != LogicalTypeId::DATE)) {
        return true;
    }
    if (unit_null) {
        handled = true;
        return b.EmitNullConst(LogicalType::BIGINT, out_reg);
    }

    const std::string lu = NormalizeDatePartUnit(unit);
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    const TenzzaDType s_dt = (sid1 == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    const uint8_t s_aux = static_cast<uint8_t>(s_dt);

    // Sub-month complete elapsed units: truncating quotient of checked (end_us - start_us).
    int64_t us_div = 0LL;
    if (lu == "microsecond") us_div = 1LL;
    else if (lu == "millisecond") us_div = 1000LL;
    else if (lu == "second" || lu == "epoch") us_div = 1000000LL;
    else if (lu == "minute") us_div = 60000000LL;
    else if (lu == "hour") us_div = 3600000000LL;
    else if (lu == "day" || lu == "dow" || lu == "isodow" || lu == "doy" || lu == "julian") {
        us_div = 86400000000LL;
    } else if (lu == "week" || lu == "yearweek") {
        us_div = 604800000000LL;
    }

    if (us_div > 0LL) {
        handled = true;
        uint8_t r1 = 0u, r2 = 0u;
        if (!b.LowerNode(*fn.children[1], r1) || !b.LowerNode(*fn.children[2], r2)) {
            return false;
        }
        // 4-instruction infinity/NULL zero-mask z: 0 if both finite, SQL NULL otherwise.
        uint8_t y1 = 0u, y2 = 0u, yo = 0u, z = 0u;
        if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u,
                                       s_aux),
                         y1) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u,
                                       s_aux),
                         y2) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_OR, TENZZA_DTYPE_I64, y1, y2), yo) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_XOR, TENZZA_DTYPE_I64, yo, yo), z)) {
            return false;
        }
        used_checked_ovf = true;
        uint8_t diff = 0u;
        if (sid1 == LogicalTypeId::DATE) {
            uint8_t d1 = 0u, d2 = 0u, sd1 = 0u, sd2 = 0u, c_day_us = 0u, ts1 = 0u, ts2 = 0u;
            if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u,
                                           static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                             d1) ||
                !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u,
                                           static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                             d2) ||
                !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d1, z), sd1) ||
                !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d2, z), sd2) ||
                !b.EmitConstI64(86400000000LL, c_day_us) ||
                !b.EmitInstr(
                    MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, sd1, c_day_us, 0u, ov_fl),
                    ts1) ||
                !b.EmitInstr(
                    MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, sd2, c_day_us, 0u, ov_fl),
                    ts2) ||
                !b.EmitInstr(
                    MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, ts2, ts1, 0u, ov_fl),
                    diff)) {
                return false;
            }
        } else {
            uint8_t sr1 = 0u;
            if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, r1, z), sr1) ||
                !b.EmitInstr(
                    MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, r2, sr1, 0u, ov_fl),
                    diff)) {
                return false;
            }
        }
        if (us_div == 1LL) {
            out_reg = diff;
            return true;
        }
        uint8_t c_div = 0u;
        if (!b.EmitConstI64(us_div, c_div)) return false;
        return b.EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, diff, c_div),
                           out_reg);
    }

    // Complete calendar month/quarter/year/decade/century/millennium units matching
    // DuckDB 1.3.0 DateSub::MonthOperator + Interval::GetAge (including end-of-month clamping).
    int64_t month_div = 0LL;
    if (lu == "month") month_div = 1LL;
    else if (lu == "quarter") month_div = 3LL;
    else if (lu == "year" || lu == "isoyear") month_div = 12LL;
    else if (lu == "decade") month_div = 120LL;
    else if (lu == "century") month_div = 1200LL;
    else if (lu == "millennium") month_div = 12000LL;
    if (month_div == 0LL) {
        return true;
    }

    handled = true;
    uint8_t r1 = 0u, r2 = 0u;
    if (!b.LowerNode(*fn.children[1], r1) || !b.LowerNode(*fn.children[2], r2)) {
        return false;
    }
    uint8_t y1_raw = 0u, y2_raw = 0u, yo = 0u, is_nf = 0u, c0_s = 0u, s1 = 0u, s2 = 0u;
    uint8_t swapped = 0u, lo = 0u, hi = 0u;
    if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, r1, 0u, 0u, 0u,
                                   s_aux),
                     y1_raw) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, r2, 0u, 0u, 0u,
                                   s_aux),
                     y2_raw) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_OR, TENZZA_DTYPE_I64, y1_raw, y2_raw), yo) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, yo), is_nf) ||
        !(sid1 == LogicalTypeId::DATE ? b.EmitConstI32(0, c0_s) : b.EmitConstI64(0LL, c0_s)) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, s_dt, is_nf, c0_s, r1), s1) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, s_dt, is_nf, c0_s, r2), s2)) {
        return false;
    }
    uint8_t date_ts_chk_zero = 0u;
    if (sid1 == LogicalTypeId::DATE) {
        // DuckDB 1.3.0 DateSub converts both finite DATE arguments via Timestamp::FromDatetime,
        // throwing ConversionException on out-of-timestamp-range finite DATEs (while returning
        // NULL if either input is +/-infinity or NULL, where s1 == s2 == 0).
        uint8_t ts1 = 0u, ts2 = 0u, t_or = 0u;
        if (!EmitCheckedDateToTimestampCastTemporal(b, s1, ts1) ||
            !EmitCheckedDateToTimestampCastTemporal(b, s2, ts2) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_OR, TENZZA_DTYPE_I64, ts1, ts2), t_or) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_XOR, TENZZA_DTYPE_I64, t_or, t_or),
                         date_ts_chk_zero)) {
            return false;
        }
        used_checked_ovf = true;
    }
    if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, s1, s2), swapped) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, s_dt, swapped, s2, s1), lo) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, s_dt, swapped, s1, s2), hi)) {
        return false;
    }

    uint8_t yl = 0u, yh = 0u, ml = 0u, mh = 0u, dl = 0u, dh = 0u;
    uint8_t c12 = 0u, dy = 0u, dy12 = 0u, dm = 0u, raw_m = 0u;
    if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, lo, 0u, 0u, 0u,
                                   s_aux),
                     yl)) {
        return false;
    }
    if (sid1 == LogicalTypeId::DATE) {
        if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, yl, date_ts_chk_zero),
                         yl)) {
            return false;
        }
    }
    if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, hi, 0u, 0u, 0u,
                                   s_aux),
                     yh) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_MONTH, TENZZA_DTYPE_I64, lo, 0u, 0u, 0u,
                                   s_aux),
                     ml) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_MONTH, TENZZA_DTYPE_I64, hi, 0u, 0u, 0u,
                                   s_aux),
                     mh) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_DAY, TENZZA_DTYPE_I64, lo, 0u, 0u, 0u, s_aux),
                     dl) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_DAY, TENZZA_DTYPE_I64, hi, 0u, 0u, 0u, s_aux),
                     dh) ||
        !b.EmitConstI64(12LL, c12) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, yh, yl), dy) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, dy, c12), dy12) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, mh, ml), dm) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, dy12, dm), raw_m)) {
        return false;
    }

    // Check whether hi lies on the last day of its month: EXTRACT_MONTH(hi_day + 1) != mh.
    uint8_t hi_d = hi;
    if (sid1 == LogicalTypeId::TIMESTAMP) {
        if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_DAY, TENZZA_DTYPE_I32, hi, 0u, 0u, 0u,
                                       static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                         hi_d)) {
            return false;
        }
    }
    uint8_t c1_32 = 0u, hi_next_d = 0u, mh_next = 0u, is_hi_last = 0u, not_last = 0u, lt_day = 0u;
    uint8_t d_borrow = 0u, need_borrow = 0u;
    if (!b.EmitConstI32(1, c1_32) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I32, hi_d, c1_32), hi_next_d) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_MONTH, TENZZA_DTYPE_I64, hi_next_d, 0u, 0u,
                                   0u, static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                     mh_next) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_NOT_EQUAL, TENZZA_DTYPE_BOOL, mh_next, mh),
                     is_hi_last) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_NOT, TENZZA_DTYPE_BOOL, is_hi_last), not_last) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, dh, dl), lt_day) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, not_last, lt_day),
                     d_borrow)) {
        return false;
    }

    if (sid1 == LogicalTypeId::DATE) {
        need_borrow = d_borrow;
    } else {
        uint8_t lo_d64 = 0u, hi_d64 = 0u, c_us_day = 0u, lo_day_us = 0u, hi_day_us = 0u;
        uint8_t tl = 0u, th = 0u, th_lt_tl = 0u, dl_ge_dh = 0u, t_borrow = 0u;
        if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_DATE_TRUNC_DAY, TENZZA_DTYPE_I64, lo, 0u, 0u, 0u,
                                       static_cast<uint8_t>(TENZZA_DTYPE_I64)),
                         lo_d64) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, hi_d, 0u, 0u, 0u,
                                       static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                         hi_d64) ||
            !b.EmitConstI64(86400000000LL, c_us_day) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, lo_d64, c_us_day),
                         lo_day_us) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, hi_d64, c_us_day),
                         hi_day_us) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, lo, lo_day_us), tl) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, hi, hi_day_us), th) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, th, tl),
                         th_lt_tl) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, dl, dh),
                         dl_ge_dh) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, dl_ge_dh, th_lt_tl),
                         t_borrow) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_OR, TENZZA_DTYPE_BOOL, t_borrow, d_borrow),
                         need_borrow)) {
            return false;
        }
    }

    uint8_t c0 = 0u, c1 = 0u, b_val = 0u, m_pos = 0u, m_neg = 0u, months = 0u, null64 = 0u;
    if (!b.EmitConstI64(0LL, c0) || !b.EmitConstI64(1LL, c1) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, need_borrow, c1, c0),
                     b_val) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, raw_m, b_val), m_pos) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_NEG, TENZZA_DTYPE_I64, m_pos), m_neg) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, swapped, m_neg, m_pos),
                     months)) {
        return false;
    }

    uint8_t val = months;
    if (month_div > 1LL) {
        uint8_t c_mdiv = 0u;
        if (!b.EmitConstI64(month_div, c_mdiv) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, months, c_mdiv),
                         val)) {
            return false;
        }
    }
    if (!b.EmitNullConst(LogicalType::BIGINT, null64)) return false;
    return b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_nf, null64, val),
                       out_reg);
}

bool LowerToTimestampHelper(ExprLoweringBuilder &b, const BoundFunctionExpression &fn,
                            uint8_t &out_reg, bool &handled, bool &used_checked_ovf) {
    handled = false;
    used_checked_ovf = false;
    if (fn.children.size() != 1u || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::DOUBLE ||
        fn.return_type.id() != LogicalTypeId::TIMESTAMP_TZ) {
        return true;
    }
    handled = true;
    uint8_t sreg = 0u, c1e6 = 0u, prod = 0u;
    if (!b.LowerNode(*fn.children[0], sreg) || !b.EmitConstF64(1000000.0, c1e6) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, sreg, c1e6), prod)) {
        return false;
    }
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    used_checked_ovf = true;
    return b.EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, prod, 0u, 0u, ov_fl,
                                     static_cast<uint8_t>(TENZZA_DTYPE_F64)),
                       out_reg);
}

bool LowerEpochUsNsHelper(ExprLoweringBuilder &b, const BoundFunctionExpression &fn,
                          bool is_ns, uint8_t &out_reg, bool &handled, bool &used_checked_ovf) {
    handled = false;
    used_checked_ovf = false;
    if (fn.children.size() != 1u || !fn.children[0] ||
        fn.return_type.id() != LogicalTypeId::BIGINT) {
        return true;
    }
    const LogicalTypeId sid = fn.children[0]->return_type.id();
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);

    if (sid == LogicalTypeId::TIME) {
        handled = true;
        uint8_t x = 0u;
        if (!b.LowerNode(*fn.children[0], x)) return false;
        if (!is_ns) {
            out_reg = x;
            return true;
        }
        uint8_t c1000 = 0u;
        if (!b.EmitConstI64(1000LL, c1000)) return false;
        return b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, x, c1000), out_reg);
    }

    if (sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP &&
        sid != LogicalTypeId::TIMESTAMP_TZ) {
        return true;
    }
    handled = true;
    uint8_t x = 0u;
    if (!b.LowerNode(*fn.children[0], x)) return false;

    if (sid == LogicalTypeId::DATE) {
        uint8_t y = 0u, z = 0u, d64 = 0u, sd = 0u, c_mul = 0u;
        used_checked_ovf = true;
        if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, x, 0u, 0u, 0u,
                                       static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                         y) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_XOR, TENZZA_DTYPE_I64, y, y), z) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, x, 0u, 0u, 0u,
                                       static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                         d64) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d64, z), sd) ||
            !b.EmitConstI64(is_ns ? 86400000000000LL : 86400000000LL, c_mul)) {
            return false;
        }
        return b.EmitInstr(
            MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, sd, c_mul, 0u, ov_fl), out_reg);
    }

    // DuckDB 1.3.0 Timestamp::IsFinite(ts) returns NULL only for +/-INT64_MAX (+/-infinity),
    // preserving INT64_MIN (-9223372036854775808) as finite.
    const int64_t kPosInf = std::numeric_limits<int64_t>::max();
    const int64_t kNegInf = -std::numeric_limits<int64_t>::max();
    uint8_t c_pos = 0u, c_neg = 0u, null_i64 = 0u, eq_pos = 0u, eq_neg = 0u, is_inf = 0u;
    uint8_t fin_x = 0u;
    if (!b.EmitConstI64(kPosInf, c_pos) || !b.EmitConstI64(kNegInf, c_neg) ||
        !b.EmitNullConst(LogicalType::BIGINT, null_i64) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, c_pos), eq_pos) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, c_neg), eq_neg) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_OR, TENZZA_DTYPE_BOOL, eq_pos, eq_neg), is_inf) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_inf, null_i64, x),
                     fin_x)) {
        return false;
    }
    if (!is_ns) {
        out_reg = fin_x;
        return true;
    }
    used_checked_ovf = true;
    uint8_t c1000 = 0u;
    if (!b.EmitConstI64(1000LL, c1000)) {
        return false;
    }
    return b.EmitInstr(
        MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, fin_x, c1000, 0u, ov_fl), out_reg);
}

bool LowerMakeTimestampHelper(ExprLoweringBuilder &b, const BoundFunctionExpression &fn,
                              uint8_t &out_reg, bool &handled, bool &used_checked_ovf) {
    handled = false;
    used_checked_ovf = false;
    if (fn.return_type.id() != LogicalTypeId::TIMESTAMP) {
        return true;
    }
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);

    if (fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::BIGINT) {
        handled = true;
        used_checked_ovf = true;
        // DuckDB 1.3.0 Timestamp::IsFinite(ts) rejects +/-INT64_MAX (+/-9223372036854775807),
        // while INT64_MIN (-9223372036854775808) is finite per timestamp_t::ninfinity().
        const int64_t kPosInf = std::numeric_limits<int64_t>::max();
        const int64_t kNegInf = -std::numeric_limits<int64_t>::max();
        uint8_t sreg = 0u, c_pos = 0u, c_neg = 0u, c0 = 0u, c1 = 0u;
        uint8_t eq_pos = 0u, eq_neg = 0u, is_inf = 0u, chk_in = 0u, chk_p1 = 0u, chk_z = 0u;
        if (!b.LowerNode(*fn.children[0], sreg) ||
            !b.EmitConstI64(kPosInf, c_pos) || !b.EmitConstI64(kNegInf, c_neg) ||
            !b.EmitConstI64(0LL, c0) || !b.EmitConstI64(1LL, c1) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, sreg, c_pos),
                         eq_pos) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, sreg, c_neg),
                         eq_neg) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_OR, TENZZA_DTYPE_BOOL, eq_pos, eq_neg),
                         is_inf) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, is_inf, c_pos, c0),
                         chk_in) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, chk_in, c1, 0u, ov_fl),
                         chk_p1) ||
            !b.EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, chk_p1, chk_p1),
                         chk_z)) {
            return false;
        }
        return b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, sreg, chk_z), out_reg);
    }

    if (fn.children.size() != 6u) {
        return true;
    }
    for (size_t i = 0; i < 6u; ++i) {
        if (!fn.children[i]) return true;
    }
    for (size_t i = 0; i < 5u; ++i) {
        if (fn.children[i]->return_type.id() != LogicalTypeId::BIGINT) return true;
    }
    if (fn.children[5]->return_type.id() != LogicalTypeId::DOUBLE) {
        return true;
    }

    handled = true;
    used_checked_ovf = true;
    uint8_t yr = 0u, mr = 0u, dr = 0u, hr = 0u, minr = 0u, sr = 0u;
    if (!b.LowerNode(*fn.children[0], yr) || !b.LowerNode(*fn.children[1], mr) ||
        !b.LowerNode(*fn.children[2], dr) || !b.LowerNode(*fn.children[3], hr) ||
        !b.LowerNode(*fn.children[4], minr) || !b.LowerNode(*fn.children[5], sr)) {
        return false;
    }

    // 1. Compute `all_nn` across all 6 arguments FIRST so rows with ANY NULL input substitute
    //    safe `(1970, 1, 1)` before `MAKE_DATE` and `d64 * 86400e6` (matching DuckDB SenaryExecutor).
    uint8_t ym_or = 0u, ymd_or = 0u, hm_or = 0u, i5_or = 0u, i5_nn = 0u, s_nn = 0u, all_nn = 0u;
    if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_OR, TENZZA_DTYPE_I64, yr, mr), ym_or) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_OR, TENZZA_DTYPE_I64, ym_or, dr), ymd_or) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_OR, TENZZA_DTYPE_I64, hr, minr), hm_or) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_OR, TENZZA_DTYPE_I64, ymd_or, hm_or), i5_or) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NOT_NULL, TENZZA_DTYPE_BOOL, i5_or), i5_nn) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_IS_NOT_NULL, TENZZA_DTYPE_BOOL, sr), s_nn) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, i5_nn, s_nn), all_nn)) {
        return false;
    }

    // 2. Materialize safe date & day microseconds immediately (frees yr/mr/dr live registers).
    uint8_t c1970 = 0u, c1 = 0u, c86400e6 = 0u;
    uint8_t safe_y = 0u, safe_mo = 0u, safe_d = 0u, date_r = 0u, d64 = 0u, day_us = 0u;
    if (!b.EmitConstI64(1970LL, c1970) || !b.EmitConstI64(1LL, c1) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, all_nn, yr, c1970),
                     safe_y) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, all_nn, mr, c1),
                     safe_mo) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, all_nn, dr, c1),
                     safe_d) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MAKE_DATE, TENZZA_DTYPE_I32, safe_y, safe_mo,
                                   safe_d, ov_fl),
                     date_r) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, date_r, 0u, 0u, 0u,
                                   static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                     d64) ||
        !b.EmitConstI64(86400000000LL, c86400e6) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, d64, c86400e6, 0u,
                                   ov_fl),
                     day_us)) {
        return false;
    }

    // 3. Validate & convert seconds to microseconds (exact DuckDB MakeTimeOperator rounding).
    uint8_t c0_f = 0u, c60_f = 0u, c1e6_f = 0u;
    uint8_t s_ge0 = 0u, s_le60 = 0u, s_ok = 0u, safe_s = 0u;
    uint8_t ss_f = 0u, frac = 0u, us_f = 0u, us_rnd = 0u, ss_us_f = 0u, sec_us_f = 0u, sec_us = 0u;
    if (!b.EmitConstF64(0.0, c0_f) || !b.EmitConstF64(60.0, c60_f) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, sr, c0_f),
                     s_ge0) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, sr, c60_f),
                     s_le60) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, s_ge0, s_le60), s_ok) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_F64, s_ok, sr, c0_f),
                     safe_s) ||
        !b.EmitConstF64(1000000.0, c1e6_f) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_TRUNC, TENZZA_DTYPE_F64, safe_s), ss_f) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_F64, safe_s, ss_f), frac) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, frac, c1e6_f), us_f) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ROUND, TENZZA_DTYPE_F64, us_f, 0xFFu, 0u, 0u, 0u,
                                   0LL, 0ULL),
                     us_rnd) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, ss_f, c1e6_f), ss_us_f) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_F64, ss_us_f, us_rnd), sec_us_f) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, sec_us_f, 0u, 0u, 0u,
                                   static_cast<uint8_t>(TENZZA_DTYPE_F64)),
                     sec_us)) {
        return false;
    }

    // 4. Validate time per DuckDB Time::IsValidTime:
    //    (0 <= H <= 24 && 0 <= M < 60 && 0.0 <= S <= 60.0) && (raw_time_us <= 86400e6)
    //    is algebraically equivalent to (0<=H<24, 0<=M<60, 0<=S<=60) || (H==24, M==0, S_us==0).
    uint8_t c0 = 0u, c24 = 0u, c60 = 0u, c60e6 = 0u;
    uint8_t hm_nn = 0u, h_le24 = 0u, m_lt60 = 0u, hm1 = 0u, hm_ok = 0u, base_ok = 0u;
    uint8_t h60 = 0u, hm = 0u, hm_us = 0u, raw_time_us = 0u, t_le_day = 0u, vt = 0u, time_us = 0u;
    if (!b.EmitConstI64(0LL, c0) || !b.EmitConstI64(24LL, c24) || !b.EmitConstI64(60LL, c60) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, hm_or, c0),
                     hm_nn) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, hr, c24),
                     h_le24) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, minr, c60), m_lt60) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, hm_nn, h_le24), hm1) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, hm1, m_lt60), hm_ok) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, hm_ok, s_ok), base_ok) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, hr, c60), h60) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, h60, minr), hm) ||
        !b.EmitConstI64(60000000LL, c60e6) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, hm, c60e6), hm_us) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, hm_us, sec_us), raw_time_us) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN_OR_EQUAL, TENZZA_DTYPE_BOOL, raw_time_us,
                                   c86400e6),
                     t_le_day) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, base_ok, t_le_day), vt) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, vt, raw_time_us, c0),
                     time_us)) {
        return false;
    }

    // 5. Combine day_us + time_us and reject invalid time or +INT64_MAX (+infinity).
    //    Note: non-overflowing day_us >= -9223372022400000000 and time_us >= 0, so ts0 > -INT64_MAX.
    uint8_t c_i64max = 0u, null_ts = 0u;
    uint8_t ts0 = 0u, bad_in = 0u, chk_in = 0u, chk_p1 = 0u, ts_chk = 0u;
    if (!b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, day_us, time_us, 0u, ov_fl),
                     ts0) ||
        !b.EmitConstI64(std::numeric_limits<int64_t>::max(), c_i64max) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, vt, ts0, c_i64max),
                     bad_in) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, all_nn, bad_in, c0),
                     chk_in) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, chk_in, c1, 0u, ov_fl),
                     chk_p1) ||
        !b.EmitInstr(MakeExprInstr(TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I64, chk_p1, c1), ts_chk) ||
        !b.EmitNullConst(LogicalType::TIMESTAMP, null_ts)) {
        return false;
    }
    return b.EmitInstr(
        MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, all_nn, ts_chk, null_ts), out_reg);
}

} // namespace expr_lower_detail
} // namespace tenzza
} // namespace duckdb
