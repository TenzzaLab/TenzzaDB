// SPDX-License-Identifier: Apache-2.0
// Shared inline host/device helpers and instruction semantics for native GPU
// GPU expression evaluators (register-inline bytecode VM & L2 micro-tile engine).
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe) and host C++20/C++23.
#pragma once

#include "tenzza_expr_api.h"
#include "common/fusion_and_vm/expr_vm_isa.hpp"
#include "expr/expr_cast_spec.hpp"
#include "runtime/duckdb_semantics.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "storage/column_store_internal.hpp"
#include <memory>
#include <vector>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>

namespace tenzza::expr {

using namespace tenzza::common::vm;

// ---------------------------------------------------------------------------
// Checked Arithmetic, Decimal, Temporal, & Extended VM Ops
// ---------------------------------------------------------------------------

TENZZA_SEM_HD inline void EvalIntDivMod64(uint8_t opcode, uint8_t dt, uint64_t a, uint64_t b,
                                        uint64_t &out, bool &out_valid, bool &overflow) {
    const bool is_div = (opcode == TENZZA_EOP_INT_DIV || opcode == TENZZA_EOP_DIVIDE);
    if (IsSignedIntDType(dt)) {
        const int64_t sa = static_cast<int64_t>(a);
        const int64_t sb = static_cast<int64_t>(b);
        if (sb == 0LL) { out = 0ULL; out_valid = false; return; }
        if (sa == SignedMinFor(dt) && sb == -1LL) {
            if (is_div) { overflow = true; out = 0ULL; out_valid = false; return; }
            out = 0ULL; out_valid = true; return;
        }
        int64_t res = 0LL;
        bool is_null = false;
        const bool ok = is_div ? tenzza::runtime::semantics::IntDivI64DuckDB(sa, sb, res, is_null)
                               : tenzza::runtime::semantics::IntModI64DuckDB(sa, sb, res, is_null);
        if (!ok) { overflow = true; out = 0ULL; out_valid = false; return; }
        out = static_cast<uint64_t>(res);
        out_valid = !is_null;
        return;
    }
    if (IsUnsignedIntDType(dt)) {
        if (b == 0ULL) { out = 0ULL; out_valid = false; return; }
        out = is_div ? (a / b) : (a % b);
        out_valid = true;
        return;
    }
    if (dt == TENZZA_DTYPE_F64) {
        const double db = tenzza::runtime::semantics::BitsToDouble(b);
        if (db == 0.0) { out = 0ULL; out_valid = false; return; }
        out = tenzza::runtime::semantics::DoubleToBits(FmodF64(tenzza::runtime::semantics::BitsToDouble(a), db));
        out_valid = true;
        return;
    }
    if (dt == TENZZA_DTYPE_F32) {
        const float fb = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(b));
        if (fb == 0.0f) { out = 0ULL; out_valid = false; return; }
        out = tenzza::runtime::semantics::FloatToBits(FmodF32(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)), fb));
        out_valid = true;
        return;
    }
    out = 0ULL; out_valid = false;
}

TENZZA_SEM_HD inline void EvalArith64(uint8_t opcode, uint8_t dt, uint8_t src0_dt, uint8_t src1_dt,
                                    uint8_t aux_u8, int64_t imm_i64, uint64_t a, uint64_t b,
                                    uint64_t &out, bool &out_valid, bool &overflow) {
    out_valid = true;
    if (opcode == TENZZA_EOP_DIVIDE) {
        if (dt == TENZZA_DTYPE_F64) {
            out = tenzza::runtime::semantics::DoubleToBits(
                tenzza::runtime::semantics::FloatDivDuckDB(Scalar64ToDouble(src0_dt, a), Scalar64ToDouble(src1_dt, b)));
            return;
        }
        if (dt == TENZZA_DTYPE_F32) {
            const float fa = static_cast<float>(Scalar64ToDouble(src0_dt, a));
            const float fb = static_cast<float>(Scalar64ToDouble(src1_dt, b));
            out = tenzza::runtime::semantics::FloatToBits(tenzza::runtime::semantics::CanonicalizeNaNF32(fa / fb));
            return;
        }
        EvalIntDivMod64(opcode, dt, a, b, out, out_valid, overflow);
        return;
    }
    if (opcode == TENZZA_EOP_INT_DIV || opcode == TENZZA_EOP_MOD) {
        EvalIntDivMod64(opcode, dt, a, b, out, out_valid, overflow);
        return;
    }
    if (opcode == TENZZA_EOP_DECIMAL_DIV) {
        const int64_t sa = static_cast<int64_t>(a), sb = static_cast<int64_t>(b);
        if (sb == 0LL) { out = 0ULL; out_valid = false; return; }
        const bool neg = (sa < 0LL) != (sb < 0LL);
        const uint64_t ua = (sa < 0LL) ? (0ULL - static_cast<uint64_t>(sa)) : static_cast<uint64_t>(sa);
        const uint64_t ub = (sb < 0LL) ? (0ULL - static_cast<uint64_t>(sb)) : static_cast<uint64_t>(sb);
        tenzza::runtime::semantics::SignedI128 num{ua, 0LL};
        tenzza::runtime::semantics::SignedI128 den{ub, 0LL};
        if (imm_i64 > 0LL) {
            if (imm_i64 > 38LL) {
                if (ua != 0ULL) { overflow = true; out = 0ULL; out_valid = false; return; }
                out = 0ULL; return;
            }
            uint64_t p_lo = 0ULL, p_hi = 0ULL;
            tenzza::runtime::semantics::Pow10U128(static_cast<uint32_t>(imm_i64), p_lo, p_hi);
            tenzza::runtime::semantics::SignedI128 scaled{0ULL, 0LL};
            if (!tenzza::runtime::semantics::CheckedMulI128(num, tenzza::runtime::semantics::SignedI128{p_lo, static_cast<int64_t>(p_hi)}, scaled)) {
                overflow = true; out = 0ULL; out_valid = false; return;
            }
            num = scaled;
        } else if (imm_i64 < 0LL) {
            const int64_t drop = -imm_i64;
            if (drop > 38LL) { out = 0ULL; return; }
            uint64_t p_lo = 0ULL, p_hi = 0ULL;
            tenzza::runtime::semantics::Pow10U128(static_cast<uint32_t>(drop), p_lo, p_hi);
            tenzza::runtime::semantics::SignedI128 scaled{0ULL, 0LL};
            if (!tenzza::runtime::semantics::CheckedMulI128(den, tenzza::runtime::semantics::SignedI128{p_lo, static_cast<int64_t>(p_hi)}, scaled)) {
                out = 0ULL; return;
            }
            den = scaled;
        }
        uint64_t q_lo = 0ULL, q_hi = 0ULL, r_lo = 0ULL, r_hi = 0ULL;
        tenzza::runtime::semantics::DivModU128(num.lo, static_cast<uint64_t>(num.hi), den.lo,
                                   static_cast<uint64_t>(den.hi), q_lo, q_hi, r_lo, r_hi);
        if (q_hi != 0ULL || q_lo > static_cast<uint64_t>(INT64_MAX)) {
            overflow = true; out = 0ULL; out_valid = false; return;
        }
        const int64_t res = neg ? -static_cast<int64_t>(q_lo) : static_cast<int64_t>(q_lo);
        const uint32_t w = (aux_u8 != 0u && aux_u8 <= 18u) ? static_cast<uint32_t>(aux_u8)
                                                           : ((dt == TENZZA_DTYPE_I32) ? 9u : 18u);
        if (!Decimal64FitsWidth(res, w) ||
            (dt == TENZZA_DTYPE_I32 && (res < INT32_MIN || res > INT32_MAX))) {
            overflow = true; out = 0ULL; out_valid = false; return;
        }
        out = static_cast<uint64_t>(res);
        return;
    }
    if (opcode == TENZZA_EOP_DECIMAL_ADD || opcode == TENZZA_EOP_DECIMAL_SUBTRACT ||
        opcode == TENZZA_EOP_DECIMAL_MULTIPLY) {
        int64_t res = 0LL;
        const int64_t sa = static_cast<int64_t>(a), sb = static_cast<int64_t>(b);
        const bool ok = (opcode == TENZZA_EOP_DECIMAL_ADD)
                            ? tenzza::runtime::semantics::CheckedAddI64(sa, sb, res)
                            : ((opcode == TENZZA_EOP_DECIMAL_SUBTRACT)
                                   ? tenzza::runtime::semantics::CheckedSubI64(sa, sb, res)
                                   : tenzza::runtime::semantics::CheckedMulI64(sa, sb, res));
        const uint32_t w = ResolveDecimalWidth(aux_u8, imm_i64, (dt == TENZZA_DTYPE_I32) ? 9u : 18u);
        if (!ok || !Decimal64FitsWidth(res, w) ||
            (dt == TENZZA_DTYPE_I32 && (res < INT32_MIN || res > INT32_MAX))) {
            overflow = true; out = 0ULL; out_valid = false; return;
        }
        out = static_cast<uint64_t>(res);
        return;
    }
    if (dt == TENZZA_DTYPE_F64) {
        const double da = tenzza::runtime::semantics::BitsToDouble(a), db = tenzza::runtime::semantics::BitsToDouble(b);
        out = tenzza::runtime::semantics::DoubleToBits(opcode == TENZZA_EOP_ADD ? da + db
                                                                  : (opcode == TENZZA_EOP_SUBTRACT ? da - db : da * db));
        return;
    }
    if (dt == TENZZA_DTYPE_F32) {
        const float fa = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a));
        const float fb = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(b));
        out = tenzza::runtime::semantics::FloatToBits(opcode == TENZZA_EOP_ADD ? fa + fb
                                                                 : (opcode == TENZZA_EOP_SUBTRACT ? fa - fb : fa * fb));
        return;
    }
    if (dt == TENZZA_DTYPE_I32) {
        int32_t ir = 0;
        const int32_t ia = static_cast<int32_t>(static_cast<int64_t>(a));
        const int32_t ib = static_cast<int32_t>(static_cast<int64_t>(b));
        if (aux_u8 == 1u && (opcode == TENZZA_EOP_ADD || opcode == TENZZA_EOP_SUBTRACT)) {
            if (ia == INT32_MAX || ia == -INT32_MAX) {
                out = static_cast<uint64_t>(static_cast<int64_t>(ia));
                return;
            }
            const bool ok = (opcode == TENZZA_EOP_ADD)
                                ? tenzza::runtime::semantics::CheckedAddI32(ia, ib, ir)
                                : tenzza::runtime::semantics::CheckedSubI32(ia, ib, ir);
            if (!ok || ir == INT32_MAX || ir == -INT32_MAX || ir == INT32_MIN) {
                overflow = true; out = 0ULL; out_valid = false; return;
            }
            out = static_cast<uint64_t>(static_cast<int64_t>(ir));
            return;
        }
        const bool ok = (opcode == TENZZA_EOP_ADD)
                            ? tenzza::runtime::semantics::CheckedAddI32(ia, ib, ir)
                            : ((opcode == TENZZA_EOP_SUBTRACT) ? tenzza::runtime::semantics::CheckedSubI32(ia, ib, ir)
                                                             : tenzza::runtime::semantics::CheckedMulI32(ia, ib, ir));
        if (!ok) { overflow = true; out = 0ULL; out_valid = false; return; }
        out = static_cast<uint64_t>(static_cast<int64_t>(ir));
        return;
    }
    if (IsSignedIntDType(dt)) {
        int64_t sr = 0LL;
        const int64_t sa = static_cast<int64_t>(a), sb = static_cast<int64_t>(b);
        if (aux_u8 == 2u && dt == TENZZA_DTYPE_I64 &&
            (opcode == TENZZA_EOP_ADD || opcode == TENZZA_EOP_SUBTRACT)) {
            out = (opcode == TENZZA_EOP_ADD) ? (a + b) : (a - b);
            return;
        }
        if (aux_u8 == 1u && dt == TENZZA_DTYPE_I64 &&
            (opcode == TENZZA_EOP_ADD || opcode == TENZZA_EOP_SUBTRACT)) {
            if (sa == INT64_MAX || sa == -INT64_MAX) {
                out = static_cast<uint64_t>(sa);
                return;
            }
            const bool ok = (opcode == TENZZA_EOP_ADD)
                                ? tenzza::runtime::semantics::CheckedAddI64(sa, sb, sr)
                                : tenzza::runtime::semantics::CheckedSubI64(sa, sb, sr);
            if (!ok || sr == INT64_MAX || sr == -INT64_MAX || sr == INT64_MIN) {
                overflow = true; out = 0ULL; out_valid = false; return;
            }
            out = static_cast<uint64_t>(sr);
            return;
        }
        const bool ok = (opcode == TENZZA_EOP_ADD)
                            ? tenzza::runtime::semantics::CheckedAddI64(sa, sb, sr)
                            : ((opcode == TENZZA_EOP_SUBTRACT) ? tenzza::runtime::semantics::CheckedSubI64(sa, sb, sr)
                                                             : tenzza::runtime::semantics::CheckedMulI64(sa, sb, sr));
        if (!ok || sr < SignedMinFor(dt) || sr > SignedMaxFor(dt)) {
            overflow = true; out = 0ULL; out_valid = false; return;
        }
        out = static_cast<uint64_t>(sr);
        return;
    }
    if (IsUnsignedIntDType(dt)) {
        const uint64_t max_u = UnsignedMaxFor(dt);
        bool ok = true;
        uint64_t ur = 0ULL;
        if (opcode == TENZZA_EOP_ADD) { ok = (b <= max_u - a); ur = a + b; }
        else if (opcode == TENZZA_EOP_SUBTRACT) { ok = (a >= b); ur = a - b; }
        else { ok = (a == 0ULL || b <= max_u / a); ur = a * b; }
        if (!ok) { overflow = true; out = 0ULL; out_valid = false; return; }
        out = ur;
        return;
    }
    out = 0ULL; out_valid = false;
}

TENZZA_SEM_HD inline bool IsTemporalOpcode(uint8_t op) {
    return op == TENZZA_EOP_EXTRACT_YEAR || op == TENZZA_EOP_DATE_TRUNC_MINUTE ||
           op == TENZZA_EOP_EXTRACT_MINUTE ||
           (op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE);
}

TENZZA_SEM_HD inline void EvalTemporal64(uint8_t opcode, uint8_t src_dt, uint8_t dst_dt,
                                       uint64_t src_val, uint64_t &dst_val,
                                       bool *out_valid = nullptr) {
    constexpr int64_t kMicrosPerDay = 86400000000LL;
    constexpr int64_t kMicrosPerHour = 3600000000LL;
    constexpr int64_t kMicrosPerMin = 60000000LL;
    constexpr int64_t kMicrosPerSec = 1000000LL;
    if (out_valid) *out_valid = true;

    const bool src_is_date = (src_dt == TENZZA_DTYPE_I32);
    const int64_t raw_i64 = static_cast<int64_t>(src_val);
    const int32_t raw_i32 = static_cast<int32_t>(raw_i64);

    int inf_kind = 0;
    if (src_is_date) {
        if (raw_i32 == INT32_MAX) inf_kind = 1;
        else if (raw_i32 == -INT32_MAX) inf_kind = -1;
        else if (raw_i32 == INT32_MIN) inf_kind = -2;
    } else {
        if (raw_i64 == INT64_MAX) inf_kind = 1;
        else if (raw_i64 == -INT64_MAX) inf_kind = -1;
        else if (raw_i64 == INT64_MIN) inf_kind = -2;
    }

    auto store_int = [&](int64_t v) {
        dst_val = (dst_dt == TENZZA_DTYPE_I32)
                      ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                      : static_cast<uint64_t>(v);
    };
    auto store_inf = [&]() {
        if (dst_dt == TENZZA_DTYPE_I32) {
            const int32_t iv = (inf_kind == 1) ? INT32_MAX : ((inf_kind == -1) ? -INT32_MAX : INT32_MIN);
            dst_val = static_cast<uint64_t>(static_cast<int64_t>(iv));
        } else {
            const int64_t iv = (inf_kind == 1) ? INT64_MAX : ((inf_kind == -1) ? -INT64_MAX : INT64_MIN);
            dst_val = static_cast<uint64_t>(iv);
        }
    };

    if (opcode == TENZZA_EOP_DATE_TRUNC_SECOND) {
        if (inf_kind != 0) { store_inf(); return; }
        store_int(src_is_date ? (static_cast<int64_t>(raw_i32) * kMicrosPerDay)
                              : tenzza::runtime::semantics::DateTruncSecondMicros(raw_i64));
        return;
    }
    if (opcode == TENZZA_EOP_DATE_TRUNC_MINUTE) {
        if (inf_kind != 0) { store_inf(); return; }
        store_int(src_is_date ? (static_cast<int64_t>(raw_i32) * kMicrosPerDay)
                              : tenzza::runtime::semantics::DateTruncMinuteMicros(raw_i64));
        return;
    }
    if (opcode == TENZZA_EOP_DATE_TRUNC_HOUR) {
        if (inf_kind != 0) { store_inf(); return; }
        store_int(src_is_date ? (static_cast<int64_t>(raw_i32) * kMicrosPerDay)
                              : tenzza::runtime::semantics::DateTruncHourMicros(raw_i64));
        return;
    }
    if (opcode == TENZZA_EOP_DATE_TRUNC_DAY || opcode == TENZZA_EOP_TIMESTAMP_TO_DATE) {
        if (src_is_date) {
            if (inf_kind != 0) { store_inf(); return; }
            store_int(static_cast<int64_t>(raw_i32));
            return;
        }
        store_int(static_cast<int64_t>(tenzza::runtime::semantics::DateTruncDayDays(raw_i64)));
        return;
    }
    if (opcode == TENZZA_EOP_DATE_TRUNC_WEEK || opcode == TENZZA_EOP_DATE_TRUNC_MONTH ||
        opcode == TENZZA_EOP_DATE_TRUNC_QUARTER || opcode == TENZZA_EOP_DATE_TRUNC_YEAR) {
        if (inf_kind != 0) { store_inf(); return; }
        const int64_t days = src_is_date ? static_cast<int64_t>(raw_i32)
                                         : FloorDivI64(raw_i64, kMicrosPerDay);
        int64_t tdays = days;
        if (opcode == TENZZA_EOP_DATE_TRUNC_WEEK) {
            tdays = days - FloorModI64(days + 3LL, 7LL);
        } else {
            const CivilDate c = CivilFromDays(days);
            if (opcode == TENZZA_EOP_DATE_TRUNC_MONTH) {
                tdays = DaysFromCivil(c.year, c.month, 1);
            } else if (opcode == TENZZA_EOP_DATE_TRUNC_QUARTER) {
                tdays = DaysFromCivil(c.year, ((c.month - 1) / 3) * 3 + 1, 1);
            } else {
                tdays = DaysFromCivil(c.year, 1, 1);
            }
        }
        store_int(dst_dt == TENZZA_DTYPE_I32 ? tdays : (tdays * kMicrosPerDay));
        return;
    }

    // DuckDB 1.3.0: EXTRACT/DATE_PART of +/-infinity returns SQL NULL.
    if (inf_kind != 0) {
        if (out_valid) *out_valid = false;
        dst_val = 0ULL;
        return;
    }

    if (opcode == TENZZA_EOP_EXTRACT_EPOCH) {
        const double epoch = src_is_date ? (static_cast<double>(raw_i32) * 86400.0)
                                         : (static_cast<double>(raw_i64) / 1000000.0);
        if (dst_dt == TENZZA_DTYPE_F32) {
            dst_val = static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(static_cast<float>(epoch)));
        } else {
            dst_val = tenzza::runtime::semantics::DoubleToBits(epoch);
        }
        return;
    }
    if (opcode == TENZZA_EOP_EXTRACT_SECOND) {
        store_int(src_is_date ? 0LL : (FloorModI64(raw_i64, kMicrosPerMin) / kMicrosPerSec));
        return;
    }
    if (opcode == TENZZA_EOP_EXTRACT_MINUTE) {
        store_int(src_is_date ? 0LL : tenzza::runtime::semantics::ExtractMinuteFromTimestampMicros(raw_i64));
        return;
    }
    if (opcode == TENZZA_EOP_EXTRACT_HOUR) {
        store_int(src_is_date ? 0LL : (FloorModI64(raw_i64, kMicrosPerDay) / kMicrosPerHour));
        return;
    }

    const int64_t days = src_is_date ? static_cast<int64_t>(raw_i32)
                                     : FloorDivI64(raw_i64, kMicrosPerDay);
    if (opcode == TENZZA_EOP_EXTRACT_DOW) {
        store_int(FloorModI64(days + 4LL, 7LL));
        return;
    }
    if (opcode == TENZZA_EOP_EXTRACT_WEEK) {
        const int64_t mon0 = FloorModI64(days + 3LL, 7LL);
        const int64_t thu_days = days - mon0 + 3LL;
        const int64_t iso_year = CivilFromDays(thu_days).year;
        const int64_t jan1_days = DaysFromCivil(iso_year, 1, 1);
        store_int((thu_days - jan1_days) / 7LL + 1LL);
        return;
    }
    const CivilDate c = CivilFromDays(days);
    if (opcode == TENZZA_EOP_EXTRACT_YEAR) {
        store_int(c.year);
    } else if (opcode == TENZZA_EOP_EXTRACT_MONTH) {
        store_int(static_cast<int64_t>(c.month));
    } else if (opcode == TENZZA_EOP_EXTRACT_DAY) {
        store_int(static_cast<int64_t>(c.day));
    } else if (opcode == TENZZA_EOP_EXTRACT_QUARTER) {
        store_int(static_cast<int64_t>((c.month - 1) / 3 + 1));
    } else if (opcode == TENZZA_EOP_EXTRACT_DOY) {
        store_int(days - DaysFromCivil(c.year, 1, 1) + 1LL);
    } else {
        store_int(0LL);
    }
}

// ---------------------------------------------------------------------------
// Shared Math, TRY_CAST, Temporal, & Decimal Ops (56..85)
// ---------------------------------------------------------------------------

TENZZA_SEM_HD inline void EvalMathOp64Common(uint8_t op, uint8_t dst_dt, uint8_t src0_dt,
                                           uint8_t src1_dt, uint64_t a, uint64_t b, int64_t imm_i64,
                                           bool has_reg_b, uint64_t &out, bool &overflow) {
    auto do_floor = [](double x) -> double {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return floor(x);
#else
        return std::floor(x);
#endif
    };
    auto do_floorf = [](float x) -> float {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return floorf(x);
#else
        return std::floor(x);
#endif
    };
    auto do_ceil = [](double x) -> double {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return ceil(x);
#else
        return std::ceil(x);
#endif
    };
    auto do_ceilf = [](float x) -> float {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return ceilf(x);
#else
        return std::ceil(x);
#endif
    };
    auto do_trunc = [](double x) -> double {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return trunc(x);
#else
        return std::trunc(x);
#endif
    };
    auto do_truncf = [](float x) -> float {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return truncf(x);
#else
        return std::trunc(x);
#endif
    };
    auto do_pow = [](double x, double y) -> double {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return pow(x, y);
#else
        return std::pow(x, y);
#endif
    };
    auto do_powf = [](float x, float y) -> float {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return powf(x, y);
#else
        return std::pow(x, y);
#endif
    };
    auto do_sqrt = [](double x) -> double {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return sqrt(x);
#else
        return std::sqrt(x);
#endif
    };
    auto do_sqrtf = [](float x) -> float {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return sqrtf(x);
#else
        return std::sqrt(x);
#endif
    };
    auto do_log = [](double x) -> double {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return log(x);
#else
        return std::log(x);
#endif
    };
    auto do_logf = [](float x) -> float {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return logf(x);
#else
        return std::log(x);
#endif
    };
    auto do_log10 = [](double x) -> double {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return log10(x);
#else
        return std::log10(x);
#endif
    };
    auto do_log10f = [](float x) -> float {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return log10f(x);
#else
        return std::log10(x);
#endif
    };
    auto do_exp = [](double x) -> double {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return exp(x);
#else
        return std::exp(x);
#endif
    };
    auto do_expf = [](float x) -> float {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return expf(x);
#else
        return std::exp(x);
#endif
    };

    switch (op) {
    case TENZZA_EOP_FLOOR:
        if (dst_dt == TENZZA_DTYPE_F64) {
            out = tenzza::runtime::semantics::DoubleToBits(do_floor(tenzza::runtime::semantics::BitsToDouble(a)));
        } else if (dst_dt == TENZZA_DTYPE_F32) {
            out = tenzza::runtime::semantics::FloatToBits(
                do_floorf(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a))));
        } else {
            out = a;
        }
        return;
    case TENZZA_EOP_CEIL:
        if (dst_dt == TENZZA_DTYPE_F64) {
            out = tenzza::runtime::semantics::DoubleToBits(do_ceil(tenzza::runtime::semantics::BitsToDouble(a)));
        } else if (dst_dt == TENZZA_DTYPE_F32) {
            out = tenzza::runtime::semantics::FloatToBits(
                do_ceilf(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a))));
        } else {
            out = a;
        }
        return;
    case TENZZA_EOP_TRUNC:
        if (dst_dt == TENZZA_DTYPE_F64) {
            out = tenzza::runtime::semantics::DoubleToBits(do_trunc(tenzza::runtime::semantics::BitsToDouble(a)));
        } else if (dst_dt == TENZZA_DTYPE_F32) {
            out = tenzza::runtime::semantics::FloatToBits(
                do_truncf(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a))));
        } else {
            out = a;
        }
        return;
    case TENZZA_EOP_ROUND: {
        int64_t digits = imm_i64;
        if (has_reg_b) {
            if (IsUnsignedIntDType(src1_dt)) {
                digits = (b > 400ULL) ? 400LL : static_cast<int64_t>(b);
            } else {
                digits = static_cast<int64_t>(b);
            }
        }
        if (dst_dt == TENZZA_DTYPE_F64 || dst_dt == TENZZA_DTYPE_F32) {
            const double x =
                (dst_dt == TENZZA_DTYPE_F32)
                    ? static_cast<double>(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)))
                    : tenzza::runtime::semantics::BitsToDouble(a);
            double r = x;
            if (digits == 0LL) {
                const double rv = RoundHalfAwayF64(x);
                r = IsFiniteF64(rv) ? rv : x;
            } else if (digits < 0LL) {
                const double mod = do_pow(10.0, -static_cast<double>(digits));
                const double rv = RoundHalfAwayF64(x / mod) * mod;
                r = IsFiniteF64(rv) ? rv : 0.0;
            } else {
                const double mod = do_pow(10.0, static_cast<double>(digits));
                const double rv = RoundHalfAwayF64(x * mod) / mod;
                r = IsFiniteF64(rv) ? rv : x;
            }
            out = (dst_dt == TENZZA_DTYPE_F32)
                      ? static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(static_cast<float>(r)))
                      : tenzza::runtime::semantics::DoubleToBits(r);
            return;
        }
        if (IsSignedIntDType(dst_dt)) {
            if (digits >= 0LL) {
                out = a;
            } else if (digits <= -19LL) {
                out = 0ULL;
            } else {
                const uint32_t exp_u = static_cast<uint32_t>(-digits);
                int64_t p10 = 1LL;
                for (uint32_t k = 0u; k < exp_u; ++k) p10 *= 10LL;
                const int64_t sa = static_cast<int64_t>(a);
                const int64_t half = p10 / 2LL;
                const int64_t adj = (sa < 0LL) ? -half : half;
                const int64_t sum =
                    static_cast<int64_t>(static_cast<uint64_t>(sa) + static_cast<uint64_t>(adj));
                const int64_t q = sum / p10;
                const uint64_t prod = static_cast<uint64_t>(q) * static_cast<uint64_t>(p10);
                out = MaskAndExtendInt64(dst_dt, prod);
            }
            return;
        }
        out = a;
        return;
    }
    case TENZZA_EOP_SIGN: {
        int8_t s = 0;
        if (src0_dt == TENZZA_DTYPE_F64) {
            const double x = tenzza::runtime::semantics::BitsToDouble(a);
            s = (x == 0.0 || tenzza::runtime::semantics::IsNaNF64(x)) ? 0 : (x > 0.0 ? 1 : -1);
        } else if (src0_dt == TENZZA_DTYPE_F32) {
            const float x = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a));
            s = (x == 0.0f || tenzza::runtime::semantics::IsNaNF32(x)) ? 0 : (x > 0.0f ? 1 : -1);
        } else if (IsSignedIntDType(src0_dt)) {
            const int64_t sa = static_cast<int64_t>(a);
            s = (sa == 0LL) ? 0 : (sa > 0LL ? 1 : -1);
        } else {
            s = (a == 0ULL) ? 0 : 1;
        }
        out = static_cast<uint64_t>(static_cast<int64_t>(s));
        return;
    }
    case TENZZA_EOP_SQRT:
        if (dst_dt == TENZZA_DTYPE_F64) {
            const double x = tenzza::runtime::semantics::BitsToDouble(a);
            if (x < 0.0) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tenzza::runtime::semantics::DoubleToBits(do_sqrt(x));
        } else {
            const float x = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a));
            if (x < 0.0f) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tenzza::runtime::semantics::FloatToBits(do_sqrtf(x));
        }
        return;
    case TENZZA_EOP_POW:
        if (dst_dt == TENZZA_DTYPE_F64) {
            out = tenzza::runtime::semantics::DoubleToBits(
                do_pow(tenzza::runtime::semantics::BitsToDouble(a), tenzza::runtime::semantics::BitsToDouble(b)));
        } else {
            out = tenzza::runtime::semantics::FloatToBits(
                do_powf(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)),
                        tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(b))));
        }
        return;
    case TENZZA_EOP_LN:
        if (dst_dt == TENZZA_DTYPE_F64) {
            const double x = tenzza::runtime::semantics::BitsToDouble(a);
            if (x <= 0.0) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tenzza::runtime::semantics::DoubleToBits(do_log(x));
        } else {
            const float x = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a));
            if (x <= 0.0f) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tenzza::runtime::semantics::FloatToBits(do_logf(x));
        }
        return;
    case TENZZA_EOP_LOG10:
        if (dst_dt == TENZZA_DTYPE_F64) {
            const double x = tenzza::runtime::semantics::BitsToDouble(a);
            if (x <= 0.0) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tenzza::runtime::semantics::DoubleToBits(do_log10(x));
        } else {
            const float x = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a));
            if (x <= 0.0f) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tenzza::runtime::semantics::FloatToBits(do_log10f(x));
        }
        return;
    case TENZZA_EOP_EXP:
        if (dst_dt == TENZZA_DTYPE_F64) {
            out = tenzza::runtime::semantics::DoubleToBits(do_exp(tenzza::runtime::semantics::BitsToDouble(a)));
        } else {
            out = tenzza::runtime::semantics::FloatToBits(
                do_expf(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a))));
        }
        return;
    default:
        out = 0ULL;
        return;
    }
}

TENZZA_SEM_HD inline void EvalTryCast64(uint8_t src_dt, uint8_t dst_dt, uint8_t mode_aux,
                                      uint64_t src_val, uint64_t &dst_val, bool &valid_out) {
    if (mode_aux == 0u) {
        bool overflow = false;
        EvalCast64(src_dt, dst_dt, src_val, dst_val, overflow);
        valid_out = !overflow;
    } else {
        valid_out = tenzza::runtime::semantics::TryCastNumeric64(src_dt, dst_dt, src_val, dst_val, mode_aux);
    }
    if (!valid_out) dst_val = 0ULL;
}

TENZZA_SEM_HD inline bool IntRegToCheckedI64(uint8_t dt, uint64_t raw, int64_t &out) {
    if (IsUnsignedIntDType(dt)) {
        if (raw > static_cast<uint64_t>(INT64_MAX)) return false;
        out = static_cast<int64_t>(raw);
        return true;
    }
    out = static_cast<int64_t>(raw);
    return true;
}

TENZZA_SEM_HD inline void EvalEpochMs64(uint8_t src0_dt, uint64_t a, uint64_t &out, bool &overflow) {
    int64_t ms = 0LL;
    int64_t us = 0LL;
    if (!IntRegToCheckedI64(src0_dt, a, ms) || !tenzza::runtime::semantics::EpochMsChecked(ms, us)) {
        overflow = true;
        out = 0ULL;
        return;
    }
    out = static_cast<uint64_t>(us);
}

TENZZA_SEM_HD inline void EvalMakeDate64(uint8_t s0_dt, uint8_t s1_dt, uint8_t s2_dt, uint8_t dst_dt,
                                       uint64_t y_raw, uint64_t m_raw, uint64_t d_raw,
                                       uint64_t &out, bool &overflow) {
    int64_t y = 0LL;
    int64_t m = 0LL;
    int64_t d = 0LL;
    int32_t days = 0;
    if (!IntRegToCheckedI64(s0_dt, y_raw, y) || !IntRegToCheckedI64(s1_dt, m_raw, m) ||
        !IntRegToCheckedI64(s2_dt, d_raw, d) || !tenzza::runtime::semantics::MakeDateChecked(y, m, d, days)) {
        overflow = true;
        out = 0ULL;
        return;
    }
    (void)dst_dt;
    out = static_cast<uint64_t>(static_cast<int64_t>(days));
}

TENZZA_SEM_HD inline void EvalAddMonths64(uint8_t src0_dt, uint8_t src1_dt, uint8_t dst_dt,
                                        uint64_t t_raw, uint64_t m_raw, int64_t imm_months,
                                        bool has_reg_m, uint64_t &out, bool &overflow) {
    int64_t months = imm_months;
    if (has_reg_m) {
        if (!IntRegToCheckedI64(src1_dt, m_raw, months)) {
            overflow = true;
            out = 0ULL;
            return;
        }
    }
    if (src0_dt == TENZZA_DTYPE_I32) {
        const int32_t d = static_cast<int32_t>(static_cast<int64_t>(t_raw));
        if (dst_dt == TENZZA_DTYPE_I32) {
            int32_t nd = 0;
            if (!tenzza::runtime::semantics::AddMonthsClampDate(d, months, nd)) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = static_cast<uint64_t>(static_cast<int64_t>(nd));
            return;
        }
        int64_t nus = 0LL;
        if (!tenzza::runtime::semantics::AddMonthsClampDateToTimestamp(d, months, nus)) {
            overflow = true;
            out = 0ULL;
            return;
        }
        out = static_cast<uint64_t>(nus);
        return;
    }
    const int64_t ts = static_cast<int64_t>(t_raw);
    int64_t nus = 0LL;
    if (!tenzza::runtime::semantics::AddMonthsClampTimestamp(ts, months, nus)) {
        overflow = true;
        out = 0ULL;
        return;
    }
    if (dst_dt == TENZZA_DTYPE_I32) {
        out = static_cast<uint64_t>(static_cast<int64_t>(tenzza::runtime::semantics::DateTruncDayDays(nus)));
        return;
    }
    out = static_cast<uint64_t>(nus);
}

TENZZA_SEM_HD inline uint32_t ResolveDecimalRoundOutScale(uint32_t in_scale, int64_t digits,
                                                        uint64_t imm_u64) {
    const uint32_t hi = static_cast<uint32_t>(imm_u64 >> 32u);
    if (hi > 0u) return hi - 1u;
    if (digits <= 0LL) return 0u;
    return (digits >= static_cast<int64_t>(in_scale)) ? in_scale : static_cast<uint32_t>(digits);
}

TENZZA_SEM_HD inline void EvalDecimalRoundTrunc64(uint8_t op, uint8_t dst_dt, uint8_t src1_dt,
                                                uint8_t aux_u8, int64_t imm_i64, uint64_t imm_u64,
                                                uint64_t a, uint64_t b, bool has_reg_b,
                                                uint64_t &out, bool &overflow) {
    int64_t digits = imm_i64;
    if (has_reg_b) {
        if (IsUnsignedIntDType(src1_dt)) {
            digits = (b > 64ULL) ? 64LL : static_cast<int64_t>(b);
        } else {
            digits = static_cast<int64_t>(b);
        }
    }
    const uint32_t def_w = (dst_dt == TENZZA_DTYPE_I16) ? 4u : ((dst_dt == TENZZA_DTYPE_I32) ? 9u : 18u);
    const uint32_t width = (aux_u8 != 0u) ? static_cast<uint32_t>(aux_u8) : def_w;
    const uint32_t in_scale = static_cast<uint32_t>(imm_u64 & 0xFFFFFFFFULL);
    const uint32_t out_scale = ResolveDecimalRoundOutScale(in_scale, digits, imm_u64);
    int64_t res = 0LL;
    const bool ok = (op == TENZZA_EOP_DECIMAL_ROUND)
                        ? tenzza::runtime::semantics::DecimalRoundI64(static_cast<int64_t>(a), width, in_scale,
                                                          digits, out_scale, res)
                        : tenzza::runtime::semantics::DecimalTruncI64(static_cast<int64_t>(a), width, in_scale,
                                                          digits, out_scale, res);
    if (!ok || res < SignedMinFor(dst_dt) || res > SignedMaxFor(dst_dt)) {
        overflow = true;
        out = 0ULL;
        return;
    }
    out = static_cast<uint64_t>(res);
}

TENZZA_SEM_HD inline void EvalDecimalRoundTruncI128(uint8_t op, uint8_t src1_dt, uint8_t aux_u8,
                                                  int64_t imm_i64, uint64_t imm_u64,
                                                  tenzza::runtime::semantics::SignedI128 a, uint64_t b,
                                                  bool has_reg_b, tenzza::runtime::semantics::SignedI128 &out,
                                                  bool &overflow) {
    int64_t digits = imm_i64;
    if (has_reg_b) {
        if (IsUnsignedIntDType(src1_dt)) {
            digits = (b > 64ULL) ? 64LL : static_cast<int64_t>(b);
        } else {
            digits = static_cast<int64_t>(b);
        }
    }
    const uint32_t width = (aux_u8 != 0u) ? static_cast<uint32_t>(aux_u8) : 38u;
    const uint32_t in_scale = static_cast<uint32_t>(imm_u64 & 0xFFFFFFFFULL);
    const uint32_t out_scale = ResolveDecimalRoundOutScale(in_scale, digits, imm_u64);
    const bool ok =
        (op == TENZZA_EOP_DECIMAL_ROUND)
            ? tenzza::runtime::semantics::DecimalRoundI128(a, width, in_scale, digits, out_scale, out)
            : tenzza::runtime::semantics::DecimalTruncI128(a, width, in_scale, digits, out_scale, out);
    if (!ok) {
        overflow = true;
        out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
    }
}

// ---------------------------------------------------------------------------
// Host Program Validation & Static Type Analysis (shared E3 & E4)
// ---------------------------------------------------------------------------

inline int32_t ValidateAndAnalyzeProgram(const TenzzaExprProgramDesc *prog,
                                         const TenzzaColumnView *inputs, uint32_t num_inputs,
                                         const uint8_t *d_string_preds_or_null,
                                         uint32_t num_string_preds,
                                         const TenzzaColumnView *dst_out, uint32_t max_regs,
                                         bool allow_int128, ExprProgramMeta &meta,
                                         uint64_t &out_row_count) {
    std::memset(&meta, 0, sizeof(meta));
    out_row_count = 0ULL;
    if (!prog || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (prog->collation_is_non_binary != 0u) return TENZZA_EXPR_ERR_NON_BINARY_COLLATION;
    if (prog->num_instructions == 0u) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (prog->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS || prog->max_live_regs > max_regs ||
        prog->output_reg >= max_regs || prog->num_string_lits > TENZZA_EXPR_MAX_CONST_STRINGS ||
        prog->string_pool_bytes > TENZZA_EXPR_CONST_STRING_POOL_BYTES) {
        return TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE;
    }
    if (!IsValidDType(prog->output_dtype) ||
        dst_out->dtype != static_cast<int32_t>(prog->output_dtype)) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if ((num_inputs > 0u && !inputs) || prog->num_inputs > num_inputs ||
        (num_string_preds > 0u && !d_string_preds_or_null)) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (!allow_int128 &&
        ((prog->flags & kProgFlagUsesInt128) != 0u || prog->output_dtype == TENZZA_DTYPE_I128)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    for (uint8_t i = 0u; i < prog->num_string_lits; ++i) {
        if (static_cast<uint32_t>(prog->string_lits[i].offset) + prog->string_lits[i].length >
            prog->string_pool_bytes) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
    }

    if (num_inputs > 0u) {
        out_row_count = inputs[0].row_count;
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            const bool is_fixed_ref = (inputs[i].storage_kind == TENZZA_STORAGE_FIXED_COMP_REF);
            if (inputs[i].storage_kind != TENZZA_STORAGE_FLAT && !is_fixed_ref) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            if (inputs[i].row_count != out_row_count ||
                !IsValidDType(static_cast<uint8_t>(inputs[i].dtype))) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if (is_fixed_ref &&
                (inputs[i].dtype == TENZZA_DTYPE_VARCHAR || inputs[i].dtype == TENZZA_DTYPE_I128)) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            if (!allow_int128 && inputs[i].dtype == TENZZA_DTYPE_I128) return TENZZA_EXPR_ERR_UNSUPPORTED;
            if (out_row_count > 0ULL && !is_fixed_ref) {
                if (inputs[i].dtype == TENZZA_DTYPE_VARCHAR) {
                    if (!inputs[i].d_offs || (inputs[i].byte_count > 0ULL && !inputs[i].d_data)) {
                        return TENZZA_EXPR_ERR_INVALID_ARG;
                    }
                } else if (!inputs[i].d_data) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
            }
        }
        if (dst_out->row_count != 0ULL && dst_out->row_count != out_row_count) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
    } else {
        out_row_count = dst_out->row_count;
    }

    uint8_t reg_dtype[kExprE4MaxRegs]{};
    uint8_t reg_def[kExprE4MaxRegs]{};
    auto has_reg = [&](uint8_t r) { return r < max_regs && reg_def[r] != 0u; };

    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog->instructions[pc];
        if (ins.dst_reg >= max_regs) return TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE;
        if (!IsValidDType(ins.result_type)) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (ins.dst_reg >= meta.max_reg_used) meta.max_reg_used = static_cast<uint8_t>(ins.dst_reg + 1u);
        if (ins.result_type == TENZZA_DTYPE_I128) meta.uses_int128 = 1u;
        if (ins.result_type == TENZZA_DTYPE_VARCHAR) meta.uses_varchar = 1u;

        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN: {
            const uint32_t eff = (prog->num_inputs > 0u) ? prog->num_inputs : num_inputs;
            if (ins.src0_reg >= eff || ins.src0_reg >= num_inputs ||
                inputs[ins.src0_reg].dtype != static_cast<int32_t>(ins.result_type)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            break;
        }
        case TENZZA_EOP_CONSTANT:
            if (ins.result_type == TENZZA_DTYPE_VARCHAR && (ins.flags & kInstrFlagConstNull) == 0u &&
                ins.src0_reg >= prog->num_string_lits) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            break;
        case TENZZA_EOP_REFERENCE:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type) return TENZZA_EXPR_ERR_INVALID_ARG;
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type || reg_dtype[ins.src1_reg] != ins.result_type ||
                (!IsNumeric64DType(ins.result_type) && ins.result_type != TENZZA_DTYPE_I128)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TENZZA_EOP_DIVIDE:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg)) return TENZZA_EXPR_ERR_INVALID_ARG;
            if (!IsNumeric64DType(reg_dtype[ins.src0_reg]) || !IsNumeric64DType(reg_dtype[ins.src1_reg]) ||
                !IsNumeric64DType(ins.result_type)) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type || reg_dtype[ins.src1_reg] != ins.result_type) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if (!IsIntegerDType(ins.result_type) && !(ins.opcode == TENZZA_EOP_MOD && IsFloatDType(ins.result_type))) {
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY:
        case TENZZA_EOP_DECIMAL_DIV:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type || reg_dtype[ins.src1_reg] != ins.result_type) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if ((ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) ||
                (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u) ||
                (ins.result_type == TENZZA_DTYPE_I128 && ins.aux_u8 <= 38u)) {
                if (ins.result_type == TENZZA_DTYPE_I128) meta.uses_int128 = 1u;
            } else {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TENZZA_EOP_DECIMAL128_ADD:
        case TENZZA_EOP_DECIMAL128_SUB:
        case TENZZA_EOP_DECIMAL128_MUL:
        case TENZZA_EOP_DECIMAL128_DIV: {
            meta.uses_int128 = 1u;
            if (!allow_int128) return TENZZA_EXPR_ERR_UNSUPPORTED;
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) || ins.aux_u8 > 38u) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            const uint8_t d0 = reg_dtype[ins.src0_reg], d1 = reg_dtype[ins.src1_reg];
            if (ins.opcode == TENZZA_EOP_DECIMAL128_DIV && ins.result_type == TENZZA_DTYPE_F64) {
                if (d0 != TENZZA_DTYPE_I128 || d1 != TENZZA_DTYPE_I64 ||
                    (ins.aux_u8 != 1u && ins.aux_u8 != 2u) || ins.imm_i64 != 0LL ||
                    ins.imm_u64 < 0x3FF0000000000000ULL || ins.imm_u64 >= (1150ULL << 52u))
                    return TENZZA_EXPR_ERR_INVALID_ARG;
            } else if (ins.result_type != TENZZA_DTYPE_I128 ||
                       (d0 != TENZZA_DTYPE_I128 && d0 != TENZZA_DTYPE_I64) ||
                       (d1 != TENZZA_DTYPE_I128 && d1 != TENZZA_DTYPE_I64)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = d0;
            meta.src1_dtype[pc] = d1;
            break;
        }
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                (!IsNumeric64DType(ins.result_type) && ins.result_type != TENZZA_DTYPE_I128) ||
                (ins.opcode == TENZZA_EOP_NEG && IsUnsignedIntDType(ins.result_type))) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                ins.result_type != TENZZA_DTYPE_BOOL || reg_dtype[ins.src0_reg] != reg_dtype[ins.src1_reg]) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TENZZA_EOP_AND:
        case TENZZA_EOP_OR:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) || ins.result_type != TENZZA_DTYPE_BOOL ||
                reg_dtype[ins.src0_reg] != TENZZA_DTYPE_BOOL || reg_dtype[ins.src1_reg] != TENZZA_DTYPE_BOOL) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = TENZZA_DTYPE_BOOL;
            meta.src1_dtype[pc] = TENZZA_DTYPE_BOOL;
            break;
        case TENZZA_EOP_NOT:
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
            if (!has_reg(ins.src0_reg) || ins.result_type != TENZZA_DTYPE_BOOL ||
                reg_dtype[ins.src0_reg] != TENZZA_DTYPE_BOOL) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = TENZZA_DTYPE_BOOL;
            break;
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL:
            if (!has_reg(ins.src0_reg) || ins.result_type != TENZZA_DTYPE_BOOL) return TENZZA_EXPR_ERR_INVALID_ARG;
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            if (!has_reg(ins.src0_reg)) return TENZZA_EXPR_ERR_INVALID_ARG;
            const uint8_t sdt = reg_dtype[ins.src0_reg];
            if (sdt == TENZZA_DTYPE_VARCHAR || ins.result_type == TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_UNSUPPORTED;
            if ((ins.flags & tenzza::expr::cast::kLogicalCast) &&
                !tenzza::expr::cast::ValidSpec(ins.imm_u64, sdt, ins.result_type)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if (ins.opcode == TENZZA_EOP_TRY_CAST) {
                if (ins.aux_u8 == 1u) {
                    if (sdt != TENZZA_DTYPE_I32 || ins.result_type != TENZZA_DTYPE_I64) {
                        return TENZZA_EXPR_ERR_INVALID_ARG;
                    }
                } else if (ins.aux_u8 == 2u) {
                    if (sdt != TENZZA_DTYPE_I64 || ins.result_type != TENZZA_DTYPE_I32) {
                        return TENZZA_EXPR_ERR_INVALID_ARG;
                    }
                } else if (ins.aux_u8 > 2u) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
            }
            if (sdt == TENZZA_DTYPE_I128 || ins.result_type == TENZZA_DTYPE_I128) {
                if (ins.opcode == TENZZA_EOP_TRY_CAST && ins.aux_u8 != 0u) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
                meta.uses_int128 = 1u;
                if (!allow_int128) return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            meta.src0_dtype[pc] = sdt;
            break;
        }
        case TENZZA_EOP_CASE_WHEN:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) || !has_reg(ins.src2_reg) ||
                reg_dtype[ins.src0_reg] != TENZZA_DTYPE_BOOL ||
                reg_dtype[ins.src1_reg] != ins.result_type || reg_dtype[ins.src2_reg] != ins.result_type) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = TENZZA_DTYPE_BOOL;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TENZZA_EOP_COALESCE:
        case TENZZA_EOP_NULLIF:
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type || reg_dtype[ins.src1_reg] != ins.result_type) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = ins.result_type;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TENZZA_EOP_DATE_TRUNC_SECOND:
        case TENZZA_EOP_DATE_TRUNC_MINUTE:
        case TENZZA_EOP_DATE_TRUNC_HOUR:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TENZZA_DTYPE_I32 && reg_dtype[ins.src0_reg] != TENZZA_DTYPE_I64) ||
                ins.result_type != TENZZA_DTYPE_I64) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_DATE_TRUNC_DAY:
        case TENZZA_EOP_DATE_TRUNC_WEEK:
        case TENZZA_EOP_DATE_TRUNC_MONTH:
        case TENZZA_EOP_DATE_TRUNC_QUARTER:
        case TENZZA_EOP_DATE_TRUNC_YEAR:
        case TENZZA_EOP_TIMESTAMP_TO_DATE:
        case TENZZA_EOP_EXTRACT_YEAR:
        case TENZZA_EOP_EXTRACT_MINUTE:
        case TENZZA_EOP_EXTRACT_SECOND:
        case TENZZA_EOP_EXTRACT_HOUR:
        case TENZZA_EOP_EXTRACT_DAY:
        case TENZZA_EOP_EXTRACT_MONTH:
        case TENZZA_EOP_EXTRACT_QUARTER:
        case TENZZA_EOP_EXTRACT_DOW:
        case TENZZA_EOP_EXTRACT_DOY:
        case TENZZA_EOP_EXTRACT_WEEK:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TENZZA_DTYPE_I32 && reg_dtype[ins.src0_reg] != TENZZA_DTYPE_I64) ||
                (ins.result_type != TENZZA_DTYPE_I32 && ins.result_type != TENZZA_DTYPE_I64)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_EXTRACT_EPOCH:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TENZZA_DTYPE_I32 && reg_dtype[ins.src0_reg] != TENZZA_DTYPE_I64) ||
                (ins.result_type != TENZZA_DTYPE_F64 && ins.result_type != TENZZA_DTYPE_F32)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_STRING_PRED_REF:
            if (ins.result_type != TENZZA_DTYPE_BOOL || !d_string_preds_or_null || ins.src0_reg >= num_string_preds) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.uses_string_preds = 1u;
            break;
        case TENZZA_EOP_STRING_SLICE_LIT:
            if (ins.result_type != TENZZA_DTYPE_VARCHAR ||
                ((ins.flags & kInstrFlagConstNull) == 0u && ins.src0_reg >= prog->num_string_lits)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.uses_varchar = 1u;
            break;
        case TENZZA_EOP_STRING_SUBSTR: {
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != TENZZA_DTYPE_VARCHAR ||
                ins.result_type != TENZZA_DTYPE_VARCHAR) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = TENZZA_DTYPE_VARCHAR;
            meta.uses_varchar = 1u;
            const bool reg_start = (ins.imm_i64 == 0LL) && (ins.src1_reg != kExprUnusedReg) &&
                                   has_reg(ins.src1_reg) && IsIntegerDType(reg_dtype[ins.src1_reg]) &&
                                   (ins.imm_u64 == 0ULL || ins.src2_reg == kExprUnusedReg);
            const bool reg_len = reg_start && (ins.imm_u64 == 0ULL) &&
                                 (ins.src2_reg != kExprUnusedReg) && has_reg(ins.src2_reg) &&
                                 IsIntegerDType(reg_dtype[ins.src2_reg]);
            meta.substr_mode[pc] = static_cast<uint8_t>((reg_start ? kSubstrModeRegStart : 0u) |
                                                        (reg_len ? kSubstrModeRegLen : 0u));
            break;
        }
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !IsNumeric64DType(ins.result_type)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_ROUND:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                (!IsNumeric64DType(ins.result_type) && ins.result_type != TENZZA_DTYPE_I128)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            if (ins.src1_reg != kExprUnusedReg) {
                if (!has_reg(ins.src1_reg) ||
                    (!IsIntegerDType(reg_dtype[ins.src1_reg]) &&
                     reg_dtype[ins.src1_reg] != TENZZA_DTYPE_I128)) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
                if (reg_dtype[ins.src1_reg] == TENZZA_DTYPE_I128) meta.uses_int128 = 1u;
                meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            }
            break;
        case TENZZA_EOP_SIGN:
            if (!has_reg(ins.src0_reg) || !IsNumeric64DType(reg_dtype[ins.src0_reg]) ||
                (ins.result_type != TENZZA_DTYPE_I8 && ins.result_type != TENZZA_DTYPE_I32 &&
                 ins.result_type != TENZZA_DTYPE_I64)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_SQRT:
        case TENZZA_EOP_LN:
        case TENZZA_EOP_LOG10:
        case TENZZA_EOP_EXP:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !IsFloatDType(ins.result_type)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_POW:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                !IsFloatDType(ins.result_type)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                (!IsIntegerDType(ins.result_type) && ins.result_type != TENZZA_DTYPE_I128)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = ins.result_type;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TENZZA_EOP_BIT_NOT:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                (!IsIntegerDType(ins.result_type) && ins.result_type != TENZZA_DTYPE_I128)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = ins.result_type;
            break;
        case TENZZA_EOP_EPOCH_MS:
            if (!has_reg(ins.src0_reg) || !IsIntegerDType(reg_dtype[ins.src0_reg]) ||
                ins.result_type != TENZZA_DTYPE_I64) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TENZZA_EOP_MAKE_DATE:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) || !has_reg(ins.src2_reg) ||
                !IsIntegerDType(reg_dtype[ins.src0_reg]) ||
                !IsIntegerDType(reg_dtype[ins.src1_reg]) ||
                !IsIntegerDType(reg_dtype[ins.src2_reg]) ||
                (ins.result_type != TENZZA_DTYPE_I32 && ins.result_type != TENZZA_DTYPE_I64)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            meta.src2_dtype[pc] = reg_dtype[ins.src2_reg];
            break;
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TENZZA_DTYPE_I32 &&
                 reg_dtype[ins.src0_reg] != TENZZA_DTYPE_I64) ||
                (ins.result_type != TENZZA_DTYPE_I32 && ins.result_type != TENZZA_DTYPE_I64)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            if (ins.src1_reg != kExprUnusedReg) {
                if (!has_reg(ins.src1_reg) || !IsIntegerDType(reg_dtype[ins.src1_reg])) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
                meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            }
            break;
        case TENZZA_EOP_DECIMAL_ROUND:
        case TENZZA_EOP_DECIMAL_TRUNC: {
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            const bool is_dec128 = (ins.result_type == TENZZA_DTYPE_I128);
            if (!((ins.result_type == TENZZA_DTYPE_I16 && ins.aux_u8 <= 4u) ||
                  (ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) ||
                  (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u) ||
                  (is_dec128 && ins.aux_u8 <= 38u))) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if (is_dec128) {
                meta.uses_int128 = 1u;
                if (!allow_int128) return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            const uint32_t max_s = is_dec128 ? 38u : 18u;
            const uint32_t in_s = static_cast<uint32_t>(ins.imm_u64 & 0xFFFFFFFFULL);
            const uint32_t out_s_p1 = static_cast<uint32_t>(ins.imm_u64 >> 32u);
            if (in_s > max_s || (out_s_p1 > 0u && (out_s_p1 - 1u) > max_s)) {
                return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            if (ins.src1_reg != kExprUnusedReg) {
                if (!has_reg(ins.src1_reg) || !IsIntegerDType(reg_dtype[ins.src1_reg])) {
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                }
                meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            }
            break;
        }
        default:
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }

        if (!allow_int128 && meta.uses_int128 != 0u) return TENZZA_EXPR_ERR_UNSUPPORTED;
        reg_dtype[ins.dst_reg] = ins.result_type;
        reg_def[ins.dst_reg] = 1u;
    }

    if (reg_def[prog->output_reg] == 0u || reg_dtype[prog->output_reg] != prog->output_dtype) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    meta.produces_varchar = (prog->output_dtype == TENZZA_DTYPE_VARCHAR) ? 1u : 0u;
    if (meta.produces_varchar != 0u) meta.uses_varchar = 1u;
    if (out_row_count > 0ULL) {
        if (meta.produces_varchar != 0u && !dst_out->d_offs) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (meta.produces_varchar == 0u && !dst_out->d_data) {
            const bool allow_bitmask_bool =
                (prog->output_dtype == TENZZA_DTYPE_BOOL && dst_out->d_valid_bits != nullptr);
            if (!allow_bitmask_bool) return TENZZA_EXPR_ERR_INVALID_ARG;
        }
    }
    return TENZZA_EXPR_OK;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
inline int32_t ResolveDeviceCol(const TenzzaColumnView &v, uint64_t row_count, int32_t device_id,
                                std::vector<std::shared_ptr<void>> &pins, ExprDeviceCol &out) {
    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        out = MakeDeviceCol(v);
        return TENZZA_EXPR_OK;
    }
    if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        if (v.dtype == TENZZA_DTYPE_VARCHAR || v.dtype == TENZZA_DTYPE_I128) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        if (row_count == 0ULL) {
            out = MakeDeviceCol(v);
            out.row_count = 0ULL;
            return TENZZA_EXPR_OK;
        }
        if (device_id != 0) return TENZZA_EXPR_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : row_count;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_EXPR_ERR_INVALID_ARG;
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows < row_count) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        if ((v.dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
            (v.dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
            return TENZZA_EXPR_ERR_UNSUPPORTED;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        out = ExprDeviceCol{};
        out.data = ff->d_data;
        out.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.row_count = row_count;
        out.dtype = static_cast<uint8_t>(v.dtype);
        out.has_nulls = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.fixed_width = ff->width;
        out.valid_is_u8 = (out.valid_u8 != nullptr) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

// Materializes any TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT inputs to FLAT before
// acquiring any ArenaPool lease (respects lock-order invariant).
struct TransientDictInputGuard {
    std::vector<TenzzaColumnView> local_inputs;
    std::vector<TenzzaColumnView> owned_flats;
    int32_t device_id = 0;

    explicit TransientDictInputGuard(int32_t dev) : device_id(dev) {}
    TransientDictInputGuard(const TransientDictInputGuard &) = delete;
    TransientDictInputGuard &operator=(const TransientDictInputGuard &) = delete;

    ~TransientDictInputGuard() {
        for (auto &v : owned_flats) {
            if (v.d_data) (void)tenzza_device_free(v.d_data, device_id);
            if (v.d_offs) (void)tenzza_device_free(v.d_offs, device_id);
            if (v.d_lens) (void)tenzza_device_free(v.d_lens, device_id);
            if (v.d_valid_bits) (void)tenzza_device_free(v.d_valid_bits, device_id);
        }
    }

    int32_t Prepare(const TenzzaColumnView *inputs, uint32_t num_inputs,
                    const TenzzaColumnView *&out_inputs) {
        out_inputs = inputs;
        if (!inputs || num_inputs == 0u) return TENZZA_EXPR_OK;
        bool any_tdict = false;
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            if (inputs[i].storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                any_tdict = true;
                break;
            }
        }
        if (!any_tdict) return TENZZA_EXPR_OK;
        local_inputs.assign(inputs, inputs + num_inputs);
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            if (local_inputs[i].storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) continue;
            if (local_inputs[i].dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_EXPR_ERR_INVALID_ARG;
            if (local_inputs[i].row_count == 0ULL) {
                TenzzaColumnView empty_v{};
                empty_v.dtype = TENZZA_DTYPE_VARCHAR;
                empty_v.storage_kind = TENZZA_STORAGE_FLAT;
                local_inputs[i] = empty_v;
                continue;
            }
            TenzzaColumnView flat_v{};
            const int32_t mrc = tenzza_dict_materialize_flat(&inputs[i], &flat_v, device_id);
            if (mrc != TENZZA_EXPR_OK) return mrc;
            owned_flats.push_back(flat_v);
            local_inputs[i] = flat_v;
        }
        out_inputs = local_inputs.data();
        return TENZZA_EXPR_OK;
    }
};
#endif

} // namespace tenzza::expr
