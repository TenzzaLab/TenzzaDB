// SPDX-License-Identifier: Apache-2.0
// Full-width variants for the E4 interpreter. Never rescale a decimal through double.
#pragma once

#include "expr_engine/expr_logical_cast.hpp"

namespace tqex_expr_cast {

TQEX_SEM_HD inline SignedI128 Power128(uint8_t exponent) {
    uint64_t lo = 0, hi = 0;
    tqex_semantics::Pow10U128(exponent, lo, hi);
    return SignedI128{lo, static_cast<int64_t>(hi)};
}

TQEX_SEM_HD inline bool DoubleToWide(double v, SignedI128 &out) {
    constexpr double limit = 170141183460469231731687303715884105728.0;
    constexpr double base = 18446744073709551616.0;
    if (!(v > -limit && v < limit)) return false;
    const double mag = v < 0 ? -v : v;
    const double upper = tqex_expr::FloorF64(mag / base);
    out = SignedI128{static_cast<uint64_t>(mag - upper * base), static_cast<int64_t>(upper)};
    return v >= 0 || tqex_semantics::CheckedNegI128(out, out);
}

TQEX_SEM_HD inline double WideToDouble(SignedI128 x) {
    if (x.hi == -1) return -static_cast<double>(~x.lo) - 1.0;
    return static_cast<double>(x.lo) + static_cast<double>(x.hi) * 18446744073709551616.0;
}

TQEX_SEM_HD inline void DivModPositive(SignedI128 x, SignedI128 d, SignedI128 &q, SignedI128 &r) {
    uint64_t q_hi = 0, r_hi = 0;
    tqex_semantics::DivModU128(x.lo, static_cast<uint64_t>(x.hi), d.lo, static_cast<uint64_t>(d.hi),
                              q.lo, q_hi, r.lo, r_hi);
    q.hi = static_cast<int64_t>(q_hi);
    r.hi = static_cast<int64_t>(r_hi);
}

template <typename Float>
TQEX_SEM_HD inline Float WideDecimalToFloat(SignedI128 value, uint8_t scale) {
    const Float factor = static_cast<Float>(DecimalFactor(scale));
    SignedI128 mag = value;
    if (value.hi < 0) tqex_semantics::CheckedNegI128(value, mag);
    const uint64_t exact = sizeof(Float) == 4u ? (1ULL << 24u) : (1ULL << 53u);
    if (!scale || (mag.hi == 0 && mag.lo <= exact)) {
        return static_cast<Float>(WideToDouble(value)) / factor;
    }
    SignedI128 q{}, r{};
    DivModPositive(mag, Power128(scale), q, r);
    if (value.hi < 0) {
        tqex_semantics::CheckedNegI128(q, q);
        tqex_semantics::CheckedNegI128(r, r);
    }
    return static_cast<Float>(WideToDouble(q)) + static_cast<Float>(WideToDouble(r)) / factor;
}

TQEX_SEM_HD inline bool NarrowWide(SignedI128 x, uint8_t dst_dt, uint64_t &out) {
    if (dst_dt == TQEX_TCR_BOOL) {
        out = x.lo != 0 || x.hi != 0;
        return true;
    }
    if (dst_dt == TQEX_TCR_F64 || dst_dt == TQEX_TCR_F32) {
        const double v = WideToDouble(x);
        out = dst_dt == TQEX_TCR_F64 ? tqex_semantics::DoubleToBits(v) :
              tqex_semantics::FloatToBits(static_cast<float>(v));
        return true;
    }
    bool error = false;
    if (tqex_expr::IsSignedIntDType(dst_dt)) {
        if (x.hi != ((x.lo >> 63u) ? -1LL : 0LL)) return false;
        tqex_expr::EvalCast64(TQEX_TCR_I64, dst_dt, x.lo, out, error);
    } else {
        if (x.hi != 0LL) return false;
        tqex_expr::EvalCast64(TQEX_TCR_U64, dst_dt, x.lo, out, error);
    }
    return !error;
}

TQEX_SEM_HD inline bool ConvertWide(Spec s, uint8_t src_dt, uint8_t dst_dt,
                                     SignedI128 x, SignedI128 &out) {
    if (s.src == INTERVAL_KEY) {
        out = NormalizeInterval(x);
        return true;
    }
    if (s.src >= DATE || s.dst >= DATE) return false;
    if (tqex_expr::IsFloatDType(src_dt)) {
        double scaled;
        if (s.dst == DECIMAL) {
            if (!FloatToDecimal(s, src_dt, x.lo, scaled)) return false;
        } else {
            scaled = tqex_expr::RoundHalfEvenF64(tqex_expr::Scalar64ToDouble(src_dt, x.lo));
        }
        return DoubleToWide(scaled, out);
    }
    if (src_dt != TQEX_TCR_I128) {
        x.hi = tqex_expr::IsSignedIntDType(src_dt) && (x.lo >> 63u) ? -1LL : 0LL;
    }
    if (dst_dt == TQEX_TCR_BOOL || (src_dt == TQEX_TCR_BOOL && s.dst == DECIMAL &&
                                    s.dst_scale == s.dst_width)) {
        out = SignedI128{(x.lo != 0 || x.hi != 0) ? 1ULL : 0ULL, 0LL};
        return true;
    }
    if (dst_dt == TQEX_TCR_F64) {
        out.lo = tqex_semantics::DoubleToBits(WideDecimalToFloat<double>(x, s.src_scale));
        return true;
    }
    if (dst_dt == TQEX_TCR_F32) {
        out.lo = tqex_semantics::FloatToBits(WideDecimalToFloat<float>(x, s.src_scale));
        return true;
    }
    if (s.dst == DECIMAL && s.src_scale > s.dst_scale &&
        s.src_width >= s.dst_width + s.src_scale - s.dst_scale) {
        SignedI128 mag = x, q{}, r{};
        if (x.hi < 0 && !tqex_semantics::CheckedNegI128(x, mag)) return false;
        const SignedI128 unit = Power128(s.src_scale);
        SignedI128 limit = Power128(s.dst_width + s.src_scale - s.dst_scale);
        DivModPositive(mag, unit, q, r);
        const SignedI128 half{(unit.lo >> 1u) | (uint64_t(unit.hi) << 63u), unit.hi >> 1u};
        if (tqex_semantics::CmpI128(r, half) >= 0) {
            if (!tqex_semantics::CheckedSubI128(limit, unit, limit)) return false;
        }
        if (tqex_semantics::CmpI128(mag, limit) >= 0) return false;
    }
    SignedI128 adjusted = x;
    if (s.src_scale != s.dst_scale &&
        !tqex_semantics::DecimalRoundI128(x, 38u, s.src_scale, s.dst_scale, s.dst_scale,
                                          adjusted)) return false;
    if (s.dst == DECIMAL && !tqex_semantics::Decimal128FitsWidth(adjusted, s.dst_width)) {
        return false;
    }
    if (dst_dt != TQEX_TCR_I128) return NarrowWide(adjusted, dst_dt, out.lo);
    out = adjusted;
    return true;
}
} // namespace tqex_expr_cast
