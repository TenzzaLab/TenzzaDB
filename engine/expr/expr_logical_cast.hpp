// SPDX-License-Identifier: Apache-2.0
// Checked logical conversions shared by standalone, fused, and wide expression VMs.
#pragma once

#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_cast_spec.hpp"
#include "expr/expr_temporal_key.hpp"

namespace tenzza::expr::cast {

using tenzza::runtime::semantics::SignedI128;

TENZZA_SEM_HD inline bool TimestampPair(Domain src, Domain dst) {
    if (src == DATE) return dst >= SECONDS;
    if (src < SECONDS || dst < DATE) return false;
    if (dst == DATE || dst == TIME || dst == MICROS) return true;
    if (src == NANOS) return false;
    if (src == MILLIS) return dst == NANOS;
    return true;
}

// A failed TryCastLoop conversion returns NULL. DuckDB's TemplatedCastLoop
// timestamp conversions instead throw on overflow, including during TRY_CAST.
TENZZA_SEM_HD inline bool ThrowsOnFailure(Spec s, bool is_try) {
    return !is_try || (s.src >= SECONDS && TimestampPair(s.src, s.dst));
}

TENZZA_SEM_HD inline bool ConvertTemporal(Spec s, uint64_t bits, uint64_t &out) {
    if (!TimestampPair(s.src, s.dst)) return false;
    const int64_t x = static_cast<int64_t>(bits);
    const int64_t inf = s.src == DATE ? INT32_MAX : INT64_MAX;
    if (x == inf || x == -inf) {
        if (s.dst == TIME || (s.src == MILLIS && s.dst == DATE)) return false;
        const int64_t bound = s.dst == DATE ? INT32_MAX : INT64_MAX;
        out = static_cast<uint64_t>(x < 0 ? -bound : bound);
        return true;
    }
    int64_t micros = x;
    const int64_t factor = s.src == DATE ? tenzza::runtime::semantics::kMicrosPerDay
                         : s.src == SECONDS ? 1000000LL : s.src == MILLIS ? 1000LL : 1LL;
    if (s.src == NANOS) {
        micros = x / 1000LL;
    } else if (factor != 1 && !tenzza::runtime::semantics::CheckedMulI64(x, factor, micros)) {
        return false;
    }
    int64_t result = micros;
    if (s.dst == DATE) {
        result = tenzza::runtime::semantics::DateTruncDayDays(micros);
    } else if (s.dst == TIME) {
        result = tenzza::runtime::semantics::FloorModI64(micros, tenzza::runtime::semantics::kMicrosPerDay);
    } else if (s.dst == NANOS) {
        if (!tenzza::runtime::semantics::CheckedMulI64(micros, 1000LL, result)) return false;
    } else if (s.dst == MILLIS || s.dst == SECONDS) {
        // Round away from the epoch at half a target unit. Divide first so
        // timestamps at both finite extremes fit in the intermediate.
        const int64_t twice = micros / (s.dst == MILLIS ? 500LL : 500000LL);
        result = (twice + (twice < 0 ? -1 : 1)) / 2;
    }
    out = static_cast<uint64_t>(result);
    return true;
}

TENZZA_SEM_HD inline double DecimalFactor(uint8_t scale) {
    if (scale <= 18u) return static_cast<double>(tenzza::runtime::semantics::Pow10U64(scale));
    // Each factor is exactly representable. One FP64 multiplication yields
    // the nearest representable power of ten through precision 38.
    return 1e19 * static_cast<double>(tenzza::runtime::semantics::Pow10U64(scale - 19u));
}

TENZZA_SEM_HD inline bool FloatToDecimal(Spec s, uint8_t src_dt, uint64_t bits, double &scaled) {
    const double v = tenzza::expr::Scalar64ToDouble(src_dt, bits);
    const double limit = DecimalFactor(s.dst_width);
    scaled = tenzza::expr::RoundHalfAwayF64(v * DecimalFactor(s.dst_scale));
    if (!(scaled > -limit && scaled < limit)) return false;
    if (src_dt == TENZZA_DTYPE_F32) scaled = static_cast<float>(scaled);
    return true;
}

template <typename Float>
TENZZA_SEM_HD inline Float DecimalToFloat(int64_t value, uint8_t scale) {
    const int64_t exact = sizeof(Float) == 4u ? (1LL << 24u) : (1LL << 53u);
    const int64_t divisor = static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(scale));
    if (!scale || (value >= -exact && value <= exact)) {
        return static_cast<Float>(value) / static_cast<Float>(divisor);
    }
    return static_cast<Float>(value / divisor) +
           static_cast<Float>(value % divisor) / static_cast<Float>(divisor);
}

TENZZA_SEM_HD inline bool Convert64(Spec s, uint8_t src_dt, uint8_t dst_dt, uint64_t raw, uint64_t &out) {
    if (s.src == TIMETZ_KEY) {
        out = TimeTzSortKey(raw);
        return true;
    }
    if (s.src >= DATE || s.dst >= DATE) return ConvertTemporal(s, raw, out);
    if (tenzza::expr::IsFloatDType(src_dt)) {
        double scaled;
        if (!FloatToDecimal(s, src_dt, raw, scaled)) return false;
        out = static_cast<uint64_t>(static_cast<int64_t>(scaled));
        return true;
    }
    if (src_dt == TENZZA_DTYPE_BOOL && s.dst_scale == s.dst_width) {
        out = raw != 0u;
        return true;
    }
    if (tenzza::expr::IsUnsignedIntDType(src_dt) && raw > uint64_t(INT64_MAX)) return false;
    const int64_t value = static_cast<int64_t>(raw);
    if (dst_dt == TENZZA_DTYPE_BOOL) {
        out = value != 0;
        return true;
    }
    if (dst_dt == TENZZA_DTYPE_F64) {
        out = tenzza::runtime::semantics::DoubleToBits(DecimalToFloat<double>(value, s.src_scale));
        return true;
    }
    if (dst_dt == TENZZA_DTYPE_F32) {
        out = tenzza::runtime::semantics::FloatToBits(DecimalToFloat<float>(value, s.src_scale));
        return true;
    }
    // DuckDB 1.3 checks a narrowing decimal scale-down against the rounded
    // integer part, in the source scale, before rounding to the target scale.
    if (s.dst == DECIMAL && s.src_scale > s.dst_scale &&
        s.src_width >= s.dst_width + s.src_scale - s.dst_scale) {
        const uint64_t mag = value < 0 ? 0ULL - raw : raw;
        const uint64_t unit = tenzza::runtime::semantics::Pow10U64(s.src_scale);
        const uint64_t limit = tenzza::runtime::semantics::Pow10U64(s.dst_width + s.src_scale - s.dst_scale);
        if (mag >= limit || (mag % unit >= unit / 2 && mag >= limit - unit)) return false;
    }
    int64_t adjusted = value;
    if (s.src_scale != s.dst_scale &&
        !tenzza::runtime::semantics::DecimalRoundI64(value, 18u, s.src_scale, s.dst_scale, s.dst_scale,
                                         adjusted)) return false;
    if (s.dst == DECIMAL) {
        const int64_t limit = static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(s.dst_width));
        if (adjusted <= -limit || adjusted >= limit) return false;
        out = static_cast<uint64_t>(adjusted);
        return true;
    }
    bool error = false;
    tenzza::expr::EvalCast64(TENZZA_DTYPE_I64, dst_dt, static_cast<uint64_t>(adjusted), out, error);
    return !error;
}

struct CastResult {
    uint64_t value;
    uint32_t valid;
    uint32_t failed;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
TENZZA_SEM_HD static __noinline__
#else
inline
#endif
CastResult CastLogical64Slow(uint64_t metadata, uint8_t src_dt, uint8_t dst_dt, uint64_t raw, bool is_try) {
    const Spec spec = Decode(metadata);
    uint64_t out = 0ULL;
    const bool ok = Convert64(spec, src_dt, dst_dt, raw, out);
    return CastResult{ok ? out : 0ULL, ok ? 1u : 0u, !ok && ThrowsOnFailure(spec, is_try) ? 1u : 0u};
}

// Inline hot-path logical conversions (DECIMAL <-> DOUBLE/FLOAT, INT -> DECIMAL,
// same/up-scale DECIMAL -> DECIMAL) to avoid per-row __noinline__ call overhead.
TENZZA_SEM_HD inline CastResult CastLogical64(uint64_t metadata, uint8_t src_dt, uint8_t dst_dt,
                                            uint64_t raw, bool is_try) {
    const Spec s = Decode(metadata);
    if (s.src < DATE && s.dst < DATE) {
        // DECIMAL -> DOUBLE / FLOAT (e.g., DECIMAL / DECIMAL operands promoted to DOUBLE).
        if (s.src == DECIMAL && (dst_dt == TENZZA_DTYPE_F64 || dst_dt == TENZZA_DTYPE_F32)) {
            const int64_t v = static_cast<int64_t>(raw);
            const uint64_t out =
                (dst_dt == TENZZA_DTYPE_F64)
                    ? tenzza::runtime::semantics::DoubleToBits(DecimalToFloat<double>(v, s.src_scale))
                    : tenzza::runtime::semantics::FloatToBits(DecimalToFloat<float>(v, s.src_scale));
            return CastResult{out, 1u, 0u};
        }
        // INT -> DECIMAL or same/up-scale DECIMAL -> DECIMAL (common widening/scaling casts).
        if (s.dst == DECIMAL && !tenzza::expr::IsFloatDType(src_dt) && src_dt != TENZZA_DTYPE_BOOL &&
            s.src_scale <= s.dst_scale &&
            (!tenzza::expr::IsUnsignedIntDType(src_dt) || raw <= uint64_t(INT64_MAX))) {
            const int64_t v = static_cast<int64_t>(raw);
            int64_t scaled = v;
            bool ok = true;
            if (s.dst_scale > s.src_scale) {
                const uint32_t diff = static_cast<uint32_t>(s.dst_scale - s.src_scale);
                if (diff > 18u) {
                    ok = (v == 0LL);
                } else {
                    const int64_t fac = static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(diff));
                    ok = tenzza::runtime::semantics::CheckedMulI64(v, fac, scaled);
                }
            }
            if (ok) {
                const int64_t limit = static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(s.dst_width));
                if (scaled > -limit && scaled < limit) {
                    return CastResult{static_cast<uint64_t>(scaled), 1u, 0u};
                }
            }
            return CastResult{0ULL, 0u, is_try ? 0u : 1u};
        }
        // FLOAT/DOUBLE -> DECIMAL.
        if (s.dst == DECIMAL && tenzza::expr::IsFloatDType(src_dt)) {
            double scaled = 0.0;
            if (FloatToDecimal(s, src_dt, raw, scaled)) {
                return CastResult{static_cast<uint64_t>(static_cast<int64_t>(scaled)), 1u, 0u};
            }
            return CastResult{0ULL, 0u, is_try ? 0u : 1u};
        }
        // DECIMAL(scale=0) -> I64 identity.
        if (s.src == DECIMAL && s.dst == NUMBER && dst_dt == TENZZA_DTYPE_I64 && s.src_scale == 0u) {
            return CastResult{raw, 1u, 0u};
        }
    }
    return CastLogical64Slow(metadata, src_dt, dst_dt, raw, is_try);
}
} // namespace tenzza::expr::cast
