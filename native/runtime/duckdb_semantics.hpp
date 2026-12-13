// SPDX-License-Identifier: Apache-2.0
// Inline DuckDB 1.3.0 semantic parity library for GPU & host expression/string/aggregation engines.
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and host C++20/C++23 compilers.
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "src/tqex_gpu_compat.hpp"
#define TQEX_SEM_HD __host__ __device__
#define TQEX_SEM_DEV __device__
#else
#define TQEX_SEM_HD
#define TQEX_SEM_DEV
#endif

namespace tqex_semantics {

// ---------------------------------------------------------------------------
// Bit-exact IEEE-754 Float/Double Helpers (Canonical NaN > +Inf, -0.0 == +0.0)
// ---------------------------------------------------------------------------

TQEX_SEM_HD inline uint32_t FloatToBits(float v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(v);
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

TQEX_SEM_HD inline float BitsToFloat(uint32_t bits) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

TQEX_SEM_HD inline uint64_t DoubleToBits(double v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint64_t>(__double_as_longlong(v));
#else
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

TQEX_SEM_HD inline double BitsToDouble(uint64_t bits) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __longlong_as_double(static_cast<long long>(bits));
#else
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

TQEX_SEM_HD inline bool IsNaNF32(float v) {
    const uint32_t b = FloatToBits(v);
    return ((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u);
}

TQEX_SEM_HD inline bool IsNaNF64(double v) {
    const uint64_t b = DoubleToBits(v);
    return ((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
           ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL);
}

// Canonicalizes any NaN to quiet-NaN and -0.0 to +0.0.
TQEX_SEM_HD inline float CanonicalizeF32(float v) {
    const uint32_t b = FloatToBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) {
        return BitsToFloat(0x7FC00000u);
    }
    if ((b & 0x7FFFFFFFu) == 0u) {
        return 0.0f;
    }
    return v;
}

TQEX_SEM_HD inline double CanonicalizeF64(double v) {
    const uint64_t b = DoubleToBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
        ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) {
        return BitsToDouble(0x7FF8000000000000ULL);
    }
    if ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
        return 0.0;
    }
    return v;
}

// Unsigned total-order keys matching DuckDB 1.3.0: -Inf < finite < +Inf < canonical NaN; -0.0 == +0.0.
TQEX_SEM_HD inline uint32_t FloatTotalOrderKey(float v) {
    uint32_t b = FloatToBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) {
        return 0xFFFFFFFFu;
    }
    if ((b & 0x7FFFFFFFu) == 0u) {
        b = 0u;
    }
    const uint32_t mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

TQEX_SEM_HD inline uint64_t DoubleTotalOrderKey(double v) {
    uint64_t b = DoubleToBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
        ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) {
        return 0xFFFFFFFFFFFFFFFFULL;
    }
    if ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
        b = 0ULL;
    }
    const uint64_t mask =
        (b & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return b ^ mask;
}

// DuckDB 1.3.0 equality & comparison (NaN == NaN, -0.0 == +0.0, NaN > +Inf).
TQEX_SEM_HD inline bool FloatEqDuckDB(float a, float b) {
    return FloatTotalOrderKey(a) == FloatTotalOrderKey(b);
}

TQEX_SEM_HD inline bool DoubleEqDuckDB(double a, double b) {
    return DoubleTotalOrderKey(a) == DoubleTotalOrderKey(b);
}

TQEX_SEM_HD inline bool FloatLtDuckDB(float a, float b) {
    return FloatTotalOrderKey(a) < FloatTotalOrderKey(b);
}

TQEX_SEM_HD inline bool DoubleLtDuckDB(double a, double b) {
    return DoubleTotalOrderKey(a) < DoubleTotalOrderKey(b);
}

TQEX_SEM_HD inline float FloatMinDuckDB(float a, float b) {
    return FloatLtDuckDB(a, b) ? CanonicalizeF32(a) : CanonicalizeF32(b);
}

TQEX_SEM_HD inline float FloatMaxDuckDB(float a, float b) {
    return FloatLtDuckDB(b, a) ? CanonicalizeF32(a) : CanonicalizeF32(b);
}

TQEX_SEM_HD inline double DoubleMinDuckDB(double a, double b) {
    return DoubleLtDuckDB(a, b) ? CanonicalizeF64(a) : CanonicalizeF64(b);
}

TQEX_SEM_HD inline double DoubleMaxDuckDB(double a, double b) {
    return DoubleLtDuckDB(b, a) ? CanonicalizeF64(a) : CanonicalizeF64(b);
}

// ---------------------------------------------------------------------------
// Checked Signed Integer Arithmetic (INT32 / INT64 / INT128 + Overflow Flag)
// ---------------------------------------------------------------------------

struct SignedI128 {
    uint64_t lo;
    int64_t hi;
};

TQEX_SEM_HD inline SignedI128 MakeI128FromI64(int64_t v) {
    SignedI128 r;
    r.lo = static_cast<uint64_t>(v);
    r.hi = (v < 0) ? -1LL : 0LL;
    return r;
}

TQEX_SEM_HD inline bool CheckedAddI32(int32_t a, int32_t b, int32_t &out) {
    const int64_t wide = static_cast<int64_t>(a) + static_cast<int64_t>(b);
    if (wide < static_cast<int64_t>(INT32_MIN) || wide > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(wide);
    return true;
}

TQEX_SEM_HD inline bool CheckedSubI32(int32_t a, int32_t b, int32_t &out) {
    const int64_t wide = static_cast<int64_t>(a) - static_cast<int64_t>(b);
    if (wide < static_cast<int64_t>(INT32_MIN) || wide > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(wide);
    return true;
}

TQEX_SEM_HD inline bool CheckedMulI32(int32_t a, int32_t b, int32_t &out) {
    const int64_t wide = static_cast<int64_t>(a) * static_cast<int64_t>(b);
    if (wide < static_cast<int64_t>(INT32_MIN) || wide > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(wide);
    return true;
}

TQEX_SEM_HD inline bool CheckedAddI64(int64_t a, int64_t b, int64_t &out) {
    if ((b > 0 && a > (INT64_MAX - b)) || (b < 0 && a < (INT64_MIN - b))) {
        return false;
    }
    out = static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
    return true;
}

TQEX_SEM_HD inline bool CheckedSubI64(int64_t a, int64_t b, int64_t &out) {
    if ((b < 0 && a > (INT64_MAX + b)) || (b > 0 && a < (INT64_MIN + b))) {
        return false;
    }
    out = static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
    return true;
}

TQEX_SEM_HD inline bool CheckedMulI64(int64_t a, int64_t b, int64_t &out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if ((a == INT64_MIN && b == -1) || (b == INT64_MIN && a == -1)) {
        return false;
    }
    const bool neg = (a < 0) ^ (b < 0);
    const uint64_t ua =
        (a < 0) ? (static_cast<uint64_t>(-(a + 1)) + 1ULL) : static_cast<uint64_t>(a);
    const uint64_t ub =
        (b < 0) ? (static_cast<uint64_t>(-(b + 1)) + 1ULL) : static_cast<uint64_t>(b);
    const uint64_t limit = neg ? (static_cast<uint64_t>(INT64_MAX) + 1ULL)
                               : static_cast<uint64_t>(INT64_MAX);
    if (ua > limit / ub) {
        return false;
    }
    const uint64_t prod = ua * ub;
    out = neg ? static_cast<int64_t>(0ULL - prod) : static_cast<int64_t>(prod);
    return true;
}

TQEX_SEM_HD inline bool CheckedNegI64(int64_t a, int64_t &out) {
    if (a == INT64_MIN) {
        return false;
    }
    out = -a;
    return true;
}

TQEX_SEM_HD inline bool CheckedAddI128(SignedI128 a, SignedI128 b, SignedI128 &out) {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
    const uint64_t hi_u = static_cast<uint64_t>(a.hi) + static_cast<uint64_t>(b.hi) + carry;
    const int64_t hi = static_cast<int64_t>(hi_u);
    const bool sa = (a.hi < 0);
    const bool sb = (b.hi < 0);
    const bool sr = (hi < 0);
    if ((sa == sb) && (sr != sa)) {
        return false;
    }
    out.lo = lo;
    out.hi = hi;
    return true;
}

TQEX_SEM_HD inline bool CheckedNegI128(SignedI128 a, SignedI128 &out) {
    if (a.hi == INT64_MIN && a.lo == 0ULL) {
        return false;
    }
    const uint64_t lo = ~a.lo + 1ULL;
    const uint64_t carry = (lo == 0ULL) ? 1ULL : 0ULL;
    out.lo = lo;
    out.hi = static_cast<int64_t>(static_cast<uint64_t>(~a.hi) + carry);
    return true;
}

TQEX_SEM_HD inline bool CheckedSubI128(SignedI128 a, SignedI128 b, SignedI128 &out) {
    const uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    const uint64_t lo = a.lo - b.lo;
    const uint64_t hi_u = static_cast<uint64_t>(a.hi) - static_cast<uint64_t>(b.hi) - borrow;
    const int64_t hi = static_cast<int64_t>(hi_u);
    const bool sa = (a.hi < 0);
    const bool sb = (b.hi < 0);
    const bool sr = (hi < 0);
    if ((sa != sb) && (sr != sa)) {
        return false;
    }
    out.lo = lo;
    out.hi = hi;
    return true;
}

TQEX_SEM_HD inline void MulU64Wide(uint64_t a, uint64_t b, uint64_t &lo_out, uint64_t &hi_out) {
    const uint64_t a0 = a & 0xFFFFFFFFULL;
    const uint64_t a1 = a >> 32u;
    const uint64_t b0 = b & 0xFFFFFFFFULL;
    const uint64_t b1 = b >> 32u;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo_out = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
    hi_out = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
}

TQEX_SEM_HD inline bool CheckedMulI128(SignedI128 a, SignedI128 b, SignedI128 &out) {
    const bool neg = (a.hi < 0) ^ (b.hi < 0);
    uint64_t a_lo = a.lo;
    uint64_t a_hi = static_cast<uint64_t>(a.hi);
    if (a.hi < 0) {
        a_lo = ~a.lo + 1ULL;
        a_hi = static_cast<uint64_t>(~a.hi) + (a_lo == 0ULL ? 1ULL : 0ULL);
    }
    uint64_t b_lo = b.lo;
    uint64_t b_hi = static_cast<uint64_t>(b.hi);
    if (b.hi < 0) {
        b_lo = ~b.lo + 1ULL;
        b_hi = static_cast<uint64_t>(~b.hi) + (b_lo == 0ULL ? 1ULL : 0ULL);
    }
    if (a_hi != 0ULL && b_hi != 0ULL) {
        return false;
    }
    uint64_t p_lo = 0ULL;
    uint64_t p_hi = 0ULL;
    MulU64Wide(a_lo, b_lo, p_lo, p_hi);
    if (a_hi != 0ULL) {
        uint64_t c_lo = 0ULL, c_hi = 0ULL;
        MulU64Wide(a_hi, b_lo, c_lo, c_hi);
        if (c_hi != 0ULL || p_hi > UINT64_MAX - c_lo) {
            return false;
        }
        p_hi += c_lo;
    } else if (b_hi != 0ULL) {
        uint64_t c_lo = 0ULL, c_hi = 0ULL;
        MulU64Wide(b_hi, a_lo, c_lo, c_hi);
        if (c_hi != 0ULL || p_hi > UINT64_MAX - c_lo) {
            return false;
        }
        p_hi += c_lo;
    }
    if (neg) {
        if (p_hi > 0x8000000000000000ULL || (p_hi == 0x8000000000000000ULL && p_lo != 0ULL)) {
            return false;
        }
        const uint64_t r_lo = ~p_lo + 1ULL;
        const uint64_t r_hi = ~p_hi + (r_lo == 0ULL ? 1ULL : 0ULL);
        out.lo = r_lo;
        out.hi = static_cast<int64_t>(r_hi);
    } else {
        if (p_hi >= 0x8000000000000000ULL) {
            return false;
        }
        out.lo = p_lo;
        out.hi = static_cast<int64_t>(p_hi);
    }
    return true;
}

TQEX_SEM_HD inline int CmpI128(SignedI128 a, SignedI128 b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}

// Checks |v| < 10^width for DECIMAL(width, scale), width in [1..38].
TQEX_SEM_HD inline bool Decimal128FitsWidth(SignedI128 v, uint32_t width) {
    if (width == 0u || width > 38u) return false;
    SignedI128 mag = v;
    if (mag.hi < 0) {
        if (!CheckedNegI128(mag, mag)) return false;
    }
    SignedI128 limit = MakeI128FromI64(1);
    const SignedI128 ten = MakeI128FromI64(10);
    for (uint32_t i = 0u; i < width; ++i) {
        if (!CheckedMulI128(limit, ten, limit)) {
            return false;
        }
    }
    return CmpI128(mag, limit) < 0;
}

// ---------------------------------------------------------------------------
// DuckDB 1.3.0 Division & Modulo Semantics
//   - Floating '/': IEEE 754 (/0 -> +inf / -inf / NaN, valid)
//   - Integer '//' and '%': /0 returns SQL NULL (out_is_null = true)
// ---------------------------------------------------------------------------

TQEX_SEM_HD inline double FloatDivDuckDB(double a, double b) {
    return CanonicalizeF64(a / b);
}

TQEX_SEM_HD inline bool IntDivI64DuckDB(int64_t a, int64_t b, int64_t &out, bool &out_is_null) {
    if (b == 0) {
        out = 0;
        out_is_null = true;
        return true; // DuckDB 1.3.0: x // 0 -> NULL (not overflow)
    }
    if (a == INT64_MIN && b == -1) {
        out = 0;
        out_is_null = false;
        return false; // Overflow -> OutOfRangeException
    }
    out = a / b;
    out_is_null = false;
    return true;
}

TQEX_SEM_HD inline bool IntModI64DuckDB(int64_t a, int64_t b, int64_t &out, bool &out_is_null) {
    if (b == 0) {
        out = 0;
        out_is_null = true;
        return true; // DuckDB 1.3.0: x % 0 -> NULL
    }
    if (a == INT64_MIN && b == -1) {
        out = 0;
        out_is_null = false;
        return true;
    }
    out = a % b;
    out_is_null = false;
    return true;
}

// ---------------------------------------------------------------------------
// 3-Valued SQL Logic & Temporal Helpers
// ---------------------------------------------------------------------------

TQEX_SEM_HD inline void SqlAnd(bool av, bool a_valid, bool bv, bool b_valid, bool &out_v,
                               bool &out_valid) {
    if ((a_valid && !av) || (b_valid && !bv)) {
        out_v = false;
        out_valid = true;
        return;
    }
    if (a_valid && b_valid) {
        out_v = true;
        out_valid = true;
        return;
    }
    out_v = false;
    out_valid = false;
}

TQEX_SEM_HD inline void SqlOr(bool av, bool a_valid, bool bv, bool b_valid, bool &out_v,
                              bool &out_valid) {
    if ((a_valid && av) || (b_valid && bv)) {
        out_v = true;
        out_valid = true;
        return;
    }
    if (a_valid && b_valid) {
        out_v = false;
        out_valid = true;
        return;
    }
    out_v = false;
    out_valid = false;
}

// Howard Hinnant civil-from-days algorithm: DuckDB DATE (days since 1970-01-01) -> year.
TQEX_SEM_HD inline int64_t ExtractYearFromDateDays(int32_t days) {
    const int64_t z = static_cast<int64_t>(days) + 719468LL;
    const int64_t era = (z >= 0 ? z : z - 146096LL) / 146097LL;
    const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
    const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    const uint64_t m = mp < 10ULL ? mp + 3ULL : mp - 9ULL;
    return y + (m <= 2ULL ? 1LL : 0LL);
}

TQEX_SEM_HD inline int64_t ExtractYearFromTimestampMicros(int64_t micros) {
    constexpr int64_t kMicrosPerDay = 86400000000LL;
    int64_t days = micros / kMicrosPerDay;
    if (micros < 0 && (micros % kMicrosPerDay) != 0) {
        --days;
    }
    return ExtractYearFromDateDays(static_cast<int32_t>(days));
}

TQEX_SEM_HD inline int64_t DateTruncStepMicros(int64_t micros, int64_t step) {
    // DuckDB +/-infinity TIMESTAMP sentinels are +/-INT64_MAX (+/-9223372036854775807LL);
    // also guard INT64_MIN defensively so floor division never overflows signed int64.
    if (micros == INT64_MAX || micros <= -INT64_MAX) {
        return micros;
    }
    int64_t q = micros / step;
    if (micros < 0 && (micros % step) != 0) {
        --q;
    }
    return q * step;
}

TQEX_SEM_HD inline int64_t DateTruncSecondMicros(int64_t micros) {
    return DateTruncStepMicros(micros, 1000000LL);
}

TQEX_SEM_HD inline int64_t DateTruncMinuteMicros(int64_t micros) {
    return DateTruncStepMicros(micros, 60000000LL);
}

TQEX_SEM_HD inline int64_t DateTruncHourMicros(int64_t micros) {
    return DateTruncStepMicros(micros, 3600000000LL);
}

TQEX_SEM_HD inline int32_t DateTruncDayDays(int64_t micros) {
    // DuckDB TIMESTAMP +/-infinity (+/-INT64_MAX) maps to DATE +/-infinity (+/-INT32_MAX).
    // Guard INT64_MIN defensively -> INT32_MIN.
    if (micros == INT64_MAX) return INT32_MAX;
    if (micros == -INT64_MAX) return -INT32_MAX;
    if (micros == INT64_MIN) return INT32_MIN;
    constexpr int64_t kMicrosPerDay = 86400000000LL;
    int64_t q = micros / kMicrosPerDay;
    if (micros < 0 && (micros % kMicrosPerDay) != 0) {
        --q;
    }
    return static_cast<int32_t>(q);
}

TQEX_SEM_HD inline int64_t ExtractMinuteFromTimestampMicros(int64_t micros) {
    constexpr int64_t kMicrosPerHour = 3600000000LL;
    constexpr int64_t kMicrosPerMinute = 60000000LL;
    int64_t rem = micros % kMicrosPerHour;
    if (rem < 0) rem += kMicrosPerHour;
    return rem / kMicrosPerMinute;
}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
TQEX_SEM_DEV inline void RecordOverflowFlag(uint32_t *d_err_flag, uint32_t code = 1u) {
    if (d_err_flag) {
        atomicMax(d_err_flag, code);
    }
}
#endif

} // namespace tqex_semantics
