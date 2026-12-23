// SPDX-License-Identifier: Apache-2.0
// Extended GPU Math, Decimal/Int Rounding, Temporal Classify, Interval Extract (ALL units),
// and Dynamic `ts +/- to_*(col)` Fusion (CUDA & AMD ROCm HIP portable).
#pragma once

#include "string/string_extended_ops_common.hpp"
#include "runtime/duckdb_semantics.hpp"

#include <cmath>
#include <math.h>

namespace tenzza::string::ext {
namespace r7_math_ext {

// Sub-op codes passed via `sep_len` for TENZZA_STR_DYN_MATH_EXT:
constexpr uint32_t kMathExtSinh = 1u;
constexpr uint32_t kMathExtCosh = 2u;
constexpr uint32_t kMathExtTanh = 3u;
constexpr uint32_t kMathExtAsinh = 4u;
constexpr uint32_t kMathExtAcosh = 5u;
constexpr uint32_t kMathExtAtanh = 6u;
constexpr uint32_t kMathExtCot = 7u;
constexpr uint32_t kMathExtEven = 8u;
constexpr uint32_t kMathExtGamma = 9u;
constexpr uint32_t kMathExtLgamma = 10u;
constexpr uint32_t kMathExtSignbit = 11u;
constexpr uint32_t kMathExtNextafter = 12u;
constexpr uint32_t kMathExtFdiv = 13u;
constexpr uint32_t kMathExtRoundFloatDyn = 14u;
constexpr uint32_t kMathExtFactorial = 15u;
constexpr uint32_t kMathExtGcd = 16u;
constexpr uint32_t kMathExtLcm = 17u;
constexpr uint32_t kMathExtRoundIntDyn = 18u;
constexpr uint32_t kMathExtSignAny = 19u;
constexpr uint32_t kMathExtDecFloor = 20u;
constexpr uint32_t kMathExtDecCeil = 21u;
constexpr uint32_t kMathExtDecTrunc = 22u;
constexpr uint32_t kMathExtDecRound = 23u;
constexpr uint32_t kMathExtTemporalIsFinite = 24u;
constexpr uint32_t kMathExtTemporalIsInf = 25u;
constexpr uint32_t kMathExtIntervalExtract = 26u;
constexpr uint32_t kMathExtTsAddDynInterval = 27u;

// Unit codes for kMathExtIntervalExtract (in h_sep_or_null[0]):
//   1=year, 2=month, 3=quarter, 4=decade, 5=century, 6=millennium, 7=day,
//   8=hour, 9=minute, 10=second, 11=millisecond, 12=microsecond, 13=nanosecond,
//   14=epoch(f64), 15=epoch_ms, 16=epoch_us, 17=epoch_ns
// Unit codes for kMathExtTsAddDynInterval (in h_sep_or_null[0], sign in h_sep_or_null[1]):
//   1=years, 2=months, 3=quarters, 4=weeks, 5=days, 6=hours, 7=minutes,
//   8=seconds(f64/int), 9=milliseconds(f64/int), 10=microseconds(int)
//   h_sep_or_null[1]: 0=add, 1=sub; h_sep_or_null[2]: 0=TS_US, 1=DATE_TO_TS_US

__device__ __forceinline__ int64_t Pow10I64Dev(uint32_t p) {
    int64_t v = 1LL;
    for (uint32_t i = 0u; i < p; ++i) v *= 10LL;
    return v;
}

__device__ __forceinline__ __int128 LoadI128Dev(const TenzzaI128 &v) {
    return (static_cast<__int128>(v.hi) << 64u) | static_cast<unsigned __int128>(v.lo);
}

__device__ __forceinline__ TenzzaI128 StoreI128Dev(__int128 v) {
    return TenzzaI128{static_cast<uint64_t>(v), static_cast<int64_t>(v >> 64u)};
}

__device__ __forceinline__ __int128 Pow10I128Dev(uint32_t p) {
    __int128 v = 1;
    for (uint32_t i = 0u; i < p; ++i) v *= 10;
    return v;
}

__device__ __forceinline__ void UnpackIntervalDev(const TenzzaI128 &bits, int64_t &months,
                                                  int64_t &days, int64_t &micros) {
    const int64_t upper = static_cast<int64_t>(static_cast<uint64_t>(bits.hi) >> 32u);
    months = bits.hi < 0 ? (upper - 4294967296LL) : upper;
    days = static_cast<int64_t>(static_cast<uint32_t>(bits.hi)) - 2147483648LL;
    micros = static_cast<int64_t>(bits.lo ^ (1ULL << 63u));
}

__device__ __forceinline__ bool AddMonthsToTsDev(int64_t ts_us, int64_t add_months, int64_t &out_us) {
    constexpr int64_t kInf = INT64_MAX;
    constexpr int64_t kNInf = -INT64_MAX;
    if (ts_us == kInf || ts_us == kNInf || ts_us == INT64_MIN) {
        out_us = ts_us;
        return true;
    }
    int64_t days = ts_us / 86400000000LL;
    int64_t time_us = ts_us % 86400000000LL;
    if (time_us < 0LL) { --days; time_us += 86400000000LL; }
    // Civil from days (Howard Hinnant)
    const int64_t z = days + 719468LL;
    const int64_t era = (z >= 0LL ? z : z - 146096LL) / 146097LL;
    const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
    const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    int64_t d = static_cast<int64_t>(doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL);
    int64_t m = static_cast<int64_t>(mp + (mp < 10ULL ? 3ULL : static_cast<uint64_t>(-9LL)));
    if (m <= 2LL) ++y;

    const int64_t total_m = (m - 1LL) + add_months;
    int64_t dy = total_m / 12LL;
    int64_t nm = total_m % 12LL;
    if (nm < 0LL) { nm += 12LL; --dy; }
    const int64_t ny = y + dy;
    ++nm; // 1..12
    const bool leap = (ny % 4LL == 0LL && ny % 100LL != 0LL) || (ny % 400LL == 0LL);
    static constexpr uint8_t kDim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const int64_t max_d = (nm == 2LL && leap) ? 29LL : static_cast<int64_t>(kDim[nm - 1]);
    if (d > max_d) d = max_d;

    const int64_t yr = ny - (nm <= 2LL ? 1LL : 0LL);
    const int64_t nera = (yr >= 0LL ? yr : yr - 399LL) / 400LL;
    const uint64_t nyoe = static_cast<uint64_t>(yr - nera * 400LL);
    const uint64_t ndoy = (153ULL * static_cast<uint64_t>(nm + (nm > 2LL ? -3LL : 9LL)) + 2ULL) / 5ULL +
                          static_cast<uint64_t>(d) - 1ULL;
    const uint64_t ndoe = nyoe * 365ULL + nyoe / 4ULL - nyoe / 100ULL + ndoy;
    const int64_t ndays = nera * 146097LL + static_cast<int64_t>(ndoe) - 719468LL;
    if (ndays > kInf / 86400000000LL || ndays < kNInf / 86400000000LL) return false;
    out_us = ndays * 86400000000LL + time_us;
    return true;
}

__global__ void MathExtUnaryKernel(const void *src0, const uint64_t *v0, uint64_t r0, uint8_t dt0,
                                   uint32_t subop, int32_t p0, int32_t p1,
                                   const uint64_t *d_fb, uint64_t row_count,
                                   void *dst, uint64_t *dst_valid, uint32_t *d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint64_t sr = (r0 == 1ULL) ? 0ULL : row;
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            if (!active || src0 == nullptr || !tenzza::runtime::prim::BitmaskRowValid(v0, sr)) {
                l_null = 1u;
            } else {
                vf = 1u;
                if (subop >= kMathExtSinh && subop <= kMathExtLgamma) {
                    const double x = static_cast<const double *>(src0)[sr];
                    double res = 0.0;
                    switch (subop) {
                    case kMathExtSinh: res = sinh(x); break;
                    case kMathExtCosh: res = cosh(x); break;
                    case kMathExtTanh: res = tanh(x); break;
                    case kMathExtAsinh: res = asinh(x); break;
                    case kMathExtAcosh: res = acosh(x); break;
                    case kMathExtAtanh:
                        if (x < -1.0 || x > 1.0) { l_err |= kDynFlagRangeErr; }
                        else if (x == -1.0 || x == 1.0) { res = INFINITY; }
                        else { res = atanh(x); }
                        break;
                    case kMathExtCot:
                        if (isnan(x)) { res = x; }
                        else if (!isfinite(x) || x == 0.0) { l_err |= kDynFlagRangeErr; }
                        else { res = 1.0 / tan(x); }
                        break;
                    case kMathExtEven: {
                        double v = (x >= 0.0) ? ceil(x) : -ceil(-x);
                        if (floor(v / 2.0) * 2.0 != v) v += (x >= 0.0) ? 1.0 : -1.0;
                        res = v;
                        break;
                    }
                    case kMathExtGamma:
                        if (x == 0.0) { l_err |= kDynFlagRangeErr; }
                        else { res = tgamma(x); }
                        break;
                    case kMathExtLgamma:
                        if (x == 0.0) { l_err |= kDynFlagRangeErr; }
                        else { res = lgamma(x); }
                        break;
                    default: break;
                    }
                    static_cast<double *>(dst)[row] = res;
                } else if (subop == kMathExtSignbit) {
                    bool sb = false;
                    if (dt0 == TENZZA_DTYPE_F32) sb = signbit(static_cast<const float *>(src0)[sr]) != 0;
                    else sb = signbit(static_cast<const double *>(src0)[sr]) != 0;
                    static_cast<uint8_t *>(dst)[row] = sb ? 1u : 0u;
                } else if (subop == kMathExtFactorial) {
                    const int64_t n =
                        (dt0 == TENZZA_DTYPE_I32)
                            ? static_cast<int64_t>(static_cast<const int32_t *>(src0)[sr])
                            : static_cast<const int64_t *>(src0)[sr];
                    if (n > 33LL) {
                        l_err |= kDynFlagRangeErr;
                        static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{0ULL, 0LL};
                    } else {
                        __int128 acc = 1;
                        for (int64_t k = 2LL; k <= n; ++k) acc *= static_cast<__int128>(k);
                        static_cast<TenzzaI128 *>(dst)[row] = StoreI128Dev(acc);
                    }
                } else if (subop == kMathExtSignAny) {
                    int8_t sgn = 0;
                    switch (dt0) {
                    case TENZZA_DTYPE_I8: { const int8_t v = static_cast<const int8_t *>(src0)[sr]; sgn = (v > 0) - (v < 0); break; }
                    case TENZZA_DTYPE_I16: { const int16_t v = static_cast<const int16_t *>(src0)[sr]; sgn = (v > 0) - (v < 0); break; }
                    case TENZZA_DTYPE_I32: { const int32_t v = static_cast<const int32_t *>(src0)[sr]; sgn = (v > 0) - (v < 0); break; }
                    case TENZZA_DTYPE_I64: { const int64_t v = static_cast<const int64_t *>(src0)[sr]; sgn = (v > 0) - (v < 0); break; }
                    case TENZZA_DTYPE_U8: { const uint8_t v = static_cast<const uint8_t *>(src0)[sr]; sgn = (v > 0u) ? 1 : 0; break; }
                    case TENZZA_DTYPE_U16: { const uint16_t v = static_cast<const uint16_t *>(src0)[sr]; sgn = (v > 0u) ? 1 : 0; break; }
                    case TENZZA_DTYPE_U32: { const uint32_t v = static_cast<const uint32_t *>(src0)[sr]; sgn = (v > 0u) ? 1 : 0; break; }
                    case TENZZA_DTYPE_U64: { const uint64_t v = static_cast<const uint64_t *>(src0)[sr]; sgn = (v > 0ULL) ? 1 : 0; break; }
                    case TENZZA_DTYPE_F32: {
                        const float v = static_cast<const float *>(src0)[sr];
                        sgn = (v == 0.0f || isnan(v)) ? 0 : ((v > 0.0f) ? 1 : -1);
                        break;
                    }
                    case TENZZA_DTYPE_F64: {
                        const double v = static_cast<const double *>(src0)[sr];
                        sgn = (v == 0.0 || isnan(v)) ? 0 : ((v > 0.0) ? 1 : -1);
                        break;
                    }
                    case TENZZA_DTYPE_I128: {
                        const TenzzaI128 v = static_cast<const TenzzaI128 *>(src0)[sr];
                        if (p0 != 0) { // BIASED_U128
                            const uint64_t hi = static_cast<uint64_t>(v.hi) ^ (1ULL << 63u);
                            sgn = (hi != 0ULL || v.lo != 0ULL) ? 1 : 0;
                        } else {
                            sgn = (v.hi < 0) ? -1 : ((v.hi > 0 || v.lo != 0ULL) ? 1 : 0);
                        }
                        break;
                    }
                    default: break;
                    }
                    static_cast<int8_t *>(dst)[row] = sgn;
                } else if (subop >= kMathExtDecFloor && subop <= kMathExtDecRound) {
                    // p0 = source scale (0..38), p1 = round_digits (only for DecRound; 0 for 1-arg)
                    const uint32_t sc = static_cast<uint32_t>(p0);
                    if (dt0 == TENZZA_DTYPE_I64) {
                        const int64_t x = static_cast<const int64_t *>(src0)[sr];
                        int64_t res = x;
                        if (subop == kMathExtDecFloor && sc > 0u) {
                            const int64_t p10 = Pow10I64Dev(sc);
                            res = (x < 0LL) ? (((x + 1LL) / p10) - 1LL) : (x / p10);
                        } else if (subop == kMathExtDecCeil && sc > 0u) {
                            const int64_t p10 = Pow10I64Dev(sc);
                            res = (x <= 0LL) ? (x / p10) : (((x - 1LL) / p10) + 1LL);
                        } else if (subop == kMathExtDecTrunc && sc > 0u) {
                            res = x / Pow10I64Dev(sc);
                        } else if (subop == kMathExtDecRound) {
                            if (p1 < 0) {
                                const int32_t shift_div = -p1 + static_cast<int32_t>(sc);
                                if (shift_div > 18) {
                                    res = 0LL;
                                } else {
                                    const int64_t dp = Pow10I64Dev(static_cast<uint32_t>(shift_div));
                                    const int64_t mp = Pow10I64Dev(static_cast<uint32_t>(-p1));
                                    const int64_t add = dp / 2LL;
                                    const int64_t adj = (x < 0LL) ? (x - add) : (x + add);
                                    res = (adj / dp) * mp;
                                }
                            } else if (p1 < static_cast<int32_t>(sc)) {
                                const int64_t p10 = Pow10I64Dev(sc - static_cast<uint32_t>(p1));
                                const int64_t add = p10 / 2LL;
                                const int64_t adj = (x < 0LL) ? (x - add) : (x + add);
                                res = adj / p10;
                            }
                        }
                        static_cast<int64_t *>(dst)[row] = res;
                    } else {
                        const __int128 x = LoadI128Dev(static_cast<const TenzzaI128 *>(src0)[sr]);
                        __int128 res = x;
                        if (subop == kMathExtDecFloor && sc > 0u) {
                            const __int128 p10 = Pow10I128Dev(sc);
                            res = (x < 0) ? (((x + 1) / p10) - 1) : (x / p10);
                        } else if (subop == kMathExtDecCeil && sc > 0u) {
                            const __int128 p10 = Pow10I128Dev(sc);
                            res = (x <= 0) ? (x / p10) : (((x - 1) / p10) + 1);
                        } else if (subop == kMathExtDecTrunc && sc > 0u) {
                            res = x / Pow10I128Dev(sc);
                        } else if (subop == kMathExtDecRound) {
                            if (p1 < 0) {
                                const int32_t shift_div = -p1 + static_cast<int32_t>(sc);
                                if (shift_div > 38) {
                                    res = 0;
                                } else {
                                    const __int128 dp = Pow10I128Dev(static_cast<uint32_t>(shift_div));
                                    const __int128 mp = Pow10I128Dev(static_cast<uint32_t>(-p1));
                                    const __int128 add = dp / 2;
                                    const __int128 adj = (x < 0) ? (x - add) : (x + add);
                                    res = (adj / dp) * mp;
                                }
                            } else if (p1 < static_cast<int32_t>(sc)) {
                                const __int128 p10 = Pow10I128Dev(sc - static_cast<uint32_t>(p1));
                                const __int128 add = p10 / 2;
                                const __int128 adj = (x < 0) ? (x - add) : (x + add);
                                res = adj / p10;
                            }
                        }
                        static_cast<TenzzaI128 *>(dst)[row] = StoreI128Dev(res);
                    }
                } else if (subop == kMathExtTemporalIsFinite || subop == kMathExtTemporalIsInf) {
                    bool is_inf = false;
                    if (dt0 == TENZZA_DTYPE_I32) {
                        const int32_t d = static_cast<const int32_t *>(src0)[sr];
                        is_inf = (d == INT32_MAX || d == -INT32_MAX || d == INT32_MIN);
                    } else {
                        const int64_t ts = static_cast<const int64_t *>(src0)[sr];
                        is_inf = (ts == INT64_MAX || ts == -INT64_MAX || ts == INT64_MIN);
                    }
                    const bool ans = (subop == kMathExtTemporalIsInf) ? is_inf : !is_inf;
                    static_cast<uint8_t *>(dst)[row] = ans ? 1u : 0u;
                } else if (subop == kMathExtIntervalExtract) {
                    int64_t months = 0LL, days = 0LL, micros = 0LL;
                    UnpackIntervalDev(static_cast<const TenzzaI128 *>(src0)[sr], months, days, micros);
                    const int32_t unit = p0;
                    if (unit == 14) { // epoch (DOUBLE)
                        const int64_t iy = months / 12LL;
                        const int64_t id = 365LL * iy + 30LL * (months % 12LL) + days;
                        const int64_t ie = id * 86400LL + iy * (86400LL / 4LL);
                        static_cast<double *>(dst)[row] =
                            static_cast<double>(ie) + static_cast<double>(micros) / 1000000.0;
                    } else {
                        int64_t out = 0LL;
                        switch (unit) {
                        case 1: out = months / 12LL; break;
                        case 2: out = months % 12LL; break;
                        case 3: out = (months % 12LL) / 3LL + 1LL; break;
                        case 4: out = months / 120LL; break;
                        case 5: out = months / 1200LL; break;
                        case 6: out = months / 12000LL; break;
                        case 7: out = days; break;
                        case 8: out = micros / 3600000000LL; break;
                        case 9: out = (micros % 3600000000LL) / 60000000LL; break;
                        case 10: out = (micros % 60000000LL) / 1000000LL; break;
                        case 11: out = (micros % 60000000LL) / 1000LL; break;
                        case 12: out = micros % 60000000LL; break;
                        case 13: out = (micros % 60000000LL) * 1000LL; break;
                        case 15: out = months * 2592000000LL + days * 86400000LL + (micros / 1000LL); break;
                        case 16: out = months * 2592000000000LL + days * 86400000000LL + micros; break;
                        case 17: {
                            const int64_t tot_us = months * 2592000000000LL + days * 86400000000LL + micros;
                            if (tot_us > INT64_MAX / 1000LL || tot_us < INT64_MIN / 1000LL) {
                                l_err |= kDynFlagRangeErr;
                            } else {
                                out = tot_us * 1000LL;
                            }
                            break;
                        }
                        default: break;
                        }
                        static_cast<int64_t *>(dst)[row] = out;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__device__ __forceinline__ int64_t GcdI64Dev(int64_t a, int64_t b, bool &ovf) {
    if ((a == INT64_MIN && b == -1LL) || (a == -1LL && b == INT64_MIN)) return 1LL;
    while (true) {
        if (a == 0LL) {
            if (b == INT64_MIN) { ovf = true; return 0LL; }
            return b < 0LL ? -b : b;
        }
        b %= a;
        if (b == 0LL) {
            if (a == INT64_MIN) { ovf = true; return 0LL; }
            return a < 0LL ? -a : a;
        }
        a %= b;
    }
}

__global__ void MathExtBinaryKernel(const void *src0, const uint64_t *v0, uint64_t r0, uint8_t dt0,
                                    const void *src1, const uint64_t *v1, uint64_t r1, uint8_t dt1,
                                    uint32_t subop, int32_t p0, int32_t p1, int32_t p2,
                                    const uint64_t *d_fb, uint64_t row_count,
                                    void *dst, uint64_t *dst_valid, uint32_t *d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint64_t s0 = (r0 == 1ULL) ? 0ULL : row;
            const uint64_t s1 = (r1 == 1ULL) ? 0ULL : row;
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            if (!active || !src0 || !src1 ||
                !tenzza::runtime::prim::BitmaskRowValid(v0, s0) ||
                !tenzza::runtime::prim::BitmaskRowValid(v1, s1)) {
                l_null = 1u;
            } else {
                vf = 1u;
                if (subop == kMathExtNextafter) {
                    if (dt0 == TENZZA_DTYPE_F32) {
                        static_cast<float *>(dst)[row] = nextafterf(
                            static_cast<const float *>(src0)[s0],
                            static_cast<const float *>(src1)[s1]);
                    } else {
                        static_cast<double *>(dst)[row] = nextafter(
                            static_cast<const double *>(src0)[s0],
                            static_cast<const double *>(src1)[s1]);
                    }
                } else if (subop == kMathExtFdiv) {
                    const double a = static_cast<const double *>(src0)[s0];
                    const double b = static_cast<const double *>(src1)[s1];
                    static_cast<double *>(dst)[row] = floor(a / b);
                } else if (subop == kMathExtRoundFloatDyn) {
                    const int32_t prec = static_cast<const int32_t *>(src1)[s1];
                    if (dt0 == TENZZA_DTYPE_F32) {
                        const float x = static_cast<const float *>(src0)[s0];
                        double rv;
                        if (prec < 0) {
                            const double mod = pow(10.0, -static_cast<double>(prec));
                            rv = round(static_cast<double>(x) / mod) * mod;
                            if (!isfinite(rv)) rv = 0.0;
                        } else {
                            const double mod = pow(10.0, static_cast<double>(prec));
                            rv = round(static_cast<double>(x) * mod) / mod;
                            if (!isfinite(rv)) rv = static_cast<double>(x);
                        }
                        static_cast<float *>(dst)[row] = static_cast<float>(rv);
                    } else {
                        const double x = static_cast<const double *>(src0)[s0];
                        double rv;
                        if (prec < 0) {
                            const double mod = pow(10.0, -static_cast<double>(prec));
                            rv = round(x / mod) * mod;
                            if (!isfinite(rv)) rv = 0.0;
                        } else {
                            const double mod = pow(10.0, static_cast<double>(prec));
                            rv = round(x * mod) / mod;
                            if (!isfinite(rv)) rv = x;
                        }
                        static_cast<double *>(dst)[row] = rv;
                    }
                } else if (subop == kMathExtGcd || subop == kMathExtLcm) {
                    const int64_t a = static_cast<const int64_t *>(src0)[s0];
                    const int64_t b = static_cast<const int64_t *>(src1)[s1];
                    bool ovf = false;
                    if (subop == kMathExtGcd) {
                        static_cast<int64_t *>(dst)[row] = GcdI64Dev(a, b, ovf);
                    } else {
                        if (a == 0LL || b == 0LL) {
                            static_cast<int64_t *>(dst)[row] = 0LL;
                        } else {
                            const int64_t g = GcdI64Dev(a, b, ovf);
                            const __int128 prod = static_cast<__int128>(a) *
                                                  static_cast<__int128>(b / g);
                            const __int128 ap = (prod < 0) ? -prod : prod;
                            if (ovf || ap > static_cast<__int128>(INT64_MAX)) {
                                ovf = true;
                                static_cast<int64_t *>(dst)[row] = 0LL;
                            } else {
                                static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(ap);
                            }
                        }
                    }
                    if (ovf) l_err |= kDynFlagRangeErr;
                } else if (subop == kMathExtRoundIntDyn) {
                    const int32_t prec = static_cast<const int32_t *>(src1)[s1];
                    int64_t x = 0LL;
                    switch (dt0) {
                    case TENZZA_DTYPE_I8: x = static_cast<const int8_t *>(src0)[s0]; break;
                    case TENZZA_DTYPE_I16: x = static_cast<const int16_t *>(src0)[s0]; break;
                    case TENZZA_DTYPE_I32: x = static_cast<const int32_t *>(src0)[s0]; break;
                    default: x = static_cast<const int64_t *>(src0)[s0]; break;
                    }
                    int64_t out = x;
                    if (prec < 0) {
                        if (prec <= -19) {
                            out = 0LL;
                        } else {
                            const int64_t p10 = Pow10I64Dev(static_cast<uint32_t>(-prec));
                            const int64_t add = (x < 0LL) ? -(p10 / 2LL) : (p10 / 2LL);
                            out = ((x + add) / p10) * p10;
                        }
                    }
                    switch (dt0) {
                    case TENZZA_DTYPE_I8: static_cast<int8_t *>(dst)[row] = static_cast<int8_t>(out); break;
                    case TENZZA_DTYPE_I16: static_cast<int16_t *>(dst)[row] = static_cast<int16_t>(out); break;
                    case TENZZA_DTYPE_I32: static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(out); break;
                    default: static_cast<int64_t *>(dst)[row] = out; break;
                    }
                } else if (subop == kMathExtTsAddDynInterval) {
                    // p0 = unit (1..10), p1 = is_sub (0/1), p2 = lhs_is_date (0/1)
                    int64_t ts_us = 0LL;
                    if (p2 != 0) {
                        const int32_t d = static_cast<const int32_t *>(src0)[s0];
                        if (d == INT32_MAX) ts_us = INT64_MAX;
                        else if (d == -INT32_MAX) ts_us = -INT64_MAX;
                        else ts_us = static_cast<int64_t>(d) * 86400000000LL;
                    } else {
                        ts_us = static_cast<const int64_t *>(src0)[s0];
                    }
                    const int64_t sgn = (p1 != 0) ? -1LL : 1LL;
                    int64_t out_us = ts_us;
                    if (ts_us != INT64_MAX && ts_us != -INT64_MAX && ts_us != INT64_MIN) {
                        if (p0 == 1 || p0 == 2 || p0 == 3) {
                            int64_t n = 0LL;
                            if (dt1 == TENZZA_DTYPE_I32) n = static_cast<const int32_t *>(src1)[s1];
                            else n = static_cast<const int64_t *>(src1)[s1];
                            const int64_t mult = (p0 == 1) ? 12LL : ((p0 == 3) ? 3LL : 1LL);
                            if (!AddMonthsToTsDev(ts_us, sgn * n * mult, out_us)) {
                                l_err |= kDynFlagRangeErr;
                            }
                        } else {
                            int64_t delta_us = 0LL;
                            if (dt1 == TENZZA_DTYPE_F64) {
                                const double dv = static_cast<const double *>(src1)[s1];
                                if (!isfinite(dv)) {
                                    l_err |= kDynFlagRangeErr;
                                } else {
                                    const double scale = (p0 == 8) ? 1000000.0 : ((p0 == 9) ? 1000.0 : 1.0);
                                    const double us_d = dv * scale;
                                    if (us_d > 9e18 || us_d < -9e18) l_err |= kDynFlagRangeErr;
                                    else delta_us = static_cast<int64_t>(llrint(us_d));
                                }
                            } else {
                                int64_t n = 0LL;
                                if (dt1 == TENZZA_DTYPE_I32) n = static_cast<const int32_t *>(src1)[s1];
                                else n = static_cast<const int64_t *>(src1)[s1];
                                int64_t mult = 1LL;
                                if (p0 == 4) mult = 7LL * 86400000000LL;
                                else if (p0 == 5) mult = 86400000000LL;
                                else if (p0 == 6) mult = 3600000000LL;
                                else if (p0 == 7) mult = 60000000LL;
                                else if (p0 == 8) mult = 1000000LL;
                                else if (p0 == 9) mult = 1000LL;
                                const __int128 prod = static_cast<__int128>(n) * static_cast<__int128>(mult);
                                if (prod > static_cast<__int128>(INT64_MAX) ||
                                    prod < static_cast<__int128>(INT64_MIN)) {
                                    l_err |= kDynFlagRangeErr;
                                } else {
                                    delta_us = static_cast<int64_t>(prod);
                                }
                            }
                            const __int128 sum = static_cast<__int128>(ts_us) +
                                                 static_cast<__int128>(sgn) * static_cast<__int128>(delta_us);
                            if (sum >= static_cast<__int128>(INT64_MAX) ||
                                sum <= static_cast<__int128>(-INT64_MAX)) {
                                l_err |= kDynFlagRangeErr;
                            } else {
                                out_us = static_cast<int64_t>(sum);
                            }
                        }
                    }
                    static_cast<int64_t *>(dst)[row] = out_us;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

inline int32_t EvalMathExtOpsHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                  const char *h_sep_or_null, uint32_t sep_len,
                                  uint8_t sep_is_null, TenzzaColumnView *dst_out,
                                  int32_t device_id) {
    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    const uint32_t subop = sep_len;
    const bool is_binary = (subop == kMathExtNextafter || subop == kMathExtFdiv ||
                            subop == kMathExtRoundFloatDyn || subop == kMathExtGcd ||
                            subop == kMathExtLcm || subop == kMathExtRoundIntDyn ||
                            subop == kMathExtTsAddDynInterval);
    if ((is_binary && op_in != 2u) || (!is_binary && op_in != 1u)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const TenzzaColumnView &in0 = inputs[0];
    if (in0.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_STRING_ERR_INVALID_ARG;
    if (is_binary && inputs[1].storage_kind != TENZZA_STORAGE_FLAT) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    int32_t p0 = 0, p1 = 0, p2 = 0;
    if (h_sep_or_null != nullptr) {
        p0 = static_cast<int32_t>(static_cast<unsigned char>(h_sep_or_null[0]));
        if (subop == kMathExtDecRound) {
            p1 = static_cast<int32_t>(static_cast<signed char>(h_sep_or_null[1]));
        } else {
            p1 = static_cast<int32_t>(static_cast<unsigned char>(h_sep_or_null[1]));
            p2 = static_cast<int32_t>(static_cast<unsigned char>(h_sep_or_null[2]));
        }
    }

    int32_t out_dt = TENZZA_DTYPE_F64;
    size_t elem_sz = sizeof(double);
    if (subop == kMathExtSignbit || subop == kMathExtTemporalIsFinite ||
        subop == kMathExtTemporalIsInf) {
        out_dt = TENZZA_DTYPE_BOOL; elem_sz = sizeof(uint8_t);
    } else if (subop == kMathExtSignAny) {
        out_dt = TENZZA_DTYPE_I8; elem_sz = sizeof(int8_t);
    } else if (subop == kMathExtFactorial) {
        out_dt = TENZZA_DTYPE_I128; elem_sz = sizeof(TenzzaI128);
    } else if (subop == kMathExtGcd || subop == kMathExtLcm ||
               subop == kMathExtTsAddDynInterval) {
        out_dt = TENZZA_DTYPE_I64; elem_sz = sizeof(int64_t);
    } else if (subop == kMathExtIntervalExtract) {
        out_dt = (p0 == 14) ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64;
        elem_sz = sizeof(int64_t);
    } else if (subop == kMathExtNextafter || subop == kMathExtRoundFloatDyn ||
               subop == kMathExtRoundIntDyn ||
               (subop >= kMathExtDecFloor && subop <= kMathExtDecRound)) {
        out_dt = in0.dtype;
        switch (out_dt) {
        case TENZZA_DTYPE_I8: elem_sz = 1u; break;
        case TENZZA_DTYPE_I16: elem_sz = 2u; break;
        case TENZZA_DTYPE_I32: case TENZZA_DTYPE_F32: elem_sz = 4u; break;
        case TENZZA_DTYPE_I128: elem_sz = 16u; break;
        default: elem_sz = 8u; break;
        }
    }

    ResetOutView(dst_out, out_dt);
    uint64_t nrows = in0.row_count;
    if (is_binary && inputs[1].row_count > nrows) nrows = inputs[1].row_count;
    if (has_fv && fr > nrows) nrows = fr;
    if (in0.row_count == 0ULL || (is_binary && inputs[1].row_count == 0ULL) || nrows == 0ULL) {
        return TENZZA_STRING_OK;
    }

    ScopedDeviceBuf b_data(device_id), b_valid(device_id);
    if (!b_data.Alloc(nrows * elem_sz) || !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    if (!is_binary) {
        MathExtUnaryKernel<<<grid, kBlockThreads, 0, stream>>>(
            in0.d_data, in0.d_valid_bits, in0.row_count, static_cast<uint8_t>(in0.dtype),
            subop, p0, p1, d_fb, nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta->flags);
    } else {
        const TenzzaColumnView &in1 = inputs[1];
        MathExtBinaryKernel<<<grid, kBlockThreads, 0, stream>>>(
            in0.d_data, in0.d_valid_bits, in0.row_count, static_cast<uint8_t>(in0.dtype),
            in1.d_data, in1.d_valid_bits, in1.row_count, static_cast<uint8_t>(in1.dtype),
            subop, p0, p1, p2, d_fb, nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta->flags);
    }
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kDynFlagRangeErr) != 0u) {
        dst_out->has_nulls = 2u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    dst_out->d_data = b_data.Release();
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    return TENZZA_STRING_OK;
}

} // namespace r7_math_ext
} // namespace tenzza::string::ext
