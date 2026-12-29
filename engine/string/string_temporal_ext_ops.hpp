// SPDX-License-Identifier: Apache-2.0
// Dynamic temporal unit changes are licensed under LicenseRef-MITNAR-1.0.
// Calendar interval arithmetic changes are licensed under LicenseRef-MITNAR-1.0.
// Interval multiplication changes are licensed under LicenseRef-MITNAR-1.0.
// The temporal handling and synchronization changes are licensed under LicenseRef-MITNAR-1.0.
// Extended GPU Temporal Operators (TENZZA_STR_DYN_TEMPORAL_EXT = 78):
//   1. AGE(ts1, ts2) -> INTERVAL
//   2. MAKE_TIME(h, m, s_f64) -> TIME
//   3. MAKE_TIMESTAMP_NS(ns) -> TIMESTAMP_NS
//   4. MAKE_TIMESTAMPTZ(y, m, d, H, M, S_f64, fixed_tz_off_min) -> TIMESTAMPTZ
//   5. TO_{YEARS,MONTHS,QUARTERS,WEEKS,DAYS,HOURS,MINUTES,SECONDS,MS,US}(col) -> INTERVAL
//   6. (DATE | TIMESTAMP | TIMESTAMPTZ) +/- INTERVAL_col -> TIMESTAMP | DATE | TIMESTAMPTZ
//   7. EXTRACT / DATE_PART on TIME
//   8. EXTRACT / DATE_PART on TIMESTAMP_S / TIMESTAMP_MS / TIMESTAMP_NS
//   9. DATE_DIFF / DATE_SUB on TIME
//  10. DATE_DIFF / DATE_SUB on TIMESTAMP_S / TIMESTAMP_MS / TIMESTAMP_NS / TIMESTAMPTZ
//  11. BIGINT * INTERVAL, INTERVAL * DOUBLE -> INTERVAL
//  12. DATE/TIMESTAMP +/- packed INTERVAL or unit constructor -> TIMESTAMP
//  13. Dynamic-unit DATE_PART(unit_col, DATE|TIMESTAMP) -> BIGINT
//  14. Dynamic-unit DATE_DIFF(unit_col, DATE|TIMESTAMP, DATE|TIMESTAMP) -> BIGINT
//  15. Dynamic-unit DATE_SUB(unit_col, DATE|TIMESTAMP, DATE|TIMESTAMP) -> BIGINT
// Portable NVIDIA CUDA & AMD ROCm HIP.
#pragma once

#include "common/try_evaluation.hpp"
#include "string/string_extended_ops_common.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "common/semantics/interval_add.hpp"
#include "common/semantics/interval_scale.hpp"
#include "common/semantics/datetime_calendar.hpp"

#include <cmath>

namespace tenzza::string::ext {
namespace r8_temporal {

constexpr uint32_t kTempOpAge = 1u;
constexpr uint32_t kTempOpMakeTime = 2u;
constexpr uint32_t kTempOpMakeTsNs = 3u;
constexpr uint32_t kTempOpMakeTstz6 = 4u;
constexpr uint32_t kTempOpToInterval = 5u;
constexpr uint32_t kTempOpAddIntervalCol = 6u;
constexpr uint32_t kTempOpExtractTime = 7u;
constexpr uint32_t kTempOpExtractTsRes = 8u;
constexpr uint32_t kTempOpDateDiffTime = 9u;
constexpr uint32_t kTempOpDateDiffTsRes = 10u;

// Fixed-width temporal outputs do not need a variable-length byte count.
// Use the same scratch space for a single ordered execution diagnostic.
struct TemporalExtMeta {
    uint32_t any_null;
    unsigned long long first_error;
};
static_assert(sizeof(TemporalExtMeta) <= sizeof(DynStringMeasureMeta), "temporal scratch size");

__device__ __forceinline__ TenzzaI128 PackIntervalR8Dev(int32_t months, int32_t days, int64_t micros) {
    const uint64_t hi_u =
        (static_cast<uint64_t>(static_cast<int64_t>(months)) << 32u) |
        static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int64_t>(days) + 2147483648LL));
    TenzzaI128 out{};
    out.hi = static_cast<int64_t>(hi_u);
    out.lo = static_cast<uint64_t>(micros) ^ (1ULL << 63u);
    return out;
}

__device__ __forceinline__ void UnpackIntervalR8Dev(const TenzzaI128 &bits, int64_t &months,
                                                    int64_t &days, int64_t &micros) {
    const int64_t upper = static_cast<int64_t>(static_cast<uint64_t>(bits.hi) >> 32u);
    months = bits.hi < 0 ? (upper - 4294967296LL) : upper;
    days = static_cast<int64_t>(static_cast<uint32_t>(bits.hi)) - 2147483648LL;
    micros = static_cast<int64_t>(bits.lo ^ (1ULL << 63u));
}

__device__ __forceinline__ bool IsLeapYearR8Dev(int32_t y) {
    return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

__device__ __forceinline__ int32_t DaysInMonthR8Dev(int32_t y, int32_t m) {
    static constexpr uint8_t kDim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m < 1 || m > 12) return 0;
    return (m == 2 && IsLeapYearR8Dev(y)) ? 29 : static_cast<int32_t>(kDim[m - 1]);
}

__device__ __forceinline__ void DaysToCivilR8Dev(int64_t days, int32_t &y, int32_t &m, int32_t &d) {
    const int64_t z = days + 719468LL;
    const int64_t era = (z >= 0LL ? z : z - 146096LL) / 146097LL;
    const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
    const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    int64_t yr = static_cast<int64_t>(yoe) + era * 400LL;
    const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    const int64_t dd = static_cast<int64_t>(doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL);
    const int64_t mm = static_cast<int64_t>(mp + (mp < 10ULL ? 3ULL : static_cast<uint64_t>(-9LL)));
    if (mm <= 2LL) ++yr;
    y = static_cast<int32_t>(yr);
    m = static_cast<int32_t>(mm);
    d = static_cast<int32_t>(dd);
}

__device__ __forceinline__ int64_t CivilToDaysR8Dev(int32_t y, int32_t m, int32_t d) {
    const int64_t yr = static_cast<int64_t>(y) - (m <= 2 ? 1 : 0);
    const int64_t era = (yr >= 0LL ? yr : yr - 399LL) / 400LL;
    const uint64_t yoe = static_cast<uint64_t>(yr - era * 400LL);
    const uint64_t doy = (153ULL * static_cast<uint64_t>(m + (m > 2 ? -3 : 9)) + 2ULL) / 5ULL +
                         static_cast<uint64_t>(d) - 1ULL;
    const uint64_t doe = yoe * 365ULL + yoe / 4ULL - yoe / 100ULL + doy;
    return era * 146097LL + static_cast<int64_t>(doe) - 719468LL;
}

__device__ __forceinline__ bool TsUsFiniteDev(int64_t ts) {
    return ts != INT64_MAX && ts != -INT64_MAX && ts != INT64_MIN;
}

__device__ __forceinline__ void TsUsToComponentsDev(int64_t ts_us, int32_t &y, int32_t &mo,
                                                    int32_t &d, int32_t &h, int32_t &mi,
                                                    int32_t &s, int32_t &us) {
    int64_t days = ts_us / 86400000000LL;
    int64_t rem = ts_us % 86400000000LL;
    if (rem < 0LL) { --days; rem += 86400000000LL; }
    DaysToCivilR8Dev(days, y, mo, d);
    h = static_cast<int32_t>(rem / 3600000000LL);
    rem %= 3600000000LL;
    mi = static_cast<int32_t>(rem / 60000000LL);
    rem %= 60000000LL;
    s = static_cast<int32_t>(rem / 1000000LL);
    us = static_cast<int32_t>(rem % 1000000LL);
}

// Exact DuckDB Interval::GetAge(ts1, ts2)
__device__ __forceinline__ bool ComputeAgeDev(int64_t ts1, int64_t ts2, TenzzaI128 &out_iv) {
    if (!TsUsFiniteDev(ts1) || !TsUsFiniteDev(ts2)) return false;
    int32_t y1 = 0, mo1 = 0, d1 = 0, h1 = 0, mi1 = 0, s1 = 0, u1 = 0;
    int32_t y2 = 0, mo2 = 0, d2 = 0, h2 = 0, mi2 = 0, s2 = 0, u2 = 0;
    TsUsToComponentsDev(ts1, y1, mo1, d1, h1, mi1, s1, u1);
    TsUsToComponentsDev(ts2, y2, mo2, d2, h2, mi2, s2, u2);
    const bool is_neg = (ts1 < ts2);
    int32_t yd = y1 - y2;
    int32_t mod = mo1 - mo2;
    int32_t dd = d1 - d2;
    int32_t hd = h1 - h2;
    int32_t mid = mi1 - mi2;
    int32_t sd = s1 - s2;
    int32_t ud = u1 - u2;
    if (is_neg) {
        yd = -yd; mod = -mod; dd = -dd; hd = -hd; mid = -mid; sd = -sd; ud = -ud;
    }
    while (ud < 0) { ud += 1000000; --sd; }
    while (sd < 0) { sd += 60; --mid; }
    while (mid < 0) { mid += 60; --hd; }
    while (hd < 0) { hd += 24; --dd; }
    while (dd < 0) {
        dd += is_neg ? DaysInMonthR8Dev(y1, mo1) : DaysInMonthR8Dev(y2, mo2);
        --mod;
    }
    while (mod < 0) { mod += 12; --yd; }
    if (is_neg) {
        yd = -yd; mod = -mod; dd = -dd; hd = -hd; mid = -mid; sd = -sd; ud = -ud;
    }
    const int32_t total_months = yd * 12 + mod;
    const int64_t total_micros =
        static_cast<int64_t>(hd) * 3600000000LL + static_cast<int64_t>(mid) * 60000000LL +
        static_cast<int64_t>(sd) * 1000000LL + static_cast<int64_t>(ud);
    out_iv = PackIntervalR8Dev(total_months, dd, total_micros);
    return true;
}

namespace calendar = tenzza::common::calendar;

__device__ __forceinline__ int64_t ConvertTsResToUsDev(int64_t raw, uint8_t res_kind) {
    // res_kind: 0=TS_US/TSTZ, 1=TS_S, 2=TS_MS, 3=TS_NS
    if (res_kind == 1u) {
        if (raw == INT64_MAX || raw == -INT64_MAX || raw == INT64_MIN) return raw;
        return raw * 1000000LL;
    }
    if (res_kind == 2u) {
        if (raw == INT64_MAX || raw == -INT64_MAX || raw == INT64_MIN) return raw;
        return raw * 1000LL;
    }
    if (res_kind == 3u) {
        if (raw == INT64_MAX || raw == -INT64_MAX || raw == INT64_MIN) return raw;
        return calendar::FloorDivI64(raw, 1000LL);
    }
    return raw;
}

__device__ __forceinline__ int32_t IsoWeekNumberDev(int32_t y, int32_t m, int32_t d,
                                                    int32_t &iso_year_out) {
    const int64_t days = CivilToDaysR8Dev(y, m, d);
    // 1970-01-01 was Thursday (ISO dow = 4, 1=Mon..7=Sun)
    int32_t dow0 = static_cast<int32_t>((days + 3LL) % 7LL);
    if (dow0 < 0) dow0 += 7; // 0=Mon..6=Sun
    const int64_t thu_days = days + static_cast<int64_t>(3 - dow0);
    int32_t ty = 0, tm = 0, td = 0;
    DaysToCivilR8Dev(thu_days, ty, tm, td);
    const int64_t jan1_thu = CivilToDaysR8Dev(ty, 1, 1);
    iso_year_out = ty;
    return static_cast<int32_t>((thu_days - jan1_thu) / 7LL) + 1;
}

// Extract unit codes:
//   1=year, 2=month, 3=day, 4=decade, 5=century, 6=millennium, 7=quarter,
//   8=dow(0=Sun..6=Sat), 9=isodow(1=Mon..7=Sun), 10=doy, 11=week, 12=isoyear,
//   13=hour, 14=minute, 15=second, 16=millisecond(sec*1000+ms), 17=microsecond(sec*1e6+us),
//   18=epoch(F64), 19=epoch_ms, 20=epoch_us, 21=epoch_ns
__device__ __forceinline__ bool EvalExtractTsResDev(int64_t raw, uint8_t res_kind, uint8_t unit,
                                                    int64_t &i64_out, double &f64_out) {
    i64_out = 0LL;
    f64_out = 0.0;
    if (!TsUsFiniteDev(raw)) return false;
    if (unit == 18u) {
        if (res_kind == 1u) f64_out = static_cast<double>(raw);
        else if (res_kind == 2u) f64_out = static_cast<double>(raw) / 1000.0;
        else if (res_kind == 3u) f64_out = static_cast<double>(calendar::FloorDivI64(raw, 1000LL)) / 1000000.0;
        else f64_out = static_cast<double>(raw) / 1000000.0;
        return true;
    }
    const int64_t ts_us = ConvertTsResToUsDev(raw, res_kind);
    if (unit == 19u) { i64_out = calendar::FloorDivI64(ts_us, 1000LL); return true; }
    if (unit == 20u) { i64_out = ts_us; return true; }
    if (unit == 21u) { i64_out = (res_kind == 3u) ? raw : (ts_us * 1000LL); return true; }
    int32_t y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0, us = 0;
    TsUsToComponentsDev(ts_us, y, mo, d, h, mi, s, us);
    const int64_t days = CivilToDaysR8Dev(y, mo, d);
    switch (unit) {
    case 1u: i64_out = y; break;
    case 2u: i64_out = mo; break;
    case 3u: i64_out = d; break;
    case 4u: i64_out = y / 10; break;
    case 5u: i64_out = (y > 0) ? ((y - 1) / 100 + 1) : (y / 100 - 1); break;
    case 6u: i64_out = (y > 0) ? ((y - 1) / 1000 + 1) : (y / 1000 - 1); break;
    case 7u: i64_out = (mo - 1) / 3 + 1; break;
    case 8u: { int32_t w = static_cast<int32_t>((days + 4LL) % 7LL); i64_out = (w < 0) ? (w + 7) : w; break; }
    case 9u: { int32_t w = static_cast<int32_t>((days + 3LL) % 7LL); i64_out = (w < 0 ? w + 7 : w) + 1; break; }
    case 10u: i64_out = days - CivilToDaysR8Dev(y, 1, 1) + 1LL; break;
    case 11u: { int32_t iy = 0; i64_out = IsoWeekNumberDev(y, mo, d, iy); break; }
    case 12u: { int32_t iy = 0; (void)IsoWeekNumberDev(y, mo, d, iy); i64_out = iy; break; }
    case 13u: i64_out = h; break;
    case 14u: i64_out = mi; break;
    case 15u: i64_out = s; break;
    case 16u: i64_out = static_cast<int64_t>(s) * 1000LL + static_cast<int64_t>(us / 1000); break;
    case 17u: i64_out = static_cast<int64_t>(s) * 1000000LL + static_cast<int64_t>(us); break;
    default: break;
    }
    return true;
}

// Exact DuckDB DateSub::MonthOperator (clamps start day to end-of-month when end is on last day).
__device__ __forceinline__ int64_t EvalDateSubMonthsDev(int64_t start_us, int64_t end_us) {
    bool swapped = false;
    if (start_us > end_us) {
        const int64_t tmp = start_us;
        start_us = end_us;
        end_us = tmp;
        swapped = true;
    }
    int32_t y2 = 0, mo2 = 0, d2 = 0, h2 = 0, mi2 = 0, s2 = 0, u2 = 0;
    TsUsToComponentsDev(end_us, y2, mo2, d2, h2, mi2, s2, u2);
    const int32_t end_days = DaysInMonthR8Dev(y2, mo2);
    if (end_days == d2) {
        int32_t y1 = 0, mo1 = 0, d1 = 0, h1 = 0, mi1 = 0, s1 = 0, u1 = 0;
        TsUsToComponentsDev(start_us, y1, mo1, d1, h1, mi1, s1, u1);
        const int64_t start_t =
            static_cast<int64_t>(h1) * 3600000000LL + static_cast<int64_t>(mi1) * 60000000LL +
            static_cast<int64_t>(s1) * 1000000LL + static_cast<int64_t>(u1);
        const int64_t end_t =
            static_cast<int64_t>(h2) * 3600000000LL + static_cast<int64_t>(mi2) * 60000000LL +
            static_cast<int64_t>(s2) * 1000000LL + static_cast<int64_t>(u2);
        if (d1 > end_days || (d1 == end_days && start_t < end_t)) {
            start_us = CivilToDaysR8Dev(y1, mo1, end_days) * 86400000000LL + start_t;
        }
    }
    TenzzaI128 age_iv{};
    if (!ComputeAgeDev(end_us, start_us, age_iv)) return 0LL;
    int64_t am = 0LL, ad = 0LL, au = 0LL;
    UnpackIntervalR8Dev(age_iv, am, ad, au);
    return swapped ? -am : am;
}

__device__ __forceinline__ int64_t EvalDateDiffTsUsDev(int64_t ts1_us, int64_t ts2_us, uint8_t unit,
                                                       uint8_t is_sub) {
    // unit: 1=year, 2=month, 3=quarter, 4=week, 5=day, 6=hour, 7=minute, 8=second, 9=ms, 10=us
    if (unit >= 5u && unit <= 10u) {
        int64_t div = 1LL;
        if (unit == 5u) div = 86400000000LL;
        else if (unit == 6u) div = 3600000000LL;
        else if (unit == 7u) div = 60000000LL;
        else if (unit == 8u) div = 1000000LL;
        else if (unit == 9u) div = 1000LL;
        if (is_sub != 0u) return (ts2_us - ts1_us) / div;
        return calendar::FloorDivI64(ts2_us, div) - calendar::FloorDivI64(ts1_us, div);
    }
    if (unit == 4u) {
        if (is_sub != 0u) return (ts2_us - ts1_us) / (7LL * 86400000000LL);
        const int64_t d1 = calendar::FloorDivI64(ts1_us, 86400000000LL);
        const int64_t d2 = calendar::FloorDivI64(ts2_us, 86400000000LL);
        return (d2 - d1) / 7LL;
    }
    int32_t y1 = 0, mo1 = 0, d1 = 0, h1 = 0, mi1 = 0, s1 = 0, u1 = 0;
    int32_t y2 = 0, mo2 = 0, d2 = 0, h2 = 0, mi2 = 0, s2 = 0, u2 = 0;
    TsUsToComponentsDev(ts1_us, y1, mo1, d1, h1, mi1, s1, u1);
    TsUsToComponentsDev(ts2_us, y2, mo2, d2, h2, mi2, s2, u2);
    if (is_sub == 0u) {
        if (unit == 1u) return static_cast<int64_t>(y2 - y1);
        if (unit == 2u) return static_cast<int64_t>(y2 - y1) * 12LL + static_cast<int64_t>(mo2 - mo1);
        if (unit == 3u) return static_cast<int64_t>(y2 - y1) * 4LL + static_cast<int64_t>((mo2 - 1) / 3 - (mo1 - 1) / 3);
        return 0LL;
    }
    // date_sub (elapsed complete units matching DuckDB DateSub::MonthOperator)
    const int64_t am = EvalDateSubMonthsDev(ts1_us, ts2_us);
    if (unit == 1u) return am / 12LL;
    if (unit == 2u) return am;
    if (unit == 3u) return am / 3LL;
    return 0LL;
}

__device__ __forceinline__ bool AddMonthsToTsR8Dev(int64_t ts_us, int64_t add_months,
                                                   int64_t &out_us) {
    return calendar::AddMonthsClampTimestamp(ts_us, add_months, out_us);
}

// Unified multi-op GPU kernel for Mode 78
__global__ void TemporalExtKernel(uint32_t subop, int32_t p0, int32_t p1, int32_t p2,
                                  const void *d0, const uint64_t *v0, uint64_t r0, uint8_t dt0,
                                  const void *d1, const uint64_t *v1, uint64_t r1, uint8_t dt1,
                                  const void *d2, const uint64_t *v2, uint64_t r2, uint8_t dt2,
                                  const void *d3, const uint64_t *v3, uint64_t r3,
                                  const void *d4, const uint64_t *v4, uint64_t r4,
                                  const void *d5, const uint64_t *v5, uint64_t r5,
                                  const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                  void *__restrict__ dst, uint64_t *__restrict__ dst_valid,
                                  TemporalExtMeta *__restrict__ meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    unsigned long long first_error = 0ULL;
    auto read_i64 = [](const void *ptr, uint8_t dt, uint64_t idx) -> int64_t {
        switch (dt) {
        case TENZZA_DTYPE_I8: return static_cast<int64_t>(static_cast<const int8_t *>(ptr)[idx]);
        case TENZZA_DTYPE_I16: return static_cast<int64_t>(static_cast<const int16_t *>(ptr)[idx]);
        case TENZZA_DTYPE_I32: return static_cast<int64_t>(static_cast<const int32_t *>(ptr)[idx]);
        case TENZZA_DTYPE_I64: return static_cast<const int64_t *>(ptr)[idx];
        case TENZZA_DTYPE_U8: return static_cast<int64_t>(static_cast<const uint8_t *>(ptr)[idx]);
        case TENZZA_DTYPE_U16: return static_cast<int64_t>(static_cast<const uint16_t *>(ptr)[idx]);
        case TENZZA_DTYPE_U32: return static_cast<int64_t>(static_cast<const uint32_t *>(ptr)[idx]);
        default: return static_cast<int64_t>(static_cast<const uint64_t *>(ptr)[idx]);
        }
    };
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            calendar::TemporalStatus status = calendar::TemporalStatus::Ok;
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            const uint64_t s0 = (r0 == 1ULL) ? 0ULL : row;
            const uint64_t s1 = (r1 == 1ULL) ? 0ULL : row;
            const uint64_t s2 = (r2 == 1ULL) ? 0ULL : row;
            const bool ok0 = active && (d0 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v0, s0);
            if (subop == kTempOpAge) {
                const bool ok1 = (d1 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v1, s1);
                TenzzaI128 iv{};
                if (ok0 && ok1 &&
                    ComputeAgeDev(static_cast<const int64_t *>(d0)[s0],
                                  static_cast<const int64_t *>(d1)[s1], iv)) {
                    vf = 1u;
                    static_cast<TenzzaI128 *>(dst)[row] = iv;
                } else {
                    static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{0ULL, 0LL};
                    l_null = 1u;
                }
            } else if (subop == calendar::kTempOpScaleInterval) {
                TenzzaI128 iv{};
                if (ok0 && d1 && tenzza::runtime::prim::BitmaskRowValid(v1, s1)) {
                    status = dt0 == TENZZA_DTYPE_I64
                        ? calendar::ScaleInterval(static_cast<const int64_t *>(d0)[s0],
                                                  static_cast<const TenzzaI128 *>(d1)[s1], iv)
                        : calendar::ScaleInterval(static_cast<const TenzzaI128 *>(d0)[s0],
                                                  static_cast<const double *>(d1)[s1], iv);
                    vf = (status == calendar::TemporalStatus::Ok);
                } else {
                    l_null = 1u;
                }
                static_cast<TenzzaI128 *>(dst)[row] = iv;
            } else if (subop == kTempOpMakeTime) {
                const bool ok1 = (d1 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v1, s1);
                const bool ok2 = (d2 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v2, s2);
                int64_t t_us = 0LL;
                if (!ok0 || !ok1 || !ok2) {
                    l_null = 1u;
                } else {
                    const int64_t h = read_i64(d0, dt0, s0);
                    const int64_t m = read_i64(d1, dt1, s1);
                    const double sv = (dt2 == TENZZA_DTYPE_F64)
                                          ? static_cast<const double *>(d2)[s2]
                                          : static_cast<double>(read_i64(d2, dt2, s2));
                    status = calendar::MakeTimeStatus(h, m, sv, t_us);
                    vf = (status == calendar::TemporalStatus::Ok);
                }
                static_cast<int64_t *>(dst)[row] = t_us;
            } else if (subop == kTempOpMakeTsNs) {
                if (!ok0) {
                    l_null = 1u;
                    static_cast<int64_t *>(dst)[row] = 0LL;
                } else {
                    const int64_t value = read_i64(d0, dt0, s0);
                    status = calendar::MakeTimestampNsStatus(value);
                    vf = (status == calendar::TemporalStatus::Ok);
                    static_cast<int64_t *>(dst)[row] = value;
                }
            } else if (subop == kTempOpMakeTstz6) {
                const uint64_t s3 = (r3 == 1ULL) ? 0ULL : row;
                const uint64_t s4 = (r4 == 1ULL) ? 0ULL : row;
                const uint64_t s5 = (r5 == 1ULL) ? 0ULL : row;
                const bool ok_all = ok0 &&
                    (d1 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v1, s1) &&
                    (d2 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v2, s2) &&
                    (d3 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v3, s3) &&
                    (d4 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v4, s4) &&
                    (d5 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v5, s5);
                int64_t utc_us = 0LL;
                if (!ok_all) {
                    l_null = 1u;
                } else {
                    const int64_t y = static_cast<const int64_t *>(d0)[s0];
                    const int64_t mo = static_cast<const int64_t *>(d1)[s1];
                    const int64_t dd = static_cast<const int64_t *>(d2)[s2];
                    const int64_t h = static_cast<const int64_t *>(d3)[s3];
                    const int64_t mi = static_cast<const int64_t *>(d4)[s4];
                    const double sec_d = static_cast<const double *>(d5)[s5];
                    status = calendar::MakeTimestampTzStatus(y, mo, dd, h, mi, sec_d, p0, utc_us);
                    vf = (status == calendar::TemporalStatus::Ok);
                }
                static_cast<int64_t *>(dst)[row] = utc_us;
            } else if (subop == kTempOpToInterval || subop == calendar::kTempOpCalendarAdd) {
                const bool add = subop == calendar::kTempOpCalendarAdd;
                const bool arg_ok = add ? active && d1 && tenzza::runtime::prim::BitmaskRowValid(v1, s1) : ok0;
                calendar::IntervalFields iv{};
                if (arg_ok) {
                    // Evaluate a fused constructor before applying the parent's NULL rule.
                    const void *arg = add ? d1 : d0;
                    const uint64_t idx = add ? s1 : s0;
                    const uint8_t dt = add ? dt1 : dt0;
                    if (add && p0 == 0)
                        iv = calendar::CalendarIntervalFields(static_cast<const TenzzaI128 *>(arg)[idx]);
                    else if (dt == TENZZA_DTYPE_F64)
                        status = calendar::MakeIntervalUnit(p0, static_cast<const double *>(arg)[idx], iv);
                    else
                        status = calendar::MakeIntervalUnit(p0, read_i64(arg, dt, idx), iv);
                }
                if (!ok0 || !arg_ok) l_null = 1u;
                if (add) {
                    int64_t result = 0LL;
                    if (ok0 && arg_ok && status == calendar::TemporalStatus::Ok) {
                        status = calendar::AddCalendarInterval(read_i64(d0, dt0, s0), p2 != 0, iv, p1 != 0, result);
                        vf = (status == calendar::TemporalStatus::Ok);
                    }
                    static_cast<int64_t *>(dst)[row] = result;
                } else {
                    vf = ok0 && status == calendar::TemporalStatus::Ok;
                    static_cast<TenzzaI128 *>(dst)[row] = PackIntervalR8Dev(iv.months, iv.days, iv.micros);
                }
            } else if (subop == kTempOpAddIntervalCol) {
                // p0: bit0=(0=add,1=sub), bit1=only_months_days, bit2=only_micros
                // p1: 0=TS_US, 1=DATE(I32); p2: 0=out TS_US(I64), 1=out DATE(I32)
                const bool ok1 = (d1 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v1, s1);
                int64_t out_us = 0LL;
                if (!ok0 || !ok1) {
                    l_null = 1u;
                } else {
                    const bool is_sub_flag = ((p0 & 1) != 0);
                    const bool only_md = ((p0 & 2) != 0);
                    const bool only_us = ((p0 & 4) != 0);
                    const bool pre_us_if_neg = ((p0 & 8) != 0);
                    const bool post_us_if_pos = ((p0 & 16) != 0);
                    int64_t mo = 0LL, da = 0LL, mi = 0LL;
                    UnpackIntervalR8Dev(static_cast<const TenzzaI128 *>(d1)[s1], mo, da, mi);
                    const int64_t sgn = is_sub_flag ? -1LL : 1LL;
                    const __int128 s_mo = static_cast<__int128>(sgn) * static_cast<__int128>(mo);
                    const __int128 s_da = static_cast<__int128>(sgn) * static_cast<__int128>(da);
                    const __int128 s_mi = static_cast<__int128>(sgn) * static_cast<__int128>(mi);
                    const bool neg_first = (s_mo < 0 || s_da < 0 || s_mi < 0);
                    int64_t ts_us = 0LL;
                    bool date_in_range = true;
                    if (p1 != 0) {
                        const int32_t dv = static_cast<const int32_t *>(d0)[s0];
                        if (dv == INT32_MAX) ts_us = INT64_MAX;
                        else if (dv == -INT32_MAX || dv == INT32_MIN) ts_us = -INT64_MAX;
                        else {
                            const __int128 d_us = static_cast<__int128>(dv) * 86400000000LL;
                            if (d_us >= static_cast<__int128>(INT64_MAX) ||
                                d_us <= static_cast<__int128>(-INT64_MAX)) {
                                date_in_range = false;
                            } else {
                                ts_us = static_cast<int64_t>(d_us);
                            }
                        }
                    } else if ((only_us || post_us_if_pos) && mo == 0LL && da == 0LL &&
                               d2 != nullptr &&
                               tenzza::runtime::prim::BitmaskRowValid(v2, s2)) {
                        ts_us = static_cast<const int64_t *>(d2)[s2];
                    } else {
                        ts_us = static_cast<const int64_t *>(d0)[s0];
                    }
                    const int64_t eff_mo = (only_us || pre_us_if_neg || post_us_if_pos) ? 0LL : mo;
                    const int64_t eff_da = (only_us || pre_us_if_neg || post_us_if_pos) ? 0LL : da;
                    int64_t eff_mi = only_md ? 0LL : mi;
                    if (pre_us_if_neg) {
                        eff_mi = neg_first ? mi : 0LL;
                    } else if (post_us_if_pos) {
                        eff_mi = neg_first ? 0LL : mi;
                    }
                    if (!date_in_range) {
                        status = calendar::TemporalStatus::Range;
                    } else if (!TsUsFiniteDev(ts_us)) {
                        out_us = ts_us;
                        vf = 1u;
                    } else {
                        int64_t tmp_us = ts_us;
                        bool ok_a = true;
                        if (eff_mo != 0LL) ok_a = AddMonthsToTsR8Dev(ts_us, sgn * eff_mo, tmp_us);
                        if (ok_a) {
                            const __int128 sum = static_cast<__int128>(tmp_us) +
                                                 static_cast<__int128>(sgn) *
                                                     (static_cast<__int128>(eff_da) * 86400000000LL +
                                                      static_cast<__int128>(eff_mi));
                            if (sum >= static_cast<__int128>(INT64_MAX) ||
                                sum <= static_cast<__int128>(-INT64_MAX)) {
                                ok_a = false;
                            } else {
                                out_us = static_cast<int64_t>(sum);
                            }
                        }
                        if (!ok_a) status = calendar::TemporalStatus::Range;
                        else vf = 1u;
                    }
                }
                if (p2 != 0) {
                    int32_t d_out = 0;
                    if (out_us == INT64_MAX) d_out = INT32_MAX;
                    else if (out_us == -INT64_MAX) d_out = -INT32_MAX;
                    else d_out = static_cast<int32_t>(calendar::FloorDivI64(out_us, 86400000000LL));
                    static_cast<int32_t *>(dst)[row] = d_out;
                } else {
                    static_cast<int64_t *>(dst)[row] = out_us;
                }
            } else if (subop == kTempOpExtractTime) {
                // p0: 1=hour, 2=minute, 3=second, 4=millisecond, 5=microsecond, 6=epoch(F64)
                if (!ok0) {
                    l_null = 1u;
                    if (p0 == 6) static_cast<double *>(dst)[row] = 0.0;
                    else static_cast<int64_t *>(dst)[row] = 0LL;
                } else {
                    vf = 1u;
                    const int64_t t = static_cast<const int64_t *>(d0)[s0];
                    if (p0 == 6) {
                        static_cast<double *>(dst)[row] = static_cast<double>(t) / 1000000.0;
                    } else {
                        int64_t v = 0LL;
                        const int64_t rem_m = t % 60000000LL;
                        if (p0 == 1) v = t / 3600000000LL;
                        else if (p0 == 2) v = (t / 60000000LL) % 60LL;
                        else if (p0 == 3) v = rem_m / 1000000LL;
                        else if (p0 == 4) v = rem_m / 1000LL;
                        else if (p0 == 5) v = rem_m;
                        static_cast<int64_t *>(dst)[row] = v;
                    }
                }
            } else if (subop == kTempOpExtractTsRes) {
                // p0 = unit (1..21), p1 = res_kind (0=US/TSTZ, 1=S, 2=MS, 3=NS)
                if (!ok0) {
                    l_null = 1u;
                    if (p0 == 18) static_cast<double *>(dst)[row] = 0.0;
                    else static_cast<int64_t *>(dst)[row] = 0LL;
                } else {
                    const int64_t raw = static_cast<const int64_t *>(d0)[s0];
                    int64_t iv = 0LL;
                    double fv = 0.0;
                    if (!EvalExtractTsResDev(raw, static_cast<uint8_t>(p1),
                                             static_cast<uint8_t>(p0), iv, fv)) {
                        l_null = 1u;
                        if (p0 == 18) static_cast<double *>(dst)[row] = 0.0;
                        else static_cast<int64_t *>(dst)[row] = 0LL;
                    } else {
                        vf = 1u;
                        if (p0 == 18) static_cast<double *>(dst)[row] = fv;
                        else static_cast<int64_t *>(dst)[row] = iv;
                    }
                }
            } else if (subop == kTempOpDateDiffTime) {
                // p0 = unit (1=hour,2=minute,3=second,4=ms,5=us), p1 = is_sub (0/1)
                const bool ok1 = (d1 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v1, s1);
                int64_t res = 0LL;
                if (!ok0 || !ok1) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    const int64_t t1 = static_cast<const int64_t *>(d0)[s0];
                    const int64_t t2 = static_cast<const int64_t *>(d1)[s1];
                    int64_t div = 1LL;
                    if (p0 == 1) div = 3600000000LL;
                    else if (p0 == 2) div = 60000000LL;
                    else if (p0 == 3) div = 1000000LL;
                    else if (p0 == 4) div = 1000LL;
                    res = (p1 != 0) ? ((t2 - t1) / div) : ((t2 / div) - (t1 / div));
                }
                static_cast<int64_t *>(dst)[row] = res;
            } else if (subop == kTempOpDateDiffTsRes) {
                // p0 = unit (1..10), p1 = is_sub (0/1), p2 = (res0 | (res1 << 2))
                const bool ok1 = (d1 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v1, s1);
                int64_t res = 0LL;
                if (!ok0 || !ok1) {
                    l_null = 1u;
                } else {
                    const uint8_t rk0 = static_cast<uint8_t>(p2 & 3);
                    const uint8_t rk1 = static_cast<uint8_t>((p2 >> 2) & 3);
                    const int64_t u1 = ConvertTsResToUsDev(static_cast<const int64_t *>(d0)[s0], rk0);
                    const int64_t u2 = ConvertTsResToUsDev(static_cast<const int64_t *>(d1)[s1], rk1);
                    if (!TsUsFiniteDev(u1) || !TsUsFiniteDev(u2)) {
                        l_null = 1u;
                    } else {
                        vf = 1u;
                        res = EvalDateDiffTsUsDev(u1, u2, static_cast<uint8_t>(p0),
                                                  static_cast<uint8_t>(p1));
                    }
                }
                static_cast<int64_t *>(dst)[row] = res;
            }
            // Each lane visits rows in order. The highest reversed index
            // selects the first active failure, independent of block order.
            // The three low bits hold the DuckDB temporal error category.
            if (status != calendar::TemporalStatus::Ok && first_error == 0ULL)
                first_error = ((row_count - 1ULL - row) << 3u) | static_cast<uint8_t>(status);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&meta->any_null, 1u);
    if (first_error) atomicMax(&meta->first_error, first_error);
}

// Per-row dynamic VARCHAR unit kernel for DATE_PART / DATE_DIFF / DATE_SUB
// on DATE (I32) and TIMESTAMP (I64) inputs. Supports FLAT, GlobalDict,
// VNative (incl. inline FSST), and TransientDict VARCHAR inputs directly.
__global__ void TemporalExtDynUnitKernel(uint32_t subop, uint8_t try_rows,
                                         ExtStrInputDev unit_in,
                                         const void *__restrict__ d1,
                                         const uint64_t *__restrict__ v1, uint64_t r1, uint8_t dt1,
                                         const void *__restrict__ d2,
                                         const uint64_t *__restrict__ v2, uint64_t r2,
                                         const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                         int64_t *__restrict__ dst,
                                         uint64_t *__restrict__ dst_valid,
                                         TemporalExtMeta *__restrict__ meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_unit_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    unsigned long long first_error = 0ULL;
    const bool is_binary = (subop != calendar::kTempOpDynDatePart);
    const bool is_date = (dt1 == TENZZA_DTYPE_I32);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadBlockVNativeSegCache(unit_in, br, row_count, s_unit_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            int64_t res = 0LL;
            const bool active =
                (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            if (!active) {
                l_null = 1u;
            } else {
                const uint64_t s1 = (r1 == 1ULL) ? 0ULL : row;
                const uint64_t s2 = (r2 == 1ULL) ? 0ULL : row;
                const bool ok1 =
                    (d1 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v1, s1);
                const bool ok2 = !is_binary ||
                                 ((d2 != nullptr) && tenzza::runtime::prim::BitmaskRowValid(v2, s2));
                ExtStrRowRawOrFsst sp{};
                const uint64_t u_row = (unit_in.row_count == 1ULL) ? 0ULL : row;
                const BlockVNativeSegCache *u_cache =
                    (unit_in.row_count == 1ULL) ? nullptr : &s_unit_cache;
                const bool ok0 = ReadExtStrRowSpanCachedDev(unit_in, u_row, u_cache, sp);
                if (!ok0 || !ok1 || !ok2) {
                    l_null = 1u;
                } else {
                    const int64_t val1 = is_date
                        ? static_cast<int64_t>(static_cast<const int32_t *>(d1)[s1])
                        : static_cast<const int64_t *>(d1)[s1];
                    const int64_t val2 = is_binary
                        ? (is_date ? static_cast<int64_t>(static_cast<const int32_t *>(d2)[s2])
                                   : static_cast<const int64_t *>(d2)[s2])
                        : 0LL;
                    const bool fin1 = is_date ? calendar::IsDateFinite(static_cast<int32_t>(val1))
                                              : calendar::IsTimestampFinite(val1);
                    const bool fin2 = !is_binary ||
                                      (is_date ? calendar::IsDateFinite(static_cast<int32_t>(val2))
                                               : calendar::IsTimestampFinite(val2));
                    if (!fin1 || !fin2) {
                        l_null = 1u;
                    } else {
                        calendar::DatePartUnit unit = calendar::DatePartUnit::Invalid;
                        if (sp.is_fsst != 0u) {
                            const uint64_t dlen =
                                ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                            if (dlen > 0ULL && dlen <= 15ULL) {
                                uint8_t dec_buf[24];
                                const uint32_t dec_len = tenzza::tl::FsstDecompressTo(
                                    sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
                                unit = calendar::ParseDatePartUnit(dec_buf, dec_len);
                            }
                        } else {
                            unit = calendar::ParseDatePartUnit(sp.ptr, sp.len);
                        }
                        calendar::TemporalStatus status = calendar::TemporalStatus::Ok;
                        if (subop == calendar::kTempOpDynDatePart) {
                            status = calendar::EvalDynDatePart(unit, val1, is_date, res);
                        } else if (subop == calendar::kTempOpDynDateDiff) {
                            status = calendar::EvalDynDateDiff(unit, val1, val2, is_date, res);
                        } else {
                            status = calendar::EvalDynDateSub(unit, val1, val2, is_date, res);
                        }
                        if (status == calendar::TemporalStatus::Ok) {
                            vf = 1u;
                        } else {
                            l_null = 1u;
                            const bool catchable =
                                (try_rows != 0u) &&
                                (status != calendar::TemporalStatus::NotImplemented);
                            if (!catchable && first_error == 0ULL) {
                                first_error = ((row_count - 1ULL - row) << 3u) |
                                              static_cast<uint8_t>(status);
                            }
                            res = 0LL;
                        }
                    }
                }
            }
            dst[row] = res;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&meta->any_null, 1u);
    if (first_error) atomicMax(&meta->first_error, first_error);
}

inline int32_t EvalTemporalExtOpsHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                      const char *h_params, uint32_t subop, uint8_t sep_is_null,
                                      TenzzaColumnView *dst_out, int32_t device_id) {
    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool try_rows = (dst_out->_reserved_m2 & try_evaluation::kTemporalNullOnError) != 0u;
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    if (subop >= calendar::kTempOpDynDatePart && subop <= calendar::kTempOpDynDateSub) {
        const int32_t dt1 = (op_in > 1u) ? inputs[1].dtype : 0;
        const int32_t dt2 = (op_in > 2u) ? inputs[2].dtype : 0;
        if (!calendar::IsDynDateUnitSignature(subop, op_in, inputs[0].dtype, dt1, dt2)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        ResetOutView(dst_out, TENZZA_DTYPE_I64);
        ExtStrInputDev unit_in{};
        std::vector<std::shared_ptr<GpuColEntry>> pinned;
        const int32_t u_rc = ResolveStringInput(inputs[0], unit_in, pinned);
        if (u_rc != TENZZA_STRING_OK) return u_rc;
        for (uint32_t i = 1u; i < op_in; ++i) {
            if (inputs[i].storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_STRING_ERR_INVALID_ARG;
        }
        uint64_t nrows = unit_in.row_count;
        if (nrows == 0ULL) return TENZZA_STRING_OK;
        for (uint32_t i = 1u; i < op_in; ++i) {
            if (inputs[i].row_count == 0ULL) return TENZZA_STRING_OK;
            if (inputs[i].row_count > nrows) nrows = inputs[i].row_count;
        }
        if (has_fv && fr > nrows) nrows = fr;
        if (nrows == 0ULL) return TENZZA_STRING_OK;
        if (has_fv && fr != nrows) return TENZZA_STRING_ERR_INVALID_ARG;
        if (unit_in.row_count != 1ULL && unit_in.row_count != nrows) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        for (uint32_t i = 1u; i < op_in; ++i) {
            if (inputs[i].row_count != 1ULL && inputs[i].row_count != nrows) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
        }
        constexpr uint64_t kMaxDynRows =
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(int64_t));
        size_t data_bytes = 0u;
        size_t valid_bytes = 0u;
        if (nrows > kMaxDynRows ||
            MulOverflow(static_cast<size_t>(nrows), sizeof(int64_t), &data_bytes) ||
            MulOverflow(static_cast<size_t>(NumBitmaskWords(nrows)), sizeof(uint64_t),
                        &valid_bytes)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(data_bytes) || !b_valid.Alloc(valid_bytes)) {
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
        auto *d_meta = ba.Alloc<TemporalExtMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const void *d2 = (op_in > 2u) ? inputs[2].d_data : nullptr;
        const uint64_t *v2 = (op_in > 2u) ? inputs[2].d_valid_bits : nullptr;
        const uint64_t r2 = (op_in > 2u) ? inputs[2].row_count : 0ULL;
        const uint32_t grid = GridBlocksFor(nrows);
        TemporalExtDynUnitKernel<<<grid, kBlockThreads, 0, stream>>>(
            subop, static_cast<uint8_t>(try_rows ? 1u : 0u), unit_in,
            inputs[1].d_data, inputs[1].d_valid_bits, inputs[1].row_count,
            static_cast<uint8_t>(inputs[1].dtype), d2, v2, r2, d_fb, nrows,
            b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta);
        auto *hm = reinterpret_cast<TemporalExtMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (hm->first_error != 0ULL) {
            dst_out->has_nulls = static_cast<uint8_t>(hm->first_error & 7ULL);
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        dst_out->d_data = b_data.Release();
        if (hm->any_null) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }

    int32_t p0 = 0, p1 = 0, p2 = 0;
    if (h_params != nullptr) {
        if (subop == kTempOpMakeTstz6) {
            std::memcpy(&p0, h_params, sizeof(int32_t));
        } else {
            p0 = static_cast<int32_t>(static_cast<unsigned char>(h_params[0]));
            p1 = static_cast<int32_t>(static_cast<unsigned char>(h_params[1]));
            p2 = static_cast<int32_t>(static_cast<unsigned char>(h_params[2]));
        }
    }

    int32_t out_dt = TENZZA_DTYPE_I64;
    size_t esz = sizeof(int64_t);
    if (subop == calendar::kTempOpCalendarAdd &&
        (op_in != 2u || !calendar::IsCalendarAddSignature(inputs[0].dtype, inputs[1].dtype, p0, p2 != 0)))
        return TENZZA_STRING_ERR_INVALID_ARG;
    if (subop == calendar::kTempOpScaleInterval &&
        (op_in != 2u || !calendar::IsIntervalScaleSignature(inputs[0].dtype, inputs[1].dtype)))
        return TENZZA_STRING_ERR_INVALID_ARG;
    if (subop == kTempOpAge || subop == kTempOpToInterval || subop == calendar::kTempOpScaleInterval) {
        out_dt = TENZZA_DTYPE_I128; esz = sizeof(TenzzaI128);
    } else if (subop == kTempOpAddIntervalCol && p2 != 0) {
        out_dt = TENZZA_DTYPE_I32; esz = sizeof(int32_t);
    } else if ((subop == kTempOpExtractTime && p0 == 6) ||
               (subop == kTempOpExtractTsRes && p0 == 18)) {
        out_dt = TENZZA_DTYPE_F64; esz = sizeof(double);
    }
    ResetOutView(dst_out, out_dt);

    uint64_t nrows = 0ULL;
    for (uint32_t i = 0u; i < op_in; ++i) {
        if (inputs[i].storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_STRING_ERR_INVALID_ARG;
        if (inputs[i].row_count == 0ULL) return TENZZA_STRING_OK;
        if (inputs[i].row_count > nrows) nrows = inputs[i].row_count;
    }
    if (has_fv && fr > nrows) nrows = fr;
    if (nrows == 0ULL) return TENZZA_STRING_OK;
    if (has_fv && fr != nrows) return TENZZA_STRING_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < op_in; ++i) {
        if (inputs[i].row_count != 1ULL && inputs[i].row_count != nrows)
            return TENZZA_STRING_ERR_INVALID_ARG;
    }

    ScopedDeviceBuf b_data(device_id), b_valid(device_id);
    if (!b_data.Alloc(nrows * esz) || !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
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
    auto *d_meta = ba.Alloc<TemporalExtMeta>(1u);
    if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    auto in_ptr = [&](uint32_t k) -> const void * { return (k < op_in) ? inputs[k].d_data : nullptr; };
    auto in_val = [&](uint32_t k) -> const uint64_t * { return (k < op_in) ? inputs[k].d_valid_bits : nullptr; };
    auto in_rows = [&](uint32_t k) -> uint64_t { return (k < op_in) ? inputs[k].row_count : 0ULL; };
    auto in_dt = [&](uint32_t k) -> uint8_t { return (k < op_in) ? static_cast<uint8_t>(inputs[k].dtype) : 0u; };

    const uint32_t grid = GridBlocksFor(nrows);
    TemporalExtKernel<<<grid, kBlockThreads, 0, stream>>>(
        subop, p0, p1, p2, in_ptr(0), in_val(0), in_rows(0), in_dt(0), in_ptr(1), in_val(1),
        in_rows(1), in_dt(1), in_ptr(2), in_val(2), in_rows(2), in_dt(2), in_ptr(3), in_val(3),
        in_rows(3), in_ptr(4), in_val(4), in_rows(4), in_ptr(5), in_val(5), in_rows(5), d_fb,
        nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta);

    auto *hm = reinterpret_cast<TemporalExtMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (hm->first_error && !try_rows) {
        dst_out->has_nulls = static_cast<uint8_t>(hm->first_error & 7ULL);
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    // Explicit TRY keeps the per-row validity bitmap, including failed rows.
    dst_out->d_data = b_data.Release();
    if (hm->any_null || hm->first_error) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    return TENZZA_STRING_OK;
}

} // namespace r8_temporal
} // namespace tenzza::string::ext
