// SPDX-License-Identifier: Apache-2.0
// Compressed-domain single-column fixed reduction kernels for the `.tzdb` CPU executor.
// Strict -std=c++11; zero GPU library loads; zero NativePlan dependencies.
#include "storage/tzdb_cpu_exec_internal.hpp"

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace tzdb_cpu_detail {

namespace {

// Typed 4-way unrolled inner loops for TZDB_INNER_RLE reduction (strict-aliasing-clean memcpy).
template <typename T>
static inline void ReduceRleAllValidNoMinMax(const uint8_t *rvals, const uint8_t *rlens_ptr,
                                             uint32_t num_runs, bool safe_i64_sum,
                                             uint64_t &cnt_out, __int128 &sum_out) {
    uint64_t c0 = 0ULL, c1 = 0ULL, c2 = 0ULL, c3 = 0ULL;
    uint32_t r = 0u;
    if (safe_i64_sum) {
        int64_t s0 = 0LL, s1 = 0LL, s2 = 0LL, s3 = 0LL;
        for (; r + 4u <= num_runs; r += 4u) {
            T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
            std::memcpy(&v0, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&v1, rvals + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
            std::memcpy(&v2, rvals + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
            std::memcpy(&v3, rvals + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
            std::memcpy(&l0, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
            std::memcpy(&l1, rlens_ptr + static_cast<size_t>(r + 1u) * 4u, 4u);
            std::memcpy(&l2, rlens_ptr + static_cast<size_t>(r + 2u) * 4u, 4u);
            std::memcpy(&l3, rlens_ptr + static_cast<size_t>(r + 3u) * 4u, 4u);
            c0 += l0;
            c1 += l1;
            c2 += l2;
            c3 += l3;
            s0 += static_cast<int64_t>(v0) * static_cast<int64_t>(l0);
            s1 += static_cast<int64_t>(v1) * static_cast<int64_t>(l1);
            s2 += static_cast<int64_t>(v2) * static_cast<int64_t>(l2);
            s3 += static_cast<int64_t>(v3) * static_cast<int64_t>(l3);
        }
        uint64_t lcnt = (c0 + c1) + (c2 + c3);
        int64_t lsum64 = (s0 + s1) + (s2 + s3);
        for (; r < num_runs; ++r) {
            T v = 0;
            uint32_t rlen = 0u;
            std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
            lcnt += rlen;
            lsum64 += static_cast<int64_t>(v) * static_cast<int64_t>(rlen);
        }
        cnt_out = lcnt;
        sum_out = static_cast<__int128>(lsum64);
    } else {
        __int128 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (; r + 4u <= num_runs; r += 4u) {
            T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
            std::memcpy(&v0, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&v1, rvals + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
            std::memcpy(&v2, rvals + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
            std::memcpy(&v3, rvals + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
            std::memcpy(&l0, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
            std::memcpy(&l1, rlens_ptr + static_cast<size_t>(r + 1u) * 4u, 4u);
            std::memcpy(&l2, rlens_ptr + static_cast<size_t>(r + 2u) * 4u, 4u);
            std::memcpy(&l3, rlens_ptr + static_cast<size_t>(r + 3u) * 4u, 4u);
            c0 += l0;
            c1 += l1;
            c2 += l2;
            c3 += l3;
            s0 += static_cast<__int128>(static_cast<int64_t>(v0)) * static_cast<__int128>(l0);
            s1 += static_cast<__int128>(static_cast<int64_t>(v1)) * static_cast<__int128>(l1);
            s2 += static_cast<__int128>(static_cast<int64_t>(v2)) * static_cast<__int128>(l2);
            s3 += static_cast<__int128>(static_cast<int64_t>(v3)) * static_cast<__int128>(l3);
        }
        uint64_t lcnt = (c0 + c1) + (c2 + c3);
        __int128 lsum = (s0 + s1) + (s2 + s3);
        for (; r < num_runs; ++r) {
            T v = 0;
            uint32_t rlen = 0u;
            std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
            lcnt += rlen;
            lsum += static_cast<__int128>(static_cast<int64_t>(v)) * static_cast<__int128>(rlen);
        }
        cnt_out = lcnt;
        sum_out = lsum;
    }
}

template <typename T>
static inline void ReduceRleEqNeNoMinMax(const uint8_t *rvals, const uint8_t *rlens_ptr,
                                         uint32_t num_runs, uint32_t row_count, bool is_eq,
                                         bool need_sum, bool safe_i64_sum, int64_t target_i64,
                                         uint64_t &cnt_out, __int128 &sum_out) {
    if (target_i64 < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
        target_i64 > static_cast<int64_t>(std::numeric_limits<T>::max())) {
        if (is_eq) {
            cnt_out = 0ULL;
            sum_out = 0;
        } else if (!need_sum) {
            cnt_out = row_count;
            sum_out = 0;
        } else {
            ReduceRleAllValidNoMinMax<T>(rvals, rlens_ptr, num_runs, safe_i64_sum, cnt_out,
                                         sum_out);
        }
        return;
    }
    const T target = static_cast<T>(target_i64);
    if (!need_sum || is_eq) {
        uint64_t c0 = 0ULL, c1 = 0ULL, c2 = 0ULL, c3 = 0ULL;
        uint32_t r = 0u;
        if (is_eq) {
            for (; r + 4u <= num_runs; r += 4u) {
                T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
                std::memcpy(&v0, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&v1, rvals + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                std::memcpy(&v2, rvals + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                std::memcpy(&v3, rvals + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                std::memcpy(&l0, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                std::memcpy(&l1, rlens_ptr + static_cast<size_t>(r + 1u) * 4u, 4u);
                std::memcpy(&l2, rlens_ptr + static_cast<size_t>(r + 2u) * 4u, 4u);
                std::memcpy(&l3, rlens_ptr + static_cast<size_t>(r + 3u) * 4u, 4u);
                c0 += (v0 == target) ? l0 : 0u;
                c1 += (v1 == target) ? l1 : 0u;
                c2 += (v2 == target) ? l2 : 0u;
                c3 += (v3 == target) ? l3 : 0u;
            }
            uint64_t lcnt = (c0 + c1) + (c2 + c3);
            for (; r < num_runs; ++r) {
                T v = 0;
                uint32_t rlen = 0u;
                std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                if (v == target) lcnt += rlen;
            }
            cnt_out = lcnt;
            sum_out = need_sum ? (static_cast<__int128>(target_i64) * static_cast<__int128>(lcnt))
                               : static_cast<__int128>(0);
        } else {
            for (; r + 4u <= num_runs; r += 4u) {
                T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
                std::memcpy(&v0, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&v1, rvals + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                std::memcpy(&v2, rvals + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                std::memcpy(&v3, rvals + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                std::memcpy(&l0, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                std::memcpy(&l1, rlens_ptr + static_cast<size_t>(r + 1u) * 4u, 4u);
                std::memcpy(&l2, rlens_ptr + static_cast<size_t>(r + 2u) * 4u, 4u);
                std::memcpy(&l3, rlens_ptr + static_cast<size_t>(r + 3u) * 4u, 4u);
                c0 += (v0 != target) ? l0 : 0u;
                c1 += (v1 != target) ? l1 : 0u;
                c2 += (v2 != target) ? l2 : 0u;
                c3 += (v3 != target) ? l3 : 0u;
            }
            uint64_t lcnt = (c0 + c1) + (c2 + c3);
            for (; r < num_runs; ++r) {
                T v = 0;
                uint32_t rlen = 0u;
                std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                if (v != target) lcnt += rlen;
            }
            cnt_out = lcnt;
            sum_out = 0;
        }
        return;
    }

    uint64_t lcnt = 0ULL;
    if (safe_i64_sum) {
        int64_t lsum64 = 0LL;
        for (uint32_t r = 0u; r < num_runs; ++r) {
            T v = 0;
            std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            if (v != target) {
                uint32_t rlen = 0u;
                std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                lcnt += rlen;
                lsum64 += static_cast<int64_t>(v) * static_cast<int64_t>(rlen);
            }
        }
        cnt_out = lcnt;
        sum_out = static_cast<__int128>(lsum64);
    } else {
        __int128 lsum = 0;
        for (uint32_t r = 0u; r < num_runs; ++r) {
            T v = 0;
            std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            if (v != target) {
                uint32_t rlen = 0u;
                std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                lcnt += rlen;
                lsum +=
                    static_cast<__int128>(static_cast<int64_t>(v)) * static_cast<__int128>(rlen);
            }
        }
        cnt_out = lcnt;
        sum_out = lsum;
    }
}

template <typename T>
static inline __int128 ReduceByteSplitZigZagTyped(const uint8_t *planes, uint32_t n,
                                                  uint32_t active_bytes, uint64_t base_val,
                                                  uint64_t scale_factor) {
    uint64_t cur = base_val;
    __int128 lsum = static_cast<int64_t>(static_cast<T>(cur));
    const uint8_t *p0 = planes;
    const uint8_t *p1 = (active_bytes > 1u) ? (planes + static_cast<size_t>(n)) : nullptr;
    const uint8_t *p2 = (active_bytes > 2u) ? (planes + static_cast<size_t>(n) * 2u) : nullptr;
    const uint8_t *p3 = (active_bytes > 3u) ? (planes + static_cast<size_t>(n) * 3u) : nullptr;
    const uint8_t *p4 = (active_bytes > 4u) ? (planes + static_cast<size_t>(n) * 4u) : nullptr;
    const uint8_t *p5 = (active_bytes > 5u) ? (planes + static_cast<size_t>(n) * 5u) : nullptr;
    const uint8_t *p6 = (active_bytes > 6u) ? (planes + static_cast<size_t>(n) * 6u) : nullptr;
    const uint8_t *p7 = (active_bytes > 7u) ? (planes + static_cast<size_t>(n) * 7u) : nullptr;

    if (scale_factor == 1ULL) {
        if (active_bytes == 1u) {
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t zz = static_cast<uint64_t>(p0[r]);
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        } else if (active_bytes == 2u) {
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t zz =
                    static_cast<uint64_t>(p0[r]) | (static_cast<uint64_t>(p1[r]) << 8u);
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        } else if (active_bytes == 4u) {
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t zz = static_cast<uint64_t>(p0[r]) |
                                    (static_cast<uint64_t>(p1[r]) << 8u) |
                                    (static_cast<uint64_t>(p2[r]) << 16u) |
                                    (static_cast<uint64_t>(p3[r]) << 24u);
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        } else if (active_bytes == 8u) {
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t zz = static_cast<uint64_t>(p0[r]) |
                                    (static_cast<uint64_t>(p1[r]) << 8u) |
                                    (static_cast<uint64_t>(p2[r]) << 16u) |
                                    (static_cast<uint64_t>(p3[r]) << 24u) |
                                    (static_cast<uint64_t>(p4[r]) << 32u) |
                                    (static_cast<uint64_t>(p5[r]) << 40u) |
                                    (static_cast<uint64_t>(p6[r]) << 48u) |
                                    (static_cast<uint64_t>(p7[r]) << 56u);
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        } else {
            for (uint32_t r = 1u; r < n; ++r) {
                uint64_t zz = 0ULL;
                for (uint32_t b = 0u; b < active_bytes; ++b) {
                    zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * n + r])
                          << (b * 8u);
                }
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        }
    } else {
        for (uint32_t r = 1u; r < n; ++r) {
            uint64_t zz = 0ULL;
            for (uint32_t b = 0u; b < active_bytes; ++b) {
                zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * n + r]) << (b * 8u);
            }
            const uint64_t sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
            cur += sdelta * scale_factor;
            lsum += static_cast<int64_t>(static_cast<T>(cur));
        }
    }
    return lsum;
}

template <typename T>
static inline void ReduceRawFixedAllValid(const uint8_t *raw, uint32_t n, bool need_minmax,
                                          __int128 &sum_out, int64_t &min_io, int64_t &max_io);

template <typename T>
static inline void ReduceRawFixedPredTyped(const uint8_t *raw, uint32_t n,
                                           const TzdbCpuPredItem &pred, bool need_sum,
                                           bool need_minmax, uint64_t &cnt_out, __int128 &sum_out,
                                           int64_t &min_io, int64_t &max_io) {
    uint64_t lcnt = 0ULL;
    __int128 lsum = 0;
    int64_t lmin = min_io;
    int64_t lmax = max_io;
    if (!need_minmax && (pred.op == TENZZA_PRED_EQ || pred.op == TENZZA_PRED_NE)) {
        const bool is_eq = (pred.op == TENZZA_PRED_EQ);
        const int64_t t64 = pred.vals[0];
        if (t64 < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
            t64 > static_cast<int64_t>(std::numeric_limits<T>::max())) {
            if (is_eq) {
                cnt_out = 0ULL;
                sum_out = 0;
                return;
            }
            cnt_out = n;
            if (need_sum) {
                ReduceRawFixedAllValid<T>(raw, n, false, sum_out, min_io, max_io);
            } else {
                sum_out = 0;
            }
            return;
        }
        const T target = static_cast<T>(t64);
        if (!need_sum || is_eq) {
            uint64_t c0 = 0ULL, c1 = 0ULL, c2 = 0ULL, c3 = 0ULL;
            uint32_t r = 0u;
            if (is_eq) {
                for (; r + 4u <= n; r += 4u) {
                    T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                    std::memcpy(&v0, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                    std::memcpy(&v1, raw + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                    std::memcpy(&v2, raw + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                    std::memcpy(&v3, raw + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                    c0 += (v0 == target) ? 1ULL : 0ULL;
                    c1 += (v1 == target) ? 1ULL : 0ULL;
                    c2 += (v2 == target) ? 1ULL : 0ULL;
                    c3 += (v3 == target) ? 1ULL : 0ULL;
                }
                lcnt = (c0 + c1) + (c2 + c3);
                for (; r < n; ++r) {
                    T v = 0;
                    std::memcpy(&v, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                    if (v == target) ++lcnt;
                }
                cnt_out = lcnt;
                sum_out = need_sum ? (static_cast<__int128>(t64) * static_cast<__int128>(lcnt))
                                   : static_cast<__int128>(0);
            } else {
                for (; r + 4u <= n; r += 4u) {
                    T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                    std::memcpy(&v0, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                    std::memcpy(&v1, raw + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                    std::memcpy(&v2, raw + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                    std::memcpy(&v3, raw + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                    c0 += (v0 != target) ? 1ULL : 0ULL;
                    c1 += (v1 != target) ? 1ULL : 0ULL;
                    c2 += (v2 != target) ? 1ULL : 0ULL;
                    c3 += (v3 != target) ? 1ULL : 0ULL;
                }
                lcnt = (c0 + c1) + (c2 + c3);
                for (; r < n; ++r) {
                    T v = 0;
                    std::memcpy(&v, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                    if (v != target) ++lcnt;
                }
                cnt_out = lcnt;
                sum_out = 0;
            }
            return;
        }
    }
    for (uint32_t r = 0u; r < n; ++r) {
        T tv = 0;
        std::memcpy(&tv, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
        const int64_t v = static_cast<int64_t>(tv);
        if (!EvalFixedPred(pred.op, pred.in_count, pred.vals, true, v)) continue;
        ++lcnt;
        if (need_sum) lsum += v;
        if (need_minmax) {
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
    }
    cnt_out = lcnt;
    sum_out = lsum;
    min_io = lmin;
    max_io = lmax;
}

static inline bool ZoneMapProvesAllPass(const TzdbChunkDesc &cd,
                                        const TzdbCpuPredItem &pred) {
    if (cd.validity_mode != TZDB_VAL_ALL_VALID || !cd.zone_map.has_min_max ||
        cd.zone_map.is_unsigned != 0u || cd.zone_map.is_floating != 0u) {
        return false;
    }
    const int64_t mn = cd.zone_map.min_i64;
    const int64_t mx = cd.zone_map.max_i64;
    switch (pred.op) {
    case TENZZA_PRED_EQ:
        return mn == pred.vals[0] && mx == pred.vals[0];
    case TENZZA_PRED_NE:
        return pred.vals[0] < mn || pred.vals[0] > mx;
    case TENZZA_PRED_LT:
        return mx < pred.vals[0];
    case TENZZA_PRED_LE:
        return mx <= pred.vals[0];
    case TENZZA_PRED_GT:
        return mn > pred.vals[0];
    case TENZZA_PRED_GE:
        return mn >= pred.vals[0];
    case kCpuPredIsNotNull:
        return true;
    default:
        return false;
    }
}

static inline bool ZoneMapProvesSafeI64Sum(const TzdbChunkDesc &cd, uint8_t elem_bytes) {
    if (cd.row_count > (1u << 28)) {
        return false;
    }
    if (elem_bytes <= 4u) {
        return true;
    }
    return cd.zone_map.has_min_max != 0u && cd.zone_map.is_unsigned == 0u &&
           cd.zone_map.is_floating == 0u &&
           cd.zone_map.min_i64 >= -2147483648LL && cd.zone_map.max_i64 <= 2147483647LL;
}

static inline bool FixedTypeMaxI64(uint8_t logical_type, int64_t &max_out) {
    switch (logical_type) {
    case TZDB_TYPE_BOOL:
    case TZDB_TYPE_UINT8:
        max_out = 255LL;
        return true;
    case TZDB_TYPE_INT8:
        max_out = 127LL;
        return true;
    case TZDB_TYPE_INT16:
        max_out = 32767LL;
        return true;
    case TZDB_TYPE_UINT16:
        max_out = 65535LL;
        return true;
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE:
        max_out = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        return true;
    case TZDB_TYPE_UINT32:
        max_out = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
        return true;
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
        max_out = std::numeric_limits<int64_t>::max();
        return true;
    default:
        return false;
    }
}

template <typename T>
static inline void ReduceRawFixedAllValid(const uint8_t *raw, uint32_t n, bool need_minmax,
                                          __int128 &sum_out, int64_t &min_io, int64_t &max_io) {
    if (!need_minmax) {
        if (sizeof(T) <= 4u && n <= (1u << 28)) {
            int64_t s0 = 0LL, s1 = 0LL, s2 = 0LL, s3 = 0LL;
            uint32_t r = 0u;
            for (; r + 4u <= n; r += 4u) {
                T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                std::memcpy(&v0, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&v1, raw + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                std::memcpy(&v2, raw + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                std::memcpy(&v3, raw + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                s0 += static_cast<int64_t>(v0);
                s1 += static_cast<int64_t>(v1);
                s2 += static_cast<int64_t>(v2);
                s3 += static_cast<int64_t>(v3);
            }
            int64_t stot = (s0 + s1) + (s2 + s3);
            for (; r < n; ++r) {
                T v = 0;
                std::memcpy(&v, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                stot += static_cast<int64_t>(v);
            }
            sum_out = static_cast<__int128>(stot);
            return;
        }
        __int128 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        uint32_t r = 0u;
        for (; r + 4u <= n; r += 4u) {
            T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            std::memcpy(&v0, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&v1, raw + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
            std::memcpy(&v2, raw + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
            std::memcpy(&v3, raw + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
            s0 += static_cast<int64_t>(v0);
            s1 += static_cast<int64_t>(v1);
            s2 += static_cast<int64_t>(v2);
            s3 += static_cast<int64_t>(v3);
        }
        __int128 stot = (s0 + s1) + (s2 + s3);
        for (; r < n; ++r) {
            T v = 0;
            std::memcpy(&v, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            stot += static_cast<int64_t>(v);
        }
        sum_out = stot;
        return;
    }
    int64_t lmin = min_io;
    int64_t lmax = max_io;
    __int128 stot = 0;
    for (uint32_t r = 0u; r < n; ++r) {
        T tv = 0;
        std::memcpy(&tv, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
        const int64_t v = static_cast<int64_t>(tv);
        stot += v;
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    sum_out = stot;
    min_io = lmin;
    max_io = lmax;
}


} // namespace

// Compressed-domain CONSTANT/RLE/RAW_FIXED/FOR_BP/DICT_BP/BYTE_SPLIT/DICT_BYTE_SPLIT fast
// single-column reduction (zero row expansion, zero per-row buffer allocations!).
bool TryReduceSingleColCompressed(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                         const uint8_t *inner, uint32_t inner_len,
                                         const TzdbCpuPredItem *opt_pred, bool need_minmax,
                                         UngroupedAggAccum &acc, bool need_sum) {
    if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) {
        if (opt_pred && opt_pred->op == kCpuPredIsNull) {
            acc.count += cd.row_count;
        }
        return true;
    }
    if (cd.validity_mode != TZDB_VAL_ALL_VALID) return false;
    if (opt_pred && ZoneMapProvesAllPass(cd, *opt_pred)) {
        opt_pred = nullptr;
    }
    if (!opt_pred && !need_sum && !need_minmax) {
        acc.count += cd.row_count;
        return true;
    }
    const uint8_t eff_codec = (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && inner != nullptr)
                                  ? static_cast<uint8_t>(TZDB_INNER_RAW_FIXED)
                                  : cd.inner_codec;
    if (eff_codec == TZDB_INNER_CONSTANT) {
        const uint32_t need = (sc.type_width == 16u) ? 16u : 8u;
        if (!inner || inner_len < need) return false;
        const int64_t v = ReadFixedElemAsI64(inner, sc.logical_type);
        if (!opt_pred || EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
            acc.count += cd.row_count;
            if (need_sum) {
                acc.sum += static_cast<__int128>(v) * static_cast<__int128>(cd.row_count);
            }
            if (v < acc.min_v) acc.min_v = v;
            if (v > acc.max_v) acc.max_v = v;
        }
        return true;
    }
    if (eff_codec == TZDB_INNER_RLE) {
        if (!inner || inner_len < sizeof(TzdbInnerRleHeader)) return false;
        TzdbInnerRleHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t vals_padded = tzdb_align_up_u32(hdr.num_runs * hdr.elem_bytes, 4u);
        const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) + vals_padded +
                              static_cast<uint64_t>(hdr.num_runs) * 4ULL;
        if (hdr.elem_bytes != sc.type_width || need > inner_len) return false;
        const uint8_t *rvals = inner + sizeof(hdr);
        const uint8_t *rlens_ptr = rvals + vals_padded;
        uint64_t lcnt = 0ULL;
        __int128 lsum = 0;
        const bool safe_i64_sum = ZoneMapProvesSafeI64Sum(cd, sc.type_width);
        if (!need_minmax &&
            (!opt_pred || opt_pred->op == TENZZA_PRED_EQ ||
             opt_pred->op == TENZZA_PRED_NE)) {
            bool dispatched = true;
            if (!opt_pred) {
                switch (sc.logical_type) {
                case TZDB_TYPE_BOOL:
                case TZDB_TYPE_UINT8:
                    ReduceRleAllValidNoMinMax<uint8_t>(rvals, rlens_ptr, hdr.num_runs,
                                                       safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_INT8:
                    ReduceRleAllValidNoMinMax<int8_t>(rvals, rlens_ptr, hdr.num_runs, safe_i64_sum,
                                                      lcnt, lsum);
                    break;
                case TZDB_TYPE_INT16:
                    ReduceRleAllValidNoMinMax<int16_t>(rvals, rlens_ptr, hdr.num_runs,
                                                       safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_UINT16:
                    ReduceRleAllValidNoMinMax<uint16_t>(rvals, rlens_ptr, hdr.num_runs,
                                                        safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_INT32:
                case TZDB_TYPE_DATE:
                    ReduceRleAllValidNoMinMax<int32_t>(rvals, rlens_ptr, hdr.num_runs,
                                                       safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_UINT32:
                    ReduceRleAllValidNoMinMax<uint32_t>(rvals, rlens_ptr, hdr.num_runs,
                                                        safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_INT64:
                case TZDB_TYPE_TIMESTAMP:
                case TZDB_TYPE_TIMESTAMP_S:
                case TZDB_TYPE_TIMESTAMP_MS:
                case TZDB_TYPE_TIMESTAMP_NS:
                    ReduceRleAllValidNoMinMax<int64_t>(rvals, rlens_ptr, hdr.num_runs,
                                                       safe_i64_sum, lcnt, lsum);
                    break;
                default:
                    dispatched = false;
                    break;
                }
            } else {
                const bool is_eq = (opt_pred->op == TENZZA_PRED_EQ);
                const int64_t target = opt_pred->vals[0];
                switch (sc.logical_type) {
                case TZDB_TYPE_BOOL:
                case TZDB_TYPE_UINT8:
                    ReduceRleEqNeNoMinMax<uint8_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                   is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                   lsum);
                    break;
                case TZDB_TYPE_INT8:
                    ReduceRleEqNeNoMinMax<int8_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                  is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                  lsum);
                    break;
                case TZDB_TYPE_INT16:
                    ReduceRleEqNeNoMinMax<int16_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                   is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                   lsum);
                    break;
                case TZDB_TYPE_UINT16:
                    ReduceRleEqNeNoMinMax<uint16_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                    is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                    lsum);
                    break;
                case TZDB_TYPE_INT32:
                case TZDB_TYPE_DATE:
                    ReduceRleEqNeNoMinMax<int32_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                   is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                   lsum);
                    break;
                case TZDB_TYPE_UINT32:
                    ReduceRleEqNeNoMinMax<uint32_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                    is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                    lsum);
                    break;
                case TZDB_TYPE_INT64:
                case TZDB_TYPE_TIMESTAMP:
                case TZDB_TYPE_TIMESTAMP_S:
                case TZDB_TYPE_TIMESTAMP_MS:
                case TZDB_TYPE_TIMESTAMP_NS:
                    ReduceRleEqNeNoMinMax<int64_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                   is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                   lsum);
                    break;
                default:
                    dispatched = false;
                    break;
                }
            }
            if (dispatched) {
                acc.count += lcnt;
                acc.sum += lsum;
                return true;
            }
        }
        int64_t lmin = acc.min_v;
        int64_t lmax = acc.max_v;
        for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
            const int64_t v = ReadFixedElemAsI64(rvals + static_cast<size_t>(r) * hdr.elem_bytes,
                                                 sc.logical_type);
            if (opt_pred &&
                !EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
                continue;
            }
            const uint32_t rlen = tzdb_read_u32_le(rlens_ptr + static_cast<size_t>(r) * 4u);
            if (rlen == 0u) continue;
            lcnt += rlen;
            if (need_sum) lsum += static_cast<__int128>(v) * static_cast<__int128>(rlen);
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
        acc.count += lcnt;
        acc.sum += lsum;
        acc.min_v = lmin;
        acc.max_v = lmax;
        return true;
    }
    if (!opt_pred && !need_minmax && eff_codec == TZDB_INNER_BYTE_SPLIT && inner &&
        inner_len >= sizeof(TzdbInnerByteSplitHeader)) {
        TzdbInnerByteSplitHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint64_t pbytes = static_cast<uint64_t>(hdr.active_bytes) * n;
        if (hdr.num_rows != n || hdr.elem_bytes != sc.type_width || hdr.elem_bytes > 8u ||
            hdr.active_bytes == 0u || hdr.active_bytes > hdr.elem_bytes ||
            sizeof(hdr) + pbytes > inner_len) {
            return false;
        }
        const uint8_t *planes = inner + sizeof(hdr);
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) == 0u) {
            // Exact byte-plane summation: sum_r (base + scale * sum_b 2^(8b) * plane[b][r])
            // 4-way unrolled per plane for optimal SIMD auto-vectorization.
            uint8_t base_raw[8];
            std::memcpy(base_raw, &hdr.base_val, 8u);
            const int64_t base_v = ReadFixedElemAsI64(base_raw, sc.logical_type);
            __int128 delta_sum = 0;
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                const uint8_t *pb = planes + static_cast<size_t>(b) * n;
                uint64_t psum = 0ULL;
                if (n <= 16777215u) {
                    uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
                    uint32_t r = 0u;
                    for (; r + 4u <= n; r += 4u) {
                        s0 += pb[r];
                        s1 += pb[r + 1u];
                        s2 += pb[r + 2u];
                        s3 += pb[r + 3u];
                    }
                    uint32_t psum32 = (s0 + s1) + (s2 + s3);
                    for (; r < n; ++r) psum32 += pb[r];
                    psum = static_cast<uint64_t>(psum32);
                } else {
                    for (uint32_t r = 0u; r < n; ++r) psum += pb[r];
                }
                delta_sum += static_cast<__int128>(psum) *
                             static_cast<__int128>(1ULL << (b * 8u));
            }
            acc.count += n;
            acc.sum += static_cast<__int128>(base_v) * static_cast<__int128>(n) +
                       delta_sum * static_cast<__int128>(scale_factor);
            return true;
        } else {
            // Hoisted typed zigzag-delta reduction (zero per-row switch/memcpy).
            __int128 lsum = 0;
            bool ok_zz = true;
            switch (sc.logical_type) {
            case TZDB_TYPE_BOOL:
            case TZDB_TYPE_UINT8:
                lsum = ReduceByteSplitZigZagTyped<uint8_t>(planes, n, hdr.active_bytes,
                                                           hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_INT8:
                lsum = ReduceByteSplitZigZagTyped<int8_t>(planes, n, hdr.active_bytes,
                                                          hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_INT16:
                lsum = ReduceByteSplitZigZagTyped<int16_t>(planes, n, hdr.active_bytes,
                                                           hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_UINT16:
                lsum = ReduceByteSplitZigZagTyped<uint16_t>(planes, n, hdr.active_bytes,
                                                            hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_INT32:
            case TZDB_TYPE_DATE:
                lsum = ReduceByteSplitZigZagTyped<int32_t>(planes, n, hdr.active_bytes,
                                                           hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_UINT32:
                lsum = ReduceByteSplitZigZagTyped<uint32_t>(planes, n, hdr.active_bytes,
                                                            hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_INT64:
            case TZDB_TYPE_TIMESTAMP:
            case TZDB_TYPE_TIMESTAMP_S:
            case TZDB_TYPE_TIMESTAMP_MS:
            case TZDB_TYPE_TIMESTAMP_NS:
                lsum = ReduceByteSplitZigZagTyped<int64_t>(planes, n, hdr.active_bytes,
                                                           hdr.base_val, scale_factor);
                break;
            default:
                ok_zz = false;
                break;
            }
            if (!ok_zz) return false;
            acc.count += n;
            acc.sum += lsum;
            return true;
        }
    }
    if (eff_codec == TZDB_INNER_DICT_BYTE_SPLIT && inner &&
        inner_len >= sizeof(TzdbInnerDictBsHeader)) {
        TzdbInnerDictBsHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint32_t dpadded = tzdb_align_up_u32(hdr.num_dict * hdr.elem_bytes, 8u);
        const uint64_t cbytes = static_cast<uint64_t>(hdr.code_bytes) * n;
        if (hdr.num_dict == 0u || hdr.num_dict > 65536u || hdr.num_rows != n ||
            hdr.elem_bytes != sc.type_width || (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dpadded + cbytes > inner_len) {
            return false;
        }
        const uint8_t *dvals = inner + sizeof(hdr);
        const uint8_t *cp = dvals + dpadded;
        uint64_t lcnt = 0ULL;
        __int128 lsum = 0;
        int64_t lmin = acc.min_v;
        int64_t lmax = acc.max_v;
        if (hdr.code_bytes == 1u) {
            uint32_t h0[256];
            uint32_t h1[256];
            uint32_t h2[256];
            uint32_t h3[256];
            std::memset(h0, 0, sizeof(h0));
            std::memset(h1, 0, sizeof(h1));
            std::memset(h2, 0, sizeof(h2));
            std::memset(h3, 0, sizeof(h3));
            uint32_t r = 0u;
            for (; r + 4u <= n; r += 4u) {
                h0[cp[r]] += 1u;
                h1[cp[r + 1u]] += 1u;
                h2[cp[r + 2u]] += 1u;
                h3[cp[r + 3u]] += 1u;
            }
            for (; r < n; ++r) h0[cp[r]] += 1u;
            for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
                const uint32_t cnt = h0[d] + h1[d] + h2[d] + h3[d];
                if (cnt == 0u) continue;
                const int64_t v =
                    ReadFixedElemAsI64(dvals + static_cast<size_t>(d) * hdr.elem_bytes,
                                       sc.logical_type);
                if (opt_pred &&
                    !EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
                    continue;
                }
                lcnt += cnt;
                if (need_sum) lsum += static_cast<__int128>(v) * static_cast<__int128>(cnt);
                if (v < lmin) lmin = v;
                if (v > lmax) lmax = v;
            }
        } else {
            std::vector<uint32_t> hist(hdr.num_dict, 0u);
            const uint8_t *cp1 = cp + n;
            uint32_t r = 0u;
            for (; r + 4u <= n; r += 4u) {
                const uint32_t c0 =
                    static_cast<uint32_t>(cp[r]) | (static_cast<uint32_t>(cp1[r]) << 8u);
                const uint32_t c1 = static_cast<uint32_t>(cp[r + 1u]) |
                                    (static_cast<uint32_t>(cp1[r + 1u]) << 8u);
                const uint32_t c2 = static_cast<uint32_t>(cp[r + 2u]) |
                                    (static_cast<uint32_t>(cp1[r + 2u]) << 8u);
                const uint32_t c3 = static_cast<uint32_t>(cp[r + 3u]) |
                                    (static_cast<uint32_t>(cp1[r + 3u]) << 8u);
                if (c0 < hdr.num_dict) hist[c0] += 1u;
                if (c1 < hdr.num_dict) hist[c1] += 1u;
                if (c2 < hdr.num_dict) hist[c2] += 1u;
                if (c3 < hdr.num_dict) hist[c3] += 1u;
            }
            for (; r < n; ++r) {
                const uint32_t code =
                    static_cast<uint32_t>(cp[r]) | (static_cast<uint32_t>(cp1[r]) << 8u);
                if (code < hdr.num_dict) hist[code] += 1u;
            }
            for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
                if (hist[d] == 0u) continue;
                const int64_t v =
                    ReadFixedElemAsI64(dvals + static_cast<size_t>(d) * hdr.elem_bytes,
                                       sc.logical_type);
                if (opt_pred &&
                    !EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
                    continue;
                }
                lcnt += hist[d];
                if (need_sum) lsum += static_cast<__int128>(v) * static_cast<__int128>(hist[d]);
                if (v < lmin) lmin = v;
                if (v > lmax) lmax = v;
            }
        }
        acc.count += lcnt;
        acc.sum += lsum;
        acc.min_v = lmin;
        acc.max_v = lmax;
        return true;
    }
    if (eff_codec == TZDB_INNER_RAW_FIXED && inner &&
        inner_len >= sizeof(TzdbInnerRawFixedHeader)) {
        TzdbInnerRawFixedHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const size_t data_bytes = static_cast<size_t>(n) * static_cast<size_t>(sc.type_width);
        if (hdr.num_rows != n || hdr.elem_bytes != sc.type_width ||
            sizeof(hdr) + data_bytes > inner_len) {
            return false;
        }
        const uint8_t *raw = inner + sizeof(hdr);
        uint64_t lcnt = n;
        __int128 lsum = 0;
        int64_t lmin = acc.min_v;
        int64_t lmax = acc.max_v;
        if (!opt_pred) {
            switch (sc.logical_type) {
            case TZDB_TYPE_BOOL:
            case TZDB_TYPE_UINT8:
                ReduceRawFixedAllValid<uint8_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT8:
                ReduceRawFixedAllValid<int8_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT16:
                ReduceRawFixedAllValid<int16_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_UINT16:
                ReduceRawFixedAllValid<uint16_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT32:
            case TZDB_TYPE_DATE:
                ReduceRawFixedAllValid<int32_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_UINT32:
                ReduceRawFixedAllValid<uint32_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT64:
            case TZDB_TYPE_TIMESTAMP:
            case TZDB_TYPE_TIMESTAMP_S:
            case TZDB_TYPE_TIMESTAMP_MS:
            case TZDB_TYPE_TIMESTAMP_NS:
                ReduceRawFixedAllValid<int64_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            default:
                return false;
            }
        } else {
            switch (sc.logical_type) {
            case TZDB_TYPE_BOOL:
            case TZDB_TYPE_UINT8:
                ReduceRawFixedPredTyped<uint8_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                 lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT8:
                ReduceRawFixedPredTyped<int8_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT16:
                ReduceRawFixedPredTyped<int16_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                 lsum, lmin, lmax);
                break;
            case TZDB_TYPE_UINT16:
                ReduceRawFixedPredTyped<uint16_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                  lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT32:
            case TZDB_TYPE_DATE:
                ReduceRawFixedPredTyped<int32_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                 lsum, lmin, lmax);
                break;
            case TZDB_TYPE_UINT32:
                ReduceRawFixedPredTyped<uint32_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                  lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT64:
            case TZDB_TYPE_TIMESTAMP:
            case TZDB_TYPE_TIMESTAMP_S:
            case TZDB_TYPE_TIMESTAMP_MS:
            case TZDB_TYPE_TIMESTAMP_NS:
                ReduceRawFixedPredTyped<int64_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                 lsum, lmin, lmax);
                break;
            default:
                return false;
            }
        }
        acc.count += lcnt;
        acc.sum += lsum;
        acc.min_v = lmin;
        acc.max_v = lmax;
        return true;
    }
    if (eff_codec == TZDB_INNER_FOR_BP && inner &&
        inner_len >= sizeof(TzdbInnerForBpHeader)) {
        TzdbInnerForBpHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint32_t bw = hdr.bit_width;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, bw);
        int64_t type_max = 0LL;
        if (hdr.num_rows != n || hdr.elem_bytes != sc.type_width || bw > 64u ||
            sizeof(hdr) + pbytes > inner_len || !FixedTypeMaxI64(sc.logical_type, type_max)) {
            return false;
        }
        uint8_t base_raw[8];
        std::memcpy(base_raw, &hdr.base_val, 8u);
        const int64_t base_v = ReadFixedElemAsI64(base_raw, sc.logical_type);
        if (bw == 0u) {
            if (!opt_pred ||
                EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, base_v)) {
                acc.count += n;
                if (need_sum) {
                    acc.sum += static_cast<__int128>(base_v) * static_cast<__int128>(n);
                }
                if (base_v < acc.min_v) acc.min_v = base_v;
                if (base_v > acc.max_v) acc.max_v = base_v;
            }
            return true;
        }
        const uint8_t *packed = inner + sizeof(hdr);
        if (bw == 1u &&
            static_cast<__int128>(base_v) + 1 <= static_cast<__int128>(type_max)) {
            const uint32_t full_words = n >> 6u;
            uint64_t ones = 0ULL;
            for (uint32_t w = 0u; w < full_words; ++w) {
                uint64_t word = 0ULL;
                std::memcpy(&word, packed + static_cast<size_t>(w) * 8u, 8u);
                ones += static_cast<uint64_t>(__builtin_popcountll(word));
            }
            const uint32_t rem = n & 63u;
            if (rem > 0u) {
                const uint32_t byte_off = full_words * 8u;
                const uint32_t avail_bytes = pbytes - byte_off;
                uint64_t tail_word = 0ULL;
                std::memcpy(&tail_word, packed + byte_off, std::min<uint32_t>(8u, avail_bytes));
                tail_word &= (1ULL << rem) - 1ULL;
                ones += static_cast<uint64_t>(__builtin_popcountll(tail_word));
            }
            const uint64_t zeros = static_cast<uint64_t>(n) - ones;
            const int64_t v0 = base_v;
            const int64_t v1 = base_v + 1LL;
            if (zeros > 0ULL &&
                (!opt_pred ||
                 EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v0))) {
                acc.count += zeros;
                if (need_sum) acc.sum += static_cast<__int128>(v0) * static_cast<__int128>(zeros);
                if (v0 < acc.min_v) acc.min_v = v0;
                if (v0 > acc.max_v) acc.max_v = v0;
            }
            if (ones > 0ULL &&
                (!opt_pred ||
                 EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v1))) {
                acc.count += ones;
                if (need_sum) acc.sum += static_cast<__int128>(v1) * static_cast<__int128>(ones);
                if (v1 < acc.min_v) acc.min_v = v1;
                if (v1 > acc.max_v) acc.max_v = v1;
            }
            return true;
        }
        if (opt_pred != nullptr) {
            return false;
        }
        if (bw == 64u) {
            if (sc.type_width != 8u) return false;
            uint64_t base_u = 0ULL;
            std::memcpy(&base_u, &hdr.base_val, 8u);
            __int128 lsum = 0;
            int64_t lmin = acc.min_v;
            int64_t lmax = acc.max_v;
            for (uint32_t r = 0u; r < n; ++r) {
                uint64_t d = 0ULL;
                std::memcpy(&d, packed + static_cast<size_t>(r) * 8u, 8u);
                const int64_t v = static_cast<int64_t>(base_u + d);
                lsum += v;
                if (need_minmax) {
                    if (v < lmin) lmin = v;
                    if (v > lmax) lmax = v;
                }
            }
            acc.count += n;
            acc.sum += lsum;
            if (need_minmax) {
                acc.min_v = lmin;
                acc.max_v = lmax;
            }
            return true;
        }
        const uint64_t max_possible = (1ULL << bw) - 1ULL;
        if (static_cast<__int128>(base_v) + static_cast<__int128>(max_possible) >
            static_cast<__int128>(type_max)) {
            return false;
        }
        __int128 delta_sum = 0;
        uint64_t min_d = std::numeric_limits<uint64_t>::max();
        uint64_t max_d = 0ULL;
        if (!need_minmax && (bw == 8u || bw == 16u || bw == 32u)) {
            if (bw == 8u) {
                uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
                uint32_t r = 0u;
                for (; r + 4u <= n; r += 4u) {
                    s0 += packed[r];
                    s1 += packed[r + 1u];
                    s2 += packed[r + 2u];
                    s3 += packed[r + 3u];
                }
                uint64_t dsum = (s0 + s1) + (s2 + s3);
                for (; r < n; ++r) dsum += packed[r];
                delta_sum = static_cast<__int128>(dsum);
            } else if (bw == 16u) {
                uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
                uint32_t r = 0u;
                for (; r + 4u <= n; r += 4u) {
                    uint16_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    std::memcpy(&a0, packed + static_cast<size_t>(r) * 2u, 2u);
                    std::memcpy(&a1, packed + static_cast<size_t>(r + 1u) * 2u, 2u);
                    std::memcpy(&a2, packed + static_cast<size_t>(r + 2u) * 2u, 2u);
                    std::memcpy(&a3, packed + static_cast<size_t>(r + 3u) * 2u, 2u);
                    s0 += a0;
                    s1 += a1;
                    s2 += a2;
                    s3 += a3;
                }
                uint64_t dsum = (s0 + s1) + (s2 + s3);
                for (; r < n; ++r) {
                    uint16_t a = 0u;
                    std::memcpy(&a, packed + static_cast<size_t>(r) * 2u, 2u);
                    dsum += a;
                }
                delta_sum = static_cast<__int128>(dsum);
            } else {
                uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
                uint32_t r = 0u;
                for (; r + 4u <= n; r += 4u) {
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    std::memcpy(&a0, packed + static_cast<size_t>(r) * 4u, 4u);
                    std::memcpy(&a1, packed + static_cast<size_t>(r + 1u) * 4u, 4u);
                    std::memcpy(&a2, packed + static_cast<size_t>(r + 2u) * 4u, 4u);
                    std::memcpy(&a3, packed + static_cast<size_t>(r + 3u) * 4u, 4u);
                    s0 += a0;
                    s1 += a1;
                    s2 += a2;
                    s3 += a3;
                }
                uint64_t dsum = (s0 + s1) + (s2 + s3);
                for (; r < n; ++r) {
                    uint32_t a = 0u;
                    std::memcpy(&a, packed + static_cast<size_t>(r) * 4u, 4u);
                    dsum += a;
                }
                delta_sum = static_cast<__int128>(dsum);
            }
        } else if (bw <= 32u) {
            const uint32_t nwords = pbytes / 4u;
            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            uint64_t bitbuf = 0ULL;
            uint32_t avail = 0u;
            uint32_t widx = 0u;
            if (!need_minmax && n <= (1u << 30)) {
                uint64_t dsum64 = 0ULL;
                for (uint32_t r = 0u; r < n; ++r) {
                    if (avail < bw) {
                        uint32_t w = 0u;
                        if (widx < nwords) {
                            std::memcpy(&w, packed + static_cast<size_t>(widx) * 4u, 4u);
                            ++widx;
                        }
                        bitbuf |= static_cast<uint64_t>(w) << avail;
                        avail += 32u;
                    }
                    dsum64 += (bitbuf & mask);
                    bitbuf >>= bw;
                    avail -= bw;
                }
                delta_sum = static_cast<__int128>(dsum64);
            } else {
                for (uint32_t r = 0u; r < n; ++r) {
                    if (avail < bw) {
                        uint32_t w = 0u;
                        if (widx < nwords) {
                            std::memcpy(&w, packed + static_cast<size_t>(widx) * 4u, 4u);
                            ++widx;
                        }
                        bitbuf |= static_cast<uint64_t>(w) << avail;
                        avail += 32u;
                    }
                    const uint64_t d = bitbuf & mask;
                    bitbuf >>= bw;
                    avail -= bw;
                    delta_sum += static_cast<__int128>(d);
                    if (d < min_d) min_d = d;
                    if (d > max_d) max_d = d;
                }
            }
        } else {
            const uint64_t mask = (1ULL << bw) - 1ULL;
            for (uint32_t r = 0u; r < n; ++r) {
                const uint64_t bp = static_cast<uint64_t>(r) * bw;
                const uint32_t wi = static_cast<uint32_t>(bp >> 6u);
                const uint32_t sh = static_cast<uint32_t>(bp & 63ULL);
                uint64_t w0 = 0ULL;
                std::memcpy(&w0, packed + static_cast<size_t>(wi) * 8u, 8u);
                uint64_t v = w0 >> sh;
                if (sh + bw > 64u) {
                    uint64_t w1 = 0ULL;
                    std::memcpy(&w1, packed + static_cast<size_t>(wi + 1u) * 8u, 8u);
                    v |= (w1 << (64u - sh));
                }
                const uint64_t d = v & mask;
                delta_sum += static_cast<__int128>(d);
                if (need_minmax) {
                    if (d < min_d) min_d = d;
                    if (d > max_d) max_d = d;
                }
            }
        }
        acc.count += n;
        acc.sum += static_cast<__int128>(base_v) * static_cast<__int128>(n) + delta_sum;
        if (need_minmax) {
            const int64_t mn = base_v + static_cast<int64_t>(min_d);
            const int64_t mx = base_v + static_cast<int64_t>(max_d);
            if (mn < acc.min_v) acc.min_v = mn;
            if (mx > acc.max_v) acc.max_v = mx;
        }
        return true;
    }
    if (eff_codec == TZDB_INNER_DICT_BP && inner &&
        inner_len >= sizeof(TzdbInnerDictBpHeader)) {
        TzdbInnerDictBpHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * sc.type_width, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != sc.type_width ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes > inner_len) {
            return false;
        }
        const uint8_t *dvals = inner + sizeof(hdr);
        const uint8_t *packed = dvals + dict_padded;
        uint32_t stack_hist[256];
        std::vector<uint32_t> heap_hist;
        uint32_t *hist = nullptr;
        if (hdr.num_dict <= 256u) {
            std::memset(stack_hist, 0, sizeof(uint32_t) * hdr.num_dict);
            hist = stack_hist;
        } else {
            heap_hist.assign(hdr.num_dict, 0u);
            hist = heap_hist.data();
        }
        const uint32_t bw = hdr.bit_width;
        if (bw == 0u) {
            hist[0] = n;
        } else {
            const uint32_t nwords = pbytes / 4u;
            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            uint64_t bitbuf = 0ULL;
            uint32_t avail = 0u;
            uint32_t widx = 0u;
            for (uint32_t r = 0u; r < n; ++r) {
                if (avail < bw) {
                    uint32_t w = 0u;
                    if (widx < nwords) {
                        std::memcpy(&w, packed + static_cast<size_t>(widx) * 4u, 4u);
                        ++widx;
                    }
                    bitbuf |= static_cast<uint64_t>(w) << avail;
                    avail += 32u;
                }
                const uint32_t code = static_cast<uint32_t>(bitbuf & mask);
                bitbuf >>= bw;
                avail -= bw;
                if (code >= hdr.num_dict) return false;
                hist[code] += 1u;
            }
        }
        uint64_t lcnt = 0ULL;
        __int128 lsum = 0;
        int64_t lmin = acc.min_v;
        int64_t lmax = acc.max_v;
        for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
            if (hist[d] == 0u) continue;
            const int64_t v =
                ReadFixedElemAsI64(dvals + static_cast<size_t>(d) * sc.type_width,
                                   sc.logical_type);
            if (opt_pred &&
                !EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
                continue;
            }
            lcnt += hist[d];
            if (need_sum) lsum += static_cast<__int128>(v) * static_cast<__int128>(hist[d]);
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
        acc.count += lcnt;
        acc.sum += lsum;
        acc.min_v = lmin;
        acc.max_v = lmax;
        return true;
    }
    return false;
}


} // namespace tzdb_cpu_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
