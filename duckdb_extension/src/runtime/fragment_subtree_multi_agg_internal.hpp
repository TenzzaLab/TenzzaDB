// SPDX-License-Identifier: Apache-2.0
// Internal helpers shared between fragment_subtree_multi_agg_match.cpp and
// fragment_subtree_multi_agg_exec.cpp. Schema-agnostic, strict -std=c++11.
#pragma once

#include "runtime/fragment_subtree_multi_agg.hpp"

#include "duckdb/common/types.hpp"

#include <cstdint>

namespace duckdb {

class ClientContext;
class DuckTableEntry;

namespace tqex {
namespace subtree_multi_agg_detail {

// Environment policy helpers:
//   TQEX_GPU_SUBTREE_PUSHDOWN, TQEX_GPU_COLUMN_STORE,
//   TQEX_GPU_SUBTREE_MIN_ROWS (default 100000),
//   TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK, FORCE_CPU_FALLBACK.
bool SubtreeMultiAggPushdownEnabled();
uint64_t SubtreeMultiAggMinRows();
bool SubtreeMultiAggForceCpuFallback();
bool DeviceAllowsGpu0(ClientContext &context);

// Fast-only GPU column store resolution (libtqex_rocm_fast.so only; never loads LibTorch).
const tqex_gpu_store::GpuColumnStoreAPI *ResolveSubtreeGpuStore();

// Checkpointed read-only DuckDB storage eligibility & bit-exact resident table hash.
bool IsReadOnlyCheckpointedTableForSubtree(ClientContext &ctx, DuckTableEntry &dt);
uint64_t ComputeSubtreeGpuTableHash(DuckTableEntry &dt);

inline bool IsSupportedFixedIntegralType(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
        return true;
    default:
        return false;
    }
}

inline bool IsSupportedFixedColumnType(LogicalTypeId id) {
    return IsSupportedFixedIntegralType(id) ||
           id == LogicalTypeId::DATE ||
           id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ;
}

inline int32_t SignedUploadWidthBytes(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::UTINYINT: return 2; // UTINYINT widened losslessly to int16_t
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::USMALLINT: return 4; // USMALLINT widened losslessly to int32_t
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::UINTEGER: return 8; // UINTEGER widened losslessly to int64_t
    default: return 0;
    }
}

inline bool IsResidentFixedLayout(int32_t layout) {
    return layout == tqex_gpu_store::COL_FIXED_COMP ||
           layout == tqex_gpu_store::COL_FIXED;
}

inline int SignedIntRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT: return 2;
    case LogicalTypeId::INTEGER: return 3;
    case LogicalTypeId::BIGINT: return 4;
    case LogicalTypeId::HUGEINT: return 5;
    default: return 0;
    }
}

inline int UnsignedIntRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::UTINYINT: return 1;
    case LogicalTypeId::USMALLINT: return 2;
    case LogicalTypeId::UINTEGER: return 3;
    case LogicalTypeId::UBIGINT: return 4;
    case LogicalTypeId::UHUGEINT: return 5;
    default: return 0;
    }
}

inline bool IsLosslessWideningIntCast(LogicalTypeId src, LogicalTypeId dst) {
    if (src == dst) {
        return IsSupportedFixedIntegralType(src);
    }
    const int sr = SignedIntRank(src);
    if (sr > 0) {
        return SignedIntRank(dst) >= sr;
    }
    const int usr = UnsignedIntRank(src);
    if (usr > 0 && usr <= 3) { // UTINYINT, USMALLINT, UINTEGER
        return UnsignedIntRank(dst) >= usr || SignedIntRank(dst) > usr;
    }
    return false;
}

inline void CivilFromDaysHost(int64_t z_in, int64_t &y_out, int64_t &m_out, int64_t &d_out) {
    const int64_t z = z_in + 719468LL;
    const int64_t era = (z >= 0LL ? z : z - 146096LL) / 146097LL;
    const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
    const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    const uint64_t d = doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL;
    const uint64_t m = (mp < 10ULL) ? (mp + 3ULL) : (mp - 9ULL);
    y_out = y + (m <= 2ULL ? 1LL : 0LL);
    m_out = static_cast<int64_t>(m);
    d_out = static_cast<int64_t>(d);
}

inline bool EvalPredHost(int64_t v, int32_t op, int64_t cmp) {
    switch (op) {
    case tqex_gpu_store::MA_PRED_EQ: return v == cmp;
    case tqex_gpu_store::MA_PRED_NE: return v != cmp;
    case tqex_gpu_store::MA_PRED_LT: return v < cmp;
    case tqex_gpu_store::MA_PRED_LE: return v <= cmp;
    case tqex_gpu_store::MA_PRED_GT: return v > cmp;
    case tqex_gpu_store::MA_PRED_GE: return v >= cmp;
    default: return false;
    }
}

inline int64_t ApplyTransformHost(int64_t v, int32_t tr, int64_t cmp_val) {
    switch (tr) {
    case tqex_gpu_store::MA_KEY_IDENTITY: return v;
    case tqex_gpu_store::MA_KEY_TS_HOUR: {
        const int64_t kUsPerHour = 3600000000LL;
        const int64_t hrs = (v >= 0LL) ? (v / kUsPerHour) : (((v + 1LL) / kUsPerHour) - 1LL);
        const int64_t h = hrs % 24LL;
        return (h < 0LL) ? (h + 24LL) : h;
    }
    case tqex_gpu_store::MA_KEY_TS_MINUTE: {
        const int64_t kUsPerMin = 60000000LL;
        const int64_t mins = (v >= 0LL) ? (v / kUsPerMin) : (((v + 1LL) / kUsPerMin) - 1LL);
        const int64_t m = mins % 60LL;
        return (m < 0LL) ? (m + 60LL) : m;
    }
    case tqex_gpu_store::MA_KEY_DATE_DAY: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDaysHost(v, y, m, d);
        return d;
    }
    case tqex_gpu_store::MA_KEY_DATE_MONTH: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDaysHost(v, y, m, d);
        return m;
    }
    case tqex_gpu_store::MA_KEY_DATE_YEAR: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDaysHost(v, y, m, d);
        return y;
    }
    case tqex_gpu_store::MA_KEY_COND_NE: return (v != cmp_val) ? 1LL : 0LL;
    case tqex_gpu_store::MA_KEY_COND_EQ: return (v == cmp_val) ? 1LL : 0LL;
    case tqex_gpu_store::MA_KEY_COND_GT: return (v > cmp_val) ? 1LL : 0LL;
    case tqex_gpu_store::MA_KEY_COND_GE: return (v >= cmp_val) ? 1LL : 0LL;
    case tqex_gpu_store::MA_KEY_COND_LT: return (v < cmp_val) ? 1LL : 0LL;
    case tqex_gpu_store::MA_KEY_COND_LE: return (v <= cmp_val) ? 1LL : 0LL;
    default: return v;
    }
}

inline void AddI128Host(uint64_t &lo, int64_t &hi, int64_t v) {
    const uint64_t u = static_cast<uint64_t>(v);
    const uint64_t nlo = lo + u;
    const int64_t carry = (nlo < lo) ? 1LL : 0LL;
    lo = nlo;
    hi += (v < 0LL ? -1LL : 0LL) + carry;
}

inline void AddI128PairHost(uint64_t &lo, int64_t &hi, uint64_t d_lo, int64_t d_hi) {
    const uint64_t nlo = lo + d_lo;
    const int64_t carry = (nlo < lo) ? 1LL : 0LL;
    lo = nlo;
    hi += d_hi + carry;
}

} // namespace subtree_multi_agg_detail
} // namespace tqex
} // namespace duckdb
