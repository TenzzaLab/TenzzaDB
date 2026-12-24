// SPDX-License-Identifier: Apache-2.0
// Internal parameter packs, device primitives, and kernel launcher declarations for
// resident GPU grouped fixed multi-agg (split from tenzza_gpu_grouped_multi_agg.hip).
#pragma once

#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"
#include "tenzza_agg_api.h"

namespace tenzza::storage::internal {
namespace res_multi_agg {

constexpr uint32_t kMultiAggMaxProbes = 512u;
constexpr uint32_t kDirectMaxSlots = 65536u;
constexpr uint32_t kDirectSmemMaxSlots = 512u;
constexpr size_t kDirectSmemMaxBytes = 32768u;
constexpr uint32_t kInlineDistMaxGroups = 256u;
constexpr uint64_t kInlineDistMaxTotalSlots = 1ULL << 25;   // 256 MiB
constexpr uint64_t kInlineDistMaxPerGroup = 1ULL << 23;     // 64 MiB
constexpr size_t kSinglePassMemBudgetBytes = 768ULL << 20;  // 768 MiB

#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
template <class T>
__device__ __forceinline__ T MaAtomicLoadRelaxedAgent(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
template <class T>
__device__ __forceinline__ T MaAtomicLoadRelaxedAgent(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

// ============================================================================
// 0. Portable RAII Temporary Device Buffer (Zero VRAM Leaks)
// ============================================================================
struct ResFixedDevBufAdapter : private tenzza::runtime::StreamScopedDeviceBuf {
    using Base = tenzza::runtime::StreamScopedDeviceBuf;
    using Base::ptr;
    using Base::Reset;

    ResFixedDevBufAdapter() noexcept = default;
    ResFixedDevBufAdapter(const ResFixedDevBufAdapter &) = delete;
    ResFixedDevBufAdapter &operator=(const ResFixedDevBufAdapter &) = delete;
    ~ResFixedDevBufAdapter() = default;

    bool Alloc(size_t bytes, hipStream_t s) {
        Reset();
        if (bytes == 0u) return true;
        int cur = 0;
        if (hipGetDevice(&cur) != hipSuccess || cur < 0) {
            (void)hipGetLastError();
            cur = 0;
        }
        return Base::Alloc(static_cast<uint64_t>(bytes), static_cast<int32_t>(cur), s);
    }
};
using ScopedDevBuf = ResFixedDevBufAdapter;

inline uint32_t PopcountU64Host(uint64_t x) {
    return static_cast<uint32_t>(__builtin_popcountll(x));
}

inline uint64_t NextPow2U64(uint64_t v) {
    uint64_t p = 1ULL;
    while (p < v && p < (1ULL << 62)) p <<= 1u;
    return p;
}

// ============================================================================
// 1. Portable Calendar, Transform, Predicate & 128-bit Signed Sum Primitives
// ============================================================================

// Howard Hinnant's exact branchless civil_from_days (proleptic Gregorian calendar,
// z_in = signed days since 1970-01-01).
__host__ __device__ __forceinline__ void CivilFromDays(int64_t z_in,
                                                       int64_t &y_out,
                                                       int64_t &m_out,
                                                       int64_t &d_out) {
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

__host__ __device__ __forceinline__ bool EvalMultiCmpVal(int64_t v, int32_t op, int64_t cmp) {
    switch (op) {
    case TENZZA_MA_PRED_EQ: return v == cmp;
    case TENZZA_MA_PRED_NE: return v != cmp;
    case TENZZA_MA_PRED_LT: return v < cmp;
    case TENZZA_MA_PRED_LE: return v <= cmp;
    case TENZZA_MA_PRED_GT: return v > cmp;
    case TENZZA_MA_PRED_GE: return v >= cmp;
    default: return false;
    }
}

__host__ __device__ __forceinline__ int64_t ApplyMultiKeyTransform(int64_t v, int32_t tr,
                                                                   int64_t cmp_val) {
    switch (tr) {
    case TENZZA_MA_KEY_IDENTITY:
        return v;
    case TENZZA_MA_KEY_TS_HOUR: {
        constexpr int64_t kUsPerHour = 3600000000LL;
        const int64_t hrs = (v >= 0LL) ? (v / kUsPerHour) : (((v + 1LL) / kUsPerHour) - 1LL);
        const int64_t h = hrs % 24LL;
        return (h < 0LL) ? (h + 24LL) : h;
    }
    case TENZZA_MA_KEY_TS_MINUTE: {
        constexpr int64_t kUsPerMin = 60000000LL;
        const int64_t mins = (v >= 0LL) ? (v / kUsPerMin) : (((v + 1LL) / kUsPerMin) - 1LL);
        const int64_t m = mins % 60LL;
        return (m < 0LL) ? (m + 60LL) : m;
    }
    case TENZZA_MA_KEY_DATE_DAY: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDays(v, y, m, d);
        return d;
    }
    case TENZZA_MA_KEY_DATE_MONTH: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDays(v, y, m, d);
        return m;
    }
    case TENZZA_MA_KEY_DATE_YEAR: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDays(v, y, m, d);
        return y;
    }
    case TENZZA_MA_KEY_COND_NE: return (v != cmp_val) ? 1LL : 0LL;
    case TENZZA_MA_KEY_COND_EQ: return (v == cmp_val) ? 1LL : 0LL;
    case TENZZA_MA_KEY_COND_GT: return (v > cmp_val) ? 1LL : 0LL;
    case TENZZA_MA_KEY_COND_GE: return (v >= cmp_val) ? 1LL : 0LL;
    case TENZZA_MA_KEY_COND_LT: return (v < cmp_val) ? 1LL : 0LL;
    case TENZZA_MA_KEY_COND_LE: return (v <= cmp_val) ? 1LL : 0LL;
    default:
        return v;
    }
}

__device__ __forceinline__ void AddI128Local(uint64_t &lo, int64_t &hi, int64_t v) {
    const uint64_t u = static_cast<uint64_t>(v);
    const uint64_t nlo = lo + u;
    const int64_t carry = (nlo < lo) ? 1LL : 0LL;
    lo = nlo;
    hi += (v < 0LL ? -1LL : 0LL) + carry;
}

__device__ __forceinline__ void AddI128PairLocal(uint64_t &lo, int64_t &hi,
                                                 uint64_t d_lo, int64_t d_hi) {
    const uint64_t nlo = lo + d_lo;
    const int64_t carry = (nlo < lo) ? 1LL : 0LL;
    lo = nlo;
    hi += d_hi + carry;
}

__device__ __forceinline__ void AtomicAddI128(uint64_t *lo_ptr, int64_t *hi_ptr, int64_t v) {
    const uint64_t u = static_cast<uint64_t>(v);
    const uint64_t old = static_cast<uint64_t>(
        atomicAdd(reinterpret_cast<U64 *>(lo_ptr), static_cast<U64>(u)));
    const int64_t carry = ((old + u) < old) ? 1LL : 0LL;
    const int64_t hi_add = (v < 0LL ? -1LL : 0LL) + carry;
    if (hi_add != 0LL) {
        atomicAdd(reinterpret_cast<U64 *>(hi_ptr), static_cast<U64>(hi_add));
    }
}

__device__ __forceinline__ void AtomicAddI128Pair(uint64_t *lo_ptr, int64_t *hi_ptr,
                                                  uint64_t d_lo, int64_t d_hi) {
    int64_t hi_add = d_hi;
    if (d_lo != 0ULL) {
        const uint64_t old = static_cast<uint64_t>(
            atomicAdd(reinterpret_cast<U64 *>(lo_ptr), static_cast<U64>(d_lo)));
        if ((old + d_lo) < old) hi_add += 1LL;
    }
    if (hi_add != 0LL) {
        atomicAdd(reinterpret_cast<U64 *>(hi_ptr), static_cast<U64>(hi_add));
    }
}

// ============================================================================
// 2. Constant-Memory Kernel Parameter Packs
// ============================================================================
struct DevFilterItem {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    int64_t val = 0;
    int32_t pred_op = 0;
    uint8_t width = 8;
    uint8_t _pad[3]{};
};

struct DevFilterPack {
    uint32_t num_filters = 0;
    uint32_t _pad = 0;
    DevFilterItem items[TENZZA_RES_MULTI_AGG_MAX_FILTERS]{};
};

struct DevKeyItem {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    int64_t cmp_val = 0;
    int32_t transform = 0;
    uint8_t width = 8;
    uint8_t _pad[3]{};
};

struct DevKeyPack {
    uint32_t num_keys = 0;
    uint32_t _pad = 0;
    DevKeyItem items[TENZZA_RES_MULTI_AGG_MAX_KEYS]{};
};

struct DevDirectKeyDesc {
    uint32_t num_keys = 0;
    uint32_t total_slots = 0;
    int64_t base[TENZZA_RES_MULTI_AGG_MAX_KEYS]{};
    uint32_t span[TENZZA_RES_MULTI_AGG_MAX_KEYS]{};
    uint32_t stride[TENZZA_RES_MULTI_AGG_MAX_KEYS]{};
};

struct DevAggItem {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    int64_t aux_val = 0;
    int64_t zmin = 0;
    int32_t kind = 0;
    int32_t aux_op = 0;
    int8_t lo_idx = -1;
    int8_t hi_idx = -1;
    int8_t cnt_idx = -1;
    uint8_t width = 8;
    uint8_t is_small_distinct = 0;
    uint8_t is_arb_distinct = 0;
    uint8_t _pad[2]{};
};

struct DevAggPack {
    uint32_t num_aggs = 0;
    uint32_t num_lo = 0;
    uint32_t num_hi = 0;
    uint32_t num_cnt = 0;
    DevAggItem items[TENZZA_RES_MULTI_AGG_MAX_AGGS]{};
};

struct DevBlockDomain {
    const uint32_t *d_active_blks = nullptr;
    uint32_t num_active_blks = 0;
    uint32_t sub_shift = 0;
    uint32_t sub_rows = 65536u;
    uint32_t _pad = 0;
    uint64_t row_count = 0;
};

inline DevBlockDomain MakeMultiBlockDomain(const uint32_t *d_active_blks,
                                                  uint32_t num_active_blks,
                                                  uint64_t row_count) {
    DevBlockDomain d{};
    d.d_active_blks = d_active_blks;
    d.num_active_blks = num_active_blks;
    d.sub_shift = (num_active_blks <= 1024u) ? 2u : 0u;
    d.sub_rows = (d.sub_shift == 2u) ? 16384u : 65536u;
    d.row_count = row_count;
    return d;
}

inline uint32_t BlockDomainGrid(const DevBlockDomain &dom) {
    return dom.num_active_blks << dom.sub_shift;
}

__device__ __forceinline__ void BlockRowRange(const DevBlockDomain &dom,
                                              uint64_t &r_start,
                                              uint64_t &r_end) {
    const uint32_t blk_idx = blockIdx.x >> dom.sub_shift;
    const uint32_t sub = blockIdx.x & ((1u << dom.sub_shift) - 1u);
    const uint32_t blk_id = dom.d_active_blks[blk_idx];
    r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
              static_cast<uint64_t>(sub) * static_cast<uint64_t>(dom.sub_rows);
    r_end = r_start + static_cast<uint64_t>(dom.sub_rows);
    if (r_end > dom.row_count) r_end = dom.row_count;
}

__device__ __forceinline__ bool EvalMultiFiltersDev(const DevFilterPack &fp, uint64_t r) {
    for (uint32_t f = 0u; f < fp.num_filters; ++f) {
        const DevFilterItem &it = fp.items[f];
        const bool is_null = (it.d_valid != nullptr && it.d_valid[r] == 0u);
        if (it.pred_op == TENZZA_MA_PRED_IS_NULL) {
            if (!is_null) return false;
            continue;
        }
        if (it.pred_op == TENZZA_MA_PRED_IS_NOT_NULL) {
            if (is_null) return false;
            continue;
        }
        if (is_null) return false;
        const int64_t v = ReadFixedValDev(it.d_data, it.width, r);
        if (!EvalMultiCmpVal(v, it.pred_op, it.val)) return false;
    }
    return true;
}

__device__ __forceinline__ void EvalOneKeyDev(const DevKeyItem &ki, uint64_t r,
                                              int64_t &val_out, uint8_t &null_out) {
    if (ki.d_valid != nullptr && ki.d_valid[r] == 0u) {
        val_out = 0LL;
        null_out = 1u;
        return;
    }
    const int64_t raw = ReadFixedValDev(ki.d_data, ki.width, r);
    val_out = ApplyMultiKeyTransform(raw, ki.transform, ki.cmp_val);
    null_out = 0u;
}

__device__ __forceinline__ void EvalGroupKeysDev(const DevKeyPack &kp, uint64_t r,
                                                 int64_t &k0, int64_t &k1,
                                                 uint32_t &null_mask) {
    uint8_t n0 = 0u, n1 = 0u;
    EvalOneKeyDev(kp.items[0], r, k0, n0);
    if (kp.num_keys == 2u) {
        EvalOneKeyDev(kp.items[1], r, k1, n1);
    } else {
        k1 = 0LL;
        n1 = 0u;
    }
    null_mask = static_cast<uint32_t>(n0) | (static_cast<uint32_t>(n1) << 1u);
}

__device__ __forceinline__ bool SameGroupKeysAtRowDev(const DevKeyPack &kp, uint32_t o,
                                                      int64_t k0, int64_t k1,
                                                      uint32_t null_mask) {
    int64_t ok0 = 0LL, ok1 = 0LL;
    uint32_t onm = 0u;
    EvalGroupKeysDev(kp, static_cast<uint64_t>(o), ok0, ok1, onm);
    return (onm == null_mask) && (ok0 == k0) && (kp.num_keys == 1u || ok1 == k1);
}

__device__ __forceinline__ uint32_t EvalDirectSlotDev(const DevKeyPack &kp,
                                                      const DevDirectKeyDesc &dk,
                                                      uint64_t r) {
    int64_t v0 = 0LL;
    uint8_t n0 = 0u;
    EvalOneKeyDev(kp.items[0], r, v0, n0);
    const uint32_t s0 = n0 ? dk.span[0]
                           : static_cast<uint32_t>(static_cast<uint64_t>(v0) -
                                                   static_cast<uint64_t>(dk.base[0]));
    if (kp.num_keys == 1u) return s0;
    int64_t v1 = 0LL;
    uint8_t n1 = 0u;
    EvalOneKeyDev(kp.items[1], r, v1, n1);
    const uint32_t s1 = n1 ? dk.span[1]
                           : static_cast<uint32_t>(static_cast<uint64_t>(v1) -
                                                   static_cast<uint64_t>(dk.base[1]));
    return s0 * dk.stride[0] + s1;
}

__device__ __forceinline__ void AccumRowIntoSlotGlobalDev(
    const DevAggPack &ap, uint64_t r, size_t slot, size_t cap,
    uint64_t *__restrict__ d_lo_all,
    int64_t *__restrict__ d_hi_all,
    uint64_t *__restrict__ d_cnt_all) {
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue; // COUNT_STAR, non-null COUNT, or arbitrary DISTINCT
        uint64_t *lo_ptr = d_lo_all + static_cast<size_t>(ai.lo_idx) * cap + slot;
        switch (ai.kind) {
        case TENZZA_MA_AGG_COUNT_NONNULL:
            if (!ai.d_valid || ai.d_valid[r] != 0u) {
                atomicAdd(reinterpret_cast<U64 *>(lo_ptr), static_cast<U64>(1ULL));
            }
            break;
        case TENZZA_MA_AGG_SUM_I64:
        case TENZZA_MA_AGG_AVG_I64:
            if (!ai.d_valid || ai.d_valid[r] != 0u) {
                const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                int64_t *hi_ptr = d_hi_all + static_cast<size_t>(ai.hi_idx) * cap + slot;
                AtomicAddI128(lo_ptr, hi_ptr, v);
                if (ai.cnt_idx >= 0) {
                    uint64_t *cnt_ptr = d_cnt_all + static_cast<size_t>(ai.cnt_idx) * cap + slot;
                    atomicAdd(reinterpret_cast<U64 *>(cnt_ptr), static_cast<U64>(1ULL));
                }
            }
            break;
        case TENZZA_MA_AGG_MIN_I64:
            if (!ai.d_valid || ai.d_valid[r] != 0u) {
                const int64_t raw = ReadFixedValDev(ai.d_data, ai.width, r);
                const int64_t tv = ApplyMultiKeyTransform(raw, ai.aux_op, ai.aux_val);
                AtomicMin(reinterpret_cast<int64_t *>(lo_ptr), tv);
                if (ai.cnt_idx >= 0) {
                    uint64_t *cnt_ptr = d_cnt_all + static_cast<size_t>(ai.cnt_idx) * cap + slot;
                    atomicAdd(reinterpret_cast<U64 *>(cnt_ptr), static_cast<U64>(1ULL));
                }
            }
            break;
        case TENZZA_MA_AGG_MAX_I64:
            if (!ai.d_valid || ai.d_valid[r] != 0u) {
                const int64_t raw = ReadFixedValDev(ai.d_data, ai.width, r);
                const int64_t tv = ApplyMultiKeyTransform(raw, ai.aux_op, ai.aux_val);
                AtomicMax(reinterpret_cast<int64_t *>(lo_ptr), tv);
                if (ai.cnt_idx >= 0) {
                    uint64_t *cnt_ptr = d_cnt_all + static_cast<size_t>(ai.cnt_idx) * cap + slot;
                    atomicAdd(reinterpret_cast<U64 *>(cnt_ptr), static_cast<U64>(1ULL));
                }
            }
            break;
        case TENZZA_MA_AGG_SUM_COND_COUNT:
            if (!ai.d_valid || ai.d_valid[r] != 0u) {
                const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                if (EvalMultiCmpVal(v, ai.aux_op, ai.aux_val)) {
                    atomicAdd(reinterpret_cast<U64 *>(lo_ptr), static_cast<U64>(1ULL));
                }
            }
            break;
        case TENZZA_MA_AGG_COUNT_DISTINCT_I64:
            if (ai.is_small_distinct && (!ai.d_valid || ai.d_valid[r] != 0u)) {
                const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                const uint64_t diff = static_cast<uint64_t>(v) - static_cast<uint64_t>(ai.zmin);
                if (diff < 64ULL) {
                    atomicOr(reinterpret_cast<U64 *>(lo_ptr),
                             static_cast<U64>(1ULL << static_cast<uint32_t>(diff)));
                }
            }
            break;
        default:
            break;
        }
    }
}

__device__ __forceinline__ void ExtractAggOutputAtDev(
    const DevAggItem &ai, uint64_t rows, size_t src_idx, size_t src_cap,
    const uint64_t *__restrict__ d_lo_all,
    const int64_t *__restrict__ d_hi_all,
    const uint64_t *__restrict__ d_cnt_all,
    uint64_t &out_lo, int64_t &out_hi, int64_t &out_cnt) {
    out_lo = 0ULL;
    out_hi = 0LL;
    out_cnt = 0LL;
    switch (ai.kind) {
    case TENZZA_MA_AGG_COUNT_STAR:
        out_lo = rows;
        out_cnt = static_cast<int64_t>(rows);
        break;
    case TENZZA_MA_AGG_COUNT_NONNULL: {
        const uint64_t c = (ai.lo_idx >= 0)
                               ? d_lo_all[static_cast<size_t>(ai.lo_idx) * src_cap + src_idx]
                               : rows;
        out_lo = c;
        out_cnt = static_cast<int64_t>(c);
        break;
    }
    case TENZZA_MA_AGG_SUM_I64:
    case TENZZA_MA_AGG_AVG_I64: {
        const uint64_t c = (ai.cnt_idx >= 0)
                               ? d_cnt_all[static_cast<size_t>(ai.cnt_idx) * src_cap + src_idx]
                               : rows;
        out_cnt = static_cast<int64_t>(c);
        if (c > 0ULL) {
            out_lo = d_lo_all[static_cast<size_t>(ai.lo_idx) * src_cap + src_idx];
            out_hi = d_hi_all[static_cast<size_t>(ai.hi_idx) * src_cap + src_idx];
        }
        break;
    }
    case TENZZA_MA_AGG_MIN_I64:
    case TENZZA_MA_AGG_MAX_I64: {
        const uint64_t c = (ai.cnt_idx >= 0)
                               ? d_cnt_all[static_cast<size_t>(ai.cnt_idx) * src_cap + src_idx]
                               : rows;
        out_cnt = static_cast<int64_t>(c);
        if (c > 0ULL) {
            out_lo = d_lo_all[static_cast<size_t>(ai.lo_idx) * src_cap + src_idx];
        }
        break;
    }
    case TENZZA_MA_AGG_SUM_COND_COUNT:
        out_lo = d_lo_all[static_cast<size_t>(ai.lo_idx) * src_cap + src_idx];
        out_cnt = static_cast<int64_t>(rows);
        break;
    case TENZZA_MA_AGG_COUNT_DISTINCT_I64:
        if (ai.is_small_distinct) {
            const uint64_t mask = d_lo_all[static_cast<size_t>(ai.lo_idx) * src_cap + src_idx];
            const uint64_t pop = static_cast<uint64_t>(__popcll(static_cast<U64>(mask)));
            out_lo = pop;
            out_cnt = static_cast<int64_t>(pop);
        }
        break;
    default:
        break;
    }
}


// Cross-TU kernel launchers provided by agg_res_fixed_kernels.hip:
void LaunchInitAggPlanes(uint32_t grid, hipStream_t stream, const DevAggPack &ap, size_t cap,
                         uint64_t *d_lo_all);

void LaunchUngroupedMultiAgg(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                             const DevFilterPack &fp, const DevAggPack &ap,
                             uint64_t *d_matched_rows, uint64_t *d_out_lo, int64_t *d_out_hi,
                             uint64_t *d_out_cnt);

void LaunchUngroupedDistinctI64(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                                const DevFilterPack &fp, const void *dist_data, uint8_t dist_w,
                                const uint8_t *dist_valid, uint64_t *d_table, uint32_t mask,
                                uint64_t *d_cnt, uint32_t *d_zero_seen, uint32_t *d_retry);

void LaunchDirectSmemMultiAgg(uint32_t grid, size_t smem_bytes, hipStream_t stream,
                              const DevBlockDomain &dom, const DevFilterPack &fp,
                              const DevKeyPack &kp, const DevDirectKeyDesc &dk,
                              const DevAggPack &ap, uint64_t *d_rows, uint64_t *d_lo_all,
                              int64_t *d_hi_all, uint64_t *d_cnt_all);

void LaunchDirectGlobalMultiAgg(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                                const DevFilterPack &fp, const DevKeyPack &kp,
                                const DevDirectKeyDesc &dk, const DevAggPack &ap, uint64_t *d_rows,
                                uint64_t *d_lo_all, int64_t *d_hi_all, uint64_t *d_cnt_all);

void LaunchDirectGatherAggs(uint32_t grid, hipStream_t stream, const uint32_t *active_slots,
                            uint32_t G, uint32_t S, const DevAggPack &ap, const uint64_t *d_rows,
                            const uint64_t *d_lo_all, const int64_t *d_hi_all,
                            const uint64_t *d_cnt_all, uint64_t *d_out_lo, int64_t *d_out_hi,
                            int64_t *d_out_cnt);

void LaunchHashSinglePassMultiAgg(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                                  const DevFilterPack &fp, const DevKeyPack &kp,
                                  const DevAggPack &ap, uint64_t *d_ht, uint32_t cap,
                                  uint32_t max_out_u32, uint64_t *d_rows, uint64_t *d_lo_all,
                                  int64_t *d_hi_all, uint64_t *d_cnt_all, uint32_t *d_num_groups,
                                  uint32_t *d_overflow);

void LaunchHashCompactSlots(uint32_t grid, hipStream_t stream, const uint64_t *d_ht, uint32_t cap,
                            uint32_t G, const DevKeyPack &kp, const DevAggPack &ap,
                            const uint64_t *d_rows, const uint64_t *d_lo_all,
                            const int64_t *d_hi_all, const uint64_t *d_cnt_all,
                            uint32_t *d_slot_gid, uint64_t *d_group_rows, int64_t *d_out_keys,
                            uint8_t *d_out_key_nulls, uint64_t *d_out_lo, int64_t *d_out_hi,
                            int64_t *d_out_cnt, uint32_t *d_out_pos);

void LaunchHashDiscoverKeys(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                            const DevFilterPack &fp, const DevKeyPack &kp, uint64_t *d_ht,
                            uint32_t cap, uint32_t max_out_u32, uint32_t *d_num_groups,
                            uint32_t *d_overflow);

void LaunchHashAssignGidAndKeys(uint32_t grid, hipStream_t stream, const uint64_t *d_ht,
                                uint32_t cap, uint32_t G, const DevKeyPack &kp,
                                uint32_t *d_slot_gid, int64_t *d_out_keys, uint8_t *d_out_key_nulls,
                                uint32_t *d_out_pos);

void LaunchHashAccumByGid(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                          const DevFilterPack &fp, const DevKeyPack &kp, const DevAggPack &ap,
                          const uint64_t *d_ht, uint32_t cap, const uint32_t *d_slot_gid,
                          uint32_t G, uint64_t *d_rows, uint64_t *d_lo_all, int64_t *d_hi_all,
                          uint64_t *d_cnt_all);

void LaunchDenseFinalizeInPlace(uint32_t grid, hipStream_t stream, uint32_t G, const DevAggPack &ap,
                                uint64_t *d_lo_all, const uint64_t *d_cnt_all);

void LaunchGroupedInlineDistinct(bool is_direct, uint32_t grid, hipStream_t stream,
                                 const DevBlockDomain &dom, const DevFilterPack &fp,
                                 const DevKeyPack &kp, const DevDirectKeyDesc &dk,
                                 const uint64_t *d_ht, uint32_t ht_mask,
                                 const uint32_t *d_slot_gid, const void *dist_data, uint8_t dist_w,
                                 const uint8_t *dist_valid, const uint32_t *d_sub_off,
                                 const uint32_t *d_sub_cap, uint32_t G, uint64_t *d_val_sets,
                                 uint64_t *d_dist_cnt, uint32_t *d_zero_seen, uint32_t *d_retry);

void LaunchGroupedTaggedDistinct(bool is_direct, uint32_t grid, hipStream_t stream,
                                 const DevBlockDomain &dom, const DevFilterPack &fp,
                                 const DevKeyPack &kp, const DevDirectKeyDesc &dk,
                                 const uint64_t *d_ht, uint32_t ht_mask,
                                 const uint32_t *d_slot_gid, const void *dist_data, uint8_t dist_w,
                                 const uint8_t *dist_valid, uint64_t *d_dist_ht, uint32_t dist_mask,
                                 uint64_t *d_dist_cnt, uint32_t *d_retry);

} // namespace res_multi_agg
} // namespace tenzza::storage::internal
