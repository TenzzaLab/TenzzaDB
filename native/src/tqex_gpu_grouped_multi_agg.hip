// SPDX-License-Identifier: Apache-2.0
// General Schema-Agnostic Resident GPU Grouped Fixed Multi-Agg Operator:
//   - ResGroupedFixedMultiAgg: 0..8 fixed filters, 0..2 fixed/transformed keys,
//     0..8 aggregates (COUNT(*), COUNT(col), exact 128-bit SUM/AVG, MIN/MAX with
//     optional key transform, conditional SUM_COND_COUNT, and exact COUNT(DISTINCT)
//     for both small-domain bitmask and arbitrary 64-bit domains).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-waits,
// zero CUB/rocPRIM, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {

namespace {

constexpr uint32_t kMultiAggMaxProbes = 512u;
constexpr uint32_t kDirectMaxSlots = 65536u;
constexpr uint32_t kDirectSmemMaxSlots = 512u;
constexpr size_t kDirectSmemMaxBytes = 32768u;
constexpr uint32_t kInlineDistMaxGroups = 256u;
constexpr uint64_t kInlineDistMaxTotalSlots = 1ULL << 25;   // 256 MiB
constexpr uint64_t kInlineDistMaxPerGroup = 1ULL << 23;     // 64 MiB
constexpr size_t kSinglePassMemBudgetBytes = 768ULL << 20;  // 768 MiB

#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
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
struct ScopedDevBuf {
    void *ptr = nullptr;
    hipStream_t stream = nullptr;

    ScopedDevBuf() = default;
    ScopedDevBuf(const ScopedDevBuf &) = delete;
    ScopedDevBuf &operator=(const ScopedDevBuf &) = delete;

    bool Alloc(size_t bytes, hipStream_t s) {
        Reset();
        stream = s;
        if (bytes == 0u) return true;
        if (hipMalloc(&ptr, bytes) != hipSuccess) {
            (void)hipGetLastError();
            ptr = nullptr;
            return false;
        }
        return true;
    }

    void Reset() {
        if (ptr) {
            if (stream) (void)hipStreamSynchronize(stream);
            (void)hipFree(ptr);
            ptr = nullptr;
        }
    }

    ~ScopedDevBuf() { Reset(); }
};

static inline uint32_t PopcountU64Host(uint64_t x) {
    return static_cast<uint32_t>(__builtin_popcountll(x));
}

static inline uint64_t NextPow2U64(uint64_t v) {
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
    case MA_PRED_EQ: return v == cmp;
    case MA_PRED_NE: return v != cmp;
    case MA_PRED_LT: return v < cmp;
    case MA_PRED_LE: return v <= cmp;
    case MA_PRED_GT: return v > cmp;
    case MA_PRED_GE: return v >= cmp;
    default: return false;
    }
}

__host__ __device__ __forceinline__ int64_t ApplyMultiKeyTransform(int64_t v, int32_t tr,
                                                                   int64_t cmp_val) {
    switch (tr) {
    case MA_KEY_IDENTITY:
        return v;
    case MA_KEY_TS_HOUR: {
        constexpr int64_t kUsPerHour = 3600000000LL;
        const int64_t hrs = (v >= 0LL) ? (v / kUsPerHour) : (((v + 1LL) / kUsPerHour) - 1LL);
        const int64_t h = hrs % 24LL;
        return (h < 0LL) ? (h + 24LL) : h;
    }
    case MA_KEY_TS_MINUTE: {
        constexpr int64_t kUsPerMin = 60000000LL;
        const int64_t mins = (v >= 0LL) ? (v / kUsPerMin) : (((v + 1LL) / kUsPerMin) - 1LL);
        const int64_t m = mins % 60LL;
        return (m < 0LL) ? (m + 60LL) : m;
    }
    case MA_KEY_DATE_DAY: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDays(v, y, m, d);
        return d;
    }
    case MA_KEY_DATE_MONTH: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDays(v, y, m, d);
        return m;
    }
    case MA_KEY_DATE_YEAR: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDays(v, y, m, d);
        return y;
    }
    case MA_KEY_COND_NE: return (v != cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_EQ: return (v == cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_GT: return (v > cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_GE: return (v >= cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_LT: return (v < cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_LE: return (v <= cmp_val) ? 1LL : 0LL;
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
    DevFilterItem items[TQEX_GPU_MULTI_AGG_MAX_FILTERS]{};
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
    DevKeyItem items[TQEX_GPU_MULTI_AGG_MAX_KEYS]{};
};

struct DevDirectKeyDesc {
    uint32_t num_keys = 0;
    uint32_t total_slots = 0;
    int64_t base[TQEX_GPU_MULTI_AGG_MAX_KEYS]{};
    uint32_t span[TQEX_GPU_MULTI_AGG_MAX_KEYS]{};
    uint32_t stride[TQEX_GPU_MULTI_AGG_MAX_KEYS]{};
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
    DevAggItem items[TQEX_GPU_MULTI_AGG_MAX_AGGS]{};
};

struct DevBlockDomain {
    const uint32_t *d_active_blks = nullptr;
    uint32_t num_active_blks = 0;
    uint32_t sub_shift = 0;
    uint32_t sub_rows = 65536u;
    uint32_t _pad = 0;
    uint64_t row_count = 0;
};

static inline DevBlockDomain MakeMultiBlockDomain(const uint32_t *d_active_blks,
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

static inline uint32_t BlockDomainGrid(const DevBlockDomain &dom) {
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
        if (it.pred_op == MA_PRED_IS_NULL) {
            if (!is_null) return false;
            continue;
        }
        if (it.pred_op == MA_PRED_IS_NOT_NULL) {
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
        case MA_AGG_COUNT_NONNULL:
            if (!ai.d_valid || ai.d_valid[r] != 0u) {
                atomicAdd(reinterpret_cast<U64 *>(lo_ptr), static_cast<U64>(1ULL));
            }
            break;
        case MA_AGG_SUM_I64:
        case MA_AGG_AVG_I64:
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
        case MA_AGG_MIN_I64:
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
        case MA_AGG_MAX_I64:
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
        case MA_AGG_SUM_COND_COUNT:
            if (!ai.d_valid || ai.d_valid[r] != 0u) {
                const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                if (EvalMultiCmpVal(v, ai.aux_op, ai.aux_val)) {
                    atomicAdd(reinterpret_cast<U64 *>(lo_ptr), static_cast<U64>(1ULL));
                }
            }
            break;
        case MA_AGG_COUNT_DISTINCT_I64:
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
    case MA_AGG_COUNT_STAR:
        out_lo = rows;
        out_cnt = static_cast<int64_t>(rows);
        break;
    case MA_AGG_COUNT_NONNULL: {
        const uint64_t c = (ai.lo_idx >= 0)
                               ? d_lo_all[static_cast<size_t>(ai.lo_idx) * src_cap + src_idx]
                               : rows;
        out_lo = c;
        out_cnt = static_cast<int64_t>(c);
        break;
    }
    case MA_AGG_SUM_I64:
    case MA_AGG_AVG_I64: {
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
    case MA_AGG_MIN_I64:
    case MA_AGG_MAX_I64: {
        const uint64_t c = (ai.cnt_idx >= 0)
                               ? d_cnt_all[static_cast<size_t>(ai.cnt_idx) * src_cap + src_idx]
                               : rows;
        out_cnt = static_cast<int64_t>(c);
        if (c > 0ULL) {
            out_lo = d_lo_all[static_cast<size_t>(ai.lo_idx) * src_cap + src_idx];
        }
        break;
    }
    case MA_AGG_SUM_COND_COUNT:
        out_lo = d_lo_all[static_cast<size_t>(ai.lo_idx) * src_cap + src_idx];
        out_cnt = static_cast<int64_t>(rows);
        break;
    case MA_AGG_COUNT_DISTINCT_I64:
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

// ============================================================================
// 3. Init Kernel for MIN/MAX Planes
// ============================================================================
__global__ void InitAggPlanesKernel(DevAggPack ap, size_t cap,
                                    uint64_t *__restrict__ d_lo_all) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue;
        if (ai.kind != MA_AGG_MIN_I64 && ai.kind != MA_AGG_MAX_I64) continue;
        const uint64_t init_v = (ai.kind == MA_AGG_MIN_I64)
                                    ? static_cast<uint64_t>(INT64_MAX)
                                    : static_cast<uint64_t>(INT64_MIN);
        uint64_t *plane = d_lo_all + static_cast<size_t>(ai.lo_idx) * cap;
        for (size_t i = idx; i < cap; i += stride) {
            plane[i] = init_v;
        }
    }
}

// ============================================================================
// 4. Path 1: Ungrouped Multi-Agg Kernels (num_keys == 0)
// ============================================================================
__global__ void UngroupedMultiAggKernel(DevBlockDomain dom, DevFilterPack fp, DevAggPack ap,
                                        uint64_t *__restrict__ d_matched_rows,
                                        uint64_t *__restrict__ d_out_lo,
                                        int64_t *__restrict__ d_out_hi,
                                        uint64_t *__restrict__ d_out_cnt) {
    __shared__ uint64_t s_u64[256];
    __shared__ int64_t s_i64[256];
    __shared__ uint64_t s_cnt[256];

    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint64_t loc_rows = 0ULL;
    uint64_t loc_lo[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    int64_t loc_hi[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    uint64_t loc_cnt[TQEX_GPU_MULTI_AGG_MAX_AGGS];

    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const int32_t k = ap.items[a].kind;
        loc_hi[a] = 0LL;
        loc_cnt[a] = 0ULL;
        if (k == MA_AGG_MIN_I64) {
            loc_lo[a] = static_cast<uint64_t>(INT64_MAX);
        } else if (k == MA_AGG_MAX_I64) {
            loc_lo[a] = static_cast<uint64_t>(INT64_MIN);
        } else {
            loc_lo[a] = 0ULL;
        }
    }

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        ++loc_rows;
        for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
            const DevAggItem &ai = ap.items[a];
            if (ai.lo_idx < 0) continue;
            switch (ai.kind) {
            case MA_AGG_COUNT_NONNULL:
                if (!ai.d_valid || ai.d_valid[r] != 0u) ++loc_lo[a];
                break;
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64:
                if (!ai.d_valid || ai.d_valid[r] != 0u) {
                    const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                    AddI128Local(loc_lo[a], loc_hi[a], v);
                    ++loc_cnt[a];
                }
                break;
            case MA_AGG_MIN_I64:
                if (!ai.d_valid || ai.d_valid[r] != 0u) {
                    const int64_t tv = ApplyMultiKeyTransform(
                        ReadFixedValDev(ai.d_data, ai.width, r), ai.aux_op, ai.aux_val);
                    const int64_t cur = static_cast<int64_t>(loc_lo[a]);
                    if (tv < cur) loc_lo[a] = static_cast<uint64_t>(tv);
                    ++loc_cnt[a];
                }
                break;
            case MA_AGG_MAX_I64:
                if (!ai.d_valid || ai.d_valid[r] != 0u) {
                    const int64_t tv = ApplyMultiKeyTransform(
                        ReadFixedValDev(ai.d_data, ai.width, r), ai.aux_op, ai.aux_val);
                    const int64_t cur = static_cast<int64_t>(loc_lo[a]);
                    if (tv > cur) loc_lo[a] = static_cast<uint64_t>(tv);
                    ++loc_cnt[a];
                }
                break;
            case MA_AGG_SUM_COND_COUNT:
                if (!ai.d_valid || ai.d_valid[r] != 0u) {
                    const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                    if (EvalMultiCmpVal(v, ai.aux_op, ai.aux_val)) ++loc_lo[a];
                }
                break;
            case MA_AGG_COUNT_DISTINCT_I64:
                if (ai.is_small_distinct && (!ai.d_valid || ai.d_valid[r] != 0u)) {
                    const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                    const uint64_t diff =
                        static_cast<uint64_t>(v) - static_cast<uint64_t>(ai.zmin);
                    if (diff < 64ULL) loc_lo[a] |= (1ULL << static_cast<uint32_t>(diff));
                }
                break;
            default:
                break;
            }
        }
    }

    const uint32_t tx = threadIdx.x;
    // Reduce matched_rows
    s_u64[tx] = loc_rows;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s_u64[tx] += s_u64[tx + off];
        __syncthreads();
    }
    const uint64_t blk_rows = s_u64[0];
    if (blk_rows == 0ULL) return;
    if (tx == 0u) {
        atomicAdd(reinterpret_cast<U64 *>(d_matched_rows), static_cast<U64>(blk_rows));
    }
    __syncthreads();

    // Reduce each agg across block (wave32/wave64 safe tree reduction)
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue;
        switch (ai.kind) {
        case MA_AGG_COUNT_NONNULL:
        case MA_AGG_SUM_COND_COUNT:
            s_u64[tx] = loc_lo[a];
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) s_u64[tx] += s_u64[tx + off];
                __syncthreads();
            }
            if (tx == 0u && s_u64[0] != 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(d_out_lo + a), static_cast<U64>(s_u64[0]));
            }
            __syncthreads();
            break;
        case MA_AGG_SUM_I64:
        case MA_AGG_AVG_I64:
            s_u64[tx] = loc_lo[a];
            s_i64[tx] = loc_hi[a];
            s_cnt[tx] = loc_cnt[a];
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) {
                    AddI128PairLocal(s_u64[tx], s_i64[tx], s_u64[tx + off], s_i64[tx + off]);
                    s_cnt[tx] += s_cnt[tx + off];
                }
                __syncthreads();
            }
            if (tx == 0u && s_cnt[0] != 0ULL) {
                AtomicAddI128Pair(d_out_lo + a, d_out_hi + a, s_u64[0], s_i64[0]);
                atomicAdd(reinterpret_cast<U64 *>(d_out_cnt + a), static_cast<U64>(s_cnt[0]));
            }
            __syncthreads();
            break;
        case MA_AGG_MIN_I64:
            s_i64[tx] = static_cast<int64_t>(loc_lo[a]);
            s_cnt[tx] = loc_cnt[a];
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) {
                    if (s_cnt[tx + off] > 0ULL) {
                        if (s_cnt[tx] == 0ULL || s_i64[tx + off] < s_i64[tx]) {
                            s_i64[tx] = s_i64[tx + off];
                        }
                        s_cnt[tx] += s_cnt[tx + off];
                    }
                }
                __syncthreads();
            }
            if (tx == 0u && s_cnt[0] > 0ULL) {
                AtomicMin(reinterpret_cast<int64_t *>(d_out_lo + a), s_i64[0]);
                atomicAdd(reinterpret_cast<U64 *>(d_out_cnt + a), static_cast<U64>(s_cnt[0]));
            }
            __syncthreads();
            break;
        case MA_AGG_MAX_I64:
            s_i64[tx] = static_cast<int64_t>(loc_lo[a]);
            s_cnt[tx] = loc_cnt[a];
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) {
                    if (s_cnt[tx + off] > 0ULL) {
                        if (s_cnt[tx] == 0ULL || s_i64[tx + off] > s_i64[tx]) {
                            s_i64[tx] = s_i64[tx + off];
                        }
                        s_cnt[tx] += s_cnt[tx + off];
                    }
                }
                __syncthreads();
            }
            if (tx == 0u && s_cnt[0] > 0ULL) {
                AtomicMax(reinterpret_cast<int64_t *>(d_out_lo + a), s_i64[0]);
                atomicAdd(reinterpret_cast<U64 *>(d_out_cnt + a), static_cast<U64>(s_cnt[0]));
            }
            __syncthreads();
            break;
        case MA_AGG_COUNT_DISTINCT_I64:
            if (ai.is_small_distinct) {
                s_u64[tx] = loc_lo[a];
                __syncthreads();
                for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                    if (tx < off) s_u64[tx] |= s_u64[tx + off];
                    __syncthreads();
                }
                if (tx == 0u && s_u64[0] != 0ULL) {
                    atomicOr(reinterpret_cast<U64 *>(d_out_lo + a), static_cast<U64>(s_u64[0]));
                }
                __syncthreads();
            }
            break;
        default:
            break;
        }
    }
}

__global__ void UngroupedDistinctI64Kernel(DevBlockDomain dom, DevFilterPack fp,
                                           const void *__restrict__ dist_data, uint8_t dist_w,
                                           const uint8_t *__restrict__ dist_valid,
                                           uint64_t *__restrict__ d_table, uint32_t mask,
                                           uint64_t *__restrict__ d_cnt,
                                           uint32_t *__restrict__ d_zero_seen,
                                           uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_zero;
    if (threadIdx.x == 0u) s_zero = 0u;
    __syncthreads();

    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint32_t loc_cnt = 0u;
    bool has_last = false;
    uint64_t last_uv = 0ULL;

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (dist_valid && dist_valid[r] == 0u) continue;
        const uint64_t uv = static_cast<uint64_t>(ReadFixedValDev(dist_data, dist_w, r));
        if (has_last && uv == last_uv) continue;
        has_last = true;
        last_uv = uv;
        if (uv == 0ULL) {
            if (s_zero == 0u) atomicOr(&s_zero, 1u);
            continue;
        }
        const uint32_t base = MixU64To32(uv);
        bool done = false;
        for (uint32_t p = 0u; p < kMultiAggMaxProbes; ++p) {
            const uint32_t s = (base + p) & mask;
            const uint64_t cur = d_table[s];
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(d_table + s),
                              static_cast<U64>(0ULL), static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    ++loc_cnt;
                    done = true;
                    break;
                }
                if (prev == uv) {
                    done = true;
                    break;
                }
            }
        }
        if (!done) atomicOr(d_retry, 1u);
    }

    const uint32_t tx = threadIdx.x;
    s_cnt[tx] = loc_cnt;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s_cnt[tx] += s_cnt[tx + off];
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_cnt[0] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(s_cnt[0]));
        }
        if (s_zero != 0u) {
            atomicOr(d_zero_seen, 1u);
        }
    }
}

// ============================================================================
// 5. Path 2: Direct-Indexed Grouped Kernels (S <= 65536)
// ============================================================================

// Shared-memory block combiner when S <= 512 and dynamic LDS <= 32 KiB (zero per-row global atomics!).
__global__ void DirectSmemMultiAggKernel(DevBlockDomain dom, DevFilterPack fp,
                                         DevKeyPack kp, DevDirectKeyDesc dk, DevAggPack ap,
                                         uint64_t *__restrict__ d_rows,
                                         uint64_t *__restrict__ d_lo_all,
                                         int64_t *__restrict__ d_hi_all,
                                         uint64_t *__restrict__ d_cnt_all) {
    extern __shared__ uint64_t smem[];
    const uint32_t S = dk.total_slots;
    uint64_t *s_rows = smem;
    uint64_t *s_lo = s_rows + S;
    int64_t *s_hi = reinterpret_cast<int64_t *>(s_lo + static_cast<size_t>(ap.num_lo) * S);
    uint64_t *s_cnt =
        reinterpret_cast<uint64_t *>(s_hi + static_cast<size_t>(ap.num_hi) * S);

    const uint32_t tx = threadIdx.x;
    for (uint32_t s = tx; s < S; s += 256u) {
        s_rows[s] = 0ULL;
    }
    for (uint32_t i = tx; i < ap.num_hi * S; i += 256u) {
        s_hi[i] = 0LL;
    }
    for (uint32_t i = tx; i < ap.num_cnt * S; i += 256u) {
        s_cnt[i] = 0ULL;
    }
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue;
        const uint64_t init_v = (ai.kind == MA_AGG_MIN_I64)
                                    ? static_cast<uint64_t>(INT64_MAX)
                                    : ((ai.kind == MA_AGG_MAX_I64)
                                           ? static_cast<uint64_t>(INT64_MIN)
                                           : 0ULL);
        uint64_t *plane = s_lo + static_cast<size_t>(ai.lo_idx) * S;
        for (uint32_t s = tx; s < S; s += 256u) {
            plane[s] = init_v;
        }
    }
    __syncthreads();

    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    for (uint64_t r = r_start + tx; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        const uint32_t slot = EvalDirectSlotDev(kp, dk, r);
        atomicAdd(reinterpret_cast<U64 *>(s_rows + slot), static_cast<U64>(1ULL));
        AccumRowIntoSlotGlobalDev(ap, r, slot, S, s_lo, s_hi, s_cnt);
    }
    __syncthreads();

    for (uint32_t s = tx; s < S; s += 256u) {
        const uint64_t rc = s_rows[s];
        if (rc == 0ULL) continue;
        atomicAdd(reinterpret_cast<U64 *>(d_rows + s), static_cast<U64>(rc));
        for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
            const DevAggItem &ai = ap.items[a];
            if (ai.lo_idx < 0) continue;
            const size_t lo_off = static_cast<size_t>(ai.lo_idx) * S + s;
            const uint64_t lv = s_lo[lo_off];
            switch (ai.kind) {
            case MA_AGG_COUNT_NONNULL:
            case MA_AGG_SUM_COND_COUNT:
                if (lv != 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_lo_all + lo_off), static_cast<U64>(lv));
                }
                break;
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64: {
                const size_t hi_off = static_cast<size_t>(ai.hi_idx) * S + s;
                const uint64_t c = (ai.cnt_idx >= 0)
                                       ? s_cnt[static_cast<size_t>(ai.cnt_idx) * S + s]
                                       : rc;
                if (c > 0ULL) {
                    AtomicAddI128Pair(d_lo_all + lo_off, d_hi_all + hi_off, lv, s_hi[hi_off]);
                    if (ai.cnt_idx >= 0) {
                        const size_t c_off = static_cast<size_t>(ai.cnt_idx) * S + s;
                        atomicAdd(reinterpret_cast<U64 *>(d_cnt_all + c_off), static_cast<U64>(c));
                    }
                }
                break;
            }
            case MA_AGG_MIN_I64: {
                const uint64_t c = (ai.cnt_idx >= 0)
                                       ? s_cnt[static_cast<size_t>(ai.cnt_idx) * S + s]
                                       : rc;
                if (c > 0ULL) {
                    AtomicMin(reinterpret_cast<int64_t *>(d_lo_all + lo_off),
                              static_cast<int64_t>(lv));
                    if (ai.cnt_idx >= 0) {
                        const size_t c_off = static_cast<size_t>(ai.cnt_idx) * S + s;
                        atomicAdd(reinterpret_cast<U64 *>(d_cnt_all + c_off), static_cast<U64>(c));
                    }
                }
                break;
            }
            case MA_AGG_MAX_I64: {
                const uint64_t c = (ai.cnt_idx >= 0)
                                       ? s_cnt[static_cast<size_t>(ai.cnt_idx) * S + s]
                                       : rc;
                if (c > 0ULL) {
                    AtomicMax(reinterpret_cast<int64_t *>(d_lo_all + lo_off),
                              static_cast<int64_t>(lv));
                    if (ai.cnt_idx >= 0) {
                        const size_t c_off = static_cast<size_t>(ai.cnt_idx) * S + s;
                        atomicAdd(reinterpret_cast<U64 *>(d_cnt_all + c_off), static_cast<U64>(c));
                    }
                }
                break;
            }
            case MA_AGG_COUNT_DISTINCT_I64:
                if (ai.is_small_distinct && lv != 0ULL) {
                    atomicOr(reinterpret_cast<U64 *>(d_lo_all + lo_off), static_cast<U64>(lv));
                }
                break;
            default:
                break;
            }
        }
    }
}

// L2-resident global direct-indexed kernel when 64 < S <= 65536 (with 1-slot row combiner).
__global__ void DirectGlobalMultiAggKernel(DevBlockDomain dom, DevFilterPack fp,
                                           DevKeyPack kp, DevDirectKeyDesc dk, DevAggPack ap,
                                           uint64_t *__restrict__ d_rows,
                                           uint64_t *__restrict__ d_lo_all,
                                           int64_t *__restrict__ d_hi_all,
                                           uint64_t *__restrict__ d_cnt_all) {
    const uint32_t S = dk.total_slots;
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint32_t cur_slot = 0xFFFFFFFFu;
    uint64_t acc_rows = 0ULL;

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        const uint32_t slot = EvalDirectSlotDev(kp, dk, r);
        if (slot != cur_slot) {
            if (cur_slot != 0xFFFFFFFFu) {
                atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
            }
            cur_slot = slot;
            acc_rows = 1ULL;
        } else {
            ++acc_rows;
        }
        AccumRowIntoSlotGlobalDev(ap, r, slot, S, d_lo_all, d_hi_all, d_cnt_all);
    }
    if (cur_slot != 0xFFFFFFFFu) {
        atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
    }
}

__global__ void DirectGatherAggsKernel(const uint32_t *__restrict__ active_slots,
                                       uint32_t G, uint32_t S, DevAggPack ap,
                                       const uint64_t *__restrict__ d_rows,
                                       const uint64_t *__restrict__ d_lo_all,
                                       const int64_t *__restrict__ d_hi_all,
                                       const uint64_t *__restrict__ d_cnt_all,
                                       uint64_t *__restrict__ d_out_lo,
                                       int64_t *__restrict__ d_out_hi,
                                       int64_t *__restrict__ d_out_cnt) {
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
    if (gid >= G) return;
    const uint32_t s = active_slots[gid];
    const uint64_t rows = d_rows[s];
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        uint64_t lo = 0ULL;
        int64_t hi = 0LL, cnt = 0LL;
        ExtractAggOutputAtDev(ap.items[a], rows, s, S, d_lo_all, d_hi_all, d_cnt_all, lo, hi, cnt);
        const size_t dst = static_cast<size_t>(a) * G + gid;
        d_out_lo[dst] = lo;
        d_out_hi[dst] = hi;
        d_out_cnt[dst] = cnt;
    }
}

// ============================================================================
// 6. Path 3: General Lock-Free Adaptive Hash-Table Grouped Kernels
// ============================================================================

// Spin-free single-CAS insert into `d_ht[cap]` (`(tag << 32) | (owner_row + 1)`).
// Returns slot index in [0, cap), or 0xFFFFFFFFu on probe overflow or max_out exceeded.
__device__ __forceinline__ uint32_t InsertOrFindGroupSlotDev(
    uint64_t *__restrict__ d_ht, uint32_t mask,
    const DevKeyPack &kp, uint64_t r,
    int64_t k0, int64_t k1, uint32_t null_mask,
    uint32_t max_out_u32,
    uint32_t *__restrict__ d_num_groups,
    uint32_t *__restrict__ d_overflow) {
    const uint32_t h1 = MixPairHash1(k0, k1, null_mask);
    const uint32_t tag = MixPairHash2(k0, k1, null_mask);
    const uint64_t want =
        (static_cast<uint64_t>(tag) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(r) + 1u);

    for (uint32_t p = 0u; p < kMultiAggMaxProbes; ++p) {
        const uint32_t s = (h1 + p) & mask;
        uint64_t cur = d_ht[s];
        if (cur == 0ULL) {
            const uint64_t prev = static_cast<uint64_t>(
                atomicCAS(reinterpret_cast<U64 *>(d_ht + s),
                          static_cast<U64>(0ULL), static_cast<U64>(want)));
            if (prev == 0ULL) {
                const uint32_t old_g = atomicAdd(d_num_groups, 1u);
                if (old_g >= max_out_u32) {
                    atomicOr(d_overflow, 2u);
                    return 0xFFFFFFFFu;
                }
                return s;
            }
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 32) != tag) continue;
        const uint32_t o = static_cast<uint32_t>(cur) - 1u;
        if (SameGroupKeysAtRowDev(kp, o, k0, k1, null_mask)) {
            return s;
        }
    }
    atomicOr(d_overflow, 1u);
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ uint32_t FindExistingGroupSlotDev(
    const uint64_t *__restrict__ d_ht, uint32_t mask,
    const DevKeyPack &kp, int64_t k0, int64_t k1, uint32_t null_mask) {
    const uint32_t h1 = MixPairHash1(k0, k1, null_mask);
    const uint32_t tag = MixPairHash2(k0, k1, null_mask);
    for (uint32_t p = 0u; p < kMultiAggMaxProbes; ++p) {
        const uint32_t s = (h1 + p) & mask;
        const uint64_t cur = d_ht[s];
        if (cur == 0ULL) return 0xFFFFFFFFu;
        if (static_cast<uint32_t>(cur >> 32) != tag) continue;
        const uint32_t o = static_cast<uint32_t>(cur) - 1u;
        if (SameGroupKeysAtRowDev(kp, o, k0, k1, null_mask)) return s;
    }
    return 0xFFFFFFFFu;
}

// Method A: Single-Pass Hash Insert + Accumulate directly at slot `s`.
__global__ void HashSinglePassMultiAggKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp, DevAggPack ap,
    uint64_t *__restrict__ d_ht, uint32_t cap, uint32_t max_out_u32,
    uint64_t *__restrict__ d_rows,
    uint64_t *__restrict__ d_lo_all,
    int64_t *__restrict__ d_hi_all,
    uint64_t *__restrict__ d_cnt_all,
    uint32_t *__restrict__ d_num_groups,
    uint32_t *__restrict__ d_overflow) {
    const uint32_t mask = cap - 1u;
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (MaAtomicLoadRelaxedAgent(d_overflow) != 0u) {
            return;
        }
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, r, k0, k1, nm);
        const uint32_t s = InsertOrFindGroupSlotDev(
            d_ht, mask, kp, r, k0, k1, nm, max_out_u32, d_num_groups, d_overflow);
        if (s == 0xFFFFFFFFu) return;
        atomicAdd(reinterpret_cast<U64 *>(d_rows + s), static_cast<U64>(1ULL));
        AccumRowIntoSlotGlobalDev(ap, r, s, cap, d_lo_all, d_hi_all, d_cnt_all);
    }
}

// Method A Compaction: compact occupied slots of `d_ht` into dense [0..G-1] outputs.
__global__ void HashCompactSlotsKernel(
    const uint64_t *__restrict__ d_ht, uint32_t cap, uint32_t G,
    DevKeyPack kp, DevAggPack ap,
    const uint64_t *__restrict__ d_rows,
    const uint64_t *__restrict__ d_lo_all,
    const int64_t *__restrict__ d_hi_all,
    const uint64_t *__restrict__ d_cnt_all,
    uint32_t *__restrict__ d_slot_gid,
    uint64_t *__restrict__ d_group_rows,
    int64_t *__restrict__ d_out_keys,
    uint8_t *__restrict__ d_out_key_nulls,
    uint64_t *__restrict__ d_out_lo,
    int64_t *__restrict__ d_out_hi,
    int64_t *__restrict__ d_out_cnt,
    uint32_t *__restrict__ d_out_pos) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t s = blockIdx.x * 256u + threadIdx.x; s < cap; s += stride) {
        const uint64_t ot = d_ht[s];
        if (ot == 0ULL) continue;
        const uint32_t gid = atomicAdd(d_out_pos, 1u);
        if (gid >= G) continue;
        if (d_slot_gid) d_slot_gid[s] = gid;
        const uint64_t rows = d_rows[s];
        if (d_group_rows) d_group_rows[gid] = rows;

        const uint32_t o = static_cast<uint32_t>(ot) - 1u;
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, o, k0, k1, nm);
        d_out_keys[gid] = k0;
        d_out_key_nulls[gid] = static_cast<uint8_t>(nm & 1u);
        if (kp.num_keys == 2u) {
            d_out_keys[static_cast<size_t>(G) + gid] = k1;
            d_out_key_nulls[static_cast<size_t>(G) + gid] = static_cast<uint8_t>((nm >> 1u) & 1u);
        }

        for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
            const DevAggItem &ai = ap.items[a];
            if (ai.is_arb_distinct) continue;
            uint64_t lo = 0ULL;
            int64_t hi = 0LL, cnt = 0LL;
            ExtractAggOutputAtDev(ai, rows, s, cap, d_lo_all, d_hi_all, d_cnt_all,
                                  lo, hi, cnt);
            const size_t dst = static_cast<size_t>(a) * G + gid;
            d_out_lo[dst] = lo;
            d_out_cnt[dst] = cnt;
            if (ai.hi_idx >= 0) {
                d_out_hi[static_cast<size_t>(ai.hi_idx) * G + gid] = hi;
            }
        }
    }
}

// Method B Pass 1A: Key discovery only into lightweight `d_ht[cap]` (8 B/slot).
__global__ void HashDiscoverKeysKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp,
    uint64_t *__restrict__ d_ht, uint32_t cap, uint32_t max_out_u32,
    uint32_t *__restrict__ d_num_groups,
    uint32_t *__restrict__ d_overflow) {
    const uint32_t mask = cap - 1u;
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (MaAtomicLoadRelaxedAgent(d_overflow) != 0u) {
            return;
        }
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, r, k0, k1, nm);
        const uint32_t s = InsertOrFindGroupSlotDev(
            d_ht, mask, kp, r, k0, k1, nm, max_out_u32, d_num_groups, d_overflow);
        if (s == 0xFFFFFFFFu) return;
    }
}

// Method B Pass 1B: Assign immutable dense GIDs [0..G-1] and extract keys.
__global__ void HashAssignGidAndKeysKernel(
    const uint64_t *__restrict__ d_ht, uint32_t cap, uint32_t G,
    DevKeyPack kp,
    uint32_t *__restrict__ d_slot_gid,
    int64_t *__restrict__ d_out_keys,
    uint8_t *__restrict__ d_out_key_nulls,
    uint32_t *__restrict__ d_out_pos) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t s = blockIdx.x * 256u + threadIdx.x; s < cap; s += stride) {
        const uint64_t ot = d_ht[s];
        if (ot == 0ULL) continue;
        const uint32_t gid = atomicAdd(d_out_pos, 1u);
        if (gid >= G) continue;
        d_slot_gid[s] = gid;
        const uint32_t o = static_cast<uint32_t>(ot) - 1u;
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, o, k0, k1, nm);
        d_out_keys[gid] = k0;
        d_out_key_nulls[gid] = static_cast<uint8_t>(nm & 1u);
        if (kp.num_keys == 2u) {
            d_out_keys[static_cast<size_t>(G) + gid] = k1;
            d_out_key_nulls[static_cast<size_t>(G) + gid] = static_cast<uint8_t>((nm >> 1u) & 1u);
        }
    }
}

// Method B Pass 1C: Accumulate compact dense agg arrays indexed by immutable `gid in [0..G-1]`.
__global__ void HashAccumByGidKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp, DevAggPack ap,
    const uint64_t *__restrict__ d_ht, uint32_t cap,
    const uint32_t *__restrict__ d_slot_gid, uint32_t G,
    uint64_t *__restrict__ d_rows,
    uint64_t *__restrict__ d_lo_all,
    int64_t *__restrict__ d_hi_all,
    uint64_t *__restrict__ d_cnt_all) {
    const uint32_t mask = cap - 1u;
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, r, k0, k1, nm);
        const uint32_t s = FindExistingGroupSlotDev(d_ht, mask, kp, k0, k1, nm);
        if (s == 0xFFFFFFFFu) continue;
        const uint32_t gid = d_slot_gid[s];
        atomicAdd(reinterpret_cast<U64 *>(d_rows + gid), static_cast<U64>(1ULL));
        AccumRowIntoSlotGlobalDev(ap, r, gid, G, d_lo_all, d_hi_all, d_cnt_all);
    }
}

__global__ void DenseFinalizeInPlaceKernel(
    uint32_t G, DevAggPack ap,
    uint64_t *__restrict__ d_lo_all,
    const uint64_t *__restrict__ d_cnt_all) {
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
    if (gid >= G) return;
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue;
        const size_t lo_off = static_cast<size_t>(ai.lo_idx) * G + gid;
        if ((ai.kind == MA_AGG_MIN_I64 || ai.kind == MA_AGG_MAX_I64) && ai.cnt_idx >= 0) {
            if (d_cnt_all[static_cast<size_t>(ai.cnt_idx) * G + gid] == 0ULL) {
                d_lo_all[lo_off] = 0ULL;
            }
        } else if (ai.kind == MA_AGG_COUNT_DISTINCT_I64 && ai.is_small_distinct) {
            d_lo_all[lo_off] = static_cast<uint64_t>(__popcll(static_cast<U64>(d_lo_all[lo_off])));
        }
    }
}

// ============================================================================
// 7. Pass 2: Exact Lock-Free Grouped Arbitrary-Domain COUNT(DISTINCT i64)
// ============================================================================

// Fast L2-resident inline per-group hash-sets when G <= 256 (ZERO owner chases!).
template <bool IsDirect>
__global__ void GroupedInlineDistinctKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp, DevDirectKeyDesc dk,
    const uint64_t *__restrict__ d_ht, uint32_t ht_mask,
    const uint32_t *__restrict__ d_slot_gid,
    const void *__restrict__ dist_data, uint8_t dist_w, const uint8_t *__restrict__ dist_valid,
    const uint32_t *__restrict__ d_sub_off, const uint32_t *__restrict__ d_sub_cap,
    uint32_t G,
    uint64_t *__restrict__ d_val_sets,
    uint64_t *__restrict__ d_dist_cnt,
    uint32_t *__restrict__ d_zero_seen,
    uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t sh_off[kInlineDistMaxGroups];
    __shared__ uint32_t sh_cap[kInlineDistMaxGroups];
    __shared__ uint32_t sh_dist[kInlineDistMaxGroups];
    __shared__ uint32_t sh_zero[kInlineDistMaxGroups];
    __shared__ uint64_t s_seen[8u * 64u]; // 4 KiB race-free LDS dedup cache for top 8 groups

    const uint32_t tx = threadIdx.x;
    if (tx < G) {
        sh_off[tx] = d_sub_off[tx];
        sh_cap[tx] = d_sub_cap[tx];
        sh_dist[tx] = 0u;
        sh_zero[tx] = 0u;
    }
    s_seen[tx] = 0ULL;
    s_seen[tx + 256u] = 0ULL;
    __syncthreads();

    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint32_t last_gid0 = 0xFFFFFFFFu, last_gid1 = 0xFFFFFFFFu;
    uint64_t last_uv0 = 0ULL, last_uv1 = 0ULL;

    for (uint64_t r = r_start + tx; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (dist_valid && dist_valid[r] == 0u) continue;
        if (MaAtomicLoadRelaxedAgent(d_retry) != 0u) break;

        uint32_t gid = 0xFFFFFFFFu;
        if constexpr (IsDirect) {
            const uint32_t s = EvalDirectSlotDev(kp, dk, r);
            gid = d_slot_gid[s];
        } else {
            int64_t k0 = 0LL, k1 = 0LL;
            uint32_t nm = 0u;
            EvalGroupKeysDev(kp, r, k0, k1, nm);
            const uint32_t s = FindExistingGroupSlotDev(d_ht, ht_mask, kp, k0, k1, nm);
            if (s != 0xFFFFFFFFu) gid = d_slot_gid[s];
        }
        if (gid >= G) continue;

        const uint64_t uv = static_cast<uint64_t>(ReadFixedValDev(dist_data, dist_w, r));
        if ((gid == last_gid0 && uv == last_uv0) || (gid == last_gid1 && uv == last_uv1)) continue;
        last_gid1 = last_gid0;
        last_uv1 = last_uv0;
        last_gid0 = gid;
        last_uv0 = uv;

        if (uv == 0ULL) {
            if (sh_zero[gid] == 0u) atomicOr(sh_zero + gid, 1u);
            continue;
        }

        const uint32_t h = MixU64To32(uv);
        if (gid < 8u) {
            const uint64_t prev_s = static_cast<uint64_t>(
                atomicExch(reinterpret_cast<U64 *>(&s_seen[(gid << 6u) | (h & 63u)]),
                           static_cast<U64>(uv)));
            if (prev_s == uv) continue;
        }

        const uint32_t cap = sh_cap[gid];
        uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sh_off[gid]);
        uint32_t pos = static_cast<uint32_t>(
            (static_cast<uint64_t>(h) * static_cast<uint64_t>(cap)) >> 32);
        const uint32_t max_p = (cap < 1024u) ? cap : 1024u;

        bool done = false;
        for (uint32_t p = 0u; p < max_p; ++p) {
            const uint64_t cur = set_ptr[pos];
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos),
                              static_cast<U64>(0ULL), static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    atomicAdd(sh_dist + gid, 1u);
                    done = true;
                    break;
                }
                if (prev == uv) {
                    done = true;
                    break;
                }
            }
            if (++pos == cap) pos = 0u;
        }
        if (!done) atomicOr(d_retry, 1u);
    }

    __syncthreads();
    if (tx < G) {
        if (sh_dist[tx] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_dist_cnt + tx), static_cast<U64>(sh_dist[tx]));
        }
        if (sh_zero[tx] != 0u) {
            atomicOr(d_zero_seen + tx, 1u);
        }
    }
}

// General 100% spin-free, collision-free tagged owner-row (gid, val) dedup hash table
// supporting ANY number of groups G (1 to tens of millions).
template <bool IsDirect>
__global__ void GroupedTaggedDistinctKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp, DevDirectKeyDesc dk,
    const uint64_t *__restrict__ d_ht, uint32_t ht_mask,
    const uint32_t *__restrict__ d_slot_gid,
    const void *__restrict__ dist_data, uint8_t dist_w, const uint8_t *__restrict__ dist_valid,
    uint64_t *__restrict__ d_dist_ht, uint32_t dist_mask,
    uint64_t *__restrict__ d_dist_cnt,
    uint32_t *__restrict__ d_retry) {
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint32_t last_gid = 0xFFFFFFFFu;
    int64_t last_dv = 0LL;

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (dist_valid && dist_valid[r] == 0u) continue;
        if (MaAtomicLoadRelaxedAgent(d_retry) != 0u) return;

        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        uint32_t gid = 0xFFFFFFFFu;
        if constexpr (IsDirect) {
            const uint32_t s = EvalDirectSlotDev(kp, dk, r);
            gid = d_slot_gid[s];
            if (gid == 0xFFFFFFFFu) continue;
            EvalGroupKeysDev(kp, r, k0, k1, nm);
        } else {
            EvalGroupKeysDev(kp, r, k0, k1, nm);
            const uint32_t s = FindExistingGroupSlotDev(d_ht, ht_mask, kp, k0, k1, nm);
            if (s == 0xFFFFFFFFu) continue;
            gid = d_slot_gid[s];
        }

        const int64_t dv = ReadFixedValDev(dist_data, dist_w, r);
        if (gid == last_gid && dv == last_dv) continue;
        last_gid = gid;
        last_dv = dv;

        const uint32_t h1 = MixPairHash1(static_cast<int64_t>(gid), dv, 3u);
        const uint32_t tag = MixPairHash2(static_cast<int64_t>(gid), dv, 3u);
        const uint64_t want =
            (static_cast<uint64_t>(tag) << 32) |
            static_cast<uint64_t>(static_cast<uint32_t>(r) + 1u);

        bool done = false;
        for (uint32_t p = 0u; p < kMultiAggMaxProbes; ++p) {
            const uint32_t s = (h1 + p) & dist_mask;
            uint64_t cur = d_dist_ht[s];
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(d_dist_ht + s),
                              static_cast<U64>(0ULL), static_cast<U64>(want)));
                if (prev == 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_dist_cnt + gid), static_cast<U64>(1ULL));
                    done = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32) != tag) continue;
            const uint32_t o = static_cast<uint32_t>(cur) - 1u;
            if (ReadFixedValDev(dist_data, dist_w, o) == dv &&
                SameGroupKeysAtRowDev(kp, o, k0, k1, nm)) {
                done = true;
                break;
            }
        }
        if (!done) {
            atomicOr(d_retry, 1u);
            return;
        }
    }
}

// ============================================================================
// 8. Host Helpers: ZoneMap Pruning, Domain Detection, Pass 2 Driver
// ============================================================================
static void SelectActiveMultiBlocks(uint64_t row_count, int num_filters,
                                    const TqexGpuMultiAggFilter *filters,
                                    const GpuFixedCol *const *filt_cols,
                                    std::vector<uint32_t> &out_active_blks) {
    const uint32_t num_blocks = static_cast<uint32_t>((row_count + 65535ULL) / 65536ULL);
    out_active_blks.clear();
    out_active_blks.reserve(num_blocks);
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        bool keep = true;
        for (int f = 0; f < num_filters; ++f) {
            const GpuFixedCol &c = *filt_cols[f];
            const TqexGpuMultiAggFilter &fl = filters[f];
            if (fl.pred_op == MA_PRED_IS_NULL) {
                if (!c.has_null) {
                    keep = false;
                    break;
                }
                continue;
            }
            if (b >= c.h_blk_min.size() || b >= c.h_blk_max.size()) continue;
            const int64_t bmin = c.h_blk_min[b];
            const int64_t bmax = c.h_blk_max[b];
            if (bmin > bmax) {
                // Entire 64K block is NULL: IS_NOT_NULL and all comparisons fail.
                keep = false;
                break;
            }
            if (fl.pred_op == MA_PRED_IS_NOT_NULL) continue;
            const int64_t v = fl.val;
            switch (fl.pred_op) {
            case MA_PRED_EQ:
                if (v < bmin || v > bmax) keep = false;
                break;
            case MA_PRED_NE:
                if (bmin == v && bmax == v) keep = false;
                break;
            case MA_PRED_LT:
                if (bmin >= v) keep = false;
                break;
            case MA_PRED_LE:
                if (bmin > v) keep = false;
                break;
            case MA_PRED_GT:
                if (bmax <= v) keep = false;
                break;
            case MA_PRED_GE:
                if (bmax < v) keep = false;
                break;
            default:
                break;
            }
            if (!keep) break;
        }
        if (keep) out_active_blks.push_back(b);
    }
}

static bool TryGetSmallKeyDomain(const TqexGpuMultiAggKey &k, const GpuFixedCol &col,
                                 int64_t &out_base, uint32_t &out_span) {
    switch (k.transform) {
    case MA_KEY_TS_HOUR:
        out_base = 0LL;
        out_span = 24u;
        return true;
    case MA_KEY_TS_MINUTE:
        out_base = 0LL;
        out_span = 60u;
        return true;
    case MA_KEY_DATE_DAY:
        out_base = 1LL;
        out_span = 31u;
        return true;
    case MA_KEY_DATE_MONTH:
        out_base = 1LL;
        out_span = 12u;
        return true;
    case MA_KEY_COND_NE:
    case MA_KEY_COND_EQ:
    case MA_KEY_COND_GT:
    case MA_KEY_COND_GE:
    case MA_KEY_COND_LT:
    case MA_KEY_COND_LE:
        out_base = 0LL;
        out_span = 2u;
        return true;
    case MA_KEY_DATE_YEAR: {
        if (col.max_val < col.min_val) {
            out_base = 0LL;
            out_span = 1u;
            return true;
        }
        if (col.min_val < -100000000000LL || col.max_val > 100000000000LL) return false;
        int64_t y0 = 0, m0 = 0, d0 = 0, y1 = 0, m1 = 0, d1 = 0;
        CivilFromDays(col.min_val, y0, m0, d0);
        CivilFromDays(col.max_val, y1, m1, d1);
        if (y1 >= y0) {
            const uint64_t diff = static_cast<uint64_t>(y1) - static_cast<uint64_t>(y0);
            if (diff < static_cast<uint64_t>(kDirectMaxSlots)) {
                out_base = y0;
                out_span = static_cast<uint32_t>(diff + 1ULL);
                return true;
            }
        }
        return false;
    }
    case MA_KEY_IDENTITY: {
        if (col.max_val < col.min_val) {
            out_base = 0LL;
            out_span = 1u;
            return true;
        }
        const uint64_t diff =
            static_cast<uint64_t>(col.max_val) - static_cast<uint64_t>(col.min_val);
        if (diff < static_cast<uint64_t>(kDirectMaxSlots)) {
            out_base = col.min_val;
            out_span = static_cast<uint32_t>(diff + 1ULL);
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

static void WriteEmptyAggOutputs(int num_aggs, int max_out,
                                 uint64_t *out_agg_lo, int64_t *out_agg_hi,
                                 int64_t *out_agg_cnt) {
    const size_t stride = static_cast<size_t>(max_out);
    for (int a = 0; a < num_aggs; ++a) {
        const size_t idx = static_cast<size_t>(a) * stride;
        out_agg_lo[idx] = 0ULL;
        if (out_agg_hi) out_agg_hi[idx] = 0LL;
        out_agg_cnt[idx] = 0LL;
    }
}

// Run Pass 2 for all arbitrary-domain COUNT(DISTINCT) aggregates.
// Uses unused scratch tail after `scratch_tail` when it fits, otherwise RAII ScopedDevBuf.
template <bool IsDirect>
static int RunGroupedArbDistinctPass2(
    tqex_arena_pool::ExecSlotLease &sc, uint8_t *scratch_tail, size_t scratch_tail_bytes,
    const DevBlockDomain &dom, const DevFilterPack &fp, const DevKeyPack &kp,
    const DevDirectKeyDesc &dk, const DevAggPack &ap,
    const uint64_t *d_ht, uint32_t ht_mask,
    const uint32_t *d_slot_gid,
    uint32_t G, uint64_t total_matched_rows,
    const uint64_t *h_group_rows_opt,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int max_out) {
    hipStream_t stream = sc.stream();
    const uint32_t grid = BlockDomainGrid(dom);
    const size_t out_stride = static_cast<size_t>(max_out);

    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (!ai.is_arb_distinct) continue;

        uint64_t *dst_lo = out_agg_lo + static_cast<size_t>(a) * out_stride;
        int64_t *dst_hi = out_agg_hi ? (out_agg_hi + static_cast<size_t>(a) * out_stride) : nullptr;
        int64_t *dst_cnt = out_agg_cnt + static_cast<size_t>(a) * out_stride;

        bool solved = false;

        // Fast sub-path: L2-resident inline per-group hash sets when G <= 256
        if (G <= kInlineDistMaxGroups && h_group_rows_opt != nullptr) {
            std::vector<uint32_t> sub_off(G, 0u);
            std::vector<uint32_t> sub_cap(G, 0u);
            for (int mode = 0; mode < 2 && !solved; ++mode) {
                uint64_t total_sub = 0ULL;
                bool fits = true;
                for (uint32_t g = 0u; g < G; ++g) {
                    const uint64_t gr = h_group_rows_opt[g];
                    uint64_t est = (mode == 0)
                                       ? ((gr <= 8192ULL) ? (gr * 2ULL)
                                                          : std::max<uint64_t>(16384ULL, (gr + 3ULL) / 4ULL))
                                       : (gr * 2ULL);
                    est = std::max<uint64_t>(64ULL, est);
                    est = (est + 63ULL) & ~63ULL;
                    if (est > kInlineDistMaxPerGroup || total_sub + est > kInlineDistMaxTotalSlots) {
                        fits = false;
                        break;
                    }
                    sub_off[g] = static_cast<uint32_t>(total_sub);
                    sub_cap[g] = static_cast<uint32_t>(est);
                    total_sub += est;
                }
                if (!fits) break;

                const size_t need =
                    Align256(size_t(G) * sizeof(uint32_t)) * 3u + // sub_off, sub_cap, zero_seen
                    Align256(size_t(G) * sizeof(uint64_t)) +      // dist_cnt
                    Align256(size_t(total_sub) * sizeof(uint64_t)) +
                    Align256(sizeof(uint32_t));
                ScopedDevBuf owned;
                uint8_t *base = nullptr;
                if (need <= scratch_tail_bytes) {
                    base = scratch_tail;
                } else {
                    if (!owned.Alloc(need, stream)) break;
                    base = static_cast<uint8_t *>(owned.ptr);
                }

                BumpAlloc ba(base, need);
                uint32_t *d_sub_off = ba.Alloc<uint32_t>(G);
                uint32_t *d_sub_cap = ba.Alloc<uint32_t>(G);
                uint32_t *d_zero = ba.Alloc<uint32_t>(G);
                uint64_t *d_dcnt = ba.Alloc<uint64_t>(G);
                uint32_t *d_retry = ba.Alloc<uint32_t>(1);
                uint64_t *d_vsets = ba.Alloc<uint64_t>(total_sub);

                if (hipMemcpyAsync(d_sub_off, sub_off.data(), size_t(G) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemcpyAsync(d_sub_cap, sub_cap.data(), size_t(G) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemsetAsync(d_zero, 0, size_t(G) * sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_dcnt, 0, size_t(G) * sizeof(uint64_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_vsets, 0, size_t(total_sub) * sizeof(uint64_t), stream) !=
                        hipSuccess) {
                    return -1;
                }

                GroupedInlineDistinctKernel<IsDirect><<<grid, 256, 0, stream>>>(
                    dom, fp, kp, dk, d_ht, ht_mask, d_slot_gid,
                    ai.d_data, ai.width, ai.d_valid,
                    d_sub_off, d_sub_cap, G, d_vsets, d_dcnt, d_zero, d_retry);

                const size_t hneed = Align256(size_t(G) * sizeof(uint64_t)) +
                                     Align256(size_t(G) * sizeof(uint32_t)) + 256u;
                if (hneed > sc.h_meta_cap() && !sc.Ensure(0u, hneed)) return -2;
                uint64_t *h_dcnt = reinterpret_cast<uint64_t *>(sc.h_meta());
                uint32_t *h_zero =
                    reinterpret_cast<uint32_t *>(sc.h_meta() + Align256(size_t(G) * sizeof(uint64_t)));
                uint32_t *h_retry = reinterpret_cast<uint32_t *>(
                    sc.h_meta() + Align256(size_t(G) * sizeof(uint64_t)) +
                    Align256(size_t(G) * sizeof(uint32_t)));
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_dcnt, d_dcnt, size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_zero, d_zero, size_t(G) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_retry == 0u) {
                    for (uint32_t g = 0u; g < G; ++g) {
                        const uint64_t dc = h_dcnt[g] + (h_zero[g] ? 1ULL : 0ULL);
                        dst_lo[g] = dc;
                        if (dst_hi) dst_hi[g] = 0LL;
                        dst_cnt[g] = static_cast<int64_t>(dc);
                    }
                    solved = true;
                }
            }
        }

        // General sub-path: tagged lock-free owner-row (gid, val) dedup hash table
        if (!solved) {
            const uint64_t est = std::max<uint64_t>(4096ULL, total_matched_rows * 2ULL);
            uint64_t dcap = std::min<uint64_t>(NextPow2U64(est), 1ULL << 22);
            const uint64_t kMaxDistCap = 1ULL << 27; // up to 128M slots (1 GiB)

            while (dcap <= kMaxDistCap && !solved) {
                const size_t need =
                    Align256(size_t(G) * sizeof(uint64_t)) +
                    Align256(size_t(dcap) * sizeof(uint64_t)) +
                    Align256(sizeof(uint32_t));
                ScopedDevBuf owned;
                uint8_t *base = nullptr;
                if (need <= scratch_tail_bytes) {
                    base = scratch_tail;
                } else {
                    if (!owned.Alloc(need, stream)) return -2;
                    base = static_cast<uint8_t *>(owned.ptr);
                }

                BumpAlloc ba(base, need);
                uint64_t *d_dcnt = ba.Alloc<uint64_t>(G);
                uint32_t *d_retry = ba.Alloc<uint32_t>(1);
                uint64_t *d_dist_ht = ba.Alloc<uint64_t>(dcap);

                if (hipMemsetAsync(d_dcnt, 0, size_t(G) * sizeof(uint64_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_dist_ht, 0, size_t(dcap) * sizeof(uint64_t), stream) !=
                        hipSuccess) {
                    return -1;
                }

                GroupedTaggedDistinctKernel<IsDirect><<<grid, 256, 0, stream>>>(
                    dom, fp, kp, dk, d_ht, ht_mask, d_slot_gid,
                    ai.d_data, ai.width, ai.d_valid,
                    d_dist_ht, static_cast<uint32_t>(dcap - 1ULL), d_dcnt, d_retry);

                uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_retry == 0u) {
                    if (hipMemcpyAsync(dst_lo, d_dcnt, size_t(G) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }
                    for (uint32_t g = 0u; g < G; ++g) {
                        if (dst_hi) dst_hi[g] = 0LL;
                        dst_cnt[g] = static_cast<int64_t>(dst_lo[g]);
                    }
                    solved = true;
                } else {
                    if (dcap == kMaxDistCap) break;
                    dcap = std::min<uint64_t>(dcap << 2u, kMaxDistCap);
                }
            }
            if (!solved) return -2;
        }
    }
    return 0;
}

} // namespace

// ============================================================================
// 9. Public Entry Point: ResGroupedFixedMultiAgg
// ============================================================================
int ResGroupedFixedMultiAgg(
    uint64_t table_hash, uint64_t row_count,
    const TqexGpuMultiAggFilter *filters, int num_filters,
    const TqexGpuMultiAggKey *keys, int num_keys,
    const TqexGpuMultiAggSpec *aggs, int num_aggs,
    int64_t *out_keys, uint8_t *out_key_nulls,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int max_out, int *out_num_groups) {
    if (!out_num_groups || row_count == 0ULL || max_out < 0) return -1;
    *out_num_groups = 0;

    if (num_filters < 0 || num_filters > TQEX_GPU_MULTI_AGG_MAX_FILTERS) return -1;
    if (num_keys < 0 || num_keys > TQEX_GPU_MULTI_AGG_MAX_KEYS) return -1;
    if (num_aggs < 0 || num_aggs > TQEX_GPU_MULTI_AGG_MAX_AGGS) return -1;
    if (num_filters > 0 && !filters) return -1;
    if (num_keys > 0 && !keys) return -1;
    if (num_aggs > 0 && !aggs) return -1;
    if (num_keys > 0 && max_out > 0 && (!out_keys || !out_key_nulls)) return -1;
    if (num_aggs > 0 && max_out > 0 && (!out_agg_lo || !out_agg_cnt)) return -1;

    if (row_count >= 0xFFFFFFFEULL) return -2;
    if (num_keys == 0 && max_out < 1) return -2;

    // Validate opcodes and require out_agg_hi when 128-bit SUM/AVG is requested.
    bool needs_agg_hi = false;
    for (int f = 0; f < num_filters; ++f) {
        if (filters[f].pred_op < MA_PRED_EQ || filters[f].pred_op > MA_PRED_IS_NOT_NULL) {
            return -1;
        }
    }
    for (int k = 0; k < num_keys; ++k) {
        if (keys[k].transform < MA_KEY_IDENTITY || keys[k].transform > MA_KEY_COND_LE) {
            return -1;
        }
    }
    for (int a = 0; a < num_aggs; ++a) {
        const int32_t kind = aggs[a].kind;
        if (kind < MA_AGG_COUNT_STAR || kind > MA_AGG_COUNT_DISTINCT_I64) return -1;
        if (kind == MA_AGG_SUM_I64 || kind == MA_AGG_AVG_I64) needs_agg_hi = true;
        if (kind == MA_AGG_SUM_COND_COUNT) {
            if (aggs[a].aux_op < MA_PRED_EQ || aggs[a].aux_op > MA_PRED_GE) return -1;
        } else if (kind == MA_AGG_MIN_I64 || kind == MA_AGG_MAX_I64) {
            if (aggs[a].aux_op < MA_KEY_IDENTITY || aggs[a].aux_op > MA_KEY_COND_LE) return -1;
        }
    }
    if (needs_agg_hi && max_out > 0 && !out_agg_hi) return -1;

    // Collect and resolve all referenced resident COL_FIXED / COL_FIXED_COMP columns.
    // Under tight VRAM budgets where ShouldUseFixedCompTileStreaming triggers, run a zero-flat
    // 2M-row UnpackFixedCompTile streaming pass for ungrouped and bounded-span direct grouped aggs.
    std::unordered_map<uint32_t, std::shared_ptr<GpuColEntry>> entry_map;
    auto fetch_entry = [&](uint32_t col_id) -> std::shared_ptr<GpuColEntry> {
        auto it = entry_map.find(col_id);
        if (it != entry_map.end()) return it->second;
        auto e = Store().Find({table_hash, row_count, col_id, 0u});
        if (!e) return nullptr;
        if ((e->layout == COL_FIXED && e->fixed) ||
            (e->layout == COL_FIXED_COMP && e->fixed_comp)) {
            entry_map.emplace(col_id, e);
            return e;
        }
        return nullptr;
    };

    bool any_tile_stream = false;
    for (int f = 0; f < num_filters; ++f) {
        auto e = fetch_entry(filters[f].col_id);
        if (!e) return -2;
        if (e->layout == COL_FIXED_COMP && !Store().GetLazyFlat(e) &&
            ShouldUseFixedCompTileStreaming(*e->fixed_comp)) {
            any_tile_stream = true;
        }
    }
    for (int k = 0; k < num_keys; ++k) {
        auto e = fetch_entry(keys[k].col_id);
        if (!e) return -2;
        if (e->layout == COL_FIXED_COMP && !Store().GetLazyFlat(e) &&
            ShouldUseFixedCompTileStreaming(*e->fixed_comp)) {
            any_tile_stream = true;
        }
    }
    for (int a = 0; a < num_aggs; ++a) {
        if (aggs[a].kind == MA_AGG_COUNT_STAR) continue;
        auto e = fetch_entry(aggs[a].col_id);
        if (!e) return -2;
        if (e->layout == COL_FIXED_COMP && !Store().GetLazyFlat(e) &&
            ShouldUseFixedCompTileStreaming(*e->fixed_comp)) {
            any_tile_stream = true;
        }
    }

    // Tight-VRAM 2M-row UnpackFixedCompTile streaming path (zero full-column flat allocation!)
    if (any_tile_stream) {
        auto make_meta_stub = [](const std::shared_ptr<GpuColEntry> &e) -> GpuFixedCol {
            GpuFixedCol stub{};
            if (e->layout == COL_FIXED && e->fixed) {
                stub.rows = e->fixed->rows;
                stub.width = e->fixed->width;
                stub.has_null = e->fixed->has_null;
                stub.min_val = e->fixed->min_val;
                stub.max_val = e->fixed->max_val;
            } else {
                const auto &fc = *e->fixed_comp;
                stub.rows = fc.total_rows;
                stub.width = FixedCompAutoNarrowWidth(fc);
                stub.has_null = fc.has_null;
                stub.min_val = fc.has_minmax ? fc.min_val : INT64_MIN;
                stub.max_val = fc.has_minmax ? fc.max_val : INT64_MAX;
            }
            return stub;
        };

        DevAggPack tap{};
        tap.num_aggs = static_cast<uint32_t>(num_aggs);
        bool t_has_arb_distinct = false;
        bool t_has_minmax = false;
        for (int a = 0; a < num_aggs; ++a) {
            DevAggItem &ai = tap.items[a];
            ai.kind = aggs[a].kind;
            ai.aux_op = aggs[a].aux_op;
            ai.aux_val = aggs[a].aux_val;
            ai.lo_idx = -1;
            ai.hi_idx = -1;
            ai.cnt_idx = -1;
            if (aggs[a].kind == MA_AGG_COUNT_STAR) continue;
            const auto &e = entry_map[aggs[a].col_id];
            const GpuFixedCol stub = make_meta_stub(e);
            ai.width = stub.width;
            ai.zmin = stub.min_val;
            switch (aggs[a].kind) {
            case MA_AGG_COUNT_NONNULL:
                if (stub.has_null) ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                break;
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64:
                ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                ai.hi_idx = static_cast<int8_t>(tap.num_hi++);
                if (stub.has_null) ai.cnt_idx = static_cast<int8_t>(tap.num_cnt++);
                break;
            case MA_AGG_MIN_I64:
            case MA_AGG_MAX_I64:
                ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                if (stub.has_null) ai.cnt_idx = static_cast<int8_t>(tap.num_cnt++);
                t_has_minmax = true;
                break;
            case MA_AGG_SUM_COND_COUNT:
                ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                break;
            case MA_AGG_COUNT_DISTINCT_I64: {
                const bool have_mm =
                    (e->layout == COL_FIXED) || (e->fixed_comp && e->fixed_comp->has_minmax);
                const bool small_dom =
                    have_mm && (stub.max_val >= stub.min_val) &&
                    ((static_cast<uint64_t>(stub.max_val) - static_cast<uint64_t>(stub.min_val)) <
                     64ULL);
                if (small_dom) {
                    ai.is_small_distinct = 1u;
                    ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                } else {
                    ai.is_arb_distinct = 1u;
                    t_has_arb_distinct = true;
                }
                break;
            }
            default:
                break;
            }
        }

        DevDirectKeyDesc tdk{};
        bool t_use_direct = false;
        if (num_keys == 1) {
            const auto &ek0 = entry_map[keys[0].col_id];
            const bool have_mm0 =
                (ek0->layout == COL_FIXED) || (ek0->fixed_comp && ek0->fixed_comp->has_minmax);
            const GpuFixedCol s0 = make_meta_stub(ek0);
            int64_t b0 = 0LL;
            uint32_t sp0 = 0u;
            if ((have_mm0 || keys[0].transform != MA_KEY_IDENTITY) &&
                TryGetSmallKeyDomain(keys[0], s0, b0, sp0)) {
                const uint32_t slots0 = sp0 + (s0.has_null ? 1u : 0u);
                if (slots0 >= 1u && slots0 <= kDirectMaxSlots) {
                    tdk.num_keys = 1u;
                    tdk.total_slots = slots0;
                    tdk.base[0] = b0;
                    tdk.span[0] = sp0;
                    tdk.stride[0] = 1u;
                    t_use_direct = true;
                }
            }
        } else if (num_keys == 2) {
            const auto &ek0 = entry_map[keys[0].col_id];
            const auto &ek1 = entry_map[keys[1].col_id];
            const bool have_mm0 =
                (ek0->layout == COL_FIXED) || (ek0->fixed_comp && ek0->fixed_comp->has_minmax);
            const bool have_mm1 =
                (ek1->layout == COL_FIXED) || (ek1->fixed_comp && ek1->fixed_comp->has_minmax);
            const GpuFixedCol s0 = make_meta_stub(ek0);
            const GpuFixedCol s1 = make_meta_stub(ek1);
            int64_t b0 = 0LL, b1 = 0LL;
            uint32_t sp0 = 0u, sp1 = 0u;
            if ((have_mm0 || keys[0].transform != MA_KEY_IDENTITY) &&
                (have_mm1 || keys[1].transform != MA_KEY_IDENTITY) &&
                TryGetSmallKeyDomain(keys[0], s0, b0, sp0) &&
                TryGetSmallKeyDomain(keys[1], s1, b1, sp1)) {
                const uint32_t slots0 = sp0 + (s0.has_null ? 1u : 0u);
                const uint32_t slots1 = sp1 + (s1.has_null ? 1u : 0u);
                const uint64_t prod = static_cast<uint64_t>(slots0) * static_cast<uint64_t>(slots1);
                if (prod >= 1ULL && prod <= static_cast<uint64_t>(kDirectMaxSlots)) {
                    tdk.num_keys = 2u;
                    tdk.total_slots = static_cast<uint32_t>(prod);
                    tdk.base[0] = b0;
                    tdk.span[0] = sp0;
                    tdk.stride[0] = slots1;
                    tdk.base[1] = b1;
                    tdk.span[1] = sp1;
                    tdk.stride[1] = 1u;
                    t_use_direct = true;
                }
            }
        }

        if (!t_has_arb_distinct && (num_keys == 0 || t_use_direct)) {
            constexpr uint32_t kTileRows = 1u << 21; // 2M rows per tile
            constexpr uint32_t kTileBlks = kTileRows / 65536u;

            struct TileColSlot {
                uint32_t col_id = 0u;
                std::shared_ptr<GpuColEntry> entry;
                uint8_t dst_w = 8u;
                bool is_comp = false;
                void *d_tile_data = nullptr;
                uint8_t *d_tile_valid = nullptr;
            };
            std::vector<TileColSlot> tcols;
            std::unordered_map<uint32_t, size_t> col_to_slot;
            tcols.reserve(entry_map.size());
            size_t tile_buf_bytes = Align256(size_t(kTileBlks) * sizeof(uint32_t));
            for (const auto &kv : entry_map) {
                TileColSlot tc;
                tc.col_id = kv.first;
                tc.entry = kv.second;
                tc.is_comp = (kv.second->layout == COL_FIXED_COMP && kv.second->fixed_comp);
                if (tc.is_comp) {
                    tc.dst_w = FixedCompAutoNarrowWidth(*kv.second->fixed_comp);
                    tile_buf_bytes += Align256(size_t(kTileRows) * tc.dst_w);
                    if (kv.second->fixed_comp->has_null) {
                        tile_buf_bytes += Align256(size_t(kTileRows));
                    }
                } else {
                    tc.dst_w = kv.second->fixed->width;
                }
                col_to_slot.emplace(kv.first, tcols.size());
                tcols.push_back(std::move(tc));
            }

            const uint32_t S = (num_keys == 0) ? 1u : tdk.total_slots;
            size_t acc_bytes = 4096u;
            if (num_keys == 0) {
                acc_bytes += Align256(sizeof(uint64_t)) +
                             Align256(TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(uint64_t)) * 3u;
            } else {
                acc_bytes += Align256(size_t(S) * sizeof(uint64_t)) +
                             Align256(size_t(tap.num_lo) * size_t(S) * sizeof(uint64_t)) +
                             Align256(size_t(tap.num_hi) * size_t(S) * sizeof(int64_t)) +
                             Align256(size_t(tap.num_cnt) * size_t(S) * sizeof(uint64_t)) +
                             Align256(size_t(S) * sizeof(uint32_t)) +
                             Align256(size_t(num_aggs) * size_t(S) * sizeof(uint64_t)) * 3u;
            }

            const size_t tile_hmeta =
                (num_keys == 0) ? 4096u : (Align256(size_t(S) * sizeof(uint64_t)) + 4096u);
            auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY,
                                                           tile_buf_bytes + acc_bytes);
            if (!sc || !sc.Ensure(tile_buf_bytes + acc_bytes, tile_hmeta)) return -2;
            hipStream_t stream = sc.stream();

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_tile_blks = ba.Alloc<uint32_t>(kTileBlks);
            for (auto &tc : tcols) {
                if (tc.is_comp) {
                    tc.d_tile_data = ba.Alloc<uint8_t>(size_t(kTileRows) * tc.dst_w);
                    if (tc.entry->fixed_comp->has_null) {
                        tc.d_tile_valid = ba.Alloc<uint8_t>(kTileRows);
                    }
                }
            }
            uint32_t h_tblks[kTileBlks];
            for (uint32_t b = 0u; b < kTileBlks; ++b) h_tblks[b] = b;
            if (hipMemcpyAsync(d_tile_blks, h_tblks, sizeof(h_tblks), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }

            DevFilterPack tfp{};
            tfp.num_filters = static_cast<uint32_t>(num_filters);
            for (int f = 0; f < num_filters; ++f) {
                tfp.items[f].val = filters[f].val;
                tfp.items[f].pred_op = filters[f].pred_op;
                tfp.items[f].width = tcols[col_to_slot[filters[f].col_id]].dst_w;
            }
            DevKeyPack tkp{};
            tkp.num_keys = static_cast<uint32_t>(num_keys);
            for (int k = 0; k < num_keys; ++k) {
                tkp.items[k].cmp_val = keys[k].cmp_val;
                tkp.items[k].transform = keys[k].transform;
                tkp.items[k].width = tcols[col_to_slot[keys[k].col_id]].dst_w;
            }

            auto bind_tile_ptrs = [&](uint64_t tile_start) {
                auto get_ptrs = [&](uint32_t cid, const void *&dd, const uint8_t *&dv) {
                    const auto &tc = tcols[col_to_slot[cid]];
                    if (tc.is_comp) {
                        dd = tc.d_tile_data;
                        dv = tc.d_tile_valid;
                    } else {
                        const auto &fc = *tc.entry->fixed;
                        dd = static_cast<const uint8_t *>(fc.d_data) +
                             static_cast<size_t>(tile_start) * fc.width;
                        dv = fc.d_valid ? (fc.d_valid + tile_start) : nullptr;
                    }
                };
                for (int f = 0; f < num_filters; ++f) {
                    get_ptrs(filters[f].col_id, tfp.items[f].d_data, tfp.items[f].d_valid);
                }
                for (int k = 0; k < num_keys; ++k) {
                    get_ptrs(keys[k].col_id, tkp.items[k].d_data, tkp.items[k].d_valid);
                }
                for (int a = 0; a < num_aggs; ++a) {
                    if (aggs[a].kind == MA_AGG_COUNT_STAR) continue;
                    get_ptrs(aggs[a].col_id, tap.items[a].d_data, tap.items[a].d_valid);
                }
            };

            if (num_keys == 0) {
                uint64_t *d_matched_rows = ba.Alloc<uint64_t>(1);
                uint64_t *d_out_lo = ba.Alloc<uint64_t>(TQEX_GPU_MULTI_AGG_MAX_AGGS);
                int64_t *d_out_hi = ba.Alloc<int64_t>(TQEX_GPU_MULTI_AGG_MAX_AGGS);
                uint64_t *d_out_cnt = ba.Alloc<uint64_t>(TQEX_GPU_MULTI_AGG_MAX_AGGS);

                uint64_t h_init_lo[TQEX_GPU_MULTI_AGG_MAX_AGGS]{};
                for (int a = 0; a < num_aggs; ++a) {
                    if (aggs[a].kind == MA_AGG_MIN_I64) {
                        h_init_lo[a] = static_cast<uint64_t>(INT64_MAX);
                    } else if (aggs[a].kind == MA_AGG_MAX_I64) {
                        h_init_lo[a] = static_cast<uint64_t>(INT64_MIN);
                    }
                }
                if (hipMemsetAsync(d_matched_rows, 0, sizeof(uint64_t), stream) != hipSuccess ||
                    hipMemcpyAsync(d_out_lo, h_init_lo, sizeof(h_init_lo), hipMemcpyHostToDevice,
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_out_hi, 0, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(int64_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_out_cnt, 0, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                                   stream) != hipSuccess) {
                    return -1;
                }

                for (uint64_t t0 = 0ULL; t0 < row_count; t0 += kTileRows) {
                    const uint32_t trows = static_cast<uint32_t>(
                        std::min<uint64_t>(kTileRows, row_count - t0));
                    for (auto &tc : tcols) {
                        if (tc.is_comp) {
                            if (UnpackFixedCompTile(*tc.entry->fixed_comp, t0, trows, tc.dst_w,
                                                    tc.d_tile_data, tc.d_tile_valid, stream) != 0) {
                                return -1;
                            }
                        }
                    }
                    bind_tile_ptrs(t0);
                    const uint32_t nblks = (trows + 65535u) / 65536u;
                    const DevBlockDomain tdom = MakeMultiBlockDomain(d_tile_blks, nblks, trows);
                    UngroupedMultiAggKernel<<<BlockDomainGrid(tdom), 256, 0, stream>>>(
                        tdom, tfp, tap, d_matched_rows, d_out_lo, d_out_hi, d_out_cnt);
                    if (hipGetLastError() != hipSuccess) return -1;
                }

                uint64_t *h_meta_u64 = reinterpret_cast<uint64_t *>(sc.h_meta());
                uint64_t *h_lo = h_meta_u64 + 1;
                int64_t *h_hi = reinterpret_cast<int64_t *>(h_lo + TQEX_GPU_MULTI_AGG_MAX_AGGS);
                uint64_t *h_cnt = reinterpret_cast<uint64_t *>(h_hi + TQEX_GPU_MULTI_AGG_MAX_AGGS);
                if (hipMemcpyAsync(h_meta_u64, d_matched_rows, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_lo, d_out_lo, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_hi, d_out_hi, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_cnt, d_out_cnt, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }

                const uint64_t matched = h_meta_u64[0];
                const size_t out_stride = static_cast<size_t>(max_out);
                if (matched == 0ULL) {
                    WriteEmptyAggOutputs(num_aggs, max_out, out_agg_lo, out_agg_hi, out_agg_cnt);
                    *out_num_groups = 1;
                    return 0;
                }
                for (int a = 0; a < num_aggs; ++a) {
                    const DevAggItem &ai = tap.items[a];
                    const size_t idx = static_cast<size_t>(a) * out_stride;
                    if (out_agg_hi) out_agg_hi[idx] = 0LL;
                    switch (ai.kind) {
                    case MA_AGG_COUNT_STAR:
                        out_agg_lo[idx] = matched;
                        out_agg_cnt[idx] = static_cast<int64_t>(matched);
                        break;
                    case MA_AGG_COUNT_NONNULL: {
                        const uint64_t c = (ai.lo_idx >= 0) ? h_lo[a] : matched;
                        out_agg_lo[idx] = c;
                        out_agg_cnt[idx] = static_cast<int64_t>(c);
                        break;
                    }
                    case MA_AGG_SUM_I64:
                    case MA_AGG_AVG_I64:
                        out_agg_cnt[idx] = static_cast<int64_t>(h_cnt[a]);
                        if (h_cnt[a] > 0ULL) {
                            out_agg_lo[idx] = h_lo[a];
                            if (out_agg_hi) out_agg_hi[idx] = h_hi[a];
                        } else {
                            out_agg_lo[idx] = 0ULL;
                            if (out_agg_hi) out_agg_hi[idx] = 0LL;
                        }
                        break;
                    case MA_AGG_MIN_I64:
                    case MA_AGG_MAX_I64:
                        out_agg_cnt[idx] = static_cast<int64_t>(h_cnt[a]);
                        out_agg_lo[idx] = (h_cnt[a] > 0ULL) ? h_lo[a] : 0ULL;
                        break;
                    case MA_AGG_SUM_COND_COUNT:
                        out_agg_lo[idx] = h_lo[a];
                        out_agg_cnt[idx] = static_cast<int64_t>(matched);
                        break;
                    case MA_AGG_COUNT_DISTINCT_I64: {
                        const uint64_t pop = static_cast<uint64_t>(PopcountU64Host(h_lo[a]));
                        out_agg_lo[idx] = pop;
                        out_agg_cnt[idx] = static_cast<int64_t>(pop);
                        break;
                    }
                    default:
                        break;
                    }
                }
                *out_num_groups = 1;
                return 0;
            } else {
                // Direct-Indexed Grouped 2M-row Tile-Streaming Path
                uint64_t *d_rows = ba.Alloc<uint64_t>(S);
                uint64_t *d_lo_all =
                    tap.num_lo ? ba.Alloc<uint64_t>(size_t(tap.num_lo) * S) : nullptr;
                int64_t *d_hi_all =
                    tap.num_hi ? ba.Alloc<int64_t>(size_t(tap.num_hi) * S) : nullptr;
                uint64_t *d_cnt_all =
                    tap.num_cnt ? ba.Alloc<uint64_t>(size_t(tap.num_cnt) * S) : nullptr;
                uint32_t *d_active_slots = ba.Alloc<uint32_t>(S);
                uint64_t *d_out_lo = num_aggs ? ba.Alloc<uint64_t>(size_t(num_aggs) * S) : nullptr;
                int64_t *d_out_hi = num_aggs ? ba.Alloc<int64_t>(size_t(num_aggs) * S) : nullptr;
                int64_t *d_out_cnt = num_aggs ? ba.Alloc<int64_t>(size_t(num_aggs) * S) : nullptr;

                if (hipMemsetAsync(d_rows, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess ||
                    (d_lo_all &&
                     hipMemsetAsync(d_lo_all, 0, size_t(tap.num_lo) * S * sizeof(uint64_t),
                                    stream) != hipSuccess) ||
                    (d_hi_all &&
                     hipMemsetAsync(d_hi_all, 0, size_t(tap.num_hi) * S * sizeof(int64_t),
                                    stream) != hipSuccess) ||
                    (d_cnt_all &&
                     hipMemsetAsync(d_cnt_all, 0, size_t(tap.num_cnt) * S * sizeof(uint64_t),
                                    stream) != hipSuccess)) {
                    return -1;
                }
                if (t_has_minmax) {
                    const uint32_t iblks = std::min<uint32_t>((S + 255u) / 256u, 1024u);
                    InitAggPlanesKernel<<<iblks, 256, 0, stream>>>(tap, S, d_lo_all);
                }

                for (uint64_t t0 = 0ULL; t0 < row_count; t0 += kTileRows) {
                    const uint32_t trows = static_cast<uint32_t>(
                        std::min<uint64_t>(kTileRows, row_count - t0));
                    for (auto &tc : tcols) {
                        if (tc.is_comp) {
                            if (UnpackFixedCompTile(*tc.entry->fixed_comp, t0, trows, tc.dst_w,
                                                    tc.d_tile_data, tc.d_tile_valid, stream) != 0) {
                                return -1;
                            }
                        }
                    }
                    bind_tile_ptrs(t0);
                    const uint32_t nblks = (trows + 65535u) / 65536u;
                    const DevBlockDomain tdom = MakeMultiBlockDomain(d_tile_blks, nblks, trows);
                    const uint32_t grid = BlockDomainGrid(tdom);
                    const size_t smem_bytes =
                        (1u + tap.num_lo + tap.num_hi + tap.num_cnt) * size_t(S) *
                        sizeof(uint64_t);
                    if (S <= kDirectSmemMaxSlots && smem_bytes <= kDirectSmemMaxBytes) {
                        DirectSmemMultiAggKernel<<<grid, 256, smem_bytes, stream>>>(
                            tdom, tfp, tkp, tdk, tap, d_rows, d_lo_all, d_hi_all, d_cnt_all);
                    } else {
                        DirectGlobalMultiAggKernel<<<grid, 256, 0, stream>>>(
                            tdom, tfp, tkp, tdk, tap, d_rows, d_lo_all, d_hi_all, d_cnt_all);
                    }
                    if (hipGetLastError() != hipSuccess) return -1;
                }

                uint64_t *h_rows = reinterpret_cast<uint64_t *>(sc.h_meta());
                if (hipMemcpyAsync(h_rows, d_rows, size_t(S) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                std::vector<uint32_t> active_slots;
                active_slots.reserve(std::min<uint32_t>(S, 1024u));
                for (uint32_t s = 0u; s < S; ++s) {
                    if (h_rows[s] > 0ULL) active_slots.push_back(s);
                }
                const uint32_t G = static_cast<uint32_t>(active_slots.size());
                if (G == 0u) {
                    *out_num_groups = 0;
                    return 0;
                }
                if (G > static_cast<uint32_t>(max_out)) return -2;

                const size_t out_stride = static_cast<size_t>(max_out);
                for (uint32_t g = 0u; g < G; ++g) {
                    const uint32_t s = active_slots[g];
                    if (num_keys == 1) {
                        if (s == tdk.span[0]) {
                            out_keys[g] = 0LL;
                            out_key_nulls[g] = 1u;
                        } else {
                            out_keys[g] =
                                static_cast<int64_t>(static_cast<uint64_t>(tdk.base[0]) + s);
                            out_key_nulls[g] = 0u;
                        }
                    } else {
                        const uint32_t s0 = s / tdk.stride[0];
                        const uint32_t s1 = s % tdk.stride[0];
                        if (s0 == tdk.span[0]) {
                            out_keys[g] = 0LL;
                            out_key_nulls[g] = 1u;
                        } else {
                            out_keys[g] =
                                static_cast<int64_t>(static_cast<uint64_t>(tdk.base[0]) + s0);
                            out_key_nulls[g] = 0u;
                        }
                        if (s1 == tdk.span[1]) {
                            out_keys[out_stride + g] = 0LL;
                            out_key_nulls[out_stride + g] = 1u;
                        } else {
                            out_keys[out_stride + g] =
                                static_cast<int64_t>(static_cast<uint64_t>(tdk.base[1]) + s1);
                            out_key_nulls[out_stride + g] = 0u;
                        }
                    }
                }

                if (num_aggs > 0) {
                    if (hipMemcpyAsync(d_active_slots, active_slots.data(),
                                       size_t(G) * sizeof(uint32_t), hipMemcpyHostToDevice,
                                       stream) != hipSuccess) {
                        return -1;
                    }
                    const uint32_t gblks = (G + 255u) / 256u;
                    DirectGatherAggsKernel<<<gblks, 256, 0, stream>>>(
                        d_active_slots, G, S, tap, d_rows, d_lo_all, d_hi_all, d_cnt_all,
                        d_out_lo, d_out_hi, d_out_cnt);
                    if (hipGetLastError() != hipSuccess) return -1;
                    for (int a = 0; a < num_aggs; ++a) {
                        const size_t src_off = static_cast<size_t>(a) * G;
                        const size_t dst_off = static_cast<size_t>(a) * out_stride;
                        if (hipMemcpyAsync(out_agg_lo + dst_off, d_out_lo + src_off,
                                           size_t(G) * sizeof(uint64_t), hipMemcpyDeviceToHost,
                                           stream) != hipSuccess ||
                            hipMemcpyAsync(out_agg_cnt + dst_off, d_out_cnt + src_off,
                                           size_t(G) * sizeof(int64_t), hipMemcpyDeviceToHost,
                                           stream) != hipSuccess) {
                            return -1;
                        }
                        if (out_agg_hi) {
                            if (hipMemcpyAsync(out_agg_hi + dst_off, d_out_hi + src_off,
                                               size_t(G) * sizeof(int64_t), hipMemcpyDeviceToHost,
                                               stream) != hipSuccess) {
                                return -1;
                            }
                        }
                    }
                    if (hipStreamSynchronize(stream) != hipSuccess) return -1;
                }
                *out_num_groups = static_cast<int>(G);
                return 0;
            }
        }
    }

    // Standard Tier-B path: resolve all referenced COL_FIXED / COL_FIXED_COMP columns via
    // ResolveFixedColView (keeping both entries and materialized flat views pinned across sync).
    std::unordered_map<uint32_t, std::shared_ptr<GpuFixedCol>> resolved_flat;
    auto resolve_fixed = [&](uint32_t col_id) -> const GpuFixedCol * {
        auto it = resolved_flat.find(col_id);
        if (it != resolved_flat.end()) return it->second.get();
        auto e = fetch_entry(col_id);
        if (!e) return nullptr;
        auto flat = ResolveFixedColView({table_hash, row_count, col_id, 0u}, e, nullptr);
        if (!flat) return nullptr;
        const GpuFixedCol *p = flat.get();
        resolved_flat.emplace(col_id, std::move(flat));
        return p;
    };

    const GpuFixedCol *filt_cols[TQEX_GPU_MULTI_AGG_MAX_FILTERS]{};
    const GpuFixedCol *key_cols[TQEX_GPU_MULTI_AGG_MAX_KEYS]{};

    DevFilterPack fp{};
    fp.num_filters = static_cast<uint32_t>(num_filters);
    for (int f = 0; f < num_filters; ++f) {
        const GpuFixedCol *c = resolve_fixed(filters[f].col_id);
        if (!c) return -2;
        filt_cols[f] = c;
        fp.items[f].d_data = c->d_data;
        fp.items[f].d_valid = c->d_valid;
        fp.items[f].val = filters[f].val;
        fp.items[f].pred_op = filters[f].pred_op;
        fp.items[f].width = c->width;
    }

    DevKeyPack kp{};
    kp.num_keys = static_cast<uint32_t>(num_keys);
    for (int k = 0; k < num_keys; ++k) {
        const GpuFixedCol *c = resolve_fixed(keys[k].col_id);
        if (!c) return -2;
        key_cols[k] = c;
        kp.items[k].d_data = c->d_data;
        kp.items[k].d_valid = c->d_valid;
        kp.items[k].cmp_val = keys[k].cmp_val;
        kp.items[k].transform = keys[k].transform;
        kp.items[k].width = c->width;
    }

    DevAggPack ap{};
    ap.num_aggs = static_cast<uint32_t>(num_aggs);
    bool has_arb_distinct = false;
    bool has_minmax = false;
    for (int a = 0; a < num_aggs; ++a) {
        DevAggItem &ai = ap.items[a];
        ai.kind = aggs[a].kind;
        ai.aux_op = aggs[a].aux_op;
        ai.aux_val = aggs[a].aux_val;
        ai.lo_idx = -1;
        ai.hi_idx = -1;
        ai.cnt_idx = -1;

        if (aggs[a].kind == MA_AGG_COUNT_STAR) {
            continue;
        }
        const GpuFixedCol *c = resolve_fixed(aggs[a].col_id);
        if (!c) return -2;
        ai.d_data = c->d_data;
        ai.d_valid = c->d_valid;
        ai.width = c->width;
        ai.zmin = c->min_val;

        switch (aggs[a].kind) {
        case MA_AGG_COUNT_NONNULL:
            if (c->has_null) ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            break;
        case MA_AGG_SUM_I64:
        case MA_AGG_AVG_I64:
            ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            ai.hi_idx = static_cast<int8_t>(ap.num_hi++);
            if (c->has_null) ai.cnt_idx = static_cast<int8_t>(ap.num_cnt++);
            break;
        case MA_AGG_MIN_I64:
        case MA_AGG_MAX_I64:
            ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            if (c->has_null) ai.cnt_idx = static_cast<int8_t>(ap.num_cnt++);
            has_minmax = true;
            break;
        case MA_AGG_SUM_COND_COUNT:
            ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            break;
        case MA_AGG_COUNT_DISTINCT_I64: {
            const bool small_dom =
                (c->max_val >= c->min_val) &&
                ((static_cast<uint64_t>(c->max_val) - static_cast<uint64_t>(c->min_val)) < 64ULL);
            if (small_dom) {
                ai.is_small_distinct = 1u;
                ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            } else {
                ai.is_arb_distinct = 1u;
                has_arb_distinct = true;
            }
            break;
        }
        default:
            break;
        }
    }

    // Host-side 64K-row ZoneMap block pruning across all filters
    std::vector<uint32_t> active_blks;
    SelectActiveMultiBlocks(row_count, num_filters, filters, filt_cols, active_blks);
    if (active_blks.empty()) {
        if (num_keys == 0) {
            WriteEmptyAggOutputs(num_aggs, max_out, out_agg_lo, out_agg_hi, out_agg_cnt);
            *out_num_groups = 1;
        } else {
            *out_num_groups = 0;
        }
        return 0;
    }

    const uint32_t num_active_blks = static_cast<uint32_t>(active_blks.size());
    const uint64_t active_row_ub =
        std::min<uint64_t>(row_count, static_cast<uint64_t>(num_active_blks) * 65536ULL);

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u);
    if (!sc) return -2;

    // =========================================================================
    // PATH 1: Ungrouped Multi-Agg (num_keys == 0)
    // =========================================================================
    if (num_keys == 0) {
        const size_t base_need =
            Align256(size_t(num_active_blks) * sizeof(uint32_t)) +
            Align256(sizeof(uint64_t)) +
            Align256(TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(uint64_t)) * 3u +
            4096u;
        if (!sc.Ensure(base_need)) return -2;
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active_blks);
        uint64_t *d_matched_rows = ba.Alloc<uint64_t>(1);
        uint64_t *d_out_lo = ba.Alloc<uint64_t>(TQEX_GPU_MULTI_AGG_MAX_AGGS);
        int64_t *d_out_hi = ba.Alloc<int64_t>(TQEX_GPU_MULTI_AGG_MAX_AGGS);
        uint64_t *d_out_cnt = ba.Alloc<uint64_t>(TQEX_GPU_MULTI_AGG_MAX_AGGS);

        uint64_t h_init_lo[TQEX_GPU_MULTI_AGG_MAX_AGGS]{};
        for (int a = 0; a < num_aggs; ++a) {
            if (aggs[a].kind == MA_AGG_MIN_I64) {
                h_init_lo[a] = static_cast<uint64_t>(INT64_MAX);
            } else if (aggs[a].kind == MA_AGG_MAX_I64) {
                h_init_lo[a] = static_cast<uint64_t>(INT64_MIN);
            }
        }

        if (hipMemcpyAsync(d_active_blks, active_blks.data(),
                           size_t(num_active_blks) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_matched_rows, 0, sizeof(uint64_t), stream) != hipSuccess ||
            hipMemcpyAsync(d_out_lo, h_init_lo, sizeof(h_init_lo),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_out_hi, 0, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(int64_t),
                           stream) != hipSuccess ||
            hipMemsetAsync(d_out_cnt, 0, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                           stream) != hipSuccess) {
            return -1;
        }

        const DevBlockDomain dom = MakeMultiBlockDomain(d_active_blks, num_active_blks, row_count);
        const uint32_t grid = BlockDomainGrid(dom);
        UngroupedMultiAggKernel<<<grid, 256, 0, stream>>>(
            dom, fp, ap, d_matched_rows, d_out_lo, d_out_hi, d_out_cnt);

        uint64_t *h_meta_u64 = reinterpret_cast<uint64_t *>(sc.h_meta());
        uint64_t *h_lo = h_meta_u64 + 1;
        int64_t *h_hi = reinterpret_cast<int64_t *>(h_lo + TQEX_GPU_MULTI_AGG_MAX_AGGS);
        uint64_t *h_cnt = reinterpret_cast<uint64_t *>(h_hi + TQEX_GPU_MULTI_AGG_MAX_AGGS);

        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta_u64, d_matched_rows, sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_lo, d_out_lo, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_hi, d_out_hi, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(int64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_out_cnt, TQEX_GPU_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        const uint64_t matched = h_meta_u64[0];
        const size_t out_stride = static_cast<size_t>(max_out);
        if (matched == 0ULL) {
            WriteEmptyAggOutputs(num_aggs, max_out, out_agg_lo, out_agg_hi, out_agg_cnt);
            *out_num_groups = 1;
            return 0;
        }

        for (int a = 0; a < num_aggs; ++a) {
            const DevAggItem &ai = ap.items[a];
            const size_t idx = static_cast<size_t>(a) * out_stride;
            if (out_agg_hi) out_agg_hi[idx] = 0LL;
            switch (ai.kind) {
            case MA_AGG_COUNT_STAR:
                out_agg_lo[idx] = matched;
                out_agg_cnt[idx] = static_cast<int64_t>(matched);
                break;
            case MA_AGG_COUNT_NONNULL: {
                const uint64_t c = (ai.lo_idx >= 0) ? h_lo[a] : matched;
                out_agg_lo[idx] = c;
                out_agg_cnt[idx] = static_cast<int64_t>(c);
                break;
            }
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64:
                out_agg_cnt[idx] = static_cast<int64_t>(h_cnt[a]);
                if (h_cnt[a] > 0ULL) {
                    out_agg_lo[idx] = h_lo[a];
                    if (out_agg_hi) out_agg_hi[idx] = h_hi[a];
                } else {
                    out_agg_lo[idx] = 0ULL;
                    if (out_agg_hi) out_agg_hi[idx] = 0LL;
                }
                break;
            case MA_AGG_MIN_I64:
            case MA_AGG_MAX_I64:
                out_agg_cnt[idx] = static_cast<int64_t>(h_cnt[a]);
                out_agg_lo[idx] = (h_cnt[a] > 0ULL) ? h_lo[a] : 0ULL;
                break;
            case MA_AGG_SUM_COND_COUNT:
                out_agg_lo[idx] = h_lo[a];
                out_agg_cnt[idx] = static_cast<int64_t>(matched);
                break;
            case MA_AGG_COUNT_DISTINCT_I64:
                if (ai.is_small_distinct) {
                    const uint64_t pop = static_cast<uint64_t>(PopcountU64Host(h_lo[a]));
                    out_agg_lo[idx] = pop;
                    out_agg_cnt[idx] = static_cast<int64_t>(pop);
                } else {
                    out_agg_lo[idx] = 0ULL;
                    out_agg_cnt[idx] = 0LL;
                }
                break;
            default:
                break;
            }
        }

        // Pass 2 for arbitrary-domain ungrouped COUNT(DISTINCT)
        if (has_arb_distinct) {
            const size_t keep_bytes = Align256(size_t(num_active_blks) * sizeof(uint32_t));
            uint8_t *tail_ptr = sc.d_base() + keep_bytes;
            const size_t tail_cap = (sc.d_cap() > keep_bytes) ? (sc.d_cap() - keep_bytes) : 0u;

            for (int a = 0; a < num_aggs; ++a) {
                const DevAggItem &ai = ap.items[a];
                if (!ai.is_arb_distinct) continue;

                const uint64_t est = std::max<uint64_t>(4096ULL, matched * 2ULL);
                uint64_t dcap = std::min<uint64_t>(NextPow2U64(est), 1ULL << 20);
                constexpr uint64_t kMaxUngroupedDistCap = 1ULL << 26;
                bool solved = false;

                while (dcap <= kMaxUngroupedDistCap && !solved) {
                    const size_t need =
                        Align256(size_t(dcap) * sizeof(uint64_t)) +
                        Align256(sizeof(uint64_t)) +
                        Align256(sizeof(uint32_t)) * 2u;
                    ScopedDevBuf owned;
                    uint8_t *base = nullptr;
                    if (need <= tail_cap) {
                        base = tail_ptr;
                    } else {
                        if (!owned.Alloc(need, stream)) return -2;
                        base = static_cast<uint8_t *>(owned.ptr);
                    }
                    BumpAlloc dba(base, need);
                    uint64_t *d_cnt = dba.Alloc<uint64_t>(1);
                    uint32_t *d_zero = dba.Alloc<uint32_t>(1);
                    uint32_t *d_retry = dba.Alloc<uint32_t>(1);
                    uint64_t *d_tab = dba.Alloc<uint64_t>(dcap);

                    if (hipMemsetAsync(d_cnt, 0, sizeof(uint64_t), stream) != hipSuccess ||
                        hipMemsetAsync(d_zero, 0, sizeof(uint32_t), stream) != hipSuccess ||
                        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                        hipMemsetAsync(d_tab, 0, size_t(dcap) * sizeof(uint64_t), stream) !=
                            hipSuccess) {
                        return -1;
                    }

                    UngroupedDistinctI64Kernel<<<grid, 256, 0, stream>>>(
                        dom, fp, ai.d_data, ai.width, ai.d_valid,
                        d_tab, static_cast<uint32_t>(dcap - 1ULL), d_cnt, d_zero, d_retry);

                    uint64_t *hm_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
                    uint32_t *hm_zero = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
                    uint32_t *hm_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 128u);
                    if (hipGetLastError() != hipSuccess ||
                        hipMemcpyAsync(hm_cnt, d_cnt, sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(hm_zero, d_zero, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(hm_retry, d_retry, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }
                    if (*hm_retry == 0u) {
                        const uint64_t dc = *hm_cnt + (*hm_zero ? 1ULL : 0ULL);
                        const size_t idx = static_cast<size_t>(a) * out_stride;
                        out_agg_lo[idx] = dc;
                        if (out_agg_hi) out_agg_hi[idx] = 0LL;
                        out_agg_cnt[idx] = static_cast<int64_t>(dc);
                        solved = true;
                    } else {
                        if (dcap == kMaxUngroupedDistCap) break;
                        dcap = std::min<uint64_t>(dcap << 2u, kMaxUngroupedDistCap);
                    }
                }
                if (!solved) return -2;
            }
        }

        *out_num_groups = 1;
        return 0;
    }

    // =========================================================================
    // PATH 2: Direct-Indexed Grouped Path (small key domain: total_slots <= 65536)
    // =========================================================================
    DevDirectKeyDesc dk{};
    bool use_direct = false;
    {
        int64_t b0 = 0LL, b1 = 0LL;
        uint32_t sp0 = 0u, sp1 = 0u;
        if (num_keys == 1) {
            if (TryGetSmallKeyDomain(keys[0], *key_cols[0], b0, sp0)) {
                const uint32_t s0 = sp0 + (key_cols[0]->has_null ? 1u : 0u);
                if (s0 >= 1u && s0 <= kDirectMaxSlots) {
                    dk.num_keys = 1u;
                    dk.total_slots = s0;
                    dk.base[0] = b0;
                    dk.span[0] = sp0;
                    dk.stride[0] = 1u;
                    use_direct = true;
                }
            }
        } else if (num_keys == 2) {
            if (TryGetSmallKeyDomain(keys[0], *key_cols[0], b0, sp0) &&
                TryGetSmallKeyDomain(keys[1], *key_cols[1], b1, sp1)) {
                const uint32_t s0 = sp0 + (key_cols[0]->has_null ? 1u : 0u);
                const uint32_t s1 = sp1 + (key_cols[1]->has_null ? 1u : 0u);
                const uint64_t prod = static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1);
                if (prod >= 1ULL && prod <= static_cast<uint64_t>(kDirectMaxSlots)) {
                    dk.num_keys = 2u;
                    dk.total_slots = static_cast<uint32_t>(prod);
                    dk.base[0] = b0;
                    dk.span[0] = sp0;
                    dk.stride[0] = s1;
                    dk.base[1] = b1;
                    dk.span[1] = sp1;
                    dk.stride[1] = 1u;
                    use_direct = true;
                }
            }
        }
    }

    if (use_direct) {
        const uint32_t S = dk.total_slots;
        const size_t keep_prefix =
            Align256(size_t(num_active_blks) * sizeof(uint32_t)) +
            (has_arb_distinct ? Align256(size_t(S) * sizeof(uint32_t)) : 0u);
        const size_t pass1_need =
            keep_prefix +
            Align256(size_t(S) * sizeof(uint64_t)) +                                 // d_rows
            Align256(size_t(ap.num_lo) * size_t(S) * sizeof(uint64_t)) +             // d_lo_all
            Align256(size_t(ap.num_hi) * size_t(S) * sizeof(int64_t)) +              // d_hi_all
            Align256(size_t(ap.num_cnt) * size_t(S) * sizeof(uint64_t)) +            // d_cnt_all
            Align256(size_t(S) * sizeof(uint32_t)) +                                 // d_active_slots
            Align256(size_t(num_aggs) * size_t(S) * sizeof(uint64_t)) * 3u +         // d_out_{lo,hi,cnt}
            4096u;
        if (!sc.Ensure(pass1_need)) return -2;
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active_blks);
        uint32_t *d_slot_gid = has_arb_distinct ? ba.Alloc<uint32_t>(S) : nullptr;
        uint8_t *pass2_tail = ba.cur;
        const size_t pass2_tail_bytes = static_cast<size_t>(ba.end - ba.cur);

        uint64_t *d_rows = ba.Alloc<uint64_t>(S);
        uint64_t *d_lo_all = ap.num_lo ? ba.Alloc<uint64_t>(size_t(ap.num_lo) * S) : nullptr;
        int64_t *d_hi_all = ap.num_hi ? ba.Alloc<int64_t>(size_t(ap.num_hi) * S) : nullptr;
        uint64_t *d_cnt_all = ap.num_cnt ? ba.Alloc<uint64_t>(size_t(ap.num_cnt) * S) : nullptr;
        uint32_t *d_active_slots = ba.Alloc<uint32_t>(S);
        uint64_t *d_out_lo = num_aggs ? ba.Alloc<uint64_t>(size_t(num_aggs) * S) : nullptr;
        int64_t *d_out_hi = num_aggs ? ba.Alloc<int64_t>(size_t(num_aggs) * S) : nullptr;
        int64_t *d_out_cnt = num_aggs ? ba.Alloc<int64_t>(size_t(num_aggs) * S) : nullptr;

        if (hipMemcpyAsync(d_active_blks, active_blks.data(),
                           size_t(num_active_blks) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_rows, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess ||
            (d_lo_all &&
             hipMemsetAsync(d_lo_all, 0, size_t(ap.num_lo) * S * sizeof(uint64_t), stream) !=
                 hipSuccess) ||
            (d_hi_all &&
             hipMemsetAsync(d_hi_all, 0, size_t(ap.num_hi) * S * sizeof(int64_t), stream) !=
                 hipSuccess) ||
            (d_cnt_all &&
             hipMemsetAsync(d_cnt_all, 0, size_t(ap.num_cnt) * S * sizeof(uint64_t), stream) !=
                 hipSuccess)) {
            return -1;
        }
        if (has_minmax) {
            const uint32_t iblks = std::min<uint32_t>((S + 255u) / 256u, 1024u);
            InitAggPlanesKernel<<<iblks, 256, 0, stream>>>(ap, S, d_lo_all);
        }

        const DevBlockDomain dom = MakeMultiBlockDomain(d_active_blks, num_active_blks, row_count);
        const uint32_t grid = BlockDomainGrid(dom);

        const size_t smem_bytes =
            (1u + ap.num_lo + ap.num_hi + ap.num_cnt) * size_t(S) * sizeof(uint64_t);
        if (S <= kDirectSmemMaxSlots && smem_bytes <= kDirectSmemMaxBytes) {
            DirectSmemMultiAggKernel<<<grid, 256, smem_bytes, stream>>>(
                dom, fp, kp, dk, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all);
        } else {
            DirectGlobalMultiAggKernel<<<grid, 256, 0, stream>>>(
                dom, fp, kp, dk, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all);
        }

        const size_t direct_hmeta = Align256(size_t(S) * sizeof(uint64_t)) + 4096u;
        if (direct_hmeta > sc.h_meta_cap() && !sc.Ensure(0u, direct_hmeta)) return -2;
        uint64_t *h_rows = reinterpret_cast<uint64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_rows, d_rows, size_t(S) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        std::vector<uint32_t> active_slots;
        std::vector<uint64_t> h_group_rows;
        active_slots.reserve(std::min<uint32_t>(S, 1024u));
        uint64_t total_matched = 0ULL;
        for (uint32_t s = 0u; s < S; ++s) {
            if (h_rows[s] > 0ULL) {
                active_slots.push_back(s);
                h_group_rows.push_back(h_rows[s]);
                total_matched += h_rows[s];
            }
        }
        const uint32_t G = static_cast<uint32_t>(active_slots.size());
        if (G == 0u) {
            *out_num_groups = 0;
            return 0;
        }
        if (G > static_cast<uint32_t>(max_out)) return -2;

        // Decode keys directly on host into caller's column-major output buffers
        const size_t out_stride = static_cast<size_t>(max_out);
        for (uint32_t g = 0u; g < G; ++g) {
            const uint32_t s = active_slots[g];
            if (num_keys == 1) {
                if (s == dk.span[0]) {
                    out_keys[g] = 0LL;
                    out_key_nulls[g] = 1u;
                } else {
                    out_keys[g] = static_cast<int64_t>(static_cast<uint64_t>(dk.base[0]) + s);
                    out_key_nulls[g] = 0u;
                }
            } else {
                const uint32_t s0 = s / dk.stride[0];
                const uint32_t s1 = s % dk.stride[0];
                if (s0 == dk.span[0]) {
                    out_keys[g] = 0LL;
                    out_key_nulls[g] = 1u;
                } else {
                    out_keys[g] = static_cast<int64_t>(static_cast<uint64_t>(dk.base[0]) + s0);
                    out_key_nulls[g] = 0u;
                }
                if (s1 == dk.span[1]) {
                    out_keys[out_stride + g] = 0LL;
                    out_key_nulls[out_stride + g] = 1u;
                } else {
                    out_keys[out_stride + g] =
                        static_cast<int64_t>(static_cast<uint64_t>(dk.base[1]) + s1);
                    out_key_nulls[out_stride + g] = 0u;
                }
            }
        }

        // Gather & D2H all non-arbitrary-distinct aggregates
        if (num_aggs > 0) {
            if (hipMemcpyAsync(d_active_slots, active_slots.data(),
                               size_t(G) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const uint32_t gblks = (G + 255u) / 256u;
            DirectGatherAggsKernel<<<gblks, 256, 0, stream>>>(
                d_active_slots, G, S, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all,
                d_out_lo, d_out_hi, d_out_cnt);
            if (hipGetLastError() != hipSuccess) return -1;

            for (int a = 0; a < num_aggs; ++a) {
                if (ap.items[a].is_arb_distinct) continue;
                const size_t src_off = static_cast<size_t>(a) * G;
                const size_t dst_off = static_cast<size_t>(a) * out_stride;
                if (hipMemcpyAsync(out_agg_lo + dst_off, d_out_lo + src_off,
                                   size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(out_agg_cnt + dst_off, d_out_cnt + src_off,
                                   size_t(G) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
                if (out_agg_hi) {
                    if (hipMemcpyAsync(out_agg_hi + dst_off, d_out_hi + src_off,
                                       size_t(G) * sizeof(int64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
                        return -1;
                    }
                }
            }
            if (hipStreamSynchronize(stream) != hipSuccess) return -1;
        }

        if (has_arb_distinct) {
            std::vector<uint32_t> h_slot_gid(S, 0xFFFFFFFFu);
            for (uint32_t g = 0u; g < G; ++g) h_slot_gid[active_slots[g]] = g;
            if (hipMemcpyAsync(d_slot_gid, h_slot_gid.data(), size_t(S) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const int rc2 = RunGroupedArbDistinctPass2<true>(
                sc, pass2_tail, pass2_tail_bytes, dom, fp, kp, dk, ap,
                nullptr, 0u, d_slot_gid, G, total_matched, h_group_rows.data(),
                out_agg_lo, out_agg_hi, out_agg_cnt, max_out);
            if (rc2 != 0) return rc2;
        }

        *out_num_groups = static_cast<int>(G);
        return 0;
    }

    // =========================================================================
    // PATH 3: General Adaptive Lock-Free Hash-Table Grouped Path
    // =========================================================================
    const uint64_t init_goal = std::min<uint64_t>(
        std::max<uint64_t>(4096ULL, active_row_ub * 2ULL), 1ULL << 20);
    const uint32_t init_cap = static_cast<uint32_t>(NextPow2U64(init_goal));

    std::vector<uint32_t> cap_ladder;
    cap_ladder.push_back(init_cap);
    const uint32_t ladder_steps[] = {1u << 20, 1u << 22, 1u << 24, 1u << 25, 1u << 26};
    for (uint32_t c : ladder_steps) {
        if (c > cap_ladder.back()) cap_ladder.push_back(c);
    }

    const size_t agg_slot_bytes =
        sizeof(uint64_t) * (1u + ap.num_lo + ap.num_hi + ap.num_cnt);
    const uint32_t max_out_u32 = static_cast<uint32_t>(max_out);
    const size_t out_stride = static_cast<size_t>(max_out);

    for (size_t ci = 0; ci < cap_ladder.size(); ++ci) {
        const uint32_t cap = cap_ladder[ci];
        const size_t single_pass_agg_bytes = size_t(cap) * agg_slot_bytes;
        const bool use_single_pass =
            (cap <= (1u << 25)) && (single_pass_agg_bytes <= kSinglePassMemBudgetBytes);

        if (use_single_pass) {
            const size_t keep_prefix =
                Align256(size_t(num_active_blks) * sizeof(uint32_t)) +
                Align256(size_t(cap) * sizeof(uint64_t)) +
                (has_arb_distinct ? Align256(size_t(cap) * sizeof(uint32_t)) : 0u);
            const size_t need =
                keep_prefix +
                Align256(size_t(cap) * sizeof(uint64_t)) +                            // d_rows
                Align256(size_t(ap.num_lo) * size_t(cap) * sizeof(uint64_t)) +        // d_lo_all
                Align256(size_t(ap.num_hi) * size_t(cap) * sizeof(int64_t)) +         // d_hi_all
                Align256(size_t(ap.num_cnt) * size_t(cap) * sizeof(uint64_t)) +       // d_cnt_all
                Align256(sizeof(uint32_t)) * 3u +
                4096u;
            if (!sc.Ensure(need)) return -2;
            hipStream_t stream = sc.stream();

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active_blks);
            uint64_t *d_ht = ba.Alloc<uint64_t>(cap);
            uint32_t *d_slot_gid = has_arb_distinct ? ba.Alloc<uint32_t>(cap) : nullptr;
            uint8_t *pass2_tail = ba.cur;
            const size_t pass2_tail_bytes = static_cast<size_t>(ba.end - ba.cur);

            uint64_t *d_rows = ba.Alloc<uint64_t>(cap);
            uint64_t *d_lo_all = ap.num_lo ? ba.Alloc<uint64_t>(size_t(ap.num_lo) * cap) : nullptr;
            int64_t *d_hi_all = ap.num_hi ? ba.Alloc<int64_t>(size_t(ap.num_hi) * cap) : nullptr;
            uint64_t *d_cnt_all =
                ap.num_cnt ? ba.Alloc<uint64_t>(size_t(ap.num_cnt) * cap) : nullptr;
            uint32_t *d_num_groups = ba.Alloc<uint32_t>(1);
            uint32_t *d_overflow = ba.Alloc<uint32_t>(1);
            uint32_t *d_out_pos = ba.Alloc<uint32_t>(1);

            if (hipMemcpyAsync(d_active_blks, active_blks.data(),
                               size_t(num_active_blks) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemsetAsync(d_ht, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
                hipMemsetAsync(d_rows, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
                (d_lo_all &&
                 hipMemsetAsync(d_lo_all, 0, size_t(ap.num_lo) * cap * sizeof(uint64_t), stream) !=
                     hipSuccess) ||
                (d_hi_all &&
                 hipMemsetAsync(d_hi_all, 0, size_t(ap.num_hi) * cap * sizeof(int64_t), stream) !=
                     hipSuccess) ||
                (d_cnt_all &&
                 hipMemsetAsync(d_cnt_all, 0, size_t(ap.num_cnt) * cap * sizeof(uint64_t), stream) !=
                     hipSuccess) ||
                hipMemsetAsync(d_num_groups, 0, sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream) != hipSuccess) {
                return -1;
            }
            if (has_minmax) {
                const uint32_t iblks = std::min<uint32_t>((cap + 255u) / 256u, 2048u);
                InitAggPlanesKernel<<<iblks, 256, 0, stream>>>(ap, cap, d_lo_all);
            }

            const DevBlockDomain dom =
                MakeMultiBlockDomain(d_active_blks, num_active_blks, row_count);
            const uint32_t grid = BlockDomainGrid(dom);
            HashSinglePassMultiAggKernel<<<grid, 256, 0, stream>>>(
                dom, fp, kp, ap, d_ht, cap, max_out_u32,
                d_rows, d_lo_all, d_hi_all, d_cnt_all, d_num_groups, d_overflow);

            uint32_t *h_ng = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint32_t *h_ovf = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_ng, d_num_groups, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_ovf, d_overflow, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }

            if ((*h_ovf & 2u) != 0u || *h_ng > max_out_u32) return -2;
            if (*h_ovf != 0u) continue; // auto-retry larger cap

            const uint32_t G = *h_ng;
            if (G == 0u) {
                *out_num_groups = 0;
                return 0;
            }

            // Compact into dense G-length arrays (in remaining scratch or RAII buffer)
            const size_t compact_need =
                Align256(size_t(num_keys) * G * sizeof(int64_t)) +
                Align256(size_t(num_keys) * G * sizeof(uint8_t)) +
                Align256(size_t(num_aggs) * G * sizeof(uint64_t)) +
                Align256(size_t(ap.num_hi) * G * sizeof(int64_t)) +
                Align256(size_t(num_aggs) * G * sizeof(int64_t)) +
                (has_arb_distinct ? Align256(size_t(G) * sizeof(uint64_t)) : 0u);
            ScopedDevBuf owned_out;
            uint8_t *out_base = nullptr;
            if (size_t(ba.end - ba.cur) >= compact_need) {
                out_base = ba.cur;
            } else {
                if (!owned_out.Alloc(compact_need, stream)) return -2;
                out_base = static_cast<uint8_t *>(owned_out.ptr);
            }
            BumpAlloc oba(out_base, compact_need);
            int64_t *d_okeys = oba.Alloc<int64_t>(size_t(num_keys) * G);
            uint8_t *d_onulls = oba.Alloc<uint8_t>(size_t(num_keys) * G);
            uint64_t *d_olo = num_aggs ? oba.Alloc<uint64_t>(size_t(num_aggs) * G) : nullptr;
            int64_t *d_ohi = ap.num_hi ? oba.Alloc<int64_t>(size_t(ap.num_hi) * G) : nullptr;
            int64_t *d_ocnt = num_aggs ? oba.Alloc<int64_t>(size_t(num_aggs) * G) : nullptr;
            uint64_t *d_grows = has_arb_distinct ? oba.Alloc<uint64_t>(G) : nullptr;

            if (hipMemsetAsync(d_out_pos, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            const uint32_t cblks = std::min<uint32_t>((cap + 255u) / 256u, 2048u);
            HashCompactSlotsKernel<<<cblks, 256, 0, stream>>>(
                d_ht, cap, G, kp, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all,
                d_slot_gid, d_grows, d_okeys, d_onulls, d_olo, d_ohi, d_ocnt, d_out_pos);
            if (hipGetLastError() != hipSuccess) return -1;

            for (int k = 0; k < num_keys; ++k) {
                if (hipMemcpyAsync(out_keys + size_t(k) * out_stride, d_okeys + size_t(k) * G,
                                   size_t(G) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(out_key_nulls + size_t(k) * out_stride,
                                   d_onulls + size_t(k) * G, size_t(G) * sizeof(uint8_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
            }
            for (int a = 0; a < num_aggs; ++a) {
                const DevAggItem &ai = ap.items[a];
                if (ai.is_arb_distinct) continue;
                const size_t src_off = static_cast<size_t>(a) * G;
                const size_t dst_off = static_cast<size_t>(a) * out_stride;
                if (hipMemcpyAsync(out_agg_lo + dst_off, d_olo + src_off,
                                   size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(out_agg_cnt + dst_off, d_ocnt + src_off,
                                   size_t(G) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
                if (out_agg_hi) {
                    if (ai.hi_idx >= 0) {
                        if (hipMemcpyAsync(out_agg_hi + dst_off,
                                           d_ohi + static_cast<size_t>(ai.hi_idx) * G,
                                           size_t(G) * sizeof(int64_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
                            return -1;
                        }
                    } else {
                        std::memset(out_agg_hi + dst_off, 0, size_t(G) * sizeof(int64_t));
                    }
                }
            }
            std::vector<uint64_t> h_group_rows;
            if (has_arb_distinct) {
                h_group_rows.resize(G);
                if (hipMemcpyAsync(h_group_rows.data(), d_grows, size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
            }
            if (hipStreamSynchronize(stream) != hipSuccess) return -1;
            owned_out.Reset(); // free compact temp before Pass 2

            if (has_arb_distinct) {
                uint64_t total_matched = 0ULL;
                for (uint64_t gr : h_group_rows) total_matched += gr;
                const int rc2 = RunGroupedArbDistinctPass2<false>(
                    sc, pass2_tail, pass2_tail_bytes, dom, fp, kp, dk, ap,
                    d_ht, cap - 1u, d_slot_gid, G, total_matched, h_group_rows.data(),
                    out_agg_lo, out_agg_hi, out_agg_cnt, max_out);
                if (rc2 != 0) return rc2;
            }

            *out_num_groups = static_cast<int>(G);
            return 0;
        }

        // Method B (Two-Pass Compact): ultra-high-cardinality cap with compact G-sized agg storage
        {
            const size_t keep_prefix =
                Align256(size_t(num_active_blks) * sizeof(uint32_t)) +
                Align256(size_t(cap) * sizeof(uint64_t)) +
                Align256(size_t(cap) * sizeof(uint32_t));
            const size_t p1a_need = keep_prefix + Align256(sizeof(uint32_t)) * 3u + 4096u;
            if (!sc.Ensure(p1a_need)) return -2;
            hipStream_t stream = sc.stream();

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active_blks);
            uint64_t *d_ht = ba.Alloc<uint64_t>(cap);
            uint32_t *d_slot_gid = ba.Alloc<uint32_t>(cap);
            uint8_t *tail_base = ba.cur;
            const size_t tail_bytes = static_cast<size_t>(ba.end - ba.cur);

            uint32_t *d_num_groups = ba.Alloc<uint32_t>(1);
            uint32_t *d_overflow = ba.Alloc<uint32_t>(1);
            uint32_t *d_out_pos = ba.Alloc<uint32_t>(1);

            if (hipMemcpyAsync(d_active_blks, active_blks.data(),
                               size_t(num_active_blks) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemsetAsync(d_ht, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
                hipMemsetAsync(d_num_groups, 0, sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream) != hipSuccess) {
                return -1;
            }

            const DevBlockDomain dom =
                MakeMultiBlockDomain(d_active_blks, num_active_blks, row_count);
            const uint32_t grid = BlockDomainGrid(dom);
            HashDiscoverKeysKernel<<<grid, 256, 0, stream>>>(
                dom, fp, kp, d_ht, cap, max_out_u32, d_num_groups, d_overflow);

            uint32_t *h_ng = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint32_t *h_ovf = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_ng, d_num_groups, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_ovf, d_overflow, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }

            if ((*h_ovf & 2u) != 0u || *h_ng > max_out_u32) return -2;
            if (*h_ovf != 0u) continue; // retry larger cap

            const uint32_t G = *h_ng;
            if (G == 0u) {
                *out_num_groups = 0;
                return 0;
            }

            // Pass 1B: Assign dense GIDs + extract keys
            const size_t key_buf_need =
                Align256(size_t(num_keys) * G * sizeof(int64_t)) +
                Align256(size_t(num_keys) * G * sizeof(uint8_t));
            ScopedDevBuf owned_keys;
            uint8_t *kb_ptr = nullptr;
            if (size_t(ba.end - ba.cur) >= key_buf_need) {
                kb_ptr = ba.cur;
            } else {
                if (!owned_keys.Alloc(key_buf_need, stream)) return -2;
                kb_ptr = static_cast<uint8_t *>(owned_keys.ptr);
            }
            BumpAlloc kba(kb_ptr, key_buf_need);
            int64_t *d_okeys = kba.Alloc<int64_t>(size_t(num_keys) * G);
            uint8_t *d_onulls = kba.Alloc<uint8_t>(size_t(num_keys) * G);

            if (hipMemsetAsync(d_out_pos, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            const uint32_t ablks = std::min<uint32_t>((cap + 255u) / 256u, 2048u);
            HashAssignGidAndKeysKernel<<<ablks, 256, 0, stream>>>(
                d_ht, cap, G, kp, d_slot_gid, d_okeys, d_onulls, d_out_pos);
            if (hipGetLastError() != hipSuccess) return -1;

            for (int k = 0; k < num_keys; ++k) {
                if (hipMemcpyAsync(out_keys + size_t(k) * out_stride, d_okeys + size_t(k) * G,
                                   size_t(G) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(out_key_nulls + size_t(k) * out_stride,
                                   d_onulls + size_t(k) * G, size_t(G) * sizeof(uint8_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
            }
            if (hipStreamSynchronize(stream) != hipSuccess) return -1;
            owned_keys.Reset();

            // Pass 1C: Accumulate compact dense aggs of exact size G (in-place finalization -> minimal VRAM!)
            std::vector<uint64_t> h_group_rows;
            if (num_aggs > 0) {
                const size_t agg_need =
                    Align256(size_t(G) * sizeof(uint64_t)) +                      // d_rows
                    Align256(size_t(ap.num_lo) * G * sizeof(uint64_t)) +          // d_lo_all
                    Align256(size_t(ap.num_hi) * G * sizeof(int64_t)) +           // d_hi_all
                    Align256(size_t(ap.num_cnt) * G * sizeof(uint64_t));          // d_cnt_all
                ScopedDevBuf owned_aggs;
                uint8_t *ab_ptr = nullptr;
                if (tail_bytes >= agg_need) {
                    ab_ptr = tail_base;
                } else {
                    if (!owned_aggs.Alloc(agg_need, stream)) return -2;
                    ab_ptr = static_cast<uint8_t *>(owned_aggs.ptr);
                }
                BumpAlloc aba(ab_ptr, agg_need);
                uint64_t *d_rows = aba.Alloc<uint64_t>(G);
                uint64_t *d_lo_all = ap.num_lo ? aba.Alloc<uint64_t>(size_t(ap.num_lo) * G) : nullptr;
                int64_t *d_hi_all = ap.num_hi ? aba.Alloc<int64_t>(size_t(ap.num_hi) * G) : nullptr;
                uint64_t *d_cnt_all =
                    ap.num_cnt ? aba.Alloc<uint64_t>(size_t(ap.num_cnt) * G) : nullptr;

                if (hipMemsetAsync(d_rows, 0, size_t(G) * sizeof(uint64_t), stream) != hipSuccess ||
                    (d_lo_all &&
                     hipMemsetAsync(d_lo_all, 0, size_t(ap.num_lo) * G * sizeof(uint64_t),
                                    stream) != hipSuccess) ||
                    (d_hi_all &&
                     hipMemsetAsync(d_hi_all, 0, size_t(ap.num_hi) * G * sizeof(int64_t),
                                    stream) != hipSuccess) ||
                    (d_cnt_all &&
                     hipMemsetAsync(d_cnt_all, 0, size_t(ap.num_cnt) * G * sizeof(uint64_t),
                                    stream) != hipSuccess)) {
                    return -1;
                }
                if (has_minmax) {
                    const uint32_t iblks = std::min<uint32_t>((G + 255u) / 256u, 2048u);
                    InitAggPlanesKernel<<<iblks, 256, 0, stream>>>(ap, G, d_lo_all);
                }

                HashAccumByGidKernel<<<grid, 256, 0, stream>>>(
                    dom, fp, kp, ap, d_ht, cap, d_slot_gid, G,
                    d_rows, d_lo_all, d_hi_all, d_cnt_all);
                if (ap.num_lo > 0u) {
                    const uint32_t fblks = (G + 255u) / 256u;
                    DenseFinalizeInPlaceKernel<<<fblks, 256, 0, stream>>>(
                        G, ap, d_lo_all, d_cnt_all);
                }
                if (hipGetLastError() != hipSuccess) return -1;

                // D2H group row counts once (reused for COUNT_STAR, non-null counts, and Pass 2)
                h_group_rows.resize(G);
                if (hipMemcpyAsync(h_group_rows.data(), d_rows, size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
                for (int a = 0; a < num_aggs; ++a) {
                    const DevAggItem &ai = ap.items[a];
                    if (ai.is_arb_distinct) continue;
                    const size_t dst_off = static_cast<size_t>(a) * out_stride;
                    if (ai.lo_idx >= 0) {
                        if (hipMemcpyAsync(out_agg_lo + dst_off,
                                           d_lo_all + static_cast<size_t>(ai.lo_idx) * G,
                                           size_t(G) * sizeof(uint64_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
                            return -1;
                        }
                    }
                    if (out_agg_hi) {
                        if (ai.hi_idx >= 0) {
                            if (hipMemcpyAsync(out_agg_hi + dst_off,
                                               d_hi_all + static_cast<size_t>(ai.hi_idx) * G,
                                               size_t(G) * sizeof(int64_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess) {
                                return -1;
                            }
                        } else {
                            std::memset(out_agg_hi + dst_off, 0, size_t(G) * sizeof(int64_t));
                        }
                    }
                    if (ai.cnt_idx >= 0) {
                        if (hipMemcpyAsync(out_agg_cnt + dst_off,
                                           d_cnt_all + static_cast<size_t>(ai.cnt_idx) * G,
                                           size_t(G) * sizeof(int64_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
                            return -1;
                        }
                    }
                }
                if (hipStreamSynchronize(stream) != hipSuccess) return -1;

                // Fill host-replicated planes (zero redundant PCIe traffic!)
                for (int a = 0; a < num_aggs; ++a) {
                    const DevAggItem &ai = ap.items[a];
                    if (ai.is_arb_distinct) continue;
                    const size_t dst_off = static_cast<size_t>(a) * out_stride;
                    if (ai.lo_idx < 0) {
                        // COUNT_STAR or non-null COUNT_NONNULL
                        std::memcpy(out_agg_lo + dst_off, h_group_rows.data(),
                                    size_t(G) * sizeof(uint64_t));
                        std::memcpy(out_agg_cnt + dst_off, h_group_rows.data(),
                                    size_t(G) * sizeof(int64_t));
                    } else if (ai.kind == MA_AGG_COUNT_NONNULL ||
                               (ai.kind == MA_AGG_COUNT_DISTINCT_I64 && ai.is_small_distinct)) {
                        std::memcpy(out_agg_cnt + dst_off, out_agg_lo + dst_off,
                                    size_t(G) * sizeof(int64_t));
                    } else if (ai.cnt_idx < 0) {
                        // SUM/AVG/MIN/MAX without NULLs, or SUM_COND_COUNT
                        std::memcpy(out_agg_cnt + dst_off, h_group_rows.data(),
                                    size_t(G) * sizeof(int64_t));
                    }
                }
                owned_aggs.Reset();
            }

            if (has_arb_distinct) {
                uint64_t total_matched = 0ULL;
                for (uint64_t gr : h_group_rows) total_matched += gr;
                const int rc2 = RunGroupedArbDistinctPass2<false>(
                    sc, tail_base, tail_bytes, dom, fp, kp, dk, ap,
                    d_ht, cap - 1u, d_slot_gid, G, total_matched,
                    h_group_rows.empty() ? nullptr : h_group_rows.data(),
                    out_agg_lo, out_agg_hi, out_agg_cnt, max_out);
                if (rc2 != 0) return rc2;
            }

            *out_num_groups = static_cast<int>(G);
            return 0;
        }
    }

    return -2;
}

} // namespace tqex_gpu_store_internal

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupGroupedMultiAggNoopKernel() {}
} // namespace
void WarmupGroupedMultiAggModule(hipStream_t stream) {
    WarmupGroupedMultiAggNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
